#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
#
# Prepare a DeepSeek-V4.1-Flash-1214 tensor-parallel-4 core on a Linux host with
# four NVIDIA GPUs, as one resumable run that does not depend on a terminal.
#
# Every checkout, cache, and the log live under one directory given as the first
# argument, so the run survives an interrupted session and occupies the host's
# data volume rather than $HOME, which on a rented host is usually the small root
# filesystem. The caches are placed by $ROOT/flare-config.toml: Flare's built-in
# cache paths are under $HOME, and the export writes hundreds of gigabytes there.
#
#   nohup bash scripts/export-deepseek-1214.sh >/dev/null 2>&1 &
#   tail -f /workspace/prep/prep.log
#
# The run stops after `ignition export`. Converting the cache entry to the packed
# form, publishing it, and serving it are operator steps listed at the end of the
# run.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly SCRIPT_DIR
readonly ENGINE_URL="https://github.com/aexol/hyperflare-inference.git"
readonly ENGINE_BRANCH="main"
# The engine revision must carry the positioned-I/O fallback that `ignition export`
# uses when the container refuses io_uring_setup. The marker is the errno classifier
# that routes a refused ring creation onto positioned reads; the ring call itself
# exists in revisions without the fallback.
readonly ENGINE_FALLBACK_MARKER="io_uring_denied"
readonly RECIPES_URL="https://github.com/local-inference-lab/hyperflare-recipes.git"
# The recipes revision that registers the deepseek-v4.1-flash-1214 checkpoint alias.
readonly RECIPES_REV="58c86ad"
readonly MODEL_ALIAS="deepseek-v4.1-flash-1214"
readonly CHECKPOINT_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"
# The b12x checkpoint reader's positioned-pread fallback, distributed as a patch
# because it changes flashinfer sources inside the virtual environment. The patch
# ships with this branch at scripts/patches, so a clone carries it: the channel
# that starts a rented host cannot upload a file.
readonly PATCH_NAME="b12x-bounce-pread.patch"
readonly PATCH_SHIPPED="$SCRIPT_DIR/patches/$PATCH_NAME"
readonly PATCH_SHA256="1dd737533932f61e6330846e3437e9c6ce9fdf7183559d551090fb67ae9b5cb4"
# Proof that the patch landed: the line that made ring readiness a result of ring
# setup instead of an assumption.
readonly PATCH_MARKER="ring->ring_ready = error == 0;"
readonly PATCH_TARGET="flashinfer/experimental/b12x/loader/_bounce.c"
# Package assembly keeps one file handle and one cache lease per rank's weight
# payloads until publication finishes, so the soft limit must be well above 1024.
readonly OPEN_FILES=65536

ROOT=""
TOKEN_FILE=""
PATCH_SOURCE=""
MIN_FREE_GIB=1300
# Free space a 1200 GB volume reports, and the point below which the download plus
# the staging copy and the packaged core are expected to exhaust the volume.
EXHAUSTION_GIB=1117
CHECK_ONLY=0
ALLOW_DEV_SIGNING=0
GATE_FAILURES=0
LOG_FILE=""
ENGINE=""
RECIPES=""
VENV=""
CONFIG_FILE=""
# Set by the io_uring probe: 1 when the container refuses ring setup, so the
# preparation needs both fallbacks.
PATCH_NEEDED=1

usage() {
    cat <<'EOF'
Usage: export-deepseek-1214.sh [ROOT] [TOKEN_FILE] [OPTIONS]

Prepare a DeepSeek-V4.1-Flash-1214 TP4 core on a Linux host with four NVIDIA
GPUs, as a resumable run that survives losing its terminal. Re-running with the
same arguments resumes: a phase whose verified condition or sentinel already
holds is skipped, and a completed export is skipped as a whole.

  ROOT         directory holding every checkout, cache, and the log
               (default: /workspace/prep). It must be the host's data volume:
               the checkpoint is 475.2 GiB stored, and the prepared core carries
               the 188.8 GiB Engram tables.
  TOKEN_FILE   file holding a Hugging Face access token for a gated checkpoint.
               HF_TOKEN in the environment is equivalent. The token is passed to
               the Hub client and never logged.

Options:
  --patch PATH       b12x checkpoint-reader patch
                     (default: the copy this branch ships next to this script
                     at patches/b12x-bounce-pread.patch; ROOT/artifacts holds
                     the fallback when that copy is absent)
  --min-free-gib N   free space ROOT must have before the checkpoint download
                     (default: 1300)
  --allow-dev-signing
                     sign the exported core with this host's development
                     identity instead of the [publishing] identity in the
                     configuration. Such a core loads only where that
                     development identity's publisher profile exists.
  --check-only       validate prerequisites and print the plan; change nothing
  -h, --help         this text

Detached run, with the log as the only channel:

  nohup bash scripts/export-deepseek-1214.sh >/dev/null 2>&1 &
  tail -f /workspace/prep/prep.log

Stopping a detached run means killing the ignition process tree, for example
'pkill -f "ignition export"'. A TERM or INT sent to this script is deferred until
the ignition child it waits on exits, because bash runs a trap only after the
foreground command completes.

The run stops after the export. Converting the cache entry to the packed form,
publishing it, and serving it are operator steps listed at the end of the run.
EOF
}

# Arguments are validated before $ROOT exists, so this one reports on stderr only.
die_early() {
    printf 'export-deepseek-1214: %s\n' "$*" >&2
    exit 2
}

log() {
    local line
    line="$(date -u '+%Y-%m-%dT%H:%M:%SZ') $*"
    printf '%s\n' "$line"
    if [ -n "$LOG_FILE" ]; then
        printf '%s\n' "$line" >>"$LOG_FILE"
    fi
}

banner() {
    log "--------------------------------------------------------------"
    log "PHASE $1: $2"
    log "--------------------------------------------------------------"
}

die() {
    log "FAIL: $*"
    exit 1
}

# Exactly one line per phase outcome, so a failure is visible in the log without
# reading the command output that preceded it.
gate_ok() {
    log "GATE OK    $*"
}

# A failed gate stops the run before the checkpoint download unless --check-only
# asked only for the report.
gate_fail() {
    log "GATE FAIL  $*"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        GATE_FAILURES=$((GATE_FAILURES + 1))
        return 0
    fi
    exit 1
}

# Run a command, streaming its output into the log one prefixed line at a time.
# Long preparation commands print progress for hours, so their output cannot wait
# for the command to finish. The command's own exit status is returned.
run_logged() {
    local status=0
    log "run: $*"
    set +e
    "$@" 2>&1 | while IFS= read -r line || [ -n "$line" ]; do
        log "  | $line"
    done
    status=${PIPESTATUS[0]}
    set -e
    return "$status"
}

state_path() {
    printf '%s' "$ROOT/state/$1"
}

mark_done() {
    : >"$(state_path "$1")"
    log "sentinel written: $1"
}

is_done() {
    [ -f "$(state_path "$1")" ]
}

record() {
    printf '%s\n' "$2" >"$(state_path "$1")"
}

recorded() {
    cat "$(state_path "$1")" 2>/dev/null || true
}

on_error() {
    local status=$? line="$1"
    log "ERROR: a command exited with status $status at line $line"
    log "Re-run with the same arguments to resume. Completed phases are skipped, and"
    log "the export reuses its cached weights and tuning results."
    exit "$status"
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            -h | --help)
                usage
                exit 0
                ;;
            --check-only)
                CHECK_ONLY=1
                shift
                ;;
            --allow-dev-signing)
                ALLOW_DEV_SIGNING=1
                shift
                ;;
            --patch)
                [ "$#" -ge 2 ] || die_early "--patch needs a path"
                PATCH_SOURCE="$2"
                shift 2
                ;;
            --patch=*)
                PATCH_SOURCE="${1#*=}"
                shift
                ;;
            --min-free-gib)
                [ "$#" -ge 2 ] || die_early "--min-free-gib needs a number"
                MIN_FREE_GIB="$2"
                shift 2
                ;;
            --min-free-gib=*)
                MIN_FREE_GIB="${1#*=}"
                shift
                ;;
            -*)
                die_early "unknown option $1 (try --help)"
                ;;
            *)
                if [ -z "$ROOT" ]; then
                    ROOT="$1"
                elif [ -z "$TOKEN_FILE" ]; then
                    TOKEN_FILE="$1"
                else
                    die_early "unexpected argument $1"
                fi
                shift
                ;;
        esac
    done
    ROOT="${ROOT:-/workspace/prep}"
    case "$MIN_FREE_GIB" in
        '' | *[!0-9]*) die_early "--min-free-gib must be a whole number of GiB" ;;
    esac
    ENGINE="$ROOT/engine"
    RECIPES="$ROOT/recipes"
    VENV="$RECIPES/.venv"
    CONFIG_FILE="$ROOT/flare-config.toml"
    if [ -z "$PATCH_SOURCE" ]; then
        if [ -f "$PATCH_SHIPPED" ]; then
            PATCH_SOURCE="$PATCH_SHIPPED"
        else
            PATCH_SOURCE="$ROOT/artifacts/$PATCH_NAME"
        fi
    fi
}

prepare_root() {
    if ! mkdir -p "$ROOT" "$ROOT/state" "$ROOT/artifacts"; then
        printf 'export-deepseek-1214: cannot create %s\n' "$ROOT" >&2
        exit 2
    fi
    LOG_FILE="$ROOT/prep.log"
}

# Libraries key their own caches by these variables, and none of them may land on
# the root filesystem. Flare's own cache paths come from $CONFIG_FILE instead.
configure_environment() {
    export XDG_CACHE_HOME="$ROOT/xdg"
    export TMPDIR="$ROOT/tmp"
    export UV_CACHE_DIR="$ROOT/uv-cache"
    export HF_HOME="$ROOT/huggingface"
    export HF_HUB_CACHE="$ROOT/huggingface/hub"
    mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$UV_CACHE_DIR" "$HF_HOME"
    log "XDG_CACHE_HOME=$XDG_CACHE_HOME TMPDIR=$TMPDIR UV_CACHE_DIR=$UV_CACHE_DIR HF_HOME=$HF_HOME"
    if [ -n "$TOKEN_FILE" ]; then
        [ -f "$TOKEN_FILE" ] || die "token file $TOKEN_FILE does not exist"
        HF_TOKEN="$(tr -d '\r\n' <"$TOKEN_FILE")"
        if [ -z "$HF_TOKEN" ]; then
            die "token file $TOKEN_FILE is empty"
        fi
        export HF_TOKEN
        log "Hugging Face token: read from $TOKEN_FILE, ${#HF_TOKEN} characters, not logged"
    elif [ -n "${HF_TOKEN:-}" ]; then
        log "Hugging Face token: taken from HF_TOKEN, not logged"
    else
        log "Hugging Face token: none, so the checkpoint must be readable without one"
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{ print $1 }'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{ print $1 }'
    else
        python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
    fi
}

free_gib() {
    df -Pk "$1" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 / 1048576 }'
}

# Phase 1. Both fallbacks exist because a container that refuses ring setup makes
# the checkpoint reader and the export transfer fail with EPERM. The probe records
# which path this host takes, before anything is downloaded.
probe_io_uring() {
    banner "1" "io_uring policy of this container"
    local result
    if ! command -v python3 >/dev/null 2>&1; then
        gate_fail "python3 is missing, so the io_uring probe cannot run"
        return 0
    fi
    result="$(python3 - <<'PY' 2>&1
import ctypes
import errno
import os

libc = ctypes.CDLL(None, use_errno=True)
params = ctypes.create_string_buffer(120)
fd = libc.syscall(425, 8, ctypes.byref(params))
if fd >= 0:
    os.close(fd)
    print("PERMITTED")
else:
    code = ctypes.get_errno()
    print(errno.errorcode.get(code, str(code)))
PY
)" || {
        gate_fail "the io_uring probe did not run"
        return 0
    }
    result="$(printf '%s' "$result" | tail -1)"
    record probe "$result"
    log "io_uring_setup (raw syscall 425, depth 8) returned: $result"
    case "$result" in
        PERMITTED)
            PATCH_NEEDED=0
            gate_ok "this host permits io_uring_setup, so preparation uses the ring path and needs no fallback"
            ;;
        EPERM | EACCES | ENOSYS | EOPNOTSUPP)
            PATCH_NEEDED=1
            log "This host refuses io_uring_setup with $result, which the container policy imposes and no"
            log "privilege or sysctl change lifts. Preparation therefore runs on the positioned-I/O fallback:"
            log "the engine branch carries the Rust half, and $PATCH_NAME supplies the b12x half."
            log "Serving uses neither."
            gate_ok "io_uring is refused with $result; the run continues on the fallback as designed"
            ;;
        *)
            gate_fail "io_uring_setup failed with '$result'. The fallbacks cover EPERM, EACCES, ENOSYS, and EOPNOTSUPP only, so this host would fail in the checkpoint reader with an uncovered error. Probe it again on a fresh container before renting more time."
            ;;
    esac
}

# Phase 2. The host is gated before the download because a host that cannot form
# CUDA IPC across its four GPUs fails hours later, after paying for the checkpoint.
check_gpu_inventory() {
    local inventory count names unique
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        gate_fail "nvidia-smi is missing; this is not a host with an NVIDIA driver in the container"
        return 0
    fi
    inventory="$(nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>&1)" || {
        gate_fail "nvidia-smi could not query the GPUs: $inventory"
        return 0
    }
    while IFS= read -r line; do
        if [ -n "$line" ]; then
            log "gpu: $line"
        fi
    done <<<"$inventory"
    count="$(printf '%s\n' "$inventory" | grep -c . || true)"
    if [ "$count" -ne 4 ]; then
        gate_fail "$count GPUs are visible, and preparation is tensor-parallel 4 on --gpus 0,1,2,3. Rent a host with four GPUs."
        return 0
    fi
    names="$(printf '%s\n' "$inventory" | awk -F', ' '{ print $2 }')"
    unique="$(printf '%s\n' "$names" | sort -u | grep -c . || true)"
    if [ "$unique" -ne 1 ]; then
        gate_fail "the four GPUs are not the same model ($(printf '%s' "$names" | tr '\n' ' ')). One tensor-parallel group needs uniform devices for the shared weight layout."
        return 0
    fi
    gate_ok "4 GPUs, one model ($(printf '%s' "$names" | head -1)), driver $(printf '%s\n' "$inventory" | awk -F', ' 'NR == 1 { print $3 }'), $(printf '%s\n' "$inventory" | awk -F', ' 'NR == 1 { print $4 }') each"
}

# Every off-diagonal cell must read OK. A host that reports NS on every pair passes
# a naive count and fails the export's CUDA IPC setup hours later.
check_p2p() {
    local matrix rows cells bad line
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        log "skipping the p2p check: nvidia-smi is absent, which the GPU inventory check reports"
        return 0
    fi
    matrix="$(nvidia-smi topo -p2p r 2>&1)" || {
        gate_fail "nvidia-smi topo -p2p r failed: $matrix"
        return 0
    }
    while IFS= read -r line; do
        if [ -n "$line" ]; then
            log "topo: $line"
        fi
    done <<<"$matrix"
    # A GPU row is the one whose second field is a connectivity token; the header
    # row repeats the GPU names there and is skipped.
    {
        read -r rows
        read -r cells
        read -r bad
    } < <(printf '%s\n' "$matrix" | awk '
        $1 ~ /^GPU[0-9]+$/ && $2 ~ /^(X|OK|NS|PIX|PXB|PHB|NODE|SYS|NV[0-9]+|C[0-9]+|S[0-9]+|H[0-9]+)$/ {
            rows++
            row = substr($1, 4)
            for (i = 2; i <= NF; i++) {
                col = i - 2
                if (col == row) continue
                cells++
                if ($i != "OK") bad = bad sprintf("%s->GPU%s=%s ", $1, col, $i)
            }
        }
        END { print rows + 0; print cells + 0; print bad }')
    log "p2p: $rows GPU rows, $cells off-diagonal pairs"
    if [ "$rows" -ne 4 ] || [ "$cells" -ne 12 ]; then
        gate_fail "the p2p matrix did not report 4 GPU rows and 12 off-diagonal pairs, so its result cannot be trusted. Print 'nvidia-smi topo -p2p r' by hand on this host."
        return 0
    fi
    if [ -n "$bad" ]; then
        gate_fail "CUDA IPC across the four GPUs is not fully available: $bad. Reject this host before renting it again: the export needs every pair OK."
        return 0
    fi
    gate_ok "all 12 off-diagonal pairs report OK, so CUDA IPC and P2P are available"
}

check_nvcc() {
    local nvcc
    nvcc="$(command -v nvcc || true)"
    if [ -z "$nvcc" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
        nvcc=/usr/local/cuda/bin/nvcc
        export PATH="/usr/local/cuda/bin:$PATH"
    fi
    if [ -z "$nvcc" ]; then
        gate_fail "nvcc is missing. Use a CUDA devel image: the export compiles Triton, Inductor, and b12x kernels on the host."
        return 0
    fi
    log "nvcc: $("$nvcc" --version | tail -1)"
    gate_ok "nvcc present at $nvcc"
}

# The volume must hold the checkpoint (475.2 GiB stored), the prepared weight
# payload and the Engram tables (285.5 GiB device total plus 188.8 GiB of tables),
# and the staging copy the export assembles, so the run gates on 1300 GiB by
# default. A 1200 GB volume reports 1117 GiB, which those steps exceed: an earlier
# 475.2 GiB preparation peaked near 2.25 times its download.
check_space() {
    local available
    available="$(free_gib "$ROOT")"
    if [ -z "$available" ]; then
        gate_fail "free space on $ROOT could not be read"
        return 0
    fi
    if [ "$available" -lt "$MIN_FREE_GIB" ]; then
        gate_fail "$ROOT has ${available} GiB free and this script requires ${MIN_FREE_GIB} GiB. The checkpoint is 475.2 GiB stored, and core assembly adds a staging copy of the assembled weights and a core carrying 188.8 GiB of Engram tables, so peak use reaches about 2.25 times the download: rent a data volume of about 2000 GB."
        return 0
    fi
    if [ "$available" -lt "$EXHAUSTION_GIB" ]; then
        log "WARNING: ${available} GiB free on $ROOT is below the ${EXHAUSTION_GIB} GiB that the download and core assembly need together, so this run is likely to exhaust the volume while assembling the core."
        log "WARNING: the 475.2 GiB checkpoint download, a staging copy of the assembled weights, and a core carrying 188.8 GiB of Engram tables reached about 2.25 times the download on the earlier 475.2 GiB preparation."
    fi
    gate_ok "${available} GiB free on $ROOT (minimum ${MIN_FREE_GIB} GiB)"
}

raise_open_files() {
    local hard soft
    hard="$(ulimit -Hn)"
    soft="$(ulimit -Sn)"
    if [ "$hard" != "unlimited" ] && [ "$hard" -lt "$OPEN_FILES" ]; then
        gate_fail "the hard open-file limit is $hard and the export needs $OPEN_FILES (one handle and one cache lease per rank). Start the container with a larger hard limit, for example --ulimit nofile=${OPEN_FILES}:${OPEN_FILES}, and re-run."
        return 0
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        if [ "$soft" != "unlimited" ] && [ "$soft" -lt "$OPEN_FILES" ]; then
            log "check-only: the soft open-file limit is $soft; the run would raise it to $OPEN_FILES"
        fi
        gate_ok "open-file soft limit $soft, hard limit $hard"
        return 0
    fi
    if [ "$soft" = "unlimited" ]; then
        gate_ok "the soft open-file limit is unlimited, which already exceeds $OPEN_FILES"
        return 0
    fi
    ulimit -Sn "$OPEN_FILES" || {
        gate_fail "the soft open-file limit could not be raised to $OPEN_FILES"
        return 0
    }
    gate_ok "open-file soft limit raised to $(ulimit -Sn)"
}

phase_host_gates() {
    banner "2" "host preflight: GPUs, CUDA IPC, toolchain, storage, file handles"
    check_gpu_inventory
    check_p2p
    check_nvcc
    check_space
    raise_open_files
}

phase_tools() {
    banner "3" "host toolchain: packages, uv, Rust"
    ensure_packages
    ensure_uv
    ensure_rust
}

# The Rust build needs more than a compiler: cargo builds helios with runtime-core,
# whose build.rs runs prost_build and therefore needs a protoc binary, and
# openssl-sys needs pkg-config plus the OpenSSL headers. A CUDA devel image ships
# git, curl, and cc without them.
ensure_packages() {
    local missing=() tool
    for tool in git curl cc protoc pkg-config; do
        command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
    done
    if [ "${#missing[@]}" -eq 0 ]; then
        gate_ok "build tools present: git, curl, cc, protoc, pkg-config"
        return 0
    fi
    log "missing build tools: ${missing[*]}"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        gate_fail "build tools missing (${missing[*]}); the run would install them with apt-get"
        return 0
    fi
    if ! command -v apt-get >/dev/null 2>&1; then
        die "missing ${missing[*]} and this host has no apt-get. Install git, curl, cc, protoc, pkg-config, libssl-dev, and python3-dev before re-running."
    fi
    DEBIAN_FRONTEND=noninteractive run_logged apt-get update -y
    DEBIAN_FRONTEND=noninteractive run_logged apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev \
        python3-dev python3-venv python3-pip liburing-dev curl ca-certificates \
        unzip zstd rsync git
    gate_ok "build tools installed"
}

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        log "uv: $(uv --version)"
        gate_ok "uv present"
        return 0
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        gate_fail "uv is missing; the run would install it into \$HOME/.local/bin"
        return 0
    fi
    run_logged curl -LsSf -o "$ROOT/uv-install.sh" https://astral.sh/uv/install.sh
    run_logged sh "$ROOT/uv-install.sh"
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 || die "the uv installer finished without producing a usable uv"
    log "uv: $(uv --version)"
    gate_ok "uv installed"
}

# heliopause declares rust-version 1.88, and the fallback compiles only on a
# toolchain at or above it. The CUDA devel image ships no Rust at all.
rust_is_new_enough() {
    local version
    version="$(rustc --version | awk '{ print $2 }')"
    awk -v v="$version" 'BEGIN { split(v, p, "."); exit !(p[1] + 0 > 1 || (p[1] + 0 == 1 && p[2] + 0 >= 88)) }'
}

# A rustup installation without a default toolchain leaves cargo and rustc on PATH
# as shims that print no version, so a present binary does not mean a usable one.
rust_versions() {
    local cargo_version rustc_version
    cargo_version="$(cargo --version 2>/dev/null || true)"
    rustc_version="$(rustc --version 2>/dev/null || true)"
    if [ -z "$cargo_version" ] || [ -z "$rustc_version" ]; then
        return 1
    fi
    printf '%s, %s' "$cargo_version" "$rustc_version"
}

ensure_rust() {
    if ! command -v cargo >/dev/null 2>&1 && [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        . "$HOME/.cargo/env"
    fi
    local versions
    if versions="$(rust_versions)"; then
        log "Rust: $versions"
        if ! rust_is_new_enough; then
            gate_fail "the installed rustc is older than 1.88, which heliopause requires. Run 'rustup default stable' and re-run."
            return 0
        fi
        gate_ok "Rust toolchain present"
        return 0
    fi
    if command -v cargo >/dev/null 2>&1; then
        log "cargo is on PATH but reports no version: rustup has no default toolchain"
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        gate_fail "no usable Rust toolchain; the run would install and select a stable one with rustup"
        return 0
    fi
    run_logged curl --proto '=https' --tlsv1.2 -sSf -o "$ROOT/rustup-init.sh" https://sh.rustup.rs
    run_logged sh "$ROOT/rustup-init.sh" -y --profile minimal --default-toolchain stable --no-modify-path
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
    versions="$(rust_versions)" || die "rustup finished without producing a usable cargo and rustc; check $ROOT/state and $HOME/.cargo"
    log "Rust: $versions"
    gate_ok "Rust toolchain installed"
}

# Phase 4. `ignition export` reads weights through heliopause, whose revision here
# carries the positioned-I/O fallback; without it the export aborts on a host that
# refuses io_uring_setup. The checkout is verified rather than assumed.
clone_engine() {
    banner "4" "engine checkout ($ENGINE_BRANCH)"
    if [ "$CHECK_ONLY" -eq 1 ] && [ ! -d "$ENGINE/.git" ]; then
        log "check-only: would clone $ENGINE_URL branch $ENGINE_BRANCH into $ENGINE"
        return 0
    fi
    if [ -d "$ENGINE/.git" ]; then
        log "reusing the checkout at $ENGINE"
        run_logged git -C "$ENGINE" fetch --quiet origin "$ENGINE_BRANCH"
        run_logged git -C "$ENGINE" checkout --quiet "$ENGINE_BRANCH"
        run_logged git -C "$ENGINE" pull --ff-only --quiet origin "$ENGINE_BRANCH"
    else
        run_logged git clone --branch "$ENGINE_BRANCH" --depth 1 "$ENGINE_URL" "$ENGINE"
    fi
    local head
    head="$(git -C "$ENGINE" rev-parse HEAD)"
    log "engine revision: $head on $ENGINE_BRANCH"
    if ! grep -qF "$ENGINE_FALLBACK_MARKER" "$ENGINE/heliopause/src/export/io.rs"; then
        die "$ENGINE/heliopause/src/export/io.rs does not contain '$ENGINE_FALLBACK_MARKER', so this revision has no positioned-I/O fallback and the export would abort with EPERM. Check that $ENGINE_BRANCH points at the fallback commit."
    fi
    gate_ok "engine checkout $head carries the export fallback"
}

# Phase 5. This revision registers the deepseek-v4.1-flash-1214 checkpoint alias and
# commits no uv.lock, so dependency resolution follows the pyproject.toml pins.
clone_recipes() {
    banner "5" "recipe checkout ($RECIPES_REV)"
    if [ "$CHECK_ONLY" -eq 1 ] && [ ! -d "$RECIPES/.git" ]; then
        log "check-only: would clone $RECIPES_URL into $RECIPES and check out $RECIPES_REV"
        return 0
    fi
    if [ -d "$RECIPES/.git" ]; then
        log "reusing the checkout at $RECIPES"
        run_logged git -C "$RECIPES" fetch --quiet origin
    else
        run_logged git clone "$RECIPES_URL" "$RECIPES"
    fi
    run_logged git -C "$RECIPES" checkout --quiet "$RECIPES_REV"
    local head
    head="$(git -C "$RECIPES" rev-parse --short=7 HEAD)"
    log "recipes revision: $head"
    if [ "$head" != "$RECIPES_REV" ]; then
        die "the recipes checkout is at $head, not $RECIPES_REV, which is the revision that registers $MODEL_ALIAS."
    fi
    if ! grep -qF "alias=\"$MODEL_ALIAS\"" "$RECIPES/hyperflare_recipes/recipes/deepseek41/recipe.py"; then
        die "$RECIPES/hyperflare_recipes/recipes/deepseek41/recipe.py does not register $MODEL_ALIAS, so 'ignition export $MODEL_ALIAS' would report an unknown recipe."
    fi
    if [ -f "$RECIPES/uv.lock" ]; then
        log "note: this checkout carries uv.lock"
    else
        log "note: this revision commits no uv.lock, so the sync resolves dependencies (no --locked)"
    fi
    gate_ok "recipes checkout $head registers $MODEL_ALIAS"
}

python_env_has_flashinfer() {
    "$VENV/bin/python" -c 'import importlib.util as u, sys; sys.exit(0 if u.find_spec("flashinfer") else 1)'
}

# Phase 6. The recipes pyproject.toml floats ignition and flashinfer-python to the
# main branches of their repositories, so the sync resolves them. Flare's own code
# and heliopause are then replaced by the checkout in phase 8.
sync_python() {
    banner "6" "python environment (uv sync, no --locked)"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        log "check-only: would run 'uv sync' in $RECIPES"
        return 0
    fi
    if is_done synced && [ -x "$VENV/bin/python" ] && python_env_has_flashinfer; then
        log "the environment at $VENV is already synchronized"
        return 0
    fi
    (cd "$RECIPES" && run_logged uv sync)
    [ -x "$VENV/bin/python" ] || die "uv sync did not create $VENV/bin/python"
    python_env_has_flashinfer || die "the environment at $VENV has no flashinfer, so the checkpoint reader cannot load"
    mark_done synced
    gate_ok "environment synchronized at $VENV"
}

site_packages() {
    "$VENV/bin/python" -c 'import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec("flashinfer").origin).resolve().parent.parent)'
}

# Phase 7. The b12x checkpoint reader opens its own io_uring ring and has no
# fallback of its own; the patch gives it a positioned pread on the same refusal
# set the engine handles. It edits flashinfer sources inside the virtual
# environment, so a reinstall of flashinfer restores the unpatched source and this
# phase must run again: it re-checks the marker rather than a sentinel.
patch_flashinfer() {
    banner "7" "b12x checkpoint reader: positioned-pread fallback"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        log "check-only: would apply $PATCH_SOURCE to $VENV and verify '$PATCH_MARKER' in $PATCH_TARGET"
        return 0
    fi
    if [ "$PATCH_NEEDED" -eq 0 ]; then
        log "the probe found io_uring permitted, so the b12x reader needs no patch on this host"
        return 0
    fi
    [ -f "$PATCH_SOURCE" ] || die "the b12x patch is not at $PATCH_SOURCE. Restore $PATCH_NAME under scripts/patches/ in this branch, or pass --patch PATH. Nothing has been downloaded yet, so this costs no GPU time."
    local digest site source
    digest="$(sha256_of "$PATCH_SOURCE")"
    if [ "$digest" != "$PATCH_SHA256" ]; then
        die "$PATCH_SOURCE has sha256 $digest and this script expects $PATCH_SHA256. Fetch the patch again instead of editing it."
    fi
    log "patch $PATCH_SOURCE sha256 $digest matches"
    site="$(site_packages)"
    source="$site/$PATCH_TARGET"
    if [ ! -f "$source" ]; then
        die "the installed flashinfer has no $source, so the patch target is not where this script expects it. Find '_bounce.c' under $site and correct PATCH_TARGET."
    fi
    if grep -qF "$PATCH_MARKER" "$source"; then
        log "the installed $PATCH_TARGET already carries the fallback"
    else
        # -p1 strips the a/ and b/ prefixes of the patch, so the paths resolve
        # relative to site-packages.
        (cd "$site" && run_logged git apply -p1 --verbose "$PATCH_SOURCE")
        if ! grep -qF "$PATCH_MARKER" "$source"; then
            die "git apply reported success but $source does not contain '$PATCH_MARKER'. git apply prints 'Skipped patch' and exits 0 when the strip level does not match, so treat this as an unapplied patch: the export would fail with EPERM in the checkpoint reader."
        fi
    fi
    gate_ok "$PATCH_TARGET carries the fallback"
}

# The editable install is what makes the export run this checkout's code instead of
# the ignition package the sync installed from a git branch. Verification reads the
# resolved module path, because a plain 'uv run' re-syncs and replaces the editable
# install with the branch copy, which fails later with a missing internal API.
ignition_from_checkout() {
    local path
    path="$("$VENV/bin/python" -c 'import ignition; print(ignition.__file__)' 2>/dev/null)" || return 1
    case "$path" in
        "$ENGINE"/*)
            log "ignition resolves into the checkout: $path"
            return 0
            ;;
        *)
            log "ignition resolves outside the checkout: $path"
            return 1
            ;;
    esac
}

# heliopause records the SHA-256 of the helios and heliopause sources it was built
# from (heliopause/build.rs), and export_source_identity recomputes the same digest
# from a source tree. Equal digests mean the extension in $VENV was built from this
# checkout. One built from another revision imports without complaint and fails
# only during the export, after the download, so the digests are compared here.
heliopause_from_checkout() {
    local report
    if ! report="$("$VENV/bin/python" - "$ENGINE" <<'PY' 2>&1
import sys

import flare_heliopause

engine = sys.argv[1]
missing = [
    name
    for name in ("build_source_identity", "export_source_identity")
    if not hasattr(flare_heliopause, name)
]
if missing:
    raise SystemExit(
        "flare_heliopause has no " + ", ".join(missing) + ": the built extension "
        "does not match the checkout, so the io_uring fallback may be absent"
    )
built = flare_heliopause.build_source_identity()
for crate, path in (
    ("heliopause", engine + "/heliopause/src"),
    ("helios", engine + "/helios/src"),
):
    current = flare_heliopause.export_source_identity([path])
    if built.get(crate) != current:
        raise SystemExit(
            "flare_heliopause was built from " + crate + " sources with sha256 "
            + str(built.get(crate)) + " and " + path + " hashes to " + current
            + ": the built extension does not match the checkout, so the io_uring "
            "fallback may be absent"
        )
print(
    "flare_heliopause built from helios " + built["helios"] + " and heliopause " + built["heliopause"]
)
PY
)"; then
        log "$report"
        return 1
    fi
    log "$report"
    return 0
}

# Phase 8. heliopause is the extension the export calls into, so it is rebuilt from
# the checkout; the sync installed the git branch's copy of both packages. The
# sentinel records the commit, and the skip also requires the build identity to
# match the checkout, because an extension built from a stale source tree cannot be
# told apart from a current one by importing it.
install_editables() {
    banner "8" "engine packages from the checkout"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        log "check-only: would run 'uv pip install --no-deps -e $ENGINE' and 'uv pip install --no-deps $ENGINE/heliopause' into $VENV"
        return 0
    fi
    local head
    head="$(git -C "$ENGINE" rev-parse HEAD)"
    if [ "$(recorded editables)" = "$head" ] && ignition_from_checkout && heliopause_from_checkout; then
        log "the editable ignition and the heliopause build already come from $head"
    else
        run_logged uv pip install --python "$VENV/bin/python" --no-deps -e "$ENGINE"
        run_logged uv pip install --python "$VENV/bin/python" --no-deps "$ENGINE/heliopause"
        record editables "$head"
        heliopause_from_checkout || die "the heliopause extension installed into $VENV was built from sources other than $ENGINE, so the export would run without the io_uring fallback this branch adds and fail with EPERM where the container refuses ring setup. The digest comparison is above. Re-run this script; if it persists, install the checkout by hand with 'uv pip install --python $VENV/bin/python --no-deps $ENGINE/heliopause'."
    fi
    ignition_from_checkout || die "import ignition does not resolve into $ENGINE, so the export would run another revision's code. Re-run this script; if it persists, install the checkout by hand with 'uv pip install --python $VENV/bin/python --no-deps -e $ENGINE'."
    run_logged "$VENV/bin/python" -c 'import flare_heliopause; print("flare_heliopause:", flare_heliopause.__file__)'
    gate_ok "editable ignition and heliopause built from $head"
}

# Phase 9. Two compilations are unchecked until here: the patched C file, which the
# b12x loader builds on first use into a directory keyed by its source digest, and
# the Rust crate, whose tests are the only typecheck of the Linux fallback and need
# no GPU. Both run before any weight is read, so a broken patch or crate costs no
# download time.
compile_gate() {
    banner "9" "compile gate: b12x native loader and heliopause tests"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        log "check-only: would build the b12x loader module and run 'cargo test --locked --release --manifest-path $ENGINE/heliopause/Cargo.toml --lib'"
        return 0
    fi
    # The engine imports b12x.loader (ignition/preparation/remote_weights.py), and
    # flashinfer also exposes the same loader under its own namespace, so both names
    # are tried and the one that resolves is logged.
    if ! run_logged "$VENV/bin/python" -c '
import importlib

errors = []
for name in ("b12x.loader", "flashinfer.experimental.b12x.loader"):
    try:
        loader = importlib.import_module(name)
    except ImportError as error:
        errors.append(name + ": " + repr(error))
        continue
    native = getattr(loader, "_native", None)
    if native is None:
        errors.append(name + ": the module has no _native")
        continue
    print(
        "b12x loader module: "
        + name
        + " at "
        + str(getattr(loader, "__file__", "unknown"))
        + ": "
        + str(native.load())
    )
    break
else:
    raise SystemExit(
        "no b12x loader module imports, so the compiled checkpoint reader cannot be "
        "verified: " + "; ".join(errors)
    )
'; then
        die "neither b12x.loader nor flashinfer.experimental.b12x.loader imports from $VENV, so the patched b12x reader is unbuilt and the export would fail in the checkpoint reader. The import error is above, and no weight was downloaded."
    fi
    local libdir
    libdir="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
    # This pyo3 crate links the interpreter it was built for, which is what
    # .github/workflows/python-cpu.yml supplies for the same test job.
    if ! PYO3_PYTHON="$VENV/bin/python" \
        LD_LIBRARY_PATH="${libdir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        run_logged cargo test --locked --release --manifest-path "$ENGINE/heliopause/Cargo.toml" --lib; then
        die "the heliopause crate does not compile or its tests fail; the compiler errors are above. The export did not start and no weight was downloaded."
    fi
    gate_ok "b12x loader module builds and the heliopause tests pass"
}

# Flare's built-in cache paths are under $HOME. The file is written once so an
# operator can add a [publishing] identity to it without the next run overwriting it.
write_config() {
    if [ -f "$CONFIG_FILE" ]; then
        log "reusing the configuration at $CONFIG_FILE"
        return 0
    fi
    log "writing $CONFIG_FILE: every cache under $ROOT"
    cat >"$CONFIG_FILE" <<EOF
# Flare configuration for this preparation run.
#
# Every [paths] entry names a directory under $ROOT. The built-in defaults live
# under \$HOME, which on a rented host is usually the small root filesystem, and
# the checkpoint is 475.2 GiB.
#
# To sign the exported core with a durable identity, add:
#   [publishing]
#   signing_key = "/path/to/signing-key.pem"
#   namespace = "aexol"
#   official_source = "https://huggingface.co/<namespace>/<repository>"
# The three [publishing] entries are one publisher identity, and the repository
# in official_source sits under the namespace.
# A core signed by the development identity is loadable only where that identity's
# publisher profile exists, which a destroyed rental host does not leave behind.
[paths]
hub_cache = "$ROOT/huggingface/hub"
core_cache = "$ROOT/cores"
kernel_cache = "$ROOT/kernels"
EOF
}

# Print the value of KEY from the configuration's [publishing] section, and nothing
# when that section or that key is absent. The commented example the script writes
# into the configuration is not a setting, so only an uncommented assignment counts.
signing_value() {
    [ -f "$CONFIG_FILE" ] || return 0
    awk -v pattern="^$1[[:space:]]*=" '
        /^[[:space:]]*\[/ {
            header = $0
            gsub(/[][[:space:]]/, "", header)
            in_publishing = (header == "publishing")
            next
        }
        in_publishing {
            line = $0
            sub(/^[[:space:]]*/, "", line)
            if (line !~ pattern) {
                next
            }
            sub(pattern, "", line)
            sub(/^[[:space:]]*/, "", line)
            sub(/[[:space:]]*$/, "", line)
            gsub(/^["\047]|["\047]$/, "", line)
            print line
        }
    ' "$CONFIG_FILE" | tail -1
}

# A core signed by this host's development identity carries a publisher profile
# that exists only here, so it loads nowhere else once the rental is destroyed. The
# export therefore requires a configured [publishing] identity unless the operator
# asks for a development-signed core with --allow-dev-signing. The signing key is
# opened only to confirm it is a readable file; its contents are never logged.
# The engine builds one publisher identity from signing_key, namespace, and
# official_source, so the gate reads all three: a table naming only some of them
# stops the export with a KeyError rather than signing with the keys it has, and
# the publisher check requires official_source to sit under the same namespace.
check_signing_identity() {
    local signing_key namespace official_source missing repository source_prefix
    if [ "$ALLOW_DEV_SIGNING" -eq 1 ]; then
        gate_ok "signing: --allow-dev-signing, so the core is signed by this host's development identity and loads only where that identity exists"
        return 0
    fi
    signing_key="$(signing_value signing_key)"
    namespace="$(signing_value namespace)"
    official_source="$(signing_value official_source)"
    missing=""
    [ -n "$signing_key" ] || missing="signing_key"
    [ -n "$namespace" ] || missing="${missing:+$missing, }namespace"
    [ -n "$official_source" ] || missing="${missing:+$missing, }official_source"
    if [ -n "$missing" ]; then
        gate_fail "$CONFIG_FILE has no uncommented [publishing] $missing. The exporter builds one publisher identity from signing_key, namespace, and official_source, so a table naming only some of them aborts the export with a KeyError instead of signing with the keys it has. A core signed by this host's development identity carries a publisher profile that exists only here, so it loads nowhere else once this host is destroyed. Add all three values to $CONFIG_FILE, or pass --allow-dev-signing to export a core that loads only on this host."
        return 0
    fi
    if [ ! -r "$signing_key" ]; then
        gate_fail "$CONFIG_FILE names signing_key $signing_key, which is not a readable file. Place the key there or correct signing_key; this script neither creates nor writes a key."
        return 0
    fi
    source_prefix="https://huggingface.co/$namespace/"
    repository="${official_source#"$source_prefix"}"
    if [ "$repository" = "$official_source" ] || [ -z "$repository" ]; then
        gate_fail "$CONFIG_FILE names namespace $namespace with official_source $official_source. official_source must be https://huggingface.co/$namespace/<repository>: the publisher repository sits under the namespace it is signed with, and any other source fails the publisher check."
        return 0
    fi
    gate_ok "signing: [publishing] names signing_key $signing_key (readable), namespace $namespace, and official_source $official_source"
}

newest_core_entry() {
    local newest="" candidate
    for candidate in "$ROOT"/cores/models/*/*/; do
        [ -d "$candidate" ] || continue
        if [ -z "$newest" ] || [ "$candidate" -nt "$newest" ]; then
            newest="$candidate"
        fi
    done
    printf '%s' "${newest%/}"
}

# Phase 10. Every export invocation uses 'uv run --no-sync': a plain 'uv run'
# re-syncs the environment and replaces the editable engine with the git branch
# copy, which then fails inside the recipe with a missing internal API.
run_export() {
    banner "10" "export the prepared core"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        log "check-only: would run 'uv run --no-sync ignition export $MODEL_ALIAS ...' in $RECIPES"
        return 0
    fi
    if is_done exported; then
        log "a previous run recorded a completed export: $(recorded exported)"
        log "To export again, delete $(state_path exported) first."
        return 0
    fi
    write_config
    check_signing_identity
    check_space
    local existing
    existing="$(newest_core_entry)"
    if [ -n "$existing" ]; then
        log "an earlier attempt left a cache entry at $existing; the export reuses its weights and tuning results"
    fi
    local args=(
        ignition export "$MODEL_ALIAS"
        --gpus "0,1,2,3"
        --max-concurrency 32
        --prefill-chunk-size 4096
        --mtp-draft-tokens 7
        --speculative-token-capacity 128
        --speculative-graph-budget 64
        --expert-scale-compression csf
        --mla-compute-mode bf16
        --repo-id "$CHECKPOINT_REPO"
        --config "$CONFIG_FILE"
    )
    if ! (cd "$RECIPES" && run_logged uv run --no-sync "${args[@]}"); then
        die "the export failed; its output is above. Re-running this script resumes: the cached checkpoint, tuning results, and compiled forwards are reused."
    fi
    local entry
    entry="$(newest_core_entry)"
    if [ -z "$entry" ]; then
        die "the export reported success but no cache entry appeared under $ROOT/cores/models. Check core_cache in $CONFIG_FILE."
    fi
    record exported "$entry"
    gate_ok "export complete: $entry"
    banner "DONE" "prepared core at $entry"
    log "Operator steps this script does not run:"
    log "  convert: (cd $RECIPES && uv run --no-sync ignition convert $entry --form packed --output <packed>.safetensors)"
    log "  publish: upload the packed file with its publisher.json, one payload per revision"
    log "  serve:   flare run ORG/REPOSITORY@REVISION --gpus 0,1,2,3 (section 8)"
}

# The plan states whether the patch is present and unmodified: a missing or edited
# patch stops phase 7, after the checkout and the sync, instead of before them.
check_patch_source() {
    local digest
    if [ ! -f "$PATCH_SOURCE" ]; then
        gate_fail "the b12x patch is not at $PATCH_SOURCE. Restore $PATCH_NAME under scripts/patches/ in this branch, or pass --patch PATH."
        return 0
    fi
    digest="$(sha256_of "$PATCH_SOURCE")"
    if [ "$digest" != "$PATCH_SHA256" ]; then
        gate_fail "$PATCH_SOURCE has sha256 $digest and this script expects $PATCH_SHA256. Restore $PATCH_NAME from the branch instead of editing it."
        return 0
    fi
    log "patch:   available at $PATCH_SOURCE, sha256 matches"
}

print_plan() {
    banner "PLAN" "commands this run would execute"
    log "engine:  git clone --branch $ENGINE_BRANCH --depth 1 $ENGINE_URL $ENGINE"
    log "recipes: git clone $RECIPES_URL $RECIPES && git -C $RECIPES checkout $RECIPES_REV"
    log "sync:    (cd $RECIPES && uv sync)"
    log "patch:   (cd <site-packages> && git apply -p1 $PATCH_SOURCE)   [$PATCH_SHA256]"
    check_patch_source
    log "signing: [publishing] signing_key, namespace, and official_source are required in $CONFIG_FILE unless --allow-dev-signing is passed"
    check_signing_identity
    log "editable: uv pip install --python $VENV/bin/python --no-deps -e $ENGINE"
    log "heliopause: uv pip install --python $VENV/bin/python --no-deps $ENGINE/heliopause"
    log "rust gate: cargo test --locked --release --manifest-path $ENGINE/heliopause/Cargo.toml --lib"
    log "export:  (cd $RECIPES && uv run --no-sync ignition export $MODEL_ALIAS --gpus 0,1,2,3 \\"
    log "            --max-concurrency 32 --prefill-chunk-size 4096 --mtp-draft-tokens 7 \\"
    log "            --speculative-token-capacity 128 --speculative-graph-budget 64 \\"
    log "            --expert-scale-compression csf --mla-compute-mode bf16 \\"
    log "            --repo-id $CHECKPOINT_REPO --config $CONFIG_FILE)"
    log "cache paths: $CONFIG_FILE places hub_cache, core_cache, and kernel_cache under $ROOT"
    log "io_uring:   the probe returned $(recorded probe); the b12x patch is $([ "$PATCH_NEEDED" -eq 1 ] && printf 'required' || printf 'not required')"
}

main() {
    parse_args "$@"
    prepare_root
    trap 'on_error $LINENO' ERR
    trap 'log "interrupted by a signal; re-run with the same arguments to resume"; exit 130' INT TERM HUP
    log "=== export-deepseek-1214: root $ROOT, check-only $CHECK_ONLY, model $MODEL_ALIAS ==="
    configure_environment
    probe_io_uring
    phase_host_gates
    phase_tools
    if [ "$CHECK_ONLY" -eq 1 ]; then
        print_plan
        if [ "$GATE_FAILURES" -gt 0 ]; then
            log "=== check-only: $GATE_FAILURES gate(s) failed; see the GATE FAIL lines above ==="
            exit 1
        fi
        log "=== check-only: every gate passed; the run would continue with the plan above ==="
        exit 0
    fi
    clone_engine
    clone_recipes
    sync_python
    patch_flashinfer
    install_editables
    compile_gate
    run_export
    log "=== export-deepseek-1214 finished ==="
}

main "$@"
