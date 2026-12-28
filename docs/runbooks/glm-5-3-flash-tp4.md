# GLM-5.3-Flash TP4 prepared core

## Scope

This specification prepares, signs, publishes, and serves the GLM-5.3-Flash FP4
checkpoint `nvidia/GLM-5.3-Flash-FP4-Local` as a tensor-parallel-4 (TP4) runtime
core on four NVIDIA RTX PRO 6000 Blackwell GPUs (GB202, SM120, 96 GB each). The
declared serving configuration uses context 1,048,576 tokens, concurrency 4, and
a prefill chunk of 4,096 tokens, the `glm53` recipe default. Confirm recipe
capabilities with `ignition export glm-5.3-flash --help` before changing TP size,
context, concurrency, or prefill chunk.

| Parameter | TP4 value | Location |
|---|---|---|
| Recipe alias | `glm-5.3-flash` | `ignition export` positional argument |
| TP size and GPU ordinals | 4; `--gpus 0,1,2,3` | `--gpus` count sets rank count |
| Concurrency | 4 | `--max-concurrency 4` |
| Prefill chunk | 4,096 tokens (`glm53` default) | recipe declaration |
| Hub hardware revision | `gb202` | repository revision holding the payload |
| Served model name | `GLM-5.3-Flash` (or an alias) | `--served-model-name` |
| Publisher namespace | `aexol` | `[publishing]` in `~/.config/flare/config.toml` |

The io_uring policy in [io_uring and seccomp](#io_uring-and-seccomp) is a
property of the container runtime, not of the model.

## Prerequisites

- Four GPUs on one host with all 12 pairwise `nvidia-smi topo -p2p r` entries
  reporting `OK` and a CUDA IPC probe succeeding in `cuMemSetAccess`. Rental
  APIs do not expose P2P capability, so gate the host on this preflight before
  transferring a checkpoint.
- Root on Debian or Ubuntu with the GPUs visible inside the container runtime.
- At least 700 GB free disk on the preparation volume: the checkpoint download
  is about 165 GiB, the prepared cache entry peaks near 372 GB, and the packed
  output is 193,790,111,945 bytes (about 180.5 GiB), with a signed copy of
  comparable size. A 1000 GB volume accommodates the full sequence.
- External dependencies: this procedure requires an engine checkout at commit
  `d2b5c5f3` with pull references `217`, `218`, and `231` merged onto branch
  `glm53-prs`. That checkout carries `ignition/recipes/` and `uv.lock` and uses
  `flare/` as the serving crate (`flare/target/release/flare`). The recipes are
  taken from `local-inference-lab/hyperflare-recipes` commits `da037284` and
  `17bb3c4a`, which extract recipes and remove `uv.lock`. None of those engine
  commits, pull references, or recipe commits are part of this repository. The
  locked sync resolves `transformers` from git `1d9654e7` and
  `flashinfer-python[b12x]` from `local-inference-lab/flashinfer` at `e0f105b3`.
  On this repository's `main` branch the serving crate is `flare-cli/`, so the
  server binary is built with `cargo build --release --manifest-path flare-cli/Cargo.toml`
  and runs as `flare-cli/target/release/flare`.

```sh
git checkout -b glm53-prs d2b5c5f3
git fetch origin pull/217/head:pr-217 pull/218/head:pr-218 pull/231/head:pr-231
git merge --no-edit pr-217 pr-218 pr-231
apt-get install -y build-essential cmake ninja-build pkg-config protobuf-compiler \
  libssl-dev python3-dev python3-venv python3-pip liburing-dev curl ca-certificates \
  unzip zstd rsync
uv sync --locked --extra prepare --extra test
cargo build --release --manifest-path flare/Cargo.toml
uv pip install --python .venv/bin/python --no-deps ./heliopause
```

Install `uv` and `rustup` before these commands. Preparation depends on the
external `glm53-prs` merges for width-one round decoding, shared sparse draft
selection, and head projection tuning; see [core principles](../core-principles.md)
for the boundary between recipe code and Helios.

## io_uring and seccomp

Probe syscall 425 (`io_uring_setup`) in the target container before downloading
the checkpoint. A permitted call returns a ring file descriptor, which the probe
closes; a denied call returns `-1` with the cause in `errno`.

```sh
.venv/bin/python - <<'PY'
import ctypes, errno, os
libc = ctypes.CDLL(None, use_errno=True); params = ctypes.create_string_buffer(120)
fd = libc.syscall(425, 8, ctypes.byref(params))
print("fd", fd) if fd >= 0 else print(errno.errorcode.get(ctypes.get_errno(), ctypes.get_errno()))
if fd >= 0: os.close(fd)
PY
```

Docker's default seccomp profile on rented containers refuses `io_uring_setup`
with `EPERM`, and the instance-create API exposes no seccomp, ulimit, or
image-login override. When the probe returns `EPERM`, `EACCES`, `ENOSYS`, or
`EOPNOTSUPP`, both preparation ring users need aligned positioned I/O:

1. **b12x checkpoint reader.** Apply
   [scripts/patches/b12x-bounce-pread.patch](../../scripts/patches/b12x-bounce-pread.patch)
   in the installed `flashinfer` package (target
   `flashinfer/experimental/b12x/loader/_bounce.c`). On refusal of
   `io_uring_queue_init`, ring readiness becomes false and `bounce_execute`
   performs synchronous positioned `pread` into the same registered bounce
   slots, preserving slot ownership and release semantics. Re-apply after any
   `uv sync` or reinstall of `flashinfer-python`; the native module's cache key
   hashes the C sources under `$XDG_CACHE_HOME/b12x/loader/<digest>/`, so a
   rebuilt module takes effect only in a fresh process.
2. **Heliopause export writer.** `heliopause/src/export/io.rs` on this
   repository's `main` classifies the same four errno values with
   `io_uring_denied` and
   transfers batch jobs with `pread`/`pwrite` on the same `O_DIRECT`
   descriptors, retrying `EINTR` and rejecting unaligned partial transfers. On
   the external `d2b5c5f3` engine checkout, apply the externally distributed
   `hf-iouring-fallback.patch` from the private Hub repository
   `aexol/flare-prep-assets` (heliopause commit `2f464825`) and reinstall
   `./heliopause`; that patch is an external dependency of the older engine.

Serving loads weights through `helios/src/async_transfer/io_backend.rs`, which
falls back to a positioned-read backend on the same four refusal codes. The
disk-backed Engram reader (`helios/src/engram/reader.rs`) and the Selene disk
tier (`selene/src/disk.rs`) open their own rings without that fallback; the
GLM-5.3-Flash core declares `language_model_only=True` and uses neither.
Behavior of those two disk paths on a seccomp-filtered host is not qualified.

## Publisher identity

Create the long-lived signing identity before the first export. A packed
package stores only the signer fingerprint, and signing a payload again
requires the source publisher profile; an identity lost with an export host
leaves the package unloadable. Archive `publisher.json` off-host.

Headless rented hosts have no TTY for `ignition keygen`, which prompts for a
passphrase; generate an unencrypted Ed25519 PKCS#8 PEM key at mode `0600` with
`cryptography` and write `publisher.json` with the matching public key. The
loader accepts an unencrypted PKCS#8 PEM and prompts only when the header is
`-----BEGIN ENCRYPTED PRIVATE KEY-----`. Set `[publishing]` in
`~/.config/flare/config.toml`:

```toml
[publishing]
signing_key = "<path>/signing-key.pem"
namespace = "aexol"
official_source = "https://huggingface.co/aexol/GLM-5.3-Flash-HYPERFLARE-TP4"
```

See [production signing](../signing.md) for profile format and rotation.

## Export and convert

Package assembly keeps a file handle and a cache lease for every rank's weight
payloads until publication finishes, so raise the open-file soft limit within
its hard limit:

```sh
ulimit -Sn 65536
.venv/bin/ignition export glm-5.3-flash --gpus 0,1,2,3 --max-concurrency 4
```

`ignition export` signs the payload in one pass using `[publishing]`; no
separate `ignition sign` invocation is needed. `--reuse-weights` reuses cached
weight hashes and layouts when the checkpoint revision, TP size, architecture,
and weight layouts match; otherwise run a full export. Keep the checkpoint and
tuning caches between exports so kernel tuning and forward compilation are
reused.

The export publishes a cache entry under
`~/.cache/flare/packages/models/nvidia_2FGLM-5.3-Flash-FP4-Local/<entry>`.
Convert it to one packed file without a GPU or signing key; the signature
survives conversion:

```sh
.venv/bin/ignition convert CACHE_ENTRY --form packed --output model.safetensors
```

## Publish

Create the Hub repository private and keep it private until the packed
artifact has been downloaded and served. Upload the packed payload with `hf
upload` over Xet: plain LFS rejects individual files above 50 GB, while Xet
accepts the ~180.5 GiB payload and deduplicates retries if an upload stalls at
the `Validating` phase.

Repository `aexol/GLM-5.3-Flash-HYPERFLARE-TP4` uses this layout:

| Revision | Contents |
|---|---|
| `gb202` | `model.safetensors` and `publisher.json` |
| `main` | `README.md`, `LICENSE.md`, `CREDITS.md`, `publisher.json` |

Keep one payload file per revision so package resolution is unambiguous.
`publisher.json` is fetched from `main` on every online load and must list the
signing key under the publisher namespace; upload it unchanged from the
identity created above. Copying a payload blob to another revision uses
`huggingface_hub.CommitOperationCopy` in a client-side script, since no Flare
command performs that copy. The README states TP size, context, concurrency,
prefill chunk, GPU architecture, and the serving command.

## Serve

The serving TP size is the `--gpus` count and must equal the core's local rank
count. `--tensor-parallel` selects which prepared deployment to download and
does not change the serving rank count.

The serving image `ghcr.io/aexol/flare:sha-bfabac923aa4` (`linux/amd64`) is
built by [.github/workflows/container-image.yml](../../.github/workflows/container-image.yml)
from the external fork branch `fix/kernel-attribute-noop-writes`; that image is
an external dependency. Its loader reads kernel-node attributes with
`cuGraphKernelNodeGetAttribute` and skips writes whose values already match or
whose getter refuses, never skipping cooperative attribute id 2. The external
`d2b5c5f3` exporter writes attribute ids 1, 2, 4, 5, 8, 9, and 10
unconditionally (zero-filled when never captured) plus id 11 when the export
driver's probe succeeded. Driver 580.95.05 rejects those
unconditional writes during `Prepare execution`; drivers 580.196.07 and
615.71.09 accept them. This repository's `main` carries only the narrow
all-zero attribute-11 skip in `helios/src/runtime_core/mod.rs`, so pair
main-branch binaries with a driver that accepts the remaining writes.

The cold-start profile's start command performs this sequence:

1. Echo a start marker to the log.
2. Install `openssh-server` and `openssh-client` with 180 s apt timeouts,
   create `/run/sshd`, append the platform-provided `SSH_PUBLIC_KEY` to
   `authorized_keys`, and start `sshd -p 22` in the background to restore exec
   access for owner tools.
3. Require the platform-injected `AAI_KEY` (`[ -n "$AAI_KEY" ] || exit 1`) and
   write it to `/tmp/flare-api.key` for `--api-key-file`; without a key the
   serving port would be public.
4. Write the Hub access token to a file for `--token-file` (omitted for public
   repositories), and download `publisher.json` from
   `https://huggingface.co/aexol/GLM-5.3-Flash-HYPERFLARE-TP4/resolve/main/publisher.json`
   for `--publisher-keys`.
5. Start the server, with the two `--dangerously-*` values naming the same key
   fingerprint and publisher namespace:

```sh
flare run aexol/GLM-5.3-Flash-HYPERFLARE-TP4@gb202 \
  --publisher-keys <path>/publisher.json --token-file <path>/token \
  --api-key-file /tmp/flare-api.key \
  --gpus 0,1,2,3 --host 0.0.0.0 --port 8000 \
  --served-model-name GLM-5.3-Flash --max-concurrency 4 \
  --scheduler-policy balanced --kv-cache-limit memory --bypass-performance-check \
  --dangerously-approve-key <fingerprint> --dangerously-accept-publisher aexol
```

Stop with SIGINT or SIGTERM and wait for the native replay drain to release
GPU memory before restarting or reusing the host.

## Verification

Verify the packed Hub artifact by downloading the packed file and serving that
file rather than a directory-form core, passing `--token-file <path>` while
the repository is private. A cold start from the ~180.5 GiB packed file reads
for several minutes; allow about 10 minutes before treating it as stalled.
Make the repository public only after this check passes, then load once more by
repository ID (`flare run ORG/MODEL@gb202`).

Startup checks for a READY instance:

| Check | Expected result |
|---|---|
| Acquire core | ~180.5 GiB at public-Hub download speed |
| Load weights | OK; 4 ranks, SM120 |
| Prepare kernels and execution | OK; concurrency 4 |
| Allocate cache | ~174 GiB, ~27.6M KV tokens, 1,048 shared snapshot slots |
| Start server | `http://0.0.0.0:8000`, `max_model_len` 1048576 |

Request checks:

| Check | Pass condition |
|---|---|
| `GET /v1/models` | Served name present with `max_model_len` 1048576 |
| Chat completion | Non-empty `content` plus separate `reasoning_content` |
| Needle in context | Exact token planted in a long prompt is returned |
| Tool call | `tool_calls` present with `finish_reason` `tool_calls` |
| Concurrency 4 | Four simultaneous requests all correct |

Platform integration: the team-owned serving profile targets base slug
`glm-5-3-flash-cold-flare`; each start materializes a team-private model row
whose slug appends the last eight characters of the team ID, bound through
`cold_start_runs.user_model_id`. Keep `healthProbePath=/v1/models` and
`--api-key-file`: the platform proxy recomputes the per-run HMAC-derived
`AAI_KEY` through the model row's `apiKeyFromRunEnv` flag. The chat picker's
runtime badge resolves runs by `profile.targetUserModelSlug`, so a
derived-slug row shows idle while warm; do not retarget the profile at the
derived slug, because the next start appends another suffix.

## Qualification scope and external dependencies

The request checks above establish correctness of those request shapes only;
no throughput, latency, or memory-efficiency qualification is claimed.
Contexts below 1,048,576 tokens, concurrency above 4, image inputs, and GPU
architectures other than SM120 are not qualified here. The `glm53-prs` engine
checkout, `local-inference-lab/hyperflare-recipes` commits, PR refs `217`,
`218`, and `231`, the private `hf-iouring-fallback.patch`, and the
`ghcr.io/aexol/flare:sha-bfabac923aa4` image are all external to this
repository. Incorporating equivalent recipe or Protobuf/core-contract changes
into this repository requires explicit written approval from project owner
Luke Alonso (`lalonso@gmail.com`) per [core principles](../core-principles.md).
