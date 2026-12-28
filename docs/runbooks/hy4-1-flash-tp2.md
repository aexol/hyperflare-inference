# Hy4.1-flash TP2 prepared core

## Scope

This specification prepares, signs, publishes, and serves the Hy4.1-flash NVFP4
checkpoint `timbuksu/Hy4.1-flash-NVFP4-FLARE-src` at revision
`1aa47c201b41311fb0c8af4eb3c8c091347d48c0` as a single-host tensor-parallel-2
(TP2) runtime core on two NVIDIA RTX PRO 6000 Blackwell GPUs (SM120, 96 GB
each). The declared serving configuration uses context 1,048,576 tokens,
concurrency 8, prefill chunk 4,096 tokens, four auxiliary embedding (Engram)
tables, and DFly2 speculative decoding. The published core is
`aexol/Hy4.1-flash-NVFP4-FLARE-TP2`.

## Prerequisites

- Two RTX PRO 6000 (S/WS/Max-Q) 96 GB GPUs with a CUDA driver whose
  `cuda_max_good` is at least `13.4`, at least 128 GB host RAM, and at least
  400 GB disk. `nvidia-smi topo -p2p r` and CUDA IPC are not required at TP2;
  `--bypass-performance-check` skips the host PCIe and bandwidth gate.
- Base container image `nvidia/cuda:13.5.1-devel-ubuntu24.04`. That image has
  no `python3`; install it before starting the readiness listener.
- Package dependencies: `build-essential cmake ninja-build pkg-config
  protobuf-compiler libssl-dev python3-dev python3-venv liburing-dev curl
  ca-certificates unzip zstd rsync git`, plus `uv` and `rustup`, then
  `uv sync --extra test` in the recipes checkout. The checkpoint download
  (131.3 GB, 30 shards) and exported directory-form core (129 GB) fit in a
  400 GB volume.
- External dependencies: this procedure requires the recipes fork
  `aexol/hyperflare-recipes` branch `hy4-flash-tp2` (fork of
  `timothysu/hyperflare-recipes` `hy4-flash` at commit `cc92c0cf`), the engine
  `timothysu/hyperflare-inference` branch `hy4-flash` at commit `c07cd2c3`, and
  `flashinfer-python` from `local-inference-lab/flashinfer` main at commit
  `94cd1e3c7`. Those forks and commits are not part of this repository. The
  external recipes branch carries Protobuf and core-contract extensions that
  require explicit written approval from project owner Luke Alonso
  (`lalonso@gmail.com`) before incorporation into this repository; see
  [core principles](../core-principles.md).

## External TP2 recipe contract

The external recipes branch `hy4-flash-tp2` implements single-host TP2
preparation across `hyperflare_recipes/recipes/hy4_flash/`:

| File | TP2 behavior |
|---|---|
| `bootstrap.py` | `PreparationConfig` accepts one or two distinct CUDA devices; `prepare_rank` sets `world_size = len(devices)`, shards with `TensorParallelShard(rank, world_size)`, requires an established control group for `world_size > 1`, and builds `CollectivePreparation`, an all-reduce runtime (`max_tokens` rows by `routed_expert_hidden_size`), a vocabulary all-gather runtime (`max_rows=config.decode_tokens`, `VOCABULARY * 2` columns for FP32 logits or `VOCABULARY` for BF16, with a separate BF16 draft channel), and page sizing from the minimum device memory across ranks. `world_size` enters the identity payload and workload schema `hy4-flash-tp2-v1`. |
| `moe.py` | `PreparedLatentMoE` takes `runtime`/`coordinator`; `PreparedAllReduce` (`<name>.experts_reduce`) reduces routed-expert partial latents into `MoEScratch.latent_reduced` before `up_proj`; shared-expert overlap autotune is disabled when a collective runtime is present. |
| `weights.py` | `Hy4WeightLoader` accepts `world_size` 1 or 2; `_local_expert_intermediate` partitions the routed-expert intermediate from 1536 to 768 per rank with alignment 16 and passes `intermediate_range` to `load_fp4_experts`; scale scratch widths follow the local intermediate. |
| `decoder.py`, `dfly.py` | `PreparedLayer`/`PreparedDecoder` forward `runtime`/`coordinator`; local vocabulary width comes from `last - first` of `padded_partition`; `PreparedDFlySpeculativeRound` receives the BF16 draft gather channel and a sampling broadcast that keeps draft acceptance identical across ranks. |
| `recipe.py` | `prepare()` accepts `plan.world_size` 1 or 2 on one host; `world_size > 1` calls `ignition.preparation.rank_group.prepare_group(snapshot, config, prepare_rank, ...)`. `RECIPE.ranks` and `plain_ranks` include key `2` with the TP1 rank costs, because the MLA latent KV cache and continuation state replicate per rank while only the routed-expert intermediate is split. |
| `scripts/hy4_tp2_export.sh` | One-shot export host script: readiness listener, apt dependencies, `uv`, `rustup`, `uv sync --extra test`, the three patches in [io_uring and seccomp](#io_uring-and-seccomp), heliopause rebuild, signing identity from `PUB_B64`/`KEY_B64`, `ignition export ... --gpus 0,1 --max-concurrency 8 --verbose`, then `sleep infinity`. |

The cold-start readiness probe POSTs `/v1/chat/completions` and requires
`choices` in a 200 response. Before export begins, start a small Python
listener on port 8000 that answers `GET /v1/models` and
`POST /v1/chat/completions` with a `choices` body; otherwise the container
reaches the readiness timeout without serving.

## io_uring and seccomp

The container's Docker seccomp profile refuses `io_uring_setup` (`EPERM`).
Probe raw syscall 425 in the container before starting preparation; a
permitted call returns a ring file descriptor to close, and a denied call
returns `-1` with `errno` set. The fallback set covers `EPERM`, `EACCES`,
`ENOSYS`, and `EOPNOTSUPP`.

- **b12x checkpoint reader.** The external recipes branch applies
  `scripts/b12x-bounce-pread.patch` (equivalent to this repository's
  [scripts/patches/b12x-bounce-pread.patch](../../scripts/patches/b12x-bounce-pread.patch))
  to `flashinfer/experimental/b12x/loader/_bounce.c`. On refused ring setup,
  `bounce_execute` performs synchronous positioned `pread` into the registered
  bounce slots. Re-apply after any re-sync; the native module cache key hashes
  the C sources, so a fresh process loads the rebuilt module.
- **Heliopause export writer.** On this repository's `main` branch,
  `heliopause/src/export/io.rs` classifies the same four refusal codes with
  `io_uring_denied` and falls back to `pread`/`pwrite` on the same `O_DIRECT`
  descriptors, retrying `EINTR` and rejecting unaligned partial transfers.
  The external engine branch instead uses
  `scripts/heliopause-io-uring-fallback.patch`: rebuild with
  `cargo build --release --features "server extension-module"` inside
  `<engine>/heliopause` in the uv git checkout and copy
  `target/release/libflare_heliopause.so` over the installed
  `site-packages/flare_heliopause/flare_heliopause.cpython-312-x86_64-linux-gnu.so`.
- **Forward compile.** The external recipes branch applies
  `scripts/b12x-varlen-symbolic-handle.patch` to the b12x varlen fake impl so
  a symbolic `SymInt` plan handle returns early while the strict integer check
  remains in the real execution path.

Serving needs none of these export patches: async core-load transfers fall
back through `helios/src/async_transfer/io_backend.rs`, and
`--embedding-table-storage ram` avoids the disk-backed Engram reader
(`helios/src/engram/reader.rs`), which opens its own ring without fallback.
Disk-backed Engram serving on a seccomp-filtered host is not qualified for
this core.

## Publisher identity and export

The Aexol publishing identity uses `namespace = "aexol"`,
`official_source = "https://huggingface.co/aexol/Hy4.1-flash-NVFP4-FLARE-TP2"`,
and a 0600 unencrypted PKCS#8 PEM signing key at
`~/.config/flare/signing/aexol/signing-key.pem`, configured under
`[publishing]` in `~/.config/flare/config.toml`. The public
`publisher.json` carries `name: Aexol`, `namespace: aexol`,
`development: false`, and key fingerprint
`d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c`.
The creation profile supplies the key and profile through `KEY_B64` and
`PUB_B64`. Archive the key and `publisher.json` off-host; a packed core
records only the fingerprint, and re-signing requires the source profile.
See [production signing](../signing.md).

Run the export from the recipes checkout with `--no-sync` so the editable
engine checkout is retained:

```sh
uv run --no-sync ignition export \
  timbuksu/Hy4.1-flash-NVFP4-FLARE-src@1aa47c201b41311fb0c8af4eb3c8c091347d48c0 \
  --gpus 0,1 --max-concurrency 8 --verbose
```

`ignition export` signs the core in one pass. The directory-form core under
`~/.cache/flare/cores/models/timbuksu_2FHy4.1-flash-NVFP4-FLARE-src/<entry>`
contains `model.safetensors` (metadata envelope), `weights/tp2/rank-0` and
`weights/tp2/rank-1`, `weights/engram-0..3`, and
`deployments/gb202-tp2/rank-0` and `rank-1` (138,206,616,166 bytes total).
Convert the cache entry to a single packed file with
`ignition convert CACHE_ENTRY --form packed --output model.safetensors` when
a one-file upload is required; conversion preserves signatures and needs no
GPU or signing key.

## Publish

Publish to the public, ungated Hub repository
`aexol/Hy4.1-flash-NVFP4-FLARE-TP2`:

1. Upload the exported core directory to `main`: `model.safetensors`,
   `weights/tp2/rank-{0,1}/*`, `weights/engram-0..3-weights|scales`, and
   `deployments/gb202-tp2/rank-{0,1}`.
2. Upload the checkpoint's small files to `main`: `config.json`,
   `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
   `generation_config.json`, `processor_config.json`, `LICENSE`, and
   `publisher.json`.
3. Upload `README.md` with discovery tags and serving instructions per
   [production signing](../signing.md#make-a-core-discoverable-on-hugging-face).
4. Create branch `gb202` at the `main` head. `flare run` resolves `@gb202` by
   default, so a repository without that branch fails core resolution.

`publisher.json` at the root of `main` must list the signing key under the
publisher namespace; online loads fetch it on every acquisition.

## Serve

Use a serving image built from the same engine revision as the core so the
captured graphs and loader match. The published image
`ghcr.io/aexol/flare:sha-1d9ef54b9384` is built by
[.github/workflows/container-image.yml](../../.github/workflows/container-image.yml)
from the external fork branch `fix/hy4-flash-tp2-serving` on engine commit
`c07cd2c3`; that branch is an external dependency. After writing `$AAI_KEY`
to `/tmp/flare-api.key`, writing the base64-decoded publisher profile to
`/tmp/aexol-publisher.json`, and creating `/workspace/flare-cores`, the
cold-start profile's `startCommand` runs:

```sh
flare run aexol/Hy4.1-flash-NVFP4-FLARE-TP2 \
  --gpus 0,1 --host 0.0.0.0 --port 8000 --core-cache /workspace/flare-cores \
  --served-model-name hy4-1-flash-tp2-flare --max-concurrency 8 \
  --api-key-file /tmp/flare-api.key --embedding-table-storage ram \
  --publisher-keys /tmp/aexol-publisher.json \
  --dangerously-approve-key d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c \
  --dangerously-accept-publisher aexol --bypass-performance-check
```

On a host whose trust store already pins the key and namespace, omit the two
`--dangerously-*` flags per [CLI design](../cli-design.md#signing-and-local-development).

Cold-start profile parameters:

| Field | Value |
|---|---|
| Scope | GLOBAL, enabled; target row `hy4-1-flash-tp2-flare` |
| Docker image | `ghcr.io/aexol/flare:sha-1d9ef54b9384` |
| GPUs | 2 (`RTX PRO 6000 S/WS/Max-Q`), `minVramGb 93`, `minHostRamGb 128`, `diskGb 300` |
| Offer filters | `minInetDownMbps 3000`, `minCudaVersion 13.4`, price cap `$6/h` |
| Timeouts | `readyTimeoutSec 5400`, `maxRuntimeHours 10`, `idleTimeoutMinutes 90` |
| Listener | exposed port 8000, `healthProbePath=/v1/models`, `authMode: AAI_KEY` |
| Model row | `coldStartEnabled: true`, `contextWindow: 1048576`, `supportsImages: true`, `apiKeyFromRunEnv: true`, `modelKind: CHAT` |

The GLOBAL target row must be targeted by exactly one enabled GLOBAL profile;
disable the creation profile after publishing. Stop serving with SIGINT or
SIGTERM and wait for the replay drain to release GPU memory.

## Verification

Startup checks for a READY instance, both from a local core directory and
after downloading the ~138 GB core from the Hub into `--core-cache`:

| Check | Expected result |
|---|---|
| Verify core | 4 signatures; deployment `gb202-tp2` resident |
| Verify stored data | 4.7 GiB |
| Prepare model | 2 ranks, GPUs 0/1 SM120 |
| Allocate model memory | ~99.3 GiB GPU, 0.0 GiB host |
| Load weights | ~95.7 GiB |
| Prepare kernels and execution | 9,170 kernels, concurrency 8, 110 graphs uploaded |
| Prepare embedding tables | ~33.2 GiB in RAM |
| Allocate cache | ~89.1 GiB, ~5.76M KV tokens, ~2,283 shared snapshot slots |
| Start server | HTTP listener on port 8000 |

Verify Hub serving with
`flare run aexol/Hy4.1-flash-NVFP4-FLARE-TP2` and check the readiness probe
`GET /v1/models` plus a streamed `POST /v1/chat/completions` response.
Through the platform proxy, run the same benchmark harness for both served
configurations. This is a platform owner-tool invocation rather than a local
shell command:

```text
owner_bench --model_slug hy4-1-flash-tp2-flare --suite all --max_tokens 256 --concurrency 1,8,32
```

## Qualification scope and external dependencies

Throughput and latency numbers are outside the scope of this specification;
compare configurations only with the same harness, prompt suite, output cap,
concurrency levels, GPU SKU, and stream counts. Image requests, outputs above
256 tokens, drafted-versus-undrafted losslessness, and long-context prefill
beyond the suite's ~6k-token prompt are not qualified here. The idle timeout
does not stop a Flare run because there is no vLLM-style idle counter; use
`maxRuntimeHours` or destroy the run explicitly.

The external `hy4-flash-tp2` recipes branch, `timothysu/hyperflare-inference`
branch `hy4-flash`, FlashInfer commit `94cd1e3c7`, the three recipe patches,
and `ghcr.io/aexol/flare:sha-1d9ef54b9384` are external dependencies. The
recipe and engine changes alter Protobuf/core contracts and require written
owner approval from Luke Alonso (`lalonso@gmail.com`) before incorporation
into this repository.
