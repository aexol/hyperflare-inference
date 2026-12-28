# Qwen4-35B-A3B TP2 prepared core

## Scope

This specification prepares, signs, publishes, and serves the Qwen4-35B-A3B
NVFP4 checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4` at revision
`42496ec4a707b56858943534cf3cd5b5aab93f15` as a tensor-parallel-2 (TP2)
runtime core on two NVIDIA Blackwell workstation GPUs. The declared core
geometry uses context 1,048,576 tokens, `max_concurrency` 8, `prefill_chunk`
4,096, and vocabulary 248,320. The core includes speculative decoding through
a draft head declared in the recipe, with 117 graph variants (48 without the
draft head). The published core is `aexol/Qwen4-35B-A3B-HYPERFLARE-TP2`.

## Prerequisites

- Two RTX PRO 6000 Blackwell Workstation Edition GPUs (97,887 MiB each, compute
  capability 12.0) and a driver in the 615.x band. Driver 580.95.05 fails
  graph preparation with `cuGraphKernelNodeSetAttribute EINVAL` on this code
  base.
- The CUDA toolkit on the export host: the KV codec kernel is compiled with
  `nvcc`, and the `nvcc --version` string enters the cubin cache key.
- At least 365 GB host RAM and 400 GB disk. The shared PLE embedding table is
  20.5 GB and the staged publishing tree is 47.3 GB (48,229,305,766 bytes for
  the public repository payload).
- External dependencies: this procedure requires engine commit `cb191a9`
  (upstream pull request #709) plus a 12-file local FP8-PLE patch, and recipes
  commit `d248db6` plus the recipe edits for FP8 PLE tables and speculative
  decoding, including the fused draft-expert split and the reference
  `mtp_feedback` fusion in `qwen38/mtp.py`. Neither the local FP8-PLE patch
  nor the recipe edits are part of this repository. They alter Protobuf and
  core-contract behavior and require explicit written approval from project
  owner Luke Alonso (`lalonso@gmail.com`) before incorporation; see
  [core principles](../core-principles.md).

## Environment

```sh
git clone https://github.com/NVIDIA/hyperflare-inference engine && cd engine
git checkout cb191a9
# apply the external FP8-PLE patch, then build the extension
cargo build --release --manifest-path heliopause/Cargo.toml
cp heliopause/target/release/libflare_heliopause.so \
   "$VENV/lib/python3.12/site-packages/flare_heliopause/flare_heliopause.cpython-312-x86_64-linux-gnu.so"

git clone https://github.com/local-inference-lab/hyperflare-recipes recipes && cd recipes
git checkout d248db6
uv sync --locked
uv pip install --no-deps --force-reinstall -e /path/to/engine/heliopause -e /path/to/engine
```

`uv sync --locked` is used without `--extra prepare`, because `ignition[prepare]`
is a base dependency at this recipes revision. Three rules govern the
environment:

- Always export with `uv run --no-sync`. A plain `uv run` re-synchronizes the
  venv against `uv.lock` and replaces the editable engine checkout with the
  locked git revision. Confirm the active engine with
  `python -c "import ignition; print(ignition.__file__)"`; it must point into
  the checkout.
- `uv pip install -e heliopause` can reuse a cached wheel without rebuilding
  the Rust extension. Build with `cargo build --release` and copy the `.so`
  into site-packages after changing heliopause.
- The recipes checkout must carry the speculative-decoding support: the fused
  draft-expert declaration and load-time split, plus the reference
  `mtp_feedback` fusion in `qwen38/mtp.py`. Without those edits the export
  rejects the checkpoint or cannot draft.

## io_uring and seccomp

Docker seccomp on rented containers denies `io_uring_setup` with `EPERM`
although `/proc/sys/kernel/io_uring_disabled` is 0 and the process is root.
Probe raw syscall 425 (`io_uring_setup`) before transferring the checkpoint; a
denied call returns `-1` with `errno` set. Both preparation ring users fall
back on `EPERM`, `EACCES`, `ENOSYS`, and `EOPNOTSUPP`:

- **b12x checkpoint reader.** Apply this repository's
  [scripts/patches/b12x-bounce-pread.patch](../../scripts/patches/b12x-bounce-pread.patch)
  to `flashinfer/experimental/b12x/loader/_bounce.c` in the venv. Ring
  readiness becomes false and `bounce_execute` performs synchronous positioned
  `pread` into the same registered bounce slots. Re-apply after any `uv sync`
  reinstall; the native module cache key hashes the C sources under
  `$XDG_CACHE_HOME/b12x/loader/<digest>/`, so a fresh process loads the
  rebuilt module.
- **Heliopause export writer.** On this repository's `main` branch,
  `heliopause/src/export/io.rs` classifies the same four errno values with
  `io_uring_denied` and transfers batch jobs with `pread`/`pwrite` on the same
  `O_DIRECT` descriptors, retrying `EINTR` and rejecting unaligned partial
  transfers. On the external `cb191a9` engine checkout, apply the equivalent
  positioned-I/O fallback for `DirectRing::transfer` and rebuild the
  heliopause extension as shown in [Environment](#environment).

Serving uses `--embedding-table-storage ram` to avoid the disk-backed Engram
reader (`helios/src/engram/reader.rs`), which opens its own io_uring ring
without fallback. Core-load async transfers fall back through
`helios/src/async_transfer/io_backend.rs`. Disk-backed Engram serving on a
seccomp-filtered host is not qualified for this core.

## Recipe geometry and export

The external recipe edits declare the FP8 PLE table encoding and the draft
head. Checkpoint validation derives the expected tensor set from the
checkpoint's quantization declaration: `hf_quant_config.json` supplies the
stored format for `shared_expert` projections, `.k_scale` and `.v_scale` are
excluded from unmapped tensors because the prepared KV codec does not consume
them, and the fused, unquantized draft MLP experts
(`mtp.layers.0.mlp.experts.gate_up_proj` `(256, 1024, 2048)` BF16 and
`down_proj` `(256, 2048, 512)` BF16) are split per expert and quantized to the
prepared draft layout of packed U8 with one F8_E4M3 scale per group of 16 and
one F32 global scale. Draft weights are 1,717,249,536 bytes and the shared PLE
table is 20,480,462,848 bytes.

`gate_up_proj` stores `[gate; up]`, matching ModelOpt's packing and vLLM's
`silu(x[:d]) * x[d:]`. b12x's `w13`/`w31` names invert that order, so validate
draft acceptance counters after serving, not only response text.

There is no speculation or draft flag on the export CLI. The draft declaration
in `QWEN4_35B_RECIPE` and the `hidden_size` 2048 reference `mtp_feedback`
fusion select the 117-variant catalog:

```sh
uv run --no-sync ignition export \
  local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4a707b56858943534cf3cd5b5aab93f15 \
  --gpus 0,1 --max-concurrency 8 --verbose
```

`ignition export` signs the core in one pass. Convert a cache entry to packed
form with `ignition convert CACHE_ENTRY --form packed --output
model.safetensors` when a one-file artifact is needed; conversion preserves
the signature and requires no GPU or signing key.

## Publishing and trust

The publishing identity uses namespace `aexol`, fingerprint
`d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c`, and
`development: false`. The signing key is an unencrypted Ed25519 PKCS#8 PEM at
mode `0600` and `publisher.json` holds its public half, both outside source
control. Headless hosts cannot use `ignition keygen`, which encrypts the key
with a passphrase and requires a TTY; generate the PEM and profile
programmatically and configure `[publishing]` (`signing_key`, `namespace`,
`official_source`) in `~/.config/flare/config.toml`. See
[production signing](../signing.md).

The public repository `aexol/Qwen4-35B-A3B-HYPERFLARE-TP2` holds
`publisher.json` at the root of `main`, the signed core (`model.safetensors`,
`weights/tp2/rank-{0,1}/*`, `weights/engram-0-weights.safetensors`,
`deployments/gb202-tp2/*`), the license, and the checkpoint's config,
tokenizer, and remote-code files. Verify `official_source` and `license.link`
resolve after every re-export:

```sh
flare inspect <core-dir> --publisher-keys publisher.json
```

## Serve and verify

Serve a local core directory with:

```sh
flare run <core-dir> \
  --dangerously-approve-key d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c \
  --dangerously-accept-publisher aexol \
  --gpus 0,1 --max-concurrency 8 --embedding-table-storage ram \
  --bypass-performance-check
```

Speculation needs no serving flag because the draft graphs are part of the
core. `--bypass-performance-check` skips the host clock and bandwidth gate
without changing captured execution. The two `--dangerously-*` flags pin the
signing key and namespace on first use of a host; omit them once the trust
store carries the publisher. Choose a free listener port with `--port` when a
cold-start readiness listener occupies 8000.

Startup checks for a READY instance:

| Check | Expected result |
|---|---|
| Verify core | 4 signatures |
| Verify stored data | ~575 MiB |
| Prepare model | 2 ranks, ~0.6 s |
| Allocate model memory | 27.7 GiB |
| Load weights | 24.9 GiB |
| Read model configuration and tokenizer | OK |
| Start server | HTTP listener ready |

Sanity check with a chat completion:

```json
{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Write one short sentence about the sea."}]}
```

A passing response carries non-empty `content`, `reasoning_content`, and
`finish_reason: "stop"`.

Image input uses a base64 `image_url` data URL; `http(s)` URLs are rejected by
`helios/src/server/request.rs` so the server never fetches remote images.
Images are resized area-bounded to a multiple of 32 in 16 px patches, and four
patches make one image token. The per-image limit is 4,096 image tokens
(16,384 patches, 2048² px); larger images return HTTP 400 `invalid_image`.

```json
{"model":"Qwen4-35B-A3B","max_tokens":64,"messages":[{"role":"user","content":[
  {"type":"text","text":"What colours are in this image?"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,<base64 PNG>"}}]}]}
```

Check draft acceptance through the metrics endpoint rather than output text
alone: `flare_accepted_draft_tokens_total`, `flare_draft_request_rounds_total`,
and `flare_speculative_drafts_total`. The external `cb191a9` engine served by
this procedure labels `flare_speculative_drafts_total` with `width="2"`; this
repository's `main` serving binary (`helios/src/server/metrics.rs`) labels the
same counter with `depth`, `source`, and `outcome`, for example
`flare_speculative_drafts_total{depth="2",source="mtp",outcome="accepted"}`.
This core declares a sampling range that clamps temperature to a minimum of
0.7, so `temperature: 0` still samples; use `top_k: 1` for deterministic
output comparisons.

## Qualification scope and external dependencies

The declared 1,048,576-token context, image inputs above 2048² px, non-square
and multi-image requests, concurrency above 8, numerical parity of the
`hidden_size` 2048 reference `combine+norm` and `mtp_feedback` paths against
tuned GPU kernels, and serving directly from the published Hub repository are
not qualified here. Under `top_k: 1`, zero speculative rounds are registered,
so a deterministic output comparison does not establish losslessness of the
drafting path; use the engine's acceptance counters and losslessness checks
before claiming it.

Engine commit `cb191a9`, the local FP8-PLE patch, recipes commit `d248db6`,
and the recipe edits are external dependencies. Their Protobuf/core-contract
changes require explicit written approval from Luke Alonso
(`lalonso@gmail.com`) before incorporation into this repository.
