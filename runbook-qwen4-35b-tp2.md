# Runbook: Qwen4-35B-A3B prepared core (TP2, Blackwell `gb202`)

This runbook records how the Qwen4-35B-A3B NVFP4 checkpoint was prepared and served on two
NVIDIA Blackwell workstation GPUs, every failure encountered while doing it, the fix applied
for each, and the measured serving numbers. It is written for someone repeating the work, not
as design documentation. The resulting core is published as
`aexol/Qwen4-35B-A3B-HYPERFLARE-TP2` (private, local development signing key).

Everything below was executed. Where something was not exercised, the text says so.

## 1. Result in one table

| Item | Value |
|---|---|
| Host | vast.ai VM, container, 2× RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB each, compute capability 12.0 |
| Driver | 615.71.09 (CUDA toolkit 13.2.1 for the export host) |
| Checkpoint | `local-inference-lab/Qwen4-35B-A3B-NVFP4` @ `42496ec4a707b56858943534cf3cd5b5aab93f15` |
| Engine | `cb191a9` (upstream #709) + local FP8-PLE patch, 12 files, +778/−115 |
| Recipes | `hyperflare-recipes` @ `d248db6` + recipe edits listed in §5 |
| Core | `gb202-tp2`, metadata 15,171,178 B, rank payload 13,380,515,229 B, shared PLE 20,480,458,752 B |
| Context declared | 1,048,576 tokens, `max_concurrency` 8, `prefill_chunk` 4,096, vocabulary 248,320 |
| Serving | 27.7 GiB GPU, weights 24.9 GiB in 4.3 s, server ready in 0.7 s |
| Throughput | 233.3 tok/s at concurrency 1, 1,252.8 tok/s at concurrency 8 (see §8) |

## 2. Host prerequisites

- Driver in the 615.x band was used and qualified. An older 580.95.05 driver fails graph
  preparation with `cuGraphKernelNodeSetAttribute EINVAL` on this code base; do not assume the
  580 band works.
- The export host needs the CUDA toolkit: the KV codec kernel is compiled with `nvcc`,
  and the `nvcc --version` string enters the cubin cache key.
- 365 GB host RAM and 400 GB disk were available. The shared PLE table is 20.5 GB, and the
  staged publishing tree is 47.3 GB.
- **Docker seccomp on vast.ai denies `io_uring_setup` with EPERM.** `/proc/sys/kernel/io_uring_disabled`
  reads 0 and the process is root, so the denial is the container policy, not the kernel.
  Two fallbacks are required (§5.9 and §5.15).

## 3. Environment

```sh
git clone https://github.com/NVIDIA/hyperflare-inference engine && cd engine
git checkout cb191a9
# apply the FP8-PLE patch, then build the extension
cargo build --release --manifest-path heliopause/Cargo.toml
cp heliopause/target/release/libflare_heliopause.so \
   "$VENV/lib/python3.12/site-packages/flare_heliopause/flare_heliopause.cpython-312-x86_64-linux-gnu.so"

git clone https://github.com/local-inference-lab/hyperflare-recipes recipes && cd recipes
git checkout d248db6
uv sync --locked            # `--extra prepare` does not exist; ignition[prepare] is a base dependency
uv pip install --no-deps --force-reinstall -e /path/to/engine/heliopause -e /path/to/engine
```

Two rules the procedure depends on:

- **Always run the export with `uv run --no-sync`.** A plain `uv run` re-synchronises the venv
  against `uv.lock`, silently replaces the editable engine checkout with the locked git
  revision, and the export then fails with `AttributeError: ... no attribute
  'default_field_encoding'` even though the engine checkout has it. Verify with
  `python -c "import ignition; print(ignition.__file__)"` — it must point into the checkout.
- **`uv pip install -e heliopause` may not rebuild.** uv reuses a cached wheel and reports
  `Installed 1 package in 6ms`; the installed `.so` then lacks your Rust change. Build with
  `cargo build --release` and copy the `.so` as shown above.

## 4. Export

```sh
uv run --no-sync ignition export \
  local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4a707b56858943534cf3cd5b5aab93f15 \
  --gpus 0,1 --max-concurrency 8 --verbose
```

There is no speculation or draft flag on the CLI; MTP was disabled in the recipe (§5.4).

Phase timings on a clean cache:

| Phase | Result |
|---|---|
| Download checkpoint | 79.0 s |
| Load weights | 18.6 s |
| Prepare embedding tables | 19.1 GiB table |
| Construct graph catalog | 48/48, 4.1 s |
| Prepare and tune kernels | 473.7 s (502 call sites) |
| Compile model forwards | several minutes |
| Load and warm compiled forwards | 33/33, 86.0 s |
| Prepare serving graphs | 48/48, 35.5 s |
| Materialize weight payloads | 13.6 s |
| Verify rank 1 data | 13,380,515,229 B, 1.2 s |
| Verify shared data | 20,480,458,752 B, 22.3 s |
| Export native core | 81.0 s |

Subsequent runs reuse the b12x tuning cache (`300 cached` per call site) and the Inductor
cache, collapsing tuning and compilation to seconds.

## 5. Failure catalogue

Each entry is a real failure observed in this order, with the diagnosis and the fix.

### 5.1 `ple_embedding_dtype: expected 'nvfp4', got None`

The recipe's geometry requires `nvfp4` for the PLE table; the published checkpoint carries FP8
(`quant_algo: FP8`, 19.1 GiB = 20B parameters at one byte). Fix: make checkpoint validation
declaration-driven — `_validate_config` skips modules the checkpoint does not declare, and
`_linear`/`_mlp` derive the stored format from `hf_quant_config.json` instead of hardcoding
MXFP8/W4A16.

### 5.2 `missing quantized_layers declaration`

Follow-on from 5.1 for `shared_expert` projections. Same fix: the expected tensor set follows
the declaration present in the checkpoint.

### 5.3 `expert_format: missing expert quantization declaration`

`_mlp` called `expert_format` unconditionally whenever a quantization mapping existed. Fixed by
only consulting it for declared experts.

### 5.4 MTP draft head layout mismatch

The checkpoint stores the draft MLP experts fused and unquantized
(`mtp.layers.0.mlp.experts.gate_up_proj`, `down_proj`), while the recipe expects per-expert
tensors. Passing validation would not have helped: the loader would still find no such tensors.
Fix for this run: **disable speculation** (`speculation=None` in `QWEN4_35B_RECIPE`, `draft`
flag threaded through `inspect_qwen38_checkpoint` and `_validate_tensors`). Mapping the fused
draft MLP to the prepared draft layout remains open work.

### 5.5 `unmapped tensor: ... k_proj.k_scale`, plus all 31 `mtp.*` tensors

51 unmapped tensors: 20 FP8 KV scales on full-attention layers plus the draft head.
Fix: with drafts disabled, drop `mtp.*` names and always drop `.k_scale`/`.v_scale` from the
unmapped set — the prepared KV codec does not consume the checkpoint's FP8 scales.

> Compare tensor sets against the recipe's own geometry (40 layers, 256 experts here).
> `QWEN38_GEOMETRY` produces phantom missing tensors.

### 5.6 `ImportError: cannot import name 'AsyncTransferChannel'` (tiered MoE offload)

`recipes d248db6`'s `tiered_moe_offload` component imports engine API that `cb191a9` does not
expose. The recipe's plan path already guards the feature, but `bootstrap.py` imported it
unconditionally, and `decoder.py` imported `TieredMoeRuntime` unconditionally too. Fix: import
only when `tiered_moe_offload.enabled`, and use a null-object stand-in (`packer=None`,
`bind_weights`, `identity_fields`, `register_buffers`, `export_kwargs`, `resources`,
`zero_ranges`, `close_resources`, `close`); in `decoder.py`, keep `self._tiered_moe = None`
unless a layer actually carries `OffloadedLayerScales`.

### 5.7 `io_uring bounce initialization failed: Operation not permitted` (b12x loader)

The b12x weight loader has only `auto`, `bounce`, and `gds` read modes, and `bounce` needs a
ring. Fix: patch `flashinfer/experimental/b12x/loader/_bounce.c` to fall back to positioned
`pread` into the registered bounce slots when ring setup is refused with
EPERM/EACCES/ENOSYS/EOPNOTSUPP. It must be re-applied after any `uv sync` reinstall, and the
native module recompiles into `$XDG_CACHE_HOME/b12x/loader/<digest>/`.

### 5.8 GDN prefill asserts three value heads per key head

Qwen4 has 32 value heads over 16 key heads. The CuTe prefill path is ratio-generic
(`head_ratio = heads // key_heads`) but validation, the FP32 scalar recurrence
(`key_head = head // Int32(3)`), and the reference oracle assumed 3. Fix: relax validation to
integer ratios, carry `head_ratio` into the recurrence compile spec, and generalise the oracle.
`gdn_decode` likewise re-asserted 3:1 in its CuTe config and tuning; relaxed to accept 2:1.

### 5.9 `fp8 PLE tables store one scale for the whole table`

The engine reports `weight_scale_shape == (1,)` for FP8 tables (a single global scale), while
the FP8-PLE patch treated any non-`None` scale shape as per-row columns. Fix: accept `(1,)` as
the global scale (`elif layout.weight_scale_shape not in (None, (1,))`).

### 5.10 `TypeError: 'NoneType' object is not subscriptable` in `ngram_delivery`

The delivery component assumed NVFP4 (per-row FP8 block scales plus an FP32 global). Fix: split
the operands — `weight_scale` is the per-table BF16 scale and `weight_scale_2` is absent for
`fp8_e4m3_per_tensor`.

### 5.11 `declare __b12x_source_dependencies__ for computed imports`

b12x fingerprints compiled kernel sources. Fix: declare the imported preparation modules in a
literal tuple at module level.

### 5.12 `HyperConnection CuTe combine+norm requires streams=4 and hidden_size=2560`

Qwen4 has `hidden_size` 2048. Every implementation is pinned to Qwen38's 2560: the b12x CuTe
contract (`is_qwen_combine_norm_contract`), the recipe's Triton `launch_combine_norm` (state
must be `4 × 2560 = 10240`, `norm_gain` `[10240]`, tile `_combine_norm_5x512`), and the fused
MLP variant. Fix for this run: route `hidden_size != 2560` through reference PyTorch math
(`reference.combine` plus `grouped_rmsnorm(..., zero_centered=False)`) so Inductor fuses it at
capture time. Note `reference.combine_norm` defaults to `zero_centered=True` and therefore does
**not** match production semantics — compose it yourself. A tuned 2048 kernel remains open work.

### 5.13 `AttributeError: ... no attribute 'default_field_encoding'`

`recipes d248db6` prepares a revision-1 KV `codec_layout` using `CodecEncoding`, which does not
exist anywhere in `c513e46` (neither Python nor `helios/src` nor the protos). Returning `None`
for the encoding is not an option: `codec_layout` writes `encoding=` into core metadata without
a guard, so the core would carry an empty encoding. Fix: move the engine to `cb191a9` (#709),
the commit that introduced the codec vocabulary, and replay the FP8-PLE patch there — it applied
cleanly.

### 5.14 `payload consumer has no source slice` at `Verify core`

`required_payloads` in `helios/src/core/reader.rs` required a scales payload for every engram
table unconditionally. A table whose single scale lives outside the payload has none. Fix: add
the scales slice only when present, in both the shared and the sharded branch.

### 5.15 `Operation not permitted` during `Export native core` (Heliopause writer)

The Rust export writer builds an `io_uring` ring (`DirectRing::transfer`). Fix: on
EPERM/EACCES/ENOSYS/EOPNOTSUPP fall back to `FileExt::read_at`/`write_at` over the same
O_DIRECT descriptors, retrying EINTR and refusing an unaligned partial transfer.

### 5.16 `invalid Engram table encoding or bindings` at `Prepare model`

The FP8-PLE patch put `weight_buffer` into the `staged` set, which is the same uniqueness set
the buffer names were already inserted into; the second `insert` returns false, so validation
failed for **every** table. Fix: `staged` carries only the scale plane (empty when the encoding
stores its scale outside the payload).

## 6. Serving

```sh
flare run <core-dir> \
  --dangerously-approve-key <fingerprint> --dangerously-accept-publisher local-development \
  --gpus 0,1 --max-concurrency 8 --embedding-table-storage ram --bypass-performance-check
```

- `--embedding-table-storage ram` avoids the disk-backed engram reader
  (`helios/src/engram/reader.rs`), which opens its own ring. The disk path is untested on a
  host that denies `io_uring`.
- `--port 8000` collided with a `python3 -m http.server` liveness probe left by the cold-start
  profile; serving ran on `--port 8001`.
- A local development core triggers an interactive trust prompt; unattended use needs the
  fingerprint printed in the prompt together with the namespace.

Startup measurements: `Verify core` 4 signatures 0.1 s, `Verify stored data` 575.4 MiB 0.2 s,
`Prepare model` 2 ranks 0.6 s, `Allocate model memory` 27.7 GiB, `Load weights` 24.9 GiB 4.3 s,
`Read model configuration`, `Load tokenizer` 0.3 s, `Start server` 0.7 s.

## 7. Sanity request

```json
{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Write one short sentence about the sea."}]}
```

returned `"The sea breathes in salt and light, endlessly arriving and leaving again."` with
`reasoning_content` present, `finish_reason: "stop"`, and usage 30 prompt / 38 completion
tokens (21 reasoning).

## 8. Benchmark

Method: streaming requests against the OpenAI-compatible endpoint, four prompts (short chat,
Python code, ~2.3k-token summarization, ten-item list), two repeats per prompt per concurrency
level, TTFT measured from request write to the first content or reasoning delta, output tokens
taken from the final `usage` when present. Two levels: concurrency 1 (8 requests) and 8 (64
requests).

| Concurrency | Requests | Errors | Output tokens | Wall | Aggregate tok/s | TTFT p50 | Per-request tok/s (median) |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 0 | 822 | 3.52 s | 233.3 | 9.6 ms | 235.0 |
| 8 | 64 | 0 | 6,530 | 5.21 s | 1,252.8 | 12.2 ms | 160.8 |

Limits of these numbers: single run per level, thinking enabled (output includes reasoning
tokens), taken while the repository upload saturated the uplink, on a rented host, with
speculation disabled and the reference `combine+norm` path in place. They qualify the build;
they are not a tuned comparison against other runtimes.

## 9. Publishing

The prepared core was uploaded to the private repository
`aexol/Qwen4-35B-A3B-HYPERFLARE-TP2` (47.3 GB: `model.safetensors`, `weights/tp2/rank-{0,1}/*`,
`weights/engram-0-weights.safetensors`, `deployments/gb202-tp2/*`, plus the checkpoint's
config, tokenizer and remote-code files so the repository is self-contained).

Not exercised: pulling the core back from Hugging Face and serving it with `flare run <repo>`,
the 1,048,576-token context, image inputs, and any numerical comparison of the 2048
`combine+norm` fallback against a GPU kernel.
