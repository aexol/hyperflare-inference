# Runbook: Qwen4-35B-A3B prepared core (TP2, Blackwell `gb202`)

This runbook records how the Qwen4-35B-A3B NVFP4 checkpoint was prepared and served on two
NVIDIA Blackwell workstation GPUs, every failure encountered while doing it, the fix applied
for each, and the measured serving numbers. It is written for someone repeating the work, not
as design documentation. The resulting core is published as
`aexol/Qwen4-35B-A3B-HYPERFLARE-TP2` (public: 104 files, 48,229,305,766 B, signed under the
`aexol` publishing identity, §10).

Everything below was executed. Where something was not exercised, the text says so.

## 1. Result in one table

| Item | Value |
|---|---|
| Host | vast.ai VM, container, 2× RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB each, compute capability 12.0 |
| Driver | 615.71.09 (CUDA toolkit 13.2.1 for the export host) |
| Checkpoint | `local-inference-lab/Qwen4-35B-A3B-NVFP4` @ `42496ec4a707b56858943534cf3cd5b5aab93f15` |
| Engine | `cb191a9` (upstream #709) + local FP8-PLE patch, 12 files, +778/−115 |
| Recipes | `hyperflare-recipes` @ `d248db6` + the recipe edits listed in §5, including the speculative-decoding support in `qwen38/mtp.py` |
| Core | `gb202-tp2`, 117 graph variants with the draft head, draft weights 1,717,249,536 B, shared PLE 20,480,462,848 B (48 variants without the draft head, metadata envelope 18,177,642 B, rank payload 13,380,515,229 B) |
| Context declared | 1,048,576 tokens, `max_concurrency` 8, `prefill_chunk` 4,096, vocabulary 248,320 |
| Publishing identity | namespace `aexol`, fingerprint `d2caf0…ec17c`, `development: false` (§10) |
| Serving | 27.7 GiB GPU, weights 24.9 GiB in 4.3 s, server ready in 0.7 s |
| Throughput | 395.2 tok/s at concurrency 1 and 1,830.8 tok/s at concurrency 8 with speculative decoding; 233.3 and 1,252.8 tok/s without it (§9) |

## 2. Host prerequisites

- Driver in the 615.x band was used and qualified. An older 580.95.05 driver fails graph
  preparation with `cuGraphKernelNodeSetAttribute EINVAL` on this code base; do not assume the
  580 band works.
- The export host needs the CUDA toolkit: the KV codec kernel is compiled with `nvcc`,
  and the `nvcc --version` string enters the cubin cache key.
- 365 GB host RAM and 400 GB disk were available. The shared PLE table is 20.5 GB, and the
  staged publishing tree is 47.3 GB (47,543,280,328 B payload).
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

Three rules the procedure depends on:

- **Always run the export with `uv run --no-sync`.** A plain `uv run` re-synchronises the venv
  against `uv.lock`, silently replaces the editable engine checkout with the locked git
  revision, and the export then fails with `AttributeError: ... no attribute
  'default_field_encoding'` even though the engine checkout has it. Verify with
  `python -c "import ignition; print(ignition.__file__)"` — it must point into the checkout.
- **`uv pip install -e heliopause` may not rebuild.** uv reuses a cached wheel and reports
  `Installed 1 package in 6ms`; the installed `.so` then lacks your Rust change. Build with
  `cargo build --release` and copy the `.so` as shown above.
- **The recipe checkout must carry the speculative-decoding support**: the fused draft-expert
  declaration and load-time split (§5.17) and the reference `mtp_feedback` fusion in
  `qwen38/mtp.py` (§5.18). Without them the export rejects the checkpoint or cannot draft.

## 4. Export

```sh
uv run --no-sync ignition export \
  local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4a707b56858943534cf3cd5b5aab93f15 \
  --gpus 0,1 --max-concurrency 8 --verbose
```

There is no speculation or draft flag on the CLI: the draft declaration in `QWEN4_35B_RECIPE`
carries the split-and-quantized draft MLP (§5.17) and the reference `mtp_feedback` fusion for
`hidden_size` 2048 (§5.18), and the export prepares 117 graph variants instead of 48.

Phase timings on a clean cache:

| Phase | Result |
|---|---|
| Download checkpoint | 79.0 s |
| Load weights | 18.6 s |
| Prepare embedding tables | 19.1 GiB table |
| Construct graph catalog | 117 variants with the draft head (48 without it; 4.1 s for those 48) |
| Prepare and tune kernels | 473.7 s (502 call sites) |
| Compile model forwards | several minutes |
| Load and warm compiled forwards | 33/33, 86.0 s |
| Prepare serving graphs | 48/48, 35.5 s (the same core without the draft head) |
| Materialize weight payloads | 13.6 s |
| Verify rank 1 data | 13,380,515,229 B, 1.2 s |
| Verify shared data | 20,480,462,848 B, 22.3 s |
| Export native core | 81.0 s |

Subsequent runs reuse the b12x tuning cache (`300 cached` per call site) and the Inductor
cache, collapsing tuning and compilation to seconds.

## 5. Failure catalogue

Each entry states the observed failure, its diagnosis, and the fix.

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
tensors, so passing validation would not help. Fix: the fused-pair declaration and load-time
split in §5.17. `speculation=None` only removes the draft head.

### 5.5 `unmapped tensor: ... k_proj.k_scale`, plus all 31 `mtp.*` tensors

51 unmapped tensors: 20 FP8 KV scales on full-attention layers plus the draft head.
Fix: always drop `.k_scale`/`.v_scale` from the unmapped set — the prepared KV codec does not
consume the checkpoint's FP8 scales. The `mtp.*` names stay unmapped only while the draft head is
undeclared; with the declaration in §5.17 they resolve.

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
exist anywhere in the engine revision this run started from (neither Python nor `helios/src` nor
the protos). Returning `None`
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

### 5.17 Fused, unquantized draft MLP experts

The draft head stores its 256 experts fused rather than per expert:
`mtp.layers.0.mlp.experts.gate_up_proj` `(256, 1024, 2048)` BF16 and `down_proj`
`(256, 2048, 512)` BF16, in place of 2,304 per-expert tensors. Fix: the recipe declares the
fused pair, splits it per expert at load and quantizes each expert to the prepared draft layout —
packed U8 with `cols // 2` columns, one F8_E4M3 scale per group of 16, one F32 global scale, no
`input_scale`. `draft_bytes` is 1,717,249,536 for this geometry.

`gate_up_proj` is `[gate; up]`. ModelOpt's packing establishes the order:
`modelopt/torch/export/moe_utils.py:505-506` splits the first half as `gate_proj`,
`megatron_importer.py:283` packs with `torch.cat((gate_proj, up_proj))`, and vLLM's `SiluAndMul`
computes `silu(x[:d]) * x[d:]`. b12x's `w13`/`w31` naming is inverted relative to this order, so a
layout labelled by the b12x name silently collapses draft quality while served outputs stay
correct. Validate acceptance counters (§9), not only output text.

### 5.18 `mtp_feedback` CuTe contract requires streams=4 and hidden_size=2560

b12x's `mtp_feedback` carries the same 2560-only contract as the `combine+norm` path of §5.12, on
the draft head: it pins `QWEN_STREAMS=4` and `QWEN_HIDDEN_SIZE=2560`
(`_cute_prefill_config.py:9-10`) and `Caps.__post_init__` rejects `H=2048` (`_impl.py:65`), so the
export fails at `Construct graph catalog 4/117`. Fix in the recipe's `qwen38/mtp.py`: a
reference-PyTorch feedback fusion, selected when the geometry is not the CuTe contract. It was
verified bit-identical to b12x's own `mtp_feedback/reference.py` oracle in 8 of 8 cases (H 2048
and 2560, 8 and 4096 rows, two seeds).

## 6. Serving

```sh
flare run <core-dir> \
  --dangerously-approve-key <fingerprint> --dangerously-accept-publisher aexol \
  --gpus 0,1 --max-concurrency 8 --embedding-table-storage ram --bypass-performance-check
```

- Speculation needs no serving flag: the draft graphs are part of the core.
- `--bypass-performance-check` skips the startup clock/bandwidth gate, which measures the host
  rather than the core; it does not change captured execution.
- **A first unattended run needs the trust flags.** `--dangerously-approve-key <fingerprint>`
  pins the signing key and `--dangerously-accept-publisher aexol` pins the namespace; without them
  the loader prompts interactively and blocks. `flare inspect` on a shipped core needs
  `--publisher-keys publisher.json`, because the trust store does not carry the publisher (§10).
- `--embedding-table-storage ram` avoids the disk-backed engram reader
  (`helios/src/engram/reader.rs`), which opens its own ring. The disk path is untested on a
  host that denies `io_uring`.
- `--port 8000` collided with a `python3 -m http.server` liveness probe left by the cold-start
  profile; serving ran on `--port 8001`.
- **`temperature: 0` is not greedy on this core.** The sampling range clamps temperature to a
  minimum of 0.7, so a zero temperature still samples and the seed changes the text. Compare
  outputs with `top_k: 1`; under it the speculative and non-speculative cores produced identical
  outputs (506 characters each).
- Those equivalence runs registered zero speculative rounds, so under `top_k: 1` drafting appears
  to bypass entirely and the speculative path is not directly proven lossless (§11).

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

## 8. Image input

An image is sent as an `image_url` content part whose `url` is a base64 data URL:

```json
{"model":"Qwen4-35B-A3B","max_tokens":64,"messages":[{"role":"user","content":[
  {"type":"text","text":"What colours are in this image?"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,<base64 PNG>"}}]}]}
```

Measured with a 256×256 PNG: HTTP 200, `prompt_tokens` 101 with `multimodal_tokens: {"image": 64}`
— the 16×16 patch grid divided by 4 — and a correct description of the image's red and blue halves.

Limits. Only base64 data URLs are accepted: `helios/src/server/request.rs:1090-1116` rejects any
`http(s)` URL, so the server never fetches a remote image and has no SSRF surface. Images are
resized area-bounded to a multiple of 32 in 16 px patches, and 4 patches make one image token.
Measured image token counts as `multimodal_tokens.image`: 256²→64, 384²→144, 512²→256, 768²→576,
1024²→1024, 1536²→2304, 2048²→4096 (all HTTP 200); 4096² is rejected with HTTP 400
`invalid_image` (`max_image_tokens_per_image is 4096 (16384 patches)`), so the limit is 4096 image
tokens = 16,384 patches = 2048² px. Non-square images, multiple images per request, and
correctness of the answer above 256² were not exercised.

## 9. Benchmark

Method: streaming requests against the OpenAI-compatible endpoint, four prompts (short chat,
Python code, ~2.3k-token summarization, ten-item list), two repeats per prompt per concurrency
level, TTFT measured from request write to the first content or reasoning delta, output tokens
taken from the final `usage` when present. Levels: concurrency 1 (8 requests), 8 (64 requests).

### 9.1 Baseline core, no draft head

| Concurrency | Requests | Errors | Output tokens | Wall | Aggregate tok/s | TTFT p50 | Per-request tok/s (median) |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 0 | 822 | 3.52 s | 233.3 | 9.6 ms | 235.0 |
| 8 | 64 | 0 | 6,530 | 5.21 s | 1,252.8 | 12.2 ms | 160.8 |

### 9.2 Core with the draft head (MTP)

Same host, same suite, both concurrency levels, drafted by the core of §1 (117 graph variants,
draft weights §5.17, reference `mtp_feedback` §5.18).

| Concurrency | Output tok/s (baseline → MTP) | Ratio | TTFT p50 (baseline → MTP) | Errors |
|---|---|---|---|---|
| 1 | 233.3 → 395.2 | 1.69× | 9.6 → 12.4 ms | 0 |
| 8 | 1,252.8 → 1,830.8 | 1.46× | 12.2 → 18.5 ms | 0 |

These figures are the cap-matched run (same per-prompt output caps 64/256/48/128 as §9.1). A later
re-measurement that used the server default output cap measured 424.8 tok/s at concurrency 1 and
1,576.7 tok/s at concurrency 8 with different output token counts, so it is not comparable and its
ratio is indicative only.

Engine counters from the metrics endpoint, cumulative since server start:
`flare_speculative_drafts_total{width="1"}` 0 offered / 0 accepted; `{width="2"}` 52 offered / 37
accepted (71%); `flare_accepted_draft_tokens_total` 7,899 over `flare_draft_request_rounds_total`
5,131, i.e. 2.539 accepted tokens per verifying round.

Limits of these numbers: single run per level, thinking enabled (output includes reasoning
tokens), on a rented host, the baseline while the upload saturated the uplink, and the reference
`combine+norm` path (§5.12) rather than a tuned 2048 kernel. They qualify the build; they are not
a tuned comparison against other runtimes.

## 10. Publishing and trust

Publishing identity: namespace `aexol`, fingerprint
`d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c`, `development: false`. The
signing key is an unencrypted PKCS#8 PEM at mode 0600 and `publisher.json` holds its public half,
both outside the repository. `ignition keygen` cannot produce it headlessly — it always encrypts
with a passphrase and needs a TTY (`ignition/signing.py:15-17,57-62`) — while the loader accepts an
unencrypted PKCS#8 PEM (`ignition/signing.py:37-42`), so the identity is generated programmatically.
Configuration: the `[publishing]` table of `~/.config/flare/config.toml` (`signing_key`,
`namespace`, `official_source`).

The public repository `aexol/Qwen4-35B-A3B-HYPERFLARE-TP2` (104 files, 48,229,305,766 B) holds
`publisher.json` at the root of `main`, the signed core (`model.safetensors`,
`weights/tp2/rank-{0,1}/*`, `weights/engram-0-weights.safetensors`, `deployments/gb202-tp2/*`),
the license, and the checkpoint's config, tokenizer and remote-code files.

Consuming the core on a host whose trust store does not carry this publisher:

```sh
flare inspect <core-dir> --publisher-keys publisher.json
flare run <core-dir> \
  --dangerously-approve-key d2caf0395b61e1ede8213dfb1fd2761a324080359bc48a58516dfcf5a99ec17c \
  --dangerously-accept-publisher aexol \
  --gpus 0,1 --max-concurrency 8 --embedding-table-storage ram --bypass-performance-check
```

The two `--dangerously-*` flags are needed only on the first run of a host that has not pinned this
key and namespace. Verify `official_source` and `license.link` resolve after every re-export:
`flare inspect <core-dir> --publisher-keys publisher.json`.

## 11. Not qualified

- The 1,048,576-token declared context, image input above 2048², non-square and multi-image
  requests (§8), and concurrency above 8.
- A numerical comparison of the `hidden_size` 2048 reference paths — `combine+norm` (§5.12) and
  `mtp_feedback` (§5.18) — against equivalent GPU kernels. Both are verified against b12x's
  own reference oracles only.
- Losslessness of the speculative path. The `top_k: 1` equivalence runs registered zero
  speculative rounds (§6), so drafting appears to bypass under `top_k: 1`; the engine's own log
  is required before the path counts as proven lossless.
- Pulling the core back from Hugging Face and serving it with `flare run <repo>`.
