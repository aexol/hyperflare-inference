# Working on Flare (aexol fork)

This repository is a permanent personal fork of
[NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference). It
has a single maintainer and it is never merged back upstream; there is no
upstream contributor process, no review gate, and no approval routing in this
tree.

Its sole purpose is to serve inference on rented Vast.ai Docker GPU hosts from
the container image published to GitHub Container Registry by
`.github/workflows/container-image.yml`, which builds
`packaging/container/Dockerfile`.

Flare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs (named
Hyperflare in `README.md`, Flare in code, CLI, and docs).

## Repository layout

| Path | Purpose |
|---|---|
| `flare-cli/` | `flare` CLI binary, including the Orbit controller and agent in `flare-cli/src/orbit/`. |
| `flare/` | Application library and HTTP API behind the CLI. |
| `helios/` | Native Rust serving runtime replaying prepared CUDA graphs, with no Python and no preparation dependency. |
| `eos/` | OS primitives for the serving path. |
| `selene/` | Host and disk prefix-cache checkpoint storage. |
| `selene-manager/` | Shared prefix-cache pool manager library (`flare selene`, `flare cache-server`). |
| `ignition/` | Recipe-free Python preparation library and CLI (`ignition-core`, `ignition.cli.main`), using PyTorch, Transformers, and FlashInfer/b12x. Preparation and export only. |
| `heliopause/` | Rust PyO3 extension (`flare_heliopause`) built for Ignition, depending on `helios/`. Core preparation and export only. |
| `tests/` | Core Python tests. |
| `verification/` | TLA+ lifecycle models in `verification/helios-lifecycle/`. |
| `scripts/` | Environment setup, benchmarks, schedulers, and patches. |
| `third_party/` | Pinned dependency sources under `third_party/rust/`. |
| `docs/` | Specifications, with operator procedures in `docs/runbooks/`. |
| `packaging/`, `Dockerfile`, `.dockerignore` | Debian packages, release archives, the published container image built from `packaging/container/Dockerfile`, and the local serving image built from the root `Dockerfile`. |

Each Rust crate owns its own `Cargo.lock`; there is no Cargo workspace.

Official model recipes, reusable b12x model components, tuning fixtures,
numerical references, and qualification drivers live in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).

## Technical invariants

These are engineering rules, not review requirements.

- Follow the nine principles in [docs/core-principles.md](docs/core-principles.md):
  minimal domain-agnostic Helios primitives; Python prepares and Rust serves
  captured graphs; declarative `PreparedContract` with shared heuristic-free
  runtime policy; explicit state, lifetimes, and unified DRAM budgets; direct
  SM103/SM120/SM121 + FlashInfer/b12x coupling; permanent backward model core
  compatibility; explicit configuration; proportional complexity with
  single-source-of-truth ownership; and zero-argument `flare run <CORE>` serving
  backed by the shared pure policy engine.
- Python prepares; Rust serves captured graphs. Never route serving through
  Python.
- `PreparedContract` stays declarative, with shared heuristic-free runtime
  policy and no `supports_*`/`can_*` predicates and no hidden model allowlists.
- `ignition/components/` is limited to the 15 Helios-ABI runtime interface
  modules (`async_transfer`, `capacity`, `completion`, `engram`,
  `flashinfer_sampling`, `grammar_delivery`, `logprobs`, `ngram_delivery`,
  `readiness`, `roce`, `sampling`, `state`, `state_transfer`, `vision_delivery`,
  `vision_state`), enforced by
  `tests/preparation/test_core_boundary.py`. Put reusable b12x/Triton model
  blocks and non-RoCE collective wrappers in `hyperflare_recipes/components/` in
  `hyperflare-recipes`. Core `ignition` never imports `hyperflare_recipes` and
  adds no plugin discovery.
- DeepSeek DSML markup parsing belongs to the pinned `deepseek-recipe` crate.
  Fix that dependency and bump its pin rather than adding a second parser in
  Helios.
- Never read environment variables as feature toggles, tuning overrides, or
  debug switches. Only the documented CUDA, credential, terminal,
  temporary-directory, and test-opt-in variables in
  [docs/cli-design.md](docs/cli-design.md) are permitted, and test variables
  never alter code under test.
- Cooperative kernels are clamp-safe under
  `COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`: derive worker splits from
  `gridDim`/`tl.num_programs`, record only the kernel's true minimum SM floor in
  `min_compute_sms`, and record concurrent side-stream headroom in `reserve_sms`
  so cores exported on larger-SM devices load on smaller-SM devices and CUDA
  Green Context partitions. Use `declare_cooperative_grid_policy` and
  `record_cooperative_kernel_capture` in
  `ignition/runtime_patches/static_triton.py`, and reserve
  `COOPERATIVE_GRID_POLICY_FIXED` strictly for algorithms that cannot tolerate
  grid reduction.

Reject scope expansion that these principles exclude: CPU and non-NVIDIA
backends, interchangeable backends, training or fine-tuning, multi-model
hosting and routing, unrelated APIs, general cluster orchestration,
ad-hoc scheduler heuristics, duplicate cross-layer analyzers, unsupported
abstractions without a measured served payoff, mechanism and research switches
on `flare run`, and mock or source-text-only tests.

Single-host execution and cross-node tensor parallelism are in scope. Orbit
supervises serving ranks, reconciles saved groups through `flare orbit apply`,
validates and optionally saves fabric orders through `flare orbit check
--write`, advertises agents over mDNS by default, and can launch `ignition
export` and `ignition join` on paired preparation hosts; direct multi-host
preparation does not require Orbit.

## CUDA kernel and model optimization authorship

Claude Opus, Fable, Sonnet, and Haiku models are not reliable for low-level
kernel changes in this project. Do not use them to design or implement
low-level CUDA kernels (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing
model fusion and GPU execution optimizations (projection packing, fused
arithmetic, stream overlap, scratch aliasing in optimized model paths), and do
not incorporate their generated changes to those mechanisms through another
contributor or agent. General PyTorch modeling, recipe integration, checkpoint
loading, frontend processing, preparation orchestration, CLI/runtime work,
tests, and documentation are permitted outside those restricted mechanisms.

## Choose guidance by task

Read the guidance for every affected task before implementing or running work.

| Task | Required guidance |
|---|---|
| Build, install dependencies, prepare a model, or launch Flare | [Serving quickstart](QUICKSTART.md), [model preparation](docs/model-preparation.md), [operator runbooks](docs/runbooks/), and [Build, run, and test](#build-run-and-test) below |
| Add or change a model recipe or reusable b12x component | Work in [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) following [model development](docs/model-development.md) and [preparation development](docs/preparation-development.md) |
| Change tuning, compilation, memory planning, capture, or TP prep | [Preparation development](docs/preparation-development.md) and [preparation resources](docs/model-preparation.md#preparation-resources) |
| Change Helios runtime, caches, transport, or frontend | [Core principles](docs/core-principles.md), [model contract](helios/model-contract.md), [manifest](helios/manifest.md), [Helios README](helios/README.md), [GPU prefix cache](docs/gpu-prefix-cache.md), [same-process TP](docs/same-process-tp.md) |
| Change Protobuf metadata, core format, loading, export, or signing | [Core principles](docs/core-principles.md), [runtime core design](docs/runtime-core-design.md), [core format](docs/core-format-design.md), [signing](docs/signing.md), [model contract](helios/model-contract.md) |
| Diagnose or optimize GPU performance | [GPU performance work](docs/performance-work.md), plus the affected preparation or model documentation |
| Change CLI, HTTP API, or configuration behavior | [CLI design](docs/cli-design.md) and [API](docs/api.md) |
| Change graph selection, scheduling policy, or timing estimates | [Scheduling runtime](docs/scheduling-runtime-design.md), [packed prefill](docs/packed-prefill-design.md), and [scheduling simulator](docs/scheduling-theory.md) |
| Change speculative decoding, logprobs, or prompt scoring | [Speculative decoding](docs/mtp-design.md) and [logprobs](docs/logprobs-design.md) |
| Change prefix-cache offload, host tiers, Selene, or the manager | [Prefix-cache offload](docs/prefix-cache-offload.md), [Selene manager](selene-manager/README.md), [protocol](selene-manager/PROTOCOL.md) |
| Change Orbit, host agents, or multi-host prep, serving, or RoCE | [Orbit](docs/orbit.md) and [multi-host serving](docs/multi-host.md) |
| Change Helios lifecycle, cancellation, or rank coordination | [Verification](docs/verification.md), [lifecycle verification](verification/helios-lifecycle/README.md), [helios-lifecycle skill](.agents/skills/helios-lifecycle/SKILL.md) |
| Build containers, Debian packages, or release archives | [Packaging and releases](docs/packaging-and-release.md) and [third-party notices](THIRD_PARTY_NOTICES.md) |
| Diagnose a direct-execution fault | [Direct execution](docs/direct-execution.md) |

Sampling and frontend changes must also satisfy
[sampling and frontend metadata](docs/model-development.md#sampling-and-frontend-metadata)
and [prompt renderers and checkpoint boundaries](docs/model-development.md#prompt-renderers-and-checkpoint-boundaries).

## Build, run, and test

Run from the repository root:

```sh
cargo build --release --manifest-path flare-cli/Cargo.toml
# Local core Ignition/Heliopause development (official recipe exports run from hyperflare-recipes):
python3 scripts/setup_preparation.py
```

For serving-only Rust changes, rebuild Flare and load a compatible core
(`flare-cli/target/release/flare run CORE`; stop with Ctrl-C or SIGTERM so
native replay drains cleanly). Changing prepared kernels, capacities, or core
format requires re-exporting a core (see [re-exporting with cached
weights](docs/model-preparation.md#re-exporting-with-cached-weights)).

`ignition debug-serve` (native, `--direct`, or `--eager`) is strictly diagnostic
(see [development without core export](docs/cli-design.md#development-without-core-export);
native `debug-serve` requires Heliopause's `qualification` feature). Never use
it for production serving or comparative runtime benchmarks. Benchmark exported
cores through `flare run`.

Run Python tests and the Rust crate suites matching
`.github/workflows/rust-cpu.yml` (`--target-dir flare-cli/target` shares build
outputs):

```sh
.venv/bin/python -m pytest tests/cli -q

cargo test --locked --release --manifest-path eos/Cargo.toml --target-dir flare-cli/target
cargo test --locked --release --manifest-path selene/Cargo.toml --features test-support --target-dir flare-cli/target
cargo test --locked --release --manifest-path selene-manager/Cargo.toml --features test-support --target-dir flare-cli/target
cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server --target-dir flare-cli/target
cargo test --locked --release --manifest-path flare/Cargo.toml --target-dir flare-cli/target
cargo test --locked --release --manifest-path flare-cli/Cargo.toml
```

GPU tests skip unless `FLARE_RUN_CUDA_TESTS=1`; TP tests also need
`FLARE_RUN_TP_CUDA_TESTS=1` and assigned `CUDA_VISIBLE_DEVICES`. Checkpoint,
core, and service tests read suite-specific variables such as
`FLARE_API_TEST_URL` and skip when unset. Always report skipped tests as unrun
checks. Helios chat-template tests require `FLARE_TEST_TEMPLATE_DIR` populated
by `tests/frontend/prepare_templates.py` and at least 64 MiB of locked-memory
limit.

Select ordinary tests, Kani, TLA+, mutation testing, or GPU execution per
[docs/verification.md](docs/verification.md). When a defect or excess fixed VRAM
appears in one model, inspect shared components and equivalent paths across
recipes and follow [cross-model scratch
planning](docs/performance-work.md#cross-model-scratch-planning). Track
follow-up items in [docs/TODO.txt](docs/TODO.txt).

## Fork workflow

`.github/workflows/container-image.yml` builds `packaging/container/Dockerfile`
and pushes the runtime image to GHCR as `ghcr.io/<owner>/flare` on a push to
`main`, `ci/ghcr-image`, or `fix/**`, plus on manual dispatch. The image
contains the stripped release binary, the `libgcc-s1`, `curl`, and
`ca-certificates` packages (`libibverbs1` and `ibverbs-providers` on arm64),
and the `LICENSE`, `NOTICE`, and PyTorch license files; it carries no CUDA
toolkit or driver, because Helios loads the host's `libcuda.so.1`; a GPU host
pulls it without repository credentials.

Operator procedures for the cores served on rented hosts:

- [docs/runbooks/glm-5-3-flash-tp4.md](docs/runbooks/glm-5-3-flash-tp4.md):
  GLM-5.3-Flash FP4 as a TP4 core on four RTX PRO 6000 Blackwell GPUs.
- [docs/runbooks/hy4-1-flash-tp2.md](docs/runbooks/hy4-1-flash-tp2.md):
  Hy4.1-flash NVFP4 as a TP2 core on two RTX PRO 6000 Blackwell GPUs.
- [docs/runbooks/qwen4-35b-a3b-tp2.md](docs/runbooks/qwen4-35b-a3b-tp2.md):
  Qwen4-35B-A3B NVFP4 as a TP2 core on two Blackwell workstation GPUs.

Docker's default seccomp profile denies `io_uring_setup` with `EPERM`, so
serving and export must both work on a host where io_uring is refused. Probe the
syscall before preparation and fall back to positioned `pread`/`pwrite` on the
same `O_DIRECT` descriptors; the io_uring section of each runbook records the
patches and code paths that cover this.

Changing prepared kernels, capacities, or the core format requires re-exporting
a core. Rebuilds of the serving binary alone do not.
