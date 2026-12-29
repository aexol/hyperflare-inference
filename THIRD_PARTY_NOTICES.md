# Third-party notices

Flare's CLI binary consists of the native Rust executable and its linked
dependencies. Ignition, Heliopause, Python, and Python dependencies are used
only for building, model preparation, or testing; they are not included in the
binary release. The public source repository includes the preparation tools and their
dependency declarations. Model weights, datasets, prepared model cores, and
container images are not included in the binary release.

## Native CLI release dependencies

[third_party/rust/README.md](third_party/rust/README.md) groups the native Cargo
dependencies by their declared license expression and links their complete license
and notice texts. [packages.json](third_party/rust/packages.json) records versions,
source locations, and runtime versus build/proc-macro roles for each target.
Build-tool notices are included conservatively; this does not mean the tools are
distributed. The inventory covers the default Flare build for Linux x86_64 and
Linux aarch64. Optional `rdma` builds require their own dependency review
before distribution.

Crate-level license declarations do not replace notices for embedded native code.
The collected texts include libjpeg-turbo through `turbojpeg-sys`, Oniguruma
through `onig_sys`, zstd through `zstd-sys`, and BoringSSL-derived and fiat code
through `ring`. The permissive BSD license alternative is used for zstd; retaining
its upstream COPYING file does not select its alternative GPL license.

### MPL source availability

`option-ext` 0.2.0 is used unmodified under MPL-2.0. Its covered source is available
from the [exact crate source archive](https://crates.io/api/v1/crates/option-ext/0.2.0/download).
Its license text is included in the native dependency notices. This source
availability notice accompanies binary distributions containing that dependency.

### Code adapted into this repository

[NOTICE](NOTICE) identifies the adapted code and upstream copyright notices.
PyTorch-derived image resizing code is compiled into the native runtime; its
full license and copyrights are included in `helios/licenses/PyTorch.txt`.

Linux builds with the `roce` feature (including Linux aarch64) compile the
native Rust RoCE proxy in `helios/src/execution/roce_proxy/`, which uses ABI
declarations derived from `verbs.h` under the OpenIB.org BSD license
alternative (`helios/licenses/libibverbs.txt`). The preparation modules in
`ignition/components/roce/` adapt RoCE GPU doorbell kernels and collective
preparation code from FlashInfer/b12x; its upstream Apache-2.0 license is
retained in `helios/licenses/FlashInfer.txt`.

The vLLM-derived sampler belongs to the source and preparation tools in this
repository, while DeepSeek recipe assets live in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
Their notices and license texts remain with their respective source trees and
are not part of the native executable's dependency graph.

## Preparation and build dependencies

`pyproject.toml` (alongside `local-inference-lab/hyperflare-recipes`
for official recipe exports) describes the separately installed preparation and
test environment, including PyTorch, Transformers, FlashInfer/b12x, CUDA Python
bindings, and NVIDIA CUDA wheels. Heliopause is a native extension used by that
Python preparation environment, not a shipped runtime library. These packages
are installed from their own distributions and retain their own license terms.
They must be included in a source-repository review, but are not bundled into
Flare's native binary release. The native Rust RoCE proxy described above is
compiled into Linux executables built with the `roce` feature.

Upstream chat templates are fetched from the model repositories during model
preparation and annotated using the bundled insertion patches. They are not
bundled with the native release. The repository's custom Kimi template remains
part of Flare's source.

## External runtime libraries

The NVIDIA CUDA driver is loaded from the user's system. Linux builds with the
`roce` feature dynamically load `libibverbs.so.1` at runtime via `dlopen` (no
build-time link dependency on `libibverbs`). Platform C/C++ runtime libraries
remain system dependencies for the CLI; the container image copies no shared
libraries or CUDA SDK components beyond the base system packages it installs.

| System component | Terms and use |
| --- | --- |
| NVIDIA CUDA driver | Separately installed NVIDIA driver terms; loaded at runtime. No CUDA SDK or driver library is bundled. |
| libibverbs (rdma-core) | [OpenIB.org BSD alternative](https://github.com/linux-rdma/rdma-core/blob/v50.0/libibverbs/verbs.h) selected for the RoCE interface. The header copyright and license notice is reproduced in `helios/licenses/libibverbs.txt`. |
| pthread (glibc on supported GNU/Linux targets) | [LGPL-2.1-or-later](https://github.com/bminor/glibc/blob/glibc-2.39/nptl/pthread_create.c); dynamically linked system implementation, not bundled. |

System-library versions depend on the build image and installed operating system,
not the Cargo lockfile. The source links above identify the license texts, not
a claim that those exact versions ship with Flare.

## Source test fixtures

The source tree includes small test inputs. The `.safetensors` fixtures under
`helios/tests/fixtures/` contain synthetic core data (byte patterns, text
placeholders, and metadata), not pretrained model checkpoints. `tests/fixtures/qwen38_mtp_feedback.pt`
contains five hidden-state activation rows and five token IDs for a numerical
test; that test loads its actual model weights from a separate checkpoint.
Image preprocessing fixtures are generated by the scripts in `tests/frontend/`.
These test inputs are not included in the container image.
