# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
#
# Runtime image published to a container registry and rented unmodified by GPU
# hosts, which run their own start script inside the container. The build stage
# is the repository root Dockerfile's build stage. The runtime stage differs from
# the root Dockerfile's in two ways: it installs curl with CA certificates so the
# host start script can download a prepared core before it launches
# `flare run`, and it declares no USER, so the container process is root and that
# script can write its own state under /tmp and $HOME. The image carries no CUDA
# toolkit or CUDA driver; Helios loads the host's libcuda.so.1 at run time.

FROM rust:1.94.1-slim-trixie AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake nasm pkg-config protobuf-compiler \
    && if [ "$(dpkg --print-architecture)" = arm64 ]; then \
        apt-get install -y --no-install-recommends libibverbs-dev; \
    fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY flare/ flare/
COPY flare-cli/ flare-cli/
COPY flare-code/ flare-code/
COPY helios/ helios/
COPY eos/ eos/
COPY selene/ selene/
COPY selene-manager/ selene-manager/

ARG TARGETARCH
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=flare-target-${TARGETARCH},target=/src/flare-cli/target \
    cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare \
    && install -Dm755 flare-cli/target/release/flare /out/flare \
    && strip /out/flare

FROM debian:trixie-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgcc-s1 curl ca-certificates \
    && if [ "$(dpkg --print-architecture)" = arm64 ]; then \
        apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers; \
    fi \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /out/flare /usr/local/bin/flare
COPY LICENSE NOTICE /usr/share/doc/flare/
COPY helios/licenses/PyTorch.txt /usr/share/doc/flare/licenses/PyTorch.txt

WORKDIR /root
EXPOSE 8000
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/local/bin/flare"]
CMD ["--help"]
