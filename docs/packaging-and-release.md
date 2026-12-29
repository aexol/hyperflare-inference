# Packaging and releases

This fork deploys Flare exclusively as the runtime container image published
to GitHub Container Registry. No binary archives, Debian packages, or
standalone installers are produced. Nothing bundles the CUDA toolkit, Python,
Ignition, Heliopause, or model cores.

## Container image workflow

[.github/workflows/container-image.yml](../.github/workflows/container-image.yml)
builds [packaging/container/Dockerfile](../packaging/container/Dockerfile) for
`linux/amd64` and pushes it to GHCR as `ghcr.io/<owner>/flare` on a push to
`main`, `ci/ghcr-image`, or `fix/**`, plus on manual dispatch. Every pushed
commit also gets an immutable `sha-<12-hex>` tag, and the default branch
additionally gets `:main`. The package is public, so a GPU host pulls the
image without repository credentials. The workflow pulls the published image
and runs `flare --version` to verify the binary starts.

The image carries the stripped release binary, `libgcc-s1`, `curl`, and
`ca-certificates` (`libibverbs1` and `ibverbs-providers` on arm64), and the
`LICENSE`, `NOTICE`, and PyTorch license files
([third-party notices](../THIRD_PARTY_NOTICES.md)). It contains no CUDA
toolkit or driver: Helios loads the host's `libcuda.so.1` to replay a core
prepared outside the container ([runtime
cores](model-preparation.md#runtime-cores)). The published image declares no
`USER`, so the container process is root and a host start script can write
its own state and use `curl` to download a prepared core before launching
`flare run`. The root `Dockerfile` builds the same binary into a local
serving image for development; the host needs a compatible NVIDIA driver,
Docker, and NVIDIA Container Toolkit either way:

```sh
docker build -t flare:local . && docker run --rm flare:local --version
```

## Serving container

Operator runbooks for the cores served on rented Vast.ai hosts:

- [GLM-5.3-Flash as a TP4 core](runbooks/glm-5-3-flash-tp4.md)
- [Hy4.1-flash NVFP4 as a TP2 core](runbooks/hy4-1-flash-tp2.md)
- [Qwen4-35B-A3B NVFP4 as a TP2 core](runbooks/qwen4-35b-a3b-tp2.md)

```sh
docker run --rm --name flare \
  --gpus 'device=0,capabilities=compute' \
  --ulimit memlock=-1:-1 --stop-timeout 60 \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,src=/absolute/path/to/cores,dst=/models,readonly \
  ghcr.io/aexol/flare:main run /models/model.safetensors \
  --publisher-keys /models/publisher.json --trust-store /models/trust.toml \
  --gpus 0 --host 0.0.0.0 --port 8000
```

- **GPU mapping.** Docker `--gpus` selects host devices with
  `capabilities=compute` (no CUDA runtime, cuBLAS, or NCCL required in the
  image); video-generation cores require `capabilities=compute,video` so the
  NVIDIA container runtime exposes the host NVENC library
  (`libnvidia-encode.so.1`). Flare `--gpus` indexes container-visible devices
  (host `device=4,5` maps to Flare `--gpus 0,1`).
- **Signals, auth, and mDNS.** `flare` runs as PID 1 and drains replay on
  `SIGTERM` within `--stop-timeout` (pass `--api-key-file` for auth). A
  `0.0.0.0` listener triggers [mDNS advertisement](api.md#mdns-advertisement),
  which cannot cross Docker's bridge network and advertises the container IP
  and port rather than the published host port; pass `--no-advertise` on
  bridged containers or use `--network host`.
- **Downloading cores.** Mount a writable directory, pass
  `--core-cache /cores` (plus `--trust-store` and `--token-file` as needed),
  and see [published cores](cli-design.md#downloading-published-cores). The
  image ships `curl` and CA certificates so a host start script can fetch a
  core before launch.
- **Trust store.** Use `-it` with a writable trust mount for first-use
  approval, or unattended flags
  ([signing and local development](cli-design.md#signing-and-local-development)).
  Mount runtime files and public keys only (never private signing keys).
- **`io_uring` and locked memory.** Disk-backed embedding tables and disk
  prefix-cache offload require seccomp permission for `io_uring_setup`,
  `io_uring_enter`, and `io_uring_register` (for example
  `selene-manager/deploy/seccomp-io-uring.json`), a writable prefix-cache
  disk bind mount, and `--ulimit memlock=-1:-1` for pinned transfer storage.
  Docker's default seccomp profile denies `io_uring_setup` with `EPERM`, so
  serving and export must both work on a host where io_uring is refused;
  the io_uring sections of the runbooks above record the fallback patches
  and code paths that cover this.
