# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packaging tests for native binary release archives."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tarfile

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCHIVE_SCRIPT = ROOT / "packaging/archive.py"


def _has_rust_docs() -> bool:
    try:
        sysroot = pathlib.Path(
            subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    docs = sysroot / "share/doc/rust"
    return (docs / "COPYRIGHT-library.html").is_file() or (docs / "COPYRIGHT.html").is_file()


def test_archive_rejects_invalid_flag_combinations(tmp_path: pathlib.Path):
    cli_bin = tmp_path / "flare"
    cli_bin.write_bytes(b"cli")

    cases = [
        (["--target", "x86_64-unknown-linux-gnu", "--output", str(tmp_path / "a.tgz")], "--binary is required"),
        (["--binary", str(tmp_path / "missing"), "--target", "x86_64-unknown-linux-gnu", "--output", str(tmp_path / "b.tgz")], "--binary must identify the executable"),
    ]
    for extra_args, expected_error in cases:
        result = subprocess.run(
            [sys.executable, str(ARCHIVE_SCRIPT), *extra_args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        assert expected_error in result.stderr


def test_release_archive_bundles_cli_with_notices(tmp_path: pathlib.Path):
    if not _has_rust_docs():
        pytest.skip("rust-docs component is not installed")
    cli_bin = tmp_path / "flare"
    cli_bin.write_bytes(b"cli-binary")
    output = tmp_path / "flare-linux.tgz"

    result = subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_SCRIPT),
            "--binary",
            str(cli_bin),
            "--target",
            "x86_64-unknown-linux-gnu",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    with tarfile.open(output, "r:gz") as archive:
        names = set(archive.getnames())
        for required in (
            "flare/flare",
            "flare/LICENSE",
            "flare/NOTICE",
            "flare/THIRD_PARTY_NOTICES.md",
            "flare/licenses/PyTorch.txt",
            "flare/third_party/rust/README.md",
            "flare/third_party/rust/packages.json",
            "flare/third_party/rust-standard-library/version.txt",
        ):
            assert required in names, f"missing {required}"
        member = archive.extractfile("flare/flare")
        assert member is not None and member.read() == b"cli-binary"
        readme = archive.extractfile("flare/third_party/rust/README.md")
        rust_readme = readme.read().decode("utf-8") if readme is not None else ""
        for manifest in (
            "flare-cli/Cargo.toml",
        ):
            assert manifest in rust_readme
        packages_member = archive.extractfile("flare/third_party/rust/packages.json")
        assert packages_member is not None
        packages = json.loads(packages_member.read().decode("utf-8"))
        package_names = {entry["name"] for entry in packages}
        assert "clap" in package_names


def test_cli_only_archive_preserves_linux_layout(tmp_path: pathlib.Path):
    if not _has_rust_docs():
        pytest.skip("rust-docs component is not installed")
    binary = tmp_path / "flare"
    binary.write_bytes(b"cli-only")

    linux_out = tmp_path / "flare-linux.tgz"
    subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_SCRIPT),
            "--binary",
            str(binary),
            "--target",
            "x86_64-unknown-linux-gnu",
            "--output",
            str(linux_out),
        ],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(linux_out, "r:gz") as archive:
        names = set(archive.getnames())
        assert "flare/flare" in names
