"""Cross-platform native Rust shared library and executable resolution helpers."""

from __future__ import annotations

import sys
from pathlib import Path


def cdylib_filename(crate_name: str, platform_name: str | None = None) -> str:
    """Return the platform-native cdylib filename for a Rust crate."""
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat.startswith("darwin"):
        return f"lib{crate_name}.dylib"
    if plat.startswith("win") or plat.startswith("cygwin"):
        return f"{crate_name}.dll"
    return f"lib{crate_name}.so"


def binary_filename(bin_name: str, platform_name: str | None = None) -> str:
    """Return the platform-native executable filename for a Rust binary."""
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat.startswith("win") or plat.startswith("cygwin"):
        return f"{bin_name}.exe"
    return bin_name


def rust_cdylib_candidates(
    repo_root: Path,
    crate_name: str,
    platform_name: str | None = None,
) -> tuple[Path, ...]:
    """Return ordered `(release, debug)` candidate paths for a compiled cdylib."""
    filename = cdylib_filename(crate_name, platform_name=platform_name)
    return (
        repo_root / "target" / "release" / filename,
        repo_root / "target" / "debug" / filename,
    )


def rust_binary_candidates(
    repo_root: Path,
    bin_name: str,
    platform_name: str | None = None,
) -> tuple[Path, ...]:
    """Return ordered `(release, debug)` candidate paths for a compiled binary."""
    filename = binary_filename(bin_name, platform_name=platform_name)
    return (
        repo_root / "target" / "release" / filename,
        repo_root / "target" / "debug" / filename,
    )


def find_rust_cdylib(
    repo_root: Path,
    crate_name: str,
    platform_name: str | None = None,
) -> Path | None:
    """Return the first existing compiled Rust cdylib for this platform, or `None`."""
    for path in rust_cdylib_candidates(repo_root, crate_name, platform_name=platform_name):
        if path.is_file():
            return path
    return None


def find_rust_binary(
    repo_root: Path,
    bin_name: str,
    platform_name: str | None = None,
) -> Path | None:
    """Return the first existing compiled Rust executable for this platform, or `None`."""
    for path in rust_binary_candidates(repo_root, bin_name, platform_name=platform_name):
        if path.is_file():
            return path
    return None
