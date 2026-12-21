"""Repository root and toolchain paths, mirroring scripts/lab/env.ps1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "AGENTS.md").is_file():
            return candidate
    raise RuntimeError(f"repository root (AGENTS.md) not found above {here}")


ROOT = _find_root()
PARENT = ROOT.parent

MINGW_DEFAULT = PARENT / "toolchains" / "winlibs-ucrt" / "mingw64" / "bin"
ROCM_VENV_DEFAULT = PARENT / "rocm102-venv"
ROCM_SDK_REL = Path("Lib") / "site-packages" / "_rocm_sdk_devel"
VULKAN_SDK_ROOT = Path(r"C:\VulkanSDK")
UPSTREAM_DIR = Path(
    os.path.abspath(
        os.path.expandvars(
            os.environ.get("LAB_UPSTREAM") or str(PARENT / "llama.cpp-upstream")
        )
    )
)


class ToolchainError(FileNotFoundError):
    """A required toolchain directory is missing."""


def _clean(value: str) -> str:
    return os.path.expandvars(value.strip().strip('"'))


def _abs(value: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(value)))


def _candidate(env_var: str, default: Path) -> Path:
    value = os.environ.get(env_var)
    if value and value.strip():
        return _abs(_clean(value))
    return _abs(default)


def _version_key(name: str) -> tuple[int, int, int, int] | None:
    parts = name.split(".")
    if not parts or len(parts) > 4 or not all(part.isdigit() for part in parts):
        return None
    numbers = [int(part) for part in parts]
    numbers.extend([0] * (4 - len(numbers)))
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def _latest_version_dir(root: Path) -> Path | None:
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    best: tuple[tuple[int, int, int, int], Path] | None = None
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
        except OSError:
            continue
        key = _version_key(entry.name)
        if key is not None and (best is None or key > best[0]):
            best = (key, entry)
    return best[1] if best else None


def mingw_bin() -> Path | None:
    """winlibs bin directory (LAB_MINGW_BIN or the default), or None if absent."""
    path = _candidate("LAB_MINGW_BIN", MINGW_DEFAULT)
    return path if path.is_dir() else None


def vulkan_sdk() -> Path | None:
    """Newest Vulkan SDK root (VULKAN_SDK or C:\\VulkanSDK\\<ver>), or None."""
    override = os.environ.get("VULKAN_SDK")
    if override and override.strip():
        path = _abs(_clean(override))
    else:
        found = _latest_version_dir(VULKAN_SDK_ROOT)
        if found is None:
            return None
        path = found
    return path if path.is_dir() else None


def rocm_venv() -> Path | None:
    """ROCm Python venv root (LAB_ROCM_VENV or the default), or None."""
    path = _candidate("LAB_ROCM_VENV", ROCM_VENV_DEFAULT)
    return path if path.is_dir() else None


def rocm_sdk() -> Path | None:
    """ROCm 10.2 SDK root (LAB_ROCM_SDK, or LAB_ROCM_VENV + Lib/site-packages/...)."""
    override = os.environ.get("LAB_ROCM_SDK")
    if override and override.strip():
        path = _abs(_clean(override))
    else:
        path = _candidate("LAB_ROCM_VENV", ROCM_VENV_DEFAULT) / ROCM_SDK_REL
    return path if path.is_dir() else None


def _require(path: Path | None, variable: str, what: str, expected: Path) -> Path:
    if path is None:
        raise ToolchainError(
            f"{what} not found: {expected} (set {variable} or create the default path)"
        )
    return path


def require_mingw_bin() -> Path:
    return _require(mingw_bin(), "LAB_MINGW_BIN", "winlibs bin", _candidate("LAB_MINGW_BIN", MINGW_DEFAULT))


def require_vulkan_sdk() -> Path:
    override = os.environ.get("VULKAN_SDK")
    expected: Any = _abs(_clean(override)) if override and override.strip() else VULKAN_SDK_ROOT
    return _require(vulkan_sdk(), "VULKAN_SDK", "Vulkan SDK", expected)


def require_rocm_venv() -> Path:
    return _require(rocm_venv(), "LAB_ROCM_VENV", "ROCm venv", _candidate("LAB_ROCM_VENV", ROCM_VENV_DEFAULT))


def require_rocm_sdk() -> Path:
    override = os.environ.get("LAB_ROCM_SDK")
    if override and override.strip():
        expected = _abs(_clean(override))
    else:
        expected = _candidate("LAB_ROCM_VENV", ROCM_VENV_DEFAULT) / ROCM_SDK_REL
    return _require(rocm_sdk(), "LAB_ROCM_SDK or LAB_ROCM_VENV", "ROCm SDK", expected)
