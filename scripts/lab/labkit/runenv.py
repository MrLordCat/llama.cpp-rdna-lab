"""Runtime environment for lab child processes, mirroring scripts/lab/env.ps1.

Never mutates os.environ: callers pass the returned dict to a child process.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping

from . import paths


def _build_dir(binary: str | Path) -> Path:
    return Path(binary).resolve().parent.parent


def _read_cache(cache_path: Path) -> dict[str, str]:
    try:
        text = cache_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(":", 1)[0].strip()
        if key and key not in values:
            values[key] = value.strip()
    return values


def _truthy(value: str | None) -> bool:
    return (value or "").strip().upper() in ("ON", "1", "TRUE", "YES")


def classify_build(binary: str | Path) -> str:
    """Return 'rocm' | 'vulkan' | 'cpu' | 'unknown' for a llama-server binary."""
    cache = _read_cache(_build_dir(binary) / "CMakeCache.txt")
    if cache:
        compiler = cache.get("CMAKE_CXX_COMPILER", "").lower()
        if _truthy(cache.get("GGML_HIP")) or "_rocm_sdk_devel" in compiler:
            return "rocm"
        if _truthy(cache.get("GGML_VULKAN")):
            return "vulkan"
        return "cpu"
    name = _build_dir(binary).name.lower()
    if "rocm" in name or "hip" in name:
        return "rocm"
    if "vulkan" in name:
        return "vulkan"
    if "cpu" in name:
        return "cpu"
    return "unknown"


def _sdk_from_compiler(compiler: str) -> Path | None:
    normalized = compiler.strip().strip('"').replace("\\", "/")
    match = re.search(r"(?:^|/)_rocm_sdk_devel(?=/|$)", normalized, re.IGNORECASE)
    if not match:
        return None
    return Path(normalized[: match.end()])


def rocm_sdk_from_cache(binary: str | Path) -> Path | None:
    """SDK root named by the build's CMakeCache compiler, else paths.rocm_sdk()."""
    cache = _read_cache(_build_dir(binary) / "CMakeCache.txt")
    derived = _sdk_from_compiler(cache.get("CMAKE_CXX_COMPILER", ""))
    if derived is not None:
        return derived
    return paths.rocm_sdk()


def _norm_entry(entry: str) -> str:
    text = os.path.expandvars(entry.strip().strip('"'))
    text = re.sub(r"[\\/]+", "/", text).rstrip("/")
    return text.lower()


def _split_path(value: str) -> list[str]:
    return [part for part in value.split(os.pathsep) if part]


def _find_key(env: Mapping[str, str], name: str) -> str | None:
    for key in env:
        if key.upper() == name.upper():
            return key
    return None


def _extra_has(extra: Mapping[str, Any] | None, name: str) -> bool:
    return any(str(key).upper() == name.upper() for key in (extra or {}))


def runtime_env_checked(
    binary: str | Path,
    extra: dict[str, str | None] | None = None,
    base: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build the child env for a binary and return (env, warnings)."""
    source = os.environ if base is None else base
    env: dict[str, str] = {str(key): str(value) for key, value in source.items()}
    warnings: list[str] = []
    backend = classify_build(binary)
    prepend: list[Path] = []

    if backend == "rocm":
        sdk = rocm_sdk_from_cache(binary)
        if sdk is not None:
            sdk_bin = sdk / "bin"
            if sdk_bin.is_dir():
                prepend.append(sdk_bin)
            else:
                warnings.append(f"ROCm SDK bin folder not found: {sdk_bin}")
            env["HIP_PATH"] = str(sdk)
            env["ROCM_PATH"] = str(sdk)
        else:
            warnings.append(
                f"ROCm SDK not found for {binary} (set LAB_ROCM_SDK or LAB_ROCM_VENV)"
            )
        mingw = paths.mingw_bin()
        if mingw is not None:
            prepend.append(mingw)
        else:
            warnings.append(f"winlibs bin folder not found (set LAB_MINGW_BIN); default: {paths.MINGW_DEFAULT}")
    elif backend in ("vulkan", "cpu"):
        mingw = paths.mingw_bin()
        if mingw is not None:
            prepend.append(mingw)
        else:
            warnings.append(f"winlibs bin folder not found (set LAB_MINGW_BIN); default: {paths.MINGW_DEFAULT}")
        if backend == "vulkan" and not _extra_has(extra, "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"):
            env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1"
    else:
        warnings.append(f"unknown build backend for {binary}; no toolchain added to PATH")

    if prepend:
        path_key = _find_key(env, "PATH") or "PATH"
        old_parts = _split_path(env.get(path_key, ""))
        front: list[str] = []
        seen: set[str] = set()
        for directory in prepend:
            text = str(directory)
            norm = _norm_entry(text)
            if norm not in seen:
                seen.add(norm)
                front.append(text)
        kept = [part for part in old_parts if _norm_entry(part) not in seen]
        env[path_key] = os.pathsep.join(front + kept)

    for key, value in (extra or {}).items():
        existing = _find_key(env, key)
        if value is None:
            if existing is not None:
                env.pop(existing, None)
        else:
            env[existing or key] = str(value)
    return env, warnings


def runtime_env(
    binary: str | Path,
    extra: dict[str, str | None] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the child env for a binary (warnings are dropped; see runtime_env_checked)."""
    return runtime_env_checked(binary, extra, base)[0]


def env_diff(base: Mapping[str, str], env: Mapping[str, str]) -> dict[str, Any]:
    """Summarize env relative to base: added, changed, removed and path_prepended.

    PATH is reported only as the entries at the front of the new PATH that precede
    the unchanged tail; the full PATH is not repeated in the diff.
    """
    base_map = {str(key): str(value) for key, value in base.items()}
    env_map = {str(key): str(value) for key, value in env.items()}
    added: dict[str, str] = {}
    changed: dict[str, dict[str, str]] = {}
    for key, value in env_map.items():
        if key.upper() == "PATH":
            continue
        if key not in base_map:
            added[key] = value
        elif base_map[key] != value:
            changed[key] = {"from": base_map[key], "to": value}
    removed = sorted(key for key in base_map if key not in env_map)

    path_prepended: list[str] = []
    env_path_key = _find_key(env_map, "PATH")
    base_path_key = _find_key(base_map, "PATH")
    if env_path_key is not None:
        new_parts = _split_path(env_map[env_path_key])
        old_parts = _split_path(base_map[base_path_key]) if base_path_key is not None else []
        suffix = 0
        while suffix < len(new_parts) and suffix < len(old_parts):
            if _norm_entry(new_parts[-1 - suffix]) != _norm_entry(old_parts[-1 - suffix]):
                break
            suffix += 1
        path_prepended = new_parts[: len(new_parts) - suffix]
    return {
        "added": added,
        "changed": changed,
        "removed": removed,
        "path_prepended": path_prepended,
    }
