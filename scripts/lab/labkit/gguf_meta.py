"""Read GGUF header metadata (stdlib only): enough for the architecture and the trained context length.

Only the key/value section is read, and reading stops once every wanted key is found, so the vocabulary
arrays that follow are usually never walked.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO, Iterable

# GGUF value types
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING = 8
_ARRAY = 9


class GGUFError(ValueError):
    """Not a GGUF file, or a header this reader does not understand."""


def _read(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFError("truncated GGUF header")
    return data


def _u32(fh: BinaryIO) -> int:
    return struct.unpack("<I", _read(fh, 4))[0]


def _u64(fh: BinaryIO) -> int:
    return struct.unpack("<Q", _read(fh, 8))[0]


def _string(fh: BinaryIO) -> str:
    n = _u64(fh)
    if n > (1 << 24):
        raise GGUFError(f"string of {n} bytes in the header")
    return _read(fh, n).decode("utf-8", errors="replace")


def _value(fh: BinaryIO, vtype: int, keep: bool) -> Any:
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, _read(fh, struct.calcsize(fmt)))[0]
    if vtype == _STRING:
        return _string(fh)
    if vtype == _ARRAY:
        itype = _u32(fh)
        count = _u64(fh)
        if itype in _SCALARS and not keep:
            fh.seek(struct.calcsize(_SCALARS[itype]) * count, 1)
            return None
        items = [_value(fh, itype, keep) for _ in range(count)]
        return items if keep else None
    raise GGUFError(f"unknown GGUF value type {vtype}")


def read_metadata(path: str | Path, wanted: Iterable[str] | None = None) -> dict[str, Any]:
    """Header key/values of a GGUF file. With `wanted`, only those keys, and stop once all are found."""
    want = set(wanted) if wanted is not None else None
    out: dict[str, Any] = {}
    with open(path, "rb") as fh:
        if _read(fh, 4) != b"GGUF":
            raise GGUFError(f"{path}: not a GGUF file")
        version = _u32(fh)
        if version < 2:
            raise GGUFError(f"{path}: GGUF version {version} is not supported")
        _u64(fh)  # tensor count
        n_kv = _u64(fh)
        for _ in range(n_kv):
            key = _string(fh)
            vtype = _u32(fh)
            keep = want is None or key in want
            value = _value(fh, vtype, keep)
            if keep:
                out[key] = value
            if want is not None and want.issubset(out):
                break
    return out


def context_length(path: str | Path) -> tuple[str, int]:
    """(architecture, <arch>.context_length) of a GGUF model."""
    arch = read_metadata(path, ["general.architecture"]).get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise GGUFError(f"{path}: no general.architecture")
    key = f"{arch}.context_length"
    value = read_metadata(path, [key]).get(key)
    if not isinstance(value, int) or value <= 0:
        raise GGUFError(f"{path}: no {key}")
    return arch, int(value)
