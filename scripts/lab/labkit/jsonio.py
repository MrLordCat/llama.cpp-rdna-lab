"""JSON and text file helpers: atomic UTF-8 writes, BOM/UTF-16 aware reads."""

from __future__ import annotations

import codecs
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_json(path: str | Path, obj: Any) -> Path:
    """Atomically write JSON: UTF-8 without BOM, ensure_ascii=False, indent=2, final newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return target


def read_text_any(path: str | Path) -> str:
    """Read text, honouring UTF-8/UTF-16/UTF-32 BOMs; fall back to UTF-8 with errors replaced."""
    data = Path(path).read_bytes()
    if data.startswith(codecs.BOM_UTF8):
        return data[len(codecs.BOM_UTF8):].decode("utf-8", errors="replace")
    if data.startswith(codecs.BOM_UTF32_LE):
        return data[len(codecs.BOM_UTF32_LE):].decode("utf-32-le", errors="replace")
    if data.startswith(codecs.BOM_UTF32_BE):
        return data[len(codecs.BOM_UTF32_BE):].decode("utf-32-be", errors="replace")
    if data.startswith(codecs.BOM_UTF16_LE):
        return data[len(codecs.BOM_UTF16_LE):].decode("utf-16-le", errors="replace")
    if data.startswith(codecs.BOM_UTF16_BE):
        return data[len(codecs.BOM_UTF16_BE):].decode("utf-16-be", errors="replace")
    return data.decode("utf-8", errors="replace")


def read_json(path: str | Path) -> Any:
    """Parse JSON from a file read with read_text_any."""
    return json.loads(read_text_any(path))
