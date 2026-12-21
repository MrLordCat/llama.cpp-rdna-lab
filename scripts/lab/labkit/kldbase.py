"""Cached KLD base files for the quality gate (TOOLING_PLAN 3.4).

A gate base lives in build_logs/kld-base/gate/ as <model>-c<ctx>-n<chunks>.kld with a
sidecar .json that records the model shards, model/data hashes, upstream commit and
run parameters. ensure_base reuses a matching sidecar or runs the upstream binary once.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
from pathlib import Path
from typing import Any, Callable

from . import jsonio, kld, paths, record

DEFAULT_GATE_BASE_DIR = "build_logs/kld-base/gate"
DEFAULT_BASE_OUT_DIR = "build_logs/lab/gate/kld-base"
_SPLIT_RE = re.compile(
    r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<total>\d{5})(?P<suffix>\.gguf)$",
    re.IGNORECASE,
)

class KldBaseError(RuntimeError):
    """A base file could not be reused or created."""

    def __init__(
        self, message: str, *, status: str = "failed", problems: list[str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.problems = list(problems or [message])

def gate_base_dir() -> Path:
    """Folder of the gate KLD bases (build_logs/kld-base/gate)."""
    return kld.resolve_path(DEFAULT_GATE_BASE_DIR)

def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")

def _abs(path: str | Path) -> str:
    return os.path.abspath(str(path))

def _resolve_model(model_path: str | Path) -> Path:
    return kld.resolve_path(model_path)

def _resolve_data(cfg: dict[str, Any]) -> Path:
    return kld.resolve_path(cfg.get("kld_data") or kld.DEFAULT_DATA)

def _base_dir(cfg: dict[str, Any]) -> Path:
    return kld.resolve_path(cfg.get("base_dir") or DEFAULT_GATE_BASE_DIR)

def _base_ub(cfg: dict[str, Any]) -> int:
    return int(cfg.get("ub") or 1024)

def base_paths(
    model_key: str, ctx: int, chunks: int, cfg: dict[str, Any]
) -> tuple[Path, Path]:
    """Paths of the base file and its sidecar.

    The base runs upstream with the check's own ubatch size, so a decode check (-ub 1) compares the fork
    with upstream on the same path; the ubatch size is therefore part of the name.
    """
    directory = _base_dir(cfg)
    kld_path = directory / f"{model_key}-c{int(ctx)}-n{int(chunks)}-u{_base_ub(cfg)}.kld"
    return kld_path, kld_path.with_suffix(".json")

def model_shards(model_path: str | Path) -> list[Path]:
    """All shard files of a split GGUF (or the model file itself)."""
    path = Path(model_path)
    match = _SPLIT_RE.match(path.name)
    if not match:
        return [path]
    total = int(match.group("total"))
    return [
        path.parent
        / f"{match.group('prefix')}-{index:05d}-of-{total:05d}{match.group('suffix')}"
        for index in range(1, total + 1)
    ]

def shard_info(model_path: str | Path) -> list[dict[str, Any]]:
    """Bytes and mtime_ns of every model shard (raises OSError when one is missing)."""
    out: list[dict[str, Any]] = []
    for shard in model_shards(model_path):
        stat = shard.stat()
        out.append({
            "path": _abs(shard),
            "bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        })
    return out

def _cache_of(db: Any, cache: Any = None) -> Any:
    if cache is not None:
        return cache
    if db is not None:
        return getattr(db, "hash_cache", None)
    return None

def file_sha256(path: str | Path, cache: Any = None) -> str:
    """sha256 of one file, cached by (absolute path, size, mtime_ns) when cache allows."""
    target = Path(path)
    stat = target.stat()
    key = (_abs(target), int(stat.st_size), int(stat.st_mtime_ns))
    cached = None
    if cache is not None:
        try:
            cached = cache.get(key)
        except Exception:
            cached = None
    if isinstance(cached, str) and cached:
        return cached
    hasher = hashlib.sha256()
    with open(target, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    if cache is not None:
        try:
            if hasattr(cache, "put"):
                cache.put(key, digest)
            else:
                cache[key] = digest
        except Exception:
            pass
    return digest

def human_size(value: int) -> str:
    """Human-readable byte size (B, KiB, MiB, GiB, TiB)."""
    size = float(max(0, int(value)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"

def base_info(
    model_key: str,
    model_path: str | Path,
    ctx: int,
    chunks: int,
    cfg: dict[str, Any],
    *,
    db: Any = None,
    cache: Any = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Inspect the cached base for (model_key, ctx, chunks) and say whether it is reusable."""
    kld_path, sidecar_path = base_paths(model_key, ctx, chunks, cfg)
    resolved_model = _resolve_model(model_path)
    resolved_data = _resolve_data(cfg)
    info: dict[str, Any] = {
        "model_key": model_key,
        "path": str(kld_path),
        "sidecar": str(sidecar_path),
        "exists": kld_path.is_file(),
        "reusable": False,
        "reasons": [],
        "size_bytes": 0,
        "size_text": None,
        "hash_verified": bool(verify_hashes),
    }
    reasons: list[str] = info["reasons"]
    if info["exists"]:
        try:
            info["size_bytes"] = int(kld_path.stat().st_size)
            info["size_text"] = human_size(info["size_bytes"])
        except OSError:
            info["exists"] = False
    if not info["exists"]:
        reasons.append("base file missing")
    if not sidecar_path.is_file():
        reasons.append("sidecar missing")
        return info
    try:
        sidecar = jsonio.read_json(sidecar_path)
    except (OSError, ValueError) as exc:
        reasons.append(f"sidecar unreadable: {exc}")
        return info
    if not isinstance(sidecar, dict):
        reasons.append("sidecar is not an object")
        return info
    if sidecar.get("model") != str(resolved_model):
        reasons.append("model path changed")
    try:
        shards = shard_info(resolved_model)
    except OSError as exc:
        reasons.append(f"model shard unreadable: {exc}")
        shards = []
    if shards:
        if sidecar.get("shards") != shards:
            reasons.append("model shards changed (bytes or mtime)")
        total = sum(int(item["bytes"]) for item in shards)
        if sidecar.get("model_bytes") != total:
            reasons.append("model bytes changed")
        try:
            if verify_hashes:
                digest = file_sha256(shards[0]["path"], _cache_of(db, cache))
                if sidecar.get("model_sha256") != digest:
                    reasons.append("model sha256 changed")
            elif not sidecar.get("model_sha256"):
                reasons.append("sidecar has no model sha256")
        except OSError as exc:
            reasons.append(f"model unreadable: {exc}")
    if sidecar.get("data") != str(resolved_data):
        reasons.append("data path changed")
    try:
        data_digest = file_sha256(resolved_data, _cache_of(db, cache))
        if sidecar.get("data_sha256") != data_digest:
            reasons.append("data sha256 changed")
    except OSError as exc:
        reasons.append(f"data unreadable: {exc}")
    if sidecar.get("ctx") != int(ctx):
        reasons.append("ctx changed")
    if sidecar.get("chunks") != int(chunks):
        reasons.append("chunks changed")
    if sidecar.get("ub") != _base_ub(cfg):
        reasons.append("ubatch size changed")
    configured = str(cfg.get("upstream_commit") or "")
    head = kld.upstream_head()
    if configured and not head.startswith(configured):
        reasons.append(
            f"upstream HEAD {head or 'unknown'} does not start with {configured}"
        )
    elif sidecar.get("upstream_commit") != head:
        reasons.append("upstream commit changed")
    info["reusable"] = bool(info["exists"]) and not reasons
    return info

def _base_run(
    cfg: dict[str, Any],
    model_key: str,
    model_resolved: Path,
    ctx: int,
    chunks: int,
) -> kld.PerplexityRun:
    kld_path, _ = base_paths(model_key, ctx, chunks, cfg)
    return kld.PerplexityRun(
        name=f"{model_key}-c{int(ctx)}-n{int(chunks)}-u{_base_ub(cfg)}_base",
        impl="upstream",
        model=str(model_resolved),
        mode="base",
        base=kld_path.name,
        base_dir=str(_base_dir(cfg)),
        ctx=int(ctx),
        chunks=int(chunks),
        dev=str(cfg.get("upstream_dev") or "Vulkan1,Vulkan0"),
        ts=str(cfg.get("ts") or "1,1"),
        kv=str(cfg.get("kv") or "f16"),
        b=int(cfg.get("b") or 2048),
        ub=_base_ub(cfg),
        threads=int(cfg.get("threads") or 8),
        data=str(cfg.get("kld_data") or kld.DEFAULT_DATA),
        bin=str(cfg.get("upstream_binary") or ""),
    )

def ensure_base(
    model_key: str,
    model_path: str | Path,
    ctx: int,
    chunks: int,
    cfg: dict[str, Any],
    *,
    echo: Callable[[str], None] = print,
    ignore_events: bool = False,
    db: Any = None,
) -> Path:
    """Return the cached gate base for (model_key, ctx, chunks), creating it if stale/missing."""
    own_db = None
    if db is None:
        try:
            own_db = record.open_db()
            db = own_db
        except Exception:
            db = None
    cache = getattr(db, "hash_cache", None) if db is not None else None
    try:
        info = base_info(
            model_key, model_path, ctx, chunks, cfg, db=db, cache=cache, verify_hashes=True
        )
        kld_path = Path(info["path"])
        sidecar_path = Path(info["sidecar"])
        if info["reusable"]:
            echo(f"kld-base: reuse {kld_path.name}")
            return kld_path
        resolved_model = _resolve_model(model_path)
        configured = str(cfg.get("upstream_commit") or "")
        head = kld.upstream_head()
        if configured and not head.startswith(configured):
            message = (
                f"upstream checkout HEAD {head or 'unknown'} does not start with "
                f"{configured} ({paths.UPSTREAM_DIR})"
            )
            raise KldBaseError(message, status="refused", problems=[message])
        try:
            shards = shard_info(resolved_model)
        except OSError as exc:
            message = f"model shard not readable: {exc}"
            raise KldBaseError(message, status="refused", problems=[message]) from exc
        resolved_data = _resolve_data(cfg)
        if not resolved_data.is_file():
            message = f"data file not found: {resolved_data}"
            raise KldBaseError(message, status="refused", problems=[message])
        for stale in (sidecar_path, kld_path):
            try:
                if stale.exists():
                    stale.unlink()
            except OSError:
                pass
        echo(f"kld-base: creating {kld_path.name} ({'; '.join(info['reasons']) or 'no cache'})")
        run = _base_run(cfg, model_key, resolved_model, ctx, chunks)
        out_dir = kld.resolve_path(cfg.get("base_out_dir") or DEFAULT_BASE_OUT_DIR)
        result = kld.run_one(
            run, out_dir, echo=echo, lane="gate-kldbase", db=db, ignore_events=ignore_events
        )
        status = str(result.get("status") or "error")
        if status != "ok":
            problems = [
                str(item) for item in (result.get("problems") or result.get("fatal_lines") or [])
            ]
            if result.get("reason"):
                problems.insert(0, str(result["reason"]))
            if not problems:
                problems = [f"base run ended with status {status}"]
            if status == "interrupted":
                raise KldBaseError(problems[0], status="interrupted", problems=problems)
            if status == "refused":
                raise KldBaseError("; ".join(problems), status="refused", problems=problems)
            raise KldBaseError("; ".join(problems), status="failed", problems=problems)
        if not kld_path.is_file():
            message = f"base run finished but wrote no file: {kld_path}"
            raise KldBaseError(message, status="failed", problems=[message])
        sidecar = {
            "model": str(resolved_model),
            "model_key": model_key,
            "model_bytes": sum(int(item["bytes"]) for item in shards),
            "shards": shards,
            "model_sha256": file_sha256(shards[0]["path"], cache),
            "data": str(resolved_data),
            "data_sha256": file_sha256(resolved_data, cache),
            "ctx": int(ctx),
            "chunks": int(chunks),
            "ub": int(run.ub),
            "b": int(run.b),
            "upstream_binary": str(kld.binary_path(run)),
            "upstream_commit": head,
            "created": _now_iso(),
        }
        jsonio.write_json(sidecar_path, sidecar)
        try:
            size_text = human_size(kld_path.stat().st_size)
        except OSError:
            size_text = "unknown size"
        echo(f"kld-base: created {kld_path.name} ({size_text})")
        return kld_path
    finally:
        if own_db is not None:
            try:
                own_db.close()
            except Exception:
                pass

def list_bases(base_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Cached gate bases in base_dir (default gate_base_dir()), sorted by name."""
    directory = Path(base_dir) if base_dir is not None else gate_base_dir()
    if not directory.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for kld_path in sorted(directory.glob("*.kld")):
        sidecar_path = kld_path.with_suffix(".json")
        meta: dict[str, Any] = {}
        if sidecar_path.is_file():
            try:
                loaded = jsonio.read_json(sidecar_path)
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                meta = {}
        try:
            size_bytes = int(kld_path.stat().st_size)
        except OSError:
            size_bytes = 0
        entries.append({
            "name": kld_path.name,
            "path": str(kld_path),
            "sidecar": str(sidecar_path),
            "size_bytes": size_bytes,
            "size_text": human_size(size_bytes),
            "model": meta.get("model"),
            "model_key": meta.get("model_key") or kld_path.stem.split("-c", 1)[0],
            "ctx": meta.get("ctx"),
            "chunks": meta.get("chunks"),
            "upstream_commit": meta.get("upstream_commit"),
            "created": meta.get("created"),
            "has_sidecar": bool(meta),
        })
    return entries

def delete_base(name: str, base_dir: str | Path | None = None) -> list[Path]:
    """Delete a gate base and its sidecar; returns the removed paths ([] when absent)."""
    text = str(name or "").strip()
    if text.endswith(".kld"):
        text = text[:-4]
    if not text or text in (".", "..") or Path(text).name != text or "/" in text or "\\" in text:
        raise ValueError(f"invalid base name: {name!r}")
    directory = Path(base_dir) if base_dir is not None else gate_base_dir()
    removed: list[Path] = []
    for target in (directory / f"{text}.kld", directory / f"{text}.json"):
        if target.is_file():
            target.unlink()
            removed.append(target)
    return removed
