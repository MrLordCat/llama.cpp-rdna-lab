"""D104: stage bytes vs device window => GB/s per stage, straight from run artifacts.

The dual decode deficit has been normalised by graph node counts, which are not
bytes. This tool prices every split in a recorded run against the exact GGUF
byte count of the layer range it covers, using:

  * `ggml_backend_sched_compute_splits: split timing ...` lines for the split
    composition (`first=` / `last=` give the layer range, `nodes=` the size);
  * `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING: dev=.. key=.. nodes=.. device_ms=..`
    lines for the device windows (decode rows only: < 100 ms);
  * the model file for per-layer weights (`gguf` reader, same accounting as
    `d104_layer_bytes.py`).

Usage:
  python scripts/research/d104_stage_rate.py <run-dir-or-log> [more...] [--all]
  python scripts/research/d104_stage_rate.py --scan build_logs/bench [--since 2026-09-27]

`--scan` walks run directories under the given root, keeps those whose `run.json`
mentions the family of interest and prints one row per split.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BYTES_JSON = REPO / "build_logs" / "agent-workload" / "d104_layer_bytes.json"

SPLIT_RE = re.compile(
    r"split timing split=(\d+)/(\d+) backend=(\S+) backend_id=(\d+) cur_copy=(\d+) nodes=(\d+) "
    r"inputs=(\d+) first=(\S+) last=(\S+) copy=([0-9.]+) compute=([0-9.]+)")
WIN_RE = re.compile(
    r"GRAPH_DEVICE_TIMING: dev=(\d+) key=(\S+) nodes=(\d+) uid=\d+ use=\d+ update=\d+ device_ms=([0-9.]+)")
LAYER_RE = re.compile(r"-(\d+)$")
DECODE_MS_MAX = 100.0


@lru_cache(maxsize=4)
def model_bytes(model: str) -> tuple[dict[int, int], int, int, int]:
    """(layer -> bytes, output bytes, token_embd bytes, total bytes)

    Read from the JSON produced by `d104_layer_bytes.py --json ...`; the gguf
    reader needs numpy, which is unstable on this machine (access violation on
    import in some processes).
    """
    if not BYTES_JSON.exists():
        raise SystemExit(
            f"missing {BYTES_JSON}; run:\n"
            "  $env:PYTHONPATH='$PWD\\gguf-py'; python scripts/research/d104_layer_bytes.py "
            "<model.gguf> 33 --json build_logs/agent-workload/d104_layer_bytes.json")
    j = json.loads(BYTES_JSON.read_text(encoding="utf-8"))
    per_layer = {int(k): v for k, v in j["layers"].items()}
    rest = j.get("rest", {})
    output = sum(v for k, v in rest.items() if k.startswith("output"))
    token_embd = sum(v for k, v in rest.items() if k.startswith("token_embd"))
    return per_layer, output, token_embd, int(j["total"])


def split_bytes(model: str, first: str, last: str) -> tuple[int, str]:
    per_layer, output, _token_embd, _total = model_bytes(model)
    m_first = LAYER_RE.search(first)
    if not m_first:
        return 0, "?"
    lo = int(m_first.group(1))
    name = first.split(":", 1)[-1].split("-")[0]
    if last.endswith("result_output"):
        hi = max(per_layer)
        b = sum(v for k, v in per_layer.items() if lo <= k <= hi) + output
        label = f"{lo}..{hi}+out"
    else:
        m_last = LAYER_RE.search(last)
        hi = int(m_last.group(1)) if m_last else lo
        b = sum(v for k, v in per_layer.items() if lo <= k <= hi)
        label = f"{lo}..{hi}"
        if name == "GET_ROWS":
            return 0, "embed"
    return b, label


def parse_run(run_dir: Path) -> dict:
    cfg = {}
    rj = run_dir / "run.json"
    if rj.exists():
        j = json.loads(rj.read_text(encoding="utf-8", errors="replace"))
        srv = j.get("server", {}) or {}
        lv = j.get("levels") or []
        level = "?"
        if isinstance(lv, list) and lv and isinstance(lv[0], dict):
            level = lv[0].get("value", "?")
        cfg = {
            "model": j.get("model", ""),
            "dev": srv.get("dev", "?"),
            "sm": srv.get("sm", "?"),
            "ts": srv.get("ts", "?"),
            "level": level,
        }
    log = run_dir / "server.log"
    if not log.exists():
        return {}
    splits: dict[str, dict] = {}
    windows: dict[tuple[int, int], list[float]] = defaultdict(list)
    windows_pre: dict[tuple[int, int], list[float]] = defaultdict(list)
    for line in log.open("r", encoding="utf-8", errors="replace"):
        m = SPLIT_RE.search(line)
        if m:
            backend = m.group(3)
            ms = float(m.group(11))
            e = splits.setdefault(backend, {
                "nodes": int(m.group(6)), "first": m.group(8), "last": m.group(9),
                "compute": [], "copy": [], "total": []})
            e["nodes"] = int(m.group(6))
            e["first"], e["last"] = m.group(8), m.group(9)
            if ms < DECODE_MS_MAX:
                e["compute"].append(ms)
                e["copy"].append(float(m.group(10)))
                e["total"].append(ms + float(m.group(10)))
            continue
        m = WIN_RE.search(line)
        if m:
            ms = float(m.group(4))
            if ms < DECODE_MS_MAX:
                windows[(int(m.group(1)), int(m.group(3)))].append(ms)
            else:
                windows_pre[(int(m.group(1)), int(m.group(3)))].append(ms)
    return {"cfg": cfg, "splits": splits, "windows": windows, "windows_pre": windows_pre}


def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def report(run_dir: Path, compact: bool = False) -> None:
    data = parse_run(run_dir)
    if not data or not data["splits"]:
        return
    cfg = data["cfg"]
    model = cfg.get("model") or ""
    if model and not Path(model).is_absolute():
        model = str(REPO / model)
    if compact:
        tag = run_dir.name.split("--")[0]
        for backend, e in sorted(data["splits"].items()):
            if not backend.startswith("ROCm"):
                continue
            b, label = split_bytes(model, e["first"], e["last"]) if model else (0, "?")
            gb = b / 1e9
            ns = [len(v) for k, v in data["windows"].items() if k[1] == e["nodes"]]
            dev = 0 if backend == "ROCm0" else 1
            w = med(data["windows"].get((dev, e["nodes"]), []))
            if not w or w != w:
                continue
            print(f"{tag:<34} {cfg.get('dev', '?'):<12} {backend:<6} {label:<12} "
                  f"GB={gb:6.3f} win={w:7.3f} rate={gb / (w / 1000.0):7.1f} "
                  f"nodes={e['nodes']:>5} wins={sum(ns):>4}")
            wp = med(data["windows_pre"].get((dev, e["nodes"]), []))
            if wp and wp == wp:
                print(f"{tag:<34} {cfg.get('dev', '?'):<12} {backend:<6} {label:<12} "
                      f"PREFILL win={wp:8.1f} rate={gb / (wp / 1000.0):7.1f} "
                      f"nodes={e['nodes']:>5}")
        return
    print(f"\n=== {run_dir.name}")
    print(f"    dev={cfg.get('dev')} sm={cfg.get('sm')} ts={cfg.get('ts')} "
          f"level={cfg.get('level')} model={Path(model).name if model else '?'}")
    print(f"    {'backend':<9} {'layers':<12} {'nodes':>6} {'GB':>7} {'win ms':>8} {'GB/s':>7} "
          f"{'copy ms':>8} {'n_win':>6}")
    tot_bytes = tot_ms = 0.0
    for backend, e in sorted(data["splits"].items()):
        b, label = split_bytes(model, e["first"], e["last"]) if model else (0, "?")
        gb = b / 1e9
        w = med(data["windows"].get((0 if backend == "ROCm0" else 1, e["nodes"]), []))
        if not w or w != w:  # empty or nan
            w = med(data["windows"].get((0, e["nodes"]), [])) or med(
                data["windows"].get((1, e["nodes"]), []))
        rate = gb / (w / 1000.0) if w and w == w else float("nan")
        n_win = len(data["windows"].get((0, e["nodes"]), [])) + len(
            data["windows"].get((1, e["nodes"]), []))
        print(f"    {backend:<9} {label:<12} {e['nodes']:>6} {gb:>7.3f} {w:>8.3f} {rate:>7.1f} "
              f"{med(e['copy']):>8.3f} {n_win:>6}")
        if backend.startswith("ROCm"):
            tot_bytes += gb
            tot_ms += w
    if tot_ms:
        print(f"    {'TOTAL':<9} {'':<12} {'':>6} {tot_bytes:>7.3f} {tot_ms:>8.3f} "
              f"{tot_bytes / (tot_ms / 1000.0):>7.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--scan", default=None, help="root with run directories")
    ap.add_argument("--since", default=None, help="only runs whose dir name sorts after this")
    ap.add_argument("--name", default=None, help="substring filter on the run directory name")
    ap.add_argument("--compact", action="store_true", help="one line per stage")
    args = ap.parse_args()

    dirs: list[Path] = []
    for p in args.paths:
        q = Path(p)
        dirs.append(q if q.is_dir() else q.parent)
    if args.scan:
        for d in sorted(Path(args.scan).iterdir()):
            if not d.is_dir():
                continue
            if args.name and args.name not in d.name:
                continue
            if args.since and d.name < args.since:
                continue
            dirs.append(d)
    for d in dirs:
        report(d, compact=args.compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
