#!/usr/bin/env python3
"""D104: summarize GGML_SCHED_SPLIT_TIMING rows from a bench server.log.

Enable in the server environment:
    GGML_SCHED_SPLIT_TIMING=1            # per-split copy/compute/enqueue rows
    GGML_SCHED_SPLIT_TIMING_SYNC=1       # adds compute_sync column (blocks!)

Usage:
    python scripts/research/d104_split_timing.py <server.log|run-dir> [--tail N]
                                                 [--min-copy MS] [--by-backend]

Rows come from ggml/src/ggml-backend.cpp:1905-1917. `copy` is the host time
spent staging split inputs (for a cross-device split this is the layer-boundary
handoff: D2H + H2D, host-serialized), `compute` is the host enqueue time of the
split graph, `compute_sync` (only with _SYNC) is device execution.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROW = re.compile(
    r"split timing split=(\d+)/(\d+) backend=(\S+) backend_id=(\d+) cur_copy=(\d+) "
    r"nodes=(\d+) inputs=(\d+) first=(\S+) last=(\S+) copy=([0-9.]+) compute=([0-9.]+)"
    r"(?: compute_sync=([0-9.]+))?"
)


def rows_from(path: Path):
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = ROW.search(line)
        if not m:
            continue
        yield dict(
            idx=int(m.group(1)), n=int(m.group(2)), backend=m.group(3),
            nodes=int(m.group(6)), inputs=int(m.group(7)),
            first=m.group(8), last=m.group(9),
            copy=float(m.group(10)), compute=float(m.group(11)),
            csync=float(m.group(12)) if m.group(12) else None,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="server.log path or bench run directory")
    ap.add_argument("--tail", type=int, default=0, help="show only the last N rows")
    ap.add_argument("--min-copy", type=float, default=0.0, help="only rows with copy >= MS")
    ap.add_argument("--by-backend", action="store_true", help="backend aggregate only")
    args = ap.parse_args()

    p = Path(args.log)
    if p.is_dir():
        p = p / "server.log"
    if not p.exists():
        print(f"no such log: {p}", file=sys.stderr)
        return 2

    rows = list(rows_from(p))
    if not rows:
        print("no GGML_SCHED_SPLIT_TIMING rows (set GGML_SCHED_SPLIT_TIMING=1)", file=sys.stderr)
        return 1

    agg: dict[str, dict[str, float]] = {}
    for r in rows:
        a = agg.setdefault(r["backend"], dict(n=0, nodes=0, copy=0.0, compute=0.0, csync=0.0, csync_n=0))
        a["n"] += 1
        a["nodes"] += r["nodes"]
        a["copy"] += r["copy"]
        a["compute"] += r["compute"]
        if r["csync"] is not None:
            a["csync"] += r["csync"]
            a["csync_n"] += 1

    print(f"rows={len(rows)} graphs={rows[-1]['n']} log={p}")
    print(f"{'backend':<8}{'splits':>7}{'nodes':>8}{'sum_copy':>11}{'sum_compute':>13}{'sum_csync':>11}")
    for b, a in sorted(agg.items()):
        cs = f"{a['csync']:.2f}" if a["csync_n"] else "-"
        print(f"{b:<8}{a['n']:>7}{a['nodes']:>8}{a['copy']:>11.2f}{a['compute']:>13.2f}{cs:>11}")

    if args.by_backend:
        return 0

    sel = [r for r in rows if r["copy"] >= args.min_copy]
    if args.tail:
        sel = sel[-args.tail:]
    if sel:
        print(f"\n{'idx':>7}{'backend':>8}{'nodes':>7}{'inputs':>7}{'copy':>10}{'compute':>10}{'csync':>9}  last")
        for r in sel:
            cs = f"{r['csync']:.3f}" if r["csync"] is not None else "-"
            print(f"{r['idx']:>7}{r['backend']:>8}{r['nodes']:>7}{r['inputs']:>7}"
                  f"{r['copy']:>10.3f}{r['compute']:>10.3f}{cs:>9}  {r['last'][:34]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
