"""D104: read the canonical bench history and print decode/prompt per lane.

Usage: python scripts/research/d104_decode_status.py [--since 2026-09-20] [--rows 12]
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

HISTORY = Path("build_logs/agent-workload/BENCH_RUNS.csv")


def lane_key(row: dict[str, str]) -> str:
    backend = row.get("build_backend", "")
    spec = row.get("spec_mode", "") or "none"
    extra = row.get("extra_args", "") or ""
    dev = ""
    m = re.search(r"--dev\s+(\S+)", extra)
    if m:
        dev = m.group(1)
    model = "mxfp4" if "MXFP4" in row.get("model", "").upper() else "q4km"
    return f"{backend}|{spec}|{dev}|{model}|ctx{row.get('ctx', '')}|L{row.get('task_ids', '')}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-09-20")
    ap.add_argument("--rows", type=int, default=12)
    args = ap.parse_args()

    with HISTORY.open("r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("timestamp", "") >= args.since]

    if not rows:
        print(f"no rows since {args.since}")
        return 1

    def fnum(value: str) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    print(f"rows since {args.since}: {len(rows)}")

    best: dict[str, list[tuple[float, dict[str, str]]]] = defaultdict(list)
    for row in rows:
        dec = fnum(row.get("decode_eval_tps", ""))
        if dec is None:
            continue
        best[lane_key(row)].append((dec, row))

    print("\n=== best decode per lane ===")
    print(f"{'lane':<62} {'decode':>7} {'prompt':>8} {'when':<17} label")
    for key in sorted(best, key=lambda k: -max(x[0] for x in best[k])):
        dec, row = max(best[key], key=lambda x: x[0])
        prompt = fnum(row.get("prompt_eval_tps", ""))
        print(f"{key:<62} {dec:>7.2f} {('' if prompt is None else f'{prompt:>8.1f}')} "
              f"{row.get('timestamp', '')[:16]:<17} {row.get('label', '')}")

    print(f"\n=== last {args.rows} rows ===")
    for row in rows[-args.rows:]:
        dec = fnum(row.get("decode_eval_tps", ""))
        prompt = fnum(row.get("prompt_eval_tps", ""))
        print(f"{row.get('timestamp', '')[:19]}  {row.get('build_backend', ''):<5} "
              f"spec={row.get('spec_mode', ''):<5} tasks={row.get('task_ids', ''):<10} "
              f"ctx={row.get('ctx', ''):>6} "
              f"dec={'' if dec is None else f'{dec:6.2f}'} "
              f"pp={'' if prompt is None else f'{prompt:7.1f}'}  {row.get('label', '')[:52]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
