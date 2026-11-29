"""D104 G18: compare in-kernel cycles/byte across lanes, matched by shape.

Reads `MMVQ_CYCLES_TYPE` lines written by `d104_mmvq_cycles_probe.cuh` (hooks in
`ggml/src/ggml-cuda/mmvq.cu`) out of bench2 run directories and prints one row per
(type, K, rows) shape with the median cycles/byte per device, so lanes are only
compared at identical shapes (the aggregate mixes shapes whose cost differs by
more than 2x).

Usage:
  python scripts/research/d104_cyc_compare.py <run-dir-or-glob> [more...]
  python scripts/research/d104_cyc_compare.py --solo <glob> --dual <glob>
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from pathlib import Path

RE = re.compile(r"dev=(\d+) type=(\S+) K=(\d+) rows=(\d+) n=(\d+) cyc_med=(\S+) "
                r"bytes=(\S+) cyc_per_byte=(\S+)")


def load(patterns: list[str]) -> dict[tuple[int, int, int], tuple[float, int, float, str]]:
    out: dict[tuple[int, int, int], tuple[float, int, float, str]] = {}
    for pat in patterns:
        for d in sorted(glob.glob(pat)):
            if os.path.isfile(d):
                d = os.path.dirname(d)
            log = os.path.join(d, "server.log")
            if not os.path.exists(log):
                continue
            for line in open(log, encoding="utf-8", errors="replace"):
                m = RE.search(line)
                if not m:
                    continue
                dev = int(m.group(1))
                key = (dev, int(m.group(3)), int(m.group(4)))
                out[key] = (float(m.group(8)), int(m.group(5)), float(m.group(7)), m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--solo", default=None)
    ap.add_argument("--dual", default=None)
    args = ap.parse_args()

    solo = load([args.solo] if args.solo else args.paths[:1])
    dual = load([args.dual] if args.dual else args.paths[1:]) if (args.dual or len(args.paths) > 1) else {}
    keys = sorted({(k[1], k[2]) for k in list(solo) + list(dual)})

    print(f"{'K':>7} {'rows':>8} {'MB':>7} | {'solo':>9} {'n':>5} | {'dual dev0':>9} {'n':>5} | "
          f"{'dual dev1':>9} {'n':>5} | {'dual/solo':>9}")
    print("-" * 92)
    for k in keys:
        s = solo.get((0, k[0], k[1]))
        d0 = dual.get((0, k[0], k[1]))
        d1 = dual.get((1, k[0], k[1]))
        ref = s or d0 or d1
        mb = ref[2] / 1e6 if ref else 0.0

        def f(x: tuple[float, int, float, str] | None, idx: int) -> str:
            return f"{x[0]:.6f}" if x else "-"

        ratio = "-"
        vals = [x for x in (d0, d1) if x]
        if s and vals:
            mean = sum(x[0] for x in vals) / len(vals)
            ratio = f"{mean / s[0]:.3f}"
        print(f"{k[0]:>7} {k[1]:>8} {mb:>7.1f} | {f(s, 0):>9} {(s[1] if s else 0):>5} | "
              f"{f(d0, 0):>9} {(d0[1] if d0 else 0):>5} | {f(d1, 0):>9} {(d1[1] if d1 else 0):>5} | "
              f"{ratio:>9}")
    print()
    print("ratio = mean(dual dev0, dev1) / solo at the same shape; < 1 means the split lane "
          "runs the kernel in fewer cycles per byte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
