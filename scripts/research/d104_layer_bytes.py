"""D104 G15: exact per-layer weight bytes for one GGUF, to price a layer split.

The dual-decode deficit has so far been normalised by graph *node* counts, but a
node is not a byte: `lm_head` alone is one node and about a gigabyte, while a
whole attention block is a dozen nodes of a few tens of megabytes. This script
answers the byte question directly from the file, so each split stage can be
priced in GB/s against its own window.

Usage:
  python scripts/research/d104_layer_bytes.py <model.gguf> [split_layer]

`split_layer` (default 33) is the first layer index that runs on the *second*
device, matching `first=RMS_NORM:norm-33` in the split-timing trace.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import gguf


def tensor_bytes(t: gguf.TensorInfo) -> int:
    # n_bytes is the stored size for quantised tensors (n_elements/blocks * block_size)
    return int(t.n_bytes)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    split_layer = int(sys.argv[2]) if len(sys.argv) > 2 else 33

    reader = gguf.GGUFReader(path, "r")
    arch = reader.get_field(reader.fields["general.architecture"].name) if "general.architecture" in reader.fields else None
    arch_name = arch.contents() if arch is not None else "?"

    per_layer: dict[int, int] = defaultdict(int)
    per_layer_n: dict[int, int] = defaultdict(int)
    rest: dict[str, int] = defaultdict(int)

    for t in reader.tensors:
        nbytes = tensor_bytes(t)
        name = t.name
        if name.startswith("blk."):
            parts = name.split(".")
            layer = int(parts[1])
            per_layer[layer] += nbytes
            per_layer_n[layer] += 1
        else:
            rest[name.split(".")[0]] += nbytes

    layers = sorted(per_layer)
    total = sum(per_layer.values()) + sum(rest.values())
    print(f"model          : {path}")
    print(f"architecture   : {arch_name}")
    print(f"tensors        : {len(reader.tensors)}")
    print(f"total bytes    : {total / 1e9:.3f} GB")
    print()
    print(f"{'group':<28} {'bytes GB':>10} {'share':>7} {'tensors':>8}")
    print("-" * 58)
    print(f"{'layers 0..' + str(split_layer - 1) + ' (first stage)':<28} "
          f"{sum(per_layer[l] for l in layers if l < split_layer) / 1e9:>10.3f} "
          f"{sum(per_layer[l] for l in layers if l < split_layer) / total * 100:>6.1f}% "
          f"{sum(per_layer_n[l] for l in layers if l < split_layer):>8}")
    print(f"{'layers ' + str(split_layer) + '..' + str(max(layers)) + ' (second stage)':<28} "
          f"{sum(per_layer[l] for l in layers if l >= split_layer) / 1e9:>10.3f} "
          f"{sum(per_layer[l] for l in layers if l >= split_layer) / total * 100:>6.1f}% "
          f"{sum(per_layer_n[l] for l in layers if l >= split_layer):>8}")
    for name in sorted(rest):
        print(f"{name:<28} {rest[name] / 1e9:>10.3f} {rest[name] / total * 100:>6.1f}% "
              f"{'-':>8}")
    print()
    print("per layer (GB):")
    row = []
    for l in layers:
        row.append(f"{l:>3}:{per_layer[l] / 1e9:6.3f}")
        if len(row) == 8:
            print("  " + "  ".join(row))
            row = []
    if row:
        print("  " + "  ".join(row))

    sizes = {l: per_layer[l] for l in layers}
    lo, hi = min(sizes.values()), max(sizes.values())
    print()
    print(f"layer size spread: min {lo / 1e9:.3f} GB, max {hi / 1e9:.3f} GB "
          f"({[l for l in layers if sizes[l] == hi]}), ratio {hi / lo:.2f}")

    for i, a in enumerate(sys.argv):
        if a == "--json" and i + 1 < len(sys.argv):
            out = Path(sys.argv[i + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "model": path,
                "split_layer": split_layer,
                "layers": {str(l): per_layer[l] for l in layers},
                "layer_tensors": {str(l): per_layer_n[l] for l in layers},
                "rest": {k: v for k, v in rest.items()},
                "total": total,
            }, indent=1), encoding="utf-8")
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
