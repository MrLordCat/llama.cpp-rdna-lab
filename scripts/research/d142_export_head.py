#!/usr/bin/env python3
"""Export a Q6_K GGUF head and independent scalar checks, using stdlib only."""

import argparse
import json
import struct
from pathlib import Path


def unpack(stream, fmt):
    size = struct.calcsize(fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF")
    return struct.unpack(fmt, data)[0]


def string(stream):
    return stream.read(unpack(stream, "<Q")).decode("utf-8")


def value(stream, kind):
    formats = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if kind in formats:
        return unpack(stream, formats[kind])
    if kind == 8:
        return string(stream)
    if kind == 9:
        item_kind, count = unpack(stream, "<I"), unpack(stream, "<Q")
        if item_kind in formats:
            stream.seek(count * struct.calcsize(formats[item_kind]), 1)
        else:
            for _ in range(count):
                value(stream, item_kind)
        return None
    raise ValueError(f"unsupported GGUF metadata type {kind}")


def q6_scalar(block, index):
    half, rem = divmod(index, 128)
    quarter, lane = divmod(rem, 32)
    lo = block[half * 64 + lane + (quarter % 2) * 32]
    lo = (lo >> (4 * (quarter // 2))) & 15
    hi = (block[128 + half * 32 + lane] >> (2 * quarter)) & 3
    scale = struct.unpack_from("<b", block, 192 + index // 16)[0]
    delta = struct.unpack_from("<e", block, 208)[0]
    return delta * scale * ((lo | (hi << 4)) - 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.model.open("rb") as stream:
        if stream.read(4) != b"GGUF" or unpack(stream, "<I") not in (2, 3):
            raise ValueError("unsupported GGUF header")
        tensors, metadata = unpack(stream, "<Q"), unpack(stream, "<Q")
        alignment = 32
        for _ in range(metadata):
            key = string(stream)
            item = value(stream, unpack(stream, "<I"))
            if key == "general.alignment":
                alignment = int(item)
        head = None
        for _ in range(tensors):
            name = string(stream)
            shape = [unpack(stream, "<Q") for _ in range(unpack(stream, "<I"))]
            kind, offset = unpack(stream, "<I"), unpack(stream, "<Q")
            if name == "output.weight":
                head = shape, kind, offset
            if "shared_head_head" in name:
                raise ValueError("separate NextN head needs explicit selection")
        if head is None or head[1] != 14 or len(head[0]) != 2:
            raise ValueError("expected Q6_K output.weight")
        k, n = head[0]
        if k % 256:
            raise ValueError("Q6_K width must be a multiple of 256")
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        offset = data_start + head[2]
        size = k * n // 256 * 210
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream.seek(offset)
        with args.output.open("wb") as output:
            output.write(struct.pack("<8sII", b"D142Q6K\0", k, n))
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 8 * 1024 * 1024))
                if not chunk:
                    raise ValueError("truncated head payload")
                output.write(chunk)
                remaining -= len(chunk)
        checks = []
        for row in (0, 1, 17, 1023, n - 1):
            for col in (0, 15, 16, 31, 32, 63, 64, 127, 128, 255, k - 1):
                stream.seek(offset + (row * (k // 256) + col // 256) * 210)
                checks.append((row, col, q6_scalar(stream.read(210), col % 256)))
        check_path = args.output.with_suffix(".checks.txt")
        check_path.write_text("".join(f"{r} {c} {v:.10g}\n" for r, c, v in checks), encoding="utf-8")
    print(json.dumps({"k": k, "n": n, "head_bytes": size, "scalar_checks": len(checks)}))


if __name__ == "__main__":
    main()