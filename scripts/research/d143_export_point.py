#!/usr/bin/env python3
"""CPU/file-only D143 point input export. Synthetic activations are not model quality."""

import argparse
import array
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

from d142_export_head import string, unpack, value
from d143_fp8_gemm_cpu_gate import decode_q4_block, f16

M, N, K = 17408, 1024, 5120


def locate_tensor(model, requested):
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF" or unpack(stream, "<I") not in (2, 3):
            raise ValueError("unsupported GGUF")
        nt, nm = unpack(stream, "<Q"), unpack(stream, "<Q")
        alignment = 32
        for _ in range(nm):
            key = string(stream)
            entry = value(stream, unpack(stream, "<I"))
            if key == "general.alignment":
                alignment = int(entry)
        matches = []
        for _ in range(nt):
            name = string(stream)
            dims = [unpack(stream, "<Q") for _ in range(unpack(stream, "<I"))]
            kind, offset = unpack(stream, "<I"), unpack(stream, "<Q")
            if kind == 12 and dims == [K, M] and ".ffn_" in name:
                matches.append((name, offset))
        selected = next((item for item in matches if item[0] == requested), None) if requested else next(iter(matches), None)
        if selected is None or alignment <= 0:
            raise ValueError("no matching Q4_K 5120x17408 FFN tensor")
        start = (stream.tell() + alignment - 1) // alignment * alignment
    return selected[0], start + selected[1]


def export(model, output, tensor=None):
    if sys.byteorder != "little" or array.array("f").itemsize != 4:
        raise RuntimeError("little-endian IEEE FP32 array storage required")
    name, offset = locate_tensor(model, tensor)
    # Never overwrite frozen inputs from a prior run.
    output.mkdir(parents=True, exist_ok=False)
    weights = output / "weights.q4k"
    activations = output / "activations.f32"
    byte_count = M * (K // 256) * 144
    digest = hashlib.sha256()
    with model.open("rb") as source, weights.open("xb") as dest:
        source.seek(offset)
        remaining = byte_count
        while remaining:
            chunk = source.read(min(remaining, 4 * 1024 * 1024))
            if not chunk:
                raise ValueError("truncated tensor")
            digest.update(chunk)
            dest.write(chunk)
            remaining -= len(chunk)
    rng = random.Random(42)
    bdigest = hashlib.sha256()
    with activations.open("xb") as dest:
        for col in range(N):
            column = array.array("f")
            for k in range(K):
                gain = 2.0 ** (((k // 128 + col) % 9) - 4)
                if col == 0:
                    x = 0.0
                elif col == 1:
                    x = 32.0 if k == 7 else 0.0
                else:
                    x = rng.uniform(-1, 1) * gain
                column.append(f16(x))
            payload = column.tobytes()
            bdigest.update(payload)
            dest.write(payload)
    sampled_rows = []
    with weights.open("rb") as source:
        for row in (0, 1, M // 2, M - 1):
            source.seek(row * (K // 256) * 144)
            first_block = source.read(144)
            decoded = [f16(x) for x in decode_q4_block(first_block)]
            sampled_rows.append({"row": row, "first_block_sha256": hashlib.sha256(first_block).hexdigest(),
                                 "first_block_fp16_min": min(decoded), "first_block_fp16_max": max(decoded)})
    report = {"stage": "CPU-only point inputs; GPU execution not approved",
              "tensor": name, "shape_m_n_k": [M, N, K], "group_k": 128,
              "model": str(model.resolve()), "model_bytes": model.stat().st_size,
              "tensor_offset": offset, "weights": str(weights.resolve()),
              "weights_bytes": byte_count, "weights_sha256": digest.hexdigest(),
              "activations": str(activations.resolve()), "activations_bytes": N * K * 4,
              "activations_sha256": bdigest.hexdigest(),
              "activation_contract": "seed42 synthetic FP16-rounded F32, varying K-group gains, zero col0, outlier col1",
              "quality_claim": False, "sampled_rows": sampled_rows, "gpu_calls": 0}
    (output / "inputs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensor")
    args = parser.parse_args()
    report = export(args.model, args.output_dir, args.tensor)
    print(json.dumps({key: report[key] for key in
                      ("tensor", "shape_m_n_k", "weights_bytes", "activations_bytes",
                       "weights_sha256", "activations_sha256", "quality_claim", "gpu_calls")}))


if __name__ == "__main__":
    main()
