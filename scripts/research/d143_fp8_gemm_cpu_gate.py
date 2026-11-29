#!/usr/bin/env python3
"""CPU-only D143 FP8 algebra scout on a few real Q4_K weight rows.

Synthetic activations are not calibration or model-quality evidence.
No backend libraries, NumPy, model loading, GPU discovery or GPU calls.
"""

import argparse
import bisect
import hashlib
import json
import math
import random
import struct
from pathlib import Path

from d142_export_head import string, unpack, value


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def decode_fp8(code, mode):
    exponent, mantissa = (code >> 3) & 15, code & 7
    if exponent == 15 and (mode == "storage240" or mantissa == 7):
        return math.nan
    result = mantissa / 512 if exponent == 0 else math.ldexp(1 + mantissa / 8, exponent - 7)
    return -result if code & 128 else result


OCP_VALUES = [decode_fp8(code, "ocp448") for code in range(127)]


def encode_fp8(x, mode):
    x = f32(x)
    if math.isnan(x):
        return 127
    sign = 128 if x < 0 else 0
    magnitude = abs(x)
    if mode == "storage240":
        # Portable HIP storage converter in fp8.cuh: ties up in magnitude;
        # subnormal carry is clamped to mantissa 7, not exponent 1.
        magnitude = min(magnitude, 240)
        bits = struct.unpack("<I", struct.pack("<f", magnitude))[0]
        exponent = (bits >> 23) & 255
        if exponent < 121:
            return sign | min(7, math.floor(f32(magnitude * 512) + 0.5))
        exponent -= 120
        mantissa = ((bits & 0x7FFFFF) + 0x80000) >> 20
        exponent += mantissa >> 3
        return sign | (119 if exponent > 14 else (exponent << 3) | (mantissa & 7))
    if mode != "ocp448":
        raise ValueError(mode)
    magnitude = min(magnitude, 448)
    upper = bisect.bisect_left(OCP_VALUES, magnitude)
    if upper == 0:
        return sign
    lower = upper - 1
    lo_distance = magnitude - OCP_VALUES[lower]
    hi_distance = OCP_VALUES[upper] - magnitude
    # Native OCP model: round to nearest, ties to even. Hardware gate pending.
    chosen = lower if lo_distance < hi_distance or (lo_distance == hi_distance and lower % 2 == 0) else upper
    return sign | chosen


def scale_min(scales, group):
    if group < 4:
        return scales[group] & 63, scales[group + 4] & 63
    return ((scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4))


def decode_q4_block(block):
    if len(block) != 144:
        raise ValueError("truncated Q4_K block")
    delta, minimum = struct.unpack_from("<ee", block)
    scales, quants = block[4:16], block[16:]
    output = []
    for pair in range(4):
        packed = quants[pair * 32:(pair + 1) * 32]
        for half in range(2):
            scale, offset = scale_min(scales, pair * 2 + half)
            output.extend(f32(delta * scale * ((byte >> (4 * half)) & 15) - minimum * offset)
                          for byte in packed)
    return output


def read_weight_rows(model, requested_tensor):
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF" or unpack(stream, "<I") not in (2, 3):
            raise ValueError("unsupported GGUF")
        tensor_count, metadata_count = unpack(stream, "<Q"), unpack(stream, "<Q")
        alignment = 32
        for _ in range(metadata_count):
            key = string(stream)
            item = value(stream, unpack(stream, "<I"))
            if key == "general.alignment":
                alignment = int(item)
        if alignment <= 0:
            raise ValueError("invalid GGUF alignment")
        candidates = []
        for _ in range(tensor_count):
            name = string(stream)
            shape = [unpack(stream, "<Q") for _ in range(unpack(stream, "<I"))]
            kind, offset = unpack(stream, "<I"), unpack(stream, "<Q")
            if kind == 12 and len(shape) == 2 and shape[0] == 5120 and ".ffn_" in name:
                candidates.append((name, shape, offset))
        if requested_tensor:
            selected = next((entry for entry in candidates if entry[0] == requested_tensor), None)
        else:
            preferred = "blk.0.ffn_gate.weight"
            selected = next((entry for entry in candidates if entry[0] == preferred), None)
            if selected is None and candidates:
                selected = candidates[0]
        if selected is None:
            raise ValueError("no matching Q4_K FFN tensor")
        name, (width, height), offset = selected
        if width % 256:
            raise ValueError("Q4_K width must be divisible by 256")
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        row_indices = sorted({0, 1, height // 2, height - 1})
        row_bytes = width // 256 * 144
        rows, digest = [], hashlib.sha256()
        for row in row_indices:
            stream.seek(data_start + offset + row * row_bytes)
            payload = stream.read(row_bytes)
            if len(payload) != row_bytes:
                raise ValueError("truncated tensor payload")
            digest.update(payload)
            rows.append([x for start in range(0, row_bytes, 144)
                         for x in decode_q4_block(payload[start:start + 144])])
    return rows, {"tensor": name, "shape_k_m": [width, height], "row_indices": row_indices,
                  "sampled_payload_bytes": row_bytes * len(rows),
                  "sampled_payload_sha256": digest.hexdigest()}


def quantize_groups(values, group_size, mode):
    if not all(math.isfinite(x) for x in values):
        raise ValueError("non-finite input")
    maximum = 240 if mode == "storage240" else 448
    result = []
    for start in range(0, len(values), group_size):
        group = values[start:start + group_size]
        largest = max(map(abs, group), default=0)
        scale = f32(largest / maximum) if largest else 1.0
        if scale == 0:
            scale = largest  # protect extremely small finite FP32 groups
        quantized = [decode_fp8(encode_fp8(f32(x / scale), mode), mode) for x in group]
        result.append((scale, quantized))
    return result


def scaled_dot(a_groups, b_groups):
    if len(a_groups) != len(b_groups):
        raise ValueError("incompatible group counts")
    result = 0.0
    for (sa, aa), (sb, bb) in zip(a_groups, b_groups):
        if len(aa) != len(bb):
            raise ValueError("incompatible groups")
        partial = f32(math.fsum(x * y for x, y in zip(aa, bb)))
        result = f32(result + f32(f32(partial * sa) * sb))
    return result


def reconstructed_dot(a_groups, b_groups):
    terms = [x * sa * y * sb for (sa, aa), (sb, bb) in zip(a_groups, b_groups)
             for x, y in zip(aa, bb)]
    return math.fsum(terms), math.fsum(map(abs, terms))


def self_checks():
    checks = 0
    for mode, count in (("storage240", 120), ("ocp448", 127)):
        for code in list(range(count)) + list(range(128, 128 + count)):
            decoded = decode_fp8(code, mode)
            assert decode_fp8(encode_fp8(decoded, mode), mode) == decoded
            checks += 1
    for x, storage, native in ((1.0625, 57, 56), (15 / 1024, 7, 8),
                               (256, 119, 120), (-256, 247, 248), (0, 0, 0)):
        assert encode_fp8(x, "storage240") == storage
        assert encode_fp8(x, "ocp448") == native
        checks += 2
    assert math.isnan(decode_fp8(120, "storage240"))
    assert decode_fp8(120, "ocp448") == 256
    checks += 2
    block = struct.pack("<ee", 2, 0.5) + bytes([5] * 4 + [3] * 4 + [0x35] * 4) + bytes([0x66] * 128)
    assert decode_q4_block(block) == [58.5] * 256
    checks += 256
    for mode in ("storage240", "ocp448"):
        a = quantize_groups([1, 1, 16, 16], 2, mode)
        b = quantize_groups([1, 1, 4, 4], 2, mode)
        assert abs(scaled_dot(a, b) - 130) < 0.0001
        wrong = sum(math.fsum(x * y for x, y in zip(aa, bb))
                    for (_, aa), (_, bb) in zip(a, b)) * a[0][0] * b[0][0]
        assert abs(wrong - 130) > 100
        checks += 2
        for width in (1, 127, 128, 129, 255, 257):
            a = quantize_groups([1.0] * width, 128, mode)
            b = quantize_groups([2.0] * width, 128, mode)
            assert abs(scaled_dot(a, b) - 2 * width) < 0.001
            checks += 1
        zeros = quantize_groups([0.0] * 129, 128, mode)
        twos = quantize_groups([2.0] * 129, 128, mode)
        assert scaled_dot(zeros, twos) == 0.0
        tiny = f32(1e-44)
        assert scaled_dot(quantize_groups([tiny], 128, mode),
                  quantize_groups([1.0], 128, mode)) == tiny
        checks += 2
        for invalid in (math.nan, math.inf, -math.inf):
            try:
                quantize_groups([invalid], 128, mode)
            except ValueError:
                checks += 1
            else:
                raise AssertionError("non-finite input was accepted")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tensor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = self_checks()
    weights, tensor_info = read_weight_rows(args.model, args.tensor)
    width = len(weights[0])
    rng = random.Random(143)
    activations = [[f32(rng.gauss(0, 1) * 2 ** ((k // 128 % 3 - 1) * 4))
                    for k in range(width)] for _ in range(4)]
    activations += [[0.0] * width, [10000.0 if k % 128 == 0 else 0.01 for k in range(width)]]
    references = [[math.fsum(f16(a) * f16(b) for a, b in zip(row, column))
                   for column in activations] for row in weights]
    reference_norm = math.sqrt(math.fsum(x * x for row in references for x in row))
    experiments = []
    for mode in ("storage240", "ocp448"):
        for group_size in (64, 128, 256):
            qa = [quantize_groups(row, group_size, mode) for row in weights]
            qb = [quantize_groups(column, group_size, mode) for column in activations]
            errors, normal_errors, normal_references, algebra_errors = [], [], [], []
            for i, row in enumerate(qa):
                for j, column in enumerate(qb):
                    computed = scaled_dot(row, column)
                    reconstructed, l1 = reconstructed_dot(row, column)
                    algebra_errors.append(abs(computed - reconstructed) / max(l1, 1e-30))
                    errors.append(computed - references[i][j])
                    if j < 4:
                        normal_errors.append(computed - references[i][j])
                        normal_references.append(references[i][j])
            largest_algebra_error = max(algebra_errors)
            if largest_algebra_error > 2e-6:
                raise AssertionError("scaled accumulation disagrees with reconstructed operands")
            experiments.append({"format": mode, "group_size": group_size,
                                "output_count": len(errors), "max_abs_error": max(map(abs, errors)),
                                "rms_error": math.sqrt(math.fsum(e * e for e in errors) / len(errors)),
                                "normalized_rms_error": math.sqrt(math.fsum(e * e for e in errors)) / reference_norm,
                                "normal_columns_nrmse": math.sqrt(math.fsum(e * e for e in normal_errors) /
                                                                 math.fsum(r * r for r in normal_references)),
                                "algebra_relative_max": largest_algebra_error})
    report = {"stage": "G0a CPU-only", "self_checks": checks,
              "model": str(args.model), "model_bytes": args.model.stat().st_size,
              **tensor_info, "synthetic_activation_columns": len(activations),
              "reference": "decoded Q4_K rounded to FP16; synthetic FP16 activations; fsum",
              "candidate": "group-scaled FP8, FP32-style partial accumulation",
              "quality_passed": False, "gpu_executed": False, "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
