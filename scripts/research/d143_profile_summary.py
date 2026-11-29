#!/usr/bin/env python3
"""CPU-only summary of approved D143 G0b artifacts; never launches a backend.

Node total_ms includes nested synchronized GEMM work in enqueue_ms. Neither
sync_ms alone nor serialized trace shares are uninstrumented wall shares.
"""

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIELDS = re.compile(r"(\w+)=([^\s]+)")
STAGES = ("src0_alloc_ms", "src0_convert_ms", "src1_alloc_ms",
          "src1_convert_ms", "gemm_ms", "sum_ms")
ARMS = ("control-before", "profile", "control-after")


def parse_trace(path):
    gemm, nodes, graphs = [], [], []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            if "GGML_TRACE_CUBLAS_SPLIT_TIMING:" in line:
                kind, target = "gemm", gemm
            elif "GGML_TRACE_CUDA_NODE_TIMING:" in line:
                kind, target = "node", nodes
            elif "GGML_TRACE_CUDA_NODE_TIMING_GRAPH:" in line:
                graphs.append(dict(FIELDS.findall(line)))
                continue
            else:
                continue
            row = dict(FIELDS.findall(line))
            keys = STAGES if kind == "gemm" else ("total_ms", "enqueue_ms", "sync_ms")
            for key in keys:
                if key not in row or not math.isfinite(float(row[key])) or float(row[key]) < 0:
                    raise ValueError(f"invalid {kind} {key} at line {line_number}")
            if row.get("capture") not in ("0", "1"):
                raise ValueError(f"missing capture flag at line {line_number}")
            target.append(row)
    if not gemm or not nodes or not graphs:
        raise ValueError("required G0b trace coverage is missing")
    return gemm, nodes, graphs


def stage_summary(rows):
    return {"calls": len(rows), **{
        key: round(math.fsum(float(row[key]) for row in rows), 6)
        for key in STAGES
    }}


def shape_key(row):
    return (row["src0_type"], int(row["row_diff"]), int(row["ncols"]),
            int(row["ne00"]), int(row["dev"]), row["path"], row["compute"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "build_logs/d143-g0b/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "build_logs/d143-g0b/profile-summary.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    approval = json.loads(args.manifest.with_name("load-approval.json").read_text(encoding="utf-8"))
    hashes = [json.loads(line) for line in
              args.manifest.with_name("output-hashes.jsonl").read_text(encoding="utf-8").splitlines()]
    runs, folders = [], {}
    for arm in ARMS:
        label = "d143-q4-l2-" + arm
        candidates = list((ROOT / "build_logs/bench").glob(label + "--*"))
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one approved run for {arm}, got {len(candidates)}")
        folder = candidates[0]
        with (folder / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            metrics = list(csv.DictReader(handle))
        if len(metrics) != 1 or metrics[0]["status"] != "ok":
            raise ValueError(f"{arm} does not have one successful metric row")
        row = metrics[0]
        output_hashes = [item["sha256"] for item in hashes if item["run_name"] == label]
        if len(output_hashes) != 1:
            raise ValueError(f"expected one output hash for {arm}")
        runs.append({"arm": arm, "path": str(folder.relative_to(ROOT)),
                     "prompt_tokens": int(row["prompt_tokens"]),
                     "output_tokens": int(row["decoded_tokens"]),
                     "prefill_tps": float(row["prefill_tps"]),
                     "decode_tps": float(row["decode_tps"]),
                     "prompt_ms": float(row["ttft_ms"]),
                     "total_ms": float(row["total_ms"]),
                     "output_sha256": output_hashes[0]})
        folders[arm] = folder
    if len({(r["prompt_tokens"], r["output_tokens"]) for r in runs}) != 1:
        raise ValueError("lane token counts differ")
    gemm, nodes, graphs = parse_trace(folders["profile"] / "server.log")
    usable_gemm = [r for r in gemm if r["capture"] == "0"]
    usable_nodes = [r for r in nodes if r["capture"] == "0"]
    by_type = defaultdict(list)
    by_shape = defaultdict(list)
    node_groups = defaultdict(list)
    for row in usable_gemm:
        by_type[row["src0_type"]].append(row)
        by_shape[shape_key(row)].append(row)
    for row in usable_nodes:
        node_groups[(row["op"], row["src0_type"])].append(row)
    node_total = math.fsum(float(r["total_ms"]) for r in usable_nodes)
    node_ops = [{"op": key[0], "src0_type": key[1], "calls": len(rows),
                 "total_ms": round(math.fsum(float(r["total_ms"]) for r in rows), 6),
                 "serialized_share_percent": round(100 * math.fsum(float(r["total_ms"]) for r in rows) / node_total, 6)}
                for key, rows in node_groups.items()]
    node_ops.sort(key=lambda row: -row["total_ms"])
    selected_nodes = [row for row in usable_nodes
                      if row["op"] == "MUL_MAT" and row["src0_type"] == "q4_K"
                      and tuple(map(int, row["ne"].strip("()").split(",")))[:2] == (17408, 1024)]
    selected_ms = math.fsum(float(row["total_ms"]) for row in selected_nodes)
    selected_fraction = selected_ms / node_total
    selected_proxy = {"M": 17408, "N": 1024, "K": 5120,
                      "node_calls": len(selected_nodes), "serialized_node_ms": round(selected_ms, 6),
                      "serialized_share_percent": round(100 * selected_fraction, 6),
                      "hypothetical_end_to_end_2x_gain_percent": round(
                          100 * (1 / (1 - selected_fraction + selected_fraction / 2) - 1), 6),
                      "limit": "Amdahl proxy uses serialized sample shares, not untraced wall shares."}
    shapes = []
    for key, rows in by_shape.items():
        # First call exclusion is a shape-local diagnostic, not a warm wall benchmark.
        steady = rows[1:] if len(rows) > 1 else []
        shapes.append({"src0_type": key[0], "M": key[1], "N": key[2], "K": key[3],
                       "device": key[4], "path": key[5], "compute": key[6],
                       "raw": stage_summary(rows), "steady_calls": len(steady),
                       "steady_median_ms": {k: round(statistics.median(float(r[k]) for r in steady), 6)
                                            for k in STAGES} if steady else None})
    shapes.sort(key=lambda shape: -shape["raw"]["sum_ms"])
    report = {"stage": "G0b complete; baseline/profile only, no FP8 speed gain",
              "load": approval, "runs": runs,
              "controls_prefill_drift_percent": round(100 * (runs[2]["prefill_tps"] / runs[0]["prefill_tps"] - 1), 6),
              "controls_centered_prompt_ms": (runs[0]["prompt_ms"] + runs[2]["prompt_ms"]) / 2,
              "all_output_hashes_equal": len({r["output_sha256"] for r in runs}) == 1,
              "prompt_sha256": manifest["prompt_sha256"],
              "trace_counts": {"gemm": len(gemm), "nodes": len(nodes),
                               "excluded_gemm_capture": len(gemm) - len(usable_gemm),
                               "excluded_node_capture": len(nodes) - len(usable_nodes)},
              "node_graphs": graphs,
              "node_buffers": dict(Counter(r["buf"] for r in usable_nodes)),
              "node_mul_mat_ncols": dict(Counter(r["ne"].split(",")[1] for r in usable_nodes if r["op"] == "MUL_MAT")),
              "node_total_ms": round(node_total, 6), "node_ops": node_ops,
              "selected_q4_shape_proxy": selected_proxy,
              "gemm_raw": stage_summary(usable_gemm),
              "gemm_by_type": {typ: stage_summary(rows) for typ, rows in sorted(by_type.items())},
              "shapes": shapes,
              "limits": ["Serialized timings include diagnostic overhead, not control wall shares.",
                         "Node trace covers graph indices 5..12, not the complete prompt.",
                         "Raw GEMM totals retain cold startup; shape medians exclude the first call.",
                         "No GPU FP8 kernel, activation quality or point A/B has been tested."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    compact = {k: report[k] for k in ("stage", "controls_prefill_drift_percent", "all_output_hashes_equal",
                                      "trace_counts", "node_buffers", "node_mul_mat_ncols", "node_total_ms", "gemm_raw",
                                      "selected_q4_shape_proxy")}
    compact["node_ops_top6"] = node_ops[:6]
    compact["q4_hot_shapes"] = [shape for shape in shapes if shape["src0_type"] == "q4_K"][:2]
    print(json.dumps(compact))


if __name__ == "__main__":
    main()
