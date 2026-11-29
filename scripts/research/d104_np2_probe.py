#!/usr/bin/env python3
"""D104 option-1 probe: longer decode graph via concurrent slots (-np N).

Question: when one `llama_decode` call carries N tokens instead of 1, does the
per-token MMVQ cost in a dual-ROCm split fall back toward the solo rate?

Method: start `llama-server` with `-np <slots>`, fire <slots> greedy requests at
the same instant, and read decode rate from each response's `timings`. HIP graph
windows come from `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING` (low perturbation).
Batching evidence: replays per generated token, plus an optional short
`GGML_TRACE_MMVQ_TIMING` run that must show `ncols_dst=2` records.

Usage:
  python scripts/research/d104_np2_probe.py --placement solo --slots 1
  python scripts/research/d104_np2_probe.py --placement split --ts 50/50 --slots 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.bench2 import runtime_path_prepend, start_server, stop_server, wait_health  # noqa: E402

PROMPT_LINE = (
    "The repository context describes a local llama.cpp fork for two AMD Radeon "
    "RX 9070 XT cards. Analyze the decode budget, list the dominant kernel "
    "classes, and state what evidence would separate a short-graph scheduling "
    "effect from a lower sustained memory rate. "
)


def prompt_text(target_tokens: int) -> str:
    # ~3.9 chars per token on this model's tokenizer; only the length matters.
    return (PROMPT_LINE * max(1, int(target_tokens / 30)))[: int(target_tokens * 3.9)]


def post_chat(host: str, port: int, prompt: str, max_tokens: int, seed: int, timeout: float) -> dict:
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "You are a concise coding agent."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "cache_prompt": False,
        "ignore_eos": True,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_graph_windows(text: str) -> dict[tuple[str, str], list[float]]:
    windows: dict[tuple[str, str], list[float]] = {}
    pat = re.compile(r"GRAPH_DEVICE_TIMING: dev=(\d+) .*?nodes=(\d+) .*?device_ms=([0-9.]+)")
    for match in pat.finditer(text):
        windows.setdefault((match.group(1), match.group(2)), []).append(float(match.group(3)))
    return windows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", choices=["solo", "split"], required=True)
    ap.add_argument("--ts", default="50/50", help="tensor split for the split placement")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--model", default="models/Qwen3.8-27B-UD-MXFP4-requant.gguf")
    ap.add_argument("--server-bin", default="build-rocm72/bin/llama-server.exe")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--prompt-tokens", type=int, default=400)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--mmvq-trace", action="store_true", help="also count ncols_dst records (perturbing)")
    ap.add_argument("--sched-trace", action="store_true", help="GGML_SCHED_SPLIT_TIMING=1 per-split accounting")
    args = ap.parse_args()

    exe = (REPO / args.server_bin).resolve()
    model = (REPO / args.model).resolve()
    label = args.label or f"{args.placement}-slots{args.slots}"
    log_path = REPO / "build_logs" / "bench" / f"d104-np2-{label}.server.log"
    out_path = REPO / "build_logs" / "bench" / f"d104-np2-{label}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    port = free_port()

    cmd = [
        str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--flash-attn", "on", "-np", str(args.slots), "-c", str(args.ctx),
        "-b", "8192", "-ub", "1024", "--cache-type-k", "f8_e4m3", "--cache-type-v", "f8_e4m3",
        "-ngl", "999", "--seed", "42", "--spec-type", "none",
    ]
    if args.placement == "solo":
        cmd += ["-dev", os.environ.get("D104_SOLO_DEV", "ROCm0")]
    else:
        # llama-server separates devices with commas (llama-bench uses '/');
        # D104_SM=row keeps both cards busy on every layer instead of alternating.
        cmd += ["-dev", "ROCm0,ROCm1", "-sm", os.environ.get("D104_SM", "layer")]
        if os.environ.get("D104_SM", "layer") != "row":
            cmd += ["-ts", args.ts]

    # start_server() reads os.environ itself, so the gates must be set there.
    extra = runtime_path_prepend(exe)
    if extra:
        parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and p not in extra]
        os.environ["PATH"] = os.pathsep.join(extra + parts)
    os.environ["GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING"] = "1"
    os.environ.pop("GGML_TRACE_MMVQ_TIMING", None)
    if args.mmvq_trace:
        os.environ["GGML_TRACE_MMVQ_TIMING"] = "1"
    if args.sched_trace:
        os.environ["GGML_SCHED_SPLIT_TIMING"] = "1"

    proc = start_server(cmd, log_path, None)
    results: list[dict] = []
    error: str | None = None
    try:
        if not wait_health("127.0.0.1", port, timeout=300, proc=proc):
            raise RuntimeError(f"server not healthy, exit={proc.poll()}")
        prompt = prompt_text(args.prompt_tokens)
        barrier = threading.Barrier(args.slots)

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=120)
                t0 = time.monotonic()
                resp = post_chat("127.0.0.1", port, prompt, args.tokens, 42 + idx, args.timeout)
                wall = time.monotonic() - t0
                tim = resp.get("timings") or {}
                results.append({
                    "slot": idx,
                    "wall_s": wall,
                    "prompt_n": tim.get("prompt_n"),
                    "predicted_n": tim.get("predicted_n"),
                    "predicted_ms": tim.get("predicted_ms"),
                    "predicted_per_second": tim.get("predicted_per_second"),
                    "prompt_ms": tim.get("prompt_ms"),
                    "prompt_per_second": tim.get("prompt_per_second"),
                })
            except Exception as exc:  # noqa: BLE001 - probe must report, not raise
                results.append({"slot": idx, "error": str(exc)})

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.slots)]
        t_start = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=args.timeout + 60)
        elapsed = time.monotonic() - t_start
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        elapsed = float("nan")
    finally:
        stop_server(proc, timeout=30)

    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    windows = parse_graph_windows(text)
    steady = {
        f"dev{dev}/nodes{nodes}": {
            "samples": len(vals),
            "median_ms": round(statistics.median(vals[-24:]), 3) if vals else None,
        }
        for (dev, nodes), vals in sorted(windows.items())
        if len(vals) >= 8
    }
    replays = sum(1 for _ in re.finditer(r"GRAPH_DEVICE_TIMING:", text))
    ncols = {n: len(re.findall(rf"ncols_dst={n}\b", text)) for n in (1, 2, 3, 4)}
    tokens_out = sum(int(r.get("predicted_n") or 0) for r in results if "error" not in r)
    per_req = [float(r["predicted_per_second"]) for r in results if r.get("predicted_per_second")]

    sched: dict[str, dict[str, float]] = {}
    for match in re.finditer(
            r"split timing split=(\d+)/(\d+) backend=(\S+) .*?nodes=(\d+) .*?copy=([0-9.]+) "
            r"compute=([0-9.]+)", text):
        entry = sched.setdefault(match.group(3), {"splits": 0.0, "copy_ms": 0.0, "compute_ms": 0.0,
                                                  "nodes": 0.0})
        entry["splits"] += 1
        entry["copy_ms"] += float(match.group(5))
        entry["compute_ms"] += float(match.group(6))
        entry["nodes"] += float(match.group(4))
    sched_per_token = {
        backend: {
            "splits_per_token": round(vals["splits"] / tokens_out, 3) if tokens_out else None,
            "copy_ms_per_token": round(vals["copy_ms"] / tokens_out, 3) if tokens_out else None,
            "compute_ms_per_token": round(vals["compute_ms"] / tokens_out, 3) if tokens_out else None,
            "visible_splits": int(vals["splits"]),
        }
        for backend, vals in sorted(sched.items())
    }

    summary = {
        "label": label,
        "placement": args.placement,
        "ts": args.ts if args.placement == "split" else None,
        "slots": args.slots,
        "tokens_per_request": args.tokens,
        "prompt_tokens_requested": args.prompt_tokens,
        "error": error,
        "server_exit": proc.returncode,
        "requests": results,
        "wall_s": None if elapsed != elapsed else round(elapsed, 2),
        "tokens_out": tokens_out,
        "replays": replays,
        "replays_per_token": round(replays / tokens_out, 3) if tokens_out else None,
        "decode_tps_per_request": [round(v, 3) for v in per_req],
        "decode_tps_mean": round(statistics.mean(per_req), 3) if per_req else None,
        "decode_tps_sum": round(sum(per_req), 3) if per_req else None,
        "graph_windows": steady,
        "ncols_dst_counts": ncols if args.mmvq_trace else None,
        "sched_per_token": sched_per_token or None,
        "server_log": str(log_path),
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[np2] {label}: exit={proc.returncode} slots={args.slots} tokens={tokens_out} "
          f"wall={summary['wall_s']}s replays={replays} tps/req={summary['decode_tps_per_request']} "
          f"mean={summary['decode_tps_mean']} sum={summary['decode_tps_sum']}", flush=True)
    for key, val in steady.items():
        print(f"[np2]   {key}: n={val['samples']} median={val['median_ms']} ms", flush=True)
    if args.mmvq_trace:
        print(f"[np2]   ncols_dst counts={ncols}", flush=True)
    for backend, vals in sched_per_token.items():
        print(f"[np2]   sched {backend}: splits/token={vals['splits_per_token']} "
              f"copy={vals['copy_ms_per_token']} ms/token compute={vals['compute_ms_per_token']} ms/token "
              f"(visible splits={vals['visible_splits']})", flush=True)
    if error:
        print(f"[np2] ERROR: {error}", flush=True)
        return 2
    if proc.returncode not in (0, None):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
