"""D104 G10: does one card's decode slow down when the OTHER card is busy?

The dual-ROCm 50/50 penalty has been reproduced on a single card with short
graphs, so it is not the handoff. It is also monotonic in how balanced the split
is (1/99 = solo speed, 50/50 = worst), which looks like a per-device tax that
only appears while both cards work at once. This script tests the physical part
of that: two independent llama-servers, one per card, no tensor split and no
cross-device tensor at all.

Sequence: warm both, measure A alone, measure B alone, then measure A and B
simultaneously with the same prompt length and token count.

  python scripts/research/d104_two_server_contention.py --tokens 48
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def http_json(url: str, payload: dict | None, timeout: float = 600.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server on port {port} exited early with code {proc.returncode}")
        try:
            http_json(f"http://127.0.0.1:{port}/health", None, timeout=2.0)
            return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"server on port {port} did not become ready")


def completion(port: int, prompt: str, tokens: int) -> dict:
    res = http_json(
        f"http://127.0.0.1:{port}/completion",
        {
            "prompt": prompt,
            "n_predict": tokens,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False,
            "stream": False,
        },
    )
    timings = res.get("timings", {})
    return {
        "tps": float(timings.get("predicted_per_second", 0.0)),
        "tokens": int(timings.get("predicted_n", 0)),
        "ms_per_token": 1000.0 / float(timings["predicted_per_second"])
        if timings.get("predicted_per_second")
        else 0.0,
    }


def run_decode(port: int, prompt: str, tokens: int) -> dict:
    return completion(port, prompt, tokens)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-UD-MXFP4-requant.gguf")
    ap.add_argument("--server-bin", default="build-rocm72/bin/llama-server.exe")
    ap.add_argument("--devices", default="ROCm1,ROCm0", help="device for server A and server B")
    ap.add_argument("--ports", default="8131,8132")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--log-dir", default="build_logs/bench/d104-contention")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    model = (REPO / args.model).resolve()
    server_bin = (REPO / args.server_bin).resolve()
    devices = args.devices.split(",")
    ports = [int(p) for p in args.ports.split(",")]
    if len(devices) != 2 or len(ports) != 2:
        print("need exactly two devices and two ports", file=sys.stderr)
        return 2

    log_dir = REPO / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    rocm_bin = Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\7.2")) / "bin"
    extra_path = [str(rocm_bin), r"D:\GitHub\toolchains\winlibs-ucrt\mingw64\bin"]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(extra_path + [p for p in env.get("PATH", "").split(os.pathsep) if p and p not in extra_path])
    env["GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING"] = "1"

    procs: list[subprocess.Popen] = []
    logs: list[object] = []
    results: dict[str, dict] = {}
    try:
        for dev, port in zip(devices, ports):
            log_path = log_dir / f"server-{dev.replace(',', '_')}-{port}.log"
            log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
            logs.append(log_fh)
            cmd = [
                str(server_bin),
                "-m", str(model),
                "--device", dev,
                "-ngl", "99",
                "-c", str(args.ctx),
                "-b", "8192",
                "-ub", "1024",
                "-ctk", "f8_e4m3",
                "-ctv", "f8_e4m3",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--no-warmup",
            ]
            print(f"[contention] starting server on {dev} port {port}")
            procs.append(subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=log_fh, stderr=subprocess.STDOUT))

        for proc, port in zip(procs, ports):
            wait_ready(port, proc, args.timeout)
            completion(port, "warmup.", 4)

        prompt = "abcdefghij " * max(1, args.prompt_tokens // 11)

        # 1) each card alone
        for idx, (dev, port) in enumerate(zip(devices, ports)):
            res = run_decode(port, prompt, args.tokens)
            results[f"alone-{dev}"] = res
            print(f"[contention] alone   {dev}: {res['tps']:.2f} tok/s ({res['ms_per_token']:.3f} ms/token)")

        # 2) both cards at the same time
        both: list[dict | None] = [None, None]
        errors: list[BaseException | None] = [None, None]

        def worker(i: int) -> None:
            try:
                both[i] = run_decode(ports[i], prompt, args.tokens)
            except BaseException as exc:  # noqa: BLE001
                errors[i] = exc

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - start

        for idx, (dev, port) in enumerate(zip(devices, ports)):
            if errors[idx] is not None:
                print(f"[contention] concurrent {dev}: FAILED {errors[idx]}")
                continue
            res = both[idx] or {}
            results[f"concurrent-{dev}"] = res
            print(f"[contention] both    {dev}: {res['tps']:.2f} tok/s ({res['ms_per_token']:.3f} ms/token)")

        print(f"[contention] wall={wall:.2f}s")
        summary = {"devices": devices, "results": results}
        (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # verdict
        for dev in devices:
            alone = results.get(f"alone-{dev}")
            conc = results.get(f"concurrent-{dev}")
            if alone and conc and alone["ms_per_token"] > 0:
                ratio = conc["ms_per_token"] / alone["ms_per_token"]
                verdict = "degraded" if ratio > 1.02 else ("improved" if ratio < 0.98 else "unchanged")
                print(f"[contention] {dev}: concurrent/alone = {ratio:.3f} ({verdict})")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log_fh in logs:
            log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
