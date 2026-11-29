#!/usr/bin/env python3
"""Prepare D143 G0b on CPU; run one arm only after explicit user GPU approval."""

import argparse
import hashlib
import inspect
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench2  # noqa: E402 -- stdlib-only definitions; main is not called here


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)}


def frozen_context(cap):
    names = subprocess.run(
        ["git", "ls-files", "-z", "--", "src", "common", "ggml/src",
         "README.md", "AGENTS.md", "BENCHMARKS.md"],
        cwd=ROOT, capture_output=True, check=True,
    ).stdout.decode("utf-8").split("\0")
    pieces, sources, remaining = [], [], cap
    extensions = {".md", ".py", ".cpp", ".c", ".h", ".hpp", ".txt", ".json", ".cmake"}
    for name in sorted(filter(None, names)):
        path = ROOT / name
        if path.suffix not in extensions or not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        piece = (f"### FILE {name}\n\n" + text + "\n")[:remaining]
        pieces.append(piece)
        sources.append(name)
        remaining -= len(piece)
        if remaining <= 0:
            break
    return "".join(pieces), sources


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=True)
    config_dir = destination / "config"
    config_dir.mkdir(exist_ok=True)
    config_fingerprints = []
    for name in ("levels.json", "sessions.json", "hardware.profiles.json", "server.defaults.json"):
        source = ROOT / "configs" / "bench" / name
        target = config_dir / name
        target.write_bytes(source.read_bytes())
        config_fingerprints.append(fingerprint(target))
    levels = json.loads((config_dir / "levels.json").read_text(encoding="utf-8"))
    level = levels["levels"]["2"]
    if (level["ctx"], level["decode_tokens"]) != (49152, 256):
        raise ValueError("L2 contract changed")
    target_tokens = level["prompt_tokens"]
    body, sources = frozen_context(int(target_tokens * 3.9 * 0.88))
    context_path = destination / "context.txt"
    context_path.write_bytes(body.encode("utf-8"))
    server = ROOT / "build-rocm72" / "bin" / "llama-server.exe"
    model = ROOT / "models" / "Qwen3.8-27B-UD-Q4_K_M.gguf"
    common = ["run", "--backend", "rocm", "--server-bin", str(server),
              "--model", str(model), "--level", "2", "--runs", "1",
              "--context-source", "file", "--context-file", str(context_path),
              "--dev", "ROCm1,ROCm0", "--sm", "layer", "--ts", "1,1",
              "--batch-size", "8192", "--ubatch-size", "1024",
              "--kv-k", "q8_0", "--kv-v", "q8_0", "--spec", "none",
              "--flash-attn", "--parallel", "1", "--gpu-layers", "999",
              "--fit", "off", "--temperature", "0", "--top-p", "1", "--seed", "42",
              "--no-warmup", "--no-warmup-shot", "--fail-fast",
              "--health-timeout", "300", "--results-dir", str(ROOT / "build_logs" / "bench")]
    previous_config_dir = bench2.CONFIG_DIR
    bench2.CONFIG_DIR = config_dir
    try:
        parsed = bench2.build_parser().parse_args(common)
        config = bench2.Config(parsed)
        settings = config.server()
        prompt = bench2.build_prompt_text(config, level, target_tokens)
        assert not settings["warmup_shot"] and settings["no_warmup"]
        assert settings["spec"] == "none" and settings["parallel"] == 1
    finally:
        bench2.CONFIG_DIR = previous_config_dir
    prompt_path = destination / "prompt.txt"
    prompt_path.write_bytes(prompt.encode("utf-8"))
    artifacts = config_fingerprints + [fingerprint(context_path), fingerprint(prompt_path)]
    sources_to_check = [ROOT / "scripts" / "bench2.py", Path(__file__).resolve(),
                        ROOT / "ggml/src/ggml-cuda/runtime/runtime_compute.inc",
                        ROOT / "ggml/src/ggml-cuda/runtime/runtime_graph.inc",
                        ROOT / "ggml/src/ggml-cuda/mmq.cu"]
    manifest = {"stage": "G0b prepared, NOT authorized or executed",
                "config_dir": str(config_dir), "bench2_argv": common,
                "arms": ["control-before", "profile", "control-after"],
                "prompt_target_tokens": target_tokens, "actual_prompt_tokens": None,
                "context_sources": sources, "context_characters": len(body),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "server_settings": settings,
                "files": artifacts + [fingerprint(server), fingerprint(model)] +
                         [fingerprint(path) for path in sources_to_check] +
                         [fingerprint(path) for path in sorted(server.parent.glob("*.dll"))],
                "clear_env": ["GGML_CUDA_FORCE_MMQ_RUNTIME", "GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F",
                              "GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F", "GGML_ROCM_F32_GEMM_F16",
                              "GGML_MMQ_RDNA4_Q4K_MAX_NE11", "LLAMA_OUTPUT_DEVICE",
                              "LLAMA_NO_INPUT_OFFLOAD", "LLAMA_NO_OUTPUT_OFFLOAD",
                              "LLAMA_OUTPUT_HOST_GPU_DEV", "LLAMA_UBATCH_TIMING",
                              "LLAMA_UBATCH_TIMING_SYNC"],
                "profile_env": {"GGML_TRACE_CUBLAS_SPLIT_DETAIL": "1",
                                "GGML_TRACE_CUBLAS_SPLIT_TIMING_PRE_SYNC": "1",
                                "GGML_TRACE_CUBLAS_SPLIT_TIMING_MIN_NCOLS": "257",
                                "GGML_TRACE_CUDA_NODE_TIMING": "1",
                                "GGML_TRACE_CUDA_NODE_TIMING_SYNC": "1",
                                "GGML_TRACE_CUDA_NODE_TIMING_SKIP_GRAPHS": "4",
                                "GGML_TRACE_CUDA_NODE_TIMING_MAX_GRAPHS": "8"}}
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": manifest["stage"], "manifest": str(manifest_path),
                      "context_characters": len(body), "source_files": len(sources),
                      "prompt_target_tokens": target_tokens, "prompt_sha256": manifest["prompt_sha256"],
                      "server_sha256": next(item["sha256"] for item in manifest["files"]
                                            if item["path"] == str(server.resolve()))}))


def graceful_stop(proc, timeout=15.0):
    if proc.poll() is not None:
        return
    # Never fall back to TerminateProcess/SIGKILL on a GPU server.
    proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    try:
        proc.wait(timeout=max(timeout, 120.0))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("server did not exit gracefully; left alive, stop the series") from error


def execute(manifest_path, arm):
    # This function launches GPU work. The coordinating agent must first obtain
    # user approval and check processes/listeners in the native terminal.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = Path(item["path"])
        stat = path.stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise RuntimeError(f"fingerprint changed; prepare/review again: {path.name}")
        if path.suffix != ".gguf" and sha256(path) != item["sha256"]:
            raise RuntimeError(f"content changed: {path.name}")
    for name in list(os.environ):
        if name.startswith("GGML_TRACE_") or name in manifest["clear_env"]:
            del os.environ[name]
    if arm == "profile":
        os.environ.update(manifest["profile_env"])
    os.environ["PATH"] = "C:/Program Files/AMD/ROCm/7.2/bin;" + os.environ.get("PATH", "")
    bench2.CONFIG_DIR = Path(manifest["config_dir"])
    bench2.stop_server = graceful_stop
    original_post = bench2.post_completion
    failed = []
    label = "d143-q4-l2-" + arm

    def post_with_hash(*args, **kwargs):
        bound = inspect.signature(original_post).bind(*args, **kwargs)
        prompt_hash = hashlib.sha256(bound.arguments["prompt"].encode("utf-8")).hexdigest()
        if prompt_hash != manifest["prompt_sha256"]:
            failed.append(True)
            raise RuntimeError("request prompt differs from the frozen G0b input")
        bound.arguments["seed"] = manifest["server_settings"]["seed"]
        bound.arguments["ignore_eos"] = False
        try:
            response = original_post(*bound.args, **bound.kwargs)
        except Exception:
            failed.append(True)
            raise
        message = response.get("choices", [{}])[0].get("message", {})
        digest = hashlib.sha256(json.dumps(message, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        record = {"run_name": label, "sha256": digest, "ignore_eos": False}
        with (manifest_path.parent / "output-hashes.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("D143_OUTPUT_SHA256=" + digest, flush=True)
        return response

    bench2.post_completion = post_with_hash
    return bench2.main(manifest["bench2_argv"] + ["--run-name", label]) or bool(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare", help="CPU/file-only preparation; no server or GPU")
    prepare_cmd.add_argument("--directory", type=Path, default=ROOT / "build_logs/d143-g0b")
    run_cmd = commands.add_parser("run", help="GPU arm: explicit user approval required beforehand")
    run_cmd.add_argument("--manifest", type=Path, default=ROOT / "build_logs/d143-g0b/manifest.json")
    run_cmd.add_argument("--arm", choices=("control-before", "profile", "control-after"), required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory.resolve())
        return 0
    return execute(args.manifest.resolve(), args.arm)


if __name__ == "__main__":
    sys.exit(main())
