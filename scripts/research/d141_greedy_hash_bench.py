#!/usr/bin/env python3
"""D141 bench2 lane: respect EOS and retain per-response hashes in an artifact."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench2  # noqa: E402

_post_completion = bench2.post_completion
_repo = Path(__file__).resolve().parents[2]
_failed_requests = 0


def post_completion_with_hash(*args, **kwargs):
    global _failed_requests
    arguments = list(args)
    if len(arguments) > 8:
        arguments[8] = False
    else:
        kwargs["ignore_eos"] = False
    try:
        response = _post_completion(*arguments, **kwargs)
    except Exception:
        _failed_requests += 1
        raise
    message = response.get("choices", [{}])[0].get("message", {})
    payload = json.dumps(message, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    label = sys.argv[sys.argv.index("--run-name") + 1] if "--run-name" in sys.argv else "d141"
    record = {"run_name": label, "sha256": digest, "bytes": len(payload), "ignore_eos": False}
    artifact = _repo / "build_logs" / "d141-output-hashes.jsonl"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with artifact.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"D141_OUTPUT_SHA256={digest} bytes={len(payload)}", flush=True)
    return response


bench2.post_completion = post_completion_with_hash

if __name__ == "__main__":
    result = bench2.main(sys.argv[1:])
    sys.exit(result or (1 if _failed_requests else 0))