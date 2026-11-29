#!/usr/bin/env python3
"""Run bench2 while printing hashes of each chat response for MTP A/B checks."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench2  # noqa: E402


_post_completion = bench2.post_completion


def post_completion_with_hash(*args, **kwargs):
    response = _post_completion(*args, **kwargs)
    choice = response.get("choices", [{}])[0]
    message = choice.get("message", {})
    payload = json.dumps(message, ensure_ascii=False, sort_keys=True).encode("utf-8")
    print(f"D140_OUTPUT_SHA256={hashlib.sha256(payload).hexdigest()} bytes={len(payload)}", flush=True)
    return response


bench2.post_completion = post_completion_with_hash

if __name__ == "__main__":
    sys.exit(bench2.main(sys.argv[1:]))