#!/usr/bin/env python3
"""TOOLING_PLAN 4.2: upstream commits since the last reviewed SHA and outside forks/PRs/issues that carry our
code. The same as `python -I scripts/lab/lab.py upstream ...`; state in docs/local/UPSTREAM_WATCH.md.

    python -I scripts/lab/upstream_watch.py                 # fetch upstream, list, check outside
    python -I scripts/lab/upstream_watch.py --no-fetch --offline
    python -I scripts/lab/upstream_watch.py --mark-reviewed # after the review: record the listed head
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from labkit import cli_upstream  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cli_upstream.main(sys.argv[1:]))
