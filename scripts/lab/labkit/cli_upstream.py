"""Lab CLI subcommand: upstream (TOOLING_PLAN 4.2). Also run as scripts/lab/upstream_watch.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import upstream


def _add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-fetch", action="store_true", help="use the local upstream ref as it is")
    p.add_argument("--offline", action="store_true", help="no GitHub API calls (upstream from git only)")
    p.add_argument("--upstream-only", action="store_true", help="skip the outside checks")
    p.add_argument("--outside-only", action="store_true", help="skip the upstream commits")
    p.add_argument("--base", default=None, help="list upstream commits after this SHA instead of the reviewed one")
    p.add_argument("--areas", default=None, help="comma-separated areas to list (default: all of the config)")
    p.add_argument("--since", default=None, help="outside checks since YYYY-MM-DD instead of the last check")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--mark-reviewed", action="store_true",
                   help="after printing, record the listed upstream head as reviewed and today as the outside check")
    p.add_argument("--config", default=str(upstream.CONFIG))
    p.add_argument("--state", default=str(upstream.STATE))
    p.set_defaults(func=run)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("upstream", help="Upstream commits since the last review and outside forks/PRs/issues "
                                        "(read-only; see docs/local/UPSTREAM_WATCH.md).")
    _add_args(p)


def run(args: argparse.Namespace) -> int:
    cfg = upstream.load_config(Path(args.config))
    state_path = Path(args.state)
    text = state_path.read_text(encoding="utf-8")
    state = upstream.read_state(text)

    up = None
    if not args.outside_only:
        try:
            up = upstream.collect_upstream(cfg, args.base or state.reviewed_sha, fetch=not args.no_fetch)
        except RuntimeError as exc:
            print(f"lab upstream: {exc}", file=sys.stderr)
            return 2
        if args.areas:
            wanted = [a.strip() for a in args.areas.split(",") if a.strip()]
            unknown = [a for a in wanted if a not in cfg["areas"]]
            if unknown:
                print(f"lab upstream: unknown area(s) {unknown}; known: {list(cfg['areas'])}", file=sys.stderr)
                return 2
            up["commits"] = [c for c in up["commits"] if set(c["areas"]) & set(wanted)]
    outside = None
    if not args.upstream_only and not args.offline:
        outside = upstream.collect_outside(cfg, args.since or state.outside_date)

    if args.json:
        print(json.dumps({"upstream": up, "outside": outside}, ensure_ascii=False, indent=1))
    else:
        print(upstream.render(up, outside, cfg), end="")

    if args.mark_reviewed:
        new = upstream.write_state(
            text,
            sha=up["head"] if up is not None else None,
            sha_date=up["head_date"] if up is not None else None,
            outside_date=upstream.today() if outside is not None and not outside["errors"] else None)
        state_path.write_text(new, encoding="utf-8")
        print(f"lab upstream: state updated in {state_path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="upstream_watch.py", description=__doc__)
    _add_args(parser)
    return int(run(parser.parse_args(argv)) or 0)
