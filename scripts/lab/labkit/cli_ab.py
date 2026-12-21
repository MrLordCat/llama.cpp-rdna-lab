"""Lab CLI subcommand: `ab` (two arms of one lane, order A B or A B B A)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import ab

def _cmd_ab(args: argparse.Namespace) -> int:
    try:
        arms = ab.parse_arms(args.arms)
    except ab.AbError as exc:
        print(f"lab ab: {exc}", file=sys.stderr)
        return 2
    try:
        result = ab.run_ab(
            args.lane,
            arms,
            levels=args.levels,
            answers=args.answers,
            devices=args.devices,
            plan_file=args.plan_file,
            r2=args.r2,
            ignore_events=args.ignore_events,
            dry_run=args.dry_run,
        )
    except ab.AbError as exc:
        print(f"lab ab: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        if result.get("status") != "dry-run":
            for problem in result.get("problems") or []:
                print(f"lab ab: {problem}", file=sys.stderr)
            return int(result.get("exit_code") or 2)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    for problem in result.get("problems") or []:
        print(f"lab ab: {problem}", file=sys.stderr)
    markdown = result.get("markdown")
    if markdown:
        print(markdown, end="" if markdown.endswith("\n") else "\n")
    return int(result.get("exit_code") or 0)

def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "ab", help="Run an A/B experiment: two arms of one lane (A B, or A B B A with --r2)."
    )
    parser.add_argument("lane", help="lane id (file name without .json)")
    parser.add_argument(
        "--arm", dest="arms", action="append", default=[], metavar="NAME:KEY=VALUE[,...]",
        help="arm spec, repeat exactly twice: bin=<path>, set=<flag>=<value>, env=<K>=<V>",
    )
    parser.add_argument(
        "--r2", action="store_true", help="run A B B A instead of A B (two runs per arm)"
    )
    parser.add_argument("--levels", default=None, help="override bench levels, e.g. 1,3")
    parser.add_argument(
        "--answers", dest="answers", action=argparse.BooleanOptionalAction, default=None,
        help="run or skip the record answer checks",
    )
    parser.add_argument("--devices", default=None, help="override -dev (serve plan -Devices)")
    parser.add_argument("--plan-file", default=None, help="saved serve plan JSON; skips serve.ps1")
    parser.add_argument(
        "--ignore-events", action="store_true",
        help="do not stop on new WHEA/Kernel-Power/BugCheck/Display/amdkmdag events",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the planned runs with each arm's argv and env diff; start nothing",
    )
    parser.set_defaults(func=_cmd_ab)
