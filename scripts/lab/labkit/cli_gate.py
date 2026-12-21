"""Lab CLI subcommands: `gate` (quality gate) and `kld-bases` (cached gate KLD bases)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import gate, kldbase

def _cmd_gate(args: argparse.Namespace) -> int:
    if args.update_golden and not (args.note or "").strip():
        print("lab gate: --update-golden requires --note TEXT", file=sys.stderr)
        return 2
    try:
        result = gate.run_gate(
            args.gate,
            models=args.models,
            only=args.only,
            ops=args.ops,
            update_golden=args.update_golden,
            note=args.note or "",
            force=args.force,
            report_only=args.report_only,
            ignore_events=args.ignore_events,
            dry_run=args.dry_run,
            port=args.port,
        )
    except gate.GateError as exc:
        print(f"lab gate: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        if result.get("status") != "dry-run":
            for problem in result.get("problems") or []:
                print(f"lab gate: {problem}", file=sys.stderr)
            return int(result.get("exit_code") or 2)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    for problem in result.get("problems") or []:
        print(f"lab gate: {problem}", file=sys.stderr)
    markdown = result.get("markdown")
    if markdown:
        print(markdown, end="" if markdown.endswith("\n") else "\n")
    if result.get("out_dir"):
        print(f"gate: {result.get('status')} -> {result.get('out_dir')}")
    if result.get("record_uid"):
        print(f"record: {result['record_uid']}")
    return int(result.get("exit_code") or 0)

def _cmd_kld_bases(args: argparse.Namespace) -> int:
    directory = kldbase.gate_base_dir()
    if args.delete is not None:
        try:
            removed = kldbase.delete_base(args.delete)
        except ValueError as exc:
            print(f"lab kld-bases: {exc}", file=sys.stderr)
            return 2
        if not removed:
            print(
                f"lab kld-bases: no base named {args.delete!r} in {directory}",
                file=sys.stderr,
            )
            return 2
        for path in removed:
            print(f"deleted {path}")
        return 0
    entries = kldbase.list_bases()
    if not entries:
        print(f"no gate KLD bases in {directory}")
        return 0
    print(
        f"{'NAME':32} {'SIZE':>12} {'CTX':>5} {'CHUNKS':>6}  "
        f"{'UPSTREAM':10} {'CREATED':25} MODEL"
    )
    for entry in entries:
        ctx = entry.get("ctx")
        chunks = entry.get("chunks")
        print(
            f"{str(entry.get('name') or ''):32} {str(entry.get('size_text') or ''):>12} "
            f"{str(ctx) if ctx is not None else '':>5} "
            f"{str(chunks) if chunks is not None else '':>6}  "
            f"{str(entry.get('upstream_commit') or '')[:10]:10} "
            f"{str(entry.get('created') or ''):25} {entry.get('model') or ''}"
        )
    return 0

def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "gate", help="Run the quality gate (bitwise arms, golden, no-error, KLD, ops)."
    )
    parser.add_argument("gate", help="gate id (configs/lab/gate/<id>.json) or a config path")
    parser.add_argument("--models", default=None, help="comma separated model keys")
    parser.add_argument("--only", default=None, help="comma separated check names")
    parser.add_argument(
        "--ops", default=None,
        help="comma separated test-backend-ops ops (runs the optional tbo check)",
    )
    parser.add_argument(
        "--update-golden", action="store_true", help="write/overwrite the golden file"
    )
    parser.add_argument(
        "--note", default="", help="why the golden is updated (required with --update-golden)"
    )
    parser.add_argument(
        "--force", action="store_true", help="update the golden even when other checks failed"
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="ignore thresholds and report bitwise mismatches (calibration mode)",
    )
    parser.add_argument(
        "--ignore-events", action="store_true",
        help="do not stop on new WHEA/Kernel-Power/BugCheck/Display/amdkmdag events",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="preflight and print the plan as JSON; start nothing",
    )
    parser.add_argument("--port", type=int, default=0, help="server port (default: free port)")
    parser.set_defaults(func=_cmd_gate)

    bases = subparsers.add_parser(
        "kld-bases", help="List or delete cached gate KLD base files."
    )
    bases.add_argument("--list", action="store_true", help="list the cached bases (default)")
    bases.add_argument(
        "--delete", default=None, metavar="NAME", help="delete one base and its sidecar"
    )
    bases.set_defaults(func=_cmd_kld_bases)
