#!/usr/bin/env python3
"""Lab toolkit CLI (stdlib only). Run with python -I; paths are added explicitly.

Subcommands: env <binary>, preflight [--port N] [--min-free-ram-mib N],
compare <a.json> <b.json>, plus every labkit/cli_*.py module that defines
register(subparsers) (lane, kld, matrix, ...).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for _entry in (HERE, HERE.parent):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from labkit import compare, jsonio, paths, procs, runenv  # noqa: E402


def _resolve_binary(value: str) -> Path:
    binary = Path(value)
    if not binary.exists() and not binary.is_absolute():
        candidate = paths.ROOT / binary
        if candidate.exists():
            return candidate
    return binary


def _cmd_env(args: argparse.Namespace) -> int:
    binary = _resolve_binary(args.binary)
    env, warnings = runenv.runtime_env_checked(binary)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    diff = runenv.env_diff(os.environ, env)
    print(json.dumps(diff, ensure_ascii=False, indent=2))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    problems = procs.preflight(
        port=args.port, host=args.host, min_free_ram_mib=args.min_free_ram_mib
    )
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print("preflight: ok")
    return 0


def _as_response(obj: Any) -> dict[str, Any]:
    """Accept a raw API response, or a saved record with top-level message/logprobs."""
    if isinstance(obj, dict) and isinstance(obj.get("choices"), list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("message"), dict):
        choice: dict[str, Any] = {"message": obj["message"]}
        if "logprobs" in obj:
            choice["logprobs"] = obj["logprobs"]
        return {"choices": [choice]}
    raise ValueError("expected a chat-completions response or a saved record with 'message'")


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        left = _as_response(jsonio.read_json(args.a))
        right = _as_response(jsonio.read_json(args.b))
    except (OSError, ValueError) as exc:
        print(f"lab compare: {exc}", file=sys.stderr)
        return 2
    result = compare.compare_responses(left, right)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab.py", description="Lab toolkit CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    env_parser = sub.add_parser("env", help="Print the runtime env diff for a server binary.")
    env_parser.add_argument("binary")
    env_parser.set_defaults(func=_cmd_env)

    preflight_parser = sub.add_parser("preflight", help="Check for GPU programs, busy port, free RAM.")
    preflight_parser.add_argument("--port", type=int, default=None)
    preflight_parser.add_argument("--host", default="127.0.0.1")
    preflight_parser.add_argument("--min-free-ram-mib", type=int, default=None)
    preflight_parser.set_defaults(func=_cmd_preflight)

    compare_parser = sub.add_parser("compare", help="Compare two saved chat response files.")
    compare_parser.add_argument("a")
    compare_parser.add_argument("b")
    compare_parser.set_defaults(func=_cmd_compare)

    # each cli_*.py adds its own subcommands, so the modules can grow without touching this file
    for module_path in sorted((HERE / "labkit").glob("cli_*.py")):
        module = importlib.import_module(f"labkit.{module_path.stem}")
        module.register(sub)
    return parser


def _utf8_console() -> None:
    """Print UTF-8 even into a pipe: Windows gives a piped Python stdout the ANSI code page,
    and the KLD statistics contain 'Δ' (2026-12-21: that UnicodeEncodeError stopped a matrix)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
