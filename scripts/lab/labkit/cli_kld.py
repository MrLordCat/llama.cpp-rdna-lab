"""Lab CLI subcommands: `kld` (one perplexity/KLD run) and `matrix` (quality matrix)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import kld


def _parse_env(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in (text or "").split(";"):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        key = key.strip()
        if key:
            env[key] = value
    return env


def _select_cells(runs: list[kld.PerplexityRun], cells: str | None) -> list[kld.PerplexityRun]:
    if not cells:
        return runs
    names = [part.strip() for part in cells.split(",") if part.strip()]
    known = {run.name for run in runs}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"unknown cell(s): {', '.join(unknown)}")
    wanted = set(names)
    return [run for run in runs if run.name in wanted]


def _cmd_kld(args: argparse.Namespace) -> int:
    try:
        run = kld.PerplexityRun(
            name=args.name,
            impl=args.impl,
            model=args.model,
            mode=args.mode,
            base=args.base or "",
            ctx=args.ctx,
            chunks=args.chunks,
            dev=args.dev,
            ts=args.ts,
            kv=args.kv,
            b=args.b,
            ub=args.ub,
            threads=args.threads,
            env=_parse_env(args.env),
            extra=kld._parse_extra(args.extra or ""),
            bin=args.bin or "",
            base_dir=args.base_dir,
        )
        result = kld.run_one(
            run, args.out_dir, dry_run=args.dry_run, ignore_events=args.ignore_events
        )
    except (OSError, ValueError) as exc:
        print(f"lab kld: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        payload = {
            key: result[key]
            for key in ("name", "status", "binary", "argv", "env_diff")
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(
        f"[{run.name}] status={result['status']} exit={result['exit_code']} "
        f"wall={result['wall_s']}s"
    )
    if result.get("record_uid"):
        print(f"[{run.name}] record {result['record_uid']}")
    for problem in result.get("problems") or []:
        print(f"[{run.name}] {problem}", file=sys.stderr)
    status = str(result["status"])
    if status == "ok":
        return 0
    if status == "failed":
        return 1
    return 2


def _cmd_matrix(args: argparse.Namespace) -> int:
    try:
        cfg = kld.load_matrix(args.id)
        if args.list:
            runs = _select_cells(kld.expand_matrix(cfg, args.only), args.cells)
            matrix_name = str(cfg.get("matrix", "matrix"))
            out_dir = kld.resolve_path(
                cfg.get("out_dir") or f"{kld.DEFAULT_MATRIX_OUT}/{matrix_name}"
            )
            for run in runs:
                record = kld.read_record(out_dir, run.name) or {}
                raw = record.get("status")
                if raw == "ok":
                    state = "done"
                elif raw is None:
                    state = "pending"
                else:
                    state = str(raw)
                print(f"{run.name:30} {run.impl:8} {run.mode:4} {state:12} {run.model}")
            return 0
        result: dict[str, Any] = kld.run_matrix(
            cfg,
            only=args.only,
            cells=args.cells,
            dry_run=args.dry_run,
            force=args.force,
            keep_base=True if args.keep_base else None,
            echo=print,
            ignore_events=args.ignore_events,
        )
    except (OSError, ValueError) as exc:
        print(f"lab matrix: {exc}", file=sys.stderr)
        return 2
    for problem in result.get("problems") or []:
        print(f"matrix: {problem}", file=sys.stderr)
    if args.dry_run:
        return 0
    status = str(result["status"])
    print(f"matrix: {status} ({len(result['cells'])} cells) -> {result['out_dir']}")
    if status in ("refused", "interrupted"):
        return 2
    if status == "failed":
        return 1
    return 0


def register(subparsers: Any) -> None:
    kld_parser = subparsers.add_parser(
        "kld", help="Run one wikitext-2 perplexity/KLD run (ppl.ps1 equivalent)."
    )
    kld_parser.add_argument("--name", required=True)
    kld_parser.add_argument("--impl", choices=["fork", "upstream", "rocm"], default="fork")
    kld_parser.add_argument("--model", required=True)
    kld_parser.add_argument("--mode", choices=["base", "kld", "ppl"], default="kld")
    kld_parser.add_argument("--base", default="")
    kld_parser.add_argument("--ctx", type=int, default=16384)
    kld_parser.add_argument("--chunks", type=int, default=3)
    kld_parser.add_argument("--dev", default="Vulkan1,Vulkan0")
    kld_parser.add_argument("--ts", default="1,1")
    kld_parser.add_argument("--kv", default="f16")
    kld_parser.add_argument("--b", type=int, default=2048)
    kld_parser.add_argument("--ub", type=int, default=1024)
    kld_parser.add_argument("--threads", type=int, default=8)
    kld_parser.add_argument("--env", default="", help="K=V;K=V")
    kld_parser.add_argument("--extra", default="", help="extra perplexity flags")
    kld_parser.add_argument("--bin", default="")
    kld_parser.add_argument("--out-dir", default=kld.DEFAULT_OUT_DIR)
    kld_parser.add_argument("--base-dir", default=kld.DEFAULT_BASE_DIR)
    kld_parser.add_argument(
        "--ignore-events", action="store_true",
        help="do not mark the run interrupted on new system events",
    )
    kld_parser.add_argument("--dry-run", action="store_true")
    kld_parser.set_defaults(func=_cmd_kld)

    matrix_parser = subparsers.add_parser(
        "matrix", help="Run a quality matrix from configs/lab/matrices/<id>.json."
    )
    matrix_parser.add_argument("id")
    matrix_parser.add_argument("--only", default=None, help="comma separated model keys")
    matrix_parser.add_argument("--cells", default=None, help="comma separated cell names")
    matrix_parser.add_argument("--list", action="store_true", help="list cells and their state")
    matrix_parser.add_argument("--dry-run", action="store_true")
    matrix_parser.add_argument("--force", action="store_true")
    matrix_parser.add_argument("--keep-base", action="store_true")
    matrix_parser.add_argument(
        "--ignore-events", action="store_true",
        help="do not stop the matrix on new system events",
    )
    matrix_parser.set_defaults(func=_cmd_matrix)
