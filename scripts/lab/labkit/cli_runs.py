"""Lab CLI subcommands: runs, run-show, report, tuning, events."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from . import paths, record, sysinfo

def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [str(cell).replace("|", "\\|") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

def _fmt(value: Any, spec: str) -> str:
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return ""

def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _event_count(events: Any) -> int:
    if not isinstance(events, list):
        return 0
    return sum(
        1 for event in events
        if isinstance(event, dict) and "error" not in event
    )

def _levels(row: dict[str, Any]) -> list[dict[str, Any]]:
    result = row.get("result")
    if isinstance(result, dict) and isinstance(result.get("levels"), list):
        return [item for item in result["levels"] if isinstance(item, dict)]
    return []

def _is_kld(row: dict[str, Any]) -> bool:
    if row.get("kind") == "kld":
        return True
    result = row.get("result")
    return (
        not _levels(row)
        and isinstance(result, dict)
        and isinstance(result.get("metrics"), dict)
        and bool(result["metrics"])
    )

def _result_summary(row: dict[str, Any]) -> str:
    result = row.get("result")
    if not isinstance(result, dict):
        return ""
    parts: list[str] = []
    levels = _levels(row)
    if levels:
        first = levels[0]
        bits: list[str] = []
        if first.get("level") is not None:
            bits.append(f"L{first.get('level')}")
        if isinstance(first.get("prefill_tps"), (int, float)):
            bits.append(f"pp={float(first['prefill_tps']):.0f}")
        if isinstance(first.get("decode_tps"), (int, float)):
            bits.append(f"tg={float(first['decode_tps']):.2f}")
        if bits:
            parts.append(" ".join(bits))
        if len(levels) > 1:
            parts.append(f"({len(levels)} levels)")
    answers = result.get("answers")
    if isinstance(answers, list) and answers:
        correct = sum(
            1 for item in answers
            if isinstance(item, dict) and item.get("correct") is True
        )
        parts.append(f"answers {correct}/{len(answers)}")
    metrics = result.get("metrics")
    if isinstance(metrics, dict) and metrics:
        if "mean_kld" in metrics:
            parts.append(f"KLD={_fmt(metrics['mean_kld'], '.4f')}")
        elif "ppl" in metrics:
            parts.append(f"PPL={_fmt(metrics['ppl'], '.4f')}")
    if not parts and result.get("error"):
        parts.append(str(result["error"])[:60])
    return " ".join(parts)

# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _level_id(value: Any) -> int | None:
    number = _as_int(value)
    return number

def _lane_level_cells(levels: list[dict[str, Any]], level_id: int) -> list[str]:
    entries = [item for item in levels if _level_id(item.get("level")) == level_id]
    prompts = [
        int(item["prompt_n"]) for item in entries
        if isinstance(item.get("prompt_n"), (int, float))
    ]
    pps = [
        float(item["prefill_tps"]) for item in entries
        if isinstance(item.get("prefill_tps"), (int, float))
    ]
    tgs = [
        float(item["decode_tps"]) for item in entries
        if isinstance(item.get("decode_tps"), (int, float))
    ]
    draft_total = 0
    accepted_total = 0
    for item in entries:
        draft = _as_int(item.get("draft_n"))
        accepted = _as_int(item.get("draft_n_accepted"))
        if draft and draft > 0:
            draft_total += draft
            accepted_total += accepted or 0
    prompt_text = str(max(prompts)) if prompts else ""
    pp_text = f"{sum(pps) / len(pps):.1f}" if pps else ""
    tg_text = f"{sum(tgs) / len(tgs):.2f}" if tgs else ""
    acc_text = ""
    if draft_total > 0:
        acc_text = f"{accepted_total}/{draft_total} ({100.0 * accepted_total / draft_total:.0f}%)"
    return [prompt_text, pp_text, tg_text, acc_text]

def _answers_text(row: dict[str, Any]) -> str:
    result = row.get("result")
    if not isinstance(result, dict):
        return ""
    answers = result.get("answers")
    if not isinstance(answers, list) or not answers:
        return ""
    entries = [item for item in answers if isinstance(item, dict)]
    correct = sum(1 for item in entries if item.get("correct") is True)
    return f"{correct}/{len(entries)}"

def _pair(metrics: dict[str, Any], key: str, err_key: str, spec: str) -> str:
    if key not in metrics:
        return ""
    text = _fmt(metrics.get(key), spec)
    if err_key in metrics:
        text += " ± " + _fmt(metrics.get(err_key), spec)
    return text

def _commit_text(row: dict[str, Any]) -> str:
    commit = str(row.get("commit_sha") or "")[:8]
    if row.get("dirty"):
        commit += "*"
    return commit

def build_report(rows: list[dict[str, Any]]) -> str:
    """Markdown tables generated from recorded rows (lane/bench2 levels and KLD metrics)."""
    ordered = sorted(
        rows,
        key=lambda row: (str(row.get("started") or ""), _as_int(row.get("id")) or 0),
    )
    lane_rows = [row for row in ordered if not _is_kld(row)]
    kld_rows = [row for row in ordered if _is_kld(row)]
    sections: list[str] = []
    if lane_rows:
        level_ids = sorted({
            level for row in lane_rows for item in _levels(row)
            if (level := _level_id(item.get("level"))) is not None
        })
        headers = ["Date", "Run", "UID", "Commit", "Tuning", "Status"]
        for level in level_ids:
            headers += [
                f"L{level} prompt_n", f"L{level} pp", f"L{level} tg", f"L{level} acc",
            ]
        headers.append("Answers")
        table_rows: list[list[Any]] = []
        for row in lane_rows:
            cells: list[Any] = [
                str(row.get("started") or ""),
                str(row.get("name") or row.get("lane") or ""),
                str(row.get("uid") or "")[:8],
                _commit_text(row),
                str(row.get("tuning") or ""),
                str(row.get("status") or ""),
            ]
            levels = _levels(row)
            for level in level_ids:
                cells.extend(_lane_level_cells(levels, level))
            cells.append(_answers_text(row))
            table_rows.append(cells)
        sections.append("## Lanes\n\n" + _markdown_table(headers, table_rows))
    if kld_rows:
        headers = [
            "Date", "Model", "Cell", "UID", "Commit", "Tuning", "Status",
            "Mean KLD", "99.9% KLD", "Same top p", "PPL",
        ]
        table_rows = []
        for row in kld_rows:
            result = row.get("result")
            metrics = result.get("metrics") if isinstance(result, dict) else {}
            if not isinstance(metrics, dict):
                metrics = {}
            same_top = _pair(metrics, "same_top_p", "same_top_p_err", ".3f")
            if same_top:
                same_top += " %"
            model = str(row.get("model") or "")
            table_rows.append([
                str(row.get("started") or ""),
                Path(model).name if model else "",
                str(row.get("name") or row.get("lane") or ""),
                str(row.get("uid") or "")[:8],
                _commit_text(row),
                str(row.get("tuning") or ""),
                str(row.get("status") or ""),
                _pair(metrics, "mean_kld", "mean_kld_err", ".6f"),
                _fmt(metrics.get("kld_p999"), ".6f"),
                same_top,
                _pair(metrics, "ppl", "ppl_err", ".4f"),
            ])
        sections.append("## KLD\n\n" + _markdown_table(headers, table_rows))
    if not sections:
        return "# Lab report\n\n_No runs recorded._\n"
    return "# Lab report\n\n" + "\n\n".join(sections) + "\n"

# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def _cmd_runs(args: argparse.Namespace) -> int:
    try:
        db = record.open_db()
    except Exception as exc:
        print(f"lab runs: {exc}", file=sys.stderr)
        return 2
    with db:
        try:
            rows = db.runs(kind=args.kind, lane=args.lane, limit=args.last)
        except ValueError as exc:
            print(f"lab runs: {exc}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    headers = [
        "uid8", "started", "kind", "name/lane", "status", "commit",
        "bin", "tuning", "ev", "result",
    ]
    table: list[list[Any]] = []
    for row in rows:
        commit = _commit_text(row)
        events = (
            f"{_event_count(row.get('events_before'))}/"
            f"{_event_count(row.get('events_during'))}"
        )
        table.append([
            str(row.get("uid") or "")[:8],
            str(row.get("started") or ""),
            str(row.get("kind") or ""),
            str(row.get("name") or row.get("lane") or ""),
            str(row.get("status") or ""),
            commit,
            str(row.get("binary_sha") or "")[:8],
            str(row.get("tuning") or ""),
            events,
            _result_summary(row),
        ])
    print(_markdown_table(headers, table))
    return 0

def _cmd_run_show(args: argparse.Namespace) -> int:
    try:
        db = record.open_db()
        with db:
            row = db.get(args.uid)
    except Exception as exc:
        print(f"lab run-show: {exc}", file=sys.stderr)
        return 2
    if row is None:
        print(f"lab run-show: no run matches {args.uid!r}", file=sys.stderr)
        return 2
    print(json.dumps(row, ensure_ascii=False, indent=2))
    return 0

def _cmd_report(args: argparse.Namespace) -> int:
    try:
        db = record.open_db()
        with db:
            rows = db.runs(lane=args.lane, since=args.since, limit=0)
    except Exception as exc:
        print(f"lab report: {exc}", file=sys.stderr)
        return 2
    if args.status:
        rows = [row for row in rows if row.get("status") == args.status]
    text = build_report(rows)
    if args.out:
        out = Path(args.out)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            print(f"lab report: {exc}", file=sys.stderr)
            return 2
    print(text, end="")
    return 0

def _cmd_tuning(args: argparse.Namespace) -> int:
    root = paths.ROOT
    if args.tuning_action == "show":
        print(json.dumps(sysinfo.tuning_state(root), ensure_ascii=False, indent=2))
        return 0
    if args.tuning_action == "set":
        try:
            payload = sysinfo.set_tuning_state(root, args.state, args.note or "")
        except (OSError, ValueError) as exc:
            print(f"lab tuning: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    return 2

def _cmd_events(args: argparse.Namespace) -> int:
    if args.since:
        since = args.since
    else:
        days = args.days if args.days is not None else 7
        if days < 0:
            print("lab events: --days must not be negative", file=sys.stderr)
            return 2
        moment = dt.datetime.now(dt.timezone.utc).astimezone() - dt.timedelta(days=days)
        since = moment.isoformat(timespec="seconds")
    events = sysinfo.system_events(since)
    print(json.dumps(events, ensure_ascii=False, indent=2))
    return 0

def register(subparsers: Any) -> None:
    runs_parser = subparsers.add_parser("runs", help="List recorded lab runs.")
    runs_parser.add_argument("--kind", default=None, help="lane, kld, bench2, ab or other")
    runs_parser.add_argument("--lane", default=None)
    runs_parser.add_argument("--last", type=int, default=20, help="maximum rows (0 = all)")
    runs_parser.add_argument("--json", action="store_true", help="print full JSON rows")
    runs_parser.set_defaults(func=_cmd_runs)

    show_parser = subparsers.add_parser(
        "run-show", help="Print one recorded run (uid or prefix) as JSON."
    )
    show_parser.add_argument("uid")
    show_parser.set_defaults(func=_cmd_run_show)

    report_parser = subparsers.add_parser(
        "report", help="Generate a markdown table from the run records."
    )
    report_parser.add_argument("--lane", default=None)
    report_parser.add_argument("--since", default=None, help="ISO date or datetime")
    report_parser.add_argument("--status", default=None, help="e.g. ok")
    report_parser.add_argument("--out", default=None, help="write the markdown here")
    report_parser.set_defaults(func=_cmd_report)

    tuning_parser = subparsers.add_parser(
        "tuning", help="Show or set the machine tuning state (build_logs/lab/tuning.json)."
    )
    tuning_sub = tuning_parser.add_subparsers(dest="tuning_action", required=True)
    tuning_show = tuning_sub.add_parser("show")
    tuning_show.set_defaults(func=_cmd_tuning)
    tuning_set = tuning_sub.add_parser("set")
    tuning_set.add_argument("state")
    tuning_set.add_argument("--note", default="")
    tuning_set.set_defaults(func=_cmd_tuning)

    events_parser = subparsers.add_parser(
        "events",
        help="Print WHEA/Kernel-Power/BugCheck/Display/amdkmdag events from the System log.",
    )
    events_parser.add_argument("--since", default=None, help="ISO date or datetime")
    events_parser.add_argument("--days", type=int, default=7)
    events_parser.set_defaults(func=_cmd_events)
