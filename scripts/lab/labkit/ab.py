"""A/B runner for one lane: two arms, order A B or A B B A, conditions checked.

An arm changes one or more dimensions of the lane config: `bin=<path>` (server
binary), `set=<flag>=<value>` (one server flag) or `env=<K>=<V>` (one server env
variable). The serve plan is resolved once from arm A (unless --plan-file) and
reused for both arms, so split, ctx and KV stay identical. After the runs the
records are compared with record.compare_conditions; a difference outside the
arm dimension refuses the delta (exit 2).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from . import argv as argv_mod
from . import cli_lane, jsonio, lanes, paths, procs, record, runenv, server

AB_DIR = paths.ROOT / "build_logs" / "lab" / "ab"
SETTLE_S = 1.0
MIN_FREE_RAM_MIB = cli_lane.MIN_FREE_RAM_MIB
_ARM_ITEMS_RE = re.compile(r",(?=(?:bin|set|env)=)")

class AbError(ValueError):
    """Invalid arm spec or A/B configuration."""

@dataclass
class Arm:
    name: str
    binary: str | None = None
    sets: dict[str, str | None] = field(default_factory=dict)
    envs: dict[str, str] = field(default_factory=dict)

    def edits(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bin": self.binary,
            "set": dict(self.sets),
            "env": dict(self.envs),
        }

    def has_edits(self) -> bool:
        return self.binary is not None or bool(self.sets) or bool(self.envs)

def _parse_arm_items(body: str, name: str) -> Arm:
    arm = Arm(name=name)
    for item in _ARM_ITEMS_RE.split(body):
        if "=" not in item:
            raise AbError(f"arm {name}: expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if key == "bin":
            if not value:
                raise AbError(f"arm {name}: bin= needs a binary path")
            arm.binary = value
        elif key == "set":
            if "=" in value:
                flag, flag_value = value.split("=", 1)
            else:
                flag, flag_value = value, None
            if not flag.startswith("-"):
                raise AbError(f"arm {name}: set flag must start with '-': {item!r}")
            arm.sets[flag] = flag_value
        elif key == "env":
            if "=" not in value:
                raise AbError(f"arm {name}: env needs K=V, got {item!r}")
            env_key, env_value = value.split("=", 1)
            if not env_key:
                raise AbError(f"arm {name}: env name is empty: {item!r}")
            arm.envs[env_key] = env_value
        else:
            raise AbError(
                f"arm {name}: unknown key {key!r} (use bin=, set= or env=)"
            )
    if not arm.has_edits():
        raise AbError(f"arm {name}: needs at least one bin=, set= or env= edit")
    return arm

def parse_arms(specs: list[str] | tuple[str, ...]) -> list[Arm]:
    """Parse exactly two --arm NAME:KEY=VALUE[,KEY=VALUE] specs with distinct names."""
    arms: list[Arm] = []
    for spec in specs or []:
        text = str(spec).strip()
        if ":" not in text:
            raise AbError(f"--arm expects NAME:KEY=VALUE[,...], got {spec!r}")
        name, body = text.split(":", 1)
        name = name.strip()
        if not name:
            raise AbError(f"--arm has an empty name: {spec!r}")
        if not body.strip():
            raise AbError(f"--arm {name}: no KEY=VALUE edits")
        arms.append(_parse_arm_items(body.strip(), name))
    if len(arms) != 2:
        raise AbError(f"exactly two --arm options are required, got {len(arms)}")
    if arms[0].name == arms[1].name:
        raise AbError(f"arm names must differ: {arms[0].name!r}")
    return arms

def apply_arm(cfg: Mapping[str, Any], arm: Arm) -> dict[str, Any]:
    """A copy of the lane config with the arm's bin/set/env edits applied."""
    out = copy.deepcopy(dict(cfg))
    if arm.binary is not None:
        out["binary"] = arm.binary
    if arm.sets:
        merged = dict(out.get("set") or {})
        merged.update(arm.sets)
        out["set"] = merged
    if arm.envs:
        merged = dict(out.get("env") or {})
        merged.update(arm.envs)
        out["env"] = merged
    return out

def vary_dimensions(arms: list[Arm]) -> list[str]:
    """The record.compare_conditions vary list for the dimension the arms change."""
    vary: list[str] = []
    if any(arm.binary is not None for arm in arms):
        vary.append("binary")
    for arm in arms:
        for flag in arm.sets:
            dimension = f"argv:{argv_mod.canonical(flag)}"
            if dimension not in vary:
                vary.append(dimension)
    for arm in arms:
        for key in arm.envs:
            dimension = f"env:{key}"
            if dimension not in vary:
                vary.append(dimension)
    return vary

def run_order(arms: list[Arm], r2: bool = False) -> list[Arm]:
    """A B, or A B B A with --r2 (interleaved, at most two runs per arm)."""
    first, second = arms[0], arms[1]
    if r2:
        return [first, second, second, first]
    return [first, second]

def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

def _make_ab_dir(lane: str) -> Path:
    base = AB_DIR / lane
    stamp = _utc_stamp()
    candidate = base / stamp
    n = 2
    while candidate.exists():
        candidate = base / f"{stamp}-{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate

def _preview(resolved: lanes.ResolvedLane, port: int) -> dict[str, Any]:
    env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
    return {
        "binary": resolved.binary,
        "model": cli_lane._resolved_model_path(resolved),
        "argv": cli_lane.server_argv(resolved, port),
        "env_diff": runenv.env_diff(os.environ, env),
        "bench": dict(resolved.bench),
        "answers": resolved.answers,
    }

def _settle(port: int) -> None:
    """Pause between runs and wait until the server port is free again."""
    if SETTLE_S > 0:
        time.sleep(SETTLE_S)
    deadline = time.monotonic() + 10.0
    while not procs.port_free("127.0.0.1", port) and time.monotonic() < deadline:
        time.sleep(0.1)

def _fmt(value: Any, spec: str) -> str:
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "n/a"

def _level_sort(text: str) -> tuple[int, str]:
    try:
        return (int(text), text)
    except (TypeError, ValueError):
        return (10**9, str(text))

def _arm_stats(entries: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for key in ("prefill_tps", "decode_tps"):
        values = [
            float(entry[key]) for entry in entries
            if isinstance(entry.get(key), (int, float))
            and not isinstance(entry.get(key), bool)
        ]
        if values:
            mean = sum(values) / len(values)
            spread = None
            if len(values) >= 2:
                spread = (
                    round((max(values) - min(values)) / mean * 100.0, 4) if mean else None
                )
            stats[key] = {
                "mean": round(mean, 4), "min": round(min(values), 4),
                "max": round(max(values), 4), "n": len(values),
                "spread_pct": spread,
            }
        else:
            stats[key] = {
                "mean": None, "min": None, "max": None, "n": 0, "spread_pct": None,
            }
    draft_n = 0
    accepted = 0
    for entry in entries:
        try:
            draft_n += int(entry.get("draft_n") or 0)
            accepted += int(entry.get("draft_n_accepted") or 0)
        except (TypeError, ValueError):
            continue
    stats["draft"] = {
        "draft_n": draft_n,
        "accepted": accepted,
        "accept_rate_pct": round(100.0 * accepted / draft_n, 2) if draft_n else None,
    }
    return stats

def _level_comparison(
    run_records: list[dict[str, Any]], arms: list[Arm]
) -> list[dict[str, Any]]:
    names = [arm.name for arm in arms]
    per_arm: dict[str, dict[int, list[dict[str, Any]]]] = {name: {} for name in names}
    for item in run_records:
        arm = item["arm"]
        result = item["result"] or {}
        for entry in result.get("levels") or []:
            try:
                level = int(entry.get("level"))
            except (TypeError, ValueError):
                continue
            per_arm[arm].setdefault(level, []).append(entry)
    levels: set[int] = set()
    for mapping in per_arm.values():
        levels.update(mapping)
    first, second = names[0], names[1]
    out: list[dict[str, Any]] = []
    for level in sorted(levels):
        row: dict[str, Any] = {"level": level}
        for name in names:
            row[name] = _arm_stats(per_arm[name].get(level, []))
        delta: dict[str, float | None] = {}
        for key in ("prefill_tps", "decode_tps"):
            a = row[first][key].get("mean")
            b = row[second][key].get("mean")
            if a is not None and b is not None and a != 0:
                delta[key] = round((b - a) / a * 100.0, 4)
            else:
                delta[key] = None
        row["delta_pct"] = delta
        out.append(row)
    return out

def _hash_comparison(
    run_records: list[dict[str, Any]], arms: list[Arm]
) -> dict[str, Any]:
    names = [arm.name for arm in arms]

    def collect(field_name: str) -> dict[str, dict[str, set[str]]]:
        by_arm: dict[str, dict[str, set[str]]] = {name: {} for name in names}
        for item in run_records:
            result = item["result"] or {}
            for key, sha in (result.get(field_name) or {}).items():
                by_arm[item["arm"]].setdefault(str(key), set()).add(str(sha))
        return by_arm

    def compare(
        by_arm: dict[str, dict[str, set[str]]]
    ) -> tuple[bool | None, dict[str, bool]]:
        keys = sorted(
            set().union(*(set(mapping) for mapping in by_arm.values())),
            key=_level_sort,
        )
        if not keys or any(not mapping for mapping in by_arm.values()):
            return None, {}
        per_key: dict[str, bool] = {}
        all_equal = True
        for key in keys:
            sets = [by_arm[name].get(key, set()) for name in names]
            equal = bool(sets[0]) and all(other == sets[0] for other in sets[1:])
            per_key[key] = equal
            if not equal:
                all_equal = False
        return all_equal, per_key

    bench_equal, bench_per = compare(collect("bench_hashes"))
    answers_equal, answers_per = compare(collect("answer_hashes"))
    return {
        "bench_equal": bench_equal,
        "bench_per_level": bench_per,
        "answers_equal": answers_equal,
        "answers_per_key": answers_per,
    }

def _acc_text(draft: Mapping[str, Any] | None) -> str:
    if not isinstance(draft, Mapping) or not draft.get("draft_n"):
        return "n/a"
    return (
        f"{draft.get('accepted')}/{draft.get('draft_n')} "
        f"({float(draft.get('accept_rate_pct') or 0.0):.1f}%)"
    )

def _yes_no(value: Any) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"

def _edits_text(arm: Mapping[str, Any]) -> str:
    parts: list[str] = []
    if arm.get("bin") is not None:
        parts.append(f"bin={arm['bin']}")
    for flag, value in (arm.get("set") or {}).items():
        parts.append(f"set={flag}" if value is None else f"set={flag}={value}")
    for key, value in (arm.get("env") or {}).items():
        parts.append(f"env={key}={value}")
    return ", ".join(parts) or "lane defaults"

def render_markdown(comparison: Mapping[str, Any]) -> str:
    """Markdown report of an A/B comparison (table per level, hash equality, refusals)."""
    lane = comparison.get("lane", "")
    lines = [f"# A/B {lane}", ""]
    lines.append(f"- Time: {comparison.get('time', '')}")
    arms = comparison.get("arms") or []
    lines.append("- Arms: " + "; ".join(
        f"{arm.get('name')} ({_edits_text(arm)})" for arm in arms
    ))
    order = " ".join(str(name) for name in comparison.get("order") or [])
    r2 = "yes" if comparison.get("r2") else "no"
    lines.append(f"- Order: {order} (r2: {r2})")
    vary = ", ".join(str(item) for item in comparison.get("vary") or []) or "none"
    conditions = comparison.get("conditions") or {}
    if conditions.get("equal"):
        lines.append(f"- Conditions: equal (vary: {vary})")
    else:
        lines.append(f"- Conditions: DIFFER (vary: {vary})")
    lines.append(f"- Status: {comparison.get('status', '')}")
    runs = comparison.get("runs") or []
    if not conditions.get("equal"):
        lines += ["", "Refused: conditions differ; no delta is reported.", ""]
        for diff in conditions.get("differences") or []:
            lines.append(f"- {diff}")
        if runs:
            lines += ["", "| # | Arm | UID | Status |", "| ---: | --- | --- | --- |"]
            for run in runs:
                lines.append(
                    f"| {run.get('index')} | {run.get('arm')} | {run.get('uid') or ''} | "
                    f"{run.get('status') or ''} |"
                )
        return "\n".join(lines) + "\n"
    if comparison.get("status") != "ok":
        lines += ["", f"No comparison: run status is {comparison.get('status')}.", ""]
        for run in runs:
            detail = run.get("reason") or run.get("error")
            if detail:
                lines.append(
                    f"- {run.get('arm')} #{run.get('index')} ({run.get('uid')}): {detail}"
                )
        return "\n".join(lines) + "\n"
    if len(arms) < 2:
        return "\n".join(lines) + "\n"
    first, second = str(arms[0].get("name")), str(arms[1].get("name"))
    headers = [
        "Level", "Metric", first, second,
        f"delta % ({second} vs {first})", f"spread % ({first})", f"spread % ({second})",
    ]
    lines += [
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---:"] * len(headers)) + " |",
    ]
    for row in comparison.get("levels") or []:
        level = row.get("level")
        for key, label, spec in (
            ("prefill_tps", "prefill tok/s", ".1f"),
            ("decode_tps", "decode tok/s", ".2f"),
        ):
            a = row[first][key]
            b = row[second][key]
            lines.append("| " + " | ".join([
                str(level), label,
                _fmt(a.get("mean"), spec), _fmt(b.get("mean"), spec),
                _fmt(row["delta_pct"].get(key), "+.2f"),
                _fmt(a.get("spread_pct"), ".2f"), _fmt(b.get("spread_pct"), ".2f"),
            ]) + " |")
        a_draft = row[first].get("draft") or {}
        b_draft = row[second].get("draft") or {}
        delta_pp = "n/a"
        if a_draft.get("accept_rate_pct") is not None and b_draft.get("accept_rate_pct") is not None:
            delta_pp = f"{b_draft['accept_rate_pct'] - a_draft['accept_rate_pct']:+.2f} pp"
        lines.append("| " + " | ".join([
            str(level), "draft acc", _acc_text(a_draft), _acc_text(b_draft),
            delta_pp, "n/a", "n/a",
        ]) + " |")
    hashes = comparison.get("hashes") or {}
    bench_detail = ", ".join(
        f"L{key} {_yes_no(value)}"
        for key, value in (hashes.get("bench_per_level") or {}).items()
    )
    answers_detail = ", ".join(
        f"{key} {_yes_no(value)}"
        for key, value in (hashes.get("answers_per_key") or {}).items()
    )
    lines += [
        "",
        f"- Bench response hashes equal: {_yes_no(hashes.get('bench_equal'))}"
        + (f" ({bench_detail})" if bench_detail else ""),
        f"- Answer response hashes equal: {_yes_no(hashes.get('answers_equal'))}"
        + (f" ({answers_detail})" if answers_detail else ""),
    ]
    return "\n".join(lines) + "\n"

def run_ab(
    lane_id: str,
    arms: list[Arm],
    *,
    levels: str | None = None,
    answers: bool | None = None,
    devices: str | None = None,
    plan_file: str | None = None,
    r2: bool = False,
    ignore_events: bool = False,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Resolve both arms once, run them in order, compare conditions and write the report."""
    if len(arms) != 2:
        raise AbError(f"exactly two arms are required, got {len(arms)}")
    if arms[0].name == arms[1].name:
        raise AbError(f"arm names must differ: {arms[0].name!r}")
    try:
        cfg = lanes.load_lane(lane_id)
    except lanes.LaneError as exc:
        return {"status": "refused", "exit_code": 2, "problems": [str(exc)], "lane": lane_id}
    try:
        port = server.find_free_port()
    except RuntimeError as exc:
        problem = f"lane {lane_id}: preflight: {exc}"
        return {"status": "refused", "exit_code": 2, "problems": [problem], "lane": lane_id}
    problems = procs.preflight(
        port, min_free_ram_mib=MIN_FREE_RAM_MIB, programs=procs.GPU_PROGRAMS
    )
    if problems:
        return {"status": "refused", "exit_code": 2, "problems": problems, "lane": lane_id}

    overrides = lanes.Overrides(
        levels=levels, runs=1, answers=answers, devices=devices, plan_file=plan_file,
        port=port,
    )
    resolved_by_name: dict[str, lanes.ResolvedLane] = {}
    plan_json: Mapping[str, Any] | None = None
    try:
        for index, arm in enumerate(arms):
            arm_cfg = apply_arm(cfg, arm)
            item = lanes.resolve_lane(arm_cfg, overrides, plan_json=plan_json)
            if index == 0 and item.plan is not None:
                plan_json = item.plan
            resolved_by_name[arm.name] = item
    except lanes.LaneError as exc:
        return {"status": "refused", "exit_code": 2, "problems": [str(exc)], "lane": lane_id}

    vary = vary_dimensions(arms)
    order = run_order(arms, r2)
    if dry_run:
        return {
            "status": "dry-run",
            "exit_code": 0,
            "lane": lane_id,
            "port": port,
            "vary": vary,
            "order": [arm.name for arm in order],
            "arms": [arm.edits() for arm in arms],
            "runs": [
                {"index": index + 1, "arm": arm.name, **_preview(resolved_by_name[arm.name], port)}
                for index, arm in enumerate(order)
            ],
        }

    try:
        db = record.open_db()
    except Exception as exc:
        return {
            "status": "error", "exit_code": 2, "lane": lane_id,
            "problems": [f"cannot open run records: {exc}"],
        }
    try:
        ab_dir = _make_ab_dir(lane_id)
        run_records: list[dict[str, Any]] = []
        status = "ok"
        for index, arm in enumerate(order):
            if index > 0:
                _settle(port)
            item = resolved_by_name[arm.name]
            echo(f"ab {lane_id}: run {index + 1}/{len(order)} arm={arm.name}")
            result = cli_lane.run_lane(
                item, levels=levels, runs=1, answers=answers, tag=arm.name,
                port=port, db=db, echo=echo, stop_on_new_events=not ignore_events,
            )
            uid = result.get("record_uid")
            row = db.get(uid) if uid else None
            run_records.append({
                "arm": arm.name, "iteration": index + 1, "uid": uid, "row": row,
                "result": result,
            })
            run_status = str(result.get("status") or "error")
            if run_status != "ok":
                status = run_status if run_status in ("failed", "interrupted") else "error"
                break
            if result.get("leftover"):
                status = "failed"
                break

        differences: list[str] = []
        rows = [item["row"] for item in run_records]
        if status == "ok" and any(row is None for row in rows):
            status = "error"
            differences = ["run records missing"]
        if status == "ok":
            reference = rows[0]
            for item in run_records[1:]:
                row = item["row"]
                if reference is None or row is None:
                    continue
                for diff in record.compare_conditions(reference, row, vary=vary):
                    label = f"{item['arm']}#{item['iteration']}: {diff}"
                    if label not in differences:
                        differences.append(label)
        if status == "ok" and differences:
            status = "refused"

        exit_code = 0 if status == "ok" else (1 if status == "failed" else 2)
        comparison: dict[str, Any] = {
            "lane": lane_id,
            "time": _utc_iso(),
            "arms": [arm.edits() for arm in arms],
            "order": [arm.name for arm in order],
            "r2": bool(r2),
            "vary": vary,
            "status": status,
            "exit_code": exit_code,
            "conditions": {"equal": not differences, "differences": differences},
            "runs": [
                {
                    "index": item["iteration"],
                    "arm": item["arm"],
                    "uid": item["uid"],
                    "status": (item["result"] or {}).get("status"),
                    "run_dir": (item["result"] or {}).get("run_dir"),
                    "error": (item["result"] or {}).get("error"),
                    "reason": (item["result"] or {}).get("reason"),
                }
                for item in run_records
            ],
        }
        if status == "ok" and not differences:
            comparison["levels"] = _level_comparison(run_records, arms)
            comparison["hashes"] = _hash_comparison(run_records, arms)
        problems_out: list[str] = []
        if status == "refused":
            problems_out = list(differences)
        elif status != "ok":
            for item in run_records:
                res = item["result"] or {}
                detail = res.get("reason") or res.get("error")
                if res.get("status") != "ok" and detail:
                    problems_out.append(f"{item['arm']}#{item['iteration']}: {detail}")

        uids = [str(item["uid"]) for item in run_records if item["uid"]]
        first_arm = resolved_by_name[arms[0].name]
        try:
            rec = db.start(
                "ab", lane_id, lane=lane_id, binary=first_arm.binary,
                model=cli_lane._resolved_model_path(first_arm), path=ab_dir,
                notes=" ".join(uids),
            )
            comparison["record_uid"] = rec.uid
            rec.finish(status, exit_code=exit_code, result=comparison)
        except Exception as exc:
            echo(f"warning: ab run record not written: {exc}")
        comparison["ab_dir"] = str(ab_dir)
        markdown = render_markdown(comparison)
        jsonio.write_json(ab_dir / "ab.json", comparison)
        (ab_dir / "ab.md").write_text(markdown, encoding="utf-8", newline="\n")
        return {**comparison, "markdown": markdown, "problems": problems_out}
    finally:
        try:
            db.close()
        except Exception:
            pass
