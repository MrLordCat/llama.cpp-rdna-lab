"""`lab lane <id>` and `lab lanes`: run or resolve a lane from configs/lab/lanes.

Exit codes: 0 ok, 1 failed (a wrong recorded answer counts as failed),
2 refused (preflight or resolution error), interrupted by a fatal log line or
a new system event, or an error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

from . import answers, client, jsonio, lanes, paths, procs, prompts, record, runenv, server

RUNS_DIR = paths.ROOT / "build_logs" / "lab" / "lanes"
MIN_FREE_RAM_MIB = 8192
DEVICE_RE = re.compile(r"using device ((?:Vulkan|ROCm)\d) \(")
N_CTX_RE = re.compile(r"^llama_context: n_ctx\s*=\s*(\d+)", re.M)
DRAFT_CTX_RE = re.compile(r"MTP draft context n_ctx=(\d+)")

def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")

def _preflight_programs() -> tuple[str, ...]:
    return procs.GPU_PROGRAMS

def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def _safe_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", tag.strip()).strip("_")

def _make_run_dir(lane: str, tag: str) -> Path:
    """Create build_logs/lab/lanes/<lane>/<UTC timestamp>[-tag]/ exclusively."""
    base = RUNS_DIR / lane
    stamp = _utc_stamp()
    suffix = _safe_tag(tag)
    name = f"{stamp}-{suffix}" if suffix else stamp
    candidate = base / name
    n = 2
    while candidate.exists():
        candidate = base / f"{name}-{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate

def _record_name(lane: str, tag: str) -> str:
    suffix = _safe_tag(tag)
    return f"{lane}-{suffix}" if suffix else lane

def _resolved_model_path(resolved: lanes.ResolvedLane) -> str:
    model_path = resolved.model
    if not Path(model_path).is_absolute():
        model_path = str(paths.ROOT / model_path)
    return model_path

def server_argv(resolved: lanes.ResolvedLane, port: int) -> list[str]:
    """Exact server command: binary (or Python for a .py server), args, host and port."""
    from . import argv as argv_mod

    model_path = _resolved_model_path(resolved)
    return _launch_argv(resolved.binary) + argv_mod.to_list(
        argv_mod.set_value(argv_mod.parse(resolved.argv), "-m", model_path)
    ) + ["--host", "127.0.0.1", "--port", str(port)]

def _launch_argv(binary: str) -> list[str]:
    """Command prefix for the server binary; a .py path runs under this Python."""
    if str(binary).lower().endswith(".py"):
        return [sys.executable, str(binary)]
    return [str(binary)]

def _import_bench2() -> Any:
    scripts = str(paths.ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import bench2  # type: ignore

    return bench2

def _read_log(path: Path) -> str:
    try:
        return jsonio.read_text_any(path)
    except OSError:
        return ""

def _check_expectations(resolved: lanes.ResolvedLane, log_text: str) -> list[str]:
    problems: list[str] = []
    expect = resolved.expect
    if expect.get("devices_from_plan"):
        plan_devices = _argv_get(resolved.argv, "-dev")
        if plan_devices:
            wanted = [d.strip() for d in plan_devices.split(",") if d.strip()]
            found = DEVICE_RE.findall(log_text)
            if found != wanted:
                problems.append(
                    f"server log devices {found} do not match the plan -dev {wanted}"
                )
    if expect.get("n_ctx_from_plan"):
        plan_ctx = _argv_get(resolved.argv, "-c")
        if plan_ctx is not None:
            # R207: the context of the MTP drafts may be smaller, and the log says so
            found_ctx = sorted({int(v) for v in N_CTX_RE.findall(log_text)} - {int(v) for v in DRAFT_CTX_RE.findall(log_text)})
            if found_ctx != [int(plan_ctx)]:
                problems.append(
                    f"server log n_ctx {found_ctx} does not match the plan -c {plan_ctx}"
                )
    return problems

def _argv_get(argv: list[str], name: str) -> str | None:
    from . import argv as argv_mod

    return argv_mod.get(argv_mod.parse(argv), name)

def _bench_args(
    resolved: lanes.ResolvedLane, port: int, run_dir: Path, model: str
) -> list[str]:
    bench = resolved.bench
    warmup = "--warmup-shot" if bench.get("warmup_shot", True) else "--no-warmup-shot"
    # bench2 cannot see the attached server's binary; without --backend its "auto" picks the
    # first build folder it finds (build-rocm102) and labels a Vulkan run "rocm"
    backend = {"rocm": "rocm", "vulkan": "vk", "cpu": "cpu"}.get(
        runenv.classify_build(resolved.binary), "auto")
    return [
        "run",
        "--attach", f"http://127.0.0.1:{port}",
        "--backend", backend,
        "--model", model,
        "--level", str(bench["levels"]),
        "--runs", str(int(bench["runs"])),
        "--seed", str(int(bench["seed"])),
        "--temperature", str(bench["temperature"]),
        "--top-p", str(bench["top_p"]),
        warmup,
        "--context-source", str(bench["context_source"]),
        "--results-dir", str(run_dir / "bench2"),
        "--run-name", resolved.lane,
        "--fail-fast",
        "--save-exchanges",
    ]

class _FatalInBench(RuntimeError):
    """A fatal server log line appeared during a bench2 request."""


class _EventInBench(RuntimeError):
    """A new system event appeared between bench levels."""

def _run_bench2(
    bench2: Any,
    argv: list[str],
    srv: server.Server,
    between: Callable[[], str | None] | None = None,
) -> int:
    """Run bench2 with a fatal-log check per request and an event check after each level."""
    original = bench2.post_completion
    original_level = bench2.run_single_level

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        fatal = srv.fatal_lines()
        if fatal:
            raise _FatalInBench(f"fatal server log line: {fatal[0]}")
        resp = original(*args, **kwargs)
        fatal = srv.fatal_lines()
        if fatal:
            raise _FatalInBench(f"fatal server log line: {fatal[0]}")
        return resp

    def wrapped_level(*args: Any, **kwargs: Any) -> Any:
        row = original_level(*args, **kwargs)
        if between is not None:
            reason = between()
            if reason:
                raise _EventInBench(reason)
        return row

    bench2.post_completion = wrapped
    bench2.run_single_level = wrapped_level
    try:
        return int(bench2.main(argv))
    finally:
        bench2.post_completion = original
        bench2.run_single_level = original_level

def _find_bench_run(bench_root: Path, lane: str) -> Path | None:
    if not bench_root.is_dir():
        return None
    dirs = [
        p for p in bench_root.iterdir()
        if p.is_dir() and p.name.startswith(f"{lane}--")
    ]
    if not dirs:
        return None
    dirs.sort(key=lambda p: p.stat().st_mtime)
    return dirs[-1]

def _metrics_rows(bench_run: Path) -> list[dict[str, str]]:
    import csv

    path = bench_run / "metrics.csv"
    if not path.is_file():
        return []
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    except OSError:
        return []

def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _int_or_none(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None

def _exchange_path(bench_run: Path, level: int, shot: int) -> Path:
    return bench_run / f"exchange-l{level}-s{shot}.json"

def _draft_counts(
    record_timings: Any, exchange_timings: Any, row: dict[str, str]
) -> tuple[int | None, int | None]:
    for source in (record_timings, exchange_timings):
        if isinstance(source, dict) and "draft_n" in source:
            return (
                _int_or_none(source.get("draft_n")),
                _int_or_none(source.get("draft_n_accepted")),
            )
    accepted = row.get("mtp_accepted") or ""
    if "/" in accepted:
        left, right = accepted.split("/", 1)
        return _int_or_none(right), _int_or_none(left)
    return None, None

def _write_level_files(
    resolved: lanes.ResolvedLane,
    run_dir: Path,
    bench_run: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[int, str], list[str]]:
    """Write bench-l<level>.json from the saved exchanges and collect metrics."""
    levels_out: list[dict[str, Any]] = []
    bench_hashes: dict[str, str] = {}
    prompts_by_level: dict[int, str] = {}
    problems: list[str] = []
    if bench_run is None:
        return levels_out, bench_hashes, prompts_by_level, ["no bench2 run directory"]

    bench2 = _import_bench2()
    level_ids = bench2.parse_levels(str(resolved.bench["levels"]))
    runs = int(resolved.bench["runs"])
    rows = _metrics_rows(bench_run)
    rows_by_level: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("type") != "single":
            continue
        level = _int_or_none(row.get("level"))
        if level is None:
            continue
        rows_by_level.setdefault(level, []).append(row)

    for level in level_ids:
        level_rows = sorted(
            rows_by_level.get(level, []),
            key=lambda r: _int_or_none(r.get("run_idx")) or 0,
        )
        if not level_rows:
            levels_out.append({
                "level": level, "shot": None, "prompt_n": None,
                "prefill_tps": None, "decode_tps": None,
                "draft_n": None, "draft_n_accepted": None, "status": "failed",
                "error": "bench2 wrote no metric row for this level",
            })
            continue
        for index, row in enumerate(level_rows, start=1):
            shot = _int_or_none(row.get("run_idx")) or index
            exchange_file = _exchange_path(bench_run, level, shot)
            exchange: dict[str, Any] | None = None
            if exchange_file.is_file():
                try:
                    loaded = jsonio.read_json(exchange_file)
                    if isinstance(loaded, dict) and "prompt" in loaded and "response" in loaded:
                        exchange = loaded
                except (OSError, json.JSONDecodeError) as exc:
                    problems.append(f"exchange-l{level}-s{shot}: {exc}")
            entry: dict[str, Any] = {
                "level": level,
                "shot": shot,
                "prompt_n": _int_or_none(row.get("prompt_tokens")),
                "prefill_tps": _float_or_none(row.get("prefill_tps")),
                "decode_tps": _float_or_none(row.get("decode_tps")),
                "draft_n": None,
                "draft_n_accepted": None,
                "status": row.get("status") or "failed",
            }
            record_timings = None
            if exchange is not None:
                record = answers.answer_record(exchange["prompt"], exchange["response"])
                jsonio.write_json(run_dir / f"bench-l{level}.json", record)
                bench_hashes[str(level)] = str(record["response_sha256"])
                prompts_by_level[level] = str(exchange["prompt"])
                record_timings = record.get("timings")
            else:
                problems.append(f"no saved exchange for L{level} shot {shot}")
            exchange_timings = exchange["response"].get("timings") if exchange else None
            draft_n, draft_accepted = _draft_counts(record_timings, exchange_timings, row)
            entry["draft_n"] = draft_n
            entry["draft_n_accepted"] = draft_accepted
            levels_out.append(entry)
    return levels_out, bench_hashes, prompts_by_level, problems

def _answer_options() -> dict[str, Any]:
    doc = prompts.load_template("record-questions")
    defaults = doc.get("defaults") or {}
    kwargs = defaults.get("chat_template_kwargs") or {}
    return {
        "max_tokens": int(defaults.get("max_tokens", 100)),
        "temperature": float(defaults.get("temperature", 0)),
        "seed": int(defaults.get("seed", 43)),
        "cache_prompt": bool(defaults.get("cache_prompt", False)),
        "thinking": bool(kwargs.get("enable_thinking", False)),
    }

def _run_answers(
    port: int,
    run_dir: Path,
    prompts_by_level: dict[int, str],
    srv: server.Server,
    *,
    between: Callable[[], str | None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any] | None]:
    """Record question answers; the third value is None or the stop that ended the phase."""
    answers_out: list[dict[str, Any]] = []
    answer_hashes: dict[str, str] = {}
    options = _answer_options()
    for level, level_prompt in prompts_by_level.items():
        for name in ("early-record", "middle-record"):
            prompt, expected = answers.record_task(level_prompt, name)
            try:
                response = client.chat(
                    "127.0.0.1",
                    port,
                    prompt=prompt,
                    max_tokens=options["max_tokens"],
                    temperature=options["temperature"],
                    top_p=None,
                    seed=options["seed"],
                    cache_prompt=options["cache_prompt"],
                    ignore_eos=None,
                    logprobs=None,
                    thinking=options["thinking"],
                    timeout=180.0,
                )
            except Exception as exc:
                return answers_out, answer_hashes, {
                    "status": "failed",
                    "reason": None,
                    "error": f"answer L{level} {name} request failed: {exc}",
                }
            fatal = srv.fatal_lines()
            if fatal:
                return answers_out, answer_hashes, {
                    "status": "interrupted",
                    "reason": None,
                    "error": f"fatal server log line: {fatal[0]}",
                    "fatal_lines": fatal,
                }
            record = answers.answer_record(prompt, response, expected)
            filename = f"l{level}-{name}.json"
            jsonio.write_json(run_dir / filename, record)
            content = client.message_of(response).get("content")
            print(
                f"ANSWER L{level} {name}: expected={expected!r} got={content!r}",
                flush=True,
            )
            answer_hashes[f"l{level}-{name}"] = str(record["response_sha256"])
            answers_out.append({
                "level": level,
                "name": name,
                "expected": expected,
                "got": content,
                "correct": record["correct"],
                "response_sha256": record["response_sha256"],
                "file": filename,
            })
            if between is not None:
                reason = between()
                if reason:
                    return answers_out, answer_hashes, {
                        "status": "interrupted",
                        "reason": reason,
                        "error": reason,
                    }
    return answers_out, answer_hashes, None

def _cmd_lanes(args: argparse.Namespace) -> int:
    try:
        entries = lanes.list_lanes()
    except lanes.LaneError as exc:
        print(f"lanes: {exc}", file=sys.stderr)
        return 2
    if not entries:
        print("lanes: none found in configs/lab/lanes", file=sys.stderr)
        return 1
    for lane_id, description in entries:
        print(f"{lane_id:<28} {description}")
    return 0

def _record_refused_lane(
    lane_id: str,
    tag: str,
    problems: list[str],
    *,
    db: Any = None,
    echo: Callable[[str], None] = print,
) -> str | None:
    """Write a 'refused' lane record for a preflight refusal (no server, no run dir)."""
    binary: str | None = None
    model: str | None = None
    try:
        cfg = lanes.load_lane(lane_id)
    except lanes.LaneError:
        cfg = None
    if cfg is not None:
        raw_binary = str(cfg.get("binary") or "")
        if raw_binary:
            path = Path(raw_binary)
            binary = str(path if path.is_absolute() else paths.ROOT / path)
        plan = cfg.get("plan")
        if isinstance(plan, dict) and isinstance(plan.get("model"), str):
            path = Path(str(plan["model"]))
            model = str(path if path.is_absolute() else paths.ROOT / path)
    payload = {
        "lane": lane_id,
        "status": "refused",
        "problems": list(problems),
        "error": "; ".join(problems),
    }
    own = db is None
    try:
        if db is None:
            db = record.open_db()
        rec = db.start(
            "lane", _record_name(lane_id, tag), lane=lane_id, binary=binary, model=model
        )
        rec.finish("refused", exit_code=2, result=payload)
        return rec.uid
    except Exception as exc:
        echo(f"warning: run record not written: {exc}")
        return None
    finally:
        if own and db is not None:
            try:
                db.close()
            except Exception:
                pass

def _lane_exit_code(status: str) -> int:
    if status == "ok":
        return 0
    if status == "failed":
        return 1
    return 2

def run_lane(
    resolved: lanes.ResolvedLane,
    *,
    levels: str | None = None,
    runs: int | None = None,
    answers: bool | None = None,
    tag: str = "",
    port: int = 0,
    db: Any = None,
    echo: Callable[[str], None] = print,
    stop_on_new_events: bool = True,
) -> dict[str, Any]:
    """Run one resolved lane: record, server, bench2, answers, graceful stop."""
    if levels is not None:
        resolved.bench["levels"] = str(levels)
    if runs is not None:
        resolved.bench["runs"] = int(runs)
    if answers is not None:
        resolved.answers = bool(answers)
    if not port or int(port) <= 0:
        port = server.find_free_port()
    env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
    env_diff = runenv.env_diff(os.environ, env)
    model_path = _resolved_model_path(resolved)
    srv_argv = server_argv(resolved, port)
    run_dir = _make_run_dir(resolved.lane, tag)
    jsonio.write_json(run_dir / "lane.json", {
        **resolved.to_dict(),
        "port": port,
        "server_argv": srv_argv,
    })

    result: dict[str, Any] = {
        "lane": resolved.lane,
        "status": "failed",
        "levels": [],
        "answers": [],
        "bench_hashes": {},
        "answer_hashes": {},
        "server_stop": None,
        "fatal_lines": [],
        "started": _now_iso(),
        "finished": None,
        "wall_s": None,
        "exit_code": None,
        "binary": resolved.binary,
        "model": model_path,
        "argv": resolved.argv,
        "server_argv": srv_argv,
        "devices": _argv_get(resolved.argv, "-dev"),
        "env_diff": env_diff,
        "env_extra": resolved.env_extra,
        "bench": resolved.bench,
        "answers_enabled": resolved.answers,
        "port": port,
        "run_dir": str(run_dir),
        "record_uid": None,
        "events_before": [],
        "events_during": [],
        "reason": None,
        "error": None,
    }

    own_db: Any = None
    rec: Any = None
    try:
        if db is None:
            own_db = record.open_db()
            db = own_db
        rec = db.start(
            "lane", _record_name(resolved.lane, tag), lane=resolved.lane,
            binary=resolved.binary, model=model_path, argv=srv_argv,
            env=env, base_env=os.environ, path=run_dir,
        )
        result["record_uid"] = rec.uid
    except Exception as exc:
        echo(f"warning: run record not started: {exc}")
        rec = None

    before_alerts: list[dict[str, Any]] = []
    new_alerts: list[dict[str, Any]] = []
    if rec is not None:
        before_alerts = lanes.alert_events(rec.events_before)
        if before_alerts:
            echo(
                "warning: system events since the previous run: "
                + "; ".join(lanes.format_event(event) for event in before_alerts)
            )
    result["events_before"] = before_alerts

    def check_events() -> str | None:
        nonlocal new_alerts
        if rec is None or not stop_on_new_events:
            return None
        try:
            events = rec.new_events()
        except Exception as exc:
            echo(f"warning: system event query failed: {exc}")
            return None
        fresh = lanes.new_alert_events(events, list(before_alerts) + new_alerts)
        if not fresh:
            return None
        new_alerts.extend(fresh)
        result["events_during"] = list(new_alerts)
        return f"new system event: {lanes.format_event(fresh[0])}"

    started = time.monotonic()
    srv = server.Server(
        srv_argv,
        env=env,
        log_path=run_dir / "server.log",
        host="127.0.0.1",
        port=port,
        load_timeout=900.0,
        settle=0.0,
    )
    prompts_by_level: dict[int, str] = {}
    fatal_lines: list[str] = []

    def add_fatal(lines: list[str]) -> None:
        nonlocal fatal_lines
        if lines:
            fatal_lines = list(dict.fromkeys(fatal_lines + lines))

    status = "failed"
    error: str | None = None
    reason: str | None = None
    try:
        srv.start()
        runnable = True
        try:
            ready = srv.wait_ready(timeout=900.0)
        except server.ServerFatal as exc:
            ready = False
            runnable = False
            add_fatal([exc.line])
            status = "interrupted"
            error = f"fatal server log line during readiness: {exc.line}"
        if runnable and not ready:
            runnable = False
            log_fatal = srv.fatal_lines()
            add_fatal(log_fatal)
            if log_fatal:
                status = "interrupted"
                error = f"fatal server log line before ready: {log_fatal[0]}"
            else:
                status = "failed"
                error = (
                    "server did not become ready "
                    f"(exit code {srv.proc.poll() if srv.proc else None})"
                )
                # wait_ready already spent the load timeout; do not wait it again in stop()
                srv.load_timeout = 1.0
        if runnable:
            expect_problems = _check_expectations(resolved, _read_log(run_dir / "server.log"))
            if expect_problems:
                runnable = False
                status = "failed"
                error = "; ".join(expect_problems)
        if runnable:
            event_stop = check_events()
            if event_stop:
                runnable = False
                status = "interrupted"
                reason = event_stop
                error = event_stop
        if runnable:
            bench2 = _import_bench2()
            bench_failed: str | None = None
            rc: int | None = None
            try:
                rc = _run_bench2(
                    bench2,
                    _bench_args(resolved, port, run_dir, model_path),
                    srv,
                    between=check_events,
                )
            except _EventInBench as exc:
                bench_failed = str(exc)
            bench_run = _find_bench_run(run_dir / "bench2", resolved.lane)
            levels_out, hashes, prompts_by_level, level_problems = _write_level_files(
                resolved, run_dir, bench_run
            )
            result["levels"] = levels_out
            result["bench_hashes"] = hashes
            fatal_after = srv.fatal_lines()
            add_fatal(fatal_after)
            if fatal_after:
                status = "interrupted"
                error = f"fatal server log line: {fatal_after[0]}"
            elif bench_failed:
                status = "interrupted"
                reason = bench_failed
                error = bench_failed
            elif rc != 0:
                status = "failed"
                error = f"bench2 exited with {rc}"
            elif level_problems:
                status = "failed"
                error = "; ".join(level_problems)
            else:
                status = "ok"
            if resolved.answers and status == "ok":
                answers_out, answer_hashes, answer_stop = _run_answers(
                    port, run_dir, prompts_by_level, srv, between=check_events
                )
                result["answers"] = answers_out
                result["answer_hashes"] = answer_hashes
                if answer_stop is not None:
                    status = str(answer_stop.get("status") or "failed")
                    error = answer_stop.get("error")
                    reason = answer_stop.get("reason") or reason
                    add_fatal(answer_stop.get("fatal_lines") or [])
                else:
                    wrong = [a for a in answers_out if a.get("correct") is False]
                    if wrong:
                        status = "failed"
                        error = (
                            f"wrong answer: L{wrong[0]['level']} {wrong[0]['name']} "
                            f"expected {wrong[0]['expected']!r} got {wrong[0]['got']!r}"
                        )
    except _EventInBench as exc:
        status = "interrupted"
        reason = str(exc)
        error = reason
    except Exception as exc:
        late_fatal = srv.fatal_lines()
        if late_fatal:
            add_fatal(late_fatal)
            status = "interrupted"
            error = f"fatal server log line: {late_fatal[0]}"
        else:
            status = "error"
            error = f"lane run failed: {exc}"
    finally:
        if srv.proc is not None:
            stop = srv.stop(grace=120.0)
            result["server_stop"] = stop
            leftover = srv.leftover()
            result["leftover"] = leftover
            if leftover and status == "ok":
                status = "failed"
                error = f"server process left over: {leftover}"
        add_fatal(srv.fatal_lines())
        result["status"] = status
        result["exit_code"] = _lane_exit_code(status)
        result["error"] = error
        result["reason"] = reason
        result["fatal_lines"] = fatal_lines
        result["events_before"] = before_alerts
        result["events_during"] = list(new_alerts)
        result["finished"] = _now_iso()
        result["wall_s"] = round(time.monotonic() - started, 3)
        if rec is not None:
            try:
                rec.finish(status, exit_code=result["exit_code"], result=result)
            except Exception as exc:
                echo(f"warning: run record not finished: {exc}")
        if own_db is not None:
            try:
                own_db.close()
            except Exception:
                pass
        jsonio.write_json(run_dir / "result.json", result)

    for entry in result["levels"]:
        acc = ""
        if entry.get("draft_n") is not None:
            acc = f" acc={entry.get('draft_n_accepted')}/{entry.get('draft_n')}"
        prompt_n = entry.get("prompt_n")
        prefill = entry.get("prefill_tps")
        decode = entry.get("decode_tps")
        if prompt_n is None or prefill is None or decode is None:
            continue
        echo(
            f"{resolved.lane} L{entry['level']} prompt={prompt_n} "
            f"pp={float(prefill):.1f} tg={float(decode):.2f}{acc}"
        )
    if result.get("record_uid"):
        echo(f"record: {result['record_uid']}")
    return result

def _cmd_lane(args: argparse.Namespace) -> int:
    overrides = lanes.Overrides(
        levels=args.levels,
        runs=args.runs,
        answers=args.answers,
        devices=args.devices,
        ctx=args.ctx,
        sets=list(args.sets or []),
        adds=list(args.adds or []),
        envs=list(args.envs or []),
        plan_file=args.plan_file,
        tag=args.tag or "",
        port=int(args.port or 0),
    )

    port_problem: str | None = None
    if args.port and args.port > 0:
        port = int(args.port)
    else:
        try:
            port = server.find_free_port()
        except RuntimeError as exc:
            port_problem = str(exc)
            port = 18100
    problems = [port_problem] if port_problem else procs.preflight(
        port, min_free_ram_mib=MIN_FREE_RAM_MIB, programs=_preflight_programs()
    )
    if problems:
        for problem in problems:
            print(f"lane {args.lane}: preflight: {problem}", file=sys.stderr)
        if not args.dry_run:
            uid = _record_refused_lane(args.lane, args.tag or "", problems)
            if uid:
                print(f"record: {uid}")
        return 2

    try:
        cfg = lanes.load_lane(args.lane)
        resolved = lanes.resolve_lane(cfg, overrides)
    except lanes.LaneError as exc:
        print(f"lane {args.lane}: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
        print(json.dumps({
            "lane": resolved.lane,
            "binary": resolved.binary,
            "argv": resolved.argv,
            "env_extra": resolved.env_extra,
            "env_diff": runenv.env_diff(os.environ, env),
            "bench": resolved.bench,
            "answers": resolved.answers,
            "expect": resolved.expect,
            "port": port,
            "run_dir_name": f"{_utc_stamp()}-{_safe_tag(args.tag or '')}".rstrip("-"),
        }, ensure_ascii=False, indent=2))
        return 0
    result = run_lane(
        resolved,
        levels=args.levels,
        runs=args.runs,
        answers=args.answers,
        tag=args.tag or "",
        port=port,
        echo=print,
        stop_on_new_events=not args.ignore_events,
    )
    return int(_lane_exit_code(str(result.get("status"))))

def register(subparsers: Any) -> None:
    lane = subparsers.add_parser(
        "lane", help="Run or resolve one lane from configs/lab/lanes/<id>.json."
    )
    lane.add_argument("lane", help="lane id (file name without .json)")
    lane.add_argument("--levels", default=None, help="override bench levels, e.g. 1,3")
    lane.add_argument("--runs", type=int, default=None, help="override bench runs per level")
    lane.add_argument(
        "--answers", dest="answers", action=argparse.BooleanOptionalAction, default=None,
        help="run or skip the record answer checks",
    )
    lane.add_argument("--devices", default=None, help="override -dev (serve plan -Devices)")
    lane.add_argument("--ctx", type=int, default=None, help="override -c (serve plan -Ctx)")
    lane.add_argument(
        "--set", dest="sets", action="append", default=[], metavar="FLAG=VALUE",
        help="replace a server flag value (repeatable)",
    )
    lane.add_argument(
        "--add", dest="adds", action="append", default=[], metavar="ARGS",
        help="append raw server arguments (repeatable)",
    )
    lane.add_argument(
        "--env", dest="envs", action="append", default=[], metavar="K=V",
        help="extra server environment variable (repeatable)",
    )
    lane.add_argument("--tag", default="", help="run directory suffix")
    lane.add_argument("--plan-file", default=None, help="saved serve plan JSON; skips serve.ps1")
    lane.add_argument("--port", type=int, default=0, help="server port (default: free port)")
    lane.add_argument(
        "--ignore-events", action="store_true",
        help="do not stop on new WHEA/Kernel-Power/BugCheck/Display/amdkmdag events",
    )
    lane.add_argument(
        "--dry-run", action="store_true",
        help="preflight and print the resolved lane as JSON; start nothing",
    )
    lane.set_defaults(func=_cmd_lane)

    lanes_parser = subparsers.add_parser(
        "lanes", help="List lanes from configs/lab/lanes.",
    )
    lanes_parser.set_defaults(func=_cmd_lanes)
