"""`lab ext <tool> <lane>`: a benchmark of another project against our own server (R193).

The lane gives the server (`serve` plan, model, cards). The tool is started unchanged from its own environment under
build_logs/r193-external/venv and talks to the server over the OpenAI API. Kept per run: the server log, the tool's output and its
original report, the memory of the cards, a short summary with the draft acceptance and the speeds from the server log, and a run
record. `--args="..."` goes to the tool. Only our server is started, never another engine.

Exit codes: 0 ok, 1 the tool or the server failed, 2 refused, interrupted or an error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import argv as argv_mod
from . import jsonio, lanes, memwatch, paths, procs, record, runenv, server
from .cli_lane import (MIN_FREE_RAM_MIB, _check_expectations, _lane_exit_code, _now_iso, _read_log, _record_name,
                       _resolved_model_path, _safe_tag, _utc_stamp, server_argv)

RUNS_DIR = paths.ROOT / "build_logs" / "lab" / "ext"
TOOLS_DIR = paths.ROOT / "build_logs" / "r193-external"
POLL_S = 2.0
EVENTS_EVERY_S = 60.0
SPILL_NEAR_FULL_MIB = 1024  # as in the agent bench: a card within this of its size counts as full
SPILL_ABORT_MIB = 1024

ACCEPT_RE = re.compile(r"draft acceptance rate = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)")
EVAL_RE = re.compile(r"(prompt eval|(?<!prompt )eval) time =\s*([\d.]+) ms /\s*(\d+) tokens")


@dataclass
class Call:
    """What a tool gets to know about the run."""
    url: str        # http://127.0.0.1:PORT
    alias: str      # model name in the requests
    ctx: int
    out: Path       # directory for the tool's own report


def _betterbench(c: Call) -> list[str]:
    return ["-c", "from betterbench.cli import main; raise SystemExit(main())", "run", "--endpoint", f"{c.url}/v1", "--model", c.alias, "--max-model-len", str(c.ctx),
            "--no-update-check", "--out", str(c.out / "results.json")]


def _llama_benchy(c: Call) -> list[str]:
    return ["-m", "llama_benchy", "--base-url", f"{c.url}/v1", "--model", c.alias, "--save-result", str(c.out / "results.json"),
            "--format", "json"]


def _speedbench(c: Call) -> list[str]:
    return ["-m", "speedbench", "run", "--url", f"{c.url}/v1", "--model", c.alias, "--out", str(c.out / "run")]


def _strata_prompts(c: Call) -> list[str]:
    return [str(Path(__file__).with_name("ext_strata.py")), "--source", str(TOOLS_DIR / "src" / "strata" / "terminal"),
            "--url", c.url, "--model", c.alias, "--out", str(c.out)]


def _repeat(c: Call) -> list[str]:
    return [str(Path(__file__).with_name("ext_repeat.py")), "--url", c.url]


# tool -> the arguments the runner has to give; everything that shapes the measurement comes with --args
TOOLS: dict[str, Callable[[Call], list[str]]] = {
    "betterbench": _betterbench,
    "llama-benchy": _llama_benchy,
    "speedbench": _speedbench,
    "strata-prompts": _strata_prompts,
    "repeat": _repeat,
}
NO_VENV = {"strata-prompts", "repeat"}  # standard library only: runs with the interpreter of the lab
SERVER_SETS = {"repeat": ["--cache-ram=4096"]}  # what a tool needs of the server; the lanes turn the prompt cache off


def tool_python(tool: str) -> Path:
    if tool in NO_VENV:
        return Path(sys.executable)
    base = TOOLS_DIR / "venv" / tool
    return base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def tool_env(base: dict[str, str]) -> dict[str, str]:
    """The tool's environment: no API keys, no version checks, UTF-8, caches inside the ignored directory."""
    env = {k: v for k, v in base.items() if not re.search(r"(API_KEY|_TOKEN|SECRET|PASSWORD)$", k, re.I)}
    env.update({"PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "NO_PROXY": "127.0.0.1,localhost",
                "BETTERBENCH_NO_UPDATE_CHECK": "1", "BETTERBENCH_HOME": str(TOOLS_DIR / "cache" / "betterbench"),
                "SPEEDBENCH_CACHE_DIR": str(TOOLS_DIR / "cache" / "speedbench"),
                "HF_HOME": str(TOOLS_DIR / "cache" / "huggingface"), "HF_HUB_DISABLE_TELEMETRY": "1"})
    return env


def server_totals(log_text: str) -> dict[str, Any]:
    """Sums over all requests of a server log: tokens and speeds as the server measured them, drafts."""
    sums = {"prompt eval": [0.0, 0], "eval": [0.0, 0]}
    requests = 0
    for kind, ms, n in EVAL_RE.findall(log_text):
        sums[kind][0] += float(ms)
        sums[kind][1] += int(n)
        requests += kind == "eval"
    drafts = ACCEPT_RE.findall(log_text)
    accepted, drafted = sum(int(a) for a, _ in drafts), sum(int(b) for _, b in drafts)

    def rate(kind: str) -> float | None:
        ms, n = sums[kind]
        return round(n / ms * 1000.0, 1) if ms > 0 else None

    return {
        "requests": requests,
        "prompt_tokens": sums["prompt eval"][1], "prompt_tps": rate("prompt eval"),
        "answer_tokens": sums["eval"][1], "answer_tps": rate("eval"),
        "drafted": drafted, "accepted": accepted, "acceptance": round(accepted / drafted, 3) if drafted else None,
    }


def _make_run_dir(tool: str, lane: str, tag: str) -> Path:
    base = RUNS_DIR / tool / lane
    name = "-".join(p for p in (_utc_stamp(), _safe_tag(tag)) if p)
    path, n = base / name, 2
    while path.exists():
        path, n = base / f"{name}-{n}", n + 1
    (path / "report").mkdir(parents=True)
    return path


def _full_card_mib(resolved: lanes.ResolvedLane) -> int | None:
    totals = [int(g["total_mib"]) for g in (resolved.plan or {}).get("gpus") or [] if isinstance(g, dict) and g.get("total_mib")]
    return min(totals) - SPILL_NEAR_FULL_MIB if totals else None


def _kill_tree(proc: subprocess.Popen[Any]) -> None:
    """The tool only sends HTTP requests: it may be ended at once, the server is always stopped gracefully."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()


def summary_md(r: dict[str, Any]) -> str:
    s, mem = r.get("server") or {}, r.get("memory") or {}
    lines = [f"# ext {r['tool']} {r['lane']}: {r['status']}", "",
             f"- started {r['started']}, wall {r['wall_s']} s, tool {r.get('tool_s')} s",
             f"- model: {Path(r['model']).name}, server: `{' '.join(r['argv'])}`",
             f"- tool arguments: `{' '.join(r['tool_args']) or '(its defaults)'}`"]
    if r.get("error"):
        lines.append(f"- error: {r['error']}")
    lines += ["", "| from the server log | value |", "| --- | ---: |"]
    lines += [f"| {k.replace('_', ' ')} | {'-' if v is None else v} |" for k, v in s.items()]
    for card, peak in (mem.get("peak_mib") or {}).items():
        lines.append(f"| peak of card {card}, MiB | {peak} |")
    lines.append(f"| memory spill, MiB | {'-' if mem.get('spill_mib') is None else mem['spill_mib']} |")
    return "\n".join(lines) + "\n"


def run_ext(tool: str, resolved: lanes.ResolvedLane, tool_args: list[str], *, tag: str, port: int, timeout_s: float,
            stop_on_new_events: bool = True, echo: Callable[[str], None] = print) -> dict[str, Any]:
    pairs = argv_mod.parse(resolved.argv)
    ctx = int(argv_mod.get(pairs, "-c") or 0)
    model = _resolved_model_path(resolved)
    alias = argv_mod.get(pairs, "--alias") or resolved.lane
    if not argv_mod.has(pairs, "--alias"):
        resolved.argv = [*resolved.argv, "--alias", alias]
    env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
    srv_argv = server_argv(resolved, port)
    run_dir = _make_run_dir(tool, resolved.lane, tag)
    log_path = run_dir / "server.log"
    call = Call(f"http://127.0.0.1:{port}", alias, ctx, run_dir / "report")
    command = [str(tool_python(tool)), *TOOLS[tool](call), *tool_args]
    result: dict[str, Any] = {
        "tool": tool, "lane": resolved.lane, "status": "error", "started": _now_iso(), "model": model, "argv": resolved.argv,
        "server_argv": srv_argv, "env_extra": resolved.env_extra, "tool_args": tool_args, "command": command, "ctx": ctx,
        "run_dir": str(run_dir), "error": None, "events_during": [],
    }
    jsonio.write_json(run_dir / "lane.json", {**resolved.to_dict(), "server_argv": srv_argv, "command": command})

    db: Any = None
    rec: Any = None
    before: list[dict[str, Any]] = []
    try:
        db = record.open_db()
        rec = db.start("ext", f"{tool}-{_record_name(resolved.lane, tag)}", lane=resolved.lane, binary=resolved.binary,
                       model=model, argv=srv_argv, env=env, base_env=os.environ, path=run_dir)
        result["record_uid"] = rec.uid
        before = lanes.alert_events(rec.events_before)
    except Exception as exc:
        echo(f"warning: run record not started: {exc}")

    def new_event() -> str | None:
        if rec is None or not stop_on_new_events:
            return None
        try:
            fresh = lanes.new_alert_events(rec.new_events(), before)
        except Exception as exc:
            echo(f"warning: system event query failed: {exc}")
            return None
        result["events_during"] = fresh
        return f"new system event: {lanes.format_event(fresh[0])}" if fresh else None

    full_mib = _full_card_mib(resolved)
    mw = memwatch.MemWatch(run_dir / "memwatch.csv")
    mw_on = mw.start()
    srv = server.Server(srv_argv, env=env, log_path=log_path, port=port, load_timeout=900.0, settle=0.0)
    t_loaded: float | None = None
    started = time.monotonic()
    proc: subprocess.Popen[Any] | None = None
    status, error = "error", None
    try:
        srv.start()
        try:
            ready = srv.wait_ready(timeout=900.0)
        except server.ServerFatal:
            ready = False
        problems = _check_expectations(resolved, _read_log(log_path)) if ready else []
        if not ready:
            srv.load_timeout = 1.0
            fatal = srv.fatal_lines()
            status, error = "failed", f"server did not become ready: {fatal[0] if fatal else 'see server.log'}"
        elif problems:
            status, error = "failed", "; ".join(problems)
        else:
            t_loaded = mw.wait_after(time.time()) if mw_on else time.time()
            echo(f"{tool} on {resolved.lane}: {' '.join(command[1:])}")
            tool_t0 = time.monotonic()
            next_events = tool_t0 + EVENTS_EVERY_S
            with open(run_dir / "tool.log", "wb") as out:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        cwd=str(run_dir / "report"), env=tool_env(dict(os.environ)))
                while proc.poll() is None:
                    try:
                        proc.wait(POLL_S)
                    except subprocess.TimeoutExpired:
                        pass
                    fatal = srv.fatal_lines()
                    spill = memwatch.max_spill(mw.samples(), t_loaded, full_mib, mw.pinned()) if mw_on else 0
                    if fatal:
                        status, error = "interrupted", f"fatal server log line: {fatal[0]}"
                    elif srv.proc is not None and srv.proc.poll() is not None:
                        status, error = "failed", f"server exited with {srv.proc.poll()}"
                    elif spill > SPILL_ABORT_MIB:
                        status, error = "failed", f"memory spill {spill} MiB"
                    elif time.monotonic() - tool_t0 > timeout_s:
                        status, error = "failed", f"the tool took over {timeout_s:.0f} s"
                    elif time.monotonic() > next_events:
                        next_events = time.monotonic() + EVENTS_EVERY_S
                        event = new_event()
                        if event:
                            status, error = "interrupted", event
                    if error:
                        break
                _kill_tree(proc)
            result["tool_s"] = round(time.monotonic() - tool_t0, 1)
            result["tool_exit"] = proc.returncode
            if not error:
                status = "ok" if proc.returncode == 0 else "failed"
                error = None if status == "ok" else f"{tool} exited with {proc.returncode}, see tool.log"
    except KeyboardInterrupt:
        status, error = "interrupted", "stopped by the user"
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            _kill_tree(proc)
        if srv.proc is not None:
            result["server_stop"] = srv.stop(grace=120.0)
            leftover = srv.leftover()
            if leftover and status == "ok":
                status, error = "failed", f"server process left over: {leftover}"
        if mw_on:
            mw.stop()
            samples = mw.samples()
            peaks = memwatch.peaks(samples)
            result["memory"] = {
                "peak_mib": {memwatch.short_name(c): peaks[c]["dedicated"] for c in memwatch.card_adapters(samples) if c in peaks},
                "spill_mib": memwatch.max_spill(samples, t_loaded, full_mib, mw.pinned()) if t_loaded else None}
        result["server"] = server_totals(_read_log(log_path))
        result.update({"status": status, "error": error, "exit_code": _lane_exit_code(status), "finished": _now_iso(),
                       "wall_s": round(time.monotonic() - started, 1)})
        if rec is not None:
            try:
                rec.finish(status, exit_code=result["exit_code"], result=result)
            except Exception as exc:
                echo(f"warning: run record not finished: {exc}")
        if db is not None:
            db.close()
        jsonio.write_json(run_dir / "result.json", result)
        (run_dir / "summary.md").write_text(summary_md(result), encoding="utf-8", newline="\n")
    return result


def _cmd_ext(args: argparse.Namespace) -> int:
    tool_args = shlex.split(args.args)
    if not tool_python(args.tool).is_file():
        print(f"ext: {args.tool} is not installed ({tool_python(args.tool)})", file=sys.stderr)
        return 2
    try:
        port = server.find_free_port()
        problems = procs.preflight(port, min_free_ram_mib=MIN_FREE_RAM_MIB, programs=procs.GPU_PROGRAMS)
        if problems:
            print("ext: preflight: " + "; ".join(problems), file=sys.stderr)
            return 2
        resolved = lanes.resolve_lane(lanes.load_lane(args.lane), lanes.Overrides(
            devices=args.devices, ctx=args.ctx, sets=[*SERVER_SETS.get(args.tool, []), *args.sets], adds=list(args.adds), envs=list(args.envs),
            plan_file=args.plan_file, tag=args.tag))
    except (lanes.LaneError, RuntimeError) as exc:
        print(f"ext {args.lane}: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        call = Call(f"http://127.0.0.1:{port}", resolved.lane, 0, Path("REPORT"))
        print(json.dumps({"argv": resolved.argv, "env_extra": resolved.env_extra, "tool": [*TOOLS[args.tool](call), *tool_args]},
                         ensure_ascii=False, indent=2))
        return 0
    result = run_ext(args.tool, resolved, tool_args, tag=args.tag, port=port, timeout_s=args.timeout * 60.0,
                     stop_on_new_events=not args.ignore_events)
    print(summary_md(result))
    if args.tool == "repeat":
        print(_read_log(Path(result["run_dir"]) / "tool.log"))
    print(f"run: {result['run_dir']}")
    return int(result["exit_code"])


def register(subparsers: Any) -> None:
    p = subparsers.add_parser("ext", help="Run another project's benchmark against our server (R193).")
    p.add_argument("tool", choices=sorted(TOOLS))
    p.add_argument("lane", help="lane id that gives the server")
    p.add_argument("--devices", default=None, help="override -dev (serve plan -Devices)")
    p.add_argument("--ctx", type=int, default=None, help="override -c (serve plan -Ctx)")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="FLAG=VALUE", help="replace a server flag value")
    p.add_argument("--add", dest="adds", action="append", default=[], metavar="ARGS", help="append raw server arguments")
    p.add_argument("--env", dest="envs", action="append", default=[], metavar="K=V", help="extra server environment variable")
    p.add_argument("--plan-file", default=None, help="saved serve plan JSON; skips serve.ps1")
    p.add_argument("--timeout", type=float, default=30.0, help="limit for the tool in minutes (default 30)")
    p.add_argument("--tag", default="", help="run directory suffix")
    p.add_argument("--ignore-events", action="store_true", help="do not stop on new system events")
    p.add_argument("--dry-run", action="store_true", help="print the server and tool commands; start nothing")
    p.add_argument("--args", default="", help='the tool\'s own arguments, e.g. --args="--quick --decode" (paths with /)')
    p.set_defaults(func=_cmd_ext)
