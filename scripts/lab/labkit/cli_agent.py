"""`lab agent <lane> --size quick|medium|max`: a coding agent's session on one lane, with real tool calls.

One server and one chat per size: a large first read of repository files, record questions, then tasks where the model
calls the tools itself, with side requests, a cancelled answer, cleared tool results, a pause, a long answer and recall
questions between them (labkit.agent). Every request is streamed and timed at the client: the first word, the finished
tool call, the tool, the wait for the next word. GPU memory is sampled through the run (memwatch.ps1). A watchdog stops
the server gracefully when the first read is projected to take far longer than its threshold, stalls or spills to
shared memory, so a broken build costs minutes.

The lane's optional "agent" block and --config KEY=VALUE override labkit.agent.DEFAULTS.

Exit codes: 0 every threshold met, 1 a threshold missed or a watchdog stop, 2 refused (preflight, lane or config
error), interrupted (fatal server log line, new system event) or an error.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import agent, client, gguf_meta, jsonio, lanes, memwatch, paths, procs, record, runenv, server
from . import argv as argv_mod
from .cli_lane import (_check_expectations, _lane_exit_code, _now_iso, _read_log, _record_name,
                       _resolved_model_path, _safe_tag, _utc_stamp, server_argv)

RUNS_DIR = paths.ROOT / "build_logs" / "lab" / "agent"
MIN_FREE_RAM_MIB = 8192
POLL_S = 2.0
EVENTS_EVERY_S = 60.0


# --------------------------------------------------------------------------- helpers

def _post(port: int, path: str, payload: dict[str, Any], timeout: float = 300.0) -> Any:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(port: int, path: str, timeout: float = 30.0) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _counters(port: int, thinking: bool) -> tuple[Callable[[list[dict[str, Any]]], int], Callable[[str], int]]:
    """Token counters through the server: a chat prompt as the chat endpoint renders it, and a plain text."""

    def count_messages(messages: list[dict[str, Any]]) -> int:
        return len(_chat_tokens(port, messages, thinking))

    def count_text(text: str) -> int:
        return len(_post(port, "/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"])

    return count_messages, count_text


def _chat_tokens(port: int, messages: list[dict[str, Any]], thinking: bool) -> list[int]:
    rendered = _post(port, "/apply-template", {"messages": messages, "tools": agent.TOOLS,
                                               "chat_template_kwargs": {"enable_thinking": thinking}})["prompt"]
    return _post(port, "/tokenize", {"content": rendered, "add_special": True, "parse_special": True},
                 timeout=600.0)["tokens"]


def _slot_ctx(port: int, resolved: lanes.ResolvedLane) -> int:
    """Context of one slot from /props; the -c value when /props has none."""
    try:
        props = _get(port, "/props")
        n = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
        if n > 0:
            return n
    except Exception:
        pass
    value = argv_mod.get(argv_mod.parse(resolved.argv), "-c")
    return int(value) if value else 0


class _LogTail:
    """New text of the server log since the last read, and the last prompt progress seen."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.progress: tuple[int, float] | None = None
        self.changed_at = time.monotonic()

    def skip_to_end(self) -> None:
        try:
            self.offset = self.path.stat().st_size
        except OSError:
            self.offset = 0
        self.progress = None
        self.changed_at = time.monotonic()

    def poll(self) -> tuple[int, float] | None:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
        except OSError:
            return self.progress
        # keep a torn last line for the next read
        cut = data.rfind(b"\n")
        if cut < 0:
            return self.progress
        self.offset += cut + 1
        found = agent.last_progress(data[: cut + 1].decode("utf-8", "replace"))
        if found is not None and found != self.progress:
            self.progress = found
            self.changed_at = time.monotonic()
        return self.progress


class _Stop(RuntimeError):
    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _watched_request(fn: Callable[[], dict[str, Any]], check: Callable[[], tuple[str, str] | None],
                     on_abort: Callable[[], None]) -> dict[str, Any]:
    """Run fn in a worker; poll check() every POLL_S; on (status, reason) call on_abort and raise _Stop."""
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["resp"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    worker = threading.Thread(target=work, name="agent-request", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(POLL_S)
        if not worker.is_alive():
            break
        stop = check()
        if stop is not None:
            on_abort()
            worker.join(60.0)
            raise _Stop(*stop)
    if "error" in box:
        raise box["error"]
    return box["resp"]


# --------------------------------------------------------------------------- memory

def _full_card_mib(resolved: lanes.ResolvedLane, cfg: dict[str, Any]) -> int | None:
    """Dedicated use (MiB) from which a card counts as full: the smallest card of the plan less the margin; None
    without a plan that lists the cards (then every shared growth counts as a spill)."""
    gpus = (resolved.plan or {}).get("gpus") or []
    totals = [int(g["total_mib"]) for g in gpus if isinstance(g, dict) and g.get("total_mib")]
    if not totals:
        return None
    return min(totals) - int(cfg["thresholds"]["spill_near_full_mib"])


def _memory(samples: list[memwatch.Sample], t_loaded: float | None, phases: dict[str, tuple[float, float]],
            full_mib: int | None = None, pinned: int = 0) -> dict[str, Any] | None:
    if not samples:
        return None
    cards = memwatch.card_adapters(samples)
    out: dict[str, Any] = {"samples": len(samples), "cards": {}, "full_card_mib": full_mib}
    spilled = memwatch.spill(samples, t_loaded, full_mib, pinned=pinned) if t_loaded else {}
    loaded = memwatch.at(samples, t_loaded) if t_loaded else {}
    total = memwatch.peaks(samples)
    grow = memwatch.growth(samples, t_loaded) if t_loaded else {}
    for card in cards:
        row: dict[str, Any] = {
            "peak_dedicated_mib": total.get(card, {}).get("dedicated"),
            "peak_shared_mib": total.get(card, {}).get("shared"),
        }
        if card in loaded:
            row["loaded_dedicated_mib"] = loaded[card].dedicated
            row["loaded_shared_mib"] = loaded[card].shared
        if card in grow:
            row["growth_dedicated_mib"] = grow[card]["dedicated"]
            row["growth_shared_mib"] = grow[card]["shared"]
            row["spill_mib"] = spilled.get(card, 0)
        for name, (t0, t1) in phases.items():
            pk = memwatch.peaks(samples, t0, t1).get(card)
            if pk:
                row[f"{name}_peak_dedicated_mib"] = pk["dedicated"]
                row[f"{name}_peak_shared_mib"] = pk["shared"]
        out["cards"][memwatch.short_name(card)] = row
    out["max_shared_growth_mib"] = max((g["shared"] for g in grow.values()), default=0) if t_loaded else None
    out["spill_mib"] = max(spilled.values(), default=0) if t_loaded else None
    ram = [s.dedicated for s in samples if s.adapter == "RAM_available"]
    if ram:
        out["ram_available_min_mib"] = min(ram)
    return out


def _spill_now(mw: memwatch.MemWatch | None, t_loaded: float | None, full_mib: int | None) -> int:
    if mw is None or t_loaded is None:
        return 0
    try:
        return memwatch.max_spill(mw.samples(), t_loaded, full_mib, mw.pinned())
    except Exception:
        return 0


# --------------------------------------------------------------------------- resolution

def _overrides(args: argparse.Namespace, ctx: int | None) -> lanes.Overrides:
    return lanes.Overrides(devices=args.devices, ctx=ctx, sets=list(args.sets or []), adds=list(args.adds or []),
                           envs=list(args.envs or []), plan_file=args.plan_file, tag=args.tag or "")


def resolve(args: argparse.Namespace, size: str) -> tuple[lanes.ResolvedLane, dict[str, Any], dict[str, Any]]:
    """The resolved lane, the agent config and the context facts (model maximum, requested) of one size."""
    cfg_doc = lanes.load_lane(args.lane)
    block = cfg_doc.get("agent")
    if block is not None and not isinstance(block, dict):
        raise agent.ConfigError("the lane's agent must be an object")
    cli: dict[str, Any] = agent.parse_overrides(args.config or [])
    if args.ctx is not None:
        ctx: Any = "max" if str(args.ctx).lower() == "max" else _positive_int(args.ctx)
        cli.setdefault("sizes", {}).setdefault(size, {})["ctx"] = ctx
    cfg = agent.merge_config(block, cli)
    want = agent.size_config(cfg, size)["ctx"]
    facts: dict[str, Any] = {"requested": want}
    resolved = lanes.resolve_lane(cfg_doc, _overrides(args, want if isinstance(want, int) else None))
    model_path = _resolved_model_path(resolved)
    facts["model_path"] = model_path
    try:
        facts["arch"], facts["model_max"] = gguf_meta.context_length(model_path)
    except (OSError, gguf_meta.GGUFError) as exc:
        facts["model_max"] = None
        facts["model_meta_error"] = str(exc)
    if want == "max":
        if not facts.get("model_max"):
            raise agent.ConfigError(f"ctx max: cannot read the model context length ({facts.get('model_meta_error')})")
        resolved = lanes.resolve_lane(cfg_doc, _overrides(args, int(facts["model_max"])))
    pairs = argv_mod.parse(resolved.argv)
    plan_c = argv_mod.get(pairs, "-c")
    facts["plan_ctx"] = int(plan_c) if plan_c else None
    # llama.cpp's default cache type is f16 when the flag is absent
    facts["kv"] = {"k": argv_mod.get(pairs, "-ctk") or "f16", "v": argv_mod.get(pairs, "-ctv") or "f16"}
    facts["spec_type"] = argv_mod.get(pairs, "--spec-type") or "none"
    want_kv = str(cfg["kv"]).strip()
    if want_kv != "any" and (facts["kv"]["k"] != want_kv or facts["kv"]["v"] != want_kv):
        raise agent.ConfigError(f"the plan's KV cache is -ctk {facts['kv']['k']} -ctv {facts['kv']['v']}, the bench "
                                f"expects {want_kv} (pass --config kv=any to run it anyway)")
    if facts.get("model_max") and facts["plan_ctx"] and facts["plan_ctx"] > facts["model_max"]:
        facts["warning"] = f"-c {facts['plan_ctx']} is above the model's context_length {facts['model_max']}"
    return resolved, cfg, facts


def _positive_int(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise agent.ConfigError(f"--ctx must be an int or max, got {value!r}") from exc
    if n <= 0:
        raise agent.ConfigError(f"--ctx must be positive, got {value!r}")
    return n


def make_run_dir(lane: str, tag: str, root: Path | None = None) -> Path:
    """Create build_logs/lab/agent/<lane>/<UTC timestamp>[-tag]/ exclusively."""
    root = root or RUNS_DIR
    suffix = _safe_tag(tag)
    name = f"{_utc_stamp()}-{suffix}" if suffix else _utc_stamp()
    candidate = root / lane / name
    n = 2
    while candidate.exists():
        candidate = root / lane / f"{name}-{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


# --------------------------------------------------------------------------- the chat

class Chat:
    """The conversation of the session: sends requests, runs the tool calls of the model, keeps one row per request."""

    def __init__(self, send: Callable[..., dict[str, Any]], cfg: dict[str, Any], work: agent.Work,
                 count_text: Callable[[str], int], result: dict[str, Any], echo: Callable[[str], None]) -> None:
        self.send, self.cfg, self.work, self.count_text = send, cfg, work, count_text
        self.result, self.echo = result, echo
        self.messages: list[dict[str, Any]] = []
        self.total: int | None = None           # prompt and answer of the last finished request
        self.after: str | None = None           # what happened since the last main request
        self.results: list[tuple[int, int]] = []  # tool results of the work: (message index, tokens before the result)
        self.cleared = 0

    def request(self, task: str, kind: str, role: str, max_tokens: int, messages: list[dict[str, Any]] | None = None,
                tools: bool = True, cancel_after: float | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        resp = self.send(self.messages if messages is None else messages,
                         max_tokens=max_tokens + agent.reasoning_limit(self.cfg), tools=tools,
                         cancel_after=cancel_after)
        row = {"index": len(self.result["requests"]) + 1, "task": task, "task_kind": kind,
               "role": role or ("call" if resp["tool_calls"] else "answer"), "after": self.after if not messages else None,
               **agent.request_row(resp, self.total if messages is None else None),
               "answer": resp["content"], "reasoning_chars": len(resp["reasoning"])}
        self.result["requests"].append(row)
        return resp, row

    def _show(self, row: dict[str, Any], note: str = "") -> None:
        def num(value: Any, fmt: str) -> str:
            return format(value, fmt) if value is not None else "-"
        self.echo(f"{row['index']:>3} {row['task']:<13} {row['role']:<9} ctx {row['prompt_tokens']:>7} new {row['new_tokens']:>6}"
                  f" again {num(row['reread'], 'd'):>5}  first word {num(row['ttft_s'], '6.2f')} s"
                  f" (outside {num(row['outside_s'], '.2f')})  {row['predicted_n']:>4} tokens"
                  f" {num(row['decode_tps'], '6.1f')} t/s" + (f"  after {row['after']}" if row.get("after") else "")
                  + (f"  {note}" if note else ""))

    def assistant(self, resp: dict[str, Any]) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": resp["content"]}
        if self.cfg["keep_reasoning"] and resp["reasoning"]:
            msg["reasoning_content"] = resp["reasoning"]
        if resp["tool_calls"]:
            # the server refuses a history with cut-off arguments; the call is graded as wrong anyway
            msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                "name": c["name"], "arguments": c["arguments"] if agent.parse_arguments(c["arguments"]) is not None else "{}"}}
                for c in resp["tool_calls"]]
        self.messages.append(msg)

    def task(self, task: agent.Task) -> None:
        """One user message: requests until the model answers without a tool call."""
        self.messages.append({"role": "user", "content": task.user})
        pending = list(task.calls)
        for _ in range(len(task.calls) + 3):
            limit = task.answer_tokens
            if pending:
                limit = max(limit, int(self.cfg["call_tokens"]))
                if pending[0].content is not None:
                    limit = self.count_text(pending[0].content) * 5 // 4 + int(self.cfg["call_tokens"])
            resp, row = self.request(task.name, task.kind, "", limit)
            self.after = None
            self.total = row["prompt_tokens"] + row["predicted_n"]
            self.assistant(resp)
            notes = []
            for call in resp["tool_calls"]:
                want = pending.pop(0) if pending else None
                args = agent.parse_arguments(call["arguments"])
                t0 = time.perf_counter()
                content = self.work.toolbox.run(call["name"], args)
                run_s = time.perf_counter() - t0
                problem = agent.grade_call(want, call["name"], args) if want else "a call nobody asked for"
                self.result["tools"].append({"request": row["index"], "task": task.name, "name": call["name"],
                                             "arguments": call["arguments"][:400], "run_s": round(run_s, 4),
                                             "result_chars": len(content), "problem": problem})
                self.results.append((len(self.messages), self.total))
                self.messages.append(agent.result_message(call["id"], content))
                notes.append(f"{call['name']} {'ok' if problem is None else problem}")
            if not resp["tool_calls"]:
                for want in pending:
                    self.result["tools"].append({"request": row["index"], "task": task.name, "name": want.name,
                                                 "arguments": "", "run_s": 0.0, "result_chars": 0,
                                                 "problem": f"{want.name} was not called"})
                    notes.append(f"{want.name} was not called")
                if task.expected:
                    row["expected"] = list(task.expected)
                    row["graded"] = agent.grade_recall(task, resp["content"])
                    notes.append("recall " + "/".join("ok" if g else "MISS" for g in row["graded"]))
                self._show(row, ", ".join(notes))
                return
            self._show(row, ", ".join(notes))

    def side(self, step: agent.Step) -> None:
        """Requests of the same client that are not part of the chat: they take the slot and its cache."""
        for name, text, limit in zip(("title", "subagent"), step.texts, (24, 128)):
            _resp, row = self.request(name, "side", "side", limit, messages=[
                {"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": text}], tools=False)
            self._show(row)
        self.after = "side"

    def cancel(self, step: agent.Step) -> None:
        """The user stops an answer and asks something else: the question and its partial answer leave the chat."""
        _resp, row = self.request("cancelled", "cancel", "cancelled", int(self.cfg["long_answer_tokens"]), messages=[
            *self.messages, {"role": "user", "content": step.texts[0]}], cancel_after=float(self.cfg["cancel_after_s"]))
        self._show(row)
        self.after = "cancel"

    def clear(self) -> None:
        """The agent drops old tool results to save context: the prompt changes from the first of them on."""
        chosen = self.results[: agent.CLEARED_RESULTS]
        for index, _before in chosen:
            self.messages[index] = {**self.messages[index], "content": agent.CLEARED}
        if chosen:
            self.total = chosen[0][1]
            self.cleared = len(chosen)
        self.echo(f"    cleared {len(chosen)} old tool results")
        self.after = "clear"


# --------------------------------------------------------------------------- the run

def run_session(resolved: lanes.ResolvedLane, cfg: dict[str, Any], facts: dict[str, Any], size: str, *, tag: str = "",
                port: int = 0, echo: Callable[[str], None] = print, stop_on_new_events: bool = True,
                docs: list[agent.FileDoc] | None = None, dump_tokens: bool = False) -> dict[str, Any]:
    if not port:
        port = server.find_free_port()
    env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
    model_path = _resolved_model_path(resolved)
    srv_argv = server_argv(resolved, port)
    tag = f"{size}-{tag}" if tag else size
    run_dir = make_run_dir(resolved.lane, tag)
    jsonio.write_json(run_dir / "lane.json", {**resolved.to_dict(), "port": port, "server_argv": srv_argv,
                                              "agent": cfg, "size": size, "ctx": facts})
    result: dict[str, Any] = {
        "lane": resolved.lane, "size": size, "status": "error", "reason": None, "error": None, "started": _now_iso(),
        "finished": None, "wall_s": None, "exit_code": None, "binary": resolved.binary, "model": model_path,
        "server_argv": srv_argv, "env_extra": resolved.env_extra, "env_diff": runenv.env_diff(os.environ, env),
        "ctx": facts, "config": cfg, "run_dir": str(run_dir), "record_uid": None, "load_s": None, "weights_check": None, "session": None,
        "fill": None, "requests": [], "tools": [], "metrics": None, "memory": None, "grown_buffers": None, "checks": [],
        "server_stop": None, "fatal_lines": [], "events_before": [], "events_during": [],
    }
    rec: Any = None
    db: Any = None
    try:
        db = record.open_db()
        rec = db.start("agent", _record_name(resolved.lane, tag), lane=resolved.lane, binary=resolved.binary,
                       model=model_path, argv=srv_argv, env=env, base_env=os.environ, path=run_dir)
        result["record_uid"] = rec.uid
    except Exception as exc:
        echo(f"warning: run record not started: {exc}")
    before = lanes.alert_events(rec.events_before) if rec is not None else []
    result["events_before"] = before
    if before:
        echo("warning: system events since the previous run: " + "; ".join(lanes.format_event(e) for e in before))
    seen_events: list[dict[str, Any]] = []
    last_events_check = [time.monotonic()]

    def events_reason(force: bool = False) -> str | None:
        if rec is None or not stop_on_new_events:
            return None
        if not force and time.monotonic() - last_events_check[0] < EVENTS_EVERY_S:
            return None
        last_events_check[0] = time.monotonic()
        try:
            fresh = lanes.new_alert_events(rec.new_events(), list(before) + seen_events)
        except Exception as exc:
            echo(f"warning: system event query failed: {exc}")
            return None
        if not fresh:
            return None
        seen_events.extend(fresh)
        result["events_during"] = list(seen_events)
        return f"new system event: {lanes.format_event(fresh[0])}"

    full_mib = _full_card_mib(resolved, cfg)
    mw = memwatch.MemWatch(run_dir / "memwatch.csv")
    mw_on = mw.start()
    if not mw_on:
        echo("warning: memwatch did not start; memory is not measured")
    started = time.monotonic()
    log_path = run_dir / "server.log"
    srv = server.Server(srv_argv, env=env, log_path=log_path, port=port, load_timeout=900.0, settle=0.0)
    tail = _LogTail(log_path)
    t_loaded: float | None = None
    phases: dict[str, tuple[float, float]] = {}
    status, reason, error = "error", None, None
    thinking = bool(cfg["thinking"])
    sampling = dict(cfg["sampling"])
    temperature = sampling.pop("temperature")

    def common_stop() -> tuple[str, str] | None:
        fatal = srv.fatal_lines()
        if fatal:
            return "interrupted", f"fatal server log line: {fatal[0]}"
        if srv.proc is not None and srv.proc.poll() is not None:
            return "failed", f"server exited with {srv.proc.poll()}"
        ev = events_reason()
        return ("interrupted", ev) if ev else None

    def abort() -> None:
        echo("watchdog: stopping the server")
        result["server_stop"] = srv.stop(grace=90.0)

    def stream(messages: list[dict[str, Any]], check: Callable[[], tuple[str, str] | None], timeout: float,
               **kw: Any) -> dict[str, Any]:
        tools = kw.pop("tools", True)
        return _watched_request(lambda: client.stream_chat(
            "127.0.0.1", port, messages, tools=agent.TOOLS if tools else None, thinking=thinking,
            seed=int(cfg["seed"]), temperature=temperature, sampling=sampling, timeout=timeout, **kw), check, abort)

    def send(messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        """One request of the work part, under the watchdog of a single request."""
        t0 = time.monotonic()
        limit = float(cfg["watchdog"]["request_timeout_s"])

        def check() -> tuple[str, str] | None:
            stop = common_stop()
            if stop:
                return stop
            spill = _spill_now(mw if mw_on else None, t_loaded, full_mib)
            if spill > int(cfg["watchdog"]["spill_abort_mib"]):
                return "failed", f"watchdog: memory spill {spill} MiB"
            if time.monotonic() - t0 > limit:
                return "failed", f"watchdog: a request took over {limit:.0f} s"
            return None

        return stream(messages, check, limit + 60.0, **kw)

    try:
        if docs is None:
            c = cfg["corpus"]
            docs = agent.git_corpus(str(c["commit"]), list(c["dirs"]), list(c["exts"]), int(c["max_file_bytes"]))
        corpus_chars = sum(len(d.text) for d in docs)
        echo(f"{resolved.lane} {size}: corpus {len(docs)} files, {corpus_chars / 1e6:.2f} M characters at "
             f"{cfg['corpus']['commit'][:12]}")
        srv.start()
        load_t0 = time.monotonic()
        try:
            ready = srv.wait_ready(timeout=900.0)
        except server.ServerFatal as exc:
            raise _Stop("interrupted", f"fatal server log line during load: {exc.line}") from exc
        if not ready:
            srv.load_timeout = 1.0
            raise _Stop("failed", f"server did not become ready (exit code {srv.proc.poll() if srv.proc else None})")
        result["load_s"] = round(time.monotonic() - load_t0, 1)
        result["weights_check"] = agent.weights_check(_read_log(log_path))
        t_loaded = mw.wait_after(time.time()) if mw_on else time.time()
        problems = _check_expectations(resolved, _read_log(log_path))
        if problems:
            raise _Stop("failed", "; ".join(problems))
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)
        n_ctx = _slot_ctx(port, resolved)
        facts["slot_ctx"] = n_ctx

        count_messages, count_text = _counters(port, thinking)
        fit_t0 = time.monotonic()
        sess = agent.fit_session(docs, n_ctx, size, cfg, count_messages, count_text)
        tasks = [s.task for s in sess.work.steps if s.task is not None]
        result["session"] = {
            "fit_s": round(time.monotonic() - fit_t0, 1), "fill_tokens": sess.fill_tokens,
            "fill_messages": len(sess.fill), "fill_sha256": agent.sha256(json.dumps(sess.fill, ensure_ascii=False)),
            "work_tokens": sess.work.need_tokens, "need_tokens": sess.need_tokens, "slot_ctx": n_ctx,
            "corpus_files": len(docs), "corpus_chars": corpus_chars,
        }
        jsonio.write_json(run_dir / "session.json", {
            "fill_paths": [json.loads(m["tool_calls"][0]["function"]["arguments"])["path"]
                           for m in sess.fill if m.get("tool_calls")],
            "tasks": [{"name": t.name, "kind": t.kind, "user": t.user, "answer_tokens": t.answer_tokens,
                       "tokens": t.tokens, "expected": list(t.expected),
                       "calls": [{"name": c.name, "args": dict(c.args)} for c in t.calls]} for t in tasks]})
        echo(f"server ready in {result['load_s']} s, context {n_ctx}; first read {sess.fill_tokens} tokens in "
             f"{len(sess.fill)} messages, {len(tasks)} tasks (built in {result['session']['fit_s']} s)")

        # ---- the first read
        fill_limit = agent.fill_limit_s(sess.fill_tokens, cfg)
        tail.skip_to_end()
        fill_t0, fill_w0 = time.monotonic(), time.time()

        def fill_check() -> tuple[str, str] | None:
            stop = common_stop()
            if stop:
                return stop
            prog = tail.poll()
            why = agent.fill_watchdog(time.monotonic() - fill_t0, prog[1] if prog else None,
                                      time.monotonic() - tail.changed_at,
                                      _spill_now(mw if mw_on else None, t_loaded, full_mib), fill_limit, cfg)
            return ("failed", f"watchdog: {why}") if why else None

        chat = Chat(send, cfg, sess.work, count_text, result, echo)
        chat.messages = list(sess.fill)
        try:
            resp = stream(chat.messages, fill_check, fill_limit + 300.0,
                          max_tokens=int(cfg["records_tokens"]) + agent.reasoning_limit(cfg))
        finally:
            phases["fill"] = (fill_w0, time.time())
        graded = agent.grade_records(resp["content"])
        row = agent.request_row(resp, None)
        result["fill"] = {**row, "answer": resp["content"], "graded": {str(k): v for k, v in graded.items()},
                          "correct": sum(graded.values()), "answer_sha256": agent.sha256(resp["content"])}
        echo(f"first read: {row['prompt_tokens']} tokens, first word after {row['ttft_s']} s ({row['prompt_tps']} t/s), "
             f"records {sum(graded.values())}/{len(graded)}")
        chat.assistant({**resp, "tool_calls": []})
        chat.total = row["prompt_tokens"] + row["predicted_n"]
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)

        # ---- the work
        work_w0 = time.time()
        for step in sess.work.steps:
            stop = common_stop()
            if stop:
                raise _Stop(*stop)
            if step.task is not None:
                chat.task(step.task)
            elif step.kind == "side":
                chat.side(step)
            elif step.kind == "cancel":
                chat.cancel(step)
            elif step.kind == "clear":
                chat.clear()
            elif step.kind == "idle":
                idle = float(agent.size_config(cfg, size)["idle_s"])
                echo(f"    {idle:.0f} s pause")
                time.sleep(idle)
                chat.after = "idle"
        phases["work"] = (work_w0, time.time())
        result["conversation_sha256"] = agent.sha256(json.dumps(chat.messages, ensure_ascii=False))
        if dump_tokens:
            # R176: the token ids of the whole conversation, for offline drafter simulation: an answer is
            # conv[prompt_tokens : prompt_tokens + predicted_n] while no old result was cleared
            conv = _chat_tokens(port, chat.messages, thinking)
            jsonio.write_json(run_dir / "tokens.json", {
                "conv": conv, "fill_tokens": result["fill"]["prompt_tokens"],
                "requests": [{k: r[k] for k in ("index", "task", "role", "prompt_tokens", "predicted_n")}
                             for r in result["requests"]]})
            echo(f"tokens: {len(conv)} conversation tokens -> tokens.json")
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)
        status = "measured"
    except _Stop as exc:
        status, reason, error = exc.status, exc.reason, exc.reason
    except agent.ConfigError as exc:
        status, error = "error", f"session: {exc}"
    except Exception as exc:
        fatal = srv.fatal_lines() if srv.proc is not None else []
        if fatal:
            status, error = "interrupted", f"fatal server log line: {fatal[0]}"
        else:
            status, error = "error", f"agent run failed: {type(exc).__name__}: {exc}"
    finally:
        if srv.proc is not None:
            stop_info = srv.stop(grace=120.0)
            result["server_stop"] = result["server_stop"] or stop_info
            leftover = srv.leftover()
            if leftover:
                result["leftover"] = leftover
        result["fatal_lines"] = srv.fatal_lines() if srv.proc is not None else []
        if mw_on:
            mw.stop()
            result["memory"] = _memory(mw.samples(), t_loaded, phases, full_mib, mw.pinned())
        if (result["server_stop"] or {}).get("graceful"):
            result["grown_buffers"] = agent.grown_buffers(_read_log(log_path))
        result["metrics"] = agent.metrics(result)
        result["checks"] = agent.verdict(result, cfg)
        if status == "measured":
            missed = [c for c in result["checks"] if c["ok"] is False]
            status = "failed" if missed else "ok"
            if missed:
                error = "; ".join(f"{c['check']}: {c['value']} (limit {c['limit']})" for c in missed)
        if result.get("leftover") and status == "ok":
            status, error = "failed", f"server process left over: {result['leftover']}"
        result.update({"status": status, "reason": reason, "error": error, "exit_code": _lane_exit_code(status),
                       "finished": _now_iso(), "wall_s": round(time.monotonic() - started, 1)})
        if rec is not None:
            try:
                rec.finish(status, exit_code=result["exit_code"], result=result)
            except Exception as exc:
                echo(f"warning: run record not finished: {exc}")
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        jsonio.write_json(run_dir / "result.json", result)
        (run_dir / "summary.md").write_text(summary_md(result), encoding="utf-8", newline="\n")
    return result


# --------------------------------------------------------------------------- report

def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def summary_md(result: dict[str, Any]) -> str:
    ctx = result.get("ctx") or {}
    sess = result.get("session") or {}
    m = result.get("metrics") or {}
    lines = [
        f"# agent {result.get('lane')} {result.get('size')}: {result.get('status')}",
        "",
        f"- started {result.get('started')}, wall {result.get('wall_s')} s, load {result.get('load_s')} s",
        f"- weights check: {result.get('weights_check') or 'none'}",
        f"- context: slot {ctx.get('slot_ctx')}, plan -c {ctx.get('plan_ctx')}, model max {ctx.get('model_max')}",
        f"- KV cache: k {(ctx.get('kv') or {}).get('k')}, v {(ctx.get('kv') or {}).get('v')}; "
        f"speculative: {ctx.get('spec_type')}",
        f"- session: first read {sess.get('fill_tokens')} tokens, work up to {sess.get('work_tokens')}",
    ]
    if result.get("error"):
        lines.append(f"- error: {result['error']}")
    lines += ["", "| check | ok | value | limit |", "| --- | --- | --- | --- |"]
    for c in result.get("checks") or []:
        ok = {True: "yes", False: "NO", None: "-"}[c.get("ok")]
        lines.append(f"| {c['check']} | {ok} | {_fmt(c.get('value'))} | {c.get('limit')} |")
    lines += ["", "| metric | value |", "| --- | ---: |"]
    for name, key in (
            ("first read, tokens", "fill_tokens"), ("first read, s to the first word", "fill_s"),
            ("first read, t/s", "fill_tps"),
            ("first word of a turn, median s", "first_word_median_s"), ("first word of a turn, worst s", "first_word_worst_s"),
            ("worst at", "first_word_worst_at"), ("of it outside the server's timings, median s", "outside_median_s"),
            ("tool call written, median s", "tool_call_median_s"),
            ("question, call, tool, first word of the answer: median s", "tool_round_median_s"),
            ("slowest tool, s", "tool_run_worst_s"), ("tool calls as asked", "tools_ok"), ("tool calls", "tools"),
            ("writing, short answers t/s", "decode_short_tps"), ("writing, long answer t/s", "decode_long_tps"),
            ("writing a file back, t/s", "decode_edit_tps"), ("longest pause while writing, s", "max_gap_s"),
            ("prompt tokens read again", "reread_tokens"), ("requests", "requests"),
            ("work after the first read, s", "work_s")):
        lines.append(f"| {name} | {_fmt(m.get(key))} |")
    rows = result.get("requests") or []
    if rows:
        lines += ["", "| # | task | request | after | context | new | again | first word s | server s | wall s | tokens | "
                      "t/s | drafts | notes |",
                  "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        tools = result.get("tools") or []
        for r in rows:
            notes = [f"{t['name']}: {t['problem'] or 'ok'}" for t in tools if t["request"] == r["index"]]
            if r.get("expected"):
                notes.append("recall " + "/".join("ok" if g else "miss" for g in r.get("graded") or []))
            drafts = f"{r.get('draft_n_accepted', 0)}/{r['draft_n']}" if r.get("draft_n") else "-"
            lines.append(f"| {r['index']} | {r['task']} | {r['role']} | {r.get('after') or ''} | {r['prompt_tokens']} | "
                         f"{r['new_tokens']} | {_fmt(r['reread'])} | {_fmt(r['ttft_s'])} | {_fmt(r['prompt_s'])} | "
                         f"{_fmt(r['wall_s'])} | {r['predicted_n']} | {_fmt(r['decode_tps'])} | {drafts} | {'; '.join(notes)} |")
    mem = result.get("memory") or {}
    if mem.get("cards"):
        lines += ["", f"Spill: shared growth on a card that reached {_fmt(mem.get('full_card_mib'))} MiB dedicated "
                      "(below that it is pinned host memory).",
                  "", "| card | loaded MiB | peak MiB | shared at load | shared peak | shared growth | spill |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, row in mem["cards"].items():
            lines.append(f"| {name} | {_fmt(row.get('loaded_dedicated_mib'))} | {_fmt(row.get('peak_dedicated_mib'))} | "
                         f"{_fmt(row.get('loaded_shared_mib'))} | {_fmt(row.get('peak_shared_mib'))} | "
                         f"{_fmt(row.get('growth_shared_mib'))} | {_fmt(row.get('spill_mib'))} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- command

def _run_size(args: argparse.Namespace, size: str) -> int:
    try:
        resolved, cfg, facts = resolve(args, size)
    except (lanes.LaneError, agent.ConfigError) as exc:
        print(f"agent {args.lane}: {exc}", file=sys.stderr)
        return 2
    if facts.get("warning"):
        print(f"warning: {facts['warning']}", file=sys.stderr)
    port = int(args.port or 0)
    if port <= 0:
        try:
            port = server.find_free_port()
        except RuntimeError as exc:
            print(f"agent {args.lane}: {exc}", file=sys.stderr)
            return 2
    problems = procs.preflight(port, min_free_ram_mib=MIN_FREE_RAM_MIB, programs=procs.GPU_PROGRAMS)
    if args.dry_run:
        print(json.dumps({"lane": resolved.lane, "size": size, "binary": resolved.binary, "argv": resolved.argv,
                          "env_extra": resolved.env_extra, "ctx": facts, "agent": cfg, "port": port,
                          "preflight": problems}, ensure_ascii=False, indent=2))
        return 0
    if problems:
        for problem in problems:
            print(f"agent {args.lane}: preflight: {problem}", file=sys.stderr)
        return 2
    result = run_session(resolved, cfg, facts, size, tag=args.tag or "", port=port, echo=functools.partial(print, flush=True),
                         stop_on_new_events=not args.ignore_events, dump_tokens=bool(args.dump_tokens))
    print(summary_md(result))
    print(f"run dir: {result['run_dir']}")
    if result.get("record_uid"):
        print(f"record: {result['record_uid']}")
    return int(result["exit_code"])


def _cmd_agent(args: argparse.Namespace) -> int:
    sizes = [s.strip() for s in str(args.size).split(",") if s.strip()]
    unknown = [s for s in sizes if s not in agent.SIZES]
    if unknown or not sizes:
        print(f"agent {args.lane}: --size takes {', '.join(agent.SIZES)}, got {args.size!r}", file=sys.stderr)
        return 2
    code = 0
    for size in sizes:
        rc = _run_size(args, size)
        code = max(code, rc)
        if rc == 2:
            break
    return code


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "agent", help="Agent session bench: tool calls, side requests and the waits between turns, on one lane.")
    p.add_argument("lane", help="lane id (configs/lab/lanes/<id>.json; its optional agent block configures the run)")
    p.add_argument("--size", default="quick", help="quick (default), medium, max, or several: medium,max")
    p.add_argument("--ctx", default=None, help="context of the run instead of the size's: an int or max")
    p.add_argument("--config", action="append", default=[], metavar="KEY=VALUE",
                   help="override an agent setting, e.g. thresholds.decode_tps=30 (repeatable, JSON values)")
    p.add_argument("--devices", default=None, help="override -dev (serve plan -Devices)")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="FLAG=VALUE",
                   help="replace a server flag value (repeatable)")
    p.add_argument("--add", dest="adds", action="append", default=[], metavar="ARGS",
                   help="append raw server arguments (repeatable)")
    p.add_argument("--env", dest="envs", action="append", default=[], metavar="K=V",
                   help="extra server environment variable (repeatable)")
    p.add_argument("--plan-file", default=None, help="saved serve plan JSON; skips serve.ps1")
    p.add_argument("--tag", default="", help="run directory suffix")
    p.add_argument("--port", type=int, default=0, help="server port (default: free port)")
    p.add_argument("--ignore-events", action="store_true",
                   help="do not stop on new WHEA/Kernel-Power/BugCheck/Display/amdkmdag events")
    p.add_argument("--dump-tokens", action="store_true",
                   help="save the conversation's token ids and the request positions to tokens.json (drafter simulation)")
    p.add_argument("--dry-run", action="store_true", help="resolve and print the lane and config; start nothing")
    p.set_defaults(func=_cmd_agent)
