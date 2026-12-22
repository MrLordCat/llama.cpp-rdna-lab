"""`lab longctx <lane>`: the agent session bench at a long context (475K or the model's maximum).

One server, one session: a fill of about ctx - reserve tokens of repository files (one request, measured), the
record questions, then work turns that add a tool result each and reuse the cached prefix, with recall questions
mid-session and at the end. GPU memory is sampled through the run (memwatch.ps1). A watchdog stops the server
gracefully when the fill is projected to take far longer than its threshold, stalls or spills to shared memory,
so a broken build costs minutes, not the 20+ minutes of the R176 incident.

The lane's optional "longctx" block and --config KEY=VALUE override labkit.longctx.DEFAULTS.

Exit codes: 0 every threshold met, 1 a threshold missed or a watchdog stop, 2 refused (preflight, lane or config
error), interrupted (fatal server log line, new system event) or an error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import argv as argv_mod
from . import client, gguf_meta, jsonio, lanes, longctx, memwatch, paths, procs, record, runenv, server
from .cli_lane import (_check_expectations, _lane_exit_code, _now_iso, _read_log, _record_name,
                       _resolved_model_path, _safe_tag, _utc_stamp, server_argv)

RUNS_DIR = paths.ROOT / "build_logs" / "lab" / "longctx"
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


def _counters(port: int, thinking: bool) -> tuple[Callable[[list[dict[str, str]]], int], Callable[[str], int]]:
    """Token counters through the server: a chat prompt as the chat endpoint renders it, and a plain text."""

    def count_messages(messages: list[dict[str, str]]) -> int:
        rendered = _post(port, "/apply-template", {"messages": messages,
                                                   "chat_template_kwargs": {"enable_thinking": thinking}})["prompt"]
        return len(_post(port, "/tokenize", {"content": rendered, "add_special": True, "parse_special": True})["tokens"])

    def count_text(text: str) -> int:
        return len(_post(port, "/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"])

    return count_messages, count_text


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
        found = longctx.last_progress(data[: cut + 1].decode("utf-8", "replace"))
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

    worker = threading.Thread(target=work, name="longctx-request", daemon=True)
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
            full_mib: int | None = None) -> dict[str, Any] | None:
    if not samples:
        return None
    cards = memwatch.card_adapters(samples)
    out: dict[str, Any] = {"samples": len(samples), "cards": {}, "full_card_mib": full_mib}
    spilled = memwatch.spill(samples, t_loaded, full_mib) if t_loaded else {}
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
        return memwatch.max_spill(mw.samples(), t_loaded, full_mib)
    except Exception:
        return 0


# --------------------------------------------------------------------------- resolution

def _overrides(args: argparse.Namespace, ctx: int | None) -> lanes.Overrides:
    return lanes.Overrides(devices=args.devices, ctx=ctx, sets=list(args.sets or []), adds=list(args.adds or []),
                           envs=list(args.envs or []), plan_file=args.plan_file, tag=args.tag or "")


def resolve(args: argparse.Namespace) -> tuple[lanes.ResolvedLane, dict[str, Any], dict[str, Any]]:
    """The resolved lane, the longctx config and the context facts (model maximum, requested, source)."""
    cfg_doc = lanes.load_lane(args.lane)
    block = cfg_doc.get("longctx")
    if block is not None and not isinstance(block, dict):
        raise longctx.ConfigError("the lane's longctx must be an object")
    cli: dict[str, Any] = longctx.parse_overrides(args.config or [])
    if args.turns is not None:
        cli.setdefault("turns", {})["count"] = int(args.turns)
    if args.ctx is not None:
        cli["ctx"] = "max" if str(args.ctx).lower() == "max" else _positive_int(args.ctx)
    cfg = longctx.merge_config(block, cli)
    want = cfg["ctx"]
    resolved = lanes.resolve_lane(cfg_doc, _overrides(args, want if isinstance(want, int) else None))
    model_path = _resolved_model_path(resolved)
    facts: dict[str, Any] = {"requested": want, "model_path": model_path}
    try:
        arch, n_train = gguf_meta.context_length(model_path)
        facts["arch"] = arch
        facts["model_max"] = n_train
    except (OSError, gguf_meta.GGUFError) as exc:
        facts["model_max"] = None
        facts["model_meta_error"] = str(exc)
    if want == "max":
        if not facts.get("model_max"):
            raise longctx.ConfigError(f"--ctx max: cannot read the model context length "
                                      f"({facts.get('model_meta_error')})")
        resolved = lanes.resolve_lane(cfg_doc, _overrides(args, int(facts["model_max"])))
    pairs = argv_mod.parse(resolved.argv)
    plan_c = argv_mod.get(pairs, "-c")
    facts["plan_ctx"] = int(plan_c) if plan_c else None
    # llama.cpp's default cache type is f16 when the flag is absent
    facts["kv"] = {"k": argv_mod.get(pairs, "-ctk") or "f16", "v": argv_mod.get(pairs, "-ctv") or "f16"}
    facts["spec_type"] = argv_mod.get(pairs, "--spec-type") or "none"
    want_kv = str(cfg["kv"]).strip()
    if want_kv != "any" and (facts["kv"]["k"] != want_kv or facts["kv"]["v"] != want_kv):
        raise longctx.ConfigError(f"the plan's KV cache is -ctk {facts['kv']['k']} -ctv {facts['kv']['v']}, the bench "
                                  f"expects {want_kv} (pass --config kv=any to run it anyway)")
    if facts.get("model_max") and facts["plan_ctx"] and facts["plan_ctx"] > facts["model_max"]:
        facts["warning"] = f"-c {facts['plan_ctx']} is above the model's context_length {facts['model_max']}"
    return resolved, cfg, facts


def _positive_int(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise longctx.ConfigError(f"--ctx must be an int or max, got {value!r}") from exc
    if n <= 0:
        raise longctx.ConfigError(f"--ctx must be positive, got {value!r}")
    return n


def make_run_dir(lane: str, tag: str, root: Path | None = None) -> Path:
    """Create build_logs/lab/longctx/<lane>/<UTC timestamp>[-tag]/ exclusively."""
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


# --------------------------------------------------------------------------- the run

def run_session(resolved: lanes.ResolvedLane, cfg: dict[str, Any], facts: dict[str, Any], *, tag: str = "",
                port: int = 0, echo: Callable[[str], None] = print, stop_on_new_events: bool = True,
                docs: list[longctx.FileDoc] | None = None, dump_tokens: bool = False) -> dict[str, Any]:
    if not port:
        port = server.find_free_port()
    env = runenv.runtime_env(resolved.binary, extra=resolved.env_extra)
    model_path = _resolved_model_path(resolved)
    srv_argv = server_argv(resolved, port)
    run_dir = make_run_dir(resolved.lane, tag)
    jsonio.write_json(run_dir / "lane.json", {**resolved.to_dict(), "port": port, "server_argv": srv_argv,
                                              "longctx": cfg, "ctx": facts})
    result: dict[str, Any] = {
        "lane": resolved.lane, "status": "error", "reason": None, "error": None, "started": _now_iso(),
        "finished": None, "wall_s": None, "exit_code": None, "binary": resolved.binary, "model": model_path,
        "server_argv": srv_argv, "env_extra": resolved.env_extra, "env_diff": runenv.env_diff(os.environ, env),
        "ctx": facts, "config": cfg, "run_dir": str(run_dir), "record_uid": None, "load_s": None, "session": None,
        "fill": None, "turns": [], "memory": None, "checks": [], "server_stop": None, "fatal_lines": [],
        "events_before": [], "events_during": [],
    }
    rec: Any = None
    db: Any = None
    try:
        db = record.open_db()
        rec = db.start("longctx", _record_name(resolved.lane, tag), lane=resolved.lane, binary=resolved.binary,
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
    srv = server.Server(srv_argv, env=env, log_path=run_dir / "server.log", port=port, load_timeout=900.0,
                        settle=0.0)
    tail = _LogTail(run_dir / "server.log")
    t_loaded: float | None = None
    phases: dict[str, tuple[float, float]] = {}
    status, reason, error = "error", None, None
    th = cfg["thresholds"]

    def common_stop() -> tuple[str, str] | None:
        fatal = srv.fatal_lines()
        if fatal:
            return "interrupted", f"fatal server log line: {fatal[0]}"
        if srv.proc is not None and srv.proc.poll() is not None:
            return "failed", f"server exited with {srv.proc.poll()}"
        ev = events_reason()
        if ev:
            return "interrupted", ev
        return None

    def abort() -> None:
        echo("watchdog: stopping the server")
        result["server_stop"] = srv.stop(grace=90.0)

    try:
        if docs is None:
            c = cfg["corpus"]
            docs = longctx.git_corpus(str(c["commit"]), list(c["dirs"]), list(c["exts"]), int(c["max_file_bytes"]))
        corpus_chars = sum(len(d.text) for d in docs)
        echo(f"corpus: {len(docs)} files, {corpus_chars / 1e6:.2f} M characters at {cfg['corpus']['commit'][:12]}")
        srv.start()
        load_t0 = time.monotonic()
        try:
            ready = srv.wait_ready(timeout=900.0)
        except server.ServerFatal as exc:
            raise _Stop("interrupted", f"fatal server log line during load: {exc.line}") from exc
        if not ready:
            srv.load_timeout = 1.0
            raise _Stop("failed", f"server did not become ready (exit code {srv.proc.poll() if srv.proc else None})")
        t_loaded = time.time()
        result["load_s"] = round(time.monotonic() - load_t0, 1)
        problems = _check_expectations(resolved, _read_log(run_dir / "server.log"))
        if problems:
            raise _Stop("failed", "; ".join(problems))
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)
        n_ctx = _slot_ctx(port, resolved)
        facts["slot_ctx"] = n_ctx
        echo(f"server ready in {result['load_s']} s; slot context {n_ctx}")

        count_messages, count_text = _counters(port, bool(cfg["thinking"]))
        fit_t0 = time.monotonic()
        sess = longctx.fit_session(docs, n_ctx, cfg, count_messages, count_text)
        result["session"] = {
            "fit_s": round(time.monotonic() - fit_t0, 1), "fill_tokens": sess.fill_tokens,
            "fill_messages": len(sess.fill), "fill_sha256": longctx.sha256(json.dumps(sess.fill, ensure_ascii=False)),
            "turn_tokens": sess.turn_tokens, "need_tokens": sess.need_tokens, "slot_ctx": n_ctx,
            "corpus_files": len(docs), "corpus_chars": corpus_chars,
        }
        jsonio.write_json(run_dir / "session.json", {
            "fill_paths": [m["content"][len("read_file: "):] for m in sess.fill
                           if m["role"] == "assistant" and m["content"].startswith("read_file: ")],
            "turns": [{"index": t.index, "kind": t.kind, "max_tokens": t.max_tokens, "ignore_eos": t.ignore_eos,
                       "expected": list(t.expected), "user_sha256": longctx.sha256(t.user), "user_chars": len(t.user)}
                      for t in sess.turns],
        })
        echo(f"session: fill {sess.fill_tokens} tokens, {len(sess.turns)} turns, needs {sess.need_tokens} "
             f"of {n_ctx} (fit {result['session']['fit_s']} s)")

        # ---- fill
        fill_limit = float(th["fill_s"]) * float(cfg["watchdog"]["fill_abort_factor"])
        tail.skip_to_end()
        fill_t0 = time.monotonic()
        fill_w0 = time.time()

        def fill_check() -> tuple[str, str] | None:
            stop = common_stop()
            if stop:
                return stop
            prog = tail.poll()
            why = longctx.fill_watchdog(time.monotonic() - fill_t0, prog[1] if prog else None,
                                        time.monotonic() - tail.changed_at,
                                        _spill_now(mw if mw_on else None, t_loaded, full_mib), cfg)
            return ("failed", f"watchdog: {why}") if why else None

        echo(f"fill: sending {sess.fill_tokens} tokens (watchdog limit {fill_limit:.0f} s)")
        try:
            resp = _watched_request(lambda: client.chat(
                "127.0.0.1", port, messages=sess.fill, max_tokens=int(cfg["answer_max_tokens"]), temperature=0.0,
                seed=int(cfg["seed"]), cache_prompt=True, thinking=bool(cfg["thinking"]),
                timeout=fill_limit + 300.0), fill_check, abort)
        finally:
            phases["fill"] = (fill_w0, time.time())
            prog = tail.poll()
            result["fill_progress_last"] = list(prog) if prog else None
        content = client.message_of(resp).get("content") or ""
        graded = longctx.grade_records(content)
        stats = longctx.response_stats(resp)
        result["fill"] = {**stats, "wall_s": round(time.monotonic() - fill_t0, 1), "answer": content,
                          "graded": {str(k): v for k, v in graded.items()}, "correct": sum(graded.values()),
                          "answer_sha256": longctx.sha256(content)}
        echo(f"fill: {stats['prompt_tokens']} tokens in {stats['prompt_s']} s ({stats['prompt_tps']} t/s), "
             f"records {sum(graded.values())}/{len(graded)}")
        stop = common_stop()
        if stop:
            raise _Stop(*stop)
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)

        # ---- turns
        messages: list[dict[str, str]] = list(sess.fill) + [{"role": "assistant", "content": content}]
        previous_total = stats["prompt_tokens"] + stats["predicted_n"]
        turn_w0 = time.time()
        turn_limit = float(cfg["watchdog"]["turn_timeout_s"])
        for turn in sess.turns:
            messages.append({"role": "user", "content": turn.user})
            t0 = time.monotonic()

            def turn_check(t0: float = t0) -> tuple[str, str] | None:
                stop = common_stop()
                if stop:
                    return stop
                spill = _spill_now(mw if mw_on else None, t_loaded, full_mib)
                if spill > int(cfg["watchdog"]["spill_abort_mib"]):
                    return "failed", f"watchdog: memory spill {spill} MiB during turn {turn.index}"
                if time.monotonic() - t0 > turn_limit:
                    return "failed", f"watchdog: turn {turn.index} took over {turn_limit:.0f} s"
                return None

            resp = _watched_request(lambda turn=turn: client.chat(
                "127.0.0.1", port, messages=messages, max_tokens=turn.max_tokens, temperature=0.0,
                seed=int(cfg["seed"]), cache_prompt=True, ignore_eos=True if turn.ignore_eos else None,
                thinking=bool(cfg["thinking"]), timeout=turn_limit + 60.0), turn_check, abort)
            text = client.message_of(resp).get("content") or ""
            st = longctx.response_stats(resp)
            miss = longctx.cache_miss(st, previous_total)
            row = {"index": turn.index, "kind": turn.kind, **st, "wall_s": round(time.monotonic() - t0, 2),
                   "cache_miss": miss, "graded": longctx.grade_turn(turn, text), "expected": list(turn.expected),
                   "answer": text, "answer_sha256": longctx.sha256(text)}
            result["turns"].append(row)
            echo(f"turn {turn.index:>2} {turn.kind:<6} ctx {st['prompt_tokens']:>7} new {st['new_tokens']:>6} "
                 f"prompt {st['prompt_s']:>6.2f} s  decode {st['decode_tps'] or 0:>6.2f} t/s"
                 + (f"  recall {row['graded']}" if turn.expected else "") + ("  CACHE MISS" if miss else ""))
            messages.append({"role": "assistant", "content": text})
            previous_total = st["prompt_tokens"] + st["predicted_n"]
            if miss:
                # a miss re-processes the whole context: one more costs another full fill, so stop here
                raise _Stop("failed", f"prompt cache not reused at turn {turn.index} "
                                      f"({st['new_tokens']} tokens re-processed)")
        phases["turns"] = (turn_w0, time.time())
        if dump_tokens:
            # R176: the token ids of the whole conversation, for offline drafter simulation: turn i's answer is
            # conv[prompt_tokens : prompt_tokens + predicted_n] (the prompt cache shows the rendering is stable)
            rendered = _post(port, "/apply-template", {"messages": messages,
                                                       "chat_template_kwargs": {"enable_thinking": bool(cfg["thinking"])}})
            conv = _post(port, "/tokenize", {"content": rendered["prompt"], "add_special": True,
                                             "parse_special": True}, timeout=600.0)["tokens"]
            jsonio.write_json(run_dir / "tokens.json", {
                "conv": conv, "fill_tokens": result["fill"]["prompt_tokens"],
                "turns": [{"index": t["index"], "kind": t["kind"], "prompt_tokens": t["prompt_tokens"],
                           "predicted_n": t["predicted_n"]} for t in result["turns"]]})
            echo(f"tokens: {len(conv)} conversation tokens -> tokens.json")
        ev = events_reason(force=True)
        if ev:
            raise _Stop("interrupted", ev)
        status = "measured"
    except _Stop as exc:
        status, reason, error = exc.status, exc.reason, exc.reason
    except longctx.ConfigError as exc:
        status, error = "error", f"session: {exc}"
    except Exception as exc:
        fatal = srv.fatal_lines() if srv.proc is not None else []
        if fatal:
            status, error = "interrupted", f"fatal server log line: {fatal[0]}"
        else:
            status, error = "error", f"longctx run failed: {type(exc).__name__}: {exc}"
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
            result["memory"] = _memory(mw.samples(), t_loaded, phases, full_mib)
        result["checks"] = longctx.verdict(result, cfg)
        if status == "measured":
            missed = [c for c in result["checks"] if c["ok"] is False]
            status = "failed" if missed else "ok"
            if missed:
                error = "; ".join(f"{c['check']} {c['value']} (limit {c['limit']})" for c in missed)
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
    fill = result.get("fill") or {}
    lines = [
        f"# longctx {result.get('lane')}: {result.get('status')}",
        "",
        f"- started {result.get('started')}, wall {result.get('wall_s')} s, load {result.get('load_s')} s",
        f"- context: slot {ctx.get('slot_ctx')}, plan -c {ctx.get('plan_ctx')}, model max {ctx.get('model_max')}",
        f"- KV cache: k {(ctx.get('kv') or {}).get('k')}, v {(ctx.get('kv') or {}).get('v')}; "
        f"speculative: {ctx.get('spec_type')}",
        f"- session: fill {sess.get('fill_tokens')} tokens, needs {sess.get('need_tokens')}; corpus "
        f"{sess.get('corpus_files')} files",
    ]
    if result.get("error"):
        lines.append(f"- error: {result['error']}")
    lines += ["", "| check | ok | value | limit |", "| --- | --- | --- | --- |"]
    for c in result.get("checks") or []:
        ok = {True: "yes", False: "NO", None: "-"}[c.get("ok")]
        lines.append(f"| {c['check']} | {ok} | {_fmt(c.get('value'))} | {c.get('limit')} |")
    if fill:
        lines += ["", f"Fill: {fill.get('prompt_tokens')} tokens, {fill.get('prompt_s')} s "
                      f"({fill.get('prompt_tps')} t/s), records {fill.get('correct')}/{len(longctx.RECORDS)}."]
    turns = result.get("turns") or []
    if turns:
        lines += ["", "| turn | kind | context | new | cached | prompt s | decode t/s | drafts accepted | recall |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for t in turns:
            recall = "" if not t.get("expected") else "/".join("ok" if g else "miss" for g in t.get("graded") or [])
            drafts = f"{t['draft_n_accepted']}/{t['draft_n']}" if t.get("draft_n") else "-"
            lines.append(f"| {t['index']} | {t['kind']} | {t.get('prompt_tokens')} | {t.get('new_tokens')} | "
                         f"{t.get('cache_n')} | {_fmt(t.get('prompt_s'))} | {_fmt(t.get('decode_tps'))} | {drafts} | {recall} |")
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

def _cmd_longctx(args: argparse.Namespace) -> int:
    try:
        resolved, cfg, facts = resolve(args)
    except (lanes.LaneError, longctx.ConfigError) as exc:
        print(f"longctx {args.lane}: {exc}", file=sys.stderr)
        return 2
    if facts.get("warning"):
        print(f"warning: {facts['warning']}", file=sys.stderr)
    port = int(args.port or 0)
    if port <= 0:
        try:
            port = server.find_free_port()
        except RuntimeError as exc:
            print(f"longctx {args.lane}: {exc}", file=sys.stderr)
            return 2
    problems = procs.preflight(port, min_free_ram_mib=MIN_FREE_RAM_MIB, programs=procs.GPU_PROGRAMS)
    if args.dry_run:
        print(json.dumps({"lane": resolved.lane, "binary": resolved.binary, "argv": resolved.argv,
                          "env_extra": resolved.env_extra, "ctx": facts, "longctx": cfg, "port": port,
                          "preflight": problems}, ensure_ascii=False, indent=2))
        return 0
    if problems:
        for problem in problems:
            print(f"longctx {args.lane}: preflight: {problem}", file=sys.stderr)
        return 2
    result = run_session(resolved, cfg, facts, tag=args.tag or "", port=port,
                         stop_on_new_events=not args.ignore_events,
                         dump_tokens=bool(getattr(args, "dump_tokens", False)))
    print(summary_md(result))
    print(f"run dir: {result['run_dir']}")
    if result.get("record_uid"):
        print(f"record: {result['record_uid']}")
    return int(result["exit_code"])


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "longctx", help="Agent session bench at a long context (475K or the model maximum) on one lane.")
    p.add_argument("lane", help="lane id (configs/lab/lanes/<id>.json; its optional longctx block configures the run)")
    p.add_argument("--ctx", default=None, help="session context: an int or max (the model's context_length)")
    p.add_argument("--turns", type=int, default=None, help="work turns after the fill (default 10)")
    p.add_argument("--config", action="append", default=[], metavar="KEY=VALUE",
                   help="override a longctx setting, e.g. thresholds.fill_s=240 (repeatable, JSON values)")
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
                   help="save the conversation's token ids and the turn positions to tokens.json (drafter simulation)")
    p.add_argument("--dry-run", action="store_true", help="resolve and print the lane and config; start nothing")
    p.set_defaults(func=_cmd_longctx)
