"""Lane configs in configs/lab/lanes/<id>.json and their resolution.

A lane names a binary, a serve plan (or explicit server args), optional edits,
env, bench options, answer checks and expectations. Resolution runs serve.ps1
-Json for serve plans and produces one argv with no duplicate flag.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import argv, jsonio, paths, runenv

LANES_DIR = paths.ROOT / "configs" / "lab" / "lanes"
PRESETS = ("q4", "q6", "qwen38", "nemochonk", "muse")
REQUIRE_VALUES = ("devices", "ctx")
BENCH_DEFAULTS: dict[str, Any] = {
    "levels": "1,3",
    "runs": 1,
    "seed": 42,
    "temperature": 0.2,
    "top_p": 0.9,
    "warmup_shot": True,
    "context_source": "synthetic",
}

class LaneError(ValueError):
    """Invalid lane config, override or failed plan resolution."""

@dataclass
class Overrides:
    levels: str | None = None
    runs: int | None = None
    answers: bool | None = None
    devices: str | None = None
    ctx: int | None = None
    sets: list[str] = field(default_factory=list)
    adds: list[str] = field(default_factory=list)
    envs: list[str] = field(default_factory=list)
    plan_file: str | None = None
    tag: str = ""
    port: int = 0

@dataclass
class ResolvedLane:
    lane: str
    binary: str
    model: str
    argv: list[str]
    env_extra: dict[str, str | None]
    plan: dict[str, Any] | None
    bench: dict[str, Any]
    answers: bool
    expect: dict[str, bool]
    description: str = ""
    requires: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "description": self.description,
            "binary": self.binary,
            "model": self.model,
            "argv": list(self.argv),
            "env_extra": dict(self.env_extra),
            "plan": self.plan,
            "bench": dict(self.bench),
            "answers": self.answers,
            "expect": dict(self.expect),
            "requires": list(self.requires),
        }

    def effective(self) -> dict[str, str | None]:
        return argv.effective(self.argv)

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _flag_value(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        if value:
            return None
        raise LaneError(f"{where}: false is not a flag value (omit the key instead)")
    if isinstance(value, (int, float, str)):
        return str(value)
    raise LaneError(f"{where}: unsupported value {value!r}")

def _flag_map(value: Any, where: str) -> dict[str, str | None]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise LaneError(f"{where}: must be an object")
    out: dict[str, str | None] = {}
    for flag, raw in value.items():
        if not isinstance(flag, str) or not flag.startswith("-"):
            raise LaneError(f"{where}: flag {flag!r} must start with '-'")
        out[str(flag)] = _flag_value(raw, f"{where}.{flag}")
    return out

def _env_map(value: Any, where: str) -> dict[str, str | None]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise LaneError(f"{where}: must be an object")
    out: dict[str, str | None] = {}
    for key, raw in value.items():
        if not isinstance(key, str) or not key:
            raise LaneError(f"{where}: env name must be a non-empty string")
        if raw is None or isinstance(raw, str):
            out[key] = raw
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            out[key] = str(raw)
        else:
            raise LaneError(f"{where}.{key}: value must be a string or null")
    return out

def _split_tokens(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError as exc:
        raise LaneError(f"cannot split {text!r}: {exc}") from exc

def _validate_serve(serve: Any) -> None:
    if not isinstance(serve, Mapping):
        raise LaneError("plan.serve must be an object")
    allowed = {"preset", "mtp", "no_ngram", "ctx", "devices"}
    unknown = sorted(set(serve) - allowed)
    if unknown:
        raise LaneError(f"plan.serve: unknown keys {unknown}")
    if serve.get("preset") not in PRESETS:
        raise LaneError(f"plan.serve.preset must be one of {', '.join(PRESETS)}")
    for key in ("mtp", "no_ngram"):
        if key in serve and not isinstance(serve[key], bool):
            raise LaneError(f"plan.serve.{key} must be a boolean")
    if serve.get("ctx") is not None and (not _is_int(serve["ctx"]) or serve["ctx"] <= 0):
        raise LaneError("plan.serve.ctx must be a positive int or null")
    if serve.get("devices") is not None and not isinstance(serve["devices"], str):
        raise LaneError("plan.serve.devices must be a string or null")

def _validate_direct(plan: Any) -> None:
    allowed = {"model", "args", "env"}
    unknown = sorted(set(plan) - allowed)
    if unknown:
        raise LaneError(f"plan: unknown keys {unknown}")
    if not isinstance(plan.get("model"), str) or not plan["model"]:
        raise LaneError("plan.model must be a non-empty string")
    args = plan.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise LaneError("plan.args must be a list of strings")
    if "env" in plan:
        _env_map(plan.get("env"), "plan.env")

def _validate_doc(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise LaneError("lane config must be a JSON object")
    lane = doc.get("lane")
    if not isinstance(lane, str) or not lane:
        raise LaneError("lane config needs a string 'lane'")
    if not isinstance(doc.get("description", ""), str):
        raise LaneError("description must be a string")
    binary = doc.get("binary")
    if not isinstance(binary, str) or not binary:
        raise LaneError("lane config needs a non-empty string 'binary'")
    plan = doc.get("plan")
    if not isinstance(plan, Mapping):
        raise LaneError("lane config needs an object 'plan'")
    if "serve" in plan:
        _validate_serve(plan["serve"])
    elif "model" in plan:
        _validate_direct(plan)
    else:
        raise LaneError("plan needs either 'serve' or 'model'/'args'/'env'")
    requires = doc.get("requires", [])
    if not isinstance(requires, list) or not all(r in REQUIRE_VALUES for r in requires):
        raise LaneError(f"requires must be a subset of {REQUIRE_VALUES}")
    _flag_map(doc.get("defaults"), "defaults")
    _flag_map(doc.get("set"), "set")
    for key in ("add", "remove"):
        value = doc.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise LaneError(f"{key} must be a list of strings")
    _env_map(doc.get("env"), "env")
    bench = doc.get("bench", {})
    if not isinstance(bench, Mapping):
        raise LaneError("bench must be an object")
    for key in ("levels", "seed", "temperature", "top_p", "context_source"):
        if key in bench and not (isinstance(bench[key], str) or _is_number(bench[key])):
            raise LaneError(f"bench.{key}: bad value {bench[key]!r}")
    if "runs" in bench and (not _is_int(bench["runs"]) or bench["runs"] < 1):
        raise LaneError("bench.runs must be an int >= 1")
    if "warmup_shot" in bench and not isinstance(bench["warmup_shot"], bool):
        raise LaneError("bench.warmup_shot must be a boolean")
    if "answers" in doc and not isinstance(doc["answers"], bool):
        raise LaneError("answers must be a boolean")
    expect = doc.get("expect", {})
    if not isinstance(expect, Mapping):
        raise LaneError("expect must be an object")
    for key, value in expect.items():
        if key not in ("devices_from_plan", "n_ctx_from_plan") or not isinstance(value, bool):
            raise LaneError(f"expect.{key}: must be devices_from_plan or n_ctx_from_plan (boolean)")
    return doc

def load_lane(lane_id: str) -> dict[str, Any]:
    """Load and validate configs/lab/lanes/<lane_id>.json."""
    if not isinstance(lane_id, str) or not lane_id or Path(lane_id).name != lane_id:
        raise LaneError(f"invalid lane id: {lane_id!r}")
    path = LANES_DIR / f"{lane_id}.json"
    if not path.is_file():
        raise LaneError(f"unknown lane {lane_id!r}: no {path.relative_to(paths.ROOT).as_posix()}")
    try:
        doc = jsonio.read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise LaneError(f"{path.name}: cannot read: {exc}") from exc
    _validate_doc(doc)
    if doc.get("lane") != lane_id:
        raise LaneError(f"{path.name}: lane {doc.get('lane')!r} does not match the file name")
    return doc

def list_lanes() -> list[tuple[str, str]]:
    """Return (lane id, description) for every lane file, sorted by id."""
    out: list[tuple[str, str]] = []
    if not LANES_DIR.is_dir():
        return out
    for path in sorted(LANES_DIR.glob("*.json")):
        doc = load_lane(path.stem)
        out.append((path.stem, str(doc.get("description", ""))))
    return out

def _override(ov: Any, names: tuple[str, ...]) -> Any:
    if ov is None:
        return _MISSING
    if isinstance(ov, Mapping):
        for name in names:
            if name in ov and ov[name] is not None:
                return ov[name]
        return _MISSING
    for name in names:
        value = getattr(ov, name, None)
        if value is not None and value != [] and value != "":
            return value
    return _MISSING

_MISSING = object()

def _resolve_binary(value: str) -> str:
    raw = Path(value)
    if not raw.is_absolute():
        raw = paths.ROOT / raw
    return str(raw)

def _serve_plan(
    serve: Mapping[str, Any], binary: str, ctx: int | None, devices: str | None
) -> dict[str, Any]:
    preset = str(serve["preset"])
    cmd = [
        "pwsh", "-NoProfile", "-File", str(paths.ROOT / "serve.ps1"),
        preset, "-Json", "-Bin", binary,
    ]
    # said in both cases: without it serve.ps1 turns MTP on by itself for Qwen3.8 with a large context on one card
    cmd.append("-Mtp" if serve.get("mtp") else "-Mtp:$false")
    if serve.get("no_ngram"):
        cmd.append("-NoNgram")
    plan_ctx = ctx if ctx is not None else serve.get("ctx")
    if plan_ctx is not None:
        cmd.extend(["-Ctx", str(int(plan_ctx))])
    plan_devices = devices if devices else serve.get("devices")
    if plan_devices:
        cmd.extend(["-Devices", str(plan_devices)])
    env = runenv.runtime_env(binary)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(paths.ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=900,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaneError(f"cannot run serve.ps1 -Json: {exc}") from exc
    stdout = proc.stdout.decode("utf-8-sig", errors="replace")
    stderr = proc.stderr.decode("utf-8-sig", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join((stderr or stdout).strip().splitlines()[-8:])
        raise LaneError(f"serve.ps1 {preset} -Json failed (exit {proc.returncode}): {tail}")
    start = stdout.find("{")
    if start < 0:
        raise LaneError(f"serve.ps1 {preset} -Json printed no JSON: {stdout[:200]!r}")
    try:
        plan = json.loads(stdout[start:])
    except json.JSONDecodeError as exc:
        raise LaneError(f"serve.ps1 {preset} -Json printed invalid JSON: {exc}") from exc
    if not isinstance(plan, dict):
        raise LaneError(f"serve.ps1 {preset} -Json printed {type(plan).__name__}, not an object")
    return plan

def _plan_file_path(value: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw
    cwd_path = Path.cwd() / raw
    if cwd_path.is_file():
        return cwd_path
    return paths.ROOT / raw

def _kv_pair(item: Any, what: str) -> tuple[str, str]:
    if not isinstance(item, str) or "=" not in item:
        raise LaneError(f"{what} expects KEY=VALUE, got {item!r}")
    key, value = item.split("=", 1)
    if not key:
        raise LaneError(f"{what} has an empty key: {item!r}")
    return key, value

def resolve_lane(
    cfg: Mapping[str, Any],
    cli_overrides: Any = None,
    plan_json: Mapping[str, Any] | None = None,
) -> ResolvedLane:
    """Resolve a lane config (plus CLI overrides and an optional plan JSON) to one argv."""
    _validate_doc(dict(cfg))
    lane = str(cfg["lane"])
    description = str(cfg.get("description", ""))
    binary = _resolve_binary(str(cfg["binary"]))
    plan_cfg: Mapping[str, Any] = cfg["plan"]

    devices_ov = _override(cli_overrides, ("devices",))
    ctx_ov = _override(cli_overrides, ("ctx",))
    plan_file_ov = _override(cli_overrides, ("plan_file",))
    if plan_json is None and plan_file_ov is not _MISSING:
        path = _plan_file_path(str(plan_file_ov))
        if not path.is_file():
            raise LaneError(f"plan file not found: {plan_file_ov}")
        try:
            loaded = jsonio.read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            raise LaneError(f"plan file {path}: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise LaneError(f"plan file {path}: top level must be an object")
        plan_json = loaded

    requires = [str(r) for r in cfg.get("requires", [])]
    satisfied = {
        "devices": devices_ov is not _MISSING and str(devices_ov).strip() != "",
        "ctx": ctx_ov is not _MISSING,
    }
    for requirement in requires:
        if not satisfied.get(requirement, False):
            flag = "--devices" if requirement == "devices" else "--ctx"
            raise LaneError(f"lane {lane} requires the command-line option {flag}")

    plan_out: dict[str, Any] | None = None
    if "serve" in plan_cfg:
        serve = plan_cfg["serve"]
        if plan_json is None:
            plan = _serve_plan(
                serve, binary,
                int(ctx_ov) if ctx_ov is not _MISSING else None,
                str(devices_ov) if devices_ov is not _MISSING else None,
            )
        else:
            plan = dict(plan_json)
        args = plan.get("args")
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise LaneError("serve plan JSON needs a string list 'args'")
        model = plan.get("model") if isinstance(plan.get("model"), str) else None
        plan_env = _env_map(plan.get("env"), "plan.env")
        plan_out = plan
    else:
        args = [str(a) for a in plan_cfg.get("args", [])]
        model = str(plan_cfg["model"])
        plan_env = _env_map(plan_cfg.get("env"), "plan.env")

    try:
        pairs = argv.parse(args)
    except ValueError as exc:
        raise LaneError(f"lane {lane}: {exc}") from exc
    pairs = argv.remove(pairs, "--host")
    pairs = argv.remove(pairs, "--port")

    # defaults behave like the old bench2 flags emitted before the serve plan:
    # plan values override them; explicit set/remove/add below still apply
    for flag, value in _flag_map(cfg.get("defaults"), "defaults").items():
        if not argv.has(pairs, flag):
            pairs.append((argv.canonical(flag), value))
    for flag, value in _flag_map(cfg.get("set"), "set").items():
        pairs = argv.set_value(pairs, flag, value)
    for flag in cfg.get("remove", []):
        pairs = argv.remove(pairs, flag)
    for item in cfg.get("add", []):
        tokens = _split_tokens(item)
        try:
            pairs.extend(argv.parse(tokens))
        except ValueError as exc:
            raise LaneError(f"lane {lane} add {item!r}: {exc}") from exc

    if ctx_ov is not _MISSING:
        try:
            ctx_value = int(ctx_ov)
        except (TypeError, ValueError) as exc:
            raise LaneError(f"--ctx must be an integer: {ctx_ov!r}") from exc
        if ctx_value <= 0:
            raise LaneError(f"--ctx must be positive: {ctx_ov!r}")
        pairs = argv.set_value(pairs, "-c", str(ctx_value))
    # a one-card ROCm plan hides the other card, and the server then knows its card as ROCm0 whatever --devices said (R210)
    if devices_ov is not _MISSING and "HIP_VISIBLE_DEVICES" not in plan_env:
        pairs = argv.set_value(pairs, "-dev", str(devices_ov))

    sets_ov = _override(cli_overrides, ("sets", "set"))
    if sets_ov is not _MISSING:
        for item in sets_ov:
            flag, value = _kv_pair(item, "--set")
            if not flag.startswith("-"):
                raise LaneError(f"--set flag must start with '-': {item!r}")
            pairs = argv.set_value(pairs, flag, value)
    adds_ov = _override(cli_overrides, ("adds", "add"))
    if adds_ov is not _MISSING:
        for item in adds_ov:
            tokens = _split_tokens(str(item))
            try:
                pairs.extend(argv.parse(tokens))
            except ValueError as exc:
                raise LaneError(f"--add {item!r}: {exc}") from exc

    if argv.get(pairs, "-m") is None:
        if not model:
            raise LaneError(f"lane {lane}: no model (-m in args or model in plan)")
        pairs.insert(0, ("-m", model))
    else:
        model = str(argv.get(pairs, "-m"))

    argv_list = argv.to_list(pairs)
    dups = argv.duplicates(argv_list)
    if dups:
        raise LaneError(f"lane {lane}: duplicate flags after resolution: {', '.join(dups)}")

    env_extra: dict[str, str | None] = {}
    for source in (plan_env, _env_map(cfg.get("env"), "env")):
        for key, value in source.items():
            env_extra[key] = value
    envs_ov = _override(cli_overrides, ("envs", "env"))
    if envs_ov is not _MISSING:
        for item in envs_ov:
            key, value = _kv_pair(item, "--env")
            env_extra[key] = value

    bench = dict(BENCH_DEFAULTS)
    bench.update(cfg.get("bench", {}))
    levels_ov = _override(cli_overrides, ("levels",))
    if levels_ov is not _MISSING:
        bench["levels"] = str(levels_ov)
    runs_ov = _override(cli_overrides, ("runs",))
    if runs_ov is not _MISSING:
        bench["runs"] = int(runs_ov)
    bench["levels"] = str(bench["levels"])
    bench["runs"] = int(bench["runs"])
    bench["seed"] = int(bench["seed"])
    bench["temperature"] = float(bench["temperature"])
    bench["top_p"] = float(bench["top_p"])
    bench["warmup_shot"] = bool(bench["warmup_shot"])
    bench["context_source"] = str(bench["context_source"])

    answers = bool(cfg.get("answers", True))
    answers_ov = _override(cli_overrides, ("answers",))
    if answers_ov is not _MISSING:
        answers = bool(answers_ov)

    expect = {"devices_from_plan": False, "n_ctx_from_plan": False}
    expect.update({str(k): bool(v) for k, v in (cfg.get("expect") or {}).items()})

    return ResolvedLane(
        lane=lane,
        binary=binary,
        model=model,
        argv=argv_list,
        env_extra=env_extra,
        plan=plan_out,
        bench=bench,
        answers=answers,
        expect=expect,
        description=description,
        requires=requires,
    )

# --------------------------------------------------------------------------- #
# system events (TOOLING_PLAN 2.6): WHEA, Kernel-Power 41, BugCheck 1001,
# Display 4101 and amdkmdag, as returned by sysinfo.system_events
# --------------------------------------------------------------------------- #
ALERT_EVENT_IDS: dict[str, frozenset[int] | None] = {
    "Microsoft-Windows-WHEA-Logger": None,
    "amdkmdag": None,
    "Microsoft-Windows-Kernel-Power": frozenset({41}),
    "BugCheck": frozenset({1001}),
    "Display": frozenset({4101}),
}

def is_alert_event(event: Any) -> bool:
    """True for a real event dict from one of the alert providers (not an error entry)."""
    if not isinstance(event, Mapping) or "error" in event:
        return False
    provider = str(event.get("provider") or "")
    if provider not in ALERT_EVENT_IDS:
        return False
    ids = ALERT_EVENT_IDS[provider]
    if ids is None:
        return True
    try:
        return int(event.get("event_id")) in ids
    except (TypeError, ValueError):
        return False

def alert_events(events: Iterable[Any] | None) -> list[dict[str, Any]]:
    """Only the alert events of a sysinfo.system_events list (query errors are dropped)."""
    return [dict(event) for event in (events or []) if is_alert_event(event)]

def event_key(event: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(event.get("provider") or ""),
        str(event.get("event_id")),
        str(event.get("time") or ""),
    )

def new_alert_events(
    current: Iterable[Any] | None, known: Iterable[Any] | None
) -> list[dict[str, Any]]:
    """Alert events in current that are not in known (same provider, event id and time)."""
    seen = {event_key(event) for event in (known or []) if isinstance(event, Mapping)}
    fresh: list[dict[str, Any]] = []
    for event in alert_events(current):
        key = event_key(event)
        if key not in seen:
            seen.add(key)
            fresh.append(event)
    return fresh

def format_event(event: Mapping[str, Any]) -> str:
    """'<provider> <event id> <time>' for warnings and interruption reasons."""
    return f"{event.get('provider')} {event.get('event_id')} {event.get('time')}"
