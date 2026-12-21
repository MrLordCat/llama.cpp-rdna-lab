"""Quality gate: server arms (bitwise/no-error), golden hashes, KLD and test-backend-ops.

A gate config (configs/lab/gate/<id>.json) names one binary, base server args, arms
(extra env/args), checks and models. run_gate starts each needed arm once per model,
sends the prompt set (greedy, logprobs), evaluates the checks, runs short KLD checks
against cached upstream bases and optional test-backend-ops ops, and writes
build_logs/lab/gate/<backend>/<UTC>/ (responses.json per arm, gate.json, gate.md).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import argv as argv_mod
from . import (
    compare, jsonio, kld, kldbase, lanes, paths, procs, prompts, record, runenv, server,
    sysinfo,
)

GATE_DIR = paths.ROOT / "configs" / "lab" / "gate"
DEFAULT_OUT_REL = "build_logs/lab/gate"
MIN_FREE_RAM_MIB = 8192
SETTLE_S = 2.0
TBO_TIMEOUT_S = 300.0
CHECK_KINDS = ("bitwise", "golden", "no_error", "kld", "tbo")
MODEL_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_KLD_RUN_KEYS = frozenset(("ctx", "chunks", "ub", "b", "dev", "ts", "kv", "threads", "env", "extra"))
_KLD_THRESHOLD_KEYS = frozenset(("max_mean_kld", "min_same_top_p"))
WARMUP_BODY: dict[str, Any] = {
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 8,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
}

class GateError(ValueError):
    """Invalid gate config or selection."""

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")

def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def _display(path: str | Path) -> str:
    target = Path(path)
    try:
        return target.resolve().relative_to(paths.ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(target)

def _preflight_programs() -> tuple[str, ...]:
    return procs.GPU_PROGRAMS

# a fork llama-perplexity older than llama-server by more than this is stale
STALE_PERPLEXITY_S = 120.0

def _stale_perplexity(config: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    """Refusal text when a KLD check would run a fork llama-perplexity older than llama-server, else ''.

    The Vulkan executables link llama statically, so a build of the server alone leaves the KLD
    checks measuring the old code (V175: a fix looked like no change). ROCm links llama.dll, where
    an old executable is only a false alarm that a default build clears. A missing file is left to
    the run.
    """
    if not any(check.get("kind") == "kld" for check in checks):
        return ""
    impl = str(config.get("perplexity_impl") or "fork")
    ppl = config.get("perplexity_binary") or kld.IMPL_BINARIES.get(impl, "")
    if not ppl or not config.get("server_binary"):
        return ""
    ppl_path = kld.resolve_path(str(ppl))
    server_path = kld.resolve_path(str(config["server_binary"]))
    try:
        lag = server_path.stat().st_mtime - ppl_path.stat().st_mtime
    except OSError:
        return ""
    if lag <= STALE_PERPLEXITY_S:
        return ""
    return (
        f"{_display(ppl_path)} is {lag / 60:.0f} min older than {_display(server_path)}; a statically "
        f"linked build would measure old code in the KLD checks: rebuild it "
        f"(scripts/lab/build.ps1 -Profile {config.get('backend', '')} builds both)"
    )

def _split_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if value is None:
        return []
    return [str(part).strip() for part in value if str(part).strip()]

def config_path(gate_id: str) -> Path:
    """Config path for a gate id (configs/lab/gate/<id>.json) or a direct .json path."""
    if gate_id.endswith(".json") or "/" in gate_id or "\\" in gate_id:
        path = Path(gate_id)
        if not path.is_absolute():
            cwd_candidate = Path.cwd() / path
            path = cwd_candidate if cwd_candidate.exists() else paths.ROOT / path
        return path
    return GATE_DIR / f"{gate_id}.json"

def _validate_kld_spec(spec: Any, where: str, *, need_ctx: bool = True) -> None:
    if not isinstance(spec, dict):
        raise GateError(f"{where}: must be an object")
    unknown = sorted(set(spec) - (_KLD_RUN_KEYS | _KLD_THRESHOLD_KEYS))
    if unknown:
        raise GateError(f"{where}: unknown keys {unknown}")
    if need_ctx:
        for key in ("ctx", "chunks"):
            if key not in spec:
                raise GateError(f"{where}.{key}: required")
    for key in ("ctx", "chunks", "ub", "b", "threads"):
        if key in spec and (not _is_int(spec[key]) or spec[key] <= 0):
            raise GateError(f"{where}.{key}: must be a positive int")
    for key in ("max_mean_kld", "min_same_top_p"):
        if key in spec and spec[key] is not None:
            if not _is_number(spec[key]) or spec[key] < 0:
                raise GateError(f"{where}.{key}: must be a non-negative number or null")
    for key in ("dev", "ts", "kv"):
        if key in spec and not isinstance(spec[key], str):
            raise GateError(f"{where}.{key}: must be a string")
    if "env" in spec:
        if not isinstance(spec["env"], dict) or not all(
            isinstance(k, str) and k and isinstance(v, (str, int, float)) and not isinstance(v, bool)
            for k, v in spec["env"].items()
        ):
            raise GateError(f"{where}.env: must be an object of string values")
    if "extra" in spec:
        if not isinstance(spec["extra"], list) or not all(isinstance(x, str) for x in spec["extra"]):
            raise GateError(f"{where}.extra: must be a list of strings")

def _validate_check(check: Any, arm_names: set[str], where: str) -> dict[str, Any]:
    if not isinstance(check, dict):
        raise GateError(f"{where}: must be an object")
    name = check.get("name")
    if not isinstance(name, str) or not name:
        raise GateError(f"{where}: missing string 'name'")
    kind = check.get("kind")
    if kind not in CHECK_KINDS:
        raise GateError(f"{where}: kind must be one of {', '.join(CHECK_KINDS)}")
    norm: dict[str, Any] = {"name": name, "kind": kind}
    if kind == "bitwise":
        allowed = {"name", "kind", "a", "b"}
        for key in ("a", "b"):
            value = check.get(key)
            if value not in arm_names:
                raise GateError(f"{where}: arm {value!r} is not defined")
            norm[key] = value
    elif kind == "golden":
        allowed = {"name", "kind", "arm"}
        arm = check.get("arm", "default")
        if arm not in arm_names:
            raise GateError(f"{where}: arm {arm!r} is not defined")
        norm["arm"] = arm
    elif kind == "no_error":
        allowed = {"name", "kind", "arm", "min_drafts"}
        arm = check.get("arm", "default")
        if arm not in arm_names:
            raise GateError(f"{where}: arm {arm!r} is not defined")
        norm["arm"] = arm
        min_drafts = check.get("min_drafts", 1)
        if not _is_int(min_drafts) or min_drafts < 0:
            raise GateError(f"{where}.min_drafts: must be an int >= 0")
        norm["min_drafts"] = min_drafts
    elif kind == "kld":
        allowed = {"name", "kind", "which"}
        which = check.get("which")
        if not isinstance(which, str) or not which:
            raise GateError(f"{where}.which: must be a non-empty string")
        norm["which"] = which
    else:  # tbo
        allowed = {"name", "kind", "ops", "timeout"}
        ops = check.get("ops")
        if ops is not None:
            if not isinstance(ops, list) or not all(isinstance(o, str) and o for o in ops):
                raise GateError(f"{where}.ops: must be a list of op names")
            norm["ops"] = list(ops)
        timeout = check.get("timeout")
        if timeout is not None:
            if not _is_number(timeout) or timeout <= 0:
                raise GateError(f"{where}.timeout: must be a positive number")
            norm["timeout"] = timeout
    unknown = sorted(set(check) - allowed)
    if unknown:
        raise GateError(f"{where}: unknown keys {unknown}")
    return norm

def _validate_config(doc: Any, path: Path) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise GateError(f"gate config {path.name}: top level must be an object")
    cfg = dict(doc)
    backend = cfg.get("backend")
    if not isinstance(backend, str) or not backend:
        raise GateError("gate config: 'backend' must be a non-empty string")
    gate = cfg.get("gate", backend)
    if not isinstance(gate, str) or not gate:
        raise GateError("gate config: 'gate' must be a non-empty string")
    cfg["gate"] = gate
    cfg["backend"] = backend
    if not isinstance(cfg.get("server_binary"), str) or not cfg["server_binary"]:
        raise GateError("gate config: 'server_binary' must be a non-empty string")
    if not isinstance(cfg.get("devices"), str) or not cfg["devices"]:
        raise GateError("gate config: 'devices' must be a non-empty string")
    fusion = cfg.get("fusion")
    if not isinstance(fusion, dict):
        raise GateError("gate config: 'fusion' must be an object")
    for key in ("disable_env", "skip_env"):
        if not isinstance(fusion.get(key), str) or not fusion[key]:
            raise GateError(f"gate config: fusion.{key} must be a non-empty string")
    server_args = cfg.get("server_args", [])
    if not isinstance(server_args, list) or not all(isinstance(a, str) for a in server_args):
        raise GateError("gate config: 'server_args' must be a list of strings")
    cfg["server_args"] = list(server_args)
    prompts_id = cfg.get("prompts", "zero-draft")
    if not isinstance(prompts_id, str) or not prompts_id:
        raise GateError("gate config: 'prompts' must be a non-empty string")
    cfg["prompts"] = prompts_id
    impl = cfg.get("perplexity_impl", "fork")
    if not isinstance(impl, str) or impl not in kld.IMPL_BINARIES:
        raise GateError(f"gate config: perplexity_impl must be one of {', '.join(kld.IMPL_BINARIES)}")
    cfg["perplexity_impl"] = impl
    for key in (
        "upstream_commit", "kld_data", "upstream_binary", "perplexity_binary",
        "upstream_dev", "tbo_device", "test_backend_ops", "out_dir", "golden_dir",
        "base_dir", "base_out_dir",
    ):
        if key in cfg and not isinstance(cfg[key], str):
            raise GateError(f"gate config: '{key}' must be a string")
    for key, default in (
        ("settle_s", SETTLE_S), ("load_timeout_s", 900.0), ("request_timeout_s", 900.0),
        ("tbo_timeout_s", TBO_TIMEOUT_S), ("min_free_ram_mib", MIN_FREE_RAM_MIB),
    ):
        value = cfg.get(key, default)
        if not _is_number(value) or value < 0:
            raise GateError(f"gate config: '{key}' must be a non-negative number")
        cfg[key] = value
    ops = cfg.get("ops", [])
    if not isinstance(ops, list) or not all(isinstance(op, str) and op for op in ops):
        raise GateError("gate config: 'ops' must be a list of op names")
    cfg["ops"] = list(ops)
    if "kld_defaults" in cfg:
        defaults = cfg["kld_defaults"]
        if not isinstance(defaults, dict):
            raise GateError("gate config: 'kld_defaults' must be an object")
        unknown = sorted(set(defaults) - _KLD_RUN_KEYS)
        if unknown:
            raise GateError(f"gate config: kld_defaults unknown keys {unknown}")
        _validate_kld_spec(defaults, "kld_defaults", need_ctx=False)
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise GateError("gate config: 'models' must be a non-empty object")
    norm_models: dict[str, dict[str, Any]] = {}
    for key, value in models.items():
        if not isinstance(key, str) or not MODEL_KEY_RE.match(key):
            raise GateError(f"gate config: invalid model key {key!r}")
        if not isinstance(value, dict):
            raise GateError(f"gate config: models.{key} must be an object")
        unknown = sorted(set(value) - {"path", "fusion_not_bitwise", "kld"})
        if unknown:
            raise GateError(f"gate config: models.{key} unknown keys {unknown}")
        model_path = value.get("path")
        if not isinstance(model_path, str) or not model_path:
            raise GateError(f"gate config: models.{key}.path must be a non-empty string")
        fnb = value.get("fusion_not_bitwise", [])
        if not isinstance(fnb, list) or not all(isinstance(item, str) for item in fnb):
            raise GateError(f"gate config: models.{key}.fusion_not_bitwise must be a list of strings")
        kld_cfg = value.get("kld", {})
        if not isinstance(kld_cfg, dict):
            raise GateError(f"gate config: models.{key}.kld must be an object")
        norm_kld: dict[str, dict[str, Any]] = {}
        for which, spec in kld_cfg.items():
            if not isinstance(which, str) or not which:
                raise GateError(f"gate config: models.{key}.kld keys must be non-empty strings")
            _validate_kld_spec(spec, f"models.{key}.kld.{which}")
            norm_kld[which] = dict(spec)
        norm_models[key] = {
            "path": model_path,
            "fusion_not_bitwise": list(fnb),
            "kld": norm_kld,
        }
    cfg["models"] = norm_models
    arms = cfg.get("arms")
    if not isinstance(arms, list) or not arms:
        raise GateError("gate config: 'arms' must be a non-empty list")
    norm_arms: list[dict[str, Any]] = []
    arm_names: set[str] = set()
    for index, arm in enumerate(arms):
        where = f"arms[{index}]"
        if not isinstance(arm, dict):
            raise GateError(f"gate config: {where} must be an object")
        arm_name = arm.get("name")
        if not isinstance(arm_name, str) or not arm_name:
            raise GateError(f"gate config: {where}.name must be a non-empty string")
        if arm_name in arm_names:
            raise GateError(f"gate config: duplicate arm name {arm_name!r}")
        arm_names.add(arm_name)
        unknown = sorted(set(arm) - {"name", "args", "env", "set", "remove"})
        if unknown:
            raise GateError(f"gate config: arm {arm_name}: unknown keys {unknown}")
        arm_args = arm.get("args", [])
        if not isinstance(arm_args, list) or not all(isinstance(a, str) for a in arm_args):
            raise GateError(f"gate config: arm {arm_name}: args must be a list of strings")
        env_raw = arm.get("env", {})
        if not isinstance(env_raw, dict):
            raise GateError(f"gate config: arm {arm_name}: env must be an object")
        env_map: dict[str, str] = {}
        for env_key, env_value in env_raw.items():
            if not isinstance(env_key, str) or not env_key:
                raise GateError(f"gate config: arm {arm_name}: env names must be non-empty strings")
            if isinstance(env_value, str):
                env_map[env_key] = env_value
            elif _is_int(env_value) or isinstance(env_value, float):
                env_map[env_key] = str(env_value)
            else:
                raise GateError(f"gate config: arm {arm_name}: env.{env_key} must be a string")
        set_raw = arm.get("set", {})
        if not isinstance(set_raw, dict):
            raise GateError(f"gate config: arm {arm_name}: set must be an object")
        set_map: dict[str, str | None] = {}
        for flag, flag_value in set_raw.items():
            if not isinstance(flag, str) or not flag.startswith("-"):
                raise GateError(f"gate config: arm {arm_name}: set flags must start with '-'")
            if flag_value is None or isinstance(flag_value, str):
                set_map[flag] = flag_value
            elif _is_int(flag_value) or isinstance(flag_value, float):
                set_map[flag] = str(flag_value)
            else:
                raise GateError(f"gate config: arm {arm_name}: set.{flag} must be a string or null")
        remove_raw = arm.get("remove", [])
        if not isinstance(remove_raw, list) or not all(
            isinstance(item, str) and item.startswith("-") for item in remove_raw
        ):
            raise GateError(f"gate config: arm {arm_name}: remove must be a list of flags")
        norm_arms.append({
            "name": arm_name,
            "args": list(arm_args),
            "env": env_map,
            "set": set_map,
            "remove": list(remove_raw),
        })
    cfg["arms"] = norm_arms
    checks = cfg.get("checks")
    if not isinstance(checks, list) or not checks:
        raise GateError("gate config: 'checks' must be a non-empty list")
    norm_checks: list[dict[str, Any]] = []
    check_names: set[str] = set()
    for index, check in enumerate(checks):
        norm_check = _validate_check(check, arm_names, f"checks[{index}]")
        if norm_check["name"] in check_names:
            raise GateError(f"gate config: duplicate check name {norm_check['name']!r}")
        check_names.add(norm_check["name"])
        norm_checks.append(norm_check)
    cfg["checks"] = norm_checks
    return cfg

def load_config(gate_id: str) -> dict[str, Any]:
    """Load and validate a gate config by id or path."""
    path = config_path(gate_id)
    if not path.is_file():
        raise GateError(f"gate config not found: {path}")
    try:
        doc = jsonio.read_json(path)
    except (OSError, ValueError) as exc:
        raise GateError(f"gate config {path}: {exc}") from exc
    return _validate_config(doc, path)

# --------------------------------------------------------------------------- #
# selection and arm plans
# --------------------------------------------------------------------------- #
_PLACEHOLDERS = ("skip_env", "disable_env", "fusion_not_bitwise")

def _effective_checks(
    config: dict[str, Any], only: Any, ops: Any
) -> tuple[list[dict[str, Any]], list[str]]:
    checks = [dict(check) for check in config["checks"]]
    ops_list = None if ops is None else _split_list(ops)
    config_ops = list(config.get("ops") or [])
    if not any(check["kind"] == "tbo" for check in checks) and (ops_list or config_ops):
        checks.append({"name": "tbo", "kind": "tbo"})
    selected_ops = ops_list if ops_list is not None else config_ops
    if only is not None:
        wanted = _split_list(only)
        known = [check["name"] for check in checks]
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise GateError(
                f"unknown check(s): {', '.join(unknown)} (available: {', '.join(known)})"
            )
        keep = set(wanted)
        checks = [check for check in checks if check["name"] in keep]
    return checks, selected_ops

def _needed_arms(config: dict[str, Any], checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    needed: list[str] = []
    for check in checks:
        kind = check["kind"]
        if kind == "bitwise":
            names = [check["a"], check["b"]]
        elif kind in ("golden", "no_error"):
            names = [check["arm"]]
        else:
            names = []
        for name in names:
            if name not in needed:
                needed.append(name)
    return [arm for arm in config["arms"] if arm["name"] in set(needed)]

def _fusion_vars(config: dict[str, Any], model_cfg: dict[str, Any]) -> dict[str, str]:
    fusion = config["fusion"]
    return {
        "skip_env": str(fusion["skip_env"]),
        "disable_env": str(fusion["disable_env"]),
        "fusion_not_bitwise": ",".join(str(item) for item in model_cfg.get("fusion_not_bitwise") or []),
    }

def _substitute(text: str, variables: dict[str, str]) -> str:
    out = str(text)
    for key in _PLACEHOLDERS:
        out = out.replace("{" + key + "}", variables[key])
    return out

def _arm_env(arm: dict[str, Any], variables: dict[str, str]) -> dict[str, str]:
    env_extra: dict[str, str] = {}
    fusion_empty = not variables["fusion_not_bitwise"]
    for key, value in (arm.get("env") or {}).items():
        raw_value = str(value)
        if fusion_empty and "{fusion_not_bitwise}" in raw_value:
            # an empty list means the arm has the default env (fusion check falls back)
            if raw_value.strip() == "{fusion_not_bitwise}":
                continue
            new_value = _substitute(raw_value, variables).strip(",")
        else:
            new_value = _substitute(raw_value, variables)
        new_key = _substitute(str(key), variables)
        if new_key:
            env_extra[new_key] = new_value
    return env_extra

def _collapse_spec_type(
    pairs: list[tuple[str, str | None]]
) -> list[tuple[str, str | None]]:
    """Merge repeated --spec-type values into one, like common/arg.cpp (additive, none resets)."""
    values = [value for flag, value in pairs if flag == "--spec-type"]
    if not values:
        return list(pairs)
    names: list[str] = ["none"]
    for value in values:
        current = [part.strip() for part in str(value or "").split(",") if part.strip()]
        if "none" in current:
            names = ["none"]
        else:
            if names == ["none"]:
                names = []
            names.extend(current)
    combined = ",".join(names) if names else "none"
    out: list[tuple[str, str | None]] = []
    placed = False
    for flag, value in pairs:
        if flag == "--spec-type":
            if not placed:
                out.append(("--spec-type", combined))
                placed = True
            continue
        out.append((flag, value))
    return out

def _launch_argv(binary: str | Path) -> list[str]:
    """Command prefix for a binary; a .py path runs under this Python."""
    if str(binary).lower().endswith(".py"):
        return [sys.executable, str(binary)]
    return [str(binary)]

def _plan_arm(
    config: dict[str, Any],
    arm: dict[str, Any],
    model_key: str,
    model_cfg: dict[str, Any],
    model_arg: str,
    port: int | None = None,
) -> dict[str, Any]:
    """Resolve one arm to a server argv (no duplicates) and its child env."""
    pairs = argv_mod.parse(list(config.get("server_args") or []))
    pairs = argv_mod.remove(pairs, "--host")
    pairs = argv_mod.remove(pairs, "--port")
    pairs = argv_mod.set_value(pairs, "-m", str(model_arg))
    pairs = argv_mod.set_value(pairs, "-dev", str(config["devices"]))
    for flag in arm.get("remove") or []:
        pairs = argv_mod.remove(pairs, flag)
    for flag, value in (arm.get("set") or {}).items():
        pairs = argv_mod.set_value(pairs, flag, value)
    arm_tokens: list[str] = []
    for item in arm.get("args") or []:
        try:
            arm_tokens.extend(shlex.split(item, posix=True))
        except ValueError as exc:
            raise GateError(f"arm {arm['name']}: cannot split {item!r}: {exc}") from exc
    if arm_tokens:
        try:
            pairs.extend(argv_mod.parse(arm_tokens))
        except ValueError as exc:
            raise GateError(f"arm {arm['name']}: {exc}") from exc
    pairs = _collapse_spec_type(pairs)
    tokens_list = argv_mod.to_list(pairs)
    duplicates = argv_mod.duplicates(tokens_list)
    if duplicates:
        raise GateError(
            f"arm {arm['name']} ({model_key}): duplicate flags: {', '.join(duplicates)}"
        )
    variables = _fusion_vars(config, model_cfg)
    env_extra = _arm_env(arm, variables)
    resolved_binary = kld.resolve_path(str(config["server_binary"]))
    env = runenv.runtime_env(resolved_binary, extra=env_extra)
    argv_full = _launch_argv(resolved_binary) + tokens_list
    if port is not None:
        argv_full += ["--host", "127.0.0.1", "--port", str(int(port))]
    return {
        "name": arm["name"],
        "argv": argv_full,
        "argv_tokens": tokens_list,
        "binary": str(resolved_binary),
        "env": env,
        "env_extra": env_extra,
        "env_diff": runenv.env_diff(os.environ, env),
    }

def _select(
    config: dict[str, Any], models: Any, only: Any, ops: Any
) -> tuple[list[str], list[dict[str, Any]], list[str], prompts.PromptSet, Path]:
    model_keys = list(config["models"])
    if models is not None:
        wanted = _split_list(models)
        unknown = [name for name in wanted if name not in config["models"]]
        if unknown:
            raise GateError(
                f"unknown model(s): {', '.join(unknown)} (available: {', '.join(model_keys)})"
            )
        model_keys = [name for name in model_keys if name in set(wanted)]
    checks, selected_ops = _effective_checks(config, only, ops)
    try:
        pset = prompts.load_set(config["prompts"])
    except (FileNotFoundError, ValueError) as exc:
        raise GateError(f"prompt set {config['prompts']!r}: {exc}") from exc
    golden_dir = kld.resolve_path(config.get("golden_dir") or "configs/lab/golden")
    return model_keys, checks, selected_ops, pset, golden_dir

# --------------------------------------------------------------------------- #
# server arms
# --------------------------------------------------------------------------- #
def _post_json(
    host: str, port: int, body: dict[str, Any], timeout: float
) -> tuple[int | None, dict[str, Any]]:
    """POST one chat completion; returns (HTTP status or None, JSON response or error dict)."""
    request = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
            return int(response.status), json.loads(text)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read()[:500].decode("utf-8", "replace")
        except Exception:
            detail = ""
        return int(exc.code), {"error": f"HTTP {exc.code}", "body": detail}
    except Exception as exc:
        return None, {"error": f"request failed: {exc}"}

def _arm_timings(arm_data: dict[str, Any]) -> dict[str, int]:
    totals = {"prompt_n": 0, "predicted_n": 0, "draft_n": 0, "draft_n_accepted": 0}
    for resp in (arm_data.get("responses") or {}).values():
        if not isinstance(resp, dict):
            continue
        timings = resp.get("timings")
        if not isinstance(timings, dict):
            continue
        for key in totals:
            try:
                totals[key] += int(timings.get(key) or 0)
            except (TypeError, ValueError):
                continue
    return totals

def _run_arm(
    plan: dict[str, Any],
    pset: prompts.PromptSet,
    log_path: Path,
    port: int,
    config: dict[str, Any],
    check_events: Callable[[], str | None],
) -> dict[str, Any]:
    """Start one server arm, warm it up, ask every prompt and stop it gracefully."""
    load_timeout = float(config.get("load_timeout_s", 900.0))
    request_timeout = float(config.get("request_timeout_s", 900.0))
    arm_data: dict[str, Any] = {
        "name": plan["name"],
        "server_argv": plan["argv"],
        "binary": plan["binary"],
        "env_extra": plan["env_extra"],
        "env_diff": plan["env_diff"],
        "warmup_http": None,
        "http": {},
        "responses": {},
        "drafts": {},
        "fatal_lines": [],
        "server_stop": None,
        "leftover": [],
        "status": "ok",
        "reason": None,
        "error": None,
        "wall_s": None,
    }
    started = time.monotonic()
    fatal_lines: list[str] = []

    def add_fatal(lines: list[str]) -> None:
        for line in lines:
            if line not in fatal_lines:
                fatal_lines.append(line)

    def stop_interrupted(reason: str) -> None:
        arm_data["status"] = "interrupted"
        arm_data["reason"] = reason
        arm_data["error"] = reason

    srv = server.Server(
        plan["argv"], plan["env"], log_path=log_path, host="127.0.0.1", port=int(port),
        load_timeout=load_timeout, settle=0.0,
    )
    try:
        srv.start()
        runnable = True
        try:
            ready = srv.wait_ready(timeout=load_timeout)
        except server.ServerFatal as exc:
            ready = False
            runnable = False
            add_fatal([exc.line])
            arm_data["status"] = "interrupted"
            arm_data["error"] = f"fatal server log line during readiness: {exc.line}"
        if runnable and not ready:
            runnable = False
            log_fatal = srv.fatal_lines()
            add_fatal(log_fatal)
            if log_fatal:
                arm_data["status"] = "interrupted"
                arm_data["error"] = f"fatal server log line before ready: {log_fatal[0]}"
            else:
                arm_data["status"] = "error"
                exit_code = srv.proc.poll() if srv.proc else None
                arm_data["error"] = f"server did not become ready (exit code {exit_code})"
                # wait_ready already spent the load timeout; do not wait it again in stop()
                srv.load_timeout = 1.0
        if runnable:
            reason = check_events()
            if reason:
                runnable = False
                stop_interrupted(reason)
        if runnable:
            warmup_status, _ = _post_json("127.0.0.1", port, WARMUP_BODY, request_timeout)
            arm_data["warmup_http"] = warmup_status
            fatal = srv.fatal_lines()
            if fatal:
                add_fatal(fatal)
                runnable = False
                arm_data["status"] = "interrupted"
                arm_data["error"] = f"fatal server log line: {fatal[0]}"
            if runnable:
                reason = check_events()
                if reason:
                    runnable = False
                    stop_interrupted(reason)
        if runnable:
            for item in pset.items:
                body = {"messages": item.messages, **prompts.request_options(pset, item)}
                status_code, resp = _post_json("127.0.0.1", port, body, request_timeout)
                arm_data["http"][item.id] = status_code
                arm_data["responses"][item.id] = resp
                timings = resp.get("timings") if isinstance(resp, dict) else None
                if isinstance(timings, dict):
                    try:
                        arm_data["drafts"][item.id] = int(timings.get("draft_n") or 0)
                    except (TypeError, ValueError):
                        arm_data["drafts"][item.id] = 0
                else:
                    arm_data["drafts"][item.id] = 0
                fatal = srv.fatal_lines()
                if fatal:
                    add_fatal(fatal)
                    arm_data["status"] = "interrupted"
                    arm_data["error"] = f"fatal server log line: {fatal[0]}"
                    break
                reason = check_events()
                if reason:
                    stop_interrupted(reason)
                    break
    except Exception as exc:
        late = srv.fatal_lines()
        add_fatal(late)
        if late:
            arm_data["status"] = "interrupted"
            arm_data["error"] = f"fatal server log line: {late[0]}"
        else:
            arm_data["status"] = "error"
            arm_data["error"] = f"arm run failed: {exc}"
    finally:
        if srv.proc is not None:
            try:
                arm_data["server_stop"] = srv.stop(grace=120.0)
            except Exception as exc:
                arm_data["server_stop"] = {"error": repr(exc)}
            try:
                arm_data["leftover"] = srv.leftover()
            except Exception:
                arm_data["leftover"] = []
            if arm_data["leftover"] and arm_data["status"] == "ok":
                arm_data["status"] = "error"
                arm_data["error"] = f"server process left over: {arm_data['leftover']}"
        try:
            add_fatal(srv.fatal_lines())
        except Exception:
            pass
        if fatal_lines and arm_data["status"] == "ok":
            arm_data["status"] = "interrupted"
            arm_data["error"] = f"fatal server log line: {fatal_lines[0]}"
        arm_data["fatal_lines"] = list(fatal_lines)
        arm_data["wall_s"] = round(time.monotonic() - started, 3)
    return arm_data

def _settle(settle_s: float, port: int) -> None:
    """Pause between arms and wait until the server port is free again."""
    if settle_s > 0:
        time.sleep(settle_s)
    deadline = time.monotonic() + 10.0
    while not procs.port_free("127.0.0.1", port) and time.monotonic() < deadline:
        time.sleep(0.1)

# --------------------------------------------------------------------------- #
# checks: bitwise, golden, no_error
# --------------------------------------------------------------------------- #
def _arm_ready(
    arm_results: dict[str, dict[str, Any]], name: str
) -> tuple[dict[str, Any] | None, str | None]:
    data = arm_results.get(name)
    if not isinstance(data, dict):
        return None, f"arm {name!r} was not run"
    if data.get("status") != "ok":
        detail = data.get("error") or data.get("reason") or ""
        return None, f"arm {name!r} status {data.get('status')}: {detail}".strip()
    return data, None

def _response_ok(
    arm_data: dict[str, Any], item_id: str
) -> tuple[dict[str, Any] | None, str | None]:
    status = (arm_data.get("http") or {}).get(item_id)
    resp = (arm_data.get("responses") or {}).get(item_id)
    if status != 200:
        detail = ""
        if isinstance(resp, dict):
            detail = str(resp.get("body") or resp.get("error") or "")[:200]
        return None, f"HTTP {status}" + (f": {detail}" if detail else "")
    if not isinstance(resp, dict) or not isinstance(resp.get("choices"), list) or not resp["choices"]:
        return None, "response has no choices"
    return resp, None

def _fmt_lp(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.6f}"
    return "null" if value is None else repr(value)

def _check_bitwise(
    check: dict[str, Any],
    arm_results: dict[str, dict[str, Any]],
    pset: prompts.PromptSet,
    report_only: bool,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": check["name"], "kind": "bitwise", "status": "fail",
        "value": "", "threshold": "all equal", "details": "",
    }
    a_data, a_err = _arm_ready(arm_results, check["a"])
    b_data, b_err = _arm_ready(arm_results, check["b"])
    if a_err or b_err:
        entry["status"] = "skipped"
        entry["details"] = a_err or b_err or ""
        return entry
    assert a_data is not None and b_data is not None
    equal_count = 0
    lines: list[str] = []
    errors: list[str] = []
    # NaN logits come back as null logprobs: a failure even when both arms agree and in --report-only
    nonfinite: list[str] = []
    for item in pset.items:
        a_resp, a_problem = _response_ok(a_data, item.id)
        b_resp, b_problem = _response_ok(b_data, item.id)
        if a_problem or b_problem:
            errors.append(
                f"{item.id}: {check['a']} {a_problem or 'ok'}, {check['b']} {b_problem or 'ok'}"
            )
            continue
        assert a_resp is not None and b_resp is not None
        seq_a = compare.logprob_seq(a_resp)
        seq_b = compare.logprob_seq(b_resp)
        if not seq_a and not seq_b:
            errors.append(f"{item.id}: responses have no logprobs")
            continue
        if not seq_a or not seq_b:
            errors.append(f"{item.id}: logprobs missing in one arm (n={len(seq_a)} vs {len(seq_b)})")
            continue
        bad = [
            f"{check[side]} {count}/{len(seq)}"
            for side, seq in (("a", seq_a), ("b", seq_b))
            if (count := compare.nonfinite_logprobs(seq))
        ]
        if bad:
            nonfinite.append(f"{item.id}: non-finite logprobs (NaN) in " + ", ".join(bad))
        compared = compare.compare_responses(a_resp, b_resp)
        lp = compared.get("logprobs") or {}
        if seq_a == seq_b and compared.get("text_equal", False):
            equal_count += 1
            continue
        parts: list[str] = []
        if seq_a != seq_b:
            first = lp.get("first_diff")
            if first:
                index, a_tok, b_tok, a_lp, b_lp = first
                parts.append(
                    f"logprobs differ at token {index}: a={a_tok!r} ({_fmt_lp(a_lp)}) "
                    f"b={b_tok!r} ({_fmt_lp(b_lp)}), n_diff_tokens={lp.get('n_diff_tokens')}, "
                    f"max|dlogprob|={float(lp.get('max_abs_dlogprob') or 0.0):.6f}"
                )
            else:
                parts.append(f"logprobs differ: lengths {len(seq_a)} vs {len(seq_b)}")
        if not compared.get("text_equal", False):
            parts.append(
                f"text differs at char {compared.get('first_text_diff_char')} "
                f"(sha {str(compared.get('text_sha_a'))[:12]} vs {str(compared.get('text_sha_b'))[:12]})"
            )
        lines.append(f"{item.id}: " + "; ".join(parts))
    total = len(pset.items)
    entry["value"] = f"{equal_count}/{total} prompts equal"
    if errors:
        entry["status"] = "error"
        entry["details"] = " | ".join(errors + nonfinite + lines)
        return entry
    if nonfinite:
        entry["status"] = "fail"
        entry["details"] = " | ".join(nonfinite + lines)
        return entry
    if equal_count == total:
        entry["status"] = "pass"
        entry["details"] = "all prompts bitwise equal"
    else:
        entry["status"] = "report" if report_only else "fail"
        entry["details"] = " | ".join(lines)
    return entry

def _current_hashes(
    arm_data: dict[str, Any], pset: prompts.PromptSet
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    hashes: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for item in pset.items:
        resp, problem = _response_ok(arm_data, item.id)
        if problem:
            errors.append(f"{item.id}: {problem}")
            continue
        assert resp is not None
        seq = compare.logprob_seq(resp)
        if not seq:
            errors.append(f"{item.id}: response has no logprobs")
            continue
        bad = compare.nonfinite_logprobs(seq)
        if bad:
            # never compared with or written into a golden file
            errors.append(f"{item.id}: {bad}/{len(seq)} non-finite logprobs (NaN)")
            continue
        hashes[item.id] = {
            "text_sha256": compare.response_sha256(resp),
            "logprob_sha256": compare.logprob_sha256(seq),
            "n_tokens": len(seq),
        }
    return hashes, errors

def _golden_path(golden_dir: Path, model_key: str, backend: str) -> Path:
    return golden_dir / f"{model_key}_{backend}.json"

def _check_golden(
    check: dict[str, Any],
    arm_data: dict[str, Any],
    pset: prompts.PromptSet,
    model_key: str,
    backend: str,
    golden_dir: Path,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": check["name"], "kind": "golden", "status": "fail",
        "value": "", "threshold": "all match", "details": "",
    }
    path = _golden_path(golden_dir, model_key, backend)
    hashes, errors = _current_hashes(arm_data, pset)
    if errors:
        entry["status"] = "error"
        entry["details"] = "; ".join(errors)
        return entry
    if not path.is_file():
        entry["status"] = "missing"
        entry["value"] = "no golden file"
        entry["details"] = (
            f"no golden file {_display(path)}; create with: python -I scripts/lab/lab.py gate "
            f"{backend} --models {model_key} --only {check['name']} --update-golden --note \"...\""
        )
        return entry
    try:
        golden = jsonio.read_json(path)
    except (OSError, ValueError) as exc:
        entry["status"] = "error"
        entry["details"] = f"golden file unreadable: {exc}"
        return entry
    if not isinstance(golden, dict) or not isinstance(golden.get("prompts"), dict):
        entry["status"] = "error"
        entry["details"] = f"golden file has no prompts object: {_display(path)}"
        return entry
    expected = golden["prompts"]
    equal = 0
    lines: list[str] = []
    for item in pset.items:
        current = hashes[item.id]
        stored = expected.get(item.id)
        if not isinstance(stored, dict):
            lines.append(f"{item.id}: not in golden file")
            continue
        diffs: list[str] = []
        if stored.get("text_sha256") != current["text_sha256"]:
            diffs.append(
                f"text_sha256 golden {str(stored.get('text_sha256'))[:12]} "
                f"vs now {current['text_sha256'][:12]}"
            )
        if stored.get("logprob_sha256") != current["logprob_sha256"]:
            diffs.append(
                f"logprob_sha256 golden {str(stored.get('logprob_sha256'))[:12]} "
                f"vs now {current['logprob_sha256'][:12]}"
            )
        if "n_tokens" in stored and stored.get("n_tokens") != current["n_tokens"]:
            diffs.append(f"n_tokens golden {stored.get('n_tokens')} vs now {current['n_tokens']}")
        if diffs:
            lines.append(f"{item.id}: " + "; ".join(diffs))
        else:
            equal += 1
    extra = sorted(str(key) for key in expected if key not in hashes)
    if extra:
        lines.append("golden has prompts not in the set: " + ", ".join(extra))
    total = len(pset.items)
    entry["value"] = f"{equal}/{total} prompts match"
    if lines:
        entry["status"] = "fail"
        entry["details"] = " | ".join(lines)
    else:
        entry["status"] = "pass"
        entry["details"] = f"matches {_display(path)}"
    return entry

def _golden_update(
    check: dict[str, Any],
    arm_data: dict[str, Any],
    pset: prompts.PromptSet,
    model_key: str,
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    backend: str,
    golden_dir: Path,
    db: Any,
    force: bool,
    note: str,
    other_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": check["name"], "kind": "golden", "status": "fail",
        "value": "", "threshold": "all match", "details": "",
    }
    path = _golden_path(golden_dir, model_key, backend)
    hashes, errors = _current_hashes(arm_data, pset)
    if errors:
        entry["status"] = "error"
        entry["details"] = "; ".join(errors)
        return entry
    blocking = [
        f"{item['name']} ({item['status']})"
        for item in other_entries
        if item.get("status") not in ("pass", "report", "missing")
    ]
    if blocking and not force:
        entry["value"] = "not updated"
        entry["details"] = "golden not updated: other checks did not pass: " + ", ".join(blocking)
        return entry
    previous: dict[str, Any] | None = None
    if path.is_file():
        try:
            loaded = jsonio.read_json(path)
            if isinstance(loaded, dict):
                previous = loaded
        except (OSError, ValueError):
            previous = None
    history = list(previous.get("history") or []) if isinstance(previous, dict) else []
    if isinstance(previous, dict):
        history.append({
            "date": previous.get("date"),
            "commit": previous.get("commit"),
            "note": previous.get("note"),
        })
    git = sysinfo.git_state(paths.ROOT)
    if isinstance(git, dict) and not git.get("error"):
        short = str(git.get("short") or str(git.get("commit") or "")[:7])
        commit = short + ("-dirty" if git.get("dirty") else "")
        dirty: Any = bool(git.get("dirty"))
    else:
        commit = "unknown"
        dirty = None
    cache = getattr(db, "hash_cache", None) if db is not None else None
    binary_fp = sysinfo.binary_fingerprint(kld.resolve_path(config["server_binary"]), cache)
    model_fp = sysinfo.model_fingerprint(kld.resolve_path(model_cfg["path"]))
    golden_arm = next((arm for arm in config["arms"] if arm["name"] == check["arm"]), None)
    if golden_arm is None:
        entry["status"] = "error"
        entry["details"] = f"arm {check['arm']!r} is not defined"
        return entry
    plan = _plan_arm(config, golden_arm, model_key, model_cfg, str(model_cfg["path"]), None)
    doc = {
        "model": model_key,
        "backend": backend,
        "model_file": Path(str(model_cfg["path"])).name,
        "model_path": str(model_cfg["path"]),
        "model_bytes": model_fp.get("bytes"),
        "binary_combined_sha256": binary_fp.get("combined_sha256"),
        "commit": commit,
        "dirty": dirty,
        "date": dt.date.today().isoformat(),
        "note": note,
        "server_argv": [str(config["server_binary"])] + plan["argv_tokens"],
        "prompts": hashes,
        "history": history,
    }
    jsonio.write_json(path, doc)
    entry["status"] = "pass"
    entry["value"] = "updated" + (" (forced)" if blocking and force else "")
    entry["details"] = f"wrote {_display(path)} ({len(hashes)} prompts; note: {note})"
    if blocking and force:
        entry["details"] += "; other checks failed: " + ", ".join(blocking) + " (forced)"
    return entry

def _check_no_error(
    check: dict[str, Any],
    arm_data: dict[str, Any],
    arm_results: dict[str, dict[str, Any]],
    pset: prompts.PromptSet,
    report_only: bool,
) -> dict[str, Any]:
    min_drafts = int(check.get("min_drafts", 1))
    entry: dict[str, Any] = {
        "name": check["name"], "kind": "no_error", "status": "fail", "value": "",
        "threshold": f"HTTP 200 + choices + no fatal + drafts>={min_drafts}", "details": "",
    }
    errors: list[str] = []
    drafts_sum = 0
    ok_count = 0
    for item in pset.items:
        status = (arm_data.get("http") or {}).get(item.id)
        resp = (arm_data.get("responses") or {}).get(item.id)
        if status != 200:
            detail = ""
            if isinstance(resp, dict):
                detail = str(resp.get("body") or resp.get("error") or "")[:200]
            errors.append(f"{item.id}: HTTP {status}" + (f": {detail}" if detail else ""))
            continue
        if not isinstance(resp, dict) or not isinstance(resp.get("choices"), list) or not resp["choices"]:
            errors.append(f"{item.id}: response has no choices")
            continue
        seq = compare.logprob_seq(resp)
        bad = compare.nonfinite_logprobs(seq)
        if bad:
            errors.append(f"{item.id}: {bad}/{len(seq)} non-finite logprobs (NaN)")
            continue
        ok_count += 1
        timings = resp.get("timings") or {}
        try:
            drafts_sum += int(timings.get("draft_n") or 0)
        except (TypeError, ValueError):
            pass
    if arm_data.get("fatal_lines"):
        errors.append(f"fatal log line: {arm_data['fatal_lines'][0]}")
    entry["value"] = f"requests {ok_count}/{len(pset.items)} ok, drafts={drafts_sum}"
    notes: list[str] = []
    default_data = arm_results.get("default")
    if not errors and isinstance(default_data, dict) and default_data.get("status") == "ok":
        for item in pset.items:
            ref, ref_problem = _response_ok(default_data, item.id)
            current, current_problem = _response_ok(arm_data, item.id)
            if ref_problem or current_problem:
                continue
            assert ref is not None and current is not None
            compared = compare.compare_responses(ref, current)
            seq_equal = compare.logprob_seq(ref) == compare.logprob_seq(current)
            if compared.get("text_equal") and seq_equal:
                continue
            parts: list[str] = []
            if not compared.get("text_equal"):
                parts.append(f"text first differs at char {compared.get('first_text_diff_char')}")
            if not seq_equal:
                lp = compared.get("logprobs") or {}
                first = lp.get("first_diff")
                if first:
                    parts.append(
                        f"logprobs first differ at token {first[0]} "
                        f"(n_diff={lp.get('n_diff_tokens')})"
                    )
                else:
                    parts.append("logprobs differ in length")
            notes.append(f"first divergence vs default: {item.id}: " + ", ".join(parts))
            break
    if errors:
        entry["status"] = "fail"
        entry["details"] = "; ".join(errors + notes)
        return entry
    if drafts_sum >= min_drafts:
        entry["status"] = "pass"
        entry["details"] = "; ".join(["all requests HTTP 200 with choices, no fatal line"] + notes)
    else:
        entry["status"] = "report" if report_only else "fail"
        entry["details"] = "; ".join([f"drafts {drafts_sum} < {min_drafts}"] + notes)
    return entry

def _threshold_text(spec: dict[str, Any]) -> str:
    parts: list[str] = []
    max_kld = spec.get("max_mean_kld")
    min_top = spec.get("min_same_top_p")
    if max_kld is not None:
        parts.append(f"mean_kld<={float(max_kld):g}")
    if min_top is not None:
        parts.append(f"same_top_p>={float(min_top):g}")
    return " ".join(parts) if parts else "report only"

def _skipped_check(
    check: dict[str, Any],
    reason: str,
    model_cfg: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kind = check["kind"]
    if kind == "bitwise":
        threshold = "all equal"
    elif kind == "golden":
        threshold = "all match"
    elif kind == "no_error":
        threshold = f"HTTP 200 + choices + no fatal + drafts>={check.get('min_drafts', 1)}"
    elif kind == "kld":
        threshold = ""
        if model_cfg is not None and config is not None:
            spec = _kld_run_spec(config, model_cfg, check["which"])
            if spec is not None:
                threshold = _threshold_text(spec)
    else:
        threshold = "exit 0 and OK summary"
    return {
        "name": check["name"], "kind": kind, "status": "skipped",
        "value": "", "threshold": threshold, "details": str(reason or "gate stopped"),
    }

# --------------------------------------------------------------------------- #
# checks: KLD and test-backend-ops
# --------------------------------------------------------------------------- #
def _kld_run_spec(
    config: dict[str, Any], model_cfg: dict[str, Any], which: str
) -> dict[str, Any] | None:
    spec = (model_cfg.get("kld") or {}).get(which)
    if not isinstance(spec, dict):
        return None
    merged = dict(config.get("kld_defaults") or {})
    for key, value in spec.items():
        if key == "env" and isinstance(value, dict) and isinstance(merged.get("env"), dict):
            env = dict(merged["env"])
            env.update(value)
            merged["env"] = env
        else:
            merged[key] = value
    return merged

def _base_cfg(config: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(config)
    cfg["kld_data"] = str(config.get("kld_data") or kld.DEFAULT_DATA)
    cfg["base_dir"] = str(config.get("base_dir") or kldbase.DEFAULT_GATE_BASE_DIR)
    cfg["base_out_dir"] = str(config.get("base_out_dir") or kldbase.DEFAULT_BASE_OUT_DIR)
    for key in ("ub", "b", "threads", "kv", "ts"):
        if key in spec:
            cfg[key] = spec[key]
    return cfg

def _build_fork_run(
    config: dict[str, Any],
    model_key: str,
    model_cfg: dict[str, Any],
    which: str,
    spec: dict[str, Any],
    base_path: Path,
) -> kld.PerplexityRun:
    return kld.PerplexityRun(
        name=f"{model_key}_{which}",
        impl=str(config.get("perplexity_impl") or "fork"),
        model=str(kld.resolve_path(model_cfg["path"])),
        mode="kld",
        base=base_path.name,
        base_dir=str(base_path.parent),
        ctx=int(spec["ctx"]),
        chunks=int(spec["chunks"]),
        dev=str(spec.get("dev") or config["devices"]),
        ts=str(spec.get("ts") or "1,1"),
        kv=str(spec.get("kv") or "f16"),
        b=int(spec.get("b") or 2048),
        ub=int(spec.get("ub") or 1024),
        threads=int(spec.get("threads") or 8),
        env={str(k): str(v) for k, v in (spec.get("env") or {}).items()},
        extra=[str(item) for item in (spec.get("extra") or [])],
        bin=str(config.get("perplexity_binary") or ""),
        data=str(config.get("kld_data") or kld.DEFAULT_DATA),
    )

def _kld_value(metrics: dict[str, Any]) -> str:
    parts: list[str] = []
    mean_kld = metrics.get("mean_kld")
    same_top_p = metrics.get("same_top_p")
    p999 = metrics.get("kld_p999")
    if _is_number(mean_kld):
        parts.append(f"mean_kld={float(mean_kld):.6f}")
    elif mean_kld is not None:
        parts.append(f"mean_kld={mean_kld}")
    else:
        parts.append("mean_kld=missing")
    if _is_number(same_top_p):
        parts.append(f"same_top_p={float(same_top_p):.3f}")
    elif same_top_p is not None:
        parts.append(f"same_top_p={same_top_p}")
    if _is_number(p999):
        parts.append(f"kld_p999={float(p999):.6f}")
    return " ".join(parts)

def _run_kld_check(
    check: dict[str, Any],
    model_key: str,
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    run_dir: Path,
    db: Any,
    echo: Callable[[str], None],
    ignore_events: bool,
    report_only: bool,
    state: dict[str, Any],
    check_events: Callable[[], str | None],
) -> dict[str, Any]:
    """One short llama-perplexity KL run of the fork build against a cached upstream base."""
    name = check["name"]
    which = check["which"]
    entry: dict[str, Any] = {
        "name": name, "kind": "kld", "status": "fail", "value": "",
        "threshold": "", "details": "",
    }
    spec = _kld_run_spec(config, model_cfg, which)
    if spec is None:
        entry["status"] = "skipped"
        entry["details"] = f"model {model_key} has no kld.{which} config"
        return entry
    entry["threshold"] = _threshold_text(spec)
    reason = check_events()
    if state["status"] is None and reason:
        state["status"] = "interrupted"
        state["reason"] = reason
        state["error"] = reason
    if state["status"] is not None:
        entry["status"] = "skipped"
        entry["details"] = str(state.get("error") or state.get("reason") or "gate stopped")
        return entry
    resolved_model = kld.resolve_path(model_cfg["path"])
    ctx = int(spec["ctx"])
    chunks = int(spec["chunks"])
    base_cfg = _base_cfg(config, spec)
    base_path: Path
    base_reused = False
    try:
        info = kldbase.base_info(
            model_key, resolved_model, ctx, chunks, base_cfg, db=db, verify_hashes=True
        )
        base_reused = bool(info["reusable"])
        base_path = kldbase.ensure_base(
            model_key, resolved_model, ctx, chunks, base_cfg,
            echo=echo, ignore_events=ignore_events, db=db,
        )
    except kldbase.KldBaseError as exc:
        if exc.status in ("interrupted", "refused"):
            state["status"] = exc.status
            state["reason"] = str(exc)
            state["error"] = str(exc)
            state["problems"].extend(exc.problems)
            entry["status"] = "skipped"
            entry["details"] = str(exc)
        else:
            entry["status"] = "error"
            entry["details"] = "; ".join(exc.problems) or str(exc)
        return entry
    fork_run = _build_fork_run(config, model_key, model_cfg, which, spec, base_path)
    out_dir = run_dir / model_key / "kld" / which
    try:
        result = kld.run_one(
            fork_run, out_dir, echo=echo, lane=f"gate-{config['backend']}", db=db,
            ignore_events=ignore_events,
        )
    except Exception as exc:
        entry["status"] = "error"
        entry["details"] = f"KLD run failed: {exc!r}"
        return entry
    status = str(result.get("status") or "error")
    log_path = out_dir / f"{fork_run.name}.log"
    details = (
        f"exit {result.get('exit_code')}, {float(result.get('wall_s') or 0.0):.1f}s, "
        f"base {'reused' if base_reused else 'created'} {base_path.name}, log {_display(log_path)}"
    )
    if result.get("record_uid"):
        details += f", record {result['record_uid']}"
    if status == "interrupted":
        message = result.get("reason") or (
            result.get("fatal_lines") or ["KLD run interrupted"]
        )[0]
        state["status"] = "interrupted"
        state["reason"] = str(message)
        state["error"] = str(message)
        entry["status"] = "skipped"
        entry["details"] = f"{message}; {details}"
        return entry
    if status == "refused":
        problems = [str(item) for item in (result.get("problems") or ["KLD run refused"])]
        state["status"] = "refused"
        state["reason"] = problems[0]
        state["error"] = problems[0]
        state["problems"].extend(problems)
        entry["status"] = "skipped"
        entry["details"] = "; ".join(problems) + f"; {details}"
        return entry
    metrics = result.get("metrics") or {}
    entry["value"] = _kld_value(metrics)
    if status != "ok":
        problems = [str(item) for item in (result.get("problems") or [])]
        entry["status"] = "fail"
        entry["details"] = "; ".join(problems + [f"status={status}", details])
        return entry
    mean_kld = metrics.get("mean_kld")
    if not _is_number(mean_kld) or not math.isfinite(float(mean_kld)):
        entry["status"] = "fail"
        entry["details"] = f"mean_kld is not a finite number: {mean_kld!r}; {details}"
        return entry
    same_top_p = metrics.get("same_top_p")
    max_kld = spec.get("max_mean_kld")
    min_top = spec.get("min_same_top_p")
    if max_kld is None and min_top is None:
        entry["status"] = "report"
        entry["details"] = details
        return entry
    failures: list[str] = []
    if max_kld is not None and float(mean_kld) > float(max_kld):
        failures.append(f"mean_kld {float(mean_kld):.6f} > {float(max_kld):g}")
    if min_top is not None:
        if not _is_number(same_top_p) or not math.isfinite(float(same_top_p)):
            failures.append(f"same_top_p is not a finite number: {same_top_p!r}")
        elif float(same_top_p) < float(min_top):
            failures.append(f"same_top_p {float(same_top_p):.3f} < {float(min_top):g}")
    if failures:
        entry["status"] = "report" if report_only else "fail"
        entry["details"] = "; ".join(failures + [details])
    else:
        entry["status"] = "pass"
        entry["details"] = details
    return entry

def _tbo_binary(config: dict[str, Any]) -> Path:
    explicit = config.get("test_backend_ops")
    if explicit:
        return kld.resolve_path(str(explicit))
    server_bin = kld.resolve_path(str(config["server_binary"]))
    suffix = server_bin.suffix.lower()
    name = "test-backend-ops" + (suffix if suffix in (".exe", ".py") else ".exe")
    return server_bin.parent / name

def _tbo_device(config: dict[str, Any]) -> str:
    explicit = config.get("tbo_device")
    if explicit:
        return str(explicit)
    first = str(config["devices"]).split(",")[0].strip()
    return first or str(config["devices"])

def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "op"

def _tbo_ok(text: str) -> bool:
    lines = [_ANSI_RE.sub("", line).strip() for line in text.splitlines()]
    if any(line == "OK" for line in lines):
        return True
    return any(line.startswith("Backend ") and line.endswith(": OK") for line in lines)

def _tbo_failing_lines(text: str) -> list[str]:
    lines = [_ANSI_RE.sub("", line).rstrip() for line in text.splitlines()]
    out: list[str] = []
    in_failing = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Failing tests:"):
            in_failing = True
            continue
        if in_failing:
            if not stripped:
                in_failing = False
                continue
            if (
                stripped.startswith("Backend ")
                or stripped.endswith("backends passed")
                or stripped in ("OK", "FAIL")
            ):
                in_failing = False
            else:
                out.append(stripped)
                continue
        if "FAIL" in stripped and not stripped.startswith("Backend ") and stripped != "FAIL":
            out.append(stripped)
    unique: list[str] = []
    for line in out:
        if line not in unique:
            unique.append(line)
    return unique

def _run_tbo_op(
    command: list[str], env: dict[str, str], timeout: float, log_path: Path
) -> dict[str, Any]:
    started = time.monotonic()
    timed_out = False
    exit_code: int | None = None
    text = ""
    try:
        proc = subprocess.run(
            command, cwd=str(paths.ROOT), env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
        text = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        err = exc.stderr or ""
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        text = out + (("\n" + err) if err else "")
    except OSError as exc:
        text = f"cannot run {command[0]}: {exc}"
    wall = round(time.monotonic() - started, 3)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text, encoding="utf-8", newline="\n")
    except OSError:
        pass
    ok_summary = _tbo_ok(text)
    failing = _tbo_failing_lines(text)
    if timed_out:
        ok, problem = False, f"timeout after {timeout:g}s"
    elif exit_code is None:
        ok, problem = False, f"could not run: {text[:200]}"
    elif exit_code != 0:
        ok = False
        problem = f"exit {exit_code}" + ("" if ok_summary else ", no OK summary")
    elif not ok_summary:
        ok, problem = False, "exit 0 but no OK summary line"
    else:
        ok, problem = True, ""
    return {
        "ok": ok, "problem": problem, "exit_code": exit_code, "timed_out": timed_out,
        "wall_s": wall, "ok_summary": ok_summary, "failing_lines": failing,
        "log": str(log_path),
    }

def _run_tbo_check(
    check: dict[str, Any],
    model_key: str,
    config: dict[str, Any],
    run_dir: Path,
    selected_ops: list[str],
    state: dict[str, Any],
    check_events: Callable[[], str | None],
) -> dict[str, Any]:
    """Run test-backend-ops once per op (never without -o) and look for the OK summary."""
    entry: dict[str, Any] = {
        "name": check["name"], "kind": "tbo", "status": "fail", "value": "",
        "threshold": "exit 0 and OK summary", "details": "",
    }
    ops = list(selected_ops) if selected_ops else list(check.get("ops") or [])
    if not ops:
        entry["status"] = "skipped"
        entry["value"] = "no ops"
        entry["details"] = "no ops given (--ops) or listed in the config"
        return entry
    binary = _tbo_binary(config)
    device = _tbo_device(config)
    timeout = float(check.get("timeout") or config.get("tbo_timeout_s") or TBO_TIMEOUT_S)
    out_model_dir = run_dir / model_key
    out_model_dir.mkdir(parents=True, exist_ok=True)
    env = runenv.runtime_env(binary)
    ok_count = 0
    failures: list[str] = []
    for index, op in enumerate(ops):
        reason = check_events()
        if state["status"] is None and reason:
            state["status"] = "interrupted"
            state["reason"] = reason
            state["error"] = reason
        if state["status"] is not None:
            entry["status"] = "skipped"
            entry["value"] = f"{ok_count}/{len(ops)} ops ok"
            entry["details"] = str(state.get("error") or state.get("reason") or "gate stopped")
            return entry
        command = _launch_argv(binary) + ["-m", "test", "-o", op, "-b", device]
        log_path = out_model_dir / f"tbo-{_safe_name(op)}.log"
        res = _run_tbo_op(command, env, timeout, log_path)
        if res["ok"]:
            ok_count += 1
            continue
        detail = f"{op}: {res['problem']}"
        if res["failing_lines"]:
            detail += " (" + "; ".join(res["failing_lines"][:5]) + ")"
        detail += f" [log {_display(log_path)}]"
        failures.append(detail)
    entry["value"] = f"{ok_count}/{len(ops)} ops ok"
    if failures:
        entry["status"] = "fail"
        entry["details"] = " | ".join(failures)
    else:
        entry["status"] = "pass"
        entry["details"] = f"binary {_display(binary)}, device {device}, timeout {timeout:g}s"
    reason = check_events()
    if state["status"] is None and reason:
        state["status"] = "interrupted"
        state["reason"] = reason
        state["error"] = reason
    return entry

# --------------------------------------------------------------------------- #
# dry-run preview, output dir, markdown
# --------------------------------------------------------------------------- #
def _make_out_dir(config: dict[str, Any]) -> Path:
    base = kld.resolve_path(
        config.get("out_dir") or f"{DEFAULT_OUT_REL}/{config['backend']}"
    )
    stamp = _utc_stamp()
    candidate = base / stamp
    n = 2
    while candidate.exists():
        candidate = base / f"{stamp}-{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate

def _dry_run_payload(
    config: dict[str, Any],
    model_keys: list[str],
    checks: list[dict[str, Any]],
    selected_ops: list[str],
    port: int,
) -> dict[str, Any]:
    gate_name = config["gate"]
    backend = config["backend"]
    arms_needed = _needed_arms(config, checks)
    preview: dict[str, Any] = {
        "gate": gate_name,
        "backend": backend,
        "status": "dry-run",
        "exit_code": 0,
        "port": int(port),
        "checks": [{"name": c["name"], "kind": c["kind"]} for c in checks],
        "models": {},
    }
    for model_key in model_keys:
        model_cfg = config["models"][model_key]
        resolved_model = kld.resolve_path(model_cfg["path"])
        model_out: dict[str, Any] = {"arms": [], "kld": {}, "tbo": []}
        for arm in arms_needed:
            plan = _plan_arm(config, arm, model_key, model_cfg, str(resolved_model), port)
            model_out["arms"].append({
                "name": arm["name"],
                "argv": plan["argv"],
                "env_extra": plan["env_extra"],
                "env_diff": plan["env_diff"],
            })
        for check in checks:
            if check["kind"] == "kld":
                which = check["which"]
                spec = _kld_run_spec(config, model_cfg, which)
                if spec is None:
                    model_out["kld"][check["name"]] = {
                        "which": which, "state": "skipped: no kld config",
                    }
                    continue
                ctx = int(spec["ctx"])
                chunks = int(spec["chunks"])
                base_cfg = _base_cfg(config, spec)
                info = kldbase.base_info(
                    model_key, resolved_model, ctx, chunks, base_cfg, verify_hashes=False
                )
                base_state = "cached" if info["reusable"] else "will be created"
                kld_path = Path(info["path"])
                fork_run = _build_fork_run(config, model_key, model_cfg, which, spec, kld_path)
                out_dir = kld.resolve_path(
                    config.get("out_dir") or f"{DEFAULT_OUT_REL}/{backend}"
                )
                run_preview = kld.run_one(fork_run, out_dir, dry_run=True, echo=lambda line: None)
                model_out["kld"][check["name"]] = {
                    "which": which,
                    "argv": run_preview["argv"],
                    "binary": run_preview["binary"],
                    "env_diff": run_preview["env_diff"],
                    "base": {
                        "path": _display(kld_path),
                        "state": base_state,
                        "size": info["size_text"] if info["reusable"] else None,
                        "reasons": list(info["reasons"]),
                    },
                }
            elif check["kind"] == "tbo":
                ops = list(selected_ops) if selected_ops else list(check.get("ops") or [])
                if not ops:
                    model_out["tbo"].append({"check": check["name"], "state": "skipped: no ops"})
                    continue
                binary = _tbo_binary(config)
                device = _tbo_device(config)
                timeout = float(
                    check.get("timeout") or config.get("tbo_timeout_s") or TBO_TIMEOUT_S
                )
                for op in ops:
                    model_out["tbo"].append({
                        "check": check["name"],
                        "op": op,
                        "argv": _launch_argv(binary) + ["-m", "test", "-o", op, "-b", device],
                        "timeout_s": timeout,
                    })
        preview["models"][model_key] = model_out
    return preview

def _md_cell(value: Any) -> str:
    if value is None:
        text = ""
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    return text.replace("\n", " ").replace("|", "\\|").strip()

def render_markdown(result: dict[str, Any]) -> str:
    """Markdown report of a gate run: one table with model, check, status, value, threshold, details."""
    gate_name = result.get("gate", "")
    lines = [f"# Quality gate {gate_name}", ""]
    lines.append(f"- Time: {result.get('started', '')}")
    if result.get("out_dir"):
        lines.append(f"- Out: {result.get('out_dir')}")
    lines.append(f"- Status: {result.get('status', '')} (exit {result.get('exit_code', '')})")
    if result.get("reason"):
        lines.append(f"- Reason: {result['reason']}")
    if result.get("binary"):
        lines.append(f"- Binary: {result.get('binary')}")
    lines.append(f"- Report only: {'yes' if result.get('report_only') else 'no'}")
    if result.get("update_golden"):
        lines.append("- Update golden: yes")
    lines.append(f"- Wall: {float(result.get('wall_s') or 0.0):.1f}s")
    lines += [
        "",
        "| Model | Check | Status | Value | Threshold | Details |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model_key, model in (result.get("models") or {}).items():
        for entry in model.get("checks") or []:
            lines.append("| " + " | ".join([
                _md_cell(model_key),
                _md_cell(entry.get("name")),
                _md_cell(entry.get("status")),
                _md_cell(entry.get("value")),
                _md_cell(entry.get("threshold")),
                _md_cell(entry.get("details")),
            ]) + " |")
    lines.append("")
    return "\n".join(lines)

# --------------------------------------------------------------------------- #
# the gate run
# --------------------------------------------------------------------------- #
def run_gate(
    gate_id: str,
    *,
    models: Any = None,
    only: Any = None,
    ops: Any = None,
    update_golden: bool = False,
    note: str = "",
    force: bool = False,
    report_only: bool = False,
    ignore_events: bool = False,
    dry_run: bool = False,
    port: int = 0,
    echo: Callable[[str], None] = print,
    db: Any = None,
) -> dict[str, Any]:
    """Run a quality gate: preflight, arms, checks, KLD, ops; write gate.json and gate.md."""
    try:
        config = load_config(gate_id)
        model_keys, checks, selected_ops, pset, golden_dir = _select(
            config, models, only, ops
        )
    except GateError as exc:
        return {"status": "refused", "exit_code": 2, "problems": [str(exc)], "gate": str(gate_id)}
    gate_name = config["gate"]
    backend = config["backend"]
    base_result: dict[str, Any] = {"gate": gate_name, "backend": backend}
    if update_golden and not str(note or "").strip():
        return {
            **base_result, "status": "refused", "exit_code": 2,
            "problems": ["--update-golden requires a non-empty --note"],
        }
    if update_golden and not any(check["kind"] == "golden" for check in checks):
        return {
            **base_result, "status": "refused", "exit_code": 2,
            "problems": ["--update-golden requires the golden check to be selected"],
        }
    port_value = int(port or 0)
    if port_value <= 0:
        try:
            port_value = server.find_free_port()
        except RuntimeError as exc:
            return {**base_result, "status": "refused", "exit_code": 2, "problems": [str(exc)]}
    problems = procs.preflight(
        port_value,
        min_free_ram_mib=int(config.get("min_free_ram_mib", MIN_FREE_RAM_MIB)),
        programs=_preflight_programs(),
    )
    if problems:
        return {
            **base_result, "status": "refused", "exit_code": 2,
            "problems": list(problems),
        }
    arms_needed = _needed_arms(config, checks)
    stale = _stale_perplexity(config, checks)
    if stale and not dry_run:
        return {**base_result, "status": "refused", "exit_code": 2, "problems": [stale]}
    if dry_run:
        try:
            return _dry_run_payload(config, model_keys, checks, selected_ops, port_value)
        except GateError as exc:
            return {**base_result, "status": "refused", "exit_code": 2, "problems": [str(exc)]}
    plans: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        for model_key in model_keys:
            model_cfg = config["models"][model_key]
            resolved_model = kld.resolve_path(model_cfg["path"])
            for arm in arms_needed:
                plans[(model_key, arm["name"])] = _plan_arm(
                    config, arm, model_key, model_cfg, str(resolved_model), port_value
                )
    except GateError as exc:
        return {**base_result, "status": "refused", "exit_code": 2, "problems": [str(exc)]}

    own_db = False
    if db is None:
        try:
            db = record.open_db()
            own_db = True
        except Exception as exc:
            return {
                **base_result, "status": "error", "exit_code": 2,
                "problems": [f"cannot open run records: {exc}"],
            }
    try:
        out_dir = _make_out_dir(config)
        resolved_server = kld.resolve_path(config["server_binary"])
        first_model = model_keys[0]
        first_model_cfg = config["models"][first_model]
        rec_argv = None
        rec_env = None
        if arms_needed:
            first_plan = plans[(first_model, arms_needed[0]["name"])]
            rec_argv = first_plan["argv"]
            rec_env = first_plan["env"]
        rec: Any = None
        try:
            rec = db.start(
                "gate", backend, binary=resolved_server,
                model=kld.resolve_path(first_model_cfg["path"]), argv=rec_argv, env=rec_env,
                base_env=os.environ, path=out_dir, notes=f"gate {gate_name}",
            )
        except Exception as exc:
            echo(f"warning: run record not started: {exc}")
            rec = None
        started_mono = time.monotonic()
        result: dict[str, Any] = {
            "gate": gate_name,
            "backend": backend,
            "status": "ok",
            "exit_code": 0,
            "started": _now_iso(),
            "finished": None,
            "wall_s": None,
            "out_dir": str(out_dir),
            "record_uid": rec.uid if rec is not None else None,
            "binary": _display(resolved_server),
            "port": port_value,
            "report_only": bool(report_only),
            "update_golden": bool(update_golden),
            "models": {},
            "arms": {},
            "events_before": [],
            "events_during": [],
            "fatal_lines": [],
            "problems": [],
            "reason": None,
            "error": None,
        }
        before_alerts: list[dict[str, Any]] = []
        new_alerts: list[dict[str, Any]] = []
        fatal_lines: list[str] = []
        if rec is not None:
            before_alerts = lanes.alert_events(rec.events_before)
            if before_alerts:
                echo(
                    "warning: system events since the previous run: "
                    + "; ".join(lanes.format_event(event) for event in before_alerts)
                )
        result["events_before"] = before_alerts

        def add_fatal(lines: list[str]) -> None:
            for line in lines:
                if line not in fatal_lines:
                    fatal_lines.append(line)

        def check_events() -> str | None:
            nonlocal new_alerts
            if rec is None or ignore_events:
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

        state: dict[str, Any] = {"status": None, "reason": None, "error": None, "problems": []}
        settle_s = float(config.get("settle_s", SETTLE_S))
        try:
            for model_key in model_keys:
                model_cfg = config["models"][model_key]
                model_dir = out_dir / model_key
                model_dir.mkdir(parents=True, exist_ok=True)
                result["arms"][model_key] = {}
                arm_results: dict[str, dict[str, Any]] = {}
                if state["status"] is None:
                    reason = check_events()
                    if reason:
                        state["status"] = "interrupted"
                        state["reason"] = reason
                        state["error"] = reason
                for arm in arms_needed:
                    if state["status"] is not None:
                        break
                    plan = plans[(model_key, arm["name"])]
                    echo(f"gate {gate_name}: {model_key} arm {arm['name']}")
                    arm_data = _run_arm(
                        plan, pset, model_dir / f"{arm['name']}.server.log",
                        port_value, config, check_events,
                    )
                    arm_results[arm["name"]] = arm_data
                    responses_path = model_dir / f"{arm['name']}.responses.json"
                    try:
                        jsonio.write_json(responses_path, {
                            "model": model_key,
                            "arm": arm["name"],
                            "binary": arm_data["binary"],
                            "server_argv": arm_data["server_argv"],
                            "env_extra": arm_data["env_extra"],
                            "env_diff": arm_data["env_diff"],
                            "warmup_http": arm_data["warmup_http"],
                            "http": arm_data["http"],
                            "drafts": arm_data["drafts"],
                            "responses": arm_data["responses"],
                            "fatal_lines": arm_data["fatal_lines"],
                            "server_stop": arm_data["server_stop"],
                            "leftover": arm_data["leftover"],
                            "status": arm_data["status"],
                            "reason": arm_data["reason"],
                            "error": arm_data["error"],
                            "wall_s": arm_data["wall_s"],
                        })
                    except OSError as exc:
                        echo(f"warning: cannot write {responses_path}: {exc}")
                    result["arms"][model_key][arm["name"]] = {
                        "arm": arm["name"],
                        "server_argv": arm_data["server_argv"],
                        "env_extra": arm_data["env_extra"],
                        "env_diff": arm_data["env_diff"],
                        "warmup_http": arm_data["warmup_http"],
                        "http": arm_data["http"],
                        "drafts": arm_data["drafts"],
                        "timings": _arm_timings(arm_data),
                        "fatal_lines": arm_data["fatal_lines"],
                        "server_stop": arm_data["server_stop"],
                        "leftover": arm_data["leftover"],
                        "status": arm_data["status"],
                        "reason": arm_data["reason"],
                        "error": arm_data["error"],
                        "wall_s": arm_data["wall_s"],
                        "responses_file": _display(responses_path),
                    }
                    if arm_data["fatal_lines"]:
                        add_fatal(arm_data["fatal_lines"])
                    drafts_total = sum(
                        int(value or 0) for value in (arm_data.get("drafts") or {}).values()
                    )
                    echo(
                        f"  {arm['name']}: status={arm_data['status']} "
                        f"requests={len(arm_data['http'])}/{len(pset.items)} drafts={drafts_total}"
                    )
                    if arm_data["status"] == "interrupted":
                        message = (
                            arm_data.get("reason") or arm_data.get("error") or "arm interrupted"
                        )
                        state["status"] = "interrupted"
                        state["reason"] = message
                        state["error"] = message
                        break
                    if arm_data["status"] == "error":
                        message = arm_data.get("error") or f"arm {arm['name']} failed"
                        state["status"] = "error"
                        state["error"] = message
                        state["problems"].append(message)
                        break
                    _settle(settle_s, port_value)
                check_entries: list[dict[str, Any]] = []
                pending: tuple[int, dict[str, Any]] | None = None
                for check in checks:
                    kind = check["kind"]
                    stopped_text = str(state.get("error") or state.get("reason") or "gate stopped")
                    if kind == "kld":
                        if state["status"] is not None:
                            entry = _skipped_check(check, stopped_text, model_cfg, config)
                        else:
                            entry = _run_kld_check(
                                check, model_key, model_cfg, config, out_dir, db, echo,
                                ignore_events, report_only, state, check_events,
                            )
                    elif kind == "tbo":
                        if state["status"] is not None:
                            entry = _skipped_check(check, stopped_text, model_cfg, config)
                        else:
                            entry = _run_tbo_check(
                                check, model_key, config, out_dir, selected_ops, state,
                                check_events,
                            )
                    elif kind == "bitwise":
                        entry = _check_bitwise(check, arm_results, pset, report_only)
                    elif kind == "no_error":
                        arm_data, arm_err = _arm_ready(arm_results, check["arm"])
                        if arm_err or arm_data is None:
                            entry = _skipped_check(check, arm_err or "arm not run", model_cfg, config)
                        else:
                            entry = _check_no_error(
                                check, arm_data, arm_results, pset, report_only
                            )
                    elif kind == "golden":
                        if update_golden:
                            if state["status"] is not None:
                                entry = _skipped_check(check, stopped_text, model_cfg, config)
                            else:
                                arm_data, arm_err = _arm_ready(arm_results, check["arm"])
                                if arm_err or arm_data is None:
                                    entry = _skipped_check(
                                        check, arm_err or "arm not run", model_cfg, config
                                    )
                                else:
                                    pending = (len(check_entries), check)
                                    entry = {
                                        "name": check["name"], "kind": "golden",
                                        "status": "skipped", "value": "pending update",
                                        "threshold": "all match",
                                        "details": "golden update pending",
                                    }
                        else:
                            arm_data, arm_err = _arm_ready(arm_results, check["arm"])
                            if arm_err or arm_data is None:
                                entry = _skipped_check(
                                    check, arm_err or "arm not run", model_cfg, config
                                )
                            else:
                                entry = _check_golden(
                                    check, arm_data, pset, model_key, backend, golden_dir
                                )
                    else:
                        entry = _skipped_check(
                            check, f"unknown check kind {kind}", model_cfg, config
                        )
                    check_entries.append(entry)
                if pending is not None:
                    index, pending_check = pending
                    arm_data, arm_err = _arm_ready(arm_results, pending_check["arm"])
                    if state["status"] is not None:
                        check_entries[index] = _skipped_check(
                            pending_check,
                            str(state.get("error") or state.get("reason") or "gate stopped"),
                            model_cfg, config,
                        )
                    elif arm_data is None:
                        check_entries[index] = _skipped_check(
                            pending_check, arm_err or "arm not run", model_cfg, config
                        )
                    else:
                        others = [
                            item for i, item in enumerate(check_entries) if i != index
                        ]
                        check_entries[index] = _golden_update(
                            pending_check, arm_data, pset, model_key, model_cfg, config,
                            backend, golden_dir, db, force, str(note or "").strip(), others,
                        )
                for entry in check_entries:
                    echo(f"  {entry['name']}: {entry['status']} {entry['value']}".rstrip())
                model_status = "ok"
                if any(item["status"] in ("fail", "error") for item in check_entries):
                    model_status = "failed"
                if state["status"] is not None:
                    model_status = str(state["status"])
                result["models"][model_key] = {
                    "checks": check_entries,
                    "status": model_status,
                }
                if state["status"] is not None:
                    detail = state.get("error") or state.get("reason") or ""
                    echo(f"gate {gate_name}: {model_key} {model_status}: {detail}".rstrip(": "))
                    break
                echo(f"gate {gate_name}: {model_key} {model_status}")
            for model_key in model_keys:
                if model_key in result["models"]:
                    continue
                model_cfg = config["models"][model_key]
                reason_text = str(state.get("error") or state.get("reason") or "gate stopped")
                result["models"][model_key] = {
                    "checks": [
                        _skipped_check(check, reason_text, model_cfg, config)
                        for check in checks
                    ],
                    "status": str(state.get("status") or "skipped"),
                }
                result["arms"].setdefault(model_key, {})
        except Exception as exc:
            state["status"] = "error"
            state["error"] = f"gate failed: {exc!r}"
            state["problems"].append(state["error"])
            for model_key in model_keys:
                if model_key not in result["models"]:
                    model_cfg = config["models"][model_key]
                    result["models"][model_key] = {
                        "checks": [
                            _skipped_check(check, str(state["error"]), model_cfg, config)
                            for check in checks
                        ],
                        "status": "error",
                    }
                    result["arms"].setdefault(model_key, {})
        if state["status"] is not None:
            overall = str(state["status"])
            result["reason"] = state.get("reason")
            result["error"] = state.get("error")
        else:
            all_checks = [
                item for model in result["models"].values() for item in model["checks"]
            ]
            overall = (
                "failed"
                if any(item["status"] in ("fail", "error") for item in all_checks)
                else "ok"
            )
        result["status"] = overall
        result["exit_code"] = 0 if overall == "ok" else (1 if overall == "failed" else 2)
        result["fatal_lines"] = list(fatal_lines)
        result["events_before"] = before_alerts
        result["events_during"] = list(new_alerts)
        result["finished"] = _now_iso()
        result["wall_s"] = round(time.monotonic() - started_mono, 3)
        gate_problems = list(dict.fromkeys(str(item) for item in state["problems"]))
        if state.get("reason") and not gate_problems:
            gate_problems.append(str(state["reason"]))
        elif state.get("error") and not gate_problems:
            gate_problems.append(str(state["error"]))
        check_problems = [
            f"{key} {item['name']}: {item['status']}: {item['details']}"
            for key, model in result["models"].items()
            for item in model["checks"]
            if item["status"] in ("fail", "error")
        ]
        result["problems"] = gate_problems + [
            item for item in check_problems if item not in gate_problems
        ]
        markdown = render_markdown(result)
        try:
            jsonio.write_json(out_dir / "gate.json", result)
            (out_dir / "gate.md").write_text(markdown, encoding="utf-8", newline="\n")
        except OSError as exc:
            echo(f"warning: cannot write gate output: {exc}")
        if rec is not None:
            try:
                rec.finish(overall, exit_code=result["exit_code"], result=result)
            except Exception as exc:
                echo(f"warning: run record not finished: {exc}")
        return {**result, "markdown": markdown}
    finally:
        if own_db and db is not None:
            try:
                db.close()
            except Exception:
                pass
