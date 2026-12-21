"""KLD / PPL wrapper: the Python port of build_logs/d171-quality/ppl.ps1 and matrix.ps1.

One llama-perplexity run (base / kld / ppl) with the D171 flags, a resumable quality matrix
(D171: upstream base, upstream -ub 512 noise floor, fork KV f16 and f8_e4m3) and the run
records (out_dir/<name>.log + .json, out_dir/summary.md). No GPU discovery happens here;
preflight uses process existence only. Driver-safety rules of AGENTS.md apply to callers.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Iterable

from . import jsonio, lanes, paths, procs, record as run_record, runenv, server, sysinfo

DEFAULT_DATA = "build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw"
DEFAULT_OUT_DIR = "build_logs/lab/kld"
DEFAULT_BASE_DIR = "build_logs/kld-base"
DEFAULT_MATRIX_OUT = "build_logs/lab/matrix"
BASE_MIN_FREE_BYTES = 20 * 1024**3  # a 3x16K base is ~12 GiB (D171); keep 20 GiB free

# Binaries per impl, relative to the repository root unless absolute; `bin` overrides.
# Source: ppl.ps1 switch ($Impl) and the D162/R173 notes.
IMPL_BINARIES: dict[str, str] = {
    "fork": "build-vulkan-gcc16/bin/llama-perplexity.exe",
    "upstream": str(paths.UPSTREAM_DIR / "build-vulkan" / "bin" / "llama-perplexity.exe"),
    "rocm": "build-rocm102/bin/llama-perplexity.exe",
}

# Per-impl argv rules as data, from ppl.ps1:
# - upstream has no automatic PLE placement; the fork keeps the table on the CPU by default
#   (D162), so upstream needs -ot per_layer_token_embd=CPU on Qwen4 models (R173);
# - rocm rewrites a Vulkan device list to the two ROCm cards in the production order (R173 P5).
IMPL_RULES: dict[str, dict[str, Any]] = {
    "fork": {},
    "upstream": {"ot_model_regex": r"Qwen4", "ot": "per_layer_token_embd=CPU"},
    "rocm": {"dev_rewrite": (r"Vulkan", "ROCm1,ROCm0")},
}

# Lines ppl.ps1 prints from the perplexity output (its Where-Object filter, including the
# exclusion of "estimate for" progress lines).
ECHO_RE = re.compile(
    r"Final estimate|Mean PPL|Mean    ln|Mean\s+KLD|Maximum KLD|99\.9%|99\.0%|Median KLD|"
    r"Same top|RMS|perplexity: "
)
ECHO_EXCLUDE_RE = re.compile(r"estimate for")


@dataclass
class PerplexityRun:
    name: str
    impl: str  # fork | upstream | rocm
    model: str
    mode: str  # base | kld | ppl
    base: str = ""  # file NAME of the base inside base_dir
    ctx: int = 16384
    chunks: int = 3
    dev: str = "Vulkan1,Vulkan0"
    ts: str = "1,1"
    kv: str = "f16"
    b: int = 2048
    ub: int = 1024
    threads: int = 8
    env: dict[str, str] = field(default_factory=dict)
    extra: list[str] = field(default_factory=list)
    bin: str = ""  # override binary (absolute, or relative to the repository root)
    data: str = DEFAULT_DATA
    base_dir: str = DEFAULT_BASE_DIR


def resolve_path(value: str | Path) -> Path:
    """Resolve a path relative to the repository root unless it is absolute."""
    path = Path(value)
    if path.is_absolute():
        return path
    return paths.ROOT / path


def binary_path(run: PerplexityRun) -> Path:
    if run.bin:
        return resolve_path(run.bin)
    if run.impl not in IMPL_BINARIES:
        raise ValueError(f"unknown impl: {run.impl!r}")
    return resolve_path(IMPL_BINARIES[run.impl])


def base_file(run: PerplexityRun) -> Path:
    """Path of the KLD base file (base_dir / base); empty when no base name is set."""
    if not run.base:
        return Path("")
    if "\\" in run.base_dir:
        joined = run.base_dir.rstrip("\\/") + "\\" + run.base
    else:
        joined = run.base_dir.rstrip("/") + "/" + run.base if run.base_dir else run.base
    return resolve_path(joined)


def _base_arg(run: PerplexityRun) -> str:
    """Base path as it appears in argv (same spelling as ppl.ps1's "$dir/$Base")."""
    if "\\" in run.base_dir:
        joined = run.base_dir.rstrip("\\/") + "\\" + run.base
    else:
        joined = run.base_dir.rstrip("/") + "/" + run.base if run.base_dir else run.base
    return joined


def _parse_extra(text: str) -> list[str]:
    """Split ppl.ps1's -Extra: quoted tokens survive, whitespace separates the rest."""
    return [a or b or c for a, b, c in re.findall(r"'([^']*)'|\"([^\"]*)\"|(\S+)", text)]


def build_argv(run: PerplexityRun) -> list[str]:
    """The llama-perplexity arguments of ppl.ps1 (without the binary), in the same order."""
    dev = run.dev
    rules = IMPL_RULES.get(run.impl, {})
    rewrite = rules.get("dev_rewrite")
    if rewrite is not None and dev.lower().startswith(str(rewrite[0]).lower()):
        dev = str(rewrite[1])
    argv: list[str] = [
        "-m", run.model,
        "-f", run.data,
        "-c", str(run.ctx),
        "--chunks", str(run.chunks),
        "-b", str(run.b),
        "-ub", str(run.ub),
        "-fa", "on",
        "-ctk", run.kv,
        "-ctv", run.kv,
        "-ngl", "999",
        "-dev", dev,
        "-sm", "layer",
        "-ts", run.ts,
        "-t", str(run.threads),
        "-fit", "off",
    ]
    pattern = rules.get("ot_model_regex")
    if pattern and re.search(str(pattern), run.model, re.IGNORECASE):
        argv += ["-ot", str(rules["ot"])]
    if run.mode == "base":
        argv += ["--kl-divergence-base", _base_arg(run)]
    elif run.mode == "kld":
        argv += ["--kl-divergence-base", _base_arg(run), "--kl-divergence"]
    if run.extra:
        argv += [str(part) for part in run.extra]
    return argv


def run_env(run: PerplexityRun, binary: str | Path) -> dict[str, str]:
    """Child env: toolchain PATH from labkit.runenv plus ppl.ps1's two env rules.

    ppl.ps1 always set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1; runenv does that for Vulkan
    builds, so keep it for rocm (and every impl) here. run.env overrides it.
    """
    extra: dict[str, str | None] = {"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"}
    for key, value in run.env.items():
        extra[str(key)] = None if value is None else str(value)
    return runenv.runtime_env(binary, extra=extra)


def is_echo_line(line: str) -> bool:
    return bool(ECHO_RE.search(line)) and not ECHO_EXCLUDE_RE.search(line)


# --------------------------------------------------------------------------- #
# output parsing
# --------------------------------------------------------------------------- #
_NUM = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
_PM = r"\s*±\s*"
_FINAL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*" + _NUM + r"\s*\+/-\s*" + _NUM)
_CHUNKS_RE = re.compile(
    r"(?:calculating perplexity over|computing over)\s+(\d+)\s+chunks,\s*n_ctx=(\d+)"
)
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("mean_ppl_q", re.compile(r"Mean PPL\(Q\)\s*:\s*" + _NUM + _PM + _NUM)),
    ("mean_ppl_base", re.compile(r"Mean PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM)),
    ("mean_ln_ppl_ratio", re.compile(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*" + _NUM + _PM + _NUM)),
    ("mean_ppl_ratio", re.compile(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM)),
    ("mean_ppl_diff", re.compile(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM)),
    ("mean_kld", re.compile(r"Mean\s+KLD\s*:\s*" + _NUM + _PM + _NUM)),
    ("maximum_kld", re.compile(r"Maximum KLD\s*:\s*" + _NUM)),
    ("kld_p999", re.compile(r"99\.9%\s+KLD\s*:\s*" + _NUM)),
    ("kld_p990", re.compile(r"99\.0%\s+KLD\s*:\s*" + _NUM)),
    ("median_kld", re.compile(r"Median\s+KLD\s*:\s*" + _NUM)),
    ("delta_p_p999", re.compile(r"99\.9%\s+Δp\s*:\s*" + _NUM + r"%?")),
    ("delta_p_p990", re.compile(r"99\.0%\s+Δp\s*:\s*" + _NUM + r"%?")),
    ("rms_delta_p", re.compile(r"RMS Δp\s*:\s*" + _NUM + _PM + _NUM)),
    ("same_top_p", re.compile(r"Same top p\s*:\s*" + _NUM + _PM + _NUM)),
]


def parse_output(text: str) -> dict[str, float]:
    """Parse the numbers ppl.ps1 printed from the perplexity output; missing ones are absent."""
    metrics: dict[str, float] = {}
    final = _FINAL_RE.search(text)
    if final:
        metrics["ppl"] = float(final.group(1))
        metrics["ppl_err"] = float(final.group(2))
    for key, pattern in _PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        metrics[key] = float(match.group(1))
        if match.lastindex and match.lastindex >= 2:
            metrics[key + "_err"] = float(match.group(2))
    chunks = _CHUNKS_RE.search(text)
    if chunks:
        metrics["n_chunks"] = int(chunks.group(1))
        metrics["n_ctx"] = int(chunks.group(2))
    return metrics


def expected_metric(mode: str) -> str:
    return "ppl" if mode in ("base", "ppl") else "mean_kld"


def _now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _preflight_programs() -> tuple[str, ...]:
    """GPU programs that block a run; tests monkeypatch this to an empty tuple."""
    return procs.GPU_PROGRAMS


def _existing_parent(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def _free_bytes(path: Path) -> int:
    try:
        return int(shutil.disk_usage(_existing_parent(path)).free)
    except OSError:
        return 0


def _gib(value: int) -> str:
    return f"{value / 1024**3:.1f} GiB"


def _run_problems(run: PerplexityRun, binary: Path) -> list[str]:
    problems: list[str] = []
    if run.impl not in IMPL_BINARIES:
        problems.append(f"unknown impl: {run.impl!r}")
    if run.mode not in ("base", "kld", "ppl"):
        problems.append(f"unknown mode: {run.mode!r}")
    if not binary.is_file():
        problems.append(f"binary not found: {binary}")
    model = resolve_path(run.model)
    if not model.is_file():
        problems.append(f"model not found: {model}")
    data = resolve_path(run.data)
    if not data.is_file():
        problems.append(f"data file not found: {data}")
    if run.mode == "base":
        if not run.base:
            problems.append("base name is empty (required for mode base)")
        else:
            base_dir = resolve_path(run.base_dir)
            free = _free_bytes(base_dir)
            if free < BASE_MIN_FREE_BYTES:
                problems.append(
                    f"free disk space on {_existing_parent(base_dir)} is {_gib(free)}, "
                    f"a KLD base needs at least {_gib(BASE_MIN_FREE_BYTES)}"
                )
    elif run.mode == "kld":
        if not run.base:
            problems.append("base name is empty (required for mode kld)")
        else:
            base = base_file(run)
            if not base.is_file():
                problems.append(f"KLD base file not found: {base}")
    return problems


def _base_result(
    run: PerplexityRun,
    binary: Path,
    argv: list[str],
    env: dict[str, str],
    *,
    status: str,
    problems: list[str] | None = None,
) -> dict[str, Any]:
    model = resolve_path(run.model)
    base = base_file(run) if run.base else Path("")
    try:
        model_bytes: int | None = model.stat().st_size
    except OSError:
        model_bytes = None
    return {
        "name": run.name,
        "impl": run.impl,
        "mode": run.mode,
        "binary": str(binary),
        "argv": argv,
        "env_diff": runenv.env_diff(os.environ, env),
        "started": None,
        "finished": None,
        "wall_s": None,
        "exit_code": None,
        "status": status,
        "metrics": {},
        "fatal_lines": [],
        "base": str(base) if run.base else "",
        "model": str(model),
        "model_bytes": model_bytes,
        "problems": list(problems or []),
    }


def _cell_command(binary: Path, argv: list[str]) -> list[str]:
    """Exact child command: the binary, or this Python for a .py perplexity stand-in."""
    if str(binary).lower().endswith(".py"):
        return [sys.executable, str(binary)] + argv
    return [str(binary)] + argv

def _record_payload(result: dict[str, Any]) -> dict[str, Any]:
    """The compact result stored in the run record: metrics plus stop details."""
    payload: dict[str, Any] = {"metrics": dict(result.get("metrics") or {})}
    for key in ("problems", "fatal_lines", "reason", "error"):
        if result.get(key):
            payload[key] = result[key]
    return payload

def _finish_record(
    rec: Any, status: str, exit_code: int | None, payload: dict[str, Any],
    echo: Callable[[str], None],
) -> None:
    if rec is None:
        return
    try:
        rec.finish(status, exit_code=exit_code, result=payload)
    except Exception as exc:
        echo(f"warning: run record not finished: {exc}")

def run_one(
    run: PerplexityRun,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
    lane: str | None = None,
    db: Any = None,
    ignore_events: bool = False,
) -> dict[str, Any]:
    """Run one perplexity process, write out_dir/<name>.log and .json, return the record."""
    binary = binary_path(run)
    argv = build_argv(run)
    env = run_env(run, binary)
    result = _base_result(run, binary, argv, env, status="dry-run")

    if dry_run:
        return result

    out_path = Path(out_dir)
    cell_path = out_path / f"{run.name}.json"
    command = _cell_command(binary, argv)

    own_db: Any = None
    rec: Any = None
    try:
        if db is None:
            own_db = run_record.open_db()
            db = own_db
        rec = db.start(
            "kld", run.name, lane=lane, binary=binary, model=resolve_path(run.model),
            argv=command, env=env, base_env=os.environ, path=cell_path,
        )
        result["record_uid"] = rec.uid
    except Exception as exc:
        echo(f"warning: run record not started: {exc}")
        rec = None

    try:
        problems = procs.preflight(programs=_preflight_programs())
        problems += _run_problems(run, binary)
        if problems:
            result["status"] = "refused"
            result["problems"] = problems
            jsonio.write_json(cell_path, result)
            _finish_record(rec, "refused", None, _record_payload(result), echo)
            return result

        out_path.mkdir(parents=True, exist_ok=True)
        if run.mode == "base":
            base_file(run).parent.mkdir(parents=True, exist_ok=True)
        log_path = out_path / f"{run.name}.log"

        started = _now_iso()
        t0 = time.monotonic()
        fatal_lines: list[str] = []
        with open(log_path, "w", encoding="utf-8", errors="replace", newline="\n") as log_fh:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                cwd=str(paths.ROOT),
            )
            assert proc.stdout is not None
            echo_ok = True
            try:
                for line in proc.stdout:
                    log_fh.write(line)
                    log_fh.flush()
                    if echo_ok and is_echo_line(line):
                        try:
                            echo(line.rstrip("\r\n"))
                        except Exception as exc:  # a console that cannot print must not stop the run
                            echo_ok = False
                            log_fh.write(f"[lab] console echo disabled: {exc!r}\n")
                    if server.fatal_line(line):
                        fatal_lines.append(line.rstrip("\r\n"))
            finally:
                # Never kill a GPU process during a run. If anything above failed, keep draining its
                # output into the log until it ends, so it neither blocks on a full pipe nor runs on
                # orphaned (2026-12-21: an echo error left llama-perplexity running without its parent).
                if proc.poll() is None:
                    try:
                        for line in proc.stdout:
                            log_fh.write(line)
                    except Exception:
                        pass
                proc.stdout.close()
                exit_code = proc.wait()
        wall_s = round(time.monotonic() - t0, 3)

        metrics = parse_output(jsonio.read_text_any(log_path))
        expected = expected_metric(run.mode)
        reason: str | None = None
        if not ignore_events and rec is not None:
            try:
                fresh = lanes.new_alert_events(rec.new_events(), rec.events_before)
            except Exception:
                fresh = []
            if fresh:
                reason = f"new system event: {lanes.format_event(fresh[0])}"
                result["events_during"] = fresh
        if fatal_lines:
            status = "interrupted"
        elif exit_code != 0:
            status = "failed"
        elif expected not in metrics:
            status = "failed"
        elif reason:
            status = "interrupted"
        else:
            status = "ok"

        result.update(
            {
                "started": started,
                "finished": _now_iso(),
                "wall_s": wall_s,
                "exit_code": exit_code,
                "status": status,
                "metrics": metrics,
                "fatal_lines": fatal_lines,
            }
        )
        if reason:
            result["reason"] = reason
            result["error"] = reason
        if status == "failed" and exit_code == 0:
            result["problems"] = [f"expected metric {expected!r} was not parsed from {log_path}"]
        jsonio.write_json(cell_path, result)
        _finish_record(rec, status, exit_code, _record_payload(result), echo)
        return result
    except BaseException as exc:
        if rec is not None and not getattr(rec, "done", False):
            try:
                rec.finish("error", result={"error": repr(exc)})
            except Exception:
                pass
        raise
    finally:
        if own_db is not None:
            try:
                own_db.close()
            except Exception:
                pass


RUN_FIELDS = {item.name for item in fields(PerplexityRun)}


def matrix_path(matrix_id: str) -> Path:
    if matrix_id.endswith(".json") or "/" in matrix_id or "\\" in matrix_id:
        path = Path(matrix_id)
        if not path.is_absolute():
            cwd_candidate = Path.cwd() / path
            path = cwd_candidate if cwd_candidate.exists() else paths.ROOT / path
        return path
    return paths.ROOT / "configs" / "lab" / "matrices" / f"{matrix_id}.json"


def load_matrix(matrix_id: str) -> dict[str, Any]:
    path = matrix_path(matrix_id)
    try:
        cfg = jsonio.read_json(path)
    except FileNotFoundError:
        raise ValueError(f"matrix config not found: {path}") from None
    except (OSError, ValueError) as exc:
        raise ValueError(f"matrix config {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"matrix config {path}: top level must be an object")
    if not isinstance(cfg.get("models"), dict) or not cfg["models"]:
        raise ValueError(f"matrix config {path}: models must be a non-empty object")
    if not isinstance(cfg.get("cells"), list) or not cfg["cells"]:
        raise ValueError(f"matrix config {path}: cells must be a non-empty list")
    cfg.setdefault("matrix", Path(path).stem)
    return cfg


def _template(text: str, model_key: str) -> str:
    return text.replace("{model}", model_key)


def expand_matrix(cfg: dict[str, Any], only: str | Iterable[str] | None = None) -> list[PerplexityRun]:
    """Expand the matrix cells in config order: each model, every cell with {model} substituted."""
    if isinstance(only, str):
        only_list: list[str] | None = [part.strip() for part in only.split(",") if part.strip()]
    elif only is None:
        only_list = None
    else:
        only_list = [str(part) for part in only]
    models = cfg["models"]
    if only_list is not None:
        unknown = [key for key in only_list if key not in models]
        if unknown:
            raise ValueError(f"unknown model(s) in only: {', '.join(unknown)}")
    base_name = str(cfg.get("base_name", "{model}.kld"))
    data = cfg.get("data", DEFAULT_DATA)
    base_dir = str(cfg.get("base_dir") or DEFAULT_BASE_DIR)
    defaults = dict(cfg.get("defaults") or {})
    binaries = dict(cfg.get("binaries") or {})
    matrix_name = cfg.get("matrix", "matrix")
    runs: list[PerplexityRun] = []
    for model_key, model_path in models.items():
        if only_list is not None and model_key not in only_list:
            continue
        for cell in cfg["cells"]:
            if not isinstance(cell, dict) or "name" not in cell:
                raise ValueError(f"matrix {matrix_name}: bad cell {cell!r}")
            values: dict[str, Any] = {"data": data, "base_dir": base_dir}
            for source in (defaults, cell):
                for key, value in source.items():
                    if key not in RUN_FIELDS:
                        raise ValueError(f"matrix {matrix_name}: unknown run field {key!r}")
                    if key == "env" and isinstance(value, dict):
                        merged = dict(values.get("env") or {})
                        merged.update(value)
                        values["env"] = merged
                    else:
                        values[key] = value
            values.setdefault("impl", "fork")
            values.setdefault("mode", "kld")
            if "base" in cell:
                values["base"] = _template(str(cell["base"]), model_key)
            elif values["mode"] != "ppl":
                values["base"] = _template(base_name, model_key)
            values["name"] = _template(str(cell["name"]), model_key)
            values["model"] = str(model_path)
            impl = values["impl"]
            if not values.get("bin") and impl in binaries:
                values["bin"] = binaries[impl]
            runs.append(PerplexityRun(**values))
    return runs


def upstream_head(upstream_dir: str | Path | None = None) -> str:
    """HEAD commit of the upstream checkout ('' when git fails or the folder is absent)."""
    repo = Path(upstream_dir) if upstream_dir is not None else paths.UPSTREAM_DIR
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def read_record(out_dir: str | Path, name: str) -> dict[str, Any] | None:
    path = Path(out_dir) / f"{name}.json"
    try:
        record = jsonio.read_json(path)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _model_keys_by_path(cfg: dict[str, Any]) -> dict[str, str]:
    return {str(path): key for key, path in cfg["models"].items()}


def write_summary(
    out_dir: str | Path,
    cfg: dict[str, Any],
    entries: list[tuple[str, PerplexityRun, dict[str, Any] | None]],
) -> Path:
    """Write out_dir/summary.md from the cell records (one row per cell)."""
    lines = [f"# {cfg.get('matrix', 'matrix')}", ""]
    if cfg.get("description"):
        lines += [str(cfg["description"]), ""]
    lines += [
        "| Model | Cell | Impl | Mode | Status | PPL (base) | Mean KLD | 99.9% KLD | Same top p | Wall s |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_key, run, record in entries:
        record = record or {}
        metrics = record.get("metrics") or {}
        status = record.get("status", "pending")

        def pair(key: str, err_key: str, spec: str) -> str:
            if key not in metrics:
                return ""
            text = format(float(metrics[key]), spec)
            if err_key in metrics:
                text += " ± " + format(float(metrics[err_key]), spec)
            return text

        ppl = pair("ppl", "ppl_err", ".4f")
        kld = pair("mean_kld", "mean_kld_err", ".6f")
        p999 = format(float(metrics["kld_p999"]), ".6f") if "kld_p999" in metrics else ""
        top = ""
        if "same_top_p" in metrics:
            top = format(float(metrics["same_top_p"]), ".3f")
            if "same_top_p_err" in metrics:
                top += " ± " + format(float(metrics["same_top_p_err"]), ".3f")
            top += " %"
        wall = record.get("wall_s")
        wall_text = f"{float(wall):.1f}" if isinstance(wall, (int, float)) else ""
        lines.append(
            f"| {model_key} | {run.name} | {run.impl} | {run.mode} | {status} | "
            f"{ppl} | {kld} | {p999} | {top} | {wall_text} |"
        )
    lines.append("")
    path = Path(out_dir) / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def _skipped_record(run: PerplexityRun, message: str) -> dict[str, Any]:
    binary = binary_path(run)
    record = _base_result(
        run, binary, build_argv(run), run_env(run, binary), status="skipped", problems=[message]
    )
    record["reason"] = message
    return record

def _interrupted_record(run: PerplexityRun, reason: str) -> dict[str, Any]:
    """Cell record for a cell that was not started because of a new system event."""
    binary = binary_path(run)
    record = _base_result(
        run, binary, build_argv(run), run_env(run, binary),
        status="interrupted", problems=[reason],
    )
    record["reason"] = reason
    record["error"] = reason
    return record

def _write_static_cell(
    run: PerplexityRun,
    out_dir: Path,
    result: dict[str, Any],
    *,
    lane: str | None,
    db: Any,
    echo: Callable[[str], None],
) -> None:
    """Write the cell JSON and its kld run record for a cell that did not start a process."""
    binary = binary_path(run)
    argv = build_argv(run)
    env = run_env(run, binary)
    cell_path = out_dir / f"{run.name}.json"
    own = False
    try:
        if db is None:
            db = run_record.open_db()
            own = True
        rec = db.start(
            "kld", run.name, lane=lane, binary=binary, model=resolve_path(run.model),
            argv=_cell_command(binary, argv), env=env, base_env=os.environ, path=cell_path,
        )
        result["record_uid"] = rec.uid
        jsonio.write_json(cell_path, result)
        rec.finish(
            str(result.get("status") or "error"), exit_code=None,
            result=_record_payload(result),
        )
    except Exception as exc:
        echo(f"warning: run record not written for {run.name}: {exc}")
        jsonio.write_json(cell_path, result)
    finally:
        if own and db is not None:
            try:
                db.close()
            except Exception:
                pass

def run_matrix(
    cfg: dict[str, Any],
    only: str | Iterable[str] | None = None,
    cells: str | Iterable[str] | None = None,
    dry_run: bool = False,
    force: bool = False,
    keep_base: bool | None = None,
    echo: Callable[[str], None] = print,
    ignore_events: bool = False,
    db: Any = None,
) -> dict[str, Any]:
    """Run the quality matrix: resumable cells, base files, stop on device loss or events."""
    runs = expand_matrix(cfg, only)
    if cells is not None:
        if isinstance(cells, str):
            names = [part.strip() for part in cells.split(",") if part.strip()]
        else:
            names = [str(part) for part in cells]
        known = {run.name for run in runs}
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(f"unknown cell(s): {', '.join(unknown)}")
        wanted = set(names)
        runs = [run for run in runs if run.name in wanted]

    matrix_name = str(cfg.get("matrix", "matrix"))
    out_dir = resolve_path(cfg.get("out_dir") or f"{DEFAULT_MATRIX_OUT}/{matrix_name}")
    keep = bool(cfg.get("keep_base", False)) if keep_base is None else bool(keep_base)

    if dry_run:
        for run in runs:
            record = run_one(run, out_dir, dry_run=True, echo=echo)
            existing = read_record(out_dir, run.name) or {}
            state = existing.get("status", "pending")
            echo(f"[{run.name}] status=dry-run ({state}) binary={record['binary']}")
            echo("  argv: " + " ".join(record["argv"]))
            echo("  env: " + json.dumps(record["env_diff"], ensure_ascii=False))
        return {"status": "ok", "out_dir": str(out_dir), "cells": [], "problems": []}

    upstream_commit = str(cfg.get("upstream_commit") or "")
    if upstream_commit and any(run.impl == "upstream" for run in runs):
        head = upstream_head()
        if not head.startswith(upstream_commit):
            problem = (
                f"upstream checkout HEAD {head or 'unknown'} does not start with "
                f"{upstream_commit} ({paths.UPSTREAM_DIR})"
            )
            echo("matrix: " + problem)
            return {
                "status": "refused",
                "out_dir": str(out_dir),
                "cells": [],
                "problems": [problem],
            }

    model_keys = _model_keys_by_path(cfg)
    groups: list[tuple[str, list[PerplexityRun]]] = []
    for run in runs:
        key = model_keys.get(run.model, Path(run.model).stem)
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(run)

    matrix_started = _now_iso()
    own_db = False
    if db is None:
        try:
            db = run_record.open_db()
            own_db = True
        except Exception as exc:
            echo(f"warning: run records are unavailable: {exc}")
            db = None
    results: list[dict[str, Any]] = []
    stop: tuple[str, list[str]] | None = None
    try:
        for model_key, bucket in groups:
            if stop is not None:
                break
            base_cell = next((run for run in bucket if run.mode == "base"), None)
            base_failed = False
            for run in bucket:
                if stop is not None:
                    break
                if base_failed and run is not base_cell:
                    message = f"skipped: base cell {base_cell.name} failed"
                    echo(f"[{run.name}] {message}")
                    cell_record = _skipped_record(run, message)
                    _write_static_cell(
                        run, out_dir, cell_record, lane=matrix_name, db=db, echo=echo
                    )
                    results.append(cell_record)
                    continue
                existing = None if force else read_record(out_dir, run.name)
                if existing is not None and existing.get("status") == "ok":
                    echo(f"[{run.name}] ok before, skipped")
                    results.append(existing)
                    continue
                if not ignore_events:
                    events = lanes.alert_events(sysinfo.system_events(matrix_started))
                    if events:
                        reason = f"new system event: {lanes.format_event(events[0])}"
                        echo(f"[{run.name}] interrupted: {reason}")
                        cell_record = _interrupted_record(run, reason)
                        _write_static_cell(
                            run, out_dir, cell_record, lane=matrix_name, db=db, echo=echo
                        )
                        results.append(cell_record)
                        stop = ("interrupted", [reason])
                        break
                echo(f"[{run.name}] {run.impl} {run.mode} model={model_key}")
                result = run_one(
                    run, out_dir, echo=echo, lane=matrix_name, db=db,
                    ignore_events=ignore_events,
                )
                results.append(result)
                status = str(result.get("status"))
                echo(
                    f"[{run.name}] status={status} exit={result.get('exit_code')} "
                    f"wall={result.get('wall_s')}s"
                )
                if status in ("interrupted", "refused"):
                    problems = list(result.get("problems") or [])
                    problems += list(result.get("fatal_lines") or [])
                    stop = (status, problems or [f"cell {run.name} was {status}"])
                    break
                if status == "failed" and base_cell is not None and run.name == base_cell.name:
                    base_failed = True
            if stop is not None:
                break
            if base_cell is not None:
                base_path = base_file(base_cell)
                if keep:
                    echo(f"[{model_key}] kept base file {base_path}")
                elif base_path.is_file():
                    try:
                        base_path.unlink()
                        echo(f"[{model_key}] deleted base file {base_path} (use --keep-base to keep it)")
                    except OSError as exc:
                        echo(f"[{model_key}] could not delete base file {base_path}: {exc}")
                else:
                    echo(f"[{model_key}] base file not present: {base_path}")
    finally:
        if own_db and db is not None:
            try:
                db.close()
            except Exception:
                pass

    entries: list[tuple[str, PerplexityRun, dict[str, Any] | None]] = []
    for run in runs:
        key = model_keys.get(run.model, Path(run.model).stem)
        entries.append((key, run, read_record(out_dir, run.name)))
    summary_path = write_summary(out_dir, cfg, entries)

    if stop is not None:
        overall, problems = stop
    elif any(str(item.get("status")) == "failed" for item in results):
        overall, problems = "failed", []
    else:
        overall, problems = "ok", []
    return {
        "status": overall,
        "out_dir": str(out_dir),
        "cells": results,
        "problems": problems,
        "summary": str(summary_path),
    }
