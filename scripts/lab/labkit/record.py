"""SQLite run record: one row per run with environment, events and result.

Default database: build_logs/lab/runs.sqlite (override with LAB_RUNS_DB).
Result shapes stored in result_json:
  lane: {"levels": [{"level", "prompt_n", "prefill_tps", "decode_tps",
                    "draft_n", "draft_n_accepted"}],
         "answers": [{"name", "correct", "response_sha256"}]}
  bench2: {"levels": [the same level keys, one per single-level row]}
  kld: {"metrics": {... kld.parse_output keys: mean_kld, kld_p999,
                    same_top_p, ppl, ...}}
A RunRecord used as a context manager marks an exception as status 'error'
(result {"error": repr(exc)}) and re-raises; a row left 'running' means the
process died before finishing.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import socket
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import argv as argv_mod
from . import paths, runenv, sysinfo

SCHEMA_VERSION = 1
DEFAULT_DB_REL = Path("build_logs") / "lab" / "runs.sqlite"
RUN_KINDS = ("lane", "kld", "bench2", "ab", "agent", "longctx", "other")

_SCHEMA_COLUMNS: dict[str, str] = {
    "id": "INTEGER",
    "uid": "TEXT",
    "kind": "TEXT",
    "name": "TEXT",
    "lane": "TEXT",
    "started": "TEXT",
    "finished": "TEXT",
    "status": "TEXT",
    "exit_code": "INTEGER",
    "commit_sha": "TEXT",
    "dirty": "INTEGER",
    "diff_sha": "TEXT",
    "binary": "TEXT",
    "binary_sha": "TEXT",
    "build_kind": "TEXT",
    "driver": "TEXT",
    "model": "TEXT",
    "model_bytes": "INTEGER",
    "argv_json": "TEXT",
    "env_json": "TEXT",
    "tuning": "TEXT",
    "tuning_json": "TEXT",
    "sensors_json": "TEXT",
    "events_before_json": "TEXT",
    "events_during_json": "TEXT",
    "result_json": "TEXT",
    "path": "TEXT",
    "host": "TEXT",
    "notes": "TEXT",
}
_HASH_COLUMNS: dict[str, str] = {
    "path": "TEXT",
    "size": "INTEGER",
    "mtime_ns": "INTEGER",
    "sha256": "TEXT",
}
_HASHES_DDL = (
    "CREATE TABLE IF NOT EXISTS file_hashes ("
    "path TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, "
    "sha256 TEXT NOT NULL, PRIMARY KEY (path, size, mtime_ns))"
)
_META_DDL = "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"

def _runs_ddl() -> str:
    extras = {"id": " PRIMARY KEY", "uid": " UNIQUE"}
    columns = ", ".join(
        f"{name} {kind}{extras.get(name, '')}"
        for name, kind in _SCHEMA_COLUMNS.items()
    )
    return f"CREATE TABLE IF NOT EXISTS runs ({columns})"

def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, kind in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")

def _migrate(conn: sqlite3.Connection) -> None:
    conn.execute(_META_DDL)
    conn.execute(_runs_ddl())
    conn.execute(_HASHES_DDL)
    _add_missing_columns(conn, "runs", _SCHEMA_COLUMNS)
    _add_missing_columns(conn, "file_hashes", _HASH_COLUMNS)
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    version = 0
    if row is not None and str(row[0]).isdigit():
        version = int(row[0])
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"runs database schema {version} is newer than supported {SCHEMA_VERSION}"
        )
    if version < SCHEMA_VERSION:
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
    conn.commit()

def _loads(value: str | None) -> Any:
    if value is None or value == "":
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None

def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)

def default_db_path() -> Path:
    override = os.environ.get("LAB_RUNS_DB", "").strip()
    if override:
        return Path(override)
    return paths.ROOT / DEFAULT_DB_REL

class HashCache:
    """sqlite-backed file hash cache keyed by (path, size, mtime_ns)."""

    def __init__(self, db: "RunDB") -> None:
        self._db = db

    def get(self, key: tuple[str, int, int]) -> str | None:
        path, size, mtime_ns = key
        row = self._db.conn.execute(
            "SELECT sha256 FROM file_hashes WHERE path = ? AND size = ? AND mtime_ns = ?",
            (path, int(size), int(mtime_ns)),
        ).fetchone()
        return str(row[0]) if row is not None else None

    def put(self, key: tuple[str, int, int], sha256: str) -> None:
        path, size, mtime_ns = key
        with self._db.conn:
            self._db.conn.execute(
                "INSERT OR REPLACE INTO file_hashes (path, size, mtime_ns, sha256) "
                "VALUES (?, ?, ?, ?)",
                (path, int(size), int(mtime_ns), str(sha256)),
            )

class RunDB:
    """The runs database: start/finish runs and query them back."""

    def __init__(self, path: str | Path, root: str | Path | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(root) if root is not None else paths.ROOT
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        try:
            _migrate(self.conn)
        except BaseException:
            self.conn.close()
            raise
        self.hash_cache = HashCache(self)

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "RunDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def _events_baseline(self, now: dt.datetime) -> str:
        row = self.conn.execute(
            "SELECT finished FROM runs WHERE finished IS NOT NULL AND finished != '' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is not None and row[0]:
            return str(row[0])
        return (now - dt.timedelta(days=7)).isoformat(timespec="seconds")

    @staticmethod
    def _driver_summary() -> dict[str, Any]:
        try:
            info = sysinfo.driver_info()
        except Exception:
            return {}
        summary = info.get("summary") if isinstance(info, dict) else None
        return dict(summary) if isinstance(summary, dict) else {}

    def start(
        self,
        kind: str,
        name: str,
        *,
        lane: str | None = None,
        binary: str | Path | None = None,
        model: str | Path | None = None,
        argv: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        base_env: Mapping[str, str] | None = None,
        path: str | Path | None = None,
        notes: str | None = None,
    ) -> "RunRecord":
        """Capture the environment, insert a 'running' row and return its RunRecord."""
        started_dt = dt.datetime.now().astimezone()
        started = started_dt.isoformat(timespec="seconds")
        kind_text = str(kind or "other")
        git = sysinfo.git_state(self.root)
        git_error = git.get("error") if isinstance(git, dict) else "git state unavailable"
        binary_fp = None
        build_kind = None
        if binary:
            binary_fp = sysinfo.binary_fingerprint(binary, self.hash_cache)
            try:
                build_kind = runenv.classify_build(binary)
            except Exception:
                build_kind = None
        driver_summary = self._driver_summary()
        driver = driver_summary.get("driver_version") or driver_summary.get("gpu")
        model_fp = sysinfo.model_fingerprint(model) if model else None
        recorded = sysinfo.recorded_env(env if env is not None else {}, base_env)
        tuning = sysinfo.tuning_state(self.root)
        sensors = sysinfo.sensors_before_run()
        events_before = sysinfo.system_events(self._events_baseline(started_dt))
        argv_list = None
        if argv is not None:
            argv_list = [argv] if isinstance(argv, str) else [str(part) for part in argv]
        uid = uuid.uuid4().hex[:16]
        row = {
            "uid": uid,
            "kind": kind_text,
            "name": str(name) if name is not None else None,
            "lane": str(lane) if lane is not None else None,
            "started": started,
            "status": "running",
            "commit_sha": None if git_error else git.get("commit"),
            "dirty": None if git_error else (1 if git.get("dirty") else 0),
            "diff_sha": None if git_error else git.get("diff_sha256"),
            "binary": str(binary) if binary else None,
            "binary_sha": (binary_fp or {}).get("combined_sha256"),
            "build_kind": build_kind,
            "driver": driver,
            "model": str(model) if model else None,
            "model_bytes": (model_fp or {}).get("bytes"),
            "argv_json": _dumps(argv_list),
            "env_json": _dumps(recorded),
            "tuning": tuning.get("state"),
            "tuning_json": _dumps(tuning),
            "sensors_json": _dumps(sensors),
            "events_before_json": _dumps(events_before),
            "path": str(path) if path is not None else None,
            "host": socket.gethostname(),
            "notes": notes,
        }
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        with self.conn:
            cursor = self.conn.execute(
                f"INSERT INTO runs ({columns}) VALUES ({placeholders})",
                tuple(row.values()),
            )
        return RunRecord(
            self,
            int(cursor.lastrowid),
            uid,
            started,
            events_before,
            binary_fingerprint=binary_fp,
            model_fingerprint=model_fp,
            git=git,
            driver_summary=driver_summary,
            tuning_info=tuning,
            sensors=sensors,
        )

    @staticmethod
    def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for raw_key, key in (
            ("argv_json", "argv"),
            ("env_json", "env"),
            ("tuning_json", "tuning_info"),
            ("sensors_json", "sensors"),
            ("events_before_json", "events_before"),
            ("events_during_json", "events_during"),
            ("result_json", "result"),
        ):
            data[key] = _loads(data.get(raw_key))
        if data.get("dirty") is not None:
            data["dirty"] = bool(data["dirty"])
        return data

    def runs(
        self,
        kind: str | None = None,
        lane: str | None = None,
        name: str | None = None,
        since: str | None = None,
        limit: int | None = 50,
    ) -> list[dict[str, Any]]:
        """Recorded runs, newest first; JSON columns decoded; limit <= 0 or None means all."""
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(str(kind))
        if lane:
            clauses.append("lane = ?")
            params.append(str(lane))
        if name:
            clauses.append("name = ?")
            params.append(str(name))
        sql = "SELECT * FROM runs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC"
        threshold: dt.datetime | None = None
        if since:
            threshold = sysinfo.parse_time(str(since))
            if threshold is None:
                raise ValueError(f"invalid since time: {since!r}")
        limit_value = int(limit) if limit is not None else 0
        if threshold is None and limit_value > 0:
            sql += " LIMIT ?"
            params.append(limit_value)
        rows = [self._decode_row(row) for row in self.conn.execute(sql, params)]
        if threshold is not None:
            kept: list[dict[str, Any]] = []
            for row in rows:
                parsed = sysinfo.parse_time(str(row.get("started") or ""))
                if parsed is not None and parsed >= threshold:
                    kept.append(row)
            rows = kept[:limit_value] if limit_value > 0 else kept
        return rows

    def get(self, uid_or_prefix: str) -> dict[str, Any] | None:
        """One run by full uid or prefix (newest match); None when missing."""
        key = str(uid_or_prefix or "").strip()
        if not key:
            return None
        row = self.conn.execute(
            "SELECT * FROM runs WHERE uid = ? ORDER BY id DESC LIMIT 1", (key,)
        ).fetchone()
        if row is None:
            escaped = key.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            row = self.conn.execute(
                "SELECT * FROM runs WHERE uid LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT 1",
                (escaped + "%",),
            ).fetchone()
        return self._decode_row(row) if row is not None else None

class RunRecord:
    """Handle for one running row: finish it, poll new OS events, or use as a context manager."""

    def __init__(
        self,
        db: RunDB,
        row_id: int,
        uid: str,
        started: str,
        events_before: list[dict[str, Any]],
        *,
        binary_fingerprint: dict[str, Any] | None = None,
        model_fingerprint: dict[str, Any] | None = None,
        git: dict[str, Any] | None = None,
        driver_summary: dict[str, Any] | None = None,
        tuning_info: dict[str, Any] | None = None,
        sensors: dict[str, Any] | None = None,
    ) -> None:
        self.db = db
        self.id = row_id
        self.uid = uid
        self.started = started
        self.events_before = list(events_before or [])
        self.binary_fingerprint = binary_fingerprint
        self.model_fingerprint = model_fingerprint
        self.git = git
        self.driver_summary = driver_summary
        self.tuning_info = tuning_info
        self.sensors = sensors
        self.done = False
        self.status: str | None = None
        self.finished_at: str | None = None
        self.events_during: list[dict[str, Any]] = []
        self.result: Any = None

    def new_events(self) -> list[dict[str, Any]]:
        """OS events since this run started (cheap query; call between levels or cells)."""
        return sysinfo.system_events(self.started)

    def finish(
        self, status: str, exit_code: int | None = None, result: Any = None
    ) -> dict[str, Any]:
        """Store finished time, status, exit code, result and events during the run."""
        finished = sysinfo.now_iso()
        events_during = sysinfo.system_events(self.started)
        with self.db.conn:
            self.db.conn.execute(
                "UPDATE runs SET finished = ?, status = ?, exit_code = ?, "
                "result_json = ?, events_during_json = ? WHERE id = ?",
                (
                    finished,
                    str(status),
                    None if exit_code is None else int(exit_code),
                    _dumps(result),
                    _dumps(events_during),
                    self.id,
                ),
            )
        self.done = True
        self.status = str(status)
        self.finished_at = finished
        self.events_during = events_during
        self.result = result
        return self.db.get(self.uid) or {}

    def __enter__(self) -> "RunRecord":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc is not None:
            if not self.done:
                self.finish("error", result={"error": repr(exc)})
            return False
        if not self.done:
            self.finish("ok")
        return False

# --------------------------------------------------------------------------- #
# condition comparison (2.5: refuse an A/B whose conditions differ)
# --------------------------------------------------------------------------- #
DIMENSIONS = ("lane", "argv", "env", "model", "binary", "build_kind", "driver", "tuning", "commit")
_VARY_ALIASES = {
    "binary_sha": "binary",
    "tuning_state": "tuning",
    "model_bytes": "model",
    "commit_sha": "commit",
    "diff_sha": "commit",
}

def _effective_argv(tokens: Sequence[str] | None) -> dict[str, str | None]:
    """Canonical effective flags of a server argv, without --host/--port or the binary prefix."""
    if not tokens:
        return {}
    parts = [str(token) for token in tokens]
    start = 0
    for index, token in enumerate(parts):
        if argv_mod.is_flag(token):
            start = index
            break
    else:
        return {"<raw>": " ".join(parts)}
    try:
        options = argv_mod.effective(parts[start:])
    except ValueError:
        return {"<raw>": " ".join(parts[start:])}
    options.pop("--host", None)
    options.pop("--port", None)
    return options

def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _recorded_env_of(row: Mapping[str, Any]) -> dict[str, Any]:
    env = row.get("env")
    return env if isinstance(env, dict) else {}

def _tuning_state_of(row: Mapping[str, Any]) -> str | None:
    state = row.get("tuning")
    if state:
        return str(state)
    info = row.get("tuning_info")
    if isinstance(info, dict) and info.get("state"):
        return str(info["state"])
    return None

def compare_conditions(
    a: Mapping[str, Any], b: Mapping[str, Any], vary: Iterable[str] | str = ()
) -> list[str]:
    """Differences between two run dicts; `vary` names dimensions allowed to differ.

    Dimensions: lane, argv, env, model, binary, build_kind, driver, tuning,
    commit. `vary` also accepts 'argv:<flag>' (one canonical flag, e.g.
    'argv:-ub') and 'env:<KEY>' ('env:PATH' for PATH prepends).
    """
    items = [vary] if isinstance(vary, str) else list(vary or ())
    allowed: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if text.startswith("argv:"):
            flag = argv_mod.canonical(text.split(":", 1)[1].strip())
            allowed.add(f"argv:{flag}")
        elif text.startswith("env:"):
            allowed.add("env:" + text.split(":", 1)[1].strip())
        else:
            allowed.add(_VARY_ALIASES.get(text, text))

    def varied(dimension: str, sub: str | None = None) -> bool:
        if dimension in allowed:
            return True
        return sub is not None and f"{dimension}:{sub}" in allowed

    diffs: list[str] = []
    if not varied("lane") and a.get("lane") != b.get("lane"):
        diffs.append(f"lane: {a.get('lane')!r} != {b.get('lane')!r}")
    if not varied("argv"):
        ea = _effective_argv(a.get("argv"))
        eb = _effective_argv(b.get("argv"))
        for flag in sorted(set(ea) | set(eb)):
            if varied("argv", flag):
                continue
            va = ea[flag] if flag in ea else "<unset>"
            vb = eb[flag] if flag in eb else "<unset>"
            if va != vb:
                diffs.append(f"argv {flag}: {va!r} != {vb!r}")
    if not varied("env"):
        env_a = _recorded_env_of(a)
        env_b = _recorded_env_of(b)
        vars_a = env_a.get("vars") if isinstance(env_a.get("vars"), dict) else {}
        vars_b = env_b.get("vars") if isinstance(env_b.get("vars"), dict) else {}
        for key in sorted(set(vars_a) | set(vars_b)):
            if varied("env", key):
                continue
            va = vars_a[key] if key in vars_a else "<unset>"
            vb = vars_b[key] if key in vars_b else "<unset>"
            if va != vb:
                diffs.append(f"env {key}: {va!r} != {vb!r}")
        path_a = env_a.get("path_prepended") or []
        path_b = env_b.get("path_prepended") or []
        if path_a != path_b and not varied("env", "PATH"):
            diffs.append(f"env PATH prepended: {path_a!r} != {path_b!r}")
    if not varied("model"):
        if a.get("model") != b.get("model"):
            diffs.append(f"model: {a.get('model')!r} != {b.get('model')!r}")
        if _as_int(a.get("model_bytes")) != _as_int(b.get("model_bytes")):
            diffs.append(
                f"model_bytes: {a.get('model_bytes')!r} != {b.get('model_bytes')!r}"
            )
    if not varied("binary") and a.get("binary_sha") != b.get("binary_sha"):
        diffs.append(
            f"binary_sha: {a.get('binary_sha')!r} != {b.get('binary_sha')!r}"
        )
    if not varied("build_kind") and a.get("build_kind") != b.get("build_kind"):
        diffs.append(
            f"build_kind: {a.get('build_kind')!r} != {b.get('build_kind')!r}"
        )
    if not varied("driver") and a.get("driver") != b.get("driver"):
        diffs.append(f"driver: {a.get('driver')!r} != {b.get('driver')!r}")
    if not varied("tuning"):
        ta = _tuning_state_of(a)
        tb = _tuning_state_of(b)
        if ta != tb:
            diffs.append(f"tuning: {ta!r} != {tb!r}")
    if not varied("commit"):
        if a.get("commit_sha") != b.get("commit_sha"):
            diffs.append(
                f"commit: {a.get('commit_sha')!r} != {b.get('commit_sha')!r}"
            )
        if bool(a.get("dirty")) != bool(b.get("dirty")):
            diffs.append(
                f"dirty: {bool(a.get('dirty'))} != {bool(b.get('dirty'))}"
            )
        if a.get("diff_sha") != b.get("diff_sha"):
            diffs.append(f"diff_sha: {a.get('diff_sha')!r} != {b.get('diff_sha')!r}")
    return diffs

def open_db(path: str | Path | None = None, root: str | Path | None = None) -> RunDB:
    """Open (creating if needed) the runs database; default path or LAB_RUNS_DB."""
    return RunDB(path if path is not None else default_db_path(), root=root)
