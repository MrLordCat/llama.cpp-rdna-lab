"""Run record tests: sysinfo, sqlite store, compare_conditions, CLI and bench2 hook.

No GPU, no server and no real models. system_events, git_state, driver_info and
sensors_before_run are faked except in the dedicated Windows smoke tests.
"""

from __future__ import annotations

import builtins
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_LAB_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(_LAB_DIR), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
_SCRIPTS = str(_LAB_DIR.parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from labkit import paths, record, sysinfo  # noqa: E402

import bench2  # noqa: E402
import lab as lab_cli  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
_REAL_DRIVER_INFO = sysinfo.driver_info
_REAL_SYSTEM_EVENTS = sysinfo.system_events
_REAL_GIT_STATE = sysinfo.git_state
_REAL_SENSORS = sysinfo.sensors_before_run

def _fake_event() -> dict[str, object]:
    return {
        "time": "2026-12-20T10:00:00.0000000Z",
        "provider": "Microsoft-Windows-WHEA-Logger",
        "event_id": 18,
        "level": 2,
        "message": "A fatal hardware error has occurred.",
    }

def _fake_git_state(root: object = None) -> dict[str, object]:
    return {
        "commit": "a" * 40,
        "short": "a" * 9,
        "dirty": True,
        "diff_sha256": "b" * 64,
        "branch": "master",
    }

def _fake_driver() -> dict[str, object]:
    return {
        "entries": [],
        "summary": {
            "gpu": "AMD Radeon RX 9070 XT",
            "driver_version": "32.0.32029.2010",
            "driver_date": "11-18-2026",
            "radeon_software": "26.11.2",
        },
    }

def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = lab_cli.main(argv)
    return code, out.getvalue(), err.getvalue()

class _RecordBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "runs.sqlite"
        self.events_calls: list[str] = []
        self.next_events: list[dict[str, object]] = [_fake_event()]

        def fake_events(since_iso: str, until_iso: str | None = None,
                        max_events: int = 50) -> list[dict[str, object]]:
            self.events_calls.append(since_iso)
            return list(self.next_events)

        for patcher in (
            mock.patch.object(sysinfo, "git_state", side_effect=_fake_git_state),
            mock.patch.object(sysinfo, "driver_info", side_effect=_fake_driver),
            mock.patch.object(
                sysinfo, "sensors_before_run",
                return_value={"available": False, "reason": "test"},
            ),
            mock.patch.object(sysinfo, "system_events", side_effect=fake_events),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.db = record.open_db(self.db_path, root=self.tmp)
        self.addCleanup(self.db.close)

    def make_fake_build(self) -> tuple[Path, Path]:
        build = self.tmp / "build-vulkan-fake"
        bin_dir = build / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        exe = bin_dir / "llama-server.exe"
        exe.write_bytes(b"fake-server-binary")
        (bin_dir / "zlib1.dll").write_bytes(b"dll-zlib")
        (bin_dir / "libgcc_s_seh-1.dll").write_bytes(b"dll-gcc")
        (bin_dir / "notes.txt").write_text("not a dll", encoding="utf-8")
        return build, exe

    def make_fake_model(self) -> tuple[Path, Path]:
        model_dir = self.tmp / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        shard1 = model_dir / "fake-model-00001-of-00002.gguf"
        shard2 = model_dir / "fake-model-00002-of-00002.gguf"
        shard1.write_bytes(b"1" * 128)
        shard2.write_bytes(b"2" * 64)
        return shard1, shard2

class SchemaTests(_RecordBase):
    def test_schema_created_and_reopened(self) -> None:
        row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        self.assertEqual(row[0], "1")
        tables = {
            r[0] for r in self.db.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertTrue({"runs", "file_hashes", "meta"} <= tables)
        self.db.close()
        reopened = record.open_db(self.db_path, root=self.tmp)
        try:
            again = reopened.conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            self.assertEqual(again[0], "1")
        finally:
            reopened.close()

    def test_migration_adds_missing_columns_idempotently(self) -> None:
        old_path = self.tmp / "old.sqlite"
        conn = sqlite3.connect(str(old_path))
        try:
            conn.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, uid TEXT)")
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO meta VALUES ('schema_version', '0')")
            conn.execute("INSERT INTO runs (id, uid) VALUES (1, 'legacyuid')")
            conn.commit()
        finally:
            conn.close()
        for _ in range(2):
            db = record.open_db(old_path, root=self.tmp)
            try:
                columns = {
                    row[1] for row in db.conn.execute("PRAGMA table_info(runs)")
                }
                self.assertTrue(
                    {"result_json", "events_before_json", "binary_sha", "tuning"} <= columns
                )
                version = db.conn.execute(
                    "SELECT value FROM meta WHERE key = 'schema_version'"
                ).fetchone()[0]
                self.assertEqual(version, "1")
                legacy = db.conn.execute("SELECT uid FROM runs WHERE id = 1").fetchone()
                self.assertEqual(legacy[0], "legacyuid")
            finally:
                db.close()

    def test_newer_schema_is_refused(self) -> None:
        newer = self.tmp / "newer.sqlite"
        conn = sqlite3.connect(str(newer))
        try:
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO meta VALUES ('schema_version', '99')")
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(RuntimeError):
            record.open_db(newer, root=self.tmp)

class FingerprintTests(_RecordBase):
    def test_binary_fingerprint_and_sqlite_cache(self) -> None:
        _, exe = self.make_fake_build()
        first = sysinfo.binary_fingerprint(exe)
        self.assertEqual(first["exe"]["sha256"], hashlib.sha256(b"fake-server-binary").hexdigest())
        names = [Path(item["path"]).name for item in first["dlls"]]
        self.assertEqual(names, ["libgcc_s_seh-1.dll", "zlib1.dll"])
        self.assertEqual(len(first["combined_sha256"]), 64)
        self.assertEqual(sysinfo.binary_fingerprint(exe)["combined_sha256"], first["combined_sha256"])
        missing = sysinfo.binary_fingerprint(self.tmp / "nope" / "llama-server.exe")
        self.assertIsNone(missing["combined_sha256"])
        self.assertIn("error", missing)

        cache: dict[tuple[str, int, int], str] = {}
        fp = sysinfo.file_fingerprint(exe, cache)
        self.assertEqual(len(cache), 1)
        key = next(iter(cache))
        self.assertEqual(key[1], len(b"fake-server-binary"))
        with mock.patch.object(
            sysinfo.hashlib, "sha256", side_effect=AssertionError("cache miss")
        ):
            cached = sysinfo.file_fingerprint(exe, cache)
        self.assertEqual(cached["sha256"], fp["sha256"])

        runs_db = self.db
        rec = runs_db.start("lane", "cache-run", binary=exe)
        rec.finish("ok")
        count = runs_db.conn.execute("SELECT COUNT(*) FROM file_hashes").fetchone()[0]
        self.assertEqual(count, 3)
        stored = runs_db.conn.execute(
            "SELECT sha256 FROM file_hashes WHERE path = ?",
            (os.path.abspath(str(exe)),),
        ).fetchone()
        self.assertEqual(stored[0], fp["sha256"])
        guarded_paths = {os.path.abspath(str(exe))}
        guarded_paths |= {
            os.path.abspath(item["path"]) for item in first["dlls"]
        }
        real_open = builtins.open

        def guard(file: object, *args: object, **kwargs: object) -> object:
            mode = args[0] if args else kwargs.get("mode", "r")
            if os.path.abspath(str(file)) in guarded_paths and "b" in str(mode):
                raise AssertionError(f"cache miss read: {file}")
            return real_open(file, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch("builtins.open", side_effect=guard):
            rec2 = runs_db.start("lane", "cache-hit", binary=exe)
            rec2.finish("ok")
        self.assertEqual(
            runs_db.conn.execute(
                "SELECT binary_sha FROM runs WHERE uid = ?", (rec2.uid,)
            ).fetchone()[0],
            first["combined_sha256"],
        )

    def test_model_fingerprint_split_and_missing(self) -> None:
        shard1, shard2 = self.make_fake_model()
        fp = sysinfo.model_fingerprint(shard1)
        self.assertEqual(fp["bytes"], 192)
        self.assertEqual(len(fp["shards"]), 2)
        self.assertNotIn("sha256", fp)
        for shard in fp["shards"]:
            self.assertNotIn("sha256", shard)
        shard2.unlink()
        partial = sysinfo.model_fingerprint(shard1)
        self.assertEqual(partial["bytes"], 128)
        self.assertIsNone(partial["shards"][1]["bytes"])
        missing = sysinfo.model_fingerprint(self.tmp / "no-such.gguf")
        self.assertIsNone(missing["bytes"])
        self.assertEqual(missing["shards"], [])

    def test_git_state_real_repo_and_non_repo(self) -> None:
        with mock.patch.object(sysinfo, "git_state", _REAL_GIT_STATE):
            state = sysinfo.git_state(ROOT)
        if "error" not in state:
            self.assertEqual(len(state["commit"]), 40)
            self.assertIn("dirty", state)
            self.assertEqual(len(state["diff_sha256"]), 64)
            self.assertIsInstance(state["dirty"], bool)
        with mock.patch.object(sysinfo, "git_state", _REAL_GIT_STATE):
            broken = sysinfo.git_state(self.tmp)
        self.assertIn("error", broken)

    def test_recorded_env_allow_list(self) -> None:
        base = {"PATH": os.pathsep.join([r"C:\base1", r"C:\base2"]), "SECRET_TOKEN": "base-secret"}
        env = {
            "PATH": os.pathsep.join([r"D:\prepended", r"C:\base1", r"C:\base2"]),
            "OPENAI_API_KEY": "sk-secret-123",
            "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1",
            "LLAMA_ARG_THREADS": "8",
            "HIP_PATH": r"C:\hip",
            "VK_ICD_FILENAMES": "icd.json",
            "PYTHONIOENCODING": "utf-8",
            "UNRELATED_VAR": "value",
            "SECRET_TOKEN": "changed-secret",
        }
        out = sysinfo.recorded_env(env, base)
        self.assertEqual(
            out["vars"],
            {
                "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1",
                "LLAMA_ARG_THREADS": "8",
                "HIP_PATH": r"C:\hip",
                "VK_ICD_FILENAMES": "icd.json",
                "PYTHONIOENCODING": "utf-8",
            },
        )
        self.assertEqual(out["path_prepended"], [r"D:\prepended"])
        dumped = json.dumps(out)
        for forbidden in ("OPENAI_API_KEY", "sk-secret", "SECRET_TOKEN", "UNRELATED_VAR",
                          "base1", "base2"):
            self.assertNotIn(forbidden, dumped)
        self.assertEqual(sysinfo.recorded_env({"PATH": base["PATH"]}, base)["path_prepended"], [])

class TuningTests(_RecordBase):
    def test_tuning_missing_set_show(self) -> None:
        root = self.tmp / "root"
        missing = sysinfo.tuning_state(root)
        self.assertEqual(
            missing,
            {"state": "unknown", "source": "missing build_logs/lab/tuning.json"},
        )
        written = sysinfo.set_tuning_state(root, "stock", "fresh Windows install")
        self.assertEqual(written["state"], "stock")
        self.assertEqual(written["note"], "fresh Windows install")
        path = root / "build_logs" / "lab" / "tuning.json"
        self.assertTrue(path.is_file())
        shown = sysinfo.tuning_state(root)
        self.assertEqual(shown["state"], "stock")
        self.assertEqual(shown["since"], written["since"])
        again = sysinfo.set_tuning_state(root, "stock", "same state, new note")
        self.assertEqual(again["since"], written["since"])
        changed = sysinfo.set_tuning_state(root, "tuned", "PBO + curve")
        self.assertEqual(changed["state"], "tuned")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["state"], "tuned")

class SensorsTests(_RecordBase):
    def test_sensors_unset_and_configured(self) -> None:
        with mock.patch.object(sysinfo, "sensors_before_run", _REAL_SENSORS):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LAB_SENSOR_CMD", None)
                off = sysinfo.sensors_before_run()
            self.assertFalse(off["available"])
            self.assertIn("LAB_SENSOR_CMD", off["reason"])
            script = "import json; print(json.dumps({'gpu_temp_c': 55, 'clocks_mhz': [2500]}))"
            command = json.dumps([sys.executable, "-I", "-c", script])
            with mock.patch.dict(os.environ, {"LAB_SENSOR_CMD": command}):
                on = sysinfo.sensors_before_run()
            self.assertTrue(on["available"])
            self.assertEqual(on["source"], "LAB_SENSOR_CMD")
            self.assertEqual(on["gpu_temp_c"], 55)
            failing = json.dumps([sys.executable, "-I", "-c", "raise SystemExit(3)"])
            with mock.patch.dict(os.environ, {"LAB_SENSOR_CMD": failing}):
                bad = sysinfo.sensors_before_run()
            self.assertFalse(bad["available"])
            self.assertIn("error", bad)

class RecordRoundTripTests(_RecordBase):
    def test_start_finish_round_trip(self) -> None:
        _, exe = self.make_fake_build()
        shard1, _shard2 = self.make_fake_model()
        argv = [str(exe), "-m", str(shard1), "-c", "32768",
                "--host", "127.0.0.1", "--port", "18100"]
        bin_dir = exe.parent
        base_path = os.environ.get("PATH", "")
        env = {
            "PATH": str(bin_dir) + os.pathsep + base_path,
            "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1",
            "LLAMA_ARG_THREADS": "8",
            "OPENAI_API_KEY": "sk-never-store",
        }
        run_path = self.tmp / "run-dir"
        rec = self.db.start(
            "lane", "readme-q4", lane="readme-q4", binary=exe, model=shard1,
            argv=argv, env=env, base_env={"PATH": base_path},
            path=run_path, notes="hello",
        )
        self.assertEqual(len(rec.uid), 16)
        self.assertTrue(rec.started)
        self.assertEqual(rec.events_before, [_fake_event()])
        row = self.db.get(rec.uid)
        assert row is not None
        self.assertEqual(row["status"], "running")
        self.assertIsNone(row["finished"])
        self.assertEqual(row["kind"], "lane")
        self.assertEqual(row["name"], "readme-q4")
        self.assertEqual(row["lane"], "readme-q4")
        self.assertEqual(row["commit_sha"], "a" * 40)
        self.assertTrue(row["dirty"])
        self.assertEqual(row["diff_sha"], "b" * 64)
        self.assertEqual(row["binary"], str(exe))
        self.assertEqual(
            row["binary_sha"], sysinfo.binary_fingerprint(exe)["combined_sha256"]
        )
        self.assertEqual(row["build_kind"], "vulkan")
        self.assertEqual(row["driver"], "32.0.32029.2010")
        self.assertEqual(row["model"], str(shard1))
        self.assertEqual(row["model_bytes"], 192)
        self.assertEqual(row["argv"], argv)
        self.assertEqual(row["env"]["vars"]["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
        self.assertEqual(row["env"]["vars"]["LLAMA_ARG_THREADS"], "8")
        self.assertEqual(row["env"]["path_prepended"], [str(bin_dir)])
        dumped = json.dumps(row)
        self.assertNotIn("OPENAI_API_KEY", dumped)
        self.assertNotIn("sk-never-store", dumped)
        self.assertEqual(row["tuning"], "unknown")
        self.assertEqual(row["sensors"], {"available": False, "reason": "test"})
        self.assertEqual(row["events_before"], [_fake_event()])
        self.assertIsNone(row["events_during"])
        self.assertEqual(row["path"], str(run_path))
        self.assertTrue(row["host"])
        self.assertEqual(row["notes"], "hello")
        result = {
            "levels": [{
                "level": 1, "prompt_n": 128, "prefill_tps": 1000.0,
                "decode_tps": 50.0, "draft_n": 4, "draft_n_accepted": 2,
            }],
            "answers": [{
                "name": "early-record", "correct": True, "response_sha256": "x",
            }],
        }
        done = rec.finish("ok", exit_code=0, result=result)
        self.assertEqual(done["status"], "ok")
        self.assertEqual(done["exit_code"], 0)
        self.assertTrue(done["finished"])
        self.assertEqual(done["result"], result)
        self.assertEqual(done["events_during"], [_fake_event()])
        self.assertEqual(self.events_calls[-1], rec.started)
        listed = self.db.runs(kind="lane")
        self.assertEqual([item["uid"] for item in listed], [rec.uid])
        self.assertEqual(self.db.runs(kind="kld"), [])
        self.assertEqual(self.db.runs(name="readme-q4")[0]["uid"], rec.uid)
        self.assertEqual(self.db.get(rec.uid[:8])["uid"], rec.uid)
        self.assertIsNone(self.db.get("ffffffffffffffff"))
        self.assertEqual(self.db.runs(limit=1)[0]["uid"], rec.uid)
        self.assertEqual(self.db.runs(since="2999-01-01"), [])
        self.assertEqual(len(self.db.runs(since="2000-01-01")), 1)
        with self.assertRaises(ValueError):
            self.db.runs(since="not-a-date")

    def test_events_before_uses_previous_finished_time(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        rec1 = self.db.start("lane", "one")
        first_since = sysinfo.parse_time(self.events_calls[0])
        assert first_since is not None
        delta = now - first_since
        self.assertGreater(delta, dt.timedelta(days=6, hours=23))
        self.assertLess(delta, dt.timedelta(days=7, minutes=5))
        rec1.finish("ok")
        finished1 = self.db.get(rec1.uid)["finished"]
        self.db.start("lane", "two")
        self.assertEqual(self.events_calls[-1], finished1)
        crashed = self.db.start("lane", "crashed")
        self.assertEqual(self.events_calls[-1], finished1)
        self.db.start("lane", "three")
        self.assertEqual(self.events_calls[-1], finished1)
        row = self.db.get(crashed.uid)
        self.assertEqual(row["status"], "running")
        self.assertIsNone(row["finished"])

    def test_new_events_and_context_manager(self) -> None:
        rec = self.db.start("lane", "poll")
        self.assertEqual(rec.new_events(), [_fake_event()])
        self.assertEqual(self.events_calls[-1], rec.started)
        rec.finish("ok")
        with self.assertRaises(RuntimeError):
            with self.db.start("lane", "boom") as failing:
                raise RuntimeError("kaput")
        bad = self.db.get(failing.uid)
        self.assertEqual(bad["status"], "error")
        self.assertEqual(bad["result"], {"error": "RuntimeError('kaput')"})
        self.assertTrue(bad["finished"])
        self.assertEqual(bad["events_during"], [_fake_event()])
        with self.db.start("lane", "plain") as ok_rec:
            pass
        self.assertEqual(self.db.get(ok_rec.uid)["status"], "ok")
        with self.db.start("lane", "explicit") as explicit:
            explicit.finish("failed", exit_code=1, result={"error": "wrong answer"})
        row = self.db.get(explicit.uid)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["exit_code"], 1)

class CompareConditionsTests(unittest.TestCase):
    def _base(self) -> dict[str, object]:
        return {
            "lane": "readme-q4",
            "argv": ["llama-server.exe", "-m", "m.gguf", "-ub", "1024",
                     "--host", "127.0.0.1", "--port", "18100", "-c", "32768"],
            "env": {"vars": {"GGML_VK_X": "1"}, "path_prepended": ["D:/a"]},
            "model": "m.gguf", "model_bytes": 100,
            "binary_sha": "b" * 64, "build_kind": "vulkan", "driver": "32.0",
            "tuning": "stock", "commit_sha": "c" * 40, "dirty": False,
            "diff_sha": "d" * 64,
        }

    def test_host_port_and_aliases_match(self) -> None:
        base = self._base()
        same = dict(base)
        same["argv"] = ["other-server.exe", "-m", "m.gguf", "--ubatch-size", "1024",
                        "--host", "0.0.0.0", "--port", "19999", "-c", "32768"]
        same["binary"] = "elsewhere/llama-server.exe"
        self.assertEqual(record.compare_conditions(base, same), [])

    def test_every_dimension_and_vary(self) -> None:
        base = self._base()
        diff = {
            "lane": "readme-q4-mtp",
            "argv": ["llama-server.exe", "-m", "m.gguf", "--ubatch-size", "512",
                     "--host", "127.0.0.1", "--port", "18100", "-c", "16384"],
            "env": {"vars": {"GGML_VK_X": "2"}, "path_prepended": ["D:/b"]},
            "model": "other.gguf", "model_bytes": 101,
            "binary_sha": "e" * 64, "build_kind": "rocm", "driver": "31.0",
            "tuning": "tuned", "commit_sha": "f" * 40, "dirty": True,
            "diff_sha": "0" * 64,
        }
        diffs = record.compare_conditions(base, diff)
        prefixes = [item.split(":", 1)[0] for item in diffs]
        for expected in ("lane", "argv -ub", "argv -c", "env GGML_VK_X",
                         "env PATH prepended", "model", "model_bytes", "binary_sha",
                         "build_kind", "driver", "tuning", "commit", "dirty", "diff_sha"):
            self.assertIn(expected, prefixes)
        filtered = record.compare_conditions(base, diff, vary=("argv:-ub",))
        filtered_prefixes = [item.split(":", 1)[0] for item in filtered]
        self.assertNotIn("argv -ub", filtered_prefixes)
        self.assertIn("argv -c", filtered_prefixes)
        self.assertIn("binary_sha", filtered_prefixes)
        alias = record.compare_conditions(base, diff, vary=("argv:--ubatch-size",))
        self.assertNotIn("argv -ub", [item.split(":", 1)[0] for item in alias])
        all_varied = ("argv", "binary", "env", "model", "build_kind", "driver",
                      "tuning", "commit", "lane")
        self.assertEqual(record.compare_conditions(base, diff, vary=all_varied), [])
        just_binary = record.compare_conditions(base, diff, vary="binary")
        just_binary_prefixes = [item.split(":", 1)[0] for item in just_binary]
        self.assertNotIn("binary_sha", just_binary_prefixes)
        self.assertIn("driver", just_binary_prefixes)
        env_only = record.compare_conditions(
            base, diff, vary=("env:GGML_VK_X", "env:PATH")
        )
        self.assertNotIn("env GGML_VK_X", [item.split(":", 1)[0] for item in env_only])
        self.assertNotIn("env PATH prepended", [item.split(":", 1)[0] for item in env_only])

class ReportAndCliTests(_RecordBase):
    def _seed(self) -> dict[str, str]:
        _, exe = self.make_fake_build()
        model, _ = self.make_fake_model()
        rec1 = self.db.start(
            "lane", "readme-q4", lane="readme-q4", binary=exe, model=model
        )
        rec1.finish("ok", exit_code=0, result={
            "levels": [
                {"level": 1, "shot": 1, "prompt_n": 128, "prefill_tps": 1000.0,
                 "decode_tps": 50.0, "draft_n": None, "draft_n_accepted": None},
                {"level": 3, "shot": 1, "prompt_n": 1024, "prefill_tps": 800.0,
                 "decode_tps": 40.0, "draft_n": None, "draft_n_accepted": None},
            ],
            "answers": [
                {"name": "early-record", "correct": True, "response_sha256": "a"},
                {"name": "middle-record", "correct": True, "response_sha256": "b"},
            ],
        })
        rec2 = self.db.start(
            "lane", "readme-q4-mtp", lane="readme-q4-mtp", binary=exe, model=model
        )
        rec2.finish("ok", exit_code=0, result={
            "levels": [{
                "level": 1, "shot": 1, "prompt_n": 128, "prefill_tps": 1000.0,
                "decode_tps": 80.0, "draft_n": 4, "draft_n_accepted": 2,
            }],
            "answers": [{"name": "early-record", "correct": False, "response_sha256": "c"}],
        })
        rec3 = self.db.start(
            "kld", "q4_fork_f16", lane="d171", binary=exe, model=model
        )
        rec3.finish("failed", exit_code=1, result={"metrics": {
            "mean_kld": 0.012345, "mean_kld_err": 0.000678,
            "kld_p999": 0.456789, "same_top_p": 95.432,
            "same_top_p_err": 0.123, "ppl": 5.1234,
        }})
        return {
            "lane1": rec1.uid, "lane2": rec2.uid, "kld": rec3.uid,
            "exe": str(exe), "model": str(model),
        }

    def test_report_markdown_and_filters(self) -> None:
        ids = self._seed()
        env = {"LAB_RUNS_DB": str(self.db_path)}
        out_file = self.tmp / "report.md"
        with mock.patch.dict(os.environ, env):
            code, out, err = _run_cli(["report", "--out", str(out_file)])
        self.assertEqual(code, 0, err)
        text = out_file.read_text(encoding="utf-8")
        self.assertEqual(out, text)
        self.assertIn("| Date | Run | UID | Commit | Tuning | Status |", text)
        self.assertIn("L1 prompt_n", text)
        self.assertIn("L3 tg", text)
        for needle in ("1000.0", "50.00", "40.00", "2/4 (50%)", "2/2", "0/1",
                       "0.012345 ± 0.000678", "0.456789", "95.432 ± 0.123 %",
                       "5.1234", "q4_fork_f16", "aaaaaaaa*", ids["lane1"][:8]):
            self.assertIn(needle, text)
        with mock.patch.dict(os.environ, env):
            code, out, _ = _run_cli(["report", "--lane", "readme-q4-mtp"])
        self.assertEqual(code, 0)
        self.assertIn("| readme-q4-mtp |", out)
        self.assertNotIn("| readme-q4 |", out)
        self.assertNotIn("q4_fork_f16", out)
        with mock.patch.dict(os.environ, env):
            code, out, _ = _run_cli(["report", "--status", "ok"])
        self.assertEqual(code, 0)
        self.assertIn("readme-q4-mtp", out)
        self.assertNotIn("q4_fork_f16", out)
        with mock.patch.dict(os.environ, env):
            code, out, _ = _run_cli(["report", "--since", "2999-01-01"])
        self.assertEqual(code, 0)
        self.assertIn("_No runs recorded._", out)

    def test_runs_and_run_show(self) -> None:
        ids = self._seed()
        env = {"LAB_RUNS_DB": str(self.db_path)}
        with mock.patch.dict(os.environ, env):
            code, out, err = _run_cli(["runs", "--last", "5"])
            self.assertEqual(code, 0, err)
            self.assertIn("| uid8 |", out)
            self.assertIn(ids["lane1"][:8], out)
            self.assertIn("aaaaaaaa*", out)
            self.assertIn("L1 pp=1000 tg=50.00", out)
            self.assertIn("KLD=0.0123", out)
            self.assertIn("answers 2/2", out)
            code, out, _ = _run_cli(["runs", "--json", "--kind", "lane"])
            rows = json.loads(out)
            self.assertEqual([row["uid"] for row in rows], [ids["lane2"], ids["lane1"]])
            self.assertEqual(rows[0]["result"]["levels"][0]["draft_n"], 4)
            code, out, _ = _run_cli(["run-show", ids["kld"][:8]])
            row = json.loads(out)
            self.assertEqual(row["uid"], ids["kld"])
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["result"]["metrics"]["mean_kld"], 0.012345)
            code, out, err = _run_cli(["run-show", "ffffffffffffffff"])
            self.assertEqual(code, 2)
            self.assertIn("no run matches", err)

    def test_tuning_cli_and_events_cli(self) -> None:
        with mock.patch.object(paths, "ROOT", self.tmp):
            code, out, _ = _run_cli(["tuning", "show"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["state"], "unknown")
            code, out, _ = _run_cli(
                ["tuning", "set", "stock", "--note", "clean boot"]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["state"], "stock")
            self.assertEqual(payload["note"], "clean boot")
            code, out, _ = _run_cli(["tuning", "show"])
            self.assertEqual(json.loads(out)["state"], "stock")
            self.assertTrue(
                (self.tmp / "build_logs" / "lab" / "tuning.json").is_file()
            )
        code, out, _ = _run_cli(["events", "--since", "2026-12-01T00:00:00Z"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [_fake_event()])
        self.assertEqual(self.events_calls[-1], "2026-12-01T00:00:00Z")
        code, out, _ = _run_cli(["events", "--days", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [_fake_event()])
        since = sysinfo.parse_time(self.events_calls[-1])
        assert since is not None
        delta = dt.datetime.now(dt.timezone.utc) - since
        self.assertGreater(delta, dt.timedelta(days=2, hours=23))
        self.assertLess(delta, dt.timedelta(days=3, minutes=5))

    def test_parse_events_xml(self) -> None:
        xml = (
            "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'>"
            "<System><Provider Name='Microsoft-Windows-WHEA-Logger'/>"
            "<EventID>18</EventID><Level>2</Level>"
            "<TimeCreated SystemTime='2026-12-16T09:05:12.0000000Z'/></System>"
            "<EventData><Data Name='ApicId'>6</Data></EventData>"
            "<RenderingInfo><Message>A fatal hardware error has occurred."
            + ("x" * 500) + "</Message></RenderingInfo></Event>"
        )
        events = sysinfo.parse_events_xml(xml + xml)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["provider"], "Microsoft-Windows-WHEA-Logger")
        self.assertEqual(events[0]["event_id"], 18)
        self.assertEqual(events[0]["level"], 2)
        self.assertEqual(events[0]["time"], "2026-12-16T09:05:12.0000000Z")
        self.assertEqual(len(events[0]["message"]), 300)
        self.assertEqual(sysinfo.parse_events_xml("   "), [])

@unittest.skipUnless(os.name == "nt", "Windows only")
class WindowsSmokeTests(_RecordBase):
    def test_driver_info_summary(self) -> None:
        with mock.patch.object(sysinfo, "driver_info", _REAL_DRIVER_INFO):
            info = sysinfo.driver_info()
        self.assertIsInstance(info, dict)
        if "error" not in info:
            self.assertIn("summary", info)
            self.assertIsInstance(info.get("entries"), list)
            summary = info["summary"]
            if info["entries"]:
                self.assertTrue(summary.get("gpu"))
                self.assertTrue(summary.get("driver_version"))
            rx = [
                entry for entry in info["entries"]
                if "RX 9070" in (entry.get("DriverDesc") or "")
            ]
            if rx:
                self.assertIn("RX 9070", summary["gpu"])

    def test_system_events_real_day_window(self) -> None:
        with mock.patch.object(sysinfo, "system_events", _REAL_SYSTEM_EVENTS):
            since = (
                dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
            ).isoformat()
            events = sysinfo.system_events(since, max_events=5)
        self.assertIsInstance(events, list)
        for event in events:
            if "error" in event:
                self.assertIsInstance(event["error"], str)
            else:
                self.assertEqual(
                    {"time", "provider", "event_id", "level", "message"},
                    set(event),
                )

class _FakeProc:
    pid = 43210

    def poll(self) -> None:
        return None

class Bench2IntegrationTests(_RecordBase):
    def setUp(self) -> None:
        super().setUp()
        self.results_dir = self.tmp / "bench-results"
        _, self.exe = self.make_fake_build()
        self.model, _ = self.make_fake_model()
        self.server_cmd = [
            str(self.exe), "-m", str(self.model),
            "--host", "127.0.0.1", "--port", "18100",
        ]

        def fake_single(cfg, writer, backend, host, port, level_idx, shot, model_name):
            row = {
                "run_name": writer.run_name, "run_id": writer.run_id,
                "series_id": "s", "type": "single", "level": level_idx,
                "run_idx": shot, "prompt_tokens": 128, "prefill_tps": 1000.0,
                "decode_tps": 50.0, "ttft_ms": 10.0, "total_ms": 20.0,
                "aggregate_tps": 40.0, "mtp_accepted": "2/4", "status": "ok",
                "path": str(writer.run_dir),
            }
            writer.add_row(row)
            return row

        for patcher in (
            mock.patch.object(bench2, "preflight", return_value=(True, "")),
            mock.patch.object(bench2, "resolve_model", return_value=self.model),
            mock.patch.object(bench2, "build_server_cmd", return_value=self.server_cmd),
            mock.patch.object(bench2, "start_server", return_value=_FakeProc()),
            mock.patch.object(bench2, "wait_health", return_value=True),
            mock.patch.object(bench2, "stop_server", return_value=None),
            mock.patch.object(bench2, "run_single_level", side_effect=fake_single),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self, *extra: str) -> tuple[int, str]:
        argv = [
            "run", "--run-name", "rec-test", "--level", "1",
            "--model", str(self.model), "--server-bin", str(self.exe),
            "--results-dir", str(self.results_dir), "--no-warmup-shot", *extra,
        ]
        args = bench2.build_parser().parse_args(argv)
        captured = io.StringIO()
        with mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(self.db_path)}), \
                contextlib.redirect_stdout(captured), \
                contextlib.redirect_stderr(captured):
            code = bench2.cmd_run(args)
        return code, captured.getvalue()

    def test_parser_has_no_record(self) -> None:
        parser = bench2.build_parser()
        self.assertTrue(parser.parse_args(["run", "--no-record"]).no_record)
        self.assertFalse(parser.parse_args(["run"]).no_record)

    def test_cmd_run_records_single_level_row(self) -> None:
        code, output = self._run()
        self.assertEqual(code, 0, output)
        rows = self.db.runs(kind="bench2")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["name"], "rec-test")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], 0)
        self.assertEqual(row["binary"], str(self.exe))
        self.assertEqual(row["model"], str(self.model))
        self.assertEqual(row["argv"], self.server_cmd)
        self.assertTrue(Path(row["path"]).is_dir())
        self.assertEqual(row["result"], {
            "levels": [{
                "level": 1, "prompt_n": 128, "prefill_tps": 1000.0,
                "decode_tps": 50.0, "draft_n": 4, "draft_n_accepted": 2,
            }],
        })
        self.assertTrue((Path(row["path"]) / "metrics.csv").is_file())

    def test_no_record_and_attach_skip_recording(self) -> None:
        code, output = self._run("--no-record")
        self.assertEqual(code, 0, output)
        self.assertEqual(self.db.runs(kind="bench2"), [])
        attach = [
            "run", "--run-name", "att-test", "--level", "1",
            "--model", str(self.model), "--attach", "http://127.0.0.1:18100",
            "--results-dir", str(self.results_dir), "--no-warmup-shot",
        ]
        args = bench2.build_parser().parse_args(attach)
        captured = io.StringIO()
        with mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(self.db_path)}), \
                contextlib.redirect_stdout(captured), \
                contextlib.redirect_stderr(captured):
            code = bench2.cmd_run(args)
        self.assertEqual(code, 0, captured.getvalue())
        self.assertEqual(self.db.runs(kind="bench2"), [])

    def test_record_failure_only_warns(self) -> None:
        with mock.patch.object(record, "open_db", side_effect=RuntimeError("db down")):
            code, output = self._run()
        self.assertEqual(code, 0, output)
        self.assertIn("warning", output)
        self.assertIn("db down", output)
        self.assertEqual(self.db.runs(kind="bench2"), [])

if __name__ == "__main__":
    unittest.main()
