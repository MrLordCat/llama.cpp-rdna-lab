"""Lane tests: argv model, lane configs, CLI dry-run and fake-server end-to-end, bench2 helpers.

No GPU, no real llama-server, no model files; a fake HTTP server stands in for llama-server.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import inspect
import io
import json
import os
import sys
import tempfile
import types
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

from labkit import (  # noqa: E402
    answers, argv, cli_lane, compare, jsonio, lanes, paths, procs, record, runenv, sysinfo,
)

import bench2  # noqa: E402

DATA = _LAB_DIR / "tests" / "data" / "serve_q4.json"

ALERT_EVENT = {
    "time": "2026-12-20T10:00:00.0000000Z",
    "provider": "Microsoft-Windows-WHEA-Logger",
    "event_id": 18,
    "level": 2,
    "message": "A fatal hardware error has occurred.",
}

def _fake_git_state(root=None):
    return {
        "commit": "a" * 40,
        "short": "a" * 9,
        "dirty": True,
        "diff_sha256": "b" * 64,
        "branch": "master",
    }

EXPECTED_LANES = {
    "readme-muse",
    "readme-nemochonk",
    "readme-nemochonk-mtp",
    "readme-q4",
    "readme-q4-1card",
    "readme-q4-1card-rocm",
    "readme-q4-mtp",
    "readme-q4-mtp-1card",
    "readme-q4-mtp-1card-rocm",
    "readme-q4-mtp-rocm",
    "readme-q4-rocm",
    "readme-q6",
    "readme-q6-1card",
    "readme-q6-1card-rocm",
    "readme-q6-mtp-1card",
    "readme-q6-mtp-1card-rocm",
    "readme-q6-rocm",
    "readme-qwen38",
    "readme-qwen38-1card",
    "readme-qwen38-1card-rocm",
    "readme-qwen38-mtp",
    "readme-qwen38-mtp-1card",
    "readme-qwen38-mtp-1card-rocm",
    "readme-qwen38-mtp-rocm",
    "readme-qwen38-rocm",
    "agent-q4-vulkan",
    "agent-q4-rocm",
    "agent-qwen38-rocm",
    "agent-q4-mtp-rocm",
    "agent-q4-mtp-vulkan",
    "agent-qwen38-mtp-rocm",
    "agent-q4-mtp-think-rocm",
    "agent-q6-think-rocm",
    "agent-q6-mtp-1card-think-rocm",
    "agent-qwen38-mtp-1card-think-rocm",
    "agent-qwen38-mtp-think-rocm",
    "agent-nemochonk-mtp-think-rocm",
    "agent-nemochonk-think-rocm",
    "agent-muse-think-rocm",
    "agent-nemochonk-rocm",
    "agent-nemochonk-mtp-rocm",
    "agent-muse-rocm",
}

FAKE_LANE_SERVER = '''"""Fake llama-server for lane tests: /health + /v1/chat/completions, no GPU."""
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def arg(name, default=None):
    if name in sys.argv:
        idx = sys.argv.index(name)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default

port = int(arg("--port", "18100"))
ctx = arg("-c", "4096")
devices = [d for d in (arg("-dev", "Vulkan1") or "").split(",") if d]
if os.environ.get("FAKE_LANE_CTX"):
    ctx = os.environ["FAKE_LANE_CTX"]
if os.environ.get("FAKE_LANE_DROP_DEV") and len(devices) > 1:
    devices = devices[:1]
dump = os.environ.get("FAKE_LANE_DUMP")
if dump:
    wanted = ("LLAMA_ARG_THREADS", "FAKE_LANE_WRONG", "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM",
              "FAKE_LANE_DRAFT_N", "FAKE_LANE_DRAFT_ACCEPTED")
    with open(dump, "w", encoding="utf-8") as fh:
        json.dump({"argv": sys.argv[1:],
                   "env": {k: os.environ.get(k) for k in wanted}}, fh)
if os.environ.get("FAKE_LANE_FATAL_ON_START"):
    print("ggml_vulkan: ErrorDeviceLost while loading", flush=True)
    sys.exit(1)

for dev in devices:
    print("ggml_vulkan: using device %s (AMD Radeon RX 9070 XT) | 15419 MiB free" % dev, flush=True)
print("llama_context: n_ctx = %s" % ctx, flush=True)
print("llama_server: server is listening on http://127.0.0.1:%d" % port, flush=True)

COUNT = {"requests": 0}
DRAFT_N = int(os.environ.get("FAKE_LANE_DRAFT_N", "0") or "0")
DRAFT_ACC = int(os.environ.get("FAKE_LANE_DRAFT_ACCEPTED", "0") or "0")
FATAL_AFTER = int(os.environ.get("FAKE_LANE_FATAL_AFTER", "0") or "0")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        messages = payload.get("messages") or []
        prompt = messages[-1].get("content", "") if messages else ""
        max_tokens = int(payload.get("max_tokens") or 16)
        ignore_eos = bool(payload.get("ignore_eos"))
        if os.environ.get("FAKE_LANE_WRONG"):
            content = "wrong"
        elif "approved Orion fallback channel" in prompt:
            content = "vega-472"
        elif "Which bay was assigned" in prompt:
            content = "41"
        else:
            content = "synthetic answer"
        prompt_n = max(1, len(prompt) // 4)
        prompt_ms = prompt_n / 2.0
        predicted_n = max_tokens if ignore_eos else 2
        predicted_ms = predicted_n * 10.0
        total_ms = prompt_ms + predicted_ms
        resp = {
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "length" if ignore_eos else "stop",
            }],
            "timings": {
                "prompt_n": prompt_n, "cache_n": 0, "prompt_ms": prompt_ms,
                "predicted_n": predicted_n, "predicted_ms": predicted_ms,
                "total_ms": total_ms, "draft_n": DRAFT_N,
                "draft_n_accepted": DRAFT_ACC,
            },
        }
        COUNT["requests"] += 1
        if FATAL_AFTER and COUNT["requests"] >= FATAL_AFTER:
            print("ggml_vulkan: ErrorDeviceLost during decode", flush=True)
            COUNT["requests"] = -10**9
        self._send(200, resp)

def _stop(signum, frame):
    raise SystemExit(0)

for _name in ("SIGBREAK", "SIGTERM"):
    _sig = getattr(signal, _name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _stop)
        except (OSError, ValueError):
            pass

httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
try:
    httpd.serve_forever(poll_interval=0.05)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    httpd.server_close()
'''

def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")

def _cli(argv_list: list[str]) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="lab")
    sub = parser.add_subparsers(dest="command", required=True)
    cli_lane.register(sub)
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        args = parser.parse_args(argv_list)
        rc = int(args.func(args) or 0)
    return rc, out.getvalue(), err.getvalue()

class ArgvTests(unittest.TestCase):
    def test_parse_values_and_aliases(self):
        pairs = argv.parse(["-m", "x.gguf", "--ctx-size", "8192", "-t", "-1", "--no-warmup",
                            "--seed", "42", "--spec-type", "none"])
        self.assertEqual(pairs, [
            ("-m", "x.gguf"), ("-c", "8192"), ("-t", "-1"), ("--no-warmup", None),
            ("--seed", "42"), ("--spec-type", "none"),
        ])
        self.assertEqual(argv.canonical("--gpu-layers"), "-ngl")
        self.assertEqual(argv.canonical("--n-gpu-layers"), "-ngl")
        self.assertEqual(argv.canonical("--flash-attn"), "-fa")
        self.assertEqual(argv.canonical("--cache-type-k"), "-ctk")
        self.assertEqual(argv.canonical("--cache-type-v"), "-ctv")
        self.assertEqual(argv.canonical("--device"), "-dev")
        self.assertEqual(argv.canonical("--split-mode"), "-sm")
        self.assertEqual(argv.canonical("--tensor-split"), "-ts")
        self.assertEqual(argv.canonical("--threads"), "-t")
        self.assertEqual(argv.canonical("--parallel"), "-np")
        self.assertEqual(argv.canonical("--override-tensor"), "-ot")
        self.assertEqual(argv.canonical("-s"), "--seed")
        self.assertEqual(argv.canonical("-cram"), "--cache-ram")
        self.assertEqual(argv.canonical("-ctxcp"), "--ctx-checkpoints")
        self.assertEqual(argv.canonical("--fit"), "-fit")
        self.assertEqual(argv.canonical("--model"), "-m")

    def test_negative_numbers_and_missing_values(self):
        pairs = argv.parse(["-t", "-1", "-ts", "-0.5", "-c"])
        self.assertEqual(pairs, [("-t", "-1"), ("-ts", "-0.5"), ("-c", None)])
        with self.assertRaises(ValueError):
            argv.parse(["positional"])

    def test_no_value_flags_do_not_swallow(self):
        flags = [
            "--jinja", "--no-warmup", "--log-prefix", "--log-timestamps", "--no-mmap",
            "--mlock", "--metrics", "--slots", "--no-slots", "--verbose", "-v",
            "--cont-batching", "--no-cont-batching", "--kv-unified", "--no-kv-offload",
            "--swa-full", "--no-webui", "--check-tensors", "--embedding",
        ]
        for flag in flags:
            pairs = argv.parse([flag, "-c", "8192"])
            self.assertIsNone(pairs[0][1], flag)
            self.assertEqual(pairs[1], ("-c", "8192"), flag)
            self.assertEqual(argv.parse([flag])[0][1], None, flag)
        self.assertIsNone(argv.get(argv.parse(["--no-warmup", "--seed", "42"]), "--no-warmup"))
        self.assertEqual(argv.get(argv.parse(["--no-warmup", "--seed", "42"]), "--seed"), "42")

    def test_get_set_remove_and_roundtrip(self):
        pairs = argv.parse(["-c", "1", "-ub", "2", "-c", "3", "--no-warmup"])
        self.assertEqual(argv.get(pairs, "--ctx-size"), "3")
        self.assertTrue(argv.has(pairs, "-c"))
        pairs = argv.set_value(pairs, "--ctx-size", "99")
        self.assertEqual(argv.to_list(pairs),
                         ["-c", "99", "-ub", "2", "--no-warmup"])
        self.assertEqual(argv.set_value(pairs, "--seed", "42"),
                         pairs + [("--seed", "42")])
        pairs = argv.set_value(pairs, "--no-warmup", None)
        self.assertEqual(argv.get(pairs, "--no-warmup"), None)
        pairs = argv.remove(pairs, "--ubatch-size")
        self.assertFalse(argv.has(pairs, "-ub"))
        self.assertEqual(argv.to_list(argv.parse(["-m", "a", "-c", "1"])), ["-m", "a", "-c", "1"])

    def test_duplicates(self):
        self.assertEqual(argv.duplicates(["-c", "1", "-b", "2", "--ctx-size", "3"]), ["-c"])
        self.assertEqual(argv.duplicates(["-m", "a", "-fa", "on", "-c", "1"]), [])
        self.assertEqual(argv.duplicates(["--spec-type", "a", "--spec-type", "b"]), ["--spec-type"])

    def test_effective_last_wins(self):
        eff = argv.effective(["-c", "1", "-fa", "on", "--flash-attn", "off", "-ngl", "999",
                              "--gpu-layers", "10", "-s", "42", "--seed", "43", "--no-warmup"])
        self.assertEqual(eff["-c"], "1")
        self.assertEqual(eff["-fa"], "off")
        self.assertEqual(eff["-ngl"], "10")
        self.assertEqual(eff["--seed"], "43")
        self.assertIsNone(eff["--no-warmup"])
        self.assertNotIn("--spec-type", eff)

    def test_effective_spec_type_accumulates(self):
        self.assertEqual(argv.effective(["--spec-type", "none"])["--spec-type"], "none")
        self.assertEqual(
            argv.effective(["--spec-type", "draft-mtp",
                            "--spec-type", "ngram-mod,draft-mtp"])["--spec-type"],
            "draft-mtp,ngram-mod,draft-mtp",
        )
        self.assertEqual(
            argv.effective(["--spec-type", "none", "--spec-type", "ngram-mod"])["--spec-type"],
            "ngram-mod",
        )
        self.assertEqual(
            argv.effective(["--spec-type", "ngram-v2", "--spec-type", "none"])["--spec-type"],
            "none",
        )
        self.assertEqual(
            argv.effective(["--spec-type", "ngram-v2", "--spec-type", "draft-mtp"])["--spec-type"],
            "ngram-v2,draft-mtp",
        )

class LaneConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = jsonio.read_json(DATA)

    def _overrides_for(self, lane_id: str) -> lanes.Overrides:
        cfg = lanes.load_lane(lane_id)
        if "devices" in cfg.get("requires", []):
            return lanes.Overrides(devices="Vulkan1")
        return lanes.Overrides()

    def test_every_lane_resolves_with_saved_plan(self):
        ids = [lane_id for lane_id, _ in lanes.list_lanes()]
        self.assertEqual(set(ids), EXPECTED_LANES)
        # agent lanes run the serve plan as users run it (warmup, prompt cache, checkpoints): see
        # test_agent.AgentLaneTest
        for lane_id in sorted(i for i in EXPECTED_LANES if i.startswith("readme-")):
            cfg = lanes.load_lane(lane_id)
            self.assertTrue(cfg.get("description"), lane_id)
            resolved = lanes.resolve_lane(cfg, self._overrides_for(lane_id), self.fixture)
            self.assertEqual(resolved.lane, lane_id)
            self.assertEqual(argv.duplicates(resolved.argv), [], lane_id)
            self.assertEqual(resolved.argv.count("-m"), 1, lane_id)
            self.assertNotIn("--host", resolved.argv)
            self.assertNotIn("--port", resolved.argv)
            self.assertTrue(resolved.binary.endswith("llama-server.exe"), resolved.binary)
            self.assertIn("--no-warmup", resolved.argv)
            self.assertEqual(argv.get(argv.parse(resolved.argv), "--seed"), "42")
            self.assertEqual(argv.get(argv.parse(resolved.argv), "--cache-ram"), "0")
            self.assertEqual(argv.get(argv.parse(resolved.argv), "--ctx-checkpoints"), "0")
            self.assertEqual(resolved.env_extra["LLAMA_ARG_THREADS"], "8")
            self.assertEqual(resolved.env_extra["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
            self.assertEqual(resolved.bench["levels"], "1,3")
            self.assertEqual(resolved.bench["runs"], 1)
            self.assertEqual(resolved.bench["seed"], 42)
            self.assertEqual(resolved.bench["temperature"], 0.2)
            self.assertEqual(resolved.bench["top_p"], 0.9)
            self.assertIs(resolved.bench["warmup_shot"], True)
            self.assertEqual(resolved.bench["context_source"], "synthetic")
            self.assertIs(resolved.answers, True)
            self.assertEqual(resolved.expect, {"devices_from_plan": True, "n_ctx_from_plan": True})
            self.assertIsNotNone(resolved.plan, lane_id)

    def test_q4_fixture_values(self):
        cfg = lanes.load_lane("readme-q4")
        resolved = lanes.resolve_lane(cfg, lanes.Overrides(), self.fixture)
        pairs = argv.parse(resolved.argv)
        self.assertEqual(argv.get(pairs, "--model"), jsonio.read_json(DATA)["model"])
        self.assertEqual(argv.get(pairs, "-c"), "98304")
        self.assertEqual(argv.get(pairs, "-dev"), "Vulkan1,Vulkan0")
        self.assertEqual(argv.get(pairs, "-ts"), "22,20")
        self.assertEqual(argv.get(pairs, "--spec-type"), "ngram-v2")
        self.assertTrue(resolved.binary.endswith("build-vulkan-gcc16\\bin\\llama-server.exe") or
                        resolved.binary.endswith("build-vulkan-gcc16/bin/llama-server.exe"))
        rocm = lanes.resolve_lane(lanes.load_lane("readme-q4-rocm"), lanes.Overrides(), self.fixture)
        self.assertIn("build-rocm102", rocm.binary)

    def test_one_card_requires_devices(self):
        for lane_id in sorted(l for l in EXPECTED_LANES if l.endswith("-1card")):
            cfg = lanes.load_lane(lane_id)
            with self.assertRaises(lanes.LaneError) as ctx:
                lanes.resolve_lane(cfg, lanes.Overrides(), self.fixture)
            self.assertIn("--devices", str(ctx.exception))
        cfg = lanes.load_lane("readme-q4-1card")
        resolved = lanes.resolve_lane(cfg, lanes.Overrides(devices="Vulkan1"), self.fixture)
        self.assertEqual(argv.get(argv.parse(resolved.argv), "-dev"), "Vulkan1")

    def test_plan_that_hides_a_card_keeps_its_device_name(self):
        plan = json.loads(json.dumps(self.fixture))
        plan["env"]["HIP_VISIBLE_DEVICES"] = "1"
        plan["args"][plan["args"].index("-dev") + 1] = "ROCm0"
        resolved = lanes.resolve_lane(lanes.load_lane("readme-q4-1card-rocm"), lanes.Overrides(devices="ROCm1"), plan)
        self.assertEqual(argv.get(argv.parse(resolved.argv), "-dev"), "ROCm0")
        self.assertEqual(resolved.env_extra["HIP_VISIBLE_DEVICES"], "1")

    def test_unknown_lane_and_plan_file(self):
        with self.assertRaises(lanes.LaneError):
            lanes.load_lane("no-such-lane")
        with self.assertRaises(lanes.LaneError):
            lanes.load_lane("../lanes/readme-q4")
        cfg = lanes.load_lane("readme-q4")
        resolved = lanes.resolve_lane(cfg, lanes.Overrides(plan_file=str(DATA)))
        self.assertEqual(argv.get(argv.parse(resolved.argv), "-c"), "98304")
        with self.assertRaises(lanes.LaneError):
            lanes.resolve_lane(cfg, lanes.Overrides(plan_file=str(DATA) + ".missing"))

    def test_set_add_remove_defaults_env(self):
        cfg = {
            "lane": "unit",
            "description": "unit test lane",
            "binary": "build-vulkan-gcc16/bin/llama-server.exe",
            "plan": {
                "model": "models/m.gguf",
                "args": ["-c", "100", "-b", "8", "-ub", "4", "-fit", "on", "--no-warmup"],
                "env": {"A": "plan", "B": "plan", "GONE": "x"},
            },
            "defaults": {"-c": "50", "--seed": "42", "--cache-ram": "0", "--no-warmup": None},
            "set": {"--ctx-size": "200", "--no-warmup": None},
            "add": ["--log-prefix --log-timestamps"],
            "remove": ["-fit"],
            "env": {"A": "lane", "GONE": None, "B": None},
            "bench": {"levels": "0", "runs": 2, "warmup_shot": False},
            "answers": False,
            "expect": {"n_ctx_from_plan": True},
        }
        resolved = lanes.resolve_lane(cfg, lanes.Overrides(
            ctx=300, sets=["--seed=7", "-ub=9"], adds=["--mlock"],
            envs=["B=cli", "C=3"],
        ))
        pairs = argv.parse(resolved.argv)
        self.assertEqual(argv.get(pairs, "-c"), "300")
        self.assertEqual(argv.get(pairs, "-ub"), "9")
        self.assertEqual(argv.get(pairs, "--seed"), "7")
        self.assertEqual(argv.get(pairs, "--cache-ram"), "0")
        self.assertTrue(argv.has(pairs, "--no-warmup"))
        self.assertEqual(resolved.argv.count("--no-warmup"), 1)
        self.assertIn("--no-warmup", resolved.argv)
        self.assertIn("--log-prefix", resolved.argv)
        self.assertIn("--log-timestamps", resolved.argv)
        self.assertIn("--mlock", resolved.argv)
        self.assertFalse(argv.has(pairs, "-fit"))
        self.assertEqual(argv.duplicates(resolved.argv), [])
        self.assertEqual(argv.get(pairs, "-m"), "models/m.gguf")
        self.assertEqual(resolved.argv[:2], ["-m", "models/m.gguf"])
        self.assertEqual(resolved.env_extra, {"A": "lane", "GONE": None, "B": "cli", "C": "3"})
        self.assertEqual(resolved.bench["levels"], "0")
        self.assertEqual(resolved.bench["runs"], 2)
        self.assertIs(resolved.bench["warmup_shot"], False)
        self.assertIs(resolved.answers, False)
        self.assertEqual(resolved.expect, {"devices_from_plan": False, "n_ctx_from_plan": True})

    def test_duplicate_after_edits_is_rejected(self):
        cfg = {
            "lane": "dup",
            "binary": "build-vulkan/bin/llama-server.exe",
            "plan": {"model": "m.gguf", "args": ["-c", "10"]},
            "add": ["-c 20"],
        }
        with self.assertRaises(lanes.LaneError) as ctx:
            lanes.resolve_lane(cfg)
        self.assertIn("duplicate", str(ctx.exception))
        cfg2 = {
            "lane": "dup2",
            "binary": "build-vulkan/bin/llama-server.exe",
            "plan": {"model": "m.gguf", "args": ["-c", "10", "-b", "2"]},
            "remove": ["--ctx-size"],
            "add": ["-c 20"],
        }
        resolved = lanes.resolve_lane(cfg2)
        self.assertEqual(argv.get(argv.parse(resolved.argv), "-c"), "20")
        self.assertEqual(argv.duplicates(resolved.argv), [])

    def test_dry_run_starts_nothing_and_skips_serve(self):
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td) / "runs"
            with mock.patch.object(cli_lane, "RUNS_DIR", runs), \
                    mock.patch.object(cli_lane.procs, "preflight", return_value=[]), \
                    mock.patch.object(cli_lane.server, "Server", side_effect=AssertionError("started")), \
                    mock.patch.object(lanes, "_serve_plan", side_effect=AssertionError("serve.ps1 ran")):
                rc, out, err = _cli(["lane", "readme-q4", "--plan-file", str(DATA), "--dry-run"])
            self.assertEqual(rc, 0, err)
            data = json.loads(out)
            self.assertEqual(data["lane"], "readme-q4")
            self.assertIn("--no-warmup", data["argv"])
            self.assertEqual(data["env_diff"]["added"]["LLAMA_ARG_THREADS"], "8")
            self.assertEqual(data["bench"]["levels"], "1,3")
            self.assertIs(data["answers"], True)
            self.assertFalse(runs.exists())

    def test_dry_run_preflight_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "runs.sqlite"
            with mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(db_path)}), \
                    mock.patch.object(cli_lane.procs, "preflight",
                                      return_value=["llama-server is still running (PID 5)"]):
                rc, out, err = _cli(["lane", "readme-q4", "--plan-file", str(DATA), "--dry-run"])
            self.assertEqual(rc, 2)
            self.assertEqual(out, "")
            self.assertIn("preflight", err)
            self.assertIn("llama-server is still running", err)
            self.assertFalse(db_path.exists())

class LaneEndToEndTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.fake_server = self.tmp / "fake_lane_server.py"
        _write(self.fake_server, FAKE_LANE_SERVER)
        self.model = self.tmp / "model.gguf"
        self.model.write_bytes(b"GGUF-fake")
        self.lanes_dir = self.tmp / "lanes"
        self.runs_dir = self.tmp / "runs"
        self.extra_env: dict[str, str] = {}
        self.lane_env: dict[str, str] = {}
        self.db_path = self.tmp / "runs.sqlite"
        env_patch = mock.patch.dict(
            os.environ, {"LAB_RUNS_DB": str(self.db_path)}, clear=False
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for patcher in (
            mock.patch.object(sysinfo, "git_state", side_effect=_fake_git_state),
            mock.patch.object(sysinfo, "system_events", return_value=[]),
            mock.patch.object(
                sysinfo, "sensors_before_run",
                return_value={"available": False, "reason": "test"},
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self._td.cleanup()

    def _db_rows(self, kind=None) -> list[dict]:
        with record.open_db(self.db_path) as db:
            return db.runs(kind=kind, limit=0)

    def _event_patcher(self, recent_calls_before_event: int | None, always: bool = False):
        state = {"recent": 0}

        def fake_events(since_iso, until_iso=None, max_events=50):
            since = sysinfo.parse_time(since_iso)
            moment = dt.datetime.now(dt.timezone.utc)
            if since is None or (moment - since) > dt.timedelta(hours=1):
                return []
            state["recent"] += 1
            if always or (
                recent_calls_before_event is not None
                and state["recent"] >= recent_calls_before_event
            ):
                return [dict(ALERT_EVENT)]
            return []

        return state, mock.patch.object(sysinfo, "system_events", side_effect=fake_events)

    def _make_lane(self, lane_id: str = "fake-lane", *, requires=None, expect=None,
                   env_extra=None, args_extra=None) -> None:
        env = {"FAKE_LANE_DUMP": str(self.tmp / "dump.json")}
        env.update(self.lane_env)
        env.update(env_extra or {})
        args = ["-c", "8192", "-fa", "on", "-ngl", "999", "-dev", "Vulkan1,Vulkan0",
                "-sm", "layer", "-ts", "1,1", "-b", "8192", "-ub", "1024", "-t", "8",
                "-np", "1", "-fit", "off", "--jinja", "--spec-type", "ngram-v2"]
        args.extend(args_extra or [])
        doc = {
            "lane": lane_id,
            "description": "fake lane for tests",
            "binary": str(self.fake_server),
            "plan": {"model": str(self.model), "args": args, "env": env},
            "defaults": {"--no-warmup": None, "--seed": "42", "--cache-ram": "0",
                         "--ctx-checkpoints": "0"},
            "env": {"LLAMA_ARG_THREADS": "8"},
            "bench": {"levels": "0", "runs": 1, "seed": 42, "temperature": 0.2,
                      "top_p": 0.9, "warmup_shot": True, "context_source": "synthetic"},
            "answers": True,
            "expect": expect or {"devices_from_plan": True, "n_ctx_from_plan": True},
        }
        if requires:
            doc["requires"] = requires
        jsonio.write_json(self.lanes_dir / f"{lane_id}.json", doc)

    def _run(self, argv_list: list[str]) -> tuple[int, str, str]:
        env_patch = mock.patch.dict(os.environ, self.extra_env, clear=False)
        with env_patch, \
                mock.patch.object(lanes, "LANES_DIR", self.lanes_dir), \
                mock.patch.object(cli_lane, "RUNS_DIR", self.runs_dir), \
                mock.patch.object(cli_lane.procs, "preflight", return_value=[]):
            return _cli(argv_list)

    def _only_run_dir(self, lane_id: str) -> Path:
        lane_dir = self.runs_dir / lane_id
        dirs = sorted(p for p in lane_dir.iterdir() if p.is_dir())
        self.assertEqual(len(dirs), 1, dirs)
        return dirs[0]

    def test_ok_run_with_answers_and_draft_counts(self):
        self.lane_env = {"FAKE_LANE_DRAFT_N": "5", "FAKE_LANE_DRAFT_ACCEPTED": "4"}
        self._make_lane()
        rc, out, err = self._run(["lane", "fake-lane", "--tag", "t1"])
        self.assertEqual(rc, 0, out + err)
        run_dir = self._only_run_dir("fake-lane")
        self.assertTrue(run_dir.name.endswith("-t1"), run_dir.name)
        result = jsonio.read_json(run_dir / "result.json")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["lane"], "fake-lane")
        self.assertEqual(result["port"], result["port"])
        self.assertEqual(result["leftover"], [])
        self.assertTrue(result["server_stop"]["graceful"])
        self.assertEqual(result["server_stop"]["exit_code"], 0)
        self.assertEqual(result["fatal_lines"], [])
        self.assertEqual(result["env_diff"]["added"]["LLAMA_ARG_THREADS"], "8")
        self.assertEqual(result["model"], str(self.model))
        self.assertEqual(argv.duplicates(result["argv"]), [])
        self.assertNotIn("--host", result["argv"])
        self.assertIn("--no-warmup", result["argv"])
        self.assertEqual(argv.get(argv.parse(result["argv"]), "--seed"), "42")
        lane_json = jsonio.read_json(run_dir / "lane.json")
        self.assertEqual(lane_json["lane"], "fake-lane")
        self.assertIn("plan", lane_json)
        self.assertEqual(lane_json["port"], result["port"])

        self.assertEqual(len(result["levels"]), 1)
        level = result["levels"][0]
        self.assertEqual(level["level"], 0)
        self.assertEqual(level["status"], "ok")
        self.assertGreater(level["prompt_n"], 0)
        self.assertAlmostEqual(level["prefill_tps"], 2000.0, places=1)
        self.assertAlmostEqual(level["decode_tps"], 100.0, places=1)
        self.assertEqual(level["draft_n"], 5)
        self.assertEqual(level["draft_n_accepted"], 4)

        bench_record = jsonio.read_json(run_dir / "bench-l0.json")
        self.assertEqual(bench_record["expected"], None)
        self.assertIsNone(bench_record["correct"])
        self.assertEqual(bench_record["message"]["content"], "synthetic answer")
        self.assertEqual(result["bench_hashes"]["0"], bench_record["response_sha256"])
        self.assertIn("ANSWER L0 early-record: expected='vega-472' got='vega-472'", out)
        self.assertIn("ANSWER L0 middle-record: expected='41' got='41'", out)
        self.assertRegex(out, r"fake-lane L0 prompt=\d+ pp=2000\.0 tg=100\.00 acc=4/5")
        self.assertEqual(len(result["answers"]), 2)
        for entry in result["answers"]:
            self.assertTrue(entry["correct"], entry)
            path = run_dir / entry["file"]
            self.assertTrue(path.is_file(), path)
            record = jsonio.read_json(path)
            self.assertEqual(record["correct"], True)
            self.assertEqual(entry["response_sha256"], record["response_sha256"])
            self.assertEqual(result["answer_hashes"][f"l0-{entry['name']}"],
                             record["response_sha256"])
        self.assertEqual(jsonio.read_json(run_dir / "l0-early-record.json")["expected"], "vega-472")
        self.assertEqual(jsonio.read_json(run_dir / "l0-middle-record.json")["expected"], "41")

        bench_dirs = [p for p in (run_dir / "bench2").iterdir() if p.is_dir()]
        self.assertEqual(len(bench_dirs), 1)
        exchange = jsonio.read_json(bench_dirs[0] / "exchange-l0-s1.json")
        self.assertIn("prompt", exchange)
        self.assertIn("response", exchange)
        self.assertIn("## CONTEXT", exchange["prompt"])

        dump = jsonio.read_json(self.tmp / "dump.json")
        self.assertEqual(dump["env"]["LLAMA_ARG_THREADS"], "8")
        self.assertEqual(dump["argv"].count("--port"), 1)
        self.assertEqual(dump["argv"].count("--host"), 1)
        self.assertEqual(argv.duplicates(dump["argv"]), [])

        self.assertTrue(result["record_uid"])
        self.assertIn(f"record: {result['record_uid']}", out)
        rows = self._db_rows("lane")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["uid"], result["record_uid"])
        self.assertEqual(row["kind"], "lane")
        self.assertEqual(row["name"], "fake-lane-t1")
        self.assertEqual(row["lane"], "fake-lane")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], 0)
        self.assertEqual(row["binary"], str(self.fake_server))
        self.assertEqual(row["model"], str(self.model))
        self.assertEqual(
            row["argv"][-4:], ["--host", "127.0.0.1", "--port", str(result["port"])]
        )
        self.assertEqual(row["argv"][row["argv"].index("-m") + 1], str(self.model))
        self.assertEqual(row["env"]["vars"]["LLAMA_ARG_THREADS"], "8")
        self.assertEqual(row["path"], str(run_dir))
        self.assertEqual(row["result"]["levels"][0]["level"], 0)
        self.assertEqual(len(row["result"]["answers"]), 2)
        self.assertEqual(row["events_before"], [])
        self.assertEqual(row["events_during"], [])

    def test_wrong_answer_fails(self):
        self._make_lane(env_extra={"FAKE_LANE_WRONG": "1"})
        rc, out, err = self._run(["lane", "fake-lane"])
        self.assertEqual(rc, 1, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "failed")
        self.assertIn("wrong answer", result["error"])
        self.assertEqual(result["levels"][0]["status"], "ok")
        self.assertEqual(result["levels"][0]["draft_n"], 0)
        self.assertIn("acc=0/0", out)
        self.assertTrue(all(a["correct"] is False for a in result["answers"]))
        self.assertTrue(result["server_stop"]["graceful"])
        self.assertEqual(result["leftover"], [])

    def test_fatal_line_after_bench_marks_interrupted(self):
        self._make_lane(env_extra={"FAKE_LANE_FATAL_AFTER": "2"})
        rc, out, err = self._run(["lane", "fake-lane"])
        self.assertEqual(rc, 2, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "interrupted")
        self.assertTrue(any("ErrorDeviceLost" in line for line in result["fatal_lines"]))
        self.assertTrue(result["server_stop"]["graceful"])
        self.assertEqual(result["leftover"], [])
        self.assertEqual(result["answers"], [])

    def test_fatal_line_on_start_marks_interrupted(self):
        self._make_lane(env_extra={"FAKE_LANE_FATAL_ON_START": "1"})
        rc, out, err = self._run(["lane", "fake-lane"])
        self.assertEqual(rc, 2, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "interrupted")
        self.assertTrue(any("ErrorDeviceLost" in line for line in result["fatal_lines"]))
        self.assertIn("ErrorDeviceLost", result["error"])

    def test_expect_n_ctx_and_devices_mismatch_fails(self):
        self._make_lane(env_extra={"FAKE_LANE_CTX": "4096"})
        rc, out, err = self._run(["lane", "fake-lane"])
        self.assertEqual(rc, 1, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "failed")
        self.assertIn("n_ctx", result["error"])
        self.assertTrue(result["server_stop"]["graceful"])

        with tempfile.TemporaryDirectory() as td:
            self.runs_dir = Path(td) / "runs"
            self.lane_env = {"FAKE_LANE_DROP_DEV": "1"}
            self._make_lane(lane_id="fake-dev")
            rc, out, err = self._run(["lane", "fake-dev"])
            self.assertEqual(rc, 1, out + err)
            result = jsonio.read_json(self._only_run_dir("fake-dev") / "result.json")
            self.assertEqual(result["status"], "failed")
            self.assertIn("devices", result["error"])

    def test_preflight_refusal_creates_nothing(self):
        self._make_lane()
        with mock.patch.object(lanes, "LANES_DIR", self.lanes_dir), \
                mock.patch.object(cli_lane, "RUNS_DIR", self.runs_dir), \
                mock.patch.object(cli_lane.procs, "preflight", return_value=["port 8080 is busy"]):
            rc, out, err = _cli(["lane", "fake-lane", "--tag", "r1"])
        self.assertEqual(rc, 2)
        self.assertIn("preflight", err)
        self.assertFalse((self.runs_dir / "fake-lane").exists())
        rows = self._db_rows("lane")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["status"], "refused")
        self.assertEqual(row["exit_code"], 2)
        self.assertEqual(row["kind"], "lane")
        self.assertEqual(row["lane"], "fake-lane")
        self.assertEqual(row["name"], "fake-lane-r1")
        self.assertEqual(row["binary"], str(self.fake_server))
        self.assertEqual(row["model"], str(self.model))
        self.assertIsNone(row["argv"])
        self.assertIsNone(row["path"])
        self.assertEqual(row["result"]["problems"], ["port 8080 is busy"])
        self.assertIn(f"record: {row['uid']}", out)

    def test_new_system_event_after_level_stops_gracefully(self):
        self._make_lane()
        state, patcher = self._event_patcher(3)
        with patcher:
            rc, out, err = self._run(
                ["lane", "fake-lane", "--levels", "0,1", "--no-answers"]
            )
        self.assertEqual(rc, 2, out + err)
        run_dir = self._only_run_dir("fake-lane")
        result = jsonio.read_json(run_dir / "result.json")
        self.assertEqual(result["status"], "interrupted")
        reason = (
            "new system event: Microsoft-Windows-WHEA-Logger 18 "
            "2026-12-20T10:00:00.0000000Z"
        )
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["error"], reason)
        self.assertEqual([entry["level"] for entry in result["levels"]], [0, 1])
        self.assertTrue(all(entry["status"] == "ok" for entry in result["levels"]))
        self.assertEqual(result["answers"], [])
        self.assertTrue(result["server_stop"]["graceful"])
        self.assertEqual(result["server_stop"]["exit_code"], 0)
        self.assertEqual(result["leftover"], [])
        self.assertEqual(len(result["events_during"]), 1)
        rows = self._db_rows("lane")
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertEqual(rows[0]["exit_code"], 2)
        self.assertEqual(len(rows[0]["events_during"]), 1)
        self.assertGreaterEqual(state["recent"], 3)

    def test_ignore_events_keeps_running(self):
        self._make_lane()
        state, patcher = self._event_patcher(None, always=True)
        with patcher:
            rc, out, err = self._run(
                ["lane", "fake-lane", "--levels", "0,1", "--no-answers", "--ignore-events"]
            )
        self.assertEqual(rc, 0, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["levels"]), 2)
        self.assertEqual(result["events_during"], [])
        self.assertIsNone(result["reason"])
        self.assertEqual(self._db_rows("lane")[0]["status"], "ok")
        self.assertLessEqual(state["recent"], 1)

    def test_events_before_warns_and_does_not_stop(self):
        self._make_lane()
        with mock.patch.object(
            sysinfo, "system_events", side_effect=lambda *a, **k: [dict(ALERT_EVENT)]
        ):
            rc, out, err = self._run(["lane", "fake-lane", "--no-answers"])
        self.assertEqual(rc, 0, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-lane") / "result.json")
        self.assertEqual(result["status"], "ok")
        self.assertIn("warning: system events since the previous run", out)
        self.assertIn("Microsoft-Windows-WHEA-Logger 18 2026-12-20T10:00:00.0000000Z", out)
        self.assertEqual(len(result["events_before"]), 1)
        self.assertEqual(result["events_during"], [])
        self.assertEqual(len(self._db_rows("lane")[0]["events_before"]), 1)

    def test_requires_devices_and_override(self):
        self._make_lane(lane_id="fake-1card", requires=["devices"])
        rc, out, err = self._run(["lane", "fake-1card"])
        self.assertEqual(rc, 2)
        self.assertIn("--devices", err)
        self.assertFalse((self.runs_dir / "fake-1card").exists())
        rc, out, err = self._run(["lane", "fake-1card", "--devices", "Vulkan1"])
        self.assertEqual(rc, 0, out + err)
        result = jsonio.read_json(self._only_run_dir("fake-1card") / "result.json")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(argv.get(argv.parse(result["argv"]), "-dev"), "Vulkan1")
        dump = jsonio.read_json(self.tmp / "dump.json")
        self.assertEqual(dump["argv"][dump["argv"].index("-dev") + 1], "Vulkan1")

    def test_cli_lanes_lists_real_lanes(self):
        rc, out, err = _cli(["lanes"])
        self.assertEqual(rc, 0, err)
        for lane_id in EXPECTED_LANES:
            self.assertIn(lane_id, out)

class Bench2HelperTests(unittest.TestCase):
    def test_save_exchanges_cli_option(self):
        parser = bench2.build_parser()
        self.assertTrue(parser.parse_args(["run", "--save-exchanges"]).save_exchanges)
        self.assertFalse(parser.parse_args(["run"]).save_exchanges)

    def test_save_exchange_utf8(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bench2.save_exchange(tmp, "exchange-l0-s1", "привет", {
                "choices": [{"message": {"content": "ответ"}}],
            })
            raw = (tmp / "exchange-l0-s1.json").read_bytes()
            self.assertIn("привет".encode("utf-8"), raw)
            self.assertIn("ответ".encode("utf-8"), raw)
            self.assertNotIn(b"\\u", raw)
            self.assertTrue(raw.endswith(b"\n"))
            loaded = jsonio.read_json(tmp / "exchange-l0-s1.json")
            self.assertEqual(loaded["prompt"], "привет")
            self.assertEqual(loaded["response"]["choices"][0]["message"]["content"], "ответ")

    def test_runtime_path_prepend_rocm_from_cache(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build = tmp / "build-rocm-test"
            (build / "bin").mkdir(parents=True)
            compiler = "C:/Users/x/rocm102-venv/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++.exe"
            (build / "CMakeCache.txt").write_text(
                f"CMAKE_CXX_COMPILER:STRING={compiler}\n", encoding="utf-8")
            out = bench2.runtime_path_prepend(build / "bin" / "llama-server.exe")
            self.assertEqual(len(out), 1, out)
            norm = out[0].replace("\\", "/")
            self.assertTrue(norm.endswith("_rocm_sdk_devel/bin"), norm)
            self.assertNotIn("llvm", norm)
            self.assertNotIn("7.1", norm)
            self.assertNotIn("strawberry", norm.lower())
            # a build without a cache gets no hard-coded fallback
            build2 = tmp / "build-rocm-empty"
            (build2 / "bin").mkdir(parents=True)
            self.assertEqual(bench2.runtime_path_prepend(build2 / "bin" / "llama-server.exe"), [])

    def test_runtime_path_prepend_vulkan_has_no_stale_paths(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "build-vulkan-fake" / "bin" / "llama-server.exe"
            out = bench2.runtime_path_prepend(bin_path)
            for entry in out:
                self.assertNotIn("strawberry", entry.lower())
                self.assertNotIn("rocm\\7.1", entry.lower())
                self.assertNotIn("rocm/7.1", entry.lower())
            if os.name == "nt" and (paths.PARENT / "toolchains" / "winlibs-ucrt" / "mingw64" / "bin").is_dir():
                self.assertEqual([Path(p) for p in out],
                                 [paths.PARENT / "toolchains" / "winlibs-ucrt" / "mingw64" / "bin"])

    def test_apply_labkit_toolchain_rocm_only_path_and_sdk_vars(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sdk = tmp / "_rocm_sdk_devel"
            (sdk / "bin").mkdir(parents=True)
            (sdk / "lib" / "llvm" / "bin").mkdir(parents=True)
            build = tmp / "build-rocm-test"
            (build / "bin").mkdir(parents=True)
            (build / "CMakeCache.txt").write_text(
                f"CMAKE_CXX_COMPILER:STRING={sdk}/lib/llvm/bin/clang++.exe\n"
                "GGML_HIP:BOOL=ON\n",
                encoding="utf-8",
            )
            env = {"PATH": str(tmp / "sentinel"), "KEEP": "1"}
            ok = bench2._apply_labkit_toolchain(str(build / "bin" / "llama-server.exe"), env)
            self.assertTrue(ok)
            self.assertEqual(env["KEEP"], "1")
            self.assertEqual(Path(env["HIP_PATH"]).resolve(), sdk.resolve())
            self.assertEqual(Path(env["ROCM_PATH"]).resolve(), sdk.resolve())
            self.assertNotIn("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", env)
            parts = env["PATH"].split(os.pathsep)
            self.assertEqual(Path(parts[0]).resolve(), (sdk / "bin").resolve(), parts)
            self.assertIn(str(tmp / "sentinel"), parts)

    def test_apply_labkit_toolchain_vulkan_does_not_add_vk_env(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build = tmp / "build-vulkan-test"
            (build / "bin").mkdir(parents=True)
            env = {"PATH": str(tmp / "sentinel")}
            ok = bench2._apply_labkit_toolchain(str(build / "bin" / "llama-server.exe"), env)
            self.assertTrue(ok)
            self.assertEqual(set(env), {"PATH"})
            self.assertIn(str(tmp / "sentinel"), env["PATH"].split(os.pathsep))
            if paths.mingw_bin() is not None:
                self.assertEqual(Path(env["PATH"].split(os.pathsep)[0]).resolve(),
                                 paths.mingw_bin().resolve())

    def test_resolve_server_bin_prefers_rocm102(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("build-rocm102", "build-rocm", "build-vulkan-gcc16"):
                exe = root / name / "bin" / "llama-server.exe"
                exe.parent.mkdir(parents=True)
                exe.write_bytes(b"")
            cfg = types.SimpleNamespace(args=types.SimpleNamespace(server_bin=None), backend="rocm")
            with mock.patch.object(bench2, "_build_roots", return_value=(root,)):
                found = bench2.resolve_server_bin(cfg)
            self.assertEqual(found, root / "build-rocm102" / "bin" / "llama-server.exe")
            (root / "build-rocm102" / "bin" / "llama-server.exe").unlink()
            with mock.patch.object(bench2, "_build_roots", return_value=(root,)):
                found = bench2.resolve_server_bin(cfg)
            self.assertEqual(found, root / "build-rocm" / "bin" / "llama-server.exe")

    def test_resolve_model_skips_mmproj(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            models.mkdir()
            (models / "mmproj-F16.gguf").write_bytes(b"x")
            (models / "zz-model.gguf").write_bytes(b"x")
            cfg = types.SimpleNamespace(args=types.SimpleNamespace(model=None))
            with mock.patch.object(bench2, "ROOT", root), \
                    mock.patch.object(bench2, "LOAD_GGUF_FALLBACK", []):
                found = bench2.resolve_model(cfg)
            self.assertEqual(found, models / "zz-model.gguf")
        fallbacks = bench2._load_fallbacks()
        self.assertTrue(str(fallbacks[0]).replace("\\", "/").endswith(
            "models/Qwen3.8-27B-UD-Q4_K_M.gguf"), fallbacks)
        self.assertFalse(any("Qwen3.8-27B-Q4_K_M.gguf" in str(p) for p in fallbacks))

    def test_stop_server_default_grace_is_120(self):
        default = inspect.signature(bench2.stop_server).parameters["timeout"].default
        self.assertEqual(default, 120.0)

if __name__ == "__main__":
    unittest.main()
