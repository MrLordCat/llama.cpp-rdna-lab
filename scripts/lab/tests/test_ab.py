"""A/B runner tests: arm parsing, dry-run order, fake-server comparison and refusal.

No GPU, no real llama-server, no model files; two fake HTTP servers with
different speeds stand in for two builds.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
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

from labkit import ab, cli_lane, jsonio, lanes, procs, record, sysinfo  # noqa: E402

import lab as lab_cli  # noqa: E402

DATA = _LAB_DIR / "tests" / "data" / "serve_q4.json"

FAKE_AB_SERVER = '''"""Fake llama-server for A/B tests: timings scaled by SPEED, answers fixed."""
import json
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPEED = __SPEED__

def arg(name, default=None):
    if name in sys.argv:
        idx = sys.argv.index(name)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default

port = int(arg("--port", "18100"))
ctx = arg("-c", "4096")
devices = [d for d in (arg("-dev", "Vulkan1") or "").split(",") if d]
for dev in devices:
    print("ggml_vulkan: using device %s (AMD Radeon RX 9070 XT) | 15419 MiB free" % dev, flush=True)
print("llama_context: n_ctx = %s" % ctx, flush=True)
print("llama_server: server is listening on http://127.0.0.1:%d" % port, flush=True)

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
        if "approved Orion fallback channel" in prompt:
            content = "vega-472"
        elif "Which bay was assigned" in prompt:
            content = "41"
        else:
            content = "synthetic answer" + ("" if SPEED == 1.0 else " speed %s" % SPEED)
        prompt_n = max(1, len(prompt) // 4)
        prompt_ms = prompt_n / (2.0 * SPEED)
        predicted_n = max_tokens if ignore_eos else 2
        predicted_ms = predicted_n * 10.0 / SPEED
        total_ms = prompt_ms + predicted_ms
        resp = {
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "length" if ignore_eos else "stop",
            }],
            "timings": {
                "prompt_n": prompt_n, "cache_n": 0, "prompt_ms": prompt_ms,
                "predicted_n": predicted_n, "predicted_ms": predicted_ms,
                "total_ms": total_ms, "draft_n": 0, "draft_n_accepted": 0,
            },
        }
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

def _fake_git_state(root=None):
    return {
        "commit": "a" * 40,
        "short": "a" * 9,
        "dirty": True,
        "diff_sha256": "b" * 64,
        "branch": "master",
    }

def _write_lane(path: Path, model: Path, binary: Path) -> None:
    doc = {
        "lane": "fake-ab-lane",
        "description": "fake A/B lane",
        "binary": str(binary),
        "plan": {
            "model": str(model),
            "args": [
                "-c", "8192", "-fa", "on", "-ngl", "999", "-dev", "Vulkan1,Vulkan0",
                "-sm", "layer", "-ts", "1,1", "-b", "8192", "-ub", "1024", "-t", "8",
                "-np", "1", "-fit", "off", "--jinja", "--spec-type", "ngram-v2",
            ],
            "env": {},
        },
        "defaults": {
            "--no-warmup": None, "--seed": "42", "--cache-ram": "0",
            "--ctx-checkpoints": "0",
        },
        "env": {"LLAMA_ARG_THREADS": "8"},
        "bench": {
            "levels": "0", "runs": 1, "seed": 42, "temperature": 0.2,
            "top_p": 0.9, "warmup_shot": True, "context_source": "synthetic",
        },
        "answers": True,
        "expect": {"devices_from_plan": True, "n_ctx_from_plan": True},
    }
    jsonio.write_json(path, doc)

def _lab_main(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = lab_cli.main(argv)
    return code, out.getvalue(), err.getvalue()

class AbUnitTests(unittest.TestCase):
    def test_parse_arms_order_and_vary(self):
        arms = ab.parse_arms([
            "old:bin=build-a/bin/llama-server.exe",
            "new:bin=build-b/bin/llama-server.exe,set=-ub=512,set=-ts=22,20,env=GGML_VK_TEST=1",
        ])
        self.assertEqual([arm.name for arm in arms], ["old", "new"])
        self.assertEqual(arms[0].binary, "build-a/bin/llama-server.exe")
        self.assertEqual(arms[1].sets, {"-ub": "512", "-ts": "22,20"})
        self.assertEqual(arms[1].envs, {"GGML_VK_TEST": "1"})
        self.assertEqual(
            ab.vary_dimensions(arms), ["binary", "argv:-ub", "argv:-ts", "env:GGML_VK_TEST"]
        )
        self.assertEqual([arm.name for arm in ab.run_order(arms)], ["old", "new"])
        self.assertEqual(
            [arm.name for arm in ab.run_order(arms, r2=True)], ["old", "new", "new", "old"]
        )
        no_value = ab.parse_arms(["a:bin=x", "b:set=--no-warmup"])[1]
        self.assertEqual(no_value.sets, {"--no-warmup": None})
        aliases = ab.parse_arms(["a:bin=x", "b:set=--ubatch-size=512"])
        self.assertEqual(ab.vary_dimensions(aliases), ["binary", "argv:-ub"])
        for bad in (
            ["only:bin=x"],
            ["a:bin=x", "a:bin=y"],
            ["a:bin=x", "b:weight=heavy"],
            ["a:bin=x", "b:set=no-dash"],
            ["a:bin=x", "b:env=NOEQUALS"],
            ["no-colon"],
            ["a:", "b:bin=x"],
        ):
            with self.assertRaises(ab.AbError, msg=bad):
                ab.parse_arms(bad)

    def test_apply_arm_merges_set_and_env(self):
        cfg = {
            "lane": "x", "binary": "old.exe", "plan": {"model": "m", "args": []},
            "set": {"-c": "1"}, "env": {"A": "1"},
        }
        out = ab.apply_arm(cfg, ab.Arm("new", binary="new.exe", sets={"-ub": "512"},
                                        envs={"B": "2"}))
        self.assertEqual(out["binary"], "new.exe")
        self.assertEqual(out["set"], {"-c": "1", "-ub": "512"})
        self.assertEqual(out["env"], {"A": "1", "B": "2"})
        self.assertEqual(cfg["binary"], "old.exe")
        self.assertEqual(cfg["set"], {"-c": "1"})

    def test_level_comparison_and_hashes(self):
        arm_a, arm_b = ab.Arm("a"), ab.Arm("b")

        def rec(arm, pp, tg):
            return {
                "arm": arm,
                "result": {
                    "levels": [{
                        "level": 1, "prefill_tps": pp, "decode_tps": tg,
                        "draft_n": 4, "draft_n_accepted": 2,
                    }],
                    "bench_hashes": {"1": "x"},
                    "answer_hashes": {"l1-early-record": "y"},
                },
            }

        records = [
            rec("a", 1000.0, 50.0), rec("b", 1100.0, 55.0),
            rec("b", 1120.0, 54.0), rec("a", 1040.0, 51.0),
        ]
        levels = ab._level_comparison(records, [arm_a, arm_b])
        self.assertEqual(len(levels), 1)
        row = levels[0]
        self.assertAlmostEqual(row["a"]["prefill_tps"]["mean"], 1020.0)
        self.assertAlmostEqual(row["b"]["prefill_tps"]["mean"], 1110.0)
        self.assertAlmostEqual(
            row["delta_pct"]["prefill_tps"], (1110.0 - 1020.0) / 1020.0 * 100.0, places=3
        )
        self.assertAlmostEqual(
            row["a"]["prefill_tps"]["spread_pct"], 40.0 / 1020.0 * 100.0, places=3
        )
        self.assertAlmostEqual(
            row["b"]["prefill_tps"]["spread_pct"], 20.0 / 1110.0 * 100.0, places=3
        )
        self.assertEqual(row["a"]["draft"]["draft_n"], 8)
        self.assertEqual(row["a"]["draft"]["accepted"], 4)
        self.assertAlmostEqual(row["a"]["draft"]["accept_rate_pct"], 50.0)
        hashes = ab._hash_comparison(records, [arm_a, arm_b])
        self.assertTrue(hashes["bench_equal"])
        self.assertTrue(hashes["answers_equal"])
        self.assertEqual(hashes["bench_per_level"], {"1": True})
        mixed = [
            rec("a", 1000.0, 50.0),
            {
                "arm": "b",
                "result": {
                    "levels": [{"level": 1, "prefill_tps": 1000.0, "decode_tps": 50.0}],
                    "bench_hashes": {"1": "z"},
                    "answer_hashes": {"l1-early-record": "y"},
                },
            },
        ]
        hashes = ab._hash_comparison(mixed, [arm_a, arm_b])
        self.assertFalse(hashes["bench_equal"])
        self.assertTrue(hashes["answers_equal"])
        single = [rec("a", 1000.0, 50.0)]
        hashes = ab._hash_comparison(single, [arm_a, arm_b])
        self.assertIsNone(hashes["bench_equal"])
        levels = ab._level_comparison([rec("a", 1000.0, 50.0)], [arm_a, arm_b])
        self.assertIsNone(levels[0]["a"]["prefill_tps"]["spread_pct"])
        self.assertIsNone(levels[0]["delta_pct"]["prefill_tps"])

class AbDryRunTests(unittest.TestCase):
    def test_dry_run_orders_and_argv_env_diff(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs = tmp / "runs"
            ab_dir = tmp / "ab"
            db_path = tmp / "runs.sqlite"
            with mock.patch.object(procs, "preflight", return_value=[]), \
                    mock.patch.object(cli_lane, "RUNS_DIR", runs), \
                    mock.patch.object(ab, "AB_DIR", ab_dir), \
                    mock.patch.object(
                        lanes, "_serve_plan", side_effect=AssertionError("serve.ps1 ran")
                    ), \
                    mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(db_path)}):
                code, out, err = _lab_main([
                    "ab", "readme-q4",
                    "--arm", "old:bin=build-old/bin/llama-server.exe",
                    "--arm", "new:bin=build-new/bin/llama-server.exe,set=-ub=512,env=GGML_VK_TEST=1",
                    "--plan-file", str(DATA), "--dry-run",
                ])
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertEqual(payload["status"], "dry-run")
                self.assertEqual(payload["order"], ["old", "new"])
                self.assertEqual(payload["vary"], ["binary", "argv:-ub", "env:GGML_VK_TEST"])
                self.assertEqual(len(payload["runs"]), 2)
                first, second = payload["runs"]
                self.assertEqual(first["arm"], "old")
                self.assertEqual(second["arm"], "new")
                self.assertEqual(first["index"], 1)
                self.assertEqual(second["index"], 2)
                self.assertIn("build-old", first["argv"][0])
                self.assertIn("build-new", second["argv"][0])
                self.assertEqual(first["argv"][first["argv"].index("-ub") + 1], "1024")
                self.assertEqual(second["argv"][second["argv"].index("-ub") + 1], "512")
                self.assertEqual(first["argv"][-4:], ["--host", "127.0.0.1", "--port", str(payload["port"])])
                self.assertEqual(first["env_diff"]["added"]["LLAMA_ARG_THREADS"], "8")
                self.assertEqual(second["env_diff"]["added"]["LLAMA_ARG_THREADS"], "8")
                self.assertNotIn("GGML_VK_TEST", first["env_diff"]["added"])
                self.assertEqual(second["env_diff"]["added"]["GGML_VK_TEST"], "1")
                self.assertFalse(runs.exists())
                self.assertFalse(ab_dir.exists())
                self.assertFalse(db_path.exists())

                code, out, err = _lab_main([
                    "ab", "readme-q4",
                    "--arm", "old:bin=build-old/bin/llama-server.exe",
                    "--arm", "new:bin=build-new/bin/llama-server.exe",
                    "--plan-file", str(DATA), "--r2", "--dry-run",
                ])
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertEqual(payload["order"], ["old", "new", "new", "old"])
                self.assertEqual(
                    [run["arm"] for run in payload["runs"]], ["old", "new", "new", "old"]
                )
                self.assertEqual([run["index"] for run in payload["runs"]], [1, 2, 3, 4])
                self.assertFalse(ab_dir.exists())

    def test_dry_run_bad_arms_refused(self):
        code, out, err = _lab_main([
            "ab", "readme-q4", "--arm", "only:bin=x", "--dry-run",
        ])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("exactly two --arm", err)

class _AbRunBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.db_path = self.tmp / "runs.sqlite"
        self.model = self.tmp / "model.gguf"
        self.model.write_bytes(b"GGUF-fake")
        self.fake_a = self.tmp / "fake_a.py"
        self.fake_b = self.tmp / "fake_b.py"
        _write(self.fake_a, FAKE_AB_SERVER.replace("__SPEED__", "1.0"))
        _write(self.fake_b, FAKE_AB_SERVER.replace("__SPEED__", "1.2"))
        self.lanes_dir = self.tmp / "lanes"
        self.lanes_dir.mkdir()
        self.runs_dir = self.tmp / "runs"
        self.ab_dir = self.tmp / "ab"
        _write_lane(self.lanes_dir / "fake-ab-lane.json", self.model, self.fake_a)
        patchers = (
            mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(self.db_path)}, clear=False),
            mock.patch.object(lanes, "LANES_DIR", self.lanes_dir),
            mock.patch.object(cli_lane, "RUNS_DIR", self.runs_dir),
            mock.patch.object(ab, "AB_DIR", self.ab_dir),
            mock.patch.object(ab, "SETTLE_S", 0.0),
            mock.patch.object(procs, "preflight", return_value=[]),
            mock.patch.object(sysinfo, "git_state", side_effect=_fake_git_state),
            mock.patch.object(sysinfo, "system_events", return_value=[]),
            mock.patch.object(
                sysinfo, "sensors_before_run",
                return_value={"available": False, "reason": "test"},
            ),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_ab(self, args: list[str]) -> tuple[int, str, str]:
        return _lab_main(["ab", "fake-ab-lane", *args])

    def db_rows(self, kind: str) -> list[dict]:
        with record.open_db(self.db_path) as db:
            return db.runs(kind=kind, limit=0)

    def only_ab_dir(self) -> Path:
        lane_dir = self.ab_dir / "fake-ab-lane"
        dirs = [p for p in lane_dir.iterdir() if p.is_dir()]
        self.assertEqual(len(dirs), 1, dirs)
        return dirs[0]

    def test_ab_two_fake_binaries_report_and_records(self):
        code, out, err = self.run_ab([
            "--arm", f"a:bin={self.fake_a}",
            "--arm", f"b:bin={self.fake_b}",
        ])
        self.assertEqual(code, 0, out + err)
        self.assertIn("# A/B fake-ab-lane", out)
        self.assertIn("Order: a b", out)
        self.assertIn("+20.00", out)
        self.assertIn("Bench response hashes equal: no", out)
        self.assertIn("Answer response hashes equal: yes", out)
        self.assertIn("fake-ab-lane L0", out)
        ab_dir = self.only_ab_dir()
        payload = jsonio.read_json(ab_dir / "ab.json")
        markdown = (ab_dir / "ab.md").read_text(encoding="utf-8")
        self.assertTrue(out.endswith(markdown), out[-400:])
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["order"], ["a", "b"])
        self.assertEqual(payload["vary"], ["binary"])
        self.assertEqual(payload["r2"], False)
        self.assertTrue(payload["conditions"]["equal"])
        self.assertEqual(payload["conditions"]["differences"], [])
        self.assertEqual(len(payload["levels"]), 1)
        row = payload["levels"][0]
        self.assertEqual(row["level"], 0)
        self.assertAlmostEqual(row["a"]["prefill_tps"]["mean"], 2000.0, places=1)
        self.assertAlmostEqual(row["b"]["prefill_tps"]["mean"], 2400.0, places=1)
        self.assertAlmostEqual(row["delta_pct"]["prefill_tps"], 20.0, places=2)
        self.assertAlmostEqual(row["a"]["decode_tps"]["mean"], 100.0, places=1)
        self.assertAlmostEqual(row["b"]["decode_tps"]["mean"], 120.0, places=1)
        self.assertAlmostEqual(row["delta_pct"]["decode_tps"], 20.0, places=2)
        self.assertIsNone(row["a"]["prefill_tps"]["spread_pct"])
        self.assertEqual(row["a"]["draft"]["draft_n"], 0)
        self.assertIsNone(row["a"]["draft"]["accept_rate_pct"])
        self.assertEqual(payload["hashes"]["bench_equal"], False)
        self.assertEqual(payload["hashes"]["answers_equal"], True)
        self.assertEqual(payload["hashes"]["bench_per_level"], {"0": False})
        self.assertEqual(
            payload["hashes"]["answers_per_key"],
            {"l0-early-record": True, "l0-middle-record": True},
        )

        lane_rows = self.db_rows("lane")
        self.assertEqual(len(lane_rows), 2)
        by_name = {item["name"]: item for item in lane_rows}
        self.assertEqual(set(by_name), {"fake-ab-lane-a", "fake-ab-lane-b"})
        self.assertEqual(by_name["fake-ab-lane-a"]["binary"], str(self.fake_a))
        self.assertEqual(by_name["fake-ab-lane-b"]["binary"], str(self.fake_b))
        self.assertEqual(by_name["fake-ab-lane-a"]["lane"], "fake-ab-lane")
        self.assertTrue(all(item["status"] == "ok" for item in lane_rows))
        start = self.runs_dir / "fake-ab-lane"
        self.assertEqual(len([p for p in start.iterdir() if p.is_dir()]), 2)
        self.assertEqual(
            {item["uid"] for item in lane_rows}, {run["uid"] for run in payload["runs"]}
        )
        ab_rows = self.db_rows("ab")
        self.assertEqual(len(ab_rows), 1)
        ab_row = ab_rows[0]
        self.assertEqual(ab_row["status"], "ok")
        self.assertEqual(ab_row["kind"], "ab")
        self.assertEqual(ab_row["lane"], "fake-ab-lane")
        self.assertEqual(ab_row["path"], str(ab_dir))
        self.assertEqual(ab_row["result"]["levels"][0]["delta_pct"]["prefill_tps"],
                         row["delta_pct"]["prefill_tps"])
        self.assertEqual(payload["record_uid"], ab_row["uid"])
        for run in payload["runs"]:
            self.assertIn(run["uid"], ab_row["notes"])

    def test_ab_refuses_when_conditions_differ(self):
        other_model = self.tmp / "other.gguf"
        other_model.write_bytes(b"GGUF-other-model")
        code, out, err = self.run_ab([
            "--arm", f"a:bin={self.fake_a}",
            "--arm", f"b:bin={self.fake_b},set=-m={other_model}",
            "--no-answers",
        ])
        self.assertEqual(code, 2, out + err)
        self.assertIn("Refused: conditions differ", out)
        self.assertIn("model:", err)
        ab_dir = self.only_ab_dir()
        payload = jsonio.read_json(ab_dir / "ab.json")
        self.assertEqual(payload["status"], "refused")
        self.assertEqual(payload["exit_code"], 2)
        self.assertFalse(payload["conditions"]["equal"])
        diffs = payload["conditions"]["differences"]
        self.assertTrue(any("model:" in diff for diff in diffs), diffs)
        self.assertNotIn("levels", payload)
        self.assertNotIn("hashes", payload)
        markdown = (ab_dir / "ab.md").read_text(encoding="utf-8")
        self.assertIn("Refused: conditions differ", markdown)
        self.assertIn("model:", markdown)
        self.assertIn("no delta is reported", markdown)
        self.assertEqual(len(self.db_rows("lane")), 2)
        ab_rows = self.db_rows("ab")
        self.assertEqual(len(ab_rows), 1)
        self.assertEqual(ab_rows[0]["status"], "refused")
        self.assertEqual(ab_rows[0]["exit_code"], 2)
        self.assertEqual(ab_rows[0]["result"]["conditions"]["differences"], diffs)

if __name__ == "__main__":
    unittest.main()
