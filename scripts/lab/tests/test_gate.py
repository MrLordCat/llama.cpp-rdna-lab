"""Quality gate tests: config/arm plans, KLD base cache, checks, CLI and fake end-to-end runs.

No GPU, no real llama-server, no model files; fake Python programs stand in for the
server, llama-perplexity and test-backend-ops. LAB_RUNS_DB points to a temp dir.
"""

from __future__ import annotations

import argparse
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

from labkit import (  # noqa: E402
    argv as argv_mod, cli_gate, compare, gate, jsonio, kld, kldbase, paths, prompts, record,
    server, sysinfo,
)

ROOT = Path(__file__).resolve().parents[3]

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
        "short": "abc1234de",
        "dirty": False,
        "diff_sha256": "b" * 64,
        "branch": "master",
    }

FAKE_GATE_SERVER = '''"""Fake llama-server for gate tests: arms differ by env/args, no GPU."""
import hashlib
import json
import os
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def arg(name, default=None):
    if name in sys.argv:
        idx = sys.argv.index(name)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default

port = int(arg("--port", "18100"))
ubatch = arg("-ub", "512")
spec = arg("--spec-type", "") or ""
n_match = arg("--spec-ngram-v2-n-match", "")
ngram_v2 = "ngram-v2" in spec
real_drafts = ngram_v2 and n_match != "256"
dump = os.environ.get("FAKE_GATE_DUMP")
if dump:
    wanted = {k: v for k, v in os.environ.items()
              if k.startswith(("FAKE_", "GGML_", "LLAMA_"))}
    with open(dump, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"argv": sys.argv[1:], "env": wanted}) + "\\n")
print("llama_server: server is listening on http://127.0.0.1:%d" % port, flush=True)

CULPRITS = [x for x in (os.environ.get("FAKE_GATE_CULPRITS") or "ADD_RMS").split(",") if x]
DISABLE = (os.environ.get("GGML_VK_DISABLE_FUSION")
           or os.environ.get("GGML_CUDA_DISABLE_FUSION") or "")
SKIP = (os.environ.get("GGML_VK_FUSION_SKIP")
        or os.environ.get("GGML_CUDA_FUSION_SKIP") or "")
skip_list = [x for x in SKIP.split(",") if x]
fused_noise = 0.0
if DISABLE != "1":
    if not all(item in skip_list for item in CULPRITS):
        fused_noise = 0.01
spec_noise = 0.01 if (os.environ.get("FAKE_GATE_SPEC_NOISE") == "1" and ngram_v2) else 0.0
shift = float(os.environ.get("FAKE_GATE_LP_SHIFT") or "0")
suffix = os.environ.get("FAKE_GATE_TEXT_SUFFIX") or ""
drafts = int(os.environ.get("FAKE_GATE_DRAFTS") or "3") if real_drafts else 0
ub32_500 = os.environ.get("FAKE_GATE_UB32_500") == "1" and ngram_v2 and ubatch == "32"
fatal_after = int(os.environ.get("FAKE_GATE_FATAL_AFTER") or "0")
if os.environ.get("FAKE_GATE_FATAL_START") == "1":
    print("ggml_vulkan: ErrorDeviceLost while loading", flush=True)
    sys.exit(1)
COUNT = {"requests": 0, "fatal": False}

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
        COUNT["requests"] += 1
        if fatal_after and COUNT["requests"] >= fatal_after and not COUNT["fatal"]:
            COUNT["fatal"] = True
            print("ggml_vulkan: ErrorDeviceLost during decode", flush=True)
        if ub32_500:
            self._send(500, {"error": {"message": "fake ub32 failure"}})
            return
        messages = payload.get("messages") or []
        prompt = messages[-1].get("content", "") if messages else ""
        max_tokens = int(payload.get("max_tokens") or 16)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        content = "fake answer " + digest + suffix + ("-draft" if real_drafts else "")
        noise = fused_noise + spec_noise + shift
        tokens = []
        for i in range(max_tokens):
            tokens.append({"token": " t%d" % i,
                           "logprob": round(-0.25 - 0.001 * i + noise, 6)})
        resp = {
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "length",
                "logprobs": {"content": tokens},
            }],
            "timings": {
                "prompt_n": max(1, len(prompt) // 4), "cache_n": 0,
                "prompt_ms": 10.0, "predicted_n": max_tokens, "predicted_ms": 50.0,
                "total_ms": 60.0, "draft_n": drafts, "draft_n_accepted": drafts,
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

FAKE_GATE_PPL = '''"""Fake llama-perplexity for gate tests: base writes the file, kld prints stats."""
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
argv = sys.argv[1:]

def _value(flag, default=""):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default

is_kld = "--kl-divergence" in argv
base = _value("--kl-divergence-base")
log = os.environ.get("GATE_PPL_LOG")
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(("kld" if is_kld else "base") + " " + " ".join(argv) + "\\n")
state = os.environ.get("GATE_PPL_STATE", "")
if state == "lost":
    print("ggml_vulkan: ErrorDeviceLost", flush=True)
    raise SystemExit(1)
if state == "fail":
    print("fake: forced failure", flush=True)
    raise SystemExit(1)
if not is_kld:
    if base:
        target = Path(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("KLD-BASE\\n", encoding="utf-8")
    print("perplexity: calculating perplexity over 2 chunks, n_ctx=512, batch_size=2048, n_seq=1", flush=True)
    print("Final estimate: PPL = 5.1234 +/- 0.05678", flush=True)
    raise SystemExit(0)
mean = os.environ.get("GATE_PPL_MEAN", "0.012345")
top = os.environ.get("GATE_PPL_TOP", "95.432")
print("perplexity: calculating perplexity over 2 chunks, n_ctx=512, batch_size=2048, n_seq=1", flush=True)
print("Mean PPL(Q)                   :   5.123456 ±   0.012345", flush=True)
print("Mean    KLD:   " + mean + " ±   0.000678", flush=True)
print("Maximum KLD:   1.234567", flush=True)
print("99.9%   KLD:   0.456789", flush=True)
print("Same top p: " + top + " ± 0.123 %", flush=True)
raise SystemExit(0)
'''

FAKE_GATE_TBO = '''"""Fake test-backend-ops for gate tests."""
import os
import sys
import time

argv = sys.argv[1:]

def _value(flag, default=""):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default

dump = os.environ.get("GATE_TBO_DUMP")
if dump:
    with open(dump, "a", encoding="utf-8") as fh:
        fh.write(" ".join(argv) + "\\n")
if os.environ.get("GATE_TBO_SLEEP"):
    time.sleep(float(os.environ["GATE_TBO_SLEEP"]))
op = _value("-o")
device = _value("-b")
mode = _value("-m")
fail_ops = [x for x in (os.environ.get("GATE_TBO_FAIL_OPS") or "").split(",") if x]
print("Testing 1 devices", flush=True)
print("Backend 1/1: " + (device or "Vulkan1"), flush=True)
if mode != "test" or not op or not device:
    print("FAIL", flush=True)
    raise SystemExit(2)
if op in fail_ops:
    print("  " + op + "(type=f32,ne=[2,2,1,1]): FAIL", flush=True)
    print("  Backend " + device + ": FAIL", flush=True)
    print("0/1 backends passed", flush=True)
    print("Failing tests:", flush=True)
    print("  " + op + "(type=f32,ne=[2,2,1,1])", flush=True)
    print("FAIL", flush=True)
    raise SystemExit(1)
print("  " + op + ": OK", flush=True)
print("  Backend " + device + ": OK", flush=True)
print("1/1 backends passed", flush=True)
print("OK", flush=True)
raise SystemExit(0)
'''

def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")

def _cli(argv_list: list[str]) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="lab")
    sub = parser.add_subparsers(dest="command", required=True)
    cli_gate.register(sub)
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        args = parser.parse_args(argv_list)
        rc = int(args.func(args) or 0)
    return rc, out.getvalue(), err.getvalue()

def _logprob_response(tokens: list[tuple[str, float]], content: str) -> dict:
    return {
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "logprobs": {"content": [{"token": tok, "logprob": lp} for tok, lp in tokens]},
        }],
        "timings": {"draft_n": 0},
    }

class _GateTestBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.fake_server = self.tmp / "fake_gate_server.py"
        _write(self.fake_server, FAKE_GATE_SERVER)
        self.fake_ppl = self.tmp / "fake_gate_ppl.py"
        _write(self.fake_ppl, FAKE_GATE_PPL)
        self.fake_tbo = self.tmp / "fake_gate_tbo.py"
        _write(self.fake_tbo, FAKE_GATE_TBO)
        self.model = self.tmp / "MODELONE.gguf"
        _write(self.model, "fake model")
        self.data = self.tmp / "wiki.raw"
        _write(self.data, "wiki text\n")
        self.db_path = self.tmp / "runs.sqlite"
        self.out_root = self.tmp / "out"
        self.golden_dir = self.tmp / "golden"
        self.base_dir = self.tmp / "base"
        self.base_out = self.tmp / "base-out"
        self.ppl_log = self.tmp / "ppl.log"
        self.tbo_dump = self.tmp / "tbo.log"
        self.server_dump = self.tmp / "server-dump.jsonl"
        self.extra_env: dict[str, str] = {}
        self.out: list[str] = []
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
            mock.patch.object(gate.procs, "preflight", return_value=[]),
            mock.patch.object(kld, "_preflight_programs", return_value=()),
            mock.patch.object(kld, "upstream_head", return_value="abc1234deadbeef"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _env(self) -> dict[str, str]:
        return {
            "GATE_PPL_LOG": str(self.ppl_log),
            "GATE_TBO_DUMP": str(self.tbo_dump),
            "FAKE_GATE_DUMP": str(self.server_dump),
            **self.extra_env,
        }

    def make_config(self, **overrides) -> Path:
        cfg = {
            "gate": "testgate",
            "backend": "vulkan",
            "server_binary": str(self.fake_server),
            "perplexity_impl": "fork",
            "devices": "Vulkan1,Vulkan0",
            "fusion": {
                "disable_env": "GGML_VK_DISABLE_FUSION",
                "skip_env": "GGML_VK_FUSION_SKIP",
            },
            "server_args": [
                "-c", "16384", "-fa", "on", "-ngl", "999", "-sm", "layer", "-ts", "5,5",
                "-b", "8192", "-ub", "512", "-t", "8", "-np", "1", "-fit", "off",
                "--jinja", "--cache-ram", "0", "--no-warmup", "--seed", "42",
            ],
            "prompts": "zero-draft",
            "upstream_commit": "abc1234",
            "kld_data": str(self.data),
            "upstream_binary": str(self.fake_ppl),
            "perplexity_binary": str(self.fake_ppl),
            "test_backend_ops": str(self.fake_tbo),
            "settle_s": 0.01,
            "load_timeout_s": 30,
            "request_timeout_s": 30,
            "tbo_timeout_s": 5,
            "out_dir": str(self.out_root),
            "golden_dir": str(self.golden_dir),
            "base_dir": str(self.base_dir),
            "base_out_dir": str(self.base_out),
            "models": {
                "m1": {
                    "path": str(self.model),
                    "fusion_not_bitwise": ["ADD_RMS"],
                    "kld": {
                        "prompt": {
                            "ctx": 1024, "chunks": 4, "ub": 64,
                            "max_mean_kld": None, "min_same_top_p": None,
                        },
                        "decode": {"ctx": 512, "chunks": 2, "ub": 1, "max_mean_kld": None},
                    },
                },
            },
            "arms": [
                {"name": "default"},
                {
                    "name": "zero_draft",
                    "args": ["--spec-type", "ngram-v2", "--spec-ngram-v2-n-match", "256"],
                },
                {"name": "fusion_skip", "env": {"{skip_env}": "{fusion_not_bitwise}"}},
                {"name": "unfused", "env": {"{disable_env}": "1"}},
                {"name": "v2_ub32", "args": ["--spec-type", "ngram-v2"], "set": {"-ub": "32"}},
            ],
            "checks": [
                {"name": "zero-draft", "kind": "bitwise", "a": "default", "b": "zero_draft"},
                {"name": "fusion", "kind": "bitwise", "a": "fusion_skip", "b": "unfused"},
                {"name": "golden", "kind": "golden", "arm": "default"},
                {"name": "ngram-v2 ub32", "kind": "no_error", "arm": "v2_ub32", "min_drafts": 1},
                {"name": "prompt KLD", "kind": "kld", "which": "prompt"},
                {"name": "decode KLD", "kind": "kld", "which": "decode"},
            ],
        }
        cfg.update(overrides)
        path = self.tmp / "gate-test.json"
        jsonio.write_json(path, cfg)
        return path

    def run_gate(self, cfg_path: Path, **kwargs):
        with mock.patch.dict(os.environ, self._env(), clear=False):
            kwargs.setdefault("echo", self.out.append)
            return gate.run_gate(str(cfg_path), **kwargs)

    def db_rows(self, kind: str | None = None) -> list[dict]:
        with record.open_db(self.db_path) as db:
            return db.runs(kind=kind, limit=0)

    def ppl_calls(self) -> list[str]:
        if not self.ppl_log.exists():
            return []
        return self.ppl_log.read_text(encoding="utf-8").splitlines()

    def server_starts(self) -> list[dict]:
        if not self.server_dump.exists():
            return []
        return [
            json.loads(line)
            for line in self.server_dump.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _event_patcher(self, recent_calls_before_event, always: bool = False):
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

class ConfigAndPlanTests(_GateTestBase):
    def test_real_configs_load(self):
        vk = gate.load_config("vulkan")
        rocm = gate.load_config("rocm")
        self.assertEqual(vk["backend"], "vulkan")
        self.assertEqual(rocm["backend"], "rocm")
        self.assertEqual(vk["devices"], "Vulkan1,Vulkan0")
        self.assertEqual(rocm["devices"], "ROCm1,ROCm0")
        self.assertEqual(
            vk["fusion"],
            {"disable_env": "GGML_VK_DISABLE_FUSION", "skip_env": "GGML_VK_FUSION_SKIP"},
        )
        self.assertEqual(
            rocm["fusion"],
            {"disable_env": "GGML_CUDA_DISABLE_FUSION", "skip_env": "GGML_CUDA_FUSION_SKIP"},
        )
        self.assertEqual(vk["perplexity_impl"], "fork")
        self.assertEqual(rocm["perplexity_impl"], "rocm")
        self.assertEqual(vk["server_binary"], "build-vulkan-gcc16/bin/llama-server.exe")
        self.assertEqual(rocm["server_binary"], "build-rocm102/bin/llama-server.exe")
        self.assertEqual(vk["upstream_commit"], "59b716523")
        self.assertEqual(vk["prompts"], "zero-draft")
        self.assertEqual(list(vk["models"]), ["q38", "q4"])
        self.assertEqual(vk["models"]["q38"]["fusion_not_bitwise"], ["ADD_RMS"])
        self.assertEqual(vk["models"]["q4"]["fusion_not_bitwise"], ["TOPK_MOE"])
        self.assertEqual(
            rocm["models"]["q38"]["fusion_not_bitwise"],
            ["SILU_MUL", "MMVQ_GLU", "DENSE_PROMPT_GATED", "DENSE_PROMPT_L2", "DENSE_PROMPT_FFN"],
        )
        self.assertEqual(
            rocm["models"]["q4"]["fusion_not_bitwise"],
            ["MMVQ_GLU", "TOPK_MOE", "MOE_DECODE", "HC_SPLIT", "GDN_ROWS_GATES", "HC_PROMPT", "MOE_PROMPT",
             "DENSE_PROMPT_SHEXP", "DENSE_PROMPT_GATED", "DENSE_PROMPT_L2", "DENSE_PROMPT_FFN"],
        )
        self.assertEqual(
            [c["name"] for c in vk["checks"]],
            ["zero-draft", "fusion", "golden", "ngram-v2 ub32", "prompt KLD", "decode KLD"],
        )
        self.assertEqual(
            [a["name"] for a in vk["arms"]],
            ["default", "zero_draft", "fusion_skip", "unfused", "v2_ub32"],
        )
        q38 = vk["models"]["q38"]["kld"]
        self.assertEqual(
            (q38["prompt"]["ctx"], q38["prompt"]["chunks"], q38["prompt"]["ub"]),
            (1024, 4, 64),
        )
        self.assertEqual(
            (q38["decode"]["ctx"], q38["decode"]["chunks"], q38["decode"]["ub"]),
            (512, 2, 1),
        )
        self.assertEqual(q38["prompt"]["max_mean_kld"], 0.001)
        self.assertEqual(vk["models"]["q4"]["kld"]["decode"]["max_mean_kld"], 0.025)
        self.assertEqual(rocm["models"]["q38"]["kld"]["decode"]["max_mean_kld"], 0.001)
        self.assertEqual(rocm["models"]["q4"]["path"], vk["models"]["q4"]["path"])

    def test_arm_plans_no_duplicates_and_env_substitution(self):
        vk = gate.load_config("vulkan")
        arms = {arm["name"]: arm for arm in vk["arms"]}
        model_cfg = vk["models"]["q38"]
        model_arg = str(ROOT / model_cfg["path"])
        plans = {
            name: gate._plan_arm(vk, arm, "q38", model_cfg, model_arg, 18123)
            for name, arm in arms.items()
        }
        for name, plan in plans.items():
            full = plan["argv"]
            tokens = plan["argv_tokens"]
            self.assertEqual(full[-4:], ["--host", "127.0.0.1", "--port", "18123"], name)
            self.assertEqual(argv_mod.duplicates(tokens), [], name)
            self.assertEqual(tokens.count("--host"), 0, name)
            self.assertEqual(tokens.count("--port"), 0, name)
            self.assertEqual(tokens.count("-m"), 1, name)
            self.assertEqual(tokens[tokens.index("-m") + 1], model_arg, name)
            self.assertEqual(tokens[tokens.index("-dev") + 1], "Vulkan1,Vulkan0", name)
        for name in ("default", "fusion_skip", "unfused"):
            self.assertNotIn("--spec-type", plans[name]["argv_tokens"], name)
        zd = plans["zero_draft"]["argv_tokens"]
        self.assertEqual(zd[zd.index("--spec-type") + 1], "ngram-v2")
        self.assertEqual(zd[zd.index("--spec-ngram-v2-n-match") + 1], "256")
        self.assertEqual(argv_mod.get(argv_mod.parse(zd), "-ub"), "512")
        ub = plans["v2_ub32"]["argv_tokens"]
        self.assertEqual(ub[ub.index("--spec-type") + 1], "ngram-v2")
        self.assertEqual(ub[ub.index("-ub") + 1], "32")
        self.assertEqual(ub.count("-ub"), 1)
        self.assertEqual(plans["fusion_skip"]["env_extra"], {"GGML_VK_FUSION_SKIP": "ADD_RMS"})
        self.assertEqual(plans["unfused"]["env_extra"], {"GGML_VK_DISABLE_FUSION": "1"})
        self.assertEqual(plans["default"]["env_extra"], {})
        self.assertEqual(plans["fusion_skip"]["env"]["GGML_VK_FUSION_SKIP"], "ADD_RMS")
        rocm = gate.load_config("rocm")
        rocm_plans = {
            arm["name"]: gate._plan_arm(rocm, arm, "q38", rocm["models"]["q38"], model_arg, None)
            for arm in rocm["arms"]
        }
        self.assertEqual(rocm_plans["unfused"]["env_extra"], {"GGML_CUDA_DISABLE_FUSION": "1"})
        self.assertEqual(
            rocm_plans["fusion_skip"]["env_extra"],
            {"GGML_CUDA_FUSION_SKIP": "SILU_MUL,MMVQ_GLU,DENSE_PROMPT_GATED,DENSE_PROMPT_L2,DENSE_PROMPT_FFN"},
        )
        rocm_argv = rocm_plans["default"]["argv_tokens"]
        self.assertEqual(rocm_argv[rocm_argv.index("-dev") + 1], "ROCm1,ROCm0")
        self.assertNotIn("--host", rocm_argv)
        q4_skip = gate._plan_arm(
            vk, arms["fusion_skip"], "q4", vk["models"]["q4"], str(self.model), None
        )
        self.assertEqual(q4_skip["env_extra"], {"GGML_VK_FUSION_SKIP": "TOPK_MOE"})

    def test_empty_fusion_list_drops_skip_env(self):
        cfg = gate.load_config("rocm")
        model_cfg = {"path": "m.gguf", "fusion_not_bitwise": [], "kld": {}}
        fusion_skip = next(a for a in cfg["arms"] if a["name"] == "fusion_skip")
        default = next(a for a in cfg["arms"] if a["name"] == "default")
        plan = gate._plan_arm(cfg, fusion_skip, "m", model_cfg, "m.gguf", None)
        default_plan = gate._plan_arm(cfg, default, "m", model_cfg, "m.gguf", None)
        self.assertEqual(plan["env_extra"], {})
        self.assertEqual(plan["env_extra"], default_plan["env_extra"])

    def test_arm_remove_args_and_spec_type_collapse(self):
        cfg = gate.load_config("vulkan")
        model_cfg = cfg["models"]["q38"]
        arm = {
            "name": "x",
            "remove": ["--seed", "-b"],
            "set": {"-ub": 64},
            "args": [
                "--spec-type none --spec-type ngram-v2",
                "--spec-ngram-v2-n-match", "8",
            ],
            "env": {},
        }
        plan = gate._plan_arm(cfg, arm, "q38", model_cfg, "m.gguf", None)
        tokens = plan["argv_tokens"]
        self.assertEqual(argv_mod.duplicates(tokens), [])
        parsed = argv_mod.parse(tokens)
        self.assertEqual(argv_mod.effective(tokens)["--spec-type"], "ngram-v2")
        self.assertEqual(argv_mod.get(parsed, "-ub"), "64")
        self.assertEqual(argv_mod.get(parsed, "--spec-ngram-v2-n-match"), "8")
        self.assertFalse(argv_mod.has(parsed, "--seed"))
        self.assertFalse(argv_mod.has(parsed, "-b"))

    def test_duplicate_flag_in_arm_rejected(self):
        cfg = gate.load_config("vulkan")
        arm = {"name": "dup", "args": ["-c", "4096"], "env": {}, "set": {}, "remove": []}
        with self.assertRaises(gate.GateError) as ctx:
            gate._plan_arm(cfg, arm, "q38", cfg["models"]["q38"], "m.gguf", None)
        self.assertIn("duplicate", str(ctx.exception))

    def test_config_validation_errors(self):
        base = jsonio.read_json(self.make_config())
        cases = [
            ({**base, "backend": ""}, "backend"),
            ({**base, "server_args": ["-c", 1]}, "server_args"),
            ({**base, "models": {"../bad": base["models"]["m1"]}}, "model key"),
            (
                {**base, "models": {"m1": {"path": "x.gguf", "fusion_not_bitwise": "ADD"}}},
                "fusion_not_bitwise",
            ),
            (
                {**base, "models": {"m1": {"path": "x.gguf", "kld": {
                    "prompt": {"ctx": 1, "chunks": 1, "max_mean_kld": -1}
                }}}},
                "max_mean_kld",
            ),
            (
                {**base, "models": {"m1": {"path": "x.gguf", "kld": {
                    "prompt": {"chunks": 1}
                }}}},
                "ctx",
            ),
            ({**base, "arms": [{"name": "a"}, {"name": "a"}]}, "duplicate arm"),
            ({**base, "arms": [{"name": "a", "bogus": 1}]}, "unknown keys"),
            ({**base, "checks": [{"name": "c", "kind": "nope"}]}, "kind must be"),
            (
                {**base, "checks": [{"name": "c", "kind": "bitwise", "a": "missing", "b": "default"}]},
                "not defined",
            ),
            (
                {**base, "checks": [{"name": "c", "kind": "no_error", "arm": "default", "min_drafts": -1}]},
                "min_drafts",
            ),
            (
                {**base, "checks": [
                    {"name": "c", "kind": "golden", "arm": "default"},
                    {"name": "c", "kind": "golden", "arm": "default"},
                ]},
                "duplicate check",
            ),
        ]
        for doc, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(gate.GateError) as ctx:
                    gate._validate_config(doc, Path("test.json"))
                self.assertIn(needle, str(ctx.exception))

    def test_selection_and_ops(self):
        cfg = gate.load_config("vulkan")
        model_keys, checks, ops, pset, _ = gate._select(
            cfg, "q4", None, "MUL_MAT,FLASH_ATTN_EXT"
        )
        self.assertEqual(model_keys, ["q4"])
        self.assertEqual(checks[-1]["name"], "tbo")
        self.assertEqual(checks[-1]["kind"], "tbo")
        self.assertEqual(ops, ["MUL_MAT", "FLASH_ATTN_EXT"])
        self.assertEqual(pset.set, "zero-draft")
        keys2, checks2, ops2, _, _ = gate._select(cfg, None, "decode KLD", None)
        self.assertEqual(keys2, ["q38", "q4"])
        self.assertEqual([c["name"] for c in checks2], ["decode KLD"])
        self.assertEqual(ops2, [])
        self.assertEqual(gate._needed_arms(cfg, checks2), [])
        with self.assertRaises(gate.GateError):
            gate._select(cfg, None, "no-such-check", None)
        with self.assertRaises(gate.GateError):
            gate._select(cfg, "nope", None, None)
        with self.assertRaises(gate.GateError):
            gate.load_config("no-such-gate")

    def test_config_ops_adds_tbo_when_no_tbo_check(self):
        path = self.make_config(ops=["ADD"])
        cfg = gate.load_config(str(path))
        checks, ops = gate._effective_checks(cfg, None, None)
        self.assertEqual(checks[-1]["name"], "tbo")
        self.assertEqual(ops, ["ADD"])
        explicit = list(cfg["checks"]) + [{"name": "tbo", "kind": "tbo", "ops": ["MUL"]}]
        path2 = self.make_config(checks=explicit, ops=[])
        cfg2 = gate.load_config(str(path2))
        checks2, _ = gate._effective_checks(cfg2, None, None)
        tbo_checks = [c for c in checks2 if c["kind"] == "tbo"]
        self.assertEqual(len(tbo_checks), 1)
        self.assertEqual(tbo_checks[0]["ops"], ["MUL"])

class KldBaseTests(_GateTestBase):
    def base_cfg(self, **extra) -> dict:
        cfg = gate.load_config(str(self.make_config()))
        spec = cfg["models"]["m1"]["kld"]["prompt"]
        merged = gate._base_cfg(cfg, spec)
        merged.update(extra)
        return merged

    def base_calls(self) -> int:
        return len([line for line in self.ppl_calls() if line.startswith("base ")])

    def test_create_reuse_and_sidecar_fields(self):
        cfg = self.base_cfg()
        with mock.patch.dict(os.environ, self._env(), clear=False):
            path = kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(path, self.base_dir / "m1-c1024-n4-u64.kld")
            self.assertTrue(path.is_file())
            sidecar = jsonio.read_json(self.base_dir / "m1-c1024-n4-u64.json")
            stat = self.model.stat()
            self.assertEqual(sidecar["model"], str(self.model))
            self.assertEqual(sidecar["model_bytes"], stat.st_size)
            self.assertEqual(
                sidecar["shards"],
                [{
                    "path": os.path.abspath(str(self.model)),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }],
            )
            self.assertEqual(
                sidecar["model_sha256"], hashlib.sha256(self.model.read_bytes()).hexdigest()
            )
            self.assertEqual(sidecar["data"], str(self.data))
            self.assertEqual(
                sidecar["data_sha256"], hashlib.sha256(self.data.read_bytes()).hexdigest()
            )
            self.assertEqual(
                (sidecar["ctx"], sidecar["chunks"], sidecar["ub"], sidecar["b"]),
                (1024, 4, 64, 2048),
            )
            self.assertEqual(sidecar["upstream_binary"], str(self.fake_ppl))
            self.assertEqual(sidecar["upstream_commit"], "abc1234deadbeef")
            self.assertIsInstance(sidecar["created"], str)
            calls = self.ppl_calls()
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].startswith("base "))
            self.assertIn("-ub 64", calls[0])
            self.assertIn("-c 1024", calls[0])
            self.assertIn("--chunks 4", calls[0])
            again = kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(again, path)
            self.assertEqual(len(self.ppl_calls()), 1)
        conn = sqlite3.connect(str(self.db_path))
        try:
            row = conn.execute(
                "SELECT sha256 FROM file_hashes WHERE path = ?",
                (os.path.abspath(str(self.model)),),
            ).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], sidecar["model_sha256"])
        self.assertTrue(any("reuse" in line for line in self.out))

    def test_invalidate_model_data_and_sidecar(self):
        cfg = self.base_cfg()
        with mock.patch.dict(os.environ, self._env(), clear=False):
            path = kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(self.base_calls(), 1)
            _write(self.model, "fake model v2")
            kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(self.base_calls(), 2)
            _write(self.data, "wiki text changed\n")
            kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(self.base_calls(), 3)
            sidecar_path = self.base_dir / "m1-c1024-n4-u64.json"
            doc = jsonio.read_json(sidecar_path)
            doc["ctx"] = 999
            jsonio.write_json(sidecar_path, doc)
            info = kldbase.base_info("m1", self.model, 1024, 4, cfg)
            self.assertFalse(info["reusable"])
            self.assertIn("ctx changed", info["reasons"])
            kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(self.base_calls(), 4)
            self.assertEqual(jsonio.read_json(sidecar_path)["ctx"], 1024)
            self.assertTrue(path.is_file())

    def test_upstream_commit_change_and_refusal(self):
        cfg = self.base_cfg(upstream_commit="abc")
        with mock.patch.dict(os.environ, self._env(), clear=False), \
                mock.patch.object(kld, "upstream_head", return_value="abcdef0001"):
            path = kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            sidecar = jsonio.read_json(self.base_dir / "m1-c1024-n4-u64.json")
            self.assertEqual(sidecar["upstream_commit"], "abcdef0001")
        with mock.patch.dict(os.environ, self._env(), clear=False), \
                mock.patch.object(kld, "upstream_head", return_value="abcdef0002"):
            info = kldbase.base_info("m1", self.model, 1024, 4, cfg)
            self.assertFalse(info["reusable"])
            self.assertIn("upstream commit changed", info["reasons"])
            kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            sidecar = jsonio.read_json(self.base_dir / "m1-c1024-n4-u64.json")
            self.assertEqual(sidecar["upstream_commit"], "abcdef0002")
        before = len(self.ppl_calls())
        with mock.patch.dict(os.environ, self._env(), clear=False), \
                mock.patch.object(kld, "upstream_head", return_value="deadbeef0000"):
            with self.assertRaises(kldbase.KldBaseError) as ctx:
                kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
            self.assertEqual(ctx.exception.status, "refused")
            self.assertIn("does not start with abc", str(ctx.exception))
            info = kldbase.base_info("m1", self.model, 1024, 4, cfg)
            self.assertFalse(info["reusable"])
            self.assertIn("does not start with abc", " ".join(info["reasons"]))
        self.assertEqual(len(self.ppl_calls()), before)
        self.assertTrue(path.is_file())

    def test_base_info_no_side_effects_and_list_delete(self):
        cfg = self.base_cfg()
        info = kldbase.base_info("m1", self.model, 1024, 4, cfg, verify_hashes=False)
        self.assertFalse(info["reusable"])
        self.assertIn("base file missing", info["reasons"])
        self.assertFalse(self.base_dir.exists())
        with mock.patch.dict(os.environ, self._env(), clear=False):
            path = kldbase.ensure_base("m1", self.model, 1024, 4, cfg, echo=self.out.append)
        info2 = kldbase.base_info("m1", self.model, 1024, 4, cfg, verify_hashes=False)
        self.assertTrue(info2["reusable"])
        self.assertFalse(info2["hash_verified"])
        self.assertGreater(info2["size_bytes"], 0)
        entries = kldbase.list_bases(self.base_dir)
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["name"], "m1-c1024-n4-u64.kld")
        self.assertEqual((entry["ctx"], entry["chunks"]), (1024, 4))
        self.assertEqual(entry["upstream_commit"], "abc1234deadbeef")
        self.assertTrue(entry["size_text"].endswith("B"))
        with mock.patch.object(kldbase, "gate_base_dir", return_value=self.base_dir):
            rc, out, err = _cli(["kld-bases", "--list"])
            self.assertEqual(rc, 0, err)
            self.assertIn("m1-c1024-n4-u64.kld", out)
            self.assertIn("abc1234de", out)
            rc, out, err = _cli(["kld-bases", "--delete", "m1-c1024-n4-u64"])
            self.assertEqual(rc, 0, err)
            self.assertIn("deleted", out)
            self.assertFalse(path.exists())
            self.assertFalse((self.base_dir / "m1-c1024-n4-u64.json").exists())
            rc, _, err = _cli(["kld-bases", "--delete", "missing"])
            self.assertEqual(rc, 2)
            self.assertIn("no base named", err)
            rc, _, err = _cli(["kld-bases", "--delete", "../evil"])
            self.assertEqual(rc, 2)
        with mock.patch.object(kldbase, "gate_base_dir", return_value=self.tmp / "empty-base"):
            rc, out, err = _cli(["kld-bases"])
            self.assertEqual(rc, 0, err)
            self.assertIn("no gate KLD bases", out)
        self.assertEqual(kldbase.delete_base("m1-c1024-n4", self.base_dir), [])
        with self.assertRaises(ValueError):
            kldbase.delete_base("a/b", self.base_dir)

class CheckUnitTests(_GateTestBase):
    def _pset(self):
        return prompts.load_set("zero-draft")

    def _responses_for(self, items, base_lp=-0.5, noise=0.0, content_prefix="ans"):
        out = {}
        for item in items:
            toks = [(f"t{i}", round(base_lp - 0.001 * i + noise, 6)) for i in range(4)]
            out[item.id] = _logprob_response(toks, content_prefix + item.id)
        return out

    def _arm(self, responses, drafts=0):
        return {
            "status": "ok",
            "http": {key: 200 for key in responses},
            "responses": responses,
            "drafts": {key: drafts for key in responses},
            "fatal_lines": [],
        }

    def test_bitwise_pass_fail_report_only_and_errors(self):
        pset = self._pset()
        a = self._responses_for(pset.items)
        b = self._responses_for(pset.items)
        arms = {"a": self._arm(a), "b": self._arm(b)}
        check = {"name": "zd", "kind": "bitwise", "a": "a", "b": "b"}
        entry = gate._check_bitwise(check, arms, pset, False)
        self.assertEqual(entry["status"], "pass")
        self.assertEqual(entry["value"], "4/4 prompts equal")
        self.assertEqual(entry["threshold"], "all equal")
        self.assertEqual(entry["details"], "all prompts bitwise equal")
        b2 = self._responses_for(pset.items)
        item_id = pset.items[0].id
        seq = compare.logprob_seq(b2[item_id])
        seq[1] = (seq[1][0], seq[1][1] + 0.02)
        b2[item_id] = _logprob_response(seq, "changed")
        arms["b"] = self._arm(b2)
        entry = gate._check_bitwise(check, arms, pset, False)
        self.assertEqual(entry["status"], "fail")
        self.assertEqual(entry["value"], "3/4 prompts equal")
        self.assertIn("token 1", entry["details"])
        self.assertIn("n_diff_tokens=1", entry["details"])
        self.assertIn("max|dlogprob|=0.020000", entry["details"])
        self.assertIn("text differs", entry["details"])
        self.assertEqual(gate._check_bitwise(check, arms, pset, True)["status"], "report")
        bad = self._arm(a)
        bad["http"][item_id] = 500
        bad["responses"][item_id] = {"error": "HTTP 500", "body": "boom"}
        entry = gate._check_bitwise(check, {"a": bad, "b": arms["b"]}, pset, False)
        self.assertEqual(entry["status"], "error")
        self.assertIn("HTTP 500", entry["details"])
        no_lp = {}
        for item in pset.items:
            no_lp[item.id] = {"choices": [{"message": {"role": "assistant", "content": "x"}}]}
        entry = gate._check_bitwise(
            check, {"a": self._arm(no_lp), "b": arms["b"]}, pset, False
        )
        self.assertEqual(entry["status"], "error")
        self.assertIn("logprobs missing in one arm", entry["details"])
        entry = gate._check_bitwise(check, {"a": arms["a"]}, pset, False)
        self.assertEqual(entry["status"], "skipped")

    def test_nonfinite_logprobs_fail_without_crashing(self):
        # a NaN logit comes back from llama-server as a null logprob (the D149 mask revert test)
        pset = self._pset()
        good = self._responses_for(pset.items)
        nan = self._responses_for(pset.items)
        item_id = pset.items[0].id
        seq = compare.logprob_seq(nan[item_id])
        seq[2] = (seq[2][0], None)
        nan[item_id] = _logprob_response(seq, "ans" + item_id)
        check = {"name": "zd", "kind": "bitwise", "a": "a", "b": "b"}
        for report_only in (False, True):
            twin = json.loads(json.dumps(nan))
            entry = gate._check_bitwise(
                check, {"a": self._arm(nan), "b": self._arm(twin)}, pset, report_only
            )
            self.assertEqual(entry["status"], "fail")
            self.assertIn("non-finite logprobs (NaN) in a 1/4, b 1/4", entry["details"])
        entry = gate._check_bitwise(check, {"a": self._arm(good), "b": self._arm(nan)}, pset, True)
        self.assertEqual(entry["status"], "fail")
        self.assertIn("(null)", entry["details"])
        self.assertEqual(compare.compare_logprobs(seq, seq)["max_abs_dlogprob"], 0.0)
        golden = gate._check_golden(
            {"name": "golden", "kind": "golden", "arm": "default"},
            self._arm(nan), pset, "m1", "vulkan", self.tmp / "golden",
        )
        self.assertEqual(golden["status"], "error")
        self.assertIn("1/4 non-finite logprobs", golden["details"])
        no_error = gate._check_no_error(
            {"name": "ngram-v2 ub32", "kind": "no_error", "arm": "v2", "min_drafts": 0},
            self._arm(nan), {"default": self._arm(good)}, pset, True,
        )
        self.assertEqual(no_error["status"], "fail")
        self.assertIn("non-finite logprobs", no_error["details"])

    def test_golden_check_equal_mismatch_and_missing(self):
        pset = self._pset()
        responses = self._responses_for(pset.items)
        arm_data = self._arm(responses)
        check = {"name": "golden", "kind": "golden", "arm": "default"}
        golden_dir = self.tmp / "golden"
        entry = gate._check_golden(check, arm_data, pset, "m1", "vulkan", golden_dir)
        self.assertEqual(entry["status"], "missing")
        self.assertIn("create with", entry["details"])
        hashes = {}
        for item in pset.items:
            resp = responses[item.id]
            seq = compare.logprob_seq(resp)
            hashes[item.id] = {
                "text_sha256": compare.response_sha256(resp),
                "logprob_sha256": compare.logprob_sha256(seq),
                "n_tokens": len(seq),
            }
        golden_path = golden_dir / "m1_vulkan.json"
        jsonio.write_json(golden_path, {"model": "m1", "backend": "vulkan", "prompts": hashes})
        entry = gate._check_golden(check, arm_data, pset, "m1", "vulkan", golden_dir)
        self.assertEqual(entry["status"], "pass")
        self.assertEqual(entry["value"], "4/4 prompts match")
        changed = json.loads(json.dumps(hashes))
        changed[pset.items[0].id]["logprob_sha256"] = "0" * 64
        changed[pset.items[0].id]["n_tokens"] = 3
        changed["gone"] = {"text_sha256": "x", "logprob_sha256": "y", "n_tokens": 1}
        jsonio.write_json(golden_path, {"prompts": changed})
        entry = gate._check_golden(check, arm_data, pset, "m1", "vulkan", golden_dir)
        self.assertEqual(entry["status"], "fail")
        self.assertEqual(entry["value"], "3/4 prompts match")
        self.assertIn("logprob_sha256 golden", entry["details"])
        self.assertIn("n_tokens golden 3 vs now 4", entry["details"])
        self.assertIn("not in the set: gone", entry["details"])

    def test_no_error_check_pass_fail_report_and_divergence(self):
        pset = self._pset()
        base = self._responses_for(pset.items)
        draft = self._responses_for(pset.items, content_prefix="draft-")

        def arm(responses, statuses=None, drafts=0, fatal=None):
            statuses = statuses or {key: 200 for key in responses}
            resp = {}
            for key, value in responses.items():
                value = json.loads(json.dumps(value))
                value.setdefault("timings", {})["draft_n"] = drafts
                resp[key] = value
            return {
                "status": "ok",
                "http": statuses,
                "responses": resp,
                "drafts": {key: drafts for key in responses},
                "fatal_lines": fatal or [],
            }

        check = {"name": "ngram-v2 ub32", "kind": "no_error", "arm": "v2", "min_drafts": 1}
        arms = {"default": arm(base), "v2": arm(draft, drafts=3)}
        entry = gate._check_no_error(check, arms["v2"], arms, pset, False)
        self.assertEqual(entry["status"], "pass")
        self.assertIn("drafts=12", entry["value"])
        self.assertIn("first divergence vs default", entry["details"])
        arms["v2"] = arm(draft, drafts=0)
        entry = gate._check_no_error(check, arms["v2"], arms, pset, False)
        self.assertEqual(entry["status"], "fail")
        self.assertIn("drafts 0 < 1", entry["details"])
        self.assertEqual(
            gate._check_no_error(check, arms["v2"], arms, pset, True)["status"], "report"
        )
        statuses = {key: 200 for key in draft}
        first = pset.items[0].id
        statuses[first] = 500
        bad = arm(draft, statuses=statuses, drafts=3)
        bad["responses"][first] = {"error": "HTTP 500", "body": "fake ub32 failure"}
        entry = gate._check_no_error(check, bad, arms, pset, False)
        self.assertEqual(entry["status"], "fail")
        self.assertIn("HTTP 500", entry["details"])
        self.assertIn("requests 3/4 ok", entry["value"])
        no_choices = arm(draft, drafts=3)
        no_choices["responses"][first] = {"choices": []}
        entry = gate._check_no_error(check, no_choices, arms, pset, False)
        self.assertEqual(entry["status"], "fail")
        self.assertIn("no choices", entry["details"])

class GateEndToEndTests(_GateTestBase):
    def test_full_gate_pass_missing_golden_and_outputs(self):
        cfg_path = self.make_config()
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "ok", result.get("problems"))
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["gate"], "testgate")
        self.assertEqual(result["backend"], "vulkan")
        checks_list = result["models"]["m1"]["checks"]
        self.assertEqual(
            [c["name"] for c in checks_list],
            ["zero-draft", "fusion", "golden", "ngram-v2 ub32", "prompt KLD", "decode KLD"],
        )
        checks = {c["name"]: c for c in checks_list}
        self.assertEqual(checks["zero-draft"]["status"], "pass")
        self.assertEqual(checks["zero-draft"]["value"], "4/4 prompts equal")
        self.assertEqual(checks["fusion"]["status"], "pass")
        self.assertEqual(checks["fusion"]["value"], "4/4 prompts equal")
        self.assertEqual(checks["golden"]["status"], "missing")
        self.assertIn("no golden file", checks["golden"]["details"])
        self.assertEqual(checks["ngram-v2 ub32"]["status"], "pass")
        self.assertIn("drafts=12", checks["ngram-v2 ub32"]["value"])
        self.assertIn("first divergence vs default", checks["ngram-v2 ub32"]["details"])
        self.assertEqual(checks["prompt KLD"]["kind"], "kld")
        self.assertEqual(checks["prompt KLD"]["status"], "report")
        self.assertIn("mean_kld=0.012345", checks["prompt KLD"]["value"])
        self.assertEqual(checks["prompt KLD"]["threshold"], "report only")
        self.assertEqual(checks["decode KLD"]["status"], "report")
        out_dir = Path(result["out_dir"])
        self.assertTrue(out_dir.is_dir())
        self.assertTrue((out_dir / "gate.json").is_file())
        md = (out_dir / "gate.md").read_text(encoding="utf-8")
        self.assertEqual(result["markdown"], md)
        self.assertTrue(md.endswith("\n"))
        self.assertIn("| Model | Check | Status | Value | Threshold | Details |", md)
        self.assertIn(
            "| m1 | zero-draft | pass | 4/4 prompts equal | all equal | all prompts bitwise equal |",
            md,
        )
        self.assertIn("| m1 | golden | missing | no golden file | all match |", md)
        self.assertIn("| m1 | prompt KLD | report | mean_kld=0.012345", md)
        for arm in ("default", "zero_draft", "fusion_skip", "unfused", "v2_ub32"):
            path = out_dir / "m1" / f"{arm}.responses.json"
            self.assertTrue(path.is_file(), arm)
            saved = jsonio.read_json(path)
            self.assertEqual(saved["arm"], arm)
            self.assertEqual(len(saved["responses"]), 4)
            self.assertIn("choices", saved["responses"]["ru_list"])
            self.assertEqual(saved["server_stop"]["graceful"], True)
            self.assertEqual(saved["leftover"], [])
        saved_gate = jsonio.read_json(out_dir / "gate.json")
        self.assertEqual(saved_gate["status"], "ok")
        arms = result["arms"]["m1"]
        self.assertEqual(arms["fusion_skip"]["env_extra"], {"GGML_VK_FUSION_SKIP": "ADD_RMS"})
        self.assertEqual(arms["unfused"]["env_extra"], {"GGML_VK_DISABLE_FUSION": "1"})
        self.assertEqual(arms["zero_draft"]["timings"]["draft_n"], 0)
        self.assertEqual(arms["v2_ub32"]["timings"]["draft_n"], 12)
        self.assertEqual(arms["v2_ub32"]["env_extra"], {})
        self.assertTrue(arms["default"]["server_stop"]["graceful"])
        self.assertEqual(arms["default"]["leftover"], [])
        starts = self.server_starts()
        self.assertEqual(len(starts), 5)
        for start in starts:
            self.assertEqual(argv_mod.duplicates(start["argv"]), [])
            parsed = argv_mod.parse(start["argv"])
            self.assertEqual(argv_mod.get(parsed, "-m"), str(self.model))
            self.assertEqual(argv_mod.get(parsed, "-dev"), "Vulkan1,Vulkan0")
        by_ub = [
            s for s in starts
            if argv_mod.get(argv_mod.parse(s["argv"]), "-ub") == "32"
        ]
        self.assertEqual(len(by_ub), 1)
        self.assertIn("ngram-v2", by_ub[0]["argv"])
        rows = self.db_rows("gate")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["kind"], "gate")
        self.assertEqual(row["name"], "vulkan")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], 0)
        self.assertEqual(row["uid"], result["record_uid"])
        self.assertEqual(row["path"], str(out_dir))
        self.assertIn("models", row["result"])
        self.assertIn("arms", row["result"])
        kld_rows = self.db_rows("kld")
        self.assertEqual(
            sorted(r["name"] for r in kld_rows),
            ["m1-c1024-n4-u64_base", "m1-c512-n2-u1_base", "m1_decode", "m1_prompt"],
        )
        self.assertTrue(all(r["status"] == "ok" for r in kld_rows))
        prompt_kld = next(r for r in kld_rows if r["name"] == "m1_prompt")
        self.assertEqual(prompt_kld["lane"], "gate-vulkan")
        self.assertEqual(prompt_kld["result"]["metrics"]["mean_kld"], 0.012345)
        base_row = next(r for r in kld_rows if r["name"] == "m1-c1024-n4-u64_base")
        self.assertEqual(base_row["lane"], "gate-kldbase")
        self.assertEqual(base_row["result"]["metrics"]["ppl"], 5.1234)
        calls = self.ppl_calls()
        self.assertEqual(len([c for c in calls if c.startswith("base ")]), 2)
        kld_calls = [c for c in calls if c.startswith("kld ")]
        self.assertEqual(len(kld_calls), 2)
        self.assertTrue(any("-ub 64" in c and "-dev Vulkan1,Vulkan0" in c for c in kld_calls))
        self.assertTrue(any(" -ub 1 " in c for c in kld_calls))

    def test_golden_update_history_match_and_mismatch(self):
        cfg_path = self.make_config()
        result = self.run_gate(cfg_path, only="golden", update_golden=True, note="initial golden")
        self.assertEqual(result["status"], "ok", result.get("problems"))
        self.assertEqual(result["exit_code"], 0)
        check = result["models"]["m1"]["checks"][0]
        self.assertEqual(check["name"], "golden")
        self.assertEqual(check["status"], "pass")
        self.assertEqual(check["value"], "updated")
        golden_path = self.golden_dir / "m1_vulkan.json"
        self.assertTrue(golden_path.is_file())
        golden = jsonio.read_json(golden_path)
        self.assertEqual(golden["model"], "m1")
        self.assertEqual(golden["backend"], "vulkan")
        self.assertEqual(golden["model_file"], self.model.name)
        self.assertEqual(golden["model_bytes"], self.model.stat().st_size)
        self.assertEqual(
            golden["binary_combined_sha256"],
            sysinfo.binary_fingerprint(self.fake_server)["combined_sha256"],
        )
        self.assertEqual(golden["commit"], "abc1234de")
        self.assertIs(golden["dirty"], False)
        self.assertEqual(golden["date"], dt.date.today().isoformat())
        self.assertEqual(golden["note"], "initial golden")
        self.assertEqual(golden["history"], [])
        self.assertEqual(golden["server_argv"][0], str(self.fake_server))
        self.assertNotIn("--host", golden["server_argv"])
        self.assertNotIn("--port", golden["server_argv"])
        self.assertIn(str(self.model), golden["server_argv"])
        self.assertEqual(
            sorted(golden["prompts"]),
            sorted(item.id for item in prompts.load_set("zero-draft").items),
        )
        for entry in golden["prompts"].values():
            self.assertEqual(set(entry), {"text_sha256", "logprob_sha256", "n_tokens"})
            self.assertEqual(entry["n_tokens"], 128)
        matched = self.run_gate(cfg_path, only="golden")
        self.assertEqual(matched["status"], "ok")
        check2 = matched["models"]["m1"]["checks"][0]
        self.assertEqual(check2["status"], "pass")
        self.assertEqual(check2["value"], "4/4 prompts match")
        self.extra_env["FAKE_GATE_LP_SHIFT"] = "0.5"
        updated = self.run_gate(cfg_path, only="golden", update_golden=True, note="noise shift")
        self.assertEqual(updated["status"], "ok", updated.get("problems"))
        golden2 = jsonio.read_json(golden_path)
        self.assertEqual(golden2["note"], "noise shift")
        self.assertEqual(len(golden2["history"]), 1)
        self.assertEqual(golden2["history"][0]["note"], "initial golden")
        self.assertEqual(golden2["history"][0]["commit"], "abc1234de")
        self.assertEqual(golden2["history"][0]["date"], golden["date"])
        self.assertNotEqual(
            golden2["prompts"]["ru_list"]["logprob_sha256"],
            golden["prompts"]["ru_list"]["logprob_sha256"],
        )
        self.extra_env.pop("FAKE_GATE_LP_SHIFT")
        mismatch = self.run_gate(cfg_path, only="golden")
        self.assertEqual(mismatch["status"], "failed")
        self.assertEqual(mismatch["exit_code"], 1)
        check4 = mismatch["models"]["m1"]["checks"][0]
        self.assertEqual(check4["status"], "fail")
        self.assertIn("logprob_sha256 golden", check4["details"])

    def test_golden_update_refused_on_failure_then_forced(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [
            {"name": "zero-draft", "kind": "bitwise", "a": "default", "b": "zero_draft"},
            {"name": "golden", "kind": "golden", "arm": "default"},
        ]
        cfg_path = self.tmp / "gate-refuse.json"
        jsonio.write_json(cfg_path, cfg)
        self.extra_env["FAKE_GATE_SPEC_NOISE"] = "1"
        result = self.run_gate(cfg_path, update_golden=True, note="should not write")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["exit_code"], 1)
        checks = {c["name"]: c for c in result["models"]["m1"]["checks"]}
        self.assertEqual(checks["zero-draft"]["status"], "fail")
        self.assertEqual(checks["golden"]["status"], "fail")
        self.assertEqual(checks["golden"]["value"], "not updated")
        self.assertIn("other checks did not pass", checks["golden"]["details"])
        self.assertFalse((self.golden_dir / "m1_vulkan.json").exists())
        forced = self.run_gate(cfg_path, update_golden=True, note="forced", force=True)
        self.assertEqual(forced["status"], "failed")
        self.assertEqual(forced["exit_code"], 1)
        fchecks = {c["name"]: c for c in forced["models"]["m1"]["checks"]}
        self.assertEqual(fchecks["golden"]["status"], "pass")
        self.assertEqual(fchecks["golden"]["value"], "updated (forced)")
        self.assertIn("other checks failed", fchecks["golden"]["details"])
        golden = jsonio.read_json(self.golden_dir / "m1_vulkan.json")
        self.assertEqual(golden["note"], "forced")

    def test_mismatch_and_no_error_failures_and_report_only(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [
            {"name": "zero-draft", "kind": "bitwise", "a": "default", "b": "zero_draft"},
            {"name": "ngram-v2 ub32", "kind": "no_error", "arm": "v2_ub32", "min_drafts": 1},
        ]
        cfg_path = self.tmp / "gate-fail.json"
        jsonio.write_json(cfg_path, cfg)
        self.extra_env["FAKE_GATE_SPEC_NOISE"] = "1"
        self.extra_env["FAKE_GATE_UB32_500"] = "1"
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["exit_code"], 1)
        checks = {c["name"]: c for c in result["models"]["m1"]["checks"]}
        self.assertEqual(checks["zero-draft"]["status"], "fail")
        self.assertEqual(checks["zero-draft"]["value"], "0/4 prompts equal")
        self.assertIn("n_diff_tokens=128", checks["zero-draft"]["details"])
        self.assertIn("max|dlogprob|=0.010000", checks["zero-draft"]["details"])
        self.assertEqual(checks["ngram-v2 ub32"]["status"], "fail")
        self.assertIn("HTTP 500", checks["ngram-v2 ub32"]["details"])
        self.assertIn("fake ub32 failure", checks["ngram-v2 ub32"]["details"])
        self.assertEqual(checks["ngram-v2 ub32"]["value"], "requests 0/4 ok, drafts=0")
        self.assertIn("| m1 | zero-draft | fail |", result["markdown"])
        self.assertIn("| m1 | ngram-v2 ub32 | fail |", result["markdown"])
        self.assertTrue(result["problems"])
        self.extra_env.pop("FAKE_GATE_UB32_500")
        reported = self.run_gate(cfg_path, report_only=True)
        self.assertEqual(reported["status"], "ok", reported.get("problems"))
        self.assertEqual(reported["exit_code"], 0)
        rchecks = {c["name"]: c for c in reported["models"]["m1"]["checks"]}
        self.assertEqual(rchecks["zero-draft"]["status"], "report")
        self.assertEqual(rchecks["zero-draft"]["value"], "0/4 prompts equal")
        self.assertEqual(rchecks["ngram-v2 ub32"]["status"], "pass")

    def test_interrupted_by_fatal_line(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "golden", "kind": "golden", "arm": "default"}]
        cfg_path = self.tmp / "gate-fatal.json"
        jsonio.write_json(cfg_path, cfg)
        self.extra_env["FAKE_GATE_FATAL_AFTER"] = "2"
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 2)
        self.assertTrue(any("ErrorDeviceLost" in line for line in result["fatal_lines"]))
        arm = result["arms"]["m1"]["default"]
        self.assertEqual(arm["status"], "interrupted")
        self.assertEqual(arm["server_stop"]["graceful"], True)
        self.assertEqual(arm["leftover"], [])
        check = result["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "skipped")
        self.assertTrue(result["reason"])
        self.assertIn("ErrorDeviceLost", result["reason"])
        rows = self.db_rows("gate")
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertEqual(rows[0]["exit_code"], 2)
        self.assertTrue((Path(result["out_dir"]) / "gate.json").is_file())
        self.assertIn("interrupted", result["markdown"])

    def test_interrupted_by_new_system_event_and_ignore_events(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "golden", "kind": "golden", "arm": "default"}]
        cfg_path = self.tmp / "gate-event.json"
        jsonio.write_json(cfg_path, cfg)
        state, patcher = self._event_patcher(2)
        with patcher:
            result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 2)
        reason = (
            "new system event: Microsoft-Windows-WHEA-Logger 18 "
            "2026-12-20T10:00:00.0000000Z"
        )
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["error"], reason)
        self.assertEqual(len(result["events_during"]), 1)
        arm = result["arms"]["m1"]["default"]
        self.assertEqual(arm["status"], "interrupted")
        self.assertTrue(arm["server_stop"]["graceful"])
        self.assertEqual(arm["leftover"], [])
        self.assertEqual(result["models"]["m1"]["checks"][0]["status"], "skipped")
        rows = self.db_rows("gate")
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertEqual(len(rows[0]["events_during"]), 1)
        self.assertGreaterEqual(state["recent"], 2)
        _, always = self._event_patcher(None, always=True)
        with always:
            ignored = self.run_gate(cfg_path, ignore_events=True)
        self.assertEqual(ignored["status"], "ok", ignored.get("problems"))
        self.assertEqual(ignored["exit_code"], 0)
        self.assertEqual(ignored["events_during"], [])
        self.assertEqual(ignored["models"]["m1"]["checks"][0]["status"], "missing")

    def test_kld_checks_thresholds_and_nonfinite(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "prompt KLD", "kind": "kld", "which": "prompt"}]
        cfg_path = self.tmp / "gate-kld.json"
        jsonio.write_json(cfg_path, cfg)
        report = self.run_gate(cfg_path)
        self.assertEqual(report["status"], "ok", report.get("problems"))
        check = report["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "report")
        self.assertIn("mean_kld=0.012345", check["value"])
        self.assertEqual(check["threshold"], "report only")
        self.assertIn("base created", check["details"])
        self.assertEqual(report["arms"], {"m1": {}})
        self.assertEqual(len([c for c in self.ppl_calls() if c.startswith("base ")]), 1)
        reuse = self.run_gate(cfg_path)
        self.assertIn("base reused", reuse["models"]["m1"]["checks"][0]["details"])
        self.assertEqual(len([c for c in self.ppl_calls() if c.startswith("base ")]), 1)
        cfg["models"]["m1"]["kld"]["prompt"]["max_mean_kld"] = 0.02
        cfg["models"]["m1"]["kld"]["prompt"]["min_same_top_p"] = 94.0
        jsonio.write_json(cfg_path, cfg)
        passed = self.run_gate(cfg_path)
        self.assertEqual(passed["status"], "ok")
        check = passed["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "pass")
        self.assertEqual(check["threshold"], "mean_kld<=0.02 same_top_p>=94")
        cfg["models"]["m1"]["kld"]["prompt"]["max_mean_kld"] = 0.005
        jsonio.write_json(cfg_path, cfg)
        failed = self.run_gate(cfg_path)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["exit_code"], 1)
        check = failed["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "fail")
        self.assertIn("mean_kld 0.012345 > 0.005", check["details"])
        reported = self.run_gate(cfg_path, report_only=True)
        self.assertEqual(reported["status"], "ok")
        self.assertEqual(reported["models"]["m1"]["checks"][0]["status"], "report")
        cfg["models"]["m1"]["kld"]["prompt"]["max_mean_kld"] = None
        cfg["models"]["m1"]["kld"]["prompt"]["min_same_top_p"] = 99.0
        jsonio.write_json(cfg_path, cfg)
        top_failed = self.run_gate(cfg_path)
        self.assertEqual(top_failed["status"], "failed")
        self.assertIn(
            "same_top_p 95.432 < 99",
            top_failed["models"]["m1"]["checks"][0]["details"],
        )
        self.extra_env["GATE_PPL_TOP"] = "99.5"
        top_ok = self.run_gate(cfg_path)
        self.assertEqual(top_ok["status"], "ok")
        self.assertEqual(top_ok["models"]["m1"]["checks"][0]["status"], "pass")
        cfg["models"]["m1"]["kld"]["prompt"]["min_same_top_p"] = None
        jsonio.write_json(cfg_path, cfg)
        self.extra_env["GATE_PPL_MEAN"] = "1e999"
        infinite = self.run_gate(cfg_path)
        self.assertEqual(infinite["status"], "failed")
        check = infinite["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "fail")
        self.assertIn("not a finite number", check["details"])
        self.extra_env["GATE_PPL_MEAN"] = "nan"
        nan_run = self.run_gate(cfg_path)
        self.assertEqual(nan_run["status"], "failed")
        check = nan_run["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "fail")
        self.assertIn("status=failed", check["details"])

    def test_kld_base_refused_when_upstream_mismatch(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "prompt KLD", "kind": "kld", "which": "prompt"}]
        cfg_path = self.tmp / "gate-kld-refused.json"
        jsonio.write_json(cfg_path, cfg)
        with mock.patch.object(kld, "upstream_head", return_value="deadbeef9999"):
            result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["exit_code"], 2)
        check = result["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "skipped")
        self.assertIn("does not start with abc1234", check["details"])
        self.assertTrue(any("does not start with abc1234" in p for p in result["problems"]))
        self.assertEqual(self.ppl_calls(), [])
        self.assertFalse((self.base_dir / "m1-c1024-n4-u64.kld").exists())

    def test_kld_refused_when_perplexity_older_than_server(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "prompt KLD", "kind": "kld", "which": "prompt"}]
        cfg_path = self.tmp / "gate-kld-stale.json"
        jsonio.write_json(cfg_path, cfg)
        now = self.fake_server.stat().st_mtime
        os.utime(self.fake_ppl, (now - 600, now - 600))
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["exit_code"], 2)
        self.assertTrue(any("older than" in p and "statically" in p for p in result["problems"]))
        self.assertEqual(self.ppl_calls(), [])
        # a fresh perplexity build, or no KLD check selected, runs
        os.utime(self.fake_ppl, (now, now))
        self.assertEqual(gate._stale_perplexity(cfg, cfg["checks"]), "")
        os.utime(self.fake_ppl, (now - 600, now - 600))
        self.assertEqual(gate._stale_perplexity(cfg, [{"name": "fusion", "kind": "bitwise"}]), "")

    def test_kld_interrupted_fatal_line(self):
        cfg = gate.load_config(str(self.make_config()))
        cfg["checks"] = [{"name": "prompt KLD", "kind": "kld", "which": "prompt"}]
        cfg_path = self.tmp / "gate-kld-lost.json"
        jsonio.write_json(cfg_path, cfg)
        self.extra_env["GATE_PPL_STATE"] = "lost"
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 2)
        check = result["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "skipped")
        self.assertTrue(any("ErrorDeviceLost" in line for line in result["fatal_lines"] or []) or "ErrorDeviceLost" in check["details"])
        rows = self.db_rows("gate")
        self.assertEqual(rows[0]["status"], "interrupted")

    def test_tbo_check_pass_fail_ops_and_timeout(self):
        cfg_path = self.make_config(
            checks=[{"name": "tbo", "kind": "tbo"}],
            ops=["MUL_MAT", "FLASH_ATTN_EXT"],
        )
        result = self.run_gate(cfg_path)
        self.assertEqual(result["status"], "ok", result.get("problems"))
        check = result["models"]["m1"]["checks"][0]
        self.assertEqual(check["kind"], "tbo")
        self.assertEqual(check["status"], "pass")
        self.assertEqual(check["value"], "2/2 ops ok")
        self.assertEqual(
            self.tbo_dump.read_text(encoding="utf-8").splitlines(),
            [
                "-m test -o MUL_MAT -b Vulkan1",
                "-m test -o FLASH_ATTN_EXT -b Vulkan1",
            ],
        )
        self.extra_env["GATE_TBO_FAIL_OPS"] = "MUL_MAT"
        failed = self.run_gate(cfg_path)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["exit_code"], 1)
        check = failed["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "fail")
        self.assertEqual(check["value"], "1/2 ops ok")
        self.assertIn("MUL_MAT(type=f32,ne=[2,2,1,1])", check["details"])
        self.extra_env.pop("GATE_TBO_FAIL_OPS")
        self.tbo_dump.unlink()
        with mock.patch.dict(os.environ, self._env(), clear=False):
            overridden = gate.run_gate(str(cfg_path), ops="ADD", echo=self.out.append)
        self.assertEqual(overridden["status"], "ok")
        self.assertEqual(overridden["models"]["m1"]["checks"][0]["value"], "1/1 ops ok")
        self.assertEqual(
            self.tbo_dump.read_text(encoding="utf-8").splitlines(),
            ["-m test -o ADD -b Vulkan1"],
        )
        self.extra_env["GATE_TBO_SLEEP"] = "2"
        cfg = gate.load_config(str(cfg_path))
        cfg["checks"] = [{"name": "tbo", "kind": "tbo", "ops": ["ADD"], "timeout": 0.3}]
        cfg["ops"] = []
        timeout_path = self.tmp / "gate-tbo-timeout.json"
        jsonio.write_json(timeout_path, cfg)
        timed = self.run_gate(timeout_path)
        self.assertEqual(timed["status"], "failed")
        check = timed["models"]["m1"]["checks"][0]
        self.assertEqual(check["status"], "fail")
        self.assertIn("timeout after 0.3s", check["details"])

    def test_dry_run_starts_nothing_and_preflight_refusal(self):
        cfg_path = self.make_config()
        with mock.patch.object(server, "Server", side_effect=AssertionError("server started")), \
                mock.patch.object(
                    gate.subprocess, "run", side_effect=AssertionError("process ran")
                ):
            preview = self.run_gate(cfg_path, dry_run=True, ops="MUL_MAT")
        self.assertEqual(preview["status"], "dry-run")
        self.assertEqual(preview["exit_code"], 0)
        self.assertEqual(preview["gate"], "testgate")
        self.assertEqual([c["name"] for c in preview["checks"]][-1], "tbo")
        model = preview["models"]["m1"]
        self.assertEqual(
            [a["name"] for a in model["arms"]],
            ["default", "zero_draft", "fusion_skip", "unfused", "v2_ub32"],
        )
        for arm in model["arms"]:
            self.assertIn("--host", arm["argv"])
            first_flag = next(i for i, token in enumerate(arm["argv"]) if token.startswith("-"))
            self.assertEqual(argv_mod.duplicates(arm["argv"][first_flag:]), [])
        skip_arm = next(a for a in model["arms"] if a["name"] == "fusion_skip")
        self.assertEqual(skip_arm["env_extra"], {"GGML_VK_FUSION_SKIP": "ADD_RMS"})
        self.assertIn("GGML_VK_FUSION_SKIP", skip_arm["env_diff"]["added"])
        kld_entry = model["kld"]["prompt KLD"]
        self.assertEqual(kld_entry["base"]["state"], "will be created")
        self.assertIsNone(kld_entry["base"]["size"])
        self.assertEqual(kld_entry["argv"][kld_entry["argv"].index("-ub") + 1], "64")
        self.assertEqual(
            kld_entry["argv"][kld_entry["argv"].index("-dev") + 1], "Vulkan1,Vulkan0"
        )
        self.assertEqual(len(model["kld"]), 2)
        self.assertEqual(len(model["tbo"]), 1)
        self.assertEqual(model["tbo"][0]["op"], "MUL_MAT")
        self.assertEqual(
            model["tbo"][0]["argv"][-6:],
            ["-m", "test", "-o", "MUL_MAT", "-b", "Vulkan1"],
        )
        self.assertFalse(self.out_root.exists())
        self.assertFalse(self.db_path.exists())
        self.assertEqual(self.ppl_calls(), [])
        self.assertEqual(self.server_starts(), [])
        self.assertFalse(self.tbo_dump.exists())
        cfg = gate.load_config(str(cfg_path))
        spec = cfg["models"]["m1"]["kld"]["prompt"]
        base_cfg = gate._base_cfg(cfg, spec)
        with mock.patch.dict(os.environ, self._env(), clear=False):
            kldbase.ensure_base("m1", self.model, 1024, 4, base_cfg, echo=lambda line: None)
        self.ppl_log.unlink()
        preview2 = self.run_gate(cfg_path, dry_run=True, only="prompt KLD")
        cached = preview2["models"]["m1"]["kld"]["prompt KLD"]["base"]
        self.assertEqual(cached["state"], "cached")
        self.assertTrue(cached["size"])
        self.assertEqual(preview2["models"]["m1"]["arms"], [])
        self.assertEqual(preview2["models"]["m1"]["tbo"], [])
        with mock.patch.object(
            gate.procs, "preflight", return_value=["llama-server is still running (PID 5)"]
        ):
            refused = self.run_gate(cfg_path)
        self.assertEqual(refused["status"], "refused")
        self.assertEqual(refused["exit_code"], 2)
        self.assertEqual(refused["problems"], ["llama-server is still running (PID 5)"])

class GateCliTests(_GateTestBase):
    def test_cli_gate_dry_run_and_errors(self):
        cfg_path = self.make_config()
        with mock.patch.dict(os.environ, self._env(), clear=False):
            rc, out, err = _cli(["gate", str(cfg_path), "--dry-run"])
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "dry-run")
            self.assertEqual(list(payload["models"]), ["m1"])
            self.assertEqual(len(payload["models"]["m1"]["arms"]), 5)
            rc, out, err = _cli([
                "gate", str(cfg_path), "--models", "m1", "--only", "decode KLD",
                "--dry-run",
            ])
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["models"]["m1"]["arms"], [])
            self.assertEqual(list(payload["models"]["m1"]["kld"]), ["decode KLD"])
            decode_argv = payload["models"]["m1"]["kld"]["decode KLD"]["argv"]
            self.assertEqual(decode_argv[decode_argv.index("-ub") + 1], "1")
            rc, _, err = _cli(["gate", str(cfg_path), "--only", "golden", "--update-golden"])
            self.assertEqual(rc, 2)
            self.assertIn("--note", err)
            rc, _, err = _cli(["gate", str(cfg_path), "--only", "nope"])
            self.assertEqual(rc, 2)
            self.assertIn("unknown check", err)
            rc, _, err = _cli(["gate", str(cfg_path), "--models", "nope"])
            self.assertEqual(rc, 2)
            self.assertIn("unknown model", err)
            rc, _, err = _cli(["gate", "missing-gate"])
            self.assertEqual(rc, 2)
            self.assertIn("not found", err)
            rc, _, err = _cli([
                "gate", str(cfg_path), "--update-golden", "--note", "x",
                "--only", "zero-draft",
            ])
            self.assertEqual(rc, 2)
            self.assertIn("golden check", err)
        self.assertFalse(self.out_root.exists())

    def test_cli_gate_e2e_prints_table_and_exit_codes(self):
        cfg_path = self.make_config()
        cfg = gate.load_config(str(cfg_path))
        cfg["checks"] = [{"name": "golden", "kind": "golden", "arm": "default"}]
        jsonio.write_json(cfg_path, cfg)
        with mock.patch.dict(os.environ, self._env(), clear=False):
            rc, out, err = _cli(["gate", str(cfg_path)])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("| Model | Check | Status | Value | Threshold | Details |", out)
        self.assertIn("| m1 | golden | missing | no golden file |", out)
        self.assertIn("gate: ok ->", out)
        rows = self.db_rows("gate")
        self.assertEqual(len(rows), 1)
        self.assertIn(f"record: {rows[0]['uid']}", out)
        cfg["checks"] = [{"name": "golden", "kind": "golden", "arm": "default"}]
        jsonio.write_json(cfg_path, cfg)
        with mock.patch.dict(os.environ, self._env(), clear=False), \
                mock.patch.object(kld, "upstream_head", return_value="bad0000"):
            cfg2 = gate.load_config(str(cfg_path))
            cfg2["checks"] = [{"name": "prompt KLD", "kind": "kld", "which": "prompt"}]
            jsonio.write_json(cfg_path, cfg2)
            rc, out, err = _cli(["gate", str(cfg_path)])
        self.assertEqual(rc, 2)
        self.assertIn("does not start with", err)

if __name__ == "__main__":
    unittest.main()
