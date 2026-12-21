"""Tests for labkit.kld and labkit.cli_kld: no GPU, no real models, no upstream checkout."""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

_LAB_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(_LAB_DIR), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from labkit import cli_kld, jsonio, kld, paths, record, runenv, sysinfo  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parent / "data"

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

def _recent_event(since_iso):
    since = sysinfo.parse_time(since_iso)
    moment = dt.datetime.now(dt.timezone.utc)
    return since is not None and (moment - since) <= dt.timedelta(hours=1)

Q4 = "models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
QWEN38 = "models/Qwen3.8-27B-UD-Q4_K_M.gguf"
Q6 = "models/Qwen4-35B-A3B/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
WIKI = "build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw"
BASE_DIR_D171 = "build_logs/d171-quality"

FAKE_PPL = '''"""Fake llama-perplexity for labkit.kld tests (no GPU, no models)."""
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
model = _value("-m")
state = os.environ.get("KLD_FAKE_STATE", "")
log = os.environ.get("KLD_FAKE_LOG")
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(("kld" if is_kld else "base") + " " + " ".join(argv) + "\\n")
fail_model = os.environ.get("KLD_FAKE_FAIL_MODEL", "")
if fail_model and fail_model in model:
    print("fake: forced failure", flush=True)
    raise SystemExit(1)
if state == "lost":
    print("ggml_vulkan: ErrorDeviceLost", flush=True)
    raise SystemExit(1)
if state == "fail":
    print("fake: forced failure", flush=True)
    raise SystemExit(1)
if state == "empty":
    print("fake: no numbers here", flush=True)
    raise SystemExit(0)
print("perplexity: tokenizing the input ..", flush=True)
print("perplexity: calculating perplexity over 3 chunks, n_ctx=16384, batch_size=2048, n_seq=1", flush=True)
if not is_kld:
    if base:
        p = Path(base)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("KLD-BASE\\n", encoding="utf-8")
        print("perplexity: saving all logits to " + base, flush=True)
    print("noise line that is not echoed", flush=True)
    print("0.22.411.425 I perplexity: 8.64 seconds per pass - ETA 0.40.885.831 I Final estimate: PPL = 5.1234 +/- 0.05678", flush=True)
else:
    print("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              dp RMS            Same top p", flush=True)
    print("noise line that is not echoed", flush=True)
    print("====== Perplexity statistics ======", flush=True)
    print("Mean PPL(Q)                   :   5.123456 ±   0.012345", flush=True)
    print("Mean PPL(base)                :   5.100000 ±   0.012000", flush=True)
    print("Mean ln(PPL(Q)/PPL(base))     :   0.004589 ±   0.000100", flush=True)
    print("Mean    KLD:   0.012345 ±   0.000678", flush=True)
    print("Maximum KLD:   1.234567", flush=True)
    print("99.9%   KLD:   0.456789", flush=True)
    print("99.0%   KLD:   0.123456", flush=True)
    print("Median  KLD:   0.004567", flush=True)
    print("RMS Δp    :  3.210 ± 0.098 %", flush=True)
    print("Same top p: 95.432 ± 0.123 %", flush=True)
raise SystemExit(0)
'''


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


class BuildArgvTests(unittest.TestCase):
    def test_d171_cells_match_ppl_ps1_literals(self):
        cfg = kld.load_matrix("d171-quality")
        runs = kld.expand_matrix(cfg)
        names = [run.name for run in runs]
        self.assertEqual(
            names,
            [
                "q4_up_base", "q4_up_ub512", "q4_fork_f16", "q4_fork_f8",
                "qwen38_up_base", "qwen38_up_ub512", "qwen38_fork_f16", "qwen38_fork_f8",
                "q6_up_base", "q6_up_ub512", "q6_fork_f16", "q6_fork_f8",
            ],
        )
        by_name = {run.name: replace(run, base_dir=BASE_DIR_D171) for run in runs}
        ot = ["-ot", "per_layer_token_embd=CPU"]
        head = lambda model: [  # noqa: E731
            "-m", model, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
            "-ub", "1024", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "999",
            "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1", "-t", "8", "-fit", "off",
        ]
        base = lambda name: ["--kl-divergence-base", f"build_logs/d171-quality/{name}.kld"]  # noqa: E731
        expected = {
            "q4_up_base": head(Q4) + ot + base("q4"),
            "q4_up_ub512": (
                ["-m", Q4, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "512", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "999",
                 "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1", "-t", "8", "-fit", "off"]
                + ot + base("q4") + ["--kl-divergence"]
            ),
            "q4_fork_f16": head(Q4) + base("q4") + ["--kl-divergence"],
            "q4_fork_f8": (
                ["-m", Q4, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "1024", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
                 "-ngl", "999", "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1",
                 "-t", "8", "-fit", "off"]
                + base("q4") + ["--kl-divergence"]
            ),
            "qwen38_up_base": head(QWEN38) + base("qwen38"),
            "qwen38_up_ub512": (
                ["-m", QWEN38, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "512", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "999",
                 "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1", "-t", "8", "-fit", "off"]
                + base("qwen38") + ["--kl-divergence"]
            ),
            "qwen38_fork_f16": head(QWEN38) + base("qwen38") + ["--kl-divergence"],
            "qwen38_fork_f8": (
                ["-m", QWEN38, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "1024", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
                 "-ngl", "999", "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1",
                 "-t", "8", "-fit", "off"]
                + base("qwen38") + ["--kl-divergence"]
            ),
            "q6_up_base": head(Q6) + ot + base("q6"),
            "q6_up_ub512": (
                ["-m", Q6, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "512", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "999",
                 "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1", "-t", "8", "-fit", "off"]
                + ot + base("q6") + ["--kl-divergence"]
            ),
            "q6_fork_f16": head(Q6) + base("q6") + ["--kl-divergence"],
            "q6_fork_f8": (
                ["-m", Q6, "-f", WIKI, "-c", "16384", "--chunks", "3", "-b", "2048",
                 "-ub", "1024", "-fa", "on", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3",
                 "-ngl", "999", "-dev", "Vulkan1,Vulkan0", "-sm", "layer", "-ts", "1,1",
                 "-t", "8", "-fit", "off"]
                + base("q6") + ["--kl-divergence"]
            ),
        }
        self.assertEqual(set(by_name), set(expected))
        for name, argv in expected.items():
            with self.subTest(cell=name):
                self.assertEqual(kld.build_argv(by_name[name]), argv)

    def test_rocm_rewrites_vulkan_dev_and_keeps_rocm_dev(self):
        run = kld.PerplexityRun(
            "q4_rocm_f16", "rocm", Q4, "kld", base="q4.kld", base_dir=BASE_DIR_D171
        )
        argv = kld.build_argv(run)
        self.assertEqual(argv[argv.index("-dev") + 1], "ROCm1,ROCm0")
        self.assertNotIn("-ot", argv)
        self.assertEqual(argv[-3:], ["--kl-divergence-base", "build_logs/d171-quality/q4.kld", "--kl-divergence"])
        other = replace(run, dev="ROCm0,ROCm1")
        self.assertEqual(kld.build_argv(other)[argv.index("-dev") + 1], "ROCm0,ROCm1")

    def test_upstream_ot_rule_only_for_qwen4(self):
        qwen38 = kld.PerplexityRun("u", "upstream", QWEN38, "kld", base="qwen38.kld")
        self.assertNotIn("-ot", kld.build_argv(qwen38))
        q4 = kld.PerplexityRun("u", "upstream", Q4, "kld", base="q4.kld")
        argv = kld.build_argv(q4)
        self.assertEqual(argv[argv.index("-ot") + 1], "per_layer_token_embd=CPU")
        lower = kld.PerplexityRun("u", "upstream", "models/qwen4-lower.gguf", "kld", base="q.kld")
        self.assertIn("-ot", kld.build_argv(lower))
        fork = kld.PerplexityRun("f", "fork", Q4, "kld", base="q4.kld")
        self.assertNotIn("-ot", kld.build_argv(fork))

    def test_ppl_mode_extra_and_binaries(self):
        run = kld.PerplexityRun(
            "p", "fork", QWEN38, "ppl", base="ignored.kld", extra=["--log-prefix"]
        )
        argv = kld.build_argv(run)
        self.assertNotIn("--kl-divergence-base", argv)
        self.assertNotIn("--kl-divergence", argv)
        self.assertEqual(argv[-1], "--log-prefix")
        self.assertEqual(kld.binary_path(run), paths.ROOT / "build-vulkan-gcc16/bin/llama-perplexity.exe")
        self.assertEqual(
            kld.binary_path(replace(run, impl="upstream")),
            paths.UPSTREAM_DIR / "build-vulkan" / "bin" / "llama-perplexity.exe",
        )
        self.assertEqual(
            kld.binary_path(replace(run, impl="rocm")),
            paths.ROOT / "build-rocm102/bin/llama-perplexity.exe",
        )
        self.assertEqual(kld.binary_path(replace(run, bin="C:/tmp/fake.py")), Path("C:/tmp/fake.py"))

    def test_run_env_sets_vulkan_var_for_all_impls_and_run_env_wins(self):
        run = kld.PerplexityRun("x", "rocm", QWEN38, "ppl", env={"KLD_X": "1"})
        binary = paths.ROOT / "build-rocm102/bin/llama-perplexity.exe"
        env = kld.run_env(run, binary)
        self.assertEqual(env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
        self.assertEqual(env["KLD_X"], "1")
        override = replace(run, env={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "0"})
        env2 = kld.run_env(override, binary)
        self.assertEqual(env2["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "0")
        diff = runenv.env_diff({}, env)
        self.assertEqual(diff["added"]["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")


class ParseOutputTests(unittest.TestCase):
    def test_fixture_kld_stats(self):
        text = jsonio.read_text_any(DATA_DIR / "kld_fork_q4.txt")
        metrics = kld.parse_output(text)
        self.assertEqual(metrics["mean_ppl_q"], 5.841817)
        self.assertEqual(metrics["mean_ppl_q_err"], 0.091125)
        self.assertEqual(metrics["mean_ppl_base"], 5.837584)
        self.assertEqual(metrics["mean_ln_ppl_ratio"], 0.000725)
        self.assertEqual(metrics["mean_ln_ppl_ratio_err"], 0.001522)
        self.assertEqual(metrics["mean_ppl_ratio"], 1.000725)
        self.assertEqual(metrics["mean_ppl_diff"], 0.004234)
        self.assertEqual(metrics["mean_kld"], 0.018286)
        self.assertEqual(metrics["mean_kld_err"], 0.000395)
        self.assertEqual(metrics["maximum_kld"], 3.062206)
        self.assertEqual(metrics["kld_p999"], 0.787712)
        self.assertEqual(metrics["kld_p990"], 0.196049)
        self.assertEqual(metrics["median_kld"], 0.006049)
        self.assertEqual(metrics["delta_p_p999"], 33.636)
        self.assertEqual(metrics["delta_p_p990"], 11.522)
        self.assertEqual(metrics["rms_delta_p"], 3.854)
        self.assertEqual(metrics["rms_delta_p_err"], 0.098)
        self.assertEqual(metrics["same_top_p"], 94.620)
        self.assertEqual(metrics["same_top_p_err"], 0.144)
        self.assertEqual(metrics["n_chunks"], 3)
        self.assertEqual(metrics["n_ctx"], 16384)
        self.assertNotIn("ppl", metrics)

    def test_fixture_base_final_estimate(self):
        text = jsonio.read_text_any(DATA_DIR / "kld_base_q4.txt")
        metrics = kld.parse_output(text)
        self.assertEqual(metrics["ppl"], 5.8425)
        self.assertEqual(metrics["ppl_err"], 0.09110)
        self.assertEqual(metrics["n_chunks"], 3)
        self.assertEqual(metrics["n_ctx"], 16384)
        self.assertNotIn("mean_kld", metrics)

    def test_fixture_rocm_stats(self):
        metrics = kld.parse_output(jsonio.read_text_any(DATA_DIR / "kld_rocm_q4.txt"))
        self.assertEqual(metrics["mean_kld"], 0.018027)
        self.assertEqual(metrics["mean_kld_err"], 0.000361)
        self.assertEqual(metrics["kld_p999"], 0.638606)
        self.assertEqual(metrics["same_top_p"], 94.661)

    def test_missing_numbers_are_absent(self):
        self.assertEqual(kld.parse_output("nothing here\n"), {})

    def test_real_logs_when_present(self):
        log = ROOT / "build_logs/d171-quality/q4_fork_f16.log"
        if not log.exists():
            self.skipTest("build_logs/d171-quality/q4_fork_f16.log is not present")
        metrics = kld.parse_output(jsonio.read_text_any(log))
        self.assertEqual(metrics["mean_kld"], 0.018286)
        self.assertEqual(metrics["kld_p999"], 0.787712)
        self.assertEqual(metrics["same_top_p"], 94.620)
        base_log = ROOT / "build_logs/d171-quality/q4_up_base.log"
        if base_log.exists():
            base_metrics = kld.parse_output(jsonio.read_text_any(base_log))
            self.assertEqual(base_metrics["ppl"], 5.8425)
            self.assertEqual(base_metrics["ppl_err"], 0.09110)

class _KldTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "runs.sqlite"
        env_patch = mock.patch.dict(
            os.environ, {"LAB_RUNS_DB": str(self.db_path)}, clear=False
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.fake = self.tmp / "fake_perplexity.py"
        _write(self.fake, FAKE_PPL)
        self.model = self.tmp / "MODELGOOD.gguf"
        _write(self.model, "fake model")
        self.data = self.tmp / "wiki.raw"
        _write(self.data, "wiki text\n")
        self.base_dir = self.tmp / "kld-base"
        _write(self.base_dir / "m.kld", "KLD-BASE\n")
        self.out_dir = self.tmp / "out"
        self.counter = self.tmp / "calls.log"
        patcher = mock.patch.object(kld, "_preflight_programs", return_value=())
        patcher.start()
        self.addCleanup(patcher.stop)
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

    def db_rows(self, kind: str | None = None) -> list[dict]:
        with record.open_db(self.db_path) as db:
            return db.runs(kind=kind, limit=0)

    def make_run(self, **kw):
        env = {"KLD_FAKE_LOG": str(self.counter)}
        env.update(kw.pop("env", {}))
        values = {
            "name": "cell",
            "impl": "fork",
            "model": str(self.model),
            "mode": "kld",
            "base": "m.kld",
            "data": str(self.data),
            "base_dir": str(self.base_dir),
            "bin": str(self.fake),
            "env": env,
        }
        values.update(kw)
        return kld.PerplexityRun(**values)

    def calls(self) -> list[str]:
        if not self.counter.exists():
            return []
        return self.counter.read_text(encoding="utf-8").splitlines()


class RunOneTests(_KldTestBase):
    def test_ok_base_mode(self):
        run = self.make_run(mode="base")
        echoed: list[str] = []
        result = kld.run_one(run, self.out_dir, echo=echoed.append)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["metrics"]["ppl"], 5.1234)
        self.assertEqual(result["metrics"]["ppl_err"], 0.05678)
        self.assertEqual(result["metrics"]["n_chunks"], 3)
        self.assertEqual(result["argv"], kld.build_argv(run))
        self.assertEqual(result["binary"], str(self.fake))
        self.assertEqual(result["model"], str(self.model))
        self.assertEqual(result["model_bytes"], len("fake model"))
        self.assertEqual(result["base"], str(self.base_dir / "m.kld"))
        self.assertIsInstance(result["started"], str)
        self.assertIsInstance(result["finished"], str)
        self.assertGreaterEqual(result["wall_s"], 0)
        self.assertTrue((self.base_dir / "m.kld").is_file())
        self.assertTrue((self.out_dir / "cell.log").is_file())
        log_text = (self.out_dir / "cell.log").read_text(encoding="utf-8")
        self.assertIn("noise line that is not echoed", log_text)
        self.assertTrue(any("Final estimate: PPL = 5.1234" in line for line in echoed))
        self.assertFalse(any("noise line" in line for line in echoed))
        record = jsonio.read_json(self.out_dir / "cell.json")
        self.assertEqual(record, result)
        added = result["env_diff"]["added"]
        self.assertEqual(added["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
        self.assertEqual(added["KLD_FAKE_LOG"], str(self.counter))
        self.assertEqual(len(self.calls()), 1)

    def test_ok_kld_mode(self):
        _write(self.base_dir / "m.kld", "KLD-BASE\n")
        run = self.make_run(mode="kld")
        echoed: list[str] = []
        result = kld.run_one(run, self.out_dir, echo=echoed.append)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["metrics"]["mean_kld"], 0.012345)
        self.assertEqual(result["metrics"]["mean_kld_err"], 0.000678)
        self.assertEqual(result["metrics"]["kld_p999"], 0.456789)
        self.assertEqual(result["metrics"]["same_top_p"], 95.432)
        self.assertEqual(result["fatal_lines"], [])
        self.assertTrue(any("Mean    KLD" in line for line in echoed))
        self.assertTrue(any("Same top p" in line for line in echoed))
        self.assertFalse(any("noise line" in line for line in echoed))
        self.assertTrue(result["record_uid"])
        rows = self.db_rows("kld")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["uid"], result["record_uid"])
        self.assertEqual(row["kind"], "kld")
        self.assertEqual(row["name"], "cell")
        self.assertIsNone(row["lane"])
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], 0)
        self.assertEqual(row["binary"], str(self.fake))
        self.assertEqual(row["model"], str(self.model))
        self.assertEqual(row["argv"][0], sys.executable)
        self.assertEqual(row["argv"][1], str(self.fake))
        self.assertIn("--kl-divergence", row["argv"])
        self.assertEqual(row["env"]["vars"]["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
        self.assertEqual(row["path"], str(self.out_dir / "cell.json"))
        self.assertEqual(row["result"]["metrics"]["mean_kld"], 0.012345)

    def test_echo_error_does_not_orphan_the_process(self):
        # 2026-12-21: a UnicodeEncodeError in the console echo stopped the parent and left the
        # GPU process running; the run must go on, keep the log and wait for the child.
        _write(self.base_dir / "m.kld", "KLD-BASE\n")
        run = self.make_run(mode="kld")

        def broken_echo(line):
            raise UnicodeEncodeError("charmap", line, 0, 1, "character maps to <undefined>")

        result = kld.run_one(run, self.out_dir, echo=broken_echo)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["metrics"]["mean_kld"], 0.012345)
        log = (self.out_dir / "cell.log").read_text(encoding="utf-8")
        self.assertIn("console echo disabled", log)
        self.assertIn("Same top p", log)

    def test_ok_ppl_mode(self):
        run = self.make_run(mode="ppl", base="")
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["metrics"]["ppl"], 5.1234)

    def test_failed_exit_code(self):
        run = self.make_run(mode="kld", env={"KLD_FAKE_STATE": "fail"})
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["metrics"], {})
        self.assertEqual(result["fatal_lines"], [])
        self.assertTrue((self.out_dir / "cell.json").is_file())

    def test_failed_missing_numbers(self):
        run = self.make_run(mode="kld", env={"KLD_FAKE_STATE": "empty"})
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("mean_kld" in p for p in result["problems"]))

    def test_interrupted_fatal_line(self):
        run = self.make_run(mode="kld", env={"KLD_FAKE_STATE": "lost"})
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 1)
        self.assertTrue(any("ErrorDeviceLost" in line for line in result["fatal_lines"]))

    def test_refused_missing_base(self):
        run = self.make_run(mode="kld", base="missing.kld")
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertTrue(any("KLD base file not found" in p for p in result["problems"]))
        self.assertFalse((self.out_dir / "cell.log").exists())
        self.assertEqual(jsonio.read_json(self.out_dir / "cell.json")["status"], "refused")
        self.assertEqual(self.calls(), [])
        rows = self.db_rows("kld")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "refused")
        self.assertIsNone(rows[0]["exit_code"])
        self.assertIsNone(rows[0]["lane"])
        self.assertEqual(rows[0]["path"], str(self.out_dir / "cell.json"))
        self.assertTrue(
            any("KLD base file not found" in p for p in rows[0]["result"]["problems"])
        )

    def test_refused_missing_model_and_binary(self):
        run = self.make_run(model=str(self.tmp / "missing.gguf"))
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertTrue(any("model not found" in p for p in result["problems"]))
        run = self.make_run(bin=str(self.tmp / "missing.exe"))
        result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertTrue(any("binary not found" in p for p in result["problems"]))

    def test_refused_low_disk_space_for_base(self):
        usage = collections.namedtuple("usage", "total used free")
        run = self.make_run(mode="base", base="disk.kld")
        with mock.patch.object(
            kld.shutil, "disk_usage", return_value=usage(100, 90, 10 * 1024**3)
        ):
            result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertTrue(any("free disk space" in p for p in result["problems"]))
        self.assertFalse((self.base_dir / "disk.kld").exists())
        self.assertEqual(self.calls(), [])

    def test_refused_by_preflight(self):
        run = self.make_run(mode="kld")
        with mock.patch.object(
            kld.procs, "preflight", return_value=["llama-server is still running (PID 123)"]
        ) as preflight:
            result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertIn("llama-server is still running (PID 123)", result["problems"])
        self.assertEqual(preflight.call_args.kwargs.get("programs"), ())
        self.assertEqual(self.calls(), [])

    def test_dry_run_starts_nothing(self):
        dry_base = self.tmp / "dry-base"
        run = self.make_run(mode="base", base="dry.kld", base_dir=str(dry_base))
        result = kld.run_one(run, self.out_dir, dry_run=True)
        self.assertEqual(result["status"], "dry-run")
        self.assertEqual(result["argv"], kld.build_argv(run))
        self.assertEqual(result["binary"], str(self.fake))
        self.assertIn("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", result["env_diff"]["added"])
        self.assertFalse(self.out_dir.exists())
        self.assertFalse(dry_base.exists())
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.db_path.exists())

    def test_new_system_event_marks_interrupted(self):
        def fake_events(since_iso, until_iso=None, max_events=50):
            return [dict(ALERT_EVENT)] if _recent_event(since_iso) else []
        run = self.make_run(mode="kld")
        with mock.patch.object(sysinfo, "system_events", side_effect=fake_events):
            result = kld.run_one(run, self.out_dir, echo=lambda line: None)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 0)
        reason = (
            "new system event: Microsoft-Windows-WHEA-Logger 18 "
            "2026-12-20T10:00:00.0000000Z"
        )
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["metrics"]["mean_kld"], 0.012345)
        rows = self.db_rows("kld")
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertEqual(rows[0]["result"]["reason"], reason)

    def test_ignore_events_skips_new_event_check(self):
        def fake_events(since_iso, until_iso=None, max_events=50):
            return [dict(ALERT_EVENT)] if _recent_event(since_iso) else []
        run = self.make_run(mode="kld")
        with mock.patch.object(sysinfo, "system_events", side_effect=fake_events):
            result = kld.run_one(run, self.out_dir, echo=lambda line: None, ignore_events=True)
        self.assertEqual(result["status"], "ok")
        self.assertNotIn("reason", result)


class MatrixTests(_KldTestBase):
    def setUp(self):
        super().setUp()
        head = mock.patch.object(kld, "upstream_head", return_value="abc1234deadbeef")
        self.head = head.start()
        self.addCleanup(head.stop)

    def make_model(self, name: str) -> str:
        path = self.tmp / name
        _write(path, "fake model")
        return str(path)

    def make_cfg(self, *, cells=None, models=None, **overrides):
        if models is None:
            models = {"ma": self.make_model("MODELONE.gguf"), "mb": self.make_model("MODELTWO.gguf")}
        cfg = {
            "matrix": "test-matrix",
            "description": "unit test matrix",
            "data": str(self.data),
            "base_dir": str(self.base_dir),
            "out_dir": str(self.out_dir),
            "upstream_commit": "abc1234",
            "binaries": {"fork": str(self.fake), "upstream": str(self.fake), "rocm": str(self.fake)},
            "defaults": {"env": {"KLD_FAKE_LOG": str(self.counter)}},
            "models": models,
            "base_name": "{model}.kld",
            "cells": cells
            if cells is not None
            else [
                {"name": "{model}_base", "impl": "upstream", "mode": "base"},
                {"name": "{model}_kld", "impl": "fork", "mode": "kld"},
            ],
            "keep_base": False,
        }
        cfg.update(overrides)
        return cfg

    def test_expand_matrix_order_and_fields(self):
        cfg = self.make_cfg()
        runs = kld.expand_matrix(cfg)
        self.assertEqual(
            [run.name for run in runs],
            ["ma_base", "ma_kld", "mb_base", "mb_kld"],
        )
        self.assertEqual([run.base for run in runs], ["ma.kld", "ma.kld", "mb.kld", "mb.kld"])
        self.assertEqual([run.bin for run in runs], [str(self.fake)] * 4)
        self.assertEqual(runs[0].impl, "upstream")
        self.assertEqual(runs[1].mode, "kld")
        only_mb = kld.expand_matrix(cfg, only="mb")
        self.assertEqual([run.name for run in only_mb], ["mb_base", "mb_kld"])
        with self.assertRaises(ValueError):
            kld.expand_matrix(cfg, only="nope")

    def test_matrix_ok_resume_and_force(self):
        cfg = self.make_cfg()
        lines: list[str] = []
        result = kld.run_matrix(cfg, echo=lines.append)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([c["status"] for c in result["cells"]], ["ok", "ok", "ok", "ok"])
        self.assertEqual(len(self.calls()), 4)
        for name in ("ma_base", "ma_kld", "mb_base", "mb_kld"):
            self.assertTrue((self.out_dir / f"{name}.json").is_file())
        self.assertFalse((self.base_dir / "ma.kld").exists())
        self.assertFalse((self.base_dir / "mb.kld").exists())
        self.assertTrue(any("deleted base file" in line for line in lines))
        summary = (self.out_dir / "summary.md").read_text(encoding="utf-8")
        for name in ("ma_base", "ma_kld", "mb_base", "mb_kld"):
            self.assertIn(f"| {name} |", summary)
        self.assertIn("5.1234", summary)
        self.assertIn("0.012345", summary)
        self.assertEqual(sum(1 for line in summary.splitlines() if line.startswith("| ma")), 2)

        lines.clear()
        again = kld.run_matrix(cfg, echo=lines.append)
        self.assertEqual(again["status"], "ok")
        self.assertEqual(len(self.calls()), 4)
        self.assertEqual(sum("ok before, skipped" in line for line in lines), 4)
        self.assertTrue(all(c["status"] == "ok" for c in again["cells"]))

        lines.clear()
        forced = kld.run_matrix(cfg, force=True, echo=lines.append)
        self.assertEqual(forced["status"], "ok")
        self.assertEqual(len(self.calls()), 8)
        self.assertFalse(any("skipped" in line for line in lines))

    def test_keep_base(self):
        cfg = self.make_cfg()
        lines: list[str] = []
        result = kld.run_matrix(cfg, keep_base=True, echo=lines.append)
        self.assertEqual(result["status"], "ok")
        self.assertTrue((self.base_dir / "ma.kld").is_file())
        self.assertTrue((self.base_dir / "mb.kld").is_file())
        self.assertTrue(any("kept base file" in line for line in lines))

    def test_failed_base_skips_remaining_cells_of_same_model(self):
        models = {"ma": self.make_model("MODELFAIL.gguf"), "mb": self.make_model("MODELTWO.gguf")}
        cfg = self.make_cfg(
            models=models,
            defaults={"env": {"KLD_FAKE_LOG": str(self.counter), "KLD_FAKE_FAIL_MODEL": "MODELFAIL"}},
        )
        lines: list[str] = []
        result = kld.run_matrix(cfg, echo=lines.append)
        self.assertEqual(result["status"], "failed")
        states = {cell["name"]: cell["status"] for cell in result["cells"]}
        self.assertEqual(
            states, {"ma_base": "failed", "ma_kld": "skipped", "mb_base": "ok", "mb_kld": "ok"}
        )
        skipped = jsonio.read_json(self.out_dir / "ma_kld.json")
        self.assertEqual(skipped["status"], "skipped")
        self.assertIn("ma_base", skipped["reason"])
        self.assertEqual(len(self.calls()), 3)
        self.assertFalse((self.base_dir / "mb.kld").exists())
        self.assertTrue(any("skipped: base cell ma_base failed" in line for line in lines))
        summary = (self.out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| skipped |", summary)
        self.assertIn("| failed |", summary)

    def test_interrupted_stops_matrix_and_keeps_base(self):
        cfg = self.make_cfg(
            cells=[
                {"name": "{model}_base", "impl": "upstream", "mode": "base"},
                {"name": "{model}_kld", "impl": "fork", "mode": "kld",
                 "env": {"KLD_FAKE_STATE": "lost"}},
            ]
        )
        lines: list[str] = []
        result = kld.run_matrix(cfg, echo=lines.append)
        self.assertEqual(result["status"], "interrupted")
        states = {cell["name"]: cell["status"] for cell in result["cells"]}
        self.assertEqual(states, {"ma_base": "ok", "ma_kld": "interrupted"})
        self.assertEqual(len(self.calls()), 2)
        self.assertTrue((self.base_dir / "ma.kld").is_file())
        self.assertFalse((self.out_dir / "mb_base.json").exists())
        self.assertFalse((self.out_dir / "mb_kld.json").exists())
        summary = (self.out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| interrupted |", summary)
        self.assertIn("| pending |", summary)

    def test_upstream_commit_mismatch_refuses_matrix(self):
        self.head.return_value = "deadbeef0000"
        cfg = self.make_cfg()
        result = kld.run_matrix(cfg, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["cells"], [])
        self.assertIn("does not start with abc1234", result["problems"][0])
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.out_dir / "summary.md").exists())

    def test_upstream_head_not_checked_without_upstream_cells(self):
        self.head.side_effect = AssertionError("upstream_head must not be called")
        cfg = self.make_cfg(
            cells=[{"name": "{model}_ppl", "impl": "fork", "mode": "ppl"}]
        )
        result = kld.run_matrix(cfg, echo=lambda line: None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(self.calls()), 2)

    def test_refused_cell_stops_matrix(self):
        cfg = self.make_cfg(
            cells=[{"name": "{model}_kld", "impl": "fork", "mode": "kld"}]
        )
        result = kld.run_matrix(cfg, echo=lambda line: None)
        self.assertEqual(result["status"], "refused")
        self.assertEqual([c["status"] for c in result["cells"]], ["refused"])
        self.assertFalse((self.out_dir / "mb_kld.json").exists())
        self.assertEqual(self.calls(), [])
        rows = self.db_rows("kld")
        self.assertEqual([row["status"] for row in rows], ["refused"])
        self.assertEqual(rows[0]["lane"], "test-matrix")

    def test_matrix_stops_on_new_system_event_before_next_cell(self):
        cfg = self.make_cfg(cells=[{"name": "{model}_ppl", "impl": "fork", "mode": "ppl"}])
        state = {"inject": False}

        def fake_events(since_iso, until_iso=None, max_events=50):
            return [dict(ALERT_EVENT)] if state["inject"] else []

        original_finish = record.RunRecord.finish
        finish_calls = {"n": 0}

        def armed_finish(rec, status, exit_code=None, result=None):
            row = original_finish(rec, status, exit_code, result)
            finish_calls["n"] += 1
            if finish_calls["n"] == 1:
                state["inject"] = True
            return row

        with mock.patch.object(sysinfo, "system_events", side_effect=fake_events), \
                mock.patch.object(record.RunRecord, "finish", armed_finish):
            result = kld.run_matrix(cfg, echo=lambda line: None)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(
            [cell["status"] for cell in result["cells"]], ["ok", "interrupted"]
        )
        self.assertEqual(len(self.calls()), 1)
        reason = (
            "new system event: Microsoft-Windows-WHEA-Logger 18 "
            "2026-12-20T10:00:00.0000000Z"
        )
        self.assertEqual(result["problems"], [reason])
        interrupted = jsonio.read_json(self.out_dir / "mb_ppl.json")
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["reason"], reason)
        self.assertTrue(interrupted["record_uid"])
        self.assertFalse((self.out_dir / "mb_ppl.log").exists())
        rows = self.db_rows("kld")
        by_name = {row["name"]: row for row in rows}
        self.assertEqual(set(by_name), {"ma_ppl", "mb_ppl"})
        self.assertEqual(by_name["ma_ppl"]["status"], "ok")
        self.assertEqual(by_name["ma_ppl"]["lane"], "test-matrix")
        self.assertEqual(by_name["ma_ppl"]["result"]["metrics"]["ppl"], 5.1234)
        self.assertEqual(by_name["mb_ppl"]["status"], "interrupted")
        self.assertEqual(by_name["mb_ppl"]["lane"], "test-matrix")
        self.assertEqual(by_name["mb_ppl"]["result"]["reason"], reason)
        summary = (self.out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| interrupted |", summary)

    def test_matrix_ignore_events_runs_all_cells(self):
        cfg = self.make_cfg(cells=[{"name": "{model}_ppl", "impl": "fork", "mode": "ppl"}])
        with mock.patch.object(
            sysinfo, "system_events", side_effect=lambda *a, **k: [dict(ALERT_EVENT)]
        ):
            result = kld.run_matrix(cfg, echo=lambda line: None, ignore_events=True)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([cell["status"] for cell in result["cells"]], ["ok", "ok"])
        self.assertEqual(len(self.calls()), 2)

    def test_dry_run_starts_nothing(self):
        cfg = self.make_cfg()
        lines: list[str] = []
        result = kld.run_matrix(cfg, dry_run=True, echo=lines.append)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["cells"], [])
        self.assertFalse(self.out_dir.exists())
        self.assertFalse((self.base_dir / "ma.kld").exists())
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.db_path.exists())
        self.assertEqual(len(lines), 12)
        self.assertTrue(any("[ma_base] status=dry-run (pending)" in line for line in lines))
        self.assertTrue(any("argv:" in line for line in lines))
        self.assertTrue(any("env:" in line for line in lines))

    def test_dry_run_shows_existing_state(self):
        jsonio.write_json(self.out_dir / "ma_base.json", {"status": "ok"})
        cfg = self.make_cfg()
        lines: list[str] = []
        kld.run_matrix(cfg, dry_run=True, echo=lines.append)
        self.assertTrue(any("[ma_base] status=dry-run (ok)" in line for line in lines))
        self.assertEqual(self.calls(), [])


class CliTests(_KldTestBase):
    def run_cli(self, argv: list[str]):
        parser = argparse.ArgumentParser(prog="lab")
        sub = parser.add_subparsers(dest="command", required=True)
        cli_kld.register(sub)
        args = parser.parse_args(argv)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = args.func(args)
        return code, out.getvalue(), err.getvalue()

    def test_cli_kld_dry_run(self):
        out_dir = self.tmp / "cli-out"
        base_dir = self.tmp / "cli-base"
        code, out, _ = self.run_cli(
            [
                "kld", "--name", "x", "--impl", "rocm", "--model", str(self.model),
                "--mode", "kld", "--base", "qwen38.kld", "--bin", str(self.fake),
                "--out-dir", str(out_dir), "--base-dir", str(base_dir),
                "--env", "A=1;B=2", "--extra=--log-prefix", "--dry-run",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "dry-run")
        self.assertEqual(payload["name"], "x")
        argv = payload["argv"]
        self.assertEqual(argv[argv.index("-dev") + 1], "ROCm1,ROCm0")
        self.assertIn("--kl-divergence", argv)
        self.assertEqual(argv[-1], "--log-prefix")
        self.assertTrue(argv[argv.index("--kl-divergence-base") + 1].endswith("qwen38.kld"))
        self.assertEqual(payload["env_diff"]["added"]["A"], "1")
        self.assertEqual(payload["env_diff"]["added"]["B"], "2")
        self.assertEqual(payload["env_diff"]["added"]["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
        self.assertFalse(out_dir.exists())
        self.assertFalse(base_dir.exists())

    def test_cli_kld_refused_exit_code_2(self):
        out_dir = self.tmp / "cli-out"
        code, _, err = self.run_cli(
            [
                "kld", "--name", "x", "--impl", "fork", "--model", str(self.model),
                "--mode", "kld", "--base", "missing.kld", "--bin", str(self.fake),
                "--out-dir", str(out_dir), "--base-dir", str(self.base_dir),
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("KLD base file not found", err)
        self.assertEqual(jsonio.read_json(out_dir / "x.json")["status"], "refused")

    def test_cli_kld_prints_record_and_accepts_ignore_events(self):
        out_dir = self.tmp / "cli-out"
        code, out, _ = self.run_cli(
            [
                "kld", "--name", "x", "--impl", "fork", "--model", str(self.model),
                "--mode", "kld", "--base", "m.kld", "--bin", str(self.fake),
                "--out-dir", str(out_dir), "--base-dir", str(self.base_dir),
                "--ignore-events",
            ]
        )
        self.assertEqual(code, 0, out)
        self.assertIn("status=ok", out)
        rows = self.db_rows("kld")
        self.assertEqual(len(rows), 1)
        self.assertIn(f"record {rows[0]['uid']}", out)

    def test_cli_matrix_list_real_config(self):
        code, out, _ = self.run_cli(["matrix", "d171-quality", "--list"])
        self.assertEqual(code, 0)
        lines = [line for line in out.splitlines() if line.strip()]
        self.assertEqual(len(lines), 12)
        self.assertTrue(any(line.startswith("q4_up_base") for line in lines))
        self.assertTrue(any(line.startswith("q6_fork_f8") for line in lines))

    def test_cli_matrix_dry_run_one_cell(self):
        code, out, _ = self.run_cli(
            ["matrix", "d171-quality", "--cells", "q4_fork_f8", "--dry-run"]
        )
        self.assertEqual(code, 0)
        self.assertIn("[q4_fork_f8] status=dry-run", out)
        self.assertIn("-ctk f8_e4m3", out)
        self.assertIn("--kl-divergence-base", out)
        code, out, _ = self.run_cli(
            [
                "matrix", "d171-quality", "--cells", "q4_fork_f8",
                "--dry-run", "--ignore-events",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("[q4_fork_f8] status=dry-run", out)

    def test_cli_matrix_unknown_id(self):
        code, _, err = self.run_cli(["matrix", "no-such-matrix", "--list"])
        self.assertEqual(code, 2)
        self.assertIn("not found", err)
