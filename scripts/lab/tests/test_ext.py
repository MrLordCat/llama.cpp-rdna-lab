"""`lab ext`: log totals, the tool's environment, and a run against the fake lane server. No GPU, no external tool."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path
from unittest import mock

from labkit import cli_ext, ext_repeat, ext_strata, jsonio
from tests import test_lanes

LOG = """\
prompt eval time =     200.00 ms /   400 tokens (    0.50 ms per token,  2000.00 tokens per second)
       eval time =    1000.00 ms /    50 tokens (   20.00 ms per token,    50.00 tokens per second)
draft acceptance rate = 0.50000 (   10 accepted /    20 generated)
prompt eval time =     300.00 ms /   600 tokens (    0.50 ms per token,  2000.00 tokens per second)
       eval time =    1000.00 ms /   150 tokens (    6.67 ms per token,   150.00 tokens per second)
draft acceptance rate = 0.75000 (   60 accepted /    80 generated)
"""

FAKE_TOOL = """\
import json, os, sys, urllib.request
url, out, code = sys.argv[1], sys.argv[2], int(sys.argv[3])
urllib.request.urlopen(url + "/health").read()
json.dump({"keys": [k for k in os.environ if k.endswith("API_KEY")]}, open(os.path.join(out, "results.json"), "w"))
sys.exit(code)
"""


class ServerTotalsTests(test_lanes.unittest.TestCase):
    def test_sums(self):
        got = cli_ext.server_totals(LOG)
        self.assertEqual((got["requests"], got["prompt_tokens"], got["answer_tokens"]), (2, 1000, 200))
        self.assertEqual((got["prompt_tps"], got["answer_tps"]), (2000.0, 100.0))
        self.assertEqual((got["drafted"], got["accepted"], got["acceptance"]), (100, 70, 0.7))

    def test_empty_log(self):
        got = cli_ext.server_totals("")
        self.assertIsNone(got["answer_tps"])
        self.assertIsNone(got["acceptance"])

    def test_tool_env_drops_keys(self):
        env = cli_ext.tool_env({"PATH": "x", "OPENAI_API_KEY": "k", "HF_TOKEN": "t"})
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["PATH"], "x")

    def test_strata_payload_keeps_thinking(self):
        got = ext_strata.adapt_payload({"seed": 1, "reasoning_budget_tokens": 0, "reasoning_effort": "xhigh",
                                        "chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual(got, {"seed": 1, "reasoning_effort": "xhigh",
                               "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}})


class RepeatTests(test_lanes.unittest.TestCase):
    @staticmethod
    def _answer(p: float | None, token: int = 7):
        return ext_repeat.digest({"tokens": [token], "completion_probabilities": [
            {"id": token, "logprob": p, "top_logprobs": [{"id": token, "logprob": p}, {"id": 9, "logprob": -3.0}]}]})

    def test_same_and_different(self):
        self.assertIsNone(ext_repeat.first_difference(self._answer(-0.5), self._answer(-0.5)))
        self.assertIn("2.5e-01", ext_repeat.first_difference(self._answer(-0.5), self._answer(-0.25)))
        self.assertIn("another", ext_repeat.first_difference(self._answer(-0.5), self._answer(-0.5, token=8)))
        self.assertEqual(ext_repeat.first_difference(["a", []], ["b", []]), "other tokens")

    def test_two_equal_nans_are_an_error(self):
        check = ext_repeat.Check("")
        with contextlib.redirect_stdout(io.StringIO()):
            check.result("x", self._answer(None), self._answer(None))
            check.result("y", self._answer(-1.0), self._answer(-1.0))
        self.assertEqual((check.bad, check.seen), (1, 2))

    def test_prompt_cache_is_on(self):
        self.assertIn("--cache-ram=4096", cli_ext.SERVER_SETS["repeat"])


class ExtRunTests(test_lanes.LaneEndToEndTests):
    def setUp(self):
        super().setUp()
        tool = self.tmp / "tool.py"
        tool.write_text(FAKE_TOOL, encoding="utf-8")
        for patcher in (
            mock.patch.object(cli_ext, "RUNS_DIR", self.runs_dir),
            mock.patch.object(cli_ext, "tool_python", return_value=Path(sys.executable)),
            mock.patch.object(cli_ext.memwatch.MemWatch, "start", return_value=False),
            mock.patch.dict(cli_ext.TOOLS, {"betterbench": lambda c: [str(tool), c.url, str(c.out)]}),
            mock.patch.dict(os.environ, {"SOME_API_KEY": "secret"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self._make_lane()

    def _ext(self, code: str):
        parser = argparse.ArgumentParser()
        cli_ext.register(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["ext", "betterbench", "fake-lane", "--tag", "t", f"--args={code}"])
        out = io.StringIO()
        with mock.patch.object(cli_ext.lanes, "LANES_DIR", self.lanes_dir), \
                mock.patch.object(cli_ext.procs, "preflight", return_value=[]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = args.func(args)
        run_dir = next((self.runs_dir / "betterbench" / "fake-lane").iterdir())
        return rc, run_dir, jsonio.read_json(run_dir / "result.json"), out.getvalue()

    def test_ok(self):
        rc, run_dir, result, text = self._ext("0")
        self.assertEqual((rc, result["status"]), (0, "ok"), text)
        self.assertEqual(jsonio.read_json(run_dir / "report" / "results.json"), {"keys": []})
        self.assertIn("--alias", result["server_argv"])
        self.assertEqual([r["status"] for r in self._db_rows("ext")], ["ok"])

    def test_tool_failure(self):
        rc, _, result, _ = self._ext("3")
        self.assertEqual((rc, result["status"], result["tool_exit"]), (1, "failed", 3))


# only the new tests of the subclass; the inherited lane tests run in test_lanes
for _name in [n for n in dir(test_lanes.LaneEndToEndTests) if n.startswith("test_")]:
    setattr(ExtRunTests, _name, None)

del _name
