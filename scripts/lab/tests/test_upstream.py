"""Tests for labkit.upstream and labkit.cli_upstream: no network, no git, fake runners."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

_LAB_DIR = Path(__file__).resolve().parents[1]
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from labkit import cli_upstream, upstream  # noqa: E402

_COLLECT_UPSTREAM = upstream.collect_upstream
_COLLECT_OUTSIDE = upstream.collect_outside

CFG = {
    "upstream": "ggml-org/llama.cpp", "git_remote": "upstream", "branch": "master", "ours": "me/lab",
    "areas": {
        "vulkan": {"paths": ["ggml/src/ggml-vulkan/"], "title": ["vulkan"]},
        "qwen": {"paths": ["src/models/qwen"], "title": ["qwen"]},
        "speculative": {"paths": ["common/speculative"], "title": ["draft", "mtp"]},
        "core": {"paths": ["ggml/include/"], "title": []},
    },
    "watch_prs": [{"repo": "other/fork", "number": 576, "note": "port"}],
    "search_terms": ["lab-term"],
}

STATE_TEXT = """# Upstream watch

- upstream reviewed: `aaaaaaa1111111` (2026-12-03)
- outside checked: 2026-12-21

## Review log
"""

S, F = upstream.SEP_COMMIT, upstream.SEP_FIELD
LOG = (f"{S}c1{F}2026-12-10{F}alice{F}vulkan: faster mul_mat (#100)\n\nggml/src/ggml-vulkan/ggml-vulkan.cpp\n"
       f"{S}c2{F}2026-12-11{F}bob{F}docs: typo\n\nREADME.md\n"
       f"{S}c3{F}2026-12-12{F}carol{F}model : add Qwen5 (#102)\n\nsrc/models/qwen5.cpp\nggml/include/ggml.h\n"
       f"{S}c4{F}2026-12-13{F}dave{F}spec : MTP draft fix\n\ncommon/speculative.cpp\n")


class FakeGit:
    def __init__(self, known_base: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.known_base = known_base

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        if args[0] == "fetch":
            return ""
        if args[0] == "rev-parse":
            return "beef000000000\n" if args[1] == "upstream/master" else "aaaaaaa1111111ffff\n"
        if args[0] == "cat-file":
            if not self.known_base:
                raise RuntimeError("fatal: not a valid object")
            return ""
        if args[0] == "log" and args[1] == "-1":
            return "2026-12-20\n" if args[-1].startswith("beef") else "2026-12-03\n"
        if args[0] == "log":
            return LOG
        raise AssertionError(args)


class TestState(unittest.TestCase):
    def test_read_and_write(self) -> None:
        st = upstream.read_state(STATE_TEXT)
        self.assertEqual((st.reviewed_sha, st.reviewed_date, st.outside_date), ("aaaaaaa1111111", "2026-12-03", "2026-12-21"))
        new = upstream.write_state(STATE_TEXT, sha="b" * 40, sha_date="2026-12-20", outside_date="2026-12-22")
        st2 = upstream.read_state(new)
        self.assertEqual((st2.reviewed_sha, st2.reviewed_date, st2.outside_date), ("b" * 40, "2026-12-20", "2026-12-22"))
        self.assertIn("## Review log", new)
        only_outside = upstream.write_state(STATE_TEXT, outside_date="2026-12-23")
        self.assertEqual(upstream.read_state(only_outside).reviewed_sha, "aaaaaaa1111111")

    def test_missing_line_refused(self) -> None:
        with self.assertRaises(ValueError):
            upstream.read_state("- outside checked: 2026-12-21\n")


class TestUpstream(unittest.TestCase):
    def test_classify(self) -> None:
        self.assertEqual(upstream.classify(["ggml/src/ggml-vulkan/x.comp"], "fix", CFG), ["vulkan"])
        self.assertEqual(upstream.classify([], "Qwen3 rope fix", CFG), ["qwen"])
        self.assertEqual(upstream.classify(["src/models/qwen3.cpp", "ggml/include/ggml.h"], "x", CFG), ["qwen", "core"])
        # title words match at a word start (so 'qwen' finds 'Qwen3'), not inside a word
        self.assertEqual(upstream.classify(["README.md"], "docs: drafting", CFG), ["speculative"])
        self.assertEqual(upstream.classify(["README.md"], "server: redraft", CFG), [])
        self.assertEqual(upstream.classify(["README.md"], "spec: draft model", CFG), ["speculative"])

    def test_parse_git_log(self) -> None:
        commits = upstream.parse_git_log(LOG)
        self.assertEqual([c["sha"] for c in commits], ["c1", "c2", "c3", "c4"])
        self.assertEqual(commits[0]["pr"], 100)
        self.assertIsNone(commits[3]["pr"])
        self.assertEqual(commits[2]["files"], ["src/models/qwen5.cpp", "ggml/include/ggml.h"])

    def test_collect(self) -> None:
        git = FakeGit()
        up = upstream.collect_upstream(CFG, "aaaaaaa1111111", git=git, fetch=True)
        self.assertEqual(git.calls[0], ["fetch", "--no-tags", "upstream", "master"])
        self.assertEqual(up["total"], 4)
        self.assertEqual([c["sha"] for c in up["commits"]], ["c1", "c3", "c4"])
        self.assertEqual(up["commits"][1]["areas"], ["qwen", "core"])
        self.assertEqual((up["base_date"], up["head_date"]), ("2026-12-03", "2026-12-20"))

    def test_no_fetch_and_unknown_base(self) -> None:
        git = FakeGit()
        upstream.collect_upstream(CFG, "aaaaaaa1111111", git=git, fetch=False)
        self.assertNotIn("fetch", [c[0] for c in git.calls])
        with self.assertRaises(RuntimeError):
            upstream.collect_upstream(CFG, "deadbeef", git=FakeGit(known_base=False), fetch=False)


def fake_get(url: str):
    if "/pulls/576" in url:
        return {"title": "ngram-v2 port", "state": "open", "merged": False, "updated_at": "2026-12-22T10:00:00Z",
                "html_url": "https://github.com/other/fork/pull/576"}
    if url.endswith("/forks?sort=newest&per_page=100"):
        return [{"full_name": "x/new", "created_at": "2026-12-22T01:00:00Z", "pushed_at": "2026-12-22T02:00:00Z"},
                {"full_name": "y/old", "created_at": "2026-10-01T00:00:00Z", "pushed_at": "2026-11-01T00:00:00Z"}]
    if "/search/issues" in url:
        assert "%22lab-term%22" in url and "updated%3A%3E%3D2026-12-21" in url, url
        return {"items": [
            {"repository_url": "https://api.github.com/repos/z/proj", "number": 7, "title": "uses lab", "state": "open",
             "pull_request": {}, "updated_at": "2026-12-22T00:00:00Z"},
            {"repository_url": "https://api.github.com/repos/me/lab", "number": 2, "title": "ours", "state": "open",
             "updated_at": "2026-12-22T00:00:00Z"}]}
    if "/repos/me/lab/issues" in url:
        raise urllib.error.URLError("rate limit")
    raise AssertionError(url)


class TestOutside(unittest.TestCase):
    def test_collect_and_render(self) -> None:
        out = upstream.collect_outside(CFG, "2026-12-21", get=fake_get)
        self.assertEqual(out["prs"][0]["state"], "open")
        self.assertTrue(out["prs"][0]["changed"])
        self.assertEqual([f["repo"] for f in out["forks"]], ["x/new"])
        self.assertEqual([(m["repo"], m["pr"]) for m in out["mentions"]], [("z/proj", True)])  # our repo excluded
        self.assertEqual(out["ours"], [])
        self.assertEqual(len(out["errors"]), 1)
        up = upstream.collect_upstream(CFG, "aaaaaaa1111111", git=FakeGit(), fetch=False)
        text = upstream.render(up, out, CFG)
        self.assertIn("### vulkan (1)", text)
        self.assertIn("### qwen (1)", text)
        self.assertIn("[+core]", text)
        self.assertIn("other/fork#576 open, updated 2026-12-22 **(updated)**", text)
        self.assertIn("x/new created 2026-12-22", text)
        self.assertIn("### Errors", text)


class TestCli(unittest.TestCase):
    def _run(self, argv: list[str], state: Path, cfg: Path) -> tuple[int, str]:
        parser = argparse.ArgumentParser()
        cli_upstream._add_args(parser)
        args = parser.parse_args(argv + ["--state", str(state), "--config", str(cfg)])
        buf = io.StringIO()
        with mock.patch.object(upstream, "collect_upstream",
                               lambda c, b, fetch=True: _COLLECT_UPSTREAM(c, b, git=FakeGit(), fetch=fetch)), \
                mock.patch.object(upstream, "collect_outside", lambda c, s: _COLLECT_OUTSIDE(c, s, get=fake_get)), \
                mock.patch.object(upstream, "today", lambda: "2026-12-22"), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = cli_upstream.run(args)
        return code, buf.getvalue()

    def test_mark_reviewed_offline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state, cfg = Path(d) / "s.md", Path(d) / "c.json"
            state.write_text(STATE_TEXT, encoding="utf-8")
            cfg.write_text(json.dumps(CFG), encoding="utf-8")
            code, out = self._run(["--no-fetch", "--offline", "--mark-reviewed"], state, cfg)
            self.assertEqual(code, 0)
            self.assertIn("4 commits, 3 in the watched areas.", out)
            st = upstream.read_state(state.read_text(encoding="utf-8"))
            self.assertEqual((st.reviewed_sha, st.reviewed_date), ("beef000000000", "2026-12-20"))
            self.assertEqual(st.outside_date, "2026-12-21")  # offline: the outside date is kept

    def test_areas_filter(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state, cfg = Path(d) / "s.md", Path(d) / "c.json"
            state.write_text(STATE_TEXT, encoding="utf-8")
            cfg.write_text(json.dumps(CFG), encoding="utf-8")
            code, out = self._run(["--no-fetch", "--offline", "--areas", "core"], state, cfg)
            self.assertEqual(code, 0)
            self.assertIn("4 commits, 1 in the watched areas.", out)
            self.assertIn("### qwen (1)", out)  # listed under its first area, kept because it is also 'core'
            self.assertNotIn("### vulkan", out)
            code, _ = self._run(["--no-fetch", "--offline", "--areas", "nope"], state, cfg)
            self.assertEqual(code, 2)

    def test_outside_errors_keep_the_date(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state, cfg = Path(d) / "s.md", Path(d) / "c.json"
            state.write_text(STATE_TEXT, encoding="utf-8")
            cfg.write_text(json.dumps(CFG), encoding="utf-8")
            code, out = self._run(["--outside-only", "--json", "--mark-reviewed"], state, cfg)
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertIsNone(data["upstream"])
            self.assertEqual(len(data["outside"]["errors"]), 1)
            st = upstream.read_state(state.read_text(encoding="utf-8"))
            self.assertEqual((st.reviewed_sha, st.outside_date), ("aaaaaaa1111111", "2026-12-21"))


class TestRealFiles(unittest.TestCase):
    def test_config_and_state_parse(self) -> None:
        cfg = upstream.load_config()
        self.assertEqual(cfg["upstream"], "ggml-org/llama.cpp")
        for area in ("vulkan", "cuda-hip", "qwen", "speculative", "server"):
            self.assertIn(area, cfg["areas"])
        for w in cfg["watch_prs"]:
            self.assertIn("/", w["repo"])
            self.assertIsInstance(w["number"], int)
        st = upstream.read_state(upstream.STATE.read_text(encoding="utf-8"))
        self.assertEqual(len(st.reviewed_sha), 40)


if __name__ == "__main__":
    unittest.main()
