"""`lab longctx` tests: session building, grading, watchdog, verdict, memwatch CSV, GGUF metadata, and a fake
llama-server end-to-end run (no GPU, no model, no git needed except the optional corpus test)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import struct
import subprocess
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
    argv, cli_longctx, gguf_meta, jsonio, lanes, longctx, memwatch, paths, record, sysinfo,
)

DATA = _LAB_DIR / "tests" / "data" / "serve_q4.json"


def _docs(n: int = 200, size: int = 2000) -> list[longctx.FileDoc]:
    out = []
    for i in range(n):
        body = "".join(f"int f{i}_{k}(int x) {{ return x + {k}; }}\n" for k in range(size // 40))
        out.append(longctx.FileDoc(f"src/file{i:03d}.cpp", body))
    return out


def _count_messages(messages):
    return sum(len(m["content"]) + 12 for m in messages) // 4 + 1


def _count_text(text):
    return len(text) // 4 + 1


def _small_cfg(**over):
    layer = {"turns": {"count": 4, "tool_chars": 2000, "recall_at": 3}}
    for key, value in over.items():
        layer[key] = value
    return longctx.merge_config(layer)


def _gguf(path: Path, arch: str = "qwen4exp", n_ctx: int = 1048576) -> None:
    def s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv = [
        s("general.architecture") + struct.pack("<I", 8) + s(arch),
        # an array of strings and one of u32 before the wanted key, as a vocabulary would be
        s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + s("a") + s("bc"),
        s("tokenizer.ggml.token_type") + struct.pack("<I", 9) + struct.pack("<IQ", 4, 3) + struct.pack("<3I", 1, 2, 3),
        s(f"{arch}.context_length") + struct.pack("<I", 4) + struct.pack("<I", n_ctx),
    ]
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kv)) + b"".join(kv))


class ConfigTests(unittest.TestCase):
    def test_defaults_and_merge(self):
        cfg = longctx.merge_config({"thresholds": {"fill_s": 240}}, {"turns": {"count": 6}})
        self.assertEqual(cfg["thresholds"]["fill_s"], 240)
        self.assertEqual(cfg["thresholds"]["decode_tps"], 40.0)
        self.assertEqual(cfg["turns"]["count"], 6)
        self.assertEqual(longctx.DEFAULTS["turns"]["count"], 10)  # not mutated

    def test_refusals(self):
        for bad in ({"nope": 1}, {"turns": {"nope": 1}}, {"turns": 3}, {"turns": {"count": 2}},
                    {"turns": {"recall_at": 2}}, {"turns": {"count": 4, "recall_at": 4}}, {"ctx": -5},
                    {"ctx": "huge"}, {"ctx": True}):
            with self.assertRaises(longctx.ConfigError, msg=bad):
                longctx.merge_config(bad)
        self.assertEqual(longctx.merge_config({"ctx": "max"})["ctx"], "max")

    def test_parse_overrides(self):
        got = longctx.parse_overrides(["thresholds.fill_s=240", "corpus.commit=abc", "turns.count=4"])
        self.assertEqual(got, {"thresholds": {"fill_s": 240}, "corpus": {"commit": "abc"}, "turns": {"count": 4}})
        with self.assertRaises(longctx.ConfigError):
            longctx.parse_overrides(["novalue"])


class SessionTests(unittest.TestCase):
    def test_select_paths(self):
        listing = ["src/b.cpp", "src/a.CPP", "src/build/x.cpp", "docs/z.md", "src/img.png", "ggml/src/x.c",
                   "ggml/src/ggml-cuda/k.cu"]
        got = longctx.select_paths(listing, ["ggml/src/ggml-cuda", "src", "ggml/src", "docs"], [".cpp", ".cu",
                                                                                                 ".c", ".md"])
        self.assertEqual(got, ["ggml/src/ggml-cuda/k.cu", "src/a.CPP", "src/b.cpp", "ggml/src/x.c", "docs/z.md"])

    def test_take_files_cuts_last(self):
        docs = _docs(10, 2000)
        files, nxt = longctx.take_files(docs, 0, 5000, cut_last=True)
        total = sum(len(longctx.file_block(d)) + 1 for d in files)
        self.assertLessEqual(total, 5000)
        self.assertGreater(total, 4900)
        self.assertEqual(nxt, len(files))

    def test_fill_records(self):
        messages, nxt = longctx.build_fill(_docs(), 200000, 32000)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("RECORD", messages[1]["content"])
        self.assertIn("Questions about the RECORD", messages[-1]["content"])
        roles = [m["role"] for m in messages[2:]]
        self.assertEqual(roles[::2], ["assistant"] * (len(roles) // 2))
        text = "\n".join(m["content"] for m in messages[2:-2])
        positions = []
        for rid, _d, sealed, decoy, _q, _e in longctx.RECORDS:
            self.assertEqual(text.count(f"RECORD {rid} (sealed, final): {sealed}."), 1)
            self.assertEqual(text.count(f"RECORD {rid} (draft, rejected): {decoy}."), 1)
            positions.append(text.index(f"RECORD {rid} (sealed"))
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[0], len(text) * 0.05)
        self.assertGreater(positions[-1], len(text) * 0.9)
        self.assertGreater(nxt, 0)

    def test_corpus_too_small(self):
        with self.assertRaises(longctx.ConfigError):
            longctx.build_fill(_docs(5), 10**6, 32000)

    def test_fit_session(self):
        cfg = _small_cfg()
        sess = longctx.fit_session(_docs(), 30000, cfg, _count_messages, _count_text)
        self.assertLessEqual(sess.need_tokens, 30000)
        self.assertGreater(sess.fill_tokens, 22000)
        self.assertEqual([t.kind for t in sess.turns], ["tool", "tool", "recall", "final"])
        self.assertIn(longctx.SESSION_FACT[0], sess.turns[1].user)
        self.assertFalse(sess.turns[0].ignore_eos)
        fixed = longctx.fit_session(_docs(), 30000, _small_cfg(turns={"count": 4, "tool_chars": 2000, "recall_at": 3,
                                                                       "ignore_eos": True}),
                                    _count_messages, _count_text)
        self.assertEqual([t.ignore_eos for t in fixed.turns], [True, True, False, False])
        self.assertEqual(sess.turns[2].expected, ("Ilse Marrow",))
        self.assertEqual(sess.turns[3].expected, ("6143", longctx.SESSION_FACT[2]))
        fill_text = "".join(m["content"] for m in sess.fill)
        for turn in sess.turns[:2]:
            first = turn.user.split("### FILE ")[1].split("\n")[0]
            self.assertNotIn(f"### FILE {first}\n", fill_text)  # turns read files the fill did not

    def test_fit_session_refuses_tiny_context(self):
        with self.assertRaises(longctx.ConfigError):
            longctx.fit_session(_docs(), 4000, _small_cfg(), _count_messages, _count_text)


class GradeTests(unittest.TestCase):
    def test_records(self):
        good = "\n".join(f"**{rid}: {e}**" if rid == 2 else f"{rid}. {e}" for rid, *_r, e in longctx.RECORDS)
        self.assertTrue(all(longctx.grade_records(good).values()))
        bad = good.replace("7319", "2846")
        graded = longctx.grade_records(bad)
        self.assertFalse(graded[1])
        self.assertEqual(sum(graded.values()), 7)

    def test_turns(self):
        final = longctx.Turn(4, "final", "q", 96, False, ("6143", "LARCH-5521-Q"))
        self.assertEqual(longctx.grade_turn(final, "1: 6143\n2: larch-5521-q"), [True, True])
        self.assertEqual(longctx.grade_turn(final, "1: 5521\n2: LARCH-5521-Q"), [False, True])
        recall = longctx.Turn(3, "recall", "q", 48, False, ("Ilse Marrow",))
        self.assertEqual(longctx.grade_turn(recall, "The owner is Ilse Marrow."), [True])
        self.assertEqual(longctx.grade_turn(longctx.Turn(1, "tool", "q", 8, True), "x"), [])


class StatsTests(unittest.TestCase):
    def test_response_stats(self):
        resp = {"usage": {"prompt_tokens": 1000},
                "timings": {"prompt_n": 40, "cache_n": 960, "prompt_ms": 400.0, "prompt_per_second": 100.0,
                            "predicted_n": 128, "predicted_ms": 2560.0, "draft_n": 10, "draft_n_accepted": 6}}
        st = longctx.response_stats(resp)
        self.assertEqual((st["prompt_tokens"], st["new_tokens"], st["cache_n"]), (1000, 40, 960))
        self.assertEqual(st["decode_tps"], 50.0)
        self.assertEqual((st["draft_n"], st["draft_n_accepted"]), (10, 6))
        # a server that counts the reused prefix in prompt_n
        resp["timings"]["prompt_n"] = 1000
        self.assertEqual(longctx.response_stats(resp)["new_tokens"], 40)

    def test_cache_miss(self):
        self.assertFalse(longctx.cache_miss({"new_tokens": 2500}, 470000))
        self.assertTrue(longctx.cache_miss({"new_tokens": 470000}, 470000))
        self.assertFalse(longctx.cache_miss({"new_tokens": 3000}, 0))


class WatchdogTests(unittest.TestCase):
    LOG = ("srv  update_slots: prompt processing progress, n_tokens = 8192, batch.n_tokens = 8192, progress = 0.017\n"
           "srv  update_slots: prompt processing progress, n_tokens = 204800, batch.n_tokens = 8192, "
           "progress = 0.435502\n")

    def test_last_progress(self):
        self.assertEqual(longctx.last_progress(self.LOG), (204800, 0.435502))
        self.assertIsNone(longctx.last_progress("nothing"))

    def test_fill_watchdog(self):
        cfg = longctx.merge_config()
        self.assertIsNone(longctx.fill_watchdog(30, 0.01, 1, 0, cfg))       # too early to project
        self.assertIsNone(longctx.fill_watchdog(120, 0.5, 2, 100, cfg))     # 240 s projected
        self.assertIn("projected", longctx.fill_watchdog(120, 0.1, 2, 0, cfg))
        self.assertIn("no prompt progress", longctx.fill_watchdog(300, 0.9, 250, 0, cfg))
        self.assertIn("spill", longctx.fill_watchdog(10, 0.1, 1, 2000, cfg))
        self.assertIn("over", longctx.fill_watchdog(601, None, 1, 0, cfg))


class VerdictTests(unittest.TestCase):
    def _result(self, decode=74.5, spill=12, prompt_s=1.2):
        turns = [{"index": 1, "kind": "tool", "decode_tps": decode, "prompt_s": prompt_s, "graded": []},
                 {"index": 2, "kind": "tool", "decode_tps": decode + 1, "prompt_s": 0.8, "graded": []},
                 {"index": 3, "kind": "recall", "decode_tps": 70.0, "prompt_s": 0.5, "graded": [True]},
                 {"index": 4, "kind": "final", "decode_tps": 70.0, "prompt_s": 0.5, "graded": [True, True]}]
        return {"fill": {"prompt_s": 137.1, "correct": 8}, "turns": turns,
                "memory": {"max_shared_growth_mib": spill}}

    def test_all_ok(self):
        checks = longctx.verdict(self._result(), longctx.merge_config())
        self.assertTrue(all(c["ok"] for c in checks), checks)

    def test_misses(self):
        cfg = longctx.merge_config()
        bad = {c["check"]: c for c in longctx.verdict(self._result(decode=30.0, spill=900, prompt_s=40), cfg)}
        self.assertFalse(bad["decode, median of tool turns (t/s)"]["ok"])
        self.assertFalse(bad["memory spill (MiB)"]["ok"])
        self.assertFalse(bad["slowest turn prompt (s)"]["ok"])
        empty = {c["check"]: c["ok"] for c in longctx.verdict({}, cfg)}
        self.assertFalse(empty["fill time (s)"])
        self.assertFalse(empty["recall answers"])
        self.assertTrue(empty["memory spill (MiB)"])  # not measured is not a failure


class MemwatchTests(unittest.TestCase):
    def test_csv_peaks_growth(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.csv"
            rows = ["t,adapter,dedicated_mb,shared_mb",
                    "10.0,luid_0x00000000_0x00010fca_phys_0,500,100",
                    "10.0,luid_0x00000000_0x00011234_phys_0,400,90",
                    "10.0,RAM_available,40000,0",
                    "20.0,luid_0x00000000_0x00010fca_phys_0,15000,200",
                    "20.0,luid_0x00000000_0x00011234_phys_0,14000,95",
                    "20.0,luid_0x00000000_0x0000abcd_phys_0,300,10",
                    "30.0,luid_0x00000000_0x00010fca_phys_0,15600,900",
                    "30.0,luid_0x00000000_0x00011234_phys_0,14100,96",
                    "30.0,luid_0x00000000_0x00010fca_ph"]  # torn last row
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            samples = memwatch.read_samples(path)
            self.assertEqual(len(samples), 8)
            cards = memwatch.card_adapters(samples)
            self.assertEqual([memwatch.short_name(c) for c in cards], ["10fca", "11234"])
            pk = memwatch.peaks(samples)
            self.assertEqual(pk[cards[0]], {"dedicated": 15600, "shared": 900})
            g = memwatch.growth(samples, 20.0)
            self.assertEqual(g[cards[0]], {"dedicated": 600, "shared": 700})
            self.assertEqual(memwatch.max_shared_growth(samples, 20.0), 700)
            mem = cli_longctx._memory(samples, 20.0, {"fill": (20.0, 30.0)})
            self.assertEqual(mem["max_shared_growth_mib"], 700)
            self.assertEqual(mem["cards"]["10fca"]["loaded_dedicated_mib"], 15000)
            self.assertEqual(mem["cards"]["10fca"]["fill_peak_shared_mib"], 900)
            self.assertEqual(mem["ram_available_min_mib"], 40000)
            self.assertEqual(mem["spill_mib"], 700)  # no card size known: all shared growth counts

    def test_spill_needs_a_full_card(self):
        # R176: a real spill (card at 15.6 GB of 16.2, shared +700) against pinned host memory (Qwen3.8 at 262K:
        # card at 13.9 GB, shared +1134 from the ROCm_Host buffer of its prompt graph)
        a, b = "luid_0x00000000_0x00010fca_phys_0", "luid_0x00000000_0x00012a83_phys_0"
        samples = [memwatch.Sample(10.0, a, 15000, 200), memwatch.Sample(10.0, b, 13498, 187),
                   memwatch.Sample(20.0, a, 15600, 900), memwatch.Sample(20.0, b, 13912, 1321)]
        self.assertEqual(memwatch.spill(samples, 10.0, None), {a: 700, b: 1134})
        self.assertEqual(memwatch.spill(samples, 10.0, 16191 - 1024), {a: 700, b: 0})
        self.assertEqual(memwatch.max_spill(samples, 10.0, 16191 - 1024), 700)
        mem = cli_longctx._memory(samples, 10.0, {}, 15167)
        self.assertEqual((mem["max_shared_growth_mib"], mem["spill_mib"], mem["full_card_mib"]), (1134, 700, 15167))
        self.assertEqual(mem["cards"]["12a83"]["spill_mib"], 0)
        cfg = longctx.merge_config()
        resolved = mock.Mock(plan={"gpus": [{"total_mib": 16191}, {"total_mib": 16304}]})
        self.assertEqual(cli_longctx._full_card_mib(resolved, cfg), 15167)
        self.assertIsNone(cli_longctx._full_card_mib(mock.Mock(plan=None), cfg))
        # below full, memory that moves from dedicated to shared still counts (a demotion, measured at 262K)
        samples += [memwatch.Sample(30.0, b, 13400, 1321), memwatch.Sample(31.0, b, 13400, 1833)]
        self.assertEqual(memwatch.demoted(samples, 10.0), {a: 0, b: 512})
        self.assertEqual(memwatch.spill(samples, 10.0, 15167), {a: 700, b: 512})


class GgufTests(unittest.TestCase):
    def test_context_length(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.gguf"
            _gguf(path)
            self.assertEqual(gguf_meta.context_length(path), ("qwen4exp", 1048576))
            meta = gguf_meta.read_metadata(path)
            self.assertEqual(meta["tokenizer.ggml.tokens"], ["a", "bc"])
            bad = Path(td) / "bad.gguf"
            bad.write_bytes(b"NOPE")
            with self.assertRaises(gguf_meta.GGUFError):
                gguf_meta.context_length(bad)


class CorpusGitTest(unittest.TestCase):
    def test_pinned_commit_reads_files(self):
        commit = longctx.DEFAULTS["corpus"]["commit"]
        probe = subprocess.run(["git", "cat-file", "-e", commit], cwd=str(paths.ROOT), capture_output=True)
        if probe.returncode != 0:
            self.skipTest("pinned corpus commit not in this clone")
        docs = longctx.git_corpus(commit, ["configs/lab"], [".json", ".md"], 65536)
        self.assertTrue(docs)
        self.assertTrue(all(d.path.startswith("configs/lab/") for d in docs))
        self.assertTrue(all("\r" not in d.text for d in docs))
        again = longctx.git_corpus(commit, ["configs/lab"], [".json", ".md"], 65536)
        self.assertEqual([d.path for d in docs], [d.path for d in again])


def _ns(lane: str, **kw) -> argparse.Namespace:
    base = dict(lane=lane, ctx=None, turns=None, config=[], devices=None, sets=[], adds=[], envs=[], plan_file=None,
                tag="", port=0, ignore_events=False, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


class LongctxLaneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = jsonio.read_json(DATA)

    def test_longctx_lanes(self):
        for lane_id, backend in (("longctx-q4", "build-vulkan"), ("longctx-q4-rocm", "build-rocm")):
            cfg = lanes.load_lane(lane_id)
            self.assertTrue(cfg.get("description"))
            resolved = lanes.resolve_lane(cfg, lanes.Overrides(), self.fixture)
            self.assertEqual(argv.duplicates(resolved.argv), [], lane_id)
            self.assertEqual(resolved.argv.count("-m"), 1)
            self.assertIn(backend, resolved.binary)
            self.assertEqual(cfg["plan"]["serve"]["ctx"], 486400)
            self.assertEqual(longctx.merge_config(cfg["longctx"])["thresholds"]["fill_s"], 300)

    def test_dry_run_and_ctx_max(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.gguf"
            _gguf(model, n_ctx=262144)
            plan = dict(self.fixture)
            plan["model"] = str(model)
            plan["args"] = [a if a != self.fixture.get("model") else str(model) for a in self.fixture["args"]]
            plan_file = Path(td) / "plan.json"
            jsonio.write_json(plan_file, plan)
            for extra, want in (({}, None), ({"ctx": "max"}, "262144"), ({"ctx": "200000"}, "200000")):
                args = _ns("longctx-q4", plan_file=str(plan_file), dry_run=True, **extra)
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                        mock.patch.object(cli_longctx.procs, "preflight", return_value=[]):
                    rc = cli_longctx._cmd_longctx(args)
                self.assertEqual(rc, 0, err.getvalue())
                data = json.loads(out.getvalue())
                self.assertEqual(data["ctx"]["model_max"], 262144)
                self.assertEqual(data["ctx"]["arch"], "qwen4exp")
                if want:
                    self.assertEqual(argv.get(argv.parse(data["argv"]), "-c"), want)
            args = _ns("longctx-q4", plan_file=str(plan_file), dry_run=True, config=["turns.count=1"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli_longctx._cmd_longctx(args), 2)
            # the bench is built on an f8 cache: another cache type is refused unless kv=any
            for config, rc_want in (([], 2), (["kv=any"], 0), (["kv=f16"], 0)):
                args = _ns("longctx-q4", plan_file=str(plan_file), dry_run=True, sets=["-ctk=f16", "-ctv=f16"],
                           config=config)
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                        mock.patch.object(cli_longctx.procs, "preflight", return_value=[]):
                    self.assertEqual(cli_longctx._cmd_longctx(args), rc_want, (config, err.getvalue()))
                if rc_want == 0:
                    self.assertEqual(json.loads(out.getvalue())["ctx"]["kv"], {"k": "f16", "v": "f16"})
                else:
                    self.assertIn("expects f8_e4m3", err.getvalue())


FAKE_SERVER = r'''"""Fake llama-server for longctx tests: /health, /props, /apply-template, /tokenize, chat completions."""
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else default
    return default

port = int(arg("--port", "18100"))
ctx = int(arg("-c", "30000"))
print("llama_context: n_ctx = %d" % ctx, flush=True)
STEP = float(os.environ.get("FAKE_LC_STEP", "0.02"))
FRACTIONS = [float(x) for x in os.environ.get("FAKE_LC_FRACTIONS", "0.25,0.5,0.75,1.0").split(",")]
MISS_AT = int(os.environ.get("FAKE_LC_MISS_AT", "0") or "0")
STATE = {"prev": "", "turn": -1}

def render(messages):
    return "".join("<|%s|>\n%s\n" % (m["role"], m["content"]) for m in messages) + "<|assistant|>\n"

def ntok(text):
    return len(text) // 4 + 1

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send(200, {"status": "ok"})
        elif self.path == "/props":
            self.send(200, {"default_generation_settings": {"n_ctx": ctx}})
        else:
            self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
        if self.path == "/apply-template":
            self.send(200, {"prompt": render(body["messages"])})
            return
        if self.path == "/tokenize":
            self.send(200, {"tokens": list(range(ntok(body["content"])))})
            return
        rendered = render(body["messages"])
        total = ntok(rendered)
        if total > ctx:
            self.send(400, {"error": "context exceeded"})
            return
        STATE["turn"] += 1
        common = 0
        prev = STATE["prev"]
        lim = min(len(prev), len(rendered))
        while common < lim and prev[common] == rendered[common]:
            common += 1
        cache_n = 0 if (MISS_AT and STATE["turn"] == MISS_AT) else common // 4
        prompt_n = max(1, total - cache_n)
        if prompt_n > 4000:
            for f in FRACTIONS:
                print("srv  update_slots: id  0 | task 0 | prompt processing progress, n_tokens = %d, "
                      "batch.n_tokens = 8192, progress = %f" % (int(total * f), f), flush=True)
                time.sleep(STEP)
        last = body["messages"][-1]["content"]
        if "Questions about the RECORD" in last:
            content = json.loads(os.environ["FAKE_LC_FILL"])
        elif "Quick question" in last:
            content = "Ilse Marrow"
        elif "Two questions" in last:
            content = "1: 6143\n2: LARCH-5521-Q"
        else:
            content = "It adds numbers."
        mt = int(body.get("max_tokens") or 16)
        pred = mt if body.get("ignore_eos") else min(mt, 8)
        STATE["prev"] = rendered + content
        self.send(200, {"choices": [{"message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": total, "completion_tokens": pred},
                        "timings": {"prompt_n": prompt_n, "cache_n": cache_n, "prompt_ms": prompt_n * 0.01,
                                    "prompt_per_second": 100000.0, "predicted_n": pred,
                                    "predicted_ms": pred * 20.0}})

def _stop(signum, frame):
    raise SystemExit(0)

for _name in ("SIGBREAK", "SIGTERM"):
    _sig = getattr(signal, _name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _stop)
        except (OSError, ValueError):
            pass

httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
try:
    httpd.serve_forever(poll_interval=0.05)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    httpd.server_close()
'''


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.server = self.tmp / "fake_server.py"
        self.server.write_text(FAKE_SERVER, encoding="utf-8")
        self.model = self.tmp / "m.gguf"
        _gguf(self.model, n_ctx=40000)
        self.lanes_dir = self.tmp / "lanes"
        self.lanes_dir.mkdir()
        self.runs = self.tmp / "runs"
        answers = "\n".join(f"{rid}: {e}" for rid, *_r, e in longctx.RECORDS)
        self.env = {"FAKE_LC_FILL": json.dumps(answers)}
        for p in (mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(self.tmp / "runs.sqlite")}),
                  mock.patch.object(sysinfo, "git_state", return_value={"commit": "a" * 40, "dirty": False}),
                  mock.patch.object(sysinfo, "system_events", return_value=[]),
                  mock.patch.object(sysinfo, "sensors_before_run", return_value={"available": False}),
                  mock.patch.object(lanes, "LANES_DIR", self.lanes_dir),
                  mock.patch.object(cli_longctx, "RUNS_DIR", self.runs),
                  mock.patch.object(cli_longctx, "POLL_S", 0.05),
                  mock.patch.object(memwatch.MemWatch, "start", return_value=False)):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self._td.cleanup()

    def _lane(self, env: dict[str, str]) -> None:
        jsonio.write_json(self.lanes_dir / "fake-lc.json", {
            "lane": "fake-lc", "description": "fake", "binary": str(self.server),
            "plan": {"model": str(self.model), "args": ["-c", "30000", "-ctk", "f8_e4m3", "-ctv", "f8_e4m3"],
                     "env": {**self.env, **env}},
            "longctx": {"turns": {"count": 4, "tool_chars": 2000, "recall_at": 3}},
        })

    def _run(self, *config: str):
        resolved, cfg, facts = cli_longctx.resolve(_ns("fake-lc", config=list(config)))
        return cli_longctx.run_session(resolved, cfg, facts, docs=_docs(), echo=lambda _s: None)

    def test_ok_session(self):
        self._lane({})
        result = self._run()
        self.assertEqual(result["status"], "ok", result.get("error"))
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["ctx"]["model_max"], 40000)
        self.assertEqual(result["ctx"]["slot_ctx"], 30000)
        self.assertEqual(result["ctx"]["kv"], {"k": "f8_e4m3", "v": "f8_e4m3"})
        self.assertEqual(result["ctx"]["spec_type"], "none")
        self.assertEqual(result["fill"]["correct"], 8)
        self.assertEqual([t["kind"] for t in result["turns"]], ["tool", "tool", "recall", "final"])
        self.assertEqual(result["turns"][3]["graded"], [True, True])
        self.assertFalse(any(t["cache_miss"] for t in result["turns"]))
        self.assertLess(max(t["new_tokens"] for t in result["turns"]), 1500)
        self.assertTrue(result["server_stop"]["graceful"])
        run_dir = Path(result["run_dir"])
        self.assertTrue((run_dir / "summary.md").is_file())
        self.assertIn("| fill time (s) | yes |", (run_dir / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(jsonio.read_json(run_dir / "result.json")["status"], "ok")
        with record.open_db(self.tmp / "runs.sqlite") as db:
            rows = db.runs(kind="longctx", limit=0)
        self.assertEqual([r["status"] for r in rows], ["ok"])

    def test_dump_tokens(self):
        self._lane({})
        resolved, cfg, facts = cli_longctx.resolve(_ns("fake-lc"))
        result = cli_longctx.run_session(resolved, cfg, facts, docs=_docs(), echo=lambda _s: None, dump_tokens=True)
        self.assertEqual(result["status"], "ok", result.get("error"))
        dump = jsonio.read_json(Path(result["run_dir"]) / "tokens.json")
        self.assertGreater(len(dump["conv"]), dump["fill_tokens"])
        self.assertEqual([t["index"] for t in dump["turns"]], [1, 2, 3, 4])
        self.assertTrue(all(t["answer"] is not None for t in result["turns"]))

    def test_cache_miss_stops_session(self):
        self._lane({"FAKE_LC_MISS_AT": "2"})
        result = self._run()
        self.assertEqual(result["status"], "failed")
        self.assertIn("prompt cache not reused at turn 2", result["error"])
        self.assertEqual(len(result["turns"]), 2)

    def test_watchdog_stops_slow_fill(self):
        self._lane({"FAKE_LC_STEP": "3", "FAKE_LC_FRACTIONS": "0.01,0.02,0.03,0.04,0.05"})
        result = self._run("thresholds.fill_s=1", "watchdog.min_elapsed_s=0.5", "watchdog.fill_abort_factor=1")
        self.assertEqual(result["status"], "failed", result.get("error"))
        self.assertIn("watchdog", result["error"])
        self.assertEqual(result["turns"], [])
        self.assertLess(result["wall_s"], 60)


if __name__ == "__main__":
    unittest.main()
