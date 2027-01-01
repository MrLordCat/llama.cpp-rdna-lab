"""`lab agent` tests: session building, tools, grading, watchdog, metrics, verdict, memwatch CSV, GGUF metadata, and a
fake llama-server that calls the tools itself (no GPU, no model, no git needed except the optional corpus test)."""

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
    agent, argv, cli_agent, client, gguf_meta, jsonio, lanes, memwatch, paths, record, sysinfo,
)

DATA = _LAB_DIR / "tests" / "data" / "serve_q4.json"


def _doc(i: int, size: int) -> agent.FileDoc:
    lines = [f"int counter_item_{i} = 0;"]
    k = 0
    while sum(len(x) + 1 for x in lines) < size:
        # three more uses of the counter near the top, so that the file has an identifier worth a rename
        lines.append(f"int value_{i}_{k}(int x) {{ return x + {'counter_item_%d' % i if k < 3 else k}; }}")
        k += 1
    return agent.FileDoc(f"src/file{i:03d}.cpp", "\n".join(lines) + "\n")


def _docs(n: int = 60) -> list[agent.FileDoc]:
    out = [_doc(i, 3000 if i % 2 else 8200) for i in range(n)]
    out.insert(n - 20, _doc(900, 36000))
    return out


def _count_text(text: str) -> int:
    return len(text) // 4 + 1


def _count_messages(messages: list[dict]) -> int:
    return sum(len(json.dumps(m)) + 12 for m in messages) // 4 + 1


# quick with a short fill, and a main size that a test can afford
SMALL = {"sizes": {"quick": {"fill_tokens": 6000, "idle_s": 0.0},
                   "medium": {"ctx": 60000, "fill_tokens": 12000, "idle_s": 0.0}, "max": {"ctx": 40000}},
         "cancel_after_s": 0.1, "long_answer_tokens": 256}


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
    def test_merge(self):
        cfg = agent.merge_config({"thresholds": {"fill_tps": 700}}, {"sizes": {"max": {"ctx": "max"}}})
        self.assertEqual(cfg["thresholds"]["fill_tps"], 700)
        self.assertEqual(cfg["thresholds"]["decode_tps"], 40.0)
        self.assertEqual(agent.DEFAULTS["sizes"]["max"]["ctx"], 486400)  # not mutated
        # quick loads the plan of the largest context
        self.assertEqual(agent.size_config(cfg, "quick")["ctx"], "max")
        self.assertEqual(agent.size_config(cfg, "medium")["ctx"], 131072)

    def test_reasoning_limit(self):
        self.assertEqual(agent.reasoning_limit(agent.merge_config({"reasoning_tokens": 800})), 800)
        self.assertEqual(agent.reasoning_limit(agent.merge_config({"reasoning_tokens": 800, "reasoning_limit": 0})), 0)
        self.assertEqual(agent.reasoning_limit(agent.merge_config({"reasoning_tokens": 800, "reasoning_limit": 8192})), 8192)

    def test_refusals(self):
        for bad in ({"nope": 1}, {"sizes": {"nope": {}}}, {"sizes": 3}, {"sizes": {"max": {"ctx": -5}}},
                    {"sizes": {"max": {"ctx": None}}}, {"sizes": {"max": {"ctx": "huge"}}},
                    {"sizes": {"medium": {"ctx": True}}}, {"kv": ""}):
            with self.assertRaises(agent.ConfigError, msg=bad):
                agent.merge_config(bad)
        with self.assertRaises(agent.ConfigError):
            agent.size_config(agent.merge_config(), "huge")

    def test_parse_overrides(self):
        got = agent.parse_overrides(["thresholds.fill_tps=240", "corpus.commit=abc", "sizes.quick.idle_s=1"])
        self.assertEqual(got, {"thresholds": {"fill_tps": 240}, "corpus": {"commit": "abc"},
                               "sizes": {"quick": {"idle_s": 1}}})
        with self.assertRaises(agent.ConfigError):
            agent.parse_overrides(["novalue"])


class SamplingTests(unittest.TestCase):
    def _payload(self, **kw) -> dict:
        response = mock.MagicMock()
        response.__enter__.return_value = [b"data: [DONE]\n"]
        with mock.patch("labkit.client.urllib.request.urlopen", return_value=response) as urlopen:
            client.stream_chat("127.0.0.1", 1, [{"role": "user", "content": "x"}], max_tokens=1, **kw)
        return json.loads(urlopen.call_args.args[0].data)

    def test_fields_of_a_request(self):
        plain = self._payload()
        self.assertEqual(plain["temperature"], 0.0)
        self.assertFalse({"top_p", "top_k", "min_p"} & set(plain))
        got = self._payload(temperature=1.0, sampling={"top_p": 0.95, "top_k": None, "min_p": 0.0})
        self.assertEqual((got["temperature"], got["top_p"], got["min_p"]), (1.0, 0.95, 0.0))  # 0 is a value
        self.assertNotIn("top_k", got)
        self.assertNotIn("temperature", self._payload(temperature=None))


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.box = agent.ToolBox([agent.FileDoc("a/x.cpp", "one\ntwo\nthree\n"), agent.FileDoc("a/b/y.cpp", "two\n")])

    def test_run(self):
        self.assertEqual(self.box.run("read_file", {"path": "a/x.cpp", "offset": 2, "limit": 1}), "two")
        self.assertEqual(self.box.run("read_file", {"path": "a/x.cpp", "offset": "2", "limit": "2"}), "two\nthree")
        self.assertIn("no such file", self.box.run("read_file", {"path": "nope"}))
        self.assertEqual(self.box.run("search", {"pattern": "two"}), "a/x.cpp:2: two\na/b/y.cpp:1: two")
        self.assertEqual(self.box.run("search", {"pattern": "zzz"}), "no matches")
        self.assertEqual(self.box.run("list_dir", {"path": "a"}), "b\nx.cpp")
        self.assertIn("Wrote 2 lines", self.box.run("write_file", {"path": "n.txt", "content": "p\nq"}))
        self.assertEqual(self.box.files["n.txt"], "p\nq")
        self.assertIn("not available", self.box.run("run_command", {"command": "ls"}))
        self.assertIn("not a JSON object", self.box.run("read_file", None))

    def test_grade_call(self):
        want = agent.Call("read_file", {"path": "a", "offset": 1, "limit": 5})
        self.assertIsNone(agent.grade_call(want, "read_file", {"path": "a", "limit": "5"}))  # offset 1 is the default
        self.assertIn("called search", agent.grade_call(want, "search", {"pattern": "a"}))
        self.assertIn("limit is", agent.grade_call(want, "read_file", {"path": "a", "offset": 1, "limit": 6}))
        self.assertIn("not a JSON object", agent.grade_call(want, "read_file", None))
        text = "\n".join(f"line {i}" for i in range(100))
        write = agent.Call("write_file", {"path": "a"}, text)
        self.assertIsNone(agent.grade_call(write, "write_file", {"path": "a", "content": text + "\n"}))
        self.assertIn("matches the expected file by",
                      agent.grade_call(write, "write_file", {"path": "a", "content": text[: len(text) // 2]}))


class SessionTests(unittest.TestCase):
    def test_select_paths(self):
        listing = ["src/b.cpp", "src/a.CPP", "src/build/x.cpp", "docs/z.md", "src/img.png", "ggml/src/x.c",
                   "ggml/src/ggml-cuda/k.cu"]
        got = agent.select_paths(listing, ["ggml/src/ggml-cuda", "src", "ggml/src", "docs"], [".cpp", ".cu", ".c", ".md"])
        self.assertEqual(got, ["ggml/src/ggml-cuda/k.cu", "src/a.CPP", "src/b.cpp", "ggml/src/x.c", "docs/z.md"])

    def test_take_files_cuts_last(self):
        files, nxt = agent.take_files(_docs(10), 0, 9000)
        total = sum(len(d.text) for d in files)
        self.assertLessEqual(total, 9000)
        self.assertGreater(total, 8900)
        self.assertEqual(nxt, len(files))

    def test_fill_records_and_calls(self):
        messages, nxt = agent.build_fill(_docs(), 120000)
        self.assertEqual([m["role"] for m in messages[:2]], ["system", "user"])
        self.assertIn("Questions about the RECORD", messages[-1]["content"])
        body = messages[2:-2]
        self.assertEqual([m["role"] for m in body[::2]], ["assistant"] * (len(body) // 2))
        for call, reply in zip(body[::2], body[1::2]):
            self.assertEqual(call["tool_calls"][0]["id"], reply["tool_call_id"])
        text = "\n".join(m["content"] for m in body[1::2])
        positions = []
        for rid, _d, sealed, decoy, _q, _e in agent.RECORDS:
            self.assertEqual(text.count(f"RECORD {rid} (sealed, final): {sealed}."), 1)
            self.assertEqual(text.count(f"RECORD {rid} (draft, rejected): {decoy}."), 1)
            positions.append(text.index(f"RECORD {rid} (sealed"))
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[0], len(text) * 0.05)
        self.assertGreater(positions[-1], len(text) * 0.9)
        self.assertEqual(nxt, len(body) // 2)

    def test_plan_work_fact_survives_the_clear(self):
        cfg = agent.merge_config(SMALL)
        for size in ("quick", "medium"):
            work = agent.plan_work(_docs(), size, cfg, _count_text)
            results = []
            for step in work.steps:
                if step.kind == "clear":
                    break
                for call in step.task.calls if step.task else ():
                    results.append(work.toolbox.run(call.name, call.args) if call.content is None else "written")
            after = [work.toolbox.run(c.name, c.args) for s in work.steps for c in (s.task.calls if s.task else ())
                     if c.content is None]
            self.assertFalse(any(agent.SESSION_FACT[0] in r for r in results[: agent.CLEARED_RESULTS]), size)
            self.assertEqual(sum(agent.SESSION_FACT[0] in r for r in after), 1, size)

    def test_fact_is_a_comment_of_the_file(self):
        for path, below, want in (("a/b.cpp", "    return x;", "    // "), ("a/b.py", "\treturn x", "\t# "), ("a/b.h", "", "// ")):
            lines = ["first", below, "last"]
            agent.insert_fact(path, lines, 1)
            self.assertEqual(lines, ["first", want + agent.SESSION_FACT[0], below, "last"])

    def test_plan_work_tasks(self):
        work = agent.plan_work(_docs(), "medium", agent.merge_config(SMALL), _count_text)
        tasks = {s.task.name: s.task for s in work.steps if s.task}
        self.assertEqual([c.name for c in tasks["edit"].calls], ["read_file", "write_file"])
        self.assertIn("_v2", tasks["edit"].calls[1].content)
        for tokens in (400, 2000, 8000):
            self.assertAlmostEqual(tasks[f"read {tokens}"].tokens, tokens, delta=tokens * 0.1 + 60)
        self.assertEqual(tasks["recall"].expected, ("Ilse Marrow",))
        self.assertEqual(tasks["final recall"].expected, ("6143", agent.SESSION_FACT[2]))
        kinds = [s.kind for s in work.steps if s.kind != "task"]
        self.assertEqual(kinds, ["side", "cancel", "clear", "idle"])

    def test_fit_session(self):
        cfg = agent.merge_config(SMALL)
        docs = _docs(100)
        sess = agent.fit_session(docs, 40000, "quick", cfg, _count_messages, _count_text)
        self.assertLessEqual(sess.fill_tokens, 6000)
        self.assertGreater(sess.fill_tokens, 5500)
        cfg["sizes"]["medium"]["fill_tokens"] = None  # as much as fits
        sess = agent.fit_session(docs, 60000, "medium", cfg, _count_messages, _count_text)
        self.assertLessEqual(sess.need_tokens, 60000)
        self.assertGreater(sess.need_tokens, 58000)
        read = {json.loads(m["tool_calls"][0]["function"]["arguments"])["path"] for m in sess.fill if m.get("tool_calls")}
        asked = {c.args["path"] for s in sess.work.steps if s.task for c in s.task.calls if "path" in c.args}
        self.assertFalse(read & asked)  # the work reads files that the fill did not

    def test_refusals(self):
        cfg = agent.merge_config(SMALL)
        with self.assertRaises(agent.ConfigError):
            agent.fit_session(_docs(), 9000, "quick", cfg, _count_messages, _count_text)  # no room
        with self.assertRaises(agent.ConfigError):
            agent.fit_session(_docs(), 400000, "max", cfg, _count_messages, _count_text)  # not enough text


class GradeTests(unittest.TestCase):
    def test_records(self):
        good = "\n".join(f"**{rid}: {e}**" if rid == 2 else f"{rid}. {e}" for rid, *_r, e in agent.RECORDS)
        self.assertTrue(all(agent.grade_records(good).values()))
        graded = agent.grade_records(good.replace("7319", "2846"))
        self.assertFalse(graded[1])
        self.assertEqual(sum(graded.values()), 7)

    def test_recall(self):
        final = agent.Task("final recall", "final", "q", 96, (), ("6143", "ZQ_FAST_LANE"))
        self.assertEqual(agent.grade_recall(final, "1: 6143\n2: zq_fast_lane"), [True, True])
        self.assertEqual(agent.grade_recall(final, "1: 5521\n2: ZQ_FAST_LANE"), [False, True])
        mid = agent.Task("recall", "recall", "q", 48, (), ("Ilse Marrow",))
        self.assertEqual(agent.grade_recall(mid, "The owner is Ilse Marrow."), [True])
        self.assertEqual(agent.grade_recall(agent.Task("read", "read", "q", 8), "x"), [])


class RowTests(unittest.TestCase):
    RESP = {"usage": {"prompt_tokens": 1000}, "ttft_s": 0.65, "wall_s": 3.2, "first_s": {"text": 0.65}, "max_gap_s": 0.03,
            "timings": {"prompt_n": 40, "cache_n": 960, "prompt_ms": 400.0, "predicted_n": 128, "predicted_ms": 2560.0,
                        "draft_n": 10, "draft_n_accepted": 6}}

    def test_row(self):
        row = agent.request_row(self.RESP, 970)
        self.assertEqual((row["prompt_tokens"], row["new_tokens"], row["cache_n"]), (1000, 40, 960))
        self.assertEqual((row["expected_new"], row["reread"]), (30, 10))
        self.assertEqual((row["decode_tps"], row["outside_s"]), (50.0, 0.25))
        self.assertEqual((row["draft_n"], row["draft_n_accepted"]), (10, 6))

    def test_prompt_n_with_the_cached_prefix(self):
        resp = {**self.RESP, "timings": {**self.RESP["timings"], "prompt_n": 1000}}
        self.assertEqual(agent.request_row(resp, 970)["new_tokens"], 40)

    def test_cancelled(self):
        row = agent.request_row({"ttft_s": 0.2, "wall_s": 1.2, "timings": {}, "usage": {}}, None)
        self.assertIsNone(row["reread"])
        self.assertIsNone(row["outside_s"])


class WatchdogTests(unittest.TestCase):
    LOG = ("srv  update_slots: prompt processing progress, n_tokens = 8192, batch.n_tokens = 8192, progress = 0.017\n"
           "srv  update_slots: prompt processing progress, n_tokens = 204800, batch.n_tokens = 8192, "
           "progress = 0.435502\n")

    def test_last_progress(self):
        self.assertEqual(agent.last_progress(self.LOG), (204800, 0.435502))
        self.assertIsNone(agent.last_progress("nothing"))

    def test_grown_buffers(self):
        line = "~llama_context:      ROCm0 compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n"
        self.assertEqual(agent.grown_buffers(line % (448.0, 416.0) + line % (100.0, 200.0)), ["ROCm0 416 -> 448 MiB"])
        self.assertEqual(agent.grown_buffers(line % (43.0, 40.0)), ["ROCm0 40 -> 43 MiB"])
        host = line.replace("ROCm0", "ROCm_Host")
        self.assertEqual(agent.grown_buffers(host % (42.5915, 40.0860)), [])
        self.assertEqual(agent.grown_buffers(host % (170.1827, 160.1719)), [])  # R192: a batch of 4096
        self.assertEqual(agent.grown_buffers(host % (175.0, 160.0)), ["ROCm_Host 160 -> 175 MiB"])
        self.assertEqual(agent.grown_buffers(host % (763.0, 552.0)), ["ROCm_Host 552 -> 763 MiB"])

    def test_weights_check(self):
        log = "weights check: reading 15.1 GiB of the model\nx weights check: 15.1 GiB in 0.2 s, no damage\n"
        self.assertEqual(agent.weights_check(log), "15.1 GiB in 0.2 s, no damage")
        self.assertIsNone(agent.weights_check("load_tensors: done"))

    def test_fill_watchdog(self):
        cfg = agent.merge_config()
        limit = agent.fill_limit_s(450000, cfg)
        self.assertEqual(limit, 600.0)
        self.assertEqual(agent.fill_limit_s(1000, cfg), 60.0)
        self.assertIsNone(agent.fill_watchdog(30, 0.01, 1, 0, limit, cfg))       # too early to project
        self.assertIsNone(agent.fill_watchdog(120, 0.5, 2, 100, limit, cfg))     # 240 s projected
        self.assertIn("projected", agent.fill_watchdog(120, 0.1, 2, 0, limit, cfg))
        self.assertIn("no prompt progress", agent.fill_watchdog(300, 0.9, 250, 0, limit, cfg))
        self.assertIn("spill", agent.fill_watchdog(10, 0.1, 1, 2000, limit, cfg))
        self.assertIn("over", agent.fill_watchdog(601, None, 1, 0, limit, cfg))


def _row(index, task, kind, role, ttft, new=50, again=1, tps=70.0, after=None, graded=None, n=64):
    row = {"index": index, "task": task, "task_kind": kind, "role": role, "after": after, "ttft_s": ttft,
           "wall_s": ttft + 1.0, "outside_s": 0.1, "max_gap_s": 0.05, "new_tokens": new, "expected_new": new - again,
           "reread": again, "decode_tps": tps, "predicted_n": n}
    if graded is not None:
        row["graded"] = graded
    return row


class VerdictTests(unittest.TestCase):
    def _result(self, **over):
        rows = [_row(1, "read 400", "read", "call", 0.5), _row(2, "read 400", "read", "answer", 0.4, new=420),
                _row(3, "title", "side", "side", 0.9), _row(4, "read 700", "read", "call", 0.6, after="cancel"),
                _row(5, "read 700", "read", "answer", 1.0, new=720, tps=74.0),
                _row(6, "long answer", "long", "answer", 0.3, tps=60.0, n=1024),
                _row(7, "final recall", "final", "answer", 0.3, graded=[True, True], n=20)]
        tools = [{"request": r, "task": rows[r - 1]["task"], "name": "read_file", "run_s": 0.001, "problem": None}
                 for r in (1, 4)]
        out = {"size": "max", "fill": {"prompt_tokens": 460000, "ttft_s": 130.0, "prompt_tps": 3500.0, "correct": 8},
               "requests": rows, "tools": tools, "memory": {"spill_mib": 12}, "grown_buffers": []}
        out.update(over)
        return out

    @staticmethod
    def _bad(result, cfg=None):
        return {c["check"]: c["value"] for c in agent.verdict(result, cfg or agent.merge_config()) if c["ok"] is False}

    def test_metrics(self):
        m = agent.metrics(self._result())
        self.assertEqual((m["fill_s"], m["fill_tps"], m["requests"]), (130.0, 3500.0, 7))
        self.assertEqual((m["first_word_median_s"], m["first_word_worst_s"]), (0.45, 1.0))
        self.assertEqual(m["first_word_worst_at"], "read 700, 720 new tokens")
        self.assertAlmostEqual(m["tool_round_median_s"], 2.251, places=2)  # (1.5 + 0.4, 1.6 + 1.0) and the tool
        self.assertEqual((m["decode_short_tps"], m["decode_long_tps"]), (72.0, 60.0))
        self.assertEqual((m["tools_ok"], m["tools"]), (2, 2))

    def test_all_ok(self):
        self.assertEqual(self._bad(self._result()), {})

    def test_misses(self):
        r = self._result(memory={"spill_mib": 900}, grown_buffers=["ROCm0 416 -> 448 MiB"])
        r["fill"]["correct"], r["fill"]["prompt_tps"] = 7, 900.0
        r["requests"][1]["ttft_s"] = 10.0
        r["requests"][4]["reread"] = 460000
        r["requests"][5]["decode_tps"] = 30.0
        r["requests"][6]["graded"] = [True, False]
        r["tools"][0]["problem"] = "called search, not read_file"
        bad = self._bad(r)
        self.assertEqual(sorted(bad), ["compute buffers stay in their reserve", "first read (t/s)",
                                       "first word of every turn", "memory spill (MiB)", "prompt cache (tokens read again)",
                                       "recall answers", "records answered", "tool calls", "writing, long answer (t/s)"])
        self.assertIn("read 400 10.0 s", bad["first word of every turn"])
        self.assertIn("read 700 460000", bad["prompt cache (tokens read again)"])

    def test_a_checkpoint_rollback_is_allowed_after_a_cancel(self):
        r = self._result()
        r["requests"][3]["reread"] = 8000   # after a cancel: up to one checkpoint interval
        self.assertEqual(self._bad(r), {})
        r["requests"][4]["reread"] = 8000   # a plain turn
        self.assertIn("prompt cache (tokens read again)", self._bad(r))

    def test_nothing_measured(self):
        bad = self._bad({})
        self.assertIn("first read (t/s)", bad)
        self.assertIn("recall answers", bad)
        self.assertIn("tool calls", bad)
        self.assertNotIn("memory spill (MiB)", bad)                    # not measured is not a failure
        self.assertNotIn("compute buffers stay in their reserve", bad)
        self.assertNotIn("first read (t/s)", self._bad({"size": "quick"}))  # a short fill is mostly warm-up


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
            mem = cli_agent._memory(samples, 20.0, {"fill": (20.0, 30.0)})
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
        # R221: what the server has pinned itself since the load is no spill
        self.assertEqual(memwatch.spill(samples, 10.0, None, pinned=600), {a: 100, b: 534})
        self.assertEqual(memwatch.max_spill(samples, 10.0, 16191 - 1024, 1000), 0)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            self.assertEqual(memwatch.pinned_mib(log), 0)
            log.write_text("x: pinned since the load: 276 MiB\ny\nx: pinned since the load: 496 MiB\n", encoding="utf-8")
            self.assertEqual(memwatch.pinned_mib(log), 496)
        mem = cli_agent._memory(samples, 10.0, {}, 15167)
        self.assertEqual((mem["max_shared_growth_mib"], mem["spill_mib"], mem["full_card_mib"]), (1134, 700, 15167))
        self.assertEqual(mem["cards"]["12a83"]["spill_mib"], 0)
        cfg = agent.merge_config()
        resolved = mock.Mock(plan={"gpus": [{"total_mib": 16191}, {"total_mib": 16304}]})
        self.assertEqual(cli_agent._full_card_mib(resolved, cfg), 15167)
        self.assertIsNone(cli_agent._full_card_mib(mock.Mock(plan=None), cfg))
        # below full, memory that moves from dedicated to shared still counts (a demotion, measured at 262K)
        samples += [memwatch.Sample(30.0, b, 13400, 1321), memwatch.Sample(31.0, b, 13400, 1833)]
        self.assertEqual(memwatch.demoted(samples, 10.0), {a: 0, b: 512})
        self.assertEqual(memwatch.spill(samples, 10.0, 15167), {a: 700, b: 512})

    def test_memwatch_reference_is_a_sample_after_ready(self):
        # the last sample before "ready" can miss the compute buffers: 12 MiB shared instead of 141, so a run with the
        # same memory use reported 631 MiB of spill instead of 502
        a = "luid_0x00000000_0x00010fca_phys_0"
        with tempfile.TemporaryDirectory() as tmp:
            mw = memwatch.MemWatch(Path(tmp) / "memwatch.csv")
            mw.out.write_text("t,adapter,dedicated_mb,shared_mb\n"
                              f"100.0,{a},11450,12\n102.0,{a},15143,141\n104.0,{a},15280,212\n", encoding="utf-8")
            t = mw.wait_after(101.0, timeout=1.0)
            self.assertEqual(t, 102.0)
            self.assertEqual(memwatch.growth(mw.samples(), t)[a]["shared"], 71)
            self.assertEqual(mw.wait_after(200.0, timeout=0.3), 200.0)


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
        commit = agent.DEFAULTS["corpus"]["commit"]
        probe = subprocess.run(["git", "cat-file", "-e", commit], cwd=str(paths.ROOT), capture_output=True)
        if probe.returncode != 0:
            self.skipTest("pinned corpus commit not in this clone")
        docs = agent.git_corpus(commit, ["configs/lab"], [".json", ".md"], 65536)
        self.assertTrue(docs)
        self.assertTrue(all(d.path.startswith("configs/lab/") for d in docs))
        self.assertTrue(all("\r" not in d.text for d in docs))
        again = agent.git_corpus(commit, ["configs/lab"], [".json", ".md"], 65536)
        self.assertEqual([d.path for d in docs], [d.path for d in again])


def _ns(lane: str, **kw) -> argparse.Namespace:
    base = dict(lane=lane, size="quick", ctx=None, config=[], devices=None, sets=[], adds=[], envs=[], plan_file=None,
                tag="", port=0, ignore_events=False, dump_tokens=False, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


class AgentLaneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = jsonio.read_json(DATA)

    def test_agent_lanes(self):
        for lane_id, backend in (("agent-q4-vulkan", "build-vulkan"), ("agent-q4-rocm", "build-rocm"),
                                 ("agent-qwen38-rocm", "build-rocm"), ("agent-nemochonk-rocm", "build-rocm"),
                                 ("agent-q4-mtp-rocm", "build-rocm"), ("agent-q4-mtp-vulkan", "build-vulkan"),
                                 ("agent-qwen38-mtp-rocm", "build-rocm"),
                                 ("agent-q4-mtp-think-rocm", "build-rocm"),
                                 ("agent-q6-think-rocm", "build-rocm"),
                                 ("agent-q6-mtp-1card-think-rocm", "build-rocm"),
                                 ("agent-qwen38-mtp-1card-think-rocm", "build-rocm"),
                                 ("agent-qwen38-mtp-think-rocm", "build-rocm"),
                                 ("agent-nemochonk-mtp-think-rocm", "build-rocm"),
                                 ("agent-nemochonk-think-rocm", "build-rocm"), ("agent-muse-think-rocm", "build-rocm"),
                                 ("agent-nemochonk-mtp-rocm", "build-rocm"), ("agent-muse-rocm", "build-rocm")):
            cfg = lanes.load_lane(lane_id)
            self.assertEqual(cfg["plan"]["serve"]["mtp"], "-mtp-" in lane_id)
            self.assertTrue(cfg.get("description"))
            over = lanes.Overrides(devices="ROCm1") if "-1card-" in lane_id else lanes.Overrides()
            resolved = lanes.resolve_lane(cfg, over, self.fixture)
            self.assertEqual(argv.duplicates(resolved.argv), [], lane_id)
            self.assertIn(backend, resolved.binary)
            merged = agent.merge_config(cfg.get("agent"))  # no unknown keys
            self.assertEqual(merged["thinking"], "-think-" in lane_id)
            self.assertEqual(merged["sampling"]["temperature"], 1.0 if "-think-" in lane_id else 0.0)

    def _dry(self, plan_file: Path, **kw) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(cli_agent.procs, "preflight", return_value=[]):
            rc = cli_agent._cmd_agent(_ns("agent-q4-vulkan", plan_file=str(plan_file), dry_run=True, **kw))
        return rc, out.getvalue(), err.getvalue()

    def test_dry_run_contexts_and_cache_type(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.gguf"
            _gguf(model, n_ctx=262144)
            plan = dict(self.fixture)
            plan["model"] = str(model)
            plan["args"] = [a if a != self.fixture.get("model") else str(model) for a in self.fixture["args"]]
            plan_file = Path(td) / "plan.json"
            jsonio.write_json(plan_file, plan)
            for extra, want in (({"ctx": "max"}, "262144"), ({"ctx": "200000"}, "200000"), ({"size": "medium"}, "131072"),
                                ({"size": "max"}, "486400"), ({}, "486400")):
                rc, out, err = self._dry(plan_file, **extra)
                self.assertEqual(rc, 0, err)
                data = json.loads(out)
                self.assertEqual((data["ctx"]["model_max"], data["ctx"]["arch"]), (262144, "qwen4exp"))
                self.assertEqual(argv.get(argv.parse(data["argv"]), "-c"), want, extra)
            self.assertIn("above the model's context_length", err)
            self.assertEqual(self._dry(plan_file, config=["sizes.max.nope=1"])[0], 2)
            self.assertEqual(self._dry(plan_file, size="huge")[0], 2)
            # the bench is built on an f8 cache: another cache type is refused unless kv=any
            for config, rc_want in (([], 2), (["kv=any"], 0), (["kv=f16"], 0)):
                rc, out, err = self._dry(plan_file, sets=["-ctk=f16", "-ctv=f16"], config=config)
                self.assertEqual(rc, rc_want, (config, err))
                if rc_want == 0:
                    self.assertEqual(json.loads(out)["ctx"]["kv"], {"k": "f16", "v": "f16"})
                else:
                    self.assertIn("expects f8_e4m3", err)


FAKE_SERVER = r'''"""Fake llama-server for the agent bench: it streams answers and calls the tools a task asks for."""
import json
import os
import re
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
STEP = float(os.environ.get("FAKE_STEP", "0"))
FRACTIONS = [float(x) for x in os.environ.get("FAKE_FRACTIONS", "0.5,1.0").split(",")]
LATE_AT = int(os.environ.get("FAKE_LATE_AT", "-1"))       # this chat request starts a few seconds late
WRONG_AT = int(os.environ.get("FAKE_WRONG_AT", "-1"))     # this chat request calls the wrong tool
KEEP = int(os.environ.get("FAKE_KEEP", "8"))              # prompts in the cache; 1: a side request evicts the chat
GROWN = os.environ.get("FAKE_GROWN", "")
STATE = {"prompts": [], "n": -1}

def call_text(calls):
    return "".join("<call>%s%s</call>" % (c["function"]["name"], c["function"]["arguments"]) for c in calls)

def render(messages, tools):
    head = json.dumps(tools) if tools else ""
    return head + "".join("<|%s|>\n%s%s\n" % (m["role"], m.get("content") or "", call_text(m.get("tool_calls") or []))
                          for m in messages) + "<|assistant|>\n"

def ntok(text):
    return len(text) // 4 + 1

ANSWER = "It returns a sum of the argument and a constant, once for every function of the file. " * 3
LISTED = re.compile(r"path `([^`]+)`, offset (\d+), limit (\d+)")

def reply(messages):
    """(text, tool call or None): what a model that follows the task would do."""
    at = max(i for i, m in enumerate(messages) if m["role"] == "user")
    user = messages[at]["content"]
    results = [m["content"] for m in messages[at + 1:] if m["role"] == "tool"]
    if "Questions about the RECORD" in user:
        return json.loads(os.environ["FAKE_FILL"]), None
    if user.startswith("Quick question"):
        return "Ilse Marrow", None
    if user.startswith("Two questions"):
        fact = [m for m in messages if m["role"] == "tool" and "timeout of 4725 ms" in m["content"]]
        return "1: 6143\n2: " + ("4725 ms" if fact else "not in the files"), None
    edit = re.search(r"path `([^`]+)`\. Then call write_file.*where `([^`]+)` is renamed to `([^`]+)`", user)
    if edit and len(results) < 2:
        if not results:
            return "", ("read_file", {"path": edit[1]})
        return "", ("write_file", {"path": edit[1], "content": re.sub(r"\b%s\b" % edit[2], edit[3], results[0])})
    found = re.search(r"Call search once, with the pattern `([^`]+)`", user)
    if found and not results:
        return "", ("search", {"pattern": found[1]})
    listed = LISTED.findall(user)
    if len(results) < len(listed):
        path, offset, limit = listed[len(results)]
        return "", ("read_file", {"path": path, "offset": int(offset), "limit": int(limit)})
    if user.startswith("Without tools"):
        return ANSWER * 20, None
    return ANSWER, None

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

    def chunk(self, payload):
        self.wfile.write(b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n")
        self.wfile.flush()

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
            self.send(200, {"prompt": render(body["messages"], body.get("tools"))})
            return
        if self.path == "/tokenize":
            self.send(200, {"tokens": list(range(ntok(body["content"])))})
            return
        rendered = render(body["messages"], body.get("tools"))
        total = ntok(rendered)
        if total > ctx:
            self.send(400, {"error": "context exceeded"})
            return
        STATE["n"] += 1
        common = max([len(os.path.commonprefix([p, rendered])) for p in STATE["prompts"]] or [0])
        cache_n = min(common // 4, total - 1)
        prompt_n = total - cache_n
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if prompt_n > 4000:
            for f in FRACTIONS:
                print("srv  update_slots: id  0 | task 0 | prompt processing progress, n_tokens = %d, "
                      "batch.n_tokens = 8192, progress = %f" % (int(total * f), f), flush=True)
                time.sleep(STEP)
        if STATE["n"] == LATE_AT:
            time.sleep(4)
        text, call = reply(body["messages"])
        text = text[: int(body["max_tokens"]) * 4]
        if STATE["n"] == WRONG_AT:
            call = ("list_dir", {"path": "src"})
        done = ""
        try:
            if call:
                raw = json.dumps(call[1])
                self.chunk({"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c%d" % STATE["n"], "function": {"name": call[0], "arguments": ""}}]}}]})
                for i in range(0, len(raw), 200):
                    self.chunk({"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "function": {"arguments": raw[i:i + 200]}}]}}]})
                done = "<call>%s%s</call>" % (call[0], raw)
            for i in range(0, len(text), 40):
                self.chunk({"choices": [{"delta": {"content": text[i:i + 40]}}]})
                done += text[i:i + 40]
                if len(text) > 1000:
                    time.sleep(0.005)
            pred = ntok(rendered + done) - total + 1
            self.chunk({"choices": [{"delta": {}, "finish_reason": "tool_calls" if call else "stop"}],
                        "usage": {"prompt_tokens": total, "completion_tokens": pred},
                        "timings": {"prompt_n": prompt_n, "cache_n": cache_n, "prompt_ms": prompt_n * 0.01,
                                    "predicted_n": pred, "predicted_ms": pred * 20.0}})
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the client went away: a cancelled answer
        STATE["prompts"] = (STATE["prompts"] + [rendered + done + "\n"])[-KEEP:]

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
    if GROWN:
        print("~llama_context:      ROCm0 compute buffer size of 448.0 MiB, does not match expectation of 416.0 MiB",
              flush=True)
'''


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.server = self.tmp / "fake_server.py"
        self.server.write_text(FAKE_SERVER, encoding="utf-8")
        self.model = self.tmp / "m.gguf"
        _gguf(self.model, n_ctx=100000)
        self.lanes_dir = self.tmp / "lanes"
        self.lanes_dir.mkdir()
        answers = "\n".join(f"{rid}: {e}" for rid, *_r, e in agent.RECORDS)
        self.env = {"FAKE_FILL": json.dumps(answers)}
        for p in (mock.patch.dict(os.environ, {"LAB_RUNS_DB": str(self.tmp / "runs.sqlite")}),
                  mock.patch.object(sysinfo, "git_state", return_value={"commit": "a" * 40, "dirty": False}),
                  mock.patch.object(sysinfo, "system_events", return_value=[]),
                  mock.patch.object(sysinfo, "sensors_before_run", return_value={"available": False}),
                  mock.patch.object(lanes, "LANES_DIR", self.lanes_dir),
                  mock.patch.object(cli_agent, "RUNS_DIR", self.tmp / "runs"),
                  mock.patch.object(cli_agent, "POLL_S", 0.05),
                  mock.patch.object(memwatch.MemWatch, "start", return_value=False)):
            p.start()
            self.addCleanup(p.stop)

    def _run(self, size: str = "quick", *config: str, dump: bool = False, **env: str) -> dict:
        ctx = str(SMALL["sizes"]["medium" if size == "medium" else "max"]["ctx"])
        jsonio.write_json(self.lanes_dir / "fake.json", {
            "lane": "fake", "description": "fake", "binary": str(self.server),
            "plan": {"model": str(self.model), "args": ["-c", ctx, "-ctk", "f8_e4m3", "-ctv", "f8_e4m3"],
                     "env": {**self.env, **env}},
            "agent": SMALL,
        })
        resolved, cfg, facts = cli_agent.resolve(_ns("fake", size=size, config=list(config)), size)
        return cli_agent.run_session(resolved, cfg, facts, size, docs=_docs(), echo=lambda _s: None, dump_tokens=dump)

    def test_quick_session(self):
        result = self._run(dump=True)
        self.assertEqual(result["status"], "ok", result.get("error"))
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual((result["ctx"]["model_max"], result["ctx"]["slot_ctx"]), (100000, 40000))
        self.assertEqual(result["ctx"]["kv"], {"k": "f8_e4m3", "v": "f8_e4m3"})
        self.assertEqual(result["fill"]["correct"], 8)
        roles = [r["role"] for r in result["requests"]]
        self.assertEqual((roles.count("side"), roles.count("cancelled")), (2, 1))
        self.assertEqual([t["name"] for t in result["tools"]],
                         ["read_file"] * 4 + ["write_file"] + ["read_file"] * 3 + ["search"])
        self.assertTrue(all(t["problem"] is None for t in result["tools"]))
        self.assertEqual(result["requests"][-1]["graded"], [True, True])
        # only the request after the cleared results reads old text again, and the row says so
        self.assertEqual([r["after"] for r in result["requests"] if r["after"]], ["side", "cancel", "clear", "idle"])
        cleared = next(r for r in result["requests"] if r["after"] == "clear")
        self.assertGreater(cleared["new_tokens"], 2000)
        self.assertLess(result["metrics"]["reread_tokens"], 100)
        self.assertEqual(result["grown_buffers"], [])
        self.assertTrue(result["server_stop"]["graceful"])
        run_dir = Path(result["run_dir"])
        summary = (run_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| tool calls | yes | 9/9 |", summary)
        self.assertEqual(jsonio.read_json(run_dir / "result.json")["status"], "ok")
        dumped = jsonio.read_json(run_dir / "tokens.json")
        self.assertGreater(len(dumped["conv"]), dumped["fill_tokens"])
        with record.open_db(self.tmp / "runs.sqlite") as db:
            rows = db.runs(kind="agent", limit=0)
        self.assertEqual([r["status"] for r in rows], ["ok"])

    def test_main_session(self):
        result = self._run("medium")
        self.assertEqual(result["status"], "ok", result.get("error"))
        kinds = {r["task_kind"] for r in result["requests"]}
        self.assertEqual(kinds, {"read", "chain", "search", "recall", "edit", "side", "cancel", "long", "final"})
        self.assertGreater(result["metrics"]["decode_long_tps"], 0)
        self.assertLessEqual(max(r["prompt_tokens"] for r in result["requests"]), 60000)

    def test_an_evicted_chat_fails(self):
        result = self._run(FAKE_KEEP="1")
        self.assertEqual(result["status"], "failed")
        self.assertIn("prompt cache (tokens read again): read 1300", result["error"])

    def test_a_late_turn_a_wrong_call_and_a_grown_buffer_fail(self):
        result = self._run(FAKE_LATE_AT="2", FAKE_WRONG_AT="1", FAKE_GROWN="1")
        self.assertEqual(result["status"], "failed")
        self.assertIn("called list_dir, not read_file", result["error"])
        self.assertRegex(result["error"], r"first word of every turn: \S+ \S+ 4\.\d s")
        self.assertIn("ROCm0 416 -> 448 MiB", result["error"])

    def test_watchdog_stops_slow_fill(self):
        result = self._run("quick", "thresholds.fill_tps=100000", "watchdog.min_elapsed_s=0.5",
                           FAKE_STEP="3", FAKE_FRACTIONS="0.01,0.02,0.03,0.04,0.05")
        self.assertEqual(result["status"], "failed", result.get("error"))
        self.assertIn("watchdog", result["error"])
        self.assertEqual(result["requests"], [])
        self.assertLess(result["wall_s"], 60)


if __name__ == "__main__":
    unittest.main()
