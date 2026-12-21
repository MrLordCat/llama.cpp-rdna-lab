"""Tests for the prompt sets (configs/lab/prompts/) and the answers helpers; no GPU, no server."""
from __future__ import annotations

import ast
import codecs
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

_LAB_DIR = Path(__file__).resolve().parents[1]
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from labkit import answers, prompts  # noqa: E402
from labkit.prompts import PromptItem, PromptSet  # noqa: E402

ROOT = prompts.ROOT
S1 = ROOT / "build_logs" / "d165-decode" / "s1_ngram.py"
M3 = ROOT / "build_logs" / "d165-decode" / "m3_lang.py"
D166_PROMPTS = ROOT / "build_logs" / "d166-quality" / "prompts.json"
D144 = ROOT / "build_logs" / "d144-answer-check"
HAVE_S1 = S1.is_file()
HAVE_M3 = M3.is_file()
HAVE_PROMPTS_JSON = D166_PROMPTS.is_file()
HAVE_CHECK = (D144 / "check.py").is_file()
HAVE_CSK = HAVE_CHECK and (D144 / "close_split_k.py").is_file()

_OLD: dict[str, Any] = {}


def _old_modules() -> dict[str, Any]:
    if not _OLD:
        for entry in (str(ROOT / "scripts"), str(D144)):
            if entry not in sys.path:
                sys.path.insert(0, entry)
        import check  # type: ignore[import-not-found]
        import close_split_k  # type: ignore[import-not-found]
        _OLD["check"] = check
        _OLD["close_split_k"] = close_split_k
    return _OLD


def _synthetic_prompt() -> str:
    lines = [f"line {i}: repository note {i * 37 % 1000} about tensor allocation and graph replay" for i in range(120)]
    return (
        "## TASK\nSummarize the repository state in a few sentences.\n\n"
        "## CONTEXT\n" + "\n".join(lines) + "\n"
        "\n## RESPONSE\nWrite the summary now.\n"
    )


def _s1_old() -> tuple[dict[str, Any], dict[str, Any]]:
    src = S1.read_text(encoding="utf-8")
    ns: dict[str, Any] = {"ROOT": ROOT, "Path": Path}
    exec(src[src.index("def text("):src.index("# S1_MODEL")], ns)  # noqa: S102
    return ns["EDIT"], ns["PLAIN"]


class _FakeWriter:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir


class PromptDataTest(unittest.TestCase):
    def test_all_set_files_load(self) -> None:
        files = sorted(prompts.PROMPTS_DIR.glob("*.json"))
        self.assertTrue(files, "no prompt set files found")
        set_names = []
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            if doc.get("kind") == "template":
                template = prompts.load_template(path.stem)
                self.assertEqual(template["set"], path.stem)
                items = template.get("items")
                if isinstance(items, list):
                    ids = [item["id"] for item in items]
                    self.assertEqual(len(ids), len(set(ids)), path.name)
                    for item in items:
                        self.assertIn(item["position"], ("start", "middle"), path.name)
                        self.assertIsInstance(item["fact"], str)
                        self.assertIsInstance(item["decoy"], str)
                        self.assertIsInstance(item["question"], str)
                        self.assertIsInstance(item["expected"], str)
                continue
            prompt_set = prompts.load_set(path.stem)
            self.assertTrue(prompt_set.items, path.name)
            self.assertGreaterEqual(prompt_set.version, 1)
            self.assertTrue(prompt_set.description, path.name)
            self.assertTrue(prompt_set.frozen, path.name)
            self.assertIsInstance(prompt_set.defaults.get("max_tokens"), int, path.name)
            ids = [item.id for item in prompt_set.items]
            self.assertEqual(len(ids), len(set(ids)), path.name)
            for item in prompt_set.items:
                self.assertIn(item.lang, prompts.VALID_LANGS, path.name)
                self.assertTrue(item.messages, path.name)
                for msg in item.messages:
                    self.assertIn(msg["role"], prompts.VALID_ROLES, path.name)
                    self.assertIsInstance(msg["content"], str, path.name)
                self.assertTrue(any(msg["role"] == "user" for msg in item.messages), path.name)
                if item.max_tokens is not None:
                    self.assertIsInstance(item.max_tokens, int, path.name)
                    self.assertGreater(item.max_tokens, 0, path.name)
            set_names.append(prompt_set.set)
        self.assertEqual(sorted(set_names), sorted(prompts.list_sets()))
        self.assertEqual(
            sorted(set_names),
            ["d144-short", "m3-lang", "p52", "s1-edit", "s1-plain", "zero-draft"],
        )

    def test_templates_have_expected_fields(self) -> None:
        record = prompts.load_template("record-questions")
        self.assertEqual([item["id"] for item in record["items"]], ["early-record", "middle-record"])
        self.assertEqual([item["position"] for item in record["items"]], ["start", "middle"])
        self.assertEqual([item["expected"] for item in record["items"]], ["vega-472", "41"])
        atlas = prompts.load_template("atlas-long")
        for key in ("preamble", "record", "ledger", "draft", "question"):
            self.assertIsInstance(atlas[key], str)
            self.assertTrue(atlas[key])
        self.assertEqual(atlas["expected"], {"ticket": "AL-719", "approved_limit": 275, "remaining": 84})
        self.assertEqual(answers.ATLAS_EXPECTED, atlas["expected"])

    def test_readme_lists_every_set(self) -> None:
        readme = (prompts.PROMPTS_DIR / "README.md").read_text(encoding="utf-8")
        for path in sorted(prompts.PROMPTS_DIR.glob("*.json")):
            self.assertIn(path.name, readme)
            self.assertIn(path.stem, readme)

    def test_json_files_are_canonical_utf8_lf(self) -> None:
        for path in sorted(prompts.PROMPTS_DIR.glob("*.json")):
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(codecs.BOM_UTF8), path.name)
            self.assertNotIn(b"\r", raw, path.name)
            self.assertTrue(raw.endswith(b"\n"), path.name)
            text = raw.decode("utf-8")
            for number, line in enumerate(text.split("\n"), 1):
                self.assertEqual(line, line.rstrip(), f"{path.name}:{number}")
            doc = json.loads(text)
            self.assertEqual(text, json.dumps(doc, ensure_ascii=False, indent=2) + "\n", path.name)

    def test_get_item_and_request_options(self) -> None:
        item = prompts.get_item("s1-plain", "ru_story")
        self.assertEqual(item.lang, "ru")
        with self.assertRaises(KeyError):
            prompts.get_item("s1-plain", "no-such-item")
        prompt_set = prompts.load_set("zero-draft")
        opts = prompts.request_options(prompt_set, prompt_set.items[0])
        self.assertEqual(opts, prompt_set.defaults)
        self.assertTrue(opts["logprobs"])
        self.assertEqual(opts["top_logprobs"], 1)
        self.assertIs(opts["chat_template_kwargs"]["enable_thinking"], False)
        opts["chat_template_kwargs"]["enable_thinking"] = True
        self.assertIs(prompt_set.defaults["chat_template_kwargs"]["enable_thinking"], False)
        custom = PromptSet(set="x", version=1, description="d",
                           defaults={"max_tokens": 10, "temperature": 0, "cache_prompt": False},
                           items=[PromptItem(id="a", lang="en", messages=[{"role": "user", "content": "hi"}])])
        override = PromptItem(id="b", lang="en", messages=[{"role": "user", "content": "hi"}], max_tokens=7)
        self.assertEqual(prompts.request_options(custom, custom.items[0]),
                         {"max_tokens": 10, "temperature": 0, "cache_prompt": False})
        merged = prompts.request_options(custom, override)
        self.assertEqual(merged["max_tokens"], 7)
        self.assertIs(merged["cache_prompt"], False)

    def test_validation_errors_carry_file_name(self) -> None:
        good = {
            "set": "bad", "version": 1, "description": "d", "source": "s", "frozen": "2026-12-21",
            "defaults": {"max_tokens": 10},
            "items": [{"id": "a", "lang": "en", "messages": [{"role": "user", "content": "hi"}]}],
        }

        def check_error(mutate: Any, fragment: str) -> None:
            doc = json.loads(json.dumps(good))
            mutate(doc)
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "bad.json").write_text(json.dumps(doc), encoding="utf-8")
                with mock.patch.object(prompts, "PROMPTS_DIR", Path(tmp)):
                    with self.assertRaises(ValueError) as ctx:
                        prompts.load_set("bad")
            self.assertIn("bad.json", str(ctx.exception))
            self.assertIn(fragment, str(ctx.exception))

        check_error(lambda d: d["items"].append(dict(d["items"][0])), "duplicate")
        check_error(lambda d: d["items"][0]["messages"].append({"role": "tool", "content": "x"}), "role")
        check_error(lambda d: d["items"][0].update(messages=[{"role": "assistant", "content": "x"}]), "user")
        check_error(lambda d: d["defaults"].update(max_tokens=0), "max_tokens")
        check_error(lambda d: d["items"][0].update(max_tokens=-5), "max_tokens")
        check_error(lambda d: d["items"][0].update(max_tokens=True), "max_tokens")
        check_error(lambda d: d["items"][0].update(lang="de"), "lang")
        check_error(lambda d: d.update(items=[]), "items")
        check_error(lambda d: d.update(set="other"), "does not match")
        check_error(lambda d: d.update(kind="template"), "template")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "bad.json").write_text("{not json", encoding="utf-8")
            with mock.patch.object(prompts, "PROMPTS_DIR", Path(tmp)):
                with self.assertRaises(ValueError) as ctx:
                    prompts.load_set("bad")
            self.assertIn("bad.json", str(ctx.exception))

    def test_list_sets_skips_templates_and_reads_bom(self) -> None:
        good = {
            "set": "good", "version": 1, "description": "d", "source": "s", "frozen": "2026-12-21",
            "defaults": {"max_tokens": 10},
            "items": [{"id": "a", "lang": "en", "messages": [{"role": "user", "content": "hi"}]}],
        }
        template = {"set": "tpl", "kind": "template", "version": 1, "description": "d", "source": "s",
                    "frozen": "2026-12-21", "defaults": {"max_tokens": 10}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "good.json").write_bytes(codecs.BOM_UTF8 + json.dumps(good).encode("utf-8"))
            (folder / "tpl.json").write_text(json.dumps(template), encoding="utf-8")
            with mock.patch.object(prompts, "PROMPTS_DIR", folder):
                self.assertEqual(prompts.list_sets(), ["good"])
                loaded = prompts.load_set("good")
                self.assertEqual(loaded.items[0].id, "a")

    @unittest.skipUnless(HAVE_S1, "build_logs harness s1_ngram.py not present")
    def test_s1_plain_matches_old(self) -> None:
        _, plain = _s1_old()
        prompt_set = prompts.load_set("s1-plain")
        self.assertEqual([item.id for item in prompt_set.items], list(plain))
        for item in prompt_set.items:
            self.assertEqual(item.messages, [{"role": "user", "content": plain[item.id]}])
            self.assertIsNone(item.max_tokens)
        self.assertEqual(prompt_set.defaults, {
            "max_tokens": 400, "temperature": 0.0, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })

    @unittest.skipUnless(HAVE_PROMPTS_JSON, "build_logs/d166-quality/prompts.json not present")
    def test_p52_and_s1_edit_match_frozen_prompts_json(self) -> None:
        frozen = json.loads(D166_PROMPTS.read_text(encoding="utf-8-sig"))
        p52 = prompts.load_set("p52")
        self.assertEqual([item.id for item in p52.items], list(frozen["P52"]))
        for item in p52.items:
            self.assertEqual(item.messages, [{"role": r, "content": c} for r, c in frozen["P52"][item.id]])
            self.assertIsNone(item.max_tokens)
        self.assertEqual(p52.defaults["max_tokens"], 400)
        edit = prompts.load_set("s1-edit")
        self.assertEqual([item.id for item in edit.items], list(frozen["E8"]))
        for item in edit.items:
            self.assertEqual(item.messages, [{"role": r, "content": c} for r, c in frozen["E8"][item.id]])
            self.assertIsNone(item.max_tokens)
        self.assertEqual(edit.defaults["max_tokens"], 1500)
        self.assertEqual(edit.frozen, "2026-12-14")

    @unittest.skipUnless(HAVE_M3, "build_logs harness m3_lang.py not present")
    def test_m3_lang_matches_old_and_p52(self) -> None:
        src = M3.read_text(encoding="utf-8")
        old = dict(next(ast.literal_eval(node.value) for node in ast.parse(src).body
                        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROMPTS"))
        prompt_set = prompts.load_set("m3-lang")
        self.assertEqual([item.id for item in prompt_set.items], list(old))
        for item in prompt_set.items:
            self.assertEqual(item.messages, [{"role": "user", "content": old[item.id]}])
        p52 = prompts.load_set("p52")
        self.assertEqual([item.id for item in prompt_set.items], [item.id for item in p52.items[:4]])
        self.assertEqual([item.messages for item in prompt_set.items], [item.messages for item in p52.items[:4]])

    def test_zero_draft_messages_and_options(self) -> None:
        zero = prompts.load_set("zero-draft")
        self.assertEqual([item.id for item in zero.items], ["ru_list", "en_math", "py_hints", "ru_edit"])
        self.assertEqual(zero.defaults, {
            "max_tokens": 128, "temperature": 0.0, "seed": 42, "logprobs": True, "top_logprobs": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        plain = prompts.load_set("s1-plain")
        edit = prompts.load_set("s1-edit")
        expected = {
            "ru_list": next(item.messages for item in plain.items if item.id == "ru_list"),
            "en_math": next(item.messages for item in plain.items if item.id == "en_math"),
            "py_hints": next(item.messages for item in edit.items if item.id == "py_hints"),
            "ru_edit": next(item.messages for item in edit.items if item.id == "ru_edit"),
        }
        for item in zero.items:
            self.assertEqual(item.messages, expected[item.id])

    @unittest.skipUnless(HAVE_CHECK, "build_logs/d144-answer-check/check.py not present")
    def test_d144_short_matches_check(self) -> None:
        check = _old_modules()["check"]
        prompt_set = prompts.load_set("d144-short")
        self.assertEqual([item.id for item in prompt_set.items], list(check.SHORT))
        for item in prompt_set.items:
            prompt, expected = check.SHORT[item.id]
            self.assertEqual(item.messages, [{"role": "user", "content": prompt}])
            self.assertEqual(item.expected, expected)
        self.assertEqual(prompt_set.defaults, {
            "max_tokens": 100, "temperature": 0, "seed": 43, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })


class AnswersTest(unittest.TestCase):
    def test_split_bench2_prompt(self) -> None:
        prompt = _synthetic_prompt()
        head, body, tail = answers.split_bench2_prompt(prompt)
        self.assertEqual(head + body + tail, prompt)
        self.assertTrue(head.endswith("## CONTEXT\n"))
        self.assertTrue(tail.startswith("\n## RESPONSE"))
        self.assertIn("line 0:", body)
        self.assertIn("line 119:", body)
        for bad in ("## TASK\nno markers\n", "## CONTEXT\nbody only\n", "## TASK\n## RESPONSE\nx\n",
                    "## RESPONSE\n## TASK\n## CONTEXT\nbody\n"):
            with self.assertRaises(ValueError):
                answers.split_bench2_prompt(bad)

    @unittest.skipUnless(HAVE_CSK, "build_logs/d144-answer-check harness not present")
    def test_record_task_matches_close_split_k(self) -> None:
        old = _old_modules()["close_split_k"]
        prompt = _synthetic_prompt()
        for name in ("early-record", "middle-record"):
            question, expected = answers.record_task(prompt, name)
            self.assertEqual((question, expected), old.task(prompt, name))
        with self.assertRaises(KeyError):
            answers.record_task(prompt, "no-such-question")

    @unittest.skipUnless(HAVE_CHECK, "build_logs/d144-answer-check/check.py not present")
    def test_atlas_question_matches_check(self) -> None:
        check = _old_modules()["check"]
        prompt = _synthetic_prompt()
        self.assertEqual(answers.atlas_question(prompt), check.long_question(prompt))
        self.assertEqual(answers.ATLAS_EXPECTED, check.EXPECTED_LONG)

    @unittest.skipUnless(HAVE_CHECK, "build_logs/d144-answer-check/check.py not present")
    def test_grade_matches_check_save(self) -> None:
        check = _old_modules()["check"]
        expected_long = check.EXPECTED_LONG
        good_json = json.dumps(expected_long)
        cases: list[tuple[str | None, Any, bool | None]] = [
            ("18", "18", True),
            (" 18\n", "18", True),
            ("17", "18", False),
            (None, "18", False),
            (None, None, None),
            ("anything", None, None),
            (good_json, expected_long, True),
            ("  " + good_json + "\n", expected_long, True),
            ("```json\n" + json.dumps(expected_long, indent=1) + "\n```", expected_long, True),
            ("```\n" + good_json + "\n```", expected_long, True),
            (json.dumps({"ticket": "AL-917", "approved_limit": 275, "remaining": 84}), expected_long, False),
            ("{not json", expected_long, False),
            ("```json\n{not json}\n```", expected_long, False),
            (None, expected_long, False),
            ("```json\n" + good_json + "\n``` trailing", expected_long, False),
        ]
        response = {"choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}]}
        for text, expected, want in cases:
            with tempfile.TemporaryDirectory() as tmp:
                response["choices"][0]["message"]["content"] = text
                with contextlib.redirect_stdout(io.StringIO()):
                    check.save(_FakeWriter(Path(tmp)), "case", "p", response, expected)
                saved = json.loads((Path(tmp) / "case.json").read_text(encoding="utf-8"))
            self.assertEqual(answers.grade(text, expected), saved["correct"], (text, expected))
            self.assertEqual(answers.grade(text, expected), want, (text, expected))

    @unittest.skipUnless(HAVE_CHECK, "build_logs/d144-answer-check/check.py not present")
    def test_answer_record_matches_check_save(self) -> None:
        check = _old_modules()["check"]
        long_prompt = _synthetic_prompt() + "x" * 600
        short_prompt = "У Лены было 17 яблок."
        expected_long = check.EXPECTED_LONG
        cases: list[tuple[str, dict[str, Any], Any]] = [
            (long_prompt, {
                "choices": [{"message": {"role": "assistant", "content": "thinking...",
                                         "reasoning_content": "цепочка рассуждений"},
                             "finish_reason": "stop"}],
                "timings": {"prompt_n": 41000, "predicted_n": 42, "predicted_ms": 1234.5},
            }, None),
            (short_prompt, {
                "choices": [{"message": {"role": "assistant", "content": " 18\n"}, "finish_reason": "length"}],
                "timings": {"prompt_n": 20, "predicted_n": 100},
            }, "18"),
            (long_prompt, {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(expected_long)},
                             "finish_reason": "stop"}],
            }, expected_long),
            (short_prompt, {
                "choices": [{"message": {"role": "assistant", "content": None, "reasoning_content": None},
                             "finish_reason": None}],
                "timings": None,
            }, None),
        ]
        for index, (prompt, response, expected) in enumerate(cases):
            with tempfile.TemporaryDirectory() as tmp:
                with contextlib.redirect_stdout(io.StringIO()):
                    check.save(_FakeWriter(Path(tmp)), f"case{index}", prompt, response, expected)
                saved = json.loads((Path(tmp) / f"case{index}.json").read_text(encoding="utf-8"))
            record = answers.answer_record(prompt, response, expected)
            self.assertEqual(record, saved, index)
            self.assertEqual(record["correct"], saved["correct"], index)
        self.assertIsNone(answers.answer_record(short_prompt, cases[3][1])["prompt_end"])
        self.assertIsNotNone(answers.answer_record(long_prompt, cases[0][1])["prompt_end"])


if __name__ == "__main__":
    unittest.main()
