# Prompt sets for the lab toolkit

Versioned data files for the prompts our research harnesses send to `/v1/chat/completions`. They replace
prompt text built in Python code or cut out of another script's source with `exec`.

The loader is `scripts/lab/labkit/prompts.py` (`load_set`, `list_sets`, `get_item`, `request_options`,
`load_template`); the run-time helpers for the two templates are in `scripts/lab/labkit/answers.py`.

## Schema

Prompt sets (`kind` omitted or `"set"`):

```json
{
  "set": "s1-plain",
  "version": 1,
  "description": "...",
  "source": "<files and function/key the items were taken from>",
  "frozen": "2026-12-21",
  "defaults": {"max_tokens": 400, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": false}},
  "items": [
    {"id": "ru_story", "lang": "ru", "messages": [{"role": "user", "content": "..."}]}
  ]
}
```

- `messages` is exactly what the old harness sends (system message and earlier turns included).
- `lang` is one of `ru`, `en`, `code`, `mixed`.
- `max_tokens` appears on an item only when it differs from `defaults.max_tokens`; `request_options(set,
  item)` merges the override into a copy of `defaults`.
- `defaults` holds the request options of the old harness (`temperature`, `seed`, `chat_template_kwargs`,
  `cache_prompt`, `logprobs`, `top_logprobs`, ...), so the option values (0 and false included) are real.
- Optional `notes` (string) on the set or on an item; `expected` on items that are graded.
- `frozen` is the date the items were frozen: 2026-12-14 for the copies from `d166-quality/prompts.json`
  (`s1-edit`, `p52`, `m3-lang`), 2026-12-21 for the sets first written as data files.
- JSON is UTF-8 without BOM, LF, indent 2, `ensure_ascii=False`.

Templates (`"kind": "template"`, no item list; they inject facts into a context built at run time):

- `record-questions.json`: `preamble`, `reply_suffix`, `defaults` (request options) and `items` with `id`,
  `fact`, `decoy`, `question`, `expected`, `position` (`start` or `middle`). Used by
  `answers.record_task(prompt, name)`, identical to `close_split_k.task`.
- `atlas-long.json`: `preamble`, `record`, `ledger`, `draft`, `question`, `expected` (JSON answer) and
  `defaults`. Used by `answers.atlas_question(prompt)`, identical to `check.long_question`. The slots are
  joined as `preamble\n\nrecord\n\nbody[:marker]\n\nledger\n\nbody[marker:]\n\ndraft\n\nquestion` around the
  context body (split on `## CONTEXT\n` and the last `\n## RESPONSE`, marker = first line break after the
  middle of the body).

## Sets

| File | Items | Source | Notes |
| --- | ---: | --- | --- |
| `s1-plain.json` | 6 | `build_logs/d165-decode/s1_ngram.py` PLAIN, `chat()` | ru_story, ru_explain, ru_list, en_math, en_essay, code_cpp; 400 tokens |
| `s1-edit.json` | 8 | `build_logs/d166-quality/prompts.json` key E8 (frozen 2026-12-14); original `s1_ngram.py` EDIT | 1500 tokens; frozen repo-file copies (see drift below) |
| `p52.json` | 52 | `build_logs/d166-quality/prompts.json` key P52 (frozen 2026-12-14) | original keys and order; 400 tokens |
| `m3-lang.json` | 4 | `build_logs/d165-decode/m3_lang.py` PROMPTS | identical, in item and order, to the first 4 items of `p52`; 400 tokens |
| `zero-draft.json` | 4 | `build_logs/rdna-boosts-pr/zero_draft.py` KEYS and `msgs()`; `s1_ngram.py` EDIT/PLAIN | ru_list, en_math, py_hints, ru_edit; 128 tokens, logprobs/top_logprobs 1 |
| `d144-short.json` | 2 | `build_logs/d144-answer-check/check.py` SHORT, `ask()` | arithmetic (expected `18`) and code (expected `10 2`); 100 tokens, seed 43 |
| `record-questions.json` | template | `build_logs/d144-answer-check/close_split_k.py` QUESTIONS, `task()` | questions injected into a bench2 context |
| `atlas-long.json` | template | `build_logs/d144-answer-check/check.py` `long_question()`, `EXPECTED_LONG` | long Atlas question around a bench2 context |

### Drift of the S1 edit tasks (2026-12-21)

`prompts.json` holds the edit tasks as they were frozen on 2026-12-14. The live `s1_ngram.py` code
re-reads repository files, and some of those files changed after the freeze. Live vs frozen:

| Item | Live equals frozen | Reason |
| --- | --- | --- |
| `py_hints` | yes | `build_logs/d165-decode/h1_compare.py` unchanged |
| `py_rename` | yes | `build_logs/d165-decode/agree_pair.py` unchanged |
| `c_comment` | **no** | `ggml/src/ggml-alloc.c` lines 1043-1097 differ (frozen 1923 chars, live 2379 chars) |
| `json_add` | yes | `configs/bench/sessions.json` unchanged |
| `ps_param` | yes | `build_logs/d165-decode/envab.ps1` unchanged |
| `md_fix` | **no** | `docs/research/experiments/D165_decode_research_plan.md` lines 1144-1175 differ (frozen 2113 chars, live 1748 chars) |
| `turn2_code` | yes | `build_logs/d165-decode/m5_sizes.py` unchanged |
| `ru_edit` | yes | literal text |

The `s1-edit` data file uses the frozen E8 copies. `zero-draft` holds the messages `zero_draft.py` builds
live today: on 2026-12-21 its two edit items equal the frozen E8 copies and its two plain items equal the
frozen P52 prompts.

## Freezing rule

A set is frozen: never edit an item in place. Changing an item means a new set id or a new `version` with a
note that explains the change (and the `frozen` date updated); old records and hashes stay comparable with
the old set. To add a set, write `configs/lab/prompts/<id>.json` with `"set": "<id>"`, add a row to the
table above and test it in `scripts/lab/tests/test_prompts.py` (`test_readme_lists_every_set` requires every
set file to be listed here). One-off extraction scripts belong under `build_logs/lab-prompts/` (git-ignored);
the data files never depend on them.

## Sets not ported yet

- **L2 long-needle prompts of D166** (`prompts.json` key `L2`: `long_6k` ~26 KB and `long_24k` ~96 KB of
  wikitext-2 test with five code words at known depths; 200 tokens). They need the wikitext-2 test source
  that lives under `build_logs/` (git-ignored) and are kept out of git for now.
- **bench2 synthetic levels and sessions** (`L0`-`L6`, `SL1`-`SL3`): stay generated by `scripts/bench2.py`
  at run time from `configs/bench/levels.json` and `configs/bench/sessions.json`; they are not fixed prompt
  items. The same goes for `--context-source repo-snapshot` and `--context-file`.
- **V174 repro sequences** (`build_logs/nail-report/repro.py --seq`): generated at run time (synthetic
  number prompts, `short`, `gen`, `agentN`, `turnM`, `retry`, ...); not ported.
- **Subsets that are views of a set**: the RU subset (`ru_*` + `math_x0/x2/x4`) and LOOP subset (`ru_x2`,
  `ru_x9`) of `p52`, and the `np2.py` 8-edit subset of `s1-edit`; select them by id from the existing set.
- **PPL/KLD context**: `build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw` is a data file, not a
  prompt set.
