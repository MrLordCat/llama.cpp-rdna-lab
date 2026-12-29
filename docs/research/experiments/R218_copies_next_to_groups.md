# R218: copies of earlier text next to drafts on groups (Qwen3.8, one card, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted. `.\serve.ps1 qwen38 -Mtp -Ctx 262144` on one 16 GB ROCm card turns it on by itself |
| Best result | an agent's file edits: **39 t/s instead of 26 behind 250K tokens, 112 instead of 49 behind 62K**. Text without copies is not slower. Every token is checked by the full KV |
| Open question | how much of a real agent session is copied text: sessions run on command only |
| Next step | went on in [R220](R220_kv_in_pieces.md): 50 instead of 39 t/s; wider passes are closed there |

Before: [R216](R216_drafts_by_groups_in_the_server.md), whose list of next steps named it. The matcher: D169, `ngram-v2`.

## 1. The idea

Behind 250K tokens a pass over the full KV in RAM takes 0.7 s, for 1 token or for 49. In R216 the model itself writes the draft for that pass, on groups of KV cells: 32 tokens in 8-11 passes, 0.45-0.65 s.

When the model repeats earlier text (a file it was given and has to change), that text is a draft that costs nothing. `ngram-v2` finds it, but it was off in this plan: its short drafts would each have cost a full check.

## 2. How it works

`common_copy_source` in `common/speculative.cpp`: the MTP implementation asks `ngram-v2` for copies.

1. **Before a draft.** If the last 12 tokens occurred before, what followed them is the draft, up to 48 tokens. No pass on groups at all.
2. **After every pass on groups.** The match may include tokens that the draft has just written, so the copy starts again as soon as the model is back in the old text. It fills the rest of the draft.
3. **After an edit.** Where the check threw away a token of a copy, the last 3 tokens are looked for within 16 tokens behind that place.

A copy needs 8 tokens or more. A copy of which fewer than 8 were right doubles the match that the next one needs, up to 128 tokens. Behind fewer than 24,576 tokens nothing changed: there `ngram-v2` drafts by itself, as before.

## 3. Speed

One chat behind a long prompt (source code, a frozen copy), temperature 0, one run each. The tasks are those of D169. "Before" is the plan of R216: drafts of up to 32 tokens on groups, no copies.

| t/s | Before, 250K | Now, 250K | Before, 62K | Now, 62K |
| --- | ---: | ---: | ---: | ---: |
| a parameter for a PowerShell script | 25.7 | 39.8 | 46.7 | 110.0 |
| type hints for a Python file | 25.8 | 42.1 | 48.4 | 126.5 |
| typos in a Russian text | 27.1 | 30.8 | 53.3 | 80.6 |
| a new entry in a JSON file | | | 51.5 | 114.6 |
| **all edits** | **25.9** | **39.3** | **48.8** | **111.9** |
| new C++ code | 24.2 | 28.7 | 43.6 | 46.7 |
| an explanation in Russian | | | 31.6 | 35.1 |
| reading the prompt | 616 | 617 | 1122 | 1132 |
| peak of VRAM, MiB | 15,163 | 15,214 | 15,030 | 15,082 |

- The prompt was 256,200 tokens; with four answers the context of 262,144 is full, so two tasks are missing there.
- The two tasks that are not edits gain from longer drafts (section 5), and their texts are not the same in both columns.
- The edits before were faster than the 20 t/s of R216, because the MTP block guesses copied text well: 4 tokens in every pass.

## 4. The answers

- All edits: the same text with and without copies, at 62K and at 250K.
- The two others differ from the run without copies from character 210-378 on. The checks have other widths and round differently, as in R216 section 3.
- The same request twice gives the same text (`twice.py`: an edit and a question in Russian about two texts of 30K tokens, in turns): 4 of 4, with 22 copies.

## 5. Drafts of 48 tokens fit at 262K

R216 had found that 64 do not. Two changes:

- One spare graph of the target instead of three (`LLAMA_TG_GRAPH_SLOTS_TARGET=1`): 104-115 MiB less, the same speed.
- 48 tokens instead of 64.

| Context 262K, 30K tokens | Three spare graphs | One |
| --- | ---: | ---: |
| 32 tokens | 15,152 MiB | |
| 48 | 15,317 | 15,213 |
| 64 | 15,488 | 15,373 |

Windows gives a process about 15,420 MiB of the card; what is above that goes to RAM. Behind 250K tokens two runs with 48 had peaks of 15,214 and 15,255 MiB. 64 with one graph would be 50 MiB below the limit, too close. `serve.ps1` takes 48 where 100 MiB stay free by its own calculation, else 32. It no longer takes 64 for smaller contexts: there they were no faster than 48 by simulation.

## 6. Tried and left out

- **The expected speed as the rule** for when to stop on groups and copy (`sim2.py`: how often copies of this answer break, against the price of a check at this depth): the same speed on all eight tasks. The rule of 8 tokens stays.
- **Copies checked on groups first.** A pass on groups holds 4 tokens (the kernels are written for that), and MTP already fills them in copied text. Nothing to gain without wider kernels.
- **At most 31 tokens after an edit**, the limit of D169 for its 64-row graphs. It cost the Russian text its gain: 24.3 t/s at 250K, less than without copies. Here a wider check costs nothing, so the limit is gone for copies.

## 7. Next

- **A real agent session** on this plan, on command: how much of it is copied text, and what the tools add.
- **Wider passes on groups** (8 or 16 rows instead of 4): the model would check a doubtful copy for 60 ms instead of 700. The kernels and their scratch memory have to grow; not estimated.
- The check beside the next draft stays put off (`DEFERRED.md`): it does not fit at 262K.
- `llama_decode: failed to decode, ret = 2` in the server log is not an error: a step of the MTP block that was started early and dropped (R200). It should not be logged as one.

## 8. Checks

2026-12-29: `gate rocm` 12 of 12 (491 s, record `13ffc242381f447c`), `twice.py` passed, the CPU and Vulkan builds and the unit tests of the lab pass. The gate runs without groups: it shows that `ngram-v2` by itself and the other models did not change. The groups and the copies are tested by section 4.

Switches: `-NoNgram` in `serve.ps1` turns copies off, `LLAMA_SPEC_KV_GROUPS=32` or `0` as in R216, `LLAMA_SPEC_KV_GROUPS_LOG=1` prints one line per draft and per check.

Harness (git-ignored), `build_logs/r218-ngram-groups/`: `edits.py`, `twice.py`, `rounds.py`, `sim2.py`; runs `d-base`, `d-final` (250K), `v1-no`, `v3` (62K), `g32`-`g64s1` (memory).
