# R216: drafts on groups of KV cells in the server (Qwen3.8, one card, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted. `.\serve.ps1 qwen38 -Mtp -Ctx 262144` on one 16 GB ROCm card turns it on by itself |
| Best result | behind 250K tokens **20 t/s over three answers (17-23) instead of 5**, prompts as fast as before (624 t/s). Every token is checked by the full KV |
| Open question | the goal is met on average only: 20.0 and 19.8 t/s in two runs. The hardest of the three questions stays at 17 |
| Next step | section 7 |

Goal (user, 2026-12-28): 20 t/s or more at 262K of context on one card. Before: [R213](R213_kv_in_ram_small_batches.md). The idea and its estimate: [R214](R214_drafts_by_groups.md). The groups in the engine: [R215](R215_groups_in_the_engine.md).

## 1. How it works

A pass over the full KV in RAM takes 0.68 s behind 250K tokens, for one token or for 60. So the model writes a long draft by itself, with an approximate attention, and the full KV checks it in one pass:

1. The recurrent state goes to RAM (it does not roll back that far).
2. The model writes up to 32 tokens on groups of KV cells, with drafts of 3 tokens of the MTP block inside: 11 passes of 56 ms.
3. The recurrent state comes back, the cells of the draft are dropped.
4. The server checks the draft like any other. What the full KV would not have written is thrown away.

The code: `draft_on_groups` in `common/speculative.cpp`. The server itself changed in one line.

## 2. Speed

One prompt of 250,063 tokens (source code and notes, a frozen copy), three questions in one chat, 256 tokens each, temperature 0, context 262,144. One run each, the plan of `serve.ps1` twice.

| t/s | Plain MTP | Drafts of 32 (192 tokens) | `serve.ps1` plan, length by value |
| --- | ---: | ---: | ---: |
| explain `llama_context` | 4.8 | 21.1 | 17.0, 16.8 |
| write a class with tests | 6.3 | 19.1 | 22.7, 22.4 |
| an explanation in Russian | 4.8 | 23.6 | 21.4, 20.9 |
| reading the prompt | 622 | 625 | 624, 625 |
| peak of VRAM, MiB | | 15,119 | 15,124 |

R214 had calculated 18-21 for mixed text and 17-18 for hard text. The columns of 192 and 256 tokens are not the same answers, so 21.1 against 17.0 does not mean that the fixed length is better.

Where the time of a full draft goes at 250K: 30 tokens in 11 passes 640 ms, the check 685 ms, the state back 30 ms.

Behind 62K tokens in a context of 128K: 16.7 / 20.0 / 17.0 t/s with plain MTP, 24.4 / 37.4 / 37.6 with drafts on groups. Behind 20K tokens both are equal, so groups start at 24,576 tokens (`LLAMA_SPEC_KV_GROUPS_MIN`).

## 3. The answers are exact

- `exact.cpp`: a check of 33 tokens by the full KV, before and after drafts of other tokens on groups. All logits of all rows are equal bit by bit, in four rounds, also with a part of the check rolled back.
- The text can still differ from that of plain MTP or of no drafts, as those two differ from each other: a wider batch rounds differently. At the first other token the two best candidates were 0.11 apart in log-probability, at the same token as with plain MTP.
- The same request twice gives the same text (`twice.py`: two chats of 30K tokens in turns, 4 of 4; the two runs at 250K as well). That took three changes: the length of a draft follows from the depth and the errors of this answer, not from a clock; the processor adds
  its parts in a fixed order; the lists of open groups, which the card fills in any order, are sorted first.

## 4. VRAM: the groups live in the copy of a KV layer

A check needs 512 MiB for the copy of one KV layer, a draft does not. The groups (272 MiB at 262K) and the newest cells (192 MiB) use the same memory and come back from RAM after each check, about 30 ms per draft.

**Drafts of 64 tokens do not fit at 262K:** 15,424 MiB and a spill of 1 GiB, against 15,119 with 32. More to roll back and wider graphs. `serve.ps1` takes 64 only where 150 MiB stay free after that.

## 5. The groups are made in the background

- Two threads make the groups block by block while the prompt is read. It costs no prompt speed, and the first draft no longer waits (17 s in R215).
- A block has to be ready only 2,048 tokens after its last cell, so answers do not stop for it either.
- A chat that comes back from the prompt cache had lost its groups: 21 t/s instead of 23.5 and another text. Now the division into groups is remembered, 5 MiB per block instead of the 128 MiB of its cells; only the sorted copy is made again.
- When groups are missing, plain MTP writes. Nothing waits longer than for two blocks.

RAM: the KV a second time, 8.3 GiB at 262K; at least 27 GiB of the 64 stayed free. `serve.ps1` leaves it off with less than 36 GiB of RAM at 262K.

## 6. The length of a draft

A check costs the same for 8 and 64 tokens, but everything behind the first wrong token is lost. With one wrong token in 45 the best length at 60K is 24, with one in 100 it is 32-48. `common_kv_groups_length` takes the length with the best expected speed.

## 7. Next

- **The check beside the draft** (step 4 of R214): 1.5-3 t/s by calculation. It needs the groups and the copy of a KV layer in VRAM at the same time, which does not fit at 262K. Put off, see `DEFERRED.md`.
- **MTP drafts of a varying length inside a draft.** Now always 3 tokens. Another width makes the graph anew (5-8 ms of 50), so it needs one kept graph per width first.
- **ngram-v2 next to it.** Done in [R218](R218_copies_next_to_groups.md): file edits 39 t/s instead of 26 behind 250K tokens. Drafts are up to 48 tokens long since then.
- Temperature above 0, measured on 2026-12-30 behind 62K tokens: 15-17 t/s with the sampling of the model file against 44 at temperature 0 ([table](../../RESULTS.md#one-card-475k-of-context-rocm-2026-12-28)). See the first row of `DEFERRED.md`. Not measured: a whole agent session.
- One thing still follows the clock: a draft uses the newest block of groups as soon as the background has made it, else the exact newest cells. While an answer passes a block border, two runs could draft differently there. Not seen in the tests of section 3; `use = least` in `ggml_backend_cuda_kv_groups_begin` would close it, at the cost of a longer ring in every pass.
- About one draft per answer waits 140-150 ms for the recurrent state on its way out, the others 1-6 ms. Not explained; about 1% of the time.

## 8. Checks

2026-12-29: `gate rocm` 12 of 12 (492 s), `lab ext repeat readme-q4-mtp-rocm` 0 of 72 answers differ, `exact.cpp` passed on the final build, the CPU and Vulkan builds and the unit tests of the lab pass. The gate itself runs without groups: it shows that nothing else changed, `exact.cpp` and `twice.py` test the groups.

Switches: `LLAMA_SPEC_KV_GROUPS=N` (0: off, for `serve.ps1` too), `LLAMA_SPEC_KV_GROUPS_LOG=1`, the others in [ENV_VARS.md](../ENV_VARS.md).

Harness (git-ignored): `build_logs/r210-one-card/deep.py` (`DEEP_CORPUS` keeps the prompt), `build_logs/r211-dense-kv/exact.cpp`, `twice.py`, `lp2.py`.
