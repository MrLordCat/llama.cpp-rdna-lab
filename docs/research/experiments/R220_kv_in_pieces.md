# R220: the check of a draft takes the KV in pieces (Qwen3.8, one card, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, on by default. Nothing to set: `.\serve.ps1 qwen38 -Mtp -Ctx 262144` on one 16 GB ROCm card |
| Best result | file edits behind 250K tokens **50 t/s instead of 39**, new code 33 instead of 29; behind 62K 107-156 instead of 81-127. The same VRAM, the same texts of the edits |
| Open question | answered: the KV packs without loss, [R221](R221_packed_kv.md) |
| Next step | went on in [R221](R221_packed_kv.md): 57 instead of 50 t/s |

Before: [R218](R218_copies_next_to_groups.md) (copies as drafts), [R216](R216_drafts_by_groups_in_the_server.md) (drafts on groups of KV cells). The plan was to widen the passes on groups; the simulation showed that this gives nothing and what does.

## 1. What a round costs

Behind 257K tokens one round of R218 was: the state of the recurrent layers out to RAM and back, passes on groups, one check over the full KV. `sim3.py` puts prices on the ideas, with the token streams of the D169 tasks (all edits, t/s):

| | With copies | Without |
| --- | ---: | ---: |
| R218 | 40.8 | 25.4 |
| doubtful copies checked on groups, 8 rows in 75 ms | 40.7 | 25.4 |
| the same with a rule that knows the future | 41.6 | 25.4 |
| the KV in pieces, most of the work of the card hidden behind the link | 47.3 | 28.0 |
| the next draft written during the check | 41.4 | 32.4 |
| both | 47.9 | 34.8 |

**Wider passes are closed**: even a perfect rule gives 2%.

## 2. The KV in pieces

A check of 49 tokens took 733 ms. The link needs 593 of them for 8 GiB. The prefetch of R173 has one stage for the K and V of a whole layer, so the copy of the next layer waited until the attention of this one was done: 16 times 7.5 ms, and the link idle.

`runtime/runtime_kv_stream.inc`: pieces of 8,192 cells (16 MiB) go through a ring. The attention of a layer adds up piece by piece (`ggml_cuda_flash_attn_ext_f8_piece`, the kernel is the old one) and frees each piece at once, so the next layer's pieces are on their way meanwhile. The cells that this batch writes, and up to 255 before them, are copied behind the writes. `llama_context` tells the device which cells are final (`ggml_backend_kv_stream`).

| Behind 256,000 tokens, ms | 1 row | 33 rows | 49 rows |
| --- | ---: | ---: | ---: |
| before | 606 | 699 | 733 |
| ring of 3 pieces | | 644 | 655 |
| 5 | | 608 | 619 |
| **6** | 596 | 601 | 606 |
| 8 | | 601 | 603 |

- 49 rows now cost what one costs. The ring has to cover what the card computes between two attention nodes, 5-6 ms.
- **Two streams send in turns.** One stream alone leaves a gap of 0.1 ms after every copy; with pieces that ate the whole gain (`streambench.hip`: 731 ms against 663 for the same ring, 723 for whole layers).
- Behind 102K tokens: 302 -> 249 ms.

**It needs no VRAM.** The ring lies in the place of the newest cells of the groups (192 of the 488 MiB). The groups themselves stay on the card, before they were thrown out by every check. The next draft copies the newest cells again: 1 ms measured behind 2,048 of them, up to 11 when there are 5,120.

## 3. The state before a draft

The log showed 100-240 ms in some rounds for "state out". The state grows with the rows that wait for a replay, 150 to 316 MiB, and every time it grew its pinned buffer was allocated again, 9 times in five answers. Besides, all of it went through ordinary memory both ways.

A draft writes the state itself and the first 4 waiting rows, because its passes hold at most 4 tokens. The rows behind stay where they are. `llama_draft_state_save` / `llama_draft_state_back` copy what is overwritten, at most 160 MiB, into one pinned buffer, and both copies wait in the queue of the card: 0.1 ms of the processor instead of 18-280. The check after a draft takes 18 ms longer, which is the copy back.

## 4. Speed

The tests of R218, one run each, temperature 0.

| t/s | R218, 250K | Now, 250K | R218, 62K | Now, 62K |
| --- | ---: | ---: | ---: | ---: |
| a parameter for a PowerShell script | 39.8 | 50.9 | 110.0 | 142.8 |
| type hints for a Python file | 42.1 | 52.4 | 126.5 | 155.5 |
| typos in a Russian text | 30.8 | 39.0 | 80.6 | 107.1 |
| a new entry in a JSON file | | | 114.6 | 128.7 |
| **all edits** | **39.3** | **49.6** | **111.9** | **139.0** |
| new C++ code | 28.7 | 33.1 | 46.7 | 50.4 |
| an explanation in Russian | | | 35.1 | 32.4 |
| peak of VRAM, MiB | 15,214 | 15,225 | 15,082 | 15,092 |

- Of the 26% behind 250K tokens the pieces gave 21 (47.4 t/s), the state the rest.
- The explanation in Russian went another way from character 286 on, and one of its drafts had 7 right tokens of 32. The rounds themselves are shorter.

Ordinary questions behind 250,063 tokens (`deep.py`, 384 tokens each, no file to copy; R216 wrote 256 with drafts of 32):

| t/s | R216 | Now |
| --- | ---: | ---: |
| what does `llama_context` do | 16.8 | 19.3 |
| a Python module with tests | 22.4 | 28.8 |
| how a refrigerator works, in Russian | 20.9 | 29.3 |

## 5. The answers

- **All edits: the same text as in R218**, at 62K and at 250K. New text differs from character 209-320 on: the sum over pieces rounds differently, as other widths of a check do (R216 section 3).
- **It is no less exact.** 49 rows behind 102K tokens against the attention in f16 (`GGML_ROCM_FATTN_F8_REFERENCE=1`): mean KLD 0.0058 in pieces, 0.0100 before; the same top token in 49 of 49 rows both ways.
- **Drafts leave nothing behind**: a check before and after drafts, all logits equal bit by bit, in four rounds, with 0, 32, 27 and 22 rows waiting (`exact.cpp`).
- The logits do not depend on the size of the ring. The same request twice gives the same text, 4 of 4 (`twice.py`).

## 6. How much of the KV is redundant

A check is now the link and nothing else, so only fewer bytes make it shorter. K and V of 65,536 cells in five layers, bits per value of 8:

| | K | V |
| --- | ---: | ---: |
| one table for all | 6.63 | 6.65 |
| a table per dimension | 6.33 | 6.25 |
| sign and mantissa as they are, the exponent with a table per dimension | 6.48 | 6.47 |

The third row is what a card can unpack quickly: 19% less, about 110 of 605 ms, and not a bit lost. The packed copy could be made in the background like the groups; it takes 6.6 GiB of RAM more at 262K.

## 7. Next

- **The packed KV** of section 6: a kernel that unpacks a piece in well under 1 ms (16 MiB), first alone, then in the ring. By calculation 10-20% more speed behind 250K.
- **The check beside the next draft.** The groups no longer have to leave the card, but the ring takes the place of the newest cells, which a draft needs: 96 MiB more, and two graphs at once. By simulation 8-27% for new text and 1% for edits if the passes get 1.25 times slower next to a check; at 2 times nothing is left. Measure that first.
- A real agent session, on command.

## 8. Checks

2026-12-29: `gate rocm` 12 of 12 (357 s, record `a57cf78710f54d5f`); `lab ext repeat` on `readme-q4-mtp-rocm` and `readme-nemochonk-mtp`: 0 of 70 answers differ on both; `twice.py`, `exact.cpp` passed; the CPU and Vulkan builds pass. The gate runs with the KV in VRAM: it shows that nothing else changed.

Switch: `GGML_CUDA_KV_STREAM=0` goes back to whole layers.

Harness (git-ignored), `build_logs/r220-stream-check/`: `sim3.py`, `streambench.hip`, `checkbench.cpp`, `cmp.py`, `exact.cpp`, `entropy.py`, `rounds.py`; runs `d-stream` (pieces only), `d-final`, `s62`, `twice`, `deep250`.
