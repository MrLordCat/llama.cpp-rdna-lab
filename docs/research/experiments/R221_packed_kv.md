# R221: the KV goes over the link packed, without loss (Qwen3.8, one card, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, on by default. Nothing to set: `.\serve.ps1 qwen38 -Mtp -Ctx 262144` on one 16 GB ROCm card |
| Best result | file edits behind 250K tokens **57 t/s instead of 50**, new code 36 instead of 33, the same texts. A check of a draft takes 505 instead of 602 ms, bit for bit the same logits |
| Cost | up to 6.9 GiB of RAM at 262K, about 24 GiB in all. No VRAM |
| Open question | what else makes a check shorter: up to 60K tokens the card is the limit again (section 4) |
| Next step | reading prompts: done in [R222](R222_prompt_attention.md), 400 -> 253 s |

Before: [R220](R220_kv_in_pieces.md). There a check of a draft had become the time of the link and nothing else, and section 6 had measured that 19% of an f8 KV is redundant.

## 1. The code

A value of E4M3 has a sign, 4 bits of exponent and 3 of mantissa. Sign and mantissa are noise. The exponents of one dimension are mostly three neighbours. Codes for the exponent that a card can read in parallel, on the KV of 256,000 tokens, a table per dimension and block of 4,096 cells:

| Exponent as | Bits | Size of the KV |
| --- | ---: | ---: |
| **digits of 2 bits: 0-2 = the next three ranks, 3 = read on** | 2.59 | 0.824 |
| two such digits, then the exponent itself | 2.68 | 0.834 |
| the best prefix code | 2.51 | 0.814 |
| entropy | 2.45 | 0.806 |

The first one is 1% larger than the best and needs no table to be read: the length of a code is the number of ones at its end.

`kv-pack.h`: a block is 4,096 cells of K or V. Sign, mantissa and the first digit lie where they always are. The other digits (a quarter of the values has some) follow each other per lane of the card, 4 dimensions of 128 cells, and the place where a lane starts is written down. With tables and places a block takes 0.829 of its bytes.

| Alone, `packbench.hip` | |
| --- | ---: |
| unpacking on the card | **275 GB/s**, 0.06 ms for a piece of 16 MiB that takes 1.2 ms on the link |
| packing, one thread / eight | 0.7 / 5 GB/s |
| 48 real blocks, a constant and a skewed one, processor and card | every byte the same |

The size hardly depends on layer or depth: 0.828 to 0.834 for 8,192 cells of all layers, 0.840 at most for one layer. So every piece has a place of the same size, 13.75 of 16 MiB; one that does not fit goes over the link as before.

## 2. In the engine

- **Packing** (`ggml_kvp_store` in `kv-pack-cpu.cpp`): two threads of low priority pack a piece (K and V of 8,192 cells of a layer) as soon as its cells are final. The groups of R216 already know when that is. 8,192 tokens of a prompt take 8 to 20 s to read and 0.2 s to pack.
- **The ring** of R220: a packed piece is one copy instead of two. The card unpacks it into the last slot, which now belongs to that, and frees its slot before the attention begins.
- Only passes over the full KV of up to 128 tokens use it. A piece that is not packed yet goes as it is, so nobody waits for the packing.

**A stale piece would be a wrong answer.** For groups a mistake costs a draft some quality; the packed KV decides tokens. Every write into the KV is told before the next graph starts (`written_take`: batches, loaded states, shifts, parked chats), and pieces from there on are dropped. One gap is closed: a short chat after a long one did not tell what it had overwritten until it was 12K tokens long. The default settings could not run into it, others could.

## 3. A check

`checkbench.cpp`, 49 rows, ms:

| Behind | R220 | Now |
| --- | ---: | ---: |
| 256,000 tokens | 602 | **505** |
| 102,400 | 248 | 211 |
| 61,440 | 153 | 151 |

The logits are the same bits in all eight pairs, packed against not (8 to 65 rows, behind drafts on groups as well).

## 4. Where the card is the limit

Behind 61,440 tokens, ms:

| Rows | 8 | 17 | 33 | 49 | 65 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R220 | 150 | 149 | 151 | 153 | 164 |
| Now | 128 | 128 | 132 | 151 | 165 |

With the packed KV the link needs 128 ms, but the card itself needs 150 for 49 rows. So drafts of 48 tokens gain nothing there, those of 32 do. A shorter check at such a depth is a matter of the kernels for 32 to 64 rows.

## 5. Speed

The tests of R218 and R220, one run each, temperature 0, t/s:

| | R220, 250K | Now, 250K | R220, 62K | Now, 62K |
| --- | ---: | ---: | ---: | ---: |
| a parameter for a PowerShell script | 50.9 | 59.0 | 142.8 | 144.4 |
| type hints for a Python file | 52.4 | 60.8 | 155.5 | 157.6 |
| typos in a Russian text | 39.0 | 44.7 | 107.1 | 109.3 |
| a new entry in a JSON file | | | 128.7 | 122.2 |
| **all edits** | **49.6** | **57.4** | **139.0** | **138.9** |
| new C++ code | 33.1 | 35.6 | 50.4 | 41.7 |
| an explanation in Russian | | | 32.4 | 31.4 |
| peak of VRAM, MiB | 15,225 | 15,239 | 15,092 | 15,073 |

- Behind 250K tokens all five answers are the same text as in R220. The checks went from 617 to 521 ms (median of the first edit).
- Behind 62K the edits are the same text. The new code went another way from character 284 on: drafts are a little shorter now, because their best length follows the price of a check, and a check of another width rounds differently. Of its 280 drafted tokens 38 were wrong, in R220 21 of 265. That is luck of one text, both ways. The JSON edit needed one check more.

Ordinary questions behind 250,063 tokens (`deep.py`, 384 tokens each, no file to copy):

| t/s | R220 | Now |
| --- | ---: | ---: |
| what does `llama_context` do | 19.3 | 19.0 |
| a Python module with tests | 28.8 | 29.1 |
| how a refrigerator works, in Russian | 29.3 | 31.7 |

Every check is 92 ms shorter here too (604 -> 512), but without copies most of a round is the draft: 48 tokens take 16 to 22 passes, 0.9 to 1.3 s. The first nine rounds
of the first answer are the same in both runs and show the gain without luck: 6%. After that one or two lost drafts more or less decide the number.

## 6. Checks

- **`GGML_CUDA_KV_PACK_CHECK=1`** (for tests): the card compares every unpacked byte with the KV in RAM. Two chats in turns (`twice.py`), 4,096 pieces: 0 wrong, the same answers twice.
- **The check can fail:** with the line that drops stale pieces taken out, the same test stops at the second chat.
- 2026-12-29: `gate rocm` 12 of 12 (357 s, record `4bba301114e74608`); `lab ext repeat` on `readme-q4-mtp-rocm` and `readme-nemochonk-mtp`: 0 of 71 answers differ on both; `lab-unit` and the CPU and Vulkan builds pass. The gate runs with the KV in VRAM: it shows that nothing else changed.
- `scripts/lab` took the pinned RAM of the packed KV for paged-out VRAM and stopped the first long run. Windows has one counter for both. The server now says what it pins after the load, and `memwatch.py` takes that off. What is left, 853 MiB, was there in R220 as well (689 at its end): buffers of the recurrent states. The VRAM in use never went down.

Switches: `GGML_CUDA_KV_PACK=N` threads (default 2), `0` = off, no RAM taken. Packing stops when less than 4 GiB of RAM would be left.

## 7. Next

- **Prompts.** Reading 250K tokens takes 400 s. Packing does not help there: the copies already hide behind the work of the card (R213). What grows with the depth is the attention itself, 0.7 s per 1,024 tokens and 100K cells.
- **The passes of a draft.** Behind 250K tokens they are now two thirds of a round with new text: 47-55 ms for 2.5 tokens on average.
- The kernels for 32 to 64 rows (section 4).
- The check beside the next draft, R220 section 7.

Harness (git-ignored), `build_logs/r221-packed-kv/`: `codes.py` (the codes of section 1), `sizes.cpp`, `packbench.hip`, `checkbench.cpp`, `checks.py` (times of the checks in a server log), `shared.py`; runs `s62`, `d250`, `twice-check`, `twice-nodrop`, `deep250`.
