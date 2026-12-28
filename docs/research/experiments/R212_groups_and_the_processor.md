# R212: groups of KV cells in VRAM, the exact ones on the processor (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | open. Quality measured in an emulator, speed with stand-alone kernels and threads. Not in the engine yet |
| Best result | 262K tokens of f8 KV with 0.5 GiB of VRAM (and up to 0.25 for the newest cells) instead of 8 (R211: 2 GiB). Attention 15.6 ms per token (R211: 22.4). KLD at 205K 0.00088 (noise 0.00040, q4_0 KV 0.00178) |
| Expected | Qwen3.8 on one card: about 23 t/s at 262K and 28 at 100K without MTP (estimates, section 6) |
| Open question | whether it is worth its error: since [R213](R213_kv_in_ram_small_batches.md) MTP over the full KV writes 15-27 t/s behind 62K tokens and 6 behind 200K |
| Next step | the groups as a drafter that the full KV checks: [R214](R214_drafts_by_groups.md). Prompts need no scheme (R213 section 2) |

Harness: `build_logs/r211-dense-kv/` (git-ignored): `kvlab.cpp` with `clusters.inc` (the emulator), `loop.hip` and `loop_cpu.cpp` (card and processor together), `loop_only.cpp` (the processor alone),
`cpuslice.cpp` (weights on the processor). Related: [R211](R211_dense_kv_in_ram.md), [R185](R185_experts_on_the_cpu.md).

## 1. The idea

R211 keeps a 2-bit copy of every cell in VRAM and fetches the cells that matter exactly. The copy takes 2.1 GiB at 262K, and the card has to go through all of it for every token. Two changes:

1. **Groups instead of cells.** Cells with similar keys form a group of 2 or 4. VRAM holds one mean K and one mean V per group, at 2 bits. A group that can matter to a query is opened: its cells are computed exactly.
   The others count as one cell with the weight of the group. It is the idea of the far field in simulations of gravity; for attention it was published as
   [Multipole Attention](https://arxiv.org/abs/2506.13059).
2. **The processor computes the opened cells.** They are in RAM anyway. The card sends the 24 queries of a layer and the list (about 25 KB), sums the groups meanwhile, and adds what comes back. No cache of fetched cells in VRAM is needed; at
   R211's rates it would have been about 400 MB.

Groups are made by k-means inside blocks of 4,096 cells, per layer and KV head, two rounds. The last 1,024 cells, the unfinished block and the answer stay exact in VRAM.

## 2. Quality

Same method as R211: answers to questions on repository text, the attention output of all 16 layers replaced. If one query head opens a group, all six of its KV head use it.

102K tokens, four questions, 256 tokens:

| Scheme | KLD | VRAM per 100K cells | Exact cells per KV head |
| --- | ---: | ---: | ---: |
| the whole KV, f8 (noise) | 0.00027 | 3,125 MiB | |
| the whole KV, q4_0 | 0.00130 | 1,758 | |
| copy of R211, 2 + 1 bits | 0.00039 | 586 | 1,917 |
| **groups of 2, 2 + 2 bits** | **0.00034** | 391 | 2,567 |
| **groups of 4, 2 + 2 bits** | **0.00046** | 195 | 2,827 |
| groups of 4, 4 + 2 bits | 0.00041 | 293 | 2,656 |
| groups of 4, 2 + 1 bits | 0.00056 | 146 | 2,829 |
| groups of 4, threshold 0.0002 | 0.00064 | 195 | 1,477 |
| groups of 8, 2 + 2 bits | 0.00064 | 98 | 2,851 |
| groups of 16, f8 means | 0.00085 | 195 | 2,595 |
| groups of 32 / 64, f8 means | 0.00236 / 0.00319 | 98 / 49 | 2,466 / 2,355 |

The threshold is a probability of 0.0001 where nothing else is said. VRAM is without the scales, about 5% more. Most rows of this table used five rounds of k-means; two gave the same for groups of 4 (0.00046 and 0.00045), and
everything at 205K used two. Small groups with coarse means beat large groups with exact means at the same size: compare 4 at 2 bits with 16 at 8 bits.

205K tokens, two questions (one in Russian), 128 tokens:

| Scheme | KLD | Exact cells per KV head |
| --- | ---: | ---: |
| the whole KV, f8 (noise) | 0.00040 | |
| copy of R211, 2 + 2 bits | 0.00063 | |
| copy of R211, 2 + 1 bits | 0.00088 | 2,181 |
| **groups of 2, 2 + 2 bits** | **0.00076** | 2,802 |
| groups of 4, 2 + 2 bits | 0.00130 | 3,021 |
| groups of 4, 4 + 2 bits | 0.00110 | 2,834 |
| **groups of 4, 2 + 2 bits, threshold 0.00005** | **0.00088** | 5,645 |
| groups of 8, 2 + 2 bits | 0.00199 | 2,979 |
| the whole KV, q4_0 | 0.00178 | |

**Groups lose more with depth than the copy does**, and most of it on the Russian question (0.0013-0.0032, noise 0.00054). A lower threshold brings it back, and that costs time on the processor, not VRAM. 128 tokens are few: differences below about 0.0002
say nothing.

Writing on its own, 64 tokens per question at 205K, groups of 4 with threshold 0.00005, every token under the scheme: the hidden record is found, the Russian answer is the same as with the whole KV (63 of 63 tokens), the English one the
same for 46 of 63 and then another wording of the same content.

Neighbours in the text are no replacement for k-means: groups of 16 neighbours gave 0.00198 at 8K where similar cells gave 0.00037.

## 3. The processor

`loop_cpu.cpp`, Ryzen 7 5800X3D, 7 threads, real sizes (6.7 GB of cells at random places), 3,000 cells for each of the 4 KV heads of 16 layers:

| | ms per token |
| --- | ---: |
| first version | 10.5 |
| the same with all cells in the cache | 9.7 |
| K of two and V of four cells at a time | 6.6 |
| **and f8 converted without denormal floats** | **5.5** |
| the same with all cells in the cache | 4.2 |

The first version looked limited by the RAM and was not: it was the arithmetic. It wrote the result back after every cell. Its test data also had a quarter of f8 subnormals, which real cells do not; the last three rows use normally
distributed values, so a part of the step from 10.5 to 6.6 is the data.

## 4. Card and processor together

`loop.hip`, one card, random data: score the groups, choose, hand over, sum the groups, wait for the processor, add. 16 layers:

| Cells | Groups of | Exact cells | VRAM | ms per token | of it the processor works |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 102K | 4 | 2,837 | 200 MiB | 6.6 | 4.4 |
| 102K | 2 | 2,626 | 400 | 8.8 | 5.0 |
| 205K | 4 | 5,588 | 400 | 13.5 | 9.5 |
| 205K | 2 | 2,981 | 800 | 12.6 | 6.1 |
| **262K** | **4** | 6,185 | **512** | **15.6** | 10.9 |
| **262K** | **2** | 3,222 | 1,024 | **14.8** | 6.8 |
| 262K, copy of R211 | 1 | | 2,048 | 22.4 | |

The hand-over itself is cheap: with an empty list the processor's side takes 0.11 ms for all 16 layers.

## 5. Weights on the processor

The other way to free VRAM: the processor takes a few rows of every matrix, the card the rest. `cpuslice.cpp`, real weights, 8 threads:

| Share | VRAM freed | 1 token | 64 tokens |
| ---: | ---: | ---: | ---: |
| 3% | 345 MiB | 11.3 ms | 304 ms |
| 6% | 712 | 22.4 | 609 |
| 10% | 1,190 | 37.0 | 1,009 |

- Writing: 3% could run beside the card, which needs about 28 ms for a token. But it takes up to 448 hand-overs per token, and in the 16 layers with a KV cache the processor is busy with cells.
- Prompts: 304 ms for 64 tokens would hold reading at about 210 t/s. There the slice has to travel to the card instead: 345 MiB are 27 ms per batch.
- Per MiB it is much dearer than groups: going from groups of 2 to groups of 4 frees 512 MiB at 262K for 4 ms more of the processor. Kept as a reserve, not planned.

## 6. What it adds up to at 262K

Estimates, nothing here has run in the engine.

- **Speed.** The rest of the model takes about 28 ms per token (R211). With 15 ms of attention that is about 23 t/s at 262K, 24 at 205K, 28 at 100K. Today: 3.3 t/s at 62K.
- **VRAM.** Groups of 4 take 0.5 GiB, the exact part (up to about 8K cells) 0.25 GiB. The plan with 48K of context has 1.5 GiB of KV and peaks 126 MiB above the budget, so 262K would end about 600 MiB below it. That closes the open
  200-400 MiB of R211.
- **MTP.** Its block is 351 MiB of weights and one more KV layer. By this count it could fit with groups of 4, not with groups of 2. A round then has several queries per layer for the processor, which is not measured.

## 7. Next

1. The engine, writing first: groups made on the card when a block of 4,096 cells is full, the exact KV in RAM, the kernels of `loop.hip`, the threads of R185. Compared with the emulator and with the full KV on two cards.
2. Prompts: a batch needs many cells exactly. Measure whether groups with a low threshold serve there too, or the whole KV has to pass the link once per batch (0.6 s at 262K).
3. Several queries at a time on the processor, for drafts and MTP.
4. A larger check of the quality: more questions, languages and depths than the two at 205K.
