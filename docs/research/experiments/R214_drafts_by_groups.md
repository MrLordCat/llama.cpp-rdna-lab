# R214: drafts by groups of KV cells, checked by the full KV (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | open. Step 1 done: every part of a draft pass is measured (section 7), only their sum is calculated. Not in the engine |
| Best result | the draft is wrong once in 100 tokens over four questions and once in 45-60 on the two hard ones, hardly more behind 205K tokens than behind 102K, and always where it was unsure. Groups of 8 do as well as groups of 4, with half of the VRAM |
| Expected | at 262K, drafts and checks in turns, all costs counted: 18-21 t/s on mixed text, 17-18 on hard text; the text is that of the full KV. Today about 5 ([R213](R213_kv_in_ram_small_batches.md)) |
| Open question | whether the engine reaches the sum of its parts |
| Next step | section 6, step 2 |

Goal (user, 2026-12-28): 20 t/s or more at 262K of context on one card.

Harness (git-ignored): `build_logs/r211-dense-kv/kvlab.cpp` (prints where a scheme picks another token than the full KV), `rounds.py` (turns that into tokens per second). Related: [R212](R212_groups_and_the_processor.md).

## 1. The question

A check of a draft reads the full KV over the link: 0.64 s at 262K, for one token or for forty. The answer then stays exact, and the speed depends on how many tokens in a row a cheap draft gets right. R213 assumed 98.5-99% from 256 tokens.
Here it is measured on 512 to 1,024 tokens per scheme.

## 2. A mistake in the emulator, found on the way

The first run gave the exact scheme a KLD of 0.070 instead of 0.0003. From the second batch of 64 tokens on, the emulator did not see the answer's own earlier tokens. Fixed; the exact scheme gives 0.00029 again (8K, four answers, 256 tokens at most).
**The tables of R211 and R212 are not affected:** they used 64 tokens per question, one batch.

## 3. How often a draft is wrong

"Wrong": the first choice differs from that of the full KV on the same text so far. Answers of 256 tokens, means of K and V at 2 bits, blocks of 4,096 cells, two rounds of k-means.

| Depth, questions | Scheme | Exact cells per KV head | Wrong | KLD | Tokens per check, drafts of 32 / 64 |
| --- | --- | ---: | ---: | ---: | ---: |
| 102K, four | groups of 4, threshold 0.0001 | 2,676 | 6 of 1,024 | 0.00079 | 30.1 / 51.2 |
| | **groups of 4, 0.0004** | 702 | 10 of 1,024 | 0.00186 | 26.9 / 44.5 |
| | groups of 4, 0.0016 | 169 | 24 of 1,024 | 0.00500 | 23.3 / 32.0 |
| 205K, the two hardest | groups of 4, 0.00005 | 6,053 | 8 of 512 | 0.00108 | 25.6 / 42.7 |
| | groups of 4, 0.0004 | 845 | 11 of 512 | 0.00402 | 24.4 / 34.1 |
| | **groups of 8, 0.0002** | 1,622 | 9 of 512 | 0.00455 | 24.4 / 36.6 |
| | the full KV, computed by the emulator (noise) | | 2 of 512 | 0.00041 | 30.1 / 56.9 |

- **A draft may be much coarser than an answer.** A KLD ten times the noise costs few wrong tokens. That makes the processor's part small: 700-1,600 cells instead of 3,000-6,000.
- **8, 9 and 11 of 512 are the same number** as far as this sample can tell. What it does show is that finer thresholds and smaller groups do not pay.
- Every wrong token had a confidence of 0.6 or less, at 205K below 0.5. About 10% of all tokens are below 0.5.
- **The question decides, not the depth.** With groups of 4 at 0.0004 the same two questions had 10 errors in 512 tokens at 102K and 11 at 205K. The other two, quoting code and writing a class, had none at 102K; they were not measured at 205K.

## 4. What that gives

`rounds.py` walks through the measured errors. Measured inputs: the groups on the card (6.1 ms per token at 262K), the processor (1.75 ms per 1,000 cells), the link, the tokens per pass of the MTP head (2.6 with drafts of 3; R213 had 2.4-3.5).
Guesses: 28 ms for the rest of a pass and 2 ms for each further token in it, 100 ms of card work in a check that a draft beside it has to wait for.

Tokens per second, calculated. **Section 7 replaces the guesses by measurements**; the numbers there count.

| Text (errors measured at) | Check over the link | Scheme | Groups alone, in turns | With MTP, in turns | With MTP, overlapped |
| --- | --- | --- | ---: | ---: | ---: |
| four questions (102K) | 100K, 0.25 s | groups of 4, 0.0004 | 18.8 | 26.8 | 28.4 |
| two hard ones (205K) | 200K, 0.5 s | groups of 4, 0.0004 | 14.5 | 19.1 | 21.2 |
| two hard ones (205K) | 200K, 0.5 s | groups of 8, 0.0002 | 14.0 | 18.2 | 20.2 |
| four questions (102K) | **262K, 0.64 s** | groups of 4, 0.0004 | 15.3 | 21.2 | 25.5 |
| two hard ones (205K) | **262K, 0.64 s** | groups of 4, 0.0004 | 13.3 | 17.2 | 18.2 |
| two hard ones (205K) | **262K, 0.64 s** | groups of 8, 0.0002 | 13.0 | 16.5 | 18.7 |

- **Groups alone do not reach 20 t/s at 262K. With MTP mixed text does (21-25), hard text ends just below (17-19).** MTP is worth 4-6 t/s, the overlap 1-4 more.
- Errors at 262K itself were not measured.
- At temperature 0. With sampling a draft is accepted less often; not measured.

## 5. VRAM at 262K

The plan of R213 peaks at 14,915 MiB, 506 below the budget of 15,421. It already holds the MTP block and the copy of one KV layer that a check needs.

| | Groups of 4 | Groups of 8 |
| --- | ---: | ---: |
| means of K and V, with scales, MiB | 540 | 270 |
| newest cells, exact (up to 8K), MiB | 250 | 250 |
| left of 506, MiB | **-284** | **-14** |

Groups of 4 do not fit next to MTP, groups of 8 miss by a hair when the exact part is at its largest. And a check of N tokens must be able to take N tokens back: the buffer for that grows from 180 MiB (8 tokens) to about 262 (32) and
367 (63, from the server log), and the graph for wide batches takes more. Section 7 has the way out.

## 6. Next, each step with its own stop

1. **Done (section 7).** Drafts of the groups with MTP, stand-alone. The table above assumes 64 ms for such a pass at 262K, 75 was the limit: 55.5 ms.
2. The groups in the engine, made on the card when a block is full, compared with the emulator token by token.
3. Drafts and checks in turns. The text must equal that of the full KV. Expected 17-21 t/s at 262K.
4. Checks beside drafts: 1.5-3 t/s by calculation, but they need the groups and the copy of a KV layer in VRAM at the same time (section 7). Only if step 3 leaves room.

## 7. Step 1: the parts of a draft pass, measured

**Groups and processor**, `loopt.hip`: 262K cells in groups of 8, 256 MiB of means, 1,600 exact cells per token and KV head, 16 layers, one card and 7 threads. Four and six equal tokens give the result of one (relative difference 1e-5).

| Tokens per pass | ms per pass | the card alone | the processor |
| ---: | ---: | ---: | ---: |
| 1 | 4.95 | 3.75 | 2.54 |
| 2 | 8.19 | 6.44 | 4.78 |
| **4** | **16.17** | 12.41 | 10.22 |
| 4, first version | 23.15 | 12.42 | 17.10 |

The first version had every query head on the card wait for the processor: 96 groups polled one flag over the link, and the processor read its cells at 60% of its speed. One waiting lane is enough.

**The rest of the model**, `ppdepth` at 8K with the KV in VRAM, so with attention over 8K exact cells: 27.2 ms for one token, 29.1 for two, 31.0 for four, 39 for six, 52 for a check of 32.

**The MTP head**, the server at 16K: a round with drafts of 3 takes 38.6 ms, so 2.7 ms per step, and gives 2.5 (Russian), 2.8 and 3.3 (code) tokens. Drafts of 5 take 51.5 ms for 3.0-3.6 and are slower.

Together **55.5 ms per draft pass** at 262K. More errors of groups of 8, same method as section 3:

| Depth, questions | Scheme | Exact cells | Wrong |
| --- | --- | ---: | ---: |
| 102K, four | groups of 8, 0.0002 | 1,361 | 15 of 1,024 |
| 205K, two hard ones | **groups of 8, 0.0002** | 1,622 | 9 of 512 |
| | groups of 8, 0.0004 | 800 | 14 of 512 |
| | groups of 8, 0.0008 | 387 | 21 of 512 |
| | groups of 8 in blocks of 2,048, 0.0004 | 796 | 17 of 512 |

0.0002 is the right threshold: coarser ones save the processor less than the extra checks cost.

**VRAM.** The copy of one KV layer that a check needs is 512 MiB at 262K, and a draft does not use it. The means (270 MiB with scales) and the newest cells (163 MiB) can live there and come back from RAM after each check, 32 ms per
round. The recurrent state goes to RAM and back around a draft, 22 ms. Then only the larger buffer for taking tokens back is new, about 80 MiB for 32 tokens and 190 for 63, and the graph for wide batches.

**The sum**, in turns, with these 54 ms per round, t/s for 2.5 / 2.8 / 3.3 tokens per pass:

| Text (errors at) | Link | Drafts of 32 | Drafts of 64 |
| --- | --- | ---: | ---: |
| four questions (102K) | 100K, 0.25 s | 24.9 / 26.8 / 29.6 | 24.5 / 26.8 / 30.3 |
| four questions (102K) | 200K, 0.5 s | 20.2 / 21.4 / 23.1 | 21.4 / 23.1 / 25.7 |
| four questions (102K) | **262K, 0.64 s** | 18.2 / 19.2 / 20.6 | 20.0 / 21.5 / 23.7 |
| two hard ones (205K) | 200K, 0.5 s | 18.4 / 19.5 / 21.2 | 18.0 / 19.4 / 21.6 |
| two hard ones (205K) | **262K, 0.64 s** | 16.7 / 17.6 / 18.9 | 16.8 / 18.1 / 20.0 |

The card's part is counted at 262K everywhere, so the rows for 100K and 200K are a little low.

**Tried, small:** ending a draft where the doubt has added up instead of after a fixed number of tokens (`doubt.py`). All 24 errors were among the 158 tokens with a confidence below 0.55, none among the other 1,378. Still it is worth about
1 t/s on hard text and nothing on mixed text, because the check costs the same for a short draft.
