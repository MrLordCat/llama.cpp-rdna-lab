# R214: drafts by groups of KV cells, checked by the full KV (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | open. Errors of the drafts measured in the emulator, speed calculated from measured parts. Not in the engine |
| Best result | the draft is wrong once in 100 tokens over four questions and once in 45-60 on the two hard ones, hardly more behind 205K tokens than behind 102K, and always where it was unsure. Groups of 8 do as well as groups of 4, with half of the VRAM |
| Expected | at 262K with MTP on top: 17-21 t/s when drafts and checks take turns, 18-25 when they overlap; the text is that of the full KV. Today about 5 ([R213](R213_kv_in_ram_small_batches.md)) |
| Open question | the speed of the parts together: MTP over groups, several queries on the processor, a check beside a draft |
| Next step | section 6, step 1 |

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

Tokens per second, calculated:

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

Groups of 4 do not fit next to MTP, groups of 8 miss by a hair when the exact part is at its largest. Blocks of 2,048 cells would halve most of that part; their quality is not measured.

## 6. Next, each step with its own stop

1. **Drafts of the groups with MTP, stand-alone:** `loop.hip` with four queries per layer and groups of 8. The table above assumes 64 ms for such a pass at 262K; at 75 the result would be about 1.5 t/s lower. Stop and rethink beyond that.
2. The groups in the engine, made on the card when a block is full, compared with the emulator token by token.
3. Drafts and checks in turns. The text must equal that of the full KV. Expected 17-21 t/s at 262K.
4. Checks beside drafts, if step 3 leaves the card idle as calculated.
