# R224: shorter passes for the drafts (Qwen3.8, one card, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, on by default. Nothing to set: `.\serve.ps1 qwen38 -Mtp -Ctx 262144` on one 16 GB ROCm card |
| Best result | a draft pass of 4 tokens behind 256K tokens takes **40 instead of 51 ms**. In the server a pass with its MTP steps takes 45.8 instead of 50.8 ms, and the first answer behind 250K writes 23.3 instead of 21.2 t/s in the same 11 rounds |
| Cost | none. No VRAM, no RAM. The new kernel is as exact as the old one or more (section 3), and the full KV still checks every token |
| Open question | one repeated answer was another text; 81 more repeats at that depth did not show it again (section 5) |
| Next step | the check beside the next draft: +10 to +12% behind 63K, +3 to +22% behind 250K by calculation, but it needs 96 MiB at the edge of the VRAM (section 6) |

Before: [R221](R221_packed_kv.md) section 7, [R216](R216_drafts_by_groups_in_the_server.md). Harness (git-ignored): `build_logs/r224-draft-passes/`.

## 1. Where a round goes

Behind 250K tokens a round is a draft of up to 48 tokens and one check over the full KV. The check takes 0.51 s, the draft about 17 passes, 0.8 to 1 s. So the passes are the larger part.

| A pass of 4 tokens behind 256K | ms |
| --- | ---: |
| the same pass with a short KV | 35 |
| attention on groups, processor (reads the cells of the opened groups) | 11-16 |
| the rest of that attention, the card | about 6, part of it at the same time |
| **together** | **51** |

Both of the larger parts had slack.

## 2. The processor: the opened groups

`dump_patch.py` wrote 25 real passes to disk, `cpubench.cpp` replays them without the card. A pass opens 590K cells for its four tokens. Only 401K of them are different ones, 205 MB. The old code read a group once per token.

| 4 tokens, processor alone, 7 threads | ms per pass |
| --- | ---: |
| before | 13.3-16.9 |
| every group once, for all tokens that open it | 9.8-10.9 |
| the cells in i8 with 16-bit arithmetic, scales in a table of their own | 11.1-12.2 |
| **i8, a group in one piece: its two scales, its K, its V** | **9.2** |
| the same with the groups of the last two passes read ahead | 7.2 |
| all data in the cache, the limit of the arithmetic | 5.6 |

- **i8 alone was no gain.** The scales lay apart, and each group cost two more misses of cache and address table. In one piece it is one.
- **Reading ahead.** Half of the cells that a layer opens were opened in the last two passes. They are read while the card is on its way to that layer. Prefetch instructions did nothing in the engine, plain loads do: 1.5 ms per pass.
- Leaving out V of cells with a small weight brings under 5% before it costs accuracy.

**Accuracy.** i8 has one scale per group for K and one for V. Against the f8 values it is off by 0.8% in the result of the opened cells. That only touches the draft. With the exact KV as reference, 4 x 256 tokens behind 102K (`kvlab`): KLD 0.0020, the same first token 98.6% of the time.

## 3. The card: weights under four bits

UD-IQ4_XS is a mix. 67 of its matrices on the card have fewer than four bits, 16% of the bytes there (`lowtypes.py` counts 68, one is the table of the input tokens in RAM). Times 4 tokens they took as long as matrices of twice their size:

- the old kernel loads a superblock in pieces of 2 and 4 bytes;
- it looks every four weights of the IQ types up in a table in VRAM.

`mmvq-grid.cuh` takes the bits in pieces of 16 bytes, 64 weights per lane, and keeps the table in the shared memory of a group. Real matrices of the model, `gridbench.hip`, µs:

| Matrix | 1 token | now | 4 tokens | now |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S, 17408 x 5120 | 112 | **67** | 132 | **78** |
| IQ3_S, 5120 x 17408 | 100 | **66** | 118 | **76** |
| IQ3_XXS, 17408 x 5120 | 105 | **60** | 143 | **73** |
| IQ3_XXS, 5120 x 17408 | 92 | **61** | 128 | **73** |
| IQ2_S | 82 | **55** | 125 | **72** |
| IQ2_XS | 96 | **40** | 117 | **63** |
| Q3_K, 5120 x 17408 | 66 | **61** | 113 | **77** |
| Q2_K, 5120 x 12288 | 42 | **21** | 84 | **41** |

**Four bits and more stay as they are.** IQ4_XS (56% of the bytes), Q4_K, Q5_K and Q6_K already read 550-610 GB/s in the old kernels, the memory is the limit. With the new kernel for K-quants a pass gained 0.1 of 33 ms, IQ4_XS nothing.

**Accuracy.** Distance from the exact product of the dequantized weights (`exactbench.hip`):

| | old | new |
| --- | ---: | ---: |
| IQ2_S, IQ2_XS | 3.2e-5 | 9e-8 |
| IQ3_XXS | 7.8e-6 | 1e-7 |
| IQ3_S, Q2_K | 0.8-1.1e-7 | 0.8-1.2e-7 |
| Q3_K, 1 token | 0.9-1.2e-7 | 1.4-1.7e-7 |
| Q3_K, 2 to 4 tokens | 0.8-1.0e-7 | 0.9-1.1e-7 |

For the first three types the old kernels divide sums of integers and cut the rest off, the new one does not. For the others both are at the rounding of f32.

A pass with a short KV, median, ms:

| Tokens | 4 | 3 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: |
| before | 35.3 | 34.5 | 33.5 | 30.7 |
| now | **33.1** | **32.5** | **32.0** | **29.4** |

This holds for every model with such matrices, on one card or two. The Q4_K_M file of Qwen3.8 has 4 of them, 1% of its bytes. Qwen4, NemoChonk and Muse have none.

**Fusions for 4 tokens are no way on.** With one token the products of gate and up and the function behind them are one kernel, with four they are three. `GGML_CUDA_MMVQ_FUSE_MAX_COLS=4` makes a pass 1.6 ms longer: IQ4_XS is the reason.

## 4. Speed

A pass of 4 tokens behind 256,000 tokens (`ppdepth.cpp`, median of the settled passes): 50.7 ms before, 42.2 with section 2, **40.4** with section 3 as well.

In the server, ms per pass with its three MTP steps (8 ms of it), all rounds of the run:

| Behind | R223 | section 2 | sections 2 and 3 |
| --- | ---: | ---: | ---: |
| 63K tokens | 48.6 | 45.5 | **43.4** |
| 250K tokens | 50.8 | 48.0 | **45.8** |

Answers of 384 tokens, one run each, t/s:

| | R223 | now | rounds |
| --- | ---: | ---: | --- |
| 250K: what does `llama_context` do | 21.2 | **23.3** | the same 11 |
| 250K: a Python module with tests | 34.0 | 32.2 | 9, now 10 |
| 250K: how a refrigerator works, in Russian | 26.8 | 31.7 | 10, now 9 |
| 63K: what does `llama_context` do | 35.5 | **40.5** | 12, now 12 |
| 63K: a Python module with tests | 51.4 | 47.2 | 11, now 14 |
| 63K: how a refrigerator works, in Russian | 38.8 | 46.1 | 14, now 11 |

Only the two lines with the same number of rounds compare like with like: **+10% and +14%**. In the others the drafts were right more or less often, and one round more or less is worth more than the shorter passes. Both code answers came out slower that way, both Russian ones faster than the passes explain. The time per pass above is the measure of this work, not these lines. The reading of the prompt (1,071 t/s behind 250K) and the peak of the VRAM (15,251 MiB) did not change.

The rule for the length of a draft knows the new price: 16 instead of 19 ms per token.

## 5. Checks

- `test-backend-ops -o MUL_MAT` for the six types: 84 of 84.
- `gate rocm`: 11 of 12, record `dc93ff77734c4c29`. The golden of Qwen3.8 Q4_K_M failed: the texts are the same in all four prompts, the probabilities are not. Its 4 matrices under four bits are the cause: with `GGML_ROCM_MMVQ_GRID=0` the golden of R223 still matches 4 of 4 bit for bit (`2fd42c57831f4ded`). So it was updated on purpose, and the run after that matches. KLD of the decode 0.000365, 0.000384 at R223; of prompts the same. Qwen4 has no such matrix and kept its golden.
- `lab ext repeat` was not run: launches, synchronisation and state copies did not change.
- **Repeated answers.** `twice.py` (two chats of 32K tokens in turns, every question twice) had one answer of four that was another text. The first check of that request, 25 rows behind 32,777 cells, chose another token than the same check did in every other run: its result was wrong or another one, not only the draft. Neither of the two changes computes anything in a check of 25 rows: the groups are off there, and the new kernel takes at most 4 columns. The one column that is left over when 25 are cut into slices of 8 (R173) could reach it, but only for matrices of up to 384 rows, and the smallest one with such weights has 5,120 (`lowshapes.py`).
  The same questions again and new texts, all behind 30-34K tokens: **81 repeated answers, 0 differ**, among them 15 with `GGML_CUDA_KV_PACK_CHECK=1`, where the card compared 4,096 packed pieces with the KV in RAM and found no wrong word. 48 more behind 17K tokens, where no groups are used, also repeat. The wrong answer followed a prompt that had just been read; the runs above had 16 such prompts, too few to exclude a rare race that is older than this note. The other candidate is a memory error, which this machine is known for. Not pursued further: rare errors are not hunted (user's rule).

Switch: `GGML_ROCM_MMVQ_GRID=0` = the old kernels.

## 6. Next

**Drafts under sampling** (found on 2026-12-30, done in [R225](R225_shared_draws.md)). Everything above is at temperature 0 without thinking. With thinking and the recommended sampling the same server wrote 11 instead of 44 t/s behind 62K; since R225 it writes 29.

**The check beside the next draft.** (At temperature 0. With thinking it is 6%, [R227](R227_errors_of_drafts_on_groups.md).) `pp-beside.txt`: next to a copy like that of a check a pass takes 54-57 instead of 41 ms, and the check 0.62 instead of 0.51 s. Put into the rounds of the real runs (`overlap.py`; a draft that turns out wrong loses what was drafted behind it):

| t/s | now | beside |
| --- | ---: | ---: |
| behind 63K, three answers | 40 / 47 / 46 | 44 / 52 / 51 |
| behind 250K, three answers | 25 / 33 / 33 | 26 / 38 / 40 |

The more often a whole draft is right, the more it brings: at 5 of 11 it is 3%, at 7 of 10 15%, at 8 of 9 22%. The calculation is on the good side: it takes for granted that the next draft also guesses the token that the check adds at the end. It needs a second set of buffers, 96 MiB. At 262K the card has 170 MiB left, so it would run at the edge there. At 128K it has 350.

**Drafts of the MTP block of varying length.** A pass takes 3 of them, 8 ms, and 2.7 tokens of 4 are right on average. One more costs about 3.4 ms and is right in about 28% of the passes: 2-3% by calculation, more if it is only tried when the block is sure.
