# R222: an own attention kernel for prompts (Qwen3.8, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, on by default for batches of 12 tokens and more over an f8 KV |
| Best result | Qwen3.8 on one card reads 250K tokens in **253 s instead of 400** (988 t/s instead of 625). The attention itself takes 17.6 instead of 49.4 ms per layer |
| Cost | none. No more VRAM, the error against exact arithmetic is a little smaller than before |
| Open question | how much of the other 640 ms of a batch, the weights, can go the same way (section 6) |
| Next step | done in [R223](R223_prompt_weights.md): 9% more, not the third that section 6 hoped for |

Before: [R221](R221_packed_kv.md) section 7, [R213](R213_kv_in_ram_small_batches.md). Harness (git-ignored): `build_logs/r222-deep-prompt/`.

## 1. Where the time goes

A batch of 1,024 tokens behind 103K, every node timed on its own (`ppdepth.cpp`, `nodes.py`): 1,547 ms, of these

| | ms | |
| --- | ---: | ---: |
| attention, 16 layers | 791 | 51% |
| products with weights, 300 of it IQ4_XS | 546 | 35% |
| everything else | 210 | 14% |

The copies of the KV hide behind that work, as R213 said. The attention is the part that grows with the depth.

**How far is it from the card?** 49.4 ms per layer are 53 TFLOPS. A test kernel that does nothing but f8 products reaches 300 (`limits.hip`, one RX 9070 XT). So a dense kernel could be several times faster.

**Can cells be skipped instead?** No. With exact scores of three layers (`dumpq.cpp`, `refq.cpp`), 85 to 98% of the 16 x 16 tiles hold a weight that still counts in f8, even when the final maximum is known in advance.

## 2. The kernel

The old one shares a tile of 16 tokens between 8 warps. Scores, weights and results go through shared memory, with barriers in between, and the values are loaded 8 bytes per lane and cache line.

In `fattn-prompt.cu` one warp of 32 lanes owns 16 tokens of one head and keeps their whole result, 16 x 256 numbers, in its registers. No shared memory, no barriers. That fits because nothing has to change its lane:

- **Scores = K x Q.** In the result of that product a lane has one token and eight cells. This is exactly the shape in which the next product wants its weights.
- **Result = V x P.** This one needs eight cells of one dimension per lane, the cache has them the other way round. But the order of the dimensions inside the tiles is free. So a lane loads 16 neighbouring values of eight cells, turns the bytes around in its own registers, and every tile takes one of the 16.
- **Loads** are whole cache lines: 4 lines per 512 bytes for V, 16 for K.
- **The scale.** The weights are f8 relative to a base. The base moves only when a score is more than 0.8 (as a power of two) above it, so the result is rescaled a few times per head instead of at every step. The sum of the weights is taken after rounding, from the same numbers that multiply V.

Heads of 128 work the same way with 32 tokens per warp. Small batches do not fill the card, so up to 8 warps share the cells of a token and a second small kernel adds the parts. The checks of drafts (R220) use it as well.

| One layer, 1,024 tokens, 103K cells | ms | TFLOPS |
| --- | ---: | ---: |
| before | 49.4 | 53 |
| **now** | **17.6** | **148** |
| the same with all reads from the nearest cache | 13.3 | 196 |

Loading V earlier, to hide the latency, made it slower (22.5 ms): the loop ran out of registers and spilled.

## 3. Speed

Batches of 1,024 tokens without the server, one card, ms:

| Behind | Before | Now |
| --- | ---: | ---: |
| 23.5K tokens, KV in VRAM | 833 | 724 |
| 103K, KV in RAM | 1,427 | 921 |
| 257K, KV in RAM | 2,640 | 1,367 |

Smaller batches behind 105K, ms: 512 tokens 764 -> 498, 256: 458 -> 343, 136: 380 -> 317. With the KV in VRAM it is faster from 12 tokens on and equal at 9.

Whole prompts through the server (`deep.py`, one run each, hidden record found every time):

| | Before | Now |
| --- | ---: | ---: |
| 250,063 tokens (R221) | 625 t/s, 400 s | **988 t/s, 253 s** |
| 63,594 tokens (R216) | 1,126 t/s, 56 s | **1,347 t/s, 47 s** |

Writing did not get slower: 17.3, 37.6 and 29.9 t/s behind 250K (R221: 19.0, 29.1, 31.7), 34.5, 46.9 and 38.3 behind 63K. The texts are other ones,
so the difference is mostly the luck of the drafts. VRAM peak 15,237 MiB as before.

A check of a draft behind 61,440 tokens, ms (R221 section 4, there the card was the limit):

| Rows | 17 | 33 | 49 | 65 | 97 |
| --- | ---: | ---: | ---: | ---: | ---: |
| before | 128 | 132 | 151 | 165 | 191 |
| now | 128 | 129 | 138 | 149 | 175 |

Other models:

- **Muse Glimmer Q6**, two cards: `readme-muse` L3 1,976 against 1,986 t/s, no change; answers right. Without the server behind 100K a batch takes 1,431 instead of 1,578 ms.
- **NemoChonk**: `readme-nemochonk-mtp` runs with it, 2,404 t/s at 53K, answers right. No neighbouring run without it.
- **Qwen4** has its own sparse attention and does not use it: same bits.

## 4. Accuracy

Against exact arithmetic on the same f8 keys and values, mean relative error of a head (32 tokens x 24 heads):

| Layer | Old kernel | New |
| --- | ---: | ---: |
| 3 | 0.0106 | 0.0101 |
| 31 | 0.0226 | 0.0222 |
| 63 | 0.0053 | 0.0039 |

KLD against the same model with an f16 KV, 3 x 8,192 tokens of wikitext:

| | mean KLD | same first token | PPL |
| --- | ---: | ---: | ---: |
| f16 KV | 0 | 100% | 6.536 |
| f8 KV, old kernel | 0.0123 ± 0.0033 | 98.47% | 6.674 |
| **f8 KV, new kernel** | 0.0127 ± 0.0033 | 98.58% | 6.668 |
| f8 KV, products in f16 | 0.0129 ± 0.0036 | 98.81% | 6.650 |

The kernels are the same within the noise. What f8 costs here comes from storing the KV in f8, nearly all of it in the third piece of text.

## 5. Checks

- `test-backend-ops -o FLASH_ATTN_EXT -p range=1`: 20 of 20 (heads of 128 and 256, 1 to 1,024 rows, incomplete tiles, ranges that do not begin at 0).
- `gate rocm` 12 of 12: q38 (record `c9357c8f0abf447e`) with new golden answers, because the rounding is another one; q4 (record `a1c8af65dd0042f0`) matches its old ones. Prompt KLD of q38 0.000501.
- `lab ext repeat readme-nemochonk-mtp`: 0 of 73 answers differ.

Switch: `GGML_ROCM_FATTN_PROMPT=N`, the least tokens of a batch (default 12), `0` = the old kernels.

## 6. Next

- **The products with weights.** They are now most of a batch: 546 of 921 ms behind 103K, and nearly everything up to 60K. The IQ4_XS kernel runs at about 106 TFLOPS, while f8 and i8 tiles can do 300. The plan of section 2 fits there too: one warp keeps 16 rows of the weights times 128 tokens in registers, scales as whole numbers, one conversion per 256 columns. Estimate, not measured: 546 -> 330 ms, so 250K tokens in about 200 s.
- Reads between the caches still cost 4 of 17.6 ms.
