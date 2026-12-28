# R211: the KV cache of a dense model in RAM (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | open, continued in [R212](R212_groups_and_the_processor.md): a third of the VRAM, and the exact cells on the processor. Measured in an emulator, not in the engine yet |
| Best result | a 2-bit copy of the KV in VRAM + the exact f8 cells that matter out of RAM: KLD 0.00063 at 205K tokens (noise 0.00040, q4_0 KV 0.00178), 13 MB per token over the link instead of 6.7 GB |
| Expected | Qwen3.8 on one card: about 26 t/s at 100K and 20 at 262K (estimates, section 5), 3.3 at 62K today |
| Open question | about 200-400 MiB of VRAM for 262K, and how fast long prompts are read when each batch needs the exact KV |
| Next step | the scheme in the engine for writing, section 6 |

Harness: `build_logs/r211-dense-kv/` (git-ignored): `kvlab.cpp` (the emulator), `scan.hip` (the kernels alone), `prompt.py`. Related: [R210](R210_one_card_475k.md),
[D158](D158_kv_cache_in_host_ram.md) (the KV of Qwen4 in RAM), [D161](D161_strata_items.md) (Qwen3.8 with the KV in RAM, Vulkan).

**Correction ([R213](R213_kv_in_ram_small_batches.md), the same day):** the 3.3 t/s below were half a matter of the engine. Batches under 128 tokens read the KV in place at 6 GB/s; with the copy that prompts use a token takes the time of the link,
8.0 t/s at 62K, and MTP makes it 15-27. Long prompts lose nothing with the KV in RAM.

## 1. The problem

Qwen3.8 IQ4_XS takes 12.8 GiB of a 16 GB card. 16 of its 64 layers have a KV cache: 4 heads of 256 values, with f8 2 KiB per layer and 32 KiB per token of context. 48K of context is 1.5 GiB and fits,
262K is 8 GiB. Every token reads all of it.

Baseline, one card, `serve.ps1 qwen38 -Ctx 262144` (13 of 16 KV layers in RAM), a prompt of 62K tokens: read at 1,136 t/s, **written at 3.3 t/s**. The KV takes 275 ms per token, which is 6 GB/s, half of what the
link gives. The plan also ends 770 MiB above the WDDM budget and spills 342 MiB. At 262K the same arithmetic gives less than 1 t/s.

At the full 13.4 GB/s it would still be 0.5 s per token at 262K. So a faster copy does not solve it; a token has to need less.

## 2. Candidates

| Idea | What limits it |
| --- | --- |
| Copy the KV faster, prefetch the next layer | the link: 0.5 s per token at 262K |
| The processor computes the attention of the cells in RAM | the RAM, about 25-35 GB/s: 0.25 s per token |
| Read the whole KV once for a group of tokens: draft with a small KV, check with the full one ([TriForce](https://arxiv.org/abs/2404.11912)) | exact, but the check costs 0.5 s per group: at most 15-20 t/s with 16 accepted tokens at a time |
| Drop the cells that matter little | quality: section 4, row "only the chosen cells" |
| **Read only the cells that matter, and take the rest from a coarse copy in VRAM** | the size of the copy |

## 3. How it was measured

The model runs on two cards with its whole f8 KV in VRAM and writes answers to four questions on a prompt of repository text (find a hidden record, quote a function, summarize in Russian, write Python): the reference. Then
the same answers are decoded again, and after each of the 16 attention layers the output is replaced by one computed on the CPU under the scheme. All later layers see it, so the KLD of the logits is that of the scheme.
The full KV computed the same way gives 0.00027: the noise of the method.

A check of the emulator: without the far cells the KLD is 0.52, so the replacement takes effect. The output of the attention node read back from the card differed from the CPU by 13-16% even for the full KV, while the logits agree;
this was not explained, and that column (`attnerr`) is not used.

## 4. Results

### How concentrated the attention is

Cells that hold 90 / 99 / 99.9% of the attention of a head: 349 / 1,869 / 4,127 of 8K, and 2,604 / 16,916 / 41,265 of 102K. The head of the distribution is short, the tail long. This is why neither half works alone.

### 102K tokens, 256 tokens of answers

| Scheme | KLD | Cells per query | Over the link per token | the same with a cache of 32 tokens |
| --- | ---: | ---: | ---: | ---: |
| the whole KV, f8 | 0.00027 (noise) | all | 3,355 MB | |
| the whole KV, q4_0 (what `serve.ps1` takes when f8 does not fit) | 0.00130 | | in VRAM | |
| only the chosen cells, 1,024 | 0.00193 | 1,024 | 107 MB | 15.5 |
| only the coarse copy, 2 + 2 bits | 0.00685 | 0 | 0 | |
| copy 2 + 2, best 256 | 0.00044 | 256 | 30 MB | 6.5 |
| copy 2 + 2, probability > 0.0004 | 0.00045 | 147 | 17.5 MB | 4.3 |
| **copy 2 + 2, probability > 0.0001** | **0.00032** | 536 | 63 MB | 11.2 |
| **copy 2 + 1, probability > 0.0001** | **0.00045** | 536 | 63 MB | 11.2 |
| copy 1 + 1, best 512 | 0.00181 | 512 | 61 MB | 11.3 |

"2 + 1" is 2 bits per value of K and 1 of V. The last 1,024 cells and those of the answer are always exact; 4,096 were no better.

### Twice as deep

The first and the third question (128 tokens), KLD:

| Scheme | 102K tokens | 205K tokens |
| --- | ---: | ---: |
| the whole KV, f8 (noise) | 0.00027 | 0.00040 |
| **copy 2 + 2, probability > 0.0001** | 0.00044 | **0.00063** |
| copy 2 + 1, probability > 0.0001 | 0.00060 | 0.00097 |
| the whole KV, q4_0 | 0.00161 | 0.00178 |

The cache of the last column is not small: the cells of 32 tokens are about 410 MB at 102K and 470 at 205K. Without one 34.8 of the 62.8 MB are new against the token before. [R212](R212_groups_and_the_processor.md)
lets the processor compute these cells, without a cache.

At 205K a query needs 621 exact cells, 71 MB per token, 13 MB with the cache, where the whole KV is 6,712 MB. The need grows far slower than the context: at 102K it was 536 cells (all four questions).
The hidden record was found at both depths by the reference; the texts under the schemes were not generated freely, only compared token by token (98.4-99.2% the same first choice, 99.2% for the full KV).

### What makes the copy good

- **A random rotation and one scale per vector.** Each vector of 256 values is multiplied with random signs and a Hadamard matrix, so its values are alike, and gets 1 or 2 bits per value. The query is rotated
  the same way.
- **No bias.** The scale is chosen so that the estimate is right on average, not so that its error is smallest. The tail sums thousands of cells: random errors cancel there, a systematic one stays. For V this alone took 2 + 2 bits from
  0.00059 to 0.00044 and 1 + 1 from 0.00275 to 0.00181.
- **A better basis is worse.** Principal components of the cells, with bits where the energy is, halved the noise of the scores (0.79 to 0.45), and the KLD rose from 0.00039 to 0.00095 at 8K. Rejected. So was a correction of the
  scores for the variance of their error: no gain.
- Nothing is calibrated and nothing is known about the text: the matrix is fixed.

## 5. What it costs on the card

`scan.hip`, one card, random data, first version of the kernels:

| Per token, 16 layers | 102K cells | 262K cells |
| --- | ---: | ---: |
| scores of all cells against the 2-bit K | 4.7 ms | 11.7 ms |
| choose | 0.1 | 0.2 |
| fetch about 370 cells per KV head out of RAM, read by the kernel in place | 1.0 | 0.9 |
| V of all cells, 2 bits / 1 bit | 4.0 / 4.5 | 9.6 / 10.0 |
| together | 10 ms | 22 ms |

The rest of the model takes about 28 ms per token, attention of a short context included. That makes about 26 t/s at 100K and 20 at 262K. The memory of the card alone would allow 3-4 ms at 262K, so the kernels have room.

The fetch reads the RAM at 13 GB/s, the full speed of the link, although each cell is only 512 bytes. The f8 attention that runs today gets 6 GB/s from the same memory.

VRAM of the copy: 8.25 KiB per token with 2 + 2 bits, 6.25 with 2 + 1. At 262K that is 2.1 and 1.6 GiB, where the f8 KV of a 48K context takes 1.5 now. That plan already peaks at 15,547 MiB, 126 above the budget. So 2 + 1 bits at
262K need about 200-400 MiB from somewhere else; 367 MiB go to the states for taking back ngram drafts.

## 6. Next

1. Writing in the engine: the copy is filled when cells are written, the exact KV stays in pinned RAM (`LLAMA_KV_HOST_LAYERS`, D158), new kernels for score, choice, fetch and values, a small cache of fetched cells.
   Checked against the emulator and against the full KV on two cards.
2. Prompts: a batch needs the exact KV of all cells before it. In place at full link speed that is 0.6 s per batch at 262K; larger batches share it. To be measured.
3. VRAM for 262K.
