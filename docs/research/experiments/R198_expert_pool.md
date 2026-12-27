# R198: writing with Qwen4 on one card (ROCm, 2026-12-26)

## Status

| | |
| --- | --- |
| State | the pool and MTP on one card are done, 2026-12-26; default on |
| Best result | Qwen4 Q4 on one card, six texts: 82.5 -> **94** t/s, with MTP **108**. Q6: 66 -> 70 |
| Same bits | all 12 texts (Q4 and Q6) equal those of the old caches |
| Later | [R199](R199_decode_kernels.md), the kernels of a decode step: **102** t/s, with MTP **125** |
| Next step | section 5: missing experts on the CPU |

Switch: `GGML_CUDA_EXPERT_POOL=0`. Harness (git-ignored): `build_logs/r198-decode/` (`dec.py` six texts of 384 tokens, `cmp.py`, `sim.py` and `sim2.py`
cache policies on a recorded routing, `rounds.py` parts of an MTP round). Related: [R180](R180_one_card_expert_arena.md), [R181](R181_host_kv_short_context.md),
[R196](R196_one_card_long_prompts.md).

## 1. Where one card is behind

[R193](R193_external_tests.md) lists 154.6 t/s for mofumofu on one RX 9070 XT (Qwen4 Q4_K_XL with MTP, their machine), 88-96 for Strata, and 79-98 for this
fork, without MTP. A token took 12.1 ms here:

| Part | ms |
| --- | ---: |
| experts that are not in VRAM: 22-24 per token, 0.152 ms each (13 GB/s, all that x8 gives) | 3.6 |
| everything else, about 890 launches | 8.4 |

mofumofu's constants say 7.3 ms for a step with one token, misses included, 1.35 for one more row, 1.0 for a draft.

## 2. The pool

The plan kept 11 expert layers in VRAM whole and gave the other 29 the same number of slots each (98 of 256). But a text does not use all
experts of a layer, and how many it uses differs by layer. The routing of 2,300 tokens, replayed against the same 11 GB of VRAM:

| Policy | ms of misses per token | with 3 rows per step (MTP) |
| --- | ---: | ---: |
| before | 3.16 | 4.66 |
| 40 layers in the caches, 147 slots each | 2.13 | 2.61 |
| one pool for all layers, LRU | 1.84 | 2.15 |
| **as built**: two sizes of slots, victims from a list of 256 | **1.91** | **2.28** |
| the future known | 1.06 | 1.16 |

How often an expert is used, with any half life from 4 to 32 steps, is no better than LRU.

- **All expert layers go to RAM** as long as the pinned memory allows it, and the rest of the card is one block (the arena of R177). The old rows could
  not use it either: a row had to be a multiple of every quantization block, the 136 bytes of IQ4_XS brought a factor of 17, and 75 MiB of experts took 86.
- **A slot holds one expert of any layer of its class.** Q4 has 32 layers of 1.75-1.81 MiB per expert and 8 of 2.20.
- **The card does it all.** The step kernel of a layer stamps the slots it uses and takes the slots of missing experts from a list of old ones. When the
  list is used up, the same kernel makes a new one: the 256 smallest stamps of 4,650.
- **Prompts** still borrow their buffers from the top of the block, 875 slots. They move experts only between slots of the same layer, because the copies of
  R196 are planned from all maps at the start of a graph. A prompt copies as much over PCIe as before: 21 of 40 layers.

`runtime_expert_pool.inc`. NemoChonk and plans with experts on disk keep the rows.

## 3. Results

ROCm1 (x8), 98K context, one run each, t/s of writing. 384 tokens per text at temperature 0, thinking off.

| Text | Q4 before | Q4 pool | Q4 pool, MTP | Q6 before | Q6 pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| story | 95.5 | 101.2 | 98.8 | 81.3 | 86.0 |
| code | 82.0 | 91.9 | 109.1 | 66.1 | 70.0 |
| Russian | 88.5 | 99.4 | 106.8 | 74.0 | 79.5 |
| math | 80.9 | 92.9 | 112.9 | 62.7 | 66.3 |
| edit of a file, 2.5K prompt | 73.1 | 87.8 | 110.2 (125.6 with ngram) | 56.5 | 58.8 |
| summary, 8K prompt | 78.5 | 92.8 | 113.3 | 62.5 | 66.4 |
| **all** | **82.5** | **94.1** | **108.3** | **66.2** | **70.1** |

L3 (64K prompt), Q4: reading 5100 -> 5081, writing 79 -> 82.6, with MTP 4955 / 90.1 (143 of 224 drafts). Answers right. The 8K prompt reads 9% faster.

- **MTP pays on one card now, for Q4.** R181 had turned it off: a step with 3 rows missed 74 experts in the replay, now 48, although MTP takes 1.3 GB from the pool.
- **Not for Q6**: 65 t/s with it, 70 without. HIP on Windows fails near 24 GiB of pinned memory per process (loading all 24.6 GiB of Q6 experts killed
  the server without a message), so 6 layers stay in VRAM whole and 69 slots per layer are left next to MTP. The planner now keeps every
  one-card plan below 23,000 MiB; Q6 at 262K had been planned above the limit.
- **Longer drafts do not pay by themselves.** Up to 4 per round: 92 t/s, the story 70. With the cost rule of R184 (its table is measured for NemoChonk)
  95, and 104 with one parked graph per width.

## 4. Correctness

- `GGML_CUDA_EXPERT_CACHE_CHECK=40`: 982,662 slots compared with the weights in RAM, 0 wrong. The first version failed this check at once: a list that ran out
  in the middle of a step offered slots the step had just taken.
- Texts with the pool and with `GGML_CUDA_EXPERT_POOL=0` are equal, 6 of Q4 and 6 of Q6.

## 5. What is left of a step

One round with two drafts on one card, code (GPU clock):

| Part | ms |
| --- | ---: |
| target, 3 rows | 20.0 |
| of that, missing experts | 7.5 |
| two steps of the draft head | 2.5 |
| host between the graphs | 1.5 |

Two cards need 13.0 ms for the same 3 rows without a miss, 8.9 for one. A row costs 2.0 ms, mofumofu's 1.35.

1. **Missing experts on the CPU**, as for NemoChonk ([R185](R185_experts_on_the_cpu.md)): about 50 us of CPU time against 152 us on the link.
2. **The kernels**: 47 launches in a layer with full attention, 14-17 in a linear one. This also counts on two cards.
3. **The draft loop**: both steps in one submission.
