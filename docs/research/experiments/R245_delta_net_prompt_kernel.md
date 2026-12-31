# R245: one prompt kernel for the delta net of NemoChonk and Qwen, without the zeros (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | NemoChonk on two cards reads **5240 t/s instead of 4948** behind 50K tokens and **5737 instead of 5411** behind 88K. Qwen4 Q4 reads 2.6% faster. Same bits |
| Open question | none for this step |
| Next step | "Next", item 1 |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `gdn.ps1` and `gdnbench.hip` (the kernel alone on both cards, with a comparison of the bits), `variants.py` (registers of source variants without a run), `depth.py`, `lp.py`, `lpdiff.py`.
Related: [R243](R243_nemochonk_indexer_in_prompts.md) (section 6: the limit), [R242](R242_nemochonk_prompt_kernels.md) (the inputs of linear attention), [R172](R172_rocm_decode_kernels.md) (section 4v: K22, the kernel this one replaces).

## 1. What the old kernel did too much

NemoChonk runs three updates of the state per token, and the graph pads its tensors to the shape of the plain delta net:

- only the first update has a decay, only the third a query, and only the output of the third is read;
- the values fill 64 of 128 columns. The other half of the state is zero and stays zero.

So per token three products with k and one with q for 64 columns are enough. The old kernel did three of each for 128. The model says so now with `ggml_gated_delta_net_set_steps`, other backends may ignore it.

## 2. The kernel alone

One layer, 16384 tokens, 24 heads, both cards at once, each the whole work:

| step | ms |
| --- | ---: |
| K22 | 21.4 |
| only what is needed, 8 lanes per column, blocks of 256 threads | 10.7 |
| two input buffers in turn instead of a copy | 10.0 |
| blocks of 64 threads (48 blocks of 256 left a quarter of the 64 compute units idle) | 9.6 |
| a lane loads two neighbouring values at once | 8.8 |
| no branch around the loads | 6.9 |
| written for one or three updates and any number of sequences | 9.4 |
| **+ a barrier behind the loads = R245** | **7.4** |

- **The branch.** `if (t + 1 < n) load(t + 1)` made the compiler wait for all loads at the place where the paths meet, also for those just sent. The last token is loaded once more instead.
- **The barrier.** In the general version the compiler moved loads up into the token before. Three sets of inputs were alive then, 256 registers were not enough, and it waited more. An empty `asm volatile` with a memory clobber keeps the order: 176 registers, no spill.
- **What did not help:** to load k once per wave and pass it on between the lanes (a quarter of the loads, the same time), 4, 16 or 32 lanes per column, more than two buffers.

The arithmetic without any load takes 3.8 to 4.4 ms.

The plain net has the same kernel with one update and 128 columns. 4096 tokens, 32 heads: 2.31 -> 1.74 ms, 64 tokens 0.052 -> 0.035, 4 tokens 0.008 -> 0.006. K22 is gone from the source. `GGML_CUDA_GDN_PROMPT=0` goes back to the kernel with a wave per column.

## 3. The zeros in memory

The steps before the delta net (R242) wrote q and u with their zeros, about 600 MB per tensor and layer at 16384 tokens. They leave the zeros out when their only reader is this kernel. A trace shows it as `GDP_PROMPT_NO_ZEROS`.

## 4. Speed

New tokens per second, one run per number. K22 and R245 within the same hour, 100 tokens of answer behind each prompt.

| NemoChonk | 30K | 50K | 88K |
| --- | ---: | ---: | ---: |
| two cards, K22 | 3978 | 4948 | 5411 |
| + kernel | 4091 | 5193 | 5654 |
| **+ no zeros = R245** | **4117** | **5240** | **5737** |
| two cards, MTP, R245 | 3891 | 5070 | 5634 |
| one card, K22 | 3483 | 3564 | |
| + kernel | 3522 | 3651 | |
| **+ no zeros = R245** | **3526** | **3635** | |

That is 3.5, 6 and 6% on two cards and 1 to 2% on one. R243 put the limit at 5, 11 and 8%, and 1 and 7%.

Short prompts, against the numbers of [R244](R244_nemochonk_short_prompts_overlap.md) (1.5 hours older, not adjacent): 4,000 tokens 3150 instead of 2854 on two cards with MTP and 2469 instead of 2398 on one, 8,000 tokens 3017 instead of 2773 and 2916 instead of 2698.

| Qwen, two cards | 8K | 30K | 57K |
| --- | ---: | ---: | ---: |
| Qwen4 Q4, K22, two runs | 4257 / 4508 | 7510 / 7601 | 7212 / 7296 |
| **R245, two runs** | 4501 / 4535 | **7759 / 7769** | **7456 / 7425** |
| Qwen3.8, K22 | 2261 | 2822 | 2660 |
| R245 | 2299 | 2827 | 2655 |

Qwen4 gains 2.6%, Qwen3.8 nothing beyond the noise. Writing is unchanged everywhere.

## 5. Checks

| Check | Result |
| --- | --- |
| `GGML_CUDA_GDN_VERIFY=1` on prompts of 300, 5,000 and 20,000 tokens (NemoChonk): each layer again with the wave-per-column kernel | every output that is read and every state bitwise equal, at least 257 calls |
| Probabilities behind 6 texts of 300 to 30,000 tokens, `GGML_CUDA_GDN_PROMPT=0` against the new kernel, two cards and one | bitwise equal, also with `GGML_ALLOC_BY_SIZE=2` |
| `lab ext repeat readme-nemochonk-mtp`, `readme-q4-mtp-rocm` | 0 of 73 differ on both. 234 MiB of memory spill for NemoChonk, as before (DEFERRED.md) |
| `lab gate rocm` (Qwen3.8 and Qwen4) | 12 of 12, golden hashes unchanged |
| `lab lane readme-nemochonk`, `-mtp` | 8 of 8 answers right, 4909 / 76 and 4895 / 91 t/s behind 53K (R243: 4594 / 75 and 4514 / 90; R244 lies between them) |
| Vulkan and CPU builds | compile, not run |

No KLD for NemoChonk: the bits are the same. Agent sessions were not run, the NemoChonk numbers of the README are older.

## Next

1. The residual streams of a prompt: four steps per layer that read and write 600 MB tensors, about 175 ms of a batch of 2,051 on card 0 in the trace of R243. Not looked at yet.
2. The card is the limit of short prompts (R244, item 2 there).
3. Last: the search for the error of the early transfer (R242, section 6), 15 to 20 minutes of runs.
