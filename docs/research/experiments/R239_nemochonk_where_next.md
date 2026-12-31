# R239: where NemoChonk can still get faster, by calculation (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | open: a study without the cards (traces, code, CPU tests, simulation). Steps 1 to 3 were built and measured on 2026-12-31 ([R240](R240_nemochonk_early_experts_and_ring.md)); no other gain below is measured |
| Best result | two causes found. Prompts: the RAM is the limit, because experts from the file cache pass it three times. Writing: the experts of a layer do not need its attention, but wait for it |
| Expected | prompts 2300 -> about 2600 t/s by settings, 3000-3500 with the staging buffer inside L3, 4000-5000 with kernels behind that. Writing +7% (one card +21%) by another order of the graph, +25-40% with the experts on the other card |
| Open question | what step 5 of section 3 (cached experts out of the transfer) really saves |
| Next step | "Next" of R240 |

Harness (git-ignored): `build_logs/r239-nemo-ideas/`: `budget.py` (kernels of a full batch by group), `promptsim.py`, `check_model.py`, `roadmap.py`, `groups.py` (prompts), `stage.cpp` (copies on the CPU), `split_misses.py`, `decodesim.py` (writing),
`bytes.py` (weights per token). Input: the node trace of [R237](R237_nemochonk_far_into_the_context.md) and the routing of [R210](R210_one_card_475k.md). Related: [R177](R177_nemochonk_rocm.md), [R185](R185_experts_on_the_cpu.md), [R195](R195_nemochonk_short_prompts.md),
[R196](R196_one_card_long_prompts.md), [R205](R205_qwen4_both_cards_measured.md), [R238](R238_short_requests.md).

## 1. Where a batch of 8192 tokens spends its time

256K plan, mean of 20 batches up to 180K tokens, ms of kernels:

| | card 0 (17 layers) | card 1 (23 and the output) |
| --- | ---: | ---: |
| experts, two matrices | 475 | 734 |
| search in the context: indexer, top-k, mask | 329 | 556 |
| linear attention: delta net / convolution / norms and gates | 144 / 110 / 81 | 203 / 142 / 106 |
| three residual streams | 127 | 170 |
| activation of the experts and dense layers | 109 | 166 |
| shared expert, dense layers | 90 | 100 |
| all kernels | 1776 | 2636 |
| waits for experts, in this trace | 188 | 211 |

- **The cards are not balanced.** The slower one sets the speed of a long prompt. `-ts 17,24` was chosen in R177, when card 0 had an x4 slot. Since 2026-12-27 both have x8.
- **The experts use the general kernel**, 43 ms per layer where no transfer is in the way (layers 3-5, 36, 37). `MOE_PROMPT` of R196 takes 4.8 ms for a layer of Qwen4 with 2.5 times less arithmetic, so about 13 ms are possible. It refuses NemoChonk: three matrices with
  SWIGLU and K-quants there, two with a clamped ReLU^2 and MXFP4 here.
- **The indexer runs at about 9 TFLOPS** in the kernel with single dot products, because 4 heads do not fill a matrix tile.

## 2. The limit is the RAM

The trace makes the host slow, so the cards hardly overlap in it. In normal work they run at the same time and each gets slower ([R238](R238_short_requests.md), timeline: card 0 1.70 -> 2.32 s, card 1 2.79 -> 3.52 s per batch).

14 of 23 streamed layers come from the file cache: the CPU reads them, writes them into a staging buffer, the card reads that. With 9 pinned layers this is 87 GB of RAM traffic per batch. `stage.exe`, file view to buffer, GB/s:

| 4 threads | 102 MiB x 4 (as now) | 16 x 4 | 8 x 4 | 4 x 4 |
| --- | ---: | ---: | ---: | ---: |
| `memcpy`, as now | **18.4** | 18.3 | 18.9 | 37.6 |
| plain stores | 12.6 | 31.9 | 37.1 | **37.8** |
| only reading | 37.7 | | | |

So the RAM gives 37 GB/s in all. A buffer that stays inside the 96 MB of L3 costs no write to the RAM. `memcpy` goes past the cache above about 1 MiB per thread, so the copy has to be our own.

## 3. The model

`promptsim.py` runs both cards, their links (13.7 GB/s), the ring and the shared RAM (37 GB/s). Nothing was fitted to the speeds below. The pause of 60 ms between batches is a guess from one timeline.

| t/s | server | model |
| --- | ---: | ---: |
| two cards, 30K / 103K / 187K (R237) | 2343 / 2397 / 2353 | 2305 / 2362 / 2298 |
| one card, 53K (R210) | 1868 | 1848 |

What each step would give, one on top of the other, t/s:

| | 33K | 98K | 164K |
| --- | ---: | ---: | ---: |
| now | 2305 | 2362 | 2313 |
| 1. ring of 3 slots, `-ts 19,22` | 2466 | 2614 | 2580 |
| 2. staging buffer inside L3 | 3152 | 3495 | 3386 |
| 3. f16 kernel for the experts | 3408 | 3911 | 3824 |
| 4. matrix kernel for the indexer (2.4 times) | 3434 | 3996 | 4075 |
| 5. cached experts stay out of the transfer (R196, assumed 30% and 25%) | 4166 | 4819 | 4778 |
| 6. one-pass kernels for streams, shared expert, convolution, gates | 4444 | 5199 | 5196 |
| 1 to 4 and 6, two batches per layer instead of 5 | 4909 | 6102 | 6074 |

- **The order matters.** The kernel for the experts without step 2 gives 2767 at 164K, 7% over step 1: the card would only wait longer.
- If the card has to fetch the staged bytes from the RAM, step 2 gives about 3050 at 180K instead of 3350.
- Two batches per layer send the experts once for 16K tokens. Without step 2 they bring 2580 -> 3302. The f16 kernel needs no VRAM for the output of the up projection (1.3 GB), which should make room for them.
- One card: a ring of 3 or 4 slots alone 1848 -> 1990 or 2025.

## 4. Writing

In the last agent session with MTP about nine tenths of the time after the first prompt was writing, so this counts more in use.

**The experts do not need the attention of their layer.** Router and experts read the residual from before the mixer (`build_moe`, input `routed`). The graph still runs them behind it, and the card then waits for the experts that the CPU computes. Two ways to use that, both with the same kernels
and so the same bits:

- **early**: router, `begin`, `up` and `down` in front of the attention, the sum behind the shared expert. The CPU works while the card is busy anyway. The router weights have to be kept for the late sum.
- **apart**: the experts of a layer live on the other card and run at the same time as its attention. Two exchanges per layer (`XCHG`, 6 us).

`decodesim.py`, the routing of R210, 105 us per expert on the CPU (R237):

| | now | early | apart |
| --- | ---: | ---: | ---: |
| two cards, no drafts | 78 t/s | 83 (+7%) | 109 (+40%) |
| two cards, MTP, three rows a pass | 84 | 88 (+5%) | 106 (+26%) |
| one card, no drafts | 56 (R210 measured 55) | **68 (+21%)** | - |

The first number of two cards is what the model was scaled to, the one-card number was not. vLLM found the same property: its [#77274](https://github.com/vllm-project/vllm/pull/77274) runs the experts on a second stream beside the attention, 11-17% off a round of Nano on one GB200, bit for bit.

"Apart" has a price: the caches of a layer lie on the other card, so step 5 of section 3 would need the prompt to compute its experts there too.

**`-ts 19,22` does not hurt writing:** 17.3 instead of 16.4 missing experts per token, but the same number of layers that wait (9.5).

**Halves of every matrix, as for Muse:** a token reads 5.5 GB, 3.7 of them outside experts and output. Both cards on them save about 2.5 of 12.9 ms. Less than "apart", and it needs 0.9 GB more per card if prompts stay a pipeline. Not first.

## 5. Short prompts

Up to 8192 new tokens a layer waits for its routing before the missing experts start to move. With the router in front of the attention they would move during it. That hides at most 170 of 884 ms at 1,000 tokens and 680 of 2286 ms at 4,000 (upper bounds from section 1, not simulated).

## 6. Seen elsewhere

| | What | Use here |
| --- | --- | --- |
| [llama.cpp #36107](https://github.com/ggml-org/llama.cpp/pull/36107), open | matrix kernel of the indexer for 4 heads, 2.4 times as fast on an RX 7900 XTX | step 4; that number is used above |
| [llama.cpp #33946](https://github.com/ggml-org/llama.cpp/pull/33946), closed | several batches per group of layers, 2366 -> 4865 t/s at 4096 on one card with all experts in RAM. Closed as too complex for upstream | the last row of section 3 |
| [llama.cpp #35502](https://github.com/ggml-org/llama.cpp/pull/35502), open | clamp and ReLU^2 in one kernel, 4% of the kernels, same bits | contained in step 3 |
| Strata, SGLang #59418 | the delta net for prompts in blocks (reported by a subagent, not checked) | 347 ms per batch, after step 6 |

## Next

Cheapest first. Each GPU step ends with the texts of NemoChonk compared, since the gate does not hold this model.

**Steps 1 to 3 are done, see [R240](R240_nemochonk_early_experts_and_ring.md)**: +11% as expected; +5% on two cards and +11% on one instead of +21%; 3030 t/s at 55K instead of the 3150 to 3500 of section 3.

1. **Settings.** `GGML_CUDA_EXPERT_PREFETCH_DEPTH=3` and `-ts 19,22` (about 240 MiB move between the arenas) on prompts of 30K and 103K. Expected +7 to +11%. Closes with two adjacent runs each.
2. **"Early" for writing.** Order of the graph for up to 32 tokens, and `ggml_lmoe_launch` in two parts. Expected +5-7%, one card +21%. Same texts required.
3. **Staging inside L3.** First a separate test: 816 MiB through a ring of 4 x 8 MiB per card on both cards at once, against 4 x 102 MiB. It answers the open question. Many small submissions stalled a stream in R191, so watch their number.
4. The f16 kernel for the experts, then the indexer. Other last bits than now, so KLD against upstream.
5. The router in front of the attention for prompts up to 8192 tokens.
6. "Apart", after 2 has shown that the order is right.
7. Two batches per layer, or cached experts out of the transfer. The second waits for the old error, 8 of 280 prompts (R196 §6).
