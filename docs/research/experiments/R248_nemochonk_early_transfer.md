# R248: NemoChonk, the early transfer of experts and its 8 odd prompts (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, the early transfer is on by default for NemoChonk |
| Best result | prompts of 9K to 20K tokens are read **3-4% faster**, 32K 2-3%, 50K and more about 1%, on one card and on two. The same bits |
| Cause of the odd prompts | most likely the RAM of the board of 2026-12-26, which flipped bits at 3933 MT/s. The same code with the same settings does not show it on the board since 2026-12-27. That board is gone, so this is not proven |
| Open question | none for this step |
| Next step | "Next" |

Switch: `GGML_CUDA_EXPERT_PREFETCH_EARLY=0` turns it off next to experts computed on the CPU. Harness: `build_logs/r248-early/` (git-ignored): `old.py` (the runs of R196 again), `r196-switches.patch` (what was changed in the code of R196),
`early.py` (short and long prompts in turn), `speed.py`, `rates.py`. Related: [R196](R196_one_card_long_prompts.md) §6, [R203](R203_halves_without_a_copy.md) §3 and §5, [R242](R242_nemochonk_prompt_kernels.md) §6, [R177](R177_nemochonk_rocm.md) §4g.

## 1. The question

A full batch can fill the ring of experts when its graph begins and take from VRAM what the caches hold. For NemoChonk this was off since R196: 8 of about 280 long prompts had other probabilities. Nothing after that day showed the error again, and nobody knew why.

## 2. Two explanations in the code, both wrong

| Idea | Check | Result |
| --- | --- | --- |
| The plan reads the map of the cache before the bytes of an expert have arrived | reading the code: `ggml_cuda_lmoe_settle` takes such experts out of the map in front of every graph that streams experts, in R196 as well | cannot happen |
| Bug 1 of R203: a captured graph writes 4 KiB of logits into a cached expert. Only the early transfer lets long prompts read the cache, and `pf.py` of R203 could not show it, because its short prompts never had the same length twice in a row | the code of R196 with `GGML_CUDA_EXPERT_CACHE_CHECK=1` in the runs that gave the odd prompts | 2 million slots per card, 0 damaged |

## 3. The runs of 2026-12-26 again

`old.py` starts the code of R196 (`39dfd635a`) with the arguments and the environment that the `lane.json` of one of those runs has kept, and asks the same lengths in the same order. The known differences are the board and the speed of the RAM: 3000 MT/s instead of 3933.

| Early transfer on, without the fix of R203 | long prompts | odd |
| --- | ---: | ---: |
| 2026-12-26, old board (R196) | about 280 | 8 |
| **2026-12-31, new board, the same code and settings** | **114** | **0** |
| R203 on the new board | 70 | 0 |

At the old rate 114 prompts without an odd one have a chance of 4%, all 184 together 0.5%.

The rate fits the RAM. The CPU copies 24 GB of experts for one full batch of this plan, so 280 prompts are 6.7 TB:

| Error rate measured on the old board (R177) | odd prompts expected of 280 | of the 60 without the early transfer |
| --- | ---: | ---: |
| `ramcopy.py`, no GPU: 2 flips in 4.09 TB | 3.3 | 0.7 |
| `GGML_CUDA_PREFETCH_CHECK`: 4 wrong tensors in 2.57 TB | 10.4 | 2.2 |

So "0 of 60 without it" said nothing about the early transfer: the chance of that was 11 to 50% with the same broken RAM. Results of Qwen3.8 did not repeat for some minutes of the same evening either ([R197](R197_dense_prompt_kernels.md)).

**One of the 8 was a real error.** 17 runs of that day kept their numbers. One of them (`r196-ad2`) has another probability for the first token behind 5,000 tokens, 0.12 to 0.21 apart, and the other 16 agree to the last digit, before it and after it.
The other odd prompts left no numbers. Some of them may have been harmless, see the next section.

## 4. A trap of the harness

The first round of `old.py` differed from all others, in every run: the same words, another number at the eighth. The memory for ngram drafts is empty then, the words are computed in other groups, and that rounds differently (0.024). Tokens from an accepted draft carry no probabilities, so a plain comparison of the answers counts this as another answer.
To judge the reading of a prompt, compare the first token only, or ask for one.

## 5. What it brings now

Fresh runs next to each other, `speed.py`, the better of two readings each:

| Two cards, MTP, 128K | 9K | 12K | 16K | 20K | 32K | 50K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2483 | 3087 | 3910 | 3874 | 4910 | 5385 |
| **on** | **2591** | **3222** | **4060** | **4005** | **5029** | **5464** |
| | +4.3% | +4.4% | +3.8% | +3.4% | +2.4% | +1.5% |

| One card, 475K | 9K | 12K | 20K | 32K | 50K | 82K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2357 | 3046 | 4488 | 4739 | 4606 | 4592 |
| **on** | **2428** | **3169** | **4672** | **4881** | **4662** | **4634** |
| | +3.0% | +4.0% | +4.1% | +3.0% | +1.2% | +0.9% |

It saves 0.1 to 0.2 s per prompt, whatever its length: the ring is filled while the layers in front of the first streamed one run. Prompts below 8192 tokens go another way (R244) and do not change. The README numbers were measured without it.

## 6. Checks

| Check | Result |
| --- | --- |
| off against on, 12 prompts of 9K to 82K tokens, one card and two | every probability of the first token bitwise equal |
| `early.py`, two cards, MTP, final build | 0 of 38 long prompts and 0 of 114 short tails differ |
| `lab ext repeat readme-nemochonk-mtp`, two cards | 0 of 73 differ. 234 MiB of shared memory growth, as before (DEFERRED.md) |
| `lab ext repeat readme-nemochonk --devices ROCm1` | 0 of 73 differ, no spill |

Not run: `lab gate rocm`. The switch acts only next to experts computed on the CPU, and no model of the gate has them. Agent sessions were not repeated.

The limit for shared memory growth in the four `agent-nemochonk-*` lanes is 1100 MiB now instead of 800 (user, 2026-12-31): the batches are twice as long since R241 and most likely need more pinned RAM (R247 §5).

## Next

1. The q8_0 matrices are about a third of a long prompt (R246, "Next", item 2).
