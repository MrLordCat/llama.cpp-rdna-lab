# R235: who could write drafts for Muse Glimmer (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | open: calculated from measured times and real probabilities, nothing built in the server |
| Best result | **a small model with another vocabulary, Qwen3.5-0.8B in 4 bits (497 MiB): about 57 t/s by calculation instead of 44** |
| Open question | whether 0.7 GB on one card and a second model file are worth it. That is for the user to decide: DFlash was closed because of its memory |
| Next step | "Next", item 1 |

Harness: `build_logs/r235-muse-drafts/` (git-ignored): `corpus.py`, `save.ps1`, `coarse.py`, `agree.py`, `cross.py`, `simulate.py`. Related: [R191](R191_two_cards_one_layer.md) (both cards on every layer),
[R225](R225_shared_draws.md) (the shared draw), [R230](R230_rdna_boosts_survey.md) §2 (DFlash, closed).

## 1. Where the time goes

A token takes 22.7 ms, 20.7 of them are matrices at the speed of the memory (R191). No kernel changes that. But a pass over several tokens reads the weights once. `llama-bench`, both cards, `-ub 512`:

| Rows in a pass | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 9 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 22.7 | 24.0 | 24.7 | 25.7 | 30.5 | 34.3 | 40.4 | 39.1 | 40.9 |

So checking two or three drafted tokens is nearly free. What is missing is somebody who writes them. Copies of earlier text (ngram-v2) help when a file is repeated: 180 t/s in one of six tasks here. In the other five they gave 46-48.

## 2. What Muse already has from the work on Qwen3.8

| | Muse |
| --- | --- |
| Attention kernel for prompts (R222), weights in prompts (R223) | in use, small gain (R222 §3, R223) |
| Kernel for low-bit matrices (R224) | nothing to do, the file has none |
| Shared draw of draft and check (R225) | in use, but only a drafting model gains from it |
| Drafts on groups of KV cells (R216) | no use: they save attention, 0.4 ms here, not weights |
| The check beside the next draft (R228) | possible later, small: a draft is about 5 of 30 ms |

The shared draw matters most. At temperature 1.0 a draft of the most probable tokens fails wherever the model draws another one. With the same random numbers draft and check agree nearly as often as their distributions allow.

## 3. How it was counted

Muse wrote six texts of 760 tokens with its own sampling and thinking: code, two in Russian, arithmetic, a code review, a story. Three parts of 1,024 tokens were read again, and the probabilities of the last 511 places of each were kept
(1,533 places). Every candidate read the same text. For each place `agree.py` computes the probability that both draw the same token by the rule of R225, behind the filters of the server (1.0 / top-k 64 / top-p 0.95 / min-p 0.05).

## 4. Candidates

### 4a. Muse itself with less to read

| | Reads | Same draw | Right tokens of a draft of 2 / 3 / 4 |
| --- | ---: | ---: | ---: |
| upper 3 bits of every weight | 47% | 82.1% | 1.51 / 2.08 / 2.57 |
| upper 2 bits, attention and output whole | 48% | 72.4% | 1.27 / 1.69 / 2.02 |
| upper 2 bits, FFN down and output whole | 54% | 50.5% | 0.78 / 0.95 / 1.04 |
| upper 2 bits | 34% | 40.4% | 0.58 / 0.67 / 0.71 |
| 7 of 52 layers left out: early, middle, late | 87% | 51 / 56 / 55% | 0.8-0.9 / 1.0-1.1 / 1.1-1.3 |
| 12 of 52 layers left out | 77% | 22-42% | |

Three bits are the best of these: about 11.7 ms per draft token if a kernel reads them at full speed, **52 t/s** with drafts of two. It needs no more memory, but every weight would have to be stored in two planes, with new kernels for prompts,
checks and drafts. Leaving layers out is useless.

### 4b. A small model with another vocabulary

There is no small Muse with the same tokens. But 148,175 tokens of Qwen3.5 have the same bytes as a token of Muse, and these are the frequent ones: only 0.4-0.7% of the probability of the small model has no token in Muse.
Rows are matched by their place in the text (892 places in common). A place where the small model has no token border counts as wrong, so the numbers are a little low.

| | Size | ms per token | Same draw | Right tokens of a draft of 1 / 2 / 3 | Writing by `simulate.py` |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | | | | | 44.1 t/s |
| **Qwen3.5-0.8B Q4_K_M** | 497 MiB | 2.4 | 49.3% | 0.49 / 0.74 / 0.87 | **56.9** |
| Qwen3.5-0.8B Q8_0 | 764 MiB | 2.7 | 50.4% | 0.50 / 0.76 / 0.90 | 57.5 |
| Qwen3.5-2B Q4_K_M | 1.18 GiB | 3.5 | 53.8% | 0.53 / 0.82 / 0.99 | 56.9 |
| Qwen3.5-4B Q4_K_M | 2.54 GiB | 6.4 | 56.6% | 0.56 / 0.88 / 1.07 | 51.1 |

- `simulate.py` walks along the real places and draws right and wrong with these probabilities. The 4-bit 0.8B was counted with 2.7 ms.
- Drafts of two tokens are the best length. Stopping when the small model is unsure brings nothing more.
- Text by text 53 / 61 / 64 t/s. The quarter of the places that is mostly Russian agrees in 39% instead of 50-57%, which is about 50 t/s by the same count. No kind of text gets slower than without drafts.
- A larger model costs more time than its better guesses give back.

**Not in the count:** the second context and its launches, the state of the recurrent layers of Qwen3.5 that has to go back after a wrong token, one more row after a draft that was right to its end. A few percent less are likely.

### 4c. Memory

Peaks of the sessions of [R231](R231_as_a_user.md): 13,057 / 13,393 MiB at 128K, 13,980 / 14,315 at 475K; the plan allows about 15,100. The small model needs about 0.7 GB on one card: 497 MiB of weights, 96 MiB of KV for a window of 16K
tokens (f8), its states and a compute buffer (estimated). It never needs the whole context, the counts above used at most 1K tokens. On the emptier card about 400 MiB would stay free at 475K.

## Next

1. If the user agrees: a drafter with its own vocabulary in `common/speculative.cpp`. Each token of Muse becomes the tokens of the small model with the same bytes, its candidates go back to tokens of Muse, and the sampler of the request draws from
   them (`common_sampler_clone_draft`). ngram-v2 keeps the first turn. First check: speed and drafts on the six texts at 128K, against `ngram-v2` alone.
2. Three bits of the own weights only if no memory may be spent.
