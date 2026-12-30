# R225: draft and check draw with the same random numbers (2026-12-30)

## Status

| | |
| --- | --- |
| State | adopted, on by default for every model. Nothing to set |
| Best result | Qwen3.8 on one card, thinking, the sampling its authors recommend, behind 62K tokens: **28.8 instead of 11.3 t/s**. Behind 250K: 18.8 |
| Cost | none in quality: the full model draws from its own distribution as before (section 3). A fixed seed gives another text than before |
| Open question | how much of the rest up to temperature 0 (44 t/s) is the text of the thinking and how much the sampling |
| Next step | none: the check beside the next draft was calculated again in [R227](R227_errors_of_drafts_on_groups.md), +6%, not built |

Before: [R224](R224_draft_passes.md), [R216](R216_drafts_by_groups_in_the_server.md). Harness (git-ignored): `build_logs/r225-shared-draws/`, `build_logs/serve-one-card/recommended.py`.

## 1. The problem

All speeds of the notes before were measured at temperature 0 with thinking off. Nobody works like that: the authors of Qwen recommend temperature 1.0, top-p 0.95, top-k 20 for thinking, and the server takes these values from the model file.

A draft held the most probable tokens. The full model drew its token with random numbers. Where it drew another one than the most probable, the draft ended. With drafts of 1 to 3 tokens that costs little. Qwen3.8 with its KV in RAM writes drafts of up to 48 tokens, and one check costs 0.16 s behind 62K and 0.5 s behind 250K.

| Qwen3.8 IQ4_XS, one card, 128K of context, behind 62K tokens | t/s | tokens per check |
| --- | ---: | ---: |
| temperature 0, not thinking | 44.1 | 26 |
| 0.7 / top-p 0.80 / top-k 20 / presence penalty 1.5, not thinking | 17.1 | 7 |
| **1.0 / top-p 0.95 / top-k 20, thinking** | **11.3** | **4.3** |

## 2. The idea, and a calculation first

The draft may guess the *draw*, not only the distribution, if both use the same random numbers. For every token `t` at position `n` there is one number `u(seed, n, t)`, and the token with the smallest `-log(u)/p` is taken. That is an exact draw from `p` (Gumbel-max). Two models with nearly the same `p` then nearly always take the same token.

`agree.py` counted this on real rows before any code changed: 213 checks of three answers with thinking, 2,507 positions, each with the logits of the MTP block, of the model on groups and of the full KV.

| The same token, % | the most probable token against a draw | **the same numbers per token** | one shared number per position | the most any rule can reach |
| --- | ---: | ---: | ---: | ---: |
| model on groups, full KV | 79.6 | **98.5** | 97.5 | 98.8 |
| MTP block, model on groups | 61.2 | **65.8** | 63.4 | 67.7 |

Right tokens of a draft of 16: 6.7 before, 14.7 by calculation; of 24: 9.9 and 21.9. The MTP block is limited by its own distribution, not by the rule.

## 3. What changed

- `llama_sampler_init_dist_pos` (`src/llama-sampler.cpp`): the draw above. `u` comes from a hash of seed, number of accepted tokens and token. It stands at the end of the sampler chain instead of `dist`.
- `common_sampler_clone_draft` (`common/sampling.cpp`): a copy of the sampler of the request for the draft, with its top-k, top-p, min-p, temperature, penalties and position, without grammar and reasoning budget. Drafts on groups and all MTP drafts draw with it.
- Copies of earlier text (ngram drafts) stay as they are.

**The quality does not change.** The check draws from the distribution of the full model, and what it draws does not depend on the draft. A draft can only be right or wrong. At temperature 0 nothing is drawn, and the texts are the same as before.

**What does change:** a fixed seed gives another text than before this note, and than upstream. Repeating a request with its seed works as before.

`tests/test-sampling-shared-draws.cpp` checks it without a model: the distribution over 200,000 draws along a text and over 200,000 seeds (chi-square), independent neighbours, clone and reset, tokens that a filter has ruled out. With noise of 0.01 in the logits two chains agree in 99.6% of the draws.

Switch: `LLAMA_SHARED_DRAWS=0` = the old sampler and drafts of the most probable tokens.

## 4. Speed

Three questions (`llama_context`, a Python module, a refrigerator in Russian), 384 tokens each, thinking, 1.0 / 0.95 / 20 / min-p 0, ROCm. All values are t/s over all answers of a run.

| | Answers | before | **now** |
| --- | ---: | ---: | ---: |
| **Qwen3.8 IQ4_XS, one card, behind 62K** | 6 | 11.3 (8-21) | **28.8** (25-31) |
| tokens per check | | 4.3 | **17** |
| the same at temperature 0, not thinking | 3 | 44.1 | 43.7, the same texts |
| **Qwen3.8 IQ4_XS, one card, behind 256K, context 262K** | 3 | not measured | **18.8** (17-23) |
| Qwen4 Q4, two cards, behind 62K | 6 | 179.6, 50% of the drafts right | 181.5, 53% |
| Qwen3.8 Q4_K_M, two cards, behind 62K | 6 | 82.9, 41% | 82.1, 39% |
| NemoChonk Q4_K_XL, two cards, behind 62K (1.0 / top-p 1.0 / min-p 0.005) | 6 | 80.1, 69% | 82.5, 71% |

- **Short drafts gain nothing that shows.** On two cards the difference is smaller than that between two answers: one Russian answer of Qwen3.8 without the change was easy to guess and ran at 111 t/s, the others at 70-89.
- The gain comes from long drafts, and only Qwen3.8 on one card writes them so far.
- Behind 256K there is no old value: it would have taken another reading of 4 minutes, and the row above shows the effect.

## 5. Checks

- `gate rocm`: 12 of 12, record `470d6dd28e014ca6`, both goldens unchanged.
- The test of section 3, `build-rocm`, `build-vulkan`, `build-cpu`.
- The same request twice on one server: two of three answers with thinking are the same, the third parts after 552 characters. It was read once from the start and once from the prompt cache, so its last batch had another shape; at temperature 1.0 a difference in the last digits can change a draw. With the old code two servers that got the same requests in the same order gave the same three texts.
- **A trap:** after Ctrl+C PowerShell does not run the rest of the line, here `Remove-Item env:...`. `LLAMA_LOGITS_TOPK=0` stayed in the terminal and cost the next run 4% at temperature 0. `serve.ps1` of the harness sets the variables for its own process only.

## 6. Next

- **The check beside the next draft** ([R224](R224_draft_passes.md) §6). Its calculation is for drafts at temperature 0. With 17 instead of 26 tokens per check it brings 6%, see [R227](R227_errors_of_drafts_on_groups.md), which also explains where the wrong tokens come from.
- The number of passes per draft: with thinking the MTP block is right less often, a draft of 32 tokens takes 11 to 17 passes. Section 2 says that no other way of drawing helps there.
