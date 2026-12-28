# R201: both cards compute the logits (Qwen4 on two ROCm cards, 2026-12-27)

## Status

| | |
| --- | --- |
| State | done, on in the two-card Qwen4 plans of `serve.ps1` where it fits: Q4 up to 256K of context |
| Best result | Qwen4 Q4 with MTP on two cards: 185 -> **212** t/s, without MTP 128 -> **139** |
| Quality | the same texts, drafts and probabilities, character by character |
| Cost | 260 MiB on the first card |
| Next step | the same for Qwen3.8 and NemoChonk: done in [R202](R202_halves_and_three_bugs.md); the first draft step and the target graph behind a gate |

Switch: `LLAMA_OUTPUT_HALVES`, see [ENV_VARS](../ENV_VARS.md). Harness (git-ignored): `build_logs/r198-decode/dec.py` (six texts), `build_logs/r200-gaps/func.py` (17 kinds of requests).
Before this: [R200](R200_no_idle_device.md).

## 1. The idea

The output matrix of Qwen4 Q4 is 520 MiB. A token reads all of it, 0.88 ms on one card, and a round with two drafts reads it three times: 2.6 of 12.3 ms. All that time the first
card has nothing to do, since its layers come first.

So the first card gets a copy of the first half of the rows. For batches of up to 8 tokens each card multiplies its half and picks the 64 largest logits of it. The
host puts the two short lists together. No logits travel between the cards.

## 2. What was built

| Part | What it does |
| --- | --- |
| `llama_output_halves_split` (`llama-tp.cpp`) | the loader reads the first half of `output.weight` a second time, onto the card of the first layer. The second card keeps the whole matrix for prompts and long drafts |
| `build_output_halves` (`llama-graph.cpp`) | two products and two top-k instead of one, for the target and for the draft head |
| `merge_topk_halves` (`llama-context.cpp`) | the k largest of a row are among the k largest of each half |
| Full logits | a grammar, `n_probs` or a sampler without top-k reads them from both cards |
| Draft head | the server takes the ten largest logits of each half instead of a sampler in the graph |
| Gate of [R200](R200_no_idle_device.md) | holds both cards. The first card also checks drafts, so a draft step is launched ahead only when more than 85% of the last ones were wanted |

Other cases use the whole matrix as before: more than 8 tokens, LoRA, samplers in the graph, one card, other models.

## 3. Results

One run each, stock cards, 98K context, 384 tokens, temperature 0, in t/s:

| Text | MTP, R200 | MTP, R201 | no MTP, R201 |
| --- | ---: | ---: | ---: |
| story | 150.9 | **172.0** | 136.9 |
| code | 213.1 | **242.9** | 139.5 |
| russian | 177.3 | **203.5** | 139.5 |
| math | 215.2 | **245.6** | 139.5 |
| edit | 208.7 | **236.0** | - |
| summary | 191.7 | **216.7** | - |
| harmonic mean of the first four | 185.1 | **211.5** | 138.8 (R200: 128.3) |

A round went from 12.3 to **10.8 ms**, a token without MTP from 7.89 to 7.31 ms. Prompts are as fast as before.

`lab lane … --levels 3` (64K prompt, 256 tokens, one run) covers R200 and R201 together:

| Lane | R199 | now |
| --- | ---: | ---: |
| Qwen4 Q4, 2 cards | 114 | **126** |
| Qwen4 Q4, 2 cards, MTP | 152 | **191** |
| Qwen4 Q4, 1 card x8 (only R200) | 89 | 92 |
| Qwen4 Q4, 1 card x8, MTP (only R200) | 107 | 110 |

## 4. When it is on

`serve.ps1` sets it for two ROCm cards when the whole model is in VRAM and half of the matrix still fits on the first card.

| Plan | First card, peak of the plan | Halves |
| --- | ---: | --- |
| Q4, 98K, with and without MTP | 13.3 of 15.6 GB | on |
| Q4, 256K, with and without MTP | 14.3 | on |
| Q4, 475K | 15.5 | off |
| Q6 | 15.4 | off |

## 5. Correctness

- Six texts with MTP and without: equal to R200, with the same numbers of drafts.
- 17 kinds of requests with halves on and off, once with MTP and once without drafts: JSON schema, JSON object, GBNF grammar, tool calls (free and required), `n_probs` before and after sampling,
  `logprobs`, seeded sampling with `top_k` 40, 0 and 200, penalties, DRY, logit bias, Mirostat, `ignore_eos`. All answers are equal, and so are 824 probabilities, in every digit.
- `lab gate rocm`: 12 of 12 (`20261227T112635Z`). Its arms `zero_draft` and `v2_ub32` now run with halves, so `zero-draft` compares them with the whole matrix bit by bit.
- Qwen4 on one card and Qwen3.8 with MTP: texts and drafts as in R200.

## 6. Two traps

- **The scheduler does not know the device of a view of a weight.** The second half is a view of the whole matrix, and it ran on the CPU: 15 t/s. The nodes are now pinned (`llama_tp_pin`).
- The gate refused the first card, because the draft context had never sent anything to it and had no ring for inputs there.

## 7. Noticed on the way

Qwen3.8 with MTP wrote 86 t/s in L3, 92 on 2026-12-25. The answer is another one since [R197](R197_dense_prompt_kernels.md): it quotes lines of the prompt, and `ngram-v2` proposed 281 more tokens
that did not fit. The number of accepted drafts is the same (176). A shorter draft does not pay: [R204](R204_short_ngram_drafts.md).
