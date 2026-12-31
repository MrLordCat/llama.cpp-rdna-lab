# R203: the output matrix in two halves without a copy, and two bugs of short NemoChonk prompts (2026-12-28)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | Qwen4 Q4 at 475K writes **134.7** t/s instead of 122.6 (+10%): the halves fit there now |
| Open | the early transfer of experts for NemoChonk (section 5): 9-14% on long prompts, but an old error next to it is not explained. Settled in [R248](R248_nemochonk_early_transfer.md), on by default since |
| Quality | the same texts and drafts, character by character |
| VRAM | 408 MiB free on the second card with NemoChonk, 497 with Qwen3.8 and MTP, 260 with Qwen4 Q4 |
| **Bugs fixed** | two of [R195](R195_nemochonk_short_prompts.md) and [R177](R177_nemochonk_rocm.md) in NemoChonk: the first short prompt after a start was read with 288 wrong bytes, and a cached expert could get 4 KiB of foreign numbers |
| Not possible | halves for Qwen4 Q6: a layer has 678 MiB, both cards together have about 220 MiB left |

Switch: `LLAMA_OUTPUT_HALVES=0`, see [ENV_VARS](../ENV_VARS.md). Harness (git-ignored): `build_logs/r203-halves/`. Before this: [R202](R202_halves_and_three_bugs.md).

## 1. What changed

In [R201](R201_output_halves.md) the first card got a copy of half of the output matrix, and the second card kept the whole one for batches of more than 8 tokens. Now each card holds one half and nothing twice:

- Every graph with outputs ends in two halves. Each card picks its own candidates, and the host puts the two lists together.
- When the host needs all logits, it reads both parts and joins them row by row. When a sampler runs in the graph, the parts are joined on the second card.
- `serve.ps1` plans with half of the matrix per card and chooses the split of the layers for it.

| Plan | Split before | Split now | Peaks now, MiB |
| --- | --- | --- | --- |
| Qwen4 Q4, 475K | 22 + 18 layers, no halves | 21 + 19, halves | 15,204 and 14,985, no spill |
| Qwen4 Q4, 256K, MTP | 22 + 18, halves by a copy | 21 + 19, halves | |
| NemoChonk, 128K, MTP | expert cache 7,050 and 7,550 | 7,050 and **7,950** | 14,835 and 15,155, no spill |
| Qwen3.8, 128K, MTP | second card up to 13,513 | up to **13,016** | |

## 2. Speed

`dec.py`, 256 tokens, temperature 0, one run each, stock cards, in t/s. "Off" is `LLAMA_OUTPUT_HALVES=0` in the same binary.

| Text | Qwen4 Q4, MTP | | Qwen3.8, MTP | | NemoChonk, MTP, 128K | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| | off | on | off | on | off | on |
| story | 147.6 | **168.2** | 82.4 | **92.2** | 73.1 | **78.7** |
| code | 210.6 | **240.0** | 108.7 | **122.2** | 81.7 | **88.6** |
| russian | 170.8 | **195.4** | 94.9 | **106.8** | 74.2 | **81.5** |
| math | 221.4 | **252.1** | 122.2 | **136.9** | 88.1 | **96.4** |
| edit | 727.8 | **776.2** | 568.0 | **575.3** | 82.7 | **90.2** |
| summary | 183.7 | **207.9** | 100.5 | **110.8** | 77.4 | **82.9** |

Texts and numbers of accepted drafts are equal in all 18 pairs. The gain is that of [R201](R201_output_halves.md) and [R202](R202_halves_and_three_bugs.md); new is that Qwen4 has it at 475K too:

| Qwen4 Q4, 475K, split 21 + 19 | off | on |
| --- | ---: | ---: |
| story | 119.5 | **133.6** |
| math | 125.9 | **135.7** |

The 400 MiB of cache for NemoChonk are not worth much: with 7,950 instead of 7,550 MiB writing stayed within 1%.

**Another split of the layers gives another text, with and without halves.** One group of kernels does not reach across the border between the cards, and the layer there rounds differently. With these groups switched off
(`GGML_CUDA_FUSION_SKIP`), 21 + 19 and 22 + 18 give equal texts.

## 3. Bug 1: a captured graph kept an address that was only lent

- **How it showed.** `parked.py` asks a prompt five times, from its slot and from the prompt cache. With NemoChonk and MTP 1 or 2 of 4 prompts had more than one answer, also without the halves. `GGML_CUDA_EXPERT_CACHE_CHECK=1` found 4 KiB
  of logits in slot 102 of the expert cache.
- **Cause.** The scratch memory of a prompt graph is lent from the expert cache and goes back after the prompt. When prompts of the same shape repeated, their graph was captured with that address. The replay wrote to it while the slot
  belonged to the cache again.
- **Fix.** Graphs that use lent memory are not captured.
- **Who was hit.** NemoChonk since the cache and the prompt share memory (R177), when prompts or turns of equal length came again and again. The expert stayed damaged until it left the cache.

## 4. Bug 2: the first short prompt after a start

- **How it showed.** After bug 1 was gone, one prompt still had two answers: the first one after a start, and all later ones. `GGML_CUDA_NODE_HASH` found the first node that differed, 75 launches into the second card. Its input was right at the first
  launch and had 288 zeros at the 75th.
- **Cause.** The first use of a layer writes zeros behind every slot of the cache. For a short prompt the cache keeps all slots but those under the tensors of the prompt (R195), and the zeros went there too.
- **Fix.** These slots are left out. They get their zeros when they come back to the cache, as before.
- **Who was hit.** The first prompt of up to 4096 tokens after a start of NemoChonk, when the zeros met a tensor still in use. Seen with MTP on two cards at 100 and 498 tokens, not without MTP. The logprobs of the
  first token were off by up to 0.09.

| 12 prompts, five ways each | more than one answer |
| --- | ---: |
| before | 1-2 of 4 |
| with the fix of bug 1 | 1 of 12 |
| with both | **0 of 12** |

`lab ext repeat` did not see them: it asked every shape twice and did not look at the very first prompt. It has a new part, *first prompts*: 10 differences without the fixes (8 there, 2 in the parked part), none with them.

## 5. The early transfer of experts for NemoChonk

[R196](R196_one_card_long_prompts.md) left it off next to experts computed on the CPU: 8 of about 280 long prompts had other logprobs, cause unknown. Bug 1 looked like that cause. `pf.py` reads three long prompts in turn with short ones between them:

| Early transfer | Bug 1 fixed | 8192 tokens | 6000 | 4096 | Other answers |
| --- | --- | ---: | ---: | ---: | ---: |
| off | yes | 4394 ms | 3989 | 2343 | 0 of 13 |
| on | yes | **3987** | **3422** | 2377 | 0 of 125 |
| on | **no** | 3978 | 3420 | 2384 | 0 of 70 |

It saves 9% at 8192 tokens and 14% at 6000. **The cause is not proven:** the test finds nothing without the fix either, so it does not show the old error, and 0 of 125 says little. The early transfer stays off. To decide, first find a run that
shows the error without the fix (the harness of R196), then repeat it with the fix.

For these runs two conditions with `ggml_cuda_lmoe_used` in `runtime_graph.inc` were switched off by hand (`ggml_cuda_expert_select_waits` and `ggml_cuda_prefetch_graph_begin`). The source has no switch for them.

## 6. Checks

- `lab gate rocm`: 12 of 12 (`20261228T054652Z`). Its arms compare drafts, fusions and the halves bit by bit.
- `lab ext repeat` with the new part:

  | Lane | First | Short | Parked | Kinds |
  | --- | ---: | ---: | ---: | ---: |
  | NemoChonk, MTP | 0 of 16 | 0 of 35 | 0 of 14 | 0 of 8 |
  | Qwen4 Q4, 2 cards, MTP | 0 of 16 | 0 of 35 | 0 of 12 | 0 of 8 |
  | Qwen4 Q4, 1 card, MTP | 0 of 16 | 0 of 35 | 0 of 13 | 0 of 8 |
  | Qwen3.8, MTP | 0 of 16 | 0 of 35 | 0 of 12 | 0 of 8 |
  | Muse | 0 of 16 | 0 of 35 | 0 of 14 | 0 of 8 |

- 17 kinds of requests on Qwen4 and Qwen3.8 with MTP, two chats in one batch, and samplers in the graph (`rare.py`), with halves on and off.
- L3, one run, reading / writing: Qwen3.8 with MTP 2120 / **96.9** with halves, 2120 / 89.0 without (a pair the day before: writing 94.4 and 87.4). NemoChonk with MTP 2327 / 69.9. All answers right.
- `lab-unit`, `python-compile`, `diff-check`, the CPU and the Vulkan build pass.

## 7. Open

- The early transfer of section 5: find a run that shows the error of R196 without the fix of bug 1, then repeat it with the fix.
- The other items for writing speed, in order: [DEFERRED.md](../../../DEFERRED.md#next-on-rocm-2026-12-27).
