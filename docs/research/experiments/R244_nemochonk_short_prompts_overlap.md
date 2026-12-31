# R244: NemoChonk, the experts of a short prompt next to the attention of their layer (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | prompts of 300 to 8,000 new tokens are read **7 to 23% faster on one card and 8 to 15% on two**, with the same bits. 4,000 tokens on one card: 1.67 s instead of 2.05 |
| Open question | none for this step |
| Next step | "Next", item 1 |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `lp.py` and `lpdiff.py` (probabilities behind texts of chosen lengths, bit by bit), `early244.py` (where a batch waits), `depth.py` (writing behind a prompt), `run.ps1`.
Related: [R195](R195_nemochonk_short_prompts.md) (how a short prompt shares its experts between link and CPU), [R240](R240_nemochonk_early_experts_and_ring.md) (the same order for writing), [R243](R243_nemochonk_indexer_in_prompts.md).

## 1. The idea and its limit

A batch below 8192 tokens waits for the routing of a layer, then the link brings the most used missing experts and the CPU computes the rare ones. Router and experts read the residual from before the mixer (attention or linear attention), but the graph had them behind it. So link and CPU
stood still while the card computed the mixer.

`GGML_CUDA_EXPERT_CPU_STATS=1` shows the waits. At 4,000 tokens on two cards the 23 layers with experts outside VRAM waited 625 ms for their routing and then 669 ms for link and CPU, of about 1,600 in all. The smaller of the two, layer by layer, is what an overlap could hide at most:
15% of a prompt of 1,000 tokens and about 30% from 4,000 on. Not all of it, because the routing also waits for the shared expert and the residual streams.

## 2. How it works

- `nemochonk.cpp` puts router and experts in front of the mixer for 33 to 8191 tokens, only in layers whose experts are not all in VRAM.
- The step of R195 has two halves now (`ggml_cuda_lmoe_prompt_step`). The first waits for the routing, launches the experts of the cache and starts link and CPU. The second ends with the sum and runs right before the first node that reads it, as in R240. The launches of the mixer lie between them.
- The experts that arrive are computed on a stream of their own, next to the mixer.
- Their scratch has to live until the sum. The norm behind the sum names it as two sources it does not read, the way of R242.
- When the pool of the mixer takes rows of the expert cache, the open step ends first: experts may be on their way into these rows. That happened twice in every run of section 5 with long and short prompts.

`LLAMA_EXPERTS_EARLY_PROMPT=0`: behind the mixer.

## 3. What did not work at once

The new order alone gave 1 to 10% on one card and 1 to 8% on two. Three things were in the way:

1. **Layers with all experts in VRAM lost their kernel.** On two cards five layers have none outside. The two extra sources stopped their fusion (`MOE_PROMPT`), they ran as single nodes, slower and with other last digits. The comparison of bits showed it, the speed did not. These layers keep the old order now.
2. **Arrived experts stood behind the mixer in the queue of the card.** They held their slots, and at 8,000 tokens only 55 slots were free for 80 to 100 experts: the link waited for the card. Hence the second stream.
3. **With the second stream nothing overlapped any more.** HIP on Windows keeps launches back until something submits them, and nothing submitted the mixer before the sum. It is submitted every 8 nodes now.

The copy of the experts was a kernel of up to 512 workgroups that only waited for PCIe and took the wave slots of the card meanwhile. 8 fill the link as well, as in R240: 3 to 8% on two cards, before item 3 was solved.

## 4. Speed

New tokens per second, one run per number, old and new within the same half hour. Lengths that were read twice: the second time.

| new tokens | two cards, MTP: before | after | | one card, 475K: before | after | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 614 | **667** | +9% | 443 | **472** | +7% |
| 1,000 | 1449 | **1558** | +8% | 1073 | **1196** | +11% |
| 2,000 | 1809 | **2001** | +11% | 1397 | **1611** | +15% |
| 3,000 | 2168 | **2471** | +14% | 1586 | **1929** | +22% |
| 4,000 | 2595 | **2854** | +10% | 1956 | **2398** | +23% |
| 6,000 | 2326 | **2682** | +15% | 1815 | **2234** | +23% |
| 8,000 | 2519 | **2773** | +10% | 2199 | **2698** | +23% |

One card gains more: all of its 28 expert layers lie outside VRAM, two cards have 23 such layers.

Longer prompts gain only in their rest behind the last full batch: -1 to +5% in single runs at 17K to 26K tokens. Writing behind prompts of 1,000 to 7,500 tokens is the same within 1.5%, with the same drafts, although the cache has up to 8% fewer slots during such a prompt.

## 5. Checks

| Check | Result |
| --- | --- |
| Probabilities behind 10 texts of 300 to 8,000 tokens, before against after, two cards with MTP and one card | bitwise equal |
| 8 texts of 300 to 26,000 tokens in mixed order, two cards and one | bitwise equal, also with `GGML_ALLOC_BY_SIZE=2`. Run before the last change, which only replaced how launches are submitted (`ggml_cuda_submit`) |
| `lab ext repeat readme-nemochonk-mtp` | 0 of 73 differ, final build. 234 MiB of memory spill, as before (DEFERRED.md) |
| `lab ext repeat readme-q4-mtp-rocm` | 0 of 73 differ (before the last change, which Qwen4 does not run) |
| `lab gate rocm` | 12 of 12, golden hashes unchanged (before the last change as well). NemoChonk is not in it |
| Vulkan build | compiles, not run |

No KLD: the bits are the same. Agent sessions were not run, the NemoChonk numbers of the README are older.

## Next

1. The delta net computes what is known to be zero or is thrown away (R243, section 6): 5 to 11% at most on two cards, about half of that looks possible to me, not measured. Same bits.
2. The card is the limit of short prompts now. Its kernels for them are the 8-bit ones of R195, because CPU and card have to give the same bits; the f16 kernel of R241 is faster but rounds differently.
3. Last: the search for the error of the early transfer (R242, section 6), 15 to 20 minutes of runs.
