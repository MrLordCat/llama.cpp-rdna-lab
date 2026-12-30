# R233: fusions that read weights after their place was given away (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | closed (2026-12-30), adopted |
| Best result | Qwen4 Q4 with only its gate experts in RAM (`-ot ffn_gate_exps=CPU`): perplexity 428,366 before, 7.1998 after, the same as without the fusion |
| Open question | none |
| Next step | none |

Harness: `build_logs/r233-weights-in-compute/` (git-ignored). Related: [R230](R230_rdna_boosts_survey.md) candidate 2, [R196](R196_one_card_long_prompts.md) (the fusion that was wrong).

## 1. The fault

When weights lie in RAM as plain CPU tensors (`-ot`, `-ncmoe`, `-ngl` below the number of layers), the scheduler copies them into the compute buffer of the card for a prompt batch of 32 tokens or more.
The copy is free after the last node that reads it, so the output of a later node may lie on it. One by one the nodes are right. A fusion of them still reads the weights while it writes that output.

stew675 found this in rdna-boosts (issue #287): `ggml_cuda_check_fusion_memory_ranges` passes over every leaf as "a weight", also over such a copy.
The same three lines are in the fork. But the fusion that failed there cannot meet such a copy here:

- it takes up to 8 rows here (16 there), and weights are copied from 32 on;
- the scheduler begins a new split at every node whose weights it has to copy, so gate and up with two copies never stand in one fusion.

What is left is one copy next to weights in VRAM, and the prompt fusions of the fork, which do not use that function.

## 2. Where it went wrong

Perplexity of 3 chunks of 2048 tokens of wikitext-2 (`ppl.ps1`), two cards, `-ub 2048`:

| Launch | Before | After | Without the fusion |
| --- | ---: | ---: | ---: |
| Qwen4 Q4, all in VRAM | 7.2170 | 7.2170 | - |
| Qwen4 Q4, `-ncmoe 12` | 7.2234 | 7.2234 | 7.1998 |
| Qwen4 Q4, `-ot ffn_up_exps=CPU` | 7.1998 | - | 7.1998 |
| **Qwen4 Q4, `-ot ffn_gate_exps=CPU`** | **428,366** | **7.1998** | 7.1998 |
| Qwen4 Q4, `-ot ffn_gate_shexp=CPU` | 7.2155 | - | - |
| Qwen4 Q4, `-ngl 30` | 7.1750 | - | - |
| Qwen3.8 Q4_K_M, all in VRAM | 6.2040 | - | - |
| Qwen3.8 Q4_K_M, `-ot ffn_gate.weight=CPU` | 6.2040 | 6.2042 | 6.2043 |

`MOE_PROMPT` (R196) computes gate and up and writes their product into the output of the SWIGLU. With the gate experts in RAM that output lay on their copy.
`-ncmoe` and `-ot ffn_up_exps=CPU` are not hit: there the new split stands inside the fusion, and it does not match.
The differences in the second decimal are the f16 kernels of R196 against the 8-bit ones of the single nodes.

`serve.ps1` was never hit. It keeps experts in RAM through `LLAMA_EXPERTS_HOST`, without copies by the scheduler.

## 3. The change

`ggml_cuda_in_compute_buffer()` asks whether a tensor lies in the compute buffer.

- `ggml_cuda_check_fusion_memory_ranges` passes over a leaf only if it does not lie there, as in rdna-boosts.
- `MOE_PROMPT`, `DENSE_PROMPT_*`, `LATENT_MOE`, `MOE_DECODE`, `MOE_TAIL_SUM` and `MOE_TAIL_GATE_ADD` take no weights from there. For all but the first no wrong answer was seen; they read their weights in the same way.

They refuse such weights always and not only when the places overlap. Otherwise the kernel, and with it the last bits, would depend on where the allocator put a tensor.
With all weights in VRAM or in the memory of `LLAMA_EXPERTS_HOST` nothing changes: same fusions, same perplexity to the last digit.

## 4. Checks

- ROCm gate: 12 of 12 (record `af5d495472234102`). The golden answers of Qwen3.8 and Qwen4 are the same to the bit.
- With `GGML_ALLOC_BY_SIZE=2`, another layout of the memory: the zero-draft check of Qwen4 passes, and `-ot ffn_gate_exps=CPU` gives 7.1998 again.

No speed was measured: the change is a comparison while the launches are chosen.
