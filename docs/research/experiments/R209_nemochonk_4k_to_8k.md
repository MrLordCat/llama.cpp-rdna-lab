# R209: NemoChonk prompts of 4,000 to 8,000 tokens (ROCm, 2026-12-28)

## Status

| | |
| --- | --- |
| State | done, on by default for NemoChonk |
| Best result | 4,200 tokens in **2.34 s instead of 3.64**, 6,000 in 3.21 instead of 3.88. L1 (6.6K) 1,848 t/s instead of 1,581 |
| Price | none measured |
| Agent session | no change (157 s of work): it has no turn of that size |
| Open | from 8,000 tokens on sharing with the CPU gains nothing more: 8,192 take 4.4 s |
| Next step | the early transfer (`DEFERRED.md`), or missing experts of Qwen4 on the CPU ([R208](R208_prompt_lengths.md), section 7) |

Harness: `build_logs/r194-short-prompts/sweep.py` with `SWEEP_N`, `SWEEP_STRESS`. Related: [R195](R195_nemochonk_short_prompts.md), [R206](R206_tests_again.md).

## 1. Where it was slow

R206 found that prompts of 6K tokens are read slower (1,457 t/s) than those of 1.5K (1,576). [R195](R195_nemochonk_short_prompts.md) lets the link and the CPU share the missing experts
of a prompt, but only up to 4,096 tokens. That limit is from R179, when a short batch still brought all its experts over PCIe. Above it a batch copies every expert.

## 2. What changed

1. Next to experts on the CPU the limit is 8,192 tokens, the size of a full batch (`GGML_CUDA_EXPERT_SELECT` still sets it). Other models keep 4,096.
2. A batch counts as a part of a longer prompt, whose experts are copied ahead, only from 8,192 tokens on. Before, any multiple of 256 did if it was the longest so far. So the first
   prompt of 1,024 tokens took 3.9 s in the README lane ([R197](R197_dense_prompt_kernels.md), section 7), now 1.06 s. For other models it is a power of two now.

## 3. Results

Two RX 9070 XT, PCIe 4.0 x8 each, `readme-nemochonk-mtp` (UD-Q4_K_XL, MTP, 128K), median of two new prompts, ms:

| Tokens | 1500 | 3000 | 4090 | 4200 | 5000 | 6000 | 7000 | 8000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 1289 | 1821 | 2284 | 3643 | 3705 | 3875 | 4048 | 4289 |
| **now** | - | - | 2286 (4,096) | **2344** | **2708** | **3214** | 3729 | 4241 |

| L1 / L3, reading / writing | before | now |
| --- | ---: | ---: |
| with MTP | 1581 / 67, 2346 / 69 | **1848 / 72**, 2406 / 73 |
| without | not measured this day | 1889 / 71, 2430 / 69 |

Qwen4 Q4 on one card reads 1,280 to 3,072 tokens as before.

## 4. Checks

| Check | Result |
| --- | --- |
| Four prompts of 1,024 to 7,800 tokens, five times each between others | 0 of 20 differ |
| Shared with the CPU against everything over the link (`GGML_CUDA_EXPERT_CPU_PROMPT=2`), 600, 5,000 and 9,000 tokens | same logprobs |
| `lab ext repeat readme-nemochonk-mtp` | 0 of 73 differ |
| Agent session at 128K with MTP | ok, 13 of 13 tool calls, 3 of 3 recalls, 2337 / 92 |

The kernels are those of R195, whose KLD against upstream was 0.00144. It was not measured again.
