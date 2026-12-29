# R223: the products with weights in prompts (Qwen3.8, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, on by default for prompt batches where the f16 kernels already ran |
| Best result | Qwen3.8 on one card reads 63K tokens at **1,468 instead of 1,347 t/s** and 250K at **1,067 instead of 988** (234 s). A batch of 1,024 tokens takes 577 instead of 637 ms |
| Cost | none in accuracy (KLD against the f16 run 0.0003) and no more VRAM |
| Open question | none. 8 bits for `ffn_gate` and `ffn_up` would add a third to the noise of the f8 KV (section 2); the user decided against it, 2026-12-29 |
| Next step | none for the weights in f16, the kernel is at its limit; section 6 |

Before: [R222](R222_prompt_attention.md) section 6, [R197](R197_dense_prompt_kernels.md). Harness (git-ignored): `build_logs/r223-prompt-weights/`.

R222 expected 546 -> 330 ms from tiles with 8 bits. **That did not hold:** 300 TFLOPS is the limit for i8 and f8, the weights run in f16, and 8 bits cost accuracy.

## 1. The limit

`peak.hip`, one RX 9070 XT, TFLOPS of the matrix instruction with other vector instructions beside each one (6 waves per SIMD):

| Others | 0 | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| f16 | 162 | 158 | 149 | 136 | 117 |
| f8 | 267 | 228 | 211 | 204 | 165 |
| i8 | 284 | 253 | 240 | 197 | 154 |

The f16 kernel of R197 needs about three others to decode IQ4_XS and reaches 112-118. None of these made it faster (`nm2.cuh`, real weights):

| Tried | TFLOPS, 5120 x 17408 |
| --- | ---: |
| the kernel of R197 | 116-118 |
| activations laid out as f16 tiles before, read from the L2 cache | 117-119 |
| 64 rows x 64 tokens per warp / 48 x 80 | 112 / 114 |
| 16 rows x 256 tokens | 86 |
| some tokens meet all rows before the next ones come | 112-118 |
| (wrong results: all activations from the nearest cache) | 135 |

## 2. Eight bits, rejected

An emulation in the engine (`emu.patch`) rounds the activations and the weights the way an i8 kernel would. KLD x 1000 against the same model in f16, mean of the first two of three pieces of
8,192 tokens (the third has a passage that blows any error up and hides the differences):

| Rounded | KLD x 1000 |
| --- | ---: |
| nothing, hipBLAS in f16 | 0.01 |
| **for comparison: the f8 KV that we use** | **0.57** |
| activations, a scale for 32 columns (as in ggml) | 0.48 |
| activations, a scale for 256 columns | 2.09 |
| the same with a factor per column, common to all tokens | 0.50 |
| of these only `ffn_gate` / `ffn_down` / attention and GDN | 0.04 / 0.23 / 0.25 |
| activations in 10 bits, a scale for 32 columns | 0.06 |
| activations and weights, one scale for 256 columns, columns with outliers apart | 0.68 |
| **the same for `ffn_gate` and `ffn_up` only** | **0.15-0.21** |

- A fast i8 kernel has no room for a scale per 32 columns, the correction costs more than the product. So the weights have to be brought to i8 with one scale per 256 columns, and that rounding
  costs about as much as the one of the activations.
- The matrices add up: gate + down + attention give the sum. `ffn_gate` and `ffn_up` are half of the weights and carry little of the error.
- Only those two in i8: about 65 ms less per batch (estimate from section 1), for a third of the noise of the f8 KV on top. Not done: the changes below bring as much for nothing.

## 3. What was changed

All of it in f16, with the kernel of R197:

- **IQ3_S and IQ3_XXS** (17% of the weights) went through a scratch buffer and hipBLAS. Now they have a decoder. The table gives 128 + n for four weights at once, a sign turns it into 128 - n
  with three integer operations for all four. 5120 x 17408: 1.69 ms, 17408 x 5120: 1.8 instead of 2.9 ms.
- **The feed-forward is one group of launches** (`DENSE_PROMPT_FFN`). The products with `gate` and `up` and the GLU wrote 71 MB of f32 each, and the next one read them back. Now `gate` writes
  silu(y) as f16, `up` multiplies it in place, `down` reads that and adds the residual while it writes. The types of the matrices may differ. The f16 values lie in one of the outputs that the graph has
  anyway; if every place overlaps with something still in use, the nodes run as before.
- **MUL_MAT -> ADD** in one launch (`DENSE_PROMPT_ADD`), the same bits as the two nodes.
- **Matrices of up to 64 rows** (`ssm_alpha`, `ssm_beta`: 48 rows). In blocks of 256 rows eight warps did all the work and the rest of the card waited. Now four warps share the columns of 16
  tokens: 0.056 instead of 0.27 ms, 96 times per batch. They also take f16 from 33 tokens on, not from 257.

## 4. Speed

Batches of Qwen3.8 IQ4_XS on one card without the server (`ppdepth.cpp`), the library before and after next to each other, ms:

| Tokens | Before | Now | |
| --- | ---: | ---: | ---: |
| 1,024 | 637 | **577** | -9% |
| 512 | 345 | 312 | -10% |
| 256 | 217 | 190 | -12% |
| 136 | 189 | 160 | -15% |
| 64 | 83 | 84 | |
| 1,024 behind 102K, KV in RAM | 935 | **873** | -7% |
| 512 behind 105K | 504 | 469 | -7% |
| 49 behind 107K (check of a draft) | 255 | 254 | |

Whole prompts through the server (`deep.py`, one run each, hidden record found every time):

| | R222 | Now |
| --- | ---: | ---: |
| 63,594 tokens | 1,347 t/s, 47 s | **1,468 t/s, 43 s** |
| 250,063 tokens | 988 t/s, 253 s | **1,067 t/s, 234 s** |

Writing is not touched: 35.5, 51.4 and 38.8 t/s behind 63K, 21.2, 34.0 and 26.8 behind 250K (R222: 34.5, 46.9, 38.3 and 17.3, 37.6, 29.9, other texts and other luck of the drafts). VRAM peak
15,251 MiB (15,237).

Other models, `readme-*` lanes, before and after, answers right:

| Prompt t/s | 7K | 53-64K |
| --- | ---: | ---: |
| Muse Glimmer Q6 | 2,049 -> 2,100 | 1,986 -> 2,031 |
| Qwen4 Q4 | 8,461 -> 8,524 | 7,571 -> 7,634 |
| NemoChonk | 1,870 -> 1,892 | 2,447 -> 2,457 |

## 5. Checks

- Products of real weights against exact ones (f64): relative error 3e-4 for all types, as before.
- Qwen3.8 against the run before the change, f16 KV: KLD 0.00027 ± 0.00020, top token equal in 99.95%.
- Qwen4 against upstream: 0.0215 (before 0.0225) at `-ub 512`, 0.0211 (0.0227) at `-ub 200`.
- Another tensor layout (`GGML_ALLOC_BY_SIZE=2`): the same bits.
- `gate rocm` 12 of 12: q38 (record `efdd65b3a15644f5`), q4 (record `5dc2a86707744422`). Prompt KLD 0.000501 and 0.021828, both as before.
- `lab ext repeat`: 0 of 72 answers differ on `readme-q4-mtp-rocm`, 0 of 73 on `readme-nemochonk-mtp`.

New golden answers for both models. Qwen3.8 because of section 3. Qwen4 because of `ssm_beta_alpha` (2048 x 64, q8_0): it used 8 bits below 257 tokens and is summed in another order now. With the
old library the old answers still came out, so it was no memory error. `DENSE_PROMPT_FFN` is in the list of fusions that round differently, `DENSE_PROMPT_ADD` is not and is checked bit by bit.

Switch: `GGML_CUDA_DENSE_PROMPT=0` for all of it, or `GGML_CUDA_FUSION_SKIP=DENSE_PROMPT_FFN,DENSE_PROMPT_ADD`.

## 6. What is left of a batch

577 ms: about 430 are products at the limit of the f16 kernel, 45 the GDN kernel, 20 norms, the rest many small nodes. Behind 100K tokens the attention adds 280.

- IQ2_S, IQ2_XS and Q3_K matrices (10 of 65 x 3 here) still take hipBLAS, and their layers miss the group. About 6 ms.
- The gate of the attention output in f16, as Qwen4 has it: about 7 ms.
- `ffn_gate` and `ffn_up` in i8: about 65 ms, section 2.
