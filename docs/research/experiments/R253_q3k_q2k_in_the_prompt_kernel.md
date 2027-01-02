# R253: the prompt kernel of the experts reads q3_K and q2_K; q3_K experts in RAM gave NaN (2027-01-02)

## Status

| | |
| --- | --- |
| State | closed (2027-01-02) |
| Best result | GSQ-RCO `Q4_K_S` of Qwen4 reads 77K tokens at 9862 and 9641 t/s instead of 8705 and 8662 (+12%), as fast as our larger `UD-Q4_K_M` (9687, 9459) |
| Open question | the quality of this file against ours on more than 4 x 1K tokens |
| Next step | none for smaller files: the user does not go below Q4 (2027-01-02), so `Q3_K_XL` and `IQ3_XXS` are not tried |

Commits: the one this note is part of (local, not pushed). Harness: `build_logs/hub-scan/` (`layers.py`, `tiers-ppl.ps1`) and
`build_logs/uncensored/try.py`, both git-ignored.
Related: [R252](R252_q3k_experts_on_rocm.md) (the first bug with these experts), [R196](R196_one_card_long_prompts.md) (the kernel),
[R241](R241_nemochonk_expert_kernel_and_16k_batches.md).

## 1. Which layers were slow

`moe-prompt.cu` computes a whole expert layer of a prompt batch in one go, or not at all: one type it does not know sends gate, up and
down of that layer to the single nodes. In the `Q4_K_S` file these are 5 of 41 layers: `q2_K` in layer 0, `q3_K` in layers 1, 2, 12 and
13, each time gate and up, with a `down` of `iq4_xs` or `q4_K`. Gate and up have the same type in every layer, which the kernel needs.

## 2. The decoders

`prompt-mma.cuh` has a decoder per weight type (`pm_q`) that gives f16 weights times 8. Both new types hold the low two bits of a
superblock in the order in which q6_K holds its high two, and have a scale for every 16 weights:

- `q2_K`: 16 bytes with a scale and a min of four bits each, `d` and `dmin` at the end;
- `q3_K`: the third bit in a mask in front of the block, 16 scales of 6 bits packed into 12 bytes, minus 32.

`q3_K` needs one thing more. In the VRAM buffers of this fork its blocks have 112 bytes, in a copy of experts from RAM or from the drive
they have the 110 of the file, and gate and up of one layer can differ. The fields are at the same places, so there is one kernel, which
gets the size of a block per matrix. For the other types `pm_step` returns the constant as before.

## 3. Two bugs on the way

**q3_K experts in RAM gave NaN.** The buffer type for experts in RAM (`ROCm<N>_Host_Direct`) reported the allocation size of padded
blocks for `q3_K`, and that size is how every kernel recognizes them. But the CPU functions write this buffer, with the blocks of the file.
So all kernels read 110-byte blocks as 112-byte ones, in RAM and in the copies in VRAM. Plans for one card keep experts there; R252 did
not see it because it only ran on two cards. The buffer reports the plain size now.

**An abort with less than 64 experts.** `MUL_MAT_ID` with `q3_K` and more than 192 tokens went to the path that sorts the tokens by
expert, which takes views of the weights, which padded blocks do not allow. Such tensors always go to the MMQ kernel now. Qwen4 has 256
experts and never came there; the control run of the new test did.

## 4. Checks

A new test, `test-backend-ops -o MOE_FFN`: the layer as `build_moe_ffn` makes it, for the six types of the kernel, 40 and 300 tokens, and
two pairs of types. The kernel had no test of its own before, only the KLD of the models. It was seen failing: with four wrong scales in the
`q3_K` decoder and a wrong sign of the min of `q2_K` exactly the six cases with these types failed (error 0.4 to 1.1, limit 0.0005).

| Check | Before | After |
| --- | --- | --- |
| `MOE_FFN`, both cards | - | 14/14; 14/14 with `GGML_CUDA_Q3K_PADDED_STORAGE=0` (blocks of 110 bytes) |
| `MOE_FFN` with `GGML_CUDA_MOE_PROMPT=0` | abort at `q3_K`, 300 tokens | 14/14 |
| `MUL_MAT_ID`, every type, both cards | 786/786 | 786/786 |
| `MOE_FFN` on Vulkan (the build still works there) | - | 14/14 |
| `lab gate rocm` (our Qwen4 Q4 and Qwen3.8) | 12/12 | 12/12, every number as before, golden answers match |

GSQ-RCO `Q4_K_S` with the experts of its five layers in three places, KLD against the cached upstream base of our Q4 gate (4 x 1K tokens):

| Experts of layers 0, 1, 2, 12, 13 | Before, `-ub 64` | After, `-ub 64` | After, `-ub 1024` |
| --- | --- | --- | --- |
| VRAM | 0.0637, PPL 7.082 | **0.0611**, PPL 7.061 | 0.0613, PPL 7.053 |
| RAM (`LLAMA_EXPERTS_HOST`) | **NaN** | 0.0611, PPL 7.061 | 0.0613, PPL 7.053 |
| drive (`LLAMA_EXPERTS_DISK`) | 0.0637, PPL 7.082 | 0.0611, PPL 7.061 | 0.0613, PPL 7.053 |

The three places agree in every printed digit. With another tensor layout (`GGML_ALLOC_BY_SIZE=2`) the numbers stay as well: VRAM and RAM
at `-ub 1024`, and the zero-draft check of our own Q4.

The base is upstream's run of our own `UD-Q4_K_M`, so this KLD is the distance between two quantizations of one model. It shows that the
paths agree and does not rank the two files.

## 5. Speed

`serve.ps1 q4 -Mtp`, context 98304, one prompt of 76,992 tokens, then five questions; two cards unless stated.

| | reads, t/s | writes, mean of five answers | VRAM, MiB |
| --- | --- | --- | --- |
| GSQ-RCO `Q4_K_S` before | 8705, 8662 | 206 | 12784 + 11707 |
| GSQ-RCO `Q4_K_S` after | **9862, 9641** | 208, 207 | 12674 + 11736 |
| our `UD-Q4_K_M` | 9687, 9459 | 211, 210 | 12960 + 13610 |
| GSQ-RCO `Q4_K_S`, one card, after | 5344 | 152 | 15021 |

All answers and the tool call were right in every run. Writing does not use this kernel. The 2% between two runs of one file is as large as
the lead of the smaller file, so the two read equally fast.

## 6. Decision

Kept, without a switch of its own; `GGML_CUDA_MOE_PROMPT=0` turns the whole kernel off as before.

## Next

- Dropped by the user (2027-01-02, nothing below Q4): `Q3_K_XL`, whose expert types are all in the kernel now, and `IQ3_XXS`, which would need
  `iq3_s` and `iq3_xxs` listed here (decoders exist since R223) and new decoders for `iq2_*` and `iq1_m`.
- The quality of `Q4_K_S` against our `UD-Q4_K_M` on a longer text, before it could replace our file.
- A plan in `serve.ps1` for files smaller than ours; it still counts with the sizes of `UD-Q4_K_M`.
