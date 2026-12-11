# FP8 E4M3 KV cache

State 2026-12-11 (D163-D164). Turn it on with `-ctk f8_e4m3 -ctv f8_e4m3 -fa on`: the
KV cache takes half the memory of f16. History: D095-D096 (`docs/research/D096_*`,
the removed native Vulkan kernel), D098-D099 (ROCm), D146 and D151 (Vulkan routes).

## Format

E4M3 with exponent bias 7. Exponent 15 is reserved and decodes as NaN, so the largest
value is 240; NaN encodes as 0x7F; rounding is to nearest with ties away from zero.
Subnormals are man x 2^-9, and a value that rounds up to 8/512 becomes byte 0x08, the
smallest normal. CPU (`ggml.c`), HIP (`ggml-cuda/fp8.cuh`) and Vulkan (`types.glsl`)
write the same bytes. Every byte they write is also an OCP E4M3FN byte of the same
value, so gfx12 hardware FP8 reads the cache as it is.

Tests (`test-backend-ops`, exact on Vulkan and ROCm): CPY f32 -> f8 on 64 boundary
values (ties, the subnormal round-up, 232-240, Inf) and on a 6.3M-value sweep of
[2^-15, 512]; CPY f8 -> f32 on all 240 non-reserved bytes; SET_ROWS f8 (the cache
write). FLASH_ATTN_EXT with f8 K/V against the CPU, including single-token decode and
the MTP verify widths. The CPU encoder matched a reference on all 2^32 inputs.

## Vulkan

The cache is written by SET_ROWS (`f32_to_fp8_e4m3`, `copy_to_quant.comp`) and read
by `fp8x4_to_vec4`: one 32-bit load per four values, exact, no branches. Q and the
softmax P stay in f16.

| batch | route | switch |
| --- | --- | --- |
| decode, MTP verify (up to 8 query rows) | raw f8 cache in the FA kernel | `GGML_VK_FA_F8_SMALL_DIRECT=0` |
| sparse prefill (Qwen4 QSA) | raw f8, only the picked cells | `GGML_VK_FA_SPARSE_PREFILL_DIRECT=0` |
| dense prefill | f16 copy of the cache (`dequant_f8_e4m3.comp`), then f16 FA | `GGML_VK_FA_NO_PRECONVERT=1` |

A Vulkan build needs only `glslc`: the hand-written SPIR-V kernel (`GGML_VK_FA_F8_NATIVE`),
which needed spirv-as and Python, was removed in D164.

With MTP and an f8 or q8_0 cache, Vulkan keeps the last 8 KV layers in f16 (12 for f8
at a context of 98K or more) for the draft's acceptance (D096-K). There is no such tail
when the KV lives in RAM (D161). `LLAMA_VK_MTP_KV_LAST_F16=N` sets it, `0` turns it off.

## ROCm/HIP (gfx12)

Native FP8 WMMA attention is on by default. KQ takes f8 K for D = 64, 80, 96, 112, 128
and 256; P*V takes f8 V for D = 64, 128 and 256 (80/96/112 use native KQ and convert V
to f16). It also quantizes Q and the softmax P to E4M3. Other shapes, older targets,
unaligned KV and mixed K/V types convert the cache to f16 on the device.
`GGML_ROCM_FATTN_F8_NATIVE_KQ=0` turns the native route off, `GGML_ROCM_FATTN_F8_NATIVE_V=0`
keeps P*V in f16, `GGML_ROCM_FATTN_F8_REFERENCE=1` forces the portable reference. ROCm
adds no f16 tail under MTP unless `LLAMA_VK_MTP_KV_LAST_F16` is set (E348).

## Quality

KL divergence against upstream llama.cpp with an f16 cache, wikitext-2, 3 x 16K
tokens (`docs/research/experiments/D163_quality_gate_and_fp8_review.md`, re-run in D164):

| model | fork, f16 KV | fork Vulkan, f8 KV | fork ROCm, f8 KV | upstream against itself |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B Q6 | 0.0190 | 0.0195 | 0.0189 | 0.016 (ub512) |
| Qwen4-35B-A3B Q4 | 0.0194 | 0.0198 | 0.0204 | 0.016 (ub512) |
| Qwen3.8-27B Q4_K_M | 0.0047 | 0.0081 | 0.0053 | 0.0012 (ub512), 0.0042 (no coopmat) |

On Qwen4 f8 costs nothing measurable over f16: any rounding change flips some indexer
and router choices, and upstream changing only its ubatch already gives 0.016. On the
dense Qwen3.8 f8 costs a little: 97.2% of tokens keep the same top-1 against 97.5% with
f16, and most of the difference sits on a few tokens of one chunk. A q8_0 cache matches
f16 there (0.0043).
