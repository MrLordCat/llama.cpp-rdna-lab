# D164: FP8 fixes and cleanup, MTP on one card, quality re-check

Goal: the three FP8 steps of the D163 plan (encoder fixes and tests, removal of the
native Vulkan kernel, fast f8 decode), the MTP numbers for the README including one
card at L3, and a quality re-check after the FP8 changes. Machine and harness as in
D162 (Windows 11, Ryzen 7 7700, 32 GB, RX 9070 XT x2, the desktop on Vulkan0;
`build_logs/d162-easy/run.ps1`, synthetic prompt, record checks at every level).
Cells are prompt / writing tok/s. Every run answered its record questions correctly.

## 1. Encoder fixes and tests

- The subnormal round-up clamp is gone from `ggml.c`, `ggml-cuda/fp8.cuh` and
  `types.glsl`: inputs in [7.5, 8)/512 now give byte 0x08 (2^-6) instead of 0x07.
- Vulkan `f32_to_fp8_e4m3`: NaN -> 0x7F, tested on the bits; subnormals are rounded
  exactly (x = f * 512, t = floor(x), up when x - t >= 0.5). `floor(x + 0.5)`, the
  D163 suggestion, is wrong for (0.5 - 2^-25)/512: the addition rounds up.
- Decoders: Vulkan reads exponent 15 as NaN (it read 0), and so does the HIP sparse
  decoder `qsa_f8x2_to_h2_scaled`. The encoders never write exponent 15 except NaN,
  so caches stay valid.
- New Vulkan CPY f32 <-> f8 (`copy_from_quant.comp` wrote four values per element for
  a one-value block; fixed) so the Vulkan encoder can be tested at all.
- `test-backend-ops`: CPY f32 -> f8 on 64 boundary values and on a 6.3M-value sweep
  (24 binades from 2^-15, two offsets per step, both signs), CPY f8 -> f32 on all 240
  non-reserved bytes, SET_ROWS f8 on the boundary values, f8 in the SET_ROWS type loop,
  single-token f8 decode FA (KV 1024 and 8192). Exact on Vulkan0, Vulkan2 and ROCm0;
  FLASH_ATTN_EXT f8 17/17 on Vulkan, 44/44 on ROCm. `build_logs/d164-fp8/fp8_ref.cpp`
  matched the CPU encoder on all 2^32 inputs and the decoder on all 256 bytes.
- ROCm FA tolerance: 16 generic f8 FA cases failed on ROCm at NMSE 6.6-7.9e-4
  against 5e-4, with the old encoder too (same 28/44). The default native P*V route
  quantizes the softmax P to E4M3 and has a documented 1e-3 allowance (D098 G3b).
  Generic f8 cases now use 1e-3 on ROCm and reset the ROCm route env first (they had
  inherited whatever a route-pinned case set before them); the route-pinned cases
  keep their own thresholds.

## 2. Native Vulkan FP8 kernel removed

Removed: `fp8_fa_cm1.spvasm`, `fa_q_f32_f8.comp`, the two `scripts/research/d096_*`
SPIR-V scripts, the `FA_F8_NATIVE` and vf16 routes and pipelines, the native debug
buffer and dumps, the unused `prealloc_fa_mask16` buffer, the `D096_FP8_*` shader
blocks, Python and spirv-as/dis/val in `ggml-vulkan/CMakeLists.txt` and the generator
arguments that went with them. Gone env vars: `GGML_VK_FA_F8_NATIVE`,
`GGML_VK_FA_F8_DUMP`, `GGML_VK_FA8_HOSTDUMP`. A Vulkan build now needs only glslc
(checked with no Python and no spirv tools on PATH). All other SPIR-V blobs are
byte-identical to the snapshot before the change (2426 files); the 22 f8 blobs changed.

## 3. One f8 decoder

`fp8x4_to_vec4` (types.glsl): one 32-bit load per four values, exponent and mantissa
moved into the f32 fields, subnormals built as 2^-6 + m * 2^-9 and the 2^-6 taken away
again, so no intermediate is a denormal. It replaces the byte-wise decoder with
branches and `ldexp` in the coopmat1 FA (decode, MTP verify, sparse prefill), the
scalar FA's own fast decoder, and the byte loads of `dequant_f8_e4m3.comp`.

Speed, Qwen4 Q4 on two cards (all in VRAM, KV f8, `-ts 5,5`), old and new binary
alternating:

| run | L1 | L3 | MTP acceptance |
| --- | --- | --- | --- |
| before, no MTP | 3465* / 77.7, 4833 / 77.0 | 4673 / 73.0, 4817 / 72.5 | |
| after, no MTP | 4828 / 77.5, 4841 / 76.7 | 4712 / 72.8, 4908 / 73.2 | |
| before, MTP n2 | 4521* / 63.4, 4703 / 81.8 | 4827 / 75.2, 4858 / 80.7 | 69/115, 142/225 |
| after, MTP n2 | 4653 / 80.5, 4569 / 79.4 | 4857 / 78.4, 4812 / 74.5 | 69/115, 142/225 |
| after, KV f16, no MTP | 4893 / 77.0, 4941 / 75.6 | 5047 / 72.3, 5004 / 71.7 | |

\* first run after a build (cold). The new decoder changes nothing measurable: the
f8 decode was not the bottleneck, and the scalar decode route already loaded 32 bits.
The drafts accepted are identical, token for token. f8 writes as fast as f16 and
reads a 64K prompt 2-5% slower.

## 4. Quality re-check

The f8 rows of the D163 matrix again (`build_logs/d164-fp8/quality.ps1`, same
references: upstream f16, wikitext-2, 3 x 16K):

| run | ΔPPL | Mean KLD | 99% KLD | same top |
| --- | --- | --- | --- | --- |
| Qwen4 Q6, Vulkan f8 | +0.26% | 0.0195 | 0.209 | 94.22% |
| Qwen4 Q6, plan 2 (KV and 4 expert layers in RAM) | bit-identical to the row above | | | |
| Qwen4 Q6, ROCm f8 | +0.01% | 0.0189 | 0.199 | 94.52% |
| Qwen4 Q4, Vulkan f8 | -0.06% | 0.0198 | 0.209 | 94.01% |
| Qwen4 Q4, plan 1 (one card) | +0.05% | 0.0194 | 0.207 | 94.27% |
| Qwen4 Q4, ROCm f8 | +0.05% | 0.0204 | 0.221 | 94.25% |
| Qwen3.8, Vulkan f8 | +0.43% | 0.0081 | 0.0215 | 97.19% |
| Qwen3.8, ROCm f8 | -0.02% | 0.0053 | 0.0159 | 98.47% |
| Q6 32K sparse prefill, f8 (against dense FA) | -0.03% | 0.0143 | 0.124 | 94.51% |

Everything matches D163 within its spread except Qwen3.8 on Vulkan (D163: 0.0059).
That one is not from this change: the binary from before D164 gives 0.008071 too,
digit for digit, as does a second run of the new one; f16 reproduces D163's 0.004650
exactly. The f8 prefill route alone moves it (`GGML_VK_FA_NO_PRECONVERT=1`: 0.0074,
ΔPPL +0.69%), and chunks 1 and 3 hardly move (0.0021/0.0025 in both): the difference
sits in chunk 2, on the few tokens D163 found to flip between correct kernel routes.
ΔPPL on Qwen3.8 follows those tokens, not the mean (lower KLD, higher ΔPPL above).
Why D163's run read 0.0059 was not found: same command, same config lines in the log,
no code change for this model in between.

## 5. MTP on one card

| model, card | plan | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| Qwen4 Q4, 1, no MTP (D162) | experts 11 VRAM / 27 RAM / 2 disk | 2593 / 62.2 | | 2435 / 56.4 |
| Qwen4 Q4, 1, MTP (serve.ps1 plan) | 10 / 27 / 3 | crashed | | |
| Qwen4 Q4, 1, MTP, `LLAMA_MTP_CTX_UBATCH=1024` | 10 / 27 / 3 | crashed | | |
| Qwen4 Q4, 1, MTP, `LLAMA_MTP_CTX_UBATCH=1024` | 7 / 25 / 8 | 2370 / 53.6 (64%) | | 2309 / 52.3 (62%) |
| Qwen3.8 IQ4_XS, 1, 98K, no MTP | q4_0 KV, all in VRAM | 1125 / 35.5 | | 712 / 31.7 |
| Qwen3.8 IQ4_XS, 1, 98K, MTP n3 | f8 KV, 11 of 16 KV layers in RAM | 1054 / 47.5 (64%) | | 585 / 19.5 (70%) |
| Qwen3.8 IQ4_XS, 1, 48K, no MTP (D162) | f8 KV, all in VRAM | 1175 / 35.4 | 1050 / 32.9 | |
| Qwen3.8 IQ4_XS, 1, 48K, MTP n3 | q4_0 KV, all in VRAM | 1095 / 54.1 (56%) | 894 / 57.8 (67%) | |

- Qwen4 on one card: the MTP layer is a full MoE layer (528 MiB of Q4 experts) that
  the plan without MTP never loads, plus 240 MiB of draft KV and the draft context's
  compute buffer. On Vulkan the draft context takes the target ubatch (4096 on one
  card): its prefill buffer (1 GB) did not fit next to the 10 VRAM expert layers the
  script planned with its 400 MiB allowance. With the draft ubatch at 1024 the run
  still ran out of VRAM in the first prefill, and available RAM fell to 0 MB. With 7
  VRAM layers it runs (RAM minimum 812 MB, VRAM peak 14.4 GB) but writes 14% (L1) and
  7% (L3) slower than the plan without MTP, and reads the prompt 5-9% slower.
- Qwen3.8 on one card at 98K: with MTP the KV no longer fits as q4_0, the plan moves
  11 KV layers to RAM, and VRAM still overflowed (16.1 GB peak, 3.4 GB shared). MTP
  then wins at 8K (+34%) and loses at 64K (-38%).
- Qwen3.8 on one card at 48K (its default) keeps everything in VRAM with MTP and
  writes 53-76% faster.

`serve.ps1` / `serve.sh` now leave MTP off with a note in both losing cases: one card
with Qwen4, and Qwen3.8 when the KV with MTP would not fit on the GPU even as q4_0.
Two cards keep it.

## 6. MTP on two cards (current plans)

| model | plan | L1 | L3 | without MTP (D162) |
| --- | --- | --- | --- | --- |
| Qwen4 Q6 | KV and 6 expert layers in RAM | 3462 / 76.1 (65%) | 3978 / 76.2 (69%) | 3779 / 65.7, 4449 / 62.2 |
| Qwen4 Q4 | all in VRAM | 4569-4653 / 79-81 (60%) | 4812-4857 / 74-78 (63%) | 4987 / 74.5, 4933 / 70.9 |
| Qwen3.8 Q4_K_M | all in VRAM | 1784 / 44.9 (52%) | 1536 / 47.1 (67%) | 1833 / 31.6, 1518 / 26.9 |

The MTP plan for Q6 moves two more expert layers to RAM, which costs 11% prompt
speed at 64K; writing gains 16-23%. Vulkan0 peaked at 15.7 GB dedicated with no
overflow (its 5.2 GB "shared" is the pinned RAM experts and KV).

Logs: `build_logs/d164-fp8/` (A/B, quality), `build_logs/d162-easy/mem/d164_*`,
`build_logs/d147-iq4xs/d164_*`, `build_logs/d147-iq4xs/d162_d164_*`,
`build_logs/d163-quality/*_d164*.log`.
