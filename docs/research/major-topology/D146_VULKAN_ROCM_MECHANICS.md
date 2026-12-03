# D146: Vulkan - porting the D145 ROCm mechanics

Status (2026-12-02, measured): **keepalive accepted and on by default** for two or
more Vulkan devices; MMVQ column-inner shader kept (neutral, identical results);
FA preconvert threshold kept opt-in (no gain).

Update (2026-12-03): **IQ4_XS integer-dot (q8_1) mat-vec path, on by default**, plus
the column-inner loop in the float mat-vec shader. On UD-Q4_K_M, MTP n3 decode goes
from 38.2 / 44.4 / 37.3 to 49.5 / 46.8 / 44.6, and spec none from 29.2 / 26.4 / 23.0
to 31.0 / 27.8 / 24.1. See "IQ4_XS integer-dot path" below.

## FA for decode and MTP verify on f8 KV (2026-12-03)

Micro-benchmark: `test-backend-ops perf -o FLASH_ATTN_EXT -p hsk=256`. The new perf cases
use the Qwen attention shape (hs 256, 4 KV heads, GQA 6). Env variants:
`build_logs/d146-vulkan/fa_bench.ps1`. The table is in us per call.

| route | f8 1 tok 8K / 64K | f8 4 tok 8K / 64K | f16 4 tok 8K / 64K |
|---|---|---|---|
| before: scalar staged (1 tok), preconvert + cm1 (4 tok) | 94 / 597 | 333 / 2515 | 68 / 567 |
| f8 direct cm1 for <= 8 rows | 50 / 341 | 168 / 1273 | 68 / 567 |
| + token packing | 50 / 341 | **91 / 688** | **45 / 465** |

1. **f8 direct for small batches (default on)**. With f8 KV, batches of up to 8 query
   rows skip the preconvert. They read f8 directly in the coopmat1 kernel, without the
   full-tile LDS staging. Prefill keeps the preconvert: the direct route was 23% slower
   there (D131 C2). f8 -> f16 is exact, so acceptance and outputs are unchanged.
   `GGML_VK_FA_F8_SMALL_DIRECT=0` restores the old routes. With per-token K scales, the
   scalar kernel is kept.
2. **GQA token packing (default on)**. GQA packing used one workgroup per query token
   (N = gqa_ratio = 6 rows of 16). An MTP verify of 4 tokens therefore read and
   dequantized every K/V tile 4 times. Now a coopmat1 workgroup takes
   T = Br / gqa_ratio = 2 tokens (12 rows). Tile row R maps to token
   `gqa_iq1 * T + R / G` and head `iq2 + R % G`. Q load, the mask row, the output and the
   split_k O/L/M stores use that mapping (`Flags & 16`). `GGML_VK_FA_TOKEN_PACK=0`
   disables it. The split_k count changes with fewer workgroups, so the summation order
   and the acceptance change.

Server, UD-Q4_K_M dual, f8 KV, spec none: 31.0 / 27.8 / 24.1 -> **31.3 / 29.6 / 26.9**.
This is ahead of ROCm (28.5 / 27.5 / 26.1) on all three lanes.

MTP n3 (acceptance differs per build, so the time per verify step is the fair measure):

| Lane | IQ4_XS MMVQ only: tok/s, acc, ms/step | + f8 direct | + token packing (r1/r2) |
|---|---|---|---|
| L1 | 49.54, 80/140, 55.3 | 49.57, 80/140, 55.3 | 44.38 / 43.97, 73/157, 55.1 |
| L2 | 46.85, 166/265, 61.9 | 48.09, 166/265, 60.3 | 58.10 / 57.87, 178/229, 57.7 |
| L3 | 44.65, 174/242, 71.0 | 46.02, 174/242, 68.9 | 52.50 / 52.39, 177/232, 63.1 |

Checks: FLASH_ATTN_EXT 4316/4316 on Vulkan2, including 24 new packing cases (2..8
tokens, f16/f8, with and without split_k, with sinks). Answer checks are 12/12 with MTP
and with spec none (series `answers-fa-tokpack`, `answers-fa-tokpack-none`).

### MTP step phases after the changes (2026-12-03)

`LLAMA_SPEC_SERVER_PHASE_TIMING=1`, MTP n3, median per step (ms):

| | Vulkan before D146 (L2) | Vulkan now (L1+L2) | ROCm D145 (L2) |
|---|---|---|---|
| draft (3 tokens) | 11.32 | 11.36 | 9.78 |
| target verify, 4 rows: decode + process | 55.26 + 2.30 | 41.40 + 2.36 | 21.83 + 20.59 |
| sample + accept | 0.79 | 0.71 | 0.67 |

The verify pass now matches ROCm. The remaining gap of about 1.6 ms per step is
in the draft. Pipeline parallelism stays off for Vulkan on NextN/MTP models, and
that guard also applies to spec none. Forcing it on
(`LLAMA_MTP_PIPELINE_PARALLEL=1`) gave +1..2% prefill and -1.5% decode, so it is
not worth enabling. Prefill (-11..12% against ROCm) is about 70% coopmat matmul at
67..88 TFLOPS, with IQ4_XS the slowest type. This area was already explored in
E062-E143 and D094.

## Prefill: int8 coopmat1 MMQ port (2026-12-03, rejected as default)

Ported upstream #27952 (int8 coopmat1 MMQ for RDNA3/4) with the follow-ups #30283, #31079
and #32528. Shaders are taken from upstream/master. MUL_MAT_ID stays on the old path (the
fork lacks the #29998 prepass). RDNA4 is detected through `VK_EXT_shader_float8` without a
new architecture enum. MUL_MAT 944/944 with the path off and with it forced on.

TFLOPS per call on Vulkan2 (n=1024; shapes (17408,5120) / (5120,17408) / (10240,5120)), fp16 coopmat vs cm1:

| type | fp16 coopmat | int8 cm1 |
|---|---|---|
| q4_K | 77.1 / 73.1 / 75.5 | 48.0 / 46.9 / 46.8 |
| q5_K | 71.6 / 68.3 / 72.2 | 44.0 / 43.0 / 42.9 |
| iq4_xs | 76.0 / 71.9 / 74.4 | 60.0 / 58.2 / 58.4 |
| q6_K | 63.1 / 61.6 / 63.7 | 52.0 / 51.3 / 50.6 |
| q8_0 | 74.2 / 74.9 / 79.2 | 63.2 / 61.7 / 61.5 |
| q4_0 / q3_K / iq4_nl (4096x512x14336) | 82.2 / 67.6 / 77.9 | 68.7 / 50.9 / 63.2 |

On the AMD proprietary Windows driver (26.11.2), every type is slower with int8 cm1
(upstream measured RDNA4 on RADV/ACO; #32528 describes a compiler gap). The path is off by
default on that driver. `GGML_VK_MMQ_CM1=1` enables it, `GGML_VK_MMQ_CM1_ALL_TYPES=1` also
enables the types excluded on RDNA4, and `GGML_VK_MMQ_CM1_TRACE=1` prints the selected pipelines.

Where the prefill gap is: single-GPU matmuls trail ROCm by about 10% only on the
m=17408 / k=5120 shapes, and they are equal or faster on k=17408. FA at 1024 rows is slower
at 8K (5.5 vs 4.4 ms) but faster at 64K (45 vs 63 ms). ROCm's pipeline parallelism is
worth 3..5% of its prefill (`LLAMA_MTP_PIPELINE_PARALLEL=0`: L1-L3 2021/1933/1663 ->
1959/1847/1582), while forcing it on Vulkan gave only +1..2%.

## IQ4_XS integer-dot path (2026-12-03)

The perf logger (`GGML_VK_PERF_LOGGER=1`, MTP n3, L1) showed IQ4_XS at 231 GB/s for
the n=4 verify mat-vec, against ~530 GB/s for Q4_K/Q5_K. It took 48% of the verify
mat-vec time. Vulkan had no integer-dot path for IQ4_XS, so it used float dequant.

Steps:

1. Float shader column-inner loop (`mul_mat_vec.comp`, K_PER_ITER 8 types). The B
   columns are loaded first, and each weight row is dequantized once for all
   columns. Result: IQ4_XS n=4 252 GB/s, MTP +3%, acceptance identical.
2. IQ4_XS MMVQ (`mul_mat_vecq.comp` + `mul_mat_vecq_funcs.glsl`). `repack4` maps the
   nibbles through `kvalues_iq4nl` to int8. `get_d_scale` returns `d * (ls - 32)`. It
   uses the K-quant column-inner loop with the Q6_K formula. The generator and pipeline
   list now include `iq4_xs`, and `ggml_vk_get_dequantize_mul_mat_vec` accepts it.
   `GGML_VK_IQ4XS_MMVQ=0` switches back to the float path, and `=2` limits the integer
   path to 2..8 columns. MUL_MAT_ID keeps the float path.

IQ4_XS bandwidth (perf logger, L1 MTP): n=4 252 -> 430 GB/s, n=3 271 -> 399, n=1 420.

| Lane | MTP n3 before (r1/r2) | MTP n3 IQ4_XS MMVQ (r1/r2), accepted | none `=0` | none default |
|---|---|---|---|---|
| L1 | 39.40 / 39.32 | 49.54 / 48.24 (80/140) | 29.17 | 31.04 |
| L2 | 45.69 / 45.67 | 46.85 / 46.70 (166/265) | 26.31 | 27.79 |
| L3 | 38.13 / 38.19 | 44.65 / 44.52 (174/242) | 22.84 | 24.07 |

The int8 path changes the numerics, so acceptance changes (75/154, 174/243 and 169/258
before). Checks: `test-backend-ops` MUL_MAT 944/944 and MUL_MAT_ID 768/768 on Vulkan2.
Answer checks 12/12 with MTP and with spec none (series `answers-iq4mmvq`,
`answers-iq4mmvq-none`). ROCm for comparison: MTP 56.4 / 47.2 / 51.0, none 28.5 / 27.5 / 26.1.

## Results

Correctness: `test-backend-ops` on Vulkan2 MUL_MAT 944/944, FLASH_ATTN_EXT 4292/4292
(also with `GGML_VK_FA_PRECONVERT_MIN_ROWS=9`). Fixed answer checks with keepalive,
spec none and MTP n3, L1-L3: 12/12 correct
(`build_logs/d146-vulkan/answers_vulkan.py`, series `answers-ka200`).

**Keepalive, spec none, dual (A/B/B/A, decode tok/s):**

| Lane | off a / off b | 50 us | 200 us | 1000 us | default (200) / `=0` |
|---|---|---|---|---|---|
| L1 | 24.44 / 24.40 | 29.22 | 29.24 | 29.22 | 29.17 / 24.49 |
| L2 | 22.53 / 22.71 | 26.34 | 26.40 | 26.41 | 26.36 / 22.60 |
| L3 | 19.88 / 20.48 | 22.89 | 23.01 | 22.97 | 22.92 / 20.24 |

Prefill unchanged (+-0.5%). The period does not matter between 50 and 1000 us because
the next fill is only queued after the previous one completed. MTP n3 with keepalive:
38.16 / 44.38 / 37.32 vs 37.45 / 43.52 / 36.43 without (+1.5..2.5%; MTP steps leave
the cards less idle).

**MTP verify changes (MTP n3, base / new shader / new shader + preconvert threshold 9 /
base again):** L1 37.47 / 37.34 / 39.53 / 37.43, L2 43.32 / 43.75 / 42.69 / 43.72,
L3 36.25 / 36.87 / 36.34 / 36.61. The shader keeps acceptance identical (75/154,
174/243, 169/258) and is within noise. Skipping the preconvert changes the numerics
(acceptance 78/145, 173/242 at L1/L3) and gives no consistent gain, so it stays opt-in.

**One card vs two (UD-MXFP4-requant, decode tok/s, prefill in brackets):**

| | one card (Vulkan2) | two cards, keepalive off | two cards, keepalive on |
|---|---|---|---|
| L0 none | 35.12 (1289) | 28.65 (1837) | 33.63 (1845) |
| L1 none | 34.19 (1282) | 27.78 (2028) | 32.71 (2028) |
| L0 MTP n3 | 51.76 (1225), no f16 tail | - | 50.47 (1843) |
| L1 MTP n3 | 52.12 (1238), no f16 tail | - | 51.03 (2055) |

Keepalive cuts the dual-card decode penalty from -18% to -4%, while two cards keep
+43..58% prefill. With MTP the two are equal on decode (one-card runs need
`LLAMA_VK_MTP_KV_LAST_F16=0` to fit; acceptance differs, 35/81 and 74/157 vs 38/72 and
79/142).

## Baseline (2026-12-02, before any D146 change)

`build-vulkan-gcc16` at `d9f25dcc0`, Ryzen 7 7700 / B650E, driver 26.11.2,
`Qwen3.8-27B-UD-Q4_K_M.gguf`, f8_e4m3 KV, `b8192/ub1024`, `-dev Vulkan2,Vulkan1 -sm layer -ts 1,1`,
seed 42, one run per cell; MTP rows use `LLAMA_VK_MTP_KV_LAST_F16=8`.

| Lane | none prefill / decode | MTP n3 prefill / decode (accepted) | Sept decode none / MTP |
|---|---|---|---|
| L1 | 1625.7 / 25.05 | 1792.2 / 37.46 (75/154) | 25.42 / 39.00 |
| L2 | 1706.3 / 22.89 | 1800.7 / 42.46 (174/243) | 23.61 / 35.36 |
| L3 | 1481.1 / 20.32 | 1560.7 / 36.49 (169/258) | 22.19 / 35.14 |

ROCm on the same machine (D145): none decode 28.5 / 27.5 / 26.1.

Device map since the monitor moved back to a discrete card: `Vulkan0` iGPU,
`Vulkan1` RX 9070 XT with the monitor (PCI bus 3), `Vulkan2` RX 9070 XT without it
(bus 6), from `vulkaninfo` deviceUUID.

## Single card

`Qwen3.8-27B-UD-Q4_K_M` does not fit one 16 GB card on Vulkan (15374 MiB weights +
512 MiB KV > 15419 MiB free); the driver pages into system memory and prefill drops
to ~150 tok/s. Runs moved to `build_logs/d146-vulkan/invalid-spill/`.

With `UD-MXFP4-requant` (13.5 GB) one card gives L0 1288.5 / 35.12 and L1 1282.2 /
34.19 (spec none). MTP on one card overflows again: the f16 KV tail (+256 MiB), the
4x recurrent state for verify rollback (598 vs 150 MiB) and the draft KV (+64 MiB)
exceed the 1021 MiB left; prefill falls to 170 tok/s while decode stays at 57.6.
The dual-card MXFP4 rows and an MTP run without the f16 tail are still to be run.

## Changes

1. **Keepalive (default on, 200 us)** - `runtime/vk_keepalive.inc`. `GGML_VK_KEEPALIVE_US=<us>`
   (default 200, `0` disables), `GGML_VK_KEEPALIVE_WINDOW_MS` (default 50). While graphs ran within
   the window on two or more devices, a host thread keeps exactly one 4-byte
   `vkCmdFillBuffer` queued on each device's compute queue; the next one is submitted
   only after the previous one completed, so nothing piles up behind a long graph.
   Submits take the shared `queue_mutex`. Resources are released by the last
   `ggml_backend_vk_free`.
2. **MMVQ K-quant column-inner loop** - `vulkan-shaders/mul_mat_vecq.comp`. For
   Q4_K/Q5_K/Q6_K the q8_1 input of all NUM_COLS columns is loaded first, then every
   weight row is unpacked (`repack4` + scale) once and reused for all columns. The
   per-(row, column) expression is the same as `mmvq_dot_product`. Targets the MTP
   verify step (4 columns), where the old loop unpacked each row once per column.
   IQ4_XS has no integer-dot path on Vulkan and is unchanged.
3. **FA preconvert threshold (opt-in)** - `runtime/vk_dispatch.inc`. With f8/q8_0 KV
   any `neq1 > 1` batch preconverted the whole K/V of the layer to f16 before FA. MTP
   verify has 2..4 rows, so every verify step rewrote the full cache of every
   quantized attention layer. With GQA packing these batches already get the decode
   shape (`N = gqa_ratio`). `GGML_VK_FA_PRECONVERT_MIN_ROWS=9` keeps `neq1 <= 8` on
   the direct decode route; the default 2 keeps the old behaviour.

Already present on Vulkan (survey): multi-column mat-vec up to 8 columns, GQA head
packing for N <= 8 (per query row, not tokens x heads), GPU TOP_K for k < 1024.

## Scripts (all steps above were run on 2026-12-02)

`build_logs/d146-vulkan/gpu_steps.ps1 -Step tests|mtp|keepalive|single`:
`test-backend-ops` MUL_MAT and FLASH_ATTN_EXT (with and without the new threshold),
MTP A/B against the saved baseline binary in `build_logs/d146-vulkan/bin-baseline/`,
keepalive A/B/B/A at 50 and 200 us, and the single vs dual MXFP4 rows. Answer checks
follow for any change that is promoted to a default.
