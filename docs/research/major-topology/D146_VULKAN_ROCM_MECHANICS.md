# D146: Vulkan - porting the D145 ROCm mechanics

Status (2026-12-02, measured): **keepalive accepted and on by default** for two or
more Vulkan devices; MMVQ column-inner shader kept (neutral, identical results);
FA preconvert threshold kept opt-in (no gain).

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
