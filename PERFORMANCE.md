# Current Performance

Latest snapshot: **2026-12-06** for Windows ROCm 10.2 and Vulkan Q4_K_M
(Qwen3.8 control, [below](#windows-qwen38-q4_k_m-l1-l3-2026-12-06)). The
dated sections retain the earlier Windows and Linux measurements. The Qwen4
main-model tables are in [docs/RESULTS.md](docs/RESULTS.md).

September reference machine: 2x AMD Radeon RX 9070 XT (16 GB, `gfx1201`), AMD Ryzen 7
5800X3D, 64 GB RAM, dual-GPU layer split.

Platform note:
- **Windows** rows are production measurements on Windows 11. The current
  Q4_K_M tables are ROCm 10.2 (2026-12-02, D145) and Vulkan (2026-12-03, D146);
  the older sections were re-run 2026-09-23 on `7c49e6212` (`build-rocm72`,
  `build-vulkan-gcc16`); the L1-L3 Windows-vs-Linux bracket is in
  [Windows vs Linux L1-L3](#windows-vs-linux-l1-l3-2026-09-23-vulkan-2026-09-26-rocm).
- **Linux** rows were measured on Linux with ROCm 10 (2026-09-09, W20-W26);
  they used GPU peer-to-peer (P2P), which ROCm on Windows does not provide, so
  Windows ROCm numbers are a non-P2P baseline.

Older benchmark tables (fork-vs-stock snapshots, Bonsai, extended/near-capacity,
pre-Qwen3.8 rows) were removed from this file awaiting the Windows re-runs.
Archived history stays in [BENCHMARKS.md](BENCHMARKS.md) and
[Q4_K_M_RESULTS.md](Q4_K_M_RESULTS.md).

All rows use FlashAttention, one server slot, cold prompt processing, no
prompt-cache reuse, no prime pass. Compare `none` and `MTP` only inside the
same model, backend, lane, and KV policy. Model quality (PPL) for each format
is listed in [Model Quality](#model-quality) — performance must not be
compared without it, because MXFP4/NVFP4 trade quality for speed.

## Windows Qwen3.8 Q4_K_M L1-L3 (2026-12-06)

Re-run of both tables below on the current code (after D151-D153), same machine,
model, lane contract and runtime profiles (ROCm: `GGML_SCHED_PIPELINE_COPIES=2`,
`GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`, MTP `LLAMA_SPEC_PREFILL_WINDOW=320`; Vulkan MTP
`LLAMA_VK_MTP_KV_LAST_F16=8`). KV `f8_e4m3`, one server for L1-L3 with a warm-up
shot (`build_logs/d147-iq4xs/answers_generic.py`). Every run answered its 6
questions correctly (24/24).

| Backend | Lane | Mode | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ROCm 10.2 | L1 | none | **1996.02** | 30.90 | **15.800** | - |
| ROCm 10.2 | L1 | MTP n3 | **1833.06** | **61.47** | **20.024** | 84/129 (65.1%) |
| ROCm 10.2 | L2 | none | **1910.62** | 29.66 | **10.384** | - |
| ROCm 10.2 | L2 | MTP n3 | **1877.62** | 51.06 | **12.010** | 154/299 (51.5%) |
| ROCm 10.2 | L3 | none | **1653.65** | **28.05** | **5.333** | - |
| ROCm 10.2 | L3 | MTP n3 | **1615.04** | **54.04** | **5.747** | 165/269 (61.3%) |
| Vulkan | L1 | none | 1795.06 | **32.61** | 15.372 | - |
| Vulkan | L1 | MTP n3 | 1798.82 | 46.81 | 17.960 | 75/153 (49.0%) |
| Vulkan | L2 | none | 1722.67 | **30.41** | 9.776 | - |
| Vulkan | L2 | MTP n3 | 1822.69 | **52.43** | 11.811 | 168/261 (64.4%) |
| Vulkan | L3 | none | 1497.50 | 27.64 | 4.905 | - |
| Vulkan | L3 | MTP n3 | 1590.14 | 51.53 | 5.639 | 174/243 (71.6%) |

Compared with the 2026-12-02/03 tables: prompt is within -1..+2% (ROCm -1%,
Vulkan +1..2%); ROCm decode is +7..+9% without speculation and +6..+9% with MTP;
Vulkan decode is +3% without speculation, MTP follows acceptance. Qwen3.8 has no
QSA selection and no offloaded experts, so D151 and D153 do not touch its paths.

## Windows ROCm 10.2 Q4_K_M L1-L3 (2026-12-02)

Measured on D145 (`6cc04bf3e`, `build-rocm102`), Windows 11, Ryzen 7 7700,
32 GB RAM, two RX 9070 XT and Adrenalin 26.11.2. The table uses
`Qwen3.8-27B-UD-Q4_K_M.gguf`, `ROCm1,ROCm0 -sm layer -ts 1,1`,
FP8 K/V (`f8_e4m3`), FlashAttention, `b8192/ub1024`, one slot and cold
prompts. Sampling was seed 42, temperature 0.2 and top-p 0.9. The
[runtime profile](docs/RESULTS.md#reproducing-the-rocm-results) applies to both modes.

| Lane | Context | Prompt / output tokens | Mode | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| L1 | 16,384 | 7,901 / 128 | none | 2014.62 | 28.54 | 15.225 | - |
| L1 | 16,384 | 7,901 / 128 | MTP n3 | 1822.07 | 56.39 | 19.376 | 84/129 (65.1%) |
| L2 | 49,152 | 30,609 / 256 | none | 1925.45 | 27.48 | 10.153 | - |
| L2 | 49,152 | 30,609 / 256 | MTP n3 | 1874.98 | 47.18 | 11.769 | 154/299 (51.5%) |
| L3 | 98,304 | 64,287 / 256 | none | 1659.99 | 26.08 | 5.274 | - |
| L3 | 98,304 | 64,287 / 256 | MTP n3 | 1609.47 | 50.96 | 5.693 | 167/264 (63.3%) |

Mean MTP decode across seeds 42, 7 and 123 was **49.1 / 50.9 / 52.6 tok/s**
at L1/L2/L3. The fixed long-context answer checks passed 12/12. The
September ROCm 7.2 measurements below are historical. The platform and
software changed, and the December L1/L2 prompts were about 6% and 7% shorter.

The build-guide check used a fresh build directory and the existing SDK
installation. With a game running in the background, the resulting server
completed L1 MTP at 1826.66 prompt and 56.62 decode tok/s and passed both
fixed-answer checks. The benchmark table uses the `final2-*` series;
the build check is recorded separately as `doccheck-run`.
[D145 experiment log](docs/research/major-topology/D145_AMD_REPOSITORY_SURVEY.md)

## Windows Vulkan Q4_K_M L1-L3 (2026-12-03)

Measured on D146 (`8d9e5f343`, `build-vulkan-gcc16`), on the same machine and with
the same lane contract as the ROCm table above. Devices are
`-dev Vulkan2,Vulkan1 -sm layer -ts 1,1` (Vulkan0 is the iGPU), with 8 threads. MTP
rows add `LLAMA_VK_MTP_KV_LAST_F16=8`. Keepalive, the IQ4_XS integer-dot mat-vec,
f8 direct FA for small batches and GQA token packing are the defaults. The fixed
long-context answer checks passed 12/12 (series `answers-fa-tokpack[-none]`).

| Lane | Context | Prompt / output tokens | Mode | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| L1 | 16,384 | 7,901 / 128 | none | 1778.96 | 31.55 | 15.062 | - |
| L1 | 16,384 | 7,901 / 128 | MTP n3 | 1774.58 | 44.37 | 17.445 | 73/157 (46.5%) |
| L2 | 49,152 | 30,609 / 256 | none | 1697.71 | 29.55 | 9.591 | - |
| L2 | 49,152 | 30,609 / 256 | MTP n3 | 1787.70 | 58.17 | 11.894 | 178/229 (77.7%) |
| L3 | 98,304 | 64,287 / 256 | none | 1469.00 | 26.96 | 4.807 | - |
| L3 | 98,304 | 64,287 / 256 | MTP n3 | 1559.36 | 52.38 | 5.552 | 177/232 (76.3%) |

Compared with ROCm, spec-none decode is +10.5 / +7.5 / +3.4% and prompt
throughput is −11.7 / −11.8 / −11.5%. The MTP decode rows mostly follow
acceptance. In time per verify step at L2, Vulkan takes 57.7 ms and ROCm about
53 ms. A live chat run of an 11-16k-token coding answer gave 54.9 tok/s on
Vulkan and 55.9 tok/s on ROCm. Changes and A/B runs:
[D146](docs/research/major-topology/D146_VULKAN_ROCM_MECHANICS.md).

### Q4_K_M Vulkan q8 vs native FP8 (Windows)

The current dual-Vulkan refresh uses `Vulkan1,Vulkan0`, layer split `1,1`,
`b8192/ub1024` and identical cold repo-snapshot prompts. The 12K/49K rows and
98K spec-none rows use 128 output tokens. The current 98K MTP rows use the D097
256-token adjacent bracket: q8 is the center of its two controls and FP8 uses
the production last-12-f16 policy. FP8 uses the native P5 FlashAttention route.
The Qwen3.8 rebaseline includes the W12 f8 decode indexing fix
(`a013f5230`); earlier Qwen3.6 f8 rows predate it and stay in
[Q4_K_M_RESULTS.md](Q4_K_M_RESULTS.md).

| Context | KV | Mode | Prompt / output | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12,288 | q8_0 | none | 7,958 / 128 | 1637.77 | **28.31** | 13.5852 | - |
| 12,288 | f8_e4m3 P5 | none | 7,958 / 128 | **1666.95** | 28.02 | **13.6357** | - |
| 12,288 | q8_0 + last8 f16 | MTP n2 | 7,958 / 128 | 1654.23 | **53.89** | **17.6927** | **84.2%** |
| 12,288 | f8_e4m3 P5 + last8 f16 | MTP n2 | 7,958 / 128 | 1599.87 | 48.26 | 16.5878 | 80.4% |
| 49,152 | q8_0 | none | 30,764 / 128 | 1532.79 | **26.05** | 5.1016 | - |
| 49,152 | f8_e4m3 P5 | none | 30,764 / 128 | 1524.51 | 24.78 | 5.0278 | - |
| 49,152 | q8_0 + last8 f16 | MTP n2 | 30,764 / 128 | 1637.44 | **48.56** | **5.9465** | **81.8%** |
| 49,152 | f8_e4m3 P5 + last8 f16 | MTP n2 | 30,764 / 128 | **1648.44** | 46.63 | **5.9526** | 74.4% |
| 98,304 | q8_0 | none | 58,186 / 128 | 1355.34 | **24.55** | **2.6480** | - |
| 98,304 | f8_e4m3 P5 | none | 58,186 / 128 | **1366.27** | 22.82 | 2.6460 | - |
| 98,304 | q8_0 + last8 f16 (r1) | MTP n2 | 58,120 / 256 | 1447.99 | **42.87** | 5.5278 | **71.5%** |
| 98,304 | **f8_e4m3 P5 + last12 f16** | MTP n2 | 58,120 / 256 | **1470.42** | 39.77 | **5.5502** | 60.8% |

On Qwen3.8 the FP8 prompt advantage over q8 has shrunk to roughly parity:
spec-none prompt throughput changes by `+1.8%`, `-0.5%` and `+0.8%` at
12K/49K/98K, while spec-none decode is `-1.0%`, `-4.9%` and `-7.1%`. MTP
aggregate changes by `-6.2%`, `+0.1%` and `+0.4%`. FP8 keeps the 5.88% main-KV
saving at every context, and MTP acceptance stays usable at 12K/49K
(`80.4%`/`74.4%` versus q8 `84.2%`/`81.8%`), but at 98K the last-12 f16 policy
lands at `60.8%` versus the q8 center's `71.5%`. The 98K last-12 f16 MTP
profile is therefore context-research material on Qwen3.8, not the default
recommendation. Artifacts use `q38-rb-vk-{12k,49k,98k}-{q8,f8}-{none,mtp2}-r1`
(98K q8 spec-none is r2 after a harness-timeout retry).

### Q4_K_M ROCm q8 vs native FP8 (Windows)

D098 adds byte-compatible HIP E4M3 cache conversion and a guarded native
gfx1201 `fp8 x fp8 -> fp32` FlashAttention body. The selected eight-wave body
uses `154-156 VGPR`, `29568 B` LDS and no spills/scratch. Focused reference,
KQ-only and full-native prefill/decode tests pass `6/6`. Qwen3.8 rows below
use the same contracts as the Qwen3.6 D098 table; the 49K spec-none bracket
keeps `b512/ub512` and 256 output tokens.

| Context | KV | Mode | Prompt / output | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 49,152 | q8_0 center | none | 30,764 / 256 | 1647.17 | 21.53 | 8.3481 | - |
| 49,152 | **f8_e4m3 native** | none | 30,764 / 256 | **1713.67** | **22.20** | **8.6528** | - |
| 49,152 | q8_0 + last8 f16 center | MTP n2 | 30,764 / 128 | 1625.29 | 35.14 | 5.6373 | 70.7% |
| 49,152 | **f8_e4m3 native + last8 f16** | MTP n2 | 30,764 / 128 | **1716.79** | **39.96** | **6.0332** | **78.2%** |
| 98,304 | q8_0 + last8 f16 center | MTP n2 | 58,186 / 128 | 1431.43 | 29.47 | 2.8343 | **65.8%** |
| 98,304 | **f8_e4m3 native + last12 f16** | MTP n2 | 58,186 / 128 | **1481.94** | **31.60** | **2.9461** | 65.3% |

The 49K same-binary spec-none bracket gives full FP8 `+4.0%` prompt,
`+3.1%` decode and `+3.7%` aggregate versus q8. MTP also passes quality at
49K: `+5.6%` prompt, `+13.7%` decode and `+7.5 pp` acceptance. At 98K FP8
keeps `+3.5%` prompt and `+7.2%` decode, with acceptance parity
(`-0.5 pp`). The guarded RDNA4 D=256 F8/F8 route is enabled by default; set
`GGML_ROCM_FATTN_F8_NATIVE_KQ=0` for complete rollback or
`GGML_ROCM_FATTN_F8_NATIVE_V=0` for KQ-only diagnosis. Details and artifacts:
[D098](docs/research/major-topology/D098_Q4KM_ROCM_FP8_KICKOFF.md).

### Qwen3.6-35B-A3B Q4_K_M Vulkan q8 vs native FP8 (Windows, diagnostic)

The local `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` is 22.66 GB and therefore uses
both 16 GB GPUs plus WDDM-managed residency. This first 35B checkpoint uses
`Vulkan1,Vulkan0`, layer split `1,1`, `ctx=32768`, `b8192/ub8192`, one slot,
FlashAttention, no warmup/reuse/prime, and two cold repo-snapshot tasks with
21,381/21,362 prompt tokens and 128 output tokens each. Results are single-run
diagnostic rows, not an r3 promotion.

| KV | Mode | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance | Main KV MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| q8_0 | none | 1962.97 | 61.45 | 9.73 | - | 340 |
| **f8_e4m3 P5** | none | **2048.05** | **70.10** | **10.36** | - | **320** |
| q8_0 + last8 f16 | MTP n2 | 317.80 | **71.04** | 1.85 | 81.25% | 580 + 64 draft |
| **f8_e4m3 P5 + last8 f16** | MTP n2 | **325.17** | 67.36 | **1.89** | **86.02%** | **576 + 64 draft** |

On the recommended `spec=none` profile, native FP8 improves prompt by 4.33%,
decode by 14.08%, and aggregate TPS by 6.47% while reducing main KV by 5.88%.
MTP n2 is not recommended for prompt-heavy 35B use on this machine: its target
and draft contexts release inactive prompt-processing schedulers, and the
`ub8192` working set triggers visible WDDM dedicated-VRAM eviction/reload on
one GPU. Prompt throughput falls to roughly 320 tok/s even though generation
acceptance remains high. The four observed memory drops across this benchmark
match two scheduler lifecycles for each of the two tasks; they are not model
reloads initiated by the benchmark harness. Artifacts use
`d098-vk35b-32k-{q8,f8}-{none,mtp2}-r1`.

### Windows vs Linux L1-L3 (2026-09-23 Vulkan, 2026-09-26 ROCm)

Same lane contract as the Linux table below, re-run on Windows 11: the
Vulkan rows with `7c49e6212` (`build-vulkan-gcc16`), the `Q4_K_M (UD)` ROCm
rows re-measured 2026-09-26 on `fea1c3180` plus the working-tree
flash-attention change (`build-rocm72`, HIP 7.2). KV
`f8_e4m3 / f8_e4m3`, `b8192/ub1024`, FlashAttention, `-ngl 999`, one slot,
cold prompt, `seed 42`, temp 0.2, top-p 0.9, `--no-warmup`, repo-snapshot
L1/L2, synthetic L3. Actual prompt geometry: L1 8386, L2 32996, L3 64287
tokens (Linux L2 33865 = +2.6%). Single run per cell (r1); artifacts
`build_logs/bench/win-*` (2026-09-23) and `build_logs/bench/post-d138-rocm-*`
(2026-09-26), index in `build_logs/bench/index.csv`.

**Windows ROCm 7.2** (`ROCm1,ROCm0 -sm layer -ts 1,1`, September reference):

| Model / format | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MXFP4-requant (dense) | L1 | none | 1999.23 | 27.05 | 14.340 | - |
| Q4_K_M (UD) | L1 | none | 2061.11 | 24.70 | 14.198 | - |
| Q4_K_M (UD) | L1 | MTP n3 | 1817.81 | 36.73 | 16.344 | 74/158 (46.8%) |
| MXFP4-requant (UD) | L1 | MTP n3 | 1825.71 | 44.77 | 17.175 | 74/155 (47.7%) |
| Q4_K_M (UD) | L2 | none | 1879.06 | 25.74 | 9.758 | - |
| MXFP4-requant (UD) | L2 | none | 1813.11 | 25.25 | 9.034 | - |
| Q4_K_M (UD) | L2 | MTP n3 | 1799.29 | 43.75 | 11.197 | 171/251 (68.1%) |
| MXFP4-requant (UD) | L2 | MTP n3 | 1751.81 | 41.49 | 10.238 | 149/315 (47.3%) |
| MXFP4-hybrid-attnQ6 | L2 | none | 1756.82 | 24.44 | 8.750 | - |
| NVFP4-native | L2 | none | 79.05 | 24.65 | 0.598 | - |
| Q4_K_M (UD) | L3 | none | 1555.55 | 24.85 | 4.959 | - |
| MXFP4-requant (UD) | L3 | none | 1528.46 | 22.01 | 4.768 | - |
| Q4_K_M (UD) | L3 | MTP n3 | 1495.92 | 39.09 | 5.169 | 170/252 (67.5%) |
| MXFP4-requant (UD) | L3 | MTP n3 | 1482.71 | 36.78 | 5.088 | 148/316 (46.8%) |
| MXFP4-hybrid-attnQ6 | L3 | none | 1484.54 | 21.35 | 4.630 | - |
| NVFP4-native | L3 | none | 79.71 | 22.35 | 0.313 | - |

`Q4_K_M (UD)` ROCm decode improved against the 2026-09-23 rows on five of
six lanes: L1 none `23.82 -> 24.70`, L2 none `24.00 -> 25.74`, L3 none
`20.92 -> 24.85`, L2 MTP `36.10 -> 43.75`, L3 MTP `36.37 -> 39.09`; L1 MTP
moved `38.22 -> 36.73` with acceptance `51.0% -> 46.8%` (the L2/L3 MTP rows
also gained acceptance: `50.0% -> 68.1%`, `60.3% -> 67.5%`, and MTP decode
tracks acceptance). The other formats and all Vulkan rows are from the
2026-09-23 pass.

**Vulkan note (closed 2026-09-27).** A transient `spec=mtp` prefill collapse
(`110-123` tok/s on L1-L3) appeared twice on 2026-09-26 without any change to
the `server.log` load section or batch structure, and **did not reproduce** on
2026-09-27: the identical `-dev Vulkan1,Vulkan0 -ts 1,1` command returned
`1361.9` tok/s at L3, next to `1365.0` for `-dev Vulkan0,Vulkan1 -ts 50,50`. It is a driver/VRAM-budget state, not a
Vulkan code issue. Headroom levers measured while it was active:
`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (L1 `122.8 -> 1734.4` tok/s; the
backend otherwise prefers the `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT`
type) and the `-dev` order (the last device takes the output layer plus
~1.4 GiB; `free 2749` vs `1425` on the display card). Do not poll
`\GPU Engine\Utilization Percentage` during a run; it halves decode.

**Windows Vulkan** (`Vulkan1,Vulkan0 -sm layer -ts 1,1`):

| Model / format | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MXFP4-requant (dense) | L1 | none | 1746.42 | 28.06 | 13.670 | - |
| Q4_K_M (UD) | L1 | none | 1569.17 | 25.42 | 12.332 | - |
| Q4_K_M (UD) | L1 | MTP n3 | 1606.98 | 39.00 | 15.059 | 78/146 (53.4%) |
| MXFP4-requant (UD) | L1 | MTP n3 | 1739.19 | 46.35 | 16.879 | 75/151 (49.7%) |
| Q4_K_M (UD) | L2 | none | 1470.80 | 23.61 | 7.693 | - |
| MXFP4-requant (UD) | L2 | none | 1577.90 | 25.95 | 8.318 | - |
| Q4_K_M (UD) | L2 | MTP n3 | 1580.02 | 35.36 | 9.103 | 151/311 (48.6%) |
| MXFP4-requant (UD) | L2 | MTP n3 | 1703.11 | 44.99 | 10.214 | 155/299 (51.8%) |
| MXFP4-hybrid-attnQ6 | L2 | none | 1542.28 | 24.67 | 8.057 | - |
| NVFP4-native | L2 | none | 1560.12 | 25.81 | 8.240 | - |
| Q4_K_M (UD) | L3 | none | 1243.99 | 22.19 | 4.050 | - |
| MXFP4-requant (UD) | L3 | none | 1322.88 | 23.48 | 4.303 | - |
| Q4_K_M (UD) | L3 | MTP n3 | 1357.37 | 35.14 | 4.685 | 162/278 (58.3%) |
| MXFP4-requant (UD) | L3 | MTP n3 | 1447.82 | 41.64 | 5.064 | 156/297 (52.5%) |
| MXFP4-hybrid-attnQ6 | L3 | none | 1295.55 | 22.61 | 4.200 | - |
| NVFP4-native | L3 | none | 1307.73 | 23.17 | 4.252 | - |

Deltas against Linux ROCm 10 (prompt / decode):

- NVFP4-native Windows ROCm `-84% / -1%` at L2 and `-83% / +3%` at L3 -
  unusable for prompt-heavy lanes on Windows HIP; Windows Vulkan runs the
  same file at `1560/1307` prompt tok/s.
- MXFP4 prompt `-11%` (L1 dense), `-13%` (L2 UD), `-13%` (L3 UD); decode
  within `-3%`.
- Q4_K_M spec-none at parity (`+3%/+2%` L2, `-1%/+1%` L3); Q4_K_M MTP n3
  decode `-24%` (L1), `-10%` (L2), `+9%` (L3) driven by lower Windows
  acceptance (47-60% vs 52-78%).
- Vulkan prompt is `-15..-20%` against Windows ROCm, decode at parity;
  Vulkan MTP rows at L3 keep `+9%` decode over Linux.

P2P caveat: Linux ROCm rows used GPU peer-to-peer transfers; ROCm on Windows
does not expose P2P, so Windows ROCm rows are a non-P2P baseline and the
delta mixes OS/driver and interconnect differences.

## Linux reference (2026-09-09) — L1 / L2 / L3, ROCm 10

Measured on Linux with ROCm 10 on the same 2x RX 9070 XT hardware;
Windows re-runs completed 2026-09-23 (see above). Contract (bench2
`rdna-lab`): `batch 8192 / ubatch 1024`,
KV `f8_e4m3 / f8_e4m3`, FlashAttention, `ROCm1,ROCm0 -sm layer -ts 1,1`,
`-ngl 999`, one slot, cold prompt, `seed 42`, temp 0.2, top-p 0.9,
`--no-warmup`, repo-snapshot prompts for L1/L2:
- L1: 8,450 prompt / 128 output (ctx 49152)
- L2: 33,865 prompt / 256 output (ctx 49152)
- L3: 64,287 prompt / 256 output (ctx 98304, synthetic - see below)

| Model / format | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| MXFP4-requant (dense) | L1 | none | **2253.06** | 29.38 | **15.787** | W26 MMQ default; W24 nwarps=8 |
| Qwen3.8-27B-Q4_K_M (UD) | L1 | MTP n3 | 1836.97 | 50.13 | 18.674 | acceptance 89/114 (78.1%) |
| Qwen3.8-27B-MXFP4-requant (UD) | L1 | MTP n3 | 1825.13 | 50.99 | 18.716 | acceptance 80/139 (57.6%) |
| Qwen3.8-27B-Q4_K_M (UD) | L2 | none | 1765.82 | 23.53 | 8.517 | Q4 reference (UD file, 16.46 GiB) |
| Qwen3.8-27B-MXFP4-requant | L2 | none | **2076.46** | 25.92 | **9.777** | W26 MMQ default; W24 nwarps=8 |
| Qwen3.8-27B-Q4_K_M (UD) | L2 | MTP n3 | 1712.48 | 39.94 | 10.542 | acceptance 166/264 (62.9%) |
| Qwen3.8-27B-MXFP4-requant | L2 | MTP n3 | 1666.09 | **49.195** | 10.028 | acceptance 169/256 (66.0%) |
| Qwen3.8-27B-MXFP4-hybrid-attnQ6 | L2 | none | 1769.91 | 24.26 | 8.623 | attn/output/tokembd Q6_K + rest MXFP4 |
| Qwen3.8-27B-NVFP4-native | L2 | none | 488.95 | 24.86 | 3.218 | prefill -4x; quality best of FP4 |

L1/L2 MTP rows: L1 on the W20 binary, L2 MXFP4 MTP on the W24 binary
(pre-W26 prefill routing; decode numbers remain the reference until the
Windows re-run).

### Linux L3 (2026-09-09, ROCm 10, 98K synthetic)

W28 sweep: `ctx=98304`, deterministic **synthetic** context
(`repo-snapshot` is capped at ~53K tokens - only usable to L2), 64,287 prompt /
256 output, same `batch 8192 / ubatch 1024`, KV `f8_e4m3`, `ROCm1,ROCm0 -sm
layer -ts 1,1`, `-ngl 999`, one slot, `seed 42`, temp 0.2, top-p 0.9,
`--no-warmup`. All rows are the clean `r1` runs (an earlier pass ran while a
Minecraft process was on the GPU; those records are kept as `*-r0-mc` and are
not the reference).

| Model / format | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B-Q4_K_M (UD) | none | 1539.60 | 20.80 | 4.735 | - |
| Qwen3.8-27B-Q4_K_M (UD) | MTP n3 | 1329.83 | 33.27 | 4.568 | 64.5% (167/259) |
| Qwen3.8-27B-MXFP4-requant (UD) | none | 1765.49 | 22.60 | 5.362 | - |
| Qwen3.8-27B-MXFP4-requant (UD) | MTP n3 | 1502.55 | 33.68 | 5.081 | 52.4% (155/296) |
| Qwen3.8-27B-MXFP4-requant | none | 1769.05 | 22.90 | 5.387 | - |
| Qwen3.8-27B-MXFP4-hybrid-attnQ6 | none | 1718.59 | 21.63 | 5.199 | - |
| Qwen3.8-27B-NVFP4-native | none | 473.85 | 21.75 | 1.736 | - |

Read at 98K (56K prompt + decode dominated by prefill):
- MXFP4-requant prefill is **+14.7%** vs Q4_K_M (1765.5 vs 1539.6) and
  aggregate **+13.3%** (5.362 vs 4.735) - the W24/W26 wins hold at L3.
- MTP acceptance at 98K is precision-limited (52.4% vs ~66% at L2); the W30
  KV16/32/64 f16-tail sweep raised acceptance to 67.9% deterministically but
  cost -6% prompt eval (1505 -> 1415 tok/s) - **rejected** because prompt
  throughput is the primary objective on this machine (see W30).
- MTP acceptance drops at 98K: **52.4%** (MXUD) / **64.5%** (Q4) vs ~66%/78%
  at L2; aggregate MTP is slightly below spec-none (5.081 vs 5.362) - the
  98K draft state is worse, MTP only pays on longer outputs.
- NVFP4-native remains unusable for prefill-heavy lanes (473.9 t/s,
  aggregate 1.736); hybrid is close to MXFP4 but not faster (extra Q6 bytes).

Results summary (same binary A-B-A):
- **W24** `calc_nwarps` RDNA4 ncols=1: MXFP4 -> `nwarps=8`
  (decode L1 +5.0%, L2 +3.0%, MTP +1.8%).
- **W26** `ggml_rdna4_mxfp4_mmq_max_ne11` default 4096 + MXFP4 case in the
  RDNA4 `should_use_mmq` switch: prefill L1 **+20.8%**, L2 **+17.4%**, decode
  neutral (`w26mmq-a1/b/a2-l1,l2`).
- **W26b** Q4_K control (UD-Q4_K_M): prefill 1765.82 / decode 23.53; no Q4_K
  regression (routing unchanged).
- **W24/W25** MTP acceptance is a draft-state ceiling: profile
  `#acc rate/pos = (0.800, 0.600, 0.432)`; `n_max=2` 41.57, `n_max=4` 44.16,
  `p_min=0.5` 44.25 — n3 (49.195) stays best. Draft up-quantization (Q6_K) and
  `small_k` for MXFP4 measured negative (docs below).

## Model Quality

Perplexity is the quality gate for this repo. The MXFP4/NVFP4 rows trade
quality for speed; keep this table in view when comparing with the Q4_K_M
baseline. PPL contract: `llama-perplexity -c 512 -b 512 -ub 512 --chunks 512
-ngl 999 -dev ROCm1,ROCm0 -sm layer -ts 1,1 --flash-attn on --no-warmup
--no-mmap` on the repo corpus (~240k tokens).

| Model / format | bpw | Size | PPL (512 chunks) | Δ vs Q4_K_M |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B-Q4_K_M | 5.01 | 17.11 GiB | **6.7802 ± 0.05045** | — (baseline) |
| Qwen3.8-27B-MXFP4-requant (Q4_K->MXFP4) | 4.25 | 13.85 GiB | 7.1937 ± 0.05471 | **+6.10%** |
| Qwen3.8-27B-MXFP4-native (BF16->MXFP4) | 4.25 | 13.85 GiB | 7.1391 ± 0.05414 | **+5.29%** |
| Qwen3.8-27B-MXFP4-hybrid-attnQ6 | 4.85 | 15.75 GiB | **6.9925 ± 0.05375** | **+3.13%** |
| Qwen3.8-27B-NVFP4-native | 4.50 | 14.67 GiB | **6.9840 ± 0.05201** | **+3.01%** |

Reading the trade-off:
- **Q4_K_M** stays the production quality baseline (best PPL, 5.01 bpw).
- **MXFP4-native / hybrid** are speed-first: decode +3-5% (W20/W24) and
  prefill +17-21% (W26) at +3.1-5.3% PPL.
- **NVFP4-native** has the best quality of the FP4 family (+3.01% PPL,
  4.50 bpw) but its prefill is ~4x slower — not usable for prompt-heavy lanes.
- imatrix for MXFP4/NVFP4 is not implemented (`quantize_mxfp4` ignores
  `quant_weights` in this fork and upstream), so these are the honest format
  limits.

## Change log (recent, affecting the tables above)

- 2026-09-23 (Windows re-run): all 15 Linux L1-L3 rows repeated on Windows 11
  with ROCm/HIP 7.2 and Vulkan (`7c49e6212`, `build-rocm72` +
  `build-vulkan-gcc16`), 32 runs, r1. Q4_K_M spec-none and hybrid at parity
  with Linux (±3%); MXFP4 prompt 11-13% lower on Windows ROCm; NVFP4-native
  collapses on Windows ROCm (79 vs 489 prompt tok/s) but runs normally on
  Windows Vulkan; Windows MTP acceptance 47-60% vs 52-78% on Linux. Artifacts
  `build_logs/bench/win-*`.
- 2026-09-09 (W20-W26): MXFP4 decode geometry (`nwarps=8`), MXFP4 prefill MMQ
  routing (+17-21%), MTP acceptance profile (negative for p_min/n_max/Q6
  draft), native BF16->MXFP4/NVFP4 quality (PPL table above).
- 2026-09-09 (W28): Linux L3 (98K) format sweep - MXFP4-requant keeps
  +14.7% prefill / +13.3% aggregate vs Q4_K_M; MTP acceptance drops to
  52-64% at 98K; NVFP4-native not usable; hybrid neutral. Clean `r1`
  records; Minecraft-loaded `*-r0-mc` archived separately.
- Older benchmarks were removed 2026-09-09 pending Windows re-runs. History:
  [BENCHMARKS.md](BENCHMARKS.md), [Q4_K_M_RESULTS.md](Q4_K_M_RESULTS.md),
  [docs/research/RESULTS_LOG.md](docs/research/RESULTS_LOG.md),
  [docs/research/rdna4-architecture/](docs/research/rdna4-architecture/).

Archived benchmark history (removed from this file on 2026-09-09 pending
Windows re-runs) is preserved in
[BENCHMARKS.md](BENCHMARKS.md), [Q4_K_M_RESULTS.md](Q4_K_M_RESULTS.md) and the
canonical [build_logs/agent-workload/BENCH_RUNS.csv](build_logs/agent-workload/BENCH_RUNS.csv).
