# D144 selective upstream sync, 2026-11-28

Stock checkout `4e97ac86e` (August 28) is 2,174 commits behind fetched upstream
`115deee8ecfbbacb1ab8a6137b62aac1f2f0724d` (November 28). Local D143 is based
on `e648079e8` (September 26), with pending Windows FP8 work through October.

## Outcome

D144 contains thirteen selective upstream ports. The final six cover Vulkan
Flash Attention tile bounds, large-tile split-K, strided matmul inputs, graph
view dependencies and first-device initialization, plus HIP indexed matmul
for odd reduction widths. Each of these six has a model comparison and
targeted correctness evidence on both RX 9070 XT cards.

The historical 49K runs start partway through D144. Those Vulkan f8
runs precede the [Flash Attention preconversion correction](#vulkan-flash-attention-kv-preconversion)
and describe the earlier implementation. Keep the Vulkan graph dependency
fix for the stale read reproduced on both cards. The large-tile split-K
heuristic was removed after it repeatedly produced a false missing-context
answer and slowed L2 generation.

[Final comparison](#final-comparison-with-matched-toolchains) ·
[KV preconversion correction](#vulkan-flash-attention-kv-preconversion) ·
[Historical measurements](#cumulative-49k-measurements) ·
[Answer quality](#answer-quality-on-the-final-vulkan-build) ·
[Split-K investigation](#large-tile-split-k-investigation) ·
[Accumulator precision](#accumulator-precision-and-large-tile-split-k) ·
[FFN CPU reference](#cpu-reference-for-the-first-ffn-down-projection) ·
[Large-tile split-K decision](#large-tile-split-k-decision) ·
[Tiled concat measurements](#tiled-concat-on-the-final-vulkan-build) ·
[Follow-up priorities](#follow-up-priorities) ·
[Candidate decisions](#candidate-decisions-for-the-november-28-snapshot)

## Cumulative 49K measurements

All comparisons below use Qwen3.8-27B-UD-Q4_K_M on two RX 9070 XT cards,
49,152 tokens of allocated context, 30,609 prompt tokens, 256 generated
tokens, f8 KV, MTP n3, and batch/ubatch 8192/1024. Aggregate is generated
tokens per second including prompt evaluation.

| Comparison | Prefill tok/s | Decode tok/s | Aggregate tok/s |
| --- | ---: | ---: | ---: |
| Vulkan, early small-N control to final defaults, two runs per endpoint | 1737.99 → 1729.23 (−0.50%) | 39.70 → 38.12 (−3.98%) | 10.6388 → 10.4839 (−1.46%) |
| Vulkan, pre-stride control to final defaults, two runs per endpoint | 1721.06 → 1729.23 (+0.47%) | 38.87 → 38.12 (−1.95%) | 10.5043 → 10.4839 (−0.19%) |
| ROCm 10.2, first D144 MTP measurement to final HIP build, one run per endpoint | 1488.68 → 1499.87 (+0.75%) | 33.44 → 33.04 (−1.20%) | 9.0726 → 9.0922 (+0.22%) |

The earliest Vulkan control disables the new small-N heuristic on a build
that already has the first batch. The later Vulkan control also includes
the subsequent Flash Attention and scratch fixes. Both experimental
Vulkan flags were off at the measured default endpoint. The first ROCm
endpoint already includes the Flash Attention and BF16 ports, and its
pair consists of single runs. Vulkan MTP acceptance went from 172/246 to
170/255, while ROCm stayed at 166/264. These snapshots show roughly flat
aggregate throughput over the measured part of D144. The older November
`post-vk-mtp` and `post-rocm102-mtp-clean` L2 rows came from multi-level
servers with 98,304 tokens of allocated context, as recorded in their
server logs. A full-series speed claim needs a matched pre-D144 control
with the same toolchain and actual 49K allocation.

In the historical Vulkan runs, tiled concat improved aggregate throughput
by 5.51% on L0 and 2.25% on L2, with identical response fingerprints and
MTP acceptance within each level.
[Final-build tiled concat A/B](#tiled-concat-on-the-final-vulkan-build)

The earlier large-tile split-K speedup changed the output and MTP
acceptance. The final-build replay and dispatch trace document its
effect on the 256-token MTP prefill tail.
[Split-K investigation](#large-tile-split-k-investigation)

Sources are `d144-vk-f8-l2-control-{1,2}`, `d144-large-split-control-{1,2}`,
`d144-vk-init-port-{1,2}`, `d144-rocm-f8-l2-mtp` and
`d144-hip-mat-id-port` under `build_logs/bench/`. Use the completed
`d144-vk-f8-l2-control-1` run at 18:39:20 UTC.

## First batch

| Upstream | Local adaptation |
| --- | --- |
| [#30103](https://github.com/ggml-org/llama.cpp/pull/30103) | HIP Flash Attention MMA synchronizes shared tile reuse when the combine width differs from half the Q/K head width. |
| [#30885](https://github.com/ggml-org/llama.cpp/pull/30885) | HIP BF16 WMMA passes packed 16-bit operands using the builtin's expected vector type on gfx11/gfx12. |
| [#32725](https://github.com/ggml-org/llama.cpp/pull/32725) | Vulkan synchronous buffer fill stages unaligned endpoints and uses the transfer queue for the aligned interior. |

## Second batch

- [#30146](https://github.com/ggml-org/llama.cpp/pull/30146) adds small-N split-K
  to the Vulkan matmul path for the local RDNA3/RDNA4 class. The port keeps the
  existing MMVQ routing and Q3_K/Q4_K overrides, caps split-K at eight and removes
  empty final splits after 256-element alignment.
- [#30572](https://github.com/ggml-org/llama.cpp/pull/30572) lets HIP Flash Attention
  skip per-element bounds checks for the last complete KV tile. Partial tiles
  still take the checked path.
- [#31587](https://github.com/ggml-org/llama.cpp/pull/31587) overlaps with the
  local automatic large-coopmat policy, which classifies the RX 9070 XT with
  RDNA3 and selects the tuned `wn32` variant. Keep the local policy for this
  hardware.
- [#28102](https://github.com/ggml-org/llama.cpp/pull/28102) tunes the general
  MMA F16 path. The local f8 KV dispatcher returns from its own WMMA or
  portable tile branch before that decision. An isolated port for non-f8 KV
  would need matching host dispatch, GQA packing, device guards and launch
  tuning.

## Initial performance review

The [candidate decisions](#candidate-decisions-for-the-november-28-snapshot)
record the final status of this queue.

| Priority | Upstream | Local fit |
| --- | --- | --- |
| 1 | [#28102](https://github.com/ggml-org/llama.cpp/pull/28102) gfx1201 Flash Attention | Compare dispatch and tuning against local rocWMMA and f8 KV paths. Identify the selected kernel at head dimension 256 before measuring. |
| 1 | [#30146](https://github.com/ggml-org/llama.cpp/pull/30146) Vulkan small-N split-K | Ported and checked at the operator level. Measure coverage and throughput for MTP verify shapes in the model lane. |
| 2 | [#31323](https://github.com/ggml-org/llama.cpp/pull/31323) Vulkan prefill Flash Attention | Include the [Windows flip safeguard](https://github.com/ggml-org/llama.cpp/pull/32415) and [coopmat array workaround](https://github.com/ggml-org/llama.cpp/pull/32466). The flip path is disabled on the AMD proprietary driver. |
| 2 | [#29353](https://github.com/ggml-org/llama.cpp/pull/29353) HIP and [#30207](https://github.com/ggml-org/llama.cpp/pull/30207) Vulkan chunked GDN | At the fetched revision, the HIP launch gates cover RDNA3.5 and CDNA. RDNA4 would require a port. Vulkan CM1 needs BF16 cooperative matrices and maintenance1 per-element operations. Check both capabilities before adapting the Vulkan shader. [Replay](https://github.com/ggml-org/llama.cpp/pull/32721) changes how recurrent checkpoints work. |
| 2 | [#30591](https://github.com/ggml-org/llama.cpp/pull/30591) Vulkan tiled concat | F32 Qwen GDN path ported and measured. Available through `GGML_VK_CONCAT_TRANSPOSE=1`. See the third batch. |
| 3 | [#31927](https://github.com/ggml-org/llama.cpp/pull/31927) device-resident MTP hidden state | Compare ownership with local device handoff and D143 output policy. Review with [state save/restore](https://github.com/ggml-org/llama.cpp/pull/30141). |

The scan covered 161 commits touching Vulkan and 246 touching HIP or shared
CUDA sources. The counts can overlap. The production scope is the supported
backends, Qwen and BitNet. RDNA1/3.5, Vega and CDNA tuning is outside the current
gfx1201 performance lane.

- [#31804](https://github.com/ggml-org/llama.cpp/pull/31804) changes RDNA4 Vulkan
  MMVQ for Q3_K, Q5_K and IQ4_XS. Check tensor counts and decode dispatch before
  extrapolating results to Q4_K_M.
- [#31658](https://github.com/ggml-org/llama.cpp/pull/31658) makes Vulkan BAR
  allocations conditional on ReBAR support. Check both adapters independently
  and compare upstream behavior with the local host-visible VRAM controls.
- [#32434](https://github.com/ggml-org/llama.cpp/pull/32434) fixes recurrent
  server scheduling after the refactor in [#32154](https://github.com/ggml-org/llama.cpp/pull/32154).
  Review for equivalent local checkpoint bugs before importing slot scheduler
  infrastructure.

- Both RX 9070 XT cards expose KHR cooperative matrices on the current Windows
  driver. Prioritize CM1 when assessing Vulkan FA and GDN. CM2 improvements
  require a device that exposes that path.
- For the dense Qwen lane, the local f8 KV dispatch makes a separate routing
  decision before the general HIP WMMA tuning. Inspect both paths before
  treating #28102 as a fix for the f8 prefill gap.
- [#31025](https://github.com/ggml-org/llama.cpp/pull/31025) adds MRoPE to the HIP
  RoPE + SET_ROWS fusion. The local gate currently allows normal and NeoX
  modes. The upstream change targets Qwen workloads with MRoPE and F16/F32
  cache writes. Check route coverage before testing on the f8 KV lane.
- [#31838](https://github.com/ggml-org/llama.cpp/pull/31838) sets a fixed 32 MiB
  hipBLAS workspace per initialized handle/stream. Determine how often the
  production lane actually calls hipBLAS and measure the allocation tradeoff.
- [#30685](https://github.com/ggml-org/llama.cpp/pull/30685) changes scheduler
  semantics around asynchronous input copies. Review against local copy
  lifetime, single-copy scheduling, RPC and MTP before importing the API.

Compare performance on both RX 9070 XT cards under an unchanged lane contract.
The October binary comparison changed source and toolchain together and does
not isolate a clang regression.

## Measurement protocol

For each upstream port, record fresh correctness checks and a matched control
and candidate measurement. Keep the model, toolchain, GPU placement, context,
batch sizes, KV types, sampling and background load fixed. Record prefill and
decode throughput, MTP acceptance where applicable, and a numerical check or
comparison of generated output. Report throughput claims only for the scope
isolated by the comparison.

On Vulkan, `GGML_VK_MM_DISABLE_SMALL_N_SPLIT_K=1` restores the pre-port
heuristic while retaining ordinary split-K and the local quantization-specific
overrides. `GGML_VK_MM_DISABLE_SPLIT_K=1` disables all split-K and serves as a
separate diagnostic.

## Validation

- CPU, Vulkan and ROCm 10.2 requested build targets completed.
- ROCm `test-backend-ops` passed five cases per RX 9070 XT: BF16 MUL_MAT
  and four head-dimension-256 Flash Attention cases with Q8 or f8 KV.
  These checks compare results with CPU and do not establish dispatch
  coverage of the fixed LDS barrier or the BF16 WMMA builtin.
- Vulkan synchronous fill smoke passed on Vulkan0 and Vulkan1 with host-visible
  VRAM disabled. Seven byte ranges per card covered sub-word writes, aligned
  writes and a fill with an aligned middle. Each case checked the entire tensor.
- Second batch: rebuilt `llama-server` and `llama-bench` for ROCm 10.2 and
  Vulkan, `rpc-server` for Vulkan, and both operator test executables.
- Vulkan split-K: Q4_K × F32 at M/N/K 512/16/2304 and F16 × F32 at
  512/48/2304 passed against CPU on each RX 9070 XT. Both cards logged
  `split_k=5`. With `GGML_VK_MM_DISABLE_SPLIT_K=1`, both passed again at
  `split_k=1`. This session enumerated the discrete cards as Vulkan0 and
  Vulkan2, with the integrated adapter at Vulkan1.
- HIP tiled Flash Attention: two F16 KV cases per RX 9070 XT passed against
  CPU at head size 72, Q length 32, and KV lengths 113 and 512. The route trace
  reported `tile` for all four comparisons.

## Model measurements

Qwen3.8-27B-UD-Q4_K_M, L2 (49,152 context), 30,609 uncached prompt tokens,
256 generated tokens, batch/ubatch 8192/1024, equal layer split across both
RX 9070 XT cards and one slot. The server starts fresh for each arm, with the
same 512-token bench2 warmup request. Sampling uses the same seed, temperature
0.2 and top-p 0.9.

The initial diagnostic used the profile's Q8_0 KV with Vulkan MTP n3, two
runs per arm. With all split-K enabled, mean prefill/decode were
1745.56/37.85 tok/s and acceptance was 169/258 on each run. With all split-K
disabled, the means were 1747.90/34.77 tok/s and acceptance was 161/280 on
each run. This corresponds to -0.13% prefill and +8.87% decode when enabling
all split-K. The comparison covers the existing split-K policy together with
the small-N port. Artifacts: `d144-vk-l2-split-{on,off}-{1,2}` under
`build_logs/bench/`.

The matched Vulkan A/B used f8_e4m3 KV and MTP n3, holding the binary fixed.
Runs were ordered control, port, port, control. The control disabled only the
small-N heuristic.

| Arm | Prefill tok/s | Decode tok/s | MTP accepted |
| --- | ---: | ---: | ---: |
| Control 1 | 1740.69 | 40.61 | 172/246 |
| Port 1 | 1748.42 | 40.27 | 172/246 |
| Port 2 | 1745.13 | 38.90 | 172/246 |
| Control 2 | 1735.29 | 38.78 | 172/246 |
| Mean change | +0.51% | -0.29% | 0 pp |

Throughput differences were within repeat variation in this lane. All four
responses had the same SHA-256 over the returned answer and reasoning text
(`5fd60d3f97bdd0db2db233f3f8d4fca7967f3fa0e631c254afa69335c8087b16`).
This is a text comparison on one prompt. Artifacts:
`build_logs/bench/d144-vk-f8-l2-{control,port}-{1,2}--*/`.

The rebuilt Vulkan operator tests also verified the matched control on both
RX 9070 XT cards. The Q4_K and F16 shapes passed against CPU in both arms, with
`split_k=1` in control and `split_k=5` with the port. The global split-K
disable was unset. Logs: `build_logs/d144-small-n-{control,port}-Vulkan{0,1}.log`.

ROCm 10.2 f8_e4m3 KV, one fresh run per mode (profiling disabled):

| Spec | Prefill tok/s | Decode tok/s | MTP accepted |
| --- | ---: | ---: | ---: |
| none | 1548.16 | 21.88 | — |
| MTP n3 | 1488.68 | 33.44 | 166/264 (62.9%) |

These runs are a current baseline for the combined ROCm changes. Isolating
individual ports requires a matched pre-port build on the same toolchain.
Artifacts: `build_logs/bench/d144-rocm-f8-l2-{none,mtp}--*/`. Output
fingerprints captured by the bench2 wrapper are in
`build_logs/d144-output-hashes.txt`.

## Third batch — Vulkan tiled concat

[#30591](https://github.com/ggml-org/llama.cpp/pull/30591) tiles the transpose in
shared memory before writing the convolution input. The port covers the F32
single-sequence Qwen GDN shape with dim-0 concat, a transposed second input and
at least 32 columns from that input. The existing shader handles shorter and
batched shapes. The tiled path is opt-in via `GGML_VK_CONCAT_TRANSPOSE=1`.

Both RX 9070 XT cards passed 6/6 CPU-reference cases with the flag enabled.
The cases covered 31, 32, 33 and 1024 input columns, a strided first input
with partial row tiles, and a batched fallback. Pipeline creation traces
confirmed `concat_transpose_f32` on both cards.

Qwen3.8-27B-UD-Q4_K_M, Vulkan, L2, f8_e4m3 KV and MTP n3 used the model
measurement settings above. Both control runs preceded the rebuild. Both
candidate runs used the rebuilt binary with the tiled shader enabled.

| Run | Prefill tok/s | Decode tok/s | Aggregate tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| Control 1 | 1737.63 | 40.14 | 10.6694 | 172/246 |
| Control 2 | 1741.92 | 39.91 | 10.6728 | 172/246 |
| Port 1 | 1776.63 | 40.29 | 10.8552 | 172/246 |
| Port 2 | 1770.49 | 38.81 | 10.7183 | 172/246 |
| Mean change | +1.94% | −1.18% | +1.08% | 0 pp |

Both candidate runs improved prefill and aggregate throughput. Candidate
decode measurements straddled the control range. The SHA-256 of the returned
answer and reasoning text matched across all four runs. This comparison
covers one prompt and two runs per arm.
[Final-build tiled concat A/B](#tiled-concat-on-the-final-vulkan-build)

Artifacts are `build_logs/bench/d144-concat-{control,port}-{1,2}--*/`, the
`d144-concat-Vulkan{0,1}-ops.log` logs, and `d144-output-hashes.txt`. The CPU
and Vulkan build checks passed.

## Fourth batch — Vulkan scratch buffer reuse

[#29591](https://github.com/ggml-org/llama.cpp/pull/29591) invalidates the
cached matmul input when the Flash Attention mask prepass or the large
Softmax path overwrites `prealloc_y`. The local non-split attention path also
marks the buffer for synchronization after reading the mask. With split-K,
the existing barrier before reduction already covers that read.

Both RX 9070 XT cards passed three CPU-reference checks each: two Softmax
cases with 200,000 columns and one F16 Flash Attention case (head size 64,
Q length 75, KV length 1024). The trace reported `use_mask_opt=1` on both
devices. The [final validation](#final-comparison-with-matched-toolchains)
also reproduces a stale read after Softmax overwrites the staged matmul input.

The L2 model comparison used the settings above with f8_e4m3 KV, MTP n3
and the experimental tiled concat disabled. Both control runs preceded the
Vulkan rebuild. Model logs confirmed full placement on both RX 9070 XT cards.

| Run | Prefill tok/s | Decode tok/s | Aggregate tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| Control 1 | 1753.17 | 39.97 | 10.7278 | 172/246 |
| Control 2 | 1731.83 | 40.51 | 10.6694 | 172/246 |
| Port 1 | 1735.16 | 40.08 | 10.6541 | 172/246 |
| Port 2 | 1723.87 | 38.70 | 10.5042 | 172/246 |
| Mean change | −0.75% | −2.12% | −1.12% | 0 pp |

All four response fingerprints matched. The two later runs had lower mean
throughput, with overlap in the control and candidate prefill and decode
ranges. Two consecutive runs per arm leave the size and cause of any
performance cost unresolved. Keep the change for scratch-buffer correctness.

The [#31804](https://github.com/ggml-org/llama.cpp/pull/31804) MMVQ change
keeps the default row count for Q3_K, Q5_K and IQ4_XS on AMD's proprietary
RDNA4 driver. The fork already uses its default rows for Q3_K and Q5_K at
all batch sizes and has no IQ4_XS pipeline with Q8_1 activations. Skip this
port for the current Vulkan implementation.

Artifacts are `build_logs/bench/d144-scratch-{control,port}-{1,2}--*/`,
`build_logs/d144-scratch-Vulkan{0,1}-ops.log` and
`build_logs/d144-output-hashes.txt`. The Vulkan and CPU build checks passed.

## Fifth batch — Vulkan Flash Attention tile bounds

[#29988](https://github.com/ggml-org/llama.cpp/pull/29988) limits packed
query writes to valid rows of the shared-memory tile. Subgroup reductions
still run across all lanes. The port keeps the local Q8_0 and IQ4_NL path
that omits the row sum.

Both RX 9070 XT cards passed the Q8_0 and Q4_1 CPU comparisons. The forced
scalar route used head width 64, four tile rows and a 128-thread workgroup,
so 64 lanes were outside the tile. The initial control test selected zero
cases because KV length 96 was absent. The corrected candidate tests used
KV length 113 and ran two cases per card.

| Qwen3.8-27B Q4_K_M, Q8_0 KV, MTP n3 | Prefill tok/s | Decode tok/s | Aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| L1 direct scalar control | 1500.54 | 30.09 | 13.4454 | 73/160 |
| L1 direct scalar port | 1496.01 | 29.85 | 13.3750 | 73/160 |
| L2 control mean, coopmat disabled | 693.59 | 21.09 | 4.5493 | 134/363 |
| L2 port mean, coopmat disabled | 697.02 | 21.04 | 4.5650 | 134/363 |

Response fingerprints matched within each lane. The L1 used one run per
arm and disabled KV preconversion. The L2 used two runs per arm and kept
preconversion enabled. Keep the bounds fix for correctness. These model
measurements cover Vulkan Q8_0 diagnostic routes.

## Sixth batch — Vulkan large-tile split-K

[#30280](https://github.com/ggml-org/llama.cpp/pull/30280) uses three
K splits when a second wave would occupy at most one third of the shader
cores. The local RDNA3 classification also includes RDNA4. The existing
small-N branch and K alignment remained in effect. The experimental
build enabled the added rule with `GGML_VK_MM_LARGE_TILE_SPLIT_K=1`.

A 5120 × 64 × 2304 Q4_K matmul passed on both cards with one split in
the control and three splits with the flag. The Vulkan f8 L2/MTP n3
model comparison used a single binary in control/port/port/control order.

| Variant | Mean prefill tok/s | Mean decode tok/s | Mean aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Control | 1721.06 | 38.87 | 10.5043 | 172/246 (69.9%) |
| Port | 1725.20 | 41.58 | 10.7117 | 176/232 (75.9%) |

The measured changes were +0.24% prefill, +6.96% decode and +1.97%
aggregate. Both port runs generated the same response fingerprint and
differed from both control runs. The acceptance increase was 6.0 percentage
points on this prompt. The [final-build replay](#answer-quality-on-the-final-vulkan-build)
later reproduced a quality failure with the flag enabled. The [closure
comparison](#large-tile-split-k-decision) records the final decision.

Build, operator and benchmark artifacts use the prefixes
`d144-fa-bounds-` and `d144-large-split-` in `build_logs/`.

## Seventh batch — strided Vulkan matmul inputs

[#28956](https://github.com/ggml-org/llama.cpp/pull/28956) uses the
stored batch stride for direct reads from tensor views. Staged and
quantized copies retain their dense strides. The descriptor uses the
device-packed byte range, including the fork's Q6_K and Q3_K padding.

Each RX 9070 XT passed five CPU-reference cases. The cases cover regular
and indexed matmul, vector and matrix sizes, F32, F16 and packed Q6_K.
The model control uses the two large-tile split-K control runs, which
were built immediately before the stride port. Both comparison arms
have the large-tile flag disabled.

| Vulkan f8 L2/MTP n3 | Mean prefill tok/s | Mean decode tok/s | Mean aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Control | 1721.06 | 38.87 | 10.5043 | 172/246 |
| Port | 1721.91 | 38.80 | 10.5022 | 172/246 |

The four response fingerprints matched. The skews were +0.05% prefill,
−0.20% decode and −0.02% aggregate. Keep the stride fix for correctness.

## Eighth batch — HIP indexed matmul with odd reduction widths

[#32385](https://github.com/ggml-org/llama.cpp/pull/32385) limits the
direct MMVF route to even K. Both RX 9070 XT cards passed CPU comparisons
for rank-one expert weights and one or two tokens. The route trace
showed `fallback_sorted_rows` in all four cases.

| ROCm 10.2 f8 L2/MTP n3 | Prefill tok/s | Decode tok/s | Aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Control | 1493.26 | 31.66 | 8.9560 | 166/264 |
| Port | 1499.87 | 33.04 | 9.0922 | 166/264 |

The response fingerprints matched. This A/B used one run per arm
on the dense Qwen lane. The odd expert route was exercised by the
operator checks, so the dense-run +4.36% decode delta is descriptive.

## Ninth batch — Vulkan graph dependencies through tensor views

[#27812](https://github.com/ggml-org/llama.cpp/pull/27812) keeps
read-after-write and write-after-read dependencies between graph nodes
whose view tensors share backing storage. The direct dependency and
existing fusion rules still apply.

A targeted scheduler probe wrote 3.0 through one view and read through a
second view of the same buffer. The old optimizer returned the initial
0.0 on both cards. The updated optimizer and the optimization-disabled
reference both returned 3.0 on both cards. The exact before/after logs
are `d144-view-alias-check-previous-optimizer.log` and
`d144-view-alias-check-final.log`.

| Vulkan f8 L2/MTP n3 | Mean prefill tok/s | Mean decode tok/s | Mean aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Control | 1721.91 | 38.80 | 10.5022 | 172/246 (69.9%) |
| Port | 1728.18 | 38.41 | 10.5015 | 170/255 (66.7%) |

The response fingerprint changed and was reproducible within each arm.
MTP acceptance fell 3.25 percentage points on this prompt. Prefill
changed +0.36%, decode −1.01% and aggregate throughput −0.01%.

## Tenth batch — Vulkan first-device initialization

[#29766](https://github.com/ggml-org/llama.cpp/pull/29766) serializes
first device initialization and publishes a device after fence and
buffer-type setup. A probe issued four simultaneous buffer-type requests
across the two cards after registry discovery. Each card initialized once,
and its callers received the same buffer type.

| Vulkan f8 L2/MTP n3 | Mean prefill tok/s | Mean decode tok/s | Mean aggregate tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Control | 1728.18 | 38.41 | 10.5015 | 170/255 |
| Port | 1729.23 | 38.12 | 10.4839 | 170/255 |

The response fingerprints matched. Prefill changed +0.06%, decode
−0.76% and aggregate throughput −0.17%.

Builds and verification artifacts use the prefixes `d144-strided-`,
`d144-hip-mat-id-`, `d144-view-alias-` and `d144-vk-init-`.
The CPU, Vulkan and ROCm 10.2 build checks passed.

## Answer quality on the final Vulkan build

A four-way replay crossed the previous and corrected graph dependency
logic with large-tile split-K off and on. The control build substitutes
only the dependency block while retaining the final build's other ports.
The original L2 request used 30,609 prompt tokens, temperature 0.2,
top-p 0.9, seed 43, and a 256-token generation limit. All four variants
reached the limit.

| Graph dependencies | Large-tile split-K | Observed output | SHA-256 prefix |
| --- | --- | --- | --- |
| Previous | Off | Described the synthetic sections in reasoning only. | `5fd60d3f` |
| Previous | On | Described the repeated terms in reasoning only. | `e73c87ec` |
| Corrected | Off | Identified the synthetic context in reasoning only. | `b084dd0b` |
| Corrected | On | Claimed the request contained only `## RESPONSE` and asked for the missing context. The same final text appeared with and without short requests before L2. | `eb891281` |

The first three fingerprints reproduce the earlier D144 comparisons.
With thinking enabled and temperature 0, all four variants correctly
answered the short apple-count question (`18`) and Python question
(`10 2`). With thinking disabled, all four answered `17` for the apple
count. The Python result was `15 2` with the previous graph optimizer and
`15 3` with the corrected one, at both split-K settings. All four missed
the expected balance of `84` on the synthetic Atlas task of about 30.7K
tokens, including the old control. These tasks check specific failures
and leave overall model quality open.

With the corrected optimizer, the first L2 request after the bench2
warmup ran at **38.44 → 30.30 decode tok/s (−21.19%)** and
**10.4866 → 9.7283 aggregate tok/s (−7.23%)** when the large-tile flag was
enabled. MTP acceptance fell from 170/255 (66.7%) to 149/315 (47.3%).
This single pair reflects different output and acceptance, so it measures
the observed workload outcome rather than isolated kernel speed. The
earlier speedup is insufficient evidence for promotion.

The graph dependency fix passed a separate scheduler regression test.
The old optimizer read stale `0.0` via an alias on each card. The
corrected optimizer and the unoptimized reference both read the value
that the graph wrote, `3.0`.

[Full answer check and raw JSON](../../../build_logs/d144-answer-check/RESULTS.md)

## Large-tile split-K investigation

Upstream #30280 adds a dispatch rule to the existing matmul path. It
selects three K partitions when the number of workgroups exceeds the
active compute-unit count by at most one third. The local dispatcher
checks the small-N heuristic first. With that heuristic enabled, every
shape in the large-tile band at N ≤ 32 takes the small-N branch at both
flag settings. The one-slot MTP n3 verify batch has at most four token
rows. The separate MTP prefill tail, described below, uses larger
matmuls and changes the first token before speculative verification.
[Dispatcher](../../../ggml/src/ggml-vulkan/runtime/vk_dispatch.inc) ·
[MTP batching](../../../tools/server/server-context.cpp)

A CPU check compiled the local selector with synthetic device and
pipeline shapes. Across 179,712 combinations of M/N/K, tile sizes,
compute-unit counts and input types, the flag changed 2,364 decisions
from one K partition to three. No decision changed at N ≤ 32. The
256-aligned K segments covered the reduction range without empty
segments for all tested cases with multiple partitions. The GPU
operator logs cover one shape, Q4_K × F32 at M/N/K 5120/64/2304. It
passed against CPU on both cards with one and three partitions.
Additional coverage needs the actual model shapes and shaders.
[Vulkan0 test](../../../build_logs/d144-large-split-port-Vulkan0-ops.log) ·
[Vulkan1 test](../../../build_logs/d144-large-split-port-Vulkan1-ops.log)

### First token and dispatch trace on November 29

Four traced requests used the final binary, the original 30,609-token
L2 prefix, both RX 9070 XT cards, 49,152 allocated context, f8 KV,
temperature 0, and a 64-token limit. The request recorded pre-sampling
log probabilities. Trace timings are diagnostic.

| Speculative mode | Large-tile split-K | First token | Log p(The) | Log p(Let) | Output SHA-256 prefix |
| --- | --- | --- | ---: | ---: | --- |
| None | Off | `I` | −2.14282 | −3.96417 | `f6db5622` |
| None | On | `I` | −2.14282 | −3.96417 | `f6db5622` |
| MTP n3 | Off | `The` | −0.62409 | −1.18653 | `2fcf73de` |
| MTP n3 | On | `Let` | −1.06586 | −0.71858 | `9449b074` |

Without MTP, no matmul route changed and all 64 output tokens matched
between flag settings. With MTP, the large-tile rule switched 130
matmul dispatches from one partition to three during the separate
256-token prefill tail after 30,353 tokens. This covers five M/N/K
shapes and 13 shader-route combinations with FP16 accumulation. All
have M=5120 and N=255 or 256. K is 6144, 10240 or 17408. The first
token changes before MTP verification, so lower acceptance in the
previous 256-token replay is downstream of the prefill divergence.
[No MTP, off](../../../build_logs/d144-answer-check/probe-runs/d144-probe-split-off-none-1--20261129T070300932222Z-ebd72789876a4c61ac18d3ce993e19f1/l2-response.json) ·
[No MTP, on](../../../build_logs/d144-answer-check/probe-runs/d144-probe-split-on-none-1--20261129T070340029710Z-1958947a8d7547bf808ee7e4cfd55dd8/l2-response.json) ·
[MTP, off](../../../build_logs/d144-answer-check/probe-runs/d144-probe-split-off-mtp-1--20261129T070413979811Z-64bdaaa7ac6c430f906fbdde0b9f41ca/l2-response.json) ·
[MTP, on](../../../build_logs/d144-answer-check/probe-runs/d144-probe-split-on-mtp-1--20261129T070445932990Z-29136e37d59a4477be9bf78c1b884caa/l2-response.json)

The split route accumulates separate FP16 partials and reduces them in
FP32. The unsplit route accumulates over all of K. Changing the order
of operations can change rounding even with correct indices.

All 13 traced type and shape cases passed standalone CPU comparisons
on each card, at both split settings, with the test's normalized
mean-square error tolerance of 5e-4. The tests used generated inputs.
The trace confirmed split_k=1 for all cases in the control and
split_k=3 with the flag. The [layer trace](#how-the-ffn-difference-reaches-the-logits)
tracks how the numerical difference develops inside the full inference graph.
[Cases](../../../build_logs/d144-answer-check/split-k-model-ops.txt) ·
[Split-K off](../../../build_logs/d144-answer-check/split-k-model-ops-off.log) ·
[Split-K on](../../../build_logs/d144-answer-check/split-k-model-ops-on.log) ·
[Reduction shader](../../../ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_split_k_reduce.comp)

| L2 256-token decode | MTP draft accepted | Generated minus accepted draft tokens | Decode time | Time per generated minus accepted draft token |
| --- | --- | ---: | ---: | ---: |
| Early off, mean of two runs | 172/246 | 84 | 6,586.56 ms | 78.41 ms |
| Early on, mean of two runs | 176/232 | 80 | 6,156.88 ms | 76.96 ms |
| Final off | 170/255 | 86 | 6,659.07 ms | 77.43 ms |
| Final on | 149/315 | 107 | 8,449.77 ms | 78.97 ms |

Subtracting accepted draft tokens gives a proxy for the number of
generation steps. It includes ordinary sampling and omits some
retried or rolled-back work. On the final build, decode took 26.9%
longer, the proxy grew 24.4%, and time per proxy step grew 2.0%.
Most of the measured change tracks the drop in MTP acceptance.
Kernel latency requires phase timings or operator measurements.
The early speedup also coincided with higher MTP acceptance.
[Replay data](../../../build_logs/d144-answer-check/RESULTS.md)

The Atlas question failed in the control. The closure replay below uses
two questions with passing controls.

## Accumulator precision and large-tile split-K

The diagnostic server replaces only the Vulkan runtime object in a copy of
the existing build. It can request FP32 accumulation for the 13 traced
type and shape combinations with `M=5120`, `N=255/256`, and
`K=6144/10240/17408`. It keeps the normal precision on other matmuls.
The same diagnostic binary ran both modes with split-K off and on.
All four runs used the same 30,609-token prompt, MTP n3, 49,152
allocated context, f8 KV, two RX 9070 XT cards, and greedy sampling.

| Tail accumulation | Large-tile split-K | First token | Log p(The) − log p(Let) | 64-token response SHA-256 prefix |
| --- | --- | --- | ---: | --- |
| FP16 | Off | The | +0.56244 | `2fcf73de` |
| FP16 | On | Let | −0.34728 | `9449b074` |
| FP32 on the traced shapes | Off | The | +0.07916 | `2fcf73de` |
| FP32 on the traced shapes | On | Let | −0.58265 | `fd46f3d3` |

The diagnostic FP16 control reproduced the original first tokens and
response fingerprints. With scoped FP32 the 13 routes used the FP32
shader variants and the same 130 tail dispatches still switched from one
to three K partitions. The first-token change persists, so FP16
accumulation alone cannot explain it. This comparison leaves shared
scratch reuse, other graph effects, and reduction order open.

A separate global `GGML_VK_DISABLE_F16=1` run produced identical first-token
probabilities and 64-token responses with split-K off and on. With that
flag, the 130 target dispatches stayed unsplit in both arms because the
pipeline tiling changed. Use the scoped comparison to evaluate the
accumulation hypothesis.

With Vulkan graph reordering disabled using
`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1`, the final production binary reproduced
both FP16 rows in the table. First-token probabilities and response
fingerprints matched their respective arms, and the same 130 dispatches
switched. A separate A/B with `GGML_VK_DISABLE_FUSION=1` also reproduced
the same first-token probabilities, response fingerprints and dispatch
counts. The divergence persists with either graph optimization disabled
individually.

Run artifacts are `d144-probe-split-{off,on}-mtp-{32,33,34,35,36}--*` under
`build_logs/d144-answer-check/probe-runs/`. The numeric suffixes identify
global FP16 disabled, diagnostic default precision, scoped FP32,
Vulkan graph reordering disabled, and Vulkan operation fusion disabled.
[Diagnostic build script](../../../build_logs/d144-answer-check/build_tail_precision.py) ·
[Bench2 probe](../../../build_logs/d144-answer-check/probe.py)

### Split-K by projection group

A separate diagnostic binary restricted only the large-tile heuristic to
selected K dimensions at M=5120 and N=255/256. The unfiltered off/on control
reproduced the original dispatches, first-token scores, and output hashes.
Each run used the same 30,609-token prompt, 49,152 allocated context, two
RX 9070 XT GPUs, f8 KV, MTP n3, and 64 greedy output tokens.

| Additional split-K scope | Matmuls switched to three partitions | First token | log p(The) − log p(Let) | Output SHA-256 prefix |
| --- | ---: | --- | ---: | --- |
| Off | 0 | The | +0.56244 | `2fcf73de` |
| Unfiltered | 130 | Let | −0.34728 | `9449b074` |
| FFN down projections, K=17408 | 64 | Let | −0.04893 | `a54931a1` |
| Attention and MTP projections, K=6144/10240 | 66 | The | +0.26324 | `2d06ee87` |

The FFN down projections alone reversed the first-token ordering. The
other group also moved the logits toward `Let` and changed the 64-token
response. Its trace identifies 48 `ssm_out`, 17 `attn_output`, and one
`nextn.eh_proj` matmul. One already-split FFN down projection kept its
existing route in all four runs. The first affected FFN down projection
is compared with a CPU reference below.

The controls are `d144-probe-split-{off,on}-mtp-37--*` and the scoped
runs are `d144-probe-split-on-mtp-{38,39}--*`.
[Dispatch and logit verification](../../../build_logs/d144-answer-check/verify_split_scope.py)

### CPU reference for the first FFN down projection

Four dual-GPU replays used the 30,609-token L2 prompt and the
`K=17408` split scope. A scheduler callback recorded the weight,
input and output of `blk.0.ffn_down.weight` from the main prompt's
256-token MTP tail. The trace locates the capture after warmup. Within
each split off/on pair the quantized weights and input activations
matched byte for byte. The FP32 diagnostic also changes earlier
projections and therefore uses its own input and CPU reference.

The CPU reference dequantized IQ4_XS weights, applied the shader's
FP16 conversion to both operands and evaluated every output with FP64
dot products. The comparison covers 1,310,720 output values per arm.

| Accumulation | K partitions | NMSE vs CPU | Max abs error | First token | log p(The) − log p(Let) |
| --- | ---: | ---: | ---: | --- | ---: |
| FP16 | 1 | 1.956e-4 | 0.04072 | The | +0.56244 |
| FP16 | 3 | 1.491e-5 | 0.00878 | Let | −0.04893 |
| FP32 | 1 | 6.992e-10 | 0.00006143 | The | +0.07916 |
| FP32 | 3 | 8.021e-11 | 0.00001899 | Let | −0.16345 |

Three partitions reduced NMSE in the captured projection by **13.1×**
with FP16 accumulation and **8.7×** with FP32. The FP16 pair also
reproduced the response hashes from the scoped runs without the
callback. The first-token reversal persisted in the FP32 pair, even
as both outputs of the captured projection approached the CPU result.
On this input, the first affected projection becomes more accurate
and the response still changes. A projection-level error threshold
alone cannot validate this model route.

These runs used synchronization and tensor readback for diagnosis.
The run IDs have suffixes `42` (FP16) and `43` (FP32). The reference
script also reports errors relative to the original FP32 operands.
[CPU comparison log](../../../build_logs/d144-answer-check/compare-ffn-capture-2.log) ·
[Reference script](../../../build_logs/d144-answer-check/compare_ffn_capture.py) ·
[Diagnostic build script](../../../build_logs/d144-answer-check/build_capture_ffn.py)

### How the FFN difference reaches the logits

With FP32 accumulation on the traced shapes and the extra heuristic
restricted to the 64 FFN down projections, two further replays sampled
the first, middle and last rows of the 256-token prefill tail. Readbacks
covered the attention residual, FFN output and full layer output in
each of 64 transformer layers. Both arms reproduced the response
fingerprints, dispatch counts, and first-token log-probability margins
from the FP32 CPU-reference pair.

| Captured tensor | Last-row relative L2 difference |
| --- | ---: |
| Attention residual, layer 0 | 0 |
| FFN output, layer 0 | 1.68e-5 |
| Layer output, layer 0 | 1.60e-6 |
| Layer output, layer 15 | 2.01e-3 |
| Layer output, layer 31 | 2.51e-2 |
| Layer output, layer 47 | 1.94e-1 |
| Layer output, layer 63 | 1.83e-1 |

Relative L2 is the norm of the off/on difference divided by the norm
of the off vector. The selected attention residual rows matched before
the first changed FFN. The last-row difference grew to 18.35% at the
last layer. The first and middle rows finished at 0.45% and 1.26%.
The sampled trajectory shows how a small change to the first FFN was
followed by much larger differences through repeated layers. This
measurement combines propagation and fresh differences at later
split FFNs.
[Layer comparison](../../../build_logs/d144-answer-check/compare-split-layers.log) ·
[Layer comparison script](../../../build_logs/d144-answer-check/compare_split_layers.py)

## Large-tile split-K decision

The rebuilt `1e3bbe80c` Vulkan server ran off/on/on/off on two RX 9070 XT
cards with f8 KV, MTP n3, 49,152 allocated context, batch 8192 and
ubatch 1024. Each fresh server ran the bench2 warmup followed by L0,
L2 and two scored long-context questions. All requests had zero cached
prompt tokens. The performance comparison uses the standard bench2
requests with identical sampling settings and no tensor readback or
dispatch tracing.

| Request | Prefill tok/s off → on | Decode tok/s off → on | Aggregate tok/s off → on | Accepted draft tokens off → on |
| --- | ---: | ---: | ---: | ---: |
| L0, 3,995 prompt and 64 generated | 1489.60 → 1474.50 (−1.01%) | 30.89 → 31.63 (+2.41%) | 13.4629 → 13.5232 (+0.45%) | 35/83 → 35/81 |
| L2, 30,609 prompt and 256 generated | 1735.46 → 1730.63 (−0.28%) | 39.22 → 31.41 (−19.91%) | 10.5938 → 9.9088 (−6.47%) | 172/249 → 148/318 |

The L0 aggregate ranges overlap. On L2, both enabled runs produced the
same false missing-context answer and ran slower than both controls.
The L2 draft acceptance rate dropped from 69.1% to 46.5%. The number
of generated tokens minus accepted draft tokens increased from 84 to
108. Mean decode time increased from 6.53 to 8.15 s, while mean time
per unit of this proxy fell from 77.73 to 75.46 ms. This is consistent
with decode doing more verification work after the prefill changed the
output. The early D144 speed gain coincided with the opposite change
in acceptance. These full-response timings measure the combined effect
of decoding and draft verification.

Both settings returned the correct values for the scored requests.
They retrieved `vega-472` from an early record (30,610 prompt tokens)
and `41` from a record in the middle (30,608 prompt tokens) despite a
conflicting draft near the end. The false missing-context answer is
specific to the failing request in this replay.
[Repeat results](../../../build_logs/d144-answer-check/close-split-summary.log)

The final Vulkan build removes the large-tile branch. With the legacy
`GGML_VK_MM_LARGE_TILE_SPLIT_K=1` still set, the replay matched the
control's four response hashes, finish reasons, token counts and MTP
acceptance. L2 measured 1729.87 prefill, 40.31 decode and 10.65 aggregate
tok/s in that single replay, with 172/249 draft tokens accepted.
On each RX 9070 XT, all 13 affected matmul cases passed against CPU
with `split_k=1`. The two small-N cases passed with `split_k=5`.
[Build log](../../../build_logs/d144-answer-check/split-k-removed-build.log) ·
[Replay verification](../../../build_logs/d144-answer-check/split-k-removed-verify.log) ·
[Affected matmuls](../../../build_logs/d144-answer-check/split-k-removed-ops.log) ·
[Small-N matmuls](../../../build_logs/d144-answer-check/split-k-removed-small-n.log)

### Retiling the MTP tail with a single K partition

The ordered dispatch audit compared the archived off/on traces on two
RX 9070 XT cards using the same 30,609-token prompt. In two MTP pairs,
all 14,880 dense matmul selector calls before the final batch had
matching partition counts. In the final batch, 130 of the 504 traced
calls with N=255/256 switched from one to three K partitions. All 130
had M=5120 and K=6144, 10240 or 17408. Without MTP, all 14,790 traced
selector calls matched, including the final batch and decode. A
large-tile gate at N≥512 would therefore add no splits in these traces.
The upstream pp512 results cover different model and shape mixes.
[Dispatch audit](../../../build_logs/d144-answer-check/audit-large-tile-scope.log) ·
[Audit script](../../../build_logs/d144-answer-check/audit_large_tile_scope.py) ·
[Upstream results](https://github.com/ggml-org/llama.cpp/pull/30280)

The diagnostic Vulkan binary tests the existing aligned 64×64
pipeline in place of the aligned 128×128 pipeline for those shapes on
64-CU RDNA devices. It switches only direct quantized-weight by F32
routes that start with one K partition and have a supported aligned
medium pipeline. The 128×128 grid has 80 output workgroups for
N=255/256. The 64×64 grid has 320, a multiple of 64, and still runs
the full K within each workgroup. The grid counts omit residency and
memory effects. Both throughput and numerical equivalence require
validation because the medium shader changes subgroup work assignment.
Earlier global `bn64` tuning regressed on this fork. This comparison
leaves the full-sized prefill routes on the current large tile.
[Earlier global tile sweep](D093_VULKAN_Q4KM_AMD_WN32_RECOVERY.md) ·
[Diagnostic source generator](../../../build_logs/d144-answer-check/build_tail_precision.py) ·
[Successful build](../../../build_logs/d144-answer-check/retile-tail-build.log)

The diagnostic variant is opt-in via `GGML_VK_D144_RETILE_TAIL` in the
separate binary. Both traced runs and all four uninstrumented runs used
two RX 9070 XT cards with `-dev Vulkan1,Vulkan0 -sm layer -ts 45,55`.
The second device in this order, Vulkan0, held 8822.43 MiB of model
buffers. Vulkan1 held 6889.91 MiB. The replay used Qwen3.8-27B-UD-Q4_K_M,
49,152 allocated context, batch/ubatch 8192/1024, f8 KV, MTP n3, and no
cached prompt tokens. The off/on/on/off series used the same binary.

| Request | Prefill tok/s off → on | Decode tok/s off → on | Aggregate tok/s off → on |
| --- | ---: | ---: | ---: |
| L0, 3,995 prompt and 64 generated | 1419.74 → 1433.98 (+1.00%) | 30.89 → 31.27 (+1.23%) | 13.0993 → 13.2431 (+1.10%) |
| L2, 30,609 prompt and 256 generated | 1707.62 → 1737.44 (+1.75%) | 39.30 → 39.29 (−0.01%) | 10.4750 → 10.6082 (+1.27%) |

Both enabled L2 runs exceeded both controls in prefill and aggregate
throughput. L0 prefill ranges overlapped. The traced L2 pair confirmed
13 of 14 distinct routes switched to the medium pipeline. The counts
stayed at 130 single-K calls and one existing three-partition call.
The first-token log-probability record and the 64-token response
matched exactly. The uninstrumented replies also matched by hash
in all four runs across both benchmark requests and both scored
questions. MTP acceptance was 35/83 at L0 and 172/249 at L2 in
every run. Both fact-retrieval questions passed each time.

The scoped tile change recovered a repeatable prefill gain on this L2
request and preserved the tested responses. The L1/L3 replay below
checks whether the gain transfers to other prompt lengths and placement.
[45:55 throughput summary](../../../build_logs/d144-answer-check/retile-ts45-55-summary.log) ·
[45:55 verification](../../../build_logs/d144-answer-check/retile-ts45-55-verify.log) ·
[Verification script](../../../build_logs/d144-answer-check/verify_retile_45_55.py)
[Route probe](../../../build_logs/d144-answer-check/probe.py) ·
[Performance and quality replay](../../../build_logs/d144-answer-check/close_split_k.py)

### Device placement at 98,304 allocated context

In `-sm layer` mode, `-ts` follows the order in `-dev`. With
`-dev Vulkan1,Vulkan0`, changing `-ts 45,55` to `-ts 40,60`
shifted more layers and KV cache onto Vulkan0, the card that already
held more buffers. We kept the GPU order and used `-ts 60,40` to move
load onto Vulkan1. The two 98,304-context runs at 45:55 and 40:60
stopped during L3 prefill and left no complete throughput result.

| `-ts` | Vulkan1 model + base KV (MiB) | Vulkan0 model + base KV (MiB) |
| --- | ---: | ---: |
| `45,55` | 8,809.91 | 12,278.43 |
| `40,60` | 7,805.81 | 13,282.53 |
| `60,40` | 12,066.03 | 9,022.31 |

These sums come from the model and target KV buffer lines in the L1/L3
server logs. All three configurations also allocated 384 MiB for the
draft KV cache on Vulkan0. Compute buffers and other GPU processes
are outside these sums. The four completed `60,40` runs reported
5,660 MiB free on Vulkan0 and 2,590 MiB on Vulkan1 at shutdown.

With `60,40`, all four off/on/on/off runs completed both levels on
the same binary, with f8 KV, MTP n3 and 98,304 allocated context.

| Request | Prefill tok/s off → on | Decode tok/s off → on | Aggregate tok/s off → on |
| --- | ---: | ---: | ---: |
| L1, 7,901 prompt and 128 generated | 1543.31 → 1525.55 (−1.15%) | 39.64 → 39.55 (−0.23%) | 15.3286 → 15.2076 (−0.79%) |
| L3, 64,287 prompt and 256 generated | 1278.55 → 1274.62 (−0.31%) | 32.72 → 32.60 (−0.37%) | 4.4057 → 4.3918 (−0.32%) |

Response hashes and MTP acceptance matched in all four runs at both
levels (83/129 at L1 and 159/286 at L3). Both long-context extraction
questions passed in every run. The results support keeping the 64×64
route in the diagnostic binary: its L2 gain has no corresponding
gain in this L1/L3 series, which also used a different split and
allocated context. The original large-tile split-K heuristic remains
removed.
[60:40 throughput summary](../../../build_logs/d144-answer-check/retile-ts60-40-l1-3-summary.log) ·
[60:40 verification](../../../build_logs/d144-answer-check/retile-ts60-40-l1-3-verify.log)

## Tiled concat on the final Vulkan build

The same binary ran in off/on/on/off order with large-tile split-K off.
Each fresh server ran L0 followed by L2, with the bench2 warmup, 49,152
allocated context, dual RX 9070 XT, f8 KV, and MTP n3. Each prompt was
uncached. The table uses means from two server starts per flag setting.

| Level (prompt / generated tokens) | Prefill tok/s | Decode tok/s | Aggregate tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| L0 (3,995 / 64) | 1487.80 → 1616.27 (+8.63%) | 30.97 → 31.49 (+1.68%) | 13.4682 → 14.2096 (+5.51%) | 35/83 |
| L2 (30,609 / 256) | 1737.50 → 1778.79 (+2.38%) | 39.46 → 40.21 (+1.89%) | 10.6204 → 10.8591 (+2.25%) | 172/249 |

Both enabled runs exceeded both control runs in prefill and aggregate
throughput at each level. Prompt and response hashes matched within each
level. Decode measurements were close. This establishes an isolated
gain for the tested profile. Batched and multimodal model workloads
remain outside this comparison.
[Control 1](../../../build_logs/d144-answer-check/probe-runs/d144-probe-concat-off-mtp-1--20261129T070519114212Z-6fe5fc82df8549f9b1126e61d9d327b8/metrics.csv) ·
[Enabled 1](../../../build_logs/d144-answer-check/probe-runs/d144-probe-concat-on-mtp-1--20261129T070559764558Z-f19de37c434745da9ec82d5d12c9df38/metrics.csv) ·
[Enabled 2](../../../build_logs/d144-answer-check/probe-runs/d144-probe-concat-on-mtp-2--20261129T070639386432Z-a6b1e215c67a40d78bb412083387a125/metrics.csv) ·
[Control 2](../../../build_logs/d144-answer-check/probe-runs/d144-probe-concat-off-mtp-2--20261129T070719132929Z-1f4f64c7277f412598806b4abad09cb1/metrics.csv) ·
[Bench2 probe](../../../build_logs/d144-answer-check/probe.py)

### Additional context and speculation settings

One A/B pair per level used fresh servers with the same final binary and
two RX 9070 XT cards. L1 ran off/on without MTP at 16,384 context.
L3 ran on/off with MTP n3 at 98,304 context. Both used f8 KV.

| Level (prompt / generated tokens) | Prefill tok/s | Decode tok/s | Aggregate tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| L1 (7,901 / 128), no MTP | 1724.01 → 1758.83 (+2.02%) | 24.64 → 24.00 (−2.61%) | 13.0921 → 13.0278 (−0.49%) | — |
| L3 (64,287 / 256), MTP n3 | 1521.53 → 1546.20 (+1.62%) | 31.79 → 30.72 (−3.35%) | 5.0890 → 5.1292 (+0.79%) | 157/292 |

Prompt and response hashes matched within each pair. Prefill improved in
both pairs. The aggregate results are small and based on one run per arm.
The [SDK 1.4.363.1 repetitions](#tiled-concat-on-the-updated-sdk) below
supersede these one-pair results for the default decision. Artifacts are `d144-probe-concat-{off,on}-{none,mtp}-3--*` under
`build_logs/d144-answer-check/probe-runs/`.

## Follow-up priorities

| Priority | Candidate | Evidence and next comparison |
| --- | --- | --- |
| 1 | Vulkan tiled concat | Paired repeats on SDK 1.4.363.1 confirmed +1.38% aggregate on L1 and +1.56% on L3. Text and vision answers matched. Default on the tested Navi 48 route. |
| 2 | Chunked GDN | SDK 1.4.363.1 enables the Vulkan port. Both cards passed CPU comparisons. With corrected KV, aggregate throughput changed by −1.69% on L0 and −0.45% on L2. Keep this path opt-in. |

The default ports address Flash Attention synchronization and bounds,
BF16 WMMA operands, Vulkan buffer fill, scratch and view dependencies,
strided reads and initialization, and HIP odd-width indexed matmul.
Small-N split-K passed operator checks and was throughput-neutral in
the measured f8 scenario. The odd-width HIP fix passed targeted operator
tests. The dense benchmark exercised a different route. The observed
aggregate changes across the measured part of D144 were −1.46% for
Vulkan and +0.22% for ROCm relative to the earliest comparable 49K runs.

## Candidate decisions for the November 28 snapshot

| Candidate | Disposition and measured relevance |
| --- | --- |
| Vulkan small-N split-K | **Kept.** The isolated comparison was +0.51% prefill and −0.29% decode with matching response text and MTP acceptance. CPU-reference cases passed on both cards. [#30146](https://github.com/ggml-org/llama.cpp/pull/30146) |
| Vulkan tiled concat | **Default on Navi 48 with the AMD proprietary driver.** The SDK 1.4.363.1 repeats covered text and vision. Set `GGML_VK_CONCAT_TRANSPOSE=0` to disable. [#30591](https://github.com/ggml-org/llama.cpp/pull/30591) |
| Vulkan large-tile split-K | **Removed.** The repeated L2 comparison reproduced a false missing-context answer and −6.47% aggregate throughput. [Closure](#large-tile-split-k-decision) · [#30280](https://github.com/ggml-org/llama.cpp/pull/30280) |
| Vulkan large cooperative matmul tiles, MMVQ and ReBAR | **Covered or inapplicable.** The fork already selects its tuned large-tile policy and uses the requested Q3_K/Q5_K row counts. The IQ4_XS × Q8_1 pipeline is absent. Both cards have host-visible, coherent device-local memory and already use the applicable ReBAR allocation path. [#31587](https://github.com/ggml-org/llama.cpp/pull/31587) · [#31804](https://github.com/ggml-org/llama.cpp/pull/31804) · [#31658](https://github.com/ggml-org/llama.cpp/pull/31658) |
| Vulkan prefill Flash Attention | **Skipped for the current driver.** The follow-ups disable flipped attention and register-cached queries on AMD's proprietary driver. The upstream doubled row tile targets UMA and regressed on discrete RDNA4. [#31323](https://github.com/ggml-org/llama.cpp/pull/31323) · [#32415](https://github.com/ggml-org/llama.cpp/pull/32415) · [#32466](https://github.com/ggml-org/llama.cpp/pull/32466) |
| Vulkan and HIP chunked GDN | **Vulkan opt-in.** SDK 1.4.363.1 passes the shader feature test. Both GPUs pass the reference comparisons. The 49K MTP run slows down with the candidate enabled. The HIP upstream dispatch targets RDNA3.5 and CDNA. [#30207](https://github.com/ggml-org/llama.cpp/pull/30207) · [#29353](https://github.com/ggml-org/llama.cpp/pull/29353) |
| HIP gfx1201 Flash Attention | **Skipped for the measured paths.** f8 KV selects local WMMA or portable tile first. Q8_0 and F16 diagnostic runs also used local `wmma_f16` for D=256 prefill on both cards. The upstream MMA tuning would need a new competing dispatch route. [#28102](https://github.com/ggml-org/llama.cpp/pull/28102) |
| Device MTP and checkpoint restore | **Partly covered.** The single-sequence lane already uses device-resident row handoff. Checkpoint support still needs to restore the selected device row and position. The upstream serializer handles a host row. No additional throughput has been measured. [#31927](https://github.com/ggml-org/llama.cpp/pull/31927) · [#30141](https://github.com/ggml-org/llama.cpp/pull/30141) |
| HIP MRoPE | **Opt-in.** Both GPUs passed F16/F32 KV write comparisons. Four F16 image runs returned identical answers, with a 1.26% mean end-to-end gain. The control and candidate timing ranges overlapped. [#31025](https://github.com/ggml-org/llama.cpp/pull/31025) |
| HIP BLAS workspace | **Deferred.** The API is available, and the fork rebinds one handle per device to streams. The upstream 32 MiB allocation per initialized device/stream needs a local lifetime and VRAM check. Speed impact is unmeasured. [#31838](https://github.com/ggml-org/llama.cpp/pull/31838) |
| Scheduler and recurrent slots | **Deferred.** The fork has its own split-input copy and recurrent checkpoint behavior. The imports need a separate lifetime and checkpoint comparison against local MTP. [#30685](https://github.com/ggml-org/llama.cpp/pull/30685) · [#32434](https://github.com/ggml-org/llama.cpp/pull/32434) |

The scanned path histories contain 161 Vulkan changes, 246 HIP/shared
CUDA changes and 93 Qwen/MTP changes, with overlap across paths. Lists are
stored under `build_logs/d144-upstream-*.txt`. The device snapshot and the
failed GLSL feature test are in `build_logs/d144-vulkan-capabilities.log`
and `build_logs/d144-coopmat-maintenance1-glslc.log`. ROCm Q8_0 and F16
route traces are in the server logs under `build_logs/bench/d144-hip-fa-route-*--*/`.
Their L1 rows include trace logging and serve as route checks.

## Vulkan SDK 1.4.363.1 and chunked GDN

The Vulkan build uses `C:/VulkanSDK/1.4.363.1`. Its `glslc` accepts the
`GL_EXT_cooperative_matrix_maintenance1` feature test, and `spirv-val`
accepts the compiled upstream GDN shader for Vulkan 1.3. The 26.11.2 driver
advertises per-element cooperative matrix operations and BF16 cooperative
matrices on both RX 9070 XT. The FA workarounds in #32415 and #32466 concern
driver-side pipeline compilation and the driver stayed at 26.11.2.

The local GDN variant uses 32 value columns per workgroup and keeps the state
mirror in device scratch memory to fit the 32 KiB shared-memory limit.
`GGML_VK_GDN_CHUNKED=1` enables it on the supported BF16 16×16×16 route for
128-element GDN heads with scalar gates and at least 64 tokens. The recurrent
path handles per-token snapshots and shorter requests.

Both GPUs passed 21/21 GDN tests with the flag off and on. New 64-, 79-, and
256-token cases cover complete chunks, a partial tail, repeated heads,
permuted tensors and two sequences. The trace shows the new pipeline executing
on Vulkan0 and Vulkan1. The initial 256-token fixture overflowed with
unrestricted random keys and gates even in the control. The final fixture uses
normalized-scale keys, decaying gates and beta in [0, 1].

Four fresh servers ran control, candidate, candidate, control. All used
Qwen3.8-27B-UD-Q4_K_M, 49,152 allocated context, f8 KV, MTP n3, and
`-dev Vulkan1,Vulkan0 -sm layer -ts 60,40`. Values are means over two
independent servers per arm.

| Prompt tokens | Prefill tok/s | Decode tok/s | End-to-end tok/s | MTP accepted |
| ---: | ---: | ---: | ---: | ---: |
| 3,995 | 1,374.00 → 1,436.71 (+4.56%) | 31.97 → 33.51 (+4.82%) | 13.015 → 13.644 (+4.83%) | 35/83 → 36/80 |
| 30,609 | 1,487.70 → 1,445.03 (−2.87%) | 39.87 → 34.56 (−13.33%) | 9.481 → 8.954 (−5.56%) | 172/249 → 157/291 |

The generated repository summaries changed reproducibly at both lengths. The
two long-context retrieval questions returned `vega-472` and `41` in all
four runs with identical text. For L0, the two candidate end-to-end results
exceeded the fastest control by less than 2%. The larger repeatable effect
was the long-context slowdown. The final default keeps chunked GDN disabled.

Artifacts are in `build_logs/d144-answer-check/sdk363-runs/`.
Reference comparisons and pipeline traces are in
`build_logs/d144-sdk363-gdn-stable-{off,on}.log`.

## ROCm M-RoPE and interleaved M-RoPE with SET_ROWS

The port of #31025 lets the HIP M-RoPE kernel write the rotated keys directly
into F16 or F32 KV rows. Enable it with `GGML_ROCM_FUSE_MROPE_SET_ROWS=1`.
Both RX 9070 XT passed 52/52 `ROPE_SET_ROWS` cases with the flag off and on.
New cases cover both M-RoPE modes with partially rotated heads and F16/F32
destinations.

Four fresh servers processed the same 4,360-token vision request with the
Qwen3.8-27B UD Q4_K_M model and `mmproj-F16.gguf`. The runs used F16 KV,
8,192 context, no MTP and `-dev ROCm1,ROCm0 -sm layer -ts 1,1`. All returned
`blue` byte-for-byte. Mean prefill was 1,264.44 → 1,280.57 tok/s (+1.28%).
Mean request time was 3,494.80 → 3,450.51 ms (−1.27%). Decode consisted of
two tokens in each run. The fastest control prefill was within 0.2% of the
fastest candidate. Keep the fusion opt-in.

The logs are `build_logs/d144-sdk363-mrope-vision-*.log` and
`build_logs/d144-mrope-rocm102-{off,on}-ops.log`.

## Tiled concat on the updated SDK

The repeat series used four fresh servers in off/on/on/off order at each
context size, with `-dev Vulkan1,Vulkan0 -sm layer -ts 60,40`. Both text
workloads used f8 KV. L1 allocated 16,384 context without MTP. L3 allocated
98,304 context with MTP n3.

| Prompt tokens | Prefill tok/s | Decode tok/s | End-to-end tok/s | MTP accepted |
| ---: | ---: | ---: | ---: | ---: |
| 7,901 | 1,443.35 → 1,484.29 (+2.84%) | 23.28 → 23.28 (−0.02%) | 11.665 → 11.827 (+1.38%) | — |
| 64,287 | 1,270.29 → 1,295.52 (+1.99%) | 31.90 → 31.57 (−1.05%) | 4.366 → 4.434 (+1.56%) | 157/292 in all runs |

Both candidate runs beat both controls on prefill and end-to-end at each
length. Response fingerprints matched across all four runs per length.
The F16 KV vision series at 8,192 context returned identical `blue` answers.
A slow first control at 904 tok/s makes the vision mean sensitive to startup.
The candidate prefill results of 1,297 and 1,322 tok/s exceeded the faster
control at 1,287 tok/s by 0.8–2.7%.

The default uses tiled concat on the AMD proprietary driver with Navi 48
PCI ID 0x7550 and the required 32×32 workgroup limits. The existing F32,
shape and stride checks apply on every call. Set `GGML_VK_CONCAT_TRANSPOSE=0`
to disable it or `GGML_VK_CONCAT_TRANSPOSE=1` to test other compatible devices.
Raw data is in `build_logs/d144-answer-check/sdk363-runs/` with
`d144-sdk363-concat-*` names.

## Remaining upstream dependencies

The fork already uses device-resident hidden-state handoff for single-sequence
MTP. The #30141 serializer saves the upstream host `pending_h` row.
The fork's device handoff keeps the selected carryover in row zero of the
NextN staging buffer and tracks its token position separately. The server
restores target and draft context data on prompt checkpoint reuse. A local
serializer needs to snapshot the selected row and its position before the
staging buffer is overwritten. Speculative rollback is a separate path
that replays the accepted draft after restoring the context snapshots.

The #30685 input-copy change spans scheduler and backend interfaces. The
local split-input and NextN paths already have their own asynchronous
lifetimes and synchronization rules. The #32434 slot change depends on the
upstream slot scheduler. The newer #30139 in-place recurrent state read
requires overlap checks for local GDN snapshots and MTP rollback. These
changes remain unported pending dedicated restore and lifetime tests.
The #31838 workspace assumes a BLAS handle and workspace per stream. The
local ROCm backend rebinds one handle per device and needs a separate VRAM
and lifetime measurement before adopting that allocation policy.

## Vulkan Flash Attention KV preconversion

The expanded CPU comparison failed all six Q8_0 cases with 64-element heads,
1024 KV tokens and 75 queries on each RX 9070 XT. The reported errors
exceeded the 0.0005 threshold by orders of magnitude. Disabling the
preconversion passed 6/6 on each card. Forcing scalar attention or disabling
attention split-K still failed on both GPUs.

The staging code passed workgroup counts to a launcher that expects element
counts and divides internally by 4096 for these pipelines. Q8_0 and f8
therefore left much of the scratch buffer unwritten. The same dispatch
error was present in the F32-to-F16 mask conversion used by experimental
native f8. Git history traces the KV dispatch to `5aeb5ea5de` from
August 19.

The fixed launch passes element counts and converts the physical spans
of K and V. It scales their existing byte strides to the FP16 representation,
preserving padding and token/head permutations. The f8 scaled-K shader
uses the physical token, head and batch strides for its scale lookup.
The standalone scaled-K check matched an explicitly scaled FP16 cache
exactly on both cards, for token-major one- and four-head layouts and a
head-major four-head layout.

After the fix, both GPUs passed 42/42 comparisons for the 64-element
shape and two f8 regression cases with padded KV, including permuted
heads and a two-stream test. Both passed 98/98 other Flash Attention
bounds cases selected by the validation suite. The opt-in Vulkan GDN,
default and disabled concat, scratch reuse, view alias, buffer fill,
and concurrent initialization checks passed on the rebuilt binary.
ROCm 10.2 and CPU targets also rebuilt successfully.

The original failure and three diagnostic variants are in
`build_logs/d144-sdk363-q8-fa-*.log`. The final validation logs use the
`build_logs/d144-sdk363-final-*.log` prefix. Earlier f8 performance data
in this report precedes the KV correction. The final aggregate comparison
uses the correction in both Vulkan binaries to isolate the D144 ports.

## Final comparison with matched toolchains

An isolated control worktree starts at `1e3bbe80c` and reverses the
`ggml` changes from `f0160952a`. This preserves the independent Windows
and WSL backend work from the checkpoint. The Flash Attention KV correction
is applied to both Vulkan binaries. Build profile, compiler, Vulkan SDK
and ROCm SDK match within each backend. The final defaults include tiled
concat on the tested Navi 48 route. Chunked GDN and fused M-RoPE are opt-in.

Each backend ran two fresh control and two fresh final servers in
control/final/final/control order. The workload used Qwen3.8-27B-UD-Q4_K_M,
49,152 allocated context, 30,609 prompt tokens, 256 generated tokens,
f8 KV, MTP n3 and batch/ubatch 8192/1024. Vulkan used
`-dev Vulkan1,Vulkan0 -sm layer -ts 60,40`. ROCm used
`-dev ROCm1,ROCm0 -sm layer -ts 1,1`. Each pair used the same prompt,
sampling parameters, cache policy and toolchain.

| Backend | Prefill tok/s | Decode tok/s | End-to-end tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| Vulkan SDK 1.4.363.1 | 1,473.30 → 1,517.03 (+2.97%) | 30.44 → 37.39 (+22.84%) | 8.769 → 9.473 (+8.03%) | 147/320 → 170/255 |
| ROCm 10.2 | 1,453.25 → 1,457.78 (+0.31%) | 33.25 → 32.51 (−2.22%) | 8.900 → 8.867 (−0.37%) | 166/264 in all runs |

Both drivers returned the correct values on both long-context questions in
the measured control/final pair. ROCm produced the same response across all
four runs. Vulkan reproduced separate response hashes for the two arms.
The increased MTP acceptance makes the Vulkan decode delta an end-to-end
result for this request and sampling configuration.

Metrics and response JSON are stored under
`build_logs/d144-answer-check/sdk363-runs/` with
`d144-sdk363-final-{vk,rocm}-l2-mtp-*` names.
The matmul → large Softmax → matmul probe reuses one transposed F32
right-hand input. The route trace confirms that both matmuls stage the
input in FP16. Both GPUs returned 72 for the first matmul. After the
scratch overwrite, the control returned 782 and the final backend
returned the expected 144 on each GPU. Logs are
`build_logs/d144-sdk363-{control,final}-strided-scratch-check.log`.

## Individual candidates after the KV fix

The second series interleaved two runs of each configuration, using the
same 49,152-context Vulkan workload and running L0 before L2 on each
fresh server. The final default serves as the common reference for concat
and GDN. The archived pre-fix binary also had tiled concat on by default.

| Change | Prompt tokens | Prefill change | Decode change | End-to-end change |
| --- | ---: | ---: | ---: | ---: |
| Tiled concat on | 3,995 | +3.05% | +0.34% | +1.96% |
| Tiled concat on | 30,609 | +2.39% | +1.30% | +2.11% |
| Chunked GDN on | 3,995 | −4.48% | +2.76% | −1.69% |
| Chunked GDN on | 30,609 | −2.54% | +6.33% | −0.45% |
| KV preconversion fixed | 3,995 | +5.90% | +9.05% | +7.31% |
| KV preconversion fixed | 30,609 | +0.65% | −6.36% | −1.11% |

Concat kept identical answers and acceptance of 37/73 at L0 and 169/258
at L2. GDN changed the generated summary at both lengths and answered both
long-context retrieval questions correctly. L2 acceptance was 169/258
with GDN off and 175/238 with GDN on. The final default leaves GDN off.

The preconversion correction changed the summary at both lengths. At L2
acceptance shifted from 172/249 before the correction to 169/258 after it.
The first uncorrected L0 run had slow warmup and prefill. Its second L0
run reached 1,486.80 prefill tok/s, so the prefill mean is sensitive to
startup. The CPU-reference correctness results determine this fix.

Source metrics and JSON are in `build_logs/d144-answer-check/sdk363-runs/`
under the `d144-sdk363-*-fixed-text-l02-mtp-*` names.

## Vulkan L1 to L3 before and after synchronization

This repeat series uses the D144 control and final Vulkan binaries from
the matched-toolchain comparison above, both with the Flash Attention KV
preconversion correction, Vulkan SDK 1.4.363.1 and the same compiler. The
control binary predates the final single-head scale-index adjustment.
The optional K scale path was disabled in all runs.

Both RX 9070 XT cards ran Qwen3.8-27B-UD-Q4_K_M with
`-dev Vulkan1,Vulkan0 -sm layer -ts 60,40`, f8 KV, batch/ubatch 8192/1024
and seed 42. Each run used a fresh server and a separate warmup request.
The measured request reused zero prompt tokens in every run. Each level
and MTP mode ran in control/final/final/control order. Table entries are
means of two runs per build. End-to-end TPS counts generated tokens over
the sum of prompt processing and decode time.

| Level | Context / prompt / output tokens | MTP | Prefill tok/s | Decode tok/s | End-to-end tok/s | MTP accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| L1 | 16,384 / 7,901 / 128 | Off | 1,454.04 → 1,497.33 (+2.98%) | 23.61 → 23.85 (+1.01%) | 11.791 → 12.025 (+1.99%) | — |
| L1 | 16,384 / 7,901 / 128 | n3 | 1,551.07 → 1,601.26 (+3.24%) | 32.43 → 34.56 (+6.55%) | 14.158 → 14.818 (+4.66%) | 72/164 → 75/154 |
| L2 | 49,152 / 30,609 / 256 | Off | 1,319.76 → 1,359.52 (+3.01%) | 20.79 → 20.90 (+0.53%) | 7.210 → 7.365 (+2.14%) | — |
| L2 | 49,152 / 30,609 / 256 | n3 | 1,481.71 → 1,512.63 (+2.09%) | 30.06 → 38.29 (+27.39%) | 8.775 → 9.509 (+8.37%) | 147/320 → 170/255 |
| L3 | 98,304 / 64,287 / 256 | Off | 1,140.23 → 1,164.06 (+2.09%) | 20.54 → 20.54 (−0.003%) | 3.718 → 3.782 (+1.70%) | — |
| L3 | 98,304 / 64,287 / 256 | n3 | 1,274.22 → 1,300.28 (+2.04%) | 28.45 → 33.86 (+18.99%) | 4.306 → 4.491 (+4.29%) | 150/312 → 167/260 |

Both final repeats were faster than both controls for prefill and
end-to-end throughput in all six scenarios, and for decode in every MTP
scenario. Decode ranges overlapped with MTP off. Responses differed
between binaries in all six scenarios and had identical hashes between
repeats of each binary. These fixed-length generation runs measure speed
and reproducibility. The earlier two long-context retrieval checks are
documented in the matched-toolchain comparison.

All 24 completed runs are under
`build_logs/d144-answer-check/sdk363-runs/d144-sdk363-final-l123-vk-*`.
`build_logs/d144-answer-check/sdk363_l123_verify.py` checks binary paths,
prompt hashes, device placement, context, cache reuse and timing records.
