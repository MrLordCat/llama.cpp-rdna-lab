# R172: ROCm decode kernels for Qwen4 (new lane)

## Status

| | |
| --- | --- |
| State | paused since 2026-12-18; the ROCm work moved to [R173](R173_rocm_feature_parity.md), V174 and [R176](R176_rocm_475k_context.md). Every R172 commit is on `origin/master` (pushed 2026-12-20, the last one `3c5d2f7d7`, K28) |
| Best result | Qwen4 Q4, two cards: ROCm ahead of Vulkan, L1 +11% prompt / +2.4% decode, L3 level / +2.9% (section 4aa, 2026-12-18); Qwen3.8 L1 decode 33.21 against Vulkan 32.71 (K28, section 4ac) |
| Open question | ROCm serializes all ~1780 dispatches per token at 1.0-1.3 us of front-end each, Vulkan 1440 of 2056 at 0.43 us (section 4n): how many can be merged |
| Next step | the K7 dispatch census and the merges listed under "Next"; on resume repeat the adjacent baseline of section 7 first |

First note under the naming rule of 2026-12-16 (`AGENTS.md`, "Research note names"):
`R` = ROCm/HIP. It opens a ROCm lane after four weeks in which only Vulkan moved.

## 1. Why this lane is open

Since 2026-12-01 the fork made 13 commits under `ggml/src/ggml-cuda`, the last
performance one on 2026-12-05 (D149/D151), against 35 Vulkan commits. The whole
2026-12-12...2026-12-15 wave is Vulkan-only:

| Mechanism | Vulkan | HIP |
| --- | --- | --- |
| Asynchronous upload of small host inputs (D165 H1) | yes | no |
| Cross-device split inputs without a host wait (D165 H2) | yes | no, the D149 spin handoff instead |
| Cheaper graph recording and command-buffer replay (D165 H4) | yes | no, HIP graphs are re-instantiated |
| `hc` scale/sigmoid fusion, GDN writes its state into the cache (D165 G1) | yes | partly: `dsv4_hc_post`, no state fusion |
| Indexer reads keys through GET_ROWS indices, mask read once (D165 G5) | yes | no |
| MTP verify batches on the decode mat-vec kernels (D165 M6) | yes | no |
| Keepalive window 50 -> 2000 ms (D168/D169) | yes | no, HIP keeps the 50 us thread of D145 |
| f32 matmul accumulators and the deterministic router (D170) | yes | the graph carries marks HIP ignores |

The numbers in [docs/RESULTS.md](../../RESULTS.md) for ROCm come from the
previous machine (Ryzen 7 7700, PCIe 5.0, ROCm 10.2, up to 2026-12-05). This
machine has never run a ROCm build, so "ROCm is behind Vulkan" is currently an
assumption, not a measurement.

Scope of this note: the decode kernels themselves (MMVQ, FA, the per-launch
cost). The ports in the table above are a separate lane and stay in
[DEFERRED.md](../../../DEFERRED.md) section 2 until that lane opens; this note
only records which of them a kernel measurement happens to need.

## 2. Lane contract

- Build `build-rocm102`, ROCm 10.2.0 from the AMD Python SDK (the user's rule:
  only the newest TheRock ROCm, which is 10.2.0 on
  `https://stable.repo.amd.com/rocm/whl-next/`; the nightly `gfx120X-all` index
  ends at `7.14.0a20260612`). Every number in this note is 10.2/clang 24, and
  only 10.2 numbers may be compared with each other: on the previous machine
  10.2 read prompts 18-26% slower than 7.2/clang 21, and that offset is a
  toolchain property, not a kernel one.
- Model: Qwen4-35B-A3B UD-Q4_K_M (`q4`), the control model Qwen3.8-27B
  UD-Q4_K_M (`qwen38`). Q6 only where a hypothesis is about Q6_K rows.
- Devices: both cards, `-dev ROCm1,ROCm0 -sm layer`, no
  `LLAMA_OUTPUT_DEVICE`. The user's rule of 2026-10-05 holds for kernel timing
  too: a single-GPU measurement does not stand for a dual-GPU one; a standalone
  kernel probe states its work partition and waits for both devices.
- KV `f8_e4m3`, `-b 8192 -ub 1024`, one sequence, 98K context, levels L1 (8K)
  and L3 (64K) through `build_logs/d165-decode/readme_run.ps1`.
- Speculation off for the kernel baseline; MTP and `ngram-v2` are measured
  after it, because their verify widths use other kernel shapes.
- At most two runs per configuration, A/B adjacent in one session, answers
  checked with `build_logs/d147-iq4xs/answers_generic.py`.

## 3. What is already known about these kernels

From the closed ROCm lanes, so the lane does not re-measure them:

- **The lane ceiling is bandwidth, not layout.** Decode reads 14.29 GB per token
  and the kernel classes reach 96-98% of their HBM bandwidth; the ceiling of
  pure kernel work was measured at about +20% decode (D138 summary).
- **But the launches are not free.** D147 left ~2366 kernels per token at about
  1.5 us of HIP overhead each, and small mat-vecs (m <= 1024) were 1.5-2 us
  slower than the same shapes on Vulkan.
- **MMVQ has a fixed cost per launch.** 63 us measured against 36 us of pure
  bandwidth for the same bytes, about 27 us of it independent of the bytes;
  the candidate is wave ramp-up at `grid=(1, pb, 24)` (D138).
- **FA is operand-bound, so fp8 does not pay.** On gfx1201 an fp8 MMA takes
  11.0 cycles against 20.9 for f16 (1.9x), but with LDS operand loads it is
  93.6 against 120.9 (1.23x) - the win is eaten by the operand path, not by the
  MMA (`scripts/research/d138_fp8_wmma_density.hip`).
- **Already in by default:** WMMA token x head GQA packing for 2-8 query tokens,
  multi-column Q4_K/Q5_K MMVQ dot sharing, warp-per-row MMVQ for short rows
  (`GGML_MMVQ_RDNA4_SHORT_ROWS=0` turns it off), radix TOP_K, the device
  keepalive of D145 (50 us), the spin handoff of D149, the sparse QSA FA WMMA
  kernel of D151.
- **Measurement traps:** `clock64` instrumentation is not neutral and skews an
  A/B asymmetrically (up to -32% prefill), `AMD_LOG_LEVEL=3` in the session
  costs 11-18% prompt, GPU engine counters halve decode (memory counters are
  safe), and the warmed answers harness and `q4_run` disagree on ROCm L3 - never
  mix two harnesses in one comparison.

## 4. Phases

**Phase 0 - the lane has to exist (blocked).** Install the SDK, build, run
`rocm-sdk test`, start `llama-server` once, check L1 answers. State on
2026-12-16: the Python SDK 10.2.0 is installed in `../rocm102-venv` and
`rocm-sdk init` expanded the devel tree, but this machine has **no MSVC and no
Windows SDK** (`C:\Program Files (x86)\Windows Kits` does not exist, no
`vswhere.exe`), so the SDK's clang cannot configure a Windows target: CMake
stops at the resource compiler. HIP on Windows targets the MSVC ABI, so the
mingw toolchain of the Vulkan build cannot replace it. Unblocking needs Visual
Studio Build Tools 2022 with the C++ workload (which brings `rc.exe` and the
Windows SDK headers).

**Phase 1 - baseline and kernel census.** `readme_run.ps1` L1/L3 for `q4` and
`qwen38`, answers checked, plus a per-op census of the decode graph with the
event-based node timing of `98a9f4660`
(`GGML_TRACE_CUDA_NODE_TIMING`, `..._SYNC`, `..._MAX_GRAPHS`; needs
`GGML_HIP_DISABLE_GRAPHS=1`) and `build_logs/d147-qwen4/dec_kernels.ps1` for the
shape-by-shape comparison against Vulkan. Deliverable: us per token per kernel
class, launches per token, and the share of the token that is launch overhead.
Gate: no kernel edit before this table exists.

**Phase 2 - hypotheses, in the order the census ranks them.**

| Id | Hypothesis | Expected | How it is measured |
| --- | --- | --- | --- |
| R172-K1 | The fixed cost per MMVQ launch (about 27 us at `grid=(1, pb, 24)`) can be cut by a persistent or split-K shape that keeps the waves resident across the expert rows | decode, bounded by the +20% lane ceiling | `test-backend-ops` perf cases for the Qwen4 decode shapes first, then an adjacent L1/L3 A/B |
| R172-K2 | The FA operand path, not the MMA, is the limit: K/V read straight from global with wider loads instead of LDS staging | the 1.23x -> 1.9x headroom of the density probe, in FA time per token | `d138_fp8_wmma_density.hip` variant first, then `FLASH_ATTN_EXT` perf cases, then the lane |
| R172-K3 | Node count: the two fusions Vulkan got in D165 G1 (the `hc` scale/sigmoid chain, GDN writing its state straight into the recurrent cache) remove launches that HIP still pays 1.5 us each for | launches per token, then decode | count the nodes before and after, bit-exactness against the unfused graph |
| R172-K4 | Small mat-vecs (m <= 1024) are 1.5-2 us slower than on Vulkan for a reason in the kernel, not in the runtime | the gap, or a measured reason to close the question | the same shapes in `test-backend-ops` on both backends |

**Phase 3 - quality and the record.** The D163 KLD gate on the ROCm build (open
in DEFERRED since D163), answers on both models, then the ROCm tables of
`docs/RESULTS.md` refreshed with 10.2 numbers from this machine.

## 4a. Phase 1 result: the lag is Qwen4's, not the backend's

Measured 2026-12-16 on this machine, `build-rocm102` (ROCm 10.2.0, clang 24)
against `build-vulkan-gcc16` **in the same session**, both arms through
`build_logs/d165-decode/readme_run.ps1 -NoNgram`, two cards, `-sm layer`,
KV `f8_e4m3`, `-b 8192 -ub 1024`, context 98304, one run per cell, speculation
off. Cells: prompt / decode tok/s. Every run answered both of its questions
correctly (4 of 4 per run).

| Lane | ROCm 10.2 | Vulkan, same session | ROCm against Vulkan |
| --- | --- | --- | --- |
| Qwen4-35B-A3B Q4, L1 (8K prompt) | 4714.9 / 88.14 | 4925.4 / 110.82 | -4.3% / **-20.5%** |
| Qwen4-35B-A3B Q4, L3 (64K prompt) | 4506.7 / 83.11 | 4786.3 / 106.92 | -5.8% / **-22.3%** |
| Qwen3.8-27B Q4_K_M, L1 | 1836.9 / 33.13 | 1788.2 / 32.78 | +2.7% / +1.1% |
| Qwen3.8-27B Q4_K_M, L3 | 1464.0 / 30.06 | 1440.6 / 28.53 | +1.6% / +5.4% |

So "ROCm is behind Vulkan" is wrong as a general statement: on the dense model
this ROCm build is level with Vulkan and slightly ahead at 64K, even though it
has none of the 2026-12-12...15 work. The whole gap sits on **Qwen4**, and on
decode rather than on prompt reading: about -21% decode against -5% prompt.
That is where the lane goes, and it narrows what the census has to explain -
what the Qwen4 decode path does that the dense path does not: the expert
mat-vecs through `MUL_MAT_ID`, the QSA/GDN kernels, and the node count per
token that pays the HIP launch overhead.

Deviations from the lane contract in this measurement, to repeat or fix later:

- `serve.ps1` planned `-dev ROCm0,ROCm1 -ts 21,21`, not the `ROCm1,ROCm0` of
  the production topology; D104 measured the order at about 1.7%, so it does not
  explain -21%, but the order control is still owed.
- HIP reports 15419 MiB as the *total* of each card (the WDDM budget), where
  Vulkan reports 16304 and 15419 free; the planner therefore sees a different
  budget on the two backends. Worth a look before any plan comparison.
- The Vulkan arm today reads 1788 t/s at Qwen3.8 L1 against the 1837 of the
  README tables; the Radeon undervolt resets on reboot and its state here is
  unknown. Both arms ran in one session, so the comparison holds, but these
  absolute numbers are not the README's.

Artifacts: `build_logs/r172-rocm/{base_q4,base_q38,ctl_vk_q4,ctl_vk_q38}.log`,
runs under `build_logs/d147-iq4xs/d162_r172*`.

## 4b. Phase 1 census: the Qwen4 token is spent on small ops, not on the experts

To trace a decode graph node by node HIP graphs have to be off
(`GGML_HIP_DISABLE_GRAPHS=1`), and that path aborted on two devices. Cause:
`ggml_cuda_d149_finalize_last_graph()` dereferenced `d149_last_graph` after the
5-second eviction sweep of `ggml_backend_cuda_context::cuda_graph()` had already
erased that graph. Fix: the sweep keeps the graph the context still owns
(`ggml/src/ggml-cuda/common.cuh`, 6 lines). Harnesses:
`build_logs/r172-rocm/census.ps1` (runs the server with the trace and one short
completion), `census_sum.py` (per op and per shape), `class_cmp.py` (the two
backends in four classes).

Qwen4-35B-A3B Q4, one decode token, both cards, speculation off.
ROCm: node events (`GGML_TRACE_CUDA_NODE_TIMING_EVENTS=1`, no HIP graphs);
Vulkan: `GGML_VK_PERF_LOGGER=1`. Both traces slow the run down a lot (14.5 and
4.2 tok/s), so **only the shares and the dispatch counts are comparable**, never
the microseconds.

| Class | ROCm share | ROCm dispatches | Vulkan share | Vulkan dispatches |
| --- | ---: | ---: | ---: | ---: |
| matmul, dense | 34.2% | 467 | 53.2% | 516 |
| matmul, experts (MoE) | 5.2% | 78 | 16.7% | 120 |
| attention, indexer, routing | 6.6% | 118 | 6.5% | 121 |
| **elementwise, norms, copies, GDN** | **54.1%** | 1245 | **23.6%** | 1324 |
| traced total (inflated) | 48.7 ms | 1908 | 12.9 ms | 2081 |

Both backends dispatch about the same number of nodes per token (1908 against
2081), so this is not "HIP runs more nodes". It is what a node costs: the half
of the ROCm token that goes to small elementwise work covers tensors of 256 to
2048 floats, where Vulkan spends a quarter. The per-device census
(`census_sum.py`) shows the same from the other side: on one card 918 launches
with `UNARY` 115, `SCALE` 117, `RMS_NORM` 109, `ADD` 71 - and `MUL_MAT_ID`, the
experts everyone suspects first, only 5.4%.

The dense control says the same by contrast. Qwen3.8 on the same ROCm build
spends **77%** of its token in `MUL_MAT` and 653/592 launches per card, with
elementwise work in the single digits - and that is exactly the model where
ROCm is level with Vulkan (section 4a). So the -20% of Qwen4 lives in the part
of the graph the dense model does not have: the many small per-layer chains of
`qwen4exp` (hc scale/sigmoid, the GDN tail, the norms), which Vulkan folded into
single pipelines in D165 G1 (`RMS_NORM_MUL`, `SCALE_HC_POST`, `SCALE_SIGMOID`,
`SCALE_SILU`, `SIGMOID_MUL`, `SSM_CONV_SILU`, `GDN_STATE_CPY`,
`TOPK_MOE_EARLY_SOFTMAX_NORM`, `MUL_MAT_ID_MUL`) and HIP still runs one by one.

The per-node events charge their own overhead to every node, and short nodes pay
relatively more, so part of that 54% is instrumentation. The control without any
instrumentation prices a dispatch directly, because it only changes how many
nodes the same graph runs - Qwen4 Q4, L1, answers 2/2 in both runs:

| Qwen4 Q4, L1, ROCm | prompt | decode |
| --- | ---: | ---: |
| default (the fusions HIP already has) | 4523.6 / 4583.8 | 84.09 / 84.12 |
| `GGML_CUDA_DISABLE_FUSION=1` | 4472.8 | **75.21** |

Turning off the fusions HIP already has costs **10.6% of decode** and only 1.5%
of prompt reading. So a dispatch is expensive exactly where the census said, and
the chains Vulkan folded in D165 G1 but HIP still runs node by node are a real
lever, not an artifact of the trace.

**Hypothesis ranking after the census:** K3 (fuse the small chains, the D165 G1
list above) first, K1 (the fixed cost per MMVQ launch) second, K2 (the FA
operand path) third - FA is 1.4% of this token - and K4 stays a question about
`MUL_MAT` shapes, which is where ROCm's 34% sits.

Artifacts: `build_logs/r172-rocm/census_q4ev.log` (ROCm, Qwen4),
`census2.log` (ROCm, Qwen3.8), `census_q4_vk.log` (Vulkan, Qwen4),
`census_q4r172.log` (ROCm host-side enqueue trace of the same graph).

## 4c. K3 step 1: the `SCALE -> SILU/SIGMOID` pair, and what it was worth

The census also prints, per node, whether the fusion check consumed the
following nodes (`skip=N`). Read per op on one device, 917 records of one
token, it says which of the D165 G1 chains HIP already covers and which it does
not:

| node, as the census saw it | count | reading |
| --- | ---: | --- |
| `RMS_NORM skip=1` | 72 | `RMS_NORM_MUL` already fuses on HIP |
| `UNARY skip=1` | 32 | `UNARY_MUL` (the GLU tail) already fuses |
| `SCALE skip=3` | 31 | the 4-node `hc` gate already fuses |
| `SCALE skip=0` | 77 | **not fused** |
| `UNARY skip=0` | 76 | **not fused** |
| `ROPE skip=0` + `SET_ROWS skip=0` | 20 + 20 | `ROPE+VIEW+SET_ROWS` does not fire |

The 77 unfused `SCALE` nodes are the pair D165 G1 created: `qwen4exp_hc_split_scale()`
in `src/models/qwen4exp.cpp` moved the `1/hc` scale next to the activation so
Vulkan could fold it into `silu.comp` and `sigmoid.comp` (`SCALE_SILU` 81 calls,
`SCALE_SIGMOID` 80 per token). HIP never got the matching fusion, so on ROCm
that refactor left two dispatches where Vulkan has one.

Ported: `unary_op_scaled_kernel` in `ggml/src/ggml-cuda/unary.cu` applies
`op(scale*x + bias)` in one pass, dispatched from `ggml_cuda_try_fuse` for
`{SCALE, UNARY}` with `SILU` or `SIGMOID`. `GGML_CUDA_G1_FUSION=0` turns it off.
Two orderings matter and are encoded in the code:

- it is checked **after** the 4-node `hc` gate and the softcap chain, so it
  cannot steal their nodes;
- it stands down when the next pair would fuse as `UNARY -> MUL`, so it does not
  break the longer GLU chain.

Correctness: a new `test_scale_unary` case in `tests/test-backend-ops.cpp`
(`SCALE_SILU`, `SCALE_SIGMOID`, whole-graph so the fusion actually runs) passes
3/3 on `ROCm0`; `SCALE`, `SILU` and `SIGMOID` stay 4/4. F32 only, because
`GGML_OP_SCALE` itself is F32-only on the GPU backends.

**The first version cost more than it earned.** Without a size bound it also
fired on prompt-shaped tensors, and a 64K prompt lost 3.5-4% for about 1% of
decode (L3: prompt 4138.2 / 4123.8 on against 4296.3 / 4300.6 off, reproduced in
both orders; decode 79.28 / 79.39 against 78.51 / 78.16). The `UNARY+MUL` guard
did not change that (4153.5 against 4306.1): the fused kernel is a plain
elementwise pass, so on large tensors it loses whatever the separate, better
tuned `scale` and `unary` kernels do, and wins only where the launch is the cost.
Gating it to decode-sized tensors (`GGML_CUDA_SCALE_UNARY_FUSE_MAX_ELEMENTS`,
65536) restores prompt parity and keeps the decode side.

Result with the gate, Qwen4 Q4, `-NoNgram`, two cards, answers 2/2 in all runs,
each level measured as two adjacent on/off pairs in one session:

| Qwen4 Q4, ROCm | prompt on | prompt off | decode on | decode off |
| --- | ---: | ---: | ---: | ---: |
| L1 | 4534.7 / 4563.3 | 4527.2 / 4525.3 | 84.07 / 83.74 | 83.46 / 83.53 |
| L3 | 4312.6 / 4284.1 | 4286.9 / 4296.9 | 79.33 / 78.55 | 78.34 / 78.59 |

So: **+0.5% of decode at L1** (both on-runs above both off-runs, so the sign is
consistent, but the size is at the noise floor of ~0.5%), L3 inside noise,
prompt unchanged, bit-exact, ~40 fewer dispatches per token per card. Qwen3.8
L1 is unaffected (1746.4 / 31.07, answers 2/2; the dense model has no such pair).

**What this says about K3 as a whole.** The 10.6% that `GGML_CUDA_DISABLE_FUSION=1`
prices is mostly the fusions HIP already has - and those save memory passes, not
only launches. The one chain that was missing, removing two of the three
remaining unfused small-op classes, is worth half a percent. The remaining G1
items (`SIGMOID_MUL`, `SSM_CONV_SILU`, `GDN_STATE_CPY`,
`TOPK_MOE_EARLY_SOFTMAX_NORM`, `MUL_MAT_ID_MUL`) are of the same order each, so
K3 cannot close a 20% gap; it is small change collected one chain at a time.
The -20% must therefore sit mostly in the kernels themselves, which moves K4 and
K1 to the front: the census gives ROCm 34.2% / 467 launches of dense `MUL_MAT`
against Vulkan's 53.2% / 516 on a token that is itself longer, i.e. per-shape
`MUL_MAT` time is the thing to compare next (`kern_cmp.ps1`).

Artifacts: `build_logs/r172-rocm/k3_*.log` (the on/off pairs),
`k3_q38_l1.log` (dense control), `pairs.py` (adjacent-launch pairs of the
census).

## 4d. K4/K1: the kernels are not slower, the dispatch is

`test-backend-ops perf` on the decode shapes the census ranked, same shapes on
both backends, one card each (`build_logs/r172-rocm/kern_cmp.ps1`):

| case, us/run | rocm0 | rocm1 | vulkan0 | vulkan1 |
| --- | ---: | ---: | ---: | ---: |
| `MUL_MAT f32 m=1 k=2048` | 2.69 | 2.68 | 1.25 | 1.24 |
| `MUL_MAT f32 m=256 k=2048` | 4.64 | 4.62 | 1.40 | 1.40 |
| `MUL_MAT q8_0 m=64 k=2048` | 4.82 | 4.84 | 1.50 | 1.52 |
| `MUL_MAT q8_0 m=260 k=8192` | 6.52 | 6.28 | 3.40 | 3.35 |
| `MUL_MAT q8_0 m=1024 k=2048` | 6.67 | 6.71 | 2.69 | 2.67 |
| `MUL_MAT q8_0 m=2048 k=512` | 5.38 | 5.36 | 3.99 | 4.04 |
| `MUL_MAT q8_0 m=8192 k=256` | 7.36 | 7.35 | 9.50 | 17.76 |
| `MUL_MAT q8_0 m=2048 k=4096` | 11.26 | 11.35 | 11.08 | 10.22 |
| `MUL_MAT q8_0 m=12288 k=2048` | 30.13 | 30.27 | 29.51 | 27.17 |
| `MUL_MAT q8_0 m=248320 k=2048` | 859.47 | 859.98 | 862.63 | 861.56 |

The large shapes are level (the output head, 859 against 862, is the clearest
case) and one is ROCm's win; everything small carries a roughly constant penalty
of 1.4 to 4 us. The same split holds outside matmul - `ADD f32 ne=[4096,1,1,1]`
costs 2.34 us on ROCm against 1.10 on Vulkan, while the same ADD repeated 512
times (24 MB) costs 17.80 against 18.83, i.e. ROCm is **faster** once the kernel
has work to do. So K4 answers itself: the HIP kernels are not slower. There is a
floor of about 2.3-2.7 us per dispatch on ROCm against about 1.1-1.25 us on
Vulkan, and Qwen4's decode token is made almost entirely of dispatches that sit
on that floor.

**The floor is not the CPU enqueue.** HIP graphs are worth nothing here - Qwen4
Q4, L1, two cards, answers 2/2 in each run:

| Qwen4 Q4, L1, ROCm | prompt | decode |
| --- | ---: | ---: |
| HIP graphs on (default) | 4566.9 / 4522.3 | 83.35 / 83.26 |
| `GGML_HIP_DISABLE_GRAPHS=1` | 4545.6 / 4517.8 | 83.41 / 83.41 |

Replaying a captured graph instead of enqueuing every node by hand changes
nothing, so what the floor buys is paid on the device side (or in the packet
each dispatch still costs), not in the host loop. That also retires the idea
that the census needed graphs off to be fair.

**The arithmetic closes the gap.** `skipcensus.py` counts the launched nodes of
one decode token (three graphs: a 35-node head and a 945-node body on device 0,
890 nodes on device 1 - in a layer split the two cards run one after the other
inside a token, so their nodes add):

| | launched nodes per token | token | per-token delta |
| --- | ---: | ---: | ---: |
| ROCm, before K3 step 1 | 1950 | 11.9 ms (84.1 t/s) | |
| ROCm, after K3 step 1 | 1870 | 11.9 ms | |
| Vulkan | 2081 | 9.5 ms (104.8 t/s) | 2.4 ms |

1870 dispatches times the measured floor difference of ~1.3 us is 2.4 ms - the
entire Qwen4 gap. The in-situ price of one dispatch can also be read off the
fusion control of section 4b: `GGML_CUDA_DISABLE_FUSION=1` adds about 846
launches per token (3 per `SCALE skip=3`, 9 per `SOFT_MAX skip=9`, 6 per
`ADD skip=6`, 1 per `RMS_NORM skip=1` and so on, counted over the same token)
and costs 1.26 ms, i.e. **~1.5 us per launch**, memory traffic included. Both
readings agree, and they agree with K3 step 1: the census confirms the new
fusion fires 86 times per token (`SCALE skip=1` 86, and the node count drops
1950 -> 1870), which at 1.5 us predicts 0.11 ms = 0.9% of decode, against the
+0.5% that was measured.

The dense control falls out of the same arithmetic: Qwen3.8 issues 653 launches
for a 32 ms token, so the same floor is ~3% there - inside noise, which is
exactly why section 4a found parity. **The Qwen4 lag is not a kernel problem and
not a model problem: it is the number of dispatches times the price of a
dispatch.**

Artifacts: `build_logs/r172-rocm/kern_cmp_out.txt`, `kern/*.txt`,
`k4gOn*.log`, `k4gOff*.log`, `census_k3chk.log`, `skipcensus.py`.

## 4e. K5: what the dispatch price is made of (microbench)

`build_logs/r172-rocm/dispatch_floor.cpp` launches empty and tiny kernels on one
RX 9070 XT and times the launch itself. Build (the SDK `bin` on `PATH`):

```
clang++ --offload-arch=gfx1201 --rocm-path=<sdk> \
        --rocm-device-lib-path=<sdk>/lib/llvm/amdgcn/bitcode \
        -O3 -x hip dispatch_floor.cpp --hip-link -lamdhip64 -o dispatch_floor.exe
```

Two runs, N = 20000 each (the spread between them is the measurement's own
noise, so read the range, not a single figure):

| case | us per kernel |
| --- | ---: |
| A: empty kernels, one stream, dependent | 1.45 / 1.10 |
| A2: the host enqueue loop of A alone | 0.89 / 0.55 |
| B: the same 2000 kernels replayed from a HIP graph | 1.20 / 1.41 |
| C: empty kernels spread over 8 streams | 2.80 / 2.86 |
| D: a kernel that touches 4096 floats, one stream | 1.53 / 2.16 |
| E: the same arithmetic done inside one kernel | **0.036** |
| F: empty kernels with the barrier bit cleared (`hipExtAnyOrderLaunch`) | 1.10 / 1.11 |
| G: the 4096-float kernel, barrier bit cleared | 1.90 / 1.87 |
| H: empty kernels with one workgroup per CU (32 groups) | 1.45 / 1.44 |

What each line rules out:

- **E against D**: the arithmetic of a decode-sized elementwise node is 0.036 us.
  A node of that size is ~98% dispatch and ~2% work. Nothing about the kernel
  bodies is worth tuning at this size.
- **A2 against A**: the host can enqueue faster than the device retires, so the
  floor is on the device side. **B** agrees - replaying a graph removes the
  enqueue and changes nothing, which is why `GGML_HIP_DISABLE_GRAPHS=1` was free
  in section 4d.
- **F and G against A and D**: clearing the barrier bit, i.e. letting the next
  dispatch start before the previous one retires, does not move the floor. So it
  is not the inter-kernel barrier or a cache flush between dependent kernels.
- **H against A**: 1 workgroup or 32 behave the same, so it is not workgroup
  launch.
- **C**: spreading independent work over 8 streams is **twice as expensive**.
  Hardware-queue concurrency is not a lever here; this closes sub-step (c) of
  the K5 plan before it was opened.

So the floor is the per-dispatch packet/submission path itself (~1.1-1.5 us for
an empty kernel on this chip under WDDM), and it is not reachable from ggml.
Scale: ggml's own `ADD f32 ne=[4096]` costs 2.34 us against the bare 1.5-1.9 of
case D/G, so about 0.4-0.8 us per node is ggml-side (generic index arithmetic,
kernarg size) - and Vulkan runs that whole node in 1.10 us, below HIP's empty
kernel.

**Consequence for the lane.** The price of a dispatch cannot be lowered from
here, so the only lever left on the ROCm side is to issue fewer of them, and at
a scale pairs cannot reach: 1870 dispatches per token at ~1.5-2 us each is
3-3.7 ms of an 11.9 ms token. Fusing two nodes into one buys 1.5-2 us, which is
0.015% of a token - exactly the order K3 step 1 measured. Closing the gap needs
whole per-layer tails (the GDN chain, the hc chain, the norm/copy tails) collapsed
into single kernels, or the custom ops measured against their Vulkan twins,
which is where the remaining unexplained part of the gap sits: the census counts
39 `DSV4_HC_PRE`, 15 `GATED_DELTA_NET`, 20 `ROPE` + 20 `SET_ROWS`, 15 `FILL` and
5 `LIGHTNING_INDEXER` per token, and none of those has a `test-backend-ops`
comparison yet.

Artifacts: `build_logs/r172-rocm/dispatch_floor.cpp`, `dispatch_floor.exe`.

## 4f. Fewer dispatches: K8 (q8_1 reuse) and K7 step 1 (the GDN prologue)

**The kernarg placement is not the floor.** `HIP_FORCE_DEV_KERNARG=1` (kernel arguments in device memory
instead of system memory) leaves `dispatch_floor.exe` where it was: empty dependent kernels 1.05 against
1.23 us, the 4096-float kernel 1.69 against 1.48, graph replay 1.04 against 1.06.

**Where the dispatches are** (`build_logs/r172-rocm/runs.py` on the K3 census, one decode token, both cards).
Of the 1870 launched nodes, 1025 are small ops (at most 16384 elements). They form 411 runs between larger
nodes. Executing each run as one kernel would save 614 dispatches (~0.9 ms, ~8% of the token). The common
runs are `UNARY MUL ADD SCALE RMS_NORM` (36 per token), `ADD UNARY UNARY` (30), and
`SSM_CONV RMS_NORM SCALE RMS_NORM SCALE` (27). Generic run collapsing alone would not close the 2.4 ms gap.
The matmuls are the other half: every quantized decode `MUL_MAT`/`MUL_MAT_ID` is two dispatches,
`quantize_q8_1` of src1 and then MMVQ, and several of them read the same activation.

**K8: reuse of the q8_1 copy** (`mmvq-dispatch.cu`, `GGML_CUDA_Q8_REUSE=0` disables it). Each device
context keeps four persistent 64 KiB q8_1 buffers keyed by (src1 tensor, address, shape, strides, graph
evaluation). A later matmul of the same evaluation that reads the same activation skips the quantize. Only
compute buffers qualify: inside one evaluation nothing writes an activation between two of its readers,
while KV and weights can change. The q8_1 layout does not depend on the weight type
(`quantize_row_q8_1_cuda` ignores `type_src0`). Qwen4 Q4, L1, two cards: decode 85.89 / 86.23 against
84.98-85.59 for the base runs of the same day (+0.7%). The response hashes are identical (`1e1829de`).

**K7 step 1: the GDN computes its own inputs** (`gated_delta_net.cu`, `ggml_cuda_gdn_prologue_*` in
`runtime_graph.inc`, `GGML_CUDA_GDN_PROLOGUE=0` disables it). In decode, the eight nodes that feed each
GDN are no longer launched: q and k as `SCALE(RMS_NORM(raw))` (the l2 norm of `qwen4exp`), the gate
`MUL(SOFTPLUS(ADD(alpha, dt)), a)`, and `SIGMOID(beta)`. The kernel computes them with the same formulas
and reduction order. The chain is not contiguous (the beta/alpha matmul sits inside it), so `try_fuse`
cannot see it. A plan is built per evaluation instead:

- every replaced node must have one consumer, not be a graph output, and lie within 96 nodes before its
  GDN;
- no node launched between the original reader of a raw input and the GDN may write that input;
- a fusion may never swallow a GDN with a prologue, and such a GDN can never be host-staged (both abort);
- `GGML_CUDA_GDN_PROLOGUE_VERIFY=1` (with `GGML_HIP_DISABLE_GRAPHS=1`) still launches the replaced nodes,
  and the kernel compares its q, k, g and beta with theirs bit for bit.

Verify run: 2048 GDN kernels on device 1 and 1792 on device 0 checked, 0 mismatching values. Qwen4 Q4, L1,
two cards, answers 2/2 in every run:

| | prompt | decode | response hashes |
| --- | ---: | ---: | --- |
| prologue (default) | 4598.3 / 4571.5 | **87.33 / 87.33** | identical to the base |
| `GGML_CUDA_GDN_PROLOGUE=0` | 4597.8 / 4593.2 | 86.24 / 86.46 | |

+1.1% decode, 8 x 29 = 232 fewer dispatches per token (~0.13 ms measured, against 0.35 ms at the full
floor price of 1.5 us: part of the saving is spent inside the GDN kernel, which now reads raw inputs).

The `ADD UNARY UNARY` run (30 per token) of the census above was this same GDN input chain
(`ADD(alpha, dt)`, `SOFTPLUS`, `SIGMOID(beta)`), so the prologue has already absorbed it.

**K8 keyed by the producer.** The first K8 key was the src1 tensor itself, so a view or reshape of an
activation (for example the `MUL_MAT_ID` input reshaped from `hc_pre`) missed the copy the plain `MUL_MAT`
had made. The key is now the tensor that computed the data (src[0] followed back through
VIEW/RESHAPE/PERMUTE/TRANSPOSE), the byte offset into it and the layout (contiguous: row length and row
count; otherwise every ne/nb), within one graph evaluation. Six 64 KiB buffers are allocated together
outside graph capture and recycled least-recently-used.

**K9: the producer writes the q8_1 copy** (`q8-reuse.cuh`, `GGML_CUDA_Q8_PRODUCE=0` disables it). A kernel
whose output is next read by a quantized decode matmul (`MUL_MAT`/`MUL_MAT_ID` within the next 48 nodes,
src1 = the whole output, f32, contiguous, row length % 32 == 0, at most `MMVQ_MAX_BATCH_SIZE` rows,
at most 64 KiB of q8_1) quantizes it in the same pass. One warp of 32 consecutive elements is one q8_1
block, and the warp runs the expressions of `quantize_q8_1` (`warp_reduce_max`/`warp_reduce_sum`,
`d = amax/127`, `roundf(x/d)`, `ds = (d, sum)`), so the copy is bit-identical to quantizing the stored f32
values afterwards. The MMVQ then finds the copy through K8 and launches no quantize. Producers:
`RMS_NORM·MUL` (fused norm), the scaled unary (`SCALE->SILU`), `DSV4_HC_PRE`, and the fused `UNARY->MUL`
(GDN gated norm, attention gate). `GGML_CUDA_Q8_VERIFY=1` (graphs off) re-quantizes every produced copy
and compares: 2,198,176 + 2,412,928 blocks in the first pass and 1,982,736 + 2,567,104 after the
`UNARY->MUL` producer, 0 differ.

Quantize launches per token: 395 before K9 (`DSV4_HC_PRE` 79 + 39 through the reshape, `SILU` 79,
`RMS_NORM·MUL` 78, `SWIGLU` 79, gated `MUL` 39), 121 after the first producers, ~82 after the `UNARY->MUL`
one. What is left is `SWIGLU` (79): its producer is the fused gate/up MMVQ, which computes each output row
in a different workgroup, so no warp holds a whole q8_1 block. Qwen4 Q4, L1, two cards, answers 2/2 and
the same response hashes (`1e1829de,e8f95fda,745da65c`) in every run:

| | decode |
| --- | ---: |
| K7 step 1 + K8 producer key, `GGML_CUDA_Q8_PRODUCE=0` | 87.45 / 88.09 |
| K9 (norm, scaled unary, `DSV4_HC_PRE`) | 89.28 / 89.39 |
| K9 + `UNARY->MUL`, A/B in one session: `PRODUCE=0` | 87.73 / 87.65 |
| K9 + `UNARY->MUL`, A/B in one session: `PRODUCE=1` | **89.61 / 89.16** |

+1.9% decode for ~310 fewer dispatches per token. Prompt reading stays at ~4580-4600 t/s. Vulkan runs the
same token at ~105-110 t/s, so the gap is down from -20% to about -17%.

## 4g. K10: the hc segment as one persistent kernel (negative, kept off)

**What it replaces.** Each `qwen4exp` layer has two hc segments (79 per token on the two cards). Each is six
launches after K9: the fused `SCALE->SIGMOID->SCALE->DSV4_HC_POST`, the fused `RMS_NORM·MUL` (+q8_1), the q8_0
down/inject `MUL_MAT` (8192 -> 260), the scaled `SILU` (+q8_1), the q8_0 gate `MUL_MAT` (256 -> 8192), and the
gated `DSV4_HC_PRE` (+q8_1). `hc_seg_kernel` (`dsv4-hc.cu`, matched in `runtime_graph.inc`) runs them as the
phases of one persistent grid with two grid-wide barriers.

- Phase A: hc_post and `rms_norm_f32<1024>`, run by 4 workgroups that emulate the 1024-thread block.
- Barrier 1.
- Phase B: the down rows, as `mul_mat_vec_q<q8_0, 1>`.
- Barrier 2.
- Phase C: the SILU, kept as q8_1 in LDS.
- Phase D: the gate rows, as `mul_mat_vec_q_warp_row`, and `DSV4_HC_PRE` per column group.

The gridbar microbench measures a barrier at 0.49 us against 1.1-1.5 us for a dependent launch, so on paper
the segment should save about 5 launches.

**Bit-exactness.** Every phase runs the loop of the kernel it replaces unchanged. Under `-ffast-math`, a
hand-written dot product on prefetched registers contracts differently (v2: 0.6M of 110M values off by an
ulp). Prefetched weights are therefore laid out in LDS as `block_q8_0`, and the original `vec_dot_q8_0_q8_1`
loop reads them from there. `GGML_CUDA_HC_SEG_VERIFY=1` compares hc_post, xn, lo and mixed with the original
nodes: 6048 segments and 109.5M values, 0 differ.

**Two aliasing hazards that verify mode cannot see.** The graph allocator may give a segment output the bytes
of an input that is dead in the original order. `xn` and `res_out` often share bytes with `block_out`/`post`,
which every phase A workgroup reads. `mixed` may share bytes with `lo`.

Verify mode writes into scratch, so it stayed clean, while real runs changed the first response hash from run
to run (`71190509`, `ef3ab6ea`). The fixes:

- phase A keeps its outputs in registers until barrier 1;
- the runtime sends a segment back to the original nodes when outputs written between the same barriers
  share bytes.

After that, the hashes are identical to the base.

**Speed.** Qwen4 Q4, L1, two cards, A/B in one session, answers 2/2:

| version | grid | decode `HC_SEG=0` | decode `HC_SEG=1` |
| --- | ---: | ---: | ---: |
| v1, no prefetch | 64 | 89.83 / 89.70 | 86.41 / 86.49 (-3.7%) |
| v3, first row/item prefetched into LDS | 192 | 89.93 / 90.12 | 85.02 / 84.91 (hash unstable) |
| v3 + ordering fixes | 256 | 89.58 / 89.22 | 83.46 / 82.83 (-7%) |

**Where the time goes.** `GGML_CUDA_HC_SEG_PROF=1` stamps the phase boundaries with `wall_clock64` (earliest
start, last arrival and first release of each barrier, last end); means in us over ~5000 segments per card:

| | phase A | barrier 1 | phase B | barrier 2 | phases C+D | kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3, grid 256 | 13.5 / 14.5 | 0.60 / 0.68 | 5.9 / 6.7 | 0.60 / 0.68 | 6.3 / 7.2 | **27.9 / 30.8** |
| v3, grid 64 | 6.9 / 7.7 | 0.37 / 0.43 | 7.6 / 8.3 | 0.37 / 0.42 | 11.4 / 12.6 | 27.7 / 30.7 |
| v4, grid 224 | 8.8 / 9.7 | 0.54 / 0.61 | 7.4 / 8.1 | 0.53 / 0.60 | 9.4 / 10.6 | 27.6 / 30.5 |
| v4, warm (`PROF=2`) | 5.8 / 6.7 | 0.55 / 0.63 | 4.3 / 4.9 | 0.53 / 0.60 | 14.9 / 16.4 | 26.5 / 29.8 |

v4 changes three things:

- the gate weights load after barrier 1;
- the 4 inject rows move behind barrier 2;
- one workgroup per column group runs all four streams and `DSV4_HC_PRE` from LDS, with no atomics.

`PROF=2` launches the kernel into scratch right before the real launch, so the profiled launch finds the code
and the data in the caches.

The A/B prices the six launches at ~19-20 us per segment (+0.78 ms per token for 79 segments), against 27-30
us for the kernel. The barriers cost what the microbench said, and neither instruction fetch nor cold caches
explains the rest. A warm launch only moves time from phases A and B into phase D. Whichever phase comes
first waits for the weights: 4.4 MB of q8_0 rows per segment, at an effective ~150 GB/s.

The weight streams cause this. q8_0 rows are read as 2-byte gathers (`get_int_b2`). The matmul launches put
260 and 1024 workgroups on them, while a persistent grid stays at the resident 224-256. The same bytes then
stream several times slower than the dispatches the barriers save.

**Consequence.** Collapsing a chain that contains weight-streaming matmuls into one persistent kernel does not
pay on this GPU. The "collapse whole tails" strategy of section 4e applies only to the small-data ops between
the matmuls. K10 stays in the tree off by default (`GGML_CUDA_HC_SEG=1`, with `_VERIFY`, `_PROF` and `_TRACE`),
as the measured record and a harness for a future attempt (for example 16-byte weight loads).

## 4h. K6 started: custom ops against Vulkan, and the decode TOP_K in one launch

**Ranking the ops.** The node-event trace (`GGML_TRACE_CUDA_NODE_TIMING_EVENTS=1`, graphs off) adds ~18-20 us to
every node, because an empty `FILL` or `SET_ROWS` reads 18-23 us. So only the part above that floor says
anything about a kernel. `build_logs/r172-rocm/op_excess.py` ranks the op classes of the decode graphs by
that excess. Apart from the matmuls, four classes stand out (per decode graph, dev 0 / dev 1):

| op | per graph | event mean | excess per graph | Vulkan, same L1 decode (`GGML_VK_PERF_LOGGER`) |
| --- | ---: | ---: | ---: | ---: |
| `TOP_K` (QSA indexer, 1984 pools -> 512) | 6 / 5 | 64 us | ~275 / 235 us | **7.4-8.0 us** per call |
| `GATED_DELTA_NET` | 14 / 15 | 31-32 us | ~200 us | 4-9 us (`GDN_STATE_CPY`, short-context census) |
| `SSM_CONV` (+fused) | 14 / 15 | 28-32 us | ~200 us | 4.3-5.5 us (`SSM_CONV_SILU`, same census) |
| `FLASH_ATTN_EXT` (KV 7936, f8_e4m3) | 5 / 5 | 48-51 us | ~150 us | **11.1-12.8 us** per call |

The Vulkan figures come from an L1 run with the perf logger (`build_logs/d147-iq4xs/d162_vkperf_*`), except
GDN and SSM_CONV. The perf logger mixes their decode calls with prefill chunks at L1, so those two come
from the short-context census of section 4b.

**TOP_K.** HIP has no CUB, so a row of more than 1024 columns took `top_k_radix_cuda`: init, 4 x (histogram +
select) and gather, 10 launches for a decode row of 1984 columns. `top_k_radix_row` (`top-k.cu`) runs the
same radix select in one workgroup per row:

- the 4 passes of 8 bits use an LDS histogram, and a suffix scan over the 256 bins finds the bin of the
  rank-th key;
- the gather writes the keys above the k-th one and then its ties, both in column order (block scans per
  tile).

The selected set is the radix select's: every key above the k-th, then the lowest columns among its ties.
The order of the k indices is not part of the contract (`ggml_top_k` is unordered, and the consumer is
`ggml_top_k_mask`). `test-backend-ops -o TOP_K` passes 474/474 on both cards, including new cases at
1984 x {1, 37, 3 with ties}, k 512, and 3001 columns.

Perf on ROCm0 (`build_logs/r172-rocm/topk_perf.ps1`), radix against one launch:

| shape | radix (10 launches) | one launch |
| --- | ---: | ---: |
| 1984 x 1, k 512 (decode) | 40.7 us | **6.5 us** |
| 2048-4096 x 2..128, k 16 | 41-65 us | 6.6-22.6 us |
| 1984 x 743 / 1024, k 512 (prefill) | 127 / 195 us | 81 / 110 us |
| 2048-4096 x 256, k 16 | 64-76 us | 113-126 us |
| 8192 x 1..32, k 2048 | 43-54 us | 37-55 us |
| 32768-248320 x 1..32 | 53-180 us | 137-416 us |

The kernel is therefore used only up to 4096 columns and 128 rows (`GGML_CUDA_TOP_K_ROW_MAX_COLS`/`_MAX_ROWS`;
`GGML_CUDA_TOP_K_ROW=0` restores the radix select). That covers decode at contexts up to ~16K tokens (4096
pools of 4). Longer contexts and prefill keep the radix select.

Qwen4 Q4, L1, two cards, A/B in one session, answers 2/2 and response hashes identical to the base
(`1e1829de,e8f95fda,745da65c`) in all four runs:

| | decode |
| --- | ---: |
| `GGML_CUDA_TOP_K_ROW=0` | 89.11 / 89.19 |
| `GGML_CUDA_TOP_K_ROW=1` (default) | **89.41 / 91.20** |

That is +1.3% on average, for 11 launches per token that now cost ~6.5 us instead of ~41 us.

**The other three are level.** New `test-backend-ops` perf cases at the qwen4exp decode shapes, per call on
ROCm0:

| shape | ROCm | Vulkan (perf logger, real run) |
| --- | ---: | ---: |
| `FLASH_ATTN_EXT` q 256 x 16 heads, KV 7936 x 2 heads, f8_e4m3 | 15.3 us (82% of DRAM peak) | 11.1-12.8 us |
| same at KV 64256 | 62.2 us | - |
| same with f16 KV, 7936 / 64256 | 39.5 / 320 us | - |
| `GATED_DELTA_NET` 16 x 128, v_repeat 2, one token | 6.25 us (632 GB/s) | 4-9 us |
| `SSM_CONV` 4 x 8192, one token | 1.70 us | 4.3-5.5 us |

Most of their event-trace excess was instrumentation. FlashAttention's ~3 us x 10 calls is ~0.3% of a token,
so `TOP_K` was the one custom op far off its Vulkan twin.

**Where a token goes.** The D149 cross-device spin handoff (`GGML_TRACE_ROCM_SPIN_HANDOFF=1`,
`GGML_TRACE_ROCM_SPIN_STAMP=1`) splits the L1 token (91.3 t/s, 10.95 ms):

- ROCm0, with the second half of the layers and the head, works 5.0-5.3 ms after the activations arrive.
- It spins ~4.4 ms before that, which is ROCm1's share: the embeddings and layers 0-20, ~4.4-4.8 ms.
- About 1 ms per token is outside both devices: logits readback, host sampling over the 248K vocabulary,
  and the next enqueue.

GPU work is therefore ~9.7-10 ms per token, against ~9.3 ms for the whole Vulkan token. Most of the gap is the
per-node cost on the GPU, as section 4e said. The host millisecond is a separate, so far unmeasured lead:
whether Vulkan pays it too. Graph device timing (`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING`) shows ~9.1 ms per
decode graph on each card only because the spin handoff starts the destination graph early.

## 4i. K11: the GDN state goes straight into the recurrent cache

Each GDN layer ends with `CPY cache_s_l<N>`, which copies the 2 MiB final state from the `GATED_DELTA_NET`
result into the recurrent cache. That is 29 launches per token, and 4 MiB of extra traffic per layer
(2 MiB read, 2 MiB written). Vulkan removes the copy with `GDN_STATE_CPY` (D165 section 8.9). K11 does the
same on HIP.

- **Plan** (`ggml_cuda_gdn_state_cpy_build`, `runtime_graph.inc`, after the K7 prologue plan): a GDN qualifies
  when all of these hold:
  - it keeps no intermediate states and is not a graph output;
  - the next launched node is a `CPY` of exactly its state rows into contiguous f32 memory of the same device;
  - no other node reads those rows;
  - no other input of the GDN, and no raw input of its K7 prologue, overlaps the destination;
  - the state source is the destination itself or does not overlap it.

  The `CPY` is then skipped. `try_fuse` is not called at that GDN, and a guard aborts if a fusion ever
  swallows a planned node. Concurrent-stream graphs and `GGML_CUDA_DISABLE_FUSION` turn it off.
- **Kernel** (`gated_delta_net.cu`): `ctx.gdn_state_out` redirects the final-state write of the decode kernel,
  the K7 prologue kernel and the chunked prefill. Later chunks read the previous chunk's state from that same
  place. Every thread reads its state elements before it writes them, so an in-place destination is safe
  (`curr_state` loses `__restrict__`). The arithmetic is unchanged, so the result is bit-exact.
- **Switches:** `GGML_CUDA_GDN_STATE_FUSE=0` turns it off. `GGML_CUDA_GDN_STATE_TRACE=N` logs the first N
  plans with the reason for each rejection.

`test-backend-ops -o GATED_DELTA_NET_STATE_CPY` adds a whole-graph case: the GDN, a view of its state, a CPY
into a cache, and a CONCAT of the attention rows with the copy. It runs for decode, chunked prefill (130
tokens), several sequences and a D148 replay, each in-place and to a separate buffer. All 10 cases fuse and pass
on both cards. The 41 existing `GATED_DELTA_NET` cases still pass (41/41 on each card).

In the real decode graph all GDN layers fuse: 15 of 15 on ROCm0 and 14 of 14 on ROCm1. Qwen4 Q4, L1, two cards,
interleaved A/B. Answers were 2/2 and the hashes `1e1829de,e8f95fda,745da65c` in all four runs:

| | decode |
| --- | ---: |
| `GGML_CUDA_GDN_STATE_FUSE=0` | 91.30 / 91.26 |
| `GGML_CUDA_GDN_STATE_FUSE=1` (default) | **92.71 / 92.58** |

That is +1.5%, about 0.16 ms per token or ~5.6 us per removed copy: a dispatch plus 4 MiB at DRAM speed.

## 4j. The host millisecond is not on the host; K12: the small H2D inputs copied by a kernel

**Same split on both backends.** These are backend-independent stamps in `llama_context`:

- `LLAMA_DECODE_TIMELINE=1`: the period, the call and the time between calls;
- `LLAMA_UBATCH_TIMING=1`: the host phases of `process_ubatch`.

One L1 run each, medians per decode token, in ms (`build_logs/r172-rocm/timeline.py`, `ubtiming.py`):

| | ROCm | Vulkan |
| --- | ---: | ---: |
| period | 10.61 | 9.29 |
| between calls: sampling and server loop, plus sync wait | 0.014 + 0.004 | 0.013 + 0.090 |
| `process_ubatch` on the host | 1.06 | 0.21 |
| of which the graph enqueue (`compute_call`) | 1.02 | 0.185 |
| rest of `llama_decode` (waiting for the GPUs) | 9.57 | 8.97 |

Sampling runs on the GPU, so the host spends about 0.1 ms outside `llama_decode` on both backends. The "~1 ms
outside both devices" of section 4h is the time between ROCm0's end and its next start, not host work. ROCm
runs five splits per token:

1. CPU: the embeddings;
2. a 140-node graph on ROCm1;
3. CPU: `GET_ROWS` of `ple_embd`;
4. a 2801-node graph on ROCm1;
5. a 2646-node graph on ROCm0.

The graph launches take 0.02, 0.38 and 0.44 ms on the host.

**GPU timeline.** `GGML_TRACE_CUDA_TIMELINE=1` (D149) maps graph start and end events to host time. It costs
~6% by itself. One traced token of 11.3 ms:

- ROCm1's 140-node graph runs 0.3 ms. It starts 0.19 ms after its launch.
- ROCm1's 2801-node graph starts 1.24-1.44 ms after its host launch has returned, and 1.6 ms after the small
  graph ended. It then runs 3.96 ms.
- ROCm0 ends 5.1 ms after ROCm1.
- The next token's first launch starts 0.19 ms after ROCm0's end.

The start delay grows with the graph: 56-120 us for 140 nodes, 1.2-1.4 ms for 2801, ~1.0 ms for ROCm0's 2646.
ROCm0's delay is hidden behind its spin. D149's leading chunks (`GGML_HIP_GRAPH_CHUNK_NODES`/`_FIRST`) do
start the GPU early, but the chunked graph then runs longer by about the same amount:

| ROCm1's big graph (traced) | gap after the small graph | run | token |
| --- | ---: | ---: | ---: |
| one graph (default) | 1.34 ms | 3.85 ms | 10.95 ms (89.2 t/s) |
| chunks of 100, then 300 | 0.21 ms | 5.5 ms | 12.4 ms (79.7 t/s) |
| 250, then the rest | 0.44 ms | 4.8-4.9 ms | 11.4 ms (85.7 t/s) |

The delay is the per-dispatch submission cost of section 4e, paid up front: ~1.5 us for each of ROCm1's ~850
launched nodes. It is serialized with execution, so no layout of the submissions hides it. Chunking stays off,
and the lever is still the number of dispatches.

(Corrected in section 4m: these start delays are the HIP events lagging. Stamp kernels put ROCm1's real GPU
start 0.27 ms after its launch began, once the first command buffer of 256 dispatches is submitted.)

**K12.** Small CPU-to-GPU split inputs are masks, positions, k-pool indices and `ple_embd`: one before the small
graph, 12 before ROCm1's big graph and 13 before ROCm0's. They went through the D147 pinned staging ring, and
each was a `hipMemcpyAsync`: a DMA command the compute queue has to wait for. They are now copied by
`k_h2d_stage_copy`, one launch per input:

- The kernel reads the ring directly.
- The ring is coherent mapped host memory, like D149's handoff buffer.
- `GGML_CUDA_H2D_KERNEL=0` restores the memcpy.

In the trace, the small graph now starts 0.06-0.12 ms after its launch instead of 0.19 ms. Qwen4 Q4, L1, two
cards, interleaved A/B. Answers were 2/2 and the hashes `1e1829de,e8f95fda,745da65c` in all four runs:

| | prompt | decode |
| --- | ---: | ---: |
| `GGML_CUDA_H2D_KERNEL=0` | 4556 / 4518 | 92.52 / 91.63 |
| `GGML_CUDA_H2D_KERNEL=1` (default) | 4569 / 4499 | **95.11 / 94.57** |

That is +3.0% decode with prompt unchanged. The DMA copies cost more than their visible critical-path share:
they also had to sync with the compute queues of both cards.

**One graph on ROCm1: the PLE gather goes first.** The CPU `GET_ROWS` of `ple_embd` (the per-layer embedding
table lives in host RAM) entered the graph at its first consumer in layer 1. The scheduler then cut ROCm1's
share in two around it. `qwen4exp.cpp` now expands it right after the token embeddings, so both CPU gathers
form the first split and ROCm1 runs one graph. The ops are the same and only the order changes. A decode token
goes from 5 splits to 3. Qwen4 Q4, L1, two cards, same hashes in all runs:

| | ROCm prompt | ROCm decode | Vulkan prompt | Vulkan decode |
| --- | ---: | ---: | ---: | ---: |
| `LLAMA_QWEN4_PLE_FIRST=0` (old order) | 4536 / 4545 | 94.47 / 95.19 | 4776 / 4730 | 105.00 / 104.93 |
| `LLAMA_QWEN4_PLE_FIRST=1` | 4555 / 4529 | **96.05 / 95.74** | 4741 / 4739 | 104.06 / 103.88 |

ROCm gains +1.1%. Vulkan loses ~1%: a split costs it little, and the old order lets the CPU gather overlap
layer 0 on the GPU. So the default follows the device of layer 0: PLE first on CUDA/ROCm, the old order
otherwise, and `LLAMA_QWEN4_PLE_FIRST=0/1` forces either. Checked with the default: ROCm decode runs 3 splits
at 96.51 t/s, and Vulkan runs 4 splits at 104.74 t/s.

**Where the remaining gap is.** A token is now ~10.4 ms on ROCm against ~9.5 ms on Vulkan (96.5 against 104.7
t/s, -8%). That is still the dispatch count times the per-dispatch floor (sections 4e, 4f): ROCm1's start
delay of 4j is that cost, paid up front.

## 4k. Tiny dispatches are cheap in a graph; the MoE expert matvecs were not (K13)

**The attention-side hc_post chain.** The 4-node `SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST` fusion fires on
the FFN side but not after attention. That side runs 3 launches in ~40 places per token. A rejection trace
(`GGML_CUDA_HC_POST_FUSE_TRACE=N`, kept) shows every rejected chain failing the memory-range check. The raw
post weights die at the first SCALE, so the graph allocator may give their bytes to hc_post's output. Two ways
to fuse anyway, both with the same hashes:

| attention-side chains fused by | decode, off | decode, on |
| --- | ---: | ---: |
| one workgroup that reads everything before it writes | 95.89 / 95.28 | 95.14 / 94.44 (-0.8%) |
| 32 workgroups; the overlapping elements written last by the last one to arrive | 95.79 / 95.68 | 95.99 / 95.46 (0%) |

The second variant removes ~80 tiny launches per token for nothing measurable, so neither was kept. A tiny
dependent kernel replayed from a graph costs well under the 1.1-1.5 us of the section 4e microbench. (Corrected
in section 4m: an empty dependent dispatch costs ~1.0 us in the model; the fused variants added work.) The
gains so far came from removing work: 2 MiB copies (K11), DMA waits (K12), a graph submission (PLE first) and
the 10-launch `TOP_K` (K6).

**The MoE expert matvecs.** Section 4d compared plain matmuls but never `MUL_MAT_ID`. The single-token expert
shapes in `test-backend-ops perf` (weights cache-resident on both backends, ROCm including its q8_1 quantize
launch), per call:

| | ROCm gate/up 512 x 2048 | Vulkan | ROCm down 2048 x 512 | Vulkan |
| --- | ---: | ---: | ---: | ---: |
| q4_K | 10.6 us | 5.9 us | 11.5 us | 7.6 us |
| q5_K | **20.0 us** | 5.4 us | 10.9 us | 7.8 us |
| q6_K | 15.8 us | 5.3 us | 12.8 us | 8.5 us |

The RDNA4 policy gives a single-token row of K 2048 one 8-warp block. With 8 superblocks per row and vdr 2,
half of its 256 threads have nothing to do, and the 8-warp reduction adds two barriers. q4_K escapes through
the `small_k` exception; q5_K and q6_K do not.

**K13** (`mmvq.cu`): single-token `MUL_MAT_ID` takes the D147 one-warp-per-row kernel for any K. That kernel
now also runs the fused gate/up GLU (gate-only fusion, SWIGLU or GEGLU): both rows are dotted with the same
q8_1 activation, and lane 0 applies the GLU. `GGML_MMVQ_RDNA4_WARP_ROW_ID=0` restores the old path.

- Gate per call: q4_K 10.2 -> 9.5 us, q5_K 19.9 -> 10.3 us, q6_K 15.8 -> 12.2 us, iq4_xs unchanged at 7.5 us.
- Tests: `test-backend-ops` passes `MUL_MAT_ID` 771/771 and `MUL_MAT_VEC_FUSION` 502/502 on both cards. That
  includes new fused cases at the expert shape 512 x 2048.

The accumulation order changes, so the outputs are not bit-identical to the old path. Qwen4 Q4, L1, two cards,
answers 2/2 in every run:

| | decode | hashes |
| --- | ---: | --- |
| `GGML_MMVQ_RDNA4_WARP_ROW_ID=0` | 95.30 / 95.44 | `1e1829de,e8f95fda,745da65c` |
| `GGML_MMVQ_RDNA4_WARP_ROW_ID=1` (default) | **98.56 / 99.02** | `81a1d561,e8f95fda,745da65c` |

That is +3.6%. The first of the three responses changes. From here on, `81a1d561,e8f95fda,745da65c` is the
reference set for ROCm runs.

The experts are still ~1.6-2x their Vulkan time per call. The down projection is one-warp-per-row already,
and its q8_1 input is still a separate quantize launch: the SWIGLU output has no producer. These are the next
kernels to work on. (Section 4m: in the model, the expert matvecs take the same time per token as on Vulkan;
the per-call ratio holds only with cache-resident weights.)

## 4l. K14 and K15: faster in isolation, nothing in the model (negative, not kept)

Both build on K13's one-warp-per-row kernel. Both were measured, then reverted. The patch is kept in
`build_logs/r172-rocm/k14_k15_negative.patch`.

**K14: several rows per warp.** Each warp computes `rpw` contiguous rows, and each row is reduced exactly as
with one row per warp. More weight loads are in flight per warp. `test-backend-ops perf` on ROCm0, single-token
experts, per call:

| | rows per warp 1 | 2 | 4 |
| --- | ---: | ---: | ---: |
| gate/up q4_K 512 x 2048 | 9.81 us | **8.67** | 9.57 |
| gate/up q5_K | 10.53 | **9.53** | 10.62 |
| gate/up q6_K | 12.25 | **10.64** | 11.45 |
| down q4_K 2048 x 512 | 11.23 | 10.01 | **9.75** |
| down q5_K | 12.09 | 10.64 | **9.42** |
| down q6_K | 13.33 | 12.31 | **11.61** |

So the best count would be 2 for gate/up and 4 for down: 9-12% and 13-22% per call. Qwen4 Q4, L1, two cards,
interleaved pairs, answers 2/2 in every run:

| experts: gate/up rows, down rows | decode, 1 / 1 | decode, the variant |
| --- | ---: | ---: |
| 2 / 4 | 98.85 / 98.97 | 98.16 / 98.07 (-0.8%) |
| 1 / 4 | 98.96 / 98.45 | 98.31 / 98.65 (-0.2%) |
| 2 / 1 | 99.21 / 99.14 | 98.95 / 98.64 (-0.4%) |

In `test-backend-ops` the 8 experts of one call stay in the cache across repetitions. In the model, every
token streams other experts from VRAM, and fewer, larger workgroups hide that latency worse. Another kernel
shape that only wins with hot weights is not worth writing; an expert kernel has to be judged in the model.
The first response hash changes with every accumulation order (`3db44dba`, `76d6f8be`, `eea9a9aa`), so that
prompt has a near-tie. The other two responses never changed.

**K15: the down projection quantizes its own input.** The `SWIGLU` output has no producer that could write its
q8_1 copy (section 4f), so 79 `quantize_q8_1` launches per token remained. K15 lets the one-warp-per-row
kernel quantize a row of at most 1024 values into LDS itself, with the expressions of `quantize_q8_1`. That is
a bit-identical copy, so the hashes do not move. The kernel is the same one for the down projection (K=512).

- Per call it is slower, because every workgroup quantizes the same row again (2048 workgroups at one row per
  warp): q4_K down 11.05 -> 18.23 us, q5_K 10.86 -> 20.11, q6_K 13.22 -> 17.87. At four rows per warp
  (512 workgroups) it is level: 9.70 / 10.50 / 17.69.
- In the model, four rows per warp for the down projection, inline on/off: 98.00 / 97.93 against
  97.91 / 98.52. 79 fewer dispatches per token give 0%.

This agrees with section 4k: a tiny dependent kernel replayed from a graph is nearly free, so removing small
dispatches no longer pays. The gains of this session all removed work or waits: copies (K11), DMA waits (K12),
a graph submission (PLE first), the 10-launch `TOP_K`, and half-idle expert workgroups (K13).

**A flaky test outside this work.** `test-backend-ops -o MUL_MAT` fails
`MUL_MAT(type_a=iq3_s, m=16, n=1, k=256)` in about one run of three (NaN, or an error ~1.0), on both cards. It
also fails with the one-warp-per-row path fully off (`GGML_MMVQ_RDNA4_SHORT_ROWS=0`,
`GGML_MMVQ_RDNA4_WARP_ROW_ID=0`), and run on its own it passed 12 of 12 times. The Qwen models do not use
`iq3_s`. `build_logs/r172-rocm/mm_flaky.ps1` counts it.

**Same-session reference after the revert** (HEAD = K13), Qwen4 Q4, L1, two cards, one run each:

| | prompt | decode | hashes |
| --- | ---: | ---: | --- |
| ROCm | 4554 | **99.40** | `81a1d561,e8f95fda,745da65c` |
| Vulkan | 4739 | 105.18 | `53f05479,e8f95fda,745da65c` |

ROCm decode is -5.5% against Vulkan, down from -15 to -17% at the start of the day.

## 4m. Resumed: the experts are level with Vulkan; a dispatch costs ~1 us in the model

Resumed 2026-12-17 after V174, on master with the three V174 commits merged. The temporary switches of this
section (`GGML_R172_KO`, `GGML_R172_PAD`) were measured and then removed. They are kept as
`build_logs/r172-rocm/r172_resume_ko_pad_probe.patch`, which applies to the commit after this section.

**Baseline, same session.** Qwen4 Q4, L1, two cards, one run each: ROCm 4585 / **99.15**, Vulkan 4784 /
**104.72**, so ROCm decode is -5.3%. The ROCm hashes are `81a1d561,e8f95fda,745da65c` in every run of the
session. The Vulkan control is within 0.5% of the pause baseline (105.18), so the machine and the undervolt are
in the same state.

**The experts, priced in the model.** The knockout skips the single-token expert matvecs on both backends,
inside the real decode graph. `1` = gate/up (K 2048, 512 rows), `2` = down (K 512, 2048 rows). The output is
garbage; only the time counts.

| | ROCm decode | ms per token | Vulkan decode | ms per token |
| --- | ---: | ---: | ---: | ---: |
| all experts | 99.15 | 10.09 | 104.72 | 9.55 |
| no gate/up (`KO=1`) | 107.62 | 9.29 (-0.79) | 114.51 | 8.73 (-0.82) |
| no down (`KO=2`) | 104.33 | 9.59 (-0.50) | 110.91 | 9.02 (-0.53) |

The expert matvecs take the same time per token on both backends. ROCm's knockout even keeps the q8_1 quantize
of the activation, which Vulkan's skips. The 1.6-2x per call of section 4k came from `test-backend-ops` with the
weights resident in cache, the same trap as K14/K15. So the playbook's plan, to port the load pattern of
Vulkan's `mul_mat_vec`, is dropped: the knockout shows nothing to win there.

**HIP runtime switches.** The names come from `amdhip64_7.dll`, the meanings from clr `rocclr/utils/flags.hpp`.
One run each, against 99.24 t/s; the hashes are unchanged in all of them:

| switch | decode |
| --- | ---: |
| `GPU_FLUSH_ON_EXECUTION=1` (submit after every command) | 10.62 |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` | 99.09 |
| `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0` | 98.70 |
| `DEBUG_HIP_GRAPH_BATCH_SIZE=64` / `1024` | 99.34 / 98.72 |
| `DEBUG_HIP_GRAPH_CLASSIC_PATH=1` | 98.86 |
| `AMD_DIRECT_DISPATCH=1` | the server never became ready |

None of them is a lever. Direct dispatch is Linux-only (`docs/research/rocm72/01_RUNTIME_WINDOWS.md`).

**Where the token goes, corrected.** D149's timeline (`GGML_TRACE_CUDA_TIMELINE=1`) placed the graph start by a
HIP event. It now also launches a one-thread stamp kernel at the start and at the end of each graph compute.
The kernel writes the GPU wall clock into coherent host memory, and an anchor that the host polls maps it to
host time. `build_logs/r172-rocm/gtl.py` reads both. Traced L1 (the trace costs ~5%), ROCm1's graph of 2941
nodes, 856 of them launched:

| | events | stamp kernels |
| --- | ---: | ---: |
| GPU start after the host launch began | 1.44 ms (0.45 launch + 0.99) | **0.27 ms** |
| run | 3.73 ms | **4.89 ms** |

The token period is 10.41 ms either way. A stamp cannot be early: the kernel writes the clock when it runs, and
0.27 ms is even before the host launch returns (0.45 ms). So the 1.2-1.4 ms start delay of section 4j was the
event lagging, not the GPU waiting. ROCm1 starts once the runtime has submitted its first command buffer of 256
dispatches (`MaxCommands`, clr `palvirtual.hpp`). By the stamps a ROCm token is:

- 0.59 ms with neither GPU busy: ROCm0 ends, then the host sync, sampling, the CPU embedding split and ROCm1's
  first command buffer (the 0.27 ms);
- 4.89 ms on ROCm1;
- 4.98 ms on ROCm0 after ROCm1's handoff.

**The price of one dispatch, in the model.** The PAD switch launches N empty kernels before every launched node,
inside the captured graph. A token launches 784-804 nodes on ROCm0 and 856 on ROCm1. Traced L1:

| empty kernels per node | decode (traced) | period | ROCm1 run | ROCm0 after ROCm1 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 93.1 | 10.41 ms | 4.89 ms | 4.98 ms |
| 1 | 77.6 | 12.55 ms | 6.18 ms | 5.80 ms |
| 2 | 68.7 | 14.15 ms | 7.02 ms | 6.59 ms |

An empty dependent dispatch costs 1.0 us on ROCm0 and 1.2-1.5 us on ROCm1. ROCm0's command buffers are all built
while it spins on the handoff, so its 1.0 us is the GPU's own price. The ~1650 launched nodes of a token
therefore carry ~1.7-2 ms of dispatch price in a 10.1 ms token. Section 4k's "well under 1.1-1.5 us" was wrong.
Removing a dispatch saves ~1 us, but only when the replacement adds no work, which the hc_post variants and K15
did add.

**What the runtime does per dispatch.** `build_logs/r172-rocm/worker_cost.cpp` replays a graph of 900 kernels
on ROCm1 (medians of 50 launches):

| kernel | host launch per kernel | GPU span per kernel |
| --- | ---: | ---: |
| empty, no arguments | 0.27 us | 0.85 us |
| 4 pointer arguments | 0.37 us | 1.23 us |
| 10 pointer arguments | 0.56 us | 1.65 us |
| 10 pointers in one by-value struct | 0.27 us | 1.33 us |
| 4 pointers + a 256 B struct | 0.42 us | 1.17 us |
| 32 different kernels, 4 pointers | 0.38 us | 1.25 us |

On Windows the HIP runtime has no direct dispatch. A queue worker thread turns every graph node into a
`KernelExecution` command: with `AMD_LOG_LEVEL=5` the two workers process 917 and 865 per token. For each
command, `processMemObjectsHSA` looks up and validates every pointer argument before the packet is written. The
GPU never reads those pointers, yet its span grows with them, so in this microbench the GPU waits for the
worker. In the model the worker is exposed only for ROCm1's first command buffer (the 0.27 ms). ROCm1's 856
commands take ~1.0-1.4 ms to build, against a 4.9 ms run, and ROCm0's are built while it spins.
`PAL_ALWAYS_RESIDENT=1` changes nothing. Passing pointers in structs could therefore win only part of 0.27 ms
per token.

**Not a cold L2.** Every PAL dispatch carries the AQL header "acquire system, release agent"
(`palkernel.cpp`). `build_logs/r172-rocm/l2_probe.cpp` walks a 4 MiB pointer ring with agent-scope loads in a
kernel that follows one which read or wrote the ring. The walk takes 93-98 ns per load, the same as a second
pass inside the same kernel (92-97 ns), and the same after 8 empty kernels in between. A walk right after the
ring was written is slower (169-175 ns), but inside one kernel just as much as across a boundary. So a kernel
boundary neither invalidates nor writes back L2.

**Rechecked with the trace on:** leading graph chunks (first 300 nodes, then 2000) give a token of 11.00 ms
against 10.42 (-5%). Graphs off give 11.29 ms (-8%), so graphs are now worth ~8%, against 0.0% in section 4d.

**Consequence.** The gap to Vulkan (0.54 ms per token in this session) is not in a kernel that the knockout can
find. On ROCm a token is ~1650 dependent dispatches at ~1-1.3 us each, plus 0.59 ms between tokens. What Vulkan
pays for the same is not measured yet: it records barriers only between dependent dispatches, and its
between-token gap has no stamp. The next step prices Vulkan the same way, before any more kernels are written
(section 4n).

## 4n. The Vulkan twin: fewer serialization points, and a cheaper dependent dispatch

Same session as section 4m, Qwen4 Q4, L1, two cards, one run each. The temporary Vulkan switches were measured
and then removed. They are kept in `build_logs/r172-rocm/r172_vk_twin_count_sync_pad.patch`:

- `GGML_R172_VK_COUNT=1` logs the dispatches and the `ggml_vk_sync_buffers` barriers that one graph compute
  records;
- `GGML_R172_VK_SYNC_ALL=1` puts a barrier before every node, the D157 experiment;
- `GGML_R172_PAD=N` puts N empty dependent dispatches before every node: a barrier, then `fill_f32` with
  `KX=0`, then a barrier. That is the twin of the ROCm PAD of section 4m.

**What a token records.** A Vulkan decode token is a 142-node graph and a 2938-node graph on Vulkan1, then a
2509-node graph on Vulkan0. The ROCm count comes from the clr worker log of section 4m (`KernelExecution`
commands per token on the two workers).

| | ROCm | Vulkan |
| --- | ---: | ---: |
| dispatches per token | ~1780 | 2056 (39 + 1084 + 933) |
| serialization points per token | ~1780: every dispatch waits for the previous one | 1440 barriers (30 + ~745 + 665) |
| an empty dependent dispatch, in the model | 1.0-1.3 us | **0.43 us** |

Vulkan issues more dispatches than ROCm, but ~340 fewer of them wait for their predecessor.

**Pricing the Vulkan side.**

| Vulkan | decode | ms per token | per token |
| --- | ---: | ---: | --- |
| default | 104.80 | 9.54 | 2056 dispatches, 1440 barriers |
| a barrier before every node (`SYNC_ALL`) | **96.60** | 10.35 (+0.81) | 2062 barriers: +622, so 1.30 us each |
| `SYNC_ALL` plus an empty dependent dispatch per node (`PAD=1`) | 89.14 | 11.22 (+0.87 more) | +2033 empty dispatches, 0.43 us each |

Forcing Vulkan to serialize every dispatch, as HIP does, takes it to 96.6 t/s, below ROCm's 99.15. Vulkan does
not run the work faster. Its lead comes from letting ~620 independent dispatches overlap, each barrier between two
real nodes being worth ~1.3 us. On top of that, its front-end price for a dependent dispatch is about a third of
HIP's: 0.43 us against 1.0-1.3 us.

**Where the time goes on each card.** Both traces are on: the stamp kernels on ROCm (~6% cost) and
`GGML_VK_TIMELINE=1` on Vulkan. The Vulkan trace takes timestamps at the top and the bottom of the pipe, turns
the H4 replay off and costs ~4% (100.87 t/s). `build_logs/r172-rocm/vtl.py` reads it.

| | ROCm | Vulkan |
| --- | ---: | ---: |
| first card (embeddings, layers 0-20) | 4.89 ms | 4.16 ms |
| second card, after the handoff | 4.98 ms | 4.64 ms |
| between tokens, second card's end to the first card's next big graph | 0.59 ms | 0.90 ms (of which 0.20 ms is Vulkan1's 142-node graph) |
| period | 10.41 ms | 9.70 ms |

ROCm loses 0.73 ms on the first card and 0.34 ms on the second, and wins back 0.31 ms between tokens (PLE first,
section 4j, and K12). The first card's larger loss matches its larger count: 1084 Vulkan dispatches with ~745
barriers, against 933 with 665 on the second.

**What ROCm can do about it.**

- It cannot clear the barrier. The PAL runtime writes the barrier bit into every AQL header (`palkernel.cpp`,
  a constant), and `hipExtAnyOrderLaunch` does not change it (section 4e, case F). Corrected in section 4o:
  the barrier comes from clr's memory-dependency tracking, not from that bit.
- Overlap needs several streams inside the graph. ggml-cuda has that (`GGML_CUDA_GRAPH_OPT=1`, concurrent
  events), but it is off on RDNA4 by default, because of request-start hangs
  (`GGML_CUDA_ALLOW_RDNA4_GRAPH_OPT`), and it only runs with one device. Section 4e also measured independent
  empty kernels over 8 streams as twice as slow. This is a lever with a known risk, not a free one.
- Fewer dispatches remain the safe lever (K7). Each one removed saves the ~1.0-1.3 us front-end price, plus the
  drain when it waited on real work. At ~1.1 us, closing the 0.54 ms gap takes ~500 fewer dispatches, about 28%
  of the ~1780 per token.

## 4o. Node stamps: the time of every launched node, against Vulkan's per-op timings

**The tool.** `GGML_R172_NODE_STAMPS=1` (diagnostic, off by default, `runtime_graph.inc`) captures a one-thread
stamp kernel before every launched node of the big decode graphs. The kernel adds the wall clock since the
previous stamp to the previous node's slot in device memory, so the sums cover every replay without a host
sync. Every 100 replays the host prints the time per token for each node class (the ops from one launched node
to the next, i.e. a fused group), for each layer, the top slots, and one `seq` line per slot.
`build_logs/r172-rocm/ns_shape.py` groups the `seq` lines by op, weight type, rows and K, and compares two logs.
A stamp costs one dependent dispatch, so the run is at ~84 t/s. ROCm1's totals (5.26 ms against 4.89 ms
untraced) put the stamp at ~0.43 us per slot.

**A trap on the second card.** The stamps double the commands per graph. On ROCm0 the clr command builder then
falls behind the GPU near the end of the graph. From about slot 300 the slots are irregular: matvecs appear
2-3x faster than VRAM allows, small ops take 10-30 us, and two late slots absorb ~0.7 ms. ROCm1, which starts
only after its command buffers are built, is clean in every layer (qkvz 45.6-46.8 us in all 16 GDN layers). So
per-op times come from ROCm1 and from the head of ROCm0's graph.

**Per op, ROCm1 against Vulkan.** Vulkan: `GGML_VK_PERF_LOGGER=1`, 50 graphs per block. Its per-op times
include its own timestamps, as the ROCm slots include the ~0.43 us stamp.

| op (one token) | ROCm us | Vulkan us |
| --- | ---: | ---: |
| q8_0 matvec 12288 x 2048 (qkvz) | 46.3 | 46.8-48.0 |
| q8_0 matvec 8192 x 2048 (Q) | 32.0 | 31.5-32.4 |
| q8_0 matvec 2048 x 4096 (ssm_out, attn_output) | 21.2-21.6 | 17.7 |
| q8_0 matvec 260 x 8192 (hc down) | 7.2 | 6.4-6.9 |
| gate/up GLU, experts (q4_K / iq4_xs) | 21.0 / 19.5 | 22.2 / 27.0 (two matvecs + GLU) |
| down, experts q5_K | 15.5, + MUL 2.4 | 14.1 with the MUL fused |
| topk_moe (softmax, argsort, norm) | 6.3 | 3.9-4.3 |
| shared-expert gate, f32 1 x 2048 | 3.15 | 1.8-2.0 |
| FlashAttention, QSA layer | 24.5 (3 kernels, sparse) | 11.3-12.9 (dense, masked) |
| `TOP_K_MASK` | 4.8 | 33-39 |
| `LIGHTNING_INDEXER` | 4.6 | 8.1-8.3 |
| small elementwise (ADD, MUL, SIGMOID, ...) | 2.0-2.5 | 1.1-1.8 |

The big matvecs are level, apart from K=4096. ROCm wins clearly on `TOP_K_MASK` (~150 us per card per token).
The small ops differ by about the dispatch price. FlashAttention is the one large kernel ROCm loses:
`GGML_CUDA_FA_SPARSE=0` (dense) is no better, at 25.6 us, and changes the hash (`a88b4508`). So the QSA attention
on ROCm costs ~10 us more per layer either way.

**Small experiments of this section** (one run each, Qwen4 Q4, L1, two cards):

- `GPU_NUM_MEM_DEPENDENCY=0`: 97.65 against 98.86 (-1.2%), same hashes. The meaning is in the next paragraph.
- `GGML_MMVQ_RDNA4_SHORT_ROWS=2` (one warp per row for every row length), with stamps: +166 us per token on
  ROCm0 and +247 us on ROCm1, mostly the 260 x 8192 hc matvec. The hash changes (`ef3ab6ea`). Not kept.

**Correction to section 4n: where the serialization comes from.** In the PAL backend the AQL packet that
`palkernel.cpp` fills (barrier bit set) is only the dispatch-packet memory that the kernel reads through its
dispatch pointer. The GPU runs PM4 dispatches, and their order comes from `CmdReleaseThenAcquire` barriers
(CS to CS, shader coherence), which clr's `MemoryDependency` inserts before a kernel that touches an
allocation written since the last barrier (`palvirtual.cpp`). The check uses whole allocations, and ggml puts
every intermediate of a graph into one compute buffer, so nearly every kernel gets a barrier.
`GPU_NUM_MEM_DEPENDENCY=0` disables the tracking, which barriers every kernel unconditionally. It costs 1.2%,
so today's count is close to "all". A barrier can only be skipped through `anyOrder` launches with the tracking
disabled. A graph sets `anyOrder` only for fan-out siblings under `DEBUG_HIP_FORCE_ASYNC_QUEUE=1` and
`DEBUG_HIP_FORCE_GRAPH_QUEUES=1` (`hip_graph_internal.hpp`). That is a real but fragile lever, kept for later.
Kernel arguments are not the cost either: clr places them in device memory by default (`HIP_FORCE_DEV_KERNARG`,
`palsettings.cpp`).

## 4p. K16: the MoE tails as epilogues of the one-warp-per-row matvec (+1.7%, bit-exact)

Per layer, the decode token ended the MoE with eight small launches after the expert matvecs:

- routed (F1): `MUL_MAT_ID` down, then `MUL` by the router weights, then the fused 7-`ADD` over the slots;
- shared expert (F2): the q8_0 down matvec, the 1 x 2048 f32 gate matvec, `SIGMOID`, `MUL` (a broadcast, so
  the unary+mul fusion does not take it), and `ADD ffn_out`.

K16 adds an epilogue to the one-warp-per-row MMVQ of K13 (`mul_mat_vec_q_warp_row_epi`, `mmvq.cu`):

- **F1.** A block is one output row and its warp y is slot y. That keeps the warp count and the work per warp
  of the unfused launch (K14 showed that fewer, longer warps lose in the model). Each warp's dot is the
  warp_row dot with the same lane split and reduction. The weighted dots meet in LDS, and lane 0 sums them
  in slot order.
- **F2.** The gate matvec runs first, then the down matvec writes `resid + row * sigmoid(gate)`, with the
  sigmoid expression of `unary.cu`.
- Every product and sum is rounded on its own (`#pragma clang fp contract(off)`), as in the separate MUL and
  ADD kernels, so the result is bit-identical. The matcher (`runtime_graph.inc`) checks the chain, the use
  counts and the aliasing. The kernel reads `ids` and the router weights while it writes the output, so those
  must not overlap. The gate output now runs earlier, so it must not overlap the down's input. A predicate
  confirms that the launch really goes one warp per row (`ggml_cuda_mmvq_warp_row_epilogue_ok`).
- `GGML_CUDA_MOE_TAIL_FUSE=0` turns it off (`1` = F1 only, `2` = F2 only). `GGML_CUDA_MOE_TAIL_TRACE=N` logs
  the first N fused or refused chains.

Coverage per graph capture: F2 fuses 194 of 200 chains. F1 fuses 142 of 200; the rest are refused because the
allocator placed the output over the `ids` tensor, which dies with the down matvec. Those layers keep the old
three launches, which is correct but not yet optimal.

Qwen4 Q4, L1, two cards, interleaved, answers 2/2 and hashes `81a1d561,e8f95fda,745da65c` in every run:

| | decode run 1 | decode run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_MOE_TAIL_FUSE=0` | 98.32 | 98.60 | 98.46 |
| K16 (default) | 100.59 | 99.62 | **100.10 (+1.7%)** |

About 170 fewer launches per token, ~1 us each, as section 4m priced them.

## 4q. K17: two K iterations per pass in the generic MMVQ (+1.1%, bit-exact)

Section 4o found the q8_0 2048 x 4096 matvec at ~21.2 us against Vulkan's 17.7, and level in `test-backend-ops`
(weights hot in cache). In the generic `mul_mat_vec_q` a thread runs `K/64` iterations for q8_0 (2 at K=4096, 4
at K=8192), and with a runtime trip count each iteration's weight loads wait for the previous dot. `#pragma
unroll 2` on that loop keeps the accumulation order and puts two iterations' loads in flight.

The node stamps cannot price it. A stamp touches only its own buffer, so clr puts no barrier before it, and it
fires once the previous kernel's last workgroup has been dispatched. With the unroll, ROCm1's qkvz slot read
23.5 us, beyond what VRAM can deliver, and the drain moved into the next slots. So K17 is judged end to end only
(Qwen4 Q4, L1, two cards, answers 2/2 in every run):

| | decode | hashes |
| --- | ---: | --- |
| K16 | 100.00 / 100.14 | `81a1d561,e8f95fda,745da65c` |
| K16 + unroll 2 (K17) | **101.15 / 101.10** | same |
| K16 + unroll 4 | 99.45 / 100.36 | `2c6f8089,e8f95fda,745da65c` |

Unroll 4 lets the compiler reassociate the partial sums (the first response has a near-tie, section 4l) and is
slower, so K17 is unroll 2, for every column count. In the ngram-v2 lane (verify batches of 2-3 columns) K16+K17
give 97.26 t/s against 95.64 before them, same hashes, while Vulkan gives 98.43 there.

## 4r. K18: the hc segment in three launches instead of six (+2.2%, bit-exact)

Each of the 80 hc segments of a Qwen4 token (two per layer) launched six kernels: the gated `DSV4_HC_POST`,
`RMS_NORM*w`, the 260 x 8192 down matvec, `SCALE->SILU`, the 8192 x 256 up matvec and `DSV4_HC_PRE`. K10 (section
4g) put all six into one persistent kernel and lost to its grid barriers. K18 reuses K10's matcher and its
arithmetic, but as three ordinary launches (`dsv4-hc.cu`, `runtime_graph.inc`):

- **Kernel A**: hc_post + rms_norm*w, one block of 1024 per stream (the layout of `rms_norm_f32<1024>`), with the
  q8_1 copy of xn that the down matvec then reuses (K8/K9).
- **The down matvec** runs as before.
- **Kernel C**: 64 blocks of 32 warps. A warp owns one column of mixed and its four gate rows (one per stream).
  The block first makes the q8_1 copy of `silu(scale*lo + bias)` in LDS, while the gate weights are already in
  flight. Then it runs the four dots, `DSV4_HC_PRE`, and the q8_1 copy of mixed.

**Bit-exactness under `-ffast-math`.** `GGML_CUDA_HC_SEG_VERIFY=1` with `GGML_HIP_DISABLE_GRAPHS=1` now also checks
K18: kernel A writes into scratch before the original nodes run, and kernel C runs into scratch after the original
`DSV4_HC_PRE`, on its real inputs. Both are compared bit for bit. Two traps showed up:

- An unrolled sum may be reassociated, so `DSV4_HC_PRE` keeps the run-time loop over the streams. Kernel A is
  limited to n_embd 2048, where a thread sums only two squares.
- The gate dot on prefetched registers (`vec_dot_q8_0_q8_1_impl`) differed in 3% of the mixed values. The source
  says `(d8_0*d8_1)*sumi`, but the original warp-row kernel compiles it as `(d8_0*sumi)*d8_1`, which was found by
  trying the three orders under `#pragma clang fp reassociate(off)`. That order is now pinned (`hc_gate_dot`). Staging
  the weights in LDS for `vec_dot_q8_0_q8_1` itself is also exact, but costs ~1.5% decode.

The verify run checks 109M values on the two cards with 0 differences, and the hashes never change.

**Aliasing.** About 40% of the segments have xn or res_out on bytes that another block of kernel A still reads
(an input that is dead in the graph once `DSV4_HC_POST` has run). Those segments keep the original hc_post and
rms_norm launches and fuse only the rest: 4 launches instead of 6. Kernel C was never refused.
`GGML_CUDA_HC_SPLIT=0` turns K18 off; `GGML_CUDA_MOE_TAIL_TRACE=N` also logs the K18 decisions.

Qwen4 Q4, L1, two cards, interleaved, answers 2/2 and hashes `81a1d561,e8f95fda,745da65c` in every run:

| | decode run 1 | decode run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_HC_SPLIT=0` | 100.07 | 100.46 | 100.27 |
| K18 | 102.28 | 102.59 | **102.43 (+2.2%)** |

Kernel A alone (diagnostic `GGML_CUDA_HC_SPLIT=2`) was worth ~0.2%; nearly all of the gain is kernel C, which
also replaces the 1024-block up matvec with 64 blocks whose loads are issued before the activation is ready.

**Coverage, from a clr kernel census** (`kern_census.py`, `AMD_LOG_LEVEL=4`): on the second card the
attention-side segments arrive with their gated hc_post chain unfused (it fails its own aliasing check), so K18
also starts at the `RMS_NORM` of a segment: rms_norm runs as before, then the down matvec and kernel C. The same
census showed F1 (section 4p) refused on every layer of that card, because the summed output always lands on
`ids`. Now the quantize launch in front of F1 also copies `ids` and the router weights into a private pool buffer
(`ggml_cuda_q8_side`, `quantize.cu`), and F1 reads that copy. Both are exact (verify 0 of 112M values, hashes
unchanged). Decode is 102.58 / 102.92 against 102.28 / 102.59 before.

## 4s. K19: the GDN conv window in one launch (+1.7%, bit-exact)

In decode, every GDN layer launched three kernels for its short convolution (`build_conv_state_at`,
`src/models/qwen4exp.cpp`):

- `CONCAT` of the 3-column conv state and the new column into a [4, channels] window;
- the `CPY` of the last 3 columns of that window back into the conv-state cache;
- `SSM_CONV` + bias + `SILU` (already fused).

K19 (`ggml_cuda_op_ssm_conv_state`, `ssm-conv.cu`; matcher `ggml_cuda_try_conv_state_fuse`, `runtime_graph.inc`)
runs all three in one launch for one token and one sequence with d_conv 4. A thread reads its three state cells
and its new value, writes the shifted state, and computes its output. The window is never materialized. The
matcher requires that the window has no other reader. The state may be updated in place. Any other overlap
between the state, the new column and the output is refused. `GGML_CUDA_CONV_STATE_FUSE=0` turns it off.

**The sum order is pinned.** The first version changed the first hash (`445c9cd1`). The device ISA of the
generic `ssm_conv_f32<*, 128, 4>` shows why. For its first token, the compiler builds the 4-tap sum as
`fma(x3, w3, b)`, then taps 1, 2 and 0. The fused variant had compiled to taps 0, 1, 2, 3. The fused path now
spells out that order with `fmaf` under `#pragma clang fp reassociate(off)`. The hashes are back to
`81a1d561,e8f95fda,745da65c`.

The device ISA was obtained with the ninja compile command of `ssm-conv.cu` plus `--cuda-device-only -S`.

Qwen4 Q4, L1, two cards, interleaved, answers 2/2 (first pair) and the same first hash in every run:

| | decode run 1 | decode run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_CONV_STATE_FUSE=0` | 102.39 | 103.01 | 102.70 |
| K19 | 104.06 | 104.77 | **104.42 (+1.7%)** |

This saves 60 launches per token (30 GDN layers × 2).

## 4t. K20: the gated norm of a GDN layer in one launch (+0.6%, bit-exact)

`build_norm_gated` is `RMS_NORM -> MUL(w) -> SIGMOID(z) -> MUL`. It ran as `rms_norm_f32<256>` with the weight
fused, then `unary_gated_op_kernel<op_sigmoid>` with the q8_1 copy for the output projection. K20 adds a `do_gate`
epilogue to `rms_norm_f32` (`ggml_cuda_op_rms_norm_gated`, `norm.cu`): `sigmoid(z) * (scale*x*w)` plus the q8_1
copy, with the same block size as the unfused launch.

Two details keep it exact:

- The normalized value passes through an empty `asm volatile`. The gate product is then compiled on an opaque
  operand, as in `unary_gated_op_kernel`, which loads that value from memory. Without the barrier, `-ffast-math`
  could fold the sigmoid factor into the `scale*x*w` product.
- Views and reshapes of `z` sit between the nodes, so the matcher (`ggml_cuda_try_norm_gate_fuse`) skips view-like
  nodes.

`GGML_CUDA_NORM_GATE_FUSE=0` turns it off.

Qwen4 Q4, L1, two cards, interleaved. Answers were 2/2 and the hashes `81a1d561,e8f95fda,745da65c` in the check
run; the first hash was the same in every run:

| | decode run 1 | decode run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_NORM_GATE_FUSE=0` | 104.00 | 103.87 | 103.94 |
| K20 | 105.02 | 104.02 | **104.52 (+0.6%)** |

## 4u. K21: the router and the shared-expert gate in one launch (+0.8%, bit-exact)

Each MoE layer ran two `mul_mat_vec_f` launches on the same activation: the 256-row router and the one-row
shared-expert gate that F2 (section 4p) reads.

K21 adds a `rows2` flag to `mul_mat_vec_f`: blocks past the router's rows switch to the second matrix and its
output. Only the pointer setup changes, so every row runs the code and block size of its own launch
(`ggml_cuda_mul_mat_vec_f_rows2`, `mmvf.cu`).

The gate value is computed long before its own node, where the allocator may still keep other tensors on its
bytes. It is therefore written to a private device buffer, allocated outside graph capture. F2 takes it from
there (`epi_gate_data`). When F2 does not fuse, the gate node runs as before.

`ggml_cuda_try_fuse` may now return -1: "node i was launched alone". `GGML_CUDA_ROUTER_GATE_FUSE=0` turns K21
off.

Qwen4 Q4, L1, two cards, interleaved. The check run had answers 2/2 and hashes
`81a1d561,e8f95fda,745da65c`; the first hash was the same in every run:

| | decode run 1 | decode run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_ROUTER_GATE_FUSE=0` | 103.51 | 104.69 | 104.10 |
| K21 | 105.18 | 104.75 | **104.97 (+0.8%)** |

## 4v. The prompt: per-op stamps, and K22 (GDN prefill, +6.3%, bit-exact)

After K21, decode was ahead of Vulkan (105.13 against 104.80 no-spec, 100.45 against 98.20 with ngram-v2), but the
prompt was not (4486 against 4814 t/s, -6.8%).

**Prompt profiler.** `GGML_R172_PP_STAMPS=N` (diagnostic, off by default) puts the node stamps of section 4o on the
graphs that are not captured, which are the prompt ubatches. Each stamp gets a compute-buffer pointer as a dummy
argument, so clr puts a barrier before it and the stamp fires when the previous node has finished, not merely
dispatched. Every evaluation is read back and summed per launched group, and every N evaluations per device the
host prints `R172 PP dev=D` lines. `build_logs/r172-rocm/pp_diff.py` subtracts two cumulative blocks, so one request
can be cut out; `pp_cmp.py` reads the same lines or Vulkan's `GGML_VK_PERF_LOGGER` blocks.

Two things showed up before the comparison:

- The first hipBLAS GEMM of a new shape costs 0.3-0.5 s once (Tensile setup). It falls in the harness's
  528-token warmup request, not in the measured prompt, so it does not affect the lane numbers.
- On RDNA4 the dense q8_0 prompt matmuls take hipBLAS (`ggml_cuda_should_use_mmq`: q8_0 MMQ only up to 128
  columns). `GGML_CUDA_FORCE_MMQ_RUNTIME=1` gives +4.5% prompt (4487 -> 4687) with answers 2/2, but the first
  response hash changes (`3d7eb493`), so it is not taken here.

The same 16 ubatches (the 7876-token L1 prompt, both cards), device time per op class. ROCm runs with MMQ forced
and the stamps; Vulkan with its perf logger:

| op | ROCm per call | Vulkan per call | ROCm total - Vulkan total |
| --- | ---: | ---: | ---: |
| `GATED_DELTA_NET` (+ state CPY) | 1281 us | 613 us | **+165 ms** |
| hc_post (`SCALE SIGMOID SCALE DSV4_HC_POST`) | 199 us | 100 us | +62 ms |
| `CONCAT` | 249 us | 95 us | +50 ms |
| `MUL_MAT_ID` q4_K up/gate, q6_K down | 772 / 1550 us | 685 / 907 us | ~+80 ms |
| dense q8_0 (qkvz, 4096 x 2048) | 506 / 191 us | 640 / 292 us | -66 ms |
| FlashAttention | | | -22 ms |
| total | | | 2252 against 2067 ms |

(Replaced by the kernel of [R245](R245_delta_net_prompt_kernel.md) on 2026-12-31, `GGML_CUDA_GDN_LANES` is gone.)

**K22: the GDN prefill kernel.** `gated_delta_net_cuda` gives every state column its own wave, so 32 heads x 128
columns make 4096 waves. That is about twice what the two SIMDs per CU hold at once, so the sequential
1024-token loop ran in two rounds. Vulkan's shader uses 8 lanes per column.

`gated_delta_net_lanes_cuda` (`gated_delta_net.cu`) uses L lanes per column, so one wave serves 32/L columns.
Lane p of a column group holds the rows of the original lanes p + L*j:

- Each original lane keeps its own fma chain over its 4 rows.
- `warp_reduce_sum`'s butterfly levels 16 .. L pair original lanes inside one lane, so they run in registers in
  the same order, behind opaque barriers. The levels below L stay shuffles.
- The next token's k, q, v, g and beta are loaded while the current token is computed.
- The kernel runs as one launch instead of the 128-token chunks; the chunks only stored and reloaded the state.

It covers non-KDA, `S_v` 128, n_tokens >= 2, no snapshots, no replay. Other cases keep the old kernel.
`GGML_CUDA_GDN_LANES=4|8|16` picks L (default 8), `=0` turns K22 off. `GGML_CUDA_GDN_VERIFY=1` (graphs not
captured) also runs K22 into scratch and compares its attention output and final state with the old kernel's,
bit for bit. Over the whole run: 0 differing values.

Qwen4 Q4, L1, two cards, same session, hipBLAS route as by default:

| | prompt | decode | hashes |
| --- | ---: | ---: | --- |
| `GGML_CUDA_GDN_LANES=0` | 4586 | 105.58 | `81a1d561` |
| K22, L 8 | 4868 / 4882 | 105.30 / 105.49 | `81a1d561,e8f95fda,745da65c`, answers 2/2 |
| K22, L 4 | 4861 | 105.56 | `81a1d561` |
| K22, L 16 | 4718 | 104.49 | `81a1d561` |
| K22, L 8, ngram-v2 | 4837 | 100.46 | `81a1d561,e8f95fda,745da65c`, answers 2/2 |

That is +6.3% prompt, bit-exact. The ROCm prompt (4868-4882) is now above the last Vulkan figure (4814).

Same session, with answers 2/2 on every lane:

| lane | ROCm prompt | Vulkan prompt | ROCm decode | Vulkan decode |
| --- | ---: | ---: | ---: | ---: |
| no-spec | 4882 | 4819 | 105.49 | 104.94 |
| ngram-v2 (draft acceptance 1/63) | 4837 | 4821 | 100.46 | 98.17 |

## 4w. K23: hc_post and the GDN conv window of the prompt (+1.7%, bit-exact)

Two more prompt kernels at 2x Vulkan's time per call (section 4v):

- `dsv4_hc_post_f32` computed three runtime 64-bit divisions per output element (8.4M per ubatch). The indices
  now come from 32-bit `fast_div_modulo` when the element count fits; the arithmetic is unchanged. 199 -> 118 us
  per call (Vulkan 100). `GGML_CUDA_HC_POST_FD=0` turns it off.
- The prompt `CONCAT(state [3, ch], transpose(x) [n_tokens, ch])` took the generic non-contiguous kernel, which
  reads src1 with a stride of `ch` floats. `concat_f32_dim0_t` moves 32 x 32 tiles through shared memory instead.
  It is a copy: 249 -> 160 us per call (Vulkan 95). `GGML_CUDA_CONCAT_T=0` turns it off.

Qwen4 Q4, L1, two cards, two interleaved pairs; hashes `81a1d561` in every run, and answers 2/2 with the other two
hashes unchanged in the check run:

| | prompt run 1 | prompt run 2 | mean |
| --- | ---: | ---: | ---: |
| both off | 4793 | 4864 | 4829 |
| K23 | 4867 | 4955 | **4911 (+1.7%)** |

The prompt stamps after K23 (same 16 ubatches, default hipBLAS route for dense q8_0) total 2110 ms against
Vulkan's 2067. The largest remaining differences are all MoE MMQ, ROCm against Vulkan per call:

| type | ROCm | Vulkan |
| --- | ---: | ---: |
| q4_K up/gate | 786 us | 685 us |
| q6_K down | 1582 us | 907 us |
| q5_K up/gate | 855 us | 764 us |

`CONT` (+19 ms) and `DSV4_HC_PRE` (+16 ms) follow.

## 4x. K24 and K25: the prompt matmuls (+6.9%, quality gate closer to upstream; new first hash)

**K24: expert tiles.** The expert (ids) MMQ picks its tile width as if every token could go to one expert
(`ncols_max` = n_tokens), so a 1024-token ubatch gets 128-wide tiles. With 256 experts and 8 used, an expert sees
~32 tokens, so three quarters of each tile's MMA work is empty. `test-backend-ops perf`, n=1024, spread routing:

| type | 128-wide (default) | 64-wide | 48-wide | Vulkan |
| --- | ---: | ---: | ---: | ---: |
| q4_K m=512 k=2048 | 1055 us | 760 us | 711 us | 761 us |
| q5_K m=512 k=2048 | 1088 us | 781 us | 729 us | 803 us |
| q6_K m=2048 k=512 | 1856 us | 1201 us | 1080 us | 965 us |
| iq4_xs m=512 k=2048 | 990 us | 696 us | 654 us | 806 us |

`GGML_CUDA_MMQ_ID_VERIFY=N` (diagnostic, graphs not captured) runs every expert product a second time with tile
width N and compares the bits:

- 48 and 32 differ from 128 everywhere.
- 64 matches 128 in `test-backend-ops` for all four types. In the model only q6_K matches. q4_K, q5_K and iq4_xs
  differ by 1-3 ulp, but only in the columns 64..127 of hot experts. The 128-wide kernel compiles its upper half
  in another order than its lower half, so no narrower tile can reproduce it.

So K24 takes 64-wide tiles when the default is 128 and the average is <= 32 tokens per expert. It covers q4_K,
q5_K, q6_K and iq4_xs on RDNA4. `GGML_CUDA_MMQ_ID_X64=0` turns it off; `=1` keeps only q6_K, which is
bit-identical. `GGML_CUDA_MMQ_ID_X=N` forces a width (probe).

**K25: dense q8_0 by MMQ.** On RDNA4, upstream #18537 sends q8_0 to MMQ only up to 128 columns; prompt ubatches
went to dequant + hipBLAS. MMQ is faster in every measured shape at 512 and 1024 columns:

- `test-backend-ops`: 4096x14336 n=512, 996 -> 729 us; 10240x5120 n=1024, 1705 -> 1202 us.
- Qwen4 dense prompt matmuls: 5-47% per call.

`ggml_rdna4_q8_0_mmq_max_ne11()` is now 1024; `GGML_MMQ_RDNA4_Q8_0_MAX_NE11` overrides it.

**Quality.** Both change the response hash. The D171 gate is wikitext-2, 3 x 16384 tokens, KV f16, KLD against an
upstream base written in the same session (`build_logs/r172-rocm/quality_k24.ps1`, `quality_k25.ps1`). The old
routing reproduces the R173 numbers to the last digit, which also confirms that K16-K23 do not change the prompt
path.

| model | routing | mean KLD | PPL(Q)/PPL(base) | RMS dp | same top p |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | old | 0.019713 | 0.998595 | 3.933% | 94.408% |
| Qwen4 Q4 | K24 only | 0.019371 | 1.000008 | 3.852% | 94.474% |
| Qwen4 Q4 | all q8_0 by MMQ only | 0.018062 | 0.998962 | 3.745% | 94.555% |
| Qwen4 Q4 | K24 + K25 (new default) | **0.018027** | 0.997457 | 3.656% | 94.661% |
| Qwen4 Q4 | Vulkan fork (R173) | 0.018286 | 1.000725 | 3.854% | 94.620% |
| Qwen3.8-27B | old | 0.001397 | 1.002892 | 1.237% | 99.133% |
| Qwen3.8-27B | K24 + K25 | **0.001081** | 1.002030 | 1.070% | 99.133% |

The new routing is closer to upstream on both models: MMQ quantizes the activations to q8_1 as upstream's Vulkan
prompt path does.

Qwen4 Q4, L1, two cards, two interleaved pairs. Decode is unchanged. Answers were 2/2 in the check run, with the
record hashes `e8f95fda,745da65c` unchanged; the first hash is now `1146c37b` (the same in both runs):

| | prompt run 1 | prompt run 2 | mean |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_MMQ_ID_X64=1;GGML_MMQ_RDNA4_Q8_0_MAX_NE11=128` | 4992 | 4926 | 4959 |
| K24 + K25 | 5288 | 5311 | **5299 (+6.9%)** |

## 4y. G5 on ROCm: the indexer reads its keys through the gather indices (L3 decode +2.2%, bit-exact)

**Where L3 was behind.** At L3 (64K prompt) ROCm decode was behind Vulkan's in the same session: 95.49 against
101.29 t/s, with the prompt at 4788 against 4937. The node stamps (decode, `GGML_R172_NODE_STAMPS=1`) and Vulkan's
perf logger (`pp_cmp.py --decode`) agree on most matvecs per call. The clear difference is a node Vulkan does not
run at all: every indexer layer gathers all pooled keys of its cache into f32 (`GET_ROWS q8_0`, 128 x 16128),
32-35 us per call, 5 calls per device per token. Vulkan reads the q8_0 rows through the gather indices instead
(D165 G5, `ggml_vk_find_li_gather`).

**Port.** The three CUDA indexer kernels (`lightning-indexer.cu`) take an optional `K_idx`. Key `i` is then row
`K_idx[i]` of the cache view, and without it the old address is used. `ggml_cuda_li_gather_build`
(`runtime_graph.inc`) matches the pairs under the Vulkan conditions; the GET_ROWS is not launched and the
indexer calls `ggml_cuda_lightning_indexer_gather`. The kernel family is chosen as for f32 keys (vec, or tile in
the prompt), and only the key type follows the cache. So each key gets the value the GET_ROWS would have written.
`GGML_CUDA_LI_GATHER_FUSE=0` turns it off. `GGML_CUDA_LI_GATHER_VERIFY=1` (graphs not captured) runs the GET_ROWS
and the old indexer into scratch, the gather into the output, and compares bit for bit. Over a whole L3 run
(prompt tiles of 16128 keys x 1024 tokens, every decode token) there were 0 differing values and every index was
in range.

**A bug in the inherited condition.** The first version faulted (`unspecified launch failure`) at the end of
every L3 prompt. Every serializing variant passed:

- `GGML_CUDA_LI_GATHER_VERIFY=1` (syncs around the GET_ROWS, the old indexer and the gather);
- a host sync before the gather, or after it;
- launching the GET_ROWS anyway.

The cause is the allocator. The indices are the scheduler's input copy (`ROCm1#leaf_3#0`, no INPUT flag with one
scheduler copy), and ggml-alloc frees them after their last reader in the graph, which is the GET_ROWS. The
indexer of the last indexer layer of a split (19 on ROCm1, 39 on ROCm0) then got its output allocated over the
indices. In the prompt tile kernel, some blocks read indices that other blocks had already overwritten with
scores. Decode survived because each block reads its own tile of indices before it writes the same tile.

The check "nothing between the GET_ROWS and the indexer writes the rows or the indices" now includes the indexer's
own output. So those two layers keep their GET_ROWS, and the other eight per token read through the indices.
Vulkan's `ggml_vk_find_li_gather` had the same bound (`j < i`). There the overlap occurred in a few decode graphs and
changed a response hash once: V175.
The probe switches used to find it are in `build_logs/r172-rocm/g5_probes.patch`.

**Result.** Qwen4 Q4, two cards, same session; hashes unchanged in every run (`dfe3e1a4` at L3; L1 checks the
answers):

| | L3 prompt | L3 decode |
| --- | ---: | ---: |
| `GGML_CUDA_LI_GATHER_FUSE=0` | 4899 / 4826 | 96.73 / 96.15 (96.44) |
| G5 | 4859 / 4836 / 4828 | 98.42 / 98.74 / 98.55 (**98.57, +2.2%**) |
| Vulkan (same session, before G5) | 4937 | 101.29 |

L1 with G5: no-spec 5320 / 106.46, ngram-v2 5414 / 103.94, answers 2/2 and `1146c37b,e8f95fda,745da65c` in both.

L3 decode is still 2.7% behind Vulkan. From the same stamps, the next candidate is `TOP_K` over the 16128 pool
scores: 33-40 us per call against Vulkan's 18.

## 4z. K26: the decode TOP_K by a bitwise search in registers (L3 decode +1.6%, bit-exact)

**What it replaces.** At L3 every indexer layer selects 512 of 16128 pool scores, one row per decode token,
10 calls per token on the two cards. Rows above 4096 columns took the 10-launch radix select
(`top_k_radix_cuda`): 33-40 us per call in the node stamps, against Vulkan's 18 us. The one-launch radix row
of section 4h, forced to 16128 columns, was no better, because it streams the row four times and its 256 LDS
bins collide on the clustered scores.

**Kernel** (`top_k_bsearch_row<KPT>`, `top-k.cu`):

- One workgroup of 1024 threads per row. Each thread keeps its KPT keys (columns `tid + j*1024`, KPT 2-32) in
  registers as order-preserving `uint32`.
- T, the largest value with at least k keys >= T, is built from the top bit down in 32 steps. Each step counts the
  keys >= `T | bit` with one ballot and a scalar popcount per key, then one LDS add per wave and one barrier.
  Three counters rotate, so no second barrier is needed to clear them.
- The per-thread counts of keys above T and of its ties go through one block scan. The keys above T are written
  in scan order. When the ties exactly fill the k - n_greater places (the usual case), all of them are written
  too. Otherwise a column-ordered pass over memory takes the lowest columns among the ties.
- The set is that of the radix select (every key above the k-th, the lowest columns among its ties). The order
  differs; `ggml_top_k` is unordered, and the multi-launch radix already wrote its keys above T in atomic
  order.

**Two things that cost more than the arithmetic.** Single-row times, `test-backend-ops perf`:

| version | 8064 x 1 | 16128 x 1 |
| --- | ---: | ---: |
| radix select (10 launches) | 42.7 us | 49.8 us |
| unrolled 32-step loop, gather per tile | 18.0 | 97.4 |
| rolled loop, one gather scan | 11.3 | 25.8 |
| + ballot count | **8.4** | **13.0** |

The first version was slower than the radix select at 16128 columns, although its code had no scratch and no
register indexing. Its time grew with the code size: fully unrolled, KPT 8, 16 and 32 were about 9, 16 and
30 KB. A lone workgroup ran much slower than the same workgroup among many: KPT 16 forced on 8192 columns took
54 us on one row, but 22 us on 64 rows. The likely cause is instruction fetch, because the runtime invalidates
the instruction cache at every launch and a single workgroup stalls on each miss. This was not measured
directly. The rolled loop and the single scan fixed most of it.

KPT 32 (17920-32767 columns, contexts above 64K) is still erratic even rolled: 37-43 us on one row, but 56-60 us
on 2-8 rows, against the radix select's 49-55. So the default range ends at 16384 columns. At the other end,
K26 also beats the one-launch radix row: 1984 x 1 (the L1 row) 5.7 against 6.4 us, 4096 x 2 6.6 against 9.2.

**Switches.**

- `GGML_CUDA_TOP_K_BS=0`: off (the radix row up to 4096 columns, the 10-launch radix above).
- `GGML_CUDA_TOP_K_BS_MIN_COLS`: lower bound, default 1025.
- `GGML_CUDA_TOP_K_BS_MAX_COLS`: upper bound, default 16384, at most 32767 (the packed 16-bit scan).
- `GGML_CUDA_TOP_K_BS_MAX_ROWS`: row bound, unlimited by default (K26b below).

**Checks.**

- `test-backend-ops -o TOP_K`: 474/474 with the defaults, with `MIN_COLS=1025` and unlimited rows, and with
  `MAX_COLS=40000` (the KPT 32 template, ties cases included).
- New perf cases: the decode rows at 32K and 64K (8064 and 16128 x 1, k 512).

**Result.** Qwen4 Q4, two cards, same session:

| | L3 prompt | L3 decode | hash |
| --- | ---: | ---: | --- |
| `GGML_CUDA_TOP_K_BS=0` | 4815 / 4822 | 98.73 / 98.38 (98.56) | `dfe3e1a4` |
| K26 | 4829 / 4807 | 100.01 / 100.11 (**100.06, +1.5%**) | `dfe3e1a4` |
| Vulkan (section 4y session, V175 fixed) | 4937-4945 | 100.28-100.64 | `53427b32` |

The fully unrolled first version gave the same hash at 97.76: correct, but slower. L1 with K26: 5282 / 106.24,
answers 2/2, `1146c37b,e8f95fda,745da65c`. L3 decode is now level with Vulkan within 0.5%. The L3 prompt is
still ~2.5% behind.

**K26b: the prompt slices too.** The L3 prompt profile (`GGML_R172_PP_STAMPS=1` against `GGML_VK_PERF_LOGGER=1`)
puts two context-dependent ops behind Vulkan. One is `LIGHTNING_INDEXER` (1024 against 775 us per call). The
other is `TOP_K` over 1024 rows of up to 16128 pools: 372 us per call against 40-195 us. The rows above 128 still
took the 10-launch radix select, which reads the scores about five times. One workgroup per row wins at any row
count (`test-backend-ops perf`, k 512):

| shape | radix select | K26 |
| --- | ---: | ---: |
| 16128 x 1024 | 775 us | **236 us** |
| 8064 x 1024 | 350 | 155 |
| 1984 x 1024 (L1 prompt) | 201 | 97 |
| 8192 x 128 | 81 | 22 |

So K26 has its own row bound, unlimited by default. Same session, hashes unchanged:

| | L3 prompt | L3 decode | L1 prompt / decode |
| --- | ---: | ---: | ---: |
| K26 up to 128 rows | 4829 / 4807 | 100.01 / 100.11 | 5282 / 106.24 |
| K26b, any rows | **4983 / 4972 (+3.2%)** | 100.20 / 100.45 | 5353 / 106.55, answers 2/2 |

A false lead on the way: the profile totals put the f32 MoE router (`MUL_MAT:f32[2048x256]`, hipBLAS) at 345 us per
call against Vulkan's 30. `pp_series.py` (per-evaluation time of one class) showed that 841 ms of it is evaluation 2,
the warmup prompt, where the first hipBLAS GEMM of each device initializes the library. The median is 44 us. The
host side of `hipblasGemmEx` costs 31-35 us per call (`blas_host_probe.patch`), and the legacy pool allocates only
14 times in a whole L3 run (`GGML_TRACE_CUDA_POOL=1`). So compare the prompt profiles from evaluation 3 on
(`pp_diff.py log 0:2:N 1:2:M`; Vulkan `pp_cmp.py --n 1024,774`).

## 4aa. The keepalive backlog: 46 ms on the first token after a long prompt (L3 decode +3.4%, bit-exact)

**Where.** With K26b the steady decode token was level with Vulkan's, and the L3 decode rate was still ~0.5% behind.
`LLAMA_DECODE_TIMELINE=1` and `LLAMA_UBATCH_TIMING=1` located the difference in a single token. The first decode token
after the 64K prompt took 69 ms on ROCm against 30 ms on Vulkan. 47 ms of it was the scheduler switch: the decode
scheduler frees the prompt scheduler's compute buffers (`LLAMA_TG_DROP_PP_SCHED`). `release_probe.patch` timed the
pieces. The 246 MiB prompt buffer took 20 ms to `hipFree` on ROCm1 and 26 ms on ROCm0. The other buffers took
microseconds.

**Cause.** `hipFree` drains the device first. The D145 keepalive thread launches an empty kernel on a private stream
of each device every 50 us. A device that runs a 200 ms prompt ubatch does not run them, so about 4000 queued up
behind every ubatch, and the free waited for them. With `GGML_HIP_KEEPALIVE_US=0` the same frees took 0.01 ms.

**Fix.** The kernels queued per device are capped (`GGML_HIP_KEEPALIVE_MAX_QUEUED`, default 256; 0 restores the old
unlimited queue). The cap does not change the D145 cadence on an idle device: an idle device never reaches it. Two
variants on the way:

| variant | Qwen4 L3 decode | Qwen3.8 L1 decode | why |
| --- | ---: | ---: | --- |
| unlimited (old) | 99.91 / 99.37 / 100.12 / 100.01 | 31.72 / 31.72 / 31.71 / 31.72 | |
| one kernel in flight (stream query) | 102.92 / 102.86 | **28.10 / 28.05** | completion is seen ~1 ms late |
| cap 128 or 512, an event every 16 launches | 103.46 / 103.46 / 103.28 | 31.58 / 31.52 / 31.56 / 31.51 | an event every 0.8 ms |
| cap 128, an event every 64 launches | | 31.74 / 31.72 | |
| **cap 256, an event every 64 (default)** | **103.50** | **31.72** | |

HIP reports a kernel's completion about a millisecond late (the 1.2-1.4 ms event lag of sections 4j and 4m), so "one in flight" cut the
idle cadence to about one kernel per millisecond. D145 had measured that 500 us or more does not keep the front-end
up. The event marks fix that, because the host reads them only at the cap. They still cost something: each record
carries a release fence, and one every 0.8 ms cost Qwen3.8 0.6%. One every 3.2 ms (cap/4) costs nothing measurable.

**Result** (same session; every run bit-exact: L3 `dfe3e1a4`; L1 answers 2/2 with `1146c37b,e8f95fda,745da65c` on
Qwen4 and `c3ac2b93,e8f95fda,745da65c` on Qwen3.8):

| | Qwen4 L3 | Qwen4 L1 | Qwen3.8 L1 |
| --- | ---: | ---: | ---: |
| before (K26b) | 4958 / 100.01 | 5353 / 106.55 | 1943 / 31.71 |
| capped keepalive | 4933 / **103.50** | 5360 / **107.52** | 1926 / 31.72 |
| Vulkan, same day | 4927-4946 / 100.43-100.64 | 4817 / 104.97 | |

ROCm is now ahead of Vulkan on Qwen4 Q4 in both lanes: L3 prompt level and decode +2.9%; L1 prompt +11% and decode
+2.4%.

The first decode token after the 64K prompt is now 24 ms (Vulkan 30). Still open: when a new request starts, the
decode scheduler's buffers are freed (3.5 ms per device). With the keepalive off that takes 0.01 ms, and one kernel in
flight did not help. The likely cause is a fresh keepalive kernel on a device that has just woken; not measured
yet. That is ~7 ms per request, ~0.5% of the L1 prompt time.

## 4ab. D149 handed over a stale KQ mask whenever the mask grew (NaN at `-ub 1..4`; a correctness fix)

**How it showed.** K28 (next section) changes the decode matvec, which the prompt-path KLD gate of D171 never
runs. So the gate was moved to the decode path: `llama-perplexity -ub 1` on Qwen3.8-27B, FA on. On ROCm the first
chunk was right and every later chunk was NaN. The new matvec made no difference: the old one did the same. The Vulkan
fork was fine at `-ub 1` (ctx 1024: PPL 6.524; against upstream, same top 98.92%, RMS dp 0.529%).

Repro matrix (2 chunks; PPL after chunk 1 / 2):

| case | ROCm before | notes |
| --- | --- | --- |
| ctx 256, any switch | right | the mask never grows past one 256-cell tile |
| ctx 512 / 1024, ub 1 or 2, FA on | right / **NaN** | |
| ctx 512, ub 4 | **NaN / NaN** | |
| FA off, or q8_0 KV | NaN with FA on, right with FA off | |
| `GGML_HIP_DISABLE_GRAPHS`, `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_H2D_KERNEL=0`, the GDN/conv/q8 fusion switches | NaN | not these |
| eval callback on every node (scheduler syncs) | right | |
| **`GGML_ROCM_SPIN_HANDOFF=0`** | **right** | the D149 handoff |

**Cause.** Two tensors cross the layer split per ubatch: `l_out` and the KQ mask. For the next run of the source
graph, D149 predicts the handoff put and launches it at the end of that graph. One graph object serves every KV
length. When the mask grew by a 256-cell tile, the prediction recorded at the old size still launched first. The
scheduler's copy did not match it (different size) and launched a standalone put. The destination's get took the
*first* transfer in sequence order, which was the stale one. Every mask row past the old size then came from older
buffer contents, and the correct transfer was later drained into scratch. With FA off the mask is read differently,
so the old bytes happened to do no harm there.

A node-size check on the prediction was tried first and does not work: ggml-alloc places other nodes at the same
address (an `l_out` crossing aliased a dozen nodes of 0-16 KiB), so the size of "the node at this address" means nothing.

**Fix.** Sequence order is the invariant. When the scheduler's copy looks for its prediction, every put of the same
channel that the last source graph launched ahead of the match is consumed first. A drain get into the channel's
scratch goes on the destination stream before the real get is queued. The same helper drains the unrequested
predictions in `ggml_cuda_d149_finalize_last_graph`. This happens before the capacity check, so a buffer regrow can
no longer free a buffer that a launched put still owns.

**Result.** Same matrix (Qwen3.8, 2 chunks):

| case | fixed | `SPIN_HANDOFF=0` | Vulkan fork |
| --- | --- | --- | --- |
| ctx 512, ub 1 | 4.3001 / 6.0999 | 4.3001 / 6.0999 | 4.2957 / 6.1058 |
| ctx 512, ub 2 | 4.2948 / 6.0977 | | |
| ctx 512, ub 4 | 4.2928 / 6.1037 | 4.2928 / 6.1037 | |
| ctx 1024, ub 1 | 3.8588 / 5.3341 | | |

The fixed handoff is identical to the plain copy path. Server lanes (K28 off, `GGML_MMVQ_RDNA4_KQ_WARP_ROW_MIN_ROWS=0`):

- **Qwen3.8 L1:** 1912 / 31.60, answers 2/2. The bench text hash changes from `c3ac2b93` to `50d5eaad`, and
  `GGML_ROCM_SPIN_HANDOFF=0` gives `50d5eaad` too. **`c3ac2b93` (sections 4z and 4aa) was the bug's text.**
- **Qwen4 L1:** 5215 / 106.95, `1146c37b` (unchanged).
- **Qwen4 L3:** 4832 / 102.71, `dfe3e1a4` (unchanged).

The speeds are within the day's noise; the drain runs only once per tile per graph object.

**What else was affected.** Any graph object that runs again after the KV length crossed a tile, at any batch size.
The graph key includes the first node's shape, so each speculative verify length has its own graph object. Each
holds its own prediction from its last run, so verify batches hit the stale put more often than plain decode does.
The ROCm ngram-v2 and MTP acceptance numbers measured before this fix are suspect and have to be measured again.

## 4ac. K28: one warp per row for the dense q4_K / q5_K matvecs (Qwen3.8 decode +5.1%, KLD gate passed)

**Where.** After 4aa, ROCm was ahead of Vulkan on Qwen4, but on the dense control Qwen3.8-27B its decode was
behind: 31.72 against 32.71 (-3%). Per-op timing put the gap in the `q4_K` one-token matvec, which reached only
~470 GB/s (17408 x 5120: 106 us against Vulkan's 85.7). On RDNA4 a one-token MMVQ gives each row a block of
8 warps. A `q4_K` row of K 5120 is 20 blocks, and one 8-warp pass covers 16. So the second pass ran a quarter
full, and every row paid a cross-warp reduction. `GGML_MMVQ_RDNA4_SHORT_ROWS=2` (one warp per row for every type)
brought `q4_K` and `q5_K` close to Vulkan, but made `q8_0` (48 rows: 2.8 -> 7.4 us), `q6_K`, `iq4_xs` and `iq4_nl`
slower.

**Change.** One-token `q4_K` and `q5_K` MUL_MATs of at least 1024 rows use `mul_mat_vec_q_warp_row`, the
one-warp-per-row kernel of K13 (`GGML_MMVQ_RDNA4_KQ_WARP_ROW_MIN_ROWS`, default 1024; 0 = off). This includes the
fused gate/up GLU and the fused bias or residual ADD. The kernel gains the `x_bias` epilogue, added before the GLU
as in `mul_mat_vec_q`. Gate biases and MUL_MAT_ID keep their paths.

**Tests.** `MUL_MAT_VEC_FUSION` 52/52 and `MUL_MAT` 54/54 for `q4_K|q5_K` at MIN_ROWS 1, 1024 and 0.

**Quality.** The summation order changes, so the first response hash of Qwen3.8 changes. The prompt-path KLD gate of
D171 never runs this kernel (the prompt is MMQ). The gate was therefore run at `-ub 1`, where every matmul is a
one-column MMVQ. That run found the 4ab bug first; it was re-run after the fix. Qwen3.8-27B, ctx 1024, 4 chunks,
base = upstream Vulkan (PPL 6.5268):

| | mean KLD | max KLD | 99.9% KLD | RMS dp | same top |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROCm, 8-warp rows (MIN_ROWS=0) | 0.000377 | 0.0540 | 0.00627 | 0.489% | 99.12 +/- 0.21% |
| **ROCm, K28** | **0.000334** | **0.0136** | **0.00572** | 0.493% | 98.78 +/- 0.24% |
| Vulkan fork | 0.000339 | 0.0167 | 0.00685 | 0.529% | 98.92 +/- 0.23% |

K28 is as close to upstream as the Vulkan fork, and closer than the 8-warp rows on mean and max KLD. The same-top
rates are within their errors.

**Result** (same session, after the 4ab fix):

| | Qwen3.8 L1 | Qwen4 L1 | Qwen4 L3 |
| --- | ---: | ---: | ---: |
| K28 off | 1912 / 31.60, `50d5eaad` | 5215 / 106.95, `1146c37b` | 4832 / 102.71, `dfe3e1a4` |
| **K28** | 1916 / **33.21**, `29e677c3` | 5168 / 106.28, `1146c37b` | 4828 / 102.40, `dfe3e1a4` |
| Vulkan (earlier the same day) | 1782 / 32.71 | 4817 / 104.97 | 4927-4946 / 100.43-100.64 |

All answers are 2/2. Qwen3.8 decode is +5.1% and now ahead of Vulkan (+1.5%; prompt +7.5%). Qwen4 is unchanged:
its hashes stay the same, and the speeds are within noise.

## 4ad. K19b: the conv-window fusion also with ngram (the D148 replay layout; bit-exact)

With ngram (or MTP) on, the model keeps the conv history channels first (`build_conv_state_replay_at`): the window
is a TRANSPOSE of a `[nch, 3]` block and the state write is a TRANSPOSE of the tail view. K19 matched only the
token-major cells, so every GDN layer of an ngram decode ran CONCAT, CPY and SSM_CONV+SILU as three launches. The
node-stamp profile of Qwen4 L3 (ngram against plain) showed it as the whole difference: +125 us on ROCm0 and
+178 us on ROCm1 per token, all in CONCAT, `CPY+SCALE+GET_ROWS...` and `SSM_CONV+SILU...`.

`ggml_cuda_op_ssm_conv_state` now takes strides for the state read and write (`ggml_cuda_conv_state_io`): 3, 1 for
the cells, 1, n_channels for the replay history. The matcher accepts both layouts; the aliasing test uses the real
spans. After it the ngram profile is within 17 / 50 us of plain.

| Two cards, ngram-v2 | Qwen4 L1 | Qwen4 L3 | Qwen3.8 L1 |
| --- | ---: | ---: | ---: |
| before (K19 token-major only) | 5037 / 103.90 | 4798 / 97.19 | 1874 / 32.70 (`GGML_CUDA_CONV_STATE_FUSE=0`) |
| **K19b** | 5013 / **105.57** | 4786 / **98.88** | 1890 / **32.89** |
| hashes | `1146c37b` both | `563b48df` both | `29e677c3` both |

All answers 2/2. Plain decode is unaffected: it still takes the token-major branch (L3 `dfe3e1a4`).

## 5. Guardrails

- One sequential owner for the GPUs: no discovery, no second server, no
  `hipMemGetInfo` while a run is active; stop the server gracefully.
- Prepend the SDK `bin` to `PATH` in every shell that starts the server, and
  keep `amdhip64_7.dll`, `amd_comgr.dll` and `rocm_kpack.dll` next to the
  binaries; the driver's `System32` runtime cannot load these kernels
  (`hipErrorInvalidKernelFile`, 218).
- `build-rocm102` is a SHARED build: new strings live in `llama-common.dll`,
  `llama.dll` and `ggml-hip.dll`, not in the exe.
- No full `test-backend-ops` run; only the op families a hypothesis touches.

## 6. Status

- 2026-12-16: lane opened; the gap table of section 1 read off `git log`.
- Phase 0 done: Visual Studio Build Tools 2022 (C++ workload) installed, ROCm
  10.2.0 Python SDK in `../rocm102-venv`, `build-rocm102` built (`llama-server`,
  `llama-bench`, `llama-perplexity`, `test-backend-ops`) with the three SDK DLLs
  beside the binaries. The old binaries of the previous machine are kept in
  `build-rocm102-oldbin-20261211/`.
- Phase 1 done: baseline and controls (section 4a), node census (section 4b),
  and the no-graph two-device crash fixed on the way
  (`ggml/src/ggml-cuda/common.cuh`).
- Regression check of that fix on the normal path (HIP graphs on), Qwen4 Q4 L1,
  answers 2/2 in each run: 4523.6 / 84.09 and 4583.8 / 84.12 against the
  pre-fix baseline 4714.9 / 88.14. The adjacent Vulkan control dropped the same
  way in the same hours (110.82 -> 104.80, -5.4%), so the machine, not the fix,
  moved: the ROCm-to-Vulkan ratio held at -19.8% against -20.5% in the morning.
  The absolute numbers of a given day are therefore only usable inside that day.

- Dispatch priced without instrumentation (section 4b): HIP's existing fusions
  are worth 10.6% of decode and 1.5% of prompt, which promotes K3.
- K3 step 1 done (section 4c): `SCALE -> SILU/SIGMOID` fused on HIP, bit-exact,
  worth +0.5% of decode at L1 and nothing measurable at L3. That result
  demotes K3 from first place: the missing small-op chains are each worth
  fractions of a percent, so they cannot account for the -20%.
- 2026-12-16, section 4d: K4 and K1 answered and closed. Per-shape kernel time
  is level with Vulkan (the output head 859 us against 862); small dispatches
  carry a floor of ~2.3-2.7 us against Vulkan's ~1.1-1.25, HIP graphs are worth
  0.0% so the floor is not the host enqueue, and 1870 dispatches per token times
  that difference is the whole 2.4 ms gap. The lane's question becomes K5: the
  price of a dispatch.
- 2026-12-16, section 4e: K5 closed by microbench. A decode-sized elementwise
  node is 98% dispatch and 2% arithmetic; the floor is the device-side packet
  path (1.1-1.5 us empty), and it does not answer to the barrier bit, the grid
  size, graph replay or extra streams (8 streams are twice as slow). The lane
  continues as K6 (price the custom ops against Vulkan) and K7 (collapse whole
  per-layer tails, since a fused pair is only worth 1.5-2 us).

- 2026-12-16, section 4f: the kernarg placement is ruled out as the floor. K8 (q8_1 reuse) +0.7% and K7
  step 1 (the GDN prologue) +1.1% decode, both bit-exact; decode 84.98-85.59 -> 87.33 t/s at L1.
- 2026-12-16, section 4f: K8 keyed by the producer and K9 (producers write the q8_1 copy) +1.9%,
  bit-exact; decode ~89.4 t/s at L1, quantize launches 395 -> ~82 per token.
- 2026-12-17, section 4g: K10 (the hc segment as one persistent kernel with grid barriers) is bit-exact but
  -4 to -7% decode. A phase profile shows the persistent grid streams the q8_0 weights far slower than the
  matmul launches do. Kept off by default; chains with weight-streaming matmuls are not collapsed further.
- 2026-12-17, section 4h: K6 started. The decode indexer `TOP_K` was 10 launches (~41 us) against Vulkan's
  single ~8 us dispatch. It is now the radix select in one workgroup and one launch (6.5 us), with the same
  selected set and identical hashes, for +1.3% decode at L1. FlashAttention, GDN and SSM_CONV are level with
  Vulkan per call. The L1 token is ~9.7-10 ms of GPU work plus ~1 ms on the host.
- 2026-12-17, section 4i: K11 writes the GDN state straight into the recurrent cache (Vulkan's
  `GDN_STATE_CPY`). It removes 29 copies per token, is bit-exact, and adds +1.5% decode at L1
  (91.3 -> 92.65 t/s).
- 2026-12-17, section 4j: the host millisecond is not host work. ROCm and Vulkan both spend ~0.1 ms
  outside `llama_decode`. On ROCm1 the per-dispatch cost shows up as a 1.2-1.4 ms start delay of the big
  graph, and chunking cannot hide it. K12 copies the small CPU-to-GPU split inputs with a kernel instead of
  a DMA: +3.0% decode (92.1 -> 94.8 t/s), bit-exact, prompt unchanged.
- 2026-12-17, section 4j: the PLE gather is issued first on CUDA/ROCm, so ROCm1 runs one graph per token
  (5 -> 3 splits): +1.1% decode, same hashes. Vulkan keeps the old order, where it is 1% faster. Decode
  is 96.5 t/s against Vulkan's 104.7 (-8%; -15 to -17% at the start of the day).
- 2026-12-17, section 4k: fusing the attention-side hc_post chains despite the overlap is neutral, so it
  was not kept. K13: single-token MoE experts run one warp per row, including the fused gate/up GLU. That is
  +3.6% decode (95.4 -> 98.8 t/s), answers 2/2, and the first response hash changes to `81a1d561`.
- 2026-12-17, section 4l: K14 (rows per warp) and K15 (the down projection quantizes its own input) were
  faster per call or neutral in `test-backend-ops`, but -0.2 to -0.8% and 0% in the model. Both were
  reverted. ROCm 99.4 t/s against Vulkan 105.2 in the same session (-5.5%).
- 2026-12-17, section 4m: resumed after V174, ROCm 99.15 against Vulkan 104.72 (-5.3%). A knockout of the
  expert matvecs in the model costs the same on both backends (gate/up 0.79 against 0.82 ms per token, down
  0.50 against 0.53), so the planned port of Vulkan's weight loading is dropped. No HIP runtime switch helps.
  Stamp kernels correct section 4j: ROCm1 starts 0.27 ms after its launch, not 1.2-1.4 ms. An empty dependent
  dispatch costs ~1.0-1.3 us in the model, so ~1650 launched nodes carry ~1.7-2 ms of a 10.1 ms token, and
  0.59 ms per token pass with neither GPU busy. A kernel boundary does not flush L2.
- 2026-12-17, section 4n: the Vulkan twin. Vulkan records 2056 dispatches but only 1440 barriers per token,
  while every one of ROCm's ~1780 dispatches waits for the previous one. With a barrier before every node,
  Vulkan drops to 96.6 t/s, below ROCm's 99.15. An empty dependent dispatch costs 0.43 us on Vulkan against
  1.0-1.3 us on ROCm. ROCm loses 0.73 / 0.34 ms on the two cards and wins 0.31 ms between tokens. The safe lever
  is fewer dispatches (~500 to close the gap); overlap via streams in the graph is a risky one.
- 2026-12-17, section 4o: node stamps (`GGML_R172_NODE_STAMPS=1`) price every launched node in the model. Against
  Vulkan's per-op timings the big matvecs are level except K=4096 (21.4 against 17.7 us); QSA FlashAttention is
  ~10 us slower per layer (sparse or dense), `topk_moe` ~2 us; ROCm wins `TOP_K_MASK` by ~30 us per layer. The
  ROCm serialization comes from clr's per-allocation memory-dependency barriers, not from the AQL barrier bit.
- 2026-12-17, section 4p: K16 folds the MoE tails into the one-warp-per-row matvec: the routed
  MUL + ADD chain (F1) and the shared-expert sigmoid gate + MUL + ADD (F2). Bit-exact, ~170 fewer launches per
  token, +1.7% decode (98.46 -> 100.10 t/s, two interleaved pairs, answers 2/2, same hashes).
- 2026-12-17, section 4q: K17 unrolls the generic MMVQ K loop by 2: +1.1% decode (100.07 -> 101.13), same hashes.
  Unroll 4 changes the hash and is slower. ngram-v2 lane: ROCm 97.26 against Vulkan 98.43 (-1.2%); no-spec:
  ~101 against 104.7 (-3.5%). The node stamps cannot price kernels that change the dispatch tail.
- 2026-12-17, section 4r: K18 runs the hc segment as kernel A (hc_post + rms_norm), the down matvec and kernel C
  (silu, up matvec, hc_pre): 3 launches instead of 6 (4 where the allocator aliases an input of A). +2.2% decode
  (100.27 -> 102.43), bit-exact by a value-by-value verify. Under -ffast-math the q8_0 dot is compiled as
  `(d8_0*sumi)*d8_1`, so a register copy of it must pin that order.
- 2026-12-17, section 4s: K19 merges the decode GDN conv window (CONCAT + conv-state CPY + SSM_CONV/SILU) into one
  launch: +1.7% decode (102.70 -> 104.42), bit-exact once the compiled 4-tap order (3, 1, 2, 0) is pinned. ROCm is
  now level with the last Vulkan no-spec figure (104.6).
- 2026-12-17, section 4t: K20 fuses the GDN gated norm (RMS_NORM, MUL, SIGMOID, MUL) into one launch: +0.6%
  (103.94 -> 104.52), bit-exact. Census after K19: ~671 + 666 launches per token on the two cards.
- 2026-12-17, section 4u: K21 computes the MoE router and the shared-expert gate value in one `mul_mat_vec_f`
  launch: +0.8% (104.10 -> 104.97), bit-exact.
- 2026-12-18, section 4v: prompt stamps (`GGML_R172_PP_STAMPS`). GDN prefill was 2.1x Vulkan's time per call,
  because the wave-per-column kernel needs two rounds of waves. K22 uses 8 lanes per column with the same reduction
  tree: +6.3% prompt (4586 -> 4868-4882), bit-exact. Still slower than Vulkan per call: hc_post and `CONCAT` (2x).
  MoE MMQ is about 10-70% slower depending on the type.
- 2026-12-18, section 4w: K23 (hc_post indices by 32-bit fastdiv, the prompt conv-window `CONCAT` by
  shared-memory tiles): +1.7% prompt (4829 -> 4911), bit-exact. ROCm is ahead of Vulkan on prompt and decode in
  both lanes. The rest of the prompt difference is MoE MMQ (q6_K down 1.75x Vulkan per call).
- 2026-12-18, section 4x: K24 (64-wide expert MMQ tiles when ~32 tokens per expert) and K25 (q8_0 MMQ up to 1024
  columns on RDNA4): +6.9% prompt (4959 -> 5299). The first response hash changes to `1146c37b` (1-3 ulp in K24,
  q8_1 activations in K25). The D171 KLD gate moves closer to upstream on Qwen4 Q4 (0.0197 -> 0.0180) and
  Qwen3.8-27B (0.0014 -> 0.0011).
- 2026-12-18, section 4y: G5 ported from Vulkan (the indexer reads the q8_0 key rows through the gather
  indices; the GET_ROWS is not launched): L3 decode +2.2% (96.44 -> 98.57), bit-exact. The inherited match
  condition missed the indexer's own output, which ggml-alloc can place over the freed indices; that is fixed
  here, and Vulkan has the same bound.
- 2026-12-18, section 4z: K26, the decode `TOP_K` of 1025-16384 columns by a bitwise search over keys in
  registers (one launch; ballot counts; the loop kept rolled, because a lone workgroup pays for every line of
  code). Perf 16128 x 1: 49.8 -> 13.0 us. L3 decode +1.5% (98.56 -> 100.06), bit-exact. L3 decode is level with
  Vulkan; the L3 prompt is ~2.5% behind.
- 2026-12-18, section 4z (K26b): K26 for the prompt slices too (any row count; 16128 x 1024: 775 -> 236 us).
  L3 prompt +3.2% (~4818 -> 4978), bit-exact; now ahead of Vulkan's 4937-4945 of the same day.
- 2026-12-18, section 4aa: the D145 keepalive queued ~4000 empty kernels behind every prompt ubatch, and the
  `hipFree` of the prompt buffers on the first decode token waited for them (46 ms). The queue is now capped at 256
  per device, read through an event every 64 launches: L3 decode +3.4% (100.01 -> 103.50), L1 +0.9%, Qwen3.8
  unchanged, bit-exact. ROCm is ahead of Vulkan on Qwen4 Q4 in both lanes (L3 level / +2.9%, L1 +11% / +2.4%).
- 2026-12-18, section 4ab: correctness fix in the D149 handoff. A prediction recorded before the KQ mask grew still
  launched, and the destination took that stale transfer (NaN at `-ub 1..4` from the second chunk; wrong mask rows
  in decode and verify batches at tile crossings). Puts launched ahead of the match are now drained in sequence
  order. PPL at `-ub 1/4` is identical to `GGML_ROCM_SPIN_HANDOFF=0`. The Qwen3.8 L1 hash `c3ac2b93` becomes `50d5eaad`
  (the plain-copy result); Qwen4 `1146c37b` and `dfe3e1a4` are unchanged; speed is unchanged.
- 2026-12-18, section 4ac: K28. One-token `q4_K`/`q5_K` matvecs of >= 1024 rows take one warp per row, with the
  GLU and bias epilogues. Qwen3.8 L1 decode +5.1% (31.60 -> 33.21, Vulkan 32.71); new hash `29e677c3`. The `-ub 1`
  KLD gate: mean 0.000334 against 0.000377 before and Vulkan fork 0.000339. Qwen4 is unchanged.

## 7. Paused 2026-12-17: resume playbook

The lane is paused to work on the external one-card report (V174). Nothing is pushed: the R173 rule holds,
so there is no push until ROCm parity is closed.

**Resumed 2026-12-17, section 4m.** The baseline was repeated (ROCm 99.15, Vulkan 104.72). The open hypothesis
below was tested and rejected; the current one is at the end of this section.

**Lane contract.**

- Model: Qwen4-35B-A3B UD-Q4_K_M, level L1 (prompt 7876 tokens), KV f8, ngram off.
- Cards: both, `-dev ROCm1,ROCm0`, through `build_logs/d165-decode/readme_run.ps1 -Preset q4 -NoNgram`.
- Every run checks the answers (2/2) and the three response hashes.
- A/B: at most two interleaved pairs per configuration.
- Vulkan control: `build-vulkan-gcc16`, in the same session.
- The -90 mV undervolt must be active. It is lost after a reboot, so check it before a baseline.

**Baseline at pause** (code of `8a8e456a3`, K13; one run each, same session):

| | prompt | decode | hashes |
| --- | ---: | ---: | --- |
| ROCm | 4554 | 99.40 | `81a1d561,e8f95fda,745da65c` |
| Vulkan | 4739 | 105.18 | `53f05479,e8f95fda,745da65c` |

**Open hypothesis at pause (rejected in section 4m).** The remaining -5.5% is mostly the MoE expert matvecs,
~1.6-2x their Vulkan time per call (section 4k). Rows per warp and inline quantization do not help in the model
(section 4l). The next step is to read how Vulkan's `mul_mat_vec` shader loads the streamed weights, port that
load pattern, and judge it only by an in-model A/B. A side item is the flaky `MUL_MAT iq3_s m=16 k=256` test.

**Artifacts.** They are in `build_logs/r172-rocm/`, which is untracked and exists only on this machine:

- builds and tests: `build.ps1` (ROCm build with the toolchain PATH), `ops_test.ps1` (eval on both cards per
  env config), `perf_mmid.ps1` (expert perf shapes), `mm_flaky.ps1`;
- model A/B: `ab_produce.ps1` (ROCm), `ab_vk.ps1` (Vulkan);
- trace readers: `timeline.py`, `ubtiming.py`, `op_excess.py`, `mm_insitu.py`, `gtl.py` (graph timeline with
  the stamp kernels), `amdlog_bursts.py` (clr worker log);
- one L1 run with extra env and the trace readers: `run1.ps1 -Tag t -EnvExtra 'A=1;B=2' [-Vk] [-Answers all]`;
- microbenches: `dispatch_floor.cpp`, `worker_cost.cpp`, `l2_probe.cpp`;
- `k14_k15_negative.patch`, `r172_resume_ko_pad_probe.patch` (the knockout and the PAD of section 4m),
  `r172_vk_twin_count_sync_pad.patch` (the Vulkan counters, `SYNC_ALL` and PAD of section 4n); `vtl.py` reads
  `GGML_VK_TIMELINE=1`;
- `ns_shape.py <log> [<log B>]`: the node stamps of section 4o by op, type and shape, or the difference of two
  runs; `vkperf1_blocks.txt`: the Vulkan per-op timings of section 4o.

**Open hypothesis after the resume (sections 4m, 4n).** The expert kernels are level with Vulkan in the model,
and ROCm's between-token gap is shorter than Vulkan's. The gap is serialization: ROCm serializes all of its
~1780 dispatches per token at 1.0-1.3 us of front-end each, while Vulkan serializes 1440 of its 2056 at 0.43 us.
The barrier bit cannot be cleared on PAL. So the plan is K7 (whole tails in one kernel): ~500 fewer dispatches
close the 0.54 ms gap. Concurrent streams inside the graph (`GGML_CUDA_GRAPH_OPT`) are the alternative, but they
are off on RDNA4 because of start hangs, single-device only, and slow in the section 4e microbench.

**Resume commands.** Repeat the adjacent baseline before drawing any new speed conclusion:

```powershell
.\build_logs\r172-rocm\build.ps1
cmake --build build-vulkan-gcc16 --target llama-server test-backend-ops -j 16
.\build_logs\r172-rocm\ab_produce.ps1 -Tag resume -Pairs 1 -Var GGML_R172_NOOP -Values 1
.\build_logs\r172-rocm\ab_vk.ps1 -Tag vkresume -Pairs 1 -Var GGML_R172_NOOP -Values 1
.\build_logs\r172-rocm\perf_mmid.ps1 -Configs '-'
.\build-vulkan-gcc16\bin\test-backend-ops.exe perf -o MUL_MAT_ID -b Vulkan0
```

## Next

- After K16 (section 4p), by size, each bit-exact or with a proven-neutral quality check, and judged only in the
  model:
  - more epilogues on the matvecs: the hc `SCALE->SILU` into the 260 x 8192 hc-down matvec (2 per layer),
    `DSV4_HC_PRE` into the 8192 x 256 hc-up matvec (2 per layer), and the GDN `RMS_NORM*w * sigmoid(z)` pair
    (1 per GDN layer);
  - the conv-state `CPY` written by the `CONCAT` kernel (1 per GDN layer);
  - F1's refused layers (~29%): the output lands on `ids`, so the kernel would need a copy of `ids` and the weights
    that the allocator cannot reuse;
  - QSA FlashAttention (~10 us per layer against Vulkan), `topk_moe` (~2 us per layer), the K=4096 q8_0 matvec
    (~3.5 us per call, 40 per token);
  - the barrier lever of section 4o (`anyOrder` siblings with the dependency tracking off), only behind a
    microbench.
- K7 next steps by the run census: the `UNARY MUL ADD SCALE RMS_NORM` layer tail (35 per token: the
  `shared_expert_gate` sigmoid, shexp x gate, the `ffn_out` ADD, the fused `SCALE->SIGMOID->SCALE->
  DSV4_HC_POST` group and the next fused `RMS_NORM·MUL`). `ADD UNARY UNARY` is gone (the GDN prologue
  absorbed it), and the `SSM_CONV RMS_NORM SCALE RMS_NORM SCALE` run (27) is now just `SSM_CONV`.
- K9 remainder: the `SWIGLU` quantize (79 per token). Section 4l showed that letting the down MMVQ quantize
  its own src1 removes the launches for 0%, so this item is closed.
- Closed (section 4m): the expert matvecs are not slower than Vulkan's in the model. A knockout costs the same
  time per token on both backends, so porting Vulkan's weight loading is dropped.
- Done (section 4n): the Vulkan twin. Vulkan pays 0.43 us per empty dependent dispatch and serializes 1440 of
  2056 dispatches; ROCm pays 1.0-1.3 us and serializes all ~1780. Next is a census of which ROCm dispatches
  per layer can be merged, ranked by count. The target is ~500 fewer per token.
- Optional, risky: two-device concurrent streams in the HIP graph (`GGML_CUDA_GRAPH_OPT` is single-device and
  off on RDNA4). Only worth a try if a microbench of fork/join across two streams inside one graph beats the
  serialized chain.
- The 0.59 ms between tokens on ROCm: split it into the host sync wake, sampling, the CPU embedding split and
  ROCm1's first command buffer (0.27 ms, built by the clr worker at ~1.2-1.6 us per command).
- The flaky `MUL_MAT iq3_s m=16 k=256` test (section 4l): find out whether the generic MMVQ or the test
  data produces the NaN.

- **K6** (section 4h): `TOP_K` done. FlashAttention, GDN and SSM_CONV are
  level with Vulkan per call. Still to price: `LIGHTNING_INDEXER`, `DSV4_HC_PRE`,
  `ROPE`+`SET_ROWS`, `FILL`. The `TOP_K` of contexts above 16K tokens is K26 (section 4z) up to 16384 pools
  (64K tokens); longer rows still take the 10-launch radix select (KPT 32 is erratic).
- **The host millisecond** (section 4h) is answered in section 4j: it was not host work, and ROCm1 now runs
  one graph per token. What remains of the gap is GPU time per dispatch.
- **K7:** collapse whole per-layer tails on HIP (the GDN chain, the norm/copy
  tails) into single kernels. Section 4m prices a removed dispatch at ~1.0-1.3 us
  in the model, if the fused kernel adds no work, so only long tails are worth writing. Section 4g limits this to
  the small-data ops between matmuls: a persistent kernel that also streams the
  matmul weights loses more bandwidth than it saves in dispatches.
- K1, K2 and K5 are closed: per-shape kernel time is level with Vulkan (4d), and
  the dispatch floor is the packet path itself - not the barrier, not the grid,
  not the enqueue, and not fixable with more streams (4e).
- K3 remainder, as small change and only when a lane pass is cheap:
  `SIGMOID_MUL`, `SSM_CONV_SILU`, `TOPK_MOE_EARLY_SOFTMAX_NORM`, `MUL_MAT_ID_MUL`
  (`GDN_STATE_CPY` done as K11, section 4i).
- New lead from the skip census: `ROPE + VIEW + SET_ROWS` does not fire on HIP
  (20 + 20 nodes with `skip=0` per token) - find out whether the guard rejects
  it or the pattern never matches. Worth 40 dispatches, so ~0.06 ms.
- Keep the `-dev ROCm1,ROCm0` order control and the WDDM budget difference of
  section 4a as open items of the contract.
