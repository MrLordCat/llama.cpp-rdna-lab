# R172: ROCm decode kernels for Qwen4 (new lane)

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

## Next

- K3: port the D165 G1 fusions to HIP, in the order the census ranks them
  (`RMS_NORM_MUL` and the `hc` scale/sigmoid chain first), each one bit-exact
  against the unfused graph.
- Keep the `-dev ROCm1,ROCm0` order control and the WDDM budget difference of
  section 4a as open items of the contract.
