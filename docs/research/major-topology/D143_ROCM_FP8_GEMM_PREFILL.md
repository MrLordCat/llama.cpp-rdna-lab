# D143: tiled FP8 GEMM for Q4_K prefill on ROCm

Date: 2026-10-03; updated 2026-10-12. Status: **requested-output guard preserves asynchronous submission and passes numeric/PPL gates; 1716.88 vs adjacent 1756.43 prompt tok/s (-2.25%), so model acceleration remains unproven; remaining cold/steady route cost and broader quality gates are open; all diagnostics remain OFF**.
Owner: coordinator. On 2026-10-05 the user authorized autonomous continuation without further approvals. All GPU timing uses both devices; driver and correctness guards remain in force.

## User constraint and current checkpoint

The earlier user requirement was to ask before benchmarks. On 2026-10-05
the user superseded it with: "продолжай дальше ресерч, работай автонмно,
соглосваний не треубется дальше". The coordinator may now proceed through
documented source, build, correctness and performance gates without another
approval question. The user's dual-GPU directive remains mandatory; the
driver-safety and dirty-worktree rules also remain mandatory. Historical
approval records below describe their original scopes.
Read-only source analysis, CPU analysis, documentation and compile-only work
may proceed without launching GPU code. G0a contains source inspection, CPU
arithmetic checks and a frozen profile manifest. After explicit approval,
G0b ran the three baseline/profile servers described below. On 2026-10-04,
the user approved four standalone G1/G2 launches with "пробуй". All four
completed successfully. The subsequent register-v2 plan was approved with
"запускай": device 0 check and point completed, and device 1 was skipped
because device 0 failed the required speed gate. Those records describe the
earlier standalone stage. Later capture, dual-GPU successors and model-level
gates are recorded below. The game hold was lifted on 2026-10-05 when the user
said "гпу свободны можно делать бенчи"; all prepared model gates then ran.

## Question

Can one dominant large Q4_K prefill GEMM run faster by decoding weights into
scaled FP8 tiles and consuming FP8 activations with gfx1201 rocWMMA, instead
of the current large-batch dequantization plus hipBLAS route?

The GGUF weights remain Q4_K. FP8 rounding of decoded weights and activations
changes arithmetic, so keeping the same GGUF does not prove quality parity.
This is a new GEMM route, not an extension of the accepted FP8 KV format and
not a claim of native hardware INT4 x FP8 multiplication.

## Static facts and rejection analogs

Inspected local sources on 2026-10-03:

- `ggml/src/ggml-cuda/mmq.cu`: Q4_K RDNA4 MMQ threshold defaults to 256.
  Its G08 comment identifies the large-batch dequant+hipBLAS route as faster
  on measured Qwen3.8 shapes. Preserve this selector and its rollback.
- The same file now defaults MXFP4 MMQ to 4096, referencing W26 confirmation.
  W23's proposed opt-in is historical, not an unimplemented current switch.
  MXFP4's measured win does not transfer to Q4_K.
- `ggml/src/ggml-cuda/runtime/runtime_compute.inc:457` allocates pooled FP16
  source buffers and calls the weight converter on every eligible Q4_K GEMM.
  Pool reuse is allocation reuse, not a cache of decoded weight values.
  RDNA4 selects FP16 inputs with FP32 accumulation/output by default; FP32
  accumulation is already present and is not the proposed improvement.
- `ggml/src/ggml-cuda/fattn-wmma-f16.cu` already instantiates HIP/rocWMMA
  `float8_t` inputs with FP32 accumulation for native attention phases.
  This proves a local implementation precedent, not GEMM performance.
- G08: changing Q4_K MMQ selection gave +3.29% prompt (r3); it is already
  promoted. W23's broad force-MMQ Q4_K control lost about 3.5% prompt.
- G09: FP16 inputs with FP32 accumulation for selected F32 GEMMs already
  improved prompt by +5.35%; use the accepted route in the baseline.
- G06/G07: Q6_K point wins did not transfer to wall time; their combined
  TTFT ceiling was about 0.95%. Do not start with the LM head by habit.
- D102/D103 describe FP8 attention decode phases. Their phase shares are
  not evidence of prefill GEMM share. D142 remains closed.

References: `../rocm72/05_GGML_GAP_MAP.md` (G06-G09),
`../rdna4-architecture/W23_MXFP4_MMQ_WMMA_I8_PREFILL.md`,
`D098_Q4KM_ROCM_FP8_KICKOFF.md`, `D102_ROCM_FP8_FUSED_BODY_PHASE_CENSUS.md`.

## Locked comparison lane

| Field | Initial contract |
| --- | --- |
| Platform | Windows, ROCm/HIP SDK 7.2, gfx1201, two RX 9070 XT 16 GB |
| Build | G0b uses fingerprinted `build-rocm72`; a later candidate gets a separate D143 build |
| Model | `models/Qwen3.8-27B-UD-Q4_K_M.gguf`; record size and SHA-256 before GPU phase |
| Devices | `-dev ROCm1,ROCm0 -sm layer -ts 1,1`; default output placement |
| Context / batch / ubatch | 49152 / 8192 / 1024 |
| KV / attention / slots | q8_0/q8_0, FlashAttention on, one slot |
| Speculation | `spec=none`; MTP direction stays closed |
| Sampling / output | temperature 0, top_p 1, request seed 42, max 256 output tokens, EOS respected |
| Prompt | frozen bench2 L2 input; record bytes/hash and actual token count |
| Cache / session | cold server, no reuse, no warmup, no prime; thinking and template identical |
| Load | same background load; record it instead of inferring drift causes |

D142's 30609-token, warmed L2 measurements are historical reference only,
not a cold D143 baseline. Freeze the exact runner arguments and prompt before
requesting benchmark approval. Keep steady-session point timing separate
from cold server measurements. Do not change KV to FP8 in the same A/B;
that would conflate GEMM and attention changes.

## Candidate arithmetic and resource model

Use A[M,K] = decoded Q4_K weights, B[K,N] = activations, C[M,N] = A*B.
The first candidate owns one proven hot contiguous 2D Q4_K shape; do not
include mixed Q5_K/Q6_K tensors, decode, LoRA or unproven view layouts.

Start with scaled E4M3 operands and FP32 accumulation. For K group g:

`A8[m,k] = round_f8(A[m,k] / sA[m,g])`
`B8[k,n] = round_f8(B[k,n] / sB[g,n])`
`C[m,n] ~= sum_g sA[m,g] * sB[g,n] * sum_(k in g) A8[m,k] * B8[k,n]`

Handle all-zero groups, finite bounds, saturation and K tails explicitly.
Changing scales between K groups requires rescaling each partial result;
blindly accumulating differently scaled FP8 products into one accumulator
is incorrect. Q4_K's scale/min decoding remains exact before FP8 rounding.
First prove this scaled accumulation on CPU examples, then compile a bounded
rocWMMA point candidate. Group size and tile size are design variables,
not validated choices; 128-element groups are only an initial model.

Resource questions to answer before hardware timing:

- Include activation conversion, max reductions, scale metadata, repeated
  Q4_K unpack, epilogue and scratch allocation in the candidate cost.
- Tiled decoding can repeat weight loads/unpack across N tiles. Quantify that
  penalty rather than counting removal of a global FP16 buffer as a free win.
- The eligible source path materializes FP16 weights per call. For the
  historical G08 17408x1024x5120 shape, the FP16 weight buffer is 170 MiB,
  with 340 MiB of logical write+read traffic; FP16 activations add 10 MiB.
  These are size calculations, not measured DRAM traffic or a current hot-share
  claim. Q4_K payload is 47.8125 MiB; repeated tile unpack can erase the gain.
- An illustrative double-buffered 16x16x128 FP8 staging needs 8192 bytes of
  LDS for the two operands alone. Add raw-weight staging, scale/reduction
  storage, padding and all compiler-reported allocations. Use <=32 KiB as an
  initial occupancy target, not a general HIP hardware limit: G08 traces
  report 65536 bytes available and Q4_K MMQ using 55744-57856 bytes. The
  earlier 32 KiB restriction came from FA topology and cannot be transferred
  blindly to GEMM. Report VGPR/SGPR, scratch and actual occupancy.
- Do not allocate a second full-model FP8 weight copy. Record peak workspace
  and residency at integration; a point probe does not establish model VRAM.
- Confirm matrix FP8 instructions in the gfx1201 object, and verify the
  actual ROCm FP8 encoding/rounding against the existing attention code.

## Gate ladder

| Gate | Work | Required evidence |
| --- | --- | --- |
| G0a, allowed now | static dispatch/math/resource audit | supported shape, scale algebra, compiler/resource plan |
| G0b, approved and complete | fresh cold control plus separate diagnostic profile | per-shape count/time, conversions, hot-route share; untraced wall anchor |
| G1, approval required | focused GPU correctness | CPU decoded reference and current backend comparison; zeros/outliers/tails, errors and saturation counts |
| G2, approval required | end-to-end point A/B | conversion+scales+GEMM+epilogue time on actual shapes, identical allocation/cache policies |
| G3, approval required | bounded default-off runtime and cold lane A/B/A | confirmed route, prompt ms/TPS, decode regression, output and residency evidence |
| G4, approval required | quality and final confirmation | held-out perplexity/logit/task comparisons; r3 only for a promising or borderline candidate |

The approved G0b hardware scope is complete. Prepare a compile-only bounded
point prototype before proposing G1/G2. Request later phases separately unless
they were explicitly included in an approved scope. No FP8 GPU correctness
or point gate has passed, and no runtime implementation is admitted yet.

For route share f and complete point speedup s, model the wall ceiling as
`S_wall = 1 / ((1-f) + f/s)`. Include conversion in s. The provisional
performance screening target is at least 3% cold prompt improvement with
stable controls; this is a research admission target, not an achieved result.
Reject candidates whose modeled ceiling cannot clear it.

Numerical parity and quality must be assessed separately. Report max/RMS
error, saturation, logits and held-out perplexity; output hash agreement on
one greedy prompt is insufficient. A permissible quality-loss budget has
not been established, so no quality-neutral or production-readiness claim
can follow merely from a timing win.

## Implementation boundary and stop rules

The coordinator owns this note and integration. A later approved prototype
gets explicit source ownership: a standalone research probe and a HIP-only,
default-off route for the admitted shape. Other models/devices/shapes retain
the current path. Keep capture, diagnostics and timing out of production.
No broad backend import, model requantization, graph overhaul or MTP work.

Stop at a failed correctness/quality gate, insufficient wall ceiling,
unbounded scratch/residency growth, or unstable adjacent controls. Remove
only this probe's runtime patch, retain evidence and record the decision.
A point win without wall improvement is a bottleneck shift, not promotion.

## Current result and next action

### G0a CPU arithmetic scout

`scripts/research/d143_fp8_gemm_cpu_gate.py` uses stdlib only and reads four
rows of the real `blk.3.ffn_gate.weight` Q4_K tensor (K=5120, M=17408).
Sampled payload: 11520 bytes; no complete model load or backend discovery.
788 self-checks passed: finite FP8 values, format/tie boundaries, a crafted
Q4_K block, zero/small inputs, tails and rejection of non-finite inputs.
The scale counterexample gives 130 with correct per-group rescaling versus
4 when all groups are incorrectly assigned the first group's scale.

Important format boundary, verified from `ggml/src/ggml-cuda/fp8.cuh`:
the persistent repository E4M3 codec clamps at 240, rounds ties up in
magnitude and reserves exponent 15. Native gfx1201 OCP E4M3 supports 448
and uses RNE; 0x78 means NaN to the former decoder and 256 to the latter.
For example 1.0625 encodes to 0x39 versus 0x38. Any native-448 GEMM buffer
must be explicitly private compute storage, never aliased as a repository
F8 KV tensor. Hardware byte/rounding confirmation remains a G1 requirement.

The scout compares FP8 grouped dot products against decoded Q4_K weights
rounded to FP16 and synthetic FP16 activations (high-precision CPU sum).
Four random columns, one zero column and one outlier column are kept apart.
The table reports normalized RMS error for the 16 random-column outputs:

| Format | Group64 | Group128 | Group256 |
| --- | ---: | ---: | ---: |
| repository storage240 | 2.729% | 3.968% | 3.360% |
| native OCP448 model | 3.237% | 4.501% | 3.911% |

Grouped FP32-style accumulation agreed with reconstructed quantized operands
within 4.24e-8 relative to the absolute-product sum. This verifies the scale
algebra, not GPU correctness or model quality. Four sampled rows and
synthetic activations cannot select a production group size or establish a
permissible quality loss. No speed or compiler-resource measurement exists.
CPU report: ignored `build_logs/d143-cpu-gate.json`.

### G0b: three GPU runs approved on 2026-10-03

The user approved control-before -> profile -> control-after and then reported
that the background game had been closed before any arm started. Record the
load as "game closed per user; other background GPU load unmeasured". The
three runs share this reported load condition; no idle-hardware assumption
or comparison with older game-loaded results follows from it.

`scripts/research/d143_prefill_profile.py prepare` performs CPU/file-only
preparation. It freezes a tracked-source context (108945 characters), four
bench2 configs, the fully formed prompt and model/server/DLL/source
fingerprints in ignored `build_logs/d143-g0b/manifest.json`.
This is a new frozen input, not a reproduction of D142's warmed prompt.
Target input size is 31744 tokens; actual token count is unknown until the
approved server run and must be recorded. Max output is 256 with EOS.

- Model SHA-256: `322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`.
- Server SHA-256: `6310e0dacc0c31065f1b8d582afd99f1a00026a2a2eee9e30e0d2a4cc37c6c02`.
- Prompt SHA-256: `a2efbac6ea6db264e79436e2142781085286d87cfd3d561a65feb55333d0baed`.

Requested scope: three sequential cold servers, control-before -> profile ->
control-after, the locked 49K/q8/spec-none lane, no warmup or reuse.
Use the same binary and prompt for all three; no FP8 GEMM runtime is installed.
Controls have inherited trace/route overrides cleared. The diagnostic arm
enables `GGML_TRACE_CUBLAS_SPLIT_DETAIL`, PRE_SYNC, min_ncols=257, and
`GGML_TRACE_CUDA_NODE_TIMING` with SYNC, skip_graphs=4/max_graphs=8.
Its serialized timings are diagnostic and never counted as wall TPS.
Exclude capture=1 from synchronized point claims; separate startup outliers,
raw totals, steady shape medians and the limited node-trace coverage.
Profile fractions are not automatically untraced wall shares or evidence of
hardware utilization; combine counts/resource evidence with the two controls.

The `run --arm ...` subcommand launches GPU work and must not be invoked
until the user approves G0b. Check server/benchmark processes and listeners
in the native terminal immediately before each arm. Fingerprint changes
require preparation/review again. The wrapper verifies prompt hash, fixes
request seed 42 (bench2 otherwise adds shot), records EOS-aware output hashes
and replaces forced-stop fallbacks with graceful signalling and a 120-second
wait. If a server remains alive or any arm fails, stop the series; do not
kill a GPU server or launch the next arm. At approval, no GPU arm had run.

The completed G0b analysis below selects a hot shape and estimates a
screening ceiling before admitting an FP8 kernel prototype. Candidate correctness,
activation capture, quality and point benchmarks are outside this G0b scope.

### G0b measurements: stable controls, mixed quantization is material

All three approved arms completed on 2026-10-03 with the frozen server,
DLLs, sources, prompt and lane. Actual input was **33308 tokens**, not the
31744 target, with 256 output tokens and zero cached input tokens in each
arm. No warmup or prompt reuse ran. The game had been closed per the user
before the first arm; other background GPU load was not measured.

| Arm | Prompt ms | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| control-before | 18754.101 | 1776.0382 | 23.0537 |
| synchronized profile | 38418.155 | 866.9859 | 22.8739 |
| control-after | 18837.120 | 1768.2109 | 23.0440 |

Control prompt throughput drift was **-0.4407%**. Their centered prompt
time was 18795.6105 ms. The profile's slower wall result reflects intrusive
instrumentation and is not an implementation regression or a candidate A/B.
All response-message SHA-256 values matched:
`b3bd5c7c26a3a84ad7be32998f0eb2bafb5d97fb08e2369e4702833b45fe7842`.
This checks the current route with/without tracing, not FP8 arithmetic.
All servers exited gracefully; no GPU server was left running.

The profile recorded 18381 large-GEMM stage rows and 6952 node rows across
graph indices 5..12 on both ROCm devices. All recorded capture flags were
zero. Node coverage is a bounded sample, not the complete prompt. Use node
`total_ms`, not `sync_ms` alone: the synchronized GEMM stages execute inside
the node's enqueue interval, leaving its trailing sync near zero.

| Operation / weight type | Sampled node total ms | Share of serialized node total |
| --- | ---: | ---: |
| MUL_MAT / IQ4_XS | 898.635 | 22.21% |
| MUL_MAT / Q5_K | 775.120 | 19.15% |
| MUL_MAT / Q4_K | 647.833 | 16.01% |
| GATED_DELTA_NET / F32 | 407.810 | 10.08% |
| FLASH_ATTN_EXT / F32 | 149.671 | 3.70% |

The denominator is 4046.759 ms of **serialized node timing**, not the
18795.6105 ms control wall time. The UD-Q4_K_M filename does not mean all
weights are Q4_K: IQ4_XS and Q5_K each account for more sampled matrix time
than Q4_K. A Q4_K-only proof cannot claim coverage of those routes.

Across the full large-GEMM trace, raw stage totals were 4313.777 ms weight
conversion, 2848.099 ms activation conversion and 15327.099 ms GEMM;
22515.952 ms combined, including 18.532 ms allocation time. Conversion is
31.81% of this traced path. These cold totals include initialization and
diagnostic overhead; they are not independent control-wall components.
Q4_K alone accounts for 5281.335 ms, or 23.46% of large-GEMM trace time.

### Selected first point and admission ceiling

Keep **Q4_K M=17408, N=1024, K=5120** as the bounded arithmetic proof.
It appears on both devices with the existing FP16-operand/FP32-compute path.
Shape-local steady medians exclude the first call on each device; raw counts
remain available in the report.

| Device | Raw calls | Weight conversion ms | Activation conversion ms | GEMM ms | Combined ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROCm0 | 480 | 0.391 | 0.150 | 1.519 | 2.059 |
| ROCm1 | 416 | 0.410 | 0.167 | 1.585 | 2.161 |

These are stage medians; their sum need not equal the combined median.
The matching sampled Q4_K output shape accounts for 112 nodes / 236.637 ms,
**5.8476%** of serialized node time. Hypothetically halving its entire path
gives only **3.0118%** improvement in an Amdahl calculation using that sample
share. This is a screening proxy, not a prediction of untraced wall speed.
Halving GEMM alone while leaving conversion unchanged does not halve the
whole route. Therefore a small kernel-only win is insufficient evidence.

Decision: proceed with a compile-only standalone FP8 point prototype before
requesting a separate G1/G2 GPU phase. Its measured budget must include Q4_K
decode, scaling, FP8 packing, GEMM and epilogue. Preserve storage240/OCP448
separation and the CPU correctness reference. Do not integrate a runtime
path from these baseline measurements. Broader prompt speed coverage would
also require independently qualified IQ4_XS/Q5_K conversion paths; do not
silently widen the Q4_K proof.

Reproduce the CPU-only analysis with `scripts/research/d143_profile_summary.py`.
The ignored report is `build_logs/d143-g0b/profile-summary.json`; load and
approval metadata is `load-approval.json` beside it. Raw runs are under
`build_logs/bench/d143-q4-l2-{control-before,profile,control-after}--*`.

Final validation: the CPU artifact/parser checks passed 34 checks, including
20 unchanged frozen-file metadata checks and rejection of non-finite/negative
timings. Python compilation, editor diagnostics and `git diff --check` passed.
The validation itself made zero GPU calls.

### G0c, 2026-10-04: compile-only standalone point prototype

Scope: new research-only exporter and HIP executable, with no backend edit
and no GPU execution. Explicit G1/G2 approval is still required. The export
uses one real Q4_K FFN tensor and deterministic synthetic FP16-rounded
activations; it is neither model activation capture nor model-quality evidence.

Candidate contract: private native OCP E4M3 A/B buffers, row/column scales
per K=128 group, FP32 WMMA partial accumulation and FP32 scaled reduction
between groups. GGML storage240 buffers are never read as native FP8.
The first layout is CTA=128 threads, output tile 32x64, K-group=128. Shared
A/B tiles require 12288 bytes and group-result scratch 8192 bytes: 20 KiB
before any compiler-reported padding. Four wave32 groups each compute two
16x16 output fragments. M/N tails are masked; K must be divisible by the
256-element Q4_K block. The selected 17408x1024x5120 point satisfies it.

The staged baseline decodes the same Q4_K into FP16 and calls hipBLAS
transpose-A/nontranspose-B GEMM with FP32 compute/output. Candidate timing
must include Q4_K decode/scale/FP8 packing, activation rounding/scale/packing,
WMMA and the scaled epilogue. All temporary allocations occur outside both
timed arms; warm point timing is separate from the cold G0b wall anchors.

Before timing, the future GPU run must check small zero/outlier/tail cases,
sample packing/scales against a CPU OCP reference, and compare both GEMM
layouts against scalar references. FP8-vs-FP16 error is reported separately;
passing implementation correctness does not approve a quality-loss budget.
The executable must reject a launch without an explicit GPU-execution flag
before calling any HIP API. Compile/disassembly/resource checks do not pass G1.

#### G0c compile and CPU results

`scripts/research/d143_fp8_gemm_probe.hip` builds as a standalone Windows
HIP executable and device assembly with ROCm 7.2 clang, gfx1201, O3,
C++17 and FP contraction disabled. The binary has not been executed.
Native `v_wmma_f32_16x16x16_fp8_fp8` instructions are present in the device
assembly. Compile-only comparison of the K-loop variants gives:

| K-loop variant | VGPR | SGPR | LDS bytes | Private segment bytes | VGPR/SGPR spills |
| --- | ---: | ---: | ---: | ---: | ---: |
| fully unrolled 8 steps | 118 | 34 | 20480 | 0 | 0 / 0 |
| final, unroll 1 | 102 | 32 | 20480 | 0 | 0 / 0 |

Both execute eight K=16 steps per group with the same accumulation order.
The final assembly has two static WMMA instructions inside that loop; this
does not reduce the executed arithmetic relative to the 16 static instructions
in the unrolled variant. Lower compiler register demand is not a speed claim
or a measured occupancy result. Both packing kernels use 13 VGPR / zero LDS
and zero scratch/spills.

Windows build detail: this HIP driver still emits `-defaultlib:libcmt`
with `-fms-runtime-lib=dll`. Mixing that static CRT with DLL headers caused
missing UCRT imports and then duplicate CRT definitions. The successful
standalone link explicitly uses `-lucrt -Xlinker /nodefaultlib:libcmt` with
the DLL runtime flag. Use the installed 14.44.35207 MSVC headers; do not
change the working backend build. Exact arguments are saved in ignored
`build_logs/d143-fp8-probe/compile-recipe.json`. PE imports include
`amdhip64_7.dll` and `hipblas.dll`; resolve them from the ROCm 7.2 bin path.

`scripts/research/d143_export_point.py` exported the real
`blk.3.ffn_gate.weight` Q4_K tensor: 50135040 bytes, shape K=5120/M=17408.
The 20971520-byte F32 activation file contains FP16-rounded synthetic values
with seed 42, varying K-group gains, one zero column and one outlier column.
The exporter refuses to overwrite an existing input directory.

- Weight payload SHA-256: `9370aaa6733d13d78d5365360a1ad51c031d1a4da56829afeac67696ed354d46`.
- Activation SHA-256: `a923d1d1511c76f2d3faaa95bd879ce866d96576371ab2887b7edaaf073f96de`.

CPU checks verified both hashes and the exact source-GGUF region, zero/outlier
columns, and three thread/tile ownership coverage invariants. Sixteen scalar
outputs were computed from four weight rows and four synthetic columns.
The eight ordinary-column outputs had **1.8341% NRMSE** for grouped OCP FP8
versus the FP16-rounded high-precision dot reference. This small synthetic
sample is not a model-quality or GPU-correctness result. FP8 scales/packing
and WMMA output layout still require G1 on hardware.

This initial probe materializes full private FP8 A/B buffers, not a fused
in-tile Q4 decoder. All declared GPU buffers for the full standalone point
total about **476.625 MiB**, including both candidate/baseline temporaries
and outputs. HIP/hipBLAS workspace and driver allocations are additional
and unmeasured. This is not a production VRAM-neutrality claim.

The compiler/resource report and ten source/binary/input/dependency
fingerprints are in `build_logs/d143-fp8-probe/compile-summary.json`.
CPU references are in `cpu-reference.json`; inputs are in `inputs-v1/`.
Python compilation and source whitespace checks passed. No HIP executable,
model server, GPU discovery or benchmark was launched during G0c.

#### Approved G1/G2 execution, 2026-10-04

The user approved this scope with "пробуй": four sequential process
launches, first `--check` then `--point` on device 0, followed by the same
two launches on device 1. Each check covers four small cases (zeros, M/N
tails, outlier, changing K-group scales). Each full point uses the frozen
17408x1024x5120 real-Q4/synthetic-activation inputs, verifies packing/scalar
references before timing, and runs five alternating-order baseline/candidate
pairs. Timings include both conversions, packing/scales, GEMM and epilogue;
allocations and the initial validation pair are outside the timed pairs.

Verify the frozen files, check that no server/benchmark/discovery is active,
and record current background load; yesterday's game closure is not a fresh
idle guarantee. One owner executes all steps sequentially. Stop at the first
nonzero exit or correctness failure; no next step and no force-kill fallback.
No llama-server, model activation capture, perplexity or runtime integration
is included. The machine-readable plan is
`build_logs/d143-fp8-probe/g1-g2-plan.json`, marked approved. Current GPU
background load is unmeasured; the previous game closure is not assumed
current. The frozen-file check passed for all 10 entries and no server or
probe process was present before starting. All four approved processes have
now exited with code 0; no additional GPU launch followed this scope.

### G1/G2 results: correct implementation, negative point gate

The exact approved order was device 0 check/point, then device 1 check/point.
Each check passed four cases: zeros, M/N tails, outlier and changing K-group
scales. Both full points used the same real `blk.3.ffn_gate.weight` Q4_K
bytes and frozen synthetic FP16-rounded activations, M/N/K=17408/1024/5120.
On each device, sampled FP8 packing bytes/scales and sampled scalar outputs
matched their CPU references (`packing_errors=reference_errors=0`). All
outputs were finite and reported input saturation counts were zero.
These are implementation checks against the specified FP8 arithmetic;
they do not establish equivalence to the original FP16 model computation.

The full point's FP8-vs-FP16 output NRMSE was **3.60076% on both GPUs**.
Small nonzero cases ranged 3.2900-3.7948%; zeros produced zero error. These
synthetic activation results are not a model-quality or perplexity pass.
The earlier 1.83% CPU estimate covered only eight ordinary sampled outputs;
it is not the same statistic as this complete output-matrix NRMSE.

Five alternating-order pairs per GPU were retained, including the first
pair. All device buffers and the initial validation/warmup pair were outside
timing. The table reports independent medians of the four event intervals;
the individual stage medians need not sum to the median total.

| Device / arm | Weight conversion/packing ms | Activation conversion/packing ms | GEMM + group epilogue ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| 0 / FP16 hipBLAS baseline | 0.41850 | 0.05290 | 1.41350 | 1.89301 |
| 0 / grouped FP8 candidate | 0.56208 | 0.03700 | 60.11720 | 60.68979 |
| 1 / FP16 hipBLAS baseline | 0.40516 | 0.05680 | 1.43050 | 1.89420 |
| 1 / grouped FP8 candidate | 0.58162 | 0.02100 | 36.71370 | 37.28088 |

Candidate/baseline total-median ratios were **32.06x slower on device 0**
and **19.68x slower on device 1**. Medians of the five paired slowdown ratios
were 32.04x and 20.09x, respectively. Candidate totals ranged 60.616-63.123
ms on device 0 and 36.936-66.404 ms on device 1. No first-pair outlier was
removed. Device 1 has substantial candidate variability; current clock,
power and background GPU load were not measured. Two device-1 activation
intervals were below 1 microsecond (0.00056/0.00060 ms). Their fine-grained
packing interpretation needs separate timer validation; all reported stage
sums agree with total intervals within 0.00002 ms. The severe whole-point
regression on both devices gives no reason to proceed to a model benchmark.

### Source cost model and decision after G2

The compiled kernel uses native FP8 WMMA, but its naive K-group dataflow is
not a competitive GEMM implementation. For this shape it launches 8704
32x64 CTAs, each processing 40 K128 groups. Each group stages A/B into LDS,
computes FP32 fragments, stores the whole 32x64 partial to LDS, reloads it
to apply row/column group scales, and synchronizes three times. That is
120 barriers per CTA and **5,704,253,440 logical bytes of partial-result
LDS store/reload** over the point. The staged FP8 operands add 4,278,190,080
logical repeated input bytes; cache reuse is unknown. These are source
operation counts, not measured LDS or DRAM bandwidth. The 20 KiB LDS,
102 VGPR and zero-spill compile result did not imply a speed win.

The experiment rejects **this grouped FP8 kernel**, not FP8 instructions in
general. Keep it as an isolated, explicit `--run-gpu` diagnostic; no runtime
hook or default is added. Stop before G3/activation capture/PPL because G2
fails the speed gate. A successor needs a new design that keeps the scaled
partials in registers (with a proven fragment lane/coordinate mapping) and
improves tile reuse and load/compute overlap, or a supported optimized FP8
library path. Merely removing host waits or adjusting this kernel's nearby
unroll factor does not address the observed gap. Any successor must still
include conversion/scaling costs and a separate real-activation quality gate.

Artifacts under `build_logs/d143-fp8-probe/`: `g1-device{0,1}.log`,
`g2-device{0,1}.log`, `g1-g2-summary.json` (all pairs, log SHA-256 values,
source counts) and the approved `g1-g2-plan.json`. These are isolated warm
point records; they are not full-model prompt tok/s or canonical lane wins.

### Register-v2 successor: correctness passed, device 0 speed gate rejected

The user's follow-up "пробуй" starts the successor implementation. A new
hardware scope will be presented after the implementation is reviewable;
the completed four-launch v1 approval is not reused for a changed binary.
The v1 probe and its frozen manifest remain unchanged.

Keep M/N/K, Q4/FP16 rounding, OCP448 packing, K128 scales, CTA 32x64 and
four-wave geometry fixed. Replace the per-group FP32 partial LDS store/reload
with `rocwmma::apply_data_layout<col_major>` and register accumulation.
SDK 7.2's gfx12 accumulator uses RowOrthoInt<16,16,float,16,1> storage:
for a wave lane l and storage element e, row=(l/16)*8+e, column=l%16.
Apply row and column scales at each K group, then store masked final outputs
once. Preserve the A/B staging barriers: two per group, 80 per CTA, with
12 KiB A/B LDS rather than 20 KiB including partials. This removes the
5.70 GB logical partial LDS traffic, but does not prove that its removal
closes a 20-32x gap or fixes the remaining load/MMA pipeline.

CPU proof must cover the complete four-wave tile, unique output ownership,
masked tails and unequal row/column scales across groups. Device compilation
must assert the expected SDK layout and emit native FP8 WMMA without spills.
The new GPU correctness gate will check all small output coordinates,
including a 33x65x512 case spanning all waves/fragments and CTA tails.
Full-point inputs stay frozen and synthetic; model quality is still open.
Add host wall timing to the point to cross-check GPU event totals after the
v1 short-interval anomalies. No runtime/default/backend integration is planned.

#### Register-v2 implementation and validation

New standalone sources: `scripts/research/d143_fp8_gemm_register_probe.hip`,
`d143_fp8_register_coords.h` and `d143_fp8_register_cpu_gate.cpp`. The probe
retains the v1 packing/baseline harness and frozen point inputs, replaces
only the group partial path, checks all coordinates of small outputs, adds
the fifth all-wave/tail case, and reports host wall milliseconds beside
GPU event intervals. The original v1 source, binary, inputs and manifest
were not edited; all ten original frozen entries still verify.

The first device compile rejected an incorrect RowOrthoVW type assumption:
the SDK selects **RowOrthoInt<16,16,float,16,1>**. Its swapped ColOrthoInt
base is row=((threadIdx.x/16)*8)%16, column=threadIdx.x%16, and each lane
stores one contiguous eight-element column vector. The corrected compile
asserts that exact type, VW=8, eight storage elements, wave32 and zero
transaction offset. Native MMA register order is converted by the SDK;
the probe does not reinterpret it as storage order.

The pure C++ CPU gate imports only Windows CRT/system DLLs. It covers all
256 fragment coordinates, five full/tail matrix shapes, and **12,709 scaled
outputs over 40 groups** with unique output ownership. Wrong-row and
last-group-only scale mutations each disagree on all 12,709 outputs. The
gate passed; it validates ownership/scale indexing, not GPU MMA arithmetic
or model quality. No HIP executable was launched.

Host+device gfx1201 compilation passed. The selected kernel's metadata is
72 VGPR, 38 SGPR, **12,288 bytes LDS**, zero private scratch, zero VGPR/SGPR
spills, wave32; native `v_wmma_f32_16x16x16_fp8_fp8` is present. Relative to
v1, VGPR is 102 -> 72 and LDS is 20 -> 12 KiB. Source barriers are 120 -> 80
per CTA; group partial LDS store/reload is eliminated. These resource/operation
changes are not timing evidence. The device-only build has one benign
unused `-fms-runtime-lib=dll` warning; host/CPU builds have no errors.

Artifacts: `build_logs/d143-fp8-register-v2/{compile-recipe.json,
compile-summary.json,cpu-gate.log,d143-register-device.s,
d143-fp8-register-probe.exe}`. The new manifest freezes **19 files**,
including source, coordinate header, CPU gate, SDK layout/transform headers,
binary/ISA, original inputs and runtime DLLs. This compile manifest records
the pre-launch checkpoint with zero GPU executions; completed execution is
recorded separately in `execution-summary.json`.

#### Approved register-v2 G1/G2 gate: at most four launches

The user approved the exact new-binary scope with "запускай" on 2026-10-04.
First device 0 `--check` (five small cases,
all scalar outputs), then `--point` (17408x1024x5120, same frozen real Q4
and synthetic activations, five alternating-order pairs). Include both
conversions/scales, GEMM and group epilogue; allocation/initial validation
pair remain outside timing. Retain every pair and compare host/event totals.

Proceed to device 1 check/point only if device 0 passes correctness and
candidate total-median time is <=90% of the adjacent FP16 baseline with at
least four of five paired wins. Stop before device 1 on failure, unchanged
or insufficient speed, unexpected saturation/NRMSE, or inconsistent total
timers. Point NRMSE should match v1's 0.0360076272 within 1e-6 absolute,
since the changed dataflow preserves the prescribed grouped arithmetic.
Event total exceeding host wall by more than max(0.25 ms, 10% of host wall)
needs investigation; positive host overhead is expected and reported.

Verify all frozen files and fresh process/background-load state; exactly one
sequential hardware owner, no force-kill. No model server, activation capture,
PPL or runtime integration is included. Machine plan:
`build_logs/d143-fp8-register-v2/g1-g2-plan.json` remains the frozen reviewed
proposal, including its original NOT-approved field. The approval is stored
separately in `approval.json` beside it, with the reviewed plan SHA-256.
All 19 frozen files and the plan hash verified before starting; no server or
probe process was active. Current background GPU load is unmeasured and the
previous game closure is not assumed current.

#### Register-v2 measured results and decision, 2026-10-04

Exactly two sequential processes ran on device 0: the five-case correctness
check and the five-pair alternating-order point. Both exited 0. All small
cases passed packing and scalar references with zero saturations, including
all 2,145 outputs of the 33x65x512 all-wave/tail case. The real Q4 weight /
synthetic activation point retained every pair, passed its existing reference
checks, and reproduced v1's NRMSE `0.0360076272`. This is a synthetic
arithmetic result, not a model-quality pass.

Whole-point medians on the same 17408x1024x5120 inputs include weight and
activation conversion/scales, GEMM and the group epilogue. Allocation and
initial validation/warmup remain outside timing:

| Timer, five retained pairs | FP16 baseline ms | Register-v2 FP8 ms | Candidate / baseline |
| --- | ---: | ---: | ---: |
| GPU event total | 1.892270 | 34.339314 | 18.147x |
| Host wall through synchronization | 2.001100 | 34.444099 | 17.213x |

The candidate won **0/5 pairs**; its event totals ranged 34.104801-36.758839
ms. It therefore failed both required continuation conditions (<=0.90 total
ratio and >=4 paired wins). Device 1 check/point was **not launched**.

Candidate iteration 4 reported a negative activation-conversion event
interval (`-0.022120 ms`). This invalidates that short-phase observation;
it is retained and flagged, rather than discarded or used to claim packing
speed. Total event times agreed with phase sums, and no total exceeded host
wall by the prescribed guard. Independent host totals confirm the large
regression. The timing anomaly does not justify additional GPU launches
after the failed speed gate.

Register scaling reduced compile-time VGPR/LDS requirements and removed
partial-result LDS traffic, but the measured whole path remains far slower
than the existing FP16 route. The old v1 device 0 total was 60.689793 ms;
comparison with this 34.339314 ms result is from separate runs with
unmeasured background load, so it is not a controlled v1/v2 speed claim.
No full-model prompt tok/s gain, PPL result or runtime promotion follows.

Decision: **reject register-v2 G2**, retain the standalone opt-in diagnostic
and its frozen inputs/source for reproducibility. A future successor needs
a new dataflow/reuse cost model before another prototype; reducing register
and LDS counts alone did not make either grouped implementation competitive.
The broader FP8 prefill question remains open, with no further hardware
phase authorized by this completed gate.

Artifacts: `build_logs/d143-fp8-register-v2/{g1-device0.log,g2-device0.log,
execution-summary.json,approval.json}`. The execution summary retains all
five pairs, correctness records, the negative interval, median calculations
and log SHA-256 values. `approval.json` binds the user's approval to the
immutable plan hash and records two completed launches / device 1 skipped.
The frozen proposal and both compile manifests remain unchanged.

### Dual-GPU repeat approved 2026-10-05

The user requested a repeat and directed that all future GPU benchmarks use
both GPUs. This supersedes the single-device diagnostic exception in the
earlier plan. Earlier solo results remain historical and are not relabeled
as dual-GPU evidence. The project rule is recorded in `AGENTS.md`.

Repeat scope: one dual-device correctness process, then one dual-device point
process with five alternating FP16/FP8 pairs. No model server, PPL, model
capture or runtime integration. A separate standalone harness preserves the
frozen v1/v2 source and inputs. Both gfx1201 devices are initialized while
idle, then one coordinating process owns the hardware execution.

Point work contract: the same full M=17408, N=1024, K=5120 is split by output
rows into 8704 rows on ROCm1 and 8704 on ROCm0. Each device receives its own
Q4 rows and the same activation matrix; both arms use the identical partition.
Host workers synchronize before each arm and after both devices finish.
The primary timer spans submission and completion on both devices. Preserve
per-device event stages and all five pairs, rather than summing overlapping
device intervals. Upload, allocation and initial correctness/warmup are outside
timing; operand conversions/scales and GEMM are included. Stop on correctness,
non-finite output or saturation failures.

Small checks exercise both devices together with distinct Q4 row ranges,
including full scalar references and the 33x65 tail shard. The full-point
reference sampling and synthetic NRMSE are reported by shard and combined
using their error/reference sums. Row sharding here is a standalone GEMM
work contract, distinct from the production model's layer split. It cannot
establish full-model prompt tok/s or a production scaling claim. Current
background load remains unmeasured; adjacent arms use the same session.

Artifacts: `build_logs/d143-fp8-dual-v2/` with a new frozen build
manifest, user-approval record, dual logs and summary. Existing artifacts
under `d143-fp8-probe/` and `d143-fp8-register-v2/` remain unchanged.

#### Dual-GPU results, 2026-10-05

The separate `scripts/research/d143_fp8_gemm_dual_probe.hip` compiled on
gfx1201. Its packing/GEMM kernel section is byte-identical to frozen v2;
CPU checks verified the complete two-shard weight partition and all 29 old
v1/v2 fingerprints. The new manifest freezes 23 dependencies/artifacts.

Exactly two coordinating processes ran, each using both GPUs concurrently.
All ten small-case records (five per device) passed packing/scalar references
with zero saturations. The tail case checked all 4,290 outputs across both
33x65 shards. Full-point sampled references passed on both 8704-row shards;
combined error/reference sums give NRMSE `0.036007627150226255`, matching v2.
This remains synthetic arithmetic validation, not a model-quality result.

The primary timer covers the common host start before submission through
completion on both devices. It includes conversions/scales and GEMM and
excludes allocation/upload/initial validation. All five alternating-order
pairs are retained:

| Pair | Dual FP16 wall ms | Dual register-v2 FP8 wall ms |
| --- | ---: | ---: |
| 0 | 1.405500 | 19.233101 |
| 1 | 1.212700 | 18.469299 |
| 2 | 1.139900 | 17.692301 |
| 3 | 1.250000 | 17.718300 |
| 4 | 1.125300 | 17.679701 |
| Median | **1.212700** | **17.718300** |

Candidate/baseline ratio is **14.6106x slower**, with **0/5 paired wins**.
Per-device whole-event medians are FP16/FP8 `1.011680/16.399160` ms on
ROCm1 and `1.007470/17.585840` ms on ROCm0. These overlapping intervals
are not added together to compute the dual result. No negative phase events,
stage-sum mismatches or event/host guard violations occurred in this repeat.

Decision: the dual-GPU repeat also rejects register-v2. Both GPUs executed
their half of the same total work; using two devices did not make the FP8
route competitive with the equally partitioned FP16 control. The old solo
and current dual measurements differ in per-device shape, session and
unmeasured background load; no production scaling claim is derived from
their ratio. No full-model candidate benchmark or runtime promotion follows.
Future timed probes must retain a dual-device work contract under the user's
new rule. A different reuse/dataflow cost model remains necessary before a
successor prototype.

Reproduction uses the new binary with `--run-gpu --dual-check`, followed by
`--run-gpu --dual-point <weights.q4k> <activations.f32> 5`; single-device
entry points are absent. Artifacts are `g1-dual.log`, `g2-dual.log`,
`execution-summary.json`, `approval.json` and the compile manifest under
`build_logs/d143-fp8-dual-v2/`. Both processes exited 0 and left no GPU
server/probe running. Log hashes, each device's records and every global pair
are retained in the execution summary.

### Autonomous successor: plain library FP8 with row scales

The v2 source stages 4,278,190,080 logical input bytes per full point from
only 94,371,840 FP8 operand bytes: about 45.3 repeated staged bytes per
operand byte. This is a source count, not measured DRAM traffic, because
cache reuse is unknown. Register/LDS reduction did not resolve the dominant
GEMM interval. The next gate therefore tests an optimized library dataflow,
rather than another nearby tile/unroll change.

Local SDK 7.2 facts: `hipblaslt.dll`, its headers and gfx1201 kernel libraries
are installed under `C:/Program Files/AMD/ROCm/7.2/`. Plain `hipblasLtMatmul`
is distinct from the previously rejected grouped library API (G06).
`hipblaslt.h` marks FP32 K128 vector/block scaling as not supported yet.
Consequently this scout changes arithmetic: one native OCP E4M3 scale per
weight row and per activation column across K, followed by a full-K plain
FP8 GEMM and a row/column scale epilogue. GGUF stays Q4_K and operands are
FP16-rounded before FP8. It does not reinterpret the fork's storage240 KV.
Its rounding error must be reported separately from K128 v2 and eventually
checked on real activations before any runtime use.

Bounded gate: compile a separate dual-only standalone probe; request plain
FP8 algorithms with at most 32 MiB workspace per GPU. If the SDK supplies
no algorithm, retain that capability result and stop the route before point
timing. Otherwise run dual correctness (five small padded/tail cases), then
five alternating-order dual point pairs. Same total 17408x1024x5120 work,
same 8704-row shards and frozen real weights/synthetic activations as the
dual v2 repeat. Both devices run concurrently under one owner. Allocation,
descriptor/algorithm selection, upload and initial validation stay outside
timing; row packing, plain GEMM and scale epilogue stay inside. Baseline is
the same per-arm Q4-to-FP16 plus hipBLAS route. Stop on packing/reference,
non-finite or saturation failures; retain every timing pair and phase.

This gate cannot establish full-model prompt speed or quality. A promising
point result must pass a real-activation arithmetic/quality gate and an
adjacent dual-ROCm production-lane A/B before promotion. New artifacts use
`build_logs/d143-fp8-lt-row/`; all earlier frozen sources and logs remain
unchanged. The user's autonomous instruction covers these bounded gates.

#### Plain library gate and cached-weight follow-up

Both devices supplied native OCP E4M3 plain algorithms (zero workspace).
All five small padded/tail cases per device passed scalar/packing references.
The full synthetic point passed on both shards with combined NRMSE
`0.03668303763653533`, versus K128 v2's `0.0360076272`; the different
rounding contract is explicit and neither is a model-quality pass.

Five whole-point pairs including all packing gave FP16 `1.242300` vs FP8
`1.310700` ms, ratio `1.05506` (5.51% slower), 1/5 wins. On ROCm0, event
phase medians are weight conversion `0.25091/0.58851` ms, activation
conversion `0.0460/0.0244` ms and GEMM(+FP8 scale epilogue)
`0.7855/0.5973` ms, FP16/FP8 respectively. Plain library dataflow removes
the severe v2 GEMM gap, but repeated full-row weight packing dominates.

Follow-up: a separate cached-weight probe preserves this frozen arithmetic
and packs constant A once before timed calls. Run dual correctness and two
five-pair modes: (1) cached FP8 A versus the current transient FP16 baseline;
(2) cached FP8 A versus cached FP16 A. Report one-time preparation separately.
The matched-cache control prevents assigning a caching-only gain to FP8.
Activation packing and GEMM/epilogue remain timed in both modes.

Resource contract: one selected full matrix's FP8 weight cache is 85 MiB
total, 42.5 MiB per row-sharded GPU, plus row scales. A corresponding FP16
cache is 170 MiB total. Production would retain Q4 weights for decode, so
FP8 caching adds resident storage; it is not VRAM-neutral. Do not extend a
cache to the whole model without placement/residency evidence. No runtime
hook or default is added. If cached points are promising, proceed to a real
activation arithmetic gate; full-model speed/quality still needs separate
evidence. New artifacts: `build_logs/d143-fp8-lt-cache/`.

#### Cached pilot result and real-activation gate

Cached correctness passed on both devices. Five dual pairs gave cached FP8
`0.815000` vs current transient FP16 `1.234800` ms (time ratio 0.660026),
5/5 wins. Matched-cache control gave FP8 `0.817000` vs cached FP16
`1.082500` ms (ratio 0.754734), again 5/5 wins. The latter demonstrates a
remaining local FP8 benefit beyond eliminating repeated weight conversion.
Synthetic NRMSE is unchanged at `0.03668303763653533`.

One-time preparation is reported separately: `1.7377` ms dual wall for
FP8-only preparation, `2.0684` ms for preparing both control/candidate caches.
The first profile breaks even after about five repeated calls under these
measured warm-point costs; this is not a cold full-model speed prediction.

Proceed to one isolated real-activation capture using the existing model
library's public evaluation callback, with no source/backend runtime hooks.
Load the same UD Q4_K_M GGUF with ROCm1,ROCm0 layer split, tensor split 1,1,
ctx49152, b8192/ub1024, q8/q8, flash attention and spec-none target context.
Decode only the first 1024 tokens from the frozen G0b prompt. Observe
`blk.3.ffn_gate.weight`'s 5120x1024 F32 input, verify that its Q4 bytes match
the frozen export, and save the finite contiguous activation matrix. The
full model operation uses both GPUs; capture is not a performance baseline.
Finish and free the context/model normally, without a force-kill.

Then run the same dual cached-FP16/cached-FP8 point on that real input, keeping
all five pairs and output-error sums. This tests only one layer and the first
prefill ubatch. NRMSE/cosine evidence there cannot establish generation or
perplexity parity for all prompts/layers. No runtime promotion or whole-model
FP8 cache allocation follows automatically. Artifacts use
`build_logs/d143-real-activation/`.

Real capture succeeded: finite 5120x1024 F32 input, loaded Q4 bytes exactly
matched the frozen export. The real-input cached pair gave FP16 `1.006900`
vs FP8 `0.806300` ms (ratio 0.800775), 5/5 wins, combined NRMSE
`0.03069103134926415`. This arithmetic gate covers one FFN and one first
ubatch, not generation/perplexity parity.

Before drawing a layer-split conclusion, execute one additional dual point
with **two independent full 17408x1024x5120 matrices**, one per GPU, both
using the same real capture. Row-sharded points used 8704 rows per device;
the production layer split owns all 17408 rows on its assigned GPU. The new
gate therefore preserves actual per-device geometry and larger cache footprint
(85 MiB FP8 versus 170 MiB FP16 weights per GPU, plus scales). Both devices
execute concurrently; report global completion and per-device medians.
This doubles the work relative to the row-sharded point and is labeled
replicated full-layer shape. Do not compare its global time as a scaling
ratio against the earlier point. Reuse the frozen arithmetic via a small
dual-only wrapper; retain all five matched-cache pairs. Artifacts:
`build_logs/d143-fp8-lt-full-shape/`.

The full-shape real-input matched-cache pilot passed both references and all
five pairs: dual completion medians FP16 `1.757500` vs FP8 `1.360900` ms,
ratio `0.774339`. Per-device whole-event medians were FP16/FP8
`1.633880/1.214560` ms on ROCm1 and `1.598030/1.148550` ms on ROCm0.
Combined NRMSE remained `0.030691031349399177` on the replicated capture.
This proves a local full-shape benefit, but does not resolve model quality
or the additive resident-weight cost of caching multiple layers.

#### Static row scales, transient FP8 weights: source/build gate

The slower transient variant decodes each weight twice to find a row maximum
and then pack FP8. Weight values are constant, so retain only one FP32 scale
per row, prepared once outside repeated timing. Reuse the existing Q4-to-FP16
converter's 32-thread/256-value mapping to decode each Q4 block once, then
write packed native OCP FP8 vectors. Activation packing, plain library GEMM
and scale epilogue remain unchanged and timed. The FP16 baseline still
includes its own transient weight conversion. Packing/scalar references
must agree with the frozen library row-scale contract.

Only row scales persist: 69,632 bytes (68 KiB) for one full selected matrix;
the 85 MiB FP8 weight buffer remains transient workspace. Compare five dual
row-sharded synthetic pairs, then five dual replicated full-layer pairs on
the real capture. CPU scale preparation is reported separately and is not
a cold-load speed claim. Keep all original sources and manifests immutable;
new artifacts use `build_logs/d143-fp8-lt-static-scale/`.

#### Transient packing results and endpoint guard evidence

The first static-scale binary stopped at the small tail range guard:
normalized weights reached 448.000031, one float ULP above 448, with no
non-finite values. An exact-division compile probe found
`__ocml_div_rte_f32` declared but unavailable at Windows device link time;
it never executed. A weights-only one-ULP correction passed ten small
checks but stopped the synthetic point on the activation range guard
(298 activation violations per device). No point timing was accepted from
either stopped path. Sources, failed builds and diagnostic logs are retained
under `d143-fp8-lt-static-scale{,-exact,-bound}`.

The endpoint successor separately counts and corrects only
`448 < abs(normalized) <= 448.000030517578125` to signed 448 for **both**
operands. Larger overshoots and non-finite input remain fatal. This is an
explicit endpoint rule, not a claim of zero normalization overshoot. All
small packing bytes and scalar outputs passed; large sampled packing/scalar
references passed, every large output was checked for finiteness, and the
complete output-error sums retain the row-scale FP8 rounding contract.
Synthetic-shard NRMSE remains 0.03668303763653533; real-input full-shape
NRMSE remains 0.030691031349399177. Initial full points reported 1,548
synthetic and 2,070 real endpoint corrections across both devices.

CPU-prepared metadata gave synthetic-shard wall medians FP16 1.2054 vs FP8
1.0380 ms (4/5 wins). Three fresh real-input full-shape sessions gave:

| Session | FP16 wall ms | FP8 wall ms | Candidate/baseline | Wins |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2.1662 | 1.8156 | 0.838150 | 5/5 |
| 2 | 2.0938 | 1.7592 | 0.840195 | 5/5 |
| 3 | 2.1463 | 1.8285 | 0.851931 | 5/5 |

Weight conversion, activation conversion, GEMM and scale epilogue are inside
each arm. Only 68 KiB row scales persist per full matrix, but the 85 MiB FP8
weight workspace is still needed during computation. CPU scale construction
costs 1.87 seconds per full matrix, so it requires thousands of calls to
amortize under these warm-point deltas. It is superseded by GPU metadata
preparation below. Evidence: `build_logs/d143-fp8-lt-static-scale-endpoint/`.

#### GPU-only scale metadata preparation: confirmed point result

Before implementation, the bounded successor was to move row-maximum/scale
construction to one GPU kernel using the same FP16-rounded Q4 values and
wave/CTA maximum reduction. Keep no persistent FP8 weight matrix; report
scale preparation separately, and retain conversion inside repeated arms.
The source is `scripts/research/d143_fp8_lt_gpu_scales_probe.hip`.

Ten small dual correctness cases and all three real-input full points passed
packing/scalar references. Both GPUs concurrently compute independent full
17408x1024x5120 matrices on the captured first-ubatch FFN input. This is twice
the total work of the row-sharded point; no cross-shape scaling claim follows.
FP16 and FP8 both convert weights on every call, avoiding a weight-cache
advantage for either arm. The entire repeated path remains timed.

| Fresh session | FP16 dual wall ms | FP8 dual wall ms | Time reduction | Wins | Metadata prepare dual wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.1509 | 1.8351 | 14.68% | 5/5 | 1.8559 |
| 2 | 2.1851 | 1.8074 | 17.29% | 5/5 | 1.9076 |
| 3 | 2.1221 | 1.8057 | 14.91% | 5/5 | 1.8766 |

Scale preparation events are 0.5327-0.5534 ms per device. Dual wall includes
both submissions and completion, including the first metadata launch; it is
about a thousand times shorter than the CPU metadata construction. A warm
median-cost proxy amortizes it after roughly six repeated calls. Allocation,
upload, algorithm selection, correctness/reference checks and teardown remain
outside point timing; this is not a cold model-load claim. Metadata is
69,632 bytes per GPU and the FP8 weight workspace remains 85 MiB per GPU.
No persistent FP8 weight cache is retained.

All 15 global pairs are retained and won. Two short activation event intervals
in session 1 are negative (-0.04406 and -0.03364 ms); they are invalid phase
timing and are not used for attribution. Positive total event intervals pass
the host completion guard. The result uses the shared CPU wall interval from
submission to completion of both devices, not a sum of concurrent events.
Cached pilots also retain three negative empty-weight phases; their global
host records are preserved. Background GPU load was not independently
measured; every comparison uses its adjacent control.

Decision: retain compact GPU scales plus transient plain-library FP8 as a
promising isolated candidate; grouped v1/v2 remain rejected. Real-input
NRMSE is 3.0691% for one FFN on the first 1024-token ubatch. This arithmetic
evidence does not establish generation/perplexity parity or full-model
prompt tok/s. The production lane and model-quality gates remain open.
The standalone result above added no backend hook, default or production model
cache. The separately prepared, default-OFF model hook below has not passed
any GPU model gate and is not a production speed result.

`execution-summary.json` in the cached, real-capture, full-shape, endpoint
and GPU-scales artifact directories retains every per-device pair, shared
global pair, error sum, preparation cost, anomaly and raw-log SHA-256. Input
provenance in those summaries distinguishes the real capture from synthetic
inputs even though legacy harness case/quality labels were frozen. Latest
evidence: `build_logs/d143-fp8-lt-gpu-scales/`. The next bounded production
design must establish Q4 weight lifetime/placement, reusable workspace,
scaled-buffer invalidation, actual selected-layer wall contribution and
quality tolerances before a model-speed or quality promotion.

### Model-level opt-in preparation; GPU execution held during the game

The user requested preparation while a game is active (2026-10-05).
No GPU server, capture, correctness run, discovery or benchmark is launched
in this preparation stage. Compilation and source/CPU checks are allowed.
The earlier autonomous authorization does not override this GPU hold.

Build a HIP-only option `GGML_HIP_D143_FP8_Q4K`, default OFF. The experimental
binary additionally requires `GGML_HIP_D143_FP8_Q4K=1` for only
`blk.3.ffn_gate.weight`, or `=2` for eligible Q4_K FFN gate/up weights.
Limit the route to immutable model-weight buffers, contiguous 2D tensors,
M=17408/K=5120/N=1024, F32 activations/output, default precision, full output
rows and gfx1201. Insert only at the existing FP16/cuBLAS dispatch boundary;
do not redirect MMQ, decode, tail batches, row-split matrices or other types.

Metadata belongs to each backend context/device and is keyed by weight tensor,
buffer and data address. Release it before context streams are destroyed.
Cache only row scales; pack weights/activations on every call using the
standalone arithmetic and one-ULP endpoint policy. Use reusable GGML pool
workspace and an in-place scale epilogue for the unpadded full shape.
Algorithm absence, stream capture or a non-finite/range guard falls back
before FP8 touches the destination. A first correctness-oriented hook reads
guard counters after packing with a stream synchronization; its overhead is
part of the later model timing. Never silently skip that guard for speed.

Capture/replay would bypass the host guard, so use eager execution for this
first experiment. Any future A/B must disable graphs for both control and
candidate; additionally measure the unchanged normal production control to
quantify the eager-lane cost. A point gain cannot establish a production win.

Pending GPU gates after the game ends: public-library model-quality replay
using identical token fixtures/log-probabilities, first the single FFN then
the wider scope; followed by control/candidate/control on the frozen D143
prompt and dual-ROCm 49K spec-none lane. Require finite results and complete
route/guard records; model-quality tolerance and production speed remain
unproven until those gates run. Prepare the exact commands and evidence
manifest without executing them. No default promotion is authorized by the
preparation alone. Record the completion-of-game condition in the resume
checkpoint; on resume run a fresh adjacent baseline first.

Preparation artifacts are under `build_logs/d143-model-prepare/`; the isolated
opt-in build is `build_logs/d143-model-probe/`. The existing `build-rocm72`
profile keeps this option OFF. Use the ordered argument arrays in
`model-gates-plan.json` only after the user says the game is finished.

The first quality fixture is the frozen G0b workload prompt: four 2048-token
perplexity chunks, the same experimental binary for mode 0/1/2/0, and eager
execution for every arm. It is a workload-specific regression screen, not a
standard WikiText score or a long-context quality certification. Predeclare
relative PPL degradation <=1% for each candidate, finite estimates, baseline
before/after drift <=0.5%, positive accepted-route counts and zero numeric or
capture fallbacks. A missed route is an inconclusive gate. Preserve all logs.

Only passing scopes proceed to the frozen 49K prompt lane. Bracket each scope
with a fresh eager mode-0 control, and bracket that sequence with normal
graph-policy controls. Keep request tokens, context source, model, split, KV,
batching, sampling, reuse policy and background conditions identical. Record
output hashes and investigate changed generation separately; the short PPL
fixture alone does not authorize default promotion. Quality checks and all
benchmark arms remain unexecuted while the game hold is active.

See [D143 resume checkpoint](D143_RESUME_PLAYBOOK.md) for the lane contract,
current evidence and the next action.

CPU server/cli/bench, default-OFF ROCm server/bench and the isolated opt-in
server/bench/perplexity all compile successfully. Static PE inspection
confirms `hipblaslt.dll` is imported only by the opt-in `ggml-hip.dll`.
Prepared CLI argument arrays match the current parser and include both GPUs.
No GPU executable ran in that preparation stage. The subsequently authorized
model PPL, generation-hash and performance results follow below.

### Model-level gate completed: reject the current hook for production

The user reported both GPUs free and authorized benchmarks on 2026-10-05.
All 41 preparation fingerprints and the model size/timestamp matched before
execution. Four quality processes and twelve benchmark server processes ran
sequentially, each using ROCm1,ROCm0 layer split. No extra discovery or
standalone timing overlapped them. Background condition is user-reported
GPU availability, not an independently measured utilization trace.

Quality uses four 2048-token chunks from the frozen G0b workload, identical
experimental binary, q8/q8 KV and eager graph policy. This is a regression
screen on one text fixture, not a general quality certification.

| Quality arm | PPL | Change vs control | Accepted FP8 calls | Numeric/capture fallbacks |
|---|---:|---:|---:|---:|
| Control before / after | 12.6064 / 12.6064 | 0% control drift | 0 | 0 |
| One blk.3 FFN gate | 12.6532 | +0.37124% | 8 | 0 / 0 |
| Eligible FFN gate/up | 12.5293 | -0.61159% | 224 | 0 / 0 |

Both candidates pass the predeclared <=1% relative PPL screen. This does not
establish generation parity. The wider route covers 28 eligible Q4_K matrices,
with 13/15 metadata entries on ROCm1/ROCm0; other weight types retain their
existing path.

The production-shape benchmark uses ctx49152, b8192/ub1024, q8/q8, flash
attention, spec=none, fit off, one slot, temperature 0/top_p 1/seed 42,
33308 evaluated prompt tokens, 256 decoded tokens and zero cached tokens.
Every process starts cold with no warmup or reuse. All arms use the same
opt-in binary; mode 0 is the control. Eager policy is identical for candidate
and adjacent controls. Separate normal-policy controls bracket the series.

| Primary arm | Graph policy | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|
| Normal before | Normal | 1779.3675 | 23.0388 |
| Eager before | Eager | 1776.3552 | 22.8993 |
| One FFN | Eager | 1745.0215 | 22.7390 |
| Eager middle | Eager | 1769.3601 | 22.8974 |
| FFN gate/up | Eager | 1151.5185 | 22.7540 |
| Eager after | Eager | 1757.3194 | 22.7780 |
| Normal after | Normal | 1764.8927 | 22.8888 |

Compare each candidate with the arithmetic mean of its two adjacent eager
controls. One FFN loses 1.57013% against 1772.85765 tok/s; the wider scope
loses 34.69673% against 1763.33975 tok/s. Their control drifts are -0.39379%
and -0.68051%. The wider prompt evaluation takes 28.925285 seconds versus
about 18.8-19.0 seconds for its controls. Decode has no material benefit.

The primary bench2 records omit response hashes. A separate five-arm replay
uses the existing D140 hash wrapper, which returns the original response and
leaves the request/EOS contract unchanged. The original seven runs remain
preserved; replay numbers are not substituted for them.

| Hash replay arm | Prompt tok/s | Decode tok/s |
|---|---:|---:|
| Eager before | 1774.1149 | 22.8895 |
| One FFN | 1747.2653 | 22.8974 |
| Eager middle | 1772.5213 | 22.7678 |
| FFN gate/up | 1152.1782 | 22.7033 |
| Eager after | 1754.6675 | 22.7752 |

The replay gives -1.46916% for one FFN and -34.66875% for the wider scope
against their adjacent means. Control drifts are -0.08983% and -1.00725%;
these do not explain the large wider-scope loss. Each series has 32 accepted
calls for blk.3 or 896 for the 28-matrix scope, with zero numeric/capture
fallbacks. The final partial ubatch and decode retain their existing routes.

All three eager control response hashes are identical:
`b3bd5c7c26a3a84ad7be32998f0eb2bafb5d97fb08e2369e4702833b45fe7842`.
One FFN produces
`797a060ff0c9c421b48be36e9141b3d48ae5ad82c0de90c1943ec4a26cdac086`;
the wider scope produces
`c0b9b427db829ea53dfea79400281c49e272f51a41513b53a4e513b6c15fb340`.
Both candidates therefore change greedy generation on the frozen request.
Changed hashes alone do not quantify answer quality, but rule out exact
generation parity for this fixture.

Decision: reject this model hook for production acceleration. Keep the HIP
build option OFF and runtime scope absent by default; the separate binary is
an explicit diagnostic. The earlier 14.68-17.29% standalone GEMM gain remains
valid for that point and does not transfer to model prompt evaluation. No
phase trace was taken inside the model hook, so the measured regression must
not be assigned to one packing/guard/library component without new evidence.
There is no reason to run a longer winning-lane confirmation for these losses.
A successor needs a new, bounded design and fresh model quality/control gates.

Artifacts: `quality-summary.json`, `model-execution-summary.json`, primary
and hash execution records and every raw log under
`build_logs/d143-model-prepare/`; twelve raw bench2 run directories under
`build_logs/bench/`. All twelve were added to canonical BENCH_RUNS,
BENCH_RECENT and BENCH_LANES through the existing canonical writer, preserving
all 531 previous records and separating diagnostic graph/scope lanes.

### Regression diagnosis: bounded phase trace

The user requested further investigation of why the model prototype lost.
Source inspection identifies an unmeasured difference: the model hook copies
three guard counters to pageable CPU memory and synchronizes the stream on
every accepted call; the standalone timed arm did not perform this per-call
readback. Other differences include model dependencies, transient pool
allocation, sequential layer execution and an in-place output epilogue.
None is yet a measured explanation of the 34.7% regression.

Add a default-OFF `GGML_HIP_D143_FP8_TRACE=1` diagnostic to the opt-in hook.
Sample only the first two calls per eligible weight on each device: first
metadata preparation and one reuse. Drain preceding stream work separately
and record that wait. Measure host setup, kernel submission, guard copy,
guard wait, library submission and final completion; record GPU event
intervals for weight pack, activation pack, guard/host gap, GEMM and epilogue.
Keep numeric guards and arithmetic unchanged. Retain negative event intervals
as invalid instead of interpreting them as kernel speed.

The sampled pre/post waits and event records perturb scheduling: traced
request tok/s is diagnostic only, not an A/B speed claim. A remedy suggested
by the trace must subsequently pass a trace-OFF adjacent model comparison
and preserve the guards and numeric/output evidence.

Use a separate diagnostic build/overlay under `build_logs/d143-model-phase/`.
Preserve the previous model binaries and archive the pre-trace header; reuse
only fingerprinted, ABI-compatible core binaries from that build. Compile the
HIP target with the identical opt-in profile and run the complete frozen 49K
model request on both GPUs under one owner. Start with a fresh trace-OFF
control; do not run compilation or extra discovery during GPU measurement.

The first phase series completed four runs and 56 samples (28 cold metadata,
28 reused). Nine samples contain invalid negative event phases; keep them.
Reused host median: local sample 1.79935 ms, guard copy 0.6416 ms, explicit
post-copy wait 0.00195 ms. Separately drained preceding work has median
19.46405 ms. The pageable copy is where most packing completion is observed;
do not add it to GPU packing as an independent overhead estimate.
First library submission on each device also includes cold library cost.

That series is invalid as a throughput A/B: control prompt throughput changes
1735.5199 -> 1535.496 tok/s, decode 22.4372 -> 16.339, and the mode-0 output
hash changes. No causal speed percentage is accepted from it. No GPU fault
is established by the completed requests. Preserve every run and sample.

Next causal probe: a default-OFF `GGML_HIP_D143_FP16_SYNC_CONTROL=2` adds one
stream completion barrier before the ordinary FP16 GEMM for exactly the same
eligible Q4_K FFN weights and shape as mode 2. Arithmetic, conversion and
GEMM remain unchanged. Count all barriers and their host waits. This tests
the scheduling boundary alone without removing the FP8 numeric guard.
Run mode-0 control, synchronized FP16, trace-OFF original FP8, mode-0 control
on both GPUs and the frozen lane. Require <=3% control prefill drift and
equal mode-0 control hashes before interpreting the comparison. A matched
slowdown would establish a barrier cost; phase waiting itself does not.
Use a new frozen overlay build and retain both previous binaries.

### Causal diagnosis completed: the CPU completion barrier reproduces the loss

Eleven additional model requests completed on both GPUs: four phase runs,
four initial barrier-control runs and a bounded three-run repeat. All use
the frozen 33308-prompt/256-decode eager lane described above. The phase
series fails admission because its controls drift -11.5253% and change hash.
The first barrier series also fails the predeclared <=3% drift criterion
(+3.6498%); its barrier-only output differs too. Preserve these records, but
do not use their candidate percentages as an accepted speed comparison.

The three-run repeat passes admission: control drift -1.27269%, the same
control hash on both sides, identical hash for synchronized FP16, 896 counted
barriers and no FP8 calls in that arm. The overlay adds only a stream
completion barrier before the existing FP16 GEMM at the same eligible nodes;
FP16 conversion and GEMM arithmetic remain unchanged.

| Stable repeat | Prompt tok/s | Prompt evaluation ms | Decode tok/s |
|---|---:|---:|---:|
| Ordinary FP16 before | 1792.7215 | 18579.573 | 22.8925 |
| Same FP16 with per-node barrier | 1162.6387 | 28648.624 | 22.7135 |
| Ordinary FP16 after | 1769.9057 | 18819.082 | 22.7229 |

The adjacent control mean is 1781.3136 prompt tok/s. The barrier-only arm
loses **34.73139%** and adds **9949.2965 ms** to prompt evaluation against
the mean control duration. All three output hashes are
`b3bd5c7c26a3a84ad7be32998f0eb2bafb5d97fb08e2369e4702833b45fe7842`.
ROCm1 records 416 barriers and ROCm0 480. Their host waits include already
queued useful work and overlapping device intervals; summing these waits
does not measure additional end-to-end overhead.

This reproduces the original wider FP8 model loss without FP8 arithmetic.
The guard's host readback/completion boundary interrupts asynchronous
submission at every selected FFN instead of letting work remain queued.
An isolated, preallocated GEMM arm omitted that per-call boundary, so its
14.68-17.29% local gain did not describe the model's scheduling cost. The
stable causal comparison supports this as the main regression mechanism;
it does not attribute every millisecond to one API or establish a detailed
unperturbed GPU phase breakdown. Nine negative event samples remain invalid.

No numeric guard was removed and no production route was enabled. The
original experimental binary, both preceding overlays and all raw records
are retained. New artifacts: `build_logs/d143-model-sync-control/`, including
`diagnosis-summary.json`, build fingerprints and repeat execution records;
the 56 phase samples remain under `build_logs/d143-model-phase/`. Successful
diagnostic requests are recorded in separate canonical lanes, with failed
comparison admission and intrusive trace explicitly marked.

The next design must eliminate per-node CPU readback while preserving
numeric admission. Immutable weight validation can be cached with metadata.
Activation flags should remain on the GPU and be checked at an existing
ubatch completion boundary, with output withheld and a correct FP16 replay
or equivalent GPU-side fallback if validation fails. Any replay must also
restore affected state/KV before publication. This is a design requirement,
not an implemented or measured remedy. Changed FP8 generation remains a
separate quality question. A successor still needs quality gates and a
trace-OFF adjacent dual-GPU comparison before promotion.

### Native Windows continuation, 2026-10-09: graph completion guard

The user closed the WSL case and resumed D143 on its existing branch. WSL
S001-S006 remain closed; all work below uses native Windows ROCm, both GPUs
and the original frozen model/lane contract. Repeat adjacent controls before
interpreting a new speed result.

Bounded successor: `GGML_HIP_D143_FP8_GUARD=graph`, default absent, aggregates
unchanged numeric counters in persistent device memory and reads them through
pinned host memory once before a backend graph returns success. Individual
FFN submissions no longer wait on host counter readback. Limit deferral to
the owning device's primary stream, disable phase tracing, use eager graph
policy, and retain the original per-node guard for other dispatches.

The scheduler checks graph status before submitting the next split or
exposing callback results. If counters report nonfinite/range errors, return
GGML_STATUS_FAILED and permanently poison that backend context until it is
recreated. Do not accept a subsequent graph using possibly mutated recurrent
state or KV. This explicit experimental fail-closed contract rejects the
computation; it does not promise automatic FP16 replay. Replay would require
a separate state/KV restoration design. Original per-node fallback remains
available with the guard option absent. FP8 arithmetic and one-ULP policy
must remain identical.

Use at most 128 separate three-counter slots per graph, clearing the array
once and summing downloaded counters into 64-bit host totals. Keeping a
separate slot for each call avoids 32-bit accumulation overflow while leaving
the frozen packing kernels unchanged. Excess calls retain the node guard.

Correctness gate: both devices, matched finite outputs against the original
node guard, actual nonfinite-input rejection and rejection of a second graph
on the poisoned context. Do not benchmark a negative-control request. Then
run the frozen workload PPL screen and a fresh control/candidate/control
model comparison, all on the same isolated binary. Require <=1% relative PPL
degradation, <=0.5% PPL control drift, <=3% model control drift, stable control
hashes, positive verified FP8 coverage and zero numeric rejection. Record
graph-check counts rather than assuming exactly one per ubatch.

No production promotion is automatic. Keep the Windows production option
OFF, retain old binaries and raw fingerprints, and separate diagnostic/quality
evidence from accepted speed comparisons. New artifacts:
`build_logs/d143-model-graph-guard/`.

#### Windows graph-guard gate completed: correctness passes, speed rejected

Five untimed correctness processes used both GPUs concurrently, each running
two complete 17408x1024x5120 GEMMs. Node/graph FP8 outputs match byte-for-byte
on both devices; full FP8-vs-FP16 NRMSE is 0.03069156699. Real Inf and NaN
inputs both return FAILED, and a second finite graph on each poisoned context
also returns FAILED. Negative controls do not publish or benchmark their
outputs. Frozen numeric kernels remain unchanged.

Four frozen workload PPL arms: controls 12.6064/12.6064, node and graph guard
both 12.5491 (about -0.45% vs control). Control drift is zero; each candidate
verifies 224 FP8 calls without numeric/capture fallback. Graph validation uses
16 checks instead of 224 node readbacks. This short screen proves current
node/graph parity, not general generation-quality certification. Model
size/timestamp and frozen prompt/context hashes match the original manifest.

Eight new cold-process model runs use the same isolated binary, both GPUs,
the frozen 49K/33308+256 eager lane and response-hash wrapper. The initial
node bracket passes: controls 1653.7853/1626.1842 prompt tok/s, node guard
933.3946, -43.08517% vs their mean; drift -1.66897%, equal control hashes.
The first graph bracket is invalid: controls 1626.1842/1506.9396 drift
-7.33279% and change response hash. Preserve its 855.6185 tok/s observation,
but do not accept its comparison percentage.

| Valid fresh graph repeat | Prompt tok/s | Prompt ms | Decode tok/s |
|---|---:|---:|---:|
| Control before | 1618.6703 | 20577.384 | 18.2324 |
| Graph guard | 832.5845 | 40005.551 | 17.6789 |
| Control after | 1649.3288 | 20194.882 | 17.5217 |

Control drift +1.89405%, equal control hashes, so admission passes. Graph
guard loses **49.04622%** vs adjacent mean 1633.99955 prompt tok/s and adds
19619.418 ms against mean control prompt duration. All FP8 arms retain 896
verified calls, zero numeric rejection/fallback and the same generation hash
`c0b9b427db829ea53dfea79400281c49e272f51a41513b53a4e513b6c15fb340`.
Admitted controls retain
`b3bd5c7c26a3a84ad7be32998f0eb2bafb5d97fb08e2369e4702833b45fe7842`.
Each graph candidate performs 32 checks per GPU, 64 total. Background GPU
utilization was not independently captured; only adjacent controls support
accepted comparisons, without a cross-day scaling claim.

Decision: reject graph completion validation as a speed route. Reducing host
check count alone did not recover model throughput. The source places a
stream completion wait before graph_compute returns, preventing the
scheduler from submitting the next split/ubatch while this graph runs. Unlike
the node guard, it also drains remaining work after the last selected FFN.
This ordering explains why the coarse checkpoint can still serialize the
pipeline; no unperturbed device timeline was captured to assign each
millisecond to that mechanism. Do not describe FP8 arithmetic as the cause
or claim a successful asynchronous model route.

Keep this explicitly default-OFF diagnostic and its fail-closed contract.
The next design must check flags at existing llama batch/output completion
after inter-ubatch work has been submitted, and propagate FAILED before
publishing logits/state. Preserve context poisoning or implement verified
state/KV restore/replay. This requires llama-level integration; moving the
blocking wait to another backend graph boundary is rejected. Repeat a fresh
native baseline and numeric/quality gates before any successor.

Preparation issues are retained separately: the fixture required explicit
public-API DLL loading; model exes use four original SDK DLLs staged in the
private overlay plus junctions to original ROCm library assets. SDK hashes
match; preceding experimental binaries are preserved. Fixture/PPL loader
failures occurred before GPU work. CPU output analysis uses the Python
standard library after the local NumPy build failed to run. Production
`build-rocm72` stays D143 OFF and passes its configure/build gate.

Evidence: `fixture-summary.json`, `quality-summary.json`, `model-summary.json`,
build/runtime fingerprints and raw logs under `build_logs/d143-model-graph-guard/`.
Eight model requests are retained in separate diagnostic canonical lanes;
the invalid initial graph bracket stays explicitly marked.

### Batch completion successor, 2026-10-12

The user authorized continued D143 work and requested a remaining-scope report.
Use native Windows ROCm only, existing D143 branch and frozen 49K workload.
New opt-in `GGML_HIP_D143_FP8_GUARD=batch` requires an explicit begin/finish
backend protocol, supplied by llama_context. Direct graphs without that
protocol retain the original node guard. Up to 4096 independent flag slots
per device retain counters across backend graphs; excess calls use node guard.
The original numeric kernels and one-ULP correction policy remain unchanged.

Begin is idempotent during a logical batch. Submit all ubatches and output
copies first; at the existing output synchronization validate pending slots.
For this diagnostic decode also synchronizes once after its complete logical
batch, so it can return -3 on failure. Both devices must be checked even if
one fails. Poison the owning backend and llama context, return null for
output access and reject state serialization/reuse until recreation. No
automatic FP16 replay or state restoration is claimed. Capture/phase-traced
or foreign-stream dispatches retain node guard. All options remain OFF.

Before model timing, test two outstanding graphs per GPU, byte equality
to node guard, real Inf/NaN rejection at finish and poisoned-context reuse.
Test llama failure propagation by a separately documented diagnostic flag
injection, never counted as a speed run. Then frozen PPL control/node/batch/
control and fresh model control/batch/control under identical eager policy.
Require <=1% relative PPL loss, <=0.5% PPL control drift, <=3% model control
drift, equal control hashes, positive verified routes and no numeric failures.
Repeat only a promising/ambiguous comparison or a failed validity bracket.
Artifact root: `build_logs/d143-model-batch-guard/`; preserve previous binaries.

Batch gates completed: four dual-device fixtures plus one injected llama
failure pass; node/batch output SHA matches on both devices, real Inf/NaN
and poisoned reuse fail, llama returns -3 and withholds logits/state. PPL
controls 12.6064/12.6064, both FP8 policies 12.5491. Five fresh model arms:
ordinary mode-0 1767.2821/1753.5875, batch-policy mode-0 1623.256/1615.364,
FP8 batch 1577.2345 prompt tok/s. Control hashes match; batch policy itself
costs about 8% and FP8 loses about 2.6% against its matched policy. Therefore
this does not establish acceleration; raw exact deltas are retained under
`build_logs/d143-model-batch-guard/initial-speed-analysis.json`.

Bounded follow-up `GGML_HIP_D143_FP8_GUARD=output` uses the same numeric
protocol but permits logical batches without requested outputs to remain
queued. Only synchronize decode before returning a requested output
(`n_outputs_all > 0`), or at an existing getter/state synchronization.
No-output decode success is provisional, as in the existing async API.
Numeric failure must still return -3 when outputs are requested, withhold
getters/state and poison the context. Counters persist across no-output
batches. Untimed numeric/llama rejection and PPL gates precede a fresh
control/output/control comparison. Preserve the batch binaries and records;
output artifact root is `build_logs/d143-model-output-guard/`.

#### Requested-output gate completed, 2026-10-12

Output policy restores mode-0 throughput without forcing every logical batch
to drain: matched controls 1759.8586/1753.0096 vs ordinary 1767.0741/1756.4239
prompt tok/s. The policy cost against their means is -0.30168%; ordinary
control drift -0.60270% and all control hashes match.

| Output comparison | Prompt tok/s | Prompt ms | Decode tok/s |
|---|---:|---:|---:|
| Matched control before | 1759.8586 | 18926.521 | 22.6570 |
| FP8 output guard | 1716.8839 | 19400.263 | 22.6396 |
| Matched control after | 1753.0096 | 19000.466 | 22.2860 |

Admission passes: -0.38918% control drift and equal control hashes. FP8 loses
2.25173% vs matched mean 1756.4341, adding 436.7695 ms against mean control
prompt duration. Versus ordinary controls its observation is -2.54662%; keep
the matched comparison primary. Each GPU performs one validation read for
416/480 verified selected calls (896 total), with zero numerical rejection,
node fallback or capture fallback. Candidate hash is the original FP8 hash;
quality screen remains PPL 12.5491 vs controls 12.6064/12.6064. Node and output
fixture matrices match byte-for-byte. A decode-acceleration claim is absent.

The blocking guard regression is largely resolved; this cold lane still has
no model win. Do not run winning-lane confirmation for this negative result.
The remaining 436.77 ms is not attributed by these measurements. Older phase
data suggested cold library setup, but its intrusive/invalid intervals cannot
serve as a current cost decomposition. Separate a complete-route warm request
from timed, cache_n=0 requests under adjacent controls as the next gate.

Later hardening covers two additional error boundaries: a size/state query
before logits now validates outstanding flags, and a numeric failure in node
fallback after deferred-counter capacity is exhausted poisons the context.
A forced one-slot capacity test queues valid work first, then actual Inf in
the fallback path on both devices. Finish and poisoned reuse fail. This test
does not remove numeric checks and is not a timing arm. Injected llama tests
prove requested-output decode returns -3, no-output decode returns provisional
0 then getters/state reject, and another decode returns -3.

Exact timed binaries and their build manifests are retained in
`build_logs/d143-model-output-guard/measured/`. Hardening was checked separately
without another speed claim; finite packing arithmetic remains unchanged.
Five model arms from each batch/output prototype are retained in canonical
diagnostic history, along with eight PPL arms and the numeric/error artifacts.
An earlier prepared batch copy under `pre-policy/` is separate from output
policy evidence. CPU and primary default-OFF ROCm builds pass. The experiment
remains opt-in and WSL remains closed. Remaining scope and closure criteria:
[D143 remaining work](D143_REMAINING_WORK.md).
