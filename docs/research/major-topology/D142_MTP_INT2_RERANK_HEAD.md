# D142: INT2-g128 MTP draft head with Q6_K top-64 reranking

Date: 2026-10-03. Status: **CLOSED by user decision; runtime removed, no validated substantial wall gain**.
Owner: coordinator, sole GPU owner.

## Question and contract

Radiance's Fast MTP uses an asymmetric INT2-g128 head and exact top-64
reranking. Its original head is BF16; our production head is already Q6_K.
Test whether a separate cheap draft projection can reduce the combined cost
of projection, selection and reranking without losing important candidates.
The target head, target sampling and model weights must stay unchanged.

Sources inspected 2026-10-03:
- https://github.com/magiccodingman/vllm-radiance/blob/main/radiance_drafthead.py
- https://github.com/magiccodingman/vllm-radiance/blob/main/docs/V030_PUBLICATION_20260922.md

Local lane: Windows ROCm 7.2, gfx1201, Qwen3.8-27B-UD-Q4_K_M,
ROCm1,ROCm0 layer split, ctx49152, b8192/ub1024, q8_0/q8_0 KV,
MTP n3, one slot, temperature0/top_p1/seed42, 30609 prompt/256 output.
D140/D141 measured about 39 decode tok/s versus adjacent none ~23 tok/s.

## Admission gates

1. Export only the actual Q6_K head, without loading the model or probing GPUs.
2. Capture 64 single-token normalized MTP hidden vectors in a diagnostic run.
   The capture synchronizes and is never a performance measurement.
3. Validate GPU Q6_K scalar decoding against independent CPU samples and
   selected-row reranking against the full production Q6_K/Q8_1 dot.
4. Measure full head versus INT2 plus GPU top-64 selection plus Q6_K rerank.
   Include cold-cache churn, warmup and all candidate kernels. Use actual
   hidden vectors to report top-1 agreement, top-10 recall and confidence.
5. Integrate a temporary runtime path only if correctness and combined point
   timing justify it. Then run adjacent short and 49K MTP controls, verify
   output hashes and acceptance, and keep an adjacent spec=none baseline.

The scout uses the same asymmetric min/max group128 quantization formula,
including BF16 premultiplied scales, but a separate HIP scalar-dot layout
and exact GPU block-sort/top-64 merge selection. It is not a port or benchmark of Radiance's
Triton/WMMA kernel or its TP2/block-max candidate selection.

## Resource and ceiling model

At 5120x248320, Q6_K reads 1042.94 MB per full projection. An additional
INT2 copy with two BF16 scale values per group costs 357.58 MB (~341 MiB).
It adds memory; it cannot replace the target's Q6_K head. D138 measured the
isolated Q6_K projection at 1.636 ms. Even eliminating it entirely saves
only several milliseconds per MTP cycle; the draft transformer and full
target verification remain. Exact reranking covers only the selected set
and does not guarantee that quantization retained the true best tokens.

## Results and decision

### Point gate

The actual Q6_K head is 5120x248320, 1042944000 bytes. Independent stdlib
GGUF export and scalar CPU decoding checks passed 55/55 on GPU. The capture
retained 64 single-token normalized hidden vectors, including warmup and the
beginning of L2 generation. It synchronized on purpose and is excluded from
performance comparisons. Captured response hashes matched the control.

The full-head and rerank kernels use the existing `vecdotq.cuh` Q6_K/Q8_1
inner product, eight warps per row. On all 64 vectors, exact GPU top-64
selection matched CPU sorting of the INT2 logits; reranking matched the same
full-head Q6_K/Q8_1 results with maximum absolute error zero. Top-1 agreement
was 64/64, true top-10 inclusion 640/640, and top-10 softmax confidence delta
zero. This is a bounded sample check, not proof of universal recall.

Cold-cache interleaved point timing (ROCm0, 128 MiB L2 churn, three warmups,
15 measured repetitions on each of the first four vectors, 60 timings/arm):

| Full Q6_K head | INT2 + exact top-64 selection + Q6_K rerank | Speedup |
| ---: | ---: | ---: |
| 1.713300 ms | 0.958200 ms | 1.7880x |

After factoring the same kernels into the retained header, the final rebuild
and repeat passed the same 55 scalar/64 recall gates; medians were
1.713400 / 0.955100 ms (1.7939x), saved as `d142-head-gate-final.txt`.

Activation upload and Q8 input preparation are outside both timed intervals.
The runtime additionally quantizes its input and fills/scatters a full-size
logit buffer. The point ratio is not an end-to-end MTP prediction.

### Temporary runtime gate

`GGML_HIP_D142_INT2_HEAD=1` replaced only contiguous single-token MTP
`mtp_shared_head_norm` Q6_K projections for this exact model geometry.
Packing happened before graph capture; HIP graphs remained enabled. CPU
draft sampling used the reranked set, with other logits masked to -infinity.
Target head/sampling and all multi-token paths stayed original. Initialization
on ROCm0 was confirmed in candidate logs. The additional weight copy was
357580800 bytes (341.02 MiB), plus about 1.9 MiB scratch; driver peak residency
was not measured. Buffers were owned/released with the backend context.

| Lane / arm | Prompt tok/s | Decode tok/s | Accepted/drafted | Aggregate tok/s |
| --- | ---: | ---: | ---: | ---: |
| L0 control | 1648.8410 | 37.9078 | 39/71 | 15.5671 |
| L0 INT2 | 1652.0505 | 38.5206 | 39/71 | 15.6876 |
| L2 control before | 1717.7722 | 38.2234 | 169/255 | 10.4420 |
| L2 INT2 | 1717.2669 | 38.6011 | 169/255 | 10.4677 |
| L2 control after | 1715.9041 | 38.0675 | 169/255 | 10.4220 |
| L2 adjacent none | 1674.8128 | 22.4408 | 0/0 | 8.6242 |

L0 gained 1.62% decode. The stable initial L2 A/B/A gained 1.19% decode
against centered controls, but only 0.34% aggregate throughput. Acceptance
and output were identical in those pairs. The adjacent MTP baseline was
about 1.70x none; INT2 did not turn it into Radiance's 100+ tok/s result.

Three additional cold-server, identical-warmup paired confirmations:

| Pair | Control decode | INT2 decode | Control accepted/drafted | INT2 accepted/drafted |
| --- | ---: | ---: | ---: | ---: |
| 1 | 37.8604 | 39.4449 | 170/252 | 173/243 |
| 2 | 37.2428 | 31.1414 | 171/249 | 169/255 |
| 3 | 30.8970 | 32.8696 | 169/255 | 173/243 |

All main responses kept the same hash. However, control decode fell 18.4%
from pair 1 to 3, and acceptance also changed. The cause of load/frequency
drift was not measured. Do not average these into a causal speed claim or
discard the slow pair. A reproducible substantial runtime win is not proved.

### Decision and artifacts

The independent INT2 scout is retained. All temporary runtime hooks and the
capture hook were removed by narrow reverse patches; defaults stay original.
The INT2 MTP draft-head direction is closed by user decision on 2026-10-03;
no further implementation or benchmark trials are scheduled. Research focus
moves to prompt evaluation. Retained scouts preserve the measured evidence;
they do not imply that all possible INT2/WMMA implementations were tested.

Retained sources: `scripts/research/d142_export_head.py`,
`scripts/research/d142_int2_head_probe.hip`, and the standalone-only kernel
header `ggml/src/ggml-cuda/mtp-int2.cuh` (not included by production targets).

Ignored artifacts:
- `build_logs/d142-hidden-l2.f32`, 1310720 bytes, SHA-256
   `d8f93fa77af97739bc96e597cf0a3a91fdf49bac9ce0a049592bbbe88f588d22`;
- `build_logs/d142-head-gate-r1.txt`, exported scalar checks;
- `build_logs/d142-runtime-probe.patch` and `d142-runtime-head.cuh`, exact
   archived source of the temporary runtime (restore header separately);
- `build_logs/bench/d142-q4-*`, 13 successful runs including diagnostic capture;
- `build_logs/d141-output-hashes.jsonl`, 26 D142 records (warmup + main).

Main response SHA-256: L0
`b601fcd172ab71484ebdad4ca00ad67a709c2429005a3550e0cb66f5afb6ec1b`; L2
`3eade2b468a5b1af15a57d94fba9263fecba453df4a565a3b2a6444529504996`.
The test used the EOS-aware D141 wrapper; no source/quality or general
non-greedy equivalence claim follows from these fixed prompts.

Validation: restored isolated server build and main `build-rocm72`
server/bench build passed; Python compileall and scoped editor diagnostics
passed. All runtime files returned to their pre-D142 contents. Final diff
check passed; no GPU server/probe was left running. The legacy history
wrapper resolved its output under `scripts/build_logs` and exported zero
rows; those three newly generated empty files were removed. D142 uses the
current bench2 run directories rather than that legacy export. Digest edits
preserve the existing manually maintained conclusions.

### Reproduce the point scout

Regenerate the derived head with `python scripts/research/d142_export_head.py
models/Qwen3.8-27B-UD-Q4_K_M.gguf build_logs/d142-head.bin`.
The 1 GB derived payload is a disposable cache, not a retained model artifact.

Build using ROCm 7.2 `clang++.exe`, `-x hip --offload-arch=gfx1201 -O3
-DNDEBUG -std=gnu++17 -D_CRT_SECURE_NO_WARNINGS -D__HIP_PLATFORM_AMD__=1
-DGGML_USE_HIP`, includes `ggml/src/ggml-cuda`, `ggml/src`, `ggml/include`,
and the SDK include directory; math flags `-funsafe-math-optimizations
-ffast-math -fno-finite-math-only`. Pin the MSVC include directory to
`C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.44.35207/include`,
matching the working CMake profile. Default VS 14.51 headers conflict with
this HIP SDK. Use the standalone compiler's default static CRT; adding DLL
defines manually mixes CRT libraries. No hipcub dependency is required.

With the SDK bin directory on PATH, run `build_logs/d142-int2-head-probe.exe
build_logs/d142-head.bin build_logs/d142-hidden-l2.f32
build_logs/d142-head.checks.txt 0 15` only while no GPU server/probe is active.