# S006 — diagnose native WSL ROCm performance costs

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

2026-10-08, user-authorized continuation of S004/S005. Status: scoped diagnosis
completed, 31 successful measured requests plus an exact dual-GPU SDMA gate.
The recovered runtime and S005 default lane remain unchanged. This is
diagnosis, not a baseline promotion or a claim of full speed recovery.

## Outcome

The September S005 comparison is valid as historical data, but its percentage
is not a measured WSL-only tax: SDK, driver and implementation changed.
The newer stable D142 Windows controls allow a second comparison at the same
recorded HEAD and explicitly matched contract. This still mixes SDK/OS/runtime
and compiled-binary differences, but reduces the historical baseline problem.

Matched contract: Qwen3.8-27B UD Q4_K_M, both GPUs, actual context49152,
b8192/ub1024, q8 K/V, MTP n3, temperature0/top_p1/seed42, separate 553/16
warmup, cold 30609-input/256-output request, no cached tokens. WSL uses the
median of three separately started cold servers; Windows uses the mean of
the two stable before/after controls, not the later unstable confirmation pair.

| L2 metric | WSL ROCm10.1 | Windows ROCm7.2 stable controls | Difference |
| --- | ---: | ---: | ---: |
| Prompt tok/s | 1573.14 | 1716.84 | -8.37% |
| Decode tok/s | 36.59 | 38.15 | -4.08% |

WSL prompt was 1580.47, 1573.14, 1572.47 tok/s: a stable deficit in this
three-run snapshot. Decode was 38.71, 33.13, 36.59 tok/s, with acceptance
174/240 (72.50%), 160/285 (56.14%), 170/251 (67.73%). The decode percentage
is a descriptive median, not proof of a stable 4% platform regression;
acceptance and run variability are larger than that difference.

No single kernel or driver change has been proven to explain the residual
prompt deficit. The investigation localizes the current critical path and
rules out several convenient but unsupported explanations:

| Candidate | Measured conclusion |
| --- | --- |
| SDMA disabled | Three-shot same-lane comparison did not improve when enabled; not the main explanation |
| Bulk inter-GPU RAM copies | 1.76% / 3.15% of instrumented L1/L2 whole-request time; insufficient alone |
| Missing HIP graphs or pipeline | Both are enabled; decode graph launches are observed, pipeline enabled in both archives and WSL |
| CPU graph launch cost | 8.87 / 16.78 ms CPU per measured L1/L2 phase; small |
| FP8 KV-specific problem | One-variable q8 control did not restore the lost speed |
| Device allocation/suballocator bypass | Observed malloc/free cost about 68–71 ms per phase; small |
| Pinned host allocation | About 448 / 864 ms per phase; real secondary overhead, worth reducing |
| GPU execution/queue completion | Dominates observed waits; operator/runtime profiling is needed to split the residual |
| MTP throughput | Acceptance changed substantially; it explains why decode deltas need separate interpretation |

## Control checks

- S005 repeats actual contexts, deterministic input, measured token counts,
  KV types, batching, warmup and modes from the chosen Windows runs.
- Both archives and WSL use identical weight buffer sizes and full 66/66
  offload; static CPU weight spill is not supported by that evidence.
- WSL requires SDMA off and host-staged inter-GPU copies. Historical Windows
  ROCm also lacks P2P, so the mere absence of P2P does not explain this delta.
- The native build has HIP graphs and rocWMMA FA on, Release, gfx1201;
  D143 FP8 hook off. Missing Release/graphs is not the initial explanation.
- Pipeline parallelism is actually logged as enabled in S005, S006 and the
  selected Windows archives, not just inferred from build flags.
- MTP acceptance changes across builds; L1 MTP decode improves despite lower
  prompt speed. Separate acceptance effects from non-spec compute/transfer.

## Hypotheses and gates

| Candidate | Required evidence |
| --- | --- |
| SDMA off increases copies/waits | First exact dual-GPU kernel/copy gate with SDMA on, then same-lane one-run comparison only if safe |
| Host staging blocks submission | Inspect synchronous and async copy implementations; measure API time without inserting extra GPU synchronizations |
| HIP graph setup/launch CPU cost | Existing host graph timing, explicitly marked diagnostic; preserve an adjacent clean request |
| rocWMMA/BLAS/MMVQ/attention cost | Existing route logs or bounded diagnostic timings; do not present instrumented TPS as baseline |
| Different MTP acceptance | Raw accepted/drafted counters and none/MTP within S005, no unsupported causal claim |

No local-memory P2P trial before a correct mapping implementation; its known
startup hang is already documented. All GPU gates must cover both physical
devices in one process. No discovery during work, no concurrent server,
no hard kill. Stop further GPU work after device loss, OOM or lifecycle anomaly.

## Findings

The minimal Release ROCDXG passed the exact dual-GPU functional probe with
`HSA_ENABLE_SDMA=1`: kernel and H2D/D2H checks passed on both physical PCI
adapters, normal exit 0. Artifact: `s006-sdma1-dual-gate.log`. This permits
a scoped SDMA speed comparison; it is not a broad SDMA stability claim.

Adjacent L1/L2 none groups were run through
`scripts/research/s006_wsl_rocm_diagnose.py`, variants control / sdma1, same
S005 lane. Diagnostic host-trace is recorded separately and may synchronize
copies; its TPS must not replace clean measurements. S005 defaults are unchanged.

Raw artifacts are preserved under `build_logs/wsl-rocm10-20261008/` and
standard bench2 folders for speed runs. All servers exited normally after
SIGINT; no server, benchmark, RPC worker or probe remained active.

## First SDMA comparison and confirmation protocol

Both same-lane groups passed normally. L1 SDMA0/1 prompt 1679.03/1721.11 and
decode 21.70/22.37 tok/s; L2 prompt 1565.73/1552.26 and decode 20.67/21.89.
The 3–6% decode signal is borderline relative to baseline drift, and prompt
does not improve consistently. Confirm with three measured shots per level
in adjacent control/SDMA1 groups before attributing any benefit.

Use opt-in `s006_hip_api_observer.cpp` via the `api-trace` variant to collect
inclusive CPU time and bytes for HIP copies, synchronization, graph launches
and allocation. SIGUSR1/SIGUSR2 mark only measured requests; startup and
warmup are excluded. The observer adds no GPU API calls or GPU fences.
Existing graph host timing provides operation/capture context. API times may
be nested and overlap across threads; never sum them as exclusive GPU time.
Separately, host-trace measures the existing blocking host-staging path;
instrumented TPS is diagnostic, not a clean speed result.

Three-shot confirmation found no SDMA benefit: L1 medians control/SDMA1
1665.34/1653.67 prompt and 22.14/22.06 decode; L2 1591.81/1590.14 prompt
and 21.63/20.91 decode. Keep the original SDMA0 lane.

Measured host-staging totals, excluding warmup: L1 186.636 ms / 10590.229 ms
(1.76%); L2 1003.973 ms / 31846.038 ms (3.15%). They are too small to account
for the full historical delta by themselves. Graph launches take only
8.874/16.781 ms CPU time across the measured L1/L2 API phases. Graphs are
actually used in decode (250/506 captured launches), not simply compiled on.

The large waits resolve to `ggml_backend_cuda_synchronize`, not host-copy
completion: 9282.993/28143.869 ms in a caller profile. They include useful GPU
execution; these are not proven removable barriers. Pinned allocation/free
costs are a smaller first-request expense: 447.505/864.083 ms. The staging
buffer grows to the exact requested size, so gradual mask growth can cause
repeated pin/register/free work; allocation totals also include other pinned
buffers and must not all be attributed to staging without another probe.

The format control repeated L1/L2 none with only K/V changed to q8_0, same
context, input, batching and SDMA0. This tests whether current FP8 KV routing
is a major bottleneck. Its prompt/decode were L1 1718.09/20.36 and L2
1590.74/21.29 tok/s. No broad recovery appears. This is a separate diagnostic
format, not a replacement of the historical S005 comparison.

Recent archive audit: stable D142 Windows controls before/after used the same
HEAD `e648079e8` but q8 K/V, actual context49152, MTP n3, temperature0/top_p1.
Their prompt/decode were 1717.7722/38.2234 and 1715.9041/38.0675. Later
confirmation controls drifted to 1562–1621 prompt and 30.90–37.86 decode;
the D142 note explicitly warns against selecting the slow pair. They must
not replace the stable reference. The stable contract was repeated in the
`recent-control` variant, as reported above. It cannot be merged into the
original FP8/98304/temperature0.2 S005 table or subtracted from it to assign
an exact portion of the gap to historical drift.

## What the waits actually mean

API observation excluded startup/warmup, added no GPU calls or fences, and
reported inclusive CPU time. HIP calls can nest or overlap across threads;
the API columns are not an additive GPU-time decomposition.

The stream-wait callsites resolve to three functions:

| Site | L1 calls / CPU ms | L2 calls / CPU ms |
| --- | ---: | ---: |
| `ggml_backend_cuda_synchronize` | 4109 / 9282.993 | 8451 / 28143.869 |
| `ggml_backend_cuda_buffer_set_tensor` | 1478 / 254.236 | 3106 / 677.007 |
| `ggml_backend_cuda_buffer_cpy_tensor` | 270 / 61.643 | 570 / 288.465 |

Rare stack samples (31 samples, four distinct chains) showed the long waits
in `ggml_backend_sched_graph_compute_async → llama_context::graph_compute`
and `ggml_backend_sched_synchronize → llama_context::synchronize →
common_sampler_sample`, plus copy/upload completion. These waits include
useful GPU execution and dependency completion. Removing a synchronization
without replacing its dependency/lifetime guarantee is not justified.

A direct public-GGML interposition attempt produced no phase counters in
this build; caller stack samples supplied the evidence instead. That unused
hook was removed from the final observer. No main-backend code was edited.

## Concrete next targets and limits

1. Measure GPU operator time for GEMM/MMVQ, attention and recurrent kernels
  on matching shapes before selecting a kernel optimization. CPU wait time
  alone cannot distinguish slower kernels from queue/completion latency.
2. Inspect the WSL AQL-to-PM4 submission worker and paging/completion costs.
  The pinned upstream source forces PM4 on Linux. An earlier explicit AQL
  trial still reported `aql_queue=0` on both adapters; a flag does not create
  missing driver support. This is a mechanism to profile, not a proven cause
  of the Windows delta, whose equivalent queue profile is unavailable.
3. Reduce repeated pinned allocations, with an isolated correctness/lifetime
  gate. `ggml_cuda_host_stage_buffer::reserve` grows to the exact size rather
  than geometrically, so growing attention masks can repeatedly register
  and free pages. Even eliminating all observed L2 pinned malloc/free would
  remove at most about 0.86 s in that diagnostic phase; not full parity.

No driver replacement, unsupported P2P retry or baseline-default change was
made. SDMA0 remains the tested default. Long-session stability and broad
quality/perplexity are outside these measured gates.

## Reproduce the diagnosis

The operational recovery and benchmark recipe was removed when WSL was closed;
see the [closure record](../RESULTS_LOG.md). Commands below are historical.
Run with the GPU application processes stopped, one job at a time:

```bash
python3 scripts/research/s006_wsl_rocm_diagnose.py control --runs 3
python3 scripts/research/s006_wsl_rocm_diagnose.py sdma1 --runs 3
python3 scripts/research/s006_wsl_rocm_diagnose.py q8
python3 scripts/research/s006_wsl_rocm_diagnose.py recent-control
```

`recent-control` is L2 only at actual context49152 and greedy MTP; repeat
that command in separate invocations for cold-server replicates. The other
variants default to L1/L2 none at actual context98304. `--group` can choose
an original S005 group for scoped diagnostics.

Build the optional CPU API observer, then use `api-trace` or `host-trace`:

```bash
/opt/rocm-10.1.0/bin/amdclang++ -std=c++17 -O2 -shared -fPIC \
  -I/opt/rocm-10.1.0/include -D__HIP_PLATFORM_AMD__ \
  scripts/research/s006_hip_api_observer.cpp -ldl \
  -o build_logs/wsl-rocm10-20261008/s006-hip-api-observer.so
python3 scripts/research/s006_wsl_rocm_diagnose.py api-trace
python3 scripts/research/s006_wsl_rocm_diagnose.py host-trace
```

`diagnostic-contract.json` marks instrumentation and the observer hash.
SIGUSR1/SIGUSR2 markers are handled only by the preloaded observer; the
launcher sends them only to its own ready server around measured requests.
Generated traces remain separate from clean speed claims.

## Artifact references

All run IDs below are folders under `build_logs/bench/`, prefixed with the
corresponding `s006-wsl-rocm10-<variant>-<group>--` name. Their `run.json`,
metrics, server logs and native provenance identify the actual contract.

| Evidence | Run ID |
| --- | --- |
| control, three shots per L1/L2 | `20261008T172152431506Z-f924e46d626d4eecacacca88c25a291f` |
| SDMA1, three shots per L1/L2 | `20261008T172420875785Z-bf4f7ab58294469fb8192b4c5f3e1e9b` |
| API totals | `20261008T172811812855Z-ca8caabe1d7d45d9a583b62fcb9a7721` |
| host staging | `20261008T172917427583Z-33b0adda65684585acd5940845ddd67b` |
| stream wait sites | `20261008T173628533907Z-91e30ace572c4b7c9ab8283714bab9f0` |
| q8 format control | `20261008T175347148135Z-793d5dd7e3534d46bd32e7c02fe70c3c` |
| sampled wait stacks | `20261008T175819243675Z-ef05d67768f243b6902153f762ad372c` |
| recent contract, cold 1 | `20261008T180801254740Z-7c9b776904d14784ae3cf97cc6b0325d` |
| recent contract, cold 2 | `20261008T180850942858Z-2b06621c9c684c5f8826ce0e8b0d7a43` |
| recent contract, cold 3 | `20261008T180941879939Z-ecba0d257e9f49cc998c4a1497321da1` |

Stable Windows D142 references: before
`20261003T170022378265Z-6593d18b876c4f4a8090d7753c6bfd5c`, after
`20261003T170144551408Z-7b303050d8c7424587b4d35ddf8f333e`.
Their owning note is [D142](D142_MTP_INT2_RERANK_HEAD.md).
Machine-readable reference/WSL rows and comparison:
`build_logs/wsl-rocm10-20261008/s006-evidence.json`.

Final checks passed: observer shared-library build, editor diagnostics,
`python3 -m compileall -q gui2 scripts run.py` (GUI2 replaces retired `gui`),
S004 shell syntax, local documentation links, report/evidence number agreement,
31/31 status/warmup/context/native-provenance/full-offload checks and
`git diff --check`. No GPU application process remained active.