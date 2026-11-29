# D104 - ROCm dual-GPU joint work: exchange decomposition and scaling ceiling

Status: CLOSED (opened 2026-09-27; closed 2026-09-30 without a validated
dual-decode speed fix). Backend: ROCm/HIP only (user direction).
Model: `models/Qwen3.8-27B-UD-Q4_K_M.gguf` (primary), `models/Qwen3.8-27B-UD-MXFP4-requant.gguf`
(clean-solo control, fits one card). KV: `f8_e4m3/f8_e4m3`.

Closure decision: on this Windows ROCm 7.2 pair of RX 9070 XT cards, a single
decode stream stays slower with layer split. The matched MXFP4 G22 control
measured `31.0079` tok/s solo versus `27.2834` tok/s at 50/50; even the first
real 95/5 split in G25 fell from `31.5419` to `29.8168` tok/s. No tested copy,
graph, kernel-route, split-balance or clock intervention recovered the loss.
Use one GPU when the model and context fit; use layer split for capacity and
prefill throughput when they matter more than single-stream decode speed.
Section 22 records the final decision and conditions for reopening.

## 1. Trigger (measured facts, GUI autotune 2026-09-27)

| Run | Command | L0 prefill | L0 decode | free VRAM |
| --- | --- | ---: | ---: | --- |
| `rocm-...-l0-...-none--093608` (dual) | `-dev ROCm0,ROCm1 -ts 50,50 -sm layer`, spec none, `b8192/ub1024` | `1928.13` | `26.18` | ROCm0 `7526`, ROCm1 `6441` |
| `rocm-...-l0-...-none--093201` (solo) | `-dev ROCm0 -ts 100,100`, otherwise identical | `1314.37` | `30.88` | ROCm0 **`0`** (self `15100` of `15416`) |

Two anomalies to explain:

- **Q1 decode**: dual is `15.2%` *slower* than solo (`26.18` vs `30.88`), i.e.
  `38.2` vs `32.4 ms/token`. Find the additional cost before assigning a cause.
- **Q2 prefill**: dual gives `1.47x` over solo (`1928.13` / `1314.37`) where a
  naive data-parallel model expects `~2x` (`~2400`).

The Q4 solo run reports `free = 0 MiB` on ROCm0 (model `14679` + context
`405` + compute `15` out of `15416`). This means no memory headroom; it does
**not** prove eviction or degraded throughput. Its two L0 runs are stable:
`1310.75` vs `1314.37` (`0.3%`). MXFP4 supplies a separate, fitting-model
control; speeds of the two quantizations must not be compared as one lane.

## 2. Already closed next to this (do not re-run)

- Tensor-parallel on this lane is closed by model, not by a missing measurement:
  two singleton device groups on Windows AMD, no peer collective,
  `3.4 ms` per host-mediated all-reduce boundary, `127` boundaries per
  1024-token ubatch (`~0.43 s/ubatch`), best remaining candidate modeled
  `1250-1450` tok/s at 12K vs layer `1826`
  (`docs/research/major-topology/README.md:62-92`, D084, D085).
- Device order (`ROCm1,ROCm0` vs `ROCm0,ROCm1`) is a **long-context** effect:
  D091 recovered `947.46 -> 1426.54` at 98K through the `12742-12745 MiB`
  ROCm1 budget, while at 8K it is noise (`25.1269` vs `24.9866`,
  `docs/research/experiments/E269_rocm_dual_split_baseline_drop.md:110-113`).
- `GGML_SCHED_PIPELINE_COPIES` 4/2/1 at 98K: prompt `1477.30/1494.82/1485.27`
  (neutral), cost `1.8 GiB` dedicated + `2.26 GiB` Shared (E338:81-85). Copy
  count is therefore not the TPS lever by itself.
- Prior decomposition exists but not for this lane: E269:128-146 measured
  49K Q3_K_S decode at `copy 1.381 ms / compute 6.600 ms` (ROCm1) and
  `1.301 / 5.978` (ROCm0), and concluded TG is **serial** (`sum`, not `max`).
  E296 measured the 4K boundary at `D2H 0.288 + H2D 0.685 = 0.973 ms` plus
  `hipGraphLaunch` host path `0.917/0.632 ms`.

## 3. Mechanism model to test

Today's ROCm cross-device path is host-staged and blocking:
`ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp:1624`) tries
`cpy_tensor_async` (`:1813`), which for cross-device returns false unless
`GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE` is set (`runtime_backend.inc:129-137`), so
the scheduler falls back to `ggml_backend_synchronize(input_backend)` (`:1814`)
plus a blocking `cudaMemcpy` D2H / async H2D / stream sync
(`runtime_buffers.inc:493-514`). ROCm forces `n_copies = 1`
(`ggml-backend.cpp:1990-1994`), limiting in-flight copy buffers. This does not
rule out overlap of graph execution for different prefill microbatches on the
two devices.

Hypotheses:

- **H1 (decode penalty = serialization + boundary cost).** Dual decode
  `ms/token` = compute(ROCm0) + copy + compute(ROCm1) + event/launch overheads,
  i.e. `sum` not `max`. Falsified if per-split compute times are close to the
  solo full-model time while the total stays low.
- **H2 (prefill "1.47x" is mostly unspilling, not parallelism).** A spill-free
  solo lane will land far above `1314` and the dual/solo ratio will fall toward
  `1.0-1.2`, because layer split is a serial pipeline for one batch. Falsified
  if a clean solo stays near `1314`.
- **H3 (the boundary itself is small at 8K).** Copy cost per boundary at `<=8K`
  is `~0.5-1.0 ms` per token (`E296`), i.e. `<5%` of the `32-38 ms` token; the
  fixable part is the *host-sync structure*, not the bytes. Falsified by
  `GGML_SCHED_SPLIT_TIMING` showing copy `>5 ms/token`.
- **H4 (async cross-device staging removes the hard sync).** With
  `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` the fallback `ggml_backend_synchronize`
  disappears, so dual decode should recover part of the `5.8 ms/token` gap.
  Falsified if decode is unchanged or worse.
- **H5 (prefill gain comes from across-ubatch pipelining).** With
  `b8192/ub1024`, overlapping ubatch `k+1` on the first device with ubatch `k`
  on the second can increase throughput without parallelizing a single
  ubatch's layers. Compare a one-ubatch control with longer prompts and count
  only the measured microbatch windows.

## 4. Gate plan

- **G0 (done)**: reproduce both runs from artifacts, record free VRAM per card.
- **G1 (done)**: `GGML_SCHED_SPLIT_TIMING=1` +
  `GGML_TRACE_CUDA_GRAPH_{DEVICE,HOST}_TIMING=1` on dual and solo, four arms
  (Q4/MXFP4 x dual/solo). Result: sections 7.1-7.3.
- **G2 (done)**: clean-solo search closed by using the MXFP4 requant (fits one
  card at L0 with `free 1442 MiB`): dual/solo prefill `1937.1/1294.3` (1.50x).
  At L1/L2 the Q4_K_M solo arm does not fit at all (section 7.6).
- **G3 (done)**: `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=0/1` is a wash: the copy
  stops being visible but the cost moves into the H2D leg (section 7.2).
- **G4 (done as a sweep)**: `-ts` balance, `ubatch` 512/256,
  `GGML_SCHED_PIPELINE_COPIES=2`, `GGML_HIP_DISABLE_GRAPHS=1`, all rejected or
  neutral (section 7.5).
- **G5 (done)**: adjacent MXFP4 and Q4 solo/dual controls plus
  `GGML_CUDA_ABLATE=MUL_MAT,MUL_MAT_ID` isolate `97-98%` of added GPU-window
  time in matmul work (section 7.9). Ablated output is invalid.
- **G6 (done)**: run a short `llama-bench` decode with MXFP4 layers
  `16/32/48/63/all` on ROCm0 (remainder on CPU), alongside a `50,50` dual
  control. Compare GPU graph windows by layer count. The 32-layer result already
  matches a dual stage, so the second GPU is not required to reproduce the
  slower per-layer rate; the sweep tests whether rate varies smoothly with
  graph length or changes only at full offload. Compare MMVQ launch signatures
  with `GGML_TRACE_MMVQ_RESOURCES` to detect a different kernel route. Repeat
  full and 32-layer placement on ROCm1 as a physical-device control. CPU-side
  throughput is not a performance candidate and will not be compared.
- **G7 (done)**: with full MXFP4 on one ROCm device, add a temporary,
  default-off idle interval *after* `llama_synchronize` between decode tokens
  in `llama-bench`. Keep model, graph, KV, and token count fixed; compare GPU
  graph-window medians at `0/20/50 ms` intervals, then test `0/50 ms` on a
  `50,50` split, where each GPU stage is shorter. Reverse device order for the
  same split to distinguish the physical GPU from pipeline position. A rising
  device window is evidence for idle-state sensitivity, but does not by itself
  identify clocks versus WDDM scheduling. Remove the temporary harness change
  after the probe.

## 5. Lane contract for this note

- Model `Qwen3.8-27B-UD-Q4_K_M.gguf`, KV `f8_e4m3/f8_e4m3`, spec `none` unless
  stated, `b8192/ub1024`, `-sm layer`, `-ngl 999`, `--flash-attn`,
  `parallel 1`, cold `--no-reuse`/`--no-warmup` semantics from `bench2`
  defaults, level `L0` (8192) unless stated.
- Device order `ROCm0,ROCm1` for dual parity with the triggering runs, plus
  `ROCm1,ROCm0` as a control; solo is a single `--dev` entry.
- Every claim must record free VRAM per card from `server.log`
  (`common_memory_breakdown_print`).

## 6. Ownership

| Agent | Paths / resources | Result |
| --- | --- | --- |
| coordinator | this note, `build_logs/bench/*`, bench lane (single owner) | gates, decisions |
| `repo-scout` | read-only | instrumentation inventory (done, see below) |

Instrumentation inventory used by this note: `GGML_SCHED_SPLIT_TIMING`
(`ggml-backend.cpp:1632`, per split `copy/compute/compute_sync/event/total`),
`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING` (`runtime_graph.inc:1626`),
`GGML_TRACE_CUDA_GRAPH_HOST_TIMING` (`runtime_graph.inc:1670`),
`GGML_TRACE_CUDA_HOST_STAGE` (`runtime_buffers.inc:500`),
`GGML_TRACE_ROCM_ASYNC_CROSS_DEVICE_STAGE` (`runtime_backend.inc:208`).
Parser: `scripts/research/d104_split_timing.py <server.log|run-dir> [--by-backend]
[--tail N] [--min-copy MS]`.

## 7. Results (measured 2026-09-27, `build-rocm72`, spec none, f8 KV, `b8192/ub1024`)

### 7.1 How the numbers were taken

`GGML_SCHED_SPLIT_TIMING=1` + `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1`, parsed with
`scripts/research/d104_split_timing.py`. `device_ms` is a HIP event window
recorded around graph replay on that device's stream. It can include stream
waits; it is not a kernel-only timer or a direct utilization counter. The
first capture/update for a graph is skipped by this instrument. A split's
`copy` is host time spent staging inputs, including upstream synchronization
in the fallback path.

### 7.2 The exchange itself (H3, H4 - closed)

- Boundary tensor at decode: `l_out-32`, `bytes=20480` (20 KiB), `src=ROCm0
  dst=ROCm1`, one per token.
- Default path costs `copy = 27.160 / 28.187 ms` per token. It is not the bytes:
  the fallback in `ggml-backend.cpp:1814-1820` calls
  `ggml_backend_synchronize(input_backend)` first, so the host drains ROCm0
  completely, then does blocking D2H (`runtime_buffers.inc:493`), async H2D on
  `cudaStreamPerThread` and a final `cudaStreamSynchronize` (`:514`).
- Opt-in `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` takes the event path for
  `168/168` splits and drops that `copy` to `0.013-0.016 ms` (enqueue only).
- But the cost re-appears as a slow H2D leg: `rs_s_copy` CPU->ROCm1 grows from
  `8.36 ms / 168` to `1745.66 ms / 168` (avg `10.4`, max `232.0`), while
  `l_out-32` falls from `3286.30` to `1523.00 ms`. Totals: `3294.7` (default)
  vs `3268.7 ms` (async). End to end the A/B is a wash: prefill `1967.9 ->
  1949.4`, decode `25.14 -> 25.00`.
- At prefill the same tensor carries `1024` rows, and the whole handoff stays
  `1-2%` of prompt time (consistent with D091).

Verdict: **the copy mechanism is not the lever.** The visible `copy` time is
mostly the drain of the source device, and the alternative path only relocates
the stall.

### 7.3 Prefill shows two-stage pipeline gain (H2, H5 evaluated)

- Single 553-token ubatch (warmup shot): dual `1128.6` vs solo `1178.1` tok/s -
  **no gain at all on one ubatch**, i.e. layers are not parallel, they pipeline.
- L0 (4 ubatches of 1024): Q4 dual `1967.9` / solo `1313.5` (solo
  `free 0`, eviction unproven); MXFP4 dual `1937.1` / solo `1294.3`
  (`free 1442 MiB` on solo)
  -> `1.50x`.
- L1 (8 ubatches): MXFP4 dual `2074.9` / solo `1296.2` -> `1.60x`.
- `-ts` sweep: `50,50` -> `2062 ms` wall, `25,75` -> `2530`, `99,1` -> `3090`
  against solo `3087 ms`. Wall tracks the work of the *bottleneck* stage.
- After excluding the 553-token warmup, the four measured MXFP4 dual
  microbatches have `1548.6 + 1454.9 = 3003.5 ms` of device event windows
  inside `2062 ms` prompt time. The overlap supports pipelining, but skipped
  captures and possible stream waits prevent converting this into exact GPU
  utilization. The older `3414/1854 ms` sums mistakenly included warmup.

For equal-cost stages and a fixed `n` equally sized microbatches, the ideal
pipeline speedup is `2n/(n+1)` (`1.60x` at `n=4`, `1.78x` at `n=8`). The L0
MXFP4 ratio `1.50x` is `94%` of that *four-chunk* ideal; L1 `1.60x` is `90%`
of the *eight-chunk* ideal. This formula is conditional on fixed per-chunk
efficiency and balance, **not** a global `1.8x` ceiling. More chunks raise the
ideal limit toward `2x`, but the tested `ub 512/256` lost throughput, so the
current configuration offers no measured route to `2400 tok/s`.

### 7.4 Decode is serial; the extra cost is inside the GPU windows

- Q4 L0 dual `25.14` vs Q4 solo `30.20` tok/s; separately, MXFP4 dual
  `26.36` vs MXFP4 solo `32.87` tok/s. Both lose decode speed with the split.
- Split sweep, MXFP4 L0 decode: `99,1 -> 32.55`, `1,99 -> 29.12`,
  `25,75 -> 27.96`, `50,50 -> 26.36` tok/s. The `99,1` allocator put **all
  64 layers on ROCm0** (3656 graph nodes; ROCm1 model size zero), so that arm
  is effectively solo, not a measured 63/1 split.
- In the MXFP4 `50,50` arm the event medians are `14.02 + 14.65 = 28.67 ms`
  across the devices, against `21.45 ms` on solo; wall decode differs by
  `~7.2 ms/token`. The residual outside these windows is about `9 ms` in both
  controls. Section 7.9 isolates the extra GPU time to matmul operations.

| MXFP4 arm | physical device | approximate layers | graph nodes | event ms/token |
| --- | --- | ---: | ---: | ---: |
| solo | ROCm0 | 64 | 3656 | 21.45 |
| `-ts 99,1` | ROCm0 | 64 | 3656 | 21.45 |
| `-ts 25,75` | ROCm0 / ROCm1 | 16 / 48 | 978 / 2695 | 7.15 / 21.85 |
| `-ts 50,50` | ROCm0 / ROCm1 | 33 / 31 | 1890 / 1766 | 14.02 / 14.65 |

Node counts describe graph shape, but `ms/node` is not a kernel cost: the nodes
have very different weight traffic and work.

### 7.5 Levers tested and rejected

| Lever | Dual L0 prefill | Dual L0 decode | Verdict |
| --- | ---: | ---: | --- |
| baseline `ub 1024`, `ts 50,50` | `1967.9` | `25.14` | control |
| `ub 512` / `ub 256` | `1804.1` / `1505.0` | `24.76` / `25.73` | rejected (solo also drops: `1151.5`) |
| `ts 45,55` | `1961.0` | `25.62` | neutral |
| `GGML_SCHED_PIPELINE_COPIES=2` | `1961.0` | `26.97` | neutral, costs VRAM |
| `GGML_HIP_DISABLE_GRAPHS=1` | `1915.4` | `23.54` | rejected (graphs help) |
| `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` | `1949.4` | `25.00` | wash |

### 7.6 Solo baselines are unusable above L0

Q4_K_M at L1 (16K): solo prefill `63.33` tok/s, ttft `124765 ms`. At L2 (49K):
`887.44` prefill / `9.80` decode. The model plus the `f8` KV (5.2 GiB at 49K)
cannot fit one `15416 MiB` card, so the production L1-L3 lanes **require** the
dual split; the "dual is slower than solo" comparison has no alternative there.
Aggregate still favours dual even at L0: `14.17` vs `12.49`.

### 7.7 Work split is fair (node census, 2026-09-27)

`GGML_TRACE_CUDA_NODE_TIMING=1` + `GGML_HIP_DISABLE_GRAPHS=1`
(`SKIP_GRAPHS=6 MAX_GRAPHS=2`, run `d104-q2-dual-census-l0`, prefill `1918.8` /
decode `26.25` - instrumented run is representative) gives the per-stage node
composition:

| node | dev0 graph (layers 0-32) | dev1 graph (layers 33-63) |
| --- | ---: | ---: |
| nodes | 1890 | 1766 |
| MUL_MAT | 238 | 223 |
| RMS_NORM | 107 | 102 |
| UNARY | 83 | 77 |
| GET_ROWS | 50 | 48 |
| ADD | 50 | 47 |
| L2_NORM | 50 | 46 |
| CONCAT / SSM_CONV / GATED_DELTA_NET | 25 / 25 / 25 | 23 / 23 / 23 |
| ROPE | 16 | 16 |
| GLU | 15 | 13 |
| FLASH_ATTN_EXT | **8** (`-3,-7,-11,-15,-19,-23,-27,-31`) | **8** (`-35,-39,-43,-47,-51,-55,-59,-63`) |

Qwen3.8-27B is a hybrid: every 4th layer is full attention (16 of 64), the rest
are GDN. The `50,50` split puts eight FA layers on each device, ruling out an
unequal *count* of FA layers as the cause. It does not prove equal FA time at
long context or equal MMVQ cost per device.

### 7.8 The decode gap changes little from L0 to L1

MXFP4 pair at L0 (`ctx 8192`) and L1 (`ctx 16384`), decode medians:

| arm | L0 ms/token | L1 ms/token | delta |
| --- | ---: | ---: | ---: |
| solo (3656 nodes) | 21.455 | 21.649 | `+0.9%` |
| dual dev0 (1890) | 14.020 | 14.369 | `+2.5%` |
| dual dev1 (1766) | 14.651 | 14.630 | `0%` |

Between these tested `8K` and `16K` contexts, the extra device time changes
little. This is consistent with weight traffic dominating at short context;
section 7.9 tests that class directly. It does not extrapolate to `49K+`,
where FA and KV costs grow.

### 7.9 G5: the extra GPU time is in matmul work, not the boundary

Adjacent L0 controls (`spec=none`, `f8/f8`, `b8192/ub1024`, 64 decode tokens,
`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1`) and timing-only ablations
(`GGML_CUDA_ABLATE=MUL_MAT,MUL_MAT_ID`) are in `build_logs/bench/d104-g5-*`.
GPU values below are sums of steady graph-window medians, excluding warmup.

| model / execution | wall ms/token | GPU windows ms/token | remainder ms/token |
| --- | ---: | ---: | ---: |
| MXFP4 solo control | 30.298 | 21.454 | 8.844 |
| MXFP4 dual control | 37.416 | 14.004 + 14.639 = 28.643 | 8.773 |
| MXFP4 solo matmul ablated | 5.091 | 1.986 | 3.105 |
| MXFP4 dual matmul ablated | 6.348 | 1.133 + 1.007 = 2.140 | 4.208 |
| Q4_K_M solo control | 33.056 | 22.331 | 10.725 |
| Q4_K_M dual control | 40.845 | 14.701 + 16.251 = 30.952 | 9.893 |
| Q4_K_M solo matmul ablated | 4.916 | 1.970 | 2.947 |
| Q4_K_M dual matmul ablated | 6.370 | 1.150 + 1.041 = 2.191 | 4.179 |

The split adds `7.189 ms` of GPU-window time on MXFP4 and `8.621 ms` on Q4.
Only `0.154` / `0.221 ms` remains when matmuls are skipped: **97.9% / 97.4% of
the added GPU-window time is in the matmul class**, including the fused FFN
route reached by the D138 ablation hook. This is a *timing attribution*, not a
valid model run: ablated output is corrupted. Q4 solo returned HTTP 500 when
its chat output could not be parsed, but its server log records the complete
64-token decode and all graph windows; only those internal timings are used.
The wall remainder is similar for the two unmodified controls, so the handoff
and host path do not explain the `~7-9 ms` decode gap.

### 7.10 G6: the slower short graph also occurs with one GPU

The rebuilt `llama-bench` ran `tg32`, `f8/f8`, MXFP4, graph timing enabled,
one repetition and its normal warmup. In partial-offload arms the remainder of
the 64 layers ran on CPU; **only GPU event windows are compared**, not the
CPU-dominated end-to-end rate. Logs: `build_logs/bench/d104-g6-*.log`.

| device / placement | GPU graph nodes | replay median ms |
| --- | ---: | ---: |
| ROCm0: 16 layers on GPU | 792 | 8.201 |
| ROCm0: 32 layers on GPU | 1704 | 14.401 |
| ROCm0: 48 layers on GPU | 2616 | 20.283 |
| ROCm0: 63 layers on GPU | 3466 | 22.816 |
| ROCm0: all 64 layers on GPU | 3656 | 21.258 |
| ROCm1: 32 layers on GPU | 1704 | 13.972 |
| ROCm1: all 64 layers on GPU | 3656 | 23.643 |
| 50/50: ROCm0 / ROCm1 | 1890 / 1766 | 13.853 / 14.448 |

The 32-layer graph costs `14.4 ms` on ROCm0 or `14.0 ms` on ROCm1 even when
the other GPU does no model work. This reproduces the ~14-ms dual-stage cost
without a second active GPU, so dual-GPU contention or the 20-KiB transfer is
not required for that rate. The 63-layer arm being slower than full offload
also warns against a simple constant `ms/layer` or one fixed setup fee.
Partial offload adds a CPU/GPU boundary and changes placement, so the sweep
does not by itself separate graph length, residency, and power state.

`GGML_TRACE_MMVQ_RESOURCES=1` on full and 32-layer ROCm0 arms found the same
**ten** MMVQ signatures (type, shape, grid, block, register count, occupancy);
the half arm introduced none. A changed MMVQ kernel route is not the cause.

### 7.11 G7: controlled idle shows a physical-device effect, not the whole gap

A temporary default-off `LLAMA_BENCH_DECODE_IDLE_MS` gate slept only *after*
`llama_synchronize` between tokens, keeping the model and graph fixed. The
gate was removed and `llama-bench` rebuilt after the experiment. The table
shows GPU event medians; wall TPS includes the deliberate sleep and is not a
speed comparison. Logs: `build_logs/bench/d104-g7-*.log`.

| placement | idle ms | ROCm0 graph ms | ROCm1 graph ms |
| --- | ---: | ---: | ---: |
| solo ROCm0, 64 layers | 0 / 20 / 50 | 21.271 / 22.357 / 22.327 | - |
| ROCm0 then ROCm1, 50/50 | 0 / 50 | 13.881 / 18.086 | 14.480 / 14.568 |
| ROCm1 then ROCm0, 50/50 | 0 / 50 | 14.335 / 18.599 | 13.960 / 13.774 |

The `~4.2 ms` idle sensitivity follows **physical ROCm0** when device order
is reversed; ROCm1 barely changes. ROCm0 is the display card. This establishes
a card-specific idle-state effect under a long forced pause, but current SM/
memory clocks were not recorded. It does **not** establish DVFS as the cause
of the normal `50,50` deficit: at zero added pause both devices have slow
short graphs, and ROCm1's 32-layer graph remains slow without ROCm0. On this
machine Adrenalin exposes only a maximum-frequency control, not a minimum;
`rocm-smi`/`amd-smi` are absent. Frequency locking must not be assumed.

**Narrow diagnosis:** the extra single-sequence dual decode time is almost
entirely the sum of slower matmul-class GPU windows for two shorter graph
segments. A second active GPU and a different MMVQ launch route are ruled out
as necessary causes. ROCm0 has an additional idle-sensitive component. The
reason each short graph delivers lower effective matmul throughput remains
open; current-clock telemetry or a per-kernel memory-traffic trace is needed
to distinguish power state, memory placement and graph scheduling.

### 7.12 Prefill pipeline: options and limits actually established

The balanced two-stage formula in section 7.3 limits **a given chunk count**,
not all two-device runs. More chunks reduce pipeline fill/drain loss but can
reduce per-chunk GPU efficiency: `ub 512/256` lost prompt throughput on this
L0 lane. This is an optimization tradeoff, not a proof that `2400 tok/s` is
impossible for all schedules or models. The present L0/L1 results are `1.50x`
and `1.60x` over matching MXFP4 solo controls; the 553-token one-chunk control
is `0.96x`, supporting an across-chunk pipeline mechanism.

Remaining concrete checks:

1. **Balance stage *time*, not model bytes.** The L0 `-ts 45,55` trial was
  neutral (`1967.9 -> 1961.0 tok/s`). Larger placement changes need per-stage
  service-time traces on the *same* prompt and residency checks before a
  claim of headroom. The earlier `6%` estimate used event-window sums that
  include warmup, so it is withdrawn.
2. **Choose chunk size with the kernel route.** The simple ideal benefits from
  more chunks, while the measured 512/256 runs slowed down. A new schedule
  must beat a same-lane `ub1024` control on wall prefill and then on decode;
  changing chunk count alone is not sufficient evidence.
3. **Exploit independent requests for throughput.** Two requests can provide
  separate tokens to pipeline, but cannot shorten a single request's
  autoregressive critical path. MTP changes that path by proposing multiple
  tokens; it needs an adjacent `spec=none` baseline and acceptance accounting.
4. **A different parallel topology requires a different collective.** Existing
  Windows row/tensor split paid many host-mediated reductions (D084/D085),
  and direct P2P bytes alone did not remove the synchronizations. This rules
  out a simple transport toggle, not every future collective design.

The next measurement for decode is current SM/memory clocks or a non-invasive
per-kernel memory trace on matching full and 32-layer MMVQ graphs. Adrenalin's
maximum-frequency slider cannot enforce a minimum clock; no such intervention
was used here.

### 7.13 G8 design: price MMVQ inside full and split HIP graphs

The G5 `MUL_MAT` ablation localizes the extra GPU time to the matmul class,
including fused FFN, but invalid outputs and changed dependencies prevent it
from proving that the MMVQ *body* is slower. D138 already measured the normal
Q4 decode as 80-91% MMVQ and rejected isolated Q4 `vec_dot` and launch-policy
edits. G8 asks a different question: does an extra, identical MMVQ pass cost
more when the model is split into two short HIP graphs than in one full graph?

Use a temporary HIP-only, default-off `GGML_ROCM_MMVQ_DUPLICATE_N=1` probe in
`mmvq.cu`. It repeats only the `ncols_dst == 1` MMVQ launch immediately after
the original, including the fused FFN route. The kernel assigns `dst` rather
than accumulating it, so the repeated launch must preserve the result. Capture
both launches in the same HIP graph; do not synchronize per node. Remove the
probe and rebuild the baseline binary after measurement.

Gate: same build and adjacent `N=0,1,0` controls, `llama-bench tg32`,
`spec=none`, `f8_e4m3/f8_e4m3`, `b8192/ub1024`, all 64 layers on ROCm0 versus
`-sm layer -ts 50/50 -dev ROCm0/ROCm1`. Start with the primary Q4_K_M model;
repeat on fitting MXFP4 as a residency control. Record wall decode and steady
`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING` medians separately for each device.

`llama-bench` separates device names with `/`; its comma separates benchmark
variants. The first attempted `-dev ROCm0,ROCm1` runs were two independent
one-device tests, not a dual split. Their `dual-a/b/c` logs are excluded; a
valid split must report `ROCm0/ROCm1` in the score row and two graph windows
of approximately 1890/1766 nodes.

Predictions and interpretation:

1. If the duplicated MMVQ time rises substantially more in the split arm,
  the short segment has a lower *marginal* MMVQ throughput. That points at
  memory/clock scheduling rather than a fixed graph-start cost. Repeat reads
  may hit cache, so this is not a direct DRAM-bandwidth measurement.
2. If duplicate marginal time is similar but the original split graph remains
  slower, the gap is in startup/dependency/placement around MMVQ. Inspect a
  single large MMVQ shape and current-clock telemetry before editing vec-dot.
3. If the duplicated pass changes greedy output, or control drift approaches
  the effect, reject this instrument; do not infer a kernel mechanism.

Do not use Adrenalin's maximum-frequency control as a clock lock. Native
Windows ROCm lacks the `rocprofv3` PMC route used on Linux, so this gate uses
HIP event windows and same-binary A/B rather than claiming SM/VRAM clocks.

First `tg32` A/B/A result (steady HIP event medians; both `N=0` controls
returned within `0.1 ms`). The `N=1` probe adds one bit-identical MMVQ launch
after each original launch. All valid split rows report graph nodes 1890/1766.

| model | placement | N=0 GPU ms | N=1 GPU ms | added GPU ms |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | ROCm0 | `22.10` | `32.46` | `10.36` |
| Q4_K_M | 50/50 | `14.44 + 16.01` | `24.75 + 28.28` | `22.58` |
| MXFP4 | ROCm0 | `21.27` | `31.41` | `10.14` |
| MXFP4 | 50/50 | `13.89 + 14.43` | `24.17 + 27.38` | `23.24` |

The same ~2.2x marginal gap appears on the fitting MXFP4 model, so Q4's
tight single-card VRAM budget is not required. **This is not yet a DRAM
bandwidth result.** Immediate repeated reads can hit cache, and the solo
`tg32` wall delta is ~22 ms although its GPU event delta is only ~10 ms.
Before drawing a kernel conclusion, repeat MMVQ only on ROCm0 or ROCm1 in
the split graph and trace host graph time. This checks whether the second
device event window absorbs upstream waiting or graph-launch work.

The MXFP4 split check used `GGML_ROCM_MMVQ_DUPLICATE_DEVICE=0` or `1` with
`GGML_TRACE_CUDA_GRAPH_HOST_TIMING=1` and scheduler split timing. Only the
selected device slowed:

| arm | dev0 GPU ms | dev1 GPU ms | dev0/dev1 host graph ms |
| --- | ---: | ---: | ---: |
| N=0, two controls | `13.83 / 14.02` | `14.46 / 14.53` | `0.59-0.65 / 0.53-0.57` |
| N=1 only ROCm0 | `24.23` | `14.65` | `1.14 / 0.78` |
| N=1 only ROCm1 | `13.72` | `26.23` | `0.60 / 0.64` |

Thus the second device event window does **not** absorb the first device's
extra time. The extra MMVQ work is local to the selected device; HIP host
graph launch adds at most `~0.5 ms` on the selected stage. The `tg32` wall
delta can also include graph capture and scheduler work, so use steady GPU
events for the kernel inference.

Next gate: `N=0,1,2` on full and split MXFP4 graphs with the same trace set.
If the second added MMVQ pass becomes much cheaper, warmup or cache reuse is
plausible; if both increments stay equal, a sustained rate or dependency
limit is more plausible. Neither pattern alone measures current clock or
DRAM bytes; the repeated kernels read identical weights.

Measured MXFP4 steady GPU event medians in that gate:

| placement | N=0 | N=1 | N=2 | increments |
| --- | ---: | ---: | ---: | ---: |
| solo ROCm0 | `21.27` | `31.45` | `36.42` | `+10.18`, then `+4.97 ms` |
| split ROCm0 | `13.90` | `24.22` | `33.93` | `+10.32`, then `+9.71 ms` |
| split ROCm1 | `14.42` | `27.40` | `38.35` | `+12.98`, then `+10.95 ms` |

The full graph's second duplicate is cheaper, while both short segments keep
a high incremental cost. Yet `tg32` wall time for solo N=2 is `74.0 ms/token`,
twice its `36.4 ms` GPU window; N=0 is `31.0` versus `21.3`. HIP graph host
`total_ms` grows only `1.1 -> 2.1`, and scheduler input copy stays `~0.6`.
The trace does not account for the widening wall remainder. Before calling
this a clock or DRAM effect, run a longer `tg128` N=0/N=2 pair to distinguish
per-run startup from steady per-token waiting outside the event window.

The `tg128` pair preserved the discrepancy: solo MXFP4 N=0 wall/GPU event
`30.61/21.30 ms/token`, N=2 `73.37/36.51`. The unaccounted remainder grew
from `9.31` to `36.86 ms/token`, so short-run startup is not its cause.
Scheduler CPU/ROCm input-copy totals hardly changed; steady host graph time
changed only `1.13 -> 1.78 ms`. A temporary default-off timer around
`llama_decode` and `llama_synchronize` in `llama-bench` is the next gate:
if `decode` grows, inspect host graph construction/scheduler; if `synchronize`
grows, inspect queued HIP/WDDM completion. Remove that timer after the gate.

The timed `tg128` pair: solo N=0 `decode 2.15 / synchronize 28.21 ms`, N=2
`2.91 / 70.29 ms` per token. The split pair was `18.45 / 15.71` at N=0 and
`39.91 / 40.35` at N=2. Most of the solo wall increase is in synchronization
outside the graph event window; the host-side `llama_decode` call is not its
source. Current events cannot identify whether that wait is WDDM queueing,
untraced HIP streams, or another backend fence.

Final locality check: repeat `N=0/1/0` with 32 MXFP4 layers on ROCm0 and the
remaining layers on CPU (`-ngl 32`). Use **only GPU event windows**, since CPU
offload dominates its wall TPS. If the extra MMVQ pass is still ~10 ms on this
short graph with ROCm1 idle, the high marginal cost does not require the
second GPU or its transfer. If it falls to ~5 ms, inspect dual scheduling.

The ROCm0 partial-offload check measured `14.05 / 25.12 / 14.35 ms` on its
1704-node GPU graph (`N=0/1/0`), i.e. `+10.92 ms` for the extra MMVQ pass.
ROCm1 did no model work. This matches split ROCm0's `+10.3 ms` closely and
rules out inter-device transfer or concurrent activity as necessary causes.
Repeat the same partial-offload gate with `-dev ROCm1` to test whether the
short-graph marginal cost also appears off the display card.

The ROCm1 partial-offload A/B/A returned `13.91 / 25.91 / 14.10 ms`, adding
`11.91 ms`. That matches split ROCm1's `+11.75 ms`; the result is present on
both physical cards with the other card idle. The earlier G6 resource logs
show the same MXFP4 MMVQ kernel signatures in full and half placements.
`vec_dot_mxfp4_q8_1` and the launch geometry therefore did not switch routes
when the graph was shortened.

**G8 measured verdict:** this program should investigate the MMVQ execution
environment, not start with a new quantized dot-product body. The normal
single-sequence split loses `~7-9 ms` of GPU time versus one full graph; G5
places `97-98%` of that excess in the matmul class. Repeating the live MMVQ
work costs `~10 ms` in one full graph but `~22-23 ms` across the two shorter
graphs, reproducibly on Q4_K_M and MXFP4. The short-graph cost also appears
when only 32 layers run on ROCm0 **or** ROCm1 and the other GPU is idle.
This rules out a changed MMVQ kernel signature, simultaneous GPU contention
and the inter-device copy as necessary causes. It does **not** distinguish
current clocks, cache residency, HIP graph scheduling or memory-request
behavior. The synthetic duplicated run is a diagnostic, not a speed candidate.

Next discriminating evidence is current GFX/MEM clocks plus GL2/DRAM request
counters on a matched full/half graph. Native Windows ROCm 7.2 has no
`rocprofv3`/SMI executable in this SDK, and Adrenalin on this PC exposes only
the *maximum* frequency, so there was no clock lock or clock claim. D138's
Linux ROCm 10 `rocprofv3` PMC gate (`GL2C_EA_RDREQ_*B`, GL2 hit/miss) is the
most direct follow-up when that host is available. A narrower Windows
alternative would be an in-kernel timestamp/byte-count probe on one MXFP4
shape, but it needs its own perturbation gate before any TPS claim.

Correctness and cleanup: a non-interactive `llama-server` greedy request
(`temperature=0`, seed `42`, 16 output tokens, MXFP4) returned the same
response message at N=0 and N=1 (SHA-256
`022221c7a45fd737d682a087446d9c22f60483f37b19c3d4f6941731aebeca73`).
The earlier interactive `llama-cli` attempt was interrupted and is not
evidence. Both diagnostic source patches were then removed with narrow edits;
`ggml/src/ggml-cuda/mmvq.cu` and `tools/llama-bench/llama-bench.cpp` have no
remaining diff. `llama-server` and `llama-bench` rebuilt successfully. The
post-restore MXFP4 solo `tg32` ran at `32.22 tok/s`, GPU event `21.271 ms`,
matching the pre-probe control `32.23 / 21.255`. No runtime candidate was
promoted. Artifacts are under `build_logs/bench/d104-g8-*`.

### 7.14 G9: is the excess per work unit, per graph, or per token?

G8 left three candidates: a length/duty effect on short graphs, a per-step
handoff, or a genuine per-byte rate loss. G9 attacks them with the existing
binary where possible.

**A. Uneven layer splits (`llama-bench tg32`, MXFP4, `f8_e4m3/f8_e4m3`,
`b8192/ub1024`, `-dev ROCm0/ROCm1 -sm layer`).** Steady HIP event medians,
`us/node` is the window divided by that stage's node count; solo reference is
`21.27 ms / 3656 nodes = 5.82 us/node`.

| `-ts` | dev0 nodes / ms / us-node | dev1 nodes / ms / us-node | wall tok/s |
| --- | --- | --- | ---: |
| 20/80 | 813 / 6.27 / 7.71 | 2843 / 23.17 / 8.15 | 26.88 |
| 35/65 | 1371 / 10.14 / 7.39 | 2285 / 18.20 / 7.96 | 28.25 |
| 50/50 | 1890 / 13.90 / 7.35 | 1766 / 14.57 / 8.25 | 27.78 |
| 65/35 | 2472 / 17.62 / 7.13 | 1184 / 10.46 / 8.84 | 28.81 |
| 80/20 | 3030 / 21.20 / 7.00 | 626 / 6.18 / 9.87 | 29.44 |

Per-node cost falls with stage length on both devices, but the wall gain is
small (`50/50 -> 80/20`: `+6.0%`) and no ratio reaches the solo `5.82`. Note
that the last device also carries the output layer (`~1.8 ms` of `lm_head`
per token), which inflates the short-stage `us/node` column; subtracting it
makes dev1 comparable to dev0 at equal length and leaves the `us/node` gap to
solo at `+20%` even for a 3030-node stage.

**B. Two tokens per decode step (`-np 2`, greedy, 64 tokens per request,
`spec=none`, MXFP4).** Total decode TPS across requests:

| placement | 1 token/step | 2 tokens/step | scaling | split/solo |
| --- | ---: | ---: | ---: | ---: |
| solo ROCm0 | 33.19 | 60.03 | `1.81x` | - |
| 50/50 split | 29.37 | 52.98 | `1.80x` | `0.885` -> `0.883` |
| 80/20 split | - | 55.26 | - | - |

Weight reads amortize as expected in both arms (per-stage window `13.96 ->
14.68 ms` for twice the tokens, i.e. ~half the GPU time per token), yet the
split/solo ratio does not move. The penalty is therefore proportional to
token work, not to the number of decode steps or handoffs. The `80/20` server
arm confirms the `-ts` direction on a second path (`55.26` vs `52.98` total).

**D. Restating the deficit as aggregate achieved bandwidth.** MXFP4 weights are
`13.54 GiB` (`14.54 GB`) per token plus roughly `1.04 GB` of `lm_head`; solo
takes `30.13 ms/token` (`33.19 tok/s`) and the `50/50` split `34.05 ms/token`
(`29.37 tok/s`), a real `+13%` measured from request timings alone, with no
event windows involved. Per stage the split moves `7.8 GB` in `13.96 ms`
(`559 GB/s`) and `8.24 GB` in `14.47 ms` (`570 GB/s`), i.e. `564 GB/s`
aggregate, against `~682 GB/s` aggregate solo. The stages run ~`17%` below the
solo byte rate. G9's synthetic arms (segmentation `+0-1.1%`, real `20 KB` host
handoff `+2.2-2.7%`, idle saturation `~+4%`) can account for roughly a third
of that; the remainder still needs per-kernel evidence. This restatement does
not depend on event-window semantics, so it survives the instrument caveat in
7.15.

Tool: `scripts/research/d104_np2_probe.py` (writes `build_logs/bench/d104-np2-*`).

**C. Does the ratio gain survive on the production lane?** `bench2` L2
(ctx `49152`, 30609-token prompt, 256-token decode, Q4_K_M, `f8_e4m3/f8_e4m3`,
`b8192/ub512`, `spec=none`, `-dev ROCm1,ROCm0 -sm layer`), one shot per
configuration, `1,1` repeated last as a drift control:

| `-ts` | decode tok/s | prefill tok/s | aggregate tok/s |
| --- | ---: | ---: | ---: |
| `1,1` (first) | 23.17 | 1582.6 | 8.42 |
| `1.2,0.8` | 23.37 | 1507.5 | 8.19 |
| `1.4,0.6` | 23.67 | 1326.1 | 7.55 |
| `0.8,1.2` | 22.92 | 1805.5 | 9.10 |
| `1,1` (repeat) | 23.23 | 1784.4 | 9.09 |

The `tg32` direction survives - more layers on the second device decodes
slightly faster (`23.23 -> 23.67`, `+1.9%`) - but its size does not: `+6%` in
`llama-bench` becomes `<=2%` here, any asymmetry costs prefill (`1784 -> 1326
tok/s`, `-26%`) and aggregate throughput, and the identical `1,1` configuration
drifted `1582 -> 1784 tok/s` (`+12.7%`) across the series, so prefill deltas
are indicative only. Decode repeatability on this lane was `0.3%`
(`23.17` vs `23.23`). Placement is not a lever on the 49K lane; keep `1,1`.

### 7.15 G9: what a one-card synthetic split actually costs

`scripts/research/d104_duty_probe.hip` (build:
`build_logs/d104-duty-probe.exe`) streams 8 GB of real q5_K blocks with a
faithful copy of the `ncols_dst=1` `mul_mat_vec_q` loop, so the byte stream and
vec_dot are the production ones. `wall` is host `steady_clock`, and the idle
gap is a measured busy wait, because HIP event windows turn out to include a
preceding host-side idle (see the instrument note below).

Segmentation arms, 8 GB total, 5 reps, wall medians:

| arm | ROCm1 ms (GB/s) | ROCm0 ms (GB/s) |
| --- | ---: | ---: |
| one contiguous stage | `12.935` (`618.5`) | `12.832` (`623.4`) |
| two stages, no handoff | `13.073` (`611.9`, `+1.1%`) | `12.834` (`623.3`, `+0.0%`) |
| two stages + 20 KB host handoff | `13.285` (`602.2`, `+2.7%`) | `13.118` (`609.9`, `+2.2%`) |
| two stages + handoff + 2 ms idle | `15.287` (`523.3`, `+18.2%`) | `15.176` (`527.1`, `+18.3%`) |

Idle sensitivity alone (1 GB chunks of `1.68 ms`, kernel time = wall minus the
measured spin): ROCm1 `1.689 / 1.737 / 1.751 / 1.761 ms` at gaps
`0 / 500 / 2000 / 8000 us`; ROCm0 `1.683 / 1.754` at `0 / 2000 us`. The rate
loss saturates at **about `+4%`** after any gap and does not grow with gap
length. The last row above is mostly lost duty cycle, not a slower kernel:
`2 ms` idle inside a `12.9 ms` baseline is `15.5 points` of the `18.2%`.

**Instrument note (important):** when the stream queue is drained, a HIP event
recorded *after* a host-side wait still receives a timestamp from *before* that
wait, so a window comes out as `gap + kernel`. The first version of this probe
used `std::this_thread::sleep_for`, which Windows rounds up to its `~15.6 ms`
timer tick, and produced a fictitious `3.6x` collapse. Use host wall minus a
measured gap, or keep the queue fed, before trusting any "device time" that
follows an idle period. This applies to previously recorded split-stage
windows as well.

**Combined verdict of G9:** segmentation, the host-staged 20 KB boundary and
per-stage idleness together account for roughly `1-2.7%` plus `~4%`, i.e. of
the order of a third of the observed `~11-13%` split deficit. The remainder is
not explained by graph length, tokens per step, handoff or idle gaps, on
either card. Next candidates are per-kernel counters/timestamps under the real
graph, or the same lane on a host with PMC profiling.

### 7.16 G9: which in-graph instruments actually work here

`scripts/research/d104_capture_probe.hip`
(`build_logs/d104-capture-probe.exe`) isolates the API surface on ROCm 7.2 /
gfx1201 / Windows:

- `hipStreamBeginCapture(0, ...)` on the **legacy default stream** fails with
  `operation not permitted when stream is capturing`, even when nothing is
  capturing, and then leaves the stream unusable for the rest of the process;
  a dedicated `hipStreamCreateWithFlags(..., hipStreamNonBlocking)` stream
  captures normally in all three modes (`global`, `thread-local`, `relaxed`).
- `hipEventRecord` **inside** a capture returns `no error` and does not
  survive: the captured graph contains the two kernel nodes and **no
  event-record node**. So "event pairs between kernels inside the captured
  graph" (the cheapest route to per-kernel split timings) is not available
  here; an in-graph probe must use in-kernel timestamps/byte counters, or
  build the graph explicitly with `hipGraphAddEventRecordNode` outside stream
  capture.
- Host-recorded event pairs around a replay are the instrument D104 has used
  so far, and 7.15 shows they absorb a preceding host idle when the queue is
  drained (`window = gap + kernel`). Both facts together mean the split-stage
  windows are a valid *upper* bound on device work but not a clean per-stage
  device time.

`scripts/research/d104_duty_probe.hip` now reports this verdict itself and
exits cleanly; its segmentation table reproduced on both cards
(`ROCm1`: contiguous `12.940 ms` / `618.3 GB/s`, two stages `+0.5%`, plus a
real `20 KB` host handoff `+3.4%`, plus `2 ms` idle `+18.6%`).

### 7.17 G9: burst clocks - the one number Windows could not read

Adrenalin reports only the maximum frequency and this ROCm does not expose
`s_memrealtime`/`s_memtime` for `gfx1201` (`needs target feature
s-memrealtime`; the `target(...)` attribute is ignored), so the clock is
derived from the in-kernel `clock64()` counter divided by a host wall kept
**outside** the idle gap. Design: pairs of identical `1 GB` bursts (`~1.7 ms`
each). `first` follows an idle gap of 0/6/13 ms, `second` runs straight after
`first`, so launch and submit costs are common to both and only the idle
differs. `cycles/byte` separates the two throttling modes: up means the memory
rate fell, flat-with-longer-time means the SM clock fell.

| card | arm | `cyc/B` 1st | GB/s 1st | `cyc/B` 2nd | GB/s 2nd | GB/s 2nd/1st |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ROCm1 | no idle | - | 592.3 | - | 586.9 | 0.991 |
| ROCm1 | 6 ms idle | - | 577.7 | - | 583.8 | 1.011 |
| ROCm1 | 13 ms idle | - | 575.3 | - | 585.0 | 1.017 |
| ROCm0 | no idle | - | 598.8 | - | 591.2 | 0.987 |
| ROCm0 | 6 ms idle | - | 526.1 | - | 589.3 | **1.120** |
| ROCm0 | 13 ms idle | - | 517.7 | - | 588.5 | **1.137** |

On the display card a short burst that follows `>= 6 ms` of idle runs
`12-14%` slower than the identical burst run back-to-back, and `cycles/byte`
did **not** rise (`0.976-0.995` of the warm value), i.e. the SM clock itself
was roughly `13%` lower for that burst - a genuine power-state ramp, not a
memory-rate loss. ROCm1 shows only `+1.0-1.7%`.

The ramp decays with burst length: at real stage size (one `12.9 ms` stream,
`14 ms` idle between repetitions) the same probe measures `12.831 ms` on ROCm1
(warm `12.940 ms`) and `12.961 ms` on ROCm0 (warm `12.82-13.03 ms`), so the
idle-driven loss at stage scale is `~0-1%` on both cards, not `12%`.
**DVFS is therefore real but not the missing term**: it can account for at most
about `1%` of the `~13%` per-token deficit at `50/50`, because the real stages
are `8x` longer than the bursts where the ramp is visible.

The same runs also expose a per-stage *host* cost that is idle-independent
(it appears in both `first` and `second`): `wall - gap - stream time` is
`~0.15 ms` per stage on ROCm1 and `~1.0 ms` on ROCm0, i.e. `1-8%` of a `13 ms`
stage, paid once per stage on a drained queue. That is the order of magnitude
left after 7.15 and is worth measuring directly inside the real split.

### 7.18 G10: what is NOT the cause - physical contention and graph churn

Three exclusions, each measured this session.

**A. Physical contention is ruled out.** Two independent `llama-server`
instances, one per card (`-dev ROCm1` / `-dev ROCm0`), same MXFP4 model, same
kv type, decoding at the same time at full load:

| card | alone | both busy | ratio |
| --- | ---: | ---: | ---: |
| ROCm1 | 30.96 t/s (`32.298 ms/token`) | 31.01 t/s (`32.251`) | `0.999` |
| ROCm0 | 33.55 t/s (`29.808 ms/token`) | 33.46 t/s (`29.886`) | `1.003` |

No degradation at all, and the aggregate is `96 tokens / 1.73 s = 55.5 t/s`.
So power envelope, thermals, PCIe/host staging and the memory controller are
all able to run both cards at their solo rates simultaneously. Whatever the
`50/50` split loses is created by the split execution itself, not by the
two-card configuration. Tool: `scripts/research/d104_two_server_contention.py`,
artifacts in `build_logs/bench/d104-contention/`.

**B. Graph churn is ruled out.** `GGML_TRACE_CUDA_GRAPH_STATE=1` on the
`50/50` lane shows 21 consecutive decode steps on *both* devices with
`use=1 update=0 props_changed=0 warmup_before=1 instance_before=1`, i.e. the
per-device graphs are captured once and replayed, never re-captured per token.
The only `props_changed=1` lines are warmup. (The same trace also confirms
the small output graph: dev1 runs `1766` nodes for `norm-33..` plus a separate
`17`-node graph ending in `result_output`.)

**C. The cross-device copy path is not the lever.** `GGML_ROCM_ENABLE_PEER_COPY=1`
(`29.375 t/s`) and peer copy plus `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`
(`29.307`) are within noise of the `29.082` control, so replacing the
host-staged `20 KB` handoff with a peer copy does not recover the loss.

**D. Graphs are worth ~2.5% in the split, and the no-graph lane is not a
fix.** `GGML_HIP_DISABLE_GRAPHS=1` at `50/50`: `28.359 t/s` with shorter stage
windows (`13.052` / `13.641 ms`) against `29.082` with graphs (`13.933` /
`14.581`). Disabling graphs buys nothing because the per-node launch cost eats
the window saving, which also rules out "remove the graphs" as a mitigation.

### 7.19 G10: state of the in-kernel counter instrument

`scripts/research/d104_mmvq_cycles_probe.cuh` plus three hooks in
`ggml/src/ggml-cuda/mmvq.cu` (not committed; the runtime is back at `HEAD`) read
`clock64()` inside the `ncols_mm` kernel and let the host total the weight
bytes it enqueued. It is the only remaining route that can price device work
without event windows, because captured events do not survive capture and host
windows absorb the host preamble.

Measured with it so far:

- the graph lane sees the launcher only at capture (fewer than `4000` calls in
a whole run), so per-token accounting requires `GGML_HIP_DISABLE_GRAPHS=1`;
- in that lane the counter is reproducible on device 0 and shows, for identical
shapes, `cycles/byte` values that differ from the solo lane by tens of percent,
which is the quantity to interpret;
- the device-1 ring reads `20-50x` inflated for the large `17408`-row shapes
while its `248320`-row samples agree with device 0, so the second-device path
of the instrument needs one more debugging round before its numbers can be
quoted (`clock64()` window semantics per device, not a lane conclusion).

The instrument, the calibration caveat (`cycles_per_us` from a spin kernel is
not the SM clock) and this artifact are recorded so the next session does not
have to rediscover them.

### 7.20 G10c: the deficit is inside the kernels - wall and cycles per byte

The G10b instrument was fixed twice. `clock64()` is a **per-SM** counter, so
subtracting timestamps taken on different SMs is meaningless: that is what
inflated the device-1 numbers. The working design keeps both timestamps on one
SM - a watcher block (block 0) reads the start, spins until the highest-index
block publishes a finish flag, then reads the end on its own clock. Slots are
zeroed in-stream right before the launch, warmup launches are skipped, and the
counter counts samples rather than launches.

Lane: `GGML_HIP_DISABLE_GRAPHS=1` (with graphs the launcher only runs at
capture), MXFP4, `spec=none`, 8-token prompt, 24 tokens, sampling window
tokens ~2-6 in both arms, capacity `1200` samples, skip `800` launches.

| arm | launches | valid | bytes sampled | cycles | `cyc/byte` |
| --- | ---: | ---: | ---: | ---: | ---: |
| solo `ROCm0` | 2003 | 1189 | 29.34 GB | 176.20 M | **0.006005** |
| split `dev0` | 2000 | 1100 | 25.21 GB | 174.32 M | **0.006916** |
| split `dev1` | 2006 | 1197 | 27.46 GB | 187.50 M | **0.006828** |

For the identical kernel shapes - the table covers `K=5120 rows=48/1024/6144/10240/12288/17408`
and `K=17408 rows=5120`, with byte counts matching to the megabyte between arms -
the split needs **`+15%` (dev0) and `+14%` (dev1) more SM cycles per byte** than
solo. Combined with the token-level wall time (`32.999` vs `29.125` t/s, i.e.
`+13%` wall time per byte for the same total bytes):

```text
cyc/byte   : x1.15
time/byte  : x1.13
=> f_sm ratio = 1.15 / 1.13 ~= 1.02   (SM clock unchanged)
=> bandwidth ratio = 1/1.14 ~= 0.87   (per-device effective bandwidth -13%)
```

So the loss is **not** DVFS of the SM clock, not host time and not the handoff:
during `50/50` execution each card moves weight bytes through its memory system
about `13%` slower. That also explains the monotone dependence on split balance
(`99/1` ~ solo, `50/50` worst): the balance sets how often each device alternates
~13 ms of work with ~13 ms of idle. Note the earlier DVFS probe measured the *SM*
clock and found the ramp only on 1.7 ms bursts, which is consistent: this new
loss is in bytes/cycle at an unchanged SM clock, i.e. a memory-side effect.

Only the MMVQ shapes are instrumented (`~83` launches/token, `~2.2 GB/token` of
the `~14.5 GB` a token reads), so the remaining weight traffic goes through the
MMQ path; the conclusion above is drawn for the shapes that were measured, where
byte counts are identical between arms.

Next experiment, cheap and decisive: reproduce the same duty pattern on **one**
card - ~13 ms of streaming work alternating with ~13 ms of idle - and measure
`cycles/byte` with this instrument. If it rises ~13-15%, the mechanism is
device-local and needs no split at all, and the mitigation has to target the
idle/work alternation (for example keeping both devices continuously fed) rather
than the handoff or the graph path.
### 7.21 G11: the loss is structural, and the useful configuration is one card

Four measurements close the question.

**A. Duty on one card does not reproduce it.** `scripts/research/d104_duty_probe.hip`
now carries the same one-SM watch-block counter (both timestamps from block 0,
finish flag from the highest-index block) and runs units of the streaming
`q5_K` kernel at real stage scale (`~12.9 ms`, `~9.4 GB` per unit, host wall
taken around the launch only, gap outside):

| arm (dev0) | `cyc/byte` | GB/s | unit ms | `cyc/byte` vs control |
| --- | ---: | ---: | ---: | ---: |
| back-to-back | 0.004698 | 625.8 | 12.78 | 1.000 |
| `+ 6 ms` idle | 0.004337 | 616.0 | 12.99 | 0.923 |
| `+ 13 ms` idle | 0.004199 | 614.2 | 13.03 | 0.894 |
| `+ 26 ms` idle | 0.004114 | 583.7 | 13.71 | 0.876 |

The wall time barely moves (`+2%`) while `cyc/byte` drops `11%`, so the derived
clock falls (`f = GB/s x cyc/byte` -> `~0.88`) and the **bandwidth is
preserved** (`0.98`). Dev1 is noisier (`0.95-1.06`) with the same weak trend.
So work/idle alternation on one card buys a power-state clock effect, not the
per-byte memory loss the split shows. Note this also revises 7.20: with the
clock not constant, the earlier `f_sm`/bandwidth split of the `50/50` numbers is
provisional.

**B. The kernel cost steps up only in the balanced regime.** Same instrument,
no-graph lane, `dev0`, 24 tokens, sample window tokens ~2-6:

| arm | `cyc/byte` (dev0) | wall cost vs solo |
| --- | ---: | ---: |
| solo | 0.006005 | 1.00 |
| `-ts 99/1` | 0.005989 | 1.00 |
| `-ts 80/20` | 0.005544 | 1.08 |
| `-ts 50/50` | 0.006929 | 1.12 |

`99/1` is solo exactly, `80/20` is even cheaper per byte on device 0, and
`50/50` costs `+16%`. The graph-lane per-node windows show the same shape and a
step between `90/10` and `80/20` (`6.01` -> `7.21 us/node` on dev0, against
`5.98` for solo), which is why only a strongly unbalanced split stays at solo
efficiency.

**C. Row split is not a mitigation.** `-sm row` on both cards (`-ts` unsupported
there) collapses to `1.59 t/s` with per-replay windows of `339 ms` (dev0) and
`315 ms` (dev1) against `29.291 t/s` and `13-15 ms` windows for the `50/50` layer
split: the per-layer cross-device reductions go through the slow host path, so
the configuration is 18x slower and is not a candidate despite keeping both
cards busy.

**D. The split cannot win a single stream, and it loses to one card under
concurrency too.** Layer split serializes the token: the two stage windows sum
to more than the solo window (`14.28 + 14.83 = 29.11 ms` against solo
`21.87 ms`). More importantly, one card with two concurrent slots beats every
dual configuration measured:

| configuration | streams | aggregate t/s |
| --- | ---: | ---: |
| solo, one card, `-np 2` | 2 | **59.4 / 60.4** (two reps) |
| split `50/50`, `-np 2` | 2 | 53.8 / 53.2 |
| split `90/10`, `-np 2` | 2 | 55.4 |
| two independent servers, one per card | 2 | 55.5 |
| solo, one card, `-np 1` | 1 | 32.85 |
| split `50/50`, `-np 1` | 1 | 29.3 |

The single card batches the two streams (`58-60 t/s` against `32.8` for one
stream), the layer split pays its boundary and its balanced-regime loss on top
of an inherently sequential pipeline, and two separate servers land between
them. For a model that fits in one card, the second card therefore does not
belong in the decode path at all - it is worth its slot only for prefill,
long context, or a second model instance.

### 7.22 G12: the row-split peer-copy combo aborted the process AND dropped the GPU driver

`llama-bench` started aborting during the row-split sweeps. A first forensics
pass concluded "the driver never reset"; **that was wrong** and is corrected
below, because it rested on an enumeration of permission-gated folders whose
empty output is not evidence of absence.

Corrected timeline for 2026-09-27 (all times local, `Windows Application` log,
provider `Windows Error Reporting`, event `1001`, plus `Application Error`):

| time | event | detail |
| --- | --- | --- |
| `12:47` | **bugcheck `0x3B`** (`SYSTEM_SERVICE_EXCEPTION`, `c0000005`) | dump `C:\Windows\Minidump\092726-19968-01.dmp`, `WATCHDOG`-era report `Kernel_3b_*`; `Kernel-Power 41` + `EventLog 6008`, machine rebooted `12:48:04`; the last bench artifact before it is a `rocm-...-L0` run at `12:36:27` |
| `16:08:23` | `d104-capture-probe.exe` faulted in `amdhip64_7.dll`, `0xc0000005` | earlier probe phase, separate issue |
| `16:46:50` | `llama-server.exe` faulted in `amdhip64_7.dll`, `0xc0000005` | earlier probe phase, separate issue |
| `17:51:43`, `17:52:13`, `17:54:25`, `17:55:54` | four `llama-bench.exe` fail-fasts, `0xc0000409` in `ucrtbase.dll` | the row-split peer-copy runs |
| same four seconds | four `LiveKernelEvent` `P1=141` watchdog reports | dumps `WATCHDOG-20260927-1751/1752/1754/1755.dmp`; 20 `Kernel_141_*` report dirs sit in `C:\ProgramData\Microsoft\Windows\WER\ReportQueue` |

So each unsupported-combination run produced **both** a GPU watchdog recovery
and a CRT fail-fast abort - the abort is the *consequence* (the device is left
in a faulted state, and the next lazy library init, rocBLAS/Tensile host, trips
over it), not the cause.

What misled the first pass, and what to use instead:

- `C:\Windows\LiveKernelReports` and `C:\ProgramData\Microsoft\Windows\WER\ReportQueue`
  need elevation: a non-elevated `Get-ChildItem` returns **nothing** and looks
  like "no dumps", so an empty listing must never be read as absence here;
- this platform does not log TDR as `Id 4101/4102` in the `System` log either -
  the authoritative sources are `Application` log `Windows Error Reporting 1001`
  (`Event Name: LiveKernelEvent`, `P1: 141`, with the dump path embedded) and the
  `Kernel_*` report directories;
- `rocblas\library` **does** carry `56` gfx1201 Tensile artifacts in both ROCm
  `7.1` and `7.2`, so the `Could not initialize Tensile host` text is a symptom
  of the faulted device, not a missing library (an earlier note claiming the
  library was absent is withdrawn).

Reproduction matrix (`llama-bench`, MXFP4, same model, full stderr captured):

| configuration | result |
| --- | --- |
| `-sm row` (peer copies off, default) | exit `0`, `pp256 64.30`, `tg8 1.51`, minutes of load, **no watchdog** |
| `-sm row` + `GGML_ROCM_ENABLE_PEER_COPY=1` | **abort** `0xc0000409`, Tensile error, **watchdog `P1=141`** |
| `-sm row` + `GGML_ROCM_ENABLE_PEER_COPY=1` + `GGML_CUDA_P2P=1` | exit `0`, `pp64 76.23`, `tg8 3.98` |

The code explains why. The knob is deliberately opt-in on Windows/RDNA4 because
"HIP peer copies on Windows/RDNA4 can silently corrupt cross-device tensors"
(`ggml/src/ggml-cuda/runtime/runtime_device.inc:50-53`). With the knob off, a 2D
cross-device copy takes the host-staged fallback
(`runtime/runtime_compute.inc:657-682`). With the knob on, the HIP branch issues
`cudaMemcpy2DAsync(..., cudaMemcpyDeviceToDevice)` **between two different
devices** (`runtime/runtime_compute.inc:693-698`, the call on line `697`, and
`ggml_cuda_MemcpyPeerAsync` uses `cudaMemcpyPeerAsync` on line `705`), while peer
access itself is only enabled when `GGML_CUDA_P2P` is set
(`runtime/runtime_device.inc:552-568`). So `GGML_ROCM_ENABLE_PEER_COPY=1` alone
requests peer copies on a pair that has not been granted peer access, and row
split multiplies those copies per layer - the illegal traffic is what the GPU
watchdog catches.

Consequences for the record:

- **never set `GGML_ROCM_ENABLE_PEER_COPY=1` on this machine** (and do not
  "repair" it with `GGML_CUDA_P2P=1`: peer copy was already measured neutral in
  the layer-split lane, 7.18, so there is nothing to gain and a driver drop to
  lose);
- keep peer copies off (the default) on this platform; row split must be measured
  with the host-staged path, which is the `1.49-1.61 t/s` figure in 7.21.C;
- the earlier `4.93 t/s` row-split figure came from the unsupported combination
  and is withdrawn as evidence about the row-split ceiling; the supported
  peer-copy configuration (`+ GGML_CUDA_P2P=1`) gives `3.98 t/s`, still ~`7x`
  below the layer split (`29.19 t/s`), so the row-split verdict does not change;
- the `12:47` bugcheck and the two `amdhip64_7.dll` access violations in the
  probe phase are **not** explained by this mechanism; they match the
  pre-existing machine instability already recorded in `AGENTS.md` ("driver
  drops during discovery and process teardown") and stay open;
- the `12:47` bugcheck in particular happened in the D104 `L0` ROCm bench lane
  (last artifact `12:36:27`, reboot `12:48:04`), so that lane carries a full
  machine bugcheck, not just an app crash.

### 7.23 G12b: peer access does not exist on this machine, so the only correct fix is to forbid the path

`scripts/research/d104_p2p_capability_probe.hip` answers the capability question
with **queries only** (no data is moved, precisely so the answer does not cost
another watchdog):

```text
devices=2 hip_runtime=70260201 hip_driver=70260201
dev0 AMD Radeon RX 9070 XT arch=gfx1201
dev1 AMD Radeon RX 9070 XT arch=gfx1201
canAccessPeer(0->1) err=0(hipSuccess) can=0
  p2pAttr(0->1) native_atomic err=400(hipErrorInvalidHandle) val=-1
canAccessPeer(1->0) err=0(hipSuccess) can=0
  p2pAttr(1->0) native_atomic err=400(hipErrorInvalidHandle) val=-1
probe done (no copies were issued)
```

So the driver grants **no** peer access in either direction and exposes no P2P
attributes. Two consequences:

- the direct device-to-device branch can never be legal on this pair; there is
  nothing to "enable", and the guard in 7.22 is not conservative - it is simply
  correct for this platform;
- the `+ GGML_CUDA_P2P=1` row of the 7.22 matrix is **withdrawn**: since
  `cudaDeviceCanAccessPeer` returns `0`, that knob enabled nothing, so the run
  (`pp64 76.23`, `tg8 3.98`) used the same illegal traffic and merely happened not
  to crash. It is evidence of nothing except short-run luck.

The safe path already exists and is already as good as this platform allows:
`runtime_backend.inc:141-200` stages cross-device copies through
`ggml_cuda_host_malloc` (pinned) with a slot ring, `cudaMemcpyAsync` D2H ->
`cudaEventRecord` -> `cudaStreamWaitEvent` on the destination stream ->
`cudaMemcpyAsync` H2D, i.e. asynchronous pinned staging. It is gated behind
`GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`, and it is **neutral in every lane
measured**, so the transfer path holds no recoverable performance:

| lane | scheduler staging (default) | async pinned staging |
| --- | ---: | ---: |
| row split `pp64` / `tg8` | `29.12` / `1.49` | `28.03` / `1.49` |
| layer split prefill / decode (7.4) | `1967.9` / `25.14` | `1949.4` / `25.00` |

Both safe configurations ran today with **no** new watchdog or AppCrash entry
after `18:00` and both adapters reporting `Status OK`.

What a repair in this fork would look like, in order of value:

1. couple the two knobs so the illegal state is unreachable:
   `ggml_cuda_peer_copy_enabled()` (`runtime_device.inc:41-57`) must require
   *enabled peer access* as well as the opt-in, where the "enabled" flag is set
   only inside the `GGML_CUDA_P2P` block (`runtime_device.inc:552-566`) and only
   for pairs whose `cudaDeviceCanAccessPeer` returned `1`; today an env var alone
   is enough to take the direct path;
2. log the capability result per pair in that block (it currently logs nothing,
   which is why the number had to be obtained with a separate probe);
3. make a failed direct copy fall back to host staging instead of aborting:
   the HIP branch returns `cudaMemcpy2DAsync(..., DeviceToDevice)`
   (`runtime_compute.inc:697`) and callers turn any error into a fail-fast
   (`runtime_backend.inc:126`, `runtime_buffers.inc:482`), so one bad copy kills
   the process instead of degrading.

None of this changes the default path's behaviour (the default never enters the
peer branch), which is why it can be validated with a rebuild plus a short
`llama-server` smoke rather than a benchmark sweep.

## 8. G13: the dual story restated, and the ranked paths forward

### 8.1 Measured matrix, one session

`Qwen3.8-27B-UD-MXFP4-requant`, f8 KV, `b8192/ub1024`, `-sm layer`, single
stream, `bench2`, 2026-09-27 `18:34-19:05`, build `e648079e8`:

| level | ctx | configuration | decode t/s | prefill t/s | acceptance |
| --- | --- | --- | ---: | ---: | ---: |
| L0 | 8k | one card, `spec=none` | 31.96 | 1282 | - |
| L0 | 8k | one card, MTP `n3` | **57.67** | 1259 | 41/64 = 64.1% |
| L0 | 8k | layer split, `spec=none` | 27.55 | 1848 | - |
| L0 | 8k | layer split, MTP `n3` | 52.68 | 1730 | 41/64 = 64.1% |
| L1 | 16k | one card, MTP `n3` | **48.67** | 1249 | 76/153 = 49.7% |
| L1 | 16k | layer split, MTP `n3` | 44.39 | 1817 | 76/153 = 49.7% |
| L2 | 49k | layer split, MTP `n3` | 38.34 | 1732 | 153/303 = 50.5% |
| L2 | 49k | layer split, MTP `n6` | 35.65 | 1746 | 177/462 = 38.3% |
| L2 | 49k | layer split, MTP `n8` | 32.42 | 1743 | 170/669 = 25.4% |

What this says:

- **MTP is the decode lever, not the topology**: `+80%` on one card
  (`31.96 -> 57.67`), and it is the same draft acceptance on both topologies
  when the level matches, so the split does not degrade draft quality;
- the dual penalty is real but **small** - `-13.8%` (`none`, L0), `-8.7%` (MTP,
  L0), `-8.8%` (MTP, L1) - far smaller than the 2x the topology cannot deliver;
- **the model now fits one card up to 16k with MTP** (`13.53 GiB` weights
  `+ ~1 GiB` f8 KV), so for interactive single-stream work up to 16k the second
  card is not needed at all;
- `spec-n > 3` is not a lever: acceptance collapses (`50.5% -> 38.3% -> 25.4%`)
  and decode follows it down, so `n3` stays the local optimum, as D138 found;
- L2 (49k) is the only level where the split is **mandatory** for MXFP4
  (`13.53 + 3.1 GiB` of KV exceeds the `~14.9 GiB` free on a card), and there
  MTP still buys `+39%` over `none` (`27.5` class -> `38.34`).

### 8.2 The mechanism, as it now stands

Not bandwidth (two independent servers each hold their card at full speed),
not the copy path (20 KiB/token boundary; async staging neutral; peer copy
impossible by capability), not HIP graphs (stable, not re-captured). The
remaining explanation is the **idle-gap clock loss** measured by the single-card
duty probe (7.20): a 6 ms pause already costs `7.7%`, 13 ms `10.6%`, 26 ms
`12.4%`, with bandwidth holding (`0.98`) and derived clock falling (`0.88`). A
balanced split inserts per-token idle windows of exactly that order on each
card, and the `9-14%` measured loss matches the probe's prediction. Any topology
that makes one card idle while the other works pays it.

### 8.3 New defect: the MTP step is latency-bound, and 3x worse on the second card

Three separate runs of the *same* solo MTP config on `ROCm1` gave `18.61`,
`18.56`, `18.62 t/s`, while the same card without MTP gave `31.46` and `ROCm0`
with MTP gave `57.67`. Ruled out by measurement:

| hypothesis | test | result |
| --- | --- | --- |
| draft context landed on the wrong device | grep for `ROCm0` in the `-dev ROCm1` run | **0 mentions**, everything `ROCm1` |
| the device hidden-state handoff | `LLAMA_MTP_DEVICE_HANDOFF=0` | `18.62` vs `18.56` traced - no effect |
| raw host path too slow | `scripts/research/d104_host_path_probe.hip` | 80 KiB H2D `0.107` ms (`dev0`) / `0.105` ms (`dev1`), pinned `0.080/0.065` ms |
| acceptance differs | server log | identical (`0.64062`, `41/64`) |

The probe also shows large transfers *are* asymmetric: 256 MiB H2D `20.24` ms
(`dev0`, `12.6 GB/s`) vs `38.99` ms (`dev1`, `6.6 GB/s`), although both adapters
report `PCIe Gen5 x16` (`DEVPKEY_PciDevice_CurrentLinkWidth=16`, speed `5`).
So the `37-133 ms` logged for an 80 KiB draft-embedding transfer is a **wait**,
not a copy: the MTP loop serializes CPU `GET_ROWS` (visible as
`split=1/2 backend=CPU ... GET_ROWS:mtp_tok_embd-64`) -> H2D -> a tiny draft
graph -> sync, per step, and that serialization costs ~`150 ms` per step more on
device 1. Cut it and both lanes gain, since dual MTP keeps both cards in the
same loop.

### 8.4 Paths forward, ranked

| # | path | effort | why it can pay |
| --- | --- | --- | --- |
| 1 | use one card whenever the model fits (up to 16k today, with MTP), second card for a second instance | config | `+9..14%` single-stream today; second card stops being idle |
| 2 | cut the MTP step latency (draft embedding on device, fewer syncs per step) | small patch | the winning lane is bound by it; helps solo and dual alike |
| 3 | independent draft model on card B (`--model-draft`), target verifies on card A | needs a small Qwen GGUF (none local) | card B does genuinely parallel work; speculation without the split penalty |
| 4 | cross-request pipeline: prefill on card B, decode on card A, KV handoff (64 KiB/token f8, 256 MiB for a 4k prompt) | engine work | the only structural 2x for serving; prefill is the one stage that already scales 1.5-1.6x |
| 5 | clock keeper / fill the idle gaps with real work | probe first, then engine | recovers the `9-14%` without touching the topology |
| 6 | speculative layer pipeline (run token `t+1`'s first half during token `t`'s second half) | deep engine work | halves single-stream latency in theory; rejects work on a wrong guess |

### 8.5 Rejected by measurement (today)

- `spec-n 6/8` on the long lane (acceptance collapse, decode `38.34 -> 35.65 -> 32.42`);
- the MTP device handoff as the cause of the device-1 slowdown;
- a misplaced draft context on the wrong device;
- host-path bandwidth as a dual bottleneck (small copies are `0.1` ms on both cards);
- the earlier claim that the split hurts MTP more than plain decode: at matched
  levels the penalty is `-8.7%` (MTP) vs `-13.8%` (plain), i.e. MTP *absorbs*
  the idle gaps slightly better, not worse.

## 9. G15: code-level search for the dual decode loss, and the platform ceiling

Scope set for this session: remove the dual decode loss **by changing code
paths only**. The lane contract is fixed and was not varied: MXFP4 requant, `f8`
KV, `b8192/ub1024`, one sequence, `-dev ROCm1,ROCm0 -sm layer`, `spec=none`, no
MTP, `build-rocm72`. Every arm below changes a code path, not the lane.

### 9.1 A/B results (same session, L0, 64 decode tokens)

| arm (code path changed) | solo t/s | dual t/s | dual/solo |
| --- | ---: | ---: | ---: |
| default (MMQ for MXFP4, `max_ne11=4096`) | 32.064 | 28.136 | **0.878** |
| `GGML_MMQ_RDNA4_MXFP4_MAX_NE11=1` (decode leaves MMQ) | 32.113 | 28.280 | **0.881** |
| `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` (boundary off the host block) | - | 26.526 | - |
| `GGML_SCHED_SPLIT_TIMING=1` control for the two rows above | - | 28.017 | - |

Reading:

- the kernel-path choice is **not** where the dual loss lives: routing the whole
  MXFP4 decode off MMQ changes decode by `+0.2%` solo and `+0.5%` dual, and the
  dual/solo ratio is unchanged (`0.878` vs `0.881`). That is the cleanest
  available falsification of "the split's slower per byte because of the kernel
  route" - including the caveat that the in-kernel counter of 7.20 covered only
  the `2.2 GB` MMVQ share of the `14.5 GB` per-token traffic;
- the async cross-device staging does what it says - the boundary row collapses
  from `copy=13.8-15.8 ms` to `copy=0.023-0.034 ms`
  (`build_logs/bench/d104-g15-boundary-async*`) - and decode gets **worse**
  (`26.53` vs `28.02`), because that host block was never on the GPU timeline:
  the host was waiting for work that had to run anyway. Removing it adds a
  device-side event round trip instead.

### 9.2 What the new two-card probe settled

`scripts/research/d104_corun_probe.hip` (build recipe in the file header; the
MSVC STL must be the `14.44` headers or `__clang_hip_cmath.h` fails to compile
against `14.51`). It streams real `q5_K` blocks with the production
`ncols_dst==1` `mul_vec_q` loop on both cards and times every launch with the
same one-SM watcher as the duty probe. Arms per card: `8.45 GB` in four `2.11 GB`
launches; the queue is drained so a span cannot absorb SM-slot waiting.

| arm | per-card rate | `cyc/byte` |
| --- | ---: | ---: |
| solo (other card idle) | `594-608 GB/s` | `0.0042-0.0050` |
| `alt` - cards take turns, the split's real structure | `294 GB/s` per card, full solo rate per stage | `0.0041-0.0049` |
| `corun` - both cards stream at the same time | `291-301 GB/s` per card, **`~601 GB/s` aggregate** | `0.0041-0.0050` |
| `spin` - pure ALU, no memory | solo wall `114 ms`, corun wall `239 ms` (`2.10x`) | - |

Two facts follow, and they bound the whole problem:

1. **The second card adds no memory bandwidth on this machine.** Two
   simultaneous `8.45 GB` streams finish in the same wall time one stream needs
   (`~29 ms` vs `~14 ms`), i.e. each card gets half. The two GPUs share a
   power/clock budget: the pure-ALU arm doubles in wall time when both cards run
   it, so this is a clock/issue-rate ceiling, not a memory-controller artifact
   of the model.
2. **Taking turns is free per byte.** The `alt` arm - exactly the split's
   structure, one card working while the other waits - runs at full solo rate.
   So the split's serialization is *not* what costs; something in the real chain
   does.

Consistent with both: the two-server contention test (7.18) found no
cross-card degradation for *non-saturating* decode work, and no scheduler,
copy-path, graph or pipeline setting tested in 7.5/7.18/9.1 moves the ratio.

### 9.3 Accounting of the real dual token (traced)

`GGML_SCHED_SPLIT_TIMING=1` on the L0 dual control (`d104-g15-boundary-ctl`),
decode rows only (`compute < 100 ms`), 84 splits per backend:

| backend | splits | nodes | `sum copy` | `sum compute` | mean total |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU (input-embedding `GET_ROWS`) | 84 | 84 | `0.5 ms` | `11.0 ms` | `0.140 ms` |
| ROCm1 (first stage) | 83 | 164838 | `100.6 ms` | `129.8 ms` | `2.778 ms` |
| ROCm0 (second stage) | 83 | 154546 | `3201.1 ms` | `118.4 ms` | `39.996 ms` |

`compute` here is the enqueue cost of the stage graph (`1.4-1.6 ms`), and the
`ROCm0` `copy` column is the host blocking in the input-copy loop - `~38.6 ms`
per token, i.e. the host sits inside `ggml_backend_synchronize(ROCm1)` while
ROCm1's queued work drains. Neither number is device work that a better
scheduler could delete; both are the host tracking the serialized chain.

### 9.4 Verdict for the fixed lane

- The dual decode loss is **not** recoverable by the code paths that were
  available to test: kernel route (`0.878` vs `0.881`), boundary mechanism
  (async staging is worse), peer copy (7.18/7.23), pipeline copies, graph
  toggles, split ratios, tokens per step (7.14B keeps the ratio at `0.883`).
- It is also bounded by the platform: with two cards the machine yields one
  card's worth of bandwidth, and a strictly serial layer chain cannot beat one
  card. Any plan that promises dual decode *above* solo on this box needs a
  mechanism that overlaps independent work, not a better split of one stream.
- What remains open and is still worth measuring, in order: the `~3.7 ms/token`
  of chain latency that the traced numbers cannot attribute (host preamble per
  stage, event round trips on the double-buffered split copies), the stage-level
  per-byte rate (`564 GB/s` per stage against `682 GB/s` solo in 7.14D), and the
  extra CPU split per token that the dual lane carries and solo does not
  (`GET_ROWS:model.input_embed`, 1 node, 84 times).

## 10. G16: where the dual decode loss actually goes

The question for this section is diagnosis, not a new configuration: *why* does
a 50/50 layer split lose about `12%` of single-stream decode when nothing is
copied across the bus except `20 KiB` per token?

### 10.1 Where the time is, same session and same instrument

Lane unchanged: MXFP4 requant, `q8_0`/`q8_0` KV (`--kv-k q8_0`, the lane's
"f8"), `b8192/ub1024`, `spec=none`, `-sm layer`, `build-rocm72`, L0, 64 decode
tokens, `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1`, logs
`build_logs/bench/d104-g15-rate-{solo,dual}`.

| lane | decode t/s | wall ms/token | device windows ms/token |
| --- | ---: | ---: | ---: |
| solo `ROCm0` | 31.353 | 31.89 | **21.008** (76 graphs, median, 3848 nodes) |
| dual `ROCm1,ROCm0` | 27.393 | 36.51 | **14.549 + 14.981 = 29.530** |

Split of the difference: device windows `+8.52 ms`, everything outside the
windows `-3.91 ms` (10.88 to 6.98). **The entire penalty sits inside the device
windows**, and the host side actually gets *cheaper* in the dual lane because
the host has more slack while the two cards take turns. This is the same
conclusion 7.9 reached with event windows, now reproduced with the byte counts
to match.

**G23 correction (section 16):** this arithmetic partitions stream-event
windows, not pure kernel execution. A controlled host barrier can enlarge an
event window by ~5 ms without changing wall time materially. The quoted
`+8.52 ms` cannot by itself locate the decode penalty inside GPU kernels.

### 10.2 The same bytes, priced per stage

Per-layer bytes are exact for this file
(`scripts/research/d104_layer_bytes.py`, 866 tensors, `14.523 GB` total):
layers `0..32` = `6.677 GB`, layers `33..64` = `6.495 GB`, `output` (lm_head)
`0.675 GB`, `token_embd` `0.675 GB` (never streamed - the CPU `GET_ROWS` reads
one row). So one decode token streams `13.784 GB` of weights in solo and
`6.677 + 7.170 = 13.847 GB` in the split, i.e. the same bytes.

| lane / stage | window ms | weight GB | GB/s |
| --- | ---: | ---: | ---: |
| solo, all layers + `output` | 21.008 | 13.784 | **656** |
| dual stage 1 (layers `0..32`, `ROCm1`) | 14.549 | 6.677 | **459** |
| dual stage 2 (layers `33..64` + `output`, `ROCm0`) | 14.981 | 7.170 | **479** |

Both stages run `27-30%` below the solo rate, and they agree with each other
within `5%` **on different cards** - so this is not one weak card, and not a
one-sided boundary effect.

### 10.3 The law: per-byte rate grows with the length of the device program

Three independent instruments, from three different sessions, say the same
thing - a *shorter* program gets less bandwidth per byte:

1. **In-kernel counter on the MMVQ class** (7.20 and the G11 arm recorded in
   `build_logs/bench/d104-np2-g11-*`): `cycles/byte` on this lane is `0.005989`
   at `99/1` against `0.006005` solo (equal), and `0.006929` at `50/50`
   (`+16%`). The instrument covers `2.2` of `14.5 GB` per token, so read this as
   "the MMVQ share follows the split balance", not as a full-lane number.
2. **Synthetic stream probe** (`d104_corun_probe.hip`, 9.2): a pure `q5_K`
   stream is *not* rate-limited by program length - `2.11 GB` stages ran at full
   solo rate, and 7.15 found only `+1.1%` for two `4 GB` stages. So the law is a
   property of the real mixed graph, not of raw streaming.
3. **`-ts` ladder, priced in bytes** (7.14A, `llama-bench tg32`, one card plus
   the other): stage rates run `442-523 GB/s` at every balance, always below
   solo, and the rate rises with the stage's bytes (a `2.8 GB` stage lands at
   `~445 GB/s`, an `11 GB` stage at `523 GB/s`).

So the split's cost is not a crossing, not contention and not the kernel route:
it is that **a half-length device program delivers roughly `460-480 GB/s` where
the same card delivers `656 GB/s` for one full-length program**, and the two
half-length programs are serialized by the token dependency, so their windows
add.

### 10.4 What this rules out, with the measurement that did it

| candidate | measurement | verdict |
| --- | --- | --- |
| cross-device copy / handoff | `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`: boundary `copy` `13.8-15.8 ms -> 0.023-0.034 ms`, decode `28.02 -> 26.53` | not the cause; the host block was waiting for work that had to run anyway |
| both cards competing for memory | `d104_corun_probe.hip`: co-run halves each card (`291-301 GB/s` each, `~601 GB/s` aggregate) but the split's stages are serialized, and the `alt` arm shows taking turns is free per byte | concurrency is not the mechanism (and the platform gives one card's aggregate anyway) |
| kernel route (MMQ vs the alternative) | `GGML_MMQ_RDNA4_MXFP4_MAX_NE11=1` on both lanes: `0.878` vs `0.881` dual/solo | not the cause |
| graph settings / pipeline copies / tokens per step | 7.5, 7.18D, 7.14B | all neutral |
| work imbalance | both stages are `6.677` and `7.170 GB` - balanced to `7%` | not the cause |

### 10.5 The open part, and the code step that closes it

*Why* a shorter program loses rate is still unmeasured: the candidates are a
fixed prologue/epilogue share (`output` matvec `0.675 GB`, embedding gather,
sampling, position/mask prep - `10%` of a half stage, `5%` of a full one),
dependency bubbles between kernels (a constant count per token is twice the
relative cost in half the bytes), and the memory pipeline taking time to reach
peak after the other card's stage.

The next step is a code measurement, not a configuration: re-apply the
`d104_mmvq_cycles_probe.cuh` hooks and extend the same same-SM watcher to the
**MMQ tile kernels and the f8 FA kernel**, then run `99/1` and `50/50` on this
lane and compare cycles/byte at matched shapes. That is what separates
"memory-side rate loss inside the longer kernels" from "time between kernels",
and it decides whether the fix belongs in the kernels or in how the per-token
graph is submitted.

## 11. G18: the loss is a serialized sampling loop, not device bandwidth

Same lane, same session, build `e648079e8` plus a local build with the
env-gated `d104_mmvq_cycles_probe.cuh` hooks in `ggml/src/ggml-cuda/mmvq.cu`
(the probe was off for every run below; the hooks were reverted afterwards).
Lane: `models/Qwen3.8-27B-UD-MXFP4-requant.gguf`, f8 KV, `b8192/ub1024`,
`--spec none`, dual = `ROCm1,ROCm0 -sm layer -ts 1,1`.

### 11.1 The control that flips the sign: sampling loop vs no-sampling loop

The same model, the same split, the same cards give a loss in one harness and
none in the other, and the difference is whether the *next* token depends on the
*previous* token's output.

| harness (identical model / KV / FA) | solo one card | dual 50/50 | dual / solo |
| --- | ---: | ---: | ---: |
| server loop, sampling, 3 shots | 30.03 / 30.03 / 31.77 t/s | 25.32 / 26.09 / 24.52 t/s | 0.84 / 0.87 / 0.77 |
| server loop + MTP draft n=2 | 57.23 / 56.01 t/s | 52.35 / 48.55 / 45.38 t/s | 0.91 / 0.87 / 0.81 |
| `llama-bench` tg64, no sampling, `-p 512 -b 1024 -ub 512` | 29.88 (`ROCm0`) / 29.62 (`ROCm1`) | **30.29** | **1.01** |
| `llama-bench` tg64, no sampling, bench2-style `-p 4000 -b 8192 -ub 1024` | 29.92 | 28.92 / 29.73 / 29.63 / 30.38 | 0.97 - 1.02 |

In a sampling loop the next token's embedding exists only after the last layer
of the previous token ran on the second card, so the 65-layer chain is strictly
serial and the split can only add cost. In `llama-bench` tg the loop feeds a
fixed token, token `k+1`'s stage A does not depend on token `k`'s stage B, the
host runs ahead and the two cards overlap on their own - and the dual lane is
at solo speed. This also explains why the server-lane dual is *unstable*
(`22.9 - 26.1 t/s` over five runs of the same configuration): the boundary puts
the host on the critical path once per token, so host jitter lands directly in
the token time, while the `llama-bench` lane (host always ahead) is stable.

### 11.2 The platform is not the limit: two independent decodes on two cards

Two `llama-bench` processes, each a whole model on one card, started at the same
time (bench2-style config, `tg64`):

| card | solo | concurrent | loss |
| --- | ---: | ---: | ---: |
| `ROCm0` | 29.88 t/s | **27.42 t/s** | -8.2% |
| `ROCm1` | 29.62 t/s | **27.32 t/s** | -7.8% |
| aggregate | 29.88 t/s | **54.74 t/s = 1.83x** | - |

Two cards *do* run two decode streams at ~92% each and the aggregate is 1.83x
one card. Section 9.2's "aggregate ~601 GB/s, i.e. one card's worth for two
cards" is refuted: that number came from a single-kernel probe whose arms were
read per-launch, not from a real overlap. There is no platform clock or
bandwidth ceiling here.

### 11.3 In-kernel accounting at matched shapes: the kernels are not the cause

`GGML_MMVQ_CYCLES` (one-SM watcher, `GGML_MMVQ_CYCLES_SKIP=400`, capacity 3000,
`GGML_HIP_DISABLE_GRAPHS=1`, one process per lane, median over samples per
shape), cycles per byte, matched shapes only:

| shape (K x rows) | bytes | solo | dual dev0 | dual dev1 | mean(dual)/solo |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5120 x 248320 | 675.4 MB | 0.006657 | 0.006174 | - | 0.93 |
| 5120 x 17408 | 47.3 MB | 0.011863 | 0.010688 | 0.008145 | 0.79 |
| 17408 x 5120 | 47.3 MB | 0.005297 | 0.004549 | 0.003044 | 0.72 |
| 5120 x 12288 | 33.4 MB | 0.006800 | 0.006257 | 0.005041 | 0.83 |
| 6144 x 5120 | 16.7 MB | 0.006247 | 0.005640 | 0.004427 | 0.81 |
| 5120 x 10240 | 27.9 MB | 0.006831 | 0.006282 | 0.005069 | 0.83 |

At every matched shape the split lane spends *fewer* cycles per byte than solo
(0.72 - 0.93x), i.e. the memory-bound kernels are not what degrades. Whatever
the split costs, it happens between kernels and around them.

Instrument pitfall found on the way: the spin on the completion flag must be
`volatile`. With a plain load the compiler hoists it out of the loop and the
"span" collapses to the watcher block's own runtime; the first run of this probe
reported `0.0002 - 0.0003` cyc/byte (a 30x understatement) until the load was
made volatile.

### 11.4 The per-stage GB/s "law" is a stage-length artifact

Same session, `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING`, decode windows per token:

| lane | stage bytes | window | priced rate |
| --- | ---: | ---: | ---: |
| solo `ROCm0` | 13.848 GB | 21.006 ms | 659 GB/s |
| dual 50/50 | 6.677 GB (`ROCm1`) | 14.549 ms | 459 GB/s |
| dual 50/50 | 7.171 GB (`ROCm0`) | 14.981 ms | 479 GB/s |
| dual `-ts 0.01,0.99` | 13.644 GB (`ROCm0`) | 19.047 ms | **716 GB/s** |
| dual `-ts 0.01,0.99` | 0.204 GB (`ROCm1`) | 0.569 ms | 358 GB/s |
| dual `-ts 0.99,0.01` | 13.848 GB (`ROCm1`) | 17.898 ms | **774 GB/s** |

A card that holds (nearly) the whole model runs *faster than solo* (716 - 774 vs
659 GB/s). The `459 - 479 GB/s` of the 50/50 split is therefore not a device
rate at all: it is what you get when you price a short program that is executed
inside a serialized pipeline. The 50/50 window sum (`29.53 ms`) is exactly the
token time minus the exposed host time, and the handoff line makes the
serialization visible: `l_out-32`, 20480 B, `ROCm1 -> ROCm0`, `copy = 21.0 ms`
median per decode token (78 occurrences). The copy op is not transferring 20 KB
slowly; it is blocking on the source stream's drain (prologue + graph), and that
drain is the second half of the pipeline starting late.

Context is not the mechanism either (one process, np2 probe): solo
`30.60 t/s` at ctx 256 vs `30.47 t/s` at ctx 4096; split `23.10` vs `23.00`.
Attention and KV size are flat in both lanes.

### 11.5 MTP does not change the ratio

MTP is a large win in both lanes (solo `30.03 -> 57.23/56.01 t/s`, dual
`25.32 -> 52.35/48.55/45.38 t/s`, acceptance 39/47 - 37/51, draft n=2), but the
dual/solo ratio is the same with and without it (`0.87 - 0.91` vs `0.77 - 0.87`).
Today's MTP path does not pipeline drafts across the two devices; it puts
`n+1` columns through the same serial chain, which amortizes the fixed per-stage
cost a little but does not remove it.

### 11.6 Verdict and the lever

* In a sampling decode loop, a layer split cannot beat one card on this fork,
  and it costs 14 - 24% because the per-token chain is serial and the boundary
  adds host round trips; the loss is host-jitter sensitive.
* The kernels are not involved (11.3), the platform is not involved (11.2), the
  context is not involved (11.4). What remains is the per-token submission and
  handoff path.
* For a single stream: keep solo (31 t/s, f8 KV, no draft) or add MTP
  (56 - 57 t/s) - both on one card. Use the second card for *parallel sequences*
  instead: 1.83x aggregate at ~92% per stream.
* To make two cards win on one stream, independent work must be in flight
  (speculative drafts) *and* the scheduler must overlap stage A of draft `k+1`
  with stage B of draft `k`. That is a real code project in the sched/MTP path,
  not a kernel tweak, and it should be measured with the two controls of 11.1
  reported side by side.
* If the dual lane has to be kept as-is, the first thing to remove is the
  per-token host round trip at the boundary (the blocking `21 ms` drain), e.g. a
  graph-visible boundary event and a device-side handoff, and the win has to be
  checked in the *sampling* lane, never in `llama-bench` alone.

Corrections to earlier sections: 9.2's aggregate ceiling is refuted (11.2);
10's "the whole loss is inside the device windows" is refined - the windows do
grow, but because a serialized pipeline executes each short stage with its fixed
costs, not because a device's memory rate falls; 10.3's law stands as an
observation and is explained here as a stage-length artifact.

## 12. G19: external research - upstream llama.cpp and official ROCm/HIP docs

Read-only research, 2026-09-27. Upstream = `ggml-org/llama.cpp` `master`
(fetched the same day), AMD docs = HIP 7.2.53210, HIP SDK for Windows
7.2.0/7.1.1, AMD SMI 27.0.0, kernel.org amdgpu; every URL below was fetched and
is versioned. All local code references were re-verified in this worktree today.

### 12.1 Upstream: the loss is a documented property, no fix was ever merged

* [`docs/multi-gpu.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md):
  layer split is *pipeline parallelism*, "processes tokens sequentially"; it is
  a batch-throughput mode, not a single-stream latency mode, and its
  troubleshooting table says worse-than-single-GPU performance means the
  interconnect is the bottleneck. Upstream never treated our case as a bug.
* Canonical issue [#24026](https://github.com/ggml-org/llama.cpp/issues/24026)
  "pipeline parallelism does not work on ROCm" (opened 2026-06-02, closed
  2026-07-20 as *not planned*): PP gave *no* uplift even at high batch
  (1475-1477 -> 1448-1450 t/s) on a system without P2P; maintainers pointed to
  the docs. PP pays off only with many parallel tokens.
* PP mechanics: [#6017](https://github.com/ggml-org/llama.cpp/pull/6017)
  (slaren, merged 2024-03-13): cross-backend event sync plus *build-time*
  `GGML_SCHED_MAX_COPIES=4` copies of split inputs to overlap neighbouring
  ubatches in prefill. Nothing in it serves a single stream. Our
  `GGML_SCHED_PIPELINE_COPIES` / `GGML_SCHED_ASYNC_SPLIT_COPY` are fork-only
  env knobs with no upstream equivalent.
* The one upstream piece that matches our mechanism class: draft PR
  [#28874](https://github.com/ggml-org/llama.cpp/pull/28874) "copy user inputs
  before cross-device inputs in compute_splits" (open since ~2026-09-14, no
  reviews): with `n_copies == 1` the user-input path calls
  `ggml_backend_synchronize(split_backend)`, so the host blocks on the device's
  whole graph at every split boundary of every decode step (CUPTI trace, 3
  GPUs). The fix is an ordering change inside `compute_splits`. Not merged.
* Adjacent open work: [#25319](https://github.com/ggml-org/llama.cpp/pull/25319)
  (async scheduler memory copies, open), [#27428](https://github.com/ggml-org/llama.cpp/issues/27428)
  (MTP over PP halved - out of our scope), [#28676](https://github.com/ggml-org/llama.cpp/issues/28676)
  (Windows multi-GPU ROCm *silently corrupted output* on mixed gfx1100+gfx1201 -
  a correctness watch-item, not our lane: we are gfx1201+gfx1201 and outputs
  were validated).

### 12.2 How our stall maps to the code (re-verified locally today)

* The measured 21 ms per-token block is the **cross-device branch**, not the
  #28874 branch: `ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp:1624`)
  calls `ggml_backend_synchronize(input_backend)` in the default cross-device
  copy path (~line 1814), draining the producer's whole queue.
* The user-input branch is NOT our stall: the HIP backend implements
  `cpy_tensor_async` (`ggml/src/ggml-cuda/runtime/runtime_backend.inc:88`), so
  user inputs take the async path.
* The fork already contains two async handoff attempts, both measured *worse*
  than the default sync path and both shelved without decomposition (G15):
  * `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`
    (`runtime_backend.inc:129-233`): pinned host slot (`ggml_cuda_host_malloc`),
    D2H on the source stream, `cudaEventDisableTiming` event, cross-device
    `cudaStreamWaitEvent`, H2D on the destination stream. On slot reuse it pays
    `cudaEventSynchronize(destination_done)` per token; if the cross-device wait
    fails it silently falls back to the synchronous path.
  * `GGML_SCHED_ASYNC_SPLIT_COPY=1` (`ggml-backend.cpp:863-867,1713`):
    worker-thread outbound split-input copies.
  Understanding *why* these lose 1.5 t/s is the cheapest remaining target.

### 12.3 Official ROCm/HIP facts that shape the next experiments

* Cross-device events are the documented sync primitive: "Events provide a
  mechanism for synchronizing operations across streams and devices"
  ([HIP multi_device.rst, ROCm/hip@develop](https://raw.githubusercontent.com/ROCm/hip/develop/docs/how-to/hip_runtime_api/multi_device.rst)).
  No same-device restriction is stated for `hipStreamWaitEvent`
  ([stream_management, HIP 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/hip_runtime_api/modules/stream_management.html));
  `hipEventDisableTiming` is the recommended flag for sync-only events
  ([event_management, HIP 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/hip_runtime_api/modules/event_management.html)).
* Host-staged transfer is the official fallback when `hipDeviceCanAccessPeer()`
  returns 0 (the docs ship an example `p2p_memory_access_host_staging.hip`;
  `hipErrorPeerAccessUnsupported` is documented as a hardware limitation, not an
  application error - [peer_to_peer docs, HIP 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/hip_runtime_api/modules/peer_to_peer_device_memory_access.html)).
  The Windows HIP SDK ships no RCCL
  ([component-support, HIP SDK for Windows 7.2.0](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/component-support.html)).
  P2P is unavailable with this pair's current Windows driver (local
  `capability=0`, confirmed 2026-07-14, E295). This is a driver capability
  result, not proof that the RDNA4 hardware can never do P2P: the later
  [ROCm issue #5030](https://github.com/ROCm/rocm-systems/issues/5030) reports
  the same result on two RX 9070 XT with ReBAR enabled, while the Linux ROCm
  10 gate in `RESULTS_LOG.md` (2026-09-06) measured `can_access=1` on that
  card pair. See section 19 for the driver analysis.
* Multi-device HIP graphs are NOT documented; a graph node inherits the capture
  stream's execution context
  ([execution_context.rst, ROCm/hip@develop](https://raw.githubusercontent.com/ROCm/hip/develop/docs/how-to/hip_runtime_api/execution_context.rst)),
  so a cross-device graph is unsupported-by-default and the boundary copy has to
  live outside the per-device graphs. Windows: the graph tutorial target is
  officially unsupported, but capture/instantiate/update demonstrably work in
  this fork (`runtime_graph.inc`) - local evidence, not docs.
* Host-staged 20 KB = two copies (D2H + H2D) plus queue submissions; pinned host
  memory is documented up to 3x faster than pageable for host transfers
  ([host_memory, HIP 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/how-to/hip_runtime_api/memory_management/host_memory.html)).
  Our staging slot is already pinned - good. SDMA/copy engines exist on the
  device (`asyncEngineCount`) and graphs are documented as "a single call" vs
  per-kernel launch overhead ([hipgraph how-to, HIP 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/how-to/hip_runtime_api/hipgraph.html)),
  consistent with our observation that the dual lane depends on graphs.
* Clocks: AMD SMI / amdsmi / `setperfdeterminism` are **Linux-only**, and even
  on Linux RDNA4 determinism is "Unconfirmed / depends on PMFW"
  ([perf-determinism, AMD SMI 27.0.0](https://rocm.docs.amd.com/projects/amdsmi/en/latest/conceptual/perf-determinism.html)).
  There is no Windows tooling to lock perf levels, so the duty-cycle question
  can only be tested by injecting work, not by locking clocks.

### 12.4 Experiment plan (in scope: non-MTP, 50/50, sampling-lane only)

Ranked by (expected information / cost):

1. **Trace which handoff path actually runs** under
   `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`: enable
   `GGML_TRACE_ROCM_ASYNC_CROSS_DEVICE_STAGE` + `GGML_SCHED_ASYNC_DEBUG` and
   check whether the cross-device `cudaStreamWaitEvent` succeeds on HIP/Windows
   or silently takes the synchronous fallback. Zero code change; settles
   whether the async route ever worked on this pair.
2. **Decompose the handoff** with `hipEventElapsedTime` pairs (~1 us
   resolution, non-default streams): producer-graph drain, D2H, H2D, and the
   gap before the consumer graph starts. Splits the ~0.85-1.0 ms/boundary into
   copy vs wait vs submit.
3. **Variant A/B of the staging slot** to remove the per-token
   `cudaEventSynchronize(destination_done)` (more slots / double-buffering /
   reuse-only-when-complete), keeping pinned memory and `DisableTiming` events.
   Goal: make the async route beat the sync route, then re-run the lane.
4. **Port the #28874 ordering idea** in fork terms: copy user inputs before
   issuing the cross-device wait so the scheduler never synchronizes a backend
   that still has graph work queued; verify with the split-timing trace that
   the exposed window shrinks. Watch upstream #28874/#25319 and re-test if they
   merge.
5. **Duty-cycle A/B** to close the G15 contradiction (synthetic one-card probe:
   -7.7..-12.4% for 6-26 ms pauses vs G9 ~1% at real stages): inject a tiny
   periodic kernel on the idle card's stream during the other card's stage and
   measure the 50/50 lane. No official Windows clock tooling exists, so this is
   the only available lever.
6. **Reference micro-benchmark** of the 20 KB host-staged handoff, pinned vs
   pageable, in the `d104_corun_probe.hip` pattern (TransferBench itself is
   Linux-only).
7. **Not pursued, with reason**: multi-device HIP graphs (undocumented, nodes
   inherit the capture context), enabling peer copy (capability=0 + G12
   watchdog history), perf-determinism on Windows (unavailable).

## 13. G20: handoff mechanics, the #28874-style reorder, and the lane's two modes

Measured 2026-09-27, same lane as section 11 (note: the lane's KV type is
`q8_0`, bench2 default - the "f8 KV" mentions in sections 1-11 refer to an
earlier lane; the runs in 11/13 all used `q8_0` KV, see `run.json` of
`d104-g15-rate-dual`/`d104-g18-clean-dual`). Dual = `ROCm1,ROCm0 -sm layer`,
L0, spec none.

### 13.1 Step 1 of the G19 plan: which path the async staging takes

`GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` + `GGML_TRACE_ROCM_ASYNC_CROSS_DEVICE_STAGE=1`:
**302 trace lines, 0 fallback warnings** - the intended path runs on HIP/Windows:
D2H on the source stream, `cudaEventDisableTiming` event, cross-device
`cudaStreamWaitEvent`, H2D on the destination stream. The boundary copy
`l_out-32` (20 KB) drops to `0.014-0.065 ms` in the split-timing trace. The
async route is real, not a silent sync fallback.

### 13.2 The block survives through another door

With the async staging on, the split-timing trace still shows ~23 ms of "copy"
on the consumer split. The culprit line, verbatim:

```text
split input done split=3 input=2/10 name=rs_s_copy (view) bytes=4 src=CPU dst=ROCm0 copy=21.996 ms
```

The consumer's input order is `l_out-32` first, then a 4-byte CPU tensor. The
`l_out-32` async chain (H2D waiting on the producer's event) is enqueued on
ROCm0's stream; the very next CPU-sourced input falls into the
`cpy_tensor_async(CPU, ...) == false` branch and calls
`ggml_backend_synchronize(split_backend)` (`ggml-backend.cpp` ~1818), which
drains ROCm0's stream - i.e. the host waits for the *whole producer graph*
through the D2H -> event -> H2D chain. The old synchronous path pays the same
wait explicitly (`synchronize(input_backend)` on `l_out-32`, 17 ms); the async
staging just relocates the wait (17 -> 23 ms, because the chain also adds the
copy and event wake-up).

### 13.3 The reorder fix (the #28874 idea, generalized)

A two-pass input copy was applied in `compute_splits` (CPU/user inputs first,
cross-device inputs last; splits with host-resident weights keep the old order
so the MoE expert path and its ids scan are untouched). Mechanically it works:
`rs_s_copy` drops to `0.125 ms`, the 22 ms block is gone from the trace.

Performance: neutral, within the lane's noise (`23.0-24.7` vs `23.8-24.4` in
the slow mode; the block was overlapped with the already-running producer
graph, so the host was waiting either way). The patch was **reverted** - no
win, no code left behind (the runtime is back to `HEAD`).

### 13.4 The lane has two modes - and this invalidated the earlier pair

Same binary, same env, same session (chronological, dual decode t/s):

| time | runs | decode |
| --- | --- | ---: |
| 18:17 | trace-off | **27.74 / 27.75** |
| 18:30 | trace-on | 24.10 / 24.03 |
| 18:45-19:40 | reorder/R1/R2/R0/T1 | 22.86 - 24.64 |
| 19:45 | solo ROCm0 | 32.28 / 32.23 |
| 20:00-20:08 | B1-B4 (OFF/ON alternating) | **26.31 - 27.72** |
| 20:20-21:05 | C/D/E series | 23.04 - 25.02 |
| 20:50 | solo ROCm1 | 31.63 / 31.41 |

Two facts stand out:

1. The first trace-off/trace-on pair (27.7 -> 24.1) that earlier sessions read
   as "async staging costs 3.6 t/s" is an artifact of the mode switch. The
   honest alternating pairs in the fast mode put async staging at
   `26.3-27.3` vs `27.2-27.7` - about `-0.5..-1.0 t/s`, not `-3.6`.
2. The dual lane is **bistable**: a fast mode (~27.5) and a slow mode (~24),
   switching between series with no correlation to binary, env vars, or a
   solo-warmup of either card. Solo is stable at `31.4-32.3` on both cards in
   both modes. Prefill follows the same pattern (1893-1940 vs 2040-2088 t/s).

The device windows tell where the slow mode lives (R1, slow mode, with
`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING`): ROCm1's window grows
`14.549 -> 19.666 ms` (+5.1), ROCm0's stays `14.981 -> 15.040 ms`. The
*non-display* card's graph is what slows down, and only when it works in the
split (solo on ROCm1 = 31.4 t/s at the same time). The display card (ROCm0)
never moves.

### 13.5 Hypothesis: the idle half of the token drops the non-display card's clocks

In the split each card runs ~15-20 ms and then idles ~21 ms (the other card's
stage plus host time). G15's synthetic duty probe already showed this machine's
cards lose `7.7-12.4%` on pauses of `6-26 ms` between launches of the same
kernel. The display card is immune (display keeps its clocks up), which matches
the window asymmetry exactly, and it also explains the whole historical dual
scatter (`22.9-27.7` in G18 and today) and why solo never suffers.

This is now the primary hypothesis for the remaining dual loss - ahead of the
handoff cost. The handoff itself is understood and bounded (13.2): both the
sync and the async routes cost roughly the same because the wait overlaps the
producer graph.

### 13.6 Next experiment (G19 plan item 5, promoted to top priority)

A keep-alive A/B: an env-gated background stream that launches a tiny kernel on
ROCm1 every few ms during decode, so the card never sees a long idle gap. If
the slow mode disappears (or the split rises to the fast-mode level in the same
time window), the idle-clock hypothesis is confirmed and the fix direction
becomes "keep the second card busy", not "optimize the handoff". Must be
measured in alternating A-B-A-B pairs inside one time window, with the device
windows printed as the mode indicator. Windows has no amdsmi/perf-determinism,
so work injection is the only lever (G19, 12.3).

### 13.7 Method rule for this lane

Dual decode on this machine is bistable; single "before/after" pairs are
invalid. Any A/B must alternate A-B-A-B within one time window and report the
device windows as the mode indicator. The G18 "async staging is 3.6 t/s worse"
number is withdrawn; the correct figure is ~0.5-1.0 t/s in the fast mode.

## 14. G21: the idle-clock hypothesis is refuted by active reproduction

(2026-09-27, same lane. `d104-duty-probe.exe` on ROCm1, dev 1, 8 GB buffer,
gaps 0/6/13/26 ms; part B with `d104-keepalive-probe.exe` running in parallel
on the same card, 2 ms period, 16 KB.)

### 14.1 The duty probe: idle gaps do NOT slow the kernels on this card

| condition | kernel ms/chunk | GB/s | unit ms (wall) | cyc/byte vs control |
| --- | ---: | ---: | ---: | ---: |
| gap 0 | 6.52-6.55 | 613-617 | 12.96 | 1.000 |
| gap 6 ms | 6.57 | 614 | 13.03 | 1.023-1.048 |
| gap 13 ms | 6.59-6.65 | 616-619 | 12.99 | 0.999-1.018 |
| gap 26 ms | 6.54-6.57 | 615-618 | 12.97-13.01 | 0.831-0.871 |

Wall-clock kernel time and memory bandwidth are FLAT across idle gaps up to
26 ms, with or without the keep-alive (part B is identical to part A). The only
effect is in `cyc/byte` at 26 ms (0.83-0.87): the SM clock sags during a long
pause, but this kernel is memory-bound and its wall time does not move. This
contradicts the G15 numbers (-7.7..-12.4% for 6-26 ms pauses) - those are not
reproducible today and are withdrawn as evidence.

### 14.2 Two independent arguments against the "idle half of the token" model

1. Solo on ROCm1 has the SAME idle pattern (its own stage ~14.5 ms, then a
   ~17 ms pause for sampling + host work) and is stable at 31.4-31.6 t/s even
   while the dual lane is in the slow mode (D3, 20:50).
2. The slow mode's device signature is the producer window growing
   14.5 -> 19.7 ms (+35%). A duty/clock drop of the size the probe measures
   (0-3%) cannot produce +35%; the probe shows gaps produce ~0%.

### 14.3 The slow mode is not reproducible on demand

Five back-to-back dual runs in this session (22:11-22:13, `d104-g20-catch-1..5`)
decoded 27.29-27.72 t/s over the measured 64 tokens: the usual fast mode.
The earlier 28.2-28.9 t/s figures came from the separate 16-token warmups,
not from these measured runs (corrected in section 14.5). Neither idle gaps,
nor solo warmup, nor dense run series, nor the binary/env switch to the slow
mode. Combined with
the earlier chronology (slow windows 18:30-19:40 and 20:20-21:10, fast windows
around them, no correlation with pauses, builds or env), the slow mode looks
like an external periodic factor (system-side process, driver/Adrenalin
activity) that this lane happens to be sensitive to.

### 14.4 Status and next action

- The keep-alive direction (G19 plan item 5) is **closed as refuted**: no
  keep-alive work will be added to the runtime.
- The slow mode remains unexplained and must be caught in the act. Ready
  procedure (no pauses, run on demand when a dual run reads < ~26 t/s):
  1. `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1` dual run - record the windows;
  2. immediately `build_logs/d104-duty-probe.exe 1 2 2 "0" 3 1` on ROCm1 - if
     its GB/s is far below ~615, the card itself is in a degraded state
     (memory clock); if GB/s is normal while the dual windows are wide, the
     degradation is dual-specific and the next probe is the host/PCIe path;
  3. check `Get-Process` for unexpected GPU users at that moment.
- Meanwhile the fast-mode lane is healthy (27.29-27.72 t/s dual). The handoff
  decomposition (G19 item 2) remains open; the 20 KiB pinned/pageable copy
  reference (item 6) is measured in section 15.

### 14.5 Correction: the apparent extra speed was a warmup/measurement mix-up

The 28.2-28.9 t/s reported for `d104-g20-catch-1..5` were the `run.json`
`warmup.decode_tps` values (16 generated tokens). Their `metrics.csv` and
`summary.md` agree on the measured L0 decode values (64 tokens):

| run | warmup, 16 tokens | measured L0, 64 tokens |
| --- | ---: | ---: |
| catch-1 | 28.5419 | 27.7150 |
| catch-2 | 28.8772 | 27.3898 |
| catch-3 | 28.2253 | 27.2927 |
| catch-4 | 28.3102 | 27.5336 |
| catch-5 | 28.6819 | 27.5455 |

The earlier claim that an extra ~1 t/s had appeared, and the derived claim
that the host saved ~1.4 ms/token, are **withdrawn**. The reference G18 pair
was 27.3927 dual / 31.3527 solo t/s; adjacent G22 L0 runs were 27.2834 dual /
31.0079 solo t/s. Both are within normal run-to-run variation. The dual/solo
ratio is ~0.87-0.88 in both pairs. Section 15 audits their event windows,
host graph calls and boundary-copy cost.

## 15. G22: audited decode timings and 20 KiB handoff cost (2026-09-28)

Same model and `build-rocm72` lane as section 10, `-c 8192 -b 8192 -ub 1024`,
`q8_0/q8_0` KV, `spec none`, 64 measured decode tokens. Solo uses `ROCm0`;
dual uses `ROCm1,ROCm0 -sm layer -ts 1,1`. No GPU server remained after the
runs. The adjacent pair is `d104-g22-adj-{solo,dual}`; the second pair adds
`GGML_TRACE_CUDA_GRAPH_HOST_TIMING=1` (`d104-g22-hosttiming-{solo,dual}`).

| L0 run | decode t/s | steady HIP event windows, median ms |
| --- | ---: | ---: |
| G18 reference solo | 31.3527 | 21.008 |
| G18 reference dual | 27.3927 | 14.549 + 14.981 |
| G22 adjacent solo | 31.0079 | 20.981 |
| G22 adjacent dual | 27.2834 | 14.629 + 14.853 |
| G22 host trace solo | 31.2731 | 20.995 |
| G22 host trace dual | 27.2399 | 14.696 + 14.983 |

The steady graph windows are stable; the dual penalty did not shrink. The
event start is queued before `ggml_cuda_graph_evaluate_and_capture()` and the
event end after it (`runtime_graph.inc`). A host delay before `cudaGraphLaunch`
can therefore enter an event window: these are **stream-event windows**, not
proof of pure kernel execution time. The host trace bounds that gap: median
`eval_ms` for the last 64 calls is 1.252 solo, 0.640 on ROCm1 and 0.612 on
ROCm0 dual. Even charging all of those calls to the event windows cannot
explain the ~8.5 ms difference between dual and solo window sums. Subtracting
independent window medians from `predicted_ms/64` is only a rough residual;
it does not directly measure sampling, PCIe transfer or host jitter.

The G19 async staging trace already localized the long handoff row to a wait
for the producer. The new 20 KiB own-device copy control
(`d104-g22-host-path.log`, 12 repetitions) gives completion medians:

| device | pageable D2H / H2D | pinned D2H / H2D |
| --- | ---: | ---: |
| ROCm0 | 0.118 / 0.083 ms | 0.083 / 0.083 ms |
| ROCm1 | 0.098 / 0.106 ms | 0.106 / 0.141 ms |

These are isolated host/device transfers, not the actual cross-device chain.
They put raw 20 KiB transfer cost in the ~0.1 ms range, while the dual
`l_out-32` split input reports ~16.6 ms including producer completion. Thus
the logged handoff time is a wait, not 16.6 ms of bus transfer. Copy size or
pageability cannot account for the persistent ~12% dual decode penalty.

With `GGML_SCHED_SPLIT_TIMING=1`, the last 64 dual decode tokens in
`d104-g22-hosttiming-dual` break down as follows (medians of host-side calls):

| scheduler call | median ms | what it includes |
| --- | ---: | --- |
| ROCm1 split input copies | 1.027 | CPU inputs before producer launch |
| ROCm1 graph compute call | 0.663 | host enqueue/capture bookkeeping |
| `l_out-32` input to ROCm0 | 16.651 | producer completion plus staged handoff |
| ROCm0 split copies, all inputs | 17.618 | `l_out-32` plus ~0.97 ms of other inputs |
| ROCm0 graph compute call | 0.636 | host enqueue/capture bookkeeping |

The `l_out-32` line includes the producer graph's ~14.7 ms stream-event window;
it cannot be added to that window as a separate 16.7 ms transfer. The
remaining gap includes stream synchronization, dispatch and staging. These
trace calls do not isolate sampler cost or exact GPU-only kernel duration, so
G19's complete handoff decomposition remains open.

## 16. G23: graph event perturbation and an actual 80/20 server gate (2026-09-28)

Same MXFP4, `q8_0/q8_0` KV, `spec none`, L0, 64 measured decode tokens as
section 15. These probes answer whether the HIP stream-event windows can be
read as kernel duration. All runtime probes were default-off and subsequently
removed; the source runtime was restored to `HEAD`.

### 16.1 An event node at the graph start changes the measurement

An explicit `hipGraphAddEventRecordNode` was inserted at the captured graph's
roots (`start-only`) or leaves (`end-only`). The outer event timer remained the
same. The table gives medians from 74 replay windows per graph:

| graph edit | solo decode t/s / window ms | dual decode t/s / windows ms |
| --- | ---: | ---: |
| start-only | `30.5266 / 31.446` | `26.6861 / 16.754 + 17.059` |
| end-only | `30.6274 / 21.670` | `27.2502 / 14.816 + 15.409` |

The start node adds `9.776 ms` to the solo event window and `3.588 ms` to the
dual window sum, with much smaller changes in throughput. The end node leaves
windows near the G22 controls. Both-node internal event windows likewise read
about `31.3 ms` solo and `16.7 + 17.0 ms` dual, so they are a perturbed lane,
not a measurement of the original graph's pure kernel time. Artifacts:
`build_logs/bench/d104-g23-{inneronly,start-only,end-only}-*`.

A separate `GRAPH_SYNC_WALL` probe forced stream synchronization after graph
launch at only replays 16/32/48/64. It read `31.10-31.80 ms` on solo ROCm0;
on dual ROCm1 `15.52-16.18 ms`, and ROCm0 `16.70 ms` twice or `28.57-28.58 ms`
twice. Dual throughput fell to `25.6883 t/s`, so these synchronization samples
include queue waits and probe effects. They cannot price the uninstrumented
graph. Logs: `d104-g23-syncwall-{solo,dual}`.

### 16.2 Same-card graph boundary: event time and wall time diverge

`scripts/research/d104_duty_probe.hip`, compiled with `D104_MXFP4`, streamed
the same 8 GB of MXFP4 weights through 64 matvec kernels and 2048 tiny
activation kernels. A single 2112-node graph was compared with two sequential
1056-node graphs on the *same* card. The third arm synchronizes the stream
between the two graphs; arms alternated, six repetitions each. Medians in ms:

| device / arm | outer HIP event | host submission | wall completion |
| --- | ---: | ---: | ---: |
| ROCm0, one graph | 9.469 | 1.065 | 15.868 |
| ROCm0, two queued graphs | 9.458 | 1.179 | 15.852 |
| ROCm0, two graphs with barrier | 14.412 | 8.467 | 16.030 |
| ROCm1, one graph | 9.517 | 1.108 | 15.929 |
| ROCm1, two queued graphs | 9.516 | 1.091 | 15.973 |
| ROCm1, two graphs with barrier | 14.544 | 8.562 | 16.142 |

The graph boundary itself cost nothing measurable in this synthetic same-card
test. A host barrier increased the event interval by `4.95-5.03 ms`, while
wall completion increased by only `0.16-0.21 ms`. The wait overlapped the
already-running first graph; stream events bracketed that wait. This proves
that the event window is not a GPU-only duration. It does **not** establish how
much of the real two-card `~8.5 ms` event-window difference is host wait:
the synthetic graph omits the scheduler, cross-device chain, attention and
sampler. Logs: `build_logs/bench/d104-g23-boundary-dev{0,1}.log`.

### 16.3 Unequal split did not give a stable server win

With outer device timing on every run, an alternating `50/80/50/80` sequence
used the same server, model, `ROCm1,ROCm0` order and L0 request. `80` means
`-ts 80,20`; `50` means `-ts 1,1`:

| run | prefill t/s | decode t/s | device windows ms |
| --- | ---: | ---: | ---: |
| 50-a | 1898.09 | 26.4798 | `14.476 + 15.393` |
| 80-a | 1419.20 | 27.4903 | `19.063 + 6.546` |
| 50-b | 1908.44 | 26.9270 | `14.574 + 15.399` |
| 80-b | 1416.73 | 26.8683 | `19.070 + 6.558` |

The 80/20 event-window sum shrank by ~4.3 ms but decode gained in only one
adjacent comparison; prefill fell ~26%. ROCm1 still had ~2.35 GB free in the
80/20 run, so a VRAM spill is not apparent. This setting is not promoted for
the mixed prefill/decode server lane. `llama-bench`'s earlier 80/20 gain
(section 7.14) remains specific to its workload. Artifacts:
`build_logs/bench/d104-g23-ts{50,80}-{a,b}*`.

**Verdict:** the apparent `+8.5 ms` of dual device-window time is not a
measurement of extra kernel work; the original stream-event placement admits
host and queue effects, and a start-of-graph event alters the graph. The
actual single-request decode loss remains `~12%` in the G22 clean pair.
Neither a graph-boundary edit nor 80/20 is a runtime fix here. The exact wall
penalty inside the server's serial token chain remains open; a nonperturbing
per-kernel timer or a matched server phase trace is needed before changing
MMVQ, graph scheduling or clock policy.

After restoring the four runtime files and rebuilding `llama-server`, an
untraced L0 control returned `32.2593 t/s` solo and `28.2038 t/s` dual
(`d104-g23-restored-{solo,dual}`). The ratio, `0.874`, matches G22's clean
pair; the diagnostic build left no runtime speed candidate behind.

## 17. G24: measured server token phases (2026-09-28)

The G23 event result does not locate the *wall-clock* loss. A temporary,
default-off timer in `update_slots()` bracketed `llama_decode`,
`common_sampler_sample`, and the interval from the previous sample return to
the next decode start. A second timer inside `common_sampler_sample` measured
its initial `llama_synchronize(ctx)` call. The hooks were removed after the
gate. With `LLAMA_TRACE_PLAIN_PHASE_TIMING=1` and
`LLAMA_TRACE_SAMPLE_SYNC=1`, the adjacent L0 runs decoded at `32.2348` solo
and `27.9357 t/s` dual, close to the untraced pair. Medians of positions
`3997..4057` (61 steady generation steps, skipping the request transition):

| phase, ms/token | solo ROCm0 | dual ROCm1,ROCm0 |
| --- | ---: | ---: |
| prior sample return -> next decode start | 0.018 | 0.021 |
| `llama_decode` | 2.004 | 18.990 |
| initial `llama_synchronize` in sampler | 28.900 | 15.885 |
| rest of sampler after that sync | 0.303 | 0.349 |
| sample return -> next sample return | 31.244 | 35.421 |

The dual `llama_decode` call pays the first graph's completion and boundary
handoff before it can enqueue the second graph; G22 measured `l_out-32` input
at `16.651 ms` including producer completion. The sampler's initial sync then
waits for the second graph. Solo enqueues its one graph quickly and waits for
it in the sampler. The small `~0.3 ms` post-sync work and `~0.02 ms` inter-token
gap cannot explain the `~4.2 ms` median loss. Three dual positions (`4014`,
`4021`, `4029`) had `27.3-27.5 ms` sampler-sync waits instead of the usual
`~16 ms`, accounting for the long tail in that run; this does not identify the
driver or device cause of those outliers.

The first phase-only pair (`d104-g24-phase-{solo,dual}`) independently gave
`32.2464 / 28.0381 t/s`, median `llama_decode` `1.909 / 18.684 ms` and whole
sampler `29.329 / 16.223 ms` at measured positions `3995..4057`. The second
pair with the nested sync timer is under `d104-g24-sync-{solo,dual}`. These
adjacent pairs agree: the wall penalty is in the serialized decode/stream
completion path, not in CPU sampling or time between tokens. The exact
device-only execution and queue shares within each stage remain unmeasured;
G23 showed why outer event medians cannot supply them. The already-tested
async staging/reorder and 80/20 alternatives did not recover the loss. For
a model that fits, use one card for one stream and the second card for
independent work; keep layer split for the memory or prefill capacity it buys.

## 18. G25: the smallest real split prices a fixed stage cost (2026-09-28)

Same MXFP4 L0 server lane, `q8_0/q8_0` KV, `spec none`, 64 measured decode
tokens, 74 graph replay windows per run. The device order is `ROCm0,ROCm1` so
the nearly full model can fit on ROCm0. No runtime code was changed.

The first `-ts 99,1` control was **not a split** on this server: ROCm1 held
zero model bytes and had no decode graph; ROCm0 still had the 3848-node solo
graph. Its `31.4857 t/s` is therefore a single-card control, not evidence for
two-card efficiency. At `-ts 95,5`, ROCm1 held 832 MiB of model weights and
ran a 56-node graph for `norm-63..result_output`; ROCm0 ran 3792 nodes.
The steady available memory was about 2157 MiB on ROCm0 and 13942 MiB on
ROCm1, so no spill is apparent.

Alternating adjacent runs, all with the same outer event trace:

| run | prefill t/s | decode t/s | stream-event windows, median ms |
| --- | ---: | ---: | ---: |
| solo-a, ROCm0 | 1282.81 | 31.5419 | `21.001` |
| 95/5-a, ROCm0 -> ROCm1 | 1262.37 | 29.8168 | `19.146 + 1.992 = 21.138` |
| solo-b, ROCm0 | 1278.76 | 31.5576 | `21.015` |
| 95/5-b, ROCm0 -> ROCm1 | 1264.88 | 29.8848 | `19.167 + 1.996 = 21.163` |

The first true split loses `1.77-1.83 ms/token` of wall time despite adding
only `0.12-0.15 ms` to the sum of stream-event windows. Thus a short second
stage has a repeatable fixed cost outside those windows. This is an empirical
cost for this placement and model, not a universal per-boundary constant; it
must not be subtracted directly from G22's reversed-order 50/50 pair.

With `GGML_SCHED_SPLIT_TIMING=1` and `GGML_TRACE_CUDA_HOST_STAGE=1`, the
`l_out-62` 20 KiB input on ROCm1 took `27.466 ms` median including producer
completion. The actual staged transfer measured `0.481 ms` including its
own synchronization. ROCm0 host input copies and graph compute call measured
`0.913 / 1.172 ms`; ROCm1 input copies (including the producer wait) and
graph compute call measured `28.384 / 0.042 ms`. These intervals overlap the
GPU work and should not be added to the event windows. The raw transfer is
only a small part of the long input-copy row.

One `GGML_ROCM_ENABLE_PEER_COPY=1` 95/5 control decoded at `29.5228 t/s`,
with event windows `19.187 + 2.009 ms`: no recovery of the `~1.8 ms/token`
wall loss. It is a diagnostic only; peer-copy correctness was not checked in
this gate, and the default Windows path remains host staged. Artifacts:
`build_logs/bench/d104-g25-{ts99-precheck,ts95-precheck,solo-*,ts95-*,ts95-peer-precheck,ts95-boundary}*`.

**G25 result:** the 50/50 event-window sum cannot account for the whole
single-stream penalty. Even the smallest real second stage adds a fixed
wall-clock cost while its event-window sum stays near solo. Neither moving
only the final layer nor enabling peer copy is a speed candidate for a model
that already fits on one card. Pure kernel duration versus queue time within
each graph remains unmeasured on this Windows ROCm SDK.

## 19. G26: external ROCm/llama.cpp research update (2026-09-28)

Read-only check of upstream and AMD documentation against the G24/G25 Windows
ROCm 7.2 lane (two RX 9070 XT, MXFP4, one decode stream). No runtime change or
new speed claim follows from the sources below.

| Source | Finding | Consequence for this lane |
| --- | --- | --- |
| [ROCm issue #5030](https://github.com/ROCm/rocm-systems/issues/5030) | Another Windows 11 pair of RX 9070 XT reports `hipDeviceCanAccessPeer=0` in both directions despite ReBAR. AMD developers traced the Windows capability through PAL/KMT and `GetMultiGpuCompatibility`; the two discrete adapters fail the linked-adapter-chain check. The issue was still open on 2026-09-28. | Matches our `capability=0`. ReBAR or `GGML_CUDA_P2P=1` is not an established way to enable direct access on this driver. Corrects section 12.3's earlier architectural claim: this is a Windows driver gate, not a proven silicon limit. |
| [llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) | `layer` is pipeline parallelism, intended for capacity and prefill; `tensor` is experimental tensor parallelism for token generation with a fast interconnect. `row` is deprecated. | The single-stream decode cannot overlap its dependent layer stages. G25's 95/5 split adds `1.77-1.83 ms/token` wall time but only `0.12-0.15 ms` to the summed event windows, so load balance or transfer bandwidth alone cannot explain the loss. |
| [llama.cpp PR #27825](https://github.com/ggml-org/llama.cpp/pull/27825) | HIP internal AllReduce was merged upstream but is absent from this checkout's HIP communicator path (`runtime_buffers.inc` still exposes only RCCL/NCCL). The author's mixed RX 9070/RX 6800 XT `-sm tensor` benchmark improved `tg512` only `23.62 -> 24.15 t/s` (prefill `384.15 -> 445.25`); a 2x R9700 report found no change. | A possible separate tensor-mode experiment, not a fix for `-sm layer`. Those results are on different devices/topologies and do not establish a Windows RX 9070 XT pair gain. Windows SDK does not include RCCL. |
| [llama.cpp PR #25319](https://github.com/ggml-org/llama.cpp/pull/25319), [PR #28874](https://github.com/ggml-org/llama.cpp/pull/28874) | Async scheduler copies and input-copy reordering remained open drafts. Earlier async-copy changes were reverted for side effects. | No merged scheduler remedy to take; G20 already tested the local async staging and reorder mechanisms without recovering decode throughput. Recheck only if an upstream implementation changes the actual Windows code path. |
| [Radeon Developer Panel](https://gpuopen.com/manuals/rdp_manual/), [profiling features](https://gpuopen.com/manuals/rdp_manual/features/), [Radeon GPU Profiler](https://gpuopen.com/manuals/rgp_manual/quickstart/) | AMD documents **HIP compute profiling on Windows 11 / RX 9000**, dispatch-range capture, optional GPU cache counters, and RGP event timing for HIP profiles. | A practical route to see GPU dispatch durations and possible gaps on this host. The docs do **not** establish that RDP captures HIP graph replays or exposes a complete dual-GPU queue timeline; validate those capabilities before interpreting a trace. |
| [ROCm PR #11069](https://github.com/ROCm/rocm-systems/pull/11069), [issue #12330](https://github.com/ROCm/rocm-systems/issues/12330) | A merged HIP fix addresses expensive `hipGraphExecUpdate`; a separate ROCm 10 issue reports serialized independent branches inside **one** HIP graph. | Our steady decode replays have `update=0` and use separate dependent device graphs on ROCm 7.2. Neither change is an identified fix here; do not infer an upgrade benefit from them. |

The Linux precedent is real but belongs to a different lane: the
`RESULTS_LOG.md` 2026-09-06 P2P gate measured `can_access=1` on two RX 9070 XT
under Linux ROCm 10 and a `+18.6%` decode gain from direct peer copy on a
49K-context Q4_K_M layer split. It does not predict recovery of the Windows
MXFP4 L0 penalty: G25's actual 20 KiB staged copy took `0.481 ms` including
sync, while the smallest second stage added `1.77-1.83 ms` wall time.

**Next discriminating gate:** RDP/RGP executables were not found in the usual
installation locations on this host. Install the official Radeon Developer
Tool Suite and launch the server through RDP (its setup guide requires the
server not to be running when configuring capture). First check whether a short HIP dispatch
capture contains steady `hipGraphLaunch` replay kernels on each physical GPU.
If it does, capture matched solo and 95/5 (then 50/50) decode steps and compare
dispatch timing, gaps and available cache counters per GPU against an
unprofiled A/B throughput control. Profiling overhead and any inability to
capture both devices must be reported separately. If graph replays are absent,
RGP cannot settle the G25 window gap on this stack; the fallback is a narrowly
instrumented kernel/queue probe or Linux `rocprofv3`. No new runtime candidate
is promoted by this research.

## 20. G27: Radeon Developer Tool Suite installed; HIP capture smoke (2026-09-29)

The official [GPUOpen Windows download](https://gpuopen.com/rdts-windows/)
redirected to `RadeonDeveloperToolSuite-2026-05-28-1806.zip` (393,757,204 B,
SHA-256 `c8ec76abfba6646d0a388f169ceb608f142915997986569ce0e449711ae0720d`).
The portable suite was extracted to
`%LOCALAPPDATA%\Programs\RadeonDeveloperToolSuite-2026-05-28-1806` and Start
Menu shortcuts were created for RDP and RGP. `RadeonDeveloperPanel.exe` and
`RadeonDeveloperPanelCLI.exe` are version `3.5.0.18`; `RadeonGPUProfiler.exe`
is `2.7.0.32`. All three have valid Advanced Micro Devices Authenticode
signatures. The driver and ROCm installation were not changed.

`RadeonDeveloperPanelCLI --system-info` initialized successfully and saw both
RX 9070 XT, Windows 11 build 28000 and Adrenalin `26.7.1`. The RDP and RGP
GUI applications also opened and responded normally.

With the existing `d104-duty-mxfp4-probe.exe`, the CLI produced a 4.6 MB HIP
profile on ROCm0 (`build_logs/bench/d104-rdts-hip-smoke.rgp`). A capture
beginning at dispatch 1000 produced another valid HIP profile
(`build_logs/bench/d104-rdts-graph-replay-smoke.rgp`, 160 KB). RGP opened it
and showed one `vecdot_mxfp4_q8_1` event and one `CmdBarrier`. The probe has
fewer than 1000 direct launches before its graph loop, so the high dispatch
index confirms that RDP can observe at least one graph replay dispatch on
ROCm0. The single-event trace does not yet measure a whole graph or explain
G25's wall/event gap. These profiled probe timings are not throughput data.

Two ROCm1 CLI attempts (64 and 1 requested dispatch at index 1000) did not
finish within the test limit and produced no profile. Both were stopped. The
same probe then passed on ROCm1 **without** RDP, and no display-driver reset
event was logged. This does not establish a ROCm1 hardware defect: the
[RDP profiling UI](https://gpuopen.com/manuals/rdp_manual/features/) has a
separate **Capture target** selector for the driver connection, while the
documented CLI profiling options do not expose a GPU selector. The next
small gate is a capture with an application restricted to `-dev ROCm1`, then
verification of the physical device in RGP's system information. A separate
dual-device capture must establish which device queues RGP actually records.

Live RDP check later on 2026-09-29: the dual `llama-server` was launched after
RDP with MXFP4, `-dev ROCm1,ROCm0 -sm layer -ts 1,1`, q8_0 KV and port 8807.
The server health endpoint returned `ok`. RDP showed `Status: Ready`,
`llama-server.exe`, one automatically selected `HIP (connection 4679)` target,
and an enabled **Capture profile** button. The **Capture target** combo itself
was disabled because only one HIP driver connection was exposed. It is not a
physical-GPU selector in this session. This corrects the preceding proposed
GUI gate and the instruction previously given to select ROCm1 in that combo.

## 21. G28: RDP attachment corrupts this dual-GPU server; safe trace fallback (2026-09-29)

The browser reported repeated `/` tokens while the dual MXFP4 server was
running with Radeon Developer Panel (RDP). The same failure was reproduced by
`/v1/chat/completions` with `temperature=0`, `max_tokens=48` or `64`, and the
prompt "Ответь одним словом: сколько будет два плюс два?": `content` was empty,
`reasoning_content` contained only `/`, and `finish_reason=length`. The server
was healthy and did not report a HIP error. A healthy endpoint is therefore
not a correctness check.

Only the RDP presence and device placement were changed in this A/B/A check;
the GGUF, `build-rocm72` binary, q8_0 KV, flash attention, context, seed and
sampler request stayed the same:

| RDP started before server | placement | result |
| --- | --- | --- |
| yes | `ROCm1,ROCm0`, layer `1,1` | 48 `/` tokens, then 64 `/` tokens on repeat; no answer |
| yes | `ROCm0` solo | `четыре`, `finish_reason=stop` |
| no | `ROCm1,ROCm0`, layer `1,1` | `четыре`, `finish_reason=stop` |
| yes, reopened before server | `ROCm1,ROCm0`, layer `1,1` | 64 `/` tokens; no answer |
| no, with built-in trace enabled | `ROCm1,ROCm0`, layer `1,1` | `четыре`; the exact greeting `привеет` also got a normal reply |

This establishes an incompatibility between RDP attachment and **this**
Windows ROCm dual-device run. It does not show that the model file, either GPU
alone, or layer splitting without RDP is corrupt. Do not use an RDP-attached
dual-model run for quality or performance claims, even if a capture succeeds.
Close RDP **before** launching the server; an already attached server must be
restarted. The GUI capture reported by the user did not produce a useful
profile, but its exact UI failure mode was not established here.

As a non-injecting alternative, the server was launched without RDP with
`GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1`, `GGML_SCHED_SPLIT_TIMING=1` and
`GGML_TRACE_CUDA_HOST_STAGE=1`. Correct chat output was verified during the
trace. The log `build_logs/bench/d104-g28-safe-dual-server.log` contains HIP
event windows from real graph replays and scheduler copy records. For the
steady `1986`-node ROCm1 and `1862`-node ROCm0 graphs, there are `206` replay
windows per device; median windows are `14.035` and `14.469 ms`, respectively
(p95 `14.905` and `14.683 ms`). The `20 KiB` ROCm1-to-ROCm0 host stage has
median measured transfer time `0.543 ms` over `276` records. These intervals
are diagnostic and overlap other work; do not add them as a token latency or
use the traced run for a throughput claim. The trace does not provide an RGP
per-dispatch timeline or settle G25's window gap.

`scripts/research/rocm_graph_trace_summary.py` now reads both direct UTF-8
logs and the UTF-16, wrapped output produced by Windows PowerShell 5.1
`Tee-Object`. Its report is
`build_logs/bench/d104-g28-safe-dual-graph-summary.md`. A passive Windows
Performance Recorder GPU trace was attempted with `wpr -start GPU -filemode`,
but system performance profiling policy rejected it (`0xc5585011`); no ETL
was recorded. No elevation was attempted.

## 22. Closure: dual decode optimization stopped (2026-09-30)

The user closed this research track after G1-G28. **No dual-GPU decode speed
fix was found or promoted.** This is a decision to stop further experiments
on the present Windows ROCm 7.2 stack, not a claim that faster multi-GPU
decoding is impossible on other runtimes or future drivers.

The clean, matched G22 MXFP4 L0 server pair gave `31.0079` tok/s on ROCm0
alone and `27.2834` tok/s on `ROCm1,ROCm0` at 50/50 (`-12.0%`). The original
Q4_K_M L0 observation was `30.88` versus `26.18` tok/s (`-15.2%`), with a
`1.47x` dual prefill gain. The first true MXFP4 95/5 split already cost
`1.77-1.83 ms/token` beyond adjacent solo controls, while adding only
`0.12-0.15 ms` to the sum of HIP stream-event windows. The raw 20 KiB handoff
is about half a millisecond; layer stages still execute serially for one
token. The remaining gap between event windows and wall time is measured but
not fully separated into kernel duration, queue delay and host scheduling.

The tested routes did not produce a correctness-validated speed candidate:
balance/near-solo splits, async and peer copies, pipeline-copy and graph
settings, MMVQ route and memory probes, and idle-clock/keepalive controls.
RDP cannot close the measurement gap on this lane because attaching it to the
dual server reproducibly corrupts generated tokens (section 21). Keep the
recorded HIP traces and probes as diagnostics; do not enable their env flags
as production tuning.

For a model and context fitting one card, prefer solo ROCm for interactive
single-stream decode. The second card can run an independent instance if
aggregate serving throughput is the objective. For a model or long context
that does not fit one card, retain dual layer split as a capacity and prefill
trade-off, with its measured decode penalty. Reopen this track only for a
concrete new mechanism on this platform (for example a verified Windows
peer/collective path or a scheduler change that overlaps useful work) and a
matched correctness plus wall-TPS comparison against the solo control.
