# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
>
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

Hardware-focused fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
for local AI on Windows with two AMD RDNA4 GPUs. It combines the llama.cpp
runtime with a local web GUI (GUI 2.0, `gui2/`), reproducible benchmark
tooling, long-context work, and AMD-specific Vulkan and ROCm/HIP
optimizations. The desktop application is branded **RDNA LLM Studio**.

The primary workload is agentic coding with Qwen3.8-27B: large cold prompts,
single-user requests, long contexts, tool use, vision, and speculative decode.
The main performance priority is prompt evaluation. MTP is kept only when its
decode gain does not impose an unacceptable prefill cost.

> Specialized research and production fork, not a drop-in replacement for every
> upstream platform. Results and defaults are tuned for the reference
> dual-RX 9070 XT machine. This file is the presentation and headline results;
> details live in the linked documents below.

## Documents

- [Performance](PERFORMANCE.md) — current peer tables, lane contracts, and
  model quality (PPL)
- [Benchmarking](BENCHMARKS.md) — canonical benchmark methodology and history
- [Fork Details](FORK_DETAILS.md) — fork-only features, backend fixes,
  runtime profiles
- [MTP](MTP.md) — MTP behavior and practical rules
- [Backends & Models](docs/BACKENDS_AND_MODELS.md) — supported backends,
  model/format matrix, vision
- [RPC Backend](docs/RPC_BACKEND.md) — remote GPU stack and measured results
- [Active Branches](docs/BRANCHES.md) — branch status and resume points
- [Build Guide](docs/build.md) — CPU / Vulkan / ROCm requirements and commands
- [Supported backends](docs/SUPPORTED_BACKENDS.md) — backend policy
- [Contributing](CONTRIBUTING.md), [Development](AGENTS.md), [Upstream sync](UPSTREAM_SYNC.md)
- [License & Security](LICENSE) — MIT, with [SECURITY.md](docs/SECURITY.md)

## At a Glance

| Area | Current focus |
| --- | --- |
| Host platform | Windows 11 on AMD AM5, Ryzen 7 7700 (Linux ROCm 10 also used for research lanes) |
| Accelerators | 2x Radeon RX 9070 XT 16 GB (`gfx1201`) |
| Backends | ROCm/HIP, Vulkan, and CPU (+ remote GPU via RPC) |
| Primary model | Qwen3.8-27B Q4_K_M with MTP; MXFP4 for speed lanes |
| Main objective | Maximum cold prompt evaluation without sacrificing useful decode speed |
| Serving | OpenAI-compatible `llama-server` plus the local web GUI (GUI 2.0) |

Supported backends, model/format matrix and vision:
[docs/BACKENDS_AND_MODELS.md](docs/BACKENDS_AND_MODELS.md).

## Project Goals

- Maximize Qwen3.8 prompt-evaluation throughput for agent workloads.
- Use both GPUs without moving the active working set into system RAM.
- Make MTP improve decode while keeping long-prompt prefill close to baseline.
- Provide a practical GUI for building, launching, monitoring, and autotuning.
- Keep performance claims reproducible through cold, lane-locked benchmarks.
- Keep the fork maintainable by carrying only useful backends and upstream
  changes.

## Reference System

- Windows 11, AMD Ryzen 7 7700, ASUS ROG STRIX B650E-E, 32 GB RAM (since
  2026-11; the September rows were measured on a Ryzen 7 5800X3D)
- 2x AMD Radeon RX 9070 XT, 16 GB VRAM each, RDNA4 `gfx1201`
- AMD ROCm 10.2 Python SDK (pip wheels, AMD clang 24) for ROCm builds, AMD
  Adrenalin driver 26.11.2 with its Vulkan driver
- Main model: `Qwen3.8-27B-Q4_K_M.gguf` (UD variant
  `Qwen3.8-27B-UD-Q4_K_M.gguf` in the tables below); Vision projector:
  `mmproj-F16.gguf`

The two GPUs are normally used with layer split, not tensor split. GPU1 is the
preferred output device because GPU0 also drives the desktop. Device order is
backend- and workload-sensitive; exact routes are recorded with each benchmark.
See [Active Branches](docs/BRANCHES.md) for branch status.

## Performance Summary

Full tables, lane contracts and evidence links live in
[PERFORMANCE.md](PERFORMANCE.md).

### Benchmark levels L1-L3

All rows use one server slot, FlashAttention, cold prompt processing, no
prompt-cache reuse, no prime pass, `batch 8192 / ubatch 1024`, KV
`f8_e4m3 / f8_e4m3`, device route `ROCm1,ROCm0 -sm layer -ts 1,1`, `-ngl 999`,
`seed 42`, temperature 0.2, top-p 0.9, `--no-warmup`. Three-tier agent
workload: L1/L2 use a repository snapshot, L3 uses a deterministic synthetic
context (repo-snapshot is capped at ~53K tokens).

| Lane | Context | Actual prompt | Output | Context source |
| --- | ---: | ---: | ---: | --- |
| L1 | 16,384 | ~8.4K | 128 | repo-snapshot |
| L2 | 49,152 | ~33.9K | 256 | repo-snapshot |
| L3 | 98,304 | ~64.3K | 256 | synthetic |


### Windows results (2026-12-03 Vulkan, 2026-12-02 ROCm)

The ROCm rows were re-run on 2026-12-02 on the D145 code (`6cc04bf3e`,
`build-rocm102`, ROCm 10.2 pip SDK,
Clang 24, driver 26.11.2, Ryzen 7 7700 / B650E). The build compiles the WMMA
flash-attention kernels with a VGPR threshold of 55% by default
(`GGML_HIP_FATTN_WMMA_VGPR_THRESHOLD`, D145). Runtime profile:
`GGML_SCHED_PIPELINE_COPIES=2`, `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`, 8 threads;
MTP rows add `LLAMA_SPEC_PREFILL_WINDOW=320`. Keepalive and GQA packing are
the defaults. Every run answered its 6 fixed long-context questions correctly.
The Vulkan rows were re-run on 2026-12-03 on the D146 code (`8d9e5f343`,
`build-vulkan-gcc16`, same machine and driver, `-dev Vulkan2,Vulkan1`, 8 threads).
Its defaults include keepalive, the IQ4_XS integer-dot mat-vec, f8 direct FA for
small batches and GQA token packing. MTP rows use `LLAMA_VK_MTP_KV_LAST_F16=8`.
Every Vulkan run also answered its 6 fixed questions correctly. Same lane contract
as the Linux table below:
`batch 8192 / ubatch 1024`, KV `f8_e4m3 / f8_e4m3`,
FlashAttention, `-ngl 999`, one slot, cold prompt, `seed 42`, temp 0.2,
top-p 0.9, `--no-warmup`, repo-snapshot L1/L2, synthetic L3. Model
`Qwen3.8-27B-UD-Q4_K_M.gguf` (UD), single run per cell; actual prompt
geometry L1 7901, L2 30609, L3 64287 tok for both backends (Linux L1/L2
differ by <7%: 8450/33865).

| Backend | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ROCm 10.2 | L1 | none | **2014.62** | 28.54 | **15.225** | - |
| ROCm 10.2 | L1 | MTP n3 | **1822.07** | **56.39** | **19.376** | 65.1% |
| ROCm 10.2 | L2 | none | **1925.45** | 27.48 | **10.153** | - |
| ROCm 10.2 | L2 | MTP n3 | **1874.98** | 47.18 | 11.769 | 51.5% |
| ROCm 10.2 | L3 | none | **1659.99** | 26.08 | **5.274** | - |
| ROCm 10.2 | L3 | MTP n3 | **1609.47** | 50.96 | **5.693** | 63.3% |
| Vulkan | L1 | none | 1778.96 | **31.55** | 15.062 | - |
| Vulkan | L1 | MTP n3 | 1774.58 | 44.37 | 17.445 | 46.5% |
| Vulkan | L2 | none | 1697.71 | **29.55** | 9.591 | - |
| Vulkan | L2 | MTP n3 | 1787.70 | **58.17** | **11.894** | 77.7% |
| Vulkan | L3 | none | 1469.00 | **26.96** | 4.807 | - |
| Vulkan | L3 | MTP n3 | 1559.36 | **52.38** | 5.552 | 76.3% |

On the same machine, Vulkan now decodes faster than ROCm without speculation
(+3..+11%). With MTP the two are within the acceptance noise: the time per
verify step at L2 is 57.7 ms on Vulkan against about 53 ms on ROCm. Prompt
throughput stays 10..12% lower on Vulkan, where it is set by the coopmat
prefill matmuls. Both backends use `f8_e4m3` KV in the table, with a
last-8-f16 tail in the Vulkan MTP profile. Details: D146
(`docs/research/major-topology/D146_VULKAN_ROCM_MECHANICS.md`).

**These speeds also apply to `Qwen3.8-27B-UD-IQ4_XS`.** That model is 2 GB
smaller and measures within a few percent of Q4_K_M on two GPUs. It also runs on a
single 16 GB card: KV `q4_0`, decode 31.6 tok/s and 56 tok/s with MTP at 16K
context. See [IQ4_XS results](docs/PERFORMANCE_IQ4_XS.md).

**ROCm MTP verify kernels (2026-12-02, D145).** MTP verifies 4 tokens per
step. Two kernels made that cost grow faster than the weights it reads:
Q4_K/Q5_K MMVQ re-decoded the packed scales for every column and re-summed
the activations for every row (ALU-bound at 3-4 columns; now 1.06x of one
column instead of 1.66x), and the FP8 WMMA flash attention re-read K/V once
per Q head (now 2 tokens x 6 heads per tile, K/V read once per token pair;
`GGML_ROCM_FATTN_F8_GQA_TOK=0` disables it). The draft top-k also moved to
the GPU. One MTP n3 step drops from 59.9 / 63.4 / 69.7 ms to 52.7 / 53.7 /
56.9 ms at L1 / L2 / L3. Decode TPS depends on the draft acceptance of the
exact generated text; over seeds 42 / 7 / 123 it averages 49.1 / 50.9 / 52.6
(L1 / L2 / L3; the table shows seed 42). No-MTP rows are unchanged.

**ROCm dual-GPU decode fix (2026-12-01, D145).** On this platform a GPU
that receives no command for a few milliseconds runs its next graph of small
kernels 15-20% slower, and a layer split leaves each card idle for half of
every decode token. ggml-hip now submits an empty kernel every 50 us to each
participating card while graphs are running on two or more devices
(`GGML_HIP_KEEPALIVE_US`, `0` disables). Against the 2026-09-26 ROCm 7.2 rows
the no-MTP decode is L1 `24.70 -> 28.40` (+15.0%), L2 `25.74 -> 27.51`
(+6.9%), L3 `24.85 -> 26.16` (+5.3%); MTP decode is L1 `36.73 -> 43.21`,
L2 `43.75 -> 44.46`, L3 `39.09 -> 41.08`, and aggregate TPS is higher on all
six rows. L1 no-MTP prompt TPS is 1.6% below the old row on a 6% shorter L1
prompt. With the compiler-default WMMA register allocation
(`GGML_HIP_FATTN_WMMA_VGPR_THRESHOLD=0`) the long rows are lower: no-MTP L3
1396 / 24.87, MTP L2 1702 / 40.75, MTP L3 1358 / 32.15 (prompt / decode TPS).
Details:
`docs/research/major-topology/D145_AMD_REPOSITORY_SURVEY.md`.

**ROCm decode re-measure (2026-09-26).** The ROCm rows were re-run with the
identical lane contract and decode improved on five of six rows: L1 none
`23.82 -> 24.70` (+3.7%), L2 none `24.00 -> 25.74` (+7.2%), L3 none
`20.92 -> 24.85` (+18.8%), L2 MTP `36.10 -> 43.75` (+21.2%), L3 MTP
`36.37 -> 39.09` (+7.5%). L1 MTP moved `38.22 -> 36.73` on a lower acceptance
(`51.0% -> 46.8%`), while the L2/L3 MTP rows gained acceptance
(`50.0% -> 68.1%`, `60.3% -> 67.5%`); MTP decode tracks acceptance, so the
`none` rows are the clean signal.

**Vulkan note (closed 2026-09-27).** A transient `spec=mtp` prompt-processing
collapse (`110-123` tok/s on L1-L3 instead of `1607/1580/1357`) was measured on
2026-09-26 twice in a row with no change to the load section or batch structure
of `server.log`, and **did not reproduce** on 2026-09-27: the identical command
returned `1361.9` tok/s at L3 next to `1365.0` for `-dev Vulkan0,Vulkan1 -ts 50,50`.
It is therefore a driver/VRAM-budget state, not a Vulkan code issue. Two headroom levers were measured while the collapse
was active: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (the backend otherwise
prefers the `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` type, which this driver
can back with system RAM) took L1 from `122.8` to `1734.4` tok/s, and the
`-dev` order decides which card carries the output layer plus ~1.4 GiB more
("Vulkan0,Vulkan1" leaves the display card at `free 2749`, the reverse order
at `free 1425`). Keep >=3 GiB free on the display card at server start, and do
not poll `\GPU Engine\Utilization Percentage` while a run is active (it halves
decode: `43.3 -> 21.9` tok/s at L2).

### Linux results (2026-09-09, ROCm 10, current binary)

| Format | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MXFP4-requant (dense) | L1 | none | **2253.06** | 29.38 | **15.787** | - |
| Q4_K_M (UD) | L1 | MTP n3 | 1836.97 | 50.13 | 18.674 | 78.1% |
| MXFP4-requant (UD) | L1 | MTP n3 | 1825.13 | 50.99 | 18.716 | 57.6% |
| Q4_K_M (UD) | L2 | none | 1765.82 | 23.53 | 8.517 | - |
| MXFP4-requant (UD) | L2 | none | **2076.46** | 25.92 | **9.777** | - |
| Q4_K_M (UD) | L2 | MTP n3 | 1712.48 | 39.94 | 10.542 | 62.9% |
| MXFP4-requant (UD) | L2 | MTP n3 | 1666.09 | **49.195** | 10.028 | 66.0% |
| MXFP4-hybrid-attnQ6 | L2 | none | 1769.91 | 24.26 | 8.623 | - |
| NVFP4-native | L2 | none | 488.95 | 24.86 | 3.218 | - |
| Q4_K_M (UD) | L3 | none | 1539.60 | 20.80 | 4.735 | - |
| MXFP4-requant (UD) | L3 | none | **1765.49** | 22.60 | **5.362** | - |
| Q4_K_M (UD) | L3 | MTP n3 | 1329.83 | 33.27 | 4.568 | 64.5% |
| MXFP4-requant (UD) | L3 | MTP n3 | 1502.55 | 33.68 | 5.081 | 52.4% |
| MXFP4-hybrid-attnQ6 | L3 | none | 1718.59 | 21.63 | 5.199 | - |
| NVFP4-native | L3 | none | 473.85 | 21.75 | 1.736 | - |

Current binary includes W24 (`nwarps=8` for MXFP4 decode) and W26 (MXFP4
prefill routed to MMQ): MXFP4 prefill +17-21% and decode +3-5% vs before.
MTP n3 is the decode optimum; acceptance profile `0.800/0.600/0.432` (L2),
and all `p_min`/`n_max`/draft-up-quantization attempts are negative. MTP
acceptance falls at L3 (52-64%) and NVFP4-native is not usable for
prompt-heavy lanes; hybrid is quality-first. L1/L2 MTP rows were recorded on
the W20/W24 binary (pre-W26 prefill routing); details and exact artifacts in
[PERFORMANCE.md](PERFORMANCE.md).

### Linux vs Windows (same lanes)

Windows re-runs (2026-09-23) repeat every Linux row on both Windows backends
with the same lane contract. Cells are `prompt / decode` in tok/s.

| Format | Lane | Spec | Linux ROCm 10 | Windows ROCm 7.2 | Windows Vulkan |
| --- | --- | --- | --- | --- | --- |
| MXFP4-requant (dense) | L1 | none | **2253.06** / **29.38** | 1999.23 / 27.05 | 1746.42 / 28.06 |
| Q4_K_M (UD) | L1 | MTP n3 | 1836.97 / **50.13** | 1810.81 / 38.22 | 1606.98 / 39.00 |
| MXFP4-requant (UD) | L1 | MTP n3 | 1825.13 / **50.99** | 1825.71 / 44.77 | 1739.19 / 46.35 |
| Q4_K_M (UD) | L2 | none | 1765.82 / 23.53 | **1819.46** / **24.00** | 1470.80 / 23.61 |
| MXFP4-requant (UD) | L2 | none | **2076.46** / 25.92 | 1813.11 / 25.25 | 1577.90 / **25.95** |
| Q4_K_M (UD) | L2 | MTP n3 | 1712.48 / **39.94** | **1744.44** / 36.10 | 1580.02 / 35.36 |
| MXFP4-requant (UD) | L2 | MTP n3 | 1666.09 / **49.20** | **1751.81** / 41.49 | 1703.11 / 44.99 |
| MXFP4-hybrid-attnQ6 | L2 | none | **1769.91** / 24.26 | 1756.82 / 24.44 | 1542.28 / **24.67** |
| NVFP4-native | L2 | none | 488.95 / 24.86 | 79.05 / 24.65 | **1560.12** / **25.81** |
| Q4_K_M (UD) | L3 | none | **1539.60** / 20.80 | 1525.66 / 20.92 | 1243.99 / **22.19** |
| MXFP4-requant (UD) | L3 | none | **1765.49** / 22.60 | 1528.46 / 22.01 | 1322.88 / **23.48** |
| Q4_K_M (UD) | L3 | MTP n3 | 1329.83 / 33.27 | **1472.01** / **36.37** | 1357.37 / 35.14 |
| MXFP4-requant (UD) | L3 | MTP n3 | 1502.55 / 33.68 | 1482.71 / 36.78 | 1447.82 / **41.64** |
| MXFP4-hybrid-attnQ6 | L3 | none | **1718.59** / 21.63 | 1484.54 / 21.35 | 1295.55 / **22.61** |
| NVFP4-native | L3 | none | 473.85 / 21.75 | 79.71 / 22.35 | **1307.73** / **23.17** |

Read this table together with the caveats:

- **Linux ROCm rows used GPU peer-to-peer (P2P)**; ROCm on Windows does not
  provide P2P, so the Windows ROCm column is a non-P2P baseline. The
  Windows-vs-Linux delta mixes the OS/driver change with the loss of P2P for
  cross-device layer traffic.
- **NVFP4-native is broken on Windows ROCm**: prompt throughput collapses to
  79 tok/s against 489 on Linux (-84%) while decode stays at parity. Windows
  Vulkan runs the same model normally (1560/1307), so the regression is in
  the Windows HIP path, not in the model.
- **MXFP4 prompt throughput is 12-14% below Linux on Windows ROCm**
  (`2076 -> 1813` at L2, `1765 -> 1528` at L3, `2253 -> 1999` at L1 dense);
  Q4_K_M and hybrid are at parity (±3%). MXFP4 decode is within 3%.
- **MTP acceptance is lower on Windows** (47-60% against 52-78% on Linux),
  which costs MTP decode (`Q4_K_M L1: 50.13 -> 38.22`); the L3 MTP rows are
  the exception and land slightly above Linux.
- **Vulkan gives up prompt throughput** (L3 1244 vs ROCm 1526) but wins
  decode on several rows and handles NVFP4-native far better than Windows
  ROCm.
- Single run per cell (r1): treat deltas below ~3% as noise.

### Model quality (PPL, 512 chunks; Linux ROCm 10)

| Format | bpw | PPL | Δ vs Q4_K_M |
| --- | ---: | ---: | ---: |
| Q4_K_M | 5.01 | **6.7802 ± 0.050** | — baseline |
| MXFP4-native | 4.25 | 7.1391 ± 0.054 | +5.29% |
| MXFP4-requant | 4.25 | 7.1937 ± 0.055 | +6.10% |
| MXFP4-hybrid-attnQ6 | 4.85 | **6.9925 ± 0.054** | +3.13% |
| NVFP4-native | 4.50 | **6.9840 ± 0.052** | +3.01% |

Q4_K_M stays the production quality baseline. MXFP4/NVFP4 trade quality for
speed — compare speed only together with this table. imatrix for FP4 formats
is not implemented (`quantize_mxfp4` ignores `quant_weights`).

## Reproducing the ROCm results

The ROCm rows need more than a default build. In short:

1. Build with the ROCm 10.2 Python SDK as in
   [docs/build.md](docs/build.md#rocmhip-on-windows-rdna4-rocm-102-python-sdk-reference),
   including the `--rocm-device-lib-path` flag and the three runtime DLLs
   copied next to `llama-server.exe`. Every shell that starts the server also
   needs the SDK `bin` directory on `PATH`; without it the server exits at
   once with `0xC0000135`.
2. If ROCm exposes an integrated Radeon GPU, select the discrete cards with
   `HIP_VISIBLE_DEVICES` (`1,2` on the reference machine). After checking the
   resulting device names, use `-dev ROCm1,ROCm0 -sm layer -ts 1,1` for the
   published dual-GPU profile.
3. Set the benchmark profile via environment variables:
   `GGML_SCHED_PIPELINE_COPIES=2`, `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`,
   `LLAMA_ARG_THREADS=8`, and for MTP `LLAMA_SPEC_PREFILL_WINDOW=320`.

The build was verified in a fresh build directory on Windows 11 with the
RX 9070 XT (`gfx1201`). Builds for other GPU targets are unverified. MTP decode
varies with draft acceptance. Across seeds 42, 7 and 123, L1 MTP ranged from
42.7 to 56.4 tok/s. See [PERFORMANCE.md](PERFORMANCE.md#windows-rocm-102-q4_k_m-l1-l3-2026-12-02)
for the full benchmark settings and results.

## Quick Start

Install GUI dependencies and launch from the repository root:

```powershell
python -m pip install -r gui/requirements-gui.txt
python run.py
```

In the GUI: open **Build & Setup** and configure a backend, build or select
`llama-server`, open **Launch Server** and pick a GGUF model. Start with
`Spec: None` for the baseline; for an MTP-enabled GGUF use depth 3 as the
starting point. Use the recommended explicit device order in
**Benchmark / Autotune** — `Auto` is discovery only, not a benchmark
contract. Full build commands and requirements: [docs/build.md](docs/build.md).

## Benchmarking

Canonical methodology, lane contracts and history:
[BENCHMARKS.md](BENCHMARKS.md), `build_logs/agent-workload/BENCH_RUNS.csv`,
`BENCH_RECENT.md`, `BENCH_LANES.md`, `docs/research/RESULTS_LOG.md`,
and the per-experiment notes in [docs/research/](docs/research/). Always
compare neighboring controls (same model, backend, device order, split,
context, prompt/output length, batch/ubatch, KV, spec, cache policy and
background load); record an explicit `-dev` route for every dual-GPU result.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `gui2/` | GUI 2.0: local web UI (FastHTML + HTMX) |
| `src/`, `common/`, `include/` | llama runtime and speculative pipeline |
| `ggml/src/ggml-vulkan/`, `ggml/src/ggml-hip/`, `ggml/src/ggml-cuda/`, `ggml/src/ggml-cpu/` | Backends (CUDA layer is the HIP-compatible kernel source) |
| `scripts/` | Benchmark and autotune runners (`bench2.py`, agent workload) |
| `PERFORMANCE.md` | Current benchmark tables and lane contracts |
| `docs/` | Backends, build, RPC, research notes (accepted/rejected experiments) |

## Development

Read [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) before changing the fork. When reporting
performance, include the model, backend, device order, split, context, actual
prompt/output tokens, batch/ubatch, KV types, speculative mode, cache policy
and background load.

## License and Security

Derived from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp),
MIT [LICENSE](LICENSE); bundled third-party components retain their own
notices. Security issues are handled privately per
[SECURITY.md](docs/SECURITY.md).
