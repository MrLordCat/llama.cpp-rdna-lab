# llama.cpp-rdna-lab

> **Project status:** Active development will be limited for the near future, and significant updates are unlikely in the short term. The cost of the AI models used for development—particularly DeepSeek—has increased, while my subscription-based model access is currently being prioritized for other projects. Maintaining several AI-heavy projects in parallel is therefore not financially practical at the moment.
> The repository is not abandoned. I will continue to maintain it when necessary and may still make smaller fixes or improvements, but larger optimization and research work will resume when resources allow.

Hardware-focused fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
for local AI on Windows with two AMD RDNA4 GPUs. It combines the llama.cpp
runtime with a local web GUI (GUI 2.0, `gui2/`), reproducible benchmark
tooling, long-context work, and AMD-specific Vulkan and ROCm/HIP
optimizations. The desktop application is branded **RDNA LLM Studio**.

The primary workload is agentic coding: large cold prompts, single-user
requests, long contexts, tool use, vision, and speculative decode. Since
2026-12-04 the main model is **Qwen4-35B-A3B** (MoE, 3B active, arch
`qwen4exp`); **Qwen3.8-27B** stays the control model for regression checks.
The main performance priority is prompt evaluation. MTP is kept only when its
decode gain does not impose an unacceptable prefill cost.

> Specialized research and production fork, not a drop-in replacement for every
> upstream platform. Results and defaults are tuned for the reference
> dual-RX 9070 XT machine. This file is the presentation and headline results;
> details live in the linked documents below.

## Documents

- [Performance](PERFORMANCE.md) — Qwen3.8 peer tables, lane contracts, Linux
  reference rows, and model quality (PPL)
- [Benchmarking](BENCHMARKS.md) — canonical benchmark methodology and history
- [Fork Details](FORK_DETAILS.md) — fork-only features, backend fixes,
  runtime profiles
- [MTP](MTP.md) — MTP behavior and practical rules
- [Qwen4 long context](docs/LONG_CONTEXT_QWEN4.md) — sparse prefill
  FlashAttention (Vulkan + new ROCm kernel), 8-bit indexer cache, L1-L5 results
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
| Backends | Vulkan, ROCm/HIP, and CPU (+ remote GPU via RPC) |
| Main model | Qwen4-35B-A3B UD-Q4_K_M (`qwen4exp`), with MTP |
| Control model | Qwen3.8-27B Q4_K_M with MTP; MXFP4 / IQ4_XS for speed lanes |
| Main objective | Maximum cold prompt evaluation without sacrificing useful decode speed |
| Serving | OpenAI-compatible `llama-server` plus the local web GUI (GUI 2.0) |

Supported backends, model/format matrix and vision:
[docs/BACKENDS_AND_MODELS.md](docs/BACKENDS_AND_MODELS.md).

## Project Goals

- Run the main model faster than upstream llama.cpp on the same machine, for
  both prompt evaluation and decode.
- Maximize prompt-evaluation throughput for agent workloads.
- Use both GPUs without moving the active working set into system RAM.
- Make MTP improve decode while keeping long-prompt prefill close to baseline.
- Provide a practical GUI for building, launching, monitoring, and autotuning.
- Keep performance claims reproducible through cold, lane-locked benchmarks
  with fixed answer checks.
- Keep the fork maintainable by carrying only useful backends and upstream
  changes.

## Reference System

- Windows 11, AMD Ryzen 7 7700, ASUS ROG STRIX B650E-E, 32 GB RAM (since
  2026-11; the September rows were measured on a Ryzen 7 5800X3D)
- 2x AMD Radeon RX 9070 XT, 16 GB VRAM each, RDNA4 `gfx1201`
- AMD ROCm 10.2 Python SDK (pip wheels, AMD clang 24) for ROCm builds, AMD
  Adrenalin driver 26.11.2 with its Vulkan driver
- Main model: `Qwen4-35B-A3B-UD-Q4_K_M` (two GGUF shards; the second shard is
  the 11 GB PLE n-gram table, kept in system RAM)
- Control model: `Qwen3.8-27B-UD-Q4_K_M.gguf`; vision projector
  `mmproj-F16.gguf`

The two GPUs are normally used with layer split, not tensor split. GPU1 is the
preferred output device because GPU0 also drives the desktop. Device order is
backend- and workload-sensitive; exact routes are recorded with each benchmark.
See [Active Branches](docs/BRANCHES.md) for branch status.

## Performance Summary

### Benchmark levels L1-L3

All rows use one server slot, FlashAttention, cold prompt processing, no
prompt-cache reuse, no prime pass, `batch 8192 / ubatch 1024`, `-ngl 999`,
`seed 42`, temperature 0.2, top-p 0.9, `--no-warmup`. Three-tier agent
workload: L1/L2 use a repository snapshot, L3 uses a deterministic synthetic
context (repo-snapshot is capped at ~53K tokens). Every published run must
also answer 6 fixed long-context questions correctly.

| Lane | Context | Actual prompt | Output | Context source |
| --- | ---: | ---: | ---: | --- |
| L1 | 16,384 | ~7.9-8.4K | 128 | repo-snapshot |
| L2 | 49,152 | ~30.6-33.9K | 256 | repo-snapshot |
| L3 | 98,304 | ~64.3K | 256 | synthetic |

### Qwen4-35B-A3B (main model, 2026-12-04)

Model `Qwen4-35B-A3B-UD-Q4_K_M`, two GPUs, layer split `-ts 1,1`, KV
`f16 / f16`, `-ot per_layer_token_embd=CPU` (the PLE n-gram table stays in
system RAM), 8 threads. Vulkan route `-dev Vulkan2,Vulkan1`, ROCm route
`-dev ROCm1,ROCm0` with `HIP_VISIBLE_DEVICES=1,2`. Actual prompt L1 7876,
L3 64262 tokens. Upstream is ggml-org master `59b716523` built for Vulkan on
the same machine and run next to the fork in the same session (two runs each,
averaged). Cells are prompt / decode tok/s.

| Backend | Lane | Spec | Fork | Upstream | Fork vs upstream |
| --- | --- | --- | --- | --- | --- |
| Vulkan | L1 | none | **4770 / 92.2** | 4497 / 89.9 | +6% / +2.5% |
| Vulkan | L3 | none | **3792 / 84.8** | 3552 / 82.2 | +7% / +3% |
| Vulkan | L1 | MTP n1 | **4515** / 100.9 (acc 83%) | 3961 / **104.7** (acc 81%) | +14% / −4% |
| Vulkan | L3 | MTP n1 | **3787** / 97.1 (acc 82%) | 2909 / **102.5** (acc 90%) | +30% / −5% |
| Vulkan | L3 | MTP n2 | **3759 / 99.4** (acc 65%) | 2925 / 86.5 (acc 69%) | +29% / +15% |
| ROCm 10.2 | L1 | none | 4738 / 72.9 | - | - |
| ROCm 10.2 | L3 | none | 3284 / 57.5 | - | - |
| ROCm 10.2 | L1 | MTP n2 | 3812 / 89.9 (acc 59%) | - | - |
| ROCm 10.2 | L3 | MTP n2 | 3344 / 68.5 (acc 58%) | - | - |

- Without speculation the fork is ahead of upstream on both prompt and decode.
  With MTP the fork keeps almost all of its prefill (upstream loses 12-18% of
  it), while the best upstream MTP decode is still 4-5% higher; closing that
  gap is the open MTP work.
- MTP draft length: n=1 is best at L1 on Vulkan, n=2 at L3 and on ROCm; n=3
  is a net loss for this model. Pass `--spec-n` explicitly.
- Vulkan is the faster backend for this model; ROCm decode is ~20% behind it
  (more, smaller kernel launches per token).
- Main fork changes behind these rows (D147/D148): incremental k-pool layout
  update for the QSA indexer (the per-token cell scan cost 0.67 ms at 64K),
  sparse FlashAttention over the indexer's top-k cells, in-place recurrent
  state reads, the PLE n-gram gather done once per graph, fused
  `RMS_NORM+MUL`, `SSM_CONV+SILU` and `UNARY+MUL` on Vulkan, radix `TOP_K`,
  the `MUL_MAT_ID` prepass, and on ROCm small-copy staging plus a
  warp-per-row MMVQ kernel for short rows.
- Useful switches: `LLAMA_KPOOL_VERIFY=1` checks every k-pool layout update
  against a full rebuild; `GGML_VK_FA_SPARSE_DISABLE=1` turns sparse FA off
  (Vulkan; `GGML_CUDA_FA_SPARSE=0` on ROCm);
  `LLAMA_TG_GRAPH_SLOTS=0` turns off draft graph reuse. Do not enable
  `LLAMA_QWEN4EXP_MTP_EMBD_COPY=1` on 16 GB cards: the extra ~0.5 GB pushes
  the output card into WDDM paging.

### Qwen4-35B-A3B long context (D151, 2026-12-05)

Same model and route, KV `f8_e4m3 / f8_e4m3`. QSA keeps about 2.1K cells per
query token; prefill FlashAttention now gathers only those cells on both
backends (Vulkan: sparse FA extended to prefill; ROCm: new WMMA kernel, HIP had
no sparse FA before and upstream has none for RDNA). The indexer cache is now
K-only and q8_0 (98K context: 960 -> 255 MiB). Cells are prompt / decode tok/s;
L1-L3 answered all 6 questions on both backends.

| Lane | Prompt | Vulkan before | Vulkan D151 | ROCm dense | ROCm D151 |
| --- | ---: | --- | --- | --- | --- |
| L3 | 64.3K | 3438 / 85.1 | **4560-4800** / 85 | 3738 / 72.5 | **4666 / 75.5** |
| L4 | 94.2K | 2617 / 80.3 | **4234** / 79.9 | 3233 / 67.2 | **4533 / 75.3** |
| L5 | 189K | 1345 / 68.4 | **3711** / 70.7 | - | **4105 / 67.9** |

- L5 prefill is 2.8x faster on Vulkan; ROCm is now the faster backend for
  prompts at L4/L5. L1 is unchanged (sparse prefill starts at 4x the budget).
- Qwen3.8 has no QSA selection, so it is unaffected (control runs unchanged).
- Details, kernel microbenchmarks and switches:
  [docs/LONG_CONTEXT_QWEN4.md](docs/LONG_CONTEXT_QWEN4.md).

### Qwen3.8-27B (control model, Windows 2026-12-02/03)

Model `Qwen3.8-27B-UD-Q4_K_M.gguf`, KV `f8_e4m3 / f8_e4m3`, two GPUs. ROCm
rows: D145 code, `-dev ROCm1,ROCm0`, profile `GGML_SCHED_PIPELINE_COPIES=2`,
`GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`, MTP rows add
`LLAMA_SPEC_PREFILL_WINDOW=320`. Vulkan rows: D146 code, `-dev Vulkan2,Vulkan1`,
MTP rows use `LLAMA_VK_MTP_KV_LAST_F16=8`. Actual prompt L1 7901, L2 30609,
L3 64287 tokens; every run answered its 6 questions correctly.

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

- Vulkan decodes faster than ROCm without speculation (+3..+11%); with MTP
  the two are within acceptance noise. ROCm keeps 10-12% more prompt
  throughput.
- The D147/D148 work made Qwen3.8 ROCm decode ~3% faster again (2026-12-04
  control: L1-L3 2021/29.6, 1924/28.5, 1655/27.0; MTP L2 acceptance
  unchanged at 154/299).
- `Qwen3.8-27B-UD-IQ4_XS` measures within a few percent of Q4_K_M on two
  GPUs and also runs on a single 16 GB card (KV `q4_0`, decode 31.6 tok/s,
  56 tok/s with MTP at 16K): [IQ4_XS results](docs/PERFORMANCE_IQ4_XS.md).
- Key backend fixes behind these rows: a 50 us keepalive kernel that stops an
  idle GPU from running its next small-kernel graph 15-20% slower in a dual
  split (`GGML_HIP_KEEPALIVE_US`, Vulkan has its own keepalive), MTP verify
  kernels on ROCm that no longer re-decode scales per column or re-read K/V
  per head, and GQA packing in the FP8 WMMA flash attention.
- Keep at least 3 GiB free on the display card at server start, and do not
  poll `\GPU Engine\Utilization Percentage` during a run (it halves decode).

Linux ROCm 10 reference rows, the Windows-vs-Linux comparison, MXFP4/NVFP4
formats and model quality (PPL) are in [PERFORMANCE.md](PERFORMANCE.md).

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
3. For the Qwen3.8 rows, set the benchmark profile via environment variables:
   `GGML_SCHED_PIPELINE_COPIES=2`, `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`,
   `LLAMA_ARG_THREADS=8`, and for MTP `LLAMA_SPEC_PREFILL_WINDOW=320`.
   The Qwen4 rows only need `LLAMA_ARG_THREADS=8` and
   `-ot per_layer_token_embd=CPU` on the server command line.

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
`Spec: None` for the baseline; for an MTP-enabled GGUF start with depth 3 for
Qwen3.8 and depth 1-2 for Qwen4. Use the recommended explicit device order in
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
