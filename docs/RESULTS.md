# Detailed results

Full benchmark tables moved from the main README on 2026-12-05. The README keeps
the headline numbers; this file keeps the settings behind them.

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
  [docs/LONG_CONTEXT_QWEN4.md](LONG_CONTEXT_QWEN4.md).

### Qwen4-35B-A3B Q6 hybrid (D151, 2026-12-05)

Experts and attention from `UD-Q6_K_XL` shard 1 (28.4 GB), PLE n-gram table
from `UD-Q4_K_M` shard 2 (IQ4_NL, 10.7 GB) instead of the 20.3 GB q8_0 one,
which does not fit next to the model in 32 GB RAM. Both shards are hard links
named `Qwen4-35B-A3B-Q6-pleIQ4-0000{1,2}-of-00002.gguf`. KV `f8_e4m3`, other
settings as above. Cells are prompt / decode tok/s, two runs each.

| Lane | Vulkan, all on GPU | ROCm |
| --- | --- | --- |
| L1 | 4588-4689 / 88-90 | 4054 / 83.0 (`-ts 20,22`) |
| L2 | 4704-4829 / 80-81 | 4191 / 81.6 (`-ts 20,22`) |
| L3 | 4544-4737 / 81-83 (`LLAMA_NO_INPUT_OFFLOAD=1`) | 2316 / 69.5 (`-ts 19,23 -ot blk\.39\.ffn_.*_exps=CPU --no-mmap`) |

- Vulkan answered all 6 questions (one server, 98K context).
- Before D151 the Q6 model needed expert offload at L3 and reached
  1711-1727 / 70.4; the smaller indexer cache freed enough VRAM to keep it all
  on the GPUs.
- ROCm leaves about 1 GB less VRAM per card than Vulkan (15.1-15.4 vs
  16.3 GB), so L3 needs one expert layer in system RAM; the copy over PCIe
  per ubatch is the limit. Use Vulkan for Q6.
- Without `LLAMA_NO_INPUT_OFFLOAD=1` Vulkan L3 overflows VRAM (~290 tok/s).
- The first run after switching models can be cold (L1 1700-3100); repeat it.

### Qwen4-35B-A3B on one 16 GB card (Vulkan, 2026-12-05)

`UD-Q4_K_M`, one RX 9070 XT (not driving a display), `LLAMA_NO_INPUT_OFFLOAD=1`,
`-ub 4096`, part of the experts in system RAM via `-ncmoe`. Their weights are
copied to the GPU every ubatch during prefill, so a larger ubatch pays off.

| Lane | Settings | Prompt / decode |
| --- | --- | --- |
| L1 | `-ncmoe 18`, KV f16 | 1543 / 38.0 |
| L2 | `-ncmoe 19`, KV f8 | 1660 / 35.5 |
| L3 | `-ncmoe 22`, KV f8 | 1189 / 32.6 |

- Keep about 1 GB of VRAM free at start: the attention mask grows with the
  context (98K x 4096 tokens is about 0.8 GB). `-ub 8192` runs into paging.
- L3 uses about 21 GB of system RAM (PLE table + 22 expert layers); L4 on one
  card will likely run out of 32 GB RAM.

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
  56 tok/s with MTP at 16K): [IQ4_XS results](PERFORMANCE_IQ4_XS.md).
- Key backend fixes behind these rows: a 50 us keepalive kernel that stops an
  idle GPU from running its next small-kernel graph 15-20% slower in a dual
  split (`GGML_HIP_KEEPALIVE_US`, Vulkan has its own keepalive), MTP verify
  kernels on ROCm that no longer re-decode scales per column or re-read K/V
  per head, and GQA packing in the FP8 WMMA flash attention.
- Keep at least 3 GiB free on the display card at server start, and do not
  poll `\GPU Engine\Utilization Percentage` during a run (it halves decode).

Linux ROCm 10 reference rows, the Windows-vs-Linux comparison, MXFP4/NVFP4
formats and model quality (PPL) are in [PERFORMANCE.md](../PERFORMANCE.md).

## Reproducing the ROCm results

The ROCm rows need more than a default build. In short:

1. Build with the ROCm 10.2 Python SDK as in
   [docs/build.md](build.md#rocmhip-on-windows-rdna4-rocm-102-python-sdk-reference),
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
42.7 to 56.4 tok/s. See [PERFORMANCE.md](../PERFORMANCE.md#windows-rocm-102-q4_k_m-l1-l3-2026-12-02)
for the full benchmark settings and results.

