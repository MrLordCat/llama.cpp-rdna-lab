# Qwen4-35B-A3B long context: sparse prefill FlashAttention (D151, 2026-12-05)

Qwen4-35B-A3B (`qwen4exp`) attends through QSA: an indexer scores pools of 4 KV cells,
each query token keeps its top 512 pools plus the incomplete tail (about 2.1K cells), and
all heads of the token share that selection. Before D151 only decode used this sparsity;
prefill FlashAttention walked the whole KV range, so prefill time per ubatch grew linearly
with the position (204 ms at the start, 669 ms at 94K, 1426 ms at 180K).

## Why a per-token gather

Measured at L4 (~92K positions, 23,040 visible pools): every query picks 2.2% of the pools,
but the union over a tile of neighbouring queries grows fast.

| Query tile | Union of picked pools | 64-cell blocks touched |
| ---: | ---: | ---: |
| 16 | 15.4% | 85% |
| 32 | 28.7% | 95% |
| 64 | 49.1% | 99% |

Skipping fully masked blocks (`mask_opt`) or attending over the tile union saves almost
nothing. The kernels therefore gather each token's own cells: one workgroup per
(token, KV head), the GQA heads of that KV head (8 for Qwen4) share the list.

## Implementation

**Vulkan** (`ggml/src/ggml-vulkan/runtime/vk_dispatch.inc`): the D147 sparse FA (mask row
compacted to an index list, gather only those cells) now also runs on prefill batches, with
GQA packing of one token per workgroup. Eligible sparse prefill can read the f8 cache
directly instead of converting it to f16 as a whole before every FA call. With sparse
prefill enabled and sparse FA not globally disabled, a masked prefill with `N > 8` is a
candidate when `n_kv_max > 0` and `KV >= max(4096, ratio * n_kv_max)`
(`ratio` defaults to 4, with a minimum of 2). A later gate also checks GQA
packing, the kernel path and mask constraints before selecting sparse FA.

**ROCm/HIP** (`ggml/src/ggml-cuda/fattn-qsa-sparse.cu`, new): HIP had no sparse FA at all,
and upstream has it only for NVIDIA, CDNA and GCN, not RDNA.
- Compaction: mask row to ascending index list (warp-shuffle prefix; a decode row is split
  into chunks over several blocks).
- Attention on RDNA4: WMMA 16x16x16 for S = QK^T and O += PV, 64-cell tiles, 4 waves, raw
  K/V rows are fetched into registers one phase early so the gather overlaps the WMMA work,
  f8 -> f16 by a bit shift. Other AMD GPUs use a scalar variant.
- Decode / MTP verify: split over the list plus a combine kernel.
- A sparse FA node no longer reserves an f16 copy of the cache in its output allocation.

**Chunked QSA prefill (D159)** (`src/models/qwen4exp.cpp`): the selection and attention run in slices of
`LLAMA_QSA_CHUNK` tokens, which bounds the `[n_kv, n_tokens]` mask and the `[n_pool, n_tokens]` indexer
scores, the two largest compute tensors of a long prefill ubatch. The default is 1024; a positive value is
rounded down to a multiple of 128 (R176), `0` (or a negative value) means the whole ubatch, and a non-numeric value
warns and uses 1024. Only single-stream KV (`ne[3] == 1`) is chunked. At 98K with `-ub 4096` chunking lowered
prefill by ~18% against an unchunked graph that fits; the unchunked path is only worth it when it fits.

**Indexer cache** (`src/llama-memory-hybrid-idx.cpp`): the cache allocated a V tensor as
large as K that is never read; it is now K-only. With an f8 KV cache the indexer cache
uses q8_0 instead of f16. Size at 98K context (both cards): 960 MiB -> 255 MiB; at 256K
about 2.6 GiB -> 0.7 GiB.

## Results

Qwen4-35B-A3B UD-Q4_K_M, two RX 9070 XT, layer split, KV `f8_e4m3`, batch 8192 /
ubatch 1024, cold prompt, no speculation. Cells are prompt / decode tok/s. Every L1-L3 run
answered its 6 fixed questions correctly.

These D151 results were measured on 2026-12-05 on the previous Ryzen 7 7700
machine; current numbers are in [README results](../README.md#results) and
[detailed results](RESULTS.md).

| Level | Prompt | Vulkan before | Vulkan D151 | ROCm dense | ROCm D151 |
| --- | ---: | --- | --- | --- | --- |
| L1 | 7.9K | 4844 / 89 | 4842 / 92 | 4789 / 82.8 | 4846 / 82.7 |
| L2 | 30.6K | 4561 / 84 | 5016 / 82 | 4506 / 78.3 | 4800 / 81.1 |
| L3 | 64.3K | 3438-3517 / 85 | **4560-4800** / 85 | 3738 / 72.5 | **4666 / 75.5** |
| L4 | 94.2K | 2617 / 80.3 | **4234-4275** / 80 | 3233 / 67.2 | **4533 / 75.3** |
| L5 | 189K | 1345 / 68.4 | **3711** / 70.7 | - | **4105 / 67.9** |

Kernel microbenchmark (`test-backend-ops perf`, Qwen4 shape: D 256, GQA 8, budget 2112,
f8 cache), microseconds per call:

| Case | ROCm dense | ROCm D151 | Vulkan sparse |
| --- | ---: | ---: | ---: |
| decode, KV 32K / 64K | 35 / 59 | **27 / 24** | 90 / 113 |
| prefill 1024 tokens, KV 32K / 64K | 19,175 / 40,519 | **5,027 / 5,097** | 6,370 / 6,629 |

Checks: `test-backend-ops -o FLASH_ATTN_EXT` on Vulkan 4328/4328; on ROCm every sparse case
passes (new prefill cases for GQA 8/12, 37..512 tokens, f16/f8/q8_0). The full ROCm FA suite
has 162 old dense failures (hsk=128, prec=def) and an abort in `fattn-wmma-f16.cu`, identical
with the sparse path disabled. Qwen3.8-27B has no QSA selection, so these paths never engage
for it; its control runs are unchanged (Vulkan 1783/1704/1489, ROCm 1803/1689/1457, 6/6).

L6 (256K) has not been measured yet.

### 475K agent sessions (R176)

`python -I scripts/lab/lab.py longctx longctx-q4-rocm` (`longctx-q4` for Vulkan) runs one agent session
on the `serve.ps1 q4 -Ctx 486400` plan through the chat API. It fills 461,568 tokens of repository sources
with 8 sealed records, then runs 10 turns that reuse the cached prefix. It checks fill time, records,
recalls, decode, turn prompts, the prompt cache and spill to shared memory, and a watchdog stops a broken
plan within minutes. `--ctx max` uses the model's own `context_length`.
[R176](research/experiments/R176_rocm_475k_context.md) sections 10-12 have the details. The bench is
built on the f8 cache: it refuses another `-ctk`/`-ctv` unless `--config kv=any`. At 475K, f8 against f16
gives a KL of 0.0079, the same as a change of ubatch size.

On 2026-12-22, Qwen4 Q4, two RX 9070 XT, f8 KV, ngram-v2 on:

| Backend | Fill | Records | Turn prompt (~2K new) | Decode: no draft / draft rejected / drafts accepted | Spill |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROCm | 133 s (3484 t/s) | 8/8 | 0.9-1.3 s | 73-77 / 68-69 / ~600 t/s | 223 MiB |
| Vulkan | 126 s (3664 t/s) | 8/8 | 1.0-1.5 s | 64-68 / 69 / 152-677 t/s | 2 MiB |

Qwen3.8-27B (dense) at its own maximum of 262,144 (`longctx-qwen38-rocm`, ROCm, f8): 238K-token fill in
323 s, 8/8 records, decode 21.9 t/s. That is below the 40 t/s and 5-minute marks, as R176 section 7
estimated.

## Switches

| Variable | Effect |
| --- | --- |
| `GGML_VK_FA_SPARSE_PREFILL=0` | Vulkan: disable the sparse prefill candidate gate for batches over 8 query rows |
| `GGML_VK_FA_SPARSE_PREFILL_DIRECT=0` | Vulkan: convert the quantized cache to f16 first |
| `GGML_VK_FA_SPARSE_PREFILL_RATIO=<n>` | Vulkan: sparse prefill candidate when KV >= max(4096, n x n_kv_max) (default 4, minimum 2) |
| `GGML_CUDA_FA_SPARSE=0` | ROCm: dense FA (prefill and decode) |
| `GGML_CUDA_FA_SPARSE_WMMA=0` | ROCm: scalar sparse kernel instead of WMMA |
| `GGML_CUDA_FA_SPARSE_RATIO=<n>` | ROCm: prefill threshold (default 4; decode uses 2) |
| `GGML_CUDA_FA_SPARSE_TRACE=1` | ROCm: log every sparse FA call |
| `LLAMA_QSA_IDX_TYPE=<type>` | indexer cache type (default q8_0 with an f8 KV cache) |
| `LLAMA_QSA_IDX_KEEP_V=1` | allocate the unused indexer V tensor again |
| `LLAMA_QSA_CHUNK=<n>` | prefill selection/attention slice in tokens (default 1024, rounded down to a multiple of 128; `0` = whole ubatch); bounds the `[n_kv, n_tokens]` mask and indexer scores (D159, R176) |
| `LLAMA_QSA_REPOOL_SLICE=<n>` | re-pool slice in pools, at least `n_pool_max/8` (default 8192, `0` = one slice); bounds the re-pool gather of the reserve and of a regroup of the whole cache (R176) |
