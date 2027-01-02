# Environment variable registry (RDNA4 research tree)

State as of commit `f704ad8f2` (2026-08-14, phase-3 debt cleanup), plus the
D158-D160 Vulkan memory tiers (2026-12-10). This file is
the single registry of the surviving env-var surface. The debt cleanup removed
the diagnostic scaffolding; see "Removed by the phase-3 cleanup" below.

Conventions: all envs are read once at backend/first-use time (no hot reload).
ROCm attention envs are read per-op at dispatch time; Vulkan tuning envs are
read once at backend init (some cached per pipeline family).

## ROCm/HIP - flash attention (f8/Q8 routes)

| Var | Purpose |
| --- | --- |
| `GGML_ROCM_FATTN_F8_REFERENCE` | force the f16-converted reference FA route for f8 KV |
| `GGML_ROCM_FATTN_F8_NATIVE_KQ` | native fp8 WMMA KQ route on gfx12 (shape-gated), **on by default**; it also quantizes Q to E4M3. `=0` takes the f16 WMMA route on the same f8 cache (D163: 0.0002 mean KLD less) |
| `GGML_ROCM_FATTN_F8_NATIVE_V` | native fp8 WMMA PV route, on by default with native KQ; it quantizes the softmax P to E4M3. `=0` keeps P*V in f16 |
| `GGML_ROCM_FATTN_F8_GQA_COLS=0` | off: in an answer the query heads of one K/V head no longer share a tile, and every head reads the keys and values again (D138 for heads of 256, R190 for heads of 128) |
| `GGML_ROCM_FATTN_WMMA128=0` | off: prompt attention with heads of 128 goes back to the four-wave body (f8 values) and the MMA kernel (f16 cache) (R190) |
| `GGML_ROCM_FATTN_PROMPT=N` | R222: the least tokens of a batch for the attention kernel of prompts and draft checks (`fattn-prompt.cu`, f8 KV, I32 mask, heads of 128 or 256). Default 12, `0` = the older WMMA bodies. A layer of Qwen3.8 behind 103K takes 17.6 instead of 49.4 ms |
| `GGML_ROCM_MMVQ_GRID=0` | off: weights under four bits (IQ2_S, IQ2_XS, IQ3_S, IQ3_XXS, Q2_K, Q3_K) times 1 to 4 tokens go back to the older kernels. The kernel of R224 (`mmvq-grid.cuh`) takes 0.42-0.67 of their time on the IQ types |
| `GGML_ROCM_FATTN_Q8_V_DIRECT_WMMA` | q8 V direct WMMA route (D=256/cols16/32, nwarps=4) |
| `GGML_ROCM_FATTN_Q8_CHUNKED_WMMA` | q8 chunked WMMA route |
| `GGML_FATTN_WMMA_FORCE_COLS_PER_BLOCK` | force cols-per-block for WMMA FA (debug/experiments) |
| `GGML_QWEN_FA_REDUCED_FORCE` | force the Qwen reduced-FA path |

## ROCm/HIP - MMQ / MMVQ / MoE / Q3K routes

| Var | Purpose |
| --- | --- |
| `GGML_CUDA_FORCE_MMQ_RUNTIME` | force MMQ runtime (no graph) |
| `GGML_MMQ_RDNA4_Q4K_MAX_NE11` | Q4_K/Q5_K MMQ threshold (max columns of the batch), default 256; `1024` reads prompts faster but costs quality (R173 section 3t; after 3x Qwen3.8 KLD 0.0016 against 0.0011) |
| `GGML_CUDA_MMQ_SUM_UNQUANTIZED=1` | rollback: the MMQ q8_1 partial sums (DS4/D2S6 layouts: q4_0/q4_1/q5_1/q4_K/q5_K/q2_K/iq1_s) hold the sum of the unquantized activations as upstream; default `d * sum(q)` (R173 section 3x: Qwen3.8 ub64 KLD 0.0018 -> 0.00056) |
| `GGML_MMQ_RDNA4_IQ_MAX_NE11` | IQ4_XS/IQ4_NL/IQ3 MMQ threshold, default 128; `1024` as above |
| `GGML_CUDA_NODE_HASH=<prefix>` | diagnostic: hash the output of every launched node of uncaptured graphs into `<prefix>.dev<N>.txt` (R173 section 3t) |
| `GGML_CUDA_CUBLAS_VERIFY=1` | diagnostic: repeat every dequantization and hipBLAS GEMM of uncaptured graphs and compare the bits (R173 section 3t) |
| `GGML_MMQ_RDNA4_STREAM_K_MIN_NE11` | stream-K MMQ threshold |
| `GGML_MMVQ_RDNA4_Q3K_MAX_BATCH` | Q3_K MMVQ max batch |
| `GGML_RDNA4_Q3K_SMALLN_DP4A` | Q3_K small-N DP4A route: default ON for ncols_max 2-4, `=1` extends to 5, `=0` disables (production escape hatch) |
| `GGML_OP_OFFLOAD_MIN_BATCH` | offload minimum batch size |
| `GGML_CUDA_Q3K_PADDED_*` | Q3_K padded dequant storage/probe switches |

## ROCm/HIP - graphs, memory, WDDM

| Var | Purpose |
| --- | --- |
| `GGML_CUDA_GRAPH_OPT` / `GGML_CUDA_DISABLE_FUSION` | graph optimization / fusion toggles |
| `GGML_CUDA_FUSION_SKIP=NAME[,NAME...]` / `GGML_CUDA_FUSION_TRACE=1` | diagnostics: refuse fusions by name (prefix match; a composite that uses the refused part goes too) / log each fusion name once when it first fires. The names are in `ggml-cuda/runtime/runtime_graph.inc` |
| `GGML_CUDA_ALLOW_RDNA4_GRAPH_OPT` | enable RDNA4-specific graph optimizations |
| `GGML_HIP_DISABLE_GRAPHS` | disable HIP graphs entirely |
| `GGML_CUDA_WDDM_STRICT_GLOBAL` / `GGML_CUDA_NO_WDDM_BUDGET` | WDDM memory budget controls |
| `GGML_VK_FREE_OS=1` | R173, Windows: the device listing reports the adapter's dedicated VRAM as the total and that minus the other processes' share as free, as the Vulkan backend does (see the Vulkan table); without it HIP reports the WDDM budget and its own runtime as taken |
| `GGML_CUDA_NO_PINNED` / `GGML_CUDA_REGISTER_HOST` | pinned/host memory controls |
| `GGML_CUDA_P2P` / `GGML_CUDA_NO_PEER_COPY_RUNTIME` | peer-to-peer copy switches |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | unified memory (VMM) toggle |
| `GGML_HIP_POOL_CACHE_LIMIT_MB` | HIP buffer pool cache limit |
| `GGML_ROCM_COMPUTE_VBUFFER_SINGLE_CHUNK` / `GGML_COMPUTE_VBUFFER_MAX_CHUNK_SIZE` | ggml-alloc splits ROCm compute buffers into chunks of at most 256 MiB; the first keeps one chunk, the second sets the chunk size for any backend. R176: a buffer that must grow keeps every chunk at least at its current size (1/16 headroom on a regrow), because ROCm keeps freed VRAM in its resource cache and every reallocation added its full size |
| `GGML_ALLOC_TRACE_MIB=N` | V174, any backend: logs every graph reserve (`ggml_alloc_trace: reserve nodes=...`) and each allocation and free of a tensor of N MiB or more. R176: also every compute buffer (re)allocation with the plan size and chunk count, and the first differing nodes when a reserve graph differs from the closest of the last 8 (a real graph that differs from its reserve graph is planned afresh on every ubatch). Diagnostic only |
| `GGML_ALLOC_BY_SIZE` | R178, any backend, default `1`: when the plan of a graph needs a larger compute buffer than the one that exists, the allocator places the same tensors again, the largest first, into the existing chunks (a prompt tail of 819 tokens needed 408 MiB after a 342 MiB reserve; Qwen3.8 at 262K 2557 after 1780). A buffer that has to be allocated is sized the same way when that saves 8 MiB or more: Qwen4 at 475K 416 / 396 -> 368 / 368 MiB. `0`: the graph-order plan only. `2`: the by-size plan for every graph, a stress mode that finds kernels which read a tensor after the allocator considers it free; `lab gate` must pass with it |
| `GGML_CUDA_FORCE_DP4A` / `FORCE_CUBLAS_COMPUTE_16F/32F` | kernel selection overrides |
| `GGML_GDN_CHUNK_SIZE` | GDN chunk size |

## Vulkan - flash attention

| Var | Purpose |
| --- | --- |
| `GGML_VK_FA_FORCE_SCALAR` | force the scalar FA route |
| `GGML_VK_FA_F8_DIRECT` | route probe: dense f8 prefill reads the raw cache in the coopmat1 kernel instead of the f16 preconvert (also changes the FA tuning) |
| `GGML_VK_FA_F8_SMALL_DIRECT` | `=0` turns off the raw-f8 coopmat1 route for batches of <= 8 query rows (decode, MTP verify; default on, D146) |
| `GGML_VK_FA_NO_PRECONVERT` | disable the f8/q8_0 -> f16 preconvert for prefill |
| `GGML_VK_FA_PRECONVERT_MIN_ROWS` | preconvert only from this many query rows (default 2) |
| `GGML_VK_FA_SPARSE_DISABLE` | disable sparse FA for prefill and decode; unset by default, any value including `0` disables it; unset to restore sparse selection ([D151](../LONG_CONTEXT_QWEN4.md)) |
| `GGML_VK_FA_SPARSE_PREFILL` | allow sparse prefill candidates with more than 8 query rows (default on; `=0` disables this candidate gate; eligible batches of at most 8 rows may still use sparse FA; [D151](../LONG_CONTEXT_QWEN4.md)) |
| `GGML_VK_FA_SPARSE_PREFILL_DIRECT` | `=0` preconverts the cache before a sparse (QSA) prefill instead of reading the picked cells raw (D151) |
| `GGML_VK_FA_SPARSE_PREFILL_RATIO` | sparse prefill candidate threshold: `KV >= max(4096, ratio * n_kv_max)` (default 4, minimum 2); `GGML_VK_FA_SPARSE_PREFILL=0` disables the candidate gate ([D151](../LONG_CONTEXT_QWEN4.md)) |
| `GGML_VK_FA_F32ACC` | f32 accumulation toggle |
| `GGML_VK_FA_BLOCK_COLS` / `GGML_VK_FA_BLOCK_ROWS` | FA block size overrides |
| `GGML_VK_FA_DISABLE_SPLIT_K` / `GGML_VK_FA_FORCE_SPLIT_K` | split-K controls |
| `GGML_VK_FA_ROW_SPLIT` | row split for the split-K path |
| `GGML_VK_FA_SCALAR_BC/BR/RS/DSPLIT/NOMASK/SUBGROUP/STAGING` | scalar-FA tuning knobs |
| `GGML_VK_FA_ROUTE_TRACE` / `GGML_VK_FA_OUTDUMP` | route tracing and output dumps (debug) |

## Vulkan - MMVQ / matmul / device

| Var | Purpose |
| --- | --- |
| `GGML_VK_FORCE_MMVQ` / `GGML_VK_DISABLE_MMVQ` | MMVQ route switches |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` | disable int-dot kernels |
| `GGML_VK_DISABLE_COOPMAT` / `GGML_VK_DISABLE_COOPMAT2` | disable coopmat |
| `GGML_VK_DISABLE_F16` / `GGML_VK_DISABLE_BFLOAT16` | dtype availability toggles |
| `GGML_VK_ALLOW_AMD_F32_BATCHED_MUL_MAT_VEC_5_PLUS` | allow batched MMV f32 |
| `GGML_VK_AMD_LARGE_MATMUL_VARIANT` / `FORCE/DISABLE_AMD_LARGE_MATMUL` | large-matmul variant |
| `GGML_VK_DISABLE_AMD_BN256_DEFAULT` / `DISABLE_AMD_WN32_DEFAULT` | AMD default-kernel toggles |
| `GGML_VK_Q3K_QUAD_DEQUANT` / `GGML_VK_Q3K_FFN_DOWN_SPLIT_K` | Q3_K dequant/split-K |
| `GGML_VK_QK_LOW_TILE_SPLIT_K` / `DISABLE_QK_LOW_TILE_DEFAULT` | QK low-tile route |
| `GGML_VK_DISABLE_MULTI_ADD` / `GGML_VK_CONCAT_FAST` / `GGML_VK_DISABLE_FUSION` | fusion/multi-add toggles |
| `GGML_VK_G1_FUSION` | D165 G1 fusions SCALE->SILU, SCALE->SIGMOID, SCALE->DSV4_HC_POST, GATED_DELTA_NET->CPY of the state (default on; `0` off) |
| `GGML_VK_LI_GATHER_FUSE` | D165 G5: LIGHTNING_INDEXER reads its keys through the indices of the GET_ROWS that gathered them from the cache (the GET_ROWS is skipped; the same values). Not for the slices of a chunked QSA prefill (ubatch > `LLAMA_QSA_CHUNK`, D166) (default on; `0` off) |
| `GGML_VK_FREE_OS` | D168, Windows: a device's free memory is its total minus what all processes hold (the `GPU Adapter Memory` counter), without the WDDM budget cap (5.4% of a 16 GB card). `serve.ps1` lists the devices with and without it to see which card also holds a desktop: past the budget that card ran prompt reading 4x slower, a card of its own did not (default off; `1` on) |
| `GGML_VK_GDN_STATE_FUSE` | D165 G1: the GDN kernel writes its final state straight into the recurrent cache instead of a scratch row plus a CPY (default on; `0` off) |
| `GGML_VK_GRAPH_REPLAY` | D165 H4: command buffer replay; a repeated graph submits the command buffers captured on its second computation instead of recording (default on; `0` off) |
| `GGML_VK_GRAPH_REPLAY_STATS` | D165 H4 diagnostics: log replays, captures and recorded graphs every 200 graphs and at exit (`1` on) |
| `GGML_VK_GRAPH_REPLAY_MAX_GFLOP` | D165 H4: graphs above this many GFLOP (prefill) are not captured (default `100`; `0` no limit, used to test replay on large graphs) |
| `GGML_VK_GRAPH_REPLAY_MIN_NODES` | D165 H4: graphs below this many nodes are recorded, never captured (default `32`; `0` captures every graph, the first H4 form). The MTP draft of a model split over 2 cards runs graphs of 1-3 nodes whose widths alternate under one cache key: each capture was replayed once and dropped, and Qwen3.8 MTP n3 lost 15% (D165 §8.20) |
| `GGML_VK_KEEPALIVE_US` / `GGML_VK_KEEPALIVE_WINDOW_MS` | D146: on two or more devices a host thread keeps a tiny fill queued on every device that computed, every `_US` (default 200, `0` off), for `_WINDOW_MS` after the last graph. D169: window 50 -> 2000 ms by default. A prompt that rebuilds the freed prompt scheduler left ~85 ms without a graph, the keepalive stopped and restarted, and in 3-5 of 20 such requests (Qwen4, 79-token prompt, decode-scheduler limit 64) the output card then ran its decode split 54% slower for 50-400 tokens. With 2000 ms, or with no keepalive, none in 20; continuous decode unchanged (Qwen4 S1, Qwen3.8 MTP S1 equal) |
| `GGML_VK_KEEPALIVE_QUEUE` | D168: the multi-device keepalive (D146, `GGML_VK_KEEPALIVE_US` / `_WINDOW_MS`) submits to a second queue of the compute family. On the compute queue its fill waited behind a graph that H2 submits early behind a semaphore wait, so the second card of a layer split idled through the first card's stage: Qwen3.8 2 cards 64K decode 27.1 -> 30.6, MTP 57.8 -> 62.3, Qwen4 +1% (default on when the family has 2+ queues; `0` the compute queue) |
| `GGML_VK_MM_F32ACC` | D167/D170: accumulators of the mat-mat MUL_MAT and MUL_MAT_ID (coopmat routes). Default (since 2026-12-14): f32 for every matmul. `0`: f16, unless the node asks for f32: `op_params[0]` = `GGML_PREC_F32` (the output layer, `LLAMA_OUTPUT_F32ACC`; the qwen4exp expert matmuls) or the fork's accumulator hint `op_params[1]` on a MUL_MAT (every qwen4exp MUL_MAT, `LLAMA_QWEN4_PREC_F32`). Against an all-f32 path (D170): Qwen4 Q4 prefill KLD 0.0186 -> 0.0115 (f32 accumulators alone), Qwen3.8 0.00045 -> 0.000001 at -0.5...-1.5% prompt reading at 64K (accepted for the quality). Mat-vec (decode, MTP verify) is not affected |
| `GGML_VK_MMVQ_BATCH_AS_VEC` | D165 M6: on AMD a mat-vec with 2..4 columns (MTP verify) picks MMVQ by the one-column rule, so q8_0 weights and k < 2048 keep f32 activations as in decode (default on; `0`: MMVQ for every batch, the old rule) |
| `GGML_VK_HC_GATE4` | D147 SCALE->SIGMOID->SCALE->DSV4_HC_POST in one shader; default off since D165 G1 because the in-shader sigmoid is not bit-identical to the SIGMOID kernel in every graph; `1` on |
| `GGML_VK_VISIBLE_DEVICES` | device selection |
| `GGML_VK_ALLOW_GRAPHICS_QUEUE` / `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` / `GGML_VK_DISABLE_ASYNC` | queue placement |
| `GGML_VK_FORCE_MAX_ALLOCATION_SIZE` / `FORCE_MAX_BUFFER_SIZE` / `SUBALLOCATION_BLOCK_SIZE` | memory sizing |
| `GGML_VK_PREFER_HOST_MEMORY` / `ALLOW_SYSMEM_FALLBACK` / `DISABLE_HOST_VISIBLE_VIDMEM` | host/device memory policy |
| `GGML_VK_OS_MEMORY_USAGE=0` | Windows, discrete GPUs: report the driver's memory budget as free memory (default: capped at total minus the OS counter `GPU Adapter Memory\Dedicated Usage` of the adapter's LUID, which includes the desktop and other processes; D162) |
| `GGML_VK_ENABLE_MEMORY_PRIORITY` (+`_SMALL`, `_LARGE_THRESHOLD_MB`) | memory priority |
| `GGML_VK_TENSOR_ALLREDUCE` / `_BF16` | tensor allreduce |
| `GGML_VK_DEVICE_GROUP_TRACE` / `GGML_VK_INIT_TRACE[_VERBOSE]` | device group / init traces |

## Vulkan - observability

| Var | Purpose |
| --- | --- |
| `GGML_VK_PERF_LOGGER[_CONCURRENT][_FREQUENCY]` | perf logger |
| `GGML_VK_MEMORY_LOGGER` / `GGML_VK_SYNC_LOGGER` / `GGML_VK_COMM_TIMING` | memory/sync/comm timing |
| `GGML_VK_PIPELINE_CREATE_TRACE` / `GGML_VK_PIPELINE_STATS` | pipeline observability |
| `GGML_VK_MATMUL_ROUTE_TRACE` / `GGML_VK_FFN_ROUTE_TRACE` | route tracing |
| `GGML_VK_MM_DISABLE_SPLIT_K` / `GGML_VK_MM_TRACE_SPLIT` | MM split-K |
| `GGML_VK_DEBUG_MARKERS` | debug markers |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | submission batching |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE` | graph optimization toggle |
| `GGML_VK_NODE_DUMP=N` | D165: print the dispatch sequence (fusions, names, shapes, sources) of the N-th graph of each node count above 1000; read with `build_logs/d165-decode/g1_nodes.py` |
| `GGML_VK_FUSION_SKIP=A,B,...` | D170 diagnostics: drop the fusions whose name starts with one of the comma-separated prefixes, as named by the perf logger (`TOPK_MOE`, `MULTI_ADD`, `RMS_NORM`, `SCALE`, `HC_POST`, ...), plus `GDN_STATE_CPY`, `LI_GATHER` and `ADD_RMS` (the add + rms_norm partials). Found the history dependence of Qwen4 prompt logits in `TOPK_MOE` (D170 §2) (default none) |
| `GGML_VK_FUSION_TRACE` | D170 diagnostics: `1` prints every fusion dropped because an output overlaps a source (`vk_fusion_overlap:` with the device, graph size, node and rows); `2` also prints every kept (`vk_fusion_keep:`) or staged (`vk_fusion_stage:`) TOPK_MOE fusion; `3` also prints each overlapping output/source pair with offsets (`vk_fusion_pair:`). `build_logs/d169-ngram/ftrace.py` maps them per request and layer |
| `GGML_VK_TOPK_MOE_STAGE` | D170: when the routing weights of a multi-row MoE router fusion overlap the router logits (the allocator reused their memory), the logits are copied into the argsort tensor first and the fusion is kept. Before, the fusion was dropped, which depended on the allocation: the same prompt took a different mix of fused and unfused routers per request, and Qwen4 logits moved by up to 0.3 nats (D170 §2). Same speed (default on; `0` drops the fusion as before) |
| `GGML_VK_MMVQ_PREC` | D170: an expert mat-vec (MUL_MAT_ID) whose node asks for `GGML_PREC_F32` (qwen4exp, `LLAMA_QWEN4_PREC_F32`) keeps f32 activations instead of MMVQ's q8_1: Qwen4 Q4 decode KLD against an all-f32 path 0.0082 -> 0.0052, same decode speed. MUL_MAT is not affected: the f32 LM head of every model stays on MMVQ (Qwen3.8 decode is 18% slower without it) (default on; `0` ignores the request) |

## Vulkan - host KV cache and MoE experts (D158-D160)

Attention KV in host RAM (D158, `src/llama-kv-cache.cpp`):

| Var | Purpose |
| --- | --- |
| `LLAMA_VK_KV_HOST_LAYERS=N` | keep the last N KV layers in host RAM (default: off; capped at the model's KV layer count, disabled when `LLAMA_KV_DEVICE` is set) |
| `LLAMA_VK_KV_HOST_DIRECT=1` | import that memory into the owning GPU (`VulkanN_Host_Direct`, `VK_EXT_external_memory_host`), so FA and `SET_ROWS` stay on that card with no scheduler copies (default: plain host buffer type) |
| `LLAMA_VK_KV_HOST_POSITION=first` | take the first N KV layers instead of the last |
| `LLAMA_VK_KV_HOST_MODE` | `k`, `v` or `none`: move only K, only V, or nothing (default `kv`) |
| `LLAMA_VK_KV_HOST_INDEXER=1` | also move caches with their own hparams (the QSA indexer) to host; presence check, `=0` counts (default: VRAM) |
| `LLAMA_VK_KV_HOST_MTP=1` | also move the MTP draft cache to host; presence check (default: VRAM) |
| `LLAMA_VK_KV_HOST_AUTO_Q8` | opt-in automatic placement (8 layers, direct) for the Qwen3.8-27B-like models (64 layers, 5120 embd, 16 KV layers) with q8_0 KV at a cache of >= 131072 cells (130K context), when `LLAMA_VK_KV_HOST_LAYERS` is unset; `LLAMA_DISABLE_VK_KV_HOST_AUTO` (presence) clears this and the q4_0 auto path (3 layers) |
| `GGML_VK_KV_HOST_STAGE_MIN=N` | stage host K/V in VRAM for FA calls with at least N query rows (default 16, `0` = never stage) |
| `GGML_VK_KV_HOST_PREFETCH=0` | disable (default on) the transfer-queue prefetch of the next layer's host K/V span, falling back to synchronous staging |
| `GGML_VK_KV_POOL_CACHE=0` | disable the per-layer VRAM cache of 4-cell decode blocks and read host memory in place (default on) |
| `GGML_VK_KV_POOL_CACHE_SLOTS=N` | 4-cell blocks per layer (default 2048; effective `max(N, index list length, update workgroup)`, rounded up to 32) |

MoE experts in host RAM (D159, `src/llama-model-loader.cpp`, `vk_dispatch.inc`, `vk_backend_execution.inc`):

| Var | Purpose |
| --- | --- |
| `LLAMA_VK_EXPERTS_HOST=<regex>` | matching `_exps` tensors of a Vulkan device go to its host-direct buffer (default `$^` = nothing; an invalid regex fails the load; Q3_K/Q6_K need mmap, they are stored padded) |
| `GGML_VK_EXPERT_CACHE_SLOTS=N` | decode-cache experts per tensor, per device: `Vulkan2=192,Vulkan0=128`, a bare number is the default (default 128; effective `min(N, n_experts)`, needs 16..512, otherwise no cache) |
| `GGML_VK_EXPERT_CACHE_WARM=0` | disable (default on) the prefill warm-up that enters the experts of the last ~8 tokens cold |
| `GGML_VK_EXPERT_CACHE_FILL=0` | disable (default on) the fill warm-up: the `slots` experts routed most by the whole ubatch (plus the last 8 tokens) replace the cache at the first tensor of a layer |
| `GGML_VK_EXPERT_PREFETCH=0` | copy each host tensor synchronously into VRAM before its prefill matmul instead of the default transfer-queue ring |
| `GGML_VK_EXPERT_PREFETCH_DEPTH=N` | ring slots, default 3, clamped to 1..8 |
| `GGML_VK_EXPERT_PREFETCH_NEXT=1` | opt-in: also copy the next graph's first tensors; measured neutral/negative with a layer split |

MoE experts on disk (D159/D160, `vk_disk.inc`):

| Var | Purpose |
| --- | --- |
| `LLAMA_VK_EXPERTS_DISK=<regex>` | matching `_exps` tensors stay in the model file and are read on demand (default `$^`; needs a discrete GPU with `VK_AMD_device_coherent_memory`, which is only enabled when this variable is set) |
| `GGML_VK_EXPERTS_DISK_UNBUFFERED=1` | bypass the OS file cache (default off; Windows `FILE_FLAG_NO_BUFFERING`, 4 KiB-aligned bounce reads) |
| `GGML_VK_EXPERTS_DISK_PARTIAL=0` | disable partial prefill reads (default on: only the experts not already in the layer's decode cache are read) |
| `GGML_VK_EXPERTS_DISK_THREADS=N` | read threads for one decode request (default 4, clamped 1..64; `1` reads in the requesting thread) |
| `GGML_VK_EXPERTS_DISK_PIECE=N` | read piece in KiB (default 4096, clamped 4..1048576) |
| `GGML_VK_EXPERTS_DISK_DQD=N` | decode reads in flight per thread (default 4, clamped 1..64) |
| `GGML_VK_EXPERTS_DISK_QD=N` | prefill reads in flight (default 8, clamped 1..64) |
| `GGML_VK_EXPERTS_DISK_SPIN=N` | GPU polls per wait (default 1000000, clamped 1000..100000000); a timeout aborts and names this variable |
| `GGML_VK_EXPERTS_DISK_RING=N` | pinned prefill ring slots (default 2, clamped 1..8) |
| `GGML_VK_EXPERTS_DISK_STATS` | presence: decode statistics every 1024 layer calls, prefill every 48 tensors, and totals at exit |

Reporting:

| Var | Purpose |
| --- | --- |
| `GGML_VK_MEM_REPORT=<MiB>` | log backend allocations of at least 64 MiB and a per-tag device table each time the device-local total grows by that step (`<= 1` means 256 MiB); the same counters back the memory breakdown's `backend` and `peak` columns |

Out-of-memory test hooks (V174; off unless set):

| Var | Purpose |
| --- | --- |
| `GGML_VK_PREALLOC_FAIL_MIB=<n>` | a lazy scratch buffer (`prealloc_*`) above n MiB fails as out of device memory |
| `GGML_VK_ALLOC_FAIL_MIB=<n>` | a ggml device buffer (weights, KV, compute buffers) of n MiB or more fails to allocate, as when the VRAM is full |
| `GGML_VK_DISK_STAGE_FAIL=1` | the disk tier's decode staging buffer fails to allocate (out of device memory) |
| `GGML_VK_ALLOC_FAIL_FILE=<path>` | the two hooks above fail only while this file exists, so a running server can be failed and recovered (`build_logs/nail-report/repro.py` items `failon` / `failoff`) |
| `GGML_VK_HOST_PIN_FAIL=1` | the shared host buffer type (the scheduler's host compute buffer, the output buffer) gets no pinned memory, as when the import fails and only the BAR window is left; it falls back to plain RAM (V174 fix 7) |

## ROCm/HIP - host KV cache and MoE experts (R173)

The ROCm build reads the Vulkan names above for the placement, and backend-neutral aliases
(`LLAMA_KV_HOST_*`, `LLAMA_EXPERTS_HOST`, `LLAMA_EXPERTS_DISK`; the `LLAMA_VK_*` name wins when both are set).
The memory lands in `ROCm<N>_Host_Direct`. The kernels' own switches:

| Var | Purpose |
| --- | --- |
| `GGML_CUDA_KV_POOL_CACHE=0` | disable (default on) the per-layer VRAM cache of 4-cell decode blocks of host KV (P2c) and read host memory in place |
| `GGML_CUDA_KV_POOL_CACHE_SLOTS=N` | 4-cell blocks per layer (default 2048). On Windows the HIP runtime keeps freed VRAM in its resource cache, so this cache needs ~0.5 GiB free after load; `serve.ps1` / `serve.sh` plan one ROCm card with 60 expert slots instead of 64 for it (R173 section 3l) |
| `GGML_CUDA_KV_POOL_CACHE_ROWS=N` | R181: batches of up to N rows (default 8) over KV in RAM go through that cache row by row, and from 512 cells on also at contexts too short for the sparse attention path; `0` = one row and long contexts only |
| `GGML_CUDA_KV_PREFETCH=0` | disable (default on) the copy of the next attention layer's host K/V span into VRAM on a second stream during prompts; graphs that stream experts from RAM or disk copy in line anyway |
| `GGML_CUDA_KV_STREAM=0` | R220: a batch of up to 128 tokens over f8 KV in RAM waits for whole layers of it again. Default on: 16 MiB pieces through a ring, 733 -> 605 ms for 49 tokens behind 256K of Qwen3.8 |
| `GGML_CUDA_KV_PACK=N` | R221: threads (default 2) that pack the f8 KV in RAM without loss for the checks of drafts, next to the groups of R216; a check behind 256K takes 505 instead of 602 ms. Up to 6.9 GiB of RAM at 262K. `0` = off |
| `GGML_CUDA_KV_PACK_CHECK=1` | R221, for tests: the card compares every unpacked byte with the KV in RAM and the server stops at a difference |
| `GGML_CUDA_KV_GROUPS_THREADS` / `_MAKERS` / `_TAU` / `_STATS=N` | R215, R216: threads that compute the exact cells (default: cores - 1, at most 7); threads that make the groups while a prompt is read (2); the threshold of an exact cell (0.0002); a line with the times every N batches |
| `GGML_CUDA_HOST_STAGE_MIN_TOKENS=N` | batch size from which a node reading host memory runs on a VRAM copy (default 128, for attention over the whole KV any size since R213, `0` = never, disk tensors always) |
| `GGML_CUDA_EXPERT_CACHE_SLOTS=N` | decode-cache experts per host or disk tensor: a bare number is the default (default 128), `ROCm1=96` sets one device, entries of another backend are ignored, `0` turns the cache off. Unset, the value of `GGML_VK_EXPERT_CACHE_SLOTS` is used, so the plans' setting reaches both builds |
| `GGML_CUDA_EXPERT_CACHE_GROUP=0` | one decode-cache state per expert tensor, its nodes run unfused; default on: the gate, up and down tensors of a layer share one state and one step per token, and the matmul fusions apply to them as in VRAM (R173 section 3o) |
| `GGML_CUDA_EXPERT_CACHE_WARM=0` | disable (default on) the warm-up of the decode cache from a large-batch expert node's VRAM copy |
| `GGML_CUDA_EXPERT_GATHER=0` | copy whole host expert tensors for small batches instead of gathering the routed experts (default on; disk tensors always gather) |
| `GGML_CUDA_KV_STAGE_REUSE=0` | copy the host K/V span for every flash attention node; default on: the attention slices of one layer (ubatch above `LLAMA_QSA_CHUNK`) share one VRAM copy (R173 section 3s) |
| `GGML_CUDA_EXPERT_PREFETCH=0` | disable (default on) the copy of the next host expert tensors on a second stream while the current node computes |
| `GGML_CUDA_EXPERT_PREFETCH_DEPTH=N` | VRAM slots of that prefetch, each the size of the largest expert tensor (default 3, next to an expert arena 4 for batches above 4096 tokens (R196), clamped to 2..8; a card short of VRAM keeps fewer, at least two). `serve.ps1` sets 3 for NemoChonk unless it is set outside (R247; before, it always won) |
| `GGML_CUDA_DISK_PIPELINE=0` | read a whole disk-tier tensor first and copy it to VRAM after; default on: pieces are read on a stream of their own while the previous piece is copied (R177: NemoChonk prompt 1049 -> 1518 t/s) |
| `GGML_CUDA_DISK_MMAP=0` | read the disk tier with ReadFile instead of copying from a mapped view of the GGUF (default on, Windows). One file handle serves one read at a time, whatever the number of threads or cards (R177) |
| `GGML_CUDA_DISK_THREADS=N` | threads per whole-tensor read of the disk tier (default 4, 1..16) |
| `GGML_CUDA_DISK_RING=N` | R240: whole expert tensors of the disk tier pass a ring of 4 x N MiB that stays in the L3 of the CPU, instead of a staging buffer as large as a tensor. Default 4, only when two cards read experts from the file; a value given here holds for one card as well (`serve.ps1` sets 4 for NemoChonk on one card, R246: +2-3%); 0 = the staging buffer (NemoChonk behind 55K tokens: 2606 -> 3030 t/s) |
| `LLAMA_EXPERTS_EARLY=0` | R240: NemoChonk computes the routed experts of a layer behind its mixer, as before; default on for batches of up to 32 tokens: in front of it, so that the CPU computes missing experts while the card runs the mixer (writing +5% on two cards, +11% on one, same bits) |
| `LLAMA_EXPERTS_EARLY_PROMPT=0` | R244: in prompt batches of 33 to 8191 tokens NemoChonk computes the routed experts of a layer behind its mixer again; default on: in front of it, so that link and CPU bring the missing experts while the card computes the mixer (reading 7 to 23% faster on one card, 8 to 15% on two, same bits). Layers with all experts in VRAM keep the old order |
| `GGML_CUDA_EXPERT_PREFETCH_EARLY=0` | R248, default on: with experts computed on the CPU (NemoChonk) a full prompt batch also fills the prefetch ring when its graph begins, and takes from VRAM what the caches hold. 3 to 4% on prompts of 9K to 20K tokens, same bits. It was off from R196 to R247 |
| `GGML_CUDA_PROMPT_HALF=0` | R249: in prompt batches above 256 tokens the kernels in front of the q8_0 matrices of NemoChonk write f32 again; default on: f16, if these matrices are the only readers. Same bits, one card reads 6 to 9% faster behind 30K to 65K tokens, two cards 2 to 3% |
| `LLAMA_STREAMS_EARLY_PROMPT=0` | R246: in prompts of NemoChonk mix the residual streams behind the mixer again and compute the experts of batches from 8192 tokens on behind it; default on: write, mix and both reads of the streams are one step, and the compute buffer of 16384 tokens is 552 MiB smaller. Same bits |
| `LLAMA_PROMPT_PART=N` | R247: a prompt batch of NemoChonk above N tokens goes through each layer in parts of about N, and its experts cross the link once for all parts. Unset: 8192 where `-ub` is above 16384 (`serve.ps1` on one card: 32768, reading +10 to 26%), else no parts. 0 = never; `-ub 32768` then needs buffers for the whole batch. Same bits for the same batch. Needs flash attention and one sequence per batch |
| `LLAMA_GDP_APART=0` | R242: in prompts of NemoChonk join q, k and v of linear attention for their convolution again, instead of one step for each. Same bits, slower, 480 MiB more compute buffer at 16384 tokens |
| `GGML_CUDA_GDN_PROMPT=0` | R245: the delta net of linear attention (Qwen, NemoChonk) runs prompts with the kernel that has a wave per column again. Same bits, slower. Replaces `GGML_CUDA_GDN_LANES` of R172, which is gone |
| `GGML_CUDA_GDN_VERIFY=1` | diagnostic: every delta net of a prompt runs with both kernels, and the log counts the values that differ in a bit (R172, R245). Slow |
| `GGML_CUDA_EXPERT_PREFETCH_WRAP=0` | do not prefetch the first expert tensors of the graph again behind its last one; default on: the next ubatch of a prompt starts with them in VRAM (ubatches of a multiple of 256 tokens, R177) |
| `GGML_CUDA_EXPERT_SELECT=N` | R179, default 4096, 0 = off: a prompt batch of up to N tokens waits for the routing of a layer and copies only the experts it needs and the caches do not hold; larger ones copy ahead of the routing. R196: from 1024 tokens on also those of a size in which the routing asked for four fifths of the experts that were not cached |
| `GGML_CUDA_EXPERT_RESIDENT=0` | R196: a batch that copies its experts ahead of the routing takes whole tensors; default on: experts that the caches hold when the graph begins come from VRAM. Same bits. For NemoChonk since R248 |
| `GGML_CUDA_MOE_PROMPT=0` / `GGML_CUDA_HC_PROMPT=0` / `GGML_CUDA_DENSE_PROMPT=0` | R196, RDNA4: turn off the kernels with f16 activations for prompt batches above 32 tokens: the experts (R241: those of NemoChonk as well; without them its batches of 16384 tokens, or the parts of a longer one, need 2 GiB more, so also set `-ub 8192`), the hyper-connections, and the shared expert with the gated outputs of linear and full attention and the norms of q and k. Since R197 `DENSE_PROMPT` also covers single matrices, where hipBLAS was used before, and q8_0 from 257 tokens on. Since R223 also iq3_s and iq3_xxs, q8_0 matrices of up to 64 rows from 33 tokens on, the whole feed-forward with f16 between its matrices (`DENSE_PROMPT_FFN` in `GGML_CUDA_FUSION_SKIP`) and a product with the sum behind it (`DENSE_PROMPT_ADD`). Not the same bits as the general kernels, but closer to f32 (KLD 0.0095 against 0.0212 with all three off) |
| `GGML_CUDA_EXPERT_ARENA=ROCm0=N,ROCm1=N` | R177; set by `serve.ps1` for NemoChonk and for Qwen4 on one ROCm card (R180): one permanent VRAM block of N MiB per device for everything the prompt and decode need in turn. The prompt borrows its compute buffer, the prefetch ring and its scratch memory from the top; the decode expert caches own the rows below, and all of it during decode, so the cache size follows from N instead of `GGML_CUDA_EXPERT_CACHE_SLOTS`. Nothing is freed between the phases (HIP on Windows keeps freed VRAM). Keep the card under its WDDM budget (15421 MiB on 16 GB): past it prompts run 2-10x slower. Unset = off: caches and buffers of their own. `serve.ps1 nemochonk` computes N |
| `GGML_CUDA_EXPERT_POOL=0` | R198: next to an arena every expert layer gets the same number of slots of its own, as before. Default on: layers with experts of about the same size share their slots, LRU over all of them (RAM experts only; NemoChonk and plans with experts on disk keep the rows). Same bits |
| `GGML_TRACE_CUDA_DISK=1` | diagnostics: begin and end of every disk-tier piece read, per device |
| `GGML_CUDA_EXPERT_CACHE_CHECK=N` | diagnostics (synchronizes): before every Nth graph of a device, a checksum of every filled expert cache slot against the weights in RAM or in the file (R177) |
| `GGML_CUDA_PREFETCH_CHECK=1` | diagnostics: a checksum per 4 KiB of every streamed disk tensor in its VRAM slot against the file; a wrong block is looked up among the pieces that share its staging memory, which tells a stale copy from damaged bytes (R177) |
| `GGML_CUDA_EXPERT_CACHE_STATS=N` | diagnostics: hit and miss counts every N cache steps, one step per layer with grouped caches and one per tensor without, and the time of a step without a miss and per miss (synchronizes; run with `GGML_HIP_DISABLE_GRAPHS=1`) |
| `GGML_CUDA_EXPERT_CPU=0` | R185, NemoChonk on ROCm: experts that are not in VRAM are fetched before the card computes them, as before; default on (needs AVX2 and FMA): the CPU computes them, same bits, and they are copied to the cache in the background |
| `GGML_CUDA_EXPERT_CPU_THREADS=N` | CPU threads for that (default 6, at most half of the logical processors) |
| `GGML_CUDA_EXPERT_CPU_ADMIT=0` | R210, NemoChonk on ROCm: every missing expert is copied into the cache, as before; default on: only one that was used later than the expert it would replace. Same bits, a third of the copies |
| `GGML_CUDA_EXPERT_CPU_STATS=N` | diagnostics: a line every N requests: experts, time per expert, background copies. For short prompts a line every N layers of a card: cached and missing experts, who took them, time (R195) |
| `GGML_CUDA_EXPERT_CPU_PROMPT=0` | R195, NemoChonk on ROCm: prompts of 17 to some thousand tokens fetch every missing expert over PCIe, as before; default on: the CPU computes those that few tokens need, same bits. With `0` also set `LLAMA_EXPERT_ARENA_SMALL_BATCH=256`, the default that belonged to it. `2`: everything over the link in the new path (diagnostics) |
| `GGML_CUDA_EXPERT_CPU_PROMPT_THREADS=N` | CPU threads for that (default 8, at most half of the logical processors unless set; 12 and 16 were slower on a 5800X3D) |
| `GGML_CUDA_HC_STREAMS_FUSE=0` / `GGML_CUDA_GDP_FUSE=0` / `GGML_CUDA_MULTI_CPY_FUSE=0` | R189: turn off the merges of small operations in decode graphs (R242, R246: the streams and the output of the linear attention in prompts too): the residual streams of NemoChonk, the operations around its linear attention, neighbouring small copies (also Qwen4 with MTP). Same bits either way; together they make NemoChonk 7-10% faster |
| `GGML_CUDA_CONV_PROMPT_FUSE=0` / `GGML_CUDA_MOE_PROMPT_SUM=0` | R194: turn off two merges in prompt graphs of Qwen4: the convolution of linear attention without a transposed copy of the batch, and the weighted sum of the experts in one pass. Same bits either way; together 11% faster at 8192 tokens per batch |
| `GGML_CUDA_LATENT_MOE=0` | R185: the MoE of NemoChonk in about 18 launches with the general kernels instead of four of its own; also turns the CPU experts off |
| `GGML_CUDA_EXPERT_FEED=0` | R184: experts of the disk tier that the decode cache misses are copied by host functions on the stream, as before; default on: CPU threads copy them in pieces while the fill kernel already waits on the card (NemoChonk writes 20-25% faster, same texts) |
| `GGML_CUDA_EXPERT_FEED_THREADS=N` | CPU threads of that copy (default 2; 3 and 5 were no faster) |
| `GGML_CUDA_EXPERT_TRACE=FILE` | diagnostics (synchronizes): the experts of every decode cache step, for simulations of cache policies (R184) |
| `GGML_CUDA_MM_SLICE_ROWS=N` | dense matmuls of 9..64 columns (ngram verify batches) whose weight has at most N rows run on the decode kernels, 8 columns per channel of one MMVQ/MMVF call, instead of MMQ with one block per 128-row tile or hipBLAS (default 384, `0` = off; R173 section 3r) |
| `GGML_CUDA_MM_SLICE_COLS=N` | largest batch for `GGML_CUDA_MM_SLICE_ROWS` (default 64) |
| `GGML_CUDA_TOP_K_BLOCKS=0` | R199: TOP_K with k <= 64 over rows of 16K to 512K columns goes back to the radix select, ten launches. Default on: the maxima of blocks of 128 columns first, then one workgroup per row that searches the k best blocks; 248320 columns 18-22 us instead of 65-85, the same set |
| `GGML_CUDA_MOE_DECODE=0` / `GGML_CUDA_HC_ROWS=0` / `GGML_CUDA_GDN_ROWS=0` | R199, RDNA4, batches of up to 8 tokens: turn off the two-launch feed-forward of a MoE layer with a gated shared expert, the fused hyper-connections for more than one row, and the fused parts around a gated delta net (`2`: only the gather of the convolution history stays apart). Fusion names: `MOE_DECODE`, `HC_SPLIT`, `GDN_ROWS_CONV`, `GDN_ROWS_GATES`, `GDN_ROWS_OUT`; `CONV` and `OUT` give the bits of the nodes, the others round differently. Compile-time: `GGML_CUDA_NO_PERMLANE` sends lane exchanges through the LDS hardware again |
| `GGML_CUDA_ROWS_VERIFY=N` | R199, diagnostics, with `GGML_HIP_DISABLE_GRAPHS=1`: these kernels write to a scratch buffer, the nodes run as before and both results are compared; totals every N evaluations. `1` also names results that are off by more than 0.1% |
| `GGML_HIP_SUBMIT_EVENT=0` | R200: launches are sent to the card with `hipStreamQuery` again. Default: with the record of an event, since a query makes the thread of HIP wait for the end of all work before it encodes the next (0.15-0.25 ms of idle card) |
| `GGML_HIP_GRAPH_REPLAY=N` | R200: captured graphs that are a plain chain of up to N kernels (default 2048) are launched kernel by kernel, in submissions of 40, then 100 kernels. `0`: always `hipGraphLaunch` |
| `GGML_CUDA_MEMORY_SYNC=0` | R200: the end of a graph and its results of up to 32 KB come from HIP again instead of coherent memory. Turns the gate off too |
| `GGML_CUDA_SHARE_STREAM=0` | R200: the MTP context gets its own queue on the card again. Default: it uses the queue of the target |
| `GGML_CUDA_GATE=0` | R200: a draft step of MTP is launched when its token is known. Default: while the step before still runs, behind a kernel that waits for the host |
| `GGML_CUDA_COPY_KERNEL=0` | R200: copies inside a card of up to 1 MB go through HIP again. Such a copy inside a graph prevents its replay |
| `GGML_TRACE_CUDA_TIMELINE=1` / `2` | diagnostics (D149): one line per graph with the times of its launch on the host and of its run on the card. `2` (R200): only stamp kernels, no HIP events, which cost up to 0.1 ms per graph |
| `GGML_R172_NODE_STAMPS=1` | diagnostics: GPU time per node of the captured decode graphs. `2` (R199): a stamp waits for the node before it, so a slot holds the whole time of its node, at about 1 us per stamp |
| `GGML_CUDA_TOP_K_ROW_LONG_MIN_ROWS=N` | R176: TOP_K with k >= 256 over rows longer than the bit search takes (16384) runs as the one-launch radix select per row when there are at least N rows (the QSA indexer prompt slices; Vulkan's rule). Its histogram adds one count per run of keys in the same bin and its gather writes each thread's columns after one block scan, so the same set comes out in another order (TOP_K is unordered; the QSA mask is the same). RX 9070 XT, k 512: 24576 x 1024 474 us (1247 with the ten launches), 65856 x 128 158 (288), 117760 x 128 265 (639); a 1024-token prompt at 262K of KV 460.6 -> 444.0 ms (default 64; `0` keeps the ten launches) |
| `GGML_CUDA_LI_TILE_TOKENS=8\|16\|32` | R176: tokens per block of the lightning indexer's tile kernel (4 heads, the Qwen4 prompt slices). Each block reads its 64 keys once per token tile, so 8 tokens re-read the f32 keys 16 times per 128-token slice. 65344 keys x 128 tokens: 1068 / 972 / 902 us; 24576 x 1024: 3182 / 2898 / 2684 us. Every score is summed in the same order: no output bit changes (default 32; smaller batches take the largest tile they fill) |
| `GGML_CUDA_LI_PROMPT=0` | R243, RDNA4: the scores of the indexer in prompts of NemoChonk and, since R250, of Qwen4 (4 heads, q8_0 keys; Qwen4 above 32 tokens per batch, 14 to 19% slower behind 385K tokens without it) with the tile kernel again, instead of the one with f16 matrix units. Other last digits, 7% slower behind 55K tokens on two cards, 10% behind 94K |

## ROCm/HIP - observability

`GGML_TRACE_*`: CUDA graph state/timing/alloc/diff, node timing, pool,
WDDM budget, host stage, mul-mat route, MMQ/MMVQ path+timing+resources,
FATTN path/launch config/selected/alloc size, GDN path+timing, GLU fill/timing,
mul-mat-id route, CUBLAS Q3K route/split/src1-reuse, async cross-device stage.
These are diagnostic-only and have no effect on results.

## Server-side (llama-server / common)

| Var | Purpose |
| --- | --- |
| `LLAMA_CACHE` | server cache directory |
| `LLAMA_SERVER_TOOL_CALL_THINKING_GUARD` | D038, **off by default since R226**: `1` renders requests with tools without thinking unless the client names `enable_thinking` |
| `LLAMA_SERVER_KEEP_TOKENS` | R229, default on: where a cached prompt and a new one hold the same text in other tokens, the cached tokens stay, so an answer is not read again because the tokenizer cuts it in another way than the model wrote it. Not for prompts of token ids, `cache_prompt: false` and `n > 1`. `0`: compare by token ids only |
| `LLAMA_SERVER_PLAIN_INPUT` | R232, default on: what a client sends in a chat (messages, files that a tool read, arguments, tool definitions) stays text where it spells a special token such as `<\|im_end\|>`. Not for requests with an image or audio. `0`: it becomes the token, as before |
| `LLAMA_SERVER_TOKEN_CACHE` | R178, default on: a chat request repeats the whole conversation, so the server keeps the tokens of the pieces between messages (cut at a special token of the template, BPE vocabularies, prompts from 16 KiB, 64 MiB of pieces) and tokenizes only the new ones: 612 -> 12 ms per request at 470K tokens. `0` off; `verify` also tokenizes the whole text and logs whether the tokens are the same |
| `LLAMA_STATE_PARK` | R183, default on: a chat that leaves the slot stays in the KV cache, and only the blocks of 1024 rows that another request overwrites are copied to RAM (one slot, no SWA, flash attention): 1281 -> 49 ms per switch at 431K tokens. `0` copies the whole state |
| `LLAMA_STATE_PARK_VERIFY` | R183, off: `1` keeps a copy of every parked state and compares all bytes when it is parked, before it returns and after; differences go to the log with their number of bytes and bits (one bit: bad RAM). Slow and takes the size of the state in RAM |
| `LLAMA_STATE_COPY_THREADS` | R183, 4: threads per ROCm device that move sequence states through 4 MiB pinned pieces. `0` makes one copy call per tensor range |
| `LLAMA_QWEN4_BF16_CAST` | D170, qwen4exp: the BF16 weights (PLE key/value of layer 1, the indexer q/k) are cast to f16 before a matmul of more than 8 rows. Uncast, the batched matmul of a BF16 weight rounds the f32 activations to bf16 (1.3e-3 on the layer-1 PLE value); the mat-vec keeps f32. Qwen4 Q4 prefill against the all-f32 path, with f32 accumulators: KLD 0.0115 -> 0.0091. Needs the Vulkan CPY bf16 -> f32 (D170): without it the cast ran on the CPU and 64K prompts read at 2587 instead of 4750 t/s (default `f16`; `f32` casts to f32; `0` off) |
| `LLAMA_QWEN4_PREC_F32` | D170, qwen4exp: mark the matmuls of the graph for f32 precision. MUL_MAT_ID: `op_params[0]` (f32 accumulators, and f32 activations instead of MMVQ, `GGML_VK_MMVQ_PREC`); MUL_MAT: the accumulator hint `op_params[1]` (`GGML_VK_MM_F32ACC`). Only Vulkan reads either (HIP picks MUL_MAT routes by `op_params[0]`, which stays untouched). Qwen4 Q4 against an all-f32 path: prefill KLD 0.0186 -> 0.0099 together with the BF16 cast, decode 0.0082 -> 0.0052; 64K prompt reading -0.7%, decode the same (default on; `0` off) |
| `LLAMA_QWEN4_HC_SPLIT_SCALE` | qwen4exp: apply the hc 1/hc scale per branch (to lo, and to inject right before its sigmoid) so backends can fuse it (D165 G1, default on; elementwise the same values); `0` = one scale on the combined down/inject rows (D147 form) |
| `LLAMA_OUTPUT_F32ACC` | D167, default on: the output layer's MUL_MAT asks for `GGML_PREC_F32`. On Vulkan a multi-row head (perplexity, embeddings, ngram-mod verify) ran as a coopmat matmul with f16 accumulators; Qwen3.8 KLD against upstream 0.0023 -> 0.0010, top-1 97.4% -> 98.8%, the same kernel time. One-row logits (server prompts, decode) are not affected; `0` restores the default precision |
| `LLAMA_LOGITS_TOPK` | D165 H5, R183, default on: when every active slot's sampler chain starts with top-k (nothing active before it except a logit bias <= 0) and has no `n_probs`, the server reads back only the top-k logits per row instead of the whole vocabulary; same text, MTP decode +2-3% (Qwen4) and +7.6% (Qwen3.8 n3). With a grammar, tools or a reasoning budget the full row stays on the device and is fetched only when a token is rejected or forced. `2` reads the full logits in those cases (the rule before R183), `0` always |
| `LLAMA_TOPK_RESERVE` | R176, R183, on by default: the schedulers are reserved with the `LLAMA_LOGITS_TOPK` tail of the graphs from the load on (k rounded up to a power of two, at least 64) and reserved again only when a larger k is asked for. Without it the reserve at load had no tail, and every prompt ubatch of a request without `n_probs` was planned afresh: a 90K chat prompt on ROCm 31.1 s instead of 21.7 (Vulkan the same), and a 475K fill spilled past the card. `0`: the old reserve |
| `LLAMA_MTP_DEVICE_HANDOFF` | MTP draft/target device handoff; `0` also avoids the E349 row-contiguity abort at ~+15.8% long-prompt cost |
| `LLAMA_MTP_CTX_UBATCH` | physical micro-batch for the MTP draft context; HIP defaults to at most `256` so sparse-history activation cannot allocate a second target-sized PP buffer late in a long prompt; Vulkan uses the target ubatch (one card, `-ub 4096`: a ~1 GB draft PP buffer, D164) |
| `LLAMA_MTP_RS_SEQ_MAX` | MTP reject-sample sequence cap |
| `LLAMA_VK_MTP_KV_LAST_F16` | keep the last N target KV layers in f16 under MTP + f8/q8 KV; Vulkan defaults to `8` (`12` for f8 at ctx >= 98K), except with host KV (`LLAMA_VK_KV_HOST_LAYERS` > 0, D161: no automatic tail) and for qwen4exp (D165 M1: the KV cache drops the automatic tail, marked by `LLAMA_VK_MTP_KV_TAIL_AUTO`), while HIP/ROCm keeps E348's opt-in policy (unset = no tail); explicit `0` disables it everywhere and an explicit N adds it under host KV too |
| `LLAMA_SPEC_PREFILL_SPARSE_CHUNK/STRIDE/WINDOW` | sparse spec-prefill tuning; the `STRIDE=32768`/`CHUNK=4096` capture policy is a **HIP default only** (W30 rejected the Vulkan equivalents as unstable/no-gain). Off for qwen4exp and nemochonk |
| `LLAMA_SPEC_PREFILL_TAIL_ALIGN` | D148, R184: `1` starts the prompt tail that the MTP head reads in full at a target ubatch boundary, counted from the first token the request reads, instead of 256 tokens before the end. Default on for qwen4exp and nemochonk |
| `LLAMA_MTP_DRAFT_COST=STEP,TOKEN` | R184: end an MTP draft where the next token stops paying. STEP is the cost of one draft step, TOKEN that of one more token to verify, both in passes of one token; the confidence of the head becomes a chance through a measured table. Default `0.20,0.32` for nemochonk without `--spec-draft-p-min`, off for other models; `0` = off |
| `LLAMA_SPEC_KV_GROUPS=N` | R216, off by default, set by `serve.ps1` for Qwen3.8 with MTP on one ROCm card: the model writes drafts of up to N tokens on groups of KV cells, the full KV in RAM checks them. Needs `LLAMA_VK_KV_HOST_LAYERS` for all layers, f8 KV, one sequence. `0` turns it off in `serve.ps1` too. R218: with `ngram-v2` in `--spec-type` as well, copies of earlier text are drafts of up to N tokens too; `serve.ps1` takes 48, or 32 where that does not fit |
| `LLAMA_SPEC_KV_GROUPS_MIN` / `_FIXED=1` / `_LOG=1` | R216: from how many tokens on (default 24576); always drafts of N tokens instead of the length with the best expected speed; one line per draft and per check |
| `LLAMA_SPEC_BESIDE` | R228, default on where drafts on groups run: a second context writes the next draft while the last one is checked. `0`: draft and check take turns. Needs `LLAMA_TG_DROP_PP_SCHED=0`, which `serve.ps1` sets |
| `LLAMA_SHARED_DRAWS` | R225, default on: a sampled token depends on the seed, its position and the logits alone, and MTP drafts (also those on groups) are drawn with the same random numbers and the same sampler chain as the check. The text follows the same distribution as before; with a fixed seed it is another text than before R225 and than upstream. `0`: the old sampler, and drafts of the most probable tokens. Backend sampling, mirostat and adaptive-p keep their own numbers |
| `LLAMA_MTP_DRAFT_TRACE=FILE` | diagnostics: the confidences of every draft and how many tokens were accepted (R184) |
| `LLAMA_MTP_KV_ONLY_PROCESS` | build only the draft cache writes for MTP catch-up batches that request no outputs, skipping the attention body, FFN, norms and LM head (qwen35: K/V; qwen4exp: K/V plus the QSA indexer keys and key pool). **Default on for every backend** since D165 M6 step 2 (E315 validated it on ROCm; on Vulkan the greedy texts and acceptance are identical, decode +1.5% Qwen4, +4-6% Qwen3.8); `0` restores the full graph |
| `LLAMA_MTP_PREALLOC_DEVICE_STAGING` | preallocate the MTP staging buffer; HIP default `1`, other backends `0` |
| `LLAMA_MTP_ASYNC_DEVICE_HANDOFF` | cross-context handoff without draining the target scheduler; HIP default `1`, other backends `0` |
| `LLAMA_SPEC_TOKEN_TRACE` / `LLAMA_SPEC_VERIFY_TIMING` | speculative decode traces |
| `LLAMA_SPEC_STEP_LOG=<file>` | D169, off by default: the server appends one CSV line per generation step of a slot (drafter, draft length before and after the cap, accepted, emitted, restore, and the draft / state checkpoint / restore / step times in ms); `build_logs/d169-ngram/steps.py` summarizes it |
| `LLAMA_TG_SCHED_MAX_SEQ_TOKENS` / `LLAMA_TG_DROP_PP_SCHED` | widest batch that runs on the decode (TG) scheduler (default 16 with an MTP layer, else 1) and whether the prompt (PP) scheduler is freed during decode (default on with `-np 1`; off for the MTP head of NemoChonk, R238). D169: with the defaults every ngram-mod verify (65 rows) re-reserves the PP scheduler, about 70 ms; `LLAMA_TG_SCHED_MAX_SEQ_TOKENS=65` keeps it on the TG scheduler (Qwen4 ngram-mod edits +6...17%). `--spec-type ngram-v2` without MTP sets it to its n_max + 1 (64) unless given; next to MTP (D169 v2.4) a qwen4exp target whose rollback was raised for the long drafts takes n_rs_seq + 1 (64) by itself, and its MTP context the limit of the target. Before D170 the Qwen4 prompt logits depended on this limit (D169 section 7); since D170 plain decode writes the same text with 64 and the default. V174: the one-card MoE plan of `serve.ps1` / `serve.sh` sets `LLAMA_TG_DROP_PP_SCHED=0` on Vulkan (the freed buffer was allocated again on every agent turn and could fail mid-session; kept, the peak is the same and a 400-token turn starts 0.12 s sooner) |
| `LLAMA_NGRAM_V2_REPLAY` | D169 v2.2: `--spec-type ngram-v2` asks the context for a rollback as deep as its drafts (`llama_context_params.n_rs_seq_replay` = n_max, 63). qwen4exp then drops rejected draft tokens on the device (replay, D148) instead of saving and restoring its recurrent state on the host for every draft: Qwen4 Q4 edits 242 -> 280 t/s, ru_edit 110 -> 136, RS buffer 71 -> 237 MiB. v2.4: next to MTP too, so Qwen4 verifies drafts of up to 63 tokens there (S1 edits 217 -> 384 t/s against 191 with MTP alone). D169 section 14: qwen35 (the dense Qwen3.8) has the same path since 2026-12-15, so it drafts up to 63 tokens next to MTP too (S1 edits 146 -> 192 t/s alone, 110 -> 259 with MTP, same PPL digits). Archs still without one (qwen35moe) ignore it: the host checkpoint without MTP, drafts capped at the MTP depth next to it. `0`: the host checkpoint on the archs that have the path. Asked for with `-np 1` only: with a second busy slot a long verify is split across ubatches and the bounded rollback cannot drop all of it (D169 section 13), so more slots keep the host checkpoint |
| `LLAMA_NGRAM_V2_REANCHOR` | D169 v2.3, on by default: after a `--spec-type ngram-v2` draft is rejected at a token copied from the prompt (a fixed typo, a renamed identifier), for the next 48 tokens the drafter looks for its last 2 tokens within 16 prompt tokens after the rejected one and drafts 31 tokens from there, instead of waiting for 12 new tokens to match again. Qwen4 Q4 S1: ru_edit 192 -> 275 t/s next to MTP, 142 -> 256 alone; edits 407 -> 448 next to MTP, 338 -> 391 alone; prose and texts unchanged up to near-tie splits. No device memory. `0` off |
| `LLAMA_NGRAM_V2_TRACE` | D169 section 13: `1` prints one line per server run with how often re-anchoring was armed by a rejected draft, how often it ran, how often it drafted, and how often the ordinary match found nothing without it being armed. Used to tell a drafter regression from a flipped near tie in the answer |
| `LLAMA_NGRAM_V2_SHORT_MIN=P` | R236, R250: least chance that a token of a short draft (`--spec-ngram-v2-n-short`) and all before it are right; default 0.05, for a dense model, where a second token costs 5% of a pass. `serve.ps1 q6` sets 0.25 on two cards |
| `LLAMA_RS_SEQ_REPLAY=N` | D169 v2.2, test knob: the replay rollback depth N for any caller (qwen4exp and, since D169 section 14, qwen35; unless `LLAMA_RS_REPLAY=0`), e.g. llama-perplexity, to measure the numerics of the replay path (identical to the plain path: Qwen4 at ub 64 and ub 1, Qwen3.8 at ub 1024) |
| `LLAMA_VK_NGRAM_VERIFY_WARMUP` | D169 v2.2: with ngram-v2 on Vulkan the server decodes one batch of the verify width (64) at start, 0.17 s (Qwen4 next to MTP 0.09 s, v2.4; there only when the drafts are longer than the MTP depth, the MTP warm-up keeps its own widths). Without it the first verify of a Qwen3.8 server took 1.4 s instead of 0.19 s. `0` off |
| `LLAMA_TG_GRAPH_SLOTS` / `LLAMA_TG_GRAPH_SLOTS_TARGET` | D148: parked decode (TG) graphs, each with its own scheduler, so a width switch reuses a graph instead of rebuilding and re-splitting it. Default 3 for the qwen4exp MTP context, 0 for targets; D169 v2.4: 2 for a target whose rollback was raised for long ngram-v2 drafts (qwen4exp). R184, nemochonk: 3 for the MTP context, one per draft width (`--spec-draft-n-max` + 1, up to 8) for the target. A switch between the 64-row verify and the decode width cost 5-7 ms on Qwen4 on each side of a draft (MTP step after a wide verify 21.9 -> 14.8 ms); +5...16 MiB VRAM at 98K context. R176: each slot's buffer grows with the context (~116 MiB per card at 475K) and the plans did not count them; `serve.ps1` sets the target count to 0 past 384K when ngram-v2 is on. R218: and to 1 next to drafts on groups of KV cells (Qwen3.8, one card), 104-115 MiB less at the same speed |
| `LLAMA_KV_DECODE_PAD=N` | R187: batches of up to 32 tokens see the filled part of the KV cache in steps of N cells (rounded up to a power of two), so decode graphs are rebuilt less often. Default 1024 for nemochonk with MTP, else 0 (steps of 256). Models with an indexer cache only. Another step moves the last bit of the logits |
| `LLAMA_FA_RANGE=0` | R190: always the dense attention mask. Default on where every flash attention of the model runs on a ROCm card with f8 values, heads of 128 or 256 and one sequence: the kernel gets the first visible cell and the number of cells of each token, and the mask `[n_kv, n_ubatch]` is not built, uploaded or kept in VRAM. The server log says `Flash Attention mask: cell ranges` or `dense` |
| `LLAMA_KV_SWA_F16=0` | R190: the cache of sliding-window layers takes the type of `-ctk` / `-ctv`. Default: it stays f16 when that type is smaller, which costs 58 MiB for Muse Glimmer and removes most of the f8 loss |
| `LLAMA_TP=1` | R191: two ROCm cards compute one half of every layer each, at the same time, and exchange the halves. Muse Glimmer: 23 -> 42 t/s at 128K, prompts 7% slower. Qwen3.8 (`qwen35`, R192): 29 -> 48 t/s, prompts 9% faster with `-ub 4096`. Other models ignore it. Default off; the plans `muse` and `qwen38` of `serve.ps1` set it on two ROCm cards unless it is `0` in the shell. Needs two devices, all layers on them and `--split-mode layer`, else the log says why it is ignored. No control vectors, no eval callback |
| `LLAMA_OUTPUT_HALVES=0` / `1` | R201-R203, two ROCm cards: each card holds one half of the output matrix, computes its half of the logits and picks its own top-k. Same texts. **Qwen4, NemoChonk:** default off, since half of the matrix moves to the first card (260 MiB with Qwen4 Q4, 408 with NemoChonk) and the plan has to know that. `serve.ps1` sets it where everything fits: Qwen4 Q4 up to 475K (128 -> 139 t/s, with MTP 185 -> 212), all NemoChonk plans (71 -> 75, with MTP 81 -> 88); not Q6. **Qwen3.8, Muse with `LLAMA_TP=1`:** default on (Qwen3.8 with MTP 96 -> 108). `0` in the shell turns it off for all; the second card then holds the whole matrix next to an MTP block. With whole layers per card it needs the same as `LLAMA_TP`, else the log says why it is ignored; other models ignore it |
| `LLAMA_TP_PARTS=N` | R191: into how many parts a prompt batch is cut, so that one part travels while the other is computed. Default 2; `1`: not cut |
| `GGML_CUDA_XCHG_F32=1` | R191, diagnostic: the exchanged sums travel as f32 instead of 16 bits, slower |
| `LLAMA_SPEC_RS_SEQ_MAX` | reject-sample sequence cap |
| `LLAMA_DELTA_NET_*` | Delta-Net chunk policy |
| `LLAMA_CHECKPOINT_TIMING` | checkpoint timing trace |
| `LLAMA_CHECKPOINT_ASYNC=0` | the server waits for every context checkpoint. Default on for ROCm: the recurrent state is copied to pinned memory in stream order behind the submitted ubatches (`LLAMA_STATE_SEQ_FLAGS_ASYNC`), so the next ubatch starts at once and the two cards keep overlapping. NemoChonk at ub 8192, 30K prompt: 1563 -> 2007 t/s together with the tail rule below; restored checkpoints give the same logprobs bit for bit (R177) |
| `LLAMA_CHECKPOINT_HASH=1` | diagnostics: a hash per layer of the recurrent state in every asynchronous checkpoint. Two runs of one prompt must print the same lines; the first layer that differs names the ubatch and the place (R177) |
| `GGML_SCHED_PIPELINE_COPIES=N` | copies of the split inputs (1-4) with pipeline parallelism; default 1 on ROCm. With 2 the second card's part of one ubatch and the first card's part of the next overlap: Muse Glimmer 2093 -> 2221 t/s at 16K and 1165 -> 1256 at 98K cells, Qwen3.8 1018 -> 1071, for 68 MiB per card when the attention mask is a cell range (R190). Not set by anything since R250: the scheduler has to wait before a new layout when there are several copies (without that three gave garbage), and `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE` is faster with one |
| `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=0` | R250, ROCm on Windows: the host copies hidden rows from card to card again and waits for both. Default: the copy goes through pinned memory in the queues of the cards, up to 64 MiB each, so they work on two parts of a prompt at once: Qwen4 on two cards 7680 -> 8905 t/s at 119K tokens |
| `GGML_SCHED_LAYOUT_NO_WAIT=0` | wait for all devices before the scheduler lays a graph out anew. Default on for ROCm (one device too since R180): a new layout that fits the allocated buffers does not wait. Without it every prompt after the first one on a server ran its ubatches one device after the other (1594 -> 2338 t/s, R177) |
| `LLAMA_EXPERT_ARENA_SMALL_BATCH=N` | with `GGML_CUDA_EXPERT_ARENA`: batches of up to N tokens (default 16 for NemoChonk since R195, 32 for other models since R194, `0` = off) run on the decode scheduler, in slices whose experts surely fit the caches, instead of streaming every expert tensor. Prompts of 27-38 tokens 6-10 -> 62-84 t/s (R177) |
| `LLAMA_NO_INPUT_OFFLOAD` | where the input layer (`token_embd`) lives: unset = the first GPU, except when the weights placed on it would leave less than 3 GiB of its reported free memory (D161: one GPU, D162: any number; then the CPU); `0` = the first GPU always; any other value = the CPU (upstream behavior). The qwen4exp PLE table (`per_layer_token_embd`) is not part of it: it stays on the CPU unless `-ot` places it (D162) |
| `LLAMA_PLE_STREAM` | qwen4exp PLE table read from the mapped model file per ubatch, its rows prefetched in one request, instead of held in RAM (D156): `1` = stream, `0` = RAM; unset = stream when mmap is on and the table is more than 40% of the RAM (D162: Q6 20.3 GB on 32 GB streams, Q4 10.7 GB stays). With it set, CPU-resident experts stay pinned (`LLAMA_PIN_CPU_EXPERTS`) |
| `LLAMA_PLE_PREFETCH=1` | only the row prefetch of `LLAMA_PLE_STREAM`, for a table kept in RAM |
| `LLAMA_PIN_CPU_EXPERTS` | `1` = CPU-resident `_exps` tensors go to the pinned host buffer even with mmap (fast prefill upload, D153/D156), `0` = they stay file-mapped; unset = follows `LLAMA_PLE_STREAM` |
| `LLAMA_WEIGHTS_CHECK` | R186: after loading, compare every MiB of the weights with checksums of the model file (`<model>.sums`, made at the first start) and read damaged ones again. Unset = on with ROCm, `0` = off, `1` = also on backends that cannot sum in their own memory (copies the weights back) |
| `LLAMA_PARALLEL_LOAD=0` | R219: load the weights out of the mapped file with one thread, the old way. Default on for ROCm: threads read the file and all buffers are filled at the same time (Qwen4 Q4 15.8 -> 4.8 s with the check) |
| `LLAMA_WEIGHTS_CHECK_FAULT=N` | test of that check: flip one bit in N places after loading |
| `LLAMA_KEEP_MMAPPED_WEIGHTS` | keep whole model file mappings after load (disables the default release of ranges copied to device buffers) |
| `LLAMA_QSA_CHUNK=N` | qwen4exp QSA and nemochonk DSA prefill selects and attends in slices of N tokens (default 1024, for nemochonk past 98K of context `1024 x 98304 / ctx`, so that the compute buffer does not grow; a positive value rounds down to a multiple of 128 (R176, was 256), `0` = whole ubatch, non-numeric warns and uses 1024); bounds the `[n_kv, n_tokens]` mask and `[n_pool, n_tokens]` indexer scores of a long prefill ubatch (D159: ~18% less 98K prefill at ub 4096 when the unchunked graph fits; R176: 128 at 475K costs no prefill speed and halves them against 256) |
| `LLAMA_QSA_REPOOL_SLICE=N` | R176: qwen4exp re-pools the pools a ubatch completes or regroups in slices of `max(N, n_pool_max/8)` pools (default N 8192, `0` = one slice for all, the old graph). The reserve sizes one slice instead of every pool the cache holds: the TG compute buffer at 475K went 313 -> 110 / 82 MiB. Bit-identical output |
| `LLAMA_QSA_POOL_MASK_F16=1` | 2026-12-20 (DEFERRED, V174 follow-up): qwen4exp builds the old f16 `[n_pool, n_tokens]` pool mask for the lightning indexer instead of the i32 `[2, n_tokens]` visible range per token (a token sees a contiguous run of pools). The range is the default: the same scores and texts, and the mask no longer takes 256 MiB of the host and of the GPU compute buffer at 131K and ub 4096. For A/B and as a fallback |
| `LLAMA_RESERVE_LADDER` | V174 fix 4, on by default: when the prompt (PP) compute buffers cannot be allocated in `decode()`, the reserve is retried at half the ubatch, down to 512, and that batch runs in the smaller ubatches (a slower prompt instead of an "out of device memory" error). A later fresh reserve tries the full ubatch again. `0`: refuse the batch with -2 at once |

## Bench harness (`scripts/agent_workload_bench.py`)

| Var | Purpose |
| --- | --- |
| `LLAMA_BENCH_ALLOW_HARD_KILL` | allow hard-killing a hung server at teardown |
| `LLAMA_BENCH_ALLOW_AUTO_FIT` | allow the hipMemGetInfo-based auto-fit probe (disabled by `-fit off` to avoid the ROCm startup path) |

## Removed by the phase-3 cleanup (`f704ad8f2`)

- `GGML_ROCM_FATTN_PHASE_CENSUS` (+ `_BLOCKS`/`_PHASES` constants, `GGML_TRACE_FATTN_PHASE_CENSUS`) - D102 per-phase clock64 census
- `GGML_VK_FA_F8_NATIVE_DECODE` - D096 diagnostic route (48% regression, closed)
- `GGML_VK_FA_F8_P2` / `_P3` / `_P4` / `_P5` - D096 fp8 direction variants (closed on Vulkan, D4.1)
- `GGML_VK_FA_HALF_CMP` - in-process A/B splitter
- GUI defaults referencing `GGML_VK_FA_F8_P5` were removed with the same commit.

## Removed by the phase-3 batch-2 cleanup (debt close, 2026-08-14)

Loser branches consolidated into the defaults (winners per 2.5/W10; none of
these envs is set anywhere in gui/scripts/run.py):

- `GGML_MMVQ_QWEN_FORCE_SMALL_K` / `GGML_MMVQ_QWEN_DISABLE_SMALL_K` - the
  default Qwen-hot policy (`use = type != Q6_K`) is the measured winner
- `GGML_MMVQ_Q3K_DISABLE_PAIRDOT` - pairdot (default) won; the non-pairdot
  branch is removed
- `GGML_MMVQ_Q3K_RDNA4_VK16` - never-accepted alternate Q3_K MMVQ kernel
  family (struct + device kernel + launcher removed entirely)
- `GGML_MMQ_RDNA4_Q3_FORCE_MMQ_X` / `GGML_MMQ_RDNA4_PQ2_FORCE_MMQ_X` /
  `GGML_MMQ_RDNA4_Q4Q5_FORCE_MMQ_X` - experiment mmq_x overrides; the auto
  selection (default) is the winner
- `GGML_RDNA4_MOE_MMQ_STAGING` - never-accepted MoE MMQ LDS staging route

Retained (production knobs, not losers): `GGML_RDNA4_Q3K_SMALLN_DP4A` (default
ON, escape hatch), `GGML_CUDA_Q3K_PADDED_*` (HIP default =1), `GGML_HIP_DISABLE_GRAPHS`,
`GGML_VK_FA_F8_DIRECT` (live prefill route probe; `GGML_VK_FA_F8_NATIVE` and
`GGML_VK_FA_F8_DUMP` went with D164), `GGML_VK_FA_SCALAR_*` (scalar decode tuning), `GGML_VK_MM_TRACE_SPLIT`
and the Q3K quad-dequant/split-K Vulkan knobs (live route switches).

## Removed with the native Vulkan FP8 kernel (D164, 2026-12-11)

- `GGML_VK_FA_F8_NATIVE` - hand-written SPIR-V fp8 FA kernel (`fp8_fa_cm1.spvasm`, D096); it had
  encoder bugs, recorded full-layer mismatches and needed spirv-as/Python at build time
- `GGML_VK_FA_F8_DUMP` / `GGML_VK_FA8_HOSTDUMP` - its debug dumps

## Removed with the DFlash removal (2026-09-24)

- `LLAMA_DFLASH_UBATCH` / `LLAMA_DFLASH_CTX_UBATCH` - DFlash chunk/ubatch controls
- `LLAMA_DFLASH_TRACE` - DFlash trace switch
- `LLAMA_DFLASH_SKIP_SPEC_CKPT` - server checkpoint skip under DFlash
- `GGML_DFLASH_PROFILE` - DFlash profile trace

DFlash was rejected (its draft path cost more VRAM than MTP at long context)
and removed from the tree on 2026-09-24; history kept, see
docs/local/CLEANUP_2026-09-24.md for the removal.

## Removed by the D158-D160 audit (2026-12-10)

- `GGML_VK_KV_HOST_SPARSE_ANY` - host-resident K/V read in place always takes the sparse path; the off switch had no remaining use
- `GGML_VK_KV_STAGE_REUSE` - the staged K/V span is always reused while it is valid (chunked QSA attends the same span several times)
- `GGML_VK_EXPERT_CACHE_STEP` - the legacy two-dispatch path (`expert_cache_update.comp` + `expert_cache_copy.comp`) disagreed with the alternating meta halves and is gone; `expert_cache_step.comp` is the only path
- `GGML_VK_EXPERTS_DISK_DEBUG` - per-request debug print of the disk channel, superseded by `GGML_VK_EXPERTS_DISK_STATS`
- `GGML_VK_DEVICE_COHERENT` - enabling `VK_AMD_device_coherent_memory` is gated by `LLAMA_VK_EXPERTS_DISK` alone (the disk tier is its only user)
- `LLAMA_RESERVE_DUMP` - temporary compute-buffer and largest-tensor dump in `llama_context::graph_reserve`
- `LLAMA_VK_KV_HOST_SHARED_BUFT` - one host-direct buffer type per GPU only; the D036 single-buffer type cannot serve a layer split

The D-notes keep the history: D158 and D159 mark these switches as removed instead of deleting them.

## Notes

- Full raw name list (180 GGML_* entries) can be regenerated with:
  `rg -noE 'getenv\("GGML_[A-Z0-9_]+"\)' ggml/src/ggml-vulkan ggml/src/ggml-cuda ggml/src/ggml-hip`
- The registry intentionally omits upstream `GGML_CUDA_*` tuning switches
  unrelated to the RDNA4 research lanes unless they appear in the lanes' docs.
