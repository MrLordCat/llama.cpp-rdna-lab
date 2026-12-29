#pragma once

#include "common.cuh"

// D151: sparse FlashAttention for the QSA selection mask (qwen4exp). The mask keeps
// at most n_kv_max cells per query token; the kernels compact each mask row into an
// index list and attend only over those cells. One block per (token, KV head): the
// gqa_ratio Q heads of a KV head share the token's list, so every gathered K/V row
// is read once for all of them. Used for prefill and decode (split over the list).

// n_kv_max derived from the TOP_K_MASK provenance of the mask (0 = not a QSA mask).
int64_t ggml_cuda_fattn_qsa_sparse_n_kv_max(const ggml_tensor * dst);

// true if the mask is a QSA selection, also in a context so short that it keeps every cell
bool ggml_cuda_fattn_is_qsa(const ggml_tensor * dst);

// true if the sparse path handles this FLASH_ATTN_EXT node on device cc
bool ggml_cuda_fattn_qsa_sparse_supported(int cc, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_qsa_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// R173 P2c: VRAM cache of 4-cell K/V blocks for one-token sparse FA over a host-resident KV cache (the D158 item 6
// twin of the Vulkan backend). GGML_CUDA_KV_POOL_CACHE=0 reads host memory in place instead.
// - a SET_ROWS into host-direct memory drops the cached blocks it writes (stream-ordered, captured with the graph);
void ggml_cuda_kv_pool_cache_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * idx, const ggml_tensor * dst);
// - before a graph runs: pending resets go into the stream; a graph that writes host-direct memory with anything
//   but SET_ROWS (K shift, copies) resets the caches before the next graph;
void ggml_cuda_kv_pool_cache_graph_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
// - a host write into a host-direct buffer (set/memset/copy/clear: state restore, cache clear) resets them as well;
void ggml_cuda_kv_pool_cache_host_write();
// - a freed host-direct buffer drops the caches of its tensors;
void ggml_cuda_kv_pool_cache_drop_range(const char * lo, const char * hi);
// - bumped whenever a cache is created: graphs captured before must be captured again so their SET_ROWS invalidate it.
uint64_t ggml_cuda_kv_pool_cache_epoch();

// defined with the host-direct buffer type (runtime_buffers.inc)
bool ggml_cuda_buffer_is_host_direct(const ggml_backend_buffer * buffer);
