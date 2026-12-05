#pragma once

#include "common.cuh"

// D151: sparse FlashAttention for the QSA selection mask (qwen4exp). The mask keeps
// at most n_kv_max cells per query token; the kernels compact each mask row into an
// index list and attend only over those cells. One block per (token, KV head): the
// gqa_ratio Q heads of a KV head share the token's list, so every gathered K/V row
// is read once for all of them. Used for prefill and decode (split over the list).

// n_kv_max derived from the TOP_K_MASK provenance of the mask (0 = not a QSA mask).
int64_t ggml_cuda_fattn_qsa_sparse_n_kv_max(const ggml_tensor * dst);

// true if the sparse path handles this FLASH_ATTN_EXT node on device cc
bool ggml_cuda_fattn_qsa_sparse_supported(int cc, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_qsa_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
