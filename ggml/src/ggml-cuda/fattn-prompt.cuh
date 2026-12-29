#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP)
// R222: flash attention of many tokens over f8 keys and values with an I32 mask (the visible cells of each token), heads of 128 or 256

// 0: not a node for this kernel. Otherwise the parts to cut the cells into, so that a small batch fills the card too. The caller has checked
// ggml_cuda_flash_attn_ext_range_mask_ok and .._use_rdna4_f8_native_kq
int ggml_cuda_fattn_prompt_parts(const ggml_tensor * dst);

// cells of the cache in place of src[1], src[2] and src[3] of the node
struct ggml_cuda_fattn_cells {
    const char *    k;
    const char *    v;
    int             n_cells;  // a multiple of 256
    const int32_t * ranges;   // nullptr: all of them are visible
};

// out nullptr: the result goes to part [nrows(dst)][n_part][D] and part_meta for ggml_cuda_fattn_add_parts, otherwise n_part is 1
void ggml_cuda_fattn_prompt(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const ggml_cuda_fattn_cells & cells, float * out,
        int n_part, float * part, float2 * part_meta);
#endif
