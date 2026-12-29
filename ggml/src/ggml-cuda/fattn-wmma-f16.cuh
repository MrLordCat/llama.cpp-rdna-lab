#pragma once

#include "common.cuh"

#if defined(GGML_USE_MUSA)
#define GGML_USE_WMMA_FATTN
#endif // defined(GGML_USE_MUSA)

#if defined(GGML_HIP_ROCWMMA_FATTN)
#if defined(CDNA) && (ROCWMMA_VERSION_MAJOR < 2 || ROCWMMA_VERSION_MINOR > 0 || ROCWMMA_VERSION_PATCH > 0)
#define GGML_USE_WMMA_FATTN
#elif defined(CDNA)
#warning "rocwmma fattn on CDNA is broken on rocwmma v2.0.0, expect degraded performance"
#endif // defined(CDNA) && (ROCWMMA_VERSION_MAJOR < 2 || ROCWMMA_VERSION_MINOR > 0 || ROCWMMA_VERSION_PATCH > 0)
#if defined(RDNA3)
#define GGML_USE_WMMA_FATTN
#endif // defined(RDNA3)
#if defined(RDNA4) && ROCWMMA_VERSION_MAJOR > 1
#define GGML_USE_WMMA_FATTN
#elif defined(RDNA4)
#warning "rocwmma fattn is not supported on RDNA4 on rocwmma < v2.0.0, expect degraded performance"
#endif // defined(RDNA4) && ROCWMMA_VERSION_MAJOR > 1
#endif // defined(GGML_HIP_ROCWMMA_FATTN)

// WMMA flash attention requires FP16 matrix instructions to be available for ggml code.
static bool ggml_cuda_should_use_wmma_fattn(const int cc) {
#if defined(GGML_USE_HIP) && !defined(GGML_HIP_ROCWMMA_FATTN)
    return false;
#else
    if ((GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return true;
    } else if (GGML_CUDA_CC_IS_CDNA(cc)){
#if defined(GGML_HIP_ROCWMMA_FATTN) && (ROCWMMA_VERSION_MAJOR < 2 || ROCWMMA_VERSION_MINOR > 0 || ROCWMMA_VERSION_PATCH > 0)
        return true;
#else
        return false;
#endif // defined(GGML_HIP_ROCWMMA_FATTN) (ROCWMMA_VERSION_MAJOR < 2 || ROCWMMA_VERSION_MINOR > 0 || ROCWMMA_VERSION_PATCH > 0)
    } else if (GGML_CUDA_CC_IS_RDNA4(cc)) {
#if defined(GGML_HIP_ROCWMMA_FATTN) && ROCWMMA_VERSION_MAJOR > 1
        return true;
#else
        return false;
#endif // defined(GGML_HIP_ROCWMMA_FATTN) && ROCWMMA_VERSION_MAJOR > 1
    } else {
        return false;
    }
#endif // defined(GGML_USE_HIP) && !defined(GGML_HIP_ROCWMMA_FATTN)
}

void ggml_cuda_flash_attn_ext_wmma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if defined(GGML_USE_HIP)
// R220: flash attention over f8 K and V that come in pieces (runtime_kv_stream.inc). The pieces of a node add up in its output, the last
// one divides; in between nothing else may use the output. Heads of 256, I32 mask
struct ggml_cuda_fattn_piece {
    const char *    k       = nullptr;  // the first cell of the piece, rows of K->nb[1] and V->nb[1] bytes
    const char *    v       = nullptr;
    int             n_cells = 0;        // a multiple of 256
    const int32_t * ranges  = nullptr;  // the visible cells of each token, counted from the piece. nullptr: all
    bool            first   = false;
    bool            last    = false;
};

// the parts that the kernel cuts a piece into
int ggml_cuda_flash_attn_ext_f8_piece_parts(const ggml_tensor * dst);

struct ggml_cuda_fattn_piece_scratch {
    float   * part;       // [nrows(dst)][parts][256]
    float2  * part_meta;  // [nrows(dst)][parts]
    float2  * sum_meta;   // [nrows(dst)]
};

bool ggml_cuda_flash_attn_ext_f8_piece_ok(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_f8_piece(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_fattn_piece & piece, const ggml_cuda_fattn_piece_scratch & tmp);

// adds parts { ln of what a weight of 1 stands for, sum of the weights } to the output; first: they replace it, last: divides
void ggml_cuda_fattn_add_parts(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * part, const float2 * part_meta, int n_part,
        float2 * sum_meta, bool first, bool last);

// out[i]: the part of the range in[i] = { first cell, cells } from the cell `from` on, counted from there
void ggml_cuda_fattn_ranges_from(ggml_backend_cuda_context & ctx, const int32_t * in, int32_t * out, int n, int from);
#endif
