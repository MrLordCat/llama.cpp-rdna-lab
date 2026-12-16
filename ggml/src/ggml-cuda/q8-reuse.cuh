#pragma once

#include "common.cuh"

// R172 K8/K9: the per-context cache of q8_1 copies of decode matmul activations
// (ggml_backend_cuda_context::q8_reuse).
//
// K8: an MMVQ matmul that reads an activation already quantized in this graph evaluation reuses the copy.
// K9: a kernel that computes an activation whose next reader is a quantized decode matmul writes the q8_1 copy
// itself, in the same pass (ggml_cuda_q8_produce), so the matmul launches no quantize kernel.
//
// The key is the tensor that computed the data (views followed back through VIEW/RESHAPE/PERMUTE/TRANSPOSE),
// the byte offset into it and the layout, within one graph evaluation. In-place results are separate tensors, so
// they never match the tensor they overwrite.

// where a producer writes the q8_1 copy; y == nullptr: do not produce
struct ggml_cuda_q8_out {
    block_q8_1 * y           = nullptr;
    int64_t      ne10        = 0;  // the consumer's row length (elements)
    int64_t      ne10_padded = 0;  // its row length in the q8_1 layout (MATRIX_ROW_PADDING)
};

// consumer side (MMVQ): nullptr when reuse does not apply; hit: the buffer already holds src1 quantized;
// produced: it was written by a producer kernel (K9), not by quantize_q8_1
char * ggml_cuda_q8_reuse_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, size_t bytes,
                                 bool & hit, bool & produced);

// producer side: called by the launcher of a kernel that writes `out` (f32, contiguous). Returns where the kernel
// should also write the q8_1 copy, or y == nullptr. Producing kernels need out's element count and every row
// length a multiple of QK8_1, so that each warp of 32 consecutive elements is exactly one q8_1 block.
ggml_cuda_q8_out ggml_cuda_q8_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * out);

// flat element f of the producer's contiguous output -> its q8_1 block in the consumer's layout
static __device__ __forceinline__ block_q8_1 * ggml_cuda_q8_1_block(
        block_q8_1 * y, const int64_t f, const int64_t ne10, const int64_t ne10_padded) {
    if (ne10 == ne10_padded) {
        return y + f / QK8_1;
    }
    return y + ((f / ne10) * ne10_padded + f % ne10) / QK8_1;
}

// the 32 lanes of a warp quantize the 32 values of one q8_1 block (lane i holds value i), with the expressions
// of quantize_q8_1 (quantize.cu): bit-identical to quantizing the stored f32 values afterwards
static __device__ __forceinline__ void ggml_cuda_q8_1_store_warp(const float xi, block_q8_1 * y, const int iqs) {
    float amax = fabsf(xi);
    float sum  = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y->qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y->ds = make_half2(d, sum);
}
