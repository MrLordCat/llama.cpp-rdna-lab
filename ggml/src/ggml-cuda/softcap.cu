#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream>>>(x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// The bits of the two passes: the empty asm keeps the capped value as it would come back from memory.
static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const int64_t k) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    float v = tanhf(scale * x[i]) * softcap;
#if defined(GGML_USE_HIP)
    asm volatile("" : "+v"(v));
#else
    asm volatile("" : "+f"(v));
#endif
    const float r = fmaxf(v, 0.0f);
    dst[i] = r * r;
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * cap, const ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t k = ggml_nelements(src0);
    const int num_blocks = (int) ((k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE);
    softcap_relu_sqr_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>((const float *) src0->data, (float *) dst->data,
            ggml_get_op_params_f32(src, 0), ggml_get_op_params_f32(cap, 0), k);
}
