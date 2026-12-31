#include "common.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// R246: the softcap up to cap (its last SCALE), then RELU -> SQR into dst
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * cap, const ggml_tensor * src);
