#include "common.cuh"

#define GGML_CUDA_TOP_K_CHUNKED_MAX_K 64

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// D145: long-row top-k without CUB (k <= GGML_CUDA_TOP_K_CHUNKED_MAX_K)
bool ggml_cuda_top_k_chunked_supported(int64_t ncols, int64_t k);
