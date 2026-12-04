#include "common.cuh"

#define GGML_CUDA_TOP_K_CHUNKED_MAX_K 64
// D147: keep the D145 chunked path only where it beats the radix select. Measured on a single
// RX 9070 XT (ROCm0, vocab-sized rows 151936-248320 cols): chunked 7-16 us for k <= 4 vs
// 74-88 us for radix, while from k >= 8 radix wins (82-90 us vs 106-425 us for chunked).
#define GGML_CUDA_TOP_K_CHUNKED_PREFERRED_MAX_K 4

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// D145: long-row top-k without CUB (k <= GGML_CUDA_TOP_K_CHUNKED_MAX_K)
bool ggml_cuda_top_k_chunked_supported(int64_t ncols, int64_t k);
