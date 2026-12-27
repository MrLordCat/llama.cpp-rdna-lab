#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// R200: a copy inside a device by a kernel. A memcpy between two kernels on HIP costs more than either of them.
// false: too large or not aligned, the caller copies
bool ggml_cuda_copy_by_kernel(cudaStream_t stream, void * dst, const void * src, size_t size);
