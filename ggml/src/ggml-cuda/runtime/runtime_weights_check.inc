// R186: checksums of loaded weights (src/llama-weights-check.cpp). A block's sum is that of its 32-bit words, each times
// 2 * index + 1, modulo 2^64: one or two flipped bits always change it, and it needs no order of addition.

static __global__ void ggml_cuda_weights_sum_kernel(const uint32_t * __restrict__ w, const size_t n_words, const uint32_t last_mask,
        const size_t block_words, unsigned long long * __restrict__ out) {
    constexpr int PARTS = 16;  // of a block
    const size_t block = blockIdx.x / PARTS;
    const size_t part  = block_words / PARTS;
    const size_t first = (blockIdx.x % PARTS) * part;
    unsigned long long s = 0;
    for (size_t i = first + threadIdx.x; i < first + part; i += blockDim.x) {
        const size_t k = block * block_words + i;
        if (k >= n_words) {
            break;
        }
        const uint32_t v = k + 1 == n_words ? w[k] & last_mask : w[k];
        s += (unsigned long long) v * (2 * i + 1);
    }
    atomicAdd(&out[block], s);
}

// where the CPU can read the bytes of a tensor as they are in the GGUF, nullptr if it cannot
static const void * ggml_backend_cuda_weights_host_ptr(const ggml_tensor * t) {
    if (t->buffer == nullptr || t->view_src != nullptr || ggml_cuda_q3k_padded_storage_tensor_physical(t)) {
        return nullptr;
    }
    if (ggml_backend_buft_is_cuda_host_direct(t->buffer->buft)) {
        return t->data;
    }
    if (ggml_backend_buft_is_cuda_disk(t->buffer->buft)) {
        const ggml_cuda_disk_source * s = ggml_cuda_disk_source_get(t->data);
        const char * view = s != nullptr ? ggml_cuda_disk_view(s->file) : nullptr;
        return view != nullptr ? view + s->off : nullptr;
    }
    return nullptr;
}

// sums of the blocks of [offset, offset + size) of a tensor in VRAM; offset is a multiple of block, block of 64 KiB
static bool ggml_backend_cuda_weights_sums(const ggml_tensor * t, size_t offset, size_t size, size_t block, uint64_t * out) {
    if (t->buffer == nullptr || t->view_src != nullptr || !ggml_backend_buffer_is_cuda(t->buffer) || size == 0 || block % 65536 != 0 ||
            offset % block != 0 || offset + size > ggml_nbytes(t) || (uintptr_t) t->data % 4 != 0 || ggml_cuda_q3k_padded_storage_tensor_physical(t)) {
        return false;
    }
    const auto * ctx = (const ggml_backend_cuda_buffer_context *) t->buffer->context;
    ggml_cuda_set_device(ctx->device);
    const size_t   n    = (size + block - 1) / block;
    const uint32_t mask = size % 4 == 0 ? 0xffffffffu : (1u << (8 * (size % 4))) - 1;
    unsigned long long * sums = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &sums, n * sizeof(*sums)));
    CUDA_CHECK(cudaMemsetAsync(sums, 0, n * sizeof(*sums), cudaStreamPerThread));
    ggml_cuda_weights_sum_kernel<<<(unsigned) (n * 16), 256, 0, cudaStreamPerThread>>>(
            (const uint32_t *) ((const char *) t->data + offset), (size + 3) / 4, mask, block / 4, sums);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(out, sums, n * sizeof(*sums), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaFree(sums));
    return true;
}
