#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

// R191: what one token needs between the matrices of Q, K, V and its attention, in one launch: the norms of the heads of Q
// and K, their RoPE if there is one, and the rows of K and V in the cache
struct ggml_cuda_qkv_store {
    struct head_norm {
        const ggml_tensor * norm = nullptr;  // RMS_NORM of the output of the matrix
        const ggml_tensor * mul  = nullptr;  // by the weight, src[1]
        const ggml_tensor * rope = nullptr;  // or null

        const ggml_tensor * out() const { return rope != nullptr ? rope : mul; }
    };
    head_norm           q;
    head_norm           k;
    const ggml_tensor * k_rows = nullptr;  // SET_ROWS
    const ggml_tensor * v_rows = nullptr;
};

bool ggml_cuda_qkv_store_head_ok(int64_t n_embd_head);

void ggml_cuda_op_qkv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_qkv_store & op);
