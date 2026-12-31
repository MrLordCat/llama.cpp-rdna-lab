#pragma once

#include "common.cuh"

// R196: dense matrices of a prompt batch with f16 activations instead of 8 bits (prompt-mma.cuh), and the small operations
// around them. All tensors are contiguous unless a stride is given.

bool ggml_dense_prompt_type_ok(ggml_type type);

enum ggml_dense_prompt_out {
    GGML_DENSE_PROMPT_OUT_F32,
    GGML_DENSE_PROMPT_OUT_SILU,   // f16: silu(w * x), n_row a multiple of 8
    GGML_DENSE_PROMPT_OUT_TIMES,  // f16: out * (w * x) in place, n_row a multiple of 8
    GGML_DENSE_PROMPT_OUT_SOFTCAP_SQR,  // R249: f16 rows with the stride of f32 ones: relu(cap * tanh(scale * (w * x)))^2, q8_0, n_row a multiple of 8
};

// out = w * x, or out = add + gate[token] * (w * x). w: [n_col, n_row]; x: f32 with a stride in bytes, or contiguous f16
struct ggml_dense_prompt_mul {
    ggml_type     type     = GGML_TYPE_COUNT;
    const void *  w        = nullptr;
    const void *  x        = nullptr;
    size_t        x_stride = 0;        // f32 rows; 0: f16
    bool          x_half   = false;    // R249: f16 rows with that stride
    void *        out      = nullptr;  // [n_row, n_tok]
    const float * add      = nullptr;  // [n_row, n_tok], may be out
    const float * gate     = nullptr;  // [n_tok], none: 1
    ggml_dense_prompt_out out_kind = GGML_DENSE_PROMPT_OUT_F32;  // the others need no add, SILU and TIMES an f32 x
    float         scale    = 1.0f;     // of SOFTCAP_SQR
    float         cap      = 1.0f;
    int           n_col    = 0;        // a multiple of 256
    int           n_row    = 0;
    int           n_tok    = 0;
};
void ggml_dense_prompt_mul_launch(const ggml_dense_prompt_mul & c, cudaStream_t stream);

// h = silu(gate * x) * (up * x) as f16, and s[token] = sigmoid(shared * x)
struct ggml_dense_prompt_glu {
    ggml_type     type     = GGML_TYPE_COUNT;
    const void *  gate     = nullptr;  // [n_embd, n_ff]
    const void *  up       = nullptr;
    const float * shared   = nullptr;  // [n_embd]
    const void *  x        = nullptr;  // f32
    size_t        x_stride = 0;
    void *        h        = nullptr;  // f16 [n_ff, n_tok]
    float *       s        = nullptr;  // [n_tok]
    int           n_embd   = 0;        // a multiple of 256
    int           n_ff     = 0;        // a multiple of 256
    int           n_tok    = 0;
};
void ggml_dense_prompt_glu_launch(const ggml_dense_prompt_glu & c, cudaStream_t stream);

// out = x * sigmoid(z) as f16, x normalized over 128 columns and multiplied by w first if there is a w
struct ggml_dense_prompt_gate {
    const void *  x        = nullptr;  // f32 [n_col, n_tok]
    size_t        x_stride = 0;
    const void *  z        = nullptr;  // f32 [n_col, n_tok]
    size_t        z_stride = 0;        // of a token
    size_t        z_head   = 1024;     // between parts of 256 columns
    const float * w        = nullptr;  // [128]
    float         eps      = 0.0f;
    void *        out      = nullptr;  // f16 [n_col, n_tok]
    int           n_col    = 0;        // a multiple of 2048
    int           n_tok    = 0;
};
void ggml_dense_prompt_gate_launch(const ggml_dense_prompt_gate & c, cudaStream_t stream);

// out = x * scale / rms(x) over the 128 columns of a head
struct ggml_dense_prompt_l2 {
    const void * x        = nullptr;  // f32 [128, n_head, n_tok]
    size_t       x_stride = 0;        // of a token, its heads are contiguous
    float *      out      = nullptr;
    float        eps      = 0.0f;
    float        scale    = 1.0f;
    int          n_head   = 0;        // a multiple of 16
    int          n_tok    = 0;
};
void ggml_dense_prompt_l2_launch(const ggml_dense_prompt_l2 & c, cudaStream_t stream);
