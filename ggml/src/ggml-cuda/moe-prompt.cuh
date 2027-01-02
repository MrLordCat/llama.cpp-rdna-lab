#pragma once

#include "common.cuh"

// R196: the experts of a mixture-of-experts layer for a prompt batch on RDNA4: gate, up, SiLU product, down and the
// weighted sum for all routed (token, expert) pairs with f16 matrix cores. The one-node path (mmq.cu) rounds the activations to
// 8 bits, converts the integer sums to float after every 32 weights and writes three intermediate tensors in f32.

#if defined(GGML_USE_HIP)

constexpr int GGML_MOE_PROMPT_TILE = 64;  // tokens of one expert that share the decoded weights

// R241: the experts of NemoChonk have no gate: up, limit*tanh(x/limit), ReLU, square, down. gate = nullptr and relu_limit > 0

struct ggml_moe_prompt_call {
    // expert 0 of the slices and the bytes between two experts as they lie in memory (q3_K: of padded blocks or not)
    const char * gate = nullptr;
    const char * up   = nullptr;
    const char * down = nullptr;
    size_t       stride_gate = 0;
    size_t       stride_up   = 0;
    size_t       stride_down = 0;
    ggml_type    type_ffn  = GGML_TYPE_COUNT;  // of gate and up
    ggml_type    type_down = GGML_TYPE_COUNT;
    float        relu_limit = 0.0f;
    int          n_embd = 0;
    int          n_ff   = 0;
    int          n_exp  = 0;
    int          n_used = 0;
    int          n_tok  = 0;
    const char * x   = nullptr;  // f32 [n_tok][n_embd]
    size_t       x_stride = 0;
    const char * ids = nullptr;  // i32 [n_tok][n_used]
    size_t       ids_stride = 0;
    const char * w   = nullptr;  // f32 [n_tok][n_used], weights of the router
    size_t       w_nb0 = 0;
    size_t       w_nb1 = 0;
    char *       out = nullptr;  // f32 [n_tok][n_embd]
    size_t       out_stride = 0;
    // scratch, 256-byte aligned: x until ffn has run, h (with the lists) until down has run, o until the end
    char *       sx = nullptr;
    char *       sh = nullptr;
    char *       so = nullptr;
};

// types and sizes that the kernels can do
bool ggml_moe_prompt_ok(const ggml_moe_prompt_call & c);

struct ggml_moe_prompt_sizes {
    size_t x, h, o;
};
ggml_moe_prompt_sizes ggml_moe_prompt_scratch(const ggml_moe_prompt_call & c);

// needs gate and up in place
void ggml_moe_prompt_ffn(const ggml_moe_prompt_call & c, cudaStream_t stream);

// after ggml_moe_prompt_ffn, needs down in place. out may lie on x, ids, w, sx and sh
void ggml_moe_prompt_down(const ggml_moe_prompt_call & c, cudaStream_t stream);

#endif
