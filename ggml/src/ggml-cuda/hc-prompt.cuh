#pragma once

#include "common.cuh"

// R196: the hyper-connections of qwen4exp between two sublayers, for a prompt batch, in three launches instead of eleven:
//   residual' = residual + block_out * p, p = post_out * sigmoid(post_in * post)       (left out where no sublayer precedes)
//   xn        = residual' / rms(residual') * w_norm, per stream                         f16, scratch
//   lo        = w_down * xn: n_lo rows -> silu(lo_scale * lo), f16, scratch; the others are the next inject weights
//   mixed     = mix_scale * sum over the streams of xn * sigmoid(w_up * lo)
// The normalized residual and the gate, 256 MiB each at 8192 tokens, never reach the memory in f32.
struct ggml_hc_prompt_call {
    int n_embd = 0;
    int hc     = 0;
    int n_lo   = 0;
    int n_down = 0;  // rows of w_down
    int n_tok  = 0;

    const char *  block_out = nullptr;  // f32 [n_embd, n_tok]; null: no residual', the norm reads res
    size_t        block_out_stride = 0;
    const char *  post = nullptr;       // f32 [hc, n_tok]
    size_t        post_stride = 0;
    float         post_in  = 0.0f;
    float         post_out = 0.0f;
    const float * res     = nullptr;    // f32 [n_embd, hc, n_tok]
    float *       res_out = nullptr;

    const float * w_norm = nullptr;     // f32 [n_embd, hc]
    float         eps    = 0.0f;
    const void *  w_down = nullptr;     // q8_0 [n_embd * hc, n_down]
    float         lo_scale = 0.0f;
    float *       down   = nullptr;     // f32 [n_down, n_tok], written from row n_lo on
    const void *  w_up   = nullptr;     // q8_0 [n_lo, n_embd * hc]
    float         mix_scale = 0.0f;
    float *       mixed  = nullptr;     // f32 [n_embd, n_tok]

    void * xn = nullptr;                // scratch, ggml_hc_prompt_xn_size
    void * lo = nullptr;                // scratch, ggml_hc_prompt_lo_size
};

static inline size_t ggml_hc_prompt_xn_size(const ggml_hc_prompt_call & c) { return (size_t) c.n_embd * c.hc * c.n_tok * 2; }
static inline size_t ggml_hc_prompt_lo_size(const ggml_hc_prompt_call & c) { return (size_t) c.n_lo * c.n_tok * 2; }

bool ggml_hc_prompt_shape_ok(const ggml_hc_prompt_call & c);
void ggml_hc_prompt_norm(const ggml_hc_prompt_call & c, cudaStream_t stream);
void ggml_hc_prompt_down(const ggml_hc_prompt_call & c, cudaStream_t stream);
void ggml_hc_prompt_mix (const ggml_hc_prompt_call & c, cudaStream_t stream);
