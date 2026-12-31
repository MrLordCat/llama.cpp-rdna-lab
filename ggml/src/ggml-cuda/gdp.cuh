#pragma once

#include "common.cuh"
#include "q8-reuse.cuh"

// R189: the small operations around the gated delta net of NemoChonk (build_gdp) in a decode graph: r updates per token, d keys and
// v values per head, h heads. All results are bit-identical to the launches they replace.

// q = PAD(SCALE(RMS_NORM(.))), k = SCALE(RMS_NORM(.)), u = PAD(.), read from the columns of one tensor
struct ggml_cuda_gdp_inputs_args {
    const float * q = nullptr;  // [d, h] of token 0
    const float * k = nullptr;  // [d, h, r]
    const float * u = nullptr;  // [v, h, r]
    int64_t       stride = 0;   // floats from token to token
    float *       q_out = nullptr;  // [d, h, r, n_tok], zero but for the last update
    float *       k_out = nullptr;  // [d, h, r, n_tok]
    float *       u_out = nullptr;  // [d, h, r, n_tok], zero from v on
    int   v = 0, h = 0, r = 0;
    int   ncols = 0;  // d; a runtime value as in rms_norm_f32
    float eps_q = 0.0f, scale_q = 1.0f;
    float eps_k = 0.0f, scale_k = 1.0f;
};
static constexpr int GGML_CUDA_GDP_D = 128;
void ggml_cuda_gdp_inputs(const ggml_cuda_gdp_inputs_args & a, int n_tok, cudaStream_t stream);

// g = PAD(SOFTPLUS(alpha + bias) * a) with r - 1 zeros behind every token, beta = SIGMOID(beta)
struct ggml_cuda_gdp_gates_args {
    const float * alpha = nullptr;  // [h, n_tok]
    const float * bias  = nullptr;  // [h] or none
    const float * a     = nullptr;  // [h]
    const float * beta  = nullptr;  // [h*r, n_tok]
    float *       g_out = nullptr;  // [h, r, n_tok]
    float *       b_out = nullptr;  // [h*r, n_tok]
    int h = 0, r = 0;
};
static constexpr int GGML_CUDA_GDP_GATES_MAX = 1024;  // h*r*n_tok
void ggml_cuda_gdp_gates(const ggml_cuda_gdp_gates_args & a, int n_tok, cudaStream_t stream);

// dst = RMS_NORM(CONT(x) * SILU(gate)) * norm, rows of v values per head
struct ggml_cuda_gdp_output_args {
    const float * x = nullptr;      // [v, h, n_tok] with strides
    int64_t       x_s1 = 0, x_s2 = 0;
    const float * gate = nullptr;   // [v*h, n_tok]
    const float * norm = nullptr;   // [v*h]
    float *       dst  = nullptr;   // [v*h, n_tok]
    bool          dst_half = false; // R249: as f16, each row where its f32 row would begin
    block_q8_1 *  q8   = nullptr;   // its q8_1 copy (q8-reuse.cuh)
    int64_t       q8_ne10 = 0, q8_ne10_padded = 0;
    int   ncols = 0;  // v
    int   h     = 0;
    float eps   = 0.0f;
};
static constexpr int GGML_CUDA_GDP_V = 64;

// R242: the same inputs of a prompt, from the matmul on: SILU(SSM_CONV(win and m)) and what follows it, for one of q, k and u
enum ggml_cuda_gdp_part { GGML_CUDA_GDP_Q, GGML_CUDA_GDP_K, GGML_CUDA_GDP_U };
struct ggml_cuda_gdp_prompt_args {
    const float * m   = nullptr;  // [c, n_tok], c = n*rows; n is d for q and k, v for u
    const float * win = nullptr;  // [3, c] the columns in front of m
    const float * w   = nullptr;  // [4, c]
    float *       out = nullptr;  // q: [d, rows, r, n_tok], zero but for the last update; k: [d, rows, n_tok]; u: the same, zero from v on
    int   rows = 0, r = 0, n_tok = 0;
    int   ncols = 0;  // d, as above
    float eps = 0.0f, scale = 1.0f;
    bool  zeros = true;  // R245: false: the zeros of q and u are not written, their reader leaves them out
};
void ggml_cuda_gdp_prompt(const ggml_cuda_gdp_prompt_args & a, ggml_cuda_gdp_part part, cudaStream_t stream);
// one_block: dst may lie on the inputs of another token; for up to that many tokens
static constexpr int GGML_CUDA_GDP_ONE_BLOCK = 8;
void ggml_cuda_gdp_output(const ggml_cuda_gdp_output_args & a, int n_tok, bool one_block, cudaStream_t stream);

// several copies of whole 16-byte units
struct ggml_cuda_multi_copy_args {
    static constexpr int MAX = 12;
    const void * src[MAX] = {};
    void *       dst[MAX] = {};
    int          end[MAX] = {};  // running sum of the units
    int          n = 0;
};
void ggml_cuda_multi_copy(const ggml_cuda_multi_copy_args & a, cudaStream_t stream);
