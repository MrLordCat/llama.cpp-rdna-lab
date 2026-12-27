#pragma once

#include "common.cuh"

// R199: what surrounds the gated delta net of qwen4exp in a batch of 2..8 tokens (a draft verification), one launch per part
// instead of about twenty. One token alone has older fusions (R172 K19, K20 and the prologue of the delta net).

static constexpr int GGML_CUDA_GDN_ROWS_MAX_TOK = 8;

// The window of a depthwise convolution over 4 tokens, the convolution with its SiLU, the copy of the window's last columns
// into the cells, and x * scale / rms(x) for heads of 128 channels of the result. A workgroup owns 128 channels and reads all
// of them before it writes: cells and out may lie on hist where every channel keeps its place in the row.
struct ggml_cuda_gdn_rows_conv_args {
    const float *   hist   = nullptr;  // window column j < 3 of channel c: hist[c + (cols ? cols[j] : j)*hist_s]
    int64_t         hist_s = 0;
    const int32_t * cols   = nullptr;
    const float *   x      = nullptr;  // the new columns: x[c + t*x_s]
    int64_t         x_s    = 0;
    const float *   w      = nullptr;  // [4, n_ch]
    float *         cells  = nullptr;  // [n_ch, n_dst]
    int             n_dst  = 0;
    float *         out    = nullptr;  // [n_ch, n_tok]
    int             n_ch   = 0;
    int             n_tok  = 0;
    int             n_head = 0;        // of 128 channels in each of the two normalised parts; 0: none
    int             ch0[2]   = {};     // where they start
    float           eps[2]   = {};
    float           scale[2] = {};
    float *         norm[2]  = {};     // [128, n_head, n_tok]
};
void ggml_cuda_gdn_rows_conv(const ggml_cuda_gdn_rows_conv_args & a, cudaStream_t stream);

// q8_0 matrix of 2048 columns times the tokens; its rows are the raw alphas and betas of the heads:
// gate = softplus(alpha + dt) * scale, beta = sigmoid(beta)
struct ggml_cuda_gdn_rows_gates_args {
    const char *       w      = nullptr;
    size_t             row    = 0;  // bytes
    const block_q8_1 * y      = nullptr;
    int64_t            y_s    = 0;  // blocks
    int                n_tok  = 0;
    int                n_head = 0;
    int                alpha0 = 0;  // the first row of the alphas and of the betas
    int                beta0  = 0;
    const float *      dt     = nullptr;
    const float *      scale  = nullptr;
    float *            gate   = nullptr;  // [n_head, n_tok]
    float *            beta   = nullptr;
};
void ggml_cuda_gdn_rows_gates(const ggml_cuda_gdn_rows_gates_args & a, cudaStream_t stream);

// out = x / rms(x) * w * sigmoid(z) for heads of 128, and its q8_1 copy
struct ggml_cuda_gdn_rows_out_args {
    const float * x      = nullptr;  // [128, n_head, n_tok]
    const float * w      = nullptr;  // [128]
    const float * z      = nullptr;  // [128*n_head], z_s floats from token to token
    int64_t       z_s    = 0;
    float         eps    = 0.0f;
    float *       out    = nullptr;  // [128, n_head, n_tok]
    block_q8_1 *  q8     = nullptr;
    int64_t       q8_ne10        = 0;
    int64_t       q8_ne10_padded = 0;
    int           n_head = 0;
    int           n_tok  = 0;
};
void ggml_cuda_gdn_rows_out(const ggml_cuda_gdn_rows_out_args & a, cudaStream_t stream);
