#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// R172 K19: one token, one sequence, d_conv 4: the SSM_CONV (+ bias + SILU) reads its window straight from the
// conv state (column j of channel c at st_in[c*in_sc + j*in_sj], d_conv-1 columns) and the new column x_new
// (x_new[c*x_new_stride]), and writes the shifted state to st_out[c*out_sc + j*out_sj] (the CONCAT and the
// conv-state CPY in the same launch). Strides in floats: 3, 1 for the token-major cells, 1, n_channels for the
// channels-first D148 replay history. false: shape not handled.
struct ggml_cuda_conv_state_io {
    const float * st_in;
    int64_t       in_sc;
    int64_t       in_sj;
    const float * x_new;
    int64_t       x_new_stride;
    float *       st_out;
    int64_t       out_sc;
    int64_t       out_sj;
};
bool ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst, const ggml_cuda_conv_state_io & io);

// R194: the same for a prompt batch of n_tok tokens: x_new is the first of n_tok rows of channels, x_new_stride apart.
// The window [d_conv-1 + n_tok, channels] is never built; its last n_tail columns go to st_out.
bool ggml_cuda_op_ssm_conv_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst,
        const ggml_cuda_conv_state_io & io, int64_t n_tok, int64_t n_tail);
