#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// R172 K19: one token, one sequence, d_conv 4: the SSM_CONV (+ bias + SILU) reads its window straight from the
// conv state st_in (d_conv-1 floats per channel) and the new column x_new (x_new[c*x_new_stride]), and writes the
// shifted state to st_out (the CONCAT and the conv-state CPY in the same launch). false: shape not handled.
bool ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst, const float * st_in, const float * x_new, int64_t x_new_stride, float * st_out);
