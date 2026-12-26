#include "ssm-conv.cuh"
#include "unary.cuh"

// R172 K19 (fused_state, one token, one sequence): src0 is not read. The d_conv - 1 state columns of channel c come
// from st_in[c*in_sc + j*in_sj], the new column from x_new[c*x_new_stride], and the shifted state goes to
// st_out[c*out_sc + j*out_sj] (the CONCAT and the CPY of the conv-state update). st_in and st_out may be the same
// cells (same strides): a thread reads its channel before it writes it, so neither is __restrict__.
template <bool apply_silu, size_t split_d_inner, size_t d_conv, bool fused_state = false>
static __global__ void ssm_conv_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                    const float * __restrict__ bias,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * __restrict__ dst, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t, const float * st_in = nullptr,
                                    const float * x_new = nullptr, const int x_new_stride = 0, float * st_out = nullptr,
                                    const int in_sc = 0, const int in_sj = 0, const int out_sc = 0, const int out_sj = 0) {
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    if constexpr (fused_state) {
        static_assert(d_conv == 4, "K19 handles d_conv 4");
        GGML_UNUSED(n_t);
        const int   c  = bidy * split_d_inner + tid;
        const float x0 = st_in[c * in_sc];
        const float x1 = st_in[c * in_sc + in_sj];
        const float x2 = st_in[c * in_sc + 2 * in_sj];
        const float x3 = x_new[c * x_new_stride];
        st_out[c * out_sc]              = x1;
        st_out[c * out_sc + out_sj]     = x2;
        st_out[c * out_sc + 2 * out_sj] = x3;
        float sumf;
        {
            // the order the generic kernel compiles to for its first token under -ffast-math (gfx1201 ISA of
            // ssm_conv_f32<*, 128, 4>: fma(x3, w3, b), then taps 1, 2, 0); any other order changes the result
#pragma clang fp reassociate(off)
            sumf = fmaf(x3, w[3], b);
            sumf = fmaf(x1, w[1], sumf);
            sumf = fmaf(x2, w[2], sumf);
            sumf = fmaf(x0, w[0], sumf);
        }
        y_block[tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        return;
    }

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            ssm_conv_f32<apply_silu, threads, kNC><<<blocks, threads, 0, stream>>>(src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1,
                                                                       dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 3: launch_kernel(std::integral_constant<int, 3>{}); break;
        case 4: launch_kernel(std::integral_constant<int, 4>{}); break;
        case 5: launch_kernel(std::integral_constant<int, 5>{}); break;
        case 9: launch_kernel(std::integral_constant<int, 9>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 9 right now.");
    }
}

bool ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst, const ggml_cuda_conv_state_io & io) {
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const struct ggml_tensor * out  = silu_dst != nullptr ? silu_dst : dst;
    const struct ggml_tensor * bias = bias_add_node != nullptr ?
        (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;
    const int64_t nc = src1->ne[0];
    const int64_t nr = dst->src[0]->ne[1];
    const int     threads = 128;
    if (nc != 4 || out->ne[1] != 1 || out->ne[2] != 1 || nr % threads != 0 || out->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) || out->ne[0] != nr ||
            (bias_add_node != nullptr && silu_dst == nullptr) ||
            (bias != nullptr && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != nr)) ||
            io.in_sc < 0 || io.in_sj < 0 || io.out_sc < 0 || io.out_sj < 0 || io.x_new_stride < 0 ||
            (nr - 1)*io.in_sc + 2*io.in_sj > INT32_MAX || (nr - 1)*io.out_sc + 2*io.out_sj > INT32_MAX ||
            (nr - 1)*io.x_new_stride > INT32_MAX) {
        return false;
    }
    const dim3 blocks(1, nr / threads, 1);
    const float * bias_d = bias != nullptr ? (const float *) bias->data : nullptr;
    if (silu_dst != nullptr) {
        ssm_conv_f32<true, threads, 4, true><<<blocks, threads, 0, ctx.stream()>>>(nullptr, (const float *) src1->data,
            bias_d, 0, 0, 0, src1->nb[1], (float *) out->data, out->nb[0], out->nb[1], out->nb[2], 1,
            io.st_in, io.x_new, (int) io.x_new_stride, io.st_out, (int) io.in_sc, (int) io.in_sj, (int) io.out_sc,
            (int) io.out_sj);
    } else {
        ssm_conv_f32<false, threads, 4, true><<<blocks, threads, 0, ctx.stream()>>>(nullptr, (const float *) src1->data,
            bias_d, 0, 0, 0, src1->nb[1], (float *) out->data, out->nb[0], out->nb[1], out->nb[2], 1,
            io.st_in, io.x_new, (int) io.x_new_stride, io.st_out, (int) io.in_sc, (int) io.in_sj, (int) io.out_sc,
            (int) io.out_sj);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// R194: a block computes SSM_CONV_PROMPT_TOK tokens of SSM_CONV_PROMPT_CH channels, reading and writing whole pieces of rows
constexpr int SSM_CONV_PROMPT_CH  = 256;
constexpr int SSM_CONV_PROMPT_TOK = 16;

template <bool apply_silu>
static __global__ void __launch_bounds__(SSM_CONV_PROMPT_CH) ssm_conv_prompt_f32(const float * __restrict__ st_in, const int64_t in_sc,
        const int64_t in_sj, const float * __restrict__ x_new, const int64_t x_stride, const char * __restrict__ weight, const size_t w_nb1,
        float * __restrict__ dst, const int64_t dst_stride, const int64_t n_ch, const int64_t n_tok) {
    const int64_t c = (int64_t) blockIdx.x * SSM_CONV_PROMPT_CH + threadIdx.x;
    if (c >= n_ch) {
        return;
    }
    const int64_t t0 = (int64_t) blockIdx.y * SSM_CONV_PROMPT_TOK;
    const int     n  = (int) min((int64_t) SSM_CONV_PROMPT_TOK, n_tok - t0);

    const float * wc = (const float *) (weight + c * w_nb1);
    float w[4];
    float x[4] = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        w[j] = wc[j];
    }
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const int64_t q = t0 + j;  // column of the window
        x[j + 1] = q < 3 ? st_in[c * in_sc + q * in_sj] : x_new[(q - 3) * x_stride + c];
    }
    for (int i = 0; i < n; i++) {
        x[0] = x[1];
        x[1] = x[2];
        x[2] = x[3];
        x[3] = x_new[(t0 + i) * x_stride + c];
        float sumf;
        {
            // the order of ssm_conv_long_token_f32 as compiled, see the note on the one-token kernel above
#pragma clang fp reassociate(off)
            sumf = x[0] * w[0];
            sumf = fmaf(x[1], w[1], sumf);
            sumf = fmaf(x[2], w[2], sumf);
            sumf = fmaf(x[3], w[3], sumf);
        }
        dst[(t0 + i) * dst_stride + c] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

static __global__ void ssm_conv_prompt_tail(const float * __restrict__ x_last, const int64_t x_stride, float * __restrict__ st_out,
        const int64_t out_sc, const int64_t out_sj, const int64_t n_ch) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t j = blockIdx.y;
    if (c < n_ch) {
        st_out[c * out_sc + j * out_sj] = x_last[j * x_stride + c];
    }
}

bool ggml_cuda_op_ssm_conv_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst,
        const ggml_cuda_conv_state_io & io, int64_t n_tok, int64_t n_tail) {
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * out  = silu_dst != nullptr ? silu_dst : dst;
    const int64_t       n_ch = out->ne[0];
    if (src1->ne[0] != 4 || src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) || src1->ne[1] != n_ch ||
            out->type != GGML_TYPE_F32 || out->ne[1] != n_tok || out->ne[2] != 1 || out->ne[3] != 1 || n_tail > n_tok ||
            !ggml_is_contiguous(out)) {
        return false;
    }
    const dim3 grid((n_ch + SSM_CONV_PROMPT_CH - 1) / SSM_CONV_PROMPT_CH, (n_tok + SSM_CONV_PROMPT_TOK - 1) / SSM_CONV_PROMPT_TOK);
    const auto launch = [&](auto silu) {
        ssm_conv_prompt_f32<decltype(silu)::value><<<grid, SSM_CONV_PROMPT_CH, 0, ctx.stream()>>>(io.st_in, io.in_sc, io.in_sj,
            io.x_new, io.x_new_stride, (const char *) src1->data, src1->nb[1],
            (float *) out->data, n_ch, n_ch, n_tok);
    };
    if (silu_dst != nullptr) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    // after the convolution: the new state may replace the one it has read
    ssm_conv_prompt_tail<<<dim3((n_ch + 255) / 256, n_tail), 256, 0, ctx.stream()>>>(io.x_new + (n_tok - n_tail) * io.x_new_stride,
        io.x_new_stride, io.st_out, io.out_sc, io.out_sj, n_ch);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
