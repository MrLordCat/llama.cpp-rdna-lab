// R199: see gdn-rows.cuh

#include "gdn-rows.cuh"

#if defined(GGML_USE_HIP)

#include "lane-dot.cuh"
#include "q8-reuse.cuh"
#include "unary.cuh"

constexpr int GDN_ROWS_HEAD = 128;

// The sums below are added in the order of the kernels of the nodes, as compiled under -ffast-math, and give their bits. A graph
// with rollback snapshots gets the convolution fused and one without them does not, yet both have to write the same text
// (the zero-draft check of the gate).

// 1 / rms of the 128 values of a workgroup, one per thread, for NT tokens: the block_reduce of rms_norm_f32<256>
template <int NT>
static __device__ __forceinline__ void gdn_rows_rms(const float (&v)[NT], const float eps, float (&r)[NT]) {
    __shared__ float part[NT][GDN_ROWS_HEAD / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float s;
        {
#pragma clang fp contract(off)
            s = v[t] * v[t];  // rounded before the first addition, there the loop over the columns keeps them apart
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            part[t][threadIdx.x / WARP_SIZE] = s;
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma clang fp reassociate(off)
        r[t] = rsqrtf(((part[t][0] + part[t][2]) + (part[t][1] + part[t][3])) / GDN_ROWS_HEAD + eps);
    }
}

template <int NT>
static __global__ void __launch_bounds__(GDN_ROWS_HEAD, 1) gdn_rows_conv_kernel(const ggml_cuda_gdn_rows_conv_args a) {
    const int c = blockIdx.x * GDN_ROWS_HEAD + threadIdx.x;

    float v[3 + NT], w[4], o[NT], r[NT];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        v[j] = a.hist[c + (a.cols != nullptr ? a.cols[j] : j) * a.hist_s];
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        v[3 + t] = a.x[c + t * a.x_s];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        w[j] = a.w[4 * c + j];
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float s;
        {
#pragma clang fp reassociate(off)
            if (t == 0) {
                s = v[3] * w[3];
                s = fmaf(v[1], w[1], s);
                s = fmaf(v[2], w[2], s);
                s = fmaf(v[0], w[0], s);
            } else {
                s = v[t] * w[0];
                s = fmaf(v[t + 1], w[1], s);
                s = fmaf(v[t + 2], w[2], s);
                s = fmaf(v[t + 3], w[3], s);
            }
        }
        o[t] = ggml_cuda_op_silu_single(s);
    }

    int part = -1;
    for (int p = 0; p < 2; p++) {
        if (c >= a.ch0[p] && c < a.ch0[p] + a.n_head * GDN_ROWS_HEAD) {
            part = p;
        }
    }
    gdn_rows_rms(o, part < 0 ? 1.0f : a.eps[part], r);  // with the barrier between the reads and the writes

    const int first = 3 + NT - a.n_dst;
#pragma unroll
    for (int j = 0; j < 3 + NT; j++) {
        if (j >= first) {
            a.cells[c + (int64_t) (j - first) * a.n_ch] = v[j];
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        a.out[c + (int64_t) t * a.n_ch] = o[t];
    }
    if (part >= 0) {
#pragma unroll
        for (int t = 0; t < NT; t++) {
#pragma clang fp reassociate(off)
            a.norm[part][c - a.ch0[part] + t * a.n_head * GDN_ROWS_HEAD] = (o[t] * r[t]) * a.scale[part];
        }
    }
}

constexpr int GDN_ROWS_NW = 8;  // rows of a workgroup, a warp each

template <int NT>
static __global__ void __launch_bounds__(GDN_ROWS_NW * WARP_SIZE, 1) gdn_rows_gates_kernel(const ggml_cuda_gdn_rows_gates_args a) {
    const int lane = threadIdx.x;
    const int r    = blockIdx.x * GDN_ROWS_NW + threadIdx.y;
    if (r >= 2 * a.n_head) {
        return;
    }
    const bool alpha = r < a.n_head;
    const int  h     = alpha ? r : r - a.n_head;
    ggml_cuda_lane_w<GGML_TYPE_Q8_0> w;
    w.load(a.w + ((alpha ? a.alpha0 : a.beta0) + h) * a.row, lane);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        ggml_cuda_lane_y y;
        ggml_cuda_lane_load_y<GGML_TYPE_Q8_0>(y, a.y + t * a.y_s, lane);
        const float v = warp_reduce_sum(w.dot(y));
        if (lane == 0) {
            if (alpha) {
                const float s = v + a.dt[h];
                a.gate[t * a.n_head + h] = (s > 20.0f ? s : logf(1.0f + expf(s))) * a.scale[h];  // op_softplus of unary.cu
            } else {
                a.beta[t * a.n_head + h] = 1.0f / (1.0f + expf(-v));
            }
        }
    }
}

static __global__ void __launch_bounds__(GDN_ROWS_HEAD, 1) gdn_rows_out_kernel(const ggml_cuda_gdn_rows_out_args a) {
    const int     i = blockIdx.x * GDN_ROWS_HEAD + threadIdx.x;
    const int64_t f = (int64_t) blockIdx.y * a.n_head * GDN_ROWS_HEAD + i;
    const float   v[1] = { a.x[f] };
    const float   z    = a.z[blockIdx.y * a.z_s + i];
    float         r[1];
    gdn_rows_rms(v, a.eps, r);
    float n, g = 1.0f / (1.0f + expf(-z));
    {
#pragma clang fp reassociate(off)
        n = (v[0] * r[0]) * a.w[threadIdx.x];
    }
    asm volatile("" : "+v"(n), "+v"(g));  // or the product with 1/(1 + e) becomes a division
    const float o = n * g;
    a.out[f] = o;
    if (a.q8 != nullptr) {
        ggml_cuda_q8_1_store_warp(o, ggml_cuda_q8_1_block(a.q8, f, a.q8_ne10, a.q8_ne10_padded), threadIdx.x % WARP_SIZE);
    }
}

template <typename F>
static void gdn_rows_tokens(const int n_tok, F && f) {
    switch (n_tok) {
        case 2: f(std::integral_constant<int, 2>()); break;
        case 3: f(std::integral_constant<int, 3>()); break;
        case 4: f(std::integral_constant<int, 4>()); break;
        case 5: f(std::integral_constant<int, 5>()); break;
        case 6: f(std::integral_constant<int, 6>()); break;
        case 7: f(std::integral_constant<int, 7>()); break;
        case 8: f(std::integral_constant<int, 8>()); break;
        default: GGML_ABORT("gdn rows: %d tokens", n_tok);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gdn_rows_conv(const ggml_cuda_gdn_rows_conv_args & a, cudaStream_t stream) {
    GGML_ASSERT(a.n_ch % GDN_ROWS_HEAD == 0 && a.n_dst >= 0 && a.n_dst <= 3 + a.n_tok);
    gdn_rows_tokens(a.n_tok, [&](auto n) {
        gdn_rows_conv_kernel<decltype(n)::value><<<a.n_ch / GDN_ROWS_HEAD, GDN_ROWS_HEAD, 0, stream>>>(a);
    });
}

void ggml_cuda_gdn_rows_gates(const ggml_cuda_gdn_rows_gates_args & a, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, GDN_ROWS_NW);
    gdn_rows_tokens(a.n_tok, [&](auto n) {
        gdn_rows_gates_kernel<decltype(n)::value><<<(2 * a.n_head + GDN_ROWS_NW - 1) / GDN_ROWS_NW, block, 0, stream>>>(a);
    });
}

void ggml_cuda_gdn_rows_out(const ggml_cuda_gdn_rows_out_args & a, cudaStream_t stream) {
    gdn_rows_out_kernel<<<dim3(a.n_head, a.n_tok), GDN_ROWS_HEAD, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

#endif // GGML_USE_HIP
