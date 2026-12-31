#include "gdp.cuh"
#include "prompt-mma.cuh"
#include "unary.cuh"

// keeps a value as it would be after a trip through memory: the compiler must not contract or reassociate across it
static __device__ __forceinline__ float gdp_opaque(float v) {
#if defined(GGML_USE_HIP)
    asm volatile("" : "+v"(v));
#else
    asm volatile("" : "+f"(v));
#endif
    return v;
}

// the factor of rms_norm_f32<256> for a row of `warps` warps, one value per thread: the sums of the warps are added by the lanes of
// each warp, lanes without a warp add zero
template <int warps>
static __device__ __forceinline__ float gdp_rms_scale(const float x, float * s_sum, const int ncols, const float eps) {
    const int lane = threadIdx.x % WARP_SIZE;
    float tmp = warp_reduce_sum(gdp_opaque(x * x));
    if (lane == 0) {
        s_sum[threadIdx.x / WARP_SIZE] = tmp;
    }
    __syncthreads();
    tmp = lane < warps ? s_sum[lane] : 0.0f;
    tmp = warp_reduce_sum(tmp);
    const float mean = tmp / ncols;
    return rsqrtf(mean + eps);
}

// one block per head and row: first the queries of a token, then its keys with the values of the same update and head
static __global__ void __launch_bounds__(GGML_CUDA_GDP_D, 1) gdp_inputs_kernel(const ggml_cuda_gdp_inputs_args a) {
    constexpr int d = GGML_CUDA_GDP_D;
    const int i     = threadIdx.x;
    const int rows  = a.h * (1 + a.r);
    const int tok   = blockIdx.x / rows;
    const int e     = blockIdx.x % rows;

    __shared__ float s_sum[d / WARP_SIZE];

    if (e < a.h) {
        const float x = a.q[tok*a.stride + e*d + i];
        const float s = gdp_rms_scale<d / WARP_SIZE>(x, s_sum, a.ncols, a.eps_q);
        const float y = gdp_opaque(s * x);
        for (int u = 0; u < a.r; ++u) {
            a.q_out[((int64_t) (tok*a.r + u)*a.h + e)*d + i] = u == a.r - 1 ? a.scale_q * y : 0.0f;
        }
    } else {
        const int     row = e - a.h;
        const int64_t out = ((int64_t) tok*a.r*a.h + row)*d + i;
        const float   v   = i < a.v ? a.u[tok*a.stride + row*a.v + i] : 0.0f;
        const float   x   = a.k[tok*a.stride + row*d + i];
        const float   s   = gdp_rms_scale<d / WARP_SIZE>(x, s_sum, a.ncols, a.eps_k);
        const float   y   = gdp_opaque(s * x);
        a.k_out[out] = a.scale_k * y;
        a.u_out[out] = v;
    }
}

void ggml_cuda_gdp_inputs(const ggml_cuda_gdp_inputs_args & a, int n_tok, cudaStream_t stream) {
    gdp_inputs_kernel<<<n_tok * a.h * (1 + a.r), GGML_CUDA_GDP_D, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// R242: a warp computes one row of d values, GDP_PROMPT_TOK tokens one after the other, a lane 4 values of it (2 of u)
static constexpr int GDP_PROMPT_TOK   = 32;
static constexpr int GDP_PROMPT_WARPS = 8;

template <ggml_cuda_gdp_part part>
static __global__ void __launch_bounds__(GDP_PROMPT_WARPS * WARP_SIZE, 1) gdp_prompt_kernel(const ggml_cuda_gdp_prompt_args a) {
    constexpr int d = GGML_CUDA_GDP_D;
    constexpr int n = part == GGML_CUDA_GDP_U ? GGML_CUDA_GDP_V : d;
    constexpr int P = n / WARP_SIZE;
    static_assert(d / WARP_SIZE == 4, "the sum of a row");
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = blockIdx.x * GDP_PROMPT_WARPS + threadIdx.x / WARP_SIZE;
    if (row >= a.rows) {
        return;
    }
    const int     t0  = blockIdx.y * GDP_PROMPT_TOK;
    const int     n_t = min(GDP_PROMPT_TOK, a.n_tok - t0);
    const int64_t c   = (int64_t) a.rows * n;

    float w[P][4];
    float x[P][4];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int64_t col = (int64_t) row * n + p * WARP_SIZE + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[p][j] = a.w[col * 4 + j];
        }
        x[p][0] = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int s = t0 + j;  // column of the window
            x[p][j + 1] = s < 3 ? a.win[col * 3 + s] : a.m[(s - 3) * c + col];
        }
    }
    for (int i = 0; i < n_t; ++i) {
        const int64_t t = t0 + i;
        float y[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            x[p][0] = x[p][1];
            x[p][1] = x[p][2];
            x[p][2] = x[p][3];
            x[p][3] = a.m[t * c + (int64_t) row * n + p * WARP_SIZE + lane];
            float sumf;
            {
                // as ssm_conv_prompt_f32
#pragma clang fp reassociate(off)
                sumf = x[p][0] * w[p][0];
                sumf = fmaf(x[p][1], w[p][1], sumf);
                sumf = fmaf(x[p][2], w[p][2], sumf);
                sumf = fmaf(x[p][3], w[p][3], sumf);
            }
            y[p] = gdp_opaque(ggml_cuda_op_silu_single(gdp_opaque(sumf)));
        }
        if constexpr (part == GGML_CUDA_GDP_U) {
            float * out = a.out + (t * a.rows + row) * d + lane;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                out[p * WARP_SIZE] = y[p];
            }
            if (a.zeros) {
#pragma unroll
                for (int p = P; p < d / WARP_SIZE; ++p) {
                    out[p * WARP_SIZE] = 0.0f;
                }
            }
        } else {
            // gdp_rms_scale: the sums of the warps of a block, added by its lanes 0 to 3
            float s[P];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                s[p] = gdp_opaque(warp_reduce_sum(gdp_opaque(y[p] * y[p])));
            }
            const float sum  = gdp_opaque(gdp_opaque(s[0] + s[2]) + gdp_opaque(s[1] + s[3]));
            const float mean = sum / a.ncols;
            const float f    = rsqrtf(mean + a.eps);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const float z = a.scale * gdp_opaque(f * y[p]);
                if constexpr (part == GGML_CUDA_GDP_K) {
                    a.out[(t * a.rows + row) * d + p * WARP_SIZE + lane] = z;
                } else {
                    for (int u = a.zeros ? 0 : a.r - 1; u < a.r; ++u) {
                        a.out[((t * a.r + u) * a.rows + row) * d + p * WARP_SIZE + lane] = u == a.r - 1 ? z : 0.0f;
                    }
                }
            }
        }
    }
}

void ggml_cuda_gdp_prompt(const ggml_cuda_gdp_prompt_args & a, ggml_cuda_gdp_part part, cudaStream_t stream) {
    const dim3 grid((a.rows + GDP_PROMPT_WARPS - 1) / GDP_PROMPT_WARPS, (a.n_tok + GDP_PROMPT_TOK - 1) / GDP_PROMPT_TOK);
    constexpr int block = GDP_PROMPT_WARPS * WARP_SIZE;
    switch (part) {
        case GGML_CUDA_GDP_Q: gdp_prompt_kernel<GGML_CUDA_GDP_Q><<<grid, block, 0, stream>>>(a); break;
        case GGML_CUDA_GDP_K: gdp_prompt_kernel<GGML_CUDA_GDP_K><<<grid, block, 0, stream>>>(a); break;
        case GGML_CUDA_GDP_U: gdp_prompt_kernel<GGML_CUDA_GDP_U><<<grid, block, 0, stream>>>(a); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// one block, which reads everything before it writes: the outputs may lie anywhere on the inputs
static __global__ void gdp_gates_kernel(const ggml_cuda_gdp_gates_args a, const int n) {
    constexpr int loops = GGML_CUDA_GDP_GATES_MAX / 256;
    float g[loops];
    float b[loops];
    const int per_tok = a.h * a.r;
#pragma unroll
    for (int l = 0; l < loops; ++l) {
        const int i = threadIdx.x + l*256;
        g[l] = 0.0f;
        b[l] = 0.0f;
        if (i < n) {
            const int tok = i / per_tok;
            const int e   = i % per_tok;
            if (e < a.h) {
                const float x = a.bias != nullptr ? gdp_opaque(a.alpha[tok*a.h + e] + a.bias[e]) : a.alpha[tok*a.h + e];
                const float s = (x > 20.0f) ? x : logf(1.0f + expf(x));  // op_softplus
                g[l] = gdp_opaque(s) * a.a[e];
            }
            b[l] = 1.0f / (1.0f + expf(-a.beta[i]));  // op_sigmoid
        }
        g[l] = gdp_opaque(g[l]);
        b[l] = gdp_opaque(b[l]);
    }
    __syncthreads();
#pragma unroll
    for (int l = 0; l < loops; ++l) {
        const int i = threadIdx.x + l*256;
        if (i < n) {
            a.g_out[i] = g[l];
            a.b_out[i] = b[l];
        }
    }
}

void ggml_cuda_gdp_gates(const ggml_cuda_gdp_gates_args & a, int n_tok, cudaStream_t stream) {
    const int n = a.h * a.r * n_tok;
    GGML_ASSERT(n <= GGML_CUDA_GDP_GATES_MAX);
    gdp_gates_kernel<<<1, 256, 0, stream>>>(a, n);
    CUDA_CHECK(cudaGetLastError());
}

// One block takes NT tokens, warp w head w of each of them, a lane two values of the row. The block reads everything before it writes,
// so dst may lie anywhere on the inputs of the same block. The sums of a row are added as in gdp_rms_scale.
template <int NT>
static __global__ void gdp_output_kernel(const ggml_cuda_gdp_output_args a, const int n_tok) {
    constexpr int v     = GGML_CUDA_GDP_V;
    constexpr int parts = v / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int e    = threadIdx.x / WARP_SIZE;

    float y[NT][parts];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = blockIdx.x*NT + t;
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            const int i = p*WARP_SIZE + lane;
            float x = 0.0f;
            if (tok < n_tok) {
                // one expression, as in unary_gated_op_kernel<op_silu>, which the compiler reorders
                x = ggml_cuda_op_silu_single(a.gate[((int64_t) tok*a.h + e)*v + i]) * a.x[tok*a.x_s2 + e*a.x_s1 + i];
            }
            x = gdp_opaque(x);
            const float tmp = warp_reduce_sum(gdp_opaque(x * x));
            if (lane == p) {
                sum = tmp;
            }
            y[t][p] = x;
        }
        sum = warp_reduce_sum(sum);
        const float mean = sum / a.ncols;
        const float s    = rsqrtf(mean + a.eps);
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            y[t][p] = gdp_opaque(gdp_opaque(s * y[t][p]) * a.norm[e*v + p*WARP_SIZE + lane]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = blockIdx.x*NT + t;
        if (tok >= n_tok) {
            break;
        }
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            const int64_t f = ((int64_t) tok*a.h + e)*v + p*WARP_SIZE + lane;
#if defined(GGML_USE_HIP)
            if (a.dst_half) {
                const int64_t row = (int64_t) tok*a.h*v;
                ((_Float16 *) (a.dst + row))[f - row] = pm_half(y[t][p]);
                continue;
            }
#endif
            a.dst[f] = y[t][p];
            if (a.q8 != nullptr) {
                ggml_cuda_q8_1_store_warp(y[t][p], ggml_cuda_q8_1_block(a.q8, f, a.q8_ne10, a.q8_ne10_padded), lane);
            }
        }
    }
}

void ggml_cuda_gdp_output(const ggml_cuda_gdp_output_args & a, int n_tok, bool one_block, cudaStream_t stream) {
    const int block = a.h * WARP_SIZE;
    GGML_ASSERT(block <= 1024);
    if (n_tok == 1 || !one_block) {
        gdp_output_kernel<1><<<n_tok, block, 0, stream>>>(a, n_tok);
    } else if (n_tok == 2) {
        gdp_output_kernel<2><<<1, block, 0, stream>>>(a, n_tok);
    } else if (n_tok <= 4) {
        gdp_output_kernel<4><<<1, block, 0, stream>>>(a, n_tok);
    } else {
        GGML_ASSERT(n_tok <= GGML_CUDA_GDP_ONE_BLOCK);
        gdp_output_kernel<GGML_CUDA_GDP_ONE_BLOCK><<<1, block, 0, stream>>>(a, n_tok);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void multi_copy_kernel(const ggml_cuda_multi_copy_args a) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a.end[a.n - 1]) {
        return;
    }
    int s = 0;
    while (i >= a.end[s]) {
        ++s;
    }
    const int k = i - (s > 0 ? a.end[s - 1] : 0);
    ((uint4 *) a.dst[s])[k] = ((const uint4 *) a.src[s])[k];
}

void ggml_cuda_multi_copy(const ggml_cuda_multi_copy_args & a, cudaStream_t stream) {
    GGML_ASSERT(a.n > 0 && a.n <= ggml_cuda_multi_copy_args::MAX);
    multi_copy_kernel<<<(a.end[a.n - 1] + 255) / 256, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
