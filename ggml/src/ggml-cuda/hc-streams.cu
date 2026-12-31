#include "hc-streams.cuh"
#include "prompt-mma.cuh"

// Bit-identical to the launches it replaces: mul_mat_small_k (sums in the order of k), ADD, and rms_norm_f32<1024> with its
// multiplication. The empty asm keeps values opaque where the separate kernels read them from memory, so the compiler cannot contract
// across them. One block per token; thread t owns the columns t + c*1024, as in rms_norm_f32<1024>.
#define HC_STREAMS_BLOCK 1024
#define HC_STREAMS_NC    (GGML_CUDA_HC_STREAMS_N_EMBD / HC_STREAMS_BLOCK)

static __device__ __forceinline__ void hc_streams_opaque(float & v) {
#if defined(GGML_USE_HIP)
    asm volatile("" : "+v"(v));
#else
    asm volatile("" : "+f"(v));
#endif
}

static __device__ __forceinline__ float hc_streams_dot(const float * w, const float * v) {
    float acc = w[0] * v[0];
    hc_streams_opaque(acc);
    acc = fmaf(w[1], v[1], acc);
    acc = fmaf(w[2], v[2], acc);
    hc_streams_opaque(acc);
    return acc;
}

static __device__ __forceinline__ void hc_streams_store(float * row, int col, float v, bool f16) {
#if defined(GGML_USE_HIP)
    if (f16) {
        ((_Float16 *) row)[col] = pm_half(v);
        return;
    }
#endif
    row[col] = v;
}

// A block takes NT tokens. Every thread reads its columns of all of them before the first barrier and writes after it, so an output
// may lie on an input of the tokens of the same block. NR: inputs read from the streams (R246: 2, for the mixer and for the experts).
template <int NT, int NR>
static __global__ void __launch_bounds__(HC_STREAMS_BLOCK, 1) hc_streams_kernel(const ggml_cuda_hc_streams_args a, const int n_tok) {
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int tok  = blockIdx.x * NT;

    __shared__ float s_sum[NR][NT][HC_STREAMS_BLOCK / WARP_SIZE];

    float r[NR][3];
    float m[9];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        r[0][k] = a.r[k];
        if constexpr (NR == 2) {
            r[1][k] = a.r2[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        m[k] = a.mix != nullptr ? a.mix[k] : 0.0f;
    }

    float s[NT][HC_STREAMS_NC][3];
    float y[NR][NT][HC_STREAMS_NC];
    float scale[NR][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            scale[i][t] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < HC_STREAMS_NC; ++c) {
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                y[i][t][c] = 0.0f;
            }
            if (tok + t >= n_tok) {
                continue;
            }
            const int64_t f = (int64_t) (tok + t)*a.n_embd + tid + c*HC_STREAMS_BLOCK;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                s[t][c][k] = a.s[f*3 + k];
            }
            if (a.u != nullptr) {
                const float u = a.u[f];
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    float p = a.w[k] * u;
                    hc_streams_opaque(p);
                    s[t][c][k] = s[t][c][k] + p;
                    hc_streams_opaque(s[t][c][k]);
                }
            }
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                y[i][t][c] = hc_streams_dot(r[i], s[t][c]);
                scale[i][t] += y[i][t][c] * y[i][t][c];
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NR; ++i) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tmp  = block_reduce<block_reduce_method::SUM, HC_STREAMS_BLOCK>(scale[i][t], s_sum[i][t]);
            const float mean = tmp / a.n_embd;
            scale[i][t] = rsqrtf(mean + a.eps);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (tok + t >= n_tok) {
            break;
        }
#pragma unroll
        for (int c = 0; c < HC_STREAMS_NC; ++c) {
            const int     col = tid + c*HC_STREAMS_BLOCK;
            const int64_t f   = (int64_t) (tok + t)*a.n_embd + col;
            const float   v   = scale[0][t] * y[0][t][c] * a.norm[col];
            hc_streams_store(a.x_out + (f - col), col, v, a.x_half);
            if (a.q8 != nullptr) {
                ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(a.q8, f, a.q8_ne10, a.q8_ne10_padded), lane);
            }
            if constexpr (NR == 2) {
                const float v2 = scale[1][t] * y[1][t][c] * a.norm2[col];
                hc_streams_store(a.x2_out + (f - col), col, v2, a.x2_half);
                if (a.q8_2 != nullptr) {
                    ggml_cuda_q8_1_store_warp(v2, ggml_cuda_q8_1_block(a.q8_2, f, a.q8_2_ne10, a.q8_2_ne10_padded), lane);
                }
            }
            if (a.s_out != nullptr) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    a.s_out[f*3 + k] = s[t][c][k];
                }
            }
            if (a.m_out != nullptr) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    a.m_out[f*3 + k] = hc_streams_dot(m + k*3, s[t][c]);
                }
            }
        }
    }
}

template <int NR>
static void hc_streams_launch(const ggml_cuda_hc_streams_args & a, int n_tok, bool one_block, cudaStream_t stream) {
    if (n_tok == 1 || !one_block) {
        hc_streams_kernel<1, NR><<<n_tok, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else if (n_tok == 2) {
        hc_streams_kernel<2, NR><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else if (n_tok <= 4) {
        hc_streams_kernel<4, NR><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else {
        GGML_ASSERT(n_tok <= GGML_CUDA_HC_STREAMS_ONE_BLOCK);
        hc_streams_kernel<GGML_CUDA_HC_STREAMS_ONE_BLOCK, NR><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    }
}

void ggml_cuda_hc_streams(const ggml_cuda_hc_streams_args & a, int n_tok, bool one_block, cudaStream_t stream) {
    GGML_ASSERT(a.n_embd == GGML_CUDA_HC_STREAMS_N_EMBD);
    if (a.x2_out != nullptr) {
        hc_streams_launch<2>(a, n_tok, one_block, stream);
    } else {
        hc_streams_launch<1>(a, n_tok, one_block, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
