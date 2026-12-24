#include "hc-streams.cuh"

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

// A block takes NT tokens. Every thread reads its columns of all of them before the first barrier and writes after it, so an output
// may lie on an input of the tokens of the same block.
template <int NT>
static __global__ void __launch_bounds__(HC_STREAMS_BLOCK, 1) hc_streams_kernel(const ggml_cuda_hc_streams_args a, const int n_tok) {
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int tok  = blockIdx.x * NT;

    __shared__ float s_sum[NT][HC_STREAMS_BLOCK / WARP_SIZE];

    float r[3];
    float m[9];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        r[k] = a.r[k];
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        m[k] = a.mix != nullptr ? a.mix[k] : 0.0f;
    }

    float s[NT][HC_STREAMS_NC][3];
    float y[NT][HC_STREAMS_NC];
    float scale[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float tmp = 0.0f;
#pragma unroll
        for (int c = 0; c < HC_STREAMS_NC; ++c) {
            y[t][c] = 0.0f;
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
            y[t][c] = hc_streams_dot(r, s[t][c]);
            tmp += y[t][c] * y[t][c];
        }
        scale[t] = tmp;
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float tmp  = block_reduce<block_reduce_method::SUM, HC_STREAMS_BLOCK>(scale[t], s_sum[t]);
        const float mean = tmp / a.n_embd;
        scale[t] = rsqrtf(mean + a.eps);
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
            const float   v   = scale[t] * y[t][c] * a.norm[col];
            a.x_out[f] = v;
            if (a.q8 != nullptr) {
                ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(a.q8, f, a.q8_ne10, a.q8_ne10_padded), lane);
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

void ggml_cuda_hc_streams(const ggml_cuda_hc_streams_args & a, int n_tok, bool one_block, cudaStream_t stream) {
    GGML_ASSERT(a.n_embd == GGML_CUDA_HC_STREAMS_N_EMBD);
    if (n_tok == 1 || !one_block) {
        hc_streams_kernel<1><<<n_tok, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else if (n_tok == 2) {
        hc_streams_kernel<2><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else if (n_tok <= 4) {
        hc_streams_kernel<4><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    } else {
        GGML_ASSERT(n_tok <= GGML_CUDA_HC_STREAMS_ONE_BLOCK);
        hc_streams_kernel<GGML_CUDA_HC_STREAMS_ONE_BLOCK><<<1, HC_STREAMS_BLOCK, 0, stream>>>(a, n_tok);
    }
    CUDA_CHECK(cudaGetLastError());
}
