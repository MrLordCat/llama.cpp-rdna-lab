#include "hc-prompt.cuh"
#include "prompt-mma.cuh"

#if defined(GGML_USE_HIP)

constexpr int   HP_D  = 2048;   // n_embd
constexpr int   HP_S  = 4;      // streams
constexpr int   HP_LO = 256;
constexpr int   HP_T  = 64;     // tokens per workgroup
constexpr int   HP_G  = HP_T / 16;
constexpr float HP_W  = 64.0f;  // the weights are multiplied by this to stay clear of the f16 denormals

bool ggml_hc_prompt_shape_ok(const ggml_hc_prompt_call & c) {
    return c.n_embd == HP_D && c.hc == HP_S && c.n_lo == HP_LO && c.n_down >= HP_LO && c.n_down <= HP_LO + 16;
}

// One token per workgroup, a thread has eight columns of all streams
template <bool has_post>
static __global__ void __launch_bounds__(256) hc_prompt_norm_kernel(const ggml_hc_prompt_call c) {
    static_assert(HP_D == 256 * 8, "a thread has eight columns");
    const int    i   = threadIdx.x;
    const size_t tok = blockIdx.x;
    __shared__ float s_sum[HP_S][8];

    pm_f8 b = 0.0f;
    const float * post = nullptr;
    if constexpr (has_post) {
        b    = pm_load<pm_f8>((const float *) (c.block_out + tok * c.block_out_stride) + i * 8);
        post = (const float *) (c.post + tok * c.post_stride);
    }
    pm_f8 v[HP_S];
#pragma unroll
    for (int s = 0; s < HP_S; s++) {
        const size_t at = (tok * HP_S + s) * HP_D + i * 8;
        v[s] = pm_load<pm_f8>(c.res + at);
        if constexpr (has_post) {
            v[s] += b * (c.post_out * (1.0f / (1.0f + expf(-(c.post_in * post[s])))));
            pm_store(c.res_out + at, v[s]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            sum += v[s][k] * v[s][k];
        }
        sum = warp_reduce_sum(sum);
        if (i % 32 == 0) {
            s_sum[s][i / 32] = sum;
        }
    }
    __syncthreads();
    pm_h8 * xn = (pm_h8 *) c.xn + tok * (HP_S * HP_D / 8);
#pragma unroll
    for (int s = 0; s < HP_S; s++) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            sum += s_sum[s][k];
        }
        const float scale = rsqrtf(sum / HP_D + c.eps);
        xn[s * (HP_D / 8) + i] = pm_half8(v[s] * scale * pm_load<pm_f8>(c.w_norm + s * HP_D + i * 8));
    }
}

// Eight weights of a q8_0 block row: the bytes of a lane (half: the first or second 16 of the block)
struct hp_q8 {
    float d;
    uint2 q[2];
    __device__ __forceinline__ void load(const char * b, int side) {
        d    = (float) pm_load<_Float16>(b) * HP_W;
        q[0] = pm_load<uint2>(b + 2 + side * 8);
        q[1] = pm_load<uint2>(b + 18 + side * 8);
    }
    __device__ __forceinline__ pm_h8 get(int half) const {
        return pm_bytes(q[half].x ^ 0x80808080u, q[half].y ^ 0x80808080u, -128.0f, d, 0.0f);
    }
};

constexpr size_t HP_B = sizeof(block_q8_0);

// blockIdx.x: 64 tokens. The warps 0-7 have 32 rows of w_down each, the last one the inject rows. The activations and the
// weights of a round of 128 columns are requested one round ahead: there are few workgroups to hide the latency. The shared
// memory holds the activations as the tiles that a warp reads: row by row, 16 lanes would meet in the same banks
static __global__ void __launch_bounds__(288) hc_prompt_down_kernel(const char * __restrict__ w, const pm_h8 * __restrict__ xn, pm_h8 * __restrict__ lo, float * __restrict__ down,
        const float lo_scale, const int n_down, const int n_tok) {
    constexpr int N_COL = HP_D * HP_S, N_K = 128, N_B = N_K / 32;
    __shared__ pm_h8 sx[HP_G][N_K / 16][32];
    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16, warp = threadIdx.x / 32;
    const int t0   = blockIdx.x * HP_T, n = min(HP_T, n_tok - t0);
    const int r0   = warp * 32;
    const int n_r  = warp < HP_LO / 32 ? 2 : 1;
    const size_t nb_row = (size_t) (N_COL / 32) * HP_B;
    // the rows behind the last one are computed with other weights and dropped, and so are the tokens behind the last one
    const char *  wr[2] = { w + min(r0 + row, n_down - 1) * nb_row, w + min(r0 + 16 + row, n_down - 1) * nb_row };
    const int     xt = warp % 8 / 2, xc = warp % 2 * 4;  // the four tiles that a warp brings
    const pm_h8 * xr = xn + (size_t) (t0 + min(xt * 16 + row, n - 1)) * (N_COL / 8) + xc * 2 + side;

    struct round_data {
        hp_q8 q[2][N_B];
        pm_h8 x[4];
    };
    const auto fetch = [&](round_data & r, int k) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r.x[i] = xr[k * (N_K / 8) + i * 2];
        }
#pragma unroll
        for (int j = 0; j < 2 * N_B; j++) {
            r.q[j / N_B][j % N_B].load(wr[j / N_B] + (k * N_B + j % N_B) * HP_B, side);
        }
    };

    pm_f8 acc[2][HP_G] = {};
    round_data next;
    fetch(next, 0);
    for (int k = 0; k < N_COL / N_K; k++) {
        const round_data cur = next;
        pm_sync_shared();
        if (warp < 8) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                sx[xt][xc + i][lane] = cur.x[i];
            }
        }
        pm_sync_shared();
        if (k + 1 < N_COL / N_K) {
            fetch(next, k + 1);
        }
#pragma unroll
        for (int b = 0; b < N_B; b++) {
            pm_h8 a[2][HP_G];
#pragma unroll
            for (int i = 0; i < 2 * HP_G; i++) {
                a[i / HP_G][i % HP_G] = sx[i % HP_G][b * 2 + i / HP_G][lane];
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const pm_h8 v0 = cur.q[0][b].get(h), v1 = cur.q[1][b].get(h);
#pragma unroll
                for (int t = 0; t < HP_G; t++) {
                    pm_mma(acc[0][t], v0, a[h][t]);
                    pm_mma(acc[1][t], v1, a[h][t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < HP_G; t++) {
        const int tok = t * 16 + row;
        if (tok < n) {
            if (n_r == 2) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    pm_f8 y;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const float v = acc[j][t][k] * (lo_scale / HP_W);
                        y[k] = v / (1.0f + expf(-v));
                    }
                    lo[(size_t) (t0 + tok) * (HP_LO / 8) + (r0 + j * 16) / 8 + side] = pm_half8(y);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int r = HP_LO + side * 8 + k;
                    if (r < n_down) {
                        down[(size_t) (t0 + tok) * n_down + r] = acc[0][t][k] * (1.0f / HP_W);
                    }
                }
            }
        }
    }
}

// blockIdx.x: 128 columns of the streams, blockIdx.y: 64 tokens. A warp has 16 columns of all streams
static __global__ void __launch_bounds__(256) hc_prompt_mix_kernel(const char * __restrict__ w, const pm_h8 * __restrict__ xn, const pm_h8 * __restrict__ lo, float * __restrict__ mixed,
        const float mix_scale, const int n_tok) {
    __shared__ pm_h8 sl[HP_G][HP_LO / 16][32];
    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16, warp = threadIdx.x / 32;
    const int t0   = blockIdx.y * HP_T, n = min(HP_T, n_tok - t0);
    const int i0   = blockIdx.x * 128 + warp * 16;
    const size_t nb_row = (size_t) (HP_LO / 32) * HP_B;
    const pm_h8 * lr = lo + (size_t) (t0 + min(warp / 2 * 16 + row, n - 1)) * (HP_LO / 8) + warp % 2 * 16 + side;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        sl[warp / 2][warp % 2 * 8 + i][lane] = lr[i * 2];
    }
    __syncthreads();

    pm_f8 acc[HP_S][HP_G] = {};
#pragma unroll
    for (int g = 0; g < 4; g++) {
        hp_q8 q[HP_S][2];
#pragma unroll
        for (int j = 0; j < HP_S * 2; j++) {
            q[j / 2][j % 2].load(w + (size_t) ((j / 2) * HP_D + i0 + row) * nb_row + (g * 2 + j % 2) * HP_B, side);
        }
#pragma unroll
        for (int h = 0; h < 4; h++) {
            pm_h8 v[HP_S];
#pragma unroll
            for (int s = 0; s < HP_S; s++) {
                v[s] = q[s][h / 2].get(h % 2);
            }
            pm_h8 a[HP_G];
#pragma unroll
            for (int t = 0; t < HP_G; t++) {
                a[t] = sl[t][g * 4 + h][lane];
            }
#pragma unroll
            for (int i = 0; i < HP_S * HP_G; i++) {
                pm_mma(acc[i % HP_S][i / HP_S], v[i % HP_S], a[i / HP_S]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < HP_G; t++) {
        const int tok = t * 16 + row;
        if (tok < n) {
            pm_f8 sum = 0.0f;
#pragma unroll
            for (int s = 0; s < HP_S; s++) {
                const pm_f8 x = __builtin_convertvector(xn[((size_t) (t0 + tok) * HP_S + s) * (HP_D / 8) + i0 / 8 + side], pm_f8);
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    sum[k] += x[k] / (1.0f + expf(acc[s][t][k] * (-1.0f / HP_W)));
                }
            }
            pm_store(mixed + (size_t) (t0 + tok) * HP_D + i0 + side * 8, sum * mix_scale);
        }
    }
}

void ggml_hc_prompt_norm(const ggml_hc_prompt_call & c, cudaStream_t stream) {
    if (c.block_out != nullptr) {
        hc_prompt_norm_kernel<true><<<c.n_tok, 256, 0, stream>>>(c);
    } else {
        hc_prompt_norm_kernel<false><<<c.n_tok, 256, 0, stream>>>(c);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_hc_prompt_down(const ggml_hc_prompt_call & c, cudaStream_t stream) {
    hc_prompt_down_kernel<<<(c.n_tok + HP_T - 1) / HP_T, 288, 0, stream>>>((const char *) c.w_down, (const pm_h8 *) c.xn, (pm_h8 *) c.lo, c.down, c.lo_scale, c.n_down, c.n_tok);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_hc_prompt_mix(const ggml_hc_prompt_call & c, cudaStream_t stream) {
    const dim3 grid(HP_D / 128, (c.n_tok + HP_T - 1) / HP_T);
    hc_prompt_mix_kernel<<<grid, 256, 0, stream>>>((const char *) c.w_up, (const pm_h8 *) c.xn, (const pm_h8 *) c.lo, c.mixed, c.mix_scale, c.n_tok);
    CUDA_CHECK(cudaGetLastError());
}

#endif
