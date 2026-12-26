#include "dense-prompt.cuh"
#include "prompt-mma.cuh"

#if defined(GGML_USE_HIP)

#define DP_TYPES(X) X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS) X(GGML_TYPE_Q8_0)

bool ggml_dense_prompt_type_ok(ggml_type type) {
    switch (type) {
#define X(T) case T:
        DP_TYPES(X)
#undef X
            return true;
        default:
            return false;
    }
}

constexpr int DP_X = PM_T * PM_K / 8;  // activations of a round in the shared memory, pm_h8

// what a lane brings of a round: eight tiles of 16 columns for the token that it has as a row
struct dp_input {
    const char * p;     // of the token, the first of the columns
    int          at;    // in the shared memory
    int          side;
    bool         f32;

    __device__ __forceinline__ dp_input(const void * x, size_t stride, int n_col, int t0, int n) {
        const int lane = threadIdx.x % 32, xt = threadIdx.x / 64, xc = (threadIdx.x / 32) % 2 * 8;
        const size_t tok = t0 + min(xt * 16 + lane % 16, n - 1);
        f32  = stride != 0;
        side = lane / 16;
        p    = (const char *) x + tok * (f32 ? stride : (size_t) n_col * 2) + (xc * 16 + side * 8) * (f32 ? 4 : 2);
        at   = (xc * (PM_T / 16) + xt) * 32 + lane;
    }
    __device__ __forceinline__ int column(int i) const {
        return (threadIdx.x / 32) % 2 * 128 + side * 8 + i * 16;
    }
};

template <bool f32>
PM_FORCE void dp_fill(const dp_input & in, pm_h8 * sx, int kb, float * dot = nullptr, const float * v = nullptr) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        pm_h8 a;
        if constexpr (f32) {
            const pm_f8 x = pm_load<pm_f8>(in.p + (size_t) (kb * PM_K + i * 16) * 4);
            a = pm_half8(x);
            if (dot != nullptr) {
                const pm_f8 y = pm_load<pm_f8>(v + kb * PM_K + in.column(i));
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    *dot += x[k] * y[k];
                }
            }
        } else {
            a = pm_load<pm_h8>(in.p + (size_t) (kb * PM_K + i * 16) * 2);
        }
        sx[in.at + i * (PM_T / 16) * 32] = a;
    }
}

// blockIdx.x: 512 rows, blockIdx.y: 64 tokens. A warp has 64 rows
template <ggml_type type, bool f32, bool add>
static __global__ void __launch_bounds__(256) dp_mul_kernel(const ggml_dense_prompt_mul c) {
    using Q = pm_q<type>;
    extern __shared__ char smem[];
    pm_h8 * sx  = (pm_h8 *) smem;
    pm_h2 * lut = (pm_h2 *) (sx + DP_X);
    pm_lut<type>(lut);

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int t0   = blockIdx.y * PM_T, n = min(PM_T, c.n_tok - t0);
    const int r0   = blockIdx.x * 512 + (threadIdx.x / 32) * 64;
    const size_t nb_row = (size_t) (c.n_col / PM_K) * Q::size;
    const char * wr[4];  // rows behind the last one are computed with other weights and dropped, tokens too
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wr[i] = (const char *) c.w + min(r0 + i * 16 + row, c.n_row - 1) * nb_row;
    }
    const dp_input in(c.x, c.x_stride, c.n_col, t0, n);

    pm_f8 acc[1][4][PM_T / 16] = {};
    for (int kb = 0; kb < c.n_col / PM_K; kb++) {
        pm_sync_shared();
        dp_fill<f32>(in, sx, kb);
        pm_sync_shared();
        const char * const w[1][4] = { { wr[0] + kb * Q::size, wr[1] + kb * Q::size, wr[2] + kb * Q::size, wr[3] + kb * Q::size } };
        pm_round<type, 1, 4>(acc, w, sx, lut, PM_T / 16);
    }

#pragma unroll
    for (int j = 0; j < PM_T / 16; j++) {
        const int tok = j * 16 + row;
        if (tok < n) {
            const size_t to = (size_t) (t0 + tok) * c.n_row;
            const float  g  = (add ? c.gate[t0 + tok] : 1.0f) * (1.0f / PM_W);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = r0 + i * 16 + side * 8;
                pm_f8 y = acc[0][i][j] * g;
                if (r + 8 <= c.n_row) {
                    if constexpr (add) {
                        y += pm_load<pm_f8>(c.add + to + r);
                    }
                    pm_store(c.out + to + r, y);
                } else {
                    for (int k = 0; k < 8 && r + k < c.n_row; k++) {
                        c.out[to + r + k] = add ? c.add[to + r + k] + y[k] : y[k];
                    }
                }
            }
        }
    }
}

// blockIdx.x: 256 features, blockIdx.y: 64 tokens. A warp has 32 features of gate and of up
template <ggml_type type>
static __global__ void __launch_bounds__(256) dp_glu_kernel(const ggml_dense_prompt_glu c) {
    using Q = pm_q<type>;
    extern __shared__ char smem[];
    pm_h8 * sx  = (pm_h8 *) smem;
    pm_h2 * lut = (pm_h2 *) (sx + DP_X);
    pm_lut<type>(lut);

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int t0   = blockIdx.y * PM_T, n = min(PM_T, c.n_tok - t0);
    const int r0   = blockIdx.x * 256 + (threadIdx.x / 32) * 32;
    const size_t nb_row = (size_t) (c.n_embd / PM_K) * Q::size;
    const char * wg = (const char *) c.gate + (r0 + row) * nb_row;
    const char * wu = (const char *) c.up   + (r0 + row) * nb_row;
    const dp_input in(c.x, c.x_stride, c.n_embd, t0, n);

    float dot = 0.0f;
    pm_f8 acc[2][2][PM_T / 16] = {};
    for (int kb = 0; kb < c.n_embd / PM_K; kb++) {
        pm_sync_shared();
        if (blockIdx.x == 0) {
            dp_fill<true>(in, sx, kb, &dot, c.shared);
        } else {
            dp_fill<true>(in, sx, kb);
        }
        pm_sync_shared();
        const char * const w[2][2] = {
            { wg + kb * Q::size, wg + 16 * nb_row + kb * Q::size },
            { wu + kb * Q::size, wu + 16 * nb_row + kb * Q::size },
        };
        pm_round<type, 2, 2>(acc, w, sx, lut, PM_T / 16);
    }

    if (blockIdx.x == 0) {
        // the four parts of a token are in the lanes row and row + 16 of two warps
        float * part = (float *) sx;
        pm_sync_shared();
        part[(threadIdx.x / 64 * 16 + row) * 4 + (threadIdx.x / 32) % 2 * 2 + side] = dot;
        pm_sync_shared();
        if ((int) threadIdx.x < n) {
            const float * p = part + threadIdx.x * 4;
            c.s[t0 + threadIdx.x] = 1.0f / (1.0f + expf(-(p[0] + p[1] + p[2] + p[3])));
        }
    }

#pragma unroll
    for (int j = 0; j < PM_T / 16; j++) {
        const int tok = j * 16 + row;
        if (tok < n) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                pm_f8 h;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float g = acc[0][i][j][k] * (1.0f / PM_W);
                    const float u = acc[1][i][j][k] * (1.0f / PM_W);
                    h[k] = g / (1.0f + expf(-g)) * u;
                }
                ((pm_h8 *) c.h)[(size_t) (t0 + tok) * (c.n_ff / 8) + (r0 + i * 16) / 8 + side] = pm_half8(h);
            }
        }
    }
}

// the sum of squares over the 128 columns of a head: 16 lanes with eight columns each
PM_FORCE float dp_head_rms_inv(const pm_f8 & x, float eps) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        sum += x[k] * x[k];
    }
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
        sum += __shfl_xor_sync(0xffffffff, sum, d, 32);
    }
    return rsqrtf(sum / 128 + eps);
}

// blockIdx.x: 2048 columns, blockIdx.y: token
template <bool norm>
static __global__ void __launch_bounds__(256) dp_gate_kernel(const ggml_dense_prompt_gate c) {
    const size_t tok = blockIdx.y;
    const int    i   = blockIdx.x * 256 + threadIdx.x;
    pm_f8       x = pm_load<pm_f8>((const float *) ((const char *) c.x + tok * c.x_stride) + i * 8);
    const pm_f8 z = pm_load<pm_f8>((const char *) c.z + tok * c.z_stride + (i / 32) * c.z_head + (i % 32) * sizeof(pm_f8));
    if constexpr (norm) {
        x *= dp_head_rms_inv(x, c.eps) * pm_load<pm_f8>(c.w + (i % 16) * 8);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        x[k] *= 1.0f / (1.0f + expf(-z[k]));
    }
    ((pm_h8 *) c.out)[tok * (c.n_col / 8) + i] = pm_half8(x);
}

// blockIdx.x: 16 heads, blockIdx.y: token
static __global__ void __launch_bounds__(256) dp_l2_kernel(const ggml_dense_prompt_l2 c) {
    const size_t tok = blockIdx.y;
    const int    i   = blockIdx.x * 256 + threadIdx.x;
    const pm_f8  x   = pm_load<pm_f8>((const float *) ((const char *) c.x + tok * c.x_stride) + i * 8);
    pm_store(c.out + tok * (c.n_head * 128) + i * 8, x * (c.scale * dp_head_rms_inv(x, c.eps)));
}

constexpr size_t DP_SMEM = DP_X * sizeof(pm_h8) + 256 * sizeof(pm_h2);

template <ggml_type type>
static void dp_mul_launch(const ggml_dense_prompt_mul & c, cudaStream_t stream) {
    const dim3 grid((c.n_row + 511) / 512, (c.n_tok + PM_T - 1) / PM_T);
    if (c.add != nullptr) {
        dp_mul_kernel<type, false, true><<<grid, 256, DP_SMEM, stream>>>(c);
    } else if (c.x_stride == 0) {
        dp_mul_kernel<type, false, false><<<grid, 256, DP_SMEM, stream>>>(c);
    } else {
        dp_mul_kernel<type, true, false><<<grid, 256, DP_SMEM, stream>>>(c);
    }
}

void ggml_dense_prompt_mul_launch(const ggml_dense_prompt_mul & c, cudaStream_t stream) {
    GGML_ASSERT(c.n_col % PM_K == 0 && (c.add == nullptr || c.x_stride == 0));
    switch (c.type) {
#define X(T) case T: dp_mul_launch<T>(c, stream); break;
        DP_TYPES(X)
#undef X
        default: GGML_ABORT("dense prompt: type");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_dense_prompt_glu_launch(const ggml_dense_prompt_glu & c, cudaStream_t stream) {
    GGML_ASSERT(c.n_embd % PM_K == 0 && c.n_ff % 256 == 0);
    const dim3 grid(c.n_ff / 256, (c.n_tok + PM_T - 1) / PM_T);
    switch (c.type) {
#define X(T) case T: dp_glu_kernel<T><<<grid, 256, DP_SMEM, stream>>>(c); break;
        DP_TYPES(X)
#undef X
        default: GGML_ABORT("dense prompt: type");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_dense_prompt_gate_launch(const ggml_dense_prompt_gate & c, cudaStream_t stream) {
    GGML_ASSERT(c.n_col % 2048 == 0);
    const dim3 grid(c.n_col / 2048, c.n_tok);
    if (c.w != nullptr) {
        dp_gate_kernel<true><<<grid, 256, 0, stream>>>(c);
    } else {
        dp_gate_kernel<false><<<grid, 256, 0, stream>>>(c);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_dense_prompt_l2_launch(const ggml_dense_prompt_l2 & c, cudaStream_t stream) {
    GGML_ASSERT(c.n_head % 16 == 0);
    dp_l2_kernel<<<dim3(c.n_head / 16, c.n_tok), 256, 0, stream>>>(c);
    CUDA_CHECK(cudaGetLastError());
}

#endif
