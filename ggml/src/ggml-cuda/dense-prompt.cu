#include "dense-prompt.cuh"
#include "prompt-mma.cuh"

#if defined(GGML_USE_HIP)

#include <algorithm>

#define DP_TYPES(X) X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS) X(GGML_TYPE_IQ3_S) X(GGML_TYPE_IQ3_XXS) X(GGML_TYPE_Q8_0)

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

// What a lane brings of a round of 1024 / NT columns: eight tiles of 16 columns for the token that it has as a row
template <int NT> struct dp_input {
    static constexpr int NC = 1024 / NT;
    const char * p;     // of the token, the first of the columns
    int          xc;    // the first column of this warp
    int          at;    // in the shared memory
    int          side;

    __device__ __forceinline__ dp_input(const void * x, size_t stride, int n_col, int t0, int n) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, xt = warp / (8 / NT);
        const size_t tok = t0 + min(xt * 16 + lane % 16, n - 1);
        xc   = warp % (8 / NT) * 128;
        side = lane / 16;
        p    = (const char *) x + tok * (stride != 0 ? stride : (size_t) n_col * 2);
        at   = (xc / 16 * NT + xt) * 32 + lane;
    }
};

template <int run, bool f32, int NT>
PM_FORCE void dp_load(const dp_input<NT> & in, pm_h8 (&a)[8], int c0, float * dot = nullptr, const float * v = nullptr) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int col = c0 + in.xc + pm_col<run>(i, in.side);
        if constexpr (f32) {
            const pm_f8 x = pm_load<pm_f8>(in.p + (size_t) col * 4);
            a[i] = pm_half8(x);
            if (dot != nullptr) {
                const pm_f8 y = pm_load<pm_f8>(v + col);
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    *dot += x[k] * y[k];
                }
            }
        } else {
            a[i] = pm_load<pm_h8>(in.p + (size_t) col * 2);
        }
    }
}

template <int NT>
PM_FORCE void dp_fill(const dp_input<NT> & in, pm_h8 * sx, const pm_h8 (&a)[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        sx[in.at + i * NT * 32] = a[i];
    }
}

// A warp takes 32 rows and 128 tokens: 64 x 64 would decode and load the weights twice as often
constexpr int DP_NT = 8, DP_NR = 2;     // tiles of 16 tokens and of 16 rows in a warp
constexpr int DP_T  = DP_NT * 16;       // tokens of a block
constexpr int DP_R  = DP_NR * 16 * 8;   // rows of a block

// All tokens meet n_chunk blocks of rows before the next rows come, so the weights are read from the L2 cache and not once
// per block from the VRAM.
constexpr int DP_CHUNK = 4600 * 1024;  // of the 8 MiB
constexpr int DP_CHUNK_TWO = 6600 * 1024;  // R249: two blocks may take more, one alone reads all activations twice as often

enum dp_out { DP_OUT, DP_ADD, DP_SILU, DP_TIMES, DP_SOFTCAP_SQR };

// y: the rows r ... r + 7 of a token, rows behind the last one are dropped
template <bool add>
PM_FORCE void dp_store(float * out, const float * rest, int r, int n_row, pm_f8 y) {
    if (r + 8 <= n_row) {
        if constexpr (add) {
            y += pm_load<pm_f8>(rest + r);
        }
        pm_store(out + r, y);
    } else {
        for (int k = 0; k < 8 && r + k < n_row; k++) {
            out[r + k] = add ? rest[r + k] + y[k] : y[k];
        }
    }
}

template <ggml_type type, bool f32, dp_out mode>
static __global__ void __launch_bounds__(256) dp_mul_kernel(const ggml_dense_prompt_mul c, const int n_chunk) {
    using Q = pm_q<type>;
    constexpr int NT = DP_NT, NR = DP_NR;
    extern __shared__ char smem[];
    pm_h8 * sx  = (pm_h8 *) smem;
    pm_h2 * lut = (pm_h2 *) (sx + DP_X);
    pm_lut<type>(lut);

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int nt   = (c.n_tok + DP_T - 1) / DP_T, chunk = blockIdx.x / (nt * n_chunk) * n_chunk;
    const int at   = blockIdx.x - chunk * nt, nr = min(n_chunk, (c.n_row + DP_R - 1) / DP_R - chunk);
    const int t0   = at / nr * DP_T, n = min(DP_T, c.n_tok - t0), n_group = (n + 15) / 16;
    const int r0   = (chunk + at % nr) * DP_R + (threadIdx.x / 32) * (NR * 16);
    const size_t nb_row = (size_t) (c.n_col / PM_K) * Q::size;
    const char * wr[NR];  // rows behind the last one are computed with other weights and dropped, tokens too
#pragma unroll
    for (int i = 0; i < NR; i++) {
        wr[i] = (const char *) c.w + min(r0 + i * 16 + row, c.n_row - 1) * nb_row;
    }
    const dp_input<NT> in(c.x, c.x_stride, c.n_col, t0, n);

    pm_f8 acc[1][NR][NT] = {};
    for (int kb = 0; kb < c.n_col / PM_K; kb++) {
        const char * w[1][NR];
#pragma unroll
        for (int i = 0; i < NR; i++) {
            w[0][i] = wr[i] + kb * Q::size;
        }
#pragma unroll
        for (int k0 = 0; k0 < 16; k0 += in.NC / 16) {
            pm_h8 a[8];
            dp_load<Q::run, f32>(in, a, kb * PM_K + k0 * 16);
            pm_sync_shared();
            dp_fill(in, sx, a);
            pm_sync_shared();
            pm_round<type, 64 / NT>(acc, w, sx, lut, n_group, k0);
        }
    }

#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = j * 16 + row;
        if (tok < n) {
            const size_t to = (size_t) (t0 + tok) * c.n_row;
            const float  g  = (mode == DP_ADD && c.gate != nullptr ? c.gate[t0 + tok] : 1.0f) * (1.0f / PM_W);
#pragma unroll
            for (int i = 0; i < NR; i++) {
                const int r = r0 + i * 16 + side * 8;
                pm_f8 y = acc[0][i][j] * g;
                if constexpr (mode == DP_SOFTCAP_SQR) {
                    // the bits of softcap_relu_sqr_f32 behind this kernel, rounded as dp_load would do it
                    if (r < c.n_row) {
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            float v = y[k];
                            asm volatile("" : "+v"(v));
                            v = tanhf(c.scale * v) * c.cap;
                            asm volatile("" : "+v"(v));
                            v    = fmaxf(v, 0.0f);
                            y[k] = v * v;
                        }
                        pm_store((_Float16 *) ((float *) c.out + to) + r, pm_half8(y));
                    }
                } else if constexpr (mode == DP_SILU || mode == DP_TIMES) {
                    _Float16 * h = (_Float16 *) c.out + to + r;
                    if (r < c.n_row) {
                        if constexpr (mode == DP_TIMES) {
                            y *= __builtin_convertvector(pm_load<pm_h8>(h), pm_f8);
                        } else {
#pragma unroll
                            for (int k = 0; k < 8; k++) {
                                y[k] = y[k] / (1.0f + expf(-y[k]));
                            }
                        }
                        pm_store(h, pm_half8(y));
                    }
                } else {
                    dp_store<mode == DP_ADD>((float *) c.out + to, c.add + to, r, c.n_row, y);
                }
            }
        }
    }
}

constexpr int DP_NARROW = 64;  // rows
constexpr int DP_PARTS  = 4;

// A matrix of a few rows, as the rates of a GDN with 48: in blocks of 256 rows eight warps would do all the work and the rest
// of the card nothing. blockIdx.x: 32 tokens. Four warps share the columns of 16 tokens and add their sums up.
template <ggml_type type, bool f32>
static __global__ void __launch_bounds__(256) dp_narrow_kernel(const ggml_dense_prompt_mul c) {
    using Q = pm_q<type>;
    constexpr int NR = DP_NARROW / 16;
    extern __shared__ char smem[];
    pm_f8 * sums = (pm_f8 *) smem;  // [part][16 tokens][16 rows][lane]
    pm_h2 * lut  = (pm_h2 *) (sums + DP_PARTS * 2 * NR * 32);
    pm_lut<type>(lut);
    pm_sync_shared();

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16, warp = threadIdx.x / 32;
    const int part = warp % DP_PARTS, tile = warp / DP_PARTS, nr = (c.n_row + 15) / 16, n_kb = c.n_col / PM_K;
    const int tok  = blockIdx.x * 32 + tile * 16 + row;
    const char * x = (const char *) c.x + (size_t) min(tok, c.n_tok - 1) * c.x_stride;
    const size_t nb_row = (size_t) n_kb * Q::size;

    pm_f8 acc[NR] = {};
    for (int kb = n_kb * part / DP_PARTS; kb < n_kb * (part + 1) / DP_PARTS; kb++) {
        pm_h8 a[16];
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const size_t col = kb * PM_K + pm_col<Q::run>(k, side);
            if constexpr (f32) {
                a[k] = pm_half8(pm_load<pm_f8>(x + col * sizeof(float)));
            } else {
                a[k] = pm_load<pm_h8>(x + col * sizeof(_Float16));
            }
        }
#pragma unroll
        for (int i = 0; i < NR; i++) {
            if (i < nr) {
                const char * w = (const char *) c.w + min(i * 16 + row, c.n_row - 1) * nb_row + kb * Q::size;
                typename Q::head h;
                h.load(w, side);
#pragma unroll
                for (int g = 0; g < Q::n_g; g++) {
                    const typename Q::group b = Q::bits(w, g, side);
#pragma unroll
                    for (int k = g * (16 / Q::n_g); k < (g + 1) * (16 / Q::n_g); k++) {
                        pm_mma(acc[i], Q::decode(h, b, k, side, lut), a[k]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NR; i++) {
        sums[((part * 2 + tile) * NR + i) * 32 + lane] = acc[i];
    }
    pm_sync_shared();
    if (part != 0 || tok >= c.n_tok) {
        return;
    }
#pragma unroll
    for (int i = 0; i < NR; i++) {
        pm_f8 y = acc[i];
#pragma unroll
        for (int p = 1; p < DP_PARTS; p++) {
            y += sums[((p * 2 + tile) * NR + i) * 32 + lane];
        }
        dp_store<false>((float *) c.out + (size_t) tok * c.n_row, nullptr, i * 16 + side * 8, c.n_row, y * (1.0f / PM_W));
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
    const dp_input<4> in(c.x, c.x_stride, c.n_embd, t0, n);

    float dot = 0.0f;
    pm_f8 acc[2][2][PM_T / 16] = {};
    for (int kb = 0; kb < c.n_embd / PM_K; kb++) {
        pm_h8 a[8];
        if (blockIdx.x == 0) {
            dp_load<Q::run, true>(in, a, kb * PM_K, &dot, c.shared);
        } else {
            dp_load<Q::run, true>(in, a, kb * PM_K);
        }
        pm_sync_shared();
        dp_fill(in, sx, a);
        pm_sync_shared();
        const char * const w[2][2] = {
            { wg + kb * Q::size, wg + 16 * nb_row + kb * Q::size },
            { wu + kb * Q::size, wu + 16 * nb_row + kb * Q::size },
        };
        pm_round<type>(acc, w, sx, lut, PM_T / 16);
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

template <ggml_type type> constexpr size_t DP_SMEM = DP_X * sizeof(pm_h8) + pm_lut_words<type> * sizeof(pm_h2);
static_assert(DP_PARTS * 2 * (DP_NARROW / 16) * 32 * sizeof(pm_f8) <= DP_X * sizeof(pm_h8));

template <ggml_type type>
static void dp_mul_launch(const ggml_dense_prompt_mul & c, cudaStream_t stream) {
    const int grid = ((c.n_row + DP_R - 1) / DP_R) * ((c.n_tok + DP_T - 1) / DP_T);
    const int block   = DP_R * (c.n_col / PM_K) * pm_q<type>::size;
    const int n_chunk = std::max<int>(2 * block <= DP_CHUNK_TWO ? 2 : 1, DP_CHUNK / block);
    const bool f32 = c.x_stride != 0 && !c.x_half;
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (c.out_kind == GGML_DENSE_PROMPT_OUT_SOFTCAP_SQR) {
            if (f32) {
                dp_mul_kernel<type, true, DP_SOFTCAP_SQR><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
            } else {
                dp_mul_kernel<type, false, DP_SOFTCAP_SQR><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
            }
            return;
        }
        if (c.x_half && c.add == nullptr && c.n_row <= DP_NARROW) {
            dp_narrow_kernel<type, false><<<(c.n_tok + 31) / 32, 256, DP_SMEM<type>, stream>>>(c);
            return;
        }
    }
    if (c.out_kind == GGML_DENSE_PROMPT_OUT_SILU) {
        dp_mul_kernel<type, true, DP_SILU><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    } else if (c.out_kind == GGML_DENSE_PROMPT_OUT_TIMES) {
        dp_mul_kernel<type, true, DP_TIMES><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    } else if (c.add != nullptr && f32) {
        dp_mul_kernel<type, true, DP_ADD><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    } else if (c.add != nullptr) {
        dp_mul_kernel<type, false, DP_ADD><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    } else if (!f32) {
        dp_mul_kernel<type, false, DP_OUT><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    } else if (c.n_row <= DP_NARROW) {
        dp_narrow_kernel<type, true><<<(c.n_tok + 31) / 32, 256, DP_SMEM<type>, stream>>>(c);
    } else {
        dp_mul_kernel<type, true, DP_OUT><<<grid, 256, DP_SMEM<type>, stream>>>(c, n_chunk);
    }
}

void ggml_dense_prompt_mul_launch(const ggml_dense_prompt_mul & c, cudaStream_t stream) {
    GGML_ASSERT(c.n_col % PM_K == 0 && (c.out_kind == GGML_DENSE_PROMPT_OUT_F32 || (c.x_stride != 0 && c.add == nullptr && c.n_row % 8 == 0)));
    GGML_ASSERT(c.out_kind == GGML_DENSE_PROMPT_OUT_SOFTCAP_SQR ? c.type == GGML_TYPE_Q8_0 : (c.out_kind == GGML_DENSE_PROMPT_OUT_F32 || !c.x_half));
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
#define X(T) case T: dp_glu_kernel<T><<<grid, 256, DP_SMEM<T>, stream>>>(c); break;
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
