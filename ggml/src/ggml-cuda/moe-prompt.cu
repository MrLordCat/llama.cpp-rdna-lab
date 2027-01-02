#include "moe-prompt.cuh"
#include "prompt-mma.cuh"

#if defined(GGML_USE_HIP)

#include <algorithm>

static_assert(GGML_MOE_PROMPT_TILE == PM_T, "the tiles of the shared rounds");

struct ggml_moe_prompt_tile {
    int32_t e;
    int32_t first;  // in the pairs sorted by expert
    int32_t n;
};

// f32 rows -> f16
static __global__ void moe_prompt_x_kernel(const char * __restrict__ x, const size_t stride, pm_h8 * __restrict__ x16, const int nb) {
    const float * src = (const float *) (x + (size_t) blockIdx.x * stride);
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        x16[(size_t) blockIdx.x * nb + i] = pm_half8(pm_load<pm_f8>(src + (size_t) i * 8));
    }
}

// The pairs sorted by expert, in three launches. The order within an expert is left to chance: a result depends on the
// token and the expert only, not on the place in a tile.
static __global__ void moe_prompt_count_kernel(const char * __restrict__ ids, const size_t stride, const int n_used, const int n_tok, int32_t * __restrict__ count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_tok * n_used; i += gridDim.x * blockDim.x) {
        atomicAdd(count + ((const int32_t *) (ids + (size_t) (i / n_used) * stride))[i % n_used], 1);
    }
}

// count -> the first pair of every expert, and the tiles
static __global__ void moe_prompt_tiles_kernel(int32_t * __restrict__ count, ggml_moe_prompt_tile * __restrict__ tiles, const int n_exp, const int n_max, const int n_t) {
    extern __shared__ int s_n[];
    const int e = threadIdx.x;
    const int n = count[e];
    s_n[e] = n;
    __syncthreads();
    int first = 0, at = 0, total = 0;
    for (int i = 0; i < n_exp; i++) {
        const int c = s_n[i], k = (c + n_t - 1) / n_t;
        first += i < e ? c : 0;
        at    += i < e ? k : 0;
        total += k;
    }
    count[e] = first;
    for (int i = 0; i * n_t < n; i++) {
        tiles[at + i] = { e, first + i * n_t, min(n_t, n - i * n_t) };
    }
    for (int i = total + e; i < n_max; i += blockDim.x) {
        tiles[i] = { 0, 0, 0 };
    }
}

static __global__ void moe_prompt_sort_kernel(const char * __restrict__ ids, const size_t stride, const int n_used, const int n_tok, int32_t * __restrict__ next, int32_t * __restrict__ pairs) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_tok * n_used; i += gridDim.x * blockDim.x) {
        pairs[atomicAdd(next + ((const int32_t *) (ids + (size_t) (i / n_used) * stride))[i % n_used], 1)] = i;
    }
}

// blockIdx.x: 256 features, blockIdx.y: tile. A warp has 32 features of gate and of up
template <ggml_type type>
static __global__ void __launch_bounds__(256) moe_prompt_ffn_kernel(const char * __restrict__ gate, const char * __restrict__ up, const size_t stride_gate, const size_t stride_up,
        const pm_h8 * __restrict__ x16, const int32_t * __restrict__ pairs, const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ h16, const int n_embd, const int n_ff, const int n_used,
        const int block_gate, const int block_up) {
    using Q = pm_q<type>;
    const ggml_moe_prompt_tile t = tiles[blockIdx.y];
    if (t.n == 0) {
        return;
    }
    extern __shared__ char smem[];
    pm_h8 * sx  = (pm_h8 *) smem;
    pm_h2 * lut = (pm_h2 *) (sx + PM_T * (PM_K / 8));
    pm_lut<type>(lut);

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int r0   = blockIdx.x * 256 + (threadIdx.x / 32) * 32;
    const int n_group = (t.n + 15) / 16;
    const int    bg = pm_step<type>(block_gate), bu = pm_step<type>(block_up);
    const size_t rg = (size_t) (n_embd / PM_K) * bg, ru = (size_t) (n_embd / PM_K) * bu;
    const char * wg = gate + t.e * stride_gate + (r0 + row) * rg;
    const char * wu = up   + t.e * stride_up   + (r0 + row) * ru;

    // the token and the columns that a lane brings to the shared memory
    const int xt = threadIdx.x / 64, xc = (threadIdx.x / 32) % 2 * 8;
    const pm_h8 * xr = x16 + (size_t) (pairs[t.first + min(xt * 16 + row, t.n - 1)] / n_used) * (n_embd / 8) + xc * 2;

    pm_f8 acc[2][2][PM_T / 16] = {};
    for (int kb = 0; kb < n_embd / PM_K; kb++) {
        pm_sync_shared();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sx[((xc + i) * (PM_T / 16) + xt) * 32 + lane] = xr[kb * (PM_K / 8) + pm_col<Q::run>(i, side) / 8];
        }
        pm_sync_shared();
        const char * const w[2][2] = {
            { wg + kb * bg, wg + 16 * rg + kb * bg },
            { wu + kb * bu, wu + 16 * ru + kb * bu },
        };
        pm_round<type>(acc, w, sx, lut, n_group);
    }

#pragma unroll
    for (int j = 0; j < PM_T / 16; j++) {
        const int tok = j * 16 + row;
        if (tok < t.n) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                pm_h8 h;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float g = acc[0][i][j][k] * (1.0f / PM_W);
                    const float u = acc[1][i][j][k] * (1.0f / PM_W);
                    h[k] = pm_half(g / (1.0f + expf(-g)) * u);
                }
                h16[(size_t) (t.first + tok) * (n_ff / 8) + (r0 + i * 16) / 8 + side] = h;
            }
        }
    }
}

// blockIdx.x: 512 rows of the output, blockIdx.y: tile. A warp has 64 rows
template <ggml_type type>
static __global__ void __launch_bounds__(256) moe_prompt_down_kernel(const char * __restrict__ down, const size_t stride, const pm_h8 * __restrict__ h16, const int32_t * __restrict__ pairs,
        const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ out, const int n_embd, const int n_ff, const int block) {
    using Q = pm_q<type>;
    const ggml_moe_prompt_tile t = tiles[blockIdx.y];
    if (t.n == 0) {
        return;
    }
    extern __shared__ char smem[];
    pm_h8 * sx  = (pm_h8 *) smem;
    pm_h2 * lut = (pm_h2 *) (sx + PM_T * (PM_K / 8));
    pm_lut<type>(lut);

    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int r0   = blockIdx.x * 512 + (threadIdx.x / 32) * 64;
    const int n_group = (t.n + 15) / 16;
    const int    bd = pm_step<type>(block);
    const size_t nb_row = (size_t) (n_ff / PM_K) * bd;
    const char * wd = down + t.e * stride + (r0 + row) * nb_row;

    const int xt = threadIdx.x / 64, xc = (threadIdx.x / 32) % 2 * 8;
    const pm_h8 * xr = h16 + (size_t) (t.first + min(xt * 16 + row, t.n - 1)) * (n_ff / 8) + xc * 2;

    pm_f8 acc[1][4][PM_T / 16] = {};
    for (int kb = 0; kb < n_ff / PM_K; kb++) {
        pm_sync_shared();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sx[((xc + i) * (PM_T / 16) + xt) * 32 + lane] = xr[kb * (PM_K / 8) + pm_col<Q::run>(i, side) / 8];
        }
        pm_sync_shared();
        const char * w0 = wd + kb * bd;
        const char * const w[1][4] = { { w0, w0 + 16 * nb_row, w0 + 32 * nb_row, w0 + 48 * nb_row } };
        pm_round<type>(acc, w, sx, lut, n_group);
    }

#pragma unroll
    for (int j = 0; j < PM_T / 16; j++) {
        const int tok = j * 16 + row;
        if (tok < t.n) {
            const size_t to = (size_t) pairs[t.first + tok] * (n_embd / 8);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                out[to + (r0 + i * 16) / 8 + side] = pm_half8(acc[0][i][j]);  // times PM_W
            }
        }
    }
}

// R241: experts without a gate. A tile has NT * 16 tokens, a warp NR * 16 rows of the matrix, a round NK * 16 columns. The activations of
// the next round are on their way while a round is summed. src(token of the tile): its row of activations
template <ggml_type type, int NK, int NR, int NT, typename S>
PM_FORCE void moe_relu_rounds(pm_f8 (&acc)[1][NR][NT], const char * w, const size_t nb_row, const int n, const int n_group, pm_h8 * sx, const S & src) {
    using Q = pm_q<type>;
    constexpr int NL = NK * NT / 8;  // the tiles of 16 x 16 that each of the first eight warps brings to the shared memory
    static_assert(NL * 8 == NK * NT && NK % NL == 0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int xt = warp * NL / NK, xc = warp * NL % NK;
    const bool brings = warp < 8 && xt < n_group;
    const pm_h8 * xr = brings ? src(xt * 16 + row) : nullptr;
    const int n_round = n / (NK * 16);
    pm_h8 next[NL];
    const auto load = [&](int r) {
        if (brings) {
            const int k0 = r * NK;
#pragma unroll
            for (int i = 0; i < NL; i++) {
                const int k = k0 + xc + i;
                next[i] = xr[k / 16 * (PM_K / 8) + pm_col<Q::run>(k % 16, side) / 8];
            }
        }
    };
    load(0);
    for (int r = 0; r < n_round; r++) {
        pm_sync_shared();
        if (brings) {
#pragma unroll
            for (int i = 0; i < NL; i++) {
                sx[((xc + i) * NT + xt) * 32 + lane] = next[i];
            }
        }
        pm_sync_shared();
        if (r + 1 < n_round) {
            load(r + 1);
        }
        const char * const wr = w + (r * NK / 16) * Q::size;
        const char * wa[1][NR];
#pragma unroll
        for (int i = 0; i < NR; i++) {
            wa[0][i] = wr + (size_t) (i * 16) * nb_row;
        }
        if constexpr (NK == 16) {
            pm_round<type, 16>(acc, wa, sx, nullptr, n_group);
        } else {
            if (r % 2 == 0) {
                pm_round<type, 8>(acc, wa, sx, nullptr, n_group, 0);
            } else {
                pm_round<type, 8>(acc, wa, sx, nullptr, n_group, 8);
            }
        }
    }
}

#ifndef MOE_RELU_UP
#define MOE_RELU_UP   16, 4, 4, 8   // NK, NR, NT, warps
#define MOE_RELU_DOWN 16, 4, 4, 12
#endif

template <int NK, int NR, int NT, int NW> struct moe_relu_shape {
    static constexpr int rows = NR * 16 * NW, tokens = NT * 16, threads = NW * 32, smem = NK * NT * 32 * (int) sizeof(pm_h8);
};
using moe_relu_up   = moe_relu_shape<MOE_RELU_UP>;
using moe_relu_down = moe_relu_shape<MOE_RELU_DOWN>;
static_assert(moe_relu_up::tokens == moe_relu_down::tokens);

// blockIdx.x: features, blockIdx.y: tile
template <ggml_type type, int NK, int NR, int NT, int NW>
static __global__ void __launch_bounds__(NW * 32) moe_prompt_relu_up_kernel(const char * __restrict__ up, const size_t stride, const pm_h8 * __restrict__ x16, const int32_t * __restrict__ pairs,
        const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ h16, const int n_embd, const int n_ff, const int n_used, const float limit) {
    const ggml_moe_prompt_tile t = tiles[blockIdx.y];
    if (t.n == 0) {
        return;
    }
    extern __shared__ char smem[];
    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int r0   = blockIdx.x * (NW * NR * 16) + (threadIdx.x / 32) * (NR * 16);
    const size_t nb_row = (size_t) (n_embd / PM_K) * pm_q<type>::size;

    pm_f8 acc[1][NR][NT] = {};
    moe_relu_rounds<type, NK, NR, NT>(acc, up + t.e * stride + (r0 + row) * nb_row, nb_row, n_embd, (t.n + 15) / 16, (pm_h8 *) smem,
            [&](int tok) { return x16 + (size_t) (pairs[t.first + min(tok, t.n - 1)] / n_used) * (n_embd / 8); });

    const float s = 2.0f / (limit * pm_w<type>);
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = j * 16 + row;
        if (tok < t.n) {
#pragma unroll
            for (int i = 0; i < NR; i++) {
                pm_h8 h;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float v = limit * (1.0f - 2.0f / (expf(fminf(fmaxf(acc[0][i][j][k] * s, 0.0f), 60.0f)) + 1.0f));
                    h[k] = (_Float16) (v * v);
                }
                h16[(size_t) (t.first + tok) * (n_ff / 8) + (r0 + i * 16) / 8 + side] = h;
            }
        }
    }
}

// blockIdx.x: rows of the output, blockIdx.y: tile
template <ggml_type type, int NK, int NR, int NT, int NW>
static __global__ void __launch_bounds__(NW * 32) moe_prompt_relu_down_kernel(const char * __restrict__ down, const size_t stride, const pm_h8 * __restrict__ h16, const int32_t * __restrict__ pairs,
        const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ out, const int n_embd, const int n_ff) {
    const ggml_moe_prompt_tile t = tiles[blockIdx.y];
    if (t.n == 0) {
        return;
    }
    extern __shared__ char smem[];
    const int lane = threadIdx.x % 32, row = lane % 16, side = lane / 16;
    const int r0   = blockIdx.x * (NW * NR * 16) + (threadIdx.x / 32) * (NR * 16);
    const size_t nb_row = (size_t) (n_ff / PM_K) * pm_q<type>::size;

    pm_f8 acc[1][NR][NT] = {};
    moe_relu_rounds<type, NK, NR, NT>(acc, down + t.e * stride + (r0 + row) * nb_row, nb_row, n_ff, (t.n + 15) / 16, (pm_h8 *) smem,
            [&](int tok) { return h16 + (size_t) (t.first + min(tok, t.n - 1)) * (n_ff / 8); });

#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = j * 16 + row;
        if (tok < t.n) {
            const size_t to = (size_t) pairs[t.first + tok] * (n_embd / 8);
#pragma unroll
            for (int i = 0; i < NR; i++) {
                out[to + (r0 + i * 16) / 8 + side] = pm_half8(acc[0][i][j] * (PM_W / pm_w<type>));
            }
        }
    }
}

static __global__ void moe_prompt_w_kernel(const char * __restrict__ w, const size_t nb0, const size_t nb1, const int n_used, const int n, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = *(const float *) (w + (size_t) (i / n_used) * nb1 + (size_t) (i % n_used) * nb0);
    }
}

// The results of a token, weighted by the router and added in the order of the ranks
static __global__ void __launch_bounds__(256) moe_prompt_sum_kernel(const pm_h8 * __restrict__ in, const float * __restrict__ w, char * __restrict__ out, const size_t stride, const int nb, const int n_used) {
    const int tok = blockIdx.x;
    float * dst = (float *) (out + (size_t) tok * stride);
    const pm_h8 * src = in + (size_t) tok * n_used * nb;
    extern __shared__ float s_w[];
    if ((int) threadIdx.x < n_used) {
        s_w[threadIdx.x] = w[tok * n_used + threadIdx.x] * (1.0f / PM_W);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        pm_f8 s = 0.0f;
        for (int k = 0; k < n_used; k++) {
            s += __builtin_convertvector(src[(size_t) k * nb + i], pm_f8) * s_w[k];
        }
        pm_store(dst + (size_t) i * 8, s);
    }
}

struct moe_prompt_scratch {
    pm_h8 *  x16;
    pm_h8 *  h16;
    int32_t * pairs;
    int32_t * count;
    ggml_moe_prompt_tile * tiles;
    pm_h8 *  o16;
    float *   w;
    int       n_t;  // tokens of a tile
    int       n_max;
    ggml_moe_prompt_sizes size = {};

    moe_prompt_scratch(const ggml_moe_prompt_call & c) {
        const size_t n_in = (size_t) c.n_used * c.n_tok;
        const auto take = [](char * base, size_t & at, size_t n) {
            char * r = base + at;
            at += GGML_PAD(n, 256);
            return r;
        };
        n_t   = c.relu_limit > 0.0f ? moe_relu_up::tokens : PM_T;
        n_max = (int) (n_in / n_t) + c.n_exp;
        x16   = (pm_h8 *)  take(c.sx, size.x, (size_t) c.n_tok * c.n_embd * 2);
        h16   = (pm_h8 *)  take(c.sh, size.h, n_in * c.n_ff * 2);
        pairs = (int32_t *) take(c.sh, size.h, n_in * 4);
        count = (int32_t *) take(c.sh, size.h, (size_t) c.n_exp * 4);
        tiles = (ggml_moe_prompt_tile *) take(c.sh, size.h, (size_t) n_max * sizeof(ggml_moe_prompt_tile));
        o16   = (pm_h8 *)  take(c.so, size.o, n_in * c.n_embd * 2);
        w     = (float *)   take(c.so, size.o, n_in * 4);
    }
};

ggml_moe_prompt_sizes ggml_moe_prompt_scratch(const ggml_moe_prompt_call & c) {
    return moe_prompt_scratch(c).size;
}

#define MOE_TYPES(X) X(GGML_TYPE_Q2_K) X(GGML_TYPE_Q3_K) X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS)

// bytes of a superblock, from those of an expert
static int moe_prompt_block(size_t stride, int n_col, int n_row) {
    const size_t n = (size_t) (n_col / PM_K) * n_row;
    GGML_ASSERT(stride % n == 0);
    return (int) (stride / n);
}

bool ggml_moe_prompt_ok(const ggml_moe_prompt_call & c) {
    if (c.n_tok <= 32 || c.n_tok > 65535 || c.n_used < 1 || c.n_used > 16 || c.n_exp > 1024) {
        return false;
    }
    if (c.relu_limit > 0.0f) {
        return c.type_ffn == GGML_TYPE_MXFP4 && c.type_down == GGML_TYPE_MXFP4 && c.relu_limit <= 255.0f && c.n_embd % PM_K == 0 && c.n_ff % PM_K == 0 &&
                c.n_ff % moe_relu_up::rows == 0 && c.n_embd % moe_relu_down::rows == 0;
    }
    if (c.n_embd % 512 != 0 || c.n_ff % 256 != 0) {
        return false;
    }
    const auto ok = [](ggml_type t) {
        switch (t) {
#define X(T) case T:
            MOE_TYPES(X)
#undef X
                return true;
            default:
                return false;
        }
    };
    return ok(c.type_ffn) && ok(c.type_down);
}

constexpr size_t MOE_SMEM = PM_T * PM_K * 2 + 256 * sizeof(pm_h2);

void ggml_moe_prompt_ffn(const ggml_moe_prompt_call & c, cudaStream_t stream) {
    const moe_prompt_scratch s(c);
    moe_prompt_x_kernel<<<c.n_tok, 256, 0, stream>>>(c.x, c.x_stride, s.x16, c.n_embd / 8);
    CUDA_CHECK(cudaMemsetAsync(s.count, 0, (size_t) c.n_exp * sizeof(int32_t), stream));
    const int n_block = (c.n_tok * c.n_used + 255) / 256;
    moe_prompt_count_kernel<<<n_block, 256, 0, stream>>>(c.ids, c.ids_stride, c.n_used, c.n_tok, s.count);
    moe_prompt_tiles_kernel<<<1, c.n_exp, c.n_exp * sizeof(int), stream>>>(s.count, s.tiles, c.n_exp, s.n_max, s.n_t);
    moe_prompt_sort_kernel<<<n_block, 256, 0, stream>>>(c.ids, c.ids_stride, c.n_used, c.n_tok, s.count, s.pairs);
    if (c.relu_limit > 0.0f) {
        const dim3 grid(c.n_ff / moe_relu_up::rows, s.n_max);
        moe_prompt_relu_up_kernel<GGML_TYPE_MXFP4, MOE_RELU_UP><<<grid, moe_relu_up::threads, moe_relu_up::smem, stream>>>(c.up, c.stride_up, s.x16, s.pairs, s.tiles, s.h16, c.n_embd, c.n_ff, c.n_used, c.relu_limit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(c.n_ff / 256, s.n_max);
    const int  block_gate = moe_prompt_block(c.stride_gate, c.n_embd, c.n_ff), block_up = moe_prompt_block(c.stride_up, c.n_embd, c.n_ff);
    switch (c.type_ffn) {
#define X(T) case T: moe_prompt_ffn_kernel<T><<<grid, 256, MOE_SMEM, stream>>>(c.gate, c.up, c.stride_gate, c.stride_up, s.x16, s.pairs, s.tiles, s.h16, c.n_embd, c.n_ff, c.n_used, block_gate, block_up); break;
        MOE_TYPES(X)
#undef X
        default: GGML_ABORT("moe prompt: type");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_moe_prompt_down(const ggml_moe_prompt_call & c, cudaStream_t stream) {
    const moe_prompt_scratch s(c);
    const dim3 grid(c.relu_limit > 0.0f ? c.n_embd / moe_relu_down::rows : c.n_embd / 512, s.n_max);
    if (c.relu_limit > 0.0f) {
        moe_prompt_relu_down_kernel<GGML_TYPE_MXFP4, MOE_RELU_DOWN><<<grid, moe_relu_down::threads, moe_relu_down::smem, stream>>>(c.down, c.stride_down, s.h16, s.pairs, s.tiles, s.o16, c.n_embd, c.n_ff);
    } else switch (c.type_down) {
#define X(T) case T: moe_prompt_down_kernel<T><<<grid, 256, MOE_SMEM, stream>>>(c.down, c.stride_down, s.h16, s.pairs, s.tiles, s.o16, c.n_embd, c.n_ff, moe_prompt_block(c.stride_down, c.n_ff, c.n_embd)); break;
        MOE_TYPES(X)
#undef X
        default: GGML_ABORT("moe prompt: type");
    }
    moe_prompt_w_kernel<<<(c.n_tok * c.n_used + 255) / 256, 256, 0, stream>>>(c.w, c.w_nb0, c.w_nb1, c.n_used, c.n_tok * c.n_used, s.w);
    moe_prompt_sum_kernel<<<c.n_tok, 256, c.n_used * sizeof(float), stream>>>(s.o16, s.w, c.out, c.out_stride, c.n_embd / 8, c.n_used);
    CUDA_CHECK(cudaGetLastError());
}

#endif
