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
static __global__ void moe_prompt_tiles_kernel(int32_t * __restrict__ count, ggml_moe_prompt_tile * __restrict__ tiles, const int n_exp, const int n_max) {
    extern __shared__ int s_n[];
    const int e = threadIdx.x;
    const int n = count[e];
    s_n[e] = n;
    __syncthreads();
    int first = 0, at = 0, total = 0;
    for (int i = 0; i < n_exp; i++) {
        const int c = s_n[i], k = (c + PM_T - 1) / PM_T;
        first += i < e ? c : 0;
        at    += i < e ? k : 0;
        total += k;
    }
    count[e] = first;
    for (int i = 0; i * PM_T < n; i++) {
        tiles[at + i] = { e, first + i * PM_T, min(PM_T, n - i * PM_T) };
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
        const pm_h8 * __restrict__ x16, const int32_t * __restrict__ pairs, const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ h16, const int n_embd, const int n_ff, const int n_used) {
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
    const size_t nb_row = (size_t) (n_embd / PM_K) * Q::size;
    const char * wg = gate + t.e * stride_gate + (r0 + row) * nb_row;
    const char * wu = up   + t.e * stride_up   + (r0 + row) * nb_row;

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
            { wg + kb * Q::size, wg + 16 * nb_row + kb * Q::size },
            { wu + kb * Q::size, wu + 16 * nb_row + kb * Q::size },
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
        const ggml_moe_prompt_tile * __restrict__ tiles, pm_h8 * __restrict__ out, const int n_embd, const int n_ff) {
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
    const size_t nb_row = (size_t) (n_ff / PM_K) * Q::size;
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
        const char * w0 = wd + kb * Q::size;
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
    int       n_max;
    ggml_moe_prompt_sizes size = {};

    moe_prompt_scratch(const ggml_moe_prompt_call & c) {
        const size_t n_in = (size_t) c.n_used * c.n_tok;
        const auto take = [](char * base, size_t & at, size_t n) {
            char * r = base + at;
            at += GGML_PAD(n, 256);
            return r;
        };
        n_max = (int) (n_in / PM_T) + c.n_exp;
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

#define MOE_TYPES(X) X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS)

bool ggml_moe_prompt_types_ok(ggml_type type_ffn, ggml_type type_down) {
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
    return ok(type_ffn) && ok(type_down);
}

constexpr size_t MOE_SMEM = PM_T * PM_K * 2 + 256 * sizeof(pm_h2);

void ggml_moe_prompt_ffn(const ggml_moe_prompt_call & c, cudaStream_t stream) {
    const moe_prompt_scratch s(c);
    moe_prompt_x_kernel<<<c.n_tok, 256, 0, stream>>>(c.x, c.x_stride, s.x16, c.n_embd / 8);
    CUDA_CHECK(cudaMemsetAsync(s.count, 0, (size_t) c.n_exp * sizeof(int32_t), stream));
    const int n_block = (c.n_tok * c.n_used + 255) / 256;
    moe_prompt_count_kernel<<<n_block, 256, 0, stream>>>(c.ids, c.ids_stride, c.n_used, c.n_tok, s.count);
    moe_prompt_tiles_kernel<<<1, c.n_exp, c.n_exp * sizeof(int), stream>>>(s.count, s.tiles, c.n_exp, s.n_max);
    moe_prompt_sort_kernel<<<n_block, 256, 0, stream>>>(c.ids, c.ids_stride, c.n_used, c.n_tok, s.count, s.pairs);
    const dim3 grid(c.n_ff / 256, s.n_max);
    switch (c.type_ffn) {
#define X(T) case T: moe_prompt_ffn_kernel<T><<<grid, 256, MOE_SMEM, stream>>>(c.gate, c.up, c.stride_gate, c.stride_up, s.x16, s.pairs, s.tiles, s.h16, c.n_embd, c.n_ff, c.n_used); break;
        MOE_TYPES(X)
#undef X
        default: GGML_ABORT("moe prompt: type");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_moe_prompt_down(const ggml_moe_prompt_call & c, cudaStream_t stream) {
    const moe_prompt_scratch s(c);
    const dim3 grid(c.n_embd / 512, s.n_max);
    switch (c.type_down) {
#define X(T) case T: moe_prompt_down_kernel<T><<<grid, 256, MOE_SMEM, stream>>>(c.down, c.stride_down, s.h16, s.pairs, s.tiles, s.o16, c.n_embd, c.n_ff); break;
        MOE_TYPES(X)
#undef X
        default: GGML_ABORT("moe prompt: type");
    }
    moe_prompt_w_kernel<<<(c.n_tok * c.n_used + 255) / 256, 256, 0, stream>>>(c.w, c.w_nb0, c.w_nb1, c.n_used, c.n_tok * c.n_used, s.w);
    moe_prompt_sum_kernel<<<c.n_tok, 256, c.n_used * sizeof(float), stream>>>(s.o16, s.w, c.out, c.out_stride, c.n_embd / 8, c.n_used);
    CUDA_CHECK(cudaGetLastError());
}

#endif
