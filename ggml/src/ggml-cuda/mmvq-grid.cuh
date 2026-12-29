#pragma once

// R224: weights under four bits times 1 to 4 tokens (a token, or a draft step of an MTP model) on RDNA4. The kernels of mmvq.cu load a
// superblock in pieces of 2 and 4 bytes and look the words of the IQ types up in VRAM, so with 4 tokens such a matrix took as long as one
// of twice its size. Here a lane takes 64 weights, their bits in pieces of 16 bytes, and the grid is in the shared memory of a group. Two
// rows per warp were the best on average. q4_K, q5_K, q6_K and iq4_xs do not gain, memory limits them in the old kernels too.

#if defined(GGML_USE_HIP)

#include "common.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#define MVG_FORCE static __device__ __forceinline__

template <typename T> MVG_FORCE T mvg_load(const void * p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));  // the hardware reads any address
    return v;
}

MVG_FORCE uint32_t mvg_word(const uint4 & v, const int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// four values of the grid, all above 0, and a sign for each in the low bits of s
MVG_FORCE uint32_t mvg_signed4(const uint32_t v, const uint32_t s) {
    const uint32_t one = ((s & 0x0f) * 0x00204081u) & 0x01010101u;
    return (v ^ ((one << 8) - one)) + one;
}

// What a lane takes of a superblock: one of its 4 parts, n_g groups g of weights that have a scale each. The weights of a group stand
// against the bytes `at` ... of the q8_1 block `block(part, g)`, 16 * n_u of them.
// word: weights 4 * i ... 4 * i + 3 of a group; has_min: a group also has a value that is the same for all of its weights
template <ggml_type type> struct mvg_part { static constexpr int size = 0; };  // 0: not for this type

template <> struct mvg_part<GGML_TYPE_IQ3_S> {
    static constexpr int  size = sizeof(block_iq3_s), n_g = 2, n_u = 2, grid = 512;
    static constexpr bool has_min = false;
    uint4    q;
    uint2    s;
    uint32_t h, c;
    float    d;

    static __device__ __forceinline__ uint32_t grid_at(int i) { return iq3s_grid[i]; }
    static __device__ __forceinline__ int block(int p, int g) { return p * 2 + g; }
    static __device__ __forceinline__ int at(int, int) { return 0; }

    __device__ __forceinline__ void load(const char * b, int p) {
        q = mvg_load<uint4>(b + 2 + p * 16);
        s = mvg_load<uint2>(b + 74 + p * 8);
        h = mvg_load<uint16_t>(b + 66 + p * 2);  // the ninth bits of the codes
        c = mvg_load<uint8_t>(b + 106 + p);
        d = (float) mvg_load<_Float16>(b);
    }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t * lut) const {
        const int n = g * 8 + i;
        return mvg_signed4(lut[((mvg_word(q, n / 4) >> (n % 4 * 8)) & 0xff) | (((h >> n) & 1) << 8)], (g == 0 ? s.x : s.y) >> (i * 4));
    }
    __device__ __forceinline__ float scale(int g) const { return d * (float) (1 + 2 * ((c >> (g * 4)) & 0x0f)); }
    __device__ __forceinline__ float min_of(int) const { return 0.0f; }
};

template <> struct mvg_part<GGML_TYPE_IQ3_XXS> {
    static constexpr int  size = sizeof(block_iq3_xxs), n_g = 2, n_u = 2, grid = 256;
    static constexpr bool has_min = false;
    uint4 q;
    uint2 s;  // for 32 weights: 4 x 7 signs, a scale
    float d;

    static __device__ __forceinline__ uint32_t grid_at(int i) { return iq3xxs_grid[i]; }
    static __device__ __forceinline__ int block(int p, int g) { return p * 2 + g; }
    static __device__ __forceinline__ int at(int, int) { return 0; }

    __device__ __forceinline__ void load(const char * b, int p) {
        q = mvg_load<uint4>(b + 2 + p * 16);
        s = mvg_load<uint2>(b + 66 + p * 8);
        d = (float) mvg_load<_Float16>(b);
    }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t * lut) const {
        const int      n = g * 8 + i;
        const uint32_t t = ((g == 0 ? s.x : s.y) >> (i / 2 * 7)) & 0x7f;
        const uint32_t u = t | (__builtin_popcount(t) << 7);  // the number of signs in eight weights is even
        return mvg_signed4(lut[(mvg_word(q, n / 4) >> (n % 4 * 8)) & 0xff], u >> (i % 2 * 4));
    }
    __device__ __forceinline__ float scale(int g) const { return d * (0.25f + 0.5f * (float) ((g == 0 ? s.x : s.y) >> 28)); }
    __device__ __forceinline__ float min_of(int) const { return 0.0f; }
};

// q2_K and q3_K: 16 bytes hold two bits of 4 x 16 weights
template <> struct mvg_part<GGML_TYPE_Q2_K> {
    static constexpr int  size = sizeof(block_q2_K), n_g = 4, n_u = 1, grid = 0;
    static constexpr bool has_min = true;
    uint4    q;
    uint32_t s;  // a scale and a min of 4 bits per group
    float    d, dmin;

    static __device__ __forceinline__ int block(int p, int g) { return p / 2 * 4 + g; }
    static __device__ __forceinline__ int at(int p, int) { return p % 2 * 16; }

    __device__ __forceinline__ void load(const char * b, int p) {
        const uint2 c = mvg_load<uint2>(b + p / 2 * 8);
        q = mvg_load<uint4>(b + 16 + p * 16);
        s = ((c.x >> (p % 2 * 8)) & 0x00ff00ffu) | (((c.y >> (p % 2 * 8)) & 0x00ff00ffu) << 8);  // groups 0, 2, 1, 3
        d    = (float) mvg_load<_Float16>(b + 80);
        dmin = (float) mvg_load<_Float16>(b + 82);
    }
    __device__ __forceinline__ uint32_t sm(int g) const { return s >> (g % 2 * 16 + g / 2 * 8); }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t *) const { return (mvg_word(q, i) >> (2 * g)) & 0x03030303u; }
    __device__ __forceinline__ float scale(int g) const { return d * (float) (sm(g) & 0x0f); }
    __device__ __forceinline__ float min_of(int g) const { return -dmin * (float) ((sm(g) >> 4) & 0x0f); }
};

template <> struct mvg_part<GGML_TYPE_Q3_K> {
    static constexpr int  size = sizeof(block_q3_K), n_g = 4, n_u = 1, grid = 0;
    static constexpr bool has_min = true;
    uint4 q, h;  // h: the third bits, a bit of each byte per 32 weights
    uint3 s;
    float d;
    int   p;

    static __device__ __forceinline__ int block(int p, int g) { return p / 2 * 4 + g; }
    static __device__ __forceinline__ int at(int p, int) { return p % 2 * 16; }

    __device__ __forceinline__ void load(const char * b, int part) {
        p = part;
        h = mvg_load<uint4>(b + p % 2 * 16);
        q = mvg_load<uint4>(b + 32 + p * 16);
        s.x = mvg_load<uint32_t>(b + 96);
        s.y = mvg_load<uint32_t>(b + 100);
        s.z = mvg_load<uint32_t>(b + 104);
        d = (float) mvg_load<_Float16>(b + 108);
    }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t *) const {
        return ((mvg_word(q, i) >> (2 * g)) & 0x03030303u) | (((mvg_word(h, i) >> (p / 2 * 4 + g)) & 0x01010101u) << 2);
    }
    __device__ __forceinline__ float scale(int g) const {
        const int      half = p / 2, j = g * 2 + p % 2;  // of 8 scales per half
        const uint32_t lo = ((j < 4 ? s.x : s.y) >> (j % 4 * 8 + half * 4)) & 0x0f, hi = (s.z >> (j % 4 * 8 + (half * 2 + j / 4) * 2)) & 0x03;
        return d * (float) ((int) (lo | (hi << 4)) - 32);
    }
    __device__ __forceinline__ float min_of(int g) const { return -4.0f * scale(g); }
};

// the grids of IQ2 have eight weights per entry
template <> struct mvg_part<GGML_TYPE_IQ2_S> {
    static constexpr int  size = sizeof(block_iq2_s), n_g = 4, n_u = 1, grid = 2048;
    static constexpr bool has_min = false;
    uint2    q, s;
    uint32_t h, c;
    float    d;

    static __device__ __forceinline__ uint32_t grid_at(int i) { return ((const uint32_t *) iq2s_grid)[i]; }
    static __device__ __forceinline__ int block(int p, int g) { return p * 2 + g / 2; }
    static __device__ __forceinline__ int at(int, int g) { return g % 2 * 16; }

    __device__ __forceinline__ void load(const char * b, int p) {
        q = mvg_load<uint2>(b + 2 + p * 8);
        s = mvg_load<uint2>(b + 34 + p * 8);
        h = mvg_load<uint16_t>(b + 66 + p * 2);
        c = mvg_load<uint16_t>(b + 74 + p * 2);
        d = (float) mvg_load<_Float16>(b);
    }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t * lut) const {
        const int      e = g * 2 + i / 2;
        const uint32_t x = (((e < 4 ? q.x : q.y) >> (e % 4 * 8)) & 0xff) | (((h >> (2 * e)) & 3) << 8);
        return mvg_signed4(lut[x * 2 + i % 2], (e < 4 ? s.x : s.y) >> (e % 4 * 8 + i % 2 * 4));
    }
    __device__ __forceinline__ float scale(int g) const { return d * (0.125f + 0.25f * (float) ((c >> (4 * g)) & 0x0f)); }
    __device__ __forceinline__ float min_of(int) const { return 0.0f; }
};

template <> struct mvg_part<GGML_TYPE_IQ2_XS> {
    static constexpr int  size = sizeof(block_iq2_xs), n_g = 4, n_u = 1, grid = 1024;
    static constexpr bool has_min = false;
    uint4    q;  // 9 bits of a code, 7 signs
    uint32_t c;
    float    d;

    static __device__ __forceinline__ uint32_t grid_at(int i) { return ((const uint32_t *) iq2xs_grid)[i]; }
    static __device__ __forceinline__ int block(int p, int g) { return p * 2 + g / 2; }
    static __device__ __forceinline__ int at(int, int g) { return g % 2 * 16; }

    __device__ __forceinline__ void load(const char * b, int p) {
        q = mvg_load<uint4>(b + 2 + p * 16);
        c = mvg_load<uint16_t>(b + 66 + p * 2);
        d = (float) mvg_load<_Float16>(b);
    }
    __device__ __forceinline__ uint32_t word(int g, int i, const uint32_t * lut) const {
        const uint32_t v = (mvg_word(q, g) >> (i / 2 * 16)) & 0xffff, t = v >> 9;
        const uint32_t u = t | (__builtin_popcount(t) << 7);
        return mvg_signed4(lut[(v & 0x1ff) * 2 + i % 2], u >> (i % 2 * 4));
    }
    __device__ __forceinline__ float scale(int g) const { return d * (0.125f + 0.25f * (float) ((c >> (4 * g)) & 0x0f)); }
    __device__ __forceinline__ float min_of(int) const { return 0.0f; }
};

constexpr int MVG_WARPS = 8;

// T tokens, R rows of the matrix per warp. gate: a second matrix of the same shape, dst = (x * y + bias) * act(gate * y)
template <ggml_type type, int T, int R, bool has_gate>
__launch_bounds__(MVG_WARPS * 32, 1)
static __global__ void ggml_cuda_mmvq_grid_kernel(const char * __restrict__ x, const char * __restrict__ gate, const ggml_glu_op glu, const float * __restrict__ bias,
        const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int n_blocks, const int n_rows, const int stride_y, const int stride_dst) {
    using P = mvg_part<type>;
    constexpr int N = has_gate ? 2 * R : R;
    __shared__ uint32_t lut[P::grid > 0 ? P::grid : 1];
    if constexpr (P::grid > 0) {
        for (int i = threadIdx.x; i < P::grid; i += MVG_WARPS * 32) {
            lut[i] = P::grid_at(i);
        }
        __syncthreads();
    }

    const int lane = threadIdx.x % 32, part = lane % 4;
    const int row0 = (blockIdx.x * MVG_WARPS + threadIdx.x / 32) * R;
    if (row0 >= n_rows) {
        return;
    }
    float acc[T][N];
#pragma unroll
    for (int i = 0; i < T * N; i++) {
        acc[i / N][i % N] = 0.0f;
    }
    const size_t row_bytes = (size_t) n_blocks * P::size;
    for (int b = lane / 4; b < n_blocks; b += 8) {
        P w[N];
#pragma unroll
        for (int r = 0; r < N; r++) {
            w[r].load((r < R ? x : gate) + (size_t) min(row0 + r % R, n_rows - 1) * row_bytes + (size_t) b * P::size, part);
        }
#pragma unroll
        for (int g = 0; g < P::n_g; g++) {
            uint4 u[T][P::n_u];
            float d[T], e[T];
#pragma unroll
            for (int t = 0; t < T; t++) {
                const block_q8_1 * p = y + t * stride_y + b * 8 + P::block(part, g);
                d[t] = __low2float(p->ds);
#pragma unroll
                for (int i = 0; i < P::n_u; i++) {
                    u[t][i] = mvg_load<uint4>(p->qs + P::at(part, g) + i * 16);
                }
                if constexpr (P::has_min) {
                    int s = 0;
#pragma unroll
                    for (int i = 0; i < P::n_u * 4; i++) {
                        s = ggml_cuda_dp4a(0x01010101, (int) mvg_word(u[t][i / 4], i % 4), s);
                    }
                    e[t] = d[t] * (float) s;
                }
            }
#pragma unroll
            for (int r = 0; r < N; r++) {
                int sum[T];
#pragma unroll
                for (int t = 0; t < T; t++) {
                    sum[t] = 0;
                }
#pragma unroll
                for (int i = 0; i < P::n_u * 4; i++) {
                    const int v = (int) w[r].word(g, i, lut);
#pragma unroll
                    for (int t = 0; t < T; t++) {
                        sum[t] = ggml_cuda_dp4a(v, (int) mvg_word(u[t][i / 4], i % 4), sum[t]);
                    }
                }
                const float s = w[r].scale(g), m = w[r].min_of(g);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    acc[t][r] += s * (d[t] * (float) sum[t]);
                    if constexpr (P::has_min) {
                        acc[t][r] += m * e[t];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < T * N; i++) {
        float a = acc[i / N][i % N];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffff, a, o, 32);
        }
        acc[i / N][i % N] = a;
    }
#pragma unroll
    for (int i = 0; i < T * R; i++) {
        const int t = i / R, r = i % R;
        if (lane == i && row0 + r < n_rows) {
            const size_t at = (size_t) t * stride_dst + row0 + r;
            float a = acc[t][r];
            if (bias != nullptr) {
                a += bias[at];
            }
            if constexpr (has_gate) {
                a *= glu == GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(acc[t][R + r]) : ggml_cuda_op_gelu_single(acc[t][R + r]);
            }
            dst[at] = a;
        }
    }
}

template <ggml_type type, int T>
static void ggml_cuda_mmvq_grid_launch(const void * x, const void * gate, ggml_glu_op glu, const void * bias, const block_q8_1 * y, float * dst,
        int n_cols, int n_rows, int stride_y, int stride_dst, cudaStream_t stream) {
    constexpr int R = 2, rows = MVG_WARPS * R;
    const auto go = [&](auto kernel) {
        kernel<<<(n_rows + rows - 1) / rows, MVG_WARPS * 32, 0, stream>>>(
                (const char *) x, (const char *) gate, glu, (const float *) bias, y, dst, n_cols / QK_K, n_rows, stride_y, stride_dst);
    };
    if (gate != nullptr) {
        go(ggml_cuda_mmvq_grid_kernel<type, T, R, true>);
    } else {
        go(ggml_cuda_mmvq_grid_kernel<type, T, R, false>);
    }
}

#endif
