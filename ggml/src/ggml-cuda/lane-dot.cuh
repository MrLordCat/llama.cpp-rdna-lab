#pragma once

#if defined(GGML_USE_HIP)

#include "common.cuh"

// R199: dot products in which a lane owns 64 consecutive columns of a row, two blocks of 32, instead of 8 columns out of every
// 256. The dots of vecdotq.cuh unpack the scales and load the activation again for every 8 columns; here the scale of a
// block of 32 is taken out once, and the activation stays in the registers for all rows that a warp computes. About 50
// instructions per lane and row for q4_K with 2048 columns instead of 280. The same integers are added up as in the MMVQ
// kernels (the offset term uses the sum of the quantized values), only the floats are rounded in another order.
//
// A row of n columns takes n/64 lanes; with 512 columns the four groups of 8 lanes of a warp take a row each.

static constexpr int GGML_CUDA_LANE_COLS = 64;

struct ggml_cuda_lane_y {
    int   q[2][8];  // the values of the two blocks
    int   s[2][2];  // sums of 16 of them
    float d[2];
};

template <ggml_type type> struct ggml_cuda_lane_w;

static __device__ __forceinline__ void ggml_cuda_lane_load(void * dst, const void * src, const int bytes) {
    __builtin_memcpy(dst, src, bytes);
}

// block A of lane g of a row is number a, block B number b (in units of 32 columns)
template <ggml_type type>
static __device__ __forceinline__ void ggml_cuda_lane_blocks(const int g, int & a, int & b) {
    if constexpr (type == GGML_TYPE_Q6_K) {  // low and high nibbles are 64 columns apart
        a = (g >> 1) * 4 + (g & 1);
        b = a + 2;
    } else {
        a = 2 * g;
        b = a + 1;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void ggml_cuda_lane_load_y(ggml_cuda_lane_y & r, const block_q8_1 * y, const int g) {
    int k[2];
    ggml_cuda_lane_blocks<type>(g, k[0], k[1]);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int b[9];
        __builtin_memcpy(b, y + k[i], sizeof(b));
        const half2 ds = __builtin_bit_cast(half2, b[0]);
        r.d[i] = __half2float(__low2half(ds));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = ggml_cuda_dp4a(b[1 + 4 * h + j], 0x01010101, s);
            }
            r.s[i][h] = s;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            r.q[i][j] = b[1 + j];
        }
    }
}

template <>
struct ggml_cuda_lane_w<GGML_TYPE_Q8_0> {
    int     q[2][8];
    int16_t d[2];

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q8_0 * b = (const block_q8_0 *) row + 2 * g;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            __builtin_memcpy(&d[i], &b[i].d, sizeof(int16_t));
            __builtin_memcpy(q[i], b[i].qs, sizeof(q[i]));
        }
    }
    __device__ __forceinline__ float dot(const ggml_cuda_lane_y & y) const {
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s = ggml_cuda_dp4a(q[i][j], y.q[i][j], s);
            }
            r += (float) s * (__half2float(__builtin_bit_cast(half, d[i])) * y.d[i]);
        }
        return r;
    }
};

// q4_K and q5_K share the head {d, dmin, scales[12]}
struct ggml_cuda_lane_kq_head {
    uint32_t u[4];

    __device__ __forceinline__ float combine(const int j, const int a, const int b, const ggml_cuda_lane_y & y) const {
        const half2 dm = __builtin_bit_cast(half2, u[0]);
        // 6-bit scales and mins of the blocks 2j and 2j + 1
        const int      sh = (j & 1) * 16;
        const uint32_t s = u[1] >> sh, m = u[2] >> sh, e = u[3] >> sh;
        const bool     up = j >= 2;
        const uint32_t sa = up ? ( e       & 15) | ((s >>  2) & 48) : s        & 63;
        const uint32_t sb = up ? ((e >> 8) & 15) | ((s >> 10) & 48) : (s >> 8) & 63;
        const uint32_t ma = up ? ((e >> 4) & 15) | ((m >>  2) & 48) : m        & 63;
        const uint32_t mb = up ? ((e >> 12) & 15) | ((m >> 10) & 48) : (m >> 8) & 63;
        const float    f = (float) ((int) sa * a) * y.d[0] + (float) ((int) sb * b) * y.d[1];
        const float    o = (float) ((int) ma * (y.s[0][0] + y.s[0][1])) * y.d[0] + (float) ((int) mb * (y.s[1][0] + y.s[1][1])) * y.d[1];
        return __half2float(__low2half(dm)) * f - __half2float(__high2half(dm)) * o;
    }
};

template <>
struct ggml_cuda_lane_w<GGML_TYPE_Q4_K> {
    uint32_t               q[8];
    ggml_cuda_lane_kq_head h;
    int                    j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q4_K * b = (const block_q4_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(h.u, b, sizeof(h.u));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_lane_y & y) const {
        int a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            a = ggml_cuda_dp4a(q[i]        & 0x0F0F0F0F, y.q[0][i], a);
            b = ggml_cuda_dp4a((q[i] >> 4) & 0x0F0F0F0F, y.q[1][i], b);
        }
        return h.combine(j, a, b, y);
    }
};

template <>
struct ggml_cuda_lane_w<GGML_TYPE_Q5_K> {
    uint32_t               q[8];
    uint32_t               t[8];  // the fifth bits of all four pairs of blocks
    ggml_cuda_lane_kq_head h;
    int                    j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q5_K * b = (const block_q5_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(h.u, b, sizeof(h.u));
        __builtin_memcpy(t, b->qh, sizeof(t));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_lane_y & y) const {
        int a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t v = t[i] >> (2 * j);
            a = ggml_cuda_dp4a((q[i]        & 0x0F0F0F0F) | ((v << 4) & 0x10101010), y.q[0][i], a);
            b = ggml_cuda_dp4a(((q[i] >> 4) & 0x0F0F0F0F) | ((v << 3) & 0x10101010), y.q[1][i], b);
        }
        return h.combine(j, a, b, y);
    }
};

template <>
struct ggml_cuda_lane_w<GGML_TYPE_Q6_K> {
    uint32_t q[8];
    uint32_t t[8];
    uint32_t sc[2];
    int16_t  d;
    int      j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q6_K * b = (const block_q6_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(q, b->ql + 32 * j, sizeof(q));
        __builtin_memcpy(t, b->qh + 32 * (j / 2), sizeof(t));
        __builtin_memcpy(sc, b->scales + 8 * (j / 2), sizeof(sc));
        __builtin_memcpy(&d, &b->d, sizeof(d));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_lane_y & y) const {
        const int sh = 2 * (j % 2);
        int s[2][2] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t v = t[i] >> sh;
            s[0][i / 4] = ggml_cuda_dp4a((q[i]        & 0x0F0F0F0F) | ((v << 4) & 0x30303030), y.q[0][i], s[0][i / 4]);
            s[1][i / 4] = ggml_cuda_dp4a(((q[i] >> 4) & 0x0F0F0F0F) | ( v       & 0x30303030), y.q[1][i], s[1][i / 4]);
        }
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint32_t c = sc[i] >> (16 * (j % 2));
            r += (float) ((int) (int8_t) c * (s[i][0] - 32 * y.s[i][0]) + (int) (int8_t) (c >> 8) * (s[i][1] - 32 * y.s[i][1])) * y.d[i];
        }
        return __half2float(__builtin_bit_cast(half, d)) * r;
    }
};

template <>
struct ggml_cuda_lane_w<GGML_TYPE_IQ4_XS> {
    uint32_t q[2][4];  // of 32 values the first 16 are the low nibbles, the others the high ones
    uint32_t head[2];  // d, scales_h, scales_l[4]
    int      j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_iq4_xs * b = (const block_iq4_xs *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(head, b, sizeof(head));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    // four 4-bit indices to the values of kvalues_iq4nl
    static __device__ __forceinline__ int map(const uint32_t n) {
        const uint32_t k  = n & 0x07070707;
        const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, k);  // -49 -35 -22 -10 | -127 -104 -83 -65
        const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, k);  // 53 69 89 113 | 1 13 25 38
        return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((n & 0x08080808) >> 1));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_lane_y & y) const {
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int s = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s = ggml_cuda_dp4a(map(q[i][k] & 0x0F0F0F0F),        y.q[i][k],     s);
                s = ggml_cuda_dp4a(map((q[i][k] >> 4) & 0x0F0F0F0F), y.q[i][4 + k], s);
            }
            const int b  = 2 * j + i;
            const int ls = (((head[1] >> (4 * b)) & 15) | (((head[0] >> (16 + 2 * b)) & 3) << 4)) - 32;
            r += (float) (ls * s) * y.d[i];
        }
        return __half2float(__low2half(__builtin_bit_cast(half2, head[0]))) * r;
    }
};

#endif // GGML_USE_HIP
