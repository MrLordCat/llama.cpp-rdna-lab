#pragma once

#include "common.cuh"

// R196: what the prompt kernels with f16 activations share (moe-prompt.cu, hc-prompt.cu). The weights are decoded to f16
// times a constant, and the tiles of 16 x 16 x 16 are summed in f32.

#if defined(GGML_USE_HIP)

#define PM_FORCE static __device__ __forceinline__

typedef _Float16 pm_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 pm_h8 __attribute__((ext_vector_type(8)));
typedef float    pm_f8 __attribute__((ext_vector_type(8)));

// Lane l of a warp holds row l % 16 and the columns (l / 16) * 8 ... + 7 of a 16 x 16 tile. a, b: rows x columns; acc: row of b,
// eight rows of a
PM_FORCE void pm_mma(pm_f8 & acc, const pm_h8 & a, const pm_h8 & b) {
#if defined(RDNA4)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
    (void) acc; (void) a; (void) b;
#endif
}

template <typename T> PM_FORCE T pm_load(const void * p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T> PM_FORCE void pm_store(void * p, const T & v) {
    __builtin_memcpy(p, &v, sizeof(T));
}

PM_FORCE _Float16 pm_half(float v) {
    return (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f);
}

PM_FORCE pm_h8 pm_half8(const pm_f8 & v) {
    pm_h8 r;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        r[k] = pm_half(v[k]);
    }
    return r;
}

// A barrier that orders the shared memory only. __syncthreads() also waits for every load from the global memory and drops
// the L0 cache, which undoes loads issued ahead of a barrier.
PM_FORCE void pm_sync_shared() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Four unsigned bytes per word (below 1024) -> 8 values (n + off) * s + m. 0x64nn is 1024 + nn in f16. The steps are exact
// up to the last one, so the compiler must not reassociate them.
PM_FORCE pm_h2 pm_pair(uint32_t n4, uint32_t sel, pm_h2 off, pm_h2 s, pm_h2 m) {
#pragma clang fp reassociate(off)
    const uint32_t v = __builtin_amdgcn_perm(0x64646464u, n4, sel);
    const pm_h2    f = __builtin_bit_cast(pm_h2, v) + off;
    return __builtin_elementwise_fma(f, s, m);
}

PM_FORCE pm_h8 pm_bytes(uint32_t a, uint32_t b, float off, float s, float m) {
    const pm_h2 o2 = (pm_h2) (_Float16) (off - 1024.0f);
    const pm_h2 s2 = (pm_h2) (_Float16) s;
    const pm_h2 m2 = (pm_h2) (_Float16) m;
    pm_h8 r;
    r.lo.lo = pm_pair(a, 0x05010400u, o2, s2, m2);
    r.lo.hi = pm_pair(a, 0x05030402u, o2, s2, m2);
    r.hi.lo = pm_pair(b, 0x05010400u, o2, s2, m2);
    r.hi.hi = pm_pair(b, 0x05030402u, o2, s2, m2);
    return r;
}

constexpr int   PM_T = 64;    // tokens of a tile
constexpr int   PM_K = 256;   // columns of the weights per round, a superblock of the k-quants
constexpr float PM_W = 8.0f;  // the weights are multiplied by this to stay clear of the f16 denormals

// Decoders. A superblock has 256 weights: n_g groups g, in it parts r of 32, in it two halves of 16; a lane
// takes 8 weights of a half (side). head: the scales of a superblock, group: the bits of 256 / n_g weights of this lane's side.
template <ggml_type type> struct pm_q;

struct pm_scale_k {  // q4_K, q5_K
    float    d, dmin;
    uint32_t s[2], m[2];

    __device__ __forceinline__ void load(const void * p) {
        const uint4 u = pm_load<uint4>(p);
        const pm_h2 dm = __builtin_bit_cast(pm_h2, u.x);
        d    = (float) dm.x * PM_W;
        dmin = (float) dm.y * -PM_W;
        s[0] = u.y & 0x3f3f3f3fu;
        s[1] = (u.w & 0x0f0f0f0fu) | ((u.y >> 2) & 0x30303030u);
        m[0] = u.z & 0x3f3f3f3fu;
        m[1] = ((u.w >> 4) & 0x0f0f0f0fu) | ((u.z >> 2) & 0x30303030u);
    }
    __device__ __forceinline__ float scale(int j) const { return d    * (float) ((s[j / 4] >> (8 * (j % 4))) & 0xff); }
    __device__ __forceinline__ float min  (int j) const { return dmin * (float) ((m[j / 4] >> (8 * (j % 4))) & 0xff); }
};

template <> struct pm_q<GGML_TYPE_Q4_K> {
    static constexpr int size = sizeof(block_q4_K);
    static constexpr int n_g  = 2;
    using head = pm_scale_k;
    struct group { uint2 q[2][2]; };  // [64 weights][half]

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r.q[i / 2][i % 2] = pm_load<uint2>(b + 16 + g * 64 + (i / 2) * 32 + (i % 2) * 16 + side * 8);
        }
        return r;
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int g, int r, int half, const pm_h2 *) {
        const uint2 q = b.q[r / 2][half];
        const int   s = (r % 2) * 4;
        return pm_bytes((q.x >> s) & 0x0f0f0f0fu, (q.y >> s) & 0x0f0f0f0fu, 0.0f, h.scale(g * 4 + r), h.min(g * 4 + r));
    }
};

template <> struct pm_q<GGML_TYPE_Q5_K> {
    static constexpr int size = sizeof(block_q5_K);
    static constexpr int n_g  = 2;
    using head = pm_scale_k;
    struct group { uint2 q[2][2]; uint2 h[2]; };

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r.q[i / 2][i % 2] = pm_load<uint2>(b + 48 + g * 64 + (i / 2) * 32 + (i % 2) * 16 + side * 8);
        }
        r.h[0] = pm_load<uint2>(b + 16 + side * 8);
        r.h[1] = pm_load<uint2>(b + 32 + side * 8);
        return r;
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int g, int r, int half, const pm_h2 *) {
        const uint2 q = b.q[r / 2][half], t = b.h[half];
        const int   s = (r % 2) * 4, j = g * 4 + r;
        return pm_bytes(((q.x >> s) & 0x0f0f0f0fu) | (((t.x >> j) & 0x01010101u) << 4), ((q.y >> s) & 0x0f0f0f0fu) | (((t.y >> j) & 0x01010101u) << 4),
                0.0f, h.scale(j), h.min(j));
    }
};

template <> struct pm_q<GGML_TYPE_Q6_K> {
    static constexpr int size = sizeof(block_q6_K);
    static constexpr int n_g  = 2;
    struct head {
        float d;
        uint4 s;
        __device__ __forceinline__ void load(const char * b) {
            d = (float) pm_load<_Float16>(b + 208) * PM_W;
            s = pm_load<uint4>(b + 192);
        }
        __device__ __forceinline__ float scale(int i) const {
            const uint32_t w = i / 4 == 0 ? s.x : i / 4 == 1 ? s.y : i / 4 == 2 ? s.z : s.w;
            return d * (float) (int8_t) (w >> (8 * (i % 4)));
        }
    };
    struct group { uint2 q[2][2]; uint2 h[2]; };  // [low or high 32][half]

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r.q[i / 2][i % 2] = pm_load<uint2>(b + g * 64 + (i / 2) * 32 + (i % 2) * 16 + side * 8);
        }
        r.h[0] = pm_load<uint2>(b + 128 + g * 32 + side * 8);
        r.h[1] = pm_load<uint2>(b + 128 + g * 32 + 16 + side * 8);
        return r;
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int g, int r, int half, const pm_h2 *) {
        const uint2 q = b.q[r % 2][half], t = b.h[half];
        const int   s = (r / 2) * 4;
        return pm_bytes(((q.x >> s) & 0x0f0f0f0fu) | (((t.x >> (2 * r)) & 0x03030303u) << 4),
                         ((q.y >> s) & 0x0f0f0f0fu) | (((t.y >> (2 * r)) & 0x03030303u) << 4), -32.0f, h.scale((g * 4 + r) * 2 + half), 0.0f);
    }
};

template <> struct pm_q<GGML_TYPE_IQ4_XS> {
    static constexpr int size = sizeof(block_iq4_xs);
    static constexpr int n_g  = 2;
    struct head {
        float    d;
        uint32_t hi, lo;
        __device__ __forceinline__ void load(const char * b) {
            const uint2 u = pm_load<uint2>(b);
            d  = (float) __builtin_bit_cast(pm_h2, u.x).x * PM_W;
            hi = u.x >> 16;
            lo = u.y;
        }
        __device__ __forceinline__ float scale(int j) const {
            return d * (float) ((int) (((lo >> (4 * j)) & 0x0f) | (((hi >> (2 * j)) & 0x03) << 4)) - 32);
        }
    };
    struct group { uint2 q[4]; };

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r.q[i] = pm_load<uint2>(b + 8 + g * 64 + i * 16 + side * 8);
        }
        return r;
    }
    // lut: the values of two codes
    PM_FORCE pm_h8 decode(const head & h, const group & b, int g, int r, int half, const pm_h2 * lut) {
        const uint32_t q0 = (b.q[r].x >> (4 * half)) & 0x0f0f0f0fu, q1 = (b.q[r].y >> (4 * half)) & 0x0f0f0f0fu;
        const uint32_t i0 = q0 | (q0 >> 4), i1 = q1 | (q1 >> 4);
        const pm_h2   s2 = (pm_h2) (_Float16) h.scale(g * 4 + r);
        pm_h8 v;
        v.lo.lo = lut[(i0 >>  0) & 0xff] * s2;
        v.lo.hi = lut[(i0 >> 16) & 0xff] * s2;
        v.hi.lo = lut[(i1 >>  0) & 0xff] * s2;
        v.hi.hi = lut[(i1 >> 16) & 0xff] * s2;
        return v;
    }
};

template <> struct pm_q<GGML_TYPE_Q8_0> {
    static constexpr int size = 8 * sizeof(block_q8_0);
    static constexpr int n_g  = 4;
    struct head {
        __device__ __forceinline__ void load(const char *) {}
    };
    struct group { float d[2]; uint2 q[2][2]; };  // [block][half]

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const char * p = b + (g * 2 + i) * sizeof(block_q8_0);
            r.d[i]    = (float) pm_load<_Float16>(p) * PM_W;
            r.q[i][0] = pm_load<uint2>(p + 2 + side * 8);
            r.q[i][1] = pm_load<uint2>(p + 18 + side * 8);
        }
        return r;
    }
    PM_FORCE pm_h8 decode(const head &, const group & b, int, int r, int half, const pm_h2 *) {
        return pm_bytes(b.q[r][half].x ^ 0x80808080u, b.q[r][half].y ^ 0x80808080u, -128.0f, b.d[r], 0.0f);
    }
};

template <ggml_type type> PM_FORCE void pm_lut(pm_h2 * lut) {
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        const int i = threadIdx.x;
        pm_h2 v;
        v.x = (_Float16) kvalues_iq4nl[i % 16];
        v.y = (_Float16) kvalues_iq4nl[i / 16];
        lut[i] = v;
    }
}

// x: the activations in the tiles that a warp reads, [16 columns][16 tokens][lane], because row by row 16 lanes would meet in
// the same banks of the shared memory. The rows of the weights that a warp holds: NW matrices of NR x 16 rows at w[...], for 256
// columns. acc[matrix][16 rows][16 tokens]
template <ggml_type type, int NW, int NR>
PM_FORCE void pm_round(pm_f8 (&acc)[NW][NR][PM_T / 16], const char * const (&w)[NW][NR], const pm_h8 * x, const pm_h2 * lut, const int n_group) {
    using Q = pm_q<type>;
    const int lane = threadIdx.x % 32, side = lane / 16;
    typename Q::head h[NW][NR];
#pragma unroll
    for (int i = 0; i < NW * NR; i++) {
        h[i / NR][i % NR].load(w[i / NR][i % NR]);
    }
#pragma unroll
    for (int g = 0; g < Q::n_g; g++) {
        typename Q::group b[NW][NR];
#pragma unroll
        for (int i = 0; i < NW * NR; i++) {
            b[i / NR][i % NR] = Q::bits(w[i / NR][i % NR], g, side);
        }
#pragma unroll
        for (int r = 0; r < 8 / Q::n_g; r++) {
#pragma unroll
            for (int half = 0; half < 2; half++) {
                pm_h8 v[NW][NR];
#pragma unroll
                for (int i = 0; i < NW * NR; i++) {
                    v[i / NR][i % NR] = Q::decode(h[i / NR][i % NR], b[i / NR][i % NR], g, r, half, lut);
                }
                const pm_h8 * xc = x + ((g * (8 / Q::n_g) + r) * 2 + half) * (PM_T * 2) + lane;
#pragma unroll
                for (int t = 0; t < PM_T / 16; t++) {
                    if (t < n_group) {
                        const pm_h8 a = xc[t * 32];
#pragma unroll
                        for (int i = 0; i < NW * NR; i++) {
                            pm_mma(acc[i / NR][i % NR][t], v[i / NR][i % NR], a);
                        }
                    }
                }
            }
        }
    }
}

#endif
