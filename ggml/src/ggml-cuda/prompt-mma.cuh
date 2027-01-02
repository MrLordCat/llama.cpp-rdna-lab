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

// Decoders. A superblock has 256 columns: n_g groups g of tiles k of 16. A lane loads 16 bytes at once, so the columns of a
// tile are not neighbours: side takes eight columns from pm_col on. head: what a superblock has once, group: the bits of
// 256 / n_g weights of this lane's side.
template <ggml_type type> struct pm_q;

// the first of the eight columns that a side has in tile k; a side owns runs of `run` columns
template <int run> PM_FORCE int pm_col(int k, int side) {
    constexpr int n = run / 8;
    return k / n * (2 * run) + side * run + k % n * 8;
}

PM_FORCE uint2 pm_part(const uint4 & v, int i) { return i == 0 ? make_uint2(v.x, v.y) : make_uint2(v.z, v.w); }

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
    static constexpr int run  = 16;
    struct head : pm_scale_k {
        __device__ __forceinline__ void load(const char * b, int) { pm_scale_k::load(b); }
    };
    struct group { uint4 q[2]; };  // [64 weights]

    PM_FORCE group bits(const char * b, int g, int side) {
        return { { pm_load<uint4>(b + 16 + g * 64 + side * 16), pm_load<uint4>(b + 48 + g * 64 + side * 16) } };
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int, const pm_h2 *) {
        const uint2 q = pm_part(b.q[k / 4 % 2], k % 2);
        const int   j = k / 2, s = j % 2 * 4;
        return pm_bytes((q.x >> s) & 0x0f0f0f0fu, (q.y >> s) & 0x0f0f0f0fu, 0.0f, h.scale(j), h.min(j));
    }
};

template <> struct pm_q<GGML_TYPE_Q5_K> {
    static constexpr int size = sizeof(block_q5_K);
    static constexpr int n_g  = 2;
    static constexpr int run  = 16;
    struct head : pm_scale_k {
        uint4 h;  // the fifth bits of all 256 weights
        __device__ __forceinline__ void load(const char * b, int side) {
            pm_scale_k::load(b);
            h = pm_load<uint4>(b + 16 + side * 16);
        }
    };
    struct group { uint4 q[2]; };

    PM_FORCE group bits(const char * b, int g, int side) {
        return { { pm_load<uint4>(b + 48 + g * 64 + side * 16), pm_load<uint4>(b + 80 + g * 64 + side * 16) } };
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int, const pm_h2 *) {
        const uint2 q = pm_part(b.q[k / 4 % 2], k % 2), t = pm_part(h.h, k % 2);
        const int   j = k / 2, s = j % 2 * 4;
        return pm_bytes(((q.x >> s) & 0x0f0f0f0fu) | (((t.x >> j) & 0x01010101u) << 4), ((q.y >> s) & 0x0f0f0f0fu) | (((t.y >> j) & 0x01010101u) << 4),
                0.0f, h.scale(j), h.min(j));
    }
};

template <> struct pm_q<GGML_TYPE_Q6_K> {
    static constexpr int size = sizeof(block_q6_K);
    static constexpr int n_g  = 2;
    static constexpr int run  = 16;
    struct head {
        float d;
        uint4 s;  // 16 scales, of 16 weights each
        __device__ __forceinline__ void load(const char * b, int) {
            d = (float) pm_load<_Float16>(b + 208) * PM_W;
            s = pm_load<uint4>(b + 192);
        }
        __device__ __forceinline__ float scale(int j, int side) const {
            const uint32_t w = j / 2 == 0 ? s.x : j / 2 == 1 ? s.y : j / 2 == 2 ? s.z : s.w;
            return d * (float) (int8_t) (w >> (j % 2 * 16 + side * 8));
        }
    };
    struct group { uint4 q[2], h; };  // [low or high 32]

    PM_FORCE group bits(const char * b, int g, int side) {
        return { { pm_load<uint4>(b + g * 64 + side * 16), pm_load<uint4>(b + 32 + g * 64 + side * 16) }, pm_load<uint4>(b + 128 + g * 32 + side * 16) };
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int side, const pm_h2 *) {
        const int   j = k / 2, r = j % 4, s = r / 2 * 4;
        const uint2 q = pm_part(b.q[r % 2], k % 2), t = pm_part(b.h, k % 2);
        return pm_bytes(((q.x >> s) & 0x0f0f0f0fu) | (((t.x >> (2 * r)) & 0x03030303u) << 4),
                         ((q.y >> s) & 0x0f0f0f0fu) | (((t.y >> (2 * r)) & 0x03030303u) << 4), -32.0f, h.scale(j, side), 0.0f);
    }
};

PM_FORCE uint32_t pm_word(const uint4 & v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// R253: q2_K and q3_K, 16 bytes hold two bits of 4 x 16 weights, and every 16 weights have a scale of their own
template <> struct pm_q<GGML_TYPE_Q2_K> {
    static constexpr int size = sizeof(block_q2_K);
    static constexpr int n_g  = 2;
    static constexpr int run  = 16;
    struct head {
        float d, dmin;
        uint4 s;  // 16 x (a scale in the low four bits, a min in the high ones)
        __device__ __forceinline__ void load(const char * b, int) {
            s = pm_load<uint4>(b);
            const pm_h2 dm = pm_load<pm_h2>(b + 80);
            d    = (float) dm.x * PM_W;
            dmin = (float) dm.y * -PM_W;
        }
        __device__ __forceinline__ uint32_t both(int j, int side) const { return pm_word(s, j / 2) >> (j % 2 * 16 + side * 8); }
        __device__ __forceinline__ float scale(int j, int side) const { return d    * (float) (both(j, side) & 0x0f); }
        __device__ __forceinline__ float min  (int j, int side) const { return dmin * (float) ((both(j, side) >> 4) & 0x0f); }
    };
    struct group { uint4 q; };  // 64 weights

    PM_FORCE group bits(const char * b, int g, int side) { return { pm_load<uint4>(b + 16 + g * 32 + side * 16) }; }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int side, const pm_h2 *) {
        const int   j = k / 2, s = j % 4 * 2;
        const uint2 q = pm_part(b.q, k % 2);
        return pm_bytes((q.x >> s) & 0x03030303u, (q.y >> s) & 0x03030303u, 0.0f, h.scale(j, side), h.min(j, side));
    }
};

template <> struct pm_q<GGML_TYPE_Q3_K> {
    static constexpr int size = sizeof(block_q3_K);  // or sizeof(block_q3_K_padded), see pm_step
    static constexpr int n_g  = 2;
    static constexpr int run  = 16;
    struct head {
        float    d;
        uint4    t;     // the third bits of the 128 weights of this side
        uint32_t s[4];  // 16 scales of 6 bits, 32 too large
        __device__ __forceinline__ void load(const char * b, int side) {
            t = pm_load<uint4>(b + side * 16);
            const uint2    lo = pm_load<uint2>(b + 96);
            const uint32_t hi = pm_load<uint32_t>(b + 104);
            d = (float) pm_load<_Float16>(b + 108) * PM_W;
            s[0] = ( lo.x       & 0x0f0f0f0fu) | ((hi << 4) & 0x30303030u);
            s[1] = ( lo.y       & 0x0f0f0f0fu) | ((hi << 2) & 0x30303030u);
            s[2] = ((lo.x >> 4) & 0x0f0f0f0fu) | ( hi       & 0x30303030u);
            s[3] = ((lo.y >> 4) & 0x0f0f0f0fu) | ((hi >> 2) & 0x30303030u);
        }
        __device__ __forceinline__ float scale(int j, int side) const { return d * (float) ((int) ((s[j / 2] >> (j % 2 * 16 + side * 8)) & 0xff) - 32); }
    };
    struct group { uint4 q; };  // the low two bits of 64 weights

    PM_FORCE group bits(const char * b, int g, int side) { return { pm_load<uint4>(b + 32 + g * 32 + side * 16) }; }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int side, const pm_h2 *) {
        const int   j = k / 2, s = j % 4 * 2;
        const uint2 q = pm_part(b.q, k % 2), t = pm_part(h.t, k % 2);
        return pm_bytes(((q.x >> s) & 0x03030303u) | (((t.x >> j) & 0x01010101u) << 2), ((q.y >> s) & 0x03030303u) | (((t.y >> j) & 0x01010101u) << 2),
                -4.0f, h.scale(j, side), 0.0f);
    }
};

// Bytes from superblock to superblock. Only q3_K needs the value of the caller: 112 (block_q3_K_padded) in the tensors of this backend,
// 110 in the copies of experts from RAM or a file
template <ggml_type type> PM_FORCE int pm_step(int block) { return type == GGML_TYPE_Q3_K ? block : pm_q<type>::size; }

template <> struct pm_q<GGML_TYPE_IQ4_XS> {
    static constexpr int size = sizeof(block_iq4_xs);
    static constexpr int n_g  = 2;
    static constexpr int run  = 32;  // 16 bytes are 32 weights with one scale
    struct head {
        float    d;
        uint32_t hi, lo;
        __device__ __forceinline__ void load(const char * b, int) {
            const uint2 u = pm_load<uint2>(b);
            d  = (float) __builtin_bit_cast(pm_h2, u.x).x * PM_W;
            hi = u.x >> 16;
            lo = u.y;
        }
        __device__ __forceinline__ float scale(int j) const {
            return d * (float) ((int) (((lo >> (4 * j)) & 0x0f) | (((hi >> (2 * j)) & 0x03) << 4)) - 32);
        }
    };
    struct group { uint4 q[2]; };

    PM_FORCE group bits(const char * b, int g, int side) {
        return { { pm_load<uint4>(b + 8 + g * 64 + side * 16), pm_load<uint4>(b + 40 + g * 64 + side * 16) } };
    }
    // lut: the values of two codes
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int side, const pm_h2 * lut) {
        const uint2    q  = pm_part(b.q[k / 4 % 2], k % 2);
        const int      s  = k / 2 % 2 * 4;
        const uint32_t q0 = (q.x >> s) & 0x0f0f0f0fu, q1 = (q.y >> s) & 0x0f0f0f0fu;
        const uint32_t i0 = q0 | (q0 >> 4), i1 = q1 | (q1 >> 4);
        const pm_h2    s2 = (pm_h2) (_Float16) h.scale(k / 4 * 2 + side);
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
    static constexpr int run  = 16;
    struct head {
        __device__ __forceinline__ void load(const char *, int) {}
    };
    struct group { float d[2]; uint4 q[2]; };  // [block]

    PM_FORCE group bits(const char * b, int g, int side) {
        group r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const char * p = b + (g * 2 + i) * sizeof(block_q8_0);
            r.d[i] = (float) pm_load<_Float16>(p) * PM_W;
            r.q[i] = pm_load<uint4>(p + 2 + side * 16);
        }
        return r;
    }
    PM_FORCE pm_h8 decode(const head &, const group & b, int k, int, const pm_h2 *) {
        const uint2 q = pm_part(b.q[k / 2 % 2], k % 2);
        return pm_bytes(q.x ^ 0x80808080u, q.y ^ 0x80808080u, -128.0f, b.d[k / 2 % 2], 0.0f);
    }
};

// The grids of IQ3 have four values n per word and the signs apart: a value with its sign set becomes 128 - n, the others 128 + n.
// v: 128 + n from the table; s: a sign per byte in the low four bits
PM_FORCE uint32_t pm_signed4(uint32_t v, uint32_t s) {
    const uint32_t one = ((s & 0x0f) * 0x00204081u) & 0x01010101u;
    return (v ^ ((one << 8) - one)) + one;
}

template <> struct pm_q<GGML_TYPE_IQ3_S> {
    static constexpr int size = sizeof(block_iq3_s);
    static constexpr int n_g  = 2;
    static constexpr int run  = 64;
    struct head {
        float d;
        __device__ __forceinline__ void load(const char * b, int) { d = (float) pm_load<_Float16>(b) * PM_W; }
    };
    struct group { uint4 q; uint2 s; uint32_t h, c; };  // 64 weights: codes, signs, the ninth bits of the codes, two scales

    PM_FORCE group bits(const char * b, int g, int side) {
        const int i = g * 2 + side;
        return { pm_load<uint4>(b + 2 + i * 16), pm_load<uint2>(b + 74 + i * 8), pm_load<uint16_t>(b + 66 + i * 2), pm_load<uint8_t>(b + 106 + i) };
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int, const pm_h2 * lut) {
        const int      r = k % 8;
        const uint32_t q = pm_word(b.q, r / 2) >> (r % 2 * 16), s = (r / 4 == 0 ? b.s.x : b.s.y) >> (r % 4 * 8), t = b.h >> (r * 2);
        const uint32_t v0 = __builtin_bit_cast(uint32_t, lut[(q & 0xff) | ((t << 8) & 0x100)]);
        const uint32_t v1 = __builtin_bit_cast(uint32_t, lut[((q >> 8) & 0xff) | ((t << 7) & 0x100)]);
        return pm_bytes(pm_signed4(v0, s), pm_signed4(v1, s >> 4), -128.0f, h.d * (float) (1 + 2 * ((b.c >> (r / 4 * 4)) & 0x0f)), 0.0f);
    }
};

template <> struct pm_q<GGML_TYPE_IQ3_XXS> {
    static constexpr int size = sizeof(block_iq3_xxs);
    static constexpr int n_g  = 2;
    static constexpr int run  = 64;
    using head = pm_q<GGML_TYPE_IQ3_S>::head;
    struct group { uint4 q; uint2 s; };  // 64 weights: codes, and for 32 of them 4 x 7 signs with a scale

    PM_FORCE group bits(const char * b, int g, int side) {
        const int i = g * 2 + side;
        return { pm_load<uint4>(b + 2 + i * 16), pm_load<uint2>(b + 66 + i * 8) };
    }
    PM_FORCE pm_h8 decode(const head & h, const group & b, int k, int, const pm_h2 * lut) {
        const int      r = k % 8;
        const uint32_t q = pm_word(b.q, r / 2) >> (r % 2 * 16), a = r / 4 == 0 ? b.s.x : b.s.y, t = (a >> (r % 4 * 7)) & 0x7f;
        const uint32_t s = t | (__builtin_popcount(t) << 7);  // the number of signs in eight weights is even
        const uint32_t v0 = __builtin_bit_cast(uint32_t, lut[q & 0xff]), v1 = __builtin_bit_cast(uint32_t, lut[(q >> 8) & 0xff]);
        return pm_bytes(pm_signed4(v0, s), pm_signed4(v1, s >> 4), -128.0f, h.d * (0.25f + 0.5f * (float) (a >> 28)), 0.0f);
    }
};

// R241: a block of 32 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 times a power of two. All of them fit f16 without rounding, so the power is
// added to the exponents of a table of the upper bytes, and a weight is one byte out of that table with its sign.
template <> struct pm_q<GGML_TYPE_MXFP4> {
    static constexpr int size = 8 * sizeof(block_mxfp4);
    static constexpr int n_g  = 4;
    static constexpr int run  = 32;
    struct head {
        __device__ __forceinline__ void load(const char *, int) {}
    };
    struct group { uint32_t lo, hi; uint4 q; };

    PM_FORCE group bits(const char * b, int g, int side) {
        const char * p = b + (g * 2 + side) * sizeof(block_mxfp4);
        const int    e = 4 * ((int) pm_load<uint8_t>(p) - 127 + 12);  // 2^12: pm_w
        const bool   z = e < -52;                                     // below the normal numbers of f16: weights under 1e-7
        return { z ? 0u : 0x3E3C3800u + (uint32_t) e * 0x01010100u, z ? 0u : 0x46444240u + (uint32_t) e * 0x01010101u, pm_load<uint4>(p + 1) };
    }
    PM_FORCE void four(const group & b, uint32_t n, uint32_t & v0, uint32_t & v1) {
        const uint32_t h = __builtin_amdgcn_perm(b.hi, b.lo, n & 0x07070707u) | ((n & 0x08080808u) << 4);
        v0 = __builtin_amdgcn_perm(0u, h, 0x010C000Cu);
        v1 = __builtin_amdgcn_perm(0u, h, 0x030C020Cu);
    }
    PM_FORCE pm_h8 decode(const head &, const group & b, int k, int, const pm_h2 *) {
        const uint2 q = pm_part(b.q, k % 2);
        const int   s = k / 2 % 2 * 4;
        uint4 v;
        four(b, q.x >> s, v.x, v.y);
        four(b, q.y >> s, v.z, v.w);
        return __builtin_bit_cast(pm_h8, v);
    }
};

// the constant in the decoded weights of a type
template <ggml_type type> constexpr float pm_w = type == GGML_TYPE_MXFP4 ? 4096.0f : PM_W;

template <ggml_type type> constexpr int pm_lut_words = type == GGML_TYPE_IQ3_S ? 512 : type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_XXS ? 256 : 0;

// by 256 threads
template <ggml_type type> PM_FORCE void pm_lut(pm_h2 * lut) {
    for (int i = threadIdx.x; i < pm_lut_words<type>; i += 256) {
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            pm_h2 v;
            v.x = (_Float16) kvalues_iq4nl[i % 16];
            v.y = (_Float16) kvalues_iq4nl[i / 16];
            lut[i] = v;
        } else {
            lut[i] = __builtin_bit_cast(pm_h2, (type == GGML_TYPE_IQ3_S ? iq3s_grid[i] : iq3xxs_grid[i % 256]) | 0x80808080u);
        }
    }
}

// x: the activations in the tiles that a warp reads, [tile of 16 columns][16 tokens][lane], because row by row 16 lanes would
// meet in the same banks of the shared memory; which columns a lane has says pm_col. The rows of the weights that a warp holds:
// NW matrices of NR x 16 rows at w[...], of a superblock. A round takes the tiles k0 ... k0 + NK - 1 of its 16.
// acc[matrix][16 rows][16 tokens]
template <ggml_type type, int NK = 16, int NW, int NR, int NT>
PM_FORCE void pm_round(pm_f8 (&acc)[NW][NR][NT], const char * const (&w)[NW][NR], const pm_h8 * x, const pm_h2 * lut, const int n_group, const int k0 = 0) {
    using Q = pm_q<type>;
    constexpr int n_k = 16 / Q::n_g;
    static_assert(NK % n_k == 0);
    const int lane = threadIdx.x % 32, side = lane / 16;
    typename Q::head h[NW][NR];
#pragma unroll
    for (int i = 0; i < NW * NR; i++) {
        h[i / NR][i % NR].load(w[i / NR][i % NR], side);
    }
#pragma unroll
    for (int g = k0 / n_k; g < (k0 + NK) / n_k; g++) {
        typename Q::group b[NW][NR];
#pragma unroll
        for (int i = 0; i < NW * NR; i++) {
            b[i / NR][i % NR] = Q::bits(w[i / NR][i % NR], g, side);
        }
#pragma unroll
        for (int k = g * n_k; k < (g + 1) * n_k; k++) {
            pm_h8 v[NW][NR];
#pragma unroll
            for (int i = 0; i < NW * NR; i++) {
                v[i / NR][i % NR] = Q::decode(h[i / NR][i % NR], b[i / NR][i % NR], k, side, lut);
            }
            const pm_h8 * xc = x + (k - k0) * (NT * 32) + lane;
#pragma unroll
            for (int t = 0; t < NT; t++) {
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

#endif
