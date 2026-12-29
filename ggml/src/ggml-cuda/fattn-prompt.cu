#include "fattn-prompt.cuh"
#include "fp8.cuh"
#include "prompt-mma.cuh"

#include <algorithm>

#if defined(GGML_USE_HIP)

// R222. One warp owns 16 * TILES tokens of one head and keeps their whole result in registers: no shared memory, no barriers, no second
// pass. That works because the tiles fit together without moving a value between lanes:
//   scores = K x Q:   a lane gets the scores of one token for eight cells, which is what the weights of the next product need;
//   result = V^T x P: the order of the values inside the tiles is free, so a lane takes D/16 neighbours of eight cells and turns them around.
// The weights are f8 and relative to a base that only moves when a larger score turns up, so the result is rescaled a few times per head
// and not at every step.

typedef int fp_i2 __attribute__((ext_vector_type(2)));

PM_FORCE fp_i2 fp_two(uint32_t a, uint32_t b) {
    fp_i2 r;
    r.x = (int) a;
    r.y = (int) b;
    return r;
}

// lane l: row l % 16 of a, column l % 16 of b, both with the values (l / 16) * 8 ... + 7; acc: column l % 16, rows (l / 16) * 8 ... + 7
PM_FORCE void fp_mma(pm_f8 & acc, const fp_i2 & a, const fp_i2 & b) {
#if defined(RDNA4)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
#else
    (void) acc; (void) a; (void) b;
#endif
}

// z + the sum of four f8 values
PM_FORCE float fp_sum4(float z, uint32_t p) {
#if defined(RDNA4)
    return __builtin_amdgcn_dot4_f32_fp8_fp8(p, 0x38383838u, z);
#else
    (void) p;
    return z;
#endif
}

// the value of the lane that has the other eight cells of the same token
PM_FORCE float fp_other(float x) {
    const uint32_t v = __float_as_uint(x);
    return __uint_as_float(__builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false));
}

PM_FORCE float fp_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// w[row], byte column -> w[column], byte row
PM_FORCE void fp_flip4(uint32_t (&w)[4]) {
    const uint32_t a = __builtin_amdgcn_perm(w[1], w[0], 0x05010400), b = __builtin_amdgcn_perm(w[1], w[0], 0x07030602);
    const uint32_t c = __builtin_amdgcn_perm(w[3], w[2], 0x05010400), d = __builtin_amdgcn_perm(w[3], w[2], 0x07030602);
    w[0] = __builtin_amdgcn_perm(c, a, 0x05040100);
    w[1] = __builtin_amdgcn_perm(c, a, 0x07060302);
    w[2] = __builtin_amdgcn_perm(d, b, 0x05040100);
    w[3] = __builtin_amdgcn_perm(d, b, 0x07060302);
}

struct fp_call {
    const char * q;       // f32 [n_tok][n_head][D]
    const char * k;       // f8 [n_cells][heads of the cache][D]
    const char * v;
    const int  * ranges;  // [n_tok] { first cell, cells }
    float      * out;     // [n_tok][n_head][D], or nullptr:
    float      * part;    // [n_tok][n_head][n_part][D], sums that are not divided yet,
    float2     * meta;    // [n_tok][n_head][n_part] { ln of what a weight of 1 stands for, the sum of the weights }
    size_t       q_tok, q_head, k_cell, k_head, v_cell, v_head;  // bytes
    int          n_tok, n_head, n_cells, n_part, share;          // share: heads of q per head of the cache
    float        scale;
};

constexpr int   FP_WARPS = 4;
constexpr int   FP_FULL  = 64 * 2 * 6;  // warps that a RX 9070 XT runs at once: compute units, SIMDs, 256 of 1536 registers each
constexpr float FP_TOP   = 8.0f;  // log2 of a weight that equals the base. f8 ends at 448, so a score may be FP_OVER above the base
constexpr float FP_OVER  = 0.8f;

template <int D, int TILES>
static __global__ void __launch_bounds__(FP_WARPS * 32) fattn_prompt_kernel(const fp_call c) {
    constexpr int NT = D / 16;       // tiles of 16 values
    constexpr int NK = D / 32;       // 16 byte loads of the keys per lane
    constexpr int NW = D / 64;       // words per row of the values and lane
    const int lane = threadIdx.x % 32, slot = lane % 16, side = lane / 16;

    const int per_head = (c.n_tok + 16 * TILES - 1) / (16 * TILES);
    const int per_part = per_head * c.n_head;
    const int warp     = __builtin_amdgcn_readfirstlane(blockIdx.x * FP_WARPS + threadIdx.x / 32);
    const int part     = warp / per_part, head = warp % per_part / per_head, t0 = warp % per_head * (16 * TILES);
    if (part >= c.n_part) {
        return;
    }
    const int cells = ((c.n_cells + c.n_part - 1) / c.n_part + 15) & ~15;
    const int begin = part * cells, end = min(begin + cells, c.n_cells);

    // tile 2g + u has the values 32g + 16 side + 8u ... + 7 of q and of the keys, so both sides read one cache line of a key
    fp_i2 q[TILES][NT];
    int   lo[TILES], hi[TILES];
    int   lo_all = c.n_cells, lo_max = 0, hi_all = 0, hi_min = c.n_cells;
#pragma unroll
    for (int j = 0; j < TILES; j++) {
        const int  t    = t0 + 16 * j + slot;
        const bool live = t < c.n_tok;
        const float * p = (const float *) (c.q + (size_t) (live ? t : 0) * c.q_tok + (size_t) head * c.q_head);
        for (int i = 0; i < NT; i++) {
            uint32_t w[2] = { 0, 0 };
#pragma unroll
            for (int b = 0; b < 8; b++) {
                w[b / 4] |= (uint32_t) ggml_cuda_fp32_to_f8_e4m3(p[i / 2 * 32 + side * 16 + i % 2 * 8 + b]) << (8 * (b % 4));
            }
            q[j][i] = fp_two(w[0], w[1]);
        }
        lo[j] = live && c.ranges != nullptr ? c.ranges[2 * t] : 0;
        hi[j] = !live ? 0 : c.ranges != nullptr ? lo[j] + c.ranges[2 * t + 1] : c.n_cells;
    }
    if (c.ranges != nullptr) {
        for (int t = t0; t < min(t0 + 16 * TILES, c.n_tok); t++) {
            const int a = c.ranges[2 * t], b = a + c.ranges[2 * t + 1];
            lo_all = min(lo_all, a);
            lo_max = max(lo_max, a);
            hi_all = max(hi_all, b);
            hi_min = min(hi_min, b);
        }
    } else {
        lo_all = 0;
        hi_all = c.n_cells;
    }
    hi_min = t0 + 16 * TILES > c.n_tok ? 0 : hi_min;
    lo_all = max(lo_all & ~15, begin);
    hi_all = min(hi_all, end);

    pm_f8 acc[TILES][NT];
    float base[TILES], z[TILES];  // log2 of the weight FP_TOP; the sum of the weights
#pragma unroll
    for (int j = 0; j < TILES; j++) {
#pragma unroll
        for (int i = 0; i < NT; i++) {
            acc[j][i] = 0.0f;
        }
        base[j] = -1e30f;
        z[j]    = 0.0f;
    }

    const float  to_log2 = c.scale * 1.44269504f;
    const char * pk      = c.k + (size_t) (head / c.share) * c.k_head + side * 16 + slot * c.k_cell;
    const char * pv      = c.v + (size_t) (head / c.share) * c.v_head + slot * NT + side * 8 * c.v_cell;
#pragma unroll 1
    for (int c0 = lo_all; c0 < hi_all; c0 += 16) {
        uint4 k[NK];
#pragma unroll
        for (int i = 0; i < NK; i++) {
            k[i] = pm_load<uint4>(pk + (size_t) c0 * c.k_cell + i * 32);
        }
        uint32_t v[NW][8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const char * p = pv + ((size_t) c0 + r) * c.v_cell;
            if constexpr (NW == 4) {
                const uint4 w = pm_load<uint4>(p);
                v[0][r] = w.x; v[1][r] = w.y; v[2][r] = w.z; v[3][r] = w.w;
            } else {
                static_assert(NW == 2, "heads of 128 or 256");
                const uint2 w = pm_load<uint2>(p);
                v[0][r] = w.x; v[1][r] = w.y;
            }
        }

        fp_i2 p[TILES];
#pragma unroll
        for (int j = 0; j < TILES; j++) {
            pm_f8 s = 0.0f;
#pragma unroll
            for (int i = 0; i < NK; i++) {
                fp_mma(s, fp_two(k[i].x, k[i].y), q[j][2 * i]);
                fp_mma(s, fp_two(k[i].z, k[i].w), q[j][2 * i + 1]);
            }
            s *= to_log2;
            if (c0 + 16 > hi_min || c0 < lo_max) {
#pragma unroll
                for (int r = 0; r < 8; r++) {
                    const int cell = c0 + side * 8 + r;
                    s[r] = cell >= lo[j] && cell < hi[j] ? s[r] : -INFINITY;
                }
            }
            float top = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])), fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
            if (__builtin_amdgcn_ballot_w32(top > base[j] + FP_OVER)) {
                top = fmaxf(top, fp_other(top));
                const float next = top > base[j] + FP_OVER ? top : base[j];
                const float w    = fp_exp2(base[j] - next);
                base[j] = next;
                z[j]   *= w;
#pragma unroll
                for (int i = 0; i < NT; i++) {
                    acc[j][i] *= w;
                }
            }
            const float add = FP_TOP - base[j];
            uint32_t    h[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                h[r] = ggml_cuda_fp32x2_to_f8_e4m3_p(make_float2(fp_exp2(s[2 * r] + add), fp_exp2(s[2 * r + 1] + add)));
            }
            p[j] = fp_two(__builtin_amdgcn_perm(h[1], h[0], 0x05040100), __builtin_amdgcn_perm(h[3], h[2], 0x05040100));
            z[j] = fp_sum4(fp_sum4(z[j], (uint32_t) p[j].x), (uint32_t) p[j].y);
        }

#pragma unroll
        for (int w = 0; w < NW; w++) {
            uint32_t a[4], b[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                a[r] = v[w][r];
                b[r] = v[w][r + 4];
            }
            fp_flip4(a);
            fp_flip4(b);
#pragma unroll
            for (int r = 0; r < 4; r++) {
#pragma unroll
                for (int j = 0; j < TILES; j++) {
                    fp_mma(acc[j][4 * w + r], fp_two(a[r], b[r]), p[j]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < TILES; j++) {
        const float  sum = z[j] + fp_other(z[j]);
        const float  inv = c.out == nullptr ? 1.0f : sum > 0.0f ? 1.0f / sum : 0.0f;
        const int    t   = t0 + 16 * j + slot;
        const size_t row = (size_t) t * c.n_head + head;
        if (t >= c.n_tok) {
            continue;
        }
        if (c.out == nullptr && side == 0) {
            c.meta[row * c.n_part + part] = make_float2((base[j] - FP_TOP) * 0.693147181f, sum);
        }
        float * o = (c.out == nullptr ? c.part + (row * c.n_part + part) * D : c.out + row * D) + side * (D / 2);
#pragma unroll
        for (int r = 0; r < 8; r++) {
#pragma unroll
            for (int i = 0; i < NT; i += 4) {
                pm_store(o + r * NT + i, make_float4(acc[j][i][r] * inv, acc[j][i + 1][r] * inv, acc[j][i + 2][r] * inv, acc[j][i + 3][r] * inv));
            }
        }
    }
}

static int fp_warps(const ggml_tensor * dst) {
    const int tokens = dst->src[0]->ne[0] == 256 ? 16 : 32;  // of a warp
    return (int) ((dst->src[0]->ne[1] + tokens - 1) / tokens * dst->src[0]->ne[2]);
}

int ggml_cuda_fattn_prompt_parts(const ggml_tensor * dst) {
    static const int min_rows = [] {
        const char * env = getenv("GGML_ROCM_FATTN_PROMPT");  // the least tokens of a batch, 0: never
        return env != nullptr ? atoi(env) : 12;
    }();
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    const int64_t D = Q->ne[0];
    if (min_rows <= 0 || Q->ne[1] < min_rows || (D != 128 && D != 256) || Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            K->type != GGML_TYPE_F8_E4M3 || V->type != GGML_TYPE_F8_E4M3 || K->ne[1] % 16 != 0 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0 ||
            M == nullptr || M->type != GGML_TYPE_I32 || M->ne[0] != 2 || M->ne[1] < Q->ne[1] || !ggml_is_contiguous(M)) {
        return 0;
    }
    return std::min(std::max(FP_FULL / fp_warps(dst), 1), 8);
}

void ggml_cuda_fattn_prompt(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const ggml_cuda_fattn_cells & cells, float * out,
        int n_part, float * part, float2 * part_meta) {
    GGML_ASSERT(out == nullptr ? part != nullptr && part_meta != nullptr : n_part == 1);
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fp_call c;
    c.q       = (const char *) Q->data;
    c.k       = cells.k;
    c.v       = cells.v;
    c.ranges  = cells.ranges;
    c.out     = out;
    c.part    = part;
    c.meta    = part_meta;
    c.q_tok   = Q->nb[1];
    c.q_head  = Q->nb[2];
    c.k_cell  = K->nb[1];
    c.k_head  = K->nb[2];
    c.v_cell  = V->nb[1];
    c.v_head  = V->nb[2];
    c.n_tok   = (int) Q->ne[1];
    c.n_head  = (int) Q->ne[2];
    c.n_cells = cells.n_cells;
    c.n_part  = n_part;
    c.share   = (int) (Q->ne[2] / K->ne[2]);
    c.scale   = ggml_get_op_params_f32(dst, 0);

    const dim3 blocks((fp_warps(dst) * n_part + FP_WARPS - 1) / FP_WARPS);
    if (Q->ne[0] == 256) {
        fattn_prompt_kernel<256, 1><<<blocks, FP_WARPS * 32, 0, ctx.stream()>>>(c);
    } else {
        fattn_prompt_kernel<128, 2><<<blocks, FP_WARPS * 32, 0, ctx.stream()>>>(c);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif
