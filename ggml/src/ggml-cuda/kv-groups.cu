// R215: attention over groups of KV cells, see kv-groups.h. One layer is a chain of twelve small kernels in one stream; nothing in it
// depends on a value of the host, so a captured graph replays it at another position as long as the number of blocks is the same.

#include "kv-groups.cuh"

#if defined(GGML_USE_HIP)

#include <cstdio>
#include <cstdlib>

#define KVG_CHECK(call)                                                                               \
    do {                                                                                              \
        const hipError_t err_ = (call);                                                               \
        if (err_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(err_));   \
            abort();                                                                                  \
        }                                                                                             \
    } while (0)

static constexpr int D  = GGML_KVG_D;
static constexpr int H  = GGML_KVG_H;
static constexpr int G  = GGML_KVG_G;
static constexpr int QH = GGML_KVG_QH;

static constexpr float P_UNIT = 4096.0f;  // probabilities of o_far

// query i of KV head h: i = token * G + g
#define KVG_Q(h, i) ((((i) / G) * H + (h)) * G + (i) % G)

typedef _Float16 kvg_half2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float kvg_warp_sum(float x) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, m, 32);
    }
    return x;
}

static __device__ __forceinline__ float kvg_warp_max(float x) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, m, 32));
    }
    return x;
}

// bytes 0 and 2 (or 1 and 3) of a word of f8 e4m3. The bits of an f8, moved by 7, are an f16 of 1/256 of its value
static __device__ __forceinline__ kvg_half2 kvg_f8_02(const uint32_t w) {
    return __builtin_bit_cast(kvg_half2, ((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8)) * (kvg_half2) (256.0f16);
}
static __device__ __forceinline__ kvg_half2 kvg_f8_13(const uint32_t w) {
    return __builtin_bit_cast(kvg_half2, ((w >> 1) & 0x3f803f80u) | (w & 0x80008000u)) * (kvg_half2) (256.0f16);
}

// two codes of 2 bits as f16: 0..3 is -1.5 -0.5 0.5 1.5. Their low bytes are 0, the high ones come out of a table
static __device__ __forceinline__ kvg_half2 kvg_code2(const uint32_t x) {
    return __builtin_bit_cast(kvg_half2, __builtin_amdgcn_perm(0x3e38b8beu, 0x3e38b8beu, ((x & 3u) << 8) | ((x & 12u) << 22) | 0x000c000cu));
}

// one group of 256 lanes per query: scales it, rotates it, 8 bits. Clears what the later kernels add to
static __global__ void kvg_prep_kernel(const char * q, const size_t nb1, const size_t nb2, const float scale, const ggml_kvg_signs signs, const int n_count,
        int8_t * q8, _Float16 * q16, float * qs, int32_t * count, ggml_kvg_box * box) {
    __shared__ float x[D];
    const int i = blockIdx.x;
    const int l = threadIdx.x;

    const float y = ((const float *) (q + (size_t) (i / QH) * nb1 + (size_t) (i % QH) * nb2))[l] * scale;
    q16[i * D + (l & ~3) + ((l & 1) << 1 | (l & 2) >> 1)] = (_Float16) y;
    box->q[i * D + l] = y;

    float cur = (signs.w[l / 32] >> (l % 32)) & 1 ? -y : y;
    for (int h = 1; h < D; h <<= 1) {
        x[l] = cur;
        __syncthreads();
        const float other = x[l ^ h];
        cur = (l & h) ? other - cur : cur + other;
        __syncthreads();
    }
    cur *= 1.0f / 16;

    float top = kvg_warp_max(fabsf(cur));
    float sq  = kvg_warp_sum(y * y);
    if (l % 32 == 0) {
        x[l / 32]     = top;
        x[l / 32 + 8] = sq;
    }
    __syncthreads();
    top = 0.0f;
    sq  = 0.0f;
    #pragma unroll
    for (int w = 0; w < D / 32; w++) {
        top = fmaxf(top, x[w]);
        sq += x[w + 8];
    }
    __syncthreads();
    const float step = fmaxf(top, 1e-20f) / 127.0f;
    const int   v    = (int) rintf(cur / step);
    q8[i * D + l] = (int8_t) v;
    const float sum = kvg_warp_sum((float) v);
    if (l % 32 == 0) {
        x[l / 32] = sum;
    }
    __syncthreads();
    if (l == 0) {
        float s = 0.0f;
        for (int w = 0; w < D / 32; w++) {
            s += x[w];
        }
        qs[i * 3 + 0] = 0.5f * step;
        qs[i * 3 + 1] = 3.0f * s;
        qs[i * 3 + 2] = sq / D;
        if (i < n_count) {
            count[i] = 0;
        }
    }
}

// the cells of this batch, which the graph has just written to RAM, into the ring
static __global__ void kvg_mirror_kernel(const char * k, const char * v, const int32_t * range, char * ring_k, char * ring_v) {
    const int    t = blockIdx.x;
    const int    l = threadIdx.x;  // GGML_KVG_ROW / 4 lanes
    const size_t c = (size_t) range[2 * t] + range[2 * t + 1] - 1;
    const size_t r = c % GGML_KVG_RING;
    ((uint32_t *) (ring_k + r * GGML_KVG_ROW))[l] = ((const uint32_t *) (k + c * GGML_KVG_ROW))[l];
    ((uint32_t *) (ring_v + r * GGML_KVG_ROW))[l] = ((const uint32_t *) (v + c * GGML_KVG_ROW))[l];
}

// how much one group of lanes takes (measured, R215)
static constexpr int SCORE_R = 4;  // times 64 groups of cells
static constexpr int FAR_R   = 1;  // blocks
static constexpr int WORDS   = 4;  // read together; the compiler does not unroll twice as many, and then they go through private memory
static constexpr int NEAR_R  = 1;  // times 64 cells per group of lanes
// Partial sums, one row per query and group of lanes: D values, then the sums of the shares of its warps. Atomics into one row per query, and
// into one sum per query, were 80% of the time of the whole chain
static constexpr int PART       = D + 8;
static constexpr int NEAR_PARTS = GGML_KVG_RING / (64 * NEAR_R);
static constexpr int SCORE_WG   = GGML_KVG_PER / 64 / SCORE_R;  // groups of lanes per block
static __device__ __host__ __forceinline__ int kvg_far_parts(const int n_blocks) { return (n_blocks + FAR_R - 1) / FAR_R; }
static_assert(GGML_KVG_RING % (64 * NEAR_R) == 0);
static_assert(GGML_KVG_RING % 64 == 0 && GGML_KVG_BLOCK % 64 == 0);

// scores of the exact cells, one lane per cell
template <int T>
static __global__ void kvg_near_score_kernel(const char * ring_k, const _Float16 * q16, const int32_t * range, const int first, float * S, float * best) {
    constexpr int GT = G * T;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    float top[GT];
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        top[g] = -1e30f;
    }
    int end[T];
    int last = 0;
    #pragma unroll
    for (int t = 0; t < T; t++) {
        end[t] = range[2 * t] + range[2 * t + 1];
        last   = max(last, end[t]);
    }
    for (int r = 0; r < NEAR_R; r++) {
        const int u0 = (blockIdx.x * NEAR_R + r) * 64;
        if (first + u0 >= last) {
            break;
        }
        const int        c = first + u0 + lane;
        const uint32_t * w = (const uint32_t *) (ring_k + (size_t) (c % GGML_KVG_RING) * GGML_KVG_ROW + h * D);
        float s[GT];
        #pragma unroll
        for (int g = 0; g < GT; g++) {
            s[g] = 0.0f;
        }
        if (c < last) {
            #pragma unroll 4
            for (int i = 0; i < D / 4; i++) {
                const uint32_t  x = w[i];
                const kvg_half2 a = kvg_f8_02(x), b = kvg_f8_13(x);
                #pragma unroll
                for (int g = 0; g < GT; g++) {
                    const kvg_half2 * p = (const kvg_half2 *) (q16 + (size_t) KVG_Q(h, g) * D + i * 4);
                    const kvg_half2 qa = p[0], qb = p[1];
                    s[g] += (float) a.x * (float) qa.x + (float) a.y * (float) qa.y + (float) b.x * (float) qb.x + (float) b.y * (float) qb.y;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < GT; g++) {
            const float v = c < end[g / G] ? s[g] : -1e30f;
            S[((size_t) h * GT + g) * GGML_KVG_RING + u0 + lane] = v;
            top[g] = fmaxf(top[g], v);
        }
    }
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        const float m = kvg_warp_max(top[g]);
        if (lane % 32 == 0) {
            best[((size_t) KVG_Q(h, g) * NEAR_PARTS + blockIdx.x) * 2 + lane / 32] = m;
        }
    }
}

// one lane per four dimensions. The words of eight cells are read together: one by one, each would wait for the one before
template <int T>
static __global__ void kvg_near_value_kernel(const char * ring_v, const float * S, const float * ref, const int32_t * range, const int first, float * out) {
    constexpr int GT = G * T, C = 8;
    __shared__ _Float16 p[GT][64];
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int last = range[2 * (T - 1)] + range[2 * (T - 1) + 1];
    float s[GT][4];
    float zz[GT];
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        s[g][0] = s[g][1] = s[g][2] = s[g][3] = 0.0f;
        zz[g] = 0.0f;
    }
    for (int r = 0; r < NEAR_R; r++) {
        const int u0 = (blockIdx.x * NEAR_R + r) * 64;
        if (first + u0 >= last) {
            break;
        }
        #pragma unroll
        for (int g = 0; g < GT; g++) {
            const float e = expf(S[((size_t) h * GT + g) * GGML_KVG_RING + u0 + lane] - ref[KVG_Q(h, g)]);  // 0 behind the last cell
            p[g][lane] = (_Float16) e;
            zz[g] += e;
        }
        __syncthreads();
        // the ring is a multiple of 64 cells long, so these 64 lie in one piece
        const uint32_t * v = (const uint32_t *) (ring_v + (size_t) ((first + u0) % GGML_KVG_RING) * GGML_KVG_ROW + h * D) + lane;
        for (int c = 0; c < 64; c += C) {
            uint32_t w[C];
            #pragma unroll
            for (int i = 0; i < C; i++) {
                w[i] = v[(size_t) (c + i) * (GGML_KVG_ROW / 4)];
            }
            #pragma unroll
            for (int i = 0; i < C; i += 2) {
                const kvg_half2 a0 = kvg_f8_02(w[i]), b0 = kvg_f8_13(w[i]), a1 = kvg_f8_02(w[i + 1]), b1 = kvg_f8_13(w[i + 1]);
                const kvg_half2 d0 = { a0.x, a1.x }, d1 = { b0.x, b1.x }, d2 = { a0.y, a1.y }, d3 = { b0.y, b1.y };
                #pragma unroll
                for (int g = 0; g < GT; g++) {
                    const kvg_half2 e = *(const kvg_half2 *) &p[g][c + i];
                    s[g][0] = __builtin_amdgcn_fdot2(e, d0, s[g][0], false);
                    s[g][1] = __builtin_amdgcn_fdot2(e, d1, s[g][1], false);
                    s[g][2] = __builtin_amdgcn_fdot2(e, d2, s[g][2], false);
                    s[g][3] = __builtin_amdgcn_fdot2(e, d3, s[g][3], false);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        const int q = KVG_Q(h, g);
        float * o = out + ((size_t) q * NEAR_PARTS + blockIdx.x) * PART;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            o[lane * 4 + j] = s[g][j];
        }
        const float a = kvg_warp_sum(zz[g]);
        if (lane % 32 == 0) {
            o[D + lane / 32] = a;
        }
    }
}

// ref: the best score among the exact cells
static __global__ void kvg_ref_kernel(const float * best, float * ref) {
    const int i = blockIdx.x;
    float m = -1e30f;
    #pragma unroll
    for (int k = threadIdx.x; k < NEAR_PARTS * 2; k += 32) {
        m = fmaxf(m, best[(size_t) i * NEAR_PARTS * 2 + k]);
    }
    m = kvg_warp_max(m);
    if (threadIdx.x == 0) {
        ref[i] = m;
    }
}

// z0: the exact cells and all groups
static __global__ void kvg_total_kernel(const float * o_near, const float * sums, const int n_parts, float * z0) {
    const int i = blockIdx.x;
    float s = 0.0f;
    #pragma unroll
    for (int k = threadIdx.x; k < NEAR_PARTS * 2; k += 32) {
        s += o_near[((size_t) i * NEAR_PARTS + k / 2) * PART + D + k % 2];
    }
    for (int k = threadIdx.x; k < n_parts * 2; k += 32) {
        s += sums[(size_t) i * n_parts * 2 + k];
    }
    s = kvg_warp_sum(s);
    if (threadIdx.x == 0) {
        z0[i] = s;
    }
}

static __device__ __forceinline__ float kvg_f16(const uint16_t x) { return (float) __builtin_bit_cast(_Float16, x); }

// one lane per group: the score of its mean as if all its cells sat there, spread by r2
template <int T>
static __global__ void kvg_score_kernel(const ggml_kvg_block * blocks, const uint32_t * q8, const float * qs, const float * ref, const int n_parts, _Float16 * S, float * sums) {
    constexpr int GT = G * T;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    constexpr int WG = SCORE_WG;
    const ggml_kvg_block * b = blocks + blockIdx.x / WG;
    S += ((size_t) (blockIdx.x / WG) * H + h) * GGML_KVG_PER * GT;
    float zz[GT];
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        zz[g] = 0.0f;
    }
    for (int r = blockIdx.x % WG * SCORE_R; r < (int) (blockIdx.x % WG + 1) * SCORE_R; r++) {
        const uint32_t * w = b->kc[h] + r * 1024;
        int s[GT];
        #pragma unroll
        for (int g = 0; g < GT; g++) {
            s[g] = 0;
        }
        for (int i0 = 0; i0 < 16; i0 += WORDS) {
        uint32_t c[WORDS];
        #pragma unroll
        for (int i = 0; i < WORDS; i++) {
            c[i] = w[(i0 + i) * 64 + lane];
        }
        #pragma unroll
        for (int i = 0; i < WORDS; i++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t x = (c[i] >> (j * 8)) & 0xff;
                x = (x | (x << 12)) & 0x000f000fu;
                x = (x | (x << 6)) & 0x03030303u;
                const uint32_t v = x << 1;  // 0 2 4 6; the 3 that is missing to -3 -1 1 3 comes off once per query
                #pragma unroll
                for (int g = 0; g < GT; g++) {
                    s[g] = __builtin_amdgcn_sudot4(true, q8[(size_t) KVG_Q(h, g) * 64 + (i0 + i) * 4 + j], false, v, s[g], false);
                }
            }
        }
        }
        const ggml_kvg_param p  = b->par[h][r * 64 + lane];
        const float          ks = kvg_f16(p.ks), r2 = kvg_f16(p.r2), ln = kvg_f16(p.ln);
        #pragma unroll
        for (int g = 0; g < GT; g++) {
            const int   q = KVG_Q(h, g);
            const float t = ((float) s[g] - qs[q * 3 + 1]) * qs[q * 3] * ks + ln + 0.5f * qs[q * 3 + 2] * r2 - ref[q];
            const float v = ln < -900.0f ? GGML_KVG_NONE : fmaxf(fminf(t, 80.0f), -900.0f);
            S[(size_t) r * 64 * GT + g * 64 + lane] = (_Float16) v;
            zz[g] += expf(v);
        }
    }
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        const float a = kvg_warp_sum(zz[g]);
        if (lane % 32 == 0) {
            sums[((size_t) KVG_Q(h, g) * n_parts + blockIdx.x) * 2 + lane / 32] = a;
        }
    }
}

// the groups to open, one list per token and KV head, straight into RAM
template <int T>
static __global__ void kvg_choose_kernel(const ggml_kvg_block * blocks, const float * qs, const float * z0, const float tau, _Float16 * S, int32_t * list, int32_t * count) {
    constexpr int GT = G * T;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const ggml_kvg_block * b = blocks + blockIdx.x;
    S += ((size_t) blockIdx.x * H + h) * GGML_KVG_PER * GT;
    float thr[GT];
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        thr[g] = logf(z0[KVG_Q(h, g)] * tau);
    }
    for (int r = 0; r < GGML_KVG_PER / 64; r++) {
        const ggml_kvg_param p  = b->par[h][r * 64 + lane];
        const float          r2 = kvg_f16(p.r2), ln = kvg_f16(p.ln);
        if (ln < -900.0f) {
            continue;
        }
        _Float16 * s = S + (size_t) r * 64 * GT + lane;
        #pragma unroll
        for (int t = 0; t < T; t++) {
            bool any = false;
            #pragma unroll
            for (int g = 0; g < G; g++) {
                const float s2 = qs[(size_t) KVG_Q(h, t * G + g) * 3 + 2] * r2;
                any |= (float) s[(t * G + g) * 64] - ln - 0.5f * s2 + sqrtf(s2) > thr[t * G + g];
            }
            if (any) {
                const int at = atomicAdd(count + t * H + h, 1);
                if (at < GGML_KVG_LIST) {
                    list[(size_t) (t * H + h) * GGML_KVG_LIST + at] = (int32_t) (blockIdx.x * GGML_KVG_PER + r * 64 + lane);
                    #pragma unroll
                    for (int g = 0; g < G; g++) {
                        s[(t * G + g) * 64] = (_Float16) GGML_KVG_NONE;
                    }
                }
            }
        }
    }
}

static __global__ void kvg_post_kernel(const float * ref, const int32_t * count, uint32_t * ticket, const int n_tok, const int layer, ggml_kvg_box * box) {
    const int l = threadIdx.x;
    if (l < n_tok * QH) {
        box->ref[l] = ref[l];
    }
    if (l < n_tok * H) {
        box->count[l] = count[l];
    }
    if (l == 0) {
        box->n_tok = n_tok;
        box->layer = layer;
    }
    __syncthreads();
    if (l == 0) {
        const uint32_t n = ticket[0] + 1;
        ticket[0] = n;
        __hip_atomic_store(&box->post, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// the closed groups: mean V times the share of the group. 128 lanes, two dimensions each
template <int T>
static __global__ void kvg_value_kernel(const ggml_kvg_block * blocks, const int n_blocks, const _Float16 * S, const float * z0, float * out) {
    constexpr int GT = G * T, N = GGML_KVG_PER;
    extern __shared__ _Float16 lds[];
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    float s[2][GT];
    float zz[GT];
    float iz[GT];
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        s[0][g] = s[1][g] = 0.0f;
        zz[g] = 0.0f;
        iz[g] = P_UNIT / z0[KVG_Q(h, g)];
    }
    for (int r = 0; r < FAR_R; r++) {
        const int ib = blockIdx.x * FAR_R + r;
        if (ib >= n_blocks) {
            break;
        }
        const ggml_kvg_block * b  = blocks + ib;
        const _Float16 *       Sb = S + ((size_t) ib * H + h) * N * GT;
        #pragma unroll
        for (int c = 0; c < N; c += 128) {
            const int   j  = c + lane;
            const float vs = kvg_f16(b->par[h][j].vs);
            #pragma unroll
            for (int g = 0; g < GT; g++) {
                const float e = expf((float) Sb[(size_t) (j & ~63) * GT + g * 64 + (j & 63)]);
                zz[g] += e;
                lds[g * N + j] = (_Float16) (e * iz[g] * vs);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const uint32_t * w = b->vc[h] + k * 128 + lane;
            for (int i0 = 0; i0 < N / 16; i0 += WORDS) {
                uint32_t c[WORDS];
                #pragma unroll
                for (int i = 0; i < WORDS; i++) {
                    c[i] = w[(i0 + i) * D];
                }
                #pragma unroll
                for (int i = 0; i < WORDS; i++) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const kvg_half2 v = kvg_code2(c[i] >> (4 * j));
                        #pragma unroll
                        for (int g = 0; g < GT; g++) {
                            s[k][g] = __builtin_amdgcn_fdot2(*(const kvg_half2 *) (lds + g * N + (i0 + i) * 16 + 2 * j), v, s[k][g], false);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < GT; g++) {
        float * o = out + ((size_t) KVG_Q(h, g) * kvg_far_parts(n_blocks) + blockIdx.x) * PART;
        o[lane]       = s[0][g];
        o[lane + 128] = s[1][g];
        const float a = kvg_warp_sum(zz[g]);
        if (lane % 32 == 0) {
            o[D + lane / 32] = a;
        }
    }
}

// one lane waits: when all groups of the next kernel polled the flag, the processor read its cells at 60% of its speed (R214)
static __global__ void kvg_wait_kernel(const uint32_t * ticket, ggml_kvg_box * box, const uint64_t timeout) {
    const uint32_t n  = ticket[0];
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(&box->done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != n) {
        if (wall_clock64() - t0 > timeout) {
            __hip_atomic_store(&box->late, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            break;
        }
        __builtin_amdgcn_s_sleep(2);
    }
}

// one group of 256 lanes per query: adds the parts, turns the closed groups back, divides
static __global__ void kvg_sum_kernel(const ggml_kvg_signs signs, const float * z0, const float * o_near, const float * o_far, const int far_parts, const ggml_kvg_box * box, float * dst) {
    __shared__ float x[D];
    const int i = blockIdx.x;
    const int l = threadIdx.x;
    float near = 0.0f, cur = 0.0f, zz = 0.0f;
    o_near += (size_t) i * NEAR_PARTS * PART;
    o_far  += (size_t) i * far_parts * PART;
    #pragma unroll 8
    for (int k = 0; k < NEAR_PARTS; k++) {
        near += o_near[k * PART + l];
    }
    #pragma unroll 8
    for (int k = 0; k < far_parts; k++) {
        cur += o_far[k * PART + l];
    }
    if (l < 2) {
        for (int k = 0; k < NEAR_PARTS; k++) {
            zz += o_near[k * PART + D + l];
        }
    }
    if (l < 4) {
        for (int k = 0; k < far_parts; k++) {
            zz += o_far[k * PART + D + l];
        }
        x[l] = zz;
    }
    __syncthreads();
    zz = x[0] + x[1] + x[2] + x[3] + box->z[i];
    __syncthreads();
    for (int h = 1; h < D; h <<= 1) {
        x[l] = cur;
        __syncthreads();
        const float other = x[l ^ h];
        cur = (l & h) ? other - cur : cur + other;
        __syncthreads();
    }
    cur *= z0[i] / (16.0f * P_UNIT);
    if ((signs.w[l / 32] >> (l % 32)) & 1) {
        cur = -cur;
    }
    dst[i * D + l] = (cur + near + box->out[i * D + l]) / zz;
}

size_t ggml_kvg_scratch::bytes(int n_blocks) {
    constexpr size_t NQ = GGML_KVG_T * QH;
    return 16 * 256 + NQ * D * (1 + 2) + NQ * 8 * sizeof(float) + sizeof(int32_t) * (GGML_KVG_T * H + 1) +
           NQ * PART * sizeof(float) * (NEAR_PARTS + kvg_far_parts(n_blocks)) + NQ * 2 * sizeof(float) * (NEAR_PARTS + (size_t) n_blocks * SCORE_WG) +
           NQ * GGML_KVG_RING * sizeof(float) + (size_t) n_blocks * GGML_KVG_PER * NQ * sizeof(_Float16);
}

void ggml_kvg_scratch::assign(char * vram, ggml_kvg_box * pinned, int n_blocks) {
    constexpr size_t NQ = GGML_KVG_T * QH;
    const auto take = [&](size_t n) {
        char * p = vram;
        vram += (n + 255) / 256 * 256;
        return p;
    };
    q8     = (int8_t *)   take(NQ * D);
    q16    = (_Float16 *) take(NQ * D * sizeof(_Float16));
    o_near = (float *)    take(NQ * PART * NEAR_PARTS * sizeof(float));
    o_far  = (float *)    take(NQ * PART * kvg_far_parts(n_blocks) * sizeof(float));
    qs     = (float *)    take(NQ * 3 * sizeof(float));
    ref    = (float *)    take(NQ * sizeof(float));
    z0     = (float *)    take(NQ * sizeof(float));
    best   = (float *)    take(NQ * 2 * NEAR_PARTS * sizeof(float));
    sums   = (float *)    take(NQ * 2 * n_blocks * SCORE_WG * sizeof(float));
    count  = (int32_t *)  take(GGML_KVG_T * H * sizeof(int32_t));
    ticket = (uint32_t *) take(sizeof(uint32_t));
    s_near = (float *)    take(NQ * GGML_KVG_RING * sizeof(float));
    s_far  = (_Float16 *) vram;
    box    = pinned;
}

template <int T>
static void kvg_launch(const ggml_kvg_scratch & s, const ggml_kvg_call & c, uint64_t timeout, hipStream_t stream) {
    const ggml_kvg_signs signs = ggml_kvg_signs_get();
    const int  first = c.n_blocks * GGML_KVG_BLOCK;
    const dim3 near_grid(NEAR_PARTS, H);
    const dim3 far_grid(c.n_blocks, H);
    const int  score_parts = c.n_blocks * SCORE_WG;
    const dim3 score_grid(score_parts, H);
    const int  far_parts = kvg_far_parts(c.n_blocks);

    kvg_prep_kernel<<<QH * T, D, 0, stream>>>(c.q, c.q_nb1, c.q_nb2, c.scale, signs, T * H, s.q8, s.q16, s.qs, s.count, s.box);
    kvg_mirror_kernel<<<T, GGML_KVG_ROW / 4, 0, stream>>>(c.k, c.v, c.range, c.ring_k, c.ring_v);
    kvg_near_score_kernel<T><<<near_grid, 64, 0, stream>>>(c.ring_k, s.q16, c.range, first, s.s_near, s.best);
    kvg_ref_kernel<<<QH * T, 32, 0, stream>>>(s.best, s.ref);
    kvg_near_value_kernel<T><<<near_grid, 64, 0, stream>>>(c.ring_v, s.s_near, s.ref, c.range, first, s.o_near);
    kvg_score_kernel<T><<<score_grid, 64, 0, stream>>>(c.blocks, (const uint32_t *) s.q8, s.qs, s.ref, score_parts, s.s_far, s.sums);
    kvg_total_kernel<<<QH * T, 32, 0, stream>>>(s.o_near, s.sums, score_parts, s.z0);
    kvg_choose_kernel<T><<<far_grid, 64, 0, stream>>>(c.blocks, s.qs, s.z0, c.tau, s.s_far, s.box->list, s.count);
    kvg_post_kernel<<<1, 128, 0, stream>>>(s.ref, s.count, s.ticket, T, c.layer, s.box);
    kvg_value_kernel<T><<<dim3(far_parts, H), 128, G * T * GGML_KVG_PER * sizeof(_Float16), stream>>>(c.blocks, c.n_blocks, s.s_far, s.z0, s.o_far);
    kvg_wait_kernel<<<1, 1, 0, stream>>>(s.ticket, s.box, timeout);
    kvg_sum_kernel<<<QH * T, D, 0, stream>>>(signs, s.z0, s.o_near, s.o_far, far_parts, s.box, c.dst);
    KVG_CHECK(hipGetLastError());
}

void ggml_kvg_launch(const ggml_kvg_scratch & s, const ggml_kvg_call & c, hipStream_t stream) {
    static const uint64_t timeout = [] {
        int dev = 0, khz = 0;
        KVG_CHECK(hipGetDevice(&dev));
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) {
            (void) hipGetLastError();
            khz = 100000;
        }
        return (uint64_t) khz * 1000;  // 1 s, below the 2 s after which Windows resets a device
    }();
    switch (c.n_tok) {
        case 1: kvg_launch<1>(s, c, timeout, stream); break;
        case 2: kvg_launch<2>(s, c, timeout, stream); break;
        case 3: kvg_launch<3>(s, c, timeout, stream); break;
        case 4: kvg_launch<4>(s, c, timeout, stream); break;
        default: abort();
    }
}

#endif
