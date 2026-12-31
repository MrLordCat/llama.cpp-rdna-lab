// R185: the routed experts of NemoChonk in four launches (begin, up, down, sum) instead of about eighteen, with an
// arithmetic the CPU can repeat bit for bit. See latent-moe.h for the rules, latent-moe-cpu.cpp for the other side.
// This file is compiled without fast math (ggml-hip/CMakeLists.txt).

#include "latent-moe.cuh"

#if defined(GGML_USE_HIP)

#include <cstdio>
#include <cstdlib>

#if defined(__FAST_MATH__)
#error "latent-moe.cu has to be compiled without fast math"
#endif

#define LMOE_CHECK(call)                                                                              \
    do {                                                                                              \
        const hipError_t err_ = (call);                                                               \
        if (err_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(err_));   \
            abort();                                                                                  \
        }                                                                                             \
    } while (0)

#define LMOE_DEV static __device__ __forceinline__

LMOE_DEV uint32_t lmoe_bits(const float x) {
    return __builtin_bit_cast(uint32_t, x);
}

LMOE_DEV float lmoe_float(const uint32_t x) {
    return __builtin_bit_cast(float, x);
}

LMOE_DEV float lmoe_rcp(const float a) {
    float y = lmoe_float(GGML_LMOE_RCP - lmoe_bits(a));
    for (int i = 0; i < 3; i++) {
        const float e = __builtin_fmaf(-a, y, 1.0f);
        y = __builtin_fmaf(y, e, y);
    }
    return y;
}

// (relu(limit * tanh(y / limit)))^2
LMOE_DEV float lmoe_act(const float y, const float inv_limit, const float limit) {
    const float t = y * inv_limit;
    float th;
    if (t < GGML_LMOE_TANH_LO) {
        const float z = t * t;
        float p = GGML_LMOE_TP[0];
        p  = __builtin_fmaf(p, z, GGML_LMOE_TP[1]);
        p  = __builtin_fmaf(p, z, GGML_LMOE_TP[2]);
        p  = __builtin_fmaf(p, z, GGML_LMOE_TP[3]);
        p  = __builtin_fmaf(p, z, GGML_LMOE_TP[4]);
        th = __builtin_fmaf(p * z, t, t);
    } else {
        const float tc = t < GGML_LMOE_TANH_HI ? t : GGML_LMOE_TANH_HI;
        const float u  = tc + tc;
        const float n  = __builtin_rintf(u * GGML_LMOE_LOG2E);
        float r = __builtin_fmaf(n, GGML_LMOE_LN2_HI, u);
        r = __builtin_fmaf(n, GGML_LMOE_LN2_LO, r);
        float e = GGML_LMOE_EP[0];
        e = __builtin_fmaf(e, r, GGML_LMOE_EP[1]);
        e = __builtin_fmaf(e, r, GGML_LMOE_EP[2]);
        e = __builtin_fmaf(e, r, GGML_LMOE_EP[3]);
        e = __builtin_fmaf(e, r, GGML_LMOE_EP[4]);
        e = __builtin_fmaf(e, r, GGML_LMOE_EP[5]);
        e = __builtin_fmaf(e, r * r, r);
        e = e + 1.0f;
        e = lmoe_float(lmoe_bits(e) + ((uint32_t) (int) n << 23));
        th = __builtin_fmaf(-2.0f, lmoe_rcp(e + 1.0f), 1.0f);
    }
    const float v = limit * th;
    const float h = v * v;
    return t > 0.0f && h >= GGML_LMOE_TINY ? h : 0.0f;
}

// the value of lane ^ O; every lane of the warp has to be active. The header's version goes through the LDS hardware.
template <int O>
LMOE_DEV uint32_t lmoe_xor(const uint32_t x) {
#if defined(RDNA3) || defined(RDNA4)
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        constexpr uint32_t lo = O == 8 ? 0xfedcba98u : O == 4 ? 0x32107654u : O == 2 ? 0x54761032u : 0x67452301u;
        constexpr uint32_t hi = O == 8 ? 0x76543210u : O == 4 ? 0xba98fedcu : O == 2 ? 0xdcfe98bau : 0xefcdab89u;
        return __builtin_amdgcn_permlane16(x, x, lo, hi, false, false);
    }
#else
    return __shfl_xor_sync(0xffffffff, x, O, 32);
#endif
}

template <int O>
LMOE_DEV float lmoe_xor(const float x) {
    return lmoe_float(lmoe_xor<O>(lmoe_bits(x)));
}

LMOE_DEV float lmoe_warp_max(float x) {
    x = __builtin_fmaxf(x, lmoe_xor<16>(x));
    x = __builtin_fmaxf(x, lmoe_xor<8>(x));
    x = __builtin_fmaxf(x, lmoe_xor<4>(x));
    x = __builtin_fmaxf(x, lmoe_xor<2>(x));
    return __builtin_fmaxf(x, lmoe_xor<1>(x));
}

// the partial sums of a warp, 16, 8, 4, 2 and 1 apart
LMOE_DEV float lmoe_warp_sum(float x) {
    x = x + lmoe_xor<16>(x);
    x = x + lmoe_xor<8>(x);
    x = x + lmoe_xor<4>(x);
    x = x + lmoe_xor<2>(x);
    return x + lmoe_xor<1>(x);
}

// the same for eight sums at once: lane l returns sum l / 4. The lanes split the sums between them on the way, so that
// each addition is still between the same two partial sums, but only 9 values cross instead of 40
LMOE_DEV float lmoe_warp_sum8(const float * s) {
    const int l = threadIdx.x;
    float a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const bool u = l & 16;
        a[i] = (u ? s[i + 4] : s[i]) + lmoe_xor<16>(u ? s[i] : s[i + 4]);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const bool u = l & 8;
        b[i] = (u ? a[i + 2] : a[i]) + lmoe_xor<8>(u ? a[i] : a[i + 2]);
    }
    const bool u = l & 4;
    float x = (u ? b[1] : b[0]) + lmoe_xor<4>(u ? b[0] : b[1]);
    x = x + lmoe_xor<2>(x);
    return x + lmoe_xor<1>(x);
}

// 32 values, one per lane, to a block; returns the four quantized values of the group of lanes (lane & ~3)
LMOE_DEV uint32_t lmoe_quantize(const float a, float & d) {
    const float amax = lmoe_warp_max(__builtin_fabsf(a));
    int q = 0;
    d = 0.0f;
    if (amax > GGML_LMOE_TINY) {
        const float id = 127.0f * lmoe_rcp(amax);
        q = (int) __builtin_rintf(a * id);
        d = amax * GGML_LMOE_D;
    }
    uint32_t p = (uint32_t) (q & 0xFF) << (8 * (threadIdx.x & 3));
    p |= lmoe_xor<1>(p);
    p |= lmoe_xor<2>(p);
    return p;
}

LMOE_DEV void lmoe_store(ggml_lmoe_block * b, const float d, const uint32_t q4) {
    const int lane = threadIdx.x & 31;
    if ((lane & 3) == 0) {
        ((uint32_t *) b->q)[lane / 4] = q4;
    }
    if (lane == 1) {
        b->d = d;
    }
}

struct lmoe_w4 { uint32_t q[4]; };

LMOE_DEV lmoe_w4 lmoe_load_w(const char * p) {
    lmoe_w4 r;
    __builtin_memcpy(&r, p + 1, sizeof(r));
    return r;
}

// the values of an MXFP4 block, doubled
LMOE_DEV void lmoe_unpack(const lmoe_w4 & w, uint32_t * v) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
            const uint32_t n   = hi ? w.q[i] >> 4 : w.q[i];
            const uint32_t sel = n & 0x07070707;
            const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
            const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
            v[i + 4 * hi] = __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((n & 0x08080808u) >> 1));
        }
    }
}

LMOE_DEV int lmoe_dot8(const uint32_t * v, const int * x) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
#if defined(RDNA3) || defined(RDNA4)
        s = __builtin_amdgcn_sudot4(true, (int) v[i], true, x[i], s, false);
#else
        for (int b = 0; b < 32; b += 8) {
            s += (int) (int8_t) (v[i] >> b) * (int) (int8_t) (x[i] >> b);
        }
#endif
    }
    return s;
}

// the 32 products of an MXFP4 block (doubled values) with 32 quantized activations
LMOE_DEV int lmoe_dot(const lmoe_w4 & w, const int * x) {
    uint32_t v[8];
    lmoe_unpack(w, v);
    return lmoe_dot8(v, x);
}

// Quantizes the inputs, copies what the later launches need of the graph (the allocator may put the result on the
// router weights), and steps the expert cache. Layout of the cache state: see ggml_cuda_expert_cache_step_kernel, whose
// CLOCK policy this one shares. What is new: a missing expert gets its slot at once but not its weights. It is computed
// on the CPU now, and a copy into the slot runs in the background. Two tables say which slots hold what the map promises:
// want[s] is the ticket of the slot's owner, filled[s], written by the copies, that of the last expert that reached it.
// R210: with last_g (the call that used each expert last) a missing expert only gets a slot when it was used later than the
// expert it would replace. The CPU computes the others and nothing is copied. On one card NemoChonk misses 70 experts per token,
// and most of them are not asked for again soon: a third of the copies gives the same hits, and the copies had taken
// the bandwidth of the RAM from the threads that compute.
static __global__ void ggml_lmoe_begin_kernel(const char * x, const size_t x_stride, const char * ids, const size_t ids_nb0,
        const size_t ids_nb1, const char * w, const size_t w_nb0, const size_t w_nb1, const int n_used, const int n_tok,
        ggml_lmoe_block * x_out, float * w_out, int32_t * loc, uint32_t * seq, int32_t * meta, uint32_t * want_g, const uint32_t * filled_g,
        int32_t * last_g, const int n_exp, const int cap, const int S, ggml_lmoe_box * box, const uint64_t job, const float inv_limit, const float limit) {
    extern __shared__ int32_t lds[];
    const int n_in = n_used * n_tok;

    // lds: map[n_exp] owner[cap] ref[cap] use[cap] want[cap] filled[cap] midx[cap] ids[n_in] last[n_in] n_miss call
    const int n_state = meta ? n_exp + 3 * cap : 0;
    int32_t * ids_l   = lds + (meta ? n_state + 3 * cap : 0);
    int32_t * last_l  = ids_l + n_in;
    for (int k = threadIdx.x; k < n_state; k += blockDim.x) {
        lds[k] = meta[k];
    }
    if (meta) {
        for (int k = threadIdx.x; k < cap; k += blockDim.x) {
            lds[n_state + k]       = (int32_t) want_g[k];
            lds[n_state + cap + k] = (int32_t) filled_g[k];
        }
    }
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        const int t = i / n_used;
        const int k = i % n_used;
        const int32_t e = *(const int32_t *) (ids + t * ids_nb1 + k * ids_nb0);
        ids_l[i] = e;
        w_out[i] = *(const float *) (w + t * w_nb1 + k * w_nb0);
        if (!meta) {
            loc[i] = e;
        } else if (last_g) {
            last_l[i] = last_g[e];
        }
    }
    __syncthreads();

    // warp 0 walks the cache, the others quantize
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int w0   = meta ? 1 : 0;
    const int nw   = blockDim.x / 32 - w0;
    if (warp >= w0) {
        for (int i = warp - w0; i < n_tok * GGML_LMOE_NB_IN; i += nw) {
            const int t = i / GGML_LMOE_NB_IN;
            const int b = i % GGML_LMOE_NB_IN;
            const float a = ((const float *) (x + t * x_stride))[b * GGML_LMOE_QK + lane];
            float d;
            const uint32_t q4 = lmoe_quantize(a, d);
            lmoe_store(x_out + i, d, q4);
            if (meta) {
                lmoe_store(box->x + i, d, q4);
            }
        }
    }
    int32_t * n_miss_l = last_l + n_in;
    if (meta && threadIdx.x == 0) {
        int32_t * map    = lds;
        int32_t * owner  = map + n_exp;
        int32_t * ref    = owner + cap;
        int32_t * use    = ref + cap;
        int32_t * want   = use + cap;
        int32_t * filled = want + cap;
        int32_t * midx   = filled + cap;
        int32_t * hdr    = meta + n_state;  // hand, call, n_miss (global)

        int call = hdr[1] + 1;
        if (call <= 0) {  // wrapped: no slot may carry a stale stamp
            for (int s = 0; s < cap; s++) {
                use[s] = 0;
            }
            call = 1;
        }
        hdr[1] = call;

        int      hand   = hdr[0];
        int      n_miss = 0;
        int      n_pair = 0;
        uint32_t ticket = want_g[cap];
        for (int i = 0; i < n_in; i++) {
            const int e = ids_l[i];
            int s = map[e];  // -1: not cached, below: as well, and it is number -2 - s of this request
            if (s == -1) {
                for (;;) {
                    if (use[hand] != call) {
                        if (ref[hand] == 0) {
                            break;
                        }
                        ref[hand] = 0;
                    }
                    hand = hand + 1 == S ? 0 : hand + 1;
                }
                // the hand stays at a slot that is not given away. A cache that was emptied counts its calls anew
                if (!last_g || owner[hand] < 0 || (last_l[i] < call && last_l[i] > use[hand])) {
                    s = hand;
                    hand = hand + 1 == S ? 0 : hand + 1;
                    if (owner[s] >= 0) {
                        map[owner[s]] = -1;
                    }
                    owner[s] = e;
                    map[e]   = s;
                    want[s]  = (int32_t) ++ticket;
                }
            }
            if (s >= 0 && want[s] == filled[s]) {
                loc[i] = s;
            } else {
                int m = s >= 0 ? (use[s] == call ? midx[s] : -1) : -2 - s;
                if (m < 0) {
                    m = n_miss++;
                    if (s >= 0) {
                        midx[s] = m;
                    } else {
                        map[e] = -2 - m;
                    }
                    box->miss_e[m] = e;
                    box->miss_s[m] = s;
                    box->miss_w[m] = s >= 0 ? (uint32_t) want[s] : 0;
                }
                box->pair_m[n_pair] = m;
                box->pair_t[n_pair] = i / n_used;
                loc[i] = -1 - n_pair;
                n_pair++;
            }
            if (s >= 0) {
                ref[s] = 1;
                use[s] = call;
            }
        }
        if (last_g) {
            for (int i = 0; i < n_in; i++) {
                if (map[ids_l[i]] < 0) {
                    map[ids_l[i]] = -1;
                }
            }
        }
        hdr[0] = hand;
        hdr[2] = n_miss;
        want_g[cap]   = ticket;
        n_miss_l[0]   = n_miss;
        n_miss_l[1]   = call;
        if (n_miss > 0) {
            box->n_miss    = n_miss;
            box->n_pair    = n_pair;
            box->n_tok     = n_tok;
            box->inv_limit = inv_limit;
            box->limit     = limit;
            box->job       = job;
        }
    }
    if (!meta) {
        return;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && n_miss_l[0] > 0) {
        const uint32_t s = *seq + 1;
        *seq = s;
        __threadfence_system();
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int k = threadIdx.x; k < n_state; k += blockDim.x) {
        meta[k] = lds[k];
    }
    for (int k = threadIdx.x; k < cap; k += blockDim.x) {
        want_g[k] = (uint32_t) lds[n_state + k];
    }
    for (int i = threadIdx.x; last_g && i < n_in; i += blockDim.x) {
        last_g[ids_l[i]] = n_miss_l[1];
    }
}

// up + activation + quantization; a warp computes the 32 rows of one hidden block, its lanes hold one input block each
constexpr int LMOE_UP_WARPS = 4;

static __global__ void ggml_lmoe_up_kernel(const char * up, const size_t stride, const int32_t * __restrict__ loc,
        const ggml_lmoe_block * __restrict__ x, ggml_lmoe_block * __restrict__ h, const int n_used, const float inv_limit, const float limit) {
    const int pair = blockIdx.y;
    const int slot = loc[pair];
    if (slot < 0) {
        return;
    }
    const int  b    = blockIdx.x * LMOE_UP_WARPS + threadIdx.y;
    const int  lane = threadIdx.x;
    const bool on   = lane < GGML_LMOE_NB_IN;

    int   xq[8] = {};
    float xd    = 0.0f;
    if (on) {
        const ggml_lmoe_block * xb = x + pair / n_used * GGML_LMOE_NB_IN + lane;
        xd = xb->d;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            xq[i] = ((const int *) xb->q)[i];
        }
    }
    const char * p = up + (size_t) slot * stride + (size_t) (b * GGML_LMOE_QK) * GGML_LMOE_ROW_UP + lane * GGML_LMOE_BLOCK;

    constexpr int R = 4;  // rows whose weights are loaded together
    float y = 0.0f;
#pragma unroll 1
    for (int r = 0; r < GGML_LMOE_QK; r += R) {
        lmoe_w4  w[R];
        uint32_t e[R];
        float    s[R] = {};
        if (on) {
#pragma unroll
            for (int i = 0; i < R; i++) {
                e[i] = (uint32_t) (uint8_t) p[(r + i) * GGML_LMOE_ROW_UP];
                w[i] = lmoe_load_w(p + (r + i) * GGML_LMOE_ROW_UP);
            }
#pragma unroll
            for (int i = 0; i < R; i++) {
                s[i] = lmoe_float(e[i] << 23) * xd * (float) lmoe_dot(w[i], xq);
            }
        }
#pragma unroll
        for (int i = 0; i < R; i++) {
            const float v = lmoe_warp_sum(s[i]);
            if (lane == r + i) {
                y = v;
            }
        }
    }
    float d;
    const uint32_t q4 = lmoe_quantize(lmoe_act(y, inv_limit, limit), d);
    lmoe_store(h + pair * GGML_LMOE_NB_FF + b, d, q4);
}

// down; a warp computes LMOE_DOWN_ROWS rows, each lane holds four hidden blocks
constexpr int LMOE_DOWN_WARPS = 4;
constexpr int LMOE_DOWN_ROWS  = 4;

static __global__ void ggml_lmoe_down_kernel(const char * down, const size_t stride, const int32_t * __restrict__ loc,
        const ggml_lmoe_block * __restrict__ h, float * __restrict__ out) {
    const int pair = blockIdx.y;
    const int slot = loc[pair];
    if (slot < 0) {
        return;
    }
    const int row  = (blockIdx.x * LMOE_DOWN_WARPS + threadIdx.y) * LMOE_DOWN_ROWS;
    const int lane = threadIdx.x;
    constexpr int N = GGML_LMOE_NB_FF / 32;

    int   xq[N][8];
    float xd[N];
#pragma unroll
    for (int j = 0; j < N; j++) {
        const ggml_lmoe_block * hb = h + pair * GGML_LMOE_NB_FF + 32 * j + lane;
        xd[j] = hb->d;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            xq[j][i] = ((const int *) hb->q)[i];
        }
    }
    const char * p = down + (size_t) slot * stride + (size_t) row * GGML_LMOE_ROW_DOWN + lane * GGML_LMOE_BLOCK;
#pragma unroll 1
    for (int r = 0; r < LMOE_DOWN_ROWS; r++) {
        lmoe_w4  w[N];
        uint32_t e[N];
#pragma unroll
        for (int j = 0; j < N; j++) {
            const char * pj = p + (size_t) r * GGML_LMOE_ROW_DOWN + 32 * j * GGML_LMOE_BLOCK;
            e[j] = (uint32_t) (uint8_t) pj[0];
            w[j] = lmoe_load_w(pj);
        }
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < N; j++) {
            s = __builtin_fmaf(lmoe_float(e[j] << 23) * xd[j], (float) lmoe_dot(w[j], xq[j]), s);
        }
        s = lmoe_warp_sum(s);
        if (lane == 0) {
            out[pair * GGML_LMOE_N_IN + row + r] = s;
        }
    }
}

// The weighted sum over the experts of a token. Waits for the CPU if one of them is there. A block is 256 of the 768 rows.
static __global__ void ggml_lmoe_sum_kernel(const int32_t * __restrict__ loc, const float * __restrict__ w, const float * __restrict__ out,
        const uint32_t * __restrict__ seq, ggml_lmoe_box * box, const uint64_t timeout, char * __restrict__ dst, const size_t dst_stride,
        const int n_used) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (box != nullptr) {
        if (threadIdx.x == 0) {
            bool wait = false;
            for (int k = 0; k < n_used; k++) {
                wait = wait || loc[t * n_used + k] < 0;
            }
            if (wait) {
                const uint32_t s  = *seq;
                const uint64_t t0 = wall_clock64();
                while (__hip_atomic_load(&box->done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != s) {
                    if (wall_clock64() - t0 > timeout) {
                        __hip_atomic_store(&box->error, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(4);
                }
            }
        }
        __syncthreads();
    }
    float acc = 0.0f;
    for (int k = 0; k < n_used; k++) {
        const int i = t * n_used + k;
        const int l = loc[i];
        const float v = l >= 0 ? out[i * GGML_LMOE_N_IN + r] : box->out[(-1 - l) * GGML_LMOE_N_IN + r];
        acc = k == 0 ? w[i] * v : __builtin_fmaf(w[i], v, acc);
    }
    ((float *) (dst + t * dst_stride))[r] = acc;
}

// R195: a prompt. The tokens of an expert share the load of its weights, up to GGML_LMOE_TILE of them. The host decides
// which experts the CPU computes (runtime_expert_cpu.inc), so there is no mailbox here.

// inputs to blocks, for the card (x) and in the order the CPU wants them (x8)
static __global__ void ggml_lmoe_prompt_x_kernel(const char * __restrict__ x, const size_t x_stride, const int n_tok,
        ggml_lmoe_block * __restrict__ x_out, ggml_lmoe_x8 * __restrict__ x8) {
    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= n_tok * GGML_LMOE_NB_IN) {
        return;
    }
    const int lane = threadIdx.x;
    const float a = ((const float *) (x + (size_t) (i / GGML_LMOE_NB_IN) * x_stride))[i % GGML_LMOE_NB_IN * GGML_LMOE_QK + lane];
    float d;
    const uint32_t q4 = lmoe_quantize(a, d);
    lmoe_store(x_out + i, d, q4);
    uint32_t s = (uint32_t) (int) (int8_t) (q4 >> (8 * (lane & 3)));
    s += lmoe_xor<16>(s);
    s += lmoe_xor<8>(s);
    s += lmoe_xor<4>(s);
    s += lmoe_xor<2>(s);
    s += lmoe_xor<1>(s);
    ggml_lmoe_x8 & g = x8[i / 8];
    if ((lane & 3) == 0) {
        ((uint32_t *) g.q[lane / 4])[i % 8] = q4;
    }
    if (lane == 1) {
        g.d[i % 8] = d;
    }
    if (lane == 2) {
        g.c[i % 8] = 12 * (int32_t) s;
    }
}

static __global__ void ggml_lmoe_prompt_ids_kernel(const char * __restrict__ ids, const size_t ids_nb0, const size_t ids_nb1,
        const char * __restrict__ w, const size_t w_nb0, const size_t w_nb1, const int n_used, const int n_in,
        int32_t * __restrict__ ids_out, float * __restrict__ w_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_in) {
        const int t = i / n_used;
        const int k = i % n_used;
        ids_out[i] = *(const int32_t *) (ids + t * ids_nb1 + k * ids_nb0);
        w_out[i]   = *(const float *) (w + t * w_nb1 + k * w_nb0);
    }
}

// T tokens of an expert; a warp computes one hidden block
template <int T>
LMOE_DEV void lmoe_prompt_up(const char * p, const ggml_lmoe_tile & tile, const int b, const ggml_lmoe_block * __restrict__ x,
        ggml_lmoe_block * __restrict__ h, const int n_used, const float inv_limit, const float limit) {
    const int  lane = threadIdx.x;
    const bool on   = lane < GGML_LMOE_NB_IN;
    int   pair[T];
    int   xq[T][8] = {};
    float xd[T]    = {};
    float y[T]     = {};
#pragma unroll
    for (int t = 0; t < T; t++) {
        pair[t] = t < tile.n ? tile.pair[t] : -1;
        if (on && pair[t] >= 0) {
            const ggml_lmoe_block * xb = x + pair[t] / n_used * GGML_LMOE_NB_IN + lane;
            xd[t] = xb->d;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                xq[t][i] = ((const int *) xb->q)[i];
            }
        }
    }
    // rows b4, b4 + 4, ... b4 + 28 end in the lanes with these numbers
#pragma unroll 1
    for (int b4 = 0; b4 < 4; b4++) {
        float s[T][8] = {};
        if (on) {
            lmoe_w4  w[8];
            uint32_t e[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const char * pr = p + (size_t) (b4 + 4 * i) * GGML_LMOE_ROW_UP;
                e[i] = (uint32_t) (uint8_t) pr[0];
                w[i] = lmoe_load_w(pr);
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t v[8];
                lmoe_unpack(w[i], v);
                const float d = lmoe_float(e[i] << 23);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    s[t][i] = d * xd[t] * (float) lmoe_dot8(v, xq[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float v = lmoe_warp_sum8(s[t]);
            if ((lane & 3) == b4) {
                y[t] = v;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float d;
        const uint32_t q4 = lmoe_quantize(lmoe_act(y[t], inv_limit, limit), d);
        if (pair[t] >= 0) {
            lmoe_store(h + (size_t) pair[t] * GGML_LMOE_NB_FF + b, d, q4);
        }
    }
}

static __global__ void ggml_lmoe_prompt_copy_kernel(const ggml_lmoe_group g, const char * __restrict__ up, const char * __restrict__ down, const size_t stride,
        char * __restrict__ to_up, char * __restrict__ to_down, const size_t stride_up, const size_t stride_down) {
    const int    k   = blockIdx.y / 2;
    const bool   d   = blockIdx.y % 2;
    const int4 * src = (const int4 *) ((d ? down : up) + (size_t) g.src[k] * stride);
    int4 *       dst = (int4 *) (d ? to_down + (size_t) g.slot[k] * stride_down : to_up + (size_t) g.slot[k] * stride_up);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < GGML_LMOE_EXPERT / sizeof(int4); i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

LMOE_DEV int lmoe_group_slot(const ggml_lmoe_group & g, const int tile, const int slot) {
    int k = 0;
    while (k + 1 < g.n && tile >= g.end[k]) {
        k++;
    }
    return g.n > 0 ? g.slot[k] : slot;
}

static __global__ void ggml_lmoe_prompt_up_kernel(const char * up, const size_t stride, const ggml_lmoe_tile * __restrict__ tiles, const int first,
        const ggml_lmoe_group g, const ggml_lmoe_block * __restrict__ x, ggml_lmoe_block * __restrict__ h, const int n_used, const float inv_limit, const float limit) {
    const ggml_lmoe_tile & tile = tiles[first + blockIdx.y];
    const int    b = blockIdx.x * LMOE_UP_WARPS + threadIdx.y;
    const char * p = up + (size_t) lmoe_group_slot(g, blockIdx.y, tile.slot) * stride + (size_t) (b * GGML_LMOE_QK) * GGML_LMOE_ROW_UP + threadIdx.x * GGML_LMOE_BLOCK;
    const int    n = tile.n;
    if (n > 4) {
        lmoe_prompt_up<8>(p, tile, b, x, h, n_used, inv_limit, limit);
    } else if (n > 2) {
        lmoe_prompt_up<4>(p, tile, b, x, h, n_used, inv_limit, limit);
    } else if (n > 1) {
        lmoe_prompt_up<2>(p, tile, b, x, h, n_used, inv_limit, limit);
    } else {
        lmoe_prompt_up<1>(p, tile, b, x, h, n_used, inv_limit, limit);
    }
}

// a warp computes 8 rows
template <int T>
LMOE_DEV void lmoe_prompt_down(const char * p, const ggml_lmoe_tile & tile, const int row, const ggml_lmoe_block * __restrict__ h, float * __restrict__ out) {
    const int lane = threadIdx.x;
    int   pair[T];
    float s[T][8] = {};
#pragma unroll
    for (int t = 0; t < T; t++) {
        pair[t] = t < tile.n ? tile.pair[t] : -1;
    }
#pragma unroll 1
    for (int j = 0; j < GGML_LMOE_NB_FF / 32; j++) {
        int   xq[T][8] = {};
        float xd[T]    = {};
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (pair[t] >= 0) {
                const ggml_lmoe_block * hb = h + (size_t) pair[t] * GGML_LMOE_NB_FF + 32 * j + lane;
                xd[t] = hb->d;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    xq[t][i] = ((const int *) hb->q)[i];
                }
            }
        }
        lmoe_w4  w[8];
        uint32_t e[8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const char * pr = p + (size_t) r * GGML_LMOE_ROW_DOWN + 32 * j * GGML_LMOE_BLOCK;
            e[r] = (uint32_t) (uint8_t) pr[0];
            w[r] = lmoe_load_w(pr);
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            uint32_t v[8];
            lmoe_unpack(w[r], v);
            const float d = lmoe_float(e[r] << 23);
#pragma unroll
            for (int t = 0; t < T; t++) {
                s[t][r] = __builtin_fmaf(d * xd[t], (float) lmoe_dot8(v, xq[t]), s[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float v = lmoe_warp_sum8(s[t]);
        if ((lane & 3) == 0 && pair[t] >= 0) {
            out[(size_t) pair[t] * GGML_LMOE_N_IN + row + lane / 4] = v;
        }
    }
}

static __global__ void ggml_lmoe_prompt_down_kernel(const char * down, const size_t stride, const ggml_lmoe_tile * __restrict__ tiles, const int first,
        const ggml_lmoe_group g, const ggml_lmoe_block * __restrict__ h, float * __restrict__ out) {
    const ggml_lmoe_tile & tile = tiles[first + blockIdx.y];
    const int    row = (blockIdx.x * LMOE_DOWN_WARPS + threadIdx.y) * 8;
    const char * p   = down + (size_t) lmoe_group_slot(g, blockIdx.y, tile.slot) * stride + (size_t) row * GGML_LMOE_ROW_DOWN + threadIdx.x * GGML_LMOE_BLOCK;
    const int    n   = tile.n;
    if (n > 4) {
        lmoe_prompt_down<8>(p, tile, row, h, out);
    } else if (n > 2) {
        lmoe_prompt_down<4>(p, tile, row, h, out);
    } else if (n > 1) {
        lmoe_prompt_down<2>(p, tile, row, h, out);
    } else {
        lmoe_prompt_down<1>(p, tile, row, h, out);
    }
}

// loc[pair] = row of the results of the CPU, -1 = computed on the card
static __global__ void ggml_lmoe_prompt_sum_kernel(const int32_t * __restrict__ loc, const float * __restrict__ w, const float * __restrict__ out,
        const float * __restrict__ cpu, char * __restrict__ dst, const size_t dst_stride, const int n_used) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < n_used; k++) {
        const int i = t * n_used + k;
        const int l = loc[i];
        const float v = l < 0 ? out[(size_t) i * GGML_LMOE_N_IN + r] : cpu[(size_t) l * GGML_LMOE_N_IN + r];
        acc = k == 0 ? w[i] * v : __builtin_fmaf(w[i], v, acc);
    }
    ((float *) (dst + t * dst_stride))[r] = acc;
}

static __global__ void ggml_lmoe_prompt_state_kernel(int32_t * __restrict__ meta, const int32_t * __restrict__ host, const int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        meta[i] = host[i];
    }
}

static __global__ void ggml_lmoe_hold_kernel(uint32_t * flag, const uint64_t ticks) {
    if (threadIdx.x != 0) {
        return;
    }
    __hip_atomic_store(flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(flag + 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0 && wall_clock64() - t0 < ticks) {
        __builtin_amdgcn_s_sleep(64);
    }
}

static __global__ void ggml_lmoe_zero_pad_kernel(char * slots, const size_t stride, const size_t pad, const int s0) {
    uint32_t * p = (uint32_t *) (slots + (size_t) (s0 + blockIdx.x) * stride + GGML_LMOE_EXPERT);
    for (size_t i = threadIdx.x; i < pad / sizeof(uint32_t); i += blockDim.x) {
        p[i] = 0;
    }
}

static __global__ void ggml_lmoe_settle_kernel(int32_t * __restrict__ meta, uint32_t * __restrict__ want, const uint32_t * __restrict__ filled,
        const int n_exp, const int cap) {
    int32_t * owner = meta + n_exp;
    int32_t * ref   = owner + cap;
    for (int s = threadIdx.x; s < cap; s += blockDim.x) {
        if (want[s] != filled[s]) {
            if (owner[s] >= 0) {
                meta[owner[s]] = -1;
            }
            owner[s] = -1;
            ref[s]   = 0;
            want[s]  = filled[s];
        }
    }
}

static size_t lmoe_pad(size_t n) {
    return (n + 255) / 256 * 256;
}

size_t ggml_lmoe_scratch::bytes() {
    return lmoe_pad(sizeof(ggml_lmoe_block) * GGML_LMOE_MAX_TOK * GGML_LMOE_NB_IN) + lmoe_pad(sizeof(ggml_lmoe_block) * GGML_LMOE_MAX_IN * GGML_LMOE_NB_FF) +
           lmoe_pad(sizeof(float) * GGML_LMOE_MAX_IN * GGML_LMOE_N_IN) + 3 * lmoe_pad(sizeof(float) * GGML_LMOE_MAX_IN);
}

void ggml_lmoe_scratch::assign(char * vram, ggml_lmoe_box * pinned, uint64_t ticks) {
    const auto take = [&](size_t n) {
        char * p = vram;
        vram += lmoe_pad(n);
        return p;
    };
    base = vram;
    x    = (ggml_lmoe_block *) take(sizeof(ggml_lmoe_block) * GGML_LMOE_MAX_TOK * GGML_LMOE_NB_IN);
    h    = (ggml_lmoe_block *) take(sizeof(ggml_lmoe_block) * GGML_LMOE_MAX_IN * GGML_LMOE_NB_FF);
    out  = (float *)    take(sizeof(float) * GGML_LMOE_MAX_IN * GGML_LMOE_N_IN);
    w    = (float *)    take(sizeof(float) * GGML_LMOE_MAX_IN);
    loc  = (int32_t *)  take(sizeof(float) * GGML_LMOE_MAX_IN);
    seq  = (uint32_t *) take(sizeof(uint32_t));
    box     = pinned;
    timeout = ticks;
}

static size_t lmoe_lds_bytes(const ggml_lmoe_weights & w, int n_in) {
    return ((w.meta ? (size_t) w.n_exp + 6 * (size_t) w.cap : 0) + 2 * (size_t) n_in + 2) * sizeof(int32_t);
}

bool ggml_lmoe_call_ok(const ggml_lmoe_weights & w, const ggml_lmoe_call & c) {
    const int n_in = c.n_used * c.n_tok;
    return c.n_used > 0 && c.n_tok > 0 && c.n_tok <= GGML_LMOE_MAX_TOK && n_in <= GGML_LMOE_MAX_IN &&
           (w.meta == nullptr || n_in < w.slots) && lmoe_lds_bytes(w, n_in) <= 48 * 1024;
}

void ggml_lmoe_launch(const ggml_lmoe_scratch & s, const ggml_lmoe_weights & w, const ggml_lmoe_call & c, hipStream_t stream) {
    const int n_in = c.n_used * c.n_tok;
    ggml_lmoe_box * box = w.meta ? s.box : nullptr;
    ggml_lmoe_begin_kernel<<<1, 256, lmoe_lds_bytes(w, n_in), stream>>>(c.x, c.x_stride, c.ids, c.ids_nb0, c.ids_nb1, c.w, c.w_nb0,
            c.w_nb1, c.n_used, c.n_tok, s.x, s.w, s.loc, s.seq, w.meta, w.want, w.filled, w.last, w.n_exp, w.cap, w.slots, box, w.job, c.inv_limit, c.limit);
    LMOE_CHECK(hipGetLastError());
    ggml_lmoe_up_kernel<<<dim3(GGML_LMOE_NB_FF / LMOE_UP_WARPS, n_in), dim3(32, LMOE_UP_WARPS), 0, stream>>>(
            w.up, w.stride_up, s.loc, s.x, s.h, c.n_used, c.inv_limit, c.limit);
    LMOE_CHECK(hipGetLastError());
    ggml_lmoe_down_kernel<<<dim3(GGML_LMOE_N_IN / (LMOE_DOWN_WARPS * LMOE_DOWN_ROWS), n_in), dim3(32, LMOE_DOWN_WARPS), 0, stream>>>(
            w.down, w.stride_down, s.loc, s.h, s.out);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_launch_sum(const ggml_lmoe_scratch & s, bool cached, const ggml_lmoe_call & c, hipStream_t stream) {
    ggml_lmoe_sum_kernel<<<dim3(GGML_LMOE_N_IN / 256, c.n_tok), 256, 0, stream>>>(
            s.loc, s.w, s.out, s.seq, cached ? s.box : nullptr, s.timeout, c.dst, c.dst_stride, c.n_used);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_prompt_prep(const ggml_lmoe_call & c, ggml_lmoe_block * x, ggml_lmoe_x8 * x8, int32_t * ids, float * w, hipStream_t stream) {
    ggml_lmoe_prompt_x_kernel<<<(c.n_tok * GGML_LMOE_NB_IN + 7) / 8, dim3(32, 8), 0, stream>>>(c.x, c.x_stride, c.n_tok, x, x8);
    LMOE_CHECK(hipGetLastError());
    const int n_in = c.n_used * c.n_tok;
    ggml_lmoe_prompt_ids_kernel<<<(n_in + 255) / 256, 256, 0, stream>>>(c.ids, c.ids_nb0, c.ids_nb1, c.w, c.w_nb0, c.w_nb1, c.n_used, n_in, ids, w);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_prompt_copy(const ggml_lmoe_group & g, const char * up, const char * down, size_t stride, char * to_up, char * to_down,
        size_t stride_up, size_t stride_down, hipStream_t stream) {
    // R244: 8 blocks fill the link. 64 for each tensor took every wave slot of the card and only waited in them (as in R240)
    ggml_lmoe_prompt_copy_kernel<<<dim3((8 + 2 * g.n - 1) / (2 * g.n), 2 * g.n), 256, 0, stream>>>(g, up, down, stride, to_up, to_down, stride_up, stride_down);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_prompt_tiles(const ggml_lmoe_weights & w, const ggml_lmoe_call & c, const ggml_lmoe_tile * tiles, int first, int n, const ggml_lmoe_group & g,
        const ggml_lmoe_block * x, ggml_lmoe_block * h, float * out, hipStream_t stream) {
    if (n <= 0) {
        return;
    }
    ggml_lmoe_prompt_up_kernel<<<dim3(GGML_LMOE_NB_FF / LMOE_UP_WARPS, n), dim3(32, LMOE_UP_WARPS), 0, stream>>>(
            w.up, w.stride_up, tiles, first, g, x, h, c.n_used, c.inv_limit, c.limit);
    LMOE_CHECK(hipGetLastError());
    ggml_lmoe_prompt_down_kernel<<<dim3(GGML_LMOE_N_IN / (LMOE_DOWN_WARPS * 8), n), dim3(32, LMOE_DOWN_WARPS), 0, stream>>>(
            w.down, w.stride_down, tiles, first, g, h, out);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_prompt_sum(const ggml_lmoe_call & c, const int32_t * loc, const float * w, const float * out, const float * cpu, hipStream_t stream) {
    ggml_lmoe_prompt_sum_kernel<<<dim3(GGML_LMOE_N_IN / 256, c.n_tok), 256, 0, stream>>>(loc, w, out, cpu, c.dst, c.dst_stride, c.n_used);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_prompt_state(int32_t * meta, const int32_t * host, int n, hipStream_t stream) {
    ggml_lmoe_prompt_state_kernel<<<8, 256, 0, stream>>>(meta, host, n);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_hold(uint32_t * flag, uint64_t ticks, hipStream_t stream) {
    ggml_lmoe_hold_kernel<<<1, 1, 0, stream>>>(flag, ticks);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_zero_pad(char * slots, size_t stride, size_t pad, int s0, int s1, hipStream_t stream) {
    if (pad == 0 || s0 >= s1) {
        return;
    }
    ggml_lmoe_zero_pad_kernel<<<s1 - s0, 64, 0, stream>>>(slots, stride, pad, s0);
    LMOE_CHECK(hipGetLastError());
}

void ggml_lmoe_settle(int32_t * meta, uint32_t * want, const uint32_t * filled, int n_exp, int cap, hipStream_t stream) {
    ggml_lmoe_settle_kernel<<<1, 256, 0, stream>>>(meta, want, filled, n_exp, cap);
    LMOE_CHECK(hipGetLastError());
}

#endif // GGML_USE_HIP
