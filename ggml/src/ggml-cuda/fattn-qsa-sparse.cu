// D151: sparse FlashAttention for the QSA selection mask, see fattn-qsa-sparse.cuh.
#include "fattn-qsa-sparse.cuh"

#if defined(GGML_USE_HIP)
#include "fp8.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

static constexpr int QSA_THREADS = 256;            // 8 warps of 32
static constexpr int QSA_WARPS   = QSA_THREADS / 32;
static constexpr int QSA_BC      = 32;             // cells per tile, one per lane in the softmax
static constexpr int QSA_COMPACT_PER_THREAD = 8;

// ---------------------------------------------------------------------------------------
// The TOP_K_MASK node behind the mask: mask <- view/reshape/cont/cpy <- TOP_K_MASK(keep, top_k, score, blocks, extra)
static const ggml_tensor * qsa_mask_node(const ggml_tensor * dst) {
    const ggml_tensor * m = dst->src[3];
    for (int i = 0; i < 8 && m; ++i) {
        switch (m->op) {
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_CPY:
                m = m->src[0];
                break;
            default:
                i = 8;
                break;
        }
    }
    return m && m->op == GGML_OP_TOP_K_MASK && m->src[1] ? m : nullptr;
}

bool ggml_cuda_fattn_is_qsa(const ggml_tensor * dst) {
    return ggml_get_op_params_i32(dst, 4) > 0 || qsa_mask_node(dst) != nullptr;
}

// n_kv_max from the mask provenance: it keeps top_k->ne[0] picks of blocks->ne[0] cells plus
// extra->ne[0] tail cells. A too large bound only costs empty slots; a too small one
// would drop cells, so anything else returns 0 (dense).
int64_t ggml_cuda_fattn_qsa_sparse_n_kv_max(const ggml_tensor * dst) {
    const int32_t hint = ggml_get_op_params_i32(dst, 4);
    if (hint > 0) {
        return hint;
    }

    const ggml_tensor * m = qsa_mask_node(dst);
    if (m == nullptr) {
        return 0;
    }

    const int64_t n_top   = m->src[1]->ne[0];
    const int64_t n_blk   = m->src[3] ? m->src[3]->ne[0] : 1;
    const int64_t n_extra = m->src[4] ? m->src[4]->ne[0] : 0;
    const int64_t n       = n_top * n_blk + n_extra;

    const int64_t KV = dst->src[1]->ne[1];
    if (n <= 0 || n > KV) {
        return 0;
    }
    return n;
}

static bool qsa_kv_type_ok(ggml_type t) {
#if defined(GGML_USE_HIP)
    return t == GGML_TYPE_F16 || t == GGML_TYPE_F8_E4M3;
#else
    return t == GGML_TYPE_F16;
#endif
}

// R181: length of the index list. A dense mask (a context below the indexer's top-k) lists every cell; only the short
// contexts of qsa_short_host_kv get here with one.
static int64_t qsa_list_len(const ggml_tensor * dst) {
    const int64_t n = ggml_cuda_fattn_qsa_sparse_n_kv_max(dst);
    return n > 0 ? n : dst->src[1]->ne[1];
}

static bool qsa_short_host_kv(const ggml_tensor * dst);

bool ggml_cuda_fattn_qsa_sparse_supported(int cc, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_SPARSE");
        return env == nullptr || atoi(env) != 0;
    }();
    // prefill: the per-token blocks only pay off once KV is several times the budget
    static const int64_t prefill_ratio = [] {
        const char * env = getenv("GGML_CUDA_FA_SPARSE_RATIO");
        return env ? std::max<int64_t>(2, atoll(env)) : (int64_t) 4;
    }();

    if (!enabled || !GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || dst->src[4] != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || !qsa_kv_type_ok(K->type) || !qsa_kv_type_ok(V->type)) {
        return false;
    }

    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int64_t D = K->ne[0];
    if (V->ne[0] != D || Q->ne[0] != D || (D != 128 && D != 256)) {
        return false;
    }
    if (K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > 16 ||
        Q->ne[3] % K->ne[3] != 0 || K->ne[3] != V->ne[3]) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type) ||
        K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[2] % 16 != 0 ||
        K->nb[3] % 16 != 0 || V->nb[3] % 16 != 0 ||
        (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0) {
        return false;
    }

    const int64_t KV = K->ne[1];
    if (mask->ne[0] != KV || mask->ne[1] < Q->ne[1] || Q->ne[3] % mask->ne[3] != 0) {
        return false;
    }

    if (qsa_short_host_kv(dst)) {
        return true;
    }
    const int64_t n_kv_max = ggml_cuda_fattn_qsa_sparse_n_kv_max(dst);
    if (n_kv_max <= 0) {
        return false;
    }
    const int64_t ratio = Q->ne[1] > 8 ? prefill_ratio : 2;
    return KV >= std::max<int64_t>(4096, ratio * n_kv_max);
}

// ---------------------------------------------------------------------------------------
// Compaction: one block per mask row, the finite cells in ascending order, -1 padded.

// A row can be split into chunks (decode: one row would otherwise run on a single
// block): qsa_sparse_count writes the per-chunk counts, and each compaction block starts
// at the sum of the counts of the chunks before it.

static __device__ __forceinline__ uint32_t qsa_selected_bits(const half * row, const int kb, const int KV) {
    uint32_t bits = 0;
#pragma unroll
    for (int j = 0; j < QSA_COMPACT_PER_THREAD; ++j) {
        const int k = kb + j;
        if (k < KV) {
            const float v = __half2float(row[k]);
            bits |= (!isinf(v) && !isnan(v)) ? (1u << j) : 0u;
        }
    }
    return bits;
}

static __global__ void __launch_bounds__(QSA_THREADS) qsa_sparse_count(
        const half * __restrict__ mask, int32_t * __restrict__ counts,
        const int KV, const int chunk_len, const int n_chunks, const int n_tokens,
        const int64_t nbm1, const int64_t nbm3, const int nem3) {
    const int chunk = blockIdx.x;
    const int t     = blockIdx.y;
    const int i3    = blockIdx.z;
    const int tid   = threadIdx.x;

    const half * row = mask + t*nbm1 + (i3 % nem3)*nbm3;
    const int k_begin = chunk*chunk_len;
    const int k_end   = min(KV, k_begin + chunk_len);

    int cnt = 0;
    for (int k0 = k_begin; k0 < k_end; k0 += QSA_THREADS*QSA_COMPACT_PER_THREAD) {
        cnt += __popc(qsa_selected_bits(row, k0 + tid*QSA_COMPACT_PER_THREAD, k_end));
    }
    cnt = warp_reduce_sum<32>(cnt);

    __shared__ int wsum[QSA_THREADS/32];
    if (tid % 32 == 0) {
        wsum[tid/32] = cnt;
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int w = 0; w < QSA_THREADS/32; ++w) {
            total += wsum[w];
        }
        counts[((int64_t) i3*n_tokens + t)*n_chunks + chunk] = total;
    }
}

static __global__ void __launch_bounds__(QSA_THREADS) qsa_sparse_compact(
        const half * __restrict__ mask, int32_t * __restrict__ idx, const int32_t * __restrict__ counts,
        const int KV, const int chunk_len, const int n_chunks, const int n_kv_max, const int n_tokens,
        const int64_t nbm1, const int64_t nbm3, const int nem3) {
    const int chunk = blockIdx.x;
    const int t     = blockIdx.y;
    const int i3    = blockIdx.z;
    const int tid   = threadIdx.x;
    const int lane  = tid % 32;
    const int warp  = tid / 32;

    const half * row = mask + t*nbm1 + (i3 % nem3)*nbm3;
    int32_t    * out = idx + ((int64_t) i3*n_tokens + t)*n_kv_max;

    __shared__ int wsum[QSA_THREADS/32];
    __shared__ int base_s;

    if (tid == 0) {
        int b = 0;
        if (counts) {
            const int32_t * c = counts + ((int64_t) i3*n_tokens + t)*n_chunks;
            for (int i = 0; i < chunk; ++i) {
                b += c[i];
            }
        }
        base_s = b;
    }
    __syncthreads();
    int base = base_s;

    const int k_begin = chunk*chunk_len;
    const int k_end   = min(KV, k_begin + chunk_len);

    for (int k0 = k_begin; k0 < k_end && base < n_kv_max; k0 += QSA_THREADS*QSA_COMPACT_PER_THREAD) {
        const int kb = k0 + tid*QSA_COMPACT_PER_THREAD;
        const uint32_t bits = qsa_selected_bits(row, kb, k_end);
        const int cnt  = __popc(bits);
        const int incl = warp_prefix_inclusive_sum<int, 32>(cnt);
        if (lane == 31) {
            wsum[warp] = incl;
        }
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < QSA_THREADS/32; ++w) {
            const int s = wsum[w];
            before += w < warp ? s : 0;
            total  += s;
        }

        int pos = base + before + incl - cnt;
#pragma unroll
        for (int j = 0; j < QSA_COMPACT_PER_THREAD; ++j) {
            if ((bits >> j) & 1u) {
                if (pos < n_kv_max) {
                    out[pos] = kb + j;
                }
                ++pos;
            }
        }
        base += total;
        __syncthreads();
    }

    if (chunk == n_chunks - 1) {
        // the last chunk knows the row total and pads the list
        for (int s = min(base, n_kv_max) + tid; s < n_kv_max; s += QSA_THREADS) {
            out[s] = -1;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Attention over the index list.

struct qsa_sparse_params {
    const char * Q;
    const char * K;
    const char * V;
    const half * mask;
    const int32_t * idx;
    float * dst;
    float * part_O;     // [blocks][n_split][GMAX][D], only with n_split > 1
    float2 * part_ML;   // [blocks][n_split][GMAX]

    float scale;
    int n_tokens, n_head_kv, gqa, n_kv_max, n_tiles, n_split, tiles_per_split;
    int rk3, nem3;
    int64_t nbq1, nbq2, nbq3;
    int64_t nbk1, nbk2, nbk3;
    int64_t nbv1, nbv2, nbv3;
    int64_t nbm1, nbm3;           // in elements
    int64_t nb1, nb2, nb3;        // dst, bytes
};

template <typename T> struct qsa_kv_load;

template <> struct qsa_kv_load<half> {
    // 8 consecutive elements -> 8 halves
    static __device__ __forceinline__ uint4 load8(const char * p) {
        return *(const uint4 *) p;
    }
    static constexpr int elem_bytes = 2;
};

#if defined(GGML_USE_HIP)
template <> struct qsa_kv_load<uint8_t> {
    static __device__ __forceinline__ uint4 load8(const char * p) {
        const uint2 raw = *(const uint2 *) p;
        uint4 r;
        uint32_t * o = (uint32_t *) &r;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = i < 2 ? raw.x : raw.y;
            const int sh = (i & 1) * 16;
            const half lo = __float2half(ggml_cuda_f8_e4m3_to_fp32((uint8_t) ((w >> (sh + 0)) & 0xFF)));
            const half hi = __float2half(ggml_cuda_f8_e4m3_to_fp32((uint8_t) ((w >> (sh + 8)) & 0xFF)));
            o[i] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
        }
        return r;
    }
    static constexpr int elem_bytes = 1;
};
#endif

template <int D, typename T>
static __device__ __forceinline__ void qsa_load_tile(
        half (*tile)[D + 8], const char * base, const int64_t nb1, const int * idx_s) {
    constexpr int VEC = D / 8;
    for (int v = threadIdx.x; v < QSA_BC*VEC; v += QSA_THREADS) {
        const int c  = v / VEC;
        const int d8 = (v % VEC) * 8;
        const int id = idx_s[c];
        uint4 val = make_uint4(0, 0, 0, 0);
        if (id >= 0) {
            val = qsa_kv_load<T>::load8(base + id*nb1 + d8*qsa_kv_load<T>::elem_bytes);
        }
        *(uint4 *) &tile[c][d8] = val;
    }
}

template <int D, int GMAX, typename KT, typename VT>
static __global__ void __launch_bounds__(QSA_THREADS) qsa_sparse_attn(const qsa_sparse_params p) {
    constexpr int RPW  = GMAX / QSA_WARPS;   // rows per warp
    constexpr int DPL  = D / 32;             // output values per lane and row
    constexpr float NEG_BIG = -3.0e38f;

    const int t     = blockIdx.x;
    const int hk    = blockIdx.y;
    const int i3    = blockIdx.z / p.n_split;
    const int split = blockIdx.z % p.n_split;
    const int tid   = threadIdx.x;
    const int warp  = tid / 32;
    const int lane  = tid % 32;
    const int G     = p.gqa;

    __shared__ float Qs[GMAX][D];
    __shared__ __align__(16) half KVs[QSA_BC][D + 8];
    __shared__ float Ps[GMAX][QSA_BC];
    __shared__ int   idx_s[QSA_BC];
    __shared__ float mval_s[QSA_BC];

    // Q rows of the gqa heads, pre-scaled
    for (int i = tid; i < GMAX*D; i += QSA_THREADS) {
        const int r = i / D;
        const int d = i % D;
        float q = 0.0f;
        if (r < G) {
            const float * qrow = (const float *) (p.Q + t*p.nbq1 + (hk*G + r)*p.nbq2 + i3*p.nbq3);
            q = qrow[d] * p.scale;
        }
        Qs[r][d] = q;
    }

    float O[RPW][DPL];
    float M[RPW], L[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        M[k] = NEG_BIG;
        L[k] = 0.0f;
#pragma unroll
        for (int j = 0; j < DPL; ++j) {
            O[k][j] = 0.0f;
        }
    }

    const int     ik3   = i3 / p.rk3;
    const char  * kbase = p.K + hk*p.nbk2 + ik3*p.nbk3;
    const char  * vbase = p.V + hk*p.nbv2 + ik3*p.nbv3;
    const half  * mrow  = p.mask + t*p.nbm1 + (i3 % p.nem3)*p.nbm3;
    const int32_t * list = p.idx + ((int64_t) i3*p.n_tokens + t)*p.n_kv_max;

    const int tile_begin = split*p.tiles_per_split;
    const int tile_end   = min(tile_begin + p.tiles_per_split, p.n_tiles);

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int c0 = tile*QSA_BC;
        if (tid < QSA_BC) {
            const int c  = c0 + tid;
            const int id = c < p.n_kv_max ? list[c] : -1;
            idx_s[tid]  = id;
            mval_s[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();
        if (idx_s[0] < 0) {
            break; // the list is ascending with a -1 tail: nothing left
        }

        qsa_load_tile<D, KT>(KVs, kbase, p.nbk1, idx_s);
        __syncthreads();

        // S = Q K^T + mask
        for (int k = tid; k < GMAX*QSA_BC; k += QSA_THREADS) {
            const int r = k / QSA_BC;
            const int c = k % QSA_BC;
            float s = -INFINITY;
            const float mv = mval_s[c];
            if (r < G && mv != -INFINITY) {
                float acc = 0.0f;
#pragma unroll
                for (int d = 0; d < D; d += 8) {
                    const uint4 kv = *(const uint4 *) &KVs[c][d];
                    const half2 * k2 = (const half2 *) &kv;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 kf = __half22float2(k2[e]);
                        acc += Qs[r][d + 2*e + 0] * kf.x;
                        acc += Qs[r][d + 2*e + 1] * kf.y;
                    }
                }
                s = acc + mv;
            }
            Ps[r][c] = s;
        }
        __syncthreads();

        // online softmax, one warp per row, one lane per cell
#pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const int r = warp + QSA_WARPS*k;
            if (r < G) {
                const float s     = Ps[r][lane];
                const float m_new = fmaxf(M[k], warp_reduce_max(s));
                const float pv    = s == -INFINITY ? 0.0f : expf(s - m_new);
                const float a     = expf(M[k] - m_new);
                L[k] = L[k]*a + warp_reduce_sum(pv);
                M[k] = m_new;
                Ps[r][lane] = pv;
#pragma unroll
                for (int j = 0; j < DPL; ++j) {
                    O[k][j] *= a;
                }
            }
        }
        __syncthreads(); // KVs (K) fully read, Ps final

        qsa_load_tile<D, VT>(KVs, vbase, p.nbv1, idx_s);
        __syncthreads();

        // O += P V
#pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const int r = warp + QSA_WARPS*k;
            if (r < G) {
#pragma unroll 4
                for (int c = 0; c < QSA_BC; ++c) {
                    const float pv = Ps[r][c];
#pragma unroll
                    for (int j = 0; j < DPL/2; ++j) {
                        const float2 v = __half22float2(*(const half2 *) &KVs[c][lane*2 + 64*j]);
                        O[k][2*j + 0] += pv * v.x;
                        O[k][2*j + 1] += pv * v.y;
                    }
                }
            }
        }
        __syncthreads(); // before the next tile overwrites KVs / idx_s
    }

#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int r = warp + QSA_WARPS*k;
        if (r >= G) {
            continue;
        }
        if (p.n_split == 1) {
            const float inv = L[k] > 0.0f ? 1.0f / L[k] : 0.0f;
            float * out = (float *) ((char *) p.dst + (hk*G + r)*p.nb1 + t*p.nb2 + i3*p.nb3);
#pragma unroll
            for (int j = 0; j < DPL/2; ++j) {
                *(float2 *) &out[lane*2 + 64*j] = make_float2(O[k][2*j] * inv, O[k][2*j + 1] * inv);
            }
        } else {
            const int64_t b    = ((int64_t) i3*p.n_tokens + t)*p.n_head_kv + hk;
            const int64_t slot = (b*p.n_split + split)*GMAX + r;
            float * out = p.part_O + slot*D;
#pragma unroll
            for (int j = 0; j < DPL/2; ++j) {
                *(float2 *) &out[lane*2 + 64*j] = make_float2(O[k][2*j], O[k][2*j + 1]);
            }
            if (lane == 0) {
                p.part_ML[slot] = make_float2(M[k], L[k]);
            }
        }
    }
}

#if defined(GGML_USE_HIP)
// ---------------------------------------------------------------------------------------
// RDNA4 WMMA variant. 4 waves, 64 cells per tile, the Q rows of the gqa heads padded to
// 16. S = Q K^T: each wave computes 16 cells over the full head size; O += P V: each wave
// owns D/4 output columns. gfx12 WMMA lane layout (see mma.cuh): A and B operands hold
// row/column lane%16 and k = 8*(lane/16) + 0..7; C holds column lane%16 and rows
// 8*(lane/16) + 0..7.

static constexpr int QSA_W_WARPS   = 4;
static constexpr int QSA_W_THREADS = QSA_W_WARPS * 32;
static constexpr int QSA_W_BC      = 16 * QSA_W_WARPS;

typedef _Float16 qsa_h8_t __attribute__((ext_vector_type(8)));
typedef float    qsa_f8_t __attribute__((ext_vector_type(8)));

// 2 f8 bytes (bits 0-15) -> half2 bits holding value * 2^-8: the E4M3 sign/exponent/
// mantissa land in the f16 fields with an exponent bias 8 lower, subnormals included.
// The reserved E4M3 exponent 15 lands as f16 exponent 01111; adding one to those four
// bits carries into bit 14 (11111) and the carry shifted to the top mantissa bit makes
// the half a NaN, as ggml_cuda_f8_e4m3_to_fp32 decodes it.
static __device__ __forceinline__ uint32_t qsa_f8x2_to_h2_scaled(uint32_t x) {
    const uint32_t t = (x & 0x00FFu) | ((x & 0xFF00u) << 8);
    const uint32_t h = ((t & 0x00800080u) << 8) | ((t & 0x007F007Fu) << 7);
    const uint32_t c = ((h & 0x3C003C00u) + 0x04000400u) & 0x40004000u;
    return h | c | (c >> 5);
}

// Raw K/V rows are fetched into registers first and converted/stored to shared memory
// later, so the gather latency overlaps the WMMA work of the previous phase.
template <typename T> struct qsa_w_load;

template <> struct qsa_w_load<half> {
    typedef uint4 raw_t;
    static constexpr int elem_bytes = 2;
    static __device__ __forceinline__ raw_t fetch(const char * p) {
        return *(const uint4 *) p;
    }
    static __device__ __forceinline__ raw_t zero() {
        return make_uint4(0, 0, 0, 0);
    }
    static __device__ __forceinline__ uint4 convert(const raw_t r) {
        return r;
    }
};

template <> struct qsa_w_load<uint8_t> {
    typedef uint2 raw_t;
    static constexpr int elem_bytes = 1;
    static __device__ __forceinline__ raw_t fetch(const char * p) {
        return *(const uint2 *) p;
    }
    static __device__ __forceinline__ raw_t zero() {
        return make_uint2(0, 0);
    }
    static __device__ __forceinline__ uint4 convert(const raw_t raw) {
        uint4 r;
        r.x = qsa_f8x2_to_h2_scaled(raw.x & 0xFFFFu);
        r.y = qsa_f8x2_to_h2_scaled(raw.x >> 16);
        r.z = qsa_f8x2_to_h2_scaled(raw.y & 0xFFFFu);
        r.w = qsa_f8x2_to_h2_scaled(raw.y >> 16);
        const half2 s = __float2half2_rn(256.0f);
        half2 * h = (half2 *) &r;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[i] = __hmul2(h[i], s);
        }
        return r;
    }
};

template <int D, typename T>
static __device__ __forceinline__ void qsa_w_fetch(
        typename qsa_w_load<T>::raw_t * raw, const char * base, const int64_t nb1, const int * idx_s) {
    constexpr int VEC = D / 8;
    constexpr int NV  = QSA_W_BC*VEC / QSA_W_THREADS;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int v  = threadIdx.x + i*QSA_W_THREADS;
        const int c  = v / VEC;
        const int d8 = (v % VEC) * 8;
        const int id = idx_s[c];
        raw[i] = id >= 0 ? qsa_w_load<T>::fetch(base + id*nb1 + d8*qsa_w_load<T>::elem_bytes) : qsa_w_load<T>::zero();
    }
}

template <int D, typename T>
static __device__ __forceinline__ void qsa_w_store(
        half (*tile)[D + 8], const typename qsa_w_load<T>::raw_t * raw) {
    constexpr int VEC = D / 8;
    constexpr int NV  = QSA_W_BC*VEC / QSA_W_THREADS;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int v  = threadIdx.x + i*QSA_W_THREADS;
        const int c  = v / VEC;
        const int d8 = (v % VEC) * 8;
        *(uint4 *) &tile[c][d8] = qsa_w_load<T>::convert(raw[i]);
    }
}

template <int D, typename KT, typename VT>
static __global__ void __launch_bounds__(QSA_W_THREADS) qsa_sparse_attn_wmma(const qsa_sparse_params p) {
#if defined(RDNA4)
    constexpr int KST = D + 8;                 // half stride of the K/V and Q rows
    constexpr int NTW = D / 16 / QSA_W_WARPS;  // 16-column output tiles per wave
    constexpr float NEG_BIG = -3.0e38f;

    const int t     = blockIdx.x;
    const int hk    = blockIdx.y;
    const int i3    = blockIdx.z / p.n_split;
    const int split = blockIdx.z % p.n_split;
    const int tid   = threadIdx.x;
    const int warp  = tid / 32;
    const int lane  = tid % 32;
    const int G     = p.gqa;
    const int lrow  = lane % 16;               // operand row / C column
    const int lk    = 8 * (lane / 16);         // operand k offset / C row offset

    __shared__ __align__(16) half Qs[16][KST];
    __shared__ __align__(16) half KVs[QSA_W_BC][KST];
    __shared__ float Ss[16][QSA_W_BC + 4];
    __shared__ __align__(16) half Psh[16][QSA_W_BC + 8];
    __shared__ float alpha_s[16];
    __shared__ float ml_s[16][2];
    __shared__ int   idx_s[2][QSA_W_BC];      // double buffered: the next tile's list is
    __shared__ float mval_s[2][QSA_W_BC];     // read while the current one is in use

    for (int i = tid; i < 16*D; i += QSA_W_THREADS) {
        const int r = i / D;
        const int d = i % D;
        float q = 0.0f;
        if (r < G) {
            const float * qrow = (const float *) (p.Q + t*p.nbq1 + (hk*G + r)*p.nbq2 + i3*p.nbq3);
            q = qrow[d] * p.scale;
        }
        Qs[r][d] = __float2half(q);
    }

    qsa_f8_t O[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            O[j][r] = 0.0f;
        }
    }
    // softmax state: wave w owns rows 4w..4w+3
    float M[4], L[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        M[k] = NEG_BIG;
        L[k] = 0.0f;
    }

    const int     ik3   = i3 / p.rk3;
    const char  * kbase = p.K + hk*p.nbk2 + ik3*p.nbk3;
    const char  * vbase = p.V + hk*p.nbv2 + ik3*p.nbv3;
    const half  * mrow  = p.mask + t*p.nbm1 + (i3 % p.nem3)*p.nbm3;
    const int32_t * list = p.idx + ((int64_t) i3*p.n_tokens + t)*p.n_kv_max;

    const int n_tiles    = (p.n_kv_max + QSA_W_BC - 1) / QSA_W_BC;
    const int tile_begin = split*p.tiles_per_split;
    const int tile_end   = min(tile_begin + p.tiles_per_split, n_tiles);

    constexpr int NV = QSA_W_BC*(D/8) / QSA_W_THREADS;
    typename qsa_w_load<KT>::raw_t rawK[NV];
    typename qsa_w_load<VT>::raw_t rawV[NV];

    auto load_list = [&](const int buf, const int tile) {
        if (tid < QSA_W_BC) {
            const int c  = tile*QSA_W_BC + tid;
            const int id = (tile < tile_end && c < p.n_kv_max) ? list[c] : -1;
            idx_s[buf][tid]  = id;
            mval_s[buf][tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
    };

    int buf = 0;
    load_list(0, tile_begin);
    __syncthreads();
    if (tile_begin < tile_end && idx_s[0][0] >= 0) {
        qsa_w_fetch<D, KT>(rawK, kbase, p.nbk1, idx_s[0]);
    }

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        if (idx_s[buf][0] < 0) {
            break; // the list is ascending with a -1 tail: nothing left
        }

        qsa_w_store<D, KT>(KVs, rawK);
        qsa_w_fetch<D, VT>(rawV, vbase, p.nbv1, idx_s[buf]);   // in flight during S
        __syncthreads();

        {
            qsa_f8_t acc;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = 0.0f;
            }
            const int cell = 16*warp + lrow;
#pragma unroll 4
            for (int ks = 0; ks < D/16; ++ks) {
                const qsa_h8_t a = *(const qsa_h8_t *) &Qs[lrow][16*ks + lk];
                const qsa_h8_t b = *(const qsa_h8_t *) &KVs[cell][16*ks + lk];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
            }
            const float mv = mval_s[buf][cell];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                Ss[lk + r][cell] = mv == -INFINITY ? -INFINITY : acc[r] + mv;
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = 4*warp + k;
            const float s0 = Ss[row][lane];
            const float s1 = Ss[row][lane + 32];
            const float m_new = fmaxf(M[k], warp_reduce_max(fmaxf(s0, s1)));
            const float p0 = s0 == -INFINITY ? 0.0f : expf(s0 - m_new);
            const float p1 = s1 == -INFINITY ? 0.0f : expf(s1 - m_new);
            const float a  = expf(M[k] - m_new);
            L[k] = L[k]*a + warp_reduce_sum(p0 + p1);
            M[k] = m_new;
            Psh[row][lane]      = __float2half(p0);
            Psh[row][lane + 32] = __float2half(p1);
            if (lane == 0) {
                alpha_s[row] = a;
            }
        }
        __syncthreads(); // K reads done, P and alpha ready

        qsa_w_store<D, VT>(KVs, rawV);
        load_list(buf ^ 1, tile + 1);
        __syncthreads();
        if (idx_s[buf ^ 1][0] >= 0) {
            qsa_w_fetch<D, KT>(rawK, kbase, p.nbk1, idx_s[buf ^ 1]);   // in flight during P V
        }

#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                O[j][r] *= alpha_s[lk + r];
            }
        }
#pragma unroll
        for (int ks = 0; ks < QSA_W_BC/16; ++ks) {
            const qsa_h8_t a = *(const qsa_h8_t *) &Psh[lrow][16*ks + lk];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                const int col = 16*(warp*NTW + j) + lrow;
                qsa_h8_t b;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    b[e] = (_Float16) KVs[16*ks + lk + e][col];
                }
                O[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, O[j]);
            }
        }
        __syncthreads(); // before the next tile overwrites KVs / Psh
        buf ^= 1;
    }

    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ml_s[4*warp + k][0] = M[k];
            ml_s[4*warp + k][1] = L[k];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const int col = 16*(warp*NTW + j) + lrow;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = lk + r;
            if (row >= G) {
                continue;
            }
            if (p.n_split == 1) {
                const float l = ml_s[row][1];
                float * out = (float *) ((char *) p.dst + (hk*G + row)*p.nb1 + t*p.nb2 + i3*p.nb3);
                out[col] = l > 0.0f ? O[j][r] / l : 0.0f;
            } else {
                const int64_t b    = ((int64_t) i3*p.n_tokens + t)*p.n_head_kv + hk;
                const int64_t slot = (b*p.n_split + split)*16 + row;
                p.part_O[slot*D + col] = O[j][r];
                if (col == 0) {
                    p.part_ML[slot] = make_float2(ml_s[row][0], ml_s[row][1]);
                }
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}

template <int D, typename KT, typename VT>
static void qsa_sparse_launch_wmma(const qsa_sparse_params & p, const int ne3, cudaStream_t stream) {
    const dim3 grid(p.n_tokens, p.n_head_kv, ne3*p.n_split);
    qsa_sparse_attn_wmma<D, KT, VT><<<grid, QSA_W_THREADS, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
static void qsa_sparse_dispatch_wmma(const qsa_sparse_params & p, ggml_type kt, ggml_type vt, const int ne3, cudaStream_t stream) {
    if (kt == GGML_TYPE_F8_E4M3 && vt == GGML_TYPE_F8_E4M3) {
        qsa_sparse_launch_wmma<D, uint8_t, uint8_t>(p, ne3, stream);
    } else if (kt == GGML_TYPE_F8_E4M3 && vt == GGML_TYPE_F16) {
        qsa_sparse_launch_wmma<D, uint8_t, half>(p, ne3, stream);
    } else if (kt == GGML_TYPE_F16 && vt == GGML_TYPE_F8_E4M3) {
        qsa_sparse_launch_wmma<D, half, uint8_t>(p, ne3, stream);
    } else {
        GGML_ASSERT(kt == GGML_TYPE_F16 && vt == GGML_TYPE_F16);
        qsa_sparse_launch_wmma<D, half, half>(p, ne3, stream);
    }
}
#endif // defined(GGML_USE_HIP)

static constexpr int QSA_MAX_SPLIT = 128;

// one block per output row (token, head): the split weights go through shared memory,
// so every thread does a single pass of independent loads over the splits
template <int D, int GMAX>
static __global__ void __launch_bounds__(D) qsa_sparse_combine(const qsa_sparse_params p) {
    const int t  = blockIdx.x;
    const int hk = blockIdx.y / p.gqa;
    const int r  = blockIdx.y % p.gqa;
    const int i3 = blockIdx.z;
    const int d  = threadIdx.x;

    __shared__ float w_s[QSA_MAX_SPLIT];
    __shared__ float inv_l_s;

    const int64_t b     = ((int64_t) i3*p.n_tokens + t)*p.n_head_kv + hk;
    const int64_t slot0 = b*p.n_split*GMAX + r;

    if (d < 32) {
        float m = -3.0e38f;
        for (int s = d; s < p.n_split; s += 32) {
            m = fmaxf(m, p.part_ML[slot0 + s*GMAX].x);
        }
        m = warp_reduce_max<32>(m);
        float l = 0.0f;
        for (int s = d; s < p.n_split; s += 32) {
            const float2 ml = p.part_ML[slot0 + s*GMAX];
            const float  f  = expf(ml.x - m);
            w_s[s] = f;
            l += ml.y * f;
        }
        l = warp_reduce_sum<32>(l);
        if (d == 0) {
            inv_l_s = l > 0.0f ? 1.0f / l : 0.0f;
        }
    }
    __syncthreads();

    float o = 0.0f;
#pragma unroll 8
    for (int s = 0; s < p.n_split; ++s) {
        o += p.part_O[(slot0 + s*GMAX)*D + d] * w_s[s];
    }
    float * out = (float *) ((char *) p.dst + (hk*p.gqa + r)*p.nb1 + t*p.nb2 + i3*p.nb3);
    out[d] = o * inv_l_s;
}

template <int D, int GMAX, typename KT, typename VT>
static void qsa_sparse_launch(const qsa_sparse_params & p, const int ne3, cudaStream_t stream) {
    const dim3 grid(p.n_tokens, p.n_head_kv, ne3*p.n_split);
    qsa_sparse_attn<D, GMAX, KT, VT><<<grid, QSA_THREADS, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
    if (p.n_split > 1) {
        qsa_sparse_combine<D, GMAX><<<dim3(p.n_tokens, p.n_head_kv*p.gqa, ne3), D, 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, int GMAX>
static void qsa_sparse_dispatch_types(const qsa_sparse_params & p, ggml_type kt, ggml_type vt, const int ne3, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (kt == GGML_TYPE_F8_E4M3 && vt == GGML_TYPE_F8_E4M3) {
        qsa_sparse_launch<D, GMAX, uint8_t, uint8_t>(p, ne3, stream);
        return;
    }
    if (kt == GGML_TYPE_F8_E4M3 && vt == GGML_TYPE_F16) {
        qsa_sparse_launch<D, GMAX, uint8_t, half>(p, ne3, stream);
        return;
    }
    if (kt == GGML_TYPE_F16 && vt == GGML_TYPE_F8_E4M3) {
        qsa_sparse_launch<D, GMAX, half, uint8_t>(p, ne3, stream);
        return;
    }
#endif
    GGML_ASSERT(kt == GGML_TYPE_F16 && vt == GGML_TYPE_F16);
    qsa_sparse_launch<D, GMAX, half, half>(p, ne3, stream);
}

// ---------------------------------------------------------------------------------------
// R173 P2c: decode block cache for host-resident K/V (the twin of Vulkan's kv_pool_cache_{update,copy,inval}.comp,
// D158 item 6). Consecutive tokens select mostly the same 4-cell blocks, so only the new ones cross PCIe. After the
// compaction of a one-token call, kvpc_update maps the selected blocks to cache slots (hits keep theirs, misses
// take slots from a CLOCK hand) and writes the list rewritten to cache rows (slot*4 + cell%4) and the mask row
// gathered into cache-row order; kvpc_copy brings the missed blocks in. The attention kernels then read K, V and
// the mask through the same list as before: the list keeps its order, so the result is bit-identical to the
// in-place reads.
//
// State (int32 in VRAM): [0] hand, [1] queued misses, ref[C] at 4, slot -> block at 4 + C, block -> slot at
// 4 + 2C, (block, slot) pairs at 4 + 2C + n_blocks.
//
// VRAM: a cache lives as long as its KV buffer, 8.3 MiB per attention layer of the card (2080 slots x 4 cells x
// 1 KiB K+V for Qwen4, the mask and the state), and the memory plan has to count it. Freeing it for the prompts gains
// nothing on Windows: HIP's PAL runtime keeps freed allocations below max(VRAM/8, 64 MiB) committed in its resource
// cache (GPU_RESOURCE_CACHE_SIZE), the prompt scheduler's buffers that LLAMA_TG_DROP_PP_SCHED frees included. One
// card at 98K with 64 expert slots per layer had less than these 83 MiB left: every prompt after the first decode
// ran at 656 instead of 1462 t/s (GPU_RESOURCE_CACHE_SIZE=0 avoids that, but costs the two-card lane 5% prompt and
// 2% decode).

static constexpr int KVPC_WG   = 1024;  // update block
static constexpr int KVPC_MAXN = 4096;  // longest index list
static constexpr int KVPC_MAXC = 8192;  // most slots

static constexpr int KVPC_SLOT_NONE   = -1;  // padding entry, or a block outside the map
static constexpr int KVPC_SLOT_MISS   = -2;  // leader without a slot yet
static constexpr int KVPC_SLOT_FOLLOW = -3;  // same block as the previous entry

static __device__ __forceinline__ bool kvpc_bit(const uint32_t * w, const int s) {
    return (w[s >> 5] >> (s & 31)) & 1u;
}

static __global__ void __launch_bounds__(KVPC_WG) kvpc_update(
        const int32_t * __restrict__ list, const half * __restrict__ mrow, int32_t * __restrict__ meta,
        int32_t * __restrict__ out_list, half * __restrict__ out_mask,
        const int n, const int C, const int n_blocks, const int ref_off, const int slot_off, const int map_off, const int miss_off) {
    __shared__ int      sh_slot[KVPC_MAXN];
    __shared__ int      sh_miss[KVPC_MAXN];
    __shared__ uint32_t sh_hit[KVPC_MAXC / 32];
    __shared__ uint32_t sh_taken[KVPC_MAXC / 32];
    __shared__ int      sh_wsum[KVPC_WG / 32];
    __shared__ int      sh_nmiss;
    __shared__ int      sh_final;

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    for (int w = tid; w < (C + 31) / 32; w += KVPC_WG) {
        sh_hit[w]   = 0;
        sh_taken[w] = 0;
    }
    if (tid == 0) {
        sh_nmiss = 0;
        sh_final = 0;
    }
    __syncthreads();

    // 1. one lookup per block: the list is ascending, so the cells of a block are adjacent
    for (int i = tid; i < n; i += KVPC_WG) {
        const int c = list[i];
        int slot = KVPC_SLOT_NONE;
        if (c >= 0) {
            const int  b      = c >> 2;
            const bool leader = i == 0 || (list[i - 1] >> 2) != b;
            if (!leader) {
                slot = KVPC_SLOT_FOLLOW;
            } else if (b < n_blocks) {
                const int s = meta[map_off + b];
                if (s >= 0) {
                    slot = s;
                    atomicOr(&sh_hit[s >> 5], 1u << (s & 31));
                    meta[ref_off + s] = 1;
                } else {
                    sh_miss[atomicAdd(&sh_nmiss, 1)] = i;
                    slot = KVPC_SLOT_MISS;
                }
            }
        }
        sh_slot[i] = slot;
    }
    __syncthreads();

    // 2. CLOCK, at most two laps from the hand. A slot is free when it was neither hit nor taken in this call and
    //    its reference bit is clear; on the second lap the first one has cleared every bit.
    const int M    = sh_nmiss;
    const int hand = meta[0];
    int assigned = 0;
    for (int base = 0; base < 2 * C && assigned < M; base += KVPC_WG) {
        const int pos = base + tid;
        const int s   = (hand + pos) % C;
        bool free_slot = false;
        if (pos < 2 * C) {
            free_slot = !kvpc_bit(sh_hit, s) && !kvpc_bit(sh_taken, s) && (pos >= C || meta[ref_off + s] == 0);
        }
        const int f    = free_slot ? 1 : 0;
        const int incl = warp_prefix_inclusive_sum<int, 32>(f);
        if (lane == 31) {
            sh_wsum[warp] = incl;
        }
        __syncthreads();
        if (warp == 0) {
            const int v  = lane < KVPC_WG / 32 ? sh_wsum[lane] : 0;
            const int vi = warp_prefix_inclusive_sum<int, 32>(v);
            if (lane < KVPC_WG / 32) {
                sh_wsum[lane] = vi;
            }
        }
        __syncthreads();
        const int total = sh_wsum[KVPC_WG / 32 - 1];
        const int rank  = (warp > 0 ? sh_wsum[warp - 1] : 0) + incl - f;
        if (free_slot && assigned + rank < M) {
            const int k   = assigned + rank;
            const int e   = sh_miss[k];
            const int b   = list[e] >> 2;
            const int old = meta[slot_off + s];
            if (old >= 0) {
                meta[map_off + old] = -1;
            }
            meta[map_off + b]          = s;
            meta[slot_off + s]         = b;
            meta[miss_off + 2 * k]     = b;
            meta[miss_off + 2 * k + 1] = s;
            sh_slot[e] = s;
            atomicOr(&sh_taken[s >> 5], 1u << (s & 31));
            if (k == M - 1) {
                sh_final = pos + 1;
            }
        }
        assigned = min(M, assigned + total);
        __syncthreads();
    }

    // 3. the hand clears the reference bits it passed (slots taken now start clear); hits keep theirs
    const int passed = sh_final;
    for (int pos = tid; pos < passed; pos += KVPC_WG) {
        const int s = (hand + pos) % C;
        if (!kvpc_bit(sh_hit, s)) {
            meta[ref_off + s] = 0;
        }
    }
    if (tid == 0) {
        meta[0] = (hand + passed) % C;
        meta[1] = assigned;
    }

    // 4. the list rewritten to cache rows, the mask gathered into the same order
    for (int i = tid; i < n; i += KVPC_WG) {
        const int c = list[i];
        int out = -1;
        if (c >= 0) {
            int j = i;
            while (j > 0 && sh_slot[j] == KVPC_SLOT_FOLLOW) {
                j--;
            }
            const int s = sh_slot[j];
            if (s >= 0) {
                out = s * 4 + (c & 3);
                out_mask[out] = mrow[c];
            }
        }
        out_list[i] = out;
    }
}

// the blocks queued by kvpc_update, host -> cache: 4 rows of K and 4 of V per block, 16 bytes per thread
static __global__ void kvpc_copy(const int32_t * __restrict__ meta, const uint4 * __restrict__ hk, const uint4 * __restrict__ hv,
        uint4 * __restrict__ ck, uint4 * __restrict__ cv, const int miss_off, const int k_row, const int v_row, const int KV) {
    const int M         = meta[1];
    const int kb        = 4 * k_row;
    const int per_block = kb + 4 * v_row;
    const int total     = M * per_block;
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < total; u += gridDim.x * blockDim.x) {
        const int m = u / per_block;
        int       w = u - m * per_block;
        const int b = meta[miss_off + 2 * m];
        const int s = meta[miss_off + 2 * m + 1];
        if (w < kb) {
            const int r   = w / k_row;
            const int x   = w - r * k_row;
            const int src = b * 4 + r;
            if (src < KV) {
                ck[(int64_t) (s * 4 + r) * k_row + x] = hk[(int64_t) src * k_row + x];
            }
        } else {
            w -= kb;
            const int r   = w / v_row;
            const int x   = w - r * v_row;
            const int src = b * 4 + r;
            if (src < KV) {
                cv[(int64_t) (s * 4 + r) * v_row + x] = hv[(int64_t) src * v_row + x];
            }
        }
    }
}

// the cached blocks of the rows a SET_ROWS writes are dropped (threads hitting one block write the same values)
static __global__ void kvpc_inval(const char * __restrict__ ix, const int n, const int idx64, const int64_t row0,
        int32_t * __restrict__ meta, const int n_blocks, const int ref_off, const int slot_off, const int map_off) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t row = (idx64 ? ((const int64_t *) ix)[i] : (int64_t) ((const int32_t *) ix)[i]) + row0;
    const int64_t b   = row >> 2;
    if (b < 0 || b >= n_blocks) {
        return;
    }
    const int s = meta[map_off + b];
    if (s >= 0) {
        meta[map_off + b]  = -1;
        meta[slot_off + s] = -1;
        meta[ref_off + s]  = 0;
    }
}

struct ggml_cuda_kv_pool_cache {
    int          device   = -1;
    const char * k_host   = nullptr;  // cell 0 of the layer's K / V in host memory
    const char * v_host   = nullptr;
    size_t       k_row    = 0;        // bytes per cell
    size_t       v_row    = 0;
    int          n_blocks = 0;        // blocks up to the end of the cache tensor
    int          slots    = 0;
    char *       mem      = nullptr;  // one allocation: kc | vc | mask | meta
    char *       kc       = nullptr;
    char *       vc       = nullptr;
    half *       mask     = nullptr;
    int32_t *    meta     = nullptr;
    uint64_t     generation = 0;      // kvpc_generation the contents match
    bool         reset      = false;  // clear the state before the next graph on this device

    int    ref_off()   const { return 4; }
    int    slot_off()  const { return 4 + slots; }
    int    map_off()   const { return 4 + 2 * slots; }
    int    miss_off()  const { return 4 + 2 * slots + n_blocks; }
    size_t meta_ints() const { return (size_t) miss_off() + 2 * KVPC_MAXN; }
};

static std::mutex                                             kvpc_mutex;
static std::vector<std::unique_ptr<ggml_cuda_kv_pool_cache>> kvpc_caches;
static std::atomic<int>                                       kvpc_count{0};
static std::atomic<uint64_t>                                  kvpc_generation{1};
static std::atomic<uint64_t>                                  kvpc_epoch{0};

static bool kvpc_enabled() {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_KV_POOL_CACHE");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

static int kvpc_slots_env() {
    static const int slots = [] {
        const char * env = getenv("GGML_CUDA_KV_POOL_CACHE_SLOTS");
        return env ? std::max(0, atoi(env)) : 2048;
    }();
    return slots;
}

// header + reference bits -> 0, slot -> block and block -> slot -> -1
// largest batch that goes through the cache row by row
static int kvpc_max_rows() {
    static const int rows = [] {
        const char * env = getenv("GGML_CUDA_KV_POOL_CACHE_ROWS");
        return env ? atoi(env) : 8;
    }();
    return rows;
}

static void kvpc_reset(const ggml_cuda_kv_pool_cache & c, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(c.meta, 0, (size_t) c.slot_off() * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(c.meta + c.slot_off(), 0xFF, (size_t) (c.miss_off() - c.slot_off()) * sizeof(int32_t), stream));
}

uint64_t ggml_cuda_kv_pool_cache_epoch() {
    return kvpc_epoch.load();
}

void ggml_cuda_kv_pool_cache_host_write() {
    if (kvpc_count.load() > 0) {
        kvpc_generation.fetch_add(1);
    }
}

// frees the caches that match (caller holds kvpc_mutex); graphs captured with them are captured again (epoch)
template <typename F>
static int kvpc_free_if(F && match) {
    int n = 0;
    for (auto it = kvpc_caches.begin(); it != kvpc_caches.end();) {
        const ggml_cuda_kv_pool_cache & c = **it;
        if (match(c)) {
            ggml_cuda_set_device(c.device);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(c.mem));
            it = kvpc_caches.erase(it);
            kvpc_count.fetch_sub(1);
            n++;
        } else {
            ++it;
        }
    }
    if (n > 0) {
        kvpc_epoch.fetch_add(1);
    }
    return n;
}

void ggml_cuda_kv_pool_cache_drop_range(const char * lo, const char * hi) {
    std::lock_guard<std::mutex> lock(kvpc_mutex);
    kvpc_free_if([&](const ggml_cuda_kv_pool_cache & c) {
        return (c.k_host >= lo && c.k_host < hi) || (c.v_host >= lo && c.v_host < hi);
    });
}

void ggml_cuda_kv_pool_cache_graph_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (kvpc_count.load() == 0) {
        return;
    }
    // a graph that writes host-direct memory with anything but SET_ROWS (K shift, cache copies) may change cached blocks
    const ggml_tensor * writer = nullptr;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_SET_ROWS && !ggml_op_is_empty(n->op) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                n->buffer != nullptr && ggml_cuda_buffer_is_host_direct(n->buffer)) {
            writer = n;
            break;
        }
    }

    std::lock_guard<std::mutex> lock(kvpc_mutex);
    const uint64_t gen = kvpc_generation.load();
    for (auto & c : kvpc_caches) {
        if (c->device == ctx.device && (c->reset || c->generation != gen)) {
            kvpc_reset(*c, ctx.stream());
            c->reset      = false;
            c->generation = gen;
        }
    }
    // the writer's changes land after this graph: the caches start over before the next one
    if (writer != nullptr) {
        kvpc_generation.fetch_add(1);
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: decode block caches reset: %s (%s) writes host memory\n", __func__, writer->name, ggml_op_name(writer->op));
        }
    }
}

void ggml_cuda_kv_pool_cache_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * idx, const ggml_tensor * dst) {
    if (kvpc_count.load() == 0 || dst->buffer == nullptr || !ggml_cuda_buffer_is_host_direct(dst->buffer)) {
        return;
    }
    std::lock_guard<std::mutex> lock(kvpc_mutex);
    const char * d      = (const char *) dst->data;
    const size_t dbytes = ggml_nbytes(dst);
    for (auto & cp : kvpc_caches) {
        ggml_cuda_kv_pool_cache & c = *cp;
        if (c.device != ctx.device) {
            continue;
        }
        for (int s = 0; s < 2; s++) {
            const char * base = s ? c.v_host : c.k_host;
            const size_t row  = s ? c.v_row : c.k_row;
            const char * end  = base + (size_t) c.n_blocks * 4 * row;
            if (d >= end || d + dbytes <= base) {
                continue;
            }
            const bool simple = d >= base && (size_t) (d - base) % row == 0 && (size_t) dst->nb[1] == row &&
                                dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(idx) &&
                                ggml_nelements(idx) == idx->ne[0] && idx->ne[0] > 0 &&
                                (idx->type == GGML_TYPE_I64 || idx->type == GGML_TYPE_I32) &&
                                (idx->buffer == nullptr || !ggml_cuda_buffer_is_host_direct(idx->buffer));
            if (!simple) {
                kvpc_reset(c, ctx.stream());
                continue;
            }
            const int n = (int) idx->ne[0];
            kvpc_inval<<<(n + 255) / 256, 256, 0, ctx.stream()>>>((const char *) idx->data, n, idx->type == GGML_TYPE_I64 ? 1 : 0,
                (int64_t) ((size_t) (d - base) / row), c.meta, c.n_blocks, c.ref_off(), c.slot_off(), c.map_off());
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// the cache of the layer whose K / V start at k->data / v->data (cell 0), created on first use; nullptr = read in place
static ggml_cuda_kv_pool_cache * kvpc_get(ggml_backend_cuda_context & ctx, const ggml_tensor * k, const ggml_tensor * v, const int n_list) {
    std::lock_guard<std::mutex> lock(kvpc_mutex);
    for (auto & c : kvpc_caches) {
        if (c->device == ctx.device && c->k_host == (const char *) k->data && c->v_host == (const char *) v->data &&
                c->k_row == k->nb[1] && c->v_row == v->nb[1] && c->slots >= n_list) {
            return c.get();
        }
    }
    static bool failed[GGML_CUDA_MAX_DEVICES] = {};  // no VRAM once: read in place from then on
    if (failed[ctx.device]) {
        return nullptr;
    }
    // no allocation while a graph is captured: the in-place reads run, and the next direct run creates the cache
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    // cells from cell 0 of the view to the end of the cache tensor: every index the list can hold
    const auto rows_to_end = [](const ggml_tensor * t) -> size_t {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const size_t off   = t->view_src ? t->view_offs : 0;
        const size_t bytes = ggml_nbytes(base);
        return bytes > off ? (bytes - off) / t->nb[1] : 0;
    };
    const size_t rows = std::min(rows_to_end(k), rows_to_end(v));
    int slots = std::max({ kvpc_slots_env(), n_list, KVPC_WG });
    slots = (slots + 31) & ~31;
    if (rows == 0 || rows > (size_t) INT32_MAX / 2 || slots > KVPC_MAXC) {
        return nullptr;
    }

    auto c = std::make_unique<ggml_cuda_kv_pool_cache>();
    c->device   = ctx.device;
    c->k_host   = (const char *) k->data;
    c->v_host   = (const char *) v->data;
    c->k_row    = k->nb[1];
    c->v_row    = v->nb[1];
    c->n_blocks = (int) ((rows + 3) / 4);
    c->slots    = slots;
    ggml_cuda_set_device(ctx.device);
    const size_t kc_bytes   = GGML_PAD((size_t) slots * 4 * c->k_row, 256);
    const size_t vc_bytes   = GGML_PAD((size_t) slots * 4 * c->v_row, 256);
    const size_t mask_bytes = GGML_PAD((size_t) slots * 4 * sizeof(half), 256);
    const size_t meta_bytes = c->meta_ints() * sizeof(int32_t);
    if (cudaMalloc((void **) &c->mem, kc_bytes + vc_bytes + mask_bytes + meta_bytes) == cudaSuccess) {
        c->kc   = c->mem;
        c->vc   = c->kc + kc_bytes;
        c->mask = (half *) (c->vc + vc_bytes);
        c->meta = (int32_t *) ((char *) c->mask + mask_bytes);
    } else {
        (void) cudaGetLastError();
        failed[ctx.device] = true;
        GGML_LOG_WARN("%s: device %d: no VRAM for the decode block cache, reading host KV in place\n", __func__, ctx.device);
        return nullptr;
    }
    kvpc_reset(*c, ctx.stream());
    c->generation = kvpc_generation.load();
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: device %d: decode block cache for host KV: %d blocks x 4 cells per layer (K %zu + V %zu bytes per cell, %.1f MiB)\n",
            __func__, ctx.device, slots, c->k_row, c->v_row,
            ((double) slots * 4 * (c->k_row + c->v_row + sizeof(half)) + (double) c->meta_ints() * sizeof(int32_t)) / (1024.0 * 1024.0));
    }
    kvpc_caches.push_back(std::move(c));
    kvpc_count.fetch_add(1);
    kvpc_epoch.fetch_add(1);
    return kvpc_caches.back().get();
}

// whole cell rows (a multiple of 16 bytes holding every KV head), the first KV stream (SET_ROWS writes the whole
// cache tensor, which maps onto the cache's block range only from cell 0), one mask row
static bool kvpc_ok(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * mask, const int n_kv_max) {
    if (!kvpc_enabled() || Q->ne[1] != 1 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[3] != 1 ||
            n_kv_max > KVPC_MAXN || K->buffer == nullptr || V->buffer == nullptr ||
            !ggml_cuda_buffer_is_host_direct(K->buffer) || !ggml_cuda_buffer_is_host_direct(V->buffer)) {
        return false;
    }
    const auto stream0 = [](const ggml_tensor * t) { return t->view_src == nullptr || t->view_offs == 0; };
    return stream0(K) && stream0(V) && K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0 &&
           (size_t) (K->ne[2] - 1) * K->nb[2] + ggml_row_size(K->type, K->ne[0]) <= (size_t) K->nb[1] &&
           (size_t) (V->ne[2] - 1) * V->nb[2] + ggml_row_size(V->type, V->ne[0]) <= (size_t) V->nb[1];
}

// R181: decode over a short host-resident context. The sparse path starts at KV >= 2x its list, because in VRAM the dense
// kernels are faster below that. From host memory they read the whole context over PCIe for every token (10 ms of 27 at
// 3K cells on an x4 link), while the block cache holds all of it. Decided from the shapes and the buffers only, so the
// allocation size and the launch agree.
static bool qsa_short_host_kv(const ggml_tensor * dst) {
    const ggml_tensor * Q  = dst->src[0];
    const int64_t       KV = dst->src[1]->ne[1];
    if (kvpc_max_rows() <= 0 || Q->ne[1] > kvpc_max_rows() || KV < 512) {
        return false;
    }
    const int64_t n = qsa_list_len(dst);
    ggml_tensor q1 = *Q;
    q1.ne[1] = 1;
    return n <= KVPC_MAXN && kvpc_ok(&q1, dst->src[1], dst->src[2], dst->src[3], (int) n);
}

void ggml_cuda_flash_attn_ext_qsa_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();

    const int     D        = (int) K->ne[0];
    const int     KV       = (int) K->ne[1];
    const int     n_tokens = (int) Q->ne[1];
    const int     ne3      = (int) Q->ne[3];
    const int     n_kv_max = (int) qsa_list_len(dst);
    const int     n_blk_max = std::min(n_kv_max, KV/4 + 1);  // 4-cell blocks the list can touch
    GGML_ASSERT(n_kv_max > 0);

    const size_t mts = ggml_type_size(mask->type);

    // R181: the verify of a few drafts over host-resident K/V runs row by row, so that every row reads through the block
    // cache. In place each row fetched all its selected cells over PCIe. One row at a time also keeps the cache simple: a
    // later row may evict blocks of an earlier one, whose attention is already in the stream.
    if (n_tokens > 1 && n_tokens <= kvpc_max_rows()) {
        ggml_tensor q1 = *Q, m1 = *mask, d1 = *dst;
        q1.ne[1] = m1.ne[1] = d1.ne[2] = 1;
        if (kvpc_ok(&q1, K, V, &m1, n_kv_max) && kvpc_get(ctx, K, V, n_blk_max) != nullptr) {
            d1.src[0] = &q1;
            d1.src[3] = &m1;
            for (int t = 0; t < n_tokens; t++) {
                q1.data = (char *) Q->data    + t*Q->nb[1];
                m1.data = (char *) mask->data + t*mask->nb[1];
                d1.data = (char *) dst->data  + t*dst->nb[2];
                ggml_cuda_flash_attn_ext_qsa_sparse(ctx, &d1);
            }
            return;
        }
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    // compaction: few rows (decode) -> split each row into chunks of whole blocks
    const int rows = n_tokens*ne3;
    constexpr int compact_step = QSA_THREADS*QSA_COMPACT_PER_THREAD;
    int n_chunks = 1;
    if (rows < 2*nsm && KV > 4*compact_step) {
        n_chunks = std::min({64, (2*nsm + rows - 1)/rows, (KV + 2*compact_step - 1)/(2*compact_step)});
    }
    int chunk_len = (KV + n_chunks - 1)/n_chunks;
    chunk_len = (chunk_len + compact_step - 1)/compact_step*compact_step;
    n_chunks  = (KV + chunk_len - 1)/chunk_len;

    const int64_t nbm1 = (int64_t) (mask->nb[1]/mts);
    const int64_t nbm3 = (int64_t) (mask->nb[3]/mts);

    ggml_cuda_pool_alloc<int32_t> idx(ctx.pool(), (size_t) ne3*n_tokens*n_kv_max);
    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool());
    if (n_chunks > 1) {
        counts.alloc((size_t) rows*n_chunks);
        qsa_sparse_count<<<dim3(n_chunks, n_tokens, ne3), QSA_THREADS, 0, stream>>>(
            (const half *) mask->data, counts.get(), KV, chunk_len, n_chunks, n_tokens, nbm1, nbm3, (int) mask->ne[3]);
        CUDA_CHECK(cudaGetLastError());
    }
    qsa_sparse_compact<<<dim3(n_chunks, n_tokens, ne3), QSA_THREADS, 0, stream>>>(
        (const half *) mask->data, idx.get(), n_chunks > 1 ? counts.get() : nullptr,
        KV, chunk_len, n_chunks, n_kv_max, n_tokens, nbm1, nbm3, (int) mask->ne[3]);
    CUDA_CHECK(cudaGetLastError());

    qsa_sparse_params p = {};
    p.Q    = (const char *) Q->data;
    p.K    = (const char *) K->data;
    p.V    = (const char *) V->data;
    p.mask = (const half *) mask->data;
    p.idx  = idx.get();
    p.dst  = (float *) dst->data;

    // R173 P2c: one-token calls over host-resident K/V read the selected cells through the VRAM block cache
    ggml_cuda_pool_alloc<int32_t> idx_cache(ctx.pool());
    bool pool_cache = false;
    if (kvpc_ok(Q, K, V, mask, n_kv_max)) {
        if (ggml_cuda_kv_pool_cache * c = kvpc_get(ctx, K, V, n_blk_max)) {
            idx_cache.alloc((size_t) n_kv_max);
            kvpc_update<<<1, KVPC_WG, 0, stream>>>(idx.get(), (const half *) mask->data, c->meta, idx_cache.get(), c->mask,
                n_kv_max, c->slots, c->n_blocks, c->ref_off(), c->slot_off(), c->map_off(), c->miss_off());
            CUDA_CHECK(cudaGetLastError());
            kvpc_copy<<<64, 256, 0, stream>>>(c->meta, (const uint4 *) K->data, (const uint4 *) V->data, (uint4 *) c->kc, (uint4 *) c->vc,
                c->miss_off(), (int) (c->k_row / 16), (int) (c->v_row / 16), KV);
            CUDA_CHECK(cudaGetLastError());
            p.K    = c->kc;
            p.V    = c->vc;
            p.mask = c->mask;
            p.idx  = idx_cache.get();
            pool_cache = true;
        }
    }

    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.n_tokens  = n_tokens;
    p.n_head_kv = (int) K->ne[2];
    p.gqa       = (int) (Q->ne[2] / K->ne[2]);
    p.n_kv_max  = n_kv_max;
    p.n_tiles   = (n_kv_max + QSA_BC - 1) / QSA_BC;
    p.rk3       = (int) (Q->ne[3] / K->ne[3]);
    p.nem3      = (int) mask->ne[3];
    p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
    p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
    p.nbm1 = (int64_t) (mask->nb[1]/mts);
    p.nbm3 = (int64_t) (mask->nb[3]/mts);
    if (pool_cache) {
        // the one mask row, gathered into cache-row order
        p.nbm1 = 0;
        p.nbm3 = 0;
        p.nem3 = 1;
    }
    p.nb1 = dst->nb[1]; p.nb2 = dst->nb[2]; p.nb3 = dst->nb[3];

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
#if defined(GGML_USE_HIP)
    static const bool wmma_disabled = getenv("GGML_CUDA_FA_SPARSE_WMMA") != nullptr && atoi(getenv("GGML_CUDA_FA_SPARSE_WMMA")) == 0;
    const bool use_wmma = GGML_CUDA_CC_IS_RDNA4(cc) && !wmma_disabled;
#else
    const bool use_wmma = false;
#endif
    if (use_wmma) {
        p.n_tiles = (n_kv_max + 63) / 64;
    }

    // split the list for small batches (decode, MTP verify) so the GPU fills up
    const int blocks = n_tokens*p.n_head_kv*ne3;
    int n_split = 1;
    if (blocks < 2*nsm) {
        n_split = std::min({p.n_tiles, QSA_MAX_SPLIT, (2*nsm + blocks - 1)/blocks});
    }
    p.tiles_per_split = (p.n_tiles + n_split - 1)/n_split;
    p.n_split         = (p.n_tiles + p.tiles_per_split - 1)/p.tiles_per_split;

    const int gmax = use_wmma ? 16 : (p.gqa <= 8 ? 8 : 16);

    static const bool trace = getenv("GGML_CUDA_FA_SPARSE_TRACE") != nullptr;
    if (trace) {
        GGML_LOG_INFO("qsa_sparse_fa: D=%d gqa=%d KV=%d n_kv_max=%d tokens=%d heads_kv=%d ne3=%d split=%d chunks=%d wmma=%d K=%s V=%s\n",
            D, p.gqa, KV, n_kv_max, n_tokens, p.n_head_kv, ne3, p.n_split, n_chunks, (int) use_wmma,
            ggml_type_name(K->type), ggml_type_name(V->type));
    }

    ggml_cuda_pool_alloc<float>  part_O(ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ML(ctx.pool());
    if (p.n_split > 1) {
        const size_t slots = (size_t) blocks*p.n_split*gmax;
        part_O.alloc(slots*D);
        part_ML.alloc(slots);
        p.part_O  = part_O.get();
        p.part_ML = part_ML.get();
    }

#if defined(GGML_USE_HIP)
    if (use_wmma) {
        if (D == 256) {
            qsa_sparse_dispatch_wmma<256>(p, K->type, V->type, ne3, stream);
        } else {
            GGML_ASSERT(D == 128);
            qsa_sparse_dispatch_wmma<128>(p, K->type, V->type, ne3, stream);
        }
        if (p.n_split > 1) {
            if (D == 256) {
                qsa_sparse_combine<256, 16><<<dim3(p.n_tokens, p.n_head_kv*p.gqa, ne3), 256, 0, stream>>>(p);
            } else {
                qsa_sparse_combine<128, 16><<<dim3(p.n_tokens, p.n_head_kv*p.gqa, ne3), 128, 0, stream>>>(p);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
#endif

    if (D == 256) {
        if (gmax == 8) {
            qsa_sparse_dispatch_types<256, 8>(p, K->type, V->type, ne3, stream);
        } else {
            qsa_sparse_dispatch_types<256, 16>(p, K->type, V->type, ne3, stream);
        }
    } else {
        GGML_ASSERT(D == 128);
        if (gmax == 8) {
            qsa_sparse_dispatch_types<128, 8>(p, K->type, V->type, ne3, stream);
        } else {
            qsa_sparse_dispatch_types<128, 16>(p, K->type, V->type, ne3, stream);
        }
    }
}
