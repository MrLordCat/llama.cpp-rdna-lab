// R185: NemoChonk experts on the CPU (AVX2 + FMA), bit for bit what latent-moe.cu computes. See latent-moe.h for the rules.
// Built without fast math; the instruction set is a function attribute, so the rest of the backend keeps its target.

#include "latent-moe.h"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#if defined(__clang__) || defined(__GNUC__)
#define LMOE_TARGET __attribute__((target("avx2,fma")))
#define LMOE_INLINE LMOE_TARGET __attribute__((always_inline)) inline
#else
#define LMOE_TARGET
#define LMOE_INLINE __forceinline
#endif

#if defined(__clang__) || defined(__GNUC__)
#include <cpuid.h>

__attribute__((target("xsave"))) static bool lmoe_os_saves_ymm() {
    return (_xgetbv(0) & 6) == 6;
}

bool ggml_lmoe_cpu_supported() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & bit_OSXSAVE) == 0 || (c & bit_AVX) == 0 || (c & bit_FMA) == 0 || !lmoe_os_saves_ymm()) {
        return false;
    }
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_AVX2) != 0;
}
#else
bool ggml_lmoe_cpu_supported() { return false; }
#endif

static LMOE_INLINE __m256 lmoe_rcp(__m256 a) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 y = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32((int) GGML_LMOE_RCP), _mm256_castps_si256(a)));
    for (int i = 0; i < 3; i++) {
        const __m256 e = _mm256_fnmadd_ps(a, y, one);
        y = _mm256_fmadd_ps(y, e, y);
    }
    return y;
}

static LMOE_INLINE __m256 lmoe_abs(__m256 a) {
    return _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
}

static LMOE_INLINE void lmoe_quantize(const float * a, ggml_lmoe_block & out) {
    __m256 m = lmoe_abs(_mm256_loadu_ps(a));
    for (int i = 8; i < GGML_LMOE_QK; i += 8) {
        m = _mm256_max_ps(m, lmoe_abs(_mm256_loadu_ps(a + i)));
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, m);
    const float amax = *std::max_element(t, t + 8);
    if (!(amax > GGML_LMOE_TINY)) {
        memset(&out, 0, sizeof(out));
        return;
    }
    const __m256 id = _mm256_mul_ps(_mm256_set1_ps(127.0f), lmoe_rcp(_mm256_set1_ps(amax)));
    __m256i v[4];
    for (int i = 0; i < 4; i++) {
        v[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a + 8 * i), id));  // to nearest, ties to even
    }
    const __m256i w = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
    out.d = amax * GGML_LMOE_D;
    _mm256_storeu_si256((__m256i *) out.q, _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
}

// (relu(limit * tanh(y / limit)))^2
static LMOE_INLINE __m256 lmoe_act(__m256 y, __m256 inv_limit, __m256 limit) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 t   = _mm256_mul_ps(y, inv_limit);

    const __m256 z = _mm256_mul_ps(t, t);
    __m256 p = _mm256_set1_ps(GGML_LMOE_TP[0]);
    for (int i = 1; i < 5; i++) {
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(GGML_LMOE_TP[i]));
    }
    const __m256 lo = _mm256_fmadd_ps(_mm256_mul_ps(p, z), t, t);

    const __m256 tc = _mm256_min_ps(t, _mm256_set1_ps(GGML_LMOE_TANH_HI));
    const __m256 u  = _mm256_add_ps(tc, tc);
    const __m256 n  = _mm256_round_ps(_mm256_mul_ps(u, _mm256_set1_ps(GGML_LMOE_LOG2E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(GGML_LMOE_LN2_HI), u);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(GGML_LMOE_LN2_LO), r);
    __m256 e = _mm256_set1_ps(GGML_LMOE_EP[0]);
    for (int i = 1; i < 6; i++) {
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(GGML_LMOE_EP[i]));
    }
    e = _mm256_fmadd_ps(e, _mm256_mul_ps(r, r), r);
    e = _mm256_add_ps(e, one);
    e = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(e), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
    const __m256 hi = _mm256_fmadd_ps(_mm256_set1_ps(-2.0f), lmoe_rcp(_mm256_add_ps(e, one)), one);

    const __m256 th = _mm256_blendv_ps(hi, lo, _mm256_cmp_ps(t, _mm256_set1_ps(GGML_LMOE_TANH_LO), _CMP_LT_OQ));
    const __m256 v  = _mm256_mul_ps(limit, th);
    const __m256 h  = _mm256_mul_ps(v, v);
    const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(t, _mm256_setzero_ps(), _CMP_GT_OQ), _mm256_cmp_ps(h, _mm256_set1_ps(GGML_LMOE_TINY), _CMP_GE_OQ));
    return _mm256_and_ps(h, ok);
}

// adds the partial sums 16, 8, 4, 2 and 1 apart
static LMOE_INLINE float lmoe_sum(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 b = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    __m128 c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    c = _mm_add_ps(c, _mm_movehl_ps(c, c));
    c = _mm_add_ss(c, _mm_movehdup_ps(c));
    return _mm_cvtss_f32(c);
}

// one row of NB blocks times the vectors of NT tokens
template <int NB, int NT>
static LMOE_INLINE void lmoe_row(const uint8_t * w, const ggml_lmoe_block * const * x, float * y) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m4  = _mm256_set1_epi8(15);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc[NT][4];
    for (int t = 0; t < NT; t++) {
        for (int i = 0; i < 4; i++) {
            acc[t][i] = _mm256_setzero_ps();
        }
    }
    for (int b = 0; b < NB; b += 8) {
        __m256i s[NT][8];
        alignas(32) uint32_t e[8];
        alignas(32) float    d[NT][8];
        for (int i = 0; i < 8; i++) {
            const uint8_t * p = w + (size_t) (b + i) * GGML_LMOE_BLOCK;
            e[i] = (uint32_t) p[0] << 23;
            const __m128i q = _mm_loadu_si128((const __m128i *) (p + 1));
            const __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4));
            const __m256i a = _mm256_sign_epi8(v, v);
            for (int t = 0; t < NT; t++) {
                const ggml_lmoe_block & xb = x[t][b + i];
                d[t][i] = xb.d;
                s[t][i] = _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) xb.q), v)), one);
            }
        }
        const __m256 dw = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *) e));
        for (int t = 0; t < NT; t++) {
            const __m256i h0 = _mm256_hadd_epi32(_mm256_hadd_epi32(s[t][0], s[t][1]), _mm256_hadd_epi32(s[t][2], s[t][3]));
            const __m256i h1 = _mm256_hadd_epi32(_mm256_hadd_epi32(s[t][4], s[t][5]), _mm256_hadd_epi32(s[t][6], s[t][7]));
            const __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
            const __m128i hi = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
            const __m256  si = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
            __m256 & ac = acc[t][(b / 8) & 3];
            ac = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_load_ps(d[t])), si, ac);
        }
    }
    for (int t = 0; t < NT; t++) {
        y[t] = lmoe_sum(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

LMOE_TARGET void ggml_lmoe_cpu_quantize(const float * a, ggml_lmoe_block * out, int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        lmoe_quantize(a + b * GGML_LMOE_QK, out[b]);
    }
}

template <int NT>
LMOE_TARGET static void lmoe_up(const uint8_t * up, int b0, int b1, const ggml_lmoe_block * const * x, ggml_lmoe_block * const * h,
        float inv_limit, float limit) {
    const __m256 vi = _mm256_set1_ps(inv_limit);
    const __m256 vl = _mm256_set1_ps(limit);
    for (int b = b0; b < b1; b++) {
        alignas(32) float y[NT][GGML_LMOE_QK];
        for (int r = 0; r < GGML_LMOE_QK; r++) {
            const uint8_t * p = up + (size_t) (b * GGML_LMOE_QK + r) * GGML_LMOE_ROW_UP;
            for (size_t o = 0; o < GGML_LMOE_ROW_UP; o += 64) {
                _mm_prefetch((const char *) p + 2048 + o, _MM_HINT_T0);
            }
            float t[NT];
            lmoe_row<GGML_LMOE_NB_IN, NT>(p, x, t);
            for (int i = 0; i < NT; i++) {
                y[i][r] = t[i];
            }
        }
        for (int i = 0; i < NT; i++) {
            for (int r = 0; r < GGML_LMOE_QK; r += 8) {
                _mm256_store_ps(y[i] + r, lmoe_act(_mm256_load_ps(y[i] + r), vi, vl));
            }
            lmoe_quantize(y[i], h[i][b]);
        }
    }
}

template <int NT>
LMOE_TARGET static void lmoe_down(const uint8_t * down, int r0, int r1, const ggml_lmoe_block * const * h, float * const * out) {
    for (int r = r0; r < r1; r++) {
        float t[NT];
        lmoe_row<GGML_LMOE_NB_FF, NT>(down + (size_t) r * GGML_LMOE_ROW_DOWN, h, t);
        for (int i = 0; i < NT; i++) {
            out[i][r] = t[i];
        }
    }
}

void ggml_lmoe_cpu_up(const uint8_t * up, int b0, int b1, const ggml_lmoe_block * const * x, ggml_lmoe_block * const * h, int n,
        float inv_limit, float limit) {
    for (int i = 0; i < n;) {
        if (n - i >= 4) {
            lmoe_up<4>(up, b0, b1, x + i, h + i, inv_limit, limit);
            i += 4;
        } else if (n - i >= 2) {
            lmoe_up<2>(up, b0, b1, x + i, h + i, inv_limit, limit);
            i += 2;
        } else {
            lmoe_up<1>(up, b0, b1, x + i, h + i, inv_limit, limit);
            i += 1;
        }
    }
}

void ggml_lmoe_cpu_down(const uint8_t * down, int r0, int r1, const ggml_lmoe_block * const * h, float * const * out, int n) {
    for (int i = 0; i < n;) {
        if (n - i >= 4) {
            lmoe_down<4>(down, r0, r1, h + i, out + i);
            i += 4;
        } else if (n - i >= 2) {
            lmoe_down<2>(down, r0, r1, h + i, out + i);
            i += 2;
        } else {
            lmoe_down<1>(down, r0, r1, h + i, out + i);
            i += 1;
        }
    }
}

static LMOE_INLINE void lmoe_pack(const ggml_lmoe_block & b, ggml_lmoe_x8 & g, int i) {
    const __m256i q = _mm256_loadu_si256((const __m256i *) b.q);
    // bytes + 128 summed in groups of 8, minus the offset
    const __m256i s = _mm256_sad_epu8(_mm256_xor_si256(q, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
    const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    g.c[i] = 12 * (_mm_cvtsi128_si32(t) + _mm_extract_epi32(t, 2) - 128 * GGML_LMOE_QK);
    g.d[i] = b.d;
    for (int k = 0; k < 8; k++) {
        memcpy(g.q[k] + 4 * i, b.q + 4 * k, 4);
    }
}

LMOE_TARGET void ggml_lmoe_cpu_pack(const ggml_lmoe_block * in, ggml_lmoe_x8 * out, int n_groups) {
    for (int b = 0; b < 8 * n_groups; b++) {
        lmoe_pack(in[b], out[b / 8], b % 8);
    }
}

// one row of NG groups of 8 blocks times the vectors of n tokens; y[t * stride]
template <int NG>
static LMOE_INLINE void lmoe_row8(const uint8_t * w, const ggml_lmoe_x8 * const * x, int n, float * y, int stride) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i m4  = _mm256_set1_epi8(15);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc[GGML_LMOE_CPU_TOKENS][4];
    for (int t = 0; t < n; t++) {
        for (int i = 0; i < 4; i++) {
            acc[t][i] = _mm256_setzero_ps();
        }
    }
    for (int g = 0; g < NG; g++) {
        const uint8_t * p = w + (size_t) g * 8 * GGML_LMOE_BLOCK;
        uint64_t e = 0;
        for (int i = 0; i < 8; i++) {
            e |= (uint64_t) p[i * GGML_LMOE_BLOCK] << (8 * i);
        }
        const __m256 dw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) e)), 23));
        __m256i r[4];
        for (int i = 0; i < 4; i++) {
            r[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (p + i * GGML_LMOE_BLOCK + 1))),
                    _mm_loadu_si128((const __m128i *) (p + (i + 4) * GGML_LMOE_BLOCK + 1)), 1);
        }
        const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        const __m256i b[4] = { _mm256_unpacklo_epi64(a0, a2), _mm256_unpackhi_epi64(a0, a2), _mm256_unpacklo_epi64(a1, a3), _mm256_unpackhi_epi64(a1, a3) };
        __m256i v[8];  // the low nibbles are the values 0-15 of a block, the high ones 16-31
        for (int i = 0; i < 4; i++) {
            v[i]     = _mm256_shuffle_epi8(lut, _mm256_and_si256(b[i], m4));
            v[i + 4] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b[i], 4), m4));
        }
        for (int t = 0; t < n; t++) {
            const ggml_lmoe_x8 & xg = x[t][g];
            // a pair is at most 2 * 24 * 127, four of them fit 16 bits
            __m256i s0 = _mm256_maddubs_epi16(v[0], _mm256_load_si256((const __m256i *) xg.q[0]));
            __m256i s1 = _mm256_maddubs_epi16(v[4], _mm256_load_si256((const __m256i *) xg.q[4]));
            for (int k = 1; k < 4; k++) {
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(v[k],     _mm256_load_si256((const __m256i *) xg.q[k])));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(v[k + 4], _mm256_load_si256((const __m256i *) xg.q[k + 4])));
            }
            const __m256i s = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(s0, one), _mm256_madd_epi16(s1, one)),
                    _mm256_load_si256((const __m256i *) xg.c));
            acc[t][g & 3] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_load_ps(xg.d)), _mm256_cvtepi32_ps(s), acc[t][g & 3]);
        }
    }
    for (int t = 0; t < n; t++) {
        y[t * stride] = lmoe_sum(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

LMOE_TARGET void ggml_lmoe_cpu_expert(const uint8_t * up, const uint8_t * down, const ggml_lmoe_x8 * const * x, ggml_lmoe_x8 * h, float * const * out,
        int n_all, float inv_limit, float limit) {
    const __m256 vi = _mm256_set1_ps(inv_limit);
    const __m256 vl = _mm256_set1_ps(limit);
    for (int first = 0; first < n_all; first += GGML_LMOE_CPU_TOKENS) {
        const int n = std::min(n_all - first, GGML_LMOE_CPU_TOKENS);
        const ggml_lmoe_x8 * hp[GGML_LMOE_CPU_TOKENS];
        for (int t = 0; t < n; t++) {
            hp[t] = h + (size_t) t * GGML_LMOE_NG_FF;
        }
        for (int b = 0; b < GGML_LMOE_NB_FF; b++) {
            alignas(32) float y[GGML_LMOE_CPU_TOKENS][GGML_LMOE_QK];
            for (int r = 0; r < GGML_LMOE_QK; r++) {
                const uint8_t * p = up + (size_t) (b * GGML_LMOE_QK + r) * GGML_LMOE_ROW_UP;
                for (size_t o = 0; o < GGML_LMOE_ROW_UP; o += 64) {
                    _mm_prefetch((const char *) p + 2048 + o, _MM_HINT_T0);
                }
                lmoe_row8<GGML_LMOE_NG_IN>(p, x + first, n, y[0] + r, GGML_LMOE_QK);
            }
            for (int t = 0; t < n; t++) {
                for (int r = 0; r < GGML_LMOE_QK; r += 8) {
                    _mm256_store_ps(y[t] + r, lmoe_act(_mm256_load_ps(y[t] + r), vi, vl));
                }
                ggml_lmoe_block q;
                lmoe_quantize(y[t], q);
                lmoe_pack(q, h[(size_t) t * GGML_LMOE_NG_FF + b / 8], b % 8);
            }
        }
        for (int r = 0; r < GGML_LMOE_N_IN; r++) {
            float y[GGML_LMOE_CPU_TOKENS];
            lmoe_row8<GGML_LMOE_NG_FF>(down + (size_t) r * GGML_LMOE_ROW_DOWN, hp, n, y, 1);
            for (int t = 0; t < n; t++) {
                out[first + t][r] = y[t];
            }
        }
    }
}

#else

bool ggml_lmoe_cpu_supported() { return false; }
void ggml_lmoe_cpu_pack(const ggml_lmoe_block *, ggml_lmoe_x8 *, int) {}
void ggml_lmoe_cpu_expert(const uint8_t *, const uint8_t *, const ggml_lmoe_x8 * const *, ggml_lmoe_x8 *, float * const *, int, float, float) {}
void ggml_lmoe_cpu_quantize(const float *, ggml_lmoe_block *, int) {}
void ggml_lmoe_cpu_up(const uint8_t *, int, int, const ggml_lmoe_block * const *, ggml_lmoe_block * const *, int, float, float) {}
void ggml_lmoe_cpu_down(const uint8_t *, int, int, const ggml_lmoe_block * const *, float * const *, int) {}

#endif
