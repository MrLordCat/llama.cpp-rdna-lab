#include "score-rows.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SCORE_ROWS_X86 1
#include <cpuid.h>
#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__)
#define SCORE_ROWS_TARGET __attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#else
#define SCORE_ROWS_TARGET __attribute__((target("avx2,fma")))
#endif
#else
#define SCORE_ROWS_X86 0
#endif

namespace {

int nearest_int(float value) {
    const float rounded = value + 12582912.0f;
    int bits;
    std::memcpy(&bits, &rounded, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

float read_header(const uint16_t * data, int index) {
    float value;
    std::memcpy(&value, data + 2 * index, sizeof(value));
    return value;
}

void write_header(uint16_t * data, int index, float value) {
    std::memcpy(data + 2 * index, &value, sizeof(value));
}

template<bool Quantize, bool Kld>
void score_scalar(const float * logits, const uint16_t * base, int n, uint16_t * q, score_row & out) {
    out = {0.0f, -1, 0.0, 0.0, 0.0, -1};
    if (n <= 0) {
        if constexpr (Quantize) {
            write_header(q, 0, 0.0f);
            write_header(q, 1, 0.0f);
        }
        return;
    }

    float max_logit = logits[0];
    float min_logit = max_logit;
    int imax = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
        if constexpr (Quantize) {
            min_logit = std::min(min_logit, logits[i]);
        }
    }

    float scale = 0.0f;
    float inv_scale = 0.0f;
    if constexpr (Quantize) {
        min_logit = std::max(min_logit, max_logit - 16.0f);
        scale = (max_logit - min_logit) / 65535.0f;
        if (scale) {
            inv_scale = 1.0f / scale;
        }
        write_header(q, 0, scale);
    }

    float base_scale = 0.0f;
    float base_min = 0.0f;
    float base_max = 0.0f;
    if constexpr (Kld) {
        base_scale = read_header(base, 0);
        base_min = read_header(base, 1);
    }

    double sum = 0.0;
    double kld_a = 0.0;
    double kld_b = 0.0;
    int imax_base = -1;
    for (int i = 0; i < n; ++i) {
        sum += expf(logits[i] - max_logit);
        if constexpr (Quantize) {
            q[i + 4] = scale && logits[i] > min_logit ? nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
        }
        if constexpr (Kld) {
            const float p_log_base = base_scale * base[i + 4] + base_min;
            if (i == 0 || p_log_base > base_max) {
                base_max = p_log_base;
                imax_base = i;
            }
            if (p_log_base > -16.0f) {
                const float p_base = expf(p_log_base);
                kld_a += p_base * (p_log_base - logits[i]);
                kld_b += p_base;
            }
        }
    }
    if constexpr (Quantize) {
        const float log_sum_exp = std::log(sum);
        write_header(q, 1, min_logit - max_logit - log_sum_exp);
    }
    out = {max_logit, imax, sum, kld_a, kld_b, imax_base};
}

#if SCORE_ROWS_X86

SCORE_ROWS_TARGET
__attribute__((always_inline)) inline __m256 exp_avx(__m256 x) {
    const __m256 cutoff = _mm256_set1_ps(-87.0f);
    const __m256 keep = _mm256_cmp_ps(x, cutoff, _CMP_GE_OQ);
    x = _mm256_max_ps(x, cutoff);
    const __m256 z = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(z, _mm256_set1_ps(-0.00021219444005469058f), r);
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(power)), keep);
}

SCORE_ROWS_TARGET
__attribute__((always_inline)) inline void add_double(__m256 v, __m256d & lo, __m256d & hi) {
    lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
    hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
}

SCORE_ROWS_TARGET
__attribute__((always_inline)) inline void add_exp(__m256 x, __m256 maximum, __m256d & lo, __m256d & hi) {
    // Restore the low bits lost when subtracting the maximum.
    const __m256 difference = _mm256_sub_ps(x, maximum);
    const __m256 part = _mm256_sub_ps(difference, x);
    __m256 error = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_sub_ps(difference, part)), _mm256_add_ps(maximum, part));
    error = _mm256_and_ps(error, _mm256_cmp_ps(difference, _mm256_set1_ps(-87.0f), _CMP_GE_OQ));
    const __m256 value = exp_avx(difference);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d lo_factor = _mm256_add_pd(one, _mm256_cvtps_pd(_mm256_castps256_ps128(error)));
    const __m256d hi_factor = _mm256_add_pd(one, _mm256_cvtps_pd(_mm256_extractf128_ps(error, 1)));
    lo = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(value)), lo_factor, lo);
    hi = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(value, 1)), hi_factor, hi);
}

SCORE_ROWS_TARGET
__attribute__((always_inline)) inline double sum_double(__m256d lo, __m256d hi) {
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, _mm256_add_pd(lo, hi));
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
}

template<bool Quantize, bool Kld>
SCORE_ROWS_TARGET
void score_avx(const float * logits, const uint16_t * base, int n, uint16_t * q, score_row & out) {
    if (n <= 0) {
        score_scalar<Quantize, Kld>(logits, base, n, q, out);
        return;
    }

    __m256 vmax = _mm256_set1_ps(logits[0]);
    __m256 vmin = vmax;
    __m256 bad = _mm256_setzero_ps();
    __m256i imax_vec = _mm256_setzero_si256();
    __m256i index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        const __m256 x = _mm256_loadu_ps(logits + i);
        const __m256 bigger = _mm256_cmp_ps(x, vmax, _CMP_GT_OQ);
        vmax = _mm256_blendv_ps(vmax, x, bigger);
        imax_vec = _mm256_blendv_epi8(imax_vec, index, _mm256_castps_si256(bigger));
        if constexpr (Quantize) {
            vmin = _mm256_blendv_ps(vmin, x, _mm256_cmp_ps(x, vmin, _CMP_LT_OQ));
        }
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        index = _mm256_add_epi32(index, _mm256_set1_epi32(8));
    }

    alignas(32) float max_values[8];
    alignas(32) int max_indices[8];
    _mm256_store_ps(max_values, vmax);
    _mm256_store_si256(reinterpret_cast<__m256i *>(max_indices), imax_vec);
    float max_logit = logits[0];
    float min_logit = logits[0];
    int imax = 0;
    for (int j = 0; j < 8; ++j) {
        if (max_values[j] > max_logit || (max_values[j] == max_logit && max_indices[j] < imax)) {
            max_logit = max_values[j];
            imax = max_indices[j];
        }
    }
    if constexpr (Quantize) {
        alignas(32) float min_values[8];
        _mm256_store_ps(min_values, vmin);
        for (float value : min_values) {
            min_logit = std::min(min_logit, value);
        }
    }
    bool has_nan = _mm256_movemask_ps(bad) != 0 || std::isnan(logits[0]);
    for (; i < n; ++i) {
        const float value = logits[i];
        has_nan = has_nan || std::isnan(value);
        if (value > max_logit) {
            max_logit = value;
            imax = i;
        }
        if constexpr (Quantize) {
            min_logit = std::min(min_logit, value);
        }
    }
    if (has_nan || !std::isfinite(max_logit)) {
        score_scalar<Quantize, Kld>(logits, base, n, q, out);
        return;
    }

    float scale = 0.0f;
    float inv_scale = 0.0f;
    if constexpr (Quantize) {
        min_logit = std::max(min_logit, max_logit - 16.0f);
        scale = (max_logit - min_logit) / 65535.0f;
        if (scale) {
            inv_scale = 1.0f / scale;
            if (!std::isfinite(inv_scale)) {
                score_scalar<Quantize, Kld>(logits, base, n, q, out);
                return;
            }
        }
        write_header(q, 0, scale);
    }

    float base_scale = 0.0f;
    float base_min = 0.0f;
    if constexpr (Kld) {
        base_scale = read_header(base, 0);
        base_min = read_header(base, 1);
        if (!std::isfinite(base_scale) || !std::isfinite(base_min) ||
            std::max(base_min, base_min + base_scale * 65535.0f) > 1.0f) {
            score_scalar<Quantize, Kld>(logits, base, n, q, out);
            return;
        }
    }

    const __m256 max_vec = _mm256_set1_ps(max_logit);
    const __m256 min_vec = _mm256_set1_ps(min_logit);
    const __m256 inv_vec = _mm256_set1_ps(inv_scale);
    const __m256 base_scale_vec = _mm256_set1_ps(base_scale);
    const __m256 base_min_vec = _mm256_set1_ps(base_min);
    __m256d sum_lo = _mm256_setzero_pd(), sum_hi = sum_lo;
    __m256d a_lo = sum_lo, a_hi = sum_lo, b_lo = sum_lo, b_hi = sum_lo;
    __m256 base_max_vec = _mm256_set1_ps(Kld ? base_scale * base[4] + base_min : 0.0f);
    __m256i base_indices = _mm256_setzero_si256();
    index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (i = 0; i <= n - 8; i += 8) {
        const __m256 x = _mm256_loadu_ps(logits + i);
        add_exp(x, max_vec, sum_lo, sum_hi);
        if constexpr (Quantize) {
            const __m256 values = _mm256_mul_ps(_mm256_sub_ps(x, min_vec), inv_vec);
            const __m256 valid = scale ? _mm256_cmp_ps(x, min_vec, _CMP_GT_OQ) : _mm256_setzero_ps();
            const __m256i rounded = _mm256_and_si256(_mm256_cvtps_epi32(values), _mm256_castps_si256(valid));
            const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q + i + 4), packed);
        }
        if constexpr (Kld) {
            const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i *>(base + i + 4));
            const __m256 decoded = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(words)),
                                                               base_scale_vec), base_min_vec);
            const __m256 bigger = _mm256_cmp_ps(decoded, base_max_vec, _CMP_GT_OQ);
            base_max_vec = _mm256_blendv_ps(base_max_vec, decoded, bigger);
            base_indices = _mm256_blendv_epi8(base_indices, index, _mm256_castps_si256(bigger));
            const __m256 valid = _mm256_cmp_ps(decoded, _mm256_set1_ps(-16.0f), _CMP_GT_OQ);
            const __m256 prob = _mm256_and_ps(exp_avx(decoded), valid);
            const __m256 contribution = _mm256_and_ps(_mm256_mul_ps(prob, _mm256_sub_ps(decoded, x)), valid);
            add_double(contribution, a_lo, a_hi);
            add_double(prob, b_lo, b_hi);
            index = _mm256_add_epi32(index, _mm256_set1_epi32(8));
        }
    }

    double sum = sum_double(sum_lo, sum_hi);
    double kld_a = sum_double(a_lo, a_hi);
    double kld_b = sum_double(b_lo, b_hi);
    int imax_base = -1;
    float base_max = 0.0f;
    if constexpr (Kld) {
        alignas(32) float values[8];
        alignas(32) int indices[8];
        _mm256_store_ps(values, base_max_vec);
        _mm256_store_si256(reinterpret_cast<__m256i *>(indices), base_indices);
        base_max = base_scale * base[4] + base_min;
        imax_base = 0;
        for (int j = 0; j < 8; ++j) {
            if (values[j] > base_max || (values[j] == base_max && indices[j] < imax_base)) {
                base_max = values[j];
                imax_base = indices[j];
            }
        }
    }
    for (; i < n; ++i) {
        sum += std::exp(static_cast<double>(logits[i]) - max_logit);
        if constexpr (Quantize) {
            q[i + 4] = scale && logits[i] > min_logit ? nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
        }
        if constexpr (Kld) {
            const float decoded = base_scale * base[i + 4] + base_min;
            if (decoded > base_max) {
                base_max = decoded;
                imax_base = i;
            }
            if (decoded > -16.0f) {
                const float prob = expf(decoded);
                kld_a += prob * (decoded - logits[i]);
                kld_b += prob;
            }
        }
    }
    if constexpr (Quantize) {
        const float log_sum_exp = std::log(sum);
        write_header(q, 1, min_logit - max_logit - log_sum_exp);
    }
    out = {max_logit, imax, sum, kld_a, kld_b, imax_base};
}

// not __builtin_cpu_supports: the ROCm clang on Windows links without the library that has its table
bool avx_available() {
    static const bool available = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid(1, &a, &b, &c, &d)) {
            return false;
        }
        const unsigned need = 1u << 12 | 1u << 27 | 1u << 28;  // FMA, OSXSAVE, AVX
        if ((c & need) != need) {
            return false;
        }
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        if ((lo & 6) != 6) {  // the system saves the wide registers
            return false;
        }
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & 1u << 5) != 0;
    }();
    return available;
}

#endif
} // namespace

void score_row_nll(const float * logits, int n_vocab, score_row & out) {
#if SCORE_ROWS_X86
    if (avx_available()) {
        score_avx<false, false>(logits, nullptr, n_vocab, nullptr, out);
        return;
    }
#endif
    score_scalar<false, false>(logits, nullptr, n_vocab, nullptr, out);
}

void score_row_quantize(const float * logits, int n_vocab, uint16_t * q, score_row & out) {
#if SCORE_ROWS_X86
    if (avx_available()) {
        score_avx<true, false>(logits, nullptr, n_vocab, q, out);
        return;
    }
#endif
    score_scalar<true, false>(logits, nullptr, n_vocab, q, out);
}

void score_row_kld(const float * logits, const uint16_t * base, int n_vocab, score_row & out) {
#if SCORE_ROWS_X86
    if (avx_available()) {
        score_avx<false, true>(logits, base, n_vocab, nullptr, out);
        return;
    }
#endif
    score_scalar<false, true>(logits, base, n_vocab, nullptr, out);
}

const char * score_rows_isa() {
#if SCORE_ROWS_X86
    if (avx_available()) {
        return "avx2";
    }
#endif
    return "scalar";
}
