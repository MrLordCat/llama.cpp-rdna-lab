// R215: the processor's half of kv-groups.cu, see kv-groups.h: k-means over the cells of a block, and the exact cells of the
// groups a query opens. Built without fast math; the instruction set is a function attribute, as in latent-moe-cpu.cpp.

#include "kv-groups.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

static ggml_kvg_signs kvg_signs_make() {
    ggml_kvg_signs s = {};
    std::mt19937 rng(7);
    for (int i = 0; i < GGML_KVG_D; i++) {
        if ((rng() & 1) == 0) {
            s.w[i / 32] |= 1u << (i % 32);
        }
    }
    return s;
}

ggml_kvg_signs ggml_kvg_signs_get() {
    static const ggml_kvg_signs s = kvg_signs_make();
    return s;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))

#include <immintrin.h>

#define KVG_TARGET __attribute__((target("avx2,fma,f16c")))
#define KVG_INLINE KVG_TARGET __attribute__((always_inline)) static inline

static constexpr int D  = GGML_KVG_D;
static constexpr int H  = GGML_KVG_H;
static constexpr int G  = GGML_KVG_G;
static constexpr int CH = 7;                       // pieces of the groups of a KV head
static constexpr int TH = GGML_KVG_T * GGML_KVG_H;  // lists of a request

static int64_t kvg_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- threads -------------------------------------------------------------------------------------------------------------------
// They spin while drafts are being written: a request comes every 1-3 ms, and to wake up a thread costs 0.1 ms
struct kvg_pool {
    using fn_t = void (*)(void * ctx, int i, int thread);

    static constexpr int64_t SPIN_US = 20000;

    std::vector<std::thread> threads;
    std::mutex               run_mutex;  // one job at a time
    std::mutex               mutex;
    std::condition_variable  cv;
    std::atomic<uint32_t>    gen{0};
    std::atomic<int>         next{0};
    std::atomic<int>         inside{0};
    std::atomic<int>         left{0};
    std::atomic<int>         asleep{0};
    std::atomic<int64_t>     last{0};
    std::atomic<bool>        stop{false};
    fn_t                     fn  = nullptr;
    void *                   ctx = nullptr;
    int                      n   = 0;

    void start(int n_threads) {
        for (int i = 1; i < n_threads; i++) {
            threads.emplace_back([this, i] { loop(i); });
        }
    }

    ~kvg_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    int size() const { return (int) threads.size() + 1; }

    void wake() {
        last = kvg_now_us();
        if (asleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }

    void work(int thread) {
        for (int i; (i = next.fetch_add(1)) < n;) {
            fn(ctx, i, thread);
        }
    }

    // every thread takes part in every job, so that none can still look at the job before
    void run(int n_tasks, fn_t f, void * c) {
        std::lock_guard<std::mutex> run_lock(run_mutex);
        fn  = f;
        ctx = c;
        n   = n_tasks;
        next = 0;
        left = (int) threads.size();
        gen.fetch_add(1);
        wake();
        work(0);
        while (left.load(std::memory_order_acquire) > 0) {
            _mm_pause();
        }
        last = kvg_now_us();
    }

    void loop(int thread) {
        uint32_t seen = 0;
        for (int spin = 0; !stop; spin++) {
            if (gen.load(std::memory_order_acquire) != seen) {
                seen++;
                work(thread);
                left.fetch_sub(1, std::memory_order_acq_rel);
                spin = 0;
                continue;
            }
            _mm_pause();
            if (spin % 256 == 255 && kvg_now_us() - last.load() > SPIN_US) {
                std::unique_lock<std::mutex> lock(mutex);
                asleep.fetch_add(1);
                cv.wait(lock, [&] { return stop || gen.load() != seen || kvg_now_us() - last.load() <= SPIN_US; });
                asleep.fetch_sub(1);
            }
        }
    }
};

// ---- numbers -------------------------------------------------------------------------------------------------------------------
// f8 e4m3 -> f32. Subnormals (below 2^-6) as 2^-6 * (1 + m / 8) - 2^-6: denormal floats on the way would cost 100 cycles each
KVG_INLINE __m256 kvg_f8(const uint8_t * p) {
    const __m256i x   = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) p));
    const __m256i m   = _mm256_and_si256(_mm256_slli_epi32(x, 20), _mm256_set1_epi32(0x07f00000));
    const __m256i s   = _mm256_and_si256(x, _mm256_set1_epi32((int) 0x80000000));
    const __m256i sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), m);
    const __m256  v   = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_add_epi32(m, _mm256_set1_epi32(120 << 23)), _mm256_slli_epi32(sub, 23)));
    return _mm256_or_ps(_mm256_sub_ps(v, _mm256_and_ps(_mm256_castsi256_ps(sub), _mm256_set1_ps(0x1p-6f))), _mm256_castsi256_ps(s));
}

KVG_INLINE __m256 kvg_exp(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(80)), _mm256_set1_ps(-80));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x));
    __m256 p = _mm256_set1_ps(1.0f / 120);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}

KVG_INLINE __m256 kvg_sum6(const __m256i * t) {
    const __m256i h0 = _mm256_hadd_epi32(_mm256_hadd_epi32(t[0], t[1]), _mm256_hadd_epi32(t[2], t[3]));
    const __m256i h1 = _mm256_hadd_epi32(_mm256_hadd_epi32(t[4], t[5]), _mm256_setzero_si256());
    return _mm256_cvtepi32_ps(_mm256_set_m128i(_mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1)),
                                               _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1))));
}

KVG_INLINE __m256 kvg_abs(__m256 x) { return _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff))); }

KVG_INLINE float kvg_max(__m256 x) {
    alignas(32) float f[8];
    _mm256_store_ps(f, x);
    return *std::max_element(f, f + 8);
}

KVG_TARGET static uint16_t kvg_f16(float x) {
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(x), 0), 0);
}

// ---- the exact cells -----------------------------------------------------------------------------------------------------------
// R224: in i8 with a scale for the K and one for the V of a group. The step is a quarter of the error that f8 itself has, and 16-bit
// integers do twice the products of f32 per instruction. A group lies in one piece: a line with the two scales, its K, its V
struct kvg_cells {
    int8_t *              data = nullptr;  // [KV head][group]
    std::vector<uint16_t> start;           // [KV head][group]: first cell, GGML_KVG_PER + 1 each
    std::vector<uint16_t> order;           // [KV head][cell by group]: which one it is in the block

    static constexpr size_t HEAD       = 64;
    static constexpr size_t HEAD_BYTES = (size_t) GGML_KVG_BLOCK * 2 * D + GGML_KVG_PER * HEAD;

    ~kvg_cells() { _mm_free(data); }

    int8_t * group(int h, int g, int & n) const {
        const uint16_t * st = &start[(size_t) h * (GGML_KVG_PER + 1) + g];
        n = st[1] - st[0];
        return data + h * HEAD_BYTES + (size_t) st[0] * 2 * D + g * HEAD;
    }
};

// the rows order[0 .. n) of a KV head to i8, returns the scale
KVG_TARGET static float kvg_rows_i8(const uint8_t * rows, const uint16_t * order, int n, int8_t * to) {
    __m256 m = _mm256_set1_ps(1e-30f);
    for (int i = 0; i < n; i++) {
        const uint8_t * p = rows + (size_t) order[i] * GGML_KVG_ROW;
        for (int d = 0; d < D; d += 8) {
            m = _mm256_max_ps(m, kvg_abs(kvg_f8(p + d)));
        }
    }
    const float  top = kvg_max(m);
    const __m256 inv = _mm256_set1_ps(127.0f / top);
    for (int i = 0; i < n; i++, to += D) {
        const uint8_t * p = rows + (size_t) order[i] * GGML_KVG_ROW;
        for (int d = 0; d < D; d += 16) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(kvg_f8(p + d), inv));
            const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(kvg_f8(p + d + 8), inv));
            const __m256i w = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
            _mm_storeu_si128((__m128i *) (to + d), _mm_packs_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
        }
    }
    return top / 127.0f;
}

// start and order are known. k, v: the KV head in the block
static void kvg_cells_fill(kvg_cells & C, int h, const uint8_t * k, const uint8_t * v) {
    const uint16_t * order = &C.order[(size_t) h * GGML_KVG_BLOCK];
    for (int g = 0; g < GGML_KVG_PER; g++) {
        int n;
        int8_t * p = C.group(h, g, n);
        ((float *) p)[0] = kvg_rows_i8(k, order, n, p + kvg_cells::HEAD);
        ((float *) p)[1] = kvg_rows_i8(v, order, n, p + kvg_cells::HEAD + (size_t) n * D);
        order += n;
    }
}

KVG_TARGET static float kvg_query_i16(const float * q, int16_t * to) {
    __m256 m = _mm256_set1_ps(1e-30f);
    for (int d = 0; d < D; d += 8) {
        m = _mm256_max_ps(m, kvg_abs(_mm256_loadu_ps(q + d)));
    }
    const float  top = kvg_max(m);
    const __m256 inv = _mm256_set1_ps(32767.0f / top);
    for (int d = 0; d < D; d += 16) {
        const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q + d), inv));
        const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q + d + 8), inv));
        _mm256_store_si256((__m256i *) (to + d), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8));
    }
    return top / 32767.0f;
}

struct alignas(64) kvg_acc {  // of a piece
    float  o[GGML_KVG_T][G * D];
    float  z[GGML_KVG_T][8];
    double cells;
};

// cells of one token whose V waits to be added
struct kvg_wait {
    static constexpr int N = 64;
    const int8_t *    v[N];
    alignas(32) float w[N][8];
    int               n = 0;
};

// o[6][D] += w * V. Two cells at a time, their V interleaved; the weights in 16 bits of the largest
KVG_TARGET static void kvg_values(kvg_wait & s, float * o) {
    if (s.n == 0) {
        return;
    }
    if (s.n % 2) {
        s.v[s.n] = s.v[s.n - 1];
        _mm256_store_ps(s.w[s.n++], _mm256_setzero_ps());
    }
    const int n = s.n;
    s.n = 0;
    __m256 top = _mm256_set1_ps(1e-30f);
    for (int c = 0; c < n; c++) {
        top = _mm256_max_ps(top, _mm256_load_ps(s.w[c]));
    }
    const __m256 mul = _mm256_div_ps(_mm256_set1_ps(32767.0f), top);
    alignas(32) float unit[8];
    _mm256_store_ps(unit, _mm256_div_ps(top, _mm256_set1_ps(32767.0f)));
    alignas(32) int32_t w[kvg_wait::N / 2][8];
    for (int c = 0; c < n; c += 2) {
        const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(s.w[c]), mul));
        const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(s.w[c + 1]), mul));
        _mm256_store_si256((__m256i *) w[c / 2], _mm256_or_si256(a, _mm256_slli_epi32(b, 16)));
    }
    for (int d = 0; d < D; d += 16) {
        __m256i a[12];
#pragma unroll
        for (int g = 0; g < 12; g++) {
            a[g] = _mm256_setzero_si256();
        }
        for (int c = 0; c < n; c += 2) {
            const __m256i x  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (s.v[c] + d)));
            const __m256i y  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (s.v[c + 1] + d)));
            const __m256i lo = _mm256_unpacklo_epi16(x, y), hi = _mm256_unpackhi_epi16(x, y);
#pragma unroll
            for (int g = 0; g < 6; g++) {
                const __m256i u = _mm256_set1_epi32(w[c / 2][g]);
                a[g]     = _mm256_add_epi32(a[g], _mm256_madd_epi16(lo, u));
                a[g + 6] = _mm256_add_epi32(a[g + 6], _mm256_madd_epi16(hi, u));
            }
        }
#pragma unroll
        for (int g = 0; g < 6; g++) {
            const __m256  f = _mm256_set1_ps(unit[g]);
            const __m256i x = _mm256_permute2x128_si256(a[g], a[g + 6], 0x20), y = _mm256_permute2x128_si256(a[g], a[g + 6], 0x31);
            float * to = o + g * D + d;
            _mm256_store_ps(to,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(x), f, _mm256_load_ps(to)));
            _mm256_store_ps(to + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(y), f, _mm256_load_ps(to + 8)));
        }
    }
}

struct kvg_request {
    int                              n_tok = 0;
    const std::unique_ptr<kvg_cells> * blocks = nullptr;  // of the layer
    const int16_t *                  q   = nullptr;  // [token][query head][D]
    const float *                    qs  = nullptr;  // [token][query head]: scale of q
    const float *                    ref = nullptr;  // the same: taken off the scores
};

// the groups [from, to) of a KV head: the lower 24 bits are block * GGML_KVG_PER + group, above them a bit per token that opens it
KVG_TARGET static void kvg_piece(const kvg_request & r, int h, const uint32_t * list, int from, int to, kvg_acc & A) {
    constexpr int AHEAD = 8192;  // bytes
    kvg_wait wait[GGML_KVG_T];
    __m256   z[GGML_KVG_T], ref[GGML_KVG_T], qs[GGML_KVG_T];
    for (int t = 0; t < r.n_tok; t++) {
        z[t]   = _mm256_setzero_ps();
        ref[t] = _mm256_loadu_ps(r.ref + (t * H + h) * G);
        qs[t]  = _mm256_loadu_ps(r.qs + (t * H + h) * G);
    }
    int next = from, ahead = 0;
    for (int j = from; j < to; j++) {
        while (next < to && ahead < AHEAD) {
            const uint32_t x = list[next++] & 0xffffff;
            int n;
            const char * p = (const char *) r.blocks[x / GGML_KVG_PER]->group(h, x % GGML_KVG_PER, n);
            const int bytes = n * 2 * D + (int) kvg_cells::HEAD;
            for (int i = 0; i < bytes; i += 64) {
                _mm_prefetch(p + i, _MM_HINT_T0);
            }
            ahead += bytes;
        }
        const uint32_t x = list[j] & 0xffffff;
        int n;
        const int8_t * p  = r.blocks[x / GGML_KVG_PER]->group(h, x % GGML_KVG_PER, n);
        const __m256   ks = _mm256_set1_ps(((const float *) p)[0]);
        const __m256   vs = _mm256_set1_ps(((const float *) p)[1]);
        const int8_t * k  = p + kvg_cells::HEAD;
        const int8_t * v  = k + (size_t) n * D;
        ahead   -= n * 2 * D + (int) kvg_cells::HEAD;
        A.cells += n * __builtin_popcount(list[j] >> 24);
        for (int c = 0; c < n; c += 2) {
            const int8_t * ka = k + (size_t) c * D;
            const int8_t * kb = c + 1 < n ? ka + D : ka;
            for (uint32_t m = list[j] >> 24; m != 0; m &= m - 1) {
                const int       t = __builtin_ctz(m);
                const int16_t * q = r.q + (size_t) (t * H + h) * G * D;
                __m256i a[12];
#pragma unroll
                for (int g = 0; g < 12; g++) {
                    a[g] = _mm256_setzero_si256();
                }
                for (int d = 0; d < D; d += 16) {
                    const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (ka + d)));
                    const __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (kb + d)));
#pragma unroll
                    for (int g = 0; g < 6; g++) {
                        const __m256i y = _mm256_load_si256((const __m256i *) (q + g * D + d));
                        a[g]     = _mm256_add_epi32(a[g], _mm256_madd_epi16(va, y));
                        a[g + 6] = _mm256_add_epi32(a[g + 6], _mm256_madd_epi16(vb, y));
                    }
                }
                for (int i = 0; i < 2 && c + i < n; i++) {
                    const __m256 e = kvg_exp(_mm256_sub_ps(_mm256_mul_ps(kvg_sum6(a + i * 6), _mm256_mul_ps(qs[t], ks)), ref[t]));
                    z[t] = _mm256_add_ps(z[t], e);
                    kvg_wait & s = wait[t];
                    s.v[s.n] = v + (size_t) (c + i) * D;
                    _mm256_store_ps(s.w[s.n], _mm256_mul_ps(e, vs));
                    if (++s.n == kvg_wait::N) {
                        kvg_values(s, A.o[t]);
                    }
                }
            }
        }
    }
    for (int t = 0; t < r.n_tok; t++) {
        kvg_values(wait[t], A.o[t]);
        _mm256_store_ps(A.z[t], z[t]);
    }
}

KVG_TARGET static void kvg_add(float * a, const float * b, int n) {
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
}

// ---- groups --------------------------------------------------------------------------------------------------------------------
// C[M][16] += A[M][kc] * B[kc][16]
template <int M> KVG_TARGET static void kvg_kern(const float * A, const float * B, int kc, float * C) {
    __m256 c[M][2];
    for (int i = 0; i < M; i++) {
        c[i][0] = _mm256_loadu_ps(C + i * 16);
        c[i][1] = _mm256_loadu_ps(C + i * 16 + 8);
    }
    for (int p = 0; p < kc; p++) {
        const __m256 b0 = _mm256_loadu_ps(B + p * 16), b1 = _mm256_loadu_ps(B + p * 16 + 8);
#pragma unroll
        for (int i = 0; i < M; i++) {
            const __m256 a = _mm256_broadcast_ss(A + i * D + p);
            c[i][0] = _mm256_fmadd_ps(a, b0, c[i][0]);
            c[i][1] = _mm256_fmadd_ps(a, b1, c[i][1]);
        }
    }
    for (int i = 0; i < M; i++) {
        _mm256_storeu_ps(C + i * 16, c[i][0]);
        _mm256_storeu_ps(C + i * 16 + 8, c[i][1]);
    }
}

static void kvg_hadamard(float * x) {
    for (int h = 1; h < D; h *= 2) {
        for (int i = 0; i < D; i += 2 * h) {
            for (int j = i; j < i + h; j++) {
                const float a = x[j], b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < D; i++) {
        x[i] *= 1.0f / 16;
    }
}

// codes of 2 bits of the rotated vector; the scale keeps <x, codes> = |x|^2, so scores have no bias
static float kvg_quantize(const float * x, uint8_t * code) {
    const ggml_kvg_signs s = ggml_kvg_signs_get();
    float  r[D];
    double nn = 0;
    for (int i = 0; i < D; i++) {
        r[i] = (s.w[i / 32] >> (i % 32)) & 1 ? -x[i] : x[i];
        nn += (double) x[i] * x[i];
    }
    kvg_hadamard(r);
    const float step = 0.9957f * (float) std::sqrt(nn / D);
    double rc = 0;
    for (int i = 0; i < D; i++) {
        float q = step > 0 ? std::floor(r[i] / step) + 0.5f : 0.5f;
        q = std::max(-1.5f, std::min(1.5f, q));
        code[i] = (uint8_t) (q + 1.5f);
        rc += r[i] * q;
    }
    return rc > 0 ? (float) (nn / rc) : 0.0f;
}

// all that is needed to make the groups of a block again, 5 MiB
struct kvg_recipe {
    std::vector<ggml_kvg_block> out;           // [layer]
    std::vector<uint16_t>       start, order;  // [layer][as in kvg_cells]
    uint64_t                    used = 0;
};

struct kvg_build_job {
    ggml_kvg_cpu *     c;
    int                b;
    const kvg_recipe * from;
};

struct ggml_kvg_cpu {
    int            n_layers = 0;
    int            n_blocks = 0;
    ggml_kvg_box * box      = nullptr;
    std::vector<const uint8_t *> k, v;  // [layer]
    ggml_kvg_block *             out = nullptr;  // [layer][block]
    std::vector<std::unique_ptr<kvg_cells>> cells;  // [layer][block]

    // the open request
    kvg_request           req;
    int                   layer = 0;
    int16_t *             q     = nullptr;
    float                 qs[TH * G + 8]  = {};
    float                 ref[TH * G + 8] = {};
    std::vector<uint32_t> list[H];  // see kvg_piece
    std::vector<uint8_t>  who;      // [block * GGML_KVG_PER + group]: tokens that open it, zero between requests
    std::vector<uint64_t> bits;     // the same groups, a bit each
    kvg_acc *             acc = nullptr;  // [KV head][piece]
    std::atomic<int>      pieces[H] = {};  // that are not done

    // The groups that a layer opened in the last two passes are half of what it opens in the next one. They are read into the L3 cache
    // while the card is on its way to that layer, 1.8 ms
    std::vector<std::vector<uint32_t>> past;  // [layer][2][KV head]
    std::vector<uint8_t>               past_at;  // [layer]: the older one

    std::mutex         st_mutex;
    ggml_kvg_cpu_stats st;

    kvg_pool          pool;
    std::atomic<bool> stop{false};
    std::thread       leader;

    // the groups
    std::mutex              mk_mutex;
    std::condition_variable mk_cv, mk_done;
    int                     mk_want = 0;      // blocks with final cells
    int                     mk_made = 0;
    int                     mk_now  = -1;     // the block being made
    int                     mk_wait = 0;      // callers that wait
    int                     mk_fast = 0;      // blocks to make with the threads of the requests
    bool                    mk_bad  = false;  // its cells have changed meanwhile
    bool                    mk_full = false;  // no memory
    kvg_pool                mk_pool;
    std::thread             maker;
    std::unordered_map<uint64_t, std::shared_ptr<kvg_recipe>> recipes;  // by a hash of some of the cells
    uint64_t                recipe_clock = 0;

    // a wrong match would only cost a draft some quality
    uint64_t block_hash(int b) const {
        uint64_t x = 14695981039346656037ull;
        for (int l = 0; l < n_layers; l++) {
            for (int i = 0; i < GGML_KVG_BLOCK; i += 128) {
                const uint8_t * p = k[l] + ((size_t) b * GGML_KVG_BLOCK + i) * GGML_KVG_ROW;
                for (int d = 0; d < GGML_KVG_ROW; d += 8) {
                    uint64_t w;
                    memcpy(&w, p + d, 8);
                    x = (x ^ w) * 1099511628211ull;
                    x ^= x >> 29;
                }
            }
        }
        return x;
    }

    std::shared_ptr<kvg_recipe> recipe_take(int b) const {
        auto r = std::make_shared<kvg_recipe>();
        for (int l = 0; l < n_layers; l++) {
            const kvg_cells & C = *cells[(size_t) l * n_blocks + b];
            r->out.push_back(out[(size_t) l * n_blocks + b]);
            r->start.insert(r->start.end(), C.start.begin(), C.start.end());
            r->order.insert(r->order.end(), C.order.begin(), C.order.end());
        }
        return r;
    }

    // mk_mutex is held
    void recipe_keep(uint64_t hash, std::shared_ptr<kvg_recipe> r) {
        r->used = ++recipe_clock;
        recipes[hash] = std::move(r);
        while (recipes.size() > (size_t) std::max(64, 4 * n_blocks)) {
            recipes.erase(std::min_element(recipes.begin(), recipes.end(), [](const auto & a, const auto & b) { return a.second->used < b.second->used; }));
        }
    }

    static void rebuild(void * ctx, int job, int /*thread*/) {
        const auto & J = *(const kvg_build_job *) ctx;
        const int    l = job / H, h = job % H;
        constexpr int B = GGML_KVG_BLOCK, S = GGML_KVG_PER + 1;
        const uint8_t * K = J.c->k[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
        const uint8_t * V = J.c->v[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
        kvg_cells &     C = *J.c->cells[(size_t) l * J.c->n_blocks + J.b];
        const uint16_t * order = J.from->order.data() + ((size_t) l * H + h) * B;
        memcpy(&C.order[(size_t) h * B], order, sizeof(uint16_t) * B);
        memcpy(&C.start[(size_t) h * S], J.from->start.data() + ((size_t) l * H + h) * S, sizeof(uint16_t) * S);
        kvg_cells_fill(C, h, K, V);
        if (h == 0) {
            J.c->out[(size_t) l * J.c->n_blocks + J.b] = J.from->out[l];
        }
    }

    static void piece(void * ctx, int i, int /*thread*/) {
        auto * c  = (ggml_kvg_cpu *) ctx;
        const int h = i / CH, k = i % CH, T = c->req.n_tok;
        const int n = (int) c->list[h].size();
        kvg_acc & a = c->acc[i];
        memset(a.o, 0, sizeof(a.o[0]) * T);
        a.cells = 0;
        kvg_piece(c->req, h, c->list[h].data(), (int) ((int64_t) n * k / CH), (int) ((int64_t) n * (k + 1) / CH), a);
        if (c->pieces[h].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // always in the same order, whoever is the last: the same request gives the same answer
            kvg_acc & sum = c->acc[h * CH];
            for (int t = 0; t < T; t++) {
                for (int j = 1; j < CH; j++) {
                    kvg_add(sum.o[t], c->acc[h * CH + j].o[t], G * D);
                    kvg_add(sum.z[t], c->acc[h * CH + j].z[t], 8);
                }
                memcpy(c->box->out + (size_t) (t * H + h) * G * D, sum.o[t], sizeof(sum.o[t]));
                memcpy(c->box->z + (t * H + h) * G, sum.z[t], sizeof(float) * G);
            }
        }
    }

    // The maker may be at work on these blocks again: whatever it has written by now, a group lies inside of its block. Loads, because
    // prefetch instructions brought nothing here
    static void ahead(void * ctx, int i, int /*thread*/) {
        auto * c = (ggml_kvg_cpu *) ctx;
        const int h = i / CH, k = i % CH;
        const auto * blocks = &c->cells[(size_t) c->layer * c->n_blocks];
        for (int a = 0; a < 2; a++) {
            const auto & x = c->past[((size_t) c->layer * 2 + a) * H + h];
            for (size_t j = x.size() * k / CH; j < x.size() * (k + 1) / CH; j++) {
                const uint32_t g = x[j] & 0xffffff;
                int n;
                const char * p = (const char *) blocks[g / GGML_KVG_PER]->group(h, g % GGML_KVG_PER, n);
                for (int b = 0; b < n * 2 * D + (int) kvg_cells::HEAD; b += 64) {
                    (void) *(const volatile char *) (p + b);
                }
            }
        }
    }

    // the card appends to its lists in no particular order; here they are in the order of the groups
    void read_lists(int h, int T) {
        list[h].clear();
        for (int t = 0; t < T; t++) {
            const int32_t * x = box->list + (size_t) (t * H + h) * GGML_KVG_LIST;
            for (int i = 0, n = std::min(box->count[t * H + h], GGML_KVG_LIST); i < n; i++) {
                who[x[i]] |= (uint8_t) (1 << t);
                bits[x[i] / 64] |= 1ull << (x[i] % 64);
            }
        }
        for (size_t w = 0; w < bits.size(); w++) {
            for (uint64_t x = bits[w]; x != 0; x &= x - 1) {
                const uint32_t g = (uint32_t) (w * 64 + __builtin_ctzll(x));
                list[h].push_back(g | (uint32_t) who[g] << 24);
                who[g] = 0;
            }
            bits[w] = 0;
        }
    }

    void serve(uint32_t ticket) {
        const int64_t t0 = kvg_now_us();
        const int T  = std::max(1, std::min(GGML_KVG_T, box->n_tok));
        const int nq = T * GGML_KVG_QH;
        layer = box->layer;
        for (int i = 0; i < nq; i++) {
            qs[i] = kvg_query_i16(box->q + (size_t) i * D, q + (size_t) i * D);
        }
        memcpy(ref, box->ref, sizeof(float) * nq);
        for (int h = 0; h < H; h++) {
            read_lists(h, T);
            pieces[h] = CH;
        }
        req.n_tok  = T;
        req.blocks = &cells[(size_t) layer * n_blocks];
        req.q      = q;
        req.qs     = qs;
        req.ref    = ref;
        pool.run(H * CH, piece, this);
        __atomic_store_n(&box->done, ticket, __ATOMIC_RELEASE);
        {
            std::lock_guard<std::mutex> lock(st_mutex);
            st.n++;
            st.us += (double) (kvg_now_us() - t0);
            for (int i = 0; i < H * CH; i++) {
                st.cells += acc[i].cells;
            }
        }
        for (int h = 0; h < H; h++) {
            std::swap(past[((size_t) layer * 2 + past_at[layer]) * H + h], list[h]);
        }
        past_at[layer] ^= 1;
        layer = (layer + 1) % n_layers;
        pool.run(H * CH, ahead, this);
    }

    void lead() {
        uint32_t served = 0;
        for (int spin = 0; !stop; spin++) {
            const uint32_t ticket = __atomic_load_n(&box->post, __ATOMIC_ACQUIRE);
            if (ticket != served) {
                serve(ticket);
                served = ticket;
                spin   = 0;
                continue;
            }
            _mm_pause();
            if (spin % 256 == 255 && kvg_now_us() - pool.last.load() > kvg_pool::SPIN_US) {
                std::unique_lock<std::mutex> lock(pool.mutex);
                pool.asleep.fetch_add(1);
                // a graph is announced before its launch, so there is no ticket to miss here; the time limit is a safeguard
                pool.cv.wait_for(lock, std::chrono::milliseconds(20), [&] { return stop || kvg_now_us() - pool.last.load() <= kvg_pool::SPIN_US; });
                pool.asleep.fetch_sub(1);
            }
        }
    }

    KVG_TARGET static void build(void * ctx, int job, int /*thread*/) {
        const auto & J  = *(const kvg_build_job *) ctx;
        const int    l  = job / H, h = job % H;
        constexpr int B = GGML_KVG_BLOCK, per = GGML_KVG_PER;
        const uint8_t * K = J.c->k[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
        const uint8_t * V = J.c->v[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
        kvg_cells &     C = *J.c->cells[(size_t) l * J.c->n_blocks + J.b];

        static thread_local std::vector<float> x, c, cp;
        x.resize((size_t) B * D);
        c.resize((size_t) per * D);
        cp.resize((size_t) per * D);
        for (int i = 0; i < B; i++) {
            for (int d = 0; d < D; d += 8) {
                _mm256_storeu_ps(&x[(size_t) i * D + d], kvg_f8(K + (size_t) i * GGML_KVG_ROW + d));
            }
        }

        // two rounds of k-means from evenly spread cells; the third assignment stays
        std::vector<int>   a(B, 0), cnt(per);
        std::vector<float> best(B), nn(per);
        std::mt19937       rng((uint32_t) (job * 4096 + J.b + 1));
        for (int j = 0; j < per; j++) {
            memcpy(&c[(size_t) j * D], &x[(size_t) (((int64_t) j * B + (int64_t) (rng() % (B / per))) / per) * D], D * sizeof(float));
        }
        constexpr int ROUNDS = 2;
        for (int it = 0;; it++) {
            for (int j = 0; j < per; j++) {
                float q = 0;
                for (int d = 0; d < D; d++) {
                    const float y = c[(size_t) j * D + d];
                    q += y * y;
                    cp[((size_t) (j / 16) * D + d) * 16 + j % 16] = y;
                }
                nn[j] = 0.5f * q;
            }
            std::fill(best.begin(), best.end(), -1e30f);
            for (int i = 0; i < B; i += 6) {
                const int m = std::min(6, B - i);
                for (int p = 0; p < per / 16; p++) {
                    alignas(32) float s[6 * 16] = {};
                    const float * bp = &cp[(size_t) p * D * 16];
                    if (m == 6) {
                        kvg_kern<6>(&x[(size_t) i * D], bp, D, s);
                    } else {
                        for (int u = 0; u < m; u++) {
                            kvg_kern<1>(&x[(size_t) (i + u) * D], bp, D, s + u * 16);
                        }
                    }
                    for (int u = 0; u < m; u++) {
                        for (int j = 0; j < 16; j++) {
                            const float y = s[u * 16 + j] - nn[p * 16 + j];
                            if (y > best[i + u]) {
                                best[i + u] = y;
                                a[i + u]    = p * 16 + j;
                            }
                        }
                    }
                }
            }
            if (it == ROUNDS) {
                break;
            }
            std::fill(c.begin(), c.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int i = 0; i < B; i++) {
                cnt[a[i]]++;
                kvg_add(&c[(size_t) a[i] * D], &x[(size_t) i * D], D);
            }
            for (int j = 0; j < per; j++) {
                if (cnt[j] == 0) {
                    memcpy(&c[(size_t) j * D], &x[(size_t) (rng() % B) * D], D * sizeof(float));
                    continue;
                }
                for (int d = 0; d < D; d++) {
                    c[(size_t) j * D + d] /= cnt[j];
                }
            }
        }

        // means, spread, the cells by group
        std::vector<float> & mu = c;
        std::vector<float> & vm = cp;
        std::vector<float>   r2(per, 0.0f);
        std::fill(mu.begin(), mu.end(), 0.0f);
        std::fill(vm.begin(), vm.end(), 0.0f);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < B; i++) {
            float * m = &vm[(size_t) a[i] * D];
            cnt[a[i]]++;
            kvg_add(&mu[(size_t) a[i] * D], &x[(size_t) i * D], D);
            for (int d = 0; d < D; d += 8) {
                _mm256_storeu_ps(m + d, _mm256_add_ps(_mm256_loadu_ps(m + d), kvg_f8(V + (size_t) i * GGML_KVG_ROW + d)));
            }
        }
        for (int j = 0; j < per; j++) {
            for (int d = 0; cnt[j] > 0 && d < D; d++) {
                mu[(size_t) j * D + d] /= cnt[j];
                vm[(size_t) j * D + d] /= cnt[j];
            }
        }
        for (int i = 0; i < B; i++) {
            const float * m = &mu[(size_t) a[i] * D];
            float q = 0;
            for (int d = 0; d < D; d++) {
                const float y = x[(size_t) i * D + d] - m[d];
                q += y * y;
            }
            r2[a[i]] += q;
        }
        uint16_t * st = &C.start[(size_t) h * (per + 1)];
        std::vector<int> at(per);
        int n = 0;
        for (int j = 0; j < per; j++) {
            st[j] = (uint16_t) n;
            at[j] = n;
            n += cnt[j];
        }
        st[per] = (uint16_t) n;
        for (int i = 0; i < B; i++) {
            C.order[(size_t) h * B + at[a[i]]++] = (uint16_t) i;
        }
        kvg_cells_fill(C, h, K, V);

        ggml_kvg_block & o = J.c->out[(size_t) l * J.c->n_blocks + J.b];
        memset(o.kc[h], 0, sizeof(o.kc[h]));
        memset(o.vc[h], 0, sizeof(o.vc[h]));
        for (int j = 0; j < per; j++) {
            ggml_kvg_param & p = o.par[h][j];
            if (cnt[j] == 0) {
                p = { 0, 0, 0, kvg_f16(GGML_KVG_NONE) };
                continue;
            }
            uint8_t ck[D], cv[D];
            p.ks = kvg_f16(kvg_quantize(&mu[(size_t) j * D], ck));
            p.vs = kvg_f16(kvg_quantize(&vm[(size_t) j * D], cv));
            p.r2 = kvg_f16(std::min(65504.0f, r2[j] / cnt[j]));
            p.ln = kvg_f16(std::log((float) cnt[j]));
            for (int d = 0; d < D; d++) {
                o.kc[h][(j / 64) * 1024 + (d / 16) * 64 + j % 64] |= (uint32_t) ck[d] << (2 * (d % 16));
                o.vc[h][(j / 16) * D + d]                         |= (uint32_t) cv[d] << (2 * (j % 16));
            }
        }
    }
};

static bool kvg_make_block(ggml_kvg_cpu * c, int b, kvg_pool & pool, const kvg_recipe * from) {
    for (int l = 0; l < c->n_layers; l++) {
        auto & p = c->cells[(size_t) l * c->n_blocks + b];
        if (!p) {
            auto n = std::make_unique<kvg_cells>();
            n->data = (int8_t *) _mm_malloc(H * kvg_cells::HEAD_BYTES, 4096);
            if (n->data == nullptr) {
                return false;
            }
            n->start.resize((size_t) H * (GGML_KVG_PER + 1));
            n->order.resize((size_t) H * GGML_KVG_BLOCK);
            p = std::move(n);
        }
    }
    kvg_build_job job = { c, b, from };
    pool.run(c->n_layers * H, from ? ggml_kvg_cpu::rebuild : ggml_kvg_cpu::build, &job);
    return true;
}

static void kvg_make(ggml_kvg_cpu * c) {
    std::unique_lock<std::mutex> lock(c->mk_mutex);
    while (true) {
        c->mk_cv.wait(lock, [&] { return c->stop || (c->mk_made < c->mk_want && !c->mk_full); });
        if (c->stop) {
            return;
        }
        const int b = c->mk_now = c->mk_made;
        kvg_pool & pool = c->mk_wait > 0 || b < c->mk_fast ? c->pool : c->mk_pool;
        c->mk_bad = false;
        lock.unlock();
        const uint64_t hash = c->block_hash(b);
        lock.lock();
        const auto it = c->recipes.find(hash);
        std::shared_ptr<kvg_recipe> known = it != c->recipes.end() ? it->second : nullptr;
        lock.unlock();
        const bool ok = kvg_make_block(c, b, pool, known.get());
        if (ok && !known) {
            known = c->recipe_take(b);
        }
        lock.lock();
        c->mk_now = -1;
        if (!ok) {
            c->mk_full = true;
        } else if (!c->mk_bad) {
            c->mk_made = b + 1;
            c->recipe_keep(hash, std::move(known));
        }
        c->mk_done.notify_all();
    }
}

ggml_kvg_cpu * ggml_kvg_cpu_new(int n_layers, int n_blocks, const uint8_t * const * k, const uint8_t * const * v, ggml_kvg_block * out,
        ggml_kvg_box * box, int n_threads, int n_makers) {
    auto * c = new ggml_kvg_cpu;
    c->n_layers = n_layers;
    c->n_blocks = n_blocks;
    c->k.assign(k, k + n_layers);
    c->v.assign(v, v + n_layers);
    c->out      = out;
    c->box      = box;
    c->cells.resize((size_t) n_layers * n_blocks);
    c->q = (int16_t *) _mm_malloc(sizeof(int16_t) * TH * G * D, 64);
    c->past.resize((size_t) n_layers * 2 * H);
    c->past_at.resize(n_layers);
    c->pool.last = kvg_now_us();
    c->pool.start(std::max(1, n_threads));
    c->acc = (kvg_acc *) _mm_malloc(sizeof(kvg_acc) * H * CH, 64);
    c->who.resize((size_t) n_blocks * GGML_KVG_PER);
    c->bits.resize(((size_t) n_blocks * GGML_KVG_PER + 63) / 64);
    c->mk_pool.start(std::max(1, n_makers));
    c->leader = std::thread([c] { c->lead(); });
    c->maker  = std::thread([c] { kvg_make(c); });
    return c;
}

void ggml_kvg_cpu_free(ggml_kvg_cpu * c) {
    {
        std::lock_guard<std::mutex> lock(c->pool.mutex);
        std::lock_guard<std::mutex> mk_lock(c->mk_mutex);
        c->stop = true;
    }
    c->pool.cv.notify_all();
    c->mk_cv.notify_all();
    c->leader.join();
    c->maker.join();
    _mm_free(c->q);
    _mm_free(c->acc);
    delete c;
}

int ggml_kvg_cpu_make(ggml_kvg_cpu * c, int n, bool wait) {
    std::unique_lock<std::mutex> lock(c->mk_mutex);
    n = std::min(n, c->n_blocks);
    if (n > c->mk_want) {
        c->mk_want = n;
        c->mk_cv.notify_all();
    }
    if (wait) {
        c->mk_wait++;
        c->mk_done.wait(lock, [&] { return c->mk_made >= n || c->mk_full; });
        c->mk_wait--;
    }
    return c->mk_made;
}

void ggml_kvg_cpu_drop(ggml_kvg_cpu * c, int n) {
    std::lock_guard<std::mutex> lock(c->mk_mutex);
    c->mk_want = std::min(c->mk_want, n);
    c->mk_made = std::min(c->mk_made, n);
    c->mk_fast = 0;
    if (c->mk_now >= n) {
        c->mk_bad = true;
    }
}

void ggml_kvg_cpu_hurry(ggml_kvg_cpu * c) {
    std::lock_guard<std::mutex> lock(c->mk_mutex);
    c->mk_fast = c->mk_want;
}

int ggml_kvg_cpu_unknown(ggml_kvg_cpu * c, int from, int to) {
    int n = 0;
    for (int b = std::max(0, from); b < std::min(to, c->n_blocks); b++) {
        const uint64_t hash = c->block_hash(b);
        std::lock_guard<std::mutex> lock(c->mk_mutex);
        n += c->recipes.count(hash) == 0;
    }
    return n;
}

void ggml_kvg_cpu_wake(ggml_kvg_cpu * c) { c->pool.wake(); }

ggml_kvg_cpu_stats ggml_kvg_cpu_stats_get(ggml_kvg_cpu * c) {
    std::lock_guard<std::mutex> lock(c->st_mutex);
    const ggml_kvg_cpu_stats r = c->st;
    c->st = {};
    return r;
}

#else

ggml_kvg_cpu * ggml_kvg_cpu_new(int, int, const uint8_t * const *, const uint8_t * const *, ggml_kvg_block *, ggml_kvg_box *, int, int) { return nullptr; }
void ggml_kvg_cpu_free(ggml_kvg_cpu *) {}
int  ggml_kvg_cpu_make(ggml_kvg_cpu *, int, bool) { return 0; }
void ggml_kvg_cpu_drop(ggml_kvg_cpu *, int) {}
void ggml_kvg_cpu_hurry(ggml_kvg_cpu *) {}
int  ggml_kvg_cpu_unknown(ggml_kvg_cpu *, int, int) { return 0; }
void ggml_kvg_cpu_wake(ggml_kvg_cpu *) {}
ggml_kvg_cpu_stats ggml_kvg_cpu_stats_get(ggml_kvg_cpu *) { return {}; }

#endif
