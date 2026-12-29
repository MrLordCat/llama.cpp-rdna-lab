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
static constexpr int CH = 8;                       // pieces of a list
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

KVG_INLINE __m256 kvg_sum6(const __m256 * t) {
    const __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(t[0], t[1]), _mm256_hadd_ps(t[2], t[3]));
    const __m256 h1 = _mm256_hadd_ps(_mm256_hadd_ps(t[4], t[5]), _mm256_setzero_ps());
    return _mm256_set_m128(_mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1)),
                           _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1)));
}

KVG_TARGET static uint16_t kvg_f16(float x) {
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(x), 0), 0);
}

// ---- the exact cells -----------------------------------------------------------------------------------------------------------
struct kvg_cells {
    uint8_t *             data = nullptr;  // [KV head][cell by group][K, V]
    std::vector<uint16_t> start;           // [KV head][group]: first cell, GGML_KVG_PER + 1 each

    ~kvg_cells() { _mm_free(data); }
};

struct alignas(64) kvg_acc {
    float  o[TH * G * D];
    float  z[TH * 8];
    double cells;
};

// up to 4 cells, the 6 query heads of a KV head. q[6][D], o[6][D], ref: taken off the scores
KVG_TARGET static void kvg_four(const uint8_t * const * cell, int nc, const float * q, __m256 ref, float * o, __m256 & z) {
    alignas(32) __m256 w[4][6];
    for (int c = 0; c < nc; c += 2) {
        const uint8_t * a = cell[c];
        const uint8_t * b = cell[std::min(c + 1, nc - 1)];
        __m256 t[12];
        for (int u = 0; u < 12; u++) {
            t[u] = _mm256_setzero_ps();
        }
        for (int d = 0; d < D; d += 8) {
            const __m256 va = kvg_f8(a + d), vb = kvg_f8(b + d);
#pragma unroll
            for (int u = 0; u < 6; u++) {
                const __m256 y = _mm256_load_ps(q + u * D + d);
                t[u]     = _mm256_fmadd_ps(va, y, t[u]);
                t[u + 6] = _mm256_fmadd_ps(vb, y, t[u + 6]);
            }
        }
        for (int k = 0; k < 2 && c + k < nc; k++) {
            const __m256 e = kvg_exp(_mm256_sub_ps(kvg_sum6(t + k * 6), ref));
            z = _mm256_add_ps(z, e);
            alignas(32) float f[8];
            _mm256_store_ps(f, e);
            for (int u = 0; u < 6; u++) {
                w[c + k][u] = _mm256_set1_ps(f[u]);
            }
        }
    }
    if (nc == 4) {
        for (int d = 0; d < D; d += 8) {
            const __m256 v0 = kvg_f8(cell[0] + D + d), v1 = kvg_f8(cell[1] + D + d), v2 = kvg_f8(cell[2] + D + d), v3 = kvg_f8(cell[3] + D + d);
#pragma unroll
            for (int u = 0; u < 6; u++) {
                __m256 y = _mm256_load_ps(o + u * D + d);
                y = _mm256_fmadd_ps(v0, w[0][u], y);
                y = _mm256_fmadd_ps(v1, w[1][u], y);
                y = _mm256_fmadd_ps(v2, w[2][u], y);
                y = _mm256_fmadd_ps(v3, w[3][u], y);
                _mm256_store_ps(o + u * D + d, y);
            }
        }
        return;
    }
    for (int c = 0; c < nc; c++) {
        for (int d = 0; d < D; d += 8) {
            const __m256 v = kvg_f8(cell[c] + D + d);
            for (int u = 0; u < 6; u++) {
                _mm256_store_ps(o + u * D + d, _mm256_fmadd_ps(v, w[c][u], _mm256_load_ps(o + u * D + d)));
            }
        }
    }
}

// part k of list th of a request; blocks: those of the layer
KVG_TARGET static void kvg_piece(const std::unique_ptr<kvg_cells> * blocks, const int32_t * list, int n, int th, int k, const float * q_all,
        const float * ref_all, kvg_acc & A) {
    const int     h    = th % H;
    const int     from = (int) ((int64_t) n * k / CH);
    const int     to   = (int) ((int64_t) n * (k + 1) / CH);
    const float * q    = q_all + th * G * D;
    const __m256  ref  = _mm256_loadu_ps(ref_all + th * G);
    float *       o    = A.o + th * G * D;
    __m256        z    = _mm256_loadu_ps(A.z + th * 8);

    const uint8_t * cell[4];
    int nc = 0;
    for (int j = from; j < to; j++) {
        if (j + 3 < to) {
            const int         x  = list[j + 3];
            const kvg_cells & b  = *blocks[x / GGML_KVG_PER];
            const uint16_t *  st = &b.start[(size_t) h * (GGML_KVG_PER + 1) + x % GGML_KVG_PER];
            const uint8_t *   p  = b.data + ((size_t) h * GGML_KVG_BLOCK + st[0]) * 2 * D;
            for (const uint8_t * e = p + (size_t) (st[1] - st[0]) * 2 * D; p < e; p += 64) {
                _mm_prefetch((const char *) p, _MM_HINT_T0);
            }
        }
        const int         x    = list[j];
        const kvg_cells & b    = *blocks[x / GGML_KVG_PER];
        const uint16_t *  st   = &b.start[(size_t) h * (GGML_KVG_PER + 1) + x % GGML_KVG_PER];
        const uint8_t *   base = b.data + (size_t) h * GGML_KVG_BLOCK * 2 * D;
        A.cells += st[1] - st[0];
        for (int c = st[0]; c < st[1]; c++) {
            cell[nc++] = base + (size_t) c * 2 * D;
            if (nc == 4) {
                kvg_four(cell, 4, q, ref, o, z);
                nc = 0;
            }
        }
    }
    if (nc > 0) {
        kvg_four(cell, nc, q, ref, o, z);
    }
    _mm256_storeu_ps(A.z + th * 8, z);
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

struct kvg_build_job {
    ggml_kvg_cpu *          c;
    int                     b;
    const uint8_t * const * k;
    const uint8_t * const * v;
    ggml_kvg_block *        out;
};

struct ggml_kvg_cpu {
    int            n_layers = 0;
    int            n_blocks = 0;
    ggml_kvg_box * box      = nullptr;
    std::vector<std::unique_ptr<kvg_cells>> cells;  // [layer][block]

    // the open request
    int                  layer = 0;
    int32_t              count[TH] = {};
    std::vector<float>   q;
    alignas(32) float    ref[TH * G + 8] = {};
    std::vector<int32_t> list;
    std::vector<std::unique_ptr<kvg_acc, void (*)(void *)>> acc;  // of a thread
    const float *        q_aligned = nullptr;

    std::mutex         st_mutex;
    ggml_kvg_cpu_stats st;

    kvg_pool          pool;
    std::atomic<bool> stop{false};
    std::thread       leader;

    static void piece(void * ctx, int i, int thread) {
        auto * c  = (ggml_kvg_cpu *) ctx;
        const int th = i / CH;
        if (c->count[th] > 0) {
            kvg_piece(&c->cells[(size_t) c->layer * c->n_blocks], c->list.data() + (size_t) th * GGML_KVG_LIST, c->count[th], th, i % CH, c->q_aligned,
                      c->ref, *c->acc[thread]);
        }
    }

    void serve(uint32_t ticket) {
        const int64_t t0 = kvg_now_us();
        const int T  = std::max(1, std::min(GGML_KVG_T, box->n_tok));
        const int nq = T * GGML_KVG_QH;
        layer = box->layer;
        for (auto & a : acc) {
            memset(a->o, 0, sizeof(float) * nq * D);
            memset(a->z, 0, sizeof(a->z));
            a->cells = 0;
        }
        memcpy((float *) q_aligned, box->q, sizeof(float) * nq * D);
        memcpy(ref, box->ref, sizeof(float) * nq);
        for (int th = 0; th < T * H; th++) {
            count[th] = std::min(box->count[th], GGML_KVG_LIST);
            memcpy(list.data() + (size_t) th * GGML_KVG_LIST, box->list + (size_t) th * GGML_KVG_LIST, sizeof(int32_t) * count[th]);
        }
        pool.run(T * H * CH, piece, this);
        for (size_t i = 1; i < acc.size(); i++) {
            kvg_add(acc[0]->o, acc[i]->o, nq * D);
            kvg_add(acc[0]->z, acc[i]->z, T * H * 8);
            acc[0]->cells += acc[i]->cells;
        }
        memcpy(box->out, acc[0]->o, sizeof(float) * nq * D);
        for (int th = 0; th < T * H; th++) {
            memcpy(box->z + th * G, acc[0]->z + th * 8, sizeof(float) * G);
        }
        __atomic_store_n(&box->done, ticket, __ATOMIC_RELEASE);
        std::lock_guard<std::mutex> lock(st_mutex);
        st.n++;
        st.us    += (double) (kvg_now_us() - t0);
        st.cells += acc[0]->cells;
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
        const uint8_t * K = J.k[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
        const uint8_t * V = J.v[l] + (size_t) J.b * B * GGML_KVG_ROW + h * D;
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
        uint8_t * to = C.data + (size_t) h * B * 2 * D;
        for (int i = 0; i < B; i++) {
            uint8_t * p = to + (size_t) at[a[i]]++ * 2 * D;
            memcpy(p,     K + (size_t) i * GGML_KVG_ROW, D);
            memcpy(p + D, V + (size_t) i * GGML_KVG_ROW, D);
        }

        ggml_kvg_block & o = J.out[l];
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

static void kvg_acc_free(void * p) { _mm_free(p); }

ggml_kvg_cpu * ggml_kvg_cpu_new(int n_layers, int n_blocks, ggml_kvg_box * box, int n_threads) {
    auto * c = new ggml_kvg_cpu;
    c->n_layers = n_layers;
    c->n_blocks = n_blocks;
    c->box      = box;
    c->cells.resize((size_t) n_layers * n_blocks);
    c->q.resize((size_t) TH * G * D + 16);
    c->q_aligned = (const float *) (((uintptr_t) c->q.data() + 63) & ~(uintptr_t) 63);
    c->list.resize((size_t) TH * GGML_KVG_LIST);
    c->pool.last = kvg_now_us();
    c->pool.start(std::max(1, n_threads));
    for (int i = 0; i < c->pool.size(); i++) {
        c->acc.emplace_back((kvg_acc *) _mm_malloc(sizeof(kvg_acc), 64), kvg_acc_free);
    }
    c->leader = std::thread([c] { c->lead(); });
    return c;
}

void ggml_kvg_cpu_free(ggml_kvg_cpu * c) {
    {
        std::lock_guard<std::mutex> lock(c->pool.mutex);
        c->stop = true;
    }
    c->pool.cv.notify_all();
    c->leader.join();
    delete c;
}

bool ggml_kvg_cpu_build(ggml_kvg_cpu * c, int b, const uint8_t * const * k, const uint8_t * const * v, ggml_kvg_block * out) {
    for (int l = 0; l < c->n_layers; l++) {
        auto & p = c->cells[(size_t) l * c->n_blocks + b];
        if (!p) {
            auto n = std::make_unique<kvg_cells>();
            n->data = (uint8_t *) _mm_malloc((size_t) H * GGML_KVG_BLOCK * 2 * D, 4096);
            if (n->data == nullptr) {
                return false;
            }
            n->start.resize((size_t) H * (GGML_KVG_PER + 1));
            p = std::move(n);
        }
    }
    kvg_build_job job = { c, b, k, v, out };
    c->pool.run(c->n_layers * H, ggml_kvg_cpu::build, &job);
    return true;
}

void ggml_kvg_cpu_wake(ggml_kvg_cpu * c) { c->pool.wake(); }

ggml_kvg_cpu_stats ggml_kvg_cpu_stats_get(ggml_kvg_cpu * c) {
    std::lock_guard<std::mutex> lock(c->st_mutex);
    const ggml_kvg_cpu_stats r = c->st;
    c->st = {};
    return r;
}

#else

ggml_kvg_cpu * ggml_kvg_cpu_new(int, int, ggml_kvg_box *, int) { return nullptr; }
void ggml_kvg_cpu_free(ggml_kvg_cpu *) {}
bool ggml_kvg_cpu_build(ggml_kvg_cpu *, int, const uint8_t * const *, const uint8_t * const *, ggml_kvg_block *) { return false; }
void ggml_kvg_cpu_wake(ggml_kvg_cpu *) {}
ggml_kvg_cpu_stats ggml_kvg_cpu_stats_get(ggml_kvg_cpu *) { return {}; }

#endif
