// R221: packs blocks of f8 K or V, see kv-pack.h

#include "kv-pack.h"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#if defined(__clang__) || defined(__GNUC__)
#define KVP_TARGET __attribute__((target("avx2,bmi,bmi2")))
#else
#define KVP_TARGET
#endif

namespace {

struct kvp_code {
    uint8_t bits;
    uint8_t len;  // in bits
};

// the digits behind the first one of rank 3 and more
kvp_code kvp_rest_code(int r) {
    const int k = (r - 3) / 3;
    if (k >= 4) {
        return { 0xff, 8 };
    }
    return { (uint8_t) (((1 << 2*k) - 1) | ((r - 3) % 3) << 2*k), (uint8_t) (2*k + 2) };
}

constexpr int LANE_WORDS = GGML_KVP_RUN * 4 * 8 / 32 + 2;  // of the other digits of a lane, at most

struct kvp_work {
    uint32_t hist[GGML_KVP_DIMS][16];
    alignas(32) uint8_t top[3][GGML_KVP_DIMS];   // the three most frequent exponents
    kvp_code code[GGML_KVP_DIMS][16];            // by exponent
    uint64_t acc [GGML_KVP_LANES];
    uint32_t n   [GGML_KVP_LANES];               // bits so far
    uint32_t word[GGML_KVP_LANES][LANE_WORDS];
};

} // namespace

KVP_TARGET size_t ggml_kvp_pack(const uint8_t * raw, ggml_kvp_block * out) {
    static thread_local std::unique_ptr<kvp_work> work;
    if (!work) {
        work = std::make_unique<kvp_work>();
    }
    kvp_work & w = *work;

    memset(w.hist, 0, sizeof(w.hist));
    for (int c = 0; c < GGML_KVP_CELLS; c++) {
        const uint8_t * x = raw + (size_t) c * GGML_KVP_DIMS;
        for (int i = 0; i < GGML_KVP_DIMS; i++) {
            w.hist[i][x[i] >> 3 & 15]++;
        }
    }
    for (int i = 0; i < GGML_KVP_DIMS; i++) {
        uint32_t key[16];
        for (int e = 0; e < 16; e++) {
            key[e] = (w.hist[i][e] << 4) | (15 - e);  // no two are equal: the order does not depend on the sort
        }
        std::sort(key, key + 16, [](uint32_t a, uint32_t b) { return a > b; });
        uint64_t rank = 0;
        for (int r = 0; r < 16; r++) {
            const int e = 15 - (key[r] & 15);
            rank |= (uint64_t) e << 4*r;
            if (r < 3) {
                w.top[r][i] = (uint8_t) e;
            } else {
                w.code[i][e] = kvp_rest_code(r);
            }
        }
        out->rank[0][i] = (uint32_t) rank;
        out->rank[1][i] = (uint32_t) (rank >> 32);
    }

    const size_t room = (GGML_KVP_RAW - GGML_KVP_FIXED) / 4 - 2;
    size_t n_words = 0;
    const __m256i m15 = _mm256_set1_epi8(15), m7 = _mm256_set1_epi8(7), m8 = _mm256_set1_epi8(8), m1 = _mm256_set1_epi8(1), m2 = _mm256_set1_epi8(2), m3 = _mm256_set1_epi8(3);
    const __m256i d8  = _mm256_set1_epi16(0x0401), d16 = _mm256_set1_epi32(0x00100001);  // digits: 1, 4 and 1, 16
    const __m256i n8  = _mm256_set1_epi16(0x1001), n16 = _mm256_set1_epi32(0x01000001);  // noise:  1, 16 and 1, 256
    for (int run = 0; run < GGML_KVP_RUNS; run++) {
        memset(w.acc, 0, sizeof(w.acc));
        memset(w.n,   0, sizeof(w.n));
        for (int c = 0; c < GGML_KVP_RUN; c++) {
            const uint8_t * x     = raw + ((size_t) run * GGML_KVP_RUN + c) * GGML_KVP_DIMS;
            uint32_t *      first = out->first[run][c / 4];
            uint32_t *      noise = out->noise[run][c / 4][c / 2 % 2];
            const __m128i   s_f   = _mm_cvtsi32_si128(8 * (c % 4));
            const __m128i   s_n   = _mm_cvtsi32_si128(16 * (c % 2));
            for (int i = 0; i < GGML_KVP_DIMS; i += 32) {
                const __m256i v = _mm256_loadu_si256((const __m256i *) (x + i));
                const __m256i e = _mm256_and_si256(_mm256_srli_epi16(v, 3), m15);
                const __m256i s = _mm256_or_si256(_mm256_and_si256(v, m7), _mm256_and_si256(_mm256_srli_epi16(v, 4), m8));
                __m256i d = m3;
                d = _mm256_blendv_epi8(d, m2, _mm256_cmpeq_epi8(e, _mm256_load_si256((const __m256i *) (w.top[2] + i))));
                d = _mm256_blendv_epi8(d, m1, _mm256_cmpeq_epi8(e, _mm256_load_si256((const __m256i *) (w.top[1] + i))));
                d = _mm256_andnot_si256(_mm256_cmpeq_epi8(e, _mm256_load_si256((const __m256i *) (w.top[0] + i))), d);
                const __m256i f4 = _mm256_sll_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(d, d8), d16), s_f);
                const __m256i s4 = _mm256_sll_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(s, n8), n16), s_n);
                __m256i * pf = (__m256i *) (first + i / 4);
                __m256i * pn = (__m256i *) (noise + i / 4);
                _mm256_storeu_si256(pf, c % 4 == 0 ? f4 : _mm256_or_si256(_mm256_loadu_si256(pf), f4));
                _mm256_storeu_si256(pn, c % 2 == 0 ? s4 : _mm256_or_si256(_mm256_loadu_si256(pn), s4));
                for (uint32_t m = (uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, m3)); m != 0; m &= m - 1) {
                    const int      j = i + (int) _tzcnt_u32(m);
                    const int      l = j / 4;
                    const kvp_code k = w.code[j][x[j] >> 3 & 15];
                    const uint32_t n = w.n[l];
                    w.acc[l] |= (uint64_t) k.bits << (n & 31);
                    w.n[l]    = n + k.len;
                    if ((n & 31) + k.len >= 32) {
                        w.word[l][n >> 5] = (uint32_t) w.acc[l];
                        w.acc[l] >>= 32;
                    }
                }
            }
        }
        // the lanes one behind the other
        out->run[run] = (uint32_t) n_words;
        uint64_t acc = 0;
        size_t   n   = 0;
        for (int l = 0; l < GGML_KVP_LANES; l++) {
            w.word[l][w.n[l] >> 5] = (uint32_t) w.acc[l];
            if (n / 2 > UINT16_MAX || n_words + (n + w.n[l] + 31) / 32 + 1 > room) {
                return 0;
            }
            out->lane[run][l] = (uint16_t) (n / 2);
            for (uint32_t k = 0; k < w.n[l]; k += 32) {
                const uint32_t len = std::min(32u, w.n[l] - k);
                const uint32_t x   = len == 32 ? w.word[l][k >> 5] : w.word[l][k >> 5] & ((1u << len) - 1);
                acc |= (uint64_t) x << (n & 31);
                if ((n & 31) + len >= 32) {
                    out->rest[n_words + (n >> 5)] = (uint32_t) acc;
                    acc >>= 32;
                }
                n += len;
            }
        }
        out->rest[n_words + (n >> 5)] = (uint32_t) acc;
        n_words += (n + 31) / 32;
    }
    out->rest[n_words]     = 0;
    out->rest[n_words + 1] = 0;
    memset(out->pad, 0, sizeof(out->pad));
    const size_t bytes = (GGML_KVP_FIXED + (n_words + 2) * 4 + 255) / 256 * 256;
    if (bytes >= GGML_KVP_RAW) {
        return 0;
    }
    out->bytes = (uint32_t) bytes;
    return bytes;
}

#else

size_t ggml_kvp_pack(const uint8_t *, ggml_kvp_block *) { return 0; }

#endif

void ggml_kvp_unpack_cpu(const ggml_kvp_block * in, uint8_t * raw) {
    for (int run = 0; run < GGML_KVP_RUNS; run++) {
        for (int l = 0; l < GGML_KVP_LANES; l++) {
            size_t at = (size_t) in->run[run] * 32 + 2 * (size_t) in->lane[run][l];
            for (int c = 0; c < GGML_KVP_RUN; c++) {
                for (int d = 0; d < 4; d++) {
                    int r = in->first[run][c / 4][l] >> (8 * (c % 4) + 2*d) & 3;
                    for (int k = r; k == 3 && r < 15; at += 2) {
                        k  = in->rest[at / 32] >> (at % 32) & 3;
                        r += k;
                    }
                    const int      i = 4*l + d;
                    const uint32_t e = in->rank[r / 8][i] >> 4*(r % 8) & 15;
                    const uint32_t s = in->noise[run][c / 4][c / 2 % 2][l] >> (16 * (c % 2) + 4*d) & 15;
                    raw[((size_t) run * GGML_KVP_RUN + c) * GGML_KVP_DIMS + i] = (uint8_t) ((s & 8) << 4 | e << 3 | (s & 7));
                }
            }
        }
    }
}

// ---- the store ------------------------------------------------------------------------------------------------------------------

static bool kvp_ram_left(size_t size) {
#if defined(_WIN32)
    MEMORYSTATUSEX m = {};
    m.dwLength = sizeof(m);
    return !GlobalMemoryStatusEx(&m) || m.ullAvailPhys >= size + (4ull << 30);
#else
    (void) size;
    return true;
#endif
}

struct ggml_kvp_store {
    enum state_t : uint8_t { NONE, BUSY, BAD, READY, RAW };  // BAD: busy, but its cells have changed meanwhile. RAW: does not fit

    struct place {
        state_t        state = NONE;
        ggml_kvp_piece piece;
    };

    int n_layers = 0;
    int n_pieces = 0;
    std::vector<const uint8_t *> k, v;
    ggml_kvp_memory      memory;
    std::vector<uint8_t *> buf;     // [piece]: the places of all layers
    std::vector<place>     places;  // [piece][layer]
    int  want = 0;                  // pieces with final cells
    int  room = 0;                  // pieces that may have memory
    bool stop = false;
    std::mutex               mutex, buf_mutex;
    std::condition_variable  cv;
    std::vector<std::thread> threads;

    int pick() const {
        for (int i = 0; i < std::min(want, room) * n_layers; i++) {
            if (places[i].state == NONE) {
                return i;
            }
        }
        return -1;
    }

    bool open(int p) {
        std::lock_guard<std::mutex> lock(buf_mutex);
        if (buf[p] == nullptr) {
            const size_t size = GGML_KVP_PIECE_ROOM * n_layers;
            buf[p] = kvp_ram_left(size) ? (uint8_t *) memory.alloc(memory.ctx, size) : nullptr;
        }
        return buf[p] != nullptr;
    }

    // false: too large
    bool pack(int p, int l, ggml_kvp_block * tmp, ggml_kvp_piece & out) const {
        uint8_t * to = buf[p] + GGML_KVP_PIECE_ROOM * l;
        out.data = to;
        out.size = 0;
        for (int b = 0; b < 4; b++) {
            const uint8_t * from  = (b < 2 ? k : v)[l] + ((size_t) p * 2 + b % 2) * GGML_KVP_RAW;
            const size_t    bytes = ggml_kvp_pack(from, tmp);
            if (bytes == 0 || out.size + bytes > GGML_KVP_PIECE_ROOM) {
                return false;
            }
            memcpy(to + out.size, tmp, bytes);
            out.off[b] = (uint32_t) out.size;
            out.size  += bytes;
        }
        return true;
    }

    void work() {
#if defined(_WIN32)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
        std::vector<uint8_t> tmp(GGML_KVP_RAW + 64);
        auto * block = (ggml_kvp_block *) (((uintptr_t) tmp.data() + 63) & ~(uintptr_t) 63);
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            int i = -1;
            cv.wait(lock, [&] { return stop || (i = pick()) >= 0; });
            if (stop) {
                return;
            }
            const int p = i / n_layers;
            places[i].state = BUSY;
            lock.unlock();
            ggml_kvp_piece piece;
            const bool ok  = open(p);
            const bool fit = ok && pack(p, i % n_layers, block, piece);
            lock.lock();
            if (!ok) {
                room = std::min(room, p);
            }
            places[i].state = !ok || places[i].state == BAD ? NONE : fit ? READY : RAW;
            places[i].piece = piece;
        }
    }
};

ggml_kvp_store * ggml_kvp_store_new(int n_layers, int n_pieces, const uint8_t * const * k, const uint8_t * const * v, int n_threads, const ggml_kvp_memory & memory) {
    auto * s = new ggml_kvp_store;
    s->n_layers = n_layers;
    s->n_pieces = n_pieces;
    s->room     = n_pieces;
    s->k.assign(k, k + n_layers);
    s->v.assign(v, v + n_layers);
    s->memory = memory;
    s->buf.resize(n_pieces);
    s->places.resize((size_t) n_pieces * n_layers);
    for (int i = 0; i < n_threads; i++) {
        s->threads.emplace_back([s] { s->work(); });
    }
    return s;
}

void ggml_kvp_store_free(ggml_kvp_store * s) {
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        s->stop = true;
    }
    s->cv.notify_all();
    for (auto & t : s->threads) {
        t.join();
    }
    for (uint8_t * p : s->buf) {
        if (p != nullptr) {
            s->memory.free(s->memory.ctx, p);
        }
    }
    delete s;
}

void ggml_kvp_store_make(ggml_kvp_store * s, int n) {
    std::lock_guard<std::mutex> lock(s->mutex);
    n = std::min(n, s->n_pieces);
    if (n > s->want) {
        s->want = n;
        s->cv.notify_all();
    }
}

void ggml_kvp_store_drop(ggml_kvp_store * s, int n) {
    std::lock_guard<std::mutex> lock(s->mutex);
    s->want = std::min(s->want, n);
    for (size_t i = (size_t) std::max(0, n) * s->n_layers; i < s->places.size(); i++) {
        auto & state = s->places[i].state;
        state = state == ggml_kvp_store::BUSY || state == ggml_kvp_store::BAD ? ggml_kvp_store::BAD : ggml_kvp_store::NONE;
    }
}

bool ggml_kvp_store_get(ggml_kvp_store * s, int layer, int piece, ggml_kvp_piece * out) {
    std::lock_guard<std::mutex> lock(s->mutex);
    if (piece >= s->n_pieces || s->places[(size_t) piece * s->n_layers + layer].state != ggml_kvp_store::READY) {
        return false;
    }
    *out = s->places[(size_t) piece * s->n_layers + layer].piece;
    return true;
}
