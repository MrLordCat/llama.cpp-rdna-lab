// R221: the card's half of kv-pack.h

#include "kv-pack.cuh"

#if defined(GGML_USE_HIP)

// a block of threads is a run: 128 cells of all dimensions, a thread takes 4 of them
__launch_bounds__(GGML_KVP_LANES, 1)
static __global__ void kvp_unpack_kernel(const ggml_kvp_job job) {
    const int                               part = blockIdx.x / GGML_KVP_RUNS;
    const int                               run  = blockIdx.x % GGML_KVP_RUNS;
    const int                               lane = threadIdx.x;
    const ggml_kvp_block * __restrict__     in   = (const ggml_kvp_block *) job.in[part];
    uint32_t * __restrict__                 out  = (uint32_t *) job.out[part] + (size_t) run * GGML_KVP_RUN * GGML_KVP_LANES + lane;

    uint64_t rank[4];
#pragma unroll
    for (int d = 0; d < 4; d++) {
        rank[d] = in->rank[0][4*lane + d] | (uint64_t) in->rank[1][4*lane + d] << 32;
    }

    // the other digits of this lane: at least 33 bits of them are in buf
    const uint32_t at = 2 * in->lane[run][lane];
    const uint32_t * __restrict__ rest = in->rest + in->run[run] + (at >> 5);
    uint64_t buf  = (rest[0] | (uint64_t) rest[1] << 32) >> (at & 31);
    int      left = 64 - (at & 31);
    rest += 2;

    for (int q = 0; q < GGML_KVP_QUADS; q++) {
        uint32_t first = in->first[run][q][lane];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t noise = in->noise[run][q][h][lane];
#pragma unroll
            for (int c = 0; c < 2; c++) {
                // the exponents of 4 dimensions, 8 bits each
                uint32_t e4 = 0;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    const uint32_t f  = first & 3;
                    first >>= 2;
                    const uint32_t lo = (uint32_t) buf;
                    const uint32_t k  = __builtin_ctz(~lo | 0x100) & ~1u;     // bits of the digits that are 3, at most four
                    const uint32_t r  = min(3 + k/2*3 + (lo >> k & 3), 15u);  // a rank of 15 has no digit behind them
                    const uint32_t n  = min(k + 2, 8u);
                    const bool     go = f == 3;
                    e4 |= ((uint32_t) (rank[d] >> (4*(go ? r : f))) & 15) << 8*d;
                    buf >>= go ? n : 0;
                    left -= go ? n : 0;
                }
                if (left <= 32) {
                    buf  |= (uint64_t) *rest++ << left;
                    left += 32;
                }
                uint32_t s = noise >> 16*c & 0xffff;   // 4 x 4 bits
                s = (s | s << 8) & 0x00ff00ff;
                s = (s | s << 4) & 0x0f0f0f0f;         // 4 x 8 bits
                out[(4*q + 2*h + c) * GGML_KVP_LANES] = (s & 0x08080808) << 4 | e4 << 3 | (s & 0x07070707);
            }
        }
    }
}

static __global__ void kvp_compare_kernel(const uint64_t * __restrict__ a, const uint64_t * __restrict__ b, size_t n, uint32_t * n_bad) {
    uint32_t bad = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        bad += a[i] != b[i];
    }
    if (bad != 0) {
        *(volatile uint32_t *) n_bad = bad;  // no atomics over the link
    }
}

void ggml_kvp_compare(const void * a, const void * b, size_t size, uint32_t * n_bad, hipStream_t stream) {
    kvp_compare_kernel<<<256, 256, 0, stream>>>((const uint64_t *) a, (const uint64_t *) b, size / 8, n_bad);
}

void ggml_kvp_unpack(const ggml_kvp_job & job, hipStream_t stream) {
    if (job.n > 0) {
        kvp_unpack_kernel<<<job.n * GGML_KVP_RUNS, GGML_KVP_LANES, 0, stream>>>(job);
    }
}

#endif
