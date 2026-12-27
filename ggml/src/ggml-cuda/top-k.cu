#include "argsort.cuh"
#include "top-k.cuh"

// D147: adjusted implementation thresholds from upstream #28547/#28713, overridable at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

// D147: radix select for long rows, upstream #27466 (radix passes) and #31084
// (deterministic tied selections)
static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    // HIP requires a 64-bit mask also for a 32-wide warp
    constexpr uint64_t ballot_mask = ~(lane_mask_t) 0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const lane_mask_t ties    = (lane_mask_t) __ballot_sync(ballot_mask, is_tie);
        const int         tie_pos = pos + popc(ties & (((lane_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// R172 (K6): the radix select of a row in one workgroup and one launch. top_k_radix_cuda needs 10 launches
// (init, 4 x histogram + select, gather), which costs ~41 us for the qwen4exp decode indexer row (1984 pools,
// k 512) against ~8 us on Vulkan. Here the 4 passes of 8 bits run in one workgroup per row: an LDS histogram
// of the keys that match the prefix so far, then the bin of the rank-th largest found by a suffix scan over
// the 256 bins. The gather writes the keys above the k-th one and then its ties in column order (block scans
// per tile), so the set is the radix select's: every key above the k-th and the lowest columns among its ties.
// The order of the k indices is not part of the contract (ggml_top_k: unordered).
#define TOP_K_ROW_BLOCK 1024
#define TOP_K_ROW_UNROLL 4

static __device__ __forceinline__ int top_k_row_warp_scan(int v, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int o = 1; o < warp_size; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffff, v, o, warp_size);
        if (lane >= o) {
            v += t;
        }
    }
    return v;
}

static __global__ void __launch_bounds__(TOP_K_ROW_BLOCK) top_k_radix_row(
        const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int NBINS     = 256;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = TOP_K_ROW_BLOCK / warp_size;
    static_assert(NBINS % warp_size == 0 && NBINS <= TOP_K_ROW_BLOCK, "one bin per thread of the first warps");
    __shared__ int      hist[NBINS];
    __shared__ int      wsum[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rank;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (int64_t) blockIdx.x*ncols;
    int *         row_dst = dst + (int64_t) blockIdx.x*k;

    uint32_t prefix = 0;
    uint32_t mask   = 0;
    int      rank   = k;  // the rank of the k-th largest key among the keys that match the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < NBINS) {
            hist[tid] = 0;
        }
        __syncthreads();
        // R176: four loads in flight per thread, and one LDS add per run of keys in the same bin (as the Vulkan
        // radix select). The indexer scores cluster: in the first pass (sign and exponent) nearly every key of a
        // row lands in two or three bins, and one atomic per key serialized there. The counts are the same.
        int run_b = -1;
        int run_n = 0;
        for (int col0 = tid; col0 < ncols; col0 += TOP_K_ROW_UNROLL*TOP_K_ROW_BLOCK) {
            uint32_t keys[TOP_K_ROW_UNROLL];
#pragma unroll
            for (int u = 0; u < TOP_K_ROW_UNROLL; ++u) {
                const int col = col0 + u*TOP_K_ROW_BLOCK;
                keys[u] = col < ncols ? top_k_float_to_ordered(row_src[col]) : 0u;
            }
#pragma unroll
            for (int u = 0; u < TOP_K_ROW_UNROLL; ++u) {
                if (col0 + u*TOP_K_ROW_BLOCK < ncols && (keys[u] & mask) == prefix) {
                    const int b = (keys[u] >> shift) & (NBINS - 1);
                    if (b != run_b) {
                        if (run_n != 0) {
                            atomicAdd(&hist[run_b], run_n);
                        }
                        run_b = b;
                        run_n = 0;
                    }
                    run_n++;
                }
            }
        }
        if (run_n != 0) {
            atomicAdd(&hist[run_b], run_n);
        }
        __syncthreads();
        // thread t holds bin 255 - t, so its inclusive prefix sum over t counts the keys in that bin and above
        const int bin = NBINS - 1 - tid;
        int c = 0;
        int s = 0;
        if (tid < NBINS) {
            c = hist[bin];
            s = top_k_row_warp_scan(c, lane);
            if (lane == warp_size - 1) {
                wsum[warp] = s;
            }
        }
        __syncthreads();
        if (tid < NBINS) {
            for (int w = 0; w < warp; ++w) {
                s += wsum[w];
            }
            if (s >= rank && s - c < rank) {
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_rank   = rank - (s - c);
            }
        }
        __syncthreads();
        prefix = s_prefix;
        rank   = s_rank;
        mask  |= (uint32_t) (NBINS - 1) << shift;
        // s_prefix, s_rank, hist and wsum are written again only after two more barriers
    }

    // prefix is now the k-th largest key; rank of its ties are taken, after the k - rank greater keys
    const int n_greater = k - rank;

    // R176: each thread counts the greater keys and the ties of its columns, one block scan of both gives its
    // offsets, and it writes its columns in their order. The column-ordered scan per 1024-column tile cost two
    // barriers and a 32-warp prefix per tile: 65 tiles at a 262K context, where Vulkan's one-pass gather was
    // 2-3x faster. The output order changes (thread by thread); ggml_top_k is unordered and its consumer, the
    // QSA top-k mask, keeps the same set. Deterministic: no atomics.
    int ng = 0;
    int nt = 0;
    for (int col0 = tid; col0 < ncols; col0 += TOP_K_ROW_UNROLL*TOP_K_ROW_BLOCK) {
        uint32_t keys[TOP_K_ROW_UNROLL];
#pragma unroll
        for (int u = 0; u < TOP_K_ROW_UNROLL; ++u) {
            const int col = col0 + u*TOP_K_ROW_BLOCK;
            keys[u] = col < ncols ? top_k_float_to_ordered(row_src[col]) : 0u;
        }
#pragma unroll
        for (int u = 0; u < TOP_K_ROW_UNROLL; ++u) {
            const bool valid = col0 + u*TOP_K_ROW_BLOCK < ncols;
            ng += valid && keys[u] >  prefix;
            nt += valid && keys[u] == prefix;
        }
    }
    __shared__ int wsum_t[nwarps];
    int sg = top_k_row_warp_scan(ng, lane);
    int st = top_k_row_warp_scan(nt, lane);
    if (lane == warp_size - 1) {
        wsum[warp]   = sg;
        wsum_t[warp] = st;
    }
    __syncthreads();
    int n_ties = 0;
    for (int w = 0; w < nwarps; ++w) {
        const int xt = wsum_t[w];
        if (w < warp) {
            sg += wsum[w];
            st += xt;
        }
        n_ties += xt;
    }
    sg -= ng;  // exclusive offsets of this thread
    st -= nt;
    const bool all_ties = n_ties == rank;  // uniform

    if (ng != 0 || (all_ties && nt != 0)) {
        int pg = sg;
        int pt = n_greater + st;
        for (int col = tid; col < ncols; col += TOP_K_ROW_BLOCK) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (key > prefix) {
                row_dst[pg++] = col;
            } else if (all_ties && key == prefix) {
                row_dst[pt++] = col;
            }
        }
    }
    if (all_ties) {
        return;
    }

    // more ties than places: the lowest columns among them, by tiles in column order (rare)
    __syncthreads();  // wsum is reused
    int t_base = 0;
    for (int tile = 0; tile < ncols && t_base < rank; tile += TOP_K_ROW_BLOCK) {
        const int col = tile + tid;
        const int t   = col < ncols && top_k_float_to_ordered(row_src[col]) == prefix;
        int s = top_k_row_warp_scan(t, lane);
        if (lane == warp_size - 1) {
            wsum[warp] = s;
        }
        __syncthreads();
        int total = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int x = wsum[w];
            s     += w < warp ? x : 0;
            total += x;
        }
        s -= t;
        if (t && t_base + s < rank) {
            row_dst[n_greater + t_base + s] = col;
        }
        t_base += total;
        __syncthreads();  // wsum of the next tile
    }
}

// R172 K26: the k-th largest key of a long row by a bitwise search over registers, one workgroup and one launch.
// top_k_radix_cuda needs 10 dependent launches (33-40 us for the qwen4exp decode indexer row at 64K: 16128 pools,
// k 512); top_k_radix_row streams the row from memory four times and its 256 LDS histogram bins collide on the
// clustered indexer scores. Here every thread keeps its KPT keys (columns tid + j*TOP_K_ROW_BLOCK) in registers.
// T, the largest value with at least k keys >= T, is built from the top bit down: each step counts the keys
// >= T | bit (a ballot and a popcount per key, one LDS add per wave). T is then the k-th largest key, and the gather
// writes every key above it and the lowest columns among its ties, which is the set of the radix select (the
// order differs; ggml_top_k is unordered and the consumers use the set).
template <int KPT>
static __global__ void __launch_bounds__(TOP_K_ROW_BLOCK) top_k_bsearch_row(
        const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = TOP_K_ROW_BLOCK / warp_size;
    static_assert(nwarps <= warp_size, "one warp sum per lane of a warp");
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    // HIP requires a 64-bit mask also for a 32-wide warp
    constexpr uint64_t ballot_mask = ~(lane_mask_t) 0;
    __shared__ int cnt[3];
    __shared__ int wsum[nwarps];

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (int64_t) blockIdx.x*ncols;
    int *         row_dst = dst + (int64_t) blockIdx.x*k;

    // the padding keys are 0, below every step value (each has a bit set), and the gather skips them
    uint32_t key[KPT];
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        const int col = j*TOP_K_ROW_BLOCK + tid;
        key[j] = col < ncols ? top_k_float_to_ordered(row_src[col]) : 0u;
    }
    if (tid < 3) {
        cnt[tid] = 0;
    }
    __syncthreads();

    // three counters in turn: the one of step s + 2 is cleared in step s, after every thread has read it in step s - 1
    // the loop stays rolled: a lone workgroup paid for every line of unrolled code (KPT 16 took 54 us on one 8192
    // row against 22 us on 64 rows), most likely instruction fetch, as each launch invalidates the instruction cache
    uint32_t t_key = 0;
    int      slot  = 0;
#pragma unroll 1
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = t_key | (1u << bit);
        // the wave count of each compare by a ballot and a scalar popcount: no vector adds, no cross-lane sum
        int c = 0;
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            const lane_mask_t m = (lane_mask_t) __ballot_sync(ballot_mask, key[j] >= cand);
            if constexpr (warp_size == 64) {
                c += __popcll(m);
            } else {
                c += __popc(m);
            }
        }
        if (lane == 0 && c != 0) {
            atomicAdd(&cnt[slot], c);
        }
        __syncthreads();
        if (cnt[slot] >= k) {
            t_key = cand;
        }
        if (tid == 0) {
            cnt[(slot + 2) % 3] = 0;
        }
        slot = (slot + 1) % 3;
    }
    // the keys above T and the ties of T per thread, then one block scan of both: greater keys in the low 16 bits,
    // ties in the high 16 (ncols < 32768, so neither total carries over)
    int ng = 0;
    int nt = 0;
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        const bool valid = j*TOP_K_ROW_BLOCK + tid < ncols;
        ng += valid && key[j] >  t_key;
        nt += valid && key[j] == t_key;
    }
    const int v = ng | (nt << 16);
    int s = top_k_row_warp_scan(v, lane);
    if (lane == warp_size - 1) {
        wsum[warp] = s;
    }
    __syncthreads();
    // lane w of every warp scans the warp sums: the exclusive prefix of this warp and the row total
    const int ws  = top_k_row_warp_scan(lane < nwarps ? wsum[lane] : 0, lane);
    const int pre = warp > 0 ? __shfl_sync(0xffffffff, ws, warp - 1, warp_size) : 0;
    const int tot = __shfl_sync(0xffffffff, ws, nwarps - 1, warp_size);
    s += pre - v;
    const int n_greater = tot & 0xFFFF;
    const int n_ties    = tot >> 16;
    const int rank      = k - n_greater;  // ties of the k-th key to take, lowest columns first

    // the keys above T in any order (the set is what counts), and every tie when all of them are taken
    int pg = s & 0xFFFF;
    int pt = n_greater + (s >> 16);
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        const int  col   = j*TOP_K_ROW_BLOCK + tid;
        const bool valid = col < ncols;
        if (valid && key[j] > t_key) {
            row_dst[pg++] = col;
        } else if (valid && key[j] == t_key && n_ties == rank) {
            row_dst[pt++] = col;
        }
    }
    if (n_ties == rank) {
        return;  // uniform
    }

    // more ties than places: the lowest columns among them, by tiles in column order from memory (rare)
    int t_base = 0;
#pragma unroll 1
    for (int tile = 0; tile < ncols && t_base < rank; tile += TOP_K_ROW_BLOCK) {
        const int col = tile + tid;
        const int t   = col < ncols && top_k_float_to_ordered(src[(int64_t) blockIdx.x*ncols + col]) == t_key;
        int st = top_k_row_warp_scan(t, lane);
        __syncthreads();  // wsum of the previous scan
        if (lane == warp_size - 1) {
            wsum[warp] = st;
        }
        __syncthreads();
        const int wt   = top_k_row_warp_scan(lane < nwarps ? wsum[lane] : 0, lane);
        const int tpre = warp > 0 ? __shfl_sync(0xffffffff, wt, warp - 1, warp_size) : 0;
        const int ttot = __shfl_sync(0xffffffff, wt, nwarps - 1, warp_size);
        st += tpre - t;
        if (t && t_base + st < rank) {
            row_dst[n_greater + t_base + st] = col;
        }
        t_base += ttot;
    }
}

// R199: the k <= 64 largest of a vocabulary-sized row (the read-back of the best logits after every decode, the sampler of a
// draft) in two launches instead of the ten of the radix select, 65-85 us. The first takes the maximum of every block of 128
// columns. The k best of these maxima name k blocks (ties: the lowest blocks), and no other block can hold one of the k largest
// values, so the second launch, one workgroup per row, searches those blocks only: both searches are that of
// top_k_bsearch_row. The set is that of the radix select, ties in column order included.
constexpr int TOP_K_MAX_BLOCK  = 128;
constexpr int TOP_K_BLOCKS_MAX = 64;  // k

static __global__ void top_k_block_max(const float * __restrict__ src, uint32_t * __restrict__ max_key, const int ncols, const int nb) {
    constexpr int PER_WARP = 4;
    const int lane = threadIdx.x;
    const float * x = src + (int64_t) blockIdx.y*ncols;
#pragma unroll
    for (int i = 0; i < PER_WARP; ++i) {
        const int b = (blockIdx.x*blockDim.y + threadIdx.y)*PER_WARP + i;
        uint32_t m = 0;
#pragma unroll
        for (int j = 0; j < TOP_K_MAX_BLOCK/WARP_SIZE; ++j) {
            const int col = b*TOP_K_MAX_BLOCK + j*WARP_SIZE + lane;
            m = max(m, col < ncols ? top_k_float_to_ordered(x[col]) : 0u);
        }
#pragma unroll
        for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
            m = max(m, __shfl_xor_sync(0xffffffff, m, o, WARP_SIZE));
        }
        if (lane == 0 && b < nb) {
            max_key[(int64_t) blockIdx.y*nb + b] = m;
        }
    }
}

// The largest T with at least k keys >= T, for the KPT keys that every thread of a workgroup holds (see top_k_bsearch_row)
template <int KPT>
static __device__ __forceinline__ uint32_t top_k_kth_key(const uint32_t (&key)[KPT], const int k, int * cnt) {
    if (threadIdx.x < 3) {
        cnt[threadIdx.x] = 0;
    }
    __syncthreads();
    uint32_t t_key = 0;
    int      slot  = 0;
#pragma unroll 1
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = t_key | (1u << bit);
        int c = 0;
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            c += __popc((uint32_t) __ballot_sync(0xffffffffull, key[j] >= cand));
        }
        if (threadIdx.x % WARP_SIZE == 0 && c != 0) {
            atomicAdd(&cnt[slot], c);
        }
        __syncthreads();
        if (cnt[slot] >= k) {
            t_key = cand;
        }
        if (threadIdx.x == 0) {
            cnt[(slot + 2) % 3] = 0;
        }
        slot = (slot + 1) % 3;
    }
    __syncthreads();
    return t_key;
}

// exclusive prefix of v over the threads of a workgroup of 1024, and the total
static __device__ __forceinline__ int top_k_block_scan(const int v, int * wsum, int & total) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int s    = top_k_row_warp_scan(v, lane);
    __syncthreads();
    if (lane == WARP_SIZE - 1) {
        wsum[warp] = s;
    }
    __syncthreads();
    const int ws = top_k_row_warp_scan(wsum[lane], lane);
    total = __shfl_sync(0xffffffff, ws, WARP_SIZE - 1, WARP_SIZE);
    return s - v + (warp > 0 ? __shfl_sync(0xffffffff, ws, warp - 1, WARP_SIZE) : 0);
}

// out[0..k) = name(j) of the keys above T and of the first ties of T, key j of thread t being number j*1024 + t
template <int KPT, typename F>
static __device__ __forceinline__ void top_k_take(const uint32_t (&key)[KPT], const bool (&valid)[KPT], const uint32_t t_key, const int k,
        int * wsum, int * out, F && name) {
    // keys above T in the low 16 bits, ties in the high ones (at most 8192 of either)
    int v = 0;
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        v += valid[j] ? (key[j] > t_key) + ((key[j] == t_key) << 16) : 0;
    }
    int total = 0;
    const int s         = top_k_block_scan(v, wsum, total);
    const int n_greater = total & 0xFFFF;
    const bool all_ties = (total >> 16) == k - n_greater;
    int pg = s & 0xFFFF;
    int pt = n_greater + (s >> 16);
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        if (valid[j] && key[j] > t_key) {
            out[pg++] = name(j);
        } else if (valid[j] && key[j] == t_key && all_ties) {
            out[pt++] = name(j);
        }
    }
    if (all_ties) {
        return;
    }
    // more ties than places (rare): the first ones in the order of their numbers. The index into the registers goes through memory
    int base = n_greater;
#pragma unroll 1
    for (int j = 0; j < KPT && base < k; ++j) {
        const bool tie = valid[j] && key[j] == t_key;
        int n = 0;
        const int q = base + top_k_block_scan(tie, wsum, n);
        if (tie && q < k) {
            out[q] = name(j);
        }
        base += n;
    }
}

template <int KB>
static __global__ void __launch_bounds__(TOP_K_ROW_BLOCK) top_k_blocks_row(const float * __restrict__ src, const uint32_t * __restrict__ max_key,
        int * __restrict__ dst, const int ncols, const int nb, const int k) {
    static_assert(TOP_K_ROW_BLOCK == 1024 && WARP_SIZE == 32, "a warp sum per lane");
    constexpr int KPT = TOP_K_BLOCKS_MAX*TOP_K_MAX_BLOCK/TOP_K_ROW_BLOCK;
    __shared__ int cnt[3];
    __shared__ int wsum[WARP_SIZE];
    __shared__ int found[TOP_K_BLOCKS_MAX];
    __shared__ int block[TOP_K_BLOCKS_MAX];
    const int     tid = threadIdx.x;
    const float * x   = src + (int64_t) blockIdx.x*ncols;

    {
        uint32_t key[KB];
        bool     valid[KB];
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            const int b = j*TOP_K_ROW_BLOCK + tid;
            valid[j] = b < nb;
            key[j]   = valid[j] ? max_key[(int64_t) blockIdx.x*nb + b] : 0u;
        }
        const uint32_t t = top_k_kth_key(key, k, cnt);
        top_k_take(key, valid, t, k, wsum, found, [&](int j) { return j*TOP_K_ROW_BLOCK + tid; });
        __syncthreads();
    }
    // the blocks in column order, for the ties
    if (tid < k) {
        int r = 0;
        for (int j = 0; j < k; ++j) {
            r += found[j] < found[tid];
        }
        block[r] = found[tid];
    }
    __syncthreads();

    uint32_t key[KPT];
    int      col[KPT];
    bool     valid[KPT];
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        const int p = j*TOP_K_ROW_BLOCK + tid;
        const int b = p / TOP_K_MAX_BLOCK;
        col[j]   = b < k ? block[b]*TOP_K_MAX_BLOCK + p % TOP_K_MAX_BLOCK : ncols;
        valid[j] = col[j] < ncols;
        key[j]   = valid[j] ? top_k_float_to_ordered(x[col[j]]) : 0u;
    }
    const uint32_t t = top_k_kth_key(key, k, cnt);
    top_k_take(key, valid, t, k, wsum, dst + (int64_t) blockIdx.x*k, [&](int j) { return col[j]; });
}

// GGML_CUDA_TOP_K_BLOCKS=0 goes back to the radix select
static bool top_k_blocks_ok(const int device, const int64_t ncols, const int64_t k) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_BLOCKS");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled && k <= TOP_K_BLOCKS_MAX && ncols > 16384 && ncols <= 4*TOP_K_ROW_BLOCK*TOP_K_MAX_BLOCK &&
           ggml_cuda_info().devices[device].warp_size == WARP_SIZE;
}

static void top_k_blocks_cuda(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int nrows, const int k,
        cudaStream_t stream) {
    const int nb = (ncols + TOP_K_MAX_BLOCK - 1) / TOP_K_MAX_BLOCK;
    ggml_cuda_pool_alloc<uint32_t> max_key(pool, (size_t) nrows*nb);
    const dim3 block(WARP_SIZE, 8);
    top_k_block_max<<<dim3((nb + 31) / 32, nrows), block, 0, stream>>>(src, max_key.get(), ncols, nb);
    if (nb <= 2*TOP_K_ROW_BLOCK) {
        top_k_blocks_row<2><<<nrows, TOP_K_ROW_BLOCK, 0, stream>>>(src, max_key.get(), dst, ncols, nb, k);
    } else {
        top_k_blocks_row<4><<<nrows, TOP_K_ROW_BLOCK, 0, stream>>>(src, max_key.get(), dst, ncols, nb, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Where K26 wins on an RX 9070 XT (test-backend-ops perf, one row, k 512): 1984 cols 5.7 us (top_k_radix_row 6.4),
// 4096 6.6 us (9.2), 8064 8.4 us (radix 42.7), 16128 13.0 us (49.8). With 32 keys per thread (17920-32767 cols)
// it is 37-43 us on one row but 56-60 us on 2-8 rows (radix 49-55), so the default stops at 16384 columns.
// GGML_CUDA_TOP_K_BS_MIN_COLS / _MAX_COLS move the bounds (at most 32767, the packed scan of the gather).
static int64_t top_k_bsearch_min_cols() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_BS_MIN_COLS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 1025;
    }();
    return v;
}

// Any number of rows: one workgroup per row also beats the radix select on the prompt slices (k 512, 1024 rows):
// 16128 cols 236 us (radix 775), 8064 155 us (350), 1984 97 us (201). GGML_CUDA_TOP_K_BS_MAX_ROWS caps it.
static int64_t top_k_bsearch_max_rows() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_BS_MAX_ROWS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) INT_MAX;
    }();
    return v;
}

static int64_t top_k_bsearch_max_cols() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_BS_MAX_COLS");
        return std::min<int64_t>(e != nullptr ? (int64_t) atoll(e) : (int64_t) 16384, 32*TOP_K_ROW_BLOCK - 1);
    }();
    return v;
}

static bool top_k_bsearch_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_BS");
        return e == nullptr || atoi(e) != 0;
    }();
    return v;
}

static bool top_k_row_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROW");
        return e == nullptr || atoi(e) != 0;
    }();
    return v;
}

// Where one workgroup per row beats the multi-launch radix select on an RX 9070 XT (test-backend-ops perf,
// build_logs/r172-rocm/topk_perf.ps1): 2.9-6.5x faster up to 4096 columns and 128 rows (1984 x 1, k 512:
// 40.7 -> 6.5 us), level at 8192 columns, and 2-5x slower from 32768 columns on, where one workgroup streams
// the row five times. GGML_CUDA_TOP_K_ROW_MAX_ROWS / _MAX_COLS move the bounds.
static int64_t top_k_row_max_rows() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROW_MAX_ROWS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 128;
    }();
    return v;
}

// R176: the fewest rows that send a long row (past the bit search, k >= 256) to the one-launch radix select;
// GGML_CUDA_TOP_K_ROW_LONG_MIN_ROWS=0 keeps them on the ten launches
static int64_t top_k_row_long_min_rows() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROW_LONG_MIN_ROWS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 64;
    }();
    return v;
}

static int64_t top_k_row_max_cols() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROW_MAX_COLS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 4096;
    }();
    return v;
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    if (!use_cub) {
        // R200: the sort writes its first k indices itself, a copy would break the chain of kernels (ggml_cuda_graph_replay)
        argsort_f32_i32_cuda_bitonic(src, dst, ncols, (int) nrows, GGML_SORT_ORDER_DESC, stream, k);
        return;
    }
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

#ifdef GGML_CUDA_USE_CUB
        argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
        GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// D145: chunked top-k for long rows and small k without CUB (HIP). The bitonic
// argsort fallback is limited to 1024 columns, so a vocabulary-sized row (MTP
// draft sampler, 248k logits) fell back to the CPU sampler and paid a 1 MB
// logits copy plus a host sort per draft token. Pass 1 selects the k best of
// every TOPK_CHUNK columns, pass 2 merges the per-chunk candidates of a row.
// Order: value descending, ties by lower index (-inf and other values are
// ordinary candidates, so k <= ncols always yields k distinct indices).
#define TOPK_CHUNK   4096
#define TOPK_THREADS 256

bool ggml_cuda_top_k_chunked_supported(int64_t ncols, int64_t k) {
    const int64_t nchunks = (ncols + TOPK_CHUNK - 1) / TOPK_CHUNK;
    return k >= 1 && k <= GGML_CUDA_TOP_K_CHUNKED_MAX_K && nchunks * k <= TOPK_CHUNK;
}

// select the k best entries of sv/si[0..n) (si < 0 marks a taken/invalid slot)
static __device__ void top_k_block_select(float * sv, int * si, const int n, const int k,
                                          float * red_v, int * red_p, float * out_v, int * out_i) {
    const int tid = threadIdx.x;
    for (int r = 0; r < k; ++r) {
        float best = 0.0f;
        int   bpos = -1;
        for (int p = tid; p < n; p += TOPK_THREADS) {
            const int idx = si[p];
            if (idx < 0) {
                continue;
            }
            const float v = sv[p];
            if (bpos < 0 || v > best || (v == best && idx < si[bpos])) {
                best = v;
                bpos = p;
            }
        }
        red_v[tid] = best;
        red_p[tid] = bpos;
        __syncthreads();
#pragma unroll
        for (int s = TOPK_THREADS/2; s > 0; s >>= 1) {
            if (tid < s) {
                const int po = red_p[tid + s];
                const int pm = red_p[tid];
                if (po >= 0 && (pm < 0 || red_v[tid + s] > red_v[tid] ||
                                (red_v[tid + s] == red_v[tid] && si[po] < si[pm]))) {
                    red_v[tid] = red_v[tid + s];
                    red_p[tid] = po;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int p = red_p[0];
            if (p >= 0) {
                out_v[r] = red_v[0];
                out_i[r] = si[p];
                si[p]    = -1;
            } else {
                out_v[r] = -INFINITY;
                out_i[r] = -1;
            }
        }
        __syncthreads();
    }
}

static __global__ void top_k_chunk_pass(const float * __restrict__ src, float * __restrict__ tmp_v,
                                        int * __restrict__ tmp_i, const int ncols, const int k, const int nchunks) {
    __shared__ float sv[TOPK_CHUNK];
    __shared__ int   si[TOPK_CHUNK];
    __shared__ float red_v[TOPK_THREADS];
    __shared__ int   red_p[TOPK_THREADS];

    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int c0    = chunk * TOPK_CHUNK;
    const int n     = min(TOPK_CHUNK, ncols - c0);
    const float * x = src + (int64_t) row * ncols + c0;

    for (int p = threadIdx.x; p < n; p += TOPK_THREADS) {
        sv[p] = x[p];
        si[p] = c0 + p;
    }
    __syncthreads();

    const int64_t o = ((int64_t) row * nchunks + chunk) * k;
    top_k_block_select(sv, si, n, k, red_v, red_p, tmp_v + o, tmp_i + o);
}

static __global__ void top_k_merge_pass(const float * __restrict__ tmp_v, const int * __restrict__ tmp_i,
                                        int * __restrict__ dst, const int k, const int nchunks) {
    __shared__ float sv[TOPK_CHUNK];
    __shared__ int   si[TOPK_CHUNK];
    __shared__ float red_v[TOPK_THREADS];
    __shared__ int   red_p[TOPK_THREADS];
    __shared__ float out_v[GGML_CUDA_TOP_K_CHUNKED_MAX_K];

    const int row = blockIdx.x;
    const int n   = nchunks * k;
    const int64_t o = (int64_t) row * n;

    for (int p = threadIdx.x; p < n; p += TOPK_THREADS) {
        sv[p] = tmp_v[o + p];
        si[p] = tmp_i[o + p];
    }
    __syncthreads();

    top_k_block_select(sv, si, n, k, red_v, red_p, out_v, dst + (int64_t) row * k);
}

static void top_k_chunked_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                               const int ncols, const int nrows, const int k, cudaStream_t stream) {
    const int nchunks = (ncols + TOPK_CHUNK - 1) / TOPK_CHUNK;
    ggml_cuda_pool_alloc<float> tmp_v(pool, (size_t) nrows * nchunks * k);
    ggml_cuda_pool_alloc<int>   tmp_i(pool, (size_t) nrows * nchunks * k);

    top_k_chunk_pass<<<dim3(nchunks, nrows), TOPK_THREADS, 0, stream>>>(src, tmp_v.get(), tmp_i.get(), ncols, k, nchunks);
    top_k_merge_pass<<<nrows, TOPK_THREADS, 0, stream>>>(tmp_v.get(), tmp_i.get(), dst, k, nchunks);
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#ifndef GGML_CUDA_USE_CUB
    // R199: 18-22 us for 1-3 rows of 248320 columns and any k up to 64; the chunked path keeps the smallest k (7-16 us)
    if (top_k_blocks_ok(device, ncols, k) && (k > GGML_CUDA_TOP_K_CHUNKED_PREFERRED_MAX_K || (nrows > 1 && k > 2))) {
        top_k_blocks_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
    // D147: keep the D145 chunked path only for the shapes it wins on (see
    // GGML_CUDA_TOP_K_CHUNKED_PREFERRED_MAX_K in top-k.cuh); the radix select handles
    // the rest of the small-k long rows
    if (ggml_cuda_top_k_chunked_supported(ncols, k) && k <= GGML_CUDA_TOP_K_CHUNKED_PREFERRED_MAX_K) {
        top_k_chunked_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
    // R172 K26: the bitwise search in registers for long rows (GGML_CUDA_TOP_K_BS=0 turns it off)
    if (ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols >= top_k_bsearch_min_cols() &&
            ncols <= top_k_bsearch_max_cols() && nrows <= top_k_bsearch_max_rows() && top_k_bsearch_enabled()) {
        const int kpt = (int) ((ncols + TOP_K_ROW_BLOCK - 1) / TOP_K_ROW_BLOCK);
        const dim3 grid((unsigned) nrows);
        if (kpt <= 2) {
            top_k_bsearch_row<2><<<grid, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        } else if (kpt <= 4) {
            top_k_bsearch_row<4><<<grid, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        } else if (kpt <= 8) {
            top_k_bsearch_row<8><<<grid, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        } else if (kpt <= 16) {
            top_k_bsearch_row<16><<<grid, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        } else {
            top_k_bsearch_row<32><<<grid, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        }
        return;
    }
    // R176: long rows past the bit search in prompt slices (k >= 256 over 64+ rows, the rule of Vulkan's radix
    // select): the one-launch radix select per row. RX 9070 XT, k 512: 24576 x 1024 (98K, LLAMA_QSA_CHUNK 1024)
    // 474 us against 1247 for the ten launches, 65856 x 128 (262K) 158 against 288, 117760 x 128 (470K) 265
    // against 639. Below 64 rows the ten launches win (24576 x 32: 77 against 106 us).
    if (ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= INT_MAX && k >= 256 &&
            top_k_row_long_min_rows() > 0 && nrows >= top_k_row_long_min_rows() && top_k_row_enabled()) {
        top_k_radix_row<<<(int) nrows, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }
    // R172: the radix select in one launch for few rows (GGML_CUDA_TOP_K_ROW=0 restores the ten launches)
    if (ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= std::min<int64_t>(top_k_row_max_cols(), INT_MAX) &&
            nrows <= top_k_row_max_rows() && top_k_row_enabled()) {
        top_k_radix_row<<<(int) nrows, TOP_K_ROW_BLOCK, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }
#endif // GGML_CUDA_USE_CUB

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
