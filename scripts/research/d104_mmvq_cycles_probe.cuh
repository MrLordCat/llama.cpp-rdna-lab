// D104 G10c: true per-kernel cycle accounting for MMVQ launches, no events.
//
// Why this shape of the instrument:
//  - `hipEventRecord` does not survive stream capture on this runtime, and
//    host-recorded windows absorb the host preamble (sections 7.15-7.17), so
//    device work cannot be priced with events;
//  - `clock64()` is a PER-SM counter: subtracting timestamps taken on different
//    SMs is meaningless (that is what inflated the device-1 numbers in G10b).
//    Both timestamps below are therefore read on the SAME SM: one watcher block
//    (block 0, thread 0) reads the start, then spins until the highest-index
//    block publishes its finish flag, then reads the end on its own clock.
//
// Output per sampled launch: whole-kernel cycle span plus the weight bytes the
// grid reads. For an identical (type, K, rows) shape this yields
// `cycles per byte = f_sm / bandwidth`, which is the quantity that separates
// "the device does the same work more slowly" from "the time is lost outside
// the kernels". The metric needs no calibration for cross-lane comparison;
// absolute microseconds would need a trustworthy clock source
// (`s_memrealtime`/`s_memtime` are not available for gfx1201 here).
//
// Usage (default off):
//   GGML_MMVQ_CYCLES=<samples_per_device>   ring size, 0/unset = disabled
//   GGML_MMVQ_CYCLES_STRIDE=<n>             sample every n-th launch (default 1)
//   GGML_MMVQ_CYCLES_SKIP=<n>               ignore the first n launches (warmup)
// Meaningful with GGML_HIP_DISABLE_GRAPHS=1, where the launcher runs per node
// per token instead of only at capture time.
//
// G18 pitfalls (measured, do not repeat):
//  - the spin on the finish flag MUST go through a `volatile` pointer. With a
//    plain load the compiler hoists the read out of the loop and the "span"
//    collapses to the watcher block's own runtime: the first G18 run reported
//    0.0002-0.0003 cyc/byte (a 30x understatement) until the load was made
//    volatile. Use a bounded loop (`spins < 5e7`) on top of that.
//  - the counting call `mmvq_cycles_count_bytes()` must be paired with the
//    bucket lookup `mmvq_cycles_slot()` in the same host function so that the
//    extrapolated total (`bytes_est`) is comparable across lanes; compare lanes
//    only at MATCHED (type, K, rows) rows, never on the aggregate, because the
//    per-shape cost differs by more than 2x.
//  - do not compare cycles/byte against wall-clock milliseconds from the same
//    run without a clock assumption: the cycle count is in the kernel's own SM
//    domain. The cross-lane statement this instrument supports is "the same
//    kernel, same shape, same bytes, spends fewer/more cycles per byte", which
//    is what G18 used to clear the kernels and move the loss to the handoff.
//
// G18 re-application recipe (3 edits in ggml/src/ggml-cuda/mmvq.cu; all were
// reverted after the measurement):
//  1. include this header next to "mmvq.cuh";
//  2. add `unsigned long long * __restrict__ cycles_slot` as the last parameter
//     of `mul_mat_vec_q`, then at entry
//       `if (cycles_slot != nullptr && threadIdx.x == 0 && threadIdx.y == 0 &&
//            blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
//            cycles_slot[0] = clock64();`
//     and before the closing brace the epilogue: for every block's thread (0,0)
//       `__threadfence(); atomicAdd((unsigned long long *) &cycles_slot[2], 1);`
//     the block that brings the counter to gridDim.x*y*z sets `cycles_slot[3] = 1`,
//     and the watcher block spins on a `volatile` `cycles_slot[3]` before
//     `cycles_slot[1] = clock64();` (per-SM clock, same SM as the start);
//  3. in `mul_mat_vec_q_switch_fusion`: call
//     `mmvq_cycles_init(dev); mmvq_cycles_count_bytes(dev, bytes);` then
//     `cycles_slot = mmvq_cycles_slot(dev, type_name, ncols_x, ncols_dst, rows,
//     bytes);` with `cudaMemsetAsync(cycles_slot, 0, MMVQ_CYCLES_SLOTS*8, stream)`,
//     pass `cycles_slot` at all three launch sites, and call
//     `mmvq_cycles_after_launch(dev, stream)` after each.
// The analyzer for the dumps is `scripts/research/d104_cyc_compare.py`
// (matched shapes, solo vs both devices).

#pragma once

#include "common.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

// [0] watcher start cycles, [1] watcher end cycles, [2] unused, [3] finish flag
#define MMVQ_CYCLES_SLOTS 4

// Shapes above this grid are counted for bytes but not timed: the finish flag is
// published by the highest-index block, and a grid that large would let the
// watcher spin through irrelevant work. Only the output projection exceeds it.
#define MMVQ_CYCLES_MAX_BLOCKS 32768u

struct mmvq_cycles_sample_meta {
    std::string type_name;
    uint32_t    ncols_x   = 0;
    uint32_t    ncols_dst = 0;
    uint32_t    rows      = 0;
    size_t      bytes     = 0;
};

struct mmvq_cycles_ring {
    unsigned long long * d_buf     = nullptr;
    size_t               samples   = 0;   // slots handed out (<= capacity)
    unsigned long long   launches  = 0;   // every launch seen on this device
    size_t               bytes_all = 0;
    bool                 dumped    = false;
    std::vector<mmvq_cycles_sample_meta> meta;
};

struct mmvq_cycles_state {
    bool   enabled  = false;
    int    stride   = 1;
    size_t skip     = 0;   // launches to ignore first, so warmup does not enter the median
    size_t capacity = 0;
    mmvq_cycles_ring rings[GGML_CUDA_MAX_DEVICES];

    ~mmvq_cycles_state() {
        for (auto & ring : rings) {
            if (ring.d_buf != nullptr) {
                (void) cudaFree((void *) ring.d_buf);
                ring.d_buf = nullptr;
            }
        }
    }
};

inline mmvq_cycles_state & mmvq_cycles_probe() {
    static mmvq_cycles_state state;
    return state;
}

inline void mmvq_cycles_init(const int dev) {
    auto & state = mmvq_cycles_probe();
    if (state.enabled) {
        return;
    }
    const char * env = std::getenv("GGML_MMVQ_CYCLES");
    if (env == nullptr) {
        return;
    }
    const long samples = strtol(env, nullptr, 10);
    if (samples <= 0) {
        return;
    }
    if (const char * stride_env = std::getenv("GGML_MMVQ_CYCLES_STRIDE")) {
        const long stride = strtol(stride_env, nullptr, 10);
        if (stride > 0) {
            state.stride = (int) stride;
        }
    }
    if (const char * skip_env = std::getenv("GGML_MMVQ_CYCLES_SKIP")) {
        const long skip = strtol(skip_env, nullptr, 10);
        if (skip > 0) {
            state.skip = (size_t) skip;
        }
    }
    state.capacity = (size_t) samples;

    int caller_device = dev;
    int device_count  = 1;
    CUDA_CHECK(cudaGetDevice(&caller_device));
    if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
        device_count = 1;
        (void) cudaGetLastError();
    }
    for (int d = 0; d < device_count && d < GGML_CUDA_MAX_DEVICES; ++d) {
        state.rings[d].meta.reserve(state.capacity);
        CUDA_CHECK(cudaSetDevice(d));
        const cudaError_t alloc = cudaMalloc((void **) &state.rings[d].d_buf,
                                             state.capacity * MMVQ_CYCLES_SLOTS * sizeof(unsigned long long));
        if (alloc != cudaSuccess) {
            GGML_LOG_INFO("MMVQ_CYCLES: dev=%d ring allocation failed: %s\n", d, cudaGetErrorString(alloc));
            (void) cudaGetLastError();
            CUDA_CHECK(cudaSetDevice(caller_device));
            return;
        }
    }
    CUDA_CHECK(cudaSetDevice(caller_device));
    state.enabled = true;
    GGML_LOG_INFO("MMVQ_CYCLES: probe enabled samples=%zu stride=%d devices=%d\n",
                  state.capacity, state.stride, device_count);
}

inline void mmvq_cycles_count_bytes(const int dev, const size_t bytes) {
    auto & state = mmvq_cycles_probe();
    if (! state.enabled) {
        return;
    }
    state.rings[dev].launches  += 1;
    state.rings[dev].bytes_all += bytes;
}

// Returns the slot this launch must write into, or nullptr when not sampled.
inline unsigned long long * mmvq_cycles_slot(
        const int dev, const char * type_name, const uint32_t ncols_x, const uint32_t ncols_dst,
        const uint32_t rows, const size_t bytes) {
    auto & state = mmvq_cycles_probe();
    if (! state.enabled) {
        return nullptr;
    }
    mmvq_cycles_ring & ring = state.rings[dev];
    if (ring.dumped || ring.samples >= state.capacity) {
        return nullptr;
    }
    if ((size_t) ring.launches <= state.skip) {
        return nullptr;   // warmup
    }
    if (ring.launches % (unsigned long long) state.stride != 0) {
        return nullptr;
    }
    ring.meta.push_back({ type_name, ncols_x, ncols_dst, rows, bytes });
    return ring.d_buf + ring.samples++ * MMVQ_CYCLES_SLOTS;
}

inline void mmvq_cycles_maybe_dump(const int dev);

inline void mmvq_cycles_after_launch(const int dev, cudaStream_t stream) {
    if (! mmvq_cycles_probe().enabled) {
        return;
    }
#ifdef GGML_USE_HIP
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture_status) == hipSuccess &&
            capture_status != hipStreamCaptureStatusNone) {
        return;
    }
#else
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess &&
            capture_status != cudaStreamCaptureStatusNone) {
        return;
    }
#endif
    mmvq_cycles_maybe_dump(dev);
}

inline void mmvq_cycles_maybe_dump(const int dev) {
    auto & state = mmvq_cycles_probe();
    mmvq_cycles_ring & ring = state.rings[dev];
    if (ring.dumped || ring.samples < state.capacity || ring.samples == 0) {
        return;
    }
    ring.dumped = true;

    int caller_device = dev;
    CUDA_CHECK(cudaGetDevice(&caller_device));
    CUDA_CHECK(cudaSetDevice(dev));

    const size_t nsamples = std::min(ring.samples, ring.meta.size());
    std::vector<unsigned long long> host(state.capacity * MMVQ_CYCLES_SLOTS, 0);
    const cudaError_t copied = cudaMemcpy(host.data(), ring.d_buf,
                                          state.capacity * MMVQ_CYCLES_SLOTS * sizeof(unsigned long long),
                                          cudaMemcpyDeviceToHost);
    if (copied != cudaSuccess) {
        GGML_LOG_INFO("MMVQ_CYCLES: dev=%d copy failed: %s\n", dev, cudaGetErrorString(copied));
        (void) cudaGetLastError();
        CUDA_CHECK(cudaSetDevice(caller_device));
        return;
    }
    CUDA_CHECK(cudaSetDevice(caller_device));

    struct group_t {
        std::string type;
        uint32_t ncols_x = 0;
        uint32_t rows    = 0;
        std::vector<double> cyc;
        std::vector<double> bytes;
    };
    std::vector<group_t> groups;
    size_t valid = 0;

    for (size_t i = 0; i < nsamples; ++i) {
        const unsigned long long * s = host.data() + i * MMVQ_CYCLES_SLOTS;
        if (s[1] <= s[0] || s[3] == 0) {
            continue;   // the watcher never saw the finish flag
        }
        const auto & meta = ring.meta[i];
        valid += 1;
        auto it = std::find_if(groups.begin(), groups.end(), [&](const group_t & g) {
            return g.type == meta.type_name && g.ncols_x == meta.ncols_x && g.rows == meta.rows;
        });
        if (it == groups.end()) {
            groups.push_back({ meta.type_name, meta.ncols_x, meta.rows, {}, {} });
            it = groups.end() - 1;
        }
        it->cyc.push_back((double) (s[1] - s[0]));
        it->bytes.push_back((double) meta.bytes);
    }

    GGML_LOG_INFO("MMVQ_CYCLES_TOTAL: dev=%d launches=%llu sampled=%zu valid=%zu bytes_all=%zu\n",
                  dev, ring.launches, nsamples, valid, ring.bytes_all);

    auto median = [](std::vector<double> v) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    double sum_cycles = 0.0;
    double sum_bytes  = 0.0;
    for (const auto & g : groups) {
        const double cyc   = median(g.cyc);
        const double bytes = median(g.bytes);
        sum_cycles += cyc * (double) g.cyc.size();
        sum_bytes  += bytes * (double) g.cyc.size();
        GGML_LOG_INFO("MMVQ_CYCLES_TYPE: dev=%d type=%s K=%u rows=%u n=%zu cyc_med=%.0f bytes=%.0f "
                      "cyc_per_byte=%.6f\n",
                      dev, g.type.c_str(), g.ncols_x, g.rows, g.cyc.size(), cyc, bytes,
                      bytes > 0.0 ? cyc / bytes : 0.0);
    }
    GGML_LOG_INFO("MMVQ_CYCLES_AGG: dev=%d bytes_est=%.0f cycles_est=%.0f cyc_per_byte_agg=%.6f\n",
                  dev, sum_bytes, sum_cycles, sum_bytes > 0.0 ? sum_cycles / sum_bytes : 0.0);
}
