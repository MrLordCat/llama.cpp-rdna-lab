// D104 G10: in-kernel clock and byte accounting for MMVQ launches.
//
// Why: the dual-ROCm decode deficit is attributed only partly to segmentation,
// host-staged handoff, idleness and burst clocks. The remaining instrument on
// Windows has to live *inside* the captured graph, because hipEventRecord does
// not survive stream capture on this runtime (see
// docs/research/major-topology/D104_ROCM_DUAL_GPU_EXCHANGE_DECOMPOSITION.md
// sections 7.15-7.17). Each sampled launch therefore reports its own block-0
// cycle window (`clock64()`), while the host already knows the shape of every
// launch it enqueued, so per-shape and per-device achieved rates can be
// reconstructed without a single event.
//
// What the numbers mean:
//   cyc_per_byte = f_sm / bandwidth. Comparing solo against the 50/50 split for
//   the same (type, K, tokens) group separates the two failure modes: a higher
//   value means the memory rate fell, a flat value with a longer wall means the
//   deficit is outside the device (host path, handoff, scheduling).
//
// Usage (default off; when unset the launch path only sees one nullptr check):
//   GGML_MMVQ_CLOCK_PROBE=<samples_per_device>   (0 or unset = disabled)
//   GGML_MMVQ_CLOCK_STRIDE=<n>                   (sample every n-th launch, default 32)
//
// Dump (GGML_LOG_INFO, so it lands in the server log):
//   MMVQ_CLOCK_CALIB: dev=N cycles_per_us=...
//   MMVQ_CLOCK: dev=N type=... K=... tokens=... n=... cyc_med=... us_med=... gbps=... cyc_per_byte=...
//   MMVQ_CLOCK_TOTAL: dev=N launches=... sampled=... bytes_sampled=... us_sampled=... gbps_sampled=... cyc_per_byte_total=...
//
// The probe perturbs a sampled launch by two `clock64()` reads and six stores
// from one thread of block 0; unampled launches are untouched. It is a
// diagnostic and must not be left enabled for TPS claims.

#pragma once

#include "common.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#define MMVQ_CLOCK_PROBE_SLOTS 6   // c0, c1, grid.x, grid.y, grid.z, ncols_dst

struct mmvq_clock_probe_sample_meta {
    std::string type_name;
    uint32_t    ncols_x   = 0;
    uint32_t    ncols_dst = 0;
    size_t      bytes     = 0;   // weight volume this launch reads
};

struct mmvq_clock_probe_ring {
    unsigned long long * d_buf     = nullptr;
    size_t               written   = 0;
    unsigned long long   launches  = 0;   // all launches seen on this device
    size_t               bytes_all = 0;
    bool                 dumped    = false;
    std::vector<mmvq_clock_probe_sample_meta> meta;
};

struct mmvq_clock_probe_state {
    bool   enabled   = false;
    int    stride    = 32;
    size_t capacity  = 0;
    size_t launch_idx = 0;
    double cycles_per_us = 0.0;
    mmvq_clock_probe_ring rings[GGML_CUDA_MAX_DEVICES];

    ~mmvq_clock_probe_state() {
        for (auto & ring : rings) {
            if (ring.d_buf != nullptr) {
                (void) cudaFree((void *) ring.d_buf);
                ring.d_buf = nullptr;
            }
        }
    }
};

inline mmvq_clock_probe_state & mmvq_clock_probe() {
    static mmvq_clock_probe_state state;
    return state;
}

// Spin kernel used once per process to convert the cycle counter into
// microseconds. Host wall includes the launch, but the spin runs for tens of
// milliseconds, so the launch cost stays below one percent.
static __global__ void mmvq_clock_probe_spin_kernel(unsigned long long * out, const int iters) {
    const unsigned long long c0 = clock64();
    unsigned long long acc = 0;
    for (int i = 0; i < iters; ++i) {
        acc += (unsigned long long) (i & 7);
    }
    const unsigned long long c1 = clock64();
    if (out != nullptr) {
        out[0] = c0;
        out[1] = c1;
    }
    if (acc == 0xdeadbeefull && out != nullptr) {
        out[2] = acc;   // never executed; keeps the loop alive
    }
}

inline void mmvq_clock_probe_calibrate(const int dev) {
    auto & state = mmvq_clock_probe();
    if (state.cycles_per_us > 0.0) {
        return;
    }
    unsigned long long * d_out = nullptr;
    if (cudaMalloc((void **) &d_out, 2 * sizeof(unsigned long long)) != cudaSuccess) {
        GGML_LOG_INFO("MMVQ_CLOCK_CALIB: dev=%d allocation failed\n", dev);
        return;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const int iters = 4000000;
    double best = 0.0;
    for (int rep = 0; rep < 3; ++rep) {
        mmvq_clock_probe_spin_kernel<<<1, 32, 0, stream>>>(d_out, iters / 20);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        unsigned long long host[2] = { 0, 0 };
        const auto wall0 = std::chrono::high_resolution_clock::now();
        mmvq_clock_probe_spin_kernel<<<1, 32, 0, stream>>>(d_out, iters);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto wall1 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaMemcpy(host, d_out, sizeof(host), cudaMemcpyDeviceToHost));

        const double wall_us = std::chrono::duration<double, std::micro>(wall1 - wall0).count();
        if (wall_us > 0.0 && host[1] > host[0]) {
            best = std::max(best, (double) (host[1] - host[0]) / wall_us);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    (void) cudaFree((void *) d_out);

    if (best <= 0.0) {
        GGML_LOG_INFO("MMVQ_CLOCK_CALIB: dev=%d failed\n", dev);
        return;
    }
    state.cycles_per_us = best;
    GGML_LOG_INFO("MMVQ_CLOCK_CALIB: dev=%d cycles_per_us=%.1f clock_mhz=%.0f\n", dev, best, best);
}

inline void mmvq_clock_probe_init(const int dev) {
    auto & state = mmvq_clock_probe();
    if (state.enabled) {
        return;
    }
    const char * env = std::getenv("GGML_MMVQ_CLOCK_PROBE");
    if (env == nullptr) {
        return;
    }
    const long samples = strtol(env, nullptr, 10);
    if (samples <= 0) {
        return;
    }
    if (const char * stride_env = std::getenv("GGML_MMVQ_CLOCK_STRIDE")) {
        const long stride = strtol(stride_env, nullptr, 10);
        if (stride > 0) {
            state.stride = (int) stride;
        }
    }
    state.capacity = (size_t) samples;
    state.enabled  = true;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        state.rings[d].meta.reserve(state.capacity);
        if (cudaMalloc((void **) &state.rings[d].d_buf,
                       state.capacity * MMVQ_CLOCK_PROBE_SLOTS * sizeof(unsigned long long))
                != cudaSuccess) {
            GGML_LOG_INFO("MMVQ_CLOCK: dev=%d ring allocation failed\n", d);
            state.enabled = false;
            return;
        }
    }
    mmvq_clock_probe_calibrate(dev);
    GGML_LOG_INFO("MMVQ_CLOCK: probe enabled, samples/device=%zu stride=%d\n",
                  state.capacity, state.stride);
}

// Returns the device slot that this launch must record into, or nullptr when the
// launch is not sampled. `bytes` is the weight volume the launch reads.
inline unsigned long long * mmvq_clock_probe_slot(
        const int dev, const char * type_name, const uint32_t ncols_x, const uint32_t ncols_dst,
        const size_t bytes) {
    auto & state = mmvq_clock_probe();
    if (! state.enabled) {
        return nullptr;
    }
    mmvq_clock_probe_ring & ring = state.rings[dev];
    ring.launches  += 1;
    ring.bytes_all += bytes;
    if (ring.dumped || ring.written >= state.capacity) {
        return nullptr;
    }
    const size_t idx = state.launch_idx++;
    if (idx % (size_t) state.stride != 0) {
        return nullptr;
    }
    ring.meta.push_back({ type_name, ncols_x, ncols_dst, bytes });
    return ring.d_buf + ring.written * MMVQ_CLOCK_PROBE_SLOTS;
}

inline void mmvq_clock_probe_maybe_dump(const int dev);

inline void mmvq_clock_probe_after_launch(const int dev, cudaStream_t stream) {
    auto & state = mmvq_clock_probe();
    if (! state.enabled) {
        return;
    }
    mmvq_clock_probe_ring & ring = state.rings[dev];
    if (ring.written < state.capacity) {
        ring.written += 1;
    }
    // Never dump while a capture is active: the memcpy below would invalidate
    // the graph being recorded. The ring simply fills later instead.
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
    mmvq_clock_probe_maybe_dump(dev);
}

// Dumps a device ring once it is full. One synchronization happens here, once
// per run, outside the measured phase.
inline void mmvq_clock_probe_maybe_dump(const int dev) {
    auto & state = mmvq_clock_probe();
    if (! state.enabled) {
        return;
    }
    mmvq_clock_probe_ring & ring = state.rings[dev];
    if (ring.dumped || ring.written < state.capacity || ring.written == 0) {
        return;
    }
    ring.dumped = true;

    const size_t nsamples = std::min(ring.written, ring.meta.size());
    std::vector<unsigned long long> host(state.capacity * MMVQ_CLOCK_PROBE_SLOTS, 0);
    if (cudaMemcpy(host.data(), ring.d_buf,
                   state.capacity * MMVQ_CLOCK_PROBE_SLOTS * sizeof(unsigned long long),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        GGML_LOG_INFO("MMVQ_CLOCK: dev=%d copy failed\n", dev);
        return;
    }

    struct group_t {
        std::string type_name;
        uint32_t    ncols_x   = 0;
        uint32_t    ncols_dst = 0;
        std::vector<double> cyc;
        std::vector<double> bytes;
    };
    std::vector<group_t> groups;
    double sum_cycles = 0.0;
    double sum_bytes  = 0.0;
    size_t valid      = 0;

    for (size_t i = 0; i < nsamples; ++i) {
        const unsigned long long * s = host.data() + i * MMVQ_CLOCK_PROBE_SLOTS;
        const auto & meta = ring.meta[i];
        if (s[1] <= s[0]) {
            continue;
        }
        const double cyc   = (double) (s[1] - s[0]);
        const double bytes = (double) meta.bytes;
        sum_cycles += cyc;
        sum_bytes  += bytes;
        valid      += 1;

        auto it = std::find_if(groups.begin(), groups.end(), [&](const group_t & g) {
            return g.type_name == meta.type_name && g.ncols_x == meta.ncols_x
                && g.ncols_dst == meta.ncols_dst;
        });
        if (it == groups.end()) {
            groups.push_back({ meta.type_name, meta.ncols_x, meta.ncols_dst, {}, {} });
            it = groups.end() - 1;
        }
        it->cyc.push_back(cyc);
        it->bytes.push_back(bytes);
    }

    if (valid == 0) {
        GGML_LOG_INFO("MMVQ_CLOCK: dev=%d no valid samples\n", dev);
        return;
    }

    const double us_per_cycle = state.cycles_per_us > 0.0 ? 1.0 / state.cycles_per_us : 0.0;
    const double us_sampled   = sum_cycles * us_per_cycle;
    GGML_LOG_INFO("MMVQ_CLOCK_TOTAL: dev=%d launches=%llu sampled=%zu bytes_all=%zu bytes_sampled=%.0f "
                  "us_sampled=%.1f gbps_sampled=%.1f cyc_per_byte_total=%.5f\n",
                  dev, ring.launches, valid, ring.bytes_all, sum_bytes, us_sampled,
                  us_sampled > 0.0 ? sum_bytes / 1000.0 / us_sampled : 0.0,
                  sum_bytes > 0.0 ? sum_cycles / sum_bytes : 0.0);

    for (const auto & g : groups) {
        if (g.cyc.empty()) {
            continue;
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double cyc_med   = med(g.cyc);
        const double bytes_med = med(g.bytes);
        const double us_med    = cyc_med * us_per_cycle;
        GGML_LOG_INFO("MMVQ_CLOCK: dev=%d type=%s K=%u tokens=%u n=%zu cyc_med=%.0f us_med=%.3f "
                      "gbps=%.1f cyc_per_byte=%.5f\n",
                      dev, g.type_name.c_str(), g.ncols_x, g.ncols_dst, g.cyc.size(),
                      cyc_med, us_med,
                      us_med > 0.0 ? bytes_med / 1000.0 / us_med : 0.0,
                      bytes_med > 0.0 ? cyc_med / bytes_med : 0.0);
    }
}
