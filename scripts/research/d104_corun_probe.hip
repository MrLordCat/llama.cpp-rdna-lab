// D104 G15: is the split's per-byte loss caused by CO-RUNNING the two cards?
//
// Context. The dual 50/50 layer split costs ~13% single-stream decode, and every
// event-window and in-kernel measurement points at device work being slower per
// byte in the split than in solo (D104 7.9, 7.20). Co-running itself has never
// been isolated: the two-server contention test (7.18) ran two *full* models and
// found nothing, and the duty probe (7.15/7.17) ran one card with the other
// idle.
//
// Method - deliberately queue-free, because a deep launch queue makes the
// in-kernel watcher measure SM-slot waiting instead of memory time:
//   solo    : one stage at a time on one card, drained between stages.
//   corun   : one stage on each card in flight at the same time.
// Stage size matches the real lane: ~2 GB per launch, four launches per arm
// (~8 GB, the weight bytes one card reads per decode token in the split).
//
// What the numbers mean:
//   cycles/byte = f_sm / bandwidth, so a rise in corun vs solo on the same card
//   is cross-card interference on the memory path; an unchanged cycles/byte is
//   "co-running is free" and the split loss must come from something else
//   (stage boundaries, host serialization, clock state).
//
// Build (same toolchain as the production ROCm target; the MSVC STL must be the
// 14.44 headers, newer STL makes __clang_hip_cmath.h fail to compile):
//   "C:\Program Files\AMD\ROCm\7.2\bin\clang++.exe" -x c++ -O3 -DNDEBUG
//     -std=gnu++17 -D_DLL -D_MT -Xclang --dependent-lib=msvcrt
//     -D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00 -D_CRT_SECURE_NO_WARNINGS -DGGML_USE_HIP
//     -x hip --offload-arch=gfx1201 -funsafe-math-optimizations -ffast-math
//     -fno-finite-math-only
//     -I"C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.44.35207/include"
//     -ID:/GitHub/llama.cpp-with-GUI/ggml/src/ggml-cuda -ID:/GitHub/llama.cpp-with-GUI/ggml/src
//     -ID:/GitHub/llama.cpp-with-GUI/ggml/include
//     -isystem "C:/Program Files/AMD/ROCm/7.2/include"
//     scripts/research/d104_corun_probe.hip -o build_logs/d104-corun-probe.exe
//
// Usage: d104-corun-probe.exe [rows_per_launch] [launches_per_arm] [reps]

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vecdotq.cuh"

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using vec_dot_t = float (*)(const void *, const block_q8_1 *, const int &, const int &);

// Faithful copy of the mmvq.cu ncols_dst == 1 non-fused loop (RDNA4 table:
// rows_per_cuda_block == 1) plus the per-launch watcher from the duty probe.
// `clock64()` is per-SM, so both timestamps come from block 0 on one SM.
template <vec_dot_t DOT, int QK, int QI, int VDR, int NWARPS>
__global__ void __launch_bounds__(NWARPS*32, 1) vecdot_loop_kernel_ts(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t row_start,
        float * __restrict__ dst, uint64_t * __restrict__ ts_out) {
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = VDR * NWARPS * warp_size / QI;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = (int) row_start + blockIdx.x;
    const int blocks_per_row_x = ncols_x / QK;
    const int kbx_offset = row0 * stride_row_x;

    const bool watch = (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0);
    const uint64_t c0 = watch ? clock64() : 0ull;

    float acc = 0.0f;
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK / QK8_1);
        const int kqs = VDR * (tid % (QI / VDR));
        acc += DOT(vx, &vy[kby], kbx_offset + kbx, kqs);
    }
    if (acc == 12345.678f) {
        dst[row0] = acc;
    }

    if (watch) {
        volatile uint64_t * finish = (volatile uint64_t *) &ts_out[3];
        while (*finish == 0ull) {
            // spin until the highest-index block publishes its finish
        }
        ts_out[0] = c0;
        ts_out[1] = clock64();
    } else if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == gridDim.x - 1) {
        __threadfence();
        ts_out[3] = 1ull;
    }
}

// Pure-ALU spin kernel: measures the SM clock without touching memory. Compared
// solo vs corun it separates "the cards share a memory path" (cycles/iteration
// unchanged) from "the cards share a power budget and the SM clock drops"
// (cycles/iteration rises with wall time).
__global__ void __launch_bounds__(256, 1) spin_kernel(const uint64_t iters, uint64_t * __restrict__ out) {
    const uint64_t start = clock64();
    uint64_t acc = (uint64_t) (threadIdx.x + blockIdx.x) * 2654435761ull;
    for (uint64_t i = 0; i < iters; ++i) {
        acc = acc * 6364136223846793005ull + 1442695040888963407ull;
    }
    const uint64_t end = clock64();
    if (acc == 0x123456789ull && threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = end - start;
        out[1] = iters;
    }
}

static inline uint16_t f32_to_f16_bits(const float f) {
    const __half h = __float2half(f);
    uint16_t out = 0;
    memcpy(&out, &h, 2);
    return out;
}

static void fill_host(void * buf, const size_t bytes, const int block_bytes) {
    uint8_t * p = (uint8_t *) buf;
    uint32_t s = 12345u;
    for (size_t i = 0; i < bytes; ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (uint8_t) (s >> 24);
    }
    for (size_t off = 0; off + (size_t) block_bytes <= bytes; off += (size_t) block_bytes) {
        const uint16_t d = f32_to_f16_bits(0.02f + 0.001f * (float) ((off / (size_t) block_bytes) % 17));
        memcpy(p + off, &d, sizeof(d));
        if (block_bytes >= 4) {
            memcpy(p + off + 2, &d, sizeof(d));
        }
    }
}

constexpr int QK = 256, QI = 32, VDR = 2, NWARPS = 8;
constexpr unsigned NCOLS_X = 5120;
constexpr uint64_t SPIN_ITERS = 3000000ull;

struct dev_ctx {
    int          dev      = -1;
    hipStream_t  stream   = nullptr;
    void *       vx       = nullptr;
    block_q8_1 * vy       = nullptr;
    float *      dst      = nullptr;
    uint64_t *   ts       = nullptr;      // 4 slots per launch
    uint64_t *   ts_host  = nullptr;
    unsigned     launches = 0;
};

static void dev_init(dev_ctx & c, const int dev, const unsigned nrows, const unsigned blocks_per_row,
                     const size_t row_bytes, const unsigned launches) {
    c.dev      = dev;
    c.launches = launches;
    HIP_OK(hipSetDevice(dev));
    HIP_OK(hipStreamCreateWithFlags(&c.stream, hipStreamNonBlocking));
    HIP_OK(hipMalloc(&c.vx, (size_t) nrows * row_bytes));
    HIP_OK(hipMalloc(&c.vy, (blocks_per_row * (size_t) (QK / QK8_1) + 32) * sizeof(block_q8_1)));
    HIP_OK(hipMalloc(&c.dst, (size_t) nrows * sizeof(float)));
    HIP_OK(hipMalloc(&c.ts, launches * 4 * sizeof(uint64_t)));
    HIP_OK(hipHostMalloc(&c.ts_host, launches * 4 * sizeof(uint64_t), hipHostMallocDefault));
    memset(c.ts_host, 0, launches * 4 * sizeof(uint64_t));

    std::vector<uint8_t> host((size_t) nrows * row_bytes);
    fill_host(host.data(), host.size(), 176);
    HIP_OK(hipMemcpy(c.vx, host.data(), host.size(), hipMemcpyHostToDevice));

    std::vector<block_q8_1> y(blocks_per_row * (size_t) (QK / QK8_1) + 32);
    for (auto & b : y) {
        b.ds = f32_to_f16_bits(0.5f);
        memset(b.qs, 1, sizeof(b.qs));
    }
    HIP_OK(hipMemcpy(c.vy, y.data(), y.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));
}

// The finish flag is zeroed in-stream before every launch, so the watcher of
// launch k cannot observe launch k-1's flag.
static void enqueue(dev_ctx & c, const int which, const unsigned row_start, const unsigned rows_per_launch,
                    const unsigned blocks_per_row) {
    uint64_t * ts = c.ts + (size_t) which * 4;
    HIP_OK(hipMemsetAsync(ts + 3, 0, sizeof(uint64_t), c.stream));
    const dim3 block(32, NWARPS);
    vecdot_loop_kernel_ts<vec_dot_q5_K_q8_1, QK, QI, VDR, NWARPS><<<dim3(rows_per_launch), block, 0, c.stream>>>(
        c.vx, c.vy, NCOLS_X, blocks_per_row, row_start, c.dst, ts);
}

struct arm_result {
    double span_cycles = 0.0;   // sum of per-launch watcher spans
    double bytes       = 0.0;
    double wall_ms     = 0.0;
    int    valid       = 0;
};

static void adopt(dev_ctx & c, arm_result & r) {
    HIP_OK(hipStreamSynchronize(c.stream));
    HIP_OK(hipMemcpy(c.ts_host, c.ts, c.launches * 4 * sizeof(uint64_t), hipMemcpyDeviceToHost));
    r.span_cycles = 0.0;
    r.valid = 0;
    for (unsigned i = 0; i < c.launches; ++i) {
        const uint64_t c0 = c.ts_host[i * 4 + 0];
        const uint64_t c1 = c.ts_host[i * 4 + 1];
        if (c1 > c0) {
            r.span_cycles += (double) (c1 - c0);
            r.valid += 1;
        }
    }
}

int main(int argc, char ** argv) {
    const unsigned rows_per_launch = argc > 1 ? (unsigned) atoi(argv[1]) : 600000u;
    const unsigned launches        = argc > 2 ? (unsigned) atoi(argv[2]) : 4u;
    const int      reps            = argc > 3 ? atoi(argv[3]) : 3;

    const unsigned blocks_per_row = NCOLS_X / QK;
    const size_t   row_bytes      = (size_t) blocks_per_row * 176;   // q5_K block = 176 B
    const unsigned nrows          = rows_per_launch * launches;

    printf("rows/launch=%u  launches/arm=%u  reps=%d\n", rows_per_launch, launches, reps);
    printf("bytes/launch=%.3f GB  bytes/arm/device=%.2f GB  row_bytes=%zu\n\n",
           (double) rows_per_launch * row_bytes / 1e9,
           (double) nrows * row_bytes / 1e9, row_bytes);

    dev_ctx d0, d1;
    dev_init(d0, 0, nrows, blocks_per_row, row_bytes, launches);
    dev_init(d1, 1, nrows, blocks_per_row, row_bytes, launches);

    hipDeviceProp_t p0, p1;
    HIP_OK(hipGetDeviceProperties(&p0, 0));
    HIP_OK(hipGetDeviceProperties(&p1, 1));
    printf("dev0: %s  SMs=%d\n", p0.name, p0.multiProcessorCount);
    printf("dev1: %s  SMs=%d\n\n", p1.name, p1.multiProcessorCount);

    const double bytes_per_launch = (double) rows_per_launch * row_bytes;

    // warmup: one stage per card, then drain
    for (int which = 0; which < 2; ++which) {
        dev_ctx & c = (which == 0) ? d0 : d1;
        HIP_OK(hipSetDevice(c.dev));
        enqueue(c, 0, 0, rows_per_launch, blocks_per_row);
        arm_result r; r.bytes = bytes_per_launch; adopt(c, r);
    }

    printf("%-12s %-4s %-7s %-13s %-11s %-10s %-9s\n",
           "arm", "card", "valid", "cycles", "cyc/byte", "ms/GB", "GB/s");
    printf("%s\n", std::string(78, '-').c_str());

    double solo_cyc_per_byte[2] = {0.0, 0.0};

    for (int rep = 0; rep < reps; ++rep) {
        // ---------- solo: one card runs its whole arm alone ----------
        for (int which = 0; which < 2; ++which) {
            dev_ctx & c = (which == 0) ? d0 : d1;
            HIP_OK(hipSetDevice(c.dev));
            const auto t0 = std::chrono::steady_clock::now();
            for (unsigned k = 0; k < launches; ++k) {
                enqueue(c, k, k * rows_per_launch, rows_per_launch, blocks_per_row);
                HIP_OK(hipStreamSynchronize(c.stream));   // keep the queue empty
            }
            arm_result r;
            r.wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            HIP_OK(hipSetDevice(c.dev));
            adopt(c, r);
            r.bytes = bytes_per_launch * (double) launches;
            const double cpb = r.span_cycles / r.bytes;
            if (rep == 0) {
                solo_cyc_per_byte[which] = cpb;
            }
            printf("%-12s %-4d %-7d %-13.3e %-11.6f %-10.4f %-9.1f\n",
                   "solo", c.dev, r.valid, r.span_cycles, cpb,
                   r.wall_ms / (r.bytes / 1e9), r.bytes / 1e9 / (r.wall_ms / 1e3));
        }

        // ---------- alt: the real split's structure - the cards take turns ----------
        {
            HIP_OK(hipSetDevice(0));
            HIP_OK(hipStreamSynchronize(d0.stream));
            HIP_OK(hipSetDevice(1));
            HIP_OK(hipStreamSynchronize(d1.stream));
            const auto t0 = std::chrono::steady_clock::now();
            for (unsigned k = 0; k < launches; ++k) {
                HIP_OK(hipSetDevice(0));
                enqueue(d0, k, k * rows_per_launch, rows_per_launch, blocks_per_row);
                HIP_OK(hipStreamSynchronize(d0.stream));
                HIP_OK(hipSetDevice(1));
                enqueue(d1, k, k * rows_per_launch, rows_per_launch, blocks_per_row);
                HIP_OK(hipStreamSynchronize(d1.stream));
            }
            arm_result r0, r1;
            r0.wall_ms = r1.wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            HIP_OK(hipSetDevice(0));
            adopt(d0, r0);
            HIP_OK(hipSetDevice(1));
            adopt(d1, r1);
            r0.bytes = r1.bytes = bytes_per_launch * (double) launches;
            for (int which = 0; which < 2; ++which) {
                arm_result & r = (which == 0) ? r0 : r1;
                const double cpb = r.span_cycles / r.bytes;
                printf("%-12s %-4d %-7d %-13.3e %-11.6f %-10.4f %-9.1f   x%.3f vs solo\n",
                       "alt", which, r.valid, r.span_cycles, cpb,
                       r.wall_ms / (r.bytes / 1e9), r.bytes / 1e9 / (r.wall_ms / 1e3),
                       cpb / solo_cyc_per_byte[which]);
            }
        }

        // ---------- corun: the two cards run the same arms at the same time ----------
        {
            HIP_OK(hipSetDevice(0));
            HIP_OK(hipStreamSynchronize(d0.stream));
            HIP_OK(hipSetDevice(1));
            HIP_OK(hipStreamSynchronize(d1.stream));
            const auto t0 = std::chrono::steady_clock::now();
            for (unsigned k = 0; k < launches; ++k) {
                HIP_OK(hipSetDevice(0));
                enqueue(d0, k, k * rows_per_launch, rows_per_launch, blocks_per_row);
                HIP_OK(hipSetDevice(1));
                enqueue(d1, k, k * rows_per_launch, rows_per_launch, blocks_per_row);
                HIP_OK(hipStreamSynchronize(d0.stream));   // stage k of both cards is in flight
                HIP_OK(hipStreamSynchronize(d1.stream));
            }
            arm_result r0, r1;
            r0.wall_ms = r1.wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            HIP_OK(hipSetDevice(0));
            adopt(d0, r0);
            HIP_OK(hipSetDevice(1));
            adopt(d1, r1);
            r0.bytes = r1.bytes = bytes_per_launch * (double) launches;
            for (int which = 0; which < 2; ++which) {
                arm_result & r = (which == 0) ? r0 : r1;
                const double cpb = r.span_cycles / r.bytes;
                printf("%-12s %-4d %-7d %-13.3e %-11.6f %-10.4f %-9.1f   x%.3f vs solo\n",
                       "corun", which, r.valid, r.span_cycles, cpb,
                       r.wall_ms / (r.bytes / 1e9), r.bytes / 1e9 / (r.wall_ms / 1e3),
                       cpb / solo_cyc_per_byte[which]);
            }
        }

        // ---------- spin: SM clock of the two cards, solo vs concurrent ----------
        {
            for (int which = 0; which < 2; ++which) {
                dev_ctx & c = (which == 0) ? d0 : d1;
                HIP_OK(hipSetDevice(c.dev));
                HIP_OK(hipStreamSynchronize(c.stream));
                const auto t0 = std::chrono::steady_clock::now();
                spin_kernel<<<dim3(32 * 4), dim3(256), 0, c.stream>>>(SPIN_ITERS, c.ts);
                HIP_OK(hipStreamSynchronize(c.stream));
                const double wall = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                uint64_t host[2] = {0, 0};
                HIP_OK(hipMemcpy(host, c.ts, 2 * sizeof(uint64_t), hipMemcpyDeviceToHost));
                printf("%-12s %-4d %-7s %-13llu %-11.6f %-10.2f %-9.2f GHz\n",
                       "spin", c.dev, "-", (unsigned long long) host[0],
                       (double) host[0] / (double) SPIN_ITERS, wall,
                       (double) host[0] / (wall * 1e6));
            }
            HIP_OK(hipSetDevice(0));
            HIP_OK(hipStreamSynchronize(d0.stream));
            HIP_OK(hipSetDevice(1));
            HIP_OK(hipStreamSynchronize(d1.stream));
            const auto t0 = std::chrono::steady_clock::now();
            HIP_OK(hipSetDevice(0));
            spin_kernel<<<dim3(32 * 4), dim3(256), 0, d0.stream>>>(SPIN_ITERS, d0.ts);
            HIP_OK(hipSetDevice(1));
            spin_kernel<<<dim3(32 * 4), dim3(256), 0, d1.stream>>>(SPIN_ITERS, d1.ts);
            HIP_OK(hipStreamSynchronize(d0.stream));
            HIP_OK(hipStreamSynchronize(d1.stream));
            const double wall_both = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            for (int which = 0; which < 2; ++which) {
                dev_ctx & c = (which == 0) ? d0 : d1;
                HIP_OK(hipSetDevice(c.dev));
                uint64_t host[2] = {0, 0};
                HIP_OK(hipMemcpy(host, c.ts, 2 * sizeof(uint64_t), hipMemcpyDeviceToHost));
                printf("%-12s %-4d %-7s %-13llu %-11.6f %-10.2f %-9.2f GHz\n",
                       "spin_corun", c.dev, "-", (unsigned long long) host[0],
                       (double) host[0] / (double) SPIN_ITERS, wall_both,
                       (double) host[0] / (wall_both * 1e6));
            }
        }
    }

    HIP_OK(hipSetDevice(0));
    HIP_OK(hipFree(d0.vx)); HIP_OK(hipFree(d0.vy)); HIP_OK(hipFree(d0.dst)); HIP_OK(hipFree(d0.ts));
    HIP_OK(hipFreeHost(d0.ts_host)); HIP_OK(hipStreamDestroy(d0.stream));
    HIP_OK(hipSetDevice(1));
    HIP_OK(hipFree(d1.vx)); HIP_OK(hipFree(d1.vy)); HIP_OK(hipFree(d1.dst)); HIP_OK(hipFree(d1.ts));
    HIP_OK(hipFreeHost(d1.ts_host)); HIP_OK(hipStreamDestroy(d1.stream));
    printf("\nprobe done\n");
    return 0;
}
