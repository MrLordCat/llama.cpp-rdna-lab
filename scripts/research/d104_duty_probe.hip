// D104 option-2 probe: does an idle gap between two streaming stages make the
// next stage slower than the same bytes streamed back-to-back?
//
// Why: the dual-ROCm layer split turns one 21 ms solo graph into two ~14 ms
// stages per token, with each card idle for roughly the other card's stage.
// D104 measured that a 3000-node stage costs ~7.0 us/node against 5.82 us/node
// for the 3656-node solo graph, and that the deficit does NOT shrink when two
// tokens share a decode step (np=2: 0.885 -> 0.883 of solo). This probe tests
// the remaining cheap explanation: clock/power-state sensitivity to the idle
// gap, i.e. does work that resumes after an idle period run at a lower rate?
//
// Method: allocate `total_gb` of real q5_K blocks, stream them with the exact
// mul_mat_vec_q loop (same body as production, real vec_dot from vecdotq.cuh)
// in `chunks` equal groups, and optionally insert a host-synchronized idle gap
// between groups. Per-chunk events give the rate of each group.
//
//   - if late chunks after a 6-12 ms gap run measurably slower than a
//     contiguous run, part of the split deficit is a duty-cycle/clock effect;
//   - if every chunk holds the same rate, the split deficit is not explainable
//     by idleness alone and the next gate is per-kernel counters or a longer
//     segmentation chain.
//
// Build (same toolchain as the production ROCm target):
//   "C:\Program Files\AMD\ROCm\7.2\bin\clang++.exe" -x hip --offload-arch=gfx1201
//     -O3 -DNDEBUG -std=gnu++17 -D__HIP_PLATFORM_AMD__=1 -DGGML_USE_HIP
//     -I ggml/src/ggml-cuda -I ggml/src -I ggml/include
//     -isystem "C:/Program Files/AMD/ROCm/7.2/include"
//     -funsafe-math-optimizations -ffast-math -fno-finite-math-only
//     scripts/research/d104_duty_probe.hip -o build_logs/d104-duty-probe.exe
//
// Usage: d104-duty-probe.exe [device] [total_gb] [chunks] [gap_us_csv] [reps] [sync_mode]
//
// sync_mode 1 (default): drain the stream with hipStreamSynchronize, then sleep
//   - the GPU really goes idle. This models one card waiting for the other.
// sync_mode 0: sleep on the host while the next chunk is already queued, so the
//   device never idles. This is the control for "the sleep itself is harmless".
// The gap is applied before EVERY chunk, so all chunks are in the same state
// and a duty cycle `chunk_ms / (chunk_ms + gap_ms)` can be derived.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vecdotq.cuh"

#ifdef D104_MXFP4
#define D104_TEST_DOT vec_dot_mxfp4_q8_1
#else
#define D104_TEST_DOT vec_dot_q5_K_q8_1
#endif

#ifdef D104_MXFP4
__global__ void tiny_activation_kernel(float * x) {
    if (threadIdx.x == 0) {
        x[0] = x[0] * 1.000001f + 1.0f;
    }
}
#endif

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using vec_dot_t = float (*)(const void *, const block_q8_1 *, const int &, const int &);

// Faithful copy of the mmvq.cu ncols_dst == 1 non-fused loop (RDNA4 table:
// rows_per_cuda_block == 1), so the byte stream and instruction mix match the
// real decode kernels.
template <vec_dot_t DOT, int QK, int QI, int VDR, int NWARPS>
__global__ void __launch_bounds__(NWARPS*32, 1) vecdot_loop_kernel(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t row_start,
        float * __restrict__ dst) {
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = VDR * NWARPS * warp_size / QI;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = (int) row_start + blockIdx.x;
    const int blocks_per_row_x = ncols_x / QK;
    const int kbx_offset = row0 * stride_row_x;

    float acc = 0.0f;
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK / QK8_1);
        const int kqs = VDR * (tid % (QI / VDR));
        acc += DOT(vx, &vy[kby], kbx_offset + kbx, kqs);
    }
    if (acc == 12345.678f) {
        dst[row0] = acc;
    }
}

static inline uint16_t f32_to_f16_bits(const float f) {
    const __half h = __float2half(f);
    uint16_t out = 0;
    memcpy(&out, &h, 2);
    return out;
}

// SM cycle counter. ROCm 7.2 on gfx1201 does not expose `s_memrealtime`
// ("needs target feature s-memrealtime", the target attribute is ignored), so
// the clock is derived as cycles / host-wall, with the idle gap kept outside
// the measured interval. cycles/byte is the separate resource signature:
// `f_sm / bandwidth` - up means the memory rate dropped, down means the clock
// dropped.
// Same loop as vecdot_loop_kernel, plus a per-launch cycle span written by one
// watch block. ts_out has 4 slots per launch: [0] start, [1] end, [2] unused,
// [3] finish flag. `clock64()` is a PER-SM counter, so only the watch block
// (block 0) takes timestamps: it spins on the flag published by the
// highest-index block, which keeps both ends on the same SM. The host zeroes
// the flag before each launch.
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

static void fill_host(void * buf, const size_t bytes, const int block_bytes) {
    uint8_t * p = (uint8_t *) buf;
    uint32_t s = 12345u;
    for (size_t i = 0; i < bytes; ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (uint8_t) (s >> 24);
    }
    for (size_t off = 0; off + (size_t) block_bytes <= bytes; off += (size_t) block_bytes) {
#ifdef D104_MXFP4
        p[off] = 127;  // E8M0 scale of approximately one; keep random packed values.
#else
        const uint16_t d = f32_to_f16_bits(0.02f + 0.001f * (float) ((off / (size_t) block_bytes) % 17));
        memcpy(p + off, &d, sizeof(d));
        if (block_bytes >= 4) {
            memcpy(p + off + 2, &d, sizeof(d));
        }
#endif
    }
}

struct timing_t {
    std::vector<double> chunk_ms;
    double total_ms = 0.0;
    double wall_ms = 0.0;
    double submit_ms = 0.0;   // host cost of record+launch, median over chunks
    double spin_ms = 0.0;     // measured duration of the idle gaps in this run
};

// One measured run: `chunks` groups of equal rows. With sync_mode = 1 the
// stream is drained and the host sleeps `gap_us` before every chunk (real GPU
// idle); with sync_mode = 0 the host only sleeps, so the queue stays full.
template <vec_dot_t DOT, int QK, int QI, int VDR, int NWARPS>
static timing_t run_once(const void * d_vx, const block_q8_1 * d_vy, float * d_dst,
                         const unsigned ncols_x, const unsigned stride_row_x, const unsigned nrows,
                         const int chunks, const int gap_us, const int sync_mode) {
    const unsigned rows_per_chunk = nrows / (unsigned) chunks;
    const dim3 block(32, NWARPS);

    std::vector<hipEvent_t> ev((size_t) chunks + 1);
    for (auto & e : ev) {
        HIP_OK(hipEventCreate(&e));
    }

    timing_t out;
    const auto wall_start = std::chrono::steady_clock::now();
    double spin_ms = 0.0;
    std::vector<double> submit_ms;
    for (int c = 0; c < chunks; ++c) {
        if (gap_us > 0) {
            if (sync_mode == 1) {
                HIP_OK(hipStreamSynchronize(0));
            }
            // Busy wait: std::this_thread::sleep_for on Windows rounds up to the
            // ~15.6 ms timer tick, which would land inside the measured window.
            const auto spin_start = std::chrono::steady_clock::now();
            const auto deadline = spin_start + std::chrono::microseconds(gap_us);
            while (std::chrono::steady_clock::now() < deadline) {
            }
            spin_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - spin_start).count();
        }
        const auto submit_start = std::chrono::steady_clock::now();
        HIP_OK(hipEventRecord(ev[(size_t) c], 0));
        vecdot_loop_kernel<DOT, QK, QI, VDR, NWARPS><<<dim3(rows_per_chunk), block>>>(
            d_vx, d_vy, ncols_x, stride_row_x, (unsigned) c * rows_per_chunk, d_dst);
        HIP_OK(hipEventRecord(ev[(size_t) c + 1], 0));
        submit_ms.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - submit_start).count());
    }
    HIP_OK(hipEventSynchronize(ev[(size_t) chunks]));
    out.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    out.spin_ms = spin_ms;
    std::sort(submit_ms.begin(), submit_ms.end());
    out.submit_ms = submit_ms[submit_ms.size() / 2];;
    for (int c = 0; c < chunks; ++c) {
        float ms = 0.0f;
        HIP_OK(hipEventElapsedTime(&ms, ev[(size_t) c], ev[(size_t) c + 1]));
        out.chunk_ms.push_back((double) ms);
    }
    float total = 0.0f;
    HIP_OK(hipEventElapsedTime(&total, ev[0], ev[(size_t) chunks]));
    out.total_ms = (double) total;
    for (auto & e : ev) {
        HIP_OK(hipEventDestroy(e));
    }
    return out;
}

int main(int argc, char ** argv) {
    const int device = argc > 1 ? atoi(argv[1]) : 0;
    const double total_gb = argc > 2 ? strtod(argv[2], nullptr) : 8.0;
    const int chunks = argc > 3 ? atoi(argv[3]) : 2;
    const char * gap_csv = argc > 4 ? argv[4] : "0,500,2000,6000,12000";
    const int reps = argc > 5 ? atoi(argv[5]) : 5;
    const int sync_mode = argc > 6 ? atoi(argv[6]) : 1;
    const bool debug_sequence = argc > 7 ? atoi(argv[7]) != 0 : false;

    HIP_OK(hipSetDevice(device));

#ifdef D104_MXFP4
    // Production MXFP4 MMVQ vec_dot: K=5120, 160 blocks/row, 17 B/block.
    constexpr int QK = 32, QI = 4, VDR = 2, NWARPS = 8;
    constexpr int block_bytes = 17;
#else
    // q5_K shape from the D138 census: K = 5120, 20 blocks/row, 176 B/block.
    constexpr int QK = 256, QI = 32, VDR = 2, NWARPS = 8;
    constexpr int block_bytes = 176;
#endif
    const unsigned ncols_x = 5120;
    const unsigned blocks_per_row = ncols_x / QK;
    const size_t row_bytes = (size_t) blocks_per_row * block_bytes;

    const unsigned nrows = (unsigned) ((total_gb * 1e9) / (double) row_bytes);
    const size_t weight_bytes = (size_t) nrows * row_bytes;

    hipDeviceProp_t prop;
    HIP_OK(hipGetDeviceProperties(&prop, device));
    printf("device %d: %s  SMs=%d  mem=%.1f GB  memclock=%.0f MHz\n",
           device, prop.name, prop.multiProcessorCount,
           (double) prop.totalGlobalMem / 1e9, (double) prop.memoryClockRate / 1000.0);
    printf("buffer=%.2f GB  rows=%u  row_bytes=%zu  chunks=%d  reps=%d  sync_mode=%d\n\n",
           (double) weight_bytes / 1e9, nrows, row_bytes, chunks, reps, sync_mode);

    void * d_vx = nullptr;
    block_q8_1 * d_vy = nullptr;
    float * d_dst = nullptr;
    HIP_OK(hipMalloc(&d_vx, weight_bytes));
    HIP_OK(hipMalloc(&d_vy, (blocks_per_row * (size_t) (QK / QK8_1) + 32) * sizeof(block_q8_1)));
    HIP_OK(hipMalloc(&d_dst, (size_t) nrows * sizeof(float)));

    std::vector<uint8_t> host(weight_bytes);
    fill_host(host.data(), weight_bytes, block_bytes);
    HIP_OK(hipMemcpy(d_vx, host.data(), weight_bytes, hipMemcpyHostToDevice));
    std::vector<block_q8_1> y(blocks_per_row * (size_t) (QK / QK8_1) + 32);
    for (auto & b : y) {
        b.ds = f32_to_f16_bits(0.5f);
        memset(b.qs, 1, sizeof(b.qs));
    }
    HIP_OK(hipMemcpy(d_vy, y.data(), y.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));

    // warmup
    for (int i = 0; i < 2; ++i) {
        run_once<D104_TEST_DOT, QK, QI, VDR, NWARPS>(
            d_vx, d_vy, d_dst, ncols_x, blocks_per_row, nrows, 1, 0, sync_mode);
    }

    printf("%-10s %-8s %-11s %-11s %-9s %-9s %-11s %-11s\n",
           "gap_us", "duty", "chunk min", "chunk med", "GB/s", "med/min", "wall ms", "kernel ms/ch");
    std::vector<std::string> gap_tokens;
    for (const char * p = gap_csv; *p != '\0';) {
        const char * comma = strchr(p, ',');
        gap_tokens.emplace_back(p, comma ? (size_t) (comma - p) : strlen(p));
        if (!comma) {
            break;
        }
        p = comma + 1;
    }

    double baseline_rate = 0.0;
    for (const auto & token : gap_tokens) {
        const int gap_us = atoi(token.c_str());
        std::vector<double> chunk_ms, total_ms, wall_ms, submit_ms;
        double spin_sum = 0.0;
        for (int rep = 0; rep < reps; ++rep) {
            const timing_t t = run_once<D104_TEST_DOT, QK, QI, VDR, NWARPS>(
                d_vx, d_vy, d_dst, ncols_x, blocks_per_row, nrows, chunks, gap_us, sync_mode);
            if (t.chunk_ms.empty()) {
                continue;
            }
            // Skip the first chunk of each rep: it follows the previous rep's
            // tail rather than a controlled gap when gap_us == 0.
            for (size_t c = (gap_us > 0 ? 0 : 1); c < t.chunk_ms.size(); ++c) {
                chunk_ms.push_back(t.chunk_ms[c]);
            }
            total_ms.push_back(t.total_ms);
            wall_ms.push_back(t.wall_ms);
            submit_ms.push_back(t.submit_ms);
            spin_sum += t.spin_ms;
            if (debug_sequence && rep == 0) {
                printf("  seq(gap=%d):", gap_us);
                for (double ms : t.chunk_ms) {
                    printf(" %.3f", ms);
                }
                printf("  wall=%.3f\n", t.wall_ms);
            }
        }
        if (chunk_ms.empty()) {
            continue;
        }
        std::sort(chunk_ms.begin(), chunk_ms.end());
        std::sort(total_ms.begin(), total_ms.end());
        std::sort(wall_ms.begin(), wall_ms.end());
        std::sort(submit_ms.begin(), submit_ms.end());
        const double lo = chunk_ms.front();
        const double med = chunk_ms[chunk_ms.size() / 2];
        const double hi = chunk_ms.back();
        const double total = total_ms[total_ms.size() / 2];
        const double wall = wall_ms[wall_ms.size() / 2];
        const double submit = submit_ms[submit_ms.size() / 2];
        const double chunk_gbs = (double) weight_bytes / (double) chunks / med / 1e6;
        const double duty = med / (med + (double) gap_us / 1000.0);
        const double kernel_per_chunk = (wall - spin_sum / (double) reps) / (double) chunks;
        if (gap_us == 0) {
            baseline_rate = chunk_gbs;
        }
        printf("%-10d %-8.2f %-11.3f %-11.3f %-9.1f %-9.3f %-11.3f %-11.3f\n",
               gap_us, duty, lo, med, chunk_gbs, med / lo, wall, kernel_per_chunk);
    }
    if (baseline_rate > 0.0) {
        printf("\nbaseline (gap 0) chunk rate = %.1f GB/s; per-chunk read = %.1f MB\n",
               baseline_rate, (double) weight_bytes / (double) chunks / 1e6);
    }

    // Duty arm at real stage scale: on ONE card, alternate units of ~6.5 ms of
    // streaming work with ~13 ms of idle (the pattern a 50/50 split creates) and
    // compare cycles/byte against the same units run back-to-back. The gap is
    // kept outside the launch, and both timestamps come from one SM, so the
    // number is a pure device signature: up means the memory rate fell, flat
    // means the alternation costs nothing device-side.
    {
        const int units = 8;
        const unsigned rows_per_unit = nrows;           // whole buffer: ~12.9 ms per unit
        const dim3 block(32, NWARPS);
        const double bytes_per_unit = (double) rows_per_unit * (double) row_bytes;

        uint64_t * d_ts = nullptr;
        HIP_OK(hipMalloc(&d_ts, (size_t) units * 4 * sizeof(uint64_t)));
        std::vector<uint64_t> host_ts((size_t) units * 4, 0);

        struct duty_arm_t { const char * name; int gap_us; };
        const duty_arm_t arms[] = {
            {"units back-to-back",        0},
            {"units + 6 ms idle",      6000},
            {"units + 13 ms idle",    13000},
            {"units + 26 ms idle",    26000},
        };

        printf("\n%-24s %-12s %-11s %-12s %-12s\n",
               "duty arm", "cyc/byte", "GB/s", "unit ms med", "vs control");
        double base_cpb = 0.0;
        for (const auto & arm : arms) {
            std::vector<double> cpb, gbs, ms;
            for (int rep = 0; rep < 3; ++rep) {
                for (int u = 0; u < units; ++u) {
                    const size_t slot = (size_t) u * 4;
                    HIP_OK(hipMemset(&d_ts[slot + 3], 0, sizeof(uint64_t)));
                    if (arm.gap_us > 0) {
                        HIP_OK(hipStreamSynchronize(0));
                        const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::microseconds(arm.gap_us);
                        while (std::chrono::steady_clock::now() < deadline) {
                        }
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    vecdot_loop_kernel_ts<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(rows_per_unit), block>>>(
                        d_vx, d_vy, ncols_x, blocks_per_row, 0, d_dst, d_ts + slot);
                    HIP_OK(hipStreamSynchronize(0));
                    const auto t1 = std::chrono::steady_clock::now();
                    const double unit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    HIP_OK(hipMemcpy(host_ts.data() + slot, d_ts + slot, 4 * sizeof(uint64_t),
                                     hipMemcpyDeviceToHost));
                    if (host_ts[slot + 3] == 0ull || host_ts[slot + 1] <= host_ts[slot]) {
                        continue;   // watch block never saw the finish
                    }
                    cpb.push_back((double) (host_ts[slot + 1] - host_ts[slot]) / bytes_per_unit);
                    gbs.push_back(bytes_per_unit / unit_ms / 1e6);
                    ms.push_back(unit_ms);
                }
            }
            if (cpb.empty()) {
                printf("%-24s no samples\n", arm.name);
                continue;
            }
            auto med = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double med_cpb = med(cpb);
            if (base_cpb == 0.0) {
                base_cpb = med_cpb;
            }
            printf("%-24s %-12.6f %-11.1f %-12.2f %-12.3f\n",
                   arm.name, med_cpb, med(gbs), med(ms), med_cpb / base_cpb);
        }
        printf("note: same units, same bytes; 'vs control' > 1 means the idle\n"
               "  separators made the device move bytes less efficiently.\n");
        HIP_OK(hipFree(d_ts));
    }

    // event pairs around a graph replay, and 7.15 showed those absorb a
    // preceding host idle. Before building any in-graph instrumentation, check
    // whether events ENQUEUED INSIDE a captured graph have the same flaw.
    // Graph = [k1, rec(g0), k2, rec(g1)]; k2's time is elapsed(g0, g1), which
    // must be identical whether or not the replay follows a drained+idle queue.
    {
        const unsigned rows_per_half = nrows / 2;
        const dim3 block(32, NWARPS);

        hipGraph_t graph = nullptr;
        hipGraphExec_t gexec = nullptr;
        hipStream_t stream = nullptr;
        HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hipEvent_t g0 = nullptr, g1 = nullptr, h0 = nullptr, h1 = nullptr;
        HIP_OK(hipEventCreate(&g0));
        HIP_OK(hipEventCreate(&g1));
        HIP_OK(hipEventCreate(&h0));
        HIP_OK(hipEventCreate(&h1));
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        vecdot_loop_kernel<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(rows_per_half), block>>>(
            d_vx, d_vy, ncols_x, blocks_per_row, 0, d_dst);
        const hipError_t rec_err = hipEventRecord(g0, stream);
        vecdot_loop_kernel<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(rows_per_half), block>>>(
            d_vx, d_vy, ncols_x, blocks_per_row, rows_per_half, d_dst);
        const hipError_t rec2_err = hipEventRecord(g1, stream);
        HIP_OK(hipStreamEndCapture(stream, &graph));
        hipGraphNode_t captured[8] = { nullptr };
        size_t n_nodes = 8;   // HIP reads this as the array capacity
        (void) hipGraphGetNodes(graph, captured, &n_nodes);
        printf("\ngraph-internal events: hipEventRecord during capture returned %s / %s and produced no\n"
               "  usable timestamp (see scripts/research/d104_capture_probe.hip: the captured graph\n"
               "  holds the two kernel nodes and no event-record node)\n",
               hipGetErrorString(rec_err), hipGetErrorString(rec2_err));
        HIP_OK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        if (n_nodes < 4) {
            printf("  verdict: event-record nodes do not survive capture on this runtime, so no\n"
                   "  per-kernel graph timing can be produced with events. Use in-kernel\n"
                   "  timestamps/byte counters, or build the graph explicitly with\n"
                   "  hipGraphAddEventRecordNode outside stream capture.\n");
        } else {
            printf("\n%-28s %-12s %-12s %-12s\n", "graph event arm", "k2 in-graph ms", "host window ms", "spin ms");
        for (const int gap_us : {0, 6000}) {
            std::vector<double> k2_ms, host_ms, spin_measured;
            for (int rep = 0; rep < 4; ++rep) {
                if (gap_us > 0) {
                    HIP_OK(hipStreamSynchronize(stream));
                    const auto sp0 = std::chrono::steady_clock::now();
                    const auto deadline = sp0 + std::chrono::microseconds(gap_us);
                    while (std::chrono::steady_clock::now() < deadline) {
                    }
                    spin_measured.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - sp0).count());
                }
                HIP_OK(hipEventRecord(h0, stream));
                HIP_OK(hipGraphLaunch(gexec, stream));
                HIP_OK(hipEventRecord(h1, stream));
                HIP_OK(hipEventSynchronize(h1));
                float k2 = 0.0f, win = 0.0f;
                HIP_OK(hipEventElapsedTime(&k2, g0, g1));
                HIP_OK(hipEventElapsedTime(&win, h0, h1));
                k2_ms.push_back((double) k2);
                host_ms.push_back((double) win);
            }
            std::sort(k2_ms.begin(), k2_ms.end());
            std::sort(host_ms.begin(), host_ms.end());
            const double spin = spin_measured.empty() ? 0.0
                : std::accumulate(spin_measured.begin(), spin_measured.end(), 0.0) / (double) spin_measured.size();
            printf("%-28s %-12.3f %-12.3f %-12.3f\n",
                   gap_us == 0 ? "no idle before replay" : "drained + idle before replay",
                   k2_ms[k2_ms.size() / 2], host_ms[host_ms.size() / 2], spin);
            }
            HIP_OK(hipGraphExecDestroy(gexec));
            HIP_OK(hipGraphDestroy(graph));
        }
        HIP_OK(hipEventDestroy(g0));
        HIP_OK(hipEventDestroy(g1));
        HIP_OK(hipEventDestroy(h0));
        HIP_OK(hipEventDestroy(h1));
        HIP_OK(hipStreamDestroy(stream));
    }

    // Segmentation arms: does splitting one stream into two stages, with the
    // real host-staged boundary handoff (a 20 KB D2H + H2D copy like the
    // llama.cpp scheduler does when peer copies are disabled), cost anything
    // on top of the streaming itself?
    {
        const size_t handoff_bytes = 20 * 1024;   // l_out-32 boundary tensor
        void * d_handoff = nullptr;
        void * h_handoff = nullptr;
        HIP_OK(hipMalloc(&d_handoff, handoff_bytes));
        HIP_OK(hipHostMalloc(&h_handoff, handoff_bytes));
        HIP_OK(hipMemcpy(d_handoff, host.data(), handoff_bytes, hipMemcpyHostToDevice));

        struct seg_arm_t { const char * name; int chunks; bool handoff; int gap_us; };
        const seg_arm_t arms[] = {
            {"contiguous 1 stage",        1, false,     0},
            {"2 stages, no handoff",      2, false,     0},
            {"2 stages + 20KB handoff",   2, true,      0},
            {"2 stages + handoff + 2ms",  2, true,   2000},
        };

        printf("\n%-26s %-10s %-10s %-12s\n", "segmentation arm", "wall ms", "GB/s", "vs contiguous");
        double base_wall = 0.0;
        for (const auto & arm : arms) {
            std::vector<double> walls;
            for (int rep = 0; rep < reps; ++rep) {
                // hand off a real boundary tensor between the stages, exactly
                // where the scheduler would copy one
                const unsigned rows_per_chunk = nrows / (unsigned) arm.chunks;
                const dim3 block(32, NWARPS);
                const auto t0 = std::chrono::steady_clock::now();
                for (int c = 0; c < arm.chunks; ++c) {
                    if (c > 0) {
                        if (arm.handoff) {
                            HIP_OK(hipStreamSynchronize(0));
                            HIP_OK(hipMemcpy(h_handoff, d_handoff, handoff_bytes, hipMemcpyDeviceToHost));
                            HIP_OK(hipMemcpy(d_handoff, h_handoff, handoff_bytes, hipMemcpyHostToDevice));
                        }
                        if (arm.gap_us > 0) {
                            HIP_OK(hipStreamSynchronize(0));
                            const auto deadline = std::chrono::steady_clock::now() +
                                std::chrono::microseconds(arm.gap_us);
                            while (std::chrono::steady_clock::now() < deadline) {
                            }
                        }
                    }
                    vecdot_loop_kernel<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(rows_per_chunk), block>>>(
                        d_vx, d_vy, ncols_x, blocks_per_row, (unsigned) c * rows_per_chunk, d_dst);
                }
                HIP_OK(hipStreamSynchronize(0));
                walls.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(walls.begin(), walls.end());
            const double wall = walls[walls.size() / 2];
            if (base_wall == 0.0) {
                base_wall = wall;
            }
            printf("%-26s %-10.3f %-10.1f %-12.3f\n", arm.name, wall,
                   (double) weight_bytes / wall / 1e6, wall / base_wall);
        }
        HIP_OK(hipFree(d_handoff));
        HIP_OK(hipHostFree(h_handoff));
    }

#ifdef D104_MXFP4
    // Same weight bytes and dot body, but many sequential MMVQ launches in one
    // HIP graph. This isolates launch granularity from the two-device handoff.
    {
        hipStream_t stream = nullptr;
        HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hipEvent_t start = nullptr, end = nullptr;
        HIP_OK(hipEventCreate(&start));
        HIP_OK(hipEventCreate(&end));
        printf("\n%-18s %-10s %-12s %-12s %-10s\n",
               "graph kernels", "nodes", "event ms", "wall ms", "GB/s");
        for (const int segments : {1, 2, 8, 32, 64, 128, 256}) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t graph_exec = nullptr;
            HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            for (int i = 0; i < segments; ++i) {
                const unsigned row_first = (unsigned) ((uint64_t) nrows * i / segments);
                const unsigned row_end = (unsigned) ((uint64_t) nrows * (i + 1) / segments);
                vecdot_loop_kernel<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(row_end - row_first), dim3(32, NWARPS), 0, stream>>>(
                    d_vx, d_vy, ncols_x, blocks_per_row, row_first, d_dst);
            }
            HIP_OK(hipStreamEndCapture(stream, &graph));
            size_t graph_nodes = 0;
            HIP_OK(hipGraphGetNodes(graph, nullptr, &graph_nodes));
            HIP_OK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            for (int warm = 0; warm < 2; ++warm) {
                HIP_OK(hipGraphLaunch(graph_exec, stream));
                HIP_OK(hipStreamSynchronize(stream));
            }
            std::vector<double> event_ms, wall_ms;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                HIP_OK(hipEventRecord(start, stream));
                HIP_OK(hipGraphLaunch(graph_exec, stream));
                HIP_OK(hipEventRecord(end, stream));
                HIP_OK(hipEventSynchronize(end));
                const auto t1 = std::chrono::steady_clock::now();
                float ms = 0.0f;
                HIP_OK(hipEventElapsedTime(&ms, start, end));
                event_ms.push_back(ms);
                wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(event_ms.begin(), event_ms.end());
            std::sort(wall_ms.begin(), wall_ms.end());
            const double e = event_ms[event_ms.size() / 2];
            const double w = wall_ms[wall_ms.size() / 2];
            printf("%-18d %-10zu %-12.3f %-12.3f %-10.1f\n",
                   segments, graph_nodes, e, w, (double) weight_bytes / w / 1e6);
            HIP_OK(hipGraphExecDestroy(graph_exec));
            HIP_OK(hipGraphDestroy(graph));
        }

        // Same ~2k nodes and 8 GB of weight traffic, either in one program or
        // two sequential programs on the SAME card. Alternating order avoids a
        // warm-state bias. This tests graph-boundary cost without PCIe or CPU.
        float * tiny_state = nullptr;
        HIP_OK(hipMalloc(&tiny_state, sizeof(float)));
        HIP_OK(hipMemset(tiny_state, 0, sizeof(float)));
        struct program_t { hipGraph_t graph = nullptr; hipGraphExec_t exec = nullptr; size_t nodes = 0; };
        auto make_program = [&](int first, int last) {
            program_t p;
            HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            for (int i = first; i < last; ++i) {
                const unsigned row_first = (unsigned) ((uint64_t) nrows * i / 64);
                const unsigned row_end = (unsigned) ((uint64_t) nrows * (i + 1) / 64);
                vecdot_loop_kernel<D104_TEST_DOT, QK, QI, VDR, NWARPS><<<dim3(row_end - row_first), dim3(32, NWARPS), 0, stream>>>(
                    d_vx, d_vy, ncols_x, blocks_per_row, row_first, d_dst);
                for (int j = 0; j < 32; ++j) {
                    tiny_activation_kernel<<<1, 32, 0, stream>>>(tiny_state);
                }
            }
            HIP_OK(hipStreamEndCapture(stream, &p.graph));
            HIP_OK(hipGraphGetNodes(p.graph, nullptr, &p.nodes));
            HIP_OK(hipGraphInstantiate(&p.exec, p.graph, nullptr, nullptr, 0));
            return p;
        };
        program_t full = make_program(0, 64);
        program_t half0 = make_program(0, 32);
        program_t half1 = make_program(32, 64);
        std::vector<double> one_event, one_wall, one_submit;
        std::vector<double> two_event, two_wall, two_submit;
        std::vector<double> barrier_event, barrier_wall, barrier_submit;
        for (int rep = 0; rep < 18; ++rep) {
            const int arm = rep % 3;
            const bool split = arm != 0;
            const auto t0 = std::chrono::steady_clock::now();
            HIP_OK(hipEventRecord(start, stream));
            const auto t_submit = std::chrono::steady_clock::now();
            HIP_OK(hipGraphLaunch(split ? half0.exec : full.exec, stream));
            if (split) {
                if (arm == 2) {
                    HIP_OK(hipStreamSynchronize(stream));
                }
                HIP_OK(hipGraphLaunch(half1.exec, stream));
            }
            const auto t_submitted = std::chrono::steady_clock::now();
            HIP_OK(hipEventRecord(end, stream));
            HIP_OK(hipEventSynchronize(end));
            const auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            HIP_OK(hipEventElapsedTime(&ms, start, end));
            auto & events = arm == 0 ? one_event : arm == 1 ? two_event : barrier_event;
            auto & walls = arm == 0 ? one_wall : arm == 1 ? two_wall : barrier_wall;
            auto & submits = arm == 0 ? one_submit : arm == 1 ? two_submit : barrier_submit;
            events.push_back(ms);
            walls.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            submits.push_back(
                std::chrono::duration<double, std::milli>(t_submitted - t_submit).count());
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
         printf("graph boundary one: nodes=%zu event=%.3f submit=%.3f wall=%.3f ms\n",
             full.nodes, median(one_event), median(one_submit), median(one_wall));
         printf("graph boundary two: nodes=%zu+%zu event=%.3f submit=%.3f wall=%.3f ms\n",
             half0.nodes, half1.nodes, median(two_event), median(two_submit), median(two_wall));
         printf("graph boundary barrier: nodes=%zu+%zu event=%.3f submit=%.3f wall=%.3f ms\n",
             half0.nodes, half1.nodes, median(barrier_event), median(barrier_submit), median(barrier_wall));
        for (program_t * p : {&full, &half0, &half1}) {
            HIP_OK(hipGraphExecDestroy(p->exec));
            HIP_OK(hipGraphDestroy(p->graph));
        }
        HIP_OK(hipFree(tiny_state));
        HIP_OK(hipEventDestroy(start));
        HIP_OK(hipEventDestroy(end));
        HIP_OK(hipStreamDestroy(stream));
    }
#endif

    HIP_OK(hipFree(d_vx));
    HIP_OK(hipFree(d_vy));
    HIP_OK(hipFree(d_dst));
    return 0;
}
