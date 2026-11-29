// D104 G14: how expensive is a host->device copy on each card, really?
//
// Motivation (2026-09-27): the MTP draft step does the token-embedding gather on
// the CPU (scheduler split "backend=CPU ... GET_ROWS:mtp_tok_embd-64") and then
// copies 80 KiB to the device. The logged copy time was 37 ms on ROCm0 and
// 133 ms on ROCm1 in otherwise identical solo MTP runs (decode 57.7 vs 18.6 t/s),
// while GPU compute per split was identical (2.45 vs 2.54 ms). A raw copy probe
// separates "the link is slow" from "the copy window measures a pipeline wait".
//
// Measures, per device, with no cross-device traffic at all:
//   * H2D and D2H of 20 KiB / 80 KiB / 5 MiB / 256 MiB for pageable and pinned host memory
//   * enqueue time vs completion time (synchronize) separately
//   * write/read cost of a hipHostMallocMapped buffer (the CPU_Mapped path)
//
// Build:
//   clang++ -x hip --offload-arch=gfx1201 -O2 -std=gnu++17 -D__HIP_PLATFORM_AMD__=1 \
//     -isystem "C:/Program Files/AMD/ROCm/7.2/include" \
//     scripts/research/d104_host_path_probe.hip -o build_logs/d104-host-path-probe.exe

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char * err_name(hipError_t e) {
    const char * name = hipGetErrorName(e);
    return name != nullptr ? name : "?";
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct stat_t {
    double min_ms = 1e9;
    double med_ms = 0.0;
};

template <typename Fn>
static stat_t measure(int reps, Fn && fn) {
    std::vector<double> samples;
    samples.reserve((size_t) reps);
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_ms();
        fn();
        const double t1 = now_ms();
        samples.push_back(t1 - t0);
    }
    std::sort(samples.begin(), samples.end());
    stat_t s;
    s.min_ms = samples.front();
    s.med_ms = samples[samples.size() / 2];
    return s;
}

static void report(const char * label, size_t bytes, const stat_t & enqueue, const stat_t & complete) {
    const double mb = (double) bytes / (1024.0 * 1024.0);
    printf("  %-34s %8.1f KiB  enqueue min/med %8.3f/%8.3f ms   +sync min/med %8.3f/%8.3f ms  (%8.2f MB/s at min+sync)\n",
           label, (double) bytes / 1024.0,
           enqueue.min_ms, enqueue.med_ms, complete.min_ms, complete.med_ms,
           complete.min_ms > 0.0 ? mb / (complete.min_ms / 1000.0) : -1.0);
}

int main(int argc, char ** argv) {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess) {
        printf("hipGetDeviceCount failed\n");
        return 1;
    }

    const int reps = argc > 1 ? atoi(argv[1]) : 20;
    const size_t sizes[] = { 20 * 1024, 80 * 1024, 5 * 1024 * 1024, 256 * 1024 * 1024 };

    for (int d = 0; d < devices; ++d) {
        if (hipSetDevice(d) != hipSuccess) {
            printf("dev%d: hipSetDevice failed\n", d);
            continue;
        }
        hipDeviceProp_t props = {};
        (void) hipGetDeviceProperties(&props, d);
        int can_map = 0;
        (void) hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, d);
        printf("dev%d %s arch=%s canMapHostMemory=%d\n", d, props.name, props.gcnArchName, can_map);

        for (size_t bytes : sizes) {
            void * dev = nullptr;
            if (hipMalloc(&dev, bytes) != hipSuccess) {
                printf("  hipMalloc %zu failed\n", bytes);
                continue;
            }

            void * pageable = malloc(bytes);
            void * pinned   = nullptr;
            if (hipHostMalloc(&pinned, bytes, hipHostMallocDefault) != hipSuccess) {
                pinned = nullptr;
            }
            memset(pageable, 0x5a, 1);
            if (pinned) {
                memset(pinned, 0x3c, 1);
            }

            // warm up both directions once so first-touch effects do not dominate
            (void) hipMemcpy(dev, pageable, bytes, hipMemcpyHostToDevice);
            (void) hipDeviceSynchronize();

            const stat_t pg_h2d_e = measure(reps, [&] { (void) hipMemcpyAsync(dev, pageable, bytes, hipMemcpyHostToDevice); });
            const stat_t pg_h2d_c = measure(reps, [&] {
                (void) hipMemcpyAsync(dev, pageable, bytes, hipMemcpyHostToDevice);
                (void) hipStreamSynchronize(nullptr);
            });
            report("pageable H2D", bytes, pg_h2d_e, pg_h2d_c);

            const stat_t pg_d2h_c = measure(reps, [&] {
                (void) hipMemcpyAsync(pageable, dev, bytes, hipMemcpyDeviceToHost);
                (void) hipStreamSynchronize(nullptr);
            });
            report("pageable D2H", bytes, {0.0, 0.0}, pg_d2h_c);

            if (pinned) {
                const stat_t pin_h2d_c = measure(reps, [&] {
                    (void) hipMemcpyAsync(dev, pinned, bytes, hipMemcpyHostToDevice);
                    (void) hipStreamSynchronize(nullptr);
                });
                report("pinned H2D", bytes, {0.0, 0.0}, pin_h2d_c);

                const stat_t pin_d2h_c = measure(reps, [&] {
                    (void) hipMemcpyAsync(pinned, dev, bytes, hipMemcpyDeviceToHost);
                    (void) hipStreamSynchronize(nullptr);
                });
                report("pinned D2H", bytes, {0.0, 0.0}, pin_d2h_c);
            }

            // mapped host buffer: CPU touches the same memory the GPU uses
            if (can_map) {
                void * mapped = nullptr;
                if (hipHostMalloc(&mapped, bytes, hipHostMallocMapped) == hipSuccess) {
                    void * mapped_dev = nullptr;
                    if (hipHostGetDevicePointer(&mapped_dev, mapped, 0) == hipSuccess) {
                        const stat_t map_write = measure(reps, [&] { memset(mapped, 0x11, bytes); });
                        report("mapped CPU write", bytes, {0.0, 0.0}, map_write);
                        const stat_t map_read = measure(reps, [&] {
                            volatile unsigned char sum = 0;
                            const unsigned char * p = (const unsigned char *) mapped;
                            for (size_t i = 0; i < bytes; i += 64) {
                                sum = (unsigned char) (sum + p[i]);
                            }
                            (void) sum;
                        });
                        report("mapped CPU read (stride 64)", bytes, {0.0, 0.0}, map_read);
                        (void) hipHostFree(mapped);
                    } else {
                        printf("  hipHostGetDevicePointer failed for mapped %zu\n", bytes);
                        (void) hipHostFree(mapped);
                    }
                }
            }

            free(pageable);
            if (pinned) {
                (void) hipHostFree(pinned);
            }
            (void) hipFree(dev);
        }
        printf("\n");
    }

    printf("probe done (host<->own-device traffic only, no cross-device copies)\n");
    return 0;
}
