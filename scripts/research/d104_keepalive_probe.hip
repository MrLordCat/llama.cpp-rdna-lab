// D104 G20: keep-alive probe - periodic tiny work on one GPU.
//
// Context. The dual 50/50 layer split lane is bistable: fast mode ~27.5 t/s and
// slow mode ~24 t/s, and in the slow mode only the NON-DISPLAY card's graph
// window grows (14.5 -> 19.7 ms) while the display card stays put. Hypothesis
// (G20/13.5): the non-display card drops GFX/MEM clocks during the ~21 ms idle
// half of each token, and the display card is immune because the display keeps
// its clocks up. G15's duty probe supports this: 6-26 ms pauses between
// launches of the same kernel cost 7.7-12.4% on this machine.
//
// This probe is the A side of the experiment: it runs OUTSIDE llama-server and
// launches a tiny kernel every `period_us` on the chosen device, so the card
// never sees a long idle gap. If the slow mode disappears while this runs, the
// idle-clock hypothesis is confirmed and the fix direction is "keep the second
// card busy", not "optimize the handoff".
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
//     scripts/research/d104_keepalive_probe.hip -o build_logs/d104-keepalive-probe.exe
//
// Usage: d104-keepalive-probe.exe <device> [period_us=2000] [bytes=16384] [max_seconds=0] [sync_each=0]
//   A positive max_seconds exits gracefully after the measurement. Zero runs
//   until interrupted. Status line every 2500 launches.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define HIP_OK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %d at %s:%d: %s\n", _e, __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// One block writes `n_words` u32s with a small LCG so the memory pipeline is
// touched and the SM has a little work; ~16 KB per launch keeps the duty <1%
// at a 2 ms period. The write is volatile-free but depends on a runtime value,
// so the compiler cannot remove the stores.
__global__ void keepalive_kernel(unsigned int * __restrict__ buf, int n_words, unsigned int seed) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned int acc = seed + (unsigned int) tid;
    for (int i = tid; i < n_words; i += total) {
        acc = acc * 1664525u + 1013904223u;
        buf[i] = acc;
    }
    if (acc == 0xDEADBEEFu) {
        buf[0] = acc; // unreachable, defeats dead-store elimination
    }
}

int main(int argc, char ** argv) {
    const int dev         = argc > 1 ? std::atoi(argv[1]) : 1;
    const int period_us   = argc > 2 ? std::atoi(argv[2]) : 2000;
    const size_t bytes    = argc > 3 ? (size_t) std::atoll(argv[3]) : 16384;
    const int max_seconds = argc > 4 ? std::atoi(argv[4]) : 0;
    const bool sync_each  = argc > 5 && std::atoi(argv[5]) != 0;

    HIP_OK(hipSetDevice(dev));
    hipDeviceProp_t prop;
    HIP_OK(hipGetDeviceProperties(&prop, dev));
    std::printf("[keepalive] dev=%d (%s) period_us=%d bytes=%zu\n",
            dev, prop.name, period_us, bytes);
    std::fflush(stdout);

    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    unsigned int * buf = nullptr;
    HIP_OK(hipMalloc((void **) &buf, bytes));
    HIP_OK(hipMemsetAsync(buf, 0, bytes, stream));

    const int n_words = (int) (bytes / sizeof(unsigned int));
    long launches = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (;;) {
        keepalive_kernel<<<1, 256, 0, stream>>>(buf, n_words, (unsigned int) launches);
        if (sync_each) {
            HIP_OK(hipStreamSynchronize(stream));
        }
        ++launches;

        if (launches % 2500 == 0) {
            HIP_OK(hipStreamSynchronize(stream));
            const double s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("[keepalive] launches=%ld rate=%.1f/s\n",
                    launches, (double) launches / s);
            std::fflush(stdout);
        }

        std::this_thread::sleep_for(std::chrono::microseconds(period_us));
        if (max_seconds > 0 && std::chrono::steady_clock::now() - t0 >= std::chrono::seconds(max_seconds)) {
            break;
        }
    }
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipStreamDestroy(stream));
    HIP_OK(hipFree(buf));
    std::printf("[keepalive] complete launches=%ld\n", launches);
    return 0;
}
