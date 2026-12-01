// D145: reproduce the dual layer-split decode stall outside llama.cpp.
//
// Observation (D145, ROCm 10.2 runtime, driver 26.11.2): with -sm layer over
// two RX 9070 XT, 45-53 of 61 decode tokens have one device graph that takes
// 3-10 ms longer than usual (typically +9.5 ms), while solo decode graphs are
// steady. September (HIP SDK 7.2 runtime) showed steady dual graphs.
//
// This probe mimics one decode token per device: a HIP graph of `nodes`
// memory-read kernels covering `mb_per_node` MiB each, followed by a 20 KiB
// device->host->device handoff. Every graph launch is timed on the host from
// hipGraphLaunch to the end of hipStreamSynchronize.
//
// Modes:
//   alt      dev0 graph, handoff, dev1 graph, handoff (the real split)
//   solo     dev0 graph back to back
//   sologap  dev0 graph, then the host waits as long as one dev1 stage would
//   altstream same as alt, kernels launched directly instead of a HIP graph
//   altnocopy dev0 graph, dev1 graph, no handoff copies
//
// Build (ROCm 10.2 pip SDK):
//   clang++ -x hip --offload-arch=gfx1201 --rocm-path=$SDK
//     --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode -O3 -std=gnu++17
//     scripts/research/d145_dual_graph_probe.hip -o d145-dual-graph-probe.exe
// Usage: d145-dual-graph-probe.exe <mode> [tokens=80] [nodes=1800] [mb_per_node=3.6]

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void read_kernel(const float4 * __restrict__ src, size_t n4, float * __restrict__ out) {
    float acc = 0.0f;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) {
        out[0] = acc;
    }
}

// Keeps the device busy until the host releases it through a pinned flag.
__global__ void hold_kernel(volatile int * flag) {
    while (*flag == 0) {
        __builtin_amdgcn_s_sleep(2);
    }
}

// Keeps one wave busy for `ticks` of the constant wall clock (no memory traffic).
__global__ void warm_kernel(unsigned long long ticks, int sleep) {
    const unsigned long long start = wall_clock64();
    float a = threadIdx.x;
    while (wall_clock64() - start < ticks) {
        if (sleep) {
            __builtin_amdgcn_s_sleep(1);
        } else {
            for (int i = 0; i < 64; ++i) a = a * 1.0000001f + 0.5f;
        }
    }
    if (a == 1234.5f) asm volatile("" :: "v"(a));
}

// ALU-only work of roughly `iters` iterations.
__global__ void spin_kernel(long long iters, float * out) {
    float a = threadIdx.x;
    for (long long i = 0; i < iters; ++i) { a = a * 1.0000001f + 0.5f; }
    if (a == 1234.5f) out[0] = a;
}

struct device_state {
    int dev = 0;
    hipStream_t stream = nullptr;
    float4 * weights = nullptr;
    float * out = nullptr;
    void * act = nullptr;
    void * inputs = nullptr;
    void * act2 = nullptr;
    hipGraphExec_t exec = nullptr;
    hipStream_t warm = nullptr;
    size_t n4_per_node = 0;
};

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// PROBE_MIX=K: llama-like graph, every K-th node reads a large slice
// (K x mb MiB), the other nodes are tiny (16 KiB, cache resident).
static int g_mix = 0;

static void launch_nodes(device_state & d, int nodes) {
    for (int i = 0; i < nodes; ++i) {
        if (g_mix > 0) {
            const bool big = i % g_mix == g_mix - 1;
            const size_t n4 = big ? d.n4_per_node * g_mix : 1024;
            const float4 * src = big ? d.weights + (size_t) (i / g_mix) * d.n4_per_node * g_mix : d.weights;
            hipLaunchKernelGGL(read_kernel, dim3(big ? 256 : 4), dim3(256), 0, d.stream, src, n4, d.out);
            continue;
        }
        hipLaunchKernelGGL(read_kernel, dim3(256), dim3(256), 0, d.stream,
                           d.weights + (size_t) i * d.n4_per_node, d.n4_per_node, d.out);
    }
}

static void init(device_state & d, int dev, int nodes, double mb) {
    d.dev = dev;
    HIP_OK(hipSetDevice(dev));
    {
        char bus[32] = {};
        HIP_OK(hipDeviceGetPCIBusId(bus, sizeof(bus), dev));
        printf("dev%d pci=%s\n", dev, bus);
    }
    HIP_OK(hipStreamCreateWithFlags(&d.stream, hipStreamNonBlocking));
    HIP_OK(hipStreamCreateWithFlags(&d.warm, hipStreamNonBlocking));
    d.n4_per_node = (size_t) (mb * 1024 * 1024 / sizeof(float4));
    HIP_OK(hipMalloc(&d.weights, d.n4_per_node * sizeof(float4) * nodes));
    HIP_OK(hipMemset(d.weights, 0, d.n4_per_node * sizeof(float4) * nodes));
    HIP_OK(hipMalloc(&d.out, sizeof(float)));
    HIP_OK(hipMalloc(&d.act, 20480));
    HIP_OK(hipMalloc(&d.inputs, 524288));
    HIP_OK(hipMalloc(&d.act2, 524288));
    hipGraph_t graph;
    HIP_OK(hipStreamBeginCapture(d.stream, hipStreamCaptureModeRelaxed));
    launch_nodes(d, nodes);
    HIP_OK(hipStreamEndCapture(d.stream, &graph));
    HIP_OK(hipGraphInstantiate(&d.exec, graph, nullptr, nullptr, 0));
    HIP_OK(hipGraphDestroy(graph));
    HIP_OK(hipDeviceSynchronize());
}

static bool g_set_device = true;
static void * g_input_host = nullptr;   // source of the per-stage input copies, if any

// The sizes of the per-split CPU inputs that llama.cpp copies before each decode graph.
static const size_t k_input_sizes[] = {4, 8, 16, 7384, 8192, 14768, 16384, 16384, 262144, 20480};

static void copy_inputs(device_state & d);

// PROBE_SPINWAIT=1: wait for completion by polling hipStreamQuery instead of a
// blocking hipStreamSynchronize (keeps the host core awake).
static void wait_stream(hipStream_t s) {
    static const bool spin = getenv("PROBE_SPINWAIT") != nullptr;
    if (!spin) { HIP_OK(hipStreamSynchronize(s)); return; }
    hipError_t e;
    while ((e = hipStreamQuery(s)) == hipErrorNotReady) { }
    HIP_OK(e);
}

static std::vector<double> g_enqueue_ms;

static double run_stage(device_state & d, bool use_graph, int nodes) {
    if (g_set_device) HIP_OK(hipSetDevice(d.dev));
    static const int input_dev = getenv("PROBE_INPUT_DEV") ? atoi(getenv("PROBE_INPUT_DEV")) : -1;
    if (g_input_host && (input_dev < 0 || input_dev == d.dev)) copy_inputs(d);
    // PROBE_POST=kernel: tiny VRAM-only kernel between inputs and graph;
    // PROBE_POST=sleepUS: host waits that many microseconds.
    if (const char * post = getenv("PROBE_POST")) {
        if (strcmp(post, "kernel") == 0) {
            hipLaunchKernelGGL(read_kernel, dim3(1), dim3(64), 0, d.stream, d.weights, (size_t) 64, d.out);
            wait_stream(d.stream);
        } else {
            const double until = now_ms() + atof(post) / 1000.0;
            while (now_ms() < until) { }
        }
    }
    const double t0 = now_ms();
    if (use_graph) {
        HIP_OK(hipGraphLaunch(d.exec, d.stream));
    } else {
        launch_nodes(d, nodes);
    }
    g_enqueue_ms.push_back(now_ms() - t0);
    wait_stream(d.stream);
    const double ms = now_ms() - t0;
    // PROBE_WARM=us: after the stage, keep this device busy on a side stream
    static const double warm_us = getenv("PROBE_WARM") ? atof(getenv("PROBE_WARM")) : 0.0;
    static const int warm_blocks = getenv("PROBE_WARM_BLOCKS") ? atoi(getenv("PROBE_WARM_BLOCKS")) : 1;
    if (warm_us > 0.0) {
        int rate_khz = 0;
        HIP_OK(hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, d.dev));
        const unsigned long long ticks = (unsigned long long) (warm_us * rate_khz / 1000.0);
        static const int warm_sleep = getenv("PROBE_WARM_ACTIVE") ? 0 : 1;
        hipLaunchKernelGGL(warm_kernel, dim3(warm_blocks), dim3(32), 0, d.warm, ticks, warm_sleep);
    }
    return ms;
}

__global__ void pull_kernel(const int4 * __restrict__ src, int4 * __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

static void copy_inputs(device_state & d) {
    // PROBE_INPUTS=kernel: one tiny kernel launch instead of copies.
    // PROBE_INPUTS=mapped: one kernel pulls all inputs from mapped host memory.
    static const char * kind = getenv("PROBE_INPUTS");
    if (strcmp(kind, "kernel") == 0) {
        hipLaunchKernelGGL(read_kernel, dim3(1), dim3(64), 0, d.stream, d.weights, (size_t) 64, d.out);
        wait_stream(d.stream);
        return;
    }
    if (strcmp(kind, "single") == 0) {
        // all inputs packed into one host buffer: one H2D copy of the total size
        HIP_OK(hipMemcpyAsync(d.inputs, g_input_host, 372000, hipMemcpyHostToDevice, d.stream));
        wait_stream(d.stream);
        return;
    }
    if (strcmp(kind, "scatter") == 0) {
        // one H2D into a device staging area, then device-to-device copies to the
        // ten destinations (VRAM only)
        HIP_OK(hipMemcpyAsync(d.inputs, g_input_host, 372000, hipMemcpyHostToDevice, d.stream));
        size_t off = 0;
        for (size_t n : k_input_sizes) {
            HIP_OK(hipMemcpyAsync((char *) d.act2 + off, (char *) d.inputs + off, n, hipMemcpyDeviceToDevice, d.stream));
            off += (n + 255) & ~(size_t) 255;
        }
        wait_stream(d.stream);
        return;
    }
    if (strcmp(kind, "single4") == 0) {
        HIP_OK(hipMemcpyAsync(d.inputs, g_input_host, 4, hipMemcpyHostToDevice, d.stream));
        wait_stream(d.stream);
        return;
    }
    if (strcmp(kind, "mapped") == 0) {
        void * dev_ptr = nullptr;
        HIP_OK(hipHostGetDevicePointer(&dev_ptr, g_input_host, 0));
        hipLaunchKernelGGL(pull_kernel, dim3(64), dim3(256), 0, d.stream, (const int4 *) dev_ptr, (int4 *) d.inputs, 372000 / 16);
        wait_stream(d.stream);
        return;
    }
    // like ggml_backend_tensor_set: async copy on the device stream, then synchronize.
    // PROBE_INPUT_COUNT limits the number of copies, PROBE_INPUT_NOSYNC=1 drops the
    // per-copy synchronize (one at the end instead).
    static const int count = getenv("PROBE_INPUT_COUNT") ? atoi(getenv("PROBE_INPUT_COUNT")) : 10;
    static const bool nosync = getenv("PROBE_INPUT_NOSYNC") != nullptr;
    for (int i = 0; i < count && i < 10; ++i) {
        HIP_OK(hipMemcpyAsync(d.inputs, g_input_host, k_input_sizes[i], hipMemcpyHostToDevice, d.stream));
        if (!nosync) wait_stream(d.stream);
    }
    if (nosync) wait_stream(d.stream);
}

// PROBE_HANDOFF_N: number of separate staged tensors per boundary (llama: l_out + mask = 2)
// PROBE_LOGITS: bytes downloaded from dev1 after its stage (llama: ~1 MB logits)
static void handoff(device_state & src, device_state & dst, void * host) {
    static const int n = getenv("PROBE_HANDOFF_N") ? atoi(getenv("PROBE_HANDOFF_N")) : 1;
    for (int i = 0; i < n; ++i) {
        HIP_OK(hipSetDevice(src.dev));
        HIP_OK(hipMemcpyAsync(host, src.act, 20480, hipMemcpyDeviceToHost, src.stream));
        wait_stream(src.stream);
        HIP_OK(hipSetDevice(dst.dev));
        HIP_OK(hipMemcpyAsync(dst.act, host, 20480, hipMemcpyHostToDevice, dst.stream));
    }
}

static void download_logits(device_state & d) {
    static const size_t bytes = getenv("PROBE_LOGITS") ? (size_t) atoll(getenv("PROBE_LOGITS")) : 0;
    static void * host = nullptr;
    if (bytes == 0) return;
    if (!host) HIP_OK(hipHostMalloc(&host, bytes, hipHostMallocPortable));
    HIP_OK(hipSetDevice(d.dev));
    HIP_OK(hipMemcpyAsync(host, d.weights, bytes, hipMemcpyDeviceToHost, d.stream));
    wait_stream(d.stream);
}

static void report(const char * name, std::vector<double> v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    const double med = v[v.size() / 2];
    int slow = 0;
    double extra = 0.0;
    for (double x : v) {
        if (x > med + 2.0) { slow++; extra += x - med; }
    }
    // PROBE_SLOW_MS: absolute threshold for the "slow mode" count and the mean
    const double thr = getenv("PROBE_SLOW_MS") ? atof(getenv("PROBE_SLOW_MS")) : 1e9;
    int above = 0;
    double sum = 0.0;
    for (double x : v) { sum += x; if (x > thr) above++; }
    printf("  %-10s n=%zu min=%.3f median=%.3f p90=%.3f max=%.3f  slow(>median+2ms)=%d  extra/stage=%.3f ms  mean=%.3f above_thr=%d\n",
           name, v.size(), v.front(), med, v[(v.size() * 9) / 10], v.back(), slow, extra / v.size(), sum / v.size(), above);
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "alt";
    const int tokens = argc > 2 ? atoi(argv[2]) : 80;
    const int nodes = argc > 3 ? atoi(argv[3]) : 1800;
    const double mb = argc > 4 ? atof(argv[4]) : 3.6;
    int count = 0;
    HIP_OK(hipGetDeviceCount(&count));
    if (count < 2) { printf("need two devices\n"); return 1; }

    g_mix = getenv("PROBE_MIX") ? atoi(getenv("PROBE_MIX")) : 0;
    device_state d[2];
    init(d[0], 0, nodes, mb);
    init(d[1], 1, nodes, mb);
    void * host = nullptr;
    HIP_OK(hipHostMalloc(&host, 20480, hipHostMallocDefault));
    printf("mode=%s tokens=%d nodes=%d MiB/node=%.2f GB/stage=%.2f\n",
           mode.c_str(), tokens, nodes, mb, mb * nodes / 1024.0);

    const bool use_graph = mode != "altstream" && getenv("PROBE_NOGRAPH") == nullptr;
    std::vector<double> s0, s1, period;
    if (mode == "altthreads") {
        // One host thread per device, taking turns through an atomic flag.
        std::atomic<int> turn{0};
        std::vector<double> * out[2] = {&s0, &s1};
        auto worker = [&](int which) {
            HIP_OK(hipSetDevice(which));
            for (int t = 0; t < tokens + 5; ++t) {
                while (turn.load(std::memory_order_acquire) != which) { std::this_thread::yield(); }
                const double t0 = now_ms();
                HIP_OK(hipGraphLaunch(d[which].exec, d[which].stream));
                HIP_OK(hipStreamSynchronize(d[which].stream));
                if (t >= 5) out[which]->push_back(now_ms() - t0);
                turn.store(1 - which, std::memory_order_release);
            }
        };
        std::thread a(worker, 0), b(worker, 1);
        a.join(); b.join();
        report("dev0", s0);
        report("dev1", s1);
        return 0;
    }
    if (mode == "altnoset") {
        g_set_device = false;
    }
    // Optional per-stage CPU input copies: PROBE_INPUTS=pageable|pinned
    if (const char * inputs = getenv("PROBE_INPUTS")) {
        if (strcmp(inputs, "mapped") == 0 || strcmp(inputs, "single") == 0 || strcmp(inputs, "single4") == 0 || strcmp(inputs, "scatter") == 0) {
            HIP_OK(hipHostMalloc(&g_input_host, 524288, hipHostMallocPortable | hipHostMallocMapped));
        } else if (strcmp(inputs, "pinned") == 0 || strcmp(inputs, "kernel") == 0) {
            HIP_OK(hipHostMalloc(&g_input_host, 262144, hipHostMallocPortable));
        } else {
            g_input_host = malloc(262144);
        }
        memset(g_input_host, 0, 262144);
        printf("per-stage inputs: %s\n", inputs);
    }
    double gap_ms = 0.0;
    if (mode == "sologap") {
        // measure one dev1 stage to size the idle gap
        for (int i = 0; i < 5; ++i) gap_ms = run_stage(d[1], true, nodes);
    }
    long long spin_iters = 0;
    if (mode == "altspin") {
        // size the ALU kernel to the duration of one dev1 stage
        const double target = run_stage(d[1], true, nodes);
        HIP_OK(hipSetDevice(1));
        for (spin_iters = 100000; ; spin_iters *= 2) {
            const double tb = now_ms();
            hipLaunchKernelGGL(spin_kernel, dim3(4096), dim3(256), 0, d[1].stream, spin_iters, d[1].out);
            HIP_OK(hipStreamSynchronize(d[1].stream));
            const double ms = now_ms() - tb;
            if (ms > target * 0.5) { spin_iters = (long long) (spin_iters * target / ms); break; }
        }
    }
    int * flags[2] = {nullptr, nullptr};
    if (mode == "altwarm") {
        for (int i = 0; i < 2; ++i) {
            HIP_OK(hipHostMalloc((void **) &flags[i], sizeof(int), hipHostMallocMapped | hipHostMallocCoherent));
            *flags[i] = 1;
        }
    }
    if (mode == "altprefetch") {
        // The inputs of the next device are uploaded while the current device
        // runs its graph, so no host-memory read happens right before a graph.
        if (!g_input_host) { printf("altprefetch needs PROBE_INPUTS\n"); return 1; }
        HIP_OK(hipSetDevice(0));
        copy_inputs(d[0]);
        for (int t = 0; t < tokens + 5; ++t) {
            double ms[2];
            for (int w = 0; w < 2; ++w) {
                device_state & cur = d[w];
                device_state & nxt = d[1 - w];
                HIP_OK(hipSetDevice(cur.dev));
                const double t0 = now_ms();
                HIP_OK(hipGraphLaunch(cur.exec, cur.stream));
                HIP_OK(hipSetDevice(nxt.dev));
                copy_inputs(nxt);
                HIP_OK(hipSetDevice(cur.dev));
                wait_stream(cur.stream);
                ms[w] = now_ms() - t0;
            }
            if (t >= 5) { s0.push_back(ms[0]); s1.push_back(ms[1]); }
        }
        report("dev0", s0);
        report("dev1", s1);
        return 0;
    }
    for (int t = 0; t < tokens + 5; ++t) {
        const double t0 = now_ms();
        const double a = run_stage(d[0], use_graph, nodes);
        double b = 0.0;
        if (mode == "alt" || mode == "altstream") {
            handoff(d[0], d[1], host);
            b = run_stage(d[1], use_graph, nodes);
            if (getenv("PROBE_LOGITS")) {
                download_logits(d[1]);
            } else {
                handoff(d[1], d[0], host);
            }
        } else if (mode == "altprefetch") {
            // handled below
        } else if (mode == "altnocopy" || mode == "altnoset") {
            b = run_stage(d[1], use_graph, nodes);
        } else if (mode == "altspin") {
            HIP_OK(hipSetDevice(1));
            const double tb = now_ms();
            hipLaunchKernelGGL(spin_kernel, dim3(4096), dim3(256), 0, d[1].stream, spin_iters, d[1].out);
            HIP_OK(hipStreamSynchronize(d[1].stream));
            b = now_ms() - tb;
        } else if (mode == "altwarm") {
            // dev0 just finished; park it on a hold kernel while dev1 runs.
            *flags[0] = 0;
            HIP_OK(hipSetDevice(0));
            hipLaunchKernelGGL(hold_kernel, dim3(1), dim3(1), 0, d[0].stream, (volatile int *) flags[0]);
            *flags[1] = 1;   // release dev1's hold kernel (launched in the previous token)
            b = run_stage(d[1], use_graph, nodes);
            // park dev1 again and release dev0 right before its next graph
            *flags[1] = 0;
            HIP_OK(hipSetDevice(1));
            hipLaunchKernelGGL(hold_kernel, dim3(1), dim3(1), 0, d[1].stream, (volatile int *) flags[1]);
            *flags[0] = 1;
        } else if (mode == "sologap") {
            const double until = now_ms() + gap_ms;
            static const bool busy = getenv("PROBE_GAP_BUSY") != nullptr;
            // PROBE_GAP_TICK=us: launch a tiny kernel on dev0 (side stream) every `us`
            // microseconds during the gap, so the command processor keeps receiving work
            static const double tick_ms = getenv("PROBE_GAP_TICK") ? atof(getenv("PROBE_GAP_TICK")) / 1000.0 : 0.0;
            static const double tick_lead_ms = getenv("PROBE_GAP_TICK_LEAD") ? atof(getenv("PROBE_GAP_TICK_LEAD")) / 1000.0 : 1e9;
            double next_tick = now_ms();
            while (now_ms() < until) {
                if (tick_ms > 0.0 && now_ms() >= next_tick && until - now_ms() <= tick_lead_ms) {
                    hipLaunchKernelGGL(read_kernel, dim3(1), dim3(64), 0, d[0].warm, d[0].weights, (size_t) 64, d[0].out);
                    next_tick = now_ms() + tick_ms;
                }
                if (!busy && tick_ms == 0.0) std::this_thread::yield();
            }
            if (tick_ms > 0.0) HIP_OK(hipStreamSynchronize(d[0].warm));
        }
        if (t >= 5) {
            s0.push_back(a);
            if (b > 0.0) s1.push_back(b);
            period.push_back(now_ms() - t0);
        }
    }
    report("dev0", s0);
    report("dev1", s1);
    report("period", period);
    report("enqueue", g_enqueue_ms);
    printf("first stages dev0:");
    for (size_t i = 0; i < std::min<size_t>(24, s0.size()); ++i) printf(" %.1f", s0[i]);
    printf("\n");
    return 0;
}
