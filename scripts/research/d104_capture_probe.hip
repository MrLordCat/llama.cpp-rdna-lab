// Minimal check: can a captured HIP stream on this runtime (ROCm 7.2, gfx1201,
// Windows) contain an event-record node, or not?
//
// Why it matters: D104's split-stage windows come from host-recorded event
// pairs around a graph replay, and the duty probe showed those absorb a
// preceding host idle (`window = gap + kernel`). A "clean" in-graph
// instrumentation would need `hipEventRecord` inside the capture. If the
// runtime rejects that, the remaining in-graph option is in-kernel timestamps.
//
// Build:
//   "C:\Program Files\AMD\ROCm\7.2\bin\clang++.exe" -x hip --offload-arch=gfx1201
//     -O3 -DNDEBUG -std=gnu++17 scripts/research/d104_capture_probe.hip
//     -o build_logs/d104-capture-probe.exe

#include <hip/hip_runtime.h>

#include <cstdio>

#define STEP(desc, call) do { \
    const hipError_t e_ = (call); \
    printf("%-46s -> %s\n", desc, hipGetErrorString(e_)); \
} while (0)

__global__ void spin_kernel(float * dst, const int iters) {
    float acc = 0.0f;
    for (int i = 0; i < iters; ++i) {
        acc += (float) (i & 7);
    }
    if (acc == 12345.678f) {
        dst[0] = acc;
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not swallow the log
    int ndev = 0;
    STEP("hipGetDeviceCount", hipGetDeviceCount(&ndev));
    printf("devices=%d\n", ndev);
    float * d_buf = nullptr;
    STEP("hipMalloc", hipMalloc(&d_buf, 1024 * sizeof(float)));
    hipStream_t s = nullptr;
    STEP("hipStreamCreateWithFlags(non-blocking)", hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t in_graph = nullptr;
    STEP("hipEventCreate (before capture)", hipEventCreate(&in_graph));

    const hipStreamCaptureMode modes[] = { hipStreamCaptureModeGlobal,
                                           hipStreamCaptureModeThreadLocal,
                                           hipStreamCaptureModeRelaxed };
    const char * mode_names[] = { "global", "thread-local", "relaxed" };

    for (int m = 0; m < 3; ++m) {
        printf("\n--- capture mode: %s (dedicated stream) ---\n", mode_names[m]);
        STEP("  hipStreamBeginCapture(s)", hipStreamBeginCapture(s, modes[m]));
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        (void) hipStreamIsCapturing(s, &st);
        printf("  stream capture status            -> %s\n",
               st == hipStreamCaptureStatusActive ? "active" : "not active");
        spin_kernel<<<8, 32, 0, s>>>(d_buf, 1000);
        STEP("  hipEventRecord inside capture", hipEventRecord(in_graph, s));
        spin_kernel<<<8, 32, 0, s>>>(d_buf, 1000);
        hipGraph_t graph = nullptr;
        STEP("  hipStreamEndCapture", hipStreamEndCapture(s, &graph));
        if (graph != nullptr) {
            size_t n_nodes = 0;
            (void) hipGraphGetNodes(graph, nullptr, &n_nodes);
            printf("  captured nodes                   -> %zu\n", n_nodes);
            hipGraphNode_t nodes[8] = { nullptr };
            size_t got = 8;   // HIP reads this as the array capacity
            if (n_nodes <= 8 && hipGraphGetNodes(graph, nodes, &got) == hipSuccess) {
                for (size_t i = 0; i < got; ++i) {
                    hipGraphNodeType type = hipGraphNodeTypeKernel;
                    (void) hipGraphNodeGetType(nodes[i], &type);
                    printf("  node %zu type                     -> %s\n", i,
                           type == hipGraphNodeTypeKernel ? "kernel" :
                           type == hipGraphNodeTypeEventRecord ? "event-record" :
                           type == hipGraphNodeTypeEmpty ? "empty" : "other");
                }
            }
            hipGraphExec_t exec = nullptr;
            STEP("  hipGraphInstantiate", hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            if (exec != nullptr) {
                STEP("  hipGraphLaunch", hipGraphLaunch(exec, s));
                STEP("  hipStreamSynchronize", hipStreamSynchronize(s));
                (void) hipGraphExecDestroy(exec);
            }
            (void) hipGraphDestroy(graph);
        }
        (void) hipStreamSynchronize(s);
    }

    STEP("hipEventDestroy", hipEventDestroy(in_graph));
    (void) hipFree(d_buf);
    printf("\nnote: after a failed capture the stream can stay invalidated; run each\n"
           "mode in a fresh process before concluding.\n");
    return 0;
}
