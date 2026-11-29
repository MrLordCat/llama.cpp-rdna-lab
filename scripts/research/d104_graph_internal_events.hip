// D104: test explicit event-record nodes inside a captured HIP graph.
// The outside event deliberately precedes a 10 ms host pause. If graph-local
// events work, their elapsed time must exclude that pause.
// Build with ROCm 7.2 clang, -x hip --offload-arch=gfx1201 -O2 -std=gnu++17.

#include <hip/hip_runtime.h>
#include <windows.h>

#include <cstdio>
#include <vector>

#define HIP_OK(call) do { const hipError_t e = (call); if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

__global__ void work(float * dst, int reps) {
    float acc = (float) threadIdx.x;
    for (int i = 0; i < reps; ++i) {
        acc = acc * 1.000001f + 0.00001f;
    }
    dst[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

int main() {
    float * dst = nullptr;
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t instance = nullptr;
    hipEvent_t outer_start = nullptr, outer_end = nullptr;
    hipEvent_t inner_start = nullptr, inner_end = nullptr;

    HIP_OK(hipSetDevice(0));
    HIP_OK(hipMalloc(&dst, 256 * sizeof(float)));
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP_OK(hipEventCreate(&outer_start));
    HIP_OK(hipEventCreate(&outer_end));
    HIP_OK(hipEventCreate(&inner_start));
    HIP_OK(hipEventCreate(&inner_end));

    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    work<<<8, 32, 0, stream>>>(dst, 20000);
    work<<<8, 32, 0, stream>>>(dst, 20000);
    HIP_OK(hipStreamEndCapture(stream, &graph));

    size_t node_count = 0, root_count = 0;
    HIP_OK(hipGraphGetNodes(graph, nullptr, &node_count));
    HIP_OK(hipGraphGetRootNodes(graph, nullptr, &root_count));
    std::vector<hipGraphNode_t> nodes(node_count);
    std::vector<hipGraphNode_t> roots(root_count);
    HIP_OK(hipGraphGetNodes(graph, nodes.data(), &node_count));
    HIP_OK(hipGraphGetRootNodes(graph, roots.data(), &root_count));
    std::printf("captured nodes=%zu roots=%zu\n", node_count, root_count);

    hipGraphNode_t start_node = nullptr, end_node = nullptr;
    HIP_OK(hipGraphAddEventRecordNode(&start_node, graph, nullptr, 0, inner_start));
    std::vector<hipGraphNode_t> from(root_count, start_node);
    HIP_OK(hipGraphAddDependencies(graph, from.data(), roots.data(), root_count));
    HIP_OK(hipGraphAddEventRecordNode(&end_node, graph, nodes.data(), node_count, inner_end));
    HIP_OK(hipGraphInstantiate(&instance, graph, nullptr, nullptr, 0));

    for (int i = 0; i < 2; ++i) {
        HIP_OK(hipEventRecord(outer_start, stream));
        Sleep(10);
        HIP_OK(hipGraphLaunch(instance, stream));
        HIP_OK(hipEventRecord(outer_end, stream));
        HIP_OK(hipEventSynchronize(outer_end));
        float outer_ms = 0.0f, inner_ms = 0.0f;
        HIP_OK(hipEventElapsedTime(&outer_ms, outer_start, outer_end));
        HIP_OK(hipEventElapsedTime(&inner_ms, inner_start, inner_end));
        std::printf("replay=%d outer_ms=%.3f graph_internal_ms=%.3f\n", i, outer_ms, inner_ms);
    }

    HIP_OK(hipGraphExecDestroy(instance));
    HIP_OK(hipGraphDestroy(graph));
    HIP_OK(hipEventDestroy(outer_start));
    HIP_OK(hipEventDestroy(outer_end));
    HIP_OK(hipEventDestroy(inner_start));
    HIP_OK(hipEventDestroy(inner_end));
    HIP_OK(hipStreamDestroy(stream));
    HIP_OK(hipFree(dst));
    return 0;
}