// D143 compile/runtime opt-in diagnostic; no production promotion.
// Native OCP448 private buffers; never reinterpret GGML storage240.
#pragma once
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <mutex>
#include <vector>
#include "d143-fp8-phase.cuh"

namespace ggml_d143_fp8 {
using F8 = __hip_fp8_e4m3;
static_assert(F8::__default_interpret == __HIP_E4M3, "D143 requires native OCP E4M3");
struct Q4Block { __half d, dmin; unsigned char scales[12], qs[128]; };
static_assert(sizeof(Q4Block) == sizeof(block_q4_K), "Q4_K ABI mismatch");
constexpr int M = 17408, N = 1024, K = 5120, ROW_THREADS = 256;

__device__ float q4_value(const Q4Block & b, int index) {
#pragma clang fp reassociate(off) contract(off)
    const int g = index / 32;
    int s, z;
    if (g < 4) { s = b.scales[g] & 63; z = b.scales[g + 4] & 63; }
    else {
        s = (b.scales[g + 4] & 15) | ((b.scales[g - 4] >> 6) << 4);
        z = (b.scales[g + 4] >> 4) | ((b.scales[g] >> 6) << 4);
    }
    const int q = (b.qs[(g / 2) * 32 + index % 32] >> (4 * (g % 2))) & 15;
    const float d = float(b.d) * s, minimum = float(b.dmin) * z;
    return d * q - minimum;
}

__device__ float endpoint(float value, unsigned * flags) {
#pragma clang fp reassociate(off) contract(off)
    const float magnitude = fabsf(value);
    if (magnitude > 448.0f) {
        if (magnitude <= 448.000030517578125f) {
            atomicAdd(flags + 2, 1u);
            return copysignf(448.0f, value);
        }
        atomicAdd(flags + 1, 1u);
    }
    return value;
}

__global__ void prepare_scales(const Q4Block * q, float * scales, unsigned * flags) {
#pragma clang fp reassociate(off) contract(off)
    __shared__ float maxima[ROW_THREADS / 32];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    float maximum = 0;
    for (int k = tid; k < K; k += ROW_THREADS) {
        const float value = float(__float2half(q4_value(q[size_t(row) * K / 256 + k / 256], k % 256)));
        if (!isfinite(value)) atomicAdd(flags, 1u);
        maximum = fmaxf(maximum, fabsf(value));
    }
    for (int d = 16; d; d /= 2) maximum = fmaxf(maximum, __shfl_down(maximum, d, 32));
    if (lane == 0) maxima[wave] = maximum;
    __syncthreads();
    if (wave == 0) {
        float v = lane < ROW_THREADS / 32 ? maxima[lane] : 0;
        for (int d = 16; d; d /= 2) v = fmaxf(v, __shfl_down(v, d, 32));
        if (lane == 0) maxima[0] = v;
    }
    __syncthreads();
    if (tid == 0) scales[row] = maxima[0] == 0 ? 1.0f : maxima[0] / 448.0f;
}

__global__ void pack_weights(const Q4Block * q, const float * scales, F8 * output, unsigned * flags) {
#pragma clang fp reassociate(off) contract(off)
    const int b = blockIdx.x, lane = threadIdx.x, row = b / (K / 256);
    const int base = 64 * (lane / 8) + 4 * (lane % 8);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float normalized[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float value = float(__float2half(q4_value(q[b], base + half * 32 + i)));
            if (!isfinite(value)) { atomicAdd(flags, 1u); value = 0; }
            normalized[i] = endpoint(value / scales[row], flags);
        }
        const __hip_fp8x4_e4m3 packed(make_float4(normalized[0], normalized[1], normalized[2], normalized[3]));
        reinterpret_cast<unsigned *>(output)[size_t(b) * 64 + base / 4 + half * 8] = packed.__x;
    }
}

__global__ void pack_activations(const float * input, F8 * output, float * scales, unsigned * flags) {
#pragma clang fp reassociate(off) contract(off)
    __shared__ float maxima[ROW_THREADS / 32];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    float maximum = 0;
    for (int k = tid; k < K; k += ROW_THREADS) {
        float value = float(__float2half(input[size_t(row) * K + k]));
        if (!isfinite(value)) { atomicAdd(flags, 1u); value = 0; }
        maximum = fmaxf(maximum, fabsf(value));
    }
    for (int d = 16; d; d /= 2) maximum = fmaxf(maximum, __shfl_down(maximum, d, 32));
    if (lane == 0) maxima[wave] = maximum;
    __syncthreads();
    if (wave == 0) {
        float v = lane < ROW_THREADS / 32 ? maxima[lane] : 0;
        for (int d = 16; d; d /= 2) v = fmaxf(v, __shfl_down(v, d, 32));
        if (lane == 0) maxima[0] = v;
    }
    __syncthreads();
    const float scale = maxima[0] == 0 ? 1.0f : maxima[0] / 448.0f;
    if (tid == 0) scales[row] = scale;
    for (int k = tid; k < K; k += ROW_THREADS) {
        const float value = float(__float2half(input[size_t(row) * K + k]));
        output[size_t(row) * K + k] = F8(endpoint(value / scale, flags));
    }
}

__global__ void scale_output(float * output, const float * as, const float * bs) {
#pragma clang fp reassociate(off) contract(off)
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(M) * N) output[i] = (output[i] * as[i % M]) * bs[i / M];
}

inline int mode() {
    static const int value = [] {
        const char * env = std::getenv("GGML_HIP_D143_FP8_Q4K");
        if (!env) return 0;
        if (std::strcmp(env, "1") == 0) return 1;
        if (std::strcmp(env, "2") == 0) return 2;
        return 0;
    }();
    return value;
}

inline bool selected_name(const char * name, int scope) {
    if (scope == 1) return std::strcmp(name, "blk.3.ffn_gate.weight") == 0;
    if (scope != 2 || std::strncmp(name, "blk.", 4) != 0) return false;
    const char * suffix = std::strstr(name, ".ffn_gate.weight");
    if (!suffix) suffix = std::strstr(name, ".ffn_up.weight");
    return suffix && (std::strcmp(suffix, ".ffn_gate.weight") == 0 ||
                      std::strcmp(suffix, ".ffn_up.weight") == 0);
}
} // namespace ggml_d143_fp8

namespace ggml_d143_fp8 {
inline bool batch_guard_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_GUARD");
        return value && (std::strcmp(value, "batch") == 0 || std::strcmp(value, "output") == 0);
    }();
    return enabled;
}
inline bool graph_guard_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_GUARD");
        return value && (std::strcmp(value, "graph") == 0 || std::strcmp(value, "batch") == 0 || std::strcmp(value, "output") == 0);
    }();
    return enabled;
}
} // namespace ggml_d143_fp8

struct ggml_cuda_d143_fp8_state {
    struct metadata {
        const ggml_tensor * tensor;
        ggml_backend_buffer_t buffer;
        const char * data;
        float * scales;
    };
    int device;
    std::mutex mutex;
    bool initialized = false, available = false;
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasLtMatmulHeuristicResult_t selected{};
    std::vector<metadata> entries;
    ggml_d143_fp8::phase_store phase;
    static constexpr uint64_t GRAPH_FLAG_SLOTS = 4096;
    unsigned * graph_flags = nullptr;
    unsigned * graph_host_flags = nullptr;
    hipStream_t graph_stream = nullptr;
    uint64_t graph_pending_calls = 0, graph_checks = 0, graph_rejections = 0;
    bool graph_poisoned = false;
    bool batch_active = false;
    uint64_t accepted = 0, guard_fallbacks = 0, capture_fallbacks = 0, endpoint_corrections = 0;
    uint64_t sync_control_calls = 0;
    double sync_control_wait_ms = 0;

    explicit ggml_cuda_d143_fp8_state(int id) : device(id) {}
    bool initialize() {
        if (initialized) return available;
        initialized = true;
        using namespace ggml_d143_fp8;
        const auto check = [](hipblasStatus_t status) { return status == HIPBLAS_STATUS_SUCCESS; };
        if (!check(hipblasLtCreate(&handle)) ||
            !check(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F))) return false;
        const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        if (!check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta))) ||
            !check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb))) ||
            !check(hipblasLtMatrixLayoutCreate(&a, HIP_R_8F_E4M3, K, M, K)) ||
            !check(hipblasLtMatrixLayoutCreate(&b, HIP_R_8F_E4M3, K, N, K)) ||
            !check(hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, M, N, M)) ||
            !check(hipblasLtMatmulPreferenceCreate(&pref))) return false;
        // The verified installed algorithm requires zero additional workspace.
        const uint64_t limit = 0;
        if (!check(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &limit, sizeof(limit)))) return false;
        int count = 0;
        const auto status = hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, pref, 1, &selected, &count);
        available = check(status) && count == 1 && selected.state == HIPBLAS_STATUS_SUCCESS &&
                    selected.workspaceSize == 0;
        GGML_LOG_INFO("D143_FP8_Q4K algorithm: dev=%d available=%d workspace=%zu\n",
                      device, available, available ? selected.workspaceSize : size_t(0));
        return available;
    }
    ~ggml_cuda_d143_fp8_state() {
        (void) hipSetDevice(device);
        for (const auto & entry : entries) (void) hipFree(entry.scales);
        if (graph_flags) (void) hipFree(graph_flags);
        if (graph_host_flags) (void) hipHostFree(graph_host_flags);
        if (pref) (void) hipblasLtMatmulPreferenceDestroy(pref);
        if (a) (void) hipblasLtMatrixLayoutDestroy(a);
        if (b) (void) hipblasLtMatrixLayoutDestroy(b);
        if (c) (void) hipblasLtMatrixLayoutDestroy(c);
        if (desc) (void) hipblasLtMatmulDescDestroy(desc);
        if (handle) (void) hipblasLtDestroy(handle);
        GGML_LOG_INFO("D143_FP8_Q4K summary: dev=%d accepted=%llu metadata=%zu guard_fallbacks=%llu capture_fallbacks=%llu endpoint_corrections=%llu\n",
                      device, (unsigned long long) accepted, entries.size(),
                      (unsigned long long) guard_fallbacks, (unsigned long long) capture_fallbacks,
                      (unsigned long long) endpoint_corrections);
        if (sync_control_calls) {
            GGML_LOG_INFO("D143_FP16_SYNC_CONTROL: dev=%d calls=%llu wait_host_ms=%.6f\n",
                          device, (unsigned long long) sync_control_calls, sync_control_wait_ms);
        }
        if (graph_checks) {
            GGML_LOG_INFO("D143_FP8_GRAPH_GUARD summary: dev=%d checks=%llu rejected=%llu poisoned=%d\n",
                          device, (unsigned long long) graph_checks,
                          (unsigned long long) graph_rejections, graph_poisoned);
            if (ggml_d143_fp8::batch_guard_enabled()) {
                GGML_LOG_INFO("D143_FP8_BATCH_GUARD summary: dev=%d checks=%llu rejected=%llu poisoned=%d pending=%llu\n",
                              device, (unsigned long long) graph_checks,
                              (unsigned long long) graph_rejections, graph_poisoned,
                              (unsigned long long) graph_pending_calls);
            }
        }
    }
};

static bool ggml_cuda_d143_graph_poisoned(ggml_backend_cuda_context & ctx) {
    if (!ggml_d143_fp8::graph_guard_enabled()) return false;
    const auto & owner = ctx.d143_fp8_states[ctx.device];
    return owner && owner->graph_poisoned;
}

// Validate before the scheduler can submit the next split or consume results.
// A failed context cannot be reused: this prototype does not replay mutable state.
static enum ggml_status ggml_cuda_d143_validate_flags(ggml_backend_cuda_context & ctx) {
    if (!ggml_d143_fp8::graph_guard_enabled()) return GGML_STATUS_SUCCESS;
    auto & owner = ctx.d143_fp8_states[ctx.device];
    if (!owner) return GGML_STATUS_SUCCESS;
    auto & state = *owner;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.graph_poisoned) return GGML_STATUS_FAILED;
    if (!state.graph_pending_calls) return GGML_STATUS_SUCCESS;
    ggml_cuda_set_device(ctx.device);
    GGML_ASSERT(state.graph_stream == ctx.stream());
    CUDA_CHECK(hipMemcpyAsync(state.graph_host_flags, state.graph_flags,
                              3 * state.graph_pending_calls * sizeof(unsigned),
                              hipMemcpyDeviceToHost, state.graph_stream));
    CUDA_CHECK(hipStreamSynchronize(state.graph_stream));
    ++state.graph_checks;
    const uint64_t calls = state.graph_pending_calls;
    uint64_t nonfinite = 0, range = 0;
    for (uint64_t i = 0; i < calls; ++i) {
        nonfinite += state.graph_host_flags[3 * i];
        range += state.graph_host_flags[3 * i + 1];
        state.endpoint_corrections += state.graph_host_flags[3 * i + 2];
    }
    state.graph_pending_calls = 0;
    if (nonfinite || range) {
        state.graph_poisoned = true;
        ++state.graph_rejections;
        GGML_LOG_ERROR("D143_FP8_GRAPH_GUARD rejected: dev=%d calls=%llu nonfinite=%llu range=%llu context_poisoned=1\n",
                       ctx.device, (unsigned long long) calls,
                   (unsigned long long) nonfinite, (unsigned long long) range);
        return GGML_STATUS_FAILED;
    }
    state.accepted += calls;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_cuda_d143_finish_graph(ggml_backend_cuda_context & ctx) {
    // Batch mode retains pending slots until the registered completion hook.
    if (ggml_d143_fp8::batch_guard_enabled()) return GGML_STATUS_SUCCESS;
    return ggml_cuda_d143_validate_flags(ctx);
}

static enum ggml_status ggml_cuda_d143_begin_batch(ggml_backend_t backend) {
    if (!ggml_d143_fp8::batch_guard_enabled()) return GGML_STATUS_SUCCESS;
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    auto & owner = ctx.d143_fp8_states[ctx.device];
    if (!owner) owner = std::make_shared<ggml_cuda_d143_fp8_state>(ctx.device);
    std::lock_guard<std::mutex> lock(owner->mutex);
    if (owner->graph_poisoned) return GGML_STATUS_FAILED;
    owner->batch_active = true;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_cuda_d143_finish_batch(ggml_backend_t backend) {
    if (!ggml_d143_fp8::batch_guard_enabled()) return GGML_STATUS_SUCCESS;
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    const auto status = ggml_cuda_d143_validate_flags(ctx);
    auto & owner = ctx.d143_fp8_states[ctx.device];
    if (owner) {
        std::lock_guard<std::mutex> lock(owner->mutex);
        owner->batch_active = false;
    }
    return status;
}

// Causal control: retain FP16 arithmetic, add the candidate's scheduling boundary.
// Compile opt-in only; never combine with FP8 mode or capture/replay.
static void ggml_cuda_d143_sync_fp16_control(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * weights, int device, int cc, int64_t row_low, int64_t row_high,
    int64_t ncols, int64_t ldc, cudaStream_t stream) {
    using namespace ggml_d143_fp8;
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP16_SYNC_CONTROL");
        return value && std::strcmp(value, "2") == 0;
    }();
    if (!enabled || mode() != 0 || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1201 ||
        src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->ne[0] != K || src0->ne[1] != M || src1->ne[0] != K || ncols != N ||
        row_low != 0 || row_high != M || ldc != M ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        dst->op_params[0] != GGML_PREC_DEFAULT || src0->op != GGML_OP_NONE || src0->view_src ||
        !src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        weights != src0->data || !selected_name(src0->name, 2)) return;
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) return;
    auto & owner = ctx.d143_fp8_states[device];
    if (!owner) owner = std::make_shared<ggml_cuda_d143_fp8_state>(device);
    auto & state = *owner;
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto start = phase_sample::clock::now();
    CUDA_CHECK(hipStreamSynchronize(stream));
    state.sync_control_wait_ms += phase_sample::elapsed(start, phase_sample::clock::now());
    ++state.sync_control_calls;
}

static bool ggml_cuda_d143_try_fp8(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * weights, const float * input, float * output, int device, int cc,
    int64_t row_low, int64_t row_high, int64_t ncols, int64_t ldc, cudaStream_t stream) {
    using namespace ggml_d143_fp8;
    const int scope = mode();
    if (!scope || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1201 ||
        src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->ne[0] != K || src0->ne[1] != M || src1->ne[0] != K || ncols != N ||
        row_low != 0 || row_high != M || ldc != M ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        dst->op_params[0] != GGML_PREC_DEFAULT || src0->op != GGML_OP_NONE || src0->view_src ||
        !src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        weights != src0->data || !selected_name(src0->name, scope)) return false;

    auto & owner = ctx.d143_fp8_states[device];
    if (!owner) owner = std::make_shared<ggml_cuda_d143_fp8_state>(device);
    auto & state = *owner;
    std::lock_guard<std::mutex> lock(state.mutex);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) {
        ++state.capture_fallbacks;
        return false;
    }
    const auto initialize_start = state.phase.enabled ? phase_sample::clock::now() : phase_sample::time_point{};
    if (!state.initialize()) return false;
    const auto initialize_end = state.phase.enabled ? phase_sample::clock::now() : phase_sample::time_point{};
    phase_sample trace(state.phase, src0, stream, device);
    trace.initialize_ms = phase_sample::elapsed(initialize_start, initialize_end);

    static const uint64_t flag_slot_limit = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_TEST_SLOTS");
        return value && std::strcmp(value, "1") == 0 ? uint64_t(1) : ggml_cuda_d143_fp8_state::GRAPH_FLAG_SLOTS;
    }();
    const bool deferred = graph_guard_enabled() && !state.phase.enabled &&
                          (!batch_guard_enabled() || state.batch_active) &&
                          device == ctx.device && stream == ctx.stream() &&
                          state.graph_pending_calls < flag_slot_limit;
    ggml_cuda_pool_alloc<unsigned> node_flags(ctx.pool(device));
    unsigned * flags = nullptr;
    if (deferred) {
        if (!state.graph_flags) {
                CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&state.graph_flags),
                                            3 * state.GRAPH_FLAG_SLOTS * sizeof(unsigned)));
            CUDA_CHECK(hipHostMalloc(reinterpret_cast<void **>(&state.graph_host_flags),
                                                3 * state.GRAPH_FLAG_SLOTS * sizeof(unsigned), hipHostMallocDefault));
        }
        if (!state.graph_pending_calls) {
            CUDA_CHECK(hipMemsetAsync(state.graph_flags, 0,
                                      3 * state.GRAPH_FLAG_SLOTS * sizeof(unsigned), stream));
            state.graph_stream = stream;
        }
        GGML_ASSERT(state.graph_stream == stream);
        flags = state.graph_flags + 3 * state.graph_pending_calls;
    } else {
        node_flags.alloc(3);
        flags = node_flags.get();
        CUDA_CHECK(hipMemsetAsync(flags, 0, 3 * sizeof(unsigned), stream));
    }
    float * as = nullptr;
    for (const auto & entry : state.entries) {
        if (entry.tensor == src0 && entry.buffer == src0->buffer && entry.data == weights) {
            as = entry.scales;
            break;
        }
    }
    if (!as) {
        if (state.entries.size() >= 128) return false;
        trace.cold = true;
        CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&as), size_t(M) * sizeof(float)));
        prepare_scales<<<M, ROW_THREADS, 0, stream>>>(reinterpret_cast<const Q4Block *>(weights), as, flags);
        CUDA_CHECK(hipGetLastError());
        state.entries.push_back({src0, src0->buffer, weights, as});
        GGML_LOG_INFO("D143_FP8_Q4K metadata: dev=%d weight=%s bytes=%zu scope=%d\n",
                      device, src0->name, size_t(M) * sizeof(float), scope);
    }
    ggml_cuda_pool_alloc<F8> a8(ctx.pool(device)), b8(ctx.pool(device));
    ggml_cuda_pool_alloc<float> bs(ctx.pool(device));
    a8.alloc(size_t(M) * K);
    b8.alloc(size_t(N) * K);
    bs.alloc(N);
    trace.setup_ms = phase_sample::elapsed(trace.begin, trace.now());
    trace.mark(0);
    const auto pack_start = trace.now();
    pack_weights<<<size_t(M) * K / 256, 32, 0, stream>>>(
        reinterpret_cast<const Q4Block *>(weights), as, a8.get(), flags);
    trace.mark(1);
    pack_activations<<<N, ROW_THREADS, 0, stream>>>(input, b8.get(), bs.get(), flags);
    CUDA_CHECK(hipGetLastError());
    trace.mark(2);
    trace.pack_submit_ms = phase_sample::elapsed(pack_start, trace.now());
    // Fault injection is an explicit diagnostic, separate from numeric/speed runs.
    static const bool inject_rejection = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_TEST_REJECT");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (deferred && batch_guard_enabled() && inject_rejection && !state.graph_pending_calls) {
        CUDA_CHECK(hipMemsetAsync(flags, 1, sizeof(unsigned), stream));
        GGML_LOG_WARN("D143_BATCH_TEST_INJECTED: dev=%d\n", device);
    }
    if (!deferred) {
        // Original eager fallback contract, including its per-node readback cost.
        unsigned host_flags[3] = {};
        const auto copy_start = trace.now();
        CUDA_CHECK(hipMemcpyAsync(host_flags, flags, sizeof(host_flags), hipMemcpyDeviceToHost, stream));
        const auto copy_end = trace.now();
        CUDA_CHECK(hipStreamSynchronize(stream));
        const auto wait_end = trace.now();
        trace.guard_copy_ms = phase_sample::elapsed(copy_start, copy_end);
        trace.guard_wait_ms = phase_sample::elapsed(copy_end, wait_end);
        trace.mark(3);
        state.endpoint_corrections += host_flags[2];
        if (host_flags[0] || host_flags[1]) {
            ++state.guard_fallbacks;
            // A deferred batch cannot publish an invalid node-guard fallback.
            if (batch_guard_enabled() && state.batch_active && !state.graph_poisoned) {
                state.graph_poisoned = true;
                ++state.graph_rejections;
            }
            GGML_LOG_WARN("D143_FP8_Q4K fallback: dev=%d weight=%s nonfinite=%u range=%u\n",
                          device, src0->name, host_flags[0], host_flags[1]);
            trace.mark(4);
            trace.finish(false);
            return false;
        }
    }
    const float alpha = 1, beta = 0;
    const auto blas_start = trace.now();
    CUBLAS_CHECK(hipblasLtMatmul(state.handle, state.desc, &alpha, a8.get(), state.a, b8.get(), state.b,
                               &beta, output, state.c, output, state.c, &state.selected.algo,
                               nullptr, 0, stream));
    trace.blas_submit_ms = phase_sample::elapsed(blas_start, trace.now());
    trace.mark(4);
    scale_output<<<(size_t(M) * N + 255) / 256, 256, 0, stream>>>(output, as, bs.get());
    CUDA_CHECK(hipGetLastError());
    trace.finish(true);
    if (deferred) ++state.graph_pending_calls;
    else ++state.accepted;
    return true;
}
