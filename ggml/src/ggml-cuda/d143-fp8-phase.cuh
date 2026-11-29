// D143 diagnostic only. Sampling synchronizes; traced tok/s is not a speed claim.
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <map>

namespace ggml_d143_fp8 {
struct phase_store {
    bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    std::map<const ggml_tensor *, unsigned> calls;
    std::array<hipEvent_t, 6> events{};
    ~phase_store() {
        for (auto event : events) if (event) (void) hipEventDestroy(event);
    }
};

struct phase_sample {
    using clock = std::chrono::steady_clock;
    using time_point = clock::time_point;
    phase_store & store;
    const ggml_tensor * weight;
    hipStream_t stream;
    int device;
    unsigned ordinal = 0;
    bool active = false, cold = false;
    time_point begin{};
    double initialize_ms = 0, pre_wait_ms = 0, setup_ms = 0, pack_submit_ms = 0;
    double guard_copy_ms = 0, guard_wait_ms = 0, blas_submit_ms = 0;

    phase_sample(phase_store & source, const ggml_tensor * tensor, hipStream_t s, int id)
        : store(source), weight(tensor), stream(s), device(id) {
        if (!store.enabled) return;
        ordinal = ++store.calls[weight];
        active = ordinal <= 2;
        if (!active) return;
        if (!store.events[0]) for (auto & event : store.events) CUDA_CHECK(hipEventCreate(&event));
        const auto pre = clock::now();
        CUDA_CHECK(hipStreamSynchronize(stream));
        begin = clock::now();
        pre_wait_ms = elapsed(pre, begin);
    }
    time_point now() const { return active ? clock::now() : time_point{}; }
    static double elapsed(time_point a, time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    void mark(unsigned index) {
        if (active) CUDA_CHECK(hipEventRecord(store.events[index], stream));
    }
    void finish(bool accepted) {
        if (!active) return;
        mark(5);
        const auto completion_begin = clock::now();
        CUDA_CHECK(hipEventSynchronize(store.events[5]));
        const auto end = clock::now();
        std::array<float, 6> gpu{};
        bool valid = true;
        for (unsigned i = 0; i < 5; ++i) {
            CUDA_CHECK(hipEventElapsedTime(&gpu[i], store.events[i], store.events[i + 1]));
            valid = valid && std::isfinite(gpu[i]) && gpu[i] >= 0;
        }
        CUDA_CHECK(hipEventElapsedTime(&gpu[5], store.events[0], store.events[5]));
        valid = valid && std::isfinite(gpu[5]) && gpu[5] > 0;
        GGML_LOG_INFO("D143_FP8_PHASE {\"device\":%d,\"weight\":\"%s\",\"ordinal\":%u,\"cold_metadata\":%s,\"accepted\":%s,"
                      "\"initialize_host_ms\":%.6f,\"preceding_wait_ms\":%.6f,\"setup_host_ms\":%.6f,\"pack_submit_host_ms\":%.6f,"
                      "\"guard_copy_host_ms\":%.6f,\"guard_wait_host_ms\":%.6f,\"blas_submit_host_ms\":%.6f,"
                      "\"completion_wait_ms\":%.6f,\"sample_host_ms\":%.6f,\"gpu_ms\":[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f],\"gpu_valid\":%s}\n",
                      device, weight->name, ordinal, cold ? "true" : "false", accepted ? "true" : "false",
                      initialize_ms, pre_wait_ms, setup_ms, pack_submit_ms, guard_copy_ms, guard_wait_ms, blas_submit_ms,
                      elapsed(completion_begin, end), elapsed(begin, end),
                      gpu[0], gpu[1], gpu[2], gpu[3], gpu[4], gpu[5], valid ? "true" : "false");
    }
};
} // namespace ggml_d143_fp8