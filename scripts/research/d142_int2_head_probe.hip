// D142 point gate. No model server, backend discovery or hipMemGetInfo here.
// Build like d138_vecdot_probe.hip. No external sorting library is needed.
// Usage: probe head.bin hidden.f32 head.checks.txt [device=0] [reps=15]
// INT2 min/max formula follows Radiance; layout/dot/selection are independent.
#include <hip/hip_runtime.h>
#include "mtp-int2.cuh"

using namespace d142;

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define HIP_OK(call) do { const auto e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at line %d\n", hipGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define REQUIRE(ok) do { if (!(ok)) { std::fprintf(stderr, "failed: %s line %d\n", #ok, __LINE__); std::exit(3); } } while (0)

__global__ static void churn(float * data, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) data[i] += 0.001f;
}
static uint16_t half_bits(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
static std::vector<block_q8_1> q8_input(const float * x, int k) {
    std::vector<block_q8_1> out(k / 32);
    for (int g = 0; g < k / 32; ++g) {
        float am = 0; for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[g * 32 + j]));
        const float d = am / 127.0f;
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = d ? int(std::nearbyint(x[g * 32 + j] / d)) : 0;
            out[g].qs[j] = int8_t(q); sum += q;
        }
        const uint16_t ds[2] = {half_bits(d), half_bits(sum * d)};
        std::memcpy(&out[g].ds, ds, 4);
    }
    return out;
}
template<class T> static T * alloc(size_t count) {
    T * p = nullptr; HIP_OK(hipMalloc(&p, count * sizeof(T))); return p;
}
static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static float top10_prob(const std::vector<float> & scores, const std::vector<int> & order) {
    float sum = 0; for (int i = 0; i < 10; ++i) sum += std::exp(scores[order[i]] - scores[order[0]]);
    return 1.0f / sum;
}
int main(int argc, char ** argv) {
    REQUIRE(argc >= 4); setvbuf(stdout, nullptr, _IONBF, 0);
    const int device = argc > 4 ? std::atoi(argv[4]) : 0, reps = argc > 5 ? std::atoi(argv[5]) : 15;
    REQUIRE(reps >= 3);
    FILE * fp = std::fopen(argv[1], "rb"); REQUIRE(fp);
    char magic[8]; uint32_t k, n;
    REQUIRE(std::fread(magic, 1, 8, fp) == 8 && std::memcmp(magic, "D142Q6K", 7) == 0);
    REQUIRE(std::fread(&k, 4, 1, fp) == 1 && std::fread(&n, 4, 1, fp) == 1 && k % 256 == 0);
    const size_t blocks = size_t(k / 256) * n;
    std::vector<block_q6_K> weights(blocks);
    REQUIRE(std::fread(weights.data(), 210, blocks, fp) == blocks); std::fclose(fp);
    fp = std::fopen(argv[2], "rb"); REQUIRE(fp); std::fseek(fp, 0, SEEK_END);
    const long hidden_bytes = std::ftell(fp); std::rewind(fp);
    REQUIRE(hidden_bytes > 0 && hidden_bytes % (k * sizeof(float)) == 0);
    std::vector<float> hidden(hidden_bytes / sizeof(float));
    REQUIRE(std::fread(hidden.data(), sizeof(float), hidden.size(), fp) == hidden.size()); std::fclose(fp);
    for (float v : hidden) REQUIRE(std::isfinite(v));
    const int samples = int(hidden.size() / k);
    HIP_OK(hipSetDevice(device));
    auto dw = alloc<block_q6_K>(blocks);
    auto di2 = alloc<int2_group>(size_t(k / 128) * n);
    auto dx = alloc<float>(k); auto dx8 = alloc<block_q8_1>(k / 32);
    auto ref = alloc<float>(n), approx = alloc<float>(n), exact = alloc<float>(64);
    const int list_count = (n + 255) / 256;
    auto values_a = alloc<float>(list_count * 64), values_b = alloc<float>(list_count * 64);
    auto ids_a = alloc<int>(list_count * 64), ids_b = alloc<int>(list_count * 64);
    const size_t churn_count = 128 * 1024 * 1024 / sizeof(float);
    auto l2 = alloc<float>(churn_count); HIP_OK(hipMemset(l2, 0, churn_count * sizeof(float)));
    HIP_OK(hipMemcpy(dw, weights.data(), blocks * 210, hipMemcpyHostToDevice));
    std::vector<int> host_ids(n); std::iota(host_ids.begin(), host_ids.end(), 0);
    pack_int2<<<n * (k / 128), 32>>>(dw, di2, int(k)); HIP_OK(hipGetLastError()); HIP_OK(hipDeviceSynchronize());
    std::vector<int2> coords; std::vector<float> expected;
    fp = std::fopen(argv[3], "r"); REQUIRE(fp); int r, c; float v;
    while (std::fscanf(fp, "%d %d %f", &r, &c, &v) == 3) { REQUIRE(r >= 0 && r < int(n) && c >= 0 && c < int(k)); coords.push_back(make_int2(r, c)); expected.push_back(v); }
    std::fclose(fp); REQUIRE(coords.size() >= 50);
    auto dcoords = alloc<int2>(coords.size());
    auto dout = alloc<float>(coords.size());
    HIP_OK(hipMemcpy(dcoords, coords.data(), coords.size() * sizeof(int2), hipMemcpyHostToDevice));
    scalar_checks<<<1, 128>>>(dw, dcoords, dout, int(k), int(coords.size()));
    std::vector<float> got(coords.size()); HIP_OK(hipMemcpy(got.data(), dout, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) REQUIRE(std::fabs(got[i] - expected[i]) < 1e-6f);
    std::printf("D142_SCALAR_CHECKS=%zu PASS head_bytes=%zu int2_bytes=%zu samples=%d device=%d\n",
                got.size(), blocks * 210, size_t(n) * (k / 128) * sizeof(int2_group), samples, device);
    const auto candidate = [&]() {
        project_int2<<<(n + 3) / 4, dim3(32, 4)>>>(di2, dx, approx, int(k), int(n));
        select_blocks<<<list_count, 256>>>(approx, values_a, ids_a, int(n));
        float * va = values_a, * vb = values_b; int * ia = ids_a, * ib = ids_b;
        for (int count = list_count; count > 1; count = (count + 1) / 2) {
            merge_top64<<<(count + 1) / 2, 128>>>(va, ia, vb, ib, count);
            std::swap(va, vb); std::swap(ia, ib);
        }
        project_q6<<<64, dim3(32, 8)>>>(dw, dx8, exact, int(k), ia);
        return ia;
    };
    hipEvent_t start, stop; HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&stop));
    std::vector<float> full_times, candidate_times;
    int matched = 0, recall10 = 0; float max_conf_delta = 0, max_rerank_error = 0;
    for (int sample = 0; sample < samples; ++sample) {
        HIP_OK(hipMemcpy(dx, hidden.data() + sample * k, k * sizeof(float), hipMemcpyHostToDevice));
        const auto x8 = q8_input(hidden.data() + sample * k, int(k));
        HIP_OK(hipMemcpy(dx8, x8.data(), x8.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));
        project_q6<<<n, dim3(32, 8)>>>(dw, dx8, ref, int(k), nullptr);
        const int * selected = candidate(); HIP_OK(hipGetLastError());
        std::vector<float> reference(n), reranked(64);
        std::vector<int> top(64), ref_order = host_ids;
        HIP_OK(hipMemcpy(reference.data(), ref, n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(top.data(), selected, 64 * sizeof(int), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(reranked.data(), exact, 64 * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> coarse(n);
        HIP_OK(hipMemcpy(coarse.data(), approx, n * sizeof(float), hipMemcpyDeviceToHost));
        auto coarse_order = host_ids;
        std::partial_sort(coarse_order.begin(), coarse_order.begin() + 64, coarse_order.end(),
                  [&](int a, int b) { return better(coarse[a], a, coarse[b], b); });
        for (int i = 0; i < 64; ++i) REQUIRE(top[i] == coarse_order[i]);
        for (int i = 0; i < 64; ++i) {
            REQUIRE(std::isfinite(reference[top[i]]) && std::isfinite(reranked[i]));
            max_rerank_error = std::max(max_rerank_error, std::fabs(reference[top[i]] - reranked[i]));
        }
        const auto cmp = [&](int a, int b) { return reference[a] > reference[b]; };
        std::partial_sort(ref_order.begin(), ref_order.begin() + 10, ref_order.end(), cmp);
        std::sort(top.begin(), top.end(), cmp);
        matched += top[0] == ref_order[0];
        for (int i = 0; i < 10; ++i) recall10 += std::find(top.begin(), top.end(), ref_order[i]) != top.end();
        max_conf_delta = std::max(max_conf_delta, std::fabs(top10_prob(reference, top) - top10_prob(reference, ref_order)));
        if (sample < 4) {
            for (int rep = 0; rep < reps + 3; ++rep) {
                // Alternate arms, cold cache before each arm, no host transfer in the timed interval.
                for (int arm = 0; arm < 2; ++arm) {
                    const bool cheap = (arm + rep) % 2;
                    churn<<<1024, 256>>>(l2, churn_count);
                    HIP_OK(hipEventRecord(start));
                    if (cheap) candidate(); else project_q6<<<n, dim3(32, 8)>>>(dw, dx8, ref, int(k), nullptr);
                    HIP_OK(hipEventRecord(stop)); HIP_OK(hipEventSynchronize(stop));
                    float ms; HIP_OK(hipEventElapsedTime(&ms, start, stop));
                    if (rep >= 3) (cheap ? candidate_times : full_times).push_back(ms);
                }
            }
        }
    }
    REQUIRE(max_rerank_error == 0);
    std::printf("D142_RECALL top1=%d/%d top10=%d/%d rerank_max_error=%.9g confidence_max_delta=%.9g\n",
                matched, samples, recall10, samples * 10, max_rerank_error, max_conf_delta);
    std::printf("D142_POINT full_q6_median_ms=%.6f int2_sort_rerank_median_ms=%.6f speedup=%.4f timings=%zu\n",
                median(full_times), median(candidate_times), median(full_times) / median(candidate_times), full_times.size());
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipEventDestroy(start)); HIP_OK(hipEventDestroy(stop));
    for (void * p : {static_cast<void *>(dw), static_cast<void *>(di2), static_cast<void *>(dx), static_cast<void *>(dx8),
         static_cast<void *>(ref), static_cast<void *>(approx), static_cast<void *>(exact),
         static_cast<void *>(values_a), static_cast<void *>(values_b), static_cast<void *>(ids_a), static_cast<void *>(ids_b), static_cast<void *>(l2),
         static_cast<void *>(dcoords), static_cast<void *>(dout)}) HIP_OK(hipFree(p));
    return 0;
}