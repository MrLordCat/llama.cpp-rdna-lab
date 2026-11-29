// D143 concurrent dual-GPU register-v2 repeat. Explicit --run-gpu only.
// Row-sharded point; the frozen single-device v2 kernel and arithmetic are unchanged.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hipblas/hipblas.h>
#include <rocwmma/rocwmma.hpp>
#include "d143_fp8_register_coords.h"
#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>


#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

// One process owns both devices. Both workers enter and finish each arm together.
class DualBarrier {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    std::condition_variable changed;
    unsigned waiting = 0, generation = 0;
    bool cancelled = false;
    Clock::time_point stamp{};
public:
    Clock::time_point arrive() {
        std::unique_lock<std::mutex> lock(mutex);
        if (cancelled) throw std::runtime_error("dual worker cancelled");
        const unsigned turn = generation;
        if (++waiting == 2) {
            waiting = 0;
            stamp = Clock::now();
            ++generation;
            changed.notify_all();
        } else {
            changed.wait(lock, [&] { return cancelled || generation != turn; });
        }
        if (cancelled) throw std::runtime_error("dual worker cancelled");
        return stamp;
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex);
        cancelled = true;
        changed.notify_all();
    }
    void reset() {
        std::lock_guard<std::mutex> lock(mutex);
        waiting = 0; cancelled = false;
    }
};
DualBarrier d143_dual_barrier;
thread_local int d143_dual_device = -1, d143_dual_row_offset = 0;

using F8 = rocwmma::float8_t;
static_assert(std::is_same<F8, __hip_fp8_e4m3>::value, "native OCP type required");
static_assert(F8::__default_interpret == __HIP_E4M3, "storage240/FNUZ is not OCP");
struct Q4Block { __half d, dmin; unsigned char scales[12], qs[128]; };
static_assert(sizeof(Q4Block) == 144, "GGUF Q4_K ABI");
constexpr int GROUP = 128, BM = 32, BN = 64, THREADS = 128;

#define HIP_OK(call) do { const auto d143_hip_status = (call); if (d143_hip_status != hipSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(d143_hip_status)); } while (0)
#define BLAS_OK(call) do { const auto d143_blas_status = (call); if (d143_blas_status != HIPBLAS_STATUS_SUCCESS) \
    throw std::runtime_error(std::string(#call) + ": status=" + std::to_string(int(d143_blas_status))); } while (0)

__host__ __device__ float q4_value(const Q4Block & b, int index) {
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

// Same 32-thread/256-value mapping as convert.cu's Q4_K -> FP16 converter.
__global__ void baseline_decode(const Q4Block * q, __half * dst) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const int base = 64 * (lane / 8) + 4 * (lane % 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[b * 256 + base + i] = __float2half(q4_value(q[b], base + i));
        dst[b * 256 + base + i + 32] = __float2half(q4_value(q[b], base + i + 32));
    }
}
__global__ void baseline_activations(const float * src, __half * dst, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2half(src[i]);
}

// Two independent K=128 groups per 64-thread CTA; no cross-wave reduction.
// FP16 rounding matches the current operands before the additional FP8 rounding.
template<bool WEIGHTS>
__global__ void pack_groups(const Q4Block * q, const float * input, F8 * output,
                            float * scales, unsigned * counters, int K) {
    const int blocks_per_row = K / 256;
    const int row = blockIdx.x / blocks_per_row, kb = blockIdx.x % blocks_per_row;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    float values[4], maximum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = wave * 128 + lane + i * 32;
        float value;
        if constexpr (WEIGHTS) value = q4_value(q[blockIdx.x], p);
        else value = input[size_t(row) * K + kb * 256 + p];
        value = float(__float2half(value));
        if (!isfinite(value)) { atomicAdd(counters, 1u); value = 0; }
        values[i] = value;
        maximum = fmaxf(maximum, fabsf(value));
    }
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_down(maximum, delta, 32));
    maximum = __shfl(maximum, 0, 32);
    const float scale = maximum == 0 ? 1.0f : maximum / 448.0f;
    if (lane == 0) scales[size_t(row) * (K / GROUP) + 2 * kb + wave] = scale;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float normalized = values[i] / scale;
        if (fabsf(normalized) > 448.0f) atomicAdd(counters + 1, 1u);
        output[size_t(row) * K + kb * 256 + wave * 128 + lane + i * 32] = F8(normalized);
    }
}

__global__ void fp8_group_gemm(const F8 * A, const F8 * B, const float * AS,
                              const float * BS, float * C, int M, int N, int K) {
    // A/B LDS only. Group partials and scaled totals never leave registers.
    __shared__ __align__(16) unsigned char a_tile[BM * GROUP];
    __shared__ __align__(16) unsigned char b_tile[BN * GROUP];
    const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int wm = (wave / 2) * 16, wn = (wave % 2) * 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, groups = K / GROUP;
    using AF = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, F8, rocwmma::row_major>;
    using BF = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, F8, rocwmma::col_major>;
    using CF = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float>;
    using SF = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float, rocwmma::col_major>;
#if defined(__HIP_DEVICE_COMPILE__)
    using Config = rocwmma::GetIOConfig_t<SF>;
    using Layout = typename Config::IOLayout::MatrixLayout;
    using Expected = rocwmma::MatrixLayout::RowOrthoInt<16, 16, float, 16, 1>;
    static_assert(std::is_same<Layout, Expected>::value, "unverified SDK accumulator layout");
    static_assert(Config::IOLayout::VW == 8 && SF::num_elements == 8, "unverified storage width");
    static_assert(Layout::Traits::WaveSize == 32, "wave32 layout required");
    constexpr auto offset = Layout::cumulativeOffset(0u);
    static_assert(rocwmma::get<0>(offset) == 0 && rocwmma::get<1>(offset) == 0,
                  "one contiguous vector per lane required");
#endif
    SF totals[2];
    rocwmma::fill_fragment(totals[0], 0.0f);
    rocwmma::fill_fragment(totals[1], 0.0f);
    for (int g = 0; g < groups; ++g) {
        for (int i = tid; i < BM * GROUP; i += THREADS) {
            const int row = i / GROUP, k = i % GROUP;
            a_tile[i] = m0 + row < M ? A[size_t(m0 + row) * K + g * GROUP + k].__x : 0;
        }
        for (int i = tid; i < BN * GROUP; i += THREADS) {
            const int col = i / GROUP, k = i % GROUP;
            b_tile[i] = n0 + col < N ? B[size_t(n0 + col) * K + g * GROUP + k].__x : 0;
        }
        __syncthreads();
        CF accum[2];
        rocwmma::fill_fragment(accum[0], 0.0f);
        rocwmma::fill_fragment(accum[1], 0.0f);
    #pragma unroll 1
        for (int k = 0; k < GROUP; k += 16) {
            AF a;
            rocwmma::load_matrix_sync(a, reinterpret_cast<const F8 *>(a_tile) + wm * GROUP + k, GROUP);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                BF b;
                rocwmma::load_matrix_sync(b, reinterpret_cast<const F8 *>(b_tile) + (wn + j * 16) * GROUP + k, GROUP);
                rocwmma::mma_sync(accum[j], a, b, accum[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // The SDK transforms native MMA order into verified storage order.
            auto stored = rocwmma::apply_data_layout<rocwmma::col_major>(accum[j]);
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const auto coord = d143_register::storage_coord(lane, e);
                const int row = m0 + wm + int(coord.row);
                const int col = n0 + wn + j * 16 + int(coord.col);
                if (row < M && col < N) {
                    const float scaled = stored[e] * AS[size_t(row) * groups + g];
                    totals[j][e] += scaled * BS[size_t(col) * groups + g];
                }
            }
        }
        __syncthreads(); // Every wave finishes A/B reads before the next overwrite.
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) {
            const auto coord = d143_register::storage_coord(lane, e);
            const int row = m0 + wm + int(coord.row);
            const int col = n0 + wn + j * 16 + int(coord.col);
            if (row < M && col < N) C[size_t(col) * M + row] = totals[j][e];
        }
    }
}

template<typename T> struct DeviceArray {
    T * p = nullptr; size_t count;
    explicit DeviceArray(size_t n) : count(n) { HIP_OK(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }
    ~DeviceArray() { if (p) (void) hipFree(p); }
    DeviceArray(const DeviceArray &) = delete;
    void upload(const std::vector<T> & v) { HIP_OK(hipMemcpy(p, v.data(), count * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> download() const {
        std::vector<T> v(count); HIP_OK(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost)); return v;
    }
};
struct Stream {
    hipStream_t p; Stream() { HIP_OK(hipStreamCreateWithFlags(&p, hipStreamNonBlocking)); }
    ~Stream() { (void) hipStreamDestroy(p); }
};
struct Blas {
    hipblasHandle_t p; explicit Blas(hipStream_t stream) { BLAS_OK(hipblasCreate(&p)); BLAS_OK(hipblasSetStream(p, stream)); }
    ~Blas() { hipblasDestroy(p); }
};
struct Events {
    hipEvent_t p[4]; Events() { for (auto & e : p) HIP_OK(hipEventCreate(&e)); }
    ~Events() { for (auto e : p) (void) hipEventDestroy(e); }
};

template<typename T> std::vector<T> read_exact(const char * path, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != std::streamoff(count * sizeof(T))) throw std::runtime_error("unexpected input size");
    std::vector<T> data(count); in.seekg(0); in.read(reinterpret_cast<char *>(data.data()), count * sizeof(T));
    if (!in) throw std::runtime_error("truncated input"); return data;
}
std::vector<int> sample_indices(int size) {
    std::vector<int> v{0, std::min(1, size - 1), size / 2, size - 1};
    std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v;
}

void run_case(const std::vector<Q4Block> & q, const std::vector<float> & input,
              int M, int N, int K, int iterations, const char * label) {
    if (K % 256 || q.size() != size_t(M) * K / 256 || input.size() != size_t(N) * K)
        throw std::runtime_error("unsupported dimensions");
    Stream stream; Blas blas(stream.p); Events events;
    const size_t ak = size_t(M) * K, bk = size_t(N) * K, mn = size_t(M) * N;
    DeviceArray<Q4Block> dq(q.size()); DeviceArray<float> db(bk), as(ak / GROUP), bs(bk / GROUP), c0(mn), c1(mn);
    DeviceArray<__half> a16(ak), b16(bk); DeviceArray<F8> a8(ak), b8(bk);
    DeviceArray<unsigned> counters(2);
    dq.upload(q); db.upload(input); HIP_OK(hipMemset(counters.p, 0, 2 * sizeof(unsigned)));
    auto arm = [&](bool fp8) {
        const auto wall_start = d143_dual_barrier.arrive();
        HIP_OK(hipEventRecord(events.p[0], stream.p));
        if (fp8) pack_groups<true><<<q.size(),64,0,stream.p>>>(dq.p, nullptr, a8.p, as.p, counters.p, K);
        else baseline_decode<<<q.size(),32,0,stream.p>>>(dq.p, a16.p);
        HIP_OK(hipEventRecord(events.p[1], stream.p));
        if (fp8) pack_groups<false><<<bk/256,64,0,stream.p>>>(nullptr, db.p, b8.p, bs.p, counters.p, K);
        else baseline_activations<<<(bk+255)/256,256,0,stream.p>>>(db.p, b16.p, bk);
        HIP_OK(hipEventRecord(events.p[2], stream.p));
        if (fp8) fp8_group_gemm<<<dim3((N+BN-1)/BN,(M+BM-1)/BM),THREADS,0,stream.p>>>(a8.p,b8.p,as.p,bs.p,c1.p,M,N,K);
        else {
            const float alpha = 1, beta = 0;
            BLAS_OK(hipblasGemmEx(blas.p, HIPBLAS_OP_T, HIPBLAS_OP_N, M,N,K,
                                 &alpha,a16.p,HIP_R_16F,K,b16.p,HIP_R_16F,K,
                                 &beta,c0.p,HIP_R_32F,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
        }
        HIP_OK(hipGetLastError()); HIP_OK(hipEventRecord(events.p[3], stream.p));
        HIP_OK(hipEventSynchronize(events.p[3]));
        const auto wall_end = d143_dual_barrier.arrive();
        std::array<float,5> ms{};
        ms[4] = std::chrono::duration<float, std::milli>(wall_end-wall_start).count();
        for (int j=0;j<3;++j) HIP_OK(hipEventElapsedTime(&ms[j],events.p[j],events.p[j+1]));
        HIP_OK(hipEventElapsedTime(&ms[3],events.p[0],events.p[3])); return ms;
    };
    arm(false); arm(true); // Untimed correctness/warmup. No timing claim from this pair.
    auto flags=counters.download();
    if (flags[0] || flags[1]) throw std::runtime_error("non-finite or saturated FP8 input");
    auto baseline=c0.download(), candidate=c1.download(), sa=as.download(), sb=bs.download();
    auto pa=a8.download(), pb=b8.download();
    unsigned packing_errors=0, reference_errors=0;
    double squared_error=0, squared_reference=0;
    for (size_t i=0;i<mn;++i) {
        if (!std::isfinite(baseline[i]) || !std::isfinite(candidate[i])) throw std::runtime_error("non-finite output");
        const double e=double(candidate[i])-baseline[i]; squared_error+=e*e; squared_reference+=double(baseline[i])*baseline[i];
    }
    auto check_packing = [&](bool weights, int row) {
        for (int g=0;g<K/GROUP;++g) {
            float values[GROUP], maximum=0;
            for (int k=0;k<GROUP;++k) {
                const int p=g*GROUP+k;
                values[k]=float(__float2half(weights ? q4_value(q[size_t(row)*K/256+p/256],p%256) : input[size_t(row)*K+p]));
                maximum=std::max(maximum,std::fabs(values[k]));
            }
            const float scale=maximum==0 ? 1.0f : maximum/448.0f;
            if (scale!=(weights ? sa : sb)[size_t(row)*(K/GROUP)+g]) ++packing_errors;
            for (int k=0;k<GROUP;++k)
                if (F8(values[k]/scale).__x!=(weights ? pa : pb)[size_t(row)*K+g*GROUP+k].__x) ++packing_errors;
        }
    };
    const bool full_small = M <= 33 && N <= 65;
    auto checked_rows = sample_indices(M), checked_cols = sample_indices(N);
    if (full_small) {
        checked_rows.resize(M); checked_cols.resize(N);
        for (int i=0;i<M;++i) checked_rows[i]=i;
        for (int i=0;i<N;++i) checked_cols[i]=i;
    }
    for (int row:checked_rows) check_packing(true,row);
    for (int col:checked_cols) check_packing(false,col);
    for (int row:checked_rows) for (int col:checked_cols) {
        double original=0, original_abs=0, quantized_abs=0; float rounded=0;
        for (int g=0;g<K/GROUP;++g) {
            double partial=0;
            for (int i=0;i<GROUP;++i) {
                const int k=g*GROUP+i;
                const float a=float(__float2half(q4_value(q[size_t(row)*K/256+k/256],k%256)));
                const float b=float(__float2half(input[size_t(col)*K+k]));
                original+=double(a)*b; original_abs+=std::fabs(double(a)*b);
                const double product=double(float(pa[size_t(row)*K+k]))*float(pb[size_t(col)*K+k]);
                partial+=product; quantized_abs+=std::fabs(product*sa[size_t(row)*(K/GROUP)+g]*sb[size_t(col)*(K/GROUP)+g]);
            }
            const float scaled=float(partial)*sa[size_t(row)*(K/GROUP)+g];
            rounded+=scaled*sb[size_t(col)*(K/GROUP)+g];
        }
        if (std::fabs(double(baseline[size_t(col)*M+row])-original)>2e-5*std::max(original_abs,1e-8)) ++reference_errors;
        if (std::fabs(double(candidate[size_t(col)*M+row])-rounded)>2e-5*std::max(quantized_abs,1e-8)) ++reference_errors;
    }
    if (packing_errors || reference_errors) throw std::runtime_error("packing/scalar reference correctness failed");
    std::printf("{\"variant\":\"register-v2-dual\",\"device\":%d,\"row_offset\":%d,\"case\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"packing_errors\":%u,\"reference_errors\":%u,"
                "\"saturations\":%u,\"fp8_vs_fp16_nrmse\":%.9g,\"squared_error\":%.17g,\"squared_reference\":%.17g,\"synthetic_quality_only\":true}\n",
                d143_dual_device,d143_dual_row_offset,label,M,N,K,packing_errors,reference_errors,flags[1],
                std::sqrt(squared_error/std::max(squared_reference,1e-30)),squared_error,squared_reference);
    for (int i=0;i<iterations;++i) {
        std::array<float,5> before, after;
        if (i%2==0) { before=arm(false); after=arm(true); }
        else { after=arm(true); before=arm(false); }
        std::printf("{\"variant\":\"register-v2-dual\",\"device\":%d,\"row_offset\":%d,\"point_iteration\":%d,\"baseline_ms\":[%.6f,%.6f,%.6f,%.6f],"
                    "\"candidate_ms\":[%.6f,%.6f,%.6f,%.6f],\"baseline_wall_ms\":%.6f,"
                    "\"candidate_wall_ms\":%.6f,\"wall_includes_both_devices\":true,\"allocation_timed\":false}\n",
                    d143_dual_device,d143_dual_row_offset,i,before[0],before[1],before[2],before[3],
                    after[0],after[1],after[2],after[3],before[4],after[4]);
    }
}


void run_dual(const std::array<std::vector<Q4Block>,2> & rows,
              const std::vector<float> & input, int M, int N, int K,
              int iterations, const char * label) {
    d143_dual_barrier.reset();
    std::array<std::exception_ptr,2> failures{};
    std::array<std::thread,2> workers;
    for (int slot=0;slot<2;++slot) {
        workers[slot]=std::thread([&,slot] {
            try {
                d143_dual_device=1-slot;
                d143_dual_row_offset=slot*M;
                HIP_OK(hipSetDevice(d143_dual_device));
                run_case(rows[slot],input,M,N,K,iterations,label);
            } catch (...) {
                failures[slot]=std::current_exception();
                d143_dual_barrier.cancel();
            }
        });
    }
    for (auto & worker:workers) worker.join();
    for (const auto & failure:failures) if (failure) std::rethrow_exception(failure);
}

int main(int argc,char ** argv) {
    // Invalid/default invocations call no HIP API, including discovery.
    if (argc<3 || std::strcmp(argv[1],"--run-gpu")!=0) {
        std::fprintf(stderr,"Explicit approved --run-gpu --dual-check or --dual-point WEIGHTS ACTIVATIONS [5] required.\n");
        return 2;
    }
    try {
        const bool check=std::strcmp(argv[2],"--dual-check")==0;
        const bool point=std::strcmp(argv[2],"--dual-point")==0;
        if ((check && argc!=3) || (point && argc!=5 && argc!=6) || (!check && !point))
            throw std::runtime_error("dual-only argument contract");
        const int iterations=point && argc==6?std::stoi(argv[5]):5;
        if (iterations!=5) throw std::runtime_error("approved repeat is exactly five pairs");
        // Discovery happens serially before any work starts.
        for (int device:{1,0}) {
            HIP_OK(hipSetDevice(device));
            hipDeviceProp_t properties{};
            HIP_OK(hipGetDeviceProperties(&properties,device));
            if (std::string(properties.gcnArchName).find("gfx1201")!=0 || properties.warpSize!=32)
                throw std::runtime_error("two gfx1201 wave32 devices required");
        }
        std::printf("{\"devices\":[1,0],\"partition\":\"output_rows\",\"concurrent\":true,\"mode\":\"%s\",\"timed_upload\":false,\"wall_timer\":\"barrier_before_submission_to_both_completed\"}\n",check?"check":"point");
        if (check) {
            for (int mode=0;mode<5;++mode) {
                const int M=mode==0?1:mode==4?33:17, N=mode==0?1:mode==4?65:19, K=mode>=3?512:256;
                std::array<std::vector<Q4Block>,2> rows;
                for (int slot=0;slot<2;++slot) {
                    rows[slot].resize(size_t(M)*K/256);
                    for (size_t b=0;b<rows[slot].size();++b) {
                        const size_t global_b=b+slot*rows[slot].size();
                        auto & q=rows[slot][b];
                        q.d=__float2half(mode==0?0.0f:0.03125f);
                        q.dmin=__float2half(0.0078125f);
                        for (int s=0;s<12;++s) q.scales[s]=mode==0?0:unsigned((s*37+global_b*11)%256);
                        for (int k=0;k<128;++k) q.qs[k]=unsigned((k*13+global_b*19)%256);
                    }
                }
                std::vector<float> input(size_t(N)*K);
                for (size_t i=0;i<input.size();++i) input[i]=mode==0?0:float(int(i%29)-14)/16;
                if (mode==2) { std::fill(input.begin(),input.end(),0); input[K+7]=32; }
                if (mode==4) {
                    for (int col=0;col<N;++col) for (int g=0;g<K/GROUP;++g)
                        for (int k=0;k<GROUP;++k) {
                            const size_t p=size_t(col)*K+g*GROUP+k;
                            input[p]=std::ldexp(input[p],(col*3+g*5)%9-4);
                        }
                }
                run_dual(rows,input,M,N,K,0,mode==0?"zeros":mode==1?"tails":mode==2?"outlier":mode==3?"group_scales":"all_waves_tails");
            }
        } else {
            constexpr int M=17408,N=1024,K=5120,SHARD=M/2;
            const auto q=read_exact<Q4Block>(argv[3],size_t(M)*K/256);
            const auto input=read_exact<float>(argv[4],size_t(N)*K);
            std::array<std::vector<Q4Block>,2> rows;
            const size_t blocks=size_t(SHARD)*K/256;
            for (int slot=0;slot<2;++slot)
                rows[slot].assign(q.begin()+slot*blocks,q.begin()+(slot+1)*blocks);
            std::printf("{\"full_shape\":[17408,1024,5120],\"shard_rows\":[8704,8704],\"iterations\":5}\n");
            run_dual(rows,input,SHARD,N,K,iterations,"real_q4_synthetic_activations");
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"D143 DUAL ERROR: %s\n",e.what());
        return 1;
    }
}
