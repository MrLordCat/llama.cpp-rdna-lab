// D143 transient Q4-to-FP8 scout with constant row scales. Dual --run-gpu only.
// Full-K row scaling changes quantization relative to frozen K128 v2.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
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

using F8 = __hip_fp8_e4m3;
static_assert(std::is_same<F8, __hip_fp8_e4m3>::value, "native OCP type required");
static_assert(F8::__default_interpret == __HIP_E4M3, "storage240/FNUZ is not OCP");
struct Q4Block { __half d, dmin; unsigned char scales[12], qs[128]; };
static_assert(sizeof(Q4Block) == 144, "GGUF Q4_K ABI");
constexpr int GROUP = 128, ROW_THREADS = 256;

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


template<bool WEIGHTS>
__global__ void pack_rows(const Q4Block * q,const float * input,F8 * output,
                          float * scales,unsigned * counters,int rows,int K) {
    __shared__ float maxima[ROW_THREADS/32];
    const int row=blockIdx.x,tid=threadIdx.x,lane=tid%32,wave=tid/32;
    float maximum=0;
    for(int k=tid;k<K;k+=ROW_THREADS){
        float value=0;
        if(row<rows){
            if constexpr(WEIGHTS)value=q4_value(q[size_t(row)*K/256+k/256],k%256);
            else value=input[size_t(row)*K+k];
        }
        value=float(__float2half(value));
        if(!isfinite(value)){atomicAdd(counters,1u);value=0;}
        maximum=fmaxf(maximum,fabsf(value));
    }
    for(int d=16;d;d/=2)maximum=fmaxf(maximum,__shfl_down(maximum,d,32));
    if(lane==0)maxima[wave]=maximum;
    __syncthreads();
    if(wave==0){
        float v=lane<ROW_THREADS/32?maxima[lane]:0;
        for(int d=16;d;d/=2)v=fmaxf(v,__shfl_down(v,d,32));
        if(lane==0)maxima[0]=v;
    }
    __syncthreads();
    const float scale=maxima[0]==0?1.0f:maxima[0]/448.0f;
    if(tid==0)scales[row]=scale;
    for(int k=tid;k<K;k+=ROW_THREADS){
        float value=0;
        if(row<rows){
            if constexpr(WEIGHTS)value=q4_value(q[size_t(row)*K/256+k/256],k%256);
            else value=input[size_t(row)*K+k];
        }
        value=float(__float2half(value));
        const float normalized=value/scale;
        float packed_value=normalized;
        if(fabsf(normalized)>448.0f) {
            if(fabsf(normalized)<=448.000030517578125f) {
                atomicAdd(counters+2,1u);
                packed_value=copysignf(448.0f,normalized);
            } else atomicAdd(counters+1,1u);
        }
        output[size_t(row)*K+k]=F8(packed_value);
    }
}

// Build compact immutable metadata once; no FP8 weight cache is retained.
__global__ void prepare_weight_scales(const Q4Block * q,float * scales,
                                      unsigned * counters,int rows,int K) {
    __shared__ float maxima[ROW_THREADS/32];
    const int row=blockIdx.x,tid=threadIdx.x,lane=tid%32,wave=tid/32;
    float maximum=0;
    for(int k=tid;k<K;k+=ROW_THREADS) {
        const float value=row<rows?
            float(__float2half(q4_value(q[size_t(row)*K/256+k/256],k%256))):0.0f;
        if(!isfinite(value))atomicAdd(counters,1u);
        maximum=fmaxf(maximum,fabsf(value));
    }
    for(int d=16;d;d/=2)maximum=fmaxf(maximum,__shfl_down(maximum,d,32));
    if(lane==0)maxima[wave]=maximum;
    __syncthreads();
    if(wave==0) {
        float v=lane<ROW_THREADS/32?maxima[lane]:0.0f;
        for(int d=16;d;d/=2)v=fmaxf(v,__shfl_down(v,d,32));
        if(lane==0)maxima[0]=v;
    }
    __syncthreads();
    if(tid==0)scales[row]=maxima[0]==0?1.0f:maxima[0]/448.0f;
}

// Decode a Q4 block once, using the existing baseline's contiguous vector mapping.
__global__ void pack_static_weights(const Q4Block * q,F8 * output,
                                    const float * scales,unsigned * counters,int rows,int K) {
    const int b=blockIdx.x,lane=threadIdx.x,row=b/(K/256);
    const int base=64*(lane/8)+4*(lane%8);
#pragma unroll
    for(int half=0;half<2;++half) {
        float normalized[4];
#pragma unroll
        for(int i=0;i<4;++i) {
            float value=row<rows?float(__float2half(q4_value(q[b],base+half*32+i))):0.0f;
            if(!isfinite(value)) { atomicAdd(counters,1u); value=0.0f; }
            normalized[i]=value/scales[row];
            // A separately counted one-ULP endpoint correction preserves saturated
            // E4M3 bytes. Larger overshoots still fail the unchanged range gate.
            const float magnitude=fabsf(normalized[i]);
            if(magnitude>448.0f) {
                if(magnitude<=448.000030517578125f) {
                    atomicAdd(counters+2,1u);
                    normalized[i]=copysignf(448.0f,normalized[i]);
                } else atomicAdd(counters+1,1u);
            }
        }
        const float4 vector=make_float4(normalized[0],normalized[1],normalized[2],normalized[3]);
        const __hip_fp8x4_e4m3 packed(vector);
        reinterpret_cast<unsigned *>(output)[size_t(b)*64+base/4+half*8]=packed.__x;
    }
}

__global__ void row_scale_output(const float * raw,float * output,
                                 const float * AS,const float * BS,int M,int N,int PM){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size_t(M)*N){
        const int row=i%M,col=i/M;
        output[i]=(raw[size_t(col)*PM+row]*AS[row])*BS[col];
    }
}
struct LtGemm {
    hipblasLtHandle_t handle=nullptr;
    hipblasLtMatmulDesc_t desc=nullptr;
    hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    hipblasLtMatmulPreference_t pref=nullptr;
    hipblasLtMatmulHeuristicResult_t selected{};
    void * workspace=nullptr;
    int PM=0,PN=0;
    void initialize(int M,int N,int K){
        PM=(M+63)/64*64;PN=(N+63)/64*64;
        BLAS_OK(hipblasLtCreate(&handle));
        BLAS_OK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        const hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
        BLAS_OK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        BLAS_OK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
        BLAS_OK(hipblasLtMatrixLayoutCreate(&a,HIP_R_8F_E4M3,K,PM,K));
        BLAS_OK(hipblasLtMatrixLayoutCreate(&b,HIP_R_8F_E4M3,K,PN,K));
        BLAS_OK(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,PM,PN,PM));
        BLAS_OK(hipblasLtMatmulPreferenceCreate(&pref));
        const uint64_t limit=32*1024*1024;
        BLAS_OK(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&limit,sizeof(limit)));
        int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(handle,desc,a,b,c,c,pref,1,&selected,&count);
        std::printf("{\"library\":\"hipBLASLt\",\"device\":%d,\"padded_shape\":[%d,%d,%d],\"datatype\":\"OCP_E4M3\",\"heuristic_status\":%d,\"returned_algorithms\":%d,\"workspace_bytes\":%zu}\n",
                    d143_dual_device,PM,PN,K,int(status),count,count?selected.workspaceSize:size_t(0));
        if(status!=HIPBLAS_STATUS_SUCCESS||count!=1||selected.state!=HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("plain OCP FP8 algorithm unavailable on device "+std::to_string(d143_dual_device));
        if(selected.workspaceSize>limit)throw std::runtime_error("workspace exceeded bound");
        if(selected.workspaceSize)HIP_OK(hipMalloc(&workspace,selected.workspaceSize));
    }
    void execute(const F8 * A,const F8 * B,float * C,hipStream_t stream){
        const float alpha=1,beta=0;
        BLAS_OK(hipblasLtMatmul(handle,desc,&alpha,A,a,B,b,&beta,C,c,C,c,&selected.algo,
                               workspace,selected.workspaceSize,stream));
    }
    ~LtGemm(){
        if(workspace)(void)hipFree(workspace);
        if(pref)(void)hipblasLtMatmulPreferenceDestroy(pref);
        if(a)(void)hipblasLtMatrixLayoutDestroy(a);
        if(b)(void)hipblasLtMatrixLayoutDestroy(b);
        if(c)(void)hipblasLtMatrixLayoutDestroy(c);
        if(desc)(void)hipblasLtMatmulDescDestroy(desc);
        if(handle)(void)hipblasLtDestroy(handle);
    }
};

void run_case(const std::vector<Q4Block> & q, const std::vector<float> & input,
              int M, int N, int K, int iterations, const char * label) {
    if (K % 256 || q.size() != size_t(M) * K / 256 || input.size() != size_t(N) * K)
        throw std::runtime_error("unsupported dimensions");
    Stream stream; Blas blas(stream.p); Events events;
    LtGemm lt; lt.initialize(M,N,K);
    const int ROW_GROUP=K; // Full-K row-scale CPU reference, distinct from v2 K128.
    const size_t ak = size_t(M) * K, bk = size_t(N) * K, mn = size_t(M) * N;
    DeviceArray<Q4Block> dq(q.size()); DeviceArray<float> db(bk), as(lt.PM), bs(lt.PN), c0(mn), c1(mn), raw(size_t(lt.PM)*lt.PN);
    DeviceArray<__half> a16(ak), b16(bk); DeviceArray<F8> a8(size_t(lt.PM)*K), b8(size_t(lt.PN)*K);
    DeviceArray<unsigned> counters(3);
    dq.upload(q); db.upload(input); HIP_OK(hipMemset(counters.p, 0, 3 * sizeof(unsigned)));
    // Compact GPU metadata preparation, outside repeated arms.
    const auto prep_start=d143_dual_barrier.arrive();
    HIP_OK(hipEventRecord(events.p[0],stream.p));
    prepare_weight_scales<<<lt.PM,ROW_THREADS,0,stream.p>>>(dq.p,as.p,counters.p,M,K);
    HIP_OK(hipGetLastError());HIP_OK(hipEventRecord(events.p[1],stream.p));
    HIP_OK(hipEventSynchronize(events.p[1]));
    const auto prep_end=d143_dual_barrier.arrive();
    float prep_event=0;HIP_OK(hipEventElapsedTime(&prep_event,events.p[0],events.p[1]));
    const float prep_wall=std::chrono::duration<float,std::milli>(prep_end-prep_start).count();
    std::printf("{\"device\":%d,\"scale_prepare_event_ms\":%.6f,\"scale_prepare_dual_wall_ms\":%.6f,\"persistent_scale_bytes\":%zu,\"persistent_FP8_weight_bytes\":0}\n",
                d143_dual_device,prep_event,prep_wall,size_t(lt.PM)*sizeof(float));
    auto arm = [&](bool fp8) {
        const auto wall_start = d143_dual_barrier.arrive();
        HIP_OK(hipEventRecord(events.p[0], stream.p));
        if (fp8) pack_static_weights<<<size_t(lt.PM)*K/256,32,0,stream.p>>>(dq.p,a8.p,as.p,counters.p,M,K);
        else baseline_decode<<<q.size(),32,0,stream.p>>>(dq.p, a16.p);
        HIP_OK(hipEventRecord(events.p[1], stream.p));
        if (fp8) pack_rows<false><<<lt.PN,ROW_THREADS,0,stream.p>>>(nullptr, db.p, b8.p, bs.p, counters.p,N,K);
        else baseline_activations<<<(bk+255)/256,256,0,stream.p>>>(db.p, b16.p, bk);
        HIP_OK(hipEventRecord(events.p[2], stream.p));
        if (fp8) {
            lt.execute(a8.p,b8.p,raw.p,stream.p);
            row_scale_output<<<(mn+255)/256,256,0,stream.p>>>(raw.p,c1.p,as.p,bs.p,M,N,lt.PM);
        }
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
    std::printf("{\"device\":%d,\"endpoint_one_ulp_corrections\":%u}\n",
                d143_dual_device,flags[2]);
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
        for (int g=0;g<K/ROW_GROUP;++g) {
            std::vector<float> values(ROW_GROUP); float maximum=0;
            for (int k=0;k<ROW_GROUP;++k) {
                const int p=g*ROW_GROUP+k;
                values[k]=float(__float2half(weights ? q4_value(q[size_t(row)*K/256+p/256],p%256) : input[size_t(row)*K+p]));
                maximum=std::max(maximum,std::fabs(values[k]));
            }
            const float scale=maximum==0 ? 1.0f : maximum/448.0f;
            if (scale!=(weights ? sa : sb)[size_t(row)*(K/ROW_GROUP)+g]) ++packing_errors;
            for (int k=0;k<ROW_GROUP;++k)
                if (F8(values[k]/scale).__x!=(weights ? pa : pb)[size_t(row)*K+g*ROW_GROUP+k].__x) ++packing_errors;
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
        for (int g=0;g<K/ROW_GROUP;++g) {
            double partial=0;
            for (int i=0;i<ROW_GROUP;++i) {
                const int k=g*ROW_GROUP+i;
                const float a=float(__float2half(q4_value(q[size_t(row)*K/256+k/256],k%256)));
                const float b=float(__float2half(input[size_t(col)*K+k]));
                original+=double(a)*b; original_abs+=std::fabs(double(a)*b);
                const double product=double(float(pa[size_t(row)*K+k]))*float(pb[size_t(col)*K+k]);
                partial+=product; quantized_abs+=std::fabs(product*sa[size_t(row)*(K/ROW_GROUP)+g]*sb[size_t(col)*(K/ROW_GROUP)+g]);
            }
            const float scaled=float(partial)*sa[size_t(row)*(K/ROW_GROUP)+g];
            rounded+=scaled*sb[size_t(col)*(K/ROW_GROUP)+g];
        }
        if (std::fabs(double(baseline[size_t(col)*M+row])-original)>2e-5*std::max(original_abs,1e-8)) ++reference_errors;
        if (std::fabs(double(candidate[size_t(col)*M+row])-rounded)>2e-5*std::max(quantized_abs,1e-8)) ++reference_errors;
    }
    if (packing_errors || reference_errors) throw std::runtime_error("packing/scalar reference correctness failed");
    std::printf("{\"variant\":\"lt-gpu-scales-fp8-dual\",\"device\":%d,\"row_offset\":%d,\"case\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"packing_errors\":%u,\"reference_errors\":%u,"
                "\"saturations\":%u,\"fp8_vs_fp16_nrmse\":%.9g,\"squared_error\":%.17g,\"squared_reference\":%.17g,\"synthetic_quality_only\":true}\n",
                d143_dual_device,d143_dual_row_offset,label,M,N,K,packing_errors,reference_errors,flags[1],
                std::sqrt(squared_error/std::max(squared_reference,1e-30)),squared_error,squared_reference);
    for (int i=0;i<iterations;++i) {
        std::array<float,5> before, after;
        if (i%2==0) { before=arm(false); after=arm(true); }
        else { after=arm(true); before=arm(false); }
        std::printf("{\"variant\":\"lt-gpu-scales-fp8-dual\",\"device\":%d,\"row_offset\":%d,\"point_iteration\":%d,\"baseline_ms\":[%.6f,%.6f,%.6f,%.6f],"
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
        const bool full=std::strcmp(argv[2],"--dual-full-point")==0;
        const bool point=std::strcmp(argv[2],"--dual-point")==0 || full;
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
            constexpr int M=17408,N=1024,K=5120;
            const int SHARD=full?M:M/2;
            const auto q=read_exact<Q4Block>(argv[3],size_t(M)*K/256);
            const auto input=read_exact<float>(argv[4],size_t(N)*K);
            std::array<std::vector<Q4Block>,2> rows;
            const size_t blocks=size_t(SHARD)*K/256;
            for (int slot=0;slot<2;++slot)
                rows[slot].assign(q.begin()+(full?0:slot*blocks),q.begin()+(full?blocks:(slot+1)*blocks));
            std::printf("{\"per_device_shape\":[%d,1024,5120],\"mode\":\"%s\",\"iterations\":5}\n",SHARD,full?"replicated_full_layer_shape":"output_row_shards");
            run_dual(rows,input,SHARD,N,K,iterations,"real_q4_synthetic_activations");
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"D143 GPU SCALES ERROR: %s\n",e.what());
        return 1;
    }
}
