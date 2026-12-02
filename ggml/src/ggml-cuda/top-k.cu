#include "argsort.cuh"
#include "top-k.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2)
#        define CUB_TOP_K_AVAILABLE
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2
#endif      // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

// D145: chunked top-k for long rows and small k without CUB (HIP). The bitonic
// argsort fallback is limited to 1024 columns, so a vocabulary-sized row (MTP
// draft sampler, 248k logits) fell back to the CPU sampler and paid a 1 MB
// logits copy plus a host sort per draft token. Pass 1 selects the k best of
// every TOPK_CHUNK columns, pass 2 merges the per-chunk candidates of a row.
// Order: value descending, ties by lower index (-inf and other values are
// ordinary candidates, so k <= ncols always yields k distinct indices).
#define TOPK_CHUNK   4096
#define TOPK_THREADS 256

bool ggml_cuda_top_k_chunked_supported(int64_t ncols, int64_t k) {
    const int64_t nchunks = (ncols + TOPK_CHUNK - 1) / TOPK_CHUNK;
    return k >= 1 && k <= GGML_CUDA_TOP_K_CHUNKED_MAX_K && nchunks * k <= TOPK_CHUNK;
}

// select the k best entries of sv/si[0..n) (si < 0 marks a taken/invalid slot)
static __device__ void top_k_block_select(float * sv, int * si, const int n, const int k,
                                          float * red_v, int * red_p, float * out_v, int * out_i) {
    const int tid = threadIdx.x;
    for (int r = 0; r < k; ++r) {
        float best = 0.0f;
        int   bpos = -1;
        for (int p = tid; p < n; p += TOPK_THREADS) {
            const int idx = si[p];
            if (idx < 0) {
                continue;
            }
            const float v = sv[p];
            if (bpos < 0 || v > best || (v == best && idx < si[bpos])) {
                best = v;
                bpos = p;
            }
        }
        red_v[tid] = best;
        red_p[tid] = bpos;
        __syncthreads();
#pragma unroll
        for (int s = TOPK_THREADS/2; s > 0; s >>= 1) {
            if (tid < s) {
                const int po = red_p[tid + s];
                const int pm = red_p[tid];
                if (po >= 0 && (pm < 0 || red_v[tid + s] > red_v[tid] ||
                                (red_v[tid + s] == red_v[tid] && si[po] < si[pm]))) {
                    red_v[tid] = red_v[tid + s];
                    red_p[tid] = po;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int p = red_p[0];
            if (p >= 0) {
                out_v[r] = red_v[0];
                out_i[r] = si[p];
                si[p]    = -1;
            } else {
                out_v[r] = -INFINITY;
                out_i[r] = -1;
            }
        }
        __syncthreads();
    }
}

static __global__ void top_k_chunk_pass(const float * __restrict__ src, float * __restrict__ tmp_v,
                                        int * __restrict__ tmp_i, const int ncols, const int k, const int nchunks) {
    __shared__ float sv[TOPK_CHUNK];
    __shared__ int   si[TOPK_CHUNK];
    __shared__ float red_v[TOPK_THREADS];
    __shared__ int   red_p[TOPK_THREADS];

    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int c0    = chunk * TOPK_CHUNK;
    const int n     = min(TOPK_CHUNK, ncols - c0);
    const float * x = src + (int64_t) row * ncols + c0;

    for (int p = threadIdx.x; p < n; p += TOPK_THREADS) {
        sv[p] = x[p];
        si[p] = c0 + p;
    }
    __syncthreads();

    const int64_t o = ((int64_t) row * nchunks + chunk) * k;
    top_k_block_select(sv, si, n, k, red_v, red_p, tmp_v + o, tmp_i + o);
}

static __global__ void top_k_merge_pass(const float * __restrict__ tmp_v, const int * __restrict__ tmp_i,
                                        int * __restrict__ dst, const int k, const int nchunks) {
    __shared__ float sv[TOPK_CHUNK];
    __shared__ int   si[TOPK_CHUNK];
    __shared__ float red_v[TOPK_THREADS];
    __shared__ int   red_p[TOPK_THREADS];
    __shared__ float out_v[GGML_CUDA_TOP_K_CHUNKED_MAX_K];

    const int row = blockIdx.x;
    const int n   = nchunks * k;
    const int64_t o = (int64_t) row * n;

    for (int p = threadIdx.x; p < n; p += TOPK_THREADS) {
        sv[p] = tmp_v[o + p];
        si[p] = tmp_i[o + p];
    }
    __syncthreads();

    top_k_block_select(sv, si, n, k, red_v, red_p, out_v, dst + (int64_t) row * k);
}

static void top_k_chunked_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                               const int ncols, const int nrows, const int k, cudaStream_t stream) {
    const int nchunks = (ncols + TOPK_CHUNK - 1) / TOPK_CHUNK;
    ggml_cuda_pool_alloc<float> tmp_v(pool, (size_t) nrows * nchunks * k);
    ggml_cuda_pool_alloc<int>   tmp_i(pool, (size_t) nrows * nchunks * k);

    top_k_chunk_pass<<<dim3(nchunks, nrows), TOPK_THREADS, 0, stream>>>(src, tmp_v.get(), tmp_i.get(), ncols, k, nchunks);
    top_k_merge_pass<<<nrows, TOPK_THREADS, 0, stream>>>(tmp_v.get(), tmp_i.get(), dst, k, nchunks);
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    if (shared_mem > max_shared_mem || ncols > 1024) {
        argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    } else {
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    }
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#else                             // GGML_CUDA_USE_CUB
    if (ncols > 1024) {
        GGML_ASSERT(ggml_cuda_top_k_chunked_supported(ncols, k));
        top_k_chunked_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
    int *                     tmp_dst = temp_dst_alloc.get();
    argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#endif
}
