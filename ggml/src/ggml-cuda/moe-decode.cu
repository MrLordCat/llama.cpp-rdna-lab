// R199: see moe-decode.cuh

#include "moe-decode.cuh"

#if defined(GGML_USE_HIP)

#include "lane-dot.cuh"
#include "q8-reuse.cuh"
#include "unary.cuh"

static __device__ __forceinline__ float moe_mul_rn(const float a, const float b) {
#pragma clang fp contract(off)
    return a * b;
}

static __device__ __forceinline__ float moe_add_rn(const float a, const float b) {
#pragma clang fp contract(off)
    return a + b;
}

constexpr int MOE_GLU_WARPS = 8;
constexpr int MOE_GLU_ROWS  = QK8_1 / MOE_GLU_WARPS;  // of a warp
constexpr int MOE_GLU_LOAD  = 2;                      // of them loaded together

// up * silu(gate) of the rows of a warp for the inputs y[0], .. y[n_y - 1]; the weights are read once. The loop over the rows
// stays a loop: unrolled, all rows were loaded at once, 256 registers a lane left room for 6 warps of a SIMD instead of 12
template <ggml_type type, int TM>
static __device__ __forceinline__ void moe_glu_rows(const char * __restrict__ gate, const char * __restrict__ up, const size_t row,
        const block_q8_1 * const * y, const int n_y, float (*out)[QK8_1]) {
    const int lane = threadIdx.x;
    ggml_cuda_lane_y yl[TM];
#pragma unroll
    for (int m = 0; m < TM; m++) {
        if (m == 0 || m < n_y) {
            ggml_cuda_lane_load_y<type>(yl[m], y[m], lane);
        }
    }
#pragma unroll 1
    for (int r0 = 0; r0 < MOE_GLU_ROWS; r0 += MOE_GLU_LOAD) {
        ggml_cuda_lane_w<type> u[MOE_GLU_LOAD], q[MOE_GLU_LOAD];
#pragma unroll
        for (int r = 0; r < MOE_GLU_LOAD; r++) {
            u[r].load(up   + (r0 + r) * row, lane);
            q[r].load(gate + (r0 + r) * row, lane);
        }
#pragma unroll
        for (int r = 0; r < MOE_GLU_LOAD; r++) {
#pragma unroll
            for (int m = 0; m < TM; m++) {
                if (m == 0 || m < n_y) {
                    const float v = warp_reduce_sum(u[r].dot(yl[m])) * ggml_cuda_op_silu_single(warp_reduce_sum(q[r].dot(yl[m])));
                    if (lane == 0) {
                        out[m][threadIdx.y * MOE_GLU_ROWS + r0 + r] = v;
                    }
                }
            }
        }
    }
}

// A workgroup computes the 32 rows of a block of the next activation. Neighbouring tokens share a third of their experts:
// the first token that wants an expert computes it for the others too, whose workgroups leave at once
template <ggml_type type, int TM>
static __global__ void __launch_bounds__(MOE_GLU_WARPS * WARP_SIZE, 1) moe_decode_glu_kernel(const ggml_cuda_moe_decode_args a) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int T    = a.n_tok;
    const int S    = a.n_used;
    const int nb   = a.n_ff / QK8_1;
    const int g    = blockIdx.x - 1 - T * nb;  // the side workgroup and the shared expert come first, the experts fill the card behind them

    __shared__ float v[TM][QK8_1];

    if (blockIdx.x > 0) {
        const block_q8_1 * y[TM];
        block_q8_1 *       o[TM];
        int                n_y = 1;
        const int rb  = (blockIdx.x - 1) % nb;
        const int row = rb * QK8_1 + warp * MOE_GLU_ROWS;
        if (g < 0) {
            const int t = (blockIdx.x - 1) / nb;
            y[0] = a.x + t * a.x_stride;
            o[0] = a.h_sh + t * nb + rb;
            const size_t off = row * a.sh_row_glu;
            moe_glu_rows<GGML_TYPE_Q8_0, 1>(a.sh_gate + off, a.sh_up + off, a.sh_row_glu, y, 1, v);
        } else {
            const int t    = g / nb % T;
            const int slot = g / nb / T;
            const auto expert = [&](int tk, int s) { return *(const int32_t *) (a.ids + tk * a.ids_nb1 + s * a.ids_nb0); };
            const int e = expert(t, slot);
            y[0] = a.x + t * a.x_stride;
            o[0] = a.h + (t * S + slot) * nb + rb;
            if constexpr (TM > 1) {
                for (int k = 0; k < T * S; k++) {
                    if (k / S == t || expert(k / S, k % S) != e) {
                        continue;
                    }
                    if (k / S < t) {
                        return;  // every warp finds the same
                    }
                    y[n_y]   = a.x + k / S * a.x_stride;
                    o[n_y++] = a.h + k * nb + rb;
                }
            }
            const size_t off = (size_t) e * a.exp_glu + row * a.row_glu;
            moe_glu_rows<type, TM>(a.gate + off, a.up + off, a.row_glu, y, n_y, v);
        }
        __syncthreads();
        for (int m = warp; m < n_y; m += MOE_GLU_WARPS) {
            ggml_cuda_q8_1_store_warp(v[m][lane], o[m], lane);
        }
        return;
    }

    const int tid = warp * WARP_SIZE + lane;
    if (tid < T * S) {
        const int t = tid / S;
        const int s = tid % S;
        a.ids_p[tid] = *(const int32_t *) (a.ids + t * a.ids_nb1 + s * a.ids_nb0);
        a.w_p[tid]   = *(const float *)   (a.w   + t * a.w_nb1   + s * a.w_nb0);
    }
    if (a.sh_sig == nullptr) {
        return;
    }
    for (int t = 0; t < T; t++) {
        const float * x = a.xf + t * a.xf_stride;
        float sum = 0.0f;
        for (int c = tid; c < a.n_embd; c += MOE_GLU_WARPS * WARP_SIZE) {
            sum += x[c] * a.sh_sig[c];
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            v[0][warp] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            sum = warp_reduce_sum(lane < MOE_GLU_WARPS ? v[0][lane] : 0.0f);
            if (lane == 0) {
                a.g_out[t] = sum;
            }
        }
        __syncthreads();
    }
}

// A warp per expert and one for the shared expert. LR lanes own a row, so that a warp computes 32/LR rows at once
template <ggml_type type, int LR>
static __global__ void __launch_bounds__((GGML_CUDA_MOE_DECODE_MAX_USED + 1) * WARP_SIZE, 1) moe_decode_down_kernel(
        const ggml_cuda_moe_decode_args a) {
    constexpr int NR = WARP_SIZE / LR;
    const int lane = threadIdx.x;
    const int g    = lane % LR;
    const int r    = lane / LR;
    const int s    = threadIdx.y;
    const int S    = a.n_used;
    const int t    = blockIdx.x;
    const int row  = blockIdx.y * NR + r;
    const int nb   = a.n_ff / QK8_1;

    __shared__ float part[GGML_CUDA_MOE_DECODE_MAX_USED + 1][NR];

    ggml_cuda_lane_y y;
    float v, w = 1.0f;
    if (s < S) {
        const int p = t * S + s;
        ggml_cuda_lane_w<type> k;
        k.load(a.down + (size_t) a.ids_p[p] * a.exp_down + row * a.row_down, g);
        ggml_cuda_lane_load_y<type>(y, a.h + p * nb, g);
        w = a.w_p[p];
        v = k.dot(y);
    } else {
        ggml_cuda_lane_w<GGML_TYPE_Q8_0> k;
        k.load(a.sh_down + row * a.sh_row_down, g);
        ggml_cuda_lane_load_y<GGML_TYPE_Q8_0>(y, a.h_sh + t * nb, g);
        v = k.dot(y);
    }
    v = warp_reduce_sum<LR>(v);
    if (g == 0) {
        part[s][r] = moe_mul_rn(v, w);
    }
    __syncthreads();
    if (s == 0 && lane < NR) {
        float acc = part[0][lane];
        for (int k = 1; k < S; k++) {
            acc = moe_add_rn(acc, part[k][lane]);
        }
        const float sig = 1.0f / (1.0f + expf(-a.g[t]));  // op_sigmoid of unary.cu
        a.out[t * a.out_stride + blockIdx.y * NR + lane] = moe_add_rn(acc, moe_mul_rn(part[S][lane], sig));
    }
}

template <ggml_type type>
static void moe_decode_glu(const ggml_cuda_moe_decode_args & a, cudaStream_t stream) {
    const dim3 grid(a.n_tok * (a.n_used + 1) * (a.n_ff / QK8_1) + 1);
    const dim3 block(WARP_SIZE, MOE_GLU_WARPS);
    switch (a.n_tok) {
        case 1:  moe_decode_glu_kernel<type, 1><<<grid, block, 0, stream>>>(a); break;
        case 2:  moe_decode_glu_kernel<type, 2><<<grid, block, 0, stream>>>(a); break;
        case 3:  moe_decode_glu_kernel<type, 3><<<grid, block, 0, stream>>>(a); break;
        case 4:  moe_decode_glu_kernel<type, 4><<<grid, block, 0, stream>>>(a); break;
        default: moe_decode_glu_kernel<type, GGML_CUDA_MOE_DECODE_MAX_TOK><<<grid, block, 0, stream>>>(a); break;
    }
}

template <ggml_type type>
static void moe_decode_down(const ggml_cuda_moe_decode_args & a, cudaStream_t stream) {
    const int  lr = a.n_ff / GGML_CUDA_LANE_COLS;
    const dim3 grid(a.n_tok, a.n_embd / (WARP_SIZE / lr));
    const dim3 block(WARP_SIZE, a.n_used + 1);
    switch (lr) {
        case  8: moe_decode_down_kernel<type,  8><<<grid, block, 0, stream>>>(a); break;
        case 16: moe_decode_down_kernel<type, 16><<<grid, block, 0, stream>>>(a); break;
        case 32: moe_decode_down_kernel<type, 32><<<grid, block, 0, stream>>>(a); break;
        default: GGML_ABORT("moe decode: n_ff %d", a.n_ff);
    }
}

bool ggml_cuda_moe_decode_ok(const ggml_type type_glu, const ggml_type type_down, const int64_t n_embd, const int64_t n_ff) {
    for (const ggml_type type : { type_glu, type_down }) {
        if (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K && type != GGML_TYPE_IQ4_XS) {
            return false;
        }
    }
    return n_embd == WARP_SIZE * GGML_CUDA_LANE_COLS && (n_ff == 512 || n_ff == 1024 || n_ff == 2048);
}

void ggml_cuda_moe_decode_glu(const ggml_cuda_moe_decode_args & a, const ggml_type type, cudaStream_t stream) {
    GGML_ASSERT(a.n_tok >= 1 && a.n_tok <= GGML_CUDA_MOE_DECODE_MAX_TOK && a.n_used >= 1 && a.n_used <= GGML_CUDA_MOE_DECODE_MAX_USED);
    switch (type) {
        case GGML_TYPE_Q8_0:   moe_decode_glu<GGML_TYPE_Q8_0>  (a, stream); break;
        case GGML_TYPE_Q4_K:   moe_decode_glu<GGML_TYPE_Q4_K>  (a, stream); break;
        case GGML_TYPE_Q5_K:   moe_decode_glu<GGML_TYPE_Q5_K>  (a, stream); break;
        case GGML_TYPE_Q6_K:   moe_decode_glu<GGML_TYPE_Q6_K>  (a, stream); break;
        case GGML_TYPE_IQ4_XS: moe_decode_glu<GGML_TYPE_IQ4_XS>(a, stream); break;
        default: GGML_ABORT("moe decode: type %s", ggml_type_name(type));
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_decode_down(const ggml_cuda_moe_decode_args & a, const ggml_type type, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q8_0:   moe_decode_down<GGML_TYPE_Q8_0>  (a, stream); break;
        case GGML_TYPE_Q4_K:   moe_decode_down<GGML_TYPE_Q4_K>  (a, stream); break;
        case GGML_TYPE_Q5_K:   moe_decode_down<GGML_TYPE_Q5_K>  (a, stream); break;
        case GGML_TYPE_Q6_K:   moe_decode_down<GGML_TYPE_Q6_K>  (a, stream); break;
        case GGML_TYPE_IQ4_XS: moe_decode_down<GGML_TYPE_IQ4_XS>(a, stream); break;
        default: GGML_ABORT("moe decode: type %s", ggml_type_name(type));
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // GGML_USE_HIP
