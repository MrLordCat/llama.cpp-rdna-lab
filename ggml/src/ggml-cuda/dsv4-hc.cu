#include "common.cuh"
#include "dsv4-hc.cuh"
#include "q8-reuse.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <climits>

// Ported from upstream ggml-cuda/dsv4-hc.cu (0dc74e332, 37b53fd45, ff5a23376).
// DSV4_HC_COMB is not part of the fork; the PDL hooks and the ggml_cuda_kernel_launch wrapper
// of upstream are replaced by plain launches (HIP only).

#define CUDA_DSV4_HC_BLOCK_SIZE 256

template <bool gated, bool do_q8 = false>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        block_q8_1 * q8y            = nullptr,
        int64_t      q8_ne10        = 0,
        int64_t      q8_ne10_padded = 0) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    if constexpr (do_q8) {
        // R172 K9: dst is contiguous (ir is its flat index) and nr % 32 == 0, so each warp is one q8_1 block
        const float v = scale * sum;
        dst[i0*sd0 + it*sd1] = v;
        ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(q8y, ir, q8_ne10, q8_ne10_padded), (int) (ir % QK8_1));
    } else {
        dst[i0*sd0 + it*sd1] = scale * sum;
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
// R172 K23 (fd): the element indices by 32-bit fastdiv instead of three 64-bit divisions per element, which cost the
// prompt ubatches (n_embd*hc*n_tokens = 8.4M elements) about half of the kernel's time; the arithmetic is unchanged
template <bool has_comb, bool gated, bool fd = false>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out,
        const uint3 n_embd_fd = {},
        const uint3 hc_fd     = {}) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    int64_t i0;
    int64_t idst;
    int64_t it;
    if constexpr (fd) {
        const uint2 a = fast_div_modulo((uint32_t) ir, n_embd_fd);
        const uint2 b = fast_div_modulo(a.x, hc_fd);
        i0   = a.y;
        idst = b.y;
        it   = b.x;
    } else {
        i0   = ir % n_embd;
        idst = (ir / n_embd) % hc;
        it   = ir / (n_embd * hc);
    }

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(CUDA_DSV4_HC_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((nr + CUDA_DSV4_HC_BLOCK_SIZE - 1) / CUDA_DSV4_HC_BLOCK_SIZE, 1, 1);

    // R172 K9: a quantized decode matmul reading this output gets its q8_1 copy from this kernel
    ggml_cuda_q8_out q8;
    if (nr % QK8_1 == 0 && ggml_is_contiguous(dst)) {
        q8 = ggml_cuda_q8_produce(ctx, dst);
    }
    static_assert(CUDA_DSV4_HC_BLOCK_SIZE % QK8_1 == 0, "a warp must not straddle two blocks");

    auto kernel = q8.y != nullptr ? (gated ? dsv4_hc_pre_f32<true, true>  : dsv4_hc_pre_f32<false, true>)
                                  : (gated ? dsv4_hc_pre_f32<true, false> : dsv4_hc_pre_f32<false, false>);
    kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale, q8.y, q8.ne10, q8.ne10_padded);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(CUDA_DSV4_HC_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((nr + CUDA_DSV4_HC_BLOCK_SIZE - 1) / CUDA_DSV4_HC_BLOCK_SIZE, 1, 1);

    // R172 K23: 32-bit fastdiv indices when the element count fits (GGML_CUDA_HC_POST_FD=0 turns it off)
    static const bool fd_on = [] {
        const char * v = getenv("GGML_CUDA_HC_POST_FD");
        return v == nullptr || atoi(v) != 0;
    }();
    const bool fd = fd_on && nr + CUDA_DSV4_HC_BLOCK_SIZE < INT32_MAX;
    auto kernel = fd ?
        (comb ? (gated ? dsv4_hc_post_f32<true,  true, true> : dsv4_hc_post_f32<true,  false, true>)
              : (gated ? dsv4_hc_post_f32<false, true, true> : dsv4_hc_post_f32<false, false, true>)) :
        (comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
              : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>));
    kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out,
            init_fastdiv_values((uint64_t) n_embd), init_fastdiv_values((uint64_t) hc));
}

// ---------------------------------------------------------------------------------------------------------------
// R172 K10: the hc segment as one persistent kernel (dsv4-hc.cuh). A dependent dispatch costs ~1.5 us on this
// platform, a grid-wide barrier between co-resident workgroups ~0.5 us (build_logs/r172-rocm/gridbar.cpp).

#define HC_SEG_NW        8     // warps per workgroup = the block of the q8_0 MMVQ kernels it replaces (RDNA4)
#define HC_SEG_RMS_BLOCK 1024  // the block rms_norm_f32 uses for rows of 1024 columns and more
#define HC_SEG_MAX_LO    256   // phase D: one K iteration of the warp-per-row kernel

#if defined(GGML_USE_HIP)
// Grid-wide barrier: the last workgroup to arrive resets the count and opens the next generation, so the state
// is ready for the next launch without a memset (graph replay safe). A wait that never ends (a workgroup that
// did not become resident) gives up after ~0.1 s and raises *err rather than hanging the GPU into a reset.
// profile stamps (GGML_CUDA_HC_SEG_PROF): even slots keep the earliest workgroup, odd ones the latest
static __device__ __forceinline__ void hc_seg_stamp(unsigned long long * prof, int k) {
    if (prof != nullptr && threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned long long t = wall_clock64();
        if (k % 2 == 0) {
            atomicMin(prof + k, t);
        } else {
            atomicMax(prof + k, t);
        }
    }
}

static __device__ __forceinline__ void hc_seg_grid_sync(unsigned int * bar, unsigned int * err,
        unsigned long long * prof = nullptr, int k_arrive = -1, int k_exit = -1) {
    __syncthreads();
    if (k_arrive >= 0) {
        hc_seg_stamp(prof, k_arrive);
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned int gen = __hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int old = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == gridDim.x - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            int spins = 0;
            while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
                if (++spins > (1 << 17)) {
                    __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
            }
        }
    }
    if (k_exit >= 0) {
        hc_seg_stamp(prof, k_exit);
    }
    __syncthreads();
}
#endif // defined(GGML_USE_HIP)

// NC = n_embd / 1024 (the columns each virtual thread of rms_norm_f32<1024> sums), HC = hc streams
template <int NC, int HC>
static __global__ void __launch_bounds__(HC_SEG_NW*WARP_SIZE, 1) hc_seg_kernel(const ggml_cuda_hc_seg_args a) {
#if defined(GGML_USE_HIP)
    constexpr int n_embd  = NC*HC_SEG_RMS_BLOCK;
    constexpr int qk      = QK8_0;
    constexpr int qi      = QI8_0;
    constexpr int vdr     = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int B_iter  = vdr*HC_SEG_NW*WARP_SIZE/qi;  // K blocks per iteration of the generic MMVQ block
    constexpr int B_bpr   = n_embd*HC/qk;                 // K blocks of a W_down row
    constexpr int B_nit   = B_bpr/B_iter;
    static_assert(B_bpr % B_iter == 0, "every thread of phase B runs the same iterations");
    constexpr int D_rpw   = WARP_SIZE/HC_SEG_NW;          // gate rows per warp and stream in a column group
    constexpr int n_group = n_embd/WARP_SIZE;             // phase D: column groups of 32

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = WARP_SIZE*w + lane;
    const int hc   = HC;

    // profile stamps: 0 first start, 1 last phase A end, 3 last arrival at barrier 1, 2 first exit from it,
    // 5 last phase B end, 7 last arrival at barrier 2, 4 first exit from it, 9 last end
    hc_seg_stamp(a.prof, 0);

    // Prefetch: the q8_0 weights of this workgroup's phase B row (at the start) and of its phase D column group
    // (after barrier 1, so that they do not queue in front of phase A's loads) depend on nothing computed here,
    // so they are loaded into registers early. Before each phase they are laid out in LDS as q8_0 blocks, and
    // the phase runs the loop of the kernel it replaces on them unchanged: the build uses -ffast-math, so the
    // float arithmetic must keep the exact code shape of the original to come out bit-identical.
    constexpr int W_LDS = B_bpr > WARP_SIZE*HC_SEG_MAX_LO/qk ? B_bpr : WARP_SIZE*HC_SEG_MAX_LO/qk;  // q8_0 blocks
    __shared__ block_q8_0 w_lds[W_LDS];
    const int  kqs_b = vdr*(tid % (qi/vdr));
    const bool pf_b  = (int) blockIdx.x < a.n_lo;
    int  bv[B_nit][vdr] = {};
    half bd[B_nit];
    if (pf_b) {
        const block_q8_0 * x = (const block_q8_0 *) a.w_down + (int64_t) blockIdx.x*a.down_stride_row;
#pragma unroll
        for (int it = 0; it < B_nit; ++it) {
            const block_q8_0 * bq = x + tid/(qi/vdr) + it*B_iter;
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                bv[it][i] = get_int_b2(bq->qs, kqs_b + i);
            }
            bd[it] = bq->d;
        }
    }
    // phase D: workgroup g < n_group computes the HC*32 gate rows of column group g; warp w has the rows
    // w + 8*r (r < D_rpw) of every stream, and a lane the K block kbx_d, ints kqs_d (mul_mat_vec_q_warp_row)
    const int  kbx_d  = lane/(qi/vdr);
    const int  kqs_d  = vdr*(lane % (qi/vdr));
    const int  bpr_up = a.n_lo/qk;
    const bool pf_d   = (int) blockIdx.x < n_group && kbx_d < bpr_up;
    int  dv[HC][D_rpw][vdr] = {};
    half dd[HC][D_rpw];
    // q8_0 block kbx of the LDS copy: this thread's two quant ints (and the scale on the first of its four)
    auto put_lds = [&](const int kbx, const int kqs, const int * v, const half d, const bool first) {
        uint16_t * q = (uint16_t *) w_lds[kbx].qs;
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            q[2*(kqs + i) + 0] = (uint16_t) (v[i] & 0xFFFF);
            q[2*(kqs + i) + 1] = (uint16_t) ((uint32_t) v[i] >> 16);
        }
        if (first) {
            w_lds[kbx].d = d;
        }
    };

    // phase A, workgroup s < hc: stream s of [hc_post] -> rms_norm * w_norm, and the q8_1 copy for phase B.
    // The 256 threads stand in for the 1024 of rms_norm_f32: physical warp w runs the virtual warps w, w + 8, ...
    // with the same lanes, so every partial sum and both warp reductions see the same values in the same order.
    // res_out and xn stay in registers until barrier 1: the allocator may have given them the bytes of block_out
    // or post (dead in the graph once HC_POST has run), which the other phase A workgroups are still reading.
    constexpr int NM = HC_SEG_RMS_BLOCK/WARP_SIZE/HC_SEG_NW;  // virtual warps per physical warp
    float r[NM*NC];
    float xnv[NM*NC];
    if ((int) blockIdx.x < hc) {
        __shared__ float s_part[HC_SEG_RMS_BLOCK/WARP_SIZE];
        __shared__ float s_tot;
        const int s     = blockIdx.x;
        const int ncols = n_embd;

        float p = 0.0f;
        if (a.block_out != nullptr) {
            // dsv4_hc_post_f32<false, true>
            p = a.post[s];
            p = a.post_out * (1.0f / (1.0f + expf(-(a.post_in * p))));
        }

#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int vw = w + HC_SEG_NW*m;
            const int vt = vw*WARP_SIZE + lane;
            float tmp = 0.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col = vt + c*HC_SEG_RMS_BLOCK;
                float v;
                if (a.block_out != nullptr) {
                    float sum = a.block_out[col] * p;
                    sum += a.res[s*ncols + col];
                    v = sum;
                } else {
                    v = a.res[s*ncols + col];
                }
                r[m*NC + c] = v;
                tmp += v * v;
            }
            tmp = warp_reduce_sum(tmp);
            if (lane == 0) {
                s_part[vw] = tmp;
            }
        }
        __syncthreads();
        if (w == 0) {
            float t = s_part[lane];
            t = warp_reduce_sum(t);
            if (lane == 0) {
                s_tot = t;
            }
        }
        __syncthreads();
        const float mean  = s_tot / ncols;
        const float scale = rsqrtf(mean + a.eps);
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int vt = (w + HC_SEG_NW*m)*WARP_SIZE + lane;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int   f = s*ncols + vt + c*HC_SEG_RMS_BLOCK;
                const float v = scale * r[m*NC + c] * a.w_norm[f];
                xnv[m*NC + c] = v;
                ggml_cuda_q8_1_store_warp(v, a.xn_q8 + f/QK8_1, lane);
            }
        }
        hc_seg_stamp(a.prof, 1);
    }

    // the phase B weights of the first row into LDS (after phase A, so its four workgroups do not wait for them)
    if (pf_b) {
#pragma unroll
        for (int it = 0; it < B_nit; ++it) {
            put_lds(tid/(qi/vdr) + it*B_iter, kqs_b, bv[it], bd[it], kqs_b == 0);
        }
    }

    hc_seg_grid_sync(a.bar, a.err, a.prof, 3, 2);

    // the phase D weights of this workgroup's column group, needed after barrier 2
    if (pf_d) {
        const int g = blockIdx.x;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
#pragma unroll
            for (int r = 0; r < D_rpw; ++r) {
                const int row = s*n_embd + g*WARP_SIZE + w + HC_SEG_NW*r;
                const block_q8_0 * bq = (const block_q8_0 *) a.w_up + (int64_t) row*a.up_stride_row + kbx_d;
#pragma unroll
                for (int i = 0; i < vdr; ++i) {
                    dv[s][r][i] = get_int_b2(bq->qs, kqs_d + i);
                }
                dd[s][r] = bq->d;
            }
        }
    }

    // no workgroup reads block_out, post or res any more: the phase A outputs go out now (nothing in the kernel
    // reads res_out; xn is read by DSV4_HC_PRE, behind barrier 2)
    if ((int) blockIdx.x < hc) {
        const int s = blockIdx.x;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int vt = (w + HC_SEG_NW*m)*WARP_SIZE + lane;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int f = s*n_embd + vt + c*HC_SEG_RMS_BLOCK;
                if (a.block_out != nullptr) {
                    a.res_out[f] = r[m*NC + c];
                }
                a.xn[f] = xnv[m*NC + c];
            }
        }
    }

    // one row of lo = W_down . xn, as mul_mat_vec_q<q8_0, 1> (8 warps split K, one row per block)
    __shared__ float tmp_shared[HC_SEG_NW-1][WARP_SIZE];
    const int bpr = (a.n_embd*a.hc)/qk;  // a run-time bound, as in mul_mat_vec_q
    auto down_row = [&](const void * vx, const int kbx_offset, const int row) {
        float tmp = 0.0f;
        for (int kbx = tid/(qi/vdr); kbx < bpr; kbx += B_iter) {
            const int kby = kbx*(qk/QK8_1);
            tmp += vec_dot_q8_0_q8_1(vx, &a.xn_q8[kby], kbx_offset + kbx, kqs_b);
        }
        if (w > 0) {
            tmp_shared[w-1][lane] = tmp;
        }
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int l = 0; l < HC_SEG_NW-1; ++l) {
                tmp += tmp_shared[l][lane];
            }
            tmp = warp_reduce_sum<WARP_SIZE>(tmp);
            if (lane == 0) {
                a.lo[row] = tmp;
            }
        }
        __syncthreads();
    };

    // phase B: the rows of lo that phase C reads (the first from the LDS copy, rows >= the grid size from global
    // memory); the rows past n_lo are read only outside the segment and come after barrier 2
    for (int row = blockIdx.x; row < a.n_lo; row += gridDim.x) {
        const bool first = row == (int) blockIdx.x;
        down_row(first ? (const void *) w_lds : a.w_down, first ? 0 : row*a.down_stride_row, row);
    }

    hc_seg_stamp(a.prof, 5);

    hc_seg_grid_sync(a.bar, a.err, a.prof, 7, 4);

    // phase C, the workgroups with a column group: the q8_1 copy of silu(lo_scale*lo + lo_bias) in LDS
    // (unary_op_scaled_kernel)
    __shared__ block_q8_1 lo_q8[HC_SEG_MAX_LO/QK8_1];
    __shared__ float gate_lds[HC][WARP_SIZE];
    if ((int) blockIdx.x < n_group) {
        for (int b = w; b < a.n_lo/QK8_1; b += HC_SEG_NW) {
            const int   i = b*QK8_1 + lane;
            const float v = ggml_cuda_op_silu_single(a.lo_scale * a.lo[i] + a.lo_bias);
            ggml_cuda_q8_1_store_warp(v, &lo_q8[b], lane);
        }
    }

    // phase D: column group g = the gate rows s*n_embd + g*32 + j of every stream s (mul_mat_vec_q_warp_row<q8_0,
    // 8>: one warp per row, its lanes split K), then DSV4_HC_PRE (gated) of those 32 columns and its q8_1 copy
    // for the next matmul. The weights of the first group go to LDS one stream at a time from the registers;
    // further groups (a grid smaller than n_group) read global memory.
    for (int g = blockIdx.x; g < n_group; g += gridDim.x) {
        const bool first = g == (int) blockIdx.x;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            if (first) {
                __syncthreads();  // lo_q8 is complete, and the rows of the previous stream are no longer read
                if (pf_d) {
#pragma unroll
                    for (int r = 0; r < D_rpw; ++r) {
                        put_lds((w + HC_SEG_NW*r)*bpr_up + kbx_d, kqs_d, dv[s][r], dd[s][r], kqs_d == 0);
                    }
                }
                __syncthreads();
            }
            const void * vx = first ? (const void *) w_lds : a.w_up;
#pragma unroll
            for (int r = 0; r < D_rpw; ++r) {
                const int j   = w + HC_SEG_NW*r;
                const int row = s*n_embd + g*WARP_SIZE + j;
                const int kbx_offset = first ? j*bpr_up : row*a.up_stride_row;
                float sum = 0.0f;
                for (int kbx = kbx_d; kbx < bpr_up; kbx += vdr*WARP_SIZE/qi) {
                    const int kby = kbx*(qk/QK8_1);
                    sum += vec_dot_q8_0_q8_1(vx, &lo_q8[kby], kbx_offset + kbx, kqs_d);
                }
                sum = warp_reduce_sum<WARP_SIZE>(sum);
                if (lane == 0) {
                    gate_lds[s][j] = sum;
                }
            }
        }
        __syncthreads();
        if (w == 0) {
            // dsv4_hc_pre_f32<true>
            const int i = g*WARP_SIZE + lane;
            float sum = 0.0f;
            for (int t = 0; t < hc; ++t) {
                const float xv = a.xn[t*n_embd + i];
                const float wv = 1.0f / (1.0f + expf(-gate_lds[t][lane]));
                sum += xv * wv;
            }
            const float v = a.pre_scale * sum;
            a.mixed[i] = v;
            if (a.mixed_q8 != nullptr) {
                ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(a.mixed_q8, i, a.mixed_q8_ne10, a.mixed_q8_ne10_padded), lane);
            }
        }
        __syncthreads();  // gate_lds of the next group
    }

    // the rows of lo past n_lo (read only outside the segment), by the workgroups without a column group
    {
        const int base = (int) gridDim.x > n_group ? n_group : 0;
        if ((int) blockIdx.x >= base) {
            for (int row = a.n_lo + (int) blockIdx.x - base; row < a.down_rows; row += (int) gridDim.x - base) {
                down_row(a.w_down, row*a.down_stride_row, row);
            }
        }
    }

    // profile: the last workgroup to finish adds this launch's phase durations to the sums and resets the stamps
    if (a.prof != nullptr) {
        __syncthreads();
        hc_seg_stamp(a.prof, 9);
        if (tid == 0 &&
                __hip_atomic_fetch_add(a.prof + HC_SEG_PROF_STAMPS, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                gridDim.x - 1) {
            unsigned long long s[HC_SEG_PROF_STAMPS];
            for (int k = 0; k < HC_SEG_PROF_STAMPS; ++k) {
                s[k] = __hip_atomic_load(a.prof + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(a.prof + k, k % 2 == 0 ? ~0ull : 0ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            const unsigned long long d[HC_SEG_PROF_NSUM] = {
                s[1] - s[0],  // phase A (from the first start)
                s[3] - s[0],  // last arrival at barrier 1 (from the first start)
                s[2] - s[3],  // barrier 1: last arrival -> first exit
                s[5] - s[2],  // phase B: first exit -> last end
                s[7] - s[2],  // last arrival at barrier 2 (from the first exit of barrier 1)
                s[4] - s[7],  // barrier 2: last arrival -> first exit
                s[9] - s[4],  // phases C and D: first exit of barrier 2 -> last end
                s[9] - s[0],  // whole kernel
            };
            for (int k = 0; k < HC_SEG_PROF_NSUM; ++k) {
                __hip_atomic_fetch_add(a.prof + HC_SEG_PROF_SUMS + k, d[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __hip_atomic_fetch_add(a.prof + HC_SEG_PROF_SUMS + HC_SEG_PROF_NSUM, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.prof + HC_SEG_PROF_STAMPS, 0ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP)
}

// the instantiated shapes: qwen4exp n_embd 2048 or 4096, 4 hc streams
bool ggml_cuda_hc_seg_shape_ok(int n_embd, int hc, int n_lo) {
#if defined(GGML_USE_HIP)
    return (n_embd == 2*HC_SEG_RMS_BLOCK || n_embd == 4*HC_SEG_RMS_BLOCK) && hc == 4 &&
           n_lo > 0 && n_lo % QK8_1 == 0 && n_lo <= HC_SEG_MAX_LO;
#else
    GGML_UNUSED_VARS(n_embd, hc, n_lo);
    return false;
#endif // defined(GGML_USE_HIP)
}

int ggml_cuda_hc_seg_grid(int device, int n_embd) {
    const int nc = n_embd / HC_SEG_RMS_BLOCK;
    if (nc != 2 && nc != 4) {
        return 0;
    }
    const int slot = nc == 2 ? 0 : 1;
    static int grid[GGML_CUDA_MAX_DEVICES][2];
    static bool done[GGML_CUDA_MAX_DEVICES][2] = {};
    if (done[device][slot]) {
        return grid[device][slot];
    }
    done[device][slot] = true;
    grid[device][slot] = 0;
#if defined(GGML_USE_HIP)
    // GGML_CUDA_HC_SEG_GRID: workgroups of the persistent grid (default 256: one phase D item each for n_embd
    // 2048); all of them must be resident at once, so it is capped by the occupancy of the device
    int want = 256;
    if (const char * v = getenv("GGML_CUDA_HC_SEG_GRID")) {
        want = atoi(v);
    }
    const ggml_cuda_device_info::cuda_device_info & info = ggml_cuda_info().devices[device];
    if (info.warp_size != WARP_SIZE || want < 4) {
        return 0;
    }
    // the occupancy of the instantiation that runs: the LDS copy of a W_down row grows with n_embd
    const void * k = nc == 2 ? (const void *) hc_seg_kernel<2, 4> : (const void *) hc_seg_kernel<4, 4>;
    int per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, HC_SEG_NW*WARP_SIZE, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const int resident = per_sm * info.nsm;
    grid[device][slot] = resident >= 4 ? std::min(want, resident) : 0;
    GGML_LOG_INFO("%s: device %d, n_embd %d: hc segment grid %d (%d resident: %d per multiprocessor x %d)\n", __func__,
                  device, n_embd, grid[device][slot], resident, per_sm, info.nsm);
#endif // defined(GGML_USE_HIP)
    return grid[device][slot];
}

// ---------------------------------------------------------------------------------------------------------------
// R172 K18: the hc segment as three ordinary launches (no grid barrier): kernel A = [hc_post] + rms_norm * w_norm
// (+ the q8_1 copy of xn), then the down matmul as usual, then kernel C = silu -> W_up -> DSV4_HC_PRE (+ the q8_1
// copy of mixed), in the native layouts. A has the arithmetic of hc_seg_kernel and the bits of the nodes, C has not (R199).

// Kernel A. Block s = stream s, thread t = the columns t + c*1024 of row s: the layout of rms_norm_f32<1024>, so
// the partial sums and both reductions see the same values in the same order. Each thread reads its columns
// before the first barrier and writes them after the last one; the host refuses outputs that overlap an input
// another block reads (block_out, post), and allows xn on res only at the same address. blockIdx.y = the token.
template <int NC>
static __global__ void __launch_bounds__(HC_SEG_RMS_BLOCK, 1) hc_norm_kernel(const ggml_cuda_hc_seg_args a) {
    constexpr int ncols = NC*HC_SEG_RMS_BLOCK;
    const int s    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    __shared__ float s_sum[HC_SEG_RMS_BLOCK/WARP_SIZE];

    const int t  = blockIdx.y;
    const int f0 = t*a.hc*ncols;

    // dsv4_hc_post_f32<false, true>
    float p = a.post[t*a.post_stride + s];
    p = a.post_out * (1.0f / (1.0f + expf(-(a.post_in * p))));

    float r[NC];
    float tmp = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int col = tid + c*HC_SEG_RMS_BLOCK;
        float sum = a.block_out[t*ncols + col] * p;
        sum += a.res[f0 + s*ncols + col];
        r[c] = sum;
        tmp += sum * sum;
    }
    tmp = warp_reduce_sum(tmp);
    if (lane == 0) {
        s_sum[warp] = tmp;
    }
    __syncthreads();
    tmp = s_sum[lane];
    tmp = warp_reduce_sum(tmp);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + a.eps);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int   fw = s*ncols + tid + c*HC_SEG_RMS_BLOCK;
        const int   f  = f0 + fw;
        const float v  = scale * r[c] * a.w_norm[fw];
        a.res_out[f] = r[c];
        a.xn[f]      = v;
        if (a.xn_q8 != nullptr) {
            ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(a.xn_q8, f, a.xn_q8_ne10, a.xn_q8_ne10_padded), lane);
        }
    }
}

// Kernel C. Block g = the 32 columns g*32 + w of mixed, a warp each. Eight lanes hold one gate row of the column (n_lo <= 256:
// a block of 32 weights per lane), the four groups of them the rows of the four streams, so that the sum over the streams stays
// in the warp too. The weights are loaded first and arrive while the q8_1 copy of silu(lo) is made in LDS. R199: up to TM
// tokens share the weights in the registers; before, a lane held 8 weights of each stream (8.5 us for three tokens, now 6.3).
// The gate is the same integer as in the original nodes, the floats are rounded in another order (last bit).
#define HC_GATE_NW 32

template <int TM>
static __global__ void __launch_bounds__(HC_GATE_NW*WARP_SIZE, 1) hc_gate_kernel(const ggml_cuda_hc_seg_args a) {
    constexpr int NB = HC_SEG_MAX_LO/QK8_0;  // lanes of a row
    const int  T      = TM == 1 ? 1 : a.n_tok;
    const int  lane   = threadIdx.x;
    const int  w      = threadIdx.y;
    const int  b      = lane % NB;
    const int  s      = lane / NB;
    const int  i      = blockIdx.x*HC_GATE_NW + w;
    const int  nb_lo  = a.n_lo/QK8_0;
    const bool active = b < nb_lo;

    int     q[QK8_0/4] = {};
    int16_t d          = 0;
    if (active) {
        const block_q8_0 * bq = (const block_q8_0 *) a.w_up + (int64_t) (s*a.n_embd + i)*a.up_stride_row + b;
        memcpy(&d, &bq->d, sizeof(d));
        memcpy(q, bq->qs, sizeof(q));
    }
    float xn[TM] = {};
    if (b == 0) {
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < T) {
                xn[t] = a.xn[(int64_t) (t*a.hc + s)*a.n_embd + i];
            }
        }
    }

    // unary_op_scaled_kernel<op_silu> with its q8_1 copy, into LDS
    __shared__ block_q8_1 lo_q8[TM][NB];
    for (int k = w; k < T*nb_lo; k += HC_GATE_NW) {
        const int   t  = k / nb_lo;
        const int   bt = k % nb_lo;
        const float xv = ggml_cuda_op_silu_single(a.lo_scale * a.lo[t*a.lo_stride + bt*QK8_1 + lane] + a.lo_bias);
        ggml_cuda_q8_1_store_warp(xv, &lo_q8[t][bt], lane);
    }
    __syncthreads();

    __shared__ float mixed[TM][HC_GATE_NW];
    const float dw = __half2float(__builtin_bit_cast(half, d));
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= T) {
            break;
        }
        float g = 0.0f;
        if (active) {
            int y[1 + QK8_1/4];
            memcpy(y, &lo_q8[t][b], sizeof(y));
            int sum = 0;
#pragma unroll
            for (int k = 0; k < QK8_1/4; ++k) {
                sum = ggml_cuda_dp4a(q[k], y[1 + k], sum);
            }
            g = (float) sum * dw * __half2float(__low2half(__builtin_bit_cast(half2, y[0])));
        }
        g = warp_reduce_sum<NB>(g);
        // dsv4_hc_pre_f32<true>
        float m = b == 0 ? xn[t] * (1.0f / (1.0f + expf(-g))) : 0.0f;
        m += __shfl_xor_sync(0xffffffff, m, 2*NB, WARP_SIZE);
        m += __shfl_xor_sync(0xffffffff, m,   NB, WARP_SIZE);
        if (lane == 0) {
            mixed[t][w] = a.pre_scale * m;
        }
    }
    __syncthreads();

    if (w < T) {
        const int   f = w*a.n_embd + blockIdx.x*HC_GATE_NW + lane;
        const float v = mixed[w][lane];
        a.mixed[f] = v;
        if (a.mixed_q8 != nullptr) {
            ggml_cuda_q8_1_store_warp(v, ggml_cuda_q8_1_block(a.mixed_q8, f, a.mixed_q8_ne10, a.mixed_q8_ne10_padded), lane);
        }
    }
}

void ggml_cuda_hc_norm_launch(const ggml_cuda_hc_seg_args & a, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_hc_seg_shape_ok(a.n_embd, a.hc, a.n_lo) && a.block_out != nullptr);
    switch (a.n_embd / HC_SEG_RMS_BLOCK) {
        case 2: hc_norm_kernel<2><<<dim3(a.hc, a.n_tok), HC_SEG_RMS_BLOCK, 0, stream>>>(a); break;
        case 4: hc_norm_kernel<4><<<dim3(a.hc, a.n_tok), HC_SEG_RMS_BLOCK, 0, stream>>>(a); break;
        default: GGML_ABORT("hc norm: n_embd %d", a.n_embd);
    }
}

void ggml_cuda_hc_gate_launch(const ggml_cuda_hc_seg_args & a, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_hc_seg_shape_ok(a.n_embd, a.hc, a.n_lo) && a.hc == 4 && a.n_embd % WARP_SIZE == 0);
    GGML_ASSERT(a.n_tok >= 1 && a.n_tok <= GGML_CUDA_HC_MAX_TOK);
    const dim3 block_dims(WARP_SIZE, HC_GATE_NW, 1);
    switch (a.n_tok) {
        case 1:  hc_gate_kernel<1><<<a.n_embd/WARP_SIZE, block_dims, 0, stream>>>(a); break;
        case 2:  hc_gate_kernel<2><<<a.n_embd/WARP_SIZE, block_dims, 0, stream>>>(a); break;
        case 3:  hc_gate_kernel<3><<<a.n_embd/WARP_SIZE, block_dims, 0, stream>>>(a); break;
        case 4:  hc_gate_kernel<4><<<a.n_embd/WARP_SIZE, block_dims, 0, stream>>>(a); break;
        default: hc_gate_kernel<8><<<a.n_embd/WARP_SIZE, block_dims, 0, stream>>>(a); break;
    }
}

void ggml_cuda_hc_seg_launch(const ggml_cuda_hc_seg_args & a, int grid, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_hc_seg_shape_ok(a.n_embd, a.hc, a.n_lo) && grid >= a.hc);
    const dim3 block_dims(WARP_SIZE, HC_SEG_NW, 1);
    switch (a.n_embd / HC_SEG_RMS_BLOCK) {
        case 2: hc_seg_kernel<2, 4><<<grid, block_dims, 0, stream>>>(a); break;
        case 4: hc_seg_kernel<4, 4><<<grid, block_dims, 0, stream>>>(a); break;
        default: GGML_ABORT("hc segment: n_embd %d", a.n_embd);
    }
}
