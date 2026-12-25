#include "gated_delta_net.cuh"

#include <chrono>
#include <cstring>

static int64_t ggml_env_i64(const char * name, int64_t fallback, int64_t min_value, int64_t max_value) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    const int64_t parsed = atoll(value);
    if (parsed <= 0) {
        return fallback;
    }

    if (parsed < min_value) {
        return min_value;
    }
    if (parsed > max_value) {
        return max_value;
    }

    return parsed;
}

static int64_t ggml_pick_delta_net_chunk_adaptive(int64_t n_tokens, int64_t min_tail) {
    const int64_t candidates[] = {64, 96, 128};

    int64_t best_chunk = candidates[0];
    uint64_t best_score = (uint64_t) -1;

    for (int64_t candidate : candidates) {
        const int64_t tail = n_tokens % candidate;
        const int64_t pad = (candidate - tail) % candidate;
        const int64_t n_chunks = (n_tokens + pad) / candidate;

        uint64_t score = 0;
        // Keep consistency with model/planner contract scoring.
        score += (uint64_t) pad * 8192;
        score += (uint64_t) (n_chunks > 0 ? (n_chunks - 1) : 0) * 192;
        if (tail != 0 && tail < min_tail) {
            score += 1000000 + (uint64_t) (min_tail - tail) * 4096;
        }

        if (score < best_score) {
            best_score = score;
            best_chunk = candidate;
        }
    }

    return best_chunk;
}

template <bool fast_exp_t>
static __device__ __forceinline__ float ggml_gdn_exp(float x) {
    if constexpr (fast_exp_t) {
        return __expf(x);
    }
    return expf(x);
}

// D148 (upstream #31669): replay, the pending tokens to run before the new ones (see ggml_gated_delta_net_ext).
// n_rep == nullptr: no replay.
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one
    // R172 K11 (not part of the replay): where the state goes, nullptr for the result after the attention
    // output. Set when the CPY of the state into the recurrent cache is fused: every thread reads its state
    // elements first and writes the same elements last, so the destination may be the state source itself.
    float *         state_out;
};

// R172 K7: the inputs the decode kernel computes itself (see ggml_cuda_gdn_prologue_host)
struct gdn_prologue_args {
    const float *  alpha   = nullptr;  // [H] g = softplus(alpha + dt) * a
    const float *  dt      = nullptr;
    const float *  a       = nullptr;
    const float *  beta    = nullptr;  // [H] beta = sigmoid(beta)
    float          eps_q   = 0.0f, scale_q = 1.0f, bias_q = 0.0f;
    float          eps_k   = 0.0f, scale_k = 1.0f, bias_k = 0.0f;
    int            ncols   = 0;        // RMS_NORM row length, a runtime value as in rms_norm_f32
    bool           l2      = false;    // L2_NORM instead of SCALE(RMS_NORM)
    const float *  q_ref   = nullptr;  // verify: outputs of the replaced nodes
    const float *  k_ref   = nullptr;
    const float *  g_ref   = nullptr;
    const float *  b_ref   = nullptr;
    int64_t        sr1     = 0;        // head stride of q_ref/k_ref in floats
    unsigned int * bad     = nullptr;  // [0] mismatching values, [1] kernels checked, [2..5] of q, k, g, beta
};

// -ffast-math may reassociate across expressions; the replaced nodes stored each of these values to memory, so
// the value is pinned in a register here and the next operation starts from exactly those bits
static __device__ __forceinline__ float gdn_opaque(float x) {
#if defined(GGML_USE_HIP)
    asm volatile("" : "+v"(x));
#else
    asm volatile("" : "+f"(x));
#endif
    return x;
}

// the same expressions as op_softplus / op_sigmoid of unary.cu
static __device__ __forceinline__ float gdn_op_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static __device__ __forceinline__ float gdn_op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// SCALE(RMS_NORM(x)) of one 128-float head, as rms_norm_f32<256> computes it for ncols = 128: thread r*32 + lane
// holds x[r*32 + lane], each of the 8 warps reduces its lanes (warps 4..7 hold zeros), lane w of the second stage
// reads warp w's sum (sentinel 0 above 8), then scale = rsqrtf(tmp/ncols + eps), dst = scale * x; SCALE: s*y + b.
// rms_norm_f32 rounds each square before the first butterfly add (its loop accumulates into 0); without the opaque
// square the compiler contracts x*x + partner into one fma here and the sum, so the factor, can move by an ulp
template <int rows_per_lane, int warp_size>
static __device__ __forceinline__ void gdn_prologue_l2(float (&x)[rows_per_lane], const int lane, const float eps,
        const float sc, const float bias, const int ncols) {
    static_assert(warp_size == WARP_SIZE && rows_per_lane * warp_size == 128 && rows_per_lane <= 256 / WARP_SIZE,
                  "the prologue reproduces rms_norm_f32<256> for 128 columns");
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const float tmp = warp_reduce_sum(gdn_opaque(x[r] * x[r]));
        if (lane == r) {
            sum = tmp;
        }
    }
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(sum / ncols + eps);
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const float y = gdn_opaque(scale * x[r]);
        x[r] = gdn_opaque(sc * y + bias);
    }
}

// L2_NORM(x) of one 128-float head, as l2_norm_f32<32> computes it: lane c sums the squares of its columns c, c + 32, ...
template <int rows_per_lane>
static __device__ __forceinline__ void gdn_prologue_l2_norm(float (&x)[rows_per_lane], const float eps) {
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        sum = gdn_opaque(fmaf(x[r], x[r], sum));
    }
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(fmaxf(sum, eps * eps));
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        x[r] = gdn_opaque(scale * x[r]);
    }
}

template <int S_v, bool KDA, bool keep_intermediates_t, bool fast_exp_t, bool prologue_t = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * __restrict__ q,
                                     const float * __restrict__ k,
                                     const float * __restrict__ v,
                                     const float * __restrict__ g,
                                     const float * __restrict__ beta,
                                     const float *              curr_state,  // may be rep.state_out (K11)
                                     float *       __restrict__ dst,
                                     int64_t       H,
                                     int64_t       n_tokens_chunk,
                                     int64_t       n_tokens_total,
                                     int64_t       token_offset,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     const gdn_replay_args rep,
                                     const gdn_prologue_args pro = {}) {
    static_assert(!prologue_t || (!KDA && !keep_intermediates_t), "the prologue is a decode path");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens_total * n_seqs;
    float *       attn_data        = dst;
    float *       state            = rep.state_out != nullptr ? rep.state_out : dst + attn_score_elems;

    const int64_t state_offset       = (sequence * H + h_idx) * S_v * S_v;
    const int64_t state_size_per_token = S_v * S_v * H * n_seqs; // keep_intermediates_t only
    state += state_offset;
    curr_state += state_offset + col * S_v;
    attn_data += (sequence * n_tokens_total * H + token_offset * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    if (rep.n_rep != nullptr) {
        // D148: same update as the main loop below, without the attention output
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_p   = pk + t * rep.sk2;
            const float * g_p   = pgb + t * rep.sg2;
            const float   v_col = pv[t * rep.sv2 + col];
            float beta_val = lane == 0 ? pgb[(rep.n_pend + t) * rep.sg2] : 0.0f;
            beta_val = __shfl_sync(0xffffffff, beta_val, 0, warp_size);

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_p[r * warp_size + lane];
            }

            if constexpr (!KDA) {
                float g_val = lane == 0 ? ggml_gdn_exp<fast_exp_t>(*g_p) : 0.0f;
                g_val = __shfl_sync(0xffffffff, g_val, 0, warp_size);

                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
                }
                const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                const float delta_col = fmaf(-g_val, kv_col, v_col) * beta_val;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
                }
            } else {
                float kv_shard = 0.0f;
                float g_reg[rows_per_lane];
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    g_reg[r] = ggml_gdn_exp<fast_exp_t>(g_p[r * warp_size + lane]);
                    const float gs = g_reg[r] * s_shard[r];
                    kv_shard = fmaf(gs, k_reg[r], kv_shard);
                }
                const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                const float delta_col = (v_col - kv_col) * beta_val;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r] = fmaf(k_reg[r], delta_col, g_reg[r] * s_shard[r]);
                }
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * warp_size + lane] = s_shard[r];
            }
        }
    }

    const float * q_t = q + iq3 * sq3 + iq1 * sq1;
    const float * k_t = k + iq3 * sq3 + iq1 * sq1;
    const float * v_t = v + sequence * sv3 + h_idx * sv1;

    const int64_t gb_base = sequence * sb3 + h_idx * sb1;
    const float * beta_t = beta + gb_base;
    const float * g_t    = g + gb_base * (KDA ? S_v : 1);

    for (int t = 0; t < n_tokens_chunk; t++) {
        float beta_val = 0.0f;
        float g_pre    = 0.0f;  // prologue: g before exp
        if constexpr (prologue_t) {
            if (lane == 0) {
                // ADD (alpha + dt), then SOFTPLUS * a (unary_gated: op(x) * g), then SIGMOID of beta
                const float a_dt = gdn_opaque(pro.alpha[h_idx] + pro.dt[h_idx]);
                g_pre    = gdn_opaque(gdn_op_softplus(a_dt) * pro.a[h_idx]);
                beta_val = gdn_opaque(gdn_op_sigmoid(pro.beta[h_idx]));
            }
        } else {
            beta_val = lane == 0 ? *beta_t : 0.0f;
        }
        beta_val = __shfl_sync(0xffffffff, beta_val, 0, warp_size);

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (prologue_t) {
            if (pro.l2) {
                gdn_prologue_l2_norm<rows_per_lane>(q_reg, pro.eps_q);
                gdn_prologue_l2_norm<rows_per_lane>(k_reg, pro.eps_k);
            } else {
                gdn_prologue_l2<rows_per_lane, warp_size>(q_reg, lane, pro.eps_q, pro.scale_q, pro.bias_q, pro.ncols);
                gdn_prologue_l2<rows_per_lane, warp_size>(k_reg, lane, pro.eps_k, pro.scale_k, pro.bias_k, pro.ncols);
            }
            if (pro.bad != nullptr && blockIdx.z == 0 && threadIdx.y == 0) {
                // verify: one warp per head compares q, k, g and beta bit for bit with the outputs of the replaced nodes
                int bq = 0;
                int bk = 0;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int64_t i = iq1 * pro.sr1 + r * warp_size + lane;
                    bq += __float_as_uint(q_reg[r]) != __float_as_uint(pro.q_ref[i]);
                    bk += __float_as_uint(k_reg[r]) != __float_as_uint(pro.k_ref[i]);
                }
                bq = warp_reduce_sum(bq);
                bk = warp_reduce_sum(bk);
                if (lane == 0) {
                    const unsigned int bg = __float_as_uint(g_pre)    != __float_as_uint(pro.g_ref[h_idx]);
                    const unsigned int bb = __float_as_uint(beta_val) != __float_as_uint(pro.b_ref[h_idx]);
                    if (h_idx == 0 && sequence == 0) {
                        atomicAdd(pro.bad + 1, 1u);
                    }
                    if (bq + bk + bg + bb != 0) {
                        atomicAdd(pro.bad, bq + bk + bg + bb);
                        atomicAdd(pro.bad + 2, (unsigned int) bq);
                        atomicAdd(pro.bad + 3, (unsigned int) bk);
                        atomicAdd(pro.bad + 4, bg);
                        atomicAdd(pro.bad + 5, bb);
                    }
                }
            }
        }

        if constexpr (!KDA) {
            // g is scalar per token for non-KDA; compute once per warp instead of per lane.
            float g_val;
            if constexpr (prologue_t) {
                g_val = lane == 0 ? ggml_gdn_exp<fast_exp_t>(g_pre) : 0.0f;
            } else {
                g_val = lane == 0 ? ggml_gdn_exp<fast_exp_t>(*g_t) : 0.0f;
            }
            g_val = __shfl_sync(0xffffffff, g_val, 0, warp_size);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = fmaf(-g_val, kv_col, v_t[col]) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const float s_next = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
                s_shard[r] = s_next;
                attn_partial = fmaf(s_next, q_reg[r], attn_partial);
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                g_reg[r] = ggml_gdn_exp<fast_exp_t>(g_t[i]);
                const float gs = g_reg[r] * s_shard[r];
                kv_shard = fmaf(gs, k_reg[r], kv_shard);
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const float s_next = fmaf(k_reg[r], delta_col, g_reg[r] * s_shard[r]);
                s_shard[r] = s_next;
                attn_partial = fmaf(s_next, q_reg[r], attn_partial);
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_intermediates_t) {
            float * curr_state = (dst + attn_score_elems) + (token_offset + t) * state_size_per_token + state_offset;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                curr_state[col * S_v + i] = s_shard[r];
            }
        }

        q_t += sq2;
        k_t += sq2;
        v_t += sv2;
        beta_t += sb2;
        if constexpr (KDA) {
            g_t += sb2 * S_v;
        } else {
            g_t += sb2;
        }
    }

    if constexpr (!keep_intermediates_t) {
        // D148: replay with keep committed the state after the replay, the final state is dropped
        if (rep.n_rep != nullptr && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// R172 K22: the prefill kernel (non-KDA, S_v 128, no snapshots, no replay) with L lanes per column instead of a
// wave. The wave-per-column kernel launches H*128 waves (4096 for 32 heads), twice what the GPU holds at once, so its
// sequential token loop ran in two rounds; here a wave serves 32/L columns. Bit for bit the same values: lane p of a
// column group holds the rows of the original lanes p + L*j (j < 32/L), each with the original fma chain over its 4
// rows; warp_reduce_sum's butterfly levels 16 .. L pair original lanes inside one lane (j ^ o/L), so they are done in
// registers in the same order, the levels below L stay shuffles. The next token's inputs are loaded while the
// current one is computed.
template <int L, int NV>
static __device__ __forceinline__ float gdn_lanes_reduce(float (&x)[NV]) {
#pragma unroll
    for (int o = 16; o >= L; o >>= 1) {
        float y[NV];
#pragma unroll
        for (int j = 0; j < NV; j++) {
            y[j] = gdn_opaque(x[j] + x[j ^ (o / L)]);
        }
#pragma unroll
        for (int j = 0; j < NV; j++) {
            x[j] = y[j];
        }
    }
    float r = x[0];
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) {
        r += __shfl_xor_sync(0xffffffff, r, o, L);
    }
    return r;
}

template <int L, bool fast_exp_t>
__global__ void __launch_bounds__(128, 1)
gated_delta_net_lanes_cuda(const float * __restrict__ q,
                           const float * __restrict__ k,
                           const float * __restrict__ v,
                           const float * __restrict__ g,
                           const float * __restrict__ beta,
                           const float *              curr_state,  // may be state_out (K11)
                           float *       __restrict__ attn_out,
                           float *                    state_out,
                           int64_t H, int64_t n_tokens,
                           int64_t sq1, int64_t sq2, int64_t sq3,
                           int64_t sv1, int64_t sv2, int64_t sv3,
                           int64_t sb1, int64_t sb2, int64_t sb3,
                           const uint3 neqk1_magic, const uint3 rq3_magic, float scale) {
    constexpr int S_v = 128;
    constexpr int NV  = 32 / L;   // original lanes per lane
    constexpr int R   = S_v / 32; // rows per original lane
    constexpr int CPB = 4 * 32 / L; // columns per block of 4 waves
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      tid      = threadIdx.y * 32 + threadIdx.x;
    const int      lane     = tid % L;
    const int      col      = blockIdx.z * CPB + tid / L;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_offset = (sequence * H + h_idx) * S_v * S_v + col * S_v;
    const float * cs = curr_state + state_offset;
    float *       so = state_out + state_offset;

    float s[NV][R];
#pragma unroll
    for (int j = 0; j < NV; j++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            s[j][r] = cs[r * 32 + j * L + lane];
        }
    }

    float * attn = attn_out + (sequence * n_tokens * H + h_idx) * S_v;

    const float * q_t  = q + iq3 * sq3 + iq1 * sq1;
    const float * k_t  = k + iq3 * sq3 + iq1 * sq1;
    const float * v_t  = v + sequence * sv3 + h_idx * sv1 + col;
    const int64_t gb   = sequence * sb3 + h_idx * sb1;
    const float * g_t  = g + gb;
    const float * b_t  = beta + gb;

    float kn[NV][R];
    float qn[NV][R];
    float vn;
    float gn;
    float bn;
    auto load = [&](const int64_t t) {
#pragma unroll
        for (int j = 0; j < NV; j++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                kn[j][r] = k_t[t * sq2 + r * 32 + j * L + lane];
                qn[j][r] = q_t[t * sq2 + r * 32 + j * L + lane];
            }
        }
        vn = v_t[t * sv2];
        gn = g_t[t * sb2];
        bn = b_t[t * sb2];
    };
    load(0);

    for (int64_t t = 0; t < n_tokens; t++) {
        float kc[NV][R];
        float qc[NV][R];
#pragma unroll
        for (int j = 0; j < NV; j++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                kc[j][r] = kn[j][r];
                qc[j][r] = qn[j][r];
            }
        }
        const float v_col    = vn;
        const float g_in     = gn;
        const float beta_val = bn;
        if (t + 1 < n_tokens) {
            load(t + 1);
        }

        const float g_val = ggml_gdn_exp<fast_exp_t>(g_in);

        float kv[NV];
#pragma unroll
        for (int j = 0; j < NV; j++) {
            float a = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                a = fmaf(s[j][r], kc[j][r], a);
            }
            kv[j] = gdn_opaque(a);
        }
        const float kv_col    = gdn_lanes_reduce<L, NV>(kv);
        const float delta_col = fmaf(-g_val, kv_col, v_col) * beta_val;

        float at[NV];
#pragma unroll
        for (int j = 0; j < NV; j++) {
            float a = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float s_next = fmaf(kc[j][r], delta_col, g_val * s[j][r]);
                s[j][r] = s_next;
                a = fmaf(s_next, qc[j][r], a);
            }
            at[j] = gdn_opaque(a);
        }
        const float attn_col = gdn_lanes_reduce<L, NV>(at);
        if (lane == 0) {
            attn[col] = attn_col * scale;
        }
        attn += S_v * H;
    }

#pragma unroll
    for (int j = 0; j < NV; j++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            so[r * 32 + j * L + lane] = s[j][r];
        }
    }
}

// GGML_CUDA_GDN_LANES: lanes per column of the K22 prefill kernel (4, 8 or 16; default 8), 0 for the old kernel
static int ggml_cuda_gdn_lanes() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_GDN_LANES");
        const int v = e != nullptr ? atoi(e) : 8;
        return v == 4 || v == 8 || v == 16 ? v : 0;
    }();
    return n;
}

static void launch_gated_delta_net_lanes(int lanes, bool fast_exp,
        const float * q_d, const float * k_d, const float * v_d, const float * g_d, const float * b_d,
        const float * s_d, float * attn_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3, int64_t neqk1, int64_t rq3, float scale, cudaStream_t stream) {
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const dim3  block_dims(32, 4, 1);
    const dim3  grid_dims(H, n_seqs, 128 / (4 * 32 / lanes));
#define R172_GDN_LANES(L, FE) gated_delta_net_lanes_cuda<L, FE><<<grid_dims, block_dims, 0, stream>>>( \
        q_d, k_d, v_d, g_d, b_d, s_d, attn_d, state_d, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, \
        neqk1_magic, rq3_magic, scale)
    switch (lanes * 2 + (fast_exp ? 1 : 0)) {
        case  8: R172_GDN_LANES( 4, false); break;
        case  9: R172_GDN_LANES( 4, true);  break;
        case 16: R172_GDN_LANES( 8, false); break;
        case 17: R172_GDN_LANES( 8, true);  break;
        case 32: R172_GDN_LANES(16, false); break;
        case 33: R172_GDN_LANES(16, true);  break;
        default: GGML_ABORT("fatal error");
    }
#undef R172_GDN_LANES
    CUDA_CHECK(cudaGetLastError());
}

// GGML_CUDA_GDN_VERIFY=1 (diagnostic, graphs not captured): the K22 kernel also runs into a scratch buffer before
// the old kernel and both outputs are compared bit for bit
static __global__ void gdn_verify_cmp(const float * a, const float * b, int64_t n, unsigned int * bad) {
    unsigned int c = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        c += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    }
    if (c != 0) {
        atomicAdd(bad, c);
    }
}

template <bool KDA, bool keep_intermediates_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, const gdn_replay_args & rep, cudaStream_t stream) {
    // RDNA4 prefill can benefit from shorter token loops in this kernel; keep_intermediates path
    // stays unchunked because it writes per-token state snapshots.
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // D148: replay with keep is only built for short verify ubatches, never chunked
    const bool use_chunked_prefill = !keep_intermediates_t && !(rep.n_rep != nullptr && rep.keep) &&
        GGML_CUDA_CC_IS_RDNA4(cc) && n_tokens >= 128;
    // the first launch replays the pending tokens, later chunks continue from the state it wrote
    gdn_replay_args rep_cur = rep;
    // Adaptive chunk size: target ~3-4 kernel launches to minimise dispatch overhead without
    // excessive register pressure per launch.  Sweep (2026-05-08, gfx1201):
    //   n_tokens<=256 => chunk=96  (3 launches) => ~32.5 TPS  (optimal)
    //   n_tokens> 256 => chunk=128 (4 launches) => ~31.5 TPS  (optimal for larger batches)
    int64_t chunk_size = (n_tokens > 256) ? 128 : 96;
    const char * chunk_source = "adaptive-default";

    const char * chunk_policy = std::getenv("LLAMA_DELTA_NET_CHUNK_POLICY");
    const bool use_adaptive_policy = chunk_policy != nullptr && std::strcmp(chunk_policy, "adaptive") == 0;
    if (use_adaptive_policy && !KDA) {
        const int64_t min_tail = ggml_env_i64("LLAMA_DELTA_NET_CHUNK_MIN_TAIL", 32, 1, 127);
        chunk_size = ggml_pick_delta_net_chunk_adaptive(n_tokens, min_tail);
        chunk_source = "adaptive-policy";
    }

    const char * gdn_chunk_override = std::getenv("GGML_GDN_CHUNK_SIZE");
    if (gdn_chunk_override != nullptr) {
        const int64_t parsed = atoll(gdn_chunk_override);
        if (parsed > 0 && parsed % 16 == 0) {
            chunk_size = parsed;
            chunk_source = "ggml-override";
        }
    } else {
        const char * model_chunk_override = std::getenv("LLAMA_DELTA_NET_CHUNK_SIZE");
        if (model_chunk_override != nullptr) {
            const int64_t parsed = atoll(model_chunk_override);
            if (parsed > 0 && parsed % 16 == 0) {
                chunk_size = parsed;
                chunk_source = "model-override";
            }
        }
    }

    const int64_t chunk_tail = n_tokens % chunk_size;
    const int64_t chunk_pad = (chunk_size - chunk_tail) % chunk_size;
    const int64_t n_chunks = (n_tokens + chunk_pad) / chunk_size;

    const bool trace_contract = std::getenv("LLAMA_TRACE_DELTA_NET_CONTRACT") != nullptr;
    const bool trace_path = std::getenv("GGML_TRACE_GDN_PATH") != nullptr;
    const bool trace_timing = std::getenv("GGML_TRACE_GDN_TIMING") != nullptr;
    bool trace_timing_sync_hip = false;
#ifdef GGML_USE_HIP
    trace_timing_sync_hip = trace_timing && std::getenv("GGML_TRACE_GDN_TIMING_SYNC_HIP") != nullptr;
#endif
    const bool trace_timing_pre_sync_hip = trace_timing_sync_hip && std::getenv("GGML_TRACE_GDN_TIMING_PRE_SYNC_HIP") != nullptr;
    const bool use_fast_exp = !KDA && ggml_env_i64("GGML_GDN_FAST_EXP", 0, 0, 1) == 1;
    if (trace_contract) {
        GGML_LOG_INFO(
            "%s: contract kda=%d keep_intermediates=%d source=%s cc=%d chunk_size=%lld n_tokens=%lld pad=%lld tail=%lld n_chunks=%lld chunked_prefill=%d fast_exp=%d\n",
            __func__,
            (int) KDA,
            (int) keep_intermediates_t,
            chunk_source,
            cc,
            (long long) chunk_size,
            (long long) n_tokens,
            (long long) chunk_pad,
            (long long) chunk_tail,
            (long long) n_chunks,
                (int) use_chunked_prefill,
                (int) use_fast_exp);
    }

    if (trace_path) {
        GGML_LOG_INFO(
            "%s: KDA=%d keep_intermediates=%d cc=%d n_tokens=%lld n_seqs=%lld S_v=%lld chunked_prefill=%d chunk_size=%lld fast_exp=%d timing_sync_hip=%d\n",
            __func__,
            (int) KDA,
            (int) keep_intermediates_t,
            cc,
            (long long) n_tokens,
            (long long) n_seqs,
            (long long) S_v,
            (int) use_chunked_prefill,
                (long long) chunk_size,
                (int) use_fast_exp,
                trace_timing_sync_hip ? 1 : 0);
    }

    auto launch_once = [&](const float * q_ptr, const float * k_ptr, const float * v_ptr,
                           const float * g_ptr, const float * b_ptr, const float * state_ptr,
                           int64_t n_tokens_chunk, int64_t token_offset) {
        if (trace_path) {
            GGML_LOG_INFO(
                "%s: launch chunk token_offset=%lld n_tokens_chunk=%lld/%lld\n",
                __func__,
                (long long) token_offset,
                (long long) n_tokens_chunk,
                (long long) n_tokens);
        }
        double pre_sync_ms = 0.0;
        bool pre_sync_applied = false;
    #ifdef GGML_USE_HIP
        if (trace_timing_pre_sync_hip) {
            hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &capture_status));
            const bool capture_active = capture_status != hipStreamCaptureStatusNone;
            if (!capture_active) {
            const auto pre_sync_start = std::chrono::high_resolution_clock::now();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto pre_sync_end = std::chrono::high_resolution_clock::now();
            pre_sync_ms = std::chrono::duration<double, std::milli>(pre_sync_end - pre_sync_start).count();
            pre_sync_applied = true;
            }
        }
    #endif

        const auto timing_start = trace_timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

        if constexpr (!KDA) {
            if (use_fast_exp) {
                switch (S_v) {
                    case 16:
                        gated_delta_net_cuda<16, KDA, keep_intermediates_t, true><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 32:
                        gated_delta_net_cuda<32, KDA, keep_intermediates_t, true><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 64:
                        gated_delta_net_cuda<64, KDA, keep_intermediates_t, true><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 128:
                        gated_delta_net_cuda<128, KDA, keep_intermediates_t, true><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    default:
                        GGML_ABORT("fatal error");
                        break;
                }
            } else {
                switch (S_v) {
                    case 16:
                        gated_delta_net_cuda<16, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 32:
                        gated_delta_net_cuda<32, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 64:
                        gated_delta_net_cuda<64, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    case 128:
                        gated_delta_net_cuda<128, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                            n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                        break;
                    default:
                        GGML_ABORT("fatal error");
                        break;
                }
            }
        } else {
            switch (S_v) {
                case 16:
                    gated_delta_net_cuda<16, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                        q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                        n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                    break;
                case 32:
                    gated_delta_net_cuda<32, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                        q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                        n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                    break;
                case 64:
                    gated_delta_net_cuda<64, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                        q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                        n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                    break;
                case 128:
                    gated_delta_net_cuda<128, KDA, keep_intermediates_t, false><<<grid_dims, block_dims, 0, stream>>>(
                        q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_ptr, dst_d, H,
                        n_tokens_chunk, n_tokens, token_offset, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep_cur);
                    break;
                default:
                    GGML_ABORT("fatal error");
                    break;
            }
        }

        CUDA_CHECK(cudaGetLastError());

        if (trace_timing) {
            const auto timing_after_launch = std::chrono::high_resolution_clock::now();
            const double enqueue_ms = std::chrono::duration<double, std::milli>(timing_after_launch - timing_start).count();
            double sync_ms = 0.0;
            int capture_active = 0;
            bool sync_requested = false;
            bool sync_applied = false;

#ifdef GGML_USE_HIP
            sync_requested = trace_timing_sync_hip;
            if (sync_requested) {
                hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
                CUDA_CHECK(hipStreamIsCapturing(stream, &capture_status));
                capture_active = capture_status != hipStreamCaptureStatusNone;

                if (!capture_active) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const auto timing_after_sync = std::chrono::high_resolution_clock::now();
                    sync_ms = std::chrono::duration<double, std::milli>(timing_after_sync - timing_after_launch).count();
                    sync_applied = true;
                }
            }
#else
            sync_requested = true;
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
            capture_active = capture_status != cudaStreamCaptureStatusNone;

            if (!capture_active) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto timing_after_sync = std::chrono::high_resolution_clock::now();
                sync_ms = std::chrono::duration<double, std::milli>(timing_after_sync - timing_after_launch).count();
                sync_applied = true;
            }
#endif

            GGML_LOG_INFO(
                "%s: timing token_offset=%lld n_tokens_chunk=%lld sync_req=%d pre_sync_applied=%d sync_applied=%d capture=%d pre_sync_ms=%.3f enqueue_ms=%.3f sync_ms=%.3f total_ms=%.3f fast_exp=%d\n",
                __func__,
                (long long) token_offset,
                (long long) n_tokens_chunk,
                sync_requested ? 1 : 0,
                pre_sync_applied ? 1 : 0,
                sync_applied ? 1 : 0,
                capture_active,
                pre_sync_ms,
                enqueue_ms,
                sync_ms,
                enqueue_ms + sync_ms,
                (int) use_fast_exp);
        }
    };

    if (use_chunked_prefill) {
        // later chunks continue from the state the previous one wrote (K11: in the fused destination)
        float * state_base = rep.state_out != nullptr ? rep.state_out : dst_d + S_v * H * n_tokens * n_seqs;
        const float * state_src = s_d;

        for (int64_t token_offset = 0; token_offset < n_tokens; token_offset += chunk_size) {
            const int64_t n_tokens_chunk = (n_tokens - token_offset < chunk_size) ? (n_tokens - token_offset) : chunk_size;

            launch_once(
                q_d + token_offset * sq2,
                k_d + token_offset * sq2,
                v_d + token_offset * sv2,
                g_d + token_offset * sb2,
                b_d + token_offset * sb2,
                state_src,
                n_tokens_chunk,
                token_offset);
            state_src = state_base;
            rep_cur   = {};
            rep_cur.state_out = rep.state_out;
        }
    } else {
        launch_once(
            q_d,
            k_d,
            v_d,
            g_d,
            b_d,
            s_d,
            n_tokens,
            0);
    }

}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    const bool keep_intermediates = (((const int32_t *) dst->op_params)[0] != 0);

    // D148 (upstream #31669): replay inputs of ggml_gated_delta_net_ext
    gdn_replay_args rep = {};
    if (dst->src[6] != nullptr) {
        const ggml_tensor * src_pk  = dst->src[6];
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(!keep_intermediates);
        rep.pk     = (const float *) src_pk->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pk->nb[1] / sizeof(float);
        rep.sk2    = src_pk->nb[2] / sizeof(float);
        rep.sk3    = src_pk->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
    }
    // R172 K11: the state goes straight into the destination of its (fused) CPY
    rep.state_out      = ctx.gdn_state_out;
    ctx.gdn_state_out  = nullptr;
    GGML_ASSERT(rep.state_out == nullptr || !keep_intermediates);

    // R172 K22: the prefill kernel with L lanes per column (see gated_delta_net_lanes_cuda)
    const int lanes = ggml_cuda_gdn_lanes();
    if (lanes != 0 && !kda && !keep_intermediates && rep.n_rep == nullptr && S_v == 128 && n_tokens >= 2 &&
            ggml_cuda_info().devices[ctx.device].warp_size == 32) {
        const bool    fast_exp = ggml_env_i64("GGML_GDN_FAST_EXP", 0, 0, 1) == 1;
        const int64_t n_attn   = S_v * H * n_tokens * n_seqs;
        const int64_t n_state  = S_v * S_v * H * n_seqs;
        float *       state_d  = rep.state_out != nullptr ? rep.state_out : dst_d + n_attn;
        static const bool verify = getenv("GGML_CUDA_GDN_VERIFY") != nullptr;
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (verify) {
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        }
        if (!verify || capture != cudaStreamCaptureStatusNone) {
            launch_gated_delta_net_lanes(lanes, fast_exp, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, stream);
            return;
        }
        // verify: K22 into scratch first (the old kernel may write the state over its source), then the old kernel
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_attn + n_state);
        launch_gated_delta_net_lanes(lanes, fast_exp, q_d, k_d, v_d, g_d, b_d, s_d, scratch.ptr, scratch.ptr + n_attn,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, stream);
        launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
            S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            sb1, sb2, sb3, neqk1, rq3, scale, rep, stream);
        ggml_cuda_pool_alloc<unsigned int> bad(ctx.pool(), 2);
        CUDA_CHECK(cudaMemsetAsync(bad.ptr, 0, 2 * sizeof(unsigned int), stream));
        gdn_verify_cmp<<<256, 256, 0, stream>>>(dst_d, scratch.ptr, n_attn, bad.ptr);
        gdn_verify_cmp<<<256, 256, 0, stream>>>(state_d, scratch.ptr + n_attn, n_state, bad.ptr + 1);
        unsigned int h_bad[2];
        CUDA_CHECK(cudaMemcpyAsync(h_bad, bad.ptr, sizeof(h_bad), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        static int                calls = 0;
        static unsigned long long total = 0;
        calls++;
        total += h_bad[0] + h_bad[1];
        if (h_bad[0] + h_bad[1] != 0 || calls % 64 == 1) {
            GGML_LOG_INFO("R172 K22 verify: lanes=%d n_tokens=%lld attn_bad=%u state_bad=%u (calls=%d, bad total=%llu)\n",
                          lanes, (long long) n_tokens, h_bad[0], h_bad[1], calls, total);
        }
        return;
    }

    if (kda) {
        if (keep_intermediates) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, rep, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, rep, stream);
        }
    } else {
        if (keep_intermediates) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, rep, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, rep, stream);
        }
    }
}

bool ggml_cuda_gdn_prologue_supported(const ggml_tensor * gdn) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] != nullptr || ((const int32_t *) gdn->op_params)[0] != 0) {
        return false;
    }
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * g = gdn->src[3];
    const ggml_tensor * s = gdn->src[5];
    return ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == WARP_SIZE && WARP_SIZE == 32 &&
           v->type == GGML_TYPE_F32 && v->ne[0] == 128 && v->ne[2] == 1 && v->ne[3] == 1 &&
           ggml_is_contiguous_rows(v) && g->ne[0] == 1 && ggml_is_contiguous(s);
}

void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gdn_prologue_host & p) {
    GGML_ASSERT(ggml_cuda_gdn_prologue_supported(dst));
    const ggml_tensor * src_q     = p.q_raw;
    const ggml_tensor * src_k     = p.k_raw;
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_state = dst->src[5];

    GGML_ASSERT(src_q->type == GGML_TYPE_F32 && src_q->nb[0] == sizeof(float) && src_q->ne[0] == 128);
    GGML_ASSERT(ggml_are_same_shape(src_q, src_k) && ggml_are_same_stride(src_q, src_k));

    const int64_t S_v    = src_v->ne[0];
    const int64_t H      = src_v->ne[1];
    const int64_t n_seqs = src_v->ne[3];
    const int64_t neqk1  = src_q->ne[1];
    const int64_t rq3    = n_seqs / src_q->ne[3];

    const int64_t sq1 = src_q->nb[1] / sizeof(float);
    const int64_t sq2 = src_q->nb[2] / sizeof(float);
    const int64_t sq3 = src_q->nb[3] / sizeof(float);
    const int64_t sv1 = src_v->nb[1] / sizeof(float);
    const int64_t sv2 = src_v->nb[2] / sizeof(float);
    const int64_t sv3 = src_v->nb[3] / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    gdn_prologue_args pro;
    pro.alpha   = (const float *) p.alpha->data;
    pro.dt      = (const float *) p.dt->data;
    pro.a       = (const float *) p.a->data;
    pro.beta    = (const float *) p.beta->data;
    pro.eps_q   = p.eps_q;
    pro.scale_q = p.scale_q;
    pro.bias_q  = p.bias_q;
    pro.eps_k   = p.eps_k;
    pro.scale_k = p.scale_k;
    pro.bias_k  = p.bias_k;
    pro.ncols   = (int) src_q->ne[0];
    pro.l2      = p.l2;
    if (p.bad != nullptr) {
        GGML_ASSERT(ggml_are_same_stride(p.q_ref, p.k_ref));
        pro.q_ref = (const float *) p.q_ref->data;
        pro.k_ref = (const float *) p.k_ref->data;
        pro.g_ref = (const float *) p.g_ref->data;
        pro.b_ref = (const float *) p.b_ref->data;
        pro.sr1   = p.q_ref->nb[1] / sizeof(float);
        pro.bad   = p.bad;
    }

    const int  warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int  num_warps = 4;
    const dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    const dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const float * q_d   = (const float *) src_q->data;
    const float * k_d   = (const float *) src_k->data;
    const float * v_d   = (const float *) src_v->data;
    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    gdn_replay_args rep = {};
    rep.state_out     = ctx.gdn_state_out;  // R172 K11
    ctx.gdn_state_out = nullptr;
    cudaStream_t stream = ctx.stream();
    if (ggml_env_i64("GGML_GDN_FAST_EXP", 0, 0, 1) == 1) {
        gated_delta_net_cuda<128, false, false, true, true><<<grid_dims, block_dims, 0, stream>>>(
            q_d, k_d, v_d, nullptr, nullptr, s_d, dst_d, H, 1, 1, 0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            0, 0, 0, neqk1_magic, rq3_magic, scale, rep, pro);
    } else {
        gated_delta_net_cuda<128, false, false, false, true><<<grid_dims, block_dims, 0, stream>>>(
            q_d, k_d, v_d, nullptr, nullptr, s_d, dst_d, H, 1, 1, 0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            0, 0, 0, neqk1_magic, rq3_magic, scale, rep, pro);
    }
    CUDA_CHECK(cudaGetLastError());
}
