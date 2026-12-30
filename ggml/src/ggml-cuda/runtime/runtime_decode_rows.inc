// R199: fusions for decode-sized batches of 1..8 rows (one token, or a draft verification). The older decode fusions take one
// row only, so a verify pass of three rows launched 2397 kernels where one token takes 923.
//
// GGML_CUDA_ROWS_VERIFY=N (with GGML_HIP_DISABLE_GRAPHS=1): every fused result goes to a scratch buffer, the nodes run as
// before and the two are compared; the totals are printed every N evaluations. N=1 also names the results that are off by
// more than 0.1% of their largest value.

enum ggml_cuda_rows_kind { GGML_CUDA_ROWS_MOE, GGML_CUDA_ROWS_CONV, GGML_CUDA_ROWS_GATES, GGML_CUDA_ROWS_OUT, GGML_CUDA_ROWS_KINDS };
static const char * const ggml_cuda_rows_names[GGML_CUDA_ROWS_KINDS] = { "MOE_DECODE", "GDN_CONV", "GDN_GATES", "GDN_OUT" };

static int ggml_cuda_rows_verify() {
    static const int n = getenv("GGML_CUDA_ROWS_VERIFY") != nullptr ? atoi(getenv("GGML_CUDA_ROWS_VERIFY")) : 0;
    return n;
}

static constexpr size_t GGML_CUDA_ROWS_CHECK = 2048 * 1024;  // results to compare, behind the scratch

// VRAM of a context, allocated outside a graph capture (prompt and warm-up evaluations are not captured); nullptr: not now
static char * ggml_cuda_rows_scratch(ggml_backend_cuda_context * ctx) {
    char *& p = ctx->rows_scratch;
    if (p == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &cap));
        if (cap == cudaStreamCaptureStatusNone) {
            CUDA_CHECK(cudaMalloc((void **) &p, GGML_CUDA_ROWS_SCRATCH + (ggml_cuda_rows_verify() ? GGML_CUDA_ROWS_CHECK : 0)));
        }
    }
    return p;
}

struct ggml_cuda_rows_check {
    int           end;  // the last node whose result is compared
    int           kind;
    const float * a;
    const float * b;
    int           n;
    std::string   what;
};
static std::vector<ggml_cuda_rows_check> ggml_cuda_rows_pending[GGML_CUDA_MAX_DEVICES];
static size_t                            ggml_cuda_rows_check_used[GGML_CUDA_MAX_DEVICES] = {};

// scratch for n results that are compared with b once node end has run
static float * ggml_cuda_rows_expect(ggml_backend_cuda_context * ctx, int kind, int end, const float * b, int64_t n, const std::string & what) {
    size_t & used = ggml_cuda_rows_check_used[ctx->device];
    if (ggml_cuda_rows_pending[ctx->device].empty()) {
        used = 0;
    }
    GGML_ASSERT(used + n * sizeof(float) <= GGML_CUDA_ROWS_CHECK);
    float * a = (float *) (ggml_cuda_rows_scratch(ctx) + GGML_CUDA_ROWS_SCRATCH + used);
    used += n * sizeof(float);
    ggml_cuda_rows_pending[ctx->device].push_back({ end, kind, a, b, (int) n, what });
    return a;
}

static __global__ void ggml_cuda_rows_compare_kernel(const float * a, const float * b, const int n, unsigned int * c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float d = fabsf(a[i] - b[i]);
    atomicAdd(c, 1u);
    if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
        atomicAdd(c + 1, 1u);
    }
    atomicMax(c + 2, __float_as_uint(d == d ? d : INFINITY));
    atomicMax(c + 3, __float_as_uint(fabsf(b[i])));
}

// compares what the nodes before i have finished; i = n_nodes at the end of an evaluation
static void ggml_cuda_rows_flush(ggml_backend_cuda_context * ctx, int i, bool last) {
    static unsigned int * counts[GGML_CUDA_MAX_DEVICES] = {};
    static int64_t        evals[GGML_CUDA_MAX_DEVICES]  = {};
    auto & pending = ggml_cuda_rows_pending[ctx->device];
    unsigned int *& c = counts[ctx->device];
    if (c == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &c, 4 * (GGML_CUDA_ROWS_KINDS + 1) * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(c, 0, 4 * GGML_CUDA_ROWS_KINDS * sizeof(unsigned int), ctx->stream()));
    }
    const auto read = [&](unsigned int * h, int kind, int kinds) {
        CUDA_CHECK(cudaMemcpyAsync(h, c + 4 * kind, 4 * kinds * sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx->stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    };
    const auto real = [](unsigned int v) {
        float f;
        memcpy(&f, &v, sizeof(f));
        return f;
    };
    size_t keep = 0;
    for (const auto & p : pending) {
        if (p.end >= i) {
            pending[keep++] = p;
            continue;
        }
        ggml_cuda_rows_compare_kernel<<<(p.n + 255) / 256, 256, 0, ctx->stream()>>>(p.a, p.b, p.n, c + 4 * p.kind);
        CUDA_CHECK(cudaGetLastError());
        if (ggml_cuda_rows_verify() == 1) {
            unsigned int h[4];
            CUDA_CHECK(cudaMemsetAsync(c + 4 * GGML_CUDA_ROWS_KINDS, 0, sizeof(h), ctx->stream()));
            ggml_cuda_rows_compare_kernel<<<(p.n + 255) / 256, 256, 0, ctx->stream()>>>(p.a, p.b, p.n, c + 4 * GGML_CUDA_ROWS_KINDS);
            read(h, GGML_CUDA_ROWS_KINDS, 1);
            if (real(h[2]) > 0.001f * real(h[3])) {
                GGML_LOG_INFO("rows verify: device %d %s %s: evaluation %lld, %u of %u values differ, by up to %.3g of %.3g\n", ctx->device,
                    ggml_cuda_rows_names[p.kind], p.what.c_str(), (long long) evals[ctx->device], h[1], h[0], real(h[2]), real(h[3]));
            }
        }
    }
    pending.resize(keep);
    if (last && ++evals[ctx->device] % ggml_cuda_rows_verify() == 0) {
        unsigned int h[4 * GGML_CUDA_ROWS_KINDS];
        read(h, 0, GGML_CUDA_ROWS_KINDS);
        for (int k = 0; k < GGML_CUDA_ROWS_KINDS; k++) {
            GGML_LOG_INFO("rows verify: device %d %-12s %u values, %u differ, largest difference %.3g of %.3g\n", ctx->device,
                ggml_cuda_rows_names[k], h[4 * k], h[4 * k + 1], real(h[4 * k + 2]), real(h[4 * k + 3]));
        }
    }
}

// the same data as x, all of it, computed by the same node
static bool ggml_cuda_rows_same(const ggml_tensor * t, const ggml_tensor * x) {
    const auto root = [](const ggml_tensor * q) {
        while (q->src[0] != nullptr && (q->op == GGML_OP_VIEW || q->op == GGML_OP_RESHAPE)) {
            q = q->src[0];
        }
        return q;
    };
    return t->data == x->data && t->type == x->type && ggml_nelements(t) == ggml_nelements(x) && ggml_is_contiguous(t) &&
           ggml_is_contiguous(x) && root(t) == root(x);
}

static bool ggml_cuda_rows_vram_weight(const ggml_backend_cuda_context * ctx, const ggml_tensor * w) {
    const ggml_tensor * base = w->view_src ? w->view_src : w;
    return w->data != nullptr && base->buffer != nullptr && base->buffer->buft == ggml_backend_cuda_buffer_type(ctx->device) &&
           !ggml_cuda_in_compute_buffer(w);
}

#if defined(GGML_USE_HIP)
// the q8_1 copy of the T contiguous rows of x that a matrix of this type reads: written by the node that computed x (R172 K9),
// left by a matmul before (K8), or made here. stride: blocks from row to row
static const block_q8_1 * ggml_cuda_rows_q8(ggml_backend_cuda_context * ctx, const ggml_tensor * x, ggml_type type, int64_t T,
        ggml_cuda_pool_alloc<char> & pool, int64_t & stride) {
    const int64_t n      = ggml_nelements(x) / T;
    const int64_t padded = GGML_PAD(n, MATRIX_ROW_PADDING);
    const size_t  bytes  = T * padded / QK8_1 * sizeof(block_q8_1);
    bool   hit = false, produced = false;
    char * y   = ggml_cuda_q8_reuse_lookup(*ctx, x, bytes, hit, produced);
    if (y == nullptr) {
        pool.pool = &ctx->pool();
        y = pool.alloc(bytes);
    }
    if (!hit) {
        quantize_row_q8_1_cuda((const float *) x->data, nullptr, y, type, n, n, n, n * T, padded, 1, T, 1, ctx->stream());
    }
    stride = padded / QK8_1;
    return (const block_q8_1 *) y;
}
// MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU, MUL_MAT_ID(down), MUL(router weights), the ADDs of the experts, then MUL_MAT(gate),
// MUL_MAT(up), GLU, MUL_MAT(down) of the shared expert, MUL_MAT(its gate), SIGMOID, MUL, ADD: two launches (moe-decode.cuh).
// GGML_CUDA_MOE_DECODE=0 turns it off. Returns the number of nodes after i that are done too.
static int ggml_cuda_try_moe_decode(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_MOE_DECODE");
        return v == nullptr || atoi(v) != 0;
    }();
    if (!enabled || cg->nodes[i]->op != GGML_OP_MUL_MAT_ID || ctx->curr_stream_no != 0 || ggml_cuda_fusion_skipped("MOE_DECODE") ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx->device].cc)) {
        return 0;
    }
    char * scratch = ggml_cuda_rows_scratch(ctx);
    const ggml_tensor * ids = cg->nodes[i]->src[2];
    const int64_t S = ids->ne[0], T = ids->ne[1];
    if (scratch == nullptr || S < 2 || S > GGML_CUDA_MOE_DECODE_MAX_USED || T > GGML_CUDA_MOE_DECODE_MAX_TOK || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return 0;
    }
    const auto refused = [&](const char * why) {
        ggml_cuda_moe_tail_trace(why, cg->nodes[i]);
        return 0;
    };

    // the launched nodes in their order
    constexpr int n_max = 12 + GGML_CUDA_MOE_DECODE_MAX_USED;
    ggml_tensor * n[n_max];
    const int     count = 12 + (int) S;
    int           end   = i;
    int           idown = i;
    for (int k = 0, j = i; k < count; k++) {
        if (j >= cg->n_nodes || cg->nodes[j]->type != GGML_TYPE_F32) {
            return refused("MOE_DECODE refused (nodes)");
        }
        n[k]  = cg->nodes[j];
        end   = j;
        idown = k == 3 ? j : idown;
        j    = ggml_cuda_hc_seg_next(cg, j + 1);
    }
    const auto once = [&](const ggml_tensor * t) { return ggml_cuda_gdn_single_use(cg, t); };

    // gate and up of either pair, by the GLU that reads them
    const auto pair = [&](const ggml_tensor * p, const ggml_tensor * q, const ggml_tensor * glu, ggml_op op, const ggml_tensor *& gate,
            const ggml_tensor *& up) {
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
            return false;
        }
        gate = glu->src[0];
        up   = glu->src[1];
        return ((gate == p && up == q) || (gate == q && up == p)) && p->op == op && q->op == op && once(p) && once(q) &&
               p->src[1] == q->src[1] && p->src[2] == q->src[2] && p->src[0]->type == q->src[0]->type &&
               ggml_are_same_shape(p->src[0], q->src[0]) && ggml_are_same_stride(p->src[0], q->src[0]);
    };
    const ggml_tensor * gate, * up, * sh_gate, * sh_up;
    const ggml_tensor * glu = n[2], * down = n[3], * mul = n[4];
    if (!pair(n[0], n[1], glu, GGML_OP_MUL_MAT_ID, gate, up) || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || down->src[2] != ids ||
            !once(glu) || !once(down) || mul->op != GGML_OP_MUL || mul->src[0] != down || !ggml_are_same_shape(mul, down)) {
        return refused("MOE_DECODE refused (experts)");
    }
    const ggml_tensor * x = gate->src[1];
    const ggml_tensor * w = mul->src[1];
    const int64_t n_embd = x->ne[0], n_ff = glu->ne[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 || down->ne[0] != n_embd ||
            down->ne[1] != S || down->ne[2] != T || w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != S || w->ne[2] != T || w->ne[3] != 1 ||
            ggml_cuda_gdn_use_count(cg, mul) != (int) S || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return refused("MOE_DECODE refused (experts, shape)");
    }
    // ((slot 0 + slot 1) + slot 2) + ...
    const auto slot = [&](const ggml_tensor * v, int64_t s) {
        return v->op == GGML_OP_VIEW && v->src[0] == mul && v->type == GGML_TYPE_F32 && v->view_offs == (size_t) s * mul->nb[1] && v->ne[0] == n_embd &&
               ggml_nelements(v) == n_embd * T && (T == 1 || v->nb[1] == mul->nb[2]) && once(v);
    };
    const ggml_tensor * sum = nullptr;
    for (int k = 0; k < S - 1; k++) {
        const ggml_tensor * a = n[5 + k];
        if (a->op != GGML_OP_ADD || !(k == 0 ? slot(a->src[0], 0) : a->src[0] == sum) || !slot(a->src[1], k + 1) || !once(a)) {
            return refused("MOE_DECODE refused (sum)");
        }
        sum = a;
    }
    const ggml_tensor * const * m = n + 4 + S;
    const ggml_tensor * sh_glu = m[2], * sh_down = m[3], * sg = m[4], * sig = m[5], * sh_mul = m[6], * out = m[7];
    if (!pair(m[0], m[1], sh_glu, GGML_OP_MUL_MAT, sh_gate, sh_up) || sh_down->op != GGML_OP_MUL_MAT || sh_down->src[1] != sh_glu || !once(sh_glu) ||
            !once(sh_down) || sg->op != GGML_OP_MUL_MAT || !once(sg) || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            sig->src[0] != sg || !once(sig) || sh_mul->op != GGML_OP_MUL || !once(sh_mul) ||
            !((sh_mul->src[0] == sh_down && sh_mul->src[1] == sig) || (sh_mul->src[0] == sig && sh_mul->src[1] == sh_down)) ||
            out->op != GGML_OP_ADD || !((out->src[0] == sum && out->src[1] == sh_mul) || (out->src[0] == sh_mul && out->src[1] == sum))) {
        return refused("MOE_DECODE refused (shared expert)");
    }
    const auto matrix = [&](const ggml_tensor * t, int64_t ne0, int64_t ne1, bool experts) {
        return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[3] == 1 && (experts || t->ne[2] == 1) && t->nb[0] == ggml_type_size(t->type) &&
               ggml_cuda_rows_vram_weight(ctx, t);
    };
    if (!ggml_cuda_rows_same(sh_gate->src[1], x) || !ggml_cuda_rows_same(sg->src[1], x) || !ggml_is_contiguous(out) || out->ne[0] != n_embd ||
            ggml_nelements(out) != n_embd * T || !ggml_cuda_moe_decode_ok(gate->src[0]->type, down->src[0]->type, n_embd, n_ff) ||
            sh_gate->src[0]->type != GGML_TYPE_Q8_0 || sh_down->src[0]->type != GGML_TYPE_Q8_0 || sg->src[0]->type != GGML_TYPE_F32 ||
            !matrix(gate->src[0], n_embd, n_ff, true) || !matrix(up->src[0], n_embd, n_ff, true) || !matrix(down->src[0], n_ff, n_embd, true) ||
            !matrix(sh_gate->src[0], n_embd, n_ff, false) || !matrix(sh_up->src[0], n_embd, n_ff, false) ||
            !matrix(sh_down->src[0], n_ff, n_embd, false) || !matrix(sg->src[0], n_embd, 1, false)) {
        return refused("MOE_DECODE refused (weights)");
    }

    ggml_cuda_moe_decode_args a;
    a.n_tok   = (int) T;
    a.n_used  = (int) S;
    a.n_embd  = (int) n_embd;
    a.n_ff    = (int) n_ff;
    size_t used = 0;
    const auto take = [&](size_t bytes) {
        char * p = scratch + used;
        used += GGML_PAD(bytes, 256);
        return p;
    };
    a.h     = (block_q8_1 *) take(T * S * n_ff / QK8_1 * sizeof(block_q8_1));
    a.h_sh  = (block_q8_1 *) take(T * n_ff / QK8_1 * sizeof(block_q8_1));
    a.ids_p = (int32_t *) take(T * S * sizeof(int32_t));
    a.w_p   = (float *) take(T * S * sizeof(float));
    a.g_out = (float *) take(T * sizeof(float));
    if (used > GGML_CUDA_ROWS_SCRATCH) {
        return refused("MOE_DECODE refused (size)");
    }

    ggml_cuda_pool_alloc<char> y_pool;
    a.x         = ggml_cuda_rows_q8(ctx, x, gate->src[0]->type, T, y_pool, a.x_stride);
    a.xf        = (const float *) x->data;
    a.xf_stride = n_embd;

    a.gate     = (const char *) gate->src[0]->data;
    a.up       = (const char *) up->src[0]->data;
    a.down     = (const char *) down->src[0]->data;
    a.exp_glu  = gate->src[0]->nb[2];
    a.exp_down = down->src[0]->nb[2];
    a.row_glu  = gate->src[0]->nb[1];
    a.row_down = down->src[0]->nb[1];
    a.ids      = (const char *) ids->data;
    a.ids_nb0  = ids->nb[0];
    a.ids_nb1  = ids->nb[1];
    a.w        = (const char *) w->data;
    a.w_nb0    = w->nb[1];
    a.w_nb1    = w->nb[2];

    a.sh_gate     = (const char *) sh_gate->src[0]->data;
    a.sh_up       = (const char *) sh_up->src[0]->data;
    a.sh_down     = (const char *) sh_down->src[0]->data;
    a.sh_row_glu  = sh_gate->src[0]->nb[1];
    a.sh_row_down = sh_down->src[0]->nb[1];
    // one token: the router launch has already computed the gate of the shared expert (R172 K21)
    const bool verify = ggml_cuda_rows_verify() > 0;
    const ggml_cuda_k21_state & k21 = ggml_cuda_k21_states[ctx->device];
    a.g = T == 1 && k21.gmv == sg && k21.epoch == ctx->q8_epoch ? k21.ptr : nullptr;
    if (a.g == nullptr) {
        a.sh_sig = (const float *) sg->src[0]->data;
        a.g      = a.g_out;
    } else if (!verify) {
        ggml_cuda_k21_take(ctx, sg);
    }
    a.out        = verify ? ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_MOE, end, (const float *) out->data, n_embd * T,
            std::string(out->name) + " " + ggml_type_name(gate->src[0]->type) + " " + ggml_type_name(down->src[0]->type) + " rows " +
            std::to_string(T)) : (float *) out->data;
    a.out_stride = n_embd;
    ggml_cuda_moe_decode_glu(a, gate->src[0]->type, ctx->stream());
    ggml_cuda_rows_stamp(ctx, idown);
    ggml_cuda_moe_decode_down(a, down->src[0]->type, ctx->stream());
    ggml_cuda_moe_tail_trace("MOE_DECODE fused", out);
    ggml_cuda_fusion_trace("MOE_DECODE");
    return verify ? 0 : end - i;
}

// t is all of p in order, through views and reshapes that have no other reader
static bool ggml_cuda_rows_reads(const ggml_cgraph * cg, const ggml_tensor * t, const ggml_tensor * p) {
    const ggml_tensor * q = t;
    while (q != p && q->src[0] != nullptr && (q->op == GGML_OP_VIEW || q->op == GGML_OP_RESHAPE) && ggml_cuda_gdn_single_use(cg, q)) {
        q = q->src[0];
    }
    return q == p && ggml_cuda_gdn_single_use(cg, p) && t->data == p->data && ggml_nelements(t) == ggml_nelements(p) && ggml_is_contiguous(t) &&
           ggml_is_contiguous(p);
}

static const ggml_tensor * ggml_cuda_rows_root(const ggml_tensor * t) {
    while (t->src[0] != nullptr && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE)) {
        t = t->src[0];
    }
    return t;
}

static bool ggml_cuda_rows_overlap(const void * p, size_t np, const void * q, size_t nq) {
    return (const char *) p < (const char *) q + nq && (const char *) q < (const char *) p + np;
}

// The parts of a gated delta net layer of qwen4exp around the matrix products and the delta net itself, 2..8 tokens
// (gdn-rows.cuh). GGML_CUDA_GDN_ROWS=0 turns them off, 2 leaves the gather of the convolution history alone.
static int ggml_cuda_gdn_rows_mode() {
    static const int mode = [] {
        const char * v = getenv("GGML_CUDA_GDN_ROWS");
        return v == nullptr ? 1 : atoi(v);
    }();
    return mode;
}

// [GET_ROWS(history), MUL_MAT(qkvz),] CONCAT(history, new columns), CPY(its tail to the cells), SSM_CONV, SILU
// [, RMS_NORM, SCALE of two parts of the channels]
static int ggml_cuda_try_gdn_rows_conv(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const bool verify = ggml_cuda_rows_verify() > 0;
    const ggml_tensor * gather = nullptr;
    int i_mm = -1, i_cat = i;
    if (cg->nodes[i]->op == GGML_OP_GET_ROWS) {
        gather = cg->nodes[i];
        i_mm   = ggml_cuda_hc_seg_next(cg, i + 1);
        i_cat  = i_mm < cg->n_nodes && cg->nodes[i_mm]->op == GGML_OP_MUL_MAT ? ggml_cuda_hc_seg_next(cg, i_mm + 1) : cg->n_nodes;
        if (verify || ggml_cuda_gdn_rows_mode() == 2) {
            return 0;
        }
    }
    if (i_cat >= cg->n_nodes || cg->nodes[i_cat]->op != GGML_OP_CONCAT) {
        return 0;
    }
    const ggml_tensor * cat = cg->nodes[i_cat];
    const int64_t T = cat->ne[0] - 3, C = cat->ne[1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || T < 2 || T > GGML_CUDA_GDN_ROWS_MAX_TOK || C % 128 != 0 ||
            cat->ne[2] != 1 || cat->ne[3] != 1 || !ggml_is_contiguous(cat) || ggml_cuda_gdn_use_count(cg, cat) != 2 ||
            (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    const auto refused = [&](const char * why) {
        ggml_cuda_moe_tail_trace(why, cat);
        return 0;
    };
    // both inputs channels first
    const ggml_tensor * st = cat->src[0], * xn = cat->src[1];
    const auto columns = [&](const ggml_tensor * t, int64_t n) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == n && t->ne[1] == C && ggml_nelements(t) == n * C && t->nb[1] == sizeof(float) &&
               t->nb[0] % sizeof(float) == 0 && t->nb[0] >= C * sizeof(float);
    };
    ggml_cuda_gdn_rows_conv_args a;
    if (!columns(st, 3) || !columns(xn, T)) {
        return refused("GDN_CONV refused (window)");
    }
    a.hist   = (const float *) st->data;
    a.hist_s = st->nb[0] / sizeof(float);
    int64_t n_hist = 3;
    if (gather != nullptr) {
        const ggml_tensor * h = gather->src[0], * cols = gather->src[1];
        if (st->src[0] != gather || !ggml_cuda_gdn_single_use(cg, gather) || !ggml_cuda_gdn_single_use(cg, st) || h->type != GGML_TYPE_F32 ||
                h->ne[0] != C || h->ne[2] != 1 || h->ne[3] != 1 || h->nb[0] != sizeof(float) || h->nb[1] % sizeof(float) != 0 ||
                cols->type != GGML_TYPE_I32 || ggml_nelements(cols) != 3 || !ggml_is_contiguous(cols) || ggml_cuda_rows_root(xn) != cg->nodes[i_mm]) {
            return refused("GDN_CONV refused (gather)");
        }
        a.hist   = (const float *) h->data;
        a.hist_s = h->nb[1] / sizeof(float);
        a.cols   = (const int32_t *) cols->data;
        n_hist   = h->ne[1];
    }
    a.x     = (const float *) xn->data;
    a.x_s   = xn->nb[0] / sizeof(float);
    a.n_ch  = (int) C;
    a.n_tok = (int) T;

    const int i_cpy  = ggml_cuda_hc_seg_next(cg, i_cat + 1);
    const int i_conv = i_cpy < cg->n_nodes ? ggml_cuda_hc_seg_next(cg, i_cpy + 1) : cg->n_nodes;
    const int i_silu = i_conv < cg->n_nodes ? ggml_cuda_hc_seg_next(cg, i_conv + 1) : cg->n_nodes;
    if (i_silu >= cg->n_nodes) {
        return 0;
    }
    const ggml_tensor * cpy = cg->nodes[i_cpy], * conv = cg->nodes[i_conv], * silu = cg->nodes[i_silu];
    const ggml_tensor * tail = cpy->src[0];
    if (cpy->op != GGML_OP_CPY || tail->op != GGML_OP_TRANSPOSE || tail->view_src != cat || !ggml_cuda_gdn_single_use(cg, tail) || tail->ne[0] != C || tail->nb[0] != cat->nb[1] ||
            tail->nb[1] != sizeof(float) || ggml_nelements(tail) != C * tail->ne[1] || tail->ne[1] > 3 + T ||
            tail->view_offs != (size_t) (3 + T - tail->ne[1]) * sizeof(float) || cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy)) {
        return refused("GDN_CONV refused (copy)");
    }
    const ggml_tensor * w = conv->src[1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cat || !ggml_cuda_gdn_single_use(cg, conv) || w->type != GGML_TYPE_F32 || w->ne[0] != 4 ||
            w->ne[1] != C || !ggml_is_contiguous(w) || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            silu->src[0] != conv || silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || silu->ne[0] != C || ggml_nelements(silu) != C * T) {
        return refused("GDN_CONV refused (convolution)");
    }
    a.cells = (float *) cpy->data;
    a.n_dst = (int) tail->ne[1];
    a.w     = (const float *) w->data;
    a.out   = (float *) silu->data;

    // x * scale / rms(x) of two parts
    const ggml_tensor * scaled[2] = {};
    int end = i_silu, n_part = 0;
    for (int j = ggml_cuda_hc_seg_next(cg, i_silu + 1); n_part < 2 && j < cg->n_nodes; n_part++) {
        const int k = ggml_cuda_hc_seg_next(cg, j + 1);
        if (k >= cg->n_nodes) {
            break;
        }
        const ggml_tensor * rms = cg->nodes[j], * s = cg->nodes[k];
        const ggml_tensor * p   = rms->op == GGML_OP_RMS_NORM ? rms->src[0] : nullptr;
        if (p == nullptr || s->op != GGML_OP_SCALE || s->src[0] != rms || !ggml_cuda_gdn_single_use(cg, rms) || ggml_get_op_params_f32(s, 1) != 0.0f ||
                p->type != GGML_TYPE_F32 || p->ne[0] != 128 || p->ne[2] != T || p->ne[3] != 1 || p->nb[0] != sizeof(float) ||
                p->nb[1] != 128 * sizeof(float) || p->nb[2] != C * sizeof(float) || ggml_cuda_rows_root(p) != silu || !ggml_is_contiguous(s) ||
                (n_part > 0 && p->ne[1] != a.n_head)) {
            break;
        }
        const int64_t off = ((const char *) p->data - (const char *) silu->data) / (int64_t) sizeof(float);
        if (off < 0 || off % 128 != 0 || off + p->ne[1] * 128 > C || (n_part > 0 && off < a.ch0[0] + p->ne[1] * 128 && a.ch0[0] < off + p->ne[1] * 128)) {
            break;
        }
        a.n_head        = (int) p->ne[1];
        a.ch0[n_part]   = (int) off;
        a.eps[n_part]   = ggml_get_op_params_f32(rms, 0);
        a.scale[n_part] = ggml_get_op_params_f32(s, 0);
        a.norm[n_part]  = (float *) s->data;
        scaled[n_part]  = s;
        end = k;
        j   = ggml_cuda_hc_seg_next(cg, k + 1);
    }
    if (n_part < 2) {
        a.n_head = 0;
        end      = i_silu;
    }

    // what a workgroup writes may lie on what another one reads only if every channel keeps its place in the row
    const size_t nh = ((n_hist - 1) * a.hist_s + C) * sizeof(float), nx = ((T - 1) * a.x_s + C) * sizeof(float);
    const auto apart = [&](const void * p, size_t np, bool rows) {
        const bool in_place = rows && a.hist_s == C && ((const char *) p - (const char *) a.hist) % (int64_t) (C * sizeof(float)) == 0;
        return (in_place || !ggml_cuda_rows_overlap(p, np, a.hist, nh)) && !ggml_cuda_rows_overlap(p, np, a.x, nx);
    };
    bool ok = apart(a.cells, C * a.n_dst * sizeof(float), true) && apart(a.out, C * T * sizeof(float), true);
    for (int p = 0; p < 2 && a.n_head > 0; p++) {
        const size_t n = ggml_nbytes(scaled[p]);
        ok = ok && apart(a.norm[p], n, false) && !ggml_cuda_rows_overlap(a.norm[p], n, a.out, C * T * sizeof(float)) &&
             (p == 0 || !ggml_cuda_rows_overlap(a.norm[p], n, a.norm[0], n));
    }
    if (!ok) {
        return refused("GDN_CONV refused (aliasing)");
    }

    if (gather != nullptr) {
        const int q8_node = ctx->q8_node;
        ctx->q8_node = i_mm;
        ggml_cuda_rows_stamp(ctx, i_mm);
        ggml_cuda_mul_mat(*ctx, cg->nodes[i_mm]->src[0], cg->nodes[i_mm]->src[1], cg->nodes[i_mm]);
        ggml_cuda_rows_stamp(ctx, i_cat);
        ctx->q8_node = q8_node;
    }
    if (verify) {
        const std::string rows = " rows " + std::to_string(T);
        a.cells = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_CONV, i_cpy, a.cells, C * a.n_dst, cpy->name + rows);
        a.out   = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_CONV, i_silu, a.out, C * T, silu->name + rows);
        for (int p = 0; p < 2 && a.n_head > 0; p++) {
            a.norm[p] = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_CONV, end, a.norm[p], ggml_nelements(scaled[p]), scaled[p]->name + rows);
        }
    }
    ggml_cuda_gdn_rows_conv(a, ctx->stream());
    ggml_cuda_moe_tail_trace(gather != nullptr ? "GDN_CONV fused with its gather" : "GDN_CONV fused", silu);
    ggml_cuda_fusion_trace("GDN_ROWS_CONV");
    return verify ? 0 : end - i;
}

// MUL_MAT(q8_0, the alphas and the betas), CONT(alphas), ADD(dt), SOFTPLUS, MUL(a), CONT(betas), SIGMOID
static int ggml_cuda_try_gdn_rows_gates(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const ggml_tensor * ba = cg->nodes[i], * m = ba->src[0], * x = ba->src[1];
    const int64_t T = ba->ne[1], H = ba->ne[0] / 2;
    if (m->type != GGML_TYPE_Q8_0 || m->ne[0] != 2048 || m->ne[2] != 1 || m->ne[3] != 1 || ba->ne[0] % 2 != 0 || H > 128 || T < 2 ||
            T > GGML_CUDA_GDN_ROWS_MAX_TOK || ggml_nelements(ba) != 2 * H * T || !ggml_cuda_rows_vram_weight(ctx, m) || x->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || ggml_cuda_gdn_use_count(cg, ba) != 2 || (ba->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    const ggml_tensor * n[6];
    int end = i;
    for (int k = 0; k < 6; k++) {
        end = ggml_cuda_hc_seg_next(cg, end + 1);
        if (end >= cg->n_nodes) {
            return 0;
        }
        n[k] = cg->nodes[end];
    }
    const auto unary = [](const ggml_tensor * t, ggml_unary_op op) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; };
    const ggml_tensor * ca = n[0], * add = n[1], * sp = n[2], * mul = n[3], * cb = n[4], * sig = n[5];
    const auto part = [&](const ggml_tensor * c, int & row0) {
        const ggml_tensor * v = c->src[0];
        if (c->op != GGML_OP_CONT || v->op != GGML_OP_VIEW || v->src[0] != ba || !ggml_cuda_gdn_single_use(cg, v) || v->ne[0] != H ||
                v->ne[1] != T || ggml_nelements(v) != H * T || v->nb[0] != sizeof(float) || v->nb[1] != ba->nb[1]) {
            return false;
        }
        row0 = (int) (v->view_offs / sizeof(float));
        return row0 == 0 || row0 == H;
    };
    // one value per head, off the results
    const auto head = [&](const ggml_tensor * t) {
        return ggml_cuda_gdn_f32_vec(t, H) && t->ne[0] == H && !ggml_cuda_rows_overlap(t->data, H * sizeof(float), mul->data, H * T * sizeof(float)) &&
               !ggml_cuda_rows_overlap(t->data, H * sizeof(float), sig->data, H * T * sizeof(float));
    };
    ggml_cuda_gdn_rows_gates_args a;
    if (!part(ca, a.alpha0) || !part(cb, a.beta0) || a.alpha0 == a.beta0 || add->op != GGML_OP_ADD || !ggml_cuda_rows_reads(cg, add->src[0], ca) ||
            !head(add->src[1]) || !unary(sp, GGML_UNARY_OP_SOFTPLUS) || sp->src[0] != add || !ggml_cuda_gdn_single_use(cg, add) ||
            mul->op != GGML_OP_MUL || mul->src[0] != sp || !head(mul->src[1]) || !ggml_cuda_gdn_single_use(cg, sp) || !ggml_is_contiguous(mul) ||
            !unary(sig, GGML_UNARY_OP_SIGMOID) || !ggml_cuda_rows_reads(cg, sig->src[0], cb) || !ggml_is_contiguous(sig) ||
            ggml_nelements(mul) != H * T || ggml_nelements(sig) != H * T) {
        ggml_cuda_moe_tail_trace("GDN_GATES refused", ba);
        return 0;
    }
    ggml_cuda_pool_alloc<char> pool;
    a.w      = (const char *) m->data;
    a.row    = m->nb[1];
    a.y      = ggml_cuda_rows_q8(ctx, x, m->type, T, pool, a.y_s);
    a.n_tok  = (int) T;
    a.n_head = (int) H;
    a.dt     = (const float *) add->src[1]->data;
    a.scale  = (const float *) mul->src[1]->data;
    a.gate   = (float *) mul->data;
    a.beta   = (float *) sig->data;
    const bool verify = ggml_cuda_rows_verify() > 0;
    if (verify) {
        a.gate = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_GATES, end, a.gate, H * T, mul->name);
        a.beta = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_GATES, end, a.beta, H * T, sig->name);
    }
    ggml_cuda_gdn_rows_gates(a, ctx->stream());
    ggml_cuda_moe_tail_trace("GDN_GATES fused", ba);
    ggml_cuda_fusion_trace("GDN_ROWS_GATES");
    return verify ? 0 : end - i;
}

// RMS_NORM, MUL(w), CONT(z), SIGMOID, MUL
static int ggml_cuda_try_gdn_rows_out(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static constexpr ggml_op ops[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const ggml_tensor * n[5];
    int end = i;
    for (int k = 0; k < 5; k++) {
        end = k == 0 ? i : ggml_cuda_hc_seg_next(cg, end + 1);
        if (end >= cg->n_nodes || cg->nodes[end]->op != ops[k]) {
            return 0;
        }
        n[k] = cg->nodes[end];
    }
    const ggml_tensor * rms = n[0], * mul = n[1], * cont = n[2], * sig = n[3], * out = n[4], * x = rms->src[0], * z = cont->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t H = x->ne[1], T = x->ne[2], N = 128 * H * T;
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->ne[3] != 1 || !ggml_is_contiguous(x) || T < 2 || T > GGML_CUDA_GDN_ROWS_MAX_TOK ||
            (mul->src[0] != rms && mul->src[1] != rms) || !ggml_cuda_gdn_single_use(cg, rms) || w->type != GGML_TYPE_F32 || w->ne[0] != 128 ||
            ggml_nelements(w) != 128 || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) ||
            ggml_nelements(z) != N || !ggml_cuda_rows_reads(cg, sig->src[0], cont) || !ggml_cuda_gdn_single_use(cg, sig) ||
            !((ggml_cuda_rows_reads(cg, out->src[0], mul) && out->src[1] == sig) || (ggml_cuda_rows_reads(cg, out->src[1], mul) && out->src[0] == sig)) ||
            !ggml_are_same_shape(out->src[0], out->src[1]) || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return 0;
    }
    ggml_cuda_gdn_rows_out_args a;
    if (z->ne[0] == 128 * H && z->ne[1] == T) {
        a.z_s = z->nb[1] / sizeof(float);
    } else if (z->ne[0] == 128 && z->ne[1] == H && z->ne[2] == T && z->nb[1] == 128 * sizeof(float)) {
        a.z_s = z->nb[2] / sizeof(float);
    } else {
        return 0;
    }
    if ((out->data != x->data && ggml_cuda_rows_overlap(out->data, N * sizeof(float), x->data, N * sizeof(float))) ||
            ggml_cuda_rows_overlap(out->data, N * sizeof(float), z->data, ((T - 1) * a.z_s + 128 * H) * sizeof(float))) {
        ggml_cuda_moe_tail_trace("GDN_OUT refused (aliasing)", out);
        return 0;
    }
    a.x      = (const float *) x->data;
    a.w      = (const float *) w->data;
    a.z      = (const float *) z->data;
    a.eps    = ggml_get_op_params_f32(rms, 0);
    a.out    = (float *) out->data;
    a.n_head = (int) H;
    a.n_tok  = (int) T;
    const bool verify = ggml_cuda_rows_verify() > 0;
    if (verify) {
        a.out = ggml_cuda_rows_expect(ctx, GGML_CUDA_ROWS_OUT, end, a.out, N, out->name);
    } else {
        const int q8_node = ctx->q8_node;
        ctx->q8_node = end;
        const ggml_cuda_q8_out q8 = ggml_cuda_q8_produce(*ctx, out);
        ctx->q8_node = q8_node;
        a.q8             = q8.y;
        a.q8_ne10        = q8.ne10;
        a.q8_ne10_padded = q8.ne10_padded;
    }
    ggml_cuda_gdn_rows_out(a, ctx->stream());
    ggml_cuda_moe_tail_trace(a.q8 != nullptr ? "GDN_OUT fused" : "GDN_OUT fused (quantized by the matmul)", out);
    ggml_cuda_fusion_trace("GDN_ROWS_OUT");
    return verify ? 0 : end - i;
}

static int ggml_cuda_try_gdn_rows(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    if (ggml_cuda_gdn_rows_mode() == 0 || ctx->curr_stream_no != 0 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx->device].cc) ||
            (ggml_cuda_rows_verify() && ggml_cuda_rows_scratch(ctx) == nullptr)) {
        return 0;
    }
    // CONV and OUT give the bits of the nodes, the matrix product of GATES is added up in another order
    switch (cg->nodes[i]->op) {
        case GGML_OP_GET_ROWS:
        case GGML_OP_CONCAT:   return ggml_cuda_fusion_skipped("GDN_ROWS_CONV") ? 0 : ggml_cuda_try_gdn_rows_conv(ctx, cg, i);
        case GGML_OP_MUL_MAT:  return ggml_cuda_fusion_skipped("GDN_ROWS_GATES") ? 0 : ggml_cuda_try_gdn_rows_gates(ctx, cg, i);
        case GGML_OP_RMS_NORM: return ggml_cuda_fusion_skipped("GDN_ROWS_OUT") ? 0 : ggml_cuda_try_gdn_rows_out(ctx, cg, i);
        default:               return 0;
    }
}
#endif // GGML_USE_HIP
