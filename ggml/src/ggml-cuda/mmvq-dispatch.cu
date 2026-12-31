#include "mmvq.cuh"
#include "q8-reuse.cuh"
#include "quantize.cuh"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

static bool ggml_cuda_trace_mmvq_path_enabled() {
    static const bool enabled = std::getenv("GGML_TRACE_MMVQ_PATH") != nullptr;
    return enabled;
}

static size_t ggml_cuda_q3k_padded_storage_alloc_size_for_tensor(const ggml_tensor * tensor) {
    GGML_ASSERT(tensor->type == GGML_TYPE_Q3_K);
    GGML_ASSERT(tensor->ne[0] % QK_K == 0);
    GGML_ASSERT(ggml_nelements(tensor) % QK_K == 0);

    size_t size = (ggml_nelements(tensor) / QK_K) * sizeof(block_q3_K_padded);

    if (tensor->ne[0] % MATRIX_ROW_PADDING != 0) {
        const int64_t pad_elems = MATRIX_ROW_PADDING - tensor->ne[0] % MATRIX_ROW_PADDING;
        GGML_ASSERT(pad_elems % QK_K == 0);
        size += (pad_elems / QK_K) * sizeof(block_q3_K_padded);
    }

    return size;
}

static bool ggml_cuda_mmvq_q3k_padded_storage_tensor(const ggml_tensor * tensor) {
    if (!(tensor->type == GGML_TYPE_Q3_K &&
            tensor->view_src == nullptr &&
            ggml_is_contiguous(tensor) &&
            tensor->ne[0] % QK_K == 0 &&
            ggml_nelements(tensor) % QK_K == 0 &&
            tensor->buffer != nullptr)) {
        return false;
    }

    return ggml_backend_buffer_get_alloc_size(tensor->buffer, tensor) ==
        ggml_cuda_q3k_padded_storage_alloc_size_for_tensor(tensor);
}

void ggml_cuda_mmvq_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const bool q3k_padded_storage, cudaStream_t stream) {
    const bool trace_path = ggml_cuda_trace_mmvq_path_enabled();
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    if (ggml_cuda_mmvq_dispatch_qwen_hot(
            type_x, vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            nchannels_x, nchannels_y, nchannels_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
            ids_stride, q3k_padded_storage, stream)) {
        if (trace_path) {
            GGML_LOG_INFO(
                "%s: type=%d/%s route=qwen-hot ncols_x=%d nrows_x=%d ncols_dst=%d ids=%d fusion=%d\n",
                __func__,
                (int) type_x,
                ggml_type_name(type_x),
                ncols_x,
                nrows_x,
                ncols_dst,
                ids != nullptr,
                has_fusion);
        }
        return;
    }

    if (ggml_cuda_mmvq_dispatch_rest(
            type_x, vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            nchannels_x, nchannels_y, nchannels_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
            ids_stride, q3k_padded_storage, stream)) {
        if (trace_path) {
            GGML_LOG_INFO(
                "%s: type=%d/%s route=rest ncols_x=%d nrows_x=%d ncols_dst=%d ids=%d fusion=%d\n",
                __func__,
                (int) type_x,
                ggml_type_name(type_x),
                ncols_x,
                nrows_x,
                ncols_dst,
                ids != nullptr,
                has_fusion);
        }
        return;
    }

    GGML_ABORT("fatal error");
}

// R172 K8/K9: the q8_1 reuse cache (q8-reuse.cuh). Only activations (compute buffers) qualify: between two readers
// of the same activation in one evaluation nothing writes it (the allocator reuses memory only after the last
// reader), while KV and weights can change.
static bool ggml_cuda_q8_reuse_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_Q8_REUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

// GGML_CUDA_Q8_PRODUCE=0 keeps K8 and turns the producer kernels (K9) off
static bool ggml_cuda_q8_produce_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_Q8_PRODUCE");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled && ggml_cuda_q8_reuse_enabled();
}

// the tensor that computed t's data
static const ggml_tensor * ggml_cuda_q8_producer_of(const ggml_tensor * t) {
    while (t->src[0] != nullptr && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                                    t->op == GGML_OP_TRANSPOSE)) {
        t = t->src[0];
    }
    return t;
}

static void ggml_cuda_q8_set_key(ggml_backend_cuda_context::q8_reuse_entry & e, const ggml_tensor * t) {
    const ggml_tensor * p = ggml_cuda_q8_producer_of(t);
    e.prod   = p;
    e.offs   = (size_t) ((const char *) t->data - (const char *) p->data);
    e.contig = ggml_is_contiguous(t);
    memcpy(e.ne, t->ne, sizeof(e.ne));
    memcpy(e.nb, t->nb, sizeof(e.nb));
}

// contiguous: the same element count per row and the same row count give the same q8_1 bytes
static bool ggml_cuda_q8_key_matches(const ggml_backend_cuda_context::q8_reuse_entry & e, const ggml_tensor * t) {
    const ggml_tensor * p = ggml_cuda_q8_producer_of(t);
    if (e.prod != p || e.offs != (size_t) ((const char *) t->data - (const char *) p->data) ||
            e.contig != ggml_is_contiguous(t)) {
        return false;
    }
    if (e.contig) {
        return e.ne[0] == t->ne[0] && e.ne[1]*e.ne[2]*e.ne[3] == t->ne[1]*t->ne[2]*t->ne[3];
    }
    return memcmp(e.ne, t->ne, sizeof(e.ne)) == 0 && memcmp(e.nb, t->nb, sizeof(e.nb)) == 0;
}

// the least recently used entry; all buffers are allocated together the first time, outside a graph capture
static ggml_backend_cuda_context::q8_reuse_entry * ggml_cuda_q8_victim(ggml_backend_cuda_context & ctx) {
    if (ctx.q8_reuse[0].buf == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
        if (cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        for (auto & e : ctx.q8_reuse) {
            if (cudaMalloc((void **) &e.buf, ggml_backend_cuda_context::Q8_REUSE_BYTES) != cudaSuccess) {
                (void) cudaGetLastError();
                for (auto & f : ctx.q8_reuse) {
                    if (f.buf != nullptr) {
                        CUDA_CHECK(cudaFree(f.buf));
                        f.buf = nullptr;
                    }
                }
                return nullptr;
            }
        }
    }
    ggml_backend_cuda_context::q8_reuse_entry * victim = nullptr;
    for (auto & e : ctx.q8_reuse) {
        if (victim == nullptr || e.used < victim->used) {
            victim = &e;
        }
    }
    return victim;
}

static bool ggml_cuda_q8_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    return t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
           t->data != nullptr && ctx.q8_cgraph != nullptr && ctx.q8_node >= 0 && ctx.curr_stream_no == 0;
}

char * ggml_cuda_q8_reuse_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, size_t bytes,
                                 bool & hit, bool & produced) {
    hit      = false;
    produced = false;
    if (!ggml_cuda_q8_reuse_enabled() || bytes > ggml_backend_cuda_context::Q8_REUSE_BYTES || !ggml_cuda_q8_eligible(ctx, src1)) {
        return nullptr;
    }
    bool graph_src1 = false;
    for (int k = ctx.q8_node; k < ctx.q8_cgraph->n_nodes && k < ctx.q8_node + 8; k++) {
        if (ctx.q8_cgraph->nodes[k]->src[1] == src1) {
            graph_src1 = true;
            break;
        }
    }
    if (!graph_src1) {
        return nullptr;
    }
    for (auto & e : ctx.q8_reuse) {
        if (e.buf != nullptr && e.epoch == ctx.q8_epoch && ggml_cuda_q8_key_matches(e, src1)) {
            e.used   = ++ctx.q8_tick;
            hit      = true;
            produced = e.produced;
            return e.buf;
        }
    }
    ggml_backend_cuda_context::q8_reuse_entry * victim = ggml_cuda_q8_victim(ctx);
    if (victim == nullptr) {
        return nullptr;
    }
    ggml_cuda_q8_set_key(*victim, src1);
    victim->epoch    = ctx.q8_epoch;
    victim->used     = ++ctx.q8_tick;
    victim->produced = false;
    return victim->buf;
}

ggml_cuda_q8_out ggml_cuda_q8_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * out) {
    ggml_cuda_q8_out r;
    if (!ggml_cuda_q8_produce_enabled() || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            !ggml_cuda_q8_eligible(ctx, out)) {
        return r;
    }
    // the first quantized matmul within the next nodes that reads all of out as its src1. R240: the experts of NemoChonk, about
    // 60 nodes, stand between the norm of a mixer and its matmuls
    const ggml_cgraph * cg = ctx.q8_cgraph;
    const ggml_tensor * s1 = nullptr;
    for (int k = ctx.q8_node + 1; k < cg->n_nodes && k <= ctx.q8_node + 96 && s1 == nullptr; k++) {
        const ggml_tensor * n = cg->nodes[k];
        if ((n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) || n->src[0] == nullptr || n->src[1] == nullptr) {
            continue;
        }
        const ggml_tensor * c = n->src[1];
        if (ggml_cuda_q8_producer_of(c) == out && c->data == out->data && c->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(c) && ggml_nelements(c) == ggml_nelements(out) && ggml_is_quantized(n->src[0]->type)) {
            s1 = c;
        }
    }
    if (s1 == nullptr) {
        return r;
    }
    const int64_t ne10        = s1->ne[0];
    const int64_t nrows       = ggml_nrows(s1);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  bytes       = nrows*ne10_padded*sizeof(block_q8_1)/QK8_1;
    if (ne10 % QK8_1 != 0 || nrows > MMVQ_MAX_BATCH_SIZE || bytes > ggml_backend_cuda_context::Q8_REUSE_BYTES) {
        return r;
    }
    ggml_backend_cuda_context::q8_reuse_entry * e = nullptr;
    for (auto & f : ctx.q8_reuse) {
        if (f.buf != nullptr && f.epoch == ctx.q8_epoch && ggml_cuda_q8_key_matches(f, s1)) {
            e = &f;  // out is computed again in this evaluation: overwrite
        }
    }
    if (e == nullptr) {
        e = ggml_cuda_q8_victim(ctx);
        if (e == nullptr) {
            return r;
        }
    }
    ggml_cuda_q8_set_key(*e, s1);
    e->epoch    = ctx.q8_epoch;
    e->used     = ++ctx.q8_tick;
    e->produced = true;
    r.y           = (block_q8_1 *) e->buf;
    r.ne10        = ne10;
    r.ne10_padded = ne10_padded;
    return r;
}

// GGML_CUDA_Q8_VERIFY=1 (diagnostics, graphs off): every MMVQ that reads a producer-written copy also quantizes its
// f32 src1 as before and compares the q8_1 blocks byte for byte; counts in ggml_cuda_q8_verify_counts
static unsigned int * ggml_cuda_q8_verify_counts[GGML_CUDA_MAX_DEVICES] = {};

static __global__ void ggml_cuda_q8_compare(const block_q8_1 * a, const block_q8_1 * b, const int nb_row,
        const int nb_row_padded, const int nrows, unsigned int * counts) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nb_row*nrows) {
        return;
    }
    const int ib = (i / nb_row)*nb_row_padded + i % nb_row;
    const int * pa = (const int *) (a + ib);
    const int * pb = (const int *) (b + ib);
    bool same = true;
#pragma unroll
    for (int w = 0; w < (int) (sizeof(block_q8_1)/sizeof(int)); w++) {
        same = same && pa[w] == pb[w];
    }
    atomicAdd(counts + 1, 1u);
    if (!same) {
        atomicAdd(counts, 1u);
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    ggml_cuda_pool_alloc<char> moe_side_buf(ctx.pool());
    ggml_cuda_q8_side          moe_side{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] <= MMVQ_FUSION_MAX_COLS);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        // R172 K16 epilogues
        if (fusion->epi_dst) {
            GGML_ASSERT(fusion->epi_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->epi_dst));
            GGML_ASSERT(fusion->epi_dst->ne[0] == dst->ne[0] && ggml_nrows(fusion->epi_dst) == 1);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate && !fusion->gate_bias);
            fusion_local.epi_dst = (float *) fusion->epi_dst->data;
        }
        if (fusion->moe_w) {
            GGML_ASSERT(ids && fusion->epi_dst && fusion->moe_w->type == GGML_TYPE_F32);
            fusion_local.moe_w        = (const float *) fusion->moe_w->data;
            fusion_local.moe_w_stride = (int) (fusion->moe_w->nb[1] / sizeof(float));
            if (fusion->moe_side) {
                // the kernel writes epi_dst over ids or moe_w: it reads copies made in front of it (quantize.cuh)
                const int n = (int) ids->ne[0];
                GGML_ASSERT(n > 0 && n <= 32 && ids->ne[1] == 1);
                moe_side_buf.alloc(64*sizeof(int32_t));
                moe_side.ids      = ids_d;
                moe_side.w        = fusion_local.moe_w;
                moe_side.w_stride = fusion_local.moe_w_stride;
                moe_side.n        = n;
                moe_side.ids_out  = (int32_t *) moe_side_buf.get();
                moe_side.w_out    = (float *) (moe_side_buf.get() + 32*sizeof(int32_t));
                ids_d                     = moe_side.ids_out;
                fusion_local.moe_w        = moe_side.w_out;
                fusion_local.moe_w_stride = 1;
            }
        }
        if (fusion->epi_gate) {
            GGML_ASSERT(!ids && fusion->epi_dst && fusion->epi_add);
            GGML_ASSERT(fusion->epi_gate->type == GGML_TYPE_F32 && fusion->epi_add->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->epi_add) && fusion->epi_add->ne[0] == dst->ne[0]);
            fusion_local.epi_gate = fusion->epi_gate_data != nullptr ? fusion->epi_gate_data : (const float *) fusion->epi_gate->data;
            fusion_local.epi_add  = (const float *) fusion->epi_add->data;
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool          q8_hit      = false;
    bool          q8_produced = false;
    char *        q8_reused   = ggml_cuda_q8_reuse_lookup(ctx, src1, q8_bytes, q8_hit, q8_produced);
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char * src1_q8_1_ptr = q8_reused;
    if (src1_q8_1_ptr == nullptr) {
        src1_q8_1_pool.pool = &ctx.pool();
        src1_q8_1_ptr = src1_q8_1_pool.alloc(q8_bytes);
    }
    // GGML_CUDA_Q8_REUSE_STATS=N (diagnostics; run with GGML_HIP_DISABLE_GRAPHS=1, replays skip the host): every N
    // MMVQ calls per device, log how many quantized src1 (and how many were reusable), how many reused it
    static const int q8_stats = [] {
        const char * v = getenv("GGML_CUDA_Q8_REUSE_STATS");
        return v ? atoi(v) : 0;
    }();
    if (q8_stats > 0) {
        // per graph evaluation (q8_epoch); printed when the next evaluation starts, for every N-th evaluation
        static int64_t calls[GGML_CUDA_MAX_DEVICES], hits[GGML_CUDA_MAX_DEVICES], persist[GGML_CUDA_MAX_DEVICES], ids_n[GGML_CUDA_MAX_DEVICES];
        static int64_t n1[GGML_CUDA_MAX_DEVICES], prod_n[GGML_CUDA_MAX_DEVICES];
        static uint64_t ep[GGML_CUDA_MAX_DEVICES];
        const int d = ctx.device;
        // which op produced the src1 of each quantize launch (views followed), with the weight rows and ne10
        static std::map<std::string, int> producers[GGML_CUDA_MAX_DEVICES];
        if (ep[d] != ctx.q8_epoch) {
            if (calls[d] > 0 && ep[d] % q8_stats == 0) {
                GGML_LOG_INFO("q8 stats: device %d eval %llu: %lld MMVQ calls (%lld MUL_MAT_ID, %lld single-column), %lld quantize launches (%lld into the reuse cache), %lld reused (%lld written by the producer)\n",
                        d, (unsigned long long) ep[d], (long long) calls[d], (long long) ids_n[d], (long long) n1[d],
                        (long long) (calls[d] - hits[d]), (long long) persist[d], (long long) hits[d], (long long) prod_n[d]);
                if (ggml_cuda_q8_verify_counts[d] != nullptr) {
                    unsigned int h[2] = {};
                    CUDA_CHECK(cudaMemcpyAsync(h, ggml_cuda_q8_verify_counts[d], sizeof(h), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    GGML_LOG_INFO("q8 verify: device %d: %u produced q8_1 blocks checked, %u differ from quantize_q8_1\n", d, h[1], h[0]);
                }
                for (const auto & kv : producers[d]) {
                    GGML_LOG_INFO("q8 stats: device %d   %3d x %s\n", d, kv.second, kv.first.c_str());
                }
            }
            ep[d] = ctx.q8_epoch;
            calls[d] = hits[d] = persist[d] = ids_n[d] = n1[d] = prod_n[d] = 0;
            producers[d].clear();
        }
        prod_n[d] += q8_produced;
        if (!q8_hit) {
            const ggml_tensor * p = src1;
            while (p->view_src != nullptr && (p->op == GGML_OP_VIEW || p->op == GGML_OP_RESHAPE || p->op == GGML_OP_PERMUTE ||
                                              p->op == GGML_OP_TRANSPOSE)) {
                p = p->src[0] != nullptr ? p->src[0] : p->view_src;
            }
            char key[160];
            snprintf(key, sizeof(key), "%-14s ne10 %5lld  %s rows %6lld  (%s)", ggml_op_desc(p), (long long) ne10,
                     ids ? "MUL_MAT_ID" : "MUL_MAT   ", (long long) ne01, p->name);
            // drop the layer suffix so layers fold together
            std::string k(key);
            const size_t dash = k.rfind('-');
            if (dash != std::string::npos && k.back() == ')') {
                k = k.substr(0, dash) + ")";
            }
            producers[d][k]++;
        }
        calls[d]++;
        hits[d]    += q8_hit;
        persist[d] += q8_reused != nullptr && !q8_hit;
        ids_n[d]   += ids != nullptr;
        n1[d]      += (ids ? ne12 : ne11) == 1;
    }
    if (!q8_hit) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (moe_side.n > 0) {
            quantize_row_q8_1_side_cuda(src1_d, src1_q8_1_ptr, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, moe_side, stream);
        } else {
            quantize_row_q8_1_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
    } else if (moe_side.n > 0) {
        quantize_q8_1_side_copy_cuda(moe_side, stream);
    }
    static const bool q8_verify = [] {
        const char * v = getenv("GGML_CUDA_Q8_VERIFY");
        return v != nullptr && atoi(v) != 0;
    }();
    if (q8_verify && q8_produced) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        if (cap == cudaStreamCaptureStatusNone) {
            unsigned int *& counts = ggml_cuda_q8_verify_counts[ctx.device];
            if (counts == nullptr) {
                CUDA_CHECK(cudaMalloc((void **) &counts, 2 * sizeof(unsigned int)));
                CUDA_CHECK(cudaMemsetAsync(counts, 0, 2 * sizeof(unsigned int), stream));
            }
            ggml_cuda_pool_alloc<char> ref(ctx.pool(), q8_bytes);
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            quantize_row_q8_1_cuda(src1_d, nullptr, ref.get(), src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
            const int nb_row = (int) (ne10 / QK8_1);
            const int nrows  = (int) (ne11*ne12*ne13);
            const int n      = nb_row*nrows;
            ggml_cuda_q8_compare<<<(n + 255) / 256, 256, 0, stream>>>((const block_q8_1 *) ref.get(),
                    (const block_q8_1 *) src1_q8_1_ptr, nb_row, (int) (ne10_padded / QK8_1), nrows, counts);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;
    const bool q3k_padded_storage = ggml_cuda_mmvq_q3k_padded_storage_tensor(src0);
    if (q3k_padded_storage && fusion && fusion->gate) {
        GGML_ASSERT(ggml_cuda_mmvq_q3k_padded_storage_tensor(fusion->gate));
    }

    ggml_cuda_mmvq_switch_type(
        src0->data, src0->type, src1_q8_1_ptr, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, q3k_padded_storage, stream);
}

void ggml_cuda_mul_mat_vec_q_set(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n, float * const * dst, const int * step) {
    GGML_ASSERT(n > 0 && n <= GGML_CUDA_MMVQ_SET_MAX);

    const ggml_tensor * src1   = nodes[0]->src[1];
    cudaStream_t        stream = ctx.stream();

    const int64_t ne10        = src1->ne[0];
    const int64_t n_tok       = src1->ne[1];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = n_tok*ne10_padded*sizeof(block_q8_1)/QK8_1;
    GGML_ASSERT(n_tok <= GGML_CUDA_MMVQ_SET_MAX_TOK && ggml_nrows(src1) == n_tok);

    bool   hit      = false;
    bool   produced = false;
    char * y        = ggml_cuda_q8_reuse_lookup(ctx, src1, q8_bytes, hit, produced);
    ggml_cuda_pool_alloc<char> y_pool;
    if (y == nullptr) {
        y_pool.pool = &ctx.pool();
        y = y_pool.alloc(q8_bytes);
    }
    if (!hit) {
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, y, nodes[0]->src[0]->type, ne10, ne10, ne10*n_tok, ne10*n_tok, ne10_padded,
            n_tok, 1, 1, stream);
    }

    ggml_cuda_mmvq_set set{};
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * node = nodes[m];
        GGML_ASSERT(node->src[1] == src1 && node->type == GGML_TYPE_F32);
        set.x   [m] = node->src[0]->data;
        set.dst [m] = dst[m];
        set.rows[m] = (int) node->src[0]->ne[1];
        set.step[m] = step[m];
        set.type[m] = node->src[0]->type;
    }
    ggml_cuda_mmvq_set_launch(set, n, y, (int) ne10, (int) n_tok, (int) (ne10_padded / QK8_1), stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    ggml_cuda_mmvq_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, false, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
