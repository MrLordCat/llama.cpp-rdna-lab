// R215: attention over groups of KV cells for drafts, see kv-groups.h. Off until llama_context asks for it before a small batch
// (ggml_backend_kv_groups_begin); then the flash attention nodes of the next graph that read one of the given layers run here,
// without the copy of the whole KV over the link. Every other graph runs as before.
// GGML_CUDA_KV_GROUPS_TAU (default 0.0002): the threshold, see ggml_kvg_call::tau.
// GGML_CUDA_KV_GROUPS_THREADS (default 7). GGML_CUDA_KV_GROUPS_STATS=N: a line every N batches.

#if defined(GGML_USE_HIP)

#include "kv-groups.cuh"

static bool ggml_cuda_tensor_is_host_direct(const ggml_tensor * t);  // runtime_graph.inc

struct ggml_cuda_kvg {  // of a backend context
    std::vector<const char *> k, v;  // cell 0 of each layer, in RAM
    int                  cap_blocks = 0;
    int                  n_blocks   = 0;  // built and in VRAM
    int                  use_blocks = 0;  // of the next graph
    int                  ring_first = 0;  // the ring holds the cells [ring_first, ring_end)
    int                  ring_end   = 0;
    bool                 active     = false;
    uint64_t             epoch      = 0;  // of the constants in a captured graph
    char *               vram       = nullptr;
    size_t               vram_size  = 0;
    ggml_kvg_block *     blocks     = nullptr;  // [layer][block]
    char *               ring       = nullptr;  // [layer][K, V][cell][KV head][dim]
    ggml_kvg_scratch     s;
    ggml_kvg_box *       box        = nullptr;
    ggml_kvg_block *     stage      = nullptr;  // pinned, [layer]
    ggml_kvg_cpu *       cpu        = nullptr;
    int64_t              n_batches  = 0;

    static constexpr size_t RING_BYTES = (size_t) GGML_KVG_RING * GGML_KVG_ROW;

    char * ring_at(int layer, int w) const { return ring + ((size_t) layer * 2 + w) * RING_BYTES; }
};

static bool ggml_cuda_kvg_shape_ok(const ggml_tensor * k, const ggml_tensor * v) {
    return k != nullptr && v != nullptr && k->type == GGML_TYPE_F8_E4M3 && v->type == GGML_TYPE_F8_E4M3 && k->ne[0] == GGML_KVG_ROW && v->ne[0] == GGML_KVG_ROW &&
           k->ne[2] == 1 && v->ne[2] == 1 && k->nb[1] == (size_t) GGML_KVG_ROW && v->nb[1] == (size_t) GGML_KVG_ROW &&
           ggml_cuda_tensor_is_host_direct(k) && ggml_cuda_tensor_is_host_direct(v);
}

// the stream is idle
static void ggml_cuda_kvg_free(ggml_backend_cuda_context * ctx) {
    ggml_cuda_kvg * g = ctx->kvg;
    if (g == nullptr) {
        return;
    }
    if (g->cpu != nullptr) {
        ggml_kvg_cpu_free(g->cpu);
    }
    if (g->vram != nullptr) {
        CUDA_CHECK(cudaFree(g->vram));
    }
    if (g->box != nullptr) {
        CUDA_CHECK(cudaFreeHost(g->box));
    }
    if (g->stage != nullptr) {
        CUDA_CHECK(cudaFreeHost(g->stage));
    }
    delete g;
    ctx->kvg = nullptr;
}

static ggml_cuda_kvg * ggml_cuda_kvg_new(ggml_backend_cuda_context & ctx, int n_layers, ggml_tensor * const * k, ggml_tensor * const * v) {
    auto g = std::make_unique<ggml_cuda_kvg>();
    for (int l = 0; l < n_layers; l++) {
        g->k.push_back((const char *) k[l]->data);
        g->v.push_back((const char *) v[l]->data);
    }
    g->cap_blocks = (int) (k[0]->ne[1] / GGML_KVG_BLOCK);
    const size_t b_blocks = sizeof(ggml_kvg_block) * n_layers * g->cap_blocks;
    const size_t b_ring   = ggml_cuda_kvg::RING_BYTES * 2 * n_layers;
    g->vram_size = b_blocks + b_ring + ggml_kvg_scratch::bytes(g->cap_blocks);
    if (cudaMalloc((void **) &g->vram, g->vram_size) != cudaSuccess) {
        (void) hipGetLastError();
        GGML_LOG_WARN("%s: no %.0f MiB of VRAM for groups of KV cells\n", __func__, g->vram_size / 1048576.0);
        return nullptr;
    }
    const unsigned flags = hipHostMallocMapped | hipHostMallocPortable;
    CUDA_CHECK(hipHostMalloc((void **) &g->box, sizeof(ggml_kvg_box), flags | hipHostMallocCoherent));
    CUDA_CHECK(hipHostMalloc((void **) &g->stage, sizeof(ggml_kvg_block) * n_layers, flags));
    memset((void *) g->box, 0, sizeof(ggml_kvg_box));
    g->blocks = (ggml_kvg_block *) g->vram;
    g->ring   = g->vram + b_blocks;
    g->s.assign(g->ring + b_ring, g->box, g->cap_blocks);
    const uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpy(g->s.ticket, &zero, sizeof(zero), cudaMemcpyHostToDevice));

    const char * e = getenv("GGML_CUDA_KV_GROUPS_THREADS");
    const int hw = std::max(2, (int) std::thread::hardware_concurrency());
    g->cpu = ggml_kvg_cpu_new(n_layers, g->cap_blocks, g->box, e ? std::max(1, atoi(e)) : std::max(1, std::min(7, hw / 2 - 1)));
    if (g->cpu == nullptr) {
        ctx.kvg = g.release();
        ggml_cuda_kvg_free(&ctx);
        return nullptr;
    }
    GGML_LOG_INFO("%s: groups of KV cells for drafts: %d layers, %.0f MiB of VRAM (%.0f groups, %.0f newest cells), up to %.0f MiB of RAM\n", __func__, n_layers,
            g->vram_size / 1048576.0, b_blocks / 1048576.0, b_ring / 1048576.0, 2.0 * GGML_KVG_ROW * GGML_KVG_BLOCK * n_layers * g->cap_blocks / 1048576.0);
    return g.release();
}

static void ggml_cuda_kvg_stats(ggml_cuda_kvg & g) {
    static const int every = [] {
        const char * v = getenv("GGML_CUDA_KV_GROUPS_STATS");
        return v ? atoi(v) : 0;
    }();
    if (every > 0 && ++g.n_batches % every == 0) {
        const ggml_kvg_cpu_stats s = ggml_kvg_cpu_stats_get(g.cpu);
        const double n = (double) std::max<int64_t>(1, s.n);
        GGML_LOG_INFO("kv groups: %d batches, %d blocks: the processor %.2f ms per batch, %.0f exact cells per layer and KV head\n", every, g.use_blocks,
                s.us / 1000 / every, s.cells / n / GGML_KVG_H);
    }
}

// Before a batch of n_tok tokens in the cells [n_past, n_past + n_tok), all cells before it used and visible. k, v: the KV of
// the layers. known: cells below this have not been written since the last call, other than by graphs that ran on groups.
// true: the next graph takes its attention from groups. n_tok 0: no more groups until the next call.
static bool ggml_backend_cuda_kv_groups_begin(ggml_backend_t backend, int n_layers, ggml_tensor * const * k, ggml_tensor * const * v, int n_past, int n_tok, int known) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_kvg * g = ctx.kvg;
    const int want = std::max(0, (n_past - GGML_KVG_NEAR) / GGML_KVG_BLOCK);
    if (n_tok <= 0 || n_tok > GGML_KVG_T || n_layers <= 0 || want == 0) {
        if (g != nullptr) {
            // the ring and the groups of cells that were written meanwhile are of no use later
            g->active   = false;
            g->n_blocks = std::min(g->n_blocks, known / GGML_KVG_BLOCK);
            g->ring_end = std::min(g->ring_end, known);
        }
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    if (g == nullptr) {
        for (int l = 0; l < n_layers; l++) {
            if (!ggml_cuda_kvg_shape_ok(k[l], v[l])) {
                return false;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        g = ctx.kvg = ggml_cuda_kvg_new(ctx, n_layers, k, v);
        if (g == nullptr) {
            return false;
        }
        known = 0;
    }
    GGML_ASSERT((int) g->k.size() == n_layers && g->k[0] == (const char *) k[0]->data);
    if (((volatile ggml_kvg_box *) g->box)->late != 0) {
        GGML_ABORT("ggml_cuda: device %d waited more than 1 s for KV cells computed on the CPU", ctx.device);
    }

    g->n_blocks = std::min(g->n_blocks, known / GGML_KVG_BLOCK);
    g->ring_end = std::min(g->ring_end, known);
    const int first = want * GGML_KVG_BLOCK;
    if (g->ring_first > first || g->ring_end < first) {
        g->ring_first = g->ring_end = first;
    }
    g->ring_first = first;
    GGML_ASSERT(n_past + n_tok - first <= GGML_KVG_RING);

    if (g->n_blocks < want || g->ring_end < n_past) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));  // the cells are in RAM, and nothing reads what is replaced
        const int64_t t0 = ggml_time_us();
        const int     b0 = g->n_blocks;
        for (; g->n_blocks < want; g->n_blocks++) {
            if (!ggml_kvg_cpu_build(g->cpu, g->n_blocks, (const uint8_t * const *) g->k.data(), (const uint8_t * const *) g->v.data(), g->stage)) {
                GGML_LOG_WARN("%s: no RAM for the cells of the groups\n", __func__);
                g->active = false;
                return false;
            }
            for (int l = 0; l < n_layers; l++) {
                CUDA_CHECK(cudaMemcpyAsync(g->blocks + (size_t) l * g->cap_blocks + g->n_blocks, g->stage + l, sizeof(ggml_kvg_block), cudaMemcpyHostToDevice, ctx.stream()));
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        }
        const int64_t t1 = ggml_time_us();
        for (int c = g->ring_end; c < n_past;) {
            const int r = c % GGML_KVG_RING;
            const int n = std::min(n_past - c, GGML_KVG_RING - r);
            for (int l = 0; l < n_layers; l++) {
                for (int w = 0; w < 2; w++) {
                    CUDA_CHECK(cudaMemcpyAsync(g->ring_at(l, w) + (size_t) r * GGML_KVG_ROW, (w ? g->v : g->k)[l] + (size_t) c * GGML_KVG_ROW, (size_t) n * GGML_KVG_ROW,
                            cudaMemcpyHostToDevice, ctx.stream()));
                }
            }
            c += n;
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (want > b0 || n_past - g->ring_end > 64) {
            GGML_LOG_DEBUG("%s: %d blocks of %d cells in %.2f s, %d newest cells in %.1f ms\n", __func__, want - b0, GGML_KVG_BLOCK, (t1 - t0) / 1e6, n_past - g->ring_end,
                    (ggml_time_us() - t1) / 1000.0);
        }
    }
    g->ring_end = n_past + n_tok;  // the graph brings its own cells
    if (g->use_blocks != want) {
        g->use_blocks = want;
        g->epoch++;
    }
    g->active = true;
    ggml_cuda_kvg_stats(*g);
    ggml_kvg_cpu_wake(g->cpu);
    return true;
}

// the layer whose KV the node reads, or -1
static int ggml_cuda_kvg_layer(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_cuda_kvg * g = ctx.kvg;
    if (g == nullptr || !g->active || node->op != GGML_OP_FLASH_ATTN_EXT) {
        return -1;
    }
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * m = node->src[3];
    if (q->type != GGML_TYPE_F32 || q->ne[0] != GGML_KVG_D || q->ne[1] > GGML_KVG_T || q->ne[2] != GGML_KVG_QH || q->ne[3] != 1 || m == nullptr || m->type != GGML_TYPE_I32 ||
            k->type != GGML_TYPE_F8_E4M3 || v->type != GGML_TYPE_F8_E4M3 || k->ne[2] != GGML_KVG_H || k->nb[1] != (size_t) GGML_KVG_ROW || k->nb[2] != (size_t) GGML_KVG_D ||
            node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return -1;
    }
    for (size_t l = 0; l < g->k.size(); l++) {
        if (g->k[l] == (const char *) k->data && g->v[l] == (const char *) v->data) {
            return (int) l;
        }
    }
    return -1;
}

// runs the node; false: it is not one of ours
static bool ggml_cuda_kvg_attention(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    const int l = ggml_cuda_kvg_layer(ctx, node);
    if (l < 0) {
        return false;
    }
    static const float tau = [] {
        const char * v = getenv("GGML_CUDA_KV_GROUPS_TAU");
        return v ? (float) atof(v) : 0.0002f;
    }();
    const ggml_cuda_kvg & g = *ctx.kvg;
    const ggml_tensor *   q = node->src[0];
    ggml_kvg_call c;
    c.n_tok    = (int) q->ne[1];
    c.q        = (const char *) q->data;
    c.q_nb1    = q->nb[1];
    c.q_nb2    = q->nb[2];
    c.scale    = ggml_get_op_params_f32(node, 0);
    c.range    = (const int32_t *) node->src[3]->data;
    c.k        = g.k[l];
    c.v        = g.v[l];
    c.ring_k   = g.ring_at(l, 0);
    c.ring_v   = g.ring_at(l, 1);
    c.blocks   = g.blocks + (size_t) l * g.cap_blocks;
    c.layer    = l;
    c.n_blocks = g.use_blocks;
    c.tau      = tau;
    c.dst      = (float *) node->data;
    ggml_kvg_launch(g.s, c, ctx.stream());
    return true;
}

// what a captured graph has to be captured with again: 0 without groups
static uint64_t ggml_cuda_kvg_epoch(const ggml_backend_cuda_context & ctx) {
    return ctx.kvg != nullptr && ctx.kvg->active ? ctx.kvg->epoch : 0;
}

#endif
