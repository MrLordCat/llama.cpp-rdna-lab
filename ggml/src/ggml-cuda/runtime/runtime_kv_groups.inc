// R215: attention over groups of KV cells for drafts, see kv-groups.h. Off until llama_context asks for it before a small batch
// (ggml_backend_kv_groups_begin); then the flash attention nodes of the next graph that read one of the given layers run here,
// without the copy of the whole KV over the link. Every other graph runs as before.
// R216: ggml_backend_kv_groups_feed has the groups made while a prompt is read. In VRAM they and the newest cells use the stage
// of the KV prefetch, which only a batch over the full KV needs; such a batch overwrites them, and the next draft brings them back.
// R228: a second backend context can draft on the groups while this one checks the draft before, see ggml_backend_cuda_kv_groups_beside.
// GGML_CUDA_KV_GROUPS_TAU (default 0.0002): the threshold, see ggml_kvg_call::tau.
// GGML_CUDA_KV_GROUPS_THREADS (default 7), GGML_CUDA_KV_GROUPS_MAKERS (default 2): threads for drafts, and for groups in the background.
// GGML_CUDA_KV_GROUPS_STATS=N: a line every N batches.
// R221: the same final cells are packed for runtime_kv_stream.inc, see kv-pack.h. GGML_CUDA_KV_PACK=N: threads for that, default 2, 0: off.

#if defined(GGML_USE_HIP)

#include "kv-groups.cuh"
#include "kv-pack.cuh"

static bool   ggml_cuda_tensor_is_host_direct(const ggml_tensor * t);                                    // runtime_graph.inc
static char * ggml_cuda_kv_stage_borrow(ggml_backend_cuda_context & ctx, size_t size, uint64_t * uses);  // runtime_graph.inc

struct ggml_cuda_kvg {  // of a backend context
    std::vector<const char *> k, v;  // cell 0 of each layer, in RAM
    int                  cap_blocks = 0;
    int                  n_vram     = 0;  // blocks in VRAM
    int                  use_blocks = 0;  // of the next graph
    int                  ring_end   = 0;  // the ring holds the cells from use_blocks * GGML_KVG_BLOCK to here
    ggml_backend_cuda_context * owner  = nullptr;  // makes the groups
    ggml_backend_cuda_context * active = nullptr;  // whose next graph runs on groups
    // R228, see ggml_backend_cuda_kv_groups_beside
    ggml_backend_cuda_context * guest  = nullptr;  // the second context that uses these groups
    ggml_backend_cuda_context * beside = nullptr;  // the same, while it drafts and the owner checks
    char *               room        = nullptr;    // VRAM for the ring of that check
    int                  room_pieces = 0;
    int                  stale       = INT_MAX;    // the owner has replaced the cells from here on, the ring still has the old ones
    bool                 fed        = false;  // the groups are made in the background
    bool                 failed     = false;  // no VRAM
    uint64_t             epoch      = 0;  // of the constants in a captured graph
    char *               vram       = nullptr;  // the KV stage
    uint64_t             vram_uses  = 0;
    size_t               vram_size  = 0;
    ggml_kvg_block *     blocks     = nullptr;  // [layer][block], in VRAM
    ggml_kvg_block *     host       = nullptr;  // the same in pinned RAM
    char *               ring       = nullptr;  // [layer][K, V][cell][KV head][dim]
    ggml_kvg_scratch     s;
    ggml_kvg_box *       box        = nullptr;
    ggml_kvg_cpu *       cpu        = nullptr;
    cudaEvent_t          mark       = nullptr;
    int                  mark_cells = 0;  // that are final when the event has happened
    int64_t              n_batches  = 0;
    ggml_kvp_store *     packed     = nullptr;  // R221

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
    if (g->owner != ctx) {
        g->beside = nullptr;
        g->guest  = nullptr;
        g->active = g->active == ctx ? nullptr : g->active;
        ctx->kvg  = nullptr;
        return;
    }
    if (g->guest != nullptr) {
        g->guest->kvg = nullptr;
    }
    if (g->packed != nullptr) {
        ggml_kvp_store_free(g->packed);
    }
    if (g->cpu != nullptr) {
        ggml_kvg_cpu_free(g->cpu);
    }
    if (g->box != nullptr) {
        CUDA_CHECK(cudaFreeHost(g->box));
    }
    if (g->host != nullptr) {
        CUDA_CHECK(cudaFreeHost(g->host));
    }
    if (g->mark != nullptr) {
        CUDA_CHECK(cudaEventDestroy(g->mark));
    }
    delete g;
    ctx->kvg = nullptr;
}

// The counters of Windows show pinned RAM and VRAM that was paged out as one number; scripts/lab reads this line to tell them apart
static void ggml_cuda_kvg_pinned(size_t size) {
    static std::atomic<size_t> sum{0};
    GGML_LOG_INFO("%s: pinned since the load: %zu MiB\n", __func__, (sum += size) >> 20);
}

// called by the threads of the store
static void * ggml_cuda_kvp_alloc(void * ctx, size_t size) {
    void * p = nullptr;
    if (hipSetDevice((int) (intptr_t) ctx) != hipSuccess || hipHostMalloc(&p, size, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
        return nullptr;
    }
    ggml_cuda_kvg_pinned(size);
    return p;
}

static void ggml_cuda_kvp_free(void * /*ctx*/, void * p) {
    CUDA_CHECK(cudaFreeHost(p));
}

static ggml_cuda_kvg * ggml_cuda_kvg_new(ggml_backend_cuda_context & ctx, int n_layers, ggml_tensor * const * k, ggml_tensor * const * v) {
    for (int l = 0; l < n_layers; l++) {
        if (!ggml_cuda_kvg_shape_ok(k[l], v[l])) {
            return nullptr;
        }
    }
    auto * g = ctx.kvg = new ggml_cuda_kvg;
    g->owner = &ctx;
    for (int l = 0; l < n_layers; l++) {
        g->k.push_back((const char *) k[l]->data);
        g->v.push_back((const char *) v[l]->data);
    }
    g->cap_blocks = (int) (k[0]->ne[1] / GGML_KVG_BLOCK);
    const size_t b_blocks = sizeof(ggml_kvg_block) * n_layers * g->cap_blocks;
    const size_t b_ring   = ggml_cuda_kvg::RING_BYTES * 2 * n_layers;
    g->vram_size = b_blocks + b_ring + ggml_kvg_scratch::bytes(g->cap_blocks);

    const unsigned flags = hipHostMallocMapped | hipHostMallocPortable;
    CUDA_CHECK(hipHostMalloc((void **) &g->box, sizeof(ggml_kvg_box), flags | hipHostMallocCoherent));
    CUDA_CHECK(hipHostMalloc((void **) &g->host, b_blocks, flags));
    ggml_cuda_kvg_pinned(sizeof(ggml_kvg_box) + b_blocks);
    CUDA_CHECK(hipEventCreateWithFlags(&g->mark, hipEventDisableTiming | hipEventReleaseToSystem));
    memset((void *) g->box, 0, sizeof(ggml_kvg_box));

    const char * e = getenv("GGML_CUDA_KV_GROUPS_THREADS");
    const char * m = getenv("GGML_CUDA_KV_GROUPS_MAKERS");
    const int hw = std::max(2, (int) std::thread::hardware_concurrency());
    g->cpu = ggml_kvg_cpu_new(n_layers, g->cap_blocks, (const uint8_t * const *) g->k.data(), (const uint8_t * const *) g->v.data(), g->host, g->box,
            e ? std::max(1, atoi(e)) : std::max(1, std::min(7, hw / 2 - 1)), m ? std::max(1, atoi(m)) : 2);
    if (g->cpu == nullptr) {
        ggml_cuda_kvg_free(&ctx);
        return nullptr;
    }
    GGML_LOG_INFO("%s: groups of KV cells for drafts: %d layers, %.0f MiB of the VRAM of the KV stage (%.0f groups, %.0f newest cells), up to %.0f MiB of RAM\n",
            __func__, n_layers, g->vram_size / 1048576.0, b_blocks / 1048576.0, b_ring / 1048576.0,
            (2.0 * GGML_KVG_ROW * GGML_KVG_BLOCK * n_layers * g->cap_blocks + b_blocks) / 1048576.0);

    static_assert(GGML_KVP_DIMS == GGML_KVG_ROW && GGML_KVP_PIECE_CELLS % GGML_KVG_BLOCK == 0, "a piece is a few whole blocks");
    const char * p         = getenv("GGML_CUDA_KV_PACK");
    const int    n_packers = p ? atoi(p) : 2;
    const int    n_pieces  = (int) (k[0]->ne[1] / GGML_KVP_PIECE_CELLS);
    if (n_packers > 0 && n_pieces > 0) {
        g->packed = ggml_kvp_store_new(n_layers, n_pieces, (const uint8_t * const *) g->k.data(), (const uint8_t * const *) g->v.data(), n_packers,
                { ggml_cuda_kvp_alloc, ggml_cuda_kvp_free, (void *) (intptr_t) ctx.device });
        GGML_LOG_INFO("%s: the KV is packed for the link, up to %.0f MiB of RAM\n", __func__, (double) GGML_KVP_PIECE_ROOM * n_layers * n_pieces / 1048576.0);
    }
    return g;
}

// the cells from known on have been written since. ctx: the one that says so
static void ggml_cuda_kvg_forget(ggml_cuda_kvg & g, int known, const ggml_backend_cuda_context & ctx) {
    ggml_kvg_cpu_drop(g.cpu, known / GGML_KVG_BLOCK);
    g.mark_cells = std::min(g.mark_cells, known);
    g.n_vram     = std::min(g.n_vram, known / GGML_KVG_BLOCK);
    if (g.beside != nullptr && g.beside != &ctx) {
        g.stale = std::min(g.stale, known);  // R228: a check is about to replace them, the draft beside it goes on with its own
    } else {
        g.ring_end = std::min(g.ring_end, known);
    }
    if (g.packed != nullptr) {
        ggml_kvp_store_drop(g.packed, known / GGML_KVP_PIECE_CELLS);
    }
}

// the cells before n are final, and everything launched before they were is done
static void ggml_cuda_kvg_final(ggml_cuda_kvg & g, int n) {
    if (g.packed != nullptr) {
        ggml_kvp_store_make(g.packed, n / GGML_KVP_PIECE_CELLS);
    }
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

// The cells [0, n_cells) of the layers are final once what this backend has launched so far is done: have their groups made in the
// background. n_cells 0: nothing new. known: cells below this have not been written since the last call of this or of begin, other than
// by graphs that ran on groups. n_need > 0: small batches up to this n_past are about to come; a short wait is allowed for that, it
// takes less than one pass over the full KV. Returns the largest n_past that a small batch can have now
static int ggml_backend_cuda_kv_groups_feed(ggml_backend_t backend, int n_layers, ggml_tensor * const * k, ggml_tensor * const * v, int n_cells, int known, int n_need) {
    if (!ggml_backend_is_cuda(backend)) {
        return 0;
    }
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_kvg * g = ctx.kvg;
    if (g == nullptr) {
        if (n_layers <= 0 || n_cells < GGML_KVG_BLOCK) {
            return 0;
        }
        ggml_cuda_set_device(ctx.device);
        g = ggml_cuda_kvg_new(ctx, n_layers, k, v);
        if (g == nullptr) {
            return 0;
        }
        known = 0;
    }
    g->fed = true;
    ggml_cuda_kvg_forget(*g, known, ctx);
    if (g->failed) {
        return 0;
    }
    if (g->mark_cells > 0 && hipEventQuery(g->mark) == hipSuccess) {
        ggml_kvg_cpu_make(g->cpu, g->mark_cells / GGML_KVG_BLOCK, false);
        ggml_cuda_kvg_final(*g, g->mark_cells);
        g->mark_cells = 0;
    }
    int made = ggml_kvg_cpu_make(g->cpu, 0, false);
    if (n_need > 0) {
        const int need = (n_need + GGML_KVG_T - GGML_KVG_RING + GGML_KVG_BLOCK - 1) / GGML_KVG_BLOCK;
        if (need > made && need * GGML_KVG_BLOCK <= n_cells) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            g->mark_cells = 0;
            ggml_cuda_kvg_final(*g, n_cells);
            const bool wait = need <= made + 2 || ggml_kvg_cpu_unknown(g->cpu, made, need) <= 2;
            made = ggml_kvg_cpu_make(g->cpu, need, wait);
            if (!wait) {
                ggml_kvg_cpu_hurry(g->cpu);
            }
        }
    }
    if (g->mark_cells == 0 && n_cells / GGML_KVG_BLOCK > made) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaEventRecord(g->mark, ctx.stream()));
        g->mark_cells = n_cells;
    }
    return made > 0 ? made * GGML_KVG_BLOCK + GGML_KVG_RING - GGML_KVG_T : 0;
}

// the cells [from, to) from RAM into the ring
static void ggml_cuda_kvg_ring_fill(ggml_backend_cuda_context & ctx, const ggml_cuda_kvg & g, int from, int to) {
    for (int c = from; c < to;) {
        const int r = c % GGML_KVG_RING;
        const int n = std::min(to - c, GGML_KVG_RING - r);
        for (size_t l = 0; l < g.k.size(); l++) {
            for (int w = 0; w < 2; w++) {
                CUDA_CHECK(cudaMemcpyAsync(g.ring_at((int) l, w) + (size_t) r * GGML_KVG_ROW, (w ? g.v : g.k)[l] + (size_t) c * GGML_KVG_ROW, (size_t) n * GGML_KVG_ROW,
                        cudaMemcpyHostToDevice, ctx.stream()));
            }
        }
        c += n;
    }
}

// Before a batch of n_tok tokens in the cells [n_past, n_past + n_tok), all cells before it used and visible. k, v: the KV of
// the layers. known: as above. true: the next graph takes its attention from groups. n_tok 0: no more groups until the next call.
static bool ggml_backend_cuda_kv_groups_begin(ggml_backend_t backend, int n_layers, ggml_tensor * const * k, ggml_tensor * const * v, int n_past, int n_tok, int known) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_kvg * g = ctx.kvg;
    // the cells behind the groups have to fit into the ring
    const int most  = std::max(0, (n_past - GGML_KVG_NEAR) / GGML_KVG_BLOCK);
    const int least = std::max(1, (n_past + n_tok - GGML_KVG_RING + GGML_KVG_BLOCK - 1) / GGML_KVG_BLOCK);
    if (n_tok <= 0 || n_tok > GGML_KVG_T || n_layers <= 0 || most == 0) {
        if (g != nullptr) {
            ggml_cuda_kvg_forget(*g, known, ctx);
            g->active = nullptr;
        }
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    if (g == nullptr) {
        g = ggml_cuda_kvg_new(ctx, n_layers, k, v);
        if (g == nullptr) {
            return false;
        }
        known = 0;
    }
    GGML_ASSERT((int) g->k.size() == n_layers && g->k[0] == (const char *) k[0]->data);
    if (((volatile ggml_kvg_box *) g->box)->late != 0) {
        GGML_ABORT("ggml_cuda: device %d waited more than 1 s for KV cells computed on the CPU", ctx.device);
    }
    ggml_cuda_kvg_forget(*g, known, ctx);
    g->active = nullptr;
    if (g->failed) {
        return false;
    }

    int use = std::min(most, ggml_kvg_cpu_make(g->cpu, 0, false));
    if (use < least && !g->fed) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));  // the cells are in RAM
        const int64_t t0 = ggml_time_us();
        use = std::min(most, ggml_kvg_cpu_make(g->cpu, most, true));
        GGML_LOG_DEBUG("%s: groups of %d blocks of %d cells, waited %.2f s\n", __func__, use, GGML_KVG_BLOCK, (ggml_time_us() - t0) / 1e6);
    }
    if (use < least) {
        return false;
    }

    // the work of this stream is in order: nothing launched before reads what is replaced here
    uint64_t uses = 0;
    char *   vram = ggml_cuda_kv_stage_borrow(ctx, g->vram_size, &uses);
    if (vram == nullptr) {
        GGML_LOG_WARN("%s: no %.0f MiB of VRAM for groups of KV cells\n", __func__, g->vram_size / 1048576.0);
        g->failed = true;
        return false;
    }
    if (vram != g->vram) {
        g->vram   = vram;
        g->blocks = (ggml_kvg_block *) vram;
        g->ring   = vram + sizeof(ggml_kvg_block) * n_layers * g->cap_blocks;
        g->s.assign(g->ring + ggml_cuda_kvg::RING_BYTES * 2 * n_layers, g->box, g->cap_blocks);
        g->vram_uses = uses + 1;
        g->epoch++;
    }
    const int first = use * GGML_KVG_BLOCK;
    if (g->vram_uses != uses) {  // a batch over the full KV has been there
        g->vram_uses = uses;
        g->n_vram    = 0;
        g->ring_end  = 0;
        CUDA_CHECK(cudaMemcpyAsync(g->s.ticket, (const void *) &g->box->post, sizeof(uint32_t), cudaMemcpyHostToDevice, ctx.stream()));
    }
    if (g->use_blocks != use) {
        if (use < g->use_blocks) {
            g->ring_end = 0;  // the ring starts earlier than before
        }
        g->use_blocks = use;
        g->epoch++;
    }
    g->ring_end = std::max(g->ring_end, first);
    GGML_ASSERT(n_past + n_tok - first <= GGML_KVG_RING);
    if (g->n_vram < use) {
        for (int l = 0; l < n_layers; l++) {
            const size_t at = (size_t) l * g->cap_blocks + g->n_vram;
            CUDA_CHECK(cudaMemcpyAsync(g->blocks + at, g->host + at, sizeof(ggml_kvg_block) * (use - g->n_vram), cudaMemcpyHostToDevice, ctx.stream()));
        }
        g->n_vram = use;
    }
    ggml_cuda_kvg_ring_fill(ctx, *g, g->ring_end, n_past);
    g->ring_end = n_past + n_tok;  // the graph brings its own cells
    g->active   = &ctx;
    ggml_cuda_kvg_stats(*g);
    ggml_kvg_cpu_wake(g->cpu);
    return true;
}

// the layer whose KV the node reads, or -1
static int ggml_cuda_kvg_layer(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_cuda_kvg * g = ctx.kvg;
    if (g == nullptr || g->active != &ctx || node->op != GGML_OP_FLASH_ATTN_EXT) {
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
    return ctx.kvg != nullptr && ctx.kvg->active == &ctx ? ctx.kvg->epoch : 0;
}

#endif
