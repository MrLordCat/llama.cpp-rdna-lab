// R220: a small batch over a KV in RAM. The prefetch of R173 has one stage for the K and V of a whole layer: the copy of the next
// layer waits until the attention of this one is done. For a prompt batch the copy hides behind the work of the card; a batch of 49
// tokens behind 257K cells, the check of a draft, waited 0.6 s for the link and 0.1 s more for attention. Here the KV comes in pieces
// of 8192 cells through a ring: the attention adds up piece by piece, and the link goes on with the next pieces meanwhile. Two streams
// send in turns, one alone leaves a gap of 0.1 ms after every copy.
// The ring lies in the stage in the place of the newest cells of runtime_kv_groups.inc. The groups stay in VRAM, and a draft behind the
// check copies the newest cells only.
// The pieces are cells that no graph writes any more (ggml_backend_kv_stream). The rest, up to 255 of them and the cells of this batch,
// is copied in line behind the writes of the layer.
// R228: when another context drafts on the groups meanwhile, the newest cells are in use too, and the ring lies in lent VRAM.
// GGML_CUDA_KV_STREAM=0: off.
// R221: a piece that kv-pack.h has packed by now takes 0.83 of the link's time. The card unpacks it behind the last slot of the ring.
// GGML_CUDA_KV_PACK_CHECK=1: for tests, the card compares every unpacked byte with the KV in RAM.

#if defined(GGML_USE_HIP)

#include "fattn-wmma-f16.cuh"
#include "kv-pack.cuh"

constexpr size_t GGML_CUDA_KV_STREAM_CELLS = 8192;                                          // of a piece
constexpr size_t GGML_CUDA_KV_STREAM_PIECE = 2 * GGML_CUDA_KV_STREAM_CELLS * GGML_KVG_ROW;  // bytes

struct ggml_cuda_kv_stream_state {
    static constexpr int MAX_SLOTS = 12;

    bool         failed  = false;
    bool         logged  = false;
    cudaStream_t link[2] = {};
    cudaEvent_t  start   = nullptr;
    cudaEvent_t  ready[MAX_SLOTS] = {};
    cudaEvent_t  freed[MAX_SLOTS] = {};
    // the graph being evaluated
    std::vector<const ggml_tensor *> layers;  // its attention nodes, in order
    size_t       cur     = 0;
    int          n_cells = 0;   // that come in pieces
    int          n_piece = 0;   // of a layer
    int          n_slots = 0;
    int          n_sent  = 0;   // pieces of all layers
    char *       ring[MAX_SLOTS + 1] = {};
    char *       plain   = nullptr;     // one piece, unpacked; nullptr: nothing comes packed
    std::vector<int> packed;            // the layer of ggml_kvp_store for each of layers
    ggml_kvp_piece   slot[MAX_SLOTS];   // what is on its way into a slot; size 0: not packed
    int64_t      n_packed = 0;          // pieces so far
    uint32_t *   n_bad    = nullptr;    // GGML_CUDA_KV_PACK_CHECK
};

static ggml_cuda_kv_stream_state ggml_cuda_kv_streams[GGML_CUDA_MAX_DEVICES];

// The cells [0, n_final) of the KV are used and visible to every token of the next graphs, and none of these graphs writes them.
// Until the next call; 0: no such cells
static void ggml_backend_cuda_kv_stream(ggml_backend_t backend, int n_final) {
    if (ggml_backend_is_cuda(backend)) {
        ((ggml_backend_cuda_context *) backend->context)->kv_final = n_final;
    }
}

static bool ggml_cuda_kv_stream_node_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * node, int n_cells) {
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const auto rows_ok = [&](const ggml_tensor * t) {
        return ggml_cuda_tensor_is_host_direct(t) && t->type == GGML_TYPE_F8_E4M3 && t->ne[0] == 256 && t->ne[1] > n_cells && t->ne[1] % 256 == 0 && t->ne[3] == 1 &&
               t->nb[2] == 256 && t->nb[1] == (size_t) t->ne[2] * 256 && t->nb[1] == (size_t) GGML_KVG_ROW;
    };
    return q->ne[1] <= 128 && rows_ok(k) && rows_ok(v) && k->ne[1] == v->ne[1] && k->ne[2] == v->ne[2] && q->ne[2] % k->ne[2] == 0 &&
           ggml_cuda_flash_attn_ext_f8_piece_ok(ctx.device, node);
}

// store: nullptr or that of the groups
static void ggml_cuda_kv_stream_send(ggml_cuda_kv_stream_state & s, ggml_kvp_store * store) {
    const int          c     = s.n_sent++;
    const int          slot  = c % s.n_slots;
    const cudaStream_t link  = s.link[c % 2];
    const int          first = c % s.n_piece * (int) GGML_CUDA_KV_STREAM_CELLS;
    const ggml_tensor * node = s.layers[c / s.n_piece];
    const size_t       row   = node->src[1]->nb[1];
    const size_t       n     = std::min<size_t>(GGML_CUDA_KV_STREAM_CELLS, s.n_cells - first) * row;
    char *             dst   = s.ring[slot];
    CUDA_CHECK(cudaStreamWaitEvent(link, c < s.n_slots ? s.start : s.freed[slot], 0));
    s.slot[slot].size = 0;
    if (store != nullptr && n == GGML_CUDA_KV_STREAM_CELLS * row && ggml_kvp_store_get(store, s.packed[c / s.n_piece], c % s.n_piece, &s.slot[slot])) {
        CUDA_CHECK(cudaMemcpyAsync(dst, s.slot[slot].data, s.slot[slot].size, cudaMemcpyHostToDevice, link));
        CUDA_CHECK(cudaEventRecord(s.ready[slot], link));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst,                                 (const char *) node->src[1]->data + first * row, n, cudaMemcpyHostToDevice, link));
    CUDA_CHECK(cudaMemcpyAsync(dst + GGML_CUDA_KV_STREAM_PIECE / 2, (const char *) node->src[2]->data + first * row, n, cudaMemcpyHostToDevice, link));
    CUDA_CHECK(cudaEventRecord(s.ready[slot], link));
}

static void ggml_cuda_kv_stream_open(ggml_backend_cuda_context & ctx) {
    ggml_cuda_kv_stream_state & s = ggml_cuda_kv_streams[ctx.device];
    if (s.start != nullptr) {
        return;
    }
    s.link[0] = ggml_cuda_stream_apart({ ctx.stream() });
    s.link[1] = ggml_cuda_stream_apart({ ctx.stream(), s.link[0] });
    CUDA_CHECK(cudaEventCreateWithFlags(&s.start, cudaEventDisableTiming));
    for (int i = 0; i < s.MAX_SLOTS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ready[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.freed[i], cudaEventDisableTiming));
    }
}

// R228: from now on `other` drafts on the groups of `backend`, while that one checks the draft before over the full KV. The two work at
// the same time then: `other` gets a queue apart, and the ring of the check goes to `room`, VRAM that nobody else uses meanwhile.
// Nothing of the two is under way. other nullptr: no longer. false: not possible, nothing has changed
static bool ggml_backend_cuda_kv_groups_beside(ggml_backend_t backend, ggml_backend_t other, void * room, size_t size) {
    if (!ggml_backend_is_cuda(backend) || (other != nullptr && !ggml_backend_is_cuda(other))) {
        return false;
    }
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_kvg * g = ctx.kvg;
    if (g == nullptr || g->owner != &ctx || g->failed || g->vram == nullptr) {
        return false;
    }
    if (other == nullptr) {
        if (g->beside != nullptr) {
            // the lent VRAM goes back to its owner, whatever works on this queue may still write there
            if (const cudaStream_t q = g->beside->stream_if_any(); q != nullptr) {
                ggml_cuda_set_device(ctx.device);
                CUDA_CHECK(cudaStreamSynchronize(q));
            }
            g->active   = g->active == g->beside ? nullptr : g->active;
            g->beside   = nullptr;
            g->ring_end = std::min(g->ring_end, g->stale);
            g->stale    = INT_MAX;
        }
        return true;
    }
    auto & guest = *(ggml_backend_cuda_context *) other->context;
    ggml_cuda_kv_stream_state & s = ggml_cuda_kv_streams[ctx.device];
    // 4 slots and the place to unpack: less, and the check waits for the link
    const int n = (int) std::min<size_t>(s.MAX_SLOTS + 1, size / GGML_CUDA_KV_STREAM_PIECE);
    if (guest.device != ctx.device || (guest.kvg != nullptr && guest.kvg != g) || (g->guest != nullptr && g->guest != &guest) || n < 5 || s.failed) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_kv_stream_open(ctx);
    if (guest.kvg == nullptr) {
        if (guest.share != nullptr) {
            return false;
        }
        if (cudaStream_t & own = guest.streams[guest.device][0]; own != nullptr) {
            guest.launcher.wait();
            CUDA_CHECK(cudaStreamSynchronize(own));
            CUDA_CHECK(cudaStreamDestroy(own));
            own = nullptr;
        }
        guest.streams[guest.device][0] = ggml_cuda_stream_apart({ ctx.stream(), s.link[0], s.link[1] });
        guest.kvg = g;
        g->guest  = &guest;
        GGML_LOG_INFO("%s: device %d: drafts beside their check, the ring of the check takes %d pieces of %.0f MiB of lent VRAM\n", __func__, ctx.device, n,
                GGML_CUDA_KV_STREAM_PIECE / 1048576.0);
    }
    g->beside      = &guest;
    g->room        = (char *) room;
    g->room_pieces = n;
    g->stale       = INT_MAX;
    return true;
}

// The last check is done and the cells before n are final. The ring still has those that the drafts wrote; it gets the final ones
static void ggml_backend_cuda_kv_groups_refresh(ggml_backend_t backend, int n) {
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_kvg * g = ctx.kvg;
    if (g != nullptr && g->beside == &ctx && g->stale < n) {
        ggml_cuda_set_device(ctx.device);
        ggml_cuda_kvg_ring_fill(ctx, *g, std::max(g->stale, g->use_blocks * GGML_KVG_BLOCK), std::min(n, g->ring_end));
        g->stale = INT_MAX;
    }
}

// finds the attention nodes of this graph and starts the first copies; called before anything of the graph is launched
static bool ggml_cuda_kv_stream_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_KV_STREAM");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_cuda_kv_stream_state & s = ggml_cuda_kv_streams[ctx.device];
    s.layers.clear();
    s.cur     = 0;
    s.n_sent  = 0;
    s.n_cells = ctx.kv_final / 256 * 256;
    if (!enabled || s.failed || s.n_cells < 2 * (int) GGML_CUDA_KV_STREAM_CELLS || ggml_cuda_host_stage_min_tokens() <= 0 ||
            ggml_cuda_expert_prefetches[ctx.device].used) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->op != GGML_OP_FLASH_ATTN_EXT || ggml_is_empty(node)) {
            continue;
        }
        if (!ggml_cuda_tensor_is_host_direct(node->src[1]) && !ggml_cuda_tensor_is_host_direct(node->src[2])) {
            continue;
        }
        if (ggml_cuda_kvg_layer(ctx, node) >= 0 || !ggml_cuda_kv_stream_node_ok(ctx, node, s.n_cells)) {
            s.layers.clear();
            return false;
        }
        s.layers.push_back(node);
    }
    if (s.layers.empty()) {
        return false;
    }

    ggml_cuda_kv_prefetch & pf = ggml_cuda_kv_prefetches[ctx.device];
    ggml_cuda_kvg * g = ctx.kvg != nullptr && !ctx.kvg->failed ? ctx.kvg : nullptr;
    const bool beside = g != nullptr && g->beside != nullptr && g->owner == &ctx;  // R228
    if (beside) {
        s.n_slots = g->room_pieces;
        for (int i = 0; i < s.n_slots; i++) {
            s.ring[i] = g->room + i * GGML_CUDA_KV_STREAM_PIECE;
        }
    } else {
        size_t at   = 0;  // the ring in the stage
        size_t size = s.MAX_SLOTS * GGML_CUDA_KV_STREAM_PIECE;
        size_t need = 6 * GGML_CUDA_KV_STREAM_PIECE;  // 6.6 ms of the link, longer than the card computes between two attention nodes
        if (g != nullptr) {
            at   = sizeof(ggml_kvg_block) * g->k.size() * g->cap_blocks;
            size = ggml_cuda_kvg::RING_BYTES * 2 * g->k.size();
            need = g->vram_size - at;
        }
        uint64_t uses;
        if (pf.size < at + need && ggml_cuda_kv_stage_borrow(ctx, at + need, &uses) == nullptr) {
            GGML_LOG_WARN("%s: device %d: no VRAM for a ring, small batches wait for whole layers of the KV\n", __func__, ctx.device);
            s.failed = true;
            s.layers.clear();
            return false;
        }
        if (g != nullptr) {
            g->ring_end = 0;
        } else {
            pf.uses++;
        }
        s.n_slots = (int) std::min({ (size_t) s.MAX_SLOTS, size / GGML_CUDA_KV_STREAM_PIECE, (pf.size - at) / GGML_CUDA_KV_STREAM_PIECE });
        for (int i = 0; i < s.n_slots; i++) {
            s.ring[i] = pf.stage + at + i * GGML_CUDA_KV_STREAM_PIECE;
        }
    }
    s.plain   = nullptr;
    s.packed.clear();
    ggml_kvp_store * store = g != nullptr && s.n_slots > 2 ? g->packed : nullptr;
    for (size_t i = 0; store != nullptr && i < s.layers.size(); i++) {
        const auto it = std::find(g->k.begin(), g->k.end(), (const char *) s.layers[i]->src[1]->data);
        if (it == g->k.end() || g->v[it - g->k.begin()] != (const char *) s.layers[i]->src[2]->data) {
            store = nullptr;
            break;
        }
        s.packed.push_back((int) (it - g->k.begin()));
    }
    if (store != nullptr) {
        s.plain = s.ring[--s.n_slots];
    }
    s.n_slots = std::min<int>(s.n_slots, s.MAX_SLOTS);
    GGML_ASSERT(s.n_slots >= 2);
    if (s.n_bad != nullptr && *(volatile uint32_t *) s.n_bad != 0) {
        GGML_ABORT("ggml_cuda: %u words of the packed KV are not those of the KV", *s.n_bad);
    }
    s.n_piece = (s.n_cells + (int) GGML_CUDA_KV_STREAM_CELLS - 1) / (int) GGML_CUDA_KV_STREAM_CELLS;

    ggml_cuda_kv_stream_open(ctx);
    if (!s.logged) {
        s.logged = true;
        GGML_LOG_INFO("%s: device %d: small batches take the KV of %zu layers in pieces of %zu cells, a ring of %d in %.0f MiB\n", __func__, ctx.device,
                s.layers.size(), GGML_CUDA_KV_STREAM_CELLS, s.n_slots, s.n_slots * GGML_CUDA_KV_STREAM_PIECE / 1048576.0);
    }

    // earlier graphs of this device may still be writing these cells, or reading the stage
    CUDA_CHECK(cudaEventRecord(s.start, ctx.stream()));
    while (s.n_sent < s.n_slots && s.n_sent < (int) s.layers.size() * s.n_piece) {
        ggml_cuda_kv_stream_send(s, store);
    }
    return true;
}

static bool ggml_cuda_kv_stream_has(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_cuda_kv_stream_state & s = ggml_cuda_kv_streams[ctx.device];
    return s.cur < s.layers.size() && s.layers[s.cur] == node;
}

static void ggml_cuda_kv_stream_check(ggml_cuda_kv_stream_state & s, const ggml_tensor * node, int piece, cudaStream_t stream) {
    if (s.n_bad == nullptr) {
        CUDA_CHECK(hipHostMalloc((void **) &s.n_bad, sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
        *s.n_bad = 0;
    }
    for (int w = 0; w < 2; w++) {
        ggml_kvp_compare(s.plain + w * GGML_CUDA_KV_STREAM_PIECE / 2, (const char *) node->src[1 + w]->data + piece * GGML_CUDA_KV_STREAM_PIECE / 2,
                GGML_CUDA_KV_STREAM_PIECE / 2, s.n_bad, stream);
    }
    if (s.n_packed % 4096 == 0) {
        GGML_LOG_INFO("%s: %lld packed pieces compared, %u words wrong\n", __func__, (long long) s.n_packed, *(volatile uint32_t *) s.n_bad);
    }
}

// runs the node; false: it is not one of ours
static bool ggml_cuda_kv_stream_attention(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    if (!ggml_cuda_kv_stream_has(ctx, node)) {
        return false;
    }
    ggml_cuda_kv_stream_state & s = ggml_cuda_kv_streams[ctx.device];
    const ggml_tensor * k      = node->src[1];
    const ggml_tensor * v      = node->src[2];
    const int           n_tok  = (int) node->src[0]->ne[1];
    const int64_t       n_rows = ggml_nrows(node);
    const size_t        n_tail = (size_t) (k->ne[1] - s.n_cells) * k->nb[1];
    static const bool   check  = getenv("GGML_CUDA_KV_PACK_CHECK") != nullptr && atoi(getenv("GGML_CUDA_KV_PACK_CHECK")) != 0;

    const int n_part = ggml_cuda_flash_attn_ext_f8_piece_parts(node);
    ggml_cuda_pool_alloc<float>   part     (ctx.pool(), n_rows * n_part * 256);
    ggml_cuda_pool_alloc<float2>  part_meta(ctx.pool(), n_rows * n_part);
    ggml_cuda_pool_alloc<float2>  sum_meta (ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ranges   (ctx.pool(), n_tok * 2);
    ggml_cuda_pool_alloc<char>    tail     (ctx.pool(), 2 * n_tail);
    const ggml_cuda_fattn_piece_scratch tmp = { part.ptr, part_meta.ptr, sum_meta.ptr };

    ggml_cuda_fattn_piece p;
    for (int i = 0; i < s.n_piece; i++) {
        const int slot = (int) (s.cur * s.n_piece + i) % s.n_slots;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), s.ready[slot], 0));
        const ggml_kvp_piece & packed = s.slot[slot];
        char * const           from   = s.ring[slot];
        if (packed.size > 0) {
            static_assert(4 * GGML_KVP_RAW == GGML_CUDA_KV_STREAM_PIECE && ggml_kvp_job::MAX == 4, "the pieces of both are the same");
            ggml_kvp_job job;
            job.n = 4;
            for (int b = 0; b < 4; b++) {
                job.in [b] = from + packed.off[b];
                job.out[b] = s.plain + b * GGML_KVP_RAW;
            }
            ggml_kvp_unpack(job, ctx.stream());
            s.n_packed++;
            if (check) {
                ggml_cuda_kv_stream_check(s, node, i, ctx.stream());
            }
        }
        p.k       = packed.size > 0 ? s.plain : from;
        p.v       = p.k + GGML_CUDA_KV_STREAM_PIECE / 2;
        p.n_cells = std::min((int) GGML_CUDA_KV_STREAM_CELLS, s.n_cells - i * (int) GGML_CUDA_KV_STREAM_CELLS);
        p.first   = i == 0;
        ggml_cuda_flash_attn_ext_f8_piece(ctx, node, p, tmp);
        CUDA_CHECK(cudaEventRecord(s.freed[slot], ctx.stream()));
        if (s.n_sent < (int) s.layers.size() * s.n_piece) {
            ggml_cuda_kv_stream_send(s, s.plain != nullptr ? ctx.kvg->packed : nullptr);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(tail.ptr,          (const char *) k->data + s.n_cells * k->nb[1], n_tail, cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(tail.ptr + n_tail, (const char *) v->data + s.n_cells * v->nb[1], n_tail, cudaMemcpyHostToDevice, ctx.stream()));
    ggml_cuda_fattn_ranges_from(ctx, (const int32_t *) node->src[3]->data, ranges.ptr, n_tok, s.n_cells);
    p.k       = tail.ptr;
    p.v       = tail.ptr + n_tail;
    p.n_cells = (int) (k->ne[1] - s.n_cells);
    p.ranges  = ranges.ptr;
    p.first   = false;
    p.last    = true;
    ggml_cuda_flash_attn_ext_f8_piece(ctx, node, p, tmp);
    s.cur++;
    return true;
}

#endif
