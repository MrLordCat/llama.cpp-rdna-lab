// R198: one pool of cached experts for all layers. The arena used to give every layer the same number of slots of its own, and
// a plan kept some layers in VRAM whole, cold experts included. How many experts a text keeps using differs from layer to
// layer, so with the same VRAM a pool misses 40% fewer experts per token, and 55% fewer when a step checks drafts.
//
// - The layers form classes by the size of an expert (Qwen4 Q4: 32 layers of 1.75-1.81 MiB, 8 of 2.20). A slot of a class
//   holds one expert (gate, up and down) of any of its layers, and slot s starts at w + s * stride, so to the matmuls the
//   pool is a tensor with a wide stride, as the arena rows were.
// - Eviction is LRU over the whole class: every use stamps the slot, misses take slots from a list of old ones, and the
//   kernel that finds the list used up makes a new one. All of it happens on the card, so a captured graph replays it.
// - A prompt moves experts only between the slots of their own layer: its copies are planned from the maps of all layers
//   when the graph begins (R196).
// - The class at the top of the arena is the largest one. Prompt buffers come out of it, the others keep their slots.
// Experts in RAM only. NemoChonk (experts on the CPU) and the disk tier keep the rows. GGML_CUDA_EXPERT_POOL=0: off.

constexpr int GGML_CUDA_POOL_LIST   = 1024;        // slots in the list of old ones, at most
constexpr int GGML_CUDA_POOL_CAP    = 8192;        // slots of a class (they pass through LDS)
constexpr int GGML_CUDA_POOL_ABSENT = 0x7FFFFFFF;  // stamp of a slot whose memory a prompt has borrowed

// state of a class: hdr[4] = {clock, head, length of the list, lists made} owner[cap] stamp[cap] list_slot[LIST] list_stamp[LIST]
// owner = layer * n_exp + expert, stamp = clock of the last use, 0 = empty.
// state of a layer (metas + layer * pitch): map[n_exp] hdr[4] miss_e[IN] miss_s[IN] ids_out[IN], the shape the fill kernels
// know as a cache whose S is 0
static size_t ggml_cuda_expert_pool_ints(int cap) {
    return 4 + 2 * (size_t) cap + 2 * (size_t) GGML_CUDA_POOL_LIST;
}

static size_t ggml_cuda_expert_pool_pitch(int n_exp) {
    return GGML_PAD((size_t) n_exp + 4 + 3 * GGML_CUDA_EXPERT_CACHE_MAX_IN, 64);
}

// one block of 256 threads
static __global__ void ggml_cuda_expert_pool_step_kernel(int32_t * __restrict__ pool, int32_t * __restrict__ metas, const int pitch, const int layer,
        const char * __restrict__ ids, const size_t ids_nb0, const size_t ids_nb1, const int n_used, const int n_in, const int n_exp,
        const int cap, const int active) {
    __shared__ int32_t id[GGML_CUDA_EXPERT_CACHE_MAX_IN], at[GGML_CUDA_EXPERT_CACHE_MAX_IN];     // per routed expert; at < 0: miss -1 - at
    __shared__ int32_t miss[GGML_CUDA_EXPERT_CACHE_MAX_IN], take[GGML_CUDA_EXPERT_CACHE_MAX_IN];  // missing experts, their new slots
    __shared__ int32_t win_slot[256], win_was[256], win_now[256];
    __shared__ int32_t old[GGML_CUDA_POOL_CAP];
    __shared__ int32_t n_miss, got, head, length, count;
    int32_t * const meta       = metas + (size_t) layer * pitch;
    int32_t * const hdr        = meta + n_exp;
    int32_t * const miss_e     = hdr + 4;
    int32_t * const miss_s     = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    int32_t * const ids_out    = miss_s + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    int32_t * const owner      = pool + 4;
    int32_t * const stamp      = owner + cap;
    int32_t * const list_slot  = stamp + cap;
    int32_t * const list_stamp = list_slot + GGML_CUDA_POOL_LIST;
    const int self = threadIdx.x;
    const int now  = pool[0] + 1;

    for (int i = self; i < n_in; i += blockDim.x) {
        const int e = *(const int32_t *) (ids + (i / n_used) * ids_nb1 + (i % n_used) * ids_nb0);
        const int s = meta[e];
        id[i] = e;
        at[i] = s;
        if (s >= 0) {
            stamp[s] = now;
        }
    }
    __syncthreads();
    if (self == 0) {
        int n = 0;
        for (int i = 0; i < n_in; i++) {
            if (at[i] < 0) {
                int k = 0;
                while (k < n && miss[k] != id[i]) {
                    k++;
                }
                if (k == n) {
                    miss[n++] = id[i];
                }
                at[i] = -1 - k;
            }
        }
        n_miss = n;
        got    = 0;
        head   = pool[1];
        length = pool[2];
    }
    __syncthreads();
    const int need = n_miss;
    while (need > 0) {
        // the next part of the list. A slot that was used after the list was made stays; those of this very step are looked up
        // in LDS, because their stamps may still be in the cache of the other compute unit
        const int h = head, m = min(length - h, 256);
        if (self < m) {
            const int s = list_slot[h + self];
            win_slot[self] = s;
            win_was[self]  = list_stamp[h + self];
            win_now[self]  = stamp[s];
        }
        __syncthreads();
        if (self == 0) {
            int g = got, j = 0;
            for (; j < m && g < need; j++) {
                bool free = win_now[j] == win_was[j];
                for (int i = 0; i < n_in && free; i++) {
                    free = at[i] != win_slot[j];
                }
                if (free) {
                    take[g++] = win_slot[j];
                }
            }
            got  = g;
            head = h + j;
        }
        __syncthreads();
        if (got >= need) {
            break;
        }
        if (head < length) {
            continue;
        }
        // a new list: the slots with the smallest stamps. At least 4 * n_in of them, so some are free for sure
        const int want = min(max(4 * n_in, 256), GGML_CUDA_POOL_LIST);
        for (int s = self; s < active; s += blockDim.x) {
            old[s] = stamp[s];
        }
        __syncthreads();
        for (int k = self; k < got; k += blockDim.x) {
            old[take[k]] = now;  // this step has them already
        }
        __syncthreads();
        int lo = 0, hi = now - 1;  // the smallest stamp that has `want` slots up to it
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            int n = 0;
            for (int s = self; s < active; s += blockDim.x) {
                n += old[s] <= mid;
            }
            if (self == 0) {
                count = 0;
            }
            __syncthreads();
            atomicAdd(&count, n);
            __syncthreads();
            if (count >= want) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
            __syncthreads();
        }
        if (self == 0) {
            count = 0;
        }
        __syncthreads();
        for (int s = self; s < active; s += blockDim.x) {
            if (old[s] <= hi) {
                const int k = atomicAdd(&count, 1);
                if (k < GGML_CUDA_POOL_LIST) {
                    list_slot[k]  = s;
                    list_stamp[k] = old[s];
                }
            }
        }
        __threadfence();
        __syncthreads();
        __threadfence();
        if (self == 0) {
            head   = 0;
            length = min(count, GGML_CUDA_POOL_LIST);
            pool[3]++;
        }
        __syncthreads();
    }
    for (int k = self; k < need; k += blockDim.x) {
        const int s = take[k], e = miss[k], o = owner[s];
        if (o >= 0) {
            metas[(size_t) (o / n_exp) * pitch + o % n_exp] = -1;
        }
        owner[s]  = layer * n_exp + e;
        stamp[s]  = now;
        meta[e]   = s;
        miss_e[k] = e;
        miss_s[k] = s;
    }
    for (int i = self; i < n_in; i += blockDim.x) {
        ids_out[i] = at[i] >= 0 ? at[i] : take[-1 - at[i]];
    }
    if (self == 0) {
        pool[0] = now;
        if (need > 0) {
            pool[1] = head;
            pool[2] = length;
        }
        hdr[2] = need;
    }
}

// After a prompt batch: the experts it used most often move into the slots of their layer. A layer keeps as many slots as it
// has; one with fewer than `fair` (after the start) also takes empty ones. The missing ones go on the miss list.
static __global__ void ggml_cuda_expert_pool_warm_kernel(int32_t * __restrict__ pool, int32_t * __restrict__ metas, const int pitch, const int layer,
        const char * __restrict__ ids, const size_t ids_nb0, const size_t ids_nb1, const int n_used, const int n_tokens, const int n_exp,
        const int cap, const int active, const int fair) {
    __shared__ int32_t cnt[GGML_CUDA_EXPERT_CACHE_MAX_IN], at[GGML_CUDA_EXPERT_CACHE_MAX_IN], key[GGML_CUDA_EXPERT_CACHE_MAX_IN];
    __shared__ int32_t wanted[GGML_CUDA_EXPERT_CACHE_MAX_IN], room[GGML_CUDA_EXPERT_CACHE_MAX_IN];  // by rank
    __shared__ int32_t own, n_empty, n_want, n_room;
    int32_t * const meta   = metas + (size_t) layer * pitch;
    int32_t * const hdr    = meta + n_exp;
    int32_t * const miss_e = hdr + 4;
    int32_t * const miss_s = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    int32_t * const owner  = pool + 4;
    int32_t * const stamp  = owner + cap;
    const int self = threadIdx.x;
    const int now  = pool[0] + 1;
    if (self == 0) {
        own = n_empty = n_want = n_room = 0;
    }
    for (int e = self; e < n_exp; e += blockDim.x) {
        cnt[e]    = 0;
        wanted[e] = room[e] = -1;
    }
    __syncthreads();
    const int n_in = n_used * n_tokens;
    for (int i = self; i < n_in; i += blockDim.x) {
        const int e = *(const int32_t *) (ids + (size_t) (i / n_used) * ids_nb1 + (size_t) (i % n_used) * ids_nb0);
        if (e >= 0 && e < n_exp) {
            atomicAdd(&cnt[e], 1);
        }
    }
    for (int e = self; e < n_exp; e += blockDim.x) {
        const int s = meta[e];
        at[e]  = s;
        key[e] = s >= 0 ? stamp[s] : 0;
        if (s >= 0) {
            atomicAdd(&own, 1);
        }
    }
    __syncthreads();
    const int have = own;
    if (have < fair) {
        for (int s = self; s < active; s += blockDim.x) {
            if (owner[s] < 0 && stamp[s] == 0) {
                const int k = atomicAdd(&n_empty, 1);
                if (k < fair - have) {
                    room[k] = s;
                }
            }
        }
        __syncthreads();
    }
    const int fresh = have < fair ? min(n_empty, fair - have) : 0;
    const int keep  = have + fresh;
    __syncthreads();
    // the `keep` most used ones; ties: the lower id
    for (int e = self; e < n_exp; e += blockDim.x) {
        const int c = cnt[e];
        int rank = 0;
        for (int f = 0; f < n_exp; f++) {
            rank += cnt[f] > c || (cnt[f] == c && f < e);
        }
        const bool take = c > 0 && rank < keep;
        if (take && at[e] >= 0) {
            stamp[at[e]] = now;
            at[e] = -2;  // stays
        } else if (take) {
            wanted[rank] = e;
        }
    }
    __syncthreads();
    // room for them: the empty slots, then those of the layer's other experts, unused ones first, the oldest first
    for (int e = self; e < n_exp; e += blockDim.x) {
        if (at[e] < 0) {
            continue;
        }
        const int k = cnt[e] > 0 ? GGML_CUDA_POOL_ABSENT - 1 - n_in + cnt[e] : key[e];
        int rank = 0;
        for (int f = 0; f < n_exp; f++) {
            if (at[f] >= 0) {
                const int g = cnt[f] > 0 ? GGML_CUDA_POOL_ABSENT - 1 - n_in + cnt[f] : key[f];
                rank += g < k || (g == k && f < e);
            }
        }
        room[fresh + rank] = at[e];
        atomicAdd(&n_room, 1);
    }
    __syncthreads();
    if (self == 0) {
        // close the gaps between the ranks
        int n = 0;
        for (int r = 0; r < keep && r < n_exp; r++) {
            if (wanted[r] >= 0) {
                wanted[n++] = wanted[r];
            }
        }
        n_want = min(n, fresh + n_room);
    }
    __syncthreads();
    const int need = n_want;
    for (int k = self; k < need; k += blockDim.x) {
        const int s = room[k], e = wanted[k], o = owner[s];
        if (o >= 0) {
            meta[o % n_exp] = -1;  // an expert of this layer
        }
        owner[s]  = layer * n_exp + e;
        stamp[s]  = now;
        meta[e]   = s;
        miss_e[k] = e;
        miss_s[k] = s;
    }
    if (self == 0) {
        pool[0] = now;
        hdr[2]  = need;
    }
}

// slots [s0, s1) of a class go to a prompt or come back: what they held is gone, and the list is made anew
static __global__ void ggml_cuda_expert_pool_resize_kernel(int32_t * __restrict__ pool, int32_t * __restrict__ metas, const int pitch, const int n_exp,
        const int cap, const int s0, const int s1, const int grow) {
    int32_t * const owner = pool + 4;
    int32_t * const stamp = owner + cap;
    for (int s = s0 + blockIdx.x * blockDim.x + threadIdx.x; s < s1; s += gridDim.x * blockDim.x) {
        const int o = owner[s];
        if (o >= 0) {
            metas[(size_t) (o / n_exp) * pitch + o % n_exp] = -1;
        }
        owner[s] = -1;
        stamp[s] = grow ? 0 : GGML_CUDA_POOL_ABSENT;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        pool[1] = pool[2] = 0;
    }
}

// a decode step of the group of `lead`: slots for its experts, the missing ones on its miss list
static void ggml_cuda_expert_pool_step(ggml_backend_cuda_context & ctx, const ggml_cuda_expert_cache * lead, const ggml_tensor * ids) {
    const ggml_cuda_expert_arena & a = *lead->arena;
    ggml_cuda_expert_pool_step_kernel<<<1, 256, 0, ctx.stream()>>>(
        a.classes[lead->cls].state, a.metas, a.pitch, lead->layer, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) ids->ne[0],
        (int) (ids->ne[0] * ids->ne[1]), lead->n_exp, lead->slots, lead->in_use());
    CUDA_CHECK(cudaGetLastError());
}

// Prompt batch: called for one expert tensor after another, src = its copy in VRAM. The first one of a layer decides which
// experts come and go, the others follow its list
static void ggml_cuda_expert_pool_warm(ggml_backend_cuda_context & ctx, ggml_cuda_expert_cache * c, const ggml_tensor * ids, const char * src) {
    ggml_cuda_expert_arena & a = *c->arena;
    ggml_cuda_expert_cache * lead = c->lead;
    const uint32_t bit = 1u << c->member;
    if (lead->warmed == 0 || (lead->warmed & bit) != 0) {
        lead->warmed = 0;
        ggml_cuda_expert_pool_warm_kernel<<<1, 256, 0, ctx.stream()>>>(
            a.classes[lead->cls].state, a.metas, a.pitch, lead->layer, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) ids->ne[0],
            (int) ids->ne[1], lead->n_exp, lead->slots, lead->in_use(), std::min(lead->n_exp, lead->in_use() / a.classes[lead->cls].layers));
        CUDA_CHECK(cudaGetLastError());
    }
    lead->warmed |= bit;
    ggml_cuda_expert_cache_fill_kernel<<<dim3((unsigned) c->n_exp, 16), 256, 0, ctx.stream()>>>(
        lead->meta, src, c->w, c->ebytes, c->stride, c->pad, c->n_exp, 0, 0);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_expert_pool_resize(ggml_backend_cuda_context & ctx, ggml_cuda_expert_arena & a, int rows) {
    const int s0 = std::min(a.active, rows), s1 = std::max(a.active, rows);
    if (s0 < s1) {
        ggml_cuda_expert_pool_resize_kernel<<<(unsigned) std::min(16, (s1 - s0 + 255) / 256), 256, 0, ctx.stream()>>>(
            a.classes[0].state, a.metas, a.pitch, a.caches[0]->n_exp, a.classes[0].cap, s0, s1, rows > a.active);
        CUDA_CHECK(cudaGetLastError());
    }
    a.active = rows;
}

static size_t ggml_cuda_lcm(size_t a, size_t b) {
    size_t x = a, y = b;
    while (y != 0) {
        const size_t r = x % y;
        x = y;
        y = r;
    }
    return a / x * b;
}

// false = these caches keep the rows
static bool ggml_cuda_expert_pool_layout(ggml_backend_cuda_context & ctx, ggml_cuda_expert_arena & a) {
    static const bool enabled = getenv("GGML_CUDA_EXPERT_POOL") == nullptr || atoi(getenv("GGML_CUDA_EXPERT_POOL")) != 0;
    a.classes.clear();
    a.low = 0;
    for (void * p : { (void *) a.metas, (void *) a.pool_state }) {
        if (p != nullptr) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    a.metas = a.pool_state = nullptr;
    for (auto * c : a.caches) {
        if (c->pooled) {
            c->pooled = false;
            c->meta   = nullptr;
        }
    }
    if (!enabled || a.caches.empty()) {
        return false;
    }
    struct group {
        ggml_cuda_expert_cache *              lead;
        std::vector<ggml_cuda_expert_cache *> all;
        size_t bytes = 0, unit = 16;
    };
    std::vector<group> groups;
    size_t pad = 0;
    for (auto * c : a.caches) {
        pad = std::max(pad, c->pad);
    }
    for (auto * c : a.caches) {
        if (c->lead == nullptr || c->file != nullptr || c->type == GGML_TYPE_MXFP4 || c->n_exp != a.caches[0]->n_exp ||
                c->n_exp > GGML_CUDA_EXPERT_CACHE_MAX_IN) {
            return false;
        }
        auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.lead == c->lead; });
        if (it == groups.end()) {
            groups.push_back({ c->lead, {} });
            it = groups.end() - 1;
        }
        it->all.push_back(c);
        it->bytes += GGML_PAD(c->ebytes + pad, 16);
        it->unit   = ggml_cuda_lcm(it->unit, c->tsize);  // the matmuls count their strides in blocks
    }
    // classes: neighbours in size share one while that costs less than 3% of it
    std::stable_sort(groups.begin(), groups.end(), [](const group & x, const group & y) { return x.bytes < y.bytes; });
    struct cls {
        size_t bytes = 0, unit = 16, sum = 0, rec = 0;
        std::vector<group *> layers;
    };
    std::vector<cls> classes;
    for (size_t i = 0, j; i < groups.size(); i = j) {
        for (j = i; j < groups.size() && groups[j].bytes == groups[i].bytes && groups[j].unit == groups[i].unit; j++) {
        }
        const auto with = [&](cls k) {
            k.bytes = std::max(k.bytes, groups[i].bytes);
            k.unit  = ggml_cuda_lcm(k.unit, groups[i].unit);
            k.sum  += groups[i].bytes * (j - i);
            k.rec   = (k.bytes + k.unit - 1) / k.unit * k.unit;
            for (size_t g = i; g < j; g++) {
                k.layers.push_back(&groups[g]);
            }
            return k;
        };
        if (!classes.empty()) {
            const cls k = with(classes.back());
            if (k.rec * k.layers.size() <= k.sum + k.sum * 3 / 100) {
                classes.back() = k;
                continue;
            }
        }
        classes.push_back(with(cls()));
    }
    std::stable_sort(classes.begin(), classes.end(), [](const cls & x, const cls & y) { return x.sum > y.sum; });
    size_t row = 0;
    for (const auto & k : classes) {
        row += k.rec * k.layers.size();
    }
    // a decode step routes to fewer than n_exp experts of a layer, and the class needs as many slots again
    const double rows = (double) a.size / row;
    for (const auto & k : classes) {
        const double cap = rows * k.layers.size();
        if (cap > GGML_CUDA_POOL_CAP || cap < 2 * a.caches[0]->n_exp) {
            return false;
        }
    }

    a.pad   = pad;
    a.pitch = (int) ggml_cuda_expert_pool_pitch(a.caches[0]->n_exp);
    size_t off = 0, ints = 0;
    for (size_t k = classes.size(); k-- > 0; ) {
        ggml_cuda_expert_class x;
        x.rec    = classes[k].rec;
        x.layers = (int) classes[k].layers.size();
        x.cap    = (int) (k > 0 ? rows * x.layers : (double) (a.size - off) / x.rec);
        x.cap    = std::min(x.cap, GGML_CUDA_POOL_CAP);
        x.off    = off;
        x.at     = ints;
        off     += (size_t) x.cap * x.rec;
        ints    += ggml_cuda_expert_pool_ints(x.cap);
        a.classes.insert(a.classes.begin(), x);
    }
    CUDA_CHECK(cudaMalloc((void **) &a.pool_state, ints * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc((void **) &a.metas, groups.size() * a.pitch * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(a.pool_state, 0, ints * sizeof(int32_t), ctx.stream()));
    CUDA_CHECK(cudaMemsetAsync(a.metas, 0, groups.size() * a.pitch * sizeof(int32_t), ctx.stream()));
    int layer = 0;
    for (size_t k = 0; k < classes.size(); k++) {
        auto & x = a.classes[k];
        x.state = a.pool_state + x.at;
        CUDA_CHECK(cudaMemsetAsync(x.state + 4, 0xFF, (size_t) x.cap * sizeof(int32_t), ctx.stream()));
        for (const group * g : classes[k].layers) {
            int32_t * meta = a.metas + (size_t) layer * a.pitch;
            CUDA_CHECK(cudaMemsetAsync(meta, 0xFF, (size_t) g->lead->n_exp * sizeof(int32_t), ctx.stream()));
            size_t at = x.off;
            int member = 0;
            for (auto * c : g->all) {
                if (c->meta != nullptr) {
                    CUDA_CHECK(cudaFree(c->meta));
                }
                c->pooled = true;
                c->cls    = (int) k;
                c->layer  = layer;
                c->member = member++;
                c->warmed = 0;
                c->slots  = x.cap;
                c->stride = x.rec;
                c->pad    = pad;
                c->w      = a.base + at;
                c->meta   = c == g->lead ? meta : nullptr;
                at       += GGML_PAD(c->ebytes + pad, 16);
            }
            layer++;
        }
    }
    // rows of the arena = slots of the class at its top
    a.low = a.classes[0].off;
    a.row = a.classes[0].rec;
    a.cap = a.classes[0].cap;
    return true;
}
