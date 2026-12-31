// R195: short prompts of NemoChonk. A batch of some hundred tokens routes to most of the 512 experts of a layer, and those that
// are not in the VRAM cache came over PCIe (R179): 2.0 of the 2.25 s of a prompt of 512 tokens. But most of these experts
// serve a few tokens only, and the CPU computes such an expert faster than the link brings it. So the missing experts
// of a layer are sorted by their tokens and taken from both ends: the link brings the most used ones into the cache, the
// CPU computes the rarest, until nothing is left. Meanwhile the card computes what it has. Both sides give the same bits
// (latent-moe.h), so who took which expert changes the time and not the result.
// GGML_CUDA_EXPERT_CPU_PROMPT=0: off; 2 (diagnostics): everything over the link.
// GGML_CUDA_EXPERT_CPU_PROMPT_THREADS (default 8, at most half of the logical processors).

#if defined(GGML_USE_HIP)

static int ggml_cuda_lmoe_prompt_mode() {
    static const int mode = ggml_cuda_expert_cpu_enabled() ? ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_PROMPT", 1) : 0;
    return mode;
}

// Batches from here on that run as a prompt although the mailbox of R185 could serve them
constexpr int GGML_CUDA_LMOE_PROMPT_MIN = 17;

// The missing experts of the current layer and the threads that compute them. One layer at a time in the process.
struct ggml_cuda_lmoe_crew {
    struct expert {
        int32_t e;
        int32_t first;  // into pairs
        int32_t n;      // tokens
    };
    struct layer {
        const uint8_t *      src[2] = {};  // expert 0 of up and down
        const int32_t *      pairs  = nullptr;
        const ggml_lmoe_x8 * x8     = nullptr;
        int                  n_used = 0;
        float                inv_limit = 0.0f, limit = 0.0f;
        float *              out = nullptr;      // rows of results
        size_t               max_rows = 0;
        int32_t *            loc = nullptr;      // [pair] row
        double               ms_link = 0.0;      // time of the link for an expert
        int                  mode    = 1;
        std::vector<expert>  miss;               // the most tokens first
    };

    // one thread, all others busy too: an expert costs the time of its bytes, then the time of its tokens
    static constexpr double MS_EXPERT = 0.7;
    static constexpr double MS_TOKEN  = 0.14;

    std::mutex               mutex;  // everything up to busy
    layer                    l;
    int                      front = 0, back = -1;
    size_t                   rows = 0;
    std::atomic<int>         busy{0};
    std::atomic<uint32_t>    turn{0};  // of layers
    std::atomic<bool>        stop{false};
    std::atomic<int>         n_asleep{0};
    std::mutex               mutex_sleep;
    std::condition_variable  cv;
    std::vector<std::thread> threads;

    static ggml_cuda_lmoe_crew & get() {
        static ggml_cuda_lmoe_crew c;
        return c;
    }

    // up to max experts from first on, fewer towards the end: a group arrives as a whole
    int take_link(int max, int & first) {
        std::lock_guard<std::mutex> lock(mutex);
        const int n = std::min(max, (back - front + 1 + 3) / 4);
        first  = front;
        front += n;
        return n;
    }

    // an expert that the link would have brought before this thread is done with it stays with the link
    int take_cpu(size_t & row) {
        std::lock_guard<std::mutex> lock(mutex);
        if (front > back || l.mode == 2) {
            return -1;
        }
        const size_t n = (size_t) l.miss[back].n;
        if (rows + n > l.max_rows || std::max(MS_EXPERT, MS_TOKEN * (double) n) > (back - front + 2) * l.ms_link) {
            return -1;
        }
        row   = rows;
        rows += n;
        busy.fetch_add(1);
        return back--;
    }

    void loop() {
        std::vector<const ggml_lmoe_x8 *> x;
        std::vector<float *>              out;
        const std::unique_ptr<ggml_lmoe_x8[]> h(new ggml_lmoe_x8[(size_t) GGML_LMOE_CPU_TOKENS * GGML_LMOE_NG_FF]);
        uint32_t seen = 0;  // the layer that has nothing left for this thread
        int64_t  last = ggml_time_us();
        for (int spin = 1; !stop; spin++) {
            const uint32_t now = turn.load();
            size_t row = 0;
            const int m = now != seen ? take_cpu(row) : -1;
            if (m >= 0) {
                // l does not change while busy > 0
                const expert & ex = l.miss[m];
                x.resize(ex.n);
                out.resize(ex.n);
                for (int i = 0; i < ex.n; i++) {
                    x[i]   = l.x8 + (size_t) (l.pairs[ex.first + i] / l.n_used) * GGML_LMOE_NG_IN;
                    out[i] = l.out + (row + i) * GGML_LMOE_N_IN;
                }
                ggml_lmoe_cpu_expert(l.src[0] + (size_t) ex.e * GGML_LMOE_EXPERT, l.src[1] + (size_t) ex.e * GGML_LMOE_EXPERT, x.data(), h.get(),
                        out.data(), ex.n, l.inv_limit, l.limit);
                for (int i = 0; i < ex.n; i++) {
                    l.loc[l.pairs[ex.first + i]] = (int32_t) (row + i);
                }
                busy.fetch_sub(1, std::memory_order_release);
                last = ggml_time_us();
                continue;
            }
            seen = now;
            ggml_cuda_feeder::relax();
            // awake from layer to layer of a prompt
            if (spin % 64 == 0 && ggml_time_us() - last > 20000) {
                n_asleep.fetch_add(1);
                {
                    std::unique_lock<std::mutex> lock(mutex_sleep);
                    cv.wait(lock, [&] { return stop || turn.load() != seen; });
                }
                n_asleep.fetch_sub(1);
                last = ggml_time_us();
            }
        }
    }

    void open(layer && next) {
        if (threads.empty()) {
            const int hw = std::max(2, (int) std::thread::hardware_concurrency());
            const int n  = std::max(1, std::min(hw, ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_PROMPT_THREADS", std::min(8, hw / 2))));
            stop = false;
            for (int i = 0; i < n; i++) {
                threads.emplace_back([this] { loop(); });
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            GGML_ASSERT(busy.load() == 0 && front > back);
            l     = std::move(next);
            front = 0;
            back  = (int) l.miss.size() - 1;
            rows  = 0;
            turn.fetch_add(1);
        }
        if (n_asleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex_sleep);
            cv.notify_all();
        }
    }

    // all experts are taken and the threads are done with theirs; returns the number of rows
    size_t close() {
        for (;;) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (front > back) {
                    break;
                }
            }
            ggml_cuda_feeder::relax();
        }
        while (busy.load(std::memory_order_acquire) != 0) {
            ggml_cuda_feeder::relax();
        }
        return rows;
    }

    void stop_threads() {
        {
            std::lock_guard<std::mutex> lock(mutex_sleep);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
    }
};

static void ggml_cuda_lmoe_crew_stop() {
    ggml_cuda_lmoe_crew::get().stop_threads();
}

// buffers of a backend context
struct ggml_cuda_lmoe_prompt {
    static constexpr int    FLY   = 2;     // groups on the link at once
    static constexpr int    RING  = ggml_cuda_lmoe_loader::RING;
    static constexpr int    REUSE = 8;     // slots that take turns once the rest of the cache is worth more
    static constexpr int    STAGE = 2;     // experts of a group that goes through the staging buffer
    static constexpr size_t ROWS  = 8192;  // results of the CPU for a layer
    static constexpr size_t SMALL = 4352;  // copies below 4 KiB take a detour
    static_assert((FLY + 1) * STAGE <= ggml_cuda_lmoe_loader::RING && (FLY + 1) < RING && GGML_LMOE_GROUP <= REUSE);

    int               n_tok = 0, n_in = 0, n_exp = 0;  // capacity
    size_t            n_state = 0;
    char *            vram  = nullptr;
    char *            host  = nullptr;
    float *           rows  = nullptr;  // pinned
    // VRAM
    ggml_lmoe_block * x     = nullptr;
    float *           w     = nullptr;
    ggml_lmoe_tile *  tiles = nullptr;
    ggml_lmoe_x8 *    x8    = nullptr;  // followed by the ids
    // pinned
    ggml_lmoe_tile *  h_tiles = nullptr;
    int32_t *         h_loc   = nullptr;
    int32_t *         h_state = nullptr;
    ggml_lmoe_x8 *    h_x8    = nullptr;
    cudaEvent_t       sent[RING] = {}, used[RING] = {}, cached = nullptr;
    double            ms_link = 0.4;
    std::shared_ptr<struct ggml_cuda_lmoe_prompt_step> open;  // R244: the layer whose sum is not launched yet

    cudaStream_t      side = nullptr;  // R244

    cudaStream_t side_stream(cudaStream_t card, cudaStream_t link) {
        if (side == nullptr) {
            side = ggml_cuda_stream_apart({ card, link });
        }
        return side;
    }

    static size_t pad(size_t n) { return GGML_PAD(n, 256); }

    void reserve(int tok, int in, int exp, size_t state_bytes) {
        if (rows == nullptr) {
            CUDA_CHECK(hipHostMalloc((void **) &rows, ROWS * GGML_LMOE_N_IN * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
            for (int i = 0; i < RING; i++) {
                CUDA_CHECK(cudaEventCreateWithFlags(&sent[i], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&cached, cudaEventDisableTiming));
        }
        if (tok <= n_tok && in <= n_in && exp <= n_exp && state_bytes <= n_state) {
            return;
        }
        release_buffers();  // the stream is idle
        n_tok = std::max(n_tok, GGML_PAD(tok, 512));
        n_in  = std::max(n_in, in / tok * n_tok);
        n_exp = std::max(n_exp, exp);
        n_state = state_bytes = std::max(n_state, state_bytes);
        const size_t b_x  = pad(sizeof(ggml_lmoe_block) * n_tok * GGML_LMOE_NB_IN);
        const size_t b_x8 = pad(sizeof(ggml_lmoe_x8) * n_tok * GGML_LMOE_NG_IN + sizeof(int32_t) * n_in);
        const size_t b_in = pad(sizeof(int32_t) * n_in);
        const size_t b_t  = pad(sizeof(ggml_lmoe_tile) * (n_in / GGML_LMOE_TILE + n_exp) + SMALL);
        CUDA_CHECK(cudaMalloc((void **) &vram, b_x + b_in + b_t + b_x8));
        x     = (ggml_lmoe_block *) vram;
        w     = (float *) (vram + b_x);
        tiles = (ggml_lmoe_tile *) (vram + b_x + b_in);
        x8    = (ggml_lmoe_x8 *) (vram + b_x + b_in + b_t);
        CUDA_CHECK(hipHostMalloc((void **) &host, b_t + b_in + pad(state_bytes) + b_x8, hipHostMallocMapped | hipHostMallocPortable));
        h_tiles = (ggml_lmoe_tile *) host;
        h_loc   = (int32_t *) (host + b_t);
        h_state = (int32_t *) (host + b_t + b_in);
        h_x8    = (ggml_lmoe_x8 *) (host + b_t + b_in + pad(state_bytes));
    }

    void release_buffers() {
        if (vram != nullptr) {
            CUDA_CHECK(cudaFree(vram));
            CUDA_CHECK(cudaFreeHost(host));
            vram = host = nullptr;
        }
    }

    ~ggml_cuda_lmoe_prompt() {
        if (side != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(side));  // its last work was waited for with the sum
        }
        release_buffers();
        if (rows != nullptr) {
            CUDA_CHECK(cudaFreeHost(rows));
            for (int i = 0; i < RING; i++) {
                CUDA_CHECK(cudaEventDestroy(sent[i]));
                CUDA_CHECK(cudaEventDestroy(used[i]));
            }
            CUDA_CHECK(cudaEventDestroy(cached));
        }
    }
};

static void ggml_cuda_lmoe_prompt_stats(int device, int n_tok, int slots, int filled, int routed, int miss, int link, size_t rows, int64_t us_wait, int64_t us_plan, int64_t us_link, int64_t us_cpu) {
    static const int every = ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_STATS", 0);
    if (every <= 0) {
        return;
    }
    static int64_t sums[GGML_CUDA_MAX_DEVICES][11] = {}, calls[GGML_CUDA_MAX_DEVICES] = {};
    int64_t * s = sums[device];
    const int64_t v[11] = { n_tok, routed, miss, link, (int64_t) rows, us_wait, us_plan, us_link, us_cpu, slots, filled };
    for (int i = 0; i < 11; i++) {
        s[i] += v[i];
    }
    if (++calls[device] % every == 0) {
        GGML_LOG_INFO("expert prompt: device %d, %d layers, %.0f tokens, %.0f slots, %.0f filled, %.0f experts each, %.0f missing, %.0f of them over the link, %.0f results from the CPU; "
                "us per layer: %.0f until the routing is known, %.0f plan, %.0f until the link is done, %.0f more for the CPU\n", device, every, (double) s[0] / every,
                (double) s[9] / every, (double) s[10] / every,
                (double) s[1] / every, (double) s[2] / every, (double) s[3] / every, (double) s[4] / every, (double) s[5] / every, (double) s[6] / every,
                (double) s[7] / every, (double) s[8] / every);
        std::fill(s, s + 11, 0);
    }
}

// The layer c with the experts of the cache w. h: scratch of GGML_LMOE_NB_FF blocks per pair, out: GGML_LMOE_N_IN floats per
// pair. The slots [hole0, hole1) are not to be used. Outside a capture, the caches settled. The constructor waits for the routing,
// launches the experts of the cache and gives the others to the link and the CPU; finish() stays until the last one is on its way
// and launches the sum.
// R244: in between the card may compute other nodes, the mixer of the layer, as long as h and out are kept. poll() feeds the link
// meanwhile. The experts that arrive are then computed on a stream of their own, next to the mixer. Behind it in one queue, they
// would hold the slots that the next ones need.
struct ggml_cuda_lmoe_prompt_step {
    using P      = ggml_cuda_lmoe_prompt;
    using expert = ggml_cuda_lmoe_crew::expert;

    const ggml_lmoe_weights                   w;
    const ggml_lmoe_call                      c;
    const std::shared_ptr<ggml_cuda_lmoe_job> job;
    ggml_lmoe_block * const                   h;
    float * const                             out;
    P &                                       p;
    ggml_cuda_lmoe_loader &                   loader;
    ggml_cuda_lmoe_crew &                     crew;
    const int                                 device;
    const cudaStream_t                        link;  // the loader has nothing to do during a prompt
    const cudaStream_t                        card;
    const cudaStream_t                        side;  // computes what arrives
    const size_t                              n_state;
    const bool                                pinned;
    const int                                 max;   // experts of a group

    int32_t *            map = nullptr, * owner = nullptr, * ref = nullptr, * use = nullptr;
    std::vector<int32_t> pairs;  // by expert; the threads read it
    std::vector<expert>  miss;   // the most tokens first
    std::vector<int>     tile0;  // [missing expert] its first tile
    std::vector<int>     slots;  // the first n_slots are for experts that come over the link
    std::vector<int>     group;  // [missing expert] its group
    int                  n_slots = 0;

    int             n_of[P::RING]   = {};  // experts of a group
    int             n_sent = 0, n_groups = 0, n_over = 0;  // experts sent; groups sent, arrived
    int64_t         t_over = 0;
    bool            more   = true;
    int             n_polls = 0;

    int     n_routed = 0, n_filled = 0;
    int64_t us_wait = 0, us_plan = 0, t_open = 0;

    ggml_cuda_lmoe_prompt_step(ggml_backend_cuda_context & ctx, P & p, const ggml_lmoe_weights & w, const ggml_lmoe_call & c,
            const std::shared_ptr<ggml_cuda_lmoe_job> & job, int hole0, int hole1, ggml_lmoe_block * h, float * out, bool early) :
        w(w), c(c), job(job), h(h), out(out), p(p), loader(ggml_cuda_lmoe_loader::get(ctx.device)), crew(ggml_cuda_lmoe_crew::get()),
        device(ctx.device), link(loader.stream), card(ctx.stream()), side(early ? p.side_stream(card, link) : card), n_state((size_t) w.n_exp + 3 * (size_t) w.cap + 4),
        pinned(job->pinned[0] && job->pinned[1]), max(pinned ? GGML_LMOE_GROUP : P::STAGE) {
        const int    n_in    = c.n_used * c.n_tok;
        const size_t b_state = std::max(n_state * sizeof(int32_t), P::SMALL);  // the lists behind it are scratch of a step

        const int64_t t0 = ggml_time_us();
        CUDA_CHECK(cudaStreamSynchronize(card));
        if (loader.lent.exchange(true)) {
            CUDA_CHECK(cudaStreamSynchronize(link));  // copies of another context of this card
        }
        p.reserve(c.n_tok, n_in, w.n_exp, b_state);
        int32_t * const ids   = (int32_t *) (p.x8 + (size_t) c.n_tok * GGML_LMOE_NG_IN);
        int32_t * const h_ids = (int32_t *) (p.h_x8 + (size_t) c.n_tok * GGML_LMOE_NG_IN);
        ggml_lmoe_prompt_prep(c, p.x, p.x8, ids, p.w, card);
        CUDA_CHECK(cudaMemcpyAsync(p.h_x8, p.x8, sizeof(ggml_lmoe_x8) * c.n_tok * GGML_LMOE_NG_IN + sizeof(int32_t) * n_in, cudaMemcpyDeviceToHost, card));
        CUDA_CHECK(cudaMemcpyAsync(p.h_state, w.meta, b_state, cudaMemcpyDeviceToHost, card));
        CUDA_CHECK(cudaStreamSynchronize(card));
        const int64_t t1 = ggml_time_us();

        // the pairs by expert; experts in the cache first, then the missing ones, the most tokens first
        map   = p.h_state;
        owner = map + w.n_exp;
        ref   = owner + w.cap;
        use   = ref + w.cap;
        std::vector<int32_t> count(w.n_exp, 0), at(w.n_exp, 0);
        pairs.resize(n_in);
        for (int i = 0; i < n_in; i++) {
            GGML_ASSERT(h_ids[i] >= 0 && h_ids[i] < w.n_exp);
            count[h_ids[i]]++;
        }
        std::vector<expert> have;
        for (int e = 0, first = 0; e < w.n_exp; e++) {
            at[e] = first;
            if (count[e] > 0) {
                const bool in = map[e] >= 0 && map[e] < w.slots;
                (in ? have : miss).push_back({ e, first, count[e] });
                first += count[e];
                if (in) {
                    ref[map[e]] = 1;
                }
            }
        }
        for (int i = 0; i < n_in; i++) {
            pairs[at[h_ids[i]]++] = i;
            p.h_loc[i] = -1;
        }
        std::stable_sort(miss.begin(), miss.end(), [](const auto & a, const auto & b) { return a.n > b.n; });
        int n_tiles = 0;
        const auto add_tiles = [&](const expert & ex, int slot) {
            for (int b = 0; b < ex.n; b += GGML_LMOE_TILE) {
                ggml_lmoe_tile & t = p.h_tiles[n_tiles++];
                t.slot = slot;
                t.n    = std::min(GGML_LMOE_TILE, ex.n - b);
                memcpy(t.pair, pairs.data() + ex.first + b, t.n * sizeof(int32_t));
            }
        };
        for (const auto & ex : have) {
            add_tiles(ex, map[ex.e]);
        }
        const int n_have = n_tiles;
        for (const auto & ex : miss) {
            tile0.push_back(n_tiles);
            add_tiles(ex, -1);
        }
        tile0.push_back(n_tiles);
        CUDA_CHECK(cudaMemcpyAsync(p.tiles, p.h_tiles, std::max(n_tiles * sizeof(ggml_lmoe_tile), P::SMALL), cudaMemcpyHostToDevice, card));
        ggml_lmoe_prompt_tiles(w, c, p.tiles, 0, n_have, {}, p.x, h, out, card);
        CUDA_CHECK(cudaEventRecord(p.cached, card));  // submits it, see ggml_cuda_submit

        // slots for the experts that come over the link: those whose own expert has the fewest tokens here, as long as the newcomer has more
        for (int s = 0; s < w.slots; s++) {
            if (s < hole0 || s >= hole1) {
                slots.push_back(s);
            }
        }
        worth.resize(w.slots);
        for (int s = 0; s < w.slots; s++) {
            worth[s] = owner[s] >= 0 ? count[owner[s]] : -1;
        }
        std::stable_sort(slots.begin(), slots.end(), [&](int a, int b) { return worth[a] < worth[b]; });
        while (n_slots < (int) slots.size() && n_slots < (int) miss.size() && (n_slots < P::REUSE || worth[slots[n_slots]] < miss[n_slots].n)) {
            n_slots++;
        }
        group.resize(miss.size());

        n_filled = (int) std::count_if(owner, owner + w.slots, [](int32_t e) { return e >= 0; });
        n_routed = (int) (have.size() + miss.size());
        std::vector<int> miss_e;
        for (const auto & ex : miss) {
            miss_e.push_back(ex.e);
        }
        ggml_cuda_lmoe_touch(*job, miss_e);
        ggml_cuda_lmoe_crew::layer l;
        l.miss      = miss;
        l.src[0]    = job->src[0];
        l.src[1]    = job->src[1];
        l.pairs     = pairs.data();
        l.x8        = p.h_x8;
        l.n_used    = c.n_used;
        l.inv_limit = c.inv_limit;
        l.limit     = c.limit;
        l.out       = p.rows;
        l.max_rows  = P::ROWS;
        l.loc       = p.h_loc;
        l.ms_link   = p.ms_link;
        l.mode      = ggml_cuda_lmoe_prompt_mode();
        crew.open(std::move(l));
        t_open  = ggml_time_us();
        us_wait = t1 - t0;
        us_plan = t_open - t1;
    }

    // the link has less to do than it can
    void poll() {
        while (arrived()) {
        }
        while (more && n_groups - n_over < P::FLY) {
            send();
        }
        if (++n_polls % 8 == 0) {
            ggml_cuda_submit(card);  // the nodes launched so far. The runtime would keep them until the sum
        }
    }

    void finish() {
        ggml_cuda_submit(card);
        while (more) {
            if (n_groups - n_over < P::FLY) {
                send();
            } else if (!arrived()) {
                ggml_cuda_feeder::relax();
            }
        }
        const int64_t t3   = ggml_time_us();
        const size_t  rows = crew.close();
        const int64_t t4   = ggml_time_us();
        if (side != card && n_groups > 0) {
            CUDA_CHECK(cudaStreamWaitEvent(card, p.used[(n_groups - 1) % P::RING], 0));
        }
        ggml_lmoe_prompt_sum(c, p.h_loc, p.w, out, p.rows, card);
        ggml_lmoe_prompt_state(w.meta, p.h_state, (int) n_state, card);
        ggml_cuda_submit(card);
        ggml_cuda_lmoe_prompt_stats(device, c.n_tok, (int) slots.size(), n_filled, n_routed, (int) miss.size(), n_sent, rows, us_wait, us_plan, t3 - t_open, t4 - t3);
    }

private:
    std::vector<int> worth;  // [slot] tokens of the expert it held

    // the next experts into their slots, and their tokens behind them
    void send() {
        int m = 0;
        const int n = crew.take_link(max, m);
        if (n == 0) {
            more = false;
            return;
        }
        GGML_ASSERT(m == n_sent);
        const char * const from[2] = { (const char *) job->src[0], (const char *) job->src[1] };
        const int       r = n_groups % P::RING;
        ggml_lmoe_group g = {};
        g.n = n;
        bool behind_cached = false;
        for (int k = 0; k < n; k++, n_sent++) {
            const auto & ex = miss[n_sent];
            int s;
            if (n_sent < n_slots) {
                s = slots[n_sent];
                behind_cached = behind_cached || worth[s] > 0;
            } else {
                s = slots[n_slots - P::REUSE + (n_sent - n_slots) % P::REUSE];
                CUDA_CHECK(cudaStreamWaitEvent(link, p.used[group[n_sent - P::REUSE] % P::RING], 0));
            }
            group[n_sent] = n_groups;
            g.src[k]  = ex.e;
            g.slot[k] = s;
            g.end[k]  = tile0[n_sent + 1] - tile0[m];
            if (!pinned) {
                g.src[k] = n_sent % ggml_cuda_lmoe_loader::RING;
                char * d = loader.stage + (size_t) g.src[k] * ggml_cuda_lmoe_loader::REC;
                memcpy(d, from[0] + (size_t) ex.e * GGML_LMOE_EXPERT, GGML_LMOE_EXPERT);
                memcpy(d + GGML_LMOE_EXPERT, from[1] + (size_t) ex.e * GGML_LMOE_EXPERT, GGML_LMOE_EXPERT);
            }
            if (owner[s] >= 0) {
                map[owner[s]] = -1;
            }
            owner[s]  = ex.e;
            map[ex.e] = s;
            ref[s]    = 1;
            use[s]    = 0;
        }
        if (behind_cached) {
            CUDA_CHECK(cudaStreamWaitEvent(link, p.cached, 0));
        }
        ggml_lmoe_prompt_copy(g, pinned ? from[0] : loader.stage, pinned ? from[1] : loader.stage + GGML_LMOE_EXPERT,
                pinned ? GGML_LMOE_EXPERT : ggml_cuda_lmoe_loader::REC, job->up->w, job->down->w, job->up->stride, job->down->stride, link);
        CUDA_CHECK(cudaEventRecord(p.sent[r], link));
        CUDA_CHECK(cudaStreamWaitEvent(side, p.sent[r], 0));
        ggml_lmoe_prompt_tiles(w, c, p.tiles, tile0[m], tile0[n_sent] - tile0[m], g, p.x, h, out, side);
        CUDA_CHECK(cudaEventRecord(p.used[r], side));
        n_of[r] = n;
        n_groups++;
    }

    // the oldest group under way is in its slots
    bool arrived() {
        if (n_over == n_groups) {
            return false;
        }
        const int r = n_over % P::RING;
        const cudaError_t err = hipEventQuery(p.sent[r]);
        if (err == hipErrorNotReady) {
            return false;
        }
        CUDA_CHECK(err);
        const int64_t now = ggml_time_us();
        if (n_over > 0) {
            p.ms_link += 0.1 * ((now - t_over) * 1e-3 / n_of[r] - p.ms_link);
        }
        t_over = now;
        n_over++;
        return true;
    }
};

// sum_at: the node that reads the sum, -1 = the sum is launched now
static void ggml_cuda_lmoe_prompt_run(ggml_backend_cuda_context & ctx, const ggml_lmoe_weights & w, const ggml_lmoe_call & c,
        const std::shared_ptr<ggml_cuda_lmoe_job> & job, int hole0, int hole1, ggml_lmoe_block * h, float * out, int sum_at) {
    ggml_cuda_lmoe * f = ggml_cuda_lmoe_get(ctx);
    if (!f->prompt) {
        f->prompt = std::make_shared<ggml_cuda_lmoe_prompt>();
    }
    ggml_cuda_lmoe_prompt & p = *f->prompt;
    GGML_ASSERT(!p.open);
    p.open = std::make_shared<ggml_cuda_lmoe_prompt_step>(ctx, p, w, c, job, hole0, hole1, h, out, sum_at >= 0);
    if (sum_at >= 0) {
        f->sum_at     = sum_at;
        f->sum_prompt = true;
        p.open->poll();
    } else {
        ggml_cuda_lmoe_prompt_go(*f, true);
    }
}

static void ggml_cuda_lmoe_prompt_go(ggml_cuda_lmoe & f, bool finish) {
    ggml_cuda_lmoe_prompt & p = *f.prompt;
    if (!finish) {
        p.open->poll();
        return;
    }
    p.open->finish();
    p.open.reset();
}

#endif
