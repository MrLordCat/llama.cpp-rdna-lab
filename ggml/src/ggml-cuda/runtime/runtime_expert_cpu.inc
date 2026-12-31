// R185: missing experts on the CPU. A decode step used to bring every expert that was not in the VRAM cache over PCIe
// before it could compute it: 0.26 ms on the x8 card, 0.52 ms on the x4 card, for 3.2 MB of weights that turn 3 KB into
// 3 KB. Now the kernel that steps the cache posts the inputs of the missing experts to a mailbox in coherent pinned memory,
// threads that poll it compute them out of the mapped model file or out of pinned memory, and the kernel that sums the
// experts, already on the card, waits for their flag. The expert is copied into its cache slot in the background, on a
// stream of its own; until it is there, the CPU computes it. Both sides give the same bits (latent-moe.h), so the output
// does not depend on what the cache holds.
// GGML_CUDA_EXPERT_CPU=0: experts are fetched before the step computes, as before.
// GGML_CUDA_EXPERT_CPU_THREADS (default 6). GGML_CUDA_EXPERT_CPU_STATS=N: a line every N requests.
// GGML_CUDA_EXPERT_CPU_ADMIT=0: every missing expert is copied into the cache, as before R210 (ggml_lmoe_begin_kernel).

#if defined(GGML_USE_HIP)

// a layer whose experts live in a cache; the poller finds it by the pointer in the mailbox
struct ggml_cuda_lmoe_job {
    const ggml_cuda_expert_cache *   up   = nullptr;  // the lead of the group, its state is the one that is stepped
    const ggml_cuda_expert_cache *   down = nullptr;
    const uint8_t *                  src[2]    = {};  // expert 0 of up and down where the CPU reads it
    bool                             pinned[2] = {};  // the card can copy from there
    const ggml_backend_cuda_context * ctx = nullptr;  // whose stream steps the cache
    std::vector<uint32_t>            queued;          // by slot: ticket of the copy that is on its way; loader mutex
    std::vector<std::atomic<uint32_t>> want;          // by slot: ticket of the newest request
    std::vector<uint8_t>             touched;         // by expert, poller only

    // Tickets of the experts that are in their slots. The card reads a copy of the table in VRAM, which is sent when the
    // copy of an expert is known to be over: the runtime orders the copies of a stream only if they touch the same
    // allocation. A kernel instead of this copy would wait in the queue of the running graph, and a copy below 4 KiB takes
    // a detour of 0.12 ms.
    static constexpr int FILLED = 1024;
    std::vector<uint32_t>            filled;          // loader thread
    uint32_t *                       filled_dev = nullptr;
    int32_t *                        last_dev   = nullptr;  // R210: by expert, behind filled_dev; the card only

    ggml_cuda_lmoe_job(int n_exp, cudaStream_t s) : queued(n_exp, 0), want(n_exp), touched(n_exp, 0), filled(FILLED, 0), stream(s) {
        const size_t size = ((size_t) FILLED + n_exp) * sizeof(uint32_t);
        CUDA_CHECK(cudaMalloc((void **) &filled_dev, size));
        CUDA_CHECK(cudaMemsetAsync(filled_dev, 0, size, stream));
        last_dev = (int32_t *) (filled_dev + FILLED);
    }
    ~ggml_cuda_lmoe_job() { CUDA_CHECK(cudaFree(filled_dev)); }
    uint32_t * want_dev() const { return (uint32_t *) (up->hdr() + 4 + 3 * GGML_CUDA_EXPERT_CACHE_MAX_IN); }

private:
    cudaStream_t stream;
};

struct ggml_cuda_lmoe {  // of a backend context
    int               device = -1;
    ggml_lmoe_scratch s;
    uint32_t          served = 0;      // poller
    bool              busy   = false;  // a graph may be in flight (owner of the context)
    std::shared_ptr<struct ggml_cuda_lmoe_prompt> prompt;  // R195, runtime_expert_prompt.inc
    // R240: the sum that is not launched yet: the experts of the layer are, and the node sum_at is the first to read it
    ggml_lmoe_call    sum;
    bool              sum_cached = false;
    int               sum_at     = -1;     // -1: none
    bool              sum_prompt = false;  // R244: it is the one of prompt->open
};

static int ggml_cuda_expert_cpu_env(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

static bool ggml_cuda_expert_cpu_enabled() {
    static const bool on = ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU", 1) != 0 && ggml_lmoe_cpu_supported();
    return on;
}

// Whether a copy on stream s runs while a kernel occupies the stream `busy`. The runtime spreads the streams of a device
// over four hardware queues in turn, and streams that share one wait for each other: a copy queued behind a running
// graph, and a graph behind the copies.
static bool ggml_cuda_streams_apart(cudaStream_t busy, cudaStream_t s) {
    constexpr size_t N = 65536;  // small copies take another way
    int dev = 0, khz = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    uint32_t *  flag = nullptr;
    char *      vram = nullptr;
    cudaEvent_t done;
    CUDA_CHECK(hipHostMalloc((void **) &flag, 4096 + N, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
    CUDA_CHECK(cudaMalloc((void **) &vram, N));
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    memset(flag, 0, 4096 + N);
    // the first copy of a stream sets it up
    CUDA_CHECK(cudaMemcpyAsync(vram, (char *) flag + 4096, N, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaStreamSynchronize(busy));
    ggml_lmoe_hold(flag, (uint64_t) khz * 500, busy);
    (void) hipStreamQuery(busy);  // submits it
    const auto spin = [](int64_t us, const auto & ready) {
        for (const int64_t t0 = ggml_time_us(); ggml_time_us() - t0 < us;) {
            if (ready()) {
                return true;
            }
        }
        return false;
    };
    bool apart = false;
    if (spin(200000, [&] { return __atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0; })) {
        CUDA_CHECK(cudaMemcpyAsync(vram, (char *) flag + 4096, N, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaEventRecord(done, s));
        apart = spin(20000, [&] { return hipEventQuery(done) == hipSuccess; });
    }
    __atomic_store_n(flag + 16, 1u, __ATOMIC_RELEASE);
    CUDA_CHECK(cudaStreamSynchronize(busy));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventDestroy(done));
    CUDA_CHECK(cudaFree(vram));
    CUDA_CHECK(cudaFreeHost(flag));
    return apart;
}

// a stream of the current device that shares its queue with none of `others`, if there is one; outside a capture
static cudaStream_t ggml_cuda_stream_apart(const std::vector<cudaStream_t> & others) {
    std::vector<cudaStream_t> made;
    bool ok = false;
    while (!ok && made.size() < 8) {
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        made.push_back(s);
        ok = std::all_of(others.begin(), others.end(), [&](cudaStream_t o) { return ggml_cuda_streams_apart(o, s); });
    }
    if (!ok) {
        GGML_LOG_WARN("%s: every stream shares its queue with a running graph, background copies will slow it down\n", __func__);
    }
    GGML_LOG_DEBUG("%s: stream %zu of %zu\n", __func__, made.size(), made.size());
    const cudaStream_t res = made.back();
    made.pop_back();
    for (auto s : made) {
        CUDA_CHECK(cudaStreamDestroy(s));
    }
    return res;
}

// Copies experts into their cache slots, in the order of the requests. One per device.
struct ggml_cuda_lmoe_loader {
    static constexpr int    RING      = 8;    // copies in flight
    static constexpr size_t REC       = 2 * GGML_LMOE_EXPERT;
    static constexpr size_t TABLE     = ggml_cuda_lmoe_job::FILLED * sizeof(uint32_t);
    static constexpr size_t MAX_QUEUE = 256;  // the oldest go first: their slots wait until the expert is asked for again

    struct item {
        ggml_cuda_lmoe_job * job;
        int                  e, s;
        uint32_t             ticket;
    };

    int                     device = -1;
    std::mutex              mutex;
    std::condition_variable cv;       // work
    std::condition_variable cv_idle;
    std::deque<item>        queue;
    std::thread             thread;
    uint64_t                epoch  = 0;      // counts the drains
    bool                    active = false;      // copies are under way, or their tables
    bool                    draining = false;
    bool                    stop   = false;
    bool                    dirty  = false;  // main thread: a cache may have slots without their expert
    std::vector<cudaStream_t> mains;         // streams of the contexts that use the loader
    std::atomic<bool> lent{false};           // R195: a prompt has used the stream and the stage, its last copies may still run

    cudaStream_t stream     = nullptr;
    char *       stage         = nullptr;  // RING pairs of up and down, then the tables of tickets
    cudaEvent_t  done[RING]    = {};
    int64_t      n_copies      = 0;        // loader thread, as the next two
    std::deque<item> flying;               // their copies are not known to be over, the last one is copy n_copies - 1
    std::vector<ggml_cuda_lmoe_job *> landed;  // their tables have changed

    std::atomic<int64_t> n_loaded{0}, n_stale{0}, n_dropped{0};
    std::atomic<int64_t> us_wait{0}, us_read{0}, us_call{0};

    static ggml_cuda_lmoe_loader & get(int device) {
        static ggml_cuda_lmoe_loader l[GGML_CUDA_MAX_DEVICES];
        return l[device];
    }

    void start(int dev, cudaStream_t main) {
        mains.push_back(main);
        if (mains.size() > 1) {
            if (!ggml_cuda_streams_apart(main, stream)) {
                drain();
                const cudaStream_t old = stream;
                stream = ggml_cuda_stream_apart(mains);
                CUDA_CHECK(cudaStreamDestroy(old));
            }
            return;
        }
        device = dev;
        CUDA_CHECK(hipHostMalloc((void **) &stage, RING * REC + (RING + 1) * RING * TABLE, hipHostMallocMapped | hipHostMallocPortable));
        stream = ggml_cuda_stream_apart(mains);
        for (auto & e : done) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        n_copies = 0;
        stop   = false;
        thread = std::thread([this] { loop(); });
    }

    void finish(cudaStream_t main) {
        // R241: one entry only. The contexts of a model and of its MTP block share a stream; with both gone at the first call the second
        // joined a thread that had ended, and the server died on its way out
        const auto it = std::find(mains.begin(), mains.end(), main);
        if (it != mains.end()) {
            mains.erase(it);
        }
        if (!mains.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        thread.join();
        CUDA_CHECK(cudaStreamDestroy(stream));
        for (auto & e : done) {
            CUDA_CHECK(cudaEventDestroy(e));
        }
        CUDA_CHECK(cudaFreeHost(stage));
        stage = nullptr;
    }

    // finds out which copies are over; waits for the oldest one, or for all
    void collect(bool one, bool all) {
        while (!flying.empty()) {
            const cudaEvent_t e = done[(n_copies - (int64_t) flying.size()) % RING];
            if (one || all) {
                CUDA_CHECK(cudaEventSynchronize(e));
                one = false;
            } else {
                const cudaError_t err = hipEventQuery(e);
                if (err == hipErrorNotReady) {
                    break;
                }
                CUDA_CHECK(err);
            }
            const item & it = flying.front();
            it.job->filled[it.s] = it.ticket;
            if (std::find(landed.begin(), landed.end(), it.job) == landed.end()) {
                landed.push_back(it.job);
            }
            flying.pop_front();
        }
    }

    // sends the tables of the experts that have arrived; at is free again when the event recorded next is over
    void publish(int at) {
        for (size_t i = 0; i < landed.size(); i++) {
            char * d = stage + RING * REC + ((size_t) at * RING + i) * TABLE;
            memcpy(d, landed[i]->filled.data(), TABLE);
            CUDA_CHECK(cudaMemcpyAsync(landed[i]->filled_dev, d, TABLE, cudaMemcpyHostToDevice, stream));
        }
        landed.clear();
    }

    void load(const item & it) {
        const ggml_cuda_expert_cache * c[2] = { it.job->up, it.job->down };
        const int64_t t0 = ggml_time_us();
        if (lent.exchange(false)) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        collect(flying.size() >= RING, false);
        const int64_t t1 = ggml_time_us();
        const int     r  = (int) (n_copies++ % RING);
        publish(r);  // together with the copies: a submission of their own slows down the running graph
        int64_t t_read = 0;
        for (int i = 0; i < 2; i++) {
            const char * src = (const char *) it.job->src[i] + (size_t) it.e * GGML_LMOE_EXPERT;
            if (!it.job->pinned[i]) {
                char * d = stage + (size_t) r * REC + i * GGML_LMOE_EXPERT;
                const int64_t t2 = ggml_time_us();
                memcpy(d, src, GGML_LMOE_EXPERT);
                t_read += ggml_time_us() - t2;
                src = d;
            }
            CUDA_CHECK(cudaMemcpyAsync(c[i]->w + (size_t) it.s * c[i]->stride, src, GGML_LMOE_EXPERT, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(done[r], stream));
        flying.push_back(it);
        n_loaded++;
        us_wait += t1 - t0;
        us_read += t_read;
        us_call += ggml_time_us() - t1 - t_read;
    }

    void loop() {
        ggml_cuda_set_device(device);
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            const bool open = !flying.empty() || !landed.empty();
            const auto wake = [&] { return stop || draining || !queue.empty(); };
            if (!open) {
                cv.wait(lock, [&] { return stop || !queue.empty(); });
            } else if (!wake()) {
                cv.wait_for(lock, std::chrono::milliseconds(2), wake);
            }
            if (stop) {
                return;
            }
            if (queue.empty()) {  // nothing follows that could take the tables along
                lock.unlock();
                collect(false, true);
                publish(RING);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                lock.lock();
                active = false;
                cv_idle.notify_all();
                continue;
            }
            const item it = queue.front();
            queue.pop_front();
            active = true;
            lock.unlock();
            // the slot may have a new owner by now
            if (it.job->want[it.s].load(std::memory_order_relaxed) == it.ticket) {
                load(it);
            } else {
                n_stale++;
            }
            lock.lock();
            active = !flying.empty() || !landed.empty();
            if (!active) {
                cv_idle.notify_all();
            }
        }
    }

    uint64_t now() {
        std::lock_guard<std::mutex> lock(mutex);
        return epoch;
    }

    // the slots of a request the CPU has served; when is the epoch at its start
    void add(ggml_cuda_lmoe_job * job, int n, const int32_t * e, const int32_t * s, const uint32_t * ticket, uint64_t when) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (when != epoch) {
                return;  // the caches were settled in the meantime
            }
            for (int i = 0; i < n; i++) {
                if (s[i] < 0 || job->queued[s[i]] == ticket[i]) {
                    continue;
                }
                if (queue.size() >= MAX_QUEUE) {
                    queue.front().job->queued[queue.front().s] = 0;
                    queue.pop_front();
                    n_dropped++;
                }
                job->queued[s[i]] = ticket[i];
                queue.push_back({ job, e[i], s[i], ticket[i] });
            }
        }
        cv.notify_one();
    }

    // forgets the copies not yet started and waits for the others
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        epoch++;
        for (const auto & it : queue) {
            it.job->queued[it.s] = 0;
        }
        n_dropped += (int64_t) queue.size();
        queue.clear();
        draining = true;
        cv.notify_one();
        cv_idle.wait(lock, [&] { return !active; });
        draining = false;
    }
};

// The first use of experts in this process: the pages may be on the drive, and the view is not read ahead.
static void ggml_cuda_lmoe_touch(ggml_cuda_lmoe_job & job, const std::vector<int> & experts) {
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> range;
    for (const int e : experts) {
        if (job.touched[e]) {
            continue;
        }
        job.touched[e] = 1;
        for (int i = 0; i < 2; i++) {
            if (!job.pinned[i]) {
                range.push_back({ (void *) (job.src[i] + (size_t) e * GGML_LMOE_EXPERT), GGML_LMOE_EXPERT });
            }
        }
    }
    if (!range.empty()) {
        PrefetchVirtualMemory(GetCurrentProcess(), range.size(), range.data(), 0);
    }
#else
    (void) job;
    (void) experts;
#endif
}

// Computes the experts of the open request. The streams of the cards take turns, so one request at a time is enough.
struct ggml_cuda_lmoe_pool {
    static constexpr int CHUNKS = 16;  // of up and of down of an expert

    std::mutex                    mutex;    // streams, threads, the condition variables
    std::condition_variable       cv_poll;
    std::condition_variable       cv_work;
    std::vector<ggml_cuda_lmoe *> streams;
    std::vector<std::thread>      threads;
    ggml_cuda_poll_rest           poll;
    std::atomic<int>              n_asleep{0};
    std::atomic<uint32_t>         version{0};  // of streams
    std::atomic<bool>             stop{false};

    // the open request; closed (n_tasks 0) and empty (inside 0) when the poller writes it
    struct expert {
        const uint8_t *  up;
        const uint8_t *  down;
        int              first;  // into x, h, hc and out
        int              n;      // tokens
    };
    expert                                ex[GGML_LMOE_MAX_IN];
    const ggml_lmoe_block *               x[GGML_LMOE_MAX_IN];
    ggml_lmoe_block *                     h[GGML_LMOE_MAX_IN];
    const ggml_lmoe_block *               hc[GGML_LMOE_MAX_IN];
    float *                               out[GGML_LMOE_MAX_IN];
    std::vector<ggml_lmoe_block>          hidden;
    std::atomic<int>                      up_done[GGML_LMOE_MAX_IN];
    int                                   n_exp = 0;
    float                                 inv_limit = 0.0f, limit = 0.0f;
    ggml_lmoe_box *                       box = nullptr;
    uint32_t                              seq = 0;
    std::atomic<int>                      n_tasks{0};
    std::atomic<int>                      next{0};
    std::atomic<int>                      left{0};
    std::atomic<int>                      inside{0};
    int64_t                               t_done = 0;

    static ggml_cuda_lmoe_pool & get() {
        static ggml_cuda_lmoe_pool p;
        return p;
    }

    void start_threads() {
        const int hw = std::max(2, (int) std::thread::hardware_concurrency());
        const int n  = std::max(1, std::min(hw, ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_THREADS", std::min(6, hw / 2))));
        stop = false;
        hidden.resize((size_t) GGML_LMOE_MAX_IN * GGML_LMOE_NB_FF);
        threads.emplace_back([this] { poll_loop(); });
        for (int i = 1; i < n; i++) {
            threads.emplace_back([this] { work_loop(); });
        }
    }

    void stop_threads() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_poll.notify_all();
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
    }

    // Stages of CHUNKS tasks: up 0, up 1, down 0, up 2, down 1, ..., so that the threads seldom wait for the up of the
    // expert whose down comes next
    void work() {
        inside.fetch_add(1);
        const int n = n_tasks.load();
        for (int i; n > 0 && (i = next.fetch_add(1)) < n;) {
            const int  stage = i / CHUNKS;
            const int  c     = i % CHUNKS;
            const int  last  = 2 * n_exp - 1;
            const bool down  = stage == last || (stage > 0 && stage % 2 == 0);
            const int  m     = stage == last ? n_exp - 1 : down ? stage / 2 - 1 : (stage + 1) / 2;
            const expert & e = ex[m];
            if (!down) {
                constexpr int B = GGML_LMOE_NB_FF / CHUNKS;
                ggml_lmoe_cpu_up(e.up, c * B, (c + 1) * B, x + e.first, h + e.first, e.n, inv_limit, limit);
                up_done[m].fetch_add(1, std::memory_order_release);
            } else {
                while (up_done[m].load(std::memory_order_acquire) != CHUNKS) {
                    ggml_cuda_feeder::relax();
                }
                constexpr int R = GGML_LMOE_N_IN / CHUNKS;
                ggml_lmoe_cpu_down(e.down, c * R, (c + 1) * R, hc + e.first, out + e.first, e.n);
            }
            if (left.fetch_sub(1) == 1) {
                t_done = ggml_time_us();
                __atomic_store_n(&box->done, seq, __ATOMIC_RELEASE);
            }
        }
        inside.fetch_sub(1);
    }

    void serve(ggml_cuda_lmoe * f, uint32_t s) {
        const int64_t t0 = ggml_time_us();
        n_tasks = 0;
        while (inside.load() != 0) {
            ggml_cuda_feeder::relax();
        }
        f->served = s;
        ggml_lmoe_box * b = f->s.box;
        ggml_cuda_lmoe_job * job = (ggml_cuda_lmoe_job *) (uintptr_t) b->job;
        const int n_miss = b->n_miss;
        const int n_pair = b->n_pair;
        GGML_ASSERT(job != nullptr && n_miss > 0 && n_miss <= n_pair && n_pair <= GGML_LMOE_MAX_IN);
        auto & loader = ggml_cuda_lmoe_loader::get(f->device);
        const uint64_t epoch = loader.now();

        // the box belongs to the next request as soon as done is raised
        int32_t  miss_e[GGML_LMOE_MAX_IN], miss_s[GGML_LMOE_MAX_IN];
        uint32_t miss_w[GGML_LMOE_MAX_IN];
        memcpy(miss_e, b->miss_e, n_miss * sizeof(int32_t));
        memcpy(miss_s, b->miss_s, n_miss * sizeof(int32_t));
        memcpy(miss_w, b->miss_w, n_miss * sizeof(uint32_t));
        for (int m = 0; m < n_miss; m++) {
            const int e = miss_e[m];
            ex[m] = { job->src[0] + (size_t) e * GGML_LMOE_EXPERT, job->src[1] + (size_t) e * GGML_LMOE_EXPERT, 0, 0 };
            up_done[m].store(0, std::memory_order_relaxed);
            if (miss_s[m] >= 0) {
                job->want[miss_s[m]].store(miss_w[m], std::memory_order_relaxed);
            }
            if (!job->touched[e]) {
                ggml_cuda_lmoe_touch(*job, { e });
            }
        }
        for (int p = 0; p < n_pair; p++) {
            ex[b->pair_m[p]].n++;
        }
        for (int m = 1; m < n_miss; m++) {
            ex[m].first = ex[m - 1].first + ex[m - 1].n;
        }
        int at[GGML_LMOE_MAX_IN] = {};
        for (int p = 0; p < n_pair; p++) {
            const int m = b->pair_m[p];
            const int i = ex[m].first + at[m]++;
            x[i]   = b->x + (size_t) b->pair_t[p] * GGML_LMOE_NB_IN;
            h[i]   = hidden.data() + (size_t) p * GGML_LMOE_NB_FF;
            hc[i]  = h[i];
            out[i] = b->out + (size_t) p * GGML_LMOE_N_IN;
        }
        n_exp     = n_miss;
        inv_limit = b->inv_limit;
        limit     = b->limit;
        box       = b;
        seq       = s;
        left      = 2 * n_miss * CHUNKS;
        next      = 0;
        n_tasks   = 2 * n_miss * CHUNKS;
        if (n_asleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv_work.notify_all();
        }
        work();
        loader.add(job, n_miss, miss_e, miss_s, miss_w, epoch);
        stats(t0, n_miss, n_pair);
    }

    void stats(int64_t t0, int n_miss, int n_pair) {
        static const int every = ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_STATS", 0);
        if (every <= 0) {
            return;
        }
        while (__atomic_load_n(&box->done, __ATOMIC_ACQUIRE) != seq) {
            ggml_cuda_feeder::relax();
        }
        static int64_t n = 0, miss = 0, pairs = 0, us = 0;
        n++;
        miss  += n_miss;
        pairs += n_pair;
        us    += t_done - t0;
        if (n % every == 0) {
            int64_t l[6] = {};
            for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
                auto & a = ggml_cuda_lmoe_loader::get(d);
                l[0] += a.n_loaded.exchange(0);
                l[1] += a.n_stale.exchange(0);
                l[2] += a.n_dropped.exchange(0);
                l[3] += a.us_wait.exchange(0);
                l[4] += a.us_read.exchange(0);
                l[5] += a.us_call.exchange(0);
            }
            GGML_LOG_INFO("expert cpu: %d requests, %.2f experts and %.2f pairs each, %.0f us per request, %.0f per expert; "
                    "%lld copied to the cards (%lld us reading, %lld us calling, %lld us waiting each), %lld outdated, %lld dropped\n", every, (double) miss / every, (double) pairs / every,
                    (double) us / every, (double) us / miss, (long long) l[0], (long long) (l[4] / std::max<int64_t>(1, l[0])),
                    (long long) (l[5] / std::max<int64_t>(1, l[0])), (long long) (l[3] / std::max<int64_t>(1, l[0])), (long long) l[1], (long long) l[2]);
            miss = pairs = us = 0;
        }
    }

    void poll_loop() {
        std::vector<ggml_cuda_lmoe *> mine;
        uint32_t seen = 0;
        int64_t  last = ggml_time_us();
        for (int spin = 0; !stop; spin++) {
            if (seen != version.load()) {
                std::lock_guard<std::mutex> lock(mutex);
                mine = streams;
                seen = version.load();
            }
            bool any = false;
            for (auto * f : mine) {
                const uint32_t s = __atomic_load_n(&f->s.box->seq, __ATOMIC_ACQUIRE);
                if (s != f->served) {
                    serve(f, s);
                    any = true;
                }
            }
            if (any) {
                last = ggml_time_us();
                continue;
            }
            ggml_cuda_feeder::relax();
            if (spin % 64 != 0) {
                continue;
            }
            if (poll.rest(mutex, cv_poll, ggml_time_us() - last, 20000, [&] { return stop || seen != version.load(); })) {
                last = ggml_time_us();
            }
        }
    }

    void work_loop() {
        int64_t last = ggml_time_us();
        for (int spin = 0; !stop; spin++) {
            if (next.load() < n_tasks.load()) {
                work();
                last = ggml_time_us();
                continue;
            }
            ggml_cuda_feeder::relax();
            // awake through a token that misses nothing for a while: to wake up costs as much as an expert
            if (spin % 64 == 0 && ggml_time_us() - last > (poll.n_busy.load() > 0 ? 5000 : 1000)) {
                n_asleep.fetch_add(1);
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv_work.wait(lock, [&] { return stop || next.load() < n_tasks.load(); });
                }
                n_asleep.fetch_sub(1);
                last = ggml_time_us();
            }
        }
    }

    void add(ggml_cuda_lmoe * f) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            streams.push_back(f);
            version.fetch_add(1);
        }
        if (threads.empty()) {
            start_threads();
        }
        cv_poll.notify_all();
    }

    // the stream of f is idle; the threads end with the last context, not in a static destructor
    void remove(ggml_cuda_lmoe * f) {
        stop_threads();
        streams.erase(std::remove(streams.begin(), streams.end(), f), streams.end());
        version.fetch_add(1);
        if (!streams.empty()) {
            start_threads();
        }
    }
};

// a graph is about to be launched / the stream is idle
static void ggml_cuda_lmoe_busy(ggml_backend_cuda_context * ctx, bool busy) {
    ggml_cuda_lmoe * f = ctx->lmoe;
    if (f == nullptr) {
        return;
    }
    if (!busy && ((volatile ggml_lmoe_box *) f->s.box)->error != 0) {
        GGML_ABORT("ggml_cuda: device %d waited more than 1 s for experts computed on the CPU (GGML_CUDA_EXPERT_CPU=0 computes "
                   "all of them on the card)", ctx->device);
    }
    auto & p = ggml_cuda_lmoe_pool::get();
    if (busy) {
        p.poll.launched(p.mutex, p.cv_poll);
    }
    if (f->busy == busy) {
        return;
    }
    f->busy = busy;
    if (!busy) {
        p.poll.n_busy.fetch_sub(1);
    } else if (p.poll.n_busy.fetch_add(1) == 0) {
        std::lock_guard<std::mutex> lock(p.mutex);
        p.cv_poll.notify_all();
    }
}

static ggml_cuda_lmoe * ggml_cuda_lmoe_get(ggml_backend_cuda_context & ctx) {
    if (ctx.lmoe != nullptr) {
        return ctx.lmoe;
    }
    auto f = std::make_unique<ggml_cuda_lmoe>();
    f->device = ctx.device;
    ggml_lmoe_box * box  = nullptr;
    char *          vram = nullptr;
    CUDA_CHECK(hipHostMalloc((void **) &box, sizeof(ggml_lmoe_box), hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
    memset((void *) box, 0, sizeof(ggml_lmoe_box));
    CUDA_CHECK(cudaMalloc((void **) &vram, ggml_lmoe_scratch::bytes()));
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ctx.device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    f->s.assign(vram, box, (uint64_t) khz * 1000);  // 1 s, below the 2 s after which Windows resets a device
    const uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpy(f->s.seq, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    ctx.lmoe = f.release();
    ggml_cuda_lmoe_loader::get(ctx.device).start(ctx.device, ctx.stream());
    ggml_cuda_lmoe_pool::get().add(ctx.lmoe);
    ggml_cuda_lmoe_busy(&ctx, true);
    return ctx.lmoe;
}

static void ggml_cuda_lmoe_prompt_go(ggml_cuda_lmoe & f, bool finish);  // R244, runtime_expert_prompt.inc

// R240: the open sum of ctx, if node i or one before it reads it
static void ggml_cuda_lmoe_sum(ggml_backend_cuda_context & ctx, int i) {
    ggml_cuda_lmoe * f = ctx.lmoe;
    if (f == nullptr || f->sum_at < 0) {
        return;
    }
    const bool now    = i >= f->sum_at;
    const bool prompt = f->sum_prompt;
    if (now) {
        f->sum_at     = -1;
        f->sum_prompt = false;
    }
    if (prompt) {
        ggml_cuda_lmoe_prompt_go(*f, now);
    } else if (now) {
        ggml_lmoe_launch_sum(f->s, f->sum_cached, f->sum, ctx.stream());
    }
}

static bool ggml_cuda_lmoe_sum_open(const ggml_backend_cuda_context & ctx, int i) {
    return ctx.lmoe != nullptr && ctx.lmoe->sum_at >= 0 && i >= ctx.lmoe->sum_at;
}

static void ggml_cuda_lmoe_crew_stop();  // R195

// before the context goes; its stream is idle
static void ggml_cuda_lmoe_free(ggml_backend_cuda_context * ctx) {
    ggml_cuda_lmoe * f = ctx->lmoe;
    if (f == nullptr) {
        return;
    }
    ggml_cuda_lmoe_busy(ctx, false);
    ggml_cuda_lmoe_pool::get().remove(f);
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_lmoe_loader::get(ctx->device).drain();
    if (f->prompt) {
        CUDA_CHECK(cudaStreamSynchronize(ggml_cuda_lmoe_loader::get(ctx->device).stream));
        f->prompt.reset();
    }
    if (ggml_cuda_lmoe_pool::get().streams.empty()) {
        ggml_cuda_lmoe_crew_stop();
    }
    ggml_cuda_lmoe_loader::get(ctx->device).finish(ctx->stream());
    CUDA_CHECK(cudaFreeHost(f->s.box));
    CUDA_CHECK(cudaFree(f->s.base));
    delete f;
    ctx->lmoe = nullptr;
}

// Before anything but the step of this file reads or writes the caches of ctx (all: of the device): stops the copies and
// takes the slots that still wait for their expert out of the maps. Outside a capture, the caches are not in use.
static void ggml_cuda_lmoe_settle(ggml_backend_cuda_context & ctx, bool all) {
    auto & l = ggml_cuda_lmoe_loader::get(ctx.device);
    if (!l.dirty) {
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    l.drain();
    std::lock_guard<std::mutex> lock(ggml_cuda_expert_cache_mutex);
    bool others = false;
    for (const auto & c : ggml_cuda_expert_caches) {
        if (c->device != ctx.device || c->lmoe_job == nullptr || c->meta == nullptr) {
            continue;
        }
        if (!all && c->lmoe_job->ctx != &ctx) {
            others = true;
            continue;
        }
        ggml_lmoe_settle(c->meta, c->lmoe_job->want_dev(), c->lmoe_job->filled_dev, c->n_exp, c->slots, ctx.stream());
    }
    l.dirty = others;
}

// R196: the rows of the caches are about to become the memory of a prompt, or that memory rows again. The loader copies
// experts behind the last decode graph, and a graph of another context of the card (the MTP draft) may still ask for more. In 3 of
// 22 turns of NemoChonk its copies went on into the compute buffer of the next prompt.
static void ggml_cuda_lmoe_quiet(int device) {
    auto & l = ggml_cuda_lmoe_loader::get(device);
    if (l.mains.empty()) {
        return;
    }
    for (const cudaStream_t s : l.mains) {
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    l.drain();
    if (l.lent.exchange(false)) {
        CUDA_CHECK(cudaStreamSynchronize(l.stream));
    }
}

static bool ggml_cuda_lmoe_used(int device) {
    return !ggml_cuda_lmoe_loader::get(device).mains.empty();
}

// the graph steps caches some other way than ggml_cuda_try_latent_moe
static void ggml_cuda_lmoe_legacy_step(ggml_backend_cuda_context & ctx, const ggml_cuda_expert_cache * lead) {
    if (lead->lmoe_job == nullptr) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        GGML_ABORT("ggml_cuda: a captured graph mixes two kinds of expert cache steps (GGML_CUDA_EXPERT_CPU=0 avoids it)");
    }
    ggml_cuda_lmoe_settle(ctx, false);
}

#else

static void ggml_cuda_lmoe_busy(ggml_backend_cuda_context *, bool) {}
static void ggml_cuda_lmoe_free(ggml_backend_cuda_context *) {}
static void ggml_cuda_lmoe_sum(ggml_backend_cuda_context &, int) {}
static bool ggml_cuda_lmoe_sum_open(const ggml_backend_cuda_context &, int) { return false; }
static void ggml_cuda_lmoe_settle(ggml_backend_cuda_context &, bool) {}
static void ggml_cuda_lmoe_quiet(int) {}
static bool ggml_cuda_lmoe_used(int) { return false; }
static cudaStream_t ggml_cuda_stream_apart(const std::vector<cudaStream_t> &) {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return s;
}

#endif
