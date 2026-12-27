// R184: the expert feeder. A decode step on the disk tier used to put two host functions per layer into the stream (read
// the missed experts of `up`, fill, read those of `down`, fill): the stream stopped for each of them, also when nothing
// was missed, one thread copied out of the file cache, and the PCIe copy began when it was done.
// Now nothing in the stream waits for the host. The step kernel posts its miss list to a mailbox in coherent pinned
// memory; the feeder threads, which poll it while a graph is in flight, copy the experts out of the file mapping into
// the device's staging buffer in pieces and raise a flag per piece; the fill kernel is already on the device, and each
// of its blocks waits for the flag of its piece and copies that piece into VRAM. Reading and PCIe overlap, and a captured
// graph has no host nodes. The bytes are the same as before.
// GGML_CUDA_EXPERT_FEED=0: host functions. GGML_CUDA_EXPERT_FEED_THREADS (default 2): threads that copy.

constexpr int GGML_CUDA_FEED_PIECES  = 32;  // of one expert of one tensor
constexpr int GGML_CUDA_FEED_TENSORS = 4;   // of a cache group

// what the feeder reads for one miss of a cache group: its disk tensors, one after another
struct ggml_cuda_feed_job {
    int                         n_ten = 0;
    const ggml_cuda_disk_file * file[GGML_CUDA_FEED_TENSORS]   = {};
    uint64_t                    off[GGML_CUDA_FEED_TENSORS]    = {};  // of expert 0 in the file
    size_t                      ebytes[GGML_CUDA_FEED_TENSORS] = {};
    size_t                      at[GGML_CUDA_FEED_TENSORS]     = {};  // offset in the staging record of a miss
    size_t                      bytes = 0;                            // of the record
    char *                      stage = nullptr;
};

// bytes of a piece; the last one may be shorter, or empty
static __host__ __device__ __forceinline__ size_t ggml_cuda_feed_piece(const size_t ebytes) {
    return (ebytes / GGML_CUDA_FEED_PIECES + 4095) / 4096 * 4096;
}

#if defined(GGML_USE_HIP)

struct ggml_cuda_expert_feed {  // of a backend context: its stream has at most one request open
    int        device  = -1;
    uint32_t * box     = nullptr;  // pinned: [0] sequence number, [1] error, [2..3] ggml_cuda_feed_job *
    int32_t *  list    = nullptr;  // pinned: hdr[4] (hdr[2] = misses), miss_e[IN], as ggml_cuda_expert_miss_list_alloc
    uint32_t * ready   = nullptr;  // pinned: the sequence number a piece was copied for, [miss][tensor][piece]
    uint32_t * counter = nullptr;  // VRAM: last sequence number
    uint64_t   timeout = 0;        // ticks of the device's wall clock
    uint32_t   served  = 0;        // feeder thread
    bool       busy    = false;    // a graph may be in flight (owner of the context)
};

// When a thread that polls the mailboxes of the devices may rest
struct ggml_cuda_poll_rest {
    std::atomic<int>      n_busy{0};    // contexts with a graph that may be in flight
    std::atomic<uint32_t> n_launch{0};  // graphs so far
    std::atomic<bool>     naps{false};
    uint32_t              seen = 0;     // polling thread

    void launched(std::mutex & mutex, std::condition_variable & cv) {
        n_launch.fetch_add(1);
        if (naps.load()) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }

    // idle: us since the last request or launch. true: it begins anew
    template <typename F>
    bool rest(std::mutex & mutex, std::condition_variable & cv, int64_t idle, int64_t yield_us, F && wake) {
        if (const uint32_t n = n_launch.load(); n != seen) {
            seen = n;
            return true;
        }
        if (n_busy.load() == 0 && idle > 2000) {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return wake() || n_busy.load() > 0; });
            return true;
        }
        if (idle > 1000000) {
            // R202: nobody has waited for the last graph, as at the end of an answer. A server without work used to keep
            // a core busy here. A graph that still runs, a long prompt, gets its answer a few ms later
            std::unique_lock<std::mutex> lock(mutex);
            naps = true;
            const bool anew = cv.wait_for(lock, std::chrono::milliseconds(1), [&] { return wake() || n_launch.load() != seen; });
            naps = false;
            return anew;
        }
        if (idle > yield_us) {
            std::this_thread::yield();  // a long prompt graph
        }
        return false;
    }
};

struct ggml_cuda_feeder {
    std::mutex                           mutex;    // feeds, threads, the condition variables
    std::condition_variable              cv_poll;
    std::condition_variable              cv_work;
    std::vector<ggml_cuda_expert_feed *> feeds;
    std::vector<std::thread>             threads;
    ggml_cuda_poll_rest                  poll;
    std::atomic<int>                     n_asleep{0};
    std::atomic<uint32_t>                version{0};  // of feeds
    std::atomic<bool>                    stop{false};

    // the request being copied; closed (n_pieces 0) and empty (inside 0) when the poller writes it
    ggml_cuda_feed_job    job;
    int32_t               miss[GGML_CUDA_EXPERT_CACHE_MAX_IN];
    uint32_t              seq   = 0;
    uint32_t *            ready = nullptr;
    std::atomic<int>      n_pieces{0};
    std::atomic<int>      next{0};
    std::atomic<int>      inside{0};

    static ggml_cuda_feeder & get() {
        static ggml_cuda_feeder f;
        return f;
    }

    void start_threads() {
        const char * v = getenv("GGML_CUDA_EXPERT_FEED_THREADS");
        const int    n = std::max(1, std::min(16, v ? atoi(v) : 2));
        stop = false;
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

    static void relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    // copies pieces of the open request until none is left
    void copy_pieces() {
        inside.fetch_add(1);
        const int n = n_pieces.load();
        for (int i; n > 0 && (i = next.fetch_add(1)) < n;) {
            // piece by piece through all misses and tensors, the order in which the blocks of the fill kernel start
            const int    n_rec = n / GGML_CUDA_FEED_PIECES;
            const int    p     = i / n_rec;
            const int    m     = i % n_rec / job.n_ten;
            const int    t     = i % n_rec % job.n_ten;
            const size_t pb    = ggml_cuda_feed_piece(job.ebytes[t]);
            const size_t o     = (size_t) p * pb;
            if (o < job.ebytes[t]) {
                const size_t nb = std::min(pb, job.ebytes[t] - o);
                if (!ggml_cuda_disk_read(job.file[t], job.off[t] + (uint64_t) miss[m] * job.ebytes[t] + o,
                        job.stage + (size_t) m * job.bytes + job.at[t] + o, nb)) {
                    GGML_ABORT("ggml_cuda: disk tier: cannot read expert %d of '%s'", miss[m], job.file[t]->path.c_str());
                }
            }
#if defined(__x86_64__) || defined(_M_X64)
            _mm_sfence();  // the copy may use non-temporal stores
#endif
            __atomic_store_n(ready + ((size_t) m * job.n_ten + t) * GGML_CUDA_FEED_PIECES + p, seq, __ATOMIC_RELEASE);
        }
        inside.fetch_sub(1);
    }

    void serve(ggml_cuda_expert_feed * f, uint32_t s) {
        n_pieces = 0;
        while (inside.load() != 0) {
            relax();
        }
        f->served = s;
        const ggml_cuda_feed_job * j = nullptr;
        memcpy(&j, f->box + 2, sizeof(j));
        const int n_miss = f->list[2];
        GGML_ASSERT(j != nullptr && n_miss > 0 && n_miss <= GGML_CUDA_EXPERT_CACHE_MAX_IN);
        job   = *j;
        seq   = s;
        ready = f->ready;
        memcpy(miss, f->list + 4, n_miss * sizeof(int32_t));
        next     = 0;
        n_pieces = n_miss * job.n_ten * GGML_CUDA_FEED_PIECES;
        if (n_asleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv_work.notify_all();
        }
        copy_pieces();
    }

    void poll_loop() {
        std::vector<ggml_cuda_expert_feed *> mine;
        uint32_t seen = 0;
        int64_t  last = ggml_time_us();
        for (int spin = 0; !stop; spin++) {
            if (seen != version.load()) {
                std::lock_guard<std::mutex> lock(mutex);
                mine = feeds;
                seen = version.load();
            }
            bool any = false;
            for (auto * f : mine) {
                const uint32_t s = __atomic_load_n(f->box, __ATOMIC_ACQUIRE);
                if (s != f->served) {
                    serve(f, s);
                    any = true;
                }
            }
            if (any) {
                last = ggml_time_us();
                continue;
            }
            relax();
            if (spin % 64 != 0) {
                continue;
            }
            if (poll.rest(mutex, cv_poll, ggml_time_us() - last, 2000, [&] { return stop || seen != version.load(); })) {
                last = ggml_time_us();
            }
        }
    }

    void work_loop() {
        int64_t last = ggml_time_us();
        for (int spin = 0; !stop; spin++) {
            if (next.load() < n_pieces.load()) {
                copy_pieces();
                last = ggml_time_us();
                continue;
            }
            relax();
            if (spin % 64 == 0 && ggml_time_us() - last > 1000) {
                n_asleep.fetch_add(1);
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv_work.wait(lock, [&] { return stop || next.load() < n_pieces.load(); });
                }
                n_asleep.fetch_sub(1);
                last = ggml_time_us();
            }
        }
    }

    void add(ggml_cuda_expert_feed * f) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            feeds.push_back(f);
            version.fetch_add(1);
        }
        if (threads.empty()) {
            start_threads();
        }
        cv_poll.notify_all();
    }

    // the stream of f is idle; the threads end with the last context, not in a static destructor
    void remove(ggml_cuda_expert_feed * f) {
        stop_threads();
        feeds.erase(std::remove(feeds.begin(), feeds.end(), f), feeds.end());
        version.fetch_add(1);
        if (!feeds.empty()) {
            start_threads();
        }
    }
};

static bool ggml_cuda_expert_feed_enabled() {
    static const bool on = getenv("GGML_CUDA_EXPERT_FEED") == nullptr || atoi(getenv("GGML_CUDA_EXPERT_FEED")) != 0;
    return on;
}

static void ggml_cuda_expert_feed_check(const ggml_backend_cuda_context * ctx) {
    if (ctx->expert_feed != nullptr && ((volatile uint32_t *) ctx->expert_feed->box)[1] != 0) {
        GGML_ABORT("ggml_cuda: device %d waited more than 1 s for experts from the drive (GGML_CUDA_EXPERT_FEED=0 reads them "
                   "in host functions, which have no limit)", ctx->device);
    }
}

// a graph is about to be launched / the stream is idle
static void ggml_cuda_expert_feed_busy(ggml_backend_cuda_context * ctx, bool busy) {
    ggml_cuda_expert_feed * f = ctx->expert_feed;
    if (f == nullptr) {
        return;
    }
    auto & s = ggml_cuda_feeder::get();
    if (busy) {
        s.poll.launched(s.mutex, s.cv_poll);
    } else {
        ggml_cuda_expert_feed_check(ctx);
    }
    if (f->busy == busy) {
        return;
    }
    f->busy = busy;
    if (!busy) {
        s.poll.n_busy.fetch_sub(1);
    } else if (s.poll.n_busy.fetch_add(1) == 0) {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.cv_poll.notify_all();
    }
}

static ggml_cuda_expert_feed * ggml_cuda_expert_feed_get(ggml_backend_cuda_context & ctx) {
    if (ctx.expert_feed != nullptr) {
        return ctx.expert_feed;
    }
    auto f = std::make_unique<ggml_cuda_expert_feed>();
    f->device = ctx.device;
    const unsigned flags = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
    const size_t n_ready = (size_t) GGML_CUDA_EXPERT_CACHE_MAX_IN * GGML_CUDA_FEED_TENSORS * GGML_CUDA_FEED_PIECES;
    CUDA_CHECK(hipHostMalloc((void **) &f->box,   64, flags));
    CUDA_CHECK(hipHostMalloc((void **) &f->list,  (4 + GGML_CUDA_EXPERT_CACHE_MAX_IN) * sizeof(int32_t), flags));
    CUDA_CHECK(hipHostMalloc((void **) &f->ready, n_ready * sizeof(uint32_t), flags));
    memset(f->box,   0, 64);
    memset(f->list,  0, (4 + GGML_CUDA_EXPERT_CACHE_MAX_IN) * sizeof(int32_t));
    memset(f->ready, 0, n_ready * sizeof(uint32_t));
    CUDA_CHECK(cudaMalloc((void **) &f->counter, sizeof(uint32_t)));
    const uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpy(f->counter, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ctx.device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    f->timeout = (uint64_t) khz * 1000;  // 1 s, below the 2 s after which Windows resets a device
    ctx.expert_feed = f.release();
    ggml_cuda_feeder::get().add(ctx.expert_feed);
    ggml_cuda_expert_feed_busy(&ctx, true);
    return ctx.expert_feed;
}

// before the context goes; its stream is idle
static void ggml_cuda_expert_feed_free(ggml_backend_cuda_context * ctx) {
    ggml_cuda_expert_feed * f = ctx->expert_feed;
    if (f == nullptr) {
        return;
    }
    ggml_cuda_expert_feed_busy(ctx, false);
    ggml_cuda_feeder::get().remove(f);
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaFreeHost(f->box));
    CUDA_CHECK(cudaFreeHost(f->list));
    CUDA_CHECK(cudaFreeHost(f->ready));
    CUDA_CHECK(cudaFree(f->counter));
    delete f;
    ctx->expert_feed = nullptr;
}

// end of the step kernel: thread 0 has written the misses to the list
static __device__ __forceinline__ void ggml_cuda_expert_feed_post(int32_t * hdr, uint32_t * box, uint32_t * counter, const uint64_t job) {
    const uint32_t seq = *counter + 1;
    *counter = seq;
    hdr[3]   = (int32_t) seq;
    *(volatile uint64_t *) (box + 2) = job;
    __threadfence_system();
    __hip_atomic_store(box, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// block x = miss * n_ten + tensor, block y = piece
static __global__ void ggml_cuda_expert_cache_fill_feed_kernel(const int32_t * __restrict__ meta, const int n_exp, const int S,
        const size_t stride, const size_t pad, uint32_t * ready, uint32_t * box, const uint64_t timeout, const char * stage,
        const size_t rec, const int n_ten, char * w0, const size_t b0, const size_t a0, char * w1, const size_t b1, const size_t a1,
        char * w2, const size_t b2, const size_t a2, char * w3, const size_t b3, const size_t a3) {
    const int32_t * hdr    = meta + n_exp + 3 * S;
    const int32_t * miss_s = hdr + 4 + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    const int m = blockIdx.x / n_ten;
    const int t = blockIdx.x % n_ten;
    const int p = blockIdx.y;
    if (m >= hdr[2]) {
        return;
    }
    const size_t eb = t == 0 ? b0 : t == 1 ? b1 : t == 2 ? b2 : b3;
    const size_t at = t == 0 ? a0 : t == 1 ? a1 : t == 2 ? a2 : a3;
    char *       w  = (t == 0 ? w0 : t == 1 ? w1 : t == 2 ? w2 : w3) + (size_t) miss_s[m] * stride;
    const size_t pb = ggml_cuda_feed_piece(eb);
    const size_t o  = (size_t) p * pb;
    if (p == 0) {
        int4 * z = (int4 *) (w + eb);
        for (size_t i = threadIdx.x; i < pad / sizeof(int4); i += blockDim.x) {
            z[i] = make_int4(0, 0, 0, 0);
        }
    }
    if (o >= eb) {
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t   seq  = (uint32_t) hdr[3];
        const uint32_t * flag = ready + (size_t) blockIdx.x * GGML_CUDA_FEED_PIECES + p;
        const uint64_t   t0   = wall_clock64();
        while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
            if (wall_clock64() - t0 > timeout) {
                __hip_atomic_store(box + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                break;
            }
            // each look is a PCIe read, and up to a few hundred blocks are looking
            __builtin_amdgcn_s_sleep(16);
        }
    }
    __syncthreads();
    const int4 * s = (const int4 *) (stage + (size_t) m * rec + at + o);
    int4 *       d = (int4 *) (w + o);
    const size_t n = (eb - o < pb ? eb - o : pb) / sizeof(int4);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        d[i] = s[i];
    }
}

#else

struct ggml_cuda_expert_feed {};

static void ggml_cuda_expert_feed_busy(ggml_backend_cuda_context *, bool) {}
static void ggml_cuda_expert_feed_free(ggml_backend_cuda_context *) {}

#endif
