// the file-cache copy inside ReadFile may use non-temporal stores; drain them before the device reads the staging
// (GGML_CUDA_DISK_FENCE=0 skips it, diagnostics only)
static void ggml_cuda_disk_fence() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_DISK_FENCE");
        return v == nullptr || atoi(v) != 0;
    }();
    if (on) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

// GGML_CUDA_DISK_THREADS (default 4): threads per whole-tensor read. A read served by the OS file cache is a memcpy
// in the calling thread (~7 GB/s), so one thread is slower than the PCIe copy that follows it.
static int ggml_cuda_disk_threads() {
    static const int n = [] {
        const char * v = getenv("GGML_CUDA_DISK_THREADS");
        return std::max(1, std::min(16, v ? atoi(v) : 4));
    }();
    return n;
}

#if defined(GGML_USE_HIP)
// R240: whole expert tensors on their way from the file cache to a card, in small pieces through a ring that stays in the L3 of
// the CPU. The staging buffer before it was as large as a tensor, so every byte passed the RAM three times: read from the file
// cache, written to the buffer, read by the card. The RAM (37 GB/s in all) was the limit of long prompts of NemoChonk.
// Pieces of 8 MiB with a host function and two events each left 0.5 ms between them, as long as the copy itself. So a tensor is
// one host function and a few kernels, and they tell each other about the pieces through counters in coherent memory.
// A card alone keeps the staging buffer: the RAM is enough for one, and a copy by the runtime is 7% faster on the link than a kernel.
// GGML_CUDA_DISK_RING=N: pieces of N MiB, for one card as well; 0: the staging buffer as before.
constexpr int GGML_CUDA_RING_SLOTS  = 4;
constexpr int GGML_CUDA_RING_BLOCKS = 8;   // 32 KB of reads under way fill the link. With 32 blocks the kernels of the graph took 1.2 times as long
constexpr int GGML_CUDA_RING_PARTS  = 4;  // kernels per tensor: Windows resets a card whose kernel takes 2 s

static size_t ggml_cuda_ring_piece() {
    static const size_t n = [] {
        const char * v = getenv("GGML_CUDA_DISK_RING");
        return (size_t) std::max(0, std::min(64, v ? atoi(v) : 4)) << 20;
    }();
    return n;
}

struct ggml_cuda_ring_ctl {  // pieces are counted over all tensors
    alignas(64) uint32_t filled;  // by the CPU
    alignas(64) uint32_t copied;  // by the card
    alignas(64) uint32_t error;
};

// pieces [first, first + ceil(size / piece)) to dst. A block takes 4 KiB of every 4 KiB * blocks
static __global__ void ggml_cuda_ring_kernel(char * dst, const char * ring, const size_t size, const size_t piece, const uint32_t first,
        ggml_cuda_ring_ctl * ctl, uint32_t * count, const uint64_t timeout) {
    const size_t step = (size_t) gridDim.x * blockDim.x;
    for (uint32_t p = 0; p * piece < size; p++) {
        const uint32_t at = first + p;
        if (threadIdx.x == 0) {
            const uint64_t t0 = wall_clock64();
            while ((int32_t) (__hip_atomic_load(&ctl->filled, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - at) <= 0) {
                if (wall_clock64() - t0 > timeout) {
                    __hip_atomic_store(&ctl->error, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
            }
        }
        __syncthreads();
        __threadfence_system();  // the slot held another piece before
        const int4 * src = (const int4 *) (ring + (at % GGML_CUDA_RING_SLOTS) * piece);
        int4 *       to  = (int4 *) (dst + p * piece);
        const size_t n   = (size - p * piece < piece ? size - p * piece : piece) / sizeof(int4);
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
            to[i] = src[i];
        }
        __threadfence();
        __syncthreads();
        // the last block gives the slot back
        if (threadIdx.x == 0) {
            uint32_t * c = count + at % GGML_CUDA_RING_SLOTS;
            if (__hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
                __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ctl->copied, at + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// The threads that copy a piece out of the file view. memcpy writes past the cache from about 1 MiB per call on, so they copy in
// small blocks. They stand by, because starting four threads takes a good part of the 0.4 ms of a piece.
struct ggml_cuda_disk_crew {
    static constexpr size_t BLOCK = (size_t) 256 << 10;

    const char *            src = nullptr;
    char *                  dst = nullptr;
    size_t                  n   = 0;
    std::atomic<size_t>     next{0};
    std::atomic<uint32_t>   turn{0};     // of pieces
    std::atomic<bool>       open{false};
    std::atomic<int>        inside{0};   // threads that may read the fields above
    std::atomic<int>        asleep{0};
    std::mutex              mutex;
    std::condition_variable cv;

    void start(int n_threads) {
        for (int t = 1; t < n_threads; t++) {
            std::thread([this] { loop(); }).detach();
        }
    }

    void work() {
        for (size_t o = next.fetch_add(BLOCK); o < n; o = next.fetch_add(BLOCK)) {
            memcpy(dst + o, src + o, std::min(BLOCK, n - o));
        }
        ggml_cuda_disk_fence();
    }

    void loop() {
        uint32_t seen = 0;
        int64_t  last = ggml_time_us();
        for (int spin = 1;; spin++) {
            const uint32_t now = turn.load();
            if (now != seen) {
                inside.fetch_add(1);
                if (open.load()) {
                    work();
                }
                inside.fetch_sub(1);
                seen = now;
                last = ggml_time_us();
                continue;
            }
            ggml_cuda_feeder::relax();
            if (spin % 64 == 0 && ggml_time_us() - last > 2000) {
                asleep.fetch_add(1);
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [&] { return turn.load() != seen; });
                }
                asleep.fetch_sub(1);
                last = ggml_time_us();
            }
        }
    }

    // one caller at a time: the host functions of a stream
    void copy(char * d, const char * s, size_t bytes) {
        src = s;
        dst = d;
        n   = bytes;
        next.store(0);
        open.store(true);
        turn.fetch_add(1);
        if (asleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
        work();
        open.store(false);
        while (inside.load() > 0) {
            ggml_cuda_feeder::relax();
        }
        ggml_cuda_disk_fence();
    }
};

// of a device, never freed: the threads sleep until the process ends
struct ggml_cuda_ring {
    int                  device  = -1;
    char *               slots   = nullptr;  // pinned, coherent
    ggml_cuda_ring_ctl * ctl     = nullptr;  // the same
    uint32_t *           count   = nullptr;  // VRAM: blocks that are done with a slot
    uint64_t             timeout = 0;
    uint32_t             next    = 0;        // the first piece of the next tensor
    ggml_cuda_disk_crew  crew;
};

static bool ggml_cuda_ring_wanted() {
    if (getenv("GGML_CUDA_DISK_RING") != nullptr) {
        return ggml_cuda_ring_piece() > 0;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_disk_mutex);
    return std::count_if(std::begin(ggml_cuda_disk_stages), std::end(ggml_cuda_disk_stages), [](const auto & s) { return s.need > 0; }) > 1;
}

// nullptr: not wanted, or no memory for it
static ggml_cuda_ring * ggml_cuda_ring_get(int device) {
    static ggml_cuda_ring * rings[GGML_CUDA_MAX_DEVICES] = {};
    static bool             tried[GGML_CUDA_MAX_DEVICES] = {};
    static std::mutex       mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (tried[device]) {
        return rings[device];
    }
    tried[device] = true;
    if (!ggml_cuda_ring_wanted()) {
        return nullptr;
    }
    ggml_cuda_set_device(device);
    const unsigned flags = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
    auto r = std::make_unique<ggml_cuda_ring>();
    if (hipHostMalloc((void **) &r->slots, GGML_CUDA_RING_SLOTS * ggml_cuda_ring_piece(), flags) != hipSuccess) {
        (void) hipGetLastError();
        GGML_LOG_WARN("%s: device %d: no pinned memory for the ring, the staging buffer stays in use\n", __func__, device);
        return nullptr;
    }
    CUDA_CHECK(hipHostMalloc((void **) &r->ctl, sizeof(ggml_cuda_ring_ctl), flags));
    memset((void *) r->ctl, 0, sizeof(ggml_cuda_ring_ctl));
    CUDA_CHECK(cudaMalloc((void **) &r->count, GGML_CUDA_RING_SLOTS * sizeof(uint32_t)));
    const uint32_t zero[GGML_CUDA_RING_SLOTS] = {};
    CUDA_CHECK(cudaMemcpy(r->count, zero, sizeof(zero), cudaMemcpyHostToDevice));
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    r->device  = device;
    r->timeout = (uint64_t) khz * 1500;
    r->crew.start(ggml_cuda_disk_threads());
    GGML_LOG_INFO("%s: device %d: expert tensors pass %d x %zu MiB of pinned memory\n", __func__, device, GGML_CUDA_RING_SLOTS, ggml_cuda_ring_piece() >> 20);
    return rings[device] = r.release();
}

struct ggml_cuda_ring_job {
    ggml_cuda_ring * ring;
    const char *     src;
    size_t           size;
    uint32_t         first;
};

// host function: a tensor into the ring, as fast as the card empties it
static void ggml_cuda_ring_fill_cb(void * arg) {
    static const bool trace = getenv("GGML_TRACE_CUDA_DISK") != nullptr;
    const std::unique_ptr<ggml_cuda_ring_job> j((ggml_cuda_ring_job *) arg);
    ggml_cuda_ring & r     = *j->ring;
    const size_t     piece = ggml_cuda_ring_piece();
    for (uint32_t p = 0; p * piece < j->size; p++) {
        const uint32_t at = j->first + p;
        while ((int32_t) (at - __atomic_load_n(&r.ctl->copied, __ATOMIC_ACQUIRE)) >= GGML_CUDA_RING_SLOTS) {
            if (__atomic_load_n(&r.ctl->error, __ATOMIC_RELAXED) != 0) {
                GGML_ABORT("ggml_cuda: device %d waited more than 1.5 s for experts from the model file (GGML_CUDA_DISK_RING=0 reads them another way)", r.device);
            }
            ggml_cuda_feeder::relax();
        }
        const size_t  n  = std::min(piece, j->size - p * piece);
        const int64_t t0 = trace ? ggml_time_us() : 0;
        r.crew.copy(r.slots + (at % GGML_CUDA_RING_SLOTS) * piece, j->src + p * piece, n);
        __atomic_store_n(&r.ctl->filled, at + 1, __ATOMIC_RELEASE);
        if (trace) {
            fprintf(stderr, "GGML_TRACE_CUDA_DISK: dev=%d bytes=%zu begin_us=%lld end_us=%lld\n", r.device, n, (long long) t0, (long long) ggml_time_us());
        }
    }
}

// size bytes from src, a file view, to dst: read on the stream reads, copied on the stream copies. Not in a capture
static void ggml_cuda_ring_copy(ggml_cuda_ring & r, cudaStream_t reads, cudaStream_t copies, const char * src, size_t size, char * dst) {
    const size_t piece = ggml_cuda_ring_piece();
    const size_t part  = GGML_PAD(size / GGML_CUDA_RING_PARTS + 1, piece);
    CUDA_CHECK(cudaLaunchHostFunc(reads, ggml_cuda_ring_fill_cb, new ggml_cuda_ring_job{ &r, src, size, r.next }));
    for (size_t o = 0; o < size; o += part) {
        ggml_cuda_ring_kernel<<<GGML_CUDA_RING_BLOCKS, 256, 0, copies>>>(dst + o, r.slots, std::min(part, size - o), piece,
                r.next + (uint32_t) (o / piece), r.ctl, r.count, r.timeout);
        CUDA_CHECK(hipGetLastError());
    }
    r.next += (uint32_t) ((size + piece - 1) / piece);
    // both off to the card now: each waits for the other
    (void) hipStreamQuery(reads);
    (void) hipStreamQuery(copies);
}
#endif // GGML_USE_HIP
