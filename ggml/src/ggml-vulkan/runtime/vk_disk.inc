// D159: disk tier of MoE expert tensors (LLAMA_VK_EXPERTS_DISK).
//
// A disk buffer (ggml_backend_vk_disk_buffer_type_for_device) holds no memory: its tensors get addresses in a
// non-canonical range unique per buffer, and the model loader registers the file and offset of every tensor
// instead of loading it (ggml_backend_vk_disk_tensor_set_source). The Vulkan backend reads what it needs:
// - decode (VRAM expert cache, ggml_vk_expert_host_prepare): expert_cache_step (mode 0) finds the misses of
//   the layer, expert_disk_request.comp posts them to the context's host thread through AMD device-coherent
//   host memory and waits; the thread reads the experts from the file into a staging buffer and replies;
//   expert_cache_step (mode 1, sources indexed by miss) copies them into the cache slots. Exact: the GPU waits.
// - prefill (ggml_vk_expert_plan): the host thread reads each whole tensor into a pinned ring slot and signals
//   a timeline semaphore that the transfer-queue copy into the VRAM ring waits for.
// Reads go through the OS file cache (GGML_VK_EXPERTS_DISK_UNBUFFERED=1 bypasses it where the layout allows).

struct vk_disk_source {
    std::string path;
    uint64_t offset = 0;
};

struct vk_disk_file {
    std::string path;
    uint64_t size = 0;
    int refs = 0; // disk sources registered for this path; the file is closed with the last one
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    ~vk_disk_file();
};

// GGML_VK_EXPERTS_DISK_UNBUFFERED=1: bypass the OS file cache (Windows FILE_FLAG_NO_BUFFERING; reads go through
// 4 KiB-aligned bounce buffers). For cold-disk measurements and to keep the expert pages out of RAM.
static bool ggml_vk_disk_unbuffered() {
    static const bool on = [] {
        const char * e = getenv("GGML_VK_EXPERTS_DISK_UNBUFFERED");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Tuning envs: read once, clamped to a safe range with a warning when the value is out of it.
static long ggml_vk_disk_env_clamp(const char * name, long def, long lo, long hi) {
    const char * env = getenv(name);
    if (env == nullptr) {
        return def;
    }
    const long v = atol(env);
    if (v < lo || v > hi) {
        const long r = std::max(lo, std::min(hi, v));
        GGML_LOG_WARN("ggml_vulkan: %s=%ld is out of range, clamping to %ld (allowed %ld..%ld)\n", name, v, r, lo, hi);
        return r;
    }
    return v;
}

static std::mutex vk_disk_mutex;
static std::map<uintptr_t, vk_disk_source> vk_disk_sources; // tensor data address -> source
static std::map<std::string, std::unique_ptr<vk_disk_file>> vk_disk_files;
// V174: decode staging per layer (GGML_VK_EXPERT_IDS_MAX experts of each disk tensor of the layer, the layout of
// ggml_vk_expert_disk_fetch), summed when the loader registers the tensors, and the largest layer. The staging
// buffer is created at that size once, so it never grows in the middle of a graph. Under vk_disk_mutex.
static std::map<int, std::map<std::string, size_t>> vk_disk_stage_layer; // layer -> tensor name -> bytes
static size_t vk_disk_stage_max = 0;

// V174 test hooks (GGML_VK_ALLOC_FAIL_MIB, GGML_VK_DISK_STAGE_FAIL): with GGML_VK_ALLOC_FAIL_FILE=<path> they fail
// allocations only while that file exists, so a running server can be failed and recovered without a restart.
// Without it they are armed for the whole run.
static bool ggml_vk_fail_hook_armed() {
    static const char * path = getenv("GGML_VK_ALLOC_FAIL_FILE");
    if (path == nullptr || path[0] == '\0') {
        return true;
    }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    fclose(f);
    return true;
}

static const char * ggml_backend_vk_disk_buffer_type_name(ggml_backend_buffer_type_t buft);

static bool ggml_vk_buffer_is_disk(ggml_backend_buffer_t b) {
    return b != nullptr && b->buft != nullptr && b->buft->iface.get_name == ggml_backend_vk_disk_buffer_type_name;
}

static bool ggml_vk_tensor_is_disk(const ggml_tensor * t) {
    return t != nullptr && ggml_vk_buffer_is_disk(t->buffer);
}

// MoE expert weights outside VRAM: their per-device host-direct buffer or a file. A plain host buffer keeps
// the ggml block layout, so it must never be read with the padded device layout.
static ggml_backend_buffer_t ggml_backend_vk_host_direct_dev_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static bool ggml_vk_buffer_is_host_direct(ggml_backend_buffer_t b) {
    return b != nullptr && b->buft != nullptr && b->buft->iface.alloc_buffer == ggml_backend_vk_host_direct_dev_alloc_buffer;
}

static bool ggml_vk_tensor_off_vram(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr &&
        (ggml_vk_buffer_is_host_direct(t->buffer) || ggml_vk_buffer_is_disk(t->buffer));
}

// under vk_disk_mutex
static vk_disk_file * ggml_vk_disk_open_locked(const std::string & path) {
    auto it = vk_disk_files.find(path);
    if (it != vk_disk_files.end()) {
        return it->second.get();
    }
    auto f = std::make_unique<vk_disk_file>();
    f->path = path;
#ifdef _WIN32
    // FILE_SHARE_DELETE: a model removed while the server runs must not pin the file
    f->h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                       FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (ggml_vk_disk_unbuffered() ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
    if (f->h == INVALID_HANDLE_VALUE) {
        GGML_LOG_ERROR("ggml_vulkan: disk tier: cannot open %s (error %lu)\n", path.c_str(), (unsigned long) GetLastError());
        return nullptr;
    }
    {
        LARGE_INTEGER fs;
        if (GetFileSizeEx(f->h, &fs)) {
            f->size = (uint64_t) fs.QuadPart;
        }
    }
#else
    f->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f->fd < 0) {
        GGML_LOG_ERROR("ggml_vulkan: disk tier: cannot open %s\n", path.c_str());
        return nullptr;
    }
#endif
    vk_disk_file * r = f.get();
    vk_disk_files[path] = std::move(f);
    return r;
}

// under vk_disk_mutex: drops one reference of `path`; moves the file out (closed by the caller) with the last one
static std::unique_ptr<vk_disk_file> ggml_vk_disk_release_locked(const std::string & path) {
    auto it = vk_disk_files.find(path);
    if (it == vk_disk_files.end()) {
        return {};
    }
    if (--it->second->refs > 0) {
        return {};
    }
    auto f = std::move(it->second);
    vk_disk_files.erase(it);
    return f;
}

static void ggml_vk_disk_file_close(vk_disk_file * f) {
#ifdef _WIN32
    if (f->h != INVALID_HANDLE_VALUE) {
        CloseHandle(f->h);
        f->h = INVALID_HANDLE_VALUE;
    }
#else
    if (f->fd >= 0) {
        close(f->fd);
        f->fd = -1;
    }
#endif
}

vk_disk_file::~vk_disk_file() {
    ggml_vk_disk_file_close(this);
}

static bool ggml_vk_disk_lookup(const ggml_tensor * t, vk_disk_file *& f, uint64_t & off) {
    std::lock_guard<std::mutex> lock(vk_disk_mutex);
    auto it = vk_disk_sources.find((uintptr_t) t->data);
    if (it == vk_disk_sources.end()) {
        return false;
    }
    f = ggml_vk_disk_open_locked(it->second.path);
    off = it->second.offset;
    return f != nullptr;
}

struct vk_disk_read {
    vk_disk_file * f;
    uint64_t off;
    size_t size;
    void * dst;
    bool aligned = false; // off, size and dst are 4 KiB aligned: unbuffered reads go straight into dst
};

// time spent copying out of the unbuffered bounce buffers (GGML_VK_EXPERTS_DISK_STATS)
static std::atomic<uint64_t> vk_disk_bounce_ns{0};

// All reads, up to qd in flight, each split into pieces of at most `piece` bytes.
static bool ggml_vk_disk_read(const std::vector<vk_disk_read> & reqs, size_t piece, int qd) {
    // an unbuffered read needs 4 KiB-aligned file offsets, destinations and lengths; anything else bounces
    static const uint64_t AL = 4096;
    const auto direct = [](const vk_disk_read & p) {
        return p.aligned && (p.off & (AL - 1)) == 0 && (p.size & (AL - 1)) == 0 && ((uintptr_t) p.dst & (AL - 1)) == 0;
    };
    std::vector<vk_disk_read> parts;
    parts.reserve(reqs.size());
    for (const auto & r : reqs) {
        for (size_t o = 0; o < r.size; o += piece) {
            parts.push_back({ r.f, r.off + o, std::min(piece, r.size - o), (uint8_t *) r.dst + o, r.aligned });
        }
    }
#ifdef _WIN32
    struct slot { OVERLAPPED ov; size_t part; bool busy; uint8_t * bounce; size_t skip; };
    const int n = std::max(1, std::min<int>(qd, (int) parts.size()));
    std::vector<slot> s(n);
    std::vector<HANDLE> ev(n);
    const bool unbuf = ggml_vk_disk_unbuffered();
    size_t bounce_size = 0;
    if (unbuf) {
        for (const auto & p : parts) {
            bounce_size = std::max<size_t>(bounce_size, (size_t) (((p.off + p.size + AL - 1) & ~(AL - 1)) - (p.off & ~(AL - 1))));
        }
    }
    // bounce buffers kept per thread (decode issues one call per layer and token)
    struct bounce_pool {
        std::vector<std::pair<uint8_t *, size_t>> b;
        ~bounce_pool() { for (auto & x : b) { VirtualFree(x.first, 0, MEM_RELEASE); } }
    };
    static thread_local bounce_pool pool;
    if (unbuf) {
        if (pool.b.size() < (size_t) n) {
            pool.b.resize(n, { nullptr, 0 });
        }
        for (int i = 0; i < n; i++) {
            if (pool.b[i].second < bounce_size) {
                if (pool.b[i].first) {
                    VirtualFree(pool.b[i].first, 0, MEM_RELEASE);
                }
                pool.b[i] = { (uint8_t *) VirtualAlloc(nullptr, bounce_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE), bounce_size };
            }
        }
    }
    for (int i = 0; i < n; i++) {
        ev[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        s[i].busy = false;
        s[i].bounce = unbuf ? pool.b[i].first : nullptr;
        s[i].skip = 0;
    }
    bool ok = true;
    size_t next = 0, done = 0;
    auto issue = [&](int i) {
        const vk_disk_read & p = parts[next];
        uint64_t off = p.off;
        size_t len = p.size;
        void * dst = p.dst;
        s[i].skip = 0;
        if (unbuf && !direct(p)) {
            off = p.off & ~(AL - 1);
            len = (size_t) (((p.off + p.size + AL - 1) & ~(AL - 1)) - off);
            s[i].skip = (size_t) (p.off - off);
            dst = s[i].bounce;
        }
        memset(&s[i].ov, 0, sizeof(OVERLAPPED));
        s[i].ov.Offset = (DWORD) (off & 0xFFFFFFFFu);
        s[i].ov.OffsetHigh = (DWORD) (off >> 32);
        s[i].ov.hEvent = ev[i];
        ResetEvent(ev[i]);
        s[i].part = next++;
        s[i].busy = true;
        if (!ReadFile(p.f->h, dst, (DWORD) len, nullptr, &s[i].ov) && GetLastError() != ERROR_IO_PENDING) {
            GGML_LOG_ERROR("ggml_vulkan: disk tier: ReadFile failed on %s (error %lu)\n", p.f->path.c_str(), (unsigned long) GetLastError());
            s[i].busy = false;
            ok = false;
            done++;
        }
    };
    for (int i = 0; i < n && next < parts.size(); i++) {
        issue(i);
    }
    while (done < parts.size()) {
        std::vector<HANDLE> w;
        std::vector<int> wi;
        for (int i = 0; i < n; i++) {
            if (s[i].busy) {
                w.push_back(ev[i]);
                wi.push_back(i);
            }
        }
        if (w.empty()) {
            break;
        }
        const DWORD r = WaitForMultipleObjects((DWORD) w.size(), w.data(), FALSE, INFINITE);
        if (r < WAIT_OBJECT_0 || r >= WAIT_OBJECT_0 + w.size()) {
            ok = false;
            break;
        }
        const int i = wi[r - WAIT_OBJECT_0];
        const vk_disk_read & p = parts[s[i].part];
        DWORD got = 0;
        // unbuffered: the aligned window may run past the end of the file
        const bool bounced = unbuf && !direct(p);
        const size_t need = bounced ? s[i].skip + p.size : p.size;
        if (!GetOverlappedResult(p.f->h, &s[i].ov, &got, TRUE) || got < need) {
            GGML_LOG_ERROR("ggml_vulkan: disk tier: short read on %s (%lu of %zu bytes)\n", p.f->path.c_str(), (unsigned long) got, need);
            ok = false;
        } else if (bounced) {
            const auto tc = std::chrono::steady_clock::now();
            memcpy(p.dst, s[i].bounce + s[i].skip, p.size);
            vk_disk_bounce_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tc).count();
        }
        s[i].busy = false;
        done++;
        if (next < parts.size()) {
            issue(i);
        }
    }
    for (int i = 0; i < n; i++) {
        CloseHandle(ev[i]);
    }
    return ok;
#else
    GGML_UNUSED(qd);
    for (const auto & p : parts) {
        size_t got = 0;
        while (got < p.size) {
            const ssize_t r = pread(p.f->fd, (uint8_t *) p.dst + got, p.size - got, (off_t) (p.off + got));
            if (r <= 0) {
                GGML_LOG_ERROR("ggml_vulkan: disk tier: read failed on %s\n", p.f->path.c_str());
                return false;
            }
            got += (size_t) r;
        }
    }
    return true;
#endif
}

// Decode reads: piece size (GGML_VK_EXPERTS_DISK_PIECE, KiB, <= 1 GiB for the DWORD lengths) and reads in flight
// per thread (GGML_VK_EXPERTS_DISK_DQD, <= 64: WaitForMultipleObjects handles at most 64 events).
// One expert is a few reads of under 1 MiB; smaller pieces keep more of them in flight on the drive.
static size_t ggml_vk_disk_decode_piece() {
    static const size_t v = (size_t) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_PIECE", 4096, 4, 1L << 20) << 10;
    return v;
}

static int ggml_vk_disk_decode_qd() {
    static const int v = (int) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_DQD", 4, 1, 64);
    return v;
}

// Worker threads for the decode reads of one request: with the file cache a ReadFile hit is a synchronous copy
// in the calling thread, so one thread copies the misses one after the other (GGML_VK_EXPERTS_DISK_THREADS).
struct vk_disk_pool {
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::vector<std::vector<vk_disk_read>> work; // per worker
    uint64_t gen = 0;
    int pending = 0;
    bool ok = true;
    bool stop = false;

    explicit vk_disk_pool(int n) {
        work.resize(n);
        for (int i = 0; i < n; i++) {
            th.emplace_back([this, i] {
                uint64_t seen = 0;
                for (;;) {
                    std::vector<vk_disk_read> w;
                    {
                        std::unique_lock<std::mutex> lock(m);
                        cv.wait(lock, [&] { return stop || gen != seen; });
                        if (stop) {
                            return;
                        }
                        seen = gen;
                        w.swap(work[i]);
                    }
                    const bool r = w.empty() || ggml_vk_disk_read(w, ggml_vk_disk_decode_piece(), ggml_vk_disk_decode_qd());
                    {
                        std::lock_guard<std::mutex> lock(m);
                        ok = ok && r;
                        if (--pending == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }
    ~vk_disk_pool() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }
    // reads split round-robin over the workers plus the calling thread
    bool run(const std::vector<vk_disk_read> & reads_in) {
        const int n = (int) th.size();
        const size_t piece = ggml_vk_disk_decode_piece();
        // split into pieces first so the workers get an even share
        std::vector<vk_disk_read> reads;
        reads.reserve(reads_in.size());
        for (const auto & r : reads_in) {
            for (size_t o = 0; o < r.size; o += piece) {
                reads.push_back({ r.f, r.off + o, std::min(piece, r.size - o), (uint8_t *) r.dst + o, r.aligned });
            }
        }
        if (n == 0 || reads.size() < 2) {
            return ggml_vk_disk_read(reads, piece, ggml_vk_disk_decode_qd());
        }
        std::vector<vk_disk_read> mine;
        {
            std::lock_guard<std::mutex> lock(m);
            for (size_t k = 0; k < reads.size(); k++) {
                const int w = (int) (k % (size_t) (n + 1));
                if (w == n) {
                    mine.push_back(reads[k]);
                } else {
                    work[w].push_back(reads[k]);
                }
            }
            pending = n;
            ok = true;
            gen++;
        }
        cv.notify_all();
        const bool r = mine.empty() || ggml_vk_disk_read(mine, piece, ggml_vk_disk_decode_qd());
        std::unique_lock<std::mutex> lock(m);
        cv_done.wait(lock, [&] { return pending == 0; });
        return ok && r;
    }
};

// One job of the host thread, in the order the GPU reaches them.
struct vk_disk_job {
    int kind = 0;               // 0: decode request of one layer, 1: prefill tensor
    uint32_t seq = 0;           // decode: request number written by expert_disk_request.comp
    uint32_t n_exp = 0;
    int nt = 0;
    vk_disk_file * f[3] = {};   // decode: file of each disk tensor (null: not on disk)
    uint64_t off[3] = {};       // file offset of expert 0 / of the tensor
    size_t eb[3] = {};          // decode: bytes per expert
    uint8_t * dst[3] = {};      // decode: staging region (miss m at m * eb) / prefill: pinned slot (dst[0])
    size_t size = 0;            // prefill: tensor bytes
    size_t skip = 0;            // prefill: tensor start inside the pinned slot (aligned unbuffered read)
    bool skip_aligned = false;
    bool partial = false;       // prefill: read only `runs` (first expert, count) of eb bytes each
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    size_t peb = 0;             // prefill: bytes per expert of a partial read
    uint64_t wait_copy = 0;     // prefill: transfer copy that read the pinned slot last
    uint64_t signal = 0;        // prefill: value of vk_disk_io::sem when the slot holds the tensor
    vk_buffer keep;             // destination buffer, kept alive until the job ran
};

struct vk_disk_io {
    vk_device device;
    vk_buffer chan_req;         // expert_disk_request.comp channel: GPU -> host (request)
    vk_buffer chan_rep;         // host -> GPU (reply)
    vk_buffer stage;            // decode staging, device-uncached host memory
    std::vector<vk_buffer> stage_retired;
    uint32_t seq = 0;
    uint32_t timeouts_seen = 0;
    uint32_t max_spin = 0;
    // prefill
    std::vector<vk_buffer> pin; // pinned ring
    std::vector<uint64_t> pin_last;
    int pin_next = 0;
    vk::Semaphore sem;          // timeline, signaled by the thread
    uint64_t sem_value = 0;
    vk::Semaphore copy_sem;     // ggml_backend_vk_context::expf_copy_sem
    // thread
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    std::deque<vk_disk_job> jobs;
    bool stop = false;
    std::atomic<bool> quit{false};
    // statistics (GGML_VK_EXPERTS_DISK_STATS)
    std::atomic<uint64_t> st_req{0}, st_exp{0}, st_bytes{0}, st_io_ns{0}, st_pf{0}, st_pf_bytes{0}, st_pf_ns{0};
    uint64_t st_calls = 0;          // decode jobs seen (with or without misses)
    int pf_n = 0;                   // prefill statistics window (thread only)
    uint64_t pf_read_ns = 0, pf_wait_ns = 0, pf_bytes = 0;
    std::chrono::steady_clock::time_point pf_t0;
    uint64_t st_last[4] = {};       // req, exp, bytes, io_ns at the last periodic report
    std::string name;
    std::unique_ptr<vk_disk_pool> pool;

    ~vk_disk_io();
};

static void ggml_vk_disk_job_decode(vk_disk_io * io, const vk_disk_job & job) {
    volatile uint32_t * ch = (volatile uint32_t *) io->chan_req->ptr;
    volatile uint32_t * rp = (volatile uint32_t *) io->chan_rep->ptr;
    const uint32_t seq = job.seq;
    // periodic statistics (the server is usually stopped before the destructor prints its totals)
    static const bool stats = getenv("GGML_VK_EXPERTS_DISK_STATS") != nullptr;
    if (stats && ++io->st_calls % 1024 == 0) {
        const uint64_t r = io->st_req, e = io->st_exp, b = io->st_bytes, ns = io->st_io_ns;
        const double dr = (double) (r - io->st_last[0]), de = (double) (e - io->st_last[1]);
        const double db = (double) (b - io->st_last[2]), dns = (double) (ns - io->st_last[3]);
        GGML_LOG_INFO("ggml_vulkan: %s: disk tier: last 1024 layer calls: %.0f with misses, %.0f experts, %.1f MiB, read %.1f ms "
                      "(%.3f ms per request, %.3f ms per expert, %.2f GB/s)\n", io->name.c_str(), dr, de, db / 1048576.0, dns / 1e6,
                      dr > 0 ? dns / 1e6 / dr : 0.0, de > 0 ? dns / 1e6 / de : 0.0, dns > 0 ? db / dns : 0.0);
        static std::atomic<uint64_t> bounce_last{0};
        const uint64_t bn = vk_disk_bounce_ns.load();
        GGML_LOG_INFO("ggml_vulkan: %s: disk tier: bounce copies (all devices, decode and prefill) since the last report: %.1f ms\n",
                      io->name.c_str(), (bn - bounce_last.exchange(bn)) / 1e6);
        io->st_last[0] = r; io->st_last[1] = e; io->st_last[2] = b; io->st_last[3] = ns;
    }
    // wait until the GPU posts this request or passes it (a layer without misses does not wait)
    uint32_t spins = 0;
    for (;;) {
        const uint32_t end = ch[0];
        if (end == seq) {
            break;
        }
        if ((int32_t) (end - seq) > 0) {
            return;
        }
        if (io->quit.load(std::memory_order_relaxed)) {
            return;
        }
        if (++spins < 4096) {
            YIELD();
        } else {
            std::this_thread::yield();
        }
    }
    const uint32_t nm = std::min<uint32_t>((uint32_t) ch[17], GGML_VK_EXPERT_IDS_MAX);
    uint32_t ex[GGML_VK_EXPERT_IDS_MAX];
    for (uint32_t m = 0; m < nm; m++) {
        ex[m] = ch[18 + m];
    }
    if (ch[16] != seq || nm == 0) {
        // the GPU wrote the next request meanwhile: this one had no misses
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<vk_disk_read> reads;
    reads.reserve((size_t) nm * job.nt);
    for (uint32_t m = 0; m < nm; m++) {
        if (ex[m] >= job.n_exp) {
            continue;
        }
        for (int t = 0; t < job.nt; t++) {
            if (job.f[t] != nullptr) {
                reads.push_back({ job.f[t], job.off[t] + (uint64_t) ex[m] * job.eb[t], job.eb[t], job.dst[t] + (size_t) m * job.eb[t] });
            }
        }
    }
    size_t bytes = 0;
    for (const auto & r : reads) {
        bytes += r.size;
    }
    if (!(io->pool ? io->pool->run(reads) : ggml_vk_disk_read(reads, ggml_vk_disk_decode_piece(), ggml_vk_disk_decode_qd()))) {
        GGML_ABORT("ggml_vulkan: %s: disk tier read failed", io->name.c_str());
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    rp[0] = seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    io->st_req++;
    io->st_exp += nm;
    io->st_bytes += bytes;
    io->st_io_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    const uint32_t to = ch[2];
    if (to != io->timeouts_seen) {
        GGML_ABORT("ggml_vulkan: %s: the GPU stopped waiting for the disk tier (%u timeouts); raise GGML_VK_EXPERTS_DISK_SPIN",
                   io->name.c_str(), to);
    }
}

static void ggml_vk_disk_job_prefill(vk_disk_io * io, const vk_disk_job & job) {
    // statistics: time spent waiting for a free pinned slot, reading, and between jobs (no job queued)
    static const bool stats = getenv("GGML_VK_EXPERTS_DISK_STATS") != nullptr;
    using clk = std::chrono::steady_clock;
    const auto tw = clk::now();
    if (job.wait_copy != 0) {
        vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 1, &io->copy_sem, &job.wait_copy };
        if (io->quit.load()) {
            // the copy that read the slot may never be waited for at shutdown: bound the wait and skip the read
            const vk::Result r = io->device->device.waitSemaphores(swi, 100000000ull); // 100 ms
            if (r == vk::Result::eTimeout) {
                // still signal below: the queued copy waits for this value and cleanup waits for the copy
                GGML_LOG_WARN("ggml_vulkan: %s: disk tier: pinned slot copy did not finish at shutdown\n", io->name.c_str());
            } else {
                VK_CHECK(r, "disk tier pinned slot");
            }
        } else {
            VK_CHECK(io->device->device.waitSemaphores(swi, UINT64_MAX), "disk tier pinned slot");
        }
    }
    if (stats) {
        const auto tr = clk::now();
        if (io->pf_n == 0) {
            io->pf_t0 = tw;
        }
        io->pf_wait_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(tr - tw).count();
    }
    if (!io->quit.load()) {
        const auto t0 = std::chrono::steady_clock::now();
        // unbuffered: read the 4 KiB-aligned window straight into the pinned slot (the copy to VRAM starts at
        // job.skip, see ggml_vk_disk_prefill_skip); otherwise the exact range
        std::vector<vk_disk_read> rds;
        if (job.partial) {
            // only the experts missing from the decode cache; the gaps are filled from the cache on the GPU.
            // Aligned windows may spill < 4 KiB into a neighbouring (cached) expert, which the gather overwrites.
            for (const auto & r : job.runs) {
                const uint64_t foff = job.off[0] + (uint64_t) r.first * job.peb;
                const size_t n = (size_t) r.second * job.peb;
                vk_disk_read rd{ job.f[0], foff, n, job.dst[0] + job.skip + (size_t) r.first * job.peb };
                if (job.skip_aligned) {
                    const uint64_t a0 = foff - job.skip;
                    const size_t len = (size_t) ((job.skip + n + 4095) & ~(size_t) 4095);
                    if (job.f[0]->size != 0 && a0 + len <= job.f[0]->size) {
                        rd = { job.f[0], a0, len, job.dst[0] + (size_t) r.first * job.peb, true };
                    }
                }
                rds.push_back(rd);
            }
        } else {
            vk_disk_read rd{ job.f[0], job.off[0], job.size, job.dst[0] };
            if (job.skip_aligned) {
                rd.off = job.off[0] - job.skip;
                rd.size = (size_t) ((job.skip + job.size + 4095) & ~(size_t) 4095);
                rd.aligned = true;
            }
            rds.push_back(rd);
        }
        size_t bytes_read = 0;
        for (const auto & rd : rds) {
            bytes_read += rd.size;
        }
        static const int qd = (int) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_QD", 8, 1, 64);
        if (!ggml_vk_disk_read(rds, 8u << 20, qd)) {
            GGML_ABORT("ggml_vulkan: %s: disk tier read failed", io->name.c_str());
        }
        io->st_pf++;
        io->st_pf_bytes += bytes_read;
        const uint64_t rns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        io->st_pf_ns += rns;
        if (stats) {
            io->pf_read_ns += rns;
            io->pf_bytes += bytes_read;
            if (++io->pf_n == 48) {
                const double wall = std::chrono::duration<double, std::milli>(clk::now() - io->pf_t0).count();
                GGML_LOG_INFO("ggml_vulkan: %s: disk tier prefill: last 48 tensors, %.0f MiB in %.0f ms wall: read %.0f ms (%.2f GB/s while reading), "
                              "waiting for a pinned slot %.0f ms, no job queued %.0f ms -> %.2f GB/s overall\n", io->name.c_str(),
                              io->pf_bytes / 1048576.0, wall, io->pf_read_ns / 1e6, io->pf_read_ns ? io->pf_bytes / (double) io->pf_read_ns : 0.0,
                              io->pf_wait_ns / 1e6, wall - io->pf_read_ns / 1e6 - io->pf_wait_ns / 1e6, io->pf_bytes / (wall * 1e6));
                io->pf_n = 0;
                io->pf_read_ns = io->pf_wait_ns = 0;
                io->pf_bytes = 0;
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    vk::SemaphoreSignalInfo ssi{ io->sem, job.signal };
    // vk::Device::signalSemaphore returns void in vulkan-hpp: check the C result
    VK_CHECK(static_cast<vk::Result>(vkSignalSemaphore(io->device->device, &static_cast<const VkSemaphoreSignalInfo &>(ssi))),
             "disk tier prefill signal");
}

static void ggml_vk_disk_thread(vk_disk_io * io) {
    for (;;) {
        vk_disk_job job;
        {
            std::unique_lock<std::mutex> lock(io->m);
            io->cv.wait(lock, [&] { return io->stop || !io->jobs.empty(); });
            if (io->jobs.empty()) {
                return;
            }
            job = std::move(io->jobs.front());
            io->jobs.pop_front();
        }
        try {
            if (job.kind == 0) {
                ggml_vk_disk_job_decode(io, job);
            } else {
                ggml_vk_disk_job_prefill(io, job);
            }
        } catch (const std::exception & e) {
            GGML_ABORT("ggml_vulkan: %s: disk tier host thread failed: %s", io->name.c_str(), e.what());
        } catch (...) {
            GGML_ABORT("ggml_vulkan: %s: disk tier host thread failed", io->name.c_str());
        }
    }
}

vk_disk_io::~vk_disk_io() {
    {
        std::lock_guard<std::mutex> lock(m);
        stop = true;
    }
    // the device is idle: pending decode jobs will not see their request, prefill jobs only signal
    quit = true;
    cv.notify_all();
    if (th.joinable()) {
        th.join();
    }
    if (getenv("GGML_VK_EXPERTS_DISK_STATS") && (st_req > 0 || st_pf > 0)) {
        GGML_LOG_INFO("ggml_vulkan: %s: disk tier: decode %llu requests, %llu experts, %.1f MiB, %.1f ms reading; "
                      "prefill %llu tensors, %.1f MiB, %.1f ms reading\n", name.c_str(),
                      (unsigned long long) st_req.load(), (unsigned long long) st_exp.load(), st_bytes.load() / 1048576.0, st_io_ns.load() / 1e6,
                      (unsigned long long) st_pf.load(), st_pf_bytes.load() / 1048576.0, st_pf_ns.load() / 1e6);
    }
    if (sem) {
        device->device.destroySemaphore(sem);
    }
}

// Prefill read of a whole tensor: offset of the tensor inside its pinned slot. Unbuffered reads must start on a
// 4 KiB boundary; reading the aligned window straight into the slot avoids a bounce copy per piece.
static size_t ggml_vk_disk_prefill_skip(const vk_disk_file * f, uint64_t off, size_t size) {
    if (!ggml_vk_disk_unbuffered()) {
        return 0;
    }
    const uint64_t skip = off & 4095;
    const uint64_t end = (off - skip + skip + size + 4095) & ~(uint64_t) 4095;
    return f->size != 0 && end <= f->size ? (size_t) skip : SIZE_MAX;
}

static void ggml_vk_disk_push(vk_disk_io * io, vk_disk_job && job) {
    {
        std::lock_guard<std::mutex> lock(io->m);
        io->jobs.push_back(std::move(job));
    }
    io->cv.notify_one();
}

// System memory of an explicit kind (ggml_vk_create_buffer matches supersets): the channel and the decode staging
// use AMD device-coherent, device-uncached memory without HOST_CACHED and not VRAM through the BAR, as the
// channel probe did. In the host-cached variant the GPU did not see the reply (1M polls took ~1 ms).
// V174: out of device or host memory throws vk::OutOfDeviceMemoryError (the graph then fails with
// GGML_STATUS_ALLOC_FAILED and the server answers that request with an error); any other failure aborts.
static vk_buffer ggml_vk_disk_create_buffer(const char * tag, vk_device & device, size_t size) {
    const vk::MemoryPropertyFlags want = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                                         vk::MemoryPropertyFlagBits::eDeviceCoherentAMD | vk::MemoryPropertyFlagBits::eDeviceUncachedAMD;
    const vk::MemoryPropertyFlags avoid = vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostCached;
    vk_buffer buf = std::make_shared<vk_buffer_struct>();
    // fields the shared struct needs to free whatever was created if a later step throws
    buf->device = device;
    buf->size = size;
    buf->tag = tag;
    vk::BufferCreateInfo bci{ vk::BufferCreateFlags(), size,
                              vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
                              vk::SharingMode::eExclusive, 0, nullptr };
    try {
        buf->buffer = device->device.createBuffer(bci);
        const vk::MemoryRequirements req = device->device.getBufferMemoryRequirements(buf->buffer);
        const vk::PhysicalDeviceMemoryProperties mp = device->physical_device.getMemoryProperties();
        uint32_t idx = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount && idx == UINT32_MAX; i++) {
            const vk::MemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & want) == want && !(f & avoid)) {
                idx = i;
            }
        }
        if (idx == UINT32_MAX) {
            throw std::runtime_error("no device-uncached host memory type");
        }
        buf->memory_property_flags = mp.memoryTypes[idx].propertyFlags;
        buf->device_memory = device->device.allocateMemory({ req.size, idx });
        device->device.bindBufferMemory(buf->buffer, buf->device_memory, 0);
        buf->ptr = device->device.mapMemory(buf->device_memory, 0, VK_WHOLE_SIZE);
        buf->acct_size = (size_t) req.size;
        buf->acct_dev = bool(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eDeviceLocal);
        device->mem_stats.add(device->name, tag, buf->acct_dev, buf->acct_size);
    } catch (const std::exception & e) {
        if (buf->device_memory) {
            device->device.freeMemory(buf->device_memory);
            buf->device_memory = nullptr;
        }
        if (buf->buffer) {
            device->device.destroyBuffer(buf->buffer);
            buf->buffer = nullptr;
        }
        buf->size = 0; // nothing left to free
        const vk::SystemError * se = dynamic_cast<const vk::SystemError *>(&e);
        if (se != nullptr && (se->code() == vk::make_error_code(vk::Result::eErrorOutOfDeviceMemory) ||
                              se->code() == vk::make_error_code(vk::Result::eErrorOutOfHostMemory))) {
            GGML_LOG_ERROR("ggml_vulkan: %s: disk tier buffer (%s, %.1f MiB) allocation failed: %s; this graph fails\n",
                           device->name.c_str(), tag, size / 1048576.0, e.what());
            throw vk::OutOfDeviceMemoryError(e.what());
        }
        GGML_ABORT("ggml_vulkan: %s: disk tier buffer (%s) allocation failed: %s", device->name.c_str(), tag, e.what());
    }
    return buf;
}

static vk_disk_io * ggml_vk_disk_io_get(ggml_backend_vk_context * ctx) {
    if (ctx->disk_io) {
        return ctx->disk_io.get();
    }
    if (!ctx->device->coherent_memory) {
        GGML_ABORT("ggml_vulkan: %s: the disk tier needs VK_AMD_device_coherent_memory", ctx->name.c_str());
    }
    if (ctx->device->pipeline_expert_disk_request == nullptr) {
        GGML_ABORT("ggml_vulkan: %s: the disk tier needs expert_disk_request (workgroup or shared memory limits)", ctx->name.c_str());
    }
    auto io = std::make_shared<vk_disk_io>();
    io->device = ctx->device;
    io->name = ctx->name;
    io->chan_req = ggml_vk_disk_create_buffer("disk_channel", ctx->device, 4096);
    io->chan_rep = ggml_vk_disk_create_buffer("disk_channel", ctx->device, 4096);
    for (int i = 0; i < 1024; i++) {
        ((volatile uint32_t *) io->chan_req->ptr)[i] = 0;
        ((volatile uint32_t *) io->chan_rep->ptr)[i] = 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    io->max_spin = (uint32_t) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_SPIN", 1000000, 1000, 100000000);
    vk::SemaphoreTypeCreateInfo tci{ vk::SemaphoreType::eTimeline, 0 };
    vk::SemaphoreCreateInfo ci{};
    ci.setPNext(&tci);
    io->sem = ctx->device->device.createSemaphore(ci);
    {
        const int n = (int) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_THREADS", 4, 1, 64);
        if (n > 1) {
            io->pool = std::make_unique<vk_disk_pool>(n - 1);
        }
    }
    io->th = std::thread(ggml_vk_disk_thread, io.get());
    GGML_LOG_INFO("ggml_vulkan: %s: disk tier of MoE experts: host thread started, channel memory flags %s\n",
                  ctx->name.c_str(), vk::to_string(io->chan_req->memory_property_flags).c_str());
    ctx->disk_io = io;
    return io.get();
}

// Free staging buffers retired on growth once no submitted or recorded work can use them. Recorded dispatches
// hold raw Vulkan handles, so only the synchronize point (after the fence) is safe; queued host jobs keep their
// own reference to the buffer they read.
static void ggml_vk_disk_stage_retired_clear(vk_disk_io * io) {
    std::lock_guard<std::mutex> lock(io->m);
    io->stage_retired.clear();
}

// Decode staging: room for `bytes`, device-uncached so no GPU cache keeps an older layer's experts.
// V174: created once at the size of the largest disk layer (at the first decode step that reads a disk layer; the
// warm-up routes all experts and takes the prefill path), so it no longer grows at the first larger layer while
// the old buffer waits for the next synchronize. If the creation
// fails, the old buffer stays and the error goes up (ggml_vk_disk_create_buffer). GGML_VK_DISK_STAGE_FAIL=1 fails
// the creation as out of device memory (a test hook, see ggml_vk_fail_hook_armed).
static vk_buffer ggml_vk_disk_stage(ggml_backend_vk_context * ctx, vk_disk_io * io, size_t bytes) {
    if (!io->stage || io->stage->size < bytes) {
        static const bool fail_hook = [] {
            const char * e = getenv("GGML_VK_DISK_STAGE_FAIL");
            return e != nullptr && atoi(e) != 0;
        }();
        size_t want = bytes;
        {
            std::lock_guard<std::mutex> lock(vk_disk_mutex);
            want = std::max(want, vk_disk_stage_max);
        }
        want = ggml_vk_align_size(want, 1u << 20);
        if (fail_hook && ggml_vk_fail_hook_armed()) {
            GGML_LOG_ERROR("ggml_vulkan: %s: disk tier decode staging: injected allocation failure of %.1f MiB "
                           "(GGML_VK_DISK_STAGE_FAIL)\n", ctx->name.c_str(), want / 1048576.0);
            throw vk::OutOfDeviceMemoryError("injected by GGML_VK_DISK_STAGE_FAIL");
        }
        vk_buffer st = ggml_vk_disk_create_buffer("disk_stage", ctx->device, want);
        if (io->stage) {
            std::lock_guard<std::mutex> lock(io->m);
            io->stage_retired.push_back(io->stage);
        }
        io->stage = std::move(st);
        GGML_LOG_INFO("ggml_vulkan: %s: disk tier decode staging: %.1f MiB, memory flags %s\n", ctx->name.c_str(),
                      io->stage->size / 1048576.0, vk::to_string(io->stage->memory_property_flags).c_str());
    }
    return io->stage;
}
