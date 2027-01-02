// R200: the results of a decode graph and its end reach the host through coherent memory.
//
// HIP on Windows makes the host wait for them: an "async" copy to pageable memory blocks until the graph has ended, each
// copy is a DMA command behind it, and hipStreamSynchronize returns 45-180 us after the last kernel. Here a kernel writes
// small results into pinned memory, a second one sets a mark, and the host reads the mark. HIP still learns of the end by
// itself, but later; what goes around the stream of the context (the copies of the buffer interface) asks it first, see
// ggml_cuda_settle.
// GGML_CUDA_MEMORY_SYNC=0 turns it off
#if defined(GGML_USE_HIP)

// R200: hipStreamQuery submits too, but by a marker that the thread of HIP waits for: it turns the next launches into
// commands only when the device has ended all before them, 0.15-0.25 ms of idle device. The record of an event submits
// without a wait, and the next work starts 0-0.1 ms after the end. GGML_HIP_SUBMIT_EVENT=0 goes back to the query
static bool ggml_cuda_submit_by_event() {
    static const bool on = [] {
        const char * env = getenv("GGML_HIP_SUBMIT_EVENT");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

void ggml_cuda_submit(cudaStream_t stream) {
    if (!ggml_cuda_submit_by_event()) {
        (void) hipStreamQuery(stream);
        (void) hipGetLastError();  // not ready
        return;
    }
    static thread_local hipEvent_t events[GGML_CUDA_MAX_DEVICES] = {};
    hipDevice_t dev = 0;
    CUDA_CHECK(hipStreamGetDevice(stream, &dev));
    GGML_ASSERT(dev >= 0 && dev < GGML_CUDA_MAX_DEVICES);
    if (events[dev] == nullptr) {
        const int before = ggml_cuda_get_device();
        ggml_cuda_set_device(dev);
        CUDA_CHECK(hipEventCreateWithFlags(&events[dev], hipEventDisableTiming));
        ggml_cuda_set_device(before);
    }
    CUDA_CHECK(hipEventRecord(events[dev], stream));
}

static __global__ void k_pad() {}

static void ggml_cuda_submit_behind_pad(cudaStream_t stream) {
    if (!ggml_cuda_submit_by_event()) {
        return;
    }
    k_pad<<<1, 1, 0, stream>>>();
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_submit(stream);
}

static bool ggml_cuda_memory_sync_enabled() {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_MEMORY_SYNC");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// one block. It sets the mark behind its words: another submission for the mark alone would start 35 us later
static __global__ void k_d2h_copy(const uint32_t * __restrict__ src, uint32_t * __restrict__ stage, const int n, uint32_t * mark, const uint32_t seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        stage[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(mark, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

static __global__ void k_d2h_mark(uint32_t * mark, const uint32_t seq) {
    __hip_atomic_store(mark, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Work behind it is on the device already and starts 4 us after the host has set the word, where a launch takes 0.2 ms
static __global__ void k_gate(const uint32_t * go, const uint32_t seq, const uint64_t timeout_ticks) {
    const uint64_t t0 = wall_clock64();
    while ((int32_t) (__hip_atomic_load(go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0 && wall_clock64() - t0 < timeout_ticks) {
        __builtin_amdgcn_s_sleep(1);
    }
}

static constexpr size_t GGML_CUDA_D2H_RING  = 256*1024;
static constexpr size_t GGML_CUDA_D2H_MARK  = 256;        // bytes at the start of the ring: [0] the mark, [16] the gate
static constexpr size_t GGML_CUDA_D2H_MAX   = 32*1024;
static constexpr int64_t GGML_CUDA_MARK_SPIN_US = 50000;  // longer waits are left to HIP

// contexts whose last wait went through a mark
static std::mutex ggml_cuda_behind_mutex;
static std::vector<ggml_backend_cuda_context *> ggml_cuda_behind;

static bool ggml_cuda_d2h_ring(ggml_backend_cuda_context & ctx) {
    if (ctx.d2h_ring == nullptr && !ctx.d2h_failed) {
        void * p = nullptr;
        if (hipHostMalloc(&p, GGML_CUDA_D2H_RING, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            (void) hipGetLastError();
            ctx.d2h_failed = true;
            return false;
        }
        memset(p, 0, GGML_CUDA_D2H_MARK);
        ctx.d2h_ring = (char *) p;
        ctx.d2h_off  = GGML_CUDA_D2H_MARK;
    }
    return ctx.d2h_ring != nullptr;
}

// the work that wrote them has ended: the results go where they were asked for
static void ggml_cuda_d2h_deliver(ggml_backend_cuda_context & ctx, std::vector<ggml_backend_cuda_context::d2h_item> & items) {
    for (const auto & it : items) {
        memcpy(it.dst, it.stage, it.size);
    }
    items.clear();
    if (ctx.d2h_items.empty() && ctx.gate_items.empty()) {
        ctx.d2h_off = GGML_CUDA_D2H_MARK;
    }
}

// behind the work of the context that has been launched so far
static void ggml_cuda_mark_end(ggml_backend_cuda_context & ctx, cudaStream_t s) {
    ggml_cuda_set_device(ctx.device);
    k_d2h_mark<<<1, 1, 0, s>>>((uint32_t *) ctx.d2h_ring, ++ctx.mark_seq);
    CUDA_CHECK(cudaGetLastError());
    ctx.mark_uses = ctx.n_uses;
}

// false: HIP was asked, since it took long
static bool ggml_cuda_wait_mark(ggml_backend_cuda_context & ctx, cudaStream_t s, uint32_t seq) {
    const uint32_t * mark = (const uint32_t *) ctx.d2h_ring;
    const auto       done = [&] { return (int32_t) (__atomic_load_n(mark, __ATOMIC_ACQUIRE) - seq) >= 0; };
    for (const int64_t t0 = ggml_time_us(); !done();) {
        for (int i = 0; i < 64 && !done(); ++i) {
            _mm_pause();
        }
        if (!done() && ggml_time_us() - t0 > GGML_CUDA_MARK_SPIN_US) {
            CUDA_CHECK(cudaStreamSynchronize(s));
            return false;
        }
    }
    return true;
}

static void ggml_cuda_flush(ggml_backend_cuda_context & ctx) {
    ggml_backend_cuda_context * other = ctx.share != nullptr ? ctx.share->owner : nullptr;
    if (ctx.unflushed || (other != nullptr && other->unflushed)) {
        ctx.unflushed = false;
        if (other != nullptr) {
            other->unflushed = false;
        }
        ggml_cuda_submit(ctx.stream_if_any());
    }
}

// R228: whether all that was launched has ended; does not wait. hipStreamQuery says "not ready" long after the end
static bool ggml_backend_cuda_idle(ggml_backend_t backend) {
    auto & ctx = *(ggml_backend_cuda_context *) backend->context;
    cudaStream_t s = ctx.stream_if_any();
    if (s == nullptr) {
        return true;
    }
    if (ctx.gated || !ggml_cuda_memory_sync_enabled() || !ggml_cuda_d2h_ring(ctx)) {
        return false;
    }
    if (ctx.async_host_stage_open) {
        if (cudaStreamQuery(s) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ctx.async_host_stage_open = false;
    }
    if (ctx.mark_uses != ctx.n_uses) {
        ggml_cuda_mark_end(ctx, s);  // the next wait uses it too
        ctx.unflushed = true;
    }
    ggml_cuda_flush(ctx);
    return (int32_t) (__atomic_load_n((const uint32_t *) ctx.d2h_ring, __ATOMIC_ACQUIRE) - ctx.mark_seq) >= 0;
}

// false: a graph behind a gate is still to run
static bool ggml_cuda_wait_end(ggml_backend_cuda_context & ctx) {
    cudaStream_t s = ctx.stream_if_any();
    if (s == nullptr) {
        return true;
    }
    if (!ggml_cuda_memory_sync_enabled() || !ggml_cuda_d2h_ring(ctx)) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        ctx.async_host_stage_open = false;
        return true;
    }
    if (ctx.async_host_stage_open && !ctx.gated) {
        // without it the buffers of a prompt went to the experts of NemoChonk while the hidden rows were still being copied from there
        CUDA_CHECK(cudaStreamSynchronize(s));
        ctx.async_host_stage_open = false;
    }
    if (ctx.mark_uses != ctx.n_uses) {
        ggml_cuda_mark_end(ctx, s);
        ctx.unflushed = true;
    }
    ggml_cuda_flush(ctx);
    if (ctx.gated) {
        // what stands before the gate
        (void) ggml_cuda_wait_mark(ctx, s, ctx.gate_mark);
        ggml_cuda_d2h_deliver(ctx, ctx.gate_items);
        return false;
    }
    if (ggml_cuda_wait_mark(ctx, s, ctx.mark_seq) && !ctx.hip_behind) {
        std::lock_guard<std::mutex> lock(ggml_cuda_behind_mutex);
        ctx.hip_behind = true;
        ggml_cuda_behind.push_back(&ctx);
    }
    ggml_cuda_d2h_deliver(ctx, ctx.d2h_items);
    return true;
}
// Before work that does not go through the stream of a context, like a copy on another stream: HIP flushes the caches of
// the device when it sees the end of the kernels
static void ggml_cuda_gate_open(ggml_backend_cuda_context & ctx);

static void ggml_cuda_settle(int device) {
    if (!ggml_cuda_memory_sync_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_behind_mutex);
    for (size_t i = 0; i < ggml_cuda_behind.size();) {
        ggml_backend_cuda_context & ctx = *ggml_cuda_behind[i];
        if (ctx.device != device) {
            ++i;
            continue;
        }
        if (ctx.gated) {
            ggml_cuda_gate_open(ctx);  // the graph behind it runs with the wrong input, its caller learns that from the patch
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream_if_any()));
        ctx.hip_behind = false;
        ggml_cuda_behind[i] = ggml_cuda_behind.back();
        ggml_cuda_behind.pop_back();
    }
}

static void ggml_cuda_host_io_free(ggml_backend_cuda_context & ctx) {
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_behind_mutex);
        ggml_cuda_behind.erase(std::remove(ggml_cuda_behind.begin(), ggml_cuda_behind.end(), &ctx), ggml_cuda_behind.end());
    }
    if (ctx.d2h_ring != nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFreeHost(ctx.d2h_ring));
        ctx.d2h_ring = nullptr;
    }
}

// The bytes are at dst after a synchronize of the backend, not after an event, and only one thread may ask: for the results of
// a decode, see ggml_backend_cuda_get_result_async. false: the caller copies through HIP
static bool ggml_cuda_get_small(ggml_backend_cuda_context & ctx, const char * src, void * dst, size_t size) {
    if (!ggml_cuda_memory_sync_enabled() || size == 0 || size > GGML_CUDA_D2H_MAX || size % 4 != 0 || (uintptr_t) src % 4 != 0 ||
            !ggml_cuda_d2h_ring(ctx)) {
        return false;
    }
    if (ctx.d2h_off + size > GGML_CUDA_D2H_RING) {
        ggml_cuda_wait_end(ctx);
    }
    if (ctx.d2h_off + size > GGML_CUDA_D2H_RING) {
        return false;  // results before a gate
    }
    char * stage = ctx.d2h_ring + ctx.d2h_off;
    ctx.d2h_off  = GGML_PAD(ctx.d2h_off + size, 64);
    const int n  = (int) (size / 4);
    ggml_cuda_set_device(ctx.device);
    k_d2h_copy<<<1, 512, 0, ctx.stream()>>>((const uint32_t *) src, (uint32_t *) stage, n, (uint32_t *) ctx.d2h_ring, ++ctx.mark_seq);
    CUDA_CHECK(cudaGetLastError());
    ctx.mark_uses = ctx.n_uses;
    ctx.unflushed = true;
    ctx.d2h_items.push_back({ stage, dst, size });
    return true;
}

// a copy inside one device in the order of the stream
static bool ggml_cuda_copy_small(ggml_backend_cuda_context & ctx, const void * src, void * dst, size_t size) {
    ggml_cuda_set_device(ctx.device);
    if (!ggml_cuda_memory_sync_enabled() || !ggml_cuda_copy_by_kernel(ctx.stream(), dst, src, size)) {
        return false;
    }
    ctx.unflushed = true;
    return true;
}
static void ggml_cuda_gate_open(ggml_backend_cuda_context & ctx) {
    __atomic_store_n((uint32_t *) ctx.d2h_ring + 16, ctx.gate_seq, __ATOMIC_RELEASE);
    ctx.gated = false;
    ctx.gate_stages.clear();
    ctx.d2h_items.insert(ctx.d2h_items.begin(), ctx.gate_items.begin(), ctx.gate_items.end());
    ctx.gate_items.clear();
}

// The next graph waits for ggml_backend_cuda_gate_open: the caller launches it while the one before it still runs, although
// one of its inputs is a result of that one. A wait for the backend then ends with the work before the gate.
// Only after a graph that was launched kernel by kernel, and for a short one like it: HIP begins with a captured graph only
// when the gate is open, and nothing may wait for the device in between, not even a free
static bool ggml_backend_cuda_gate_begin(ggml_backend_t backend) {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_GATE");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!on || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    if (!ggml_cuda_memory_sync_enabled() || !ctx.replayed || ctx.gated || !ggml_cuda_d2h_ring(ctx) ||
            (ctx.h2d_ring != nullptr && ctx.h2d_ring_off + 1024*1024 > ctx.h2d_ring_cap)) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    const bool   marked = ctx.mark_uses == ctx.n_uses;
    cudaStream_t s      = ctx.stream();
    if (!marked) {
        ggml_cuda_mark_end(ctx, s);
    }
    static uint64_t ticks[GGML_CUDA_MAX_DEVICES] = {};
    if (ticks[ctx.device] == 0) {
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ctx.device) != hipSuccess || khz <= 0) {
            (void) hipGetLastError();
            khz = 100000;
        }
        ticks[ctx.device] = (uint64_t) khz * 500;  // 0.5 s
    }
    ctx.gate_mark = ctx.mark_seq;
    ctx.gate_items.swap(ctx.d2h_items);
    k_gate<<<1, 1, 0, s>>>((const uint32_t *) ctx.d2h_ring + 16, ++ctx.gate_seq, ticks[ctx.device]);
    CUDA_CHECK(cudaGetLastError());
    ctx.gated     = true;
    ctx.unflushed = true;
    return true;
}

// An input of the graph behind the gate, by its address on the host, has another value now
static bool ggml_backend_cuda_gate_patch(ggml_backend_t backend, const void * src) {
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    bool found = false;
    for (const auto & it : ctx.gate_stages) {
        if (ctx.gated && it.src == src) {
            memcpy(it.stage, src, it.size);
            found = true;
        }
    }
    return found;
}

static void ggml_backend_cuda_gate_open(ggml_backend_t backend) {
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    if (ctx.gated) {
        ggml_cuda_flush(ctx);
        ggml_cuda_gate_open(ctx);
    }
}

#else

void ggml_cuda_submit(cudaStream_t stream) {
    (void) cudaStreamQuery(stream);
}

static bool ggml_backend_cuda_gate_begin(ggml_backend_t) { return false; }
static bool ggml_backend_cuda_gate_patch(ggml_backend_t, const void *) { return false; }
static void ggml_backend_cuda_gate_open(ggml_backend_t) {}
static void ggml_cuda_flush(ggml_backend_cuda_context &) {}
static bool ggml_backend_cuda_idle(ggml_backend_t) { return false; }
static bool ggml_cuda_wait_end(ggml_backend_cuda_context & ctx) {
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    return true;
}
static void ggml_cuda_settle(int) {}
static void ggml_cuda_host_io_free(ggml_backend_cuda_context &) {}
static bool ggml_cuda_get_small(ggml_backend_cuda_context &, const char *, void *, size_t) { return false; }
static bool ggml_cuda_copy_small(ggml_backend_cuda_context &, const void *, void *, size_t) { return false; }

#endif

void ggml_backend_cuda_context::take_stream() {
#if defined(GGML_USE_HIP)
    ggml_backend_cuda_context * other = share->owner;
    if (other != nullptr) {
        other->launcher.wait();
        if (other->gated) {
            ggml_cuda_gate_open(*other);
        }
        if (other->d2h_ring != nullptr && other->mark_uses != other->n_uses) {
            ggml_cuda_mark_end(*other, share->stream);
        }
        unflushed        = true;
        other->unflushed = false;
    }
#endif
    share->owner = this;
}

// HIP collects launches; what was launched so far starts now
static void ggml_backend_cuda_flush(ggml_backend_t backend) {
    ggml_cuda_flush(*(ggml_backend_cuda_context *) backend->context);
}

// The contexts must not work at the same time in two threads. GGML_CUDA_SHARE_STREAM=0 leaves them their own queues.
// R228: a backend that shares a queue already moves to that of `other`; nothing of its work is under way then
static bool ggml_backend_cuda_share_stream(ggml_backend_t backend, ggml_backend_t other) {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_SHARE_STREAM");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!on || !ggml_backend_is_cuda(backend) || !ggml_backend_is_cuda(other)) {
        return false;
    }
    auto * ctx   = (ggml_backend_cuda_context *) backend->context;
    auto * ctx_o = (ggml_backend_cuda_context *) other->context;
    if (ctx == ctx_o || ctx->device != ctx_o->device) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    if (ctx->share != nullptr) {
        if (ctx->share == ctx_o->share) {
            return true;
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_if_any()));
        if (ctx->share->owner == ctx) {
            ctx->share->owner = nullptr;
        }
        ctx->share = nullptr;
    }
    if (ctx_o->share == nullptr) {
        auto share    = std::make_shared<ggml_cuda_stream_share>();
        share->stream = ctx_o->stream(ctx_o->device, 0);
        share->owner  = ctx_o;
        ctx_o->streams[ctx_o->device][0] = nullptr;
        ctx_o->share  = std::move(share);
    }
    if (cudaStream_t & own = ctx->streams[ctx->device][0]; own != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(own));
        CUDA_CHECK(cudaStreamDestroy(own));
        own = nullptr;
    }
    ctx->share = ctx_o->share;
    return true;
}
