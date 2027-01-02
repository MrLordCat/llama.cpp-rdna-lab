// D145: device front-end keepalive. Default on once graphs run on two or more devices
// (period 50 us); GGML_HIP_KEEPALIVE_US=<period> overrides, GGML_HIP_KEEPALIVE_US=0
// disables. A single-device run never starts the thread.
// On two RX 9070 XT (Windows, ROCm 10.2, driver 26.11.2) a device that receives no
// command for a few milliseconds runs the next graph of small kernels 15-20% slower
// (probe: 13.8 -> 16.4 ms). A layer split leaves each device idle for half of every
// decode token. Submitting an empty kernel every 20-100 us during that idle time keeps
// the stage at 14.0 ms; 500 us or more, or only the last millisecond, does not help.
// While any graph was computed within GGML_HIP_KEEPALIVE_WINDOW_MS (default 50), a host
// thread launches an empty kernel on a private stream of every device that computed.
// R172: the kernels queued per device are capped (GGML_HIP_KEEPALIVE_MAX_QUEUED, default 256 = 12.8 ms of periods;
// 0 = no cap). A busy device does not run them, so every period queued one more: ~4000 behind a 200 ms prompt
// ubatch. hipFree drains the device first, and the first decode token after a 64K prompt, which frees the prompt
// scheduler's buffers, waited 20 + 26 ms for the two backlogs. A cap of one kernel in flight (stream query) removed
// that but cost Qwen3.8 11% decode: HIP reports a completion ~1 ms late, so the cadence fell to one per ms. Here an
// event is recorded every cap/4 launches and only read at the cap, which an idle device does not reach.
#if defined(GGML_USE_HIP)
#include <deque>
#include <thread>

static __global__ void ggml_cuda_keepalive_kernel() {}

struct ggml_cuda_keepalive {
    std::mutex             mutex;
    std::thread            thread;
    std::atomic<bool>      stop{false};
    std::atomic<int64_t>   last_us{0};
    std::atomic<uint32_t>  device_mask{0};
    int                    users = 0;
    int64_t                period_us = 0;
    int64_t                window_us = 0;

    static ggml_cuda_keepalive & get() {
        static ggml_cuda_keepalive instance;
        return instance;
    }

    struct dev_queue {
        cudaStream_t stream   = nullptr;
        uint64_t     launched = 0;  // kernels submitted
        uint64_t     done     = 0;  // kernels known to be complete
        std::deque<std::pair<cudaEvent_t, uint64_t>> marks;  // an event every mark_every launches, oldest first
        std::vector<cudaEvent_t> spare;
    };

    void run() {
        static const uint64_t max_queued = [] {
            const char * env = std::getenv("GGML_HIP_KEEPALIVE_MAX_QUEUED");
            return (env && env[0] != '\0') ? (uint64_t) std::strtoull(env, nullptr, 10) : (uint64_t) 256;
        }();
        // every 16 launches (one release fence per 0.8 ms) cost Qwen3.8 0.6% decode; every 64 is free
        const uint64_t mark_every = std::max<uint64_t>(1, max_queued / 4);
        dev_queue queues[GGML_CUDA_MAX_DEVICES];
        int64_t next_us = ggml_time_us();
        while (!stop.load(std::memory_order_relaxed)) {
            const int64_t now = ggml_time_us();
            if (now - last_us.load(std::memory_order_relaxed) > window_us) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                next_us = ggml_time_us();
                continue;
            }
            if (now < next_us) {
                std::this_thread::yield();
                continue;
            }
            next_us = now + period_us;
            const uint32_t mask = device_mask.load(std::memory_order_relaxed);
            for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES && dev < 32; ++dev) {
                if (!(mask & (1u << dev))) {
                    continue;
                }
                if (cudaSetDevice(dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    continue;
                }
                dev_queue & q = queues[dev];
                if (q.stream == nullptr &&
                        cudaStreamCreateWithFlags(&q.stream, cudaStreamNonBlocking) != cudaSuccess) {
                    (void) cudaGetLastError();
                    q.stream = nullptr;
                    continue;
                }
                if (max_queued > 0 && q.launched - q.done >= max_queued) {
                    // the completed marks, oldest first; without a mark, the stream itself
                    while (!q.marks.empty() && hipEventQuery(q.marks.front().first) == hipSuccess) {
                        q.done = q.marks.front().second;
                        q.spare.push_back(q.marks.front().first);
                        q.marks.pop_front();
                    }
                    if (q.marks.empty() && cudaStreamQuery(q.stream) == cudaSuccess) {
                        q.done = q.launched;
                    }
                    (void) cudaGetLastError();  // hipErrorNotReady
                    if (q.launched - q.done >= max_queued) {
                        continue;
                    }
                }
                ggml_cuda_keepalive_kernel<<<1, 1, 0, q.stream>>>();
                if (cudaGetLastError() != cudaSuccess) {
                    continue;
                }
                q.launched++;
                if (max_queued > 0 && q.launched % mark_every == 0) {
                    cudaEvent_t ev = nullptr;
                    if (!q.spare.empty()) {
                        ev = q.spare.back();
                        q.spare.pop_back();
                    } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                        (void) cudaGetLastError();
                        ev = nullptr;
                    }
                    if (ev != nullptr) {
                        if (cudaEventRecord(ev, q.stream) == cudaSuccess) {
                            q.marks.emplace_back(ev, q.launched);
                        } else {
                            (void) cudaGetLastError();
                            q.spare.push_back(ev);
                        }
                    }
                }
            }
        }
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
            dev_queue & q = queues[dev];
            if (q.stream != nullptr) {
                // teardown: errors are ignored
                (void) cudaSetDevice(dev);
                (void) cudaStreamSynchronize(q.stream);
                for (auto & m : q.marks) {
                    (void) cudaEventDestroy(m.first);
                }
                for (cudaEvent_t ev : q.spare) {
                    (void) cudaEventDestroy(ev);
                }
                (void) cudaStreamDestroy(q.stream);
            }
        }
    }

    // called from every graph compute; starts the thread on first use
    void touch(int device) {
        static const int64_t period = [] {
            const char * env = std::getenv("GGML_HIP_KEEPALIVE_US");
            return (env && env[0] != '\0') ? (int64_t) std::atoll(env) : (int64_t) 50;
        }();
        if (period <= 0 || device < 0 || device >= 32) {
            return;
        }
        last_us.store(ggml_time_us(), std::memory_order_relaxed);
        uint32_t mask = device_mask.load(std::memory_order_relaxed);
        if (!(mask & (1u << device))) {
            mask = device_mask.fetch_or(1u << device) | (1u << device);
        }
        // only a multi-device split leaves devices idle between their stages
        if ((mask & (mask - 1)) == 0) {
            return;
        }
        if (!thread.joinable()) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!thread.joinable() && users > 0) {
                period_us = period;
                const char * win = std::getenv("GGML_HIP_KEEPALIVE_WINDOW_MS");
                window_us = (win ? (int64_t) std::atoll(win) : 50) * 1000;
                stop = false;
                thread = std::thread([this] { run(); });
                GGML_LOG_INFO("%s: device keepalive every %lld us while active (window %lld ms)\n",
                    __func__, (long long) period_us, (long long) (window_us / 1000));
            }
        }
    }

    void add_user() {
        std::lock_guard<std::mutex> lock(mutex);
        users++;
    }

    // the last backend context stops the thread (never from a DLL unload path)
    void remove_user() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (--users > 0 || !thread.joinable()) {
                return;
            }
            stop = true;
            to_join = std::move(thread);
        }
        to_join.join();
        device_mask = 0;
    }
};
#endif

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
#if defined(GGML_USE_HIP)
    if (keepalive_registered) {
        ggml_cuda_keepalive::get().remove_user();
    }
#endif
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

#if defined(GGML_USE_HIP) && defined(GGML_HIP_D143_FP8_Q4K)
    // Release library handles and compact weight metadata while streams still exist.
    for (auto & state : d143_fp8_states) state.reset();
#endif

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (auto & e : q8_reuse) {
        if (e.buf != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamSynchronize(stream()));
            CUDA_CHECK(cudaFree(e.buf));
            e.buf = nullptr;
        }
    }
    if (rows_scratch != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(stream()));
        CUDA_CHECK(cudaFree(rows_scratch));
        rows_scratch = nullptr;
    }
    if (h2d_ring != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(stream()));
        CUDA_CHECK(cudaFreeHost(h2d_ring));
        h2d_ring = nullptr;
    }
    ggml_cuda_host_io_free(*this);
    for (auto & slot : async_host_stage_slots) {
        if (slot.pending && slot.destination_done != nullptr) {
            ggml_cuda_set_device(slot.destination_device);
            CUDA_CHECK(cudaEventSynchronize(slot.destination_done));
        }
        if (slot.source_ready != nullptr) {
            ggml_cuda_set_device(slot.source_device);
            CUDA_CHECK(cudaEventDestroy(slot.source_ready));
        }
        if (slot.destination_done != nullptr) {
            ggml_cuda_set_device(slot.destination_device);
            CUDA_CHECK(cudaEventDestroy(slot.destination_done));
        }
        if (slot.host != nullptr) {
            CUDA_CHECK(cudaFreeHost(slot.host));
        }
        if (slot.flag != nullptr) {
            CUDA_CHECK(cudaFreeHost(slot.flag));
        }
    }
    if (!d149_channels.empty()) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (auto & it : d149_channels) {
            auto & ch = *it.second;
            if (ch.host != nullptr) {
                CUDA_CHECK(cudaFreeHost(ch.host));
            }
            if (ch.flag != nullptr) {
                CUDA_CHECK(cudaFreeHost(ch.flag));
            }
            if (ch.counter != nullptr) {
                CUDA_CHECK(cudaFree(ch.counter));
            }
            if (ch.scratch != nullptr) {
                CUDA_CHECK(cudaFree(ch.scratch));
            }
            if (ch.src_counter != nullptr) {
                ggml_cuda_set_device(ch.src_device);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(ch.src_counter));
                ggml_cuda_set_device(device);
            }
        }
        d149_channels.clear();
    }
#if defined(GGML_USE_HIP)
    for (auto & slot : graph_device_trace_slots) {
        if (slot.pending && slot.end != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventSynchronize(slot.end));
            float elapsed_ms = 0.0f;
            CUDA_CHECK(hipEventElapsedTime(&elapsed_ms, slot.start, slot.end));
            GGML_LOG_INFO(
                "GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING: dev=%d key=%p nodes=%d uid=%zu "
                "use=%d update=%d device_ms=%.3f flush=1\n",
                device, slot.key, slot.nodes, (size_t) slot.uid,
                slot.use ? 1 : 0, slot.update ? 1 : 0, elapsed_ms);
            slot.pending = false;
        }
        if (slot.start != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventDestroy(slot.start));
        }
        if (slot.end != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventDestroy(slot.end));
        }
    }
#endif
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
    }
    if (share != nullptr && share->owner == this) {
        share->owner = nullptr;
    }
}

static void * ggml_cuda_host_malloc(size_t size);

struct ggml_cuda_host_stage_buffer {
    void * pinned = nullptr;
    size_t capacity = 0;
    std::vector<uint8_t> fallback;

    ~ggml_cuda_host_stage_buffer() {
        if (pinned != nullptr) {
            (void) cudaFreeHost(pinned);
        }
    }

    void * reserve(size_t size) {
        if (pinned != nullptr && capacity >= size) {
            return pinned;
        }

        // D145: grow geometrically. Cross-device inputs such as the KQ mask grow
        // with every prefill ubatch; reallocating pinned memory to the exact size
        // each time made the HIP runtime accumulate ~2 GiB of shared (host-mapped)
        // memory on the destination GPU during a 64K-token prefill.
        size_t grow = std::max(size, capacity * 2);
        const size_t align = size_t(16) << 20;
        grow = (grow + align - 1) / align * align;
        if (pinned != nullptr) {
            // release the old buffer first so peak pinned memory stays bounded
            (void) cudaFreeHost(pinned);
            pinned = nullptr;
            capacity = 0;
        }
        void * next = ggml_cuda_host_malloc(grow);
        if (next == nullptr && grow > size) {
            next = ggml_cuda_host_malloc(size);
            grow = size;
        }
        if (next != nullptr) {
            pinned = next;
            capacity = grow;
            fallback.clear();
            fallback.shrink_to_fit();
            return pinned;
        }

        try {
            if (fallback.size() < size) {
                fallback.resize(size);
            }
        } catch (...) {
            return nullptr;
        }
        return fallback.data();
    }
};

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft);
static size_t ggml_cuda_q3k_padded_storage_alloc_size(const ggml_tensor * tensor);

static bool ggml_cuda_q3k_padded_dequant_probe_enabled() {
    static bool result = [] {
        const bool enabled = getenv("GGML_CUDA_Q3K_PADDED_DEQUANT_PROBE") != nullptr;
        if (enabled) {
            GGML_LOG_INFO("Detected GGML_CUDA_Q3K_PADDED_DEQUANT_PROBE=1\n");
        }
        return enabled;
    }();

    return result;
}

static bool ggml_cuda_q3k_padded_storage_enabled() {
    static bool result = [] {
        const char * env = getenv("GGML_CUDA_Q3K_PADDED_STORAGE");
#ifdef GGML_USE_HIP
        const bool enabled = env == nullptr ? true : std::atoi(env) != 0;
#else
        const bool enabled = env != nullptr && std::atoi(env) != 0;
#endif

        if (env != nullptr) {
            GGML_LOG_INFO("Detected GGML_CUDA_Q3K_PADDED_STORAGE=%d\n", enabled ? 1 : 0);
#ifdef GGML_USE_HIP
        } else if (enabled) {
            GGML_LOG_INFO("Using default GGML_CUDA_Q3K_PADDED_STORAGE=1 on HIP\n");
#endif
        }

        return enabled;
    }();

    return result;
}

static bool ggml_cuda_q3k_padded_storage_mmq_enabled() {
    static bool result = [] {
        const char * env = getenv("GGML_CUDA_Q3K_PADDED_STORAGE_MMQ");
#ifdef GGML_USE_HIP
        const bool enabled = env == nullptr ? true : std::atoi(env) != 0;
#else
        const bool enabled = env != nullptr && std::atoi(env) != 0;
#endif

        if (env != nullptr) {
            GGML_LOG_INFO("Detected GGML_CUDA_Q3K_PADDED_STORAGE_MMQ=%d\n", enabled ? 1 : 0);
#ifdef GGML_USE_HIP
        } else if (enabled) {
            GGML_LOG_INFO("Using default GGML_CUDA_Q3K_PADDED_STORAGE_MMQ=1 on HIP\n");
#endif
        }

        return enabled;
    }();

    return result;
}

static bool ggml_cuda_q3k_padded_storage_tensor(const ggml_tensor * tensor) {
    if (ggml_cuda_q3k_padded_storage_enabled() &&
            tensor->type == GGML_TYPE_Q3_K &&
            tensor->view_src != nullptr &&
            tensor->view_src->type == GGML_TYPE_Q3_K &&
            ggml_is_contiguous(tensor->view_src) &&
            tensor->view_src->ne[0] % QK_K == 0 &&
            ggml_nelements(tensor->view_src) % QK_K == 0 &&
            tensor->view_src->buffer != nullptr &&
            !ggml_backend_buft_is_cuda_split(tensor->view_src->buffer->buft)) {
        const size_t owner_raw_size = (ggml_nelements(tensor->view_src) / QK_K) * sizeof(block_q3_K);
        const size_t owner_alloc_size = ggml_backend_buffer_get_alloc_size(tensor->view_src->buffer, tensor->view_src);

        if (owner_alloc_size > owner_raw_size) {
            GGML_ABORT("Q3_K padded storage does not support tensor views yet");
        }
    }

    if (!(ggml_cuda_q3k_padded_storage_enabled() &&
        tensor->type == GGML_TYPE_Q3_K &&
        tensor->view_src == nullptr &&
        ggml_is_contiguous(tensor) &&
        tensor->ne[0] % QK_K == 0 &&
        ggml_nelements(tensor) % QK_K == 0)) {
        return false;
    }

    return tensor->buffer == nullptr || !ggml_backend_buft_is_cuda_split(tensor->buffer->buft);
}

static bool ggml_cuda_q3k_padded_storage_tensor_physical(const ggml_tensor * tensor) {
    if (!ggml_cuda_q3k_padded_storage_tensor(tensor) || tensor->buffer == nullptr) {
        return false;
    }

    return ggml_backend_buffer_get_alloc_size(tensor->buffer, tensor) ==
        ggml_cuda_q3k_padded_storage_alloc_size(tensor);
}

static size_t ggml_cuda_q3k_padded_storage_nblocks(const ggml_tensor * tensor) {
    GGML_ASSERT(tensor->type == GGML_TYPE_Q3_K);
    GGML_ASSERT(tensor->ne[0] % QK_K == 0);
    GGML_ASSERT(ggml_nelements(tensor) % QK_K == 0);
    return ggml_nelements(tensor) / QK_K;
}

static size_t ggml_cuda_q3k_padded_storage_raw_size(const ggml_tensor * tensor) {
    return ggml_cuda_q3k_padded_storage_nblocks(tensor) * sizeof(block_q3_K);
}

static size_t ggml_cuda_q3k_padded_storage_alloc_size(const ggml_tensor * tensor) {
    size_t size = ggml_cuda_q3k_padded_storage_nblocks(tensor) * sizeof(block_q3_K_padded);

    if (tensor->ne[0] % MATRIX_ROW_PADDING != 0) {
        const int64_t pad_elems = MATRIX_ROW_PADDING - tensor->ne[0] % MATRIX_ROW_PADDING;
        GGML_ASSERT(pad_elems % QK_K == 0);
        size += (pad_elems / QK_K) * sizeof(block_q3_K_padded);
    }

    return size;
}

static size_t ggml_cuda_q3k_padded_storage_offset_from_raw(const size_t raw_offset) {
    return (raw_offset / sizeof(block_q3_K)) * sizeof(block_q3_K_padded);
}

static size_t ggml_cuda_q3k_padded_storage_nblocks_from_raw_slice(
        const ggml_tensor * tensor,
        const size_t offset,
        const size_t size) {
    const size_t raw_size = ggml_cuda_q3k_padded_storage_raw_size(tensor);
    GGML_ASSERT(offset <= raw_size);
    GGML_ASSERT(size <= raw_size - offset);
    if (size == 0) {
        return 0;
    }

    const size_t raw_block_size = sizeof(block_q3_K);
    const size_t raw_block_offset = offset % raw_block_size;
    return (raw_block_offset + size + raw_block_size - 1) / raw_block_size;
}

static void ggml_cuda_q3k_copy_host_to_padded_storage(
        ggml_tensor * tensor,
        const void * data,
        const size_t offset,
        const size_t size,
        cudaStream_t stream) {
    const size_t nblocks = ggml_cuda_q3k_padded_storage_nblocks_from_raw_slice(tensor, offset, size);
    if (nblocks == 0) {
        return;
    }

    const size_t raw_block_size   = sizeof(block_q3_K);
    const size_t raw_block_offset = offset % raw_block_size;
    const size_t padded_offset    = ggml_cuda_q3k_padded_storage_offset_from_raw(offset);
    const bool partial_edge = raw_block_offset != 0 || size % raw_block_size != 0;

    std::vector<block_q3_K_padded> packed(nblocks);
    if (partial_edge) {
        CUDA_CHECK(cudaMemcpyAsync(packed.data(), (const char *) tensor->data + padded_offset,
            packed.size() * sizeof(block_q3_K_padded), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const uint8_t * src_bytes = (const uint8_t *) data;
    size_t copied = 0;
    size_t remaining = size;
    size_t dst_offset = raw_block_offset;

    for (size_t i = 0; i < nblocks; ++i) {
        size_t chunk = raw_block_size - dst_offset;
        if (chunk > remaining) {
            chunk = remaining;
        }

        std::memcpy((uint8_t *) &packed[i] + dst_offset, src_bytes + copied, chunk);
        packed[i].pad[0] = 0;
        packed[i].pad[1] = 0;

        copied += chunk;
        remaining -= chunk;
        dst_offset = 0;
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + padded_offset, packed.data(),
        packed.size() * sizeof(block_q3_K_padded), cudaMemcpyHostToDevice, stream));
}

static void ggml_cuda_q3k_copy_padded_storage_to_host(
        const ggml_tensor * tensor,
        void * data,
        const size_t offset,
        const size_t size,
        cudaStream_t stream) {
    const size_t nblocks = ggml_cuda_q3k_padded_storage_nblocks_from_raw_slice(tensor, offset, size);
    if (nblocks == 0) {
        return;
    }

    const size_t raw_block_size   = sizeof(block_q3_K);
    const size_t raw_block_offset = offset % raw_block_size;
    const size_t padded_offset    = ggml_cuda_q3k_padded_storage_offset_from_raw(offset);

    std::vector<block_q3_K_padded> packed(nblocks);
    CUDA_CHECK(cudaMemcpyAsync(packed.data(), (const char *) tensor->data + padded_offset,
        packed.size() * sizeof(block_q3_K_padded), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    uint8_t * dst_bytes = (uint8_t *) data;
    size_t copied = 0;
    size_t remaining = size;
    size_t src_offset = raw_block_offset;

    for (size_t i = 0; i < nblocks; ++i) {
        size_t chunk = raw_block_size - src_offset;
        if (chunk > remaining) {
            chunk = remaining;
        }

        std::memcpy(dst_bytes + copied, (const uint8_t *) &packed[i] + src_offset, chunk);

        copied += chunk;
        remaining -= chunk;
        src_offset = 0;
    }
}


// cuda buffer

static bool ggml_cuda_buffer_alloc_trace_enabled() {
    static const bool enabled = getenv("GGML_TRACE_CUDA_BUFFER_ALLOC") != nullptr;
    return enabled;
}

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
    bool lent = false;  // R177: a piece of the expert arena, not an allocation of its own

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (lent) {
            ggml_cuda_expert_arena_give_back(device, dev_ptr);
            return;
        }
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    if (ggml_cuda_buffer_alloc_trace_enabled()) {
        GGML_LOG_INFO(
            "GGML_CUDA_BUFFER_FREE: device=%d size_mib=%.2f ptr=%p\n",
            ctx->device, buffer->size / 1024.0 / 1024.0, ctx->dev_ptr);
    }
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        ggml_cuda_q3k_copy_host_to_padded_storage(tensor, data, offset, size, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        ggml_cuda_q3k_copy_padded_storage_to_host(tensor, data, offset, size, cudaStreamPerThread);
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            const size_t raw_offset = offset + i * stride_tensor;
            ggml_cuda_q3k_copy_host_to_padded_storage(tensor, (const char *) data + i * stride_data,
                raw_offset, size, cudaStreamPerThread);
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            const size_t raw_offset = offset + i * stride_tensor;
            ggml_cuda_q3k_copy_padded_storage_to_host(tensor, (char *) data + i * stride_data,
                raw_offset, size, cudaStreamPerThread);
        }
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_cuda_q3k_padded_storage_tensor_physical(src) || ggml_cuda_q3k_padded_storage_tensor_physical(dst)) {
        return false;
    }

    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        ggml_cuda_settle(src_ctx->device);
        if (dst_ctx->device != src_ctx->device) {
            ggml_cuda_settle(dst_ctx->device);
        }
        if (src_ctx->device == dst_ctx->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            if (!ggml_cuda_peer_copy_enabled()) {
                const size_t nbytes = ggml_nbytes(src);
                const bool trace_host_stage = getenv("GGML_TRACE_CUDA_HOST_STAGE") != nullptr;
                const int64_t t_start_us = trace_host_stage ? ggml_time_us() : 0;
                static thread_local ggml_cuda_host_stage_buffer host_stage;
                void * host_data = host_stage.reserve(nbytes);
                if (host_data == nullptr) {
                    return false;
                }

                ggml_cuda_set_device(src_ctx->device);
                CUDA_CHECK(cudaMemcpy(host_data, src->data, nbytes, cudaMemcpyDeviceToHost));
                const int64_t t_d2h_us = trace_host_stage ? ggml_time_us() : 0;
                ggml_cuda_set_device(dst_ctx->device);
                CUDA_CHECK(cudaMemcpyAsync(dst->data, host_data, nbytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
                const int64_t t_h2d_enqueue_us = trace_host_stage ? ggml_time_us() : 0;

                if (trace_host_stage) {
                    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                    GGML_LOG_INFO(
                        "GGML_TRACE_CUDA_HOST_STAGE: src=%d dst=%d tensor=%s bytes=%zu d2h_ms=%.3f h2d_enqueue_ms=%.3f h2d_sync_ms=%.3f total_ms=%.3f\n",
                        src_ctx->device, dst_ctx->device, src->name, nbytes,
                        (t_d2h_us - t_start_us) / 1000.0,
                        (t_h2d_enqueue_us - t_d2h_us) / 1000.0,
                        (ggml_time_us() - t_h2d_enqueue_us) / 1000.0,
                        (ggml_time_us() - t_start_us) / 1000.0);
                }
            } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
            }
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_settle(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    if (ggml_cuda_buffer_alloc_trace_enabled()) {
        GGML_LOG_INFO(
            "GGML_CUDA_BUFFER_ALLOC: device=%d size_mib=%.2f ptr=%p\n",
            buft_ctx->device, size / 1024.0 / 1024.0, dev_ptr);
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

#if defined(GGML_USE_HIP)
// GGML_CUDA_MOE_PROMPT=0: off (ggml_cuda_try_moe_prompt)
static bool ggml_cuda_moe_prompt_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_MOE_PROMPT");
        const char * d = getenv("GGML_CUDA_DISABLE_FUSION");  // not called from ggml_cuda_try_fuse
        return (v == nullptr || atoi(v) != 0) && (d == nullptr || atoi(d) == 0);
    }();
    return enabled;
}

// R241: the output of the up projection of the experts of NemoChonk, and of the activations behind it that are computed in place. In
// f32 it is 1.3 GB per 8192 tokens, half of a compute buffer, and only the kernels of moe-prompt.cu touch it, which need half of
// that. So batches above 8192 tokens get what the kernels need. 0 = t is no such tensor. A node that is computed
// on its own after all would write past the end: ggml_cuda_mul_mat_id refuses it.
static size_t ggml_cuda_moe_hidden_size(int device, const ggml_tensor * t) {
    if (t->ne[2] <= 32 || t->ne[3] != 1 || t->type != GGML_TYPE_F32 || !ggml_cuda_moe_prompt_enabled()) {
        return 0;
    }
    const ggml_tensor * up = t;
    for (int k = 0; k < 5 && up != nullptr && (up->op == GGML_OP_SCALE || up->op == GGML_OP_UNARY || up->op == GGML_OP_SQR); k++) {
        up = up->src[0];
    }
    // R247: or a part of such a batch
    if (up == nullptr || up->op != GGML_OP_MUL_MAT_ID || std::max<int64_t>(t->ne[2], ggml_get_op_params_i32(up, 2)) <= 8192 || up->src[0]->type != GGML_TYPE_MXFP4 || up->src[0]->ne[1] <= up->src[0]->ne[0] ||
            !ggml_are_same_shape(t, up) || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) {
        return 0;
    }
    ggml_moe_prompt_call c;
    c.relu_limit = 1.0f;
    c.type_ffn   = c.type_down = GGML_TYPE_MXFP4;
    c.n_embd     = (int) up->src[0]->ne[0];
    c.n_ff       = (int) up->src[0]->ne[1];
    c.n_exp      = (int) up->src[0]->ne[2];
    c.n_used     = (int) t->ne[1];
    c.n_tok      = (int) t->ne[2];
    if (!ggml_moe_prompt_ok(c)) {
        return 0;
    }
    const ggml_moe_prompt_sizes need = ggml_moe_prompt_scratch(c);
    const size_t size = GGML_PAD(need.h, 256) + GGML_PAD(need.x, 256) + 512;
    return size < ggml_nbytes(t) ? size : 0;
}
#endif

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (ggml_cuda_q3k_padded_storage_tensor(tensor)) {
        return ggml_cuda_q3k_padded_storage_alloc_size(tensor);
    }

    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;
#if defined(GGML_USE_HIP)
    if (const size_t hidden = ggml_cuda_moe_hidden_size(buft_ctx->device, tensor)) {
        return hidden;
    }
#endif

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// a number per device from the environment: "N" for every device, "ROCm<d>=N" for device d; entries that name another
// backend ("Vulkan0=128") are ignored
static std::vector<int> ggml_cuda_env_per_device(const char * v, int def) {
    std::vector<int> out(GGML_CUDA_MAX_DEVICES, def);
    if (v == nullptr) {
        return out;
    }
    std::vector<std::string> toks;
    std::string str(v);
    for (size_t b = 0; b <= str.size();) {
        const size_t e = std::min(str.find(',', b), str.size());
        std::string t = str.substr(b, e - b);
        t.erase(0, t.find_first_not_of(" \t"));
        t.erase(t.find_last_not_of(" \t") + 1);
        if (!t.empty()) {
            toks.push_back(t);
        }
        b = e + 1;
    }
    for (const auto & t : toks) {
        if (t.find('=') == std::string::npos) {
            std::fill(out.begin(), out.end(), atoi(t.c_str()));
        }
    }
    for (const auto & t : toks) {
        const size_t eq = t.find('=');
        if (eq != std::string::npos && t.compare(0, 4, "ROCm") == 0) {
            const int d = atoi(t.substr(4, eq - 4).c_str());
            if (d >= 0 && d < GGML_CUDA_MAX_DEVICES) {
                out[d] = atoi(t.c_str() + eq + 1);
            }
        }
    }
    return out;
}

// R177: the expert arena, one VRAM block per device that serves two phases. A prompt streams whole expert tensors and
// needs a large compute buffer and the prefetch ring; decode needs neither, it needs cached experts. Freeing the one to
// allocate the other at every turn is no way out on Windows: HIP keeps freed blocks below ~2 GiB committed, and a
// re-reserve next to a full card took 17 s (R176). So the block stays and changes hands:
//   - the prompt scheduler's compute buffer (ggml_backend_cuda_expert_arena_buffer_type), the ring slots and the scratch
//     of the prompt graphs (ggml_backend_cuda_context::prompt_pools) are lent from the top;
//   - the caches share it from the bottom in rows, a row being one slot of every cache: row = [expert s of tensor 0]
//     [expert s of tensor 1]... A cache is then a tensor with a wide stride (nb[2] = row), its slot numbers are the
//     same in both phases, and shrinking the caches only means dropping the slots from some row on;
//   - during a prompt the caches own the rows below the lowest lent byte, during decode every row;
//   - R195: a short prompt uses the first part of a compute buffer that is made for a full ubatch. If all of its expert
//     layers run as in runtime_expert_prompt.inc, the caches keep every row but those under its tensors (the hole).
// llama_context says which phase it is in (ggml_backend_cuda_expert_arena_set_decode), after both schedulers are idle.
// GGML_CUDA_EXPERT_ARENA=MiB (per device: "ROCm0=9000,ROCm1=11000"): size; unset or 0: caches with buffers of their own.
struct ggml_cuda_expert_cache;

// R198: layers whose experts have about the same size and share their slots (runtime_expert_pool.inc)
struct ggml_cuda_expert_class {
    size_t    off    = 0;        // of slot 0 in the arena
    size_t    rec    = 0;        // bytes of a slot
    size_t    at     = 0;        // of its state in pool_state
    int       cap    = 0;        // slots
    int       layers = 0;
    int32_t * state  = nullptr;
};

struct ggml_cuda_expert_arena {
    struct span {
        size_t off;
        size_t size;
        size_t used = SIZE_MAX;  // compute buffer: bytes from the start that the tensors of its graph take
    };
    bool                                  failed   = false;
    ggml_backend_buffer_t                 buf      = nullptr;
    char *                                base     = nullptr;
    size_t                                size     = 0;
    std::vector<span>                     lent;                // by offset
    std::vector<ggml_cuda_expert_cache *> caches;
    size_t                                row      = 0;        // bytes of one slot of every cache; 0 = no layout yet
    size_t                                pad      = 0;        // zeroed bytes behind every expert (row padding)
    int                                   cap      = 0;        // rows in the block
    int                                   active   = 0;        // rows the cache states know about
    ggml_backend_cuda_context *           ctx      = nullptr;  // of the prompt graph that is being launched
    bool                                  decode   = false;    // the lent part serves the caches
    bool                                  keep     = false;    // R195: a short prompt, the caches have all rows but
    int                                   hole0    = 0;        // [hole0, hole1), as far as their states know
    int                                   hole1    = 0;
    bool                                  shorts   = false;    // the current graph is such a prompt
    bool                                  building = false;
    uint64_t                              epoch    = 0;        // layouts so far
    // R198: with classes the caches are one pool, and a row is a slot of classes[0], the one at the top of the block
    std::vector<ggml_cuda_expert_class>   classes;
    size_t                                low        = 0;       // bytes below the rows: the other classes
    int32_t *                             pool_state = nullptr;
    int32_t *                             metas      = nullptr;  // maps and miss lists of the layers, pitch ints each
    int                                   pitch      = 0;

    int rows() const {
        if (row == 0) {
            return 0;
        }
        const size_t end = decode || keep || lent.empty() ? size : lent.front().off;
        return std::min(cap, (int) ((std::max(end, low) - low) / row));
    }

    // rows under the lent pieces, as far as they are in use
    void hole(int & h0, int & h1) const {
        h0 = h1 = 0;
        if (keep && row != 0 && !lent.empty()) {
            size_t end = 0;
            for (const span & s : lent) {
                end = std::max(end, s.off + std::min(s.used, s.size));
            }
            h0 = std::min(cap, (int) (lent.front().off / row));
            h1 = std::max(h0, std::min(cap, (int) ((end + row - 1) / row)));
        }
    }
};

static std::mutex             ggml_cuda_expert_arena_mutex;  // lent
static ggml_cuda_expert_arena ggml_cuda_expert_arenas[GGML_CUDA_MAX_DEVICES];

static size_t ggml_cuda_expert_arena_env(int device) {
    static const std::vector<int> mib = ggml_cuda_env_per_device(getenv("GGML_CUDA_EXPERT_ARENA"), 0);
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES && mib[device] > 0 ? (size_t) mib[device] << 20 : 0;
}

// a piece from the top of the arena; nullptr = there is no arena (create: make it) or it has no room
static char * ggml_cuda_expert_arena_lend(int device, size_t bytes, bool create) {
    std::lock_guard<std::mutex> lock(ggml_cuda_expert_arena_mutex);
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[device];
    if (a.base == nullptr) {
        const size_t size = create && !a.failed ? ggml_cuda_expert_arena_env(device) : 0;
        if (size == 0) {
            return nullptr;
        }
        a.buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), size);
        if (a.buf == nullptr) {
            a.failed = true;
            GGML_LOG_WARN("%s: device %d: no VRAM for an expert arena of %.0f MiB, the expert caches get buffers of their own\n",
                    __func__, device, size / 1024.0 / 1024.0);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(a.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        a.base = (char *) ggml_backend_buffer_get_base(a.buf);
        a.size = size;
        GGML_LOG_INFO("%s: device %d: expert arena of %.0f MiB\n", __func__, device, size / 1024.0 / 1024.0);
    }
    bytes = GGML_PAD(bytes, (size_t) 64 << 10);
    size_t hi = a.size;
    for (size_t i = a.lent.size(); ; i--) {
        const size_t lo = i > 0 ? a.lent[i - 1].off + a.lent[i - 1].size : 0;
        if (hi - lo >= bytes) {
            a.lent.insert(a.lent.begin() + i, { hi - bytes, bytes });
            return a.base + hi - bytes;
        }
        if (i == 0) {
            return nullptr;
        }
        hi = a.lent[i - 1].off;
    }
}

// frees the arena once nothing uses it (the last model and the last context are gone)
static void ggml_cuda_expert_arena_release(int device) {
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[device];
    ggml_backend_buffer_t buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_expert_arena_mutex);
        if (a.buf != nullptr && a.lent.empty() && a.caches.empty()) {
            for (int32_t * p : { a.pool_state, a.metas }) {
                if (p != nullptr) {
                    ggml_cuda_set_device(device);
                    CUDA_CHECK(cudaFree(p));
                }
            }
            buf = a.buf;
            const uint64_t epoch = a.epoch;
            a = {};
            a.epoch = epoch;
        }
    }
    if (buf != nullptr) {
        ggml_backend_buffer_free(buf);
    }
}

// false = ptr is not a lent piece
static bool ggml_cuda_expert_arena_give_back(int device, const void * ptr) {
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_expert_arena_mutex);
        ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[device];
        const auto it = std::find_if(a.lent.begin(), a.lent.end(), [&](const ggml_cuda_expert_arena::span & s) {
            return a.base + s.off == (const char *) ptr;
        });
        if (it == a.lent.end()) {
            return false;
        }
        a.lent.erase(it);
    }
    ggml_cuda_expert_arena_release(device);
    return true;
}

static void ggml_cuda_prefetch_release(int device);  // runtime_graph.inc

// R195: how much of its compute buffer a graph uses. The allocator resets the buffer, then places every tensor of the graph
static void ggml_backend_cuda_expert_arena_buffer_reset(ggml_backend_buffer_t buffer) {
    const auto * ctx = (const ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx->device];
    if (a.keep) {
        // the inputs of the new graph may go where the graph before still reads an expert
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_expert_arena_mutex);
    for (auto & s : a.lent) {
        if (a.base + s.off == (const char *) ctx->dev_ptr) {
            s.used = 0;
        }
    }
}

static enum ggml_status ggml_backend_cuda_expert_arena_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    const auto * ctx = (const ggml_backend_cuda_buffer_context *) buffer->context;
    if (tensor->view_src == nullptr) {
        const size_t end = (const char *) tensor->data - (const char *) ctx->dev_ptr + ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
        ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx->device];
        std::lock_guard<std::mutex> lock(ggml_cuda_expert_arena_mutex);
        for (auto & s : a.lent) {
            if (a.base + s.off == (const char *) ctx->dev_ptr && s.used != SIZE_MAX) {
                s.used = std::max(s.used, end);
            }
        }
    }
    return ggml_backend_cuda_buffer_init_tensor(buffer, tensor);
}

// compute buffers of the prompt scheduler: from the arena, or as usual when it has no room. The buffer names the normal
// buffer type, so nothing else has to know
static ggml_backend_buffer_t ggml_backend_cuda_expert_arena_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    ggml_backend_buffer_type_t normal = ggml_backend_cuda_buffer_type(device);
    // 1/8 of headroom: the first real ubatch of a prompt planned 6% more than the reserve, and a buffer that is given
    // back and lent again larger has to go below the ring and the scratch
    size += GGML_PAD(size / 8, 128);
    // R182: the ring gives way first (the next prompt graph makes a new one): a buffer that is replaced by a larger one
    // must not end up below the ring, with a hole above it that nothing else is large enough to fill
    ggml_cuda_prefetch_release(device);
    char * ptr = ggml_cuda_expert_arena_lend(device, size, true);
    if (ptr == nullptr) {
        GGML_LOG_WARN("%s: device %d: %.1f MiB do not fit the expert arena\n", __func__, device, size / 1024.0 / 1024.0);
        return ggml_backend_buft_alloc_buffer(normal, size);
    }
    auto * ctx = new ggml_backend_cuda_buffer_context(device, ptr);
    ctx->lent  = true;
    ggml_backend_buffer_i iface = ggml_backend_cuda_buffer_interface;
    iface.reset       = ggml_backend_cuda_expert_arena_buffer_reset;
    iface.init_tensor = ggml_backend_cuda_expert_arena_buffer_init_tensor;
    return ggml_backend_buffer_init(normal, iface, ctx, size);
}

// nullptr when no arena is asked for on this device
static ggml_backend_buffer_type_t ggml_backend_cuda_expert_arena_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (ggml_cuda_expert_arena_env(device) == 0) {
        return nullptr;
    }
    static ggml_backend_buffer_type bufts[GGML_CUDA_MAX_DEVICES];
    if (bufts[device].context == nullptr) {
        bufts[device] = *ggml_backend_cuda_buffer_type(device);
        bufts[device].iface.alloc_buffer = ggml_backend_cuda_expert_arena_alloc_buffer;
    }
    return &bufts[device];
}

// cuda split buffer

static int64_t get_row_rounding(const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split) {
    int64_t row_rounding = 0;
    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if (tensor_split[id] >= (id + 1 < ggml_backend_cuda_get_device_count() ? tensor_split[id + 1] : 1.0f)) {
            continue;
        }

        const int cc = ggml_cuda_info().devices[id].cc;
        row_rounding = std::max(row_rounding, (int64_t)get_mmq_y_host(cc));
    }
    return row_rounding;
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;

    if (id == ggml_backend_cuda_get_device_count() - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_cuda_split_buffer_type_context {
    int main_device;
    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
    std::string name;
};

struct ggml_backend_cuda_split_buffer_context {
    ~ggml_backend_cuda_split_buffer_context() {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
                for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
                    if (extra->events[id][is] != nullptr) {
                        CUDA_CHECK(cudaEventDestroy(extra->events[id][is]));
                    }
                }
                if (extra->data_device[id] != nullptr) {
                    CUDA_CHECK(cudaFree(extra->data_device[id]));
                }
            }
            delete extra;
        }
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
};


static void ggml_backend_cuda_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_cuda_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status ggml_backend_cuda_split_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
    ctx->tensor_extras.push_back(extra);

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        // FIXME: do not crash if cudaMalloc fails
        // currently, init_tensor cannot fail, it needs to be fixed in ggml-backend first
        ggml_cuda_set_device(id);
        char * buf;
        CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, size, id));

        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            CUDA_CHECK(cudaMemset(buf + original_size, 0, size - original_size));
        }

        extra->data_device[id] = buf;

        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[id][is], cudaEventDisableTiming));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_split_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(extra->data_device[id], buf_host, original_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(buf_host, extra->data_device[id], original_size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static const ggml_backend_buffer_i ggml_backend_cuda_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_cuda_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_split_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda split buffer type

static const char * ggml_backend_cuda_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_cuda_split_buffer_context * ctx = new ggml_backend_cuda_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_cuda_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_split_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_split_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_split_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_split_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_split_buffer_type_get_alloc_size,
    /* .is_host          = */ ggml_backend_cuda_split_buffer_type_is_host,
};

#ifdef GGML_USE_NCCL
struct ggml_backend_cuda_comm_context {
    std::vector<ggml_backend_t> backends;
    std::vector<ncclComm_t> comms;

    ~ggml_backend_cuda_comm_context() {
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
    }
};
#endif // GGML_USE_NCCL

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
#ifdef GGML_USE_NCCL
    if (comm_ctx_v == nullptr) {
        return;
    }
    ggml_backend_cuda_comm_context * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    delete comm_ctx;
#else
    GGML_UNUSED(comm_ctx_v);
#endif // GGML_USE_NCCL
}

static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
#ifdef GGML_USE_NCCL
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }
    ggml_backend_cuda_comm_context * ret = new ggml_backend_cuda_comm_context;
    std::vector<int> dev_ids;
    ret->backends.reserve(n_backends);
    dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->backends.push_back(backends[i]);
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backends[i]->context;
        dev_ids.push_back(cuda_ctx->device);
    }

    ret->comms.resize(n_backends);
    NCCL_CHECK(ncclCommInitAll(ret->comms.data(), n_backends, dev_ids.data()));
    return ret;
#else
    // If NCCL is installed it is used by default for optimal performance.
    // However, NVIDIA does not distribute NCCL with CUDA so users may be unwittingly missing this package.
    // RCCL is disabled by default, users are explicitly opting in.
    // Therefore print no warning for RCCL.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static bool warning_printed = false;
    if (!warning_printed) {
        GGML_LOG_WARN("%s: NVIDIA Collective Communications Library (NCCL) is unavailable, multi GPU performance will be suboptimal\n", __func__);
        warning_printed = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backends, n_backends);
    return nullptr;
#endif // GGML_USE_NCCL
}

static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
#ifdef GGML_USE_NCCL
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    GGML_ASSERT(comm_ctx_v != nullptr);
    ggml_backend_cuda_comm_context * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());

        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
#else
    GGML_UNUSED_VARS(comm_ctx_v, tensors);
    return false;
#endif // GGML_USE_NCCL
}

ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::map<std::pair<int, std::array<float, GGML_CUDA_MAX_DEVICES>>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_CUDA_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_cuda_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find({main_device, tensor_split_arr});
    if (it != buft_map.end()) {
        return &it->second;
    }
    auto * ctx = new ggml_backend_cuda_split_buffer_type_context{
        main_device,
        tensor_split_arr,
        GGML_CUDA_NAME + std::to_string(main_device) + "_Split",
    };

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_cuda_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), main_device),
        /* .context = */ ctx,
    };

    auto result = buft_map.emplace(std::make_pair(main_device, tensor_split_arr), buft);
    return &result.first->second;
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

// host-direct buffer type (R173, the HIP twin of the Vulkan tier of D158/D159)
//
// Pinned host memory whose buffer type names a GPU as its device: the scheduler keeps the tensor on
// that GPU and its kernels read the rows straight out of RAM over PCIe, instead of the backend
// staging them into VRAM. Two differences from the Vulkan tier make this the short version:
// the allocation is portable and mapped, so one buffer serves both cards without the per-device
// import that can fail on Vulkan, and HIP reads the stock GGUF block layout, so nothing is repadded.

struct ggml_backend_cuda_host_direct_buffer_type_context {
    int         device;
    std::string name;
};

static const char * ggml_backend_cuda_host_direct_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_cuda_host_direct_buffer_type_context *) buft->context)->name.c_str();
}

static bool ggml_backend_buft_is_cuda_host_direct(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_direct_buffer_type_name;
}

bool ggml_cuda_buffer_is_host_direct(const ggml_backend_buffer * buffer) {
    return buffer != nullptr && buffer->buft != nullptr && ggml_backend_buft_is_cuda_host_direct(buffer->buft);
}

// R173 P2c: host writes into a host-direct buffer (state restore, cache clear, copies) reset the decode block caches
// of fattn-qsa-sparse.cu, whose blocks may hold the old contents. The CPU buffer functions do the work.
static ggml_backend_buffer_i ggml_cuda_host_direct_cpu_iface = {};

static void ggml_backend_cuda_host_direct_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_cuda_host_direct_cpu_iface.memset_tensor(buffer, tensor, value, offset, size);
    ggml_cuda_kv_pool_cache_host_write();
}

static void ggml_backend_cuda_host_direct_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_cuda_host_direct_cpu_iface.set_tensor(buffer, tensor, data, offset, size);
    ggml_cuda_kv_pool_cache_host_write();
}

static bool ggml_backend_cuda_host_direct_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    const bool ok = ggml_cuda_host_direct_cpu_iface.cpy_tensor(buffer, src, dst);
    if (ok) {
        ggml_cuda_kv_pool_cache_host_write();
    }
    return ok;
}

static void ggml_backend_cuda_host_direct_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_cuda_host_direct_cpu_iface.clear(buffer, value);
    ggml_cuda_kv_pool_cache_host_write();
}

// R173 P3 step 2: VRAM caches of routed experts, one per host-direct expert tensor (see runtime_graph.inc).
// The registry lives here so that freeing a host-direct buffer drops the caches of its tensors: a later
// model could get the same host addresses, and a stale cache would then serve the wrong weights.
#define GGML_CUDA_EXPERT_CACHE_MAX_IN 512

struct ggml_cuda_expert_cache {
    int          device = -1;
    const void * key    = nullptr;  // src0->data of the expert tensor in host memory
    int          n_exp  = 0;
    int          slots  = 0;        // S, capacity of the state
    size_t       ebytes = 0;
    size_t       stride = 0;        // from one slot to the next, ebytes without an arena
    size_t       pad    = 0;        // bytes to zero behind a filled slot (arena; a buffer of its own is padded once)
    ggml_type    type   = GGML_TYPE_COUNT;
    size_t       tsize  = 1;        // bytes of a quantization block
    ggml_backend_buffer_t buf = nullptr;  // device buffer holding w
    char *       w      = nullptr;  // slot 0 in VRAM; nullptr = allocation failed, do not retry
    int32_t *    meta   = nullptr;  // map[n_exp] owner[S] ref[S] use[S] hdr[4] miss_e[IN] miss_s[IN] ids_out[IN]
                                    // want[S] last ticket (R185, latent-moe.cu)
    ggml_cuda_expert_arena * arena = nullptr;  // R177: owner of buf; nullptr = the cache owns it

    // R173 P6: the expert tensors of one layer (gate, up, down) are routed by the same ids, so their caches form a
    // group with one state, the lead's meta. A grouped cache is only ever stepped together with its whole group:
    // a step for one tensor would move the shared map without filling the other tensors' slots.
    ggml_cuda_expert_cache * lead    = nullptr;  // the lead points to itself; nullptr = not grouped
    int                      n_group = 0;        // lead only

    // R173 P4: a cache of a disk-tier tensor reads its misses from the file: the step also writes its miss list to
    // host_miss, a host function reads those experts into the device's disk staging buffer (in miss
    // order), and the fill kernel copies them into their slots. This struct is the host function's argument.
    struct ggml_cuda_disk_file * file      = nullptr;
    uint64_t                     file_off  = 0;        // offset of expert 0 in the file
    int32_t *                    host_miss = nullptr;  // pinned: hdr[4] miss_e[IN]
    char *                       stage     = nullptr;  // pinned, mapped: the device's disk staging buffer
    std::shared_ptr<struct ggml_cuda_feed_job> feed_job;  // R184, lead only: the group's disk tensors for the feeder
    std::shared_ptr<struct ggml_cuda_lmoe_job> lmoe_job;  // R185, lead only: missing experts are computed on the CPU

    // R198: a layer of the pool. slots = those of its class, meta = its part of arena->metas: map[n_exp] hdr[4] and the lists
    bool     pooled = false;
    int      cls    = 0;
    int      layer  = 0;
    int      member = 0;      // which of the group
    uint32_t warmed = 0;      // lead only: members that have followed the last warm-up

    size_t meta_ints() const { return (size_t) n_exp + 4 * (size_t) slots + 5 + 3 * GGML_CUDA_EXPERT_CACHE_MAX_IN; }
    int32_t * state() const { return lead ? lead->meta : meta; }
    int state_slots() const { return pooled ? 0 : slots; }  // those with owner, ref and use behind the map
    int32_t * hdr() const { return state() + n_exp + 3 * (size_t) state_slots(); }
    // slots a step may use now
    int in_use() const { return arena && (!pooled || cls == 0) ? std::min(slots, arena->active) : slots; }
};

static std::mutex                                           ggml_cuda_expert_cache_mutex;
static std::vector<std::unique_ptr<ggml_cuda_expert_cache>> ggml_cuda_expert_caches;

static void ggml_cuda_expert_cache_drop_range(int device, const char * lo, const char * hi) {
    std::lock_guard<std::mutex> lock(ggml_cuda_expert_cache_mutex);
    auto & v = ggml_cuda_expert_caches;
    ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[device];
    const bool had_caches = !arena.caches.empty();
    // a group goes as a whole: its caches share the lead's state
    std::vector<const ggml_cuda_expert_cache *> drop;
    for (const auto & c : v) {
        const char * k = (const char *) c->key;
        if (c->device == device && k >= lo && k < hi) {
            drop.push_back(c->lead ? c->lead : c.get());
        }
    }
    for (auto it = v.begin(); it != v.end();) {
        const ggml_cuda_expert_cache * root = (*it)->lead ? (*it)->lead : it->get();
        if (std::find(drop.begin(), drop.end(), root) != drop.end()) {
            ggml_cuda_set_device(device);
            if ((*it)->arena) {
                arena.caches.erase(std::remove(arena.caches.begin(), arena.caches.end(), it->get()), arena.caches.end());
            } else if ((*it)->buf) {
                ggml_backend_buffer_free((*it)->buf);
            }
            if ((*it)->meta && !(*it)->pooled) {
                CUDA_CHECK(cudaFree((*it)->meta));
            }
            if ((*it)->host_miss) {
                CUDA_CHECK(cudaFreeHost((*it)->host_miss));
            }
            it = v.erase(it);
        } else {
            ++it;
        }
    }
    if (had_caches && arena.caches.empty()) {
        ggml_cuda_prefetch_release(device);  // the ring is the last user of the arena
        ggml_cuda_expert_arena_release(device);
    }
}

static void ggml_backend_cuda_host_direct_free_buffer(ggml_backend_buffer_t buffer) {
    const auto * ctx = (const struct ggml_backend_cuda_host_direct_buffer_type_context *) buffer->buft->context;
    ggml_cuda_expert_cache_drop_range(ctx->device, (const char *) buffer->context, (const char *) buffer->context + buffer->size);
    ggml_cuda_kv_pool_cache_drop_range((const char *) buffer->context, (const char *) buffer->context + buffer->size);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_host_direct_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * buft_ctx = (ggml_backend_cuda_host_direct_buffer_type_context *) buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    size += 32;  // behave like the CPU buffer type

    void *      ptr = nullptr;
    cudaError_t err = cudaSuccess;
#if defined(GGML_USE_HIP)
    err = hipHostMalloc(&ptr, size, hipHostMallocMapped | hipHostMallocPortable);
#else
    err = cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
#endif
    if (err != cudaSuccess || ptr == nullptr) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB of mapped pinned memory for device %d failed: %s\n",
                __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    // A tensor carries one pointer, so the device has to see this memory at its host address.
    // Unified addressing gives that on every ROCm device this fork supports; check it rather than
    // assume it, because the alternative is a kernel reading a wild pointer.
    void * dev_ptr = nullptr;
#if defined(GGML_USE_HIP)
    err = hipHostGetDevicePointer(&dev_ptr, ptr, 0);
#else
    err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
#endif
    if (err != cudaSuccess || dev_ptr != ptr) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: device %d does not map pinned host memory at its host address; "
                "the host-direct tier is unavailable\n", __func__, buft_ctx->device);
        CUDA_CHECK(cudaFreeHost(ptr));
        return nullptr;
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft              = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_direct_free_buffer;
    // R173 P2c: writes go through the CPU functions and reset the decode block caches
    ggml_cuda_host_direct_cpu_iface = buffer->iface;
    if (buffer->iface.memset_tensor) {
        buffer->iface.memset_tensor = ggml_backend_cuda_host_direct_memset_tensor;
    }
    if (buffer->iface.set_tensor) {
        buffer->iface.set_tensor = ggml_backend_cuda_host_direct_set_tensor;
    }
    if (buffer->iface.cpy_tensor) {
        buffer->iface.cpy_tensor = ggml_backend_cuda_host_direct_cpy_tensor;
    }
    if (buffer->iface.clear) {
        buffer->iface.clear = ggml_backend_cuda_host_direct_clear;
    }

    return buffer;
}

static size_t ggml_backend_cuda_host_direct_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // as the device buffer type, so a tensor keeps the alignment its kernels assume

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_host_direct_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // R253: q3_K keeps the blocks of the file here, the CPU functions write them. The size says so to the kernels: with that of the
    // padded blocks (ggml_cuda_q3k_padded_storage_tensor_physical) they read experts in RAM, and their copies in VRAM, as NaN
    size_t size = ggml_nbytes(tensor);

    // the same trailing row padding the device buffer type gives, so a quantized tensor can be read
    // by the same kernels wherever it lives
    if (ggml_is_quantized(tensor->type) && tensor->ne[0] % MATRIX_ROW_PADDING != 0) {
        GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
        size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - tensor->ne[0] % MATRIX_ROW_PADDING);
    }

    return size;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_host_direct_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static std::vector<ggml_backend_cuda_host_direct_buffer_type_context> ctxs;
    static std::vector<ggml_backend_buffer_type>                         bufts;
    static bool                                                          initialized = false;

    if (!initialized) {
        const int n_devices = ggml_backend_cuda_get_device_count();
        ctxs.resize(n_devices);
        bufts.resize(n_devices);
        for (int i = 0; i < n_devices; i++) {
            ctxs[i].device = i;
            ctxs[i].name   = GGML_CUDA_NAME + std::to_string(i) + "_Host_Direct";
            bufts[i]       = {
                /* .iface    = */ {
                    /* .get_name         = */ ggml_backend_cuda_host_direct_buffer_type_name,
                    /* .alloc_buffer     = */ ggml_backend_cuda_host_direct_alloc_buffer,
                    /* .get_alignment    = */ ggml_backend_cuda_host_direct_get_alignment,
                    /* .get_max_size     = */ NULL,  // defaults to SIZE_MAX
                    /* .get_alloc_size   = */ ggml_backend_cuda_host_direct_get_alloc_size,
                    /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ &ctxs[i],
            };
        }
        initialized = true;
    }

    return &bufts[device];
}

// disk buffer type (R173 P4, the HIP twin of the Vulkan disk tier of D159/D160)
//
// A disk buffer holds no memory. Its tensors get addresses in a non-canonical range unique per buffer (a
// dereference faults at once), and the model loader registers the file and offset of each tensor instead of
// loading it (ggml_backend_cuda_disk_tensor_set_source). The graph code reads what a node needs before it runs
// (runtime_graph.inc): the misses of the VRAM expert cache for decode, the whole tensor for large batches.
// HIP reads the stock GGUF block layout, so the source is the model file itself - no padded sidecar.
// Reads run in host functions on the stream, so they are ordered with the kernels and replay inside graphs.

#include <map>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

struct ggml_cuda_disk_file {
    std::string path;
    int         refs = 0;
#if defined(_WIN32)
    HANDLE h  = INVALID_HANDLE_VALUE;
    HANDLE hu = INVALID_HANDLE_VALUE;  // FILE_FLAG_NO_BUFFERING twin (GGML_CUDA_DISK_UNBUFFERED)
    const char * view = nullptr;       // the whole file, read-only (GGML_CUDA_DISK_MMAP)
    uint64_t     size = 0;
#else
    int fd = -1;
#endif
};

struct ggml_cuda_disk_source;

// R177: one step of a pipelined whole-tensor read, the argument of its host function
struct ggml_cuda_disk_piece {
    const ggml_cuda_disk_source * src = nullptr;
    size_t off = 0;        // in the tensor
    size_t n   = 0;
    char * dst = nullptr;  // in the staging buffer
};

struct ggml_cuda_disk_source {
    std::vector<ggml_cuda_disk_piece> pieces;  // built once, so queued host functions can keep pointers into it
    ggml_cuda_disk_file * file   = nullptr;
    uint64_t              off    = 0;        // tensor offset in the file
    size_t                size   = 0;        // ggml_nbytes of the tensor
    int                   device = -1;
    char *                dst    = nullptr;  // whole-tensor read target: the device's disk staging buffer
};

struct ggml_cuda_disk_stage {
    char * ptr  = nullptr;  // pinned, mapped, portable
    size_t size = 0;
    size_t need = 0;        // largest disk tensor of the device, known once the model is loaded
};

static std::mutex                                                  ggml_cuda_disk_mutex;
static std::map<uintptr_t, std::unique_ptr<ggml_cuda_disk_source>> ggml_cuda_disk_sources;  // by tensor data address
static std::map<std::string, std::unique_ptr<ggml_cuda_disk_file>> ggml_cuda_disk_files;
static ggml_cuda_disk_stage                                        ggml_cuda_disk_stages[GGML_CUDA_MAX_DEVICES];

// GGML_CUDA_DISK_UNBUFFERED=1 (Windows): bypass the OS file cache (FILE_FLAG_NO_BUFFERING), every read goes to the
// drive through a 4 KiB-aligned bounce buffer. For cold-disk measurements and to keep expert pages out of RAM.
static bool ggml_cuda_disk_unbuffered() {
    static const bool on = getenv("GGML_CUDA_DISK_UNBUFFERED") != nullptr && atoi(getenv("GGML_CUDA_DISK_UNBUFFERED")) != 0;
    return on;
}

#if defined(_WIN32)
// R177: reads are copies out of a mapped view of the file. Windows queues ReadFile calls on one synchronous handle, so
// every thread of both cards together got 7.7 GB/s out of the file cache; a handle per thread gives 11-12, the view
// 20-22 GB/s (the same cache pages, no system call). GGML_CUDA_DISK_MMAP=0: ReadFile.
static bool ggml_cuda_disk_mmap() {
    static const bool on = getenv("GGML_CUDA_DISK_MMAP") == nullptr || atoi(getenv("GGML_CUDA_DISK_MMAP")) != 0;
    return on;
}

static bool ggml_cuda_disk_read_unbuffered(HANDLE h, uint64_t off, char * p, size_t n) {
    constexpr size_t   align  = 4096;
    constexpr size_t   bounce = (size_t) 8 << 20;
    struct buf_t { void * ptr = nullptr; ~buf_t() { if (ptr) { VirtualFree(ptr, 0, MEM_RELEASE); } } };
    static thread_local buf_t b;
    if (b.ptr == nullptr) {
        b.ptr = VirtualAlloc(nullptr, bounce, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (b.ptr == nullptr) {
            return false;
        }
    }
    while (n > 0) {
        const uint64_t a0   = off & ~(uint64_t) (align - 1);
        const size_t   skip = (size_t) (off - a0);
        const size_t   want = std::min(bounce, GGML_PAD(skip + n, align));
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (a0 & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (a0 >> 32);
        DWORD got = 0;
        if (!ReadFile(h, b.ptr, (DWORD) want, &got, &ov) || got <= skip) {
            return false;
        }
        const size_t take = std::min(n, (size_t) got - skip);
        memcpy(p, (const char *) b.ptr + skip, take);
        p   += take;
        off += take;
        n   -= take;
    }
    return true;
}
#endif

// the whole file in memory, nullptr when it is not mapped
static const char * ggml_cuda_disk_view(const ggml_cuda_disk_file * f) {
#if defined(_WIN32)
    return f->hu != INVALID_HANDLE_VALUE ? nullptr : f->view;
#else
    (void) f;
    return nullptr;
#endif
}

static bool ggml_cuda_disk_read(const ggml_cuda_disk_file * f, uint64_t off, void * dst, size_t n) {
    char * p = (char *) dst;
#if defined(_WIN32)
    if (f->hu != INVALID_HANDLE_VALUE) {
        return ggml_cuda_disk_read_unbuffered(f->hu, off, p, n);
    }
    if (f->view != nullptr) {
        if (off > f->size || n > f->size - off) {
            return false;
        }
        memcpy(p, f->view + off, n);
        return true;
    }
#endif
    while (n > 0) {
#if defined(_WIN32)
        // a positioned read on a synchronous handle: no shared file pointer, safe from several threads
        const DWORD chunk = (DWORD) std::min<size_t>(n, (size_t) 1 << 30);
        OVERLAPPED  ov    = {};
        ov.Offset         = (DWORD) (off & 0xFFFFFFFFull);
        ov.OffsetHigh     = (DWORD) (off >> 32);
        DWORD got         = 0;
        if (!ReadFile(f->h, p, chunk, &got, &ov) || got == 0) {
            return false;
        }
#else
        const ssize_t got = pread(f->fd, p, std::min<size_t>(n, (size_t) 1 << 30), (off_t) off);
        if (got <= 0) {
            return false;
        }
#endif
        p   += got;
        off += got;
        n   -= got;
    }
    return true;
}

// under ggml_cuda_disk_mutex
static ggml_cuda_disk_file * ggml_cuda_disk_open_locked(const std::string & path) {
    auto it = ggml_cuda_disk_files.find(path);
    if (it != ggml_cuda_disk_files.end()) {
        it->second->refs++;
        return it->second.get();
    }
    auto f  = std::make_unique<ggml_cuda_disk_file>();
    f->path = path;
#if defined(_WIN32)
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(wlen > 0 ? wlen : 0, L'\0');
    if (wlen > 0) {
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    }
    f->h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f->h == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    if (ggml_cuda_disk_unbuffered()) {
        f->hu = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
        if (f->hu == INVALID_HANDLE_VALUE) {
            GGML_LOG_WARN("%s: cannot open '%s' unbuffered, using the file cache\n", __func__, path.c_str());
        }
    } else if (ggml_cuda_disk_mmap()) {
        LARGE_INTEGER fsize = {};
        // the view keeps the section alive after its handle is closed
        HANDLE hm = GetFileSizeEx(f->h, &fsize) ? CreateFileMappingW(f->h, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        if (hm != nullptr) {
            f->view = (const char *) MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
            f->size = (uint64_t) fsize.QuadPart;
            CloseHandle(hm);
        }
        if (f->view == nullptr) {
            GGML_LOG_WARN("%s: cannot map '%s', using ReadFile\n", __func__, path.c_str());
        }
    }
#else
    f->fd = open(path.c_str(), O_RDONLY);
    if (f->fd < 0) {
        return nullptr;
    }
#endif
    f->refs = 1;
    auto * raw = f.get();
    ggml_cuda_disk_files[path] = std::move(f);
    return raw;
}

// under ggml_cuda_disk_mutex
static void ggml_cuda_disk_release_locked(ggml_cuda_disk_file * f) {
    if (f == nullptr || --f->refs > 0) {
        return;
    }
#if defined(_WIN32)
    if (f->view != nullptr) {
        UnmapViewOfFile(f->view);
    }
    CloseHandle(f->h);
    if (f->hu != INVALID_HANDLE_VALUE) {
        CloseHandle(f->hu);
    }
#else
    close(f->fd);
#endif
    ggml_cuda_disk_files.erase(f->path);
}

// the source registered for the tensor whose data starts at `data`, nullptr when there is none
static ggml_cuda_disk_source * ggml_cuda_disk_source_get(const void * data) {
    std::lock_guard<std::mutex> lock(ggml_cuda_disk_mutex);
    auto it = ggml_cuda_disk_sources.find((uintptr_t) data);
    return it == ggml_cuda_disk_sources.end() ? nullptr : it->second.get();
}

// the device's disk staging buffer, allocated on first use with the size of its largest disk tensor
static char * ggml_cuda_disk_stage_get(int device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_disk_mutex);
    ggml_cuda_disk_stage & s = ggml_cuda_disk_stages[device];
    if (s.ptr != nullptr && s.size >= s.need) {
        return s.ptr;
    }
    // growing would leave captured graphs with the old pointer; the loader registers every source before the
    // first compute, so this only happens once per device
    GGML_ASSERT(s.ptr == nullptr && "disk staging cannot grow after first use");
    ggml_cuda_set_device(device);
    void * ptr = nullptr;
#if defined(GGML_USE_HIP)
    // fine-grained (coherent): the fill kernels read the same staging bytes for every layer, and a coarse-grained
    // allocation lets the GPU's L2 keep lines of the previous layer's experts across kernels (seen as a rare
    // near-tie flip; the Vulkan tier uses device-uncached memory for the same reason)
    cudaError_t err = hipHostMalloc(&ptr, s.need, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent);
#else
    cudaError_t err = cudaHostAlloc(&ptr, s.need, cudaHostAllocMapped | cudaHostAllocPortable);
#endif
    if (err != cudaSuccess || ptr == nullptr) {
        GGML_ABORT("%s: device %d: cannot allocate %.1f MiB of pinned staging for the disk tier: %s",
                   __func__, device, s.need / 1024.0 / 1024.0, cudaGetErrorString(err));
    }
    void * dev_ptr = nullptr;
#if defined(GGML_USE_HIP)
    err = hipHostGetDevicePointer(&dev_ptr, ptr, 0);
#else
    err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
#endif
    if (err != cudaSuccess || dev_ptr != ptr) {
        GGML_ABORT("%s: device %d does not map pinned host memory at its host address", __func__, device);
    }
    s.ptr  = (char *) ptr;
    s.size = s.need;
    GGML_LOG_INFO("%s: device %d: disk-tier staging %.1f MiB\n", __func__, device, s.size / 1024.0 / 1024.0);
    return s.ptr;
}

struct ggml_backend_cuda_disk_buffer_type_context {
    int         device;
    std::string name;
};

struct ggml_backend_cuda_disk_buffer_context {
    int       device;
    uintptr_t base;
};

static const char * ggml_backend_cuda_disk_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_cuda_disk_buffer_type_context *) buft->context)->name.c_str();
}

static bool ggml_backend_buft_is_cuda_disk(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_disk_buffer_type_name;
}

static void ggml_backend_cuda_disk_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_cuda_disk_buffer_context *) buffer->context;
    // caches first: their host functions read the files that are released below
    ggml_cuda_expert_cache_drop_range(ctx->device, (const char *) ctx->base, (const char *) ctx->base + buffer->size);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_disk_mutex);
        auto first = ggml_cuda_disk_sources.lower_bound(ctx->base);
        auto last  = ggml_cuda_disk_sources.lower_bound(ctx->base + buffer->size);
        for (auto it = first; it != last;) {
            ggml_cuda_disk_release_locked(it->second->file);
            it = ggml_cuda_disk_sources.erase(it);
        }
    }
    delete ctx;
}

static void * ggml_backend_cuda_disk_get_base(ggml_backend_buffer_t buffer) {
    return (void *) ((ggml_backend_cuda_disk_buffer_context *) buffer->context)->base;
}

static void ggml_backend_cuda_disk_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer); GGML_UNUSED(value); GGML_UNUSED(offset); GGML_UNUSED(size);
    GGML_ABORT("ggml_cuda: disk-tier buffers are read-only: %s", tensor->name);
}

static void ggml_backend_cuda_disk_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer); GGML_UNUSED(data); GGML_UNUSED(offset); GGML_UNUSED(size);
    GGML_ABORT("ggml_cuda: disk-tier buffers are read-only: %s", tensor->name);
}

static void ggml_backend_cuda_disk_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    const ggml_tensor * owner = tensor->view_src ? tensor->view_src : tensor;
    ggml_cuda_disk_source * s = ggml_cuda_disk_source_get(owner->data);
    if (s == nullptr) {
        GGML_ABORT("ggml_cuda: disk tier: cannot read %s (no file registered)", tensor->name);
    }
    const uint64_t delta = (uint64_t) ((const char *) tensor->data - (const char *) owner->data);
    if (!ggml_cuda_disk_read(s->file, s->off + delta + offset, data, size)) {
        GGML_ABORT("ggml_cuda: disk tier: cannot read %s", tensor->name);
    }
}

static bool ggml_backend_cuda_disk_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer); GGML_UNUSED(src); GGML_UNUSED(dst);
    return false;
}

static void ggml_backend_cuda_disk_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    // nothing to clear: the tensors stay in their files and no caller writes a model buffer
    GGML_UNUSED(buffer); GGML_UNUSED(value);
}

static const ggml_backend_buffer_i ggml_backend_cuda_disk_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_disk_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_disk_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_cuda_disk_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_disk_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_disk_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cuda_disk_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_disk_clear,
    /* .reset           = */ NULL,
};

static ggml_backend_buffer_t ggml_backend_cuda_disk_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * tctx = (ggml_backend_cuda_disk_buffer_type_context *) buft->context;
    static std::atomic<uint64_t> counter{0};
    GGML_ASSERT(size < (1ull << 40));
    auto * ctx   = new ggml_backend_cuda_disk_buffer_context;
    ctx->device  = tctx->device;
    ctx->base    = (uintptr_t) 0x4000000000000000ull + (uintptr_t) ((counter.fetch_add(1) + 1) << 40);
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_disk_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_disk_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 256;
}

static size_t ggml_backend_cuda_disk_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return (size_t) 1 << 39;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_disk_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static std::vector<ggml_backend_cuda_disk_buffer_type_context> ctxs;
    static std::vector<ggml_backend_buffer_type>                  bufts;
    static bool                                                   initialized = false;

    if (!initialized) {
        const int n_devices = ggml_backend_cuda_get_device_count();
        ctxs.resize(n_devices);
        bufts.resize(n_devices);
        for (int i = 0; i < n_devices; i++) {
            ctxs[i].device = i;
            ctxs[i].name   = GGML_CUDA_NAME + std::to_string(i) + "_Disk";
            bufts[i]       = {
                /* .iface    = */ {
                    /* .get_name         = */ ggml_backend_cuda_disk_buffer_type_name,
                    /* .alloc_buffer     = */ ggml_backend_cuda_disk_alloc_buffer,
                    /* .get_alignment    = */ ggml_backend_cuda_disk_get_alignment,
                    /* .get_max_size     = */ ggml_backend_cuda_disk_get_max_size,
                    /* .get_alloc_size   = */ NULL,  // ggml_nbytes: the file holds no row padding
                    /* .is_host          = */ NULL,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ &ctxs[i],
            };
        }
        initialized = true;
    }

    return &bufts[device];
}
