////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_cuda_prefetch_drain(int device);  // runtime_graph.inc

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_prefetch_drain(cuda_ctx->device);
    cuda_ctx->launcher.wait();
    if (cuda_ctx->expert_feed != nullptr) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_cuda_expert_feed_free(cuda_ctx);
    }
    if (cuda_ctx->lmoe != nullptr) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_cuda_lmoe_free(cuda_ctx);
    }
#if defined(GGML_USE_HIP)
    if (cuda_ctx->kvg != nullptr) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_cuda_kvg_free(cuda_ctx);
    }
#endif
    if (ggml_cuda_expert_arenas[cuda_ctx->device].ctx == cuda_ctx) {
        ggml_cuda_expert_arenas[cuda_ctx->device].ctx = nullptr;
    }
    ggml_cuda_xchg_free(cuda_ctx);
    delete cuda_ctx;
    delete backend;
}

// R173 P6: the KV of the layers in RAM lives in this device's host-direct buffer, and the prompt cache
// (llama_state_seq_get_data / set_data with --cache-ram) reaches it through these async calls: the second request of
// a ROCm serve.ps1 plan with KV in RAM aborted on "unsupported buffer type". Such memory is host memory: wait for
// the stream (kernels may still read or write it), then copy through the buffer's own interface, which also drops
// the decode block caches (P2c) of a written range.
static bool ggml_backend_cuda_async_io_on_host(ggml_backend_cuda_context * cuda_ctx, ggml_backend_buffer_t buf) {
    if (!ggml_backend_buft_is_cuda_host_direct(buf->buft) && !ggml_backend_buft_is_cuda_host(buf->buft)) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    return true;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_cuda_async_io_on_host(cuda_ctx, buf)) {
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        ggml_cuda_q3k_copy_host_to_padded_storage(tensor, data, offset, size, cuda_ctx->stream());
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_cuda_async_io_on_host(cuda_ctx, buf)) {
        ggml_backend_tensor_get(tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        ggml_cuda_q3k_copy_padded_storage_to_host(tensor, data, offset, size, cuda_ctx->stream());
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

// R202: a small result of a graph, faster than get_tensor_async. It arrives with the next synchronize of the backend: whoever
// waits for an event instead (the copies of a state) would read old bytes. false: not this way
static bool ggml_backend_cuda_get_result_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    return !ggml_backend_cuda_async_io_on_host(cuda_ctx, buf) && buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) &&
            !ggml_cuda_q3k_padded_storage_tensor_physical(tensor) &&
            ggml_cuda_get_small(*cuda_ctx, (const char *) tensor->data + offset, data, size);
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_cuda_async_io_on_host(cuda_ctx, buf)) {
        ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            const size_t raw_offset = offset + i * stride_tensor;
            ggml_cuda_q3k_copy_host_to_padded_storage(tensor, (const char *) data + i * stride_data,
                raw_offset, size, cuda_ctx->stream());
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_cuda_async_io_on_host(cuda_ctx, buf)) {
        ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_q3k_padded_storage_tensor_physical(tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            const size_t raw_offset = offset + i * stride_tensor;
            ggml_cuda_q3k_copy_padded_storage_to_host(tensor, (char *) data + i * stride_data,
                raw_offset, size, cuda_ctx->stream());
        }
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

#if defined(GGML_USE_HIP) && defined(_WIN32)
// D149: GPU-side cross-device handoff for decode-sized split inputs (no peer access).
// On Windows ROCm every cross-queue dependency (event or stream wait-value) is resolved by
// the runtime on the host, and the destination graph is only expanded and submitted after
// it resolves, and a graph launch is only expanded after its predecessor in the stream has
// completed (~1.2 us per kernel): ~2.5 ms of idle GPUs per layer-split boundary per decode
// step. Here the destination stream gets no runtime dependency: the first kernel of the
// destination graph itself spins on a sequence flag in coherent pinned memory (bounded by a
// timeout), so the graph is expanded and submitted while the source GPU still computes.
// A channel per destination tensor keeps every kernel argument fixed, so captured graphs
// replay without re-capture: the destination derives the expected sequence from its own
// device counter, the source waits for the destination's ack before reusing the buffer.
static __device__ __forceinline__ bool d149_wait_ge(const uint32_t * p, const uint32_t v, const uint64_t timeout_ticks, const int sleep) {
    const uint64_t t0 = wall_clock64();
    while ((int32_t) (__hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - v) < 0) {
        if (wall_clock64() - t0 > timeout_ticks) {
            return false;
        }
        if (sleep) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    return true;
}

static int ggml_cuda_d149_spin_sleep() {
    static const int s = [] {
        const char * env = getenv("GGML_ROCM_SPIN_HANDOFF_SLEEP");
        return env ? atoi(env) : 1;
    }();
    return s;
}

// single block: thread 0 owns the source counter
static __global__ void k_d149_handoff_put(const uint4 * __restrict__ src, uint4 * __restrict__ host, const int n16,
        uint32_t * flag, uint32_t * src_counter, const uint64_t timeout_ticks) {
    __shared__ uint32_t seq;
    if (threadIdx.x == 0) {
        seq = *src_counter + 1;
        __hip_atomic_store(flag + 7, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        // the previous transfer through this buffer must have been consumed
        if (!d149_wait_ge(flag + 2, seq - 1, timeout_ticks, 1)) {
            __hip_atomic_store(flag + 1, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        *src_counter = seq;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        host[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// single block: thread 0 owns the device counter
static __global__ void k_d149_handoff_get(const uint4 * host, uint4 * __restrict__ dst, const int n16,
        uint32_t * flag, uint32_t * counter, const uint64_t timeout_ticks, const int sleep) {
    __shared__ uint32_t expected;
    if (threadIdx.x == 0) {
        expected = *counter + 1;
        __hip_atomic_store(flag + 6, expected, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = wall_clock64();
        if (!d149_wait_ge(flag, expected, timeout_ticks, sleep)) {
            __hip_atomic_store(flag + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        const uint64_t t1 = wall_clock64();
        __hip_atomic_store(flag + 3, (uint32_t) (t1 - t0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(flag + 4, (uint32_t) t1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        *counter = expected;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        dst[i] = host[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag + 2, expected, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

static uint64_t ggml_cuda_d149_timeout_ticks(int device) {
    // 1 s of the device wall clock (stays below the 2 s Windows TDR)
    static uint64_t ticks[GGML_CUDA_MAX_DEVICES] = {};
    if (ticks[device] == 0) {
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
            (void) hipGetLastError();
            khz = 100000;
        }
        ticks[device] = (uint64_t) khz * 1000ull;
        GGML_LOG_INFO("ROCm spin handoff: device %d wall clock %d kHz\n", device, khz);
    }
    return ticks[device];
}

// trace: wall clock at the end of the destination graph
static __global__ void k_d149_stamp(uint32_t * flag) {
    __hip_atomic_store(flag + 5, (uint32_t) wall_clock64(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

static bool ggml_cuda_d149_trace() {
    static const bool trace = getenv("GGML_TRACE_ROCM_SPIN_DECISIONS") != nullptr;
    return trace;
}

static void ggml_cuda_d149_launch_stamp(ggml_backend_cuda_context * ctx) {
    static const bool trace = getenv("GGML_TRACE_ROCM_SPIN_STAMP") != nullptr;
    if (trace && !ctx->d149_pending.empty()) {
        k_d149_stamp<<<1, 1, 0, ctx->stream()>>>(ctx->d149_pending.front().ch->flag);
    }
}

// called at the start of the destination graph evaluation (captured into the graph)
static void ggml_cuda_d149_launch_pending_gets(ggml_backend_cuda_context * ctx) {
    for (const auto & g : ctx->d149_pending) {
        k_d149_handoff_get<<<1, 1024, 0, ctx->stream()>>>((const uint4 *) g.ch->host, (uint4 *) g.dst, g.n16,
            g.ch->flag, g.ch->counter, ggml_cuda_d149_timeout_ticks(ctx->device), ggml_cuda_d149_spin_sleep());
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_d149_pending_signature(const ggml_backend_cuda_context * ctx, std::vector<uintptr_t> & sig) {
    sig.clear();
    for (const auto & g : ctx->d149_pending) {
        sig.push_back((uintptr_t) g.ch);
        sig.push_back((uintptr_t) g.ch->host);
        sig.push_back((uintptr_t) g.dst);
        sig.push_back((uintptr_t) g.n16);
    }
}

#ifdef USE_CUDA_GRAPH
// R172: consume a launched transfer of a channel into the channel's scratch (destination stream, in order)
static void ggml_cuda_d149_drain(ggml_backend_cuda_context::d149_channel * ch, const int n16) {
    ggml_backend_cuda_context * dctx = ch->dst_ctx;
    ggml_cuda_set_device(dctx->device);
    if (ch->scratch == nullptr) {
        CUDA_CHECK(cudaMalloc(&ch->scratch, ch->capacity));
    }
    k_d149_handoff_get<<<1, 1024, 0, dctx->stream()>>>((const uint4 *) ch->host, (uint4 *) ch->scratch, n16,
        ch->flag, ch->counter, ggml_cuda_d149_timeout_ticks(dctx->device), 1);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_submit(dctx->stream());
}
#endif

static bool ggml_cuda_d149_spin_handoff(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_ROCM_SPIN_HANDOFF");
        const bool on = env == nullptr || atoi(env) != 0;
        if (on) {
            GGML_LOG_INFO("ROCm cross-device spin handoff enabled (GGML_ROCM_SPIN_HANDOFF=0 disables)\n");
        }
        return on;
    }();
    // larger (prompt) copies keep the regular path: the destination would spin for the whole
    // source graph, and the host round trip is negligible there
    static const size_t max_bytes = [] {
        const char * env = getenv("GGML_ROCM_SPIN_HANDOFF_MAX_BYTES");
        return env ? (size_t) std::max(0LL, atoll(env)) : (size_t) 1024*1024;
    }();
    // R177: a small batch can still have a slow source graph (more routed experts than the cache takes, so whole
    // tensors come from RAM or disk); the destination would spin past its 1 s limit and the process would abort
    if (ctx_src->d149_slow_graph) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(dst);
    if (!enabled || nbytes == 0 || nbytes > max_bytes || nbytes % 16 != 0 ||
            (uintptr_t) src->data % 16 != 0 || (uintptr_t) dst->data % 16 != 0 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != nbytes) {
        return false;
    }

    auto & ch_ptr = ctx_dst->d149_channels[dst->data];
    if (!ch_ptr) {
        ch_ptr = std::make_unique<ggml_backend_cuda_context::d149_channel>();
    }
    auto & ch = *ch_ptr;
    if (ch.src_device >= 0 && ch.src_device != ctx_src->device) {
        return false; // one producer device per channel
    }
    static const bool trace = getenv("GGML_TRACE_ROCM_SPIN_HANDOFF") != nullptr;
    if (ch.flag != nullptr) {
        const uint32_t err = ((volatile uint32_t *) ch.flag)[1];
        if (err != 0) {
            GGML_ABORT("ROCm cross-device spin handoff timed out (%s side; set GGML_ROCM_SPIN_HANDOFF=0)",
                err == 1 ? "destination" : "source");
        }
        if (trace) {
            const volatile uint32_t * f = ch.flag;
            GGML_LOG_INFO("GGML_TRACE_ROCM_SPIN_HANDOFF: dst=%d tensor=%s seq=%u spin_ms=%.3f flag_to_end_ms=%.3f\n", ctx_dst->device, dst->name,
                f[0], f[3] / 1e5, (uint32_t) (f[5] - f[4]) / 1e5);
        }
    } else {
        void * p = nullptr;
        if (hipHostMalloc(&p, 64, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        ch.flag = (uint32_t *) p;
        for (int i = 0; i < 16; ++i) {
            ((volatile uint32_t *) ch.flag)[i] = 0;
        }
        ggml_cuda_set_device(ctx_dst->device);
        CUDA_CHECK(cudaMalloc((void **) &ch.counter, 256));
        CUDA_CHECK(cudaMemset(ch.counter, 0, 256));
        CUDA_CHECK(cudaDeviceSynchronize());
        ggml_cuda_set_device(ctx_src->device);
        CUDA_CHECK(cudaMalloc((void **) &ch.src_counter, 256));
        CUDA_CHECK(cudaMemset(ch.src_counter, 0, 256));
        CUDA_CHECK(cudaDeviceSynchronize());
        ch.src_device = ctx_src->device;
        ch.dst_ctx = ctx_dst;
    }

    const int n16 = (int) (nbytes / 16);

#ifdef USE_CUDA_GRAPH
    // D149: the source graph that just ran may already contain this put (predicted from its
    // previous run); otherwise launch it now and record it so the next capture includes it.
    // R172: puts of this channel that the graph launched ahead of the match are consumed in order
    // first. The same graph object runs at every KV length, and the KQ mask that crosses the split
    // grows by a 256-cell tile at a time: the prediction recorded at the old size still launched,
    // the destination's get took that transfer, and the right one was later drained into scratch
    // (every mask row past the old size came from an older transfer: NaN at -ub 1..4 from the
    // first tile boundary, wrong rows in verify batches).
    ggml_cuda_graph * last = ctx_src->d149_last_graph;
    bool predicted = false;
    if (last != nullptr) {
        bool drained = false;
        for (auto & p : last->d149_puts) {
            if (p.consumed || p.ch != &ch) {
                continue;
            }
            if (p.src == src->data && p.n16 == n16) {
                p.consumed = true;
                predicted  = true;
                break;
            }
            if (ggml_cuda_d149_trace()) {
                GGML_LOG_INFO("D149 handoff: stale graph=%p ch=%p src=%p n16=%d (now src=%p n16=%d)\n", (void *) last, p.ch, p.src,
                    p.n16, src->data, n16);
            }
            ggml_cuda_d149_drain(&ch, p.n16);
            p.ch    = nullptr;
            drained = true;
        }
        if (drained) {
            last->d149_puts.erase(std::remove_if(last->d149_puts.begin(), last->d149_puts.end(),
                [](const ggml_cuda_graph::d149_put & p) { return p.ch == nullptr; }), last->d149_puts.end());
            last->d149_dirty = true;
            ggml_cuda_set_device(ctx_src->device);
        }
    }
#else
    const bool predicted = false;
#endif

    if (ch.capacity < nbytes) {
        if (ch.host != nullptr) {
            // captured graphs on both sides may reference the old buffer: the destination's
            // pending signature contains the address, the source's predicted puts are dropped
            ggml_cuda_set_device(ctx_dst->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            ggml_cuda_set_device(ctx_src->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFreeHost(ch.host));
            ch.host = nullptr;
            ch.capacity = 0;
            if (ch.scratch != nullptr) {
                ggml_cuda_set_device(ctx_dst->device);
                CUDA_CHECK(cudaFree(ch.scratch));
                ch.scratch = nullptr;
            }
#ifdef USE_CUDA_GRAPH
            for (auto & it : ctx_src->cuda_graphs) {
                auto & puts = it.second->d149_puts;
                const size_t n0 = puts.size();
                puts.erase(std::remove_if(puts.begin(), puts.end(), [&](const ggml_cuda_graph::d149_put & p) { return p.ch == &ch; }), puts.end());
                if (puts.size() != n0) {
                    it.second->d149_dirty = true;
                }
            }
#endif
        }
        const size_t cap = std::max<size_t>(nbytes, 128*1024);
        if (hipHostMalloc(&ch.host, cap, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            (void) hipGetLastError();
            ch.host = nullptr;
            return false;
        }
        ch.capacity = cap;
    }
    if (ggml_cuda_d149_trace()) {
        const volatile uint32_t * f = ch.flag;
        GGML_LOG_INFO("D149 handoff: %s ch=%p src=%s(%p) dst=%s n16=%d last=%p flag=%u ack=%u get_exp=%u put_seq=%u err=%u\n",
            predicted ? "predicted" : "standalone", (void *) &ch, src->name, src->data, dst->name, n16,
            (void *) ctx_src->d149_last_graph, f[0], f[2], f[6], f[7], f[1]);
    }
    if (!predicted) {
        ggml_cuda_set_device(ctx_src->device);
        k_d149_handoff_put<<<1, 1024, 0, ctx_src->stream()>>>((const uint4 *) src->data, (uint4 *) ch.host, n16,
            ch.flag, ch.src_counter, ggml_cuda_d149_timeout_ticks(ctx_src->device));
        CUDA_CHECK(cudaGetLastError());
        // submit the source side now; the destination does not wait on it through the runtime
        ggml_cuda_submit(ctx_src->stream());
#ifdef USE_CUDA_GRAPH
        static const bool predict = [] {
            const char * env = getenv("GGML_ROCM_SPIN_HANDOFF_PREDICT");
            return env == nullptr || atoi(env) != 0;
        }();
        const ggml_cgraph * lcg = ctx_src->d149_last_cgraph;
        bool in_last = false;
        for (int i = lcg ? lcg->n_nodes - 1 : -1; i >= 0 && !in_last; --i) {
            in_last = lcg->nodes[i]->data == src->data;
        }
        if (predict && last != nullptr && in_last) {
            last->d149_puts.push_back({ &ch, src->data, n16, true });
            last->d149_dirty = true;
            if (ggml_cuda_d149_trace()) {
                GGML_LOG_INFO("D149 handoff: append graph=%p n_puts=%zu\n", (void *) last, last->d149_puts.size());
            }
        }
#endif
    }

    ctx_dst->d149_pending.push_back({ &ch, dst->data, n16 });
    return true;
}

#ifdef USE_CUDA_GRAPH
// D149: source side, before the next graph compute on this context. Predicted puts of the
// previous graph that the scheduler did not request are drained on the destination (keeps the
// sequence counters in lockstep) and dropped from the prediction.
static void ggml_cuda_d149_finalize_last_graph(ggml_backend_cuda_context * ctx) {
    ggml_cuda_graph * last = ctx->d149_last_graph;
    ctx->d149_last_graph = nullptr;
    if (last == nullptr || last->d149_puts.empty()) {
        return;
    }
    bool dropped = false;
    for (auto & p : last->d149_puts) {
        if (!p.consumed) {
            auto * ch = (ggml_backend_cuda_context::d149_channel *) p.ch;
            if (ggml_cuda_d149_trace()) {
                GGML_LOG_INFO("D149 handoff: drain graph=%p ch=%p src=%p n16=%d\n", (void *) last, p.ch, p.src, p.n16);
            }
            ggml_cuda_d149_drain(ch, p.n16);
            p.ch = nullptr;
            dropped = true;
        }
        p.consumed = false;
    }
    if (dropped) {
        last->d149_puts.erase(std::remove_if(last->d149_puts.begin(), last->d149_puts.end(),
            [](const ggml_cuda_graph::d149_put & p) { return p.ch == nullptr; }), last->d149_puts.end());
        last->d149_dirty = true;
    }
    ggml_cuda_set_device(ctx->device);
}

// launched at the end of the source graph evaluation (captured into the graph); a prediction
// whose source is no longer a node of this graph is dropped (never launched, never drained)
static void ggml_cuda_d149_launch_predicted_puts(ggml_backend_cuda_context * ctx, ggml_cuda_graph * graph, const ggml_cgraph * cgraph,
        const bool capturing) {
    auto & puts = graph->d149_puts;
    for (auto & p : puts) {
        bool found = false;
        for (int i = cgraph->n_nodes - 1; i >= 0 && !found; --i) {
            const ggml_tensor * n = cgraph->nodes[i];
            found = n->data == p.src && ggml_nbytes(n) >= (size_t) p.n16 * 16;
        }
        if (!found) {
            if (ggml_cuda_d149_trace()) {
                GGML_LOG_INFO("D149 handoff: drop graph=%p ch=%p src=%p\n", (void *) graph, p.ch, p.src);
            }
            p.ch = nullptr;
            continue;
        }
        if (ggml_cuda_d149_trace()) {
            GGML_LOG_INFO("D149 handoff: launch predicted graph=%p ch=%p src=%p n16=%d\n", (void *) graph, p.ch, p.src, p.n16);
        }
        const auto * ch = (const ggml_backend_cuda_context::d149_channel *) p.ch;
        k_d149_handoff_put<<<1, 1024, 0, ctx->stream()>>>((const uint4 *) p.src, (uint4 *) ch->host, p.n16,
            ch->flag, ch->src_counter, ggml_cuda_d149_timeout_ticks(ctx->device));
    }
    puts.erase(std::remove_if(puts.begin(), puts.end(), [](const ggml_cuda_graph::d149_put & p) { return p.ch == nullptr; }), puts.end());
    CUDA_CHECK(cudaGetLastError());
    if (!capturing && !puts.empty()) {
        // a destination graph spins on these puts without the runtime knowing: they must be
        // submitted now, or the host may block on the destination before the source is flushed
        ggml_cuda_submit(ctx->stream());
    }
}
#endif
#endif

#if defined(GGML_USE_HIP)
// R172 K12: the D147 stage copied by a kernel that reads the pinned ring itself. A hipMemcpyAsync from host
// memory is a DMA command whose completion the compute queue has to wait for: ~100+ us of stream time each on
// Windows, and a decode split takes up to 12 of them right before its graph (on ROCm1 that wait sat on the
// critical path of every token). A kernel launch costs ~1.5 us; the ring is coherent mapped memory, as for
// the D149 handoff, so the kernel sees what the host wrote before the launch.
static __global__ void k_h2d_stage_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst, const int n16,
        const char * __restrict__ src_tail, char * __restrict__ dst_tail, const int n_tail) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) {
        dst[i] = src[i];
    }
    if (i < n_tail) {
        dst_tail[i] = src_tail[i];
    }
}

static bool ggml_cuda_h2d_kernel_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_H2D_KERNEL");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}
#endif

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    // D147: small host -> device split inputs (positions, masks, k-pool indices,
    // CPU-computed embeddings). Without this path the scheduler falls back to a
    // synchronize + blocking memcpy per tensor, ~40-110 us each on Windows HIP,
    // ~2 ms per decode token on Qwen4-35B-A3B (25 inputs over two GPUs).
    // The bytes are snapshotted into a pinned ring at submit, so the caller may
    // overwrite the source immediately. GGML_CUDA_H2D_STAGE=0 disables it.
    if (!ggml_backend_is_cuda(backend_src) && ggml_backend_is_cuda(backend_dst) &&
            buf_src != nullptr && ggml_backend_buffer_is_host(buf_src) &&
            buf_dst != nullptr && ggml_backend_buffer_is_cuda(buf_dst) &&
            ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
            !ggml_cuda_q3k_padded_storage_tensor_physical(dst)) {
        static const bool h2d_stage = [] {
            const char * env = getenv("GGML_CUDA_H2D_STAGE");
            return env == nullptr || atoi(env) != 0;
        }();
        constexpr size_t H2D_STAGE_MAX   = 256*1024;
        constexpr size_t H2D_RING_CAP    = 8*1024*1024;
        constexpr size_t H2D_RING_ALIGN  = 256;

        ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend_dst->context;
        ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;
        const size_t nbytes = ggml_nbytes(dst);

        if (!h2d_stage || nbytes > H2D_STAGE_MAX || ctx->device != buf_ctx_dst->device) {
            return false;
        }
        if (nbytes == 0) {
            return true;
        }

        ggml_cuda_set_device(ctx->device);
        if (ctx->h2d_ring == nullptr) {
#if defined(GGML_USE_HIP)
            if (ggml_cuda_h2d_kernel_enabled()) {
                // R172 K12: read by k_h2d_stage_copy, so coherent and mapped (freed with cudaFreeHost as before)
                void * p = nullptr;
                if (hipHostMalloc(&p, H2D_RING_CAP, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
                    (void) hipGetLastError();
                    p = nullptr;
                }
                ctx->h2d_ring = (char *) p;
            } else
#endif
            ctx->h2d_ring = (char *) ggml_cuda_host_malloc(H2D_RING_CAP);
            if (ctx->h2d_ring == nullptr) {
                return false;
            }
            ctx->h2d_ring_cap = H2D_RING_CAP;
            ctx->h2d_ring_off = 0;
        }
        if (ctx->h2d_ring_off + nbytes > ctx->h2d_ring_cap) {
            // every earlier copy out of the ring must have finished before reuse
            CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
            ctx->h2d_ring_off = 0;
        }
        char * stage = ctx->h2d_ring + ctx->h2d_ring_off;
        ctx->h2d_ring_off += (nbytes + H2D_RING_ALIGN - 1) & ~(H2D_RING_ALIGN - 1);

        memcpy(stage, src->data, nbytes);
        if (ctx->gated) {
            ctx->gate_stages.push_back({ src->data, stage, nbytes });
        }
#if defined(GGML_USE_HIP)
        if (ggml_cuda_h2d_kernel_enabled()) {
            // the stage is 256-aligned; the 16-byte part needs dst aligned too, otherwise copy bytes
            const bool  a16    = ((uintptr_t) dst->data % 16) == 0;
            const int   n16    = a16 ? (int) (nbytes / 16) : 0;
            const int   n_tail = (int) (nbytes - (size_t) n16 * 16);
            const int   n_thr  = std::max(n16, n_tail);
            // R178: without a tail the pointers must stay inside their buffers. HIP looks up the allocation of every
            // pointer argument, used or not: a stage that ends exactly at the end of the ring gave the address of
            // the next allocation, and one that has no memory on this device crashed the queue thread.
            const size_t tail_off = n_tail > 0 ? (size_t) n16 * 16 : 0;
            k_h2d_stage_copy<<<(n_thr + 255) / 256, 256, 0, ctx->stream()>>>((const uint4 *) stage, (uint4 *) dst->data, n16,
                stage + tail_off, (char *) dst->data + tail_off, n_tail);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#endif
        CUDA_CHECK(cudaMemcpyAsync(dst->data, stage, nbytes, cudaMemcpyHostToDevice, ctx->stream()));
        return true;
    }

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    if (ggml_cuda_q3k_padded_storage_tensor_physical(src) || ggml_cuda_q3k_padded_storage_tensor_physical(dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        if (cuda_ctx_src->device == cuda_ctx_dst->device) {
            // R200: one queue for both, the copy stands between the work before it and the graph that reads it
            if (cuda_ctx_src->share != nullptr && cuda_ctx_src->share == cuda_ctx_dst->share) {
                if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || !ggml_cuda_copy_small(*cuda_ctx_dst, src->data, dst->data, ggml_nbytes(dst))) {
                    ggml_cuda_set_device(cuda_ctx_dst->device);
                    CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_dst->stream()));
                }
                return true;
            }
            // R188: dst can still be in use by the work queued on its own stream. The copy of the hidden rows into the
            // MTP draft graph overwrote the inputs of the catch-up graph before it, in the same compute buffer.
            // An idle stream needs no event (0.1 ms each on Windows HIP).
            ggml_cuda_set_device(cuda_ctx_dst->device);
            if (cudaStreamQuery(cuda_ctx_dst->stream()) != cudaSuccess) {
                (void) cudaGetLastError();
                if (!cuda_ctx_dst->copy_event) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));
            }

            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            if (!ggml_cuda_peer_copy_enabled()) {
#if defined(GGML_USE_HIP) && defined(_WIN32)
                // R250: on by default. The copy waits in the queues of both cards, not on the host, so the first card starts
                // the next part of a prompt while the second one still computes: Qwen4 7680 -> 8927 t/s at -ub 1024. Both
                // queues keep the order, so a new layout of the compute buffer is safe, which it is not with two copies of
                // the split inputs (GGML_SCHED_PIPELINE_COPIES). GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=0 turns it off.
                static const bool async_host_stage = [] {
                    const char * env = getenv("GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE");
                    const bool enabled = env == nullptr || atoi(env) != 0;
                    if (enabled) {
                        GGML_LOG_INFO("ROCm async cross-device host staging enabled\n");
                    }
                    return enabled;
                }();
                static const bool trace_async_host_stage =
                    getenv("GGML_TRACE_ROCM_ASYNC_CROSS_DEVICE_STAGE") != nullptr;
                if (ggml_cuda_d149_spin_handoff(cuda_ctx_src, cuda_ctx_dst, src, dst)) {
                    return true;
                }
                if (!async_host_stage) {
                    return false;
                }

                // pinned memory: a batch of 32768 tokens (NemoChonk) took 1.9 GB and was not faster; below the limit about 128 MiB
                constexpr size_t ASYNC_STAGE_MAX   = 64*1024*1024;
                constexpr size_t ASYNC_STAGE_TOTAL = 128*1024*1024;
                const size_t nbytes = ggml_nbytes(dst);
                if (nbytes == 0 || nbytes > ASYNC_STAGE_MAX) {
                    return false;
                }
                const size_t n_slots = std::min(ggml_backend_cuda_context::ASYNC_HOST_STAGE_SLOTS, std::max<size_t>(2, ASYNC_STAGE_TOTAL / nbytes));
                const size_t i_slot  = cuda_ctx_src->async_host_stage_cursor++ % n_slots;
                auto & slot = cuda_ctx_src->async_host_stage_slots[i_slot];

                if (slot.pending) {
                    ggml_cuda_set_device(slot.destination_device);
                    CUDA_CHECK(cudaEventSynchronize(slot.destination_done));
                    slot.pending = false;
                }

                const bool devices_changed = slot.source_device != cuda_ctx_src->device ||
                    slot.destination_device != cuda_ctx_dst->device;
                if (devices_changed) {
                    if (slot.source_ready != nullptr) {
                        ggml_cuda_set_device(slot.source_device);
                        CUDA_CHECK(cudaEventDestroy(slot.source_ready));
                        slot.source_ready = nullptr;
                    }
                    if (slot.destination_done != nullptr) {
                        ggml_cuda_set_device(slot.destination_device);
                        CUDA_CHECK(cudaEventDestroy(slot.destination_done));
                        slot.destination_done = nullptr;
                    }
                    slot.source_device = cuda_ctx_src->device;
                    slot.destination_device = cuda_ctx_dst->device;
                }

                if (slot.capacity < nbytes) {
                    if (slot.host != nullptr) {
                        CUDA_CHECK(cudaFreeHost(slot.host));
                        slot.host = nullptr;
                        slot.capacity = 0;
                    }
                    slot.host = ggml_cuda_host_malloc(nbytes);
                    if (slot.host == nullptr) {
                        return false;
                    }
                    slot.capacity = nbytes;
                }

                // D149: GPU-side handoff. The source stream writes a sequence number into
                // coherent pinned memory after the D2H copy and the destination command
                // processor waits on it (hipStreamWriteValue32 / hipStreamWaitValue32), so the
                // destination graph is queued ahead and starts without a host round trip. A
                // cross-device event wait on Windows ROCm is resolved by the runtime on the host.
                // GGML_ROCM_CROSS_DEVICE_WAIT_VALUE=0 restores the event wait.
                static const bool wait_value = [] {
                    const char * env = getenv("GGML_ROCM_CROSS_DEVICE_WAIT_VALUE");
                    if (env != nullptr && atoi(env) == 0) {
                        return false;
                    }
                    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
                        int supported = 0;
                        if (hipDeviceGetAttribute(&supported, hipDeviceAttributeCanUseStreamWaitValue, d) != hipSuccess || !supported) {
                            (void) hipGetLastError();
                            GGML_LOG_INFO("ROCm cross-device wait-value handoff unsupported on device %d\n", d);
                            return false;
                        }
                    }
                    GGML_LOG_INFO("ROCm cross-device wait-value handoff enabled\n");
                    return true;
                }();
                if (wait_value && slot.flag == nullptr) {
                    void * flag = nullptr;
                    if (hipHostMalloc(&flag, 256, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
                        (void) hipGetLastError();
                        flag = nullptr;
                    }
                    slot.flag = (uint32_t *) flag;
                    if (slot.flag != nullptr) {
                        *(volatile uint32_t *) slot.flag = 0;
                        slot.seq = 0;
                    }
                }
                bool use_wait_value = wait_value && slot.flag != nullptr;

                ggml_cuda_set_device(cuda_ctx_src->device);
                if (slot.source_ready == nullptr) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&slot.source_ready, cudaEventDisableTiming));
                }
                cuda_ctx_src->async_host_stage_open = true;
                cuda_ctx_dst->async_host_stage_open = true;
                CUDA_CHECK(cudaMemcpyAsync(slot.host, src->data, nbytes, cudaMemcpyDeviceToHost, cuda_ctx_src->stream()));
                CUDA_CHECK(cudaEventRecord(slot.source_ready, cuda_ctx_src->stream()));
                if (use_wait_value) {
                    slot.seq++;
                    const hipError_t wst = hipStreamWriteValue32(cuda_ctx_src->stream(), slot.flag, slot.seq, 0);
                    if (wst != hipSuccess) {
                        (void) hipGetLastError();
                        GGML_LOG_WARN("ROCm hipStreamWriteValue32 failed (%s); using the event wait\n", hipGetErrorString(wst));
                        use_wait_value = false;
                    } else {
                        // submit now: the destination waits on this write in its own queue
                        ggml_cuda_submit(cuda_ctx_src->stream());
                    }
                }

                ggml_cuda_set_device(cuda_ctx_dst->device);
                if (slot.destination_done == nullptr) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&slot.destination_done, cudaEventDisableTiming));
                }
                cudaError_t async_status = use_wait_value
                    ? hipStreamWaitValue32(cuda_ctx_dst->stream(), slot.flag, slot.seq, hipStreamWaitValueGte, 0xFFFFFFFFu)
                    : cudaStreamWaitEvent(cuda_ctx_dst->stream(), slot.source_ready, 0);
                if (async_status == cudaSuccess) {
                    async_status = cudaMemcpyAsync(
                        dst->data, slot.host, nbytes, cudaMemcpyHostToDevice, cuda_ctx_dst->stream());
                }
                if (async_status != cudaSuccess) {
                    GGML_LOG_WARN(
                        "ROCm async cross-device host staging unavailable for %d -> %d: %s; using synchronous fallback\n",
                        cuda_ctx_src->device, cuda_ctx_dst->device, cudaGetErrorString(async_status));
                    (void) cudaGetLastError();
                    ggml_cuda_set_device(cuda_ctx_src->device);
                    CUDA_CHECK(cudaEventSynchronize(slot.source_ready));
                    return false;
                }
                CUDA_CHECK(cudaEventRecord(slot.destination_done, cuda_ctx_dst->stream()));
                slot.pending = true;

                if (trace_async_host_stage) {
                    GGML_LOG_INFO(
                        "GGML_TRACE_ROCM_ASYNC_CROSS_DEVICE_STAGE: src=%d dst=%d tensor=%s bytes=%zu slot=%zu\n",
                        cuda_ctx_src->device, cuda_ctx_dst->device, src->name, nbytes, i_slot);
                }
                return true;
#else
                return false;
#endif
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        if (ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_cuda_copy_small(*cuda_ctx_src, src->data, dst->data, ggml_nbytes(dst))) {
            return true;
        }
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

#if defined(GGML_USE_HIP)
static bool ggml_cuda_timeline_enabled();
static void ggml_cuda_timeline_sync(int dev, int64_t h_begin, int64_t h_end);
#endif

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

#if defined(GGML_USE_HIP)
    if (ggml_cuda_timeline_enabled()) {
        const int64_t t0 = ggml_time_us();
        const bool    idle = ggml_cuda_wait_end(*cuda_ctx);
        ggml_cuda_timeline_sync(cuda_ctx->device, t0, ggml_time_us());
        if (idle) {
            ggml_cuda_expert_feed_busy(cuda_ctx, false);
            ggml_cuda_lmoe_busy(cuda_ctx, false);
        }
        return;
    }
#endif
    // the graph behind a gate may still ask the host for experts
    if (ggml_cuda_wait_end(*cuda_ctx)) {
        ggml_cuda_expert_feed_busy(cuda_ctx, false);
        ggml_cuda_lmoe_busy(cuda_ctx, false);
    }

    GGML_UNUSED(backend);
}
