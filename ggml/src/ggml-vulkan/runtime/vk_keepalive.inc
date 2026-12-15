// D146: Vulkan device front-end keepalive. Default on once graphs run on two or more
// devices (period 200 us); GGML_VK_KEEPALIVE_US=<period> overrides, =0 disables.
//
// The ROCm backend (D145, ggml-cuda/runtime/runtime_buffers.inc) showed that on two
// RX 9070 XT a device that receives no work for a few milliseconds runs its next graph
// of small kernels 15-20% slower, and a layer split leaves each device idle for half of
// every decode token. Vulkan shows the same gap. Measured 2026-12-02 (two RX 9070 XT,
// UD-Q4_K_M, f8 KV, A/B/B/A): spec=none decode L1/L2/L3 24.4/22.6/20.2 -> 29.2/26.4/23.0
// tok/s with 50, 200 or 1000 us alike, prefill unchanged; MTP n3 +1.5..2.5%; answers 12/12.
//
//   GGML_VK_KEEPALIVE_US=<period>       period in microseconds (default 200); 0 disables
//   GGML_VK_KEEPALIVE_WINDOW_MS=<ms>    stay active this long after the last graph (default 2000)
//
// D169: the window was 50 ms. A prompt that rebuilds the freed prompt scheduler (Qwen4, a 79-token prompt with a
// decode-scheduler limit of 64) leaves ~85 ms without a graph, the keepalive stopped and restarted, and in 3-5 of
// 20 such requests the output card then ran its decode split 54% slower (4.3 -> 6.6 ms, the other card unchanged)
// for 50-400 tokens. With a 2000 ms window, or with no keepalive at all, none in 20 (OS memory counters showed
// no residency change). Continuous decode never leaves a 50 ms gap, so its speed is unchanged.
//
// While any graph was computed within the window, a host thread keeps exactly one tiny
// command buffer (a 4-byte vkCmdFillBuffer) queued on the compute queue of every device
// that computed. A new one is submitted only after the previous one completed, so the
// keepalive never piles up behind a long graph. The thread only starts once graphs run on
// two or more devices. Submissions take the shared queue_mutex like every other submit in
// this backend.
//
// D168: the fill goes to a second queue of the compute family (device->keepalive_queue,
// GGML_VK_KEEPALIVE_QUEUE=0 for the compute queue). The H2 cross-device path submits the
// second card's graph while the first card still computes, behind a semaphore wait; on the
// compute queue the fill waited behind that graph and the second card idled through the
// first card's whole stage. Qwen3.8 2 cards 64K decode 27.1 -> 30.6 t/s, MTP n3 57.8 -> 62.3,
// Qwen4 Q4 +1%; prompt reading unchanged. Until 2026-12-14 a desktop rendered on that card
// and hid the problem.

#include <thread>

struct ggml_vk_keepalive_dev {
    vk_device         device;
    vk::CommandPool   pool;
    vk::CommandBuffer cmd;
    vk::Fence         fence;
    vk_buffer         buf;
    bool              pending = false;
};

struct ggml_vk_keepalive {
    std::mutex             mutex;      // users, thread start/stop
    std::mutex             dev_mutex;  // devs
    std::thread            thread;     // only touched under mutex
    std::atomic<bool>      running{false};
    std::atomic<bool>      stop{false};
    std::atomic<int64_t>   last_us{0};
    std::atomic<uint32_t>  device_mask{0};
    std::vector<std::unique_ptr<ggml_vk_keepalive_dev>> devs;
    int                    users = 0;
    int64_t                period_us = 0;
    int64_t                window_us = 0;

    // Intentionally never destroyed: normal shutdown goes through remove_user(). If a
    // process exits with backends still alive, the thread keeps valid state until the
    // process ends instead of joining from a static destructor or DLL unload path.
    static ggml_vk_keepalive & get() {
        static ggml_vk_keepalive * instance = new ggml_vk_keepalive();
        return *instance;
    }

    static int64_t env_period_us() {
        static const int64_t period = [] {
            const char * env = getenv("GGML_VK_KEEPALIVE_US");
            return (env && env[0] != '\0') ? (int64_t) std::atoll(env) : (int64_t) 200;
        }();
        return period;
    }

    // releases whatever was created; safe on a partially created entry
    static void destroy_dev(ggml_vk_keepalive_dev & d) noexcept {
        if (!d.device) {
            return;
        }
        vk::Device dev = d.device->device;
        if (d.pending && d.fence) {
            try {
                (void) dev.waitForFences({ d.fence }, VK_TRUE, UINT64_MAX);
            } catch (...) {
                // device lost: nothing left to wait for
            }
            d.pending = false;
        }
        if (d.fence) {
            dev.destroyFence(d.fence);
            d.fence = nullptr;
        }
        if (d.pool) {
            // destroying the pool frees its command buffer
            dev.destroyCommandPool(d.pool);
            d.pool = nullptr;
            d.cmd = nullptr;
        }
        d.buf.reset();
        d.device.reset();
    }

    static std::unique_ptr<ggml_vk_keepalive_dev> create_dev(vk_device & device) {
        auto d = std::make_unique<ggml_vk_keepalive_dev>();
        d->device = device;
        try {
            d->buf = ggml_vk_create_buffer_device(device, 256);
            d->pool = device->device.createCommandPool(vk::CommandPoolCreateInfo(
                vk::CommandPoolCreateFlags(), device->compute_queue.queue_family_index));
            d->cmd = device->device.allocateCommandBuffers(vk::CommandBufferAllocateInfo(
                d->pool, vk::CommandBufferLevel::ePrimary, 1))[0];
            d->cmd.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlags()));
            d->cmd.fillBuffer(d->buf->buffer, 0, 4, 0);
            d->cmd.end();
            d->fence = device->device.createFence(vk::FenceCreateInfo());
        } catch (...) {
            destroy_dev(*d);
            throw;
        }
        return d;
    }

    void submit_idle_devices() {
        const uint32_t mask = device_mask.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(dev_mutex);
        for (auto & dp : devs) {
            ggml_vk_keepalive_dev & d = *dp;
            if (d.device->idx >= 32 || !(mask & (1u << d.device->idx))) {
                continue;
            }
            vk::Device dev = d.device->device;
            if (d.pending) {
                if (dev.getFenceStatus(d.fence) != vk::Result::eSuccess) {
                    continue; // previous keepalive still queued behind real work
                }
                d.pending = false;
            }
            dev.resetFences({ d.fence });
            vk::SubmitInfo si(0, nullptr, nullptr, 1, &d.cmd);
            // D168: own queue when the device has one, so the fill does not wait behind a graph queued early
            vk::Queue queue = d.device->keepalive_queue ? d.device->keepalive_queue : d.device->compute_queue.queue;
            try {
                std::lock_guard<std::mutex> guard(queue_mutex);
                queue.submit({ si }, d.fence);
                d.pending = true;
            } catch (const vk::SystemError & e) {
                GGML_LOG_WARN("%s: keepalive submit failed on %s: %s\n", __func__, d.device->name.c_str(), e.what());
            }
        }
    }

    void run() {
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
            try {
                submit_idle_devices();
            } catch (const std::exception & e) {
                // e.g. device lost: stop keeping devices awake, the compute path reports the error.
                // `running` stays set so the thread is not restarted for this process.
                GGML_LOG_WARN("%s: Vulkan keepalive stopped: %s\n", __func__, e.what());
                return;
            }
        }
    }

    // called from every graph compute; registers the device and starts the thread
    // once two or more devices have computed
    void touch(vk_device & device) {
        const int64_t period = env_period_us();
        if (period <= 0 || device->idx >= 32) {
            return;
        }
        last_us.store(ggml_time_us(), std::memory_order_relaxed);
        const uint32_t bit = 1u << device->idx;
        uint32_t mask = device_mask.load(std::memory_order_relaxed);
        if (!(mask & bit)) {
            {
                std::lock_guard<std::mutex> lock(dev_mutex);
                bool known = false;
                for (auto & dp : devs) {
                    known = known || dp->device->idx == device->idx;
                }
                if (!known) {
                    try {
                        devs.push_back(create_dev(device));
                    } catch (const std::exception & e) {
                        GGML_LOG_WARN("%s: keepalive disabled on %s: %s\n", __func__, device->name.c_str(), e.what());
                        return;
                    }
                }
            }
            mask = device_mask.fetch_or(bit) | bit;
        }
        // only a multi-device split leaves devices idle between their stages
        if ((mask & (mask - 1)) == 0) {
            return;
        }
        if (!running.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!running.load(std::memory_order_relaxed) && users > 0) {
                period_us = period;
                const char * win = getenv("GGML_VK_KEEPALIVE_WINDOW_MS");
                window_us = (win ? (int64_t) std::atoll(win) : 2000) * 1000;
                stop = false;
                thread = std::thread([this] { run(); });
                running.store(true, std::memory_order_release);
                GGML_LOG_INFO("%s: Vulkan device keepalive every %lld us while active (window %lld ms, %s)\n",
                    __func__, (long long) period_us, (long long) (window_us / 1000),
                    device->keepalive_queue ? "own queue" : "compute queue");
            }
        }
    }

    void add_user() {
        std::lock_guard<std::mutex> lock(mutex);
        users++;
    }

    // The last backend context stops the thread and releases the per-device resources.
    // The whole transition runs under `mutex`, so a new context cannot register or start
    // a thread until the cleanup is finished (the worker never takes `mutex`).
    void remove_user() {
        std::lock_guard<std::mutex> lock(mutex);
        if (--users > 0) {
            return;
        }
        stop = true;
        if (thread.joinable()) {
            thread.join();
        }
        running.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> dev_lock(dev_mutex);
        for (auto & dp : devs) {
            destroy_dev(*dp);
        }
        devs.clear();
        device_mask = 0;
    }
};
