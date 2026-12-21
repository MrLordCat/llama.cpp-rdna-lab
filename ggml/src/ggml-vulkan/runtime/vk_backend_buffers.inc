// GGML Vulkan buffer and buffer-type backend interfaces.
// backend interface

#define UNUSED GGML_UNUSED

// device backend

static bool ggml_backend_buffer_is_vk(ggml_backend_buffer_t buffer) {
    return buffer->buft->iface.get_name == ggml_backend_vk_buffer_type_name;
}

static void ggml_backend_vk_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    VK_LOG_MEMORY("ggml_backend_vk_buffer_free_buffer()");
    ggml_backend_vk_buffer_context * ctx = (ggml_backend_vk_buffer_context *)buffer->context;
    ggml_vk_destroy_buffer(ctx->dev_buffer);
    delete ctx;
}

static void * ggml_backend_vk_buffer_get_base(ggml_backend_buffer_t buffer) {
    return vk_ptr_base;

    UNUSED(buffer);
}

static enum ggml_status ggml_backend_vk_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_init_tensor(" << buffer << " (" << buffer->context << "), " << tensor << ")");
    if (tensor->view_src != nullptr) {
        GGML_ASSERT(tensor->view_src->buffer->buft == buffer->buft);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_vk_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_memset_tensor(" << buffer << ", " << tensor << ", " << value << ", " << offset << ", " << size << ")");
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)buffer->context;
    vk_buffer buf = buf_ctx->dev_buffer;

    if (size == 0) {
        return;
    }

    uint32_t val32 = (uint32_t)value * 0x01010101;
    size_t device_offset = offset / ggml_type_size(tensor->type) * ggml_vk_device_type_size(tensor->type)
        + offset % ggml_type_size(tensor->type);
    size_t device_size = size / ggml_type_size(tensor->type) * ggml_vk_device_type_size(tensor->type)
        + size % ggml_type_size(tensor->type);
    ggml_vk_buffer_memset(buf, vk_tensor_view_offset(tensor) + device_offset, val32, device_size);
}

static void ggml_backend_vk_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_set_tensor(" << buffer << ", " << tensor << ", " << data << ", " << offset << ", " << size << ")");
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)buffer->context;
    vk_buffer buf = buf_ctx->dev_buffer;

    if (size == 0) {
        return;
    }

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        ggml_vk_buffer_write_padded(buf, vk_tensor_view_offset(tensor), offset, data, size, tensor->type);
    } else {
        ggml_vk_buffer_write(buf, vk_tensor_view_offset(tensor) + offset, data, size);
    }
}

static void ggml_backend_vk_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset,
                                                 size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_set_tensor_2d(" << buffer << ", " << tensor << ", " << data << ", " << offset << ", " << size << ", " <<
                 n_copies << ", " << stride_tensor << ", " << stride_data << ")");
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)buffer->context;
    vk_buffer buf = buf_ctx->dev_buffer;

    if (size == 0) {
        return;
    }

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        ggml_vk_buffer_write_2d_padded(buf, vk_tensor_view_offset(tensor), offset, data, stride_data, stride_tensor, size, n_copies, tensor->type);
    } else {
        ggml_vk_buffer_write_2d(buf, vk_tensor_view_offset(tensor) + offset, data, stride_data, stride_tensor, size, n_copies);
    }
}

static void ggml_backend_vk_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_get_tensor(" << buffer << ", " << tensor << ", " << data << ", " << offset << ", " << size << ")");
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)buffer->context;

    if (size == 0) {
        return;
    }

    vk_buffer buf = buf_ctx->dev_buffer;

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        ggml_vk_buffer_read_padded(buf, vk_tensor_view_offset(tensor), offset, data, size, tensor->type);
    } else {
        ggml_vk_buffer_read(buf, vk_tensor_view_offset(tensor) + offset, data, size);
    }
}

static void ggml_backend_vk_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset,
                                                 size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    VK_LOG_DEBUG("ggml_backend_vk_buffer_get_tensor_2d(" << buffer << ", " << tensor << ", " << data << ", " << offset << ", " << size << ", " <<
                 n_copies << ", " << stride_tensor << ", " << stride_data << ")");
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)buffer->context;

    if (size == 0) {
        return;
    }

    vk_buffer buf = buf_ctx->dev_buffer;

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        ggml_vk_buffer_read_2d_padded(buf, vk_tensor_view_offset(tensor), offset, data, stride_tensor, stride_data, size, n_copies, tensor->type);
    } else {
        ggml_vk_buffer_read_2d(buf, vk_tensor_view_offset(tensor) + offset, data, stride_tensor, stride_data, size, n_copies);
    }
}

static bool ggml_backend_vk_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_nbytes(src) == 0) {
        return true;
    }

    if (ggml_backend_buffer_is_vk(src->buffer)) {
        ggml_backend_vk_buffer_context * src_buf_ctx = (ggml_backend_vk_buffer_context *)src->buffer->context;
        ggml_backend_vk_buffer_context * dst_buf_ctx = (ggml_backend_vk_buffer_context *)dst->buffer->context;

        vk_buffer src_buf = src_buf_ctx->dev_buffer;
        vk_buffer dst_buf = dst_buf_ctx->dev_buffer;

        ggml_vk_buffer_copy(dst_buf, vk_tensor_view_offset(dst), src_buf, vk_tensor_view_offset(src), ggml_vk_device_size(src));

        return true;
    }
    return false;

    UNUSED(buffer);
}

static void ggml_backend_vk_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_vk_buffer_context * ctx = (ggml_backend_vk_buffer_context *)buffer->context;

    ggml_vk_buffer_memset(ctx->dev_buffer, 0, value, buffer->size);
}

static ggml_backend_buffer_i ggml_backend_vk_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_vk_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_vk_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_vk_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_vk_buffer_clear,
    /* .reset           = */ NULL,
};

// vk buffer type
static const char * ggml_backend_vk_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_vk_buffer_type_context * ctx = (ggml_backend_vk_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_vk_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    VK_LOG_MEMORY("ggml_backend_vk_buffer_type_alloc_buffer(" << size << ")");
    ggml_backend_vk_buffer_type_context * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;

    // V174 test hook: GGML_VK_ALLOC_FAIL_MIB=<n> fails device buffers of n MiB or more as if the VRAM were full
    // (with GGML_VK_ALLOC_FAIL_FILE only while that file exists, see ggml_vk_fail_hook_armed)
    static const size_t fail_from = [] {
        const char * e = getenv("GGML_VK_ALLOC_FAIL_MIB");
        return e != nullptr && e[0] != '\0' ? (size_t) atoll(e) << 20 : SIZE_MAX;
    }();
    if (size >= fail_from && ggml_vk_fail_hook_armed()) {
        GGML_LOG_ERROR("ggml_vulkan: %s: injected allocation failure of %zu bytes (GGML_VK_ALLOC_FAIL_MIB)\n",
                       ctx->name.c_str(), size);
        return nullptr;
    }

    vk_buffer dev_buffer = nullptr;
    try {
        dev_buffer = ggml_vk_create_buffer_device_tagged("ggml", ctx->device, size);
    } catch (const vk::SystemError& e) {
        return nullptr;
    }

    ggml_backend_vk_buffer_context * bufctx = new ggml_backend_vk_buffer_context(ctx->device, std::move(dev_buffer), ctx->name);

    return ggml_backend_buffer_init(buft, ggml_backend_vk_buffer_interface, bufctx, size);
}

static size_t ggml_backend_vk_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_vk_buffer_type_context * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    return ctx->device->properties.limits.minStorageBufferOffsetAlignment;
}

static size_t ggml_backend_vk_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_vk_buffer_type_context * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    return ctx->device->suballocation_block_size;
}

static size_t ggml_backend_vk_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_vk_device_size(tensor);

    UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num) {
    ggml_vk_instance_init();

    VK_LOG_DEBUG("ggml_backend_vk_buffer_type(" << dev_num << ")");

    vk_device dev = ggml_vk_get_device(dev_num);

    return &dev->buffer_type;
}

// host buffer type

static const char * ggml_backend_vk_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_VK_NAME "_Host";

    UNUSED(buft);
}

static const char * ggml_backend_vk_host_direct_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_VK_NAME "_Host_Direct";

    UNUSED(buft);
}

// D158: the decode block caches of every backend on this device hold the imported vk_buffer of a host
// allocation (k_host/v_host). Drop those entries before the pinned pages go away: unlike a plain VRAM
// buffer, the import is destroyed by ggml_vk_host_free and a cache left behind would point at freed host
// memory.
static void ggml_vk_host_drop_pool_caches(vk_device & device, const void * ptr) {
    vk_buffer host_buf;
    size_t host_off = 0;
    ggml_vk_host_get(device, ptr, host_buf, host_off);
    if (!host_buf) {
        return;
    }
    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    for (ggml_backend_vk_context * ctx : device->backend_ctxs) {
        auto & caches = ctx->kv_pool_caches;
        caches.erase(std::remove_if(caches.begin(), caches.end(),
            [&host_buf](const vk_kv_pool_cache & c) { return c.k_host == host_buf || c.v_host == host_buf; }),
            caches.end());
    }
}

static void ggml_backend_vk_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    VK_LOG_MEMORY("ggml_backend_vk_host_buffer_free_buffer()");
    // the shared host type is imported into device 0 only (see ggml_vk_tensor_subbuffer)
    ggml_vk_host_drop_pool_caches(vk_instance.devices[0], buffer->context);
    ggml_vk_host_free(vk_instance.devices[0], buffer->context);
}

static ggml_backend_buffer_t ggml_backend_vk_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    VK_LOG_MEMORY("ggml_backend_vk_host_buffer_type_alloc_buffer(" << size << ")");

    size += 32;  // Behave like the CPU buffer type
    void * ptr = nullptr;
    try {
        // V174 fix 7: plain RAM rather than the BAR window when the pinned import fails
        ptr = ggml_vk_host_malloc(vk_instance.devices[0], size, /*share_with_devices =*/ true, /*no_vram =*/ true);
    } catch (vk::SystemError& e) {
        GGML_LOG_WARN("ggml_vulkan: %.1f MiB of pinned host memory not available (%s); using plain RAM\n",
                      size / 1048576.0, e.what());
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_vk_host_buffer_free_buffer;

    return buffer;

    UNUSED(buft);
}

static size_t ggml_backend_vk_host_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return vk_instance.devices[0]->properties.limits.minMemoryMapAlignment;

    UNUSED(buft);
}

static size_t ggml_backend_vk_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return vk_instance.devices[0]->suballocation_block_size;

    UNUSED(buft);
}

// Should be changed to return device-specific host buffer type
// but that probably requires changes in llama.cpp
ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_vk_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_vk_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_vk_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_vk_host_buffer_type_get_alignment,
            /* .get_max_size     = */ ggml_backend_vk_host_buffer_type_get_max_size,
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_vk_reg(), 0),
        /* .context  = */ nullptr,
    };

    // Make sure device 0 is initialized
    ggml_vk_instance_init();
    ggml_vk_get_device(0);

    return &ggml_backend_vk_buffer_type_host;
}

ggml_backend_buffer_type_t ggml_backend_vk_host_direct_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_vk_buffer_type_host_direct = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_vk_host_direct_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_vk_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_vk_host_buffer_type_get_alignment,
            /* .get_max_size     = */ ggml_backend_vk_host_buffer_type_get_max_size,
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_vk_reg(), 0),
        /* .context  = */ nullptr,
    };

    ggml_vk_instance_init();
    ggml_vk_get_device(0);

    return &ggml_backend_vk_buffer_type_host_direct;
}

// D158: per-device host-direct buffer type. The OS allocation is imported into the owning device and registered
// in its pinned map, so ggml_vk_tensor_subbuffer binds it without the shared-import path. A distinct name per
// device keeps llama's buft->context map from merging the devices.
static const char * ggml_backend_vk_host_direct_dev_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_vk_buffer_type_context *) buft->context)->name.c_str();
}

static void ggml_backend_vk_host_direct_dev_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_vk_buffer_type_context *) buffer->buft->context;
    ggml_vk_host_drop_pool_caches(ctx->device, buffer->context);
    ggml_vk_host_free(ctx->device, buffer->context);
}

// Writes outside a graph (state restore, clear, ...) make the decode block caches stale; the CPU buffer
// functions do the work, these only bump ggml_vk_host_direct_generation.
static ggml_backend_buffer_i ggml_backend_vk_host_direct_cpu_iface;

// D160: Q3_K/Q6_K tensors (MoE experts, LLAMA_VK_EXPERTS_HOST) are stored in the padded device block layout
// (ggml_vk_device_type_size, D153), so the prefill ring copy, the decode expert cache and in-place kernel reads
// see the same bytes as in VRAM. get/set_tensor convert from/to the ggml layout; offsets and sizes are ggml ones.
static bool ggml_vk_host_direct_padded(const ggml_tensor * t) {
    return ggml_vk_device_type_size(t->type) != ggml_type_size(t->type);
}

static size_t ggml_backend_vk_host_direct_dev_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return ggml_vk_host_direct_padded(tensor) ? ggml_vk_device_size(tensor) : ggml_nbytes(tensor);
}

// blocks [offset / hbs, (offset + size) / hbs) between the ggml layout (`flat`) and the padded layout at `padded`
static void ggml_vk_host_direct_repad(const ggml_tensor * tensor, uint8_t * padded, uint8_t * flat, size_t offset, size_t size, bool to_padded) {
    const size_t hbs = ggml_type_size(tensor->type);
    const size_t dbs = ggml_vk_device_type_size(tensor->type);
    if (tensor->view_src != nullptr || offset % hbs != 0 || size % hbs != 0) {
        GGML_ABORT("%s: host-direct padded tensors support whole-block ranges only (tensor %s, type %s, view %d, offset %zu, size %zu, block %zu)",
                __func__, tensor->name, ggml_type_name(tensor->type), tensor->view_src != nullptr, offset, size, hbs);
    }
    const size_t b0 = offset / hbs;
    const size_t nb = size / hbs;
    auto work = [=](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            uint8_t * d = padded + (b0 + i) * dbs;
            if (to_padded) {
                memcpy(d, flat + i * hbs, hbs);
                memset(d + hbs, 0, dbs - hbs);
            } else {
                memcpy(flat + i * hbs, d, hbs);
            }
        }
    };
    const size_t n_threads = size >= (64u << 20) ? std::max(1u, std::min(8u, std::thread::hardware_concurrency())) : 1;
    if (n_threads == 1) {
        work(0, nb);
        return;
    }
    std::vector<std::thread> threads;
    const size_t per = (nb + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
        const size_t i0 = t * per, i1 = std::min(nb, i0 + per);
        if (i0 < i1) {
            threads.emplace_back(work, i0, i1);
        }
    }
    for (auto & th : threads) {
        th.join();
    }
}

static void ggml_backend_vk_host_direct_dev_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (ggml_vk_host_direct_padded(tensor)) {
        ggml_vk_host_direct_repad(tensor, (uint8_t *) tensor->data, (uint8_t *) const_cast<void *>(data), offset, size, true);
    } else {
        ggml_backend_vk_host_direct_cpu_iface.set_tensor(buffer, tensor, data, offset, size);
    }
    ggml_vk_host_direct_generation.fetch_add(1);
}

static void ggml_backend_vk_host_direct_dev_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (ggml_vk_host_direct_padded(tensor)) {
        ggml_vk_host_direct_repad(tensor, (uint8_t *) tensor->data, (uint8_t *) data, offset, size, false);
        return;
    }
    ggml_backend_vk_host_direct_cpu_iface.get_tensor(buffer, tensor, data, offset, size);
}

static void ggml_backend_vk_host_direct_dev_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (ggml_vk_host_direct_padded(tensor)) {
        // whole blocks, pad bytes included
        const size_t hbs = ggml_type_size(tensor->type);
        const size_t dbs = ggml_vk_device_type_size(tensor->type);
        GGML_ASSERT(offset % hbs == 0 && size % hbs == 0);
        memset((uint8_t *) tensor->data + offset / hbs * dbs, value, size / hbs * dbs);
    } else {
        ggml_backend_vk_host_direct_cpu_iface.memset_tensor(buffer, tensor, value, offset, size);
    }
    ggml_vk_host_direct_generation.fetch_add(1);
}

static bool ggml_backend_vk_host_direct_dev_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_vk_host_direct_padded(src) || ggml_vk_host_direct_padded(dst)) {
        return false; // the caller falls back to get/set_tensor
    }
    const bool ok = ggml_backend_vk_host_direct_cpu_iface.cpy_tensor(buffer, src, dst);
    ggml_vk_host_direct_generation.fetch_add(1);
    return ok;
}

static void ggml_backend_vk_host_direct_dev_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_vk_host_direct_cpu_iface.clear(buffer, value);
    ggml_vk_host_direct_generation.fetch_add(1);
}

static ggml_backend_buffer_t ggml_backend_vk_host_direct_dev_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    size += 32;  // Behave like the CPU buffer type
    void * ptr = nullptr;
    try {
        ptr = ggml_vk_host_malloc(ctx->device, size, /*share_with_devices =*/ true);
    } catch (vk::SystemError & e) {
        GGML_LOG_WARN("ggml_vulkan: %s: failed to allocate pinned memory (%s)\n", ctx->name.c_str(), e.what());
        return nullptr;
    }
    if (ptr == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_vk_host_direct_dev_free_buffer;
    {
        static std::once_flag once;
        std::call_once(once, [&] { ggml_backend_vk_host_direct_cpu_iface = buffer->iface; });
        GGML_ASSERT(ggml_backend_vk_host_direct_cpu_iface.set_tensor && ggml_backend_vk_host_direct_cpu_iface.memset_tensor &&
                    ggml_backend_vk_host_direct_cpu_iface.cpy_tensor && ggml_backend_vk_host_direct_cpu_iface.clear &&
                    ggml_backend_vk_host_direct_cpu_iface.get_tensor);
        buffer->iface.set_tensor    = ggml_backend_vk_host_direct_dev_set_tensor;
        buffer->iface.get_tensor    = ggml_backend_vk_host_direct_dev_get_tensor;
        buffer->iface.memset_tensor = ggml_backend_vk_host_direct_dev_memset_tensor;
        buffer->iface.cpy_tensor    = ggml_backend_vk_host_direct_dev_cpy_tensor;
        buffer->iface.clear         = ggml_backend_vk_host_direct_dev_clear;
    }
    // The decode block cache pipelines would otherwise compile on the first long-context decode token.
    // (The expert cache pipelines are precompiled when the expert cache is created.)
    {
        vk_device & dev = ctx->device;
        bool load = false;
        for (vk_pipeline * p : { &dev->pipeline_kv_pool_cache_update, &dev->pipeline_kv_pool_cache_copy, &dev->pipeline_kv_pool_cache_inval }) {
            if (*p && !(*p)->compiled) {
                (*p)->needed = true;
                load = true;
            }
        }
        if (load) {
            ggml_vk_load_shaders(dev);
        }
    }
    return buffer;
}

static size_t ggml_backend_vk_host_direct_dev_get_alignment(ggml_backend_buffer_type_t buft) {
    auto * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    const auto & limits = ctx->device->properties.limits;
    return std::max<size_t>(limits.minMemoryMapAlignment, limits.minStorageBufferOffsetAlignment);
}

static size_t ggml_backend_vk_host_direct_dev_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * ctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    return ctx->device->suballocation_block_size;
}

static ggml_backend_buffer_type_t ggml_backend_vk_host_direct_dev_buft(size_t vk_idx, ggml_backend_dev_t dev) {
    static std::mutex mutex;
    static ggml_backend_vk_buffer_type_context ctxs[GGML_VK_MAX_DEVICES];
    static ggml_backend_buffer_type bufts[GGML_VK_MAX_DEVICES];
    static bool init[GGML_VK_MAX_DEVICES] = {};

    GGML_ASSERT(vk_idx < GGML_VK_MAX_DEVICES);
    std::lock_guard<std::mutex> guard(mutex);
    if (!init[vk_idx]) {
        ctxs[vk_idx].name   = GGML_VK_NAME + std::to_string(vk_idx) + "_Host_Direct";
        ctxs[vk_idx].device = ggml_vk_get_device(vk_idx);
        bufts[vk_idx] = {
            /* .iface    = */ {
                /* .get_name         = */ ggml_backend_vk_host_direct_dev_buffer_type_name,
                /* .alloc_buffer     = */ ggml_backend_vk_host_direct_dev_alloc_buffer,
                /* .get_alignment    = */ ggml_backend_vk_host_direct_dev_get_alignment,
                /* .get_max_size     = */ ggml_backend_vk_host_direct_dev_get_max_size,
                /* .get_alloc_size   = */ ggml_backend_vk_host_direct_dev_get_alloc_size,
                /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
            },
            /* .device   = */ dev,
            /* .context  = */ &ctxs[vk_idx],
        };
        init[vk_idx] = true;
    }
    return &bufts[vk_idx];
}

// D159: disk buffer type (vk_disk.inc). No memory: tensors get addresses in a non-canonical range unique per
// buffer (a CPU dereference faults at once), their data stays in the model file.
struct ggml_backend_vk_disk_buffer_context : ggml_backend_vk_buffer_context {
    uintptr_t base;
    ggml_backend_vk_disk_buffer_context(vk_device_ref device, vk_buffer && b, std::string & name, uintptr_t base) :
        ggml_backend_vk_buffer_context(device, std::move(b), name), base(base) {}
};

static const char * ggml_backend_vk_disk_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_vk_buffer_type_context *) buft->context)->name.c_str();
}

static void ggml_backend_vk_disk_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_vk_disk_buffer_context *) buffer->context;
    std::vector<std::unique_ptr<vk_disk_file>> closed;
    {
        std::lock_guard<std::mutex> lock(vk_disk_mutex);
        auto first = vk_disk_sources.lower_bound(ctx->base);
        auto last  = vk_disk_sources.lower_bound(ctx->base + buffer->size);
        for (auto it = first; it != last; ) {
            const std::string path = it->second.path;
            it = vk_disk_sources.erase(it);
            // the file is closed when the last tensor using it goes (the handle is shared per path)
            if (auto f = ggml_vk_disk_release_locked(path)) {
                closed.push_back(std::move(f));
            }
        }
    }
    // expert caches keep raw file pointers: drop those whose file is going away
    if (!closed.empty()) {
        if (vk_device dev = ctx->device.lock()) {
            std::lock_guard<std::recursive_mutex> guard(dev->mutex);
            for (ggml_backend_vk_context * dev_ctx : dev->backend_ctxs) {
                auto & caches = dev_ctx->expert_caches;
                caches.erase(std::remove_if(caches.begin(), caches.end(), [&](const vk_expert_cache & c) {
                    for (int t = 0; t < c.nt; t++) {
                        for (const auto & f : closed) {
                            if (c.file[t] == f.get()) {
                                return true;
                            }
                        }
                    }
                    return false;
                }), caches.end());
            }
        }
        // `closed` closes the handles when it goes out of scope
    }
    delete ctx;
}

static void * ggml_backend_vk_disk_buffer_get_base(ggml_backend_buffer_t buffer) {
    return (void *) ((ggml_backend_vk_disk_buffer_context *) buffer->context)->base;
}

static enum ggml_status ggml_backend_vk_disk_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_vk_disk_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer); GGML_UNUSED(value); GGML_UNUSED(offset); GGML_UNUSED(size);
    GGML_ABORT("ggml_vulkan: disk-tier buffers are read-only: %s", tensor->name);
}

static void ggml_backend_vk_disk_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer); GGML_UNUSED(data); GGML_UNUSED(offset); GGML_UNUSED(size);
    GGML_ABORT("ggml_vulkan: disk-tier buffers are read-only: %s", tensor->name);
}

static void ggml_backend_vk_disk_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    vk_disk_file * f = nullptr;
    uint64_t off = 0;
    if (!ggml_vk_disk_lookup(tensor, f, off)) {
        GGML_ABORT("ggml_vulkan: disk tier: cannot read %s (no file registered)", tensor->name);
    }
    const size_t hbs = ggml_type_size(tensor->type); // ggml block size
    const size_t dbs = ggml_vk_device_type_size(tensor->type); // padded block size, see the loader
    if (hbs == dbs) {
        if (!ggml_vk_disk_read({ { f, off + offset, size, data } }, 8u << 20, 4)) {
            GGML_ABORT("ggml_vulkan: disk tier: cannot read %s", tensor->name);
        }
        return;
    }
    // padded Q3_K/Q6_K copy: convert whole blocks back to the ggml layout
    if (offset % hbs != 0 || size % hbs != 0) {
        GGML_ABORT("ggml_vulkan: disk tier: %s holds a padded copy, whole-block reads only (offset %zu, size %zu, block %zu)",
                   tensor->name, offset, size, hbs);
    }
    const size_t nb = size / hbs;
    // convert in chunks: a whole padded tensor copy could be gigabytes
    const size_t chunk = std::max<size_t>(1, (8u << 20) / dbs);
    std::vector<uint8_t> tmp(std::min(nb, chunk) * dbs);
    for (size_t b0 = 0; b0 < nb; b0 += chunk) {
        const size_t n = std::min(chunk, nb - b0);
        if (!ggml_vk_disk_read({ { f, off + (offset / hbs + b0) * dbs, n * dbs, tmp.data() } }, 8u << 20, 4)) {
            GGML_ABORT("ggml_vulkan: disk tier: cannot read %s", tensor->name);
        }
        for (size_t b = 0; b < n; ++b) {
            memcpy((uint8_t *) data + (b0 + b) * hbs, tmp.data() + b * dbs, hbs);
        }
    }
}

static bool ggml_backend_vk_disk_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer); GGML_UNUSED(src); GGML_UNUSED(dst);
    return false;
}

static void ggml_backend_vk_disk_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    // nothing to clear: the tensors stay in their files and no caller writes a model buffer
    GGML_UNUSED(buffer); GGML_UNUSED(value);
}

static ggml_backend_buffer_i ggml_backend_vk_disk_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_disk_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_disk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_disk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_disk_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_disk_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_disk_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_vk_disk_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_vk_disk_buffer_clear,
    /* .reset           = */ NULL,
};

static ggml_backend_buffer_t ggml_backend_vk_disk_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * tctx = (ggml_backend_vk_buffer_type_context *) buft->context;
    static std::atomic<uint64_t> counter{0};
    const uintptr_t base = (uintptr_t) 0x4000000000000000ull + (uintptr_t) ((counter.fetch_add(1) + 1) << 40);
    GGML_ASSERT(size < (1ull << 40));
    vk_buffer none;
    auto * bctx = new ggml_backend_vk_disk_buffer_context(tctx->device, std::move(none), tctx->name, base);
    // the per-token pipelines are compiled when the first expert cache is created (ggml_vk_expert_cache_get)
    return ggml_backend_buffer_init(buft, ggml_backend_vk_disk_buffer_interface, bctx, size);
}

static size_t ggml_backend_vk_disk_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 256;
}

static size_t ggml_backend_vk_disk_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return (size_t) 1 << 39;
}

static ggml_backend_buffer_type_t ggml_backend_vk_disk_dev_buft(size_t vk_idx, ggml_backend_dev_t dev) {
    static std::mutex mutex;
    static ggml_backend_vk_buffer_type_context ctxs[GGML_VK_MAX_DEVICES];
    static ggml_backend_buffer_type bufts[GGML_VK_MAX_DEVICES];
    static bool init[GGML_VK_MAX_DEVICES] = {};

    GGML_ASSERT(vk_idx < GGML_VK_MAX_DEVICES);
    std::lock_guard<std::mutex> guard(mutex);
    if (!init[vk_idx]) {
        ctxs[vk_idx].name   = GGML_VK_NAME + std::to_string(vk_idx) + "_Disk";
        ctxs[vk_idx].device = ggml_vk_get_device(vk_idx);
        bufts[vk_idx] = {
            /* .iface    = */ {
                /* .get_name         = */ ggml_backend_vk_disk_buffer_type_name,
                /* .alloc_buffer     = */ ggml_backend_vk_disk_buffer_type_alloc_buffer,
                /* .get_alignment    = */ ggml_backend_vk_disk_buffer_type_get_alignment,
                /* .get_max_size     = */ ggml_backend_vk_disk_buffer_type_get_max_size,
                /* .get_alloc_size   = */ NULL,
                /* .is_host          = */ NULL,
            },
            /* .device   = */ dev,
            /* .context  = */ &ctxs[vk_idx],
        };
        init[vk_idx] = true;
    }
    return &bufts[vk_idx];
}

bool ggml_backend_vk_buffer_is_disk(ggml_backend_buffer_t buffer) {
    return ggml_vk_buffer_is_disk(buffer);
}

bool ggml_backend_vk_disk_tensor_set_source(const struct ggml_tensor * tensor, const char * path, uint64_t offset) {
    if (tensor == nullptr || path == nullptr || path[0] == '\0' || !ggml_vk_buffer_is_disk(tensor->buffer)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(vk_disk_mutex);
    vk_disk_file * f = ggml_vk_disk_open_locked(path);
    if (f == nullptr) {
        return false;
    }
    f->refs++;
    vk_disk_sources[(uintptr_t) tensor->data] = { path, offset };
    // V174: decode staging of this tensor's layer (see vk_disk_stage_max); 64 experts in the device block layout
    if (tensor->ne[2] > 1 && tensor->nb[2] % ggml_type_size(tensor->type) == 0) {
        int il = -1;
        if (sscanf(tensor->name, "blk.%d.", &il) != 1) {
            il = -1;
        }
        const size_t eb = (size_t) tensor->nb[2] / ggml_type_size(tensor->type) * ggml_vk_device_type_size(tensor->type);
        auto & layer = vk_disk_stage_layer[il];
        layer[tensor->name] = ggml_vk_align_size(GGML_VK_EXPERT_IDS_MAX * eb, 256);
        size_t sum = 0;
        for (const auto & it : layer) {
            sum += it.second;
        }
        vk_disk_stage_max = std::max(vk_disk_stage_max, sum);
    }
    return true;
}

size_t ggml_backend_vk_tensor_device_size(const struct ggml_tensor * tensor) {
    return ggml_vk_device_size(tensor);
}

void ggml_backend_vk_tensor_to_device_layout(const struct ggml_tensor * tensor, const void * src, void * dst, size_t n_src) {
    const size_t hbs = ggml_type_size(tensor->type);
    const size_t dbs = ggml_vk_device_type_size(tensor->type);
    GGML_ASSERT(n_src % hbs == 0);
    if (hbs == dbs) {
        memcpy(dst, src, n_src);
        return;
    }
    for (size_t b = 0; b < n_src / hbs; ++b) {
        uint8_t * d = (uint8_t *) dst + b * dbs;
        memcpy(d, (const uint8_t *) src + b * hbs, hbs);
        memset(d + hbs, 0, dbs - hbs);
    }
}


// backend

static const char * ggml_backend_vk_name(ggml_backend_t backend) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;

    return ctx->name.c_str();
}

static void ggml_backend_vk_free(ggml_backend_t backend) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    VK_LOG_DEBUG("ggml_backend_vk_free(" << ctx->name << ")");

    if (ctx->keepalive_registered) {
        ggml_vk_keepalive::get().remove_user();
        ctx->keepalive_registered = false;
    }

    {
        std::lock_guard<std::recursive_mutex> guard(ctx->device->mutex);
        auto & contexts = ctx->device->backend_ctxs;
        contexts.erase(std::remove(contexts.begin(), contexts.end(), ctx), contexts.end());
    }

    ggml_vk_cleanup(ctx);

    delete ctx;
    delete backend;
}

static ggml_backend_buffer_type_t ggml_backend_vk_get_default_buffer_type(ggml_backend_t backend) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;

    return &ctx->device->buffer_type;
}

// D153: upload a Q3_K/Q6_K tensor (padded device block layout) from pinned host memory without a CPU repack:
// one shader reads the host blocks through their device address and writes the padded blocks into VRAM on
// the compute queue. Without it the upload synchronizes the device and repacks on the CPU, which stalls the
// scheduler on every ubatch when such experts are offloaded (-ot/-ncmoe). Returns false when not applicable.
static bool ggml_vk_repad_upload_async(ggml_backend_vk_context * ctx, ggml_tensor * tensor, const void * data, size_t offset,
                                       size_t size, size_t n_copies) {
    static const bool disabled = getenv("GGML_VK_NO_GPU_REPAD") != nullptr;
    vk_device & device = ctx->device;
    if (disabled || !device->pipeline_repad_blocks || n_copies != 1) {
        return false;
    }
    const size_t hbs = ggml_type_size(tensor->type);
    const size_t dbs = ggml_vk_device_type_size(tensor->type);
    if (offset % hbs != 0 || size % hbs != 0 || hbs % 2 != 0 || dbs % 2 != 0) {
        return false;
    }

    vk_buffer src_buf = nullptr;
    size_t src_offset = 0;
    ggml_vk_host_get(device, data, src_buf, src_offset, /*allow_shared =*/ true);
    if (src_buf == nullptr || src_buf->bda_addr == 0) {
        return false;
    }
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    vk_buffer dst_buf = ((ggml_backend_vk_buffer_context *) buffer->context)->dev_buffer;
    if (dst_buf->bda_addr == 0) {
        return false;
    }

    vk_pipeline & pipeline = device->pipeline_repad_blocks;
    if (!pipeline->compiled) {
        pipeline->needed = true;
        ggml_vk_load_shaders(device);
        if (!pipeline->compiled) {
            return false;
        }
    }

    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);
    ggml_vk_sync_buffers(ctx, compute_ctx);

    const uint64_t src_addr = src_buf->bda_addr + src_offset;
    const uint64_t dst_addr = dst_buf->bda_addr + vk_tensor_view_offset(tensor) + offset / hbs * dbs;
    const size_t   n_blocks = size / hbs;
    const size_t   chunk    = 8u << 20; // blocks per dispatch, keeps the thread index in 32 bits

    for (size_t b0 = 0; b0 < n_blocks; b0 += chunk) {
        const size_t nb = std::min(chunk, n_blocks - b0);
        const vk_op_repad_blocks_push_constants pc = {
            src_addr + b0 * hbs, dst_addr + b0 * dbs, (uint32_t) nb, (uint32_t) (hbs / 2), (uint32_t) (dbs / 2), 0,
        };
        const uint64_t threads = (uint64_t) nb * (dbs / 2);
        const uint32_t groups  = (uint32_t) ((threads + 255) / 256);
        const uint32_t gx      = std::min<uint32_t>(groups, 65535);
        const uint32_t gy      = (groups + gx - 1) / gx;
        compute_ctx->s->buffer->buf.pushConstants(pipeline->layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
        compute_ctx->s->buffer->buf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline);
        compute_ctx->s->buffer->buf.dispatch(gx, gy, 1);
    }

    ggml_vk_sync_buffers(ctx, compute_ctx);
    return true;
}

// D162: the async copies handle this device's default buffers and the shared host buffers. Its other buffer
// types (host-direct KV, disk-tier experts) take their synchronous buffer path after the queued work, e.g. when
// the server's prompt cache (--cache-ram) saves or restores a state whose KV lives in RAM.
static bool ggml_vk_async_copy_buft(ggml_backend_t backend, const ggml_tensor * tensor) {
    const ggml_backend_buffer_type_t buft = tensor->buffer->buft;
    return buft == ggml_backend_vk_get_default_buffer_type(backend) || buft == ggml_backend_vk_host_buffer_type();
}

static void ggml_backend_vk_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset,
                                                size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    VK_LOG_DEBUG("ggml_backend_vk_set_tensor_2d_async(" << size << ", " << n_copies << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    GGML_ASSERT((ggml_vk_async_copy_buft(backend, tensor) || ggml_backend_dev_supports_buft(backend->device, tensor->buffer->buft)) && "unsupported buffer type");

    if (size == 0) {
        return;
    }

    if (!ggml_vk_async_copy_buft(backend, tensor)) {
        ggml_vk_synchronize(ctx);
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const uint8_t *)data + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        if (ggml_vk_repad_upload_async(ctx, tensor, data, offset, size, n_copies)) {
            return;
        }
        ggml_vk_synchronize(ctx);
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        ggml_backend_vk_buffer_set_tensor_2d(buffer, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }

    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)tensor->buffer->context;

    vk_context cpy_ctx;

    // D153: a compute-buffer destination (scheduler split input, e.g. offloaded expert weights) shares memory with
    // other graph tensors, so the write must stay ordered after the work already queued on this backend. The
    // transfer queue does not wait for that work; the compute queue does.
    const bool dst_compute = ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    if (ctx->device->async_use_transfer_queue && !dst_compute) {
        if (ctx->transfer_ctx.expired()) {
            cpy_ctx = ggml_vk_create_context(ctx, ctx->transfer_cmd_pool);
            ctx->transfer_ctx = cpy_ctx;
            ggml_vk_ctx_begin(ctx->device, cpy_ctx);
        } else {
            cpy_ctx = ctx->transfer_ctx.lock();
        }
    } else {
        cpy_ctx = ggml_vk_get_compute_ctx(ctx);
    }

    vk_buffer buf = buf_ctx->dev_buffer;

    auto dst_offset = vk_tensor_view_offset(tensor) + offset;

    // set_tensor_async: the caller keeps data valid until synchronize, so a shared pinned source may be DMA-read
    bool ret = ggml_vk_buffer_write_2d_async(cpy_ctx, buf, dst_offset, data, stride_data, stride_tensor, size, n_copies,
                                             /*sync_staging =*/ false, /*allow_shared =*/ true);

    if (!ret) {
        const size_t staging_size = size * n_copies;
        ggml_vk_ensure_sync_staging_buffer(ctx, staging_size);
        ggml_vk_sync_buffers(nullptr, cpy_ctx);

        std::vector<vk::BufferCopy> slices(1);
        if (size == stride_tensor) {
            slices[0].srcOffset = 0;
            slices[0].dstOffset = dst_offset;
            slices[0].size = staging_size;
        } else {
            slices.resize(n_copies);
            for (size_t i = 0; i < n_copies; i++) {
                slices[i].srcOffset = i * size;
                slices[i].dstOffset = dst_offset + i * stride_tensor;
                slices[i].size = size;
            }
        }

        cpy_ctx->s->buffer->buf.copyBuffer(ctx->sync_staging->buffer, buf->buffer, slices);

        if (size == stride_data) {
            deferred_memcpy(ctx->sync_staging->ptr, data, staging_size, &cpy_ctx->in_memcpys);
        } else {
            for (size_t i = 0; i < n_copies; i++) {
                deferred_memcpy((uint8_t *)ctx->sync_staging->ptr + i * size, (const uint8_t *)data + i * stride_data, size, &cpy_ctx->in_memcpys);
            }
        }
        ggml_vk_synchronize(ctx);
    }
}

static void ggml_backend_vk_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    VK_LOG_DEBUG("ggml_backend_vk_set_tensor_async(" << size << ")");
    ggml_backend_vk_set_tensor_2d_async(backend, tensor, data, offset, size, 1, size, size);
}

static void ggml_backend_vk_get_tensor_2d_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset,
                                                size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    VK_LOG_DEBUG("ggml_backend_vk_get_tensor_2d_async(" << size << ", " << n_copies << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    GGML_ASSERT((ggml_vk_async_copy_buft(backend, tensor) || ggml_backend_dev_supports_buft(backend->device, tensor->buffer->buft)) && "unsupported buffer type");

    if (size == 0) {
        return;
    }

    if (!ggml_vk_async_copy_buft(backend, tensor)) {
        ggml_vk_synchronize(ctx);
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (uint8_t *)data + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    if (ggml_nbytes(tensor) != ggml_vk_device_size(tensor)) {
        ggml_vk_synchronize(ctx);
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        ggml_backend_vk_buffer_get_tensor_2d(buffer, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }

    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)tensor->buffer->context;

    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);

    vk_buffer buf = buf_ctx->dev_buffer;

    auto src_offset = vk_tensor_view_offset(tensor) + offset;
    bool ret = ggml_vk_buffer_read_2d_async(compute_ctx, buf, src_offset, data, stride_tensor, stride_data, size, n_copies);

    if (!ret) {
        const size_t staging_size = size * n_copies;
        ggml_vk_ensure_sync_staging_buffer(ctx, staging_size);
        ggml_vk_sync_buffers(nullptr, compute_ctx);

        std::vector<vk::BufferCopy> slices(1);
        if (size == stride_tensor) {
            slices[0].srcOffset = src_offset;
            slices[0].dstOffset = 0;
            slices[0].size = staging_size;
        } else {
            slices.resize(n_copies);
            for (size_t i = 0; i < n_copies; i++) {
                slices[i].srcOffset = src_offset + i * stride_tensor;
                slices[i].dstOffset = i * size;
                slices[i].size = size;
            }
        }

        compute_ctx->s->buffer->buf.copyBuffer(buf->buffer, ctx->sync_staging->buffer, slices);

        if (size == stride_data) {
            deferred_memcpy(data, ctx->sync_staging->ptr, staging_size, &compute_ctx->out_memcpys);
        } else {
            for (size_t i = 0; i < n_copies; i++) {
                deferred_memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)ctx->sync_staging->ptr + i * size, size, &compute_ctx->out_memcpys);
            }
        }
        ggml_vk_synchronize(ctx);
    }
}

static void ggml_backend_vk_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    VK_LOG_DEBUG("ggml_backend_vk_get_tensor_async(" << size << ")");
    ggml_backend_vk_get_tensor_2d_async(backend, tensor, data, offset, size, 1, size, size);
}

static bool ggml_backend_vk_get_tensor_batch(
        ggml_backend_t backend,
        const ggml_backend_tensor_get_entry * entries,
        size_t n_entries) {
    VK_LOG_DEBUG("ggml_backend_vk_get_tensor_batch(" << n_entries << ")");

    if (n_entries == 0) {
        return true;
    }

    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *) backend->context;
    size_t staging_size = 0;
    const bool trace_checkpoint = getenv("LLAMA_CHECKPOINT_TIMING") != nullptr;

    // Validate the whole batch before recording any command so false remains a
    // side-effect-free request for the generic fallback.
    for (size_t i = 0; i < n_entries; ++i) {
        const ggml_tensor * tensor = entries[i].tensor;
        if (entries[i].size == 0) {
            continue;
        }
        if (tensor->buffer->buft != ggml_backend_vk_get_default_buffer_type(backend) ||
            ggml_nbytes(tensor) != ggml_vk_device_size(tensor) ||
            (entries[i].offset % 4) != 0 || (entries[i].size % 4) != 0) {
            if (trace_checkpoint) {
                GGML_LOG_INFO("checkpoint Vulkan batch fallback: tensor=%s type=%s nbytes=%zu device_size=%zu offset=%zu size=%zu default_buft=%d\n",
                        tensor->name, ggml_type_name(tensor->type), ggml_nbytes(tensor), ggml_vk_device_size(tensor),
                        entries[i].offset, entries[i].size,
                        tensor->buffer->buft == ggml_backend_vk_get_default_buffer_type(backend));
            }
            return false;
        }

        ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *) tensor->buffer->context;
        if (buf_ctx->dev_buffer->device != ctx->device) {
            if (trace_checkpoint) {
                GGML_LOG_INFO("checkpoint Vulkan batch fallback: tensor=%s belongs to another device\n", tensor->name);
            }
            return false;
        }

        staging_size = (staging_size + 3) & ~size_t(3);
        if (entries[i].size > SIZE_MAX - staging_size) {
            return false;
        }
        staging_size += entries[i].size;
    }

    if (staging_size == 0) {
        return true;
    }

    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);
    ggml_vk_ensure_sync_staging_buffer(ctx, staging_size);
    ggml_vk_sync_buffers(nullptr, compute_ctx);

    size_t staging_offset = 0;
    for (size_t i = 0; i < n_entries; ++i) {
        const ggml_backend_tensor_get_entry & entry = entries[i];
        if (entry.size == 0) {
            continue;
        }

        staging_offset = (staging_offset + 3) & ~size_t(3);
        ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *) entry.tensor->buffer->context;
        vk::BufferCopy slice(
                vk_tensor_view_offset(entry.tensor) + entry.offset,
                staging_offset,
                entry.size);
        compute_ctx->s->buffer->buf.copyBuffer(
                buf_ctx->dev_buffer->buffer,
                ctx->sync_staging->buffer,
                { slice });
        deferred_memcpy(
                entry.data,
                (const uint8_t *) ctx->sync_staging->ptr + staging_offset,
                entry.size,
                &compute_ctx->out_memcpys);
        staging_offset += entry.size;
    }

    ggml_vk_synchronize(ctx);
    if (trace_checkpoint) {
        GGML_LOG_INFO("checkpoint Vulkan batch: tensors=%zu bytes=%zu\n", n_entries, staging_size);
    }
    return true;
}

// D165 H1: asynchronous upload of small host inputs through a per-context ring (on by default,
// GGML_VK_ASYNC_HOST_INPUT=0 turns it off). Without it every CPU input of a split is a blocking submit + fence
// wait of 0.08-0.38 ms (27 per decode token on Qwen4 with two cards, ~2.9 ms). Measured on 2x RX 9070 XT,
// token for token identical: Qwen4 Q4 decode +20-22%, MTP n2 +29-30%, Qwen4 Q6 +17%, Qwen3.8 +2.5%.
// GGML_VK_ASYNC_HOST_INPUT_MIB sizes the ring (default 16), GGML_VK_ASYNC_HOST_INPUT_MAX_KIB caps one input
// (default 1024, at most a quarter of the ring).
static bool ggml_vk_h1_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_VK_ASYNC_HOST_INPUT");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

static size_t ggml_vk_h1_ring_size() {
    static const size_t size = [] {
        const char * v = getenv("GGML_VK_ASYNC_HOST_INPUT_MIB");
        const long long mib = v ? atoll(v) : 16;
        return (size_t) std::max(1LL, mib) * 1024 * 1024;
    }();
    return size;
}

static size_t ggml_vk_h1_max_input() {
    static const size_t size = [] {
        const char * v = getenv("GGML_VK_ASYNC_HOST_INPUT_MAX_KIB");
        const long long kib = v ? atoll(v) : 1024;
        return std::min((size_t) std::max(1LL, kib) * 1024, ggml_vk_h1_ring_size() / 4);
    }();
    return size;
}

static vk_buffer ggml_vk_h1_create_host_ring(vk_device & device) {
    return ggml_vk_create_buffer_check(device, ggml_vk_h1_ring_size(),
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
}

static void ggml_vk_h1_ensure_ring(ggml_backend_vk_context * ctx) {
    if (ctx->h1_ring == nullptr) {
        ctx->h1_ring = ggml_vk_h1_create_host_ring(ctx->device);
        ctx->h1_ring_head = 0;
    }
}

// Returns false (nothing recorded) when the input does not qualify or the ring is full; the scheduler then takes
// its synchronous copy, which synchronizes this backend and so empties the ring.
static bool ggml_vk_h1_stage_host_input(ggml_backend_vk_context * ctx, ggml_backend_t backend_src, const ggml_tensor * src,
                                        vk_buffer & dst_buf, size_t dst_offset) {
    if (!ggml_vk_h1_enabled()) {
        return false;
    }
    // only data the CPU has finished: user inputs and outputs of CPU splits (the CPU backend computes synchronously).
    // A host buffer owned by a GPU backend (host-direct KV) may still be written by queued GPU work.
    if (backend_src == nullptr || ggml_backend_dev_type(ggml_backend_get_device(backend_src)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return false;
    }
    if (!ggml_is_contiguous(src) || src->data == nullptr) {
        return false;
    }
    const size_t n = ggml_nbytes(src);
    if (n == 0 || n > ggml_vk_h1_max_input()) {
        return false;
    }

    ggml_vk_h1_ensure_ring(ctx);
    if (!ctx->h1_logged) {
        ctx->h1_logged = true;
        GGML_LOG_INFO("ggml_vulkan: %s: async host inputs on (D165 H1): ring %zu MiB, inputs up to %zu KiB\n",
                      ctx->name.c_str(), ctx->h1_ring->size / (1024 * 1024), ggml_vk_h1_max_input() / 1024);
    }

    const size_t off = ggml_vk_align_size(ctx->h1_ring_head, 64);
    if (off + n > ctx->h1_ring->size) {
        return false;
    }

    // snapshot now: the caller may overwrite src->data as soon as this returns
    memcpy((uint8_t *) ctx->h1_ring->ptr + off, src->data, n);
    ctx->h1_ring_head = off + n;

    vk_context cctx = ggml_vk_get_compute_ctx(ctx);
    if (!ctx->h1_copies_open) {
        // the destination is compute-buffer memory that earlier queued work may still read
        ggml_vk_sync_buffers(nullptr, cctx);
        ctx->h1_copies_open = true;
    }
    vk::BufferCopy slice(off, dst_offset, n);
    cctx->s->buffer->buf.copyBuffer(ctx->h1_ring->buffer, dst_buf->buffer, { slice });
    return true;
}

// D165 H2: small non-weight tensors from another Vulkan device without a host wait (on by default,
// GGML_VK_ASYNC_XDEV=0 turns it off). Without it the scheduler waits for the source device, then reads the tensor
// back and writes it to the destination with a blocking submit each, and records the destination's graph only
// after that. With a layer split over two cards that is ~0.86 ms per decode token from the end of the first card's
// graph to the start of the second's (Qwen4 Q4, two RX 9070 XT, timeline trace); with H2 it is 0.16-0.25 ms.
// Here the source device copies the tensor into its out ring right after the work already queued (one submit that
// signals a timeline semaphore, no wait), the destination records the copy from an H1 ring slot behind a wait on
// its own timeline semaphore, and a relay thread waits for the source, moves the bytes and signals the
// destination. The destination's graph is recorded and submitted while the source still computes.
// Measured token for token identical: Qwen4 Q4 decode +7%, MTP n2 +13-15%, Q6 (experts in RAM) +6-8%, Qwen3.8 +2%.
// GGML_VK_ASYNC_XDEV_SPIN=1 makes the relay poll the source semaphore instead of blocking on it (no gain measured:
// the rest is the wake-up of the destination queue after the host signal).
static bool ggml_vk_h2_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_VK_ASYNC_XDEV");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

struct ggml_vk_h2_job {
    vk_device src_dev;
    vk::Semaphore src_sem;
    uint64_t src_val;
    const void * src;
    void * dst;
    size_t n;
    vk_device dst_dev;
    vk::Semaphore dst_sem;
    uint64_t dst_val;
    std::atomic<uint64_t> * src_done;
    std::atomic<uint64_t> * dst_done;
};

// One thread for all devices. Jobs run in the order they were created; a job's source submission is queued before
// the job is, and every wait recorded on a device belongs to an earlier job, so the order cannot deadlock.
// Intentionally never destroyed (same as the keepalive thread).
struct ggml_vk_h2_relay {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<ggml_vk_h2_job> jobs;
    bool started = false;

    static ggml_vk_h2_relay & get() {
        static ggml_vk_h2_relay * instance = new ggml_vk_h2_relay();
        return *instance;
    }

    void push(const ggml_vk_h2_job & job) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!started) {
                std::thread([this] { run(); }).detach();
                started = true;
            }
            jobs.push_back(job);
        }
        cv.notify_one();
    }

    void run() {
        static const bool spin = [] {
            const char * v = getenv("GGML_VK_ASYNC_XDEV_SPIN");
            return v != nullptr && atoi(v) != 0;
        }();
        for (;;) {
            ggml_vk_h2_job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this] { return !jobs.empty(); });
                job = jobs.front();
                jobs.pop_front();
            }
            // a long graph only delays the copy; a lost device ends the process (Vulkan errors throw)
            if (spin) {
                int64_t t0 = ggml_time_us();
                while (job.src_dev->device.getSemaphoreCounterValue(job.src_sem) < job.src_val) {
                    if (ggml_time_us() - t0 > 10'000'000) {
                        GGML_LOG_WARN("ggml_vulkan: H2 relay: still waiting for %s after 10 s\n", job.src_dev->name.c_str());
                        t0 = ggml_time_us();
                    }
                    YIELD();
                }
            } else {
                vk::SemaphoreWaitInfo wi{ vk::SemaphoreWaitFlags{}, 1, &job.src_sem, &job.src_val };
                while (job.src_dev->device.waitSemaphores(wi, 10'000'000'000ull) == vk::Result::eTimeout) {
                    GGML_LOG_WARN("ggml_vulkan: H2 relay: still waiting for %s after 10 s\n", job.src_dev->name.c_str());
                }
            }
            memcpy(job.dst, job.src, job.n);
            std::atomic_thread_fence(std::memory_order_release);
            job.dst_dev->device.signalSemaphore(vk::SemaphoreSignalInfo{ job.dst_sem, job.dst_val });
            // both contexts wait for these in ggml_vk_synchronize before they reuse a ring or destroy a semaphore
            job.dst_done->store(job.dst_val, std::memory_order_release);
            job.src_done->store(job.src_val, std::memory_order_release);
        }
    }
};

static vk::Semaphore ggml_vk_h2_create_semaphore(vk_device & device) {
    vk::SemaphoreTypeCreateInfo tci{ vk::SemaphoreType::eTimeline, 0 };
    vk::SemaphoreCreateInfo ci{};
    ci.setPNext(&tci);
    return device->device.createSemaphore(ci);
}

// Returns false (nothing recorded on either device) when the tensor does not qualify or a ring is full; the
// scheduler then takes its synchronous copy.
static bool ggml_vk_h2_copy_from_device(ggml_backend_vk_context * dctx, ggml_backend_t backend_src, const ggml_tensor * src,
                                        vk_buffer & dst_buf, size_t dst_offset) {
    if (!ggml_vk_h2_enabled() || vk_perf_logger_enabled || !ggml_backend_is_vk(backend_src)) {
        return false;
    }
    ggml_backend_vk_context * sctx = (ggml_backend_vk_context *) backend_src->context;
    if (sctx == dctx || sctx->device == dctx->device) {
        return false;
    }
    if (ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_is_contiguous(src)) {
        return false;
    }
    const size_t n = ggml_nbytes(src);
    if (n == 0 || n > ggml_vk_h1_max_input() || ggml_vk_device_size(src) != n) {
        return false;
    }
    // the source's open context is submitted here, so it must not carry copies back to host memory
    if (!sctx->compute_ctx.expired() && !sctx->compute_ctx.lock()->out_memcpys.empty()) {
        return false;
    }

    ggml_vk_h1_ensure_ring(dctx);
    if (sctx->h2_out_ring == nullptr) {
        sctx->h2_out_ring = ggml_vk_h1_create_host_ring(sctx->device);
        sctx->h2_out_head = 0;
    }
    const size_t doff = ggml_vk_align_size(dctx->h1_ring_head, 64);
    const size_t soff = ggml_vk_align_size(sctx->h2_out_head, 64);
    if (doff + n > dctx->h1_ring->size || soff + n > sctx->h2_out_ring->size) {
        return false;
    }
    if (!sctx->h2_out_sem) {
        sctx->h2_out_sem = ggml_vk_h2_create_semaphore(sctx->device);
    }
    if (!dctx->h2_in_sem) {
        dctx->h2_in_sem = ggml_vk_h2_create_semaphore(dctx->device);
    }
    if (!dctx->h2_logged) {
        dctx->h2_logged = true;
        GGML_LOG_INFO("ggml_vulkan: %s: cross-device inputs without host wait (D165 H2)\n", dctx->name.c_str());
    }

    ggml_backend_vk_buffer_context * src_buf_ctx = (ggml_backend_vk_buffer_context *) src->buffer->context;

    // source: copy behind the work already queued, then make it visible to the host and signal
    vk_context scctx = ggml_vk_get_compute_ctx(sctx);
    ggml_vk_sync_buffers(nullptr, scctx);
    scctx->s->buffer->buf.copyBuffer(src_buf_ctx->dev_buffer->buffer, sctx->h2_out_ring->buffer,
                                     { vk::BufferCopy(vk_tensor_view_offset(src), soff, n) });
    const vk::AccessFlags all_dev = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
                                    vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
    scctx->s->buffer->buf.pipelineBarrier(
        scctx->p->q->stage_flags, scctx->p->q->stage_flags | vk::PipelineStageFlagBits::eHost, {},
        { { vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eTransferRead,
            all_dev | vk::AccessFlagBits::eHostRead } },
        {}, {});
    const uint64_t sval = ++sctx->h2_out_val;
    scctx->s->signal_semaphores.push_back({ sctx->h2_out_sem, sval });
    ggml_vk_ctx_end(scctx);
    for (auto & cpy : scctx->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
    for (auto & mset : scctx->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }
    scctx->in_memcpys.clear();
    scctx->memsets.clear();
    ggml_vk_submit(scctx, {});
    sctx->submit_pending = true;
    sctx->compute_ctx.reset();
    sctx->h2_out_head = soff + n;

    // destination: copy from the ring slot once the relay has filled it
    vk_context dcctx = ggml_vk_get_compute_ctx(dctx);
    if (!dctx->h1_copies_open) {
        ggml_vk_sync_buffers(nullptr, dcctx);
        dctx->h1_copies_open = true;
    }
    const uint64_t dval = ++dctx->h2_in_val;
    auto & waits = dcctx->s->wait_semaphores;
    if (!waits.empty() && waits.back().s == dctx->h2_in_sem) {
        waits.back().value = dval;
    } else {
        waits.push_back({ dctx->h2_in_sem, dval });
    }
    dcctx->s->buffer->buf.copyBuffer(dctx->h1_ring->buffer, dst_buf->buffer, { vk::BufferCopy(doff, dst_offset, n) });
    dctx->h1_ring_head = doff + n;

    ggml_vk_h2_relay::get().push({ sctx->device, sctx->h2_out_sem, sval, (const uint8_t *) sctx->h2_out_ring->ptr + soff,
                                   (uint8_t *) dctx->h1_ring->ptr + doff, n, dctx->device, dctx->h2_in_sem, dval,
                                   &sctx->h2_out_done, &dctx->h2_in_done });
    return true;
}

static bool ggml_backend_vk_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    VK_LOG_DEBUG("ggml_backend_vk_cpy_tensor_async(" << src << " -> " << dst << ", size=" << ggml_vk_device_size(src) << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend_dst->context;

    // Skip zero-size tensors
    if (ggml_nbytes(src) == 0) {
        return true;
    }

    if (dst->buffer->buft != ggml_backend_vk_get_default_buffer_type(backend_dst)) {
        return false;
    }

    ggml_backend_vk_buffer_context * dst_buf_ctx = (ggml_backend_vk_buffer_context *)dst->buffer->context;
    vk_buffer dst_buf = dst_buf_ctx->dev_buffer;

    if (ggml_backend_buffer_is_vk(src->buffer)) {
        ggml_backend_vk_buffer_context * src_buf_ctx = (ggml_backend_vk_buffer_context *)src->buffer->context;

        // Async copy only works within the same device
        if (src_buf_ctx->dev_buffer->device != dst_buf->device) {
            // D165 H2: small tensors from another Vulkan device through the relay
            return ggml_vk_h2_copy_from_device(ctx, backend_src, src, dst_buf, vk_tensor_view_offset(dst));
        }

        vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);

        ggml_vk_buffer_copy_async(compute_ctx, dst_buf, vk_tensor_view_offset(dst),
                                   src_buf_ctx->dev_buffer, vk_tensor_view_offset(src),
                                   ggml_vk_device_size(src));
        return true;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        if (ggml_vk_device_size(src) != ggml_nbytes(src)) {
            return false;
        }
        // D153: a pinned source is read by DMA when the command runs, not now. The scheduler queues user inputs
        // through this path without a barrier and the user overwrites them for the next ubatch, so they must
        // take the synchronous copy (this was hidden while the host buffer was pinned only on devices[0]).
        // D159: the same holds for every host source that is not a weight. A view of a user input does not carry
        // the INPUT flag (chunked qwen4exp QSA passes row slices of pool_mask/tail_idxs), and the CPU backend
        // reuses compute-buffer memory for later nodes while the GPU queue is still behind. Both overwrote the
        // source before the DMA ran (corrupted selection masks, PPL 3.65 -> 218). Only weights, which never
        // change, may be read when the command runs; everything else takes the scheduler's synchronous copy.
        const bool src_static = ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        if (!src_static) {
            // D165 H1: a snapshot taken now keeps that rule without the synchronous copy
            return ggml_vk_h1_stage_host_input(ctx, backend_src, src, dst_buf, vk_tensor_view_offset(dst));
        }

        // weights may come from a shared pinned allocation (DMA at run time)
        vk_buffer pinned_buf = nullptr;
        size_t pinned_offset = 0;
        ggml_vk_host_get(ctx->device, src->data, pinned_buf, pinned_offset, src_static);
        if (pinned_buf == nullptr) {
            return false;
        }

        vk_context cpy_ctx;
        if (ctx->device->async_use_transfer_queue) {
            if (ctx->transfer_ctx.expired()) {
                cpy_ctx = ggml_vk_create_context(ctx, ctx->transfer_cmd_pool);
                ctx->transfer_ctx = cpy_ctx;
                ggml_vk_ctx_begin(ctx->device, cpy_ctx);
            } else {
                cpy_ctx = ctx->transfer_ctx.lock();
            }
        } else {
            cpy_ctx = ggml_vk_get_compute_ctx(ctx);
        }

        return ggml_vk_buffer_write_async(cpy_ctx, dst_buf,
                                          vk_tensor_view_offset(dst),
                                          src->data, ggml_nbytes(src), /*sync_staging =*/ false, src_static);
    }

    GGML_UNUSED(backend_src);
    return false;
}
