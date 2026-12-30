// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_PEER_MAX_BATCH_SIZE
        features.push_back({ "PEER_MAX_BATCH_SIZE", STRINGIFY(GGML_CUDA_PEER_MAX_BATCH_SIZE) });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
#if defined(GGML_USE_HIP) && defined(GGML_HIP_D143_FP8_Q4K)
    if (strcmp(name, "ggml_backend_d143_begin_batch") == 0) {
        return (void *) ggml_cuda_d143_begin_batch;
    }
    if (strcmp(name, "ggml_backend_d143_finish_batch") == 0) {
        return (void *) ggml_cuda_d143_finish_batch;
    }
#endif
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    // R200: steps of a model and its MTP head without idle time in between
    if (strcmp(name, "ggml_backend_share_stream") == 0) {
        return (void *)ggml_backend_cuda_share_stream;
    }
    if (strcmp(name, "ggml_backend_flush") == 0) {
        return (void *)ggml_backend_cuda_flush;
    }
    if (strcmp(name, "ggml_backend_get_result_async") == 0) {
        return (void *)ggml_backend_cuda_get_result_async;
    }
    if (strcmp(name, "ggml_backend_gate_begin") == 0) {
        return (void *)ggml_backend_cuda_gate_begin;
    }
    if (strcmp(name, "ggml_backend_gate_patch") == 0) {
        return (void *)ggml_backend_cuda_gate_patch;
    }
    if (strcmp(name, "ggml_backend_gate_open") == 0) {
        return (void *)ggml_backend_cuda_gate_open;
    }
    if (strcmp(name, "ggml_backend_score_rows") == 0) {
        return (void *)ggml_backend_cuda_score_rows;
    }
    // R186: checksums of loaded weights
    if (strcmp(name, "ggml_backend_weights_host_ptr") == 0) {
        return (void *)ggml_backend_cuda_weights_host_ptr;
    }
    if (strcmp(name, "ggml_backend_weights_sums") == 0) {
        return (void *)ggml_backend_cuda_weights_sums;
    }
    // R177: the expert arena
    if (strcmp(name, "ggml_backend_expert_arena_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_expert_arena_buffer_type_for_device;
    }
    if (strcmp(name, "ggml_backend_expert_arena_set_decode") == 0) {
        return (void *)ggml_backend_cuda_expert_arena_set_decode;
    }
    if (strcmp(name, "ggml_backend_expert_arena_batch") == 0) {
        return (void *)ggml_backend_cuda_expert_arena_batch;
    }
#if defined(GGML_USE_HIP)
    // R215: groups of KV cells for drafts
    if (strcmp(name, "ggml_backend_kv_groups_begin") == 0) {
        return (void *)ggml_backend_cuda_kv_groups_begin;
    }
    if (strcmp(name, "ggml_backend_kv_groups_feed") == 0) {
        return (void *)ggml_backend_cuda_kv_groups_feed;
    }
    if (strcmp(name, "ggml_backend_kv_stream") == 0) {
        return (void *)ggml_backend_cuda_kv_stream;  // R220
    }
    // R228: a draft beside the check of the one before
    if (strcmp(name, "ggml_backend_kv_groups_beside") == 0) {
        return (void *)ggml_backend_cuda_kv_groups_beside;
    }
    if (strcmp(name, "ggml_backend_kv_groups_refresh") == 0) {
        return (void *)ggml_backend_cuda_kv_groups_refresh;
    }
    if (strcmp(name, "ggml_backend_idle") == 0) {
        return (void *)ggml_backend_cuda_idle;
    }
#endif
    if (strcmp(name, "ggml_backend_buft_compute_max_chunk") == 0) {
        return (void *)ggml_backend_cuda_compute_max_chunk;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_cuda_info().device_count; i++) {
                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);

                cudaDeviceProp prop;
                CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
                dev_ctx->description = prop.name;

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), i));
                dev_ctx->pci_bus_id = pci_bus_id;
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
