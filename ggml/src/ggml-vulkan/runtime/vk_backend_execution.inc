// Backend synchronization, graph execution, fusion, optimization, and events.

// D165: GPU timeline trace (GGML_VK_TIMELINE=1, diagnostics only). Every graph gets a GPU timestamp before its
// first command and after its last one; at the next synchronize both are converted to host time with
// VK_KHR_calibrated_timestamps and logged together with the host times of the graph_compute call and of the
// synchronize wait. Host time is QPC on Windows and CLOCK_MONOTONIC_RAW elsewhere, so both devices share it.
static constexpr uint32_t VK_TL_SLOTS = 256;

static int64_t ggml_vk_tl_raw_to_us(uint64_t raw) {
#if defined(_WIN32)
    static const uint64_t freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return (uint64_t)f.QuadPart; }();
    return (int64_t)((raw / freq) * 1000000 + (raw % freq) * 1000000 / freq);
#else
    return (int64_t)(raw / 1000);
#endif
}

static int64_t ggml_vk_tl_host_us() {
#if defined(_WIN32)
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return ggml_vk_tl_raw_to_us((uint64_t)c.QuadPart);
#else
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ggml_vk_tl_raw_to_us((uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec);
#endif
}

static bool ggml_vk_tl_enabled(const ggml_backend_vk_context * ctx) {
    return ctx->device->timeline_ts && !vk_perf_logger_enabled;
}

static void ggml_vk_tl_begin(ggml_backend_vk_context * ctx, int n_nodes) {
    if (ctx->tl_pending.size() >= VK_TL_SLOTS) {
        return;
    }
    if (!ctx->tl_pool) {
        vk::QueryPoolCreateInfo qci;
        qci.queryType = vk::QueryType::eTimestamp;
        qci.queryCount = 2 * VK_TL_SLOTS;
        ctx->tl_pool = ctx->device->device.createQueryPool(qci);
    }
    const uint32_t slot = ctx->tl_next++ % VK_TL_SLOTS;
    vk_context cctx = ggml_vk_get_compute_ctx(ctx);
    cctx->s->buffer->buf.resetQueryPool(ctx->tl_pool, 2 * slot, 2);
    cctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, ctx->tl_pool, 2 * slot);
    ctx->tl_cur_slot = slot;
    ctx->tl_end_pending = true;
    ctx->tl_pending.push_back({ slot, n_nodes, ggml_vk_tl_host_us(), 0 });
}

// the end timestamp goes into the command buffer that carries the last node, right before it is closed
static void ggml_vk_tl_end(ggml_backend_vk_context * ctx, vk_context & cctx) {
    if (!ctx->tl_end_pending || !cctx || !cctx->s) {
        return;
    }
    cctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, ctx->tl_pool, 2 * ctx->tl_cur_slot + 1);
    ctx->tl_end_pending = false;
}

static void ggml_vk_tl_flush(ggml_backend_vk_context * ctx, int64_t sync_begin_us) {
    if (ctx->tl_pending.empty()) {
        return;
    }
    const int64_t sync_end_us = ggml_vk_tl_host_us();

    VkCalibratedTimestampInfoKHR info[2] = {};
    info[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    info[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
    info[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
#if defined(_WIN32)
    info[1].timeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
#else
    info[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR;
#endif
    uint64_t cal[2] = {};
    uint64_t deviation = 0;
    const VkResult r = ctx->device->get_calibrated_ts((VkDevice)ctx->device->device, 2, info, cal, &deviation);

    std::vector<uint64_t> ts(2 * VK_TL_SLOTS);
    bool ok = r == VK_SUCCESS;
    for (const auto & e : ctx->tl_pending) {
        if (!ok) {
            break;
        }
        ok = ctx->device->device.getQueryPoolResults(ctx->tl_pool, 2 * e.slot, 2, 2 * sizeof(uint64_t), &ts[2 * e.slot],
                                                     sizeof(uint64_t), vk::QueryResultFlagBits::e64) == vk::Result::eSuccess;
    }
    if (ok) {
        const double period_us = ctx->device->properties.limits.timestampPeriod / 1000.0;
        const int64_t cal_host_us = ggml_vk_tl_raw_to_us(cal[1]);
        auto to_host = [&](uint64_t t) { return cal_host_us + (int64_t)llround(((double)(int64_t)(t - cal[0])) * period_us); };
        for (const auto & e : ctx->tl_pending) {
            GGML_LOG_INFO("vk_timeline: dev=%s nodes=%d host_begin=%lld host_end=%lld gpu_begin=%lld gpu_end=%lld sync_begin=%lld sync_end=%lld dev_ns=%llu fence_end=%lld out_bytes=%zu\n",
                          ctx->name.c_str(), e.n_nodes, (long long)e.host_begin_us, (long long)e.host_end_us,
                          (long long)to_host(ts[2 * e.slot]), (long long)to_host(ts[2 * e.slot + 1]),
                          (long long)sync_begin_us, (long long)sync_end_us, (unsigned long long)deviation,
                          (long long)ctx->tl_fence_us, ctx->tl_out_bytes);
        }
    } else {
        GGML_LOG_WARN("vk_timeline: %s: no results (%d)\n", ctx->name.c_str(), (int)r);
    }
    ctx->tl_pending.clear();
}

static void ggml_vk_synchronize(ggml_backend_vk_context * ctx) {
    VK_LOG_DEBUG("ggml_vk_synchronize()");
    const int64_t tl_sync_begin_us = ctx->tl_pending.empty() ? 0 : ggml_vk_tl_host_us();
    ctx->tl_fence_us = 0;
    ctx->tl_out_bytes = 0;

    bool do_transfer = !ctx->compute_ctx.expired();

    if (ggml_vk_submit_transfer_ctx(ctx)) {
        ctx->submit_pending = true;
    }

    vk_context compute_ctx;
    vk_command_buffer* cmd_buf = nullptr;
    if (do_transfer) {
        compute_ctx = ctx->compute_ctx.lock();
        if (compute_ctx->s) {
            cmd_buf = compute_ctx->s->buffer;
        }

        ggml_vk_ctx_end(compute_ctx);

        for (auto& cpy : compute_ctx->in_memcpys) {
            memcpy(cpy.dst, cpy.src, cpy.n);
        }

        ggml_vk_submit(compute_ctx, {});
        ctx->submit_pending = true;
    }

    if (ctx->submit_pending) {
        if (ctx->device->async_use_transfer_queue && ctx->transfer_semaphore_last_submitted < ctx->transfer_semaphore.value) {
            vk::TimelineSemaphoreSubmitInfo tl_info{
                1, &ctx->transfer_semaphore.value,
                0, nullptr,
            };
            vk::PipelineStageFlags stage = ctx->device->transfer_queue.stage_flags;
            vk::SubmitInfo si{
                1, &ctx->transfer_semaphore.s, &stage,
                0, nullptr,
                0, nullptr,
            };
            si.setPNext(&tl_info);
            std::lock_guard<std::mutex> guard(queue_mutex);
            ctx->device->compute_queue.queue.submit({ si }, ctx->fence);
            ctx->transfer_semaphore_last_submitted = ctx->transfer_semaphore.value;
        } else {
            std::lock_guard<std::mutex> guard(queue_mutex);
            ctx->device->compute_queue.queue.submit({}, ctx->fence);
        }
        ggml_vk_wait_for_fence(ctx);
        if (tl_sync_begin_us) {
            ctx->tl_fence_us = ggml_vk_tl_host_us();
        }
        ctx->submit_pending = false;
        if (cmd_buf) {
            cmd_buf->in_use = false;
            cmd_buf->buf.reset();
        }
    }

    if (do_transfer) {
        if (tl_sync_begin_us) {
            ctx->tl_out_bytes = 0;
            for (auto& cpy : compute_ctx->out_memcpys) {
                ctx->tl_out_bytes += cpy.n;
            }
        }
        for (auto& cpy : compute_ctx->out_memcpys) {
            memcpy(cpy.dst, cpy.src, cpy.n);
        }
        ctx->compute_ctx.reset();
    }

    // D158: KV prefetch copies are waited for by compute batches; make sure of it before the transfer
    // command pool is reset
    if (ctx->kvpf_copy_sem.s && ctx->kvpf_copy_sem.value > ctx->kvpf_copy_waited) {
        vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 1, &ctx->kvpf_copy_sem.s, &ctx->kvpf_copy_sem.value };
        VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "kv_prefetch synchronize");
        ctx->kvpf_copy_waited = ctx->kvpf_copy_sem.value;
    }
    // D159: expert prefetch copies, same reason
    // (copies for the next graph live in their own pools and are not waited for here)
    if (ctx->expf_copy_sem.s && ctx->expf_sync_value > ctx->expf_copy_waited) {
        vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 1, &ctx->expf_copy_sem.s, &ctx->expf_sync_value };
        VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "expert_prefetch synchronize");
        ctx->expf_copy_waited = ctx->expf_sync_value;
    }
    // D165 H1: every input copy recorded so far has been submitted and waited for, the ring is free
    ctx->h1_ring_head = 0;
    ctx->h1_copies_open = false;
    // D165 H2: the out ring is free once the relay has read every copy (the fence above covers the copies;
    // the relay follows within microseconds). Relay writes into h1_ring are covered by the fence, because the
    // submission holding the copies waited for the relay's signal; the second wait only makes sure the relay has
    // left vkSignalSemaphore before the semaphore can be destroyed.
    if (ctx->h2_out_val != 0) {
        while (ctx->h2_out_done.load(std::memory_order_acquire) < ctx->h2_out_val) {
            YIELD();
        }
        ctx->h2_out_head = 0;
    }
    while (ctx->h2_in_done.load(std::memory_order_acquire) < ctx->h2_in_val) {
        YIELD();
    }

    if (!ctx->tl_pending.empty() && !ctx->tl_end_pending) {
        ggml_vk_tl_flush(ctx, tl_sync_begin_us);
    }

    // D159: stages replaced on growth are idle now (the disk tier frees its staging at its own idle points)
    ctx->expert_stage_retired.clear();
    if (ctx->disk_io) {
        ggml_vk_disk_stage_retired_clear(ctx->disk_io.get());
    }
}

static void ggml_backend_vk_synchronize(ggml_backend_t backend) {
    VK_LOG_DEBUG("ggml_backend_vk_synchronize()");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;

    ggml_vk_synchronize(ctx);

    ggml_vk_graph_cleanup(ctx);
}

static bool ggml_vk_is_empty(ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
}

static bool ggml_vk_is_dense_ffn_glu_candidate(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor ** up, const ggml_tensor ** gate, const ggml_tensor ** glu) {
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { node_idx + 2 })) {
        return false;
    }

    const ggml_tensor * mm0 = cgraph->nodes[node_idx];
    const ggml_tensor * mm1 = cgraph->nodes[node_idx + 1];
    const ggml_tensor * cur_glu = cgraph->nodes[node_idx + 2];

    if (cur_glu->src[0] == mm0 && cur_glu->src[1] == mm1) {
        *gate = mm0;
        *up = mm1;
    } else if (cur_glu->src[0] == mm1 && cur_glu->src[1] == mm0) {
        *gate = mm1;
        *up = mm0;
    } else {
        return false;
    }

    if ((*up)->src[0]->type != (*gate)->src[0]->type ||
        !ggml_are_same_shape((*up)->src[0], (*gate)->src[0]) ||
        !ggml_are_same_stride((*up)->src[0], (*gate)->src[0])) {
        return false;
    }

    if ((*up)->src[1] != (*gate)->src[1]) {
        return false;
    }

    if ((*up)->src[2] != (*gate)->src[2]) {
        return false;
    }

    const ggml_glu_op glu_op = ggml_get_glu_op(cur_glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_SWIGLU_OAI) {
        return false;
    }

    if (ggml_get_op_params_i32(cur_glu, 1) != 0) {
        return false;
    }

    *glu = cur_glu;
    return true;
}

static bool ggml_vk_is_dense_ffn_block_candidate(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor ** up, const ggml_tensor ** gate, const ggml_tensor ** glu, const ggml_tensor ** down) {
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { node_idx + 3 })) {
        return false;
    }

    if (!ggml_vk_is_dense_ffn_glu_candidate(cgraph, node_idx, up, gate, glu)) {
        return false;
    }

    const ggml_tensor * cur_down = cgraph->nodes[node_idx + 3];
    if (cur_down->src[1] != *glu) {
        return false;
    }

    if (cur_down->src[0]->type != (*up)->src[0]->type) {
        return false;
    }

    *down = cur_down;
    return true;
}

static bool ggml_vk_is_dense_ffn_view_block_candidate(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * up, const ggml_tensor * glu, const ggml_tensor ** down, int * view_count, bool * view_hazard, bool * fuse_reject) {
    int block_node_idxs[8];
    ggml_op block_ops[8];
    int block_count = 0;

    block_node_idxs[block_count] = node_idx;
    block_ops[block_count++] = GGML_OP_MUL_MAT;
    block_node_idxs[block_count] = node_idx + 1;
    block_ops[block_count++] = GGML_OP_MUL_MAT;
    block_node_idxs[block_count] = node_idx + 2;
    block_ops[block_count++] = GGML_OP_GLU;

    const ggml_tensor * activation = glu;
    int next_node_idx = node_idx + 3;
    *view_count = 0;
    *view_hazard = false;
    *fuse_reject = false;

    while (next_node_idx < cgraph->n_nodes && cgraph->nodes[next_node_idx]->op == GGML_OP_VIEW && cgraph->nodes[next_node_idx]->src[0] == activation && *view_count < 4) {
        const ggml_tensor * view = cgraph->nodes[next_node_idx];
        if (view->type != activation->type || ggml_nelements(view) != ggml_nelements(activation) || view->view_offs != 0) {
            *view_hazard = true;
            return false;
        }

        block_node_idxs[block_count] = next_node_idx;
        block_ops[block_count++] = GGML_OP_VIEW;
        activation = view;
        (*view_count)++;
        next_node_idx++;
    }

    if (*view_count == 0 || next_node_idx >= cgraph->n_nodes || cgraph->nodes[next_node_idx]->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const ggml_tensor * cur_down = cgraph->nodes[next_node_idx];
    if (cur_down->src[1] != activation || cur_down->src[0]->type != up->src[0]->type) {
        return false;
    }

    block_node_idxs[block_count] = next_node_idx;
    block_ops[block_count++] = GGML_OP_MUL_MAT;
    const int output_idx = next_node_idx;
    if (!ggml_can_fuse_subgraph_ext(cgraph, block_node_idxs, block_count, block_ops, &output_idx, 1)) {
        *fuse_reject = true;
        return false;
    }

    *down = cur_down;
    return true;
}

static int ggml_vk_find_dense_ffn_down_node(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * up, const ggml_tensor * glu, int search_limit) {
    const int search_end = std::min(cgraph->n_nodes, node_idx + search_limit);
    for (int search_idx = node_idx + 3; search_idx < search_end; ++search_idx) {
        const ggml_tensor * candidate = cgraph->nodes[search_idx];
        if (candidate->op != GGML_OP_MUL_MAT) {
            continue;
        }
        if (candidate->src[1] != glu) {
            continue;
        }
        if (candidate->src[0]->type != up->src[0]->type) {
            continue;
        }
        return search_idx;
    }

    return -1;
}

static bool ggml_vk_can_fuse_dense_ffn_nonadjacent_block(const struct ggml_cgraph * cgraph, int node_idx, int down_idx) {
    int block_node_idxs[4] = { node_idx, node_idx + 1, node_idx + 2, down_idx };
    ggml_op block_ops[4] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT };
    return ggml_can_fuse_subgraph_ext(cgraph, block_node_idxs, 4, block_ops, &down_idx, 1);
}

static void ggml_vk_trace_dense_ffn_glu_candidates(const struct ggml_cgraph * cgraph) {
    int candidates = 0;
    int block_candidates = 0;
    int view_block_candidates = 0;
    int scan_block_candidates = 0;
    int scan_block_misses = 0;
    int scan_block_fuse_reject = 0;
    int view_block_hazard = 0;
    int view_block_fuse_reject = 0;
    int view_block_struct_reject = 0;
    int block_missing_next = 0;
    int block_next_not_mul_mat = 0;
    int block_src_mismatch = 0;
    int block_type_mismatch = 0;
    int block_fuse_reject = 0;
    int prefill_candidates = 0;
    int q3_candidates = 0;
    std::map<std::string, int> shapes;
    std::map<std::string, int> block_shapes;
    std::map<std::string, int> view_block_shapes;
    std::map<std::string, int> scan_block_shapes;
    std::map<std::string, int> block_next_ops;
    std::map<std::string, int> block_next_view_sources;

    for (int node_index = 0; node_index + 2 < cgraph->n_nodes; ++node_index) {
        const ggml_tensor * up = nullptr;
        const ggml_tensor * gate = nullptr;
        const ggml_tensor * glu = nullptr;
        if (!ggml_vk_is_dense_ffn_glu_candidate(cgraph, node_index, &up, &gate, &glu)) {
            continue;
        }

        candidates++;
        if (up->ne[1] > 1) {
            prefill_candidates++;
        }
        if (up->src[0]->type == GGML_TYPE_Q3_K) {
            q3_candidates++;
        }

        std::ostringstream key;
        key << ggml_type_name(up->src[0]->type)
            << " glu=" << ggml_glu_op_name(ggml_get_glu_op(glu))
            << " m=" << up->ne[0]
            << " n=" << up->ne[1]
            << " k=" << up->src[1]->ne[0];
        shapes[key.str()]++;

        const int scan_down_idx = ggml_vk_find_dense_ffn_down_node(cgraph, node_index, up, glu, 32);
        if (scan_down_idx >= 0) {
            const ggml_tensor * scan_down = cgraph->nodes[scan_down_idx];
            if (ggml_vk_can_fuse_dense_ffn_nonadjacent_block(cgraph, node_index, scan_down_idx)) {
                scan_block_candidates++;

                std::ostringstream scan_key;
                scan_key << ggml_type_name(up->src[0]->type)
                         << " glu=" << ggml_glu_op_name(ggml_get_glu_op(glu))
                         << " gap=" << (scan_down_idx - node_index)
                         << " gate_up_m=" << up->ne[0]
                         << " gate_up_n=" << up->ne[1]
                         << " gate_up_k=" << up->src[1]->ne[0]
                         << " down_m=" << scan_down->ne[0]
                         << " down_n=" << scan_down->ne[1]
                         << " down_k=" << scan_down->src[1]->ne[0];
                scan_block_shapes[scan_key.str()]++;
            } else {
                scan_block_fuse_reject++;
            }
        } else {
            scan_block_misses++;
        }

        const ggml_tensor * down = nullptr;
        if (node_index + 3 >= cgraph->n_nodes) {
            block_missing_next++;
        } else {
            down = cgraph->nodes[node_index + 3];
            if (down->op != GGML_OP_MUL_MAT) {
                block_next_not_mul_mat++;
                block_next_ops[ggml_op_name(down->op)]++;
                if (down->op == GGML_OP_VIEW) {
                    std::ostringstream view_src_key;
                    const ggml_tensor * view_src = down->src[0];
                    view_src_key << "src=" << (view_src != nullptr ? ggml_op_name(view_src->op) : "null")
                                 << " src_is_glu=" << (view_src == glu ? 1 : 0)
                                 << " view_ne=" << down->ne[0] << "x" << down->ne[1]
                                 << " glu_ne=" << glu->ne[0] << "x" << glu->ne[1];
                    block_next_view_sources[view_src_key.str()]++;
                }

                int view_count = 0;
                bool view_hazard = false;
                bool fuse_reject = false;
                const ggml_tensor * view_down = nullptr;
                if (ggml_vk_is_dense_ffn_view_block_candidate(cgraph, node_index, up, glu, &view_down, &view_count, &view_hazard, &fuse_reject)) {
                    view_block_candidates++;

                    std::ostringstream view_block_key;
                    view_block_key << ggml_type_name(up->src[0]->type)
                                   << " glu=" << ggml_glu_op_name(ggml_get_glu_op(glu))
                                   << " views=" << view_count
                                   << " gate_up_m=" << up->ne[0]
                                   << " gate_up_n=" << up->ne[1]
                                   << " gate_up_k=" << up->src[1]->ne[0]
                                   << " down_m=" << view_down->ne[0]
                                   << " down_n=" << view_down->ne[1]
                                   << " down_k=" << view_down->src[1]->ne[0];
                    view_block_shapes[view_block_key.str()]++;
                } else if (view_hazard) {
                    view_block_hazard++;
                } else if (fuse_reject) {
                    view_block_fuse_reject++;
                } else {
                    view_block_struct_reject++;
                }
            } else if (down->src[1] != glu) {
                block_src_mismatch++;
            } else if (down->src[0]->type != up->src[0]->type) {
                block_type_mismatch++;
            } else if (!ggml_can_fuse_subgraph(cgraph, node_index, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { node_index + 3 })) {
                block_fuse_reject++;
            } else if (ggml_vk_is_dense_ffn_block_candidate(cgraph, node_index, &up, &gate, &glu, &down)) {
                block_candidates++;

                std::ostringstream block_key;
                block_key << ggml_type_name(up->src[0]->type)
                          << " glu=" << ggml_glu_op_name(ggml_get_glu_op(glu))
                          << " gate_up_m=" << up->ne[0]
                          << " gate_up_n=" << up->ne[1]
                          << " gate_up_k=" << up->src[1]->ne[0]
                          << " down_m=" << down->ne[0]
                          << " down_n=" << down->ne[1]
                          << " down_k=" << down->src[1]->ne[0];
                block_shapes[block_key.str()]++;
            }
        }
    }

    if (candidates == 0) {
        return;
    }

    std::cerr << "ggml_vulkan: ffn_route_trace candidates=" << candidates
              << " blocks=" << block_candidates
              << " view_blocks=" << view_block_candidates
              << " scan_blocks=" << scan_block_candidates
              << " prefill=" << prefill_candidates
              << " q3=" << q3_candidates << std::endl;
    for (const auto & item : shapes) {
        std::cerr << "ggml_vulkan: ffn_route_trace " << item.first
                  << " count=" << item.second << std::endl;
    }
    for (const auto & item : block_shapes) {
        std::cerr << "ggml_vulkan: ffn_block_trace " << item.first
                  << " count=" << item.second << std::endl;
    }
    for (const auto & item : view_block_shapes) {
        std::cerr << "ggml_vulkan: ffn_view_block_trace " << item.first
                  << " count=" << item.second << std::endl;
    }
    for (const auto & item : scan_block_shapes) {
        std::cerr << "ggml_vulkan: ffn_scan_block_trace " << item.first
                  << " count=" << item.second << std::endl;
    }
    if (scan_block_misses != 0 || scan_block_fuse_reject != 0) {
        std::cerr << "ggml_vulkan: ffn_scan_block_trace rejects"
                  << " missing_down=" << scan_block_misses
                  << " fuse_reject=" << scan_block_fuse_reject << std::endl;
    }
    if (view_block_hazard != 0 || view_block_fuse_reject != 0 || view_block_struct_reject != 0) {
        std::cerr << "ggml_vulkan: ffn_view_block_trace rejects"
                  << " view_hazard=" << view_block_hazard
                  << " fuse_reject=" << view_block_fuse_reject
                  << " struct_reject=" << view_block_struct_reject << std::endl;
    }
    if (block_missing_next != 0 || block_next_not_mul_mat != 0 || block_src_mismatch != 0 || block_type_mismatch != 0 || block_fuse_reject != 0) {
        std::cerr << "ggml_vulkan: ffn_block_trace rejects"
                  << " missing_next=" << block_missing_next
                  << " next_not_mul_mat=" << block_next_not_mul_mat
                  << " src_mismatch=" << block_src_mismatch
                  << " type_mismatch=" << block_type_mismatch
                  << " fuse_reject=" << block_fuse_reject << std::endl;
        for (const auto & item : block_next_ops) {
            std::cerr << "ggml_vulkan: ffn_block_trace reject_next_op " << item.first
                      << " count=" << item.second << std::endl;
        }
        for (const auto & item : block_next_view_sources) {
            std::cerr << "ggml_vulkan: ffn_block_trace reject_next_view " << item.first
                      << " count=" << item.second << std::endl;
        }
    }
}

static bool ggml_vk_can_fuse_unary_mul(const struct ggml_cgraph * cgraph, int unary_idx, int mul_idx) {
    const ggml_tensor * unary = cgraph->nodes[unary_idx];
    const ggml_tensor * mul = cgraph->nodes[mul_idx];

    if (ggml_vk_unary_mul_op_index(ggml_get_unary_op(unary)) < 0) {
        return false;
    }
    if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
        return false;
    }
    if (unary->type != mul->type) {
        return false;
    }
    if (mul->src[0] != unary && mul->src[1] != unary) {
        return false;
    }
    const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
    if (other == nullptr || other->type != unary->type) {
        return false;
    }
    if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0])) {
        return false;
    }
    // fastmod needs src to tile into dst
    if (mul->src[0] == unary) {
        return ggml_can_repeat(other, unary);
    }
    return ggml_can_repeat(unary, mul->src[0]);
}

static bool ggml_vk_can_fuse_unary_mul_pair(const struct ggml_cgraph * cgraph, int node_idx) {
    const enum ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_MUL };
    const int outputs[] = { node_idx + 1 };
    return ggml_can_fuse_subgraph(cgraph, node_idx, 2, ops, outputs, 1) &&
           ggml_vk_can_fuse_unary_mul(cgraph, node_idx, node_idx + 1);
}

static bool ggml_vk_can_fuse(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops) {
    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL) {
        return ggml_vk_can_fuse_unary_mul_pair(cgraph, node_idx);
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        // additional constraints specific to this fusion
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul = cgraph->nodes[node_idx + 1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
        // rms_norm only supports f32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }
        // if rms_norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] &&
            !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        // rms_norm shader assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }
    }
    auto const &mm_add_ok = [&](const ggml_tensor *mul, const ggml_tensor *add) {
        const ggml_tensor *bias = add->src[0] == mul ? add->src[1] : add->src[0];

        // mat-vec only
        if (ggml_nrows(mul) != 1) {
            return false;
        }
        // shaders assume the types match
        if (mul->type != bias->type) {
            return false;
        }
        // shaders reuse the D shape for bias
        if (!ggml_are_same_shape(mul, bias) ||
            !ggml_are_same_stride(mul, bias)) {
            return false;
        }
        // unaligned bias isn't handled
        if (get_misalign_bytes(ctx, bias) != 0) {
            return false;
        }
        return true;
    };

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_ADD) {
        // additional constraints specific to this fusion
        const ggml_tensor *mul = cgraph->nodes[node_idx];
        const ggml_tensor *add = cgraph->nodes[node_idx + 1];

        if (!mm_add_ok(mul, add)) {
            return false;
        }
        if (ops.size() == 3) {
            if (ops.begin()[2] != GGML_OP_ADD) {
                return false;
            }
            if (!mm_add_ok(add, cgraph->nodes[node_idx + 2])) {
                return false;
            }
        }
    }

    auto const &mmid_mul_ok = [&](const ggml_tensor *mmid, const ggml_tensor *mul) {
        const ggml_tensor *scale = mul->src[1];

        if (mmid != mul->src[0]) {
            return false;
        }
        // mat-vec only
        if (!ggml_vk_use_mul_mat_vec_id(cgraph, node_idx)) {
            return false;
        }
        // shaders assume the types match
        if (mmid->type != scale->type) {
            return false;
        }
        // shaders assume the bias is contiguous
        if (!ggml_is_contiguous(scale)) {
            return false;
        }
        // unaligned bias isn't handled
        if (get_misalign_bytes(ctx, scale) != 0) {
            return false;
        }
        // shader only indexes by expert index
        if (scale->ne[0] != 1 ||
            scale->ne[1] != mul->ne[1] ||
            scale->ne[2] != 1 ||
            scale->ne[3] != 1) {
            return false;
        }
        return true;
    };

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_MUL_MAT_ID && ops.begin()[1] == GGML_OP_ADD_ID) {
        // additional constraints specific to this fusion
        const ggml_tensor *mul = cgraph->nodes[node_idx];
        const ggml_tensor *add = cgraph->nodes[node_idx + 1];
        const ggml_tensor *bias = add->src[1];

        if (mul != add->src[0]) {
            return false;
        }
        // mat-vec only
        if (!ggml_vk_use_mul_mat_vec_id(cgraph, node_idx)) {
            return false;
        }
        // shaders assume the types match
        if (mul->type != bias->type) {
            return false;
        }
        // shaders assume the bias is contiguous
        if (!ggml_is_contiguous(bias)) {
            return false;
        }
        // the ID tensor must be the same for mul_mat_id and add_id
        if (mul->src[2] != add->src[2]) {
            return false;
        }
        // unaligned bias isn't handled
        if (get_misalign_bytes(ctx, bias) != 0) {
            return false;
        }

        if (ops.size() == 3) {
            if (ops.begin()[2] != GGML_OP_MUL) {
                return false;
            }
            const ggml_tensor *mul = cgraph->nodes[node_idx + 2];
            return mmid_mul_ok(add, mul);
        }
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_MUL_MAT_ID && ops.begin()[1] == GGML_OP_MUL) {
        // additional constraints specific to this fusion
        const ggml_tensor *mmid = cgraph->nodes[node_idx];
        const ggml_tensor *mul = cgraph->nodes[node_idx + 1];

        if (!mmid_mul_ok(mmid, mul)) {
            return false;
        }
    }

    return true;
}

// Match SSM_CONV + UNARY(SILU) or SSM_CONV + ADD + UNARY(SILU). num_extra is 1 or 2.
static bool ggml_vk_can_fuse_ssm_conv(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
                                      int node_idx, int num_extra) {
    const ggml_tensor * conv = cgraph->nodes[node_idx];
    if (conv->op != GGML_OP_SSM_CONV) {
        return false;
    }

    const ggml_tensor * silu = nullptr;
    const ggml_tensor * bias = nullptr;

    if (num_extra == 1) {
        if (!ggml_can_fuse(cgraph, node_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY })) {
            return false;
        }
        silu = cgraph->nodes[node_idx + 1];
    } else if (num_extra == 2) {
        if (!ggml_can_fuse(cgraph, node_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY })) {
            return false;
        }
        const ggml_tensor * add = cgraph->nodes[node_idx + 1];
        silu = cgraph->nodes[node_idx + 2];
        bias = (add->src[0] == conv) ? add->src[1] : add->src[0];

        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        // bias must be channel-wise (one element per channel of the conv output)
        if (ggml_nelements(bias) != conv->ne[0] || bias->ne[0] != conv->ne[0]) {
            return false;
        }
        if (add->type != GGML_TYPE_F32) {
            return false;
        }
        // The shader doesn't apply per-tensor offsets, so reject misaligned bias.
        if (get_misalign_bytes(ctx, bias) != 0) {
            return false;
        }
    } else {
        return false;
    }

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }
    // The shader writes to the fused dst using its own strides, but the push constants don't
    // carry a per-tensor offset, so the binding must be naturally aligned.
    if (get_misalign_bytes(ctx, silu) != 0) {
        return false;
    }
    return true;
}

static bool ggml_vk_can_fuse_topk_moe(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
                                      int node_idx, topk_moe_mode mode) {

    const ggml_tensor * softmax;
    const ggml_tensor * weights;
    const ggml_tensor * get_rows;
    const ggml_tensor * argsort;

    switch (mode) {
    case TOPK_MOE_EARLY_SOFTMAX_NORM:
        softmax = cgraph->nodes[node_idx + 0];
        weights = cgraph->nodes[node_idx + 9];
        get_rows = cgraph->nodes[node_idx + 4];
        argsort = cgraph->nodes[node_idx + 2];
        break;
    case TOPK_MOE_SIGMOID_NORM_BIAS:
        softmax = cgraph->nodes[node_idx + 0]; // really sigmoid
        weights = cgraph->nodes[node_idx + 10];
        get_rows = cgraph->nodes[node_idx + 5];
        argsort = cgraph->nodes[node_idx + 3];
        if (ggml_get_unary_op(softmax) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        // bias is expected to be 1D
        if (ggml_nrows(cgraph->nodes[node_idx + 2]->src[1]) != 1 ||
            !ggml_is_contiguous(cgraph->nodes[node_idx + 2]->src[1])) {
            return false;
        }
        // sigmoid fusion seems to generate infinities on moltenvk
        if (ctx->device->driver_id == vk::DriverId::eMoltenvk) {
            return false;
        }
        break;
    case TOPK_MOE_EARLY_SOFTMAX:
        softmax = cgraph->nodes[node_idx + 0];
        weights = cgraph->nodes[node_idx + 4];
        get_rows = cgraph->nodes[node_idx + 4];
        argsort = cgraph->nodes[node_idx + 2];
        break;
    case TOPK_MOE_LATE_SOFTMAX:
        softmax = cgraph->nodes[node_idx + 4];
        weights = cgraph->nodes[node_idx + 5];
        get_rows = cgraph->nodes[node_idx + 2];
        argsort = cgraph->nodes[node_idx + 0];
        break;
    default:
        return false;
    }

    ggml_tensor * probs = get_rows->src[0];
    if (probs->op != GGML_OP_RESHAPE) {
        return false;
    }
    probs = probs->src[0];
    ggml_tensor * selection_probs = argsort->src[0];

    if (probs != selection_probs && mode != TOPK_MOE_SIGMOID_NORM_BIAS) {
        return false;
    }

    if (!ggml_is_contiguous(softmax->src[0]) || !ggml_is_contiguous(weights)) {
        return false;
    }

    if (softmax->op == GGML_OP_SOFT_MAX) {
        const float * op_params = (const float *)softmax->op_params;

        float scale = op_params[0];
        float max_bias = op_params[1];

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    }

    const int n_expert = softmax->ne[0];
    if (n_expert > (1 << (num_topk_moe_pipelines-1))) {
        return false;
    }

    if (!ctx->device->subgroup_arithmetic ||
        !ctx->device->subgroup_shuffle ||
        !ctx->device->subgroup_require_full_support ||
        ctx->device->disable_fusion) {
        return false;
    }

    return true;
}

// D147: manual op-sequence match (ggml_can_fuse_subgraph rejects the mask's external
// reshape/cpy). Upstream #28032.
static bool ggml_vk_match_ops(const struct ggml_cgraph * cgraph, int node_idx,
                              const std::initializer_list<ggml_op> & ops) {
    if (node_idx + (int) ops.size() > cgraph->n_nodes) {
        return false;
    }
    for (size_t j = 0; j < ops.size(); ++j) {
        const ggml_tensor * node = cgraph->nodes[node_idx + j];
        if (node->op != ops.begin()[j] ||
            (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
    }
    return true;
}

// D147: true if the qwen4 QSA indexer top-k can be fused at node_idx (the get_rows).
// Upstream #28032.
static bool ggml_vk_can_fuse_topk_qsa(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx) {
    if (ctx->device->disable_fusion || !ctx->device->pipeline_topk_radix_qsa) {
        return false;
    }

    const int n_ops = topk_qsa_pattern.size();
    if (!ggml_vk_match_ops(cgraph, node_idx, topk_qsa_pattern) ||
        !ggml_check_edges(cgraph, node_idx, topk_qsa_edges)) {
        return false;
    }

    // elided nodes must be single-use (cpy counts its own src[1] self-reference)
    for (int j = 0; j < n_ops - 1; ++j) {
        const ggml_tensor * node = cgraph->nodes[node_idx + j];
        const int32_t want = node->op == GGML_OP_CPY ? 2 : 1;
        if (ggml_node_get_use_count(cgraph, node_idx + j) != want) {
            return false;
        }
    }

    const ggml_tensor * get_rows = cgraph->nodes[node_idx + 0];
    const ggml_tensor * add      = cgraph->nodes[node_idx + n_ops - 2];
    const ggml_tensor * top_k    = cgraph->nodes[node_idx + n_ops - 1];

    const ggml_tensor * scores   = get_rows->src[0]; // [n_tps, n_blocks, n_stream]
    const ggml_tensor * cell_blk = get_rows->src[1]; // [n_kv, n_stream]
    const ggml_tensor * expanded = add->src[0];      // [n_kv, n_tps, n_stream]

    // raw mask: follow the reshape/cpy chain back to the materialized f16 input
    const ggml_tensor * mask = add->src[1];
    while (mask && (mask->op == GGML_OP_RESHAPE || mask->op == GGML_OP_CPY)) {
        mask = mask->src[0];
    }
    if (!mask || mask->type != GGML_TYPE_F16) {
        return false;
    }

    if (scores->type != GGML_TYPE_F32 || cell_blk->type != GGML_TYPE_I32 || top_k->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(scores) || !ggml_is_contiguous(cell_blk) || !ggml_is_contiguous(mask) ||
        !ggml_is_contiguous(expanded) || !ggml_is_contiguous(top_k)) {
        return false;
    }

    const int64_t n_tps    = scores->ne[0];
    const int64_t n_blocks = scores->ne[1];
    const int64_t n_stream = scores->ne[2];
    const int64_t n_kv     = cell_blk->ne[0];
    const int64_t width    = top_k->ne[0];

    // pin the indexer layout the shader's addressing assumes
    if (scores->ne[3] != 1 || cell_blk->ne[1] != n_stream || ggml_nrows(cell_blk) != n_stream ||
        ggml_nelements(mask) != n_kv * n_tps * n_stream ||
        expanded->ne[0] != n_kv || expanded->ne[1] != n_tps || expanded->ne[2] != n_stream ||
        top_k->ne[1] != n_tps || top_k->ne[2] != n_stream || top_k->ne[3] != 1 ||
        n_blocks <= 0 || n_kv <= 0 || width <= 0 || width > n_kv) {
        return false;
    }

    // only worth it in the radix regime; small k uses the faster tournament unfused
    const uint32_t k_min_pipeline = std::max((uint32_t) log2f(float(width)) + 1, ctx->device->subgroup_size_log2);
    if (k_min_pipeline < num_topk_pipelines && ctx->device->pipeline_topk_f32[k_min_pipeline]) {
        return false;
    }
    return true;
}

// D147: upstream #29520
static bool ggml_vk_can_fuse_hc_post_gate(const struct ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
    const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
    const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

    // D165 G1: off by default. A sigmoid computed inside the hc_post shader is not bit-identical to the
    // SIGMOID kernel in every graph (the MTP draft/verify graphs changed their text with it), so the gate
    // is fused as SCALE->SIGMOID (sigmoid.comp) + SCALE->HC_POST instead. GGML_VK_HC_GATE4=1 turns it on.
    static const bool gate4_on = [] {
        const char * v = getenv("GGML_VK_HC_GATE4");
        return v != nullptr && atoi(v) != 0;
    }();
    if (!gate4_on) {
        return false;
    }

    // the shader folds scale -> sigmoid -> scale; a bias on either scale is not handled
    return ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
           ggml_get_op_params_f32(scale_in, 1) == 0.0f &&
           ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
           scale_in->src[0]->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(scale_in->src[0], scale_out);
}

// D165 G1: GGML_VK_G1_FUSION=0 turns off the G1 fusions (SCALE_SILU, SCALE_SIGMOID, SCALE_HC_POST)
static bool ggml_vk_g1_fusion_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_VK_G1_FUSION");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

// D165 G1: scale -> silu / sigmoid; silu.comp and sigmoid.comp compute the same x*s + b as scale.comp first,
// then their own unchanged expression
static bool ggml_vk_can_fuse_scale_unary(const struct ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_vk_g1_fusion_enabled()) {
        return false;
    }
    const ggml_tensor * scale = cgraph->nodes[node_idx];
    const ggml_tensor * un    = cgraph->nodes[node_idx + 1];
    const ggml_unary_op uop   = ggml_get_unary_op(un);

    return un->src[0] == scale &&
           (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) &&
           scale->src[0]->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && un->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(scale->src[0]) && ggml_is_contiguous(un) &&
           ggml_are_same_shape(scale->src[0], un);
}

// D165 G1: scale -> hc_post (the post weights): the shader multiplies by the same factor, no bias
static bool ggml_vk_can_fuse_scale_hc_post(const struct ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_vk_g1_fusion_enabled()) {
        return false;
    }
    const ggml_tensor * scale   = cgraph->nodes[node_idx];
    const ggml_tensor * hc_post = cgraph->nodes[node_idx + 1];

    return hc_post->src[2] == scale && hc_post->src[0] != scale && hc_post->src[1] != scale &&
           ggml_get_op_params_f32(scale, 1) == 0.0f &&
           scale->src[0]->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(scale->src[0], scale);
}

// D165 G1: GATED_DELTA_NET + the CPY of its final state into the recurrent cache. The kernel writes the state
// straight into the CPY destination, so the CPY dispatch, its read and write of the state and the scratch state
// write go away; the cache gets the same values. Each invocation reads and writes the same state elements, so
// writing over an in-place state source (the same cache rows) is race-free. Fills ctx->gdn_state_cpy for the graph.
// D170 diagnostics: GGML_VK_FUSION_SKIP=NAME[,NAME...] keeps the listed fusions unfused. A name matches every fusion
// whose name starts with it (TOPK_MOE, RMS_NORM_MUL, GDN_STATE_CPY, LI_GATHER, ...), to find one that changes results.
static bool ggml_vk_fusion_skipped(const char * name) {
    static const std::vector<std::string> skip = [] {
        std::vector<std::string> v;
        if (const char * e = getenv("GGML_VK_FUSION_SKIP")) {
            const std::string s(e);
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) {
                    q = s.size();
                }
                if (q > p) {
                    v.push_back(s.substr(p, q - p));
                }
                p = q + 1;
            }
        }
        return v;
    }();
    if (name == nullptr) {
        return false;
    }
    for (const auto & k : skip) {
        if (strncmp(name, k.c_str(), k.size()) == 0) {
            return true;
        }
    }
    return false;
}

static void ggml_vk_find_gdn_state_cpy(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph) {
    ctx->gdn_state_cpy.clear();
    static const bool on = [] {
        const char * v = getenv("GGML_VK_GDN_STATE_FUSE"); // 0 turns off just this fusion
        return v == nullptr || atoi(v) != 0;
    }();
    if (ctx->device->disable_fusion || !ggml_vk_g1_fusion_enabled() || !on) {
        return;
    }

    struct cand { const ggml_tensor * gdn; int i; int cpy; size_t s_off; size_t s_bytes; bool ok; };
    std::vector<cand> cands;

    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->buffer == nullptr || a->buffer != b->buffer) {
            return false;
        }
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };

    // a replay with keep (MTP verify) writes the state after the replay to the same rows, also through binding 11;
    // keep_intermediates writes a snapshot after every token and is not fused
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * gdn = cgraph->nodes[i];
        if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || ggml_vk_gdn_chunked(ctx, gdn) ||
            ggml_get_op_params_i32(gdn, 0) != 0 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        int j = i + 1;
        while (j < cgraph->n_nodes && j <= i + 8 && ggml_vk_is_empty(cgraph->nodes[j])) {
            j++;
        }
        if (j >= cgraph->n_nodes || j > i + 8 || cgraph->nodes[j]->op != GGML_OP_CPY) {
            continue;
        }
        const ggml_tensor * cpy = cgraph->nodes[j];
        const ggml_tensor * src = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];
        const ggml_tensor * v   = gdn->src[2];
        const int64_t S_v = v->ne[0], H = v->ne[1], n_tok = v->ne[2], n_seqs = v->ne[3];
        const size_t  s_off   = (size_t)(S_v * H * n_tok * n_seqs) * sizeof(float);
        const int64_t s_elems = S_v * S_v * H * n_seqs;
        if (src->view_src != gdn || src->view_offs != s_off || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            ggml_nelements(src) != s_elems || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            ggml_nelements(dst) != s_elems || cpy->buffer == nullptr || dst->buffer == nullptr ||
            ggml_backend_buffer_is_host(dst->buffer) || cpy->data != dst->data) {
            continue;
        }
        // no input may overlap the destination, except the state source being exactly the destination rows
        bool ok = true;
        for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
            const ggml_tensor * t = gdn->src[s];
            if (t == nullptr || !overlaps(t, dst)) {
                continue;
            }
            ok = s == 5 && t->data == dst->data && ggml_nbytes(t) == ggml_nbytes(dst) && ggml_is_contiguous(t);
        }
        if (ok) {
            cands.push_back({ gdn, i, j, s_off, (size_t) s_elems * sizeof(float), true });
        }
    }
    if (cands.empty()) {
        return;
    }

    // the state rows of the GDN result must have no reader other than the CPY
    for (int k = cands[0].i + 1; k < cgraph->n_nodes; ++k) {
        ggml_tensor * node = cgraph->nodes[k];
        if (ggml_vk_is_empty(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = node->src[s];
            if (t == nullptr) {
                continue;
            }
            const ggml_tensor * base = t->view_src ? t->view_src : t;
            if (base->op != GGML_OP_GATED_DELTA_NET) {
                continue;
            }
            const size_t off = t->view_src ? t->view_offs : 0;
            for (auto & c : cands) {
                if (c.gdn == base && c.cpy != k && off < c.s_off + c.s_bytes && c.s_off < off + ggml_nbytes(t)) {
                    c.ok = false;
                }
            }
        }
    }

    bool any = false;
    for (const auto & c : cands) {
        any = any || c.ok;
    }
    if (!any) {
        return;
    }
    ctx->gdn_state_cpy.assign(cgraph->n_nodes, -1);
    for (const auto & c : cands) {
        if (c.ok) {
            ctx->gdn_state_cpy[c.i] = c.cpy;
        }
    }
}

// D165 G5: a LIGHTNING_INDEXER whose keys come (through reshapes) from a GET_ROWS of a cache view. Every token the
// qwen4exp indexer gathers all pooled keys of its cache (q8_0 rows to f32, about 4x the bytes) and reads them once.
// The indexer reads the cache rows through the GET_ROWS indices instead and the GET_ROWS is skipped; the keys get
// the same values. Conditions: the GET_ROWS result has no other reader and is no graph output, nothing between the
// two nodes writes its sources, a key row is 128 values of a type the indexer reads, starting on a block, and the
// indexer scores all tokens of its query (no QSA prefill slice, D166). Fills ctx->li_gather for the graph.
static void ggml_vk_find_li_gather(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph) {
    ctx->li_gather.clear();
    static const bool on = [] {
        const char * v = getenv("GGML_VK_LI_GATHER_FUSE"); // 0 turns this fusion off
        return v == nullptr || atoi(v) != 0;
    }();
    if (ctx->device->disable_fusion || !on) {
        return;
    }

    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->buffer == nullptr || a->buffer != b->buffer) {
            return false;
        }
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };

    struct cand { int li; int gi; const ggml_tensor * g; const ggml_tensor * chain[4]; int n_chain; bool ok; };
    std::vector<cand> cands;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * li = cgraph->nodes[i];
        if (li->op != GGML_OP_LIGHTNING_INDEXER) {
            continue;
        }
        const ggml_tensor * k = li->src[1];
        if (k->type != GGML_TYPE_F32 || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1 || li->src[0]->ne[3] != 1) {
            continue;
        }
        // D166: no slice of a chunked QSA prefill (qwen4exp build_attn_qsa_chunked, ubatch > LLAMA_QSA_CHUNK). The
        // indexers of all slices read the same gathered keys, and the scheduler can put them in different graph
        // splits (each slice adds its own input views, so a split reaches its input limit inside the layer). The
        // reader check below sees only this graph: the GET_ROWS was skipped and the slices in the next split read
        // stale keys (Q4 KLD 0.036 instead of 0.019 at ubatch 4096, every one-card serve plan).
        const ggml_tensor * q = li->src[0];
        if (q->view_src != nullptr && ggml_nelements(q) != ggml_nelements(q->view_src)) {
            continue;
        }

        // whole-tensor reshapes and views from k back to the GET_ROWS
        const ggml_tensor * chain[4];
        int n_chain = 0;
        const ggml_tensor * g = k;
        while (g != nullptr && (g->op == GGML_OP_RESHAPE || g->op == GGML_OP_VIEW) && g->view_offs == 0 &&
               ggml_is_contiguous(g) && n_chain < 4) {
            chain[n_chain++] = g;
            g = g->src[0];
        }
        if (g == nullptr || g->op != GGML_OP_GET_ROWS || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) ||
            ggml_nelements(g) != ggml_nelements(k) || (g->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        const ggml_tensor * rows = g->src[0];
        const ggml_tensor * idx  = g->src[1];
        if (idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(idx) || ggml_nelements(idx) != idx->ne[0] ||
            idx->ne[0] != k->ne[2] || g->ne[1] != idx->ne[0] ||
            rows->ne[0] != 128 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            !ggml_vk_lightning_indexer_k_type_supported(rows->type) ||
            ctx->device->pipeline_lightning_indexer_f32[rows->type] == nullptr) {
            continue;
        }
        const ggml_tensor * base = rows->view_src ? rows->view_src : rows;
        const size_t bb  = ggml_type_size(rows->type); // bytes of one block (or one value)
        if (base->buffer == nullptr || ggml_backend_buffer_is_host(base->buffer) ||
            idx->buffer == nullptr || ggml_backend_buffer_is_host(idx->buffer) || rows->nb[0] != bb) {
            continue;
        }
        const size_t off = get_misalign_bytes(ctx, base) + (rows->view_src ? rows->view_offs : 0);
        if (off % bb != 0 || rows->nb[1] % bb != 0 || off + (size_t) rows->nb[1] * rows->ne[1] > UINT32_MAX) {
            continue;
        }

        int gi = -1;
        for (int j = i - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == g) {
                gi = j;
                break;
            }
        }
        if (gi < 0) {
            continue;
        }

        bool ok = true;
        // nothing from the GET_ROWS up to and including the indexer itself writes the rows or the indices. The
        // indexer counts: ggml-alloc frees the indices after their last reader in the graph, which is the GET_ROWS,
        // so the indexer of the last indexer layer of a split can get its output over them, and its workgroups would
        // read indices that others have already overwritten with scores (R172 section 4y found it on ROCm).
        for (int j = gi + 1; j <= i && ok; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (!ggml_vk_is_empty(const_cast<ggml_tensor *>(n)) && (overlaps(n, rows) || overlaps(n, idx))) {
                ok = false;
            }
        }
        if (ok) {
            cand c = { i, gi, g, {}, n_chain, true };
            std::copy(chain, chain + n_chain, c.chain);
            cands.push_back(c);
        }
    }
    if (cands.empty()) {
        return;
    }

    // the GET_ROWS result is read only along the chain to its indexer: one pass over the graph for all candidates
    // (decode is host-bound, a pass per indexer cost more than the fusion saves at short context)
    auto in_chain = [](const cand & c, const ggml_tensor * t) {
        for (int m = 0; m < c.n_chain; ++m) {
            if (c.chain[m] == t) {
                return true;
            }
        }
        return false;
    };
    int j0 = cgraph->n_nodes;
    for (const auto & c : cands) {
        j0 = std::min(j0, c.gi + 1);
    }
    for (int j = j0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = n->src[s];
            if (t == nullptr || (t->op != GGML_OP_GET_ROWS && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW)) {
                continue;
            }
            for (auto & c : cands) {
                if ((t == c.g || in_chain(c, t)) && j != c.li && !in_chain(c, n)) {
                    c.ok = false;
                }
            }
        }
    }

    for (const auto & c : cands) {
        if (!c.ok) {
            continue;
        }
        if (ctx->li_gather.empty()) {
            ctx->li_gather.assign(cgraph->n_nodes, -1);
        }
        ctx->li_gather[c.li] = c.gi;
        ctx->li_gather[c.gi] = -2;
    }
}

static bool ggml_vk_can_fuse_rope_set_rows(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
                                           int node_idx) {
    const ggml_tensor *rope = cgraph->nodes[node_idx + 0];
    const ggml_tensor *view = cgraph->nodes[node_idx + 1];
    const ggml_tensor *set_rows = cgraph->nodes[node_idx + 2];

    // D161: a SET_ROWS with a KV prefetch stage mirror (ggml_vk_set_rows) has to run unfused
    for (const auto & w : ctx->kvpf_writers) {
        if (w.node == set_rows) {
            return false;
        }
    }

    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) ||
        view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/mrope shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE) {
        return false;
    }

    return true;
}

// Check whether the tensors overlap in memory.
// Fusions can potentially overwrite src tensors in ways that are not prevented
// by ggml-alloc. If the fusion src is being applied in a way that's elementwise
// with the destination, then it's OK for them to overlap if they are exactly equal.
static bool ggml_vk_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b, bool elementwise) {
    ggml_backend_vk_buffer_context * a_buf_ctx = (ggml_backend_vk_buffer_context *)a->buffer->context;
    vk_buffer a_buf = a_buf_ctx->dev_buffer;
    ggml_backend_vk_buffer_context * b_buf_ctx = (ggml_backend_vk_buffer_context *)b->buffer->context;
    vk_buffer b_buf = b_buf_ctx->dev_buffer;
    if (a_buf == b_buf) {
        auto a_base = vk_tensor_view_offset(a);
        auto a_size = ggml_vk_device_size(a);
        auto b_base = vk_tensor_view_offset(b);
        auto b_size = ggml_vk_device_size(b);

        if (elementwise && a_base == b_base && a_size == b_size) {
            return false;
        }

        if ((b_base <= a_base && a_base < b_base + b_size) ||
            (a_base <= b_base && b_base < a_base + a_size)) {
            return true;
        }
    }
    return false;
}

// D170: true if the router logits of the fused router at node_idx can be staged in its argsort tensor
// (fused_topk_moe_stage_logits): the same [n_expert, rows] f32/i32 layout, contiguous, on the device, no overlap.
// Not for the late-softmax form, whose argsort reads the logits itself.
// GGML_VK_TOPK_MOE_STAGE=0 drops the fusion on such an overlap, as before.
static bool ggml_vk_topk_moe_can_stage_logits(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx) {
    static const bool enabled = [] { const char * e = getenv("GGML_VK_TOPK_MOE_STAGE"); return e == nullptr || atoi(e) != 0; }();
    if (!enabled) {
        return false;
    }
    int argsort_idx = -1;
    switch (ctx->fused_topk_moe_mode) {
        case TOPK_MOE_EARLY_SOFTMAX_NORM:
        case TOPK_MOE_EARLY_SOFTMAX:     argsort_idx = 2; break;
        case TOPK_MOE_SIGMOID_NORM_BIAS: argsort_idx = 3; break;
        default:                         return false;
    }
    const ggml_tensor * argsort = cgraph->nodes[node_idx + argsort_idx];
    const ggml_tensor * logits  = cgraph->nodes[node_idx]->src[0];
    if (argsort->op != GGML_OP_ARGSORT || argsort->type != GGML_TYPE_I32 || logits->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(argsort) ||
        argsort->ne[0] != logits->ne[0] || ggml_nrows(argsort) != ggml_nrows(logits)) {
        return false;
    }
    if (argsort->buffer == nullptr || logits->buffer == nullptr ||
        ggml_backend_buffer_is_host(argsort->buffer) || ggml_backend_buffer_is_host(logits->buffer)) {
        return false;
    }
    return !ggml_vk_tensors_overlap(logits, argsort, false);
}

static bool ggml_vk_can_fuse_rms_norm_mul_rope(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
                                               int node_idx) {
    GGML_UNUSED(ctx);
    const ggml_tensor *rms = cgraph->nodes[node_idx + 0];
    const ggml_tensor *mul = cgraph->nodes[node_idx + 1];
    const ggml_tensor *rope = cgraph->nodes[node_idx + 2];

    const int mode = ((const int32_t *) rope->op_params)[2];

    // noncontig tensors aren't tested, and don't seem common in practice
    if (!ggml_is_contiguous(rms) ||
        !ggml_is_contiguous(mul) ||
        !ggml_is_contiguous(rope)) {
        return false;
    }

    // only norm/neox are handled in the shader
    if (mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_NORMAL) {
        return false;
    }

    // shared memory size for passing data from mul->rope
    if (mul->ne[0] > 1024) {
        return false;
    }

    // conditions for pipeline creation
    if (sizeof(vk_op_rms_norm_mul_rope_push_constants) > ctx->device->properties.limits.maxPushConstantsSize) {
        return false;
    }

    return true;
}

static uint32_t ggml_vk_fuse_multi_add(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx) {

    const ggml_tensor *first_node = cgraph->nodes[node_idx];
    if (first_node->op != GGML_OP_ADD) {
        return 0;
    }

    if (!ctx->device->multi_add) {
        return 0;
    }

    int32_t num_adds = 1;
    while (node_idx + num_adds < cgraph->n_nodes &&
           cgraph->nodes[node_idx + num_adds]->op == GGML_OP_ADD &&
           num_adds < MAX_FUSED_ADDS) {
        num_adds++;
    }

    // The shader currently requires same shapes (but different strides are allowed),
    // everything f32, and no misalignment
    for (int32_t i = 0; i < num_adds; ++i) {
        const ggml_tensor *next_node = cgraph->nodes[node_idx + i];
        if (!ggml_are_same_shape(first_node, next_node->src[0]) ||
            !ggml_are_same_shape(first_node, next_node->src[1]) ||
            next_node->type != GGML_TYPE_F32 ||
            next_node->src[0]->type != GGML_TYPE_F32 ||
            next_node->src[1]->type != GGML_TYPE_F32 ||
            get_misalign_bytes(ctx, next_node) ||
            get_misalign_bytes(ctx, next_node->src[0]) ||
            get_misalign_bytes(ctx, next_node->src[1])) {
            num_adds = i;
        }
    }

    // Verify we can fuse these
    ggml_op adds[MAX_FUSED_ADDS];
    for (int32_t i = 0; i < num_adds; ++i) {
        adds[i] = GGML_OP_ADD;
    }

    // decrease num_adds if they can't all be fused
    while (num_adds > 1 && !ggml_can_fuse(cgraph, node_idx, adds, num_adds)) {
        num_adds--;
    }

    // a single add is not "fused", so just return zero
    if (num_adds == 1) {
        return 0;
    }
    return num_adds;
}

static int32_t find_first_set(uint32_t x) {
    int32_t ret = 0;
    if (!x) {
        return -1;
    }
    while (!(x & 1)) {
        x >>= 1;
        ret++;
    }
    return ret;
}

// D158: transfer-queue prefetch of host-resident KV for prefill FA (default on, GGML_VK_KV_HOST_PREFETCH=0 disables).
//
// With the KV cache in host memory, a prefill FA call copies the layer's K/V span into VRAM first
// (ggml_vk_flash_attn, kv_host_stage), on the compute queue between two ops. Here that copy runs on the
// transfer (SDMA) queue while the layers before the attention layer compute:
//   - graph start: signal the compute queue (earlier writes to the host KV are done), copy the first span;
//   - before the first SET_ROWS into a staged span (the FA if there is none): end the batch; the next batch
//     waits for that layer's copy;
//   - such SET_ROWS also writes the new rows into the stage (the copy may have read the host rows before
//     they were written);
//   - after the FA: end the batch, signal that the stage is free, copy the next layer's span.
// One stage (K + V) per backend, about the size of the synchronous staging scratch.
static bool ggml_vk_kv_prefetch_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_VK_KV_HOST_PREFETCH");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static void ggml_vk_kv_prefetch_init_semaphores(ggml_backend_vk_context * ctx) {
    if (ctx->kvpf_copy_sem.s) {
        return;
    }
    vk::SemaphoreTypeCreateInfo tci{ vk::SemaphoreType::eTimeline, 0 };
    vk::SemaphoreCreateInfo ci{};
    ci.setPNext(&tci);
    ctx->kvpf_copy_sem = { ctx->device->device.createSemaphore(ci), 0 };
    ctx->kvpf_done_sem = { ctx->device->device.createSemaphore(ci), 0 };
}

// Host wait until every submitted copy and every submitted stage reader has finished.
static void ggml_vk_kv_prefetch_wait_idle(ggml_backend_vk_context * ctx) {
    if (!ctx->kvpf_copy_sem.s) {
        return;
    }
    const vk::Semaphore sems[2] = { ctx->kvpf_copy_sem.s, ctx->kvpf_done_sem.s };
    const uint64_t vals[2] = { ctx->kvpf_copy_sem.value, ctx->kvpf_done_sem.value };
    vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 2, sems, vals };
    VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "kv_prefetch wait_idle");
}

// Submit the open compute batch (if any) so that work recorded so far is ordered before what follows.
static void ggml_vk_kv_prefetch_flush(ggml_backend_vk_context * ctx) {
    if (ctx->compute_ctx.expired()) {
        return;
    }
    vk_context c = ctx->compute_ctx.lock();
    ggml_vk_ctx_end(c);
    for (auto & cpy : c->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
    for (auto & mset : c->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }
    // out_memcpys are device -> host reads that ggml_vk_synchronize copies only after the fence; a batch
    // flushed here is submitted without a host wait, so it must not carry any (see the get_tensor paths).
    if (!c->out_memcpys.empty()) {
        GGML_ABORT("%s: %zu device -> host copies pending in a flushed batch", __func__, c->out_memcpys.size());
    }
    c->in_memcpys.clear();
    c->memsets.clear();
    ggml_vk_submit(c, {});
    ctx->submit_pending = true;
    ctx->compute_ctx.reset();
}

// Signal kvpf_done_sem once everything submitted to the compute queue so far has finished.
static uint64_t ggml_vk_kv_prefetch_signal_compute(ggml_backend_vk_context * ctx) {
    const uint64_t value = ++ctx->kvpf_done_sem.value;
    vk::TimelineSemaphoreSubmitInfo tl_info{ 0, nullptr, 1, &value };
    vk::SubmitInfo si{ 0, nullptr, nullptr, 0, nullptr, 1, &ctx->kvpf_done_sem.s };
    si.setPNext(&tl_info);
    {
        std::lock_guard<std::mutex> guard(queue_mutex);
        ctx->device->compute_queue.queue.submit({ si }, {});
    }
    ctx->submit_pending = true;
    return value;
}

// Copy layer li's K/V spans into the stage on the transfer queue after kvpf_done_sem reaches wait_done.
static void ggml_vk_kv_prefetch_issue(ggml_backend_vk_context * ctx, size_t li, uint64_t wait_done) {
    vk_kv_prefetch_layer & l = ctx->kvpf_layers[li];
    vk_context t = ggml_vk_create_context(ctx, ctx->transfer_cmd_pool);
    ggml_vk_ctx_begin(ctx->device, t);
    ggml_vk_buffer_copy_async(t, ctx->kvpf_stage_k, 0, l.k_host, l.k_off, l.k_size);
    ggml_vk_buffer_copy_async(t, ctx->kvpf_stage_v, 0, l.v_host, l.v_off, l.v_size);
    ggml_vk_ctx_end(t);
    vk_submission & s = t->seqs.back().back();
    s.wait_semaphores.push_back({ ctx->kvpf_done_sem.s, wait_done });
    l.copy_value = ++ctx->kvpf_copy_sem.value;
    s.signal_semaphores.push_back({ ctx->kvpf_copy_sem.s, l.copy_value });
    ggml_vk_submit(t, {});
}

// Before the first node of layer li that needs the stage: new batch that waits for the copy.
static void ggml_vk_kv_prefetch_begin_layer(ggml_backend_vk_context * ctx, int li) {
    const vk_kv_prefetch_layer & l = ctx->kvpf_layers[li];
    GGML_ASSERT(l.copy_value != 0);
    ggml_vk_kv_prefetch_flush(ctx);
    vk_context c = ggml_vk_get_compute_ctx(ctx);
    c->s->wait_semaphores.push_back({ ctx->kvpf_copy_sem.s, l.copy_value });
}

// After layer li's FA: stage free once the batch finishes, then copy the next layer's span.
static void ggml_vk_kv_prefetch_end_layer(ggml_backend_vk_context * ctx, int li) {
    ggml_vk_kv_prefetch_flush(ctx);
    const uint64_t done = ggml_vk_kv_prefetch_signal_compute(ctx);
    if ((size_t) li + 1 < ctx->kvpf_layers.size()) {
        ggml_vk_kv_prefetch_issue(ctx, li + 1, done);
    }
}

// Find the prefill FA nodes reading host-resident K/V, the SET_ROWS nodes writing into those spans, size the
// stage and start the first copy. Layers that do not fit the pattern keep the synchronous staging.
static void ggml_vk_kv_prefetch_plan(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph) {
    ctx->kvpf_active = false;
    ctx->kvpf_layers.clear();
    ctx->kvpf_writers.clear();
#if defined(GGML_VULKAN_CHECK_RESULTS)
    return;
#endif
    if (!ggml_vk_kv_prefetch_enabled() || !ctx->device->async_use_transfer_queue || ctx->device->uma ||
        vk_perf_logger_enabled || ggml_vk_kv_host_stage_min() <= 0) {
        return;
    }

    const size_t align = ctx->device->properties.limits.minStorageBufferOffsetAlignment;
    const auto is_host = [](const ggml_tensor * t) {
        return t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
    };
    // binding of a host-resident tensor as ggml_vk_tensor_subbuffer(ctx, t, true) computes it
    const auto host_binding = [&](const ggml_tensor * t, vk_subbuffer & sb, size_t & misalign) {
        size_t off = 0;
        sb = {};
        ggml_vk_host_get(ctx->device, t->data, sb.buffer, off);
        misalign = off & (align - 1);
        sb.offset = off - misalign;
        sb.size = ggml_vk_device_size(t) + misalign;
        return sb.buffer != nullptr;
    };
    const auto overlaps = [](const vk_subbuffer & a, const vk_subbuffer & b) {
        return a.buffer == b.buffer && a.offset < b.offset + b.size && b.offset < a.offset + a.size;
    };

    std::vector<vk_kv_prefetch_layer> layers;
    std::vector<vk_kv_prefetch_writer> writers;
    size_t need_k = 0;
    size_t need_v = 0;
    int prev_fa = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * fa = cgraph->nodes[i];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || (fa->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(fa) ||
            fa->buffer == nullptr) {
            continue;
        }
        const ggml_tensor * q = fa->src[0];
        const ggml_tensor * k = fa->src[1];
        const ggml_tensor * v = fa->src[2];
        if (q->ne[1] < ggml_vk_kv_host_stage_min() || fa->src[5] != nullptr || !is_host(k) || !is_host(v)) {
            continue;
        }
        vk_subbuffer ks, vs;
        size_t k_mis = 0, v_mis = 0;
        if (!host_binding(k, ks, k_mis) || !host_binding(v, vs, v_mis) || k_mis != 0 || v_mis != 0) {
            continue;
        }

        vk_kv_prefetch_layer l;
        l.fa = fa;
        l.fa_idx = i;
        l.wait_idx = i;
        l.k_host = ks.buffer;
        l.k_off = ks.offset;
        l.k_size = ks.size;
        l.v_host = vs.buffer;
        l.v_off = vs.offset;
        l.v_size = vs.size;

        bool ok = true;
        std::vector<vk_kv_prefetch_writer> lw;
        for (int j = 0; j < i && ok; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op != GGML_OP_SET_ROWS || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !is_host(n)) {
                continue;
            }
            vk_subbuffer ds;
            size_t d_mis = 0;
            if (!host_binding(n, ds, d_mis)) {
                continue;
            }
            for (int s = 0; s < 2; s++) {
                const vk_subbuffer & span = s ? vs : ks;
                if (!overlaps(ds, span)) {
                    continue;
                }
                // The mirror write has to run in this layer's batch (after the previous FA) and land inside the
                // stage. f32/f16 writers stay unfused (ggml_vk_can_fuse_rope_set_rows), the fused shader has no mirror.
                if (j <= prev_fa || ds.offset < span.offset) {
                    ok = false;
                    break;
                }
                vk_kv_prefetch_writer w;
                w.node = n;
                w.layer = (int) layers.size();
                w.is_v = s == 1;
                w.stage_offset = ds.offset - span.offset;
                lw.push_back(w);
                l.wait_idx = std::min(l.wait_idx, j);
            }
        }
        if (!ok) {
            continue;
        }
        need_k = std::max(need_k, l.k_size);
        need_v = std::max(need_v, l.v_size);
        writers.insert(writers.end(), lw.begin(), lw.end());
        layers.push_back(l);
        prev_fa = i;
    }
    if (layers.empty()) {
        return;
    }

    ggml_vk_kv_prefetch_init_semaphores(ctx);

    // Grow the stage in 16 MiB steps so a long prefill reallocates only every few ubatches; reallocating
    // waits until no copy and no FA uses the old stage.
    const size_t step = 16u << 20;
    const auto ensure = [&](vk_buffer & stage, size_t need) {
        if (stage && stage->size >= need) {
            return true;
        }
        ggml_vk_kv_prefetch_wait_idle(ctx);
        ggml_vk_destroy_buffer(stage);
        try {
            stage = ggml_vk_create_buffer_device_tagged("kv_prefetch_stage", ctx->device, CEIL_DIV(need, step) * step);
        } catch (const vk::SystemError &) {
            stage = nullptr;
            return false;
        }
        return true;
    };
    if (!ensure(ctx->kvpf_stage_k, need_k) || !ensure(ctx->kvpf_stage_v, need_v)) {
        GGML_LOG_WARN("ggml_vulkan: %s: KV prefetch stage allocation failed, using synchronous staging\n", ctx->name.c_str());
        return;
    }

    if (!ctx->kvpf_logged) {
        ctx->kvpf_logged = true;
        GGML_LOG_INFO("ggml_vulkan: %s: KV prefetch on the transfer queue (%zu layers, %zu SET_ROWS mirrors, stage %zu + %zu MiB)\n",
                      ctx->name.c_str(), layers.size(), writers.size(),
                      (size_t) (ctx->kvpf_stage_k->size >> 20), (size_t) (ctx->kvpf_stage_v->size >> 20));
    }

    ctx->kvpf_wait_layer.assign(cgraph->n_nodes, -1);
    ctx->kvpf_fa_layer.assign(cgraph->n_nodes, -1);
    for (size_t li = 0; li < layers.size(); li++) {
        ctx->kvpf_wait_layer[layers[li].wait_idx] = (int) li;
        ctx->kvpf_fa_layer[layers[li].fa_idx] = (int) li;
    }
    ctx->kvpf_layers = std::move(layers);
    ctx->kvpf_writers = std::move(writers);
    ctx->kvpf_active = true;

    // The first copy waits for everything already submitted (writes of earlier ubatches into the host KV,
    // stage readers of the previous graph). An open batch holds no such work.
    const uint64_t done = ggml_vk_kv_prefetch_signal_compute(ctx);
    ggml_vk_kv_prefetch_issue(ctx, 0, done);
}

// D159: MoE expert tensors in host-direct memory (LLAMA_VK_EXPERTS_HOST).
// - expert_groups: per ids tensor the host weight tensors it routes (gate, up, down), built once per graph so
//   the decode cache does not scan the graph on every MUL_MAT_ID;
// - prefill (MUL_MAT_ID with more than 8 tokens): every host tensor is copied into a ring of
//   GGML_VK_EXPERT_PREFETCH_DEPTH VRAM slots (default 3) on the transfer queue, up to depth tensors ahead of
//   the matmul reading it; GGML_VK_EXPERT_PREFETCH=0 copies synchronously before each matmul instead.
static int ggml_vk_expert_prefetch_depth() {
    static const int v = [] {
        const char * on = getenv("GGML_VK_EXPERT_PREFETCH");
        if (on != nullptr && atoi(on) == 0) {
            return 0;
        }
        return (int) ggml_vk_disk_env_clamp("GGML_VK_EXPERT_PREFETCH_DEPTH", 3, 1, 8);
    }();
    return v;
}

static bool ggml_vk_expert_prefetch_next_enabled() {
    static const bool v = [] {
        // measured neutral/negative with layer split (D159): opt-in
        const char * env = getenv("GGML_VK_EXPERT_PREFETCH_NEXT");
        return env != nullptr && atoi(env) != 0;
    }();
    return v;
}

// Copy host[off, off + size) into ring slot `slot` after compute reached wait_done and the slot's previous copy finished.
static uint64_t ggml_vk_expert_copy_to_slot(ggml_backend_vk_context * ctx, int slot, vk_buffer host, size_t off, size_t size,
                                            uint64_t wait_done, bool spec, vk::Semaphore disk_sem = {}, uint64_t disk_value = 0) {
    vk_command_pool * pool = &ctx->transfer_cmd_pool;
    int p = 0;
    if (spec) {
        if (!ctx->expf_spec_pool_init) {
            ctx->expf_spec_pool[0].init(ctx->device, &ctx->device->transfer_queue);
            ctx->expf_spec_pool[1].init(ctx->device, &ctx->device->transfer_queue);
            ctx->expf_spec_pool_init = true;
        }
        p = (int) (ctx->expf_graph_count & 1);
        pool = &ctx->expf_spec_pool[p];
        if (ctx->expf_spec_pool_seq[p] != ctx->expf_graph_count) {
            // the pool's copies are from two graphs back and were consumed by the previous graph
            if (ctx->expf_spec_pool_last[p] != 0) {
                vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 1, &ctx->expf_copy_sem.s, &ctx->expf_spec_pool_last[p] };
                VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "expert_prefetch spec pool");
            }
            ggml_vk_command_pool_cleanup(ctx->device, *pool);
            ctx->expf_spec_pool_seq[p] = ctx->expf_graph_count;
        }
    }
    if (ctx->expf_slot_last.size() <= (size_t) slot) {
        ctx->expf_slot_last.resize(slot + 1, 0);
    }
    vk_context t = ggml_vk_create_context(ctx, *pool);
    ggml_vk_ctx_begin(ctx->device, t);
    ggml_vk_buffer_copy_async(t, ctx->expf_ring[slot], 0, host, off, size);
    ggml_vk_ctx_end(t);
    vk_submission & s = t->seqs.back().back();
    s.wait_semaphores.push_back({ ctx->kvpf_done_sem.s, wait_done });
    if (ctx->expf_slot_last[slot] != 0) {
        s.wait_semaphores.push_back({ ctx->expf_copy_sem.s, ctx->expf_slot_last[slot] });
    }
    if (disk_sem) {
        // D159 disk tier: the host thread has read the tensor into the pinned slot
        s.wait_semaphores.push_back({ disk_sem, disk_value });
    }
    const uint64_t v = ++ctx->expf_copy_sem.value;
    s.signal_semaphores.push_back({ ctx->expf_copy_sem.s, v });
    ggml_vk_submit(t, {});
    ctx->expf_slot_last[slot] = v;
    if (spec) {
        ctx->expf_spec_pool_last[p] = v;
    } else {
        ctx->expf_sync_value = v;
    }
    return v;
}

static void ggml_vk_expert_prefetch_issue(ggml_backend_vk_context * ctx, size_t j, uint64_t wait_done) {
    auto & it = ctx->expf_items[j];
    if (it.file != nullptr) {
        // D159 disk tier: the host thread reads the tensor into the next pinned slot once the copy that read the
        // slot last has finished; the copy into the VRAM ring waits for the read
        vk_disk_io * io = ctx->disk_io.get();
        const int p = io->pin_next;
        io->pin_next = (p + 1) % (int) io->pin.size();
        vk_disk_job job;
        job.kind = 1;
        job.f[0] = it.file;
        job.off[0] = it.file_off;
        job.size = it.size;
        job.dst[0] = (uint8_t *) io->pin[p]->ptr;
        const size_t skip = ggml_vk_disk_prefill_skip(it.file, it.file_off, it.size);
        job.skip_aligned = skip != SIZE_MAX;
        job.skip = job.skip_aligned ? skip : 0;
        if (!it.gather.empty()) {
            // read the runs of experts that are not in the decode cache
            const uint32_t n_exp = (uint32_t) it.w->ne[2];
            std::vector<char> cached(n_exp, 0);
            for (const auto & g : it.gather) {
                cached[g.first] = 1;
            }
            job.partial = true;
            job.peb = it.eb;
            for (uint32_t e = 0; e < n_exp;) {
                if (cached[e]) {
                    e++;
                    continue;
                }
                uint32_t e1 = e;
                while (e1 < n_exp && !cached[e1]) {
                    e1++;
                }
                job.runs.emplace_back(e, e1 - e);
                e = e1;
            }
        }
        job.wait_copy = io->pin_last[p];
        job.signal = ++io->sem_value;
        job.keep = io->pin[p];
        const size_t job_skip = job.skip;
        ggml_vk_disk_push(io, std::move(job));
        const size_t src_off = job_skip;
        it.copy_value = ggml_vk_expert_copy_to_slot(ctx, it.slot, io->pin[p], src_off, it.size, wait_done, false, io->sem, io->sem_value);
        io->pin_last[p] = it.copy_value;
        return;
    }
    it.copy_value = ggml_vk_expert_copy_to_slot(ctx, it.slot, it.host, it.off, it.size, wait_done, false);
}

static void ggml_vk_expert_prefetch_begin(ggml_backend_vk_context * ctx, int j) {
    const auto & it = ctx->expf_items[j];
    GGML_ASSERT(it.copy_value != 0);
    ggml_vk_kv_prefetch_flush(ctx);
    vk_context c = ggml_vk_get_compute_ctx(ctx);
    c->s->wait_semaphores.push_back({ ctx->expf_copy_sem.s, it.copy_value });
}

static void ggml_vk_expert_prefetch_end(ggml_backend_vk_context * ctx, int j) {
    ggml_vk_kv_prefetch_flush(ctx);
    const uint64_t done = ggml_vk_kv_prefetch_signal_compute(ctx);
    const size_t depth = (size_t) ggml_vk_expert_prefetch_depth();
    const size_t n = ctx->expf_items.size();
    const size_t next = (size_t) j + depth;
    if (next < n) {
        ggml_vk_expert_prefetch_issue(ctx, next, done);
    } else if (ggml_vk_expert_prefetch_next_enabled() && n >= depth && next - n < n && ctx->expf_items[next - n].file == nullptr) {
        // the freed slot takes item (next - n) of the next graph, assumed to be this graph again
        const auto & src = ctx->expf_items[next - n];
        ggml_backend_vk_context::expert_pf_spec sp;
        sp.host = src.host;
        sp.off = src.off;
        sp.size = src.size;
        sp.slot = ctx->expf_items[j].slot;
        sp.copy_value = ggml_vk_expert_copy_to_slot(ctx, sp.slot, sp.host, sp.off, sp.size, done, true);
        ctx->expf_spec.push_back(sp);
    }
}

static void ggml_vk_expert_plan(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph) {
    ctx->expf_active = false;
    ctx->expf_off_reason.clear();
    ctx->expf_items.clear();
    ctx->expert_groups.clear();
    ctx->expf_graph_count++;
    // copies issued for this graph by the previous one; matched against the plan below
    std::vector<ggml_backend_vk_context::expert_pf_spec> spec = std::move(ctx->expf_spec);
    ctx->expf_spec.clear();
    if (ctx->device->uma) {
        ctx->expf_off_reason = "unified memory";
        return;
    }
    const auto is_host = [](const ggml_tensor * t) {
        return ggml_vk_tensor_off_vram(t);
    };

    std::vector<ggml_backend_vk_context::expert_pf_item> items;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !is_host(n->src[0])) {
            continue;
        }
        auto & g = ctx->expert_groups[n->src[2]];
        bool dup = false;
        for (int k = 0; k < g.nt; k++) {
            dup = dup || g.w[k] == n->src[0];
        }
        if (!dup && g.nt < 3) {
            g.w[g.nt++] = n->src[0];
        }
        // mat-vec calls use the decode cache for up to GGML_VK_EXPERT_IDS_MAX ids; beyond that a host-tier
        // tensor has no other source than the ring either (otherwise host_prepare copies the tensor synchronously)
        if (ggml_vk_mat_vec_id_supported(n) && n->src[2]->ne[0] * n->src[2]->ne[1] <= GGML_VK_EXPERT_IDS_MAX) {
            continue;
        }
        bool found = false;
        for (auto & it : items) {
            if (it.w == n->src[0]) {
                it.last = i;
                found = true;
            }
        }
        if (!found) {
            ggml_backend_vk_context::expert_pf_item it;
            it.w = n->src[0];
            it.first = it.last = i;
            items.push_back(it);
        }
    }

#if defined(GGML_VULKAN_CHECK_RESULTS)
    ctx->expf_off_reason = "GGML_VULKAN_CHECK_RESULTS";
    return;
#endif
    const int depth = ggml_vk_expert_prefetch_depth();
    if (items.empty()) {
        ctx->expf_off_reason = "the graph has no routed experts to prefetch";
        return;
    }
    if (depth == 0) {
        ctx->expf_off_reason = "GGML_VK_EXPERT_PREFETCH=0";
        return;
    }
    if (!ctx->device->async_use_transfer_queue) {
        ctx->expf_off_reason = "the device has no separate transfer queue";
        return;
    }
    if (vk_perf_logger_enabled) {
        ctx->expf_off_reason = "GGML_VK_PERF_LOGGER";
        return;
    }
    // items must not overlap: item j + depth reuses the slot of item j after j's last reader
    size_t need = 0;
    size_t need_disk = 0;
    for (size_t j = 0; j < items.size(); j++) {
        auto & it = items[j];
        if (j > 0 && it.first <= items[j - 1].last) {
            ctx->expf_off_reason = "expert tensors of the graph overlap, the ring slots would alias";
            return;
        }
        if (ggml_vk_tensor_is_disk(it.w)) {
            // D159 disk tier: read from the file into a pinned slot by the host thread
            if (!ggml_vk_disk_lookup(it.w, it.file, it.file_off)) {
                GGML_ABORT("ggml_vulkan: disk tier: no file registered for %s", it.w->name);
            }
            // D160: the source holds the device block layout (padded Q3_K/Q6_K copy, see llama-model-loader)
            it.size = ggml_vk_device_size(it.w);
            need_disk = std::max(need_disk, it.size);
        } else {
            const vk_subbuffer sb = ggml_vk_tensor_subbuffer(ctx, it.w);
            it.host = sb.buffer;
            it.off = sb.offset;
            it.size = sb.size;
        }
        need = std::max(need, it.size);
    }

    ggml_vk_kv_prefetch_init_semaphores(ctx);
    if (!ctx->expf_copy_sem.s) {
        vk::SemaphoreTypeCreateInfo tci{ vk::SemaphoreType::eTimeline, 0 };
        vk::SemaphoreCreateInfo ci{};
        ci.setPNext(&tci);
        ctx->expf_copy_sem = { ctx->device->device.createSemaphore(ci), 0 };
    }

    const size_t n_slots = std::min((size_t) depth, items.size());
    bool realloc = ctx->expf_ring.size() < n_slots;
    for (const auto & b : ctx->expf_ring) {
        realloc = realloc || b->size < need;
    }
    if (realloc) {
        // wait until no copy and no reader uses the old slots
        const vk::Semaphore sems[2] = { ctx->expf_copy_sem.s, ctx->kvpf_done_sem.s };
        const uint64_t vals[2] = { ctx->expf_copy_sem.value, ctx->kvpf_done_sem.value };
        vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 2, sems, vals };
        VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "expert_prefetch realloc");
        ctx->expf_ring.clear();
        try {
            // only the slots the plan uses (n_slots <= depth; slots are taken modulo depth, and a wrap past
            // n_slots only happens through a matched speculative copy, which needs a full-depth ring)
            for (size_t s = 0; s < n_slots; s++) {
                ctx->expf_ring.push_back(ggml_vk_create_buffer_device(ctx->device, ggml_vk_align_size(need, 16u << 20)));
            }
        } catch (const vk::SystemError &) {
            ctx->expf_ring.clear();
            ctx->expf_off_reason = "the VRAM ring allocation failed";
            GGML_LOG_WARN("ggml_vulkan: %s: expert prefetch ring allocation failed, copying synchronously\n", ctx->name.c_str());
            return;
        }
        GGML_LOG_INFO("ggml_vulkan: %s: expert prefetch on the transfer queue: %d x %.1f MiB ring, %zu tensors per graph\n",
                      ctx->name.c_str(), depth, (double) ctx->expf_ring[0]->size / (1024.0 * 1024.0), items.size());
    }
    if (need_disk > 0) {
        // D159 disk tier: pinned ring the host thread reads whole tensors into (GGML_VK_EXPERTS_DISK_RING slots, default 2)
        vk_disk_io * io = ggml_vk_disk_io_get(ctx);
        io->copy_sem = ctx->expf_copy_sem.s;
        static const int n_pin = (int) ggml_vk_disk_env_clamp("GGML_VK_EXPERTS_DISK_RING", 2, 1, 8);
        bool grow = io->pin.size() < (size_t) n_pin;
        for (const auto & b : io->pin) {
            grow = grow || b->size < need_disk;
        }
        if (grow) {
            // the thread and the copies must be done with the old slots
            const uint64_t v = ctx->expf_copy_sem.value;
            vk::SemaphoreWaitInfo swi{ vk::SemaphoreWaitFlags{}, 1, &ctx->expf_copy_sem.s, &v };
            VK_CHECK(ctx->device->device.waitSemaphores(swi, UINT64_MAX), "disk tier pinned ring realloc");
            io->pin.clear();
            for (int p = 0; p < n_pin; p++) {
                // + 8 KiB: an aligned unbuffered read window starts up to 4 KiB before the tensor
                io->pin.push_back(ggml_vk_create_buffer_check(ctx->device, ggml_vk_align_size(need_disk + 8192, 16u << 20),
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent));
            }
            io->pin_last.assign(n_pin, 0);
            io->pin_next = 0;
            GGML_LOG_INFO("ggml_vulkan: %s: disk tier prefill: %d x %.1f MiB pinned ring\n", ctx->name.c_str(), n_pin,
                          (double) io->pin[0]->size / (1024.0 * 1024.0));
        }
        // Partial reads (GGML_VK_EXPERTS_DISK_PARTIAL, default on): the experts already in a layer's decode cache
        // are copied VRAM -> ring, only the others come from the file. The host reads the cache maps once per
        // graph; a tensor's cache slots change only at its own warm-up, which runs after its gather.
        static const bool partial = [] {
            const char * env = getenv("GGML_VK_EXPERTS_DISK_PARTIAL");
            return env == nullptr || atoi(env) != 0;
        }();
        if (partial && !ctx->expert_caches.empty()) {
            bool synced = false;
            std::map<const void *, std::vector<int32_t>> maps; // by cache (first tensor data)
            for (auto & it : items) {
                if (it.file == nullptr) {
                    continue;
                }
                const vk_expert_cache * c = nullptr;
                int k = -1;
                for (const auto & cc : ctx->expert_caches) {
                    for (int t = 0; t < cc.nt; t++) {
                        if (cc.data[t] == it.w->data) {
                            c = &cc;
                            k = t;
                        }
                    }
                }
                const size_t eb = (size_t) it.w->nb[2] / ggml_type_size(it.w->type) * ggml_vk_device_type_size(it.w->type);
                if (c == nullptr || c->expert_bytes[k] != eb || (ggml_vk_disk_unbuffered() && eb % 4096 != 0) ||
                    (size_t) c->n_exp * eb != it.size) {
                    continue;
                }
                auto mit = maps.find(c->data[0]);
                if (mit == maps.end()) {
                    if (!synced) {
                        // the previous graph's decode steps and warm-ups must have finished
                        ggml_vk_synchronize(ctx);
                        synced = true;
                    }
                    std::vector<int32_t> m(c->n_exp);
                    vk_buffer meta = c->meta;
                    ggml_vk_buffer_read(meta, ((size_t) c->parity * c->half() + c->map_off()) * sizeof(int32_t), m.data(),
                                        m.size() * sizeof(int32_t));
                    mit = maps.emplace(c->data[0], std::move(m)).first;
                }
                for (uint32_t e = 0; e < c->n_exp; e++) {
                    const int32_t s = mit->second[e];
                    if (s >= 0 && (uint32_t) s < c->slots) {
                        it.gather.emplace_back(e, (uint32_t) s);
                    }
                }
                it.gather_src = c->w[k];
                it.eb = eb;
            }
        }
    }

    // reuse the copies the previous graph started if they are this graph's first tensors
    size_t n_ready = 0;
    bool match = !realloc && !spec.empty() && spec.size() <= items.size();
    for (size_t k = 0; match && k < spec.size(); k++) {
        match = items[k].file == nullptr && spec[k].host == items[k].host && spec[k].off == items[k].off && spec[k].size == items[k].size;
    }
    ctx->expf_base = match ? ctx->expf_base_next : 0;
    for (size_t j = 0; j < items.size(); j++) {
        items[j].slot = (int) ((ctx->expf_base + j) % (size_t) depth);
    }
    if (match) {
        for (size_t k = 0; k < spec.size(); k++) {
            GGML_ASSERT(spec[k].slot == items[k].slot);
            items[k].copy_value = spec[k].copy_value;
        }
        n_ready = spec.size();
    }
    ctx->expf_base_next = (int) ((ctx->expf_base + items.size()) % (size_t) depth);

    ctx->expf_begin.assign(cgraph->n_nodes, -1);
    ctx->expf_end.assign(cgraph->n_nodes, -1);
    for (size_t j = 0; j < items.size(); j++) {
        ctx->expf_begin[items[j].first] = (int) j;
        ctx->expf_end[items[j].last] = (int) j;
    }
    ctx->expf_items = std::move(items);
    ctx->expf_active = true;

    // the slots may still be read by the previous graph: wait for everything submitted so far
    const uint64_t done = ggml_vk_kv_prefetch_signal_compute(ctx);
    for (size_t j = n_ready; j < n_slots; j++) {
        ggml_vk_expert_prefetch_issue(ctx, j, done);
    }
}

// D165 H4: command buffer replay (port of upstream #34011; on by default, GGML_VK_GRAPH_REPLAY=0 turns it off). The
// first computation of a graph is recorded normally, the second one is captured into reusable command buffers, later
// computations replay them while the graph's nodes stay the same. Commands and their order are the captured ones, so
// results are bit-identical. Off wherever the recording reads host state that changes between tokens: perf logger,
// timeline trace, decode KV block caches, expert caches and prefetch, the disk tier.
static bool ggml_vk_graph_reuse_enabled(ggml_backend_vk_context * ctx) {
#ifdef GGML_VULKAN_CHECK_RESULTS
    GGML_UNUSED(ctx);
    return false;
#else
    static const bool enabled = [] {
        const char * v = getenv("GGML_VK_GRAPH_REPLAY");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled && !vk_perf_logger_enabled && !ggml_vk_tl_enabled(ctx) && ctx->kv_pool_caches.empty() &&
           ctx->expert_caches.empty() && !ctx->disk_io;
#endif
}

// Graphs above this many FLOPs (prefill ubatches) are GPU bound: recording hides behind execution, and a rebuilt
// prefill graph would only be compared node by node for nothing. GGML_VK_GRAPH_REPLAY_MAX_GFLOP changes the limit
// (0: none, used to test replay on large graphs).
static uint64_t ggml_vk_graph_replay_max_flops() {
    static const uint64_t max_flops = [] {
        const char * v = getenv("GGML_VK_GRAPH_REPLAY_MAX_GFLOP");
        return (uint64_t) ((v ? atof(v) : 100.0) * 1e9);
    }();
    return max_flops;
}

// Graphs below this many nodes are recorded, never captured. The MTP draft splits a token into graphs of 1-3 nodes per
// device whose widths alternate (1 row, then the 2-4 rows of the catch-up) under one cache key, so every capture was
// replayed once and dropped; a capture costs its own command and descriptor pools plus a separate submit, recording a
// few nodes costs almost nothing (Qwen3.8 MTP n3, 2 cards: 48 tok/s with these captures, 56 without).
// GGML_VK_GRAPH_REPLAY_MIN_NODES changes the limit (0: capture every graph).
static int ggml_vk_graph_replay_min_nodes() {
    static const int min_nodes = [] {
        const char * v = getenv("GGML_VK_GRAPH_REPLAY_MIN_NODES");
        return v ? std::max(0, atoi(v)) : 32;
    }();
    return min_nodes;
}

// Limits the cache when graphs keep appearing at new addresses; it must hold all graphs of one token.
static constexpr size_t VK_MAX_CACHED_GRAPHS = 256;

static vk_cached_graph * ggml_vk_graph_get(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph) {
    const std::pair<const void *, int> key((const void *) cgraph->nodes[0], cgraph->n_nodes);
    auto it = ctx->vk_graphs.find(key);
    if (it == ctx->vk_graphs.end()) {
        if (ctx->vk_graphs.size() >= VK_MAX_CACHED_GRAPHS) {
            auto lru = std::min_element(ctx->vk_graphs.begin(), ctx->vk_graphs.end(), [](const auto & a, const auto & b) {
                return a.second->last_use < b.second->last_use;
            });
            ggml_vk_graph_retire(ctx, lru->second.get());
            ctx->vk_graphs.erase(lru);
        }
        it = ctx->vk_graphs.emplace(key, std::make_unique<vk_cached_graph>()).first;
    }
    it->second->last_use = ++ctx->vk_graph_lookup_count;
    return it->second.get();
}

static bool ggml_vk_graph_update_required(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, vk_cached_graph * graph) {
    const bool fusion_changed = graph->disable_fusion != ctx->device->disable_fusion;
    graph->disable_fusion = ctx->device->disable_fusion;

    // an unchanged uid means the scheduler did not rebuild the graph (node_props are empty for a too large graph)
    if (!fusion_changed && cgraph->uid != 0 && cgraph->uid == graph->uid) {
        GGML_ASSERT(graph->node_props.empty() || (int) graph->node_props.size() == cgraph->n_nodes);
        return false;
    }
    graph->uid = cgraph->uid;

    // a graph above the FLOPs limit is never captured: count it as changed without comparing the nodes
    graph->flops = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        graph->flops += ggml_vk_get_node_flops(cgraph->nodes[i]);
    }
    const uint64_t max_flops = ggml_vk_graph_replay_max_flops();
    if (max_flops > 0 && graph->flops > max_flops) {
        graph->node_props.clear();
        return true;
    }

    // a new uid can still be the same graph (llama.cpp rebuilt it): compare the nodes
    ctx->replay_stats[5]++;
    bool changed = fusion_changed;
    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        changed = true;
        graph->node_props.resize(cgraph->n_nodes);
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        // the whole struct is compared with memcmp, so clear the padding too
        vk_graph_node_properties prop;
        memset(&prop, 0, sizeof(prop));
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));
        // ggml_tensor has padding after type, and tensor creation can leave garbage there
        memset((char *) &prop.node + sizeof(prop.node.type), 0, offsetof(ggml_tensor, buffer) - sizeof(prop.node.type));
        prop.use_count = ggml_node_get_use_count(cgraph, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = cgraph->nodes[i]->src[j];
            if (s) {
                prop.src_data_ptrs[j] = s->data;
                prop.src_buffers[j] = s->buffer;
                memcpy(prop.src_ne[j], s->ne, sizeof(prop.src_ne[j]));
                memcpy(prop.src_nb[j], s->nb, sizeof(prop.src_nb[j]));
                prop.src_types[j] = s->type;
                prop.src_ops[j] = s->op;
            }
        }
        if (changed || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            changed = true;
        }
    }
    return changed;
}

// Submit work queued before the graph (input copies, cross-device waits), so a capture or a replay starts in fresh
// command buffers. Returns false if that work has pending read-backs, which only a synchronize can finish.
static bool ggml_vk_graph_flush_pending(ggml_backend_vk_context * ctx) {
    if (ctx->compute_ctx.expired()) {
        return true;
    }
    if (!ctx->compute_ctx.lock()->out_memcpys.empty()) {
        return false;
    }
    // transfer-queue uploads first, so that the flushed work waits for them (ggml_vk_get_compute_ctx adds the wait)
    ggml_vk_submit_transfer_ctx(ctx);
    vk_context cctx = ggml_vk_get_compute_ctx(ctx);
    ggml_vk_ctx_end(cctx);
    for (auto & cpy : cctx->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
    for (auto & mset : cctx->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }
    cctx->in_memcpys.clear();
    cctx->memsets.clear();
    ggml_vk_submit(cctx, {});
    ctx->submit_pending = true;
    ctx->compute_ctx.reset();
    return true;
}

// Submits a captured graph in at most two vkQueueSubmit calls: the work queued before the graph (input copies,
// cross-device waits) together with the command buffers up to the almost-ready point, then the rest. Upstream
// submits every command buffer on its own; on RX 9070 XT / Windows each call costs 15-60 us and that layout lost
// 1.2% MTP decode against recording, this one gains (D165 8.13).
static bool ggml_vk_graph_replay(ggml_backend_vk_context * ctx, vk_cached_graph * cached) {
    // a buffer destroyed since the capture may be one the descriptors point to: record normally and capture again
    if (ggml_vk_buffer_destroy_count.load(std::memory_order_acquire) != cached->destroy_count_at_capture) {
        ggml_vk_graph_retire(ctx, cached);
        return false;
    }

    // work queued before the graph: merged into the first batch, or submitted on its own
    std::vector<vk::CommandBuffer> first_cmds;
    std::vector<vk::Semaphore> wait_sems;
    std::vector<uint64_t> wait_vals;
    bool merged = false;
    if (!ctx->compute_ctx.expired()) {
        vk_context cctx = ctx->compute_ctx.lock();
        if (!cctx->out_memcpys.empty()) {
            ctx->replay_stats[7]++;
            return false;
        }
        // a pending signal (event record) must not wait for the replayed graph
        bool has_signal = false;
        for (const auto & seq : cctx->seqs) {
            for (const auto & sub : seq) {
                has_signal = has_signal || !sub.signal_semaphores.empty();
            }
        }
        if (!has_signal) {
            ggml_vk_submit_transfer_ctx(ctx);
            cctx = ggml_vk_get_compute_ctx(ctx); // adds the transfer-queue wait
            ggml_vk_ctx_end(cctx);
            for (auto & cpy : cctx->in_memcpys) {
                memcpy(cpy.dst, cpy.src, cpy.n);
            }
            for (auto & mset : cctx->memsets) {
                memset(mset.dst, mset.val, mset.n);
            }
            cctx->in_memcpys.clear();
            cctx->memsets.clear();
            for (const auto & seq : cctx->seqs) {
                for (const auto & sub : seq) {
                    first_cmds.push_back(sub.buffer->buf);
                    for (const auto & w : sub.wait_semaphores) {
                        wait_sems.push_back(w.s);
                        wait_vals.push_back(w.value);
                    }
                }
            }
            cctx->seqs.clear();
            ctx->compute_ctx.reset();
            merged = true;
        }
    }
    if (!merged) {
        if (!ggml_vk_graph_flush_pending(ctx)) {
            ctx->replay_stats[7]++;
            return false;
        }
        ggml_vk_submit_transfer_ctx(ctx);
        // the first batch may need to wait for the transfer queue
        if (ctx->device->async_use_transfer_queue && ctx->transfer_semaphore_last_submitted < ctx->transfer_semaphore.value) {
            wait_sems.push_back(ctx->transfer_semaphore.s);
            wait_vals.push_back(ctx->transfer_semaphore.value);
            ctx->transfer_semaphore_last_submitted = ctx->transfer_semaphore.value;
        }
    }

    const vk_graph_resources & res = cached->resources;
    const size_t n = res.cmd_buffers.size();
    const size_t ar = ctx->almost_ready_fence_pending ? 0 : res.almost_ready_count;
    // batches as [begin, end) ranges of the captured command buffers; the almost-ready fence ends the first one
    std::vector<std::pair<size_t, size_t>> batches;
    if (ar > 0 && ar < n) {
        batches = { { 0, ar }, { ar, n } };
    } else {
        batches = { { 0, n } };
    }

    std::vector<vk::PipelineStageFlags> wait_stages(wait_sems.size(), ctx->device->compute_queue.stage_flags);
    std::lock_guard<std::mutex> guard(queue_mutex);
    for (size_t b = 0; b < batches.size(); b++) {
        std::vector<vk::CommandBuffer> cmds;
        if (b == 0) {
            cmds = first_cmds;
        }
        cmds.insert(cmds.end(), res.cmd_buffers.begin() + batches[b].first, res.cmd_buffers.begin() + batches[b].second);
        const bool wait = b == 0 && !wait_sems.empty();

        vk::Fence fence = {};
        if (ar > 0 && batches[b].second == ar) {
            fence = ctx->almost_ready_fence;
            ctx->almost_ready_fence_pending = true;
        }

        vk::SubmitInfo si{ wait ? (uint32_t) wait_sems.size() : 0u, wait ? wait_sems.data() : nullptr, wait ? wait_stages.data() : nullptr,
                           (uint32_t) cmds.size(), cmds.data(), 0, nullptr };
        vk::TimelineSemaphoreSubmitInfo tl_info{ (uint32_t) wait_vals.size(), wait_vals.data(), 0, nullptr };
        if (wait) {
            si.setPNext(&tl_info);
        }
        ctx->device->compute_queue.queue.submit({ si }, fence);
    }
    ctx->submit_pending = true;
    cached->in_flight = true;
    // the capture begins with a full barrier, so the copies flushed above are covered; the next recorded graph
    // can't see this graph's writes in the hazard tracker and starts with a full barrier too
    ctx->replay_barrier_next = true;
    ctx->h1_copies_open = false;
    ctx->kv_stage_valid = false;
    return true;
}

static ggml_status ggml_backend_vk_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    VK_LOG_DEBUG("ggml_backend_vk_graph_compute(" << cgraph->n_nodes << " nodes)");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    static const bool trace_dense_ffn = getenv("GGML_VK_FFN_ROUTE_TRACE") != nullptr;

    if (vk_instance.debug_utils_support) {
        vk::DebugUtilsLabelEXT dul = {};
        dul.pLabelName = "ggml_backend_vk_graph_compute";
        dul.color = std::array<float,4>{1.0f, 1.0f, 1.0f, 1.0f};
        vk_instance.pfn_vkQueueBeginDebugUtilsLabelEXT(ctx->device->compute_queue.queue, reinterpret_cast<VkDebugUtilsLabelEXT*>(&dul));
    }

    ctx->prealloc_size_add_rms_partials_offset = 0;
    ctx->do_add_rms_partials = false;
    ctx->do_add_rms_partials_offset_calculation = false;

    if (ggml_vk_keepalive::env_period_us() > 0) {
        if (!ctx->keepalive_registered) {
            ggml_vk_keepalive::get().add_user();
            ctx->keepalive_registered = true;
        }
        ggml_vk_keepalive::get().touch(ctx->device);
    }

    // D165 H4: replay a captured graph, capture this one, or record it normally
    vk_cached_graph * cached = nullptr;
    bool vk_graph_replay = false;
    bool vk_graph_capture = false;
    const bool vk_graph_reuse = cgraph->n_nodes > 0 && cgraph->n_nodes >= ggml_vk_graph_replay_min_nodes() &&
                                ggml_vk_graph_reuse_enabled(ctx);
    if (vk_graph_reuse) {
        cached = ggml_vk_graph_get(ctx, cgraph);
        if (ggml_vk_graph_update_required(ctx, cgraph, cached)) {
            // a different graph: drop the old capture and allow capturing again
            ctx->replay_stats[4]++;
            ggml_vk_graph_retire(ctx, cached);
            cached->disabled = false;
        } else if (!cached->disabled) {
            const uint64_t max_flops = ggml_vk_graph_replay_max_flops();
            if (max_flops > 0 && cached->flops > max_flops) {
                cached->disabled = true;
            } else if (!cached->warmup_complete) {
                vk_graph_capture = true;
            } else if (cached->in_flight) {
                // without SIMULTANEOUS_USE the command buffers can't be submitted again before a synchronize
                ctx->replay_stats[6]++;
            } else if (!cached->resources.cmd_buffers.empty()) {
                vk_graph_replay = true;
            }
        }
        static const bool replay_stats = getenv("GGML_VK_GRAPH_REPLAY_STATS") != nullptr;
        if (replay_stats && ++ctx->replay_stats_graphs % 200 == 0) {
            const uint64_t * s = ctx->replay_stats;
            GGML_LOG_INFO("vk_replay %s: graphs %llu: replay %llu, capture %llu, record %llu, retire %llu, changed %llu, "
                          "compared %llu, in flight %llu, flush failed %llu; cached %zu, buffers destroyed %llu\n",
                          ctx->name.c_str(), (unsigned long long) ctx->replay_stats_graphs, (unsigned long long) s[0],
                          (unsigned long long) s[1], (unsigned long long) s[2], (unsigned long long) s[3],
                          (unsigned long long) s[4], (unsigned long long) s[5], (unsigned long long) s[6],
                          (unsigned long long) s[7], ctx->vk_graphs.size(),
                          (unsigned long long) ggml_vk_buffer_destroy_count.load(std::memory_order_relaxed));
        }
    }

    if (vk_graph_replay && ggml_vk_graph_replay(ctx, cached)) {
        ctx->replay_stats[0]++;
        if (!ctx->device->support_async) {
            ggml_vk_synchronize(ctx);
        }
        return GGML_STATUS_SUCCESS;
    }

    // if earlier work can't be flushed, the next computation tries to capture again
    uint32_t saved_descriptor_set_idx = 0;
    uint32_t saved_descriptor_set_requirements = 0;
    if (vk_graph_capture) {
        if (ggml_vk_graph_flush_pending(ctx)) {
            GGML_ASSERT(!cached->resources.cmd_pool.pool);
            cached->warmup_complete = true;
            cached->capture_aborted = false;
            cached->destroy_count_at_capture = ggml_vk_buffer_destroy_count.load(std::memory_order_acquire);
            cached->resources.cmd_pool.init(ctx->device, &ctx->device->compute_queue);
            cached->in_flight = true;
            ctx->active_capture_graph = cached;
            // the capture's descriptor sets are counted from 0 in its own pools; the shared ones continue afterwards
            saved_descriptor_set_idx = ctx->descriptor_set_idx;
            saved_descriptor_set_requirements = ctx->pipeline_descriptor_set_requirements;
            ctx->descriptor_set_idx = 0;
            ctx->pipeline_descriptor_set_requirements = 0;
            ctx->replay_stats[1]++;
        } else {
            ctx->replay_stats[7]++;
        }
    }
    if (vk_graph_reuse && !ctx->active_capture_graph) {
        ctx->replay_stats[2]++;
    }

    if (trace_dense_ffn) {
        ggml_vk_trace_dense_ffn_glu_candidates(cgraph);
    }

    int last_node = cgraph->n_nodes - 1;

    // If the last op in the cgraph isn't backend GPU, the command buffer doesn't get closed properly
    while (last_node > 0 && (ggml_vk_is_empty(cgraph->nodes[last_node]) || ((cgraph->nodes[last_node]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0))) {
        last_node -= 1;
    }

    // Reserve tensor context space for all nodes
    ctx->tensor_ctxs.resize(cgraph->n_nodes);

    bool first_node_in_batch = true; // true if next node will be first node in a batch
    int submit_node_idx = 0; // index to first node in a batch

    ggml_vk_submit_transfer_ctx(ctx);

    // D158: host-resident KV spans of prefill FA calls are copied on the transfer queue
    ggml_vk_kv_prefetch_plan(ctx, cgraph);

    // D159: expert caches run their update + copy once per graph; expert groups and prefill prefetch
    ctx->expert_graph_seq++;
    ggml_vk_expert_plan(ctx, cgraph);

    // D158: a graph that writes host memory with anything but SET_ROWS (K shift, cache copies) may change
    // cached KV blocks; drop the decode block caches. SET_ROWS invalidates the blocks it writes.
    if (!ctx->kv_pool_caches.empty()) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_SET_ROWS || ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                n->buffer == nullptr || !ggml_backend_buffer_is_host(n->buffer)) {
                continue;
            }
            for (auto & c : ctx->kv_pool_caches) {
                c.reset = true;
            }
            if (!ctx->kv_pool_cache_reset_logged) {
                ctx->kv_pool_cache_reset_logged = true;
                GGML_LOG_INFO("ggml_vulkan: %s: decode block caches reset: %s (%s) writes host memory; the next decode re-reads the selected blocks from host memory over PCIe\n",
                              ctx->name.c_str(), n->name, ggml_op_name(n->op));
            }
            break;
        }
    }

    vk_context compute_ctx;
    if (vk_perf_logger_enabled) {
        // Scheduler reserve can leave an open context before the first traced graph.
        // Timestamp queries are synchronous and cannot safely reset/reuse their pool
        // until that work has been submitted and completed.
        if (!ctx->compute_ctx.expired()) {
            ggml_vk_synchronize(ctx);
        }

        // allocate/resize the query pool
        if (ctx->num_queries < cgraph->n_nodes + 1) {
            if (ctx->query_pool) {
                ctx->device->device.destroyQueryPool(ctx->query_pool);
            }
            vk::QueryPoolCreateInfo query_create_info;
            query_create_info.queryType = vk::QueryType::eTimestamp;
            query_create_info.queryCount = cgraph->n_nodes + 100;
            ctx->query_pool = ctx->device->device.createQueryPool(query_create_info);
            ctx->num_queries = query_create_info.queryCount;
            ctx->query_fusion_names.resize(ctx->num_queries);
            ctx->query_fusion_node_count.resize(ctx->num_queries);
            ctx->query_nodes.resize(ctx->num_queries);
            ctx->query_node_idx.resize(ctx->num_queries);
        }

        ctx->device->device.resetQueryPool(ctx->query_pool, 0, cgraph->n_nodes+1);
        std::fill(ctx->query_fusion_names.begin(), ctx->query_fusion_names.end(), nullptr);
        std::fill(ctx->query_fusion_node_count.begin(), ctx->query_fusion_node_count.end(), 0);
        std::fill(ctx->query_nodes.begin(), ctx->query_nodes.end(), nullptr);
        std::fill(ctx->query_node_idx.begin(), ctx->query_node_idx.end(), 0);

        GGML_ASSERT(ctx->compute_ctx.expired());
        compute_ctx = ggml_vk_get_compute_ctx(ctx);
        ctx->query_idx = 0;
        compute_ctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, ctx->query_pool, ctx->query_idx++);
        ggml_vk_sync_buffers(ctx, compute_ctx);
    }

    ctx->prealloc_y_last_pipeline_used = nullptr;
    ctx->prealloc_y_last_tensor_used = nullptr;

    // D165 H4: a capture must not lean on barriers or hazard tracking of earlier graphs (its replays follow other
    // graphs), and a graph recorded after a replay can't see the replay's writes in the tracker. Both start with a
    // full barrier and an empty tracker.
    if (ctx->active_capture_graph || ctx->replay_barrier_next) {
        ctx->replay_barrier_next = false;
        // KV and expert prefetch submit copies and semaphores outside the graph's command buffers
        if (ctx->active_capture_graph && (ctx->kvpf_active || ctx->expf_active)) {
            ctx->active_capture_graph->disabled = true;
        }
        ctx->unsynced_nodes_written.clear();
        ctx->unsynced_nodes_read.clear();
        ctx->prealloc_fa_k16_need_sync = ctx->prealloc_fa_v16_need_sync = false;
        ctx->kv_stage_valid = false;
        compute_ctx = ggml_vk_get_compute_ctx(ctx);
        ggml_vk_sync_buffers(ctx, compute_ctx);
        ctx->h1_copies_open = false;
    }

    if (ctx->prealloc_size_add_rms_partials) {
        ggml_vk_preallocate_buffers(ctx, nullptr);
        compute_ctx = ggml_vk_get_compute_ctx(ctx);
        // initialize partial sums to zero.
        ggml_vk_buffer_memset_async(compute_ctx, ctx->prealloc_add_rms_partials, 0, 0, ctx->prealloc_size_add_rms_partials);
        ggml_vk_sync_buffers(ctx, compute_ctx);
    }

    // D165 H1: inputs uploaded from the host input ring must land before the graph reads them
    if (ctx->h1_copies_open) {
        compute_ctx = ggml_vk_get_compute_ctx(ctx);
        ggml_vk_sync_buffers(nullptr, compute_ctx);
        ctx->h1_copies_open = false;
    }

    if (ggml_vk_tl_enabled(ctx) && cgraph->n_nodes > 0) {
        ggml_vk_tl_begin(ctx, cgraph->n_nodes);
    }

    // Submit after enough work has accumulated to overlap command-buffer generation
    // with GPU execution. FLOPs track prompt, decode, and attention work more closely
    // than the static size of a weight tensor.
    uint32_t submitted_nodes = 0;
    uint32_t submit_count = 0;
    uint64_t batch_flops = 0;
    uint64_t total_flops = 0;
    // D165 H4: the budget comes from the last graph with the same node count. Taken from the previous graph,
    // a big decode graph after a small one (Vulkan1 runs a 142-node graph before every 2801-node decode graph)
    // got a tiny budget and closed a command buffer after nearly every matmul: 69 submits per graph at ~16 us
    // each instead of 12. Submit boundaries do not change results.
    const auto flops_it = ctx->flops_by_nodes.find(cgraph->n_nodes);
    const uint64_t prev_flops = flops_it != ctx->flops_by_nodes.end() ? flops_it->second : ctx->last_total_flops;
    uint64_t flops_per_submit = std::min(uint64_t(200'000'000'000), prev_flops / 40u);
    ggml_vk_find_gdn_state_cpy(ctx, cgraph);
    ggml_vk_find_li_gather(ctx, cgraph);
    if (ggml_vk_fusion_skipped("GDN_STATE_CPY")) {
        ctx->gdn_state_cpy.clear();
    }
    if (ggml_vk_fusion_skipped("LI_GATHER")) {
        ctx->li_gather.clear();
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        // D158: the batch starting at this node waits for the layer's KV copy
        if (ctx->kvpf_active && ctx->kvpf_wait_layer[i] >= 0) {
            ggml_vk_kv_prefetch_begin_layer(ctx, ctx->kvpf_wait_layer[i]);
            first_node_in_batch = true;
            submitted_nodes = 0;
            batch_flops = 0;
        }
        // D159: the batch starting at this node waits for the expert tensor's copy
        if (ctx->expf_active && ctx->expf_begin[i] >= 0) {
            ggml_vk_expert_prefetch_begin(ctx, ctx->expf_begin[i]);
            first_node_in_batch = true;
            submitted_nodes = 0;
            batch_flops = 0;
        }
        // D165 G5: the indexer reads the keys through this GET_ROWS' indices (ggml_vk_find_li_gather)
        if (!ctx->li_gather.empty() && ctx->li_gather[i] == -2) {
            continue;
        }

        if (first_node_in_batch) {
            submit_node_idx = i;
        }

        const uint64_t node_flops = ggml_vk_get_node_flops(cgraph->nodes[i]);
        batch_flops += node_flops;
        total_flops += node_flops;

        // op_srcs_fused_elementwise indicates whether an op's srcs all contribute to
        // the fused result in an elementwise-way. This affects whether the memory for
        // the src is allowed to overlap the memory for the destination.
        // The array is sized to handle the largest fusion (asserted later).
        bool op_srcs_fused_elementwise[12];

        ctx->fused_topk_moe_mode = TOPK_MOE_COUNT;
        ctx->fused_topk_moe_scale = false;
        ctx->fused_topk_moe_stage_logits = false;
        ctx->fused_hc_post_gate = false;
        ctx->fused_scale_unary = false;
        ctx->fused_scale_hc_post = false;
        ctx->fused_gdn_state_cpy = false;
        ctx->fused_topk_qsa = false;
        const char *fusion_string {};
        if (!ctx->device->disable_fusion) {
            uint32_t num_adds = ggml_vk_fuse_multi_add(ctx, cgraph, i);
            if (num_adds) {
                ctx->num_additional_fused_ops = num_adds - 1;
                fusion_string = "MULTI_ADD";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, true);
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "MUL_MAT_ADD_ADD";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
                op_srcs_fused_elementwise[2] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "MUL_MAT_ADD";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL })) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "MUL_MAT_ID_ADD_ID_MUL";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
                op_srcs_fused_elementwise[2] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID })) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "MUL_MAT_ID_ADD_ID";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL })) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "MUL_MAT_ID_MUL";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 4 }) &&
                       ggml_check_edges(cgraph, i, rms_norm_mul_rope_view_set_rows_edges) &&
                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i) &&
                       ggml_vk_can_fuse_rope_set_rows(ctx, cgraph, i + 2)) {
                ctx->num_additional_fused_ops = 4;
                fusion_string = "RMS_NORM_MUL_ROPE_VIEW_SET_ROWS";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = false;
                op_srcs_fused_elementwise[2] = false;
                op_srcs_fused_elementwise[3] = false;
                op_srcs_fused_elementwise[4] = false;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE })&&
                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "RMS_NORM_MUL_ROPE";
                // rope is approximately elementwise - whole rows are done by a single workgroup and it's row-wise
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
                op_srcs_fused_elementwise[2] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "RMS_NORM_MUL";
                // rms_norm is not elementwise, but whole rows must be consumed and the scale factor computed before
                // they are overwritten, and one workgroup per row. So close enough.
                op_srcs_fused_elementwise[0] = true;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL })) {
                ctx->num_additional_fused_ops = 1;
                switch (ggml_get_unary_op(cgraph->nodes[i])) {
                    case GGML_UNARY_OP_GELU:     fusion_string = "GELU_MUL";     break;
                    case GGML_UNARY_OP_SIGMOID:  fusion_string = "SIGMOID_MUL";  break;
                    case GGML_UNARY_OP_SILU:     fusion_string = "SILU_MUL";     break;
                    default:                     fusion_string = "SOFTPLUS_MUL"; break;
                }
                op_srcs_fused_elementwise[0] = true;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_vk_can_fuse_ssm_conv(ctx, cgraph, i, 2)) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "SSM_CONV_BIAS_SILU";
                // ssm_conv reads multiple input tokens per output, so it's not elementwise w.r.t. its srcs.
                // The downstream add and silu are elementwise on the conv output.
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
                op_srcs_fused_elementwise[2] = true;
            } else if (ggml_vk_can_fuse_ssm_conv(ctx, cgraph, i, 1)) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "SSM_CONV_SILU";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 2 }) &&
                       ggml_check_edges(cgraph, i, rope_view_set_rows_edges) &&
                       ggml_vk_can_fuse_rope_set_rows(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "ROPE_VIEW_SET_ROWS";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = false;
                op_srcs_fused_elementwise[2] = false;
            } else if (ggml_can_fuse_subgraph(cgraph, i, hc_post_gate_pattern, { i + 3 }) &&
                       ggml_check_edges(cgraph, i, hc_post_gate_edges) &&
                       ggml_vk_can_fuse_hc_post_gate(cgraph, i)) {
                // D147: upstream #29520
                ctx->num_additional_fused_ops = hc_post_gate_pattern.size() - 1;
                ctx->fused_hc_post_gate = true;
                fusion_string = "HC_POST_GATE";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_can_fuse_subgraph(cgraph, i, scale_unary_pattern, { i + 1 }) &&
                       ggml_vk_can_fuse_scale_unary(cgraph, i)) {
                // D165 G1
                ctx->num_additional_fused_ops = 1;
                ctx->fused_scale_unary = true;
                fusion_string = ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU ? "SCALE_SILU" : "SCALE_SIGMOID";
                op_srcs_fused_elementwise[0] = true;
                op_srcs_fused_elementwise[1] = true;
            } else if (ggml_can_fuse_subgraph(cgraph, i, scale_hc_post_pattern, { i + 1 }) &&
                       ggml_vk_can_fuse_scale_hc_post(cgraph, i)) {
                // D165 G1
                ctx->num_additional_fused_ops = 1;
                ctx->fused_scale_hc_post = true;
                fusion_string = "SCALE_HC_POST";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = false;
            } else if (!ctx->gdn_state_cpy.empty() && ctx->gdn_state_cpy[i] > i) {
                // D165 G1: GDN writes its final state into the CPY destination (checked in ggml_vk_find_gdn_state_cpy)
                ctx->num_additional_fused_ops = ctx->gdn_state_cpy[i] - i;
                ctx->fused_gdn_state_cpy = true;
                ctx->fused_ops_write_mask |= 1; // the GDN still writes its attention rows
                fusion_string = "GDN_STATE_CPY";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_vk_can_fuse_topk_qsa(ctx, cgraph, i)) {
                // D147: qwen4 QSA indexer top-k fusion (upstream #28032)
                ctx->num_additional_fused_ops = topk_qsa_pattern.size() - 1;
                ctx->fused_topk_qsa = true;
                fusion_string = "TOPK_QSA";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_can_fuse_subgraph(cgraph, i, topk_moe_early_softmax_norm, { i + 3, i + 9 }) &&
                       ggml_check_edges(cgraph, i, topk_moe_early_softmax_norm_edges) &&
                       ggml_vk_can_fuse_topk_moe(ctx, cgraph, i, TOPK_MOE_EARLY_SOFTMAX_NORM)) {
                ctx->num_additional_fused_ops = topk_moe_early_softmax_norm.size() - 1;
                // view of argsort writes to memory
                ctx->fused_ops_write_mask |= 1 << 3;
                ctx->fused_topk_moe_mode = TOPK_MOE_EARLY_SOFTMAX_NORM;
                fusion_string = "TOPK_MOE_EARLY_SOFTMAX_NORM";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_can_fuse_subgraph(cgraph, i, topk_moe_sigmoid_norm_bias, { i + 4, i + 10 }) &&
                       ggml_check_edges(cgraph, i, topk_moe_sigmoid_norm_bias_edges) &&
                       ggml_vk_can_fuse_topk_moe(ctx, cgraph, i, TOPK_MOE_SIGMOID_NORM_BIAS)) {
                ctx->num_additional_fused_ops = topk_moe_sigmoid_norm_bias.size() - 1;
                // view of argsort writes to memory
                ctx->fused_ops_write_mask |= 1 << 4;
                ctx->fused_topk_moe_mode = TOPK_MOE_SIGMOID_NORM_BIAS;
                fusion_string = "TOPK_MOE_SIGMOID_NORM_BIAS";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_can_fuse_subgraph(cgraph, i, topk_moe_early_softmax, { i + 3, i + 4 }) &&
                       ggml_check_edges(cgraph, i, topk_moe_early_softmax_edges) &&
                       ggml_vk_can_fuse_topk_moe(ctx, cgraph, i, TOPK_MOE_EARLY_SOFTMAX)) {
                ctx->num_additional_fused_ops = topk_moe_early_softmax.size() - 1;
                // view of argsort writes to memory
                ctx->fused_ops_write_mask |= 1 << 3;
                ctx->fused_topk_moe_mode = TOPK_MOE_EARLY_SOFTMAX;
                fusion_string = "TOPK_MOE_EARLY_SOFTMAX";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (ggml_can_fuse_subgraph(cgraph, i, topk_moe_late_softmax, { i + 1, i + 5 }) &&
                       ggml_check_edges(cgraph, i, topk_moe_late_softmax_edges) &&
                       ggml_vk_can_fuse_topk_moe(ctx, cgraph, i, TOPK_MOE_LATE_SOFTMAX)) {
                ctx->num_additional_fused_ops = topk_moe_late_softmax.size() - 1;
                // view of argsort writes to memory
                ctx->fused_ops_write_mask |= 1 << 1;
                ctx->fused_topk_moe_mode = TOPK_MOE_LATE_SOFTMAX;
                fusion_string = "TOPK_MOE_LATE_SOFTMAX";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            }
            if (ctx->fused_topk_moe_mode != TOPK_MOE_COUNT) {
                // Look for an additional scale op to fuse - occurs in deepseek2 and nemotron3 nano.
                if (ggml_can_fuse_subgraph(cgraph, i + ctx->num_additional_fused_ops - 1, { GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE }, { i + ctx->num_additional_fused_ops + 1 }) ||
                    ggml_can_fuse_subgraph(cgraph, i + ctx->num_additional_fused_ops, { GGML_OP_GET_ROWS, GGML_OP_SCALE }, { i + ctx->num_additional_fused_ops + 1 })) {
                    ctx->fused_topk_moe_scale = true;
                    ctx->num_additional_fused_ops++;
                    op_srcs_fused_elementwise[ctx->num_additional_fused_ops] = false;
                }
            }
        }
        if (ctx->num_additional_fused_ops && ggml_vk_fusion_skipped(fusion_string)) {
            ctx->num_additional_fused_ops = 0;
            ctx->fused_ops_write_mask = 0;
            ctx->fused_topk_moe_mode = TOPK_MOE_COUNT;
            ctx->fused_topk_moe_scale = false;
            ctx->fused_hc_post_gate = false;
            ctx->fused_scale_unary = false;
            ctx->fused_scale_hc_post = false;
            ctx->fused_gdn_state_cpy = false;
            ctx->fused_topk_qsa = false;
        }
        GGML_ASSERT(ctx->num_additional_fused_ops < (int)(sizeof(op_srcs_fused_elementwise) / sizeof(op_srcs_fused_elementwise[0])));
        ctx->fused_ops_write_mask |= 1 << ctx->num_additional_fused_ops;

        // Check whether fusion would overwrite src operands while they're still in use.
        // If so, disable fusion.
        if (ctx->num_additional_fused_ops) {
            // There are up to two output nodes - topk_moe has two.
            uint32_t bits = ctx->fused_ops_write_mask & ~(1 << ctx->num_additional_fused_ops);
            ggml_tensor *output_nodes[2] {};
            output_nodes[0] = cgraph->nodes[i + ctx->num_additional_fused_ops];
            if (bits) {
                int output_idx = find_first_set(bits);
                GGML_ASSERT(bits == (1u << output_idx));
                output_nodes[1] = cgraph->nodes[i + output_idx];
            }

            bool need_disable = false;
            // D170: every overlap found is the routing weights over the router logits (see fused_topk_moe_stage_logits)
            bool only_weights_over_logits = true;

            // topk_moe often overwrites the source, but for a given row all the src values are
            // loaded before anything is stored. If there's only one row, this is safe, so treat
            // this as a special case.
            bool is_topk_moe_single_row = ctx->fused_topk_moe_mode != TOPK_MOE_COUNT &&
                                          ggml_nrows(cgraph->nodes[i]->src[0]) == 1;

            // D165 G1: the GDN state source may be the CPY destination itself (validated element-wise safe)
            if (!is_topk_moe_single_row && !ctx->fused_gdn_state_cpy) {
                for (int j = 0; j < 2; ++j) {
                    ggml_tensor *dst = output_nodes[j];
                    if (!dst) {
                        continue;
                    }
                    // Loop over all srcs of all nodes in the fusion. If the src overlaps
                    // the destination and the src is not an intermediate node that's being
                    // elided, then disable fusion.
                    for (int k = 0; k <= ctx->num_additional_fused_ops; ++k) {
                        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                            ggml_tensor *src = cgraph->nodes[i + k]->src[s];
                            if (!src || src->op == GGML_OP_NONE) {
                                continue;
                            }
                            if (ggml_vk_tensors_overlap(src, dst, op_srcs_fused_elementwise[k])) {
                                bool found = false;
                                for (int n = 0; n < k; ++n) {
                                    if (cgraph->nodes[i + n] == src) {
                                        found = true;
                                        break;
                                    }
                                }
                                if (!found) {
                                    need_disable = true;
                                    if (j != 0 || k != 0 || s != 0) {
                                        only_weights_over_logits = false;
                                    }
                                    static const bool trace_pair = getenv("GGML_VK_FUSION_TRACE") != nullptr && atoi(getenv("GGML_VK_FUSION_TRACE")) >= 3;
                                    if (trace_pair) {
                                        fprintf(stderr, "vk_fusion_pair: out%d %s [%lld,%lld] off=%llu size=%llu <- node+%d %s src%u %s [%lld,%lld] off=%llu size=%llu\n",
                                                j, dst->name, (long long) dst->ne[0], (long long) dst->ne[1],
                                                (unsigned long long) vk_tensor_view_offset(dst), (unsigned long long) ggml_vk_device_size(dst),
                                                k, ggml_op_desc(cgraph->nodes[i + k]), s, src->name, (long long) src->ne[0], (long long) src->ne[1],
                                                (unsigned long long) vk_tensor_view_offset(src), (unsigned long long) ggml_vk_device_size(src));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // D170: whether the router fusion of a multi-row ubatch ran depended on where the allocator put the routing
            // weights, so the same prompt took a different mix of fused and unfused routers from request to request
            // (Qwen4 logits moved by up to 0.3 nats). When the weights overlap only the router logits, stage the logits
            // in the argsort tensor (ggml_vk_topk_moe) and keep the fusion: the values are those of the fused path.
            if (need_disable && only_weights_over_logits && ggml_vk_topk_moe_can_stage_logits(ctx, cgraph, i)) {
                need_disable = false;
                ctx->fused_topk_moe_stage_logits = true;
            }
            // D170 diagnostics: GGML_VK_FUSION_TRACE=1 reports every fusion dropped for an overlap
            // (=2 also reports every TOPK_MOE fusion that is kept)
            static const int trace_overlap = [] { const char * e = getenv("GGML_VK_FUSION_TRACE"); return e ? atoi(e) : 0; }();
            if (trace_overlap && (need_disable || (trace_overlap >= 2 && ctx->fused_topk_moe_mode != TOPK_MOE_COUNT))) {
                fprintf(stderr, "vk_fusion_%s: %s g=%d i=%d %s %s rows=%lld\n",
                        need_disable ? "overlap" : ctx->fused_topk_moe_stage_logits ? "stage" : "keep", ctx->name.c_str(),
                        cgraph->n_nodes, i, fusion_string ? fusion_string : "-", cgraph->nodes[i]->name,
                        (long long) ggml_nrows(cgraph->nodes[i]));
            }
            if (need_disable) {
                ctx->num_additional_fused_ops = 0;
                ctx->fused_ops_write_mask = 1;
                ctx->fused_topk_moe_mode = TOPK_MOE_COUNT;
                ctx->fused_topk_moe_scale = false;
                ctx->fused_hc_post_gate = false;
                ctx->fused_scale_unary = false;
                ctx->fused_scale_hc_post = false;
                ctx->fused_gdn_state_cpy = false;
                ctx->fused_topk_qsa = false;
            }
        }

        // Signal the almost_ready fence when the graph is mostly complete (< 20% remaining)
        bool almost_ready = (cgraph->n_nodes - i) < cgraph->n_nodes / 5;
        bool submit = (submitted_nodes >= ctx->device->max_nodes_per_submit) ||
                      (flops_per_submit != 0 && batch_flops >= flops_per_submit) ||
                      (i + ctx->num_additional_fused_ops >= last_node) ||
                      (almost_ready && !ctx->almost_ready_fence_pending);

        bool enqueued = ggml_vk_build_graph(ctx, cgraph, i, cgraph->nodes[submit_node_idx], submit_node_idx, i + ctx->num_additional_fused_ops >= last_node, almost_ready, submit);

        // D165 G1 diagnostics: GGML_VK_NODE_DUMP=N dumps the dispatch sequence of the N-th graph of each node
        // count above 1000 (decode graphs), with fusions, names, shapes and sources (build_logs/d165-decode/g1_nodes.py)
        {
            static const int dump_at = [] { const char * v = getenv("GGML_VK_NODE_DUMP"); return v ? atoi(v) : 0; }();
            static std::map<int, int> seen;
            static std::mutex dump_mutex;
            if (dump_at > 0 && cgraph->n_nodes > 1000) {
                std::lock_guard<std::mutex> lock(dump_mutex);
                if (i == 0) {
                    seen[cgraph->n_nodes]++;
                }
                if (seen[cgraph->n_nodes] == dump_at && enqueued) {
                    const ggml_tensor * n = cgraph->nodes[i];
                    std::string srcs;
                    for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                        srcs += std::string(s ? ", " : "") + ggml_op_desc(n->src[s]) + ":" + n->src[s]->name;
                    }
                    std::string last;
                    if (ctx->num_additional_fused_ops) {
                        const ggml_tensor * l = cgraph->nodes[i + ctx->num_additional_fused_ops];
                        last = std::string(" -> ") + ggml_op_desc(l) + ":" + l->name;
                    }
                    fprintf(stderr, "vk_nodes: %s g=%d i=%d %s %s:%s [%lld,%lld,%lld,%lld] <- %s%s\n", ctx->name.c_str(), cgraph->n_nodes, i,
                            fusion_string ? fusion_string : "-", ggml_op_desc(n), n->name,
                            (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3], srcs.c_str(), last.c_str());
                }
            }
        }

        if (vk_perf_logger_enabled && enqueued) {
            compute_ctx = ggml_vk_get_compute_ctx(ctx);
            if (!vk_perf_logger_concurrent) {
                // track a single node/fusion for the current query
                ctx->query_nodes[ctx->query_idx] = cgraph->nodes[i];
                ctx->query_fusion_names[ctx->query_idx] = fusion_string;
                compute_ctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, ctx->query_pool, ctx->query_idx++);
                ggml_vk_sync_buffers(ctx, compute_ctx);
            } else {
                // track a fusion string and number of fused ops for the current node_idx
                ctx->query_fusion_names[i] = fusion_string;
                ctx->query_fusion_node_count[i] = ctx->num_additional_fused_ops;
            }
        }

        if (enqueued) {
            ++submitted_nodes;

#ifndef GGML_VULKAN_CHECK_RESULTS
            if (first_node_in_batch) {
                first_node_in_batch = false;
            }
#endif
        }

        if (submit && enqueued) {
            first_node_in_batch = true;
            submitted_nodes = 0;
            batch_flops = 0;
            if (submit_count < 3) {
                flops_per_submit *= 2;
            }
            submit_count++;
        }
        if (ctx->kvpf_active) {
            // D158: a fusion must not swallow a node where the prefetch switches batches
            for (int f = 1; f <= ctx->num_additional_fused_ops; f++) {
                GGML_ASSERT(ctx->kvpf_wait_layer[i + f] < 0 && ctx->kvpf_fa_layer[i + f] < 0);
            }
            if (ctx->kvpf_fa_layer[i] >= 0) {
                ggml_vk_kv_prefetch_end_layer(ctx, ctx->kvpf_fa_layer[i]);
                first_node_in_batch = true;
                submitted_nodes = 0;
                batch_flops = 0;
            }
        }
        if (ctx->expf_active) {
            // D159: the matmul reading the slot is a fusion head; the slot is free once its batch ends
            int end_item = ctx->expf_end[i];
            for (int f = 1; f <= ctx->num_additional_fused_ops; f++) {
                GGML_ASSERT(ctx->expf_begin[i + f] < 0);
                end_item = std::max(end_item, ctx->expf_end[i + f]);
            }
            if (end_item >= 0) {
                ggml_vk_expert_prefetch_end(ctx, end_item);
                first_node_in_batch = true;
                submitted_nodes = 0;
                batch_flops = 0;
            }
        }
        i += ctx->num_additional_fused_ops;
        ctx->num_additional_fused_ops = 0;
        ctx->fused_ops_write_mask = 0;
    }

    ctx->last_total_flops = total_flops;
    ctx->flops_by_nodes[cgraph->n_nodes] = total_flops;
    // D158: the plan points at this graph's tensors
    ctx->kvpf_active = false;
    ctx->expf_active = false;

    if (vk_perf_logger_enabled) {
        // End the command buffer and submit/wait
        GGML_ASSERT(!ctx->compute_ctx.expired());
        compute_ctx = ctx->compute_ctx.lock();
        ggml_vk_ctx_end(compute_ctx);

        ggml_vk_submit(compute_ctx, ctx->device->fence);
        VK_CHECK(ctx->device->device.waitForFences({ ctx->device->fence }, true, UINT64_MAX), "GGML_VULKAN_PERF waitForFences");
        ctx->device->device.resetFences({ ctx->device->fence });
        ctx->compute_ctx.reset();

        // Get the results and pass them to the logger
        std::vector<uint64_t> timestamps(cgraph->n_nodes + 1);
        VK_CHECK(ctx->device->device.getQueryPoolResults(ctx->query_pool, 0, ctx->query_idx, (cgraph->n_nodes + 1)*sizeof(uint64_t), timestamps.data(), sizeof(uint64_t), vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait), "get timestamp results");
        if (!vk_perf_logger_concurrent) {
            // Log each op separately
            for (int i = 1; i < ctx->query_idx; i++) {
                auto node = ctx->query_nodes[i];
                auto name = ctx->query_fusion_names[i];
                ctx->perf_logger->log_timing(node, name, uint64_t((timestamps[i] - timestamps[i-1]) * ctx->device->properties.limits.timestampPeriod));
            }
        } else {
            // Log each group of nodes
            int prev_node_idx = 0;
            for (int i = 1; i < ctx->query_idx; i++) {
                auto cur_node_idx = ctx->query_node_idx[i];
                std::vector<ggml_tensor *> nodes;
                std::vector<const char *> names;
                for (int node_idx = prev_node_idx; node_idx < cur_node_idx; ++node_idx) {
                    if (ggml_op_is_empty(cgraph->nodes[node_idx]->op)) {
                        continue;
                    }
                    nodes.push_back(cgraph->nodes[node_idx]);
                    names.push_back(ctx->query_fusion_names[node_idx]);
                    node_idx += ctx->query_fusion_node_count[node_idx];
                }
                prev_node_idx = cur_node_idx;
                ctx->perf_logger->log_timing(nodes, names, uint64_t((timestamps[i] - timestamps[i-1]) * ctx->device->properties.limits.timestampPeriod));
            }
        }
        ctx->perf_logger->print_timings();
    }

    if (ggml_vk_tl_enabled(ctx) && !ctx->tl_pending.empty() && ctx->tl_pending.back().host_end_us == 0) {
        if (ctx->tl_end_pending) {
            // the last node did not close a command buffer; stamp the open one, it is submitted at synchronize
            vk_context cctx = ggml_vk_get_compute_ctx(ctx);
            ggml_vk_tl_end(ctx, cctx);
        }
        ctx->tl_pending.back().host_end_us = ggml_vk_tl_host_us();
    }

    // D165 H4: finish the capture
    if (ctx->active_capture_graph) {
        vk_cached_graph * cap = ctx->active_capture_graph;
        ctx->active_capture_graph = nullptr;
        ctx->descriptor_set_idx = saved_descriptor_set_idx;
        ctx->pipeline_descriptor_set_requirements = saved_descriptor_set_requirements;
        if (!ctx->compute_ctx.expired()) {
            // leftover work (e.g. a graph of only empty nodes) can't be replayed; submit it now if it has no
            // read-backs, otherwise the next synchronize submits it (a retired pool lives until after that)
            cap->disabled = true;
            ggml_vk_graph_flush_pending(ctx);
        }
        // drop captures that can't be replayed; unless disabled, the next computation captures again
        if (cap->disabled || cap->capture_aborted || cap->resources.cmd_buffers.empty() ||
            ggml_vk_buffer_destroy_count.load(std::memory_order_acquire) != cap->destroy_count_at_capture) {
            ggml_vk_graph_retire(ctx, cap);
        }
    }

    if (!ctx->device->support_async) {
        ggml_vk_synchronize(ctx);
    }


    return GGML_STATUS_SUCCESS;

    UNUSED(backend);
}

// V174: running out of device or host memory while recording the graph (a lazy scratch buffer that has to grow,
// ggml_vk_prealloc_create) fails this graph with GGML_STATUS_ALLOC_FAILED rather than an exception. llama_decode
// then removes the ubatch's positions from the memory module and returns -2; the exception skipped that cleanup
// and came out as -3. Other errors (a lost device) still throw.
static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    try {
        return ggml_backend_vk_graph_compute_impl(backend, cgraph);
    } catch (const vk::SystemError & e) {
        if (e.code() != vk::make_error_code(vk::Result::eErrorOutOfDeviceMemory) &&
            e.code() != vk::make_error_code(vk::Result::eErrorOutOfHostMemory)) {
            throw;
        }
        GGML_LOG_ERROR("ggml_vulkan: %s: out of memory while recording a graph of %d nodes: %s\n", ctx->name.c_str(),
                       cgraph->n_nodes, e.what());
        // a capture cut short can't be replayed; the next computation records normally
        if (ctx->active_capture_graph) {
            vk_cached_graph * cap = ctx->active_capture_graph;
            ctx->active_capture_graph = nullptr;
            cap->capture_aborted = true;
            ggml_vk_graph_retire(ctx, cap);
        }
        return GGML_STATUS_ALLOC_FAILED;
    }
}

// Sort the graph for improved parallelism.
static void ggml_vk_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * graph)
{
    VK_LOG_DEBUG("ggml_vk_graph_optimize(" << graph->n_nodes << " nodes)");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;

    if (ctx->device->disable_graph_optimize) {
        return;
    }

    auto const &is_empty = [](const ggml_tensor * node) -> bool {
        return node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    auto const &is_src_of = [&is_empty](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        const auto base = [](const ggml_tensor * tensor) {
            return tensor->view_src ? tensor->view_src : tensor;
        };
        const ggml_tensor * dst_base = base(dst);
        const ggml_tensor * src_base = base(src);
        if (dst_base == src_base) {
            return true;
        }

        const bool check_aliases = !is_empty(dst) && !is_empty(src);
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
            if (check_aliases) {
                // Preserve reads and writes through different views of the same storage.
                if ((dst->src[s] && base(dst->src[s]) == src_base) ||
                    (src->src[s] && base(src->src[s]) == dst_base)) {
                    return true;
                }
            }
        }
        return false;
    };

    std::vector<ggml_tensor *> new_order;
    std::vector<bool> used(graph->n_nodes, false);
    std::set<ggml_tensor *> used_node_set;

    int first_unused = 0;

    // scheduled or zero-compute nodes in [lo, hi)
    auto const &empty_or_scheduled_between = [&](int lo, int hi) -> bool {
        for (int v = lo; v < hi; ++v) {
            if (!used[v] && !is_empty(graph->nodes[v])) {
                return false;
            }
        }
        return true;
    };
    while (first_unused < graph->n_nodes) {
        std::vector<int> current_set;

        // Check for fusion patterns and avoid reordering them
        auto const &match_pattern = [&](const std::initializer_list<ggml_op> &pattern, int start) -> bool {
            if (start + (int)pattern.size() <= graph->n_nodes) {
                bool is_pattern = true;
                for (size_t j = 0; j < pattern.size(); ++j) {
                    if (graph->nodes[start + j]->op != pattern.begin()[j] || used[start + j]) {
                        is_pattern = false;
                    }
                }
                return is_pattern;
            }
            return false;
        };

        auto const &keep_pattern = [&](const std::initializer_list<ggml_op> &pattern) -> bool {
            if (match_pattern(pattern, first_unused)) {
                for (size_t j = 0; j < pattern.size(); ++j) {
                    new_order.push_back(graph->nodes[first_unused + j]);
                    used_node_set.insert(graph->nodes[first_unused + j]);
                    used[first_unused + j] = true;
                }
                while (first_unused < graph->n_nodes && used[first_unused]) {
                    first_unused++;
                }
                return true;
            }
            return false;
        };

        if (keep_pattern(topk_moe_early_softmax_norm)) {
            continue;
        }
        if (keep_pattern(topk_moe_sigmoid_norm_bias)) {
            continue;
        }
        if (keep_pattern(topk_moe_early_softmax)) {
            continue;
        }
        if (keep_pattern(topk_moe_late_softmax)) {
            continue;
        }
        // D147: keep the qwen4exp hc_post gate chain adjacent so it can fuse
        if (keep_pattern(hc_post_gate_pattern)) {
            continue;
        }
        if (keep_pattern(scale_unary_pattern)) {
            continue;
        }
        if (keep_pattern(scale_hc_post_pattern)) {
            continue;
        }
        // D147: keep the QSA indexer chain adjacent so it can fuse (upstream #28032)
        if (keep_pattern(topk_qsa_pattern)) {
            continue;
        }
        // D165 G1: no reorder rule for GDN_STATE_CPY. Keeping the GDN and its state CPY in one block fused the last
        // GDN of the 29 too, but it moved SIGMOID(z) next to its MUL, and that SIGMOID_MUL fusion is not
        // bit-identical to the two kernels (the MTP text changed). Without it the graph order is unchanged.

        // First, grab the next unused node.
        current_set.push_back(first_unused);

        // Loop through the next N nodes. Grab any that don't depend on other nodes that
        // haven't already been run. Nodes that have already been run have used[i] set
        // to true. Allow nodes that depend on the previous node if it's a fusion pattern
        // that we support (e.g. RMS_NORM + MUL).
        // This first pass only grabs "real" (non-view nodes). Second pass grabs view nodes.
        // The goal is to not interleave real and view nodes in a way that breaks fusion.
        const int NUM_TO_CHECK = 20;
        for (int j = first_unused+1; j < std::min(first_unused + NUM_TO_CHECK, graph->n_nodes); ++j) {
            if (used[j]) {
                continue;
            }
            if (is_empty(graph->nodes[j])) {
                continue;
            }
            // Don't pull forward nodes from fusion patterns
            // D147: protect every interior QSA node (not just the start): the mask branch is
            // independent, so it gets pulled out and breaks keep_pattern otherwise (#28032)
            auto const &in_qsa_pattern = [&](int n) -> bool {
                for (int o = 0; o < (int) topk_qsa_pattern.size(); ++o) {
                    if (n - o >= 0 && match_pattern(topk_qsa_pattern, n - o)) {
                        return true;
                    }
                }
                return false;
            };
            if (match_pattern(topk_moe_early_softmax_norm, j) ||
                match_pattern(topk_moe_sigmoid_norm_bias, j) ||
                match_pattern(topk_moe_early_softmax, j) ||
                match_pattern(topk_moe_late_softmax, j) ||
                match_pattern(hc_post_gate_pattern, j) ||
                match_pattern(scale_unary_pattern, j) ||
                match_pattern(scale_hc_post_pattern, j) ||
                in_qsa_pattern(j)) {
                continue;
            }
            // V174: the chunked QSA prefill (D159) builds one selection per slice of query tokens; pulling the next
            // slice's indexer forward next to the previous slice's attention kept both slices' scores and masks
            // alive, and the allocator reserved them side by side: 2205 -> 1948 MiB of compute buffer at 131K and
            // ub 4096, same prompt speed. Decode and draft rows (<= 64) keep the old order.
            if (graph->nodes[j]->op == GGML_OP_LIGHTNING_INDEXER && graph->nodes[j]->ne[1] > 64) {
                continue;
            }
            bool ok = true;
            for (int c = first_unused; c < j; ++c) {
                if (!used[c] &&
                    is_src_of(graph->nodes[j], graph->nodes[c]) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_RMS_NORM && graph->nodes[j]->op == GGML_OP_MUL) &&
                    !(c == current_set.back() && graph->nodes[c]->op == GGML_OP_UNARY && graph->nodes[j]->op == GGML_OP_MUL && empty_or_scheduled_between(c+1, j)) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_MUL_MAT && graph->nodes[j]->op == GGML_OP_ADD) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_MUL_MAT_ID && graph->nodes[j]->op == GGML_OP_ADD_ID) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_MUL_MAT_ID && graph->nodes[j]->op == GGML_OP_MUL) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_ADD && graph->nodes[j]->op == GGML_OP_ADD) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_SSM_CONV && graph->nodes[j]->op == GGML_OP_ADD) &&
                    !(j == c+1 && c == current_set.back() && graph->nodes[c]->op == GGML_OP_SSM_CONV && graph->nodes[j]->op == GGML_OP_UNARY)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                current_set.push_back(j);

                int rope_idx = j;

                // When we've found RMS_NORM + MUL, try to find a ROPE that uses it
                if (j > 0 &&
                    graph->nodes[j]->op == GGML_OP_MUL &&
                    graph->nodes[j-1]->op == GGML_OP_RMS_NORM) {
                    for (int k = j + 1; k < std::min(j + 15, graph->n_nodes); ++k) {
                        if (graph->nodes[k]->op == GGML_OP_ROPE &&
                            graph->nodes[k]->src[0] == graph->nodes[j] &&
                            // Check that other srcs are already valid
                            graph->nodes[k]->src[1]->op == GGML_OP_NONE &&
                            (graph->nodes[k]->src[2] == nullptr || graph->nodes[k]->src[2]->op == GGML_OP_NONE)) {
                            rope_idx = k;
                            current_set.push_back(rope_idx);
                            used[rope_idx] = true;
                            break;
                        }
                    }
                }
                // Look for ROPE + VIEW + SET_ROWS and make them consecutive
                if (graph->nodes[rope_idx]->op == GGML_OP_ROPE) {
                    int view_idx = -1;
                    int set_rows_idx = -1;
                    for (int k = rope_idx+1; k < std::min(rope_idx + 10, graph->n_nodes); ++k) {
                        if (view_idx == -1 &&
                            graph->nodes[k]->op == GGML_OP_VIEW &&
                            graph->nodes[k]->src[0] == graph->nodes[rope_idx]) {
                            view_idx = k;
                            continue;
                        }
                        if (view_idx != -1 &&
                            set_rows_idx == -1 &&
                            graph->nodes[k]->op == GGML_OP_SET_ROWS &&
                            graph->nodes[k]->src[0] == graph->nodes[view_idx]) {
                            set_rows_idx = k;
                            break;
                        }
                    }
                    if (set_rows_idx != -1) {
                        current_set.push_back(view_idx);
                        current_set.push_back(set_rows_idx);
                        used[view_idx] = true;
                        used[set_rows_idx] = true;
                    }
                }
                // Look for MUL_MAT_ID + ADD_ID + MUL
                if (j > 0 &&
                    graph->nodes[j]->op == GGML_OP_ADD_ID &&
                    graph->nodes[j-1]->op == GGML_OP_MUL_MAT_ID) {
                    for (int k = j + 1; k < std::min(j + 15, graph->n_nodes); ++k) {
                        if (graph->nodes[k]->op == GGML_OP_MUL &&
                            graph->nodes[k]->src[0] == graph->nodes[j] &&
                            // src1 must either be weights or already processed
                            (graph->nodes[k]->src[1]->op == GGML_OP_NONE || used_node_set.find(graph->nodes[k]->src[1]) != used_node_set.end())) {
                            current_set.push_back(k);
                            used[k] = true;
                            break;
                        }
                    }
                }
                // Look for MUL_MAT + ADD + ADD
                if (j > 0 &&
                    graph->nodes[j]->op == GGML_OP_ADD &&
                    graph->nodes[j-1]->op == GGML_OP_MUL_MAT) {
                    for (int k = j + 1; k < std::min(j + 15, graph->n_nodes); ++k) {
                        if (graph->nodes[k]->op == GGML_OP_ADD &&
                            graph->nodes[k]->src[0] == graph->nodes[j] &&
                            // src1 must either be weights or already processed
                            (graph->nodes[k]->src[1]->op == GGML_OP_NONE || used_node_set.find(graph->nodes[k]->src[1]) != used_node_set.end())) {
                            current_set.push_back(k);
                            used[k] = true;
                            break;
                        }
                    }
                }
                // SSM_CONV + ADD + UNARY: pull the consuming UNARY forward
                if (j > 0 &&
                    graph->nodes[j]->op == GGML_OP_ADD &&
                    graph->nodes[j-1]->op == GGML_OP_SSM_CONV) {
                    for (int k = j + 1; k < std::min(j + 15, graph->n_nodes); ++k) {
                        if (graph->nodes[k]->op == GGML_OP_UNARY &&
                            graph->nodes[k]->src[0] == graph->nodes[j]) {
                            current_set.push_back(k);
                            used[k] = true;
                            break;
                        }
                    }
                }
                // UNARY + MUL: pull the consuming MUL forward
                if (j > 0 &&
                    graph->nodes[j]->op == GGML_OP_UNARY) {
                    for (int k = j + 1; k < std::min(j + 15, graph->n_nodes); ++k) {
                        ggml_tensor * mul = graph->nodes[k];
                        if (mul->op != GGML_OP_MUL || (mul->src[0] != graph->nodes[j] && mul->src[1] != graph->nodes[j])) {
                            continue;
                        }
                        ggml_tensor * other = (mul->src[0] == graph->nodes[j]) ? mul->src[1] : mul->src[0];
                        // the other src must either be weights or already processed
                        if (!(other->op == GGML_OP_NONE || used_node_set.find(other) != used_node_set.end())) {
                            continue;
                        }
                        if (!ggml_vk_can_fuse_unary_mul(graph, j, k)) {
                            continue;
                        }
                        current_set.push_back(k);
                        used[k] = true;
                        break;
                    }
                }
            }
        }
        // Second pass grabs view nodes.
        // Skip this if it would break a fusion optimization (don't split up add->rms_norm or add->add).
        if (graph->nodes[current_set.back()]->op != GGML_OP_ADD) {
            for (int j = first_unused+1; j < std::min(first_unused + NUM_TO_CHECK, graph->n_nodes); ++j) {
                if (used[j]) {
                    continue;
                }
                if (!is_empty(graph->nodes[j])) {
                    continue;
                }
                bool ok = true;
                for (int c = first_unused; c < j; ++c) {
                    bool c_in_current_set = std::find(current_set.begin(), current_set.end(), c) != current_set.end();
                    // skip views whose srcs haven't been processed.
                    if (!used[c] &&
                        is_src_of(graph->nodes[j], graph->nodes[c]) &&
                        !c_in_current_set) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    current_set.push_back(j);
                }
            }
        }

        // Push the current set into new_order
        for (auto c : current_set) {
            new_order.push_back(graph->nodes[c]);
            used_node_set.insert(graph->nodes[c]);
            used[c] = true;
        }
        while (first_unused < graph->n_nodes && used[first_unused]) {
            first_unused++;
        }
    }
    // Replace the graph with the new order.
    for (int i = 0; i < graph->n_nodes; ++i) {
        graph->nodes[i] = new_order[i];
    }
}

static void ggml_backend_vk_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    VK_LOG_DEBUG("ggml_backend_vk_event_record(backend=" << backend << ", event=" << event << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    vk_event *vkev = (vk_event *)event->context;

    ggml_vk_submit_transfer_ctx(ctx);

    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);
    auto* cmd_buf = compute_ctx->s->buffer; // retrieve pointer before it gets reset

    if (vkev->has_event) {
        // Move existing event into submitted
        vkev->events_submitted.push_back(vkev->event);
    }

    // Grab the next event and record it, create one if necessary
    if (vkev->events_free.empty()) {
        vkev->event = ctx->device->device.createEvent({});
    } else {
        vkev->event = vkev->events_free.back();
        vkev->events_free.pop_back();
    }

    vkev->has_event = true;

    ggml_vk_set_event(compute_ctx, vkev->event);

    vkev->tl_semaphore.value++;
    compute_ctx->s->signal_semaphores.push_back(vkev->tl_semaphore);
    ggml_vk_ctx_end(compute_ctx);

    ggml_vk_submit(compute_ctx, {});
    ctx->submit_pending = true;
    vkev->cmd_buffer = cmd_buf;
    vkev->cmd_buffer_use_counter = cmd_buf->use_counter;
    ctx->compute_ctx.reset();
}

static void ggml_backend_vk_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    VK_LOG_DEBUG("ggml_backend_vk_event_wait(backend=" << backend << ", event=" << event << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    vk_event *vkev = (vk_event *)event->context;

    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);

    if (vkev->has_event) {
        // Wait for latest event
        ggml_vk_wait_events(compute_ctx, { vkev->event });
    }
}

// TODO: enable async and synchronize
static ggml_backend_i ggml_backend_vk_interface = {
    /* .get_name                = */ ggml_backend_vk_name,
    /* .free                    = */ ggml_backend_vk_free,
    /* .set_tensor_async        = */ ggml_backend_vk_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_vk_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_vk_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_vk_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_vk_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_vk_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_vk_graph_compute,
    /* .event_record            = */ ggml_backend_vk_event_record,
    /* .event_wait              = */ ggml_backend_vk_event_wait,
    /* .graph_optimize          = */ ggml_vk_graph_optimize,
    /* .tensor_get_batch        = */ ggml_backend_vk_get_tensor_batch,
};
