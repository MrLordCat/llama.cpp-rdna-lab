#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_trace_state_enabled() {
    static const bool enabled = getenv("GGML_TRACE_CUDA_GRAPH_STATE") != nullptr;
    return enabled;
}

static bool ggml_cuda_graph_trace_diff_enabled() {
    static const bool enabled = getenv("GGML_TRACE_CUDA_GRAPH_DIFF") != nullptr;
    return enabled;
}

static int64_t ggml_cuda_host_stage_min_tokens();
static bool    ggml_cuda_host_stage_fa_whole(const ggml_tensor * node, int64_t min_tokens);

static bool ggml_cuda_graph_check_compability(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    GGML_UNUSED(cuda_ctx);

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
            continue;
        }

        if (ggml_cuda_xchg_is_apart(node)) {
            return false;  // R191: launches on two streams
        }

        // R213: the KV of this node comes from RAM as a whole. A direct run copies it ahead on a second stream into one
        // stage; captured, every layer would copy in line and into another scratch of that size. The launches a capture
        // saves are milliseconds, the copies are hundreds.
        if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]->buffer != nullptr &&
                ggml_backend_buft_is_cuda_host_direct(node->src[1]->buffer->buft) && ggml_cuda_host_stage_min_tokens() > 0 &&
                ggml_cuda_host_stage_fa_whole(node, ggml_cuda_host_stage_min_tokens())
#if defined(GGML_USE_HIP)
                && ggml_cuda_kvg_layer(*cuda_ctx, node) < 0  // R215: takes a few cells only
#endif
                ) {
            return false;
        }

        if (node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) {
            use_cuda_graph = false; // Split buffers are not supported by CUDA graph capture
            if (ggml_cuda_graph_trace_state_enabled()) {
                GGML_LOG_INFO("%s: incompatible reason=split-buffer node=%d op=%s name=%s\n",
                        __func__, i, ggml_op_name(node->op), node->name);
            }
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to split buffer\n", __func__);
#endif
        }

        // R173 P4: GGML_CUDA_DISK_GRAPHS=0 keeps graphs that read the disk tier out of capture (diagnostics)
        static const bool disk_graphs = [] {
            const char * v = getenv("GGML_CUDA_DISK_GRAPHS");
            return v == nullptr || atoi(v) != 0;
        }();
        if (!disk_graphs && node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_disk(node->src[0]->buffer->buft)) {
            use_cuda_graph = false;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            const int mmvq_mmid_max = get_mmvq_mmid_max_batch(node->src[0]->type, cc);
            // R173: the MMQ path is capture-safe, but capturing the 32/64-row draft-verify graphs was measured slower
            // on Windows HIP (verify +10 ms, ngram-v2 edit tasks -8.6%), so these graphs stay direct
            if (!ggml_is_quantized(node->src[0]->type) || node->ne[2] > mmvq_mmid_max) {
                // under these conditions, the mul_mat_id operation will need to synchronize the stream, so we cannot use CUDA graphs
                // TODO: figure out a way to enable for larger batch sizes, without hurting performance
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_trace_state_enabled()) {
                    GGML_LOG_INFO("%s: incompatible reason=mul-mat-id node=%d op=%s name=%s type=%s ne2=%lld mmvq_mmid_max=%d\n",
                            __func__, i, ggml_op_name(node->op), node->name,
                            ggml_type_name(node->src[0]->type), (long long) node->ne[2], mmvq_mmid_max);
                }
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // Keying by the nodes[0] pointer is unstable: the scheduler's split-graph
    // node storage can move between runs, minting a fresh (never-warmed)
    // cuda-graph slot every decode — observed on speculative verify batches,
    // where every round then pays full per-node launch overhead (~150ms for a
    // 3.8k-node graph on Windows/ROCm) instead of a graph replay. Key by a
    // stable shape fingerprint instead; collisions are safe (the property diff
    // check forces a re-capture when the actual graph differs).
    uint64_t h = 1469598103934665603ULL; // FNV-1a offset basis
    auto mix = [&h](const void * data, size_t n) {
        const unsigned char * p = (const unsigned char *) data;
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    };

    const int32_t n_nodes = cgraph->n_nodes;
    mix(&n_nodes, sizeof(n_nodes));
    if (n_nodes > 0) {
        const ggml_tensor * first = cgraph->nodes[0];
        const int32_t op_f = (int32_t) first->op;
        mix(&op_f, sizeof(op_f));
        mix(first->name, strnlen(first->name, GGML_MAX_NAME));
        mix(first->ne, sizeof(first->ne));
        // tensor DATA address (not the node struct address): stable while the
        // graph result is reused, and distinguishes structurally identical
        // graphs that live in different compute buffers (e.g. the PP and TG
        // result objects) so they don't churn a shared slot.
        mix(&first->data, sizeof(first->data));

        const ggml_tensor * last = cgraph->nodes[n_nodes - 1];
        const int32_t op_l = (int32_t) last->op;
        mix(&op_l, sizeof(op_l));
        mix(last->name, strnlen(last->name, GGML_MAX_NAME));
        mix(last->ne, sizeof(last->ne));
        mix(&last->data, sizeof(last->data));
    }

    return (const void *) (uintptr_t) h;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;
    bool diff_logged = false;
    const bool trace_diff = ggml_cuda_graph_trace_diff_enabled();

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    const int old_n_nodes = (int) graph->node_props.size();

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if (old_n_nodes != cgraph->n_nodes) {
        if (trace_diff) {
            GGML_LOG_INFO("%s: graph-diff key=%p uid=%zu reason=node-count old=%d new=%d\n",
                    __func__, graph_key, cgraph->uid, old_n_nodes, cgraph->n_nodes);
            diff_logged = true;
        }
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        const bool prop_changed = i >= old_n_nodes || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0;
        if (prop_changed) {
            if (trace_diff && !diff_logged) {
                const auto & old_prop = graph->node_props[i];
                GGML_LOG_INFO(
                        "%s: graph-diff key=%p uid=%zu reason=node-prop node=%d op=%s name=%s "
                        "old_data=%p new_data=%p old_ne=(%lld,%lld,%lld,%lld) new_ne=(%lld,%lld,%lld,%lld) "
                        "old_nb=(%zu,%zu,%zu,%zu) new_nb=(%zu,%zu,%zu,%zu)\n",
                        __func__, graph_key, cgraph->uid, i, ggml_op_name(cgraph->nodes[i]->op), cgraph->nodes[i]->name,
                        old_prop.node.data, prop.node.data,
                        (long long) old_prop.node.ne[0], (long long) old_prop.node.ne[1],
                        (long long) old_prop.node.ne[2], (long long) old_prop.node.ne[3],
                        (long long) prop.node.ne[0], (long long) prop.node.ne[1],
                        (long long) prop.node.ne[2], (long long) prop.node.ne[3],
                        (size_t) old_prop.node.nb[0], (size_t) old_prop.node.nb[1],
                        (size_t) old_prop.node.nb[2], (size_t) old_prop.node.nb[3],
                        (size_t) prop.node.nb[0], (size_t) prop.node.nb[1],
                        (size_t) prop.node.nb[2], (size_t) prop.node.nb[3]);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (old_prop.node_src_data_ptrs[j] != prop.node_src_data_ptrs[j] ||
                            memcmp(old_prop.node_src_ne[j], prop.node_src_ne[j], sizeof(prop.node_src_ne[j])) != 0 ||
                            memcmp(old_prop.node_src_nb[j], prop.node_src_nb[j], sizeof(prop.node_src_nb[j])) != 0) {
                        GGML_LOG_INFO(
                                "%s: graph-diff-src key=%p uid=%zu node=%d src=%d "
                                "old_data=%p new_data=%p old_ne=(%lld,%lld,%lld,%lld) new_ne=(%lld,%lld,%lld,%lld) "
                                "old_nb=(%zu,%zu,%zu,%zu) new_nb=(%zu,%zu,%zu,%zu)\n",
                                __func__, graph_key, cgraph->uid, i, j,
                                old_prop.node_src_data_ptrs[j], prop.node_src_data_ptrs[j],
                                (long long) old_prop.node_src_ne[j][0], (long long) old_prop.node_src_ne[j][1],
                                (long long) old_prop.node_src_ne[j][2], (long long) old_prop.node_src_ne[j][3],
                                (long long) prop.node_src_ne[j][0], (long long) prop.node_src_ne[j][1],
                                (long long) prop.node_src_ne[j][2], (long long) prop.node_src_ne[j][3],
                                (size_t) old_prop.node_src_nb[j][0], (size_t) old_prop.node_src_nb[j][1],
                                (size_t) old_prop.node_src_nb[j][2], (size_t) old_prop.node_src_nb[j][3],
                                (size_t) prop.node_src_nb[j][0], (size_t) prop.node_src_nb[j][1],
                                (size_t) prop.node_src_nb[j][2], (size_t) prop.node_src_nb[j][3]);
                        break;
                    }
                }
                diff_logged = true;
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// R200: HIP turns a captured graph into commands (1.2 us per kernel) only after the work before it has ended, so the device
// idles 0.2 ms at the start of each. Single launches it turns into commands at once, also behind running work. The same
// kernels with the same arguments then come from the nodes of the graph, 0.45 us of host time each.
// The submissions are cut here too: the first after few kernels, so that an idle device starts while the rest is launched,
// and the others before HIP cuts by itself (129 kernels), wherever that is. Behind a kernel of more than 20 us the device
// needs 70-90 us to go on with the next submission, behind a short one 0-10 us: hence the empty kernel.
// GGML_HIP_GRAPH_REPLAY=N: the longest graph in kernels, 0 = never
static bool ggml_cuda_graph_replay(ggml_backend_cuda_context & ctx, ggml_cuda_graph & graph) {
#if defined(GGML_USE_HIP)
    static const size_t n_max = [] {
        const char * env = getenv("GGML_HIP_GRAPH_REPLAY");
        return env ? (size_t) std::max(0, atoi(env)) : (size_t) 2048;
    }();
    constexpr size_t N_FIRST = 40;
    constexpr size_t N_EACH  = 100;
    constexpr size_t N_LAST  = 8;  // fewer go with the ones before them
    if (n_max == 0 || !graph.chunk_graphs.empty()) {
        return false;
    }
    if (!graph.launches_known) {
        graph.launches_known = true;
        size_t n = 0;
        CUDA_CHECK(hipGraphGetNodes(graph.graph, nullptr, &n));
        if (n == 0 || n > n_max) {
            return false;
        }
        std::vector<hipGraphNode_t>      nodes(n);
        std::vector<hipKernelNodeParams> launches(n);
        CUDA_CHECK(hipGraphGetNodes(graph.graph, nodes.data(), &n));
        for (size_t i = 0; i < n; ++i) {
            // a chain of kernels, nothing else
            hipGraphNodeType type;
            size_t           n_dep = 0;
            CUDA_CHECK(hipGraphNodeGetType(nodes[i], &type));
            CUDA_CHECK(hipGraphNodeGetDependencies(nodes[i], nullptr, &n_dep));
            hipGraphNode_t dep = nullptr;
            if (n_dep == 1) {
                CUDA_CHECK(hipGraphNodeGetDependencies(nodes[i], &dep, &n_dep));
            }
            if (type != hipGraphNodeTypeKernel || n_dep != (i > 0 ? 1u : 0u) || (i > 0 && dep != nodes[i - 1])) {
                GGML_LOG_DEBUG("%s: node %zu of %zu (type %d) is not a kernel behind the one before it\n", __func__, i, n, (int) type);
                return false;
            }
            CUDA_CHECK(hipGraphKernelNodeGetParams(nodes[i], &launches[i]));
            if (launches[i].kernelParams == nullptr || launches[i].extra != nullptr) {
                // R202: a kernel of rocBLAS (GEMM) has its arguments in one buffer and its grid in threads
                GGML_LOG_DEBUG("%s: node %zu of %zu is a kernel of a module\n", __func__, i, n);
                return false;
            }
        }
        graph.launches = std::move(launches);
    }
    const size_t n = graph.launches.size();
    if (n == 0) {
        return false;
    }
    const cudaStream_t stream = ctx.stream();
    size_t             cut    = ctx.gated ? N_EACH : N_FIRST;
    for (size_t i = 0; i < n; ++i) {
        const auto & k = graph.launches[i];
        CUDA_CHECK(hipLaunchKernel(k.func, k.gridDim, k.blockDim, k.kernelParams, k.sharedMemBytes, stream));
        if (i + 1 == cut && n - cut >= N_LAST) {
            ggml_cuda_submit_behind_pad(stream);
            cut += N_EACH;
        }
    }
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(graph);
    return false;
#endif
}
static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

// D171 / TOOLING_PLAN 3.1: GGML_CUDA_FUSION_SKIP=NAME[,NAME...] keeps the listed fusions unfused, so a quality
// gate can compare a model's output with fusions on and off bit for bit. A name matches every fusion whose name
// STARTS with it (TOPK_MOE, MMVQ_, SCALE_, HC_); empty or unset skips nothing. A skipped fusion behaves exactly
// as if its pattern did not match: its nodes take the normal unfused path. The existing switches keep working:
// GGML_CUDA_DISABLE_FUSION=1 turns every fusion off and the per-fusion variables named below still turn their
// one fusion off as before. Composite fusions validate their sub-chains with ggml_cuda_can_fuse and are refused
// when one of those names is skipped (HC_SEG and HC_SPLIT need HC_POST_GATE, RMS_NORM_MUL and SCALE_SILU;
// NORM_GATE needs RMS_NORM_MUL; CONV_STATE drops the SSM_CONV_SILU / SSM_CONV_BIAS_SILU tail).
// Names and where they live (ggml/src/ggml-cuda/runtime/runtime_graph.inc unless noted):
//   MULTI_ADD              try_fuse: chain of ADD nodes in one add kernel (ggml_cuda_op_fused_add)
//   MULTI_MUL              try_fuse: chain of MUL nodes in one mul kernel (ggml_cuda_op_fused_mul)
//   MMVQ_GLU_BIAS          try_fuse: MUL_MAT[_ID] + bias gate & up + GLU in one MMVQ launch (5 nodes)
//   MMF_GLU_BIAS           try_fuse: the same pattern in one MMVF launch (5 nodes)
//   MMVQ_GLU               try_fuse: MUL_MAT[_ID] gate & up + GLU in one MMVQ launch (3 nodes)
//   MMF_GLU                try_fuse: the same pattern in one MMVF launch (3 nodes)
//   MMVQ_BIAS              try_fuse: MUL_MAT[_ID] + bias ADD[_ID] in one MMVQ launch (2 nodes)
//   MMF_BIAS               try_fuse: the same pattern in one MMVF launch (2 nodes)
//   QKV_STORE              ggml_cuda_try_qkv_store_fuse: QK-norm, RoPE and the cache rows of K and V for one token (R191)
//   MMVQ_SET               ggml_cuda_try_mmvq_set_fuse: up to 6 x MUL_MAT(q8_0 / q6_K) with one src1 of one row (R191)
//   MMVQ_SET_ROWS          the same with 2 to 4 rows (R234)
//   MMVQ_SET_CONCAT        in either: two CONCATs that join three of the products (R234)
//   XCHG_NORM              ggml_cuda_xchg_norm_match / try_fuse: XCHG(SUM) [-> RMS_NORM -> MUL] -> ADD -> RMS_NORM -> MUL (R191, R192)
//   RMS_NORM_MUL_ADD       ggml_cuda_can_fuse / try_fuse: RMS_NORM -> MUL -> ADD (ggml_cuda_op_rms_norm_fused_add)
//   RMS_NORM_MUL           ggml_cuda_can_fuse / try_fuse: RMS_NORM -> MUL (ggml_cuda_op_rms_norm_fused)
//   SSM_CONV_BIAS_SILU     ggml_cuda_can_fuse / try_fuse: SSM_CONV -> ADD -> SILU (ggml_cuda_op_ssm_conv)
//   SSM_CONV_SILU          ggml_cuda_can_fuse / try_fuse: SSM_CONV -> SILU (ggml_cuda_op_ssm_conv)
//   SILU_MUL               ggml_cuda_can_fuse / try_fuse: UNARY(SILU) -> MUL (ggml_cuda_op_unary_mul)
//   SIGMOID_MUL            ggml_cuda_can_fuse / try_fuse: UNARY(SIGMOID) -> MUL (ggml_cuda_op_unary_mul)
//   SOFTPLUS_MUL           ggml_cuda_can_fuse / try_fuse: UNARY(SOFTPLUS) -> MUL (ggml_cuda_op_unary_mul)
//   RELU_SQR               ggml_cuda_can_fuse / try_fuse: UNARY(RELU) -> SQR (ggml_cuda_op_relu_sqr)
//   HC_POST_GATE           ggml_cuda_can_fuse / try_fuse: SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST
//   SCALE_TANH_SCALE       ggml_cuda_can_fuse / try_fuse: SCALE -> TANH -> SCALE softcap (ggml_cuda_op_softcap)
//   SOFTCAP_RELU_SQR       try_fuse (R246): the same with RELU -> SQR behind it (ggml_cuda_op_softcap_relu_sqr)
//   HC_STREAMS_TWO         ggml_cuda_try_hc_streams_fuse (R246): the second read of the streams in the same launch
//   PROMPT_SOFTCAP         ggml_cuda_try_dense_prompt_softcap (R249): MUL_MAT with the SOFTCAP_RELU_SQR behind it, GGML_CUDA_PROMPT_HALF
//   HC_STREAMS_HALF        ggml_cuda_prompt_half (R249): an input read from the streams as f16, GGML_CUDA_PROMPT_HALF
//   SCALE_SILU             ggml_cuda_can_fuse / try_fuse: SCALE -> SILU (ggml_cuda_op_unary_scaled)
//   SCALE_SIGMOID          ggml_cuda_can_fuse / try_fuse: SCALE -> SIGMOID (ggml_cuda_op_unary_scaled)
//   ROPE_VIEW_SET_ROWS     ggml_cuda_should_fuse_rope_set_rows / try_fuse: ROPE(NORMAL/NEOX) -> VIEW -> SET_ROWS
//   MROPE_SET_ROWS         the same for MROPE/IMROPE, opt-in GGML_ROCM_FUSE_MROPE_SET_ROWS
//   TOPK_MOE_EARLY_SOFTMAX try_fuse: softmax first; suffixes _NORM, _BIAS, _SCALE name the fused tail
//   TOPK_MOE_SIGMOID       try_fuse: sigmoid gating; suffixes _NORM, _BIAS, _SCALE name the fused tail
//   TOPK_MOE_LATE_SOFTMAX  try_fuse: argsort first (gpt-oss), softmax after GET_ROWS
//   HC_SEG                 ggml_cuda_hc_seg_try (R172 K10): decode hc segment as one kernel, GGML_CUDA_HC_SEG=1
//   HC_SPLIT               ggml_cuda_try_hc_split_fuse (R172 K18): hc segment in three launches, GGML_CUDA_HC_SPLIT
//   DENSE_PROMPT_SHEXP, DENSE_PROMPT_GATED, DENSE_PROMPT_L2   ggml_cuda_try_dense_prompt (R196): the shared expert, the
//                          gated output of a GDN or attention layer and the l2 norm of q and k in a prompt batch,
//                          GGML_CUDA_DENSE_PROMPT
//   HC_PROMPT              ggml_cuda_try_hc_prompt (R196): the hc segment of a prompt batch in three launches with f16
//                          activations, GGML_CUDA_HC_PROMPT
//   CONV_PROMPT            ggml_cuda_try_conv_prompt_fuse (R194): the same nodes of a prompt batch, without the
//                          transposed window, GGML_CUDA_CONV_PROMPT_FUSE
//   MOE_PROMPT             ggml_cuda_try_moe_prompt (R196): all matmuls of the experts of a prompt batch and their sum,
//                          GGML_CUDA_MOE_PROMPT
//   MOE_PROMPT_SUM         ggml_cuda_try_moe_prompt_sum_fuse (R194): router weights and sum of the experts of a prompt
//                          batch, GGML_CUDA_MOE_PROMPT_SUM
//   CONV_STATE             ggml_cuda_try_conv_state_fuse (R172 K19): CONCAT + state CPY + SSM_CONV [+ SILU],
//                          GGML_CUDA_CONV_STATE_FUSE
//   NORM_GATE              ggml_cuda_try_norm_gate_fuse (R172 K20): RMS_NORM -> MUL -> SIGMOID -> MUL,
//                          GGML_CUDA_NORM_GATE_FUSE
//   HC_STREAMS             ggml_cuda_try_hc_streams_fuse (R189): write, mix, read and norm of the NemoChonk streams,
//                          GGML_CUDA_HC_STREAMS_FUSE
//   GDP_INPUTS, GDP_GATES, GDP_OUTPUT  ggml_cuda_try_gdp_fuse (R189): the small operations around the delta net of
//                          NemoChonk, GGML_CUDA_GDP_FUSE
//   GDP_PROMPT             ggml_cuda_try_gdp_prompt_fuse (R242): q, k or u of a prompt from the matmul on, GGML_CUDA_GDP_PROMPT
//   MULTI_CPY              ggml_cuda_try_multi_cpy_fuse (R189): neighbouring small copies, GGML_CUDA_MULTI_CPY_FUSE
//   ROUTER_GATE            ggml_cuda_try_router_gate_fuse (R172 K21): router and shared-expert gate matvecs in
//                          one launch, GGML_CUDA_ROUTER_GATE_FUSE
//   MOE_TAIL_SUM           ggml_cuda_try_moe_sum_fuse (R172 K16 F1): routed down matmul + weights + sum as
//                          MMVQ epilogue, GGML_CUDA_MOE_TAIL_FUSE
//   MOE_TAIL_GATE_ADD      ggml_cuda_try_gate_add_fuse (R172 K16 F2): shared-expert matmul + gate sigmoid +
//                          residual as MMVQ epilogue, GGML_CUDA_MOE_TAIL_FUSE
//   GDN_PAIR               try_fuse (G10): paired ssm_alpha + ssm_beta f32 matvecs, GGML_ROCM_GDN_PAIR=1
//   GDN_PROLOGUE           ggml_cuda_gdn_prologue_build (R172 K7): q/k L2 norm, g, beta inside the GDN kernel,
//                          GGML_CUDA_GDN_PROLOGUE
//   GDN_STATE_CPY          ggml_cuda_gdn_state_cpy_build (R172 K11): GDN writes its final state into its CPY
//                          destination, GGML_CUDA_GDN_STATE_FUSE
//   LI_KEYS                ggml_cuda_li_keys_gather / _read (R250): in prompts GET_ROWS copies the q8_0 keys for the f16 indexer kernel
//   LI_GATHER              ggml_cuda_li_gather_build (R172 G5): indexer reads key cache rows by index, GET_ROWS
//                          skipped, GGML_CUDA_LI_GATHER_FUSE
// GGML_CUDA_FUSION_TRACE=1 logs "GGML_CUDA_FUSION_TRACE: <NAME>" once per fusion name when first applied.
static bool ggml_cuda_fusion_skipped(const char * name) {
    static const std::vector<std::string> skip = [] {
        std::vector<std::string> v;
        if (const char * e = getenv("GGML_CUDA_FUSION_SKIP")) {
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

// logs a fusion the first time it is applied in the process; nothing when GGML_CUDA_FUSION_TRACE is unset
static void ggml_cuda_fusion_trace(const char * name) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_FUSION_TRACE");
        return v != nullptr && atoi(v) != 0;
    }();
    if (!enabled || name == nullptr) {
        return;
    }
    static std::mutex mtx;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen.insert(name).second) {
        GGML_LOG_INFO("GGML_CUDA_FUSION_TRACE: %s\n", name);
    }
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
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
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX) {
        return !ggml_cuda_fusion_skipped("ROPE_VIEW_SET_ROWS");
    }

    static const bool fuse_mrope = std::getenv("GGML_ROCM_FUSE_MROPE_SET_ROWS") != nullptr;
    return fuse_mrope && (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) &&
           !ggml_cuda_fusion_skipped("MROPE_SET_ROWS");
}

static const char * ggml_cuda_rope_set_rows_fusion_name(const ggml_tensor * rope) {
    const int mode = ((const int32_t *) rope->op_params)[2];
    return (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) ? "MROPE_SET_ROWS" : "ROPE_VIEW_SET_ROWS";
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(nodes[node_idx]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        args.sigmoid = true;
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// R233: a leaf in the compute buffer is a copy that the scheduler made, for example of experts in RAM. Its place is free after the last
// node that reads it, so the output of a later node may lie on it. That is right for the nodes one by one, but a fusion of them would
// still read the weights while it writes there.
static bool ggml_cuda_in_compute_buffer(const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != nullptr && ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing; D149: up to 4 rows
    // run in one block that loads every row before the first write (topk_moe_cuda barrier),
    // which covers MTP verify batches. GGML_CUDA_TOPK_MOE_ALIAS_ROWS=1 restores the old limit.
    static const int64_t topk_alias_rows = [] {
        const char * env = getenv("GGML_CUDA_TOPK_MOE_ALIAS_ROWS");
        return env ? (int64_t) std::max(1, atoi(env)) : (int64_t) 4;
    }();
    if (ggml_nrows(cgraph->nodes[node_idx]) <= std::min<int64_t>(topk_alias_rows, 4) && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // leaves outside the compute buffer (weights, KV) keep their place. The case of the others was found by
                // stew675 (llama-cpp-rdna-boosts, issue #287, MIT)
                if (!src || (src->op == GGML_OP_NONE && !ggml_cuda_in_compute_buffer(src))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            return true;
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops)) {
        if (ggml_cuda_fusion_skipped("HC_POST_GATE")) {
            return false;
        }
        // R172: GGML_CUDA_HC_POST_FUSE_TRACE=N explains the first N rejected chains
        static int trace_left = [] {
            const char * v = getenv("GGML_CUDA_HC_POST_FUSE_TRACE");
            return v ? atoi(v) : 0;
        }();
        const char * why = nullptr;
        bool ok = false;
        if (node_idx + 3 >= cgraph->n_nodes || cgraph->nodes[node_idx]->op != GGML_OP_SCALE ||
                cgraph->nodes[node_idx + 1]->op != GGML_OP_UNARY || cgraph->nodes[node_idx + 2]->op != GGML_OP_SCALE ||
                cgraph->nodes[node_idx + 3]->op != GGML_OP_DSV4_HC_POST) {
            return false;
        }
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
            why = "subgraph (an intermediate has another user or is an output)";
        } else {
            const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
            const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
            const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

            // the chain must feed hc_post->src[2]; a bias on either scale is not handled
            if (!ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}})) {
                why = "edges";
            } else if (!(ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
                    ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
                    scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(scale_in->src[0], scale_out))) {
                why = "op params, types or shapes";
            } else {
                // the attention-side chains of qwen4exp land here: the raw post weights die at the first SCALE,
                // so hc_post may get their bytes (R172 4k: fusing them anyway with deferred writes was neutral)
                int out_nodes[] = { node_idx + 3 };
                ok = ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
                if (!ok) {
                    why = "memory ranges (the output overlaps an input of the chain)";
                }
            }
        }
        if (!ok && trace_left > 0) {
            trace_left--;
            char uses[96];
            snprintf(uses, sizeof(uses), "uses %d/%d/%d, output flags %d/%d/%d",
                    ggml_node_get_use_count(cgraph, node_idx), ggml_node_get_use_count(cgraph, node_idx + 1),
                    ggml_node_get_use_count(cgraph, node_idx + 2),
                    (cgraph->nodes[node_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0,
                    (cgraph->nodes[node_idx + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0,
                    (cgraph->nodes[node_idx + 2]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
            GGML_LOG_INFO("%s: hc_post gate chain at %s not fused: %s (%s)\n", __func__, cgraph->nodes[node_idx + 3]->name,
                    why, uses);
        }
        return ok;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        if (ggml_cuda_fusion_skipped(ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD ? "RMS_NORM_MUL_ADD" : "RMS_NORM_MUL")) {
            return false;
        }
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    // R172 (D165 G1 on Vulkan): scale -> silu/sigmoid, the qwen4exp hc branches. The longer chains
    // that start with a SCALE (the 4-node hc_post gate, softcap) are matched before this one in the
    // dispatch, so this pair only takes what they leave. GGML_CUDA_G1_FUSION=0 turns it off.
    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID)) {
        if (ggml_cuda_fusion_skipped(unary_ops.begin()[0] == GGML_UNARY_OP_SILU ? "SCALE_SILU" : "SCALE_SIGMOID")) {
            return false;
        }
        static const bool g1_fusion = [] {
            const char * v = getenv("GGML_CUDA_G1_FUSION");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (!g1_fusion) {
            return false;
        }

        const ggml_tensor * scale = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx + 1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }
        if (scale->type != GGML_TYPE_F32 || scale->src[0]->type != GGML_TYPE_F32 || unary->type != GGML_TYPE_F32) {
            return false;
        }
        // the unary kernel walks elements, so the source has to be fully contiguous
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(unary)) {
            return false;
        }
        if (unary->src[0] != scale) {
            return false;
        }
        // Decode shapes only. What this fusion saves is one dispatch and one pass over a small
        // tensor; on the prompt shapes (a thousand times larger, bandwidth-bound) it measured as a
        // loss - 3.5% to 4% of a 64K prompt - for the same 1% of decode (R172 section 4c).
        if (ggml_nelements(scale) > GGML_CUDA_SCALE_UNARY_FUSE_MAX_ELEMENTS) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        if (ggml_cuda_fusion_skipped("SSM_CONV_SILU")) {
            return false;
        }
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        if (ggml_cuda_fusion_skipped("SSM_CONV_BIAS_SILU")) {
            return false;
        }
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        if (ggml_cuda_fusion_skipped(unary_ops.begin()[0] == GGML_UNARY_OP_SILU ? "SILU_MUL" :
                                     unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID ? "SIGMOID_MUL" : "SOFTPLUS_MUL")) {
            return false;
        }
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        if (ggml_cuda_fusion_skipped("RELU_SQR")) {
            return false;
        }
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        if (ggml_cuda_fusion_skipped("SCALE_TANH_SCALE")) {
            return false;
        }
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// R172 K7: nodes the decode GDN kernel computes itself (ggml_cuda_gdn_prologue_host). The chain is not contiguous
// (the beta/alpha matmul sits between its nodes), so ggml_cuda_try_fuse cannot see it; a plan is built for each
// evaluation instead. GGML_CUDA_GDN_PROLOGUE=0 disables it; GGML_CUDA_GDN_PROLOGUE_VERIFY=1 still launches the
// replaced nodes and has the kernel compare its values with theirs bit for bit (logged, needs
// GGML_HIP_DISABLE_GRAPHS=1 to see the counts).
struct ggml_cuda_gdn_prologue_plan {
    bool                                     any = false;
    std::vector<uint8_t>                     absorbed;  // by node index: computed by a GDN kernel, not launched
    std::vector<int>                         gdn;       // by node index: entry of `pro`, -1 for none
    std::vector<ggml_cuda_gdn_prologue_host> pro;
    // R172 K11 (ggml_cuda_gdn_state_cpy_build): by node index, empty when nothing is fused
    std::vector<float *>                     state_out;  // GDN: write the state here (its CPY's destination)
    std::vector<uint8_t>                     state_cpy;  // CPY: written by its GDN, not launched
};

static int ggml_cuda_gdn_use_count(const ggml_cgraph * cg, const ggml_tensor * t) {
    if (cg->visited_hash_set.size == 0 || cg->use_counts == nullptr) {
        return -1;
    }
    const size_t h = ggml_hash_find(&cg->visited_hash_set, t);
    if (h == GGML_HASHSET_FULL || !ggml_bitset_get(cg->visited_hash_set.used, h)) {
        return -1;
    }
    return cg->use_counts[h];
}

// an f32 intermediate with exactly one consumer in the whole graph and not a graph output
static bool ggml_cuda_gdn_single_use(const ggml_cgraph * cg, const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
           ggml_cuda_gdn_use_count(cg, t) == 1;
}

static bool ggml_cuda_gdn_f32_vec(const ggml_tensor * t, int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n && t->data != nullptr;
}

static bool ggml_cuda_gdn_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_NONE || ggml_is_empty(t);
}

static bool ggml_cuda_gdn_prologue_match(const ggml_cgraph * cg, int gi, ggml_cuda_gdn_prologue_host & p,
        const ggml_tensor * (&abs)[8], int & n_abs) {
    const ggml_tensor * G = cg->nodes[gi];
    if (!ggml_cuda_gdn_prologue_supported(G)) {
        return false;
    }
    const int64_t H = G->src[2]->ne[1];
    n_abs = 0;

    // q, k: SCALE(RMS_NORM(raw)), or R192: L2_NORM(raw)
    p.l2 = G->src[0] != nullptr && G->src[0]->op == GGML_OP_L2_NORM;
    auto l2 = [&](const ggml_tensor * s, const ggml_tensor *& raw, float & eps, float & sc, float & b) {
        if (p.l2) {
            if (s == nullptr || s->op != GGML_OP_L2_NORM || !ggml_cuda_gdn_single_use(cg, s) || !ggml_is_contiguous(s)) {
                return false;
            }
            raw = s->src[0];
            if (raw == nullptr || raw->type != GGML_TYPE_F32 || raw->nb[0] != sizeof(float) || raw->ne[0] != 128 ||
                    !ggml_are_same_shape(raw, s) || raw->data == nullptr) {
                return false;
            }
            memcpy(&eps, (const float *) s->op_params + 0, sizeof(float));
            abs[n_abs++] = s;  // twice: the places in abs have a meaning
            abs[n_abs++] = s;
            return true;
        }
        if (s == nullptr || s->op != GGML_OP_SCALE || !ggml_cuda_gdn_single_use(cg, s) || !ggml_is_contiguous(s)) {
            return false;
        }
        const ggml_tensor * r = s->src[0];
        if (r == nullptr || r->op != GGML_OP_RMS_NORM || !ggml_cuda_gdn_single_use(cg, r) || !ggml_is_contiguous(r)) {
            return false;
        }
        raw = r->src[0];
        if (raw == nullptr || raw->type != GGML_TYPE_F32 || raw->nb[0] != sizeof(float) || raw->ne[0] != 128 ||
                !ggml_are_same_shape(raw, r) || raw->data == nullptr) {
            return false;
        }
        memcpy(&eps, (const float *) r->op_params + 0, sizeof(float));
        memcpy(&sc,  (const float *) s->op_params + 0, sizeof(float));
        memcpy(&b,   (const float *) s->op_params + 1, sizeof(float));
        abs[n_abs++] = s;
        abs[n_abs++] = r;
        return true;
    };
    if (!l2(G->src[0], p.q_raw, p.eps_q, p.scale_q, p.bias_q) || !l2(G->src[1], p.k_raw, p.eps_k, p.scale_k, p.bias_k) ||
            !ggml_are_same_shape(p.q_raw, p.k_raw) || !ggml_are_same_stride(p.q_raw, p.k_raw)) {
        return false;
    }

    // g: [RESHAPE] MUL(SOFTPLUS(ADD(alpha, dt)), a)
    const ggml_tensor * g = G->src[3];
    while (g != nullptr && g->op == GGML_OP_RESHAPE && ggml_cuda_gdn_single_use(cg, g)) {
        g = g->src[0];
    }
    if (g == nullptr || g->op != GGML_OP_MUL || !ggml_cuda_gdn_single_use(cg, g) || !ggml_cuda_gdn_f32_vec(g, H)) {
        return false;
    }
    const ggml_tensor * u = g->src[0];
    const ggml_tensor * a = g->src[1];
    if (u == nullptr || u->op != GGML_OP_UNARY) {
        std::swap(u, a);
    }
    if (u == nullptr || u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SOFTPLUS ||
            !ggml_cuda_gdn_single_use(cg, u) || !ggml_cuda_gdn_f32_vec(u, H) || !ggml_cuda_gdn_f32_vec(a, H) ||
            !ggml_are_same_shape(u, a)) {
        return false;
    }
    const ggml_tensor * ad = u->src[0];
    if (ad == nullptr || ad->op != GGML_OP_ADD || !ggml_cuda_gdn_single_use(cg, ad) || !ggml_cuda_gdn_f32_vec(ad, H) ||
            !ggml_cuda_gdn_f32_vec(ad->src[0], H) || !ggml_cuda_gdn_f32_vec(ad->src[1], H) ||
            !ggml_are_same_shape(ad->src[0], ad) || !ggml_are_same_shape(ad->src[1], ad)) {
        return false;
    }
    p.alpha = ad->src[0];
    p.dt    = ad->src[1];
    p.a     = a;
    p.g_ref = g;
    abs[n_abs++] = g;
    abs[n_abs++] = u;
    abs[n_abs++] = ad;

    // beta: SIGMOID(raw)
    const ggml_tensor * b = G->src[4];
    if (b == nullptr || b->op != GGML_OP_UNARY || ggml_get_unary_op(b) != GGML_UNARY_OP_SIGMOID ||
            !ggml_cuda_gdn_single_use(cg, b) || !ggml_cuda_gdn_f32_vec(b, H) || !ggml_cuda_gdn_f32_vec(b->src[0], H)) {
        return false;
    }
    p.beta  = b->src[0];
    p.b_ref = b;
    p.q_ref = G->src[0];
    p.k_ref = G->src[1];
    abs[n_abs++] = b;
    return true;
}

static void ggml_cuda_gdn_prologue_build(const ggml_cgraph * cg, ggml_cuda_gdn_prologue_plan & plan, bool verify,
        unsigned int * bad) {
    plan.any = false;
    plan.pro.clear();
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_GDN_PROLOGUE");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!enabled || disable_fusion || ggml_cuda_fusion_skipped("GDN_PROLOGUE")) {
        return;
    }
    // GGML_CUDA_GDN_PROLOGUE_TRACE=N: explain the first N evaluations (why a GDN got no prologue, how many did)
    static int trace_left = [] {
        const char * v = getenv("GGML_CUDA_GDN_PROLOGUE_TRACE");
        return v ? atoi(v) : 0;
    }();
    const bool trace = trace_left > 0;
    if (trace) {
        trace_left--;
    }
    constexpr int window = 96;  // the chain sits within a few dozen nodes before its GDN
    for (int gi = 0; gi < cg->n_nodes; gi++) {
        if (cg->nodes[gi]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        ggml_cuda_gdn_prologue_host p;
        const ggml_tensor * abs[8];
        int n_abs = 0;
        if (!ggml_cuda_gdn_prologue_match(cg, gi, p, abs, n_abs)) {
            if (trace && ggml_cuda_gdn_prologue_supported(cg->nodes[gi])) {
                GGML_LOG_INFO("%s: %s: the input chain does not match (q %s, k %s, g %s, beta %s)\n", __func__,
                        cg->nodes[gi]->name, ggml_op_desc(cg->nodes[gi]->src[0]), ggml_op_desc(cg->nodes[gi]->src[1]),
                        ggml_op_desc(cg->nodes[gi]->src[3]), ggml_op_desc(cg->nodes[gi]->src[4]));
            }
            continue;
        }
        // every replaced node must be in this graph, before the GDN
        int idx[8];
        bool found = true;
        for (int k = 0; k < n_abs && found; k++) {
            idx[k] = -1;
            for (int j = gi - 1; j >= 0 && j >= gi - window; j--) {
                if (cg->nodes[j] == abs[k]) {
                    idx[k] = j;
                    break;
                }
            }
            found = idx[k] >= 0;
        }
        if (!found) {
            if (trace) {
                GGML_LOG_INFO("%s: %s: a replaced node is not within %d nodes before it\n", __func__, cg->nodes[gi]->name, window);
            }
            continue;
        }
        // the raw inputs are now read by the GDN, later than by the node that read them before: no node launched
        // between that reader and the GDN may write them (abs order: SCALE q, RMS_NORM q, SCALE k, RMS_NORM k, MUL,
        // SOFTPLUS, ADD, SIGMOID; the readers are RMS_NORM q, RMS_NORM k, ADD and SIGMOID)
        // R178: nor may the GDN itself: for the allocator the raw inputs are free by then, so its result can lie on
        // them, and one head would write what another one still reads
        const ggml_tensor * raws[4]   = { p.q_raw, p.k_raw, p.alpha, p.beta };
        const int           reader[4] = { idx[1], idx[3], idx[6], idx[7] };
        bool clobbered = false;
        for (int q = 0; q < 4 && !clobbered; q++) {
            const char * r0 = (const char *) raws[q]->data;
            const char * r1 = r0 + ggml_nbytes(raws[q]);
            for (int j = reader[q] + 1; j <= gi && !clobbered; j++) {
                const ggml_tensor * n = cg->nodes[j];
                bool replaced = false;
                for (int k = 0; k < n_abs; k++) {
                    replaced = replaced || idx[k] == j;
                }
                if (replaced || ggml_cuda_gdn_view_op(n) || n->data == nullptr) {
                    continue;
                }
                const char * n0 = (const char *) n->data;
                const char * n1 = n0 + ggml_nbytes(n);
                clobbered = n0 < r1 && r0 < n1;
                if (clobbered && trace) {
                    GGML_LOG_INFO("%s: %s writes %s, %d nodes before the GDN\n", __func__, n->name, raws[q]->name, gi - j);
                }
            }
        }
        if (clobbered) {
            if (trace) {
                GGML_LOG_INFO("%s: %s: a raw input is written before the GDN reads it\n", __func__, cg->nodes[gi]->name);
            }
            continue;
        }
        if (!plan.any) {
            plan.any = true;
            plan.absorbed.assign(cg->n_nodes, 0);
            plan.gdn.assign(cg->n_nodes, -1);
        }
        if (verify) {
            p.bad = bad;
        } else {
            for (int k = 0; k < n_abs; k++) {
                plan.absorbed[idx[k]] = 1;
            }
            p.q_ref = p.k_ref = p.g_ref = p.b_ref = nullptr;
        }
        plan.gdn[gi] = (int) plan.pro.size();
        plan.pro.push_back(p);
    }
    if (trace) {
        int n_gdn = 0;
        for (int gi = 0; gi < cg->n_nodes; gi++) {
            n_gdn += cg->nodes[gi]->op == GGML_OP_GATED_DELTA_NET;
        }
        GGML_LOG_INFO("%s: %d nodes, %d GDN, %zu with a prologue%s\n", __func__, cg->n_nodes, n_gdn, plan.pro.size(),
                verify ? " (verify)" : "");
    }
}

// R172 K11: GATED_DELTA_NET writes its final state straight into the destination of the CPY that copies it
// into the recurrent cache (Vulkan's GDN_STATE_CPY, D165 G1 step 2). The copy is one more launch and 4 MiB of
// traffic per decode GDN layer (2 MiB of state read and written). Every kernel thread reads its state elements
// first and writes the same elements last, so the destination may be the state source itself (in-place).
// Fused only when:
//  - the CPY is the next launched node and copies exactly the state rows of the GDN result to contiguous f32
//    memory of this device;
//  - nothing else in the graph reads those rows, and the GDN is not a graph output;
//  - no other input of the GDN (nor a raw input of its K7 prologue) overlaps the destination, and the state
//    source is the destination or disjoint from it.
// GGML_CUDA_GDN_STATE_FUSE=0 disables it; GGML_CUDA_GDN_STATE_TRACE=N explains the first N evaluations.
static int ggml_cuda_gdn_state_cpy_match(const ggml_cgraph * cg, int gi, int device,
        const ggml_cuda_gdn_prologue_host * pro, const char *& why) {
    const ggml_tensor * gdn = cg->nodes[gi];
    auto overlap = [](const void * p, size_t n, const void * q, size_t k) {
        return p != nullptr && q != nullptr && (const char *) p < (const char *) q + k && (const char *) q < (const char *) p + n;
    };
    if (gdn->type != GGML_TYPE_F32 || ((const int32_t *) gdn->op_params)[0] != 0 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            gdn->data == nullptr || gdn->src[2] == nullptr || gdn->src[5] == nullptr) {
        why = "keeps intermediate states, or is a graph output";
        return -1;
    }
    const ggml_tensor * v = gdn->src[2];
    const size_t state_offs  = (size_t) v->ne[0]*v->ne[1]*v->ne[2]*v->ne[3]*sizeof(float);
    const size_t state_bytes = (size_t) v->ne[0]*v->ne[0]*v->ne[1]*v->ne[3]*sizeof(float);
    if (ggml_nbytes(gdn) < state_offs + state_bytes) {
        why = "the result holds no state rows";
        return -1;
    }
    int ci = gi + 1;
    while (ci < cg->n_nodes && (ggml_cuda_gdn_view_op(cg->nodes[ci]) || (cg->nodes[ci]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
        ci++;
    }
    if (ci >= cg->n_nodes || cg->nodes[ci]->op != GGML_OP_CPY) {
        why = "the next launched node is not a CPY";
        return -1;
    }
    const ggml_tensor * cpy = cg->nodes[ci];
    const ggml_tensor * s   = cpy->src[0];
    if (s == nullptr || s->view_src != gdn || s->view_offs != state_offs || s->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(s) || ggml_nbytes(s) != state_bytes || (s->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        why = "the CPY does not copy exactly the state rows";
        return -1;
    }
    if (cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy) || ggml_nbytes(cpy) != state_bytes || cpy->data == nullptr ||
            cpy->buffer == nullptr || cpy->buffer->buft != ggml_backend_cuda_buffer_type(device)) {
        why = "the CPY destination is not contiguous f32 memory of this device";
        return -1;
    }
    // no other reader of the state rows (views do not read; their readers name the GDN as view_src)
    for (int j = 0; j < cg->n_nodes; j++) {
        const ggml_tensor * n = cg->nodes[j];
        if (j == ci || n == gdn || ggml_cuda_gdn_view_op(n)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * t = n->src[k];
            if (t == nullptr || (t != gdn && t->view_src != gdn)) {
                continue;
            }
            const size_t t0 = t == gdn ? 0 : t->view_offs;
            if (t0 < state_offs + state_bytes && state_offs < t0 + ggml_nbytes(t)) {
                why = "another node reads the state rows";
                return -1;
            }
        }
    }
    // the destination against the inputs
    for (int k = 0; k < GGML_MAX_SRC; k++) {
        const ggml_tensor * t = gdn->src[k];
        if (k == 5 || t == nullptr) {
            continue;
        }
        if (overlap(t->data, ggml_nbytes(t), cpy->data, state_bytes)) {
            why = "an input overlaps the CPY destination";
            return -1;
        }
    }
    if (pro != nullptr) {
        const ggml_tensor * raws[6] = { pro->q_raw, pro->k_raw, pro->alpha, pro->dt, pro->a, pro->beta };
        for (const ggml_tensor * t : raws) {
            if (t != nullptr && overlap(t->data, ggml_nbytes(t), cpy->data, state_bytes)) {
                why = "a prologue input overlaps the CPY destination";
                return -1;
            }
        }
    }
    const ggml_tensor * st = gdn->src[5];
    if (!(st->data == cpy->data && ggml_nbytes(st) == state_bytes) && overlap(st->data, ggml_nbytes(st), cpy->data, state_bytes)) {
        why = "the state source partly overlaps the CPY destination";
        return -1;
    }
    return ci;
}

static void ggml_cuda_gdn_state_cpy_build(const ggml_cgraph * cg, ggml_cuda_gdn_prologue_plan & plan, int device,
        bool concurrent) {
    plan.state_out.clear();
    plan.state_cpy.clear();
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_GDN_STATE_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    static int trace_left = [] {
        const char * v = getenv("GGML_CUDA_GDN_STATE_TRACE");
        return v ? atoi(v) : 0;
    }();
    if (!enabled || disable_fusion || concurrent || ggml_cuda_fusion_skipped("GDN_STATE_CPY")) {
        return;
    }
    const bool trace = trace_left > 0;
    if (trace) {
        trace_left--;
    }
    int n_gdn = 0;
    int n_fused = 0;
    for (int gi = 0; gi < cg->n_nodes; gi++) {
        if (cg->nodes[gi]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        n_gdn++;
        const int pi = plan.any ? plan.gdn[gi] : -1;
        const char * why = nullptr;
        const int ci = ggml_cuda_gdn_state_cpy_match(cg, gi, device, pi >= 0 ? &plan.pro[pi] : nullptr, why);
        if (ci < 0) {
            if (trace) {
                GGML_LOG_INFO("%s: %s: %s\n", __func__, cg->nodes[gi]->name, why);
            }
            continue;
        }
        if (!plan.any) {
            plan.any = true;
            plan.absorbed.assign(cg->n_nodes, 0);
            plan.gdn.assign(cg->n_nodes, -1);
        }
        if (plan.state_out.empty()) {
            plan.state_out.assign(cg->n_nodes, nullptr);
            plan.state_cpy.assign(cg->n_nodes, 0);
        }
        plan.state_out[gi] = (float *) cg->nodes[ci]->data;
        plan.state_cpy[ci] = 1;
        n_fused++;
    }
    if (trace) {
        GGML_LOG_INFO("%s: %d nodes, %d GDN, %d write their state into the cache\n", __func__, cg->n_nodes, n_gdn, n_fused);
    }
}

static const char * ggml_cuda_node_hash_prefix();

// R250: a prompt batch of qwen4exp gathers the pooled keys of a layer once (q8_0 rows to f32, 512 bytes per key) and scores them slice by
// slice. When every reader of the GET_ROWS at node i is an indexer that the f16 kernel of R243 can compute, its result takes the q8_0 rows
// as they are (136 bytes per key), and the readers find them in key_rows. Same place, same lifetime of every tensor. False: the GET_ROWS
// runs as usual. GGML_CUDA_LI_PROMPT=0 or GGML_CUDA_FUSION_SKIP=LI_KEYS turns it off.
static constexpr int64_t GGML_CUDA_LI_KEYS_MIN_TOKENS = 32;  // the batches up to here keep the kernels of decode
static bool ggml_cuda_li_keys_gather(ggml_backend_cuda_context & ctx, const ggml_cgraph * cg, int i) {
    ggml_tensor * g = cg->nodes[i];
    const ggml_tensor * rows = g->src[0], * idx = g->src[1];
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (g->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_Q8_0 || rows->ne[0] != 128 || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) ||
            rows->ne[2] != 1 || rows->ne[3] != 1 || idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(idx) || ggml_nelements(idx) != idx->ne[0] ||
            rows->nb[1] % 4 != 0 || (uintptr_t) rows->data % 4 != 0 || (g->flags & GGML_TENSOR_FLAG_OUTPUT) || disable_fusion || ctx.curr_stream_no != 0 ||
            ggml_cuda_node_hash_prefix() != nullptr || ggml_cuda_fusion_skipped("LI_KEYS")) {
        return false;
    }
    for (const ggml_tensor * t : { rows, idx }) {
        const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        if (base->buffer == nullptr || base->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
            return false;
        }
    }
    // the result and its whole-tensor views, each with the readers still to find: all of them have to be in this graph
    struct alias { const ggml_tensor * t; int left; };
    std::vector<alias> keys = { { g, ggml_cuda_gdn_use_count(cg, g) } };
    int     left    = keys[0].left;
    int     readers = 0;
    int64_t tokens  = 0;
    if (left < 1) {
        return false;
    }
    for (int j = i + 1; j < cg->n_nodes && left > 0; j++) {
        const ggml_tensor * n = cg->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const auto it = n->src[s] == nullptr ? keys.end() : std::find_if(keys.begin(), keys.end(), [&](const alias & a) { return a.t == n->src[s]; });
            if (it == keys.end()) {
                continue;
            }
            it->left--;
            left--;
            if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) {
                const int uses = ggml_cuda_gdn_use_count(cg, n);
                if (uses < 1 || n->data != g->data || !ggml_is_contiguous(n) || ggml_nelements(n) != ggml_nelements(g) || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    return false;
                }
                keys.push_back({ n, uses });
                left += uses;
                break;  // it is invalid now, and a view has one source
            }
            if (n->op != GGML_OP_LIGHTNING_INDEXER || s != 1 || n->src[1]->ne[0] != 128 || n->src[1]->ne[2] != idx->ne[0] || !ggml_cuda_li_prompt_ok(ctx.device, n)) {
                return false;
            }
            readers++;
            tokens += n->src[0]->ne[2];
        }
    }
    if (left != 0 || readers == 0 || tokens <= GGML_CUDA_LI_KEYS_MIN_TOKENS) {
        return false;
    }
    ggml_cuda_li_key_rows(ctx, g);
    ctx.key_rows.push_back({ g, readers });
    ggml_cuda_fusion_trace("LI_KEYS");
    return true;
}

// the scores of an indexer whose keys ggml_cuda_li_keys_gather left as q8_0 rows
static bool ggml_cuda_li_keys_read(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    if (node->op != GGML_OP_LIGHTNING_INDEXER) {
        return false;
    }
    const ggml_tensor * k = node->src[1]->view_src != nullptr ? node->src[1]->view_src : node->src[1];
    for (size_t e = 0; e < ctx.key_rows.size(); e++) {
        if (ctx.key_rows[e].t == k) {
            ggml_cuda_li_prompt(ctx, node, (const char *) k->data, GGML_CUDA_LI_KEY_BYTES);
            if (--ctx.key_rows[e].readers == 0) {
                ctx.key_rows.erase(ctx.key_rows.begin() + e);
            }
            return true;
        }
    }
    return false;
}

// R172 G5 (the Vulkan D165 G5 port, ggml_vk_find_li_gather): every token the qwen4exp indexer gathers all pooled keys
// of its cache (q8_0 rows to f32, ~4x the bytes) and reads them once. A LIGHTNING_INDEXER whose keys come (through
// whole-tensor reshapes and views) from such a GET_ROWS reads the cache rows through the GET_ROWS indices instead
// (ggml_cuda_lightning_indexer_gather) and the GET_ROWS is not launched; the keys get the same values. Conditions as
// on Vulkan: the GET_ROWS result has no other reader and is no graph output, nothing between the two nodes writes its
// sources, a key row is 128 values of a type the indexer reads, and the indexer scores all tokens of its query (no
// QSA prefill slice, D166). plan[i] = index of the GET_ROWS for such an indexer i, -2 for a skipped GET_ROWS, -1
// otherwise (empty when there is none). GGML_CUDA_LI_GATHER_FUSE=0 turns it off.
static void ggml_cuda_li_gather_build(int device, const ggml_cgraph * cg, std::vector<int> & plan, bool concurrent) {
    plan.clear();
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_LI_GATHER_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!on || disable_fusion || concurrent || ggml_cuda_fusion_skipped("LI_GATHER")) {
        return;
    }
    auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
               t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t);
    };
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 != nullptr && b0 != nullptr && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    auto device_buf = [](const ggml_tensor * t) {
        const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        return base->buffer != nullptr && !ggml_backend_buffer_is_host(base->buffer) &&
               !ggml_backend_buft_is_cuda_disk(base->buffer->buft) && !ggml_backend_buft_is_cuda_host_direct(base->buffer->buft) &&
               !ggml_backend_buft_is_cuda_split(base->buffer->buft);
    };
    struct cand { int li; int gi; const ggml_tensor * g; const ggml_tensor * chain[4]; int n_chain; bool ok; };
    std::vector<cand> cands;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * li = cg->nodes[i];
        if (li->op != GGML_OP_LIGHTNING_INDEXER) {
            continue;
        }
        const ggml_tensor * q = li->src[0];
        const ggml_tensor * k = li->src[1];
        if (k->type != GGML_TYPE_F32 || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1 || q->ne[3] != 1) {
            continue;
        }
        // D166: not a slice of a chunked QSA prefill (the slices of a layer can land in different graph splits)
        if (q->view_src != nullptr && ggml_nelements(q) != ggml_nelements(q->view_src)) {
            continue;
        }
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
                !ggml_cuda_lightning_indexer_gather_type_ok(rows->type) || rows->nb[0] != ggml_type_size(rows->type) ||
                !device_buf(rows) || !device_buf(idx)) {
            continue;
        }
        // R250: a prompt batch leaves the GET_ROWS to ggml_cuda_li_keys_gather
        if (rows->type == GGML_TYPE_Q8_0 && q->ne[2] > GGML_CUDA_LI_KEYS_MIN_TOKENS && !ggml_cuda_fusion_skipped("LI_KEYS") && ggml_cuda_li_prompt_ok(device, li)) {
            continue;
        }
        // the vector loads of unquantized keys need 16-byte rows
        if (!ggml_is_quantized(rows->type) && (rows->nb[1] % 16 != 0 || (uintptr_t) rows->data % 16 != 0)) {
            continue;
        }
        int gi = -1;
        for (int j = i - 1; j >= 0; --j) {
            if (cg->nodes[j] == g) {
                gi = j;
                break;
            }
        }
        if (gi < 0) {
            continue;
        }
        // nothing from the GET_ROWS up to and including the indexer itself writes the rows or the indices. The indexer
        // counts: ggml-alloc frees the indices after their last reader in the graph, which is the GET_ROWS, so the
        // indexer of the last layer of a split can get its output over them; its blocks would then read indices that
        // other blocks have already overwritten with scores (a memory fault in the prompt tile kernel).
        bool ok = true;
        for (int j = gi + 1; j <= i && ok; ++j) {
            const ggml_tensor * n = cg->nodes[j];
            if (!is_view(n) && (overlaps(n, rows) || overlaps(n, idx))) {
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
    auto in_chain = [](const cand & c, const ggml_tensor * t) {
        for (int m = 0; m < c.n_chain; ++m) {
            if (c.chain[m] == t) {
                return true;
            }
        }
        return false;
    };
    int j0 = cg->n_nodes;
    for (const auto & c : cands) {
        j0 = std::min(j0, c.gi + 1);
    }
    for (int j = j0; j < cg->n_nodes; ++j) {
        const ggml_tensor * n = cg->nodes[j];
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
        if (plan.empty()) {
            plan.assign(cg->n_nodes, -1);
        }
        plan[c.li] = c.gi;
        plan[c.gi] = -2;
    }
}

// R172 G5 verify (diagnostic, GGML_CUDA_LI_GATHER_VERIFY=1, graphs not captured): the GET_ROWS and the original
// indexer run into scratch, then the gather into dst; each is synchronized (a fault names its kernel), the index range
// is checked against the rows, and the two scores are compared bit for bit.
static __global__ void k_li_verify_cmp(const float * a, const float * b, int64_t n, unsigned int * bad) {
    unsigned int c = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        c += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    }
    if (c != 0) {
        atomicAdd(bad, c);
    }
}
static bool ggml_cuda_li_gather_verify_enabled() {
    static const bool on = getenv("GGML_CUDA_LI_GATHER_VERIFY") != nullptr && atoi(getenv("GGML_CUDA_LI_GATHER_VERIFY")) != 0;
    return on;
}
static void ggml_cuda_li_gather_verify(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_tensor * g) {
    static long long n_calls[GGML_CUDA_MAX_DEVICES] = {};
    static long long n_bad_calls[GGML_CUDA_MAX_DEVICES] = {};
    cudaStream_t st = ctx.stream();
    const ggml_tensor * rows = g->src[0];
    const ggml_tensor * idx  = g->src[1];
    std::vector<int32_t> hi(idx->ne[0]);
    CUDA_CHECK(cudaMemcpyAsync(hi.data(), idx->data, hi.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int32_t mn = INT32_MAX;
    int32_t mx = INT32_MIN;
    for (int32_t v : hi) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    const bool range_ok = hi.empty() || (mn >= 0 && mx < rows->ne[1]);

    const int64_t n = ggml_nelements(node);
    GGML_ASSERT(ggml_is_contiguous(node));
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n);
    GGML_ASSERT(ggml_cuda_compute_forward(ctx, g));
    ggml_tensor tmp = *node;
    tmp.data = scratch.ptr;
    ggml_cuda_lightning_indexer(ctx, &tmp);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ggml_cuda_lightning_indexer_gather(ctx, node, rows, idx);
    CUDA_CHECK(cudaStreamSynchronize(st));

    ggml_cuda_pool_alloc<unsigned int> bad(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(bad.ptr, 0, sizeof(unsigned int), st));
    k_li_verify_cmp<<<256, 256, 0, st>>>((const float *) node->data, scratch.ptr, n, bad.ptr);
    unsigned int h_bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_bad, bad.ptr, sizeof(h_bad), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const int dev = ctx.device;
    n_calls[dev]++;
    n_bad_calls[dev] += h_bad != 0;
    if (h_bad != 0 || !range_ok || n_calls[dev] <= 4 || n_calls[dev] % 200 == 0) {
        GGML_LOG_INFO("R172 G5 verify dev=%d %s: n_kv=%lld n_tokens=%lld rows=%lld nb1=%zu type=%s idx=[%d, %d]%s bad=%u of %lld"
                      " (calls %lld, with differences %lld)\n",
                      dev, node->name, (long long) node->src[1]->ne[2], (long long) node->src[0]->ne[2],
                      (long long) rows->ne[1], rows->nb[1], ggml_type_name(rows->type), mn, mx,
                      range_ok ? "" : " OUT OF RANGE", h_bad, (long long) n, n_calls[dev], n_bad_calls[dev]);
    }
}

// R172 K10: the decode hc segment of qwen4exp as one persistent kernel (dsv4-hc.cuh). Matched at its first node
// (the SCALE of the hc_post gate chain, or the RMS_NORM when no hc_post precedes it); the nodes up to its
// DSV4_HC_PRE are then not launched. Off by default, GGML_CUDA_HC_SEG=1 enables it: bit-exact, but at 27-30 us
// per segment against ~19-20 us for the six launches it replaces (R172 section 4g: the persistent grid streams
// the q8_0 weights far slower than the matmul launches do). GGML_CUDA_HC_SEG_VERIFY=1 (with
// GGML_HIP_DISABLE_GRAPHS=1) runs the kernel into scratch buffers first, lets the original nodes run, and compares
// the hc_post output, xn, lo and mixed bit for bit after the DSV4_HC_PRE. GGML_CUDA_HC_SEG_PROF=1 accumulates
// device stamps of the phase boundaries (2: also a cold launch into scratch before each real one).
// GGML_CUDA_HC_SEG_TRACE=N explains the first N evaluations.
struct ggml_cuda_hc_seg_state {
    unsigned int * bar     = nullptr;  // device: {arrived, generation}
    unsigned int * err     = nullptr;  // host-mapped: a barrier timed out
    unsigned int * err_dev = nullptr;
    block_q8_1 *   xn_q8   = nullptr;  // device workspace
    bool           failed  = false;
    // verify
    float *        scratch = nullptr;  // res_out | xn | lo | mixed
    unsigned int * counts  = nullptr;  // device: {checked, res, xn, lo, mixed}
    const ggml_tensor * pend_pre = nullptr;
    const float *  pend_a[4] = {};
    const float *  pend_b[4] = {};
    int            pend_n[4] = {};
    unsigned int   n_verified = 0;
    // profile (GGML_CUDA_HC_SEG_PROF=1)
    unsigned long long * prof = nullptr;
    unsigned int   n_launch   = 0;
};
static ggml_cuda_hc_seg_state ggml_cuda_hc_seg_states[GGML_CUDA_MAX_DEVICES];

// 1: profile the launches; 2: launch every segment twice, first into scratch (the cold launch, profiled
// separately) and then for real right after it (the warm launch: code and data caches filled)
static int ggml_cuda_hc_seg_prof_enabled() {
    static const int v = getenv("GGML_CUDA_HC_SEG_PROF") != nullptr ? atoi(getenv("GGML_CUDA_HC_SEG_PROF")) : 0;
    return v;
}

static constexpr size_t GGML_CUDA_HC_SEG_XNQ8_BYTES   = 64*1024;
static constexpr int    GGML_CUDA_HC_SEG_SCRATCH_F32  = 64*1024;
static constexpr int    GGML_CUDA_HC_SEG_BAR_WORDS    = 64;  // the grid barrier {arrived, generation}

static bool ggml_cuda_hc_seg_verify_enabled() {
    static const bool v = getenv("GGML_CUDA_HC_SEG_VERIFY") != nullptr && atoi(getenv("GGML_CUDA_HC_SEG_VERIFY")) != 0;
    return v;
}

static bool ggml_cuda_hc_seg_skippable(const ggml_tensor * n) {
    return ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_VIEW ||
           n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}

static int ggml_cuda_hc_seg_next(const ggml_cgraph * cg, int j) {
    while (j < cg->n_nodes && ggml_cuda_hc_seg_skippable(cg->nodes[j])) {
        j++;
    }
    return j;
}

// t reads all of the contiguous f32 output of p (through views), from its start
static bool ggml_cuda_hc_seg_reads(const ggml_tensor * t, const ggml_tensor * p, int64_t n) {
    const ggml_tensor * q = t;
    while (q->src[0] != nullptr && (q->op == GGML_OP_VIEW || q->op == GGML_OP_RESHAPE)) {
        q = q->src[0];
    }
    return q == p && t->data == p->data && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
}

// a q8_0 weight matrix in this device's own VRAM (not split, host-direct or disk tier)
static bool ggml_cuda_hc_seg_weight(const ggml_tensor * w, int device, int64_t ne0, int64_t ne1) {
    const ggml_tensor * base = w->view_src ? w->view_src : w;
    return w->type == GGML_TYPE_Q8_0 && w->data != nullptr && base->buffer != nullptr &&
           base->buffer->buft == ggml_backend_cuda_buffer_type(device) && ggml_is_contiguous(w) &&
           w->ne[0] == ne0 && w->ne[1] == ne1 && w->ne[2] == 1 && w->ne[3] == 1;
}

struct ggml_cuda_hc_seg_match_t {
    int                   end  = -1;  // node index of the DSV4_HC_PRE
    int                   scale = -1;  // of the SCALE in front of the hc_post
    ggml_tensor *         cont = nullptr;  // R199, several rows: the hc_post weights out of lo of the segment before
    ggml_tensor *         post = nullptr;
    ggml_tensor *         mul  = nullptr;
    ggml_tensor *         mm1  = nullptr;
    ggml_tensor *         pre  = nullptr;
    ggml_cuda_hc_seg_args a;
};

// rows of a decode-sized batch that a CONT takes out of a wider f32 tensor
static bool ggml_cuda_hc_seg_cont(const ggml_cgraph * cg, const ggml_tensor * c) {
    const ggml_tensor * v = c->src[0];
    return c->op == GGML_OP_CONT && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) && c->ne[1] > 1 && c->ne[1] <= GGML_CUDA_HC_MAX_TOK && c->ne[2] == 1 &&
           c->ne[3] == 1 && v->type == GGML_TYPE_F32 && ggml_are_same_shape(c, v) && v->nb[0] == sizeof(float) && v->nb[1] % sizeof(float) == 0 &&
           ggml_cuda_gdn_single_use(cg, c);
}

// one token, or the rows of a decode-sized batch (R199: there a CONT takes the hc_post weights and the input of W_up out of lo)
static bool ggml_cuda_hc_seg_match(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i, ggml_cuda_hc_seg_match_t & m,
        const char *& why) {
    if (cg->nodes[i]->op == GGML_OP_CONT) {
        if (!ggml_cuda_hc_seg_cont(cg, cg->nodes[i])) {
            return false;
        }
        m.cont = cg->nodes[i];
        i = ggml_cuda_hc_seg_next(cg, i + 1);
        if (i >= cg->n_nodes || cg->nodes[i]->op != GGML_OP_SCALE || cg->nodes[i]->src[0] != m.cont) {
            return false;
        }
    }
    m.scale = i;
    ggml_tensor * n = cg->nodes[i];
    ggml_cuda_hc_seg_args & a = m.a;
    int j = i;
    const ggml_tensor * scale_in  = nullptr;
    const ggml_tensor * scale_out = nullptr;
    if (n->op == GGML_OP_SCALE) {
        if (i + 3 >= cg->n_nodes || cg->nodes[i + 3]->op != GGML_OP_DSV4_HC_POST) {
            return false;
        }
        if (!ggml_cuda_can_fuse(cg, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
            why = "the hc_post gate chain does not fuse";
            return false;
        }
        scale_in  = n;
        scale_out = cg->nodes[i + 2];
        m.post    = cg->nodes[i + 3];
        j = ggml_cuda_hc_seg_next(cg, i + 4);
    } else if (n->op != GGML_OP_RMS_NORM) {
        return false;
    }

    // [RMS_NORM -> MUL]
    if (j + 1 >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_RMS_NORM ||
            !ggml_cuda_can_fuse(cg, j, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        why = "no fusable RMS_NORM -> MUL";
        return false;
    }
    ggml_tensor * rms = cg->nodes[j];
    m.mul = cg->nodes[j + 1];
    const ggml_tensor * x  = rms->src[0];
    const ggml_tensor * wn = m.mul->src[0] == rms ? m.mul->src[1] : m.mul->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    if ((m.post != nullptr && x != m.post) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || T > GGML_CUDA_HC_MAX_TOK ||
            x->ne[3] != 1 || wn->type != GGML_TYPE_F32 || !ggml_is_contiguous(wn) || wn->ne[0] != n_embd || ggml_nelements(wn) != n_embd*hc ||
            !ggml_are_same_shape(m.mul, rms) || m.mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(m.mul) || m.mul->data == nullptr) {
        why = "the norm input or weight has another layout";
        return false;
    }
    if (m.post != nullptr) {
        const ggml_tensor * bo  = m.post->src[0];
        const ggml_tensor * res = m.post->src[1];
        const ggml_tensor * pw  = m.cont != nullptr ? m.cont->src[0] : scale_in->src[0];
        if (m.post->src[3] != nullptr || bo->type != GGML_TYPE_F32 || !ggml_is_contiguous(bo) || bo->ne[0] != n_embd ||
                ggml_nelements(bo) != n_embd*T || res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) ||
                !ggml_are_same_shape(res, x) || pw->type != GGML_TYPE_F32 || pw->nb[0] != sizeof(float) || pw->nb[1] % sizeof(float) != 0 ||
                pw->ne[0] != hc || ggml_nelements(pw) != hc*T || (T > 1 && pw->ne[1] != T) || m.post->data == nullptr) {
            why = "hc_post has another layout";
            return false;
        }
        a.block_out = (const float *) bo->data;
        a.res       = (const float *) res->data;
        a.post      = (const float *) pw->data;
        a.post_stride = (int64_t) (pw->nb[1] / sizeof(float));
        a.post_in   = ggml_get_op_params_f32(scale_in, 0);
        a.post_out  = ggml_get_op_params_f32(scale_out, 0);
        a.res_out   = (float *) m.post->data;
    } else {
        a.res = (const float *) x->data;
    }
    a.w_norm = (const float *) wn->data;
    memcpy(&a.eps, rms->op_params, sizeof(float));
    a.xn = (float *) m.mul->data;

    // lo = W_down . xn
    j = ggml_cuda_hc_seg_next(cg, j + 2);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_MUL_MAT) {
        why = "no matmul after the norm";
        return false;
    }
    m.mm1 = cg->nodes[j];
    if (!ggml_cuda_hc_seg_reads(m.mm1->src[1], m.mul, n_embd*hc*T) || m.mm1->src[1]->ne[0] != n_embd*hc ||
            !ggml_cuda_hc_seg_weight(m.mm1->src[0], ctx->device, n_embd*hc, m.mm1->src[0]->ne[1]) ||
            m.mm1->type != GGML_TYPE_F32 || !ggml_is_contiguous(m.mm1) || ggml_nelements(m.mm1) != m.mm1->src[0]->ne[1]*T) {
        why = "the down/inject matmul has another layout or weight";
        return false;
    }
    a.w_down          = m.mm1->src[0]->data;
    a.down_rows       = (int) m.mm1->ne[0];
    a.down_stride_row = (int) (m.mm1->src[0]->nb[1] / ggml_type_size(GGML_TYPE_Q8_0));
    a.lo              = (float *) m.mm1->data;
    a.lo_stride       = m.mm1->ne[0];

    // [SCALE -> SILU] of lo[0:n_lo]
    j = ggml_cuda_hc_seg_next(cg, j + 1);
    const ggml_tensor * lo_cont = nullptr;
    if (T > 1 && j < cg->n_nodes && ggml_cuda_hc_seg_cont(cg, cg->nodes[j])) {
        lo_cont = cg->nodes[j];
        const ggml_tensor * v = lo_cont->src[0];
        if (v->op != GGML_OP_VIEW || v->src[0] != m.mm1 || v->data != m.mm1->data || v->nb[1] != m.mm1->nb[1]) {
            why = "the input of the gate matmul is not taken from lo";
            return false;
        }
        j = ggml_cuda_hc_seg_next(cg, j + 1);
    }
    if (j + 1 >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_SCALE ||
            !ggml_cuda_can_fuse(cg, j, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        why = "no SCALE -> SILU after the down matmul";
        return false;
    }
    const ggml_tensor * sc   = cg->nodes[j];
    const ggml_tensor * silu = cg->nodes[j + 1];
    a.n_lo = (int) sc->ne[0];
    if (ggml_nelements(sc) != a.n_lo*T || !(lo_cont != nullptr ? sc->src[0] == lo_cont : ggml_cuda_hc_seg_reads(sc->src[0], m.mm1, a.n_lo*T)) ||
            a.n_lo > a.down_rows || (T > 1 && lo_cont == nullptr && a.n_lo != a.down_rows) || !ggml_cuda_gdn_single_use(cg, silu)) {
        why = "the SCALE -> SILU input or output is shared";
        return false;
    }
    a.lo_scale = ggml_get_op_params_f32(sc, 0);
    a.lo_bias  = ggml_get_op_params_f32(sc, 1);

    // gate = W_up . silu
    j = ggml_cuda_hc_seg_next(cg, j + 2);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_MUL_MAT) {
        why = "no gate matmul";
        return false;
    }
    const ggml_tensor * mm2 = cg->nodes[j];
    if (!ggml_cuda_hc_seg_reads(mm2->src[1], silu, a.n_lo*T) || mm2->src[1]->ne[0] != a.n_lo ||
            !ggml_cuda_hc_seg_weight(mm2->src[0], ctx->device, a.n_lo, n_embd*hc) ||
            mm2->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm2) || ggml_nelements(mm2) != n_embd*hc*T ||
            !ggml_cuda_gdn_single_use(cg, mm2)) {
        why = "the gate matmul has another layout, weight or reader";
        return false;
    }
    a.w_up          = mm2->src[0]->data;
    a.up_stride_row = (int) (mm2->src[0]->nb[1] / ggml_type_size(GGML_TYPE_Q8_0));

    // DSV4_HC_PRE (gated) of xn and gate
    j = ggml_cuda_hc_seg_next(cg, j + 1);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_DSV4_HC_PRE) {
        why = "no DSV4_HC_PRE after the gate matmul";
        return false;
    }
    m.pre = cg->nodes[j];
    const ggml_tensor * px = m.pre->src[0];
    const ggml_tensor * pg = m.pre->src[1];
    if (ggml_get_op_params_i32(m.pre, 1) == 0 || !ggml_cuda_hc_seg_reads(px, m.mul, n_embd*hc*T) ||
            !ggml_cuda_hc_seg_reads(pg, mm2, n_embd*hc*T) || px->ne[0] != n_embd || px->ne[1] != hc || px->ne[2] != T ||
            pg->ne[0] != n_embd || pg->ne[1] != hc || m.pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(m.pre) ||
            m.pre->ne[0] != n_embd || ggml_nelements(m.pre) != n_embd*T || m.pre->data == nullptr) {
        why = "DSV4_HC_PRE has another layout";
        return false;
    }
    a.pre_scale = ggml_get_op_params_f32(m.pre, 0);
    a.mixed     = (float *) m.pre->data;
    a.n_embd    = (int) n_embd;
    a.hc        = (int) hc;
    a.n_tok     = (int) T;
    if (!ggml_cuda_hc_seg_shape_ok(a.n_embd, a.hc, a.n_lo)) {
        why = "shape not handled by the kernel";
        return false;
    }
    m.end = j;
    return true;
}

static __global__ void ggml_cuda_hc_seg_compare(const float * a, const float * b, const int n, unsigned int * counts,
        const int slot) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    atomicAdd(counts, 1u);
    // R199: the kernel that writes `mixed` (slot 4) rounds in another order than DSV4_HC_PRE
    if (slot == 4 ? !(fabsf(a[i] - b[i]) <= 1e-5f * (1.0f + fabsf(b[i]))) : __float_as_uint(a[i]) != __float_as_uint(b[i])) {
        atomicAdd(counts + slot, 1u);
    }
}

// the workspace of a device, allocated once outside a graph capture; false: not available now
static bool ggml_cuda_hc_seg_alloc(ggml_backend_cuda_context * ctx, ggml_cuda_hc_seg_state & st) {
    if (st.bar != nullptr) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }
#if defined(GGML_USE_HIP)
    // the timeout flag lives in coherent host memory, so the host can read it without a synchronisation
    void * host = nullptr;
    if (hipHostMalloc(&host, 64, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
        (void) hipGetLastError();
        st.failed = true;
        return false;
    }
    st.err     = (unsigned int *) host;
    st.err_dev = (unsigned int *) host;
    *(volatile unsigned int *) st.err = 0;
#else
    st.failed = true;
    return false;
#endif // defined(GGML_USE_HIP)
    CUDA_CHECK(cudaMalloc((void **) &st.bar, GGML_CUDA_HC_SEG_BAR_WORDS*sizeof(unsigned int)));
    CUDA_CHECK(cudaMemsetAsync(st.bar, 0, GGML_CUDA_HC_SEG_BAR_WORDS*sizeof(unsigned int), ctx->stream()));
    CUDA_CHECK(cudaMalloc((void **) &st.xn_q8, GGML_CUDA_HC_SEG_XNQ8_BYTES));
    if (ggml_cuda_hc_seg_prof_enabled()) {
        unsigned long long init[2*HC_SEG_PROF_WORDS] = {};
        for (int k = 0; k < HC_SEG_PROF_STAMPS; k += 2) {
            init[k] = ~0ull;
            init[HC_SEG_PROF_WORDS + k] = ~0ull;
        }
        CUDA_CHECK(cudaMalloc((void **) &st.prof, sizeof(init)));
        CUDA_CHECK(cudaMemcpy(st.prof, init, sizeof(init), cudaMemcpyHostToDevice));
    }
    if (ggml_cuda_hc_seg_verify_enabled() || ggml_cuda_hc_seg_prof_enabled() == 2) {
        CUDA_CHECK(cudaMalloc((void **) &st.scratch, GGML_CUDA_HC_SEG_SCRATCH_F32*sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **) &st.counts, 8*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(st.counts, 0, 8*sizeof(unsigned int), ctx->stream()));
    }
    return true;
}

// R196: the hc segment of a prompt batch, [SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST ->] RMS_NORM -> MUL -> MUL_MAT(down,
// inject) -> CONT(lo) -> SCALE -> SILU -> MUL_MAT(gate) -> DSV4_HC_PRE, with the kernels of hc-prompt.cu. The normalized
// streams and lo are f16 and live in the outputs of the MUL and of the gate, which nobody else reads. Other bits than the
// single nodes (f16 activations instead of 8 bits). GGML_CUDA_HC_PROMPT=0 turns it off. Returns the nodes behind i to skip.
#if defined(GGML_USE_HIP)
static int ggml_cuda_try_hc_prompt(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_HC_PROMPT");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_tensor * n = cg->nodes[i];
    if (!enabled || (n->op != GGML_OP_SCALE && n->op != GGML_OP_RMS_NORM) || n->ne[2] * n->ne[1] <= 32 || i + 7 >= cg->n_nodes || ctx->curr_stream_no != 0) {
        return 0;
    }
    ggml_hc_prompt_call c;
    int j = i;
    const ggml_tensor * scale_in = nullptr, * post = nullptr;
    if (n->op == GGML_OP_SCALE) {
        const ggml_tensor * sig = cg->nodes[i + 1], * scale_out = cg->nodes[i + 2];
        post = cg->nodes[i + 3];
        if (post->op != GGML_OP_DSV4_HC_POST || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || scale_out->op != GGML_OP_SCALE ||
                sig->src[0] != n || scale_out->src[0] != sig || post->src[2] != scale_out || post->src[3] != nullptr ||
                ggml_get_op_params_f32(n, 1) != 0.0f || ggml_get_op_params_f32(scale_out, 1) != 0.0f) {
            return 0;
        }
        scale_in   = n;
        c.post_in  = ggml_get_op_params_f32(n, 0);
        c.post_out = ggml_get_op_params_f32(scale_out, 0);
        j = ggml_cuda_hc_seg_next(cg, i + 4);
    }
    // the nodes that are launched, in their order
    ggml_tensor * node[8];
    static constexpr ggml_op chain[8] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_CONT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
    for (int k = 0; k < 8; k++, j = k < 8 ? ggml_cuda_hc_seg_next(cg, j + 1) : j) {
        if (j >= cg->n_nodes || cg->nodes[j]->op != chain[k]) {
            return 0;
        }
        node[k] = cg->nodes[j];
    }
    ggml_tensor * rms = node[0], * mul = node[1], * down = node[2], * cont = node[3], * scale = node[4], * silu = node[5], * gate = node[6], * pre = node[7];
    if (ggml_cuda_fusion_skipped("HC_PROMPT") || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx->device].cc)) {
        return 0;
    }

    const ggml_tensor * x  = rms->src[0];
    const ggml_tensor * wn = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const auto f32 = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 && ggml_is_contiguous(t) && t->data != nullptr;
    };
    const auto weight = [&](const ggml_tensor * t) {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        return base->buffer != nullptr && base->buffer->buft == ggml_backend_cuda_buffer_type(ctx->device);
    };
    c.n_embd = (int) x->ne[0];
    c.hc     = (int) x->ne[1];
    c.n_tok  = (int) x->ne[2];
    c.n_lo   = (int) cont->ne[0];
    c.n_down = (int) down->ne[0];
    const int64_t wide = (int64_t) c.n_embd * c.hc;
    if (c.n_tok <= 32 || !ggml_hc_prompt_shape_ok(c) || !f32(x, c.n_embd, c.hc, c.n_tok) || !f32(wn, c.n_embd, c.hc, 1) || !weight(wn) || (mul->src[0] != rms && mul->src[1] != rms) ||
            !f32(mul, c.n_embd, c.hc, c.n_tok) || !f32(down, c.n_down, c.n_tok, 1) || !f32(cont, c.n_lo, c.n_tok, 1) || !f32(silu, c.n_lo, c.n_tok, 1) || !f32(gate, wide, c.n_tok, 1) ||
            !f32(pre, c.n_embd, c.n_tok, 1) || !ggml_cuda_hc_seg_reads(down->src[1], mul, wide * c.n_tok) || !ggml_cuda_hc_seg_weight(down->src[0], ctx->device, wide, c.n_down) ||
            cont->src[0]->op != GGML_OP_VIEW || cont->src[0]->src[0] != down || cont->src[0]->data != down->data || cont->src[0]->nb[1] != down->nb[1] || cont->src[0]->ne[0] != c.n_lo ||
            scale->src[0] != cont || ggml_get_op_params_f32(scale, 1) != 0.0f || silu->src[0] != scale || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            gate->src[1] != silu || !ggml_cuda_hc_seg_weight(gate->src[0], ctx->device, c.n_lo, wide) || ggml_get_op_params_i32(pre, 1) == 0 ||
            !ggml_cuda_hc_seg_reads(pre->src[0], mul, wide * c.n_tok) || !ggml_cuda_hc_seg_reads(pre->src[1], gate, wide * c.n_tok) ||
            pre->src[0]->ne[0] != c.n_embd || pre->src[0]->ne[1] != c.hc || pre->src[1]->ne[0] != c.n_embd || pre->src[1]->ne[1] != c.hc) {
        return 0;
    }
    if (post != nullptr) {
        const ggml_tensor * bo = post->src[0], * pw = scale_in->src[0];
        if (x != post || !f32(post->src[1], c.n_embd, c.hc, c.n_tok) || bo->type != GGML_TYPE_F32 || bo->ne[0] != c.n_embd || ggml_nelements(bo) != (int64_t) c.n_embd * c.n_tok ||
                bo->ne[1] != c.n_tok || bo->nb[0] != sizeof(float) || pw->type != GGML_TYPE_F32 || pw->nb[0] != sizeof(float) || pw->ne[0] != c.hc || pw->ne[1] != c.n_tok ||
                ggml_nelements(pw) != (int64_t) c.hc * c.n_tok) {
            return 0;
        }
        c.block_out        = (const char *) bo->data;
        c.block_out_stride = bo->nb[1];
        c.post             = (const char *) pw->data;
        c.post_stride      = pw->nb[1];
        c.res_out          = (float *) post->data;
    }
    c.res = (const float *) (post != nullptr ? post->src[1] : x)->data;

    // nobody reads what is left out: all but the residual, the inject rows of down and the mix
    std::vector<ggml_op> ops;
    std::vector<int>     outputs;
    for (int k = i; k <= j; k++) {
        const ggml_tensor * t = cg->nodes[k];
        ops.push_back(t->op);
        if (t == post || t == down || t == pre || (t->op == GGML_OP_VIEW && t->view_src == down && t != cont->src[0])) {
            outputs.push_back(k);
        }
    }
    if (!ggml_can_fuse_subgraph(cg, i, (int) ops.size(), ops.data(), outputs.data(), (int) outputs.size())) {
        return 0;
    }

    // xn: a half of the MUL's output or of the gate's that the inputs of the first launch, dead for the allocator by then,
    // do not touch. lo: another part of the gate's output
    const size_t need_xn = ggml_hc_prompt_xn_size(c), need_lo = ggml_hc_prompt_lo_size(c);
    const auto apart = [](const void * a, size_t na, const void * b, size_t nb) {
        return (const char *) a + na <= (const char *) b || (const char *) b + nb <= (const char *) a;
    };
    const auto free_part = [&](char * p, size_t size) {
        return apart(p, size, c.res, wide * c.n_tok * sizeof(float)) && (post == nullptr || (apart(p, size, c.block_out, c.block_out_stride * c.n_tok) &&
               apart(p, size, c.post, c.post_stride * c.n_tok) && apart(p, size, c.res_out, wide * c.n_tok * sizeof(float))));
    };
    char * const half[4] = { (char *) mul->data, (char *) mul->data + need_xn, (char *) gate->data, (char *) gate->data + need_xn };
    for (int k = 0; k < 4 && c.xn == nullptr; k++) {
        if (free_part(half[k], need_xn)) {
            c.xn = half[k];
            c.lo = k == 2 ? half[3] : half[2];
        }
    }
    if (c.xn == nullptr || need_lo > need_xn) {
        ggml_cuda_fusion_trace("HC_PROMPT refused (scratch)");
        return 0;
    }

    c.w_norm    = (const float *) wn->data;
    c.eps       = ggml_get_op_params_f32(rms, 0);
    c.w_down    = down->src[0]->data;
    c.lo_scale  = ggml_get_op_params_f32(scale, 0);
    c.down      = (float *) down->data;
    c.w_up      = gate->src[0]->data;
    c.mix_scale = ggml_get_op_params_f32(pre, 0);
    c.mixed     = (float *) pre->data;
    ggml_hc_prompt_norm(c, ctx->stream());
    ggml_hc_prompt_down(c, ctx->stream());
    ggml_hc_prompt_mix(c, ctx->stream());
    ggml_cuda_fusion_trace("HC_PROMPT");
    return j - i;
}
#endif

// R196: groups of nodes around dense matrices of a prompt batch with the kernels of dense-prompt.cu (f16 activations instead
// of 8 bits, so other bits than the single nodes). GGML_CUDA_DENSE_PROMPT=0 turns all of them off. Each returns the nodes
// behind i to skip.
#if defined(GGML_USE_HIP)
static bool ggml_cuda_dense_prompt_apart(const void * a, size_t na, const void * b, size_t nb) {
    return (const char *) a + na <= (const char *) b || (const char *) b + nb <= (const char *) a;
}

// a matrix in this device's own VRAM that the kernels can decode
static bool ggml_cuda_dense_prompt_weight(const ggml_tensor * w, int device, int64_t ne0, int64_t ne1) {
    const ggml_tensor * base = w->view_src ? w->view_src : w;
    return w->data != nullptr && base->buffer != nullptr && base->buffer->buft == ggml_backend_cuda_buffer_type(device) && ggml_is_contiguous(w) &&
           !ggml_cuda_in_compute_buffer(w) && w->ne[0] == ne0 && w->ne[1] == ne1 && w->ne[2] == 1 && w->ne[3] == 1;
}

static bool ggml_cuda_dense_prompt_f32(const ggml_tensor * t, int64_t ne0, int64_t n) {
    return t->type == GGML_TYPE_F32 && t->data != nullptr && t->ne[0] == ne0 && ggml_nelements(t) == ne0 * n && ggml_is_contiguous(t);
}

static const char * ggml_cuda_node_hash_prefix();

// R249: may the kernel of node i write t, activations of a prompt batch, as f16 rows? If all readers are q8_0 matrices of dense-prompt.cu,
// which round them to f16 anyway: the same bits, half the memory traffic. Then t is noted for them. GGML_CUDA_PROMPT_HALF=0 turns it off.
static bool ggml_cuda_prompt_half(ggml_backend_cuda_context & ctx, const ggml_cgraph * cg, int i, const ggml_tensor * t) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_PROMPT_HALF");
        return (v == nullptr || atoi(v) != 0) && getenv("GGML_CUDA_ABLATE") == nullptr;
    }();
    const int uses = !enabled || ggml_nrows(t) <= 256 ? 0 : ggml_cuda_gdn_use_count(cg, t);
    if (uses < 1 || t->view_src != nullptr || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ctx.curr_stream_no != 0 || ggml_cuda_node_hash_prefix() != nullptr) {
        return false;
    }
    int found = 0;
    for (int j = i + 1; j < cg->n_nodes && found < uses; j++) {
        const ggml_tensor * n = cg->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (n->src[s] != t) {
                continue;
            }
            if (n->op != GGML_OP_MUL_MAT || s != 1 || n->src[0]->type != GGML_TYPE_Q8_0 || !ggml_cuda_mul_mat_prompt_ok(ctx, n->src[0], t, n)) {
                return false;
            }
            found++;
        }
    }
    if (found != uses) {
        return false;
    }
    ctx.half_rows.push_back({ t, uses });
    return true;
}

// R249: MUL_MAT -> SCALE -> TANH -> SCALE -> RELU -> SQR (the feed-forward of NemoChonk) in the launch of the matrix, for a next matrix
// that reads f16
static int ggml_cuda_try_dense_prompt_softcap(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const ggml_tensor * mm = cg->nodes[i];
    const ggml_tensor * x  = mm->src[1];
    if (i + 5 >= cg->n_nodes || cg->nodes[i + 5]->op != GGML_OP_SQR || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->ne[0] % 8 != 0 || ggml_nrows(mm) <= 256 ||
            ggml_cuda_fusion_skipped("PROMPT_SOFTCAP") || !ggml_cuda_can_fuse(cg, i + 1, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH }) ||
            !ggml_cuda_can_fuse(cg, i + 4, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU }) || !ggml_cuda_mul_mat_prompt_ok(*ctx, mm->src[0], x, mm)) {
        return 0;
    }
    const ggml_tensor * scale = cg->nodes[i + 1], * cap = cg->nodes[i + 3], * sqr = cg->nodes[i + 5];
    const int64_t k = ggml_nelements(mm);
    if (scale->src[0] != mm || cg->nodes[i + 4]->src[0] != cap || !ggml_cuda_gdn_single_use(cg, mm) || !ggml_cuda_gdn_single_use(cg, cap) ||
            !ggml_cuda_gdn_f32_vec(sqr, k) || sqr->ne[0] != mm->ne[0] || !ggml_cuda_dense_prompt_apart(sqr->data, ggml_nbytes(sqr), x->data, ggml_nbytes(x)) ||
            !ggml_cuda_prompt_half(*ctx, cg, i + 5, sqr)) {
        return 0;
    }
    ggml_dense_prompt_mul m;
    m.type     = mm->src[0]->type;
    m.w        = mm->src[0]->data;
    m.x        = x->data;
    m.x_stride = x->nb[1];
    m.x_half   = ggml_cuda_half_rows(*ctx, x, true);
    m.out      = sqr->data;
    m.out_kind = GGML_DENSE_PROMPT_OUT_SOFTCAP_SQR;
    m.scale    = ggml_get_op_params_f32(scale, 0);
    m.cap      = ggml_get_op_params_f32(cap, 0);
    m.n_col    = (int) mm->src[0]->ne[0];
    m.n_row    = (int) mm->ne[0];
    m.n_tok    = (int) ggml_nrows(mm);
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    ggml_cuda_fusion_trace("PROMPT_SOFTCAP");
    return 5;
}

// nobody but the nodes i ... j reads what they leave out: all but node j and the views of tensors from outside
static bool ggml_cuda_dense_prompt_closed(ggml_cgraph * cg, int i, int j) {
    std::vector<ggml_op> ops;
    std::vector<int>     outputs;
    for (int k = i; k <= j; k++) {
        const ggml_tensor * t = cg->nodes[k];
        ops.push_back(t->op);
        bool outside = false;
        if (t->view_src != nullptr && t->op != GGML_OP_MUL && t->op != GGML_OP_ADD) {
            outside = true;
            for (int m = i; m < k && outside; m++) {
                outside = cg->nodes[m] != t->view_src;
            }
        }
        if (k == j || outside) {
            outputs.push_back(k);
        }
    }
    return ggml_can_fuse_subgraph(cg, i, (int) ops.size(), ops.data(), outputs.data(), (int) outputs.size());
}

// the shared expert: MUL_MAT(gate), MUL_MAT(up) -> SWIGLU -> MUL_MAT(down), MUL_MAT(one row) -> SIGMOID -> MUL -> ADD
static int ggml_cuda_try_dense_prompt_shexp(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static constexpr ggml_op chain[8] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    if (i + 7 >= cg->n_nodes) {
        return 0;
    }
    for (int k = 1; k < 8; k++) {
        if (cg->nodes[i + k]->op != chain[k]) {
            return 0;
        }
    }
    ggml_tensor * const * n = cg->nodes + i;
    const ggml_tensor * glu = n[2], * down = n[3], * one = n[4], * sig = n[5], * mul = n[6], * add = n[7];
    const ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    const ggml_tensor * x    = n[0]->src[1];
    if (up == nullptr || !((gate == n[0] && up == n[1]) || (gate == n[1] && up == n[0])) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            n[1]->src[1] != x || down->src[1] != glu || one->src[1] != x || sig->src[0] != one || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            !((mul->src[0] == down && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == down)) || (add->src[0] != mul && add->src[1] != mul)) {
        return 0;
    }
    const ggml_tensor * rest = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t n_embd = x->ne[0], n_ff = gate->ne[0], n_tok = ggml_nelements(x) / n_embd;
    const ggml_type type = gate->src[0]->type;
    if (n_embd % 256 != 0 || n_ff % 256 != 0 || !ggml_dense_prompt_type_ok(type) || up->src[0]->type != type || !ggml_dense_prompt_type_ok(down->src[0]->type) ||
            !ggml_cuda_dense_prompt_weight(gate->src[0], ctx->device, n_embd, n_ff) || !ggml_cuda_dense_prompt_weight(up->src[0], ctx->device, n_embd, n_ff) ||
            !ggml_cuda_dense_prompt_weight(down->src[0], ctx->device, n_ff, n_embd) || !ggml_cuda_dense_prompt_weight(one->src[0], ctx->device, n_embd, 1) ||
            one->src[0]->type != GGML_TYPE_F32 || !ggml_cuda_dense_prompt_f32(x, n_embd, n_tok) || !ggml_cuda_dense_prompt_f32(rest, n_embd, n_tok) ||
            !ggml_cuda_dense_prompt_f32(add, n_embd, n_tok) || !ggml_cuda_dense_prompt_f32(gate, n_ff, n_tok) || !ggml_cuda_dense_prompt_f32(glu, n_ff, n_tok) ||
            !ggml_cuda_dense_prompt_closed(cg, i, i + 7)) {
        return 0;
    }
    // h and the gate of the tokens behind it: in an output of the first three nodes that the inputs and the sum do not touch
    const size_t need_h = GGML_PAD((size_t) (n_ff * n_tok) * sizeof(ggml_fp16_t), 256), need = need_h + n_tok * sizeof(float);
    char * h = nullptr;
    for (int k = 0; k < 3 && h == nullptr; k++) {
        char * p = (char *) n[k]->data;
        if (need <= ggml_nbytes(n[k]) && ggml_cuda_dense_prompt_apart(p, need, x->data, ggml_nbytes(x)) &&
                ggml_cuda_dense_prompt_apart(p, need, rest->data, ggml_nbytes(rest)) && ggml_cuda_dense_prompt_apart(p, need, add->data, ggml_nbytes(add))) {
            h = p;
        }
    }
    if (h == nullptr || !(add->data == rest->data || ggml_cuda_dense_prompt_apart(add->data, ggml_nbytes(add), rest->data, ggml_nbytes(rest)))) {
        ggml_cuda_fusion_trace("DENSE_PROMPT_SHEXP refused (scratch)");
        return 0;
    }
    ggml_dense_prompt_glu g;
    g.type     = type;
    g.gate     = gate->src[0]->data;
    g.up       = up->src[0]->data;
    g.shared   = (const float *) one->src[0]->data;
    g.x        = x->data;
    g.x_stride = n_embd * sizeof(float);
    g.h        = h;
    g.s        = (float *) (h + need_h);
    g.n_embd   = (int) n_embd;
    g.n_ff     = (int) n_ff;
    g.n_tok    = (int) n_tok;
    ggml_dense_prompt_glu_launch(g, ctx->stream());
    ggml_dense_prompt_mul m;
    m.type  = down->src[0]->type;
    m.w     = down->src[0]->data;
    m.x     = h;
    m.out   = (float *) add->data;
    m.add   = (const float *) rest->data;
    m.gate  = g.s;
    m.n_col = (int) n_ff;
    m.n_row = (int) n_embd;
    m.n_tok = (int) n_tok;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    ggml_cuda_fusion_trace("DENSE_PROMPT_SHEXP");
    return 7;
}

// R223: a single product with w would take the f16 kernel too (ggml_cuda_mul_mat)
static bool ggml_cuda_dense_prompt_route(const ggml_backend_cuda_context * ctx, const ggml_tensor * w, int64_t n_col, int64_t n_row, int64_t n_tok) {
    return n_col % 256 == 0 && ggml_dense_prompt_type_ok(w->type) && ggml_cuda_dense_prompt_weight(w, ctx->device, n_col, n_row) &&
           (!ggml_cuda_should_use_mmq(w->type, ggml_cuda_info().devices[ctx->device].cc, n_tok, 0) || (w->type == GGML_TYPE_Q8_0 && n_tok > 256));
}

// add = rest + mm, with nothing else that reads mm; nullptr: not so
static const ggml_tensor * ggml_cuda_dense_prompt_rest(ggml_cgraph * cg, int i, int j, const ggml_tensor * mm, int64_t n_row, int64_t n_tok) {
    const ggml_tensor * add = j < cg->n_nodes ? cg->nodes[j] : nullptr;
    if (add == nullptr || add->op != GGML_OP_ADD || !ggml_cuda_dense_prompt_f32(add, n_row, n_tok)) {
        return nullptr;
    }
    const int k = ggml_cuda_hc_seg_reads(add->src[0], mm, n_row * n_tok) ? 0 : 1;
    const ggml_tensor * rest = add->src[1 - k];
    const bool ok = ggml_cuda_hc_seg_reads(add->src[k], mm, n_row * n_tok) && ggml_cuda_dense_prompt_f32(rest, n_row, n_tok) && rest->data != mm->data &&
        (add->data == rest->data || ggml_cuda_dense_prompt_apart(add->data, ggml_nbytes(add), rest->data, ggml_nbytes(rest))) && ggml_cuda_dense_prompt_closed(cg, i, j);
    return ok ? rest : nullptr;
}

// R223: MUL_MAT(gate), MUL_MAT(up) -> SWIGLU -> MUL_MAT(down) [-> ADD]. What is between the matrices stays f16 and is written twice
// instead of three times as f32
static int ggml_cuda_try_dense_prompt_ffn(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static constexpr ggml_op chain[4] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT };
    const ggml_tensor * n[4];
    int j = i;
    for (int k = 0; k < 4; k++) {
        j = k == 0 ? i : ggml_cuda_hc_seg_next(cg, j + 1);
        if (j >= cg->n_nodes || cg->nodes[j]->op != chain[k]) {
            return 0;
        }
        n[k] = cg->nodes[j];
    }
    const ggml_tensor * glu = n[2], * down = n[3], * gate = glu->src[0], * up = glu->src[1], * x = n[0]->src[1];
    if (up == nullptr || !((gate == n[0] && up == n[1]) || (gate == n[1] && up == n[0])) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            n[1]->src[1] != x || down->src[1] != glu) {
        return 0;
    }
    const int64_t n_embd = x->ne[0], n_ff = gate->ne[0], n_out = down->ne[0], n_tok = ggml_nelements(x) / n_embd;
    if (n_ff % 256 != 0 || !ggml_cuda_dense_prompt_route(ctx, gate->src[0], n_embd, n_ff, n_tok) || !ggml_cuda_dense_prompt_route(ctx, up->src[0], n_embd, n_ff, n_tok) ||
            !ggml_cuda_dense_prompt_route(ctx, down->src[0], n_ff, n_out, n_tok) || !ggml_cuda_dense_prompt_f32(x, n_embd, n_tok) || !ggml_cuda_dense_prompt_f32(gate, n_ff, n_tok) ||
            !ggml_cuda_dense_prompt_f32(up, n_ff, n_tok) || !ggml_cuda_dense_prompt_f32(glu, n_ff, n_tok) || !ggml_cuda_dense_prompt_f32(down, n_out, n_tok)) {
        return 0;
    }
    for (const ggml_tensor * t : { gate, up, down }) {
        if (ggml_get_op_params_i32(t, 0) != GGML_PREC_DEFAULT) {
            return 0;
        }
    }
    const int           j_add = ggml_cuda_hc_seg_next(cg, j + 1);
    const ggml_tensor * rest  = ggml_cuda_dense_prompt_rest(cg, i, j_add, down, n_out, n_tok);
    const ggml_tensor * out   = rest != nullptr ? cg->nodes[j_add] : down;
    if (rest == nullptr && !ggml_cuda_dense_prompt_closed(cg, i, j)) {
        return 0;
    }
    // one half of an output of the first three nodes that the inputs and the result do not touch
    const size_t need = (size_t) (n_ff * n_tok) * sizeof(ggml_fp16_t);
    char * h = nullptr;
    for (int k = 0; k < 6 && h == nullptr; k++) {
        char * p = (char *) n[k / 2]->data + k % 2 * need;
        if (ggml_cuda_dense_prompt_apart(p, need, x->data, ggml_nbytes(x)) && ggml_cuda_dense_prompt_apart(p, need, out->data, ggml_nbytes(out)) &&
                (rest == nullptr || ggml_cuda_dense_prompt_apart(p, need, rest->data, ggml_nbytes(rest)))) {
            h = p;
        }
    }
    if (h == nullptr) {
        ggml_cuda_fusion_trace("DENSE_PROMPT_FFN refused (scratch)");
        return 0;
    }
    ggml_dense_prompt_mul m;
    m.type     = gate->src[0]->type;
    m.w        = gate->src[0]->data;
    m.x        = x->data;
    m.x_stride = n_embd * sizeof(float);
    m.out      = h;
    m.out_kind = GGML_DENSE_PROMPT_OUT_SILU;
    m.n_col    = (int) n_embd;
    m.n_row    = (int) n_ff;
    m.n_tok    = (int) n_tok;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    m.type     = up->src[0]->type;
    m.w        = up->src[0]->data;
    m.out_kind = GGML_DENSE_PROMPT_OUT_TIMES;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    m.type     = down->src[0]->type;
    m.w        = down->src[0]->data;
    m.x        = h;
    m.x_stride = 0;
    m.out      = out->data;
    m.out_kind = GGML_DENSE_PROMPT_OUT_F32;
    m.add      = rest != nullptr ? (const float *) rest->data : nullptr;
    m.n_col    = (int) n_ff;
    m.n_row    = (int) n_out;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    ggml_cuda_fusion_trace(rest != nullptr ? "DENSE_PROMPT_FFN" : "DENSE_PROMPT_FFN (no sum)");
    return (rest != nullptr ? j_add : j) - i;
}

// R223: MUL_MAT -> ADD, the same bits as the two nodes
static int ggml_cuda_try_dense_prompt_add(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const ggml_tensor * mm = cg->nodes[i], * x = mm->src[1];
    const int64_t n_col = mm->src[0]->ne[0], n_row = mm->ne[0], n_tok = ggml_nelements(mm) / n_row;
    const int     j     = ggml_cuda_hc_seg_next(cg, i + 1);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_ADD || ggml_get_op_params_i32(mm, 0) != GGML_PREC_DEFAULT || !ggml_cuda_dense_prompt_f32(mm, n_row, n_tok) ||
            !ggml_cuda_dense_prompt_f32(x, n_col, n_tok) || !ggml_cuda_dense_prompt_route(ctx, mm->src[0], n_col, n_row, n_tok)) {
        return 0;
    }
    const ggml_tensor * add = cg->nodes[j], * rest = ggml_cuda_dense_prompt_rest(cg, i, j, mm, n_row, n_tok);
    if (rest == nullptr || !ggml_cuda_dense_prompt_apart(add->data, ggml_nbytes(add), x->data, ggml_nbytes(x))) {
        return 0;
    }
    ggml_dense_prompt_mul m;
    m.type     = mm->src[0]->type;
    m.w        = mm->src[0]->data;
    m.x        = x->data;
    m.x_stride = n_col * sizeof(float);
    m.out      = add->data;
    m.add      = (const float *) rest->data;
    m.n_col    = (int) n_col;
    m.n_row    = (int) n_row;
    m.n_tok    = (int) n_tok;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    ggml_cuda_fusion_trace("DENSE_PROMPT_ADD");
    return j - i;
}

// the gated output of a GDN or an attention layer: [RMS_NORM(x) -> MUL(w) ->] CONT(z) -> SIGMOID -> MUL -> MUL_MAT(out)
static int ggml_cuda_try_dense_prompt_gated(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static constexpr ggml_op chain[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT };
    const int first = cg->nodes[i]->op == GGML_OP_RMS_NORM ? 0 : 2;
    const ggml_tensor * n[6] = {};
    int j = i;
    for (int k = first; k < 6; k++) {
        if (k > first) {
            j = ggml_cuda_hc_seg_next(cg, j + 1);
        }
        if (j >= cg->n_nodes || cg->nodes[j]->op != chain[k]) {
            return 0;
        }
        n[k] = cg->nodes[j];
    }
    const ggml_tensor * rms = n[0], * scaled = n[1], * cont = n[2], * sig = n[3], * mul = n[4], * mm = n[5];
    const ggml_tensor * z   = cont->src[0];
    const int64_t n_col = mm->src[0]->ne[0], n_row = mm->src[0]->ne[1], n_tok = ggml_nelements(mm->src[1]) / n_col;
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || n_col % 2048 != 0 || n_tok <= 32 || !ggml_cuda_hc_seg_reads(sig->src[0], cont, n_col * n_tok) ||
            !ggml_cuda_hc_seg_reads(mm->src[1], mul, n_col * n_tok) || !ggml_dense_prompt_type_ok(mm->src[0]->type) ||
            !ggml_cuda_dense_prompt_weight(mm->src[0], ctx->device, n_col, n_row) || !ggml_cuda_dense_prompt_f32(mm, n_row, n_tok) ||
            !ggml_are_same_shape(mul->src[0], mul->src[1])) {
        return 0;
    }
    ggml_dense_prompt_gate g;
    // the other factor may be a reshape, but not one of something in between
    const ggml_tensor * a = ggml_cuda_hc_seg_reads(mul->src[1], sig, n_col * n_tok) ? mul->src[0] : ggml_cuda_hc_seg_reads(mul->src[0], sig, n_col * n_tok) ? mul->src[1] : nullptr;
    const ggml_tensor * x = a;
    if (a == nullptr) {
        return 0;
    }
    if (rms != nullptr) {
        const ggml_tensor * w = scaled->src[0] == rms ? scaled->src[1] : scaled->src[0];
        if (a != scaled || (scaled->src[0] != rms && scaled->src[1] != rms) || rms->src[0]->ne[0] != 128 || !ggml_cuda_dense_prompt_weight(w, ctx->device, 128, 1) || w->type != GGML_TYPE_F32) {
            return 0;
        }
        x     = rms->src[0];
        g.w   = (const float *) w->data;
        g.eps = ggml_get_op_params_f32(rms, 0);
    }
    if (!ggml_cuda_dense_prompt_f32(x, x->ne[0], ggml_nelements(x) / x->ne[0]) || ggml_nelements(x) != n_col * n_tok || z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float)) {
        return 0;
    }
    // z: a row per token, or heads with something between them
    const int64_t head = z->ne[0];
    if (head == n_col && z->ne[1] == n_tok && ggml_nelements(z) == n_col * n_tok) {
        g.z_stride = z->nb[1];
        g.z_head   = 256 * sizeof(float);
    } else if (head == 256 && z->ne[1] * 256 == n_col && z->ne[2] == n_tok && z->ne[3] == 1) {
        g.z_stride = z->nb[2];
        g.z_head   = z->nb[1];
    } else {
        return 0;
    }
    if (!ggml_cuda_dense_prompt_closed(cg, i, j)) {
        return 0;
    }
    const size_t need = (size_t) (n_col * n_tok) * sizeof(ggml_fp16_t);
    char * h = nullptr;
    for (const ggml_tensor * t : { scaled, cont, sig, mul }) {
        for (int half = 0; t != nullptr && half < 2 && h == nullptr; half++) {
            char * p = (char *) t->data + half * need;
            if (ggml_cuda_dense_prompt_apart(p, need, x->data, ggml_nbytes(x)) && ggml_cuda_dense_prompt_apart(p, need, z->data, ggml_nbytes(z)) &&
                    ggml_cuda_dense_prompt_apart(p, need, mm->data, ggml_nbytes(mm))) {
                h = p;
            }
        }
    }
    if (h == nullptr) {
        ggml_cuda_fusion_trace("DENSE_PROMPT_GATED refused (scratch)");
        return 0;
    }
    g.x        = x->data;
    g.x_stride = n_col * sizeof(float);
    g.z        = z->data;
    g.out      = h;
    g.n_col    = (int) n_col;
    g.n_tok    = (int) n_tok;
    ggml_dense_prompt_gate_launch(g, ctx->stream());
    ggml_dense_prompt_mul m;
    m.type  = mm->src[0]->type;
    m.w     = mm->src[0]->data;
    m.x     = h;
    m.out   = (float *) mm->data;
    m.n_col = (int) n_col;
    m.n_row = (int) n_row;
    m.n_tok = (int) n_tok;
    ggml_dense_prompt_mul_launch(m, ctx->stream());
    ggml_cuda_fusion_trace("DENSE_PROMPT_GATED");
    return j - i;
}

// RMS_NORM -> SCALE over heads of 128, in place of a view with a row per token
static int ggml_cuda_try_dense_prompt_l2(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const ggml_tensor * rms = cg->nodes[i], * scale = i + 1 < cg->n_nodes ? cg->nodes[i + 1] : nullptr;
    const ggml_tensor * x   = rms->src[0];
    if (scale == nullptr || scale->op != GGML_OP_SCALE || scale->src[0] != rms || ggml_get_op_params_f32(scale, 1) != 0.0f || x->type != GGML_TYPE_F32 || x->ne[0] != 128 ||
            x->ne[1] % 16 != 0 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] != 128 * sizeof(float) || scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
            !ggml_can_fuse(cg, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }) ||
            !(ggml_cuda_dense_prompt_apart(scale->data, ggml_nbytes(scale), x->data, ggml_nbytes(x)) || (scale->data == x->data && ggml_is_contiguous(x)))) {
        return 0;
    }
    ggml_dense_prompt_l2 l;
    l.x        = x->data;
    l.x_stride = x->nb[2];
    l.out      = (float *) scale->data;
    l.eps      = ggml_get_op_params_f32(rms, 0);
    l.scale    = ggml_get_op_params_f32(scale, 0);
    l.n_head   = (int) x->ne[1];
    l.n_tok    = (int) x->ne[2];
    ggml_dense_prompt_l2_launch(l, ctx->stream());
    ggml_cuda_fusion_trace("DENSE_PROMPT_L2");
    return 1;
}

static int ggml_cuda_try_dense_prompt(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_DENSE_PROMPT");
        return v == nullptr || atoi(v) != 0;
    }();
    const ggml_tensor * n = cg->nodes[i];
    if (!enabled || (n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_RMS_NORM && n->op != GGML_OP_CONT) || n->ne[0] == 0 || ctx->curr_stream_no != 0 ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx->device].cc)) {
        return 0;
    }
    if (n->op == GGML_OP_MUL_MAT) {
        if (ggml_nelements(n) / n->ne[0] <= 32) {
            return 0;
        }
        int k = ggml_cuda_try_dense_prompt_softcap(ctx, cg, i);
        if (k > 0 || ggml_cuda_half_rows(*ctx, n->src[1], false)) {
            return k;
        }
        k = ggml_cuda_fusion_skipped("DENSE_PROMPT_SHEXP") ? 0 : ggml_cuda_try_dense_prompt_shexp(ctx, cg, i);
        if (k == 0 && !ggml_cuda_fusion_skipped("DENSE_PROMPT_FFN")) {
            k = ggml_cuda_try_dense_prompt_ffn(ctx, cg, i);
        }
        if (k == 0 && !ggml_cuda_fusion_skipped("DENSE_PROMPT_ADD")) {
            k = ggml_cuda_try_dense_prompt_add(ctx, cg, i);
        }
        return k;
    }
    if (const int k = ggml_cuda_fusion_skipped("DENSE_PROMPT_GATED") ? 0 : ggml_cuda_try_dense_prompt_gated(ctx, cg, i); k > 0) {
        return k;
    }
    return n->op != GGML_OP_RMS_NORM || n->ne[2] <= 32 || ggml_cuda_fusion_skipped("DENSE_PROMPT_L2") ? 0 : ggml_cuda_try_dense_prompt_l2(ctx, cg, i);
}
#endif

// at node i: launch the segment if it starts here; returns the nodes to skip (0: not matched, or verify mode)
static int ggml_cuda_hc_seg_try(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_HC_SEG");
        return v != nullptr && atoi(v) != 0;  // off by default: slower than the launches it replaces (R172 4g)
    }();
    static int trace_left = [] {
        const char * v = getenv("GGML_CUDA_HC_SEG_TRACE");
        return v ? atoi(v) : 0;
    }();
    const ggml_tensor * n = cg->nodes[i];
    if (!enabled || ggml_cuda_fusion_skipped("HC_SEG") || (n->op != GGML_OP_SCALE && n->op != GGML_OP_RMS_NORM) ||
            ctx->curr_stream_no != 0) {
        return 0;
    }
    ggml_cuda_hc_seg_state & st = ggml_cuda_hc_seg_states[ctx->device];
    if (st.failed) {
        return 0;
    }
    if (st.err != nullptr && *(volatile unsigned int *) st.err != 0) {
        st.failed = true;
        GGML_LOG_ERROR("%s: device %d: a grid barrier of the hc segment timed out; the segment kernel is off from now on\n",
                       __func__, ctx->device);
        return 0;
    }
    ggml_cuda_hc_seg_match_t m;
    const char * why = nullptr;
    if (!ggml_cuda_hc_seg_match(ctx, cg, i, m, why)) {
        if (why != nullptr && trace_left > 0) {
            trace_left--;
            GGML_LOG_INFO("%s: %s at node %d: %s\n", __func__, n->name, i, why);
        }
        return 0;
    }
    if (m.a.n_tok != 1) {
        return 0;
    }
    // The original nodes run one after another, so the allocator may give an output the bytes of an input that
    // is dead by then. The kernel writes res_out and xn after barrier 1, when block_out, post and res are no
    // longer read. What it does not order are the writes between barriers 1 and 2 (res_out, xn, lo[0:n_lo])
    // and after barrier 2 (mixed and lo[n_lo:] while phase C reads lo and DSV4_HC_PRE reads xn): any overlap
    // there sends the segment to the original nodes.
    {
        const size_t nres = (size_t) m.a.n_embd*m.a.hc*sizeof(float);
        auto overlap = [](const void * p, size_t n, const void * q, size_t k) {
            return p != nullptr && q != nullptr && (const char *) p < (const char *) q + k && (const char *) q < (const char *) p + n;
        };
        const ggml_cuda_hc_seg_args & c = m.a;
        const size_t nlo = (size_t) c.down_rows*sizeof(float);
        const size_t nmx = (size_t) c.n_embd*sizeof(float);
        bool bad = overlap(c.xn, nres, c.lo, nlo) || overlap(c.xn, nres, c.mixed, nmx) || overlap(c.mixed, nmx, c.lo, nlo);
        if (c.block_out != nullptr) {
            bad = bad || overlap(c.res_out, nres, c.xn, nres) || overlap(c.res_out, nres, c.lo, nlo);
        }
        if (bad) {
            static bool logged[GGML_CUDA_MAX_DEVICES] = {};
            if (!logged[ctx->device] || trace_left > 0) {
                logged[ctx->device] = true;
                trace_left = std::max(0, trace_left - 1);
                GGML_LOG_INFO("%s: device %d: %s at node %d: two outputs (or an output and a later input) share bytes; "
                              "the segment runs as the original nodes\n", __func__, ctx->device, n->name, i);
            }
            return 0;
        }
    }
    const int grid = ggml_cuda_hc_seg_grid(ctx->device, m.a.n_embd);
    if (grid < m.a.hc || !ggml_cuda_hc_seg_alloc(ctx, st)) {
        return 0;
    }
    ggml_cuda_hc_seg_args & a = m.a;
    a.bar   = st.bar;
    a.err   = st.err_dev;
    a.xn_q8 = st.xn_q8;
    if ((size_t) a.n_embd*a.hc/QK8_1*sizeof(block_q8_1) > GGML_CUDA_HC_SEG_XNQ8_BYTES) {
        return 0;
    }

    ggml_cuda_fusion_trace("HC_SEG");
    if (ggml_cuda_hc_seg_verify_enabled()) {
        // the kernel writes into scratch; the original nodes run as usual and are compared after the DSV4_HC_PRE
        const int nres = a.n_embd*a.hc;
        if (st.scratch == nullptr || st.pend_pre != nullptr || 2*nres + a.down_rows + a.n_embd > GGML_CUDA_HC_SEG_SCRATCH_F32) {
            return 0;
        }
        float * s_res = st.scratch;
        float * s_xn  = s_res + nres;
        float * s_lo  = s_xn + nres;
        float * s_mix = s_lo + a.down_rows;
        st.pend_pre = m.pre;
        st.pend_n[0] = m.post ? nres : 0;  st.pend_a[0] = s_res; st.pend_b[0] = (const float *) a.res_out;
        st.pend_n[1] = nres;               st.pend_a[1] = s_xn;  st.pend_b[1] = a.xn;
        st.pend_n[2] = a.down_rows;        st.pend_a[2] = s_lo;  st.pend_b[2] = a.lo;
        st.pend_n[3] = a.n_embd;           st.pend_a[3] = s_mix; st.pend_b[3] = a.mixed;
        if (m.post) {
            a.res_out = s_res;
        }
        a.xn       = s_xn;
        a.lo       = s_lo;
        a.mixed    = s_mix;
        a.mixed_q8 = nullptr;
        ggml_cuda_hc_seg_launch(a, grid, ctx->stream());
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    // the q8_1 copy of mixed for the matmul that reads it (K9), searched from the DSV4_HC_PRE on
    const int q8_node = ctx->q8_node;
    ctx->q8_node = m.end;
    const ggml_cuda_q8_out q8 = ggml_cuda_q8_produce(*ctx, m.pre);
    ctx->q8_node = q8_node;
    a.mixed_q8             = q8.y;
    a.mixed_q8_ne10        = q8.ne10;
    a.mixed_q8_ne10_padded = q8.ne10_padded;
    a.prof                 = st.prof;
    const int prof_mode = st.prof != nullptr ? ggml_cuda_hc_seg_prof_enabled() : 0;
    const int nres_seg  = a.n_embd*a.hc;
    if (prof_mode == 2 && st.scratch != nullptr && 2*nres_seg + a.down_rows + a.n_embd <= GGML_CUDA_HC_SEG_SCRATCH_F32) {
        ggml_cuda_hc_seg_args cold = a;
        cold.res_out  = a.block_out != nullptr ? st.scratch : nullptr;
        cold.xn       = st.scratch + nres_seg;
        cold.lo       = st.scratch + 2*nres_seg;
        cold.mixed    = st.scratch + 2*nres_seg + a.down_rows;
        cold.mixed_q8 = nullptr;
        cold.prof     = st.prof + HC_SEG_PROF_WORDS;
        ggml_cuda_hc_seg_launch(cold, grid, ctx->stream());
    }
    ggml_cuda_hc_seg_launch(a, grid, ctx->stream());
    CUDA_CHECK(cudaGetLastError());
#if defined(GGML_USE_HIP)
    if (prof_mode != 0 && ++st.n_launch % 1024 == 0) {
        // the averages so far; read only outside a graph capture (a blocking copy)
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &cap));
        if (cap == cudaStreamCaptureStatusNone) {
            int khz = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ctx->device));
            for (int which = 0; which < (prof_mode == 2 ? 2 : 1); ++which) {
                unsigned long long sums[HC_SEG_PROF_NSUM + 1];
                CUDA_CHECK(cudaMemcpy(sums, st.prof + which*HC_SEG_PROF_WORDS + HC_SEG_PROF_SUMS, sizeof(sums),
                                      cudaMemcpyDeviceToHost));
                const unsigned long long n = sums[HC_SEG_PROF_NSUM];
                if (n == 0 || khz <= 0) {
                    continue;
                }
                double us[HC_SEG_PROF_NSUM];
                for (int k = 0; k < HC_SEG_PROF_NSUM; ++k) {
                    us[k] = 1000.0 * (double) sums[k] / (double) n / khz;
                }
                GGML_LOG_INFO("hc segment prof%s: device %d, grid %d, %llu launches (clock %d kHz), mean us: phase A %.2f, "
                              "barrier 1 last arrival %.2f, barrier 1 release %.2f, phase B %.2f, barrier 2 last arrival %.2f, "
                              "barrier 2 release %.2f, phases C+D %.2f, kernel %.2f\n",
                              prof_mode == 2 ? (which == 0 ? " (warm)" : " (cold)") : "", ctx->device, grid, n, khz,
                              us[0], us[1], us[2], us[3], us[4], us[5], us[6], us[7]);
            }
        }
    }
#endif // defined(GGML_USE_HIP)
    return m.end - i;
}

// R172 K18 verify (GGML_CUDA_HC_SEG_VERIFY=1 with K18 on): kernel C of the pending segment, run on the original
// lo and xn once its DSV4_HC_PRE has run, into the scratch the comparison reads
static ggml_cuda_hc_seg_args ggml_cuda_k18_pend[GGML_CUDA_MAX_DEVICES];
static bool                  ggml_cuda_k18_pend_on[GGML_CUDA_MAX_DEVICES] = {};

// verify mode: after the original DSV4_HC_PRE of a pending segment ran, compare
static void ggml_cuda_hc_seg_after_node(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    ggml_cuda_hc_seg_state & st = ggml_cuda_hc_seg_states[ctx->device];
    if (st.pend_pre == nullptr || node != st.pend_pre) {
        return;
    }
    if (ggml_cuda_k18_pend_on[ctx->device]) {
        ggml_cuda_hc_gate_launch(ggml_cuda_k18_pend[ctx->device], ctx->stream());
        ggml_cuda_k18_pend_on[ctx->device] = false;
    }
    for (int k = 0; k < 4; k++) {
        if (st.pend_n[k] > 0) {
            ggml_cuda_hc_seg_compare<<<(st.pend_n[k] + 255)/256, 256, 0, ctx->stream()>>>(
                st.pend_a[k], st.pend_b[k], st.pend_n[k], st.counts, k + 1);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    st.n_verified++;
    st.pend_pre = nullptr;
}

// try and fuse nodes and return the number of nodes to skip
static std::unordered_set<const void *> ggml_cuda_gdn_pair_skip_set;
static bool ggml_cuda_gdn_pair_consume(const ggml_tensor * node) {
    if (!node->data) {
        return false;
    }
    const auto it = ggml_cuda_gdn_pair_skip_set.find(node->data);
    if (it == ggml_cuda_gdn_pair_skip_set.end()) {
        return false;
    }
    ggml_cuda_gdn_pair_skip_set.erase(it);
    return true;
}

// R172 K16: the decode MoE tails as epilogues of the one-warp-per-row MMVQ (mul_mat_vec_q_warp_row_epi), bit-exact.
// GGML_CUDA_MOE_TAIL_FUSE=0 turns both off, =1 only the routed sum (F1), =2 only the shared-expert tail (F2).
static int ggml_cuda_moe_tail_fuse_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_MOE_TAIL_FUSE");
        return env == nullptr ? 3 : atoi(env);
    }();
    return mode;
}

// GGML_CUDA_MOE_TAIL_TRACE=N logs the first N fused or refused chains (K16 and K18)
static bool ggml_cuda_moe_tail_trace(const char * what, const ggml_tensor * node) {
    static const int limit = [] {
        const char * env = getenv("GGML_CUDA_MOE_TAIL_TRACE");
        return env ? atoi(env) : 0;
    }();
    static std::atomic<int> n{0};
    if (limit > 0 && n.fetch_add(1) < limit) {
        GGML_LOG_INFO("R172 fuse: %s at %s\n", what, node->name);
    }
    return false;
}

// GGML_R172_NODE_STAMPS: the launches of a fusion from node i on get a slot of their own
static void ggml_cuda_rows_stamp(ggml_backend_cuda_context * ctx, int i);
// R199: device memory that the launches of one fusion hand to each other (runtime_decode_rows.inc)
static constexpr size_t GGML_CUDA_ROWS_SCRATCH = 512 * 1024;
static char * ggml_cuda_rows_scratch(ggml_backend_cuda_context * ctx);

static bool ggml_cuda_r172_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// t has no other readers than the nodes with the sources s1 and s2, which reach it through views and reshapes
static bool ggml_cuda_hc_seg_private(const ggml_cgraph * cg, const ggml_tensor * t, const ggml_tensor * s1, const ggml_tensor * s2) {
    std::vector<const ggml_tensor *> own = { t };
    int inner = 0;
    for (const ggml_tensor * q : { s1, s2 }) {
        for (; q != t; q = q->src[0]) {
            if (q == nullptr || (q->op != GGML_OP_VIEW && q->op != GGML_OP_RESHAPE)) {
                return false;
            }
            if (std::find(own.begin(), own.end(), q) != own.end()) {
                break;
            }
            own.push_back(q);
            inner++;
        }
    }
    int uses = 0;
    for (const ggml_tensor * q : own) {
        if ((q->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        uses += ggml_cuda_gdn_use_count(cg, q);
    }
    return uses == inner + 2;
}

// R172 K18: the decode hc segment (the chain of ggml_cuda_hc_seg_match, starting at its hc_post) as kernel A, the
// down matmul and kernel C (dsv4-hc.cuh): 3 launches instead of 6, bit-identical. GGML_CUDA_HC_SPLIT=0 turns it off.
static int ggml_cuda_try_hc_split_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    // 2 (diagnostic): kernel A only, the rest of the segment runs as the original nodes
    static const int mode = [] {
        const char * v = getenv("GGML_CUDA_HC_SPLIT");
        return v == nullptr ? 1 : atoi(v);
    }();
    // a segment starts at its gated hc_post (SCALE) or, when that chain does not fuse (the original nodes ran it), at
    // the RMS_NORM
    const ggml_tensor * n = cg->nodes[i];
    if (mode == 0 || ggml_cuda_fusion_skipped("HC_SPLIT") || (n->op != GGML_OP_SCALE && n->op != GGML_OP_RMS_NORM && n->op != GGML_OP_CONT) ||
            ctx->curr_stream_no != 0) {
        return 0;
    }
    // R199: also the rows of a decode-sized batch (GGML_CUDA_HC_ROWS=0: one token only)
    static const bool rows = [] {
        const char * v = getenv("GGML_CUDA_HC_ROWS");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_cuda_hc_seg_match_t m;
    const char * why = nullptr;
    if (!ggml_cuda_hc_seg_match(ctx, cg, i, m, why) || (m.a.n_tok != 1 && !rows)) {
        if (why != nullptr && n->op != GGML_OP_RMS_NORM) {
            ggml_cuda_moe_tail_trace(why, n);
        }
        return 0;
    }
    // n_embd 2048 only: kernel A sums two squares per thread there, which no reassociation can reorder; wider rows
    // would need their own bit-exact check against rms_norm_f32 (-ffast-math)
    if (m.a.n_embd != 2048) {
        return 0;
    }
    ggml_cuda_hc_seg_args a = m.a;

    // the kernels order reads before writes only per thread (A) or not at all (C, against other blocks)
    const size_t nres = (size_t) a.n_embd*a.hc*a.n_tok*sizeof(float);
    const size_t nemb = (size_t) a.n_embd*a.n_tok*sizeof(float);
    const size_t nlo  = (size_t) a.down_rows*a.n_tok*sizeof(float);
    size_t       npo  = (size_t) ((a.n_tok - 1)*a.post_stride + a.hc)*sizeof(float);
    auto ov = [](const void * p, size_t np, const void * q, size_t nq) {
        return (const char *) p < (const char *) q + nq && (const char *) q < (const char *) p + np;
    };
    // R199: the allocator likes to put xn on bytes that another block of kernel A still reads. Only this segment reads xn (the
    // down matmul through the q8_1 copy that A writes, and kernel C), so it goes to the scratch then
    const bool verify = ggml_cuda_hc_seg_verify_enabled();
    bool xn_side = !verify && m.post != nullptr && nres <= GGML_CUDA_ROWS_SCRATCH &&
                   (ov(a.xn, nres, a.block_out, nemb) || ov(a.xn, nres, a.post, npo) || ov(a.xn, nres, a.res_out, nres) ||
                    (ov(a.xn, nres, a.res, nres) && (const void *) a.xn != (const void *) a.res)) &&
                   ggml_cuda_should_use_mmvq(GGML_TYPE_Q8_0, ggml_cuda_info().devices[ctx->device].cc, a.n_tok) &&
                   ggml_cuda_hc_seg_private(cg, m.mul, m.mm1->src[1], m.pre->src[0]);
    if (xn_side) {
        float * side = (float *) ggml_cuda_rows_scratch(ctx);
        xn_side = side != nullptr;
        a.xn    = xn_side ? side : a.xn;
    }
    // several rows: when an output lies on the hc_post weights, the CONT that takes them out of lo runs as before
    bool run_cont = false;
    if (m.cont != nullptr && (ov(a.res_out, nres, a.post, npo) || ov(a.xn, nres, a.post, npo))) {
        run_cont      = true;
        a.post        = (const float *) m.cont->data;
        a.post_stride = a.hc;
        npo           = ggml_nbytes(m.cont);
    }
    // the check writes the results of kernel A elsewhere, where nothing overlaps
    const bool bad_a = m.post == nullptr || (!verify && (
                       ov(a.res_out, nres, a.block_out, nemb) || ov(a.res_out, nres, a.post, npo) ||
                       (ov(a.res_out, nres, a.res, nres) && (const void *) a.res_out != (const void *) a.res) ||
                       ov(a.xn, nres, a.block_out, nemb) || ov(a.xn, nres, a.post, npo) ||
                       (ov(a.xn, nres, a.res, nres) && (const void *) a.xn != (const void *) a.res) ||
                       ov(a.xn, nres, a.res_out, nres)));
    const bool bad_c = ov(a.lo, nlo, a.xn, nres) || ov(a.mixed, nemb, a.lo, nlo) || ov(a.mixed, nemb, a.xn, nres);
    if (bad_c) {
        return ggml_cuda_moe_tail_trace("K18 refused (kernel C aliasing)", n);
    }
    // bad_a: the allocator gave xn or res_out bytes that another block of kernel A still reads; those segments keep
    // the original hc_post and rms_norm launches and fuse only the rest (4 launches instead of 6)
    if (verify) {
        // kernel A now into scratch (its inputs are intact), kernel C after the original DSV4_HC_PRE
        ggml_cuda_hc_seg_state & st = ggml_cuda_hc_seg_states[ctx->device];
        const int nr = a.n_embd*a.hc*a.n_tok;
        if (run_cont || !ggml_cuda_hc_seg_alloc(ctx, st) || st.scratch == nullptr || st.pend_pre != nullptr ||
                2*nr + a.n_embd*a.n_tok > GGML_CUDA_HC_SEG_SCRATCH_F32) {
            return 0;  // run_cont: checked at the SCALE behind it
        }
        ggml_cuda_hc_seg_args va = a;
        va.res_out = st.scratch;
        va.xn      = st.scratch + nr;
        va.xn_q8   = nullptr;
        if (!bad_a) {
            ggml_cuda_hc_norm_launch(va, ctx->stream());
        }
        ggml_cuda_hc_seg_args vc = a;
        vc.mixed    = st.scratch + 2*nr;
        vc.mixed_q8 = nullptr;
        ggml_cuda_k18_pend[ctx->device]    = vc;
        ggml_cuda_k18_pend_on[ctx->device] = true;
        st.pend_pre  = m.pre;
        st.pend_n[0] = bad_a ? 0 : nr; st.pend_a[0] = va.res_out; st.pend_b[0] = a.res_out;
        st.pend_n[1] = bad_a ? 0 : nr; st.pend_a[1] = va.xn;      st.pend_b[1] = a.xn;
        st.pend_n[2] = 0;
        st.pend_n[3] = a.n_embd*a.n_tok; st.pend_a[3] = vc.mixed; st.pend_b[3] = a.mixed;
        return 0;
    }

    int mul_idx = -1;
    int mm1_idx = -1;
    for (int k = i; k <= m.end; ++k) {
        mul_idx = cg->nodes[k] == m.mul ? k : mul_idx;
        mm1_idx = cg->nodes[k] == m.mm1 ? k : mm1_idx;
    }
    GGML_ASSERT(mul_idx > i && mm1_idx > mul_idx && m.end > mm1_idx);

    const int q8_node = ctx->q8_node;
    ggml_cuda_q8_out q8x;
    if (!bad_a) {
        ctx->q8_node = mul_idx;
        q8x = ggml_cuda_q8_produce(*ctx, m.mul);
        ctx->q8_node = q8_node;
        if (xn_side && q8x.y == nullptr) {
            return ggml_cuda_moe_tail_trace("K18 refused (no q8_1 copy of xn)", n);
        }
    }
    if (m.cont != nullptr && (run_cont || bad_a)) {
        ggml_cuda_dup(*ctx, m.cont);
    }

    // A, with the q8_1 copy of xn that the down matmul then finds (K8/K9); or the two original launches, the fused
    // gated hc_post and the fused RMS_NORM -> MUL (which writes that copy itself)
    if (!bad_a) {
        a.xn_q8             = q8x.y;
        a.xn_q8_ne10        = q8x.ne10;
        a.xn_q8_ne10_padded = q8x.ne10_padded;
        ggml_cuda_hc_norm_launch(a, ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    } else {
        GGML_ASSERT(cg->nodes[mul_idx - 1]->op == GGML_OP_RMS_NORM);
        if (m.post != nullptr) {
            ctx->q8_node = m.scale;
            ggml_cuda_op_dsv4_hc_post(*ctx, m.post, cg->nodes[m.scale], cg->nodes[m.scale + 2]);
        }
        ctx->q8_node = mul_idx - 1;
        ggml_cuda_op_rms_norm_fused(*ctx, cg->nodes[mul_idx - 1], m.mul);
    }
    if (mode == 2) {
        ctx->q8_node = q8_node;
        ggml_cuda_fusion_trace("HC_SPLIT");
        return mul_idx - i;
    }

    ctx->q8_node = mm1_idx;
    ggml_cuda_rows_stamp(ctx, mm1_idx);
    ggml_cuda_mul_mat(*ctx, m.mm1->src[0], m.mm1->src[1], m.mm1);
    ggml_cuda_rows_stamp(ctx, m.end);

    // C, with the q8_1 copy of mixed for the matmul that reads it, searched from the DSV4_HC_PRE on
    ctx->q8_node = m.end;
    const ggml_cuda_q8_out q8m = ggml_cuda_q8_produce(*ctx, m.pre);
    a.mixed_q8             = q8m.y;
    a.mixed_q8_ne10        = q8m.ne10;
    a.mixed_q8_ne10_padded = q8m.ne10_padded;
    ggml_cuda_hc_gate_launch(a, ctx->stream());
    CUDA_CHECK(cudaGetLastError());
    ctx->q8_node = q8_node;

    ggml_cuda_moe_tail_trace(bad_a ? "K18 fused (A as the original launches)" : xn_side ? "K18 fused (xn in the scratch)" :
                             q8x.y != nullptr ? "K18 fused" : "K18 fused (xn quantized by the matmul)", n);
    ggml_cuda_fusion_trace("HC_SPLIT");
    return m.end - i;
}

// R172 K19: the decode conv window of a GDN layer in one launch: CONCAT(conv state, new column), the CPY of its last
// d_conv-1 columns into the conv-state cache, and SSM_CONV [+ ADD] + SILU (ggml_cuda_op_ssm_conv_state).
// Two layouts: the token-major cells (state [3, nch] contiguous, tail a VIEW) and the D148 replay history with
// ngram/MTP (build_conv_state_replay_at: the window a TRANSPOSE of a [nch, 3] block, the tail a TRANSPOSE of the
// window view, the cells channels first). GGML_CUDA_CONV_STATE_FUSE=0 turns it off.
static int ggml_cuda_try_conv_state_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_CONV_STATE_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_tensor * cat = cg->nodes[i];
    if (!enabled || ggml_cuda_fusion_skipped("CONV_STATE") || cat->op != GGML_OP_CONCAT ||
            ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 ||
            cat->ne[0] != 4 || cat->ne[2] != 1 || cat->ne[3] != 1 || !ggml_is_contiguous(cat)) {
        return 0;
    }
    const int64_t       nch = cat->ne[1];
    const ggml_tensor * st  = cat->src[0];
    const ggml_tensor * xn  = cat->src[1];
    if (st->type != GGML_TYPE_F32 || st->ne[0] != 3 || st->ne[1] != nch || ggml_nelements(st) != 3*nch ||
            st->nb[0] % sizeof(float) != 0 || st->nb[1] % sizeof(float) != 0 ||
            xn->type != GGML_TYPE_F32 || xn->ne[0] != 1 || xn->ne[1] != nch ||
            ggml_nelements(xn) != nch || xn->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    // column j of channel c at st[c*in_sc + j*in_sj]: contiguous (3, 1) or the replay window (1, nch)
    const int64_t in_sj = (int64_t) (st->nb[0] / sizeof(float));
    const int64_t in_sc = (int64_t) (st->nb[1] / sizeof(float));
    if (!(in_sj == 1 && in_sc == 3) && !(in_sc == 1 && in_sj >= nch)) {
        return 0;
    }
    const int j = ggml_cuda_hc_seg_next(cg, i + 1);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * tail = cg->nodes[j]->src[0];
    const ggml_tensor * sdst = cg->nodes[j]->src[1];
    // the CPY walks the tail in its logical order into the contiguous cells: [3, nch] (a VIEW, columns 1..3 of each
    // channel) gives out[c*3 + j], [nch, 3] (the TRANSPOSE of that view) gives out[c + j*nch]
    const bool tail_tok = tail->op == GGML_OP_VIEW && tail->ne[0] == 3 && tail->ne[1] == nch &&
                          tail->nb[0] == sizeof(float) && tail->nb[1] == cat->nb[1];
    const bool tail_chn = tail->op == GGML_OP_TRANSPOSE && tail->ne[0] == nch && tail->ne[1] == 3 &&
                          tail->nb[0] == cat->nb[1] && tail->nb[1] == sizeof(float);
    if ((!tail_tok && !tail_chn) || tail->view_src != cat || tail->view_offs != sizeof(float) ||
            ggml_nelements(tail) != 3*nch ||
            sdst->type != GGML_TYPE_F32 || !ggml_is_contiguous(sdst) || ggml_nelements(sdst) != 3*nch) {
        return 0;
    }
    const int64_t out_sc = tail_tok ? 3 : 1;
    const int64_t out_sj = tail_tok ? 1 : nch;
    const int k = ggml_cuda_hc_seg_next(cg, j + 1);
    if (k >= cg->n_nodes || cg->nodes[k]->op != GGML_OP_SSM_CONV || cg->nodes[k]->src[0] != cat) {
        return 0;
    }
    ggml_tensor * conv     = cg->nodes[k];
    ggml_tensor * bias_add = nullptr;
    ggml_tensor * silu     = nullptr;
    int end = k;
    if (ggml_cuda_can_fuse(cg, k, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        bias_add = cg->nodes[k + 1];
        silu     = cg->nodes[k + 2];
        end      = k + 2;
    } else if (ggml_cuda_can_fuse(cg, k, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        silu = cg->nodes[k + 1];
        end  = k + 1;
    }
    // the window is not materialized: its only readers are the tail view and the SSM_CONV
    if (ggml_node_get_use_count(cg, i) != 2 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return ggml_cuda_moe_tail_trace("K19 refused (the window has another reader)", cat);
    }
    // thread c reads its state cells and x_new[c] before it writes its state cells and out[c]; anything else that
    // overlaps would be read by one thread after another wrote it
    const ggml_tensor * out = silu != nullptr ? silu : conv;
    const size_t nsi = (size_t) ((nch - 1)*in_sc + 2*in_sj + 1)*sizeof(float);
    const size_t nso = (size_t) ((nch - 1)*out_sc + 2*out_sj + 1)*sizeof(float);
    const size_t nxn = (size_t) (nch - 1)*xn->nb[1] + sizeof(float);
    const size_t nou = ggml_nbytes(out);
    auto ov = [](const void * p, size_t np, const void * q, size_t nq) {
        return (const char *) p < (const char *) q + nq && (const char *) q < (const char *) p + np;
    };
    const bool x_contig  = xn->nb[1] == sizeof(float);
    const bool same_cell = sdst->data == st->data && in_sc == out_sc && in_sj == out_sj;
    if ((ov(sdst->data, nso, st->data, nsi) && !same_cell) || ov(sdst->data, nso, xn->data, nxn) ||
            ov(out->data, nou, st->data, nsi) || ov(out->data, nou, sdst->data, nso) ||
            (ov(out->data, nou, xn->data, nxn) && !(out->data == xn->data && x_contig)) ||
            !ggml_is_contiguous(out)) {
        return ggml_cuda_moe_tail_trace("K19 refused (aliasing)", cat);
    }
    const ggml_cuda_conv_state_io io = {
        (const float *) st->data, in_sc, in_sj,
        (const float *) xn->data, (int64_t) (xn->nb[1] / sizeof(float)),
        (float *) sdst->data, out_sc, out_sj,
    };
    if (!ggml_cuda_op_ssm_conv_state(*ctx, conv, bias_add, silu, io)) {
        return ggml_cuda_moe_tail_trace("K19 refused (shape)", cat);
    }
    ggml_cuda_moe_tail_trace("K19 fused", cat);
    ggml_cuda_fusion_trace("CONV_STATE");
    return end - i;
}

// R194: the same three nodes of a prompt batch. The window [3 + tokens, channels] is a transposed copy of the whole batch that
// only the convolution and the state read: 5.7 ms per layer at 8192 tokens, where rows of a power of two of bytes hit
// the same memory channels. The convolution reads the untransposed rows instead. GGML_CUDA_CONV_PROMPT_FUSE=0 turns it off.
static int ggml_cuda_try_conv_prompt_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_CONV_PROMPT_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    const ggml_tensor * cat = cg->nodes[i];
    if (!enabled || cat->op != GGML_OP_CONCAT || ggml_cuda_fusion_skipped("CONV_PROMPT") || ggml_get_op_params_i32(cat, 0) != 0 ||
            cat->type != GGML_TYPE_F32 || cat->ne[0] <= 32 + 3 || cat->ne[2] != 1 || cat->ne[3] != 1 || !ggml_is_contiguous(cat)) {
        return 0;
    }
    const int64_t       n_ch  = cat->ne[1];
    const int64_t       n_tok = cat->ne[0] - 3;
    const ggml_tensor * st    = cat->src[0];
    const ggml_tensor * xn    = cat->src[1];
    if (st->type != GGML_TYPE_F32 || st->ne[0] != 3 || st->ne[1] != n_ch || xn->type != GGML_TYPE_F32 || xn->ne[0] != n_tok ||
            xn->nb[1] != sizeof(float) || xn->nb[0] < n_ch * sizeof(float) || xn->nb[0] % sizeof(float) != 0) {
        return 0;
    }
    const int j = ggml_cuda_hc_seg_next(cg, i + 1);
    if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * tail   = cg->nodes[j]->src[0];
    const ggml_tensor * sdst   = cg->nodes[j]->src[1];
    const bool          by_tok = tail->ne[1] == n_ch && tail->nb[0] == sizeof(float) && tail->nb[1] == cat->nb[1];
    const bool          by_ch  = tail->ne[0] == n_ch && tail->nb[1] == sizeof(float) && tail->nb[0] == cat->nb[1];
    const int64_t       n_tail = by_tok ? tail->ne[0] : tail->ne[1];
    if ((!by_tok && !by_ch) || tail->view_src != cat || n_tail < 1 || n_tail > n_tok || ggml_nelements(tail) != n_tail * n_ch ||
            tail->view_offs != (size_t) (n_tok + 3 - n_tail) * sizeof(float) || sdst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(sdst) || ggml_nelements(sdst) != n_tail * n_ch) {
        return 0;
    }
    const int k = ggml_cuda_hc_seg_next(cg, j + 1);
    if (k >= cg->n_nodes || cg->nodes[k]->op != GGML_OP_SSM_CONV || cg->nodes[k]->src[0] != cat ||
            ggml_node_get_use_count(cg, i) != 2 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    ggml_tensor * conv = cg->nodes[k];
    ggml_tensor * silu = ggml_cuda_can_fuse(cg, k, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) ? cg->nodes[k + 1] : nullptr;
    const ggml_tensor * out = silu != nullptr ? silu : conv;

    const ggml_cuda_conv_state_io io = {
        (const float *) st->data, (int64_t) (st->nb[1] / sizeof(float)), (int64_t) (st->nb[0] / sizeof(float)),
        (const float *) xn->data, (int64_t) (xn->nb[0] / sizeof(float)),
        (float *) sdst->data, by_tok ? n_tail : 1, by_tok ? 1 : n_ch,
    };
    // the state is written after everything has been read, the output while other blocks still read
    const auto ov = [](const void * p, size_t np, const void * q, size_t nq) {
        return (const char *) p < (const char *) q + nq && (const char *) q < (const char *) p + np;
    };
    const size_t nx = (size_t) (n_tok - 1) * xn->nb[0] + n_ch * sizeof(float);
    const size_t ns = (n_ch - 1) * st->nb[1] + 2 * st->nb[0] + sizeof(float);
    // the allocator may put the output over the rows of the batch, whose last reader is the window (Qwen3.8, NemoChonk): a detour
    // through the window gave no measurable speed there
    const size_t no = ggml_nbytes(out);
    if (ov(out->data, no, xn->data, nx) || ov(out->data, no, st->data, ns) || ov(out->data, no, sdst->data, ggml_nbytes(sdst)) ||
            ov(sdst->data, ggml_nbytes(sdst), xn->data, nx) || !ggml_cuda_op_ssm_conv_prompt(*ctx, conv, silu, io, n_tok, n_tail)) {
        return ggml_cuda_moe_tail_trace("CONV_PROMPT refused (aliasing or shape)", cat);
    }
    ggml_cuda_fusion_trace("CONV_PROMPT");
    return k + (silu != nullptr) - i;
}

// R172 K20: build_norm_gated (the qwen4exp GDN output): RMS_NORM -> MUL(w) -> UNARY(SIGMOID, z) -> MUL in one
// launch (ggml_cuda_op_rms_norm_gated) instead of rms_norm_fused + unary_mul. GGML_CUDA_NORM_GATE_FUSE=0 turns it off.
static int ggml_cuda_try_norm_gate_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_NORM_GATE_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    if (!enabled || ggml_cuda_fusion_skipped("NORM_GATE") || cg->nodes[i]->op != GGML_OP_RMS_NORM || i + 3 >= cg->n_nodes) {
        return 0;
    }
    // views and reshapes of the gate may sit between the nodes (they launch nothing)
    const int ia = i + 1;
    const int ib = ggml_cuda_hc_seg_next(cg, ia + 1);
    const int ic = ib < cg->n_nodes ? ggml_cuda_hc_seg_next(cg, ib + 1) : cg->n_nodes;
    if (ic >= cg->n_nodes) {
        return 0;
    }
    ggml_tensor * rn = cg->nodes[i];
    ggml_tensor * m1 = cg->nodes[ia];
    ggml_tensor * sg = cg->nodes[ib];
    ggml_tensor * m2 = cg->nodes[ic];
    if (m1->op != GGML_OP_MUL || sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID ||
            m2->op != GGML_OP_MUL || !((m2->src[0] == m1 && m2->src[1] == sg) || (m2->src[0] == sg && m2->src[1] == m1))) {
        return 0;
    }
    const int           idx[4] = { i, ia, ib, ic };
    const enum ggml_op  ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    if (!ggml_cuda_can_fuse(cg, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) ||
            !ggml_can_fuse_subgraph_ext(cg, idx, 4, ops, &idx[3], 1)) {
        return ggml_cuda_moe_tail_trace("K20 refused (uses)", m2);
    }
    const int outs[] = { ic };
    if (!ggml_cuda_check_fusion_memory_ranges(cg, i, ic - i + 1, outs, 1)) {
        return ggml_cuda_moe_tail_trace("K20 refused (aliasing)", m2);
    }
    if (!ggml_cuda_op_rms_norm_gated(*ctx, rn, m1, sg, m2)) {
        return ggml_cuda_moe_tail_trace("K20 refused (shape)", m2);
    }
    ggml_cuda_moe_tail_trace("K20 fused", m2);
    ggml_cuda_fusion_trace("NORM_GATE");
    return ic - i;
}

// R189: the residual streams of NemoChonk between two blocks (hc-streams.cuh) in one launch instead of up to five:
//   MUL_MAT(w [1,3], update) -> ADD(mixed, .) -> [MUL_MAT(mix [3,3], .)] -> MUL_MAT(read [3], .) -> RMS_NORM -> MUL
// or only the last three, or the last four. The written streams go to memory only if something else reads them.
// R246: a second MUL_MAT(read) -> RMS_NORM -> MUL of the same streams right behind it (the input of the experts) comes along.
// GGML_CUDA_HC_STREAMS_FUSE=0 turns it off. Returns the number of nodes after i that are done too.
static const char * ggml_cuda_node_hash_prefix();

static int ggml_cuda_try_hc_streams_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_HC_STREAMS_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    constexpr int64_t n_embd = GGML_CUDA_HC_STREAMS_N_EMBD;
    ggml_tensor * first = cg->nodes[i];
    if (!enabled || first->op != GGML_OP_MUL_MAT || first->src[0]->type != GGML_TYPE_F32 || first->src[0]->ne[0] > 3 ||
            first->src[0]->ne[1] > 3 || ggml_cuda_fusion_skipped("HC_STREAMS")) {
        return 0;
    }
    // f32 weights in the VRAM of this device
    const auto weight = [&](const ggml_tensor * w, int64_t ne0, int64_t ne1) {
        const ggml_tensor * base = w->view_src ? w->view_src : w;
        return w->type == GGML_TYPE_F32 && w->data != nullptr && base->buffer != nullptr &&
               base->buffer->buft == ggml_backend_cuda_buffer_type(ctx->device) && ggml_is_contiguous(w) &&
               ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
               w->ne[0] == ne0 && w->ne[1] == ne1 && ggml_nelements(w) == ne0*ne1;
    };
    const auto matmul = [&](const ggml_tensor * t, int64_t ne0, int64_t ne1, const ggml_tensor * x) {
        return t->op == GGML_OP_MUL_MAT && t->type == GGML_TYPE_F32 && t->src[1] == x && weight(t->src[0], ne0, ne1);
    };
    const auto next = [&](int j) { return ggml_cuda_hc_seg_next(cg, j + 1); };

    ggml_cuda_hc_streams_args a;
    ggml_tensor * streams = nullptr;
    ggml_tensor * mix     = nullptr;
    const ggml_tensor * u = nullptr;
    int j = i;
    if (weight(first->src[0], 1, 3)) {
        u = first->src[1];
        j = next(j);
        if (j >= cg->n_nodes || cg->nodes[j]->op != GGML_OP_ADD || cg->nodes[j]->src[1] != first ||
                !ggml_are_same_shape(cg->nodes[j]->src[0], first) || !ggml_cuda_gdn_single_use(cg, first)) {
            return 0;
        }
        streams = cg->nodes[j];
        j = next(j);
        if (j < cg->n_nodes && matmul(cg->nodes[j], 3, 3, streams)) {
            mix = cg->nodes[j];
            j = next(j);
        }
    } else {
        streams = first->src[1];
        if (matmul(first, 3, 3, streams)) {
            mix = first;
            j = next(j);
        }
    }
    const ggml_tensor * s = u ? streams->src[0] : streams;
    const int64_t n     = streams->ne[1];
    const int     n_tok = (int) (n / n_embd);
    if (j >= cg->n_nodes || !matmul(cg->nodes[j], 3, 1, streams) || n_tok < 1 || n % n_embd != 0 ||
            !ggml_cuda_gdn_f32_vec(s, 3*n) || (u && !ggml_cuda_gdn_f32_vec(u, n)) || (mix && !ggml_cuda_gdn_f32_vec(mix, 3*n))) {
        return 0;
    }
    // MUL_MAT(read) at node k -> RMS_NORM -> MUL(norm)
    struct read_nodes {
        const ggml_tensor * rd   = nullptr;
        const ggml_tensor * rn   = nullptr;
        const ggml_tensor * norm = nullptr;
        ggml_tensor *       ml   = nullptr;
        int                 last = 0;
    };
    const auto read_at = [&](int k, read_nodes & q) {
        if (k >= cg->n_nodes || !matmul(cg->nodes[k], 3, 1, streams)) {
            return false;
        }
        const int jn = next(k);
        q.last = jn < cg->n_nodes ? next(jn) : cg->n_nodes;
        if (q.last >= cg->n_nodes) {
            return false;
        }
        q.rd = cg->nodes[k];
        q.rn = cg->nodes[jn];
        q.ml = cg->nodes[q.last];
        if (q.rn->op != GGML_OP_RMS_NORM || q.rn->ne[0] != n_embd || !ggml_cuda_hc_seg_reads(q.rn->src[0], q.rd, n) || q.ml->op != GGML_OP_MUL ||
                (q.ml->src[0] != q.rn && q.ml->src[1] != q.rn) || !ggml_cuda_gdn_f32_vec(q.ml, n) || !ggml_cuda_gdn_single_use(cg, q.rd) ||
                !ggml_cuda_gdn_single_use(cg, q.rn->src[0]) || !ggml_cuda_gdn_single_use(cg, q.rn)) {
            return false;
        }
        q.norm = q.ml->src[0] == q.rn ? q.ml->src[1] : q.ml->src[0];
        return weight(q.norm, n_embd, 1);
    };
    read_nodes one, two;
    if (!read_at(j, one)) {
        return 0;
    }
    const ggml_tensor * rd = one.rd;
    const ggml_tensor * rn = one.rn;
    const ggml_tensor * norm = one.norm;
    ggml_tensor *       ml = one.ml;
    int                 jm = one.last;
    const bool second = !ggml_cuda_fusion_skipped("HC_STREAMS_TWO") && read_at(next(jm), two) && memcmp(two.rn->op_params, rn->op_params, sizeof(float)) == 0;
    if (second) {
        jm = two.last;
    }
    a.s     = (const float *) s->data;
    a.r     = (const float *) rd->src[0]->data;
    a.norm  = (const float *) norm->data;
    a.x_out = (float *) ml->data;
    if (u) {
        a.u = (const float *) u->data;
        a.w = (const float *) first->src[0]->data;
        // the readers in this launch. R246: and a MUL that names the streams only to keep their memory (R242)
        int readers = (mix ? 1 : 0) + (second ? 2 : 1);
        for (const ggml_tensor * t : { ml, second ? two.ml : nullptr }) {
            for (int k = 2; t != nullptr && k < GGML_MAX_SRC; k++) {
                readers += t->src[k] == streams;
            }
        }
        if ((streams->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_use_count(cg, streams) != readers || ggml_cuda_node_hash_prefix() != nullptr) {
            a.s_out = (float *) streams->data;
        }
    }
    if (mix) {
        a.mix   = (const float *) mix->src[0]->data;
        a.m_out = (float *) mix->data;
    }
    if (second) {
        a.r2     = (const float *) two.rd->src[0]->data;
        a.norm2  = (const float *) two.norm->data;
        a.x2_out = (float *) two.ml->data;
    }
    // a block reads its tokens whole before it writes; with one block per token an output may lie on an input only row by row
    const struct { const float * p; int64_t w; } in[2] = { { a.s, 3 }, { a.u, 1 } },
                                                 out[4] = { { a.s_out, 3 }, { a.m_out, 3 }, { a.x_out, 1 }, { a.x2_out, 1 } };
    bool one_block = false;
    for (const auto & o : out) {
        for (const auto & q : in) {
            one_block = one_block || (n_tok > 1 && o.p != nullptr && q.p != nullptr && o.p < q.p + q.w*n && q.p < o.p + o.w*n &&
                                      (o.p != q.p || o.w != q.w));
        }
    }
    if (one_block && n_tok > GGML_CUDA_HC_STREAMS_ONE_BLOCK) {
        ggml_cuda_moe_tail_trace("HC_STREAMS refused (aliasing)", ml);
        return 0;
    }
    memcpy(&a.eps, rn->op_params, sizeof(float));
    a.n_embd = (int) n_embd;
    const ggml_cuda_q8_out q8 = ggml_cuda_q8_produce(*ctx, ml);
    a.q8             = q8.y;
    a.q8_ne10        = q8.ne10;
    a.q8_ne10_padded = q8.ne10_padded;
    if (second) {
        const ggml_cuda_q8_out q8_2 = ggml_cuda_q8_produce(*ctx, two.ml);
        a.q8_2             = q8_2.y;
        a.q8_2_ne10        = q8_2.ne10;
        a.q8_2_ne10_padded = q8_2.ne10_padded;
    }
#if defined(GGML_USE_HIP)
    if (!one_block) {
        a.x_half  = ggml_cuda_prompt_half(*ctx, cg, jm, ml);
        a.x2_half = second && ggml_cuda_prompt_half(*ctx, cg, jm, two.ml);
        if (a.x_half || a.x2_half) {
            ggml_cuda_fusion_trace("HC_STREAMS_HALF");
        }
    }
#endif
    ggml_cuda_hc_streams(a, n_tok, one_block, ctx->stream());
    ggml_cuda_moe_tail_trace(one_block ? "HC_STREAMS fused (one block)" : u ? "HC_STREAMS fused (write)" : "HC_STREAMS fused (read)", ml);
    ggml_cuda_fusion_trace(second ? (a.s_out ? "HC_STREAMS_TWO (streams written)" : "HC_STREAMS_TWO") : a.s_out ? "HC_STREAMS (streams written)" : "HC_STREAMS");
    return jm - i;
}

// R189: the small operations around the delta net of NemoChonk (build_gdp, gdp.cuh). Decode-sized batches.
//   GDP_INPUTS  RMS_NORM, SCALE, PAD (q), RMS_NORM, SCALE (k), PAD (u)
//   GDP_GATES   [ADD,] UNARY(SOFTPLUS), MUL, PAD (g), UNARY(SIGMOID) (beta)
//   GDP_OUTPUT  CONT, UNARY(SILU), MUL, RMS_NORM, MUL, and the q8_1 copy for the next matmul. R246: in prompts too
// GGML_CUDA_GDP_FUSE=0 turns them off. Returns the number of nodes after i that are done too.
static int ggml_cuda_try_gdp_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_GDP_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    constexpr int64_t D = GGML_CUDA_GDP_D;
    constexpr int64_t V = GGML_CUDA_GDP_V;
    constexpr int64_t max_tok = 32;
    const ggml_tensor * first = cg->nodes[i];
    const bool inputs = first->op == GGML_OP_RMS_NORM && first->ne[0] == D && first->ne[2] == 1;
    // R234: with the ADD of a bias in front
    const int  i_soft = first->op == GGML_OP_ADD ? ggml_cuda_hc_seg_next(cg, i + 1) : i;
    const bool gates  = i_soft < cg->n_nodes && cg->nodes[i_soft]->op == GGML_OP_UNARY && ggml_get_unary_op(cg->nodes[i_soft]) == GGML_UNARY_OP_SOFTPLUS &&
        (i_soft == i || cg->nodes[i_soft]->src[0] == first);
    const bool output = first->op == GGML_OP_CONT && first->src[0]->op == GGML_OP_VIEW && first->src[0]->ne[0] == V;
    if (!enabled || !(inputs || gates || output) || first->type != GGML_TYPE_F32) {
        return 0;
    }
    // the launched nodes from i on
    const ggml_tensor * n[6];
    int idx[6];
    const int count = inputs ? 6 : gates ? (i_soft == i ? 4 : 5) : 5;
    for (int k = 0, j = i; k < count; k++) {
        if (j >= cg->n_nodes || cg->nodes[j]->type != GGML_TYPE_F32) {
            return 0;
        }
        n[k] = cg->nodes[j];
        idx[k] = j;
        j = ggml_cuda_hc_seg_next(cg, j + 1);
    }
    const auto once = [&](const ggml_tensor * t) { return ggml_cuda_gdn_single_use(cg, t); };
    const auto unary = [&](const ggml_tensor * t, ggml_unary_op op) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; };
    // t is the value of p, through reshapes that nobody else reads
    const auto reads = [&](const ggml_tensor * t, const ggml_tensor * p) {
        while (t != p && t != nullptr && t->op == GGML_OP_RESHAPE && ggml_cuda_gdn_use_count(cg, t) == 1) {
            t = t->src[0];
        }
        return t == p;
    };
    const auto pads = [&](const ggml_tensor * t, int k, int64_t p) {  // zeros only, p of them at op param k
        if (t->op != GGML_OP_PAD) {
            return false;
        }
        for (int q = 0; q < 9; q++) {
            if (ggml_get_op_params_i32(t, q) != (q == k ? (int32_t) p : 0)) {
                return false;
            }
        }
        return true;
    };
    const auto overlap = [](const float * a, int64_t na, const float * b, int64_t nb) { return a < b + nb && b < a + na; };
    const auto whole = [](const ggml_tensor * t, int64_t ne) { return ggml_cuda_gdn_f32_vec(t, ne); };

    if (inputs) {
        if (ggml_cuda_fusion_skipped("GDP_INPUTS")) {
            return 0;
        }
        const ggml_tensor * q = n[0]->src[0];
        const ggml_tensor * k = n[3]->src[0];
        const ggml_tensor * u = n[5]->src[0];
        const int64_t H = q->ne[1], R = k->ne[2], T = q->ne[3];
        // consecutive columns of one tensor
        const auto part = [&](const ggml_tensor * t, int64_t ne0, int64_t steps) {
            return t->type == GGML_TYPE_F32 && t->op == GGML_OP_VIEW && t->src[0] == q->src[0] && t->ne[0] == ne0 && t->ne[1] == H && t->ne[2] == steps &&
                   t->ne[3] == T && t->nb[0] == sizeof(float) && t->nb[1] == ne0*sizeof(float) && t->nb[2] == ne0*H*sizeof(float) &&
                   t->nb[3] == q->nb[3] && t->nb[3] % sizeof(float) == 0;
        };
        if (T > max_tok || H < 1 || R < 2 || n[1]->op != GGML_OP_SCALE || n[1]->src[0] != n[0] || !once(n[0]) || !pads(n[2], 4, R - 1) || n[2]->src[0] != n[1] ||
                !once(n[1]) || n[3]->op != GGML_OP_RMS_NORM || n[4]->op != GGML_OP_SCALE || n[4]->src[0] != n[3] || !once(n[3]) ||
                !pads(n[5], 1, D - V) || !part(q, D, 1) || !part(k, D, R) || !part(u, V, R) || !whole(n[2], D*H*R*T) || !whole(n[4], D*H*R*T) ||
                !whole(n[5], D*H*R*T) || ggml_get_op_params_f32(n[1], 1) != 0.0f || ggml_get_op_params_f32(n[4], 1) != 0.0f) {
            return 0;
        }
        const ggml_tensor * mixed = q->src[0];
        const int64_t n_in = (int64_t) (ggml_nbytes(mixed) / sizeof(float));
        for (int o : { 2, 4, 5 }) {
            if (overlap((const float *) n[o]->data, D*H*R*T, (const float *) mixed->data, n_in)) {
                ggml_cuda_moe_tail_trace("GDP_INPUTS refused (aliasing)", n[o]);
                return 0;
            }
        }
        ggml_cuda_gdp_inputs_args a;
        a.q       = (const float *) q->data;
        a.k       = (const float *) k->data;
        a.u       = (const float *) u->data;
        a.stride  = (int64_t) (q->nb[3] / sizeof(float));
        a.q_out   = (float *) n[2]->data;
        a.k_out   = (float *) n[4]->data;
        a.u_out   = (float *) n[5]->data;
        a.v       = (int) V;
        a.h       = (int) H;
        a.r       = (int) R;
        a.ncols   = (int) D;
        a.eps_q   = ggml_get_op_params_f32(n[0], 0);
        a.scale_q = ggml_get_op_params_f32(n[1], 0);
        a.eps_k   = ggml_get_op_params_f32(n[3], 0);
        a.scale_k = ggml_get_op_params_f32(n[4], 0);
        ggml_cuda_gdp_inputs(a, (int) T, ctx->stream());
        ggml_cuda_moe_tail_trace("GDP_INPUTS fused", n[5]);
        ggml_cuda_fusion_trace("GDP_INPUTS");
        return idx[5] - i;
    }

    if (gates) {
        if (ggml_cuda_fusion_skipped("GDP_GATES")) {
            return 0;
        }
        const ggml_tensor * bias = nullptr;
        if (i_soft != i) {
            bias = n[0]->src[1];
            if (!once(n[0]) || !whole(bias, n[0]->ne[0]) || bias->op != GGML_OP_NONE || !ggml_are_same_shape(n[0]->src[0], n[0])) {
                return 0;
            }
            for (int k = 0; k < 4; k++) {
                n[k]   = n[k + 1];
                idx[k] = idx[k + 1];
            }
        }
        const ggml_tensor * alpha = bias != nullptr ? first->src[0] : n[0]->src[0];
        const int64_t H = alpha->ne[0], T = alpha->ne[1];
        const ggml_tensor * w = n[1]->src[1];
        const int64_t R = n[2]->ne[1];
        if (n[1]->op != GGML_OP_MUL || n[1]->src[0] != n[0] || !once(n[0]) || !whole(alpha, H*T) || !whole(w, H) || w->op != GGML_OP_NONE || R < 2 ||
                !pads(n[2], 3, R - 1) || !reads(n[2]->src[0], n[1]) || !once(n[1]) || n[2]->src[0]->ne[0] != H || n[2]->src[0]->ne[1] != 1 ||
                !whole(n[2], H*R*T) || !unary(n[3], GGML_UNARY_OP_SIGMOID) || !whole(n[3]->src[0], H*R*T) || !whole(n[3], H*R*T) ||
                H*R*T > GGML_CUDA_GDP_GATES_MAX) {
            return 0;
        }
        ggml_cuda_gdp_gates_args a;
        a.alpha = (const float *) alpha->data;
        a.bias  = bias != nullptr ? (const float *) bias->data : nullptr;
        a.a     = (const float *) w->data;
        a.beta  = (const float *) n[3]->src[0]->data;
        a.g_out = (float *) n[2]->data;
        a.b_out = (float *) n[3]->data;
        a.h     = (int) H;
        a.r     = (int) R;
        ggml_cuda_gdp_gates(a, (int) T, ctx->stream());
        ggml_cuda_moe_tail_trace("GDP_GATES fused", n[3]);
        ggml_cuda_fusion_trace("GDP_GATES");
        return idx[3] - i;
    }

    if (ggml_cuda_fusion_skipped("GDP_OUTPUT")) {
        return 0;
    }
    const ggml_tensor * x = n[0]->src[0];
    const int64_t H = x->ne[1], T = x->ne[2];
    const ggml_tensor * gate = n[1]->src[0];
    const ggml_tensor * norm = n[4]->src[1];
    const ggml_tensor * dst  = n[4];
    if (!unary(n[1], GGML_UNARY_OP_SILU) || !whole(gate, V*H*T) || n[2]->op != GGML_OP_MUL ||
            !((n[2]->src[0] == n[0] && n[2]->src[1] == n[1]) || (n[2]->src[0] == n[1] && n[2]->src[1] == n[0])) || !once(n[0]) || !once(n[1]) ||
            !ggml_are_same_shape(n[0], n[1]) || n[3]->op != GGML_OP_RMS_NORM || n[3]->ne[0] != V || !reads(n[3]->src[0], n[2]) || !once(n[2]) ||
            n[4]->op != GGML_OP_MUL || !reads(n[4]->src[0], n[3]) || !once(n[3]) || norm->op != GGML_OP_NONE || !whole(norm, V*H) ||
            !whole(dst, V*H*T) || dst->ne[0] != V*H || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
        return 0;
    }
    // a block reads its tokens whole before it writes; with one block per token dst may be the gate, row by row
    const float * d = (const float *) dst->data;
    const bool one_block = T > 1 && (overlap(d, V*H*T, (const float *) x->data, (int64_t) (ggml_nbytes(x) / sizeof(float))) ||
                                     (d != (const float *) gate->data && overlap(d, V*H*T, (const float *) gate->data, V*H*T)));
    if ((one_block && T > GGML_CUDA_GDP_ONE_BLOCK) || H*WARP_SIZE > 1024) {
        ggml_cuda_moe_tail_trace("GDP_OUTPUT refused (aliasing)", dst);
        return 0;
    }
    ggml_cuda_gdp_output_args a;
    a.x     = (const float *) x->data;
    a.x_s1  = (int64_t) (x->nb[1] / sizeof(float));
    a.x_s2  = (int64_t) (x->nb[2] / sizeof(float));
    a.gate  = (const float *) gate->data;
    a.norm  = (const float *) norm->data;
    a.dst   = (float *) dst->data;
    a.ncols = (int) V;
    a.h     = (int) H;
    a.eps   = ggml_get_op_params_f32(n[3], 0);
    const ggml_cuda_q8_out q8 = ggml_cuda_q8_produce(*ctx, dst);
    a.q8             = q8.y;
    a.q8_ne10        = q8.ne10;
    a.q8_ne10_padded = q8.ne10_padded;
#if defined(GGML_USE_HIP)
    a.dst_half = !one_block && ggml_cuda_prompt_half(*ctx, cg, idx[4], dst);
#endif
    ggml_cuda_gdp_output(a, (int) T, one_block, ctx->stream());
    ggml_cuda_moe_tail_trace("GDP_OUTPUT fused", dst);
    ggml_cuda_fusion_trace("GDP_OUTPUT");
    return idx[4] - i;
}

// R245: the only reader of node j is a delta net that leaves out the zeros of its q and u
static bool ggml_cuda_gdp_zeros_unread(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cg, int j) {
    const ggml_tensor * t = cg->nodes[j];
    if (ggml_cuda_node_hash_prefix() != nullptr || !ggml_cuda_gdn_single_use(cg, t)) {
        return false;
    }
    for (int k = j + 1; k < std::min(cg->n_nodes, j + 200); k++) {
        const ggml_tensor * n = cg->nodes[k];
        if (n->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        for (const ggml_tensor * s : { n->src[0], n->src[2] }) {
            while (s != t && s != nullptr && s->op == GGML_OP_RESHAPE && ggml_cuda_gdn_single_use(cg, s)) {
                s = s->src[0];
            }
            if (s == t) {
                return ggml_cuda_gdn_leaves_zeros(n, ctx.device);
            }
        }
        return false;
    }
    return false;
}

// R242: q, k or u of the delta net of NemoChonk in a prompt, from the matmul m to the input of the delta net, in one launch:
//   CONCAT(win, TRANSPOSE(m)) -> SSM_CONV -> UNARY(SILU) -> RMS_NORM -> SCALE [-> PAD]  (k, q)  or  -> PAD  (u)
// The graph (LLAMA_GDP_APART) keeps m until the chain is over, so the output does not lie on it. Same bits.
// GGML_CUDA_GDP_PROMPT=0 turns it off. Returns the number of nodes after i that are done too.
static int ggml_cuda_try_gdp_prompt_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_GDP_PROMPT");
        return v == nullptr || atoi(v) != 0;
    }();
    constexpr int64_t D = GGML_CUDA_GDP_D;
    constexpr int64_t V = GGML_CUDA_GDP_V;
    const ggml_tensor * in = cg->nodes[i];
    if (!enabled || in->op != GGML_OP_CONCAT || in->type != GGML_TYPE_F32 || ggml_get_op_params_i32(in, 0) != 0 || in->src[1]->op != GGML_OP_TRANSPOSE ||
            ggml_cuda_fusion_skipped("GDP_PROMPT")) {
        return 0;
    }
    const ggml_tensor * win = in->src[0];
    const ggml_tensor * m   = in->src[1]->src[0];
    const int64_t C = m->ne[0], T = m->ne[1];
    if (T <= 32 || !ggml_cuda_gdn_f32_vec(m, C*T) || !ggml_cuda_gdn_f32_vec(win, 3*C) || win->ne[0] != 3 || !ggml_cuda_gdn_single_use(cg, in)) {
        return 0;
    }
    const auto next  = [&](int j) { return ggml_cuda_hc_seg_next(cg, j + 1); };
    const auto once  = [&](const ggml_tensor * t) { return ggml_cuda_gdn_single_use(cg, t); };
    const auto reads = [&](const ggml_tensor * t, const ggml_tensor * p) {
        while (t != p && t != nullptr && t->op == GGML_OP_RESHAPE && ggml_cuda_gdn_use_count(cg, t) == 1) {
            t = t->src[0];
        }
        return t == p;
    };
    const auto pads = [&](const ggml_tensor * t, int k, int64_t p) {  // zeros only, p of them at op param k
        if (t->op != GGML_OP_PAD) {
            return false;
        }
        for (int q = 0; q < 9; q++) {
            if (ggml_get_op_params_i32(t, q) != (q == k ? (int32_t) p : 0)) {
                return false;
            }
        }
        return true;
    };
    const int j_conv = next(i);
    const int j_silu = j_conv < cg->n_nodes ? next(j_conv) : cg->n_nodes;
    const int j_a    = j_silu < cg->n_nodes ? next(j_silu) : cg->n_nodes;
    if (j_a >= cg->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cg->nodes[j_conv];
    const ggml_tensor * silu = cg->nodes[j_silu];
    const ggml_tensor * a    = cg->nodes[j_a];
    const ggml_tensor * w    = conv->src[1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != in || conv->ne[0] != C || conv->ne[1] != T || w->ne[0] != 4 || !ggml_cuda_gdn_f32_vec(w, 4*C) || !once(conv) ||
            silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || !once(silu)) {
        return 0;
    }
    ggml_cuda_gdp_prompt_args p;
    ggml_cuda_gdp_part part;
    int j_out = j_a;
    if (a->op == GGML_OP_RMS_NORM && a->ne[0] == D && C % D == 0) {
        const int j_scale = next(j_a);
        if (j_scale >= cg->n_nodes) {
            return 0;
        }
        const ggml_tensor * scale = cg->nodes[j_scale];
        if (!reads(a->src[0], silu) || !once(a) || scale->op != GGML_OP_SCALE || scale->src[0] != a || ggml_get_op_params_f32(scale, 1) != 0.0f) {
            return 0;
        }
        p.eps   = ggml_get_op_params_f32(a, 0);
        p.scale = ggml_get_op_params_f32(scale, 0);
        p.rows  = (int) (C / D);
        part    = GGML_CUDA_GDP_K;
        j_out   = j_scale;
        const int j_pad = next(j_scale);
        if (j_pad < cg->n_nodes && cg->nodes[j_pad]->op == GGML_OP_PAD && cg->nodes[j_pad]->src[0] == scale && once(scale)) {
            const ggml_tensor * pad = cg->nodes[j_pad];
            p.r = (int) pad->ne[2];
            if (scale->ne[1] != p.rows || scale->ne[2] != 1 || scale->ne[3] != T || p.r < 2 || !pads(pad, 4, p.r - 1)) {
                return 0;
            }
            part  = GGML_CUDA_GDP_Q;
            j_out = j_pad;
        }
    } else if (a->op == GGML_OP_PAD && a->ne[0] == D && C % V == 0 && a->src[0]->ne[0] == V && reads(a->src[0], silu) && pads(a, 1, D - V)) {
        p.rows = (int) (C / V);
        part   = GGML_CUDA_GDP_U;
    } else {
        return 0;
    }
    const ggml_tensor * out = cg->nodes[j_out];
    const int64_t n_out = D*p.rows*T*(part == GGML_CUDA_GDP_Q ? p.r : 1);
    p.m     = (const float *) m->data;
    p.win   = (const float *) win->data;
    p.w     = (const float *) w->data;
    p.out   = (float *) out->data;
    p.n_tok = (int) T;
    p.ncols = (int) D;
    const auto apart = [&](const float * q, int64_t n) { return p.out + n_out <= q || q + n <= p.out; };
    if (!ggml_cuda_gdn_f32_vec(out, n_out) || !apart(p.m, C*T) || !apart(p.win, 3*C)) {
        ggml_cuda_moe_tail_trace("GDP_PROMPT refused (aliasing)", out);
        return 0;
    }
    p.zeros = part != GGML_CUDA_GDP_K && !ggml_cuda_gdp_zeros_unread(*ctx, cg, j_out);
    ggml_cuda_gdp_prompt(p, part, ctx->stream());
    ggml_cuda_moe_tail_trace("GDP_PROMPT fused", out);
    ggml_cuda_fusion_trace(p.zeros || part == GGML_CUDA_GDP_K ? "GDP_PROMPT" : "GDP_PROMPT_NO_ZEROS");
    return j_out - i;
}

// R189: neighbouring copies of small contiguous f32 blocks (the pending rows of a state replay, build_gdn_replay) in one launch; each
// one alone is a memcpy node of the captured graph. GGML_CUDA_MULTI_CPY_FUSE=0 turns it off.
static int ggml_cuda_try_multi_cpy_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_MULTI_CPY_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    if (!enabled || cg->nodes[i]->op != GGML_OP_CPY || ggml_cuda_fusion_skipped("MULTI_CPY")) {
        return 0;
    }
    constexpr size_t max_bytes = 1u << 20;
    ggml_cuda_multi_copy_args a;
    size_t total = 0;
    int last = i;
    for (int j = i; j < cg->n_nodes && a.n < ggml_cuda_multi_copy_args::MAX; j = ggml_cuda_hc_seg_next(cg, j + 1)) {
        const ggml_tensor * c = cg->nodes[j];
        if (c->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * s = c->src[0];
        // R199: a source of rows with gaps (the values of a GDN layer lie between its queries and keys) is a copy per row
        const bool   gaps  = !ggml_is_contiguous(s) && s->ne[3] == 1 && s->nb[0] == sizeof(float) && s->nb[1] == s->ne[0] * sizeof(float);
        const int    parts = gaps ? (int) s->ne[2] : 1;
        const size_t bytes = ggml_nbytes(c) / parts;
        if (a.n + parts > ggml_cuda_multi_copy_args::MAX) {
            break;
        }
        if (s->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 || (!ggml_is_contiguous(s) && !gaps) || !ggml_is_contiguous(c) ||
                ggml_nelements(c) != ggml_nelements(s) || (gaps && (s->nb[2] % 16 != 0 || s->nb[2] < bytes)) ||
                bytes == 0 || bytes % 16 != 0 || (uintptr_t) s->data % 16 != 0 || (uintptr_t) c->data % 16 != 0 || total + bytes * parts > max_bytes ||
                s->buffer == nullptr || c->buffer == nullptr || s->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) ||
                c->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device)) {
            break;
        }
        // all copies run at once: no destination may touch another source or destination
        bool apart = true;
        const auto touch = [](const void * p, size_t np, const void * q, size_t nq) {
            return (const char *) p < (const char *) q + nq && (const char *) q < (const char *) p + np;
        };
        const size_t ns = (parts - 1) * (gaps ? s->nb[2] : 0) + bytes, nc = bytes * parts;
        for (int k = 0; k < a.n; k++) {
            const size_t nk = (size_t) (a.end[k] - (k > 0 ? a.end[k - 1] : 0)) * 16;
            apart = apart && !touch(a.dst[k], nk, s->data, ns) && !touch(a.dst[k], nk, c->data, nc) && !touch(a.src[k], nk, c->data, nc);
        }
        if (!apart || touch(s->data, ns, c->data, nc)) {
            break;
        }
        for (int p = 0; p < parts; p++) {
            a.src[a.n] = (const char *) s->data + p * (gaps ? s->nb[2] : 0);
            a.dst[a.n] = (char *) c->data + p * bytes;
            total += bytes;
            a.end[a.n++] = (int) (total / 16);
        }
        last = j;
    }
    if (a.n < 2) {
        return 0;
    }
    for (int k = a.n; k < ggml_cuda_multi_copy_args::MAX; k++) {
        a.end[k] = a.end[a.n - 1];
    }
    ggml_cuda_multi_copy(a, ctx->stream());
    ggml_cuda_moe_tail_trace("MULTI_CPY fused", cg->nodes[last]);
    ggml_cuda_fusion_trace("MULTI_CPY");
    return last - i;
}

// R172 K21: the MoE router matvec and the shared-expert gate matvec (one value, read by F2) take the same activation,
// so one mul_mat_vec_f launch computes both (ggml_cuda_mul_mat_vec_f_rows2), bit-identical. The gate value goes to
// a private device buffer: it is computed long before its own node, where the allocator may still keep other
// tensors on its bytes. F2 reads it from there; when F2 does not fuse, the gate node runs as before.
// GGML_CUDA_ROUTER_GATE_FUSE=0 turns it off. Returns -1 (node i launched alone) or 0.
struct ggml_cuda_k21_state {
    float *             buf   = nullptr;
    int                 slot  = 0;
    const ggml_tensor * gmv   = nullptr;  // computed into ptr during evaluation epoch
    const float *       ptr   = nullptr;
    uint64_t            epoch = 0;
};
static ggml_cuda_k21_state ggml_cuda_k21_states[GGML_CUDA_MAX_DEVICES];
static constexpr int GGML_CUDA_K21_SLOTS    = 16;
static constexpr int GGML_CUDA_K21_SLOT_F32 = 64;

static int ggml_cuda_try_router_gate_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_ROUTER_GATE_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_tensor * node = cg->nodes[i];
    if (!enabled || ggml_cuda_fusion_skipped("ROUTER_GATE") || node->op != GGML_OP_MUL_MAT ||
            node->src[0]->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    ggml_cuda_k21_state & st = ggml_cuda_k21_states[ctx->device];
    if (st.buf == nullptr) {
        // allocated outside a graph capture (the prompt and warmup evaluations are not captured)
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &cap));
        if (cap != cudaStreamCaptureStatusNone) {
            return 0;
        }
        CUDA_CHECK(cudaMalloc((void **) &st.buf, GGML_CUDA_K21_SLOTS*GGML_CUDA_K21_SLOT_F32*sizeof(float)));
    }
    if (node->src[1]->ne[1] != 1 || ggml_nrows(node->src[1]) != 1 || ggml_nelements(node) < 2) {
        return 0;
    }
    // the shared-expert gate of the same layer: MUL_MAT(f32, same activation) of one value -> SIGMOID
    const int jmax = std::min(cg->n_nodes - 1, i + 96);
    for (int j = i + 1; j < jmax; j++) {
        ggml_tensor * g = cg->nodes[j];
        if (g->op != GGML_OP_MUL_MAT || g->src[1] != node->src[1] || ggml_nelements(g) != 1 ||
                g->src[0]->type != GGML_TYPE_F32) {
            continue;
        }
        // ggml_cuda_mul_mat takes mul_mat_vec_f for both only when the weights are not split across devices
        if (ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft) || ggml_backend_buft_is_cuda_split(g->src[0]->buffer->buft)) {
            return 0;
        }
        const ggml_tensor * sig = cg->nodes[j + 1];
        if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != g ||
                g->src[0]->ne[1] > GGML_CUDA_K21_SLOT_F32) {
            return 0;
        }
        float * ptr = st.buf + st.slot*GGML_CUDA_K21_SLOT_F32;
        if (!ggml_cuda_mul_mat_vec_f_rows2(*ctx, node->src[0], node->src[1], node, g->src[0], ptr)) {
            return ggml_cuda_moe_tail_trace("K21 refused (shape)", node);
        }
        st.slot  = (st.slot + 1) % GGML_CUDA_K21_SLOTS;
        st.gmv   = g;
        st.ptr   = ptr;
        st.epoch = ctx->q8_epoch;
        ggml_cuda_moe_tail_trace("K21 fused", node);
        ggml_cuda_fusion_trace("ROUTER_GATE");
        return -1;
    }
    return 0;
}

// the K21 value of gmv if the router launch of this evaluation computed it (consumed), else nullptr
static const float * ggml_cuda_k21_take(ggml_backend_cuda_context * ctx, const ggml_tensor * gmv) {
    ggml_cuda_k21_state & st = ggml_cuda_k21_states[ctx->device];
    if (st.gmv != gmv || st.epoch != ctx->q8_epoch) {
        return nullptr;
    }
    st.gmv = nullptr;
    return st.ptr;
}

// F1: MUL_MAT_ID(down) -> MUL(router weights) -> n VIEWs -> n-1 ADDs (build_moe_ffn, one token) in one launch.
// Returns the number of extra nodes consumed, 0 if the chain does not match.
static int ggml_cuda_try_moe_sum_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * down = cgraph->nodes[i];
    if (ggml_cuda_fusion_skipped("MOE_TAIL_SUM") || down->op != GGML_OP_MUL_MAT_ID || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * src0 = down->src[0];
    const ggml_tensor * src1 = down->src[1];
    const ggml_tensor * ids  = down->src[2];
    const int64_t n_slots = down->ne[1];
    if (n_slots < 2 || n_slots > 8 || down->ne[2] != 1 || down->ne[3] != 1 || down->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || ids->ne[1] != 1 || !ggml_is_quantized(src0->type)) {
        return 0;
    }
    const int count = (int) (2 + n_slots + (n_slots - 1));
    if (i + count > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != down || !ggml_are_same_shape(mul, down)) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != n_slots || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    // the views, by slot
    const ggml_tensor * view_of_slot[8] = {};
    for (int s = 0; s < n_slots; ++s) {
        const ggml_tensor * v = cgraph->nodes[i + 2 + s];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul || v->ne[0] != down->ne[0] || ggml_nelements(v) != down->ne[0] ||
                v->view_offs % mul->nb[1] != 0) {
            return 0;
        }
        const size_t slot = v->view_offs / mul->nb[1];
        if (slot >= (size_t) n_slots || view_of_slot[slot] != nullptr) {
            return 0;
        }
        view_of_slot[slot] = v;
    }
    // ((v0 + v1) + v2) + ... in slot order
    const ggml_tensor * prev = nullptr;
    for (int k = 0; k < n_slots - 1; ++k) {
        const ggml_tensor * a = cgraph->nodes[i + 2 + n_slots + k];
        if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || a->ne[0] != down->ne[0] || ggml_nelements(a) != down->ne[0]) {
            return 0;
        }
        const ggml_tensor * lhs = k == 0 ? view_of_slot[0] : prev;
        if (a->src[0] != lhs || a->src[1] != view_of_slot[k + 1]) {
            return 0;
        }
        prev = a;
    }
    ggml_tensor * out = cgraph->nodes[i + count - 1];
    if (!ggml_is_contiguous(out)) {
        return 0;
    }
    std::vector<ggml_op> ops;
    ops.push_back(GGML_OP_MUL_MAT_ID);
    ops.push_back(GGML_OP_MUL);
    ops.insert(ops.end(), (size_t) n_slots, GGML_OP_VIEW);
    ops.insert(ops.end(), (size_t) (n_slots - 1), GGML_OP_ADD);
    const int out_idx = i + count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops.data(), &out_idx, 1)) {
        return ggml_cuda_moe_tail_trace("F1 refused (uses)", down);
    }
    // the kernel reads ids and w while it writes out. They die with the matmul, so the allocator may put out on
    // them; then the quantize launch in front of the kernel copies them to a private buffer (moe_side). src1 may
    // alias out: its f32 values are read only by that quantize.
    const bool side = ggml_cuda_r172_overlap(out, ids) || ggml_cuda_r172_overlap(out, w);
    if (ggml_cuda_in_compute_buffer(src0)) {
        return ggml_cuda_moe_tail_trace("F1 refused (a copy of the weights)", down);
    }
    if (!ggml_cuda_mmvq_warp_row_epilogue_ok(cuda_ctx->device, src0->type, src0->ne[0], true)) {
        return ggml_cuda_moe_tail_trace("F1 refused (not one warp per row)", down);
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.moe_w    = w;
    fusion.moe_side = side;
    fusion.epi_dst  = out;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, down, &fusion);
    ggml_cuda_moe_tail_trace(side ? "F1 fused (private ids and weights)" : "F1 fused", down);
    ggml_cuda_fusion_trace("MOE_TAIL_SUM");
    return count - 1;
}

// R194: MUL(experts, router weights) -> S VIEWs -> S-1 ADDs of a prompt batch in one pass over the experts' output (64 KB per
// token) instead of three (read and write by the MUL, read by the ADDs). Every product and every sum is rounded on
// its own and in the order of the nodes, so the bits stay the same. GGML_CUDA_MOE_PROMPT_SUM=0 turns it off.
static __global__ void ggml_cuda_moe_weights_kernel(const char * __restrict__ w, const size_t nb1, const size_t nb2, const int S,
        const int n, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = *(const float *) (w + (size_t) (i / S) * nb2 + (size_t) (i % S) * nb1);
    }
}

template <int S>
static __global__ void ggml_cuda_moe_prompt_sum_kernel(const char * __restrict__ x, const size_t nb1, const size_t nb2,
        const float * __restrict__ w, const int n_embd, float * __restrict__ out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_embd) {
        return;
    }
    const int64_t t  = blockIdx.y;
    const char *  xt = x + t * nb2 + (size_t) r * sizeof(float);
    float v[S], f[S];
#pragma unroll
    for (int k = 0; k < S; k++) {
        v[k] = *(const float *) (xt + k * nb1);
        f[k] = w[t * S + k];
    }
    float s;
    {
#pragma clang fp reassociate(off) contract(off)
        s = v[0] * f[0];
#pragma unroll
        for (int k = 1; k < S; k++) {
            const float p = v[k] * f[k];
            s = s + p;
        }
    }
    out[t * n_embd + r] = s;
}

static int ggml_cuda_try_moe_prompt_sum_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_MOE_PROMPT_SUM");
        return v == nullptr || atoi(v) != 0;
    }();
    const ggml_tensor * mul = cg->nodes[i];
    if (!enabled || mul->op != GGML_OP_MUL || ggml_cuda_fusion_skipped("MOE_PROMPT_SUM")) {
        return 0;
    }
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    const int64_t n_embd = mul->ne[0], S = mul->ne[1], n_tok = mul->ne[2];
    if ((S != 8 && S != 10) || n_tok <= 32 || n_tok > 65535 || mul->ne[3] != 1 || mul->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(x, mul) || x->nb[0] != sizeof(float) || w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != S ||
            w->ne[2] != n_tok || w->ne[3] != 1) {
        return 0;
    }
    const int count = (int) (1 + S + (S - 1));
    if (i + count > cg->n_nodes) {
        return 0;
    }
    const auto row_shape = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == n_embd && t->ne[1] == n_tok && ggml_nelements(t) == n_embd * n_tok;
    };
    for (int s = 0; s < S; s++) {
        const ggml_tensor * v = cg->nodes[i + 1 + s];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul || !row_shape(v) || v->nb[1] != mul->nb[2] || v->view_offs != s * mul->nb[1]) {
            return 0;
        }
    }
    for (int k = 0; k < S - 1; k++) {
        const ggml_tensor * a = cg->nodes[i + 1 + S + k];
        if (a->op != GGML_OP_ADD || !row_shape(a) || a->src[0] != cg->nodes[k == 0 ? i + 1 : i + S + k] || a->src[1] != cg->nodes[i + 2 + k]) {
            return 0;
        }
    }
    const int           out_idx = i + count - 1;
    const ggml_tensor * out     = cg->nodes[out_idx];
    std::vector<ggml_op> ops = { GGML_OP_MUL };
    ops.insert(ops.end(), (size_t) S, GGML_OP_VIEW);
    ops.insert(ops.end(), (size_t) (S - 1), GGML_OP_ADD);
    if (!ggml_is_contiguous(out) || ggml_cuda_r172_overlap(out, x) || !ggml_can_fuse_subgraph(cg, i, count, ops.data(), &out_idx, 1)) {
        return ggml_cuda_moe_tail_trace("MOE_PROMPT_SUM refused (aliasing or uses)", mul);
    }
    // the weights die here, so the allocator likes to put the result on them
    ggml_cuda_pool_alloc<float> wc(ctx->pool(), (size_t) (S * n_tok));
    const int nw = (int) (S * n_tok);
    ggml_cuda_moe_weights_kernel<<<(nw + 255) / 256, 256, 0, ctx->stream()>>>((const char *) w->data, w->nb[1], w->nb[2], (int) S, nw, wc.get());
    const dim3 grid((n_embd + 255) / 256, n_tok);
    if (S == 8) {
        ggml_cuda_moe_prompt_sum_kernel<8><<<grid, 256, 0, ctx->stream()>>>((const char *) x->data, x->nb[1], x->nb[2], wc.get(),
            (int) n_embd, (float *) out->data);
    } else {
        ggml_cuda_moe_prompt_sum_kernel<10><<<grid, 256, 0, ctx->stream()>>>((const char *) x->data, x->nb[1], x->nb[2], wc.get(),
            (int) n_embd, (float *) out->data);
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_fusion_trace("MOE_PROMPT_SUM");
    return count - 1;
}

// F2: MUL_MAT(x) -> [MUL_MAT(gate, one value)] -> SIGMOID(gate) -> MUL(x, sigmoid) -> ADD(residual, .) (qwen
// shared expert). The gate matvec runs first on its own, then x with the epilogue: 2 launches for 5 nodes.
static int ggml_cuda_try_gate_add_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * mm = cgraph->nodes[i];
    if (ggml_cuda_fusion_skipped("MOE_TAIL_GATE_ADD") || mm->op != GGML_OP_MUL_MAT || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * gmv = cgraph->nodes[i + 1];
    ggml_tensor * sig = cgraph->nodes[i + 2];
    ggml_tensor * mul = cgraph->nodes[i + 3];
    ggml_tensor * add = cgraph->nodes[i + 4];
    if (gmv->op != GGML_OP_MUL_MAT || gmv->type != GGML_TYPE_F32 || ggml_nelements(gmv) != 1 ||
            sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != gmv ||
            mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return 0;
    }
    if (!((mul->src[0] == mm && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == mm))) {
        return 0;
    }
    const ggml_tensor * resid = add->src[0] == mul ? add->src[1] : (add->src[1] == mul ? add->src[0] : nullptr);
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (resid == nullptr || resid == mul || !ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || ggml_nrows(mm) != 1 || ggml_nrows(src1) != 1 ||
            !ggml_are_same_shape(mm, mul) || !ggml_are_same_shape(mm, add) || !ggml_are_same_shape(mm, resid) ||
            resid->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(resid) || !ggml_is_contiguous(add)) {
        return 0;
    }
    const enum ggml_op ops[5] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int out_idx = i + 4;
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops, &out_idx, 1)) {
        return ggml_cuda_moe_tail_trace("F2 refused (uses)", mm);
    }
    if (ggml_cuda_in_compute_buffer(src0) || ggml_cuda_in_compute_buffer(gmv->src[0])) {
        return ggml_cuda_moe_tail_trace("F2 refused (a copy of the weights)", mm);
    }
    // gmv now runs before mm: it must not overwrite mm's input; the epilogue reads gmv and resid while writing add
    // (add may alias src1, read only by the q8_1 quantize that completes first)
    if (ggml_cuda_r172_overlap(gmv, src1) || ggml_cuda_r172_overlap(gmv, resid)) {
        return ggml_cuda_moe_tail_trace("F2 refused (gate aliases an input)", mm);
    }
    if (ggml_cuda_r172_overlap(add, gmv) || (add->data != resid->data && ggml_cuda_r172_overlap(add, resid))) {
        return ggml_cuda_moe_tail_trace("F2 refused (out aliases gate or residual)", mm);
    }
    if (!ggml_cuda_mmvq_warp_row_epilogue_ok(cuda_ctx->device, src0->type, src0->ne[0], false)) {
        return ggml_cuda_moe_tail_trace("F2 refused (not one warp per row)", mm);
    }
    // R172 K21: computed with the router
    const float * gate_pre = ggml_cuda_k21_take(cuda_ctx, gmv);
    if (gate_pre == nullptr) {
        ggml_cuda_mul_mat(*cuda_ctx, gmv->src[0], gmv->src[1], gmv);
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.epi_gate      = gmv;
    fusion.epi_gate_data = gate_pre;
    fusion.epi_add  = resid;
    fusion.epi_dst  = add;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, nullptr, mm, &fusion);
    ggml_cuda_moe_tail_trace("F2 fused", mm);
    ggml_cuda_fusion_trace("MOE_TAIL_GATE_ADD");
    return 4;
}

// R191: neighbours that multiply the same activation, with nothing but views between them, in one launch. One token, or 2 to 4 (R234)
static int ggml_cuda_try_mmvq_set_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int64_t n_tok = cgraph->nodes[i]->op == GGML_OP_MUL_MAT ? cgraph->nodes[i]->ne[1] : 0;
    const auto fits = [&](const ggml_tensor * t) {
        const ggml_tensor * w = t->src[0];
        const ggml_tensor * x = t->src[1];
        return t->op == GGML_OP_MUL_MAT && ggml_cuda_mmvq_set_supported(cuda_ctx->device, w->type) &&
            t->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->ne[1] == n_tok && ggml_nrows(x) == n_tok && ggml_nrows(w) == w->ne[1] &&
            (n_tok == 1 || (w->type == cgraph->nodes[i]->src[0]->type && w->ne[1] % GGML_CUDA_MMVQ_SET_ROWS == 0 && ggml_is_contiguous(t))) &&
            ggml_is_contiguous(w) && ggml_is_contiguous(x) && w->buffer != nullptr &&
            !ggml_backend_buft_is_cuda_split(w->buffer->buft) &&
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    if (n_tok < 1 || n_tok > GGML_CUDA_MMVQ_SET_MAX_TOK || ggml_cuda_fusion_skipped(n_tok > 1 ? "MMVQ_SET_ROWS" : "MMVQ_SET") || !fits(cgraph->nodes[i])) {
        return 0;
    }
    ggml_tensor * set[GGML_CUDA_MMVQ_SET_MAX] = { cgraph->nodes[i] };
    int n    = 1;
    int last = i;
    int j    = i + 1;
    for (; j < cgraph->n_nodes; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (n == GGML_CUDA_MMVQ_SET_MAX || !fits(t) || t->src[1] != set[0]->src[1]) {
            break;
        }
        set[n++] = t;
        last     = j;
    }
    // gate and up of an FFN have a kernel of their own
    if (n < 2 || (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_GLU)) {
        return 0;
    }
    float * dst [GGML_CUDA_MMVQ_SET_MAX];
    int     step[GGML_CUDA_MMVQ_SET_MAX];
    for (int m = 0; m < n; ++m) {
        dst [m] = (float *) set[m]->data;
        step[m] = (int) (set[m]->nb[1] / sizeof(float));
    }
    // R234: CONCAT(CONCAT(a, b), c) of three of them that nobody else reads (Q, K and V of linear attention): their rows go right there
    const int           j2    = j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CONCAT ? ggml_cuda_hc_seg_next(cgraph, j + 1) : cgraph->n_nodes;
    const ggml_tensor * inner = j2 < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    const ggml_tensor * outer = j2 < cgraph->n_nodes ? cgraph->nodes[j2] : nullptr;
    if (outer != nullptr && outer->op == GGML_OP_CONCAT && outer->src[0] == inner && ggml_get_op_params_i32(inner, 0) == 0 && ggml_get_op_params_i32(outer, 0) == 0 &&
            ggml_cuda_gdn_single_use(cgraph, inner) && outer->type == GGML_TYPE_F32 && ggml_is_contiguous(outer) && outer->ne[1] == n_tok && ggml_nrows(outer) == n_tok &&
            !ggml_cuda_fusion_skipped("MMVQ_SET_CONCAT")) {
        const ggml_tensor * part[3] = { inner->src[0], inner->src[1], outer->src[1] };
        int64_t offs[GGML_CUDA_MMVQ_SET_MAX];
        bool    ok = true;
        for (int m = 0; m < n; ++m) {
            int64_t at = 0;
            int     p  = 0;
            for (; p < 3 && part[p] != set[m]; ++p) {
                at += part[p]->ne[0];
            }
            offs[m] = p < 3 ? at : -1;
            ok = ok && (p < 3 ? ggml_cuda_gdn_single_use(cgraph, set[m]) : !ggml_cuda_r172_overlap(outer, set[m]));
        }
        if (ok && std::count_if(offs, offs + n, [](int64_t o) { return o >= 0; }) == 3) {
            for (int m = 0; m < n; ++m) {
                if (offs[m] >= 0) {
                    dst [m] = (float *) outer->data + offs[m];
                    step[m] = (int) outer->ne[0];
                }
            }
            last = j2;
            ggml_cuda_fusion_trace("MMVQ_SET_CONCAT");
        }
    }
    ggml_cuda_mul_mat_vec_q_set(*cuda_ctx, set, n, dst, step);
    ggml_cuda_moe_tail_trace(n == 6 ? "MMVQ_SET fused (6)" : "MMVQ_SET fused (2 to 5)", set[0]);
    ggml_cuda_fusion_trace(n_tok > 1 ? "MMVQ_SET_ROWS" : "MMVQ_SET");
    return last - i;
}

// R191: RMS_NORM -> MUL [-> ROPE] of Q, the same of K, SET_ROWS of K, SET_ROWS of V, for one token (rope.cuh)
static int ggml_cuda_try_qkv_store_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM || !ggml_cuda_qkv_store_head_ok(cgraph->nodes[i]->ne[0]) ||
            ggml_cuda_fusion_skipped("QKV_STORE")) {
        return 0;
    }
    const auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE;
    };
    int j = i;
    const auto next = [&]() {
        do {
            j++;
        } while (j < cgraph->n_nodes && is_view(cgraph->nodes[j]));
        return j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    };
    // read once, by a node of the fusion
    const auto elided = [&](const ggml_tensor * t) {
        for (int k = i; k < cgraph->n_nodes && k <= j; ++k) {
            if (cgraph->nodes[k] == t) {
                return ggml_node_get_use_count(cgraph, k) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            }
        }
        return false;
    };
    const auto on_device = [&](const ggml_tensor * t) {
        return t->buffer != nullptr && t->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device);
    };

    const int64_t n_embd_head = cgraph->nodes[i]->ne[0];

    // from the RMS_NORM at j to the node behind the last one that belongs to it
    const auto head_norm = [&](ggml_cuda_qkv_store::head_norm & h) {
        ggml_tensor * norm = cgraph->nodes[j];
        if (norm->op != GGML_OP_RMS_NORM || norm->type != GGML_TYPE_F32 || norm->src[0]->type != GGML_TYPE_F32 ||
                norm->ne[0] != n_embd_head || !ggml_is_contiguous(norm->src[0]) || norm->ne[2] != 1 || norm->ne[3] != 1) {
            return false;
        }
        ggml_tensor * mul = next();
        if (mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->src[1]->type != GGML_TYPE_F32 ||
                mul->src[1]->ne[0] != n_embd_head || ggml_nrows(mul->src[1]) != 1 || !on_device(mul->src[1]) ||
                !ggml_is_contiguous(mul) || !elided(norm)) {
            return false;
        }
        h.norm = norm;
        h.mul  = mul;
        ggml_tensor * rope = next();
        if (rope != nullptr && rope->op == GGML_OP_ROPE) {
            const int mode = rope->op_params[2];
            if (rope->src[0] != mul || (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) ||
                    rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) || rope->src[1]->ne[0] != 1 || !elided(mul) ||
                    rope->op_params[1] <= 0 || rope->op_params[1] > n_embd_head || rope->op_params[1] % 2 != 0) {
                return false;
            }
            h.rope = rope;
            next();
        }
        return true;
    };
    // SET_ROWS of one row at j; x: what it stores
    const auto rows = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_SET_ROWS && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F8_E4M3) &&
            t->src[0]->type == GGML_TYPE_F32 && ggml_nrows(t->src[0]) == 1 && ggml_is_contiguous(t->src[0]) &&
            t->src[0]->ne[0] % n_embd_head == 0 && t->src[1]->type == GGML_TYPE_I64 && ggml_nelements(t->src[1]) == 1 && on_device(t);
    };

    ggml_cuda_qkv_store op;
    if (!head_norm(op.q) || j >= cgraph->n_nodes || !head_norm(op.k) || j >= cgraph->n_nodes || !rows(cgraph->nodes[j])) {
        return 0;
    }
    op.k_rows = cgraph->nodes[j];
    op.v_rows = next();
    if (op.v_rows == nullptr || !rows(op.v_rows)) {
        return 0;
    }
    // K goes nowhere but into the cache
    for (const ggml_tensor * t = op.k_rows->src[0]; ; t = t->src[0]) {
        if (!elided(t) || t->data != op.k.out()->data) {
            return 0;
        }
        if (t == op.k.out()) {
            break;
        }
        if (!is_view(t) || t->src[0] == nullptr) {
            return 0;
        }
    }
    if (ggml_nelements(op.k_rows->src[0]) != ggml_nelements(op.k.norm)) {
        return 0;
    }
    // Q is written while K and V are read; each block of Q reads its head before it writes it
    const ggml_tensor * q = op.q.out();
    if (ggml_cuda_r172_overlap(q, op.k.norm->src[0]) || ggml_cuda_r172_overlap(q, op.v_rows->src[0]) ||
            (q->data != op.q.norm->src[0]->data && ggml_cuda_r172_overlap(q, op.q.norm->src[0]))) {
        return 0;
    }
    ggml_cuda_op_qkv_store(*cuda_ctx, op);
    ggml_cuda_kv_pool_cache_invalidate(*cuda_ctx, op.k_rows->src[1], op.k_rows);  // R173 P2c
    ggml_cuda_kv_pool_cache_invalidate(*cuda_ctx, op.v_rows->src[1], op.v_rows);
    ggml_cuda_fusion_trace("QKV_STORE");
    return j - i;
}

#include "runtime_decode_rows.inc"

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // D138 ablation hook: when the ablation pattern names the head node of a
    // candidate fusion, refuse the fusion so the node reaches
    // ggml_cuda_compute_forward and is ablated there. Fused launches (the
    // up+gate+GLU MMVQ site in particular) call the kernels directly from this
    // file, so without this hook an op-name ablation silently misses them and
    // the fused cost stays hidden in the "everything else" bucket.
    if (ggml_cuda_ablate_match(node)) {
        return 0;
    }

#if defined(GGML_USE_HIP)
    // R249: no other fusion reads f16 rows
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_half_rows(*cuda_ctx, node->src[1], false)) {
        return ggml_cuda_try_dense_prompt(cuda_ctx, cgraph, i);
    }
#endif

    // R172 K10: the whole decode hc segment as one persistent kernel
    if (const int seg = ggml_cuda_hc_seg_try(cuda_ctx, cgraph, i); seg > 0) {
        return seg;
    }

#if defined(GGML_USE_HIP)
    // R196: the hc segment of a prompt batch
    if (const int n = ggml_cuda_try_hc_prompt(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
#endif

#if defined(GGML_USE_HIP)
    if (const int n = ggml_cuda_try_dense_prompt(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
#endif

#if defined(GGML_USE_HIP)
    // R199: the feed-forward of a MoE layer, 1..8 rows
    if (const int n = ggml_cuda_try_moe_decode(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    // R199: what surrounds a gated delta net, 2..8 rows
    if (const int n = ggml_cuda_try_gdn_rows(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
#endif

    // R172 K18: the hc segment in three launches
    if (const int n = ggml_cuda_try_hc_split_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    // R172 K19: CONCAT + conv-state CPY + SSM_CONV (+ SILU) of a decode GDN layer
    if (const int n = ggml_cuda_try_conv_state_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    if (const int n = ggml_cuda_try_conv_prompt_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    if (const int n = ggml_cuda_try_moe_prompt_sum_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    // R172 K20: RMS_NORM -> MUL -> SIGMOID -> MUL (the gated norm of a GDN layer)
    if (const int n = ggml_cuda_try_norm_gate_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    // R189: the residual streams of NemoChonk between two blocks
    if (const int n = ggml_cuda_try_hc_streams_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    if (const int n = ggml_cuda_try_gdp_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    if (const int n = ggml_cuda_try_gdp_prompt_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    if (const int n = ggml_cuda_try_multi_cpy_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    // R172 K21: the MoE router with the shared-expert gate value (-1: node i launched alone)
    if (ggml_cuda_try_router_gate_fuse(cuda_ctx, cgraph, i) < 0) {
        return -1;
    }

    // R172 K16: the decode MoE tails as MMVQ epilogues (F1 routed sum, F2 shared-expert gate + residual)
    if ((ggml_cuda_moe_tail_fuse_mode() & 1) != 0) {
        if (const int n = ggml_cuda_try_moe_sum_fuse(cuda_ctx, cgraph, i); n > 0) {
            return n;
        }
    }
    if ((ggml_cuda_moe_tail_fuse_mode() & 2) != 0) {
        if (const int n = ggml_cuda_try_gate_add_fuse(cuda_ctx, cgraph, i); n > 0) {
            return n;
        }
    }

    // G10: paired GDN narrow f32 matvecs (ssm_alpha + ssm_beta share the
    // same input vector and shape, n=1). Opt-in for now: one two-output
    // launch replaces two separate MMVF calls and is bit-exact, but wall
    // A/B showed no measurable decode gain (graph-capture launch overhead
    // dominates), so the route stays OFF unless GGML_ROCM_GDN_PAIR=1.
    static bool gdn_pair_enabled = std::getenv("GGML_ROCM_GDN_PAIR") != nullptr &&
        std::atoi(std::getenv("GGML_ROCM_GDN_PAIR")) == 1 && !ggml_cuda_fusion_skipped("GDN_PAIR");
    if (gdn_pair_enabled && node->op == GGML_OP_MUL_MAT &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && node->src[1]->ne[1] == 1 &&
            node->src[0]->name && std::strstr(node->src[0]->name, "ssm_alpha")) {
        for (int j = i + 1; j < cgraph->n_nodes; ++j) {
            ggml_tensor * other = cgraph->nodes[j];
            if (other->op != GGML_OP_MUL_MAT || other->src[1] != node->src[1] ||
                other->src[0]->type != GGML_TYPE_F32 || other->src[1]->ne[1] != 1) {
                continue;
            }
            if (!other->src[0]->name || !std::strstr(other->src[0]->name, "ssm_beta")) {
                continue;
            }
            if (!ggml_are_same_shape(other->src[0], node->src[0])) {
                continue;
            }
            ggml_cuda_mul_mat_vec_f_pair(*cuda_ctx, node->src[0], node->src[1], node,
                                         other->src[0], other, cuda_ctx->stream());
            static bool trace_gdn_pair = std::getenv("GGML_TRACE_GDN_PAIR") != nullptr;
            if (trace_gdn_pair) {
                GGML_LOG_INFO("GGML_TRACE_GDN_PAIR: fused alpha=%s beta=%s i=%d j=%d\n",
                              node->name, other->name, i, j);
            }
            ggml_cuda_fusion_trace("GDN_PAIR");
            ggml_cuda_gdn_pair_skip_set.insert(node->data);
            ggml_cuda_gdn_pair_skip_set.insert(other->data);
            return 0;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            char fusion_name[64];
            if (args.delayed_softmax) {
                snprintf(fusion_name, sizeof(fusion_name), "%s", "TOPK_MOE_LATE_SOFTMAX");
            } else {
                snprintf(fusion_name, sizeof(fusion_name), "TOPK_MOE_%s%s%s%s",
                         args.sigmoid ? "SIGMOID" : "EARLY_SOFTMAX",
                         args.norm ? "_NORM" : "", args.prob_bias ? "_BIAS" : "", args.scale ? "_SCALE" : "");
            }
            const bool topk_skipped = ggml_cuda_fusion_skipped(fusion_name);
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                ggml_op gating_op = args.sigmoid ? GGML_OP_UNARY : GGML_OP_SOFT_MAX;
                int     out_nodes[2];  // nodes which can't be elided

                if (args.prob_bias) {
                    bias = cgraph->nodes[i + 2]->src[1];
                    ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i + 4;
                    ids          = cgraph->nodes[i + 4];
                } else {
                    ops.insert(ops.end(),
                               { gating_op, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i + 3;
                    ids          = cgraph->nodes[i + 3];
                }

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {
                    const bool ranges_ok = ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true);
                    // R173 P5: the D170 question on HIP - does an allocator overlap drop this fusion?
                    static const bool trace_topk = getenv("GGML_CUDA_TOPK_MOE_TRACE") != nullptr;
                    if (trace_topk) {
                        GGML_LOG_INFO("GGML_CUDA_TOPK_MOE_TRACE: %s rows=%lld %s\n", node->name,
                                (long long) ggml_nrows(node), ranges_ok ? "fused" : "dropped (overlap)");
                    }
                    if (ranges_ok && !topk_skipped) {
                        ggml_cuda_fusion_trace(fusion_name);
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                        return ops.size() - 1;
                    }
                    // R173 P5 (the HIP twin of GGML_VK_TOPK_MOE_STAGE, D170): the overlap is the allocator
                    // placing an output inside the logits of other rows, which it does differently from one
                    // request to the next - so dropping the fusion made Qwen4's logits depend on what ran
                    // before. The chain's only external sources are the logits and the bias (a weight), so
                    // a copy of the logits removes every overlap and the same kernel always runs.
                    // GGML_CUDA_TOPK_MOE_STAGE=0 restores the drop.
                    static const bool topk_stage = [] {
                        const char * v = getenv("GGML_CUDA_TOPK_MOE_STAGE");
                        return v == nullptr || atoi(v) != 0;
                    }();
                    if (topk_stage && !topk_skipped) {
                        const size_t nbytes = ggml_nbytes(logits);
                        ggml_cuda_pool_alloc<char> staged(cuda_ctx->pool(), nbytes);
                        CUDA_CHECK(cudaMemcpyAsync(staged.get(), logits->data, nbytes, cudaMemcpyDeviceToDevice,
                                                   cuda_ctx->stream()));
                        ggml_tensor logits_copy = *logits;
                        logits_copy.data = staged.get();
                        ggml_cuda_fusion_trace(fusion_name);
                        ggml_cuda_op_topk_moe(*cuda_ctx, &logits_copy, weights, ids, clamp, scale, bias, args);
                        return ops.size() - 1;
                    }
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (!topk_skipped &&
                        ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_fusion_trace(fusion_name);
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_fusion_trace(ggml_cuda_rope_set_rows_fusion_name(rope));
        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        ggml_cuda_kv_pool_cache_invalidate(*cuda_ctx, set_rows->src[1], set_rows);  // R173 P2c
        return 2;
    }

    // multi-(add or mul)
    if ((node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) &&
            !ggml_cuda_fusion_skipped(node->op == GGML_OP_ADD ? "MULTI_ADD" : "MULTI_MUL")) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            ggml_cuda_fusion_trace(node->op == GGML_OP_ADD ? "MULTI_ADD" : "MULTI_MUL");
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    if (const int n = ggml_cuda_try_mmvq_set_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }
    if (const int n = ggml_cuda_try_qkv_store_fuse(cuda_ctx, cgraph, i); n > 0) {
        return n;
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // gate + glu + up
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) {
                if (op_bias == GGML_OP_ADD) {
                    if (bias_node->src[0] == mul_node) {
                        return bias_node->src[1];
                    }
                    if (bias_node->src[1] == mul_node) {
                        return bias_node->src[0];
                    }
                    return (ggml_tensor *) nullptr;
                }
                GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
                GGML_ASSERT(bias_node->src[0] == mul_node);
                return bias_node->src[1];
            };

            ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (!ggml_cuda_fusion_skipped("MMF_GLU_BIAS") && ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_fusion_trace("MMF_GLU_BIAS");
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (!ggml_cuda_fusion_skipped("MMVQ_GLU_BIAS") && ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_fusion_trace("MMVQ_GLU_BIAS");
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (!ggml_cuda_fusion_skipped("MMF_GLU") && ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_fusion_trace("MMF_GLU");
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (!ggml_cuda_fusion_skipped("MMVQ_GLU") && ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_fusion_trace("MMVQ_GLU");
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // gate + add + glu + up + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (!ggml_cuda_fusion_skipped("MMF_BIAS") && ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_fusion_trace("MMF_BIAS");
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (!ggml_cuda_fusion_skipped("MMVQ_BIAS") && ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_fusion_trace("MMVQ_BIAS");
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_XCHG && !ggml_cuda_fusion_skipped("XCHG_NORM")) {
        const int n_nodes = ggml_cuda_xchg_norm_match(cgraph, i);
        if (n_nodes > 0) {
            ggml_cuda_fusion_trace("XCHG_NORM");
            ggml_cuda_op_xchg_norm(*cuda_ctx, cgraph, i, n_nodes);
            return n_nodes - 1;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_fusion_trace("RMS_NORM_MUL_ADD");
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_fusion_trace("RMS_NORM_MUL");
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_fusion_trace("SSM_CONV_BIAS_SILU");
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_fusion_trace("SSM_CONV_SILU");
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_fusion_trace(ggml_get_unary_op(node) == GGML_UNARY_OP_SILU ? "SILU_MUL" :
                               ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID ? "SIGMOID_MUL" : "SOFTPLUS_MUL");
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_fusion_trace("RELU_SQR");
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_fusion_trace("HC_POST_GATE");
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        // R246: and the squared relu of the capped value, if nobody else reads it
        if (!ggml_cuda_fusion_skipped("SOFTCAP_RELU_SQR") && ggml_cuda_can_fuse(cgraph, i + 3, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
            const ggml_tensor * cap = cgraph->nodes[i + 2];
            const ggml_tensor * in  = node->src[0];
            ggml_tensor *       sqr = cgraph->nodes[i + 4];
            const int64_t       k   = ggml_nelements(in);
            const float *       s   = (const float *) in->data;
            const float *       d   = (const float *) sqr->data;
            if (cgraph->nodes[i + 3]->src[0] == cap && ggml_cuda_gdn_single_use(cgraph, cap) && ggml_cuda_gdn_f32_vec(in, k) &&
                    ggml_cuda_gdn_f32_vec(sqr, k) && (d == s || d + k <= s || s + k <= d)) {
                ggml_cuda_fusion_trace("SOFTCAP_RELU_SQR");
                ggml_cuda_op_softcap_relu_sqr(*cuda_ctx, sqr, cap, node);
                return 4;
            }
        }
        ggml_cuda_fusion_trace("SCALE_TANH_SCALE");
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // R172: what the longer SCALE chains above did not take (qwen4exp hc: 1/hc -> silu, 1/hc -> sigmoid).
    // The unary may also be the head of UNARY -> MUL, which saves a pass over the larger product; leave
    // the unary to that pair so each node ends up in its better fusion.
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SIGMOID })) {
        const bool unary_mul_next =
            ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
            ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID });

        if (!unary_mul_next) {
            ggml_cuda_fusion_trace(ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU ? "SCALE_SILU" : "SCALE_SIGMOID");
            ggml_cuda_op_unary_scaled(*cuda_ctx, node, cgraph->nodes[i + 1]);
            return 1;
        }
    }

    return 0;
}

// R173 P2b: VRAM staging for the host-direct tier. A kernel reading a host-direct tensor goes over PCIe
// every time it touches it; decode touches each row once per token, but a prompt ubatch makes flash
// attention re-read the whole KV span once per query tile (and a batched expert matmul re-reads its
// weights per tile), so prompt reading collapsed to link speed (R173 section 3a). For large batches the
// span is copied into a pool scratch once, the node runs on the copy, and the source pointer is restored.
// GGML_CUDA_HOST_STAGE_MIN_TOKENS (default 128, 0 = off) is the batch size from which a node stages.
struct ggml_cuda_host_stage {
    ggml_tensor *              node = nullptr;
    ggml_tensor *              orig[GGML_MAX_SRC] = {};
    ggml_tensor                copy[GGML_MAX_SRC];
    ggml_cuda_pool_alloc<char> buf;
    bool                       active = false;
    struct ggml_cuda_expert_prefetch * pf = nullptr;  // R173: the copy lives in this prefetch ring slot
    int                        pf_slot   = -1;
    bool                       pf_keep   = false;     // R247: a later node of the graph reads the same slot
    cudaStream_t               pf_stream = nullptr;
    struct ggml_cuda_kv_prefetch * kvpf  = nullptr;   // R173: K and V are in the KV prefetch stage
};

static bool ggml_cuda_tensor_is_host_direct(const ggml_tensor * t) {
    const ggml_backend_buffer_t b = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
    return b != nullptr && ggml_backend_buft_is_cuda_host_direct(b->buft);
}

// R173 P4: a disk-tier tensor has no readable address at all, so every node reading one must be staged
static bool ggml_cuda_tensor_is_disk(const ggml_tensor * t) {
    const ggml_backend_buffer_t b = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
    return b != nullptr && ggml_backend_buft_is_cuda_disk(b->buft);
}

static bool ggml_cuda_node_reads_disk(const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        if (node->src[j] && ggml_cuda_tensor_is_disk(node->src[j])) {
            return true;
        }
    }
    return false;
}

// host function: the whole tensor from its file into the device's disk staging buffer
static void ggml_cuda_disk_read_span(const ggml_cuda_disk_source * s, size_t off, size_t size, char * dst) {
    const int nt = ggml_cuda_disk_threads();
    if (nt > 1 && size >= ((size_t) 8 << 20)) {
        const size_t piece = GGML_PAD((size + nt - 1) / nt, 4096);
        std::atomic<bool> ok{true};
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) {
            const size_t o = (size_t) t * piece;
            if (o >= size) {
                break;
            }
            const size_t n = std::min(piece, size - o);
            th.emplace_back([s, off, dst, o, n, &ok] {
                if (!ggml_cuda_disk_read(s->file, s->off + off + o, dst + o, n)) {
                    ok = false;
                }
                ggml_cuda_disk_fence();
            });
        }
        for (auto & t : th) {
            t.join();
        }
        if (!ok) {
            GGML_ABORT("ggml_cuda: disk tier: cannot read %zu bytes at %llu of '%s'", size,
                       (unsigned long long) (s->off + off), s->file->path.c_str());
        }
        ggml_cuda_disk_fence();
        return;
    }
    if (!ggml_cuda_disk_read(s->file, s->off + off, dst, size)) {
        GGML_ABORT("ggml_cuda: disk tier: cannot read %zu bytes at %llu of '%s'", size,
                   (unsigned long long) (s->off + off), s->file->path.c_str());
    }
    ggml_cuda_disk_fence();
}

static void ggml_cuda_disk_read_whole_cb(void * arg) {
    const auto * s = (const ggml_cuda_disk_source *) arg;
    ggml_cuda_disk_read_span(s, 0, s->size, s->dst);
}

static void ggml_cuda_disk_read_piece_cb(void * arg) {
    const auto * p = (const ggml_cuda_disk_piece *) arg;
    // GGML_TRACE_CUDA_DISK=1 (diagnostics): one line per piece, to see the read speed and whether the cards overlap
    static const bool trace = getenv("GGML_TRACE_CUDA_DISK") != nullptr;
    const int64_t t0 = trace ? ggml_time_us() : 0;
    ggml_cuda_disk_read_span(p->src, p->off, p->n, p->dst);
    if (trace) {
        fprintf(stderr, "GGML_TRACE_CUDA_DISK: dev=%d bytes=%zu begin_us=%lld end_us=%lld\n", p->src->device, p->n,
                (long long) t0, (long long) ggml_time_us());
    }
}

// host function: the missed experts of one cache step, in miss order, into the device's disk staging buffer
static void ggml_cuda_disk_read_misses_cb(void * arg) {
    const auto * c = (const ggml_cuda_expert_cache *) arg;
    const int32_t *  hdr    = c->lead ? c->lead->host_miss : c->host_miss;
    const int        n_miss = hdr[2];
    const int32_t *  miss_e = hdr + 4;
    for (int m = 0; m < n_miss; m++) {
        if (!ggml_cuda_disk_read(c->file, c->file_off + (uint64_t) miss_e[m] * c->ebytes, c->stage + (size_t) m * c->ebytes, c->ebytes)) {
            GGML_ABORT("ggml_cuda: disk tier: cannot read expert %d of '%s'", miss_e[m], c->file->path.c_str());
        }
    }
    ggml_cuda_disk_fence();
}

// R177: the matmul kernels read the last row of a quantized weight up to a multiple of MATRIX_ROW_PADDING, which the
// buffer types provide behind the tensor and a copy of ggml_nbytes does not. Every VRAM copy of an expert tensor
// allocates and zeroes these bytes. 0 for the Qwen experts (rows of 2048 and 512), not for NemoChonk (768).
static size_t ggml_cuda_host_stage_row_pad(const ggml_tensor * t) {
    if (!ggml_is_quantized(t->type) || t->ne[0] % MATRIX_ROW_PADDING == 0) {
        return 0;
    }
    return ggml_row_size(t->type, MATRIX_ROW_PADDING - t->ne[0] % MATRIX_ROW_PADDING);
}

static int64_t ggml_cuda_host_stage_min_tokens() {
    static const int64_t min_tokens = [] {
        const char * v = getenv("GGML_CUDA_HOST_STAGE_MIN_TOKENS");
        return v ? (int64_t) atoll(v) : (int64_t) 128;
    }();
    return min_tokens;
}

static int64_t ggml_cuda_host_stage_tokens(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_FLASH_ATTN_EXT: return node->src[0]->ne[1] * node->src[0]->ne[3];   // query rows
        case GGML_OP_MUL_MAT:        return node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3];
        case GGML_OP_MUL_MAT_ID:     return std::max<int64_t>(node->src[1]->ne[2], ggml_get_op_params_i32(node, 2));  // tokens, R247: of the whole batch
        default:                     return 0;
    }
}

// R213: flash attention that reads the whole K and V copies them to VRAM for every batch size. In place the kernel reads
// them once per 16 query columns, at 6 instead of 13 GB/s: 32 tokens behind 102K of Qwen3.8 took 5.9 s, with the copy 0.25.
// The sparse attention of Qwen4 reads the selected cells only and keeps the limit. So does the same model in a context too short
// for it: a few MiB there, but the stage is as large as the whole layer, and a first request of 36 tokens took 464 MiB at 475K.
static bool ggml_cuda_host_stage_fa_whole(const ggml_tensor * node, int64_t min_tokens) {
    if (ggml_cuda_host_stage_tokens(node) >= min_tokens) {
        return true;
    }
    static const bool any_size = getenv("GGML_CUDA_HOST_STAGE_MIN_TOKENS") == nullptr;
    return any_size && node->src[1] != nullptr && ggml_cuda_tensor_is_host_direct(node->src[1]) &&
           !ggml_cuda_fattn_is_qsa(node);
}

// Whether the node copies its host tensors to VRAM as a whole. R177: also a batch below min_tokens whose routed experts
// neither fit the cache step nor are few enough for the gather. Such a node used to read the experts in place over PCIe
// (RAM) or to read each tensor in sequence (disk): 31 tokens of NemoChonk, 11 of 512 experts each, took 6 s.
static bool ggml_cuda_host_stage_whole(const ggml_tensor * node, int64_t min_tokens) {
    if (min_tokens <= 0) {
        return false;
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        return ggml_cuda_host_stage_fa_whole(node, min_tokens);
    }
    if (ggml_cuda_host_stage_tokens(node) >= min_tokens) {
        return true;
    }
    if (node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const int64_t n_in = node->src[2]->ne[0] * node->src[2]->ne[1];
    const ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[ggml_cuda_get_device()];
    if (arena.base) {
        // the ring has its place in the arena; a gather or an inline copy would take as much VRAM from the pool
        return n_in > GGML_CUDA_EXPERT_CACHE_MAX_IN || n_in >= std::min<int64_t>(arena.active, node->src[0]->ne[2]);
    }
    return n_in > 128 && n_in * 2 > node->src[0]->ne[2];
}

// R173 P3: decode-sized MUL_MAT_ID on host-direct experts. The mat-vec kernel reading the routed experts
// straight out of RAM issues small scattered PCIe reads and reached ~3.6 GB/s. This kernel copies only the
// routed experts, slot t*n_used+k <- expert ids[t,k], with 16-byte streaming loads into a compact VRAM tensor,
// and writes the remapped ids (slot numbers), so the unchanged MMVQ then runs from VRAM.
static __global__ void ggml_cuda_expert_gather_kernel(
        const char * __restrict__ src, char * __restrict__ dst, const char * __restrict__ ids, int32_t * __restrict__ ids_out,
        const size_t expert_bytes, const int n_used, const size_t ids_nb0, const size_t ids_nb1) {
    const int slot = blockIdx.x;
    const int t    = slot / n_used;
    const int k    = slot % n_used;
    const int32_t e = *(const int32_t *) (ids + t*ids_nb1 + k*ids_nb0);
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        ids_out[slot] = slot;
    }
    const int4 * s = (const int4 *) (src + (size_t) e * expert_bytes);
    int4 *       d = (int4 *) (dst + (size_t) slot * expert_bytes);
    const size_t n = expert_bytes / sizeof(int4);
    for (size_t i = (size_t) blockIdx.y * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.y * blockDim.x) {
        d[i] = s[i];
    }
}

// R173 P3 step 2: CLOCK step of a routed-expert cache. One thread walks the n_in routed ids in order:
// a cached expert marks its slot referenced; a missing one takes the next slot the clock hand finds
// unreferenced and unused by this call, evicting its owner, and goes on the miss list. All state stays
// in VRAM, so the step replays inside a captured graph. n_in < slots guarantees a victim exists.
// R177: the state is laid out for cap slots, the step uses the first S of them (the expert arena grows and shrinks S).
// host (or nullptr): coherent pinned memory that also gets hdr[2] and the list of missed experts, for the disk tier. A
// copy of that list was a command of its own per layer and token, and one above ~1 KB cost 0.1 ms.
static __global__ void ggml_cuda_expert_cache_step_kernel(int32_t * __restrict__ meta, const char * __restrict__ ids,
        const size_t ids_nb0, const size_t ids_nb1, const int n_used, const int n_in, const int n_exp, const int cap, const int S,
        int32_t * __restrict__ host, uint32_t * box = nullptr, uint32_t * counter = nullptr, const uint64_t job = 0) {
    // box: R184, the mailbox of the expert feeder; host is its list then
    // the policy is a serial walk of dependent loads; done on global memory it cost ~1 us per access, so the
    // block stages map/owner/ref/use (n_exp + 3*cap ints) and the ids in LDS, thread 0 walks there, and the block
    // writes the state back
    extern __shared__ int32_t lds[];
    const int n_state = n_exp + 3 * cap;
    int32_t * ids_l   = lds + n_state;
    for (int k = threadIdx.x; k < n_state; k += blockDim.x) {
        lds[k] = meta[k];
    }
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        ids_l[i] = *(const int32_t *) (ids + (i / n_used) * ids_nb1 + (i % n_used) * ids_nb0);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
    int32_t * map     = lds;
    int32_t * owner   = map + n_exp;
    int32_t * ref     = owner + cap;
    int32_t * use     = ref + cap;
    int32_t * hdr     = meta + n_state;     // hand, call, n_miss (global)
    int32_t * miss_e  = hdr + 4;
    int32_t * miss_s  = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    int32_t * ids_out = miss_s + GGML_CUDA_EXPERT_CACHE_MAX_IN;

    int call = hdr[1] + 1;
    if (call <= 0) {                        // wrapped: no slot may carry a stale stamp
        for (int s = 0; s < cap; s++) {
            use[s] = 0;
        }
        call = 1;
    }
    hdr[1] = call;

    int hand   = hdr[0];
    int n_miss = 0;
    for (int i = 0; i < n_in; i++) {
        const int e = ids_l[i];
        int s = map[e];
        if (s < 0) {
            for (;;) {
                if (use[hand] != call) {
                    if (ref[hand] == 0) {
                        break;
                    }
                    ref[hand] = 0;
                }
                hand = hand + 1 == S ? 0 : hand + 1;
            }
            s = hand;
            hand = hand + 1 == S ? 0 : hand + 1;
            if (owner[s] >= 0) {
                map[owner[s]] = -1;
            }
            owner[s] = e;
            map[e]   = s;
            miss_e[n_miss] = e;
            miss_s[n_miss] = s;
            if (host != nullptr) {
                host[4 + n_miss] = e;
            }
            n_miss++;
        }
        ref[s] = 1;
        use[s] = call;
        ids_out[i] = s;
    }
    hdr[0] = hand;
    hdr[2] = n_miss;
    if (host != nullptr) {
        host[2] = n_miss;
    }
#if defined(GGML_USE_HIP)
    if (box != nullptr && n_miss > 0) {
        ggml_cuda_expert_feed_post(hdr, box, counter, job);
    }
#endif
    }
    __syncthreads();
    for (int k = threadIdx.x; k < n_state; k += blockDim.x) {
        meta[k] = lds[k];
    }
}

// R177: slots [s0, s1) of a cache come or go with the arena rows they live in: what they held is gone either way. New
// slots are the next victims (grow), a hand beyond the last slot starts over.
static __global__ void ggml_cuda_expert_cache_resize_kernel(int32_t * __restrict__ meta, const int n_exp, const int cap,
        const int s0, const int s1, const int grow) {
    int32_t * owner = meta + n_exp;
    int32_t * ref   = owner + cap;
    int32_t * use   = ref + cap;
    int32_t * hdr   = use + cap;
    for (int s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        const int e = owner[s];
        if (e >= 0) {
            meta[e] = -1;
        }
        owner[s] = -1;
        ref[s]   = 0;
        use[s]   = 0;
    }
    if (threadIdx.x == 0) {
        if (grow) {
            hdr[0] = s0;
        } else if (hdr[0] >= s0) {
            hdr[0] = 0;
        }
    }
}

// copies n bytes and zeroes the pad bytes behind them (both multiples of 16), one of gridDim.y blocks
static __device__ __forceinline__ void ggml_cuda_expert_copy(const char * __restrict__ src, char * __restrict__ dst,
        const size_t n_bytes, const size_t pad) {
    const int4 * s = (const int4 *) src;
    int4 *       d = (int4 *) dst;
    const size_t n = n_bytes / sizeof(int4);
    for (size_t i = (size_t) blockIdx.y * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.y * blockDim.x) {
        d[i] = s[i];
    }
    if (blockIdx.y == 0) {
        for (size_t i = n + threadIdx.x; i < n + pad / sizeof(int4); i += blockDim.x) {
            d[i] = make_int4(0, 0, 0, 0);
        }
    }
}

// copies the missed experts from host memory into their slots; launched for the worst case, block x
// beyond the miss count of this call returns at once. by_miss: src holds the misses in miss order (disk tier)
// instead of the whole tensor. S = capacity of the state here and below, slot s starts at s * stride.
static __global__ void ggml_cuda_expert_cache_fill_kernel(const int32_t * __restrict__ meta, const char * __restrict__ src,
        char * __restrict__ w, const size_t ebytes, const size_t stride, const size_t pad, const int n_exp, const int S, const int by_miss) {
    const int32_t * hdr    = meta + n_exp + 3 * S;
    const int32_t * miss_e = hdr + 4;
    const int32_t * miss_s = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    const int m = blockIdx.x;
    if (m >= hdr[2]) {
        return;
    }
    ggml_cuda_expert_copy(src + (size_t) (by_miss ? m : miss_e[m]) * ebytes, w + (size_t) miss_s[m] * stride, ebytes, pad);
}

// the same for the n_ten host-memory tensors of a cache group in one launch: block x = miss * n_ten + tensor. Every
// pointer is its own argument, the HIP runtime orders launches by the allocations it finds among the arguments.
// stride 0: each tensor's slots are packed.
static __global__ void ggml_cuda_expert_cache_fill_group_kernel(const int32_t * __restrict__ meta, const int n_exp, const int S,
        const size_t stride, const size_t pad, const int n_ten, const char * s0, char * w0, const size_t b0, const char * s1, char * w1, const size_t b1,
        const char * s2, char * w2, const size_t b2, const char * s3, char * w3, const size_t b3) {
    const int32_t * hdr    = meta + n_exp + 3 * S;
    const int32_t * miss_e = hdr + 4;
    const int32_t * miss_s = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    const int m = blockIdx.x / n_ten;
    const int t = blockIdx.x % n_ten;
    if (m >= hdr[2]) {
        return;
    }
    const char * src    = t == 0 ? s0 : t == 1 ? s1 : t == 2 ? s2 : s3;
    char *       w      = t == 0 ? w0 : t == 1 ? w1 : t == 2 ? w2 : w3;
    const size_t ebytes = t == 0 ? b0 : t == 1 ? b1 : t == 2 ? b2 : b3;
    ggml_cuda_expert_copy(src + (size_t) miss_e[m] * ebytes, w + (size_t) miss_s[m] * (stride ? stride : ebytes), ebytes, pad);
}

// R173: prefill warm-up of the decode cache (the D159 GGML_VK_EXPERT_CACHE_FILL twin). A large batch has the
// whole expert tensor in VRAM (the P2b copy), so the cache is rebuilt from it: the S experts routed most often by
// the ubatch (ties: lower id) take slots 0..S-1, VRAM -> VRAM. One block; n_exp <= 1024. cap: capacity of the state.
static __global__ void ggml_cuda_expert_cache_refill_kernel(int32_t * __restrict__ meta, const char * __restrict__ ids,
        const size_t ids_nb0, const size_t ids_nb1, const int n_used, const int n_tokens, const int n_exp, const int cap, const int S) {
    __shared__ int cnt[1024];
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        cnt[e] = 0;
    }
    __syncthreads();
    const int n_in = n_used * n_tokens;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        const int e = *(const int32_t *) (ids + (size_t) (i / n_used) * ids_nb1 + (size_t) (i % n_used) * ids_nb0);
        if (e >= 0 && e < n_exp) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();
    int32_t * map   = meta;
    int32_t * owner = map + n_exp;
    int32_t * ref   = owner + cap;
    int32_t * use   = ref + cap;
    int32_t * hdr   = use + cap;
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const int c = cnt[e];
        int rank = 0;
        for (int f = 0; f < n_exp; f++) {
            const int d = cnt[f];
            rank += d > c || (d == c && f < e);
        }
        if (rank < S) {
            map[e]      = rank;
            owner[rank] = e;
            ref[rank]   = c > 0;
            use[rank]   = 0;
        } else {
            map[e] = -1;
        }
    }
    if (threadIdx.x == 0) {
        hdr[0] = 0;
    }
}

// slot s <- expert owner[s] of the VRAM copy of the tensor
static __global__ void ggml_cuda_expert_cache_copy_all_kernel(const int32_t * __restrict__ meta, const char * __restrict__ src,
        char * __restrict__ w, const size_t ebytes, const size_t stride, const size_t pad, const int n_exp) {
    const int s = blockIdx.x;
    const int32_t e = meta[n_exp + s];
    if (e < 0) {
        return;
    }
    ggml_cuda_expert_copy(src + (size_t) e * ebytes, w + (size_t) s * stride, ebytes, pad);
}

// GGML_CUDA_DISK_VERIFY=1 (diagnostics, slow): after a disk-tier cache is filled, the filled slots are copied to
// pinned memory and a host function compares them with the file; mismatches are counted and logged.
struct ggml_cuda_disk_verify_buf {
    char *    data = nullptr;  // pinned, mapped: slots in list order
    int32_t * ids  = nullptr;  // pinned, mapped: [0] = count, [1 + m] = expert of entry m
    size_t    size = 0;
};
static ggml_cuda_disk_verify_buf ggml_cuda_disk_verify_bufs[GGML_CUDA_MAX_DEVICES];
static std::atomic<int64_t> ggml_cuda_disk_verify_checked{0};
static std::atomic<int64_t> ggml_cuda_disk_verify_bad{0};

static bool ggml_cuda_disk_verify_on() {
    static const bool on = getenv("GGML_CUDA_DISK_VERIFY") != nullptr && atoi(getenv("GGML_CUDA_DISK_VERIFY")) != 0;
    return on;
}

// all > 0: the first all slots (owner list); all = 0: the misses of the last step
static __global__ void ggml_cuda_disk_verify_gather_kernel(const int32_t * __restrict__ meta, const char * __restrict__ w,
        const size_t ebytes, const size_t stride, const int n_exp, const int S, const int all, char * __restrict__ vbuf, int32_t * __restrict__ vids) {
    const int32_t * owner  = meta + n_exp;
    const int32_t * hdr    = meta + n_exp + 3 * S;
    const int32_t * miss_e = hdr + 4;
    const int32_t * miss_s = miss_e + GGML_CUDA_EXPERT_CACHE_MAX_IN;
    const int count = all ? all : hdr[2];
    const int m = blockIdx.x;
    if (m == 0 && threadIdx.x == 0) {
        vids[0] = count;
    }
    if (m >= count) {
        return;
    }
    const int e = all ? owner[m] : miss_e[m];
    const int s = all ? m : miss_s[m];
    if (threadIdx.x == 0) {
        vids[1 + m] = e;
    }
    const int4 * a = (const int4 *) (w + (size_t) s * stride);
    int4 *       d = (int4 *) (vbuf + (size_t) m * ebytes);
    for (size_t i = threadIdx.x; i < ebytes / sizeof(int4); i += blockDim.x) {
        d[i] = a[i];
    }
}

struct ggml_cuda_disk_verify_arg {
    const ggml_cuda_expert_cache * c;
    ggml_cuda_disk_verify_buf *    vb;
    const char *                   name;
};

static void ggml_cuda_disk_verify_cb(void * p) {
    const auto * a = (const ggml_cuda_disk_verify_arg *) p;
    const int count = a->vb->ids[0];
    std::vector<char> tmp(a->c->ebytes);
    for (int m = 0; m < count; m++) {
        const int e = a->vb->ids[1 + m];
        if (e < 0 || e >= a->c->n_exp) {
            continue;
        }
        if (!ggml_cuda_disk_read(a->c->file, a->c->file_off + (uint64_t) e * a->c->ebytes, tmp.data(), a->c->ebytes)) {
            continue;
        }
        ggml_cuda_disk_verify_checked++;
        if (memcmp(tmp.data(), a->vb->data + (size_t) m * a->c->ebytes, a->c->ebytes) != 0) {
            size_t first = 0;
            while (first < a->c->ebytes && tmp[first] == a->vb->data[(size_t) m * a->c->ebytes + first]) {
                first++;
            }
            const int64_t bad = ++ggml_cuda_disk_verify_bad;
            if (bad <= 20) {
                GGML_LOG_ERROR("disk verify: %s expert %d slot entry %d differs from the file at byte %zu of %zu\n",
                        a->name, e, m, first, a->c->ebytes);
            }
        }
    }
    const int64_t n = ggml_cuda_disk_verify_checked.load();
    if (n % 20000 < (int64_t) count) {
        GGML_LOG_INFO("disk verify: %lld experts checked, %lld bad\n", (long long) n, (long long) ggml_cuda_disk_verify_bad.load());
    }
}

static std::mutex ggml_cuda_disk_verify_mutex;
static std::map<std::pair<const void *, int>, std::unique_ptr<ggml_cuda_disk_verify_arg>> ggml_cuda_disk_verify_args;

static void ggml_cuda_disk_verify(ggml_backend_cuda_context & ctx, const ggml_cuda_expert_cache * c, const char * name, int all) {
    if (!ggml_cuda_disk_verify_on() || c->file == nullptr) {
        return;
    }
    ggml_cuda_disk_verify_buf & vb = ggml_cuda_disk_verify_bufs[ctx.device];
    const size_t need = (size_t) c->slots * c->ebytes;
    if (vb.size < need) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (vb.data) {
            CUDA_CHECK(cudaFreeHost(vb.data));
        }
#if defined(GGML_USE_HIP)
        const unsigned flags = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
        if (vb.ids == nullptr) {
            CUDA_CHECK(hipHostMalloc((void **) &vb.ids, (2 + 1024) * sizeof(int32_t), flags));
        }
        CUDA_CHECK(hipHostMalloc((void **) &vb.data, need, flags));
#else
        if (vb.ids == nullptr) {
            CUDA_CHECK(cudaHostAlloc((void **) &vb.ids, (2 + 1024) * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
        }
        CUDA_CHECK(cudaHostAlloc((void **) &vb.data, need, cudaHostAllocMapped | cudaHostAllocPortable));
#endif
        vb.size = need;
    }
    ggml_cuda_disk_verify_arg * arg;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_disk_verify_mutex);
        auto & slot = ggml_cuda_disk_verify_args[{ (const void *) c, all }];
        if (!slot) {
            slot = std::make_unique<ggml_cuda_disk_verify_arg>();
        }
        *slot = { c, &vb, name };
        arg   = slot.get();
    }
    ggml_cuda_disk_verify_gather_kernel<<<(unsigned) (all ? c->in_use() : GGML_CUDA_EXPERT_CACHE_MAX_IN), 256, 0, ctx.stream()>>>(
        c->state(), c->w, c->ebytes, c->stride, c->n_exp, c->slots, all ? c->in_use() : 0, vb.data, vb.ids);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), ggml_cuda_disk_verify_cb, arg));
}

// R173 P6: slots per expert tensor, from GGML_CUDA_EXPERT_CACHE_SLOTS or else from the planner's
// GGML_VK_EXPERT_CACHE_SLOTS (serve.ps1 and GUI 2.0 write that name). A bare number is the default (128 without
// either), "ROCm<N>=S" sets device N, entries naming another backend ("Vulkan0=128") are ignored; 0 turns it off.
static int ggml_cuda_expert_cache_slots(int device) {
    static const std::vector<int> slots = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_CACHE_SLOTS");
        return ggml_cuda_env_per_device(v ? v : getenv("GGML_VK_EXPERT_CACHE_SLOTS"), 128);
    }();
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES ? slots[device] : 128;
}

// hdr[4] and the missed experts of one step, written by the GPU and read by the host functions of the disk tier
static int32_t * ggml_cuda_expert_miss_list_alloc() {
    int32_t * p = nullptr;
    const size_t size = (4 + GGML_CUDA_EXPERT_CACHE_MAX_IN) * sizeof(int32_t);
#if defined(GGML_USE_HIP)
    CUDA_CHECK(hipHostMalloc((void **) &p, size, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
#else
    CUDA_CHECK(cudaHostAlloc((void **) &p, size, cudaHostAllocMapped | cudaHostAllocPortable));
#endif
    memset(p, 0, size);
    return p;
}

static ggml_cuda_expert_cache * ggml_cuda_expert_cache_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    const int slots_env = ggml_cuda_expert_cache_slots(ctx.device);
    if (slots_env <= 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_expert_cache_mutex);
    ggml_cuda_expert_arena * arena = ggml_cuda_expert_arenas[ctx.device].base ? &ggml_cuda_expert_arenas[ctx.device] : nullptr;
    for (auto & c : ggml_cuda_expert_caches) {
        if (c->device == ctx.device && c->key == src0->data) {
            return c->w || (arena && arena->building) ? c.get() : nullptr;
        }
    }
    if (arena && !arena->building) {
        return nullptr;  // only ggml_cuda_expert_arena_begin adds caches to the arena
    }
    // no allocation while a graph is being captured: that token takes the gather, the next one creates the cache
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    auto c    = std::make_unique<ggml_cuda_expert_cache>();
    c->device = ctx.device;
    c->key    = src0->data;
    c->n_exp  = (int) src0->ne[2];
    c->slots  = std::min(slots_env, c->n_exp);
    c->ebytes = src0->nb[2];
    c->stride = c->ebytes;
    c->type   = src0->type;
    c->tsize  = ggml_type_size(src0->type);
    if (ggml_cuda_tensor_is_disk(src0)) {
        ggml_cuda_disk_source * s = ggml_cuda_disk_source_get(src0->data);
        if (s == nullptr) {
            return nullptr;
        }
        c->file     = s->file;
        c->file_off = s->off;
        c->stage    = ggml_cuda_disk_stage_get(ctx.device);
        c->host_miss = ggml_cuda_expert_miss_list_alloc();
    }
    // a regular device buffer, so that a node reading the cached experts looks like one reading VRAM weights
    const size_t row_pad = ggml_cuda_host_stage_row_pad(src0);
    if (arena) {
        c->arena = arena;
        c->buf   = arena->buf;
        c->pad   = GGML_PAD(row_pad, 16);
        arena->caches.push_back(c.get());
        ggml_cuda_expert_caches.push_back(std::move(c));
        return ggml_cuda_expert_caches.back().get();  // w, stride and state: ggml_cuda_expert_arena_layout
    }
    c->buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(ctx.device), (size_t) c->slots * c->ebytes + row_pad);
    if (c->buf != nullptr) {
        ggml_backend_buffer_set_usage(c->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        c->w = (char *) ggml_backend_buffer_get_base(c->buf);
    }
    if (c->w == nullptr || cudaMalloc((void **) &c->meta, c->meta_ints() * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (c->buf) {
            ggml_backend_buffer_free(c->buf);
            c->buf = nullptr;
        }
        if (c->host_miss) {
            CUDA_CHECK(cudaFreeHost(c->host_miss));
            c->host_miss = nullptr;
        }
        c->w    = nullptr;
        c->meta = nullptr;
        GGML_LOG_WARN("%s: device %d: no VRAM for the expert cache of %s, it keeps the gather\n", __func__, ctx.device, src0->name);
        ggml_cuda_expert_caches.push_back(std::move(c));
        return nullptr;
    }
    if (row_pad > 0) {
        CUDA_CHECK(cudaMemsetAsync(c->w + (size_t) c->slots * c->ebytes, 0, row_pad, ctx.stream()));
    }
    // map and owner -1, ref/use/hdr/lists 0
    CUDA_CHECK(cudaMemsetAsync(c->meta, 0xFF, ((size_t) c->n_exp + c->slots) * sizeof(int32_t), ctx.stream()));
    CUDA_CHECK(cudaMemsetAsync(c->meta + c->n_exp + c->slots, 0,
                               (c->meta_ints() - c->n_exp - c->slots) * sizeof(int32_t), ctx.stream()));
    GGML_LOG_INFO("%s: device %d: expert cache for %s: %d of %d experts, %.1f MiB\n", __func__, ctx.device, src0->name,
                  c->slots, c->n_exp, (double) c->slots * c->ebytes / (1024.0 * 1024.0));
    ggml_cuda_expert_caches.push_back(std::move(c));
    return ggml_cuda_expert_caches.back().get();
}

// GGML_CUDA_EXPERT_CACHE_STATS=N (diagnostics, synchronizes; run with GGML_HIP_DISABLE_GRAPHS=1): every N steps per
// device, log ids, misses and missed bytes of the steps since the last line (a step covers one tensor or one group)
static int ggml_cuda_expert_cache_stats_every() {
    static const int every = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_CACHE_STATS");
        return v ? atoi(v) : 0;
    }();
    return every;
}

// start of a step: its time (policy, reads, copies) is measured to the idle stream
static int64_t ggml_cuda_expert_cache_stats_begin(ggml_backend_cuda_context & ctx) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (ggml_cuda_expert_cache_stats_every() <= 0 || (cudaStreamIsCapturing(ctx.stream(), &cap), cap != cudaStreamCaptureStatusNone)) {
        return 0;
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    return ggml_time_us();
}

static void ggml_cuda_expert_cache_stats(ggml_backend_cuda_context & ctx, const ggml_cuda_expert_cache * c, int64_t n_in, size_t miss_bytes,
        int64_t t0) {
    const int stats_every = ggml_cuda_expert_cache_stats_every();
    if (stats_every <= 0) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
    static int64_t calls[GGML_CUDA_MAX_DEVICES], ins[GGML_CUDA_MAX_DEVICES], miss[GGML_CUDA_MAX_DEVICES];
    static double  bytes[GGML_CUDA_MAX_DEVICES];
    // [0] steps without a miss, [1] the others
    static double  ms[GGML_CUDA_MAX_DEVICES][2];
    static int64_t steps[GGML_CUDA_MAX_DEVICES][2];
    int32_t nm = 0;
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    const double dt = (ggml_time_us() - t0) / 1000.0;
    CUDA_CHECK(cudaMemcpyAsync(&nm, c->hdr() + 2, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    const int d = ctx.device;
    calls[d]++; ins[d] += n_in; miss[d] += nm; bytes[d] += (double) nm * miss_bytes;
    ms[d][nm > 0] += dt;
    steps[d][nm > 0]++;
    if (calls[d] % stats_every == 0) {
        const double idle = ms[d][0] / std::max<int64_t>(1, steps[d][0]);  // launches and synchronization
        const double copy = ms[d][1] - idle * steps[d][1];
        GGML_LOG_INFO("%s: device %d: %lld calls, %.2f ids/call, %.3f misses/call, %.1f%% miss, %.1f MiB missed, %.3f ms per step "
                "without a miss, %.3f ms more per miss (%.1f GB/s)\n",
                __func__, d, (long long) calls[d], (double) ins[d] / calls[d], (double) miss[d] / calls[d],
                100.0 * miss[d] / std::max<int64_t>(1, ins[d]), bytes[d] / (1024.0 * 1024.0), idle,
                copy / std::max<int64_t>(1, miss[d]), copy > 0 ? bytes[d] / copy / 1e6 : 0.0);
        calls[d] = ins[d] = miss[d] = 0; bytes[d] = 0;
        ms[d][0] = ms[d][1] = 0; steps[d][0] = steps[d][1] = 0;
    }
}

// GGML_CUDA_EXPERT_TRACE=FILE (diagnostics, synchronizes; run with GGML_HIP_DISABLE_GRAPHS=1): the routed experts of every
// cache step, one line "device tensor n_used: ids", to try cache policies and sizes offline
static void ggml_cuda_expert_trace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * ids) {
    static FILE * f = getenv("GGML_CUDA_EXPERT_TRACE") ? fopen(getenv("GGML_CUDA_EXPERT_TRACE"), "w") : nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (f == nullptr || (cudaStreamIsCapturing(ctx.stream(), &cap), cap != cudaStreamCaptureStatusNone)) {
        return;
    }
    std::vector<char> buf(ids->nb[1] * ids->ne[1]);
    CUDA_CHECK(cudaMemcpyAsync(buf.data(), ids->data, (ids->ne[1] - 1) * ids->nb[1] + ids->ne[0] * ids->nb[0], cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    fprintf(f, "%d %s %d:", ctx.device, src0->name, (int) ids->ne[0]);
    for (int64_t t = 0; t < ids->ne[1]; t++) {
        for (int64_t k = 0; k < ids->ne[0]; k++) {
            fprintf(f, " %d", *(const int32_t *) (buf.data() + t * ids->nb[1] + k * ids->nb[0]));
        }
    }
    fputc('\n', f);
}

static bool ggml_cuda_host_stage_cache_experts(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_cuda_host_stage & st) {
    ggml_tensor * src0 = node->src[0];
    ggml_tensor * ids  = node->src[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_in   = ids->ne[0] * ids->ne[1];
    if (n_in > GGML_CUDA_EXPERT_CACHE_MAX_IN) {
        return false;
    }
    ggml_cuda_expert_cache * c = ggml_cuda_expert_cache_get(ctx, src0);
    if (c == nullptr || n_in >= c->in_use() || c->lead != nullptr) {
        return false;  // a grouped cache is only stepped by ggml_cuda_expert_group_step
    }
    const int n_slots = c->in_use();
    int32_t * ids_out = c->meta + c->n_exp + 3 * c->slots + 4 + 2 * GGML_CUDA_EXPERT_CACHE_MAX_IN;

    const size_t step_lds = ((size_t) c->n_exp + 3 * (size_t) c->slots + GGML_CUDA_EXPERT_CACHE_MAX_IN) * sizeof(int32_t);
    if (step_lds > 48 * 1024) {
        return false;
    }
    const int64_t t0 = ggml_cuda_expert_cache_stats_begin(ctx);
    ggml_cuda_expert_cache_step_kernel<<<1, 256, step_lds, ctx.stream()>>>(
        c->meta, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_in, c->n_exp, c->slots, n_slots, c->host_miss);
    CUDA_CHECK(cudaGetLastError());
    const char * fill_src = (const char *) src0->data;
    int          by_miss  = 0;
    if (c->file != nullptr) {
        // R173 P4: the step left the miss list in host_miss; the misses from the file into the staging buffer, then the fill
        CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), ggml_cuda_disk_read_misses_cb, c));
        fill_src = c->stage;
        by_miss  = 1;
    }
    ggml_cuda_expert_cache_fill_kernel<<<dim3((unsigned) n_in, 32), 256, 0, ctx.stream()>>>(
        c->meta, fill_src, c->w, c->ebytes, c->stride, c->pad, c->n_exp, c->slots, by_miss);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_disk_verify(ctx, c, src0->name, 0);
    ggml_cuda_expert_cache_stats(ctx, c, n_in, c->ebytes, t0);

    st.copy[0]       = *src0;
    st.copy[0].data  = c->w;
    st.copy[0].ne[2] = n_slots;
    st.copy[0].nb[2] = c->stride;
    st.copy[0].nb[3] = st.copy[0].nb[2] * n_slots;
    st.orig[0]       = src0;
    node->src[0]     = &st.copy[0];

    st.copy[2]           = *ids;
    st.copy[2].data      = ids_out;
    st.copy[2].nb[0]     = sizeof(int32_t);
    st.copy[2].nb[1]     = sizeof(int32_t) * n_used;
    st.copy[2].nb[2]     = st.copy[2].nb[1] * ids->ne[1];
    st.copy[2].nb[3]     = st.copy[2].nb[2];
    st.copy[2].view_src  = nullptr;
    st.copy[2].view_offs = 0;
    st.orig[2]           = ids;
    node->src[2]         = &st.copy[2];

    st.node   = node;
    st.active = true;
    return true;
}

static bool ggml_cuda_expert_gather_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_GATHER");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

// R173 P6: one cache step per layer (the D159 expert_groups twin). The expert tensors of a layer (gate, up, down) are
// routed by the same ids, so their caches always hold the same experts; stepping each on its own cost three CLOCK
// walks and three fills per layer and token, and a host-staged node runs unfused, which lost the gate+up+GLU kernel
// and the down+weights+sum epilogue (F1). Here the first of these nodes steps the group's one state, one launch copies
// the missed experts of all its tensors, and all the group's nodes read the cached experts until the end of the
// graph: to the rest of the graph code they are ordinary nodes on VRAM weights, so every fusion applies.
// GGML_CUDA_EXPERT_CACHE_GROUP=0: one cache state per tensor, as before.
constexpr int GGML_CUDA_EXPERT_GROUP_MAX = 4;

struct ggml_cuda_expert_group_patch {
    struct entry { ggml_tensor * node; ggml_tensor * src0; ggml_tensor * ids; };
    std::vector<entry>      entries;
    std::deque<ggml_tensor> copies;  // stable addresses

    void restore() {
        for (auto & e : entries) {
            e.node->src[0] = e.src0;
            e.node->src[2] = e.ids;
        }
        entries.clear();
        copies.clear();
    }
    ~ggml_cuda_expert_group_patch() { restore(); }
};

static bool ggml_cuda_expert_cacheable(const ggml_tensor * node) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * ids  = node->src[2];
    return node->op == GGML_OP_MUL_MAT_ID && src0 != nullptr && ids != nullptr &&
           (ggml_cuda_tensor_is_host_direct(src0) || ggml_cuda_tensor_is_disk(src0)) && ids->type == GGML_TYPE_I32 &&
           ids->ne[2] == 1 && !ggml_cuda_tensor_is_host_direct(ids) && !ggml_cuda_tensor_is_disk(ids) &&
           ggml_is_contiguous(src0) && src0->ne[3] == 1 && src0->view_src == nullptr && src0->nb[2] % 16 == 0 &&
           ((uintptr_t) src0->data) % 16 == 0;
}

// the group of node i, linked when its caches are first created; nullptr = the node has none. nodes = its members.
static ggml_cuda_expert_cache * ggml_cuda_expert_group_get(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        std::vector<ggml_tensor *> & nodes, std::vector<ggml_cuda_expert_cache *> & caches) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_CACHE_GROUP");
        return v == nullptr || atoi(v) != 0;
    }();
    nodes.clear();
    caches.clear();
    if (!enabled || cgraph == nullptr || i < 0 || ggml_cuda_expert_cache_slots(ctx.device) <= 0 ||
            !ggml_cuda_expert_cacheable(cgraph->nodes[i])) {
        return nullptr;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    for (int j = i; j < cgraph->n_nodes && j < i + 32; j++) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_MUL_MAT_ID || n->src[2] != first->src[2] || !ggml_cuda_expert_cacheable(n) ||
                n->src[0]->ne[2] != first->src[0]->ne[2]) {
            continue;
        }
        for (const ggml_tensor * o : nodes) {
            if (o->src[0]->data == n->src[0]->data) {
                return nullptr;
            }
        }
        nodes.push_back(n);
    }
    if (nodes.size() < 2 || nodes.size() > (size_t) GGML_CUDA_EXPERT_GROUP_MAX) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_expert_cache_mutex);
        for (const ggml_tensor * n : nodes) {
            for (auto & c : ggml_cuda_expert_caches) {
                if (c->device == ctx.device && c->key == n->src[0]->data) {
                    caches.push_back(c.get());
                }
            }
        }
    }
    if (!caches.empty()) {
        // known tensors: exactly the linked group, or no group at all
        ggml_cuda_expert_cache * lead = caches[0]->lead;
        if (lead == nullptr || caches.size() != nodes.size() || (size_t) lead->n_group != nodes.size()) {
            return nullptr;
        }
        for (const auto * c : caches) {
            if (c->lead != lead) {
                return nullptr;
            }
        }
        return lead;
    }
    // created together, so that no cache of the group has a history of its own (nothing is created during a capture)
    bool ok = true;
    for (const ggml_tensor * n : nodes) {
        ggml_cuda_expert_cache * c = ggml_cuda_expert_cache_get(ctx, n->src[0]);
        ok = ok && c != nullptr;
        caches.push_back(c);
    }
    if (!ok) {
        return nullptr;
    }
    ggml_cuda_expert_cache * lead = caches[0];
    for (auto * c : caches) {
        if (c->file != nullptr && lead->host_miss == nullptr) {
            lead->host_miss = ggml_cuda_expert_miss_list_alloc();
        }
        c->lead = lead;
    }
    lead->n_group = (int) caches.size();
    return lead;
}

#include "runtime_expert_pool.inc"

// decode-sized batch: step the group of node i and point its nodes at the cached experts; false = nothing done
static bool ggml_cuda_expert_group_step(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_expert_group_patch & patch) {
    ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_expert_cacheable(node)) {
        return false;
    }
    const int64_t min_tokens = ggml_cuda_host_stage_min_tokens();
    if (!ggml_cuda_tensor_is_disk(node->src[0]) && (min_tokens <= 0 || !ggml_cuda_expert_gather_enabled())) {
        return false;
    }
    ggml_tensor * ids    = node->src[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_in   = ids->ne[0] * ids->ne[1];
    if ((min_tokens > 0 && ggml_cuda_host_stage_tokens(node) >= min_tokens) || n_in > GGML_CUDA_EXPERT_CACHE_MAX_IN) {
        return false;
    }
    std::vector<ggml_tensor *>            nodes;
    std::vector<ggml_cuda_expert_cache *> caches;
    ggml_cuda_expert_cache * lead = ggml_cuda_expert_group_get(ctx, cgraph, i, nodes, caches);
    if (lead == nullptr || n_in >= lead->in_use() || (lead->pooled && 2 * n_in > lead->in_use())) {
        return false;
    }
    const int n_slots = lead->in_use();
    const size_t step_lds = ((size_t) lead->n_exp + 3 * (size_t) lead->state_slots() + GGML_CUDA_EXPERT_CACHE_MAX_IN) * sizeof(int32_t);
    if (step_lds > 48 * 1024) {
        return false;
    }
#if defined(GGML_USE_HIP)
    ggml_cuda_lmoe_legacy_step(ctx, lead);
#endif
    ggml_cuda_expert_trace(ctx, node->src[0], ids);
    const int64_t t0 = ggml_cuda_expert_cache_stats_begin(ctx);
    bool feed = false;
#if defined(GGML_USE_HIP)
    if (ggml_cuda_expert_feed_enabled() && std::any_of(caches.begin(), caches.end(), [](const auto * c) { return c->file != nullptr; })) {
        if (!lead->feed_job) {
            auto job = std::make_shared<ggml_cuda_feed_job>();
            for (const auto * c : caches) {
                if (c->file != nullptr) {
                    const int t = job->n_ten++;
                    job->file[t]   = c->file;
                    job->off[t]    = c->file_off;
                    job->ebytes[t] = c->ebytes;
                    job->at[t]     = job->bytes;
                    job->bytes    += GGML_PAD(c->ebytes, 4096);
                    job->stage     = c->stage;
                }
            }
            lead->feed_job = std::move(job);
        }
        // every routed expert may be missed, and a cold drive has to deliver them within the limit of the fill kernel
        feed = (size_t) n_in * lead->feed_job->bytes <= std::min(ggml_cuda_disk_stages[ctx.device].size, (size_t) 512 << 20) &&
               std::all_of(caches.begin(), caches.end(), [&](const auto * c) { return c->stride == lead->stride && c->pad == lead->pad; });
    }
    if (feed) {
        ggml_cuda_expert_feed * f = ggml_cuda_expert_feed_get(ctx);
        ggml_cuda_expert_cache_step_kernel<<<1, 256, step_lds, ctx.stream()>>>(
            lead->meta, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_in, lead->n_exp, lead->slots, n_slots,
            f->list, f->box, f->counter, (uint64_t) lead->feed_job.get());
    } else
#endif
    if (lead->pooled) {
        ggml_cuda_expert_pool_step(ctx, lead, ids);
    } else
    ggml_cuda_expert_cache_step_kernel<<<1, 256, step_lds, ctx.stream()>>>(
        lead->meta, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_in, lead->n_exp, lead->slots, n_slots, lead->host_miss);
    CUDA_CHECK(cudaGetLastError());

    // host-memory tensors in one launch, then the disk tensors one after another through the device's staging buffer
    const char * src[GGML_CUDA_EXPERT_GROUP_MAX] = {};
    char *       dst[GGML_CUDA_EXPERT_GROUP_MAX] = {};
    size_t       eb[GGML_CUDA_EXPERT_GROUP_MAX]  = {};
    int          n_ram      = 0;
    size_t       miss_bytes = 0;
    bool         any_disk   = false;
    for (size_t k = 0; k < nodes.size(); k++) {
        miss_bytes += caches[k]->ebytes;
        if (caches[k]->file != nullptr) {
            any_disk = true;
            continue;
        }
        src[n_ram] = (const char *) nodes[k]->src[0]->data;
        dst[n_ram] = caches[k]->w;
        eb[n_ram]  = caches[k]->ebytes;
        n_ram++;
    }
    if (n_ram > 0) {
        ggml_cuda_expert_cache_fill_group_kernel<<<dim3((unsigned) (n_in * n_ram), 32), 256, 0, ctx.stream()>>>(
            lead->meta, lead->n_exp, lead->state_slots(), lead->arena ? lead->stride : 0, lead->pad, n_ram, src[0], dst[0], eb[0], src[1], dst[1], eb[1],
            src[2], dst[2], eb[2], src[3], dst[3], eb[3]);
        CUDA_CHECK(cudaGetLastError());
    }
#if defined(GGML_USE_HIP)
    if (feed) {
        const ggml_cuda_expert_feed * f = ctx.expert_feed;
        const ggml_cuda_feed_job &    j = *lead->feed_job;
        char * w[GGML_CUDA_FEED_TENSORS] = {};
        int    t = 0;
        for (const auto * c : caches) {
            if (c->file != nullptr) {
                w[t++] = c->w;
            }
        }
        ggml_cuda_expert_cache_fill_feed_kernel<<<dim3((unsigned) (n_in * j.n_ten), GGML_CUDA_FEED_PIECES), 256, 0, ctx.stream()>>>(
            lead->meta, lead->n_exp, lead->slots, lead->stride, lead->pad, f->ready, f->box, f->timeout, j.stage, j.bytes, j.n_ten,
            w[0], j.ebytes[0], j.at[0], w[1], j.ebytes[1], j.at[1], w[2], j.ebytes[2], j.at[2], w[3], j.ebytes[3], j.at[3]);
        CUDA_CHECK(cudaGetLastError());
    } else
#endif
    if (any_disk) {
        for (size_t k = 0; k < nodes.size(); k++) {
            ggml_cuda_expert_cache * c = caches[k];
            if (c->file == nullptr) {
                continue;
            }
            CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), ggml_cuda_disk_read_misses_cb, c));
            ggml_cuda_expert_cache_fill_kernel<<<dim3((unsigned) n_in, 32), 256, 0, ctx.stream()>>>(
                lead->meta, c->stage, c->w, c->ebytes, c->stride, c->pad, c->n_exp, c->slots, 1);
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_disk_verify(ctx, c, nodes[k]->src[0]->name, 0);
        }
    }
    ggml_cuda_expert_cache_stats(ctx, lead, n_in, miss_bytes, t0);

    // one ids tensor for the whole group: the gate+up+GLU fusion asks for the same src[2]
    patch.copies.push_back(*ids);
    ggml_tensor * ids_c = &patch.copies.back();
    ids_c->data      = lead->hdr() + 4 + 2 * GGML_CUDA_EXPERT_CACHE_MAX_IN;
    ids_c->nb[0]     = sizeof(int32_t);
    ids_c->nb[1]     = sizeof(int32_t) * n_used;
    ids_c->nb[2]     = ids_c->nb[1] * ids->ne[1];
    ids_c->nb[3]     = ids_c->nb[2];
    ids_c->view_src  = nullptr;
    ids_c->view_offs = 0;
    for (size_t k = 0; k < nodes.size(); k++) {
        ggml_tensor * n = nodes[k];
        patch.copies.push_back(*n->src[0]);
        ggml_tensor * w = &patch.copies.back();
        w->buffer = caches[k]->buf;
        w->data   = caches[k]->w;
        w->ne[2]  = n_slots;
        w->nb[2]  = caches[k]->stride;
        w->nb[3]  = w->nb[2] * n_slots;
        patch.entries.push_back({ n, n->src[0], ids });
        n->src[0] = w;
        n->src[2] = ids_c;
    }
    return true;
}

static bool ggml_cuda_expert_select_batch(int device, int64_t n_tok);
static bool ggml_cuda_prefetch_pending(int device);
static const char * ggml_cuda_node_hash_prefix();

#if defined(GGML_USE_HIP)
static bool ggml_cuda_lmoe_prompt_whole(ggml_backend_cuda_context & ctx, const ggml_lmoe_call & c, ggml_cgraph * cgraph, int i, int i_down);

// R185: MUL_MAT_ID(up) -> SCALE -> TANH -> SCALE -> RELU -> SQR -> MUL_MAT_ID(down) -> MUL(router weights) -> n VIEWs ->
// n-1 ADDs (NemoChonk, build_moe_ffn) in the four launches of latent-moe.cu. Experts behind a cache: the ones it does not hold are
// computed on the CPU (runtime_expert_cpu.inc). R195: the same for a short prompt batch (runtime_expert_prompt.inc). Returns the number of nodes after i it computed too, 0 = none, not even i.
// GGML_CUDA_LATENT_MOE=0: off.
static int ggml_cuda_try_latent_moe(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = ggml_cuda_expert_cpu_env("GGML_CUDA_LATENT_MOE", 1) != 0;
    ggml_tensor * up = cgraph->nodes[i];
    if (!enabled || up->op != GGML_OP_MUL_MAT_ID || up->src[0]->type != GGML_TYPE_MXFP4 ||
            ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_RDNA3) {
        return 0;
    }
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const bool prompt = n_used * n_tok > GGML_LMOE_MAX_IN || ggml_cuda_expert_arenas[ctx.device].shorts;
    bool       whole  = false;  // R242: not from the caches
    if (prompt) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
        if (ggml_cuda_lmoe_prompt_mode() == 0 || cap != cudaStreamCaptureStatusNone || !ggml_cuda_expert_select_batch(ctx.device, ggml_cuda_host_stage_tokens(up))) {
            return 0;
        }
        // copies ahead of the graph: the ubatch before has already sent the experts of this layer
        whole = ggml_cuda_prefetch_pending(ctx.device);
    }
    if (n_used < 2 || n_used > 32 || ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != GGML_LMOE_N_IN || x->ne[1] != 1 || x->ne[2] != n_tok || x->ne[3] != 1 ||
            up->src[0]->ne[0] != GGML_LMOE_N_IN || up->src[0]->ne[1] != GGML_LMOE_N_FF || up->src[0]->nb[1] != GGML_LMOE_ROW_UP) {
        return 0;
    }
    const int count = (int) (8 + n_used + (n_used - 1));
    if (i + count > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    const auto unary = [&](int k, ggml_unary_op op) { return n[k]->op == GGML_OP_UNARY && ggml_get_unary_op(n[k]) == op; };
    if (n[1]->op != GGML_OP_SCALE || !unary(2, GGML_UNARY_OP_TANH) || n[3]->op != GGML_OP_SCALE || !unary(4, GGML_UNARY_OP_RELU) ||
            n[5]->op != GGML_OP_SQR || n[6]->op != GGML_OP_MUL_MAT_ID || n[7]->op != GGML_OP_MUL) {
        return 0;
    }
    for (int k = 1; k < 6; k++) {
        if (n[k]->src[0] != n[k - 1] || n[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    ggml_tensor *       down = n[6];
    const ggml_tensor * mul  = n[7];
    const ggml_tensor * w    = mul->src[1];
    if (down->src[1] != n[5] || down->src[2] != ids || down->src[0]->type != GGML_TYPE_MXFP4 || down->src[0]->ne[0] != GGML_LMOE_N_FF ||
            down->src[0]->ne[1] != GGML_LMOE_N_IN || down->src[0]->nb[1] != GGML_LMOE_ROW_DOWN || mul->src[0] != down || w->type != GGML_TYPE_F32 ||
            w->ne[0] != 1 || w->ne[1] != n_used || w->ne[2] != n_tok || w->ne[3] != 1) {
        return 0;
    }
    if (ggml_get_op_params_f32(n[1], 1) != 0.0f || ggml_get_op_params_f32(n[3], 1) != 0.0f) {
        return 0;  // a bias
    }
    // the views by rank, then ((v0 + v1) + v2) + ...
    for (int64_t k = 0; k < n_used; k++) {
        const ggml_tensor * v = n[8 + k];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul || v->ne[0] != GGML_LMOE_N_IN || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1 ||
                v->nb[1] != mul->nb[2] || v->view_offs != mul->view_offs + (size_t) k * mul->nb[1]) {
            return 0;
        }
    }
    for (int64_t k = 0; k + 1 < n_used; k++) {
        const ggml_tensor * a = n[8 + n_used + k];
        if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || a->src[0] != (k == 0 ? n[8] : n[8 + n_used + k - 1]) || a->src[1] != n[9 + k]) {
            return 0;
        }
    }
    ggml_op ops[8 + 2 * 32];
    for (int k = 0; k < count; k++) {
        ops[k] = n[k]->op;
    }
    const int out_idx = i + count - 1;
    ggml_tensor * out = cgraph->nodes[out_idx];
    // the first node that reads the sum, out_idx = it is not to be launched later than here
    const auto reader = [&] {
        for (int j = out_idx + 1; j < cgraph->n_nodes && ggml_cuda_node_hash_prefix() == nullptr; j++) {
            for (const ggml_tensor * s : cgraph->nodes[j]->src) {
                if (s != nullptr && (s == out || s->view_src == out)) {
                    return j;
                }
            }
        }
        return out_idx;
    };
    // R244: experts in front of the mixer of a prompt: the model names their scratch, the activations (in the place of the output of up)
    // and the weighted output of down, as sources of the norm behind the sum, which does not read them. So both stay until the sum is launched
    ggml_tensor * act = n[5];
    int sum_at = -1;
    if (prompt) {
        const int r = reader();
        for (int j = r; r > out_idx && j < std::min(cgraph->n_nodes, r + 4) && sum_at < 0; j++) {
            const ggml_tensor * m = cgraph->nodes[j];
            if (m->op == GGML_OP_MUL && m->src[2] == act && m->src[3] == mul) {
                sum_at = r;
            }
        }
        if (sum_at >= 0 && (ggml_node_get_use_count(cgraph, i + 5) != 2 || ggml_node_get_use_count(cgraph, i + 7) != n_used + 1)) {
            return 0;  // somebody else reads them
        }
    }
    const int outputs[3] = { out_idx, i + 5, i + 7 };
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, outputs, sum_at >= 0 ? 3 : 1)) {
        return 0;
    }

    ggml_lmoe_call c;
    c.x          = (const char *) x->data;
    c.x_stride   = x->nb[2];
    c.ids        = (const char *) ids->data;
    c.ids_nb0    = ids->nb[0];
    c.ids_nb1    = ids->nb[1];
    c.w          = (const char *) w->data;
    c.w_nb0      = w->nb[1];
    c.w_nb1      = w->nb[2];
    c.n_used     = (int) n_used;
    c.n_tok      = (int) n_tok;
    c.inv_limit  = ggml_get_op_params_f32(n[1], 0);
    c.limit      = ggml_get_op_params_f32(n[3], 0);
    c.dst        = (char *) out->data;
    c.dst_stride = out->nb[1];

    ggml_lmoe_weights lw;
    ggml_cuda_expert_cache * lead = nullptr;
    const auto in_vram = [&](const ggml_tensor * t) {
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        return buf != nullptr && buf->buft == ggml_backend_cuda_buffer_type(ctx.device);
    };
    if (ggml_cuda_in_compute_buffer(up->src[0]) || ggml_cuda_in_compute_buffer(down->src[0])) {
        return 0;
    }
    if (in_vram(up->src[0]) && in_vram(down->src[0])) {
        if (prompt) {
            return 0;
        }
        lw.up          = (const char *) up->src[0]->data;
        lw.down        = (const char *) down->src[0]->data;
        lw.stride_up   = up->src[0]->nb[2];
        lw.stride_down = down->src[0]->nb[2];
    } else {
        if (!ggml_cuda_expert_cpu_enabled() || !ggml_cuda_expert_cacheable(up) || !ggml_cuda_expert_cacheable(down)) {
            return 0;
        }
        std::vector<ggml_tensor *>            nodes;
        std::vector<ggml_cuda_expert_cache *> caches;
        lead = ggml_cuda_expert_group_get(ctx, cgraph, i, nodes, caches);
        if (lead == nullptr || caches.size() != 2 || nodes[0] != up || nodes[1] != down || caches[0] != lead) {
            if (!prompt) {
                return 0;
            }
            whole = true;
        }
        if (prompt && !whole) {
            const ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[ctx.device];
            const int n = lead->in_use();
            whole = n - (lead->arena != nullptr ? std::min(arena.hole1, n) - std::min(arena.hole0, n) : 0) < 16;
        }
        if (whole) {
            return ggml_cuda_lmoe_prompt_whole(ctx, c, cgraph, i, i + 6) ? count - 1 : 0;
        }
        if (!lead->lmoe_job) {
            if (lead->slots > ggml_cuda_lmoe_job::FILLED) {
                return 0;
            }
            auto job = std::make_shared<ggml_cuda_lmoe_job>(lead->n_exp, ctx.stream());
            job->up   = caches[0];
            job->down = caches[1];
            // R203: not in the hole, where the tensors of this prompt are. Its rows get their zeros when they come back (ggml_cuda_expert_arena_sync)
            const int hole0 = lead->arena != nullptr ? std::min(ggml_cuda_expert_arenas[ctx.device].hole0, lead->in_use()) : 0;
            const int hole1 = lead->arena != nullptr ? std::min(ggml_cuda_expert_arenas[ctx.device].hole1, lead->in_use()) : 0;
            for (int k = 0; k < 2; k++) {
                for (const auto & [s0, s1] : { std::pair<int, int>(0, hole0), std::pair<int, int>(hole1, lead->in_use()) }) {
                    if (s1 > s0) {
                        ggml_lmoe_zero_pad(caches[k]->w, caches[k]->stride, caches[k]->pad, s0, s1, ctx.stream());
                    }
                }
                job->pinned[k] = caches[k]->file == nullptr;
                job->src[k]    = (const uint8_t *) caches[k]->key;
                if (!job->pinned[k]) {
                    const char * view = ggml_cuda_disk_view(caches[k]->file);
                    if (view == nullptr) {
                        return 0;
                    }
                    job->src[k] = (const uint8_t *) view + caches[k]->file_off;
                }
            }
            lead->lmoe_job = std::move(job);
        }
        lead->lmoe_job->ctx = &ctx;
        lw.up          = caches[0]->w;
        lw.down        = caches[1]->w;
        lw.stride_up   = caches[0]->stride;
        lw.stride_down = caches[1]->stride;
        lw.meta        = lead->meta;
        lw.want        = lead->lmoe_job->want_dev();
        lw.filled      = lead->lmoe_job->filled_dev;
        static const bool admit = ggml_cuda_expert_cpu_env("GGML_CUDA_EXPERT_CPU_ADMIT", 1) != 0;
        lw.last        = admit ? lead->lmoe_job->last_dev : nullptr;
        lw.n_exp       = lead->n_exp;
        lw.cap         = lead->slots;
        lw.slots       = lead->in_use();
        lw.job         = (uint64_t) (uintptr_t) lead->lmoe_job.get();
    }
    if (prompt) {
        // the output of up, which nobody reads, is the scratch; the one of down holds the results until they are summed (R244: those
        // that are kept)
        const ggml_tensor * hid = sum_at >= 0 ? act : up;
        const ggml_tensor * res = sum_at >= 0 ? mul : down;
        const auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
            return (const char *) a->data + ggml_nbytes(a) <= (const char *) b->data || (const char *) b->data + ggml_nbytes(b) <= (const char *) a->data;
        };
        const ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[ctx.device];
        const int hole0 = lead->arena != nullptr ? std::min(arena.hole0, lw.slots) : 0;
        const int hole1 = lead->arena != nullptr ? std::min(arena.hole1, lw.slots) : 0;
        if (!in_vram(hid) || !in_vram(res) || !ggml_is_contiguous(hid) || !ggml_is_contiguous(res) || !apart(hid, res) || !apart(res, out)) {
            return 0;
        }
        ggml_cuda_lmoe_prompt_run(ctx, lw, c, lead->lmoe_job, hole0, hole1, (ggml_lmoe_block *) hid->data, (float *) res->data, sum_at);
        ggml_cuda_fusion_trace(sum_at >= 0 ? "LATENT_MOE_PROMPT_EARLY" : "LATENT_MOE_PROMPT");
        return count - 1;
    }
    if (!ggml_lmoe_call_ok(lw, c)) {
        return 0;
    }
    int64_t t0 = 0;
    if (lead != nullptr) {
        ggml_cuda_expert_trace(ctx, up->src[0], ids);
        t0 = ggml_cuda_expert_cache_stats_begin(ctx);
    }
    // R240: the sum waits for the CPU, so it is launched right before the first node that reads it (ggml_cuda_lmoe_sum)
    sum_at = reader();
    ggml_cuda_lmoe_sum(ctx, INT_MAX);
    ggml_cuda_lmoe * f = ggml_cuda_lmoe_get(ctx);
    ggml_lmoe_launch(f->s, lw, c, ctx.stream());
    f->sum        = c;
    f->sum_cached = lw.meta != nullptr;
    f->sum_at     = sum_at;
    ggml_cuda_lmoe_sum(ctx, out_idx);
    if (lead != nullptr) {
        ggml_cuda_expert_cache_stats(ctx, lead, n_used * n_tok, 2 * GGML_LMOE_EXPERT, t0);
    }
    ggml_cuda_fusion_trace("LATENT_MOE");
    return count - 1;
}
#endif

static bool ggml_cuda_host_stage_gather_experts(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_cuda_host_stage & st) {
    const bool enabled = ggml_cuda_expert_gather_enabled();
    if (node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    ggml_tensor * src0 = node->src[0];
    ggml_tensor * ids  = node->src[2];
    const bool    disk = ggml_cuda_tensor_is_disk(src0);
    if ((!enabled && !disk) || !(disk || ggml_cuda_tensor_is_host_direct(src0)) || ids == nullptr ||
            ids->type != GGML_TYPE_I32 || ggml_cuda_tensor_is_host_direct(ids) || ggml_cuda_tensor_is_disk(ids) ||
            !ggml_is_contiguous(src0) || src0->ne[3] != 1 || src0->view_src != nullptr) {
        return false;
    }
    if (src0->nb[2] % 16 == 0 && ((uintptr_t) src0->data) % 16 == 0 && ids->ne[2] == 1 &&
            ggml_cuda_host_stage_cache_experts(ctx, node, st)) {
        return true;
    }
    if (disk) {
        return false;  // no cache: the caller reads the whole tensor
    }

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_slots  = n_used * n_tokens;
    const size_t  ebytes   = src0->nb[2];
    // copying more than half of the experts is no longer cheaper than reading them where they are
    if (n_slots * 2 > src0->ne[2] || ebytes % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }

    const size_t row_pad    = ggml_cuda_host_stage_row_pad(src0);
    const size_t data_bytes = GGML_PAD((size_t) n_slots * ebytes + row_pad, 256);
    st.buf.pool = &ctx.pool();
    char * base = st.buf.alloc(data_bytes + (size_t) n_slots * sizeof(int32_t));
    int32_t * ids_out = (int32_t *) (base + data_bytes);
    if (row_pad > 0) {
        CUDA_CHECK(cudaMemsetAsync(base + (size_t) n_slots * ebytes, 0, row_pad, ctx.stream()));
    }

    const dim3 grid((unsigned) n_slots, 32);
    ggml_cuda_expert_gather_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const char *) src0->data, base, (const char *) ids->data, ids_out, ebytes, (int) n_used, ids->nb[0], ids->nb[1]);
    CUDA_CHECK(cudaGetLastError());

    st.copy[0]        = *src0;
    st.copy[0].data   = base;
    st.copy[0].ne[2]  = n_slots;
    st.copy[0].nb[3]  = st.copy[0].nb[2] * n_slots;
    st.orig[0]        = src0;
    node->src[0]      = &st.copy[0];

    st.copy[2]        = *ids;
    st.copy[2].data   = ids_out;
    st.copy[2].nb[0]  = sizeof(int32_t);
    st.copy[2].nb[1]  = sizeof(int32_t) * n_used;
    st.copy[2].nb[2]  = st.copy[2].nb[1] * n_tokens;
    st.copy[2].nb[3]  = st.copy[2].nb[2];
    st.copy[2].view_src = nullptr;
    st.copy[2].view_offs = 0;
    st.orig[2]        = ids;
    node->src[2]      = &st.copy[2];

    st.node   = node;
    st.active = true;
    return true;
}

// R173: warm the decode cache of a large-batch expert node from its VRAM copy (GGML_CUDA_EXPERT_CACHE_WARM=0: off)
static void ggml_cuda_host_stage_warm(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_cuda_host_stage & st) {
    static const bool warm = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_CACHE_WARM");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_tensor * src0 = st.orig[0];
    ggml_tensor * ids  = node->src[2];
    if (ggml_cuda_expert_arenas[ctx.device].shorts) {
        return;  // R242: the refill does not know the rows the caches may not use
    }
    if (warm && node->op == GGML_OP_MUL_MAT_ID && src0 != nullptr && ids != nullptr && ids->type == GGML_TYPE_I32 &&
            ids->ne[2] == 1 && src0->view_src == nullptr && ggml_is_contiguous(src0) && src0->ne[3] == 1 &&
            src0->ne[2] <= 1024 && src0->nb[2] % 16 == 0 && ((uintptr_t) src0->data) % 16 == 0 &&
            !ggml_cuda_tensor_is_host_direct(ids) && !ggml_cuda_tensor_is_disk(ids)) {
        ggml_cuda_expert_cache * c = ggml_cuda_expert_cache_get(ctx, src0);
        if (c != nullptr && c->pooled && c->in_use() > 0) {
            ggml_cuda_expert_pool_warm(ctx, c, ids, (const char *) st.copy[0].data);
        } else if (c != nullptr && c->in_use() > 0) {
            // the caches of a group are refilled one after another from the same ids, so each refill of the shared
            // state gives the same slots
            ggml_cuda_expert_cache_refill_kernel<<<1, 256, 0, ctx.stream()>>>(
                c->state(), (const char *) ids->data, ids->nb[0], ids->nb[1], (int) ids->ne[0], (int) ids->ne[1], c->n_exp, c->slots, c->in_use());
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_expert_cache_copy_all_kernel<<<dim3((unsigned) c->in_use(), 16), 256, 0, ctx.stream()>>>(
                c->state(), (const char *) st.copy[0].data, c->w, c->ebytes, c->stride, c->pad, c->n_exp);
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_disk_verify(ctx, c, src0->name, 1);
        }
    }
}

// R173: prefetch of the expert tensors of large batches. P2b copied a host/disk expert tensor and only then ran
// the node, so on a plan with most experts outside VRAM the prompt paid copy + compute in sequence. Here the copies
// of the next such nodes of the graph run on a second stream into a VRAM ring while the current node computes; disk
// reads (host functions) move to that stream too. GGML_CUDA_EXPERT_PREFETCH=0: off.
// R173 section 3s: GGML_CUDA_EXPERT_PREFETCH_DEPTH=N slots (default 3, as Vulkan's D159 ring; 2..8), N-1 copies
// ahead. With two slots only the next tensor is in flight, so the link can idle through the attention and GDN work
// between one layer's down and the next layer's gate. On the one-card Q4 plan the third slot reads the 64K prompt 3%
// faster (1655 -> 1704 t/s); a fourth and a sixth add nothing.
constexpr int GGML_CUDA_EXPERT_PREFETCH_MAX = 8;
// R177: a disk tensor is read into the staging buffer in quarters on a stream of its own, so that reading a quarter
// overlaps the PCIe copy of the one before; before, the whole read and then the whole copy ran in sequence.
// GGML_CUDA_DISK_PIPELINE=0: off.
constexpr int    GGML_CUDA_DISK_PIPE_SLOTS = 4;
constexpr size_t GGML_CUDA_DISK_PIPE_MIN   = (size_t) 64 << 20;  // smaller tensors are read in one piece

static bool ggml_cuda_disk_pipeline_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_DISK_PIPELINE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

struct ggml_cuda_expert_prefetch {
    bool         failed    = false;
    cudaStream_t stream    = nullptr;
    cudaStream_t rstream   = nullptr;  // disk reads
    cudaEvent_t  filled[GGML_CUDA_DISK_PIPE_SLOTS]     = {};
    cudaEvent_t  copied[GGML_CUDA_DISK_PIPE_SLOTS]     = {};
    bool         copied_rec[GGML_CUDA_DISK_PIPE_SLOTS] = {};
    bool         used      = false;    // there has been a ring
    int          n_slots   = 0;
    int          depth     = 0;        // slots asked for
    char *       slot[GGML_CUDA_EXPERT_PREFETCH_MAX]      = {};
    size_t       size      = 0;
    cudaEvent_t  ready[GGML_CUDA_EXPERT_PREFETCH_MAX]     = {};
    cudaEvent_t  freed[GGML_CUDA_EXPERT_PREFETCH_MAX]     = {};
    bool         freed_rec[GGML_CUDA_EXPERT_PREFETCH_MAX] = {};
    // copies enqueued ahead of their nodes, in graph order: src0->data and slot
    const void * pending_key[GGML_CUDA_EXPERT_PREFETCH_MAX]  = {};
    int          pending_slot[GGML_CUDA_EXPERT_PREFETCH_MAX] = {};
    bool         pending_sel[GGML_CUDA_EXPERT_PREFETCH_MAX]  = {};  // R179: only the experts of the layer's selection
    int          n_pending = 0;
    int          n_held    = 0;  // R196: slots of nodes that are staged and not launched yet, and the ones below
    // R247: slots that later nodes of the graph read again (ggml_mul_mat_id_set_part)
    const void * kept_key[GGML_CUDA_EXPERT_PREFETCH_MAX]  = {};
    int          kept_slot[GGML_CUDA_EXPERT_PREFETCH_MAX] = {};
    int          n_kept    = 0;
    int          next_slot = 0;  // round robin: a slot comes back after the N-1 copies that follow it
};

// R196: three slots hold one layer, and they come free only when its experts run, at the end of the layer. So a layer in which
// the copies take a little longer than the rest always waited, and the slack of the longer layers was lost. That matters where
// the two are close, in ubatches above 4096 tokens; below, the link is the limit anyway. Next to an expert arena a slot more
// costs no VRAM, only cached experts, which the prompt itself (ggml_cuda_expert_resident_plan) and the decode after it use.
static int ggml_cuda_expert_prefetch_depth(int device, int64_t n_tok) {
    static const int depth = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_PREFETCH_DEPTH");
        return v ? std::max(2, std::min(GGML_CUDA_EXPERT_PREFETCH_MAX, atoi(v))) : 0;
    }();
    return depth != 0 ? depth : n_tok > 4096 && ggml_cuda_expert_arenas[device].base != nullptr ? 4 : 3;
}

static ggml_cuda_expert_prefetch ggml_cuda_expert_prefetches[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_expert_prefetch_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_PREFETCH");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_prefetch_pending(int device) {
    return ggml_cuda_expert_prefetches[device].n_pending > 0;
}

static bool ggml_cuda_prefetch_candidate(const ggml_tensor * node, int64_t min_tokens) {
    if (node->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_host_stage_whole(node, min_tokens)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    if (src0 == nullptr || src0->view_src != nullptr || !ggml_is_contiguous(src0) ||
            !(ggml_cuda_tensor_is_host_direct(src0) || ggml_cuda_tensor_is_disk(src0))) {
        return false;
    }
    for (int j = 1; j < GGML_MAX_SRC; j++) {
        if (node->src[j] && (ggml_cuda_tensor_is_host_direct(node->src[j]) || ggml_cuda_tensor_is_disk(node->src[j]))) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_expert_arena_sync(ggml_backend_cuda_context & ctx);

static void ggml_cuda_prefetch_free_slot(ggml_cuda_expert_prefetch & pf, int device, int s) {
    if (pf.slot[s] && !ggml_cuda_expert_arena_give_back(device, pf.slot[s])) {
        CUDA_CHECK(cudaFree(pf.slot[s]));
    }
    pf.slot[s] = nullptr;
}

// stream, events and a ring of 2..N slots of at least `bytes`; false when the device cannot have two
static bool ggml_cuda_prefetch_prepare(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf, size_t bytes, int64_t n_tok) {
    if (pf.failed) {
        return false;
    }
    const int depth = std::max(ggml_cuda_expert_prefetch_depth(ctx.device, n_tok), pf.size > 0 ? pf.depth : 0);
    if (pf.stream == nullptr) {
        pf.stream = ggml_cuda_stream_apart({ ctx.stream() });
        for (int s = 0; s < GGML_CUDA_EXPERT_PREFETCH_MAX; s++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&pf.ready[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&pf.freed[s], cudaEventDisableTiming));
        }
    }
    if (pf.size >= bytes && pf.depth >= depth) {
        return true;
    }
    bytes = std::max(bytes, pf.size);
    GGML_ASSERT(pf.n_kept == 0);
    // grow: nothing may still use the old slots
    CUDA_CHECK(cudaStreamSynchronize(pf.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (int s = 0; s < GGML_CUDA_EXPERT_PREFETCH_MAX; s++) {
        ggml_cuda_prefetch_free_slot(pf, ctx.device, s);
        pf.freed_rec[s] = false;
    }
    pf.size      = 0;
    pf.n_slots   = 0;
    pf.n_pending = 0;
    pf.next_slot = 0;
    const size_t sz = GGML_PAD(bytes, 1 << 20);
    // two slots are needed; slots beyond two only deepen the prefetch, so a card short of VRAM keeps fewer
    // R177: next to an expert arena the ring lives in it, and only there: VRAM outside is not planned for
    const bool arena = ggml_cuda_expert_arenas[ctx.device].base != nullptr;
    int n = 0;
    while (n < depth) {
        if (arena) {
            pf.slot[n] = ggml_cuda_expert_arena_lend(ctx.device, sz, false);
        } else if (cudaMalloc((void **) &pf.slot[n], sz) != cudaSuccess) {
            pf.slot[n] = nullptr;
        }
        if (pf.slot[n] == nullptr) {
            break;
        }
        n++;
    }
    (void) cudaGetLastError();
    if (arena) {
        ggml_cuda_expert_arena_sync(ctx);  // the caches lose the rows under the ring
    }
    if (n < 2) {
        for (int s = 0; s < n; s++) {
            ggml_cuda_prefetch_free_slot(pf, ctx.device, s);
        }
        pf.failed = true;
        GGML_LOG_WARN("%s: device %d: no VRAM for the expert prefetch ring (2 x %.1f MiB), copies stay synchronous\n",
                __func__, ctx.device, sz / 1024.0 / 1024.0);
        return false;
    }
    pf.n_slots = n;
    pf.depth   = depth;
    pf.size    = sz;
    if (!pf.used) {
        GGML_LOG_INFO("%s: device %d: expert prefetch ring %d x %.1f MiB%s\n", __func__, ctx.device, n, sz / 1024.0 / 1024.0,
                n < depth ? " (fewer slots than wanted: no VRAM)" : "");
    }
    pf.used = true;
    return true;
}

static int ggml_cuda_prefetch_take_slot(ggml_cuda_expert_prefetch & pf) {
    for (int k = 0; k < pf.n_slots; k++) {
        const int s = pf.next_slot;
        pf.next_slot = (s + 1) % pf.n_slots;
        if (std::find(pf.kept_slot, pf.kept_slot + pf.n_kept, s) == pf.kept_slot + pf.n_kept) {
            return s;
        }
    }
    GGML_ABORT("ggml_cuda: all %d slots of the expert ring are kept for the next part of the batch", pf.n_slots);
}

static void ggml_cuda_prefetch_disk_streams(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf) {
    if (pf.rstream == nullptr) {
        pf.rstream = ggml_cuda_stream_apart({ ctx.stream(), pf.stream });
        for (int k = 0; k < GGML_CUDA_DISK_PIPE_SLOTS; k++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&pf.filled[k], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&pf.copied[k], cudaEventDisableTiming));
        }
    }
}

// the tensor from its file through the staging buffer to dst, read and copy overlapping
static void ggml_cuda_prefetch_disk_pipeline(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf, ggml_cuda_disk_source * ds, char * stage, char * dst) {
    ggml_cuda_prefetch_disk_streams(ctx, pf);
#if defined(GGML_USE_HIP)
    // R240
    const char * view = ggml_cuda_disk_view(ds->file);
    if (ggml_cuda_ring * ring = view != nullptr && ds->size % 16 == 0 ? ggml_cuda_ring_get(ctx.device) : nullptr) {
        ggml_cuda_ring_copy(*ring, pf.rstream, pf.stream, view + ds->off, ds->size, dst);
        return;
    }
#endif
    if (ds->pieces.empty()) {
        // twice as many pieces as slots; a piece fits its slot because the staging holds the largest disk tensor
        const size_t slot = (ggml_cuda_disk_stages[ds->device].size / GGML_CUDA_DISK_PIPE_SLOTS) & ~(size_t) 4095;
        const size_t step = std::min(slot, GGML_PAD(ds->size / (2 * GGML_CUDA_DISK_PIPE_SLOTS) + 1, 4096));
        for (size_t o = 0; o < ds->size; o += step) {
            const size_t k = ds->pieces.size() % GGML_CUDA_DISK_PIPE_SLOTS;
            ds->pieces.push_back({ ds, o, std::min(step, ds->size - o), stage + k * slot });
        }
    }
    for (size_t i = 0; i < ds->pieces.size(); i++) {
        ggml_cuda_disk_piece & p = ds->pieces[i];
        const int k = (int) (i % GGML_CUDA_DISK_PIPE_SLOTS);
        if (pf.copied_rec[k]) {
            CUDA_CHECK(cudaStreamWaitEvent(pf.rstream, pf.copied[k], 0));
        }
        CUDA_CHECK(cudaLaunchHostFunc(pf.rstream, ggml_cuda_disk_read_piece_cb, &p));
        CUDA_CHECK(cudaEventRecord(pf.filled[k], pf.rstream));
        CUDA_CHECK(cudaStreamWaitEvent(pf.stream, pf.filled[k], 0));
        CUDA_CHECK(cudaMemcpyAsync(dst + p.off, p.dst, p.n, cudaMemcpyHostToDevice, pf.stream));
        CUDA_CHECK(cudaEventRecord(pf.copied[k], pf.stream));
        pf.copied_rec[k] = true;
    }
}

// R179: a short batch does not need every expert. A turn of 300-2000 new tokens routes to 50-87% of the experts of a
// layer (NemoChonk, 512 each) and part of them is in the expert caches, yet the ring copied every tensor whole, so any
// turn above the decode path cost the same 4 s. For batches up to GGML_CUDA_EXPERT_SELECT tokens (0 = off)
// the layer waits for its routing: the missing experts go into the ring slot over PCIe, the cached ones inside VRAM. The
// slot keeps the layout of the whole tensor, so the node and the warm-up of the caches compute the same as before.
struct ggml_cuda_expert_selection {
    int32_t *            dev      = nullptr;  // routed[n_exp] slot[n_exp] action[n_exp]
    int                  cap      = 0;
    std::vector<int32_t> action;              // per expert: cache slot, or one of the two below
    const ggml_cgraph *  cgraph   = nullptr;  // the layer of the plan
    const ggml_tensor *  ids      = nullptr;
    const int32_t *      state    = nullptr;
    int                  node_idx = -1;       // the last node that used it
    int                  max_slot = -1;
    bool                 use      = false;    // false: too little to save, copy the tensors whole
};
constexpr int32_t GGML_CUDA_EXPERT_FETCH  = -1;
constexpr int32_t GGML_CUDA_EXPERT_ABSENT = -2;

static ggml_cuda_expert_selection ggml_cuda_expert_selections[GGML_CUDA_MAX_DEVICES];

// R196: waiting for the routing pays while it leaves out enough. The other way copies all experts that are not cached ahead of
// the routing, next to the compute part (ggml_cuda_expert_resident_plan).
// R208: that costs the link time of the experts left out, and waiting costs the compute time of the batch, during which the
// link idles. A token of Qwen4 computes for 0.13 ms, 1.6 MiB on an x8 link. What is left out falls with about the root of the
// tokens (300 to 3,500 measured), so every graph that waits tells the size where the two ways are equal: left * sqrt(n / size)
// = 1.6 MiB * size. The rule before, four fifths of the missing experts routed, came true at 3,500 tokens instead of 1,800,
// and a prompt between them took up to a third longer unless its length was a multiple of 256.
struct ggml_cuda_expert_select_stats {
    int64_t n_tok = 0;
    size_t  left  = 0;  // bytes of the experts that were neither cached nor routed
    int64_t wide  = 1800;  // batches from this size on do not wait
};
constexpr double GGML_CUDA_EXPERT_SELECT_BYTES = 1.6 * 1024 * 1024;  // of the link for the compute time of a token
static ggml_cuda_expert_select_stats ggml_cuda_expert_select_stat[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_expert_select_count(int device) {
    ggml_cuda_expert_select_stats & st = ggml_cuda_expert_select_stat[device];
    if (st.n_tok >= 128) {
        const int64_t size = (int64_t) std::pow(st.left / GGML_CUDA_EXPERT_SELECT_BYTES * std::sqrt((double) st.n_tok), 2.0 / 3.0);
        st.wide = (3 * st.wide + size) / 4;
    }
    st.n_tok = 0;
    st.left  = 0;
}

// R209: where the CPU computes the rare experts of a prompt (R195) that way is faster up to 8192 tokens: NemoChonk 4,200 in 2.34 s
// instead of 3.64, 6,000 in 3.23 instead of 3.88, 8,000 the same
static int64_t ggml_cuda_expert_select_tokens(bool cpu) {
    static const int64_t n = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_SELECT");
        return v ? (int64_t) atoll(v) : (int64_t) -1;
    }();
    return n >= 0 ? n : cpu ? 8192 : 4096;
}

static int64_t ggml_cuda_prefetch_wrap_tokens();

// a full ubatch of a longer prompt is left out: its copies run ahead of the routing, next to a compute part that is long.
// The backend does not know the ubatch size: full = a power of two, none larger streamed on this device so far. R209: next to the
// CPU only from 8192 on, below it is slower even for the ubatches of a long prompt; the first prompt of 1,024 tokens took 3.9 s
static bool ggml_cuda_expert_select_batch(int device, int64_t n_tok) {
    static int64_t largest[GGML_CUDA_MAX_DEVICES] = {};
    largest[device] = std::max(largest[device], n_tok);
    const bool cpu  = ggml_cuda_lmoe_used(device);
    // R242: next to the CPU 8192 tokens always count as a full one: the two ways round differently, and a prompt gave other bits
    // behind another prompt
    const bool full = cpu ? n_tok >= 8192 : n_tok >= ggml_cuda_prefetch_wrap_tokens() && (n_tok & (n_tok - 1)) == 0 && n_tok == largest[device];
    return n_tok <= ggml_cuda_expert_select_tokens(cpu) && !full;
}

// R196: and it waits for its routing
static bool ggml_cuda_expert_select_waits(int device, int64_t n_tok) {
    // next to experts computed on the CPU only full batches have such a plan (ggml_cuda_prefetch_graph_begin), so waiting stays right for the others
    return ggml_cuda_expert_select_batch(device, n_tok) &&
           (ggml_cuda_lmoe_used(device) || n_tok < std::max(ggml_cuda_prefetch_wrap_tokens(), ggml_cuda_expert_select_stat[device].wide));
}

static __global__ void ggml_cuda_expert_routed_kernel(const char * __restrict__ ids, const size_t ids_nb0, const size_t ids_nb1,
        const int n_used, const int n_tokens, const int n_exp, const int32_t * __restrict__ map, const int S, int32_t * __restrict__ out) {
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        out[e]         = 0;
        out[n_exp + e] = map != nullptr && map[e] < S ? map[e] : -1;
    }
    __syncthreads();
    const int n_in = n_used * n_tokens;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        const int e = *(const int32_t *) (ids + (size_t) (i / n_used) * ids_nb1 + (size_t) (i % n_used) * ids_nb0);
        if (e >= 0 && e < n_exp) {
            out[e] = 1;
        }
    }
}

// cached experts into the ring slot. An absent expert only gets its first bytes zeroed: the matmul kernels read the last
// row of the expert before it up to the row padding, and bytes of another tensor could be a NaN there.
static __global__ void ggml_cuda_expert_ring_from_cache_kernel(const int32_t * __restrict__ action, const char * __restrict__ w,
        char * __restrict__ dst, const size_t ebytes, const size_t stride, const size_t pad, const int S) {
    const int     e = blockIdx.x;
    const int32_t a = action[e];
    if (a >= 0 && a < S) {
        ggml_cuda_expert_copy(w + (size_t) a * stride, dst + (size_t) e * ebytes, ebytes, 0);
    } else if (a == GGML_CUDA_EXPERT_ABSENT) {
        ggml_cuda_expert_copy(nullptr, dst + (size_t) e * ebytes, 0, pad);
    }
}

// The selection for a node about to be streamed; nullptr = copy whole tensors. Planned at the first streamed tensor of a
// layer: its warm-up changes the shared cache state, while the caches of the other tensors still hold what the old one says.
static ggml_cuda_expert_selection * ggml_cuda_expert_select(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * node) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * ids  = node->src[2];
    const int           n    = (int) src0->ne[2];
    if (!ggml_cuda_expert_select_waits(ctx.device, ggml_cuda_host_stage_tokens(node)) || ids == nullptr || ids->type != GGML_TYPE_I32 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || src0->ne[3] != 1 || n > 1024 || src0->nb[2] % 16 != 0) {
        return nullptr;
    }
    if (ggml_cuda_tensor_is_disk(src0) && (!ggml_cuda_disk_pipeline_enabled() || ggml_nbytes(src0) < GGML_CUDA_DISK_PIPE_MIN)) {
        return nullptr;
    }
    ggml_cuda_expert_selection &   sel   = ggml_cuda_expert_selections[ctx.device];
    const ggml_cuda_expert_cache * c     = ggml_cuda_expert_cache_get(ctx, src0);
    const int32_t *                state = c != nullptr ? c->state() : nullptr;
    const int                      S     = c != nullptr ? c->in_use() : 0;
    if (sel.cgraph != cgraph || sel.ids != ids || sel.state != state || i <= sel.node_idx || (int) sel.action.size() != n) {
        if (sel.cap < n) {
            if (sel.dev != nullptr) {
                CUDA_CHECK(cudaFree(sel.dev));
            }
            CUDA_CHECK(cudaMalloc((void **) &sel.dev, 3 * (size_t) n * sizeof(int32_t)));
            sel.cap = n;
        }
        ggml_cuda_expert_routed_kernel<<<1, 256, 0, ctx.stream()>>>((const char *) ids->data, ids->nb[0], ids->nb[1],
            (int) ids->ne[0], (int) ids->ne[1], n, state, S, sel.dev);
        CUDA_CHECK(cudaGetLastError());
        std::vector<int32_t> got(2 * (size_t) n);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaMemcpy(got.data(), sel.dev, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // the warm-up fills S slots from the ring slot: with fewer routed experts it takes the lowest other ids (R198: the
        // pool only takes routed ones)
        int n_need = c != nullptr && c->pooled ? S : 0;
        for (int e = 0; e < n; e++) {
            n_need += got[e];
        }
        for (int e = 0; e < n && n_need < S; e++) {
            if (got[e] == 0) {
                got[e] = 1;
                n_need++;
            }
        }
        int n_fetch  = 0;
        sel.max_slot = -1;
        sel.action.assign(n, GGML_CUDA_EXPERT_ABSENT);
        for (int e = 0; e < n; e++) {
            if (got[e] != 0) {
                sel.action[e] = got[n + e] >= 0 ? got[n + e] : GGML_CUDA_EXPERT_FETCH;
                sel.max_slot  = std::max(sel.max_slot, sel.action[e]);
                n_fetch      += got[n + e] < 0;
            }
        }
        sel.use    = n_fetch * 10 <= n * 9;
        ggml_cuda_expert_select_stats & st = ggml_cuda_expert_select_stat[ctx.device];
        st.n_tok  = ids->ne[1];
        size_t bytes = 0;  // of an expert, all its tensors
        for (int j = i; j < cgraph->n_nodes; j++) {
            const ggml_tensor * nx = cgraph->nodes[j];
            if (nx->op == GGML_OP_MUL_MAT_ID) {
                if (nx->src[2] != ids) {
                    break;
                }
                bytes += nx->src[0]->nb[2];
            }
        }
        st.left += bytes * (size_t) (std::count(got.begin() + n, got.end(), -1) - n_fetch);
        sel.cgraph = cgraph;
        sel.ids    = ids;
        sel.state  = state;
        if (sel.use) {
            // the stream is idle, so no kernel reads the list of the layer before
            CUDA_CHECK(cudaMemcpy(sel.dev + 2 * (size_t) n, sel.action.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    }
    sel.node_idx = i;
    // the arena may have taken rows back for scratch since the plan was made
    return sel.use && sel.max_slot < S ? &sel : nullptr;
}

// host function: some experts of a tensor from its file into the staging buffer
struct ggml_cuda_disk_experts {
    const ggml_cuda_disk_source *          src = nullptr;
    size_t                                 ebytes = 0;
    std::vector<std::pair<size_t, char *>> parts;  // offset in the tensor, place in the staging buffer
};

static void ggml_cuda_disk_read_experts_cb(void * arg) {
    std::unique_ptr<ggml_cuda_disk_experts> a((ggml_cuda_disk_experts *) arg);
    const int nt = (int) std::min<size_t>(ggml_cuda_disk_threads(), a->parts.size());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) {
        th.emplace_back([&a, t, nt] {
            for (size_t k = t; k < a->parts.size(); k += nt) {
                if (!ggml_cuda_disk_read(a->src->file, a->src->off + a->parts[k].first, a->parts[k].second, a->ebytes)) {
                    GGML_ABORT("ggml_cuda: disk tier: cannot read an expert of '%s'", a->src->file->path.c_str());
                }
            }
            ggml_cuda_disk_fence();
        });
    }
    for (auto & t : th) {
        t.join();
    }
    ggml_cuda_disk_fence();
}

// the missing experts of the selection into ring slot dst; neighbours go in one copy
static void ggml_cuda_prefetch_selected(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf, const ggml_tensor * src0,
        const ggml_cuda_expert_selection & sel, char * dst) {
    const size_t eb = src0->nb[2];
    std::vector<int> fetch;
    for (int e = 0; e < (int) sel.action.size(); e++) {
        if (sel.action[e] == GGML_CUDA_EXPERT_FETCH) {
            fetch.push_back(e);
        }
    }
    // copies fetch[b..e), which lie one after another from src on (whole = false) or at their place in the tensor
    const auto copy_runs = [&](size_t b, size_t e, const char * src, bool whole) {
        for (size_t k = b; k < e;) {
            size_t m = k + 1;
            while (m < e && fetch[m] == fetch[m - 1] + 1) {
                m++;
            }
            CUDA_CHECK(cudaMemcpyAsync(dst + (size_t) fetch[k] * eb, src + (whole ? (size_t) fetch[k] : k - b) * eb, (m - k) * eb,
                                       cudaMemcpyHostToDevice, pf.stream));
            k = m;
        }
    };
    if (!ggml_cuda_tensor_is_disk(src0)) {
        copy_runs(0, fetch.size(), (const char *) src0->data, true);
        return;
    }
    const size_t n = ggml_nbytes(src0);
    ggml_cuda_disk_source * ds = ggml_cuda_disk_source_get(src0->data);
    if (ds == nullptr || ds->size != n) {
        GGML_ABORT("ggml_cuda: disk tier: %s is not a whole registered tensor", src0->name);
    }
    char * stage = ggml_cuda_disk_stage_get(ctx.device);
    ggml_cuda_prefetch_disk_streams(ctx, pf);
    const size_t slot = (ggml_cuda_disk_stages[ctx.device].size / GGML_CUDA_DISK_PIPE_SLOTS) & ~(size_t) 4095;
    const size_t per  = std::min(slot, n / (2 * GGML_CUDA_DISK_PIPE_SLOTS)) / eb;
    GGML_ASSERT(per > 0);
    for (size_t b = 0, i = 0; b < fetch.size(); b += per, i++) {
        const size_t e = std::min(fetch.size(), b + per);
        const int    k = (int) (i % GGML_CUDA_DISK_PIPE_SLOTS);
        char * const s = stage + (size_t) k * slot;
        auto * a  = new ggml_cuda_disk_experts;
        a->src    = ds;
        a->ebytes = eb;
        for (size_t m = b; m < e; m++) {
            a->parts.emplace_back((size_t) fetch[m] * eb, s + (m - b) * eb);
        }
        if (pf.copied_rec[k]) {
            CUDA_CHECK(cudaStreamWaitEvent(pf.rstream, pf.copied[k], 0));
        }
        CUDA_CHECK(cudaLaunchHostFunc(pf.rstream, ggml_cuda_disk_read_experts_cb, a));
        CUDA_CHECK(cudaEventRecord(pf.filled[k], pf.rstream));
        CUDA_CHECK(cudaStreamWaitEvent(pf.stream, pf.filled[k], 0));
        copy_runs(b, e, s, false);
        CUDA_CHECK(cudaEventRecord(pf.copied[k], pf.stream));
        pf.copied_rec[k] = true;
    }
}

static void ggml_cuda_prefetch_enqueue(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf, const ggml_tensor * src0, int s,
        const ggml_cuda_expert_selection * sel = nullptr) {
    if (pf.freed_rec[s]) {
        CUDA_CHECK(cudaStreamWaitEvent(pf.stream, pf.freed[s], 0));
    }
    const size_t n = ggml_nbytes(src0);
    if (sel != nullptr) {
        ggml_cuda_prefetch_selected(ctx, pf, src0, *sel, pf.slot[s]);
    } else if (ggml_cuda_tensor_is_disk(src0)) {
        ggml_cuda_disk_source * ds = ggml_cuda_disk_source_get(src0->data);
        if (ds == nullptr || ds->size != n) {
            GGML_ABORT("ggml_cuda: disk tier: %s is not a whole registered tensor", src0->name);
        }
        const bool pipeline = ggml_cuda_disk_pipeline_enabled();
        ds->dst = ggml_cuda_disk_stage_get(ctx.device);
        if (pipeline && n >= GGML_CUDA_DISK_PIPE_MIN) {
            ggml_cuda_prefetch_disk_pipeline(ctx, pf, ds, ds->dst, pf.slot[s]);
        } else {
            CUDA_CHECK(cudaLaunchHostFunc(pf.stream, ggml_cuda_disk_read_whole_cb, ds));
            CUDA_CHECK(cudaMemcpyAsync(pf.slot[s], ds->dst, n, cudaMemcpyHostToDevice, pf.stream));
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(pf.slot[s], src0->data, n, cudaMemcpyHostToDevice, pf.stream));
    }
    if (const size_t row_pad = ggml_cuda_host_stage_row_pad(src0)) {
        CUDA_CHECK(cudaMemsetAsync(pf.slot[s] + n, 0, row_pad, pf.stream));
    }
    CUDA_CHECK(cudaEventRecord(pf.ready[s], pf.stream));
}

// R177: the next ubatch of a long prompt streams the same tensors, so once the last one of a graph is in flight the ring
// goes on with the first ones of the next graph. The link used to idle through the layers in VRAM before the first
// streamed one (0.7 s of 2.6 s per 4096 tokens of NemoChonk). GGML_CUDA_EXPERT_PREFETCH_WRAP=0: off; N: smallest batch.
static int64_t ggml_cuda_prefetch_wrap_tokens() {
    static const int64_t n = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_PREFETCH_WRAP");
        const int64_t t = v ? (int64_t) atoll(v) : 1024;
        return t > 0 ? t : INT64_MAX;
    }();
    return n;
}

// R196: a full ubatch needs every expert, but some of them are in the expert caches: a fifth on the one-card plan of Qwen4,
// whose prompt has to wait for the link. The states of the caches are read once, when the graph begins and the device is
// idle, and tell which experts the ring need not bring over PCIe. A cache changes only when its own layer has run.
// GGML_CUDA_EXPERT_RESIDENT=0: off.
struct ggml_cuda_expert_residents {
    const ggml_cgraph * cgraph = nullptr;
    int32_t *           dev    = nullptr;
    size_t              cap    = 0;
    std::map<const int32_t *, ggml_cuda_expert_selection> plan;  // by the state of the layer's caches
    int64_t                n_tok = 0;
    std::map<int64_t, int> slots;   // by tokens of the batch: what the scratch of such a graph has left of the caches
};
static ggml_cuda_expert_residents ggml_cuda_expert_resident[GGML_CUDA_MAX_DEVICES];

static __global__ void ggml_cuda_expert_resident_kernel(const int32_t * __restrict__ map, const int n_exp, const int S, int32_t * __restrict__ out) {
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        out[e] = map[e] < S ? map[e] : -1;
    }
}

static void ggml_cuda_expert_resident_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int64_t min_tokens, int64_t n_tok) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_RESIDENT");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_cuda_expert_residents & r = ggml_cuda_expert_resident[ctx.device];
    r.cgraph = nullptr;
    r.plan.clear();
    if (!enabled) {
        return;
    }
    // busy for longer than the upload of the inputs: this device waits for another one, and its copies should not
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaStreamQuery(ctx.stream()) != cudaSuccess) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(1)) {
            return;
        }
        std::this_thread::yield();
    }
    int n = 0;
    for (int j = 0; j < cgraph->n_nodes; j++) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (!ggml_cuda_prefetch_candidate(node, min_tokens)) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        if (src0->ne[3] != 1 || src0->ne[2] > 1024 || src0->nb[2] % 16 != 0 || (n != 0 && src0->ne[2] != n) ||
                (ggml_cuda_tensor_is_disk(src0) && (!ggml_cuda_disk_pipeline_enabled() || ggml_nbytes(src0) < GGML_CUDA_DISK_PIPE_MIN))) {
            continue;
        }
        const ggml_cuda_expert_cache * c = ggml_cuda_expert_cache_get(ctx, src0);
        if (c == nullptr || c->state() == nullptr || c->in_use() <= 0) {
            continue;
        }
        n = (int) src0->ne[2];
        r.plan[c->state()].max_slot = c->in_use();
        r.plan[c->state()].node_idx = c->pooled && c->cls > 0 ? 1 : 0;  // 1: no scratch takes its slots
    }
    if (r.plan.empty()) {
        return;
    }
    const size_t need = r.plan.size() * 3 * n;
    if (r.cap < need) {
        if (r.dev != nullptr) {
            CUDA_CHECK(cudaFree(r.dev));
        }
        CUDA_CHECK(cudaMalloc((void **) &r.dev, need * sizeof(int32_t)));
        r.cap = need;
    }
    // the scratch comes later: as much as such a batch took the last time, else as one of about its size, else a tenth
    const auto above = r.slots.lower_bound(n_tok);
    const int  known = above != r.slots.end() ? above->second : r.slots.empty() ? 0 : r.slots.rbegin()->second;
    int k = 0;
    for (auto & [state, sel] : r.plan) {
        sel.max_slot = sel.node_idx == 1 ? sel.max_slot : known > 0 ? std::min(known, sel.max_slot) : sel.max_slot * 9 / 10;
        sel.dev = r.dev + (size_t) k++ * 3 * n;
        ggml_cuda_expert_resident_kernel<<<1, 256, 0, ctx.stream()>>>(state, n, sel.max_slot, sel.dev + 2 * (size_t) n);
        CUDA_CHECK(cudaGetLastError());
    }
    std::vector<int32_t> got(need);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(got.data(), r.dev, need * sizeof(int32_t), cudaMemcpyDeviceToHost));
    k = 0;
    for (auto & [state, sel] : r.plan) {
        const int32_t * a = got.data() + (size_t) k++ * 3 * n + 2 * (size_t) n;
        sel.action.assign(a, a + n);  // -1 is GGML_CUDA_EXPERT_FETCH
        sel.max_slot = *std::max_element(a, a + n);
        sel.use      = std::count(a, a + n, GGML_CUDA_EXPERT_FETCH) * 10 <= n * 9;
    }
    r.cgraph = cgraph;
    r.n_tok  = n_tok;
}

static ggml_cuda_expert_selection * ggml_cuda_expert_resident_get(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_tensor * src0) {
    ggml_cuda_expert_residents & r = ggml_cuda_expert_resident[ctx.device];
    if (r.cgraph != cgraph) {
        return nullptr;
    }
    const ggml_cuda_expert_cache * c = ggml_cuda_expert_cache_get(ctx, src0);
    const auto it = c != nullptr ? r.plan.find(c->state()) : r.plan.end();
    return it != r.plan.end() && it->second.use && (int64_t) it->second.action.size() == src0->ne[2] ? &it->second : nullptr;
}

// the scratch of the graph has taken rows of the caches since the plan was made: their experts follow now, and the next
// plan for such a batch does without them
static void ggml_cuda_expert_resident_lost(ggml_backend_cuda_context & ctx, ggml_cuda_expert_prefetch & pf, const ggml_tensor * src0, int s,
        const ggml_cuda_expert_selection & sel, int S) {
    ggml_cuda_expert_resident[ctx.device].slots[ggml_cuda_expert_resident[ctx.device].n_tok] = S;
    ggml_cuda_expert_selection lost;
    lost.action.assign(sel.action.size(), GGML_CUDA_EXPERT_ABSENT);
    for (size_t e = 0; e < sel.action.size(); e++) {
        if (sel.action[e] >= S) {
            lost.action[e] = GGML_CUDA_EXPERT_FETCH;
        }
    }
    ggml_cuda_prefetch_selected(ctx, pf, src0, lost, pf.slot[s]);
    CUDA_CHECK(cudaEventRecord(pf.ready[s], pf.stream));
}

static int ggml_cuda_lmoe_prompt_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

static void ggml_cuda_prefetch_end_decode(ggml_backend_cuda_context & ctx) {
    if (ggml_cuda_expert_arenas[ctx.device].decode || ggml_cuda_expert_arenas[ctx.device].keep) {
        // the ring is the caches' now, and this graph has more experts than they serve: end their phase
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        ggml_cuda_expert_arenas[ctx.device].decode = false;
        ggml_cuda_expert_arenas[ctx.device].keep   = false;
        ggml_cuda_expert_arena_sync(ctx);
    }
}

// start of a graph: keep copies left over from the previous graph only if this one begins with them. Any other graph
// waits for them, because the disk reads of its expert caches use the same staging buffer.
// R196: a large batch fills the ring right away, not only when its first expert layer is reached.
static void ggml_cuda_prefetch_graph_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, bool captured) {
    ggml_cuda_expert_prefetch & pf = ggml_cuda_expert_prefetches[ctx.device];
    ggml_cuda_expert_selections[ctx.device].cgraph = nullptr;  // R179: a plan is good for one evaluation
    ggml_cuda_expert_resident[ctx.device].cgraph   = nullptr;
    ggml_cuda_expert_select_count(ctx.device);
    const int64_t min_tokens = ggml_cuda_host_stage_min_tokens();
    for (; pf.n_kept > 0; pf.n_kept--, pf.n_held--) {  // a graph that was not run to its end
        const int s = pf.kept_slot[pf.n_kept - 1];
        CUDA_CHECK(cudaEventRecord(pf.freed[s], ctx.stream()));
        pf.freed_rec[s] = true;
    }
    int first = -1;
    for (int j = 0; !captured && first < 0 && j < cgraph->n_nodes; j++) {
        if (ggml_cuda_prefetch_candidate(cgraph->nodes[j], min_tokens)) {
            first = j;
        }
    }
    bool keep = first >= 0 && pf.n_pending > 0 && cgraph->nodes[first]->src[0]->data == pf.pending_key[0];
    for (int k = 0; k < pf.n_pending; k++) {
        keep = keep && !pf.pending_sel[k];  // what a plan left out is in no cache any more
    }
    if (!keep) {
        for (int k = 0; k < pf.n_pending; k++) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), pf.ready[pf.pending_slot[k]], 0));
        }
        pf.n_pending = 0;
    }
    // R248: next to experts computed on the CPU as well. It was off there since R196, where 8 of about 280 long prompts had other logprobs:
    // most likely the RAM of the board of that day, the same code does not show it on the next one. GGML_CUDA_EXPERT_PREFETCH_EARLY=0: off there
    static const bool early = getenv("GGML_CUDA_EXPERT_PREFETCH_EARLY") == nullptr || atoi(getenv("GGML_CUDA_EXPERT_PREFETCH_EARLY")) != 0;
    if (first < 0 || !ggml_cuda_expert_prefetch_enabled() || (ggml_cuda_lmoe_used(ctx.device) && !early)) {
        return;
    }
    const int64_t n_tok = ggml_cuda_host_stage_tokens(cgraph->nodes[first]);
    if (n_tok < ggml_cuda_prefetch_wrap_tokens() || ggml_cuda_expert_select_waits(ctx.device, n_tok) || ggml_cuda_lmoe_prompt_graph(ctx, cgraph) == 1) {
        return;
    }
    const ggml_tensor * src0 = cgraph->nodes[first]->src[0];
    ggml_cuda_prefetch_end_decode(ctx);
    if (!ggml_cuda_prefetch_prepare(ctx, pf, ggml_nbytes(src0) + ggml_cuda_host_stage_row_pad(src0), n_tok)) {
        return;
    }
    ggml_cuda_expert_resident_plan(ctx, cgraph, min_tokens, n_tok);
    if (pf.n_pending > 0) {
        return;  // the layers behind them follow when these are used
    }
    for (int j = first; j < cgraph->n_nodes && pf.n_pending < pf.n_slots; j++) {
        if (!ggml_cuda_prefetch_candidate(cgraph->nodes[j], min_tokens)) {
            continue;
        }
        const ggml_tensor * nx = cgraph->nodes[j]->src[0];
        if (ggml_get_op_params_i32(cgraph->nodes[j], 2) > 0 && std::find(pf.pending_key, pf.pending_key + pf.n_pending, nx->data) != pf.pending_key + pf.n_pending) {
            continue;  // R247: the next part
        }
        if (ggml_nbytes(nx) + ggml_cuda_host_stage_row_pad(nx) > pf.size) {
            break;
        }
        const ggml_cuda_expert_selection * sel = ggml_cuda_expert_resident_get(ctx, cgraph, nx);
        const int t = ggml_cuda_prefetch_take_slot(pf);
        ggml_cuda_prefetch_enqueue(ctx, pf, nx, t, sel);
        pf.pending_key[pf.n_pending]  = nx->data;
        pf.pending_slot[pf.n_pending] = t;
        pf.pending_sel[pf.n_pending]  = sel != nullptr;
        pf.n_pending++;
    }
}

// before a context of the device goes away: no copy may still read the weights or the model file
static void ggml_cuda_prefetch_drain(int device) {
    ggml_cuda_expert_prefetch & pf = ggml_cuda_expert_prefetches[device];
    if (pf.stream == nullptr) {
        return;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaStreamSynchronize(pf.stream));  // waits for the reads on rstream too
    pf.n_pending = 0;
}

// the ring back to where it came from; the next prompt makes a new one
static void ggml_cuda_prefetch_release(int device) {
    ggml_cuda_expert_prefetch & pf = ggml_cuda_expert_prefetches[device];
    ggml_cuda_prefetch_drain(device);
    for (int s = 0; s < GGML_CUDA_EXPERT_PREFETCH_MAX; s++) {
        ggml_cuda_prefetch_free_slot(pf, device, s);
        pf.freed_rec[s] = false;
    }
    pf.size      = 0;
    pf.n_slots   = 0;
    pf.next_slot = 0;
    pf.failed    = false;
}

// R177: the expert arena (see runtime_buffers.inc), device side. Brings the cache states to the rows the caches own now
static void ggml_cuda_expert_arena_sync(ggml_backend_cuda_context & ctx) {
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx.device];
    const int rows = a.rows();
    int h0, h1;
    a.hole(h0, h1);
    if (a.keep && a.hole1 > a.hole0 && h1 > h0) {
        // tensors of an earlier split of the graph may still be read
        h0 = std::min(h0, a.hole0);
        h1 = std::max(h1, a.hole1);
    }
    if (rows == a.active && h0 == a.hole0 && h1 == a.hole1) {
        return;
    }
    if (ctx.lmoe != nullptr && ctx.lmoe->sum_prompt) {
        ggml_cuda_lmoe_sum(ctx, INT_MAX);  // R244: experts may be on their way into these rows
    }
    if (!a.classes.empty()) {
        ggml_cuda_expert_pool_resize(ctx, a, rows);
        a.hole0 = a.hole1 = 0;
        return;
    }
    ggml_cuda_lmoe_settle(ctx, true);
    const auto had = [&](int s) { return s < a.active && (s < a.hole0 || s >= a.hole1); };
    const auto has = [&](int s) { return s < rows     && (s < h0      || s >= h1); };
    for (const ggml_cuda_expert_cache * c : a.caches) {
        for (int s0 = 0, s1; s0 < c->slots; s0 = s1) {
            s1 = s0 + 1;
            while (s1 < c->slots && had(s1) == had(s0) && has(s1) == has(s0)) {
                s1++;
            }
            if (had(s0) == has(s0)) {
                continue;
            }
#if defined(GGML_USE_HIP)
            if (has(s0) && c->lead != nullptr && c->lead->lmoe_job != nullptr) {
                ggml_lmoe_zero_pad(c->w, c->stride, c->pad, s0, s1, ctx.stream());
            }
#endif
            if (c->meta != nullptr && (c->lead == nullptr || c->lead == c)) {
                ggml_cuda_expert_cache_resize_kernel<<<1, 256, 0, ctx.stream()>>>(c->meta, c->n_exp, c->slots, s0, s1, has(s0));
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    a.active = rows;
    a.hole0  = h0;
    a.hole1  = h1;
}

// scratch for a prompt graph, launched so far or not: the caches lose the rows under it before its first use
static char * ggml_cuda_expert_arena_scratch(int device, size_t bytes) {
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[device];
    if (a.ctx == nullptr || a.decode) {
        return nullptr;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(a.ctx->stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    char * ptr = ggml_cuda_expert_arena_lend(device, bytes, false);
    if (ptr != nullptr) {
        ggml_cuda_expert_arena_sync(*a.ctx);
    }
    return ptr;
}

// caches for the expert tensors of the graph that have none yet. The rows get a new shape, so every cache starts empty.
static void ggml_cuda_expert_arena_layout(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx.device];
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ggml_cuda_lmoe_settle(ctx, true);
    a.building = true;
    std::vector<ggml_tensor *>            nodes;
    std::vector<ggml_cuda_expert_cache *> caches;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && ggml_cuda_expert_cacheable(cgraph->nodes[i]) &&
                ggml_cuda_expert_group_get(ctx, cgraph, i, nodes, caches) == nullptr) {
            ggml_cuda_expert_cache_get(ctx, cgraph->nodes[i]->src[0]);
        }
    }
    a.building = false;
    if (ggml_cuda_expert_pool_layout(ctx, a)) {
        a.active = a.hole0 = a.hole1 = 0;
        a.epoch++;
        const bool decode = a.decode, keep = a.keep;
        a.decode = a.keep = false;
        const int rows_pp = a.rows();
        a.decode = decode;
        a.keep   = keep;
        for (size_t k = 0; k < a.classes.size(); k++) {
            const auto & x = a.classes[k];
            GGML_LOG_INFO("%s: device %d: %d layers share %d slots of %.2f MiB, %d next to a prompt: %.0f of %d experts a layer\n", __func__,
                    ctx.device, x.layers, x.cap, x.rec / 1024.0 / 1024.0, k == 0 ? rows_pp : x.cap, (double) x.cap / x.layers, a.caches[0]->n_exp);
        }
        return;
    }

    // the row is a multiple of every quantization block, because the matmuls count their strides in blocks
    size_t row = 0, unit = 256;
    int n_exp = 0;
    a.pad = 0;
    for (const auto * c : a.caches) {
        a.pad = std::max(a.pad, c->pad);
        n_exp = std::max(n_exp, c->n_exp);
    }
    for (const auto * c : a.caches) {
        row += GGML_PAD(c->ebytes + a.pad, 256);
        size_t x = unit, y = c->tsize;
        while (y != 0) {
            const size_t r = x % y;
            x = y;
            y = r;
        }
        unit = unit / x * c->tsize;
    }
    a.row    = (row + unit - 1) / unit * unit;
    a.cap    = (int) std::min<size_t>(a.size / a.row, n_exp);
    a.active = a.hole0 = a.hole1 = 0;
    a.epoch++;
    size_t off = 0;
    for (auto * c : a.caches) {
        if (c->meta) {
            CUDA_CHECK(cudaFree(c->meta));
            c->meta = nullptr;
        }
        c->slots  = std::min(a.cap, c->n_exp);
        c->stride = a.row;
        c->pad    = a.pad;
        c->w      = a.base + off;
        c->lmoe_job.reset();  // its tickets start again with the state
        off      += GGML_PAD(c->ebytes + a.pad, 256);
        CUDA_CHECK(cudaMalloc((void **) &c->meta, c->meta_ints() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(c->meta, 0xFF, ((size_t) c->n_exp + c->slots) * sizeof(int32_t), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(c->meta + c->n_exp + c->slots, 0,
                                   (c->meta_ints() - c->n_exp - c->slots) * sizeof(int32_t), ctx.stream()));
    }
    const bool   decode = a.decode, keep = a.keep;
    a.decode = a.keep = false;
    const int    rows_pp = a.rows();
    a.decode = decode;
    a.keep   = keep;
    GGML_LOG_INFO("%s: device %d: %zu expert tensors, rows of %.1f MiB, %d of %d experts cached in decode, %d next to a prompt\n",
            __func__, ctx.device, a.caches.size(), a.row / 1024.0 / 1024.0, a.cap, n_exp, rows_pp);
}

// GGML_CUDA_EXPERT_CACHE_CHECK=N (diagnostics, synchronizes): before every Nth graph of a device, a checksum of every
// filled slot of every expert cache against the weights in RAM or in the file, the zeroed padding included. A cached
// expert that is not an exact copy changes the output without any other sign.
// slots: which ones; nullptr = the first ones
static __global__ void ggml_cuda_expert_check_kernel(const char * __restrict__ w, const size_t stride, const size_t n_bytes,
        const int32_t * __restrict__ slots, unsigned long long * __restrict__ out) {
    const uint32_t * p = (const uint32_t *) (w + (size_t) (slots ? slots[blockIdx.x] : (int) blockIdx.x) * stride);
    unsigned long long h = 0;
    for (size_t i = (size_t) blockIdx.y * blockDim.x + threadIdx.x; i < n_bytes / 4; i += (size_t) gridDim.y * blockDim.x) {
        h += (unsigned long long) p[i] * (2 * i + 1);
    }
    atomicAdd(&out[blockIdx.x], h);
}

static void ggml_cuda_expert_cache_check(ggml_backend_cuda_context & ctx) {
    static const int every = [] {
        const char * v = getenv("GGML_CUDA_EXPERT_CACHE_CHECK");
        return v ? atoi(v) : 0;
    }();
    static int64_t graphs[GGML_CUDA_MAX_DEVICES] = {};
    if (every <= 0 || graphs[ctx.device]++ % every != 0) {
        return;
    }
    static std::mutex mutex;
    static std::map<const void *, std::vector<uint64_t>> sums;  // by expert tensor; 0 = not computed yet
    static int64_t checked = 0, bad = 0;
    ggml_cuda_lmoe_settle(ctx, true);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    std::lock_guard<std::mutex> lock(mutex);
    std::lock_guard<std::mutex> lock_caches(ggml_cuda_expert_cache_mutex);
    unsigned long long * dev = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &dev, 2048 * sizeof(*dev)));
    for (const auto & c : ggml_cuda_expert_caches) {
        int n = c->device == ctx.device && c->w != nullptr && c->state() != nullptr ? c->pooled ? c->n_exp : std::min(1024, c->in_use()) : 0;
        if (n <= 0) {
            continue;
        }
        std::vector<int32_t>            owner(n), slot(n);
        std::vector<unsigned long long> got(n);
        int32_t * dev_slot = nullptr;
        for (int s = 0; s < n; s++) {
            slot[s] = s;
        }
        if (c->pooled) {
            // the slots that the map of the layer names, and whether the pool agrees
            const auto & x = c->arena->classes[c->cls];
            std::vector<int32_t> map(n), pool(x.cap);
            CUDA_CHECK(cudaMemcpy(map.data(), c->state(), n * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pool.data(), x.state + 4, pool.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            n = 0;
            for (int e = 0; e < c->n_exp; e++) {
                if (map[e] >= 0) {
                    if (map[e] >= c->in_use() || pool[map[e]] != c->layer * c->n_exp + e) {
                        GGML_LOG_ERROR("%s: device %d: layer %d expert %d in slot %d, which holds %d\n", __func__, ctx.device, c->layer, e, map[e],
                                map[e] < x.cap ? pool[map[e]] : -1);
                        bad++;
                        continue;
                    }
                    owner[n]  = e;
                    slot[n++] = map[e];
                }
            }
            if (n == 0) {
                continue;
            }
            dev_slot = (int32_t *) (dev + 1024);
            CUDA_CHECK(cudaMemcpy(dev_slot, slot.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemsetAsync(dev, 0, n * sizeof(*dev), ctx.stream()));
        ggml_cuda_expert_check_kernel<<<dim3((unsigned) n, 16), 256, 0, ctx.stream()>>>(c->w, c->stride, c->ebytes + (c->arena ? c->pad : 0), dev_slot, dev);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(got.data(), dev, n * sizeof(*dev), cudaMemcpyDeviceToHost, ctx.stream()));
        if (!c->pooled) {
            CUDA_CHECK(cudaMemcpyAsync(owner.data(), c->state() + c->n_exp, n * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()));
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        auto & ref = sums[c->key];
        ref.resize(c->n_exp, 0);
        std::vector<char> tmp(c->ebytes), cur;
        auto load = [&](int e) {
            if (c->file != nullptr) {
                return ggml_cuda_disk_read(c->file, c->file_off + (uint64_t) e * c->ebytes, tmp.data(), c->ebytes);
            }
            memcpy(tmp.data(), (const char *) c->key + (size_t) e * c->ebytes, c->ebytes);
            return true;
        };
        for (int s = 0; s < n; s++) {
            const int e = owner[s];
            if (e < 0 || e >= c->n_exp) {
                continue;
            }
            if (ref[e] == 0) {
                if (!load(e)) {
                    continue;
                }
                for (size_t i = 0; i < c->ebytes / 4; i++) {
                    ref[e] += (uint64_t) ((const uint32_t *) tmp.data())[i] * (2 * i + 1);
                }
            }
            checked++;
            if (ref[e] == got[s] || ++bad > 40) {
                continue;
            }
            // where, and how much of it
            cur.resize(c->ebytes);
            CUDA_CHECK(cudaMemcpyAsync(cur.data(), c->w + (size_t) slot[s] * c->stride, c->ebytes, cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            size_t n_diff = 0, first = 0, last = 0;
            if (load(e)) {
                for (size_t i = 0; i < c->ebytes; i++) {
                    if (cur[i] != tmp[i]) {
                        first = n_diff++ == 0 ? i : first;
                        last  = i;
                    }
                }
            }
            GGML_LOG_ERROR("%s: device %d graph %lld: %s cache %p slot %d of %d expert %d: %zu of %zu bytes differ, %zu..%zu\n",
                    __func__, ctx.device, (long long) graphs[ctx.device] - 1, c->file ? "disk" : "RAM", c->key, slot[s], n, e, n_diff, c->ebytes, first, last);
        }
    }
    CUDA_CHECK(cudaFree(dev));
    GGML_LOG_INFO("%s: device %d graph %lld: %lld slots checked so far, %lld bad\n", __func__, ctx.device,
            (long long) graphs[ctx.device] - 1, (long long) checked, (long long) bad);
}

// R195: the expert layers of the graph outside VRAM: 0 = none, 1 = all of them can run as in runtime_expert_prompt.inc, 2 = others
static int ggml_cuda_lmoe_prompt_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    int kind = 0;
#if defined(GGML_USE_HIP)
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID || !(ggml_cuda_tensor_is_host_direct(n->src[0]) || ggml_cuda_tensor_is_disk(n->src[0]))) {
            continue;
        }
        const int64_t n_tok = n->src[2]->ne[1];
        const bool    few   = n->src[2]->ne[0] * n_tok <= GGML_LMOE_MAX_IN;
        if (n->src[0]->type != GGML_TYPE_MXFP4 || (few && (n_tok < GGML_CUDA_LMOE_PROMPT_MIN || ggml_cuda_expert_arenas[ctx.device].decode)) ||
                ggml_cuda_lmoe_prompt_mode() == 0 ||
                !ggml_cuda_expert_select_batch(ctx.device, ggml_cuda_host_stage_tokens(n))) {
            return 2;
        }
        kind = 1;
    }
#endif
    (void) ctx;
    return kind;
}

// Before a graph (outside a capture)
static void ggml_cuda_expert_arena_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx.device];
    ctx.prompt_graph = false;
    a.ctx            = nullptr;
    a.shorts         = false;
    if (a.base == nullptr || ggml_cuda_expert_cache_slots(ctx.device) <= 0) {
        return;
    }
    bool fresh = false;
    bool lent  = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        lent = lent || ((const char *) n->data >= a.base && (const char *) n->data < a.base + a.size);
        if (n->op == GGML_OP_MUL_MAT_ID && !fresh && ggml_cuda_expert_cacheable(n)) {
            fresh = std::none_of(a.caches.begin(), a.caches.end(), [&](const ggml_cuda_expert_cache * c) { return c->key == n->src[0]->data; });
        }
    }
    if (a.decode && lent) {
        // a prompt graph although nobody announced the prompt
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        a.decode = false;
    }
    if (lent) {
        ctx.prompt_graph = true;
        a.ctx            = &ctx;
    }
    const int kind = ggml_cuda_lmoe_prompt_graph(ctx, cgraph);
    if (a.decode || kind == 2) {
        a.keep = false;
    } else if (kind == 1) {
        a.keep = true;
    }
    a.shorts = a.keep && kind == 1;
    if (fresh) {
        ggml_cuda_expert_arena_layout(ctx, cgraph);
    }
    ggml_cuda_expert_arena_sync(ctx);
}

// Tokens one decode graph may hold so that the caches of the device surely have a slot for each of their n_used experts;
// 0 = not known before the first graph
static int ggml_backend_cuda_expert_arena_batch(ggml_backend_t backend, int n_used) {
    if (!ggml_backend_is_cuda(backend)) {
        return INT32_MAX;
    }
    const ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[((ggml_backend_cuda_context *) backend->context)->device];
    if (a.base == nullptr) {
        return INT32_MAX;
    }
    int slots = a.caches.empty() ? 0 : GGML_CUDA_EXPERT_CACHE_MAX_IN + 1;
    for (const auto * c : a.caches) {
        slots = std::min(slots, std::min(c->slots, c->n_exp));
    }
    return std::max(0, slots - 1) / std::max(1, n_used);
}

// phase of the context that owns the prompt buffer in the arena; the caller has both of its schedulers idle
static void ggml_backend_cuda_expert_arena_set_decode(ggml_backend_t backend, bool decode) {
    if (!ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_expert_arena & a = ggml_cuda_expert_arenas[ctx->device];
    if (a.base == nullptr) {
        return;
    }
    if (decode) {
        // R195: the scratch goes back too. The next prompt takes what it needs right below its compute buffer
        for (auto & pool : ctx->prompt_pools[ctx->device]) {
            if (pool) {
                ggml_cuda_set_device(ctx->device);
                CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
                pool.reset();
            }
        }
    }
    if (a.decode == decode) {
        return;
    }
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    ggml_cuda_lmoe_quiet(ctx->device);
    if (decode) {
        // R195: the ring goes back, a prompt that needs it takes it again. The next short prompt does not (runtime_expert_prompt.inc),
        // and the experts in these rows stay cached for it
        ggml_cuda_prefetch_release(ctx->device);
    } else {
        ggml_cuda_prefetch_drain(ctx->device);
    }
    a.decode = decode;
}

// GGML_CUDA_PREFETCH_CHECK=1 (diagnostics): a checksum per 4 KiB of every streamed disk tensor in its ring slot against
// the file. A wrong block is looked up among the blocks that share its place in the staging buffer, which tells an old
// or a too new piece from damaged bytes.
constexpr size_t GGML_CUDA_CHECK_BLOCK = 4096;
static __global__ void ggml_cuda_prefetch_check_kernel(const char * __restrict__ src, const size_t n_bytes, uint64_t * __restrict__ out) {
    const size_t block = (size_t) blockIdx.y * gridDim.x + blockIdx.x;
    __shared__ uint64_t part[256];
    const uint32_t * p   = (const uint32_t *) (src + block * GGML_CUDA_CHECK_BLOCK);
    const size_t     end = block * GGML_CUDA_CHECK_BLOCK < n_bytes ? (n_bytes - block * GGML_CUDA_CHECK_BLOCK) / 4 : 0;
    uint64_t h = 0;
    for (size_t i = threadIdx.x; i < GGML_CUDA_CHECK_BLOCK / 4 && i < end; i += blockDim.x) {
        h += (uint64_t) p[i] * (2 * i + 1);
    }
    part[threadIdx.x] = h;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if ((int) threadIdx.x < s) {
            part[threadIdx.x] += part[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && end > 0) {
        out[block] = part[0];
    }
}

struct ggml_cuda_prefetch_check_arg {
    const ggml_cuda_disk_source * src;
    const uint64_t *              got;  // pinned
    std::string                   name;
};
static std::map<const ggml_cuda_disk_source *, std::vector<uint64_t>> ggml_cuda_prefetch_check_ref;
static std::mutex ggml_cuda_prefetch_check_mutex;

static void ggml_cuda_prefetch_check_cb(void * p) {
    std::unique_ptr<ggml_cuda_prefetch_check_arg> a((ggml_cuda_prefetch_check_arg *) p);
    static std::atomic<int64_t> n_checked{0}, n_bad{0};
    std::lock_guard<std::mutex> lock(ggml_cuda_prefetch_check_mutex);
    const auto & ref = ggml_cuda_prefetch_check_ref[a->src];
    std::vector<size_t> bad;
    for (size_t b = 0; b < ref.size(); b++) {
        if (a->got[b] != ref[b]) {
            bad.push_back(b);
        }
    }
    if (++n_checked % 200 == 0) {
        GGML_LOG_INFO("prefetch check: %lld tensors, %lld bad\n", (long long) n_checked.load(), (long long) n_bad.load());
    }
    if (bad.empty()) {
        return;
    }
    n_bad++;
    const size_t step = a->src->pieces.empty() ? 0 : a->src->pieces[0].n;
    std::map<std::string, int> origin;
    for (const size_t b : bad) {
        const size_t off = b * GGML_CUDA_CHECK_BLOCK;
        std::string  is  = "unknown bytes";
        for (const auto & [src, r] : ggml_cuda_prefetch_check_ref) {
            if (src->device != a->src->device || step == 0) {
                continue;
            }
            for (size_t q = (off / step) % GGML_CUDA_DISK_PIPE_SLOTS; q < src->pieces.size(); q += GGML_CUDA_DISK_PIPE_SLOTS) {
                const size_t o = q * step + off % step;
                if (o / GGML_CUDA_CHECK_BLOCK < r.size() && r[o / GGML_CUDA_CHECK_BLOCK] == a->got[b] && !(src == a->src && o == off)) {
                    is = (src == a->src ? "this tensor, piece " : "tensor " + std::to_string(src->off) + ", piece ") + std::to_string(q);
                }
            }
        }
        origin["piece " + std::to_string(step ? off / step : 0) + " holds " + is]++;
    }
    GGML_LOG_ERROR("prefetch check: device %d %s (file offset %llu): %zu of %zu blocks wrong, %zu..%zu\n", a->src->device, a->name.c_str(),
            (unsigned long long) a->src->off, bad.size(), ref.size(), bad.front(), bad.back());
    for (const auto & [what, n] : origin) {
        GGML_LOG_ERROR("prefetch check:   %d blocks: %s\n", n, what.c_str());
    }
}

static void ggml_cuda_prefetch_check(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const char * slot) {
    static const bool on = getenv("GGML_CUDA_PREFETCH_CHECK") != nullptr && atoi(getenv("GGML_CUDA_PREFETCH_CHECK")) != 0;
    if (!on || !ggml_cuda_tensor_is_disk(src0)) {
        return;
    }
    const ggml_cuda_disk_source * ds = ggml_cuda_disk_source_get(src0->data);
    const size_t n_blocks = (ds->size + GGML_CUDA_CHECK_BLOCK - 1) / GGML_CUDA_CHECK_BLOCK;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_prefetch_check_mutex);
        auto & ref = ggml_cuda_prefetch_check_ref[ds];
        if (ref.empty()) {
            ref.resize(n_blocks);
            std::vector<std::thread> th;
            for (int t = 0; t < 8; t++) {
                th.emplace_back([&, t] {
                    std::vector<uint32_t> buf(GGML_CUDA_CHECK_BLOCK / 4);
                    for (size_t b = t; b < n_blocks; b += 8) {
                        const size_t n = std::min(GGML_CUDA_CHECK_BLOCK, ds->size - b * GGML_CUDA_CHECK_BLOCK);
                        GGML_ASSERT(ggml_cuda_disk_read(ds->file, ds->off + b * GGML_CUDA_CHECK_BLOCK, buf.data(), n));
                        for (size_t i = 0; i < n / 4; i++) {
                            ref[b] += (uint64_t) buf[i] * (2 * i + 1);
                        }
                    }
                });
            }
            for (auto & t : th) {
                t.join();
            }
        }
    }
    static uint64_t * dev[GGML_CUDA_MAX_DEVICES] = {}, * got[GGML_CUDA_MAX_DEVICES] = {};
    const int d = ctx.device;
    if (dev[d] == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &dev[d], (n_blocks + 256) * sizeof(uint64_t)));
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipHostMalloc((void **) &got[d], (n_blocks + 256) * sizeof(uint64_t), hipHostMallocCoherent));
#else
        CUDA_CHECK(cudaHostAlloc((void **) &got[d], (n_blocks + 256) * sizeof(uint64_t), 0));
#endif
    }
    ggml_cuda_prefetch_check_kernel<<<dim3(256, (unsigned) ((n_blocks + 255) / 256)), 256, 0, ctx.stream()>>>(slot, ds->size, dev[d]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(got[d], dev[d], n_blocks * sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), ggml_cuda_prefetch_check_cb,
                new ggml_cuda_prefetch_check_arg{ ds, got[d], src0->name }));
}

static bool ggml_cuda_host_stage_prefetched(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        ggml_tensor * node, ggml_cuda_host_stage & st, int64_t min_tokens) {
    if (!ggml_cuda_expert_prefetch_enabled() || cgraph == nullptr || !ggml_cuda_prefetch_candidate(node, min_tokens)) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    ggml_tensor * src0 = node->src[0];
    ggml_cuda_expert_prefetch & pf = ggml_cuda_expert_prefetches[ctx.device];
    if (!ggml_cuda_expert_arenas[ctx.device].shorts) {  // R242: there the caches do without the rows of the ring
        ggml_cuda_prefetch_end_decode(ctx);
    }
    const int64_t n_tok = ggml_cuda_host_stage_tokens(node);
    size_t bytes = ggml_nbytes(src0) + ggml_cuda_host_stage_row_pad(src0);
    if (ggml_get_op_params_i32(node, 3) != 0 && pf.n_kept == 0) {
        // R247: the ring cannot grow while a slot is kept, so for the other matrix of these experts as well
        for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 32); j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_MUL_MAT_ID && n->src[2] == node->src[2]) {
                bytes = std::max(bytes, ggml_nbytes(n->src[0]) + ggml_cuda_host_stage_row_pad(n->src[0]));
            }
        }
    }
    if (!ggml_cuda_prefetch_prepare(ctx, pf, bytes, n_tok)) {
        return false;
    }
    // R179: a batch that may select its experts copies nothing ahead of the routing, so only the tensors of this layer
    const bool    short_batch = ggml_cuda_expert_select_waits(ctx.device, n_tok);
    // R247: the parts of a batch read the same slot one after another. It stays theirs until the last one has run
    const bool more  = ggml_get_op_params_i32(node, 3) != 0;
    const int  kept  = (int) (std::find(pf.kept_key, pf.kept_key + pf.n_kept, src0->data) - pf.kept_key);
    const bool again = kept < pf.n_kept;
    GGML_ASSERT(!(more || again) || !short_batch);
    const ggml_cuda_expert_selection * sel = again ? nullptr : short_batch ? ggml_cuda_expert_select(ctx, cgraph, i, node) : ggml_cuda_expert_resident_get(ctx, cgraph, src0);
    int s;
    if (again) {
        s = pf.kept_slot[kept];
        if (!more) {
            pf.n_kept--;
            for (int k = kept; k < pf.n_kept; k++) {
                pf.kept_key[k]  = pf.kept_key[k + 1];
                pf.kept_slot[k] = pf.kept_slot[k + 1];
            }
        }
    } else if (pf.n_pending > 0 && pf.pending_key[0] == src0->data && (sel != nullptr || !pf.pending_sel[0])) {
        s = pf.pending_slot[0];
        if (!pf.pending_sel[0]) {
            sel = nullptr;  // the ubatch before has already sent the whole tensor
        }
        for (int k = 1; k < pf.n_pending; k++) {
            pf.pending_key[k - 1]  = pf.pending_key[k];
            pf.pending_slot[k - 1] = pf.pending_slot[k];
            pf.pending_sel[k - 1]  = pf.pending_sel[k];
        }
        pf.n_pending--;
    } else {
        // first node of a graph, or not the order of the copies: copy this one now. Pending copies are dropped; a
        // later copy into their slots runs after them on the same stream, and every refill waits for the slot's reader.
        pf.n_pending = 0;
        s = ggml_cuda_prefetch_take_slot(pf);
        ggml_cuda_prefetch_enqueue(ctx, pf, src0, s, sel);
    }
    const ggml_cuda_expert_cache * c = sel != nullptr ? ggml_cuda_expert_cache_get(ctx, src0) : nullptr;
    const int S = c != nullptr ? c->in_use() : 0;
    if (sel != nullptr && !short_batch && sel->max_slot >= S) {
        ggml_cuda_expert_resident_lost(ctx, pf, src0, s, *sel, S);
    }
    if (!again) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), pf.ready[s], 0));
        pf.n_held++;
        if (more) {
            GGML_ASSERT(pf.n_kept < GGML_CUDA_EXPERT_PREFETCH_MAX);
            pf.kept_key[pf.n_kept]    = src0->data;
            pf.kept_slot[pf.n_kept++] = s;
        }
    }
    if (again) {
        // as the first part left it
    } else if (sel != nullptr) {
        ggml_cuda_expert_ring_from_cache_kernel<<<dim3((unsigned) src0->ne[2], 16), 256, 0, ctx.stream()>>>(
            sel->dev + 2 * src0->ne[2], c ? c->w : nullptr, pf.slot[s], src0->nb[2], c ? c->stride : 0,
            GGML_PAD(ggml_cuda_host_stage_row_pad(src0), 16), S);
        CUDA_CHECK(cudaGetLastError());
    } else {
        ggml_cuda_prefetch_check(ctx, src0, pf.slot[s]);
    }

    // keep the next n_slots - 1 nodes of this graph that will want a copy in flight; the slot of this node is the one
    // round robin hands out last, after them
    // (R177: past the end of the graph, the first nodes of the next one)
    int ahead = 0;
    // an uneven ubatch is the tail of its prompt: decode follows, which would wait for copies it has no use for
    const int n_scan = !short_batch && n_tok >= ggml_cuda_prefetch_wrap_tokens() && n_tok % 256 == 0 ? cgraph->n_nodes + i : cgraph->n_nodes;
    for (int jj = i + 1; jj < n_scan && ahead < pf.n_slots - pf.n_held; jj++) {
        const int j = jj % cgraph->n_nodes;
        if (!ggml_cuda_prefetch_candidate(cgraph->nodes[j], min_tokens)) {
            continue;
        }
        const ggml_tensor * nx = cgraph->nodes[j]->src[0];
        // R247: the next parts find it in the slot
        if (ggml_get_op_params_i32(cgraph->nodes[j], 2) > 0 && (nx->data == src0->data || std::find(pf.kept_key, pf.kept_key + pf.n_kept, nx->data) != pf.kept_key + pf.n_kept ||
                std::find(pf.pending_key, pf.pending_key + ahead, nx->data) != pf.pending_key + ahead)) {
            continue;
        }
        if (short_batch) {
            if (cgraph->nodes[j]->src[2] != node->src[2]) {
                break;
            }
            const ggml_cuda_expert_cache * cn = sel != nullptr ? ggml_cuda_expert_cache_get(ctx, nx) : nullptr;
            if (sel != nullptr && ((cn != nullptr ? cn->state() : nullptr) != sel->state || nx->ne[2] != src0->ne[2] ||
                    nx->nb[2] % 16 != 0 || ggml_cuda_tensor_is_disk(nx) != ggml_cuda_tensor_is_disk(src0))) {
                break;
            }
        }
        if (ahead < pf.n_pending) {
            if (pf.pending_key[ahead] != nx->data) {
                break;
            }
        } else {
            if (ggml_nbytes(nx) + ggml_cuda_host_stage_row_pad(nx) > pf.size) {
                break;
            }
            const int t = ggml_cuda_prefetch_take_slot(pf);
            GGML_ASSERT(t != s && std::find(pf.kept_slot, pf.kept_slot + pf.n_kept, t) == pf.kept_slot + pf.n_kept);
            // the caches of the next graph's first layers have changed by then
            const ggml_cuda_expert_selection * nx_sel = short_batch ? sel : jj < cgraph->n_nodes ? ggml_cuda_expert_resident_get(ctx, cgraph, nx) : nullptr;
            ggml_cuda_prefetch_enqueue(ctx, pf, nx, t, nx_sel);
            pf.pending_key[pf.n_pending]  = nx->data;
            pf.pending_slot[pf.n_pending] = t;
            pf.pending_sel[pf.n_pending]  = nx_sel != nullptr;
            pf.n_pending++;
        }
        ahead++;
    }

    st.copy[0]      = *src0;
    st.copy[0].data = pf.slot[s];
    st.orig[0]      = src0;
    node->src[0]    = &st.copy[0];
    st.node         = node;
    st.active       = true;
    st.pf           = &pf;
    st.pf_slot      = s;
    st.pf_keep      = more;
    st.pf_stream    = ctx.stream();
    if (!more) {
        ggml_cuda_host_stage_warm(ctx, node, st);  // R247: with the experts of the last part
    }
    return true;
}

// R173: prefetch of the host-resident KV of prompt flash attention, the HIP twin of ggml_vk_kv_prefetch_plan (D158).
// P2b copied a layer's K/V span in line, so a prompt ubatch paid the PCIe copy on top of the compute. Here the copy
// runs on a second stream while the layers before the attention layer compute:
//   - graph start: the first planned layer's span is copied once the earlier work of this device is done;
//   - every SET_ROWS into a planned span waits for that copy and then also writes its rows into the stage, because
//     the copy may have read those host rows before they were written;
//   - after the FA the stage is free and the next layer's span is copied into it.
// One stage (K + V of the largest layer) per device, in place of the pool scratch P2b used. A layer that does not fit
// the pattern keeps the in-line copy, and so does a graph that streams experts from RAM or disk: there the link is
// the limit, and the prefetch gave +1% / -1% for 200 MB of VRAM (Qwen4 Q4, one card). GGML_CUDA_KV_PREFETCH=0: off.
struct ggml_cuda_kv_prefetch_layer {
    const ggml_tensor * fa = nullptr;
    const ggml_tensor * k  = nullptr;
    const ggml_tensor * v  = nullptr;
    size_t v_off      = 0;      // of V in the stage, K is at 0
    int    n_writers  = 0;
    int    n_mirrored = 0;
    bool   waited     = false;  // the compute stream already waits for the copy
};

struct ggml_cuda_kv_prefetch_writer {
    const ggml_tensor * node = nullptr;
    size_t layer     = 0;
    size_t stage_off = 0;
};

struct ggml_cuda_kv_prefetch {
    bool         failed    = false;
    bool         logged    = false;
    cudaStream_t stream    = nullptr;
    char *       stage     = nullptr;
    size_t       size      = 0;
    cudaEvent_t  start     = nullptr;
    cudaEvent_t  ready     = nullptr;
    cudaEvent_t  freed     = nullptr;
    bool         freed_rec = false;
    uint64_t     uses      = 0;  // R216: how often the stage was overwritten or replaced
    // plan of the graph being evaluated
    std::vector<ggml_cuda_kv_prefetch_layer>  layers;
    std::vector<ggml_cuda_kv_prefetch_writer> writers;
    size_t       cur       = 0;
};

static ggml_cuda_kv_prefetch ggml_cuda_kv_prefetches[GGML_CUDA_MAX_DEVICES];

#if defined(GGML_USE_HIP)
static bool ggml_cuda_kv_stream_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);              // runtime_kv_stream.inc
static bool ggml_cuda_kv_stream_has(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// R216: the stage for something else, at least `size` bytes, for work on the stream of ctx between graphs that prefetch. What is
// there is lost when *uses changes. nullptr: no VRAM
static char * ggml_cuda_kv_stage_borrow(ggml_backend_cuda_context & ctx, size_t size, uint64_t * uses) {
    ggml_cuda_kv_prefetch & pf = ggml_cuda_kv_prefetches[ctx.device];
    if (pf.size < size) {
        if (pf.stream != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(pf.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (pf.stage != nullptr) {
            CUDA_CHECK(cudaFree(pf.stage));
        }
        const size_t before = pf.size;
        pf.stage     = nullptr;
        pf.size      = 0;
        pf.freed_rec = false;
        pf.uses++;
        for (const size_t sz : { (size_t) GGML_PAD(size, 1 << 20), before }) {
            if (sz > 0 && cudaMalloc((void **) &pf.stage, sz) == cudaSuccess) {
                pf.size = sz;
                break;
            }
            (void) cudaGetLastError();
            pf.stage = nullptr;
        }
        if (pf.size < size) {
            return nullptr;
        }
    }
    *uses = pf.uses;
    return pf.stage;
}
#endif

// bytes from the start of a host KV view to the end of its parent (the layer's whole cache)
static size_t ggml_cuda_host_view_room(const ggml_tensor * t) {
    const size_t n = ggml_nbytes(t);
    if (t->view_src == nullptr || (const char *) t->data < (const char *) t->view_src->data) {
        return n;
    }
    const size_t off    = (size_t) ((const char *) t->data - (const char *) t->view_src->data);
    const size_t parent = ggml_nbytes(t->view_src);
    return off < parent ? std::max(n, parent - off) : n;
}

static void ggml_cuda_kv_prefetch_issue(ggml_cuda_kv_prefetch & pf) {
    const ggml_cuda_kv_prefetch_layer & l = pf.layers[pf.cur];
    pf.uses++;
    if (pf.freed_rec) {
        CUDA_CHECK(cudaStreamWaitEvent(pf.stream, pf.freed, 0));
    }
    CUDA_CHECK(cudaMemcpyAsync(pf.stage,           l.k->data, ggml_nbytes(l.k), cudaMemcpyHostToDevice, pf.stream));
    CUDA_CHECK(cudaMemcpyAsync(pf.stage + l.v_off, l.v->data, ggml_nbytes(l.v), cudaMemcpyHostToDevice, pf.stream));
    CUDA_CHECK(cudaEventRecord(pf.ready, pf.stream));
}

// finds the layers of this graph and starts the first copy; called before anything of the graph is launched
static void ggml_cuda_kv_prefetch_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_KV_PREFETCH");
        return v == nullptr || atoi(v) != 0;
    }();
    ggml_cuda_kv_prefetch & pf = ggml_cuda_kv_prefetches[ctx.device];
    pf.layers.clear();
    pf.writers.clear();
    pf.cur = 0;
    const int64_t min_tokens = ggml_cuda_host_stage_min_tokens();
#if defined(GGML_USE_HIP)
    if (ggml_cuda_kv_stream_plan(ctx, cgraph)) {
        return;  // R220
    }
#endif
    // an expert ring on this device: part of a split graph may hold no expert node, the link is busy all the same
    // (R173 section 3s: next to a ring of three slots it gave nothing either, and next to four it spilled VRAM)
    if (!enabled || pf.failed || min_tokens <= 0 || ggml_cuda_expert_prefetches[ctx.device].used) {
        return;
    }

    constexpr size_t align = 256;
    std::vector<int> host_writers;  // nodes of this graph that write host-direct memory
    size_t need    = 0;
    int    prev_fa = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) || node->op == GGML_OP_NONE ||
                node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (ggml_cuda_prefetch_candidate(node, min_tokens)) {
            pf.layers.clear();
            pf.writers.clear();
            return;
        }
        if (ggml_cuda_tensor_is_host_direct(node)) {
            host_writers.push_back(i);
            continue;
        }
        if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_host_stage_fa_whole(node, min_tokens)) {
            continue;
        }
#if defined(GGML_USE_HIP)
        if (ggml_cuda_kvg_layer(ctx, node) >= 0) {
            continue;  // R215
        }
#endif
        const ggml_tensor * kv[2] = { node->src[1], node->src[2] };
        bool ok = kv[0] != nullptr && kv[1] != nullptr && ggml_cuda_tensor_is_host_direct(kv[0]) && ggml_cuda_tensor_is_host_direct(kv[1]);
        for (int j = 0; j < GGML_MAX_SRC && ok; j++) {
            const ggml_tensor * s = node->src[j];
            ok = s == nullptr || j == 1 || j == 2 || !(ggml_cuda_tensor_is_host_direct(s) || ggml_cuda_tensor_is_disk(s));
        }
        if (!ok) {
            continue;
        }
        const size_t room[2] = { GGML_PAD(ggml_cuda_host_view_room(kv[0]), align), GGML_PAD(ggml_cuda_host_view_room(kv[1]), align) };

        ggml_cuda_kv_prefetch_layer l;
        l.fa    = node;
        l.k     = kv[0];
        l.v     = kv[1];
        l.v_off = room[0];
        std::vector<ggml_cuda_kv_prefetch_writer> lw;
        for (size_t w = 0; w < host_writers.size() && ok; w++) {
            const ggml_tensor * n  = cgraph->nodes[host_writers[w]];
            const char *        d0 = (const char *) n->data;
            for (int s = 0; s < 2 && ok; s++) {
                const char * b0 = (const char *) kv[s]->data;
                if (d0 >= b0 + ggml_nbytes(kv[s]) || b0 >= d0 + ggml_nbytes(n)) {
                    continue;
                }
                // the mirror write has to come after the previous layer's FA and to stay inside the stage
                ok = n->op == GGML_OP_SET_ROWS && host_writers[w] > prev_fa && d0 >= b0 &&
                     (size_t) (d0 - b0) + ggml_nbytes(n) <= room[s];
                if (ok) {
                    lw.push_back({ n, pf.layers.size(), (size_t) (d0 - b0) + (s == 1 ? l.v_off : 0) });
                }
            }
        }
        if (!ok || lw.empty()) {  // no write of this layer in the graph: not the known pattern, copy in line
            continue;
        }
        l.n_writers = (int) lw.size();
        need = std::max(need, room[0] + room[1]);
        pf.writers.insert(pf.writers.end(), lw.begin(), lw.end());
        pf.layers.push_back(l);
        prev_fa = i;
    }
    if (pf.layers.empty()) {
        return;
    }

    if (pf.stream == nullptr) {
        pf.stream = ggml_cuda_stream_apart({ ctx.stream() });
        CUDA_CHECK(cudaEventCreateWithFlags(&pf.start, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pf.ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pf.freed, cudaEventDisableTiming));
    }
    if (pf.size < need) {
        // grow: nothing may still use the old stage
        CUDA_CHECK(cudaStreamSynchronize(pf.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (pf.stage != nullptr) {
            CUDA_CHECK(cudaFree(pf.stage));
            pf.stage = nullptr;
        }
        pf.size      = 0;
        pf.freed_rec = false;
        pf.uses++;
        const size_t sz = GGML_PAD(need, 1 << 20);
        if (cudaMalloc((void **) &pf.stage, sz) != cudaSuccess) {
            (void) cudaGetLastError();
            pf.stage  = nullptr;
            pf.failed = true;
            pf.layers.clear();
            pf.writers.clear();
            GGML_LOG_WARN("%s: device %d: no VRAM for the KV prefetch stage (%.1f MiB), copies stay in line\n",
                    __func__, ctx.device, sz / 1024.0 / 1024.0);
            return;
        }
        pf.size = sz;
    }
    if (!pf.logged) {
        pf.logged = true;
        GGML_LOG_INFO("%s: device %d: KV prefetch of %zu layers, %zu SET_ROWS mirrors, stage %.1f MiB\n", __func__, ctx.device,
                pf.layers.size(), pf.writers.size(), pf.size / 1024.0 / 1024.0);
    }

    // earlier graphs of this device may still be writing the host KV
    CUDA_CHECK(cudaEventRecord(pf.start, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(pf.stream, pf.start, 0));
    ggml_cuda_kv_prefetch_issue(pf);
}

static void ggml_cuda_kv_prefetch_wait(ggml_backend_cuda_context & ctx, ggml_cuda_kv_prefetch & pf, ggml_cuda_kv_prefetch_layer & l) {
    if (!l.waited) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), pf.ready, 0));
        l.waited = true;
    }
}

// after a SET_ROWS into host memory: the same rows into the stage of the layer being prefetched
static void ggml_cuda_kv_prefetch_mirror(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_kv_prefetch & pf = ggml_cuda_kv_prefetches[ctx.device];
    if (pf.cur >= pf.layers.size()) {
        return;
    }
    for (const auto & w : pf.writers) {
        if (w.node != node || w.layer != pf.cur) {
            continue;
        }
        ggml_cuda_kv_prefetch_layer & l = pf.layers[w.layer];
        ggml_cuda_kv_prefetch_wait(ctx, pf, l);
        ggml_tensor m = *node;
        m.data = pf.stage + w.stage_off;
        ggml_cuda_op_set_rows(ctx, &m);
        l.n_mirrored++;
    }
}

static bool ggml_cuda_kv_prefetch_take(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_cuda_host_stage & st) {
    ggml_cuda_kv_prefetch & pf = ggml_cuda_kv_prefetches[ctx.device];
    if (pf.cur >= pf.layers.size() || pf.layers[pf.cur].fa != node) {
        return false;
    }
    ggml_cuda_kv_prefetch_layer & l = pf.layers[pf.cur];
    ggml_cuda_kv_prefetch_wait(ctx, pf, l);
    if (l.n_mirrored != l.n_writers) {
        // a write went through a fused kernel, so the stage misses rows: this graph goes on with in-line copies
        GGML_LOG_DEBUG("%s: %s: %d of %d KV writes mirrored, copying in line\n", __func__, node->name, l.n_mirrored, l.n_writers);
        pf.layers.clear();
        pf.writers.clear();
        return false;
    }
    for (int j = 1; j <= 2; j++) {
        st.copy[j]      = *node->src[j];
        st.copy[j].data = pf.stage + (j == 2 ? l.v_off : 0);
        st.orig[j]      = node->src[j];
        node->src[j]    = &st.copy[j];
    }
    st.node      = node;
    st.active    = true;
    st.kvpf      = &pf;
    st.pf_stream = ctx.stream();
    return true;
}

// R173 section 3s: a staged K/V span kept for the next flash attention node that reads the same one (the twin of
// D159's kv_stage_valid on Vulkan). With ubatch 4096 the QSA attention of a layer runs as four 1024-query slices over
// the same K and V, and each slice copied the whole span from RAM again, in line and behind the expert copies queued
// on the link: 4 x 59 MB per layer at 57K, and the GPU idle for 20-26 ms before every slice. The owner lives for one
// pass over the graph. GGML_CUDA_KV_STAGE_REUSE=0: every node copies.
struct ggml_cuda_kv_stage_keep {
    ggml_cuda_pool_alloc<char> buf;
    cudaStream_t stream = nullptr;
    const void * k      = nullptr;
    const void * v      = nullptr;
    size_t       k_size = 0;
    size_t       v_size = 0;
    size_t       v_off  = 0;

    void release() {
        if (buf.ptr != nullptr) {
            buf.pool->free(buf.ptr, buf.actual_size);
            buf.ptr = nullptr;
        }
    }
};

// K and V are the only sources of this node in host or disk memory
static bool ggml_cuda_kv_stage_only_kv(const ggml_tensor * node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_tensor_is_host_direct(node->src[1]) ||
            !ggml_cuda_tensor_is_host_direct(node->src[2])) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = node->src[j];
        if (j != 1 && j != 2 && s != nullptr && (ggml_cuda_tensor_is_host_direct(s) || ggml_cuda_tensor_is_disk(s))) {
            return false;
        }
    }
    return true;
}

// the next flash attention of the graph reads the K/V spans of node i, and nothing writes host memory before it
static bool ggml_cuda_kv_stage_next_same(const ggml_cgraph * cgraph, int i, const ggml_tensor * k, const ggml_tensor * v) {
    for (int j = i + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            return (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_cuda_kv_stage_only_kv(n) &&
                   n->src[1]->data == k->data && ggml_nbytes(n->src[1]) == ggml_nbytes(k) &&
                   n->src[2]->data == v->data && ggml_nbytes(n->src[2]) == ggml_nbytes(v);
        }
        if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
                n->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (ggml_cuda_tensor_is_host_direct(n)) {
            return false;
        }
    }
    return false;
}

static bool ggml_cuda_host_stage_begin(ggml_backend_cuda_context & ctx, ggml_tensor * node, ggml_cuda_host_stage & st,
        const ggml_cgraph * cgraph = nullptr, int node_idx = -1, ggml_cuda_kv_stage_keep * keep = nullptr) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_kvg_layer(ctx, node) >= 0) {
        return false;  // R215: reads a few cells of the KV in RAM, not all of it
    }
    if (ggml_cuda_kv_stream_has(ctx, node)) {
        return false;  // R220: the node takes its cells piece by piece
    }
#endif
    const int64_t min_tokens = ggml_cuda_host_stage_min_tokens();
    // R173 P4: a node reading a disk-tier tensor is always staged, whatever the settings: its address is not readable
    const bool disk = ggml_cuda_node_reads_disk(node);
    if (min_tokens <= 0 && !disk) {
        return false;
    }
    if (!ggml_cuda_host_stage_whole(node, min_tokens)) {
        if (ggml_cuda_host_stage_gather_experts(ctx, node, st)) {
            return true;
        }
        if (!disk) {
            return false;
        }
    }

    if (ggml_cuda_kv_prefetch_take(ctx, node, st)) {
        return true;
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        // the warm-up below creates the caches of this layer: link them while the nodes still name their own tensors
        std::vector<ggml_tensor *>            nodes;
        std::vector<ggml_cuda_expert_cache *> caches;
        ggml_cuda_expert_group_get(ctx, cgraph, node_idx, nodes, caches);
    }
    if (ggml_cuda_host_stage_prefetched(ctx, cgraph, node_idx, node, st, min_tokens)) {
        return true;
    }

    static const bool kv_reuse = [] {
        const char * v = getenv("GGML_CUDA_KV_STAGE_REUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    const bool keepable = kv_reuse && keep != nullptr && cgraph != nullptr && ggml_cuda_kv_stage_only_kv(node);
    if (keepable) {
        const ggml_tensor * k = node->src[1];
        const ggml_tensor * v = node->src[2];
        if (keep->buf.ptr != nullptr && keep->stream == ctx.stream() && keep->k == k->data && keep->v == v->data &&
                keep->k_size == ggml_nbytes(k) && keep->v_size == ggml_nbytes(v)) {
            for (int j = 1; j <= 2; j++) {
                st.copy[j]      = *node->src[j];
                st.copy[j].data = keep->buf.ptr + (j == 2 ? keep->v_off : 0);
                st.orig[j]      = node->src[j];
            }
            if (!ggml_cuda_kv_stage_next_same(cgraph, node_idx, k, v)) {
                // last reader: the copy goes back to the pool with this node
                st.buf.pool        = keep->buf.pool;
                st.buf.ptr         = keep->buf.ptr;
                st.buf.actual_size = keep->buf.actual_size;
                keep->buf.ptr      = nullptr;
            }
            node->src[1] = &st.copy[1];
            node->src[2] = &st.copy[2];
            st.node      = node;
            st.active    = true;
            return true;
        }
        keep->release();
    }

    // R173 P6: the pool is asked for the most a source can span, not for this node's span. The K and V views of
    // the host KV grow by one ubatch of cells per prompt ubatch, each a few MiB more than the 5% look-ahead of the
    // legacy pool, so it allocated a new scratch at every ubatch and kept all the smaller ones: 326 MiB per card
    // (73 MiB active) at the 64K prompt of Qwen4 Q6 with the KV in RAM, and on Windows HIP never handed back.
    // A view now reserves its parent from its start (the layer's whole cache), so one scratch serves every ubatch.
    constexpr size_t align = 256;
    const bool is_mm = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
    const size_t row_pad = is_mm ? ggml_cuda_host_stage_row_pad(node->src[0]) : 0;  // of src0 only
    size_t total   = 0;
    size_t reserve = 0;
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * src = node->src[j];
        if (src && (ggml_cuda_tensor_is_host_direct(src) || ggml_cuda_tensor_is_disk(src))) {
            const size_t n    = ggml_nbytes(src);
            const size_t span = ggml_cuda_tensor_is_disk(src) ? n : ggml_cuda_host_view_room(src);
            const size_t pad  = j == 0 ? row_pad : 0;
            total   += GGML_PAD(n + pad, align);
            reserve += GGML_PAD(span + pad, align);
        }
    }
    if (total == 0) {
        return false;
    }

    st.buf.pool = &ctx.pool();
    char * base = st.buf.alloc(reserve);
    size_t off  = 0;
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        ggml_tensor * src = node->src[j];
        if (!src) {
            continue;
        }
        // ggml_nbytes is the span of a strided view, so copying it keeps every stride valid
        const size_t n = ggml_nbytes(src);
        if (ggml_cuda_tensor_is_disk(src)) {
            // the whole tensor from its file into the pinned staging buffer, then into the scratch; both steps are
            // stream-ordered, so the next read into the same staging waits for this copy
            ggml_cuda_disk_source * s = src->view_src == nullptr ? ggml_cuda_disk_source_get(src->data) : nullptr;
            if (s == nullptr || s->size != n) {
                GGML_ABORT("ggml_cuda: disk tier: %s is not a whole registered tensor", src->name);
            }
            s->dst = ggml_cuda_disk_stage_get(ctx.device);
            CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), ggml_cuda_disk_read_whole_cb, s));
            CUDA_CHECK(cudaMemcpyAsync(base + off, s->dst, n, cudaMemcpyHostToDevice, ctx.stream()));
        } else if (ggml_cuda_tensor_is_host_direct(src)) {
            CUDA_CHECK(cudaMemcpyAsync(base + off, src->data, n, cudaMemcpyHostToDevice, ctx.stream()));
        } else {
            continue;
        }
        st.copy[j]      = *src;
        st.copy[j].data = base + off;
        st.orig[j]      = src;
        node->src[j]    = &st.copy[j];
        const size_t pad = j == 0 ? row_pad : 0;
        if (pad > 0) {
            CUDA_CHECK(cudaMemsetAsync(base + off + n, 0, pad, ctx.stream()));
        }
        off += GGML_PAD(n + pad, align);
    }
    if (keepable && ggml_cuda_kv_stage_next_same(cgraph, node_idx, st.orig[1], st.orig[2])) {
        keep->stream          = ctx.stream();
        keep->k               = st.orig[1]->data;
        keep->v               = st.orig[2]->data;
        keep->k_size          = ggml_nbytes(st.orig[1]);
        keep->v_size          = ggml_nbytes(st.orig[2]);
        keep->v_off           = (size_t) ((const char *) st.copy[2].data - base);
        keep->buf.pool        = st.buf.pool;
        keep->buf.ptr         = st.buf.ptr;
        keep->buf.actual_size = st.buf.actual_size;
        st.buf.ptr            = nullptr;
    }
    st.node   = node;
    st.active = true;
    ggml_cuda_host_stage_warm(ctx, node, st);
    return true;
}

static void ggml_cuda_host_stage_end(ggml_cuda_host_stage & st) {
    if (!st.active) {
        return;
    }
    if (st.pf != nullptr) {
        // the slot may be refilled once the node (and the warm-up reading it) has run
        if (!st.pf_keep) {
            CUDA_CHECK(cudaEventRecord(st.pf->freed[st.pf_slot], st.pf_stream));
            st.pf->freed_rec[st.pf_slot] = true;
            st.pf->n_held--;
        }
        st.pf = nullptr;
    }
    if (st.kvpf != nullptr) {
        ggml_cuda_kv_prefetch & pf = *st.kvpf;
        CUDA_CHECK(cudaEventRecord(pf.freed, st.pf_stream));
        pf.freed_rec = true;
        if (++pf.cur < pf.layers.size()) {
            ggml_cuda_kv_prefetch_issue(pf);
        }
        st.kvpf = nullptr;
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        if (st.orig[j]) {
            st.node->src[j] = st.orig[j];
        }
    }
    st.active = false;
}

// R242: a short prompt batch of NemoChonk whose experts the caches cannot serve: the first layers behind a full batch, whose experts are on
// their way through the ring already, and layers with fewer than 16 slots. The tensors come through the ring, with the arithmetic of
// ggml_cuda_lmoe_prompt_run on all experts: only the time of a layer depends on the state of the caches, not its bits
#if defined(GGML_USE_HIP)
static bool ggml_cuda_lmoe_prompt_whole(ggml_backend_cuda_context & ctx, const ggml_lmoe_call & c, ggml_cgraph * cgraph, int i, int i_down) {
    using P = ggml_cuda_lmoe_prompt;
    ggml_tensor * up   = cgraph->nodes[i];
    ggml_tensor * down = cgraph->nodes[i_down];
    // the outputs of up and down are the scratch, as there
    const char * h0 = (const char *) up->data, * o0 = (const char *) down->data, * d0 = c.dst;
    const size_t n_h = ggml_nbytes(up), n_o = ggml_nbytes(down), n_d = c.dst_stride * c.n_tok;
    const int64_t min_tokens = ggml_cuda_host_stage_min_tokens();
    if (!ggml_cuda_host_stage_whole(up, min_tokens) || !ggml_cuda_host_stage_whole(down, min_tokens) || !ggml_is_contiguous(up) || !ggml_is_contiguous(down) ||
            (h0 < o0 + n_o && o0 < h0 + n_h) || (o0 < d0 + n_d && d0 < o0 + n_o)) {
        return false;
    }
    ggml_cuda_lmoe * f = ggml_cuda_lmoe_get(ctx);
    if (!f->prompt) {
        f->prompt = std::make_shared<P>();
    }
    P & p = *f->prompt;
    const cudaStream_t card = ctx.stream();
    const int n_exp = (int) up->src[0]->ne[2];
    const int n_in  = c.n_used * c.n_tok;
    GGML_ASSERT(!p.open);
    CUDA_CHECK(cudaStreamSynchronize(card));  // the lists of the layer before
    p.reserve(c.n_tok, n_in, n_exp, P::SMALL);
    int32_t * const ids   = (int32_t *) (p.x8 + (size_t) c.n_tok * GGML_LMOE_NG_IN);
    int32_t * const h_ids = (int32_t *) (p.h_x8 + (size_t) c.n_tok * GGML_LMOE_NG_IN);
    ggml_lmoe_prompt_prep(c, p.x, p.x8, ids, p.w, card);
    CUDA_CHECK(cudaMemcpyAsync(h_ids, ids, sizeof(int32_t) * n_in, cudaMemcpyDeviceToHost, card));
    CUDA_CHECK(cudaStreamSynchronize(card));

    std::vector<int32_t> first(n_exp + 1, 0), pairs(n_in);
    for (int k = 0; k < n_in; k++) {
        GGML_ASSERT(h_ids[k] >= 0 && h_ids[k] < n_exp);
        first[h_ids[k] + 1]++;
        p.h_loc[k] = -1;
    }
    for (int e = 0; e < n_exp; e++) {
        first[e + 1] += first[e];
    }
    std::vector<int32_t> at(first.begin(), first.end() - 1);
    for (int k = 0; k < n_in; k++) {
        pairs[at[h_ids[k]]++] = k;
    }
    int n_tiles = 0;
    for (int e = 0; e < n_exp; e++) {
        for (int b = first[e]; b < first[e + 1]; b += GGML_LMOE_TILE) {
            ggml_lmoe_tile & t = p.h_tiles[n_tiles++];
            t.slot = e;
            t.n    = std::min(GGML_LMOE_TILE, first[e + 1] - b);
            memcpy(t.pair, pairs.data() + b, t.n * sizeof(int32_t));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(p.tiles, p.h_tiles, std::max(n_tiles * sizeof(ggml_lmoe_tile), P::SMALL), cudaMemcpyHostToDevice, card));

    ggml_cuda_host_stage st[2];
    ggml_cuda_host_stage_begin(ctx, up,   st[0], cgraph, i);
    ggml_cuda_host_stage_begin(ctx, down, st[1], cgraph, i_down);
    GGML_ASSERT(st[0].active && st[1].active);
    ggml_lmoe_weights w;
    w.up          = (const char *) up->src[0]->data;
    w.down        = (const char *) down->src[0]->data;
    w.stride_up   = up->src[0]->nb[2];
    w.stride_down = down->src[0]->nb[2];
    ggml_lmoe_prompt_tiles(w, c, p.tiles, 0, n_tiles, {}, p.x, (ggml_lmoe_block *) up->data, (float *) down->data, card);
    ggml_lmoe_prompt_sum(c, p.h_loc, p.w, (const float *) down->data, p.rows, card);
    ggml_cuda_host_stage_end(st[0]);
    ggml_cuda_host_stage_end(st[1]);
    ggml_cuda_fusion_trace("LATENT_MOE_WHOLE");
    return true;
}
#endif

// R196: MUL_MAT_ID(gate), MUL_MAT_ID(up) -> SWIGLU -> MUL_MAT_ID(down) -> MUL(router weights) -> S VIEWs -> S-1 ADDs of a
// prompt batch with the kernels of moe-prompt.cu. The outputs of the nodes in between, which nobody reads, are their
// scratch. Experts outside VRAM come through the prefetch ring as for single nodes: gate and up wait for each other, so the
// ring keeps one copy less in flight for that moment. Other bits than the single nodes (f16 activations instead of 8 bits).
// GGML_CUDA_MOE_PROMPT=0 turns it off. Returns the number of nodes behind i that are done, 0 = not such a layer.
// R241: the same for the experts of NemoChonk, which have a squared ReLU behind limit*tanh(x/limit) and no gate.
#if defined(GGML_USE_HIP)
static int ggml_cuda_try_moe_prompt(ggml_backend_cuda_context & ctx, ggml_cgraph * cg, int i) {
    // R241: NemoChonk has no gate: MUL_MAT_ID(up) -> SCALE -> TANH -> SCALE -> RELU -> SQR -> MUL_MAT_ID(down) -> ...
    const bool relu   = i + 8 < cg->n_nodes && cg->nodes[i + 1]->op == GGML_OP_SCALE;
    const int  n_act  = relu ? 5 : 1;
    const int  i_down = i + (relu ? 6 : 3);
    if (!ggml_cuda_moe_prompt_enabled() || i_down + 2 >= cg->n_nodes || (!relu && (cg->nodes[i + 1]->op != GGML_OP_MUL_MAT_ID || cg->nodes[i + 2]->op != GGML_OP_GLU)) ||
            cg->nodes[i_down]->op != GGML_OP_MUL_MAT_ID || cg->nodes[i_down + 1]->op != GGML_OP_MUL || ggml_cuda_fusion_skipped("MOE_PROMPT") ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        return 0;
    }
    ggml_tensor * act  = cg->nodes[i_down - 1];  // the activations that down reads
    ggml_tensor * down = cg->nodes[i_down];
    ggml_tensor * mul  = cg->nodes[i_down + 1];
    ggml_tensor * gate = relu ? nullptr : act->src[0];
    ggml_tensor * up   = relu ? cg->nodes[i] : act->src[1];
    ggml_moe_prompt_call c;
    if (down->src[1] != act) {
        return 0;
    }
    if (relu) {
        static const ggml_op chain[5] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
        for (int k = 0; k < n_act; k++) {
            const ggml_tensor * n = cg->nodes[i + 1 + k];
            if (n->op != chain[k] || n->src[0] != cg->nodes[i + k] || n->type != GGML_TYPE_F32 || !ggml_are_same_shape(n, up)) {
                return 0;
            }
        }
        const float down_by = ggml_get_op_params_f32(cg->nodes[i + 1], 0), limit = ggml_get_op_params_f32(cg->nodes[i + 3], 0);
        if (ggml_get_unary_op(cg->nodes[i + 2]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(cg->nodes[i + 4]) != GGML_UNARY_OP_RELU || !(limit > 0.0f) ||
                down_by != 1.0f / limit || ggml_get_op_params_f32(cg->nodes[i + 1], 1) != 0.0f || ggml_get_op_params_f32(cg->nodes[i + 3], 1) != 0.0f) {
            return 0;
        }
        c.relu_limit = limit;
    } else if (!((gate == cg->nodes[i] && up == cg->nodes[i + 1]) || (gate == cg->nodes[i + 1] && up == cg->nodes[i])) ||
            ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(act, 1) != 0) {
        return 0;
    }
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * w   = mul->src[1];
    c.n_embd = (int) up->src[0]->ne[0];
    c.n_ff   = (int) up->src[0]->ne[1];
    c.n_exp  = (int) up->src[0]->ne[2];
    c.n_used = (int) ids->ne[0];
    c.n_tok  = (int) ids->ne[1];
    c.type_ffn  = up->src[0]->type;
    c.type_down = down->src[0]->type;
    const auto exps = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    const int S = c.n_used;
    if (!ggml_moe_prompt_ok(c) || !exps(up->src[0], c.n_embd, c.n_ff, c.n_exp) || !exps(down->src[0], c.n_ff, c.n_embd, c.n_exp) ||
            (gate != nullptr && (gate->src[0]->type != c.type_ffn || !exps(gate->src[0], c.n_embd, c.n_ff, c.n_exp) || gate->src[1] != x || gate->src[2] != ids)) ||
            down->src[2] != ids || ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
            x->type != GGML_TYPE_F32 || x->ne[0] != c.n_embd || x->ne[1] != 1 || x->ne[2] != c.n_tok || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            mul->src[0] != down || w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != S || w->ne[2] != c.n_tok || w->ne[3] != 1) {
        return 0;
    }
    const int i_view = i_down + 2;
    const int count  = i_view - i + S + (S - 1);
    if (i + count > cg->n_nodes) {
        return 0;
    }
    const auto row_shape = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == c.n_embd && t->ne[1] == c.n_tok && ggml_nelements(t) == (int64_t) c.n_embd * c.n_tok;
    };
    std::vector<ggml_op> ops;
    for (int k = i; k < i_view; k++) {
        ops.push_back(cg->nodes[k]->op);
    }
    for (int s = 0; s < S; s++) {
        const ggml_tensor * v = cg->nodes[i_view + s];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul || !row_shape(v) || v->nb[1] != mul->nb[2] || v->view_offs != s * mul->nb[1]) {
            return 0;
        }
        ops.push_back(GGML_OP_VIEW);
    }
    for (int k = 0; k < S - 1; k++) {
        const ggml_tensor * a = cg->nodes[i_view + S + k];
        if (a->op != GGML_OP_ADD || !row_shape(a) || a->src[0] != cg->nodes[k == 0 ? i_view : i_view - 1 + S + k] || a->src[1] != cg->nodes[i_view + 1 + k]) {
            return 0;
        }
        ops.push_back(GGML_OP_ADD);
    }
    const int           out_idx = i + count - 1;
    const ggml_tensor * out     = cg->nodes[out_idx];
    const int64_t       min_tokens = ggml_cuda_host_stage_min_tokens();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    for (ggml_tensor * n : { gate, up, down }) {
        if (n == nullptr) {
            continue;
        }
        // R233: with only the gate experts in RAM as plain CPU tensors the output of the SWIGLU, where h goes, lay on their copy
        if (ggml_cuda_in_compute_buffer(n->src[0])) {
            ggml_cuda_fusion_trace("MOE_PROMPT refused (a copy of the weights)");
            return 0;
        }
        const bool outside = ggml_cuda_tensor_is_host_direct(n->src[0]) || ggml_cuda_tensor_is_disk(n->src[0]);
        if (outside && (cap != cudaStreamCaptureStatusNone || !ggml_cuda_prefetch_candidate(n, min_tokens))) {
            return 0;
        }
    }
    if (!ggml_is_contiguous(out) || !ggml_can_fuse_subgraph(cg, i, count, ops.data(), &out_idx, 1)) {
        return 0;
    }

    // x: the end of the first node's output, which x cannot share. h: the start of the activations, which live until down has
    // run. o: the end of down's output that the result does not touch
    const ggml_moe_prompt_sizes need = ggml_moe_prompt_scratch(c);
    const auto   part  = [](const ggml_tensor * t, bool end, size_t n) {
        const size_t    size = ggml_backend_buft_get_alloc_size(t->buffer->buft, t);  // less than the f32 values: ggml_cuda_moe_hidden_size
        const uintptr_t lo = GGML_PAD((uintptr_t) t->data, 256), hi = ((uintptr_t) t->data + size) & ~(uintptr_t) 255;
        return hi < lo + n ? (char *) nullptr : (char *) (end ? hi - n : lo);
    };
    const auto   apart = [](const void * a, size_t na, const void * b, size_t nb) {
        return (const char *) a + na <= (const char *) b || (const char *) b + nb <= (const char *) a;
    };
    c.sx = part(cg->nodes[i], true, need.x);
    c.sh = part(act, false, need.h);
    c.so = part(down, false, need.o);
    if (c.so != nullptr && !apart(c.so, need.o, out->data, ggml_nbytes(out))) {
        c.so = part(down, true, need.o);
    }
    if (c.sx == nullptr || c.sh == nullptr || c.so == nullptr || !apart(c.sx, need.x, c.sh, need.h) || !apart(c.sx, need.x, x->data, ggml_nbytes(x)) ||
            !apart(c.so, need.o, c.sh, need.h) || !apart(c.so, need.o, out->data, ggml_nbytes(out))) {
        return ggml_cuda_moe_tail_trace("MOE_PROMPT refused (scratch)", up);
    }

    c.x = (const char *) x->data;
    c.x_stride   = x->nb[2];
    c.ids        = (const char *) ids->data;
    c.ids_stride = ids->nb[1];
    c.w = (const char *) w->data;
    c.w_nb0 = w->nb[1];
    c.w_nb1 = w->nb[2];
    c.out        = (char *) out->data;
    c.out_stride = (size_t) c.n_embd * sizeof(float);
    // R253: nb[2] knows nothing of the padded blocks that q3_K has in VRAM; a copy from RAM or the drive has the blocks of the file
    const auto expert_stride = [](const ggml_tensor * t) {
        return ggml_cuda_q3k_padded_storage_tensor_physical(t) ? ggml_cuda_q3k_padded_storage_offset_from_raw(t->nb[2]) : t->nb[2];
    };
    if (relu) {
        ggml_cuda_host_stage st;
        ggml_cuda_host_stage_begin(ctx, up, st, cg, i);
        c.up        = (const char *) up->src[0]->data;
        c.stride_up = up->src[0]->nb[2];
        ggml_moe_prompt_ffn(c, ctx.stream());
        ggml_cuda_host_stage_end(st);
    } else {
        ggml_cuda_host_stage st[2];
        ggml_cuda_host_stage_begin(ctx, cg->nodes[i],     st[0], cg, i);
        ggml_cuda_host_stage_begin(ctx, cg->nodes[i + 1], st[1], cg, i + 1);
        c.gate        = (const char *) gate->src[0]->data;
        c.up          = (const char *) up->src[0]->data;
        c.stride_gate = expert_stride(gate->src[0]);
        c.stride_up   = expert_stride(up->src[0]);
        ggml_moe_prompt_ffn(c, ctx.stream());
        ggml_cuda_host_stage_end(st[0]);
        ggml_cuda_host_stage_end(st[1]);
    }
    {
        ggml_cuda_host_stage st;
        ggml_cuda_host_stage_begin(ctx, down, st, cg, i_down);
        c.down        = (const char *) down->src[0]->data;
        c.stride_down = expert_stride(down->src[0]);
        ggml_moe_prompt_down(c, ctx.stream());
        ggml_cuda_host_stage_end(st);
    }
    ggml_cuda_fusion_trace("MOE_PROMPT");
    return count - 1;
}
#endif

// R172 NS (diagnostic, GGML_R172_NODE_STAMPS=1): per-node GPU time of the captured decode graphs. A 1-thread stamp
// kernel before every launched node adds the wall-clock time since the previous stamp to the previous node's slot,
// in device memory; every 100 replays the host prints the time per token by node class (the ops from one launched
// node to the next, i.e. the fused group), per layer, the top slots and every slot ('seq' lines, read by
// build_logs/r172-rocm/ns_shape.py). Each stamp costs one dependent dispatch and doubles the commands per graph: on
// the second device the runtime's command builder then falls behind near the end of the graph and the last slots
// absorb the wait (R172 section 4o), so trust the first device and the head of the second.
struct r172_ns_state {
    unsigned long long * d = nullptr;  // [0] previous time, [1] previous slot (-2 = none), then per slot: sum, count
    std::vector<int> idx;              // launched node index of each slot
    int n_nodes = 0;
    int evals = 0;
    int captures = 0;
};
static constexpr int r172_ns_max_slots = 8192;
static r172_ns_state r172_ns_states[GGML_CUDA_MAX_DEVICES];
// GGML_R172_NODE_STAMPS=2: a stamp waits for the node before it, so a slot holds the whole time of its node. With 1 it
// waits for its last workgroup to start only, and the tail of a long kernel shows up in a later slot
static int r172_ns_enabled() {
    static const int e = getenv("GGML_R172_NODE_STAMPS") != nullptr ? std::max(1, atoi(getenv("GGML_R172_NODE_STAMPS"))) : 0;
    return e;
}
// dep (PP mode): a pointer into the compute buffer, unused by the kernel. clr's memory-dependency tracking sees the
// allocation among the kernel arguments and puts a barrier before the stamp, so it fires only after the previous
// node has finished (without it the stamp only waits for the previous node's last workgroup to be dispatched).
__global__ static void k_r172_ns(unsigned long long * st, int slot, const void * dep) {
    GGML_UNUSED(dep);
    if (threadIdx.x != 0) {
        return;
    }
    const unsigned long long t = wall_clock64();
    const long long p = (long long) st[1];
    if (p >= 0) {
        st[2 + 2 * p] += t - st[0];
        st[3 + 2 * p] += 1;
    }
    st[0] = t;
    st[1] = (unsigned long long) (long long) slot;
}
static void r172_ns_prepare(ggml_backend_cuda_context * ctx, int n_nodes) {
    r172_ns_state & s = r172_ns_states[ctx->device];
    const size_t bytes = (2 + 2 * (size_t) r172_ns_max_slots) * sizeof(unsigned long long);
    s.captures++;
    s.idx.clear();
    if (s.d != nullptr && s.n_nodes == n_nodes) {
        return;  // same graph shape: keep accumulating
    }
    if (s.d == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &s.d, bytes));
    }
    std::vector<unsigned long long> init(2 + 2 * (size_t) r172_ns_max_slots, 0);
    init[1] = (unsigned long long) (long long) -2;
    CUDA_CHECK(cudaMemcpy(s.d, init.data(), bytes, cudaMemcpyHostToDevice));
    s.n_nodes = n_nodes;
    s.evals = 0;
}
static void r172_ns_stamp(ggml_backend_cuda_context * ctx, int node_idx, const void * dep = nullptr) {
    r172_ns_state & s = r172_ns_states[ctx->device];
    if (s.d == nullptr || (int) s.idx.size() >= r172_ns_max_slots - 1) {
        return;
    }
    const int slot = node_idx < 0 ? -2 : (int) s.idx.size();
    if (node_idx >= 0) {
        s.idx.push_back(node_idx);
    }
    k_r172_ns<<<1, 32, 0, ctx->stream()>>>(s.d, slot, dep);
}
static bool r172_ns_capturing = false;  // the graph loop puts stamps between its nodes now
static void ggml_cuda_rows_stamp(ggml_backend_cuda_context * ctx, int i) {
    if (r172_ns_capturing) {
        r172_ns_stamp(ctx, i, ctx->q8_cgraph != nullptr && r172_ns_enabled() > 1 ? ctx->q8_cgraph->nodes[i]->data : nullptr);
    }
}
// R172 PP (diagnostic, GGML_R172_PP_STAMPS=N): the same stamps on the graphs that are not captured (the prompt
// ubatches). Every evaluation is read back and summed per op class (the launched group, matmul source types); every
// N evaluations per device the host prints the totals ('R172 PP dev=D' lines).
static int r172_pp_every() {
    static const int n = getenv("GGML_R172_PP_STAMPS") != nullptr ? std::max(1, atoi(getenv("GGML_R172_PP_STAMPS"))) : 0;
    return n;
}
struct r172_pp_acc {
    std::map<std::string, std::pair<double, long long>> by_cls;
    double total = 0.0;
    int    evals = 0;
};
static r172_pp_acc r172_pp_accs[GGML_CUDA_MAX_DEVICES];
static void r172_pp_begin(ggml_backend_cuda_context * ctx) {
    r172_ns_state & s = r172_ns_states[ctx->device];
    const size_t bytes = (2 + 2 * (size_t) r172_ns_max_slots) * sizeof(unsigned long long);
    if (s.d == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &s.d, bytes));
    }
    static std::vector<unsigned long long> init;
    if (init.empty()) {
        init.assign(2 + 2 * (size_t) r172_ns_max_slots, 0);
        init[1] = (unsigned long long) (long long) -2;
    }
    CUDA_CHECK(cudaMemcpy(s.d, init.data(), bytes, cudaMemcpyHostToDevice));
    s.idx.clear();
    s.n_nodes = -1;  // not a captured graph: r172_ns_report ignores it
}
static void r172_pp_end(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph) {
    r172_ns_state & s = r172_ns_states[ctx->device];
    if (s.d == nullptr || s.idx.empty()) {
        return;
    }
    const size_t n = 2 + 2 * s.idx.size();
    std::vector<unsigned long long> h(n);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    CUDA_CHECK(cudaMemcpy(h.data(), s.d, n * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    r172_pp_acc & a = r172_pp_accs[ctx->device];
    for (size_t k = 0; k < s.idx.size(); ++k) {
        if (h[3 + 2 * k] == 0) {
            continue;
        }
        const double us = (double) h[2 + 2 * k] / 100.0;  // 100 MHz wall clock
        const int end = k + 1 < s.idx.size() ? s.idx[k + 1] : cgraph->n_nodes;
        std::string cls;
        for (int j = s.idx[k]; j < end; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                    t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (!cls.empty()) {
                cls += "+";
            }
            cls += ggml_op_desc(t);
            if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] != nullptr) {
                cls += ":";
                cls += ggml_type_name(t->src[0]->type);
                char buf[32];
                snprintf(buf, sizeof(buf), "[%lldx%lld]", (long long) t->src[0]->ne[0], (long long) t->src[0]->ne[1]);
                cls += buf;
            }
        }
        // the first node's name without its layer suffix
        std::string nm = cgraph->nodes[s.idx[k]]->name;
        const size_t dash = nm.rfind('-');
        if (dash != std::string::npos && dash + 1 < nm.size() && isdigit((unsigned char) nm[dash + 1])) {
            nm.resize(dash);
        }
        cls += "  {" + nm + "}";
        auto & e = a.by_cls[cls];
        e.first  += us;
        e.second += 1;
        a.total  += us;
    }
    s.idx.clear();
    if (++a.evals % r172_pp_every() != 0) {
        return;
    }
    std::vector<std::pair<std::string, std::pair<double, long long>>> v(a.by_cls.begin(), a.by_cls.end());
    std::sort(v.begin(), v.end(), [](const auto & x, const auto & y) { return x.second.first > y.second.first; });
    GGML_LOG_INFO("R172 PP dev=%d evals=%d total=%.1f ms\n", ctx->device, a.evals, a.total / 1000.0);
    for (const auto & e : v) {
        GGML_LOG_INFO("R172 PP dev=%d cls %9.1f us %6lld x %8.2f us  %s\n", ctx->device, e.second.first, e.second.second,
                      e.second.first / (double) e.second.second, e.first.c_str());
    }
}

static void r172_ns_report(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph) {
    r172_ns_state & s = r172_ns_states[ctx->device];
    if (s.d == nullptr || s.idx.empty() || cgraph->n_nodes != s.n_nodes || ++s.evals % 100 != 0) {
        return;
    }
    const size_t n = 2 + 2 * s.idx.size();
    std::vector<unsigned long long> h(n);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    CUDA_CHECK(cudaMemcpy(h.data(), s.d, n * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    std::map<std::string, std::pair<double, int>> by_cls;
    std::map<int, double> by_layer;
    double total = 0.0;
    for (size_t k = 0; k < s.idx.size(); ++k) {
        const unsigned long long cnt = h[3 + 2 * k];
        if (cnt == 0) {
            continue;
        }
        const double us = (double) h[2 + 2 * k] / (double) cnt / 100.0;  // 100 MHz wall clock
        const int end = k + 1 < s.idx.size() ? s.idx[k + 1] : cgraph->n_nodes;
        std::string cls;
        for (int j = s.idx[k]; j < end; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                    t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (!cls.empty()) {
                cls += "+";
            }
            cls += ggml_op_desc(t);
        }
        auto & e = by_cls[cls];
        e.first += us;
        e.second += 1;
        total += us;
        const char * dash = strrchr(cgraph->nodes[s.idx[k]]->name, '-');
        by_layer[dash ? atoi(dash + 1) : -1] += us;
    }
    std::vector<std::pair<std::string, std::pair<double, int>>> v(by_cls.begin(), by_cls.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
    GGML_LOG_INFO("R172 NS dev=%d evals=%d captures=%d slots=%zu total=%.1f us per token\n", ctx->device, s.evals, s.captures, s.idx.size(), total);
    for (const auto & e : v) {
        GGML_LOG_INFO("R172 NS dev=%d cls %8.1f us %4d x %6.2f us  %s\n", ctx->device, e.second.first, e.second.second,
                      e.second.first / e.second.second, e.first.c_str());
    }
    std::string layers;
    for (const auto & e : by_layer) {
        char buf[48];
        snprintf(buf, sizeof(buf), " %d:%.0f", e.first, e.second);
        layers += buf;
    }
    GGML_LOG_INFO("R172 NS dev=%d layers%s\n", ctx->device, layers.c_str());
    std::vector<std::pair<double, int>> top;
    for (size_t k = 0; k < s.idx.size(); ++k) {
        const unsigned long long cnt = h[3 + 2 * k];
        if (cnt != 0) {
            top.push_back({ (double) h[2 + 2 * k] / (double) cnt / 100.0, (int) k });
        }
    }
    std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    for (size_t k = 0; k < s.idx.size(); ++k) {
        const unsigned long long cnt = h[3 + 2 * k];
        const double us = cnt ? (double) h[2 + 2 * k] / (double) cnt / 100.0 : -1.0;
        const int end = k + 1 < s.idx.size() ? s.idx[k + 1] : cgraph->n_nodes;
        std::string desc;
        for (int j = s.idx[k]; j < end; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                    t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            const ggml_tensor * a = t->src[0];
            const ggml_tensor * b = t->src[1];
            char buf[256];
            snprintf(buf, sizeof(buf), "|%s;%s;%s;%lld;%lld;%lld", ggml_op_desc(t), t->name, a ? ggml_type_name(a->type) : "-",
                     (long long) t->ne[0], (long long) t->ne[1], (long long) (b ? b->ne[0] : (a ? a->ne[0] : 0)));
            desc += buf;
        }
        GGML_LOG_INFO("R172 NS dev=%d seq %zu %.3f %s\n", ctx->device, k, us, desc.c_str());
    }
    for (size_t r = 0; r < top.size() && r < 40; ++r) {
        const int k = top[r].second;
        const ggml_tensor * t = cgraph->nodes[s.idx[k]];
        const ggml_tensor * s0 = t->src[0];
        GGML_LOG_INFO("R172 NS dev=%d top slot=%d node=%d %.2f us %s %s ne=%lld,%lld src0=%s type=%s\n", ctx->device, k, s.idx[k],
                      top[r].first, ggml_op_desc(t), t->name, (long long) t->ne[0], (long long) t->ne[1],
                      s0 ? s0->name : "-", s0 ? ggml_type_name(s0->type) : "-");
    }
}

// R173 diagnostics: GGML_CUDA_NODE_HASH=<file prefix> writes a 64-bit hash of the output of every launched node (and of
// the uploaded inputs it reads) of the graphs that are not captured, to find the first node that differs between two
// identical requests. Hashed on the GPU in stream order; the host reads the hashes back only at the next captured graph
// or when the buffer is full, so the timing between graphs stays close to a normal run.
__global__ static void k_node_hash(const uint32_t * __restrict__ x, const int64_t n, unsigned long long * out) {
    unsigned long long h = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        unsigned long long v = (unsigned long long) x[i] ^ ((unsigned long long) i << 32);
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        h += v ^ (v >> 31);
    }
    atomicAdd(out, h);
}

struct ggml_cuda_node_hash_state {
    static constexpr size_t capacity = 1u << 20;
    unsigned long long * slots = nullptr;
    std::vector<std::string> recs;  // one line per used slot, without the hash
    std::vector<const ggml_tensor *> seen;  // inputs already hashed in this graph
    uint64_t graph = 0;
};
static ggml_cuda_node_hash_state ggml_cuda_node_hash_states[GGML_CUDA_MAX_DEVICES];

static const char * ggml_cuda_node_hash_prefix() {
    static const char * p = getenv("GGML_CUDA_NODE_HASH");
    return p;
}

static void ggml_cuda_node_hash_flush(ggml_backend_cuda_context * ctx) {
    ggml_cuda_node_hash_state & s = ggml_cuda_node_hash_states[ctx->device];
    if (s.recs.empty()) {
        return;
    }
    std::vector<unsigned long long> h(s.recs.size());
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    CUDA_CHECK(cudaMemcpy(h.data(), s.slots, h.size() * sizeof(h[0]), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemsetAsync(s.slots, 0, h.size() * sizeof(h[0]), ctx->stream()));
    const std::string path = std::string(ggml_cuda_node_hash_prefix()) + ".dev" + std::to_string(ctx->device) + ".txt";
    if (FILE * f = fopen(path.c_str(), "ab")) {
        for (size_t k = 0; k < h.size(); ++k) {
            fprintf(f, "%s\t%016llx\n", s.recs[k].c_str(), h[k]);
        }
        fclose(f);
    }
    s.recs.clear();
}

static void ggml_cuda_node_hash_add(ggml_backend_cuda_context * ctx, const ggml_tensor * t, int idx, const char * kind) {
    ggml_cuda_node_hash_state & s = ggml_cuda_node_hash_states[ctx->device];
    if (t->data == nullptr || !ggml_is_contiguous(t) || ggml_nbytes(t) < sizeof(uint32_t)) {
        return;
    }
    if (s.slots == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &s.slots, s.capacity * sizeof(s.slots[0])));
        // in stream order: cudaMemset does not wait on HIP and wiped the first hashes
        CUDA_CHECK(cudaMemsetAsync(s.slots, 0, s.capacity * sizeof(s.slots[0]), ctx->stream()));
    }
    if (s.recs.size() >= s.capacity) {
        ggml_cuda_node_hash_flush(ctx);
    }
    const int64_t n = (int64_t) (ggml_nbytes(t) / sizeof(uint32_t));
    k_node_hash<<<(int) std::min<int64_t>(512, (n + 255) / 256), 256, 0, ctx->stream()>>>((const uint32_t *) t->data, n, s.slots + s.recs.size());
    CUDA_CHECK(cudaGetLastError());
    char buf[256];
    snprintf(buf, sizeof(buf), "%llu\t%d\t%s\t%s\t%s\t%s\t%lldx%lldx%lldx%lld", (unsigned long long) s.graph, idx, kind, ggml_op_desc(t),
             t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    s.recs.push_back(buf);
}

// nodes first..last were launched together: the inputs they read that came from outside the graph, then the last output
static void ggml_cuda_node_hash_after(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int first, int last) {
    ggml_cuda_node_hash_state & s = ggml_cuda_node_hash_states[ctx->device];
    for (int i = first; i <= last; ++i) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = cgraph->nodes[i]->src[j];
            while (src != nullptr && src->view_src != nullptr) {
                src = src->view_src;
            }
            if (src == nullptr || src->op != GGML_OP_NONE || src->buffer == nullptr ||
                    ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                    src->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) || strncmp(src->name, "cache_", 6) == 0 ||
                    std::find(s.seen.begin(), s.seen.end(), src) != s.seen.end()) {
                continue;
            }
            s.seen.push_back(src);
            ggml_cuda_node_hash_add(ctx, src, i, "in");
        }
    }
    ggml_cuda_node_hash_add(ctx, cgraph->nodes[last], last, first == last ? "out" : "fused");
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key,
        const bool flush_later, const bool launch_apart) {
    bool graph_evaluated_or_captured = false;
    const bool node_hash = ggml_cuda_node_hash_prefix() != nullptr && !use_cuda_graph;
    if (node_hash) {
        ggml_cuda_node_hash_states[cuda_ctx->device].graph++;
        ggml_cuda_node_hash_states[cuda_ctx->device].seen.clear();
    } else if (use_cuda_graph && !cuda_graph_update_required && ggml_cuda_node_hash_prefix() != nullptr) {
        ggml_cuda_node_hash_flush(cuda_ctx);  // a replay: the stream is not capturing, so the host may wait for it
    }
    cuda_ctx->q8_epoch++;  // R172 K8: q8_1 copies of src1 are reused only inside one evaluation
    GGML_ASSERT(cuda_ctx->half_rows.empty());  // R249: every reader of the last evaluation came
    GGML_ASSERT(cuda_ctx->key_rows.empty());   // R250: here too
    struct q8_scope_t {
        ggml_backend_cuda_context * c;
        ~q8_scope_t() { c->q8_cgraph = nullptr; c->q8_node = -1; }
    } q8_scope { cuda_ctx };
    const bool trace_node_timing_requested = std::getenv("GGML_TRACE_CUDA_NODE_TIMING") != nullptr;
    static std::atomic<uint64_t> trace_node_timing_graph_counter{0};
    const uint64_t trace_node_timing_graph_idx =
        trace_node_timing_requested ? trace_node_timing_graph_counter.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    uint64_t trace_node_timing_skip_graphs = 0;
    uint64_t trace_node_timing_max_graphs = 0;
    if (trace_node_timing_requested) {
        if (const char * env = std::getenv("GGML_TRACE_CUDA_NODE_TIMING_SKIP_GRAPHS")) {
            trace_node_timing_skip_graphs = std::strtoull(env, nullptr, 10);
        }
        if (const char * env = std::getenv("GGML_TRACE_CUDA_NODE_TIMING_MAX_GRAPHS")) {
            trace_node_timing_max_graphs = std::strtoull(env, nullptr, 10);
        }
    }
    const bool trace_node_timing_graph_all =
        trace_node_timing_requested && std::getenv("GGML_TRACE_CUDA_NODE_TIMING_GRAPH_ALL") != nullptr;
    const bool trace_node_timing =
        trace_node_timing_requested &&
        trace_node_timing_graph_idx > trace_node_timing_skip_graphs &&
        (trace_node_timing_max_graphs == 0 ||
         trace_node_timing_graph_idx <= trace_node_timing_skip_graphs + trace_node_timing_max_graphs);
    const bool trace_node_timing_sync = trace_node_timing && std::getenv("GGML_TRACE_CUDA_NODE_TIMING_SYNC") != nullptr;
    // Event mode: device-side per-node time from event pairs, no host sync per
    // node, resolved once at the end of the graph. Avoids the SYNC-trace floor.
    const bool trace_node_events = trace_node_timing && !trace_node_timing_sync && !use_cuda_graph &&
        std::getenv("GGML_TRACE_CUDA_NODE_TIMING_EVENTS") != nullptr;
    struct trace_node_event_rec {
        int idx;
        int skip;
        const ggml_tensor * node;
        int stream_no;
        cudaEvent_t ev_start;
        cudaEvent_t ev_end;
    };
    static thread_local std::vector<cudaEvent_t> trace_event_pools[GGML_CUDA_MAX_DEVICES];
    std::vector<cudaEvent_t> & trace_event_pool = trace_event_pools[cuda_ctx->device];
    std::vector<trace_node_event_rec> trace_event_recs;
    size_t trace_event_next = 0;
    const auto trace_event_get = [&]() -> cudaEvent_t {
        if (trace_event_next >= trace_event_pool.size()) {
            cudaEvent_t ev;
            CUDA_CHECK(cudaEventCreate(&ev));
            trace_event_pool.push_back(ev);
        }
        return trace_event_pool[trace_event_next++];
    };
    double trace_node_timing_min_ms = 0.0;
    if (trace_node_timing) {
        if (const char * env = std::getenv("GGML_TRACE_CUDA_NODE_TIMING_MIN_MS")) {
            trace_node_timing_min_ms = std::max(0.0, std::atof(env));
        }
    }
    if (trace_node_timing || trace_node_timing_graph_all) {
        GGML_LOG_INFO(
            "GGML_TRACE_CUDA_NODE_TIMING_GRAPH: graph_idx=%llu n_nodes=%d active=%d skip_graphs=%llu max_graphs=%llu min_ms=%.3f sync=%d\n",
            (unsigned long long) trace_node_timing_graph_idx,
            cgraph->n_nodes,
            trace_node_timing ? 1 : 0,
            (unsigned long long) trace_node_timing_skip_graphs,
            (unsigned long long) trace_node_timing_max_graphs,
            trace_node_timing_min_ms,
            trace_node_timing_sync ? 1 : 0);
    }

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

#ifdef USE_CUDA_GRAPH
    // D149: chunked capture (see ggml_cuda_graph::chunk_graphs). Sizes count launched nodes.
    // GGML_HIP_GRAPH_CHUNK_NODES = later chunk size (0 = one graph), GGML_HIP_GRAPH_CHUNK_FIRST =
    // first chunk size (small, so the GPU starts early).
    static const int chunk_nodes_next = [] {
        const char * env = getenv("GGML_HIP_GRAPH_CHUNK_NODES");
        return env ? std::max(0, atoi(env)) : 0;
    }();
    static const int chunk_nodes_first = [] {
        const char * env = getenv("GGML_HIP_GRAPH_CHUNK_FIRST");
        return env ? std::max(1, atoi(env)) : std::max(1, chunk_nodes_next / 2);
    }();
    const int chunk_min_tail = chunk_nodes_next / 4;
    const bool chunk_capture = use_cuda_graph && cuda_graph_update_required && chunk_nodes_next > 0 &&
        cgraph->n_nodes > chunk_nodes_first + chunk_min_tail && stream_ctx.concurrent_events.empty();
    int chunk_launched = 0;
    int chunk_limit = chunk_nodes_first;
    std::vector<cudaGraph_t> captured_chunks;
#endif

    // R172 K7: GDN prologue plan of this evaluation (verify mode: counters per device, read when graphs are off)
    ggml_cuda_gdn_prologue_plan gdn_plan;
    std::vector<int> li_plan;  // R172 G5
    static const bool gdn_verify = getenv("GGML_CUDA_GDN_PROLOGUE_VERIFY") != nullptr && atoi(getenv("GGML_CUDA_GDN_PROLOGUE_VERIFY")) != 0;
    static unsigned int * gdn_bad[GGML_CUDA_MAX_DEVICES] = {};

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;
            ggml_cuda_expert_group_patch expert_patch;  // R173 P6: restores the nodes' sources when the pass is done
            ggml_cuda_kv_stage_keep kv_keep;            // R173 3s: staged K/V shared by the attention slices of a layer

            if (gdn_verify && gdn_bad[cuda_ctx->device] == nullptr && !use_cuda_graph) {
                CUDA_CHECK(cudaMalloc((void **) &gdn_bad[cuda_ctx->device], 8 * sizeof(unsigned int)));
                CUDA_CHECK(cudaMemsetAsync(gdn_bad[cuda_ctx->device], 0, 8 * sizeof(unsigned int), cuda_ctx->stream()));
            }
            ggml_cuda_gdn_prologue_build(cgraph, gdn_plan, gdn_verify && gdn_bad[cuda_ctx->device] != nullptr,
                                         gdn_bad[cuda_ctx->device]);
            ggml_cuda_gdn_state_cpy_build(cgraph, gdn_plan, cuda_ctx->device, stream_ctx.concurrent_events.size() > 0);
            ggml_cuda_li_gather_build(cuda_ctx->device, cgraph, li_plan, stream_ctx.concurrent_events.size() > 0);

            // R173: before the handoff waits, so the first KV copy runs while this device waits for its input
            if (!use_cuda_graph && stream_ctx.concurrent_events.empty()) {
                ggml_cuda_kv_prefetch_plan(*cuda_ctx, cgraph);
            } else {
                ggml_cuda_kv_prefetches[cuda_ctx->device].layers.clear();
            }

#if defined(GGML_USE_HIP) && defined(_WIN32)
            // D149: cross-device handoff waits run first inside this graph
            ggml_cuda_d149_launch_pending_gets(cuda_ctx);
#endif

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

#ifdef GGML_CUDA_DEBUG
                const int nodes_fused = i - prev_i - 1;
                if (nodes_fused > 0) {
                    GGML_LOG_INFO("nodes_fused: %d\n", nodes_fused);
                }
#endif
                prev_i = i;

                // G10: second node of a fused GDN pair was already computed
                // by the first (alpha) node. Its output is ready on the alpha
                // stream, but we still need the concurrent-event bookkeeping
                // for the subsequent nodes (same as the built-in fusion path
                // does for its last skipped node).
                if (ggml_cuda_gdn_pair_consume(node)) {
                    try_launch_concurrent_event(node);
                    continue;
                }

                if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // R172 K7: computed inside its GDN kernel; K11: a state CPY its GDN has already written
                if (gdn_plan.any && (gdn_plan.absorbed[i] || (!gdn_plan.state_cpy.empty() && gdn_plan.state_cpy[i]))) {
                    continue;
                }
                // R172 G5: a key gather its indexer reads through the indices
                const int li_gi = li_plan.empty() ? -1 : li_plan[i];
                if (li_gi == -2) {
                    continue;
                }

#ifdef USE_CUDA_GRAPH
                // D149: cut the capture into chunks at clean node boundaries (no fused GDN
                // pair pending, no forked streams).
                if (chunk_capture) {
                    if (chunk_launched >= chunk_limit && !is_concurrent_event_active &&
                            ggml_cuda_gdn_pair_skip_set.empty() && cgraph->n_nodes - i > chunk_min_tail) {
                        cudaGraph_t chunk = nullptr;
                        CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &chunk));
                        captured_chunks.push_back(chunk);
                        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                        chunk_launched = 0;
                        chunk_limit = chunk_nodes_next;
                    }
                    chunk_launched++;
                }
#endif
                if (ggml_cuda_rows_verify() > 0 && !use_cuda_graph && !ggml_cuda_rows_pending[cuda_ctx->device].empty()) {
                    ggml_cuda_rows_flush(cuda_ctx, i, false);
                }
                r172_ns_capturing = (r172_ns_enabled() && use_cuda_graph && cuda_graph_update_required && cgraph->n_nodes > 1000) ||
                        (r172_pp_every() > 0 && !use_cuda_graph && cgraph->n_nodes > 1000);
                if (r172_ns_capturing) {
                    r172_ns_stamp(cuda_ctx, i, use_cuda_graph && r172_ns_enabled() < 2 ? nullptr : node->data);  // R172 NS / PP diagnostic
                }

                double node_pre_sync_ms = 0.0;
                bool node_pre_sync_applied = false;
                int node_pre_capture_active = 0;
                if (trace_node_timing_sync) {
                    node_pre_sync_ms = ggml_cuda_trace_stream_sync(cuda_ctx->stream(), node_pre_sync_applied, node_pre_capture_active);
                }

                const auto node_timing_start = trace_node_timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

                cudaEvent_t trace_ev_start = nullptr;
                if (trace_node_events) {
                    trace_ev_start = trace_event_get();
                    CUDA_CHECK(cudaEventRecord(trace_ev_start, cuda_ctx->stream()));
                }

                ggml_cuda_lmoe_sum(*cuda_ctx, i);  // R240

                // R173 P6: cached host experts of a decode-sized batch, one step per layer; the nodes then run as on VRAM
                int latent_moe = 0;  // R185
                if (node->op == GGML_OP_MUL_MAT_ID && stream_ctx.concurrent_events.empty()) {
#if defined(GGML_USE_HIP)
                    latent_moe = ggml_cuda_try_latent_moe(*cuda_ctx, cgraph, i);
                    if (latent_moe == 0) {
                        latent_moe = ggml_cuda_try_moe_prompt(*cuda_ctx, cgraph, i);  // R196
                    }
#endif
                    if (latent_moe == 0 && ggml_cuda_expert_group_step(*cuda_ctx, cgraph, i, expert_patch)) {
#if defined(GGML_USE_HIP)
                        latent_moe = ggml_cuda_try_latent_moe(*cuda_ctx, cgraph, i);  // now on VRAM weights
#endif
                    }
                }
                // R173 P2b: a staged node runs alone, so no fusion reads the host copy behind its back
                ggml_cuda_host_stage host_stage;
                const bool host_staged = latent_moe == 0 && ggml_cuda_host_stage_begin(*cuda_ctx, node, host_stage, cgraph, i, &kv_keep);
                // R172 K8: matmuls of this node (or of its fused group) may reuse the q8_1 copy of a graph src1
                cuda_ctx->q8_cgraph = host_staged ? nullptr : cgraph;
                cuda_ctx->q8_node   = i;
                const int gdn_pro = gdn_plan.any ? gdn_plan.gdn[i] : -1;
                float * gdn_state_out = gdn_plan.any && !gdn_plan.state_out.empty() ? gdn_plan.state_out[i] : nullptr;
                if ((gdn_pro >= 0 || gdn_state_out != nullptr) && host_staged) {
                    GGML_ABORT("ggml_cuda: %s: a GDN with a prologue or a fused state copy cannot be host-staged", node->name);
                }
                int nodes_to_skip = latent_moe > 0 ? latent_moe : (host_staged || gdn_pro >= 0 || gdn_state_out != nullptr || li_gi >= 0) ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (li_gi >= 0 && host_staged) {
                    GGML_ABORT("ggml_cuda: %s: an indexer reading its keys by index cannot be host-staged", node->name);
                }
                for (int k = 1; !li_plan.empty() && k <= nodes_to_skip; k++) {
                    if (li_plan[i + k] >= 0) {
                        GGML_ABORT("ggml_cuda: fusion at %s swallowed the indexer %s that reads its keys by index",
                                   node->name, cgraph->nodes[i + k]->name);
                    }
                }
                if (latent_moe == 0 && ggml_cuda_lmoe_sum_open(*cuda_ctx, i + nodes_to_skip)) {
                    GGML_ABORT("ggml_cuda: fusion at %s reads the sum of the experts before it is launched", node->name);
                }
                // R172 K21: -1 = the fusion launched node i alone (nothing after it to skip)
                const bool fused_self = nodes_to_skip < 0;
                if (fused_self) {
                    nodes_to_skip = 0;
                }
                // R172 K7/K11: a fusion must never compute a GDN whose inputs were left to its kernel, nor a GDN or
                // a state CPY of a fused state copy
                for (int k = 1; gdn_plan.any && k <= nodes_to_skip; k++) {
                    if (gdn_plan.gdn[i + k] >= 0 ||
                            (!gdn_plan.state_out.empty() && (gdn_plan.state_out[i + k] != nullptr || gdn_plan.state_cpy[i + k]))) {
                        GGML_ABORT("ggml_cuda: fusion at %s swallowed the planned GDN node %s", node->name, cgraph->nodes[i + k]->name);
                    }
                }
                // R173 P4: a disk-tier tensor has no readable address; a kernel reaching one would fault the GPU
                for (int k = host_staged ? 1 : 0; latent_moe == 0 && k <= nodes_to_skip; k++) {
                    if (ggml_cuda_node_reads_disk(cgraph->nodes[i + k])) {
                        GGML_ABORT("ggml_cuda: %s (%s) reads a disk-tier tensor without staging",
                                   cgraph->nodes[i + k]->name, ggml_op_name(cgraph->nodes[i + k]->op));
                    }
                }

                if ((nodes_to_skip != 0 || fused_self) && node_hash) {
                    ggml_cuda_node_hash_after(cuda_ctx, cgraph, i, i + nodes_to_skip);
                }
                if ((nodes_to_skip != 0 || fused_self) && trace_node_events) {
                    cudaEvent_t ev_end = trace_event_get();
                    CUDA_CHECK(cudaEventRecord(ev_end, cuda_ctx->stream()));
                    trace_event_recs.push_back({ i, nodes_to_skip, node, cuda_ctx->curr_stream_no, trace_ev_start, ev_end });
                    i += nodes_to_skip;
                    continue;
                }

                if (nodes_to_skip != 0 || fused_self) {
                    if (trace_node_timing) {
                        const auto timing_after_launch = std::chrono::high_resolution_clock::now();
                        const double enqueue_ms = std::chrono::duration<double, std::milli>(timing_after_launch - node_timing_start).count();
                        double sync_ms = 0.0;
                        bool sync_applied = false;
                        int capture_active = 0;
                        if (trace_node_timing_sync) {
                            sync_ms = ggml_cuda_trace_stream_sync(cuda_ctx->stream(), sync_applied, capture_active);
                        }

                        const double total_ms = enqueue_ms + sync_ms;
                        if (total_ms >= trace_node_timing_min_ms) {
                            GGML_LOG_INFO(
                                "GGML_TRACE_CUDA_NODE_TIMING: idx=%d kind=fused skip=%d op=%s name=%s stream=%d type=%s src0_type=%s src1_type=%s buf=%s src0_buf=%s src1_buf=%s ne=(%lld,%lld,%lld,%lld) off=%lld src0_off=%lld src1_off=%lld nbytes=%llu src0_nbytes=%llu src1_nbytes=%llu data_mod64k=%llu data_mod2m=%llu src0_mod64k=%llu src0_mod2m=%llu src1_mod64k=%llu src1_mod2m=%llu pre_sync_applied=%d sync_applied=%d capture=%d pre_sync_ms=%.3f enqueue_ms=%.3f sync_ms=%.3f total_ms=%.3f\n",
                                i,
                                nodes_to_skip,
                                ggml_op_name(node->op),
                                node->name,
                                cuda_ctx->curr_stream_no,
                                ggml_cuda_trace_tensor_type_name(node),
                                ggml_cuda_trace_tensor_type_name(node->src[0]),
                                ggml_cuda_trace_tensor_type_name(node->src[1]),
                                ggml_cuda_trace_tensor_buffer_name(node),
                                ggml_cuda_trace_tensor_buffer_name(node->src[0]),
                                ggml_cuda_trace_tensor_buffer_name(node->src[1]),
                                (long long) node->ne[0],
                                (long long) node->ne[1],
                                (long long) node->ne[2],
                                (long long) node->ne[3],
                                ggml_cuda_trace_tensor_buffer_offset(node),
                                ggml_cuda_trace_tensor_buffer_offset(node->src[0]),
                                ggml_cuda_trace_tensor_buffer_offset(node->src[1]),
                                ggml_cuda_trace_tensor_nbytes(node),
                                ggml_cuda_trace_tensor_nbytes(node->src[0]),
                                ggml_cuda_trace_tensor_nbytes(node->src[1]),
                                ggml_cuda_trace_tensor_ptr_mod(node, 64ull*1024),
                                ggml_cuda_trace_tensor_ptr_mod(node, 2ull*1024*1024),
                                ggml_cuda_trace_tensor_ptr_mod(node->src[0], 64ull*1024),
                                ggml_cuda_trace_tensor_ptr_mod(node->src[0], 2ull*1024*1024),
                                ggml_cuda_trace_tensor_ptr_mod(node->src[1], 64ull*1024),
                                ggml_cuda_trace_tensor_ptr_mod(node->src[1], 2ull*1024*1024),
                                node_pre_sync_applied ? 1 : 0,
                                sync_applied ? 1 : 0,
                                capture_active || node_pre_capture_active,
                                node_pre_sync_ms,
                                enqueue_ms,
                                sync_ms,
                                total_ms);
                        }
                    }
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_split(node->src[j]->buffer->buft) ||
                               ggml_backend_buft_is_cuda_host_direct(node->src[j]->buffer->buft) ||
                               ggml_backend_buft_is_cuda_disk(node->src[j]->buffer->buft) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = true;
                cuda_ctx->gdn_state_out = gdn_state_out;  // R172 K11, consumed by the GDN op
                if (gdn_state_out != nullptr) {
                    ggml_cuda_fusion_trace("GDN_STATE_CPY");
                }
                if (gdn_pro >= 0) {
                    ggml_cuda_fusion_trace("GDN_PROLOGUE");
                    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, node, gdn_plan.pro[gdn_pro]);
                } else if (li_gi >= 0) {
                    ggml_cuda_fusion_trace("LI_GATHER");
                    ggml_tensor * g = cgraph->nodes[li_gi];
                    if (ggml_cuda_li_gather_verify_enabled() && !use_cuda_graph) {
                        ggml_cuda_li_gather_verify(*cuda_ctx, node, g);
                    } else {
                        ggml_cuda_lightning_indexer_gather(*cuda_ctx, node, g->src[0], g->src[1]);
                    }
                } else if (ggml_cuda_li_keys_gather(*cuda_ctx, cgraph, i) || ggml_cuda_li_keys_read(*cuda_ctx, node)) {
                    // R250: done
                } else {
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                }
                GGML_ASSERT(cuda_ctx->gdn_state_out == nullptr && "a fused GDN state copy was not consumed");
                ggml_cuda_host_stage_end(host_stage);
                if (node->op == GGML_OP_SET_ROWS) {
                    ggml_cuda_kv_prefetch_mirror(*cuda_ctx, node);
                }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                if (node_hash) {
                    ggml_cuda_node_hash_after(cuda_ctx, cgraph, i, i);
                }
                if (ggml_cuda_hc_seg_verify_enabled()) {
                    ggml_cuda_hc_seg_after_node(cuda_ctx, node);
                }

                if (trace_node_events) {
                    cudaEvent_t ev_end = trace_event_get();
                    CUDA_CHECK(cudaEventRecord(ev_end, cuda_ctx->stream()));
                    trace_event_recs.push_back({ i, 0, node, cuda_ctx->curr_stream_no, trace_ev_start, ev_end });
                } else if (trace_node_timing) {
                    const auto timing_after_launch = std::chrono::high_resolution_clock::now();
                    const double enqueue_ms = std::chrono::duration<double, std::milli>(timing_after_launch - node_timing_start).count();
                    double sync_ms = 0.0;
                    bool sync_applied = false;
                    int capture_active = 0;
                    if (trace_node_timing_sync) {
                        sync_ms = ggml_cuda_trace_stream_sync(cuda_ctx->stream(), sync_applied, capture_active);
                    }

                    const double total_ms = enqueue_ms + sync_ms;
                    if (total_ms >= trace_node_timing_min_ms) {
                        GGML_LOG_INFO(
                            "GGML_TRACE_CUDA_NODE_TIMING: idx=%d kind=forward skip=0 op=%s name=%s stream=%d type=%s src0_type=%s src1_type=%s buf=%s src0_buf=%s src1_buf=%s ne=(%lld,%lld,%lld,%lld) off=%lld src0_off=%lld src1_off=%lld nbytes=%llu src0_nbytes=%llu src1_nbytes=%llu data_mod64k=%llu data_mod2m=%llu src0_mod64k=%llu src0_mod2m=%llu src1_mod64k=%llu src1_mod2m=%llu pre_sync_applied=%d sync_applied=%d capture=%d pre_sync_ms=%.3f enqueue_ms=%.3f sync_ms=%.3f total_ms=%.3f\n",
                            i,
                            ggml_op_name(node->op),
                            node->name,
                            cuda_ctx->curr_stream_no,
                            ggml_cuda_trace_tensor_type_name(node),
                            ggml_cuda_trace_tensor_type_name(node->src[0]),
                            ggml_cuda_trace_tensor_type_name(node->src[1]),
                            ggml_cuda_trace_tensor_buffer_name(node),
                            ggml_cuda_trace_tensor_buffer_name(node->src[0]),
                            ggml_cuda_trace_tensor_buffer_name(node->src[1]),
                            (long long) node->ne[0],
                            (long long) node->ne[1],
                            (long long) node->ne[2],
                            (long long) node->ne[3],
                            ggml_cuda_trace_tensor_buffer_offset(node),
                            ggml_cuda_trace_tensor_buffer_offset(node->src[0]),
                            ggml_cuda_trace_tensor_buffer_offset(node->src[1]),
                            ggml_cuda_trace_tensor_nbytes(node),
                            ggml_cuda_trace_tensor_nbytes(node->src[0]),
                            ggml_cuda_trace_tensor_nbytes(node->src[1]),
                            ggml_cuda_trace_tensor_ptr_mod(node, 64ull*1024),
                            ggml_cuda_trace_tensor_ptr_mod(node, 2ull*1024*1024),
                            ggml_cuda_trace_tensor_ptr_mod(node->src[0], 64ull*1024),
                            ggml_cuda_trace_tensor_ptr_mod(node->src[0], 2ull*1024*1024),
                            ggml_cuda_trace_tensor_ptr_mod(node->src[1], 64ull*1024),
                            ggml_cuda_trace_tensor_ptr_mod(node->src[1], 2ull*1024*1024),
                            node_pre_sync_applied ? 1 : 0,
                            sync_applied ? 1 : 0,
                            capture_active || node_pre_capture_active,
                            node_pre_sync_ms,
                            enqueue_ms,
                            sync_ms,
                            total_ms);
                    }
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            ggml_cuda_lmoe_sum(*cuda_ctx, INT_MAX);

            if (ggml_cuda_rows_verify() > 0 && !use_cuda_graph && cgraph->n_nodes > 1000) {
                ggml_cuda_rows_flush(cuda_ctx, cgraph->n_nodes, true);
            }
            if ((r172_ns_enabled() && use_cuda_graph && cuda_graph_update_required && cgraph->n_nodes > 1000) ||
                    (r172_pp_every() > 0 && !use_cuda_graph && cgraph->n_nodes > 1000)) {
                r172_ns_stamp(cuda_ctx, -1, use_cuda_graph && r172_ns_enabled() < 2 ? nullptr : cgraph->nodes[cgraph->n_nodes - 1]->data);  // R172 NS / PP: close the last slot
            }
#if defined(GGML_USE_HIP) && defined(_WIN32)
#ifdef USE_CUDA_GRAPH
            ggml_cuda_d149_launch_predicted_puts(cuda_ctx, cuda_ctx->cuda_graph(graph_key), cgraph,
                use_cuda_graph && cuda_graph_update_required);
#endif
            ggml_cuda_d149_launch_stamp(cuda_ctx);
#endif
            if (trace_node_events && !trace_event_recs.empty()) {
                double graph_sum_ms = 0.0;
                for (const auto & r : trace_event_recs) {
                    CUDA_CHECK(cudaEventSynchronize(r.ev_end));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, r.ev_start, r.ev_end));
                    float t0_ms = 0.0f;  // start of the node from the start of the graph
                    CUDA_CHECK(cudaEventElapsedTime(&t0_ms, trace_event_recs.front().ev_start, r.ev_start));
                    graph_sum_ms += ms;
                    if (ms >= trace_node_timing_min_ms) {
                        const ggml_tensor * n = r.node;
                        GGML_LOG_INFO(
                            "GGML_TRACE_CUDA_NODE_EVENT: graph_idx=%llu dev=%d idx=%d skip=%d op=%s name=%s stream=%d type=%s src0_type=%s src1_type=%s ne=(%lld,%lld,%lld,%lld) src0_ne=(%lld,%lld,%lld,%lld) src1_ne=(%lld,%lld,%lld,%lld) gpu_ms=%.4f t0_ms=%.4f\n",
                            (unsigned long long) trace_node_timing_graph_idx, cuda_ctx->device, r.idx, r.skip,
                            ggml_op_name(n->op), n->name, r.stream_no,
                            ggml_cuda_trace_tensor_type_name(n),
                            ggml_cuda_trace_tensor_type_name(n->src[0]),
                            ggml_cuda_trace_tensor_type_name(n->src[1]),
                            (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                            (long long) (n->src[0] ? n->src[0]->ne[0] : 0), (long long) (n->src[0] ? n->src[0]->ne[1] : 0),
                            (long long) (n->src[0] ? n->src[0]->ne[2] : 0), (long long) (n->src[0] ? n->src[0]->ne[3] : 0),
                            (long long) (n->src[1] ? n->src[1]->ne[0] : 0), (long long) (n->src[1] ? n->src[1]->ne[1] : 0),
                            (long long) (n->src[1] ? n->src[1]->ne[2] : 0), (long long) (n->src[1] ? n->src[1]->ne[3] : 0),
                            ms, t0_ms);
                    }
                }
                float span_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&span_ms, trace_event_recs.front().ev_start, trace_event_recs.back().ev_end));
                GGML_LOG_INFO("GGML_TRACE_CUDA_NODE_EVENT_GRAPH: graph_idx=%llu dev=%d n_nodes=%d n_recs=%zu sum_ms=%.4f span_ms=%.4f\n",
                    (unsigned long long) trace_node_timing_graph_idx, cuda_ctx->device, cgraph->n_nodes,
                    trace_event_recs.size(), graph_sum_ms, (double) span_ms);
                trace_event_recs.clear();
                trace_event_next = 0;
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }
#if defined(GGML_USE_HIP)
            graph->launches.clear();
            graph->launches_known = false;
#endif
            graph->clear_chunks();
            graph->chunk_graphs = std::move(captured_chunks);
            graph->chunk_instances.assign(graph->chunk_graphs.size(), nullptr);
            if (ggml_cuda_graph_trace_state_enabled()) {
                GGML_LOG_INFO("%s: dev=%d nodes=%d captured chunks=%zu (+1)\n", __func__, cuda_ctx->device,
                    cgraph->n_nodes, graph->chunk_graphs.size());
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (gdn_verify && gdn_plan.any && !use_cuda_graph && gdn_bad[cuda_ctx->device] != nullptr) {
        static int64_t evals[GGML_CUDA_MAX_DEVICES];
        if (++evals[cuda_ctx->device] % 64 == 0) {
            unsigned int h[6] = {};
            CUDA_CHECK(cudaMemcpyAsync(h, gdn_bad[cuda_ctx->device], sizeof(h), cudaMemcpyDeviceToHost, cuda_ctx->stream()));
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            GGML_LOG_INFO("gdn prologue verify: device %d: %u GDN kernels checked, %u mismatching values (q %u, k %u, g %u, beta %u)\n",
                    cuda_ctx->device, h[1], h[0], h[2], h[3], h[4], h[5]);
        }
    }

    if (ggml_cuda_hc_seg_verify_enabled() && !use_cuda_graph && ggml_cuda_hc_seg_states[cuda_ctx->device].counts != nullptr) {
        ggml_cuda_hc_seg_state & st = ggml_cuda_hc_seg_states[cuda_ctx->device];
        static int64_t evals[GGML_CUDA_MAX_DEVICES];
        if (++evals[cuda_ctx->device] % 64 == 0) {
            unsigned int h[8] = {};
            CUDA_CHECK(cudaMemcpyAsync(h, st.counts, sizeof(h), cudaMemcpyDeviceToHost, cuda_ctx->stream()));
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            GGML_LOG_INFO("hc segment verify: device %d: %u segments, %u values checked, differ: hc_post %u, xn %u, lo %u, mixed %u%s\n",
                    cuda_ctx->device, st.n_verified, h[0], h[1], h[2], h[3], h[4],
                    (st.err != nullptr && *(volatile unsigned int *) st.err) ? " (A BARRIER TIMED OUT)" : "");
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // D149: leading chunks (re-instantiated after every capture; captures are rare).
        // ROCm on Windows batches submissions until a flush; ggml_cuda_submit after each
        // chunk submits it so the GPU starts while the host launches the next chunk.
        // GGML_HIP_GRAPH_FLUSH: 0 = never, 1 = after leading chunks, 2 = also after the last
        // (default: a destination graph queued behind a spin handoff must be submitted before
        // the host blocks elsewhere, otherwise its expansion starts only at the next sync).
        static const int graph_flush = [] {
            const char * env = getenv("GGML_HIP_GRAPH_FLUSH");
            return env ? atoi(env) : 2;
        }();
        for (size_t c = 0; c < graph->chunk_graphs.size(); ++c) {
            if (graph->chunk_instances[c] == nullptr) {
                CUDA_CHECK(cudaGraphInstantiate(&graph->chunk_instances[c], graph->chunk_graphs[c], NULL, NULL, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(graph->chunk_instances[c], cuda_ctx->stream()));
            if (graph_flush >= 1) {
                ggml_cuda_submit(cuda_ctx->stream());
            }
        }
        // Launch graph
        if (launch_apart) {
            cuda_ctx->launcher.run([device = cuda_ctx->device, stream = cuda_ctx->stream(), instance = graph->instance] {
                CUDA_CHECK(cudaSetDevice(device));
                CUDA_CHECK(cudaGraphLaunch(instance, stream));
                ggml_cuda_submit(stream);
            });
            return;
        }
        cuda_ctx->replayed = ggml_cuda_graph_replay(*cuda_ctx, *graph);
        if (!cuda_ctx->replayed) {
            CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        }
#if defined(GGML_USE_HIP) && defined(_WIN32)
        // D149: graphs with handoff puts/gets are always submitted (the other GPU spins on them)
        const bool must_flush = !graph->d149_puts.empty() || !graph->d149_sig.empty();
#else
        const bool must_flush = false;
#endif
#if defined(GGML_USE_HIP)
        // R200: the results of the last graph of a batch go with it in one submission (ggml_backend_flush). Another device
        // that waits for this one does so with a put or an exchange
        if (ggml_cuda_memory_sync_enabled() && flush_later && cuda_ctx->replayed && graph->d149_puts.empty()) {
            cuda_ctx->unflushed = true;
            return;
        }
#endif
        if (graph_flush >= 2 || must_flush) {
            ggml_cuda_submit(cuda_ctx->stream());
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    if (cuda_ctx->cuda_graphs_runtime_disabled) {
        return false;
    }

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_AMPERE) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

#include <deque>
#include <mutex>
#if defined(GGML_USE_HIP)
// D149: GPU/host timeline trace (GGML_TRACE_CUDA_TIMELINE=1). Each graph compute records a
// start/end event pair; GPU times are mapped to host time through an anchor event recorded
// while the stream is idle. Prints host launch begin/end and GPU start/end in microseconds
// since the first anchor, resolved lazily (no sync on the hot path except anchoring).
struct ggml_cuda_timeline_rec {
    int dev; int nodes; int64_t h_begin; int64_t h_end; hipEvent_t s; hipEvent_t e;
    int ks; int ke; // R172: slots of the stamp kernels (GPU wall clock at the start and the end)
};
// R172: a 1-thread kernel writes the GPU wall clock to coherent host memory. Unlike the events, its time is
// when the GPU actually reached that point of the stream; the anchor maps it to host time (polled, ~1-2 us).
__global__ static void k_timeline_stamp(unsigned long long * out) {
    if (threadIdx.x == 0) {
        __atomic_store_n(out, (unsigned long long) wall_clock64(), __ATOMIC_RELAXED);
    }
}
static constexpr int ggml_cuda_timeline_n_stamps = 1 << 14;
static unsigned long long * ggml_cuda_timeline_stamps_h[GGML_CUDA_MAX_DEVICES] = {};
static unsigned long long * ggml_cuda_timeline_stamps_d[GGML_CUDA_MAX_DEVICES] = {};
static int ggml_cuda_timeline_stamp_next[GGML_CUDA_MAX_DEVICES] = {};
static unsigned long long ggml_cuda_timeline_anchor_stamp[GGML_CUDA_MAX_DEVICES] = {};
static int64_t ggml_cuda_timeline_anchor_stamp_host[GGML_CUDA_MAX_DEVICES] = {};
static double ggml_cuda_timeline_ticks_per_us[GGML_CUDA_MAX_DEVICES] = {};
static int ggml_cuda_timeline_stamp(int dev, hipStream_t stream) {
    const int slot = 1 + ggml_cuda_timeline_stamp_next[dev]++ % (ggml_cuda_timeline_n_stamps - 1);
    ggml_cuda_timeline_stamps_h[dev][slot] = 0;
    k_timeline_stamp<<<1, 32, 0, stream>>>(ggml_cuda_timeline_stamps_d[dev] + slot);
    return slot;
}
static int64_t ggml_cuda_timeline_stamp_us(int dev, int slot) {
    const unsigned long long v = ((volatile unsigned long long *) ggml_cuda_timeline_stamps_h[dev])[slot];
    if (v == 0 || ggml_cuda_timeline_ticks_per_us[dev] <= 0.0) {
        return 0;
    }
    return ggml_cuda_timeline_anchor_stamp_host[dev] +
        (int64_t) ((double) ((long long) (v - ggml_cuda_timeline_anchor_stamp[dev])) / ggml_cuda_timeline_ticks_per_us[dev]);
}
static bool ggml_cuda_timeline_enabled() {
    static const bool enabled = getenv("GGML_TRACE_CUDA_TIMELINE") != nullptr;
    return enabled;
}
// R200: GGML_TRACE_CUDA_TIMELINE=2: stamps only. The events themselves take up to 0.1 ms per graph
static bool ggml_cuda_timeline_events() {
    static const bool events = ggml_cuda_timeline_enabled() && atoi(getenv("GGML_TRACE_CUDA_TIMELINE")) != 2;
    return events;
}
static std::mutex ggml_cuda_timeline_mtx;
static std::deque<ggml_cuda_timeline_rec> ggml_cuda_timeline_pending;
static std::vector<hipEvent_t> ggml_cuda_timeline_pool[GGML_CUDA_MAX_DEVICES];
static hipEvent_t ggml_cuda_timeline_anchor[GGML_CUDA_MAX_DEVICES] = {};
static int64_t ggml_cuda_timeline_anchor_host[GGML_CUDA_MAX_DEVICES] = {};
static int64_t ggml_cuda_timeline_epoch = 0;

static hipEvent_t ggml_cuda_timeline_event(int dev) {
    auto & pool = ggml_cuda_timeline_pool[dev];
    if (!pool.empty()) {
        hipEvent_t ev = pool.back();
        pool.pop_back();
        return ev;
    }
    hipEvent_t ev = nullptr;
    CUDA_CHECK(hipEventCreateWithFlags(&ev, hipEventDefault));
    return ev;
}

static void ggml_cuda_timeline_resolve(bool all) {
    while (!ggml_cuda_timeline_pending.empty()) {
        auto & r = ggml_cuda_timeline_pending.front();
        if (!ggml_cuda_timeline_events()) {
            const auto * stamps = (volatile unsigned long long *) ggml_cuda_timeline_stamps_h[r.dev];
            if (stamps[r.ke] == 0 && !all) {
                break;
            }
            GGML_LOG_INFO("GGML_TIMELINE graph dev=%d nodes=%d h_begin=%lld h_end=%lld g_start=0 g_end=0 k_start=%lld k_end=%lld\n",
                r.dev, r.nodes, (long long) r.h_begin, (long long) r.h_end,
                (long long) ggml_cuda_timeline_stamp_us(r.dev, r.ks), (long long) ggml_cuda_timeline_stamp_us(r.dev, r.ke));
            ggml_cuda_timeline_pending.pop_front();
            continue;
        }
        ggml_cuda_set_device(r.dev);
        if (!all && hipEventQuery(r.e) == hipErrorNotReady) {
            break;
        }
        CUDA_CHECK(hipEventSynchronize(r.e));
        float s_ms = 0.0f, e_ms = 0.0f;
        CUDA_CHECK(hipEventElapsedTime(&s_ms, ggml_cuda_timeline_anchor[r.dev], r.s));
        CUDA_CHECK(hipEventElapsedTime(&e_ms, ggml_cuda_timeline_anchor[r.dev], r.e));
        // absolute ggml_time_us() values, comparable with host-side logs
        const int64_t base = ggml_cuda_timeline_anchor_host[r.dev];
        GGML_LOG_INFO("GGML_TIMELINE graph dev=%d nodes=%d h_begin=%lld h_end=%lld g_start=%lld g_end=%lld k_start=%lld k_end=%lld\n",
            r.dev, r.nodes, (long long) r.h_begin, (long long) r.h_end,
            (long long) (base + (int64_t) (s_ms * 1000.0f)), (long long) (base + (int64_t) (e_ms * 1000.0f)),
            (long long) ggml_cuda_timeline_stamp_us(r.dev, r.ks), (long long) ggml_cuda_timeline_stamp_us(r.dev, r.ke));
        ggml_cuda_timeline_pool[r.dev].push_back(r.s);
        ggml_cuda_timeline_pool[r.dev].push_back(r.e);
        ggml_cuda_timeline_pending.pop_front();
    }
}

static void ggml_cuda_timeline_begin(ggml_backend_cuda_context * ctx, ggml_cuda_timeline_rec & rec, int nodes, bool second) {
    std::lock_guard<std::mutex> lock(ggml_cuda_timeline_mtx);
    const int64_t now = ggml_time_us();
    // (re)anchor every 2 s on a dedicated idle stream of the device (same device clock). R191: all devices at once and
    // before the first graph of a pair, the graph of one device may wait for the one of the other
    static hipStream_t anchor_stream[GGML_CUDA_MAX_DEVICES] = {};
    const bool renew = !second && (ggml_cuda_timeline_anchor[ctx->device] == nullptr ||
        now - ggml_cuda_timeline_anchor_host[ctx->device] > 2000000);
    if (renew) {
        // all pending records must be resolved against the old anchor first
        ggml_cuda_timeline_resolve(true);
    }
    for (int dev = 0; renew && dev < ggml_backend_cuda_get_device_count(); dev++) {
        ggml_cuda_set_device(dev);
        if (ggml_cuda_timeline_anchor[dev] == nullptr) {
            CUDA_CHECK(hipEventCreateWithFlags(&ggml_cuda_timeline_anchor[dev], hipEventDefault));
            CUDA_CHECK(hipStreamCreateWithFlags(&anchor_stream[dev], hipStreamNonBlocking));
        }
        CUDA_CHECK(hipEventRecord(ggml_cuda_timeline_anchor[dev], anchor_stream[dev]));
        while (hipEventQuery(ggml_cuda_timeline_anchor[dev]) == hipErrorNotReady) {}
        ggml_cuda_timeline_anchor_host[dev] = ggml_time_us();
        // R172: stamp anchor - the host polls the stamp itself, so the pair is ~1-2 us apart
        if (ggml_cuda_timeline_stamps_h[dev] == nullptr) {
            CUDA_CHECK(hipHostMalloc((void **) &ggml_cuda_timeline_stamps_h[dev],
                ggml_cuda_timeline_n_stamps * sizeof(unsigned long long), hipHostMallocMapped | hipHostMallocCoherent));
            CUDA_CHECK(hipHostGetDevicePointer((void **) &ggml_cuda_timeline_stamps_d[dev], ggml_cuda_timeline_stamps_h[dev], 0));
            int khz = 0;
            CUDA_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
            ggml_cuda_timeline_ticks_per_us[dev] = khz / 1000.0;
        }
        {
            volatile unsigned long long * a = ggml_cuda_timeline_stamps_h[dev];
            a[0] = 0;
            k_timeline_stamp<<<1, 32, 0, anchor_stream[dev]>>>(ggml_cuda_timeline_stamps_d[dev]);
            (void) hipStreamQuery(anchor_stream[dev]);
            unsigned long long v = 0;
            while ((v = a[0]) == 0) {}
            ggml_cuda_timeline_anchor_stamp_host[dev] = ggml_time_us();
            ggml_cuda_timeline_anchor_stamp[dev] = v;
            CUDA_CHECK(hipStreamSynchronize(anchor_stream[dev]));
        }
        if (ggml_cuda_timeline_epoch == 0) {
            ggml_cuda_timeline_epoch = ggml_cuda_timeline_anchor_host[dev];
        }
    }
    (void) hipGetLastError();
    const int dev = ctx->device;
    ggml_cuda_set_device(dev);
    rec.dev = dev;
    rec.nodes = nodes;
    if (ggml_cuda_timeline_events()) {
        rec.s = ggml_cuda_timeline_event(dev);
        rec.e = ggml_cuda_timeline_event(dev);
    }
    rec.h_begin = ggml_time_us();
    if (rec.s != nullptr) {
        CUDA_CHECK(hipEventRecord(rec.s, ctx->stream()));
    }
    rec.ks = ggml_cuda_timeline_stamps_h[dev] ? ggml_cuda_timeline_stamp(dev, ctx->stream()) : 0;
}

static void ggml_cuda_timeline_end(ggml_backend_cuda_context * ctx, ggml_cuda_timeline_rec & rec) {
    std::lock_guard<std::mutex> lock(ggml_cuda_timeline_mtx);
    rec.ke = ggml_cuda_timeline_stamps_h[rec.dev] ? ggml_cuda_timeline_stamp(rec.dev, ctx->stream()) : 0;
    if (rec.e != nullptr) {
        CUDA_CHECK(hipEventRecord(rec.e, ctx->stream()));
    }
    rec.h_end = ggml_time_us();
    if (ggml_cuda_timeline_anchor[rec.dev] == nullptr) {
        // never anchored (stream was busy): drop
        ggml_cuda_timeline_pool[rec.dev].push_back(rec.s);
        ggml_cuda_timeline_pool[rec.dev].push_back(rec.e);
        return;
    }
    ggml_cuda_timeline_pending.push_back(rec);
    ggml_cuda_timeline_resolve(false);
}

static void ggml_cuda_timeline_sync(int dev, int64_t h_begin, int64_t h_end) {
    std::lock_guard<std::mutex> lock(ggml_cuda_timeline_mtx);
    if (ggml_cuda_timeline_epoch == 0) {
        return;
    }
    GGML_LOG_INFO("GGML_TIMELINE sync dev=%d h_begin=%lld h_end=%lld\n", dev, (long long) h_begin, (long long) h_end);
}
#endif

// R177: whether an expert node of the graph routes more experts than its VRAM cache serves in one step, so that it
// reads whole tensors from RAM or disk
static bool ggml_cuda_graph_streams_experts(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph) {
    const ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[ctx->device];
    const int slots = arena.base ? arena.active : ggml_cuda_expert_cache_slots(ctx->device);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID || !(ggml_cuda_tensor_is_host_direct(n->src[0]) || ggml_cuda_tensor_is_disk(n->src[0]))) {
            continue;
        }
        const int64_t n_in = n->src[2]->ne[0] * n->src[2]->ne[1];
        if (n_in > GGML_CUDA_EXPERT_CACHE_MAX_IN || n_in >= std::min<int64_t>(slots, n->src[0]->ne[2])) {
            return true;
        }
    }
    return false;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
#if defined(GGML_USE_HIP) && defined(GGML_HIP_D143_FP8_Q4K)
    if (ggml_cuda_d143_graph_poisoned(*cuda_ctx)) return GGML_STATUS_FAILED;
#endif

    static const bool trace_graph_host_timing = getenv("GGML_TRACE_CUDA_GRAPH_HOST_TIMING") != nullptr;
#if defined(GGML_USE_HIP)
    static const bool trace_graph_device_timing = getenv("GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING") != nullptr;
#endif
    const int64_t t_start_us = trace_graph_host_timing ? ggml_time_us() : 0;
    int64_t t_device_us = t_start_us;
    int64_t t_key_us = t_start_us;
    int64_t t_enabled_us = t_start_us;
    int64_t t_compat_us = t_start_us;
    int64_t t_props_us = t_start_us;

    ggml_cuda_set_device(cuda_ctx->device);
#if defined(GGML_USE_HIP)
    if (!cuda_ctx->keepalive_registered) {
        ggml_cuda_keepalive::get().add_user();
        cuda_ctx->keepalive_registered = true;
    }
    ggml_cuda_keepalive::get().touch(cuda_ctx->device);
#endif
    if (trace_graph_host_timing) {
        t_device_us = ggml_time_us();
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;
    bool graph_enabled = false;
    bool graph_compatible = false;
    bool properties_changed = false;
    bool warmup_before = false;
    bool warmup_after = false;
    bool instance_before = false;

    const int  xchg     = ggml_cuda_xchg_begin(*cuda_ctx, cgraph);
    const bool has_xchg = xchg != 0;

    // R173 P2c: pending decode block cache resets go into the stream before this graph
    ggml_cuda_kv_pool_cache_graph_begin(*cuda_ctx, cgraph);
    if (ggml_cuda_graph_streams_experts(cuda_ctx, cgraph)) {
        ggml_cuda_lmoe_quiet(cuda_ctx->device);  // R196
    }
    ggml_cuda_expert_arena_begin(*cuda_ctx, cgraph);
    ggml_cuda_expert_cache_check(*cuda_ctx);
    ggml_cuda_expert_feed_busy(cuda_ctx, true);
    ggml_cuda_lmoe_busy(cuda_ctx, true);
    cuda_ctx->d149_slow_graph = ggml_cuda_graph_streams_experts(cuda_ctx, cgraph) || ggml_cuda_expert_arenas[cuda_ctx->device].shorts;
    if (cuda_ctx->d149_slow_graph) {
        ggml_cuda_lmoe_settle(*cuda_ctx, false);  // R185: whole tensors refill the caches
    }

#ifdef USE_CUDA_GRAPH
#if defined(GGML_USE_HIP) && defined(_WIN32)
    ggml_cuda_d149_finalize_last_graph(cuda_ctx);
#endif
    graph_key = ggml_cuda_graph_get_key(cgraph);
    if (trace_graph_host_timing) {
        t_key_us = ggml_time_us();
    }

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
    if (trace_graph_host_timing) {
        t_enabled_us = ggml_time_us();
    }

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    // R203: the scratch of a prompt graph lies in the expert arena and goes back to the caches after the prompt, so its address must not
    // stay in a captured graph: the replay wrote 4 KiB of logits into a cached expert
    graph_enabled = !cuda_ctx->cuda_graphs_runtime_disabled && graph->is_enabled() && !cuda_ctx->prompt_graph;
    warmup_before = graph->warmup_complete;
    instance_before = graph->instance != nullptr;
    if (graph_enabled) {
        graph_compatible = ggml_cuda_graph_check_compability(cuda_ctx, cgraph);
        if (trace_graph_host_timing) {
            t_compat_us = ggml_time_us();
        }
        if (graph_compatible) {
            properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            {
                // R173 P2c: a graph captured before a decode block cache existed has no invalidation after its
                // SET_ROWS (and reads in place): capture it again
                const uint64_t ep = ggml_cuda_kv_pool_cache_epoch();
                if (graph->kvpc_epoch != ep) {
                    graph->kvpc_epoch  = ep;
                    properties_changed = true;
                }
                // R177: the number of cached experts and their addresses are constants of the captured kernels
                const ggml_cuda_expert_arena & arena = ggml_cuda_expert_arenas[cuda_ctx->device];
                if (graph->arena_epoch != arena.epoch || graph->arena_active != arena.active) {
                    graph->arena_epoch  = arena.epoch;
                    graph->arena_active = arena.active;
                    properties_changed  = true;
                }
#if defined(GGML_USE_HIP)
                // R215: the number of blocks is a constant of the captured kernels
                if (const uint64_t e = ggml_cuda_kvg_epoch(*cuda_ctx); graph->kvg_epoch != e) {
                    graph->kvg_epoch   = e;
                    properties_changed = true;
                }
#endif
            }
#if defined(GGML_USE_HIP) && defined(_WIN32)
            {
                // D149: the handoff gets are part of the captured graph. R173 (section 3m): recapturing on a change
                // here instead of a new warm-up was measured neutral (ngram-v2 edits +0.2..0.4%) and not kept
                static thread_local std::vector<uintptr_t> sig;
                ggml_cuda_d149_pending_signature(cuda_ctx, sig);
                if (sig != graph->d149_sig) {
                    graph->d149_sig = sig;
                    properties_changed = true;
                }
                if (graph->d149_dirty) {
                    graph->d149_dirty = false;
                    properties_changed = true;
                }
            }
#endif
            if (trace_graph_host_timing) {
                t_props_us = ggml_time_us();
            }

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
    warmup_after = graph->warmup_complete;
#endif // USE_CUDA_GRAPH
    ggml_cuda_prefetch_graph_begin(*cuda_ctx, cgraph, use_cuda_graph);

    if (ggml_cuda_graph_trace_state_enabled()) {
        const ggml_tensor * first = cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr;
        const ggml_tensor * last  = cgraph->n_nodes > 0 ? cgraph->nodes[cgraph->n_nodes - 1] : nullptr;
        GGML_LOG_INFO(
            "%s: dev=%d key=%p first=%p first_op=%s first_name=%s "
            "first_ne=(%lld,%lld,%lld,%lld) last_op=%s last_name=%s "
            "last_ne=(%lld,%lld,%lld,%lld) uid=%zu nodes=%d enabled=%d "
            "compatible=%d props_changed=%d warmup_before=%d warmup_after=%d "
            "instance_before=%d use=%d update=%d\n",
                __func__, cuda_ctx->device, graph_key, (const void *) first,
                first ? ggml_op_name(first->op) : "none",
                first ? first->name : "",
            first ? (long long) first->ne[0] : -1LL,
            first ? (long long) first->ne[1] : -1LL,
            first ? (long long) first->ne[2] : -1LL,
            first ? (long long) first->ne[3] : -1LL,
            last ? ggml_op_name(last->op) : "none",
            last ? last->name : "",
            last ? (long long) last->ne[0] : -1LL,
            last ? (long long) last->ne[1] : -1LL,
            last ? (long long) last->ne[2] : -1LL,
            last ? (long long) last->ne[3] : -1LL,
                (size_t) cgraph->uid, cgraph->n_nodes,
                graph_enabled ? 1 : 0,
                graph_compatible ? 1 : 0,
                properties_changed ? 1 : 0,
                warmup_before ? 1 : 0,
                warmup_after ? 1 : 0,
                instance_before ? 1 : 0,
                use_cuda_graph ? 1 : 0,
                cuda_graph_update_required ? 1 : 0);
    }

#if defined(GGML_USE_HIP) && defined(_WIN32) && defined(USE_CUDA_GRAPH)
    if (ggml_cuda_d149_trace()) {
        GGML_LOG_INFO("D149 compute dev=%d graph=%p nodes=%d enabled=%d compat=%d changed=%d use=%d update=%d gets=%zu puts=%zu\n",
            cuda_ctx->device, (void *) cuda_ctx->cuda_graph(graph_key), cgraph->n_nodes, graph_enabled ? 1 : 0, graph_compatible ? 1 : 0,
            properties_changed ? 1 : 0, use_cuda_graph ? 1 : 0, cuda_graph_update_required ? 1 : 0,
            cuda_ctx->d149_pending.size(), cuda_ctx->cuda_graph(graph_key)->d149_puts.size());
    }
#endif
    if (r172_ns_enabled() && use_cuda_graph && cuda_graph_update_required && cgraph->n_nodes > 1000) {
        r172_ns_prepare(cuda_ctx, cgraph->n_nodes);  // R172 NS diagnostic (before the capture)
    }
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

#if defined(GGML_USE_HIP)
    ggml_cuda_graph_device_trace_slot * device_trace_slot = nullptr;
    // Recording an event immediately before stream capture would make the
    // capture boundary depend on an outstanding operation. Skip the rare
    // capture/update calls; steady direct execution and graph replay are the
    // D100 timing targets.
    if (trace_graph_device_timing && !(use_cuda_graph && cuda_graph_update_required)) {
        auto & slot = cuda_ctx->graph_device_trace_slots[
            cuda_ctx->graph_device_trace_cursor++ % ggml_backend_cuda_context::GRAPH_DEVICE_TRACE_SLOTS];

        if (slot.pending) {
            const hipError_t query_status = hipEventQuery(slot.end);
            if (query_status == hipSuccess) {
                float elapsed_ms = 0.0f;
                CUDA_CHECK(hipEventElapsedTime(&elapsed_ms, slot.start, slot.end));
                GGML_LOG_INFO(
                    "GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING: dev=%d key=%p nodes=%d uid=%zu "
                    "use=%d update=%d device_ms=%.3f flush=0\n",
                    cuda_ctx->device, slot.key, slot.nodes, (size_t) slot.uid,
                    slot.use ? 1 : 0, slot.update ? 1 : 0, elapsed_ms);
                slot.pending = false;
            } else if (query_status != hipErrorNotReady) {
                CUDA_CHECK(query_status);
            }
        }

        if (!slot.pending) {
            if (slot.start == nullptr) {
                CUDA_CHECK(hipEventCreateWithFlags(&slot.start, hipEventDefault));
                CUDA_CHECK(hipEventCreateWithFlags(&slot.end, hipEventDefault));
            }
            slot.key    = graph_key;
            slot.uid    = cgraph->uid;
            slot.nodes  = cgraph->n_nodes;
            slot.use    = use_cuda_graph;
            slot.update = cuda_graph_update_required;
            CUDA_CHECK(cudaEventRecord(slot.start, cuda_ctx->stream()));
            device_trace_slot = &slot;
        }
    }
#endif

#if defined(GGML_USE_HIP)
    ggml_cuda_timeline_rec timeline_rec = {};
    const bool timeline = ggml_cuda_timeline_enabled() && !(use_cuda_graph && cuda_graph_update_required);
    if (timeline) {
        ggml_cuda_timeline_begin(cuda_ctx, timeline_rec, cgraph->n_nodes, xchg == 2);
    }
    // D149: launch/completion latency probe. Spins on events after the launch to
    // find when the GPU reached the start marker and the end of the graph, in
    // host time. Synchronous: diagnostic only (GGML_TRACE_CUDA_GRAPH_LATENCY=1).
    static const bool trace_graph_latency = getenv("GGML_TRACE_CUDA_GRAPH_LATENCY") != nullptr;
    static thread_local cudaEvent_t lat_ev[GGML_CUDA_MAX_DEVICES][2] = {};
    int64_t lat_t0 = 0;
    if (trace_graph_latency && !(use_cuda_graph && cuda_graph_update_required)) {
        if (lat_ev[cuda_ctx->device][0] == nullptr) {
            CUDA_CHECK(hipEventCreateWithFlags(&lat_ev[cuda_ctx->device][0], hipEventDefault));
            CUDA_CHECK(hipEventCreateWithFlags(&lat_ev[cuda_ctx->device][1], hipEventDefault));
        }
        CUDA_CHECK(hipStreamSynchronize(cuda_ctx->stream()));
        lat_t0 = ggml_time_us();
        CUDA_CHECK(hipEventRecord(lat_ev[cuda_ctx->device][0], cuda_ctx->stream()));
    }
#endif

    const bool r172_pp = r172_pp_every() > 0 && !use_cuda_graph && cgraph->n_nodes > 1000;
    if (r172_pp) {
        r172_pp_begin(cuda_ctx);  // R172 PP diagnostic
    }
    if (r172_ns_enabled() && has_xchg && use_cuda_graph && !cuda_graph_update_required && cgraph->n_nodes > 1000) {
        r172_ns_report(cuda_ctx, cgraph);  // R191: of the graphs before this one, which cannot end without the other device
    }
    cuda_ctx->replayed = false;
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key,
        !has_xchg, xchg == 1);  // R191: the first of two devices, the launch of the second one does not wait for this one
#if defined(GGML_USE_HIP)
    if (cuda_ctx->lmoe != nullptr && !cuda_ctx->d149_slow_graph) {
        ggml_cuda_lmoe_loader::get(cuda_ctx->device).dirty = true;
    }
#endif
    if (r172_ns_enabled() && !has_xchg && use_cuda_graph && cgraph->n_nodes > 1000) {
        r172_ns_report(cuda_ctx, cgraph);  // R172 NS diagnostic
    }
    if (r172_pp) {
        r172_pp_end(cuda_ctx, cgraph);  // R172 PP diagnostic
    }

#if defined(GGML_USE_HIP)
    if (device_trace_slot != nullptr) {
        CUDA_CHECK(cudaEventRecord(device_trace_slot->end, cuda_ctx->stream()));
        device_trace_slot->pending = true;
    }
    if (timeline) {
        ggml_cuda_timeline_end(cuda_ctx, timeline_rec);
    }
    if (lat_t0 != 0) {
        const int64_t t_launched = ggml_time_us();
        CUDA_CHECK(hipEventRecord(lat_ev[cuda_ctx->device][1], cuda_ctx->stream()));
        while (hipEventQuery(lat_ev[cuda_ctx->device][0]) == hipErrorNotReady) {}
        const int64_t t_started = ggml_time_us();
        while (hipEventQuery(lat_ev[cuda_ctx->device][1]) == hipErrorNotReady) {}
        const int64_t t_done = ggml_time_us();
        CUDA_CHECK(hipStreamSynchronize(cuda_ctx->stream()));
        const int64_t t_sync = ggml_time_us();
        float dev_ms = 0.0f;
        CUDA_CHECK(hipEventElapsedTime(&dev_ms, lat_ev[cuda_ctx->device][0], lat_ev[cuda_ctx->device][1]));
        GGML_LOG_INFO("GGML_TRACE_CUDA_GRAPH_LATENCY: dev=%d nodes=%d use=%d launch_ms=%.3f start_seen_ms=%.3f done_seen_ms=%.3f sync_ms=%.3f device_ms=%.3f\n",
            cuda_ctx->device, cgraph->n_nodes, use_cuda_graph ? 1 : 0,
            (t_launched - lat_t0) / 1000.0, (t_started - lat_t0) / 1000.0, (t_done - lat_t0) / 1000.0,
            (t_sync - lat_t0) / 1000.0, dev_ms);
    }
#endif

    if (trace_graph_host_timing) {
        const int64_t t_end_us = ggml_time_us();
        GGML_LOG_INFO(
            "GGML_TRACE_CUDA_GRAPH_HOST_TIMING: dev=%d key=%p nodes=%d uid=%zu use=%d update=%d device_ms=%.3f key_ms=%.3f enabled_ms=%.3f compat_ms=%.3f props_ms=%.3f eval_ms=%.3f total_ms=%.3f\n",
            cuda_ctx->device, graph_key, cgraph->n_nodes, (size_t) cgraph->uid,
            use_cuda_graph ? 1 : 0, cuda_graph_update_required ? 1 : 0,
            (t_device_us - t_start_us) / 1000.0,
            (t_key_us - t_device_us) / 1000.0,
            (t_enabled_us - t_key_us) / 1000.0,
            (t_compat_us - t_enabled_us) / 1000.0,
            (t_props_us - t_compat_us) / 1000.0,
            (t_end_us - t_props_us) / 1000.0,
            (t_end_us - t_start_us) / 1000.0);
    }

    if (has_xchg && !use_cuda_graph) {
        ggml_cuda_xchg_end(*cuda_ctx);  // R191: the other device waits for this one
    }

#if defined(GGML_USE_HIP) && defined(_WIN32)
    if (!use_cuda_graph && !cuda_ctx->d149_pending.empty()) {
        // D149: direct execution with handoff gets: submit (a later put waits for their ack)
        ggml_cuda_submit(cuda_ctx->stream());
    }
    cuda_ctx->d149_pending.clear();
#ifdef USE_CUDA_GRAPH
    cuda_ctx->d149_last_graph  = cuda_ctx->cuda_graph(graph_key);
    cuda_ctx->d149_last_cgraph = cgraph;
#endif
#endif

    // D143 graph guard completes validation before this split reports success.
#if defined(GGML_USE_HIP) && defined(GGML_HIP_D143_FP8_Q4K)
    return ggml_cuda_d143_finish_graph(*cuda_ctx);
#else
    return GGML_STATUS_SUCCESS;
#endif
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    // RDNA4 ROCm path: graph optimizer can cause request-start hangs on some workloads.
    // Keep CUDA graphs available, but disable this optimization pass by default.
    static const bool allow_rdna4_graph_opt = [] {
        const char * env = getenv("GGML_CUDA_ALLOW_RDNA4_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!allow_rdna4_graph_opt && GGML_CUDA_CC_IS_RDNA4(cc)) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_INFO(
                "%s: disabling graph optimizer on RDNA4 by default (set GGML_CUDA_ALLOW_RDNA4_GRAPH_OPT=1 to override)\n",
                __func__
            );
            warned = true;
        }
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
    /* .tensor_get_batch        = */ NULL,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    snprintf(description, description_size, "%s", prop.name);
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

#if defined(_WIN32)
    size_t wddm_free = 0;
    size_t wddm_total = 0;
    if (ggml_cuda_get_wddm_budget_memory(device, &wddm_free, &wddm_total)) {
        *free = std::min(*free, wddm_free);
        if (wddm_total > 0) {
            *total = std::min(*total, wddm_total);
        }
    }
#endif
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}
