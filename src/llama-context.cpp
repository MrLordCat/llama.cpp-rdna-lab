#include "llama-context.h"

#include <algorithm>

#include "ggml.h"
#include "ggml-rpc.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"
#include "models/models.h"

#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

// V174: a scheduler compute buffer could not be allocated. At load this still fails the context; during
// decode the batch is refused with -2 and the reserve is retried on the next call, so a server keeps running.
struct llama_sched_alloc_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static bool llama_d143_batch_guard_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_GUARD");
        return value && (std::strcmp(value, "batch") == 0 || std::strcmp(value, "output") == 0);
    }();
    return enabled;
}

static bool llama_d143_output_guard_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_D143_FP8_GUARD");
        return value && std::strcmp(value, "output") == 0;
    }();
    return enabled;
}

static llm_graph_type llama_ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DECODER;
        case LLAMA_CONTEXT_TYPE_MTP:     return LLM_GRAPH_TYPE_DECODER_MTP;
        case LLAMA_CONTEXT_TYPE_BESIDE:  return LLM_GRAPH_TYPE_DECODER;
    }

    return LLM_GRAPH_TYPE_DECODER;
}

// RPC: pin the F16 cast of the single-sequence causal attention mask to the
// first non-RPC backend. The RPC server regenerates causal masks internally
// (FA src[3] = NULL), so the cast must not live on the RPC backend: the set is
// skipped by name in the RPC buffer, and the get is avoided by locality. Masks
// of a KV cache are written in f16 at once (R190) and have no cast to pin. The
// mask itself must stay on host (llama_kv_cache::set_input_kq_mask asserts
// a host buffer) and is filled locally.
//
// Additionally, pin every FA node ("__fattn__-<il>") to the backend that owns
// the layer's weights. Otherwise the mask pin above can pull the FA node (and
// with it the per-token KV-cache reads) to the local backend via the scheduler
// input-placement heuristic, which was measured to collapse decode throughput
// (RPC-3080 16k 27B: 3.5 tok/s vs 22.9 baseline).
static bool llama_backend_is_rpc(ggml_backend_t backend) {
#ifdef GGML_USE_RPC
    return ggml_backend_is_rpc(backend);
#else
    (void) backend;
    return false;
#endif
}

static void pin_causal_mask_to_local_backend(ggml_backend_sched_t sched, ggml_cgraph * gf, const llama_model * model) {
    ggml_backend_t local = nullptr;
    ggml_backend_t host  = nullptr;
    bool has_rpc = false;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (llama_backend_is_rpc(backend)) {
            has_rpc = true;
        }
        if (!llama_backend_is_rpc(backend) && local == nullptr) {
            local = backend;
        }
        if (ggml_backend_get_device(backend) != nullptr &&
            ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            host = backend;
        }
    }

    // The pins below are RPC-lane optimizations only. In a local (non-RPC)
    // lane the scheduler must keep its natural placement: with multi-device
    // backend types (e.g. two HIP/Vulkan devices) the weight-buffer match
    // would pin every "__fattn__-<il>" node to the first device and break
    // the -sm layer balance (measured ~-5% prefill, ROCm 49K).
    if (!has_rpc) {
        return;
    }

    // GGML_RPC_MASK_PIN_HOST: pin the F16 mask cast to the host backend
    // instead of the local GPU. The local-GPU pin forces the mask copy to the
    // GPU as its own scheduler split, and that copy waits on the previous
    // local GPU graph event (measured ~423 ms per 1024-token ubatch on the
    // 12K local-RPC lane). Because the server-side FA split reads the mask
    // from the GPU buffer, the server GRAPH_COMPUTE cannot start until that
    // wait finishes: server and local GPU serialize instead of overlapping.
    // With the mask on host, the RPC-side copy sources CPU directly (no GPU
    // event), the server graph starts right after its inputs, and the local
    // mask copy overlaps the server pass.
    ggml_backend_t mask_backend = std::getenv("GGML_RPC_MASK_PIN_HOST") != nullptr ? host : local;

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        const char * name = ggml_get_name(t);
        if (strcmp(name, "attn_inp_kq_mask (copy)") == 0) {
            if (mask_backend != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, t, mask_backend);
            }
        } else if (strncmp(name, "rs_s_copy", strlen("rs_s_copy")) == 0) {
            // recurrent state-copy indices (s_copy and its " (view)" slices):
            // llm_graph_input_rs::set_input asserts a host buffer, so pin to
            // the CPU backend. Local GDN/SSM layers then read the indices
            // locally instead of pulling 4 bytes from the RPC server each
            // ubatch (which forced a server-side GPU sync, ~90 ms per ubatch).
            if (host != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, t, host);
            }
        } else if (model != nullptr && strncmp(name, "__fattn__-", strlen("__fattn__-")) == 0) {
            // pin the FA node to the backend that owns this layer's weights
            const int il = atoi(name + strlen("__fattn__-"));
            if (il >= 0 && il < (int) model->layers.size()) {
                ggml_tensor * w = model->layers[il].attn_norm;
                if (w == nullptr) {
                    w = model->layers[il].wq;
                }
                if (w != nullptr && w->buffer != nullptr) {
                    ggml_backend_buffer_type_t wbuft = ggml_backend_buffer_get_type(w->buffer);
                    for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
                        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, b);
                        if (ggml_backend_get_default_buffer_type(backend) == wbuft) {
                            ggml_backend_sched_set_tensor_backend(sched, t, backend);
                            break;
                        }
                    }
                }
            }
        }
    }
}

static uint32_t llama_env_u32_clamped(const char * name, uint32_t fallback, uint32_t min_value, uint32_t max_value) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value) {
        return fallback;
    }

    if (parsed < (long) min_value) {
        return min_value;
    }
    if ((unsigned long) parsed > (unsigned long) max_value) {
        return max_value;
    }

    return (uint32_t) parsed;
}

static bool llama_env_bool(const char * name, bool fallback) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    if (std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "false") == 0 ||
        std::strcmp(value, "FALSE") == 0 ||
        std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "OFF") == 0 ||
        std::strcmp(value, "no") == 0 ||
        std::strcmp(value, "NO") == 0) {
        return false;
    }

    return true;
}

// R173 section 3v: the MTP capture settings are read from the environment once. llama_mtp_sparse_capture_pos runs
// for every row of a captured batch and once more per row of the logical batch for the staging capacity; three
// getenv calls per row cost ~25 ms per captured 1024-row ubatch on Windows (Qwen3.8, 8K prompt: ~110 ms).
struct llama_mtp_capture_env {
    uint32_t window;       // LLAMA_SPEC_PREFILL_WINDOW
    uint32_t stride;       // LLAMA_SPEC_PREFILL_SPARSE_STRIDE, or UINT32_MAX when not set (model default)
    uint32_t chunk;        // LLAMA_SPEC_PREFILL_SPARSE_CHUNK, unclamped
    int      align;        // LLAMA_SPEC_PREFILL_TAIL_ALIGN, -1 when not set (model default)
};

static const llama_mtp_capture_env & llama_mtp_env() {
    static const llama_mtp_capture_env env = [] {
        constexpr uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
        llama_mtp_capture_env e;
        e.window = llama_env_u32_clamped("LLAMA_SPEC_PREFILL_WINDOW", 256, 0, max_u32);
        const char * s = std::getenv("LLAMA_SPEC_PREFILL_SPARSE_STRIDE");
        e.stride = s != nullptr && s[0] != '\0' ? llama_env_u32_clamped("LLAMA_SPEC_PREFILL_SPARSE_STRIDE", 0, 0, max_u32 - 1) : max_u32;
        e.chunk  = llama_env_u32_clamped("LLAMA_SPEC_PREFILL_SPARSE_CHUNK",
#if defined(GGML_USE_HIP)
                4096,
#else
                0,
#endif
                0, max_u32);
        const char * a = std::getenv("LLAMA_SPEC_PREFILL_TAIL_ALIGN");
        e.align = a != nullptr ? (std::atoi(a) != 0 ? 1 : 0) : -1;
        return e;
    }();
    return env;
}

// D148, R184: the prompt tail of these models starts at a ubatch boundary and is captured in full. A draft row costs
// less than one more target ubatch (for nemochonk that is a second pass over the experts: +2 s in every turn).
// Must match common_speculative_prefill_tail_rows (common/speculative.cpp).
static bool llama_mtp_aligned_tail(const llama_model & model) {
    return model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_NEMOCHONK;
}

// D149: sparse prefix capture defaults. HIP: stride 32768 / chunk 4096 (D138, qwen35), but stride 0 for qwen4exp,
// whose draft rows are cheap: the sparse pass cost ~19% of L1 MTP prefill with no acceptance gain.
// Must match common_speculative_prefill_tail_rows (common/speculative.cpp).
static uint32_t llama_mtp_sparse_stride(const llama_model & model) {
    const uint32_t env = llama_mtp_env().stride;
    if (env != std::numeric_limits<uint32_t>::max()) {
        return env;
    }
#if defined(GGML_USE_HIP)
    return llama_mtp_aligned_tail(model) ? 0 : 32768;
#else
    GGML_UNUSED(model);
    return 0;
#endif
}

static uint32_t llama_mtp_sparse_chunk(uint32_t max_value) {
    return std::min(llama_mtp_env().chunk, max_value);
}

static bool llama_mtp_sparse_capture_pos(const llama_model & model, llama_pos pos, uint32_t n_tokens) {
    const uint32_t window = llama_mtp_env().window;
    if (window == 0 || n_tokens <= window) {
        return true;
    }

    const uint32_t stride = llama_mtp_sparse_stride(model);
    const uint32_t chunk  = std::min(stride, llama_mtp_sparse_chunk(std::numeric_limits<uint32_t>::max()));
    return stride > 0 && chunk > 0 && pos >= 0 && (uint32_t) pos % stride < chunk;
}

// D148: the largest logical batch whose NextN rows are all captured; must match
// common_speculative_prefill_tail_rows (common/speculative.cpp): the window, or with the prompt tail aligned to
// a ubatch boundary (LLAMA_SPEC_PREFILL_TAIL_ALIGN, default: llama_mtp_aligned_tail) window + n_ubatch - 1
static uint32_t llama_mtp_capture_all(const llama_model & model, const llama_cparams & cparams) {
    const uint32_t window = llama_mtp_env().window;
    const int      env    = llama_mtp_env().align;
    const bool align = env >= 0 ? env != 0 : llama_mtp_aligned_tail(model);
    return window + (align && window > 0 ? cparams.n_ubatch - 1 : 0);
}

static bool llama_mtp_sparse_capture_active(const llama_model & model, uint32_t n_tokens) {
    const uint32_t window = llama_mtp_env().window;
    const uint32_t stride = llama_mtp_sparse_stride(model);
    const uint32_t chunk  = llama_mtp_sparse_chunk(std::numeric_limits<uint32_t>::max());
    return window > 0 && n_tokens > window && stride > 0 && chunk > 0;
}

// R173 section 3v: the staging rows of a sparse batch start capture_all rows higher than those of the other batches
// (row 1 + capture_all + i for batch row i instead of 1 + i). The prompt tail (at most capture_all rows) then does not
// overwrite a deferred sparse block, so the draft context consumes the block after the tail is queued instead of
// draining the target pipeline before it (~210 ms on Qwen3.8 at 8K, two cards). Must match
// common_speculative_sparse_row_shift (common/speculative.cpp).
static uint32_t llama_mtp_sparse_row_shift(const llama_model & model, const llama_cparams & cparams, uint32_t n_tokens_cap) {
    return llama_mtp_sparse_capture_active(model, n_tokens_cap) ? llama_mtp_capture_all(model, cparams) : 0;
}

//
// llama_context
//

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // R184: the MTP context of nemochonk starts at the tail of a long prompt; the block has no position encoding, so
    // the hole in front of the tail changes nothing (the Qwen models pass by the M-RoPE rule)
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_NEMOCHONK)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_recurrent_partial_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model arch does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // D148 (upstream #31669): the delta-net rollback keeps one state and the inputs of the last ubatch; the
    // gdn op replays the kept tokens before the new ones. LLAMA_RS_REPLAY=0 keeps the per-token snapshot
    // planes. D171 gave qwen35 (the dense Qwen3.8) the same graph path; qwen35moe stays on the snapshots
    bool rs_seq_replay_raised = false; // n_rs_seq raised by params.n_rs_seq_replay (the verify widths grow with it)
    uint32_t n_rs_seq_base = cparams.n_rs_seq; // the depth before that raise (the MTP draft depth)
    {
        const char * env = getenv("LLAMA_RS_REPLAY");
        const bool   off = env != nullptr && atoi(env) == 0;
        const bool   can_replay = !off && (model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN35 ||
                                           model.arch == LLM_ARCH_NEMOCHONK);
        if (model.arch == LLM_ARCH_NEMOCHONK && !can_replay) {
            cparams.n_rs_seq = n_rs_seq_base = 0;  // its graph has no snapshot planes
        }
        // D169 v2.2: a deeper rollback asked only from replay archs (ngram v2 drafts up to 63 tokens). Replay keeps
        // one state plus the inputs of the pending tokens; snapshot planes would need a full state per token
        // LLAMA_RS_SEQ_REPLAY=N asks for it from any caller (llama-perplexity: the numerics of the replay path)
        uint32_t n_replay = params.n_rs_seq_replay;
        if (const char * e = getenv("LLAMA_RS_SEQ_REPLAY"); e != nullptr && atoi(e) > 0) {
            n_replay = std::max<uint32_t>(n_replay, (uint32_t) atoi(e));
        }
        // the MTP draft context keeps no recurrent state of the target
        if (can_replay && n_replay > cparams.n_rs_seq && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
            rs_seq_replay_raised = params.n_rs_seq_replay > cparams.n_rs_seq;
            cparams.n_rs_seq = n_replay;
        }
        cparams.rs_replay = cparams.n_rs_seq > 0 && can_replay;
        if (cparams.n_rs_seq > 0) {
            LLAMA_LOG_INFO("%s: n_rs_seq = %u, rs_replay = %s\n", __func__, cparams.n_rs_seq, cparams.rs_replay ? "true" : "false");
        }
    }

    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.ctx_type         = params.ctx_type;
    cparams.n_outputs_max    = params.n_outputs_max;
    cparams.nextn_layer_offset = 0;
    cparams.yarn_ext_factor  = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings       = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.embeddings_layer_inp.resize(hparams.n_layer, false);
    embd_layer_inp.resize(hparams.n_layer);
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;
    cparams.pooling_type     = params.pooling_type;
    cparams.warmup           = false;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    if (hparams.n_tp > 1) {
        static std::atomic<int32_t> next{0};
        cparams.tp_channel = next++;
        if (cparams.cb_eval != nullptr) {
            // it computes a graph in pieces and waits after each: the devices could not meet
            throw std::runtime_error("an eval callback does not work with tensor parallelism (LLAMA_TP=0 turns it off)");
        }
    }
    cparams.ctx_other         = params.ctx_other;

    // a vocab-only model has no tensors at all (llama-tokenize)
    if (!hparams.vocab_only && (model.tok_embd == nullptr || model.output == nullptr) && cparams.ctx_other == nullptr) {
        throw std::runtime_error("model requires ctx_other for shared token embeddings or output head");
    }

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = true;

    // D147: only qwen4exp builds the hyper-connection ops; LLAMA_QWEN4EXP_FUSED_HC=0 forces the unfused graph
    {
        const char * env_fhc = std::getenv("LLAMA_QWEN4EXP_FUSED_HC");
        const bool   off_fhc = env_fhc != nullptr && (std::strcmp(env_fhc, "0") == 0 || std::strcmp(env_fhc, "off") == 0);
        cparams.fused_dsv4_hc = model.arch == LLM_ARCH_QWEN4EXP && !off_fhc;
        cparams.auto_fhc      = cparams.fused_dsv4_hc;
    }

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // 2026-12-21 (found reviewing rdna-boosts PR #576, a port of D169): the replay rollback drops only what the last
    // ubatch kept pending, so a verify of n_rs_seq + 1 rows must fit in one ubatch. With ngram v2 (63) and -ub 32 a
    // long verify was split, its rollback failed and every request with a rejected draft answered HTTP 500 ("Invalid
    // input batch"). The raised depth is lowered to n_ubatch - 1; the server caps its drafts at llama_n_rs_seq().
    if (rs_seq_replay_raised && cparams.n_rs_seq + 1 > cparams.n_ubatch) {
        const uint32_t n_fit = std::max(n_rs_seq_base, cparams.n_ubatch > 1 ? cparams.n_ubatch - 1 : 0u);
        LLAMA_LOG_WARN("%s: n_rs_seq %u lowered to %u: a verify of n_rs_seq + 1 rows must fit in one ubatch (n_ubatch = %u)\n",
                __func__, cparams.n_rs_seq, n_fit, cparams.n_ubatch);
        cparams.n_rs_seq     = n_fit;
        cparams.rs_replay    = cparams.rs_replay && cparams.n_rs_seq > 0;
        rs_seq_replay_raised = cparams.n_rs_seq > n_rs_seq_base;
    }
    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;

    // Speculative MTP verification submits tiny multi-token batches (1 target token
    // plus a few drafts). Treat those as TG work so a high PP ubatch can speed up
    // prefill without forcing generation through the ubatch-sized PP scheduler.
    const uint32_t tg_seq_tokens_default_base = hparams.nextn_predict_layers > 0 ? 16u : 1u;
    uint32_t tg_seq_tokens_default = tg_seq_tokens_default_base;
    // D169 v2.4: a rollback raised for long drafts (ngram v2 next to MTP) verifies up to n_rs_seq + 1 rows; wider
    // than the decode scheduler, each verify re-reserved the prompt scheduler that LLAMA_TG_DROP_PP_SCHED frees.
    // The MTP draft context catches up on the same batches, so it takes the limit of its target
    if (rs_seq_replay_raised) {
        tg_seq_tokens_default = std::max(tg_seq_tokens_default, cparams.n_rs_seq + 1);
    }
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr) {
        tg_seq_tokens_default = std::max(tg_seq_tokens_default, params.ctx_other->sched_tg_max_seq_tokens);
    }
    sched_tg_max_seq_tokens = llama_env_u32_clamped(
            "LLAMA_TG_SCHED_MAX_SEQ_TOKENS",
            std::min(tg_seq_tokens_default, std::max(1u, cparams.n_ubatch)),
            1u,
            std::max(1u, cparams.n_ubatch));
    // R238: the draft head of NemoChonk keeps them. They are 62 MiB, which every prompt has to find anyway, and a new scheduler
    // per request costs 20 ms of a chat turn
    const bool keep_inactive_pp = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_NEMOCHONK;
    const bool drop_inactive_pp_default =
            !keep_inactive_pp &&
            !hparams.no_alloc &&
            cparams.n_seq_max == 1 &&
            cparams.n_ubatch > sched_tg_max_seq_tokens;
    sched_drop_inactive_pp = llama_env_bool("LLAMA_TG_DROP_PP_SCHED", drop_inactive_pp_default);

    // D148: graph slots default on for the qwen4exp MTP draft context only (validated there). The
    // target's TG compute buffers grow with the context: three extra target schedulers at 98K context
    // oversubscribed the VRAM and WDDM paging made prefill 10x slower, so the target opts in with
    // LLAMA_TG_GRAPH_SLOTS_TARGET=N. Other MTP models opt in with LLAMA_TG_GRAPH_SLOTS=N.
    // D169 v2.4: a target verifying long drafts parks graphs, so the verify-width graphs, the decode graph and the
    // decode graph that replays the kept tokens after a partial accept are all kept (a switch rebuilt and re-split
    // the graph, 5-7 ms on Qwen4, twice per draft). R173: three, not two - ngram-v2 without MTP verifies two widths
    // (64 rows, and 32 after a re-anchor), so four graphs rotate; with two slots the LRU rebuilt one after most
    // drafts (ROCm also re-captures it). Slots are made on demand: the third costs no VRAM until a fourth graph
    // appears (+0..83 MB measured). Edit tasks at 98K: Q4 ROCm +1.9%, Q4 Vulkan +1.8%, Q6 Vulkan +17% (ru_edit 3.8x
    // on the full card), same texts.
    tg_wide_verify = rs_seq_replay_raised && sched_tg_max_seq_tokens > tg_seq_tokens_default_base;
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        tg_graph_slots_max = llama_env_u32_clamped("LLAMA_TG_GRAPH_SLOTS",
                model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_NEMOCHONK ? 3u : 0u, 0u, 8u);
    } else {
        // R184: the drafts of nemochonk have any length up to n_rs_seq; a new width rebuilt the graph (5 ms of a 20 ms
        // pass). One graph per width, and the one-token graph with and without tokens to replay
        const uint32_t n_widths = model.arch == LLM_ARCH_NEMOCHONK && cparams.n_rs_seq > 0 && cparams.n_rs_seq < 8 ? cparams.n_rs_seq + 1 : 0u;
        tg_graph_slots_max = llama_env_u32_clamped("LLAMA_TG_GRAPH_SLOTS_TARGET",
                std::max(tg_wide_verify ? 3u : 0u, n_widths), 0u, 8u);
        tg_graph_slots_asked = getenv("LLAMA_TG_GRAPH_SLOTS_TARGET") != nullptr;
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: tg_max_seq_tokens = %u\n", __func__, sched_tg_max_seq_tokens);
    if (sched_drop_inactive_pp) {
        LLAMA_LOG_INFO("%s: TG scheduler will release inactive PP buffers after prefill (LLAMA_TG_DROP_PP_SCHED=0 to disable)\n", __func__);
    }
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
                // R200
                if (auto * flush = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_flush")) {
                    flush_fns.emplace_back(backend.get(), flush);
                }
                if (late.begin == nullptr) {
                    late.begin = (decltype(late.begin)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gate_begin");
                    late.patch = (decltype(late.patch)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gate_patch");
                    late.open  = (decltype(late.open))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_gate_open");
                }
            }
        }

        // R200: the MTP head and its target work in turn, so they take one queue of each device
        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr) {
            share_queues(*params.ctx_other);
            for (const auto & q : shared_queues) {
                LLAMA_LOG_INFO("%s: shares the queue of %s with the target\n", __func__, ggml_backend_name(q.second));
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k   =*/ params.type_k,
            /*.type_v   =*/ params.type_v,
            /*.swa_full =*/ params.swa_full,
        };

        if (params.ctx_type == LLAMA_CONTEXT_TYPE_BESIDE) {
            const auto * other = params.ctx_other ? dynamic_cast<llama_memory_hybrid *>(params.ctx_other->memory.get()) : nullptr;
            beside.buf = params.ctx_other ? params.ctx_other->beside_buffer() : nullptr;
            if (other == nullptr || beside.buf == nullptr) {
                throw std::runtime_error("no context to work beside, or no compute buffer for prompts");
            }
            beside.base = ggml_backend_buffer_get_base(beside.buf);
            beside.size = ggml_backend_buffer_get_size(beside.buf);
            memory.reset(new llama_memory_hybrid(model, *other, cparams.n_rs_seq, beside.buf));
        } else {
            memory.reset(model.create_memory(params_mem, cparams));
        }

        // R187: with MTP the target keeps one decode graph per draft width, and every step of n_kv rebuilt them all
        // (8 graphs, 15-20 ms each, per 256 tokens). Other contexts keep the step of 256: another n_kv adds the same
        // numbers in another order, so their reference answers would move for nothing
        if (auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
            const bool many_graphs = model.arch == LLM_ARCH_NEMOCHONK && tg_graph_slots_max > 0;
            const uint32_t n_pad = llama_env_u32_clamped("LLAMA_KV_DECODE_PAD", many_graphs ? 1024u : 0u, 0u, 65536u);
            mem->get_mem_attn()->set_decode_pad(n_pad);
            if (auto * idx = mem->get_mem_idx()) {
                idx->set_decode_pad(n_pad);
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        backend_buft_pp = backend_buft;
        if (params.ctx_type != LLAMA_CONTEXT_TYPE_MTP && !hparams.no_alloc) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                auto * dev = ggml_backend_get_device(backend_ptrs[i]);
                auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto * get_buft = reg ? (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t))
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_expert_arena_buffer_type") : nullptr;
                if (ggml_backend_buffer_type_t buft = get_buft ? get_buft(dev) : nullptr) {
                    backend_buft_pp[i] = buft;
                    expert_arena_set_decode = (decltype(expert_arena_set_decode))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_expert_arena_set_decode");
                    expert_arena_batch = (decltype(expert_arena_batch))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_expert_arena_batch");
                }
            }
            if (expert_arena_set_decode != nullptr) {
                // the PP buffers serve decode where they are; freeing them would only cost a new reserve per prompt
                sched_drop_inactive_pp = false;
                // room for the slices of a short prompt, see expert_arena_ubatch
                if (getenv("LLAMA_TG_SCHED_MAX_SEQ_TOKENS") == nullptr) {
                    sched_tg_max_seq_tokens = std::max(sched_tg_max_seq_tokens, std::min(model.arch == LLM_ARCH_NEMOCHONK ? 16u : 32u, cparams.n_ubatch));
                }
                LLAMA_LOG_INFO("%s: the PP compute buffers live in the expert arena and stay reserved\n", __func__);
            }
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.blocks() &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            model.hparams.n_tp == 1 && // both devices already work on the same ubatch
            !model.has_tensor_overrides();

        if (pipeline_parallel && model.hparams.nextn_predict_layers > 0) {
            const char * mtp_pp = std::getenv("LLAMA_MTP_PIPELINE_PARALLEL");
            if (mtp_pp != nullptr && std::strcmp(mtp_pp, "0") == 0) {
                pipeline_parallel = false;
                LLAMA_LOG_INFO("%s: pipeline parallelism disabled for NextN/MTP model by LLAMA_MTP_PIPELINE_PARALLEL=0\n", __func__);
            }

            bool has_vulkan_backend = false;
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                }

                const char * dev_name = ggml_backend_dev_name(ggml_backend_get_device(backend.get()));
                if (std::strncmp(dev_name, "Vulkan", 6) == 0) {
                    has_vulkan_backend = true;
                    break;
                }
            }

            const bool force_mtp_pp = mtp_pp != nullptr && std::strcmp(mtp_pp, "1") == 0;
            const char * force_vk_mtp_pp = std::getenv("LLAMA_VK_MTP_PIPELINE_PARALLEL");
            if (pipeline_parallel && has_vulkan_backend && !force_mtp_pp &&
                    (force_vk_mtp_pp == nullptr || std::strcmp(force_vk_mtp_pp, "1") != 0)) {
                pipeline_parallel = false;
                LLAMA_LOG_INFO("%s: pipeline parallelism disabled for Vulkan NextN/MTP model "
                        "(set LLAMA_MTP_PIPELINE_PARALLEL=1 to force-enable)\n", __func__);
            }
        }

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    for (auto & copy : state_async) {
        if (copy.dst != nullptr) {
            // the owner of dst may be gone: wait for the devices, drop the data
            for (const auto & backend : backends) {
                ggml_backend_synchronize(backend.get());
            }
            copy.dst = nullptr;
        }
    }
    if (!model.hparams.no_alloc) {
        // Ensure the PP scheduler is in `sched` for buffer size validation
        // (backend_buf_exp_size was recorded from the PP scheduler)
        if (sched_tg && sched_is_tg) {
            std::swap(sched, sched_tg);
        }
        if (sched_is_tg && !sched_tg) {
            LLAMA_LOG_DEBUG("%s: PP scheduler was released; skipping PP compute buffer size validation\n", __func__);
        } else {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_t             backend = backend_ptrs[i];
                ggml_backend_buffer_type_t buft    = backend_buft[i];

                const size_t size_exp = backend_buf_exp_size[i];
                const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                if (size_exp == size_act) {
                    LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                        __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
                } else {
                    LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                        __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
                }
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::sched_release_inactive_pp() {
    if (!sched_drop_inactive_pp || !sched_is_tg || !sched_tg) {
        return;
    }

    beside_revoke();
    ggml_backend_sched_synchronize(sched_tg.get());
    sched_tg.reset();
    gf_res_prev_tg.reset();

    LLAMA_LOG_DEBUG("%s: released inactive PP scheduler; it will be rebuilt before the next PP batch\n", __func__);
}

// R177: with an expert arena a prompt graph streams every expert tensor and takes the VRAM of the cached experts, a few
// seconds and a cold cache even for a short message. Up to LLAMA_EXPERT_ARENA_SMALL_BATCH tokens (0 = off)
// a batch runs on the decode scheduler instead, in slices whose experts surely fit the caches.
// R194: other models than NemoChonk fetch the experts over PCIe for every slice again; since R179 a prompt graph copies only
// the experts it needs, once, and is faster from about 40 tokens on. R195: NemoChonk, whose experts the CPU computes too, has a
// path of its own for short prompts (runtime_expert_prompt.inc), which is faster from 17 tokens on and keeps the cached experts.
uint32_t llama_context::expert_arena_ubatch(uint32_t n_tokens) const {
    static const int n_env = [] {
        const char * e = getenv("LLAMA_EXPERT_ARENA_SMALL_BATCH");
        return e != nullptr ? std::max(0, atoi(e)) : -1;
    }();
    const uint32_t n_max = n_env >= 0 ? (uint32_t) n_env : model.arch == LLM_ARCH_NEMOCHONK ? 16u : 32u;
    // a verify of drafts (up to n_rs_seq + 1 rows) must stay one ubatch: the rollback drops what the last one kept
    if (expert_arena_batch == nullptr || (!sched_tg && !sched_is_tg) || n_tokens <= 1 || n_tokens > n_max ||
            (cparams.n_rs_seq > 0 && n_tokens <= cparams.n_rs_seq + 1)) {
        return 0;
    }
    int n = (int) sched_tg_max_seq_tokens;
    for (auto * backend : backend_ptrs) {
        // only backends of the arena's registry know the function's argument
        auto * dev = ggml_backend_get_device(backend);
        auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_expert_arena_batch") != nullptr) {
            n = std::min(n, expert_arena_batch(backend, (int) model.hparams.n_expert_used));
        }
    }
    return (uint32_t) std::max(0, n);
}

bool llama_context::tg_graph_slots_active(const llama_ubatch & ubatch) const {
    GGML_UNUSED(ubatch);
    // D148: only the decode-shaped TG scheduler of an MTP draft context or of a target that emits h_nextn
    return tg_graph_slots_max > 0 && tg_graph_slot_max_nodes > 0 && sched_is_tg && !graph_reuse_disable &&
           (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || cparams.embeddings_nextn || tg_wide_verify || tg_graph_slots_asked);
}

void llama_context::tg_graph_slots_reset() {
    for (auto & slot : tg_graph_slots) {
        if (slot.sched) {
            ggml_backend_sched_synchronize(slot.sched.get());
        }
    }
    tg_graph_slots.clear();
}

void llama_context::sched_cache_nextn_tg() {
    if (!sched_cache_nextn_tg_enabled || !cparams.embeddings_nextn || (!sched_tg && !sched_is_tg)) {
        return;
    }

    synchronize();

    if (sched_is_tg) {
        sched_tg_nextn_cache = std::move(sched);
        gf_res_prev_tg_nextn_cache = std::move(gf_res_prev);

        sched = std::move(sched_tg);
        gf_res_prev = std::move(gf_res_prev_tg);
    } else {
        sched_tg_nextn_cache = std::move(sched_tg);
        gf_res_prev_tg_nextn_cache = std::move(gf_res_prev_tg);
    }

    sched_tg_nextn_cache_masked = cparams.embeddings_nextn_masked;
    sched_is_tg = false;

    LLAMA_LOG_DEBUG("%s: retained warmed NextN TG scheduler\n", __func__);
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    beside_revoke();

    LLAMA_LOG_DEBUG("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    // R176: the graphs are reserved with the top-k tail at its capacity (see sched_reserved_logits_topk)
    const int32_t topk_cap = logits_topk_reserve_enabled() ? graph_logits_topk() : 0;
    logits_full = {}; // R183: the graph that holds them goes away

    const uint32_t n_seqs = cparams.n_seq_max;
    // V174 fix 4: n_ubatch_run is cparams.n_ubatch unless decode() stepped it down after a failed reserve
    if (n_ubatch_run == 0 || n_ubatch_run > cparams.n_ubatch) {
        n_ubatch_run = cparams.n_ubatch;
    }
    const uint32_t n_tokens = std::min(cparams.n_ctx, n_ubatch_run);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    // R182: after a decode the prompt scheduler waits in sched_tg. Bring it back, so that the reset below frees its compute
    // buffer before the new one is reserved. It used to live until the new decode scheduler replaced it: two prompt buffers
    // at once, and in an expert arena the new one went below the prefetch ring for good and took the rows of the caches.
    if (sched_is_tg && sched_tg) {
        std::swap(sched, sched_tg);
        std::swap(gf_res_prev, gf_res_prev_tg);
        sched_is_tg = false;
    }

    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft_pp.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // resolve automatic Flash Attention use
    if (cparams.auto_fa) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for Flash Attention check");
        }

        const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FATTN) + 1;
        bool fa_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            ggml_backend_dev_t device_fa = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

            // TODO: instead of the tensor names, use a map to keep track of which (FA) tensors belong to which layer
            GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FATTN "-", prefix_len) == 0);
            const int il = std::stoi(n->name + prefix_len);
            ggml_backend_dev_t device_kv = memory ? memory->get_layer_device(il) : nullptr;
            if (device_kv == nullptr) {
                device_kv = model.dev_layer(il);
            }
            if (device_fa != device_kv) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the Flash Attention tensor "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_fa));
                // FIXME: fa_device_mismatch logic is wrong for --no-kv-offload, but this is broken anyways
                fa_device_mismatch = true;
                break;
            }
        }

        if (fa_device_mismatch) {
            cparams.flash_attn = false;
            LLAMA_LOG_WARN("%s: Flash Attention was auto, set to disabled\n", __func__);
        } else {
            cparams.flash_attn = true;
            LLAMA_LOG_INFO("%s: Flash Attention was auto, set to enabled\n", __func__);
        }

        cparams.auto_fa = false;
    }

    // R190: cell ranges instead of the dense mask, where every flash attention of the graph runs on a ROCm card that takes them.
    // Models that select cells (indexer_top_k) read the dense mask elsewhere; with several sequences the cells interleave.
    cparams.fa_range = false;
    const char * env_fa_range = std::getenv("LLAMA_FA_RANGE");
    if (cparams.flash_attn && memory && cparams.n_seq_max == 1 && model.hparams.indexer_top_k == 0 &&
            (env_fa_range == nullptr || std::atoi(env_fa_range) != 0)) {
        cparams.fa_range = true;
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for the Flash Attention range check");
        }
        int n_range = 0;
        bool ok = true;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[3] && n->src[3]->type == GGML_TYPE_I32) {
                ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));
                ok = ok && strncmp(ggml_backend_dev_name(dev), "ROCm", 4) == 0 && ggml_backend_dev_supports_op(dev, n);
                n_range++;
            }
        }
        cparams.fa_range = ok && n_range > 0;
        LLAMA_LOG_INFO("%s: Flash Attention mask: %s\n", __func__, cparams.fa_range ? "cell ranges" : "dense");
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", __func__);

        if (cparams.fused_gdn_ar) {
            auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (autoregressive)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_AR) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_AR "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ar = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (autoregressive) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (autoregressive) enabled\n", __func__);
            }
        }

        if (cparams.fused_gdn_ch) {
            // more than one token in the batch per sequence in order to take the chunked path
            // note: n_outputs must match n_tokens for embedding models with mean/rank pooling,
            // because build_pooling creates inp_mean with shape [n_tokens, n_seqs] and multiplies
            // it with t_embd which is reduced to [n_outputs, ...] via out_ids. if n_outputs != n_tokens,
            // the ggml_mul_mat assertion fails. this matches the pp reservation below (line ~553).
            const uint32_t n_tokens_ch = 16*n_seqs;
            auto * gf = graph_reserve(n_tokens_ch, n_seqs, n_tokens_ch, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (chunked)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_CH) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_CH "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ch = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (chunked) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (chunked) enabled\n", __func__);
            }
        }

        cparams.auto_fgdn = false;
    }

    // D147: the fused hyper-connection ops (upstream #28901) only exist on some backends; keep them
    // where every layer's device runs them and fall back to the unfused graph otherwise
    if (cparams.auto_fhc) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for fused hyper-connection check");
        }

        bool fhc_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf) && !fhc_device_mismatch; i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_DSV4_HC_PRE && n->op != GGML_OP_DSV4_HC_POST) {
                continue;
            }
            // nodes are named "<name>-<il>" by the graph callback
            const char * dash = std::strrchr(n->name, '-');
            if (dash == nullptr) {
                continue;
            }
            const int il = std::atoi(dash + 1);
            ggml_backend_dev_t device_op = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));
            ggml_backend_dev_t device_l  = model.dev_layer(il);
            if (device_op != device_l) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused hyper-connection op %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_l), ggml_op_desc(n), ggml_backend_dev_name(device_op));
                fhc_device_mismatch = true;
            }
        }

        if (fhc_device_mismatch) {
            cparams.fused_dsv4_hc = false;
            LLAMA_LOG_WARN("%s: fused hyper-connection ops not supported, set to disabled\n", __func__);
        } else {
            LLAMA_LOG_INFO("%s: fused hyper-connection ops enabled\n", __func__);
        }

        cparams.auto_fhc = false;
    }

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    const uint32_t n_outputs_pp_requested = sched_reserve_pp_outputs == 0 ? n_seqs : sched_reserve_pp_outputs;
    const uint32_t n_outputs_pp_reserve = n_outputs_pp_requested == uint32_t(-1) ?
            n_tokens : std::min(n_tokens, std::max(n_seqs, n_outputs_pp_requested));
    if (n_outputs_pp_reserve != n_tokens) {
        LLAMA_LOG_DEBUG("%s: PP reserve outputs %u -> %u\n", __func__, n_tokens, n_outputs_pp_reserve);
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp_reserve, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft_pp.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp_reserve, mctx.get());
            }
            if (!gf) {
                throw llama_sched_alloc_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw llama_sched_alloc_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // R192: some prompt batches come in one part, such as the one after a draft that is replayed: they need more
    if (model.hparams.n_tp > 1) {
        cparams.tp_whole = true;
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp_reserve, mctx.get(), model.hparams.no_alloc);
        cparams.tp_whole = false;
        if (!gf) {
            throw llama_sched_alloc_error("failed to allocate compute pp buffers");
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: not sure if the following graph would be worst case for multi-stream KV caches:
        //
        // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
        //
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp_reserve, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw llama_sched_alloc_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_DEBUG("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    // Build a separate TG (token generation) scheduler with a small compute buffer.
    // During decode and speculative verification, we switch to this scheduler so the GPU
    // compute buffer does not occupy cache bandwidth with unused PP-sized scratch memory.
    //
    if (sched_tg_nextn_cache &&
            cparams.embeddings_nextn &&
            sched_tg_nextn_cache_masked == cparams.embeddings_nextn_masked) {
        sched_tg = std::move(sched_tg_nextn_cache);
        gf_res_prev_tg = std::move(gf_res_prev_tg_nextn_cache);
        sched_is_tg = false;

        LLAMA_LOG_DEBUG("%s: restored warmed NextN TG scheduler\n", __func__);
    } else {
        const uint32_t n_seq_tokens_tg = std::max<uint32_t>(
                1u,
                std::min<uint32_t>(
                    sched_tg_max_seq_tokens,
                    std::max<uint32_t>(1u, n_tokens / std::max<uint32_t>(1u, n_seqs))));
        const uint32_t n_tokens_tg = n_seq_tokens_tg*n_seqs;
        const size_t max_nodes_tg = this->graph_max_nodes(n_tokens_tg);
        gf_res_prev_tg.reset(new llm_graph_result(max_nodes_tg));
        tg_graph_slot_max_nodes = max_nodes_tg;

        // Temporarily swap sched ↔ sched_tg so graph_reserve() uses sched_tg
        sched_tg.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes_tg, false, cparams.op_offload));
        std::swap(sched, sched_tg);

        auto * gf = graph_reserve(n_tokens_tg, n_seqs, n_tokens_tg, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            LLAMA_LOG_WARN("%s: failed to reserve TG compute buffers, dual-sched disabled\n", __func__);
            std::swap(sched, sched_tg);
            sched_tg.reset();
        } else {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_t             backend = backend_ptrs[i];
                ggml_backend_buffer_type_t buft    = backend_buft[i];
                const size_t sz = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                if (sz > 1) {
                    LLAMA_LOG_DEBUG("%s: %10s TG compute buffer size = %8.2f MiB\n", __func__,
                            ggml_backend_buft_name(buft),
                            sz / 1024.0 / 1024.0);
                }
            }
            std::swap(sched, sched_tg);
        }

        sched_is_tg = false; // PP scheduler is active after reserve
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_DEBUG("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_DEBUG("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_DEBUG("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_DEBUG("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_DEBUG("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    sched_reserved_pp_outputs = sched_reserve_pp_outputs;
    sched_reserved_logits_topk = topk_cap;
}

bool llama_context::d143_begin_batch() {
    if (d143_poisoned) return false;
    if (cparams.cb_eval) {
        LLAMA_LOG_ERROR("D143 batch guard does not publish intermediate callback results\n");
        d143_poisoned = true;
        return false;
    }
    if (!d143_hooks_initialized) {
        d143_hooks_initialized = true;
        for (const auto & backend : backends) {
            auto * device = ggml_backend_get_device(backend.get());
            if (!device) continue;
            auto * reg = ggml_backend_dev_backend_reg(device);
            auto begin = reinterpret_cast<d143_check_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_d143_begin_batch"));
            auto finish = reinterpret_cast<d143_check_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_d143_finish_batch"));
            if (begin && finish) d143_hooks.push_back({backend.get(), begin, finish});
        }
        if (d143_hooks.empty()) {
            LLAMA_LOG_ERROR("D143 batch guard requested without an opt-in backend\n");
            d143_poisoned = true;
            return false;
        }
    }
    bool ok = true;
    for (const auto & hook : d143_hooks) {
        if (hook.begin(hook.backend) != GGML_STATUS_SUCCESS) ok = false;
    }
    if (!ok) d143_poisoned = true;
    return ok;
}

void llama_context::d143_finish_batch() {
    bool ok = !d143_poisoned;
    // Check every device: never clear or ignore the peer's pending flags.
    for (const auto & hook : d143_hooks) {
        if (hook.finish(hook.backend) != GGML_STATUS_SUCCESS) ok = false;
    }
    if (!ok) {
        if (!d143_poisoned) LLAMA_LOG_ERROR("D143 batch rejected: outputs withheld; recreate llama context\n");
        d143_poisoned = true;
        n_outputs = 0;
        std::fill(output_ids.begin(), output_ids.end(), -1);
        output_swaps.clear();
    }
}

// D145 diagnostic: LLAMA_DECODE_TIMELINE=1 logs, per single-token decode,
// the host time inside llama_decode, the time blocked in synchronize()
// (GPU completion plus output copies) and the remaining time between calls
// (sampling and server loop). Disabled by default.
static bool llama_decode_timeline_enabled() {
    static const bool enabled = getenv("LLAMA_DECODE_TIMELINE") != nullptr;
    return enabled;
}
static int64_t llama_decode_timeline_sync_us = 0;

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    const int64_t t_sync_start_us = llama_decode_timeline_enabled() ? ggml_time_us() : 0;

    ggml_backend_sched_synchronize(sched.get());

    // also sync the non-active scheduler if it exists (may have pending async work)
    if (sched_tg && sched_is_tg == false) {
        ggml_backend_sched_synchronize(sched_tg.get());
    } else if (sched_tg && sched_is_tg == true) {
        // sched is currently tg, sched_tg is pp — sync happened above via sched
        // nothing extra needed
    }

    if (llama_decode_timeline_enabled()) {
        llama_decode_timeline_sync_us += ggml_time_us() - t_sync_start_us;
    }

    // the older copy first: both may have the same destination
    for (int i = 0; i < 2; i++) {
        state_async_finish(state_async[(state_async_next + i) % 2]);
    }

    // Output copies and all queued ubatches are complete before validation.
    if (llama_d143_batch_guard_enabled()) d143_finish_batch();

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        gf_res_prev->reset();
        if (gf_res_prev_tg) { gf_res_prev_tg->reset(); }
        tg_graph_slots_reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, n_ubatch_run > 0 ? n_ubatch_run : cparams.n_ubatch);
        const uint32_t n_outputs_pp_requested = sched_reserve_pp_outputs == 0 ? n_seqs : sched_reserve_pp_outputs;
        const uint32_t n_outputs_pp_reserve = n_outputs_pp_requested == uint32_t(-1) ?
            n_tokens : std::min(n_tokens, std::max(n_seqs, n_outputs_pp_requested));

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp_reserve, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

void llama_context::set_logits_sink(llama_logits_sink sink, void * user_data) {
    synchronize();
    logits_sink      = sink;
    logits_sink_data = user_data;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
        if (d143_poisoned) return nullptr;
    if (logits_topk_last > 0 && !logits_full_fetch()) {
        LLAMA_LOG_ERROR("%s: the last decode read back only the top-%d logits (llama_set_logits_topk)\n", __func__, logits_topk_last);
        return nullptr;
    }
    output_reorder();

    return logits.data;
}

void llama_context::set_logits_topk(int32_t k, bool keep_full) {
    // R183: the tail stays in the graphs, so a huge k must not: it would cost more than the full logits
    const int32_t k_limit = 1024;
    const bool    target  = cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || model.output_first != nullptr;
    logits_topk      = !target || k <= 0 || k > k_limit ? 0 : k;
    logits_topk_max  = std::max(logits_topk_max, logits_topk);
    logits_topk_keep = keep_full;
}

bool llama_context::logits_full_fetch() {
    if (logits_full.ready) {
        return true;
    }
    if ((logits_full.tensor == nullptr && logits_full.half[0] == nullptr) || logits.data == nullptr) {
        return false;
    }
    const int64_t n_vocab = model.vocab.n_tokens();
    GGML_ASSERT((size_t) (n_outputs*n_vocab) <= logits.size);
    if (logits_full.tensor != nullptr) {
        ggml_backend_tensor_get(logits_full.tensor, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    } else {
        for (int64_t i = 0; i < 2*(int64_t) n_outputs; ++i) {
            const size_t n = ggml_row_size(GGML_TYPE_F32, n_vocab/2);
            ggml_backend_tensor_get(logits_full.half[i % 2], (char *) logits.data + i*n, i/2*n, n);
        }
    }
    logits_full.tensor  = nullptr;
    logits_full.half[0] = nullptr;
    logits_full.half[1] = nullptr;
    merge_topk_halves();
    // the values read back by the decode prove that nothing has written over the graph's output since
    for (int64_t j = 0; j < (int64_t) n_outputs*logits_topk_last; ++j) {
        const float * row = logits.data + (j/logits_topk_last)*n_vocab;
        if (memcmp(&row[logits_topk_ids[j]], &logits_topk_vals[j], sizeof(float)) != 0) {
            LLAMA_LOG_ERROR("%s: the full logits of the last decode are gone from the device\n", __func__);
            return false;
        }
    }
    LLAMA_LOG_DEBUG("%s: read the full logits of %d rows\n", __func__, (int) n_outputs);
    logits_full.ready = true;
    return true;
}

// The k largest of a row are among the k largest of each half
void llama_context::merge_topk_halves() {
    const int64_t     k      = logits_topk_last;
    const llama_token n_half = (llama_token) (model.vocab.n_tokens()/2);

    std::vector<std::pair<float, llama_token>> all;
    for (const int64_t row : topk_half.rows) {
        all.clear();
        for (int h = 0; h < 2; ++h) {
            for (int64_t j = row*k; j < (row + 1)*k; ++j) {
                all.emplace_back(topk_half.vals[h][j], topk_half.ids[h][j] + h*n_half);
            }
        }
        std::nth_element(all.begin(), all.begin() + k - 1, all.end(), [](const auto & a, const auto & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (int64_t j = 0; j < k; ++j) {
            logits_topk_vals[row*k + j] = all[j].first;
            logits_topk_ids [row*k + j] = all[j].second;
        }
    }
    topk_half.rows.clear();
}

int32_t llama_context::get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** vals) {
    if (d143_poisoned || logits_topk_last <= 0) {
        return 0;
    }
    merge_topk_halves();
    output_reorder();

    try {
        const int64_t j = output_resolve_row(i);
        *ids  = logits_topk_ids.data()  + j*logits_topk_last;
        *vals = logits_topk_vals.data() + j*logits_topk_last;
        return logits_topk_last;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
        return 0;
    }
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

void llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    if (res == nullptr || n_tokens == 0) {
        return;
    }

    const auto & hparams = model.hparams;
    const size_t n_embd = hparams.n_embd;

    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        if (il >= embd_layer_inp.size() || embd_layer_inp[il].data == nullptr) {
            continue;
        }

        auto * t_layer_inp = res->get_layer_inp(il);
        if (t_layer_inp == nullptr) {
            continue;
        }

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t_layer_inp);
        GGML_ASSERT(backend != nullptr);

        const size_t dst_offset = token_offset * n_embd;
        GGML_ASSERT(dst_offset + n_tokens * n_embd <= embd_layer_inp[il].size);

        ggml_backend_tensor_get_async(
                backend,
                t_layer_inp,
                embd_layer_inp[il].data + dst_offset,
                0,
                n_tokens * n_embd * sizeof(float));
    }
}

float * llama_context::get_logits_ith(int32_t i) {
        if (d143_poisoned) return nullptr;
    if (logits_topk_last > 0 && !logits_full_fetch()) {
        LLAMA_LOG_ERROR("%s: the last decode read back only the top-%d logits (llama_set_logits_topk)\n", __func__, logits_topk_last);
        return nullptr;
    }
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
        if (d143_poisoned) return nullptr;
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
        if (d143_poisoned) return nullptr;
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

// Upstream-port: NextN embeddings accessors (mirror get_embeddings*)
float * llama_context::get_embeddings_nextn() {
        if (d143_poisoned) return nullptr;
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
        if (d143_poisoned) return nullptr;
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd_out = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: rows are stored densely, indexed by raw batch token position
            if (i < 0 || (size_t)(i + 1) * n_embd_out > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd_out));
            }
            return embd_nextn.data + (size_t) i * n_embd_out;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn == value && cparams.embeddings_nextn_masked == masked) {
        return;
    }

    if (cparams.embeddings_nextn && !value) {
        sched_cache_nextn_tg();
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // The flags change graph topology (h_nextn emission / out_ids placement).
    sched_need_reserve = true;
    if (gf_res_prev)    { gf_res_prev->reset(); }
    if (gf_res_prev_tg) { gf_res_prev_tg->reset(); }
}

static ggml_tensor nextn_tensor_row_view(const ggml_tensor * tensor, uint32_t row, uint32_t n_rows) {
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT((int64_t) row + n_rows <= tensor->ne[1]);

    ggml_tensor view = *tensor;
    view.ne[1] = n_rows;
    view.ne[2] = 1;
    view.ne[3] = 1;
    view.nb[2] = view.nb[1] * n_rows;
    view.nb[3] = view.nb[2];
    view.data = (char *) tensor->data + (size_t) row * tensor->nb[1];
    view.view_src = nullptr;
    view.view_offs = 0;
    return view;
}

void llama_context::set_embeddings_nextn_device(bool enabled) {
    nextn_device_output.enabled = enabled;
    nextn_device_output.capture_enabled = enabled;
    if (!enabled) {
        synchronize();
        nextn_device_output = {};
        nextn_device_input = {};
    } else if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
            llama_env_bool("LLAMA_MTP_PREALLOC_DEVICE_STAGING",
#if defined(GGML_USE_HIP)
                    true
#else
                    false
#endif
            )) {
        ggml_backend_t backend_output = nullptr;
        for (const auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == model.dev_output()) {
                backend_output = backend.get();
                break;
            }
        }

        if (backend_output) {
            const uint32_t window = std::min(llama_mtp_env().window, cparams.n_batch);
            // D149: without sparse capture the largest captured batch is the (aligned) prompt tail. R173 section
            // 3v: with it, a sparse block sits above the tail rows (llama_mtp_sparse_row_shift)
            const uint32_t tail_rows = std::min(cparams.n_batch, llama_mtp_capture_all(model, cparams));
            const uint32_t sparse_chunk = llama_mtp_sparse_stride(model) > 0 ?
                    tail_rows + llama_mtp_sparse_chunk(cparams.n_batch) :
                    tail_rows;
            const uint32_t rows = 1 + (window == 0
                    ? cparams.n_batch
                    : std::max<uint32_t>(1, std::max(window, sparse_chunk)));
            if (!ensure_nextn_device_output(backend_output, rows)) {
                LLAMA_LOG_WARN("%s: failed to preallocate %u NextN staging rows; falling back to lazy allocation\n",
                        __func__, rows);
            }
        }
    }
}

void llama_context::set_embeddings_nextn_device_capture(bool enabled) {
    nextn_device_output.capture_enabled = nextn_device_output.enabled && enabled;
}

bool llama_context::ensure_nextn_device_output(ggml_backend_t backend, uint32_t n_rows) {
    auto & state = nextn_device_output;
    if (!state.enabled || backend == nullptr || n_rows == 0) {
        return false;
    }

    if (state.tensor && state.backend == backend && state.rows_capacity >= n_rows) {
        return true;
    }

    synchronize();
    // D169 v2.4: growing keeps the rows still valid. During a decode that is row zero, the pending MTP
    // continuation: a verify wider than every batch seen so far (a 64-row ngram draft after a short prompt)
    // used to drop it, and the draft context then cached a garbage hidden state at that position
    std::vector<uint8_t>    old_meta   = std::move(state.meta);
    ggml_context_ptr        old_ctx    = std::move(state.ctx);
    ggml_backend_buffer_ptr old_buffer = std::move(state.buffer);
    const ggml_tensor *     old_tensor = state.tensor;
    const uint32_t          n_keep     = old_tensor && old_buffer && state.backend == backend ?
            std::min(state.rows_valid, n_rows) : 0;
    state.meta = {};
    state.tensor = nullptr;
    state.backend = nullptr;
    state.rows_capacity = 0;
    state.rows_valid = 0;

    state.meta.resize(ggml_tensor_overhead() * 2);
    ggml_init_params params = {
        /*.mem_size   =*/ state.meta.size(),
        /*.mem_buffer =*/ state.meta.data(),
        /*.no_alloc   =*/ true,
    };
    state.ctx.reset(ggml_init(params));
    if (!state.ctx) {
        LLAMA_LOG_ERROR("%s: failed to allocate NextN device metadata\n", __func__);
        return false;
    }

    state.tensor = ggml_new_tensor_2d(state.ctx.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), n_rows);
    ggml_set_name(state.tensor, "nextn_device_staging");
    state.buffer.reset(ggml_backend_alloc_ctx_tensors(state.ctx.get(), backend));
    if (!state.buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB of NextN device staging on %s\n",
                __func__, ggml_nbytes(state.tensor) / (1024.0 * 1024.0), ggml_backend_name(backend));
        state.tensor = nullptr;
        state.ctx.reset();
        return false;
    }

    state.backend = backend;
    state.rows_capacity = n_rows;
    if (n_keep > 0) {
        auto src = nextn_tensor_row_view(old_tensor, 0, n_keep);
        auto dst = nextn_tensor_row_view(state.tensor, 0, n_keep);
        ggml_backend_tensor_copy(&src, &dst);
        state.rows_valid = n_keep;
    }
    if (getenv("LLAMA_MTP_DEVICE_HANDOFF_TRACE")) {
        LLAMA_LOG_INFO("%s: allocated %.2f MiB, rows=%u, kept=%u, backend=%s\n",
                __func__, ggml_nbytes(state.tensor) / (1024.0 * 1024.0), n_rows, n_keep, ggml_backend_name(backend));
    }
    return true;
}

bool llama_context::store_nextn_device_output(
        ggml_backend_t backend, const ggml_tensor * src, uint32_t first_row, uint32_t n_rows, uint32_t capacity) {
    if (n_rows == 0) {
        return true;
    }
    if (!ensure_nextn_device_output(backend, capacity)) {
        return false;
    }
    if (first_row + n_rows > nextn_device_output.rows_capacity) {
        LLAMA_LOG_ERROR("%s: NextN device range %u..%u exceeds capacity %u\n",
                __func__, first_row, first_row + n_rows, nextn_device_output.rows_capacity);
        return false;
    }

    auto dst = nextn_tensor_row_view(nextn_device_output.tensor, first_row, n_rows);
    if (getenv("LLAMA_MTP_DEVICE_HANDOFF_TRACE")) {
        static int trace_count = 0;
        if (trace_count++ < 16) {
            LLAMA_LOG_INFO("%s: store rows=%u first=%u cap=%u src=%s dst=%s valid=%u\n",
                    __func__, n_rows, first_row, nextn_device_output.rows_capacity,
                    ggml_backend_name(backend), ggml_backend_name(nextn_device_output.backend),
                    nextn_device_output.rows_valid);
        }
    }
    ggml_backend_tensor_copy_async(backend, nextn_device_output.backend, src, &dst);
    if (getenv("LLAMA_MTP_STORE_CHECK")) {
        static bool checked = false;
        if (!checked) {
            checked = true;
            const int64_t nelem = (int64_t) n_rows * dst.ne[0];
            std::vector<float> a(nelem), b(nelem);
            ggml_backend_tensor_get(src, a.data(), 0, nelem * sizeof(float));
            ggml_backend_tensor_get(&dst, b.data(), 0, nelem * sizeof(float));
            float maxdiff = 0.0f;
            for (int64_t i = 0; i < nelem; i++) {
                float d = std::fabs(a[i] - b[i]);
                if (d > maxdiff) { maxdiff = d; }
            }
            LLAMA_LOG_INFO("%s: STORE CHECK rows=%u first=%u nelem=%lld maxdiff=%g src=%s dst=%s\n",
                    __func__, n_rows, first_row, (long long) nelem, maxdiff,
                    ggml_backend_name(backend), ggml_backend_name(nextn_device_output.backend));
        }
    }
    nextn_device_output.rows_valid = std::max(nextn_device_output.rows_valid, first_row + n_rows);
    return true;
}

bool llama_context::set_nextn_device_input(llama_context * src, uint32_t first_row, uint32_t n_rows) {
    clear_nextn_device_input();
    if (!src || !src->nextn_device_output.enabled || !src->nextn_device_output.tensor || n_rows == 0) {
        return false;
    }
    if (first_row + n_rows > src->nextn_device_output.rows_valid) {
        LLAMA_LOG_ERROR("%s: requested NextN rows %u..%u, only %u are valid\n",
                __func__, first_row, first_row + n_rows, src->nextn_device_output.rows_valid);
        return false;
    }

    // Cross-backend async copies already record an event after the source-stream
    // copy and make the destination stream wait on it. Avoid draining the whole
    // target scheduler before every MTP prefill block when that path is enabled.
    const bool async_handoff = llama_env_bool("LLAMA_MTP_ASYNC_DEVICE_HANDOFF",
#if defined(GGML_USE_HIP)
            true
#else
            false
#endif
    );
    if (src != this && !async_handoff) {
        src->synchronize();
    }

    if (async_handoff && std::getenv("LLAMA_MTP_DEVICE_HANDOFF_TRACE")) {
        static bool logged = false;
        if (!logged) {
            LLAMA_LOG_INFO("%s: asynchronous cross-context NextN handoff enabled\n", __func__);
            logged = true;
        }
    }

    nextn_device_input.tensor = src->nextn_device_output.tensor;
    nextn_device_input.backend = src->nextn_device_output.backend;
    nextn_device_input.first_row = first_row;
    nextn_device_input.n_rows = n_rows;
    return true;
}

void llama_context::clear_nextn_device_input() {
    nextn_device_input = {};
}

bool llama_context::late_begin() {
    const auto * res = gf_res_prev.get();
    if (late.begin == nullptr || late.backend != nullptr || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || !sched_is_tg || shared_queues.empty() ||
            res == nullptr || res->t_h_nextn == nullptr || res->t_mtp_tok_embd == nullptr) {
        return false;
    }
    // the CPU looks up the embedding: late_token does it again
    const ggml_tensor * e = res->t_mtp_tok_embd;
    if (e->op != GGML_OP_GET_ROWS || e->ne[1] != 1 || e->buffer == nullptr || !ggml_backend_buffer_is_host(e->buffer) ||
            e->src[0]->buffer == nullptr || !ggml_backend_buffer_is_host(e->src[0]->buffer)) {
        return false;
    }
    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), res->t_h_nextn);
    if (backend == nullptr || ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU || !late.begin(backend)) {
        return false;
    }
    late.backend = backend;
    late.second  = nullptr;
    if (const ggml_tensor * t = res->t_half[0].logits; t != nullptr) {
        // its results are read while the next step stands in the queue, so the second device waits at a gate too
        late.second = ggml_backend_sched_get_tensor_backend(sched.get(), const_cast<ggml_tensor *>(t));
        if (late.second == nullptr || late.second == backend || !late.begin(late.second)) {
            late.second = nullptr;
            late_open();
            return false;
        }
    }
    return true;
}

void llama_context::late_open() {
    late.open(late.backend);
    if (late.second != nullptr) {
        late.open(late.second);
    }
    late.backend = nullptr;
    late.second  = nullptr;
}

bool llama_context::late_token(llama_token token) {
    if (late.backend == nullptr) {
        return false;
    }
    const ggml_tensor * e = gf_res_prev->t_mtp_tok_embd;
    const ggml_tensor * w = e->src[0];
    GGML_ASSERT(token >= 0 && token < w->ne[1]);

    const void * row = (const char *) w->data + token*w->nb[1];
    if (w->type == GGML_TYPE_F32) {
        memcpy(e->data, row, w->ne[0]*sizeof(float));
    } else {
        ggml_get_type_traits(w->type)->to_float(row, (float *) e->data, w->ne[0]);
    }
    const bool ok = late.patch(late.backend, e->data);
    late_open();
    if (gf_res_prev->t_half[0].ids != nullptr) {
        topk_half.rows.assign(1, 0);
    }
    return ok;
}

bool llama_context::select_nextn_device_row(uint32_t row, const llama_context * via) {
    auto & state = nextn_device_output;
    if (!state.enabled || !state.tensor || row >= state.rows_valid) {
        return false;
    }
    if (row == 0) {
        return true;
    }

    auto src = nextn_tensor_row_view(state.tensor, row, 1);
    auto dst = nextn_tensor_row_view(state.tensor, 0, 1);
    ggml_backend_t backend = state.backend;
    if (via != nullptr) {
        for (const auto & q : via->shared_queues) {
            backend = q.first == state.backend ? q.second : backend;
        }
    }
    ggml_backend_tensor_copy_async(backend, backend, &src, &dst);
    state.rows_valid = std::max<uint32_t>(state.rows_valid, 1);
    return true;
}

bool llama_context::kv_groups_open() {
    if (kv_groups.begin == nullptr) {
        int n = 0;
        for (auto * backend : backend_ptrs) {
            auto * dev = ggml_backend_get_device(backend);
            auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            kv_groups.begin   = (decltype(kv_groups.begin)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_groups_begin");
            kv_groups.feed    = (decltype(kv_groups.feed))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_groups_feed");
            kv_groups.backend = backend;
            n++;
        }
        if (n != 1 || kv_groups.feed == nullptr) {
            kv_groups.begin = nullptr;
        }
    }
    return kv_groups.begin != nullptr;
}

llama_kv_cache * llama_context::kv_groups_cache() const {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
    return hybrid ? hybrid->get_mem_attn() : dynamic_cast<llama_kv_cache *>(memory.get());
}

bool llama_context::set_kv_groups(bool enabled) {
    kv_groups.on = enabled && kv_groups_open();
    return kv_groups.on == enabled;
}

void llama_context::prepare_kv_groups(int32_t n_min) {
    kv_groups.n_min = n_min >= 0 && kv_groups_open() ? n_min : -1;
}

bool llama_context::kv_groups_ready(uint32_t n_tokens) {
    auto * kv = kv_groups.n_min >= 0 ? kv_groups_cache() : nullptr;
    uint32_t n = 0;
    if (kv == nullptr || !kv->groups_view(nullptr, kv_groups.k, kv_groups.v, n)) {
        return false;
    }
    kv_groups.fed = true;
    const int have = kv_groups.feed(kv_groups.backend, (int) kv_groups.k.size(), kv_groups.k.data(), kv_groups.v.data(), (int) n,
            (int) std::min<uint32_t>(kv->get_parked().written_take(), INT32_MAX), (int) (n + n_tokens));
    return (int64_t) n + n_tokens <= have;
}

void llama_context::kv_groups_begin(const llama_ubatch & ubatch) {
    if (!kv_groups.on && !kv_groups.active && kv_groups.n_min < 0 && !kv_groups.fed) {
        return;
    }
    auto * kv = kv_groups_cache();
    if (kv == nullptr) {
        return;
    }
    uint32_t n_past = 0;
    const bool ok = kv->groups_view(&ubatch, kv_groups.k, kv_groups.v, n_past);
    const bool is_short = kv_groups.n_min < 0 || n_past < (uint32_t) kv_groups.n_min / 2;  // and may stay so
    if (!kv_groups.on && !kv_groups.active && !kv_groups.fed && ok && is_short) {
        return;
    }
    // what was written in between is told with the next call; this batch itself is part of it
    int known = (int) std::min<uint32_t>(kv->get_parked().written_take(), INT32_MAX);
    if (kv_groups.on || kv_groups.active) {
        kv_groups.active = kv_groups.begin(kv_groups.backend, (int) kv_groups.k.size(), kv_groups.k.data(), kv_groups.v.data(), (int) n_past,
                ok && kv_groups.on ? (int) ubatch.n_tokens : 0, known);
        known = INT32_MAX;
    }
    if (!kv_groups.on && (kv_groups.n_min >= 0 || kv_groups.fed)) {
        kv_groups.feed(kv_groups.backend, (int) kv_groups.k.size(), kv_groups.k.data(), kv_groups.v.data(), ok && !is_short ? (int) n_past : 0, known, 0);
        kv_groups.fed = true;
    }
}

struct llama_context::draft_state {
    llama_memory_recurrent *         mem = nullptr;
    llama_memory_recurrent::snapshot s;
    ggml_backend_buffer_ptr          buf;
    bool                             saved = false;
};

bool llama_context::draft_state_save(uint32_t n_rows) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (hybrid == nullptr || !kv_groups_open()) {  // open: a single device
        return false;
    }
    if (!draft) {
        draft = std::make_unique<draft_state>();
        draft->mem = hybrid->get_mem_recr();
    }
    auto & d = *draft;
    if (!d.mem->snapshot_take(n_rows, d.s)) {
        return false;
    }
    for (const auto & r : d.s.ranges) {
        if (ggml_backend_buffer_is_host(r.tensor->buffer)) {
            return false;
        }
    }
    if (!state_pinned_alloc(d.buf, d.s.most)) {
        return false;
    }
    auto * p = (uint8_t *) ggml_backend_buffer_get_base(d.buf.get());
    for (const auto & r : d.s.ranges) {
        ggml_backend_tensor_get_async(kv_groups.backend, r.tensor, p, r.offset, r.size);
        p += r.size;
    }
    d.saved = true;
    return true;
}

void llama_context::draft_state_back() {
    GGML_ASSERT(draft && draft->saved);
    const auto * p = (const uint8_t *) ggml_backend_buffer_get_base(draft->buf.get());
    for (const auto & r : draft->s.ranges) {
        ggml_backend_tensor_set_async(kv_groups.backend, r.tensor, p, r.offset, r.size);
        p += r.size;
    }
    draft->mem->snapshot_back(draft->s);
    draft->saved = false;
}

// R228: drafts beside the check of the draft before, see llama_beside_init

void llama_context::share_queues(llama_context & other) {
    shared_queues.clear();
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * share = reg ? (bool (*)(ggml_backend_t, ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_share_stream") : nullptr;
        for (auto & o : other.backends) {
            if (share != nullptr && ggml_backend_get_device(o.get()) == dev && share(backend.get(), o.get())) {
                shared_queues.emplace_back(o.get(), backend.get());
            }
        }
    }
}

ggml_backend_buffer_t llama_context::beside_buffer() const {
    const auto & pp = sched_is_tg ? sched_tg : sched;
    return pp && kv_groups.backend ? ggml_backend_sched_get_buffer(pp.get(), kv_groups.backend) : nullptr;
}

llama_context * llama_context::beside_init() {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (hybrid == nullptr || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || cparams.n_seq_max != 1 || !cparams.flash_attn ||
            !hybrid->get_mem_recr()->rs_replay || !kv_groups_open()) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(kv_groups.backend));
    beside.open    = (decltype(beside.open))    ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_groups_beside");
    beside.refresh = (decltype(beside.refresh)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_groups_refresh");
    beside.idle    = (decltype(beside.idle))    ggml_backend_reg_get_proc_address(reg, "ggml_backend_idle");
    if (beside.open == nullptr || beside.refresh == nullptr || beside.idle == nullptr) {
        return nullptr;
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx            = cparams.n_ctx;
    params.n_batch          = 4;  // that many tokens run on groups
    params.n_ubatch         = 4;
    params.n_seq_max        = 1;
    params.n_rs_seq         = 3;
    params.n_rs_seq_replay  = 3;
    params.n_outputs_max    = 4;
    params.n_threads        = cparams.n_threads;
    params.n_threads_batch  = cparams.n_threads_batch;
    params.ctx_type         = LLAMA_CONTEXT_TYPE_BESIDE;
    params.pooling_type     = cparams.pooling_type;
    params.flash_attn_type  = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.rope_freq_base   = cparams.rope_freq_base;
    params.rope_freq_scale  = cparams.rope_freq_scale;
    params.yarn_ext_factor  = cparams.yarn_ext_factor;
    params.yarn_attn_factor = cparams.yarn_attn_factor;
    params.yarn_beta_fast   = cparams.yarn_beta_fast;
    params.yarn_beta_slow   = cparams.yarn_beta_slow;
    params.yarn_orig_ctx    = cparams.n_ctx_orig_yarn;
    params.offload_kqv      = cparams.offload_kqv;
    params.no_perf          = true;
    params.op_offload       = cparams.op_offload;
    params.kv_unified       = cparams.kv_unified;
    params.ctx_other        = this;
    try {
        return new llama_context(model, params);
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: no drafts beside checks: %s\n", __func__, err.what());
        return nullptr;
    }
}

bool llama_context::idle() const {
    return beside.idle == nullptr || beside.idle(kv_groups.backend);
}

bool llama_context::beside_begin(llama_context & mtp) {
    llama_context & t = *cparams.ctx_other;
    ggml_backend_buffer_t buf = t.beside_buffer();
    if (!kv_groups_open() || buf != beside.buf || ggml_backend_buffer_get_base(buf) != beside.base || ggml_backend_buffer_get_size(buf) != beside.size) {
        return false;
    }
    if (t.nextn_device_output.tensor == nullptr || t.nextn_device_output.rows_valid == 0 ||
            !ensure_nextn_device_output(kv_groups.backend, 1 + cparams.n_batch)) {
        return false;
    }
    t.synchronize();
    mtp.synchronize();
    synchronize();

    auto * recr = static_cast<llama_memory_hybrid *>(memory.get())->get_mem_recr();
    std::vector<llama_memory_recurrent::part> parts;
    if (!recr->take(*static_cast<llama_memory_hybrid *>(t.memory.get())->get_mem_recr(), parts)) {
        return false;
    }
    // the ring of the check lies behind the state
    const size_t used = GGML_PAD(recr->placed(), 4096);
    if (used >= beside.size || !t.beside.open(t.kv_groups.backend, kv_groups.backend, (char *) beside.base + used, beside.size - used)) {
        return false;
    }

    for (const auto & p : parts) {
        const auto view = [&](const ggml_tensor * of, size_t offset) {
            ggml_tensor v = *of;
            v.ne[0] = (int64_t) (p.size / ggml_type_size(of->type));
            v.ne[1] = v.ne[2] = v.ne[3] = 1;
            v.nb[1] = v.nb[2] = v.nb[3] = p.size;
            v.data      = (char *) of->data + offset;
            v.view_src  = nullptr;
            v.view_offs = 0;
            return v;
        };
        const ggml_tensor from = view(p.from, p.from_offset);
        ggml_tensor       to   = view(p.to,   p.to_offset);
        ggml_backend_tensor_copy_async(t.kv_groups.backend, t.kv_groups.backend, &from, &to);
    }
    const ggml_tensor from = nextn_tensor_row_view(t.nextn_device_output.tensor, 0, 1);
    ggml_tensor       to   = nextn_tensor_row_view(nextn_device_output.tensor,   0, 1);
    ggml_backend_tensor_copy_async(t.kv_groups.backend, t.kv_groups.backend, &from, &to);
    nextn_device_output.rows_valid = std::max(nextn_device_output.rows_valid, 1u);
    t.synchronize();

    t.beside.on = true;
    mtp.share_queues(*this);
    set_logits_topk(t.logits_topk, t.logits_topk_keep);
    if (!set_kv_groups(true)) {
        beside_end(mtp);
        return false;
    }
    return true;
}

bool llama_context::beside_active() const {
    return cparams.ctx_other->beside.on;
}

void llama_context::beside_refresh() {
    uint32_t n = 0;
    if (beside_active() && kv_groups_cache()->groups_view(nullptr, kv_groups.k, kv_groups.v, n)) {
        cparams.ctx_other->beside.refresh(kv_groups.backend, (int) n);
    }
}

void llama_context::beside_revoke() {
    if (beside.on) {
        beside.on = false;
        beside.open(kv_groups.backend, nullptr, nullptr, 0);
    }
}

void llama_context::beside_end(llama_context & mtp) {
    llama_context & t = *cparams.ctx_other;
    mtp.synchronize();
    synchronize();
    t.beside_revoke();
    mtp.share_queues(t);
}

void llama_context::kv_stream_tell(const llama_ubatch & ubatch) {
    if (!kv_stream.open) {
        kv_stream.open = true;
        for (auto * backend : backend_ptrs) {
            auto * dev = ggml_backend_get_device(backend);
            auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            if (auto tell = (kv_stream_state::tell_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_stream")) {
                kv_stream.to.emplace_back(backend, tell);
            }
        }
    }
    if (kv_stream.to.empty()) {
        return;
    }
    // a prompt batch keeps the card busy for longer than its copies take
    uint32_t n_past = 0;
    if (cparams.n_seq_max == 1 && ubatch.n_tokens <= 128) {
        const auto * kv = kv_groups_cache();
        if (kv == nullptr || !kv->groups_view(&ubatch, kv_stream.k, kv_stream.v, n_past)) {
            n_past = 0;
        }
    }
    if (n_past != kv_stream.told) {
        kv_stream.told = n_past;
        for (const auto & [backend, tell] : kv_stream.to) {
            tell(backend, (int) n_past);
        }
    }
}

void llama_context::set_nextn_tg_cache(bool enabled) {
    sched_cache_nextn_tg_enabled = enabled;
    if (!enabled) {
        sched_tg_nextn_cache.reset();
        gf_res_prev_tg_nextn_cache.reset();
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
        if (d143_poisoned) return nullptr;
    output_reorder();

    if (lid >= embd_layer_inp.size()) {
        LLAMA_LOG_ERROR("%s: invalid layer id %d, max %zu\n", __func__, (int) lid, embd_layer_inp.size());
        return nullptr;
    }

    return embd_layer_inp[lid].data;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, (int) lid, enable);

    if (lid >= cparams.embeddings_layer_inp.size()) {
        LLAMA_LOG_ERROR("%s: invalid layer id %d, max %zu\n", __func__, (int) lid, cparams.embeddings_layer_inp.size());
        return;
    }

    if (cparams.embeddings_layer_inp[lid] == enable) {
        return;
    }

    cparams.embeddings_layer_inp[lid] = enable;
    if (enable && cparams.n_outputs_max < cparams.n_batch) {
        cparams.n_outputs_max = cparams.n_batch;
    }
    sched_need_reserve = true;
    if (gf_res_prev)    { gf_res_prev->reset(); }
    if (gf_res_prev_tg) { gf_res_prev_tg->reset(); }
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    LLAMA_LOG_DEBUG("%s: offset = %d\n", __func__, (int) offset);

    if (cparams.nextn_layer_offset == offset) {
        return;
    }

    cparams.nextn_layer_offset = offset;
    sched_need_reserve = true;
    if (gf_res_prev)    { gf_res_prev->reset(); }
    if (gf_res_prev_tg) { gf_res_prev_tg->reset(); }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
        if (d143_poisoned) return nullptr;
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
        if (d143_poisoned) return LLAMA_TOKEN_NULL;
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    if (model.hparams.n_tp > 1 && data != nullptr) {
        LLAMA_LOG_ERROR("%s: control vectors do not work with tensor parallelism (LLAMA_TP=0 turns it off)\n", __func__);
        return false;
    }

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    const bool trace_timing = getenv("LLAMA_UBATCH_TIMING") != nullptr;
    const bool trace_timing_sync = trace_timing && getenv("LLAMA_UBATCH_TIMING_SYNC") != nullptr;
    const int64_t t_total_start_us = trace_timing ? ggml_time_us() : 0;
    int64_t t_apply_us   = 0;
    int64_t t_switch_us  = 0;
    int64_t t_build_us   = 0;
    int64_t t_alloc_us   = 0;
    int64_t t_inputs_us  = 0;
    int64_t t_compute_us = 0;
    int64_t t_sync_us    = 0;
    bool reused_graph = false;


    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    if (trace_timing) {
        t_apply_us = ggml_time_us() - t_total_start_us;
    }

    // Switch between TG (small decode/verify) and PP (large prompt prefill) schedulers.
    // MTP verification batches contain a sampled token plus a few draft tokens, so they
    // are multi-token but still decode-shaped and should not use the ubatch-sized PP buffers.
    if (sched_tg || sched_is_tg) {
        const int64_t t_start_us = trace_timing ? ggml_time_us() : 0;
        const bool want_tg = ubatch.n_seq_tokens <= sched_tg_max_seq_tokens && !(sched_pp_tail && ubatch.n_seq_tokens > 3);

        if (!want_tg) {
            beside_revoke();
        }

        if (!want_tg && sched_is_tg && !sched_tg) {
            sched_need_reserve = true;
            try {
                sched_reserve();
            } catch (const llama_sched_alloc_error & err) {
                LLAMA_LOG_ERROR("%s: %s; ubatch of %u tokens not run, the reserve is retried on the next batch\n",
                        __func__, err.what(), ubatch.n_tokens);
                sched_need_reserve = true;
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
        } else if (want_tg != sched_is_tg) {
            // Flush any pending async work on both schedulers before switching
            if (sched_tg) { ggml_backend_sched_synchronize(sched_tg.get()); }
            ggml_backend_sched_synchronize(sched.get());
            std::swap(sched, sched_tg);
            std::swap(gf_res_prev, gf_res_prev_tg);
            sched_is_tg = want_tg;
        }

        sched_release_inactive_pp();

        if (expert_arena_set_decode != nullptr) {
            // cheap when the phase is the same; on a change both schedulers were synchronized above
            for (auto * backend : backend_ptrs) {
                expert_arena_set_decode(backend, sched_is_tg);
            }
        }

        if (trace_timing) {
            t_switch_us = ggml_time_us() - t_start_us;
        }
    }

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);

    // Prefill run-ahead (LLAMA_RPC_RUN_AHEAD=1): prefill ubatches only use
    // non-overlapping KV regions, so graph N+1 is data-independent from N.
    // Force a fresh alloc for each ubatch: ggml_backend_sched_alloc_graph
    // then rotates the per-copy split buffers (cur_copy/next_copy) and the
    // per-copy events keep the pipeline race-free, removing the global
    // ggml_backend_sched_synchronize between ubatches (the serializing
    // barrier that capped the RPC lane at local+server wall sum).
    const bool run_ahead_prefill = getenv("LLAMA_RPC_RUN_AHEAD") != nullptr && ubatch.n_tokens > 1;
    // R219: nobody waits for the logits of this ubatch, so the first device can start with the next one while the last still computes. A
    // graph that is used again would wait for all devices below; a new one takes 2 ms
    const bool run_ahead_sink = logits_sink != nullptr && cparams.pipeline_parallel && !sched_is_tg;
    bool can_reuse_graph = !run_ahead_prefill && !run_ahead_sink && !graph_reuse_disable && res->can_reuse(gparams);

    if (late.backend != nullptr && !can_reuse_graph) {
        // R200: a new graph needs memory, and that can wait for the device, which waits for this thread: nothing is launched
        late_open();
        ret = GGML_STATUS_ABORTED;
        return nullptr;
    }

    // D148: the active graph does not fit - try the parked ones, else park it and rebuild in a free
    // (or the least recently used) slot. The scheduler moves with its graph, so nothing is re-split.
    if (!can_reuse_graph && !run_ahead_prefill && tg_graph_slots_active(ubatch)) {
        for (size_t i = 0; i < tg_graph_slots.size(); ++i) {
            auto & slot = tg_graph_slots[i];
            if (!slot.res || !slot.sched || ggml_graph_n_nodes(slot.res->get_gf()) == 0) {
                continue;
            }
            if (slot.res->can_reuse(graph_params(slot.res.get(), ubatch, mctx, gtype))) {
                std::swap(sched, slot.sched);
                std::swap(gf_res_prev, slot.res);
                std::rotate(tg_graph_slots.begin(), tg_graph_slots.begin() + i, tg_graph_slots.begin() + i + 1);
                can_reuse_graph = true;
                break;
            }
        }
        if (!can_reuse_graph && ggml_graph_n_nodes(gf) > 0) {
            if (tg_graph_slots.size() < tg_graph_slots_max) {
                tg_graph_slot slot;
                slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                            tg_graph_slot_max_nodes, false, cparams.op_offload));
                slot.res.reset(new llm_graph_result(tg_graph_slot_max_nodes));
                tg_graph_slots.push_back(std::move(slot));
            }
            // the last slot is free or least recently used: park the active graph there and rebuild in its place
            std::rotate(tg_graph_slots.begin(), tg_graph_slots.end() - 1, tg_graph_slots.end());
            std::swap(sched, tg_graph_slots.front().sched);
            std::swap(gf_res_prev, tg_graph_slots.front().res);
        }
        res     = gf_res_prev.get();
        gf      = res->get_gf();
        gparams = graph_params(res, ubatch, mctx, gtype);
    }

    if (can_reuse_graph) {
        reused_graph = true;
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        // R200: a backend that shares its queue has taken the inputs of a short batch at the launch
        if (cparams.pipeline_parallel && !(sched_is_tg && !shared_queues.empty())) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        const int64_t t_build_start_us = trace_timing ? ggml_time_us() : 0;

        gf = model.build_graph(gparams);

        if (trace_timing) {
            t_build_us = ggml_time_us() - t_build_start_us;
        }

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        pin_causal_mask_to_local_backend(sched.get(), gf, &model);

        const int64_t t_alloc_start_us = trace_timing ? ggml_time_us() : 0;
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        if (trace_timing) {
            t_alloc_us = ggml_time_us() - t_alloc_start_us;
        }
    }

    // set the input data for the input tensors
    {
        const int64_t t_inputs_start_us = trace_timing ? ggml_time_us() : 0;

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        if (trace_timing) {
            t_inputs_us = ggml_time_us() - t_inputs_start_us;
        }
    }

    kv_groups_begin(ubatch);
    kv_stream_tell(ubatch);

    const int64_t t_compute_start_us = trace_timing ? ggml_time_us() : 0;
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (trace_timing) {
        t_compute_us = ggml_time_us() - t_compute_start_us;
        if (trace_timing_sync) {
            const int64_t t_sync_start_us = ggml_time_us();
            ggml_backend_sched_synchronize(sched.get());
            t_sync_us = ggml_time_us() - t_sync_start_us;
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    if (trace_timing) {
        const int64_t t_total_us = ggml_time_us() - t_total_start_us;
        const char * ctx_type_name = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : "target";
        LLAMA_LOG_INFO(
                "%s: ubatch timing ctx=%s n_tokens=%u n_seq_tokens=%u n_seqs=%u reused=%d tg=%d tg_limit=%u splits=%d "
                "apply=%.3f switch=%.3f build=%.3f alloc=%.3f inputs=%.3f compute_call=%.3f sync=%.3f total=%.3f ms\n",
                __func__, ctx_type_name, ubatch.n_tokens, ubatch.n_seq_tokens, ubatch.n_seqs,
                reused_graph ? 1 : 0, sched_is_tg ? 1 : 0, sched_tg_max_seq_tokens,
                ggml_backend_sched_get_n_splits(sched.get()),
                t_apply_us/1000.0, t_switch_us/1000.0, t_build_us/1000.0, t_alloc_us/1000.0,
                t_inputs_us/1000.0, t_compute_us/1000.0, t_sync_us/1000.0, t_total_us/1000.0);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
        if (d143_poisoned) return -3;
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    const int64_t n_embd  = hparams.n_embd_inp();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();


    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    sched_reserve_pp_outputs = (n_tokens == 1 ? 1 : uint32_t(-1));
    if (n_tokens > sched_tg_max_seq_tokens && sched_is_tg && !sched_tg) {
        sched_need_reserve = true;
    }
    if (sched_reserved_pp_outputs != sched_reserve_pp_outputs) {
        sched_need_reserve = true;
    }
    // the encoder takes the whole batch in one ubatch: no reserve ladder here (V174 fix 4 is decode() only)
    if (n_ubatch_run != 0 && n_ubatch_run < n_tokens) {
        n_ubatch_run = cparams.n_ubatch;
        sched_need_reserve = true;
    }

    try {
        sched_reserve();
    } catch (const llama_sched_alloc_error & err) {
        LLAMA_LOG_ERROR("%s: %s; batch of %u tokens not run, the reserve is retried on the next call\n",
                __func__, err.what(), n_tokens);
        sched_need_reserve = true;
        return -2;
    }

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract NextN embeddings from encoder graphs
    if (embd_nextn.data && t_h_nextn && n_tokens > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd_out = hparams.n_embd_out();
        GGML_ASSERT((int64_t) n_tokens*n_embd_out <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd_out*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }


    if (llama_d143_batch_guard_enabled()) {
        synchronize();
        if (d143_poisoned) return -3;
    }
    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

// The results of a decode. They are there after a synchronize of the backend, an event does not wait for them
static void get_result_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    typedef bool (*get_t)(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t);
    static thread_local ggml_backend_reg_t known = nullptr;
    static thread_local get_t              get   = nullptr;

    GGML_ASSERT(backend != nullptr);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg != known) {
        known = reg;
        get   = reg ? (get_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_result_async") : nullptr;
    }
    if (get == nullptr || !get(backend, tensor, data, offset, size)) {
        ggml_backend_tensor_get_async(backend, tensor, data, offset, size);
    }
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        get_result_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        get_result_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        get_result_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch & batch_inp) {
        if (d143_poisoned) return -3;
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    // D148: an MTP draft batch carries the trunk hidden state in batch.embd, which is
    // n_embd_out wide (the hc-wide residual for qwen4exp; == n_embd for the other MTP models)
    const int64_t n_embd  = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? hparams.n_embd_out() : hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("%s: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            __func__, seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    const uint32_t n_ubatch_arena = expert_arena_ubatch(n_tokens_all);

#if defined(GGML_USE_HIP)
    // R208: the last ubatch of a prompt can be as short as a verify of drafts. On the decode scheduler it needs a graph of a
    // width no decode uses: 55 ms for 8-64 tokens of Qwen4 on two cards instead of 22, and it took the place of a parked graph.
    // Up to 3 tokens such a graph is there. Next to an expert arena the decode scheduler is the way to the cached experts
    sched_pp_tail = n_tokens_all > sched_tg_max_seq_tokens && !sched_drop_inactive_pp && expert_arena_set_decode == nullptr;
#endif

    const bool uses_tg_scheduler =
        (sched_tg || sched_is_tg) && (n_tokens_all <= sched_tg_max_seq_tokens || n_ubatch_arena > 0);
    // R176: the graphs gain the top-k tail, or need a larger k than the reserve: reserve both schedulers
    // again (a kept NextN TG scheduler was reserved without it)
    if (logits_topk_reserve_enabled() && graph_logits_topk() != sched_reserved_logits_topk) {
        LLAMA_LOG_DEBUG("%s: logits top-k %d (reserved for %d): reserving the schedulers again\n", __func__,
                graph_logits_topk(), sched_reserved_logits_topk);
        sched_need_reserve = true;
        sched_tg_nextn_cache.reset();
        gf_res_prev_tg_nextn_cache.reset();
    }
    if (!uses_tg_scheduler) {
        uint32_t sched_pp_outputs = std::max<uint32_t>(1, n_outputs_all);
        if (n_tokens_all > 1 && n_outputs_all == n_tokens_all) {
            sched_pp_outputs = uint32_t(-1);
        }
        sched_reserve_pp_outputs = sched_pp_outputs;
        if (n_tokens_all > sched_tg_max_seq_tokens && sched_is_tg && !sched_tg) {
            sched_need_reserve = true;
        }
        if (sched_reserved_pp_outputs != sched_reserve_pp_outputs) {
            sched_need_reserve = true;
        }
    }

    // V174 fix 4 (reserve ladder, LLAMA_RESERVE_LADDER=0 turns it off): a fresh reserve tries the full ubatch
    // again; when its compute buffers cannot be allocated, the reserve is retried at half the ubatch, down to 512
    // tokens, and this batch runs in ubatches of that size: a slower prompt instead of an error. The results
    // match the full ubatch up to rounding (the ubatch boundaries move).
    static const bool reserve_ladder = [] {
        const char * e = getenv("LLAMA_RESERVE_LADDER");
        return e == nullptr || atoi(e) != 0;
    }();
    if (sched_need_reserve && !uses_tg_scheduler) {
        n_ubatch_run = cparams.n_ubatch;
    }
    while (true) {
        try {
            sched_reserve();
            break;
        } catch (const llama_sched_alloc_error & err) {
            sched_need_reserve = true;
            const uint32_t next = n_ubatch_run / 2;
            if (reserve_ladder && !uses_tg_scheduler && next >= 512 && next > sched_tg_max_seq_tokens) {
                LLAMA_LOG_WARN("%s: %s at ubatch %u; retrying at ubatch %u (slower prompt)\n",
                        __func__, err.what(), n_ubatch_run, next);
                n_ubatch_run = next;
                continue;
            }
            // V174: the PP scheduler is rebuilt for a long batch after the decode scheduler ran alone; when that
            // allocation fails, refuse this batch (-2) and keep the context usable instead of a compute error (-3)
            LLAMA_LOG_ERROR("%s: %s; batch of %u tokens not run, the reserve is retried on the next call\n",
                    __func__, err.what(), n_tokens_all);
            return -2;
        }
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        // V174 fix 4: the ubatch the PP scheduler was reserved for (smaller after a failed reserve)
        mctx = memory->init_batch(*balloc, n_ubatch_arena > 0 ? n_ubatch_arena :
                n_ubatch_run > 0 ? std::min(n_ubatch_run, cparams.n_ubatch) : cparams.n_ubatch, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // R200: the results of the step before are still to be read when this one is refused
    const bool late_step = late.backend != nullptr;
    struct {
        std::vector<uint32_t>    logits_count, probs_count, candidates_count;
        std::vector<llama_token> sampled;
        decltype(logits_topk_last) topk_last;
        decltype(logits_full)      full;
    } before;
    if (late_step) {
        GGML_ASSERT(n_outputs_all == 1);
        before.logits_count.assign    (sampling.logits_count.begin(),     sampling.logits_count.end());
        before.probs_count.assign     (sampling.probs_count.begin(),      sampling.probs_count.end());
        before.candidates_count.assign(sampling.candidates_count.begin(), sampling.candidates_count.end());
        before.sampled.assign(sampling.sampled.data, sampling.sampled.data + sampling.sampled.size);
        before.topk_last = logits_topk_last;
        before.full      = logits_full;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // D165 H5: host buffers for the top-k readback (grown only between decodes, after the copies landed)
    logits_topk_last = 0;
    logits_full = {};
    const int32_t topk_req = (!has_samplers && !output_all && logits_topk > 0) ? graph_logits_topk() : 0;
    if (topk_req > 0 && logits_topk_ids.size() < (size_t) n_outputs_all * topk_req) {
        synchronize();
        logits_topk_ids.resize((size_t) n_outputs_all * topk_req);
        logits_topk_vals.resize((size_t) n_outputs_all * topk_req);
        if (model.output_first != nullptr) {
            for (int h = 0; h < 2; ++h) {
                topk_half.ids [h].resize(logits_topk_ids.size());
                topk_half.vals[h].resize(logits_topk_vals.size());
            }
        }
    }
    if (!late_step) {
        topk_half.rows.clear();
    }
    int n_ubatch_topk = 0;
    int n_ubatch_full = 0;

    const uint32_t nextn_device_capacity = 1 + (cparams.embeddings_nextn_masked ?
            std::max<uint32_t>(1, n_outputs_all) : n_tokens_all);
    // D148: a batch up to llama_mtp_capture_all rows is captured in full (0 = every row, no sparse packing)
    const uint32_t n_tokens_cap = n_tokens_all <= llama_mtp_capture_all(model, cparams) ? 0 : n_tokens_all;
    // R173 section 3v: a sparse batch stages its rows above the tail rows
    const uint32_t nextn_sparse_shift = llama_mtp_sparse_row_shift(model, cparams, n_tokens_cap);
    const uint32_t nextn_rows_valid = nextn_device_output.rows_valid;
    if (nextn_device_output.enabled && nextn_device_output.capture_enabled) {
        // Row zero carries the selected hidden state across decode calls. Rows
        // one and above are replaced by the current logical batch; a batch that
        // is not sparse keeps the sparse block above it, which the draft context
        // may still have to consume (R173 section 3v).
        if (nextn_sparse_shift > 0) {
            nextn_device_output.sparse_rows_end = 0;
        }
        nextn_device_output.rows_valid = nextn_device_output.tensor ?
                std::max<uint32_t>(1, nextn_device_output.sparse_rows_end) : 0;
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0; // upstream-port: dense row offset for unmasked nextn extraction

    do {
        auto ubatch = mctx->get_ubatch();

        if (nextn_device_input.tensor) {
            if ((uint64_t) n_tokens_prev + ubatch.n_tokens > nextn_device_input.n_rows) {
                LLAMA_LOG_ERROR("%s: NextN device input has %u rows, need at least %llu\n",
                        __func__, nextn_device_input.n_rows,
                        (unsigned long long) n_tokens_prev + ubatch.n_tokens);
                return -3;
            }
            ubatch.embd_device = nextn_device_input.tensor;
            ubatch.embd_device_backend = nextn_device_input.backend;
            ubatch.embd_device_row = nextn_device_input.first_row + (uint32_t) n_tokens_prev;
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;
        const auto * res = process_ubatch(ubatch, llama_ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res && late_step && status == GGML_STATUS_ABORTED) {
            // R200: as if this step had not been tried. The results of the step before it are still to be read: one row too
            memory->seq_rm(ubatch.seq_id[0][0], ubatch.pos[0], -1);
            nextn_device_output.rows_valid = nextn_rows_valid;
            n_outputs     = n_outputs_all;
            output_ids[0] = 0;
            std::copy(before.logits_count.begin(),     before.logits_count.end(),     sampling.logits_count.begin());
            std::copy(before.probs_count.begin(),      before.probs_count.end(),      sampling.probs_count.begin());
            std::copy(before.candidates_count.begin(), before.candidates_count.end(), sampling.candidates_count.begin());
            std::copy(before.sampled.begin(), before.sampled.end(), sampling.sampled.data);
            logits_topk_last = before.topk_last;
            logits_full      = before.full;
            return 2;
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()    : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // Upstream-port: extract NextN embeddings (rides the same async stream as
        // the logits copy — no extra sync; the getter synchronizes lazily).
        {
            const bool    masked = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs      : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev : n_tokens_prev;

            if (nextn_device_output.enabled && nextn_device_output.capture_enabled &&
                    t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                uint32_t run_begin = 0;
                while (run_begin < (uint32_t) n_rows) {
                    while (run_begin < (uint32_t) n_rows &&
                            !llama_mtp_sparse_capture_pos(model, ubatch.pos[run_begin], n_tokens_cap)) {
                        ++run_begin;
                    }
                    if (run_begin == (uint32_t) n_rows) {
                        break;
                    }

                    uint32_t run_end = run_begin + 1;
                    while (run_end < (uint32_t) n_rows &&
                            llama_mtp_sparse_capture_pos(model, ubatch.pos[run_end], n_tokens_cap)) {
                        ++run_end;
                    }

                    auto src_rows = nextn_tensor_row_view(t_h_nextn, run_begin, run_end - run_begin);
                    uint32_t capacity = nextn_device_capacity;
                    if (nextn_sparse_shift > 0) {
                        // Reserve the complete packed range on the first microbatch.
                        // Growing it later would replace the staging buffer and discard
                        // rows captured by earlier microbatches of this logical batch.
                        const llama_pos logical_pos0 = ubatch.pos[0] - (llama_pos) offset;
                        capacity = 1;
                        for (uint32_t i = 0; i < n_tokens_all; ++i) {
                            if (llama_mtp_sparse_capture_pos(model, logical_pos0 + (llama_pos) i, n_tokens_cap)) {
                                capacity = 2 + nextn_sparse_shift + i;
                            }
                        }
                    }
                    const uint32_t first_row = 1 + nextn_sparse_shift + (uint32_t) offset + run_begin;
                    if (!store_nextn_device_output(backend_h, &src_rows,
                                first_row, run_end - run_begin, capacity)) {
                        LLAMA_LOG_ERROR("%s: failed to stage NextN output on the backend\n", __func__);
                        return -3;
                    }
                    if (nextn_sparse_shift > 0) {
                        nextn_device_output.sparse_rows_end = std::max(
                                nextn_device_output.sparse_rows_end, first_row + (run_end - run_begin));
                    }
                    run_begin = run_end;
                }
            } else if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd_out = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd_out;

                GGML_ASSERT((offset + n_rows)*n_embd_out <= (int64_t) embd_nextn.size);
                get_result_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd_out*sizeof(float));
            }
        }

        extract_layer_inputs(res, (size_t) n_tokens_prev, ubatch.n_tokens);

        // R201: the logits of this graph may be in two halves
        const auto & t_half      = res->t_half;
        const bool   halves      = t_half[0].logits != nullptr;
        const bool   have_logits = logits.data && (t_logits || halves) && n_outputs > 0;
        const auto get_async = [&](ggml_tensor * t, void * dst, size_t offs, size_t size) {
            get_result_async(ggml_backend_sched_get_tensor_backend(sched.get(), t), t, dst, offs, size);
        };
        const auto get_logits_async = [&] {
            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
            GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
            float * logits_out = logits.data + n_outputs_prev*n_vocab;
            if (!halves) {
                get_async(t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                return;
            }
            const size_t n = n_vocab/2*sizeof(float);
            for (size_t i = 0; i < 2*(size_t) n_outputs; ++i) {
                get_async(t_half[i % 2].logits, (char *) logits_out + i*n, i/2*n, n);
            }
        };

        // D165 H5: extract the top-k logits instead of the full rows
        if (topk_req > 0 && n_outputs > 0 && (halves || (res->t_topk_ids && res->t_topk_vals))) {
            const size_t first = n_outputs_prev*topk_req;
            const size_t count = n_outputs*topk_req;
            GGML_ASSERT(first + count <= logits_topk_ids.size());
            if (halves) {
                for (int h = 0; h < 2; ++h) {
                    GGML_ASSERT(t_half[h].ids->ne[0] == topk_req && t_half[h].ids->ne[1] == n_outputs);
                    get_async(t_half[h].ids,  topk_half.ids [h].data() + first, 0, count*sizeof(llama_token));
                    get_async(t_half[h].vals, topk_half.vals[h].data() + first, 0, count*sizeof(float));
                }
                for (int64_t i = 0; i < n_outputs; ++i) {
                    topk_half.rows.push_back(n_outputs_prev + i);
                }
            } else {
                GGML_ASSERT(res->t_topk_ids->ne[0] == topk_req && res->t_topk_ids->ne[1] == n_outputs);
                get_async(res->t_topk_ids,  logits_topk_ids.data()  + first, 0, count*sizeof(llama_token));
                get_async(res->t_topk_vals, logits_topk_vals.data() + first, 0, count*sizeof(float));
            }
            n_ubatch_topk++;

            // R183: the last graph keeps the full logits on the device until the next decode; the rows of an
            // earlier graph are read now
            if (logits_topk_keep && have_logits) {
                if (n_outputs == n_outputs_all && n_tokens_prev + ubatch.n_tokens == n_tokens_all) {
                    logits_full.tensor  = t_logits;
                    logits_full.half[0] = t_half[0].logits;
                    logits_full.half[1] = t_half[1].logits;
                } else {
                    get_logits_async();
                    logits_full.ready = true;
                }
            }
        } else if (have_logits && needs_raw_logits(ubatch, sampling.samplers)) {
            n_ubatch_full++;
        }

        if (logits_sink != nullptr && (t_logits || halves) && n_outputs > 0) {
            const auto & out_ids = balloc->get_out_ids();
            GGML_ASSERT((size_t) (n_outputs_prev + n_outputs) <= out_ids.size());
            for (int h = 0; h < (halves ? 2 : 1); ++h) {
                ggml_tensor * t = halves ? t_half[h].logits : t_logits;
                if (!logits_sink(ggml_backend_sched_get_tensor_backend(sched.get(), t), t, h*n_vocab/2,
                            out_ids.data() + n_outputs_prev, logits_sink_data)) {
                    return -3;
                }
            }
        }

        // extract logits
        if (n_ubatch_topk == 0 && have_logits && needs_raw_logits(ubatch, sampling.samplers)) {
            get_logits_async();
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // Copy backend sampling output if this ubatch produced any sampling tensors.
        if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
            const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

            copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
            copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
            copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    for (const auto & f : flush_fns) {
        f.second(f.first);
    }

    // D165 H5: every output row of this decode must come from the same readback
    GGML_ASSERT(n_ubatch_topk == 0 || n_ubatch_full == 0);
    logits_topk_last = n_ubatch_topk > 0 ? topk_req : 0;

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    if (llama_d143_batch_guard_enabled() && (!llama_d143_output_guard_enabled() || n_outputs_all > 0)) {
        synchronize();
        if (d143_poisoned) return -3;
    }
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // R183: output_reorder() swaps the rows once, so they must be on the host by then
    if (!output_swaps.empty() && (logits_full.tensor || logits_full.half[0])) {
        const auto get = [&](ggml_tensor * t, size_t dst, size_t offs, size_t size) {
            ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), t), t, (char *) logits.data + dst, offs, size);
        };
        if (logits_full.tensor) {
            get(logits_full.tensor, 0, 0, n_outputs*n_vocab*sizeof(float));
        } else {
            const size_t n = n_vocab/2*sizeof(float);
            for (size_t i = 0; i < 2*(size_t) n_outputs; ++i) {
                get(logits_full.half[i % 2], i*n, i/2*n, n);
            }
        }
        logits_full = {};
        logits_full.ready = true;
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits = logits_sink == nullptr;
    bool has_embd   = cparams.embeddings;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }


    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size = has_logits ? n_vocab*n_outputs_max : 0;
    embd.size   = has_embd ? n_embd_out*n_outputs_max : 0;

    // Upstream-port: NextN embeddings ride the same output buffer. Unmasked mode
    // stores one row per BATCH token (prompt prefill feeding of the draft head).
    const bool has_embd_nextn = cparams.embeddings_nextn && !nextn_device_output.enabled;
    embd_nextn.size = has_embd_nextn ? (size_t) n_embd_out*n_outputs_max : 0;
    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                            backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (size_t i = 0; i < embd_layer_inp.size(); ++i) {
        if (i < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[i]) {
            embd_layer_inp[i] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[i].size * sizeof(float);
        } else {
            embd_layer_inp[i] = {nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    if (n_outputs_max > cparams.n_outputs_max) {
        size_t n_layer_inp = 0;
        for (const bool enabled : cparams.embeddings_layer_inp) {
            n_layer_inp += enabled ? 1 : 0;
        }
        LLAMA_LOG_ERROR("%s: requested n_outputs_max=%" PRId64 " exceeds context limit=%u (n_outputs=%d, n_batch=%u, n_seq_max=%u, embeddings_nextn=%d/%d, embeddings_layer_inp=%zu)\n",
                __func__, n_outputs_max, cparams.n_outputs_max, n_outputs, cparams.n_batch, n_seq_max(),
                (int) cparams.embeddings_nextn, (int) cparams.embeddings_nextn_masked, n_layer_inp);
    }
    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab = model.vocab.n_tokens();
    const uint64_t n_embd  = model.hparams.n_embd;

    if (!output_swaps.empty()) {
        merge_topk_halves();
    }

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd; k++) {
                std::swap(embd.data[i0*n_embd + k], embd.data[i1*n_embd + k]);
            }
        }

        if (logits_topk_last > 0) {
            const uint64_t tk = (uint64_t) logits_topk_last;
            for (uint64_t k = 0; k < tk; ++k) {
                std::swap(logits_topk_ids[i0*tk + k],  logits_topk_ids[i1*tk + k]);
                std::swap(logits_topk_vals[i0*tk + k], logits_topk_vals[i1*tk + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE) {
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    uint32_t res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
    if (model.hparams.n_block > 0) {
        res = (uint32_t) ((uint64_t) res*model.hparams.n_layer/model.hparams.n_block) + 1024u;  // R217: blocks run more than once
    }
    if (model.hparams.n_tp > 1) {
        res *= 2;  // R191: the parts of a prompt batch have nodes of their own
    }
    if (cparams.rs_replay) {
        // D148: the replay adds the pending gathers, the conv window gathers and the pending stores per layer
        res += 64u*model.hparams.n_layer;
    }
    if (model.arch == LLM_ARCH_QWEN4EXP) {
        // R176: a regroup of many pools (and the reserve) re-pools them in up to KPOOL_NEW_SLICES_MAX slices,
        // about 17 nodes per extra slice and QSA layer
        uint32_t n_qsa = 0;
        for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
            n_qsa += model.hparams.dsv4_compress_ratios[il] > 0 ? 1u : 0u;
        }
        res += 24u*(llama_memory_hybrid_idx_context::KPOOL_NEW_SLICES_MAX - 1)*n_qsa;
    }
    if (model.arch == LLM_ARCH_NEMOCHONK) {
        // R177: the attention layers run in slices, about 20 nodes each
        const int64_t chunk = llama_dsa_chunk_tokens(cparams.n_ctx_seq);
        uint32_t n_attn = 0;
        for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
            n_attn += model.hparams.is_recr(il) ? 0u : 1u;
        }
        if (chunk > 0) {
            res += 24u*(uint32_t) (n_tokens/chunk + 1)*n_attn;
        }
        if (const int64_t part = llama_nemochonk_part_tokens(cparams.n_ubatch)) {
            res += 8u*model.n_tensors()*(uint32_t) (n_tokens/part);  // R247: the other nodes once per part
        }
    }
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        n_outputs = std::max(n_outputs, n_tokens);

        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    gf_res_prev->reset();
    // D148: a reserve can change the memory layout or the compute buffers, drop the parked graphs too
    tg_graph_slots_reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, llama_ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    pin_causal_mask_to_local_backend(sched.get(), gf, &model);

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    llm_graph_params p = {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
    p.logits_topk = graph_logits_topk();
    return p;
}

bool llama_context::logits_topk_reserve_enabled() {
    // R176: LLAMA_TOPK_RESERVE=0 restores the reserve without the top-k tail (every prompt ubatch re-planned)
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_TOPK_RESERVE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

int32_t llama_context::logits_topk_capacity(int32_t k) {
    if (k <= 0) {
        return 0;
    }
    int32_t cap = 64;
    while (cap < k) {
        cap *= 2;
    }
    return cap;
}

int32_t llama_context::graph_logits_topk() const {
    // D165 H5: only the target context, without backend samplers and outside embedding mode
    // R201: and an MTP context whose logits come from two devices
    if ((cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.output_first == nullptr) || !sampling.samplers.empty() || cparams.embeddings) {
        return 0;
    }
    // R183: once a request has asked for it the tail stays, whatever the next requests read: an agent's side
    // requests (title, subagent) used to switch the graphs and back, with a reserve of both schedulers each time
    return logits_topk_reserve_enabled() ? logits_topk_capacity(logits_topk_max) : logits_topk;
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
        if (llama_d143_batch_guard_enabled() && !d143_begin_batch()) return GGML_STATUS_FAILED;
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // MoE experts kept in host memory (-ot/-ncmoe) are copied to a GPU for large batches (op offload); the
        // scheduler sends them to its first GPU, which with a layer split makes that GPU wait for the layer's
        // own GPU inside every ubatch and serializes the pipeline. Run them on the GPU that owns the layer.
        static const bool moe_offload_layer_dev = [] {
            const char * v = getenv("LLAMA_MOE_OFFLOAD_LAYER_DEV");
            return v == nullptr || atoi(v) != 0;
        }();
        if (moe_offload_layer_dev && il >= 0 && ubatch.n_tokens >= 32 && cur->op == GGML_OP_MUL_MAT_ID &&
                cur->src[0]->buffer != nullptr && ggml_backend_buffer_is_host(cur->src[0]->buffer)) {
            const auto & dev_layer = model.dev_layer(il);
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == dev_layer &&
                        ggml_backend_dev_type(dev_layer) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                        ggml_backend_supports_op(backend.get(), cur) && ggml_backend_offload_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                    break;
                }
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.blocks();
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }

    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy() = default;

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(const ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    size_t size_written = 0;
};

class llama_io_write_buffer : public llama_io_write_i {
public:
    llama_io_write_buffer(uint8_t * p, size_t len, llama_state_copy & copy) : ptr(p), buf_size(len), copy(copy) {}

    ~llama_io_write_buffer() {
        copy.copy(ranges, true);
    }

    void write(const void * src, size_t size) override {
        memcpy(advance(size), src, size);
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        ranges.push_back({ const_cast<ggml_tensor *>(tensor), offset, size, advance(size) });
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * advance(size_t size) {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        uint8_t * res = ptr;
        ptr += size;
        size_written += size;
        buf_size -= size;
        return res;
    }

    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    llama_state_copy & copy;
    std::vector<llama_tensor_range> ranges;
};

class llama_io_read_buffer : public llama_io_read_ranges {
public:
    llama_io_read_buffer(const uint8_t * p, size_t len, llama_state_copy & copy) :
        llama_io_read_ranges(const_cast<uint8_t *>(p), len), copy(copy) {}

    ~llama_io_read_buffer() {
        finish([this](const std::vector<llama_tensor_range> & ranges, bool to_host) { copy.copy(ranges, to_host); });
    }

private:
    llama_state_copy & copy;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io;
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

uint8_t * llama_context::state_pinned_staging(size_t size) {
    const char * env = std::getenv("LLAMA_CHECKPOINT_PINNED_STAGING");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) {
        return nullptr;
    }

    if (!state_pinned_alloc(buf_state_staging, size)) {
        return nullptr;
    }
    return static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf_state_staging.get()));
}

bool llama_context::state_pinned_alloc(ggml_backend_buffer_ptr & buf, size_t size) {
    if (buf && ggml_backend_buffer_get_size(buf.get()) >= size) {
        return true;
    }

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft) {
            break;
        }
    }
    if (!host_buft) {
        return false;
    }

    ggml_backend_buffer_ptr next(ggml_backend_buft_alloc_buffer(host_buft, size));
    if (!next || ggml_backend_buffer_get_type(next.get()) != host_buft) {
        LLAMA_LOG_WARN("%s: backend-pinned host allocation failed for %.2f MiB; using pageable checkpoint memory\n",
                __func__, size / 1024.0 / 1024.0);
        return false;
    }

    LLAMA_LOG_INFO("%s: allocated %.2f MiB backend-pinned checkpoint staging buffer\n",
            __func__, size / 1024.0 / 1024.0);
    buf = std::move(next);
    return true;
}

void llama_context::state_async_finish(state_async_copy & copy) {
    if (copy.dst == nullptr) {
        return;
    }
    for (size_t i = 0; i < copy.events.size(); i++) {
        if (copy.used[i]) {
            ggml_backend_event_synchronize(copy.events[i].get());
        }
    }
    std::memcpy(copy.dst, ggml_backend_buffer_get_base(copy.buf.get()), copy.size);
    // diagnostics: two runs of one prompt must give the same line for every layer of every checkpoint. The first layer
    // that does not names the ubatch, the device and the place where a run went wrong
    for (const auto & part : copy.parts) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i + 8 <= part.size; i += 8) {
            uint64_t w;
            std::memcpy(&w, copy.dst + part.offset + i, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        LLAMA_LOG_INFO("checkpoint hash: %s %016" PRIx64 "\n", part.name.c_str(), h);
    }
    copy.parts.clear();
    copy.dst = nullptr;
}

// collects the tensor ranges only; the headers go straight to the staging buffer
class llama_io_write_collect : public llama_io_write_i {
public:
    struct range {
        const ggml_tensor * tensor;
        uint8_t *           ptr;
        size_t              offset;
        size_t              size;
    };

    llama_io_write_collect(uint8_t * p, size_t len) : ptr(p), left(len) {}

    void write(const void * src, size_t size) override {
        advance(size);
        memcpy(ptr - size, src, size);
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        advance(size);
        ranges.push_back({ tensor, ptr - size, offset, size });
    }

    size_t n_bytes() override {
        return written;
    }

    std::vector<range> ranges;

private:
    void advance(size_t size) {
        if (size > left) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr     += size;
        left    -= size;
        written += size;
    }

    uint8_t * ptr;
    size_t    left;
    size_t    written = 0;
};

size_t llama_context::state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    // LLAMA_CHECKPOINT_ASYNC=0: the blocking copy
    static const bool enabled = [] {
        const char * v = std::getenv("LLAMA_CHECKPOINT_ASYNC");
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }();
    if (!enabled || size == SIZE_MAX || dst == nullptr) {
        return 0;
    }

    // ROCm only: there a copy to pinned memory is ordered by the stream behind the submitted graphs
    bool has_rocm = false;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events || std::strncmp(ggml_backend_dev_name(dev), "ROCm", 4) != 0) {
            return 0;
        }
        has_rocm = true;
    }
    if (!has_rocm) {
        return 0;
    }

    state_async_copy & copy = state_async[state_async_next];
    state_async_finish(copy);
    if (!state_pinned_alloc(copy.buf, size)) {
        return 0;
    }

    llama_io_write_collect io((uint8_t *) ggml_backend_buffer_get_base(copy.buf.get()), size);
    size_t written = 0;
    try {
        written = state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }

    // a range in host memory (recurrent state of a CPU layer) has no stream: the blocking copy takes such a state
    std::vector<size_t> owner(io.ranges.size(), SIZE_MAX);
    for (size_t r = 0; r < io.ranges.size(); r++) {
        const ggml_tensor * t = io.ranges[r].tensor;
        const ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;
        const ggml_backend_dev_t    dev    = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
        if (dev == nullptr || ggml_backend_buffer_is_host(buffer)) {
            return 0;
        }
        for (size_t b = 0; b < backends.size(); b++) {
            if (ggml_backend_get_device(backends[b].get()) == dev) {
                owner[r] = b;
                break;
            }
        }
        if (owner[r] == SIZE_MAX) {
            return 0;
        }
    }

    copy.events.resize(backends.size());
    copy.used.assign(backends.size(), false);
    for (size_t r = 0; r < io.ranges.size(); r++) {
        const size_t b = owner[r];
        if (!copy.events[b]) {
            copy.events[b].reset(ggml_backend_event_new(ggml_backend_get_device(backends[b].get())));
            if (!copy.events[b]) {
                return 0;
            }
        }
        copy.used[b] = true;
    }
    for (size_t r = 0; r < io.ranges.size(); r++) {
        const auto & range = io.ranges[r];
        ggml_backend_tensor_get_async(backends[owner[r]].get(), range.tensor, range.ptr, range.offset, range.size);
    }
    for (size_t b = 0; b < backends.size(); b++) {
        if (copy.used[b]) {
            ggml_backend_event_record(copy.events[b].get(), backends[b].get());
        }
    }

    static const bool hash = std::getenv("LLAMA_CHECKPOINT_HASH") != nullptr;
    if (hash) {
        for (const auto & range : io.ranges) {
            copy.parts.push_back({ ggml_get_name(range.tensor),
                    (size_t) (range.ptr - (uint8_t *) ggml_backend_buffer_get_base(copy.buf.get())), range.size });
        }
    }

    copy.dst  = dst;
    copy.size = written;
    state_async_next = (state_async_next + 1) % 2;
    return written;
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    try {
        const size_t staging_size = size == SIZE_MAX ? state_get_size() : size;
        uint8_t * staging = state_pinned_staging(staging_size);
        if (!staging) {
            llama_io_write_buffer io(dst, size, state_copy);
            return state_write_data(io);
        }

        size_t written = 0;
        {
            llama_io_write_buffer io(staging, size, state_copy);
            written = state_write_data(io);
        }
        std::memcpy(dst, staging, written);
        return written;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    try {
        const size_t staging_size = size == SIZE_MAX ? state_get_size() : size;
        uint8_t * staging = state_pinned_staging(staging_size);
        if (!staging) {
            llama_io_read_buffer io(src, size, state_copy);
            return state_read_data(io);
        }

        std::memcpy(staging, src, staging_size);
        llama_io_read_buffer io(staging, staging_size, state_copy);
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    try {
        const size_t staging_size = size == SIZE_MAX ? state_seq_get_size(seq_id, flags) : size;
        uint8_t * staging = state_pinned_staging(staging_size);
        if (!staging) {
            llama_io_write_buffer io(dst, size, state_copy);
            return state_seq_write_data(io, seq_id, flags);
        }

        size_t written = 0;
        {
            llama_io_write_buffer io(staging, size, state_copy);
            written = state_seq_write_data(io, seq_id, flags);
        }
        std::memcpy(dst, staging, written);
        return written;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    try {
        const size_t staging_size = size == SIZE_MAX ? state_seq_get_size(seq_id, flags) : size;
        uint8_t * staging = state_pinned_staging(staging_size);
        if (!staging) {
            llama_io_read_buffer io(src, size, state_copy);
            return state_seq_read_data(io, seq_id, flags);
        }

        std::memcpy(staging, src, staging_size);
        llama_io_read_buffer io(staging, staging_size, state_copy);
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

std::vector<uint8_t> llama_context::state_copy_get(llama_seq_id seq_id, int32_t id_park) {
    llama_io_write_ranges io;
    if (id_park > 0) {
        state_park_write(id_park, io);
    } else {
        state_seq_write_data(io, seq_id, 0);
    }
    const auto data = io.finish([this](const std::vector<llama_tensor_range> & ranges, bool to_host) { state_copy.copy(ranges, to_host); });
    return std::vector<uint8_t>(data.get(), data.get() + io.n_bytes());
}

void llama_context::state_verify(llama_seq_id seq_id, int32_t id_park, const std::vector<uint8_t> & ref, const char * what) {
    // the second read tells a wrong state from bytes that got lost on their way here
    for (int i = 0; i < 2; ++i) {
        const auto cur = state_copy_get(seq_id, id_park);
        if (cur == ref) {
            LLAMA_LOG_INFO("%s: %s: same bytes%s\n", __func__, what, i > 0 ? " in a second read" : "");
            return;
        }
        size_t n_bytes = 0;
        size_t n_bits  = 0;
        size_t first   = SIZE_MAX;
        size_t last    = 0;
        for (size_t j = 0; j < std::min(cur.size(), ref.size()); ++j) {
            uint8_t x = cur[j] ^ ref[j];
            if (x != 0) {
                n_bytes++;
                first = std::min(first, j);
                last  = j;
            }
            for (; x != 0; x &= x - 1) {
                n_bits++;
            }
        }
        LLAMA_LOG_ERROR("%s: %s: state %d has other bytes: %zu bytes, %zu bits, at %zu-%zu of %zu (size before: %zu)\n",
                __func__, what, id_park, n_bytes, n_bits, first, last, cur.size(), ref.size());
    }
}

// LLAMA_STATE_PARK_VERIFY=1: the state must have the same bytes before it is parked, in its parked form and when it is back
static bool llama_state_park_verify() {
    static const bool verify = std::getenv("LLAMA_STATE_PARK_VERIFY") != nullptr;
    return verify;
}

bool llama_context::state_park_write(int32_t id, llama_io_write_i & io) const {
    if (!memory->park_write(id, io)) {
        return false;
    }
    const auto & rest = state_parked.at(id).data;
    io.write(rest.data(), rest.size());
    return true;
}

int32_t llama_context::state_park(llama_seq_id seq_id, llama_pos p_keep) {
    // LLAMA_STATE_PARK=0: the caller copies the whole state instead
    static const bool enabled = [] {
        const char * v = std::getenv("LLAMA_STATE_PARK");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    if (!enabled || d143_poisoned || !memory || !memory->park_ready(seq_id)) {
        return 0;
    }
    synchronize();

    const int32_t id = ++state_park_last;

    std::vector<uint8_t> copy;
    if (llama_state_park_verify()) {
        copy = state_copy_get(seq_id, 0);
    }
    try {
        memory->park(id, seq_id, p_keep, [this](const std::vector<llama_tensor_range> & ranges, bool to_host) { state_copy.copy(ranges, to_host); });

        llama_io_write_ranges io;
        model.state_seq_write(io, seq_id);
        state_parked[id] = { seq_id, io.head_get(), std::move(copy) };
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: cannot park the state of sequence %d: %s\n", __func__, seq_id, err.what());
        state_park_drop(id);
        return 0;
    }
    if (llama_state_park_verify()) {
        state_verify(seq_id, id, state_parked.at(id).copy, "parked");
    }
    return id;
}

bool llama_context::state_unpark(int32_t id) {
    const auto it = state_parked.find(id);
    if (it == state_parked.end()) {
        return false;
    }
    synchronize();

    if (llama_state_park_verify() && memory->park_size(id, UINT32_MAX) > 0) {
        state_verify(0, id, it->second.copy, "before the return");
    }
    try {
        if (!memory->unpark(id)) {
            state_park_drop(id);
            return false;
        }
        llama_io_read_ranges io(it->second.data.data(), it->second.data.size());
        model.state_seq_read(io, it->second.seq_id);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: cannot restore a parked state: %s\n", __func__, err.what());
        state_park_drop(id);
        return false;
    }
    if (llama_state_park_verify()) {
        state_verify(it->second.seq_id, 0, it->second.copy, "back");
    }
    state_parked.erase(it);
    return true;
}

void llama_context::state_park_drop(int32_t id) {
    if (!memory) {
        return;
    }
    if (id == 0) {
        memory->park_clean_drop();
    } else {
        memory->park_drop(id);
        state_parked.erase(id);
    }
}

size_t llama_context::state_park_size(int32_t id, uint32_t n_rows) const {
    return memory ? memory->park_size(id, n_rows) : 0;
}

size_t llama_context::state_park_get_data(int32_t id, uint8_t * dst, size_t size) {
    if (!memory) {
        return 0;
    }
    try {
        if (dst == nullptr) {
            llama_io_write_dummy io;
            return state_park_write(id, io) ? io.n_bytes() : 0;
        }
        synchronize();
        llama_io_write_buffer io(dst, size, state_copy);
        return state_park_write(id, io) ? io.n_bytes() : 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving a parked state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    if (llama_d143_batch_guard_enabled()) synchronize();
        if (d143_poisoned) throw std::runtime_error("D143 numeric failure: recreate context before serializing state");
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);

        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            model.state_seq_write(io, s);
        }
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);

        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            model.state_seq_read(io, s);
        }
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (llama_d143_batch_guard_enabled()) synchronize();
        if (d143_poisoned) throw std::runtime_error("D143 numeric failure: recreate context before serializing sequence state");

    if (memory) {
        memory->state_write(io, seq_id, flags);

        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            model.state_seq_write(io, seq_id);
        }
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);

        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            model.state_seq_read(io, seq_id);
        }
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            // the PP and TG schedulers hold their compute buffers at the same time (whichever is active)
            for (const auto * s : { &sched_tg, &sched_tg_nextn_cache }) {
                if (*s) {
                    ret[buft].compute += ggml_backend_sched_get_buffer_size(s->get(), backend);
                }
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = gf_res_prev.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_rs_seq_replay             =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.samplers                    =*/ nullptr,
        /*.n_samplers                  =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
            LLAMA_LOG_ERROR("%s: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_logits_sink(llama_context * ctx, llama_logits_sink sink, void * user_data) {
    ctx->set_logits_sink(sink, user_data);
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

void llama_set_logits_topk(llama_context * ctx, int32_t k, bool keep_full) {
    ctx->set_logits_topk(k, keep_full);
}

int32_t llama_get_logits_topk_ith(llama_context * ctx, int32_t i, const llama_token ** ids, const float ** logits) {
    ctx->synchronize();

    return ctx->get_logits_topk_ith(i, ids, logits);
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

// Upstream-port: NextN embeddings API
void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_get_kv_groups_active(const llama_context * ctx) {
    return ctx->get_kv_groups_active();
}

void llama_prepare_kv_groups(llama_context * ctx, int32_t n_min) {
    ctx->prepare_kv_groups(n_min);
}

bool llama_kv_groups_ready(llama_context * ctx, uint32_t n_tokens) {
    return ctx->kv_groups_ready(n_tokens);
}

bool llama_draft_state_save(llama_context * ctx, uint32_t n_rows) {
    return ctx->draft_state_save(n_rows);
}

void llama_draft_state_back(llama_context * ctx) {
    ctx->draft_state_back();
}

llama_context * llama_beside_init(llama_context * ctx) {
    return ctx->beside_init();
}

bool llama_beside_begin(llama_context * beside, llama_context * mtp) {
    return beside->beside_begin(*mtp);
}

bool llama_beside_active(const llama_context * beside) {
    return beside->beside_active();
}

void llama_beside_refresh(llama_context * beside) {
    beside->beside_refresh();
}

void llama_beside_end(llama_context * beside, llama_context * mtp) {
    beside->beside_end(*mtp);
}

bool llama_beside_check_done(const llama_context * ctx) {
    return ctx->idle();
}

bool llama_set_kv_groups(llama_context * ctx, bool enabled) {
    return ctx->set_kv_groups(enabled);
}

void llama_set_nextn_tg_cache(llama_context * ctx, bool enabled) {
    ctx->set_nextn_tg_cache(enabled);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

void llama_set_embeddings_nextn_device(llama_context * ctx, bool enabled) {
    ctx->set_embeddings_nextn_device(enabled);
}

void llama_set_embeddings_nextn_device_capture(llama_context * ctx, bool enabled) {
    ctx->set_embeddings_nextn_device_capture(enabled);
}

bool llama_set_nextn_device_input(
        llama_context * dst, llama_context * src, uint32_t first_row, uint32_t n_rows) {
    return dst->set_nextn_device_input(src, first_row, n_rows);
}

void llama_clear_nextn_device_input(llama_context * ctx) {
    ctx->clear_nextn_device_input();
}

bool llama_select_nextn_device_row(llama_context * ctx, uint32_t row, const llama_context * via) {
    return ctx->select_nextn_device_row(row, via);
}

bool llama_decode_late_begin(llama_context * ctx) {
    return ctx->late_begin();
}

bool llama_decode_late_token(llama_context * ctx, llama_token token) {
    return ctx->late_token(token);
}

bool llama_model_output_halves(const llama_model * model) {
    return model->output_first != nullptr;
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

llama_context * llama_get_ctx_other(llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto * memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx->get_memory();
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

bool llama_context_seq_rm(
    struct llama_context * ctx,
            llama_seq_id   seq_id,
               llama_pos   p0,
               llama_pos   p1) {
    if (!ctx) {
        return true;
    }
    const bool ok = llama_memory_seq_rm(llama_get_memory(ctx), seq_id, p0, p1);

    return ok;
}

bool llama_context_seq_make_room(llama_context * ctx, llama_seq_id seq_id, uint32_t n_room, uint32_t n_keep) {
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_pos p_keep = mem ? mem->seq_room_pos(seq_id, n_room, n_keep) : -1;
    if (p_keep < 0) {
        return true;
    }

    // through host memory: the attention wants the cells of a sequence in one run, and this happens once in many
    // thousand tokens (32K cells of qwen4exp: 21 MiB)
    const int64_t t_start_us = ggml_time_us();
    size_t size = 0;
    if (mem->seq_rm(seq_id, 0, p_keep)) {
        std::vector<uint8_t> data(llama_state_seq_get_size(ctx, seq_id));
        size = data.size();
        if (size > 0 && llama_state_seq_get_data(ctx, data.data(), size, seq_id) == size &&
                llama_state_seq_set_data(ctx, data.data(), size, seq_id) > 0) {
            LLAMA_LOG_INFO("%s: sequence %d keeps its cells from position %d on, %.1f MiB moved in %.1f ms\n", __func__,
                    seq_id, p_keep, size / 1024.0 / 1024.0, (ggml_time_us() - t_start_us) / 1000.0);
            return true;
        }
    }

    LLAMA_LOG_WARN("%s: cannot move %.1f MiB of sequence %d, it starts again without a history\n", __func__, size / 1024.0 / 1024.0, seq_id);
    mem->seq_rm(seq_id, -1, -1);
    return false;
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ASYNC) {
        flags &= ~LLAMA_STATE_SEQ_FLAGS_ASYNC;
        const size_t written = ctx->state_seq_get_data_async(seq_id, dst, size, flags);
        if (written > 0) {
            return written;
        }
    }

    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

int32_t llama_state_park(llama_context * ctx, llama_seq_id seq_id, llama_pos p_keep) {
    return ctx->state_park(seq_id, p_keep);
}

bool llama_state_unpark(llama_context * ctx, int32_t id) {
    return ctx->state_unpark(id);
}

void llama_state_park_drop(llama_context * ctx, int32_t id) {
    ctx->state_park_drop(id);
}

size_t llama_state_park_size(llama_context * ctx, int32_t id, uint32_t n_rows) {
    return ctx->state_park_size(id, n_rows);
}

size_t llama_state_park_get_data(llama_context * ctx, int32_t id, uint8_t * dst, size_t size) {
    return ctx->state_park_get_data(id, dst, size);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    int ret;
    try {
        ret = ctx->encode(batch);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: exception while encoding: %s\n", __func__, err.what());
        return -3;
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown exception while encoding\n", __func__);
        return -3;
    }
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    static int64_t timeline_enter_us = 0;
    static int64_t timeline_exit_us  = 0;
    static int64_t timeline_call_us  = 0;
    const bool timeline = llama_decode_timeline_enabled();
    const int64_t t_enter_us = timeline ? ggml_time_us() : 0;
    if (timeline) {
        if (batch.n_tokens == 1 && timeline_exit_us != 0) {
            const int64_t between_us = t_enter_us - timeline_exit_us;
            LLAMA_LOG_INFO("%s: decode timeline period=%.3f call=%.3f sync_wait=%.3f other=%.3f ms\n", __func__,
                (t_enter_us - timeline_enter_us) / 1000.0, timeline_call_us / 1000.0,
                llama_decode_timeline_sync_us / 1000.0,
                (between_us - llama_decode_timeline_sync_us) / 1000.0);
        }
        llama_decode_timeline_sync_us = 0;
    }
    int ret;
    try {
        ret = ctx->decode(batch);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: exception while decoding: %s\n", __func__, err.what());
        return -3;
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown exception while decoding\n", __func__);
        return -3;
    }
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }
    if (timeline) {
        timeline_exit_us  = ggml_time_us();
        timeline_enter_us = t_enter_us;
        timeline_call_us  = timeline_exit_us - t_enter_us;
        // synchronize() calls made inside decode belong to the call itself.
        llama_decode_timeline_sync_us = 0;
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}
