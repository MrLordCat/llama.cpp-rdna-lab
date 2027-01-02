#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <unordered_map>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft",         COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"eagle3",        COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"mtp",           COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"ngram_simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"ngram_v2",      COMMON_SPECULATIVE_TYPE_NGRAM_V2},
    {"ngram-v2",      COMMON_SPECULATIVE_TYPE_NGRAM_V2}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

static bool common_speculative_model_arch_is(const llama_model * model, const char * arch) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return false;
    }
    return std::strcmp(buf, arch) == 0;
}

static bool common_speculative_env_enabled(const char * name, bool fallback) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "no") != 0;
}

#if defined(GGML_USE_HIP)
static constexpr int32_t COMMON_MTP_SPARSE_STRIDE_DEFAULT = 32768;
static constexpr int32_t COMMON_MTP_SPARSE_CHUNK_DEFAULT  = 4096;
static constexpr bool    COMMON_MTP_DEFER_SPARSE_DEFAULT  = true;
#else
static constexpr int32_t COMMON_MTP_SPARSE_STRIDE_DEFAULT = 0;
static constexpr int32_t COMMON_MTP_SPARSE_CHUNK_DEFAULT  = 0;
static constexpr bool    COMMON_MTP_DEFER_SPARSE_DEFAULT  = false;
#endif

static constexpr uint32_t COMMON_MTP_CTX_DEFAULT = 32768; // R207

// D148: see common_speculative_prefill_tail (speculative.h)
int32_t common_speculative_prefill_tail::tail_start(int32_t n_prompt, int32_t n_first) const {
    int32_t start = std::max(0, n_prompt - window);
    if (n_ubatch > 0 && start > n_first) {
        start -= (start - n_first) % n_ubatch;
    }
    return start;
}

int32_t common_speculative_prefill_tail::sparse_row_shift(int32_t n_tokens) const {
    const bool sparse = window > 0 && n_tokens > window && n_tokens > capture_all && sparse_stride > 0 &&
            std::min(sparse_stride, sparse_chunk) > 0;
    return sparse ? capture_all : 0;
}

common_speculative_prefill_tail common_speculative_prefill_tail_rows(const llama_context * ctx_tgt) {
    common_speculative_prefill_tail res;

    const char * env_w = std::getenv("LLAMA_SPEC_PREFILL_WINDOW");
    res.window = env_w ? std::max(0, std::atoi(env_w)) : 256;

    bool aligned_tail = false;  // must match llama_mtp_aligned_tail (src/llama-context.cpp)
    if (ctx_tgt != nullptr) {
        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", arch, sizeof(arch));
        aligned_tail = std::strcmp(arch, "qwen4exp") == 0 || std::strcmp(arch, "nemochonk") == 0;
    }

    // qwen4exp: a draft row costs ~0.014 ms (Vulkan), so a longer captured tail is cheaper than the
    // extra target ubatch; qwen35 measured the opposite (D138, ~0.45 ms per row). R184: nemochonk streams its
    // experts once per ubatch, so there the extra ubatch costs seconds
    const char * env_a = std::getenv("LLAMA_SPEC_PREFILL_TAIL_ALIGN");
    const bool align = env_a != nullptr ? std::atoi(env_a) != 0 : aligned_tail;

    // D149: must match llama_mtp_sparse_defaults (src/llama-context.cpp)
    const char * env_s = std::getenv("LLAMA_SPEC_PREFILL_SPARSE_STRIDE");
    const char * env_c = std::getenv("LLAMA_SPEC_PREFILL_SPARSE_CHUNK");
    res.sparse_stride = env_s ? std::max(0, std::atoi(env_s)) : (aligned_tail ? 0 : COMMON_MTP_SPARSE_STRIDE_DEFAULT);
    res.sparse_chunk  = env_c ? std::max(0, std::atoi(env_c)) : COMMON_MTP_SPARSE_CHUNK_DEFAULT;

    if (align && res.window > 0 && ctx_tgt != nullptr) {
        res.n_ubatch = (int32_t) llama_n_ubatch(ctx_tgt);
    }
    res.capture_all = res.window + (res.n_ubatch > 0 ? res.n_ubatch - 1 : 0);

    return res;
}

static bool common_mtp_sparse_capture_pos(llama_pos pos, int32_t n_tokens, const common_speculative_prefill_tail & tail) {
    const int32_t window = tail.window;
    // D148: capture_all >= window, the aligned tail batch is captured in full
    if (window == 0 || n_tokens <= std::max(window, tail.capture_all)) {
        return true;
    }

    const int32_t stride = tail.sparse_stride;
    const int32_t chunk  = std::min(stride, tail.sparse_chunk);

    return stride > 0 && chunk > 0 && pos >= 0 && pos % stride < chunk;
}

static bool common_mtp_sparse_capture_active(int32_t n_tokens, const common_speculative_prefill_tail & tail) {
    return tail.window > 0 && n_tokens > tail.window && tail.sparse_stride > 0 && tail.sparse_chunk > 0;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us   = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_process_us = 0; // total time spent processing target outputs in this implementation in microseconds.
    int64_t t_draft_us   = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us  = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    virtual void set_process_enabled(bool /*enabled*/, int32_t /*n_tokens_next*/) {}

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    virtual int32_t draft_n_exact() const { return 0; }

    // R228: the token behind the accepted ones, for accept()
    llama_token id_next = LLAMA_TOKEN_NULL;
    // the caches hold tokens behind the accepted ones that the next draft goes on from
    virtual bool ahead() const { return false; }
    // no longer
    virtual void stop() {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_nextn() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        const int ret = llama_decode(ctx_dft, batch);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    bool need_embd() const override {
        return false;
    }
};

// R184: how far to draft when a verified token is not free. With experts outside VRAM each token of a target pass costs
// about a third of a one-token pass, and each step of the head a fifth, so a fixed --spec-draft-p-min loses either on
// text the head cannot predict or on code it can. Here a drafted token is kept while the chance that it and all tokens
// before it are accepted is worth its share of the pass, and the head runs again only while the chance is worth both
// costs. Nothing is measured or learned at run time: the same request always gets the same drafts.
// LLAMA_MTP_DRAFT_COST=STEP,TOKEN: costs relative to a one-token pass; 0 = off, --spec-draft-p-min decides.
struct common_mtp_draft_cost {
    float step  = 0.0f;
    float token = 0.0f;

    bool enabled() const { return token > 0.0f; }

    static common_mtp_draft_cost get(const llama_model * model, const common_params_speculative_draft & params) {
        common_mtp_draft_cost res;
        if (const char * env = std::getenv("LLAMA_MTP_DRAFT_COST")) {
            if (std::sscanf(env, "%f,%f", &res.step, &res.token) != 2) {
                res = {};
            }
        } else if (params.p_min <= 0.0f && common_speculative_model_arch_is(model, "nemochonk")) {
            res = { 0.20f, 0.32f };
        }
        return res;
    }

    // the share of tokens accepted at this confidence of the head, given that the tokens before were: 2540 tokens of the
    // NemoChonk head on code, prose, Russian, a code review and an edit. Its own numbers are too high (0.85 -> 0.55)
    static float accepted(float p) {
        static constexpr float edge[]  = {        0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.99f };
        static constexpr float share[] = { 0.10f, 0.13f, 0.23f, 0.29f, 0.41f, 0.43f, 0.51f, 0.55f, 0.66f, 0.80f, 0.97f };
        int i = 0;
        while (i < (int) std::size(edge) && p >= edge[i]) {
            i++;
        }
        return share[i];
    }

    // chance: of the whole draft so far. The next token is accepted with 0.6 on average
    bool keep(float chance) const { return chance >= token; }
    bool more(float chance) const { return 0.6f*chance >= step + token; }
};

// R216: how long a draft on groups of KV cells should be. A check takes about as long for 64 tokens as for 8, but all that comes
// after the first wrong token is lost. The times are those of Qwen3.8 on one RX 9070 XT at PCIe 4.0 x8, fixed, so that the same
// request gives the same drafts; twice or half of them cost a few percent of the speed. The share of wrong tokens is that of the
// last drafts of the answer
struct common_kv_groups_length {
    double wrong = 0.0;  // the older the less
    double right = 0.0;

    double share_wrong() const { return (wrong + 1.0) / (wrong + right + 75.0); }  // R214: one in 45 to 100

    int32_t best(int32_t n_max, llama_pos n_past) const {
        const double e = share_wrong();
        const double ms_token = 16.0;                         // to draft a token (R224)
        const double ms_check = 25.0 + 1.95 * n_past / 1000;  // everything else: the state, the check over the link (R220, R221), sampling
        int32_t n_best = 0;
        double  r_best = 0.0;
        for (const int32_t n : { 8, 16, 24, 32, 48, 64, 96, 128 }) {
            if (n > n_max) {
                break;
            }
            // the right tokens before the first wrong one, and the one that the check brings itself
            const double r = (1.0 - std::pow(1.0 - e, n)) * (1.0 - e) / e + 1.0;
            const double v = r / (n * ms_token + ms_check);
            if (v > r_best) {
                r_best = v;
                n_best = n;
            }
        }
        return n_best;
    }

    // R228: the tokens that a pass on groups brings, 1 to 4. The text decides that, not the time, like the share of wrong tokens
    double passes = 0.0;
    double tokens = 0.0;

    void add_passes(int32_t n_passes, int32_t n_tokens) {
        passes = 0.8 * passes + n_passes;
        tokens = 0.8 * tokens + n_tokens;
    }

    // R228: the drafts behind the first one of a chain, each of them written while the one before is checked. The first wrong token ends the chain,
    // so the best length is the one with the shortest chain: a check costs its time once more for every draft, a long draft goes on when the check is
    // done. Times as above. The first draft has nothing beside it, so it is short (build_logs/r228-beside/choose.py: within 1% of the best length)
    static constexpr int32_t BESIDE_FIRST = 12;
    int32_t beside(int32_t n_max, llama_pos n_past) const {
        const double e        = share_wrong();
        const double per_pass = (tokens + 2.2 * 4) / (passes + 4);
        const double ms_check = 16.0 + 1.2 * (25.0 + 1.95 * n_past / 1000);  // with its launch, beside passes
        const double n_beside = (ms_check - 16.0) / 52.0;                    // passes meanwhile
        const double r_first  = std::pow(1.0 - e, BESIDE_FIRST + 1.5);
        int32_t n_best = 0;
        double  t_best = 0.0;
        for (const int32_t n : { 8, 10, 12, 16, 20, 24, 28, 32, 38, 44 }) {
            if (n > n_max && n_best > 0) {
                break;
            }
            const double m     = n + 0.5 + per_pass / 2;  // tokens on average: a pass brings some more
            const double r     = std::pow(1.0 - e, m);
            const double round = ms_check + std::max(0.0, m / per_pass - n_beside) * 45.0;
            const double t     = r_first * (round + ms_check + r * round / (1.0 - r));
            if (n_best == 0 || t < t_best) {
                t_best = t;
                n_best = n;
            }
        }
        return std::min(n_best, n_max);
    }

    void add(int32_t n_draft, int32_t n_accepted) {
        wrong = 0.9 * wrong + (n_accepted < n_draft ? 1.0 : 0.0);
        right = 0.9 * right + n_accepted;
    }
};

// R218: next to drafts on groups of KV cells a draft is as good as free where the model copies earlier text (an agent that rewrites a
// file), but its check costs a pass over the full KV like any other. So the MTP implementation asks ngram-v2 for long matches only: before
// a draft, and after every pass on groups, where the match may include tokens that the draft itself has just written
struct common_copy_source {
    virtual ~common_copy_source() = default;

    // appends to dp.result up to n_max tokens, the way earlier text went on after dp.prompt, dp.id_last and dp.result.
    // Returns their number, 0: no match that is worth a check
    virtual int32_t copy(common_speculative_draft_params & dp, int32_t n_max) = 0;

    // n_accepted: of the whole draft that the last copy was the end of
    virtual void copy_checked(int32_t n_accepted) = 0;
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)
    common_mtp_draft_cost cost;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]
    std::vector<llama_pos>          pending_pos; // [n_seq] position of pending_h, -1 if invalid

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<std::vector<llama_pos>> verify_pos;
    std::vector<std::vector<uint32_t>> verify_device_rows;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;
    bool process_enabled = true;
    bool device_handoff = false;
    common_speculative_prefill_tail prefill_tail; // D148
    bool deferred_sparse_prefill = false;
    uint32_t deferred_device_first_row = 0;

    int32_t n_devices = 1;    // of the target
    bool    output_halves = false; // R201, see llama_model_output_halves
    float   step_rate = 1.0f; // R200: how often a step was followed by another one

    // LLAMA_MTP_DRAFT_TRACE=FILE (one slot): per draft the confidences of its tokens and how many were accepted
    FILE * trace = std::getenv("LLAMA_MTP_DRAFT_TRACE") ? std::fopen(std::getenv("LLAMA_MTP_DRAFT_TRACE"), "w") : nullptr;
    std::vector<float> trace_p;

    // R216, see draft_on_groups
    int32_t              groups_n   = 0;      // tokens per draft at most, 0: off
    common_kv_groups_length groups_len;
    int32_t              groups_drafted = 0;  // tokens of the draft that is being checked, 0: it was not on groups
    int64_t              groups_t_done  = 0;
    int32_t              groups_min = 24576;  // cells before the draft; LLAMA_SPEC_KV_GROUPS_MIN
    bool                 groups_fixed = false;  // LLAMA_SPEC_KV_GROUPS_FIXED=1: always groups_n tokens
    bool                 groups_log = false;  // LLAMA_SPEC_KV_GROUPS_LOG=1
    int32_t              n_exact    = 0;      // see common_speculative_draft_n_exact
    llama_batch          groups_batch = {};
    std::vector<uint8_t> groups_state;
    common_copy_source * copies   = nullptr;  // R218
    int32_t              n_copied = 0;        // tokens at the end of the draft that is being checked that are a copy

    // R228: a second context goes on drafting while the target checks, see llama_beside_init. The last token of such a draft is not checked with the
    // others: the second context starts with it, and no cell of the KV is written by both. The check brings the token for its place anyway
    struct beside_draft {
        bool            off = false;  // LLAMA_SPEC_BESIDE=0, or it is not possible
        llama_context * ctx = nullptr;
        bool on       = false;        // ctx stands behind the draft that is being checked or was checked last
        bool expected = false;        // the next batch of the target is the check
        bool go       = false;        // ctx can go on
        llama_token guess = LLAMA_TOKEN_NULL;  // the last token of that draft
        llama_pos   pos   = 0;        // and its position
        llama_pos   pending = -1;     // pending_pos of the target
        int32_t     n_want  = 0;      // tokens of the next draft, fixed before the check: how far ctx gets meanwhile must not change the text
        std::vector<llama_tokens> passes;  // that ctx has written behind the guess
        llama_token        id_last = LLAMA_TOKEN_NULL;  // where ctx goes on
        llama_pos          n_past  = 0;
        common_sampler_ptr draw;
        llama_batch        check   = {};
        int32_t n_failed    = 0;      // starts in a row
        int32_t n_meanwhile = 0;      // passes beside the last check
        int64_t t_begin     = 0;      // of these passes
        int64_t t_end       = 0;
        bool    done        = false;  // the check was done by then
    } beside;

    bool flush_deferred_sparse() {
        if (!deferred_sparse_prefill) {
            return true;
        }
        deferred_sparse_prefill = false;
        const int32_t rc = decode_hidden_batch(
                this->params.ctx_dft, this->params.ctx_tgt, deferred_device_first_row);
        if (rc != 0) {
            SPC_ERR("failed to flush deferred sparse MTP prefill rc=%d\n", (int) rc);
            return false;
        }
        return true;
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        // D148: the handoff row is n_embd_out wide (hc*n_embd for qwen4exp, n_embd otherwise)
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));
        n_devices    = llama_model_n_devices(llama_get_model(ctx_tgt));

        cost = common_mtp_draft_cost::get(llama_get_model(ctx_dft), this->params);
        if (cost.enabled()) {
            SPC_INF("MTP draft length by value: a draft step costs %.2f and a verified token %.2f of a one-token pass\n",
                    cost.step, cost.token);
        }

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        output_halves = llama_model_output_halves(llama_get_model(ctx_dft));
        if (output_halves) {
            llama_set_logits_topk(ctx_dft, 10, false);  // R201: the devices pick the largest logits themselves
        } else if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        const bool has_ctx_other = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        is_mem_shared = has_ctx_other && common_speculative_model_arch_is(llama_get_model(ctx_dft), "gemma4");
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        const char * device_handoff_env = std::getenv("LLAMA_MTP_DEVICE_HANDOFF");
        // D094 c8: device handoff used to be HIP-only. Vulkan can use it too
        // (lazy staging alloc works, numerics identical - measured 2026-08-05);
        // it removes the per-step host round-trip of h_nextn in the MTP loop.
        const bool device_handoff_default = true;
        device_handoff = n_seq == 1 && !chain_heads && !is_mem_shared &&
                (device_handoff_env ? std::strcmp(device_handoff_env, "0") != 0 : device_handoff_default);
        if (device_handoff) {
            llama_set_embeddings_nextn_device(ctx_tgt, true);
            llama_set_embeddings_nextn_device(ctx_dft, true);
            SPC_INF("%s", "MTP device hidden-state handoff enabled\n");
        }

        // D148: must match the server's split of the final prompt batch
        prefill_tail = common_speculative_prefill_tail_rows(ctx_tgt);
        if (prefill_tail.n_ubatch > 0) {
            SPC_INF("MTP prompt tail aligned to the target ubatch (%d), captured in full up to %d rows\n",
                    prefill_tail.n_ubatch, prefill_tail.capture_all);
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_pos.assign(n_seq, -1);

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_pos.assign(n_seq, {});
        verify_device_rows.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        groups_n = n_seq == 1 && device_handoff ? common_speculative_kv_groups_n(&params) : 0;
        if (groups_n > 0) {
            const char * env = std::getenv("LLAMA_SPEC_KV_GROUPS_MIN");
            groups_min   = env ? std::atoi(env) : groups_min;
            groups_log   = common_speculative_env_enabled("LLAMA_SPEC_KV_GROUPS_LOG", false);
            groups_fixed = common_speculative_env_enabled("LLAMA_SPEC_KV_GROUPS_FIXED", false);
            groups_batch = llama_batch_init(4, 0, 1);
            beside.off   = !common_speculative_env_enabled("LLAMA_SPEC_BESIDE", true) || groups_n < 16;
            beside.check = llama_batch_init(groups_n + 1, 0, 1);
            llama_prepare_kv_groups(ctx_tgt, groups_min);
            SPC_INF("drafts of up to %d tokens on groups of KV cells behind %d tokens or more\n", groups_n, groups_min);
        }
    }

    int decode_hidden_batch(llama_context * ctx_dst, llama_context * ctx_src, uint32_t first_row) {
        if (!device_handoff) {
            return llama_decode(ctx_dst, batch);
        }
        if (!llama_set_nextn_device_input(ctx_dst, ctx_src, first_row, (uint32_t) batch.n_tokens)) {
            SPC_ERR("failed to bind %d backend-resident MTP hidden rows at row %u\n",
                    batch.n_tokens, first_row);
            return -3;
        }

        float * host_embd = batch.embd;
        batch.embd = nullptr;
        const int rc = llama_decode(ctx_dst, batch);
        batch.embd = host_embd;
        llama_clear_nextn_device_input(ctx_dst);
        return rc;
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
        if (groups_n > 0) {
            stop();
            if (beside.ctx != nullptr) {
                llama_free(beside.ctx);
            }
            llama_batch_free(beside.check);
            llama_batch_free(groups_batch);
        }
    }

    int32_t draft_n_exact() const override {
        return n_exact;
    }

    bool ahead() const override {
        return beside.on;
    }

    // the draft context works for the target again, and what the second context has written ahead is gone
    void stop() override {
        if (!beside.on) {
            return;
        }
        beside.on       = false;
        beside.expected = false;
        beside.passes.clear();
        beside.draw.reset();
        llama_beside_end(beside.ctx, params.ctx_dft);
        llama_context_seq_rm(params.ctx_tgt, 0, beside.pos, -1);
        llama_context_seq_rm(params.ctx_dft, 0, beside.pos, -1);
        pending_pos[0]   = beside.pending;
        verify_h_rows[0] = 0;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;

        stop();
        groups_len     = {};
        groups_drafted = 0;  // of a draft that a cancelled request never checked
        n_copied       = 0;
        flush_deferred_sparse();

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    void set_process_enabled(bool enabled, int32_t n_tokens_next) override {
        // A sparse block may stay deferred while capture is disabled, but it
        // must be consumed before the next capture overwrites target staging.
        // This also covers adjacent active batches where the gate stays true.
        // R173 section 3v: only a sparse batch stages over the block; a batch
        // that is not sparse (the prompt tail) is staged below it, so the block
        // waits for that batch's process() call. Consumed here, the draft decode
        // drained the target pipeline before the tail was queued (~210 ms of an
        // 8K Qwen3.8 prompt on two cards).
        if (enabled && deferred_sparse_prefill &&
                (n_tokens_next < 0 || prefill_tail.sparse_row_shift(n_tokens_next) > 0)) {
            flush_deferred_sparse();
        }

        if (process_enabled == enabled) {
            return;
        }

        process_enabled = enabled;
        // Keep the target graph topology stable for device handoff, but gate
        // the actual hidden-state capture to the active recent window below.
        llama_set_embeddings_nextn(params.ctx_tgt, enabled || device_handoff, /*masked*/ false);
        if (device_handoff) {
            llama_set_embeddings_nextn_device_capture(params.ctx_tgt, enabled);
        }

        if (!enabled) {
            std::fill(pending_pos.begin(), pending_pos.end(), -1);
            std::fill(verify_h_rows.begin(), verify_h_rows.end(), 0);
            for (auto & rows : verify_h) {
                rows.clear();
            }
            for (auto & rows : verify_pos) {
                rows.clear();
            }
            for (auto & rows : verify_device_rows) {
                rows.clear();
            }
        }

        SPC_INF("MTP draft prefill %s (windowed prefill, target output %s)\n",
                enabled ? "enabled" : "disabled", (enabled || device_handoff) ? "resident" : "disabled");
    }

    bool process(const llama_batch & batch_in) override {
        if (beside.on && beside.expected && batch_in.n_tokens == beside.check.n_tokens && batch_in.token != nullptr &&
                batch_in.pos[0] == beside.check.pos[0] && batch_in.token[0] == beside.check.token[0]) {
            // the draft context has its rows from the second context. accept() brings those of the target when a token was wrong
            beside.expected = false;
            draft_beside();
            return true;
        }
        stop();
        return process_rows(batch_in);
    }

    bool process_rows(const llama_batch & batch_in) {
        if (!process_enabled) {
            return true;
        }

        // R173 section 3v: a sparse block left for this batch (set_process_enabled); this reuses `batch`, so before
        // it is rebuilt below
        if (!flush_deferred_sparse()) {
            return false;
        }

        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;
        // R173 section 3v: the target stages the rows of a sparse batch this many rows higher
        const int32_t row_shift = device_handoff ? prefill_tail.sparse_row_shift(n_tokens) : 0;
        std::vector<int32_t> selected_beg(n_seq, -1);
        std::vector<int32_t> selected_end(n_seq, -1);

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const float * h_tgt = device_handoff ? nullptr : llama_get_embeddings_nextn(ctx_tgt);
        if (!device_handoff && h_tgt == nullptr) {
            SPC_ERR("%s", "target NextN embeddings were not extracted\n");
            return false;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            common_batch_clear(batch);

            std::vector<llama_pos> first_added_pos(n_seq, -1);
            int32_t device_first_row = -1;

            // R247: a draft context smaller than the one of the target (R207) takes the end of a long batch: one of nemochonk on one card
            // (32768 tokens) is as long as the whole draft context. An eighth stays free for the answer. Not less than that: with half of
            // the cells 67% of the drafts were accepted instead of 73%
            const int32_t n_rows_dft = (int32_t) (llama_n_ctx_seq(ctx_dft) - llama_n_ctx_seq(ctx_dft)/8);
            const int32_t k_first    = !chain_heads && n_seq == 1 && llama_n_ctx_seq(ctx_dft) < llama_n_ctx_seq(ctx_tgt) ?
                    std::max(0, n_tokens - n_rows_dft) : 0;

            for (int k = k_first; k < n_tokens; ++k) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);
                const llama_seq_id seq_id = batch_in.seq_id[k][0];
                if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                    continue;
                }

                const llama_pos cur_pos = batch_in.pos[k];
                if (!common_mtp_sparse_capture_pos(cur_pos, n_tokens, prefill_tail)) {
                    continue;
                }
                selected_end[seq_id] = k;
                if (selected_beg[seq_id] < 0) {
                    selected_beg[seq_id] = k;
                }

                const float * h_prev = nullptr;
                int32_t device_row = -1;

                const bool prev_row_ok =
                        k > 0 &&
                        batch_in.n_seq_id[k - 1] == 1 &&
                        batch_in.seq_id[k - 1][0] == seq_id &&
                        batch_in.pos[k - 1] + 1 == cur_pos;
                const bool pending_ok =
                        pending_pos[seq_id] >= 0 && pending_pos[seq_id] + 1 == cur_pos;
                // Device rows have to stay contiguous with the rows already added,
                // so the in-batch predecessor wins whenever it exists: staging row
                // k holds the target's NextN row for input row k-1, which is the
                // very token the pending row would have supplied. The host path
                // keeps the pending row first - it can express any row order,
                // because the hidden state is copied into the batch row by row.
                const bool use_prev_row = prev_row_ok && (device_handoff || !pending_ok);

                if (use_prev_row) {
                    if (device_handoff) {
                        // Target rows start at staging row one, so h[k - 1]
                        // is staging row k (k + row_shift in a sparse batch).
                        device_row = k + row_shift;
                    } else {
                        h_prev = h_tgt + (size_t) (k - 1) * n_embd;
                    }
                } else if (pending_ok) {
                    if (device_handoff) {
                        // Staging row 0 cannot start a sparse batch: the rows
                        // after it are staged row_shift rows higher (R173 3v).
                        // It drops one row of history at a block start.
                        if (row_shift > 0) {
                            continue;
                        }
                        device_row = 0;
                    } else {
                        h_prev = pending_h[seq_id].data();
                    }
                }

                if ((!device_handoff && h_prev == nullptr) || (device_handoff && device_row < 0)) {
                    continue;
                }

                if (device_handoff) {
                    if (device_first_row < 0) {
                        device_first_row = device_row;
                    } else if (device_row != device_first_row + batch.n_tokens) {
                        if (device_row == 0) {
                            // Staging row 0 is the pending continuation, so it can
                            // only start a batch. A prompt-cache trim or a restored
                            // checkpoint can hand it back mid-batch; skip this token
                            // instead of failing the whole batch - the target still
                            // verifies, and the next iteration picks the row up
                            // through pending_pos again.
                            SPC_TRC("skipping the pending MTP device row mid-batch: first=%d batch_row=%d\n",
                                    device_first_row, batch.n_tokens);
                            continue;
                        }
                        SPC_ERR("non-contiguous MTP device rows: first=%d current=%d batch_row=%d\n",
                                device_first_row, device_row, batch.n_tokens);
                        return false;
                    }
                }

                common_batch_add(batch, batch_in.token[k], cur_pos, { seq_id }, 0);
                if (!device_handoff) {
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_prev, row_bytes);
                }

                if (first_added_pos[seq_id] < 0) {
                    first_added_pos[seq_id] = cur_pos;
                }
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            if (!chain_heads) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (first_added_pos[seq_id] < 0) {
                        continue;
                    }
                    if (!llama_memory_seq_rm(mem_dft, seq_id, first_added_pos[seq_id], -1)) {
                        SPC_ERR("failed to trim MTP prefill memory for sequence %d at position %d\n",
                                (int) seq_id, (int) first_added_pos[seq_id]);
                        return false;
                    }
                }
            }

            // R207: the draft context may be smaller than the one of the target
            if (!chain_heads && batch.n_tokens > 0) {
                const uint32_t n_ctx_dft = llama_n_ctx_seq(ctx_dft);
                const uint32_t n_room    = (uint32_t) (batch.n_tokens + std::max(0, params.n_max) + 1);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (first_added_pos[seq_id] >= 0 && n_room < n_ctx_dft) {
                        llama_context_seq_make_room(ctx_dft, seq_id, n_room, std::min(n_ctx_dft/2, n_ctx_dft - n_room));
                    }
                }
            }

            bool ok = true;
            const bool defer_sparse = device_handoff && !chain_heads &&
                    common_speculative_env_enabled(
                            "LLAMA_MTP_DEFER_SPARSE_PREFILL", COMMON_MTP_DEFER_SPARSE_DEFAULT) &&
                    common_mtp_sparse_capture_active(n_tokens, prefill_tail) && batch.n_tokens > 0 && batch.n_tokens < n_tokens;
            if (defer_sparse) {
                deferred_sparse_prefill = true;
                deferred_device_first_row = (uint32_t) std::max(0, device_first_row);
                SPC_TRC("deferred sparse MTP prefill: rows=%d source_row=%u\n",
                        batch.n_tokens, deferred_device_first_row);
            } else if (batch.n_tokens > 0) {
                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (first_added_pos[seq_id] < 0) {
                                continue;
                            }
                            if (!llama_memory_seq_rm(mem_dft, seq_id, first_added_pos[seq_id], -1)) {
                                SPC_ERR("failed to trim chained MTP prefill memory for sequence %d at position %d\n",
                                        (int) seq_id, (int) first_added_pos[seq_id]);
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) {
                            break;
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    const int32_t rc = decode_hidden_batch(ctx_dft, ctx_tgt, (uint32_t) std::max(0, device_first_row));
                    if (rc != 0) {
                        SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.pos[0]);
                        ok = false;
                        break;
                    }
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t batch_beg = selected_beg[seq_id] >= 0 ? selected_beg[seq_id] : i_batch_beg[seq_id];
            const int32_t batch_end = selected_end[seq_id] >= 0 ? selected_end[seq_id] : i_batch_end[seq_id];
            const int32_t n_rows = batch_end - batch_beg + 1;
            verify_h_rows[seq_id] = n_rows;
            if (!device_handoff) {
                verify_h[seq_id].resize((size_t) n_rows * n_embd);
            }
            verify_pos[seq_id].resize(n_rows);
            verify_device_rows[seq_id].resize(device_handoff ? n_rows : 0);

            for (int32_t i = 0; i < n_rows; ++i) {
                const int32_t i_batch = batch_beg + i;
                if (device_handoff) {
                    verify_device_rows[seq_id][i] = 1 + row_shift + i_batch;
                } else {
                    const float * h = h_tgt + (size_t) i_batch * n_embd;
                    std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                }
                verify_pos[seq_id][i] = batch_in.pos[i_batch];
            }

            if (device_handoff) {
                if (!llama_select_nextn_device_row(ctx_tgt, verify_device_rows[seq_id][n_rows - 1], ctx_dft)) {
                    SPC_ERR("%s", "failed to select the pending MTP device row\n");
                    return false;
                }
            } else {
                std::memcpy(pending_h[seq_id].data(),
                        verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
            }
            pending_pos[seq_id] = verify_pos[seq_id][n_rows - 1];
        }

        return true;
    }

    // One pass of ctx on groups of KV cells behind id_last, with a draft of the MTP block inside. Appends the tokens it brings to out; id_last and
    // n_past are then those of the next pass. go: another one can follow. false: it failed
    bool pass_on_groups(llama_context * ctx, common_sampler * draw, llama_token & id_last, llama_pos & n_past, llama_tokens & out, bool & go) {
        const llama_seq_id seq_id  = 0;
        const llama_vocab * vocab  = llama_model_get_vocab(llama_get_model(ctx));
        const int32_t      n_vocab = llama_vocab_n_tokens(vocab);

        // what works for the target works for ctx meanwhile
        const int32_t   n_max   = params.n_max;
        llama_context * ctx_tgt = params.ctx_tgt;
        params.n_max   = std::min(n_max, 3);  // batches of up to 4 tokens run on groups
        params.ctx_tgt = ctx;

        llama_tokens small;
        common_speculative_draft_params_vec inner(1);
        inner[0].drafting = true;
        inner[0].n_max    = params.n_max;
        inner[0].n_past   = n_past;
        inner[0].id_last  = id_last;
        inner[0].result   = &small;
        inner[0].smpl     = draw;
        draft_mtp(inner);

        common_batch_clear(groups_batch);
        common_batch_add(groups_batch, id_last, n_past, { seq_id }, true);
        for (size_t i = 0; i < small.size(); i++) {
            common_batch_add(groups_batch, small[i], n_past + 1 + (llama_pos) i, { seq_id }, true);
        }
        bool ok = llama_decode(ctx, groups_batch) == 0 && process_rows(groups_batch);
        if (!ok) {
            SPC_ERR("%s", "a draft on groups of KV cells failed\n");
        } else {
            go = llama_get_kv_groups_active(ctx);

            size_t      n_acc = 0;
            llama_token next  = LLAMA_TOKEN_NULL;
            for (;; n_acc++) {
                if (draw) {
                    next = common_sampler_sample(draw, ctx, (int) n_acc);
                    common_sampler_accept(draw, next, true);
                } else {
                    const llama_token * ids  = nullptr;  // nullptr: the sampler of the server reads all of them
                    const float *       vals = nullptr;
                    const int32_t       k    = llama_get_logits_topk_ith(ctx, (int32_t) n_acc, &ids, &vals);
                    if (k <= 0) {
                        vals = llama_get_logits_ith(ctx, (int32_t) n_acc);
                    }
                    const int64_t best = std::max_element(vals, vals + (k > 0 ? k : n_vocab)) - vals;
                    next = k > 0 ? ids[best] : (llama_token) best;
                }
                if (n_acc == small.size() || next != small[n_acc]) {
                    break;
                }
            }
            accept_rows(seq_id, (uint16_t) n_acc);
            if (n_acc < small.size() && !llama_context_seq_rm(ctx, seq_id, n_past + 1 + (llama_pos) n_acc, -1)) {
                SPC_ERR("%s", "a draft on groups of KV cells could not roll back\n");
                ok = false;
            } else {
                small.resize(n_acc);
                small.push_back(next);
                for (const llama_token id : small) {
                    out.push_back(id);
                    if (llama_vocab_is_eog(vocab, id)) {
                        go = false;
                        break;
                    }
                }
                id_last = next;
                n_past += (llama_pos) small.size();
            }
        }
        params.n_max   = n_max;
        params.ctx_tgt = ctx_tgt;
        go = go && ok;
        return ok;
    }

    // R228: out was written behind dp.n_past, and the second context stands behind it. Its last token becomes the guess that this one goes on with
    void beside_hold_back(const common_speculative_draft_params & dp) {
        llama_tokens & out = *dp.result;
        beside.guess    = out.back();
        beside.pos      = dp.n_past + (llama_pos) out.size();
        beside.expected = true;
        beside.go       = true;
        beside.n_want   = beside_n_want(dp, (int32_t) out.size());
        beside.passes.clear();
        out.pop_back();
        common_batch_clear(beside.check);
        common_batch_add(beside.check, dp.id_last, dp.n_past, { 0 }, true);
        for (size_t i = 0; i < out.size(); i++) {
            common_batch_add(beside.check, out[i], dp.n_past + 1 + (llama_pos) i, { 0 }, true);
        }
        n_exact = (int32_t) out.size() + 2;  // the draft context keeps all
    }

    static constexpr int32_t BESIDE_MIN = 8;  // the answer ends: a shorter draft is not worth a chain

    // Tokens of the draft behind this one of n_out tokens. A pass brings up to 4, and the draft has to stay within groups_n and the end of the
    // answer, which is only known when it is near: n_max is below groups_n then
    int32_t beside_n_want(const common_speculative_draft_params & dp, int32_t n_out) const {
        const int32_t n_most = (dp.n_max < groups_n ? dp.n_max - n_out : groups_n) - 3;
        return groups_fixed || n_most < BESIDE_MIN ? n_most : groups_len.beside(n_most, dp.n_past);
    }

    // The target has just written a draft on groups: the second context takes over from there
    bool beside_start() {
        for (int i = 0; i < 2 && !beside.off; i++) {
            if (beside.ctx == nullptr) {
                const int64_t t0 = ggml_time_us();
                beside.ctx = llama_beside_init(params.ctx_tgt);
                if (beside.ctx == nullptr) {
                    break;
                }
                llama_set_embeddings_nextn(beside.ctx, true, /*masked*/ false);
                llama_set_embeddings_nextn_device(beside.ctx, true);
                SPC_INF("drafts go on beside the check of the one before (%.0f ms)\n", (ggml_time_us() - t0) / 1000.0);
            }
            if (llama_beside_begin(beside.ctx, params.ctx_dft)) {
                beside.n_failed = 0;
                beside.on      = true;
                beside.pending = -1;  // the drafts of the target have gone over it
                return true;
            }
            llama_free(beside.ctx);  // its memory has moved
            beside.ctx = nullptr;
        }
        if (++beside.n_failed >= 3) {
            SPC_INF("%s", "no drafts beside the check of the one before\n");
            beside.off = true;
        }
        return false;
    }

    bool beside_pass() {
        llama_tokens out;
        if (!beside.go || !llama_beside_active(beside.ctx) || !pass_on_groups(beside.ctx, beside.draw.get(), beside.id_last, beside.n_past, out, beside.go)) {
            beside.go = false;
            return false;
        }
        beside.passes.push_back(std::move(out));
        return true;
    }

    // while the target checks
    void draft_beside() {
        size_t n = 0;
        beside.n_meanwhile = 0;
        beside.t_begin     = ggml_time_us();
        beside.done        = false;
        while (n <= (size_t) beside.n_want && !(beside.done = llama_beside_check_done(params.ctx_tgt)) && beside_pass()) {
            n += beside.passes.back().size();
            beside.n_meanwhile++;
        }
        beside.done  = beside.done || llama_beside_check_done(params.ctx_tgt);
        beside.t_end = ggml_time_us();
    }

    // The draft behind a right one: the second context has written a part of it already. The result is the same, however large that part is
    void draft_from_beside(common_speculative_draft_params & dp) {
        const int64_t t0     = ggml_time_us();
        const int32_t n_most = std::min(groups_n, dp.n_max);
        const size_t  n_had  = beside.passes.size();
        llama_tokens & out = *dp.result;
        size_t n_used = 0;
        while ((int32_t) out.size() <= beside.n_want) {
            if (copies != nullptr && !out.empty()) {
                n_copied = copies->copy(dp, n_most - (int32_t) out.size());
                if (n_copied > 0) {
                    break;
                }
            }
            if (n_used == beside.passes.size() && !beside_pass()) {
                break;
            }
            const llama_tokens & pass = beside.passes[n_used++];
            out.insert(out.end(), pass.begin(), pass.end());
        }
        groups_len.add_passes((int32_t) n_used, (int32_t) out.size() - n_copied);
        const bool more = n_copied == 0 && beside.go && llama_beside_active(beside.ctx) && (int32_t) out.size() > beside.n_want &&
            beside_n_want(dp, (int32_t) out.size()) >= BESIDE_MIN;
        if (more) {
            // the check brings these cells back. What the one before it has written is final, the groups get it
            llama_context_seq_rm(params.ctx_tgt, 0, dp.n_past, -1);
            llama_beside_refresh(beside.ctx);
        }
        if (more && llama_kv_groups_ready(params.ctx_tgt, 2*groups_n + 8)) {  // for this draft and the next one
            beside_hold_back(dp);
        } else {
            stop();
            out.resize(std::min<size_t>(out.size(), n_most));
        }
        groups_drafted = (int32_t) out.size() - n_copied;
        groups_t_done  = ggml_time_us();
        if (groups_log) {
            SPC_INF("draft on groups: %d tokens and %d copied in %d passes, %d of them beside the check, %.1f ms behind it\n", groups_drafted, n_copied,
                    (int) n_used, (int) std::min(n_used, n_had), (groups_t_done - t0) / 1000.0);
        }
    }

    // R216: the target writes the draft on groups of KV cells (R215), with drafts of the MTP block inside. Its own pass over the
    // full KV then checks all of it at once. Behind a long prompt with the KV in RAM that pass takes as long for 30 tokens as for one.
    // false: not possible here, nothing has changed
    bool draft_on_groups(common_speculative_draft_params & dp) {
        auto * ctx_tgt = params.ctx_tgt;
        const int32_t n_most = std::min(groups_n, dp.n_max);
        // R228: this draft starts a chain, if one more fits behind it
        const int32_t n_first = groups_fixed ? n_most - 3 : common_kv_groups_length::BESIDE_FIRST;
        bool chain = !beside.off && dp.n_past >= groups_min && beside_n_want(dp, n_first + 4) >= BESIDE_MIN && llama_kv_groups_ready(ctx_tgt, 2*groups_n + 8);
        const int32_t n_want = chain ? n_first : groups_fixed ? n_most : groups_len.best(n_most, dp.n_past);
        if (n_want < 8 || dp.n_past < groups_min || !llama_kv_groups_ready(ctx_tgt, n_want + 4) || !llama_set_kv_groups(ctx_tgt, true)) {
            return false;
        }

        const int64_t t0 = ggml_time_us();
        const llama_seq_id seq_id = 0;
        const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

        // the recurrent state does not roll back that far
        const bool quick = llama_draft_state_save(ctx_tgt, 4);
        if (!quick) {
            groups_state.resize(llama_state_seq_get_size_ext(ctx_tgt, seq_id, flags));
        }
        if (!quick && llama_state_seq_get_data_ext(ctx_tgt, groups_state.data(), groups_state.size(), seq_id, flags | LLAMA_STATE_SEQ_FLAGS_ASYNC) == 0 &&
            llama_state_seq_get_data_ext(ctx_tgt, groups_state.data(), groups_state.size(), seq_id, flags) == 0) {
            llama_set_kv_groups(ctx_tgt, false);
            return false;
        }
        const int64_t t1 = ggml_time_us();

        common_sampler_ptr draw(common_sampler_clone_draft(dp.smpl));

        llama_tokens & out = *dp.result;
        llama_token id_last = dp.id_last;
        llama_pos   n_past  = dp.n_past;
        int32_t     n_pass  = 0;
        bool        go      = true;
        chain = chain && quick;
        while (go && (int32_t) out.size() < n_want + (chain ? 1 : 0)) {
            if (copies != nullptr && !out.empty()) {
                n_copied = copies->copy(dp, n_most - (int32_t) out.size());
                if (n_copied > 0) {
                    break;
                }
            }
            if (!pass_on_groups(ctx_tgt, draw.get(), id_last, n_past, out, go)) {
                break;
            }
            n_pass++;
        }
        const int64_t t2 = ggml_time_us();
        groups_len.add_passes(n_pass, (int32_t) out.size() - n_copied);
        chain = chain && go && n_copied == 0 && (int32_t) out.size() > n_want && beside_start();
        if (!chain && n_copied == 0 && (int32_t) out.size() > n_want) {
            out.resize(n_want);
        }

        llama_set_kv_groups(ctx_tgt, false);
        if (quick) {
            llama_draft_state_back(ctx_tgt);
        }
        if ((!quick && llama_state_seq_set_data_ext(ctx_tgt, groups_state.data(), groups_state.size(), seq_id, flags) == 0) ||
                !llama_context_seq_rm(ctx_tgt, seq_id, dp.n_past, -1)) {
            GGML_ABORT("the state before a draft on groups of KV cells could not be restored");
        }
        if (chain) {
            beside.id_last = id_last;
            beside.n_past  = n_past;
            beside.draw    = std::move(draw);
            beside_hold_back(dp);
        } else {
            // the cell of id_last came from the exact row before it. The check brings the rows of the others
            llama_memory_seq_rm(llama_get_memory(params.ctx_dft), seq_id, dp.n_past + 1, -1);
            pending_pos[seq_id]   = -1;
            verify_h_rows[seq_id] = 0;
            n_exact = 1;
        }

        const int64_t t3 = ggml_time_us();
        groups_drafted = (int32_t) out.size() - n_copied;
        groups_t_done  = t3;

        if (groups_log) {
            SPC_INF("draft on groups: %d tokens and %d copied in %d passes, %.1f ms (%.1f per pass), state out %.1f ms, back %.1f ms\n",
                    groups_drafted, n_copied, n_pass,
                    (t2 - t1) / 1000.0, (t2 - t1) / 1000.0 / std::max(1, n_pass), (t1 - t0) / 1000.0, (t3 - t2) / 1000.0);
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        n_exact        = 0;
        groups_drafted = 0;
        n_copied       = 0;
        if (groups_n > 0 && dparams[0].drafting) {
            auto & dp = dparams[0];
            if (copies != nullptr && dp.n_past >= groups_min) {
                n_copied      = copies->copy(dp, std::min(groups_n, dp.n_max));
                groups_t_done = ggml_time_us();
            }
            if (n_copied > 0 || !beside.on || dp.n_max < beside.n_want + 3 || dp.id_last != beside.guess || dp.n_past != beside.pos) {
                stop();
            }
            if (n_copied > 0) {
                return;
            }
            if (beside.on) {
                draft_from_beside(dp);
                return;
            }
            if (draft_on_groups(dp)) {
                return;
            }
        }
        draft_mtp(dparams);
    }

    void draft_mtp(common_speculative_draft_params_vec & dparams) {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<float> chance(n_seq, 1.0f);
        std::vector<common_sampler_ptr> draw(n_seq);  // R225

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());
            draw[seq_id].reset(common_sampler_clone_draft(dp.smpl));

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
            if (!device_handoff) {
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);
            }

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        if (!is_mem_shared && !chain_heads) {
            auto * mem_dft = llama_get_memory(ctx_dft);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].n_past, -1);
                }
            }
        }

        int i = 0;

        bool ahead = false; // R200: this step was launched in the pass before

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < n_past
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is n_past, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].n_past, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            if (!ahead) {
                llama_context * hidden_src = i == 0 ? params.ctx_tgt : ctx_dft;
                const uint32_t hidden_row = i == 0 ? 0 : 1;
                int ret = decode_hidden_batch(ctx_dft, hidden_src, hidden_row);
                if (ret != 0) {
                    SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                    break;
                }
            }

            // R200: the next step is launched while this one runs, its token comes when it is known. A step that is not
            // wanted then runs for nothing: on two devices while the first one checks the draft before it, unless that one
            // computes logits of the step as well (R201)
            ahead = false;
            if (device_handoff && i + 1 < params.n_max && ((n_devices > 1 && !output_halves) || step_rate > 0.85f) && llama_decode_late_begin(ctx_dft)) {
                common_batch_clear(batch);
                common_batch_add(batch, 0, dparams[0].n_past + i + 1, { 0 }, true);
                ahead = decode_hidden_batch(ctx_dft, ctx_dft, 1) == 0;  // otherwise it is decoded as usual below
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = device_handoff ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = draw[seq_id] ? common_sampler_draw(draw[seq_id].get(), cur_p->data, cur_p->size) : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                chance[seq_id] *= common_mtp_draft_cost::accepted(cur_p->data[0].p);
                const bool keep = cost.enabled() ? cost.keep(chance[seq_id]) : cur_p->data[0].p >= params.p_min;
                if (i + 1 < params.n_max) {
                    const bool more = keep && !(cost.enabled() && !cost.more(chance[seq_id]));
                    step_rate += 0.05f*((more ? 1.0f : 0.0f) - step_rate);
                }
                if (ahead) {
                    // wanted or not, the device waits for it
                    ahead = llama_decode_late_token(ctx_dft, id);
                    if (!ahead) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, dparams[seq_id].n_past + i + 1, -1);
                    }
                }
                if (!keep) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }
                if (trace) {
                    trace_p.push_back(cur_p->data[0].p);
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size() || (cost.enabled() && !cost.more(chance[seq_id]))) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.n_past + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (device_handoff) {
                    common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.n_past, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (beside.on) {
            // the token behind the draft was a guess, and right or wrong like the others
            const bool right = n_accepted == groups_drafted && id_next == beside.guess && llama_beside_active(beside.ctx);
            groups_len.add(groups_drafted + 1, right ? groups_drafted + 1 : n_accepted);
            if (groups_log) {
                const int64_t t_now = ggml_time_us();
                SPC_INF("draft on groups: %d of %d right and the guess behind it %s, checked in %.1f ms beside %d passes (%.1f ms before them, %.1f ms "
                        "in them, the check %s, %.1f ms behind them); one in %.0f wrong so far\n",
                        (int) n_accepted, groups_drafted, right ? "too" : "not", (t_now - groups_t_done) / 1000.0, beside.n_meanwhile,
                        (beside.t_begin - groups_t_done) / 1000.0, (beside.t_end - beside.t_begin) / 1000.0, beside.done ? "done" : "not done",
                        (t_now - beside.t_end) / 1000.0, 1.0 / groups_len.share_wrong());
            }
            groups_drafted = 0;
            if (right) {
                // the exact row before the guess: for the draft context when this chain ends
                beside.pending = llama_select_nextn_device_row(params.ctx_tgt, 1 + n_accepted, nullptr) ? beside.pos - 1 : -1;
                return;
            }
            stop();
            beside.check.n_tokens = std::min<int32_t>(beside.check.n_tokens, n_accepted + 1);
            if (!process_rows(beside.check)) {
                SPC_ERR("%s", "the draft context did not get the rows of a check\n");
                return;
            }
        }

        if (groups_drafted + n_copied > 0) {
            if (groups_drafted > 0) {
                groups_len.add(groups_drafted, std::min<int32_t>(n_accepted, groups_drafted));
            }
            if (n_copied > 0) {
                copies->copy_checked(n_accepted);
            }
            if (groups_log) {
                SPC_INF("draft on groups: %d of %d + %d copied right, checked in %.1f ms; one in %.0f wrong so far\n", (int) n_accepted,
                        groups_drafted, n_copied, (ggml_time_us() - groups_t_done) / 1000.0, 1.0 / groups_len.share_wrong());
            }
            groups_drafted = 0;
            n_copied       = 0;
        }
        accept_rows(seq_id, n_accepted);
    }

    void accept_rows(llama_seq_id seq_id, uint16_t n_accepted) {
        if (trace && !trace_p.empty()) {
            for (const float p : trace_p) {
                fprintf(trace, "%.3f ", p);
            }
            fprintf(trace, "| %d\n", (int) n_accepted);
            fflush(trace);
            trace_p.clear();
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (device_handoff) {
            if ((size_t) i_h >= verify_device_rows[seq_id].size() ||
                    !llama_select_nextn_device_row(params.ctx_tgt, verify_device_rows[seq_id][i_h], params.ctx_dft)) {
                SPC_ERR("failed to select accepted MTP device row %d for seq %d\n", i_h, (int) seq_id);
                return;
            }
        } else {
            const size_t row_bytes = (size_t) n_embd * sizeof(float);
            std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        }
        if ((size_t) i_h < verify_pos[seq_id].size()) {
            pending_pos[seq_id] = verify_pos[seq_id][i_h];
        }
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_nextn() const override {
        return true;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

// D169 ngram v2: exact suffix matcher over the tokens of one sequence (its prompt and everything accepted so far).
// The last n_match tokens, the sampled one included, are looked up in a hash index of every earlier n_match-gram of
// the sequence. Each candidate is compared token by token, so a hash collision never gives a draft. The longest
// match among the most recent candidates wins and its continuation is drafted, up to n_max tokens (63 by default:
// with the sampled token a 64-row verify, the width of one matmul tile; a 65th row costs a whole extra tile). A
// continuation that runs into the end of the history goes on from the draft itself (repeated lines, table rows).
// Nothing is shared between sequences and nothing is reset on low acceptance: a match is either exact or absent.
struct common_speculative_impl_ngram_v2 : public common_speculative_impl, public common_copy_source {
    common_params_speculative_ngram_v2 params;

    static constexpr int32_t MAX_CAND  = 64;  // most recent candidates compared per lookup
    static constexpr int32_t MAX_MATCH = 256; // a match is measured up to this length

    // D169 v2.3: re-anchoring. A copy of the input with local edits (fix the typos, rename, add comments) breaks
    // at every edit, and the n_match-gram search finds the input again only n_match tokens after it: a Russian
    // word is 3-5 tokens, so those were 3-5 words drafted by MTP or decoded one by one. After a draft rejected at
    // a token copied from the input, the next RE_GIVE tokens look for their last RE_K tokens within RE_WIN input
    // tokens after the rejected one and draft RE_LEN tokens from there (32 rows: with the 3-row MTP verify and the
    // 64-row draft three graphs, the parked TG graphs of the target). Only the input: a list the model writes
    // itself (weeks of a plan) repeats with other numbers, and re-anchoring there drafted the wrong ones.
    // Simulated on S1 Qwen4 (sim24.py): ru_edit 191 -> 273 t/s next to MTP, 142 -> 251 alone, prose unchanged.
    // LLAMA_NGRAM_V2_REANCHOR=0 disables it
    static constexpr int32_t RE_K    = 2;
    static constexpr int32_t RE_WIN  = 16;
    static constexpr int32_t RE_LEN  = 31;
    static constexpr int32_t RE_GIVE = 48;

    // R218, see common_copy_source (one sequence). Behind copy_from tokens only copy() drafts, draft() does nothing. A copy of which fewer
    // than COPY_MIN tokens were right doubles the match that the next one needs. Simulated on Qwen3.8 (build_logs/r218-ngram-groups/sim.py):
    // eight file edits 18 -> 36 t/s behind 250K tokens and 33 -> 102 behind 62K
    static constexpr int32_t COPY_MIN  = 8;
    static constexpr int32_t COPY_RE_K = 3;
    int32_t copy_from = INT32_MAX;
    int32_t copy_need = 0;  // tokens of the match, from n_match on
    int32_t copy_pre  = 0;  // tokens of the draft before the copy

    // R236: short drafts (params.n_short). A dense model that waits for its weights checks a second token for 6% of a pass, so a guess pays from a
    // chance of about 5% on. The guess: what followed the last two tokens, or the last one, when they stood there before. A guess belongs to a
    // class: tokens of the context, how many of the places before that one agree with it, how many there are. How often a class is right is
    // learned while writing, whatever the language or kind of text. R250: also from a guess that was too weak for a draft. Without that a limit
    // above the chance every class starts with (15%) kept them all silent for good
    static constexpr int32_t SHORT_K    = 2;
    static constexpr int32_t SHORT_LOOK = 3;
    static constexpr float   SHORT_KEEP = 400.0f; // guesses a class remembers
    float short_min = 0.05f; // least chance that a token and all before it are right
    struct short_rate {
        float right = 0.6f;
        float asked = 4.0f;
    };
    short_rate short_rates[SHORT_K][SHORT_LOOK + 1][SHORT_LOOK + 1];
    struct short_index {
        std::unordered_map<llama_token, uint32_t> head1;
        std::unordered_map<uint64_t, uint32_t>    head2;
        std::vector<uint32_t> prev[SHORT_K]; // like seq_info::prev
    };

    struct seq_info {
        short_index low;
        std::vector<short_rate *> asked;             // the classes of the pending short draft, token by token
        short_rate * watch     = nullptr;            // the class of a guess that was not drafted,
        llama_token  watch_tok = LLAMA_TOKEN_NULL;   // the guess,
        size_t       watch_at  = 0;                  // and the place in h it is for
        llama_tokens h;                              // committed tokens of the sequence
        std::unordered_map<uint64_t, uint32_t> head; // hash of an n_match-gram -> its latest end position (exclusive)
        std::vector<uint32_t> prev;                  // prev[e]: previous end position with the same hash, 0 = none
        int64_t n_prompt  = 0;  // tokens of the input (begin), the only source re-anchoring copies from
        int64_t last_src  = -1; // source position of the last own draft, -1 = none pending
        int64_t last_base = 0;  // committed tokens when it was drafted
        int32_t last_n    = 0;  // its length
        int64_t ptr       = -1; // input position of the first rejected draft token, -1 = not re-anchoring
        int64_t rej_at    = 0;  // sequence position of the token the target emitted in its place
    };

    std::vector<seq_info> sinfos;
    bool reanchor = true;
    // D169: LLAMA_NGRAM_V2_TRACE=1 prints how often re-anchoring was armed and how often it drafted
    bool     re_trace   = false;
    uint64_t n_re_arm   = 0;  // accept() marked a draft rejected at a token copied from the input
    uint64_t n_re_try   = 0;  // draft_reanchor ran (the ordinary match found nothing)
    uint64_t n_re_hit   = 0;  // it found the input again and drafted from there
    uint64_t n_re_blind = 0;  // the ordinary match found nothing and re-anchoring was not armed

    common_speculative_impl_ngram_v2(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_V2, n_seq)
        , params(params.ngram_v2) {
        this->params.n_match = std::max(1, this->params.n_match);
        SPC_TRC("adding speculative implementation 'ngram-v2' (n_match=%d, n_max=%d)\n",
                this->params.n_match, this->params.n_max);
        sinfos.resize(n_seq);
        for (auto & s : sinfos) {
            reset(s);
        }
        const char * env = std::getenv("LLAMA_NGRAM_V2_REANCHOR");
        reanchor = env == nullptr || std::atoi(env) != 0;
        const char * tr = std::getenv("LLAMA_NGRAM_V2_TRACE");
        re_trace = tr != nullptr && std::atoi(tr) != 0;
        const char * sm = std::getenv("LLAMA_NGRAM_V2_SHORT_MIN");
        short_min = sm != nullptr ? (float) std::atof(sm) : short_min;
    }

    ~common_speculative_impl_ngram_v2() override {
        if (re_trace) {
            fprintf(stderr, "ngram-v2 re-anchoring: armed %llu, tried %llu, drafted %llu, not armed %llu\n",
                    (unsigned long long) n_re_arm, (unsigned long long) n_re_try,
                    (unsigned long long) n_re_hit, (unsigned long long) n_re_blind);
        }
    }

    static uint64_t hash(const llama_token * p, int32_t n) {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int32_t i = 0; i < n; ++i) {
            h = (h ^ (uint32_t) p[i]) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
        }
        return h;
    }

    static void reset(seq_info & s) {
        s.h.clear();
        s.head.clear();
        s.prev.assign(1, 0);
        s.n_prompt = 0;
        s.last_src = -1;
        s.ptr      = -1;
        s.low.head1.clear();
        s.low.head2.clear();
        for (auto & p : s.low.prev) {
            p.assign(1, 0);
        }
        s.asked.clear();
    }

    static uint64_t pair_key(llama_token a, llama_token b) {
        return (uint64_t) (uint32_t) a << 32 | (uint32_t) b;
    }

    // the last token of h ends a context of one and of two tokens
    static void push_short(seq_info & s) {
        const uint32_t    e = (uint32_t) s.h.size();
        const llama_token b = s.h[e - 1], a = e > 1 ? s.h[e - 2] : LLAMA_TOKEN_NULL;
        for (auto & p : s.low.prev) {
            p.push_back(0);
        }
        if (b < 0) {
            return;
        }
        uint32_t & h1 = s.low.head1[b];
        s.low.prev[0][e] = h1;
        h1 = e;
        if (a >= 0) {
            uint32_t & h2 = s.low.head2[pair_key(a, b)];
            s.low.prev[1][e] = h2;
            h2 = e;
        }
    }

    void push(seq_info & s, llama_token tok) const {
        const int32_t m = params.n_match;
        s.h.push_back(tok);
        s.prev.push_back(0);
        if (params.n_short > 0) {
            push_short(s);
        }
        const size_t e = s.h.size();
        if ((int32_t) e < m) {
            return;
        }
        // media chunks appear as LLAMA_TOKEN_NULL in the text tokens: never index or draft them
        for (size_t i = e - m; i < e; ++i) {
            if (s.h[i] < 0) {
                return;
            }
        }
        const uint64_t key = hash(s.h.data() + e - m, m);
        auto it = s.head.find(key);
        if (it != s.head.end()) {
            s.prev[e] = it->second;
            it->second = (uint32_t) e;
        } else {
            s.head.emplace(key, (uint32_t) e);
        }
    }

    // R238: takes the last token back, the index is as before its push()
    void pop(seq_info & s) const {
        const size_t e = s.h.size();
        const auto undo = [](auto & head, const auto & key, uint32_t before) {
            if (before != 0) {
                head[key] = before;
            } else {
                head.erase(key);
            }
        };
        if (params.n_short > 0) {
            const llama_token b = s.h[e - 1], a = e > 1 ? s.h[e - 2] : LLAMA_TOKEN_NULL;
            if (b >= 0) {
                undo(s.low.head1, b, s.low.prev[0][e]);
                if (a >= 0) {
                    undo(s.low.head2, pair_key(a, b), s.low.prev[1][e]);
                }
            }
            for (auto & p : s.low.prev) {
                p.pop_back();
            }
        }
        const size_t m = params.n_match;
        if (e >= m && std::all_of(s.h.end() - m, s.h.end(), [](llama_token t) { return t >= 0; })) {
            undo(s.head, hash(s.h.data() + e - m, m), s.prev[e]);
        }
        s.prev.pop_back();
        s.h.pop_back();
    }

    // bring the index in line with the committed tokens; within a request they only grow. A context shift or another
    // prompt takes back what is different, or rebuilds it when that is more than half: a chat loses the reasoning of the
    // last answer in every turn, and a new index took 10 ms behind 100K tokens (R238)
    // (full_check compares everything, otherwise the last 64 shared tokens)
    void sync(seq_info & s, const llama_tokens & p, bool full_check) const {
        bool ok = p.size() >= s.h.size();
        if (ok) {
            const size_t n_chk = full_check ? s.h.size() : std::min<size_t>(s.h.size(), 64);
            for (size_t i = s.h.size() - n_chk; i < s.h.size(); ++i) {
                if (s.h[i] != p[i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            size_t same = 0;
            while (same < s.h.size() && same < p.size() && s.h[same] == p[same]) {
                same++;
            }
            if (same > s.h.size()/2) {
                while (s.h.size() > same) {
                    pop(s);
                }
                s.n_prompt = 0;
                s.last_src = -1;
                s.ptr      = -1;
                s.asked.clear();
            } else {
                reset(s);
            }
        }
        if (s.h.empty()) {
            s.h.reserve(p.size() + 1024);
            s.prev.reserve(p.size() + 1025);
            s.head.reserve(p.size());
        }
        for (size_t i = s.h.size(); i < p.size(); ++i) {
            push(s, p[i]);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & s = sinfos[seq_id];
        sync(s, prompt, true);
        copy_need  = params.n_match;
        s.n_prompt = (int64_t) prompt.size();
        s.last_src = -1;
        s.ptr      = -1;
        s.watch    = nullptr;
    }

    static void short_judge(short_rate & r, bool right) {
        r.right += right;
        r.asked += 1.0f;
        if (r.asked > SHORT_KEEP) {
            r.right *= 0.5f;
            r.asked *= 0.5f;
        }
    }

    void draft_one(llama_seq_id seq_id, common_speculative_draft_params & dp) {
        auto & s = sinfos[seq_id];
        auto & result = *dp.result;

        sync(s, *dp.prompt, false);
        s.last_src = -1;
        s.asked.clear();
        if (s.watch != nullptr && s.watch_at <= s.h.size()) {
            short_judge(*s.watch, (s.watch_at < s.h.size() ? s.h[s.watch_at] : dp.id_last) == s.watch_tok);
        }
        s.watch = nullptr;

        if (params.n_max <= 0 || dp.id_last < 0 || dp.n_past >= copy_from) {
            return;
        }
        const int32_t n_max = dp.n_max > 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
        const int64_t n     = (int64_t) s.h.size();

        int32_t len = 0;
        int64_t src = draft_match(s, dp, n_max, len);
        if (result.empty() && reanchor) {
            if (s.ptr >= 0) {
                ++n_re_try;
            } else {
                ++n_re_blind;
            }
            src = draft_reanchor(s, dp, std::min(RE_LEN, n_max), RE_K);
            if (src >= 0) {
                ++n_re_hit;
            }
        }
        if (!result.empty() && src >= 0) {
            s.last_src  = src;
            s.last_n    = (int32_t) result.size();
            s.last_base = n;
        }
        if (result.empty() && params.n_short > 0) {
            draft_short(s, dp, std::min(params.n_short, n_max));
        }
    }

    // R236, see SHORT_K
    void draft_short(seq_info & s, common_speculative_draft_params & dp, int32_t n_max) {
        auto & result = *dp.result;
        const int64_t n = (int64_t) s.h.size();
        auto tok = [&](int64_t i) -> llama_token {
            return i < n ? s.h[i] : (i == n ? dp.id_last : result[i - n - 1]);
        };
        float chance = 1.0f;
        while ((int32_t) result.size() < n_max) {
            const int64_t     end = n + 1 + (int64_t) result.size();
            const llama_token b = tok(end - 1), a = end > 1 ? tok(end - 2) : LLAMA_TOKEN_NULL;
            llama_token  best = LLAMA_TOKEN_NULL;
            short_rate * rate = nullptr;
            for (int32_t k = 0; k < SHORT_K; ++k) {
                uint32_t e = 0;
                if (k == 0) {
                    const auto it = s.low.head1.find(b);
                    e = it != s.low.head1.end() ? it->second : 0;
                } else if (a >= 0) {
                    const auto it = s.low.head2.find(pair_key(a, b));
                    e = it != s.low.head2.end() ? it->second : 0;
                }
                if (e == 0) {
                    continue;
                }
                const llama_token t = tok(e); // e <= n: the token behind the last committed one is id_last
                if (t < 0) {
                    continue;
                }
                int32_t n_same = 0, n_seen = 0;
                bool    same = true;
                for (uint32_t q = s.low.prev[k][e]; q != 0 && n_seen < SHORT_LOOK; q = s.low.prev[k][q], ++n_seen) {
                    same    = same && s.h[q] == t;
                    n_same += same;
                }
                short_rate & r = short_rates[k][n_same][n_seen];
                if (rate == nullptr || r.right*rate->asked > rate->right*r.asked) {
                    best = t;
                    rate = &r;
                }
            }
            if (rate == nullptr) {
                return;
            }
            chance *= rate->right/rate->asked;
            if (chance < short_min) {
                if (result.empty()) {
                    s.watch     = rate;
                    s.watch_tok = best;
                    s.watch_at  = (size_t) n + 1;
                }
                return;
            }
            result.push_back(best);
            s.asked.push_back(rate);
        }
    }

    int32_t copy(common_speculative_draft_params & dp, int32_t n_max) override {
        auto & s = sinfos[0];
        auto & result = *dp.result;

        sync(s, *dp.prompt, false);
        s.last_src = -1;
        if (n_max <= 0 || dp.id_last < 0) {
            return 0;
        }
        const size_t n_pre = result.size();
        int32_t len = 0;
        int64_t src = draft_match(s, dp, n_max, len);
        if (src >= 0 && len < copy_need) {
            result.resize(n_pre);
            src = -1;
        }
        if (src < 0 && reanchor && copy_need <= 4 * params.n_match) {
            src = draft_reanchor(s, dp, n_max, COPY_RE_K);
        }
        const int32_t n = (int32_t) (result.size() - n_pre);
        if (src < 0 || n < std::min(COPY_MIN, n_max)) {
            result.resize(n_pre);
            return 0;
        }
        s.last_src  = src;
        s.last_n    = n;
        s.last_base = (int64_t) s.h.size();
        copy_pre    = (int32_t) n_pre;
        return n;
    }

    void copy_checked(int32_t n_accepted) override {
        auto & s = sinfos[0];
        if (s.last_src < 0) {
            return;
        }
        if (n_accepted >= copy_pre) {  // else the draft was wrong before the copy: nothing learned, an earlier anchor stays
            const int32_t n = n_accepted - copy_pre;
            copy_need = n >= std::min(COPY_MIN, s.last_n) ? params.n_match : std::min(2 * copy_need, 128);
            if (n < s.last_n && s.last_src + n < s.n_prompt) {
                s.ptr    = s.last_src + n;
                s.rej_at = s.last_base + 1 + n_accepted;
            } else {
                s.ptr = -1;
            }
        }
        s.last_src = -1;
    }

    // appends the continuation of the longest match (its length: len) of the last n_match tokens, those that the result already holds
    // included; returns its source position, -1 = none
    int64_t draft_match(seq_info & s, common_speculative_draft_params & dp, int32_t n_max, int32_t & len) {
        auto & result = *dp.result;

        const int32_t m     = params.n_match;
        const int64_t n     = (int64_t) s.h.size();
        const size_t  n_pre = result.size();
        const int64_t end   = n + 1 + (int64_t) n_pre;
        if (end < m) {
            return -1;
        }

        // the sequence as the target will see it: committed tokens, the sampled token, then the draft so far
        auto tok = [&](int64_t i) -> llama_token {
            return i < n ? s.h[i] : (i == n ? dp.id_last : result[i - n - 1]);
        };

        llama_tokens q(m);
        for (int32_t j = 0; j < m; ++j) {
            q[j] = tok(end - m + j);
            if (q[j] < 0) {
                return -1;
            }
        }

        auto it = s.head.find(hash(q.data(), m));
        if (it == s.head.end()) {
            return -1;
        }

        int64_t best_e = -1;
        int32_t best_l = 0;
        int32_t n_cand = 0;
        ties.clear(); // the other candidates as long as the best one
        for (uint32_t e = it->second; e != 0 && n_cand < MAX_CAND; e = s.prev[e], ++n_cand) {
            if ((int64_t) e > n) {
                continue;
            }
            bool same = true;
            for (int32_t j = 0; j < m && same; ++j) {
                same = s.h[e - m + j] == q[j];
            }
            if (!same) {
                continue; // hash collision
            }
            int32_t l = m;
            while (l < MAX_MATCH && (int64_t) e - l - 1 >= 0 && s.h[e - l - 1] == tok(end - 1 - l)) {
                ++l;
            }
            if (l > best_l) {
                best_l = l;
                best_e = e;
                ties.clear();
            } else if (l == best_l) {
                ties.push_back(e);
            }
        }
        if (best_e < 0) {
            return -1;
        }
        len = best_l;

        for (int32_t i = 0; i < n_max; ++i) {
            const llama_token t = tok(best_e + i);
            if (t < 0) {
                break;
            }
            result.push_back(t);
        }

        // D169 v2.4: equally long matches that continue differently (a numbered list, table rows, code with indices)
        // make the history ambiguous from their first difference on. The draft stops there: past it, next to MTP,
        // a 64-row verify bought the few tokens before it (Qwen4, ten numbered lines: 152 t/s, MTP alone 196).
        // A candidate's continuation that runs into the draft reads the draft itself, as the target would
        size_t n_keep = result.size() - n_pre;
        for (const int64_t e : ties) {
            size_t i = 0;
            while (i < n_keep && tok(e + (int64_t) i) == result[n_pre + i]) {
                ++i;
            }
            n_keep = i;
        }
        result.resize(n_pre + n_keep);
        return best_e;
    }

    // v2.3: the last k tokens (those of the result included) found again within RE_WIN input tokens after the rejected one; appends
    // what follows them and returns its source position, -1 = none
    int64_t draft_reanchor(seq_info & s, common_speculative_draft_params & dp, int32_t n_max, int32_t k) {
        auto & result = *dp.result;

        const int64_t n     = (int64_t) s.h.size();
        const size_t  n_pre = result.size();
        const int64_t e     = n + 1 + (int64_t) n_pre;
        if (s.ptr < 0 || e - s.rej_at > RE_GIVE || e < k) {
            return -1;
        }
        llama_token tail[COPY_RE_K];
        static_assert(RE_K <= COPY_RE_K);
        for (int32_t j = 0; j < k; ++j) {
            const int64_t i = e - k + j;
            tail[j] = i < n ? s.h[i] : i == n ? dp.id_last : result[i - n - 1];
            if (tail[j] < 0) {
                return -1;
            }
        }
        const int64_t hi = std::min<int64_t>(s.ptr + RE_WIN, std::min<int64_t>(s.n_prompt, n));
        for (int64_t q = s.ptr + k; q <= hi; ++q) {
            bool same = true;
            for (int32_t j = 0; j < k && same; ++j) {
                same = s.h[q - k + j] == tail[j];
            }
            if (!same) {
                continue;
            }
            const int64_t end = std::min<int64_t>(q + n_max, n);
            for (int64_t i = q; i < end && s.h[i] >= 0; ++i) {
                result.push_back(s.h[i]);
            }
            return result.size() == n_pre ? -1 : q;
        }
        return -1;
    }

    std::vector<int64_t> ties;

    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    // v2.3: a draft rejected at a token copied from the input starts re-anchoring at that token
    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || (size_t) seq_id >= sinfos.size()) {
            return;
        }
        auto & s = sinfos[seq_id];
        for (size_t i = 0; i < s.asked.size() && i <= n_accepted; ++i) { // what stands behind a wrong token was not judged
            short_judge(*s.asked[i], i < n_accepted);
        }
        s.asked.clear();
        if (s.last_src < 0) {
            return;
        }
        if ((int32_t) n_accepted < s.last_n && s.last_src + n_accepted < s.n_prompt) {
            s.ptr    = s.last_src + n_accepted;
            s.rej_at = s.last_base + 1 + n_accepted;
            ++n_re_arm;
        } else {
            s.ptr = -1;
        }
        s.last_src = -1;
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                SPC_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                SPC_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    // D169: length of the last draft of a given seq_id before the dp.n_max cap
    std::vector<int32_t> n_raw_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_NGRAM_V2:      return "ngram-v2";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        if (name == "ngram-mtp" || name == "ngram_mtp") {
            types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
            types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
            continue;
        }

        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_V2:
                n_max = std::max(n_max, std::max(0, spec->ngram_v2.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return std::max(n_max, common_speculative_kv_groups_n(spec));
}

int32_t common_speculative_kv_groups_n(const common_params_speculative * spec) {
    static const int32_t n = [] {
        const char * env = std::getenv("LLAMA_SPEC_KV_GROUPS");
        return env ? std::max(0, std::min(255, std::atoi(env))) : 0;
    }();
    const bool mtp = std::find(spec->types.begin(), spec->types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != spec->types.end();
    return mtp ? n : 0;
}

int32_t common_speculative_draft_n_exact(const common_speculative * spec) {
    int32_t n = 0;
    for (const auto & impl : spec->impls) {
        n = std::max(n, impl->draft_n_exact());
    }
    return n;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    if (has_draft) {
        result.devices               = params_spec.devices;
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;

    // D165 M2: MTP drafts from the target model, so with an f8_e4m3 target KV its draft KV is f8_e4m3 too
    // unless -ctkd/-ctvd are given. 2x RX 9070 XT, 98K: same greedy text (synthetic L1/L3 and Russian,
    // code, English chat) and acceptance within one token on Qwen4 Q4 and Qwen3.8; decode neutral to +1.6%;
    // 118 MiB (Qwen4) or 192 MiB (Qwen3.8) less on the draft device.
    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    if (!has_draft && spec_mtp &&
            params.cache_type_k == GGML_TYPE_F8_E4M3 && params.cache_type_v == GGML_TYPE_F8_E4M3) {
        if (!params_spec.cache_type_k_set) {
            result.cache_type_k = GGML_TYPE_F8_E4M3;
        }
        if (!params_spec.cache_type_v_set) {
            result.cache_type_v = GGML_TYPE_F8_E4M3;
        }
    }

    return result;
}

#if defined(GGML_USE_HIP)
// R184: the empty run at start only covers the target graph. The experts of the MTP block stayed unread in the model
// file and the expert arena was laid out again in the first request: 155 ms for one draft, -18% over its 500 tokens.
static void common_mtp_warmup(llama_context * ctx) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_token token = llama_vocab_bos(vocab);
    if (token == LLAMA_TOKEN_NULL) {
        token = std::max<llama_token>(0, llama_vocab_eos(vocab));
    }

    const int64_t t0 = ggml_time_us();

    // llama_batch_init allocates only one of token/embd; MTP needs both
    llama_batch batch = llama_batch_init(1, llama_model_n_embd_out(model), 1);
    std::fill_n(batch.embd, llama_model_n_embd_out(model), 0.0f);
    batch.token        = &token;
    batch.n_tokens     = 1;
    batch.pos[0]       = 0;
    batch.n_seq_id[0]  = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0]    = 1;

    llama_set_warmup(ctx, true);
    const int rc = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_perf_context_reset(ctx);
    llama_set_warmup(ctx, false);

    batch.token = nullptr;
    llama_batch_free(batch);

    if (rc != 0) {
        LOG_WRN("%s: the empty run of the MTP context failed, rc=%d\n", __func__, rc);
        return;
    }
    LOG_INF("%s: MTP context warmed up in %.0f ms\n", __func__, (ggml_time_us() - t0) / 1000.0);
}
#endif

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    GGML_ASSERT(has_draft || spec_mtp);

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;

        // The MTP context only consumes the recent process window during normal
        // prefill; sparse history blocks are safe to split into micro-batches.
        // Reusing a large target ubatch here makes the draft scheduler reserve a
        // second, large PP buffer only when the first sparse block is reached,
        // which can turn an otherwise valid long-context HIP run into a late OOM.
        uint32_t mtp_ctx_ubatch = cparams.n_ubatch;
    #if defined(GGML_USE_HIP)
        mtp_ctx_ubatch = std::min<uint32_t>(mtp_ctx_ubatch, 256);
    #endif
        if (const char * env = std::getenv("LLAMA_MTP_CTX_UBATCH")) {
            mtp_ctx_ubatch = std::max<uint32_t>(1, (uint32_t) std::max(1, std::atoi(env)));
        }
        cparams.n_ubatch = std::min<uint32_t>(cparams.n_batch, mtp_ctx_ubatch);
        LOG_INF("%s: MTP draft context n_ubatch=%u (target n_ubatch=%d, override with LLAMA_MTP_CTX_UBATCH)\n",
            __func__, cparams.n_ubatch, params.n_ubatch);

        // R207: qwen4exp drafts from the tail of every prompt and from what was written, never from a whole prompt, so its
        // context need not grow with the target's: at 475K that one held 603 MiB of KV and ~400 MiB of buffers for a few
        // thousand tokens. When it is full its older half goes (llama_context_seq_make_room).
        // LLAMA_MTP_CTX=N sets another size, 0 the size of the target
        uint32_t mtp_ctx = 0;
    #if defined(GGML_USE_HIP)
        // R210: so does nemochonk, whose draft context took 1.8 GiB at 475K
        if (common_speculative_model_arch_is(model_tgt, "qwen4exp") || common_speculative_model_arch_is(model_tgt, "nemochonk")) {
            mtp_ctx = COMMON_MTP_CTX_DEFAULT;
        }
    #endif
        if (const char * env = std::getenv("LLAMA_MTP_CTX")) {
            mtp_ctx = (uint32_t) std::max(0, std::atoi(env));
        }
        const uint32_t n_ctx_tgt = llama_n_ctx(ctx_tgt);
        if (mtp_ctx > 0 && cparams.n_seq_max == 1 && common_speculative_prefill_tail_rows(ctx_tgt).sparse_stride == 0) {
            mtp_ctx = std::max(mtp_ctx, 4096u);
            if (mtp_ctx < n_ctx_tgt) {
                cparams.n_ctx = mtp_ctx;
                LOG_INF("%s: MTP draft context n_ctx=%u (target n_ctx=%u, override with LLAMA_MTP_CTX)\n", __func__, mtp_ctx, n_ctx_tgt);
            }
        }
    }
    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.n_rs_seq_replay = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_DBG("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_DBG("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }

#if defined(GGML_USE_HIP)
    if (spec_mtp && params.warmup) {
        common_mtp_warmup(pimpl->context.get());
    }
#endif
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;



        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));
        bool has_ngram_v2      = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_V2));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 10);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_v2) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_V2, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_V2: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_v2>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // R218
    {
        common_speculative_impl_ngram_v2  * v2  = nullptr;
        common_speculative_impl_draft_mtp * mtp = nullptr;
        for (auto & impl : impls) {
            if (impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_V2) {
                v2 = static_cast<common_speculative_impl_ngram_v2 *>(impl.get());
            } else if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
                mtp = static_cast<common_speculative_impl_draft_mtp *>(impl.get());
            }
        }
        if (v2 != nullptr && mtp != nullptr && mtp->groups_n > 0) {
            mtp->copies   = v2;
            v2->copy_from = mtp->groups_min;
        }
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .n_raw_last = */ std::vector<int32_t>(n_seq, 0)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_process_us, !impl->gen_perf);
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_set_process_enabled(common_speculative * spec, bool enabled, int32_t n_tokens_next) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_process_enabled(enabled, n_tokens_next);
    }
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_nextn(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_nextn()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                spec->n_raw_last[seq_id] = (int32_t) result.size();

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

bool common_speculative_ahead(const common_speculative * spec) {
    return spec != nullptr && std::any_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) { return impl->ahead(); });
}

void common_speculative_stop(common_speculative * spec) {
    if (spec != nullptr) {
        for (auto & impl : spec->impls) {
            impl->stop();
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted, llama_token id_next) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);
    for (auto & i : spec->impls) {
        i->id_next = id_next;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

std::string common_speculative_last_draft_type(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || !spec->impl_last[seq_id]) {
        return "none";
    }
    return common_speculative_type_to_str(spec->impl_last[seq_id]->type);
}

int32_t common_speculative_last_draft_n_raw(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->n_raw_last.size()) {
        return 0;
    }
    return spec->n_raw_last[seq_id];
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_process_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,p,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
