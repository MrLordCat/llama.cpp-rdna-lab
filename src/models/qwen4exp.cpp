#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-tp.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <future>

// D147: bad metadata must be catchable: GGML_ASSERT aborts the whole process (upstream qwen4exp_require_nonzero)
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    // D147: the fork keeps the nextn/MTP block inside n_layer (qwen35 convention), so
    // n_layer_all == n_layer and the trunk is n_layer - nextn_predict_layers
    hparams.n_layer_all = hparams.n_layer;

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    if (hparams.nextn_predict_layers >= hparams.n_layer) {
        throw std::runtime_error(format("qwen4exp: nextn_predict_layers (%u) must be < block_count (%u)",
                                        hparams.nextn_predict_layers, hparams.n_layer));
    }
    const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;

    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);


    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix; every reference implementation rejects hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    std::fill(hparams.dsv4_compress_ratios.begin(), hparams.dsv4_compress_ratios.end(), 0);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // D147 (upstream #30613): QSA pools the indexer keys of blocks of compress_ratio cells, one
    // block size for the whole model. Without a ratio every attention layer is dense.
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u",
                                            hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    std::fill(hparams.is_ple_impl.begin(), hparams.is_ple_impl.end(), 0);
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        for (uint32_t il : ple_layers) {
            GGML_ASSERT(il < hparams.n_layer_all);
            hparams.is_ple_impl[il] = 1;
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: absent in files converted before multimodal batches
        // were exercised, in which case the PLE hash falls back to EOS
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        GGML_ASSERT(hparams.ple_ngram_size >= 2 && hparams.ple_ngram_size <= LLAMA_MAX_PLE_NGRAM);
        GGML_ASSERT(hparams.ple_n_heads > 0 && hparams.ple_n_heads <= LLAMA_MAX_PLE_HEADS);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_head_vocab_sizes);
    }

    // linear attention everywhere except every full_attention_interval-th layer
    // D147: prefer the explicit attention.recurrent_layers array (bool per block, incl. the
    // MTP block) the converter writes; fall back to the interval for older files.
    // The MTP block is always dense attention.
    {
        std::array<uint32_t, LLAMA_MAX_LAYERS> recr = {};
        if (ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, recr, hparams.n_layer_all, false)) {
            for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                hparams.recurrent_layer_arr[i] = (i < n_main) && recr[i] != 0;
            }
        } else {
            uint32_t full_attn_interval = 4;
            ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
            qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
            for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                hparams.recurrent_layer_arr[i] = (i < n_main) && ((i + 1) % full_attn_interval != 0);
            }
        }
    }

    // the PLE conv history is a slice of the recurrent row, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (n_main) {
        case 40: type = LLM_TYPE_35B_A3B; break; // D147: Qwen4-35B-A3B (upstream #33626)
        case 48: type = LLM_TYPE_A3B;     break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    llama_output_halves_split(ml, devices, params, hparams.n_layer);
    load_loop_hparams(ml);
}

// Looped-Qwen4 v2.2 (PR #3, after internet-projects/looped-qwen4): loop.count passes over the core [loop.start, loop.end). A loop file
// next to the model holds its settings in loop.info = [start, end, advised passes, LoopCD omega for 2, 3, ... 8 passes]; the keys of
// the model file and --loop-cd / --override-kv win
void llama_model_qwen4exp::load_loop_hparams(llama_model_loader & ml) {
    n_phys      = (int) (hparams.n_layer - hparams.nextn_predict_layers);
    loop_passes = 1;
    uint32_t n_advised = 0;
    float loop_info[3 + 7] = { 0.0f };
    bool  has_info = false;
    if (const auto * w = ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())) {
        const int64_t n = ggml_nelements(w->tensor);
        if (w->tensor->type != GGML_TYPE_F32 || n < 4 || n > 10) {
            throw std::runtime_error("qwen4exp loop: loop.info.weight must hold 4 to 10 F32 values");
        }
        ml.files.at(w->idx)->seek(w->offs, SEEK_SET);
        ml.files.at(w->idx)->read_raw(loop_info, n*sizeof(float));
        loop_start  = (uint32_t) loop_info[0];
        loop_end    = (uint32_t) loop_info[1];
        n_advised   = (uint32_t) loop_info[2];
        has_info    = n == 10;
    }
    // Only --loop N (an override of the key) turns the loop on, never a file alone: it costs speed and helps some kinds of work only
    if (ml.kv_overrides.count(ml.llm_kv(LLM_KV_LOOP_COUNT)) > 0) {
        ml.get_key(LLM_KV_LOOP_COUNT, loop_passes, false);
    } else if (n_advised > 1) {
        LLAMA_LOG_INFO("%s: the loop tensors stay unused, --loop %u turns them on\n", __func__, n_advised);
    }
    ml.get_key(LLM_KV_LOOP_START,    loop_start,    false);
    ml.get_key(LLM_KV_LOOP_END,      loop_end,      false);
    if (has_info && loop_passes >= 2 && loop_passes <= 8) {
        loop_cd_omega = loop_info[3 + loop_passes - 2];
    }
    ml.get_key(LLM_KV_LOOP_CD_OMEGA, loop_cd_omega, false);
    if (loop_passes <= 1) {
        loop_passes = 1;
        return;
    }
    if (ml.get_weight(tn(LLM_TENSOR_LOOP_ENTRY_A, "weight", (int) loop_passes).str().c_str()) == nullptr) {
        throw std::runtime_error(format("qwen4exp loop: the file has no loop tensors for %u passes", loop_passes));
    }
    if (loop_start == 0 || loop_start >= loop_end || loop_end > (uint32_t) n_phys) {
        throw std::runtime_error(format("qwen4exp loop: invalid core [%u, %u) for %d layers", loop_start, loop_end, n_phys));
    }
    const uint32_t width   = loop_end - loop_start;
    const uint32_t n_main  = (uint32_t) n_phys + (loop_passes - 1)*width;
    const uint32_t n_total = n_main + hparams.nextn_predict_layers;
    if (n_total > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen4exp loop: %u layers exceed the maximum of %d", n_total, LLAMA_MAX_LAYERS));
    }
    LLAMA_LOG_INFO("%s: %u passes over blocks [%u, %u), LoopCD omega %.3f: %u layers with caches of their own instead of %d\n",
            __func__, loop_passes, loop_start, loop_end, loop_cd_omega, n_main, n_phys);

    hparams_file    = hparams;
    hparams.n_block = hparams.n_layer;
    for (uint32_t il = 0; il < n_total; ++il) {
        const uint32_t ib = il < (uint32_t) n_phys ? il : il < n_main ? loop_start + (il - n_phys) % width : n_phys + (il - n_main);
        const llama_hparams & f = hparams_file;
        hparams.block_of[il]             = ib;
        hparams.n_head_arr[il]           = f.n_head_arr[ib];
        hparams.n_head_kv_arr[il]        = f.n_head_kv_arr[ib];
        hparams.n_ff_arr[il]             = f.n_ff_arr[ib];
        hparams.n_ff_exp_arr[il]         = f.n_ff_exp_arr[ib];
        hparams.recurrent_layer_arr[il]  = f.recurrent_layer_arr[ib];
        hparams.is_ple_impl[il]          = f.is_ple_impl[ib];
        hparams.dsv4_compress_ratios[il] = f.dsv4_compress_ratios[ib];
        hparams.swa_layers[il]           = f.swa_layers[ib];
        hparams.swiglu_clamp_exp[il]     = f.swiglu_clamp_exp[ib];
        hparams.swiglu_clamp_shexp[il]   = f.swiglu_clamp_shexp[ib];
    }
    hparams.n_layer     = n_total;
    hparams.n_layer_all = n_total;
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    if (loop_passes > 1) {
        const llama_hparams looped = hparams;
        hparams = hparams_file;
        load_file_tensors(ml);
        hparams = looped;
    } else {
        load_file_tensors(ml);
    }
    load_loop_tensors(ml);
}

void llama_model_qwen4exp::load_loop_tensors(llama_model_loader & ml) {
    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    auto file_ne = [&](const std::string & name, int dim) -> int64_t {
        const auto * w = ml.get_weight(name.c_str());
        return w ? w->tensor->ne[dim] : 0;
    };
    if (ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())) {
        create_tensor(tn(LLM_TENSOR_LOOP_INFO, "weight"),
                { ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())->tensor->ne[0] },
                TENSOR_NOT_REQUIRED | TENSOR_SKIP);
    }
    // a file can hold the tensors of several pass counts, only those of the selected one are used
    for (int T = 2; T <= 8; ++T) {
        const std::string name_a = tn(LLM_TENSOR_LOOP_ENTRY_A, "weight", T).str();
        if (!ml.get_weight(name_a.c_str())) {
            continue;
        }
        const bool use   = (uint32_t) T == loop_passes;
        const int  flags = use ? 0 : (TENSOR_NOT_REQUIRED | TENSOR_SKIP);
        const int64_t rank = file_ne(name_a, 1);
        auto * norm_s = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_S, "weight", T), { n_embd, hc }, flags);
        auto * norm_a = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_A, "weight", T), { n_embd, hc }, flags);
        auto * ent_a  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_A,      "weight", T), { 2*hc_dim, rank }, flags);
        auto * ent_b  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_B,      "weight", T), { rank, hc_dim }, flags);
        auto * gs     = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GS,     "weight", T), { n_embd, hc, T - 1 }, flags);
        auto * gm     = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GM,     "weight", T), { n_embd, hc, T - 1 }, flags);
        std::vector<loop_mixer> mixers;
        for (int il = 0; il < n_phys; ++il) {
            const std::string name_m = tn(LLM_TENSOR_LOOP_MIX_A, "weight", il, T).str();
            if (!ml.get_weight(name_m.c_str())) {
                continue;
            }
            if (use && (il < (int) loop_start || il >= (int) loop_end)) {
                throw std::runtime_error(format("qwen4exp loop: mixer at layer %d is outside the core", il));
            }
            const int64_t mrank = file_ne(name_m, 1);
            loop_mixer mx;
            mx.il    = il;
            mx.norm  = create_tensor(tn(LLM_TENSOR_LOOP_MIX_NORM,  "weight", il, T), { n_embd, hc }, flags);
            mx.mix_a = create_tensor(tn(LLM_TENSOR_LOOP_MIX_A,     "weight", il, T), { hc_dim, mrank }, flags);
            mx.mix_b = create_tensor(tn(LLM_TENSOR_LOOP_MIX_B,     "weight", il, T), { mrank, hc_dim }, flags);
            mx.gamma = create_tensor(tn(LLM_TENSOR_LOOP_MIX_GAMMA, "weight", il, T), { n_embd, hc, T - 1 }, flags);
            mx.opd   = create_tensor(tn(LLM_TENSOR_LOOP_MIX_OPD,   "weight", il, T), { n_embd, hc, T - 1 }, flags);
            mixers.push_back(mx);
        }
        if (use) {
            loop_norm_s  = norm_s;
            loop_norm_a  = norm_a;
            loop_entry_a = ent_a;
            loop_entry_b = ent_b;
            loop_gs      = gs;
            loop_gm      = gm;
            loop_mixers  = std::move(mixers);
        }
    }
}

void llama_model_qwen4exp::load_file_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, 0);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, 0);

    output_first = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", 0), { n_embd, n_vocab/2 }, TENSOR_NOT_REQUIRED);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, output_first ? n_vocab/2 : n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target; n_rows is padded, so read it back
    if (hparams.ple_n_heads > 0) {
        // D147: the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows_min = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (hparams.ple_head_vocab_sizes[h] == 0 ||
                hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h] > (uint64_t) INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            ple_rows_min = std::max(ple_rows_min, (int64_t) (hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]));
        }

        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const auto * ple_w = ml.get_weight(ple_name.c_str());
        if (ple_w == nullptr) {
            throw std::runtime_error("qwen4exp is missing the PLE n-gram table " + ple_name);
        }
        const int64_t ple_rows = ple_w->tensor->ne[1];
        if (ple_rows < ple_rows_min) {
            throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                            ple_name.c_str(), ple_rows, ple_rows_min));
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, 0);
    }

    // D147: the trunk is n_layer - nextn_predict_layers; the MTP block (nextn) is loaded only
    // with load_mtp, as qwen35 does, and skipped (reported as unused) otherwise
    const int n_main = n_layer - (int) hparams.nextn_predict_layers;

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        // D147 (upstream #31028): matmuls that read the same input come as one merged
        // [a | b] weight from the converter; fall back to the separate ones for older files
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        const int64_t n_ff_exp   = hparams.n_ff_exp   ? hparams.n_ff_exp   : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        // D147 (upstream #33626): dense SwiGLU FFN when the file has no experts
        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_main; ++il) {
        load_block(il, 0);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_main; il < n_layer; ++il) {
        const int mtp_flags = ml.load_mtp ? 0 : TENSOR_SKIP;

        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);

        // D148: the draft looks up its token embedding every step. tok_embd sits on the input device,
        // the MTP block on the last one, so every draft/catch-up graph got an extra split and a
        // cross-device copy (~0.2 ms each). A duplicate on the output device (where the MTP block and
        // the LM head live) keeps the draft on one device. Opt-in (LLAMA_QWEN4EXP_MTP_EMBD_COPY=1): the
        // duplicate costs the output card ~0.5 GB more VRAM, which on 16 GB cards pushed ROCm into WDDM
        // paging (MTP decode 90 -> 23 t/s) and made Vulkan L1 unstable (81-103 t/s).
        if (ml.load_mtp) {
            nextn.embed_tokens = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS, "weight", il), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
            const char * env_copy = std::getenv("LLAMA_QWEN4EXP_MTP_EMBD_COPY");
            const bool   do_copy  = env_copy != nullptr && std::strcmp(env_copy, "0") != 0;
            if (nextn.embed_tokens == nullptr && do_copy) {
                nextn.embed_tokens = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    // D148: the graph constructor builds the MTP draft head for LLM_GRAPH_TYPE_DECODER_MTP
    return std::make_unique<graph>(*this, params);
}

// D148: per-token recurrent snapshots for the MTP rollback (as qwen35): a verify ubatch of
// 2..1+n_rs_seq tokens per sequence writes the state after its token t to snapshot plane
// n_seq_tokens - t (plane 0 is the final state), and a partial seq_rm reads a plane back
static bool qwen4exp_keep_rs_snapshots(const llama_cparams & cparams, int64_t n_seq_tokens) {
    return cparams.n_rs_seq > 0 && n_seq_tokens > 1 && (uint32_t) n_seq_tokens <= 1 + cparams.n_rs_seq;
}

// Hyper-connections replace every layer norm: the state between blocks is `hc`
// parallel residual streams [n_embd, hc, T]; each block reads one mixed [n_embd, T]
// view and writes back through per-stream injection weights.
// Not shared with deepseek4.cpp: DSV4 mixes full-rank + Sinkhorn, this is a
// low-rank down/silu/up gate with a plain mean collapse.

// D165 G1: apply the 1/hc scale per branch (lo in build_hc_mix, inject in build_hc_combine) so the backends
// can fuse it; LLAMA_QWEN4_HC_SPLIT_SCALE=0 restores the D147 form (one scale on the combined rows).
static bool qwen4exp_hc_split_scale() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_QWEN4_HC_SPLIT_SCALE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

// R172 4j: the PLE gather (a CPU GET_ROWS while the table stays in host RAM) enters the graph right after the
// token embeddings instead of at its first consumer. Otherwise the scheduler cuts the first GPU's share of the
// graph in two around that CPU split. On CUDA/ROCm the second graph pays its own submission: +1.1% decode on two
// RX 9070 XT. On Vulkan a split is cheap and the old order lets the gather overlap layer 0: -1% there. So the
// default follows the device of layer 0; LLAMA_QWEN4_PLE_FIRST=0/1 forces the order.
static bool qwen4exp_ple_first(const llama_model & model) {
    static const int forced = [] {
        const char * v = getenv("LLAMA_QWEN4_PLE_FIRST");
        return v == nullptr ? -1 : (atoi(v) != 0 ? 1 : 0);
    }();
    if (forced >= 0) {
        return forced != 0;
    }
    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const char * name = reg != nullptr ? ggml_backend_reg_name(reg) : "";
    return strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0;
}

// D170: a batched matmul of a BF16 weight rounds the f32 activations to bf16 (Vulkan, CPU): 1.3e-3 on the PLE value
// of layer 1, while the one-row mat-vec keeps them f32. The BF16 weights (PLE key/value of layer 1, the indexer q/k)
// are cast to f16 before a matmul of more than 8 rows: Qwen4 Q4 prefill KLD against an all-f32 path 0.0115 -> 0.0091
// at the same prefill speed. LLAMA_QWEN4_BF16_CAST=0 turns it off, =f32 casts to f32 instead.
static ggml_tensor * qwen4exp_bf16_w(ggml_context * ctx, ggml_tensor * w, int64_t n_rows) {
    static const int mode = [] {
        const char * e = getenv("LLAMA_QWEN4_BF16_CAST");
        return e == nullptr ? 1 : strcmp(e, "f32") == 0 ? 2 : strcmp(e, "f16") == 0 ? 1 : 0;
    }();
    if (mode == 0 || w->type != GGML_TYPE_BF16 || n_rows <= 8) {
        return w;
    }
    ggml_tensor * w32 = ggml_cast(ctx, w, GGML_TYPE_F32);
    return mode == 2 ? w32 : ggml_cast(ctx, w32, GGML_TYPE_F16);
}

// The mix output is [n_embd, T]; `inject` receives the [hc, T] scatter weights (scaled by 1/hc only with
// LLAMA_QWEN4_HC_SPLIT_SCALE=0; otherwise build_hc_combine scales them).
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: rms_norm reduces over one residual stream, then the [hc_dim]
    // gamma scales all streams. Gammas were folded to (1 + w) by the converter.
    // D147: gamma loads as [n_embd, hc], so the MUL directly follows the RMS_NORM (fusable)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    if (w_down_inject) {
        // D147 (upstream #31028): one matmul for both: the hc_down rows, then the hc_inject rows;
        // both use 1/hc, so scale the combined rows before the split
        // D165 G1: the 1/hc scale is applied per branch (elementwise the same values): to lo here, and to
        // inject in build_hc_combine right before its sigmoid, so the backends can fuse SCALE -> SILU and
        // SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST (a scale shared by both views fuses with neither)
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        if (!qwen4exp_hc_split_scale()) {
            lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        }
        // D147: contiguous copies (tiny) rather than strided views, so backends whose unary
        // kernels predate non-contiguous rows still take them
        // D147: single-token views are contiguous already; copy only the strided (multi-token) case
        lo = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        // D147: key on the ubatch, not the view: the last prefill layer narrows to the output
        // rows, and a topology change there costs a graph re-allocation per ubatch
        if (ubatch.n_tokens > 1 || !ggml_is_contiguous(lo)) {
            lo = ggml_cont(ctx0, lo);
        }
        if (qwen4exp_hc_split_scale()) {
            lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);
        }
        if (inject) {
            *inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
            if (ubatch.n_tokens > 1 || !ggml_is_contiguous(*inject)) {
                *inject = ggml_cont(ctx0, *inject);
            }
            cb(*inject, "hc_inject", il);
        }
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc && il >= 0) {
        // D147 (upstream #28901): sigmoid gate and mean over the streams in one op; llama_context
        // turns this off when a layer's device lacks GGML_OP_DSV4_HC_PRE
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && inject) {
        // D165 G1: unscaled; build_hc_combine applies the 1/hc
        *inject = build_lora_mm(w_inject, xn);
        if (!qwen4exp_hc_split_scale()) {
            *inject = ggml_scale(ctx0, *inject, 1.0f / (float) hc);
        }
        cb(*inject, "hc_inject", il);
    }

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so an untrained injection matrix
    // reproduces the plain residual add. D165 G1: inject comes unscaled from build_hc_mix, the 1/hc is
    // applied here so the scale -> sigmoid -> scale -> hc_post chain stays adjacent (fusable)
    ggml_tensor * w = ggml_sigmoid(ctx0, qwen4exp_hc_split_scale() ? ggml_scale(ctx0, inject, 1.0f / (float) hc) : inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc && il >= 0) {
        // D147 (upstream #28901): identity comb, every stream adds the same block output scaled by its weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        build_graph_mtp();
        return;
    }

    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    // present only when the GGUF carries indexer tensors, so a model without them still
    // builds a dense graph. The indexer cache takes the attention cache's slot layout,
    // so the two agree cell for cell by construction.
    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is total; the
    // indexer cache inside it is absent when the GGUF carries no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // D147: the QSA layers share one set of k-pool inputs (upstream #30613). The CUDA
    // lightning indexer takes 32 or 64 heads, QSA has 4, so it scores with plain ops there.
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    // D147: the MTP/nextn block(s) sit at the end of n_layer and are not part of the trunk pass
    const int n_main = n_layer - (int) hparams.nextn_predict_layers;

    // D147: rows that produce no output can be dropped before the last layer's per-token work
    // unless the caller wants the nextn hidden state for every row
    const bool crop_early = inp_out_ids != nullptr && !cparams.embeddings_nextn;

    // DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams (upstream #30927)
    auto hc_stream_mean = [&](ggml_tensor * x) {
        ggml_tensor * acc = ggml_view_2d(ctx0, x, n_embd, x->ne[2], x->nb[2], 0);
        for (int64_t s = 1; s < hc; ++s) {
            acc = ggml_add(ctx0, acc, ggml_view_2d(ctx0, x, n_embd, x->ne[2], x->nb[2], s*x->nb[1]));
        }
        return ggml_scale(ctx0, acc, 1.0f / (float) hc);
    };

    // D147 (as upstream): one host hash, one CPU gather and one upload per graph for all PLE layers
    ggml_tensor * ple_emb = nullptr;
    for (int il = 0; il < n_main; ++il) {
        if (hparams.is_ple(il)) {
            ple_emb = build_inp_ple();
            break;
        }
    }
    if (ple_emb != nullptr && qwen4exp_ple_first(model)) {
        ggml_build_forward_expand(gf, inpL);
        ggml_build_forward_expand(gf, ple_emb);
    }

    // the passes over the core lie behind the trunk: the last layer to run is that of the file
    const auto & qm      = static_cast<const llama_model_qwen4exp &>(model);
    const int    il_last = qm.loop_passes > 1 ? qm.n_phys - 1 : n_main - 1;

    auto run_layer = [&](int il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        }

        if (il == il_last && crop_early) {
            // everything below is per token
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // the [n_embd] control vector broadcasts over all hc streams; "l_last" is the name imatrix looks for
        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    };

    if (qm.loop_passes <= 1) {
        for (int il = 0; il < n_main; ++il) {
            run_layer(il);
        }
    } else {
        // prelude, pass 0 over the core in the layers of the file, the further passes in layers of their own, coda
        const int start  = (int) qm.loop_start;
        const int end    = (int) qm.loop_end;
        const int width  = end - start;
        const int n_phys = qm.n_phys;
        auto loop_norm = [&](ggml_tensor * x, ggml_tensor * w1) {
            return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-6f), w1);
        };
        auto loop_rms = [&](ggml_tensor * x) {
            return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, x)), 1.0f, 1e-6f));
        };
        auto rms_match = [&](ggml_tensor * src, ggml_tensor * ref) {
            return ggml_mul(ctx0, src, ggml_div(ctx0, loop_rms(ref), loop_rms(src)));
        };
        auto pass_gate = [&](ggml_tensor * g, int pp) {
            return ggml_view_2d(ctx0, g, g->ne[0], g->ne[1], g->nb[1], (size_t) (pp - 1)*g->nb[2]);
        };
        auto lowrank = [&](ggml_tensor * a, ggml_tensor * b, ggml_tensor * x) {
            ggml_tensor * y = ggml_mul_mat(ctx0, b, ggml_mul_mat(ctx0, a, x));
            return ggml_reshape_3d(ctx0, y, n_embd, hc, n_tokens);
        };
        for (int il = 0; il < start; ++il) {
            run_layer(il);
        }
        ggml_tensor * anchor = res_hc;
        for (int il = start; il < end; ++il) {
            run_layer(il);
        }
        ggml_tensor * s0     = res_hc;
        ggml_tensor * s_prev = res_hc;
        ggml_tensor * na = loop_norm(anchor, qm.loop_norm_a);
        for (int pp = 1; pp < (int) qm.loop_passes; ++pp) {
            ggml_tensor * ns    = loop_norm(s_prev, qm.loop_norm_s);
            ggml_tensor * s_hat = rms_match(ns, anchor);
            ggml_tensor * cat   = ggml_concat(ctx0,
                    ggml_reshape_2d(ctx0, ns, n_embd*hc, n_tokens),
                    ggml_reshape_2d(ctx0, na, n_embd*hc, n_tokens), 0);
            ggml_tensor * delta = rms_match(lowrank(qm.loop_entry_a, qm.loop_entry_b, cat), anchor);
            ggml_tensor * x = ggml_add(ctx0, anchor,
                    ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), pass_gate(qm.loop_gs, pp)));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, delta, pass_gate(qm.loop_gm, pp)));
            cb(x, "loop_entry", pp);
            res_hc = x;
            const int base = n_phys + (pp - 1)*width;
            for (int ip = start; ip < end; ++ip) {
                for (const auto & mx : qm.loop_mixers) {
                    if (mx.il != ip) {
                        continue;
                    }
                    ggml_tensor * u = ggml_reshape_2d(ctx0, loop_norm(s_prev, mx.norm), n_embd*hc, n_tokens);
                    ggml_tensor * d = rms_match(lowrank(mx.mix_a, mx.mix_b, u), res_hc);
                    res_hc = ggml_add(ctx0,
                            ggml_mul(ctx0, res_hc, pass_gate(mx.opd, pp)),
                            ggml_mul(ctx0, d, pass_gate(mx.gamma, pp)));
                    cb(res_hc, "loop_mix", ip);
                }
                run_layer(base + (ip - start));
            }
            s_prev = res_hc;
        }
        if (qm.loop_cd_omega != 0.0f) {
            ggml_tensor * ext = ggml_add(ctx0, res_hc, ggml_scale(ctx0, ggml_sub(ctx0, res_hc, s0), qm.loop_cd_omega));
            res_hc = rms_match(ext, res_hc);
            cb(res_hc, "loop_cd", -1);
        }
        for (int il = end; il < n_phys; ++il) {
            run_layer(il);
        }
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    if (cparams.embeddings_nextn) {
        // D148: the MTP handoff reads this view, so it has to be a graph node with a backend
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    if (inp_out_ids && !crop_early) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (build_output_halves(model, cur)) {
        return;
    }

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// D165 M6 step 2: LLAMA_MTP_KV_ONLY_PROCESS (default on, 0 = the full graph for catch-up batches too);
// qwen35 reads the same variable with the same default.
static bool mtp_kv_only_process() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_MTP_KV_ONLY_PROCESS");
        if (value != nullptr && value[0] != '\0') {
            return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                   std::strcmp(value, "off") != 0 && std::strcmp(value, "no") != 0;
        }
        return true;
    }();
    return on;
}

// D148: MTP draft head (upstream graph_mtp). The fork keeps the MTP block inside n_layer, so it
// is layer n_layer - 1. Its h input is the trunk's hc-wide residual before the final mixer
// ([hc*n_embd, T], hparams.n_embd_out()), and its h_nextn output is its own residual, which the
// next draft step reads back as h. The draft memory holds this block alone: attention, indexer
// and k-pool, plus an empty recurrent part.
void llama_model_qwen4exp::graph::build_graph_mtp() {
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && "qwen4exp MTP has a single block");

    const int64_t hc       = hparams.dsv4_hc_mult;
    const int64_t n_embd_h = hparams.n_embd_out();
    GGML_ASSERT(n_embd_h == n_embd*hc && "qwen4exp MTP hidden width mismatch");

    const int il = n_layer - 1;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, sched, n_embd_h);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
    ggml_tensor * tok_embd   = ubatch.token ? ggml_get_rows(ctx0, tok_embd_w, inp->tokens) : inp->embd;
    cb(tok_embd, "mtp_tok_embd", il);
    res->t_mtp_tok_embd = tok_embd;

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_h, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    // as qwen35moe: the h rows land on the MTP block's device (the device handoff copies into it)
    const auto & dev_h = model.dev_layer(il);
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev_h) {
            ggml_backend_sched_set_tensor_backend(sched, inp->h, backend);
            break;
        }
    }

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but set_input still fills its s_copy input
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos = build_inp_pos();

    // one RMS over the whole hc*n_embd trunk residual, then split into streams (as in the reference MTP)
    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one eh_proj per hc stream: [enorm(e) ; hnorm(h)_s] -> [n_embd, hc, n_tokens]; the streams go in
    // as columns of one 2D matmul (a 3D batched one is ~5x slower on Vulkan for a 2-token verify)
    ggml_tensor * eh = ggml_concat(ctx0, e_norm, h_norm, 0);
    eh = ggml_reshape_2d(ctx0, eh, 2*n_embd, hc*n_tokens);
    ggml_tensor * res_hc = ggml_reshape_3d(ctx0, build_lora_mm(layer.nextn.eh_proj, eh), n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
            layer.hc_attn_inject, layer.hc_attn_down_inject, &inject, il);

    // D165 M6 step 2 (upstream #31750): a catch-up batch of the draft context requests no outputs and a
    // masked context reads h_nextn of the output rows only, so nothing past the cache writes is read
    if (mtp_kv_only_process() && n_outputs == 0 && cparams.embeddings_nextn_masked && !cparams.embeddings) {
        build_layer_kv_store(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        return;
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    cur = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
            layer.hc_ffn_inject, layer.hc_ffn_down_inject, &inject, il);
    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    // the next draft step reads this residual as its h; a masked context extracts the output rows only
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = ggml_get_rows(ctx0, flat, inp_out_ids);
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    // the MTP block's own final mixer is its output norm
    cur = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, il);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (build_output_halves(model, cur)) {
        return;
    }

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // D147 (upstream #31028): qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs,
                qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        // contiguous: z feeds a sigmoid and the gated norm, keep the old fused-friendly layout.
        // D147: a single-token view already is contiguous, so decode skips the copy.
        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs,
                qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        if (ubatch.n_tokens > 1 || !ggml_is_contiguous(z)) {
            z = ggml_cont(ctx0, z);
        }
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// D147 (upstream #30640/#30613/#30965/#31243): QSA pools the indexer keys of compress_ratio
// cells into one pooled key per pool, scores the pools with the lightning indexer and keeps the
// top pools plus the always-visible incomplete tail. Below indexer_top_k + compress_ratio - 1
// cached tokens this is exactly dense attention.
//
// Everything that depends on the cache layout is computed host-side in llama_memory_hybrid_idx;
// the graph only gathers, pools, scores and masks. The pooled keys persist in the indexer cache
// (one row per token: raw key | pooled key), so a ubatch pools only the pools it completes or
// regroups and one get_rows gathers all of them.
class llama_model_qwen4exp::graph::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    // D147: allow graph reuse. Every shape here follows n_tokens, n_kv and the pool count of the
    // indexer cache; the memory context changes per ubatch, so refresh it like upstream does.
    bool can_reuse(const llm_graph_params & params) override {
        const auto * m = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        if (m == nullptr) {
            return false;
        }
        mctx = m;

        const auto * idx = m->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]       == params.ubatch.n_tokens;
        res &= pool_cells->ne[0]   == m->get_n_kpool();
        res &= pool_mask->ne[1]    == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]    == params.ubatch.n_tokens;
        // the mask follows n_kv, and the scatter list follows the new pool count
        res &= n_kv                == idx->get_n_kv();
        res &= n_new               == m->get_n_kpool_new();
        res &= new_pool_pos->ne[0] == 4*(int64_t) n_new;
        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]        cell caching each pool's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool] member cells per pool, n_kv sentinel when padded
    ggml_tensor * pool_mask     = nullptr; // I32 [2, n_tokens] visible pools (begin, count); F16 [n_pool, n_tokens] with LLAMA_QSA_POOL_MASK_F16=1
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]  members of the pools to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]   view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]         cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]       M-RoPE position of each new pool's first member, per slice

    // R176: the slices the new pools are re-pooled in, see llama_memory_hybrid_idx_context::get_kpool_new_slice. One
    // slice is the whole inputs; more get one view of each input per slice, shared by the QSA layers.
    struct new_slice_views {
        int64_t       sn;
        ggml_tensor * flat; // I32 [kpool*sn]
        ggml_tensor * rep;  // I64 [sn]
        ggml_tensor * pos;  // I32 [4*sn]
    };
    std::vector<new_slice_views> new_slices;

    // R173 section 3s: the row slices of pool_mask and tail_idxs that build_attn_qsa_chunked reads, one view per
    // slice for all QSA layers. Each view of a host input is a separate scheduler input and a separate upload: with
    // a view per layer the scheduler copied the whole pool mask once per layer (1.2 GB per 4096-token ubatch at
    // 57K on the one-card Q4 plan), and the 30-input limit cut the graph into three GPU splits.
    struct slice_views {
        int64_t       t0;
        int64_t       nt;
        ggml_tensor * pool_mask;
        ggml_tensor * tail_idxs;
    };
    std::vector<slice_views> slices;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::graph::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    // V174 follow-up: a token sees a contiguous run of pools, so the indexer takes that run per token instead of an
    // f16 [n_pool, n_tokens] mask (256 MiB at 131K context and ubatch 4096, in the host and the GPU compute buffer,
    // filled and uploaded every ubatch). The scores are the same. LLAMA_QSA_POOL_MASK_F16=1 builds the old mask.
    static const bool mask_f16 = [] {
        const char * e = getenv("LLAMA_QSA_POOL_MASK_F16");
        return e != nullptr && atoi(e) != 0;
    }();
    inp->pool_mask  = mask_f16 ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens)
                               : ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    const int64_t n_slice = mctx_hyb->get_kpool_new_slice();
    if (inp->n_new > n_tokens/kpool + 64) {
        LLAMA_LOG_DEBUG("%s: re-pooling %u pools (n_tokens %d) in slices of %lld\n", __func__,
                inp->n_new, (int) n_tokens, (long long) n_slice);
    }
    if (n_slice >= (int64_t) inp->n_new) {
        inp->new_slices.push_back({ (int64_t) inp->n_new, inp->new_pool_flat, inp->new_pool_rep, inp->new_pool_pos });
    } else {
        for (int64_t s0 = 0; s0 < (int64_t) inp->n_new; s0 += n_slice) {
            const int64_t sn = std::min<int64_t>(n_slice, inp->n_new - s0);
            inp->new_slices.push_back({ sn,
                ggml_view_1d(ctx0, inp->new_pool_idxs, kpool*sn, s0*inp->new_pool_idxs->nb[1]),
                ggml_view_1d(ctx0, inp->new_pool_rep,  sn,       s0*inp->new_pool_rep->nb[0]),
                ggml_view_1d(ctx0, inp->new_pool_pos,  4*sn,     4*s0*inp->new_pool_pos->nb[0]) });
        }
        GGML_ASSERT(inp->new_slices.size() <= llama_memory_hybrid_idx_context::KPOOL_NEW_SLICES_MAX);
    }

    llm_graph_input_kpool * res_inp = inp.get();
    res->add_input(std::move(inp));

    return res_inp;
}

// D147: a pool is scored by one pooled key - the mean of its raw indexer keys, normed and rotated
// to its first member's M-RoPE position - then the top pools and the incomplete tail are kept.
llama_model_qwen4exp::graph::qsa_prep llama_model_qwen4exp::graph::build_qsa_prep(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int *                                   sections,
        int                                     il,
        bool                                    store_only) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key
    // gets neither. The zero half also clears the pooled slot of every row this ubatch writes,
    // which is safe: a pool is only read once complete, and a completed pool is re-pooled below.
    ggml_tensor * k_raw = build_lora_mm(qwen4exp_bf16_w(ctx0, model.layers[il].index_k_proj, cur->ne[1]), cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the pools this ubatch completes or regroups, slice by slice: each slice is pooled and scattered
    // before the next is gathered, so the allocator reuses one slice of scratch. Pools are independent, so the
    // bits do not depend on the slicing.
    for (const auto & sv : inp_kpool->new_slices) {
        const int64_t sn = sv.sn;

        ggml_tensor * rows = kpool_cache.gather_key_gate(sv.flat);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, sn);

        // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
        ggml_tensor * pooled_new = nullptr;
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, sn, rows->nb[2], i*rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, sn);
        pooled_new = ggml_rope_multi(ctx0, pooled_new, sv.pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, sn);
        cb(pooled_new, "indexer_pool_k_new", il);

        // scatter the fresh pooled keys into their rep rows; all n_pool of them are gathered by cell below, the
        // older pools from the rows earlier ubatches wrote
        ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, sv.rep));
    }
    if (store_only) {
        return {};
    }
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(qwen4exp_bf16_w(ctx0, model.layers[il].index_q_proj, cur->ne[1]), cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    // D147: ggml_fill is f32-only in this fork (upstream #30640 also made it fill f16), so the
    // base mask is filled as f32 and cast when flash attention needs an f16 mask
    ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, inp_kpool->n_kv), 0.0f);
    if (type_mask != GGML_TYPE_F32) {
        keep = ggml_cast(ctx0, keep, type_mask);
    }

    qsa_prep p;
    p.q          = q;
    p.pooled     = pooled;
    p.keep       = keep;
    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim), which
    // is the lightning indexer with every head weight set to that scale
    p.weights    = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    p.n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    return p;
}

// the selection of tokens [t0, t0 + nt) of the ubatch: [n_kv, nt]
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_range(
        llm_graph_input_kpool * inp_kpool,
        const qsa_prep &        p,
        int64_t                 t0,
        int64_t                 nt,
        int                     il) {
    ggml_tensor * q         = p.q;
    ggml_tensor * pool_mask = inp_kpool->pool_mask;
    ggml_tensor * tail_idxs = inp_kpool->tail_idxs;
    ggml_tensor * weights   = p.weights;
    if (t0 != 0 || nt != n_tokens) {
        q         = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], t0*q->nb[2]);
        weights   = ggml_view_2d(ctx0, weights, weights->ne[0], nt, weights->nb[1], t0*weights->nb[1]);
        // the host inputs: the views of this slice made by the first QSA layer
        const llm_graph_input_kpool::slice_views * sv = nullptr;
        for (const auto & s : inp_kpool->slices) {
            if (s.t0 == t0 && s.nt == nt) {
                sv = &s;
                break;
            }
        }
        if (sv == nullptr) {
            inp_kpool->slices.push_back({ t0, nt,
                ggml_view_2d(ctx0, pool_mask, pool_mask->ne[0], nt, pool_mask->nb[1], t0*pool_mask->nb[1]),
                ggml_view_2d(ctx0, tail_idxs, tail_idxs->ne[0], nt, tail_idxs->nb[1], t0*tail_idxs->nb[1]) });
            sv = &inp_kpool->slices.back();
        }
        pool_mask = sv->pool_mask;
        tail_idxs = sv->tail_idxs;
    }
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, p.pooled, weights, pool_mask); // [n_pool, nt]
    cb(score, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, score, p.n_top_pool); // [n_top_pool, nt], unordered
    cb(top_k, "indexer_top_k", il);

    ggml_tensor * sel  = ggml_top_k_mask(ctx0, p.keep, top_k, score, inp_kpool->pool_idxs, tail_idxs); // [n_kv, nt]
    cb(sel, "indexer_sel", il);

    return sel;
}

// D163: the Hadamard rotation a quantized K/V cache gets (attn_rot_k/v, as ggml_mul_mat_aux in
// llama-graph.cpp). q and k share one rotation, so the scores do not change; v is rotated into the cache
// and the attention output is rotated back (the matrix is its own inverse). The indexer scores with its
// own query and keys, so the selection does not change either.
static ggml_tensor * qwen4exp_rotate(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_is_contiguous(cur)
        ? ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n)
        : ggml_cont_2d   (ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat(ctx, rot, res);
    return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

// R208: rows of the next slice when n_left are left. On ROCm a slice under 128 rows does not copy a KV in RAM to the card but
// reads it over PCIe row by row (ggml_cuda_host_stage_min_tokens), 2 ms a row for Qwen4 on one card. So the last two slices
// share their rows.
static int64_t qwen4exp_qsa_slice_tokens(int64_t chunk, int64_t n_left) {
#if defined(GGML_USE_HIP)
    if (n_left > chunk && n_left - chunk < 128 && chunk >= 256) {
        return GGML_PAD(n_left/2, 16);
    }
#endif
    return std::min(chunk, n_left);
}

// D159: QSA attention over slices of `chunk` query tokens. Each slice builds its own selection and runs
// flash attention over the whole cache with it, so the compute buffer holds the mask and the scores of
// one slice instead of the whole ubatch (at 98K context and ubatch 4096: 768 + 385 MiB -> 192 + 96 MiB).
// The nodes are expanded slice by slice so that the allocator can reuse the memory of the previous slice.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa_chunked(
        llm_graph_input_attn_kv * inp,
        llm_graph_input_kpool *   inp_kpool,
        const qsa_prep &          p,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        float                     kq_scale,
        int64_t                   chunk,
        int                       il) {
    // D163: q8_0/q4_0 caches turn the rotation on; this used to abort at context creation
    if (inp->self_k_rot) {
        q_cur = qwen4exp_rotate(ctx0, q_cur, inp->self_k_rot);
        k_cur = qwen4exp_rotate(ctx0, k_cur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        v_cur = qwen4exp_rotate(ctx0, v_cur, inp->self_v_rot);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);
    GGML_ASSERT(k->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(q_cur));

    ggml_tensor * out = nullptr;
    for (int64_t t0 = 0, nt; t0 < n_tokens; t0 += nt) {
        nt = qwen4exp_qsa_slice_tokens(chunk, n_tokens - t0);

        ggml_tensor * sel = build_qsa_sel_range(inp_kpool, p, t0, nt, il);
        GGML_ASSERT(sel->ne[0] == k->ne[2]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], nt, 1, 1);
        cb(sel, "kq_mask_qsa", il);

        ggml_tensor * q = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], nt, q_cur->nb[1], q_cur->nb[2], t0*q_cur->nb[2]);
        ggml_tensor * o = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, kq_scale, il);
        out = out ? ggml_concat(ctx0, out, o, 1) : o;
        ggml_build_forward_expand(gf, out);
    }
    cb(out, "kqv_out", il);

    if (inp->self_v_rot) {
        out = qwen4exp_rotate(ctx0, out, inp->self_v_rot);
    }

    return out;
}

// D147: dense GQA self-attention over the cells that the QSA mask keeps.
// This is the plain-KV counterpart of the MLA sparse path in llm_graph_context::build_attn for
// llm_graph_input_attn_k_dsa. It is kept here rather than factored into a shared helper so that
// the attention path used by every other architecture is untouched by this arch.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
                          float   kq_scale,
                            int   il) {
    // D163: see build_attn_qsa_chunked
    if (inp->self_k_rot) {
        q_cur = qwen4exp_rotate(ctx0, q_cur, inp->self_k_rot);
        k_cur = qwen4exp_rotate(ctx0, k_cur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        v_cur = qwen4exp_rotate(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot) {
        cur = qwen4exp_rotate(ctx0, cur, inp->self_v_rot);
    }

    return cur;
}

// D159: LLAMA_QSA_CHUNK (default 1024, 0 = whole ubatch): select and attend in slices of that many
// tokens when the ubatch is larger. Parsed once; a non-numeric value warns and falls back to the
// default, and a positive value is rounded down to a multiple of 128.
int64_t llama_qsa_chunk_tokens() {
    static const int64_t chunk = [] {
        const char * env = getenv("LLAMA_QSA_CHUNK");
        if (env == nullptr || env[0] == '\0') {
            return (int64_t) 1024;
        }
        char * end = nullptr;
        const long long v = strtoll(env, &end, 10);
        if (end == env || *end != '\0') {
            LLAMA_LOG_WARN("LLAMA_QSA_CHUNK: '%s' is not an integer, using 1024\n", env);
            return (int64_t) 1024;
        }
        // R176: 128 halves the mask and the scores of 256 again (at 475K context: 119 + 59 MiB instead of
        // 238 + 119 MiB), for the long-context plans that need the VRAM
        return v <= 0 ? (int64_t) 0 : std::max<int64_t>(128, (int64_t) v / 128 * 128);
    }();

    static const bool logged = [&] {
        LLAMA_LOG_INFO("sparse attention: prefill chunk = %d tokens%s\n", (int) chunk,
                chunk == 0 ? " (whole ubatch)" : "");
        return true;
    }();
    (void) logged;

    return chunk;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // D159: chunked QSA prefill, see llama_qsa_chunk_tokens()
    const int64_t qsa_chunk = llama_qsa_chunk_tokens();
    const bool qsa_chunked = qsa && qsa_chunk > 0 && n_tokens > qsa_chunk && inp->mctx->get_k(ctx0, il)->ne[3] == 1;

    // D147: the selection replaces the dense kq_mask, so it is built before the projections
    qsa_prep prep;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        prep = build_qsa_prep(mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        if (!qsa_chunked) {
            sel = build_qsa_sel_range(inp_kpool, prep, 0, n_tokens, il);
        }
    }

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa_chunked) {
        cur = build_attn_qsa_chunked(inp, inp_kpool, prep, Qcur, Kcur, Vcur, kq_scale, qsa_chunk, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

// D165 M6 step 2: the cache writes of build_layer_attn without the attention. The nodes repeat
// build_layer_attn, build_attn_qsa(_chunked) and llm_graph_context::build_attn op for op (the
// Hadamard rotation of qwen4exp_rotate is ggml_mul_mat_aux of llama-graph.cpp), so the indexer
// rows, the pooled keys and the K/V rows get the same bits as with the full graph.
void llama_model_qwen4exp::graph::build_layer_kv_store(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
    if (qsa) {
        build_qsa_prep(mctx_hyb, inp_kpool, cur, inp_pos, sections, il, /*store_only=*/ true);
    }

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (inp->self_k_rot) {
        Kcur = qwen4exp_rotate(ctx0, Kcur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        Vcur = qwen4exp_rotate(ctx0, Vcur, inp->self_v_rot);
    }

    // v before k, as the attention builders: k last keeps the rope next to its cache write
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    const auto * mctx_cur = inp->mctx;
    const auto & k_idxs = inp->get_k_idxs();
    const auto & v_idxs = inp->get_v_idxs();

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, k_idxs, il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, v_idxs, il));
    // the dense path also stores the D131 R9 K block scales; the QSA builders do not
    if (!qsa) {
        if (ggml_tensor * k_scale_node = mctx_cur->cpy_k_scale(ctx0, Kcur, k_idxs, il)) {
            ggml_build_forward_expand(gf, k_scale_node);
        }
    }
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // D147 (upstream #31028): beta and alpha read the same input: one matmul, then the beta rows
        // and the alpha rows (copied out: both are tiny and feed unary ops)
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        // D147: copy only when the view is strided (several tokens); decode reads it in place
        beta  = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1], 0);
        alpha = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1],
                ggml_row_size(ba->type, num_v_heads));
        if (ubatch.n_tokens > 1 || !ggml_is_contiguous(beta))  { beta  = ggml_cont(ctx0, beta);  }
        if (ubatch.n_tokens > 1 || !ggml_is_contiguous(alpha)) { alpha = ggml_cont(ctx0, alpha); }
    } else {
        beta  = build_lora_mm(model.layers[il].ssm_beta,  cur, model.layers[il].ssm_beta_s);
        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    }
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // channel count from how load_arch_tensors sizes wqkv, not ssm_d_inner: n_embd_r()
    // only bounds the row, and the convolution must match the tensor feeding it
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    // offset 0: delta-net history first, PLE history (if any) after it
    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, 0, il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);
    if (n_seq_tokens > 32) {
        // R194: right behind the copy of the conv state, so that the CUDA backend can do all of it in one pass
        ggml_build_forward_expand(gf, conv_output_silu);
    }

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    // D147 (upstream #28068): FLA l2norm, x * rsqrt(sum(x*x) + eps), eps inside the root.
    // rms_norm(x, eps/n) / sqrt(n) is exactly that; qwen4exp only, qwen35 keeps ggml_l2_norm.
    auto gdn_l2_norm = [&](ggml_tensor * x) {
        const float n = (float) x->ne[0];
        return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, eps_norm / n), 1.0f / sqrtf(n));
    };
    q_conv = gdn_l2_norm(q_conv);
    k_conv = gdn_l2_norm(k_conv);



    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    // D148: the replay always runs the fused op (ggml_gated_delta_net_ext broadcasts the k heads)
    if (num_k_heads != num_v_heads && !cparams.rs_replay && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    const auto kv_head = mctx_cur->get_head();

    ggml_tensor * output = nullptr;
    if (cparams.rs_replay) {
        // D148 (upstream #31669): replay the kept pending tokens instead of restoring a snapshot plane
        output = build_gdn_replay(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else if (!qwen4exp_keep_rs_snapshots(cparams, n_seq_tokens)) {
        auto attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);

        output                  = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        // write the new delta-net state back to the recurrent cache
        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
    } else {
        // D148 (as qwen35): the fused op returns [attn | the state after each token]; the state
        // after token t goes to snapshot plane n_seq_tokens - t
        ggml_tensor * gdn_out = build_delta_net_fused_keep_intermediates(
                q_conv, k_conv, v_conv, gate, beta, state, il);

        const int64_t S_v = head_v_dim;
        const int64_t H_v = num_v_heads;

        const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
        const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

        output = ggml_view_4d(ctx0, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
                0);
        cb(output, "attn_output", il);

        const uint32_t mem_size = mctx_cur->get_size();
        const size_t   row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
        for (int64_t t = 1; t <= n_seq_tokens; ++t) {
            const uint32_t slot = (uint32_t) (n_seq_tokens - t);
            ggml_tensor * src = ggml_view_4d(ctx0, gdn_out,
                    S_v, S_v, H_v, n_seqs,
                    ggml_row_size(gdn_out->type, S_v),
                    ggml_row_size(gdn_out->type, S_v * S_v),
                    ggml_row_size(gdn_out->type, S_v * S_v * H_v),
                    ggml_row_size(gdn_out->type, attn_score_elems + (t - 1) * state_size_per_snap));
            ggml_tensor * dst = ggml_view_2d(ctx0, ssm_states_all,
                    hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                    ((size_t) slot * mem_size + kv_head) * row_size);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
        }
    }

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // D147 (upstream #33626): dense SwiGLU FFN when the model has no experts
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
            model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
            model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    // Add shared experts if present - following Qwen3Next reference implementation
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);


        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// Multipliers reach ~2^45, so the hash runs host-side: ggml has no int64 and no xor.
// Predecessors reset at EOS; positions before the sequence start read as EOS.

void llama_model_qwen4exp::state_seq_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    const auto it = ple_hist.find(seq_id);

    const llama_pos next_pos = it != ple_hist.end() ? it->second.next_pos : -1;
    const uint32_t  n_toks   = it != ple_hist.end() ? (uint32_t) it->second.toks.size() : 0;

    io.write(&next_pos, sizeof(next_pos));
    io.write(&n_toks,   sizeof(n_toks));
    if (n_toks > 0) {
        io.write(it->second.toks.data(), n_toks*sizeof(llama_token));
    }
}

void llama_model_qwen4exp::state_seq_read(llama_io_read_i & io, llama_seq_id seq_id) const {
    ple_history h;
    uint32_t    n_toks = 0;

    io.read(&h.next_pos, sizeof(h.next_pos));
    io.read(&n_toks,     sizeof(n_toks));
    if (h.next_pos < 0 ? n_toks != 0 : n_toks > (uint32_t) h.next_pos) {
        throw std::runtime_error("invalid token history of the per-layer embeddings");
    }
    h.toks.resize(n_toks);
    if (n_toks > 0) {
        io.read(h.toks.data(), n_toks*sizeof(llama_token));
    }
    ple_hist[seq_id] = std::move(h);
}

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model_qwen4exp & pmodel) : pmodel(pmodel) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // D147: rows are recomputed host-side from the ubatch tokens; only the count matters
    bool can_reuse(const llm_graph_params & params) override {
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    std::vector<std::future<void>> prefetch;  // page requests under way, they own what they read

    const llama_model_qwen4exp & pmodel;
};

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    // A multimodal ubatch arrives as embeddings: the mtmd layer has already
    // consumed the image placeholder ids, so ubatch->token is null. The hash
    // still has to produce a row for every position, because this input feeds
    // ggml_get_rows. Returning early here left the index buffer uninitialised,
    // so whatever happened to be in it indexed a 320 M row table -- an
    // out-of-range gather, which aborts inside ggml_compute_forward_get_rows.
    //
    // The reference hashes input_ids, where those positions still hold the
    // image placeholder, so use that token here. A file converted before the
    // key existed falls back to EOS, which is defined and simply treats the
    // image as a segment boundary.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        return ubatch->token ? ubatch->token[k] : img_tok;
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;

    std::vector<int32_t> idx(n_heads * n_tokens);

    // Missing predecessors come from per-sequence history (vLLM's ngram_context),
    // trusted only when contiguous with the incoming position, else EOS padding.
    auto & hist_map = pmodel.ple_hist;

    // Snapshot the incoming history before touching it. Reading and updating in
    // the same pass would let a token near the start of the ubatch pick up an
    // earlier token of this same ubatch as if it were prior context.
    std::unordered_map<llama_seq_id, std::vector<llama_token>> snap;
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq = ubatch->seq_id[i][0];
        if (snap.count(seq)) {
            continue;
        }
        auto & h = hist_map[seq];
        // D148: a rewind keeps the tokens before it (the MTP rollback of rejected drafts
        // re-decodes from an earlier position); a gap or a rewind past the kept tokens resets
        const llama_pos p = ubatch->pos[i];
        if (h.next_pos >= 0 && p <= h.next_pos && (size_t) (h.next_pos - p) <= h.toks.size()) {
            h.toks.resize(h.toks.size() - (size_t) (h.next_pos - p));
        } else {
            h.toks.clear();
        }
        h.next_pos = p;

        // the n-gram window: the last n_gram - 1 tokens, EOS-padded in front
        std::vector<llama_token> w(n_gram - 1, eos);
        const size_t n_have = std::min(h.toks.size(), w.size());
        std::copy(h.toks.end() - n_have, h.toks.end(), w.end() - n_have);
        snap[seq] = std::move(w);
    }

    // V175: a ubatch can hold several sequences (split_equal puts one block per sequence in it, and
    // takes n_ubatch + 1 sequences at -ub 1), so a predecessor is looked up among the tokens of the
    // token's own sequence: r is the token's rank in that list, the ubatch index i only equals it
    // when the ubatch holds one sequence. Indexing by i read EOS or the wrong history token for every
    // sequence but the first (KLD 0.39 on the second perplexity chunk at -ub 1).
    std::unordered_map<llama_seq_id, std::vector<int32_t>> seq_toks;
    std::vector<int32_t> rank(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        auto & list = seq_toks[ubatch->seq_id[i][0]];
        rank[i] = (int32_t) list.size();
        list.push_back((int32_t) i);
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq = ubatch->seq_id[i][0];
        const llama_pos    pos = ubatch->pos[i];

        const auto & hist = snap[seq];
        const auto & own  = seq_toks[seq];
        const int64_t r   = rank[i];

        // predecessor s (1-based) of this token, EOS past a segment boundary
        auto prev = [&](int64_t s) -> int64_t {
            if (r - s >= 0) {
                const int64_t j = own[r - s];
                if (ubatch->pos[j] == pos - s) {
                    return tok_of(j);
                }
            }
            // s - r positions before this sequence's first token in the ubatch, most recent last
            const int64_t back = s - r;
            const int64_t k    = (int64_t) hist.size() - back;
            if (back > 0 && k >= 0 && k < (int64_t) hist.size() && pos - s >= 0) {
                return hist[k];
            }
            return eos;
        };

        // an EOS in the window resets everything at or before it
        // Note the token's own EOS does not cut its context: the reference
        // takes the last EOS strictly *before* this position, so a segment
        // boundary only hides tokens from the positions that follow it.
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            ctx[s] = cut ? eos : prev(s);
            if (ctx[s] == eos) {
                cut = true;
            }
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }

        auto & h = hist_map[seq];
        if (h.next_pos != pos) {
            h.toks.clear();
        }
        h.toks.push_back(tok_of(i));
        h.next_pos = pos + 1;
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));

    // D156: with the PLE table read from disk (file-mapped, not cached in RAM), hand the OS every page this
    // ubatch gathers in one asynchronous request. Without it, get_rows faults page by page on 8 threads:
    // a low queue depth plus fault read-ahead held the NVMe at ~300 MB/s and prefill at 40% of the RAM case.
    static const bool ple_prefetch = [] {
        for (const char * name : { "LLAMA_PLE_STREAM", "LLAMA_PLE_PREFETCH" }) {
            const char * v = getenv(name);
            if (v != nullptr && atoi(v) != 0) {
                return true;
            }
        }
        return false;
    }();
    const ggml_tensor * table = pmodel.per_layer_tok_embd;
    if (ple_prefetch && table->data != nullptr && table->buffer != nullptr &&
            ggml_backend_buffer_is_host(table->buffer)) {
        const uintptr_t base = (uintptr_t) table->data;
        const size_t    nb1  = table->nb[1];
        const auto request = [base, nb1](const int32_t * rows, size_t n) {
            constexpr uintptr_t page = 4096;
            std::vector<uintptr_t> pages;
            pages.reserve(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const uintptr_t a = base + (uintptr_t) rows[i] * nb1;
                for (uintptr_t p = a / page; p <= (a + nb1 - 1) / page; ++p) {
                    pages.push_back(p);
                }
            }
            std::sort(pages.begin(), pages.end());
            std::vector<std::pair<const void *, size_t>> ranges;
            for (size_t i = 0; i < pages.size();) {
                size_t j = i + 1;
                while (j < pages.size() && pages[j] <= pages[j - 1] + 1) {
                    ++j;
                }
                ranges.emplace_back((const void *) (pages[i] * page), (size_t) (pages[j - 1] - pages[i] + 1) * page);
                i = j;
            }
            llama_prefetch_memory(ranges);
        };
        // R196: sorting and requesting the pages of 8192 tokens took 26 ms, all of them with the GPU idle. A prompt
        // batch is requested in four parts beside the work that follows, which waits for a page only if it gets there
        // first. The parts of the ubatch before are done by now: its rows were read long ago.
        prefetch.clear();
        if (n_tokens < 512) {
            request(idx.data(), idx.size());
        } else {
            const auto rows_all = std::make_shared<std::vector<int32_t>>(std::move(idx));
            constexpr size_t n_part = 4;
            for (size_t i = 0; i < n_part; ++i) {
                prefetch.push_back(std::async(std::launch::async, [rows_all, request, i] {
                    const size_t a = rows_all->size() * i / n_part, b = rows_all->size() * (i + 1) / n_part;
                    request(rows_all->data() + a, b - a);
                }));
            }
        }
    }
}

// Fetch one conv history out of the recurrent row and write the updated tail
// back, at an explicit offset within that row.
//
// The shared build_conv_state assumes the whole row belongs to one convolution.
// Here the row carries the delta-net conv history followed by the PLE one, so
// each caller addresses its own slice. Same structure as the shared helper,
// only with an offset and an explicit dilation.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int64_t              row_offset,
        int                  il) {
    if (cparams.rs_replay) {
        // D148: the replay row is [delta-net history | PLE history], each [channels, window + n_pend]
        const int64_t n_pend   = cparams.n_rs_seq + 1;
        const int64_t n_ch_r   = hparams.ssm_d_inner + 2*hparams.ssm_n_group*hparams.ssm_d_state;
        const bool    is_gdn   = row_offset == 0;
        const int64_t off      = is_gdn ? 0 : n_ch_r*(hparams.ssm_d_conv - 1 + n_pend);
        ggml_tensor * win_cols = is_gdn ? inp->rep_cols_r : inp->rep_cols_p;
        return build_conv_state_replay_at(inp, conv_states_all, x, state_cols, channels, off, win_cols, il);
    }

    const auto * mctx_cur = inp->mctx;

    const auto kv_head  = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = hparams.n_embd_r();

    // the gather needs the whole row, then this convolution takes its slice
    auto it = rs_rows.find(il);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(il, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    const size_t esz = ggml_element_size(rows);

    ggml_tensor * state = ggml_view_2d(ctx0, rows, state_cols * channels, n_seqs,
                    rows->nb[1], row_offset * esz);
    // D147: a single sequence (or a whole row) is a contiguous slice already; the contiguity
    // depends on n_seqs and the row split only, so the graph topology stays stable
    if (!ggml_is_contiguous(state)) {
        state = ggml_cont(ctx0, state);
    }
    state = ggml_reshape_3d(ctx0, state, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // keep the last state_cols columns for the next ubatch
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);

    ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
            state_cols, channels, n_seqs,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, conv_input->ne[0] - state_cols));

    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    if (!qwen4exp_keep_rs_snapshots(cparams, n_seq_tokens)) {
        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                kv_head * row_size + row_offset * ggml_element_size(conv_states_all));

        // D147 (as upstream build_conv_state_store): copy the strided tail straight into the cells
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    } else {
        // D148: the history after token t (columns t .. t + state_cols) goes to plane n_seq_tokens - t
        const uint32_t mem_size = mctx_cur->get_size();
        for (int64_t t = 1; t <= n_seq_tokens; ++t) {
            const uint32_t slot = (uint32_t) (n_seq_tokens - t);
            ggml_tensor * src = ggml_view_3d(ctx0, conv_input,
                    state_cols, channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, t));
            ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                    state_cols * channels, n_seqs,
                    conv_states_all->nb[1],
                    ((size_t) slot * mem_size + kv_head) * row_size + row_offset * ggml_element_size(conv_states_all));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
        }
    }

    return conv_input;
}


ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple() {
    const int64_t n_heads = hparams.ple_n_heads;

    auto ple_inp = std::make_unique<llm_graph_input_ple>(
            static_cast<const llama_model_qwen4exp &>(model));

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows already lays the head dimension
    // out slowest, matching the reference's flatten over the head axis
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(qwen4exp_bf16_w(ctx0, model.layers[il].ple_key,   emb->ne[1]), emb);
    ggml_tensor * value = build_lora_mm(qwen4exp_bf16_w(ctx0, model.layers[il].ple_value, emb->ne[1]), emb);

    // both norms are grouped over one hc stream, with an affine weight that
    // spans the whole hc*n_embd layout, exactly as in build_hc_mix
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        // D147: w is [n_embd, hc], so the MUL directly follows the RMS_NORM (fusable)
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // Depthwise causal conv, dilated by the n-gram size. Written out as a sum
    // of shifted, per-channel-scaled copies rather than via ggml_conv_1d_dw:
    // that op carries a "very likely wrong for some cases" warning upstream,
    // and this form is a handful of ops on a tensor this small.
    //
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    //
    // History from earlier ubatches is prepended, so decode and chunked prefill
    // see the same context a single-shot prefill would. A fresh sequence starts
    // with a zeroed state, which is what the reference's zero-padded nn.Conv1d
    // gives at a sequence start.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input has to carry the sequence
    // axis too rather than relying on it being one
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_r_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim,
            hparams.n_embd_r() - hparams.ple_conv_state(), il);

    // D147 (as upstream): the dilated taps via im2col, then one batched [kern] dot per channel:
    //   x[k, t, c] = padded[t + k*dil, c],  y[t, c] = sum_k w[k, c] * x[k, t, c]
    ggml_tensor * w = model.layers[il].ple_conv1d; // [kern, 1, hc_dim]

    // D147: keyed on the ubatch so the decode and prefill graphs each keep one topology;
    // the shifted sum is +2% prefill over im2col on Vulkan, im2col is the decode form (fewer nodes)
    ggml_tensor * conv_out = nullptr;
    if (ubatch.n_tokens > 1) {
        // prefill: kern shifted, per-channel scaled views of the token-major history, summed, then
        // one transpose; a batched [kern] matmul per channel is a poor fit for many tokens
        ggml_tensor * wt = ggml_cast(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, w, kern, hc_dim)), GGML_TYPE_F32); // [hc_dim, kern]
        ggml_tensor * acc = nullptr;
        for (int64_t k = 0; k < kern; ++k) {
            const int64_t start = hist - (kern - 1 - k) * dil;
            ggml_tensor * xk = ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                    padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start));
            ggml_tensor * wk = ggml_reshape_3d(ctx0,
                    ggml_view_1d(ctx0, wt, hc_dim, k * wt->nb[1]), 1, hc_dim, 1);
            ggml_tensor * term = ggml_mul(ctx0, xk, wk);
            acc = acc ? ggml_add(ctx0, acc, term) : term;
        }
        conv_out = ggml_cont(ctx0, ggml_permute(ctx0, acc, 1, 0, 2, 3)); // [hc_dim, n_seq_tokens, n_seqs]
    } else {
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im      = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * xk      = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y       = ggml_mul_mat(ctx0, w, xk);                 // [1, n_seq_tokens, hc_dim, n_seqs]
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));           // [hc_dim, n_seq_tokens, 1, n_seqs]
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
