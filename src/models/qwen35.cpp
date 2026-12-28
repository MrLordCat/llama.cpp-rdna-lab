#include "models.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-tp.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // NextN/MTP (Qwen3.5/3.6): extra decoder block appended beyond the main stack
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    GGML_ASSERT(hparams.nextn_predict_layers < hparams.n_layer && "nextn_predict_layers must be < n_layer");

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    {
        const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
            hparams.recurrent_layer_arr[i] = (i < n_main) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer - hparams.nextn_predict_layers) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // R192: both cards compute one half of every layer
    if (ml.get_weight("output.weight") != nullptr && llama_tp_usable(devices, params, hparams.n_layer)) {
        llama_tp_split(ml, hparams);
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    if (hparams.n_tp > 1) {
        const bool whole = ml.load_mtp && hparams.nextn_predict_layers > 0 && !llama_output_halves_tp();
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, whole ? n_vocab : n_vocab/2 }, 0);

        // the first half of the output
        const int il = (int) (hparams.n_layer - hparams.nextn_predict_layers)/2 - 1;
        layers[il].nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd }, 0);
        layers[il].nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab/2 }, 0);
        output_first = llama_output_halves_tp() ? layers[il].nextn.shared_head_head : nullptr;
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    }

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // Calculate dimensions from hyperparameters
    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t head_v_dim = hparams.ssm_d_state;
    const int64_t n_k_heads  = hparams.ssm_n_group;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t key_dim    = head_k_dim * n_k_heads;
    const int64_t value_dim  = head_v_dim * n_v_heads;
    const int64_t conv_dim   = key_dim * 2 + value_dim;
    const uint32_t n_main_layers = hparams.n_layer - hparams.nextn_predict_layers;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int tensor_flags = !ml.load_mtp && static_cast<uint32_t>(i) >= n_main_layers ? TENSOR_SKIP : 0;

        // with tensor parallelism the MTP layers are whole and the others are halves
        const int64_t n_head       = hparams.n_head(i);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(i);
        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa(i);
        const int64_t n_ff         = hparams.n_ff(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, tensor_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, tensor_flags);

        if (!hparams.is_recurrent(i)) {
            // Attention layers
            create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, tensor_flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, tensor_flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, tensor_flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, tensor_flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", i), { n_embd, key_dim * 2 + value_dim }, tensor_flags | TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), { n_embd, value_dim }, tensor_flags | TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", i), { hparams.ssm_d_conv, conv_dim }, tensor_flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   i), { hparams.ssm_dt_rank }, tensor_flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             i), { hparams.ssm_dt_rank }, tensor_flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", i), { n_embd, n_v_heads }, tensor_flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", i), { n_embd, n_v_heads }, tensor_flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", i), { head_v_dim }, tensor_flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", i), { value_dim, n_embd }, tensor_flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, tensor_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, tensor_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, tensor_flags);

        // NextN/MTP tensors (preserved but unused) - only bound on MTP layers
        if (hparams.nextn_predict_layers > 0 && static_cast<uint32_t>(i) >= n_main_layers) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), { 2 * n_embd, n_embd }, tensor_flags | TENSOR_NOT_REQUIRED);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), { n_embd },              tensor_flags | TENSOR_NOT_REQUIRED);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), { n_embd },              tensor_flags | TENSOR_NOT_REQUIRED);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", i), { n_embd, n_vocab },     tensor_flags | TENSOR_NOT_REQUIRED);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), { n_embd, n_vocab },     tensor_flags | TENSOR_NOT_REQUIRED);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), { n_embd },              tensor_flags | TENSOR_NOT_REQUIRED);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;

    ggml_tensor * inp_embd = build_inp_embd(model.tok_embd);

    cb(inp_embd, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    const int n_transformer_layers = n_layer - (int)hparams.nextn_predict_layers;

    // Upstream-port (nextn unmasked): when the drafter needs NextN embeddings
    // for ALL rows (prompt prefill feeding), skip the in-loop out_ids
    // reduction so every row reaches the final norm; t_embd/logits are
    // reduced after t_h_nextn is captured instead.
    const bool nextn_all_rows = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    // R192: with tensor parallelism two chains, each over the halves of all layers on its device, and a large batch in parts
    // that take turns within each layer. A part continues the recurrent states where the one before it stored them
    const int  n_side       = (int) hparams.n_tp;
    const int  n_layer_side = n_transformer_layers/n_side;
    const bool layer_inp    = std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool x) { return x; });
    const int  n_part       = ubatch.n_seqs > 1 || inp->get_recr()->rep_active || layer_inp ? 1 : llama_tp_parts(hparams, cparams, ubatch);
    const int  n_layer_turn = n_side > 1 ? llama_tp_turn(n_part, n_tokens, n_layer_side) : n_layer_side;

    ggml_build_forward_expand(gf, inp_embd);

    struct part {
        llm_graph_input_attn_kv * attn;

        ggml_tensor * pos  = nullptr;
        ggml_tensor * inpL = nullptr;
        ggml_tensor * res  = nullptr;  // what goes around attention or FFN
        ggml_tensor * cur  = nullptr;
    };
    std::vector<std::unique_ptr<llm_graph_input_attn_kv>> part_attn;
    std::vector<part> parts0;
    for (int p = 0; p < n_part; ++p) {
        const int64_t i0 = n_tokens* p     /n_part;
        const int64_t n  = n_tokens*(p + 1)/n_part - i0;
        if (n_part > 1) {
            part_attn.push_back(inp->get_attn()->part(ctx0, i0, n));
        }
        parts0.push_back({ n_part > 1 ? part_attn.back().get() : inp->get_attn() });
    }

    struct chain {
        llama_tp_graph    tp;
        std::vector<part> parts;
    };
    std::vector<chain> chains;
    for (int side = 0; side < n_side; ++side) {
        chains.push_back({ { ctx0, side, cparams.tp_channel }, parts0 });
    }

    for (int i0_turn = 0; i0_turn < n_layer_side; i0_turn += n_layer_turn)
    for (int side = 0; side < n_side; ++side) {
        const int i_node  = ggml_graph_n_nodes(gf);
        const int il_end  = (side + 1)*n_layer_side;
        const int il_turn = std::min(side*n_layer_side + i0_turn + n_layer_turn, il_end);

        auto & tp    = chains[side].tp;
        auto & parts = chains[side].parts;

        if (i0_turn == 0) {
            for (int p = 0; p < n_part; ++p) {
                if (n_part == 1) {
                    parts[p].pos  = inp_pos;
                    parts[p].inpL = inp_embd;
                    break;
                }
                const int64_t i0 = n_tokens* p     /n_part;
                const int64_t n  = n_tokens*(p + 1)/n_part - i0;

                // [n_tokens, n_pos]
                const int64_t n_pos = hparams.n_pos_per_embd();
                ggml_tensor * pos = ggml_view_2d(ctx0, inp_pos, n, n_pos, n_tokens*inp_pos->nb[0], i0*inp_pos->nb[0]);
                parts[p].pos  = ggml_reshape_1d(ctx0, ggml_cont(ctx0, pos), n*n_pos);
                parts[p].inpL = ggml_view_2d(ctx0, inp_embd, n_embd, n, inp_embd->nb[1], i0*inp_embd->nb[1]);
            }
        }

        // the order of begin() is the one of the work; the rest is computed where it is first used
        for (int il = side*n_layer_side + i0_turn; il < il_turn; ++il) {
            const auto & layer = model.layers[il];

            const bool rows = il == il_end - 1 && inp_out_ids && !nextn_all_rows;

            for (int p = 0; p < n_part; ++p) {
                part & pt = parts[p];

                if (n_part == 1) {
                    res->t_layer_inp[il] = pt.inpL;
                }
                pt.res = pt.inpL;

                cur = build_norm(pt.inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur, "attn_norm", il);

                ggml_build_forward_expand(gf, cur);

                // Determine layer type and build appropriate attention mechanism
                if (hparams.is_recurrent(il)) {
                    // Linear attention layer (gated delta net)
                    pt.cur = build_layer_attn_linear(inp->get_recr(), cur, p == 0, il);
                } else {
                    // Full attention layer
                    pt.cur = build_layer_attn(pt.attn, cur, pt.pos, sections, il);
                }
                if (n_side > 1 && !rows) {
                    pt.cur = tp.begin(gf, pt.cur);
                    cb(pt.cur, "attn_sum", il);
                }
            }

            // only the wanted rows go through the rest of the last layer
            int n_cur = n_part;
            if (rows) {
                part & all = parts[0];
                for (int p = 1; p < n_part; ++p) {
                    all.cur = ggml_concat(ctx0, all.cur, parts[p].cur, 1);
                    all.res = ggml_concat(ctx0, all.res, parts[p].res, 1);
                }
                all.cur = ggml_get_rows(ctx0, all.cur, inp_out_ids);
                all.res = ggml_get_rows(ctx0, all.res, inp_out_ids);
                if (n_side > 1) {
                    ggml_build_forward_expand(gf, all.cur);
                    ggml_build_forward_expand(gf, all.res);
                    all.cur = tp.begin(gf, all.cur);
                    cb(all.cur, "attn_sum", il);
                }
                n_cur = 1;
            }

            for (int p = 0; p < n_cur; ++p) {
                part & pt = parts[p];

                // Residual connection
                cur = ggml_add(ctx0, tp.end(pt.cur), pt.res);
                cb(cur, "attn_residual", il);

                // Save the tensor before post-attention norm for residual connection
                pt.res = cur;

                // Post-attention norm
                cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur, "attn_post_norm", il);

                // Dense FFN layer - without residual connection
                pt.cur = build_layer_ffn(cur, il);
                cb(pt.cur, "ffn_out", il);

                if (n_side > 1) {
                    pt.cur = tp.begin(gf, pt.cur);
                    cb(pt.cur, "ffn_sum", il);
                }
            }

            for (int p = 0; p < n_cur; ++p) {
                part & pt = parts[p];

                // Residual connection for FFN - add to the tensor from before post_attention_layernorm
                cur = ggml_add(ctx0, tp.end(pt.cur), pt.res);
                cb(cur, "post_ffn", il);

                cur = build_cvec(cur, il);
                cb(cur, "l_out", il);

                // Input for next layer
                pt.inpL = cur;
            }

            if (il == il_end - 1) {
                for (int p = 1; p < n_cur; ++p) {
                    parts[0].inpL = ggml_concat(ctx0, parts[0].inpL, parts[p].inpL, 1);
                }
            }
        }

        if (il_turn < il_end) {
            for (auto & pt : parts) {
                ggml_build_forward_expand(gf, pt.inpL);
            }
            llama_tp_pin(model, sched, gf, i_node, ggml_graph_n_nodes(gf), il_end - 1);
            continue;
        }

        const bool last = side == n_side - 1;

        const auto & half = model.layers[il_end - 1].nextn;

        // Final norm
        cur = build_norm(parts[0].inpL, last ? model.output_norm : half.shared_head_norm, nullptr, LLM_NORM_RMS, -1);

        cb(cur, "h_nextn", -1);
        if (last) {
            res->t_h_nextn = cur;
        }

        if (nextn_all_rows && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        cb(cur, "result_norm", -1);
        if (last) {
            res->t_embd = cur;
        }

        // LM head
        if (n_side > 1) {
            // the nodes up to here have to be the same on both sides, without the view of a part of the matrix in between
            ggml_build_forward_expand(gf, cur);
        }
        const bool halves = n_side > 1 && output_halves(model);
        if (halves) {
            set_output_half(build_output_half(model, cur, side), side);
        } else if (n_side > 1) {
            cur = build_lora_mm(tp.output_half(last ? model.output : half.shared_head_head, model.vocab.n_tokens()), cur);
            cb(cur, "result_half", -1);
            cur = tp.join(gf, cur);
        } else {
            cur = build_lora_mm(model.output, cur);
        }

        if (last && !halves) {
            cb(cur, "result_output", -1);
            res->t_logits = cur;

            ggml_build_forward_expand(gf, cur);
        }

        if (n_side > 1) {
            llama_tp_pin(model, sched, gf, i_node, ggml_graph_n_nodes(gf), il_end - 1);
        }
    }
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = input->ne[1]/n_seqs;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int64_t n_tokens = cur->ne[1]; // of the part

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

    // Apply MRoPE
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

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        bool                 first,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = cur->ne[1]/n_seqs; // of the part

    const auto kv_head = mctx_cur->get_head();

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(cur->ne[1] == n_seq_tokens * n_seqs);

    // the states of the sequences: from their cells, or where the part before this one stored them
    const auto get_states = [&](ggml_tensor * all, int64_t size) {
        return first ? build_rs(inp, all, size, n_seqs) : ggml_view_2d(ctx0, all, size, n_seqs, all->nb[1], kv_head*all->nb[1]);
    };

    const uint32_t mem_size  = mctx_cur->get_size();
    const bool keep_intermediates   = (cparams.n_rs_seq > 0)
                            && (n_seq_tokens > 1)
                            && ((uint32_t) n_seq_tokens <= 1 + cparams.n_rs_seq);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    if (n_seq_tokens == 1) {
        // R192: side by side, so that neither result takes the memory of the other one: then the CUDA backend can compute
        // the gate and beta inside the delta net
        ggml_build_forward_expand(gf, beta);
        ggml_build_forward_expand(gf, alpha);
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

    // Get convolution states from cache
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    // Calculate convolution kernel size
    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    // D171 (D148 rs_replay): the history keeps the committed window followed by the pending columns of the
    // last ubatch, and the helper builds the same [tokens, channels, n_seqs] conv input and stores the tail
    ggml_tensor * conv_input = nullptr;
    if (cparams.rs_replay) {
        if (!first) {
            rs_rows[il] = get_states(conv_states_all, conv_states_all->ne[0]);
        }
        conv_input = build_conv_state_replay_at(inp, conv_states_all, qkv_mixed,
                conv_kernel_size - 1, conv_channels, /*row_offset =*/ 0, inp->rep_cols_r, il);
        cb(conv_input, "conv_input", il);
    } else {
        // Build the convolution states tensor
        ggml_tensor * conv_states = get_states(conv_states_all, hparams.n_embd_r());
        cb(conv_states, "conv_states", il);

        conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
        cb(conv_states, "conv_states_reshaped", il);

        ggml_tensor * qkv_mixed_t = ggml_transpose(ctx0, qkv_mixed);
        cb(qkv_mixed_t, "qkv_mixed_transposed", il);

        conv_input = ggml_concat(ctx0, conv_states, qkv_mixed_t, 0);
        cb(conv_input, "conv_input", il);

        if (!keep_intermediates) {
            // Update convolution state cache.
            // Extract the last (conv_kernel_size - 1) states from conv_input
            ggml_tensor * last_conv_states =
                ggml_view_3d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, n_seqs, conv_input->nb[1],
                             conv_input->nb[2], (conv_input->ne[0] - conv_states->ne[0]) * ggml_element_size(conv_input));
            cb(last_conv_states, "last_conv_states", il);

            ggml_tensor * state_update_target =
                ggml_view_2d(ctx0, conv_states_all, (conv_kernel_size - 1) * conv_channels, n_seqs, conv_states_all->nb[1],
                             kv_head * (conv_kernel_size - 1) * conv_channels * ggml_element_size(conv_states_all));
            cb(state_update_target, "state_update_target", il);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv_states, state_update_target));
        } else {
            // store per-token intermediates
            const int64_t row_count = (conv_kernel_size - 1) * conv_channels;
            const size_t  row_size  = row_count * ggml_element_size(conv_states_all);
            for (int64_t t = 1; t <= n_seq_tokens; ++t) {
                const uint32_t slot = (uint32_t)(n_seq_tokens - t);
                ggml_tensor * src =
                    ggml_view_3d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, n_seqs,
                                 conv_input->nb[1], conv_input->nb[2],
                                 t * ggml_element_size(conv_input));
                ggml_tensor * dst =
                    ggml_view_2d(ctx0, conv_states_all, row_count, n_seqs,
                                 conv_states_all->nb[1],
                                 ((size_t) slot * mem_size + kv_head) * row_size);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
        }
    }

    ggml_tensor * state = get_states(ssm_states_all, hparams.n_embd_s());
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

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

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    // D148: the replay always runs the fused op (ggml_gated_delta_net_ext broadcasts the k heads)
    if (num_k_heads != num_v_heads && !cparams.rs_replay && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output;

    if (cparams.rs_replay) {
        // D171 (D148 rs_replay): replay the kept pending tokens instead of restoring a snapshot plane
        output = build_gdn_replay(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else if (!keep_intermediates) {
        auto attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);

        output                  = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        // Update the recurrent states (slot 0 only).
        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
    } else {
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

        const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
        for (int64_t t = 1; t <= n_seq_tokens; ++t) {
            const uint32_t slot = (uint32_t)(n_seq_tokens - t);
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

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.nextn_predict_layers > 0 && "Qwen35 MTP requires nextn_predict_layers > 0");
    GGML_ASSERT(cparams.nextn_layer_offset >= 0);
    GGML_ASSERT((uint32_t) cparams.nextn_layer_offset < hparams.nextn_predict_layers);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = (int) hparams.n_layer - (int) hparams.nextn_predict_layers + cparams.nextn_layer_offset;

    // the heads of this layer: with tensor parallelism it is whole and the main layers are halves
    const int64_t n_head    = hparams.n_head(il);
    const int64_t n_head_kv = hparams.n_head_kv(il);
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd, sched);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);
    res->t_mtp_tok_embd = tok_embd;

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    // The hidden input is large during MTP prefill. Keep it on the backend of
    // the consuming NextN layer so device handoff does not bounce through CPU.
    const auto & dev_h = model.dev_layer(il);
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev_h) {
            ggml_backend_sched_set_tensor_backend(sched, inp->h, backend);
            break;
        }
    }

    ggml_tensor * h_input = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn       = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_input, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    // MTP process() batches only populate the draft layer's KV cache. They do
    // not request logits or consume the layer output, so the attention body,
    // output projection, FFN, final norm and LM head are dead work.
    //
    // E315 (2026-07-15) validated this shortcut on ROCm. It was kept HIP-only
    // after the 2026-09 Vulkan f8 smoke, but that corruption came from the
    // missing f16 KV tail (E348), not from this graph. D165 M6 step 2
    // (2026-12-13, Vulkan, Qwen3.8 27B MTP n3, f8 KV): greedy texts and
    // acceptance identical on 52 prompts and at 64K context, decode +3.7-5.9%.
    // LLAMA_MTP_KV_ONLY_PROCESS=0 restores the full graph.
    static const bool kv_only_process = [] {
        const char * value = std::getenv("LLAMA_MTP_KV_ONLY_PROCESS");
        if (value != nullptr && value[0] != '\0') {
            return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                   std::strcmp(value, "off") != 0 && std::strcmp(value, "no") != 0;
        }
        return true;
    }();
    if (kv_only_process && n_outputs == 0) {
        build_attn_kv_store(inp_attn, Kcur, Vcur, il);
        res->t_embd = h_input;
        ggml_build_forward_expand(gf, h_input);
        return;
    }

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "Qwen35 MTP: missing shared head norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev_h) {
            ggml_backend_sched_set_tensor_backend(sched, cur, backend);
            break;
        }
    }
    res->t_h_nextn = cur;

    ggml_tensor * inp_out_ids = build_inp_out_ids();
    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "Qwen35 MTP: missing LM head");
    if (head_w == model.output && build_output_halves(model, cur)) {
        return;
    }
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
