#include "models.h"

#include "llama-tp.h"

// R190: Muse Glimmer 1.0 / 1.5 (Meta), a dense 30B. Three of four layers attend to a window of 2048 tokens with RoPE,
// every fourth layer attends to everything without a position encoding. Sandwich norms around attention and FFN, QK-norm,
// a sigmoid gate on the attention output.

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // only the window layers have RoPE
    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(4);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, false);

    switch (hparams.n_layer) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // R191: one RX 9070 XT reads the weights of a token in 37 ms, so cards that work in turn stay below 25 t/s
    if (llama_tp_usable(devices, params, hparams.n_layer)) {
        llama_tp_split(ml, hparams);
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab/hparams.n_tp}, 0);

    if (hparams.n_tp > 1) {
        // the first half of the output
        const int il = n_layer/2 - 1;
        layers[il].nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), {n_embd}, 0);
        layers[il].nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), {n_embd, n_vocab/2}, 0);
        output_first = llama_output_halves_tp() ? layers[il].nextn.shared_head_head : nullptr;
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // the converter stores every norm weight as w + 1
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head_k * n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // the Q-norm weight carries qk_scale_factor, the K-norm weight is one
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_muse_glimmer::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // the norms after attention and FFN have an epsilon of their own
    const float post_norm_eps = 1e-8f;
    const float kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    ggml_tensor * inp_embd = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv_iswa();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // R191: with tensor parallelism two chains, each over the halves of all layers on its device, and a large batch in parts
    // that take turns within each layer
    const int n_side       = (int) hparams.n_tp;
    const int n_layer_side = n_layer/n_side;
    const int n_part       = llama_tp_parts(hparams, cparams, ubatch);

    const int n_layer_turn = n_side > 1 ? llama_tp_turn(n_part, n_tokens, n_layer_side) : n_layer_side;

    ggml_build_forward_expand(gf, inp_embd);

    struct part {
        llm_graph_input_attn_kv_iswa * attn;
        ggml_tensor *                  pos;

        ggml_tensor * inpL = nullptr;
        ggml_tensor * res  = nullptr;  // what goes around attention or FFN
        ggml_tensor * cur  = nullptr;
    };
    struct chain {
        llama_tp_graph    tp;
        std::vector<part> parts;
    };
    std::vector<part> parts;
    std::vector<std::unique_ptr<llm_graph_input_attn_kv_iswa>> part_attn;
    for (int p = 0; p < n_part; ++p) {
        if (n_part == 1) {
            parts.push_back({ inp_attn, inp_pos });
            break;
        }
        const int64_t i0 = n_tokens* p     /n_part;
        const int64_t n  = n_tokens*(p + 1)/n_part - i0;

        part_attn.push_back(inp_attn->part(ctx0, i0, n));
        parts.push_back({ part_attn.back().get(), ggml_view_1d(ctx0, inp_pos, n, i0*inp_pos->nb[0]) });
    }

    const auto build_attention = [&](part & pt, int il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(pt.inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * attn_inp = cur;

        auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

        ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, attn_inp);
        cb(gate, "attn_gate", il);

        // the four matrices side by side, a backend can compute them together
        for (ggml_tensor * t : { Qcur, Kcur, Vcur, gate }) {
            ggml_build_forward_expand(gf, t);
        }

        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        if (hparams.is_swa(il)) {
            const float freq_base_l  = model.get_rope_freq_base (cparams, il);
            const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

            Qcur = ggml_rope_ext(ctx0, Qcur, pt.pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, pt.pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, attn_factor, beta_fast, beta_slow);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // the output matrix comes after the gate
        cur = build_attn(pt.attn, nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        cb(cur, "attn_out", il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
        cb(cur, "attn_gated", il);

        cur = build_lora_mm(layer.wo, cur);
        cb(cur, "attn_o_proj", il);
        return cur;
    };

    // residual + norm(cur)
    const auto build_residual = [&](ggml_tensor * cur, ggml_tensor * norm, ggml_tensor * res, const char * name, int il) {
        cur = ggml_mul(ctx0, ggml_rms_norm(ctx0, cur, post_norm_eps), norm);
        cb(cur, name, il);
        return ggml_add(ctx0, cur, res);
    };

    std::vector<chain> chains;
    for (int side = 0; side < n_side; ++side) {
        chains.push_back({ { ctx0, side, cparams.tp_channel }, parts });
    }

    for (int i0_turn = 0; i0_turn < n_layer_side; i0_turn += n_layer_turn)
    for (int side = 0; side < n_side; ++side) {
        const int i_node  = ggml_graph_n_nodes(gf);
        const int il_end  = (side + 1)*n_layer_side;
        const int il_turn = std::min(side*n_layer_side + i0_turn + n_layer_turn, il_end);

        auto & tp    = chains[side].tp;
        auto & parts = chains[side].parts;

        if (i0_turn == 0) {
            ggml_tensor * embd = build_norm(inp_embd, nullptr, nullptr, LLM_NORM_RMS, -1);
            cb(embd, "embd_norm", -1);

            for (int p = 0; p < n_part; ++p) {
                const int64_t i0 = n_tokens*p/n_part;
                parts[p].inpL = n_part == 1 ? embd : ggml_view_2d(ctx0, embd, n_embd, parts[p].pos->ne[0], embd->nb[1], i0*embd->nb[1]);
            }
        }

        // the order of begin() is the one of the work; the rest is computed where it is first used
        for (int il = side*n_layer_side + i0_turn; il < il_turn; ++il) {
            const auto & layer = model.layers[il];

            const bool rows = il == il_end - 1 && inp_out_ids;

            for (auto & pt : parts) {
                pt.res = pt.inpL;
                pt.cur = build_attention(pt, il);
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
                    all.cur = tp.begin(gf, all.cur);
                    cb(all.cur, "attn_sum", il);
                }
                n_cur = 1;
            }

            for (int p = 0; p < n_cur; ++p) {
                part & pt = parts[p];

                pt.res = build_residual(tp.end(pt.cur), layer.attn_post_norm, pt.res, "attn_post_norm", il);
                cb(pt.res, "ffn_inp", il);

                pt.cur = build_norm(pt.res, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
                cb(pt.cur, "ffn_norm", il);

                pt.cur = build_ffn(pt.cur,
                        layer.ffn_up,   nullptr, nullptr,
                        layer.ffn_gate, nullptr, nullptr,
                        layer.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(pt.cur, "ffn_out", il);

                if (n_side > 1) {
                    pt.cur = tp.begin(gf, pt.cur);
                    cb(pt.cur, "ffn_sum", il);
                }
            }

            for (int p = 0; p < n_cur; ++p) {
                part & pt = parts[p];

                pt.inpL = build_residual(tp.end(pt.cur), layer.ffn_post_norm, pt.res, "ffn_post_norm", il);
                pt.inpL = build_cvec(pt.inpL, il);
                cb(pt.inpL, "l_out", il);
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

        ggml_tensor * cur = build_norm(parts[0].inpL, last ? model.output_norm : half.shared_head_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        if (last) {
            res->t_embd = cur;
        }

        // lm_head
        const bool halves = n_side > 1 && output_halves(model);
        if (halves) {
            ggml_build_forward_expand(gf, cur);
            cur = build_output_half(model, cur, side);
        } else {
            cur = build_lora_mm(last ? model.output : half.shared_head_head, cur);
            if (n_side > 1) {
                cb(cur, "result_half", -1);
                cur = tp.join(gf, cur);
            }
        }

        if (last || halves) {
            const float softcap = hparams.f_final_logit_softcapping;
            if (softcap > 0.0f) {
                cur = ggml_scale(ctx0, cur, hparams.f_logit_scale/softcap);
                cur = ggml_tanh (ctx0, cur);
                cur = ggml_scale(ctx0, cur, softcap);
            } else {
                cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
            }

            if (halves) {
                set_output_half(cur, side);
            } else {
                cb(cur, "result_output", -1);
                res->t_logits = cur;

                ggml_build_forward_expand(gf, cur);
            }
        }

        if (n_side > 1) {
            llama_tp_pin(model, sched, gf, i_node, ggml_graph_n_nodes(gf), il_end - 1);
        }
    }
}
