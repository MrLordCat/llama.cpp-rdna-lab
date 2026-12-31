// NemoChonk (Mistral 5 Nano), ported from upstream src/models/nemochonk.cpp (#35028), see R177.
//
// Trunk: 3 hyper-connection streams with learned read/mix/write weights around every block.
// Mixers: gated delta product (GDP, a delta net with 3 updates per token) or multi-query attention
// (MQA, 1 KV head) restricted to the top-k cells of a per-token lightning indexer (DSA).
// Feed-forward: dense or a latent MoE with a shared expert, squared ReLU after a tanh soft clamp.
//
// The fork counts the MTP block inside n_layer. The model files come without it: the block is in a file of its own that
// the loader attaches (--shard, R184).

#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-tp.h"

#include <numeric>
#include <algorithm>

// updates of the delta net per token
static constexpr uint32_t NEMOCHONK_GDP_STEPS = 3;

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    hparams.n_layer_all = hparams.n_layer;

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    if (hparams.nextn_predict_layers > 1) {
        throw std::runtime_error("nemochonk: only one MTP block is supported");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);

    std::fill(hparams.n_ff_exp_arr.begin(), hparams.n_ff_exp_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);

    hparams.ssm_householder_count = NEMOCHONK_GDP_STEPS;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("nemochonk: unsupported router bias space '" + bias + "'");
    }
    hparams.router_bias_on_logits = bias == "logit";

    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.moe_latent_size == 0 ||
        hparams.indexer_top_k == 0 || hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0) {
        throw std::runtime_error("nemochonk: unsupported configuration");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 || hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
        throw std::runtime_error("nemochonk: invalid attention dimensions");
    }

    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
        // a layer without KV heads is a delta-net layer
        hparams.recurrent_layer_arr[il] = hparams.n_head_kv(il) == 0;
        if (!hparams.is_recr(il) && (hparams.n_head_kv(il) != 1 || hparams.n_head(il) != hparams.n_head())) {
            throw std::runtime_error(format("nemochonk: invalid attention head counts in layer %u", il));
        }
    }

    type = LLM_TYPE_UNKNOWN;

    llama_output_halves_split(ml, devices, params, hparams.n_layer);
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int     n_main   = n_layer - hparams.nextn_predict_layers;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output_first = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", 0), {n_embd, n_vocab/2}, TENSOR_NOT_REQUIRED);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, output_first ? n_vocab/2 : n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];

        // the MTP block: one plain residual instead of the streams, attention and a MoE
        const bool mtp   = i >= n_main;
        const int  flags = mtp && !ml.load_mtp ? TENSOR_SKIP : 0;
        if (mtp) {
            if (hparams.is_recr(i) || hparams.n_ff_exp_arr[i] == 0) {
                throw std::runtime_error("nemochonk: unsupported MTP block");
            }
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }
        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        const int64_t n_ff_i     = hparams.n_ff(i);
        const int64_t n_ff_exp_i = hparams.n_ff_exp_arr[i];
        if (n_ff_i == 0 && n_ff_exp_i == 0) {
            continue;
        }

        l.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);
        if (!mtp) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (n_ff_exp_i == 0) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_i}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_i, n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = n_ff_exp_i;

            if (!mtp) {
                l.hc_moe_read  = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, flags);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// R240: the routed experts read the residual from before the mixer of their layer, so a small batch starts them before it.
// Experts that are not in VRAM are then computed on the CPU while the card is busy with the mixer. LLAMA_EXPERTS_EARLY=0: behind it
static bool nemochonk_experts_early(int64_t n_tokens) {
    static const bool on = [] {
        const char * value = getenv("LLAMA_EXPERTS_EARLY");
        return value == nullptr || value[0] == '\0' || atoi(value) != 0;
    }();
    return on && n_tokens <= 32;
}

// R244: the same for a prompt batch that waits for its routing (below 8192 tokens): the missing experts are on their way while the card
// computes the mixer. A longer batch sends all experts ahead anyway, and a layer with all of its experts in VRAM has nothing to wait for.
// LLAMA_EXPERTS_EARLY_PROMPT=0: behind it
static bool nemochonk_experts_early_prompt(const llama_model & model, int64_t n_tokens, int il) {
    static const bool on = [] {
        const char * value = getenv("LLAMA_EXPERTS_EARLY_PROMPT");
        return value == nullptr || value[0] == '\0' || atoi(value) != 0;
    }();
    const ggml_tensor * up = model.layers[il].ffn_up_exps;
    return on && n_tokens > 32 && n_tokens < 8192 && il < (int) (model.hparams.n_layer - model.hparams.nextn_predict_layers) && up != nullptr &&
           up->buffer != nullptr && ggml_backend_buffer_get_type(up->buffer) != ggml_backend_dev_buffer_type(model.dev_layer(il));
}

// The norm behind the experts names their activations and their weighted outputs as sources it does not read: a backend that launches the
// sum of the experts right before its reader needs this memory until then. Not the output of up: the activations take its place
static void nemochonk_keep_experts(ggml_tensor * norm, ggml_tensor * experts) {
    ggml_tensor * mul = experts;
    while (mul != nullptr && (mul->op == GGML_OP_ADD || mul->op == GGML_OP_VIEW)) {
        mul = mul->src[0];
    }
    if (norm->op != GGML_OP_MUL || mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0]->op != GGML_OP_MUL_MAT_ID) {
        return;
    }
    norm->src[2] = mul->src[0]->src[1];
    norm->src[3] = mul;
}

// R242: a prompt convolves q, k and v of linear attention one after the other instead of joined: three joins less, a smaller buffer,
// and a backend can do each of them in one step from the matmul to the input of the delta net. Same bits. LLAMA_GDP_APART=0: joined
static bool nemochonk_gdp_apart(int64_t n_tokens, int64_t n_seqs) {
    static const bool on = [] {
        const char * value = getenv("LLAMA_GDP_APART");
        return value == nullptr || value[0] == '\0' || atoi(value) != 0;
    }();
    return on && n_tokens > 32 && n_seqs == 1;
}

// R246: a prompt mixes the streams as soon as they are written, as small batches do (R189), and reads the input of the experts there
// too: write, mix and both reads are one step of a backend, which has no need to store the streams in between. The experts then come
// before the mixer in every batch, and the output of the delta net is not in memory next to them. LLAMA_STREAMS_EARLY_PROMPT=0: as before
static bool nemochonk_streams_early_prompt(int64_t n_tokens) {
    static const bool on = [] {
        const char * value = getenv("LLAMA_STREAMS_EARLY_PROMPT");
        return value == nullptr || value[0] == '\0' || atoi(value) != 0;
    }();
    return on && n_tokens > 32;
}

// R247: with the experts in RAM or in the file all of them cross the link once per batch, 1.7 GB a layer, and that is the limit of one card.
// So where batches may be above 16384 tokens, one goes through each layer in parts of about 8192: the experts of all parts first, one after
// another from the same copy, then the rest of the layer part by part. A part needs the scratch of 8192 tokens, only the residual is as long
// as the batch. LLAMA_PROMPT_PART=N: parts of N tokens for every batch above that, 0: no parts
int64_t llama_nemochonk_part_tokens(uint32_t n_ubatch) {
    static const int64_t set = [] {
        const char * value = getenv("LLAMA_PROMPT_PART");
        return value == nullptr || value[0] == '\0' ? (int64_t) -1 : (int64_t) atoll(value);
    }();
    return set >= 0 ? set : n_ubatch > 16384 ? 8192 : 0;
}

// the matrices of the experts serve more than one part (experts: the result of build_moe_ffn)
static void nemochonk_set_part(ggml_tensor * experts, int64_t n_batch, bool more) {
    ggml_tensor * mul = experts;
    while (mul != nullptr && (mul->op == GGML_OP_ADD || mul->op == GGML_OP_VIEW)) {
        mul = mul->src[0];
    }
    GGML_ASSERT(mul != nullptr && mul->op == GGML_OP_MUL && mul->src[0]->op == GGML_OP_MUL_MAT_ID);
    ggml_tensor * down = mul->src[0];
    ggml_tensor * up   = down->src[1];
    while (up->op != GGML_OP_MUL_MAT_ID) {
        up = up->src[0];
        GGML_ASSERT(up != nullptr);
    }
    ggml_mul_mat_id_set_part(up,   (int) n_batch, more);
    ggml_mul_mat_id_set_part(down, (int) n_batch, more);
}

// the output rows of each part, counted from its first token
class llama_model_nemochonk::graph::llm_graph_input_part_rows : public llm_graph_input_i {
public:
    llm_graph_input_part_rows(const std::vector<part> & parts, uint32_t n_outputs, const llama_ubatch & ubatch) : n_tokens(ubatch.n_tokens), n_outputs(n_outputs) {
        for (const auto & p : parts) {
            first.push_back(p.t0);
        }
        first.push_back(n_tokens);
        count = counts(ubatch, n_outputs);
        ids.resize(parts.size());
    }
    virtual ~llm_graph_input_part_rows() = default;

    std::vector<int64_t> counts(const llama_ubatch & ubatch, uint32_t n_out) const {
        const size_t n = first.size() - 1;
        std::vector<int64_t> res(n, 0);
        int64_t sum = 0;
        for (size_t ip = 0; ip < n && ubatch.output != nullptr; ++ip) {
            for (int64_t i = first[ip]; i < first[ip + 1]; ++i) {
                res[ip] += ubatch.output[i] != 0;
            }
            sum += res[ip];
        }
        if (sum != (int64_t) n_out) {  // a reserve, or all rows
            int64_t rest = n_out;
            for (size_t ip = n; ip-- > 0;) {
                res[ip] = std::min(rest, first[ip + 1] - first[ip]);
                rest   -= res[ip];
            }
        }
        return res;
    }

    void set_input(const llama_ubatch * ubatch) override {
        for (size_t ip = 0; ip < ids.size(); ++ip) {
            if (ids[ip] == nullptr || count[ip] == 0) {
                continue;
            }
            GGML_ASSERT(ggml_backend_buffer_is_host(ids[ip]->buffer));
            int32_t * data = (int32_t *) ids[ip]->data;
            const bool all = count[ip] == first[ip + 1] - first[ip];
            int64_t n = 0;
            for (int64_t i = first[ip]; i < first[ip + 1]; ++i) {
                if (all || ubatch->output[i]) {
                    data[n++] = (int32_t) (i - first[ip]);
                }
            }
            GGML_ASSERT(n == count[ip]);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == n_tokens && params.n_outputs == n_outputs && counts(params.ubatch, n_outputs) == count;
    }

    const uint32_t             n_tokens;
    const uint32_t             n_outputs;
    std::vector<int64_t>       first;  // token of each part, and the end
    std::vector<int64_t>       count;
    std::vector<ggml_tensor *> ids;    // I32 [count]
};

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        build_mtp();
        return;
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int     n_main   = n_layer - hparams.nextn_predict_layers;
    // the MTP block reads the final hidden state of every row, not only of the output rows
    const bool nextn_all_rows = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    // R189: a small batch mixes the streams for the next write as soon as they are written, before the block between the two
    // writes. A backend can then do write, mix and read in one step. R246: a prompt too
    const bool streams_prompt = nemochonk_streams_early_prompt(n_tokens);
    const bool mix_early      = n_tokens <= 32 || streams_prompt;

    // R247: a slice of attention and a tile of the matrix kernels (1024 tokens) do not cross the border of two parts. A rest is computed by
    // other kernels, so this way the parts give the bits of the whole batch. The last part takes the rest along: a part of a few tokens
    // would be built like a decode batch. No part is longer than the ones of a full batch, which the buffers are reserved for
    std::vector<int64_t> part_len = { n_tokens };
    {
        const int64_t len   = llama_nemochonk_part_tokens(cparams.n_ubatch);
        const int64_t chunk = llama_dsa_chunk_tokens(cparams.n_ctx_seq);
        const bool    rs_ok = !cparams.rs_replay || (nemochonk_gdp_apart(len, 1) && cparams.n_rs_seq < 1024);
        if (len > 0 && n_tokens > len && chunk > 0 && len >= 2*chunk && streams_prompt && ubatch.n_seqs == 1 && rs_ok && cparams.flash_attn && cparams.causal_attn) {
            const int64_t unit  = std::lcm(chunk, (int64_t) 1024);
            const int64_t units = n_tokens/unit;
            const int64_t n     = std::min((n_tokens + len - 1)/len, units);
            if (n > 1) {
                part_len.clear();
                for (int64_t ip = 0; ip < n; ++ip) {
                    part_len.push_back((units/n + (ip < units % n ? 1 : 0))*unit);
                }
                part_len.back() += n_tokens % unit;
            }
        }
    }
    for (int64_t t0 = 0; const int64_t nt : part_len) {
        part p;
        p.t0 = t0;
        p.nt = nt;
        parts.push_back(p);
        t0 += nt;
    }
    const bool divided = parts.size() > 1;

    // the output rows: of the batch, or of each part
    ggml_tensor * inp_out_ids = divided && !nextn_all_rows ? nullptr : build_inp_out_ids();
    if (!inp_out_ids && divided) {
        auto rows = std::make_unique<llm_graph_input_part_rows>(parts, n_outputs, ubatch);
        for (size_t ip = 0; ip < parts.size(); ++ip) {
            if (rows->count[ip] > 0 || ip + 1 == parts.size()) {
                rows->ids[ip] = parts[ip].out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, rows->count[ip]);
                ggml_set_input(rows->ids[ip]);
            }
        }
        res->add_input(std::move(rows));
    }

    // the residual: [n_stream, n_embd*nt], every stream starts as the embedding
    for (auto & p : parts) {
        ggml_tensor * e = divided ? ggml_view_2d(ctx0, inpL, n_embd, p.nt, inpL->nb[1], p.t0*inpL->nb[1]) : inpL;
        p.streams = ggml_repeat_4d(ctx0,
                ggml_reshape_2d(ctx0, e, 1, n_embd*p.nt), n_stream, n_embd*p.nt, 1, 1);
        cb(p.streams, "hc_init", -1);
    }

    auto read = [&](const part & p, ggml_tensor * weights, ggml_tensor * norm, int il) {
        ggml_tensor * sum = build_lora_mm(weights, p.streams);
        sum = ggml_reshape_2d(ctx0, sum, n_embd, p.streams->ne[1]/n_embd);
        return build_norm(sum, norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](part & p, ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_tensor * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        ggml_tensor * u = ggml_reshape_2d(ctx0, update,  1, p.streams->ne[1]);
        p.streams = ggml_add(ctx0, p.mixed ? p.mixed : build_lora_mm(mix, p.streams), build_lora_mm(w, u));
        p.update  = update;
    };
    auto mix_now = [&](const part & p, ggml_tensor * mix) -> ggml_tensor * {
        if (!mix_early) {
            return nullptr;
        }
        ggml_tensor * mixed = build_lora_mm(mix, p.streams);
        ggml_build_forward_expand(gf, mixed);
        return mixed;
    };

    // R242: in a prompt the input x of the next block names the last update and the streams, which it was made of, as sources it does not
    // read. So their memory is not given to x or to the mixed streams, and a backend can do write, mix, read and norm in one step. Not
    // across devices: a source on the other one would be copied
    const auto hold = [&](const part & p, ggml_tensor * x, int il_from, int il_to) {
        if (n_tokens > 32 && p.update != nullptr && x->op == GGML_OP_MUL && (il_from == il_to || model.dev_layer(il_from) == model.dev_layer(il_to))) {
            x->src[2] = p.update;
            x->src[3] = p.streams;
        }
    };

    const bool experts_early = nemochonk_experts_early(n_tokens);

    for (int il = 0; il < n_main; ++il) {
        const auto & l = model.layers[il];
        const bool per_output = il == n_main - 1 && (divided || inp_out_ids) && !nextn_all_rows;

        for (auto & p : parts) {
            p.mixed = per_output ? nullptr : mix_now(p, l.hc_attn_mix);

            p.cur = read(p, l.hc_attn_read, l.attn_norm, il);
            cb(p.cur, "attn_norm", il);
            hold(p, p.cur, il - 1, il);

            // the routed experts read the residual from before the mixer
            p.routed = l.hc_moe_read ? read(p, l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;

            ggml_build_forward_expand(gf, p.cur);
            if (p.routed && streams_prompt) {
                hold(p, p.routed, il - 1, il);
                ggml_build_forward_expand(gf, p.routed);
            }
            p.update = nullptr;

            p.experts = nullptr;
            if (p.routed && !per_output && (experts_early || streams_prompt || nemochonk_experts_early_prompt(model, n_tokens, il))) {
                p.experts = build_experts(p.routed, il);
                if (divided && loras->empty()) {  // an adapter puts matrices of its own between them: then every part copies the experts
                    nemochonk_set_part(p.experts, n_tokens, &p != &parts.back());
                }
            }
        }

        for (size_t ip = 0; ip < parts.size(); ++ip) {
            part & p = parts[ip];
            ggml_tensor * cur = p.cur;
            if (hparams.is_recr(il)) {
                cur = build_gdp(inp->get_recr(), cur, il, ip);
            } else {
                cur = build_mqa(inp, cur, il, ip);
            }
            cb(cur, "attn_out", il);

            if (per_output) {
                ggml_tensor * ids = divided ? p.out_ids : inp_out_ids;
                if (ids == nullptr) {
                    continue;  // only its states and cells are needed
                }
                // everything below is per token
                cur       = ggml_get_rows(ctx0, cur, ids);
                p.streams = ggml_reshape_2d(ctx0, p.streams, n_stream*n_embd, p.nt);
                p.streams = ggml_get_rows(ctx0, p.streams, ids);
                p.streams = ggml_reshape_2d(ctx0, p.streams, n_stream, n_embd*p.streams->ne[1]);
                if (p.routed) {
                    p.routed = ggml_get_rows(ctx0, p.routed, ids);
                }
            }

            write(p, l.hc_attn_mix, l.hc_attn_write, cur);

            if (l.ffn_norm) {
                p.mixed = mix_now(p, l.hc_ffn_mix);
                cur     = read(p, l.hc_ffn_read, l.ffn_norm, il);
                cb(cur, "ffn_norm", il);
                hold(p, cur, il, il);
                p.update = nullptr;
                if (mix_early) {
                    ggml_build_forward_expand(gf, cur);
                }

                if (p.routed) {
                    cur = build_moe(cur, p.experts ? p.experts : build_experts(p.routed, il), il);
                } else {
                    cur = build_ffn(cur,
                            l.ffn_up,   nullptr, nullptr,
                            nullptr,    nullptr, nullptr,
                            l.ffn_down, nullptr, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
                }
                cb(cur, "ffn_out", il);

                write(p, l.hc_ffn_mix, l.hc_ffn_write, cur);
            }
            cb(p.streams, "l_out", il);
            if (divided) {
                // this part up to its last block, then the next one. The write goes with the reads of the next layer, unless that is on
                // the other device
                const bool border = il + 1 < n_main && model.dev_layer(il) != model.dev_layer(il + 1);
                ggml_build_forward_expand(gf, border ? p.streams : p.update);
            }
        }
    }

    // R247: one batch again, of the output rows or of all
    ggml_tensor * cur = nullptr;
    for (auto & p : parts) {
        if (divided && !nextn_all_rows && p.out_ids == nullptr) {
            continue;
        }
        ggml_tensor * x = read(p, model.hc_head_read, model.output_norm, -1);
        cur = cur ? ggml_concat(ctx0, cur, x, 1) : x;
    }
    if (cparams.embeddings_nextn) {
        cb(cur, "h_nextn", -1);
        res->t_h_nextn = cur;
        if (nextn_all_rows && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (build_output_halves(model, cur)) {
        return;
    }

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// R184: LLAMA_MTP_KV_ONLY_PROCESS as in qwen4exp and qwen35 (default on, 0 = the full graph for catch-up batches too)
static bool nemochonk_mtp_kv_only() {
    static const bool on = [] {
        const char * value = getenv("LLAMA_MTP_KV_ONLY_PROCESS");
        return value == nullptr || value[0] == '\0' || atoi(value) != 0;
    }();
    return on;
}

// The draft head, layer n_layer - 1: h is the final hidden state of the trunk (after hc_head_read and output_norm) or,
// from the second draft token on, the head's own normalized output. It has one plain residual and its own KV and
// indexer cache; the draft memory holds nothing else.
void llama_model_nemochonk::graph::build_mtp() {
    const int il = n_layer - 1;
    const auto & l = model.layers[il];
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && l.nextn.eh_proj && "load the model with its MTP block");

    auto inp_h = std::make_unique<llm_graph_input_embd_h>(n_embd, sched);

    inp_h->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_h->tokens);
    inp_h->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp_h->embd);

    ggml_tensor * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, inp_h->tokens) : inp_h->embd;
    cb(e, "mtp_tok_embd", il);
    res->t_mtp_tok_embd = e;

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");
    inp_h->h = h;

    // the h rows land on the block's device: the device handoff copies into them
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == model.dev_layer(il)) {
            ggml_backend_sched_set_tensor_backend(sched, h, backend);
            break;
        }
    }
    res->add_input(std::move(inp_h));

    auto * inp = build_inp_mem_hybrid();
    // no recurrent layer, but set_input still fills its s_copy input
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    ggml_tensor * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);

    // a catch-up batch asks for no outputs, and a masked context reads h_nextn of the output rows only: nothing past
    // the cache writes is read
    if (nemochonk_mtp_kv_only() && n_outputs == 0 && cparams.embeddings_nextn_masked && !cparams.embeddings) {
        build_mqa_kv_store(inp, cur, il);
        return;
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const bool only_outputs = cparams.embeddings_nextn_masked && inp_out_ids;
    if (only_outputs) {
        x = ggml_get_rows(ctx0, x, inp_out_ids);
    }
    ggml_tensor * routed  = build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * experts = nullptr;
    if (nemochonk_experts_early(n_tokens)) {
        ggml_build_forward_expand(gf, cur);
        experts = build_experts(routed, il);
    }

    cur = build_mqa(inp, cur, il);
    cb(cur, "attn_out", il);

    if (only_outputs) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    ggml_tensor * residual = ggml_add(ctx0, x, cur);
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "ffn_norm", il);
    if (!experts) {
        experts = build_experts(routed, il);
    }
    cur = ggml_add(ctx0, residual, build_moe(cur, experts, il));
    cb(cur, "ffn_out", il);

    cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "h_nextn", il);
    res->t_h_nextn = cur;
    if (!cparams.embeddings_nextn_masked && inp_out_ids) {
        ggml_build_forward_expand(gf, cur);
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (build_output_halves(model, cur)) {
        return;
    }

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// the Hadamard rotation of a quantized K/V cache, as in llm_graph_context::build_attn
static ggml_tensor * nemochonk_rotate(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_mul_mat(ctx, rot, ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n));
    return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

// the cache writes of build_mqa alone
void llama_model_nemochonk::graph::build_mqa_kv_store(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * inp_attn = inp->get_attn();
    const auto * mctx_cur = inp_attn->mctx;

    build_dsa_prep(inp, x, il, /*store_only=*/ true);

    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);
    if (inp_attn->self_k_rot) {
        k = nemochonk_rotate(ctx0, k, inp_attn->self_k_rot);
    }
    if (inp_attn->self_v_rot) {
        v = nemochonk_rotate(ctx0, v, inp_attn->self_v_rot);
    }
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, inp_attn->get_v_idxs(), il));
    if (ggml_tensor * k_scale = mctx_cur->cpy_k_scale(ctx0, k, inp_attn->get_k_idxs(), il)) {
        ggml_build_forward_expand(gf, k_scale);
    }
}

// the scores of a slice are n_kv x chunk f32 and the selection half of that: 384 + 192 MiB for 1024 tokens at 98K cells.
// Past that context the slice gets shorter instead of the compute buffer larger
int64_t llama_dsa_chunk_tokens(uint32_t n_ctx_seq) {
    const int64_t chunk = llama_qsa_chunk_tokens();
    const char *  env   = getenv("LLAMA_QSA_CHUNK");
    if (env != nullptr && env[0] != '\0') {
        return chunk;
    }
    int64_t fit = (int64_t) 1024*98304/std::max<int64_t>(1, n_ctx_seq)/128*128;
    if (fit == 896 || fit == 640) {
        fit -= 128;  // R247: whole slices and tiles of 1024 tokens meet every 1024 or 3072 tokens then, not every 7168 or 5120
    }
    return std::min(chunk, std::max<int64_t>(128, fit));
}

// the cells of a part of the batch. Views of the host input, one per part for all layers: each one is a copy per device
ggml_tensor * llama_model_nemochonk::graph::part_k_idxs(llm_graph_input_attn_kv * inp, size_t ip) {
    ggml_tensor * all = inp->get_k_idxs();
    if (parts.size() < 2) {
        return all;
    }
    part & p = parts[ip];
    if (p.k_idxs == nullptr) {
        GGML_ASSERT(all->ne[0] == n_tokens);
        p.k_idxs = ggml_view_1d(ctx0, all, p.nt, p.t0*ggml_element_size(all));
    }
    return p.k_idxs;
}

ggml_tensor * llama_model_nemochonk::graph::part_v_idxs(llm_graph_input_attn_kv * inp, size_t ip) {
    ggml_tensor * all = inp->get_v_idxs();
    if (parts.size() < 2) {
        return all;
    }
    part & p = parts[ip];
    if (p.v_idxs == nullptr) {
        GGML_ASSERT(all->ne[0] == n_tokens && "the parts of a prompt need flash attention");
        p.v_idxs = ggml_view_1d(ctx0, all, p.nt, p.t0*ggml_element_size(all));
    }
    return p.v_idxs;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, size_t ip) {
    const auto & l = model.layers[il];
    const int64_t n_tokens = x->ne[1];  // of the part

    const dsa_prep p = build_dsa_prep(inp, x, il, false, ip);
    const int64_t chunk = llama_dsa_chunk_tokens(cparams.n_ctx_seq);
    const bool chunked  = p.q && chunk > 0 && n_tokens > chunk && p.keys->ne[3] == 1;
    GGML_ASSERT(chunked || parts.size() < 2);
    ggml_tensor * mask  = p.q && !chunked ? build_dsa_sel(p, p.q, p.weights, p.mask, il) : nullptr;

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k));
    if (chunked) {
        return build_lora_mm(l.wo, build_mqa_chunked(inp->get_attn(), p, q, k, v, kq_scale, chunk, il, ip));
    }
    return build_attn(inp->get_attn(), l.wo, nullptr, nullptr,
            q, k, v, nullptr, nullptr, nullptr, kq_scale, il, mask);
}

// R177: selection and attention in slices of `chunk` queries, as build_attn_qsa_chunked of qwen4exp: the compute
// buffer holds the scores and the mask of one slice (n_kv x chunk) instead of the ubatch. Expanded slice by slice,
// so that the allocator reuses the memory of the previous one.
ggml_tensor * llama_model_nemochonk::graph::build_mqa_chunked(llm_graph_input_attn_kv * inp, const dsa_prep & p,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur, float kq_scale, int64_t chunk, int il, size_t ip) {
    const int64_t n_tokens = q_cur->ne[2];  // of the part
    const int64_t first    = parts.size() < 2 ? 0 : parts[ip].t0;
    if (inp->self_k_rot) {
        q_cur = nemochonk_rotate(ctx0, q_cur, inp->self_k_rot);
        k_cur = nemochonk_rotate(ctx0, k_cur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        v_cur = nemochonk_rotate(ctx0, v_cur, inp->self_v_rot);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, k_cur, part_k_idxs(inp, ip), il));
    ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, v_cur, part_v_idxs(inp, ip), il));

    ggml_tensor * k = inp->mctx->get_k(ctx0, il);
    ggml_tensor * v = inp->mctx->get_v(ctx0, il);

    // the ranges are small, so each layer slices a copy on its own device: a view of the host input would be one more
    // input of the scheduler split per slice, and those are limited
    ggml_tensor * range = p.mask->type == GGML_TYPE_I32 ? ggml_cont(ctx0, p.mask) : nullptr;

    // R243: a slice has read its queries, so its output takes their place. Joining the slices one by one copied all of them before
    // each time, 19 ms per layer at 16384 tokens. A chain: each slice reads the result of the last one, so the memory is freed in time
    const bool over_q = n_embd_head_v == n_embd_head_k && q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur);
    ggml_tensor * out = nullptr;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        const int64_t nt = std::min<int64_t>(chunk, n_tokens - t0);
        const size_t  is = (first + t0)/chunk;
        if (!range && mask_slices.size() <= is) {
            mask_slices.push_back(ggml_view_2d(ctx0, p.mask, p.mask->ne[0], nt, p.mask->nb[1], (first + t0)*p.mask->nb[1]));
        }
        ggml_tensor * m     = range ? ggml_view_2d(ctx0, range, 2, nt, range->nb[1], (first + t0)*range->nb[1]) : mask_slices[is];
        ggml_tensor * q_idx = ggml_view_3d(ctx0, p.q, p.q->ne[0], p.q->ne[1], nt, p.q->nb[1], p.q->nb[2], t0*p.q->nb[2]);
        ggml_tensor * w     = ggml_view_2d(ctx0, p.weights, p.weights->ne[0], nt, p.weights->nb[1], t0*p.weights->nb[1]);
        ggml_tensor * sel   = build_dsa_sel(p, q_idx, w, m, il);

        ggml_tensor * q = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], nt, q_cur->nb[1], q_cur->nb[2], t0*q_cur->nb[2]);
        ggml_tensor * o = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, kq_scale, il);
        if (over_q) {
            q_cur = ggml_set_2d_inplace(ctx0, q_cur, o, q_cur->nb[2], t0*q_cur->nb[2]);
            ggml_build_forward_expand(gf, q_cur);
            continue;
        }
        out = out ? ggml_concat(ctx0, out, o, 1) : o;
        ggml_build_forward_expand(gf, out);
    }
    if (over_q) {
        out = ggml_reshape_2d(ctx0, q_cur, q_cur->ne[0]*q_cur->ne[1], n_tokens);
    }
    cb(out, "kqv_out", il);

    return inp->self_v_rot ? nemochonk_rotate(ctx0, out, inp->self_v_rot) : out;
}

// R177: which cells each token of the ubatch may see, as (first cell, count). The dense mask [n_kv, n_tokens] is f32 in
// pinned host memory and once more on every device: 3 GiB each at 98K cells and 8192 tokens, filled and uploaded per
// ubatch. The selection only needs it to rule out later cells, and in a cache with one sequence these are the tail.
class llm_graph_input_dsa_range : public llm_graph_input_i {
public:
    explicit llm_graph_input_dsa_range(const llama_kv_cache_context * mctx) : mctx(mctx), n_kv(mctx->get_n_kv()) {}
    virtual ~llm_graph_input_dsa_range() = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ggml_backend_buffer_is_host(range->buffer));
        GGML_ASSERT(mctx->get_visible_ranges((int32_t *) range->data, n_kv, ubatch));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return range->ne[1] == params.ubatch.n_tokens && mctx->get_n_kv() == n_kv &&
               mctx->get_visible_ranges(nullptr, n_kv, &params.ubatch);
    }

    ggml_tensor * range = nullptr;  // I32 [2, n_tokens]

    const llama_kv_cache_context * mctx;
    const uint32_t n_kv;
};

// nullptr: the dense mask is needed, or cheaper
ggml_tensor * llama_model_nemochonk::graph::build_inp_dsa_range(const llama_kv_cache_context * mctx_attn) {
    if (dsa_range != nullptr) {
        return dsa_range;
    }
    // a decode step keeps its one dense row
    if (n_tokens < 32 || !cparams.causal_attn || !mctx_attn->get_visible_ranges(nullptr, mctx_attn->get_n_kv(), &ubatch)) {
        return nullptr;
    }
    auto inp = std::make_unique<llm_graph_input_dsa_range>(mctx_attn);
    inp->range = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens);
    ggml_set_input(inp->range);
    cb(inp->range, "dsa_range", -1);
    dsa_range = inp->range;
    res->add_input(std::move(inp));
    return dsa_range;
}

// stores the indexer keys of the ubatch and computes its queries and head weights
llama_model_nemochonk::graph::dsa_prep llama_model_nemochonk::graph::build_dsa_prep(
        llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, bool store_only, size_t ip) {
    const auto & l = model.layers[il];
    const int64_t n_tokens = x->ne[1];  // of the part

    // nemochonk always runs on llama_memory_hybrid_idx, so this downcast is total
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    GGML_ASSERT(cache != nullptr);
    auto * inp_attn = inp->get_attn();

    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    ggml_tensor * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, part_k_idxs(inp_attn, ip), il));

    if (store_only || cache->get_n_kv() <= hparams.indexer_top_k) {
        return {};
    }

    ggml_tensor * keys = cache->get_k(ctx0, il);
    const int64_t n_strm = keys->ne[3];
    const int64_t n_tps  = n_tokens/n_strm;

    ggml_tensor * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, n_tps, n_strm);

    ggml_tensor * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, n_tps, 1, n_strm);

    if (ggml_tensor * range = n_strm == 1 ? build_inp_dsa_range(inp_attn->mctx) : nullptr) {
        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, keys->ne[2]), 0.0f);
        if (cparams.flash_attn) {
            keep = ggml_cast(ctx0, keep, GGML_TYPE_F16);
        }
        return { q, weights, keys, range, keep };
    }

    return { q, weights, keys, inp_attn->get_kq_mask(), nullptr };
}

// keeps the indexer_top_k best cells of each query's mask row
ggml_tensor * llama_model_nemochonk::graph::build_dsa_sel(
        const dsa_prep & p, ggml_tensor * q, ggml_tensor * weights, ggml_tensor * mask, int il) {
    if (p.keep) {
        // the score of a cell outside the range is -inf, and such a pick is dropped
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q, p.keys, weights, mask);
        cb(score, "indexer_score", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, hparams.indexer_top_k);
        cb(top_k, "indexer_top_k", il);

        ggml_tensor * sel = ggml_top_k_mask(ctx0, p.keep, top_k, score, nullptr, nullptr);
        cb(sel, "indexer_sel", il);

        return sel;
    }

    ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, p.keys, weights, mask_f16);
    cb(score, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, score, hparams.indexer_top_k);
    cb(top_k, "indexer_top_k", il);

    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], mask->ne[1], mask->ne[2], mask->ne[3]);

    ggml_tensor * sel = ggml_top_k_mask(ctx0, mask, top_k, nullptr, nullptr, nullptr);
    cb(sel, "indexer_sel", il);

    return sel;
}

// the weighted sum of the routed experts, in the latent width. In the graph when this returns
ggml_tensor * llama_model_nemochonk::graph::build_experts(ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    // the router reads the full width, the experts the latent projection
    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, routed);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, routed);
    return build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * experts, int il) {
    const auto & l = model.layers[il];

    ggml_tensor * latent = build_norm(experts, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    if (experts->ne[1] == n_tokens && nemochonk_experts_early_prompt(model, n_tokens, il)) {
        nemochonk_keep_experts(latent, experts);
    }
    latent = build_lora_mm(l.ffn_latent_up, latent);
    cb(latent, "ffn_moe_latent_up", il);

    ggml_tensor * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
    cb(shared, "ffn_shexp", il);

    return ggml_add(ctx0, shared, latent);
}

// gated delta product: every token decays the state once, applies r delta-net updates and reads after the
// last one. Mapped onto the delta-net op as r steps per token, with the values padded from 64 to 128 rows.
// R247: a part behind the first one starts from the states that the part before it has just stored in the cell of the batch
ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il, size_t ip) {
    const auto & l = model.layers[il];
    const auto * mctx_cur = inp->mctx;

    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t n_tokens = x->ne[1];  // of the part
    const int64_t s = ubatch.n_seqs;
    const int64_t t = n_tokens/s;

    const int64_t n_ch   = h*(d + r*(d + v));
    const int64_t n_hist = hparams.ssm_d_conv - 1;

    GGML_ASSERT(s != 0 && ubatch.equal_seqs() && t*s == n_tokens && (parts.size() < 2 || s == 1));
    GGML_ASSERT(n_hist*n_ch == (int64_t) hparams.n_embd_r());

    const auto kv_head = mctx_cur->get_head();
    const auto states  = [&](ggml_tensor * all, int64_t size) {
        return ip == 0 ? build_rs(inp, all, size, s) : ggml_view_2d(ctx0, all, size, s, all->nb[1], kv_head*all->nb[1]);
    };

    // R189: in a small batch the matmuls that feed the small operations run first, so that these operations are neighbours and a
    // backend can merge them. Prompts keep the order that needs less memory.
    // R234: all six next to each other, for a backend that computes neighbours with one activation in one launch
    ggml_tensor * beta  = build_lora_mm(l.ssm_beta, x);
    ggml_tensor * alpha = build_lora_mm(l.ssm_alpha, x);
    ggml_tensor * gate  = build_lora_mm(l.wqkv_gate, x);
    ggml_tensor * mm_q  = build_lora_mm(l.wq, x);
    ggml_tensor * mm_k  = build_lora_mm(l.wk, x);
    ggml_tensor * mm_v  = build_lora_mm(l.wv, x);
    if (n_tokens <= 32) {
        for (ggml_tensor * t : { beta, alpha, gate, mm_q, mm_k, mm_v }) {
            ggml_build_forward_expand(gf, t);
        }
    }
    alpha = ggml_add(ctx0, alpha, l.ssm_dt_b);

    // x * rsqrt(sum(x*x) + eps), as in qwen4exp
    auto l2_norm = [&](ggml_tensor * a) {
        const float n = (float) a->ne[0];
        return ggml_scale(ctx0, ggml_rms_norm(ctx0, a, 1e-6f/n), 1.0f/sqrtf(n));
    };

    ggml_tensor * conv_all = mctx_cur->get_r_l(il);

    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * u = nullptr;

    const bool apart = nemochonk_gdp_apart(t, s) && !(cparams.rs_replay && llama_rs_replay_keep(cparams.n_rs_seq, t, s, n_outputs));
    if (apart) {
        const size_t esz = ggml_element_size(conv_all);
        // the kept columns, [n_hist, n_ch]. With a replay the rows of the cache are columns, and the pending ones lie behind the window
        ggml_tensor * win = nullptr;
        if (cparams.rs_replay) {
            ggml_tensor * rows = states(conv_all, conv_all->ne[0]);
            win = ggml_view_2d(ctx0, rows, n_ch, conv_all->ne[0]/n_ch, n_ch*esz, 0);
            win = inp->rep_active && ip == 0 ? ggml_get_rows(ctx0, win, inp->rep_cols_r) : ggml_view_2d(ctx0, win, n_ch, n_hist, n_ch*esz, 0);
            win = ggml_cont(ctx0, ggml_transpose(ctx0, win));
            ggml_build_forward_expand(gf, win);
        } else {
            win = ggml_reshape_2d(ctx0, states(conv_all, hparams.n_embd_r()), n_hist, n_ch);
        }
        int64_t c0 = 0;
        const auto conv = [&](ggml_tensor * m, int64_t width) {
            const int64_t c = m->ne[0];
            ggml_tensor * in = ggml_concat(ctx0, ggml_view_2d(ctx0, win, n_hist, c, win->nb[1], c0*win->nb[1]), ggml_transpose(ctx0, m), 0);
            cb(in, "conv_input", il);
            ggml_tensor * w = ggml_view_2d(ctx0, l.ssm_conv1d, l.ssm_conv1d->ne[0], c, l.ssm_conv1d->nb[1], c0*l.ssm_conv1d->nb[1]);
            ggml_tensor * y = ggml_silu(ctx0, ggml_ssm_conv(ctx0, in, w));
            cb(y, "conv_output_silu", il);
            return ggml_reshape_4d(ctx0, y, width, h, c/(width*h), n_tokens);
        };
        // y in front of the new kept columns: they replace the ones it reads, and m, which y must not be written over, lives until then
        const auto keep = [&](ggml_tensor * m, ggml_tensor * y) {
            const int64_t c = m->ne[0];
            ggml_build_forward_expand(gf, y);
            ggml_tensor * tail = ggml_view_2d(ctx0, m, c, n_hist, m->nb[1], (t - n_hist)*m->nb[1]);
            const size_t  at   = kv_head*conv_all->nb[1];
            ggml_build_forward_expand(gf, cparams.rs_replay ?
                    ggml_cpy(ctx0, tail, ggml_view_2d(ctx0, conv_all, c, n_hist, n_ch*esz, at + c0*esz)) :
                    ggml_cpy(ctx0, ggml_transpose(ctx0, tail), ggml_view_2d(ctx0, conv_all, n_hist, c, n_hist*esz, at + c0*n_hist*esz)));
            c0 += c;
            return y;
        };
        q = keep(mm_q, ggml_pad_ext(ctx0, l2_norm(conv(mm_q, d)), 0, 0, 0, 0, r - 1, 0, 0, 0));
        k = keep(mm_k, l2_norm(conv(mm_k, d)));
        u = keep(mm_v, ggml_pad(ctx0, conv(mm_v, v), d - v, 0, 0, 0));
        GGML_ASSERT(c0 == n_ch);
    } else {
    ggml_tensor * qkv = ggml_concat(ctx0, mm_q, mm_k, 0);
    qkv = ggml_concat(ctx0, qkv, mm_v, 0);
    if (n_tokens <= 32) {
        ggml_build_forward_expand(gf, qkv);
    }
    qkv = ggml_reshape_3d(ctx0, qkv, n_ch, t, s);
    cb(qkv, "qkv_mixed", il);

    // causal convolution over the kept columns and the new ones
    ggml_tensor * conv_in = nullptr;
    if (cparams.rs_replay) {
        // the kept pending columns of the last ubatch lie behind the committed window
        conv_in = build_conv_state_replay_at(inp, conv_all, qkv, n_hist, n_ch, /*row_offset =*/ 0, inp->rep_cols_r, il);
    } else {
        ggml_tensor * hist = states(conv_all, hparams.n_embd_r());
        hist = ggml_reshape_3d(ctx0, hist, n_hist, n_ch, s);
        conv_in = ggml_concat(ctx0, hist, ggml_transpose(ctx0, qkv), 0);
        cb(conv_in, "conv_input", il);

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_in, n_hist, n_ch, s, conv_in->nb[1], conv_in->nb[2],
                ggml_row_size(conv_in->type, conv_in->ne[0] - n_hist));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail,
                ggml_view_2d(ctx0, conv_all, hparams.n_embd_r(), s, conv_all->nb[1], kv_head*conv_all->nb[1])));
    }

    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_in, l.ssm_conv1d));
    cb(mixed, "conv_output_silu", il);

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    q = l2_norm(part(0,   d, 1));
    k = l2_norm(part(h*d, d, r));
    u = part(h*d*(1 + r), v, r);
    }

    beta = ggml_sigmoid(ctx0, beta);
    ggml_tensor * g = ggml_softplus(ctx0, alpha);
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    cb(beta, "beta_sigmoid", il);
    cb(g, "gate", il);

    // decay on the first update, read on the last one
    if (!apart) {
        q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    }
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);
    // the delta-net op expects a square state
    if (!apart) {
        u = ggml_pad(ctx0, u, d - v, 0, 0, 0);
    }

    ggml_tensor * state_all = mctx_cur->get_s_l(il);
    ggml_tensor * state     = states(state_all, hparams.n_embd_s());
    state = ggml_reshape_4d(ctx0, state, d, d, h, s);

    q    = ggml_reshape_4d(ctx0, q,    d, h, t*r, s);
    k    = ggml_reshape_4d(ctx0, k,    d, h, t*r, s);
    u    = ggml_reshape_4d(ctx0, u,    d, h, t*r, s);
    g    = ggml_reshape_4d(ctx0, g,    1, h, t*r, s);
    beta = ggml_reshape_4d(ctx0, beta, 1, h, t*r, s);

    ggml_tensor * out = nullptr;
    if (cparams.rs_replay && ip == 0) {
        out = build_gdn_replay(inp, state_all, q, k, u, g, beta, state, il);
    } else {
        // R247: nothing is pending behind the first part, so the others need no replay
        auto res_gdn = cparams.rs_replay ? build_delta_net_fused(q, k, u, g, beta, state, il) : build_delta_net(q, k, u, g, beta, state, il);

        out                     = res_gdn.first;
        ggml_tensor * new_state = res_gdn.second;
        cb(out, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
                ggml_view_2d(ctx0, state_all, hparams.n_embd_s(), s, state_all->nb[1], kv_head*state_all->nb[1])));
    }

    GGML_ASSERT(ggml_is_contiguous(out) || s == 1);
    // R245: q and g are padded to r updates, u to d columns, and the view below reads neither the other updates nor the other columns
    if (out->view_src != nullptr && out->view_src->op == GGML_OP_GATED_DELTA_NET) {
        ggml_gated_delta_net_set_steps(out->view_src, r, v);
    }
    if (nemochonk_streams_early_prompt(n_tokens)) {
        // R246: the gate behind the delta net and in front of the small operations, which are neighbours then (R189)
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, gate);
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    cb(out, "attn_out_norm", il);

    return build_lora_mm(l.wo, out);
}
