#include "llama-tp.h"

#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model-loader.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

static bool two_devices_usable(const char * name, const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer) {
    const char * env = getenv(name);
    if (env == nullptr || atoi(env) == 0) {
        return false;
    }

    std::string why;
    if (devices.size() != 2) {
        why = format("it needs two devices, not %zu", devices.size());
    } else if (params.split_mode != LLAMA_SPLIT_MODE_LAYER) {
        why = "it needs --split-mode layer";
    } else if (params.n_gpu_layers >= 0 && params.n_gpu_layers <= (int32_t) n_layer) {
        why = "every layer has to be on the devices";
    } else if (params.tensor_buft_overrides != nullptr && params.tensor_buft_overrides[0].pattern != nullptr) {
        why = "tensors are placed by hand (-ot)";
    } else {
        ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        ggml_tensor * op = ggml_xchg(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 1), GGML_XCHG_SUM, 0, 0, 0, 1);
        for (const auto & d : devices) {
            if (!ggml_backend_dev_supports_op(d.dev, op)) {
                why = format("%s cannot exchange with another device", ggml_backend_dev_name(d.dev));
            }
        }
    }
    if (!why.empty()) {
        LLAMA_LOG_WARN("%s: %s=1 is ignored: %s\n", __func__, name, why.c_str());
        return false;
    }
    return true;
}

bool llama_tp_usable(const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer) {
    return two_devices_usable("LLAMA_TP", devices, params, n_layer);
}

void llama_output_halves_split(llama_model_loader & ml, const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer) {
    const std::string name = "output.weight";
    const auto * w = ml.get_weight(name.c_str());
    if (w == nullptr || w->tensor->ne[1] % 2 != 0 || !two_devices_usable("LLAMA_OUTPUT_HALVES", devices, params, n_layer)) {
        return;
    }
    const int64_t half = w->tensor->ne[1]/2;
    ml.split_weight(name, {{ "blk.0.nextn.shared_head_head.weight", 1, 0, half }, { name, 1, half, half }});
    LLAMA_LOG_INFO("%s: each device holds one half of the output matrix and computes its half of the logits\n", __func__);
}

bool llama_output_halves_tp() {
    const char * env = getenv("LLAMA_OUTPUT_HALVES");
    return env == nullptr || env[0] == '\0' || atoi(env) != 0;
}

void llama_tp_split(llama_model_loader & ml, llama_hparams & hparams) {
    const uint32_t n_nextn = hparams.nextn_predict_layers;
    const uint32_t n       = hparams.n_layer - n_nextn;

    if (2*n + n_nextn > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("too many layers for tensor parallelism");
    }

    // heads of a gated delta net that stay together, see llama-tp.h
    const int64_t gdn_heads = hparams.ssm_n_group/2;
    const int64_t gdn_dim   = hparams.ssm_d_state;
    if (hparams.ssm_n_group > 0 &&
            (hparams.ssm_n_group % 2 != 0 || hparams.ssm_dt_rank % hparams.ssm_n_group != 0 || hparams.ssm_d_inner != hparams.ssm_dt_rank*gdn_dim)) {
        throw std::runtime_error("the heads of the gated delta net have no two equal halves");
    }

    // the whole layers first: they make room for the second halves
    for (uint32_t i = n_nextn; i-- > 0;) {
        const std::string prefix = format("blk.%u.", n + i);
        std::vector<std::string> names;
        for (const auto & w : ml.weights_map) {
            if (w.first.compare(0, prefix.size(), prefix) == 0) {
                names.push_back(w.first);
            }
        }
        for (const auto & name : names) {
            ml.split_weight(name, {{ format("blk.%u.%s", 2*n + i, name.c_str() + prefix.size()), -1, 0, 0 }});
        }
        for (auto * arr : { &hparams.n_head_arr, &hparams.n_head_kv_arr, &hparams.n_ff_arr, &hparams.swa_layers }) {
            (*arr)[2*n + i] = (*arr)[n + i];
        }
        hparams.recurrent_layer_arr[2*n + i] = hparams.recurrent_layer_arr[n + i];
    }

    std::vector<std::string> names;
    for (const auto & w : ml.weights_map) {
        names.push_back(w.first);
    }

    for (const auto & name : names) {
        const ggml_tensor * t = ml.get_weight(name.c_str())->tensor;

        const auto cut = [&](const std::string & a, const std::string & b, int dim) {
            if (dim >= 0 && t->ne[dim] % 2 != 0) {
                throw std::runtime_error(format("tensor '%s' has no two equal halves", name.c_str()));
            }
            const int64_t half = dim < 0 ? 0 : t->ne[dim]/2;
            ml.split_weight(name, {{ a, dim, 0, half }, { b, dim, half, half }});
        };
        const auto cut_heads = [&](const std::string & b, int dim, int64_t head) {
            const int64_t chunk = gdn_heads*head;
            const int64_t half  = t->ne[dim]/2;
            ml.split_weight(name, {{ name, dim, 0, half, chunk, 2*chunk }, { b, dim, chunk, half, chunk, 2*chunk }});
        };

        unsigned il  = 0;
        int      len = 0;
        if (sscanf(name.c_str(), "blk.%u.%n", &il, &len) == 1 && len > 0) {
            if (il >= n) {
                continue;
            }
            const std::string kind  = name.substr(len);
            const std::string other = format("blk.%u.%s", il + n, kind.c_str());

            if (gdn_heads > 0 && hparams.recurrent_layer_arr[il]) {
                if (kind == "attn_qkv.weight" || kind == "attn_gate.weight" || kind == "ssm_conv1d.weight") {
                    cut_heads(other, 1, gdn_dim);
                    continue;
                }
                if (kind == "ssm_alpha.weight" || kind == "ssm_beta.weight") {
                    cut_heads(other, 1, 1);
                    continue;
                }
                if (kind == "ssm_dt.bias" || kind == "ssm_a") {
                    cut_heads(other, 0, 1);
                    continue;
                }
                if (kind == "ssm_out.weight") {
                    cut_heads(other, 0, gdn_dim);
                    continue;
                }
            }

            int dim;
            if (kind.size() > 12 && kind.compare(kind.size() - 12, 12, "_norm.weight") == 0) {
                dim = -1;
            } else if (kind == "attn_q.weight" || kind == "attn_k.weight" || kind == "attn_v.weight" || kind == "attn_gate.weight" ||
                       kind == "ffn_up.weight" || kind == "ffn_gate.weight") {
                dim = 1;
            } else if (kind == "attn_output.weight" || kind == "ffn_down.weight") {
                dim = 0;
            } else {
                throw std::runtime_error(format("no rule to cut tensor '%s' for tensor parallelism (LLAMA_TP=0 turns it off)", name.c_str()));
            }
            cut(name, other, dim);
        } else if (name == "output.weight") {
            const std::string half = format("blk.%u.nextn.shared_head_head.weight", n - 1);
            if (n_nextn > 0 && ml.load_mtp && !llama_output_halves_tp()) {
                ml.split_weight(name, {{ half, 1, 0, t->ne[1]/2 }, { name, -1, 0, 0 }});
            } else {
                cut(half, name, 1);
            }
        } else if (name == "output_norm.weight") {
            cut(format("blk.%u.nextn.shared_head_norm.weight", n - 1), name, -1);
        }
    }

    for (uint32_t il = 0; il < n; il++) {
        for (auto * arr : { &hparams.n_head_arr, &hparams.n_head_kv_arr, &hparams.n_ff_arr }) {
            if ((*arr)[il] % 2 != 0) {
                throw std::runtime_error(format("layer %u has no two equal halves for tensor parallelism", il));
            }
            (*arr)[il]     = (*arr)[il]/2;
            (*arr)[il + n] = (*arr)[il];
        }
        hparams.swa_layers         [il + n] = hparams.swa_layers         [il];
        hparams.recurrent_layer_arr[il + n] = hparams.recurrent_layer_arr[il];
    }
    hparams.ssm_n_group /= 2;
    hparams.ssm_dt_rank /= 2;
    hparams.ssm_d_inner /= 2;

    hparams.n_layer = 2*n + n_nextn;
    hparams.n_tp    = 2;

    LLAMA_LOG_INFO("%s: tensor parallelism: both devices compute one half of each of the %u layers\n", __func__, n);
}

int llama_tp_parts(const llama_hparams & hparams, const llama_cparams & cparams, const llama_ubatch & ubatch) {
    static const int n_max = [] {
        const char * env = getenv("LLAMA_TP_PARTS");
        return env ? std::max(1, atoi(env)) : 2;
    }();
    constexpr uint32_t ROWS_MIN = 128;  // of a part

    const int n = std::min<int>(n_max, ubatch.n_tokens/ROWS_MIN);
    if (hparams.n_tp < 2 || n < 2 || cparams.tp_whole || !cparams.causal_attn || !cparams.flash_attn ||
        (!cparams.kv_unified && ubatch.n_seqs_unq > 1)) {
        return 1;
    }
    if (ubatch.seq_id == nullptr || ubatch.seq_id[ubatch.n_tokens - 1] == nullptr) {
        return n;  // the ubatch of a graph reserve
    }
    // the positions of every sequence ascend
    std::vector<llama_pos> last(LLAMA_MAX_SEQ, -1);
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
            llama_pos & prev = last[ubatch.seq_id[i][s]];
            if (ubatch.pos[i] <= prev) {
                return 1;
            }
            prev = ubatch.pos[i];
        }
    }
    return n;
}

// a few rows meet faster on the way than beside other work
static constexpr int64_t ROWS_SMALL = 8;

int llama_tp_turn(int n_part, int64_t n_tokens, int n_layer_side) {
    return n_tokens <= ROWS_SMALL ? n_layer_side : std::max(4, 16/n_part);
}

ggml_tensor * llama_tp_graph::begin(ggml_cgraph * gf, ggml_tensor * cur) {
    cur = ggml_xchg(ctx, cur, cur->ne[1] <= ROWS_SMALL ? GGML_XCHG_SUM : GGML_XCHG_BEGIN, side, channel, index++, ROWS_SMALL);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

ggml_tensor * llama_tp_graph::end(ggml_tensor * cur) const {
    if (cur->op != GGML_OP_XCHG || cur->op_params[0] != GGML_XCHG_BEGIN) {
        return cur;
    }
    return ggml_xchg(ctx, cur, GGML_XCHG_END, side, channel, cur->op_params[3], 0);
}

ggml_tensor * llama_tp_graph::output_half(ggml_tensor * whole, int64_t n_vocab) const {
    const int64_t n = n_vocab/2;
    return whole->ne[1] == n ? whole : ggml_view_2d(ctx, whole, whole->ne[0], n, whole->nb[1], side*n*whole->nb[1]);
}

ggml_tensor * llama_tp_graph::join(ggml_cgraph * gf, ggml_tensor * cur) {
    cur = ggml_xchg(ctx, cur, side == 0 ? GGML_XCHG_SEND : GGML_XCHG_JOIN, side, channel, index, 0);
    if (side == 0) {
        ggml_set_name(cur, "tp_send");
        ggml_build_forward_expand(gf, cur);
        return nullptr;
    }
    return cur;
}

void llama_tp_pin(const llama_model & model, ggml_backend_sched_t sched, ggml_cgraph * gf, int i0, int i1, int il) {
    llama_tp_pin(model.dev_layer(il), sched, gf, i0, i1);
}

void llama_tp_pin(ggml_backend_dev_t dev, ggml_backend_sched_t sched, ggml_cgraph * gf, int i0, int i1) {
    ggml_backend_t backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == dev) {
            backend = b;
        }
    }
    GGML_ASSERT(backend != nullptr);
    for (int i = i0; i < i1; i++) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->op != GGML_OP_NONE && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) {
            ggml_backend_sched_set_tensor_backend(sched, t, backend);
        }
    }
}
