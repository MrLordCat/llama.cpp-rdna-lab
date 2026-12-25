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

bool llama_tp_usable(const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer) {
    const char * env = getenv("LLAMA_TP");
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
        LLAMA_LOG_WARN("%s: LLAMA_TP=1 is ignored: %s\n", __func__, why.c_str());
        return false;
    }
    return true;
}

void llama_tp_split(llama_model_loader & ml, llama_hparams & hparams) {
    const uint32_t n = hparams.n_layer;

    if (2*n > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("too many layers for tensor parallelism");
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

        unsigned il  = 0;
        int      len = 0;
        if (sscanf(name.c_str(), "blk.%u.%n", &il, &len) == 1 && len > 0) {
            const std::string kind = name.substr(len);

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
            cut(name, format("blk.%u.%s", il + n, kind.c_str()), dim);
        } else if (name == "output.weight") {
            cut(format("blk.%u.nextn.shared_head_head.weight", n - 1), name, 1);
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
        hparams.swa_layers[il + n] = hparams.swa_layers[il];
    }
    hparams.n_layer = 2*n;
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
    if (hparams.n_tp < 2 || n < 2 || !cparams.causal_attn || !cparams.flash_attn || ubatch.n_pos != 1 ||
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

ggml_tensor * llama_tp_graph::begin(ggml_cgraph * gf, ggml_tensor * cur) {
    // a few rows meet faster on the way than beside other work
    constexpr int64_t ROWS_SMALL = 8;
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
    ggml_backend_t backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == model.dev_layer(il)) {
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
