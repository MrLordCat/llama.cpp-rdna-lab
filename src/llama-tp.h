#pragma once

// R191: tensor parallelism on two devices. Each device holds and computes one half of every layer: half of the attention
// heads with their KV cache, half of the FFN. The halves meet twice per layer, after the output matrix of the attention and
// after the one of the FFN, where each device adds the partial sum of the other one (ggml_xchg). So both cards read their
// memory during the whole token instead of one after the other.
//
// The halves are layers of their own: a model of N layers is loaded as 2*N, [0, N) on the first device, [N, 2*N) on the
// second one, with half the heads, KV heads and FFN rows. KV cache, states and checkpoints need no other change. The graph
// holds both chains one after the other; see llama_tp_graph.

#include "llama.h"

#include <cstdint>
#include <vector>

struct llama_device;
struct llama_hparams;
struct llama_model;
struct llama_model_loader;
struct llm_graph_context;

struct llama_cparams;
struct llama_ubatch;

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

// LLAMA_TP=1 and two devices that can exchange. Otherwise the layers are split between the devices as usual
bool llama_tp_usable(const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer);

// cuts the weights of a dense transformer and doubles its layers in hparams, before the tensors are created.
// The output matrix is cut too: the first half and a copy of the output norm become nextn.shared_head_head and
// nextn.shared_head_norm of the last layer of the first device
void llama_tp_split(llama_model_loader & ml, llama_hparams & hparams);

// A prompt batch is computed in parts that take turns in every layer: while the sums of one part travel, the device works on
// the next one. Returns their number: 1 for small batches and where the tokens of a later part are visible to an earlier one
int llama_tp_parts(const llama_hparams & hparams, const llama_cparams & cparams, const llama_ubatch & ubatch);

// the exchanges of one device's chain
struct llama_tp_graph {
    ggml_context * ctx;
    int            side;
    int            channel;
    int            index = 0;

    // the sum of both partial results. begin() adds it to the graph; what is added until the use of end() is computed
    // meanwhile
    ggml_tensor * begin(ggml_cgraph * gf, ggml_tensor * cur);
    ggml_tensor * end(ggml_tensor * cur) const;

    // the rows of both halves of the output: null on the first device, the whole rows on the second one
    ggml_tensor * join(ggml_cgraph * gf, ggml_tensor * cur);
};

// the nodes [i0, i1) of the graph run on the device of layer il
void llama_tp_pin(const llama_model & model, ggml_backend_sched_t sched, ggml_cgraph * gf, int i0, int i1, int il);
