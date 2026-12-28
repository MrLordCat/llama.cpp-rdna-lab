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

// R201, R203: LLAMA_OUTPUT_HALVES=1 and two devices with whole layers each: the first half of the output matrix goes to the first
// device (nextn.shared_head_head of layer 0), the second half stays on the last one, and both compute their part of the logits,
// see llm_graph_context::build_output_halves
void llama_output_halves_split(llama_model_loader & ml, const std::vector<llama_device> & devices, const llama_model_params & params, uint32_t n_layer);

// R202: with LLAMA_TP the default is on. LLAMA_OUTPUT_HALVES=0 turns it off: next to an MTP block the last device then keeps the
// whole matrix
bool llama_output_halves_tp();

// cuts the weights of a dense transformer and doubles its layers in hparams, before the tensors are created.
// The output matrix is cut too: the first half and a copy of the output norm become nextn.shared_head_head and
// nextn.shared_head_norm of the last layer of the first device.
//
// R192: of a gated delta net each device gets every other group of ssm_n_group/2 heads, so that value head j still belongs
// to key head j % ssm_n_group. NextN (MTP) layers are not cut: they follow the halves as layers [2*N, ...) on the second
// device. When they are loaded, that device keeps the whole output matrix, which their graph uses too
void llama_tp_split(llama_model_loader & ml, llama_hparams & hparams);

// A prompt batch is computed in parts that take turns in every layer: while the sums of one part travel, the device works on
// the next one. Returns their number: 1 for small batches and where the tokens of a later part are visible to an earlier one
int llama_tp_parts(const llama_hparams & hparams, const llama_cparams & cparams, const llama_ubatch & ubatch);

// The graph of a prompt batch does not fit in the launch queue of a device, and the first device gets nowhere without the
// second one: the chains come in turns of a few layers. Returns their number. With a few tokens each chain is one split, which
// can be captured
int llama_tp_turn(int n_part, int64_t n_tokens, int n_layer_side);

// The exchanges of one device's chain. Both chains need the same nodes around an exchange: a backend may fuse it with what
// follows, and then exchanges in another way
struct llama_tp_graph {
    ggml_context * ctx;
    int            side;
    int            channel;
    int            index = 0;

    // the sum of both partial results. begin() adds it to the graph; what is added until the use of end() is computed
    // meanwhile
    ggml_tensor * begin(ggml_cgraph * gf, ggml_tensor * cur);
    ggml_tensor * end(ggml_tensor * cur) const;

    // the half of the output matrix this device computes; `whole` is the output tensor, a half of the matrix or all of it
    ggml_tensor * output_half(ggml_tensor * whole, int64_t n_vocab) const;

    // the rows of both halves of the output: null on the first device, the whole rows on the second one
    ggml_tensor * join(ggml_cgraph * gf, ggml_tensor * cur);
};

// the nodes [i0, i1) of the graph run on the device of layer il
void llama_tp_pin(const llama_model & model, ggml_backend_sched_t sched, ggml_cgraph * gf, int i0, int i1, int il);
void llama_tp_pin(ggml_backend_dev_t dev, ggml_backend_sched_t sched, ggml_cgraph * gf, int i0, int i1);
