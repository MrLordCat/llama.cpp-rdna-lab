#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Retain a warmed NextN TG scheduler while windowed prompt processing uses a non-NextN PP graph.
LLAMA_API void llama_set_nextn_tg_cache(struct llama_context * ctx, bool enabled);

// R215: from now on batches of up to 4 tokens take most of the KV as means of groups of cells (ROCm, one device, the KV of a dense model
// in RAM). Fast behind a long prompt, and an approximation: for drafts that a pass without groups checks. false: not possible
LLAMA_API bool llama_set_kv_groups(struct llama_context * ctx, bool enabled);
// whether the last batch did
LLAMA_API bool llama_get_kv_groups_active(const struct llama_context * ctx);
// R216: have the groups made in the background while prompts of n_min tokens or more are read, n_min < 0: no more. Then a small
// batch never waits for groups: it takes the full KV when llama_kv_groups_ready(n_tokens) was false, n_tokens ahead
LLAMA_API void llama_prepare_kv_groups(struct llama_context * ctx, int32_t n_min);
LLAMA_API bool llama_kv_groups_ready(struct llama_context * ctx, uint32_t n_tokens);

// R220: the recurrent state before a draft that the model itself writes, in batches of up to n_rows tokens with all outputs. The first
// call queues a copy of what these batches overwrite, the second one brings it back; the cells of the KV are up to the caller.
// false: not possible here (one device and a memory with replay only), nothing done
LLAMA_API bool llama_draft_state_save(struct llama_context * ctx, uint32_t n_rows);
LLAMA_API void llama_draft_state_back(struct llama_context * ctx);

// R228: a second context that drafts on groups of KV cells while ctx checks the draft before (ROCm, one device, the KV of a dense hybrid model
// in RAM). It uses the KV cells of ctx, takes batches of up to 4 tokens and has a recurrent state of its own. That one and the VRAM that a
// check needs beside the groups lie in the compute buffer for prompts of ctx, which nobody uses while an answer is written.
// nullptr: not possible. To be freed before ctx
LLAMA_API struct llama_context * llama_beside_init(struct llama_context * ctx);
// beside goes on where ctx stands behind its last batch, which ran on groups: the recurrent state, the hidden state selected for the MTP block.
// The MTP context works for beside from now on. false: not possible with this context, the buffer has moved: free it and make another
LLAMA_API bool llama_beside_begin(struct llama_context * beside, struct llama_context * mtp);
// false: a prompt has taken the memory, or none has begun
LLAMA_API bool llama_beside_active(const struct llama_context * beside);
// the check of all cells before the last one in use is done: what it has written takes the place of what beside had drafted. beside may be ahead of
// ctx by the cells of one draft; the caller removes these from the cache before the check of them, which brings them back
LLAMA_API void llama_beside_refresh(struct llama_context * beside);
// the MTP context works for ctx again
LLAMA_API void llama_beside_end(struct llama_context * beside, struct llama_context * mtp);
// whether ctx has done all it was given; does not wait
LLAMA_API bool llama_beside_check_done(const struct llama_context * ctx);

// Select which appended NextN block the DECODER_MTP graph runs.
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Keep NextN hidden states on their backend and bind a contiguous row range as
// the hidden input of the next MTP decode. These are experimental staging APIs.
LLAMA_API void llama_set_embeddings_nextn_device(struct llama_context * ctx, bool enabled);
LLAMA_API void llama_set_embeddings_nextn_device_capture(struct llama_context * ctx, bool enabled);
LLAMA_API bool llama_set_nextn_device_input(
        struct llama_context * dst,
        struct llama_context * src,
        uint32_t first_row,
        uint32_t n_rows);
LLAMA_API void llama_clear_nextn_device_input(struct llama_context * ctx);
// via: the MTP context that reads the row. If both share the queue of the device, the copy counts as its work, so nobody
// waits for it who wants the results of ctx
LLAMA_API bool llama_select_nextn_device_row(struct llama_context * ctx, uint32_t row, const struct llama_context * via);

// R200: a step of an MTP context that is launched while the step before it still runs. After llama_decode_late_begin the next
// llama_decode takes a batch of one token with any token in it; the results that can be read then are still those of the
// step before. llama_decode_late_token gives the token, and the results are those of the new step.
// false from the first: not possible, decode as usual. false from the second: the step has run with a wrong token
LLAMA_API bool llama_decode_late_begin(struct llama_context * ctx);
LLAMA_API bool llama_decode_late_token(struct llama_context * ctx, llama_token token);

// R207: an MTP context may be smaller than the one it drafts for. When n_room more tokens do not fit, the newest n_keep cells
// of the sequence stay, moved to the front of the cache, and the older ones go. false: that failed, and the sequence is empty
LLAMA_API bool llama_context_seq_make_room(struct llama_context * ctx, llama_seq_id seq_id, uint32_t n_room, uint32_t n_keep);

// R201: two devices compute one half of the logits of small batches each. Then llama_set_logits_topk works for an MTP context too
LLAMA_API bool llama_model_output_halves(const struct llama_model * model);

// R219: gets the logits of every graph where they lie; they are not copied to the host then, and llama_get_logits* have nothing to give.
// logits: [n, n_rows], row i belongs to token batch_index[i] of the batch; first: number of the first logit of a row in the vocabulary (a
// row can come in two halves from two devices). The work has to be queued on the backend, the next graph may use the memory of the tensor.
// false fails the decode. nullptr: logits as usual
typedef bool (*llama_logits_sink)(ggml_backend_t backend, const struct ggml_tensor * logits, int32_t first, const int32_t * batch_index,
        void * user_data);
LLAMA_API void llama_set_logits_sink(struct llama_context * ctx, llama_logits_sink sink, void * user_data);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);
