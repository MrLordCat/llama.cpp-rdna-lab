#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;
struct common_sampler;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

// R216: tokens per draft that the target writes itself on groups of KV cells, with MTP inside (LLAMA_SPEC_KV_GROUPS=N, 0: off).
// The full KV checks such a draft like any other
int32_t common_speculative_kv_groups_n(const common_params_speculative * spec);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   n_past;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // R225: the sampler that will check the draft, as it is after id_last. MTP drafts pick their tokens with a copy of it
    const common_sampler * smpl = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const llama_batch & batch);

// Enables/disables expensive target-side hidden extraction for implementations
// that can tolerate a skipped prefill prefix (currently MTP windowed prefill).
// n_tokens_next: rows of the batch the target decodes next (-1 = unknown). R173 3v: a deferred sparse MTP block
// waits for the process() call of that batch when the batch is not sparse, so the draft context does not drain the
// target pipeline before the prompt tail is queued.
void common_speculative_set_process_enabled(common_speculative * spec, bool enabled, int32_t n_tokens_next = -1);

// D148: rows of the final MTP prompt batch, counted from the prompt end, that the target decodes as a separate
// batch and the draft captures in full. window (LLAMA_SPEC_PREFILL_WINDOW, default 256) by default; with the tail
// aligned to a target ubatch boundary (LLAMA_SPEC_PREFILL_TAIL_ALIGN=1, default on for qwen4exp and nemochonk) up to
// window + n_ubatch - 1, so the remainder of the prompt and the tail share one ubatch instead of two.
// tail_start(n_prompt, n_first) is the first position of that batch, capture_all is the largest batch captured in
// full. n_first: where this request starts to read (the cached prefix), the ubatches are counted from there (R184).
struct common_speculative_prefill_tail {
    int32_t window      = 256;
    int32_t n_ubatch    = 0;   // > 0 when aligned
    int32_t capture_all = 256;
    // D149: sparse prefix capture (LLAMA_SPEC_PREFILL_SPARSE_STRIDE/CHUNK); HIP default 32768/4096, except
    // qwen4exp where a draft row is cheap and the sparse pass cost ~19% of L1 MTP prefill: stride 0 (off)
    int32_t sparse_stride = 0;
    int32_t sparse_chunk  = 0;

    int32_t tail_start(int32_t n_prompt, int32_t n_first) const;
    // R173 3v: rows by which the target stages a sparse batch of n_tokens rows above the tail rows (0 if the batch is
    // not sparse); must match llama_mtp_sparse_row_shift (src/llama-context.cpp)
    int32_t sparse_row_shift(int32_t n_tokens) const;
};
common_speculative_prefill_tail common_speculative_prefill_tail_rows(const llama_context * ctx_tgt);

// true if any implementation requires target post-norm embeddings to be extracted
bool common_speculative_need_embd(common_speculative * spec);

// true if any implementation requires target nextn embeddings to be extracted
bool common_speculative_need_embd_nextn(common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// R216: how many cells from n_past on the last draft left in the draft context that are what process() would write
int32_t common_speculative_draft_n_exact(const common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model. id_next: the token behind them
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted, llama_token id_next = LLAMA_TOKEN_NULL);

// R228: true: the caches hold tokens behind the accepted ones that the next draft goes on from, do not remove them
bool common_speculative_ahead(const common_speculative * spec);
// removes them, when no draft follows
void common_speculative_stop(common_speculative * spec);

// D169: implementation that produced the last draft of seq_id ("none" before the first one) and the length of
// that draft before the caller's cap (common_speculative_draft_params::n_max)
std::string common_speculative_last_draft_type(const common_speculative * spec, llama_seq_id seq_id);
int32_t     common_speculative_last_draft_n_raw(const common_speculative * spec, llama_seq_id seq_id);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
