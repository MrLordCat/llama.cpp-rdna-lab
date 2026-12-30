#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

// D148 (upstream #31669) [TAG_RECURRENT_REPLAY]: with rs_replay a ubatch of 2..n_rs_seq+1 tokens per seq stays
// pending (its gdn inputs and conv columns are kept) so that a rollback only drops pending tokens; the next
// ubatch replays the kept ones first. Shared by find_slot and the graphs.
// R178: only a verify of drafts, where every token has an output, is rolled back. The short end of a prompt was kept
// too: a context checkpoint made after it saved the pending inputs, 2.6 MiB per token of Qwen4-35B-A3B (up to 234 MiB
// instead of 71). With several sequences a ubatch can mix a verify and a prompt, so there it stays pending.
static inline bool llama_rs_replay_keep(uint32_t n_rs_seq, int64_t n_seq_tokens, int64_t n_seqs, int64_t n_outputs) {
    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) n_rs_seq + 1 && (n_seqs > 1 || n_outputs == n_seq_tokens*n_seqs);
}

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter,
                         bool   rs_replay = false,
        ggml_backend_buffer_t   place     = nullptr); // R228: the tensors go to the start of this buffer, which belongs to somebody else

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;
    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // D148 (upstream #31669): one state plane plus the inputs of the last ubatch, replayed in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // D148 rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // R220: the state before a run of batches that is thrown away afterwards (a draft). Such batches of 2 to n_rows tokens write the state
    // and the first n_rows pending rows; the rows behind stay where they are, so only what is written has to be kept
    struct snapshot {
        struct range { ggml_tensor * tensor; size_t offset; size_t size; };
        std::vector<range>    ranges;    // to be copied out before the run and back behind it
        size_t                most = 0;  // bytes of ranges with n_rows pending rows or more
        std::vector<mem_cell> cells;
        std::vector<uint32_t> rs_idx;
        uint32_t head = 0;
        uint32_t used = 0;
        uint32_t n    = 0;
        int32_t  rs_z = -1;
    };
    bool snapshot_take(uint32_t n_rows, snapshot & s) const;  // false: not this memory
    void snapshot_back(const snapshot & s);                   // the cells; the caller copies the ranges

    // R228: takes over the state of a memory with the same layers, which may keep another number of pending rows. The caller copies the parts.
    // false: not possible, nothing has changed
    struct part { const ggml_tensor * from; size_t from_offset; ggml_tensor * to; size_t to_offset; size_t size; };
    bool take(const llama_memory_recurrent & other, std::vector<part> & parts);
    size_t placed() const { return n_placed; }  // bytes of `place` that the tensors take

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // D148 rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    // R228: no buffer: the tensors lie in one that belongs to somebody else
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;
    size_t n_placed = 0;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    // D169 v2.2: the live byte ranges (offset, size) in one cell's row of t with n_kept pending tokens; the state
    // carries only these, see state_write_data. kind: 0 a replay R row, 1 spk/spv, 2 spgb (gates, then betas)
    void replay_live(const ggml_tensor * t, int kind, uint32_t n_kept, std::vector<std::pair<size_t, size_t>> & out) const;
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    // D147 (upstream 7b74cb92d): every state of the ubatch is read from its own cell
    bool     get_rs_in_place() const;
    // D147 (upstream 7b74cb92d): rollback keeps per-seq snapshots, so the states are never in place
    bool     get_rs_snapshots() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const; // D148
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    bool     get_rs_replay() const;     // D148
    uint32_t get_rs_rep(int i) const;   // D148: pending tokens replayed by ubatch seq i

    int32_t s_copy(int i) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
