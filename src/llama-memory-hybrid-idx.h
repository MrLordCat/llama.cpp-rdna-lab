#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse
// attention (qwen4exp QSA).
//
// this is a separate llama_memory type rather than an option on llama_memory_hybrid so that
// nothing in the hybrid path used by the other architectures changes. it duplicates
// llama_memory_hybrid::init_batch because the indexer cache must be given the attention
// cache's slot layout instead of finding its own, and that layout is not observable from
// outside the returned context.
//
// the indexer cache is a side buffer addressed by the attention cache's cells: same size,
// same padding, same stream count, same slots, so cell j means the same token in both.
//
// D147 (upstream #30640/#30613/#30965/#31243): the selection scores *pools* of indexer_kpool
// consecutive cells instead of tokens, and the pooled keys persist in the indexer cache rows
// themselves (raw key | pooled key). the model graph only pools the pools a ubatch completes,
// scatters them into their pool's last member row and scores the whole pool list with one
// lightning-indexer + top-k-mask pair per layer. the layout of pools (which cells make up
// which pool) lives here because it outlives a batch and because it must follow sequence
// edits.

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                     bool   rs_replay = false,       // D148: see llama_memory_recurrent
                     bool   is_mtp_context = false); // D161: see llama_kv_cache

    // defined out of line because kpool_layout is incomplete here
    ~llama_memory_hybrid_idx();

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

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/read API

    // D160: the indexer cache (raw | pooled keys) is part of a sequence's state. Without it a restored
    // sequence (server prompt cache, slot restore) scored its pools with the keys of whatever sequence held
    // the cells before. Checkpoints (PARTIAL_ONLY) skip it like the attention cache.
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    // parked states (R183): the indexer rows stay in the cache like the attention rows, and the pool layout moves out
    // with them, so a state that returns pools nothing again
    bool   park_ready     (llama_seq_id seq_id) const override;
    void   park           (int32_t id, llama_seq_id seq_id, llama_pos p_keep, const llama_range_copy_fn & copy) override;
    bool   unpark         (int32_t id) override;
    void   park_drop      (int32_t id) override;
    size_t park_size      (int32_t id, uint32_t n_rows) const override;
    void   park_clean_drop() override;
    bool   park_write     (int32_t id, llama_io_write_i & io) const override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // the model's indexer pool size
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of
    // kpool consecutive positions
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // which cells of a sequence make up which pool of kpool consecutive positions (or cells,
    // in order mode). kept here because it outlives the batch: pools are fixed by the positions
    // relative to the sequence's first one, so a ubatch only ever appends to it. a sequence edit
    // drops it from the stale position on, or all of it for an edit at or before the first
    // position, see mem_idx_stale.
    struct kpool_layout;

    // D147: with the ubatch just applied (and its idx-cache slots), a plain append or a tail
    // rollback updates the layout incrementally; without, every sequence is rebuilt
    const kpool_layout & kpool_layout_update(
            const llama_ubatch * ubatch = nullptr,
            const llama_kv_cache::slot_info * sinfo = nullptr,
            const std::array<llama_pos, LLAMA_MAX_SEQ> * stale = nullptr);
    const kpool_layout & kpool_layout_get() const;

    // the pooled keys persist in the idx cache across batches. a sequence edit can regroup the
    // pools from some position on, which stales every pooled key at or after it. POS_CLEAN: none
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    void state_write_stale(llama_io_write_i & io, llama_seq_id seq_id, const stale_pos_t & stale) const;

    struct parked_layout {
        std::unique_ptr<kpool_layout> lay;
        stale_pos_t                   stale;
    };
    std::map<int32_t, parked_layout> parked_lay;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // defined out of line because kpool_state is incomplete here

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // qwen4exp QSA: complete pools of kpool cells per sequence, scored as whole pools
    uint32_t get_n_kpool    () const; // padded pool count, where the last pool is always unused
    uint32_t get_n_kpool_new() const; // pools to re-pool this ubatch, padded to a stable bound, never below 1
    // R176: the graph re-pools the new pools in slices of get_kpool_new_slice() pools, at most
    // KPOOL_NEW_SLICES_MAX of them, so a regroup of every pool needs one slice of scratch instead
    // of a [n_embd, kpool*n_pool_max] f32 gather (237.5 MiB at 475K context). The slice follows
    // the cache size only: the reserve is one whole slice, the same one-slice graph as every
    // decode and prefill ubatch, so ggml-alloc keeps the reserved layout (a reserve with another
    // node count made it plan every ubatch afresh and grow its buffers, R176 section 9).
    // LLAMA_QSA_REPOOL_SLICE sets the minimum slice (default 8192 pools), 0 turns slicing off.
    static constexpr uint32_t KPOOL_NEW_SLICES_MAX = 8;
    uint32_t get_kpool_new_slice() const;
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys
    //   rotated at pooling time, laid out per slice of get_kpool_new_slice() pools: a slice of sn
    //   pools from s0 is the [4*sn] block at 4*s0, the rope_multi layout of that slice
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i
    // of ubatch u sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several
    // cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // which pools of the layout this ubatch must re-pool. the layout itself belongs to the memory
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here
    std::unique_ptr<kpool_state> kpool_st;

    // the ubatch kpool_st was built for, guards against reads before apply
    size_t i_kpool = SIZE_MAX;

    // whether this context tracks k-pool states
    bool kpool_track() const;

    // positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
