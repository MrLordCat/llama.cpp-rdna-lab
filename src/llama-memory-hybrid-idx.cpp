#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx,
                     bool   rs_replay,
                     bool   is_mtp_context) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr, rs_replay, is_mtp_context),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);

        // D147 (upstream #30613): a k-pool indexer caches its per-token rows and the pooled key
        // side by side (qwen4exp: raw key | pooled key), so the row is indexer_kpool_row wide
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size *
                (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // D147 (upstream #30613): the cached indexer keys are raw - norm and rotation happen after
        // pooling, at read time - so a K-shift must never rotate them
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // D151: the indexer only ever reads K; llama_kv_cache allocated a V tensor of the
        // attention head size next to it (as large as K, never read). An MLA-shaped hparams
        // copy makes the cache K-only. LLAMA_QSA_IDX_KEEP_V=1 restores the V tensor.
        if (getenv("LLAMA_QSA_IDX_KEEP_V") == nullptr && !hparams_idx.is_mla()) {
            hparams_idx.n_embd_head_k_mla_impl = hparams_idx.n_embd_head_k_full;
            hparams_idx.n_embd_head_v_mla_impl = hparams_idx.n_embd_head_k_full;
        }

        // D147: f8_e4m3 is a fork-only KV type; the indexer path gathers rows of this cache
        // (get_rows), which no backend implements for f8, so the CPU fallback aborted. The
        // cache is tiny (one 128-wide key per cell), so keep it in f16 instead.
        // D151: with an f8 cache the indexer now takes q8_0 (8.5 bits, every backend has q8_0
        // set_rows/get_rows; 256K context needs the room). Answers 6/6 on L1-L3, no measurable
        // speed change. LLAMA_QSA_IDX_TYPE=q8_0|f16|... overrides the indexer cache type.
        const bool idx_f8 = type_k == GGML_TYPE_F8_E4M3 || type_v == GGML_TYPE_F8_E4M3;
        ggml_type type_k_idx = idx_f8 ? GGML_TYPE_Q8_0 : type_k;
        ggml_type type_v_idx = idx_f8 ? GGML_TYPE_Q8_0 : type_v;
        if (const char * env = getenv("LLAMA_QSA_IDX_TYPE")) {
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                const char * name = ggml_type_name((ggml_type) t);
                if (name && strcmp(name, env) == 0) {
                    type_k_idx = type_v_idx = (ggml_type) t;
                }
            }
        }

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type %s, %u rows per token\n", __func__, kv_size,
                ggml_type_name(type_k_idx), (unsigned) (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1));

        return new llama_kv_cache(
            model, type_k_idx, type_v_idx, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            filter_idx, nullptr, false, &hparams_idx);
    }()) {}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: this repeats llama_memory_hybrid::init_batch because the indexer cache has to be
    //       handed the attention cache's slot infos, and those are not reachable through the
    //       llama_memory_hybrid_context that the base implementation returns
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                ubatch = balloc.split_equal(n_ubatch, !unified);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // The indexer cache is a side buffer addressed by the attention cache's cells, so it
        // takes that slot layout rather than finding its own. Allocating separately let the
        // two drift once context was rewritten between turns, pointing QSA top-k at the
        // wrong cells.
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// D147 (upstream #31243): a pooled key is only valid while the grouping that produced it holds.
// Grouping is sequence relative, so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// an edit at or below the first position moves pos_min, which regroups the whole sequence
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: try the recurrent cache first since it is the
    // one that may refuse, and if it does the caches are left untouched
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the
        // source keeps its pooled keys, the destination rebuilds its layout and re-pools into the
        // same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    if (mem_idx && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_idx->state_write(io, seq_id, flags);
        state_write_stale(io, seq_id, mem_idx_stale);
    }
}

// R183: the rows carry the pooled keys, so a restore needs only the position from which they are stale
void llama_memory_hybrid_idx::state_write_stale(llama_io_write_i & io, llama_seq_id seq_id, const stale_pos_t & stale) const {
    for (llama_seq_id s = 0; s < (llama_seq_id) mem_idx->get_n_seq_max(); ++s) {
        if (seq_id < 0 || s == seq_id) {
            io.write(&stale[s], sizeof(stale[s]));
        }
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_memory_hybrid::state_read(io, seq_id, flags);

    if (mem_idx && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        // the idx cache mirrors the attention cache's cell placement (heads_idx = heads_attn), and both are
        // restored from the same cell list into caches with the same occupancy, so the cells line up again
        mem_idx->state_read(io, seq_id, flags);

        // QSA addresses the indexer rows by attention cell: a restore that placed them elsewhere would
        // score pools with foreign keys, so refuse it (the caller then reprocesses the prompt)
        if (seq_id >= 0) {
            const llama_kv_cells & ca = get_mem_attn()->get_cells(seq_id);
            const llama_kv_cells & ci = mem_idx->get_cells(seq_id);
            bool same = ca.size() == ci.size();
            for (uint32_t i = 0; same && i < ca.size(); ++i) {
                const bool ha = ca.seq_has(i, seq_id);
                same = ha == ci.seq_has(i, seq_id) && (!ha || ca.pos_get(i) == ci.pos_get(i));
            }
            if (!same) {
                LLAMA_LOG_ERROR("%s: indexer cells do not match the attention cells for seq %d\n", __func__, seq_id);
                mem_idx->seq_rm(seq_id, -1, -1);
                mem_idx_stale_set(seq_id, 0);
                // after a failed restore the sequence contents are undefined: the caller must clear the
                // sequence and reprocess its prompt (the server does that on a failed prompt load)
                throw std::runtime_error("failed to restore the indexer cache");
            }
        }

        // the layout is host bookkeeping that the restore does not carry: rebuild it on the next ubatch. The pooled
        // keys came with their rows (R183: pooling them again from the raw keys gave slightly other values, so a
        // restored chat answered with other logits than one that never left)
        for (llama_seq_id s = 0; s < (llama_seq_id) mem_idx->get_n_seq_max(); ++s) {
            if (seq_id < 0 || s == seq_id) {
                io.read(&mem_idx_stale[s], sizeof(mem_idx_stale[s]));
            }
        }
        kpool_lay.reset();
    }
}

bool llama_memory_hybrid_idx::park_ready(llama_seq_id seq_id) const {
    return llama_memory_hybrid::park_ready(seq_id) && (!mem_idx || mem_idx->park_ready(seq_id));
}

void llama_memory_hybrid_idx::park(int32_t id, llama_seq_id seq_id, llama_pos p_keep, const llama_range_copy_fn & copy) {
    llama_memory_hybrid::park(id, seq_id, p_keep, copy);

    if (mem_idx) {
        mem_idx->park(id, seq_id, p_keep, copy);
        // the rows that the sequence keeps hold valid pooled keys: only its layout is scanned again
        parked_lay[id] = { std::move(kpool_lay), mem_idx_stale };
    }
}

bool llama_memory_hybrid_idx::unpark(int32_t id) {
    // a state that only one of the caches still has is lost
    if (mem_idx && (!mem_idx->get_parked().has(id) || !get_mem_attn()->get_parked().has(id))) {
        park_drop(id);
        return false;
    }
    if (!llama_memory_hybrid::unpark(id)) {
        return false;
    }
    if (mem_idx) {
        const auto it = parked_lay.find(id);
        GGML_ASSERT(it != parked_lay.end() && mem_idx->unpark(id));
        kpool_lay     = std::move(it->second.lay);
        mem_idx_stale = it->second.stale;
        parked_lay.erase(it);
    }
    return true;
}

void llama_memory_hybrid_idx::park_drop(int32_t id) {
    llama_memory_hybrid::park_drop(id);
    if (mem_idx) {
        mem_idx->park_drop(id);
        parked_lay.erase(id);
    }
}

size_t llama_memory_hybrid_idx::park_size(int32_t id, uint32_t n_rows) const {
    return llama_memory_hybrid::park_size(id, n_rows) + (mem_idx ? mem_idx->park_size(id, n_rows) : 0);
}

void llama_memory_hybrid_idx::park_clean_drop() {
    llama_memory_hybrid::park_clean_drop();
    if (mem_idx) {
        mem_idx->park_clean_drop();
    }
}

bool llama_memory_hybrid_idx::park_write(int32_t id, llama_io_write_i & io) const {
    if (!llama_memory_hybrid::park_write(id, io) || (mem_idx && !mem_idx->park_write(id, io))) {
        return false;
    }
    if (mem_idx) {
        state_write_stale(io, mem_idx->get_parked().seq_get(id), parked_lay.at(id).stale);
    }
    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // position and stream-local cell, sorted by position
        std::vector<uint32_t> pools;

        // D147: incremental update state, see kpool_layout_update()
        bool     valid  = false;
        uint64_t n_add  = 0; // llama_kv_cells::seq_n_add() at the last update
        uint64_t n_rm   = 0; // llama_kv_cells::seq_n_rm() at the last update
        size_t   j_next = 0; // where the pool scan resumes
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// the last padded pool is always unused
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// in order mode the rank alone places a token: cells sharing a position (M-RoPE images) have
// distinct ranks
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// D147 (upstream #31243, adapted): pools are fixed by the positions relative to the sequence's
// first one, so the layout survives a plain append and only a sequence edit regroups it.
//
// deviation: upstream reads `llama_kv_cells::seq_pos_get()`, the (position, cell) index added in
// #32380. this fork's cells keep `map<position, count>` instead. a full rebuild scans the stream's
// cells and sorts them, O(n_ctx log n_ctx) per ubatch (0.6 ms per decoded token at 64K), so
// D147 keeps the layout of a sequence across ubatches the way upstream #32137 does:
//  - untouched sequence (no cell joined or left it): keep everything;
//  - plain append: the new members are exactly this ubatch's cells (checked with the per-sequence
//    add/remove counters of llama_kv_cells), appended after the kept prefix;
//  - an edit that only dropped the tail from the stale position on (speculative rollback):
//    cut the prefix there, then append;
//  - anything else (or no ubatch): full rebuild of that sequence.
// The pool scan resumes from j_next, so the result equals a full rebuild; LLAMA_KPOOL_VERIFY=1
// checks every update against one.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update(
        const llama_ubatch * ubatch, const llama_kv_cache::slot_info * sinfo, const stale_pos_t * stale) {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;
    const uint32_t n_kv        = mem_idx->get_size();

    static const bool verify = getenv("LLAMA_KPOOL_VERIFY") != nullptr;

    // tokens per stream of the slot info, token i sits in stream i / n_tps
    const uint32_t n_tps = sinfo && !sinfo->empty() ? (uint32_t) sinfo->size() : 0;
    const bool can_append = ubatch != nullptr && n_tps > 0 &&
        (uint64_t) n_tps * sinfo->n_stream() == ubatch->n_tokens;

    auto scan_full = [&](kpool_layout::seq & sq, const llama_kv_cells & cells, llama_seq_id s) {
        sq.cells.clear();
        sq.pools.clear();
        sq.j_next = 0;

        if (cells.seq_pos_min(s) < 0) {
            sq.pos_min = 0;
            return;
        }

        sq.cells.reserve(cells.seq_n(s));
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j) || !cells.seq_has(j, s)) {
                continue;
            }
            sq.cells.emplace_back(cells.pos_get(j), j);
        }
        std::sort(sq.cells.begin(), sq.cells.end());

        sq.pos_min = sq.cells.empty() ? 0 : sq.cells.begin()->first;
    };

    // the ubatch's members of sequence s appended after the kept prefix; false: rebuild instead
    auto append_ubatch = [&](kpool_layout::seq & sq, llama_seq_id s) {
        const size_t n_old = sq.cells.size();
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
                if (ubatch->seq_id[i][k] != s) {
                    continue;
                }
                const uint32_t is = i / n_tps;
                if ((uint32_t) sinfo->strm[is] != sq.strm) {
                    return false;
                }
                sq.cells.emplace_back(ubatch->pos[i], sinfo->idxs[is][i % n_tps]);
            }
        }
        std::sort(sq.cells.begin() + n_old, sq.cells.end());
        return n_old == 0 || n_old == sq.cells.size() || !(sq.cells[n_old] < sq.cells[n_old - 1]);
    };

    auto count_ubatch = [&](llama_seq_id s) {
        uint64_t n = 0;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
                n += ubatch->seq_id[i][k] == s;
            }
        }
        return n;
    };

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const uint32_t strm = unified ? 0 : mem_idx->get_stream(s);

        const uint64_t n_add = cells.seq_n_add(s);
        const uint64_t n_rm  = cells.seq_n_rm(s);

        bool keep = sq.valid && sq.strm == strm;
        if (keep && (n_add != sq.n_add || n_rm != sq.n_rm)) {
            keep = can_append && n_add == sq.n_add + count_ubatch(s) && !sq.cells.empty();
            if (keep && n_rm != sq.n_rm) {
                // only a tail drop from the stale position on can be cut, the count check below
                // confirms that exactly those cells left
                const llama_pos st = stale ? (*stale)[s] : POS_CLEAN;
                keep = st != POS_CLEAN && st > sq.pos_min;
                if (keep) {
                    const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(st, uint32_t(0)));
                    sq.cells.erase(cut, sq.cells.end());
                    while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                        sq.pools.pop_back();
                    }
                    sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
                }
            }
            keep = keep && append_ubatch(sq, s) &&
                sq.cells.size() == cells.seq_n(s) && cells.seq_pos_min(s) == sq.pos_min;
        }

        if (!keep) {
            sq.strm = strm;
            scan_full(sq, cells, s);
        }
        sq.valid = true;
        sq.n_add = n_add;
        sq.n_rm  = n_rm;

        // pools start at the first valid token, resume where the last scan stopped
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        if (verify) {
            kpool_layout::seq ref;
            ref.strm = strm;
            scan_full(ref, cells, s);
            std::vector<uint32_t> ref_pools;
            size_t jr = 0;
            if (hparams_idx.indexer_kpool_by_order) {
                for (; jr + kpool <= ref.cells.size(); jr += kpool) {
                    ref_pools.push_back((uint32_t) jr);
                }
            } else {
                while (jr + kpool <= ref.cells.size()) {
                    const llama_pos p0 = ref.cells[jr].first;
                    bool ok = (p0 - ref.pos_min) % (llama_pos) kpool == 0;
                    for (uint32_t k = 1; ok && k < kpool; ++k) {
                        ok = ref.cells[jr + k].first == p0 + (llama_pos) k;
                    }
                    if (ok) {
                        ref_pools.push_back((uint32_t) jr);
                        jr += kpool;
                    } else {
                        ++jr;
                    }
                }
            }
            GGML_ASSERT(ref.cells == sq.cells && ref_pools == sq.pools && ref.pos_min == sq.pos_min &&
                    "k-pool layout update diverged from a full rebuild");
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when
    // this is set: without it the reserved worst case is the dense graph, so ggml-alloc would
    // have to grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        // R176: one whole re-pool slice, see get_kpool_new_slice
        st.n_new       = std::min(st.n_pool_real, get_kpool_new_slice());
        st.n_new_g     = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    // D147: kept for every k-pool model, the layout update appends the ubatch's cells from it
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // sequence edits force the touched positions to re-pool
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // clear only after a successful ubatch
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // extend the pool layout with this ubatch's cells, then pick what it must re-pool
    if (res && kpool_track()) {
        // the stale positions are cleared after the first ubatch, later ones are plain appends
        mem->kpool_layout_update(&get_ubatch(),
                i_cur < sinfos_kpool.size() ? &sinfos_kpool[i_cur] : nullptr,
                &mem->mem_idx_stale_get());
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // derived from mem instead of being cached
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // pool indices can refer to other streams: these are full-storage views
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// D147: k-pool DSA indexer (qwen4exp QSA, upstream #30640/#30965/#31243)

// sizes only, used by the full cache context so get_n_kpool() works during graph reserve
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slots are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool
//    every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the
//    pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones
//    from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first
// ubatch of the next batch rebuilds them from the still-valid key rows, rewriting the (possibly
// different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which
// follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for
    // several sequences) share their pools, whose single pooled row they all read through
    // pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // a sequence edit invalidates only pools ending after the edited position
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an
    // image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph
    // keeps its shape as the count moves; reserve sizes the list for every pool the cache can
    // hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

uint32_t llama_memory_hybrid_idx_context::get_kpool_new_slice() const {
    static const uint32_t s_min = [] {
        const char * e = getenv("LLAMA_QSA_REPOOL_SLICE");
        const int    v = e != nullptr ? atoi(e) : 8192;
        return v <= 0 ? 0u : (uint32_t) v;
    }();

    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    const auto *   idx        = mem->get_mem_idx();
    const uint32_t n_pool_max = std::max(1u, idx->get_size() / mem->get_kpool() * idx->get_n_seq_max());
    if (s_min == 0) {
        return n_pool_max;
    }
    // every pool the cache can hold fits in KPOOL_NEW_SLICES_MAX slices, so the graph size stays bounded
    return std::max(s_min, (n_pool_max + KPOOL_NEW_SLICES_MAX - 1) / KPOOL_NEW_SLICES_MAX);
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    // an i32 mask is the visible run of pools of each token (begin, count), see build_inp_kpool
    const bool mask_range = pool_mask->type == GGML_TYPE_I32;
    GGML_ASSERT(pool_mask->ne[0] == (mask_range ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_prep
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // sequences present in this ubatch, only their pools are scored
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which
    // its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // pools per token in the selection
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // the tail slots, when selected, are the n_sel % kpool != 0 remainder
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // section k of new pool i, in the per-slice layout of the header
    const uint32_t n_slice = get_kpool_new_slice();
    auto npos_at = [&](uint32_t i, uint32_t k) -> int32_t & {
        const uint32_t s0 = i / n_slice * n_slice;
        const uint32_t sn = std::min(n_slice, n_new_g - s0);
        return npos[4*(size_t) s0 + (size_t) k*sn + (i - s0)];
    };

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // the pooled key lives in the last member's row
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member. R183: read from the attention
                    // cache, which has the same cells: the indexer cache has no rope, so its state leaves the 2D part
                    // of a position out, and a pool across the end of a restored chat got the wrong rotation
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_attn()->get_cells(s).ext_get(c);
                    npos_at(i_new, 0) = sq.cells[j].first;
                    npos_at(i_new, 1) = e.y;
                    npos_at(i_new, 2) = e.x;
                    npos_at(i_new, 3) = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete
    // pools are read. Each entry takes its own cell, entries sharing one would write it from
    // several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }
    // the graph writes the pooled keys into these rows, also outside the cells of this ubatch
    mem->get_mem_idx()->get_parked().touch(nrep, n_new_g);

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it: the pools of a sequence
    // are laid out in order, so the visible ones are the run [p0, p0 + nv)
    auto fill_mask = [&](auto * data, auto keep, auto drop) {
        using T = std::remove_pointer_t<decltype(data)>;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));

            if constexpr (std::is_same_v<T, int32_t>) {
                data[2*(size_t) i + 0] = (int32_t) p0;
                data[2*(size_t) i + 1] = (int32_t) nv;
            } else {
                T * row = data + (size_t) i*n_pool;
                std::fill(row, row + n_pool, drop);
                std::fill(row + p0, row + p0 + nv, keep);
            }

            // finite visible pools occupy the first min(nv, n_top) ranked slots
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (mask_range) {
        fill_mask((int32_t *) pool_mask->data, 0, 0);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
    } else {
        fill_mask((float *) pool_mask->data, 0.0f, -INFINITY);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
