#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-state-copy.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_kv_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

struct llama_context {
    void set_logits_sink(llama_logits_sink sink, void * user_data);

    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();
    void sched_release_inactive_pp();
    void sched_cache_nextn_tg();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // D165 H5: top-k logits readback
    void    set_logits_topk(int32_t k, bool keep_full);
    int32_t get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** vals);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    // Upstream-port: NextN embeddings (spec decoding hidden handoff)
    void    set_embeddings_nextn(bool value, bool masked);
    void    set_nextn_tg_cache(bool enabled);
    bool    set_kv_groups(bool enabled);
    bool    get_kv_groups_active() const { return kv_groups.active; }
    void    prepare_kv_groups(int32_t n_min);
    bool    kv_groups_ready(uint32_t n_tokens);
    bool    draft_state_save(uint32_t n_rows);
    void    draft_state_back();

    // R228, see llama_beside_init in llama-ext.h. Of the context that checks:
    llama_context * beside_init();
    bool            idle() const;
    // of the one that drafts:
    bool beside_begin(llama_context & mtp);
    bool beside_active() const;
    void beside_refresh();
    void beside_end(llama_context & mtp);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    void set_embeddings_nextn_device(bool enabled);
    void set_embeddings_nextn_device_capture(bool enabled);
    bool set_nextn_device_input(llama_context * src, uint32_t first_row, uint32_t n_rows);
    void clear_nextn_device_input();
    bool select_nextn_device_row(uint32_t row, const llama_context * via);

    // R200: see llama_decode_late_begin
    bool late_begin();
    bool late_token(llama_token token);

    void    set_embeddings_layer_inp(uint32_t lid, bool enable);
    float * get_embeddings_layer_inp(uint32_t lid);
    void    set_nextn_layer_offset(int32_t offset);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);

    // LLAMA_STATE_SEQ_FLAGS_ASYNC: dst is written by the next synchronize(); 0 = not possible, nothing done
    size_t state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // R183: parked states, see llama_state_park
    int32_t state_park         (llama_seq_id seq_id, llama_pos p_keep);
    bool    state_unpark       (int32_t id);
    void    state_park_drop    (int32_t id);
    size_t  state_park_size    (int32_t id, uint32_t n_rows) const;
    size_t  state_park_get_data(int32_t id, uint8_t * dst, size_t size);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors from backend into host-side embd_layer_inp buffers
    void extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    // D165 H5: the logits top-k the graphs are built with (0: no top-k tail)
    int32_t graph_logits_topk() const;
    // R183: get the full logits after a top-k readback that keeps them; false: they are not available
    bool    logits_full_fetch();
    // R176: the k the schedulers are reserved with for a requested k: 0 for 0, else a power of two >= 64
    static int32_t logits_topk_capacity(int32_t k);
    static bool    logits_topk_reserve_enabled();

    llm_graph_cb graph_get_cb() const;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    uint8_t * state_pinned_staging(size_t size);
    bool state_pinned_alloc(ggml_backend_buffer_ptr & buf, size_t size);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    std::unique_ptr<llama_memory_i> memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // Upstream-port: NextN embeddings output ([n_outputs][n_embd] when masked,
    // [n_batch_tokens][n_embd] dense when unmasked)
    buffer_view<float> embd_nextn = {nullptr, 0};

    struct nextn_device_output_state {
        bool enabled = false;
        bool capture_enabled = false;
        std::vector<uint8_t> meta;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        ggml_tensor * tensor = nullptr;
        ggml_backend_t backend = nullptr;
        uint32_t rows_capacity = 0;
        uint32_t rows_valid = 0;
        uint32_t sparse_rows_end = 0; // R173 3v: end of the sparse block staged above the tail rows
    } nextn_device_output;

    struct nextn_device_input_state {
        const ggml_tensor * tensor = nullptr;
        ggml_backend_t backend = nullptr;
        uint32_t first_row = 0;
        uint32_t n_rows = 0;
    } nextn_device_input;

    // R200: the backends of ctx_other that share their queue with one of this context, and that one
    std::vector<std::pair<ggml_backend_t, ggml_backend_t>> shared_queues;

    // R200: backends that hold launches back until they are told
    std::vector<std::pair<ggml_backend_t, void (*)(ggml_backend_t)>> flush_fns;

    // R200: the graph that waits for its token
    struct late_state {
        bool (*begin)(ggml_backend_t)               = nullptr;
        bool (*patch)(ggml_backend_t, const void *) = nullptr;
        void (*open) (ggml_backend_t)               = nullptr;
        ggml_backend_t backend = nullptr; // where it waits
        ggml_backend_t second  = nullptr; // R201: the device that computes the other half of its logits
    } late;
    void late_open();

    // R215: attention over groups of KV cells, for drafts only
    struct kv_groups_state {
        bool (*begin)(ggml_backend_t, int, ggml_tensor * const *, ggml_tensor * const *, int, int, int) = nullptr;
        int  (*feed) (ggml_backend_t, int, ggml_tensor * const *, ggml_tensor * const *, int, int, int) = nullptr;
        ggml_backend_t backend = nullptr;  // the only device
        int32_t n_min = -1;     // R216: groups are made in the background behind so many cells, < 0: no
        bool on     = false;
        bool active = false;  // the last batch ran on groups
        bool fed    = false;  // the device keeps something made of the KV: every write has to be told
        std::vector<ggml_tensor *> k, v;
    } kv_groups;
    bool kv_groups_open();
    void kv_groups_begin(const llama_ubatch & ubatch);
    llama_kv_cache * kv_groups_cache() const;

    // R220: the recurrent state before a draft, in pinned memory. The copies wait in the queue of the device like a batch
    struct draft_state;
    std::unique_ptr<draft_state> draft;

    // R228
    struct beside_state {
        // of the context that checks
        bool (*open)   (ggml_backend_t, ggml_backend_t, void *, size_t) = nullptr;
        void (*refresh)(ggml_backend_t, int) = nullptr;
        bool (*idle)   (ggml_backend_t) = nullptr;
        bool on = false;  // the other one has its state, and the memory for it
        // of the one that drafts: the compute buffer for prompts of the other
        ggml_backend_buffer_t buf  = nullptr;
        void *                base = nullptr;
        size_t                size = 0;
    } beside;
    ggml_backend_buffer_t beside_buffer() const;
    void beside_revoke();
    void share_queues(llama_context & other);

    // R220: tells the devices which cells of the KV the next batch leaves as they are, so that they can fetch them from RAM early
    struct kv_stream_state {
        using tell_t = void (*)(ggml_backend_t, int);
        std::vector<std::pair<ggml_backend_t, tell_t>> to;
        std::vector<ggml_tensor *> k, v;
        bool     open = false;
        uint32_t told = 0;
    } kv_stream;
    void kv_stream_tell(const llama_ubatch & ubatch);

    bool ensure_nextn_device_output(ggml_backend_t backend, uint32_t n_rows);
    bool store_nextn_device_output(ggml_backend_t backend, const ggml_tensor * src, uint32_t first_row, uint32_t n_rows, uint32_t capacity);

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.embeddings_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // D165 H5: k largest logits per output row (instead of the full logits) when logits_topk > 0
    int32_t logits_topk      = 0; // requested for the next decodes (target contexts only)
    int32_t logits_topk_max  = 0; // R183: the largest k asked for so far, see graph_logits_topk
    int32_t logits_topk_last = 0; // what the last decode produced (0 = full logits)
    bool    logits_topk_keep = false; // R183: the next decodes keep the full logits readable
    // R183: the full logits next to a top-k readback: still on the device (tensor), or in logits.data (ready)
    struct {
        ggml_tensor * tensor = nullptr;
        ggml_tensor * half[2] = {}; // R201
        bool          ready  = false;
    } logits_full;
    std::vector<llama_token> logits_topk_ids;
    std::vector<float>       logits_topk_vals;

    // R201: the lists of the two halves of the vocabulary (llm_graph_result::t_half) and the rows that are to be put together
    struct {
        std::vector<llama_token> ids[2];
        std::vector<float>       vals[2];
        std::vector<int64_t>     rows;
    } topk_half;
    void merge_topk_halves();

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;    // PP scheduler: sized for ubatch (large compute buffer)
    ggml_backend_sched_ptr sched_tg; // TG scheduler: sized for a small decode/verify window

    llama_logits_sink logits_sink      = nullptr;  // R219
    void *            logits_sink_data = nullptr;
    ggml_backend_sched_ptr sched_tg_nextn_cache; // warmed NextN TG scheduler retained across windowed prefill
    bool sched_is_tg = false;        // which scheduler is currently active in sched
    uint32_t sched_tg_max_seq_tokens = 1;
    bool sched_drop_inactive_pp = false;
    bool sched_pp_tail = false;      // R208: the ubatches of this decode() stay on the PP scheduler, short ones too
    bool sched_cache_nextn_tg_enabled = false;
    bool sched_tg_nextn_cache_masked = false;

    bool sched_need_reserve = true;
    uint32_t sched_reserve_pp_outputs = 1;
    uint32_t sched_reserved_pp_outputs = 0;
    // R176: the top-k capacity of the last reserve (logits_topk_capacity, 0: no tail). The top-k tail (4 nodes)
    // changes the graph topology; real graphs that differ from the reserve graph re-plan the compute buffers on
    // every ubatch as the KV grows, and at 475K that grew them past the card (the server sets the top-k only
    // after the reserve at load). R183: the graphs keep the tail from the first request that wants it, at the
    // capacity of the largest k, also for requests that read the full logits. Only a larger k reserves again: a
    // full reserve takes 25-40 ms, and on a nearly full card under WDDM it can land the new buffers in shared memory
    int32_t sched_reserved_logits_topk = 0;
    // V174 fix 4 (reserve ladder): the ubatch the PP scheduler is reserved for and decode() splits batches into;
    // cparams.n_ubatch unless a prompt reserve failed and decode() retried it at a smaller size
    uint32_t n_ubatch_run = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    // R177: the expert arena of a ROCm device (ggml-cuda, runtime_buffers.inc). The PP scheduler's compute buffers come
    // from it, and the backend is told which phase follows, so that decode uses their VRAM for cached experts.
    std::vector<ggml_backend_buffer_type_t> backend_buft_pp;
    void (*expert_arena_set_decode)(ggml_backend_t backend, bool decode) = nullptr;
    // tokens of one decode graph that the caches surely serve, 0 = not known yet
    int  (*expert_arena_batch)(ggml_backend_t backend, int n_used) = nullptr;
    // the ubatch of a batch short enough to stay on the decode scheduler, 0 = run it as a prompt
    uint32_t expert_arena_ubatch(uint32_t n_tokens) const;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_prev_tg; // separate graph cache for TG mode
    llm_graph_result_ptr gf_res_prev_tg_nextn_cache;
    llm_graph_result_ptr gf_res_reserve;

    // D148: extra TG (scheduler, graph) slots for MTP-related contexts. The MTP draft context
    // alternates the 1-row draft and the (1 + accepted)-row catch-up, and the target alternates
    // verify widths; with one graph slot every call rebuilt and re-split its graph. Each slot
    // keeps its own scheduler, so a parked graph stays allocated and is reused as is.
    // Front = most recently used. LLAMA_TG_GRAPH_SLOTS (draft) / LLAMA_TG_GRAPH_SLOTS_TARGET set the count.
    struct tg_graph_slot {
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
    };
    std::vector<tg_graph_slot> tg_graph_slots;
    uint32_t tg_graph_slots_max      = 0;
    bool     tg_graph_slots_asked    = false; // R236: LLAMA_TG_GRAPH_SLOTS_TARGET is set: also for a target without MTP and without replay
    size_t   tg_graph_slot_max_nodes = 0;
    // D169 v2.4: n_rs_seq raised for long drafts (ngram v2); the target alternates the decode width and the
    // up to (n_rs_seq + 1)-row verify, each switch rebuilt and re-split the graph (5-7 ms on Qwen4). Two TG
    // graph slots by default (LLAMA_TG_GRAPH_SLOTS_TARGET)
    bool     tg_wide_verify          = false;

    bool tg_graph_slots_active(const llama_ubatch & ubatch) const;
    void tg_graph_slots_reset();

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // Reusable backend-pinned host buffer for state checkpoint transfers.
    ggml_backend_buffer_ptr buf_state_staging;

    // state copies queued behind the submitted work: the devices write into pinned staging, the owner of dst gets the
    // data when the copy is waited for. Two are enough: the older one ends while the newest ubatch is computed
    struct state_async_copy {
        ggml_backend_buffer_ptr             buf;
        std::vector<ggml_backend_event_ptr> events;   // one per device that takes part, in backend order
        std::vector<bool>                   used;
        uint8_t *                           dst  = nullptr;   // nullptr = idle
        size_t                              size = 0;

        struct part { std::string name; size_t offset; size_t size; };
        std::vector<part> parts;   // LLAMA_CHECKPOINT_HASH=1 only
    };
    state_async_copy state_async[2];
    int              state_async_next = 0;

    void state_async_finish(state_async_copy & copy);

    llama_state_copy state_copy { backends };

    int32_t state_park_last = 0;

    // the parked states: their rows are in the memory
    struct state_parked_info {
        llama_seq_id         seq_id = 0;
        std::vector<uint8_t> data;     // what the model adds (llama_model::state_seq_write)
        std::vector<uint8_t> copy;     // the whole state, LLAMA_STATE_PARK_VERIFY=1 only
    };
    std::map<int32_t, state_parked_info> state_parked;

    bool     state_park_write(int32_t id, llama_io_write_i & io) const;
    // LLAMA_STATE_PARK_VERIFY=1. id_park > 0: a parked state
    std::vector<uint8_t> state_copy_get(llama_seq_id seq_id, int32_t id_park);
    void state_verify(llama_seq_id seq_id, int32_t id_park, const std::vector<uint8_t> & ref, const char * what);

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

    // D143 opt-in protocol; appended fields preserve the preceding layout.
    using d143_check_fn = ggml_status (*)(ggml_backend_t);
    struct d143_backend_hooks {
        ggml_backend_t backend;
        d143_check_fn begin;
        d143_check_fn finish;
    };
    std::vector<d143_backend_hooks> d143_hooks;
    bool d143_hooks_initialized = false;
    bool d143_poisoned = false;
    bool d143_begin_batch();
    void d143_finish_batch();
};
