#pragma once

#include "score-rows.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <vector>

enum score_mode {
    SCORE_NLL,    // max, sum of exp, logit of the target
    SCORE_QUANT,  // and the log-probs in 16 bits, for --kl-divergence-base
    SCORE_KLD,    // and the KL divergence from such log-probs
};

struct scored_row : score_row {
    float logit;  // of the target
};

// R219: the rows of a few decodes in flight. While the devices compute the next batch, the rows of the ones before are scored: on the device
// that holds the logits if its backend can do that (ggml_backend_score_rows), else on the host. Before, both waited for each other
struct score_queue {
    struct job {
        // for the caller. A row is a token of the batch with logits and a target
        int chunk    = 0;  // the first one
        int n_chunks = 0;
        int pos0     = 0;  // position of the first row of every chunk
        std::vector<int32_t>    row_of_token;   // per token of the batch, -1: no row
        std::vector<int32_t>    target;         // per row
        uint16_t *              rows16 = nullptr;  // SCORE_QUANT: written, SCORE_KLD: read by load(); row_stride() per row
        std::vector<scored_row> scored;         // per row, when done

    private:
        friend struct score_queue;
        struct data;
        std::shared_ptr<data> d;
    };

    using callback = std::function<bool(job &)>;  // false: stop

    // max_outputs: tokens with logits in one batch at most, n_decodes: batches that will come.
    // done: a job is scored. load and store read and write rows16 in a thread of their own, or nullptr: load while the batch is decoded, store
    // after done. All three get the jobs in their order
    score_queue(llama_context * ctx, score_mode mode, int max_outputs, int n_decodes, callback done, callback load, callback store);
    ~score_queue();

    score_queue(const score_queue &) = delete;
    score_queue & operator=(const score_queue &) = delete;

    // values of a row of rows16: scale and minimum in the first 4, then one for each token
    size_t row_stride() const { return stride; }

    // the job for the next decode, once its memory is free. nullptr: a callback returned false
    job * next();

    // decodes, with the outputs of the batch scored as next() was filled in
    bool decode(job & j, const llama_batch & batch);

    // waits for all jobs, in order
    bool finish();

    const char * where() const;  // the rows were scored

private:
    bool complete(job & j);
    bool take(ggml_backend_t backend, const ggml_tensor * logits, int32_t first, const int32_t * batch_index);
    bool loaded();  // waits for load
    bool stored();  // waits for store

    llama_context * ctx;
    score_mode      mode;
    int             n_vocab;
    int             max_outputs;
    size_t          stride;
    callback        done;
    callback        load;
    callback        store;
    std::vector<job> jobs;
    size_t          head    = 0;  // the next one to be used
    job *           current = nullptr;
    job *           storing = nullptr;
    std::future<bool> io_load;
    std::future<bool> io_store;
    bool            io_ok     = true;
    bool            on_device = false;
    bool            on_host   = false;
    ggml_backend_buffer_type_t buft = nullptr;  // of the memory that a device reads and writes
};
