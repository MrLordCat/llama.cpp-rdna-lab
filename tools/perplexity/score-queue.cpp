#include "score-queue.h"

#include "ggml.h"
#include "log.h"

#include "../../src/llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <thread>

// one that is computed, one that the last device still computes, one that is read or written
static constexpr int    N_JOBS       = 3;
static constexpr size_t MAX_JOBS_MEM = 4ull << 30;  // a row takes 0.5 MB, and 1 MB more when it is scored on the host

struct score_queue::job::data {
    // what one graph gave
    struct part {
        int32_t       first;    // of the logits in the vocabulary
        int           n;        // logits per row
        int           n_rows;
        int           output;   // number of its first row in the batch
        size_t        parts;    // where its results are
        const float * logits;   // on the host, when they are scored there
    };

    ggml_backend_buffer_t buffer = nullptr;
    int32_t *             targets = nullptr;          // per output
    int32_t *             slots   = nullptr;
    ggml_backend_score_part * parts = nullptr;
    size_t                n_parts = 0;                // capacity
    size_t                used    = 0;
    int                   outputs = 0;                // so far, those of a second half are not counted
    std::vector<part>     graphs;
    ggml_backend_buffer_t logits  = nullptr;          // max_outputs rows
    std::map<ggml_backend_t, ggml_backend_event_t> events;
    std::vector<ggml_backend_t> backends;             // that work on this job
    bool                  busy    = false;

    ~data() {
        for (auto & e : events) {
            if (e.second) {
                ggml_backend_event_free(e.second);
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_backend_buffer_free(logits);
    }
};

static ggml_backend_score_rows_t score_rows_of(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (ggml_backend_score_rows_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_score_rows") : nullptr;
}

score_queue::score_queue(llama_context * ctx, score_mode mode, int max_outputs, int n_decodes, callback done, callback load, callback store) :
        ctx(ctx), mode(mode), n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))), max_outputs(max_outputs),
        stride(2*((n_vocab + 1)/2) + 4), done(std::move(done)),
        load(std::move(load)), store(std::move(store)) {
    for (size_t i = 0; i < ggml_backend_dev_count() && buft == nullptr; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (score_rows_of(dev)) {
            buft = ggml_backend_dev_host_buffer_type(dev);
        }
    }
    const size_t sz_rows = mode == SCORE_NLL ? 0 : max_outputs * stride * sizeof(uint16_t);
    const size_t sz_job  = sz_rows + (buft ? 0 : max_outputs * n_vocab * sizeof(float));
    if (buft == nullptr) {
        buft = ggml_backend_cpu_buffer_type();
    }

    jobs.resize(std::max<size_t>(1, std::min<size_t>({ (size_t) N_JOBS, (size_t) n_decodes, MAX_JOBS_MEM / std::max<size_t>(sz_job, 1) })));
    for (auto & j : jobs) {
        j.d = std::make_shared<job::data>();
        auto & d = *j.d;
        // one more part per row, as each half of a split row is rounded up
        d.n_parts = (size_t) max_outputs * (n_vocab / GGML_SCORE_PART + 2);
        const size_t sz_ids   = GGML_PAD(max_outputs * sizeof(int32_t), 64);
        const size_t sz_parts = GGML_PAD(d.n_parts * sizeof(ggml_backend_score_part), 64);
        d.buffer = ggml_backend_buft_alloc_buffer(buft, 2*sz_ids + sz_parts + sz_rows);
        if (d.buffer == nullptr) {
            d.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 2*sz_ids + sz_parts + sz_rows);
        }
        GGML_ASSERT(d.buffer != nullptr);
        char * p = (char *) ggml_backend_buffer_get_base(d.buffer);
        d.targets = (int32_t *) p;
        d.slots   = (int32_t *) (p + sz_ids);
        d.parts   = (ggml_backend_score_part *) (p + 2*sz_ids);
        j.rows16  = mode == SCORE_NLL ? nullptr : (uint16_t *) (p + 2*sz_ids + sz_parts);
    }

    llama_set_logits_sink(ctx, [](ggml_backend_t backend, const ggml_tensor * logits, int32_t first, const int32_t * batch_index, void * self) {
        return ((score_queue *) self)->take(backend, logits, first, batch_index);
    }, this);
}

score_queue::~score_queue() {
    llama_set_logits_sink(ctx, nullptr, nullptr);  // waits for the devices
    loaded();
    stored();
}

bool score_queue::loaded() {
    if (io_load.valid()) {
        io_ok = io_load.get() && io_ok;
    }
    return io_ok;
}

bool score_queue::stored() {
    if (io_store.valid()) {
        io_ok = io_store.get() && io_ok;
    }
    storing = nullptr;
    return io_ok;
}

const char * score_queue::where() const {
    return on_device ? (on_host ? "on the device and the host" : "on the device") : "on the host";
}

score_queue::job * score_queue::next() {
    job & j = jobs[head];
    if (j.d->busy && !complete(j)) {
        return nullptr;
    }
    if (storing == &j && !stored()) {
        return nullptr;
    }
    // the last device may still compute the newest job, the one before that is ready: its rows are stored while the next one is decoded
    if (jobs.size() > 2) {
        job & ready = jobs[(head + jobs.size() - 2) % jobs.size()];
        if (ready.d->busy && !complete(ready)) {
            return nullptr;
        }
    }
    j.row_of_token.clear();
    j.target.clear();
    return &j;
}

bool score_queue::decode(job & j, const llama_batch & batch) {
    GGML_ASSERT(&j == &jobs[head]);
    GGML_ASSERT((int) j.row_of_token.size() == batch.n_tokens && (int) j.target.size() <= max_outputs);
    auto & d = *j.d;
    d.used    = 0;
    d.outputs = 0;
    d.graphs.clear();
    d.backends.clear();

    if (load) {
        io_load = std::async(std::launch::async, [this, &j] { return load(j); });
    }
    current = &j;
    const int ret = llama_decode(ctx, batch);
    current = nullptr;
    if (!loaded() || ret != 0) {
        return false;
    }
    for (auto * backend : d.backends) {
        auto & event = d.events[backend];
        if (event == nullptr) {
            event = ggml_backend_event_new(ggml_backend_get_device(backend));
        }
        if (event != nullptr) {
            ggml_backend_event_record(event, backend);
        }
    }
    d.busy = true;
    head = (head + 1) % jobs.size();
    return true;
}

bool score_queue::finish() {
    for (size_t i = 0; i < jobs.size(); ++i) {
        job & j = jobs[(head + i) % jobs.size()];
        if (j.d->busy && !complete(j)) {
            return false;
        }
    }
    return stored();
}

bool score_queue::take(ggml_backend_t backend, const ggml_tensor * logits, int32_t first, const int32_t * batch_index) {
    if (current == nullptr || !loaded()) {
        return false;
    }
    job  & j = *current;
    auto & d = *j.d;
    const int n      = (int) logits->ne[0];
    const int n_rows = (int) logits->ne[1];
    if (first > 0) {
        d.outputs -= n_rows;  // the other half of the same rows
    }
    GGML_ASSERT(d.outputs + n_rows <= max_outputs);
    if (std::find(d.backends.begin(), d.backends.end(), backend) == d.backends.end()) {
        d.backends.push_back(backend);
    }

    job::data::part g = { first, n, n_rows, d.outputs, d.used, nullptr };
    for (int i = 0; i < n_rows; ++i) {
        const int32_t row = j.row_of_token[batch_index[i]];
        d.slots  [d.outputs + i] = row;
        d.targets[d.outputs + i] = row < 0 ? -1 : j.target[row];
    }

    ggml_backend_score_args args = {};
    args.first   = first;
    args.targets = d.targets + d.outputs;
    args.slots   = d.slots   + d.outputs;
    args.base    = mode == SCORE_KLD   ? j.rows16 : nullptr;
    args.quant   = mode == SCORE_QUANT ? j.rows16 : nullptr;
    args.stride  = stride;
    args.parts   = d.parts + d.used;
    const auto score_rows = score_rows_of(ggml_backend_get_device(backend));
    // the scale of a quantized row needs all of it in one place
    const bool whole = n == n_vocab;
    if (score_rows != nullptr && (whole || mode != SCORE_QUANT) && score_rows(backend, logits, &args)) {
        d.used += (size_t) n_rows * ((n + GGML_SCORE_PART - 1) / GGML_SCORE_PART);
        GGML_ASSERT(d.used <= d.n_parts);
        on_device = true;
    } else {
        const size_t sz_row = n_vocab * sizeof(float);
        if (d.logits == nullptr) {
            auto * host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            d.logits = ggml_backend_buft_alloc_buffer(host ? host : ggml_backend_cpu_buffer_type(), max_outputs * sz_row);
            if (d.logits == nullptr) {
                return false;
            }
        }
        char * dst = (char *) ggml_backend_buffer_get_base(d.logits) + d.outputs * sz_row;
        if (whole) {
            ggml_backend_tensor_get_async(backend, const_cast<ggml_tensor *>(logits), dst, 0, n_rows * sz_row);
        } else {
            for (int i = 0; i < n_rows; ++i) {
                ggml_backend_tensor_get_async(backend, const_cast<ggml_tensor *>(logits), dst + i*sz_row + first*sizeof(float),
                        i*n*sizeof(float), n*sizeof(float));
            }
        }
        g.logits = (const float *) dst;
        on_host  = true;
    }
    d.graphs.push_back(g);
    d.outputs += n_rows;
    return true;
}

bool score_queue::complete(job & j) {
    auto & d = *j.d;
    for (auto * backend : d.backends) {
        auto * event = d.events[backend];
        if (event != nullptr) {
            ggml_backend_event_synchronize(event);
        } else {
            llama_synchronize(ctx);
        }
    }
    d.busy = false;

    j.scored.assign(j.target.size(), scored_row {});
    for (auto & r : j.scored) {
        r.max_logit = -INFINITY;
        r.imax      = -1;
        r.imax_base = -1;
    }
    std::vector<int32_t> max_base(j.target.size(), -1);
    std::vector<std::pair<int32_t, const float *>> on_cpu;
    for (const auto & g : d.graphs) {
        const int n_parts = (g.n + GGML_SCORE_PART - 1) / GGML_SCORE_PART;
        for (int i = 0; i < g.n_rows; ++i) {
            const int32_t row = d.slots[g.output + i];
            if (row < 0) {
                continue;
            }
            scored_row & r = j.scored[row];
            if (g.logits != nullptr) {
                if (g.first == 0) {
                    on_cpu.emplace_back(row, g.logits + (size_t) i*n_vocab);
                }
                continue;
            }
            const int at = j.target[row] - g.first;
            float low = INFINITY;
            for (int p = 0; p < n_parts; ++p) {
                const auto & s = d.parts[g.parts + (size_t) i*n_parts + p];
                if (s.max > r.max_logit) {
                    r.sum_exp   = r.sum_exp * std::exp((double) r.max_logit - s.max) + s.sum_exp;
                    r.max_logit = s.max;
                    r.imax      = s.imax;
                } else {
                    r.sum_exp  += s.sum_exp * std::exp((double) s.max - r.max_logit);
                }
                r.kld_a += s.kld_a;
                r.kld_b += s.kld_b;
                if (s.max_base > max_base[row]) {
                    max_base[row] = s.max_base;
                    r.imax_base   = s.imax_base;
                }
                if (p == at / GGML_SCORE_PART && at >= 0) {
                    r.logit = s.logit;
                }
                low = std::min(low, s.min);
            }
            if (mode == SCORE_QUANT) {
                // the arithmetic of score_row_quantize
                low = std::max(low, r.max_logit - 16);
                const float header[2] = { (r.max_logit - low)/65535.f, low - r.max_logit - (float) std::log(r.sum_exp) };
                memcpy(j.rows16 + row*stride, header, sizeof(header));
            }
        }
    }

    if (!on_cpu.empty()) {
        std::atomic<size_t> next_row { 0 };
        const auto work = [&] {
            for (size_t i; (i = next_row++) < on_cpu.size(); ) {
                const int32_t row = on_cpu[i].first;
                const float * x   = on_cpu[i].second;
                scored_row & r = j.scored[row];
                switch (mode) {
                    case SCORE_NLL:   score_row_nll     (x, n_vocab, r); break;
                    case SCORE_QUANT:
                        score_row_quantize(x, n_vocab, j.rows16 + row*stride, r);
                        std::fill(j.rows16 + row*stride + 4 + n_vocab, j.rows16 + (row + 1)*stride, (uint16_t) 0);
                        break;
                    case SCORE_KLD:   score_row_kld     (x, j.rows16 + row*stride, n_vocab, r); break;
                }
                r.logit = x[j.target[row]];
            }
        };
        std::vector<std::thread> workers(std::max(1u, std::thread::hardware_concurrency()) - 1);
        for (auto & w : workers) {
            w = std::thread(work);
        }
        work();
        for (auto & w : workers) {
            w.join();
        }
    }
    if (!done(j)) {
        return false;
    }
    if (store) {
        if (!stored()) {
            return false;
        }
        storing  = &j;
        io_store = std::async(std::launch::async, [this, &j] { return store(j); });
    }
    return true;
}
