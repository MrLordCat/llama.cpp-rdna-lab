#include "llama-state-copy.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>

static constexpr size_t STAGED_PIECE = 4u << 20;

struct llama_state_copy::lane {
    struct dma {
        ggml_tensor * tensor;
        size_t        offset;
        size_t        size;
        size_t        at; // in the staging piece
    };
    struct part {
        uint8_t * host;
        size_t    size;
        size_t    at;
    };
    struct piece {
        std::vector<dma>  dmas;  // rows that follow each other in a tensor are one transfer
        std::vector<part> parts;
    };

    ggml_backend_t      backend = nullptr;
    std::vector<piece>  pieces;
    std::atomic<size_t> next{0};

    lane(ggml_backend_t backend, std::vector<llama_tensor_range> ranges) : backend(backend) {
        std::sort(ranges.begin(), ranges.end(), [](const llama_tensor_range & a, const llama_tensor_range & b) {
            return a.tensor != b.tensor ? a.tensor < b.tensor : a.offset < b.offset;
        });

        size_t used = STAGED_PIECE;
        for (const auto & r : ranges) {
            for (size_t done = 0; done < r.size;) {
                if (used == STAGED_PIECE) {
                    pieces.emplace_back();
                    used = 0;
                }
                auto & p = pieces.back();

                const size_t n = std::min(r.size - done, STAGED_PIECE - used);
                if (!p.dmas.empty() && p.dmas.back().tensor == r.tensor && p.dmas.back().offset + p.dmas.back().size == r.offset + done) {
                    p.dmas.back().size += n;
                } else {
                    p.dmas.push_back({ r.tensor, r.offset + done, n, used });
                }
                p.parts.push_back({ r.host + done, n, used });

                used += n;
                done += n;
            }
        }
    }

    // one thread: takes pieces until none is left
    void run(uint8_t * mem, bool to_host) {
        ggml_backend_event_ptr event(ggml_backend_event_new(ggml_backend_get_device(backend)));
        GGML_ASSERT(event);

        for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
            const auto & p = pieces[i];
            if (!to_host) {
                for (const auto & c : p.parts) {
                    memcpy(mem + c.at, c.host, c.size);
                }
            }
            for (const auto & d : p.dmas) {
                if (to_host) {
                    ggml_backend_tensor_get_async(backend, d.tensor, mem + d.at, d.offset, d.size);
                } else {
                    ggml_backend_tensor_set_async(backend, d.tensor, mem + d.at, d.offset, d.size);
                }
            }
            ggml_backend_event_record(event.get(), backend);
            ggml_backend_event_synchronize(event.get());
            if (to_host) {
                for (const auto & c : p.parts) {
                    memcpy(c.host, mem + c.at, c.size);
                }
            }
        }
    }
};

void llama_state_copy::copy(const std::vector<llama_tensor_range> & ranges, bool to_host) {
    // LLAMA_STATE_COPY_THREADS: threads per device, 0 = one copy call per range
    static const int n_threads = [] {
        const char * v = std::getenv("LLAMA_STATE_COPY_THREADS");
        return v == nullptr ? 4 : std::clamp(std::atoi(v), 0, 16);
    }();
    static const bool use_batch = [] {
        const char * v = std::getenv("LLAMA_CHECKPOINT_BATCH_READ");
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }();

    struct batch {
        std::vector<llama_tensor_range> device; // in the device's own memory
        std::vector<llama_tensor_range> other;  // memory of the device's host buffer types
    };
    std::vector<batch>              batches(backends.size());
    std::vector<llama_tensor_range> fallback;

    for (const auto & r : ranges) {
        if (r.size == 0) {
            continue;
        }
        const ggml_backend_buffer_t      buffer = r.tensor->view_src ? r.tensor->view_src->buffer : r.tensor->buffer;
        const ggml_backend_buffer_type_t buft   = ggml_backend_buffer_get_type(buffer);
        const ggml_backend_dev_t         dev    = ggml_backend_buft_get_device(buft);

        size_t b = 0;
        while (b < backends.size() && ggml_backend_get_device(backends[b].get()) != dev) {
            ++b;
        }
        if (b == backends.size() || !use_batch) {
            fallback.push_back(r);
        } else if (dev != nullptr && buft == ggml_backend_dev_buffer_type(dev)) {
            batches[b].device.push_back(r);
        } else {
            batches[b].other.push_back(r);
        }
    }

    // ROCm only: its copies are ordered by the stream and may be submitted from any thread
    std::vector<std::unique_ptr<lane>> lanes;
    for (size_t b = 0; b < backends.size(); ++b) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backends[b].get());
        if (n_threads == 0 || batches[b].device.empty() || strncmp(ggml_backend_dev_name(dev), "ROCm", 4) != 0) {
            continue;
        }
        const size_t size = STAGED_PIECE*n_threads*backends.size();
        if (!staging) {
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
            staging.reset(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, size) : nullptr);
            if (!staging || ggml_backend_buffer_get_type(staging.get()) != host_buft) {
                staging.reset();
                break;
            }
        }
        streams.resize(backends.size());
        if (!streams[b]) {
            streams[b].reset(ggml_backend_dev_init(dev, nullptr));
            if (!streams[b]) {
                break;
            }
            ggml_backend_synchronize(streams[b].get()); // creates the stream before the threads share it
        }
        lanes.push_back(std::make_unique<lane>(streams[b].get(), std::move(batches[b].device)));
        batches[b].device.clear();
    }

    // submit every device before waiting, so that their transfers overlap
    for (size_t b = 0; b < backends.size(); ++b) {
        for (const auto * list : { &batches[b].device, &batches[b].other }) {
            for (const auto & r : *list) {
                if (to_host) {
                    ggml_backend_tensor_get_async(backends[b].get(), r.tensor, r.host, r.offset, r.size);
                } else {
                    ggml_backend_tensor_set_async(backends[b].get(), r.tensor, r.host, r.offset, r.size);
                }
            }
        }
    }

    if (!lanes.empty()) {
        uint8_t * mem = (uint8_t *) ggml_backend_buffer_get_base(staging.get());

        std::vector<std::thread> threads;
        for (size_t i = 0; i < lanes.size(); ++i) {
            lane & l = *lanes[i];
            const size_t n = std::min<size_t>(n_threads, l.pieces.size());
            for (size_t t = 0; t < n; ++t, mem += STAGED_PIECE) {
                if (i + 1 == lanes.size() && t + 1 == n) {
                    l.run(mem, to_host); // this thread is the last one
                } else {
                    threads.emplace_back([&l, mem, to_host] { l.run(mem, to_host); });
                }
            }
        }
        for (auto & t : threads) {
            t.join();
        }
    }

    for (size_t b = 0; b < backends.size(); ++b) {
        if (!batches[b].device.empty() || !batches[b].other.empty()) {
            ggml_backend_synchronize(backends[b].get());
        }
    }
    for (const auto & r : fallback) {
        if (to_host) {
            ggml_backend_tensor_get(r.tensor, r.host, r.offset, r.size);
        } else {
            ggml_backend_tensor_set(r.tensor, r.host, r.offset, r.size);
        }
    }
}
