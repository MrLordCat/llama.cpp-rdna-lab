#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct ggml_tensor;
struct ggml_backend_buffer;
struct ggml_backend_buffer_type;

// R219: the weights of one buffer, read from the model file by several threads. A copy out of a mapped file runs at 3 GB/s on Windows (one
// page fault per 4 KiB), threads that read the same file out of the file cache at 10 each, and a card takes 8. So every buffer has its own
// upload, and they run at the same time
struct llama_weights_upload {
    // LLAMA_PARALLEL_LOAD=0: every create() returns nullptr
    static bool enabled();

    // nullptr: this buffer type is not loaded this way (no pinned staging memory or no asynchronous copies)
    static std::unique_ptr<llama_weights_upload> create(ggml_backend_buffer * buffer);

    ~llama_weights_upload();

    // the bytes [offs, offs + ggml_nbytes(tensor)) of the file; with a stride they lie there in pieces, a new one every stride bytes.
    // false: load this tensor some other way
    bool add(ggml_tensor * tensor, const std::string & path, size_t offs, size_t piece = 0, size_t stride = 0);

    // reads and uploads all that was added, from any thread. progress(bytes): false = stop. Returns false when stopped, throws when the
    // file cannot be read
    bool run(const std::function<bool(size_t)> & progress);

private:
    struct impl;
    explicit llama_weights_upload(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};
