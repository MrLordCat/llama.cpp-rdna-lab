#pragma once

#include "llama-io.h"

#include "ggml-cpp.h"

#include <vector>

// Copies tensor ranges between the devices and host memory, all devices at once.
//
// R183: on ROCm a transfer goes through small pinned buffers with a few threads per device, each of them waiting for its
// own piece and moving it from or to pageable memory. The runtime's own path for pageable memory reached 3-4 GB/s, and
// fresh host memory costs a page fault per 4 KiB, which one thread cannot hide. The copies have a stream of their own, so
// they do not wait for the graphs that are being computed: behind the graphs a 43K prompt that overwrites a parked chat
// took 13.6 instead of 8.8 s, because the two cards stopped working on two ubatches at once.
class llama_state_copy {
public:
    explicit llama_state_copy(const std::vector<ggml_backend_ptr> & backends) : backends(backends) {}

    // no submitted work may write the ranges, or read them when they go to the tensors
    void copy(const std::vector<llama_tensor_range> & ranges, bool to_host);

private:
    // the ranges of one device that takes the staged path
    struct lane;

    const std::vector<ggml_backend_ptr> & backends;

    // ROCm, created on first use: a second backend of each device for its stream, and pinned memory
    std::vector<ggml_backend_ptr> streams;
    ggml_backend_buffer_ptr       staging;
};
