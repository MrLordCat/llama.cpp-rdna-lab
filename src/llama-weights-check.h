#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct ggml_tensor;

// a tensor that was loaded, and the bytes of the model file it was loaded from
struct llama_weights_check_item {
    ggml_tensor * tensor;
    std::string   path;
    size_t        offs;
    size_t        size;
    size_t        row;     // bytes of a row
    size_t        stride;  // R191: bytes from row to row in the file, 0 = the tensor is one piece of it
};

// Compares the loaded weights with checksums of the model file and reads damaged blocks again. Throws if a block stays
// damaged. LLAMA_WEIGHTS_CHECK: 0 = off, 1 = every backend, unset = when a backend can sum the weights in its memory.
void llama_weights_check(const std::vector<llama_weights_check_item> & items);
