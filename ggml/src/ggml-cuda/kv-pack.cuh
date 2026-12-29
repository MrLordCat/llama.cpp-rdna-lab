#pragma once

// R221: the card's half of kv-pack.h

#include "kv-pack.h"

#if defined(GGML_USE_HIP)

#include "vendors/hip.h"

struct ggml_kvp_job {
    static constexpr int MAX = 4;  // K and V of 8192 cells

    const void * in [MAX];  // ggml_kvp_block
    void *       out[MAX];  // GGML_KVP_RAW bytes
    int          n;
};

void ggml_kvp_unpack(const ggml_kvp_job & job, hipStream_t stream);

// for tests: writes to n_bad, in RAM, how many words of 8 bytes differ in a and b for some thread; nothing if none does
void ggml_kvp_compare(const void * a, const void * b, size_t size, uint32_t * n_bad, hipStream_t stream);

#endif
