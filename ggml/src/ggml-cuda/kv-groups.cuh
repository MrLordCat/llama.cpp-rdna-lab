#pragma once

// R215: the card's half of the attention over groups of KV cells, see kv-groups.h

#if defined(GGML_USE_HIP)

#include "vendors/hip.h"
#include "kv-groups.h"

// VRAM of a backend context, for one layer at a time
struct ggml_kvg_scratch {
    int8_t *    q8     = nullptr;  // [query][dim]: rotated queries. A query is token * GGML_KVG_QH + query head
    _Float16 *  q16    = nullptr;  // [query][dim], dims 0 2 1 3 of every four
    float *     qs     = nullptr;  // [query][3]: half a step of q8, 3 * sum of q8, |q|^2 / D
    float *     ref    = nullptr;  // [query]: the best score among the exact cells
    float *     z0     = nullptr;  // [query]: sum over the exact cells and all groups, an estimate for the threshold
    float *     o_near = nullptr;  // [query][part][dim, then the sum of the shares]
    float *     o_far  = nullptr;  // the same for the groups that stay closed: rotated, in units of z0 / 4096
    float *     best   = nullptr;  // [query][part][warp]: parts of ref
    float *     sums   = nullptr;  // [query][part][warp]: the groups' parts of z0
    int32_t *   count  = nullptr;  // [token][KV head]
    uint32_t *  ticket = nullptr;
    float *     s_near = nullptr;  // [KV head][query of the head][cell]
    _Float16 *  s_far  = nullptr;  // [block][KV head][64 groups][query of the head][group % 64]
    ggml_kvg_box * box = nullptr;  // coherent pinned memory

    static size_t bytes(int n_blocks);
    void assign(char * vram, ggml_kvg_box * pinned, int n_blocks);
};

struct ggml_kvg_call {
    int             n_tok    = 0;
    const char *    q        = nullptr;  // f32 [query head][token][dim]
    size_t          q_nb1    = 0, q_nb2 = 0;
    float           scale    = 0.0f;
    const int32_t * range    = nullptr;  // [token][2]: first cell and number of cells it sees; its own cell is the last one
    const char *    k        = nullptr;  // the KV of the layer in RAM, cell 0
    const char *    v        = nullptr;
    char *          ring_k   = nullptr;  // [cell % GGML_KVG_RING][KV head][dim]
    char *          ring_v   = nullptr;
    const ggml_kvg_block * blocks = nullptr;  // VRAM
    int             layer    = 0;
    int             n_blocks = 0;        // the cells before n_blocks * GGML_KVG_BLOCK are in groups
    float           tau      = 0.0f;     // a group is open when the sum is likely to miss more than this share of the attention
    float *         dst      = nullptr;  // [token][query head][dim]
};

void ggml_kvg_launch(const ggml_kvg_scratch & s, const ggml_kvg_call & c, hipStream_t stream);

#endif
