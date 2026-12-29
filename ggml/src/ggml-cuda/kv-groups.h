#pragma once

// R215: attention over groups of KV cells, for drafts that the full KV checks afterwards (docs/research/experiments/R215).
//
// The KV of a dense model lies in RAM, and a pass over all of it costs 0.64 s at 262K cells. Here every full block of 4096
// cells is split by k-means into groups of 8 cells on average, per layer and KV head. VRAM holds the mean K and V of each
// group at 2 bits. A query takes most groups as one cell with the mean V; the few groups that can matter are opened: the
// processor computes all their cells exactly, out of a copy of the KV in RAM that is sorted by group. The newest cells, up to
// one block and a half, are exact in VRAM.
//
// The card and the processor share a mailbox in coherent pinned memory, once per layer:
//   card       score the groups, list those to open, post q and the lists, add up the other groups
//   processor  see the ticket, compute the listed cells, answer
//   card       wait for the answer, add everything, divide
//
// The result is an approximation. It never decides about a token of an answer.

#include <cstddef>
#include <cstdint>

// the shape of Qwen3.8 27B: 4 KV heads of 256, 6 query heads each, f8
constexpr int GGML_KVG_D     = 256;
constexpr int GGML_KVG_H     = 4;
constexpr int GGML_KVG_G     = 6;
constexpr int GGML_KVG_QH    = GGML_KVG_H * GGML_KVG_G;
constexpr int GGML_KVG_ROW   = GGML_KVG_H * GGML_KVG_D;  // bytes of K, or of V, of a cell
constexpr int GGML_KVG_BLOCK = 4096;                     // cells
constexpr int GGML_KVG_PER   = 512;                      // groups of a block and KV head
constexpr int GGML_KVG_NEAR  = 1024;                     // at least so many of the newest cells stay out of groups
constexpr int GGML_KVG_RING  = 6144;                     // exact cells in VRAM
constexpr int GGML_KVG_T     = 4;                        // tokens of a batch at most
constexpr int GGML_KVG_LIST  = 65536;                    // groups in a list

constexpr float GGML_KVG_NONE = -1000.0f;                // log size of a group without cells, score of one that is open

struct ggml_kvg_param {  // f16
    uint16_t ks;  // scale of the codes of K
    uint16_t vs;  // of V
    uint16_t r2;  // mean squared distance of the cells to their mean
    uint16_t ln;  // log of the size
};

// the groups of a block of one layer, as the card reads them. 2 bits: 0..3 is -1.5..1.5 times the scale, rotated
struct ggml_kvg_block {
    uint32_t       kc[GGML_KVG_H][GGML_KVG_PER * 16];  // 64 groups side by side: [group / 64][word][group % 64]
    uint32_t       vc[GGML_KVG_H][GGML_KVG_PER * 16];  // 16 groups in a word:    [group / 16][dim]
    ggml_kvg_param par[GGML_KVG_H][GGML_KVG_PER];
};

struct ggml_kvg_box {
    alignas(64) uint32_t post;  // ticket of the card: the request is complete
    alignas(64) uint32_t done;  // the same ticket: the answer is
    alignas(64) uint32_t late;  // ticket of a wait that was given up
    alignas(64) int32_t  layer;
    int32_t n_tok;
    int32_t count[GGML_KVG_T * GGML_KVG_H];                              // [token][KV head]
    float   ref  [GGML_KVG_T * GGML_KVG_QH + 8];                         // [token][query head]: taken off the scores
    alignas(64) float q  [GGML_KVG_T * GGML_KVG_QH * GGML_KVG_D];        // scaled
    alignas(64) float out[GGML_KVG_T * GGML_KVG_QH * GGML_KVG_D];        // sum of exp(score - ref) * V
    alignas(64) float z  [GGML_KVG_T * GGML_KVG_QH];                     // sum of exp(score - ref)
    alignas(64) int32_t list[GGML_KVG_T * GGML_KVG_H * GGML_KVG_LIST];   // block * GGML_KVG_PER + group
};

// the signs of the rotation (signs, then a Hadamard transform), one bit per dimension, 1 = minus
struct ggml_kvg_signs {
    uint32_t w[GGML_KVG_D / 32];
};
ggml_kvg_signs ggml_kvg_signs_get();

struct ggml_kvg_cpu;

struct ggml_kvg_cpu_stats {
    int64_t n     = 0;  // requests
    double  us    = 0;  // from the ticket to the answer
    double  cells = 0;  // exact cells
};

// box: polled by a thread of its own from now on
ggml_kvg_cpu * ggml_kvg_cpu_new(int n_layers, int n_blocks, ggml_kvg_box * box, int n_threads);
void           ggml_kvg_cpu_free(ggml_kvg_cpu * c);

// Splits block b of every layer into groups and keeps its cells by group. k[l], v[l]: cell 0 of layer l, rows of GGML_KVG_ROW
// bytes. out[l] is for the card. No request may be open. false: no memory for the cells
bool ggml_kvg_cpu_build(ggml_kvg_cpu * c, int b, const uint8_t * const * k, const uint8_t * const * v, ggml_kvg_block * out);

// a graph with requests is about to be launched
void ggml_kvg_cpu_wake(ggml_kvg_cpu * c);

// since the last call
ggml_kvg_cpu_stats ggml_kvg_cpu_stats_get(ggml_kvg_cpu * c);
