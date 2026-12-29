#pragma once

// R221: f8 keys and values packed without loss, for the way over the link (docs/research/experiments/R221_packed_kv.md).
//
// A value of E4M3 has a sign, 4 bits of exponent and 3 of mantissa. Sign and mantissa are noise and stay as they are. The exponents of
// one dimension are mostly three neighbours: per block and dimension they are ranked by how often they occur, and a rank is written in
// digits of 2 bits, 0 to 2 for the next three ranks, 3 for "read on". 6.6 bits per value instead of 8.
//
// A block is 4096 cells of K or V, 1024 dimensions. A lane of the card unpacks 4 dimensions of 128 cells (a run): the first digits and
// the noise are where they always are, the other digits of a lane follow each other, and its place in them is written down.

#include <cstddef>
#include <cstdint>

constexpr int GGML_KVP_DIMS  = 1024;  // bytes of a cell
constexpr int GGML_KVP_CELLS = 4096;  // of a block
constexpr int GGML_KVP_RUN   = 128;   // cells of a run
constexpr int GGML_KVP_RUNS  = GGML_KVP_CELLS / GGML_KVP_RUN;
constexpr int GGML_KVP_LANES = GGML_KVP_DIMS / 4;
constexpr int GGML_KVP_QUADS = GGML_KVP_RUN / 4;

constexpr size_t GGML_KVP_RAW = (size_t) GGML_KVP_CELLS * GGML_KVP_DIMS;

struct ggml_kvp_block {
    uint32_t rank [2][GGML_KVP_DIMS];                                  // 16 exponents of 4 bits, the most frequent one first: low half, high half
    uint32_t run  [GGML_KVP_RUNS];                                     // first word of a run in rest
    uint32_t bytes;                                                    // of the block, a multiple of 256
    uint32_t pad  [31];
    uint16_t lane [GGML_KVP_RUNS][GGML_KVP_LANES];                     // first digit of a lane, counted from run
    uint32_t first[GGML_KVP_RUNS][GGML_KVP_QUADS][GGML_KVP_LANES];     // the first digits of 4 cells x 4 dimensions
    uint32_t noise[GGML_KVP_RUNS][GGML_KVP_QUADS][2][GGML_KVP_LANES];  // sign and mantissa of 2 cells x 4 dimensions
    uint32_t rest [1];                                                 // the other digits; two words of padding behind the last
};

constexpr size_t GGML_KVP_FIXED = offsetof(ggml_kvp_block, rest);

// raw: GGML_KVP_CELLS rows of GGML_KVP_DIMS bytes. out: room for GGML_KVP_RAW bytes, aligned to 32. Returns the bytes of the block, 0 when
// it would not be smaller than raw
size_t ggml_kvp_pack(const uint8_t * raw, ggml_kvp_block * out);

// for tests
void ggml_kvp_unpack_cpu(const ggml_kvp_block * in, uint8_t * raw);

// ---- the packed KV of a sequence, next to the KV itself. A piece is K and V of 8192 cells of a layer; threads of its own pack a piece once
// its cells are final. Every piece has a place of the same size; one that does not fit stays as it is

constexpr int    GGML_KVP_PIECE_CELLS = 2 * GGML_KVP_CELLS;
constexpr size_t GGML_KVP_PIECE_ROOM  = 13 * 1048576 + 786432;  // 0.859 of 16 MiB; the KV of Qwen3.8 takes 0.823 to 0.840

struct ggml_kvp_piece {
    const uint8_t * data = nullptr;
    size_t          size = 0;
    uint32_t        off[4] = {};  // of the blocks: K, K, V, V
};

struct ggml_kvp_store;

// memory that the card can read; nullptr: no more of it
struct ggml_kvp_memory {
    void * (*alloc)(void * ctx, size_t size) = nullptr;
    void   (*free) (void * ctx, void * p)    = nullptr;
    void * ctx = nullptr;
};

// k[l], v[l]: cell 0 of layer l
ggml_kvp_store * ggml_kvp_store_new(int n_layers, int n_pieces, const uint8_t * const * k, const uint8_t * const * v, int n_threads, const ggml_kvp_memory & memory);
void             ggml_kvp_store_free(ggml_kvp_store * s);

// The cells of the pieces before n are final, and nothing that was launched earlier still reads or writes a piece that was dropped
void ggml_kvp_store_make(ggml_kvp_store * s, int n);

// the cells of the pieces from n on are not what they were
void ggml_kvp_store_drop(ggml_kvp_store * s, int n);

// false: not packed (yet)
bool ggml_kvp_store_get(ggml_kvp_store * s, int layer, int piece, ggml_kvp_piece * out);
