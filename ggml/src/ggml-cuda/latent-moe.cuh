#pragma once

// R185: launches for the routed experts of NemoChonk, see latent-moe.h

#if defined(GGML_USE_HIP)

#include "vendors/hip.h"
#include "latent-moe.h"

// of a backend context
struct ggml_lmoe_scratch {
    char *            base = nullptr;  // VRAM, everything below
    ggml_lmoe_block * x    = nullptr;  // [token][block]
    ggml_lmoe_block * h    = nullptr;  // [pair][block], a pair being token * experts per token + rank
    float *           out  = nullptr;  // [pair][row]
    float *           w    = nullptr;  // [pair] router weight
    int32_t *         loc  = nullptr;  // [pair] cache slot, or -1 - index of the pair in the box
    uint32_t *        seq  = nullptr;  // sequence number of the last request
    ggml_lmoe_box *   box  = nullptr;  // coherent pinned memory
    uint64_t          timeout = 0;     // ticks of the wall clock of the device

    static size_t bytes();
    void assign(char * vram, ggml_lmoe_box * pinned, uint64_t ticks);
};

// the experts of a layer: whole tensors in VRAM (meta == nullptr), or the slots of an expert cache
struct ggml_lmoe_weights {
    const char * up          = nullptr;
    const char * down        = nullptr;
    size_t       stride_up   = GGML_LMOE_EXPERT;
    size_t       stride_down = GGML_LMOE_EXPERT;

    int32_t *    meta  = nullptr;  // state of the cache, as ggml_cuda_expert_cache::meta
    uint32_t *   want   = nullptr;  // want[cap], last ticket
    uint32_t *   filled = nullptr;  // filled[cap]
    int32_t *    last   = nullptr;  // last[n_exp], R210: the call that used each expert last; nullptr: every missing expert gets a slot
    int          n_exp = 0;
    int          cap   = 0;
    int          slots = 0;
    uint64_t     job   = 0;
};

struct ggml_lmoe_call {
    const char * x   = nullptr;  // f32 rows of GGML_LMOE_N_IN
    size_t       x_stride = 0;
    const char * ids = nullptr;
    size_t       ids_nb0 = 0, ids_nb1 = 0;  // rank, token
    const char * w   = nullptr;
    size_t       w_nb0 = 0, w_nb1 = 0;
    int          n_used = 0;
    int          n_tok  = 0;
    float        inv_limit = 0.0f;
    float        limit     = 0.0f;
    char *       dst = nullptr;             // f32 rows of GGML_LMOE_N_IN
    size_t       dst_stride = 0;
};

bool ggml_lmoe_call_ok(const ggml_lmoe_weights & w, const ggml_lmoe_call & c);

// begin, up and down. They keep what the sum needs in s, so the sum may come any number of launches later (R240)
void ggml_lmoe_launch(const ggml_lmoe_scratch & s, const ggml_lmoe_weights & w, const ggml_lmoe_call & c, hipStream_t stream);

// cached: the experts live in a cache, the CPU may have computed some of them. Before the next ggml_lmoe_launch on s
void ggml_lmoe_launch_sum(const ggml_lmoe_scratch & s, bool cached, const ggml_lmoe_call & c, hipStream_t stream);

// R195: a prompt, see runtime_expert_prompt.inc. Up to GGML_LMOE_TILE tokens of one expert; pair = token * n_used + rank
constexpr int GGML_LMOE_TILE = 8;
struct ggml_lmoe_tile {
    int32_t slot;
    int32_t n;
    int32_t pair[GGML_LMOE_TILE];
};

// blocks of the inputs for the card (x[n_tok * NB_IN]) and for the CPU (x8[n_tok * NG_IN]), packed ids and router weights
void ggml_lmoe_prompt_prep(const ggml_lmoe_call & c, ggml_lmoe_block * x, ggml_lmoe_x8 * x8, int32_t * ids, float * w, hipStream_t stream);

// experts that arrive together. n = 0: the slot is in the tile
constexpr int GGML_LMOE_GROUP = 4;
struct ggml_lmoe_group {
    int32_t n;
    int32_t src[GGML_LMOE_GROUP];   // index in host memory
    int32_t slot[GGML_LMOE_GROUP];
    int32_t end[GGML_LMOE_GROUP];   // tiles of the launch up to and with this expert
};

// the experts of g from pinned memory into their slots of w: up + src * stride, down + src * stride. A kernel, because
// copies one by one leave the link idle between them, the longer the busier the CPU is.
void ggml_lmoe_prompt_copy(const ggml_lmoe_group & g, const char * up, const char * down, size_t stride, char * to_up, char * to_down,
        size_t stride_up, size_t stride_down, hipStream_t stream);

// tiles[first, first + n). h[pair][NB_FF] is scratch, out[pair][N_IN]
void ggml_lmoe_prompt_tiles(const ggml_lmoe_weights & w, const ggml_lmoe_call & c, const ggml_lmoe_tile * tiles, int first, int n, const ggml_lmoe_group & g,
        const ggml_lmoe_block * x, ggml_lmoe_block * h, float * out, hipStream_t stream);

// loc[pair]: row of cpu that holds the result of the pair, -1 = it is in out
void ggml_lmoe_prompt_sum(const ggml_lmoe_call & c, const int32_t * loc, const float * w, const float * out, const float * cpu, hipStream_t stream);

// the state of a cache from pinned memory. A kernel and not a copy: with a copy right before a
// captured graph 4 of 80 repeated prompts gave other logprobs, with the kernel 0 of 120 (R195).
void ggml_lmoe_prompt_state(int32_t * meta, const int32_t * host, int n, hipStream_t stream);

// a kernel that says it has started and then keeps its queue busy until flag[16] is set, for at most `ticks`
void ggml_lmoe_hold(uint32_t * flag, uint64_t ticks, hipStream_t stream);

// zeroes the pad bytes behind the slots [s0, s1) of a tensor; the copies of the experts leave them alone
void ggml_lmoe_zero_pad(char * slots, size_t stride, size_t pad, int s0, int s1, hipStream_t stream);

// takes the slots whose expert never arrived out of the map; no copy into the cache may be in flight
void ggml_lmoe_settle(int32_t * meta, uint32_t * want, const uint32_t * filled, int n_exp, int cap, hipStream_t stream);

#endif // GGML_USE_HIP
