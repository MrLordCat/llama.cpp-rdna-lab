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

void ggml_lmoe_launch(const ggml_lmoe_scratch & s, const ggml_lmoe_weights & w, const ggml_lmoe_call & c, hipStream_t stream);

// a kernel that says it has started and then keeps its queue busy until flag[16] is set, for at most `ticks`
void ggml_lmoe_hold(uint32_t * flag, uint64_t ticks, hipStream_t stream);

// zeroes the pad bytes behind the slots [s0, s1) of a tensor; the copies of the experts leave them alone
void ggml_lmoe_zero_pad(char * slots, size_t stride, size_t pad, int s0, int s1, hipStream_t stream);

// takes the slots whose expert never arrived out of the map; no copy into the cache may be in flight
void ggml_lmoe_settle(int32_t * meta, uint32_t * want, const uint32_t * filled, int n_exp, int cap, hipStream_t stream);

#endif // GGML_USE_HIP
