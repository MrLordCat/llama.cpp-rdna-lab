#pragma once

#include "common.cuh"

// R199: the feed-forward of a MoE layer with a gated shared expert (Qwen4, Qwen3-Next, Qwen2-MoE) in two launches for a
// decode-sized batch, one token or the rows of a draft verification:
//   glu   up * silu(gate) of every routed expert and of the shared expert, straight into q8_1 blocks. One more workgroup
//         computes the gate of the shared expert and copies the ids and the router weights, because the allocator likes to
//         put the result of the layer on them.
//   down  a workgroup per row of the result: down of the routed experts, weighted and summed in the order of the nodes, plus
//         sigmoid(gate) * down of the shared expert.
// The routed and the shared experts read the same input and do not depend on each other, so as separate launches they only
// waited for one another. The dot products are those of lane-dot.cuh: the same integers as in the single nodes, the floats
// rounded in another order. A row gives the same bits in a batch of any size.
static constexpr int GGML_CUDA_MOE_DECODE_MAX_TOK  = 8;
static constexpr int GGML_CUDA_MOE_DECODE_MAX_USED = 8;

struct ggml_cuda_moe_decode_args {
    const block_q8_1 * x  = nullptr;  // the input, x_stride blocks from token to token
    const float *      xf = nullptr;  // and in f32, xf_stride floats from token to token
    int64_t            x_stride  = 0;
    int64_t            xf_stride = 0;

    // routed experts: from expert to expert and from row to row in bytes
    const char * gate      = nullptr;
    const char * up        = nullptr;
    const char * down      = nullptr;
    size_t       exp_glu   = 0;
    size_t       exp_down  = 0;
    size_t       row_glu   = 0;
    size_t       row_down  = 0;
    const char * ids       = nullptr;  // [n_used, n_tok]
    size_t       ids_nb0   = 0;
    size_t       ids_nb1   = 0;
    const char * w         = nullptr;  // router weights [n_used, n_tok]
    size_t       w_nb0     = 0;
    size_t       w_nb1     = 0;

    // shared expert, q8_0
    const char *  sh_gate     = nullptr;
    const char *  sh_up       = nullptr;
    const char *  sh_down     = nullptr;
    size_t        sh_row_glu  = 0;
    size_t        sh_row_down = 0;
    const float * sh_sig      = nullptr;  // [n_embd] row of the gate; nullptr: g is already computed

    // between the launches
    block_q8_1 *  h     = nullptr;  // [n_ff/32, n_used, n_tok]
    block_q8_1 *  h_sh  = nullptr;  // [n_ff/32, n_tok]
    int32_t *     ids_p = nullptr;  // [n_used, n_tok]
    float *       w_p   = nullptr;  // [n_used, n_tok]
    float *       g_out = nullptr;  // [n_tok], written by glu when sh_sig is set
    const float * g     = nullptr;  // [n_tok], read by down

    float * out        = nullptr;
    int64_t out_stride = 0;  // floats from token to token

    int n_tok   = 0;
    int n_used  = 0;
    int n_embd  = 0;
    int n_ff    = 0;  // of the routed and of the shared experts
};

bool ggml_cuda_moe_decode_ok(ggml_type type_glu, ggml_type type_down, int64_t n_embd, int64_t n_ff);

void ggml_cuda_moe_decode_glu(const ggml_cuda_moe_decode_args & a, ggml_type type, cudaStream_t stream);
void ggml_cuda_moe_decode_down(const ggml_cuda_moe_decode_args & a, ggml_type type, cudaStream_t stream);
