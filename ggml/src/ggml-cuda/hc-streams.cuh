#pragma once

#include "common.cuh"
#include "q8-reuse.cuh"

// R189: the residual streams of NemoChonk between two blocks of a decode graph, in one launch:
//   [MUL_MAT(w, update) -> ADD(mixed)] -> [MUL_MAT(mix)] -> MUL_MAT(read) -> RMS_NORM -> MUL(norm)
// three streams, interleaved: element s of column c of a token is streams[(token*n_embd + c)*3 + s]
struct ggml_cuda_hc_streams_args {
    const float * s     = nullptr;  // the streams, or, with u, the mixed streams the update is added to
    const float * u     = nullptr;  // [n_embd*n_tok] output of the block, nullptr: nothing to write
    const float * w     = nullptr;  // [3] write weights
    const float * mix   = nullptr;  // [3, 3], nullptr: no mix
    const float * r     = nullptr;  // [3] read weights
    const float * norm  = nullptr;  // [n_embd]
    float *       s_out = nullptr;  // the written streams, nullptr: nobody else reads them
    float *       m_out = nullptr;  // the streams mixed for the next write
    float *       x_out = nullptr;  // input of the next block
    block_q8_1 *  q8           = nullptr;  // its q8_1 copy (q8-reuse.cuh)
    int64_t       q8_ne10        = 0;
    int64_t       q8_ne10_padded = 0;
    // R246: a second input read from the same streams, nullptr: none
    const float * r2     = nullptr;
    const float * norm2  = nullptr;
    float *       x2_out = nullptr;
    block_q8_1 *  q8_2           = nullptr;
    int64_t       q8_2_ne10        = 0;
    int64_t       q8_2_ne10_padded = 0;
    // R249: that input as f16, each row where its f32 row would begin
    bool          x_half  = false;
    bool          x2_half = false;
    int           n_embd = 0;
    float         eps    = 0.0f;
};

static constexpr int GGML_CUDA_HC_STREAMS_N_EMBD = 3072;

// one_block: an output may lie on an input of any token, not only of its own; for up to that many tokens
static constexpr int GGML_CUDA_HC_STREAMS_ONE_BLOCK = 8;

void ggml_cuda_hc_streams(const ggml_cuda_hc_streams_args & a, int n_tok, bool one_block, cudaStream_t stream);
