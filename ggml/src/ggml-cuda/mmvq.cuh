#pragma once

#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_FUSION_MAX_COLS 4 // Max. dst columns of a fused (gate/GLU/bias) plain MUL_MAT MMVQ launch.

// D145: fused MMVQ (up+gate+GLU, matmul+bias) for plain MUL_MAT with up to this many
// dst columns. MTP verify batches are 2..4 rows; without it every FFN of a verify
// step runs unfused. GGML_CUDA_MMVQ_FUSE_MAX_COLS=1 restores the single-column rule.
static inline int ggml_cuda_mmvq_fusion_max_cols() {
    static const int value = [] {
        const char * env = std::getenv("GGML_CUDA_MMVQ_FUSE_MAX_COLS");
        if (env == nullptr || env[0] == '\0') {
            return 1;
        }
        const int parsed = std::atoi(env);
        return parsed < 1 ? 1 : (parsed > MMVQ_FUSION_MAX_COLS ? MMVQ_FUSION_MAX_COLS : parsed);
    }();
    return value;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// Internal typed dispatcher shared between MMVQ translation units.
void ggml_cuda_mmvq_switch_type(
    const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
    const int ncols_x, const int nrows_x, const int ncols_dst,
    const int stride_row_x, const int stride_col_y, const int stride_col_dst,
    const int nchannels_x, const int nchannels_y, const int nchannels_dst,
    const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
    const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
    const int ids_stride, const bool q3k_padded_storage, cudaStream_t stream);

#define GGML_CUDA_MMVQ_TYPED_DISPATCH_ARGS \
    const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst, \
    const int ncols_x, const int nrows_x, const int ncols_dst, \
    const int stride_row_x, const int stride_col_y, const int stride_col_dst, \
    const int nchannels_x, const int nchannels_y, const int nchannels_dst, \
    const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst, \
    const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst, \
    const int ids_stride, const bool q3k_padded_storage, cudaStream_t stream

#define GGML_CUDA_MMVQ_TYPE_LIST(X) \
    X(GGML_TYPE_Q1_0) \
    X(GGML_TYPE_PQ2_0) \
    X(GGML_TYPE_Q4_0) \
    X(GGML_TYPE_Q4_1) \
    X(GGML_TYPE_Q5_0) \
    X(GGML_TYPE_Q5_1) \
    X(GGML_TYPE_Q8_0) \
    X(GGML_TYPE_MXFP4) \
    X(GGML_TYPE_NVFP4) \
    X(GGML_TYPE_Q2_K) \
    X(GGML_TYPE_Q3_K) \
    X(GGML_TYPE_Q4_K) \
    X(GGML_TYPE_Q5_K) \
    X(GGML_TYPE_Q6_K) \
    X(GGML_TYPE_IQ2_XXS) \
    X(GGML_TYPE_IQ2_XS) \
    X(GGML_TYPE_IQ2_S) \
    X(GGML_TYPE_IQ3_XXS) \
    X(GGML_TYPE_IQ1_S) \
    X(GGML_TYPE_IQ1_M) \
    X(GGML_TYPE_IQ4_NL) \
    X(GGML_TYPE_IQ4_XS) \
    X(GGML_TYPE_IQ3_S)

#define GGML_CUDA_MMVQ_DECLARE_TYPED_DISPATCH(type_name) \
    void ggml_cuda_mmvq_dispatch_type_##type_name(GGML_CUDA_MMVQ_TYPED_DISPATCH_ARGS);

GGML_CUDA_MMVQ_TYPE_LIST(GGML_CUDA_MMVQ_DECLARE_TYPED_DISPATCH)

#undef GGML_CUDA_MMVQ_DECLARE_TYPED_DISPATCH

bool ggml_cuda_mmvq_dispatch_qwen_hot(ggml_type type_x, GGML_CUDA_MMVQ_TYPED_DISPATCH_ARGS);
bool ggml_cuda_mmvq_dispatch_rest(ggml_type type_x, GGML_CUDA_MMVQ_TYPED_DISPATCH_ARGS);

// R172 K16: whether a one-token MMVQ of this weight type and row length runs one warp per row on this device, the
// launch that carries the epilogues of ggml_cuda_mm_fusion_args_host (moe_w, epi_gate/epi_add)
bool ggml_cuda_mmvq_warp_row_epilogue_ok(int device, ggml_type type, int64_t ncols_x, bool has_ids);

// R191: up to six matrices with one activation in one launch. Q, K and V of a layer (and a gate next to them) are short: alone,
// each of them pays for a launch and for a tail in which most of the GPU is idle. One token: a block per row.
// R234: 2 to 4 tokens as well. The idea of joining the matrices of linear attention for them is from @briansp2020
// (llama-cpp-rdna-boosts, PR #607, MIT)
static constexpr int GGML_CUDA_MMVQ_SET_MAX     = 6;
static constexpr int GGML_CUDA_MMVQ_SET_MAX_TOK = 4;
static constexpr int GGML_CUDA_MMVQ_SET_ROWS    = 2;  // rows of a block with more than one token: the matrices have a multiple of it

struct ggml_cuda_mmvq_set {
    const void * x   [GGML_CUDA_MMVQ_SET_MAX];
    float *      dst [GGML_CUDA_MMVQ_SET_MAX];
    int          rows[GGML_CUDA_MMVQ_SET_MAX];
    int          step[GGML_CUDA_MMVQ_SET_MAX];  // floats from token to token in dst
    ggml_type    type[GGML_CUDA_MMVQ_SET_MAX];
};

bool ggml_cuda_mmvq_set_supported(int device, ggml_type type);

// stride_y: q8_1 blocks from token to token
void ggml_cuda_mmvq_set_launch(const ggml_cuda_mmvq_set & set, int n, const void * vy, int ncols_x, int n_tok, int stride_y, cudaStream_t stream);

// n nodes MUL_MAT with the same src1. dst, step: where the rows of each go, and the floats from token to token there
void ggml_cuda_mul_mat_vec_q_set(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n, float * const * dst, const int * step);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
