#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// R172 K10: one decode hc segment of qwen4exp as a single persistent kernel. It replaces the launches of
//   [SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST]   (optional: absent when the segment starts at the norm)
//   [RMS_NORM -> MUL]                              xn = rms_norm(res) * w_norm, and its q8_1 copy
//   MUL_MAT (q8_0)                                 lo = W_down . xn
//   [SCALE -> SILU]                                silu(scale*lo[0:n_lo] + bias), kept as q8_1 in LDS
//   MUL_MAT (q8_0)                                 gate = W_up . silu(...)
//   DSV4_HC_PRE (gated)                            mixed = scale * sum_s xn[s] * sigmoid(gate[s])
// with grid-wide barriers between the dependent phases. Every phase repeats the arithmetic and the reduction
// order of the kernel it replaces, so the results are bit-identical (GGML_CUDA_HC_SEG_VERIFY=1 checks it).
// Off by default (GGML_CUDA_HC_SEG=1): slower than the six launches it replaces, see R172 section 4g.
struct ggml_cuda_hc_seg_args {
    // phase A
    const float * block_out = nullptr;  // [n_embd] hc_post block output; nullptr: no hc_post, res is the norm input
    const float * res       = nullptr;  // [n_embd, hc] hc_post residual, or the norm input
    const float * post      = nullptr;  // [hc] raw hc_post weights (before SCALE -> SIGMOID -> SCALE)
    float         post_in   = 1.0f;
    float         post_out  = 1.0f;
    float *       res_out   = nullptr;  // [n_embd, hc] hc_post output
    const float * w_norm    = nullptr;  // [n_embd, hc]
    float         eps       = 0.0f;
    float *       xn        = nullptr;  // [n_embd*hc]
    block_q8_1 *  xn_q8     = nullptr;  // [n_embd*hc/32] workspace (K10) or the matmul's q8_1 copy (K18)
    int64_t       xn_q8_ne10        = 0;  // K18: its layout (ggml_cuda_q8_1_block); 0 = flat
    int64_t       xn_q8_ne10_padded = 0;
    // phase B
    const void *  w_down          = nullptr;  // q8_0, rows of n_embd*hc
    int           down_rows       = 0;
    int           down_stride_row = 0;  // in q8_0 blocks
    float *       lo              = nullptr;  // [down_rows]
    // phases C and D
    float         lo_scale      = 1.0f;
    float         lo_bias       = 0.0f;
    int           n_lo          = 0;        // elements of lo (from 0) fed to W_up
    const void *  w_up          = nullptr;  // q8_0, n_embd*hc rows of n_lo
    int           up_stride_row = 0;        // in q8_0 blocks
    float         pre_scale     = 1.0f;
    float *       mixed         = nullptr;  // [n_embd]
    block_q8_1 *  mixed_q8      = nullptr;  // optional q8_1 copy of mixed for the next matmul (K9)
    int64_t       mixed_q8_ne10        = 0;
    int64_t       mixed_q8_ne10_padded = 0;
    // R199, K18 only: the rows of a decode-sized batch. Everything above repeats n_tok times, block_out, res, res_out, xn and
    // mixed without a gap, post and lo every post_stride and lo_stride floats; the weights are shared
    int     n_tok       = 1;
    int64_t post_stride = 0;
    int64_t lo_stride   = 0;
    // shape and synchronisation
    int            n_embd = 0;
    int            hc     = 0;
    unsigned int * bar    = nullptr;  // device memory, zero-initialised: {arrived, generation} of the grid barrier
    unsigned int * err    = nullptr;  // host-mapped flag: set when a barrier timed out
    // GGML_CUDA_HC_SEG_PROF: device stamps of the phase boundaries, accumulated per launch (layout in dsv4-hc.cu)
    unsigned long long * prof = nullptr;
};

// prof layout: [0, HC_SEG_PROF_STAMPS) stamps of the running launch (min or max over workgroups),
// [HC_SEG_PROF_STAMPS] workgroups finished, [HC_SEG_PROF_SUMS + k] the sums of the phase durations k,
// [HC_SEG_PROF_SUMS + HC_SEG_PROF_NSUM] launches accumulated
#define HC_SEG_PROF_STAMPS 10
#define HC_SEG_PROF_SUMS   16
#define HC_SEG_PROF_NSUM   8
#define HC_SEG_PROF_WORDS  32

// shapes the kernel handles (n_embd 2048 or 4096, hc 4, n_lo % 32 == 0 and <= 256)
bool ggml_cuda_hc_seg_shape_ok(int n_embd, int hc, int n_lo);
// workgroups the persistent grid uses on this device for this n_embd (all must be resident at once); 0: not usable
int  ggml_cuda_hc_seg_grid(int device, int n_embd);
void ggml_cuda_hc_seg_launch(const ggml_cuda_hc_seg_args & a, int grid, cudaStream_t stream);

// R172 K18: the same segment as three ordinary launches. Kernel A = [hc_post] + rms_norm * w_norm (+ xn_q8, if set),
// then the down matmul (launched by the caller), then kernel C = silu -> W_up -> DSV4_HC_PRE (+ mixed_q8, if set).
// A needs block_out (a segment that starts at its hc_post) and is bit-identical to the original launches; C differs in the last
// bit (R199). A row gives the same bits in a batch of any size.
static constexpr int GGML_CUDA_HC_MAX_TOK = 8;
void ggml_cuda_hc_norm_launch(const ggml_cuda_hc_seg_args & a, cudaStream_t stream);
void ggml_cuda_hc_gate_launch(const ggml_cuda_hc_seg_args & a, cudaStream_t stream);
