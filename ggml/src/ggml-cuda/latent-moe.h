#pragma once

// R185: the routed experts of NemoChonk (MXFP4: up 768 -> 4096, limit*tanh(x/limit), ReLU, square, down 4096 -> 768) with
// one arithmetic for the GPU (latent-moe.cu) and the CPU (latent-moe-cpu.cpp). An expert that is not in the VRAM cache
// is computed on the CPU, straight from the mapped file or from pinned memory, and 3 KB of results cross PCIe instead of
// 3.2 MB of weights. Which side computes an expert depends on what the cache holds, so both have to give the same bits,
// or the text would depend on the history of the server.
//
// The rules that make them equal:
// - neither file is compiled with fast math, and every product that feeds a sum is an explicit fused multiply-add;
// - no division, square root or library function: reciprocals are a bit trick plus three Newton steps, exp and tanh are
//   polynomials;
// - the sum of a row is 32 partial sums, block b going to partial sum b % 32 in ascending order, which are then added
//   in pairs 16, 8, 4, 2 and 1 apart;
// - activations are quantized per 32 values with a scale of 32 bits: d = max|x| * (0.5/127), q = rint(x * 127/max|x|).
//   The factor 0.5 belongs to the MXFP4 values, which are stored doubled.

#include <cstddef>
#include <cstdint>

constexpr int    GGML_LMOE_QK       = 32;
constexpr int    GGML_LMOE_N_IN     = 768;
constexpr int    GGML_LMOE_N_FF     = 4096;
constexpr int    GGML_LMOE_NB_IN    = GGML_LMOE_N_IN / GGML_LMOE_QK;
constexpr int    GGML_LMOE_NB_FF    = GGML_LMOE_N_FF / GGML_LMOE_QK;
constexpr size_t GGML_LMOE_BLOCK    = 17;  // bytes of an MXFP4 block: exponent, 16 bytes of values
constexpr size_t GGML_LMOE_ROW_UP   = GGML_LMOE_NB_IN * GGML_LMOE_BLOCK;
constexpr size_t GGML_LMOE_ROW_DOWN = GGML_LMOE_NB_FF * GGML_LMOE_BLOCK;
constexpr size_t GGML_LMOE_EXPERT   = GGML_LMOE_ROW_UP * GGML_LMOE_N_FF;  // bytes of an expert in up, and in down
constexpr int    GGML_LMOE_MAX_IN   = 512;  // routed experts of one step, tokens times experts per token
constexpr int    GGML_LMOE_MAX_TOK  = 64;

static_assert(GGML_LMOE_EXPERT == GGML_LMOE_ROW_DOWN * GGML_LMOE_N_IN, "up and down of an expert have the same size");

struct ggml_lmoe_block {
    float  d;
    int8_t q[GGML_LMOE_QK];
};
static_assert(sizeof(ggml_lmoe_block) == 36, "packed");

// constants of the spec
constexpr float    GGML_LMOE_TINY    = 1e-30f;         // smaller magnitudes count as 0
constexpr uint32_t GGML_LMOE_RCP     = 0x7EF311C7u;    // first guess of 1/a: this minus the bits of a
constexpr float    GGML_LMOE_D       = 0.5f / 127.0f;
constexpr float    GGML_LMOE_TANH_LO = 0.625f;         // polynomial below, 1 - 2/(exp(2t) + 1) above
constexpr float    GGML_LMOE_TANH_HI = 9.1f;           // tanh is 1 from here on
constexpr float    GGML_LMOE_TP[5]   = { -5.70498872745e-3f, 2.06390887954e-2f, -5.37397155531e-2f, 1.33314422036e-1f, -3.33332819422e-1f };
constexpr float    GGML_LMOE_EP[6]   = { 1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f };
constexpr float    GGML_LMOE_LOG2E   = 1.44269504088896341f;
constexpr float    GGML_LMOE_LN2_HI  = -0.693359375f;
constexpr float    GGML_LMOE_LN2_LO  = 2.12194440e-4f;

// Mailbox of a device stream in coherent pinned memory. The GPU writes a request and raises seq; the CPU writes the
// results and raises done to the same number. A stream has one request open at most.
struct ggml_lmoe_box {
    uint32_t seq;
    uint32_t error;     // the GPU gave up waiting
    uint64_t job;       // host pointer of the layer
    int32_t  n_miss;    // experts to compute
    int32_t  n_pair;    // (token, expert) pairs that need them
    int32_t  n_tok;
    float    inv_limit;
    float    limit;
    uint32_t pad0[7];
    uint32_t done;      // written by the CPU, on a line of its own
    uint32_t pad1[15];
    int32_t  miss_e[GGML_LMOE_MAX_IN];
    int32_t  miss_s[GGML_LMOE_MAX_IN];   // the cache slot that waits for the expert, -1: none
    uint32_t miss_w[GGML_LMOE_MAX_IN];   // ticket of the slot, see ggml_cuda_lmoe_begin_kernel
    int32_t  pair_m[GGML_LMOE_MAX_IN];   // index into miss_e
    int32_t  pair_t[GGML_LMOE_MAX_IN];
    ggml_lmoe_block x[GGML_LMOE_MAX_TOK * GGML_LMOE_NB_IN];
    float    out[GGML_LMOE_MAX_IN * GGML_LMOE_N_IN];  // by pair
};
static_assert(offsetof(ggml_lmoe_box, done) == 64, "done has a cache line of its own");

// CPU side (latent-moe-cpu.cpp)
bool ggml_lmoe_cpu_supported();

void ggml_lmoe_cpu_quantize(const float * a, ggml_lmoe_block * out, int n_blocks);

// blocks [b0, b1) of the hidden layer of one expert, for n tokens: x[i], h[i] = input and hidden blocks of token i
void ggml_lmoe_cpu_up(const uint8_t * up, int b0, int b1, const ggml_lmoe_block * const * x, ggml_lmoe_block * const * h, int n,
        float inv_limit, float limit);

// rows [r0, r1) of the output of one expert, for n tokens
void ggml_lmoe_cpu_down(const uint8_t * down, int r0, int r1, const ggml_lmoe_block * const * h, float * const * out, int n);

// R195: the same results for many tokens of an expert. Eight blocks interleaved by groups of four values, so that a dot
// product ends in one lane per block without horizontal sums, and the weights of a row are unpacked once for all tokens.
struct alignas(32) ggml_lmoe_x8 {
    int8_t  q[8][32];  // [group of 4 values][block * 4 + value]
    float   d[8];
    int32_t c[8];      // 12 * sum of the block: the weights are used with an offset of 12, which makes them unsigned
};
constexpr int GGML_LMOE_NG_IN = GGML_LMOE_NB_IN / 8;
constexpr int GGML_LMOE_NG_FF = GGML_LMOE_NB_FF / 8;
constexpr int GGML_LMOE_CPU_TOKENS = 8;  // tokens that share a pass over the weights

void ggml_lmoe_cpu_pack(const ggml_lmoe_block * in, ggml_lmoe_x8 * out, int n_groups);

// one expert, whole, for n tokens: x[i] = packed input, out[i] = result of token i; h: room for GGML_LMOE_CPU_TOKENS * GGML_LMOE_NG_FF
void ggml_lmoe_cpu_expert(const uint8_t * up, const uint8_t * down, const ggml_lmoe_x8 * const * x, ggml_lmoe_x8 * h, float * const * out, int n,
        float inv_limit, float limit);
