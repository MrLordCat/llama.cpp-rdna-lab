#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// R245: the kernel for this node does not read what ggml_gated_delta_net_set_steps calls zero, so nobody has to write it
bool ggml_cuda_gdn_leaves_zeros(const ggml_tensor * gdn, int device);

// R172 K7: the decode GDN computes its own inputs, so the nodes that made them are not launched:
//   q, k  = SCALE(RMS_NORM(q_raw / k_raw))       (the FLA l2 norm of qwen4exp)
//        or L2_NORM(q_raw / k_raw)               (R192, qwen35: l2 = true, only eps is used)
//   g     = MUL(SOFTPLUS(ADD(alpha, dt)), a)
//   beta  = SIGMOID(beta_raw)
// Bit-exact with those nodes (same formulas and reduction order). The *_ref tensors, when set
// (GGML_CUDA_GDN_PROLOGUE_VERIFY), are the outputs of the replaced nodes, computed as usual: the
// kernel compares its values with them bit for bit and counts the mismatches in *bad.
struct ggml_cuda_gdn_prologue_host {
    const ggml_tensor * q_raw = nullptr;
    const ggml_tensor * k_raw = nullptr;
    bool  l2    = false;
    float eps_q = 0.0f, scale_q = 1.0f, bias_q = 0.0f;
    float eps_k = 0.0f, scale_k = 1.0f, bias_k = 0.0f;
    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * a     = nullptr;
    const ggml_tensor * beta  = nullptr;
    const ggml_tensor * q_ref = nullptr;
    const ggml_tensor * k_ref = nullptr;
    const ggml_tensor * g_ref = nullptr;
    const ggml_tensor * b_ref = nullptr;
    unsigned int *      bad   = nullptr;
};

// shapes this kernel supports (decode: one token, one sequence, S_v 128, scalar gate, no replay)
bool ggml_cuda_gdn_prologue_supported(const ggml_tensor * gdn);

void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gdn_prologue_host & p);
