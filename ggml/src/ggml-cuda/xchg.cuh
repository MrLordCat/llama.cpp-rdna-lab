#include "common.cuh"

struct ggml_cgraph;

// R191: GGML_OP_XCHG, two devices that compute two halves of one graph at the same time. Every kernel writes its part to
// coherent host memory, sets a sequence flag per block, waits for the flag of the same block on the other side and reads
// that part. No runtime dependency between the devices: both graphs are submitted at once, captured graphs replay as they
// are (13 us per exchange of 26 KiB on two RX 9070 XT).
//
// BEGIN and END: PCIe takes as long for the sums of a prompt batch as the cards for its matrices. So these sums have a
// stream of their own on another hardware queue, where a few waves carry them while the main stream computes the next part
// of the batch. The two streams wait for each other through flags in device memory.

bool ggml_cuda_xchg_supported();

// before a graph: the buffers of its exchanges, and the timeouts of earlier ones. Returns 0 for a graph without exchanges,
// else 1 + its side: such a graph must be submitted at once, the other device waits for it. The graph of side 1 comes
// second: until it is submitted nothing may wait for the device of side 0
int ggml_cuda_xchg_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// after a graph with exchanges that was not captured: submits it and the kernels that carry its large sums. A graph with
// large sums but without a SEND or JOIN is not the last one of its side, it is submitted with the next ones
void ggml_cuda_xchg_end(ggml_backend_cuda_context & ctx);

// BEGIN or END: a graph that cannot be captured, since it launches on two streams
bool ggml_cuda_xchg_is_apart(const ggml_tensor * t);

void ggml_cuda_op_xchg(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// SUM of a few rows, RMS_NORM, MUL, ADD (the residual), RMS_NORM, MUL from node i on: what stands between two matrices of a
// transformer. Or without the first norm (R192). Returns the number of nodes, 0 = no match. The answer depends on the graph
// alone, not on addresses: both sides have to give the same one
int ggml_cuda_xchg_norm_match(const ggml_cgraph * cgraph, int i);

// all of them in one launch, instead of two or three
void ggml_cuda_op_xchg_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_nodes);

// the context is freed
void ggml_cuda_xchg_free(const ggml_backend_cuda_context * ctx);
