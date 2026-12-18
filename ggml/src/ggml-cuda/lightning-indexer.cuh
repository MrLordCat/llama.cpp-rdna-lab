#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// R172 G5: the keys read as rows k_idx of k_rows (the sources of the GET_ROWS that gathered them)
void ggml_cuda_lightning_indexer_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k_rows, const ggml_tensor * k_idx);
bool ggml_cuda_lightning_indexer_gather_type_ok(ggml_type type);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
