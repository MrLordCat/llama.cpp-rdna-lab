#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// R172 G5: the keys read as rows k_idx of k_rows (the sources of the GET_ROWS that gathered them)
void ggml_cuda_lightning_indexer_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k_rows, const ggml_tensor * k_idx);
bool ggml_cuda_lightning_indexer_gather_type_ok(ggml_type type);
// R243, R250: can the f16 kernel of prompts compute these scores when the keys are q8_0 rows?
bool ggml_cuda_li_prompt_ok(int device, const ggml_tensor * dst);
// the same scores from q8_0 key rows at keys, stride bytes apart
void ggml_cuda_li_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const char * keys, size_t stride);
// the q8_0 rows that a GET_ROWS picks, side by side in its result
constexpr size_t GGML_CUDA_LI_KEY_BYTES = 136;
void ggml_cuda_li_key_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
