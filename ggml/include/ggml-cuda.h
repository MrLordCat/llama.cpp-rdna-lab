#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

// R173: pinned host memory that belongs to one GPU - the tensor stays in RAM and that GPU's kernels
// read it there. Returns NULL when dev is not a device of this backend.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_direct_buffer_type_for_device(ggml_backend_dev_t dev);

// R173 P4: disk tier of MoE expert tensors. A buffer of this type holds no memory; register the file and offset
// of every tensor with ggml_backend_cuda_disk_tensor_set_source instead of loading it, and the backend reads
// what it needs on demand. NULL when dev is not a device of this backend.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_disk_buffer_type_for_device(ggml_backend_dev_t dev);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_is_disk(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_disk_tensor_supported(const struct ggml_tensor * tensor);
GGML_BACKEND_API bool ggml_backend_cuda_disk_tensor_set_source(const struct ggml_tensor * tensor, const char * path, uint64_t offset);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
