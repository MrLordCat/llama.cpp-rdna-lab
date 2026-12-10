#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_VK_NAME "Vulkan"
#define GGML_VK_MAX_DEVICES 16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init(size_t dev_num);

GGML_BACKEND_API bool ggml_backend_is_vk(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_vk_get_device_count(void);
GGML_BACKEND_API void ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type(void);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_direct_buffer_type(void);
// D158: pinned host memory imported into one Vulkan device and read by its shaders directly (zero-copy over
// PCIe). Only that device reports support for it, so the scheduler keeps ops on the owning GPU.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_direct_buffer_type_for_device(ggml_backend_dev_t dev);
// D159: disk tier of MoE expert tensors. A buffer of this type holds no memory; register the file and offset of
// each tensor allocated in it (instead of loading it) and the device reads the experts from the file on demand.
// Returns NULL when the device cannot (needs VK_AMD_device_coherent_memory, enabled by LLAMA_VK_EXPERTS_DISK).
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_disk_buffer_type_for_device(ggml_backend_dev_t dev);
GGML_BACKEND_API bool ggml_backend_vk_buffer_is_disk(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_vk_disk_tensor_set_source(const struct ggml_tensor * tensor, const char * path, uint64_t offset);
// D160: the device block layout (Q3_K/Q6_K blocks are padded). A disk-tier source must hold the tensor in this
// layout: ggml_backend_vk_tensor_device_size bytes, converted from the ggml layout by ..._to_device_layout
// (n_src bytes of whole blocks).
GGML_BACKEND_API size_t ggml_backend_vk_tensor_device_size(const struct ggml_tensor * tensor);
GGML_BACKEND_API void   ggml_backend_vk_tensor_to_device_layout(const struct ggml_tensor * tensor, const void * src, void * dst, size_t n_src);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void);

#ifdef  __cplusplus
}
#endif
