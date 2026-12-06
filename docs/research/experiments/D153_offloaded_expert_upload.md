# D153: offloaded MoE expert upload (H2D) on Vulkan and ROCm

Question from the user: the bus seemed to carry about 7 GB/s, even though the second card runs at PCIe 5 x4.

## Bus probe (HIP, `build_logs/d152-sync/bw/h2d_bw*.cpp`)

| Card (PCI) | Link | Pageable | Pinned |
|---|---|---:|---:|
| ROCm0 (06) | x4 | 13.5 GB/s | 14.4 GB/s |
| ROCm1 (03) | x16 | 16.8 GB/s | 28.5 GB/s |

The hardware is fine. Allocating the pinned memory on either device gives the same speed. The losses were in the software path.

## Causes found

1. **Wrong GPU.** Op offload (batch >= 32) sent the MUL_MAT_ID of host-resident experts to the *first* GPU backend, not to the layer's GPU.
2. **No DMA for the second Vulkan card.** The `Vulkan_Host` buffer was pinned only on `devices[0]`. Copies to the other card went through staging and `ggml_vk_synchronize`.
3. **CPU repack.** Q6_K/Q3_K (padded Vulkan device layout) were uploaded with a sync plus a CPU repack. In UD-Q4_K_M, `blk.32-39.ffn_down_exps` are Q6_K.
4. **Readback stall.** The partial expert copy reads the ids back, which stops the scheduler thread until the GPU has finished its queue. On a GPU that is not the first one, this also keeps the earlier GPU waiting for the next ubatch.

## Changes

- `src/llama-context.cpp`: the offloaded MUL_MAT_ID of host-resident weights is pinned to the layer's GPU (`LLAMA_MOE_OFFLOAD_LAYER_DEV=0` disables this).
- Vulkan `vk_transfer.inc`: the host buffer is allocated from the OS (VirtualAlloc / posix_memalign) and imported into the devices through `VK_EXT_external_memory_host`.
  - The other devices import it lazily into `pinned_imports`.
  - `ggml_vk_host_get(..., allow_shared)` sees these imports only for weights (`cpy_tensor_async` with WEIGHTS usage) and for `set_tensor_async`, whose contract keeps the data valid until synchronize.
  - `GGML_VK_NO_PINNED_IMPORT=1` disables the import.
- Vulkan `vk_backend_buffers.inc`:
  - `set_tensor_async` into a COMPUTE buffer goes through the compute queue, so it stays ordered after earlier splits that share that memory.
  - `cpy_tensor_async` never copies user inputs (`GGML_TENSOR_FLAG_INPUT`) asynchronously from pinned memory.
  - New `repad_blocks.comp` shader: Q6_K/Q3_K are expanded on the GPU, reading straight from pinned host memory through BDA. `GGML_VK_NO_GPU_REPAD=1` disables it.
- `ggml-backend.cpp`: MoE full copy without the ids readback when `n_routed >= 4*n_expert` (`GGML_SCHED_MOE_FULL_COPY_RATIO`, 0 disables it).
  - Used only on a GPU that is not the first one in the graph. `GGML_SCHED_MOE_FULL_COPY_FIRST=1` also uses it on the first GPU.
  - If the ids come from another backend, the split backend is synchronized as well.

## Bugs found during the work (fixed)

- **Importing mapped Vulkan memory.** Importing the *mapped memory of another Vulkan device* is invalid. The output was garbage ("////"). It is now replaced by OS memory.
- **Async copies of pinned inputs.** The fork's scheduler queues user inputs and CPU intermediates through `cpy_tensor_async` without a barrier. With pinned DMA, the data is read when the command runs, after the CPU has already overwritten it. Wrong answers resulted ("rigel-" instead of "vega-472"). It is now restricted to weights.
- **Full copy on the transfer queue.** The copy was not ordered after the compute and overwrote `input_cpy` while an earlier split was still using it. The output was garbage, and that gave the false "fast" numbers (5118 t/s). It is now ordered on the compute queue.

## Results

Q4_K_M, `-dev Vulkan2,Vulkan1` / `ROCm1,ROCm0`, ub 1024, L1 = 7876 tokens. KV: Vulkan f16, ROCm f8_e4m3. pp in t/s.

| Offload | Vulkan old | Vulkan D153 | ROCm old | ROCm D153 |
|---|---:|---:|---:|---:|
| `-ot blk.38.ffn_*_exps` (562 MB, 2nd GPU) | ~2640 | **4855** | 2809 | **4627** |
| `-ot blk.3[2-8].ffn_down_exps` (Q6_K, 2nd GPU) | 1772 | **4491** | 2445 | **3493** |
| `-ncmoe 6` (1st GPU) | 2104 | **2944** | 3719 | 3697 |
| no offload (reference) | ~4950 | — | 4862 | — |

- Vulkan `-ncmoe 6` with the x16 card first (`-dev Vulkan1,Vulkan2`): **3665**. With `-ncmoe`, put the faster slot first.
- Breakdown for Vulkan:
  - ncmoe6: no import 2070; import with the partial copy 2926; a full copy on the first GPU would give 2435 (the bus is the limit).
  - down32-38: full copy + repad 4436; full copy without repad 1670; partial copy 1854, where repad gains nothing because of the stall.
- ROCm ncmoe6 is unchanged; the full copy on the first GPU costs 12% there (3258).
- Answers (early/middle record, L1-L3), all 6/6:
  - Vulkan ot38 (full copy + repad);
  - Vulkan ncmoe6;
  - Vulkan down32-38;
  - ROCm ot38;
  - ROCm down32-38;
  - ROCm ncmoe6 at L1 (2/2).
- No regression without offload: Vulkan L1 4940 (2/2); MTP n2 L1 4911/114.5, acceptance 73/106; Qwen3.8 Vulkan L1 1923/32.7 (previously 1843/32.7).

Logs: `build_logs/d153-h2d/`, `build_logs/d147-iq4xs/d153-*`.
