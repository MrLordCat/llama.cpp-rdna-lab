# D158: attention KV cache in host RAM (Vulkan)

Status: success criteria met on L1-L4 (2026-12-08, Q4 proxy). Not committed.

**Summary.** Q4 proxy, KV f8, two cards, KV of all 10 attention layers in RAM, against KV in VRAM in
the same state of the machine (two runs each):

| | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| KV in VRAM | 4076 / 71.3 | 4655 / 68.5 | 4782 / 69.7 | 4175 / 65.6 |
| KV in RAM | 4090 / 71.3 | 4655 / 69.4 | 4799 / 67.2 | 4299 / 64.5 |
| prefill / decode | +0.3% / -0.1% | 0.0% / +1.3% | +0.4% / -3.6% | +3.0% / -1.7% |

VRAM per card (memory breakdown of Vulkan2 at exit, same runs):

| | n_ctx 98K, prompt 64K | n_ctx 131K, prompt 94K |
|---|---|---|
| KV out of VRAM (context buffer) | -480 MiB (645 -> 165) | -640 MiB (848 -> 208) |
| back: prefill stage + block caches | +110 MiB | +142 MiB |
| free VRAM | +370 MiB (3862 -> 4232) | +498 MiB (3581 -> 4079) |

In general per card: the KV frees 5 KiB per context token (5 layers x 1 KiB f8); the block caches
take a fixed ~42 MiB (5 x 8.3); the prefill stage takes about 1 KiB per token of the longest prompt
(one layer's K + V, 16 MiB steps), i.e. a fifth of the freed KV when the prompt fills the context.
Net about 80% of the KV minus 42 MiB: ~340 / 470 / 980 MiB at a full 98K / 131K / 256K. The QSA
indexer cache (127.5 MiB at 98K) stays in VRAM. All answers correct.

## Goal and success criteria

Keep the attention KV cache of Qwen4-35B-A3B in pinned system RAM instead of VRAM, with flash
attention still on the GPU (Vulkan, two RX 9070 XT). Later possibly on disk.

- prefill loss at most 20%, decode loss at most 10% against KV in VRAM, same lane;
- answers 6/6 on L1-L3.

What it buys: the attention KV is 1 KB per token per layer with f8 (10 layers, 5 per card), so at
98K it frees 480 MiB per card, at 256K 1.28 GiB per card. The QSA indexer cache (127.5 MiB per
card at 98K) stays in VRAM: it scores every pool on every token, reading it over PCIe would cost
far more than it saves.

## Mechanism

1. **Per-device host-direct buffer** (`ggml_backend_vk_host_direct_buffer_type_for_device`): OS
   pinned memory imported into one GPU with `VK_EXT_external_memory_host`, named
   `VulkanN_Host_Direct`. Only that GPU reports `supports_buft`, so `SET_ROWS` and FA stay on the
   owning card with no scheduler copies. The D036 type (one buffer for device 0) cannot serve a
   layer split: device 0 is now the iGPU, and a second GPU could not bind the memory.
2. **Placement**: existing `LLAMA_VK_KV_HOST_LAYERS=N` + `LLAMA_VK_KV_HOST_DIRECT=1`. New: caches
   with their own hparams (the indexer) and the MTP draft cache stay in VRAM
   (`LLAMA_VK_KV_HOST_INDEXER=1`, `LLAMA_VK_KV_HOST_MTP=1` move them too);
   `LLAMA_VK_KV_HOST_SHARED_BUFT=1` restores the D036 type - removed 2026-12-10 (audit):
   one host-direct buffer type per GPU only, the single device-0 type cannot serve a layer split.
3. **Prefill staging** (`ggml_vk_flash_attn`): every FA workgroup reads its own K/V tiles, so a
   1024-row ubatch would pull each row over PCIe hundreds of times. For calls with
   >= `GGML_VK_KV_HOST_STAGE_MIN` query rows (default 16) the K and V spans are copied once into
   the pre-dequant scratch (VRAM) and FA reads that. Decode and MTP verify read host memory in place.
4. **Sparse gate for in-place reads**: the dense FA path needs KV >= 16x the selected cells
   (2051 = 512 pools x 4 + 3 tail), about 33K. Below that, decode streamed the whole layer KV over
   PCIe per token (L1 -24%, L2 -35%). For host-resident K/V any reduction now takes the sparse path
   (`GGML_VK_KV_HOST_SPARSE_ANY=0` restores the old gate - removed 2026-12-10 (audit):
   the sparse path is always on for host-resident K/V read in place).
5. **Prefill prefetch on the transfer queue** (`ggml_vk_kv_prefetch_plan`, default on,
   `GGML_VK_KV_HOST_PREFETCH=0` falls back to item 3). Per graph the backend finds the prefill FA nodes
   with host K/V and the `SET_ROWS` nodes writing into their spans, then:
   - graph start: a signal-only compute submit (earlier writes to the host KV are done), then the
     first layer's K/V span is copied into a VRAM stage on the SDMA queue;
   - before the layer's first `SET_ROWS`: the batch ends, the next batch waits for the copy
     (timeline semaphore);
   - `SET_ROWS` writes its rows into the host cache and into the stage (the copy may have read the host
     rows before they were written), through a dst override in `ggml_vk_op_f32`;
   - FA binds the stage instead of the host span;
   - after the FA: the batch ends, a signal-only submit marks the stage free, the next layer's copy is
     submitted with a wait on it. It runs while the GDN/MoE layers between two attention layers compute.

   One stage (K + V) per card, grown in 16 MiB steps (about `n_kv` KB at most, the same as the
   synchronous staging). f32/f16 caches (fused ROPE+SET_ROWS path) and layers whose writers do not fit
   the pattern keep the synchronous staging.
6. **Decode block cache in VRAM** (`ggml_vk_kv_pool_cache_*`, default on, `GGML_VK_KV_POOL_CACHE=0`
   reads host memory in place). Per attention layer: 2080 slots of 4 cells (K + V + mask + state
   8.3 MiB). After the sparse compact pass of a single-token FA call:
   - `kv_pool_cache_update.comp` (one workgroup): one lookup per selected 4-cell block in a
     block -> slot map; hits keep their slot and set a reference bit; misses take slots from a CLOCK
     hand (two laps at most, skipping slots hit or taken in this call) and are queued as
     (block, slot) pairs. It writes the index list rewritten to cache rows and the mask row gathered into
     cache-row order, so the FA shaders read K, V and the mask with one index and are unchanged;
   - `kv_pool_cache_copy.comp` (64 workgroups) copies the queued blocks from host memory;
   - FA binds the cache, the rewritten list and the gathered mask.

   Staleness: `SET_ROWS` into a cached span runs `kv_pool_cache_inval.comp` on its row indices;
   writes to host-direct buffers outside graphs (set_tensor, memset, copy, clear: state restore,
   `--cache-ram`) bump a generation counter that resets the caches; a graph node other than
   `SET_ROWS` writing host memory (K shift) resets them too. The update shader needs
   8 B of shared memory per list entry: with the 32 KiB that AMD reports on Windows it holds 3584
   (QSA lists are 2051). The three pipelines compile when the first host-direct buffer is allocated;
   compiling on the first long decode token cost L1 decode 71 -> 59.

   Policy chosen on the decode trace below by a host simulation (hit rate per layer, 513 blocks per
   token): 1024 slots LRU 0.67-0.92, FIFO 0.65-0.90, CLOCK 0.68-0.92; 2080 slots LRU 0.79-0.98,
   FIFO 0.77-0.97, CLOCK 0.79-0.98 (mean about 0.94); 4096 slots 0.89-0.99 for all three.

## Results

Qwen4 UD-Q4_K_M as the proxy (KV identical to Q6), KV f8, `-dev Vulkan2,Vulkan0`, b8192/ub1024,
`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, answers harness, one run per point. Prefill / decode, t/s:

| | L1 | L2 | L3 |
|---|---|---|---|
| KV in VRAM, run 1 | 4885 / 73.0 | 5091 / 68.9 | 5038 / 70.0 |
| KV in VRAM, run 2 | 4840 / 73.3 | 5058 / 69.0 | 5009 / 70.1 |
| KV in RAM, dense gate | 4787 / 55.2 | 4796 / 44.8 | 4483 / 64.1 |
| **KV in RAM, sparse gate** | **4826 / 67.8** | **4818 / 66.7** | **4500 / 64.5** |
| loss vs mean VRAM | -0.7% / -7.4% | -5.1% / -3.3% | -10.4% / -7.9% |

All runs 6/6. VRAM context buffer per card at 98K: 645 -> 165 MiB.

Where the time goes (estimates from the numbers above):

- decode: about +1.0 ms per token for ~20 MB of in-place sparse reads (2051 cells x 1 KB x 10
  layers), roughly 19 GB/s across the two cards in series. The cost is set by the selection size,
  not the context, so it should stay near 1 ms at L4/L5;
- prefill: about +1.4 s at L3 for ~20 GB of staging copies (each ubatch copies `n_kv` KB per
  layer), roughly 14 GB/s, done on the compute queue between layers. This grows with the square of
  the prompt, so L4/L5 are the risk for the 20% limit.

### Prefetch (2026-12-08 evening, desktop back on the discrete GPU)

The desktop now renders on the RX 9070 XT again (user: this state is the new baseline), so every
number in this block is from the same evening, same lane as above. MRT (Windows malware scan) ran on
one core during all of it; the three variants were run back to back.

| | L1 | L2 | L3 |
|---|---|---|---|
| KV in VRAM, run 1 | 4102 / 71.2 | 4635 / 68.5 | 4754 / 69.6 |
| KV in VRAM, run 2 | 4050 / 71.5 | 4676 / 68.4 | 4809 / 69.8 |
| KV in RAM, synchronous staging | 4004 / 65.9 (4039 / 66.5) | 4393 / 66.3 | 4287 / 64.0 |
| KV in RAM, prefetch, run 1 | 4048 / 65.6 | 4356 / 64.9 | 4781 / 62.1 |
| KV in RAM, prefetch, run 2 | 4082 / 64.9 | 4595 / 65.0 | 4721 / 62.5 |
| **prefetch vs mean VRAM** | **-0.3% / -8.5%** | **-3.8% / -5.2%** | **-0.6% / -10.7%** |

All answers correct. The L3 staging cost (-10.4% synchronous) is hidden; prefill is now within the
20% limit with room to spare. Decode is the open part: -5..-11%, the L3 point is over the 10% limit.
Decode does not touch the prefetch code (no prefill FA in the graph), so the decode loss is the
in-place sparse read itself (about +1.6 ms per token at L3).

### Decode: how stable the selection is

Temporary trace (`TMP-D158`, `GGML_VK_KV_SEL_TRACE=1`): row 0 of the sparse index list of every
decode FA call, compared on the host with the previous tokens. 512 decode tokens over L1-L3, KV in RAM:

| window (tokens) | hit rate, mean of 10 layers | distinct cells in window (cache size) |
|---|---|---|
| 1 (previous token) | 0.70 (0.54-0.75) | 2050 |
| 4 | 0.85 | ~3.5K |
| 16 | 0.92 | ~6K |
| 64 | 0.96 | ~10K |

The worst layer is the first attention layer of the first card (0.54 / 0.83 at 16, union 10K).
A VRAM cache of about 8K cells per layer (8 MiB K+V, 40 MiB per card) would serve about 93-95% of
the selected cells, so PCIe reads per token drop from ~10 MB to well under 1 MB per card.

### Decode block cache (item 6), same evening, MRT finished before run 2

| | L1 | L2 | L3 |
|---|---|---|---|
| KV in RAM, prefetch + block cache, run 1 | 4118 / 71.1 | 4670 / 70.0 | 4802 / 67.5 |
| KV in RAM, prefetch + block cache, run 2 | 4062 / 71.5 | 4640 / 68.7 | 4796 / 66.8 |
| vs mean VRAM | +0.3% / -0.1% | 0.0% / +1.3% | +0.4% / -3.6% |

Decode against the prefetch-only rows above: 65.3 -> 71.3, 64.9 -> 69.4, 62.3 -> 67.2. All answers
correct. The run before the pipelines were compiled ahead had L1 decode 59.0 (compile on the first
token), L2 69.6, L3 67.7.

L4 (bench2 via `qm_run.ps1`, prompt 94232, n_ctx 131072, two runs each):

| | prefill | decode |
|---|---|---|
| KV in VRAM | 4184 / 4167 | 65.70 / 65.49 |
| KV in RAM | 4303 / 4295 | 64.51 / 64.44 |
| change | +3.0% | -1.7% |

## Environment notes (2026-12-08)

- Displays now hang off the iGPU (hybrid). Vulkan numbering changed: **Vulkan1 is the iGPU**, the
  RX 9070 XT are Vulkan2 and Vulkan0. Harnesses with the old `Vulkan2,Vulkan1` default load half the
  model on the iGPU; `answers_generic.py` catches it (card assert).
- VS Code, Steam and dwm allocate about 2.6 GiB on Vulkan0. Without
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` the driver then puts part of Vulkan0's buffers in system
  RAM (GPU time per token 9.2 vs 5.5 ms on the other card, Q4 L1 2170 / 70). With it Q4 is back to
  4885 prefill, but decode is 73 instead of ~90 on 2026-12-06.
- Full Q6 does not fit on Vulkan0 in this state even with KV in RAM (free 0 MiB, prefill ~530).
  The Q6 lane needs the desktop apps moved to the iGPU (Windows graphics preference) first.

## Next

1. Prefill: done (item 5). L5 only with permission.
2. Decode: done (item 6). Not yet exercised: MTP verify (several query rows, reads host memory in
   place), state restore and K shift (reset paths), `GGML_VK_KV_POOL_CACHE_SLOTS=4096` for the last
   few percent at L3.
3. Q6 L1-L3 and L4 once Vulkan0 is free again; MTP with the freed VRAM.
4. Disk: in-place reads of 2 KB pools from NVMe would need about 10K random reads per token, so
   only with the pool cache in RAM/VRAM in front of it.

Files: `ggml/include/ggml-vulkan.h`, `ggml/src/ggml-vulkan/runtime/vk_backend_buffers.inc`,
`vk_backend_registry.inc`, `vk_dispatch.inc`, `vk_common.inc`, `vk_backend_execution.inc`,
`vk_graph.inc`, `vk_ops.inc`, `vk_op_pipeline.inc`, `vk_shaders.inc`, `vulkan-shaders-gen.cpp`,
`vulkan-shaders/kv_pool_cache_{update,copy,inval}.comp`, `src/llama-kv-cache.cpp`. Scripts:
`build_logs/d158-kv-host/run.ps1` (answers harness, L1-L3), `build_logs/d148-mtp/qm_run.ps1` (L4,
with `-Env 'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1;LLAMA_PLE_STREAM=1;LLAMA_NO_INPUT_OFFLOAD=1;...'`).
The temporary selection trace used for the table above has been removed.
