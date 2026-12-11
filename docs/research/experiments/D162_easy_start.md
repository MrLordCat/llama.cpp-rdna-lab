# D162: a plain-user start - defaults, launch scripts, what to claim

Goal: a user with one or two 16 GB cards builds and runs the fork without knowing the
env vars of D153-D161, and gets the speed the README shows. Reference machine:
Windows 11, Ryzen 7 7700, 32 GB RAM, RX 9070 XT x8 (Vulkan0, renders the desktop:
1.5-2.1 GB) and x4 (Vulkan2, no desktop). Answers harness everywhere
(`build_logs/d162-easy/run.ps1`, synthetic prompt, 2 record checks per level, all
correct), KV f8, b8192/ub1024 unless noted. Prefill / decode t/s.

## What a plain command did before this change

Qwen4 Q6, two cards, 98K, the README command without its env vars and `-ot`:

| run | L1 (7.9K) | L2 (30.6K) | L3 (64K) | note |
|---|---|---|---|---|
| README recipe, `-ts 1,1`, all in VRAM | 572 / 83.7 | 731 / 27.7 | 3364 / 26.8 | Vulkan0 spilled 1.9 GB into shared memory |
| `-fit on` (upstream auto-fit) | 1326 / 52.4 | 1382 / 50.7 | 1361 / 51.1 | fit moved all 21 expert layers of Vulkan0 to the CPU |

The README numbers (3800 / 85, 4500 / 81) need the desktop off these cards: with
1.5-2 GB of the display card taken, Q6 at 98K does not fit in VRAM any more, and the
driver's budget (15419 MiB on both cards) did not show it.

## Code defaults

- **Real free VRAM on Windows** (`vk_backend_registry.inc`): free = min(driver budget,
  total - OS "GPU Adapter Memory\Dedicated Usage" of the adapter's LUID), pdh.dll
  loaded at run time. Vulkan0 now reports 14436-14853 MiB free instead of 15419.
  `GGML_VK_OS_MEMORY_USAGE=0` restores the driver budget.
- **PLE table on the CPU** without `-ot per_layer_token_embd=CPU` (loader; an explicit
  `-ot` still decides), and **streamed** when it is more than 40% of the RAM
  (`LLAMA_PLE_STREAM` set before tensors are created; Q6 20.3 GB on 32 GB streams, Q4
  10.7 GB stays in RAM). Explicit `LLAMA_PLE_STREAM=0/1` wins.
- **Input layer on the CPU on any number of GPUs** when the first device's weights
  leave less than 3 GiB (D161 did one GPU only); the PLE table is no longer counted.
  Q6 on two cards: 14774 MiB on Vulkan2 -> CPU, as the recipe did by hand.
- **Low-VRAM warning** after the context is created: less than 128 MiB free on a GPU.
  It fired on the spilled runs ("only 0 MiB of the 16304 MiB of Vulkan0 are free").

## Q6 on two cards with the desktop on one

| placement | L1 | L2 | L3 | free / note |
|---|---|---|---|---|
| KV in RAM (10/10 layers) | 3989 / 64.8 | 4396 / 68.5 | 4340 / 65.3 | Vulkan0 0 MiB, spilled ~0.8 GB |
| KV in RAM + experts blk.38-39 | 3894 / 68.1 | 4382 / 66.5 | 4455 / 63.9 | the prefill ring took ~1 GB of what 2 layers freed |
| **KV in RAM + experts blk.36-39** (serve.ps1 plan) | **3779 / 65.7** | **4361 / 65.4** | **4449 / 62.2** | no warning |
| KV in VRAM + experts blk.35-39 | 3806 / 66.2 | 4359 / 61.2 | 4345 / 63.5 | Vulkan2 0 MiB |

Any offload costs about 20% decode against the all-VRAM 80-87; prefill is unchanged.
With MTP on top (D161, five layers, f8 tail): 3635 / 68.9 (L1), 4066 / 75.0 (L3).

## Launch scripts

`build.ps1` / `build.sh`: tool checks, configure, build `llama-server`; on Windows the
MinGW runtime DLLs the exe imports are copied next to it, recursively through
objdump (winlibs' `libgomp-1.dll` needs `libdl.dll`; without it the exe failed with
0xC0000135 on a PATH without MinGW).

`serve.ps1` / `serve.sh`: presets `q6`, `q4`, `qwen38`; GPUs from `--list-devices`
(integrated ones skipped, most free memory first), RAM, then a tier:

- two cards, Qwen4: all in VRAM if sum(free - 400 - KV/indexer/state - 221) >= weights;
  else KV in RAM (margin 1100, compute 330); else k expert layers of the last card
  in RAM, k = ceil((weights + 1.55 E - budget) / (E - S)), E/S = expert layer and its
  64-slot cache (Q6 636/159, Q4 459/112 MiB);
- one card, Qwen4: b/ub 4096, KV in RAM, the last k layers' experts in VRAM with
  k = floor((free - 400 - dense - 40 S - ctx - 2950) / (E - S)), then RAM up to
  0.44 x RAM - host KV, then disk;
- Qwen3.8: f8 KV if it fits, else q4_0 KV, else KV layers in RAM.

Runs of the plans (this machine, 2026-12-11):

| model, cards | plan | L1 | L2 | L3 |
|---|---|---|---|---|
| Qwen4 Q6, 2 | KV + 4 expert layers in RAM | 3779 / 65.7 | 4361 / 65.4 | 4449 / 62.2 |
| Qwen4 Q4, 2 | all in VRAM | 4987 / 74.5 | 5035 / 70.3 | 4933 / 70.9 |
| Qwen4 Q6, 1 (Vulkan2) | 6 VRAM / 19 RAM / 15 disk | 1704 / 41.2 | | 1678 / 40.8 |
| Qwen4 Q4, 1 (Vulkan2) | 11 VRAM / 27 RAM / 2 disk, PLE streamed | 2593 / 62.2 | | 2435 / 56.4 |
| Qwen3.8 IQ4_XS, 1 (Vulkan2), 48K | all in VRAM | 1175 / 35.4 | 1050 / 32.9 | |
| Qwen3.8 UD-Q4_K_M, 2 | all in VRAM | 1833 / 31.6 | 1754 / 29.6 | 1518 / 26.9 |

The first one-card Q6 plan put 20 layers in RAM (0.46 x RAM): 1058 / 37.8 and
1019 / 40.5, RAM available fell to 0.7 GB and the disk layers lost their file cache.
0.44 gives D160's 19 layers and its speed.

The first one-card Q4 run kept the 10.7 GB PLE table in RAM (it is under 40% of 32 GB)
next to 13.4 GB of pinned experts and KV: RAM available fell to 3 MB. The scripts now
stream the table whenever experts are in RAM, as D160 did by hand. Q4 is 4% below D160
(2696 / 62.9, 2501 / 57.7 with 12 / 28 / 0): the script keeps one more layer out of VRAM.

That run also crashed on its second request: the server's prompt cache (`--cache-ram`,
on by default with 8 GiB) saved the slot state through the Vulkan async copy, which
asserted on the `Vulkan2_Host_Direct` KV buffer. Any host-KV server (D158) hit it on the
first new conversation; the answers harness runs with `--cache-ram 0` and never saw it.
The async copies now take the buffer's synchronous path for this device's other buffer
types (`vk_backend_buffers.inc`); with the fix the same run saved five prompts (up to
871 MiB of state), restored one and answered correctly. A live `serve.ps1 q4` start from a PATH
without MinGW answered correctly (76 t/s after the first, shader-compiling request)
and stopped cleanly on Ctrl+C.

## What other projects do (2026-12-11)

Checked at the sources: upstream FP8 KV aborts on Vulkan
([#32315](https://github.com/ggml-org/llama.cpp/issues/32315)); upstream Vulkan reads
Qwen4 prompts with dense masked attention, the sparse gather is decode-only
([#34375](https://github.com/ggml-org/llama.cpp/issues/34375)); upstream has an expert
cache for host experts (`--moe-cache-mib`, docs/moe-cache.md, in-graph on CUDA).
From a web survey, not re-checked: upstream supports Qwen4 (`qwen4exp`) and its MTP,
streams PLE rows from disk, ships source-only releases; LM Studio and Lemonade run
RDNA4 on Windows (Vulkan/ROCm); vLLM/SGLang have no Windows path for gfx1201. So the
README leads with sparse prefill on Vulkan, FP8 KV on Vulkan, KV/experts beyond VRAM
on Vulkan and the sizing to the machine, not with Qwen4 support, MTP or PLE streaming.
