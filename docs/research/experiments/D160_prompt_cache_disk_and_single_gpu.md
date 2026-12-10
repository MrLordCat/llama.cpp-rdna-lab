# D160: disk tier for the server prompt cache, Qwen4 on one GPU

Status: accepted (2026-12-10). Follows D158 (attention KV in pinned RAM) and D159 (MoE experts in RAM / on disk).

## 1. Indexer cache in the sequence state (bug fix)

`llama_memory_hybrid_idx` (qwen4exp QSA) inherited `state_write`/`state_read` from `llama_memory_hybrid`, so the
indexer cache (raw | pooled keys per cell) was not part of a saved sequence. After a restore from the server
prompt cache (`--cache-ram`) the indexer still held the keys of the sequence that used the cells before, and
QSA scored pools with them: one wrong answer in 9 in the cold-turn bench below.

Fix (`src/llama-memory-hybrid-idx.{h,cpp}`): the idx cache is written/read after the hybrid state (skipped for
`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoints like the attention cache). After reading, the idx cells must
sit where the attention cells are (QSA addresses indexer rows by attention cell); otherwise the restore throws
and the server reprocesses the prompt. The pool layout is marked stale so the sequence re-pools.
State size grows by ~272 B per cell and attention layer (~60 MB at 22K tokens).

## 2. Disk tier of the server prompt cache

`--cache-disk DIR` (`LLAMA_ARG_CACHE_DISK`), `--cache-disk-mib N` (default 32768, 0 = no limit).

- Prompts evicted from the RAM tier (`--cache-ram`) go to a writer thread that stores one file per prompt
  (`prompt-<fnv64 of tokens>-<n>.lpc`: tokens, main and draft state, checkpoints). Prompts waiting for or in
  their write stay usable from memory.
- `load()` picks the best entry by the existing LCP rule over RAM entries, then pending writes, then disk
  entries (a slower tier wins only when strictly better). A loaded file stays on disk (another slot or branch
  may want it); a longer prompt that contains it replaces it when it reaches the disk.
- The index is rebuilt from the directory at start. On exit (and when the server sleeps) the slots' prompts
  and the RAM tier are flushed to disk, so sessions survive a restart.
- Files carry a tag (build, model file, description, parameter count, size, KV types, draft): files of another
  model or build are ignored. `.tmp` leftovers older than an hour are deleted at start. LRU trim by size;
  section 4 has the full tag and trimming rules.
- With `--cache-ram 0` and `--cache-disk` every saved prompt goes straight to disk.

Bench `build_logs/d160-prefix-cache/cold_turns.py`: Q4, two cards `-ts 1,1`, ctx 65536, 3 agent sessions of
~22K tokens served round-robin through one slot, 3 turns (+1 after a restart), time to first token of a
returning turn:

| | returning turn | after restart | answers |
|---|---|---|---|
| no prompt cache (`--cache-ram 0`) | 6.2-6.6 s | - | 9/9 |
| RAM cache (default 8 GiB), before the fix | 0.62-0.64 s | - | 8/9 |
| RAM cache, after the fix | 0.64-0.71 s | - | 9/9 |
| disk (`--cache-ram 700`), synchronous writes | 1.2-1.7 s | 1.2-2.0 s | 12/12 |
| disk, writer thread | **0.79-0.86 s** | **1.2-1.4 s** | 12/12 |

Restore from the file cache: read 150-200 ms + state set 55-75 ms; cold after a restart ~0.6 s per ~920 MB.
A session's state grows ~148 MB per turn: every turn adds GDN checkpoints of 71 MB each.

## 3. Qwen4 on one RX 9070 XT

### GPU-visible system memory is capped

Windows gives the GPU about half of the RAM as system memory (here ~14.4 GB of 29.7 GB). Pinned imports beyond
that fail (`ErrorOutOfDeviceMemory`) and `ggml_vk_host_malloc` fell back to a host-visible memory type, which
on a ReBAR card is the BAR window - VRAM. The first Q6 attempt (28 expert layers in RAM, 18.8 GB pinned)
silently put 4.3 GB of "host" buffers into VRAM and ran out of device memory. The fallback now logs a warning.
So on this machine the RAM tier holds at most ~13.4 GB of experts next to the 0.96 GB KV (98K).

### Q6_K experts in RAM and on disk

All UD-Q6_K_XL experts are Q6_K (630 MiB per layer, 25.4 GiB); D159 kept Q3_K/Q6_K in VRAM because Vulkan stores
them in a padded block layout (D153: 210 -> 212 bytes).

- RAM: the host-direct buffer type keeps Q3_K/Q6_K in the device layout (`get_alloc_size` = device size,
  `set_tensor`/`get_tensor` convert, `cpy_tensor` refuses). Ring copies, the decode cache and in-place reads see
  VRAM bytes. Only the mmap load path goes through `set_tensor`, so without mmap they stay in VRAM.
- Disk: the loader writes a padded copy of each such tensor once next to the model
  (`<model>.vkpad/<tensor>.bin`, reused while its header still matches the shard; 636 MiB per Q6 layer) and
  registers it as the disk source (`ggml_backend_vk_tensor_device_size`, `ggml_backend_vk_tensor_to_device_layout`).
- The expert cache slot size is the device size of one expert.

The disk tier reads through the OS file cache, so free RAM acts as an elastic tier outside the pinned cap:
decode misses of disk layers read at 9-12 GB/s (file cache), not at NVMe speed.

### Results

`build_logs/d160-single-gpu/run.ps1` (answers harness, KV f8 in RAM (D158), 98K, `-b 4096 -ub 4096`, memory
sampled from the OS counters). All answers correct (2 records x L1/L3).

| model, card | experts: VRAM / RAM / disk, cache slots | L1 pp / tg | L3 pp / tg | VRAM peak |
|---|---|---|---|---|
| Q4, Vulkan2 (x4) | 12 / 28 / 0, 64 | 2696 / 62.9 | 2501 / 57.7 | 15.1 GB |
| Q4, two cards (same build) | - | 3688 / 74.1 | 3680 / 71.3 | |
| Q6, Vulkan2 | 11 / 19 / 10, 32 | 1809 / 32.3 | 1782 / 32.6 | 15.0 GB |
| Q6, Vulkan2 | 6 / 19 / 15, 64 | **1714 / 41.9** | **1695 / 41.0** | 14.9 GB |
| Q6, Vulkan0 (x8, desktop 1.4 GB) | 4 / 19 / 17, 60 | 1422 / 44.0 | 1441 / 43.4 | 15.3 GB incl. desktop |
| Q6, two cards (D156) | - | ~3800 / 85 | ~4500 / 81 | |

- Q4 on one card: prefill -26..-30%, decode -14..-16% against two cards.
- Q6 on one card: about half the two-card speed. Decode is bound by expert cache misses: 64 slots instead
  of 32 (fewer resident layers, more on disk) gave +28% decode for -5% prefill.
- RAM available during the runs 8.6-9.8 GB; it dips to 0.4-0.9 GB while the model loads (pages of the
  mapped file in the working set).
- The MTP layer (blk.40) is not loaded without MTP; `-ot` for it is not needed.

### Attention KV on disk: not done

With D158 the attention KV is already out of VRAM. On disk it would only free its share of the pinned cap
(0.96 GB at 98K = ~1.5 Q6 expert layers moved from disk to RAM), while it needs a host-thread read path for
prefill spans and decode misses and a write-back path for new rows inside the Vulkan backend.
Deferred until a context or RAM size makes it matter.

## 4. Behaviour after the 2026-12-10 audit

### Padded (Q3_K/Q6_K) disk-tier sidecars

- A Q3_K/Q6_K tensor in the disk tier is served from `<model>.vkpad/<tensor>.bin`: a 4096-byte header
  (`VKPAD1`: version, type, shape, padded size, source shard size/mtime/offset) followed by the padded
  device-layout blocks, so the payload starts 4 KiB-aligned for unbuffered reads.
- The sidecar is reused only while that header still describes this tensor and shard; a replaced shard (size
  or mtime changed) or a different tensor layout regenerates it. It is written under a per-process temp name
  (`<tensor>.bin.tmp-<pid>`) and renamed into place.
- If the model directory is not writable, the pre-flight keeps the tensor out of the disk tier (the host tier
  when `LLAMA_VK_EXPERTS_HOST` matched, the default buffer otherwise). If the write fails after the pre-flight
  (directory became read-only or full), the copy goes to `<system temp>/llama-vkpad/<hash>-<tensor>.bin` and
  the tensor stays in the disk tier.
- The tensor is registered at file offset 4096. Disk-tier buffers are read-only: `set_tensor`/
  `memset_tensor` abort, `clear` is a no-op and `get_tensor` converts padded blocks back; `--check-tensors`
  does not validate them at load.

### Prompt cache disk tier

- `--cache-ram 0` means "no RAM tier": with `--cache-disk` every saved prompt goes to the writer and then to
  disk (the cache is created with a 1 MiB limit only to keep the writer fed); without `--cache-disk` the
  prompt cache is off. `--cache-disk-mib N` limits the directory (default 32768, `0` = no limit).
- The tag is `build|model file|description|n_params|model size|k=<type>|v=<type>|fa=<mode>|swa_full|kvu|n_ctx_seq|n_seq_max|backends|draft`,
  where `backends` is the family of each device (digits stripped) and `draft` is `<file or mtp>:<n_params>:<size>`
  (`none` without speculation). Another tag means a foreign file: it is ignored and startup trimming removes it first.
- At start the directory is indexed: stale `.tmp` files older than one hour are removed (a younger one may
  belong to another server), an `.lpc` file that carries our tag but cannot be read back is removed, and the
  size limit is applied at once - foreign files first, then least recently used by mtime; the newest entry
  always stays.
- A file is `prompt-<fnv64 of tokens>-<n_tokens>-<pid>.lpc`, written as `.tmp` and renamed. A prompt already
  on disk is skipped; an entry contained in the new prompt is replaced; LRU trim runs after each write.
- A load picks the best entry by the LCP rule over RAM, pending writes and then disk (a slower tier wins only
  when strictly better). The file stays on disk, its mtime is touched, and an unreadable entry is removed.
- On exit (and when the server sleeps) the RAM tier is flushed newest first; prompts larger than the whole
  disk tier are skipped, so they cannot evict everything else.

## Files

- `src/llama-memory-hybrid-idx.{h,cpp}` - indexer state.
- `tools/server/server-task.{h,cpp}`, `tools/server/server-context.cpp`, `common/arg.cpp`, `common/common.h` -
  prompt cache disk tier.
- `ggml/src/ggml-vulkan/runtime/vk_backend_buffers.inc`, `vk_dispatch.inc`, `vk_backend_execution.inc`,
  `vk_transfer.inc`, `ggml/include/ggml-vulkan.h`, `src/llama-model-loader.cpp` - Q6_K in RAM / on disk,
  fallback warning.
