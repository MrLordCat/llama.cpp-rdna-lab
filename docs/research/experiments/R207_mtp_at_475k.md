# R207: MTP for Qwen4 at 475K (ROCm, 2026-12-28)

## Status

| | |
| --- | --- |
| State | done for Qwen4 Q4 on two cards, on by default in `serve.ps1 q4 -Mtp` |
| Best result | agent session at 475K: writing **142 t/s instead of 87**, a file back 458 instead of 396, the work after the first prompt 48 s instead of 64. Reading 5392 t/s |
| How | the draft head has a context of its own of 32K tokens instead of 475K, and the HIP runtime takes 140 MiB less of every card |
| Price | none measured: same drafts, same speed at 64K |
| Other plans | Q6 on two cards keeps its ngram drafts; one card and NemoChonk cache 140-200 MiB more experts, no change of speed at L3 |
| Next step | missing experts on the CPU for Qwen4 on one card, section 7 |

Harness: `build_logs/r207-mtp475/` (git-ignored): `mem.py` (what each card holds, step by step, and every buffer), `hipmem.py` (what the runtime takes). Related:
[R206](R206_tests_again.md) (where others are ahead), [R203](R203_halves_without_a_copy.md), [R176](R176_rocm_475k_context.md).

## 1. Hypothesis

At 475K the plan turned MTP off: by its count about 225 MiB were missing per card, 520 with a desktop. mofumofu writes 138-142 t/s there with MTP, this fork wrote 87 without.
The plan gave the draft context 1276 MiB next to its block of 566. What are they for?

## 2. Where the memory was

MTP at 256K, the second card, at load (`mem.py`): 1218 MiB.

| Part | MiB | Grows with the context |
| --- | ---: | --- |
| the MTP block | 566 | no |
| KV and indexer cache of the draft | 324 | yes, 603 at 475K |
| its prompt and decode buffers | 285 | yes |
| hidden states handed over | 40 | no |

But the draft of Qwen4 never reads a whole prompt. It gets the last 256 to 1279 tokens of each prompt and what is written. The whole session of section 4b, 28 requests, did not fill
32,768 cells, and there were 486,400.

## 3. What changed

1. **The draft context holds 32,768 tokens** (`LLAMA_MTP_CTX`, `0` = as large as the target). Only for Qwen4 on ROCm with one slot. Qwen3.8 keeps the old size, because its draft also
   reads blocks from the middle of a prompt.
2. **When it is full, its older half goes** (`llama_context_seq_make_room`). The kept cells move to the front through host memory, because the attention wants the cells of a sequence
   in one run. 2,048 cells took 4 ms.
3. **Three switches of the HIP runtime** in `serve.ps1` for every ROCm plan (`$env:LLAMA_HIP_SMALL = '0'`: off). What HIP takes on an empty card (`hipmem.py`):

   | Step | Default | With the switches |
   | --- | ---: | ---: |
   | the first allocation, 1 MiB | 183 | 58 (`GPU_MAX_SUBALLOC_SIZE=0`) |
   | each further hardware queue, up to four | 42 | 33 (`GPU_STAGING_BUFFER_SIZE=1`) |
   | each further stream | 13 | 4 |
   | 300 MiB after they were freed | 300 | 0 (`GPU_RESOURCE_CACHE_SIZE=0`) |

   Each row names one switch, measured alone. Together they left 140-144 MiB more on each card at 475K, at the same speed.
4. **The planner** counts 250 MiB for the draft context, tries MTP with the output matrix on both cards, and gives the indexer cache to the attention layers only.

## 4. Results

### 4a. Memory of MTP on the second card, MiB

| Context | | At load | Peak after three requests |
| --- | --- | ---: | ---: |
| 256K | before | +1218 | +1304 |
| | **now** | **+729** | **+828** |
| 475K | **now** | +719 | +862 |

At 475K the plan before counted 1842. The rows are without the switches of the runtime.

### 4b. The agent session at 475K

`lab agent agent-q4-mtp-rocm --size max`, the same questions, one run each, with a desktop of 429 MiB on the second card:

| | First read | First word: median / worst | Writing: short / long | A file back | Work |
| --- | ---: | ---: | ---: | ---: | ---: |
| without MTP (R206, the same day) | 5296 t/s | 0.41 / 5.07 s | 87 / 87 | 396 | 64 s |
| **with MTP** | 5392 t/s | 0.48 / 4.84 s | **151 / 142** | **458** | **48 s** |

All tool calls and recalls right, all limits of the bench kept. Peaks 15,453 and 15,471 MiB, shared memory grew by 444 MiB (limit 512). Run: `20261228T103426Z-max-r207`.

At 256K with MTP the speed is as before (6132 / 164, work 40 s), but nothing moves out of VRAM any more: 0 MiB instead of 624, with peaks of 13,861 and 14,741.

### 4c. A small window costs few drafts

6,000 tokens of a novel at 128K of context, accepted drafts:

| Draft context | Accepted | t/s |
| --- | ---: | ---: |
| as large as the target | 2890 of 6276, 46.0% | 176.2 |
| 4,096, so it sees 2,048-4,096 tokens | 2850 of 6359, 44.8% | 173.7 |

With 32,768 the drafts of three requests are the same to the last one (272 / 163, 331 / 133, 211 / 149), since nothing had to go.

### 4d. Other plans, L3 (64K prompt), one run, answers right

| Plan | 2026-12-27 | Now |
| --- | ---: | ---: |
| Qwen4 Q4, 2 cards, MTP | 7632 / 190 | 8384 / 189 |
| the same with both changes off, the same hour | | 8370 / 191 |
| Qwen4 Q6, 2 cards | 7576 / 114 | 7570 / 107 |
| Qwen4 Q4, 1 card | 5254 / 92 | 5304 / 93 |
| Qwen4 Q4, 1 card, MTP | 5071 / 111 | 5164 / 113 |
| Qwen3.8, 2 cards, MTP | 2119 / 96 | 2117 / 95 |
| NemoChonk, 2 cards, MTP | 2348 / 68 | 2346 / 69 |
| Muse Glimmer | 1968 / 44 | 1961 / 43 |

- The faster reading in the first row does not come from this change: with it off the lane is as fast.
- Q6 writes 6% slower here, in a second pair of runs, too (114 and 107 t/s). Its plan has room for ngram drafts now, which it had turned off before. The answer of 256 tokens took 156 ms
  longer and contains one draft of 63 tokens, all of them wrong; how much of the 156 ms is that draft was not measured apart. Where a text repeats itself, as in edits, such drafts pay:
  Qwen4 Q4 writes a file back at 400-550 t/s. `serve.ps1 q6 -NoNgram` turns them off.

## 5. Checks

| Check | Result |
| --- | --- |
| `lab ext repeat`, Qwen4 with MTP, also with a draft context of 4,096 | 0 of 72 differ, twice |
| the same, NemoChonk with MTP | 0 differ |
| long answers with a chat of another subject between them, draft context 4,096, `LLAMA_STATE_PARK_VERIFY=1` | 5 times the older half went, parked states keep their bytes |
| `lab gate rocm` | 12 of 12, the stored answers of both models unchanged; Qwen4 KLD 0.0218 / 0.0172, Qwen3.8 0.0005 / 0.0004 |
| CPU and Vulkan | build; the default there is unchanged |

## 6. What did not work

- **Cells in a ring** instead of moving them: the attention of the draft takes one run of cells, and another mask would need larger buffers.
- Switches of the runtime without an effect on memory: `HIP_INITIAL_DM_SIZE`, `GPU_WAVES_PER_SIMD`, `GPU_MAX_COMMAND_BUFFERS`, `DEBUG_HIP_DYNAMIC_QUEUES`, `PAL_PREPINNED_MEMORY_SIZE`,
  `GPU_USE_DEVICE_QUEUE`, `DEBUG_CLR_LIMIT_BLIT_WG`. `HIP_FORCE_DEV_KERNARG=0` saves 13 MiB per stream, but puts the arguments of kernels into host memory; not tried further.
- **The crash of `llama-bench` on Muse** ([R206](R206_tests_again.md), section 6) with 16 hardware queues instead of 4 (`GPU_MAX_HW_QUEUES=16`): it came in the third test already. So more queues
  make it worse.

## 7. Next

- **Qwen4 on one card, prompts of 2-4K tokens and writing.** 2,048 tokens take 0.92 s and 8,192 take 1.28 s ([R196](R196_one_card_long_prompts.md)): the time goes into experts over PCIe, whatever
  the length. NemoChonk computes the rare ones on the CPU meanwhile ([R195](R195_nemochonk_short_prompts.md)). The same for Qwen4 would help both prompts and writing.
- **Three quarters of the pooled keys in the indexer cache are never used**: a row per token holds a raw key and a pooled one, but there is one pooled key for four tokens. By calculation
  236 MiB per card at 475K, 48 at 98K. It needs places of their own for the pooled keys, also in saved and parked states.
