# R180: the expert arena for Qwen4 on one ROCm card (2026-12-23)

## Status

| | |
| --- | --- |
| State | done, 2026-12-23; on in the one-card `serve.ps1` plans of a ROCm build, without `-Mtp` |
| Best result | writing after an 8K prompt: Q4 51.7 -> 75.0 t/s, Q6 41.7 -> 55-59; prompts as fast as before |
| Also fixed | a long prompt after a short first one read 14-17% slower wherever the prompt scheduler is kept |
| Later | [R198](R198_expert_pool.md): the arena is one pool for all layers now, no layer stays in VRAM whole |
| Next step | none; `-Mtp` on one card is answered in [R181](R181_host_kv_short_context.md) |

Harness: `build_logs/nemochonk/{qarena,qseq,qprobs}.py` (git-ignored). Related:
[R177](R177_nemochonk_rocm.md) section 4e (the arena), [R173](R173_rocm_feature_parity.md), [R179](R179_expert_selection.md).

## 1. Idea

A one-card plan keeps 29-34 of 40 expert layers in RAM and caches 60 of 256 experts of each in VRAM. About 1.5 GiB next to
them (prompt compute buffer, prefetch ring) idles while the model writes. R177's arena is one block that prompts and
answers use in turn, so the same VRAM holds more cached experts and a token waits for fewer of them over PCIe.

## 2. Plan

The layers are placed as before, so prompts stream the same tensors. The rest of the card is the arena:

`arena = free - margin - dense weights - VRAM expert layers - indexer keys - 1040 MiB`

1040 is what else the process holds. It was fitted on Q6 (7000 MiB, peak 14,465) and predicted Q4 (5200 MiB) and Q6 at 131K
(7300 MiB): 14,865 and 14,854 MiB, against a WDDM budget of 15,421.

## 3. Results

ROCm0 (PCIe x4), 98K context, one run per cell; writing is 256 tokens, 128 in turns.

| Plan | Slots | 50K prompt | Writing, 8K | Writing, 50K | Turns of ~650 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4, before | 60 | 1689 | 51.7 | 49.8 | 47-52 |
| Q4, arena 5200 | 99 | 1727 | **75.0** | **67.3** | 66-77 |
| Q6, before (two runs) | 60 | 1166, 1168 | 41.7, 41.8 | 36.9, 37.7 | 37-42 |
| Q6, arena 7000 | 83 | 1171 | 55.2 | 48.5 | 47-52 |
| Q6, arena 7600 | 90 | 1174 | 59.3 | 51.6 | 50-55 |
| Q6 at 131K, arena 7300 | 87 | 1172 | 57.6 | 50.0 | 49-53 |
| Q6, 15 layers on disk, before | 60 | 1165 | 35.4 | 31.6 | 32-36 |
| Q6, 15 layers on disk, arena 7400 | 88 | 1168 | 48.3 | 42.2 | 41-46 |

README lanes with the plan as shipped (`readme-q4-1card-rocm`, `readme-q6-1card-rocm`, answers 8/8), 8K and 64K: Q4 1620 / 58
and 1758 / 63 (2026-12-20: 1693 / 52 and 1704 / 48), Q6 1176 / 45 and 1213 / 46 (1159 / 34 and 1179 / 36).

## 4. The slow long prompt

With the arena a 50K prompt first read at 1008 t/s instead of 1168, but only when a short prompt came first after the start.
The GPU time per ubatch was the same (3.3 s), the loss was between the graphs:

- A layout made for a short prompt is too small for the next ubatch of a long one, whose views grow with the context, so
  every ubatch is laid out anew. `ggml_backend_sched` waited for the device before that.
- New text needs its rows of the PLE table from the drive: 260-540 ms per 4096 tokens, 18 ms when they are in the file
  cache. Normally the host does this while the GPU works. After the wait it could not.

The same happened without the arena with `LLAMA_TG_DROP_PP_SCHED=0` (987 t/s for the first 32K prompt, 1205 for the same
text again), which the two-card ROCm plans set. R177 had removed the wait for pipeline parallelism only; now it is gone for
every ROCm scheduler (`GGML_SCHED_LAYOUT_NO_WAIT=0` brings it back). First long prompt with the arena: 986 -> 1184.

A trap for benchmarks: a repeated prompt hides this cost, because its table rows are cached.

## 5. Correctness

- Seven of the eight requests give the same tokens as before for every arena size. The eighth is a 24-token prompt: it runs on
  the decode scheduler in slices whose size follows from the slots, a different batch shape.
- One earlier run without the arena differed from all other runs, with and without it, in every request. Two more runs of
  that arm matched them. Its texts were not saved, so the cause is not known.
- With experts on disk one of five 50K answers left the reference at token 161. In a checked run 0 of 112,968 cached
  experts were wrong, and one of the streamed disk tensors had one wrong 4 KiB block. That is the RAM fault pattern
  of R177 section 4g, not proven to be the cause of that answer.
- `lab gate rocm` on the final build passed 12/12 (`20261223T164032Z`). Its plans keep all experts in VRAM, so it covers the
  scheduler change, not the arena.

## 6. MTP

On one ROCm card `-Mtp` writes slower than plain decode with these texts, before and after: Q4 at 8K 38.5 against 51.7, with
an arena of 5750 MiB 48.4 against 75.0. One turn with both took 6 s instead of 2, unexplained. [R181](R181_host_kv_short_context.md)
found part of the reason and `serve.ps1` now turns `-Mtp` off there. Vulkan's result is different (D169 section 16).

`serve.sh` has no arena: nothing here was run on Linux.
