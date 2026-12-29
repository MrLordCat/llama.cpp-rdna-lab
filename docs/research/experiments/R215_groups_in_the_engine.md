# R215: groups of KV cells in the engine (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | step 2 of [R214](R214_drafts_by_groups.md) works in the engine, off by default. 2026-12-29: gate rocm 12/12 (493 s), the CPU and Vulkan builds pass |
| Best result | a pass on groups behind 205K tokens takes 48.5 ms for 4 tokens and 31.9 for one, nearly the same as behind 102K (46.6 and 31.5). The choices are those of the emulator |
| Open question | the speed with MTP and with the checks by the full KV, which is what a user sees. Nothing here makes the server faster yet |
| Next step | R216: step 3, the drafts in the server (section 5) |

## 1. What is in the engine

Off unless `llama_set_kv_groups(ctx, true)` is called; nothing calls it but the lab programs. Then batches of up to 4 tokens take the attention of the dense layers from groups, if the KV is in RAM (f8), on one ROCm device.

- `ggml/src/ggml-cuda/kv-groups.h`: the parts, the shape (Qwen3.8 only), the mailbox.
- `kv-groups-cpu.cpp`: k-means per block of 4,096 cells, a copy of the cells sorted by group, the exact cells of open groups, threads.
- `kv-groups.cu`, `.cuh`: twelve small kernels per layer. They replay in a captured graph.
- `runtime/runtime_kv_groups.inc`: VRAM, `ggml_backend_kv_groups_begin`, the hook in front of flash attention.
- `src/`: `llama_kv_park` notes the first row written since the last call, so that groups of overwritten cells are made again.

Two decisions differ from the plan in R214:

- **The processor makes the groups, not the card.** It is the code of the emulator, so both have the same groups. 0.35 s per block with 7 threads.
- **The cells are kept a second time in RAM, sorted by group** (8 GiB at 262K). Read out of the KV itself they are scattered, and 4 tokens cost the processor 17.0 ms instead of 10.4. Prefetching did not help.

## 2. Against the emulator

Groups of 8, threshold 0.0002, 4 tokens per pass, answers of 256 tokens. "Wrong": another first choice than the full KV.

| Depth, questions | Wrong, engine | Wrong, emulator | KLD, engine | KLD, emulator | Same first choice as the emulator |
| --- | ---: | ---: | ---: | ---: | ---: |
| 102K, four | 12 of 1,024 | 12 of 1,024 | 0.00199 | 0.00206 | 1,023 of 1,024 (first version of the kernels) |
| 205K, two hard ones | 10 of 512 | 12 of 512 | 0.00466 | 0.00460 | 506 of 512 |

At 8K the output of each layer differs from the emulator by 0.04-0.13%. The emulator's seeds changed for this comparison, hence 12 where R214 has 15 and 9.

**A trap:** the first comparison agreed perfectly because the groups were not on. `is_pos_2d()` is always true for Qwen3.8 (M-RoPE), and the engine quietly took the full KV; 249 ms per pass at 102K gave it away. `kvlab` now stops when a pass did not run on groups.

## 3. Atomics

The first version took 28.5 ms per pass of 4 tokens on the card for 62 blocks (254K cells), the prototype of R214 12.4. The arithmetic was not the reason: float atomics of all groups of lanes into the same few addresses were. Time followed the number of groups of
lanes, not the work. Now each writes a row of its own, and a small kernel adds the rows.

| ms per pass, 16 layers, 62 blocks (`kvg_bench`) | 4 tokens | 1 token |
| --- | ---: | ---: |
| first version | 28.5 | 10.3 |
| **no float atomics** | **about 6** | **about 2** |

Reading many words at once made it worse: the compiler did not unroll the loop, and the words went through private memory. Four at a time is right.

The processor is now the longer half: 9-14 ms per pass of 4 tokens at 205K.

## 4. Speed in the engine

`ppdepth`, real text, median, without MTP, one run each. The first pass is left out: it makes the groups.

| Depth | 4 tokens, first version | 4 tokens | 1 token | Making the groups |
| --- | ---: | ---: | ---: | ---: |
| 102K | 51.8 ms | 46.6 ms | 31.5 ms | 8.3 s |
| 205K | 56.8 ms | 48.5 ms | 31.9 ms | 17.0 s |

R214 counted 47.2 ms for this part at 262K. 262K itself has not been run.

## 5. To resume

1. Step 3 of R214: drafts on groups with MTP and a check by the full KV in turns, in the server. The means and the newest cells have to share the VRAM of the KV stage that only a check needs.
2. Make the groups in the background while the prompt is read. Now the first draft waits 17 s at 205K.
3. Only then a number for 262K against the goal of 20 t/s.

Harness (git-ignored, `build_logs/r211-dense-kv/`): `kvlab.cpp` (methods `engine` and `compare`), `ppdepth.cpp` (`GROUPS=1 TEXT=1`), `kvg_bench.hip`; output in `r215-*.txt`.
Environment of a run: `HIP_VISIBLE_DEVICES=1 LLAMA_VK_KV_HOST_LAYERS=16 LLAMA_VK_KV_HOST_DIRECT=1 STEP=4`.
