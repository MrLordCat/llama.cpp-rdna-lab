# R240: NemoChonk, experts before the mixer and a small ring for the file layers (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | steps 1 to 3 of [R239](R239_nemochonk_where_next.md) are done and on by default |
| Best result | two cards with MTP behind 55K tokens: reads **3001 t/s instead of 2378**, writes **82 instead of 77**. One card writes **60 instead of 55** and reads as before |
| Open question | none here |
| Next step | [R241](R241_nemochonk_expert_kernel_and_16k_batches.md): the kernel of the experts and batches of 16384 tokens, 3883 t/s behind 55K |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `run.ps1` with `depth.py` (reads N tokens, writes behind them), `pieces.py`, `link.py` and `perlayer.py` (what the traces say), `ceil.py`, `ceil2.py` (temporary switches of section 4).
Fixed texts: `build_logs/r234-linear-attention-set/nemo.py`. Related: [R185](R185_experts_on_the_cpu.md), [R191](R191_two_cards_one_layer.md), [R195](R195_nemochonk_short_prompts.md).

## 1. Conditions

`serve.ps1 nemochonk`, two RX 9070 XT, both x8 Gen4, RAM at 3000, stock cards, desktop only. Temperature 0. 262144 tokens of context without MTP, 131072 with it, 475136 on one card. Every number is one run unless a second one is given.

## 2. Settings: 19 and 22 layers, a third slot

`-ts 17,24` was from the time of an x4 slot on the first card. Reading, t/s, with the engine of the day before:

| | 5K | 30K | 92K |
| --- | ---: | ---: | ---: |
| 17/24, two slots (two runs) | 1107, 1120 | 2364, 2350 | 2402, 2396 |
| 19/22 | 1117 | 2437 | 2562 |
| 17/24, three slots | 1097 | 2364 | 2436 |
| 19/22, three slots (two runs) | 1095, 1091 | 2483, 2486 | **2653, 2659** |

11% at 92K, as calculated (2362 -> 2614). Writing behind these prompts was 2% slower: a slot takes 816 MiB from the cached experts, and they come back while the answer is written.

With the ring of section 4 the same setting is still the best one. At 55K: 19/22 with three slots 3034, with two 2933, with four 3025 and a slower start of the answer; 18/23 and 20/21 with four slots 2931 and 2936.

## 3. The experts before the mixer

Router and experts of a layer read the residual from before its mixer. For batches of up to 32 tokens the graph now has them in front of it (`build_experts` in `nemochonk.cpp`), also in the MTP head. The card computes the experts that are in VRAM, goes on with the mixer,
and only the sum waits for the CPU. That sum is launched right before the first node that reads it (`ggml_cuda_lmoe_sum`), so the graph itself needs no new operation.

| t/s, three fixed tasks | behind | before | calculated |
| --- | ---: | ---: | ---: |
| two cards | 82.9 | **87.1** (+5%) | +7% |
| two cards, MTP | 111.9 | **116.8** (+4%) | +5% |
| one card | 56.9 | **62.9** (+11%) | +21% |

All texts are the same. The quantized copy of the mixer's input is now made up to 96 nodes ahead of its use (48 before), or every layer would have launched one kernel more. `LLAMA_EXPERTS_EARLY=0`: behind the mixer.

One card gained half of what was calculated. The reason was not looked for.

## 4. The ring

The file layers went through a staging buffer as large as a tensor, so each byte passed the RAM three times. Reading 55K tokens, 19/22, three slots:

| | t/s |
| --- | ---: |
| staging buffer, as before | 2606 |
| the same, but the CPU copies nothing (wrong text): the ceiling for this idea | 3295 |
| no transfer of the file layers at all (wrong text) | 3440 |
| ring of 4 x 8 MiB, kernel with 32 blocks | about as before (92K: 2569 against 2661) |
| kernel with 8 blocks | 2940, 2933 |
| **8 blocks, 4 x 4 MiB (default)** | **3018, 3034** |
| 4 x 2 MiB; 3 or 6 threads instead of 4 | 3025; 3025, 3029 |

How it works (`runtime_disk_ring.inc`): one host function per tensor fills pieces of 4 MiB, a kernel copies them to VRAM, and both count the pieces in coherent memory. `memcpy` goes past the cache for large blocks, so four standing threads copy 256 KiB at a time.

What did not work on the way:

- **Small pieces with the old scheme**, a host function and two events per piece. The copy was twice as fast (21.8 instead of 9.4 GB/s), but 0.5 ms passed between two pieces: 2515 t/s with 8 MiB and 2290 with 4 at 92K, against 2661.
- **A kernel with many reads under way.** With 32 blocks the link was full, but the graph beside it slowed down, and the first test of the ceiling gave 2694 instead of 3295. It looked as if the RAM did not matter. 8 blocks with one read per thread fill the link as well.
- **Eight reads per thread in few blocks**: 1811, 2539 and 2846 t/s with 1, 2 and 4 blocks.
- **One card.** The RAM is enough for one card, and the kernel is 7% slower on the link than a copy by the runtime: 1893 instead of 1943 t/s. So the ring is used only if two cards read experts from the file.

`GGML_CUDA_DISK_RING=0`: the staging buffer. `=N`: pieces of N MiB, on one card too.

## 5. All together

| | reads 30K, first prompt | reads 55K | writes behind 30K / 55K |
| --- | ---: | ---: | ---: |
| two cards, MTP, before | 2122 | 2378 | 78.2 / 76.8 |
| with sections 3 and 4 | 2310 | 2699 | 82.4 / 81.3 |
| and with section 2 | **2438** | **3001** | 78.9 / **82.2** |

| one card | reads 5K | reads 58K | writes behind them |
| --- | ---: | ---: | ---: |
| before | 1098 | 1943 | 54.7 / 53.0 |
| after | 1097 | 1950 | **60.4 / 58.3** |

R239 calculated 3150 to 3500 for this point. The model did not know that the copy costs the card something.

## 6. Checks

| Check | Result |
| --- | --- |
| Fixed tasks, experts before against behind the mixer: two cards, with MTP, one card | all 12 texts the same |
| `GGML_CUDA_PREFETCH_CHECK=1`: tensors that came through the ring against the file | 200 tensors, 0 bad |
| `lab ext repeat`, NemoChonk with MTP / Qwen4 Q4 with MTP | 0 of 73 / 0 of 72 differ |
| `lab gate rocm` (Qwen4 and Qwen3.8 only) | 12 of 12 |
| VRAM of NemoChonk with MTP | 15,355 / 15,248 MiB, 232 MiB spilled, as before |
| `lab lane readme-nemochonk`, L3 (records `df84d470b3894710`, `8a5935292df94c4c`) | 2911 / 74.2 t/s, with MTP 2939 / 84.2, answers right. On 2026-12-27: 2372 / 66 and 2348 / 68, writing also gained from the notes between |
| Vulkan build | compiles, not run |

Not run: agent sessions. The tables of the README hold the sessions of 2026-12-30, before this note.

## Next

1. **Cached experts out of the transfer.** For most streamed layers the link is now the longest part (130 ms, the kernels 105). R239 assumed that 25 to 30% of what it carries is in the cache already. The way exists ([R196](R196_one_card_long_prompts.md)) and is off next to experts on the CPU,
   because 8 of 280 long prompts gave other probabilities. First the run that shows the error; it takes more than 10 minutes.
2. The f16 kernel for the experts: done, [R241](R241_nemochonk_expert_kernel_and_16k_batches.md). The indexer is worth 1 to 2% below 100K tokens.
3. The router in front of the mixer for prompts of up to 8192 tokens, too.
4. The experts of a layer on the other card (R239 "apart"). Section 3 has shown that the order is right.
5. The staging buffers of two cards hold 1.6 GiB of pinned RAM and are used by short prompts only. With a ring there as well they could go.
