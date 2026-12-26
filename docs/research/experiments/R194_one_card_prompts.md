# R194: faster prompts for Qwen4 on one card (2026-12-26)

## Status

| | |
| --- | --- |
| State | done for Qwen4 on ROCm, on by default in `serve.ps1`; the gap to Strata is smaller, not closed |
| Best result | 64K prompt on one card: Q4 2683 -> **3672 t/s**, Q6 2196 -> **3219** in the x8 slot; 1758 -> **2864** and 1213 -> **2239** in the x4 slot. Writing as before |
| Two cards | Q4 5158 -> 5524 t/s, with MTP 4997 -> 5334 |
| Price | none measured: same peak VRAM, same bits |
| No gain | Qwen3.8 and NemoChonk from the merged convolution, so their graphs stay as they were |
| Open | Strata publishes 5838 t/s for a 16K prompt on one card; NemoChonk with prompts under 4K tokens |

Harness: `build_logs/r194-short-prompts/` (git-ignored): `sweep.py` (prompts of chosen lengths, logprobs), `cmp.py` (compares them), `ops.py` (time per operation).

## 1. Hypothesis

[R193](R193_external_tests.md) showed two places where others are ahead: Qwen4 on one card (Strata, 16K: 5838 / 88, ours 2840 / 82) and NemoChonk with
short prompts. Both keep experts outside VRAM, so the first guess was PCIe. Strata's source suggested a prompt batch of 8192 tokens and
fewer, larger kernels. Its numbers come from Linux with MTP, and the width of its PCIe slot is not published, so they are a direction, not
an equal comparison.

## 2. What changed

1. **A prompt batch of 8192** in the one-card plan with an expert arena (4096 before). A batch costs one pass of the experts in RAM over PCIe, whatever its size.
   The larger compute buffer comes out of the arena.
2. **Small prompts leave the decode path at 32 tokens** instead of 256. That path fetched the experts again for every slice. Since R179 a
   prompt graph copies only the experts it needs, once. NemoChonk stays at 256, because there the CPU computes the missing experts.
   `LLAMA_EXPERT_ARENA_SMALL_BATCH` still sets it.
3. **`CONV_PROMPT`**: the convolution of a linear-attention layer reads the rows of the batch directly. Before, the whole batch was first copied
   into a transposed window: 5.7 ms per layer at 8192 tokens.
4. **`MOE_PROMPT_SUM`**: weighting and summing the experts' outputs in one pass over the data instead of three.

Both merges keep the bits. The compiler had reordered the sum of the old convolution kernel, so its real order was read from the machine
code and is now fixed in the new one.

## 3. Conditions

`build-rocm102`, two RX 9070 XT at stock: ROCm0 in a PCIe 4.0 x4 slot, ROCm1 in x8. Windows 11, 64 GB RAM. `serve` plans, 98K context, KV
f8_e4m3. One run per row, every answer correct.

## 4. Results

### 4a. 64K prompt (`lab lane ... --levels 3`), reading / writing

| Plan | before | after |
| --- | ---: | ---: |
| Q4, one card, x8 | 2683 / 80 | **3672 / 78** |
| Q6, one card, x8 | 2196 / 64 | **3219 / 65** |
| Q4, one card, x4 | 1758 / 63 | **2864 / 63** |
| Q6, one card, x4 | 1213 / 46 | **2239 / 48** |
| Q4, two cards | 5158 / 100 | **5524 / 100** |
| Q4, two cards, MTP | 4997 / 136 | **5334** / 128 |

- "Before" is the table of 2026-12-25, and 2026-12-23 for the x4 rows. Those two therefore also hold what changed between the dates.
- MTP writes at 128 because fewer drafts were accepted (147 of 276 against 154 of 261).
- The larger batch alone gave 2746 -> 3283 (Q4, x8) and 2195 -> 2981 (Q6, x8). With 131K of context Q4 read 3302.

### 4b. The merges alone, Q4 on one card, x8

| Prompt | both off | both on |
| --- | ---: | ---: |
| 4096 tokens | 2995 t/s | 3086 |
| 8192 tokens | 3693 t/s | **4102** |

Logprobs of the top 5 tokens are equal in all 72 positions of three prompts.

### 4c. Short prompts, one card, time to read

| Prompt | Q4, x8: before -> after | Q6, x4: before -> after |
| --- | ---: | ---: |
| 128 tokens | 744 -> 390 ms | 2091 -> 1029 ms |
| 256 tokens | 1306 -> 472 ms | 3895 -> 1280 ms |

The Q4 column was measured before the batch grew to 8192. With it the larger compute buffer leaves the expert cache less room, and the final build takes
430 and 548 ms (measured in [R195](R195_nemochonk_short_prompts.md)).

### 4d. Where the time goes now

At 8192 tokens the card in the x8 slot is busy for 95% of the time, so PCIe no longer limits it. The matrices of the experts take the largest part (about 590 of
2090 ms). The rest is spread over many operations: linear attention 157 ms, full attention 130, norms 141, the hyper-connections 89 and more.

### 4e. Q6 on two cards next to an idle program

`hold.cpp` keeps VRAM on ROCm0 as an idle desktop program does. 64K prompt, one run each with three prompts of that length, answers correct:

| Other programs on ROCm0 | Plan | Reading / writing | Slowest of the three prompts |
| --- | --- | ---: | ---: |
| 35 MiB | all experts in VRAM | 4721 / 96 | 4711 |
| 124 MiB | the same, forced | 4690 / 96 | 4690 |
| 134 MiB | the old rule: two expert layers in RAM | 3876 / 86 | 2317 |

Shared memory grew by the same 683 MiB on ROCm0 in the first two rows, so nothing was moved out of the card. On ROCm `serve.ps1` now subtracts 64 to 127 MiB of other
programs from the limit of the first card instead of treating it as a desktop card. The last card, Vulkan, and a program that draws all the time were
not tested; the first two keep the old rule.

Why a card holds desktop memory at all when only Remote Desktop is used: the session itself renders on the CPU (`bEnumerateHWBeforeSW=0`, the first DXGI
adapter is the Basic Render Driver). Explorer, the Start menu, the shell and the session's `dwm` still load AMD's driver and hold 114 MiB on ROCm1, with no measured GPU
load. No plan here is limited by it.

## 5. NemoChonk with short prompts

| Tokens | 128 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time, s | 1.17 | 2.39 | 2.93 | 3.45 | 4.42 |

Measured with the MTP plan at 128K (an earlier version of this note said "without MTP"). The time hardly depends on the length: it is the transfer of the experts over one link, then the other. An expert takes 0.26 ms over x8 and 0.52 ms over x4. On the CPU
it takes 0.083 ms for up to 3 tokens and 25-36 us for each further token. So experts that few tokens need would be cheaper on the CPU.
Estimate, not measured: 1024 tokens in about 1.3 s instead of 2.9. Done in [R195](R195_nemochonk_short_prompts.md): 0.9 s.

## 6. What did not work

- **`CONV_PROMPT` for Qwen3.8 and NemoChonk.** Their memory plan lets the output overlap the input, so the merge refuses. A detour through a spare buffer
  made it run with the same bits, but not faster: 1954 -> 1949 and 2487 -> 2501 t/s at L3. Removed.
- **Q6 on two cards read 3853 / 86 instead of 4663 / 98** on the day of these tests, and 3873 / 85 in a repeat. A process of AMD Software (`AMDRSSrcExt`)
  held 78 MiB on ROCm0, so other programs had 113 MiB there instead of 35. From 64 MiB on `serve.ps1` treated a card as shared and planned with 14,970 MiB instead
  of 15,721, which put two expert layers in RAM. With both merges off the same plan gave 3821 / 86. Compare the plans before comparing speeds. Fixed, see 4e.
- In that plan the second and third 64K prompt read at 2300 t/s, with and without the merges. The cause is not known.
- **Qwen3.8 on two cards is not always repeatable:** one of eight runs gave other logprobs for one of three prompts (0.10 apart), and a run with the same settings did not. The merges are
  not the cause, since the odd run had them off. Not investigated.
- NemoChonk stopped with a prompt batch of 8192 tokens in the sweep: 1249 MiB had moved out of VRAM, more than the limit of the test. Not investigated.

## 7. Next

- Merge the hyper-connection chain of Qwen4 and the norms of q and k.
- Compute rare experts of a NemoChonk prompt on the CPU while the frequent ones travel over PCIe: done in [R195](R195_nemochonk_short_prompts.md).
