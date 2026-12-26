# R195: short prompts of NemoChonk (2026-12-26)

## Status

| | |
| --- | --- |
| State | done for NemoChonk on ROCm, on by default (needs AVX2 and FMA, as R185) |
| Best result | with MTP at 128K a prompt of 1000 tokens is read in **0.88 s instead of 2.95**, 250 tokens in 0.47 s instead of 1.81. After prompts of 500-4000 tokens the answer is written 16-31% faster |
| Long prompts | L3 as before: 2468 t/s, with MTP 2473. Writing 60 -> 63, with MTP 64 -> 67 |
| Quality | KLD against upstream 0.00144, the old path 0.00161 |
| Price | about 30 MiB of pinned RAM per card and context (calculated). The first 8K prompt after a start takes 0.2 s longer, the short one before it 0.9 s less |
| No gain | prompts of 12-20 tokens; other models |

Harness: `build_logs/r195-nemo-short/` (git-ignored): `sweep.py` (prompts of chosen lengths, exact logprobs, stress), `model.py` (cost model on recorded
routing), `cpubench.cpp`, `tile_test.cpp` (card against CPU, bit for bit), `link_test*.cpp` (PCIe).

## 1. Hypothesis

[R194](R194_one_card_prompts.md) left this open: a NemoChonk prompt of 128 to 4096 tokens took 1.2 to 4.4 s, most of it the transfer of experts. 23 of the 28 expert
layers have their experts outside VRAM. A prompt of some hundred tokens needs most of the 512 experts of a layer, but most of these serve
only a few tokens. An expert costs 0.26 ms on the x8 link and 0.52 on x4, and on the CPU 0.08 ms for up to 3 tokens. So the CPU should compute the rare ones
while the link brings the frequent ones. Estimate for 1024 tokens: 1.3 s.

## 2. What changed

1. **Link and CPU share the missing experts of a layer.** They are sorted by their tokens. The link takes groups from the frequent end into the expert cache, 8 CPU
   threads take from the rare end, until nothing is left. Meanwhile the card computes the experts it has. All three give the same bits
   (rules of [R185](R185_experts_on_the_cpu.md)), so who took which expert changes the time and not the result.
2. **CPU code for prompts**: 8 rows at once with interleaved blocks. 17 us per token and expert with 8 threads, 40 before.
3. **Kernels for prompts**: 8 tokens that use the same expert share one load of its weights.
4. **Copies in groups of 4 experts, by a kernel.** Single copies left the link idle while the CPU was busy: 0.91 ms per expert on x4 and 0.69 on x8.
   With groups 0.50 and 0.25.
5. **The expert cache stays during a short prompt.** Before, every prompt took the space of a full batch out of the cache. Now the cache loses only the
   rows under the tensors that this prompt really uses, and the buffers of the last long prompt go back when the answer starts. That is why
   writing after a short prompt is faster too.
6. **NemoChonk prompts leave the decode path at 16 tokens** instead of 256 (`LLAMA_EXPERT_ARENA_SMALL_BATCH`). That path worked in slices of 14.

`GGML_CUDA_EXPERT_CPU_PROMPT=0` turns the new path off, `2` sends everything over the link (diagnostics).

## 3. Conditions

`build-rocm102`, two RX 9070 XT at stock (ROCm0 in PCIe 4.0 x4, ROCm1 in x8), Ryzen 7 5800X3D, 64 GB RAM, Windows 11. UD-Q4_K_XL, `serve` plan with MTP at 128K,
KV f8_e4m3. "Before" is commit `1c665b475`, built and measured on the same day with the same prompts in the same order.

## 4. Results

### 4a. Time to read a new prompt, median of three

| Tokens | before, ms | after, ms | | writing after it, t/s: before -> after |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 220 | 253 | - | 56 -> 55 |
| 20 | 349 | 351 | - | 59 -> 59 |
| 32 | 324 | 209 | 1.6x | 89 -> 69 |
| 60 | 536 | **227** | 2.4x | 77 -> 76 |
| 120 | 1087 | **387** | 2.8x | 67 -> 75 |
| 250 | 1814 | **473** | 3.8x | 73 -> 79 |
| 500 | 2491 | **618** | 4.0x | 57 -> 72 |
| 1000 | 2952 | **884** | 3.3x | 57 -> 74 |
| 2000 | 3480 | **1365** | 2.5x | 65 -> 75 |
| 4000 | 4312 | **2322** | 1.9x | 54 -> 66 |

The writing column is noisy: 48 tokens per answer, and drafts depend on the text. Single runs of the short rows spread by up to a third.

### 4b. Longer prompts (`lab lane`, one run, same texts as before)

| Plan | L1, 6.6K tokens | L3, 53K tokens |
| --- | ---: | ---: |
| 256K, before (2026-12-25) | 1453 / 54.6 | 2476 / 59.8 |
| 256K, after | 1314 / 61.0 | 2468 / **63.3** |
| 128K with MTP, before | 1415 / 58.6 | 2480 / 63.7 |
| 128K with MTP, after | 1350 / 64.1 | 2473 / **67.1** |

L1 is the second request after a start, so it still reads experts from the model file for the first time. In a direct comparison on the same day the new
path read L1 at 1314 t/s and the old one at 1374 (0.2 s). The warm-up request before it took 2.35 s instead of 3.27.

### 4c. Other models, one run

| Plan | before | after |
| --- | ---: | ---: |
| Qwen4 Q4, one card, x8, L3 | 3672 / 78 | 3613 / 79 |
| Qwen4 Q4, two cards, MTP, L3 | 5334 / 128 | 5390 / 128 |

Same texts. Prompts of 24-512 tokens on one card: within 4% of the build before.

## 5. Checks

| Check | Result |
| --- | --- |
| Card against CPU, all prompt kernels (`tile_test`) | 0 of 41.6 million values differ |
| Decode kernels of R185 (`lmoe_test`) | 0 of 5.1 million differ |
| Everything over the link against the normal split, four prompts | same logprobs |
| The same prompts again and again between others | 0 of 120 differ on the final build, 0 of about 278 in a run that hit its time limit |
| `GGML_CUDA_EXPERT_CACHE_CHECK=1` | 3.1 million cache slots, 0 bad |
| KLD against upstream, 2 x 8K tokens, batches of 512 | 0.00144 +- 0.00004; old path 0.00161 +- 0.00007 |

That KLD run read its text at 1783 t/s instead of 640: ordinary prose uses 210-330 experts per layer, fewer than the mix of the sweep.

Short prompts give slightly other logprobs than before, because they used other kernels before. In one early comparison run 1 of 4 prompts differed once (0.07); it did
not come back in about 400 repeats. This machine has known RAM errors ([R183](R183_side_requests.md)), but the cause was not found.

## 6. What did not work

- **More threads.** 12 and 16 were slower than 8 (300 tokens: 926, 949 and 1369 ms). The RAM limits those layers: an expert from the model file passes it three times.
- **Uploading the state of the cache with a copy.** 4 of 80 repeated prompts got other logprobs. A captured graph launched right behind it seems to have read
  the old state. A kernel that writes the state from pinned memory fixed it.
- **One staging buffer for the main and the MTP context of a card.** The second could overwrite it while copies of the first still ran.
- **Prompts of 12-20 tokens.** They stay on the decode path or gain nothing from the new one.

## 7. Next

- About 170 ms per request lie outside the graphs: the checkpoint of the chat (54 MiB), the last 4 tokens in a batch of their own, the change of schedulers.
  For prompts under 300 tokens that is a third or more of the time.
- Keep experts by long-term popularity instead of by last use.
- At 8K tokens after shorter prompts pinned RAM grows by a little over 1 GiB, before and after this change. The limit of the sweep counts that as
  spilled VRAM and stops.
