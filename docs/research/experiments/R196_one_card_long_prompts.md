# R196: long prompts of Qwen4 on one card (2026-12-26)

## Status

| | |
| --- | --- |
| State | done for Qwen4 on ROCm (RDNA4), on by default |
| Best result | Q4 on one card in the x8 slot: a prompt of 8192 tokens in **1.28-1.32 s instead of 2.02** (4051 -> 6240 t/s), 16384 tokens in 2.88 s instead of 4.30. Q6: 8192 tokens in 1.60 s instead of 2.27 |
| L3 | Q4 on one card **5095 / 80** t/s instead of 3672 / 78, on two cards **6981 / 99** instead of 5524 / 100 |
| Quality | closer to the f32 reference than before: KLD 0.0144 instead of 0.0212 |
| Price | one more ring slot (136 MiB for Q4) taken from the cached experts while a long prompt is read |
| Not used | NemoChonk keeps the old way of streaming experts, see 6. It has the new one since [R248](R248_nemochonk_early_transfer.md) |

Harness: `build_logs/r196-one-card/` (git-ignored): `moe_test`, `hc_test`, `dense_test` (kernels against f64 on the CPU, and their time), `layer.py` and `graphs.py`
(traces by node), `kldf.ps1`; the sweep of R194 with a stress mode.

## 1. Hypothesis

[R194](R194_one_card_prompts.md) read 8192 tokens in 2.02 s. Of that, 0.92 s are the experts of 29 layers over PCIe, which run beside the GPU work. The card was busy for
nearly all of the time, so the kernels were the limit: the general ones turn activations into 8 bits and write every step of a layer into VRAM. Kernels that
do a whole group of steps with 16-bit activations should be faster and more exact.

## 2. What changed

1. **Kernels for whole groups of a prompt batch**, all with the f16 matrix units of RDNA4 (`prompt-mma.cuh`):

   | Group | File | ms per 8192 tokens and layer | Error (rms) |
   | --- | --- | ---: | ---: |
   | experts: three matrices and the weighted sum | `moe-prompt.cu` | 6.20 -> 4.83 | 1e-3, 8 bits: 1.5e-2 |
   | hyper-connections: eight steps in three launches | `hc-prompt.cu` | 5.16 -> 2.22 | 2.7e-4, 8 bits: 5.6e-3 |
   | shared expert with its gate and the sum: two launches | `dense-prompt.cu` | 1.96 -> 0.66 | 3.5e-4 |
   | gated output of linear attention: norm, gate, matrix | `dense-prompt.cu` | 4.5 -> 2.3 | 3e-4 |
   | norms of q and k | `dense-prompt.cu` | 1.18 -> 0.58 | exact to f32 |

2. **Experts that are already cached stay out of the transfer.** A batch that needs every expert used to copy all of them over PCIe, although the caches
   held a fifth. Now the states of the caches are read once when the graph begins, only the missing experts are copied, and the rest comes from VRAM: 13.2 -> 11.2 GB
   per batch.
3. **The transfer starts with the graph**, not when its first expert layer is reached, and the ring has 4 slots above 4096 tokens instead of 3.
4. **Batches of 1024 to 4096 tokens choose their way by measurement.** Until now they waited for the routing of each layer and copied only what it asked for. That pays
   only while the routing leaves enough out. The share is counted, and from four fifths on such batches stream ahead like larger ones: 4096 tokens in 1.00 s instead of 1.30.
5. **Less time with the GPU idle:** the embeddings of a prompt are read by all CPU threads (31 -> 8 ms per 8192 tokens), and the pages of the per-layer
   embeddings are requested beside the other work (26 ms).
6. **A bug of the expert caches fixed.** The loader that fills the caches of NemoChonk in the background was stopped only when the graph began. By then the
   memory of the caches had already become the compute buffer of the prompt. In 3 of 22 turns experts were still written there. Now it stops before the memory changes hands.

Switches: `GGML_CUDA_MOE_PROMPT=0`, `GGML_CUDA_HC_PROMPT=0`, `GGML_CUDA_DENSE_PROMPT=0`, `GGML_CUDA_EXPERT_RESIDENT=0`.

## 3. Conditions

`build-rocm102`, one RX 9070 XT at stock (ROCm1, PCIe 4.0 x8), Ryzen 7 5800X3D, 64 GB RAM, Windows 11. `serve` plan at 98K: KV f8_e4m3 in RAM, 29 (Q4) or 34 (Q6)
of 40 expert layers in RAM, batches of 8192. "Before" is commit `1de7d01a8` with the same prompts.

## 4. Results

### 4a. Time to read a new prompt, step by step (Q4, x8, median, ms)

| Step | 2048 | 4096 | 8192 | 16384 |
| --- | ---: | ---: | ---: | ---: |
| before | 1164 | 1351 | 2022 | 4299 |
| experts | 1132 | 1266 | 1767 | 3775 |
| hyper-connections | 1117 | 1230 | 1619 | 3487 |
| CPU part | 1099 | 1204 | 1554 | 3376 |
| deeper ring | 1098 | 1204 | 1464 | 3141 |
| shared expert, gated output, norms | 1093 | - | 1396 | 2926 |
| early start, cached experts left out | **904-938** | **997** | **1280-1313** | **2876** |

The first long prompt after a start takes about 0.15 s longer. After it the card waits for PCIe only at the first layer.

### 4b. Q6 on one card (x8), ms

| Tokens | before | after |
| ---: | ---: | ---: |
| 2048 | 1582 | 1338 |
| 4096 | 2116 | **1398** |
| 8192 | 2267 | **1602** |
| 16384 | 4769 | **3448** |

"Before" here is the same build with the switches of section 2 off.

### 4c. L3 (64K prompt, one run), reading / writing in t/s

| Plan | before (same day) | after |
| --- | ---: | ---: |
| Q4, one card, x8 slot | 3672 / 78 | **5095 / 80** |
| Q4, one card, x4 slot | 2864 / 63 | **3762 / 65** |
| Q6, one card, x8 slot | 3219 / 65 | **4351 / 64** |
| Q4, two cards | 5524 / 100 | **6981 / 99** |
| Q4, two cards, MTP | 5334 / 128 | **6858 / 128** |
| Qwen3.8 Q4, two cards | 1939 / 57 | 1945 / 56 |
| NemoChonk, two cards, MTP, 128K | 2473 / 67 | 2468 / 67 |

NemoChonk ran L1 before L3, as in the run it is compared with. With L3 alone it read 2354 t/s: the first long prompt after a start still reads experts from the model file.

## 5. Checks

| Check | Result |
| --- | --- |
| KLD against an all-f32 run, 8 x 1K tokens | **0.0144** (top token equal 94.8%); without the dense kernels 0.0153, all switches off 0.0212 |
| Gate, KLD against upstream | prompt 0.0225 (0.0198 before, limit 0.025), decode 0.0144 as before; Qwen3.8 0.00048 (0.00047) |
| Gate, other checks | pass; the golden hashes are new. With the three kernel switches off the old ones match 8 of 8 |
| Streaming (points 2-4) on against off | same logprobs, bit for bit |
| The same four prompts again and again, Q4 on one card | 0 of 80 answers differ |
| Facts from the L3 prompt, Q4 on one card and on two | 4 of 4 answers right; the second runs read 5053 and 6984 t/s |

The KLD against upstream rose although the one against f32 fell. Upstream sums in f16 there and has an error of its own ([D170](D170_qwen4_vulkan_precision.md) found the same), so the f32 run
is the better judge.

## 6. What did not work, and what is open

- **NemoChonk and the early transfer: open.** With points 2 and 3 on, 8 of about 280 long prompts on two cards gave other logprobs (0.2 in the one looked at), with them off 0 of 60. The background
  loader (point 6) was a suspect, but after its fix 1 of 44 still differed. So NemoChonk streams as before R196 and gives up 7% at 8192 tokens
  (5.13 -> 4.77 s). These numbers do not prove that the old way is free of it. [R195](R195_nemochonk_short_prompts.md) saw one such answer in about 400.
- **Waiting less by placing the VRAM layers between the others.** Reading gained 5%, writing lost 10%. The late layers are the ones worth keeping in VRAM.
- **Rows of activations side by side in shared memory.** 16 lanes met in the same bank, and a kernel took four times its time. Tiles of 16 x 16 fixed it.
- **A fixed limit of 1536 tokens for point 4.** Right for Qwen4, but NemoChonk took 3.7 s instead of 2.4 for 4096 tokens.

## 7. Next

- The q8_0 decoder reaches 76 TFLOPS where q4_K reaches 111. The big input matrix of linear attention still uses the general path. Done in [R197](R197_dense_prompt_kernels.md).
- On one card, transfer and GPU work of the streamed layers now take about the same time. Faster kernels help only together with less transfer.
- Find the cause of the odd NemoChonk answers.
