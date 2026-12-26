# R197: the dense prompt kernels finished (2026-12-26)

## Status

| | |
| --- | --- |
| State | done on ROCm (RDNA4), on by default |
| Best result | Qwen3.8 on two cards reads 400-1024 tokens **17-38% faster** (1024 tokens: 430 ms instead of 549) and 8192 tokens 7% faster |
| Qwen4 | two cards: 8192 tokens in 1.00-1.01 s instead of 1.03, L3 **7193** t/s instead of 6981. One card: 1.24 s instead of 1.28, L3 as before (5100), PCIe is the limit |
| Quality | KLD of Qwen4 against f32 **0.0095 instead of 0.0144** |
| No gain | prompts up to 256 tokens, writing |

Harness: `build_logs/r196-one-card/` (git-ignored): `dense_test`, `try_dense.ps1`, `peak_test` (the matrix instruction alone), `loopcount.py` (instructions of a loop),
`sweeps.py`, `exch.py`.

## 1. Hypothesis

[R196](R196_one_card_long_prompts.md) left two things: its kernel reached 76 TFLOPS with q8_0 weights where q4_K reached 111, and the big input matrix of
linear attention (2048 x 12288, q8_0, 116 of 1180 ms per 8192 tokens) was therefore left on the old path. If q8_0 becomes as fast as the others, that matrix can move too.

The first guess was a slow decoder. It was wrong for large matrices: the same decoder reached 74 TFLOPS on 1003 rows and **40** on 12288.

## 2. What changed

| Step | qkv, f32 in | f16 in | q8_0, TFLOPS |
| --- | ---: | ---: | ---: |
| R196 | 10.27 ms | 15.92 ms | 40 |
| tokens before rows in the order of the blocks | 5.63 | 5.16 | 73 |
| 16 bytes per load, columns permuted to fit | 4.63 | 3.74 | 89 |
| rows in chunks of 4.5 MiB | 4.22 | 3.82 | 98 |
| warps of 32 rows x 128 tokens instead of 64 x 64 | 3.76 | 3.38 | 110 |
| 1 KiB less shared memory, one more block per WGP | **3.62** | **3.31** | 114 |

1. **Weights are read from the L2 cache.** Each block of 64 tokens read all weights of its rows again. With all rows in flight that were 26.7 MB, 128 times over, and nothing
   stayed in the 8 MiB of L2. Now all tokens meet 4.5 MiB of rows before the next rows come.
2. **One load of 16 bytes instead of two of 8.** A tile multiplies 16 columns, 8 per lane, so a lane read 8 bytes at a time. The order of the columns does
   not matter for the sum. With a permuted order, the same for weights and activations, a lane takes 16 neighbours at once. All types use it, the experts too (1-2% there).
3. **More tokens per decoded weight.** A warp has room for 16 tiles of sums. 2 x 8 instead of 4 x 4 halves the loads and decodings per multiplication.
4. **Plain matrices use the kernel**, not only the groups of R196. It takes the place of an older detour: from some batch size on, quantized weights were unpacked to f16
   in a scratch buffer and multiplied by hipBLAS.
5. **q8_0 moves over at 257 tokens instead of 1025.** Up to 1024 tokens it used the kernels with 8-bit activations, because hipBLAS was slower. The new kernel costs at most
   1.5% there and makes the result clearly more exact.

Prompts up to 256 tokens (q4_K, q5_K, q8_0), 192 (q6_K) and 128 (iq4_xs) keep the kernels with 8-bit activations. `GGML_CUDA_DENSE_PROMPT=0` turns everything off.

## 3. Conditions

`build-rocm102`, RX 9070 XT at stock, Ryzen 7 5800X3D, 64 GB RAM, Windows 11. The kernel table: 8192 tokens, real weights of Qwen4 Q4, series of 20 launches on one card.
The prompt tables: `serve` plans, fresh prompts, median of four. "Before" is the same build without the new route, and commit `39dfd635a` for L3.

## 4. Results

### 4a. Other types with the final kernel (8192 tokens, f32 activations)

| Matrix | R196 | now |
| --- | ---: | ---: |
| q8_0, 2048 x 8192 | 6.11 ms | **2.43** |
| q8_0, 4096 x 2048 | 1.82 | 1.44 |
| q4_K, 2048 x 8192 | 2.48 | 2.46 |
| q5_K, 2048 x 8192 | 2.58 | 2.40 |
| q6_K, 512 x 8192 | 0.83 | 0.70 |
| iq4_xs, 2048 x 8192 | 2.69 | 2.39 |

The error against f64 did not change (3e-4 for q8_0, 7e-4 for q4_K). The matrix instruction alone reaches 190 TFLOPS on this card, 146 with four other vector instructions beside each.
The kernels have two and reach 110-125, so about a quarter of the time still goes to waiting for loads and barriers.

### 4b. Time to read a new prompt, two cards, ms

| Tokens | Qwen3.8 Q4_K_M, before | after | | Qwen4 Q4, before | after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 89 | 91 | | 58 | 59 |
| 256 | 147 | 149 | | 79 | 78 |
| 400 | 270 | **224** | +21% | 96 | 96 |
| 512 | 298 | **255** | +17% | 106 | 107 |
| 700 | 432 | **312** | +38% | 131 | 130 |
| 1024 | 549 | **430** | +28% | 165 | 165 |
| 4096 | 1656 | **1548** | +7% | 519 | 513 |
| 8192 | 3349 | **3140** | +7% | 1029 | 1002-1013 |

Up to 256 tokens nothing changed; the differences there are noise.

### 4c. L3 (64K prompt, one run), reading / writing in t/s

| Plan | before | after |
| --- | ---: | ---: |
| Qwen4 Q4, two cards | 6981 / 99 | **7193** / 103 |
| Qwen4 Q4, one card, x8 slot | 5095 / 80 | 5100 / 79 |
| Qwen3.8 Q4_K_M, two cards | 1945 / 56 | **2065-2085** / 53 |
| NemoChonk, two cards, MTP, 128K | 2468 / 67 | 2451 / 64 |

Qwen3.8 writes at the same speed as before. Its new answer happens to hold nothing that ngram drafts could copy; the old one had 47 of 256 tokens from drafts. In the sweeps
both wrote 59-60 t/s. NemoChonk's drafts depend on the text in the same way (92 of 137 accepted).

## 5. Checks

| Check | Result |
| --- | --- |
| KLD of Qwen4 Q4 against an all-f32 run, 8 x 1K tokens | **0.0095** (top token equal 95.9%), R196 0.0144. With q8_0 still at 8 bits up to 1024 tokens 0.0132, with hipBLAS for q8_0 0.0090 |
| Gate, KLD against upstream | Qwen4 prompt 0.0218 (R196 0.0225, limit 0.025), decode 0.0144 as before; Qwen3.8 0.00050 (0.00048, limit 0.001), decode 0.00038 as before |
| Gate, other checks | pass; the golden hashes are new, and two runs gave the same ones. With the three kernel switches off the hashes from before R196 match 8 of 8 |
| Facts from the L1 and L3 prompts | 14 of 14 answers right (Qwen4 on one card and on two, Qwen3.8, NemoChonk) |
| Builds for CPU and Vulkan, unit tests | pass |

**Some bad minutes.** Between 18:42 and 18:49 this machine gave results that did not repeat. A second L3 run of Qwen3.8 wrote another answer than the first, and in
two series of 6 equal prompts one differed each. It happened with the new kernels and with them off. From 18:52 on 61 equal prompts agreed, the L3 run with the
kernels off gave the answer of the morning again, letter for letter, and the one with them on repeated its first answer. The commit before R197 gave 14 equal
answers of 14. The system log shows nothing. The RAM of this machine is known to flip bits, but far less often than that, so the cause is open.

NemoChonk gave one other answer in 3 equal prompts with the README lane and none in 3 with the `serve` plan. That is the open question of R196, section 6.

## 6. What did not work

- **Loading the activations of the next round ahead.** No gain (3.70 ms instead of 3.62); the registers for it cost a block per WGP.
- **The new kernel for every prompt above 32 tokens.** Qwen3.8 read 100-256 tokens 15-19% slower. Small batches do not fill a block of 128 tokens.
- **All rows or all tokens first.** Each order is bad for one shape of matrix. Chunks serve both.

## 7. Next

- Qwen3.8 still writes the results of its two big feed-forward matrices to VRAM as f32 and reads them again. The group kernel that Qwen4 uses for its shared expert would fit.
- With `--ctx-checkpoints 0 --no-warmup --cache-ram 0` (the README lane) NemoChonk reads 1024 tokens in 3.9 s, with the `serve` plan in 0.9 s. It was so before R197 too. Why is not known.
