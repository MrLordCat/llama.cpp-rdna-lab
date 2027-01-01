# R249: NemoChonk prompts, the q8_0 matrices read their input as f16 (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | one card reads **5456 t/s instead of 4998** behind 30K tokens and 5216 instead of 4898 behind 65K. Two cards gain 2-3% (6411 instead of 6250 behind 81K): they wait for the experts. Same bits |
| Open question | none. Batches of 32768 tokens on two cards are on since 2027-01-01 (section 5): 8-17% faster behind most lengths above 60K and at 20-27K, 1-4% slower at 31-47K |
| Next step | "Next", item 2 |

Harness: `build_logs/r249-q8/` (git-ignored): `q8.ps1` and `q8bench.cpp` (the kernel alone on both cards against the committed one, with a comparison of the bits), `mats.py` (a traced batch by matrix, with TFLOPS), `waits.py` (the expert step by layer), `tl.py` (when each card runs). Speed: `build_logs/r248-early/speed.py`. The build before this note: `build_logs/r249-q8/bin-r248`.
Related: [R196](R196_one_card_long_prompts.md) and [R197](R197_dense_prompt_kernels.md) (the kernel), [R246](R246_nemochonk_streams_in_one_step.md) ("Next" 2), [R247](R247_nemochonk_batch_in_parts.md) (batches in parts).

## 1. Where the time goes

The matrices in q8_0 take 1224 of 3699 ms of a batch of 16384 tokens, both cards together. They run at 92-100 TFLOPS, the widest one at 46. The matrix instruction alone reaches 190, with the instructions that decode the weights beside it about 130.

The kernel keeps a piece of the weights in the L2 cache and lets all tokens pass, then the next piece. So the activations come from the VRAM once per piece, 7 to 8 times for the matrix of 9216 rows. They were f32, and the kernel rounds them to f16 before it uses them.

The same matrices alone, ms per batch of both cards:

| | f32 input | f16 input |
| --- | ---: | ---: |
| all q8_0 matrices of a batch | 1109 | **890** |
| 3072 x 9216 (keys of the linear attention) | 274 (108 TFLOPS) | 237 (125) |
| 12288 x 3072 (dense layers) | 79 (47) | 35 (105) |
| 3072 x 72 and 3072 x 24 | 33 | 16 |

## 2. What changed

- **The kernel in front writes f16.** The step of the residual streams, the output of the delta net and the activation of the feed-forward store their result as f16 if all its readers are q8_0 matrices of this kernel. Each row begins where its f32 row would begin, so no memory is added and the rules for overlapping tensors stay the same. If one reader is something else, the tensor stays f32. A node that would read such a tensor in another way stops the program instead of computing with wrong numbers.
- **The activation is part of the matrix in front of it** (`PROMPT_SOFTCAP`): `limit*tanh(x/limit)` and the squared ReLU had a launch of their own over 256 MiB.
- **Two pieces of the weights stay in the L2 cache, never one**, up to 6.6 MiB. It matters for the matrix with 12288 columns only.

`GGML_CUDA_PROMPT_HALF=0` turns the first two off.

Traced, ms per batch of 16384 tokens, both cards together:

| part | R248 | R249 |
| --- | ---: | ---: |
| q8_0 matrices | 1224 | 1000 |
| activation | 34 | 0 |
| delta net | 323 | 288 |
| streams | 203 | 195 |
| experts, with the waiting for the link | 857 | 1021 |

The delta net did not change. Probably it gains because less is written to the memory right before it.

## 3. Speed

New tokens per second, the better of two readings, R248 and R249 one after the other.

| | 12K | 30K | 65K |
| --- | ---: | ---: | ---: |
| one card, 256K of context, R248 | 3181 | 4998 | 4898 |
| **one card, R249** | **3201** | **5456** | **5216** |

| | 5K | 12K | 30K | 50K | 81K |
| --- | ---: | ---: | ---: | ---: | ---: |
| two cards, 256K, R248 | 2801 | 3282 | 4919 | 5609 | 6250 |
| **two cards, R249** | **2899** | **3347** | **5071** | **5744** | **6411** |

**Why two cards gain so little.** About 160 of the 300 ms that the kernels save go into the expert step, which now waits longer for the link. The second card needs 22 GB of experts per batch, at 13.7 GB/s that is 1.63 s of a batch of 2.1 s, and both cards read them from the same RAM. The note of R246 called the kernels the limit from 50K tokens on. That was no longer so.

## 4. Tried and dropped

- **A layer moved from the second card to the first** (20/21 instead of 19/22), because the first one waits 200-300 ms per batch: 5646 t/s instead of 6411. The second card had less to do and was not faster, so the limit is what the RAM gives both cards together.
- **256 tokens and 16 rows per wave** instead of 128 and 32, which halves the decoding of the weights: 119 TFLOPS instead of 125.
- **Loading the next activations ahead of the barrier:** no difference with f16.
- **Other sizes of the piece in the L2 cache**, 2.6 to 6.6 MiB: no difference with f16, but for the widest matrix.

## 5. Batches of 32768 tokens on two cards, on since 2027-01-01

With batches in parts (R247) the experts cross the link half as often, and then the kernels are the limit again. In R247 this was a draw on two cards: 6034 against 6066 t/s behind 82K tokens. With the kernels of this note it is not. The user decided to turn it on; `serve.ps1 nemochonk` sets `-b 32768 -ub 32768` for one card and for two. Back: `-Extra '-b','16384','-ub','16384'`.

New tokens per second, 256K of context, the two sizes one after the other:

| tokens | 19.5K | 27K | 31K | 38K | 47K | 50K | 61K | 76K | 83K | 90K | 116K | 156K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16384 | 4124 | 3940 | 5166 | 5098 | 5685 | 5674 | 5766 | 5958 | 6211 | 6133 | 6414 | 6080 |
| **32768** | 4668 | 4324 | 5128 | 4885 | 5511 | 5832 | 6277 | 6085 | 6750 | 6608 | 7066 | 7142 |
| gain | +13% | +10% | -1% | -4% | -3% | +3% | +9% | +2% | +9% | +8% | +10% | +17% |

19.5K, 31K, 50K, 83K and 116K are the better of two readings (`speed.py`), 27K, 38K, 47K, 61K, 76K and 90K one reading each of other texts (`spread.py`), 156K one reading of the day before. Up to 16K tokens nothing changes, such a prompt is one batch either way. With MTP at 128K: 4560 behind 19.5K and 6707 behind 83K; at 475K 4255 and 6410.

- **Writing** is 1-5% slower behind such a prompt: 77.8 against 81.6 t/s behind 18.4K tokens and 79.0 against 79.6 behind 31K (300 tokens, one run). The small last batch had filled the expert caches.
- **A chat changed in the middle** is read again from up to 32K tokens before the change instead of 16K.
- **Memory.** With MTP the hidden states of 16384 more tokens lie on the card of the MTP block. It peaked at 15617 MiB, above the 15421 the driver gives, so the plan takes 192 MiB off its expert arena, as it does with one card: 15417 MiB. Without MTP 15268 (15274 before). The tightest plan, 475K with MTP, fits as well (15399 MiB); the ring of its first card has two slots, three are wanted.
- **The numbers.** Two cards give the same bits as one card with this size (19.5K to 83K tokens, the first token). Against 16384 the batches end elsewhere and the rest at the end of the prompt is another one, so the bits differ. How much that is, behind 6 texts of 27K to 90K tokens, 8 tokens each, 40 candidates:

| | mean KLD | worst | first choice |
| --- | ---: | ---: | ---: |
| 16384 against 32768 | 0.000004 | 0.000123 | 48 of 48 |
| 16384 against 12288, both without parts | 0.000216 | 0.002487 | 48 of 48 |

## 6. Checks

| Check | Result |
| --- | --- |
| The matrices alone, f32 and f16 input, 16 shapes, both cards | bitwise equal to the committed kernel (3072 x 24 with rows in f16 was checked in the server only) |
| Probabilities behind 7 texts of 300 to 50,000 tokens, 6 tokens each, 40 candidates, R248 against R249: two cards, two cards with MTP, one card | bitwise equal; on two cards and on one with `GGML_ALLOC_BY_SIZE=2` for R249 |
| `lab ext repeat readme-nemochonk-mtp` | 0 of 72 differ |
| `lab gate rocm` (Qwen3.8 and Qwen4) | 12 of 12, golden hashes unchanged |
| Batches of 32768 on two cards: `lab ext repeat readme-nemochonk-mtp` and `readme-nemochonk` | 0 of 73 differ in each |

No KLD for the kernels: the bits are the same.

## 7. Agent sessions and the README (2027-01-01)

With thinking and the recommended sampling, one run each. The day before is R247, so this is R248, the kernels of this note and the batches of section 5 together:

| | 2026-12-31 | now |
| --- | ---: | ---: |
| two cards, MTP, 128K: first prompt of 47K tokens | 4711 t/s, 10.2 s | 4631 t/s, 10.4 s |
| worst start of an answer (20K new tokens) | 7.0 s | **5.7 s** |
| two cards, 256K: first prompt of 178K tokens | 6169 t/s, 29.2 s | **6965 t/s, 25.9 s** |
| worst start of an answer (21K new tokens) | 6.7 s | 6.2 s |
| one card, 475K: a prompt of 451K tokens | 3364 t/s, 134 s | 3489 t/s, 129 s |
| writing, short / long answer: 128K, 256K, one card | 97 / 96, 73 / 72, 52-53 | 95 / 96, 73 / 72, 52-53 |

- The prompt of 47K tokens is in the range where the larger batches lose 3%, and that takes what the kernels gain.
- One card gains 4% behind 451K tokens, less than the 6-9% behind 30K to 65K.
- All 13 tool calls, the 8 records and all recalls were right in both sessions, and the hidden record behind 451K tokens was found. Both sessions passed every limit of the bench.

## Next

1. Done: two cards wait for the experts, and batches of 32768 tokens (section 5) send fewer of them.
2. The copy of the residual streams from the first card to the second (576 MiB) seems to take the 90 ms before every batch of the second card. If it ran while that card still computes the batch before, two cards could gain up to 4% (calculated, not tried).
3. The matrices run at 112-118 TFLOPS of about 130 that this kernel can reach. The attention layers (8 of 40) still read f32, because their indexer reads the same tensor: at most 0.5%.
