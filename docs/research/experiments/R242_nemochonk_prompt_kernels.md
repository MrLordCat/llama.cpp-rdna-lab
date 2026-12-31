# R242: NemoChonk, the inputs of linear attention and the residual streams of a prompt in one step each (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | behind 55K tokens two cards read **4425 t/s instead of 3883** (with MTP **4433 instead of 3922**), behind 94K **4758 instead of 4226**. One card reads 30K tokens at **3356 instead of 2930** and 54K at **2977 instead of 2475** |
| Also | the bits of an answer no longer depend on what the caches held when the prompt came. The early transfer of experts stays off, `GGML_CUDA_EXPERT_PREFETCH_EARLY=1` turns it on |
| Open question | none. The 8 wrong prompts of 280 before R203 came most likely from the RAM of the old board, and the early transfer is on since [R248](R248_nemochonk_early_transfer.md) |
| Next step | "Next", item 1 |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `nodecost.py`, `order.py` (a traced prompt batch by node), `lp.py`, `lpdiff.py` (probabilities behind texts, bit by bit), `small.ps1`, `volume.ps1`, `hashdiff.py` (two `GGML_CUDA_NODE_HASH` logs).
Related: [R241](R241_nemochonk_expert_kernel_and_16k_batches.md), [R189](R189_nemochonk_small_ops.md) (the same steps for decode), [R195](R195_nemochonk_short_prompts.md).

## 1. Conditions

As in R241. Speeds are one run per number, 200 tokens of answer behind each prompt.

## 2. Where the time of a prompt went

A traced batch of 8192 tokens behind 74K, both cards together, without the experts: 3,128 ms. The largest parts are the indexer (653), the delta net (347) and the matrices. But 750 ms were copies: `CONCAT`, `PAD`, norms and scalings of tensors of 300 to 550 MB that are written
once and read once.

| per layer and 8192 tokens | single nodes | one step |
| --- | ---: | ---: |
| q, k and v of linear attention: 3 joins, convolution, SiLU, 2 norms, 2 scalings, 2 pads | 14.6 ms | about 3 (calculated from the bytes) |
| streams: write, mix, read, norm | 4.4 ms | about 1.5 (calculated from the bytes) |

## 3. The convolution

The graph joined q, k and v, transposed them, put the last three columns in front, convolved, and took them apart again. A prompt now does q, k and v one after the other (`LLAMA_GDP_APART`), and `ggml_cuda_gdp_prompt` computes each of them from the matmul to the input of the
delta net in one launch: a warp per row of 128 values, 32 tokens in sequence. Same bits as the single nodes, sums in the same order.

- The new last columns of the state are copied from the matmul behind the step. So the matmul lives until then and the output is not written over it.
- The compute buffer of 16384 tokens is 480 MiB smaller. The third slot of the ring now fits into the arena next to it.
- With MTP the state is stored the other way round (rows of channels, pending ones behind the window). The step is the same.

## 4. The streams

The step of R189 worked for up to 32 tokens. In a prompt the allocator had put the mixed streams on the update and the input of the next block on the old streams, so neither order of tokens was safe. The norm of the next block now names both as sources that it does not read,
and the memory stays theirs until the step is over. Not at the border between the cards, where a source would be copied. Same bits.

## 5. An answer depended on the memory

The first comparison was not equal: texts above 16384 tokens gave other probabilities (up to 1 in the logarithm of rare tokens), always the same ones for the old graph and always the same ones for the new. Hashes of the nodes led to the experts of the rest behind a full batch.
They were computed in one of two ways, both correct, with different rounding:

- from the caches, with the help of the CPU, activations in 8 bits (R195), or
- from the ring with the f16 kernel of R241, if the full batch had sent the experts of the layer ahead, or if the caches had fewer than 16 slots left.

So the size of a buffer decided about the last digits. A batch of exactly 8192 tokens also changed its way after the first larger one. Now the number of tokens alone decides: where the caches cannot serve a batch below 8192 tokens, the same 8-bit kernels compute it from the whole tensors in the
ring (`ggml_cuda_lmoe_prompt_whole`). The rest of a prompt also keeps its caches and the CPU when experts were sent ahead: 18K tokens read at 3090 t/s instead of 2937.

One dependence is left, on fixed settings only: the context decides how many tokens a slice of attention has, and a last slice of 42 tokens is computed by another kernel than the same rows in a slice of 426. The same text can so give other last digits at 128K and at 256K of context.

## 6. The early transfer of experts

A full batch can fill the ring when its graph begins, and leave out what the caches hold (R196). For NemoChonk this is off, because 8 of about 280 long prompts gave other probabilities. I expected section 5 to be the reason, but the old choice of the way gave 0 of 60 wrong as well. What speaks for it is
the count since the fix of R203:

| | texts | differ |
| --- | ---: | ---: |
| before R203 | about 280 | 8 |
| after R203 (then) | 125 | 0 |
| today, old choice of the way, batches of 8192, 3K to 12.5K tokens | 60 | 0 |
| today, R242, batches of 16384, 4K to 22K tokens | 14 + 50 | 0 |

At the old rate, 249 texts without a difference have a chance of 0.1%. So the error is probably gone, but no run has shown it and then shown it fixed, and the cause is not known. **It stays off** until that search is done, which the user put at the end of this work;
`GGML_CUDA_EXPERT_PREFETCH_EARLY=1` turns it on. Prompts of 9K to 20K tokens read 4 to 9% faster with it, behind 30K and more it is -2 to 3%, one run each.

## 7. Speed

| reads, t/s | 12K | 30K | 55K | 94K |
| --- | ---: | ---: | ---: | ---: |
| two cards, R241 | | 3405 | 3883 | 4226 |
| + convolution, rest of a prompt | | 3641 | 4273 | 4625 |
| **+ streams = R242** | | **3746** | **4425** | **4758** |
| with the early transfer, not the default | | 3661 | 4433 | 4787 |
| two cards, MTP, R241 | 2529 | 3547 | 3922 | |
| **R242** | **2680** | **4008** | **4433** | |
| with the early transfer, not the default | 2804 | 4130 | 4517 | |
| one card, 475K of context, R241 | 2410 (11K) | 2930 | 2475 | |
| **R242** | **2448** (11K) | **3356** | **2977** | |
| with the early transfer, not the default | 2448 (11K) | 3426 | 3006 | |

Writing behind the prompts is the same: 66 to 76 t/s on two cards, 85 to 89 with MTP, 56 to 57 on one card. The first request after a start reads and writes slower (2128 and 72 with MTP), before R242 as well. The 12K row of R241 is the old graph in today's build.

## 8. Checks

| Check | Result |
| --- | --- |
| old graph against new, 1.5K to 20K tokens, batches of 2048 and 16384, without and with MTP, one card | every probability bitwise equal |
| `GGML_ALLOC_BY_SIZE=2`, `GGML_CUDA_EXPERT_PREFETCH_WRAP=0`, `GGML_CUDA_EXPERT_CPU_PROMPT=2` | bitwise equal |
| KLD against upstream, 8K x 2, batches of 2048 | **0.00123** (R241: 0.00122) |
| `lab lane readme-nemochonk`, `-mtp` | 8 of 8 answers right, 4217 / 76 and 4183 / 81 t/s behind 53K (R241: 3641 / 73 and 3688 / 86). With MTP the answer is another one, 97 of 135 drafts accepted instead of 125 of 157 |
| `lab ext repeat readme-nemochonk-mtp`, `readme-q4-mtp-rocm` | 0 of 73 and 0 of 72 differ. 232 MiB of memory spill for NemoChonk, as before (DEFERRED.md) |
| `lab gate rocm` | 12 of 12, golden hashes unchanged. NemoChonk is not in it |

The KLD, the repeats of Qwen4 and the gate ran on the build before the last one, which still had the early transfer on by default. That switch concerns NemoChonk only, and batches of 2048 are below it. Everything else ran on the final build or was repeated there.

## Next

1. Done in [R243](R243_nemochonk_indexer_in_prompts.md): **the indexer** (search in long contexts), +10% behind 55K tokens and +14% behind 94K.
2. The router in front of the mixer for prompts of up to 8192 tokens, so that the CPU starts on the missing experts earlier.
3. The delta net reads its padded inputs, two thirds of q and half of u are zeros.
4. A rest of 2,000 tokens behind full batches still costs one card more than its share.
5. Last: the search for the error of the early transfer (section 6), 15 to 20 minutes of runs. Only then may it be on by default.
