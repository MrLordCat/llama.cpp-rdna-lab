# R241: NemoChonk, one kernel for the experts of a prompt and batches of 16384 tokens (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | behind 55K tokens two cards read **3883 t/s instead of 3038** (with MTP **3922 instead of 3286**), behind 97K **4226 instead of 3062**. One card reads 30K tokens at **2930 instead of 1971** |
| Price | 200 tokens of answer behind such a prompt come 1 to 6% slower on two cards: the prompt takes more of the expert cache |
| Open question | how much of the calculated gain of the other prompt kernels is real |
| Next step | [R242](R242_nemochonk_prompt_kernels.md): the other kernels of a prompt, 4425 t/s behind 55K |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `relu_test.ps1` with `relu_test.cpp` (the kernels against f64 on both cards), `mxexp.py`, `ceil3.py`, `place.py`, `next.py` (the model of R239 with the numbers of today), `allocpeak.py`,
`lp.py` (probabilities behind long prompts), `joindbg.py`. KLD: `build_logs/nemochonk/kld.py`. Related: [R240](R240_nemochonk_early_experts_and_ring.md), [R196](R196_one_card_long_prompts.md), [R177](R177_nemochonk_rocm.md).

## 1. Conditions

As in R240: `serve.ps1 nemochonk`, two RX 9070 XT, x8 Gen4 each, stock, RAM at 3000, temperature 0, 262144 tokens of context without MTP, 131072 with it, 475136 on one card. One run per number.

## 2. The kernel

The experts of a layer took 54.5 ms per 8192 tokens: up 22.5, `limit*tanh(x/limit)`, ReLU and square 9.1, down 22.9. The upper bound measured first (the two matrices skipped, wrong text) was 9% at 55K and 12% at 97K; it did not include the 9.1 ms.

`moe-prompt.cu` of R196 now also does experts without a gate, in two kernels with the f16 matrix units. MXFP4 suits them: a block is 32 values out of eight, times a power of two. All blocks of the model have powers from 2^-1 down, so with a factor of 2^12 the weights
are exact in f16 (those under 1e-7 become 0), and to decode them takes a byte permutation with the power added to the table, no multiplication.

| | up | act | down and sum | per layer | error (rms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| before, 8-bit activations | 22.5 | 9.1 | 23.4 | 55.0 ms | 3.3e-3 (calculated) |
| **after** | 5.1 | with up | 5.0 | **10.0 ms** | **1.7e-4** |

Tiles of 128 tokens instead of 64 need more registers than there are and take 18 to 21 ms.

| reads, t/s, batches of 8192 | 30K | 55K | 97K |
| --- | ---: | ---: | ---: |
| `GGML_CUDA_MOE_PROMPT=0` (two runs) | 2479, 2481 | 3058, 3038 | 3074, 3062 |
| default | **2664** | **3349** | **3423** |

Prompts of up to 8192 tokens do not use it: they wait for the routing and share the missing experts with the CPU (R195), and both sides have to give the same bits.

## 3. Batches of 16384 tokens

With this kernel the cards wait for the link again. The model of R239 was right about the kernel (9.4% calculated, 9.5% measured), so it chose the next step:

| calculated on top of the kernel | 57K | 98K |
| --- | ---: | ---: |
| indexer 6 times as fast | +1% | +2% |
| the other prompt kernels | +5% | +5% |
| **two batches of 8192 per transfer of the experts** | **+21%** | **+24%** |

A batch of 16384 tokens did not fit: its compute buffer was 4.7 GiB, 2.5 of them the output of the up projection in f32. The kernels keep it in f16 and nobody else reads it, so the buffer type gives such a tensor (and the activations in its place) half of its size above 8192 tokens
(`ggml_cuda_moe_hidden_size`). Then the prompt takes 4.2 GiB of the arena with its headroom, and three slots of the ring still fit next to it. A node that would run without the fusion stops the server with a message instead of writing past its buffer.

| reads, t/s | 11K | 30K | 55K | 97K |
| --- | ---: | ---: | ---: | ---: |
| two cards, 8192 | | 2664 | 3349 | 3423 |
| two cards, **16384** | | **3405** | **3883** | **4226** |
| two cards, MTP, 8192 | 2195 | 3013 | 3286 | |
| two cards, MTP, **16384** | **2558** | **3547** | **3922** | |
| two cards, MTP, 475K of context, 8192 | 1753 | 2952 | 3256 | |
| two cards, MTP, 475K of context, **16384** | **2004** | **3349** | **3574** | |
| one card, 475K of context, 8192 | 1524 | 1971 | 2041 | |
| one card, 475K of context, **16384** | **2410** | **2930** | **2475** | |

| writes 200 tokens behind it, t/s | 11K | 30K | 55K |
| --- | ---: | ---: | ---: |
| two cards, MTP, 8192 / 16384 | 87.2 / 84.7 | 88.9 / 83.3 | 86.0 / 83.7 |
| the same at 475K | 73.8 / 70.0 | 83.8 / 80.3 | 84.3 / 83.1 |
| one card, 8192 / 16384 | 57.0 / 56.5 | 56.4 / 56.0 | 56.8 / 57.5 |

- **One card at 55K** has a short rest behind three full batches. A batch of 2,000 tokens costs 3.5 s there, a full one 5.7. With a rest of 14,000 tokens it reads 63K at 2804.
- **At 475K with MTP** the first card has room for two slots of the ring, not three.
- The server puts its checkpoints at the ends of batches, so a chat that changes in the middle is read again from up to 16K tokens before the change instead of 8K.

## 4. The server died on its way out

With MTP nearly every NemoChonk server since 2026-12-28 (72 of 73 logs) ended with a C++ exception after its last answer, without MTP none. The context of the model and that of the MTP block share a stream on the second card. The loader of the experts keeps a list of the streams that use it, and the first
context that went took both entries out. So the thread, the stream and the pinned buffer went too early, and the second context joined a thread that had ended. Now one entry goes per context, and the server ends cleanly.

## 5. What did not work

- **The VRAM layers between the others** (8, 13, 15 and 29, 36 instead of 3-5 and 36, 37): reads 1 to 2% faster, writes 8 to 9% slower. R196 had found the same for Qwen4.

## 6. Checks

| Check | Result |
| --- | --- |
| KLD against upstream, 8K x 2, all experts streamed, batches of 2048 | **0.00122**, `GGML_CUDA_MOE_PROMPT=0` 0.00128. Upstream against itself 0.00143 |
| 14 prompts of 9K to 20K tokens, six tokens each, batches of 16384 against 8192 | the same 84 tokens, KLD of the 40 most likely 0.0006. Between the old and the new kernel 0.0009 |
| `lab lane readme-nemochonk`, `-mtp` | 8 of 8 answers right, 3641 / 73 and 3688 / 86 t/s behind 53K (R240: 2911 / 74 and 2939 / 84) |
| `lab ext repeat readme-nemochonk-mtp` | 0 of 72 differ. 232 MiB of memory spill, as before (DEFERRED.md) |
| `lab gate rocm` | 12 of 12, golden hashes unchanged. NemoChonk is not in it |

KLD with batches of 16384 was not possible: `llama-perplexity` wants the logits of 8192 tokens at once, 8 GB with this vocabulary.

**Found on the way, not fixed:** without an arena, with `GGML_CUDA_EXPERT_CACHE_SLOTS=32` and `GGML_CUDA_EXPERT_CPU_PROMPT=0`, NemoChonk gives wrong text (KLD 4.9), with and without everything new. No plan of `serve.ps1` runs it like that. It is in [DEFERRED.md](../../../DEFERRED.md).

## Next

1. **Cached experts out of the transfer**, once the old error (8 of 280 prompts) has been caught: calculated +18 to 21% before section 3, less now.
2. The other kernels of a prompt: convolution, streams of the hyper-connections, shared expert, gates (+5% before section 3, more now that a batch waits less), and the indexer for prompts above 100K.
3. The router in front of the mixer for prompts of up to 8192 tokens.
4. A short rest behind full batches: 2,000 tokens cost one card 3.5 s.
