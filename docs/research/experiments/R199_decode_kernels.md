# R199: fewer and cheaper kernels per token of Qwen4 (ROCm, 2026-12-27)

## Status

| | |
| --- | --- |
| State | done, default on (RDNA4) |
| Best result | Qwen4 Q4, a new text: two cards 111 -> **123** t/s, with MTP 133 -> **168**; one card 94 -> **102**, with MTP 108 -> **125** |
| Quality | the same integers, some floats added in another order. KLD to the f32 reference 0.0221 +- 0.0011, before 0.0229 +- 0.0012 |
| Next step | section 6: both cards on every layer, or both draft steps in one submission |

Switches: `GGML_CUDA_MOE_DECODE=0`, `GGML_CUDA_HC_ROWS=0`, `GGML_CUDA_GDN_ROWS=0`, `GGML_CUDA_TOP_K_BLOCKS=0`. Harness (git-ignored): `build_logs/r198-decode/`
(`dec.py` six texts, `stamps.ps1` time per node), `build_logs/r199-kernels/` (one small bench per kernel). Before this: [R198](R198_expert_pool.md),
[R172](R172_rocm_decode_kernels.md).

## 1. Where the time went

HIP runs the launches of a decode graph one after another, and each costs about 2 us on top of its work. A step with one token had 923 launches, a step that checks
two drafts (3 rows) 2397: the fusions of R172 took one row only. And the largest kernels, the feed-forward of the experts, were limited by arithmetic, not by memory.

## 2. What was built

| Part | Before | Now |
| --- | --- | --- |
| Feed-forward of a MoE layer: experts, shared expert, its gate, the weighted sum | fused in pieces, and for one row only | 2 launches, 1-8 rows (`moe-decode.cu`) |
| Hyper-connections | fused for one row | fused for 1-8 rows; the last kernel 8.5 -> 6.3 us with 3 rows, 6.5 -> 5.9 with one (`dsv4-hc.cu`) |
| Around the gated delta net: window, convolution, norms, gates, output norm | ~34 launches with 3 rows | 17 (`gdn-rows.cu`) |
| The best 64 of 248,320 logits, after every step of every model | 10 launches, 65-85 us | 2 launches, 18-22 us (`top-k.cu`) |
| Exchange of values between the lanes of a wave, all kernels | through the LDS hardware | two vector instructions, same bits (`common.cuh`) |

**Lane dots** (`lane-dot.cuh`) are the main idea. A lane owns 64 columns next to each other and keeps the activations of these columns in registers for all rows of its
wave. Before, every row loaded them again. The scale of a block is applied once per lane. With that the feed-forward reads weights at 85-97% of what the memory can
deliver, for all five types (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS):

| Feed-forward of a layer, Q4_K / Q5_K | One row | Three rows | Only reading the weights, three rows |
| --- | ---: | ---: | ---: |
| first launch | 20.9 us | 38.8 us | 34.8 us |
| second launch | 12.6 us | 22.4 us | 20.9 us |

Three more things counted there:

- **Registers decide how many waves run.** The compiler unrolled the loop over the rows and loaded all of them at once: 224-256 registers, 6 waves per SIMD. With
  `#pragma unroll 1` it is 94-200, and the first launch went from 50 to 38.8 us.
- The shared expert is computed next to the routed ones, and first: its workgroups are the longest.
- The allocator likes to put the result of the layer on the ids and the router weights. The first launch copies both.

## 3. Results

One run each, stock cards, 98K context. Short prompts, 384 tokens, temperature 0. The four texts that hold nothing to copy (story, code, Russian, math):

| Two cards | Before | Now | |
| --- | ---: | ---: | ---: |
| t/s | 111.1 | **123.1** | +11% |
| ms per token | 9.0 | **8.1** | -10% |
| t/s with MTP, 2 drafts | 132.7 | **168.2** | +27% |
| ms per round with MTP | 16.4 | **13.3** | -19% |

The gain in t/s with MTP also holds luck: the texts are not the same, and more drafts were accepted. The time per round is the fair number.

| One card (x8), all six texts | Before | Now |
| --- | ---: | ---: |
| t/s | 94.1 | **101.7** |
| t/s with MTP | 108.3 | **125.2** |

L3 (64K prompt), reading / writing, answers right:

| | Before | Now |
| --- | ---: | ---: |
| 2 cards | 7193 / 103.1 | 7529 / **113.7** |
| 2 cards, MTP | 6858 / 128.5 | 7314 / **152.3** |
| 1 card, x8 slot | 5081 / 82.6 | 5250 / **89.3** |
| 1 card, x8 slot, MTP | 4955 / 90.1 | 5130 / **107.1** |

## 4. Correctness

- `GGML_CUDA_ROWS_VERIFY=1` runs the old nodes next to every fused kernel and compares: differences in the last bits only, once 0.1% where an activation was rounded to
  the next of its 8-bit steps.
- **The gate found a real mistake.** A server with ngram drafts that never drafts must write what a server without them writes, and it did not (0 of 4 texts).
  Its graph keeps snapshots for a rollback, and only that graph matched the fused convolution, which rounded another way than the nodes. The convolution, its norms and the output
  norm now give the exact bits of the nodes for 2-8 tokens. Their order of additions had to be copied, see [LESSONS](../../LESSONS.md).
- Three fusions still add in another order: `MOE_DECODE`, `HC_SPLIT`, `GDN_ROWS_GATES`. They are in the list of the gate; with them skipped the golden texts from before match 4 of 4.
  The new golden file is the default order.
- The short decode KLD of the gate went from 0.0144 to 0.0172 (2 x 512 tokens). On 8 x 1024 tokens against the f32 reference the new kernels are at 0.0221, the old at 0.0229,
  the medians are equal: the short number was chance.
- `test-backend-ops -o TOP_K`: 476 of 476.

## 5. What did not help

- **Lane dots in the plain matrix kernels**: 0-4% for q8_0, which is at the limit of the memory already, 3-9% for q6_K with 3 rows, 2-6% for q4_K and q5_K. Not taken.
- The last matrix of a linear layer looks 4 us dearer than the same one in an attention layer. The delta net has written 2 MB of state just before it.

## 6. What is left of a round

A round with MTP on two cards now takes about 13.4 ms. About 9.4 ms of it is reading weights: the output matrix three times, the attention inputs, the experts. Two draft steps take
2.5 ms, the host between the graphs 1.5 ms. More kernel work on one card at a time cannot give much. Ideas, largest first:

1. **Both cards on every layer**, as for Muse and Qwen3.8 ([R191](R191_two_cards_one_layer.md), [R192](R192_qwen38_both_cards.md)): first estimated at -4 ms per round. Counted again
   in R200, with only the large matrices split: 2 to 2.5 ms. A large job. Measured in [R205](R205_qwen4_both_cards_measured.md): 1.8 ms, but long prompts lose 20% and 475K has no room.
2. **Both draft steps in one submission**: up to -1.5 ms. Done in another way in [R200](R200_no_idle_device.md): -1.1 ms.
3. A smaller copy of the full output matrix for draft steps only: about -0.75 ms for 300 MB, may cost accepted drafts.
4. On one card, missing experts on the CPU ([R185](R185_experts_on_the_cpu.md)).
5. The first layer still runs its experts the old way: the table lookups of the embeddings lie between its nodes.
