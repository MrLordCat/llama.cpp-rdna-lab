# R191: both cards on every layer, Muse Glimmer at 40 t/s (2026-12-25)

## Status

| | |
| --- | --- |
| State | done for Muse Glimmer 1.5 30B on ROCm, on by default in `serve.ps1 muse` (`$env:LLAMA_TP = '0'` before the start: off) |
| Best result | agent sessions write 41-42 t/s at 128K (22-23 before) and 37 t/s after 435K tokens at 475K (20); every tool call right |
| Price | prompts are read 2-13% slower: 1618 t/s instead of 1738 at 128K, 1052 instead of 1076 at 475K, 1766 instead of 1973 in L3 |
| Open question | how it behaves when another program keeps one card busy: an exchange that waits longer than 1 s stops the server |
| Next step | the dense Qwen3.8 has the same shape (section 7) |

Harness: `build_logs/r191-tp/` (git-ignored): `bench.ps1`, `ppl.ps1`, `kl.ps1`, `layout.ps1`, `hashdiff.ps1`. Related:
[R190](R190_muse_glimmer.md) (the model), [D104](../major-topology/D104_ROCM_DUAL_GPU_EXCHANGE_DECOMPOSITION.md) (an earlier look at the exchange).

## 1. Hypothesis

A dense model reads all its weights for every token: 23.6 GB, 37 ms on one RX 9070 XT. With a layer split the cards work in turn, so two
cards write no faster than one, 22.8 t/s. If each card computes one half of every layer at the same time, the weights take 18.5 ms. A
layer has two places where the halves have to be added, after attention and after the FFN: 104 exchanges of 26 KiB for each token. At 40
t/s they and everything else may take 6 ms, so an exchange must cost less than about 40 us. `-sm row` pays the host for each of them and
writes 1.4 t/s.

## 2. How it works

- **The split** (`src/llama-tp.cpp`). Q, K, V, the gate, FFN up and FFN gate are cut by output rows, the attention output and FFN down by
  input columns, the output matrix by vocabulary. Norms are on both cards. The model file stays as it is; the loader cuts the tensors while it reads, and the
  weights check knows the parts. KV halves go with their heads.
- **The graph** holds two chains, one per card, over 2 x 52 half layers.
- **`GGML_OP_XCHG`** (`ggml/src/ggml-cuda/xchg.cu`). A kernel writes its part to coherent host memory, waits for the part of the other card
  and adds. Neither the host nor the runtime takes part, so captured graphs replay as they are.
- **Prompts.** Here PCIe takes as long for the sums as the cards for the matrices. A batch is cut into two parts that take turns: while one
  part travels on a queue of its own, the card computes the other. The values travel as 16 bits.

It is used only where the model asks for it, with two ROCm cards, all layers in VRAM and `--split-mode layer`; otherwise the log says why not.
Control vectors and eval callbacks are refused.

## 3. Conditions

Muse Glimmer 1.5 30B UD-Q6_K_XL, `build-rocm102`, two RX 9070 XT at stock, one of them in a PCIe 4.0 x4 slot. Short tests: `llama-bench`,
f16 KV, `-ub 2048`. Sessions: the `serve` plan, ngram-v2.

## 4. Results

### 4a. Writing, step by step

`llama-bench`, 64 tokens, empty context (`bench-*.log`):

| State | t/s | What changed |
| --- | ---: | --- |
| cards in turn (`LLAMA_TP=0`) | 22.8 | |
| both cards, first version | 38.7 | |
| prompts in parts, graph in one split per card | 40.2 | |
| `XCHG_NORM` | 40.7 | the exchange, two norms and the residual in one launch |
| packets instead of flags | 42.4 | every 16 bytes carry their own sequence number, which saves two ways over PCIe: 21 -> 12 us per exchange |
| `MMVQ_SET` | 42.9 | Q, K, V and the gate in one launch |
| `QKV_STORE` | **43.4** | QK-norm, RoPE and the KV rows in one launch |

Launches per token and card: 1075 -> 483. Of 22.7 ms, 20.7 ms are matrices now, 1.2 ms the exchange with its norms, 0.4 ms attention.
What is left is memory bandwidth.

`MMVQ_SET` and `QKV_STORE` do not depend on the split and also apply to other models with q8_0 and q6_K matrices, for `QKV_STORE` with a QK-norm.
`MMVQ_SET` gives the same bits. Switches: `GGML_CUDA_FUSION_SKIP=XCHG_NORM,MMVQ_SET,QKV_STORE`.

### 4b. Agent sessions

`lab agent agent-muse-rocm`, one run each, the same day and the same questions as in R190:

| Session | | First read, t/s | First word: median / worst | Writing: short / long | A file back | Work |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128K, 80,490 tokens | in turn | 1738 | 1.19 / 15.5 s | 21.9 / 22.9 | 80 | 438 s |
| | **both** | 1618 | 0.78 / 15.3 s | **41.2 / 42.1** | 143 | **252 s** |
| 475K, 435,337 tokens | in turn | 1076 | 2.29 / 32.5 s | 20.0 / 20.1 | 70 | 519 s |
| | **both** | 1052 | 1.42 / 30.8 s | **37.4 / 36.7** | 131 | **326 s** |
| 475K, 15,857 tokens | in turn | 1964 | 0.70 / 3.6 s | 22.6 / - | 109 | 195 s |
| | **both** | 1779 | 0.55 / 3.5 s | **42.8 / -** | 147 | **96 s** |

All tool calls and recalls were right. Runs: `20261225T151309Z-quick-tp`, `20261225T151539Z-medium-tp`, `20261225T155331Z-max-tp`.

One check of the bench failed at 475K: the last recall started after 3.2 s, the limit is 3.0. In turn two answers missed it, with 3.6 and 4.4 s.
The cause is the same, 1,750 tokens read again after a long answer.

`readme-muse`, 98K context, answers right:

| Prompt | in turn | both |
| --- | ---: | ---: |
| 6,648 (L1) | 2148 / 22.8 | 1867 / **43.3** |
| 52,626 (L3) | 1973 / 22.2 | 1766 / **42.3** |

280,050 tokens at 475K (`smoke.py`): 1276 t/s (in turn 1333), 3 of 3 facts, 39-40 t/s (21.2).

Memory: both cards hold the same, 13.5 GiB at 128K and 14.4 GiB at 475K, up to 600 MiB less than the fuller card had before. f16
keys at 475K would take 15.2 GiB, 200 MiB below the budget; the plan keeps f8 there.

## 5. Quality

KL divergence against the cards in turn at `-ub 512`, wikitext-2, 2 x 512 tokens, f16 KV (`kl.ps1`):

| Path | Mean KLD | 99% | PPL (base 5.2985) |
| --- | ---: | ---: | ---: |
| in turn, one token at a time (the noise of another batch size) | 0.00059 | 0.0072 | 5.313 |
| both, one token at a time | 0.00057 | 0.0091 | 5.316 |
| both, batches of 512 | 0.00032 | 0.0050 | 5.303 |
| both, batches, values as f32 | 0.00026 | 0.0026 | 5.298 |

- The 16-bit packets are as far away as another batch size, not further. Both cards add the same rounded values, so they cannot drift apart.
- Runs repeat to the last digit.
- `lab gate rocm`: ok (`20261225T154449Z`), the golden texts of Qwen3.8 and Qwen4 unchanged. CPU and Vulkan build; the operation is refused there.
- **Another memory layout gives other last digits** (`GGML_ALLOC_BY_SIZE=2`), with and without the split. The first node that differs has equal
  inputs: with that layout the FFN output would overlap an input, so gate, up and GLU run as three kernels, which round differently. No
  kernel reads memory that was given away.

## 6. What did not work

- **Hundreds of small submissions on a second stream** stalled the main one for seconds. One kernel now carries all sums of a graph.
- **Submitting with `hipStreamQuery`.** HIP on Windows submits launches in groups of 129. A query submits the rest, but about once in 100 times
  that rest did not start while a kernel of another queue ran, here one that waited for it: "the two devices lost each other". The rest is
  now filled up with empty kernels.
- **Freeing memory while a graph waits.** A free waits for all kernels of all cards, also for one that waits for this card.
- **Many blocks for the transport.** 32 small blocks made the matrices a third slower; two large ones do not disturb them.
- `GGML_CUDA_NODE_HASH` reported zeros for the first nodes: `hipMemset` does not wait. Fixed.

## 7. Next

- Qwen3.8-27B has the same bottleneck (35 t/s without MTP, 70 with). Its recurrent layers need a rule for the split, and MTP drafts on one card.
- Short prompts are still 10-13% slower than with the cards in turn. Their sums wait for PCIe, and one card sits in an x4 slot.
- A long answer is read again in the next request ([R190](R190_muse_glimmer.md), section 7).
