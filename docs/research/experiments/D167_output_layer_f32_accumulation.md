# D167: the output layer accumulates in f32

Open item of D166: Qwen3.8 Q4_K_M read prompts at +0.50% PPL above upstream (KLD 0.0023, top-1 97.4%).
The gap went with the fork's coopmat matmul route.

Machine and method as in D166 (AM4, two RX 9070 XT; wikitext-2 test, upstream 59b716523 with f16 KV and
ubatch 1024 on two cards as the reference; ΔPPL = PPL(Q) / upstream `Final estimate` - 1).

## Cause

`GGML_VK_MATMUL_ROUTE_TRACE=1` shows the route of every mat-mat matmul. On the RX 9070 XT the fork has
no Q8_1 MMQ pipelines on coopmat devices (`q8_candidate_empty=1`, `quantize_y=0`). Every quantized matmul
dequantizes its weights to f16 and runs `matmul_*_f32_f16acc`: f16 activations and **f16 accumulators**.
The output layer is one of them, for example `matmul_q6_k_f32_f16acc_aligned_l`, m=248320, k=5120. It
sums 5120 products per logit in f16.

Upstream takes the Q8_1 MMQ route first on this card: int8 coopmat, integer sums per block, f32 across
blocks. With `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`, upstream gives the same digits as its reference
(the int8 coopmat route still serves).

The fork picks f16 accumulators when the graph leaves the matmul at `GGML_PREC_DEFAULT`, and f32
accumulators for `GGML_PREC_F32`. Probes on Qwen3.8 f16 (A block, 3 x 16K):

| Run | ΔPPL | KLD | top-1 |
| --- | ---: | ---: | ---: |
| fork (D166) | +0.50% | 0.002348 | 97.42% |
| fork, output layer f32 | +0.34% | 0.000961 | 98.75% |
| fork, every matmul f32 | +0.24% | 0.001228 | 99.14% |
| upstream ub512 (upstream's own spread) | -0.02% | 0.000671 | 99.16% |
| upstream, no coopmat | +0.12% | 0.002089 | 98.86% |

The output layer is most of it.

## Change

- `src/llama-model.cpp`: `build_graph` marks the logits MUL_MAT `GGML_PREC_F32`. It walks from
  `t_logits` through scale, softcap, bias, LoRA delta or the output-scale MUL to the matmul.
  `LLAMA_OUTPUT_F32ACC=0` turns this off.
- `GGML_VK_MM_F32ACC=1` (Vulkan, opt-in) asks for f32 accumulators in every mat-mat MUL_MAT and
  MUL_MAT_ID. The quantized MUL_MAT_ID getter ignored the precision until now. The graph cannot set a
  precision on MUL_MAT_ID, so only this switch reaches it.

What it touches:
- **Multi-row logits on Vulkan:** perplexity, embeddings with logits, the MTP draft head over several
  rows, and ngram-mod verify (up to 65 rows).
- **Not one-row logits.** A server prompt asks for the last row only, and decode for one row. That is
  the mat-vec route, which does not look at the precision.
- **Not MTP verify (2-4 rows).** It also runs as mat-vec.
- **Other backends:** the CPU and int8 MMQ routes ignore the precision. On CUDA, an f16/bf16 head over
  many rows would use the f32 cuBLAS path.

## Results (default build, no environment)

A block, 3 x 16K, two cards:

| Model, KV | ΔPPL before | ΔPPL now | KLD before | KLD now | top-1 before | top-1 now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 Q4_K_M, f16 | +0.50% | +0.34% | 0.002348 | 0.000961 | 97.42% | 98.75% |
| Qwen3.8 Q4_K_M, f8 | +0.97% | +0.86% | 0.004669 | 0.003291 | 97.11% | 98.40% |
| Qwen3.8 Q4_K_M, q8_0 | +0.48% | +0.34% | 0.002557 | 0.001175 | 97.34% | 98.76% |
| Qwen4 Q6, f16 | +0.09% | +0.02% | 0.019017 | 0.018410 | 94.07% | 94.26% |
| Qwen4 Q6, f8 | +0.26% | +0.16% | 0.019456 | 0.018851 | 94.22% | 94.49% |
| Qwen4 Q6, 2-card plan `q6_2` | +0.26% | +0.16% | 0.019456 | 0.018851 | 94.22% | 94.49% |
| Qwen4 Q4, f16 | +0.24% | +0.14% | 0.019421 | 0.018756 | 94.17% | 94.48% |
| Qwen4 Q4, f8 | -0.06% | -0.11% | 0.019810 | 0.019217 | 94.01% | 94.36% |

Upstream's own spread (ub512 against ub1024): Qwen3.8 0.00067, Q6 0.0164, Q4 0.0159.
- **Qwen3.8 f16:** the fork now sits between that spread and upstream's no-coopmat route (0.0021).
- **Qwen4:** the rest of its distance is the QSA sparse prefill (D163, D166).
- **2-card plan:** still bit-identical to the f8 row.

B block, 4 x 4K:

| Run | KLD before | KLD now | top-1 before | top-1 now |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 f8, ub64 (ngram-mod verify) | 0.007701 | 0.006329 | 97.12% | 98.52% |
| Qwen4 Q4 f8, ub64 | 0.023047 | 0.022413 | 93.82% | 94.21% |
| Qwen3.8 f16, ub1 (decode) | 0.008076 | 0.008076 | 98.78% | 98.78% |

- **Decode (ub1):** gives the same digits with and without `LLAMA_OUTPUT_F32ACC`, in all four chunks.
- **Upstream's own decode:** reads 0.007256 (Qwen3.8) and 0.021442 (Q4).
- **Run-to-run variation:** one of four ub1 runs of the same build (V_q38_f16_ub1) differed from the
  other three in every chunk, at 0.008082. Two-card decode is not always bit-identical between runs.
  The output precision is not the cause.

**One-card plans: unchanged** (Q4 `q4_1` gives 0.019413, the same digits). With ubatch 4096 the logits of
a full batch are 4096 x 248320 x 4 B = 4.07 GB. That is above the Vulkan buffer limit, so
`supports_op` sends the head to the CPU, which already sums in f32. The route trace shows no
m=248320 matmul. A server never builds such a head (at most 65 rows).

## Cost

`llama-perplexity` reports a prompt eval rate, but it is no speed measure here. It includes the copy of
every row's logits to the host (2 GB per batch of 2048). With one build, Q4 read 3115 t/s with f16 KV
and 4280 t/s with f8 KV and every matmul in f32.
The kernel times come from `GGML_VK_PERF_LOGGER=1`, summed over the run (2 cards, 4 x 2K tokens; GPU ms):

| Run | output layer | all MUL_MAT | MUL_MAT_ID | all ops |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 ub64, head f16 acc / f32 acc | 220.1 / 222.0 | 12489 / 12469 | - | 13623 / 13608 |
| Qwen3.8 ub1024, head f16 acc / f32 acc | 160.8 / 157.2 | 5751 / 5697 | - | 6839 / 6773 |
| Qwen3.8 ub1024, + every matmul f32 | 164.8 | 5908 | - | 6997 (+3.3%) |
| Qwen4 Q4 ub64, head f16 acc / f32 acc | 67.5 / 67.7 | 1927 / 1920 | 3507 / 3483 | 6489 / 6452 |
| Qwen4 Q4 ub1024, head f32 acc | 48.7 | 588 | 712 | 2046 |
| Qwen4 Q4 ub1024, + every matmul f32 | 48.7 | 600 | 719 | 2067 (+1.0%) |

- **The head:** f32 accumulators cost nothing on this card.
- **Every matmul in f32:** +1-3% GPU time.
- **D166 probes:** the -5% / -28% prefill read from perplexity's eval rate was the logits copy.

## Every matmul in f32: opt-in

`GGML_VK_MM_F32ACC=1` on top of the f32 head gives a mixed signal:
- **Qwen3.8 f16:** top-1 98.75% -> 99.14% and ΔPPL +0.34% -> +0.24%. Mean KLD goes up, 0.00096 -> 0.00123:
  chunk 2 has one token at KLD 10.9 (upstream's no-coopmat route has one at 11.9).
- **Qwen4 Q4 f8:** KLD 0.01922 -> 0.01898, top-1 94.36% -> 94.33%, ΔPPL -0.11% -> +0.06%.

That is no consistent gain for 1-3% of prefill, so it stays opt-in. The fork's f16 activations differ
from upstream's int8 (Q8_1) ones in any case. Matching upstream's digits would take its int8-coopmat
MMQ route for coopmat devices: a port, not a switch (open).

Checks:
- `test-backend-ops` with `GGML_VK_MM_F32ACC=1` on Vulkan1: MUL_MAT 944/944, MUL_MAT_ID 771/771.
- `LLAMA_OUTPUT_F32ACC=0` gives D166's digits (Qwen3.8 f16 0.002348).

## Artifacts

- `build_logs/d166-quality/matrix.ps1`: rows `Y_*` (probes), `V_*` (this build), `W_*` (escape hatch,
  repeat, one-card trace). Logs are in `ppl/`.
- `build_logs/d167-matmul/`:
  - `perf.ps1`, `perf.log` (kernel times);
  - `route_fork.log` (route trace);
  - `tbo_*_f32acc.log` (test-backend-ops).
