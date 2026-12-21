# D171: the quality table against upstream, measured again (2026-12-15)

The README's Quality table was measured in [D166](D166_quality_all_modes.md) and
[D167](D167_output_layer_f32_accumulation.md), before [D169](D169_ngram_v2.md) made ngram v2 the default
and before [D170](D170_qwen4_vulkan_precision.md) gave every matmul f32 accumulators. Both of those
change what the server computes, so the table was re-run on the code the README now describes.

Machine and lanes: AM4, two RX 9070 XT, `build-vulkan-gcc16` at `6be652703`, both cards
(`-dev Vulkan1,Vulkan0 -ts 1,1 -sm layer`). Reference: upstream llama.cpp `59b716523` in
`../llama.cpp-upstream/build-vulkan`, the same binary as D166/D167.

## 1. Method (the D163 gate, unchanged)

wikitext-2 test, 3 chunks of 16384 tokens (24573 scored tokens), KV f16 unless stated:

1. upstream writes the base logits (`--kl-divergence-base`, ~12 GiB per model);
2. upstream reads them back at `-ub 512` - it changes nothing but its own ubatch size and matmul route,
   and that difference is the noise floor of the comparison;
3. the fork reads them at its default `-ub 1024`, with KV f16 and with KV f8_e4m3.

Upstream needs `-ot per_layer_token_embd=CPU` on Qwen4 to fit; the fork places the layer itself. Harness:
`build_logs/d171-quality/ppl.ps1` and `matrix.ps1` (one run per cell: 24573 scored tokens is not a timing).

## 2. Result

| Model | upstream PPL | | mean KLD | top-1 | mean ln(PPL ratio) |
| --- | --- | --- | --- | --- | --- |
| Qwen4 Q4 | 5.8425 | upstream, ub512 | 0.015889 | 94.93% | +0.075% |
| | | fork, f16 KV | 0.018286 | 94.62% | +0.073% |
| | | fork, f8 KV | 0.018835 | 94.45% | +0.095% |
| Qwen4 Q6 | 5.8261 | upstream, ub512 | 0.016440 | 94.59% | +0.042% |
| | | fork, f16 KV | 0.017593 | 94.53% | +0.031% |
| | | fork, f8 KV | 0.019094 | 94.35% | +0.215% |
| Qwen3.8 Q4_K_M | 5.4191 | upstream, ub512 | 0.000671 | 99.16% | +0.039% |
| | | fork, f16 KV | 0.001228 | 99.14% | +0.299% |
| | | fork, f8 KV | 0.003034 | 98.67% | +0.681% |

Every cell rounds to what the README already claimed, so the table only needed Qwen4 Q4 at f16
(0.019 -> 0.018), the Qwen3.8 noise floor (0.001-0.002 -> 0.001) and the Qwen3.8 top-1 percentages
(98.4/98.8 -> 98.7/99.1, the f32 accumulators of D170).

## 3. What this closes

- **D170 did not cost anything against upstream.** Its own f32 reference moved a lot (Qwen4 prefill
  0.0186 -> 0.0099), and the distance to upstream stayed inside the noise floor. The README no longer
  says the table predates D170.
- **The fork is still within one noise floor of upstream** on all three models: the gap between the
  fork at f16 and upstream against itself is 0.0024 (Q4), 0.0012 (Q6) and 0.0006 (Qwen3.8), against
  noise floors of 0.0159, 0.0164 and 0.0007.
- **f8 KV stays cheap on Qwen4** (+0.0005 and +0.0015 over f16) and keeps its known small cost on the
  dense model (+0.0018, top-1 -0.5pp). The plans' defaults do not change.

Perplexity of the fork is above upstream by less than its own error bar on Qwen4 (+-0.0015 on the mean
log ratio) and by 4 sigma on Qwen3.8 at f16 - the 0.3% the README quotes, unchanged since D167.

## 4. Notes for a repeat

- The base logit file is ~12 GiB per model; `matrix.ps1` keeps one at a time and the caller deletes it
  between models (the disk had 522 GiB free, so the three runs never overlapped).
- Wall time: 44-61 s per upstream run, 37-121 s per fork run; the whole matrix is ~12 min.
- Logs: `build_logs/d171-quality/*.log` (gitignored).

## 5. q8_0 and q4_0 KV on the dense model (2026-12-20)

An item of [DEFERRED.md](../../../DEFERRED.md) §4: the one-card + MTP plan of Qwen3.8 falls back to
`-ctk/-ctv q4_0` at 49K, and that KV type was never measured. Same method and base as §1 (upstream base
written again, PPL 5.4191 as above), fork `build-vulkan-gcc16` of 2026-12-20, two cards;
`build_logs/deferred-1220/queue_q38.ps1`.

| Qwen3.8 Q4_K_M, fork | mean KLD | top-1 | mean ln(PPL ratio) | 99% KLD |
| --- | --- | --- | --- | --- |
| f16 KV | 0.001228 | 99.137% | +0.30% | - |
| q8_0 KV | 0.001355 | 99.129% | +0.30% | - |
| f8 KV | 0.003034 | 98.673% | +0.68% | - |
| q4_0 KV | 0.005673 | 97.745% | +0.47% | 0.0295 |

- f16 and f8 repeat §2 to the last digit.
- **q8_0** costs almost nothing over f16 (+0.00013, top-1 the same).
- **q4_0** costs about twice f8 in KLD (+0.0044 over f16, top-1 -1.4pp), but its perplexity moves less than
  f8's. It is a fallback for a context that would not fit otherwise, and stays one: the plans prefer f8
  and use q4_0 only where f8 does not fit.
