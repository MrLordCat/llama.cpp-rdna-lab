# D155: PPL/KLD of the Q6 hybrid with the reduced PLE table

Date: 2026-12-06. Model: Qwen4-35B-A3B (qwen4exp).

## Question

On 2x16 GB the Q6_K_XL build is run as a hybrid: part 1 (body) from UD-Q6_K_XL,
part 2 (`per_layer_token_embd`, PLE n-gram table) from UD-Q4_K_M, i.e. PLE in
IQ4_NL (10.7 GB) instead of q8_0 (20.3 GB). How much quality does the smaller PLE cost?

## Setup

- `llama-perplexity` (build-vulkan-gcc16), wikitext-2 test, `-c 512 --chunks 40`,
  `-b 2048 -ub 512 -fa on`, `-dev Vulkan2,Vulkan1 -sm layer -ts 1,1 -ngl 99`,
  `-ot per_layer_token_embd=CPU`, 8 threads.
- Reference: full UD-Q6_K_XL (PLE q8_0), `--kl-divergence-base`. No BF16 available,
  so KLD is the distance from Q6, not from the original model.
- Script: `build_logs/d155-ple-kld/run_ppl.ps1`, logs next to it.
- Hybrids are hard links: `UD-Q6_K_XL-pleIQ4` (Q6 body + Q4 PLE) and
  `UD-Q4-pleQ8` (Q4 body + Q6 PLE).

## Results

| Variant | body | PLE | PPL | Mean KLD | 99% KLD | Max KLD | Same top |
|---|---|---|---:|---:|---:|---:|---:|
| Q6 full (reference) | Q6 | q8_0 | 6.4947 | 0 | 0 | 0 | 100% |
| Q6 self-check | Q6 | q8_0 | 6.4947 | -0.000009 | 0 | 0.000004 | 100.000% |
| Q6 + PLE q5_1 (requant) | Q6 | q5_1, 14.3 GiB | 6.5229 | 0.0250 +- 0.0008 | 0.304 | 2.41 | 93.49% |
| Q6 + PLE q5_0 (requant) | Q6 | q5_0, 13.1 GiB | 6.5227 | 0.0269 +- 0.0008 | 0.342 | 2.80 | 93.31% |
| Q6 hybrid | Q6 | IQ4_NL, 10.7 GiB | 6.5307 | 0.0302 +- 0.0009 | 0.354 | 2.59 | 92.89% |
| Q4 + PLE q8 | Q4 | q8_0 | 6.4845 | 0.0461 +- 0.0013 | 0.519 | 3.92 | 90.93% |
| Q4_K_M | Q4 | IQ4_NL | 6.4900 | 0.0487 +- 0.0014 | 0.543 | 3.98 | 91.04% |

The self-check shows the run is deterministic, so the differences are real.

Requant: `build_logs/d155-ple-kld/requant_tensor.cpp` rewrites only `per_layer_token_embd`
in part 2 (q8_0 -> target, row by row, ~37 s), metadata copied as is; part 1 is a hard link
(`models/Qwen4-35B-A3B/UD-Q6-pleq5_0`, `UD-Q6-pleq5_1`). Tool check: q8_0 -> q8_0 gives KLD 0.
The table is `[128, 160003584]`: rows of 128 values, so K-quants (block 256) and therefore
q6_K do not apply; between q5_1 and q8_0 there is no ggml type.

## Conclusions

- The IQ4_NL PLE moves the Q6 model by KLD 0.030 (PPL +0.67 +- 0.31%),
  about 62% of the full Q4_K_M distance (0.049). The hybrid keeps a clear part of
  the Q6 advantage, but not all: top-1 agreement 92.9% vs 91.0% for Q4.
- The losses do not add up: a q8_0 PLE on the Q4 body gains only 0.0026 KLD.
  For Q4 the 20 GB table is not worth the extra RAM.
- Requant to 5 bits barely helps: q5_1 0.025, q5_0 0.027 vs IQ4_NL 0.030. The PLE table is
  very sensitive; only q8_0 keeps the full Q6 quality. Q6 + PLE q5_1 needs 14.3 GiB RAM instead
  of 20.3 GiB and recovers only ~17% of the gap.
- PPL alone hides this: all variants are within +-0.6% of each other, while KLD and
  top-1 agreement separate them.

## Limits

- Only 40 x 512 tokens of wikitext; no long-context or chat/reasoning check.
- Reference is Q6, not BF16; the absolute loss of each variant is unknown.
- The answer checks (`answers_generic.py`) were not rerun for the hybrid here.
