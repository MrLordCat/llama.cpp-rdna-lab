# D152: selective upstream sync (2026-12-05)

Upstream range checked: `59b716523..7f6ead10d` (46 commits), plus `--ple`
from `5f490d7bf` (#31185, 2026-11-09), which the fork did not have.

## Imported

| Upstream | Change | Port |
| --- | --- | --- |
| #33778 `0a069810e` | qwen4exp MTP: one RMSNorm over the full hc*n_embd residual (`nextn.hnorm` loads as `[hc*n_embd]`) | conflict resolved to upstream |
| #33702 `a105b1924` | qwen4exp MTP eh_proj as one 2D matmul | already in the fork (D148), skipped |
| #33786 `db7654fe6` | control vectors in qwen4exp | taken |
| #30523 `d293b7dad` | `llama_decode` returns -1 instead of aborting on an oversized batch | taken without the upstream span checks the fork lacks |
| #31185 `5f490d7bf` | `--ple` / `--shard`: extra GGUF shards, a separately given PLE table replaces the model's own | `arg`, `common.h`, loader taken; `common/fit` switched to a path list by hand (the fork's fit is older); converter, gguf-py and docs not taken |

## Not imported

- #33683, #33800 (Vulkan FA flip shader tuning, RDNA vision): both need the
  `flash_attn_cm1_flip.comp` prefill shader from #31323 (2026-11-14), which
  the fork does not have. Porting #31323 is a separate prefill experiment.
- #33705 (rms_norm_mul_rope clamp): Nvidia compiler workaround; the fork's
  shader differs.
- #33463 (HIP concat batching): the fork's `concat.cu` is several upstream
  commits behind; concat is not hot for the target models.
- #33734 (early token crop): does not touch qwen4exp.

## Validation

Qwen4-35B-A3B UD-Q4_K_M, two RX 9070 XT, logs in `build_logs/d152-sync/`.
Prompt / decode tok/s.

| Run | Result |
| --- | --- |
| Vulkan L1, KV f16 | 5051 / 91.1 |
| Vulkan L3, KV f16 | 4844 / 85.6 |
| Vulkan L3, MTP n2, KV f16 | 4825 / 102.2, acceptance 137/235 |
| Vulkan L1-L3 answers with MTP | 6/6 (`build_logs/d147-iq4xs/d152-answers-vk-mtp`) |
| ROCm L1 / L3, KV f8 | 4862 / 83.6, 4614 / 78.7 |
| ROCm L3, MTP n2, KV f8 | 4706 / 98.4, acceptance 135/239 |
| Qwen3.8-27B Vulkan L1, KV f8 (control) | 1843 / 32.7 |
| Q6 via `--ple` (Q6 shard 1 + Q4 table), Vulkan L1 | 4565 / 86.6; the Q6 q8_0 table file is skipped, 10.7 GB PLE on CPU |

hnorm A/B on the same build (Vulkan, f16, seed 42): the old per-stream norm
gave L1 MTP n1 57/69 and L3 MTP n2 137/235; the upstream full-width norm gave
56/70 and 137/235. No measurable acceptance change on this workload; the
upstream form is kept because it matches the reference MTP. The L3 old-norm
prefill (597) was taken with a game running and is not a valid speed row.

The L3 MTP acceptance (58%) is lower than the 65% recorded on 2026-12-04;
the drop predates this sync (same value with the old norm) and is not yet
explained.
