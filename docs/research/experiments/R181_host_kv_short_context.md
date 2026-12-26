# R181: the KV in RAM at short contexts and in draft checks (ROCm, 2026-12-23)

## Status

| | |
| --- | --- |
| State | done, 2026-12-23; default on |
| Best result | writing at a 2.5-4K context: Q4 one card 36 -> 55 t/s, Q6 one card 29 -> 40, Q6 two cards 69 -> 102 |
| Also decided | `serve.ps1` turns `-Mtp` off for Qwen4 on one ROCm card |
| Later | [R198](R198_expert_pool.md): with one pool for the experts of all layers MTP pays on one card, for Q4 |
| Next step | none here; the misses of the expert caches are what is left of a one-card token |

Switch: `GGML_CUDA_KV_POOL_CACHE_ROWS=N` (default 8, 0 = the old paths). Harness: `build_logs/nemochonk/qseq.py`
(git-ignored). Related: [R173](R173_rocm_feature_parity.md) section 3l (the block cache), [R180](R180_one_card_expert_arena.md).

## 1. Cause

The question was why MTP writes slower than plain decode on one card. A node trace showed attention reading the KV in RAM
over PCIe. The VRAM cache of KV blocks (R173 P2c) was there, but two cases went past it:

- **Draft checks.** It served one row only. A check of 3 rows read all its cells in place: 10 ms of a 43 ms step at 8K.
- **Short contexts, plain decode too.** Below 4096 cells (or twice the indexer's top-k) the dense attention kernel runs. In VRAM
  that is faster; from RAM it reads the whole context for every token: 10 ms of 27 at 3K. So a chat wrote at half speed until
  it had passed about 4K tokens, on every plan with KV in RAM.

## 2. Change

`fattn-qsa-sparse.cu`:

- A batch of up to 8 rows over KV in RAM runs row by row through the cache. A later row may evict blocks of an earlier one,
  whose attention is already in the stream.
- From 512 cells on, such batches take the list path and with it the cache, also with a dense mask (the list is then the whole
  context, at most 4096 cells). The choice depends on shapes and buffers only, so allocation and launch agree.

KV in VRAM is not affected.

## 3. Results

t/s of writing. Edit: rename a class in a 9,000-character file, 2,513 tokens of prompt, 700 written, 98% of the MTP drafts accepted.
Prose: 100 tokens after a 6.2K prompt. One run per cell.

| Plan | Edit, before | Edit, after | Prose, before | Prose, after |
| --- | ---: | ---: | ---: | ---: |
| Q4, one card | 36.4 | **55.0** | 71.5 | 72.9 |
| Q6, one card | 29.2 | **40.2** | 59.4 | 54.6 |
| Q6, two cards (first card's KV in RAM) | 68.7 | **102.3** | 103.4 | 103.8 |
| Q4, one card, MTP and an arena | 40.6 | 55.2 | 44.8 | 59.8 |
| Q6, one card, MTP and an arena | not run | 43.1 | not run | 45.5 |

The prose texts before and after differ (section 4), and with them the expert misses, which explains why Q6 moves either way.
The README lanes on one card did not change: Q4 1629 / 58 and 1759 / 63, Q6 1175 / 45 and 1213 / 46, answers 8/8.

**MTP on one ROCm card is off now.** At best it equals plain decode (Q4) or gains 7% (Q6), and on prose it loses 14-18%. A check of 3
rows misses 4.2 experts per layer, plain decode 1.0 per token, so the drafts save kernels but not PCIe.

## 4. Correctness

Texts change, because the last 4 tokens of a prompt are such a small batch and its sums run in another order. KLD against
upstream (`59b716523`, Q4, all KV in RAM, f8 KV):

| Context, rows per batch | Before | After |
| --- | ---: | ---: |
| 2048, 1 | 0.0250 +- 0.0027 | 0.0243 +- 0.0026 |
| 2048, 3 | 0.0235 +- 0.0022 | 0.0213 +- 0.0017 |
| 6144, 1 | 0.0164 +- 0.0006 | 0.0170 +- 0.0009 |
| 6144, 3 | 0.0166 +- 0.0009 | 0.0162 +- 0.0007 |

A run at 1024 tokens proves nothing here: the tool puts two sequences into one batch, and the cache serves one.
`lab gate rocm` covers plans with the KV in VRAM, so it only shows that those did not change.
