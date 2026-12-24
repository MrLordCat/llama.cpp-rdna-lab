# R187: why MTP gains little on NemoChonk (ROCm, 2026-12-24)

## Status

| | |
| --- | --- |
| State | the costs of a round are known; one change adopted |
| Adopted | decode graphs grow their view of the KV cache in steps of 1024 cells instead of 256: 74.0 -> 76.3 t/s on five short tasks |
| MTP gain | 76.3 t/s against 67.8 without MTP (R185): +13%. Qwen3.8 gains about 80% |
| Rejected | drafts from a part of the vocabulary: faster on English and code, slower on Russian |
| Next step | "Next", item 1: the two cards work one after the other |

Related: [R184](R184_nemochonk_mtp.md) (the head, the draft length rule), [R185](R185_experts_on_the_cpu.md) (missing experts on the CPU).
Harness (git-ignored, `build_logs/nemochonk/`): `mtpacc.py`, `mtplane.py` (MTP on a Qwen lane), `lowrank.py`, `draftsim3.py`, and in
`cpuexp/`: `rsplit.py` (parts of a round), `ntw.py` (time per operation by draft width), `ubt.py` (rebuilt graphs), `hashcmp.py` (first
node that differs between two runs).

## 1. Where a round goes

A round drafts, checks the draft in one pass of the target and keeps what was right. It takes 24.2 ms and gives 1.79 tokens.

| Part | ms |
| --- | ---: |
| pass of the target with one token | 14.0 |
| every further token in the pass | 3.3 |
| of that, reading its own experts | 2.1-2.4 |
| one step of the draft head | 2.2-2.9 |
| of that, the output matrix (262K x 3072, Q8_0) | 1.4 |
| graphs built again, spread over all rounds | about 1 |

- **Extra tokens are not free.** A dense model reads its weights once for the whole pass: a Qwen3.8 round with up to three drafts takes 42 ms, a
  single token without MTP 30 ms. Here every token brings ten experts per layer of its own.
- **The cards take turns.** Card 0 computes its layers for about 6 ms, then card 1 for 8-10 ms. Each one idles for the rest of the round.
- Late in a run about 13 of the 28 expert layers per pass wait for the CPU, for 2 missing experts each.

The draft length rule of R184 still fits: on recorded confidences and the new costs the best setting gives 92.2 t/s, the current one 91.8.

## 2. Adopted: a coarser KV step for decode graphs

A decode graph sees the filled part of the KV cache, rounded up to 256 cells. With MTP the target keeps one graph per draft width, so
every 256 tokens all of them were built and captured again, 15-20 ms each.

`llama_kv_cache::set_decode_pad`: batches of up to 32 tokens now grow in steps of 1024 cells. The extra cells are masked. On for
NemoChonk with MTP only, `LLAMA_KV_DECODE_PAD=N` sets it for any model with an indexer cache, `0` turns it off.

| 32K context, greedy, MTP | step 256 | step 1024 |
| --- | ---: | ---: |
| code | 71.3 | 74.9 |
| prose | 72.6 | 73.9 |
| Russian | 71.2 | 71.6 |
| review of a source file | 70.9 | 74.9 |
| edit of a source file | 81.6 | 83.6 |
| all, t/s | 74.0 | 76.3 |
| ms per round | 24.2 | 23.6 |
| tokens per round | 1.79 | 1.80 |

One run each, neighbouring. The day before the old step gave 75.8 on the same tasks, so runs differ by about 2%; the time per round is
the safer number.

**The numbers move in the last bit.** Another view size makes flash attention add the same values in another order. `hashcmp.py` shows
attention as the first node that differs, at a few tokens only. Against upstream (c8192, 2 chunks, `-ub 32`) KLD is 0.00157 +- 0.00006
with 256 and 0.00152 +- 0.00004 with 1024. The step stays at 256 everywhere else, so no reference answer moves.

## 3. Rejected

**Drafts over the first rows of the output matrix.** A BPE vocabulary is ordered by frequency, so the first 64K tokens cover much of a text for a quarter of
the cost. R184 had already ruled this out; it was tried again here and the result is the same.

| | whole vocabulary | first 64K |
| --- | ---: | ---: |
| NemoChonk, code, prose, edit | 78.0 | 82.1 |
| Qwen4 Q4, five tasks | 139.2 | 142.5 |
| Qwen4 Q4, Russian only | 126.9 | 115.4 |

Qwen4 keeps most of its Russian tokens past 144K: only 72% of the Russian text lies below 64K, against 98% of the code. The answers stay
right, but one language pays for the speed of another. The user does not want such trades, not even with an automatic
fallback; the rule is in `AGENTS.md`.

**A low-rank copy of the matrix to find candidates.** Built from the matrix alone (rank 256, 1024 candidates) it misses the best token
in 14% of the steps. Fitted to sample texts it misses 3%, but then the samples decide which texts are fast. Same objection.

**Parked draft graphs for Qwen3.8** (`LLAMA_TG_GRAPH_SLOTS=3`): 42.25 -> 42.06 ms per round, not worth a change.

## 4. Found on the way

**Qwen3.8 with MTP does not always repeat itself.** Three runs with the same settings at 98K: one of the five texts differed in each
comparison (the review from character 837, the code from character 749). One of the runs also wrote out the draft vectors. Qwen4 with MTP (two runs) and NemoChonk with MTP gave the same texts.
With `LLAMA_TG_GRAPH_SLOTS=3` all five differ, although the setting should not change a number. The change of this note does
not touch Qwen3.8. The cause is not known.

## Next

1. Let the cards overlap: while card 1 finishes a round, card 0 already starts the next one on the drafted continuation, and drops it if the
   draft was wrong. Estimated from the times above, not measured: a guess holds in about half of the rounds and a round then takes 10
   instead of 19 ms, about 100 t/s with MTP. It needs two passes in flight, a copy of the recurrent state to go back to, and two
   sets of requests for missing experts. It does not depend on the language, and Qwen3.8 and Qwen4 on two cards could use it too.
2. One kernel for the small operations around the linear attention. The merge of R172 (K7) does not match NemoChonk, which updates
   the state three times per token, so 9-14 small kernels per layer run on their own. Estimated 0.6 ms per token without MTP and 1 ms
   per round with it, about 4% each.
3. The repeatability of Qwen3.8 with MTP (section 4).
