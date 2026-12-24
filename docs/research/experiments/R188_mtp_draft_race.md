# R188: MTP answers repeat again; overlapping cards do not pay off (ROCm, 2026-12-24)

## Status

| | |
| --- | --- |
| Fixed | the first drafts after a prompt, and the draft cache behind them, were computed from overwritten inputs. In the fork since R177 |
| Effect | Qwen3.8 and Qwen4 with MTP give the same text on every run; speed unchanged |
| Rejected by calculation | starting the next round on card 0 while card 1 finishes the current one |
| Rejected by measurement | the draft length rule of NemoChonk on the Qwen models |

Related: [R187](R187_mtp_round_costs.md) (costs of a round, where both questions came from), [R184](R184_nemochonk_mtp.md) (draft length rule).
Harness (git-ignored, `build_logs/nemochonk/`): `repeat.py` (one request N times on one server), `mtplane.py`, `mlcmp.py`, and in
`cpuexp/`: `ahead_wide.py`, `ahead_sim2.py`, `ahead_check.py` (overlap), `calib.py` (confidence against acceptance).

## 1. The bug

After every pass of the target the draft context first catches up: a small graph writes K and V of the accepted tokens into the draft
cache. Nothing waits for it, because it has no output. The first draft step follows at once, usually with a graph of another size in the
same compute buffer.

The hidden rows of the target are the only input that is written straight into that buffer on the card. The copy ran on the stream of
the *target* and was ordered after the work of that stream only. If the catch-up graph was still running, its input was overwritten and
wrong K/V rows stayed in the draft cache.

- Until R177 the scheduler waited for all devices before it laid a graph out anew, which hid this. R177 removed that wait on ROCm. Its reason ("device writes are
  ordered by the stream") does not hold for a write that comes from another context.
- The path without device handoff (`LLAMA_MTP_DEVICE_HANDOFF=0`) had the same gap: a blocking write through a stream of its own.
- The answers stayed valid, since the target checks every draft. But the drafts were worse, and other draft lengths give other batch
  shapes and so other last bits in the target: that is why the texts parted.

Confidences of the first three drafts after an 87-token prompt, Qwen3.8, the same request three times on one server:

| | request 1 | request 2 | request 3 |
| --- | --- | --- | --- |
| before | 1.000 0.527 0.650 | 1.000 0.573 0.981 | 1.000 0.598 0.982 |
| before, `GGML_SCHED_LAYOUT_NO_WAIT=0` | 1.000 0.598 0.982 | same | same |
| fixed | 1.000 0.598 0.982 | same | same |

It looked like a fault of the captured graphs: with `GGML_HIP_DISABLE_GRAPHS=1` all requests agreed. They agreed on the *wrong*
values, because an eager graph is slower to finish and always lost the race. Only a wait placed after the small graph showed the right side.

## 2. The fix

`ggml_backend_cuda_cpy_tensor_async`, two contexts on one card: if the destination stream still has work, the copy waits for it on the card. An idle
stream is only queried. Without the query the extra event cost Qwen4 1.5% (142.5 against 144.7 t/s on the same text).
The path without handoff waits for the destination before it writes.

Five tasks of 500 tokens, greedy, `mtplane.py` (Qwen) and `mtpacc.py` (NemoChonk):

| | before | fixed | texts of repeated runs |
| --- | ---: | ---: | --- |
| Qwen3.8, 98K | 61.1 | 61.2 | all equal (3 runs) |
| Qwen4 Q4 | 138.0 | 139.0 | all equal (4 runs) |
| NemoChonk, 32K | 76.3 | 78.1, 79.2 | 4 of 5 equal, see below |

NemoChonk: the edit task parted at character 582 in the second of two passes. The same task five times in a row gave five equal texts. Not followed
up: rare differences of this model have been RAM errors before (R185).

## 3. Overlapping cards: not built

R187 estimated about 100 t/s for NemoChonk if card 0 starts the next round on a guess while card 1 still works. **That estimate was wrong.** It took the
draft steps as free. They run on card 1, which is the slower half of the round already, and a guess only holds if the whole draft
and the token after it are right.

The simulation replays recorded draft chains (confidence and hit of every step, five tasks with one in Russian) with measured times per card. It
gives 137.0 t/s for today's Qwen4 round; measured are 138-139. Both sides use their best thresholds, scored on halves that were not used to choose them:

| | overlap against the best serial round |
| --- | ---: |
| Qwen4 Q4 | +13% (+5.6% on the whole record) |
| Qwen3.8 | +2.7% |
| NemoChonk, draft head on card 1 | +0.1% |
| NemoChonk, draft head and output matrix on card 0 (0.9 GB more there) | +11% |

None of this counts the cost of the change itself: a second copy of the recurrent state, two sets of expert requests, dropped
passes that still move experts. Not worth it for a change of that size.

**What the same simulation points to:** the time of a draft step. With free drafts a serial round gains 22% on NemoChonk, 35% on Qwen4 and 19%
on Qwen3.8. Most of a step is the output matrix.

## 4. Rejected: the draft length rule on Qwen

`LLAMA_MTP_DRAFT_COST` stops a draft when the next token is not worth its cost.

| | t/s | without |
| --- | ---: | ---: |
| Qwen4 Q4, up to 4 drafts, cost 0.15,0.15 | 134.3 | 138.0 |
| Qwen4 Q4, up to 6 drafts | 128.4 | 138.0 |
| Qwen4 Q4, up to 4 drafts, `LLAMA_KV_DECODE_PAD=1024` | 133.3 | 138.0 |
| Qwen3.8, up to 6 drafts, cost 0.10,0.15 | 62.1 | 61.1 |

On Qwen4 every draft width needs its own graphs, and they are built again whenever the pool of the sparse attention grows by 256 (about 7% of
the time with four widths). The KV step does not change that. On Qwen3.8 the difference is noise. The confidence means the same in all three models and in
Russian, so the table of R184 needs no variant per model or language.

## Next

1. A cheaper draft step without a smaller vocabulary: split the output matrix by rows over both cards. Both compute half of it at the same
   time and the host merges the two lists of best tokens. The result is exact. Estimated, not measured: about 6% with MTP on NemoChonk and
   Qwen3.8, 3-5% without.
2. The small operations around the linear attention: done in [R189](R189_nemochonk_small_ops.md).
