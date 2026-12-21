# D169: ngram v2 (2026-12-14)

Question: can ngram drafting be on by default for every model and lane, never slower than decoding without it
beyond noise and faster on agent-style edits? Step 1 (sections 1-5) measures where the time of an ngram draft goes,
compares the drafters already in the fork, and adds an offline simulator to try policies without the GPUs. The
answer is a new drafter, **ngram v2** (`--spec-type ngram-v2`, section 6), together with cheaper verification.
`ngram-mod` stays as in upstream (#19164, #24340), for comparison and for upstream compatibility.

Machine and lanes: AM4, two RX 9070 XT, `build-vulkan-gcc16`, two cards (`-dev Vulkan1,Vulkan0 -sm layer -ts 5,5`),
`-c 32768`, f8 KV, `-b 8192 -ub 1024`, `-np 1`, greedy chat without thinking. Models: Qwen4-35B-A3B UD-Q4_K_M
(MoE) and Qwen3.8-27B UD-Q4_K_M (dense). Task set: D165 S1, 8 edit tasks (a file from this repository comes
back whole with a small change) and 6 prose and code prompts.

## Tools

- `LLAMA_SPEC_STEP_LOG=<file>` (new, server, off by default): one CSV line per generation step of a slot. It
  records who drafted (`none`, `ngram-mod`, `draft-mtp`, ..., `replay`), the draft length, its length before the
  server's cap, the accepted count, the emitted tokens, a restore flag, and the times of the draft, the state
  checkpoint, the restore and the whole step. `common_speculative_last_draft_type` / `_n_raw` report the drafter.
- `build_logs/d169-ngram/`:
  - `run.py`: the S1 tasks with the step log. `D169_MODEL`, `D169_TAG`, `D169_ONLY`, `D169_EXTRA`; the plain
    variant also saves the prompt and output token ids.
  - `steps.py`: step-log summary and verify-cost table.
  - `sim.py`: offline simulator. With greedy sampling the output does not depend on the drafter, so a draft's
    accepted length is the common prefix with the real continuation, and the step times come from the measured
    cost table. It emulates ngram-mod exactly (dict instead of hash table) and adds a suffix matcher with a
    fixed or cost-aware draft length. Against the live runs it reproduces the accepted counts and overestimates
    speed on draft-heavy tasks by 5-10%.
  - `agree.py`: text agreement with plain decode.

## 1. The drafters as they are (Qwen4 Q4)

Tokens per second of decode time; "worst" is the slowest single task.

| Drafter | edit | prose | worst |
| --- | ---: | ---: | --- |
| none | 116.9 | 117.7 | 116.6 |
| ngram-mod (default 24/48/64) | 184.9 | 116.6 | ru_edit 91.7 |
| ngram-simple (12-token match, drafts up to 48) | 194.9 | 116.2 | ru_edit 79.9 |
| ngram-map-k | 125.1 | 116.4 | c_comment 94.7 |
| ngram-map-k4v | 128.4 | 115.7 | c_comment 109.4 |
| ngram-cache | 60.5 | 64.1 | ru_list 50.4 |
| MTP n2 | 192.3 | 148.3 | en_essay 119.6 |
| ngram-mod + MTP n2 | 215.3 | 147.2 | en_essay 118.7 |

- **ngram-cache** drafts short, mostly wrong tokens: rejected.
- **ngram-map-k(4v)** switches keys off after failures and then stops drafting: rejected.
- **ngram-simple** catches more on code (py_hints 222 vs 157, md_fix 494 vs 441) but loses more on the Russian
  typo fix.
- **ngram-mod** loses on ru_edit (-22%) and ru_list (-4.5%). Qwen3.8: 80.0 on the edits against 35.9, ru_edit
  33.7 against 36.1.
- **MTP n2** accepts almost every draft token on the copy tasks (py_hints 383/384, md_fix 468/468). Its limit
  there is the draft length of 2, not acceptance.

## 2. Where the time of a draft goes

Qwen4 Q4 without MTP, ngram-mod, from the step log and `LLAMA_SPEC_SERVER_PHASE_TIMING` with
`_MAX_ROWS=128`:

| Part | ms |
| --- | ---: |
| decode step, 1 row | 8.45 |
| state checkpoint before a draft (71 MiB to host) | 16 |
| verify of 65 rows, right after another one | 82-90 |
| verify of 65 rows, first after decode steps | 155-172 |
| restore after a partial accept (71 MiB from host) | 19 |
| re-verify of the accepted part (3-61 rows) | 37-73 |
| next 1-row step after that | 14-31 |
| host sampling of 65 rows (inside the verify) | 6-9 |

`GGML_SCHED_SPLIT_TIMING` shows the same GPU work (about 85 ms) for the first and the back-to-back 65-row verify.
The extra 70-80 ms is host time in `llama_context::process_ubatch` before the scheduler runs.

**Cause.** `LLAMA_TG_DROP_PP_SCHED`, on by default with `-np 1`, frees the prompt (PP) scheduler and its compute
buffers when decoding starts. `LLAMA_TG_SCHED_MAX_SEQ_TOKENS` is 16 for models with an MTP layer and 1 for
models without one. Every batch wider than that re-reserves the PP scheduler (about 70 ms), and the next decode
step releases it again. So every isolated ngram draft pays a full scheduler reserve. Models without an MTP layer
pay it even for a 2-token draft.

A rejected 64-token draft therefore cost about 170 ms on Qwen4 (20 decode steps) and emitted 2 tokens.

## 3. Verify cost by batch width

Qwen4 Q4, `LLAMA_TG_SCHED_MAX_SEQ_TOKENS=65`, fixed draft lengths (`--spec-ngram-mod-n-min = -n-max`) on
md_fix and py_hints. Back-to-back verifies, with host sampling:

| Rows | 1 | 16 | 32 | 48 | 64 | 65 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 8.47 | 31.3 | 41.8 | 58.4 | 65.6 | **90.7** |

- **Graph rebuild:** the first verify after decode steps costs about 5 ms more, and the step back to one row
  about 6 ms more.
- **The 65th row costs 25 ms.** The verify kernels work in 64-row tiles, so the 65th row adds a whole tile; the
  default `n_max` 64 (65 rows) sits just past that boundary. The MoE verify grows almost linearly with the
  width: 64 rows cost 7.7 decode steps.
- **Qwen3.8:** decode 27.9 ms, 64 rows 106.7 ms (3.8 decode steps), 65 rows about 150 ms. Its state checkpoint
  is 31 ms and the restore 37 ms (about 150 MiB), so a rejected draft spends 68 ms on state transfer alone.

## 4. Two settings, measured live

ngram-mod alone, Qwen4 Q4, four tasks:

| Setting | py_hints | md_fix | turn2_code | ru_edit |
| --- | ---: | ---: | ---: | ---: |
| default | 184.5 | 440.3 | 133.7 | 98.0 |
| `LLAMA_TG_DROP_PP_SCHED=0` (keep PP) | 201.3 | 440.8 | 141.1 | 102.9 |
| `LLAMA_TG_SCHED_MAX_SEQ_TOKENS=65` | 215.0 | 468.3 | 143.2 | 106.5 |
| TG 65 + n_max 63 | 236.5 | 569.1 | | |

(no draft: 117)

The last row is from the fixed-length runs: 63-token drafts against 64-token drafts, 569 vs 468 on md_fix and
236.5 vs 212.4 on py_hints.

Qwen3.8, 8 edit tasks:

| Setting | Edits | Slowest task |
| --- | ---: | --- |
| default ngram-mod | 80.0 | ru_edit 33.7 |
| TG 65 + n_max 63 | **90.0** (+12.5%) | ru_edit 38.3 |

No task is slower than plain decode (35.9) with TG 65 + n_max 63.

**Quality.** Texts equal plain decode as before:
- Qwen3.8: 8/8 in every variant.
- Qwen4 ngram-mod default: 12/14. The TG 65 and keep-PP runs: 3/4, the same turn2_code task that already
  differs with the default, split later. Fixed-length runs: 2/2.

## 5. Simulator: matcher, length policy, cheaper rollback

Edit tasks, tokens per second. The simulator is about 5-10% optimistic on draft-heavy tasks; compare within a
column. "now" uses the measured costs with TG 65. "device ckpt" replaces the host checkpoint and restore with
0.5 ms each. "no rebuild" also removes the graph rebuild on a width change.

Qwen4 Q4 (prose in brackets where it changes):

| Policy | now | device ckpt | device ckpt, no rebuild |
| --- | ---: | ---: | ---: |
| ngram-mod 24/48/64 | 211.7 | | |
| ngram-mod 24/48/63 | 226.7 | 244.6 | 250.9 |
| ngram-mod 16/48/63 | 224.3 | | |
| ngram-mod 12/48/63 | 209.0 | | |
| suffix >= 12, fixed 63 | 239.6 | | 283.2 |
| suffix >= 8, fixed 63 | 241.4 (prose 112.7) | | |
| suffix >= 8, cost-aware | 241.4 (prose 113.1) | | 296.6 (prose 116.9) |
| suffix >= 12, cost-aware | 239.6 | | 283.3 |

Qwen3.8 (edits only):

| Policy | now | device ckpt | device ckpt, no rebuild |
| --- | ---: | ---: | ---: |
| ngram-mod 24/48/63 | 92.2 | 98.7 | 100.8 |
| suffix >= 12, fixed 63 | 113.3 | 127.2 | 132.4 |
| suffix >= 8, cost-aware | 122.6 | 141.3 | 148.5 |

- The suffix matcher continues the longest earlier match of the last tokens verbatim. A shorter ngram-mod key
  instead collects more false chains. A suffix match of at least 12 tokens gives +6% on Qwen4 and +23% on
  Qwen3.8 over ngram-mod with the same costs, and no prose loss; 8 tokens gives more but loses about 4% on Qwen4
  prose.
- The cost-aware length (expected tokens per ms from the verify-cost table and an empirical survival curve of
  past drafts) only pays once a miss is cheap. With the host checkpoint a miss costs 35-68 ms of state transfer
  whatever the length, and the policy keeps drafting 63.
- **Device checkpoint.** The device-side state checkpoint is the largest single lever after the two settings.
  It turns the Russian typo fix into a gain: Qwen4 ru_edit 172 vs 116, Qwen3.8 84 vs 42 in the simulator.
- **Next to MTP** the ngram drafts are capped at `n_rs_seq` = 2-3 tokens. A device snapshot of the recurrent
  state would also be the rollback for long ngram drafts next to MTP. md_fix shows the size of that prize: 569
  with long ngram drafts alone against 234 with ngram-mod + MTP.

## Answer to step 1 and plan of step 2

There is room. Most of the loss is in what a draft costs, not in the matcher:
- the PP scheduler reserve on every isolated draft;
- the 65th row;
- 35-68 ms of state transfer per rejected draft;
- a graph rebuild on every width change;
- host sampling of the verify rows.

The two settings alone make Qwen3.8 never slower than plain on this set. Qwen4 still loses on ru_edit
(106.5 vs 117) and slightly on ru_list.

The plan of step 2 became ngram v2 (section 6). Every item must keep the README lanes unchanged (decode speed and
the VRAM peak of the desktop card), never lose to drafting off on the S1 set, and pass the text-agreement gate.

1. **v2.1, done (section 6):** `--spec-type ngram-v2`, the suffix matcher (match >= 12, per sequence), drafts of
   up to 63 tokens, verified on the TG scheduler without MTP. The VRAM of the 64-row TG graph at long context and
   the Qwen4 finding of section 7 are closed (section 8, D170).
2. **v2.2, done for Qwen4 (section 8):** the rollback stays on the device (replay), instead of the host
   serialization. Qwen3.8 (qwen35) has no replay path and keeps the host checkpoint.
3. **v2.3:** cost-aware draft length (pays only after v2.2).
4. **v2.4:** long ngram drafts next to MTP, with the snapshot as the rollback.
5. **v2.5:** graph slots for the decode and verify widths of the target; GPU argmax for greedy verify rows.
6. Then `serve.ps1` / `serve.sh` / GUI 2.0 switch their default from `ngram-mod` to `ngram-v2`.

## 6. ngram v2, first version (v2.1)

`--spec-type ngram-v2` (`common_speculative_impl_ngram_v2` in `common/speculative.cpp`):

- **Exact suffix matcher.** Every n_match-gram of the sequence (prompt plus accepted tokens) goes into a hash
  index of end positions with a chain of earlier ones. A lookup takes the last `n_match` tokens, the sampled one
  included. It compares up to 64 recent candidates token by token, so a hash collision never drafts, and keeps
  the longest match (up to 256 tokens).
- **Draft.** The continuation of that match, up to `n_max` tokens. A continuation that reaches the end of the
  history goes on from the draft itself: repeated lines and table rows.
- **Per sequence, no reset.** Nothing is shared between sequences or requests, and nothing is reset on low
  acceptance: a match is exact or absent. A new prompt rebuilds the index unless it extends the old one.
  The simulator gave the per-sequence history equal or better results than a history across requests: Qwen4
  243.7 vs 239.6, Qwen3.8 115.0 vs 113.3.
- **Options.** `--spec-ngram-v2-n-match` (default 12) and `--spec-ngram-v2-n-max` (default 63, a 64-row verify).
- **TG limit.** Without MTP, `common_context_params_to_llama` sets `LLAMA_TG_SCHED_MAX_SEQ_TOKENS` = n_max + 1,
  so every verify runs on the TG scheduler. An explicit value wins. Next to MTP nothing changes: the drafts are
  capped at `n_rs_seq` anyway.
- **ngram-mod is unchanged.**

**Speed.** Same lanes as section 1, edits and prose in tokens per second of decode time:

| Qwen4 Q4 | edit | prose | worst |
| --- | ---: | ---: | --- |
| none | 116.9 | 117.7 | |
| ngram-mod (default) | 184.9 | 116.6 | ru_edit 91.7 |
| ngram-mod, TG 64, n_max 63 | 219.9 | 117.1 | ru_edit 110.9 |
| **ngram-v2** | **248.3** | 118.2 | ru_edit 110.8 |
| MTP n2 | 192.3 | 148.3 | en_essay 119.6 |
| ngram-mod + MTP n2 | 215.3 | 147.2 | en_essay 118.7 |
| ngram-v2 + MTP n2 | 219.0 | 146.8 | en_essay 118.2 |

| Qwen3.8 Q4, 8 edits | edit | worst |
| --- | ---: | --- |
| none | 35.9 | |
| ngram-mod (default) | 80.0 | ru_edit 33.7 |
| ngram-mod, TG 65, n_max 63 | 90.0 | ru_edit 38.3 |
| **ngram-v2** | **111.4** | ru_edit **54.9** |

**Per-task speed.**

| Task | v2 Qwen4 | MTP n2 Qwen4 | v2 Qwen3.8 |
| --- | ---: | ---: | ---: |
| py_hints | 271 | 196 | 123 |
| c_comment | 303 | | |
| md_fix | 624 | | 332 |

- **v2 against ngram-mod:** +34% on Qwen4 and +39% on Qwen3.8.
- **The matcher alone,** at equal costs (against ngram-mod with TG 64 and n_max 63): +13% Qwen4, +24% Qwen3.8.
  The simulator predicted +7.5% and +25%.
- **Without MTP,** ngram-v2 on Qwen4 edits is faster than every MTP variant. On prose it stays at plain speed
  (no drafts), where MTP keeps its +26%.
- **Qwen3.8:** the Russian typo fix, a loss with ngram-mod, is now +52%. Qwen4 ru_edit is still -5%; the
  device-side rollback (v2.2) is the fix in the simulator.
- **Next to MTP** v2 equals ngram-mod (+1.7%), because the drafts are capped at 2 tokens. That is v2.4.
- **Acceptance:** Qwen4 3283 of 5040 draft tokens on the first verify, Qwen3.8 3234 of 4914. Every partial
  accept is re-verified (the FULL rollback).

**Texts.**

| Comparison | Equal |
| --- | --- |
| Qwen3.8 v2 vs plain | 8/8 |
| Qwen4 v2 + MTP vs MTP | 13/14 (same task as ngram-mod + MTP) |
| Qwen4 v2 vs plain with the same TG limit (prose) | 5/6, the one task where v2 drafted |
| Qwen4 v2 vs plain with the default TG limit | 6/14 |

The 6/14 is not caused by v2: plain decode with no drafts already gives other texts with
`LLAMA_TG_SCHED_MAX_SEQ_TOKENS=64`, and with `=1`. Section 7 explains it.

## 7. Qwen4 prompt logits depended on how the prompt was processed

Plain Qwen4 decode gave different texts with `LLAMA_TG_SCHED_MAX_SEQ_TOKENS=64` and `=1`, and even the
first-token logprobs of one prompt moved by up to 0.7 nats between requests. The cause was a Vulkan MoE
router fusion that depended on the memory allocation, on top of f16/bf16/q8 rounding that Qwen4 amplifies.
Both are fixed in [D170](D170_qwen4_vulkan_precision.md): every request now gives the same logprobs. The
text checks of v2 on Qwen4, repeated on that build, are in section 8.

## 8. Re-check on the D170 build, and v2.2: rollback on the device (2026-12-15)

**Re-check.** On the D170 build (deterministic router fusion, f32 accumulators for every model):
- Qwen4 v2 writes the plain text in 11 of 14 tasks (6 of 14 before D170). The other three part at near ties:
  two equal wordings, or the order of two lines.
- Plain decode with `LLAMA_TG_SCHED_MAX_SEQ_TOKENS=64` equals plain decode in 14 of 14.
- Speed, with the host checkpoint as before: 242.3 t/s on edits.

**What v2.2 replaces.** Without MTP, a hybrid target rolled a draft back with a host checkpoint of its recurrent
state (`FULL` seq_rm):
- before every draft: 16 ms to save it (Qwen4; Qwen3.8 31 ms);
- on a partial accept: 19 ms to restore it (Qwen3.8 37 ms), then a second verify of the accepted tokens.

**How.** qwen4exp already rolls MTP drafts back on the device by replay (D148, upstream #31669). The last
ubatch of 2..n_rs_seq+1 tokens stays pending: its delta-net inputs and conv columns are kept. A rollback drops
pending tokens, and the next ubatch replays the kept ones first. v2.2 sizes this for ngram v2:
- **API:** `llama_context_params.n_rs_seq_replay`, a rollback depth asked only from archs that roll back by
  replay (qwen4exp, unless `LLAMA_RS_REPLAY=0`); other archs ignore it.
- **common** sets it to the v2 `n_max` (63) when ngram-v2 runs without MTP. `LLAMA_NGRAM_V2_REPLAY=0` keeps the
  host checkpoint. `LLAMA_RS_SEQ_REPLAY=N` asks for the depth from any caller, e.g. llama-perplexity.
- **Server:** with `n_rs_seq` > 0 the slot is `PART_BOUNDED`. There is no checkpoint per draft, and a partial
  accept is a `seq_rm`.
- **Memory:** the RS buffer grows from 71 to 237 MiB (inputs and conv columns of 64 pending tokens).
- **Qwen3.8** (qwen35) has no replay path yet. Snapshot planes would hold a full state per token (64 of them),
  so it keeps the host checkpoint. (Superseded by section 14: it has the replay path since 2026-12-15.)

**Three fixes found by the measurements.**
1. **Decode tokens took the replay graph.** `llm_rs_rep_active` sent every ubatch of up to n_rs_seq + 1 tokens
   through it, and with 63 that is every decode token.
   - Cost: +1% per prose step (8.48 against 8.40 ms).
   - Fix: a decode token takes the replay graph only with kept tokens to replay. Otherwise the plain gdn op gives
     the same state.
   - Now: 8.402 ms, against 8.391 with the checkpoint and 8.365 without drafts (the matcher's host time).
2. **Prompt checkpoints tripled.** The server saves the recurrent state every 8192 prompt tokens and before the
   prompt tail, and with replay each save carried all 64 pending slots.
   - Size: 237 instead of 71 MiB per checkpoint. Up to 32 checkpoints would hold 7.5 GB of RAM.
   - Cost: -2.5% prompt reading at 59K tokens (3972-3994 against 4080-4089 t/s).
   - Fix: the state now carries only the live part of a replay row: the conv window plus the columns of the
     `rs_pend` pending tokens, and the same slots of the pending inputs. A row size of `UINT64_MAX` marks the new
     form. States of older builds, with whole rows, still load; an older build rejects a new state at its
     row-size check.
   - Now: checkpoints are 71.25 MiB again, and prompts read at 4125 / 4085 against 4131 / 4100 t/s without drafts.
3. **The first verify after a start (Qwen3.8).** With the f32 accumulators the first 64-row verify took 1.4 s
   instead of 0.19 s. Only the first one: a first-use cost of that width on Vulkan.
   - Fix: without MTP the server now runs one decode of the verify width at start
     (`LLAMA_VK_NGRAM_VERIFY_WARMUP=0` turns it off). It takes 172 ms.
   - Now: the first verify takes 176 ms.
   - Not found: what the remaining 1.2 s were. The warm-up decode is fast itself, so it is not a pipeline compile
     alone.

**Speed, S1, Qwen4 Q4** (tokens per second of decode time; edits are total tokens over total time, as in
section 6). Adjacent runs on one build:

| Qwen4 Q4 | edits | ru_edit | md_fix | prose |
| --- | ---: | ---: | ---: | ---: |
| none | 116.7 | 116.9 | 116.6 | 117.8 |
| v2, host checkpoint (`LLAMA_NGRAM_V2_REPLAY=0`) | 242.2 | 110.4 | 622 | 117.5 |
| **v2.2** | **280.3** | **136.3** | **790** | 117.8 |

- ru_edit went from -5% to +17% against decoding without drafts. No task is slower than plain.
- v2.2 against v2 with the checkpoint: +16% on edits.

**Long context.** The serve plan: 98K context, f8 KV, two cards, `-ts 22,20`. The prompt is
`vk_dispatch.inc`, 58.8K tokens. The task is a verbatim copy of one function (2355 tokens) with a comment
added (`build_logs/d169-ngram/ltest.py`).

| Variant | prompt t/s | decode t/s | VRAM peak, MiB per card | text |
| --- | ---: | ---: | --- | --- |
| none | 4080-4131 | 108.1-108.4 | 13035 / 12100 | verbatim |
| ngram-mod | 4081 | 326.0 | 13053 / 13086 | = none |
| v2, host checkpoint | 4046 | 638.6 | 13039 / 12105 | = none |
| **v2.2** | 4085-4125 | **773-777** | 13130 / 12151 | = none |

- The VRAM peaks are OS memory counters, read while the server ran (`vramwatch.ps1`). v2.2 holds 50-100 MiB
  more than plain and 3 GiB stay free.
- ngram-mod peaks higher on the second card: its 65-row verifies re-reserve the prompt scheduler.

**L3** (the README harness, serve plan with ngram-v2 in place of ngram-mod, answers checked; before fix 2):
- ngram-mod: prompt 4587 / 4566 t/s, decode 106.0-106.2 t/s;
- v2.2: prompt 4554 / 4580 t/s, decode 106.0-106.6 t/s;
- VRAM peak +102 / +55 MiB.

**Quality.**
- **Replay numerics.** llama-perplexity with `LLAMA_RS_SEQ_REPLAY=63` gives the same digits as without it
  against the f32 reference: ub 64, where every ubatch stays pending and the next one replays it, KLD 0.011261;
  ub 1: 0.005217.
- **Texts.** Qwen4 v2.2 writes the plain text in 10 of 14 tasks (v2 with the checkpoint 11 of 14).
  - The differences start at near ties: the wording of a comment or of a sentence, the order of two lines.
  - v2.2 and v2 with the checkpoint differ from each other because the checkpoint path verifies the accepted
    part a second time, in a narrower batch.
  - The long-context copy is verbatim and the same in all four variants.
- **Checkpoints** (`ckpt.py`, `slotsr.py`):
  - A compact checkpoint with nothing pending restores to bitwise the same probabilities and text as the same
    restore without replay.
  - A slot save, erase and restore with 4 pending tokens (an 82 MiB file) continues bitwise like the slot
    that was never saved.
- **Determinism.** `repeat.py` with v2: every request gives '#' -0.04432 / 'TCP' -3.9299.

**Qwen3.8** keeps the host checkpoint. Edits: 106.5 t/s against 35.9 without drafts. Its texts equal plain in
7 of 8 tasks. Before the f32 accumulators it read 111.4. The difference is turn2_code, which writes another
text since then and accepts less (59 against 70 t/s).

**Not measured:**
- MTP lanes after fix 1. With MTP (n_rs_seq 2) a decode token with nothing kept now takes the plain gdn op; the
  MTP verifies themselves are unchanged.
- ROCm and the one-card plans.

**Next:**
- v2.3: cost-aware draft length;
- v2.4: long drafts next to MTP, which now has a 63-token replay rollback to use on Qwen4;
- a replay path for qwen35, so that Qwen3.8 loses its host checkpoint too (done, section 14);
- then the serve and GUI default.

## 9. ngram next to MTP (2026-12-15)

The goal is ngram always on, with MTP wherever it fits. Next to MTP the ngram drafts are capped at the MTP
rollback depth (Qwen4 2 tokens, Qwen3.8 3), and v2.2 is not used: the rollback stays the one of MTP.

**Speed, S1** (t/s, one build; the second prose figure is the run in reversed order, see below):

| Qwen4 Q4 | edits | prose |
| --- | ---: | ---: |
| MTP n2 | 190.6 | 152.5 / 151.7 |
| ngram-mod + MTP | 212.6 | 151.0 |
| **ngram-v2 + MTP** | **217.5** | 150.8 / **152.8** |
| ngram-v2 alone (section 8) | 280.3 | 117.8 |

| Qwen3.8 Q4_K_M | edits | prose |
| --- | ---: | ---: |
| MTP n3 | 81.2 | 65.0 / 64.7 |
| ngram-mod + MTP | 100.7 | 63.7 |
| **ngram-v2 + MTP** | **104.2** | 63.5 / **65.0** |
| ngram-v2 alone (section 8) | 106.5 | |

- **Edits:** ngram on top of MTP gives Qwen4 +14% (ngram-mod +12%) and Qwen3.8 +28% (ngram-mod +24%).
- **Prose: no cost.**
  - The first series ran MTP first and both ngram variants after it, about 10 minutes of continuous load.
    Their prose came out 1-2% lower, and the MTP draft step 0.13 ms (Qwen4) and 0.64 ms (Qwen3.8) longer.
  - In reversed order (ngram-v2 + MTP first, then MTP) the prose is equal: Qwen4 152.8 against 151.7,
    Qwen3.8 65.0 against 64.7, MTP draft step 9.23 against 9.25 ms. The difference came from the run order.
  - On prose ngram drafts almost nothing: only Qwen4 ru_list, 16 drafts, all accepted. Its lookup takes
    1.2 us per step (the drafter statistics at `-lv 4`).
- **Texts:** ngram + MTP writes the MTP text in 14 of 14 tasks on both models, with either ngram.

**L3** (`serve -Mtp` plan, 64K prompt, 98K context, f8 KV, two cards, answers correct):

| Model, ngram | `-ts` | prompt t/s | decode t/s | VRAM peak, MiB per card |
| --- | --- | ---: | ---: | --- |
| Qwen4, ngram-mod | 23,19 | 4570 | 143.0 | 13585 / 12362 |
| Qwen4, ngram-v2 | 23,19 | 4574 | 142.5 | 13585 / 12362 |
| Qwen3.8, ngram-v2 | plan | 1566 | 56.9 | 11346 / 12520 |
| Qwen3.8, ngram-mod | plan | 1564 | 56.5 | 11346 / 12518 |

- Qwen4 needed a fixed split for a fair pair. The plan depends on the free VRAM at start, and in the first pair
  it gave ngram-mod 22,20 and ngram-v2 23,19 (one layer, 512 MiB, on the other card).
- Side finding, one run, not followed up: with 22,20 Qwen4 read 4658 t/s at 141.9 decode, with a peak of
  13070 / 12905 MiB. (2026-12-20: the current plan picks 22,20 itself and reads 4905 t/s at L3, D168, last
  section.)

**Conclusion.** Next to MTP, ngram-v2 costs nothing on prose, writes the MTP text, uses the same VRAM, and
beats ngram-mod on edits (+2.3% Qwen4, +3.5% Qwen3.8). Its long drafts stay capped there, though: Qwen4 edits
217.5 with MTP against 280.3 without it. Long ngram drafts next to MTP are v2.4.

## 10. v2.4: long ngram drafts next to MTP (2026-12-15)

Qwen4 only: its rollback is the replay of section 8, so a 63-token draft costs no host copy. Qwen3.8 (qwen35)
keeps the MTP depth of 3 until it has a replay path (it got one in section 14, same day).

**What changed:**
1. **Depth.** ngram-v2 asks for a rollback of n_max (63) also next to MTP (`common.cpp`). qwen4exp raises
   n_rs_seq to it, and the server caps the drafts there. MTP still drafts its own n_max (2). The MTP draft
   context gets no replay depth. Archs without replay ignore the request.
2. **TG limit.** A target whose rollback was raised this way takes n_rs_seq + 1 (64) as its TG limit. Its MTP
   context takes the limit of its target, because its catch-up decodes the same batches. This is done in
   `llama-context`, not with the process-wide `LLAMA_TG_SCHED_MAX_SEQ_TOKENS`, which would widen every context.
3. **Parked graphs.** Each switch between the 64-row verify and the decode width rebuilt and re-split the target
   graph: build 1.5 ms plus allocation 5.4 ms, on both sides of a wide draft. The MTP step right after a wide
   verify took 21.9 ms instead of 14.7.
   - Such a target now keeps two parked TG graphs (`LLAMA_TG_GRAPH_SLOTS_TARGET`, D148 slots). Three since
     2026-12-18: the v2.3 re-anchor adds a 32-row verify, so four graphs rotate without MTP (R173 §3m).
   - Next to MTP two graphs alternate (the 3-row verify always takes the replay path). One slot already gave
     14.8 ms there.
   - Without MTP three graphs rotate: the 64-row verify, the decode that replays the kept tokens after a partial
     accept, and the plain decode. With one slot the LRU evicted each in turn. With two, the first decode after a
     wide verify takes 12.9 ms instead of 16.5.
4. **Warm-ups.** The MTP verify widths stay at the MTP depth (1..3), and ngram gets its single width of 64
   (90 ms). Before, n_warm came from the largest draft and would have warmed 64 widths.
5. **Agreement of equal matches.** When several matches are as long as the best one, the draft stops at the first
   token where their continuations differ: a numbered list, table rows, code with indices. Before this, Qwen4
   writing ten numbered lines ran at 152 t/s with v2.4 + MTP against 196 with MTP alone. Every line verified
   64 rows for the few tokens before the next number (137 of 716 drafted tokens accepted). Now it runs at 195 t/s,
   with the same text as plain and MTP (`stage24.py`).
6. **NextN staging.** When the staging buffer grew mid-decode, it dropped row 0, which holds the pending MTP
   continuation. A verify wider than every earlier batch did that. The draft context then cached a garbage hidden
   state at that position: the text stays correct, only the MTP acceptance suffers. Growing now keeps the valid
   rows (`LLAMA_MTP_DEVICE_HANDOFF_TRACE` prints `kept=1`). In practice the ngram warm-up already allocates
   65 rows at start, so this is a safety net.

**Speed, S1, Qwen4 Q4** (t/s):

| Variant | Edits mean | Edits total | Prose |
| --- | ---: | ---: | ---: |
| plain | 117.1 | 117.1 | 117.9 |
| MTP n2 | 191.0 | 190.8 | 152.0 |
| ngram-v2 + MTP, capped (section 9) | 216.8 | 217.5 | 150.8 |
| **ngram-v2 + MTP, v2.4** | **407.2** | **383.9** | **153.6** |
| ngram-v2 alone, v2.2 (section 8) | 332.4 | 280.3 | 117.8 |
| ngram-v2 alone, now | 337.6 | 288.1 | 117.4 |

- **Edits:** v2.4 doubles MTP (+101%). md_fix reaches 800 against 194.6.
- **ru_edit** is a draw: 191.6 against 190.3. Its long drafts accept about 11 of 63 tokens. Each costs a 64-row
  verify (62 ms against 14.7 ms for an MTP step), which comes out even at those lengths. A cost-aware length
  was planned for v2.3; section 11 shows that it would not help, and that re-anchoring does.
- The intermediate builds measured 409.0 / 388.1 (one parked graph, no agreement rule) and 408.8 / 388.0 (two
  parked graphs).
- **Texts:**
  - v2.4 + MTP equals MTP in 13 of 14 tasks. At turn2_code@403 it writes the plain text.
  - Against plain, every edit task matches except c_comment@1039 and ps_param@1609, where it writes the MTP text.
  - Each divergence falls on the plain or the MTP branch of a known near-tie, split by the verify width.
  - ngram-v2 alone writes the v2.2 texts (14 of 14) until the agreement rule. After it, ps_param@1622 takes the
    plain branch (13 of 14).

**Long context** (`ltest.py`: 59K-token prompt, the function copied verbatim, 2356 tokens, 98K context;
`-ts 23,19` with MTP):

| Variant | t/s | VRAM peak, MiB per card |
| --- | ---: | --- |
| ngram-mod + MTP | 198.5 | 13544 / 12285 |
| **ngram-v2 + MTP, v2.4** | **796.2** / 796.7 | 13652 / 12351 |
| same, parked graphs off | 804.6 | 13648 / 12351 |
| ngram-v2 alone | 767.4 / 771.9 | 13134 / 12114 |
| ngram-v2 alone, v2.2 (section 8) | 773-777 | 13130 / 12151 |

- Every text equals plain and the copy is verbatim.
- The parked graphs cost 16 MiB here and do not help, because the wide verifies follow each other.

**L3 `-Mtp`** (64K prompt, 98K context, `-ts 23,19`, answers correct):

| Variant | Prompt t/s | Decode t/s | VRAM peak, MiB per card |
| --- | ---: | ---: | --- |
| ngram-mod + MTP | 4576.6 | 143.5 | 13585 / 12362 |
| **ngram-v2 + MTP, v2.4** | **4628.8** | **142.5** | 13693 / 12498 |
| same, parked graphs off | 4556.3 | 142.6 | 13688 / 12495 |

- v2.4 takes +108 / +136 MiB. The RS buffer at depth 63 accounts for most of it (237 against 79 MiB, over both
  cards), the 64-row TG reservation for the rest. The parked graphs add about 5 MiB.
- Prompt reading is within run noise.

**Qwen3.8** is unchanged: n_rs_seq 3, TG limit 16, MTP warm-up 1..4, no ngram warm-up.
- ngram-v2 + MTP: edits 104.0 / 104.8 (section 9: 104.2), texts equal MTP in 14 of 14.
- ngram-v2 alone gains from the agreement rule: 126.1 / 108.7 against 124.5 / 106.5, same texts in 8 of 8.

**en_math slowdown: the keepalive window (fixed).** In 3 of about 9 S1 runs without MTP and with a TG limit
of 64, en_math decoded at 10.8 ms per step instead of 8.45 (`plaintg64_plain`, `d170r_v2`, `v24b_v2`). It never
happened with MTP, and no other prose task was affected.
- **Trigger.** en_math is the only prose prompt over 64 tokens (79), so the only one that rebuilds the freed PP
  scheduler after TG-only prompts. Its prompt phase takes ~195 ms, of which ~85 ms of host work runs without any
  graph.
- **Reproduction.** `enm_loop.py` runs one server over the four short prose prompts in a loop (120 tokens,
  20 rounds). Only en_math slows down: 3 and 5 of 20 tasks with the per-split synchronized trace
  (`GGML_SCHED_SPLIT_TIMING(_SYNC)`), from the first decode step for 47-134 tokens, and then recovering by itself.
  Without the trace it is rarer.
- **Where.** Only the output card. Its decode split (the second half of the layers plus the head) takes 6.6 ms
  instead of 4.3. The first card, the copies and the host are unchanged (`pertask.py`, `splitcmp.py`).
- **Not memory.** The OS counters of the process (`gpumem.ps1` every 100 ms, `memalign.py`) show no move to
  shared memory, and the same profile in slow and normal requests.
- **Not measurable per op.** The Vulkan perf logger slows every step to 19 ms and hides the effect.
- **Cause: the keepalive restarting.** Its 50 ms window ran out during the ~85 ms gap, and the keepalive
  restarted with the prompt graph. Slow en_math tasks out of 20:

  | Keepalive (D146) | Slow out of 20 | Prose t/s |
  | --- | ---: | --- |
  | window 50 ms | 3 / 5 | 113.6-113.8 |
  | window 2000 ms | 0 | 113.3-113.8 |
  | off | 0 | 110.0-110.5 |

  The default window is now 2000 ms (`vk_keepalive.inc`; `GGML_VK_KEEPALIVE_WINDOW_MS` still overrides it).
  Continuous decode never leaves a 50 ms gap and is unchanged. Why only the output card, and why a restart
  rather than a steady state, is not established: the GPU clocks cannot be read here without disturbing decode.
- **Check of the new default:**
  - the reproducing loop: 0 of 20;
  - Qwen4 S1 ngram-v2 alone: 338.0 / 288.3, prose 117.6, en_math 116.5, no slow stretch, texts 14 of 14;
  - Qwen3.8 S1 MTP n3: 82.3 / 81.2, prose 65.0 (before 81.9 / 80.8 / 64.6), texts 14 of 14.
- **ROCm** has the same 50 ms window (`GGML_HIP_KEEPALIVE_WINDOW_MS`); it is not changed because nothing was
  measured there.
- **The clock trace (2026-12-20, DEFERRED §4): the output card drops its graphics clock.** A small ADLX tool
  (`build_logs/deferred-1220/clocktrace/`, built against the AMD ADLX SDK) reads the graphics and VRAM clock
  and the usage of both cards from the driver, every 100 ms, in its own process. ADLX is started before the
  server and stopped after it exits (`clock_enm.ps1`). The loop above with the old 50 ms window, stock voltage:

  | Run | prose t/s, median | slow en_math out of 20 |
  | --- | ---: | --- |
  | with the trace | 108.4 | 2 (102.9, 102.2 against 107.6) |
  | without the trace | 108.4 | 0 (lowest 104.6 against 107.8) |

  - The trace costs nothing: the prose medians are equal.
  - **Only the slow requests show a low clock, and only on the output card.** In both slow en_math requests
    the card with the head (the one with the higher usage, gpu1) reported 2148 and 2126 MHz. The first card
    kept 2604-2668 MHz. In the 18 normal en_math requests and all prose after the warm-up, both cards stayed at
    2600-2710 MHz (`clock_minclk.py`, `clock_timeline.py`).
  - **The limit of this view:** the driver refreshes these values about once a second, so one sample covers
    most of a 1.1 s request. It shows that the clock fell, not when within the request or for how long.
  - So the slowdown of section 10 is a power-state decision of the driver. After the keepalive restart, the
    output card ran its decode at a lower clock, while the first card did not. Why the driver treats the two
    cards differently stays open: the output card's share of each token differs (the head, the sampling
    readback), and that is as far as the trace can see. The 2000 ms window, the default since section 10,
    leaves no restart in continuous use. The effect is milder now: -5% for the whole request, against
    10.8 instead of 8.45 ms per step over part of it on 2026-12-15.

  Artifacts: `build_logs/deferred-1220/` `clock_enm.ps1`, `clock_ana.py`, `clock_minclk.py`,
  `clock_timeline.py`, `clock/clk50.csv`, `clock/list.txt`; `build_logs/d169-ngram/enm_clk50*`.
- **Side observation, followed up on 2026-12-15 (not a leak).** In the same loop the dedicated memory of the
  process grew by about 2.4 MiB per request on one card and 1.3 MiB on the other (+184 / +100 MiB over 80
  requests; `gpumem_ss3.csv`). With `GGML_VK_MEM_REPORT` the backend's own accounting is flat: every request
  allocates and frees the same four buffers (73, 105, 235 and 239 MiB - the prompt scheduler that
  `LLAMA_TG_DROP_PP_SCHED` frees during decode and re-reserves for each prompt), 61-62 times in 60 requests,
  and the totals return to 11650 / 11656 MiB each time. So the growth is the driver keeping freed device
  memory mapped to the process, not the backend holding anything:
  - `LLAMA_TG_DROP_PP_SCHED=0` (no free, no re-reserve) keeps the OS counters flat at 11902-11910 / 12030-12050
    MiB for the whole run (`gpumem_drop0.csv` against `gpumem_drop1.csv`);
  - with the default the growth saturates: over 300 requests (`gpumem_long.csv`) it reaches 11945-11954 MiB
    after about 100 and stays there - about +230 MiB over the first request, the size of one such cycle;
  - decode speed is unchanged across the run (116.1-117.3 t/s at request 1 and 150) and nothing moves to
    shared memory.

**Not measured:** ROCm, the one-card plans, `-np` above 1.

**Next:**
- v2.3: cost-aware draft length (ru_edit); it became re-anchoring, see section 11;
- a replay path for qwen35, so Qwen3.8 gets v2.4 (done, section 14);
- the serve and GUI default (ngram-mod -> ngram-v2).

Artifacts: `build_logs/d169-ngram/`:
- section 10 tags: `v24q_`, `v24t_`, `v24s_`, `v24a_`, `v24b_`, `v24c_`, `v24r*_`, `q38v24_`, `q38v24c_`,
  `ltest_mtp*`, `vram_lt_*`, `vram_lt2_*`, `vram_v24l*`, `stage24_*`; L3 runs in
  `build_logs/d147-iq4xs/d162_v24l*`; tools `mix24.py` (drafter mix per task), `after24.py` / `after24n.py`
  (step cost by distance from a wide verify), `tstep.py`, `findslow.py`, `stage24.py`;
- section 10 en_math: tags `enm_*`, `steps_enm_*`, `gpumem_ss3.csv`, `ka2k_`, `q38ka2k_`; tools `enm_loop.py`
  (one server, prompts in a loop; waits for the async server log to drain before stopping it), `slowrun.py`,
  `edges.py`, `splitsync.py`, `pertask.py`, `splitcmp.py`, `perfops.py`, `gpumem.ps1`, `memalign.py`. The ubatch
  trace (`LLAMA_UBATCH_TIMING`) now also prints the graph's split count;
- speed and texts: `*.json`, `steps_*.csv`, `*.server.log`, `tokens_*.json`, `cost_*.json`, `q4_*.txt`;
- section 9 tags: `d173_`, `q38d173_`, `q4ord_`, `q38ord_`, `dbg_`, `vram_l3mtp_*`; L3 runs in
  `build_logs/d147-iq4xs/d162_d173*`; tool `srcmix.py` (drafter mix per task);
- section 8 tags: `d170_`, `d170tg64_`, `d170r_`, `d171_`, `d171ck_`, `d172_`, `q38d172_`, `q38d173_`, and
  `ltest_*`, `vram_*`, `ckpt_*`, `slotsr_*`;
- section 8 tools: `summ.py`, `vstep.py`, `ltest.py`, `lcheck.py`, `ckpt.py`, `slotsr.py`, `vramwatch.ps1`;
- the tools of section 7 are listed in D170.

## 11. v2.3: re-anchoring after an edit (2026-12-15)

**Problem.** In v2.4, ru_edit was the only edit task where ngram did not beat MTP: 191.6 against 190.3 t/s next to
MTP, and 141.9 alone. The task: "Исправь в этом тексте только опечатки и верни его целиком", a 90-word paragraph with five typos
(состовляет, используеться, помещатся, длиного, квантованый).
- At each typo the draft copied from the input is rejected, and the model writes the corrected word.
- The 12-gram matcher finds the input again only after 12 new tokens. A Russian word is 3-5 tokens, so after
  every correction about three words were drafted by MTP, or decoded one by one without it.
- The same gap follows every local edit in the other tasks: a renamed identifier, an added comment, an added
  parameter.
- The cost-aware draft length planned in section 10 does not address it. Rounding the drafts down to 7 / 15 / 31 /
  63 rows changes nothing in the simulation (edits 444.6, ru_edit 191.4). An n_max of 31 helps ru_edit (227) but
  costs md_fix 869 -> 686 and the edit mean 445 -> 418.

**Design** (`common_speculative_impl_ngram_v2`, `common/speculative.cpp`):
1. **Pointer.** The drafter remembers where in the history each of its drafts was copied from. `accept()` sets
   a pointer to the input position of the first rejected token when both hold:
   - the target rejected the draft partway;
   - that token lies in the input, that is, in the prompt given to `begin()`.

   A fully accepted draft, or a draft copied from the generated text, clears the pointer. Steps drafted by MTP
   (`is_other`) leave it as it is.
2. **Re-anchoring.** It applies when the 12-gram matcher finds nothing and fewer than 48 tokens have passed since
   the rejection (`RE_GIVE`). The drafter then looks for its last 2 tokens (`RE_K`: the last committed token and
   `id_last`) in the input, from the pointer to 16 tokens after it (`RE_WIN`). It drafts 31 tokens (`RE_LEN`)
   from the first match.
   - The search starts at the rejected token itself, so the drafter also finds the input again after an
     insertion or a deletion.
   - Thirty-one tokens make a 32-row verify (42.8 ms against 66.7 for 64 rows). Next to MTP, the 3-row MTP verify,
     the 64-row draft and the 32-row draft use three TG graphs: the one in use plus the two parked graphs of
     section 10.
3. **Input only.** A list the model writes itself (the weeks of a plan in ru_list) repeats with other numbers.
   Re-anchoring there drafted the wrong numbers: ru_list fell from 171 to 145 in the simulation.
4. **Switch.** `LLAMA_NGRAM_V2_REANCHOR=0` turns it off. The 12-gram matcher, its agreement rule and the replay
   rollback are unchanged.

**Simulation** (`sim24.py`, S1 Qwen4 greedy texts, MTP modelled per task; t/s):

| Policy, next to MTP | Edits mean | Prose | ru_edit | py_rename | json_add | turn2_code | ru_list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2.4 | 445.1 | 154.2 | 191.4 | 433.4 | 422.8 | 304.1 | 171.0 |
| **re-anchor: window 16, 2 tokens, 31 drafted, input only** | **486.6** | **154.2** | **273.2** | **541.9** | 422.8 | 321.8 | 171.0 |
| same, any source | 485.5 | 149.9 | 273.2 | 544.0 | 412.3 | 321.8 | 145.2 |
| 63 drafted | 473.3 | 154.2 | 236.6 | 494.2 | 422.8 | 292.1 | 171.0 |
| 15 drafted | 464.5 | 154.2 | 218.5 | 471.2 | 422.8 | 337.7 | 171.0 |
| 1-token anchor | 467.6 | 154.2 | 273.2 | 541.9 | 384.8 | 240.5 | 171.0 |
| 3-token anchor | 483.9 | 154.2 | 266.6 | 509.9 | 422.8 | 314.8 | 171.0 |

- Windows of 8 and 32 tokens give 488.3 and 487.6.
- A give-up distance of 16 or 128 tokens gives 484.2 and 486.9.
- A 1-token anchor is found too easily (a space, a comma), and its drafts are rejected.
- Without MTP (`NOMTP=1`), the chosen policy gives:
  - edits 360.9 -> 420.5;
  - ru_edit 141.7 -> 250.6;
  - json_add 323.2 -> 310.8 (-4%). There, a failed re-anchored draft costs a 32-row verify instead of an 8.4 ms
    decode step.

**Speed, S1, Qwen4 Q4** (t/s, edits mean / total, then per task):

| Variant | Edits | Prose | ru_edit | py_hints | py_rename | c_comment | json_add | ps_param | md_fix | turn2_code |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MTP n2 | 191.0 / 190.8 | 152.0 | 190.3 | 193.4 | 195.7 | 192.2 | 194.3 | 186.6 | 194.6 | 180.6 |
| ngram-v2 + MTP, v2.4 | 407.2 / 383.9 | 153.6 | 191.6 | 430.3 | 414.7 | 464.3 | 390.4 | 276.2 | 800.0 | 290.0 |
| **ngram-v2 + MTP, v2.3** | **448.0 / 433.4** | **153.8** | **275.4** | 485.9 | 510.5 | 499.6 | 389.4 | 315.3 | 799.3 | 308.5 |
| ngram-v2 alone, v2.4 | 337.6 / 288.1 | 117.4 | 141.9 | 358.1 | 328.9 | 391.8 | 311.3 | 222.8 | 778.0 | 168.2 |
| **ngram-v2 alone, v2.3** | **390.9 / 357.1** | **117.4** | **255.8** | 436.6 | 440.5 | 441.8 | 299.8 | 230.9 | 780.6 | 241.6 |

- **ru_edit** next to MTP: 191.6 -> 275.4 (+44%), 1.45x MTP alone. Alone: 141.9 -> 255.8 (+80%). The short runs
  before S1 gave 267.7 and 255.4; the simulation, 273.2 and 250.6.
- **Edits:** next to MTP 407.2 / 383.9 -> 448.0 / 433.4 (+10% / +13%). Alone 337.6 / 288.1 -> 390.9 / 357.1.
- **json_add** alone loses 3.7%, as simulated. Next to MTP it is unchanged.
- **Prose** is unchanged: its prompts are too short to copy from.
- **Numbered list** (`stage24.py`, ngram-v2 + MTP): 195.7 t/s against 195 for v2.4, with the same text.
- **Step cost.** The decode right after a partly accepted draft replays the kept tokens: about 11 ms instead of
  8.4 for a 32-row draft (section 8). The table above already includes that cost.

**Texts** (greedy; checked with `agree.py` and `divshow.py`):
- ngram-v2 + MTP equals v2.4 in 12 of 14 tasks:
  - **ps_param@1553:** a third wording of the sentence after the code. The code is identical.
  - **turn2_code:** at 403 it now takes the MTP branch (the order of `args = sys.argv[1:]` and
    `sort_by_size = False`). At 566 it takes the branch ngram-v2 alone took in v2.4 (the order of `rows = []` and
    `total = 0`).
- ngram-v2 alone equals v2.4 in 11 of 14 tasks:
  - c_comment@1056 now writes the MTP text;
  - ps_param@1609 writes the MTP text;
  - turn2_code@403 is the same order split as above.
- ru_edit is identical to plain and MTP in every variant. All five typos are fixed. The model also replaces the
  two hyphens with dashes, as plain does.
- Every divergence is a near-tie between two orders of independent lines or two wordings of a sentence. Each
  one was already written by plain, MTP or v2.4 at the same position.

**Long context** (`ltest.py`, as in section 10):

| Variant | t/s | VRAM peak, MiB per card |
| --- | ---: | --- |
| ngram-v2 + MTP | 794.7 | 13652 / 12351 |
| ngram-v2 alone | 771.7 | 13138 / 12122 |

- Speed and VRAM are those of v2.4.
- The texts equal plain, and the copy is verbatim.
- Re-anchoring adds no device memory: it keeps a few integers per sequence.

**Qwen3.8** (edit tasks, t/s):
- **ngram-v2 alone** (host checkpoint, drafts up to 63):
  - edits 126.1 / 108.7 -> 146.2 / 129.3;
  - ru_edit 54.2 -> 81.2;
  - json_add 103.1 -> 100.1;
  - its eight texts now all equal plain (`q38d172_plain`). turn2_code@1120 used to take the other branch.
- **ngram-v2 + MTP n3** (drafts capped at the MTP depth):
  - edits 103.9 / 104.8 -> 104.7 / 105.5;
  - ru_edit 96.9 -> 98.5;
  - texts 8 of 8 equal.

  Long re-anchored drafts need the qwen35 replay path, as in v2.4.

**Next:**
- a replay path for qwen35 (Qwen3.8 v2.4 and v2.3 next to MTP) - done, section 14;
- ROCm (keepalive window, verify costs).

## 12. The default, the two-card plan and the README runs (2026-12-15)

**Default.** `serve.ps1`, `serve.sh` and GUI 2.0 now start with `ngram-v2` where they started with
`ngram-mod`; `--spec-type ngram-mod` still selects the old drafter. The GUI has both modes and both
next to MTP (`ngram-v2`, `ngram-v2-mtp`, `ngram-mod`, `ngram-mtp`), and `ngram-v2` is its default.
The exceptions are unchanged: with expert layers in RAM or on disk and no MTP the drafts are off, and
next to MTP with experts in RAM they are capped at the MTP depth (`--spec-ngram-v2-n-max`).

**Its memory in the plan.** ngram-v2 costs about 140 MiB per card on Qwen4 (the replay buffer at depth
63, section 10) and about 100 MiB on a dense model without MTP. `Card-Need` and the dense budget now
count it. If that is what moves layers or the KV cache to RAM, the scripts drop the drafts instead and
say so.

**The last card must stay inside the WDDM budget.** Q6 at 98K on two cards read an 8K prompt at
1708-4805 t/s from run to run, with identical memory counters (15,344 / 15,724 MiB, 305 MiB past the
15,419 MiB budget on the card that holds the output layer). The 12-14 plan did not have that problem:
it left 21 layers on the first card and 19 + the output on the last (15,745 / 14,861), and the card
326 MiB past the budget was the first one. The planner balanced both cards instead after D168 and put
the overflow on the output card, where the logits and the output buffers come on top of what it counts.

- `serve.ps1` now gives the last card `min(limit, free + 60)` and keeps `total - 350` for the first
  one; equal cards keep the listed order, so a tie leaves the lighter part on the lower-numbered card
  (D168 measured the same split 4x slower with the output layer on the card that also holds a desktop).
- Q6 at 98K is planned as 21 / 19 + output again and reads 4771 / 4390 t/s (8K / 64K).
- Q4 with MTP is planned as `-ts 23,19`, the split the L3 comparisons of sections 9-11 fixed by hand.
- An A/B against `GGML_VK_MM_F32ACC=0` looked like a 26% prefill cost of the f32 accumulators at first;
  it was this lottery. The variable is a no-op for Qwen4, whose nodes ask for f32 themselves
  (`llama_qwen4_prec_f32`), and the same plan with a 64K context (peak 15,480) reads 4828 / 4708 t/s.

**README runs** (`build_logs/d169-ngram/final_readme*.ps1`, one run per cell, the serve plans with
their defaults, answers correct in every run):

| Plan | 8K prompt | 64K prompt |
| --- | ---: | ---: |
| 2 cards, Q6 | 4771 / 106.6 | 4390 / 102.3 |
| 2 cards, Q4 | 4889 / 109.5 | 4763 / 106.2 |
| 2 cards, Q4 + MTP | 4709 / 128.6 | 4647 / 138.0 |
| 2 cards, Qwen3.8 Q4_K_M | 1837 / 34.3 | 1478 / 30.4 |
| 2 cards, Qwen3.8 + MTP | 1856 / 57.0 | 1549 / 62.3 |
| 1 card, Q6 (34 expert layers in RAM) | 1807 / 56.9 | 1980 / 60.6 |
| 1 card, Q4 (29 expert layers in RAM) | 2362 / 73.6 | 2582 / 71.0 |
| 1 card, Qwen3.8 IQ4_XS, 48K context | 1207 / 33.3 | 31K: 1085 / 36.3 |
| 1 card, Qwen3.8 + MTP, q4_0 KV | 1119 / 60.6 | 31K: 921 / 61.0 |

- **Card tuning.** Both cards ran with the Radeon Software tuning of this machine: -90 mV on the voltage
  curve and a raised clock limit. It is not part of any change in this note, and it is worth about 5% here
  (D168 measured Qwen3.8 at 64K: 1541 / 27.4 t/s with it, ~1460 / 26.2 without). Windows drops it on a
  reboot, so a run right after one lands a few percent lower. Every A/B pair in sections 6-11 was measured
  inside one session, so the comparisons are unaffected; the absolute numbers of this table are not.
- The one-card Qwen3.8 rows run at levels 1 and 2: their plan gives a 48K context, and level 3 needs 98K.
- The synthetic prompts have nothing to copy, so the drafts change nothing in this table; the edit
  tasks of section 11 are what ngram-v2 is for.
- Logs: `final_readme.log`, `final_readme2.log`, `final_readme3.log`; `ctx64_q6.log` and `f32off_q6.log`
  hold the two probes of the paragraph above.

## 13. More than one slot (2026-12-15)

Section 10 left `-np` above 1 unmeasured. `np2.py` runs the eight edit tasks of S1 on a server with two
slots, first in concurrent pairs and then one at a time, and compares both against the one-slot run.

**ngram v2 next to MTP answered 500 to half the concurrent requests.**

| Variant, 2 slots | concurrent | one at a time |
| --- | --- | --- |
| MTP alone | 8/8 answered | 8/8 |
| ngram-mod + MTP | 8/8 | 8/8 |
| ngram-v2, no MTP | 8/8 | 8/8 |
| **ngram-v2 + MTP** | **4/8**, the rest `Invalid input batch` | 8/8 |
| ngram-v2 + MTP, drafts capped at 16 | 4/8 | 8/8 |
| ngram-v2 + MTP, drafts capped at the MTP depth | 8/8 | 8/8 |

**Cause.** The server log ends with

```text
find_slot: non-consecutive token position 706 after 33 for sequence 1
init: ... the last position stored in the memory module ... for sequence 1 is X = 900
      ... the tokens for sequence 1 in the input batch have a starting position of Y = 838
decode: failed to initialize batch
```

62 rejected positions stayed in the cache. The replay rollback drops only what the **last ubatch** of a
sequence left pending (`llama_memory_recurrent::seq_rm`, `cell.rs_pend`), and
`llama_batch_allocr::split_equal` takes one token from every sequence per round: it stops as soon as the
shortest sequence runs out. With a second busy slot a 63-row verify is therefore split across ubatches,
only its tail stays pending, and `seq_rm` returns false. The server ignored that return value, so the
failure surfaced one batch later as a 500 for both slots.

MTP alone never hits it because every slot verifies exactly the same width (2 or 3 rows) and nothing is
split; ngram drafts have variable length by nature. ngram-mod is safe because without the v2 request the
context has no bounded rollback at all and the server keeps host checkpoints.

**Fix.** `common_context_params_to_llama` asks for the replay depth only with `-np 1`. With more slots
ngram v2 keeps the host checkpoint, which is the path ngram-mod has always used there: long drafts stay,
the rollback costs a state save and restore instead of a device replay. The server now also checks the
return value of the rollback and says so instead of failing silently. After the fix all four variants
answer 8 of 8 in both modes.

**Texts.** Two slots do not write the one-slot text: 5-6 of 8 tasks match, and the differences are the
near ties of section 11. A batch that holds two sequences rounds differently, the same way one card
differs from two (D166).

**Speed** (Qwen4 Q4, edit tasks, t/s): two concurrent requests take 10.8-19 s of wall time for the eight
tasks against 12.8-22 s one at a time, so the second slot buys about 15%. Per request the speed halves,
as expected.

### A second instance of the D167 run-to-run divergence

One `v2both v2` run in this series wrote different text in 3 of 8 tasks and lost 14% of the mean speed
(390.9 -> 336.5 t/s, ru_edit 255.8 -> 141.7 with acceptance 132/343 -> 70/378). The identical command
immediately before and after it reproduced the committed numbers token for token. Re-anchoring was not
the cause: `LLAMA_NGRAM_V2_TRACE=1` (new) counts how often it is armed and drafts, and the good runs show
`armed 51, tried 447, drafted 40`.

So a flipped near tie early in an answer can cost 14% on a copy-heavy task, because the answer then stops
matching what the drafter can copy. D167 recorded one divergent run in four on two-card decode without
finding the cause; this is the second instance and the first with a price attached.

**Not reproduced on the build of 2026-12-20 (DEFERRED §4).** `build_logs/deferred-1220/tie_capture.py` starts the
server again and again with the same command (Qwen4 Q4, two cards, f8 KV, 64K, `-np 1`) and sends the eight edit
tasks greedy:
- 8 instances of plain decode with the logprobs of every token (top 5): the same tokens and the same logprobs to
  the last bit in all 64 answers. Two-card decode computes the same numbers in every instance.
- 8 instances of the command of the divergent run (ngram-v2 next to MTP n2, `LLAMA_NGRAM_V2_TRACE=1`): the same
  text in all 64 answers, and the same speed within 1% (py_hints 461-465 t/s, ru_edit 260-264).

Against one divergent run in four (D167) and one in three (above), 16 clean instances put the rate below about
one in ten if it still exists at all. Between those runs and this build, two sources of history-dependent
numbers were fixed: the prompt logits that depended on how the prompt was batched (section 7) and the MoE
router fusion that was dropped or kept depending on where the allocator put its tensors (D170 §2). Either fits a divergence that came and went between instances; neither is proven
to be its cause. The row left DEFERRED; if a divergent run shows up again, `tie_capture.py --compare-only`
over its JSON finds the first token that differs and the top-2 gap there.

Artifacts: `build_logs/deferred-1220/` `tie_capture.py`, `tie_none_*.json`, `tie_v2both_*.json` and their server
logs, `tie_none.txt`, `tie_v2both.txt`.

Artifacts: `np2.py` (the multi-slot harness), `np2*.log`, `np2_*.json`, `cmp2.py`, `trc_*`, `trcall_*`,
`rep1_*` (the repeat that reproduced the reference), `np1chk_*` (the divergent run).

## 14. The dense model rolls back by replay too (2026-12-15)

The last open item of sections 8 and 10: Qwen3.8 (qwen35) kept the host checkpoint, so its drafts were capped
at the MTP depth next to MTP and every draft without MTP paid 31 ms to save the recurrent state and 37 ms to
restore it.

**What moved.** `build_conv_state_replay_at` and `build_gdn_replay` were written for qwen4exp but use nothing
of it: the conv history at an offset of the replay row, and the gdn op with the pending inputs. Both moved from
`llama_model_qwen4exp::graph` to `llm_build_delta_net_base` (with the `rs_rows` gather they share), and
`qwen35.cpp` calls them under `cparams.rs_replay`. qwen4exp keeps the PLE history in the same row at a second
offset, which is why the helper takes `row_offset` and a window; the dense model passes offset 0.
Three call sites follow the arch list: `llama-context.cpp` (`can_replay`), `llama-model.cpp` (the plain
`llama_memory_hybrid` now forwards `cparams.rs_replay` instead of a hard `false`) and the k-head repeat that
the fused op does itself. qwen35moe is not enabled: its MoE graph was not measured here. (2026-12-20: closed
without a run. The fork has no qwen35moe model and does not plan one; the DEFERRED.md row was deleted. A
qwen35moe model without replay keeps the host checkpoint, as before.)

**Numerics are the same.** llama-perplexity, Qwen3.8 Q4_K_M, 3 x 16K wikitext-2 chunks, two cards, KV f16:
`PPL = 5.4320 +/- 0.08184` with and without `LLAMA_RS_SEQ_REPLAY=63` - the same digits, as for Qwen4 in
section 8. A 1024-token ubatch takes the replay graph (window gather, nothing kept pending) and computes the
same state.

**Speed** (S1 edit tasks, two cards, 32K, t/s; `LLAMA_NGRAM_V2_REPLAY=0` is the host checkpoint):

| Qwen3.8 Q4_K_M, edits | checkpoint | replay |
| --- | ---: | ---: |
| ngram-v2, no MTP | 145.5 | **191.9** |
| ngram-v2 + MTP n3 (checkpoint caps drafts at 3) | 110.0 | **258.7** |
| MTP n3 alone | 82.1 | 85.8 |

MTP alone gains 4.5% as well: `llama-context` raises its decode-scheduler limit with the rollback, so the
verify no longer re-reserves the prompt scheduler (section 10). Per task the replay is worth 1.3-1.4x without
MTP and 1.4-3.9x next to it (`md_fix` 118 -> 456, `py_hints` 113 -> 302, `ru_edit` 103 -> 151).

**Texts.** Against plain decode, the replay writes the same text in 7 of 8 edit tasks. `turn2_code` is a known
three-way near tie of this task: `divshow.py` over the 27 Qwen3.8 runs in this folder groups it as 1494, 1502
and 1508 characters, and the replay writes the 1508 variant - the majority group, which plain decode, MTP alone
and ngram-mod also write. The checkpoint route wrote the 1494 variant in this session. Nothing else changed:
v2 and v2 + MTP agree with each other on all eight.

**Memory.** The recurrent buffer grows from 149.6 to 366.8 MiB over both cards (the inputs and conv columns of
64 pending tokens), and with MTP from 163.2 (depth 3) to the same 366.8. Measured peaks per card: without MTP
8562/9188 -> 8677/9052 MiB (the checkpoint path's host buffers go away), with MTP 8671/10088 -> 8803/10362.
`serve.ps1`/`serve.sh` now reserve 190 MiB per card instead of `rs` for the dense model with ngram-v2 and take
150 MiB per card for the scheduler next to MTP (100 without), and the GUI prices 200 MiB per device with MTP.

**Rollback:** `LLAMA_RS_REPLAY=0` puts qwen35 back on the snapshot planes, `LLAMA_NGRAM_V2_REPLAY=0` back on the
host checkpoint.

Artifacts: `build_logs/d169-ngram/` tags `q38rep_`, `q38ref_`, `q38mrep_`, `q38mref_`, `q38ri_`, `q38pl_`,
`q38mtprep_`, `q38mtpsnap_`, `d171q4_` (the Qwen4 re-check: identical to `rep1_` token for token);
`build_logs/d171-quality/q38_norep.log`, `q38_rep63.log`.

## 15. Two slots on the dense model (2026-12-20)

Section 13 ran `-np 2` on Qwen4 only. The same `np2.py` on Qwen3.8 Q4_K_M (`D169_MODEL`), two cards, 64K
context over the two slots, f8 KV, the eight S1 edit tasks. The one-slot references are new runs of the same
build (`run.py`, tags `q38np1_`; `D169_REF_PREFIX=q38np1_`). MTP drafts 3 tokens on this model (D165 M7).

| Variant | answered | texts = one slot, concurrent / one at a time | t/s per request, one slot -> two slots | wall, concurrent / one at a time |
| --- | --- | --- | --- | --- |
| ngram-v2 | 16/16 | 8/8 / 7/8 | 76-418 -> 59-331 | 36.0 / 36.2 s |
| ngram-v2 + MTP n3 | 16/16 | 7/8 / 8/8 | 143-435 -> 95-111 | 39.7 / 44.9 s |
| MTP n3 | 16/16 | 8/8 / 8/8 | 77-88 -> 77-87 | 56.3 / 57.0 s |

- **No failures.** The fix of section 13 holds on the dense model: every request answered, and the texts
  that differ are single near ties.
- **ngram-v2 drafts less well with two slots, by design.** With more than one slot it keeps the host
  checkpoint (section 13), so each rollback pays the state save and restore of section 14: per request about
  25% slower than one slot. Next to MTP the long drafts need the one-slot replay; with two slots the drafts
  are short again and the copy-heavy tasks fall from up to 435 to about 100 t/s.
- **The second slot buys little on this model.** The dense 27B decode is bound by the weight reads, which
  two slots share: the wall time of the eight tasks is the same for ngram-v2 and MTP, and 12% shorter for
  ngram-v2 + MTP.
- For one user, `-np 1` stays the default of `serve.ps1` and `serve.sh`.

Artifacts: `build_logs/d169-ngram/` `np2_v2*`, `np2_v2both3*`, `np2_mtp3*` (`.json`, `.server.log`),
`q38np1_*`; the terminal log `build_logs/deferred-1220/queue_q38.txt`.

## 16. One card with experts in RAM: the drafters, and `-Mtp` kept (2026-12-20)

The DEFERRED item of section 12: on one card the plans hold most expert layers in RAM, and the drafts were set
there from older measurements. `serve.ps1 q6|q4 -Devices Vulkan0` on this PC (64 GB RAM, 98K, f8 KV, KV in RAM),
the eight edit and six prose tasks of S1 (`build_logs/deferred-1220/onecard_s1.ps1`: the plan's env vars and
ubatch from `-DryRun`, the drafter from `run.py`). Mean t/s:

| Q6, plan without MTP (6 VRAM layers) | edits | prose | texts |
| --- | ---: | ---: | --- |
| plain (the plan) | 51.2 | 65.7 | reference |
| ngram-v2 | 26.0 | 61.6 | 10/14 = plain |
| MTP n2 | 66.0 | 72.3 | reference for MTP |
| ngram-v2 capped at 2 + MTP | 68.2 | 73.3 | 13/14 = MTP |
| ngram-v2 uncapped + MTP | 26.9 | 63.1 | 11/14 = MTP |

- **Both rules of the scripts hold.** Without MTP, ngram-v2 halves edits even at 97% acceptance (c_comment
  611/630 drafted, 40.3 against 47.3): a 63-row verify reads every RAM expert layer over PCIe. Next to MTP the
  cap at the MTP depth is what makes it pay (68.2 against 26.9). The texts that differ part late in the answer
  (c_comment at character 2456 of 2512, ru_list at 830 of 851), near ties.
- **MTP itself pays on one card here, which the scripts did not allow.** `serve.ps1 -Mtp` turned MTP off on one
  card (D164: on the 32 GB machine its layer pushed experts from RAM to disk, 53.6 against 62.2 t/s). The MTP rows
  above ran with MTP added to the plan without it, so the plan did not price its block.

**Change** (`serve.ps1`, `serve.sh`): on one card with `-Mtp` the plan prices the MTP block, its draft context and
its KV (`mtpw + 673 + 0.27 * ctxK` MiB, the KV in RAM) and keeps MTP when that plan puts no expert layer on disk;
otherwise MTP is off as before, with the note. On 64 GB at 98K: Q4 11 -> 8 VRAM layers, Q6 6 -> 3 (at 160K and
200K Q4 7 and 6, Q6 2). On 32 GB every `-Mtp` plan of Q4 and Q6 would put layers on disk, so nothing changes there
(`test_serve_plan.sh`, the awk plan of `serve.sh`, 40 cases).

| One card, 64 GB, priced plans | S1 edits | S1 prose | L1 prompt / decode | L3 prompt / decode | peak, OS | answers |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q6, plain (6 layers) | 51.2 | 65.7 | 1893 / 56.6 | 2027 / 57.3 | 14,430 MB | 4/4 |
| Q6, `-Mtp` (3 layers, v2 capped) | 64.7 | 69.2 | 1843 / 53.9 | 1982 / 59.9 | 14,752 MB | 4/4 |
| Q4, plain (11 layers) | 64.6 | 76.4 | 2585 / 73.1 | 2620 / 69.1 | 14,279 MB | 4/4 |
| Q4, `-Mtp` (8 layers, v2 capped) | 88.1 | 85.3 | 2934 / 77.1 | 2734 / 79.3 | 14,600 MB | 4/4 |

- With MTP priced, Q6 gives up 3 VRAM layers and still writes edits 26% and prose 5% faster. Its synthetic L1
  answer is 5% slower (MTP accepts 60% of its drafts there) and the prompts read 2-3% slower. Q4 is faster
  everywhere: edits +36%, prose +12%.
- The Q6 texts of the priced plan are those of the unpriced MTP run, 14 of 14: the layer placement does not change
  the numbers.
- The default stays without MTP; `-Mtp` is the user's choice and now does what it says where it pays.

Artifacts: `build_logs/d169-ngram/` `oc1_*` (Q6, the plan without MTP), `oc1m_*` (the priced plans; Q4 `plain`
too); `build_logs/d147-iq4xs/d162_oc1q6_*`, `d162_oc1m_*`; terminal logs `build_logs/deferred-1220/onecard_s1_q6.txt`,
`onecard_mtp.txt`.

Artifacts: `build_logs/d169-ngram/`:
- tags `re2_` (S1 Qwen4) and `q38re2_` (Qwen3.8, edits only);
- `ltest_v2*` and `ltest_mtpv2*` now hold the v2.3 runs;
- `stage24_*`;
- `sim24.py`: policy keys `re`, `rem`, `relen`, `regive`, `rp`, `amin`, `buck`; `NOMTP=1` for the lane without MTP;
- `divshow.py`: groups the equal texts of a task across runs and prints the first difference.

## 17. A port in another fork: rdna-boosts PRs #576 and #589 (2026-12-21)

katalystnord ported ngram-v2 and the replay rollback, from commit `f7013ff7` of this fork, into
[stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts): PR #576 is the feature
(opt-in there, `LLAMA_NGRAM_V2_REPLAY=1`; `Co-authored-by` and the MIT licence recorded), and PR #589 fixes their
`test-recurrent-state-depth`. Neither was merged on 2026-12-21. Reviewing #576, the maintainer found that arming
the 63-token depth changed the greedy text with zero drafts. In their tree a keep ubatch (2..64 tokens, there a
42-token prompt chunk) leaves the chunked GDN kernel (above 16 rows) for the sequential one. Their fix (patch 0003)
keeps only a verify, a ubatch whose every token wants its logits, once the depth is above 15.

**The same check here.** `build_logs/rdna-boosts-pr/zero_draft.py` runs `--spec-type none` against
`--spec-type ngram-v2 --spec-ngram-v2-n-match 256`, where no draft can match and the depth stays 63. Greedy, 128
tokens, the logprobs of the chosen tokens hashed, two cards, `-ub 64`, so every prompt chunk is a keep ubatch. Four
prompts (two short prose, two S1 edits), logprobs equal:

| | Qwen3.8 (qwen35) | Qwen4 (qwen4exp) |
| --- | --- | --- |
| ROCm | 4/4 | 4/4 |
| Vulkan | **0/4** (from the first token, up to 0.06 nats; texts 3/4); 4/4 after the `SILU_MUL` fix below | 4/4 |

- **The keep rule moves no kernel here.** Vulkan's chunked GDN is opt-in (`GGML_VK_GDN_CHUNKED`, D144). The HIP
  "chunks" (128 tokens and more) are launches of the same sequential kernel.
- **The Vulkan difference was the `SILU_MUL` fusion.** With `GGML_VK_FUSION_SKIP=SILU` both arms are bit-identical,
  as they are with all fusions off. Skipping `SOFTPLUS`, `SIGMOID`, `SSM_CONV` or `GDN_STATE_CPY` changes nothing,
  and `GGML_VK_FUSION_TRACE=1` reports no fusion dropped for an overlap. Skipping `SILU` changes both arms' hashes,
  so the fused `silu(x) * b` (`unary_mul.comp`) did not give the bits of `silu.comp` followed by `mul`, although
  the formula is the same. The two graphs fuse different pairs (the place is `build_norm_gated`, `silu(z)` and its
  `mul`; the pairing was not traced per layer), and the result moved.
- **It is the replay graph, not the keep rule.** With `-ub 1024` the long prompts run as one ubatch and keep
  nothing, and they differed too (up to 0.0064 nats).
- **Measured directly.** `build_logs/silu-mul-bitwise/umb.cpp` runs the same `unary(a) * b` graph twice on one
  card: fused, and with the unary result marked as an output, which forbids the fusion (128x48x64 elements, both
  operand orders). In f32, `SILU` differed in 1/3 of the elements by 1-2 ulp; `SIGMOID`, `SOFTPLUS` and `GELU` were
  equal. In f16 all four differed, because the fused kernel skipped the f16 rounding of the unary result. The
  SPIR-V carries no `NoContraction`, so the driver's compiler may rearrange the division of `silu` and the multiply
  that follows it.
- **Fix (2026-12-21), `unary_mul.comp`:** the `silu` value is `precise`, and the unary result is rounded through
  `D_TYPE` before the multiply, as the unfused unary stores it (a no-op in f32). Then `umb.cpp` gives 16 of 16
  cases bit-identical on both cards, and `test-backend-ops -o {SILU,SIGMOID,SOFTPLUS,GELU}_MUL` passes 4 x 20/20.
- **The check after the fix:** Vulkan Qwen3.8 `-ub 64` and `-ub 1024` 4/4, Vulkan Qwen4 `-ub 64` 4/4. The hashes of
  both arms are those of the run with `SILU` skipped, so the server now gives the bits of the unfused pair.
- **KLD (the D171 method,** wikitext-2 3 x 16K, upstream base PPL 5.4191, two cards): f16 KV 0.001241, top-1
  99.141%, PPL +0.31%; f8 KV 0.002751, 98.681%, +0.66%. The binary with the old shader gives the same numbers to
  the last digit, and so does f16 with `SILU` skipped: the prefill graph of `llama-perplexity` never fuses
  `SILU_MUL`; the fusion ran in the server's decode and replay graphs. The README quality table does not move. The
  change from D171 §5 (0.001228 and 0.003034, the 12-20 build) comes from other code between the two builds, since
  today's old-shader binary gives the new numbers too.

**A bug found through the port: `-ub` smaller than the verify.** The port lowers the depth where the ubatch cannot
hold the rollback tail; this fork did not. With ngram-v2 and `-ub 32` a 64-row verify was split into two ubatches.
The rollback reached only the last one ("failed to roll back the rejected draft"), and every request with a
rejected draft answered HTTP 500 "Invalid input batch" (ROCm, Qwen3.8, 2 of 2).
- **Fix:** `llama-context.cpp` lowers a depth raised by `n_rs_seq_replay` to `n_ubatch - 1` (never below the MTP
  depth) and warns. The server already caps its drafts at `llama_n_rs_seq()`.
- **After the fix,** `-ub 32` on ROCm Qwen3.8 and Vulkan Qwen4 logs "n_rs_seq 63 lowered to 31". The requests drafted
  115-194 tokens and none failed.
- The serve plans and the server default (`-ub` 512 or more) never reached this case.

**The rest of the two PRs, for this fork:**
- #589's reference fix is for a test this fork does not have. The switch it works around (MMVQ to MMQ at 8 columns,
  a BF16 path at 32) is the known verify-width numerics (R173 §3w).
- Their Qwen4 lane with CPU experts (`-ncmoe 14`, MTP n3) measured ngram-mod 116.2, ngram-v2 with replay 113.7,
  without it 110.6 and MTP alone 109.9 t/s. CPU experts are not a path of this fork.
- Their finding that, with CPU experts, the logits of earlier rows move when only the last token of a batch changes
  is in their MoE host path. It was not checked here.

Artifacts: `build_logs/rdna-boosts-pr/`: the PR texts and review (`pr576.md`, `pr576_comments.md`, `pr589.md`),
the patches (`pr576/`, `pr589.patch`), `zero_draft.py` (`ZD_ENV`, `ZD_TAG`, `ZD_KEYS`, `ZD_ARMS=v2`), results
`zd_*.json` (`*_silufix` after the fix) and server logs `zd_*.server.log`. The bitwise test:
`build_logs/silu-mul-bitwise/umb.cpp` (linked against the static `build-vulkan-gcc16` libraries with `-flto` and
`-Wa,-mbig-obj`). KLD logs: `build_logs/d171-quality/q38silu*`.
