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
- **Qwen3.8** (qwen35) has no replay path. Snapshot planes would hold a full state per token (64 of them), so it
  keeps the host checkpoint.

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
- a replay path for qwen35, so that Qwen3.8 loses its host checkpoint too;
- then the serve and GUI default.

Artifacts: `build_logs/d169-ngram/`:
- speed and texts: `*.json`, `steps_*.csv`, `*.server.log`, `tokens_*.json`, `cost_*.json`, `q4_*.txt`;
- section 8 tags: `d170_`, `d170tg64_`, `d170r_`, `d171_`, `d171ck_`, `d172_`, `q38d172_`, `q38d173_`, and
  `ltest_*`, `vram_*`, `ckpt_*`, `slotsr_*`;
- section 8 tools: `summ.py`, `vstep.py`, `ltest.py`, `lcheck.py`, `ckpt.py`, `slotsr.py`, `vramwatch.ps1`;
- the tools of section 7 are listed in D170.
