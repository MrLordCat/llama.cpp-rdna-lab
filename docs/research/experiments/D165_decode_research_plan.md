# D165: decode research plan (speed with and without MTP, MTP memory)

Status: plan, awaiting approval (2026-12-11). Nothing below is implemented yet.

Goal: prefill is fast enough (Qwen4 Q4 on two cards reads 4900-5150 tok/s at L1). Decode is
the weak part. Plain decode writes 74 tok/s at L1. MTP n2 writes only 77-81 tok/s and costs
about 2 GB of VRAM at 98K, which is why the serve scripts turn MTP off on one card. This stage
measures where decode time goes and plans how to cut it, for plain decode and for MTP. It also
plans how to cut what MTP costs in memory.

## 1. Measurements (2026-12-11, before the hardware move)

Setup:
- Machine: Ryzen 7 7700, 32 GB RAM. Two RX 9070 XT: Vulkan2 is Gen5 x4, Vulkan0 is Gen5 x8 and
  also holds the desktop apps.
- Model: Qwen4-35B-A3B UD-Q4_K_M, `-dev Vulkan2,Vulkan0 -sm layer`, ctx 98304, b8192/ub1024.
- Steam closed during the runs.

### 1.1 Decode dropped since 12-06, and the cause is the environment, not the code

| Binary (KV f16, `-ts 5,5`, PLE on CPU) | 12-04 L1 / L3 | 12-11 L1 | 12-11 L3 |
| --- | ---: | ---: | ---: |
| upstream 59b716523 | 89.9 / 82.2 | 74.90, 75.15 | 69.85, 69.65 |
| fork | 2.5-3% above upstream | 74.64, 73.34 | 70.33, 68.77 |

- Both binaries lost about 16%.
- On 12-06 the fork's short-prompt decode was 96.4 tok/s. GPU time per device per token has not
  changed (perf logger, which is an upper bound):

  | Date and model | Per device per token |
  | --- | ---: |
  | 12-11, Q4 | 5.47-5.77 ms |
  | 12-08, Q4 | 5.40-5.73 ms |
  | 12-06, Q6 | 5.66-5.87 ms |

  The extra wall time is host time between GPU work.
- The fork now decodes at the same speed as upstream. It still reads prompts faster: +14% at
  L1 (5156/5133 against 4539/4495) and +36% at L3 (5050/5022 against 3703/3690).

### 1.2 Plain decode: where 13.5 ms per token goes

Run `d165-q4_none_split` (74.09 tok/s), with `GGML_SCHED_SPLIT_TIMING=1`:

| Step | Device | ms per token | Note |
| --- | --- | ---: | --- |
| split 1: inputs, record | Vulkan2 | 0.13 + 0.13 | `inp_tokens` |
| split 2 | CPU | 0.04 | PLE rows |
| split 3: inputs | Vulkan2 | 1.59 | 12 CPU tensors. Each is its own blocking submit and fence wait of 0.08-0.38 ms (`ple_embd`, 8 KB: 0.38) |
| split 3: record | Vulkan2 | 2.35 | 2760 nodes |
| hidden state Vulkan2 -> Vulkan0 | both | 2.57 | 32 KB through the host. Includes waiting for Vulkan2 to finish |
| split 4: inputs | Vulkan0 | 1.10 + 0.19 | 12 CPU tensors and `l_last-20` |
| split 4: record | Vulkan0 | 1.88 | 2604 nodes |

What this shows:
- About 2.9 ms per token are 27 blocking uploads of small CPU inputs.
- Vulkan0's uploads start only after Vulkan2 has finished, so they sit on the critical path.
- Recording overlaps with the GPU running earlier chunks, so only part of it is on the
  critical path.
- On 12-06 a token took 10.4 ms with the same GPU time, so the host part was smaller then.

Why upstream pays the same cost:
- Upstream #30685 (62d6c8cb3, 2026-11-25) lets the scheduler upload host inputs with
  `set_tensor_async` and one synchronize per split.
- Only backends that report `fast_async_host_input` use it. Upstream Vulkan reports false, and
  the fork does not have the change at all. So both binaries do these blocking uploads, and they
  dropped together.

Why the upstream approach fits this lane:
- Pipeline parallelism is off here. Qwen4 has an MTP layer, the `-ot` override is in use, and
  `src/llama-context.cpp` turns pipeline parallelism off for Vulkan NextN models.
- So scheduler events are null, which is the condition under which upstream allows in-order
  async uploads.

### 1.3 GPU side (perf logger, 12-08 Q4, per token over both devices)

These times were measured under the logger, which serializes the nodes. Small ops are
over-counted.

| Group or op | Dispatches | Time |
| --- | ---: | ---: |
| mat-vec, all | 625 | 8.8 ms |
| small ops, all | 1556 | 4.96 ms (3.2 us each) |
| LM head q8_0 248320 x 2048 | 1 | 0.88 ms (about 96% of bandwidth) |
| q8_0 12288 x 2048 | 29 | 56 us each |
| q8_0 m=8192 k=256 / m=260 k=8192 (hc mixing) | 78 / 77 | 8.2 / 9.3 us each |
| MoE gate/up (q4_K) / down (q5_K) | 48 / 31 | 14.3 / 20.5 us each |
| SCALE / SIGMOID | 228 / 148 | 1.9 us each |
| RMS_NORM_MUL / CPY / GLU | 80 / 69 / 79 | 6.1 / 5.2 / - us |
| GATED_DELTA_NET | 29 | 10.3 us each |

D157 counted about 2065 dispatch groups and 1433 barriers per token.

### 1.4 MTP step (n2, L1, default f16 tail)

Run `d165-q4_mtp_phase`: 76.97 tok/s, 66 of 120 drafts accepted. Timing from
`LLAMA_SPEC_SERVER_PHASE_TIMING=1` and split timing.

| Phase | ms per step |
| --- | ---: |
| step wall time (2.04 tokens per step, 75.0 tok/s) | 27.14 |
| draft (2 tokens) | 6.72 |
| target verify graph (3 rows): total / until decode returns | 19.70 / 13.29 |
| verify wait + sample | 0.21 + 0.45 |
| rollback | 0.006 |
| blocking CPU uploads (73 per step) | 7.15 |

Notes:
- Verify graphs have about 32% more nodes than a plain decode graph.
- Besides the two large verify splits, each step runs four small splits:

  | Split (device:nodes) | Times per step |
  | --- | ---: |
  | Vulkan0:170 | 2 |
  | Vulkan0:174 | 1 |
  | Vulkan2:198 | 1 |

- Each graph pays the fixed host cost from 1.2. With MTP that cost is paid several times per
  step, which eats most of the gain.

### 1.5 The f16 KV tail is probably obsolete

What the tail is:
- With MTP on Vulkan and an f8 KV, `common/common.cpp` switches the KV of the last 8 layers to
  f16, or the last 12 at ctx >= 98304.
- For Qwen4 this covers all 10 attention layers and the indexer cache.

Why it is probably obsolete:
- It was tuned on the D096-K acceptance curve, measured with the P5 native-fp8 kernels.
- Those kernels were removed in D164.

One run without the tail (`LLAMA_VK_MTP_KV_LAST_F16=0`, run `d165-q4_mtp_tail0`):

| Tail | L1 decode | L1 accepted | L3 decode | L3 accepted |
| --- | ---: | ---: | ---: | ---: |
| 12 layers (D164 runs) | 79-81 | 55-63% (L1 and L3) | 74-78 | |
| off | 84.56 | 73/107 = 68% | 79.75 | 143/223 = 64% |

- The tail holds 1185 MiB of KV and indexer cache (see 1.6).
- Free VRAM without the tail rose on both cards:
  - Vulkan2: 2945 -> 3521 MiB.
  - Vulkan0: 548 -> 1418 MiB. The desktop apps also live on this card, so its free VRAM is noisy.
- This is a single run. An alternating A/B is needed before changing the default.

### 1.6 VRAM cost of MTP (Qwen4 Q4, two cards, 98K, from the D164 and D165 logs)

| Part | MiB |
| --- | ---: |
| MTP layer weights (`blk.40`, on Vulkan0: 11028.51 -> 11594.89) | +566 |
| attention KV, f16 tail (480 -> 960 per card) | +960 |
| indexer cache, f16 tail (127.5 -> 240 per card) | +225 |
| draft context KV (f16, Vulkan0) | +240 |
| recurrent-state snapshot planes | +8 |
| total | 1999 |

- Not counted yet: the draft context's compute buffer. On Vulkan, `mtp_ctx_ubatch` equals the
  target ubatch (1024); HIP caps it at 256.
- Qwen3.8-27B, two cards, 98K:
  - the tail raises the attention KV from 3072 to 5376 MiB (+2304);
  - the draft KV is 384 MiB.

### 1.7 Correction needed in D164 and the README

The Q4 two-card MTP rows are labelled KV f8, but those runs held the whole attention KV in f16:

- At 98K the automatic tail was 12 layers, which covers all 10 attention layers.
- The log says `enabling hybrid KV cache (last 12 layers f16, LLAMA_VK_MTP_KV_LAST_F16=12)`.

Consequences:
- The plain rows are not affected.
- The D164 statement that accepted drafts are identical token for token says nothing about the
  f8 decoder under MTP.

Fix the labels together with M1.

## 2. Hardware change (announced 2026-12-11)

The new layout:
- The two RX 9070 XT move to the AM4 machine (64 GB DDR4).
- This PC gets one RX 9070 (non-XT, 16 GB, gfx1201) next to the iGPU that drives the monitors.
- Later, RPC between the two machines over 2.5 GbE.

What it changes for this plan:
- **Numbers before and after the move cannot be compared.**
  - Every lever is judged by an adjacent A/B on one machine.
  - The upstream binary is the control for the environment.
  - Phase 0 is a new baseline on each machine.
- **The two-card lane moves to another CPU, other RAM and another PCIe slot layout.** The host
  cost per token (1.2) depends on single-thread CPU speed and on the slots, so Phase 1 matters
  at least as much there.
- **The one-card lane (RX 9070 on this PC) is where MTP memory decides whether MTP can be used
  at all.** In D164, MTP on one card took VRAM from the experts: 53.6 tok/s with MTP against
  62.2 without.
- **RPC adds a network round trip to every graph run, so speculative decoding pays more there.**
  Verifying 3 rows costs about the same round trips as 1 row. Earlier RPC work, over 1 GbE with
  an RTX 3080 (`docs/research/rpc-vulkan/RPC_BRANCH_FINAL.md`):
  - LAN decode for a 9B model fell 61%;
  - the MTP verify bug was fixed with a graph hash in `RPC_CMD_GRAPH_RECOMPUTE`;
  - run-ahead and async graphs hurt on that lane.
- **Apps can still use VRAM on the compute card in hybrid mode.** Record per-process dedicated
  memory on the compute card before each session (memory counters only, never GPU Engine
  counters during a run).

## 3. Targets

Measured against an adjacent baseline on the same machine:

- **Plain decode, two cards, L1 and L3:** +20%, which is 74 -> 89 tok/s on today's machine.
  Stretch goal: +35%, which is 100 tok/s, above the 12-06 level.
- **MTP n2:** at least +35% over plain decode on the same machine. Today the gain is +4-14%.
- **MTP memory:**
  - Qwen4, two cards, 98K: -1185 MiB from the tail, then at least -300 MiB more on the draft side.
  - Qwen3.8: -2304 MiB.
- **One card (RX 9070):** MTP must be faster than plain decode at L1 and L3, or it stays off.
- **Quality:**
  - exact changes must give the same tokens with greedy sampling;
  - anything inexact must pass the D163 KLD gate.

## 4. Levers

They are ranked by expected gain per effort.

How each lever lands:
- behind an env switch, off by default;
- then on by default after a passing A/B.

### Phase 0: baselines

- **R0.** Before any code change, and again on each machine after the move:
  - plain decode and MTP n2;
  - L1 and L3;
  - fork and upstream binaries.

  Use the split and phase timing tools from section 5.

### Phase 1: host cost per token (helps every lane)

- **H1. Asynchronous small input uploads.**
  - How:
    - At call time, copy each small CPU input into a host-visible staging ring. The caller can
      then reuse its buffer right away, which keeps the D153/D159 correctness rule.
    - Record the GPU copy at the start of the split's command buffer.
    - No fence wait per input.
  - The scheduler side is upstream #30685; on Vulkan it needs an opt-in plus the staging ring.
  - Expected, if all of it leaves the critical path: up to -2.7 of 13.5 ms per plain token
    (up to +25%), and up to -7 ms per MTP step.
  - Gate: the same tokens, and split timing shows input copies under 0.1 ms per split.
- **H2. Prepare Vulkan0's split before waiting on Vulkan2.**
  - Queue its CPU inputs (cheap after H1) and record its first chunk while Vulkan2 is still
    computing. Only the 32 KB handoff and the submit stay on the critical path.
  - Decide this after H1, from what is left on the critical path.
- **H3. Spin on short waits.**
  - Transfers and the small MTP draft graphs would spin instead of sleeping in `waitForFences`.
  - Re-check keepalive (D146, `GGML_VK_KEEPALIVE_US`) on each machine.
  - Cheap to try behind an env switch.
- **H4. Lower the recording cost** (4.2 ms per plain token, about 6-7 ms per MTP step).
  - Reuse descriptor sets: upstream #29280. The fork rewrites every set (`vk_pipeline.inc:299`).
  - The larger step is replaying recorded command buffers for repeated graphs. Upstream #34011
    gives +5-6% on NVIDIA; the earlier prototype #24720 found no gain.
  - Mostly helps the small MTP draft graphs, where recording is on the critical path.

### Phase 2: fewer and cheaper dispatches (helps every lane)

- **G1. Fusion census, then fuse the top patterns.**
  - First, list the unfused small ops per token by pattern.
  - Known candidates:
    - SCALE(1/hc) x228: folding it is exact, the factor is 1/4.
    - 2 * sigmoid x148 around HC_POST.
    - CPY x69 for the conv and GDN snapshots. Upstream #31660 writes all MTP conv snapshots in
      one `set_rows`; the fork loops `ggml_cpy` at `qwen4exp.cpp:1448/1484/1829/1843`.
    - GLU x79.
  - D157 estimated +8-12% for this group.
  - The large version is upstream #33412, a generated epilogue fusion: Qwen3.6-35B-A3B went from
    1365 to 1075 dispatches, +19% decode.
- **G2. Small-K mat-vec for the hc mixing.**
  - Upstream #34261: Qwen4 Q6_K K=256 went from 34.4 to 17.9 us, +4.6% with MTP on RADV.
  - Here: 155 dispatches, about 1.4 ms per token under the logger.
- **G3. MoE expert kernels and mat-vec dequant.**
  - Upstream #33745 gives +5.5-8.1% on 35B-A3B.
  - Dequantize once per row in mat-vec: #33704, #31022.
- **G4. Check whether pipeline switches matter.**
  - On RADV, a dispatch costs 3.4-3.9 us with one pipeline and 17-19 us when two pipelines
    alternate.
  - Check this on the Windows driver with a microbenchmark before reordering anything.
- **G5. Long-context decode.**
  - At L3, plain decode is about 1 ms per token slower than at L1.
  - Check what the decode path does with the QSA indexer today. D151 made only prefill sparse.
  - Compare with upstream #33007, which gathers K/V rows from the QSA selection.

### Phase 3: MTP speed and memory

- **M1. Turn off the automatic f16 tail** for qwen4exp, and for Qwen3.8 if its A/B agrees.
  - Saves 1185 MiB (Qwen4 Q4, 98K) or 2304 MiB (Qwen3.8).
  - One run showed +5-8% decode and higher acceptance.
  - Gate: 3 alternating pairs, L1 and L3, acceptance not lower.
  - Then fix the labels from 1.7.
- **M2. Draft KV in f8 or q8_0** instead of f16 (240 MiB on Qwen4, 384 MiB on Qwen3.8). Gate on
  acceptance.
- **M3. Draft LM head on a reduced vocabulary.**
  - Upstream #31031 (`--spec-draft-vocab`): +4.9-8.9%.
  - Upstream #31037 (first K rows): +7.4%.
  - FR-Spec (arXiv 2502.14856).
  - The head reads 540 MB per draft token: 0.87 of 1.45 ms per draft in D148.
- **M4. Draft context compute buffer.**
  - Measure it at ubatch 1024.
  - Measure what capping it at 256 (like HIP) costs in prefill.
- **M5. MTP layer weights (566 MiB).**
  - Keep them out of the expert cache: upstream #34216, about 230 MiB.
  - Try a smaller quant for this one layer.
- **M6. Verify graph.**
  - Fold the verify rows and GQA heads into one FA row tile: upstream #30190.
  - Split-K for GQA batches: #32097, #33267. This matters at L3.
  - K/V-only MTP catch-up: #31750.
- **M7. Draft length.**
  - Once H1-H4 make drafting cheaper, re-test n = 1, 2, 3 and an adaptive length.
  - Probabilistic acceptance (#27694) when sampling is on.

### Phase 4: drafting without VRAM

- **S1. ngram-mod**, already in the fork.
  - Earlier result (E028-E030, ROCm, Qwen3.6): 30.1 -> 45.2 tok/s on repeated tasks, neutral
    on cold ones.
  - Run it on the agentic benches, alone and together with MTP if the code allows both.
- **S2. DFlash2: watch only.**
  - Upstream #33695: 1.35x overall on Qwen4; code went from 199 to 428 tok/s, prose got
    slightly slower.
  - The fork removed DFlash on 2026-09-24 (the drafter is 1.06 GiB).

### Phase 5: after the move

- **R1.** Baselines on both machines:
  - AM4 with two cards: plain and MTP;
  - this PC with one card: plain and MTP after M1-M5.
- **R2. RPC over 2.5 GbE.**
  - Measure the round trips and bytes per decode token.
  - Check what upstream changed in `ggml-rpc` since the fork's rpc-vulkan work.
  - Measure MTP over RPC.

## 5. Method

**Lane**
- Vulkan, Qwen4-35B-A3B UD-Q4_K_M, KV f8, ctx 98304, b8192/ub1024, `-sm layer`, both cards.
- L1 (7876 tokens) and L3 (64262 tokens) through `build_logs/d147-iq4xs/answers_generic.py`.
  The record questions must pass.
- MTP n2.
- One-card and Qwen3.8 checks for M1-M5.

**A/B**
- Alternate binaries or env with `build_logs/d164-fp8/ab.ps1`, at least 3 pairs.
- Run the upstream binary at the start and end of each session as the environment control.
- Steam closed, desktop state written down, no GPU Engine counters during runs.

**Diagnostics**

| Tool | What it does |
| --- | --- |
| `build_logs/d165-decode/diag.ps1` | runs bench2 directly with `LLAMA_SPEC_SERVER_PHASE_TIMING=1` and `GGML_SCHED_SPLIT_TIMING=1`; `answers_generic.py` drops the phase timing variable |
| `build_logs/d165-decode/phase_sum.py` | sums per step and per split |
| `build_logs/d157-decode/perf_sum.py` | summarizes `GGML_VK_PERF_LOGGER` output |

**Correctness**
- `test-backend-ops` for new kernels and fusions.
- The same greedy tokens for exact changes.
- The D163 KLD gate for everything else.

## 6. Proposed order

1. M1, together with the label fix. It is small, frees 1.2 GB, and is probably faster.
2. H1, then H3. Measure what is left on the critical path, then decide on H2 and H4.
3. The G1 census and the top fusions, then G2.
4. M3, M2, M4, M5, M6, M7.
5. S1.
6. Phase 5, once the machines are set up.

## 7. Artifacts

All under `build_logs/`, not in git.

| Path | What it holds |
| --- | --- |
| `d147-iq4xs/d164_d165_upfork_f16/` | upstream against fork, KV f16, 4 runs |
| `d147-iq4xs/d162_d165_q4dual_perf/` | perf logger run, decode 41.23 tok/s with the logger on |
| `d165-decode/runs/d165-q4_none_split--20261211T140117066064Z-*` | plain decode split timing |
| `d165-decode/runs/d165-q4_mtp_phase--20261211T140255033550Z-*` | MTP phase timing |
| `d165-decode/runs/d165-q4_mtp_tail0--20261211T140427132947Z-*` | MTP without the f16 tail |
| `d147-iq4xs/d164_q4dual_mtp/` | the D164 MTP runs with the 12-layer tail |
