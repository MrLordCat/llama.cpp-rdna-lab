# D165: decode research plan (speed with and without MTP, MTP memory)

Status: plan from 2026-12-11. H1, H2, M1, M2, H5, G1 steps 1-2, G5 steps 1-2, H4 steps 1-2 and M6 steps 1-2
are on by default (section 8); M3 was rejected and removed; H3 (spinning) gave nothing and found the logits
readback instead (8.6). Closed: G1 (8.9), G5 (8.10, 8.11), H4 (8.12, 8.13), G3 (8.14), M6 (8.15, 8.16), G4, M4,
M7 (8.17), M5 and S1 (8.19). G2 was ported on 2026-12-20 (8.17: bit-exact here, no speed change); S2 (DFlash2)
was rejected on 2026-12-20. The README tables were measured again
on this machine on 2026-12-13 (8.20); that run fixed H4 for small graphs (Qwen3.8 MTP on two cards +16-18%) and
turned ngram-mod off in the serve plans with experts in RAM and no MTP. Open: the same tables on the second
machine (one card, 32 GB, where the one-card MTP rule was measured), R2 (RPC), which needs both machines.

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
- **H4. Lower the recording cost** (4.2 ms per plain token, about 6-7 ms per MTP step). Closed: step 1
  (getenv cache, submit budget, 8.12) and step 2 (command buffer replay, 8.13) are on by default.
  - Reuse descriptor sets: upstream #29280. The fork rewrites every set (`vk_pipeline.inc:299`).
    Not taken: the updates cost 50-60 us per graph (8.12).
  - The larger step is replaying recorded command buffers for repeated graphs. Upstream #34011
    gives +5-6% on NVIDIA; the earlier prototype #24720 found no gain.
  - Mostly helps the small MTP draft graphs, where recording is on the critical path. (Measured: it
    helps the big plain decode graphs most, 8.13.)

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
- **S2. DFlash2: rejected (user decision, 2026-12-20).**
  - Upstream #33695: 1.35x overall on Qwen4; code went from 199 to 428 tok/s, prose got
    slightly slower.
  - The fork removed DFlash on 2026-09-24 (the drafter is 1.06 GiB). A drafter needs VRAM
    that 2x16 GB does not have next to MTP, so DFlash will not come back; the DEFERRED.md
    row was deleted. ngram-v2 (D169) is the drafting that costs no VRAM.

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

## 8. Results

### 8.1 H1: asynchronous small input uploads (2026-12-12, on by default)

**Machine.** These runs are on the new machine (Chris): Ryzen 7 5800X3D, MSI MEG X570 ACE, 64 GB
DDR4-3933, two RX 9070 XT. Vulkan1 is in PCI_E1 (Gen4 x8), Vulkan0 in PCI_E3 (Gen4 x4: the
board or socket loses CPU lanes 8-15). No monitor is attached. RDP and a virtual display driver hold
about 1.0-1.4 GB on Vulkan0. Do not compare these numbers with the 12-11 numbers from ChrisMain.

**What it does.**
- `ggml_backend_vk_cpy_tensor_async` used to refuse every non-weight host source. The scheduler
  then made a blocking submit and fence wait per input.
- Now a source that belongs to the CPU backend (user inputs and outputs of CPU splits), is
  contiguous and is at most 1 MiB is copied at once into a per-context host-visible ring of 16 MiB.
  A buffer copy from the ring is recorded into the compute context, ahead of the split's graph:
  - the first copy after a graph gets a barrier (earlier queued work may still read the
    destination);
  - the graph gets a barrier before it reads the inputs.
- The ring is reused only after `ggml_vk_synchronize`, which has submitted and waited for all
  recorded work.
- When the ring is full, the call returns false and the scheduler takes its synchronous copy.
  That copy synchronizes the backend and frees the ring.
- The snapshot at call time keeps the D153/D159 rule: the caller may overwrite its data right away.
- Host buffers owned by a GPU backend (host-direct KV, pinned experts) are excluded, because queued
  GPU work may still write them.

**Switches.**

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_VK_ASYNC_HOST_INPUT` | on | `0` turns H1 off |
| `GGML_VK_ASYNC_HOST_INPUT_MIB` | 16 | ring size |
| `GGML_VK_ASYNC_HOST_INPUT_MAX_KIB` | 1024 | largest input, at most a quarter of the ring |

Code:
- `ggml/src/ggml-vulkan/runtime/vk_backend_buffers.inc`: `ggml_vk_h1_*`, `cpy_tensor_async`;
- `vk_backend_execution.inc`: synchronize, graph barrier;
- `vk_common.inc`: context fields;
- `vk_graph.inc`: cleanup.

**Speed.** Two cards, 98K, b8192/ub1024, f8 KV, `answers_generic.py`, all record questions
passed. Off and on alternate (ABBA for Q4). Cells are prefill / decode tok/s.

| Model, lane | Level | H1 off | H1 on | Decode |
| --- | --- | --- | --- | ---: |
| Qwen4 Q4, everything in VRAM | L1 | 4971 / 79.1, 4904 / 78.7 | 4943 / 95.9, 4957 / 96.0 | +21.6% |
| | L3 | 4834 / 74.8, 4752 / 74.4 | 4843 / 88.5, 4818 / 89.7 | +19.7% |
| Qwen4 Q4, MTP n2 | L1 | 4843 / 89.5 (one run at 69.7) | 4925 / 116.2, 4913 / 115.9 | +30% |
| | L3 | 4888 / 84.6, 4824 / 83.5 | 4880 / 108.7, 4873 / 108.4 | +29% |
| Qwen4 Q6, serve plan: KV and 4 expert layers in RAM | L1 | 2314 / 63.5 | 2315 / 74.8 | +17.8% |
| | L3 | 2386 / 61.1 | 2388 / 71.3 | +16.6% |
| Qwen3.8 Q4_K_M, everything in VRAM | L1 | 1899 / 33.3 | 1885 / 34.2 | +2.6% |
| | L3 | 1535 / 29.4 | 1526 / 30.1 | +2.3% |

- MTP acceptance is identical with and without H1: 71/110 at L1, 140/229 at L3.
- With H1, MTP is now +21-22% over plain decode (116 against 96 at L1). Before it was +4-14%.
- Prefill does not change. Its inputs are larger than 1 MiB or few per ubatch.
- Qwen3.8 gains little: a dense 27B token spends about 30 ms on the GPUs.

**Split timing** (Q4 L1, last 100 decode graphs, `split_sum.py`):

| | H1 off | H1 on |
| --- | ---: | ---: |
| each CPU input copy | 0.08-0.23 ms | 0.000-0.004 ms |
| input copies per graph | 3.89 ms | 1.70 ms |
| sum of split totals per graph | 10.0 ms | 7.5 ms |

Gate met: input copies are under 0.1 ms per split. What is left is the hidden state Vulkan1 ->
Vulkan0 (`node_2902`, 32 KB): 1.1-1.4 ms, including the wait for Vulkan1. That is H2.

**Correctness.**
- On one binary, H1 off, on and default give the same greedy text token for token:
  - the first binary: 6 pairs (Q4 plain, Q4 MTP, Q6, Qwen3.8);
  - the rebuilt binary with the default switched on: off, on and default, at 16K and 98K.
- The text differs between the two builds (L1 SHA 320b… before, aa14… after), with H1 off as well.
  The only source change was the default and the comments. The likely cause is LTO and GCC
  `-ffp-contract=fast` changing inlining and FMA contraction in host-side float math; this is not
  verified. Compare generated text only within one build.

**Caveat on Q6 everything in VRAM.** At 98K this leaves 122/317 MiB free. With the desktop at
1.1-1.4 GB on Vulkan0, it spills: prefill about 290 tok/s, and the L3 answer timed out (runs
`d165_h1_q6_off2/on2`, invalid for A/B). `serve.ps1` picks the experts tier in that state, which is
the right choice.

**Artifacts** (`build_logs/`):
- `d147-iq4xs/d162_d165_h1_*`: off/on pairs (`off_a/on_a/on_b/off_b`, `mtp_*`, `q6p_*`,
  `q38_*`, `default`);
- `d147-iq4xs/d162_d165_nd*`: determinism check;
- `d165-decode/runs/d165-h1_split_{off,on}*`: split timing;
- tools: `d165-decode/h1_compare.py` (text match), `h1_table.py`, `json_diff.py`, `split_sum.py`.

### 8.2 H2: cross-device inputs without a host wait (2026-12-12, on by default)

**Problem.** With a layer split, the hidden state (32 KB) goes Vulkan1 -> Vulkan0 every token. The
scheduler waited for Vulkan1 on the host, read the tensor back, wrote it to Vulkan0 with a blocking
submit, and only then recorded Vulkan0's graph. The timeline trace below shows 0.71-0.86 ms of idle
GPU time per token between the end of Vulkan1's graph and the start of Vulkan0's.

**What it does.**
- `ggml_backend_vk_cpy_tensor_async` accepts a small (at most 1 MiB), contiguous, non-weight source
  on another Vulkan device.
- Source: a copy into a per-context host-visible out ring is recorded behind the queued work, with
  a barrier to host visibility, and submitted at once with a timeline semaphore signal. No wait.
- Destination: a copy from a slot of the H1 ring is recorded behind a wait on its own timeline
  semaphore. The destination's graph is then recorded and submitted while the source still runs.
- A relay thread (one for all devices) waits for the source semaphore, copies the bytes from the out
  ring into the H1 slot and signals the destination semaphore from the host. Jobs run in creation
  order, so waits cannot form a cycle.
- `ggml_vk_synchronize` resets the out ring only after the relay has read every copy, and waits until
  the relay has left `vkSignalSemaphore` before the semaphores can be destroyed.
- Falls back to the scheduler's synchronous copy when a ring is full, the source context carries
  device-to-host copies, or the perf logger is on.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_VK_ASYNC_XDEV` | on | `0` turns H2 off |
| `GGML_VK_ASYNC_XDEV_SPIN` | off | relay polls the semaphore instead of blocking; no gain measured |
| `GGML_VK_TIMELINE` | off | diagnostics: GPU begin/end of every graph in host time (`vk_timeline:` lines) |

Code: `vk_backend_buffers.inc` (`ggml_vk_h2_*`), `vk_backend_execution.inc` (synchronize, timeline
trace), `vk_common.inc`, `vk_device.inc` (`VK_KHR_calibrated_timestamps` only with
`GGML_VK_TIMELINE`), `vk_graph.inc` (cleanup, end stamp).

**Timeline** (Q4 L1 decode, `GGML_VK_TIMELINE=1`, gap = Vulkan1 graph end -> Vulkan0 graph begin on
the GPU clocks converted to QPC): H2 off 0.71-0.86 ms, H2 on 0.16-0.25 ms, with the spinning relay
0.16 ms. The remaining gap is the wake-up of Vulkan0's queue after the host signal. The trace itself
costs under 1% (95.6 against 96 tok/s).

**Speed.** Same lane as 8.1, H1 on in all runs, off/on/on/off (ABBA) for Q4. Prefill / decode tok/s.

| Model, lane | Level | H2 off | H2 on | Decode |
| --- | --- | --- | --- | ---: |
| Qwen4 Q4, everything in VRAM | L1 | 4923 / 93.5, 4856 / 94.0 | 4914 / 100.0, 4922 / 101.2 | +7.3% |
| | L3 | 4839 / 89.6, 4743 / 87.7 | 4804 / 94.5, 4773 / 95.0 | +6.8% |
| Qwen4 Q4, MTP n2 | L1 | 4833 / 110.6, 4800 / 102.5 | 4860 / 122.1, 4866 / 122.0 | +14.6% |
| | L3 | 4809 / 108.7, 4688 / 101.7 | 4837 / 119.3, 4830 / 119.3 | +13.4% |
| Qwen4 Q6, serve plan | L1 | 2270 / 66.1 | 2305 / 71.4 | +8.0% |
| | L3 | 2386 / 66.6 | 2384 / 70.8 | +6.2% |
| Qwen3.8 Q4_K_M | L1 | 1866 / 33.8 | 1867 / 34.4 | +1.9% |
| | L3 | 1512 / 29.6 | 1508 / 30.2 | +2.0% |

- MTP acceptance is identical: 69/115 at L1, 142/225 at L3.
- The final binary (default on, after review fixes): Q4 101.3 / 94.7, MTP 122.1 / 119.5.
- H1 + H2 against the 12-12 morning baseline on this machine: Q4 L1 79 -> 101 (+28%), L3 74.6 -> 94.7
  (+27%); MTP L1 89.5 -> 122 (+36%), L3 84 -> 119.5 (+42%).

**Correctness.** Greedy text is the same token for token for every off/on pair (Q4, MTP, Q6,
Qwen3.8), and across the three H2 builds (opt-in, default on, final). All record answers passed.

**Artifacts:** `d147-iq4xs/d162_d165_h2_*` (pairs, `default`, `def_off`, `final`, `final_mtp`);
`d165-decode/runs/d165-tl_*` (timeline traces).

### 8.3 M1: no automatic f16 KV tail for qwen4exp (2026-12-12, default)

**Change.** `common.cpp` still sets the automatic tail (12 layers at 98K with f8 KV, 8 otherwise)
and now also sets `LLAMA_VK_MTP_KV_TAIL_AUTO=1`. The KV cache ignores that automatic tail when the
model is qwen4exp. An explicit `LLAMA_VK_MTP_KV_LAST_F16=N` (without the marker) is always used.
Log line: `qwen4exp: no automatic f16 KV tail under MTP (D165 M1 ...)`.

**Qwen4 Q4, MTP n2** (two cards, 98K, H1+H2 on; 3 pairs L1+L3 and 2 more pairs L3 only, alternating).
Prefill / decode tok/s, accepted / drafted:

| Level | Tail 12 | No tail | Decode |
| --- | --- | --- | ---: |
| L1 | 4910 / 121.9 (122.8, 122.5, 120.5), 69/115 = 60% | 4792 / 128.8 (128.4, 129.1, 128.8), 73/107 = 68% | +5.6% |
| L3 (5 runs) | 4827 / median 116.9 (119.4, 117.4, 116.9, 104.9, 113.1) | 4723 / median 118.9 (121.8, 105.8, 117.2, 118.9, 118.9) | +2% |

- L3 acceptance: 142/225 -> 143/223 in the L1+L3 runs, 137/235 -> 140/229 in the L3-only runs.
- Prefill without the tail is 2.3-2.9% lower at both levels (not investigated; the MTP prompt pass
  reads the f8 KV of all attention layers).
- KV per card 960 + 240 -> 480 + 127.5 MiB: 1185 MiB less over both cards; peak dedicated on Vulkan1
  13062 -> 12484 MB.
- The default build gives the same text as the explicit `=0` runs (`d165_m1_default` vs `m1_t0_a`).

**Qwen3.8 Q4_K_M, MTP n3** (2 pairs): the tail stays.

| Level | Tail 12 | No tail |
| --- | --- | --- |
| L1 | 1872 / 56.6, 80/140 | 1825 / 54.9, 79/139 |
| L3 | 1574 / 56.4, 172/247 | 1524 / 56.2, 175/237 |

Without the tail Qwen3.8 saves about 2 GB but decodes 3% slower at L1 and reads prompts 3% slower.

- H1+H2 raised Qwen3.8 MTP on this machine from 1862 / 47.9 and 1575 / 49.9 (morning) to
  56.6 / 56.4 decode: +18% and +13%.
- After the M1 rebuild Qwen3.8 MTP greedy text changed (L1 77/148, decode 52.8). The explicit
  `LLAMA_VK_MTP_KV_LAST_F16=12` run of the same build gives the identical text, so the M1 code does
  not touch this path; it is the cross-build effect noted in 8.1. A text change moves MTP decode by
  several percent through acceptance, so MTP A/B must stay within one build.

**Labels (1.7).** The D164 and README Q4 two-card MTP rows ran with the whole attention KV in f16.
From this build on, Qwen4 MTP runs with the default really use f8 KV. The README tables are from
ChrisMain (12-11) and are not re-measured here.

**Not done:** GUI 2.0 memory estimate (`gui2/core/memory.py`, `runspec.py`) still adds the tail for
qwen4exp and overestimates MTP memory by about 1.2 GiB.

**Artifacts:** `d147-iq4xs/d162_d165_m1_*`, `d162_d165_m1l3_*`, `d162_d165_m1q38_*`,
`d162_d165_m1_default`, `d162_d165_m1_q38_default`, `d162_d165_m1_q38_explicit12`.

**Next:** M2 (draft KV in f8/q8_0), M3 (reduced-vocabulary draft head), or H3 (the remaining
0.2 ms gap between the cards).

### 8.4 M3: first-K draft vocabulary (2026-12-12, rejected and removed)

**Change.** `LLAMA_MTP_DRAFT_VOCAB=K` (qwen4exp, `graph_mtp`): the draft logits are the first K rows of
the LM head (a view, no copy) concatenated with -inf for the rest. The verify pass keeps the full head.
Off by default. Upstream #29143 (`d2t`, merged upstream, not in the fork) needs a GGUF with a
trimmed head and a mapping tensor; the first-K form (#31037) needs nothing.

**Synthetic English prompt** (`answers_generic.py`, Q4, MTP n2, 98K; vocabulary 248320):

| K | L1 decode | L3 decode | Accepted |
| --- | ---: | ---: | --- |
| full (3 runs) | 128.5 | 121.2 | 73/107, 143/223 |
| 65536 (3 runs) | 135.8 (+5.7%) | 128.3 (+5.9%) | the same |
| 32768 | 134.7 | 127.9 | 72/109, 141/227 |
| 16384 | 130.7 | 126.5 | 70/113, 139/231 |

**By language** (`build_logs/d165-decode/m3_lang.py`: chat, greedy, no thinking, 400 tokens, 16K ctx).
Accepted share and decode tok/s:

| Prompt | Full | K=65536 | K=32768 |
| --- | --- | --- | --- |
| Russian essay | 39.6%, 107.4 | 18.8%, 88.6 | 12.0%, 81.2 |
| Russian technical | 57.4%, 127.0 | 41.0%, 115.3 | 32.8%, 107.1 |
| Python code | 67.6%, 137.5 | 65.5%, 144.6 | 62.3%, 142.5 |
| English | 62.9%, 132.8 | 61.0%, 140.2 | 56.3%, 135.6 |

**Verdict: rejected as a default.** Cyrillic tokens lie past id 65536, so Russian loses half its
acceptance and 9-18% of decode. English and code gain 5%.

- The code was reverted (d985f47e1): the variable no longer exists. Any draft-vocabulary cut
  risks quality on Russian text, and the owner chose not to take that risk.
- The real fix is a frequency-ordered draft vocabulary built from a corpus with the languages in
  use (upstream `d2t` mapping). The head view would then become a `get_rows` of the selected rows,
  or a reordered copy of the head (about 140 MB of VRAM at K=65536 in Q6_K).
- MTP output is not bitwise stable across draft patterns: the Russian technical answer differed
  between K values (different verify batch shapes), the others matched.

**Next:** M2 and H3.

### 8.5 M2: draft KV in f8 (2026-12-12, on by default)

**Change.** For MTP (the draft runs on the target model), the draft KV takes f8_e4m3 when the target
KV is f8_e4m3 and `-ctkd`/`-ctvd` are not given (`common_base_params_to_speculative`). Before, the
draft KV was always f16. An explicit `-ctkd f16 -ctvd f16` restores the old behaviour. On Qwen4 the
second draft cache (the QSA indexer K) follows the same type.

**Memory** (98K, on the draft card): Qwen4 192 + 48 -> 96 + 25.5 MiB (-118 MiB); Qwen3.8
384 -> 192 MiB (-192 MiB).

**Speed and acceptance** (`run.ps1`, two cards, 98K, ABBA):

| Run | L1 decode | L3 decode | Accepted L1, L3 |
| --- | ---: | ---: | --- |
| Q4 MTP n2, draft f16 (3 runs) | 126.3 | 120.6 | 73/107, 143/223 |
| Q4 MTP n2, draft f8 (3 runs) | 128.4 (+1.6%) | 121.2 (+0.5%) | 74/105, 144/221 |
| Qwen3.8 MTP n3, draft f16 (2 runs) | 52.2 | - | 76/150 |
| Qwen3.8 MTP n3, draft f8 (2 runs) | 51.7 (noise) | - | 75/153 |

Prefill is unchanged (within 1%). Record answers pass.

**Text.** Greedy output is identical in every pair: the synthetic L1/L3 answers (Qwen4, Qwen3.8)
and the four chat prompts of `lang_ab.py` (Russian essay, Russian technical, code, English).
Russian acceptance did not drop: essay 39.6 -> 40.4%, technical 57.4 -> 58.0%; code and English
lost one draft token each. The default build matched the explicit `-ctkd f8_e4m3` run token for
token.

**Artifacts:** `d147-iq4xs/d162_d165_m2_*`, `d162_d165_m2q38_*`, `d162_d165_m2_default`,
`build_logs/d165-decode/lang_ab.py`.

### 8.6 H3: spin instead of sleeping on the fence (2026-12-12, rejected)

**Trace** (`GGML_VK_TIMELINE=1`, Q4, MTP n2, L1; `build_logs/d165-decode/tl_sum.py`). The timeline now
also logs when the synchronize fence wait returned (`fence_end`) and every blocking buffer read
(`vk_timeline_read`). One MTP step is 17.3-17.9 ms:

| Part | Time |
| --- | ---: |
| verify on Vulkan1, then on Vulkan0 | 6.1 + 6.0 ms |
| the host sees the Vulkan0 verify finish | +465 us after its last GPU timestamp |
| MTP catch-up graph (174 nodes) | 0.4 ms |
| target sampling on the CPU (3 rows x 248320, chain top-k -> top-p -> min-p -> temp) | about 0.5-0.7 ms, GPU idle |
| two draft graphs (170 nodes) | 1.1 ms each, +60 us to see each finish |

Draft graphs are reused (`LLAMA_UBATCH_TIMING`: build 0, inputs 0.012 ms).

**Spin test.** A switch that skipped the almost-ready `waitForFences` and polled the final fence with
no pause changed nothing: 465 vs 473 us after verify, 59 vs 65 us after drafts, decode 121.1 vs
120.6. The switch was removed.

**What the 465 us is.** Copying the logits to the host after the graph's last timestamp, over the
Vulkan0 link (Gen4 x4). Plain decode reads one row (1 MB) and waits 190 us; MTP verify reads three
rows (3 MB) and waits 465 us. That is about 60 us plus 135 us per MB (7.4 GB/s).

**Next (H5).** Do the first top-k on the GPU and read only K candidates per row instead of the
whole vocabulary. This is exact when the chain starts with top-k and has no logit bias, penalties,
DRY, top-n-sigma or grammar before it. Expected: MTP -0.45 ms transfer and -0.4 ms CPU sampling
per step (about +5%); plain decode about +3%.

### 8.7 H5: top-k on the GPU before the logits readback (2026-12-12, on by default)

**Change.** The graph gets `ggml_top_k` + `get_rows` after the logits (k per output row), and
`decode` reads only k ids and k logits per row. `common_sampler_logits_topk` decides k per slot: the chain must
start with top-k, with nothing active before it except a logit bias <= 0 (k grows by the number of
lowered tokens). No grammar, reasoning budget or `n_probs`; otherwise k = 0 and the full logits are
read as before. The server sets the smallest safe k before each decode (0 if any active slot needs the
full logits). The candidates are passed to the chain in token-id order, as the full array would be.
While k > 0, `llama_get_logits*` return NULL with an error instead of stale data. Only `llama-server`
uses it. `LLAMA_LOGITS_TOPK=0` turns it off.

**Why it is exact.** The CPU chain began with top-k anyway, so it saw the same k candidates. Everything
after top-k (top-p, min-p, temperature, the random draw) runs on the CPU unchanged. The only possible
difference is an exact tie in float logits at position k.

**Text** (all byte-identical, full vs top-k):

| Test | Result |
| --- | --- |
| `lang_ab.py`: Russian essay, Russian technical, code, English; greedy and sampled (0.7/0.8/20, seed 42); MTP and plain | 16/16 same |
| `h5_paths.py`: plain, repeat penalty, presence penalty, `n_probs`, negative and positive logit bias, JSON schema, top_k 0, greedy | 9/9 same; the full-logits fallbacks keep their speed |
| answers harness, Q4, L1 and L3, MTP and plain; Qwen3.8 MTP n3 L1 | all same, record answers pass |

**Speed** (`run.ps1`, Q4, two cards, 98K, ABBA, 2 runs each):

| Run | L1 decode | L3 decode |
| --- | ---: | ---: |
| MTP n2, full logits | 126.3 | 120.6 |
| MTP n2, top-k | 130.2 (+3.1%) | 123.3 (+2.3%) |
| plain, full logits | 99.1 | 93.3 |
| plain, top-k | 99.6 (+0.5%) | 94.1 (+0.8%) |
| Qwen3.8 MTP n3 (1 pair) | 49.4 -> 53.2 | - |

Acceptance is unchanged (74/105, 144/221). Prefill is unchanged. One plain top-k run (81.9 at L1, with prefill down too)
was an environment outlier and was repeated. Trace: the wait after the Vulkan0 verify graph fell from 465
to 59 us. `lang_ab.py` chat (400 tokens): MTP +3-4%, plain +1.7-2%.

**Artifacts:** `d147-iq4xs/d162_d165_h5_*`, `d162_d165_h5q38_*`, `d162_d165_h5_default`,
`build_logs/d165-decode/h5_paths.py`, `lang_ab.py`, `runs/d165-tl_h5_mtp*`.

### 8.8 G1, step 1: the hc scale/sigmoid chains (2026-12-12, on by default)

**Census** (`GGML_VK_PERF_LOGGER`, Q4, plain decode, `build_logs/d165-decode/g1_census.py`). Per token there are
2189 dispatches and about 11 ms of GPU time. The big mat-vecs take about 8 ms. Roughly 1500 small ops at 1.2-2 us
take 2.5-3 ms. The largest group comes from the hyper-connections (80 calls per token, 40 layers x 2):

- mix: `matvec -> SCALE(1/4) -> SILU`;
- combine: `SIGMOID -> SCALE(2) -> DSV4_HC_POST`.

**Why the D147 fusion never fired.** One mat-vec produces the hc_down and hc_inject rows, and a single
`SCALE(1/hc)` was applied to it. Both views (lo and inject) read that scale, so neither chain could
fuse.

**Change.**
- qwen4exp applies the 1/hc per branch: to lo in `build_hc_mix`, and to inject in `build_hc_combine`
  right before its sigmoid. Each element gets the same product. `LLAMA_QWEN4_HC_SPLIT_SCALE=0`
  restores the old form.
- Vulkan fuses `SCALE -> SILU` and `SCALE -> SIGMOID`: `silu.comp` and `sigmoid.comp` first compute
  the same `x*s + b` as `scale.comp`.
- Vulkan fuses `SCALE -> DSV4_HC_POST`: the post weights are multiplied by the exact factor 2 inside
  the shader.
- `GGML_VK_G1_FUSION=0` turns the three fusions off.
- Dispatches per token: 2189 -> 2031.

**A trap found on the way.** The D147 fusion `SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST` (one shader)
started to fire with the new graph form. A sigmoid computed inside the hc_post shader is not bit-identical
to the SIGMOID kernel in every graph:
- plain decode text was identical;
- the MTP draft/verify graphs changed their text and acceptance.

With every Vulkan fusion off, the old and the new graph forms give identical MTP text. So the graph
change is exact, and the difference came from the in-shader sigmoid. That fusion is now off by default
(`GGML_VK_HC_GATE4=1` turns it on). It never fired in decode before G1.

**MTP text is chaotic in the last bit.** Even an untaken branch added to `sigmoid.comp` changed the MTP
text of the old graph form, with no fusion active. Qwen4 is chaotic (D163: QSA indexer top-k plus MoE
top-k; upstream ub512 vs ub1024 has KLD 0.016). A one-bit difference in a draft graph changes a draft
token. That changes the verify batch shape, and with it the greedy path. Byte-identical MTP text is
therefore not a usable gate for kernel changes. The gate is plain-decode text plus the D163 KLD.

**Quality.**
- Plain decode text: 8/8 `lang_ab.py` cases (Russian, code, English; greedy and sampled) identical to
  the H5 build.
- Answers harness L1/L3: identical in every pair, record answers pass.
- KLD (`build_logs/d165-decode/ppl.ps1`, Q4, f8 KV, wikitext 3x16K). The reference is the same build in
  the old form with the G1 fusions off:

| Run | Max KLD | Same top p | RMS Δp | PPL |
| --- | ---: | ---: | ---: | ---: |
| G1 (default) | 0.000004 | 100.000% | 0.000% | 5.8392 (reference 5.8392) |
| noise floor: reference config at ub 512 | 1.66 | 94.51% | 3.58% | 5.8428 |

**Speed** (`run.ps1`, Q4, two cards, 98K, ABBA, 2 runs each, old form + G1 off vs default):

| Run | L1 decode | L3 decode | Accepted L1, L3 |
| --- | ---: | ---: | --- |
| MTP n2, old | 123.3 | 122.8 | 73/107, 144/221 |
| MTP n2, G1 | 126.8 (+2.9%) | 128.2 (+4.4%) | 72/109, 147/214 |
| plain, old | 98.5 | 94.4 | - |
| plain, G1 | 101.5 (+3.1%) | 93.5 (noise: runs 91.3-95.6) | - |

`test-backend-ops` on Vulkan0: DSV4_HC_POST 19/19, SCALE 4/4, SIGMOID 4/4, SILU 4/4.

**Next in G1:** the remaining small ops (CPY 69, ADD 99, GLU 79, RMS_NORM(128) 58, SET_ROWS 40,
CONCAT 40, FILL 30 per token).

**Artifacts:** `d147-iq4xs/d162_d165_g1_*`, `build_logs/d165-decode/ppl/q4_g1*`, `runs/d165-perf_g1*`,
`g1_census.py`, `ppl.ps1`.

### 8.9 G1, step 2: the GDN state goes straight into the cache (2026-12-12, on by default)

**Finding.** `GGML_VK_NODE_DUMP=N` dumps the dispatch sequence of one decode graph, and
`build_logs/d165-decode/g1_nodes.py` reads it. In each of the 29 GDN layers the fused delta-net kernel
writes its new state (128 x 128 x 32 f32 = 2 MiB) into the scratch result. A separate `CPY` then copies
it into the recurrent cache. Per layer that is 8 MiB of traffic (read the state, write the scratch, read
it, write the cache) and one more dispatch. D147 made the state read in-place; the write was still a copy.

**Change (Vulkan only, no graph change).**
- `GATED_DELTA_NET` and the `CPY` of its state rows are fused (`GDN_STATE_CPY`). The kernel writes
  the final state through a new binding 11 straight into the CPY destination. Without the fusion that
  binding points at the scratch result at `s_off`, as before.
- The replay with keep (MTP verify, rs_replay) writes the state after the replay to the same rows and
  is fused too.
- Each invocation reads its state elements at the start and writes the same elements at the end. So
  writing over an in-place state source (the same cache rows) is race-free.
- The fusion is checked once per graph (`ggml_vk_find_gdn_state_cpy`):
  - the CPY is the next dispatched node and reads exactly the state rows;
  - nothing else reads those rows;
  - no other input overlaps the destination;
  - the state source is either exactly the destination rows or disjoint from them;
  - the destination is not host memory.
- `GGML_VK_GDN_STATE_FUSE=0` turns off just this fusion; `GGML_VK_G1_FUSION=0` turns off all G1
  fusions.
- Plain decode fuses 28 of the 29 layers (dispatches per token 2031 -> 2003). In the remaining layer the
  graph reorder places `SIGMOID(z)` between the GDN and its CPY.

**A rejected reorder rule.** A rule that kept the GDN, its views and the CPY in one block also fused the
29th layer. But it moved `SIGMOID(z)` next to its `MUL`, so the `SIGMOID_MUL` fusion fired there. That
fusion is not bit-identical to the two kernels, and the MTP text changed. With the rule off (and with only
the part that stops pulling the GDN forward), all MTP texts were identical. The rule is removed; the graph
order is unchanged.

**Quality: bit-exact.**
- `lang_ab.py`, 16 cases (Russian essay, Russian tech, code, English; greedy and sampled; with and
  without MTP): identical text, with the fusion off (`nog1`) and on, and identical to the step 1 build.
- KLD against the G1 reference: the same as step 1 (max 4e-6, same top p 100%, PPL 5.8392). Prefill
  ubatches fuse too, and they add no difference.
- Answers L1/L3 correct. `test-backend-ops -o GATED_DELTA_NET` 35/35 on Vulkan0 and Vulkan1.

**Speed.**

| Run | Fusion off | GDN_STATE_CPY | Change |
| --- | ---: | ---: | --- |
| plain, 16K chat, 4 prompts, ABBA | 109.0 | 110.9 | +1.7%, every prompt |
| MTP n2, 16K chat, ABBA | 114.4 / 133.0 / 140.4 / 134.0 | 115.5 / 134.5 / 141.8 / 135.3 | about +1.0% |
| plain, 98K, `run.ps1` ABBA r2, L1 / L3 | 101.5 / 92.3 | 101.4 / 96.5 | in the noise (L3 runs 90.1-97.1) |
| MTP n2, 98K, L1 / L3 | 124.5 / 127.2 | 124.4 / 127.9 | in the noise |

The perf logger shows GDN 7.45 -> 6.7 us and the copies 0.262 -> 0.123 ms per token. Its serialized timing
overstates the gain: in a normal run the CPY overlapped the next independent nodes.

**G1 is closed (2026-12-13).** The small ops left per token (ADD 99, GLU 79, RMS_NORM(128) 58 + SCALE 58 of
the GDN l2 norm, SET_ROWS 40, CONCAT 40, FILL 30, the conv-state CPY 29) are worth about 0.5-0.7% each:

- `ADD -> SOFTPLUS_MUL` needs a third input in the shared `unary_mul` shader;
- `SIGMOID_MUL -> ADD` risks the exact result: the compiler can contract the multiply and the add into an fma;
- `RMS_NORM -> SCALE` needs an optimizer exception and a scale variant of `rms_norm.comp`.

The gain does not justify the risk to the exact result.

**Artifacts:** `d147-iq4xs/d162_d165_g1gdn_*`, `build_logs/d165-decode/ppl/q4_g1gdn.log`,
`runs/d165-perf_g1{d,e,f,g}_*`, `g1_nodes.py`, `g1_nodes_none*.txt`.

### 8.10 G5, step 1: the indexer reads its keys straight from the cache (2026-12-13, on by default)

**Where L3 decode goes.** Plain decode is about 0.8 ms per token slower at L3 (64K) than at L1
(8K). The perf logger (`runs/d165-perf_g5_l3_none*` against `d165-perf_g1g_none*`) puts the growth in
four places:

| Op (per token) | L1 | L3 |
| --- | ---: | ---: |
| FLASH_ATTN_EXT (sparse, 10 layers) | 0.17 ms | 0.38 ms |
| GET_ROWS (24) | 0.08 ms | 0.28 ms |
| TOP_K (11) | 0.07 ms | 0.17 ms |
| LIGHTNING_INDEXER (10) | 0.07 ms | 0.18 ms |

The GET_ROWS growth is one gather per QSA layer. `gather_pooled` copies all pooled indexer keys of the
cache every token: q8_0 rows become f32, 4x the bytes (16128 x 128 values at 64K). The indexer then reads
the f32 copy once.

**Change (Vulkan only, the graph stays the same).**
- A prepass (`ggml_vk_find_li_gather`) finds a `LIGHTNING_INDEXER` whose keys come through reshapes from
  such a GET_ROWS.
- It requires that the GET_ROWS result has no other reader and is no graph output, and that nothing between
  the two nodes writes the cache or the indices.
- The GET_ROWS is then skipped. The indexer reads the cache rows through the indices (binding 5, `use_idx`)
  and dequantizes q8_0 itself.
- The keys get the same values: `d*q` is exact in f32, and both paths round the key to f16 in the shader.
- The barrier logic also checks the sources of the skipped GET_ROWS.
- The key tile loads issue all row offsets first and all loads second, so the dependent loads overlap.
- `GGML_VK_LI_GATHER_FUSE=0` turns it off.

**A host-side trap.** The first version checked the readers of each candidate with a pass over the whole
graph, about 1000 nodes x 10 sources for each of the 5 indexers of a graph. On short chats that cost
1.1% of decode (110.1 vs 111.3 tok/s, ABBA), because decode here is bound by the host. One pass for all
candidates removed it (111.4 vs 111.4). Graph prepasses must stay linear in the node count.

**Quality: bit-exact.**
- lang_ab, 16 cases (Russian, code, English; greedy and sampled; with and without MTP): the same text with
  the fusion on and off, and the same hashes as the G1 step 2 build.
- `run.ps1` answers: the same texts in every pair, also against the G1 step 2 build; the same acceptance.
- KLD: max 0.000004, same top-1 100%, PPL(Q) 5.839157, as G1 step 2.
- `test-backend-ops -o LIGHTNING_INDEXER`: 300/300 on both cards with the fusion on and off. 36 new cases
  (`test_lightning_indexer_gather`) run the GET_ROWS + reshape + indexer chain for q8_0, f16, f32 and q4_0.

**Correction (D166).** All the checks above ran at ubatch 1024 or less. With a larger ubatch (the one-card
serve plans use 4096), the QSA prefill is chunked: one indexer per 1024-token slice, all reading the same
gathered keys. The scheduler can put the slices in different graph splits, and the reader check sees only
the current graph. The GET_ROWS was then skipped, and the slices in the next split read stale keys:
- Q4 KLD 0.036 instead of 0.019;
- top-1 92.6% instead of 94.3%.

The fix: no fusion for an indexer that scores only a slice of its query. See D166.

**Speed** (Q4, two cards, 98K, `run.ps1`, ABBA, 2 runs each; a PalServer game server was running in the
background for all runs):

| Run | Off | On |
| --- | ---: | ---: |
| plain L1 | 102.97 | 102.84 (noise) |
| plain L3 | 96.12 (95.8, 96.5) | **98.09** (98.0, 98.2), +2.0% |
| MTP n2 L1 | 124.32 | 125.54 (noise) |
| MTP n2 L3 | 129.44 | 129.22 (noise; runs 127.8-130.7) |
| 16K chat, plain (lang_ab) | 111.4 | 111.4 |

The logger shows GET_ROWS + indexer at L3 going from 0.456 to 0.270 ms per token. The gain grows with the
context, because the copy is proportional to the number of pools.

**Rejected on the way: TOP_K_MASK.** The logger put `TOP_K_MASK` at 29 us per call (0.3 ms per token,
3% of GPU time) at every context length. Three variants did not change that number:
- a fill pass plus a keep pass;
- chunked workgroups;
- batched loads.

Probes showed the time depends on the mask content, not on the shader work. A probe that skipped the keep
pass gave +1.4% end to end, but its all -inf mask also turns the attention output into NaN, so that number
is not the cost of the op. The real variants gave at most +0.2% (noise). The change was removed
(`build_logs/d165-decode/g5_topk_mask_rejected.patch`). Lesson: logger times of small kernels are not a
budget; check them end to end before optimizing.

**Next in G5:** sparse FA at L3 (0.38 ms per token against 0.17 at L1, although it reads only the selected
cells; first check which part grows, the mask compaction or the attention), then TOP_K over 16K pools.

**Artifacts:** `d147-iq4xs/d162_d165_g5_*`, `build_logs/d165-decode/ppl/q4_g5li.log`,
`runs/d165-perf_g5*`, `series_speed.py`, `g5_topk_mask_rejected.patch`.

### 8.11 G5, step 2: the sparse FA index list in one read (2026-12-13, on by default)

**Where the time went.** At L3 (64512 cells) decode attention is sparse:
- `TOP_K_MASK` keeps 2051 cells (512 pools of 4 plus the 3-cell tail);
- `flash_attn_sparse_compact` lists them;
- the cm1 kernel attends over them in 33 splits of one 64-cell block;
- a reduce adds the splits.

At L1 (up to 9K cells) the attention stays dense, because f8 KV needs KV >= 16 x n_kv_max for the sparse
route. The logger cannot split one op, so temporary GPU timestamps were placed inside the FA op (logger
off). Per call:
- compaction 20 us on Vulkan0 and 32 us on Vulkan1;
- attention 3-6 us;
- reduce 2-6 us.

One workgroup scanned the whole 64K mask row twice (count, then write), one dependent step at a time.
Timestamps inside one op are not exact either: part of one kernel lands in the next interval. Only the
sums of intervals were stable, so the decision was made end to end.

**Change.** Subgroup path of `flash_attn_sparse_compact.comp`:
- The row is read in rounds of 16 subgroups x 64 steps x 64 lanes (65536 cells).
- Each lane issues its 64 loads at once and keeps the selection as bits, so the row is read once.
- Counts come from ballots. Slots follow the same ascending order (round, subgroup, step, lane).
- The list (ascending, -1 padded, cut at n_kv_max) is the same as before, so the attention is
  bit-identical.
- There is no switch, because only the kernel changes. The fallback without subgroups is unchanged.
- Compaction plus attention per call: 20-23 us instead of 26-36 us.

UNROLL=8 in the old two-pass scan was tried first and changed nothing.

**Quality.**
- In one binary, with the old shader behind a temporary switch: `run.ps1` L3 answers identical in every
  ABBA pair, plain and MTP, same acceptance 146/216. Also identical to the G5 step 1 build and to the final
  clean build.
- KLD: max 0.000004, same top-1 100%, PPL(Q) 5.839157.
- `test-backend-ops -o FLASH_ATTN_EXT -p "n_kv_max=[1-9]"`: 15/15 on both cards. Three new cases cover a
  64K decode, a 64K MTP verify (3 rows, KV 64519) and 98307 cells (two rounds).

**Speed** (Q4, two cards, 98K, `run.ps1`, L3, ABBA, 2 runs each, old shader vs new):

| Run | Old | New |
| --- | ---: | ---: |
| plain L3 | 98.98 (100.20, 97.75) | **101.53** (101.48, 101.57), +2.6% |
| MTP n2 L3 | 132.45 (132.41, 132.49) | 133.31 (133.67, 132.94), +0.6% |

The final clean build gave 101.24 and 133.39. MTP L3 is higher here than in 8.10 (129.2) because the
session differs; compare only within one table. L1 does not change (dense attention).

**Lesson.** When a tool cannot separate a cost, put the old variant behind a temporary switch in the same
binary and measure end to end.

**TOP_K over the pools: no decode gain, G5 closed.** The logger put the QSA `TOP_K` (512 of 16128 pools)
at 16 us per call. For k = 512 the tournament path makes five dependent passes (16128 -> 8192 -> 4096 ->
2048 -> 1024 -> 512). An exact rewrite has to keep the tournament's tie order: equal scores are taken by
their position in each pass, and identical pooled keys (repeated text) do give equal scores. Before
building one, the ceiling was checked: a temporary switch sent the op to the one-pass radix select.

| Run (Q4, two cards, 98K, L3 plain, ABBA) | Tournament | Radix |
| --- | ---: | ---: |
| decode | 101.39, 101.36 | 99.96, 101.36 |
| prefill | 4749, 4690 | 4995, 5038 |

Decode does not move, so the five passes cost almost nothing end to end; nothing was changed. The radix
select made the 64K prefill about 6% faster (the prefill top-k runs over 1024 rows per ubatch), but the
bench text differed (the record answers did not). The tie order is not the same, so it is not taken. It
stays an open prefill lead: a radix select with the tournament's tie order.

G5 is closed (2026-12-13): steps 1-2 are in; TOP_K_MASK (8.10) and decode TOP_K gave nothing end to end.

**Artifacts:** `d147-iq4xs/d162_d165_g5c_*`, `d162_d165_g5tk_*`, `build_logs/d165-decode/ppl/q4_g5c.log`,
`runs/d165-ts_g5*`, `runs/d165-perf_g5*`.

### 8.12 H4, step 1: cheaper graph recording on the host (2026-12-13, on by default)

**Where the host time went.** A temporary TSC profiler of `ggml_backend_vk_graph_compute` (patch kept in
`build_logs/d165-decode/h4_hostprof.patch`, `GGML_VK_HOST_PROF=1`) split the recording of one decode graph
(Q4, two cards, L1, plain):

| Part, us per graph | Vulkan1 (2801 nodes) | Vulkan0 (2646 nodes) |
| --- | ---: | ---: |
| total | 3662 | 2398 |
| op setup (all `ggml_vk_*` op functions) | 1392 | 1250 |
| of it FLASH_ATTN_EXT route (5 calls) | 307 | 303 |
| submits | 1144 (69 per graph) | 183 (12 per graph) |
| fusion matching | 331 | 290 |
| hazard tracking | 310 | 274 |
| descriptor updates | 58 | 52 |
| command recording | 339 | 306 |

The descriptor updates (upstream #29280) cost only 50-60 us per graph here, so that lever is not worth it.
Two things were real waste:

1. **`getenv` on every call.** One `getenv` costs 2.7 us in this process (UCRT scans the environment under
   a lock). The FA path read about 20 variables per call (`GGML_VK_FA_*` tuning knobs), the matmul path
   `GGML_VK_MM_*`, CONCAT `GGML_VK_CONCAT_FAST`. `ggml_vk_getenv` (vk_common.inc) reads each variable once
   and returns that first value, like the `static const` reads elsewhere; the getenv calls of
   `vk_dispatch.inc`, `vk_pipeline.inc`, `vk_op_pipeline.inc` and `vk_transfer.inc` go through it. FA route
   307 -> 7 us per graph; recording -390 us (Vulkan1) and -444 us (Vulkan0) per graph. A variable changed
   after the first read is no longer seen, as with the existing static reads.
2. **Submit budget from the wrong graph.** The FLOPs budget per command buffer was `last_total_flops / 40`
   of the previous graph on that backend. Vulkan1 runs a 142-node graph before every decode graph, so the
   decode graph got a tiny budget and closed a command buffer after nearly every matmul: 68 of its 69
   submits came from the FLOPs rule. The budget now comes from the last graph with the same node count
   (`flops_by_nodes`): 12 submits, recording 3276 -> 2138 us per graph on Vulkan1.

Neither changes any computation, so there is no switch.

**Quality.** `run.ps1` answers identical in every pair (old path, getenv cache, both), plain and MTP, L1
and L3, also for the final clean build; MTP acceptance unchanged (69/115 at L1, 146/216 at L3). KLD max
0.000004, same top-1 100%, PPL(Q) 5.839157. `test-backend-ops -o FLASH_ATTN_EXT` 4333/4333 on both cards.

**Speed** (Q4, two cards, 98K, `run.ps1`, in one binary with temporary switches; L1 A,B,C,C,B,A, L3
A,C,C,A; A = old, B = getenv cache, C = both):

| Run | A | B | C |
| --- | ---: | ---: | ---: |
| plain L1 | 106.25 | 106.68 | **109.75** (+3.3%) |
| MTP n2 L1 | 128.50 | 129.78 | **132.98** (+3.5%) |
| plain L3 | 101.35 | - | 101.52 (noise, GPU-bound) |
| MTP n2 L3 | 133.38 | - | **136.72** (+2.5%) |

Prefill L1 also gained about 1% (5062 -> 5110). Final clean build: plain L1 109.45, MTP L1 132.21, plain L3
102.18, MTP L3 136.66.

**Left in H4.** After step 1 Vulkan1 records a decode graph in about 2.1 ms (op setup ~1.0 ms, fusion
matching 0.3 ms, hazard tracking 0.3 ms, command recording 0.3 ms) against 4.2 ms of GPU time, so plain
decode at L1 is close to GPU-bound. Next candidates: replaying recorded command buffers for repeated
graphs (upstream #34011) for the small MTP draft graphs, and a cheaper fusion matcher.

**Artifacts:** `d147-iq4xs/d162_d165_h4_*`, `build_logs/d165-decode/h4_abba_L1.txt`, `h4_abba_L3.txt`,
`h4_hostprof.patch`, `runs/d165-hp_h4*`, `ppl/q4_h4.log`.

### 8.13 H4, step 2: command buffer replay (2026-12-13, on by default)

**Ceiling first.** `build_logs/d165-decode/tl_bubble.py` splits every idle gap of the GPU timeline
(`GGML_VK_TIMELINE=1`) at the host time of the `graph_compute` call that ends it: the part before the call is
sampling and llama.cpp work, the part after it is recording plus submit. Q4 L1 after step 1:

| Lane | GPU busy | idle | record+submit part | biggest recording gap |
| --- | ---: | ---: | ---: | --- |
| plain | 89.8% | 119 ms of 1166 | 57.7 ms (4.9%) | Vulkan1 142-node graph -> its 2801-node graph, 211 us x 127 |
| MTP n2 | 84.3% | 155 ms of 987 | 57.7 ms (5.8%) | Vulkan1 199-node graph -> 3680-node verify graph, 244 us x 58 |

The Vulkan1 -> Vulkan0 gaps (184 us plain, 111 us MTP) are the H2 relay latency, not recording, so the
reachable part was about 2.5% plain and 1.5-2% MTP.

**Port.** Upstream #34011 (`build_logs/d165-decode/upstream_pr34011/pr34011.diff`): the first computation of
a graph is recorded normally, the second one is recorded into its own command pool and descriptor pools without
`ONE_TIME_SUBMIT` (the capture), later computations with the same nodes submit the captured command buffers
without recording. A graph is looked up by its first node and node count; an unchanged scheduler `uid` skips
the node comparison, a new one compares every node (`ggml_tensor` plus the shapes, buffers and data of its
sources). Changes for the fork:

- Work queued before the graph (H1 input copies, H2 cross-device waits, transfer-queue wait) is not part of
  the capture. A capture starts with a full barrier and an empty hazard tracker, so it does not lean on
  barriers of earlier graphs; after a replay the next recorded graph starts with a full barrier too, since the
  tracker never saw the replay's writes.
- Every destroyed `vk::Buffer` bumps `ggml_vk_buffer_destroy_count`; a capture made before a destroy is
  dropped and recorded again (a new buffer can get the old handle).
- Not captured: graphs above 100 GFLOP (prefill ubatches; they are GPU-bound, and a rebuilt prefill graph is
  not even compared node by node), graphs whose submissions signal semaphores or carry host copies, KV/expert
  prefetch; reuse is off for contexts with decode KV block caches, expert caches or the disk tier, and with the
  perf logger or the timeline trace.
- **Submit layout.** Upstream submits every captured command buffer on its own ("a single submit is slower" on
  RTX 5090). Here that lost MTP decode, because each `vkQueueSubmit` costs 15-60 us on RX 9070 XT / Windows and
  the pending input copies went in an extra one. Kept: the pending work and the command buffers up to the
  almost-ready point in one batch, the rest in a second one. L1 A/B in one binary (O,R,S,T,T,S,R,O):

| L1 | off | R: upstream | S: pending + first buffer, then one per buffer | T: two batches |
| --- | ---: | ---: | ---: | ---: |
| plain | 108.93 | 110.43 (+1.4%) | 110.36 (+1.3%) | **112.51 (+3.3%)** |
| MTP n2 | 131.72 | 130.17 (-1.2%) | 130.86 (-0.7%) | 132.21 (+0.4%) |

`GGML_VK_GRAPH_REPLAY=0` turns it off; `GGML_VK_GRAPH_REPLAY_STATS=1` logs replays, captures and recorded
graphs every 200 graphs and at exit; `GGML_VK_GRAPH_REPLAY_MAX_GFLOP` moves the capture limit (0: none).

**Quality.** A replay submits the captured commands in the captured order, so results are the same bits:
`run.ps1` answers identical in every pair of every round (L1, L3, plain, MTP; 41 pairs), MTP acceptance
unchanged (69/115, 146/216). Perplexity with the limit off (`GGML_VK_GRAPH_REPLAY_MAX_GFLOP=0`, so the full
512-token graphs are captured and replayed: 22 replays on Vulkan1): PPL(Q) 5.839157, KLD max 0.000004, same
top-1 100%. `test-backend-ops` FLASH_ATTN_EXT 4333/4333 and LIGHTNING_INDEXER 300/300 on both cards. In decode
about 85-90% of the graphs are replayed (stats: plain L1 165 of 200, MTP L1 176 of 200).

**Speed** (Q4, two cards, 98K, `run.ps1`, final code, O,T,T,O in one binary):

| Run | off | replay | change |
| --- | ---: | ---: | ---: |
| plain L1 | 109.44 | 112.41 | **+2.7%** |
| MTP n2 L1 | 132.25 | 131.68 | -0.4% (three rounds: -0.4, +0.2, +0.4; noise) |
| plain L3 | 102.34 | 105.66 | **+3.2%** |
| MTP n2 L3 | 136.62 | 139.28 | **+1.9%** |

Prefill within +-0.3%. The earlier round (before the 100 GFLOP fast path) gave the same decode picture: plain
L1 +2.7%, L3 +3.0%, MTP L3 +1.9%. MTP L1 does not gain: its 8K steps are short and their idle time is the
host work before each graph (sampling, draft bookkeeping), which replay does not touch.

**H4 closed.** The fusion matcher (0.3 ms per big graph) now runs only on the first two computations of a
graph; nothing else in recording is left on the critical path of the measured lanes.

**Artifacts:** `d147-iq4xs/d162_d165_h4r*`, `d162_d165_h4v_*`, `d162_d165_h4t_*`, `d162_d165_h4f_*`;
`build_logs/d165-decode/h4v_L1.txt`, `h4t_L1.txt`, `h4t_L3.txt`, `h4f_L1.txt`, `h4f_L3.txt`, `h4_abba.ps1`,
`tl_bubble.py`, `tl_seq.py`, `runs/d165-tl_h4r_*`, `ppl/q4_h4r_forced2.log`.

### 8.14 G3: MoE expert kernels (2026-12-13, closed without a code change)

**Census.** `GGML_VK_PERF_LOGGER_CONCURRENT=1` times every group of nodes between two real barriers, so
kernels that run side by side are timed together (`build_logs/d165-decode/g3_conc.py`). Plain L1, Q4, two
cards: 9.70 ms GPU per token in 1383 groups.

| Class | ms per token | share |
| --- | ---: | ---: |
| dense mat-vec (q8_0 projections, hc) | 3.94 | 40.6% |
| everything else (norms, hc mixing, GDN, small ops) | 2.88 | 29.7% |
| MoE gate/up (two MUL_MAT_ID in one group) | 0.87 | 8.9% |
| LM head | 0.81 | 8.3% |
| MoE down (+ shared expert in the same group) | 0.62 | 6.4% |
| attention/QSA | 0.58 | 6.0% |

**What was tried (all exact or checked for exactness):**

- **#33704 / #31022, dequantize once per row:** already in the fork (D146: column-inner loop in
  `mul_mat_vec.comp` for 8-value quants and in `mul_mat_vecq.comp` for K-quants). Nothing to port.
- **Rows per workgroup of the MoE mat-vec** (each row is still summed by the same threads, so results do not
  change): integer-dot rows 2/4/8 made gate/up 0.867 -> 0.882/0.930/1.030 ms; K-quant rows 1 or 4 slower; IQ
  rows 8 made gate/up 0.776 ms but the rest grew, total 9.78 against 9.70. Rejected
  (`g3_mmvid_rows_rejected.patch`).
- **Wider graph reorder** (`ggml_vk_graph_optimize` looks 40 nodes ahead instead of 20, so the shared expert
  joins the routed experts' groups; the UNARY_MUL pairs were kept identical because that fusion is not exact):
  groups 1383 -> 1241 and logger GPU sum 9.71 -> 9.30 ms, but the wall clock did not follow: plain L1
  112.1/112.4 -> 111.8/110.7 tok/s, MTP L1 132.0/132.2 -> 125.4/125.5 (acceptance 69/115 -> 67/119), and the
  answers changed (the last GDN layer fused its state copy, other nodes moved). Rejected
  (`g3_graph_window_rejected.patch`). The concurrent logger's sum is not the wall clock for small groups.
- **#33745 fused gate+up and down+expert sum:** here gate and up already run in one barrier group, the router
  weight is fused into down (MUL_MAT_ID_MUL) and the expert sum is one MULTI_ADD. What is left is the SWIGLU
  (39 x ~1.7 us) and MULTI_ADD (41 x ~1.9 us) dispatches, about 0.14 ms per token (1.4% of GPU time), and an
  exact version needs new kernels that keep the summation order. Parked.

**Artifacts:** `build_logs/d165-decode/g3_conc.py`, `g3_items.py`, `g3_rows.ps1`, `g3_rows_1.txt`,
`g3_win.ps1`, `g3_win_1.txt` .. `g3_win_3m.txt`, `g3_abba.ps1`, `g3_abba_L1.txt`, `g3_dump.ps1`,
`d147-iq4xs/d162_d165_g3_*`.

### 8.15 M6, step 1: verify rows use the decode kernels (2026-12-13, on by default)

**Census of the verify graph** (`build_logs/d165-decode/m6_conc.py`, MTP n2 = 3 rows, both devices, per step):

| Class | L1 ms | L3 ms |
| --- | ---: | ---: |
| dense mat-vec | 5.56 (40.6%) | 4.58 (33.6%) |
| everything else | 3.34 | 3.91 |
| MoE gate/up | 1.66 | 1.66 |
| MoE down (+ shared expert) | 1.32 | 1.33 |
| LM head | 0.80 | 0.83 |
| attention/QSA | 0.77 (5.6%) | 1.04 (7.6%) |
| total | 13.70 | 13.62 |

(The L1 column is the old rule, the L3 column the new one.)

**Lever.** `ggml_vk_should_use_mmvq` returned true for every batch above one column. A verify row of a q8_0
weight (all dense projections) or of k < 2048 (MoE down, k = 512) was therefore computed from a q8_1 copy of
the activations, with a quantize dispatch and a barrier before it, while decode computes the same row from the
f32 activations. On AMD, 2..4 columns (n_max 1..3) now take the one-column rule. Plain decode (one column) is
untouched; `GGML_VK_MMVQ_BATCH_AS_VEC=0` restores the old rule. Logger, L1: 13.70 -> 13.19 ms per step (dense
mat-vec 5.56 -> 4.57 ms; the big q8_0 kernels are 2-5% slower per call, the quantize dispatches go away).

**Speed** (Q4, two cards, 98K, `run.ps1`, alternating in one binary):

| Run | old | new | change |
| --- | ---: | ---: | ---: |
| MTP n2 L1 | 132.09 / 132.05 | 134.92 / 134.34 | **+2.0%** |
| MTP n2 L3 | 139.17 / 138.88 | 139.95 / 142.08 | **+1.4%** |
| MTP n3 L1 (4 columns) | 125.56 / 126.42 | 125.84 / 125.55 | 0 |
| plain L1 | 112.47 / 112.67 | 112.51 / 112.15 | 0, answers identical |

Acceptance in the bench unchanged (69/115 -> 69/114, 146/216 -> 146/217). Prefill unchanged.

**Quality.** Greedy MTP should reproduce plain decode, so the reference is plain decode itself: perplexity
logits with `-ub 1` (wikitext-2, 4 x 4096, f8 KV), compared with `-ub 3` / `-ub 4`, where every ubatch is a
verify-shaped batch:

| Against ub 1 | mean KLD | 99.9% KLD | max KLD | same top | RMS dp |
| --- | ---: | ---: | ---: | ---: | ---: |
| ub 3, old rule | 0.0221 | 0.744 | 1.746 | 94.59% | 4.16% |
| ub 3, new rule | **0.0096** | 0.424 | 1.122 | **96.09%** | 2.86% |
| ub 4, old rule | 0.0222 | 0.841 | 1.673 | 94.26% | 4.14% |
| ub 4, new rule | **0.0093** | 0.403 | 1.185 | **96.24%** | 2.86% |
| ub 1024 (prefill) | 0.0175 | 0.616 | 1.336 | 94.64% | 3.85% |

The new verify drifts from plain decode less than the fork's own prefill does (the D163 noise floor of Qwen4
path changes is about 0.016); the old one drifted more, because the q8_1 copy is a lossy step that decode does
not have.

**Against a more precise model.** Reference: Q6_K_XL logits with f16 KV (prefill ub 1024, same text, it fits
both cards at 4K: 13.5 + 14.4 GB). Q4 runs with f8 KV; `cmp_kld3.cpp` compares two runs token by token against
the reference, so the noise of the text cancels in the paired difference (8188 tokens):

| Q4 run vs Q6 | mean KLD | 99.9% KLD | max KLD | same top as Q6 |
| --- | ---: | ---: | ---: | ---: |
| plain decode (ub 1) | 0.03813 | 1.32 | 4.73 | 92.33% |
| verify, old rule (ub 3) | 0.04162 | 1.66 | 5.95 | 92.28% |
| verify, new rule (ub 3) | **0.03811** | 1.07 | 3.18 | 92.42% |
| verify, old rule (ub 4) | 0.04057 | 1.21 | 4.54 | 92.05% |
| verify, new rule (ub 4) | **0.03793** | 1.11 | 3.36 | 92.61% |
| prefill (ub 1024) | 0.03958 | 1.44 | 4.79 | 92.29% |

Paired: old verify - plain decode +0.00349 +- 0.00077 (4.5 sigma, plain closer on 55.5% of tokens); new verify
- plain decode -0.00002 +- 0.00054 (0 sigma); new - old -0.00351 +- 0.00088 (4.0 sigma, new closer on 55.9%).
Perplexity on the real next token is the same for all three within 0.1 sigma (5.6148 / 5.6155 / 5.6165,
Q6 5.6178). So the old MTP verify was about 9% further from the precise model than plain decode, and the new
one is exactly as close as plain decode: MTP output quality now equals the quality without MTP.

**Greedy chat, 52 prompts** (`m6_agree.py --big`: 26 Russian, English, code, arithmetic, translation; 400
tokens). Acceptance is a speed figure (with greedy decoding the text is always the verify's top-1; drafts only
decide how many tokens a step yields), and the two variants write different texts, so it is compared per prompt:
59.6% -> 59.0%, paired difference -0.21 +- 0.50 points (higher on 22, lower on 30 prompts): no change. tok/s
+1.2% on average. Shared prefix with the plain text 7563 -> 10407 characters. Chinese words inside Russian
answers: plain 1, old 1, new 2 in 26 answers (`m6_lang_ctx.py`: "完整", "好", "开销", "入侵"), the known rare
Qwen4 language slip, present without MTP too; Latin words 60 / 53 / 61 (technical terms). The earlier 12-prompt
run (acceptance 58.5% -> 56.7%) was the same noise on a smaller sample.
`test-backend-ops` MUL_MAT 944/944 and MUL_MAT_ID 771/771 on both cards.

**The rest of M6:**

- **#30190 (verify rows and GQA heads in one FA tile), split-K for GQA:** the sparse QSA attention keeps FA at
  about 35 us per call in the verify graph, 0.35 ms per step at L3 (2.6%); a fold could save at most half of
  it. Split-K does not apply (the sparse path reads only the selected cells). Not taken.
- **#31750 (K/V-only MTP catch-up):** the catch-up graph runs the MTP block over the 3 verified rows with
  no output rows requested and costs 0.41 ms per step. Only its K/V (and indexer key) writes are used; the
  attention, indexer scoring, MoE and hc mixing after them could go, about 0.25-0.3 ms per step (an estimated
  1.5-1.8% of MTP decode). Done in 8.16.
- Each draft graph is about 0.95 ms, 0.81 ms of it the full LM head; that is the M3 lever, rejected for quality.

**Artifacts:** `build_logs/d165-decode/m6_conc.py`, `m6_conc.ps1`, `m6c_mtp_L1_*_census.txt`,
`m6c_mtp_L3_base_census.txt`, `m6_abba.ps1`, `m6_abba_L1.txt`, `m6_abba2.ps1`, `m6_abba2_L3.txt`,
`m6_abba2_L1n3.txt`, `m6_agree.py`, `m6_agree_*.json`, `m6_agree_big.txt`, `m6_lang_ctx.py`,
`m6_textdiff.py`, `m6_q6kld.ps1`, `m6_q6kld_f8.txt`, `cmp_kld3.cpp`, `ppl/m6_*.log`, `m6_tbo_*.txt`,
`d147-iq4xs/d162_d165_m6_*`, `d162_d165_m6b_*`.

### 8.16 M6, step 2: the MTP catch-up writes the caches only (2026-12-13, on by default)

**Lever (upstream #31750).** After each verify, `process()` feeds the accepted rows through the draft context
so that the MTP block's caches cover them. These batches request no outputs, and the draft context reads
`h_nextn` of output rows only (masked), so everything after the cache writes is dead work. For qwen4exp,
`build_graph_mtp` now stops after the attention hc mixer when `n_outputs == 0` (masked nextn, no embeddings)
and builds only `build_layer_kv_store`:

- the indexer key rows and the pooled keys (`build_qsa_prep(..., store_only)`);
- K/V projections, K norm, RoPE, the Hadamard rotation and the K/V cache writes (on the dense path also the
  R9 K scales).

These are the same ops in the same order as the full path, so the caches get the same bits. Skipped: the Q
projection, the indexer query, scores, top-k and mask, FA, the gate, `wo`, both hc combines, the FFN hc mixer,
the MoE, the head mixer and the LM head. qwen35 (Qwen3.8) already had this graph from E315, but only on HIP:
commit `63954a457` kept the full graph on Vulkan after the 2026-09 f8 smoke. E348 itself shows that turning
the KV-only graph off did not change that corruption (the f16 KV tail was the one control that did). Both
architectures now default to the KV-only graph on every backend; `LLAMA_MTP_KV_ONLY_PROCESS=0` restores the
full graph.

**Allocator bug found on the way.** The first 52-prompt run crashed on the second prompt with
`ggml_backend_tensor_alloc: addr + size <= base + buffer size` (ggml-backend.cpp:2299). The cause:
`ggml_gallocr_needs_realloc` checks every node and its sources against the sizes of the last reservation,
but not the leafs. `build_inp_kpool` expands four inputs into the graph as leafs so that `set_input` can fill
them. In the KV-only graph no node reads them, so nobody checked their sizes: `pool_mask` `[n_pool,
n_tokens]` of a 65-row catch-up batch grew past the slot it had in the 3-row graph before it (same node and
leaf counts, so no re-reservation), and it was placed past the end of the buffer. Upstream has the same
check. `ggml-alloc.c` now checks the leafs too. Regression test: `test_reallocation_unread_leaf` in
`test-alloc` (it fails with the same assert without the fix; all 14 tests pass with it).

**Qwen4 Q4** (two cards, f8 KV, MTP n2, KV-only `K` vs full `F` in one binary):

| Run | full | KV-only | change |
| --- | ---: | ---: | ---: |
| MTP L1, decode | 131.29 / 130.87 | 132.92 / 133.55 | **+1.6%** |
| MTP L1, prefill | 5017 / 5021 | 5067 / 5033 | +0.6% |
| MTP L3, decode | 149.93 / 150.26 / 150.29 | 152.63 / 153.03 | **+1.8%** |
| MTP L3, prefill | 4789 / 4784 / 4778 | 4782 / 4787 | 0 |
| 52 prompts, mean tok/s | 152.1 | 154.5 | **+1.5%** |
| default vs `=0`, L1 | 130.43 | 132.06 | +1.2% |

Acceptance is the same in every pair (67/118, 153/204, 52 prompts 9391/14671, identical per prompt). The
greedy texts are byte-identical (bench and record answers in every L1 and L3 pair; 52/52 chat answers). One
more L3 `K` run (141.86, prefill 3922, Vulkan0 peak 15,251 MB) came right after the previous server exited,
with its memory not yet released, and is left out: the repeat gave 153.03 / 4787 / 14,882 MB.

**Qwen3.8 27B Q4** (MTP n3, same lane):

| Run | full | KV-only | change |
| --- | ---: | ---: | ---: |
| 52 prompts, mean tok/s | 52.3 | 55.4 | **+5.9%** |
| MTP L3, decode | 48.99 / 48.17 | 50.61 / 50.18 | **+3.7%** |
| MTP L3, prefill | 1612 / 1611 | 1622 / 1610 | +0.3% |
| default vs `=0`, L1 | 34.81 | 37.17 | +6.8% |

Acceptance is identical (52 prompts 10882/17562, identical per prompt; L3 172/248; L1 62/189), and so are the
texts (52/52, L1 and L3 answers). The dense MTP block of the 27B model costs more per catch-up row than the
Qwen4 one, hence the larger gain. VRAM peaks do not change beyond run-to-run noise.

**Artifacts:** `build_logs/d165-decode/envab.ps1`, `agree_pair.py`, `m6_agree.py` (variants `q4_kv*`,
`q38_kv*`), `m6_agree_q4_kv*.json`, `m6_agree_q38_kv*.json`, `m6s2_agree_*.txt`, `d165_m6s2*_*.txt`,
`d147-iq4xs/d162_d165_m6s2*`.

### 8.17 G2, G4, M4, M7: closed from measurements (2026-12-13, no code change)

- **G4, pipeline switches.** In the concurrent perf-logger census of 8.14, the small ops of the plain decode
  graph, where pipelines alternate all the time, cost 0.9-1.2 us per dispatch including the switch
  (SCALE_SILU 0.91, FILL 0.93, SIGMOID 1.08, CONT 1.22 us). The 17-19 us of RADV do not happen on the Windows
  driver, so nothing is reordered.
- **M4, draft context compute buffer.** MTP L1, Q4, default ubatch 1024 vs `LLAMA_MTP_CTX_UBATCH=256`: OS
  VRAM peak 13,753 vs 13,746 MB, log peak on Vulkan0 12227 vs 12103 MiB, prefill 5008 vs 4994, decode 131.1
  vs 129.8, acceptance 67/118 both. At most 0.1 GB, and slightly slower: the default stays.
- **M7, draft length** (the updated Qwen4 MTP layer, 8.18; 52 prompts, greedy):

  | Draft | acceptance | mean tok/s |
  | --- | ---: | ---: |
  | n2 (default) | 64.0% | 152.1 |
  | n1 | 76.3% | 141.6 (-6.9%) |
  | n3 | 52.7% | 144.3 (-5%, another run) |
  | n3, `p_min` 0.5 | 65.0% | 125.7 (-17%) |

  The confidence early stop costs more than it saves: a shorter draft still pays for the step. n2 stays the
  default for Qwen4 (n3 for Qwen3.8). Probabilistic acceptance (#27694) only matters with sampling and was not
  taken.
- **G2, small-K mat-vec (#34261).** The upstream kernel covers the K-quants only (Q2_K-Q6_K). The hc mixing
  weights (K = 256) are Q8_0 in the Q4 and Q6 trunks, so it does not apply to them; only the Q4 MTP block has
  Q5_K hc tensors. What it would cover here is `ffn_down_exps` (K = 512: Q5_K x33 and Q6_K x8 layers in Q4,
  Q6_K x40 in Q6), about 0.67 of 9.7 ms GPU per token at about 340 GB/s against 395 GB/s for gate/up. The
  ceiling is about +1%, and the reduction order changes (not bit-exact, needs the KLD gate). Deferred.

  **Ported on 2026-12-20** (upstream `f83830fd0`; the shaders as they are, the tests ported by hand into
  `test-backend-ops`: Q2_K-Q6_K, K = 256/512/768, `MUL_MAT` n = 1/2/8 and `MUL_MAT_ID`). Gate
  (`build_logs/deferred-1220/g2_gate.ps1`, the binary before the port kept in `build-vulkan-nog2/`):
  - `test-backend-ops`: `MUL_MAT` 118/118 and `MUL_MAT_ID` 97/97 on both cards.
  - Decode KLD (wikitext-2, ctx 1024, 4 chunks, ub 1, against an upstream base at ub 1024): with and without
    G2 the same digits, Q4 0.019438 (top-1 94.031%) and Q6 0.019930 (94.129%); upstream's own ub 1 reads
    0.019968 and 0.019706. At K = 512 a wave64 workgroup has 4 groups of 16 threads for 2 blocks per row; G2
    gives the idle half the second row, so each row's partial sums only move to other lanes of the same
    subgroup reduction, next to zeros. On these models it is bit-exact.
  - Speed (two cards, L1, ABBA, texts identical in all runs): Q4 98.57 / 98.87 with G2 against 98.64 without
    (the other run without it was disturbed: 3272 / 86.1); Q6 101.09 / 101.39 against 101.11 / 101.55. No
    change: `ffn_down_exps` is bound by its memory reads, not by the idle threads.
  - Kept: it is upstream's code, bit-exact here, and keeps the next upstream sync smaller.

**Artifacts:** `build_logs/d165-decode/m4_L1.txt`, `m7_agree_1.txt`, `g2_shapes.py`, `g3_conc.py`,
`build_logs/qwen38-update/q4_agree_n3.txt`.

### 8.18 Model updates (2026-12-13)

- **Qwen3.8-27B UD-Q4_K_M,** November re-quant (16,564,259,744 bytes, replaces the August file): a full
  re-quant (41 tensors changed type, imatrix 496 -> 497 chunks); the MTP block `blk.64` is unchanged. Wikitext
  perplexity (16 x 4096) 6.3895 -> 6.3400, paired ln-ratio -0.0063 +- 0.0014 (4.5 sigma better); KLD between
  the two files 0.018. Plain decode -0.6% (L1) and -0.7% (L3), prefill the same. MTP acceptance on 52 prompts
  72.9% -> 72.3%, tok/s -1.5%; MTP L3 +2.3%. All record answers correct.
- **Qwen4-35B-A3B, official MTP update (HF commits of 2026-12-07):** only the 30 tensors of the MTP block
  `blk.40` changed, in the first shard of each quant; the other 881 tensors and all 70 metadata keys are
  identical, so plain decode is byte-identical. Q4, 52 prompts: n2 acceptance 59.0% -> 63.7% (+5.4 +- 0.7
  points, higher on 46/52), tok/s +4.7%; n3 42.6% -> 52.7%, tok/s +14.9%. MTP L3: acceptance 67.3% -> 76.2%,
  decode +8.1%. Q6: acceptance 59.0% -> 63.1% (+4.7 +- 0.7, higher on 43/52). Chinese characters in Russian
  answers unchanged. A browser download of the Q6 shard was corrupt (its hash matched no HF revision, damaged
  `blk.39.ffn_gate_exps`); the replacement was fetched with curl and checked against the HF LFS sha256.
- The old files are deleted. New baselines on these files are part of R1.

**Artifacts:** `build_logs/qwen38-update/` (`gguf_diff.py`, `meta_diff.txt`, `data_diff.txt`,
`qwen4_q4_diff.txt`, `qwen4_q6_diff.txt`, `abba_*.txt`, `q4_*.txt`, `q6_*.txt`, `mtp_agree_big.txt`).

### 8.19 M5 and S1 (2026-12-13)

**M5, MTP layer weights: closed without a code change.** The Qwen4 Q4 MTP block `blk.40` is 566.4 MiB: 561.7 MiB
Q5_K (the three expert tensors are 528 MiB of it), 2.5 MiB BF16 indexer, 2.1 MiB F32. Upstream #34216 stops
`llama_moe_cache` from reserving expert slots for the MTP layer in the trunk context. The fork has no
`llama_moe_cache`; its Vulkan expert cache only serves tensors that `LLAMA_VK_EXPERTS_HOST` moves to RAM, and the
`serve.ps1` patterns cover trunk layers `0..L-1` only, so `blk.40` never gets slots. Without MTP the loader
already skips the block (`TENSOR_SKIP`, "unused tensor blk.40.* -- ignoring"). A smaller quant of this one layer
(Q4_K) would save about 100 MiB and lower acceptance, the number the official MTP update just raised by 5
points (8.18). Not taken.

**S1, ngram-mod.** `build_logs/d165-decode/s1_ngram.py`: Qwen4 Q4, two cards, f8 KV, greedy chat without
thinking. Eight edit tasks give a file from this repository (Python, C, JSON, PowerShell, Markdown, a second
turn over earlier code, a Russian text with typos) and ask for the whole file back with a small change, which is
how an agent rewrites code. Six prose and code prompts come from the 52-prompt set.

| Tokens / decode time | plain | MTP n2 | ngram-mod | ngram-mod + MTP n2 |
| --- | ---: | ---: | ---: | ---: |
| edit tasks | 116.9 | 193.3 | 150.4 | **213.3 (+10.3%)** |
| prose and code | 109.5 | 149.2 | 117.0 | 148.4 (-0.5%) |

- **ngram-mod alone** wins on the tasks that copy long spans verbatim (Markdown 234, JSON 228, C comments 220
  tok/s against 195-197 for MTP), but loses badly where its 64-token drafts break early: the Python edits and the
  PowerShell script run at 109-124 tok/s (acceptance 56-67%), the Russian typo fix at 98 (15%). Prose gets no
  drafts at all.
- **ngram-mod + MTP** (`--spec-type ngram-mod,draft-mtp`): ngram-mod drafts first when it has a match of at
  least 48 tokens, MTP otherwise. +10.3% over MTP alone on the edits (208-222 tok/s on all copy-heavy ones),
  prose unchanged. The texts equal the MTP texts on 13 of 14 tasks (the remaining one differs the way any MTP
  text differs from plain decode, see 8.15).
- **Bug fixed on the way.** This combination crashed on the first edit: "the last position stored in the memory
  module ... X = 737 ... starting position Y = 680 ... for M-RoPE it is required that X < Y". With MTP on, the
  target context of a hybrid model keeps `n_rs_seq` = n_max (2) recurrent snapshot planes and can roll back at
  most that many positions (`llama-memory-recurrent.cpp:224`); ngram-mod drafts 64 tokens, the rollback after a
  partial accept failed, and the rejected positions stayed in the cache. `server_slot::get_n_draft_max` now caps
  every draft at `llama_n_rs_seq(ctx)` when the target is `PART_BOUNDED`. MTP alone is unchanged (its n_max is
  `n_rs_seq`); ngram-mod alone keeps its 64-token drafts (no snapshot planes, so the target uses checkpoints).
  Long ngram drafts next to MTP would need a checkpoint restore of the hybrid state; with the cap, ngram-mod
  supplies 2-token drafts where it is sure, and that already gives the +10%.
- Decision (user, 2026-12-13): ngram-mod is on by default in `serve.ps1` / `serve.sh` (`--spec-type
  ngram-mod`, with `-Mtp` `ngram-mod,draft-mtp`; `-NoNgram` / `--no-ngram` turn it off) and in GUI 2.0.

**Second fix: the verify warmup.** With ngram-mod next to MTP the Vulkan0 peak grew by 0.6-0.8 GB (L1 14,585
against 13,742-13,764 MB, L3 15,480 against 14,866-14,891 MB of 16,304). `server_warmup_vulkan_mtp_verify_shapes`
warmed verify widths up to `common_speculative_n_max + 1` = 65 rows (ngram-mod's n_max) and reserved compute
buffers for them, although a draft is never longer than `n_rs_seq` = 2 now. The warmup takes the same bound:
widths 1..3, peaks 13,734 / 14,863 MB, speed unchanged (132.65 / 152.48 tok/s).

**Quality of the defaults.**

| Check | ngram-mod alone | ngram-mod + MTP |
| --- | --- | --- |
| Qwen4 Q4, 52 prompts | texts = plain decode 52/52; CJK/Latin in Russian answers 2/60 = 2/60 | texts = MTP 52/52, acceptance 9390/14673 vs 9391/14671, CJK/Latin 4/59 = 4/59 |
| Qwen4 Q4, L1 and L3 bench + record answers | identical to plain (both levels) | identical to MTP (both levels) |
| Qwen4 Q4, 8 edit + 6 prose tasks | texts = plain 12/14 | texts = MTP 13/14 |
| Qwen3.8 Q4, 52 prompts (MTP n3) | 12 prompts: texts = plain 12/12 | texts = MTP 52/52, acceptance 10881/17565 vs 10882/17562 |
| Qwen3.8 Q4, 8 edit tasks | texts = plain 8/8 | texts = MTP 8/8 |
| numerics of the verify batch (Q4 vs Q6 reference, 8188 tokens) | ub 64: KLD 0.03926 vs plain 0.03813, +0.00113 +- 0.00069 (1.6 sigma) | ub 3: 0.03811, -0.00002 +- 0.00054 (0 sigma) |

The differing edit texts split at a near tie into an equally valid wording (`s1_textdiff.py`); none looks like a
broken rollback. Next to MTP every verify batch has 3 (Qwen4) or 4 (Qwen3.8) rows and takes the decode
kernels (8.15), so the output quality is that of MTP, which equals plain decode. Alone, an accepted ngram draft
is verified in a batch of 49-65 rows by the prompt-processing kernels: not significantly different from plain
decode at this sample, and the same class as every prompt token (prefill ub 1024: 0.03958). Prose gets no
ngram drafts at all, so it is unchanged. Drafts of at most 3 tokens alone (`--spec-ngram-mod-n-max 3`, decode
kernels) were tried: 124 tok/s on the edits against 150 for the default, because without MTP a hybrid target
saves a state checkpoint for every draft. Rejected.

**Qwen3.8 27B Q4 on the edit tasks** (tokens / decode time): plain 35.9, MTP n3 68.6, ngram-mod 64.2 (md_fix
264, the Russian typo fix 34.2 = -5%), ngram-mod + MTP n3 **93.8 (+37% over MTP)**. Plain-decode speed with
ngram-mod and no drafts: Qwen4 L1 112.20 vs 112.51-112.61, L3 103.07 vs 101.5-106.8; Qwen3.8 chat 36.1 = 36.1.

**Artifacts:** `build_logs/d165-decode/m5_sizes.py`, `s1_ngram.py`, `s1_sum.py`, `s1_textdiff.py`, `s1_*.json`,
`s1_q38_*.json`, `s1_*.server.log`, `s1_both.txt`, `s1_agree_*.txt`, `m6_agree_q4_ngram*.json`,
`m6_agree_q38_ngram*.json`, `ppl/m6_ub64.kld`, `d165_s1n*_*.txt`, `d147-iq4xs/d162_d165_s1n*`,
`d165_s1alloc_none0_L1_D1.txt` (plain L1 after the allocator fix: 112.61
tok/s against 112.51 before, answers identical).

### 8.20 README re-run, ngram-mod with experts in RAM, H4 small graphs (2026-12-13)

The README tables were measured again on this machine with the serve plans (`readme_run.ps1` turns the
`serve.ps1 -DryRun` plan into a run of `d162-easy/run.ps1`), on two cards and then on Vulkan1 alone (x8, no
display). Every run answered its record questions. Full table: `docs/RESULTS.md`, section "The serve-script
plans after D165". The re-run found two defects.

**ngram-mod with experts in RAM.** On one card Qwen4 Q6 decoded the 64K prompt at 39.47 tok/s with ngram-mod
and 59.61 with `-NoNgram`; the whole difference was one 64-token draft, accepted 7/64. Alone, ngram-mod
verifies its draft in one batch of up to 65 rows, and with expert layers in RAM (`LLAMA_VK_EXPERTS_HOST`,
`..._DISK`) such a batch is routed like a prompt batch: every RAM-resident expert layer crosses PCIe. One rejected
draft cost about 2.2 s. Next to MTP the drafts are capped at `n_rs_seq` = 2 tokens and take the decode path
with the expert cache, so the pair stays. `serve.ps1` / `serve.sh` now leave ngram-mod off when the plan puts
expert layers in RAM or on disk and MTP is off (one card, and Q6 on two cards with the desktop), with a note
in the plan; GUI 2.0 warns about the same combination. The one-card Q6 row with the rule: 1804 / 57.5 and
1957 / 59.7.

A Qwen3.8 one-card session that started right after that Q6 run (3.9 GB of RAM free at its minimum) decoded at
17.3 / 29.5 tok/s, from its warm-up on (19 tok/s against 39.5), before any draft. Repeated alone it gave
37.3 / 34.8 with the same single 5-token draft; a server trace of that draft (`LLAMA_SPEC_SERVER_PHASE_TIMING`,
`LLAMA_CHECKPOINT_TIMING`, `s1_firstdraft.py`) shows a state checkpoint of 150 MB at 25 ms, a restore at
31-34 ms and the first 65-row verify at 227 ms against 119 ms later. So the slow session was the environment,
not ngram-mod.

**H4 thrash on small graphs.** Qwen3.8 MTP n3 on two cards wrote 48.1 / 53.1 tok/s (L1 / L3) against
56.3 / 55.9 in the README run of 12-12, with the same acceptance (78/146 against 80/140 at L1), while plain
decode was unchanged (34.9 / 30.6 against 35 / 31). Env A/B in one binary at L1 (`envab.ps1`, 98K, serve plan):

| Variant | tok/s |
| --- | ---: |
| all D165 defaults | 48.60, 48.13 |
| `GGML_VK_MMVQ_BATCH_AS_VEC=0` (M6 step 1 off) | 46.13 |
| `LLAMA_MTP_KV_ONLY_PROCESS=0` (M6 step 2 off) | 44.00 |
| `GGML_VK_GRAPH_REPLAY=0` (H4 replay off) | **56.64** |
| `GGML_VK_G1_FUSION=0`, `GGML_VK_GDN_STATE_FUSE=0` | 48.15 |
| all five off | 53.07 |

`GGML_VK_GRAPH_REPLAY_STATS` showed the target context on Vulkan1 at 174 captures, 174 replays and 174 retires
in 711 graphs: every capture was replayed once and dropped. A temporary node-diff log found the graphs: the
MTP draft is split over the two cards into graphs of 1-3 nodes (`mtp_tok_embd` GET_ROWS, `mtp_enorm`,
`mtp_hnorm` on Vulkan1, `norm-64` on Vulkan0) whose width alternates between 1 row and the 2-4 rows of the
catch-up under one cache key (first node address, node count). A capture creates its own command and
descriptor pools and needs a separate submit; recording three nodes costs almost nothing. Qwen4 does not split
its MTP layer this way and kept its H4 gain.

Fix: graphs below `GGML_VK_GRAPH_REPLAY_MIN_NODES` (default 32) are recorded and never captured. The commands
are the recorded ones, as before H4, so the results are unchanged.

| Qwen3.8 MTP n3, 2 cards, L1 (one binary) | tok/s |
| --- | ---: |
| limit 0 (the first H4 form) | 49.62, 47.95 |
| limit 8 | 56.58 |
| limit 32 (default) | 56.86, 56.49 |
| limit 128 | 56.90 |
| replay off | 57.02 |

| Qwen4 Q4, 2 cards, L1, ABBA | limit 0 | limit 32 |
| --- | ---: | ---: |
| MTP n2 | 132.42, 132.60 | 132.71, 132.63 |
| plain | 112.29, 112.21 | 112.48, 112.35 |

The README rows with the limit: Qwen3.8 MTP on two cards 1912 / 56.6 and 1603 / 61.6 (+18% and +16%), on one
card 1136 / 58.7 and 930 / 64.9 (unchanged: one card does not split the draft). The bench texts at L1, L2 and
L3 are identical before and after the change. Of ten L1 runs with limit 0, one wrote a different text from
character 158 on (the first run after a rebuild); all runs with a limit, and with replay off, wrote the same
text. That run is not explained; the small captures it may come from are gone with the limit.

**MTP on one card.** `serve.ps1` turns MTP off for Qwen4 on one card (D164: on the 32 GB machine before D165,
Q4 wrote 53.6 tok/s with MTP and 62.2 without). With a copy of the script without that rule
(`serve_force_mtp.ps1`), this machine after D165 gives Q4 2439 / 71.7 (8K) and 2486 / 79.0 (64K) against
2345 / 71.8 and 2545 / 72.0 without MTP, and Q6 1816 / 57.7 and 1904 / 63.5 against 1804 / 57.5 and
1957 / 59.7: the same at 8K, +10% and +6.5% at 64K, prompt reading -2.3% and -2.7% at 64K, RAM free at
its minimum 2.4 GB for Q6. The rule stays until it is measured on the 32 GB machine, where MTP pushes expert
layers to disk.

**Artifacts:** `build_logs/d165-decode/readme_run.ps1`, `serve_force_mtp.ps1`, `readme_*.txt`, `readme2_*.txt`,
`s1_firstdraft.py`, `s1_firstdraft.server.log`, `q38_mtp_history.py`, `bench_text_cmp.py`,
`d165_q38hatch_*.txt`, `d165_q38minn_*.txt`, `d165_q4minn_*.txt`, `d165_q38replay_*`, `d165_q38diff_*`;
runs in `build_logs/d147-iq4xs/d162_readme*`, `d162_forcemtp_*`, `d162_trace_*`, `d162_d165_q38*`,
`d162_d165_q4minn_*`.
