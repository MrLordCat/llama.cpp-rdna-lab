# D161: the Strata list - what we have, what pays, CPU/GPU parallel experts

Status: 2026-12-10. Analysis done; MTP with partial offload works (three fixes, on master); CPU/GPU parallel experts
implemented, correct, but 13-22% slower than the PCIe copy path on this machine: parked on the local branch
`exp/d161-cpu-experts`, not on master. Follows D158-D160.

## Context

[Strata](https://github.com/Niko1221/Strata) (CUDA + HIP engine, runs Qwen4-35B-A3B and RX 9070) keeps attention,
mixers and routers on the GPU, fills the rest of VRAM with an expert cache that learns the most used experts, keeps
all experts in pinned RAM and **computes the experts that miss the cache on the CPU, in place, at the same time as
the GPU computes the cached ones**; the PLE table is read from the SSD; prompts are read in pieces of up to 8192
tokens while the next layer's experts stream to the GPU. Upstream llama.cpp added a VRAM expert cache in October
(`--moe-cache-mib`, PR #29887) whose router picks are mapped on the CPU: 50 graph splits per token, -10% decode with
all experts cached (strata-vs-llamacpp, V100). Ours maps on the GPU (no splits).

## The list against this fork

| item (user priority) | here | evidence | verdict |
|---|---|---|---|
| dynamic GPU expert cache (very high) | per-layer CLOCK caches, fixed slots per tensor (D159) | simulation below: a global pool saves 7% of misses, per-layer sizes 2.5%; size matters: 64 -> 96 -> 128 slots = 1.00 -> 0.61 -> 0.41 misses. Measured: trading the 6 VRAM-resident Q6 layers for 88 slots on all 40 layers is slower (L1 1323 / 36.77, L3 1635 / 37.92 vs 1747 / 41.17, 1695 / 40.50): the extra offloaded layers land on the disk tier (pinned cap) | resident layers beat slots here; auto-sizing the leftover ~1 GB is worth <= +4% with a paging risk: deferred |
| routing frequency profiling (very high) | routing traces only (D159, removed) | a profile from one conversation covers 66% (median layer) of another's routing; a static profile cache has **2.7x** the misses of LRU | no persistent profile; LRU + prefill fill already adapt |
| CPU/GPU parallel expert execution (very high) | misses are copied over PCIe, the GPU waits | CPU computes one Q6 expert in 48 us (4 threads, DRAM bound) vs 180 us copy on x4 / 90 us on x8, in parallel with the GPU; implemented (below): the GPU-host rendezvous per MoE call costs more than the copies it removes | loses here (decode -13..-22%), may pay with a slow link (x4 Gen3, eGPU); parked on branch `exp/d161-cpu-experts` |
| async expert prefetch (high) | prefill: ring on the transfer queue (D159); decode: none | next-layer prediction hits 0.2-1.1% of misses (D159 `predict_sim.py`) | prefill done; decode prediction rejected |
| PLE streaming from NVMe | D156 | | done |
| elastic KV allocation (high) | KV in pinned RAM with a VRAM block cache (D158) | KV is 1 GB at 98K | low; revisit when the pinned cap binds |
| MTP with partial offload (high) | MTP needs the full VRAM layout (D156: only at 16K) | measured below: Q6 at 98K now fits with host KV + 5 expert layers in RAM; MTP +7% decode with the f16 KV tail, +20.5% at L3 with an f8 tail, prefill -6..-12% | works (three fixes); f8 tail under host KV is the default since 2026-12-11 (checked on real text up to 78K) |

## MTP with partial offload (measured)

Full Q6, two RX 9070 XT (`-dev Vulkan2,Vulkan0 -ts 1,1`), 98K context, f8 KV, all 10 KV layers in pinned RAM
(`LLAMA_VK_KV_HOST_LAYERS=10`, direct), experts of `blk.36-39` (Vulkan0) in RAM with 64 cache slots
(`LLAMA_VK_EXPERTS_HOST=blk[.](3[6-9])[.]ffn_.*_exps`, `GGML_VK_EXPERT_CACHE_SLOTS=64`), MTP n=2, answers harness
(`build_logs/d158-kv-host/run.ps1`), prefill / decode t/s:

| run | experts in RAM | draft KV | L1 (7.9K) | L3 (64K) | steady prefill L1 / L3 | acceptance L1 / L3 |
|---|---|---|---|---|---|---|
| no speculation | blk.36-39 | - | 3877 / 68.04 | 4253 / 63.34 | 4603-4644 / 4873-4907 | - |
| MTP, default f16 tail (last 12 layers) | blk.36-39 | RAM (bug) | 3380 / 70.97 | 2794 / 64.95 | | 0.70 / 0.64 |
| same, f16 KV prefetch fix (below) | blk.36-39 | RAM (bug) | 3388 / 68.72 | 2720 / 65.83 | 4063-4073 / 2937-3055 | 0.70 / 0.64 |
| MTP, `LLAMA_VK_MTP_KV_LAST_F16=0` | blk.36-39 | RAM (bug) | 2506 / 66.87 | 3971 / 73.96 | 3730-3757 / 3343-3385 | 0.58 / 0.71 |
| same, repeat | blk.36-39 | RAM (bug) | 2514 / 67.67 | 3960 / 72.14 | | 0.58 / 0.71 |
| same, draft KV fix | blk.36-39 | VRAM | 1637 / 69.44 | 1679 / 75.55 | 1761-1840 / 541-2418 | 0.58 / 0.71 |
| **no speculation** | blk.35-39 | - | 3823 / 66.52 | 4212 / 62.19 | 4395-4446 / 4546-4582 | - |
| **MTP, f16 tail** | blk.35-39 | VRAM | 3612 / 71.21 | 4009 / 66.20 | 3922-3960 / 4001-4041 | 0.70 / 0.64 |
| **MTP, `LLAMA_VK_MTP_KV_LAST_F16=0`** | blk.35-39 | VRAM | 3635 / 68.90 | 4066 / **74.96** | 3910-3950 / 4254-4270 | 0.58 / 0.71 |

Prefill / decode t/s; "steady prefill" are the four answer requests after the bench (same server). All answers
correct. D156 could not run MTP with Q6 at 49K/98K (0 MiB free, prefill 300-470); host KV plus expert layers in
RAM give it room. With five expert layers in RAM (Vulkan0 564-730 MiB free) MTP adds +7% decode on both levels with
the f16 tail, and +4% (L1) / **+20.5% (L3)** with an f8 tail, for 6-12% of steady prefill (the draft context runs
over the whole prompt; D156 measured -12% at 16K too). With only four layers in RAM the card is too full once the
draft KV is in VRAM (231 MiB free at start, prefill collapses to 540-2400 t/s: WDDM paging).

Acceptance did not collapse with the f8 tail here (D096 measured 27-56% before the hidden-state handoff); it is
lower at L1 (0.58 vs 0.70) and higher at L3 (0.71 vs 0.64), one synthetic prompt per level. The f8 tail also
halves the host KV the decode reads. A default change (f8 tail when the KV is host-resident) needs the W30
long-prompt acceptance check first.

Fixes found on the way:

- start-up crash with Q6_K experts in host memory on two cards: `ggml_vk_create_pipeline_func` appended to
  `device->all_pipelines` without a lock while several compiles of the same device ran (heap corruption in `free`,
  found with gdb); the append is now under `compile_count_mutex` (upstream guards it too).
- the D158 KV prefetch skipped f16/f32 caches because the fused ROPE+SET_ROWS shader has no stage mirror, so the
  MTP f16 tail always took the synchronous staging; SET_ROWS nodes with a mirror now stay unfused and f16 tails
  prefetch too.
- the qwen4exp MTP draft cache went to host memory: `llama_memory_hybrid(_idx)` built its `llama_kv_cache` without
  the MTP flag, so D158's "draft cache stays in VRAM" (`LLAMA_VK_KV_HOST_MTP`) and the "draft types are
  authoritative" rule of the f16 tail did not apply. Both hybrid memories now pass `is_mtp_context`.

## Expert cache policies on recorded routing

`build_logs/d161-strata/cache_sim.py` replays the D159 routing trace (Q4, L1 + L3 bench, 397 decode tokens, 73 prefill
ubatches, 40 layers merged from both cards) as one GPU. Decode misses per layer and token, second half of the
decode runs (first half is the profile for P2/P4/P5):

| slots per layer (avg) | P1 per-layer LRU + fill (current) | P2 per-layer sizes from profile | P3 global LRU pool | P4 static profile | P5 half pinned + half pool |
|---|---|---|---|---|---|
| 32 | 2.16 | 2.15 | 2.02 | 4.11 | 2.50 |
| 64 | 1.00 | 0.98 | 0.93 | 2.73 | 0.95 |
| 96 | 0.61 | 0.59 | 0.58 | 1.79 | 0.48 |
| 128 | 0.41 | 0.39 | 0.40 | 1.31 | 0.29 |

Routing is content dependent: distinct experts per layer in 397 tokens 111-200 of 256, the top 64 experts carry
68-96% of a layer's routing, but a profile's top 64 covers only 46-84% of another conversation's routing.
At 64 slots 53% of (layer, token) pairs have a miss, 1.8 misses on average when they do.

## CPU cost of a missed expert

`build_logs/d161-strata/cpu_expert_bench.cpp`: real expert weights from the GGUF, ggml-cpu `vec_dot`, a spinning
worker pool, random experts of 4 layers (1.8-2.5 GB, far beyond L3). gate + up + SwiGLU + down of m experts for one
token, Ryzen 7 7700, DDR5 dual channel, median of 600:

| experts | Q6_K (2.46 MiB) 1 / 4 / 8 threads | Q4: IQ4_XS + Q5_K (1.75 MiB) 1 / 6 threads | Q4_K + Q5_K (1.81 MiB) 4 threads |
|---|---|---|---|
| 1 | 83 / 47 / 49 us | 106 / 34 us | 37 us |
| 2 | 161 / 94 / 94 us | 213 / 72 us | 70 us |
| 4 | 319 / 179 / 182 us | 424 / 150 us | 133 us |

From 4 threads the CPU reads at 55-58 GB/s (the DRAM limit). Q6_K in the padded Vulkan layout (212-byte blocks, D153),
one `vec_dot` call per block: the same 48 us at 4 threads, so the RAM tier can keep its layout.

Against that, a miss now costs the GPU a PCIe copy of the whole expert before the matmul: ~180 us on Vulkan2 (x4),
~90 us on Vulkan0 (x8), ~0.3-1 ms from the disk tier. One-GPU Q6 decode is 24 ms per token; the same work on two
cards without misses is ~12 ms, so about half of the one-GPU token is miss handling.

## Design: CPU/GPU parallel experts (decode, Vulkan)

Per MoE layer with off-VRAM experts and a decode call (<= 8 tokens):

1. `expert_cache_step` (CPU mode): hits map to their slots as now. A miss takes a victim slot by CLOCK as now, but
   nothing is copied: the miss list (expert, slot, call position) goes to the channel, and the miss's id points at
   its victim slot, so the GPU matmuls compute a throw-away row for it.
2. A post shader (no wait) writes the request to the D159 channel (AMD device-coherent host memory): sequence number,
   miss list, the layer input rows of the tokens involved (`n_embd` f32 each).
3. The host thread of the device (D159 disk thread) wakes on the request, computes gate, up, SwiGLU and down of every
   miss with a pool of spinning workers (ggml-cpu kernels obtained through the CPU backend registry), writes the
   `n_embd` f32 rows and the reply sequence. The GPU meanwhile runs gate/up/GLU/down of all routed experts.
4. A merge shader after the down MUL_MAT_ID (fused with the router-weight MUL or not) waits for the reply and
   overwrites the miss rows of its output (times the router weight when the MUL is fused).
5. Cache insertion without a GPU stall: after replying, the host thread copies the missed expert into its victim
   slot on the transfer queue from pinned memory (RAM tier: the host-direct buffer; disk tier: the staging it read
   into) and publishes, per layer, the sequence whose copies are complete. The next step of that layer waits for it
   (normally a whole token later).

Expected (Q6, Vulkan2, 64 slots): CPU time per layer with misses ~90 us against ~60-100 us of GPU MoE work, so most of
the ~7 ms per token of x4 copies disappears; decode ~24 -> ~17-18 ms per token. Disk-tier misses still read the file
(file cache 0.2-0.3 ms) but the GPU no longer waits for the copy.

Correctness gate: answers harness (L1/L3 records), and token-identical greedy output against the copy mode on
a fixed prompt (the CPU kernels quantize the activation to q8_K as the CPU backend does, so small logit
differences are expected; compare top-1 tokens and PPL on a short text).

## CPU/GPU parallel experts: implementation and result

Built in steps, all opt-in (`GGML_VK_EXPERTS_CPU=1`, workers `GGML_VK_EXPERTS_CPU_THREADS`, now 6), default path
unchanged. One GPU (Vulkan2), 98K, 64 slots, KV in RAM; Q6: experts of layers 0-18 in RAM, 19-33 on disk; Q4:
layers 0-27 in RAM. Prefill / decode t/s, single runs, answers correct in every row:

| step | what | Q6 L1 | Q6 L3 | Q4 L1 | Q4 L3 |
|---|---|---|---|---|---|
| copy path (baseline) | misses copied into the cache before the matmul | 1747 / **41.17** | 1695 / **40.50** | 2719 / **63.67** | 2499 / **58.29** |
| 1 | CPU computes misses, merge after down; copies kept | slower than baseline | | | |
| A1 | zero slot (misses produce 0 on the GPU), no decode copies, cache frozen at its prefill state | 1698 / 21.04 | 1687 / 15.87 | 2703 / 46.17 | 2494 / 43.98 |
| B | + asynchronous insertion: CLOCK victim reserved, copy on the transfer queue after the reply, published at the next graph boundary behind a semaphore wait | 1663 / 32.25 | 1718 / 34.74 | 2708 / 53.64 | 2499 / 51.38 |
| A2 | + merge deferred to the first reader of `ffn_moe_out` (overlaps the shared expert) | 1617 / 31.40 | 1683 / 33.19 | 2702 / 48.74 | 2499 / 48.84 |

Stats (1024-call windows): A1 (frozen cache) ~4 misses per call; B 1.11 (Q6) / 1.24 (Q4) misses per call, as the
LRU simulation predicted, 60-65% of calls with a miss, host job median 234 us (Q6, disk reads included) / 104 us
(Q4); no merge timeouts. CHECK mode: the GPU rows of missed experts are exactly 0.

Diagnosis on Q4 L1 (ms per token): copy path 15.71; B 19.09 (6 workers), 19.55 (4), 21.42 (2); B with 4 instead of 8
server threads 19.18; B inserting only half of the misses 17.68 (more misses, fewer DMAs); **B with the host replying
zero rows at once (no CPU compute at all) 18.15**. So the CPU work costs only ~0.9 ms per token; the machinery itself
(a GPU-host round trip per MoE call: post, host poll, reply, GPU spin in the merge, plus ~31 insertion DMAs per
token competing for the link and DRAM) costs more than the ~1.2 copies per call it replaces. GPU timestamps around
the merge: median 181 us per call (probe-perturbed). The merge also waits on calls without misses.

Verdict: on this machine (Ryzen 7 7700, DDR5 ~60 GB/s, RX 9070 XT on PCIe x4 at ~14 GB/s) CPU experts lose 13-22%
of decode against copying the misses. The code is kept on the local branch `exp/d161-cpu-experts` (based on the
pre-audit history) for slow links (copy cost scales with the link, the rendezvous does not); master does not carry
it. Not done: skip the rendezvous when a call has no miss (needs a
seqlock-style request ring; worth ~1 ms per token, not enough to win). Notes and scripts:
`build_logs/d161-strata/{A1,B,A2,diag}-handoff.md`. Default path (env unset) re-measured with the final build:
Q6 L1 1627 / 40.56, L3 1679 / 40.34 against 1747 / 41.17, 1695 / 40.50 before (decode and L3 within 1-2%; the L1
prefill of the first long prompt varies with the file cache of the disk tier), answers correct.

## Audit before the push (2026-12-10)

The unpushed D158-D161 work was reviewed (three read-only reviews: KV host, expert offload, non-Vulkan) and
polished; the fixes were folded into the commits that introduced the code. Main points:

- Vulkan experts: the legacy two-dispatch expert cache path (`GGML_VK_EXPERT_CACHE_STEP=0`, `expert_cache_update`
  / `expert_cache_copy` shaders) was removed: it ignored the alternating meta halves and could serve a stale expert
  after a warm-up. Stage buffers retired on growth are freed after the next synchronize (they were kept for the
  process), model file handles are refcounted and closed, disk-tier buffers are read-only (writes abort, reads of
  padded types convert back), tuning variables are clamped, the miss caps are named constants (64 per decode call),
  the AMD coherent memory filter has a final fallback and memory accounting uses the selected memory type.
- Vulkan KV: the decode block cache is used only for KV stream 0 (other streams of `-np > 1` read host memory
  instead of resetting the cache every token), pool caches that reference a freed host buffer are dropped before
  its pages are released, one-time logs are per backend context.
- `.vkpad` sidecars carry a 4096-byte header checked against the shard; unique temp names; a temp-directory
  fallback when the model directory is not writable.
- Server disk prompt cache: per-process temp names, corrupt files removed instead of terminating the server, the
  tag includes the state layout (n_ctx, KV types, flash attention, draft model, ...), startup trimming,
  `--cache-ram 0` = no RAM tier while the disk tier works.
- Memory breakdown: the GUI2 parser reads the new `backend` / `peak` columns; ROCm rows print 0 for backend; disk
  buffer types are not listed.
- Removed switches: `GGML_VK_KV_HOST_SPARSE_ANY`, `GGML_VK_KV_STAGE_REUSE`, `GGML_VK_EXPERT_CACHE_STEP`,
  `GGML_VK_EXPERTS_DISK_DEBUG`, `GGML_VK_DEVICE_COHERENT`, `LLAMA_RESERVE_DUMP`, `LLAMA_VK_KV_HOST_SHARED_BUFT`;
  the remaining variables are listed in `docs/research/ENV_VARS.md`.

Validation of the polished build (answers harness, every answer correct; prefill / decode t/s, before the audit in
brackets):

| run | L1 (7.9K) | L3 (64K) |
|---|---|---|
| Q6, one GPU, experts 0-18 in RAM, 19-33 on disk | 1729 / 40.69 (1747 / 41.17) | 1660 / 40.91 (1695 / 40.50) |
| Q4, one GPU, experts 0-27 in RAM | 2707 / 62.84 (2719 / 63.67) | 2501 / 57.88 (2499 / 58.29) |
| Q6, two GPUs, h5, no speculation | 3783 / 68.69 (3823 / 66.52) | 4243 / 64.85 (4212 / 62.19) |
| Q6, two GPUs, h5, MTP f16 tail | 3468 / 70.21 (3612 / 71.21) | 3944 / 64.80 (4009 / 66.20) |

One regression came out of the polish and was fixed: the never-taken `atomicAdd` branch of the
`expert_disk_request` poll had been removed as dead code, and the AMD driver compiler then hoisted the poll out of
the wait loop again (see D159): the first disk-tier decode timed out ("the GPU stopped waiting for the disk tier").
The branch is back, with a comment. The first Q6 disk-tier run after the rebuild had a slow L1 (1393 / 37.74, cold
file cache; the repeat above is in line).

The first MTP runs at 98K had a 2.4x slower prefill from the 528-token warm-up on (L1 1067-1114, L3 1438-1449; decode
and answers fine). Not the code: Steam (started for a game in the afternoon) held ~420 MB of Vulkan0 VRAM (desktop
adapter 1430 -> 1850 MB dedicated), and h5 + MTP at 98K had only 564 MiB to spare, so WDDM paged buffers out (the
same collapse as h4, see above). With Steam closed the run above is in line. An L1-only repeat looked normal only
because it ran at a 16K context. Check the desktop card's dedicated memory before MTP runs on Vulkan0.

## f8 KV tail under host KV (W30-style check, 2026-12-10)

Same setup as the h5 rows above (Q6, two GPUs, all KV layers in RAM, blk.35-39 experts in RAM, MTP n=2), current
build, Steam closed. f16 tail = default (last 12 KV layers f16), f8 tail = `LLAMA_VK_MTP_KV_LAST_F16=0`. Synthetic =
answers harness (one server at 98K, levels 1-3); real text = bench2 `repo-snapshot` context (repository files,
server per level at 16K / 49K / 98K). Prefill / decode t/s, acceptance accepted/drafted:

| prompt | tail | L1 | L2 | L3 |
|---|---|---|---|---|
| synthetic | f16 | 3468 / 70.21, 74/105 | 4150 / 68.91, 149/209 | 3944 / 64.80, 141/227 |
| synthetic | f8 | 3583 / 68.52, 68/117 | 4039 / 71.89, 143/223 | 3997 / **74.60**, 148/212 |
| real text | f16 | 2755 / 63.43, 69/114 | 3525 / 63.53, 136/236 | 3259 / 63.12, 140/229 |
| real text | f8 | 2823 / **71.72**, 71/109 | 3467 / **70.84**, 142/226 | 3729 / 65.78, 135/238 |

Acceptance is deterministic: the f8 synthetic run repeated (with Steam still open, prefill paged) gave the same
counts, and so did the two f16 synthetic runs with levels 1-3. Decode with the f8 tail: -2.4 / +4.3 / +15.1% (synthetic) and
+13.1 / +11.5 / +4.2% (real text); prefill -3..+14%; ~200 MiB more free VRAM per card (smaller KV stage and block
caches) and half the host KV (480 instead of 960 MiB per card). Acceptance moves both ways by 4-8 points depending
on the prompt, without the collapse D096 saw before the hidden-state handoff. All answers correct.

Default since 2026-12-11: no automatic f16 tail when `LLAMA_VK_KV_HOST_LAYERS` > 0 (`common_context_params_to_llama`
logs "with host KV ... no f16 tail"; an explicit `LLAMA_VK_MTP_KV_LAST_F16=N` still adds one). Check run, real text,
no tail env: 2821 / 70.77, 71/109 | 3468 / 69.83, 142/226 | 3705 / 64.06, 135/238 - the f8 tail's acceptance to the
token, decode within 3% of the f8 row, 480 MiB of host KV per card.

## Qwen3.8-27B on one GPU (Vulkan0, x8), no MTP (2026-12-10)

Qwen3.8-27B-UD-MXFP4-requant (dense, 64 layers, 16 attention layers with 4 KV heads x 256, KV f8 = 32 KiB per
token), `-dev Vulkan0`, b8192/ub1024, answers harness, all answers correct, Steam closed (the desktop still holds
~1.4 GB of this card). `LLAMA_VK_KV_HOST_LAYERS=N` puts the last N attention layers' KV in pinned RAM (D158).
Prefill / decode t/s:

| context | setup | L1 (7.9K) | L2 (30.6K) | L3 (64K) |
|---|---|---|---|---|
| 16K | KV in VRAM, input layer on the GPU (default) | 299 / 23.91 (VRAM spill) | | |
| 16K | KV in VRAM, `LLAMA_NO_INPUT_OFFLOAD=1` | 1287 / 34.46 | | |
| 49K | `LLAMA_NO_INPUT_OFFLOAD=1`, KV 16/16 in RAM | 1237 / 25.93 | 1133 / 14.16 | |
| 49K | same, KV 10/16 in RAM | 824 / 28.44 | 605 / 18.48 (VRAM edge, 267 MiB free) | |
| 98K | same, KV 16/16 in RAM | 1292 / 25.84 | 1148 / 14.16 | 529 first request, 905 repeats / 8.68 |
| 16K | KV in VRAM, no env (automatic input rule, 2026-12-11) | 1223 / 34.16 | | |

- The fork offloads the input embedding (644 MiB MXFP4) to the GPU by default; on a single card that is the
  difference between paging and fitting. `LLAMA_NO_INPUT_OFFLOAD=1` keeps it on the CPU (GET_ROWS). Since
  2026-12-11 this happens on its own on a single GPU when all the weights would leave less than 3 GiB of the
  reported free memory (here 13850 MiB of 15419; the reported free memory does not see the desktop, hence the
  margin); `LLAMA_NO_INPUT_OFFLOAD=0` forces the GPU. On Vulkan2 at 16K the CPU embedding costs nothing: 1306 / 34.41
  on the CPU, 1278 / 34.28 on the GPU (L1, one run each).
- Host KV costs decode exactly the PCIe read of the whole KV of the host layers per token (no QSA selection in this
  model): +9.6 ms at 8K, ~+39 ms at 30K, ~+86 ms at 64K, i.e. ~25 GB/s on x8. Prefill stays within 4% up to 30K
  (KV prefetch on the transfer queue); the 64K prefill is ~905 t/s once warm.

### Vulkan2 (x4, no desktop), 2026-12-11

Same model and harness, `-dev Vulkan2`, input layer on the CPU (automatic), all KV in VRAM:

| context | L1 (7.9K) | L2 (30.6K) | free VRAM |
|---|---|---|---|
| 16K | 1306 / 34.41 | | 1659 MiB |
| 49K | 1298 / 34.34 | 1150 / 31.97 | 544 MiB (KV 1536 MiB) |

Without the desktop the whole 49K KV fits: the 30K decode is 2.26x the Vulkan0 host-KV run (31.97 vs 14.16) at the
same prefill, and the x4 link does not matter once nothing crosses it per token.

98K (L3 = 64287-token prompt), one card, all answers correct:

| card, KV | L1 (7.9K) | L2 (30.6K) | L3 (64K) | free VRAM |
|---|---|---|---|---|
| Vulkan0, f8, 16/16 layers in RAM (above) | 1292 / 25.84 | 1148 / 14.16 | 529 first, 905 repeats / 8.68 | |
| Vulkan2, f8, 7/16 layers in RAM | 1299 / 27.18 | 1150 / 16.07 | 731 / 10.02 | 84 MiB |
| Vulkan2, q4_0, all in VRAM (1728 MiB) | 1208 / 34.59 | 986 / 33.07 | 759 / **31.05** | 467 MiB |

f8 KV at 98K is 3 GiB and does not fit next to 13 GB of weights, so every f8 variant pays the PCIe read of its host
layers per token. q4_0 KV (18 KiB per token) fits whole on the card without the display and keeps the 64K decode at
31 t/s, 3.6x the host-KV runs; it costs prefill (-14% at 30K against f8 on the same card) and KV precision, which
only the two record checks cover here (no perplexity run). For a single-card Qwen3.8 run: Vulkan2, f8 KV up to ~49K,
q4_0 KV up to 98K.
