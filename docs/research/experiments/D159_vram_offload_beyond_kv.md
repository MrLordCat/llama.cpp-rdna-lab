# D159: moving more than the KV cache out of VRAM (Vulkan)

Status: analysis (2026-12-08). Follows D158 (attention KV in pinned RAM, criteria met on L1-L4).

## Where the VRAM goes (Qwen4-35B-A3B UD-Q4_K_M, 32.76 GiB)

`build_logs/d159-offload/inventory.py`:

| component | GiB | share | where now |
|---|---|---|---|
| MoE experts (256 x 40 layers + MTP, gate/up IQ4_XS, down Q5_K...) | 19.28 | 58.9% | VRAM |
| PLE table | 10.73 | 32.8% | RAM / NVMe (D156) |
| attention weights | 1.03 | 3.2% | VRAM |
| output | 0.50 | 1.5% | VRAM |
| HC | 0.35 | 1.1% | VRAM |
| token_embd | 0.33 | 1.0% | RAM |
| GDN, shared expert, router, indexer, rest | 0.55 | 1.7% | VRAM |

Everything but the experts is about 2.8 GiB for both cards together. **The experts are the only
large target**: 1.88 MiB per expert per layer (Q4), 8 of 256 used per token per layer.

## Naive offload (existing path): experts of 4 layers in pinned RAM

`-ot blk[.](5|15|25|35)[.]ffn_.*_exps[.]weight=CPU` (1.94 GiB, ~0.95 GiB per card freed), KV f8,
two cards, same evening as the D158 baseline (4076 / 71.3, L3 4782 / 69.7):

| | L1 | L3 |
|---|---|---|
| prefill | 3375 (-17%) | 3725 (-22%) |
| decode | 55.0 (-23%) | 53.1 (-24%) |

Decode: about +1 ms per offloaded layer (CPU computes the 8 experts, GPU -> CPU -> GPU round trip per
layer). Prefill: the scheduler uploads the layer's experts for every 1024-token ubatch, synchronously:
~62 ms per ubatch for 1.94 GiB, ~31 GB/s over both links. Answers correct. Not usable as is.

## Decode routing trace

`GGML_VK_D159_TRACE=1` (temporary, `TMP-D159`): the 8 expert ids of every MoE layer per decode token,
660 tokens over L1-L3 plus the answer checks. `route_sim.py`, hit rate per layer:

| VRAM slots per layer | LRU | static top-C (oracle over the same trace) |
|---|---|---|
| 32 (12.5%) | 0.72 | 0.60 |
| 64 (25%) | 0.86-0.88 | 0.82-0.84 |
| 96 (37.5%) | 0.92-0.93 | 0.93-0.94 |
| 128 (50%) | 0.95 | 0.97-0.98 |
| 192 (75%) | 0.97 | 1.00 |

133-221 distinct experts per layer were used in 660 tokens. The static column is optimistic
(fitted on the trace it is scored on); LRU is the honest number.

## Proposed mechanism (same pattern as the D158 decode block cache)

Per MoE layer a VRAM slot tensor of C experts (gate, up, down); the master copy of all 256 experts in
a host-direct (pinned, GPU-imported) buffer.

- **Decode** (one token): after the router top-k, an update shader maps the 8 ids to slots (CLOCK/LRU,
  misses get slots), a copy shader pulls the missing experts from host memory over PCIe (~1.9 MiB each),
  MUL_MAT_ID runs on the slot tensor with remapped ids. No CPU round trip, no host sync.
  C = 128: ~16 misses per token (8 per card), ~15 MiB per card per token, about 1 ms at ~15 GB/s:
  estimated -7..-14% decode. C = 64: ~3x the misses.
- **Prefill** (ubatch touches nearly every expert): the layer's experts are copied into a VRAM stage on
  the transfer queue one layer ahead (D158 item 5). At ~15 GB/s per card a full layer (470 MiB) takes
  ~31 ms against ~5 ms of compute per layer at ub 1024, so prefill needs a larger ubatch (4096+) or
  only the cold part in RAM (C = 128: 235 MiB per layer, ~16 ms, hidden at ub 4096).

VRAM freed (Q4): C = 128 -> 9.6 GiB (4.8 per card); C = 64 -> 14.5 GiB. For full Q6 the experts are
most of the 28.4 GB body, so C = 128 would fit it with room to spare.

## Prototype (2026-12-08, not committed)

- `LLAMA_VK_EXPERTS_HOST=<regex>` (loader): matching `_exps` tensors go to the per-device host-direct
  buffer (D158). Q3_K/Q6_K stay in VRAM: Vulkan repads their blocks (D153), the host layout reads as
  garbage (first try: every answer `箭////`).
- Prefill (MUL_MAT_ID with > 8 tokens): the whole tensor is copied into a VRAM stage before the
  matmul, synchronously, on the compute queue.
- Decode (<= 8 tokens): per MoE layer one cache of `GGML_VK_EXPERT_CACHE_SLOTS` experts (default 128)
  for all host tensors of the layer (gate/up/down share the routing). At the layer's first MUL_MAT_ID:
  `expert_cache_update.comp` (1 workgroup, CLOCK in shared memory, ids rewritten to slots), then
  `expert_cache_copy.comp` pulls the misses of all three tensors; the mat-vec kernels bind the cache
  and the rewritten ids. Without a cache the mat-vec reads the routed experts from host memory.

Q4, two cards, KV f8. Decode from `srv_decode.ps1` (256-token shots, warm shot), base 79.5 t/s:

| host layers | slots | misses / layer / token | decode | change |
|---|---|---|---|---|
| 4 | 128 | - | 78.2 | -1.7% |
| 16 | none (in-place host reads) | 8 | 36.5 | -54% |
| 16 | 64 | ~1.0 | 65.0 | -18% |
| 16 | 96 | ~0.5 | 69.1 | -13% |
| 16 | 128 | 0.08-0.24 | 72.1-73.0 | -8..-9% |

Breakdown at 16 layers, 128 slots: miss copies ~0.55 ms per token (~130 us per missed expert,
1.5 MiB at ~10-12 GB/s); the update dispatch + barrier ~45 us per layer, of which the serial CLOCK loop
~12 us (an update that only loads and stores the state: 76.3 vs 75.2). The GPU time of the mat-vec
kernels on the cache is unchanged (+0.3 us per call). Run-to-run noise of 256-token shots is +-2-3%;
768-token shots with 8 host layers and no cache work: 78.4 vs 79.95 (-2%). A cache of all 256 experts
at 16 layers does not fit VRAM (measurements with it discarded).

Prefill, 4 host layers (L1 / L3): 3070 / 3425 against 4076 / 4782 (-25% / -29%): ~12 GB/s per card,
the synchronous copy of 470 MiB per layer per 1024-token ubatch is not hidden. All answers correct
with slots 128 and with no cache (L1, L3).

VRAM: per host layer the model buffer shrinks by ~470 MiB and the cache takes 224 MiB (128 slots).

Next: (1) prefill copy on the transfer queue one layer ahead (D158 item 5), larger ubatch or only the
cold half; (2) parallel update shader; (3) fewer misses (slot count per layer, policy, expert
prediction from the previous layer); (4) Q3_K/Q6_K through the repad shader.

## Speed recovery (2026-12-09)

Changes: expert groups per ids tensor are built once per graph (`ggml_vk_expert_plan`; the decode path
scanned the whole graph on every MUL_MAT_ID); prefill copies the host expert tensors into a ring of
`GGML_VK_EXPERT_PREFETCH_DEPTH` (default 3) VRAM slots on the transfer queue, depth tensors ahead of the
matmul (timeline semaphores as in D158; `GGML_VK_EXPERT_PREFETCH=0` restores the synchronous copy).
Ring: 3 x 176 MiB per card.

**PCIe link matters.** Vulkan2 sits on PCIe5 x4, Vulkan0 on x16. 8 host layers (ub 1024):
on Vulkan2 L1/L3 prefill 2460 / 2816 (-40%), on Vulkan0 3947 / 4243 (-3% / -5%).
So only the x16 card's layers go to RAM, and `-ts 2,3` gives it more layers.

Same-hour base (KV f8, ub 1024, `-ts 1,1`): L1 4071 / 69.0, L3 4479 / 64.2.

| setup | L1 pp / tg | L3 pp / tg |
|---|---|---|
| 4 host layers (both cards), ub 1024 | 3758 / 66 (-8% / -4%) | 4329 / 64.1 (-3% / 0%) |
| 16 host layers (both cards), ub 1024 | 2294 / 61.0 (-44% / -12%) | 2730 / 59.9 (-39% / -7%) |
| 16 host layers (both cards), ub 4096 | 3335 / 60.9 | 4482 / 61.3 |
| 16 host layers, 15 on x16 card, `-ts 2,3`, ub 1024 | 3310 / 67.5 (-19% / -2%) | 3662 / 66.5 (-18% / +4%) |
| same, ub 4096 | 3850 / 62.9 (-5% / -9%) | 4685 / 61.0 (+5% / -5%) |

All answers correct. 16 host layers = 6.4 GB of experts in RAM; free VRAM at exit +2.7 GB over both
cards (decode caches 16 x 224 MiB and the ring take the rest; fewer slots would free more).
(Layer 16 landed on Vulkan2 with `-ts 2,3`; the regex should start at 17.)

## PCIe utilisation (2026-12-09)

Probe `build_logs/d159-offload/pcie_probe.cpp` (plain Vulkan, 512 MiB host -> VRAM, no model):
Vulkan2 (bus 6, slot Gen5 x4, GPU-Z confirms) 14.4 GB/s, Vulkan0 (bus 3, Gen5 x8) 28.5 GB/s; both at
once 14.4 + 28.6. Driver vs imported host memory, transfer vs compute queue and region size
(1-512 MiB) make no difference; there is one transfer-only queue per card. The links are healthy.

Where prefill time goes with host experts (Q4, ub 1024, 8 layers = 3.66 GB on Vulkan2): the cards run
the ubatch one after the other, so a card can only overlap its copies with its own compute (~0.12 s).
Ring depth 1 / 3 / 6 tensors: 2292 / 2416 / 2649 t/s; depth 6 = 0.387 s per ubatch against a floor
of 0.374 s (0.12 s Vulkan0 + 0.254 s copy). The link is near fully used; the loss is the byte volume.
Rule of thumb: per ubatch a card copies for free about its compute time x link speed
(ub 1024: Vulkan2 ~1.7 GB, Vulkan0 ~3.4 GB; ub 4096: ~7 / ~14 GB).

Rejected: (a) copying the next graph's first tensors while the other card computes
(`GGML_VK_EXPERT_PREFETCH_NEXT=1`, opt-in): 2278 vs 2416 on Vulkan2, neutral on Vulkan0 - the ring
covers only ~32 ms of the ~120 ms gap. (b) forcing pipeline parallelism (it is off because of
`-ot` and the MTP-on-Vulkan rule): base 4078/4454 vs 4191/4568, decode worse; with host experts no gain.

Large ubatch, 24 layers in RAM (8 on Vulkan2 = 3.66 GB, 16 on Vulkan0 = 6.75 GB), `-ts 2,3 -ub 4096`
(base with `-ts 2,3 -ub 4096` does not fit Vulkan0: 970 t/s). Prefill / decode t/s, single runs, the
machine is noisy (base ub 1024 L1 gave 4191 and 4840 in the same day):

| | L1 | L3 | free VRAM (Vulkan2 + Vulkan0) |
|---|---|---|---|
| base ub 1024 | 4840 / 69.1 | 4767 / 64.0 | |
| base ub 4096 | 3711 / 66.1 | 4660 / 63.8 | 3482 + 1829 = 5.3 GB |
| 24 layers in RAM, ub 4096 | 3570 / 60.2 | **5135** / 58.3 | 6956 + 2491 = 9.4 GB |

Answers correct. L3 prefill +8% over both bases; L1 (two ubatches of 4096) -4% vs ub 4096 and
-26% vs ub 1024. Decode -9…-13% with 24 decode caches of 128 slots: the decode side is now the limit.

## Decode side (2026-12-09)

1. `expert_cache_step.comp` replaces update + copy (one dispatch, one barrier per layer and token):
   every workgroup runs the CLOCK policy on the ~2 KB state read from one half of the state buffer,
   workgroup 0 writes the other half (halves swap per call), then all copy the misses with 4 loads in
   flight per thread. `GGML_VK_EXPERT_CACHE_STEP=0` restores the two-dispatch path - removed 2026-12-10
   (audit): the legacy path (`expert_cache_update.comp` + `expert_cache_copy.comp`) disagreed with the
   alternating meta halves; `expert_cache_step.comp` is the only path now. Measured neutral
   (warm decode, 24 layers: 68.0 vs 67.8 t/s; base 71.2), kept because it is simpler and allows (2).
2. Misses decide the decode loss. Bench text routes far more widely than the essay prompt: misses per
   layer and token with 128 slots - first 8 tokens ~5-6, tokens 8-32 ~1.5, steady 0.5-0.8 (essay: 0.1-0.25).
   At ~120 us per miss (1.8 MB, shader copy ~15 GB/s mixed cards) that is the whole loss.
3. Prefill warm-up (`GGML_VK_EXPERT_CACHE_WARM`, default on): the prefill MUL_MAT_ID has the full expert
   tensor in VRAM, so the experts routed by the last 15 tokens of every ubatch go into the decode cache
   VRAM -> VRAM (first tensor of the layer runs the policy, the others copy its miss list; <1% of a
   ubatch). Misses -20…-30% in every window, L1 decode 61.6 vs 59.9.
4. Slots per device: `GGML_VK_EXPERT_CACHE_SLOTS=Vulkan2=192,128` (bare number = default).

Result, Q4, KV f8, `-ts 2,3 -ub 4096` for the offload rows, base run in the same window, answers correct:

| | L1 prefill / decode | L3 prefill / decode | free VRAM (2 cards) |
|---|---|---|---|
| base ub 1024 | 4477 / 68.2 | 4675 / 65.0 | ~5.9 GB |
| 24 layers (8 Vulkan2 @192 slots, 16 Vulkan0 @128) | -21% / -9.8% | +8% / -5.9% | 8.5 GB |
| 20 layers (4 Vulkan2 @192, 16 Vulkan0 @128) | -13% / -5.3% | +10% / -4.2% | 8.0 GB |

The decode caches take back half of what a Vulkan0 layer frees (464 MiB layer, 232 MiB cache at 128
slots). Next: fewer bytes per miss or fewer misses (smarter policy, prediction of the next layer's
experts), and the disk tier.

## Fewer misses at a fixed cache size (2026-12-09)

Trace of L1 + L3 (prefill and decode routing, `GGML_VK_D159_TRACE=1`, base run; files
`build_logs/d159-offload/trace_l13_Vulkan{2,0}.txt`) replayed by `policy_sim.py` at 128 slots, misses per
layer and decode token (decode run windows 0-8 / 8-32 / 32+ / all), Vulkan2 and Vulkan0:

| | Vulkan2 all | Vulkan0 all | Vulkan2 0-8 |
|---|---|---|---|
| LRU, no warm-up | 0.510 | 0.448 | 2.21 |
| LRU, warm-up from the last 15 prompt tokens at the MRU end (previous GPU mode) | 0.582 | 0.490 | 2.46 |
| LRU, warm-up of up to 64 experts at the LRU end ("cold") | **0.443** | **0.377** | **1.70** |
| Belady (optimal eviction, no warm-up) | 0.416 | 0.408 | 2.17 |

`overlap_check.py`: the first answer token shares 3.2-3.7 of 8 experts with the last 15 prompt tokens
but 4.8-5.1 with the last 15 tokens of the previous answer - writing uses other experts than reading, so a
warm-up must not push out what decode used. GPU: mode 2 of `expert_cache_step.comp` (hits keep their
reference bit, prompt experts enter with ref 0, last 8 tokens) is the default warm-up. Bench decode,
24 layers, interleaved r2: warm-up 61.2 / 58.4 vs none 60.0 / 58.8 (L1 / L3) - within noise, as
expected from 0.07 fewer misses per layer (~1%).

Rejected: frequency policies (LFU with decay 0.9-0.99: 0.80-1.37 misses, worse than LRU); predicting
layer l+1 from layer l by online co-occurrence (`predict_sim.py`): top-8/16/32 predictions contain
0.2-1.1% of the misses - they name experts that are already cached; misses are rare experts. Policy
headroom: Belady is only ~25% below LRU in the steady state.

Cost of a miss (srv_decode, 16 slots vs 256 slots, misses counted): Vulkan0 61 us (~31 GB/s, link
28.5), Vulkan2 130 us (~14.6 GB/s, link 14.4). The shader copy already runs at link speed; at
0.4-0.5 misses per layer the misses are ~1.2 of the ~1.7 ms decode loss with 24 layers.
Remaining levers: put host layers on the x8 card (half the miss cost), or overlap the miss copy with
the matmuls of the cached experts (split pass).

Both not pursued. Placing host layers by slot width is board-specific (not useful to other users).
The split pass was priced before coding: in the bench trace a layer call has a miss in 37-43% of
cases with 1.85 misses on average (113 us copy on x8, 237 us on x4). Only gate + up of the cached
experts (~25 us) can run under that copy (down needs the GLU of all experts), so at most ~1.4% decode,
and the split costs ~5-7 us per host layer and token (policy dispatch, a barrier, two pass-B
dispatches) on every host layer: net ~0.5%, below the +-2-3% run noise. Rejected by estimate.

## Disk tier: measurements (2026-12-09)

NVMe read probe (`build_logs/d159-offload/disk_probe.cpp`, unbuffered reads of the Q4 shard on D:,
Samsung 970, PCIe 3.0 x4): sequential 3.55 GB/s (4-16 MiB chunks, any queue depth); one random
1.5 MiB expert 580 us at QD1, ~440 us per expert at QD 2+ (3.57 GB/s); 512 KiB 265 us; 256 KiB 183 us.
Against RAM -> VRAM a miss from disk costs 4-9x more; prefill can stream ~6 layers (464 MiB each) per
4096-token ubatch.

The GPU cannot read the disk, so an exact disk tier needs the GPU to tell the host which experts are
missing in the middle of a token and wait for them. Channel probe (`chan_probe.cpp`, both cards,
each alone and both at once, 400 layers, median of 5):

| mechanism | cost per layer |
|---|---|
| GPU writes a request to host memory and spins on the reply, host thread spins (one command buffer), flags in `VK_AMD_device_coherent_memory` device-uncached host memory | **2.2-2.6 us** (short work), 6.8-7.8 us (120-150 us work, clock noise); 0 timeouts in 2000 |
| same in ordinary host-visible memory (cached or uncached) | does not work: the GPU never sees the reply (reads hit a GPU cache) |
| same, reply read with `atomicAdd(x, 0)` | hangs on long runs - dropped |
| one submission per layer, host-signalled timeline semaphores | ~80 us (37 us of it is the extra submission) |

Enabling the coherent-memory feature does not slow other work (base 5.59 / 7.49 vs 5.60 / 7.49 us per
layer, interleaved). No driver resets in the System log during the probes.

Design (exact): experts of disk layers stay in the GGUF file; the decode cache policy runs as now, a
request shader writes the miss list to the channel and waits only when there are misses; a host thread
per device reads the missing expert slices (buffered reads: the Windows file cache acts as an elastic
RAM tier) into a small pinned staging buffer and replies; a copy shader moves them into the VRAM slots.
Prefill streams the disk layers' tensors file -> pinned ring -> VRAM ring (transfer queue waits on a
host-signalled timeline value).

## Disk tier prototype (2026-12-09, not committed)

`LLAMA_VK_EXPERTS_DISK=<regex>` puts matching `_exps` tensors in a Vulkan "disk" buffer type: no memory,
the loader registers file + offset instead of loading (`ggml_backend_vk_disk_tensor_set_source`).
Runtime in `vk_disk.inc` + `expert_disk_request.comp` as designed above. Env: `GGML_VK_EXPERTS_DISK_UNBUFFERED=1`
(bypass the Windows file cache, 4 KiB-aligned bounce reads), `GGML_VK_EXPERTS_DISK_RING` (pinned prefill
slots, default 2, clamped 1..8), `GGML_VK_EXPERTS_DISK_SPIN` (GPU poll limit, default 1,000,000), `..._STATS`;
`..._DEBUG` was removed 2026-12-10 (audit): its per-request print is superseded by `..._STATS`.

Two traps on the GPU poll: spirv-opt (`-O`) hoists a plain volatile load out of the wait loop (the shader
is now built without `-O`), and the AMD driver compiler does the same (100M "polls" in ~2 ms). As in the
probe, the poll goes through a function that picks `atomicAdd(rep, 0)` or the plain load by a push
constant (always 0); the atomic branch keeps the load in the loop. Then ~1-10k polls per wait, no timeouts.

Q4, KV f8, two cards, answers correct in every run (L1 and L3, 2 records each). 8 Vulkan0 layers (25-32)
out of VRAM, `-ts 2,3 -ub 4096`; base `-ts 2,3 -ub 1024`, same hour:

| | L1 pp / tg | L3 pp / tg | Vulkan0 free |
|---|---|---|---|
| base | 5302 / 76.0 | 5025 / 73.0 | 0.3 GB |
| 8 layers RAM (pinned) | 3640 / 70.9 | 4641 / 67.9 | 1.2 GB |
| 8 layers disk, OS file cache | 2588 / 68.2 | 3223 / 48.3 | 1.2 GB |
| 8 layers disk, unbuffered (cold NVMe) | 2141 / 63.6 | 2351 / 44.8 | 1.2 GB |

Short `llama-cli` check, 2 layers (5, 30), essay prompt, 256 tokens: base 90.6, RAM 97.4, disk 95.8,
disk unbuffered 91.2 t/s decode (noise); greedy output identical. Disk decode: 1-4 misses per layer
call, 0.3-1.1 ms read each request (file cache).

Findings: (1) the tier is exact and frees the same VRAM as the RAM tier, with zero RAM for the master
copy in unbuffered mode; (2) decode with few misses is free, but at L3 (bench text, ~0.7 misses per layer
and token) every miss stalls the GPU for host read + copy (~1 ms against ~0.12 ms from pinned RAM):
-34% decode; (3) prefill reads 3 whole tensors per layer per ubatch from the file (~3.5 GB/s cold).
Next: parallel host reads (one thread per tensor / miss), cheaper staging writes, overlap of the wait
with the hit experts' work, and a partial prefill read (only the experts routed in the ubatch).

### Parallel reads, repeated L3 (2026-12-09)

The L3 decode of 48.3 above was an outlier: repeated runs of the same setup give 63. The reads of one
request are now split over `GGML_VK_EXPERTS_DISK_THREADS` threads (default 4; a file-cache hit is a
synchronous copy in the calling thread). Periodic statistics every 1024 layer calls
(`GGML_VK_EXPERTS_DISK_STATS`). Same setup (8 Vulkan0 layers, `-ts 2,3 -ub 4096`), L3 decode, two runs each,
answers correct in all:

| | decode t/s | read per expert (Vulkan0) |
|---|---|---|
| RAM (pinned) | 67.9 / 68.2 | - |
| disk, file cache, 1 thread | 63.2 / 63.2 | 0.32-0.35 ms, 5.3-5.8 GB/s |
| disk, file cache, 4 threads | 64.9 / 64.9 | 0.17-0.21 ms, 8.9-11.2 GB/s |
| disk, unbuffered (NVMe), 4 threads | 56.7 / 56.8 | 0.97 ms, 1.9 GB/s |

About 2.8 misses per layer call with misses, 1.0-2.0 per layer call on average early in the answer.
The remaining loss equals the read time (file cache: 0.78 ms per token of reads against 0.7 ms lost;
NVMe: random 0.6 MiB reads, latency bound). Hiding it inside the layer is not possible: only the hit
experts' gate/up mat-vecs (tens of us) could run before the wait. So the levers are the hit rate (more
slots for disk layers) and the file cache: in buffered mode Windows keeps the hot experts in pageable RAM
as far as RAM allows, -4.6% decode against pinned RAM, and nothing pinned.

## Summary: VRAM vs RAM vs disk (2026-12-09, same session)

Q4, KV f8, two cards, answers correct in every row. PLE table streamed from the file in all three.
- **standard**: everything else in VRAM, `-ts 2,3 -ub 1024` (L5: `-ts 2,3` overflows VRAM, 388 / 34.7, so `-ts 1,1`).
- **RAM**: experts of 20 layers (13-16 Vulkan2 with 192 slots, 17-32 Vulkan0 with 128) in pinned RAM + attention
  KV in RAM (D158), `-ts 2,3 -ub 4096`.
- **disk**: the same 20 layers read from the GGUF on NVMe, unbuffered (cold), KV in RAM.

| | standard | RAM | disk (cold NVMe) |
|---|---|---|---|
| L1 pp / tg | 5323 / 75.8 | 3690 / 68.5 (-31% / -10%) | 1130 / 50.3 (-79% / -34%) |
| L2 | 5342 / 71.5 | 5025 / 68.8 (-6% / -4%) | 1149 / 49.1 (-78% / -31%) |
| L3 | 5081 / 72.5 | 5285 / 66.4 (+4% / -8%) | 1206 / 46.1 (-76% / -36%) |
| L5 (189K) | 4220 / 63.0 | 3793 / 57.9 (-10% / -8%) | 1166 / 41.2 (-72% / -35%) |
| free VRAM at L3 (Vulkan2 + Vulkan0) | 6.0 + 0.3 = 6.3 GB | 5.9 + 3.5 = 9.4 GB | 5.9 + 3.5 = 9.4 GB |
| free VRAM at L5 | 2.9 + 1.5 = 4.5 GB | 4.6 + 2.1 = 6.7 GB | 4.6 + 2.1 = 6.7 GB |

**The free-VRAM rows are wrong** (see "Correction: real VRAM use" below): they come from the exit-time
`common_memory_breakdown_print`, which counts disk tensors as VRAM and misses buffers created during the
first requests. Measured with the OS counters the RAM and disk rows at these ubatch sizes save no VRAM.

Weights moved out of VRAM: 9.2 GB (Vulkan2 1.9, Vulkan0 7.3); the decode caches (20 layers, 232-348 MiB
each) and the prefill ring take back ~6 GB, so the net gain is ~3 GB at 98K and ~2.2 GB at 200K. Fewer
slots free more VRAM at the cost of misses. Disk prefill is bound by reading 3 whole tensors per layer per
ubatch (~1150 t/s at any length); disk decode by ~1 ms random reads per miss.

### Cold-disk prefill (2026-12-09)

The disk reads the same 9.1 GiB per ubatch whatever its size, so a larger ubatch is the lever. Same 20 disk
layers, unbuffered, answers correct in all runs:

| | L1 pp / tg | L3 pp / tg | free VRAM at L3 |
|---|---|---|---|
| `-ub 4096` | 1130 / 50.3 | 1206 / 46.1 | 9.4 GB |
| `-b 8192 -ub 8192` | 1813 / 42.4 | **2135** / 45.7 | 8.5 GB |
| same, ring depth 6, 4 pinned slots | 1850 / 42.0 | 2140 / 45.7 | 7.4 GB |
| `-b 16384 -ub 16384` | - | 2077 / 42.3 | 6.4 GB |
| ub 8192, aligned reads straight into the pinned slot | 1820 / 42.2 | 2123 / 46.2 | 8.5 GB |

Per-thread statistics (`GGML_VK_EXPERTS_DISK_STATS`): Vulkan0 (16 layers, 7.3 GB per ubatch) reads 85% of the
time at ~2.55 GB/s, Vulkan2 overlaps its 1.9 GB; together with the PLE rows the drive (Samsung 970, PCIe 3.0
x4, 3.55 GB/s alone) is near its limit. Bounce copies were not the cost (aligned direct reads: same speed,
kept because they save CPU). Next lever: read only the experts that are not already in the layer's VRAM
decode cache (128 of 256 = half the bytes); the rest is copied VRAM -> ring.

### Partial prefill reads (2026-12-09)

`GGML_VK_EXPERTS_DISK_PARTIAL` (default on): at the start of every prefill graph the host synchronises and
reads the expert -> slot map of each disk layer's decode cache (current state half, ~1 KB per layer). The
host thread reads only the runs of experts that are not cached into the pinned slot (aligned windows may
spill < 4 KiB into a cached neighbour); the transfer queue copies the slot into the VRAM ring as before; on
the compute queue, before the tensor's own warm-up, one `vkCmdCopyBuffer` with one region per cached expert
fills the gaps from the cache (once per tensor and graph). A tensor's cache slots change only at its own
warm-up, so the snapshot taken at graph start stays exact until then. A large ubatch routes to nearly all
256 experts, so any cached expert saves its read, whatever the policy put there.

Same setup (20 disk layers, unbuffered, `-ts 2,3 -b 8192 -ub 8192`), answers correct:

| | L1 pp / tg | L3 pp / tg | Vulkan0 bytes read per ubatch |
|---|---|---|---|
| whole tensors | 1826 / 42.6 | 2124 / 46.2 | 7.46 GB |
| partial reads | **2114 / 42.5** | **3091 / 46.1** | 3.75 GB |
| partial, queue depth 16 / 32 | 2126 / 2129 | 3147 / 3055 | same |

The caches are empty only on the very first request of a server: its first ubatch reads everything
(~1830 t/s at L1); afterwards half of each layer is in VRAM (Vulkan2, 192 slots: three quarters).
Reads are now runs of a few experts at ~2.2 GB/s; queue depth does not change it.

### Disk decode (2026-12-09)

Decode loss = miss reads: ~1 ms per cold expert (1.8 MiB, 3 reads), the GPU waits. In the first 64 tokens
after a prefill Vulkan0 missed ~1110 experts (17 per token): the old prefill warm-up only put the experts of
the last 8 tokens into the cache, so the cache stayed mostly empty during short answers, and 192 instead of
128 slots changed nothing (1107 misses).

**Fill warm-up** (`GGML_VK_EXPERT_CACHE_FILL`, default on; `expert_cache_step.comp` mode 3, one workgroup):
at every prefill ubatch the first tensor of a layer counts the experts routed by all its tokens and keeps
the `slots` most frequent ones in the cache (cached ones win ties, unrouted ones never enter, the experts of
the last 8 tokens always enter); every tensor then copies the miss list ring -> cache (mode 1). The miss list
holds up to 512 pairs now. RAM tier unchanged (L1 3799/68.3 vs 3893/67.1 without it).

Cold disk, 20 layers, `-ts 2,3 -b 8192 -ub 8192` (server ctx 16K for L1-only rows, 98K for L1+L3 rows):

| | L1 pp / tg | L3 pp / tg | misses, first / second 64 tokens |
|---|---|---|---|
| before (Vulkan0 128 slots) | 2180 / 41.1 | 3091 / 46.1 | 1110 / 364 |
| 192 slots, old warm-up | 2070 / 41.5 | - | 1107 / 332 |
| fill, 128 slots | 2589 / 44.1 | - | 938 / 295 |
| fill, 128 slots (L1+L3 server) | 2380 / 42.8 | 3067 / 45.6 | 972 / 333 |
| fill, 160 slots | 2887 / 48.8 | - | 704 / 192 |
| fill, 192 slots | 3148 / 55.5 | - | 517 / 95 |
| fill, 192 slots, `-ts 1,1` (L1+L3) | 2694 / 50.4 | **4405** / 50.9 | 384 / 392 |
| fill, 128, OS file cache (not unbuffered) | 2742 / 58.2 | 4167 / 45.3 | 0.2 ms per miss |

192 slots per disk layer leave as much free VRAM as the standard layout (6.4 GB at L3), so they defeat the
purpose; 128 slots keep the +3 GB.

Checks that did not help: smaller read pieces (128 KiB, queue depth 8: 2.5 ms per expert instead of 1.0),
one read thread instead of four, 4 CPU threads instead of 8. Bounce copies cost 0.08 ms per expert. A
standalone reader (`build_logs/d159-offload/iolat`) gets 0.69 ms for the same three 600 KiB reads, with or
without idle gaps, so ~0.3 ms per expert stays unexplained.

`-ub 8192` costs the **RAM tier** its long-context decode: L3 47.3 t/s (pp 4054) vs 64.2 (pp 5093) at
`-ub 4096`, L1 62.6 vs 66.4. The disk tier does not show it: L3 tg 45.6 at both ubatch sizes, while its
prefill needs 8192 (L3 pp 3067 vs 1876). At L3 the cold disk decode is miss-bound (5-8 misses per token).

One server exited silently on its first request (`d159dec_t4`, `LLAMA_ARG_THREADS=4`); the identical rerun
passed. Not reproduced yet.

### Disk tier tuning (2026-12-10)

The tuning envs are read once and clamped to a safe range with a warning when out of it
(`ggml_vk_disk_env_clamp`, `vk_disk.inc` / `vk_backend_execution.inc`):

| Var | Default | Range |
| --- | ---: | --- |
| `GGML_VK_EXPERTS_DISK_THREADS` | 4 | 1..64 |
| `GGML_VK_EXPERTS_DISK_QD` (prefill reads in flight) | 8 | 1..64 |
| `GGML_VK_EXPERTS_DISK_DQD` (decode reads in flight per thread) | 4 | 1..64 |
| `GGML_VK_EXPERTS_DISK_PIECE` | 4096 KiB | 4 KiB..1 GiB |
| `GGML_VK_EXPERTS_DISK_SPIN` | 1,000,000 polls | 1000..100,000,000 |
| `GGML_VK_EXPERTS_DISK_RING` | 2 | 1..8 |
| `GGML_VK_EXPERT_PREFETCH_DEPTH` (RAM tier) | 3 | 1..8 |

A decode request carries at most 64 misses: a decode call routes at most 64 ids (`GGML_VK_EXPERT_IDS_MAX`),
which is also the size of the host staging regions.

## Correction: real VRAM use (OS counters, 2026-12-09)

The free-VRAM figures above came from llama's exit-time memory breakdown. It counts the disk tensors as
VRAM model memory, and the expert caches, prefill rings, staging and the ubatch work buffers are created
during the first requests and show up only as "unaccounted" (sometimes negative). The user saw both cards
nearly full in Task Manager during prefill. New harness `build_logs/d159-offload/memrun.ps1` samples
`\GPU Adapter Memory(*)\{Dedicated,Shared} Usage` once a second (memory counters only) during a full L1+L3
run (server ctx 98K) and reports the peaks. Vulkan0 carries 1.6 GB of other processes at idle (dwm 567 MB,
VS Code 422, Steam 288, AMD software ~230, FanControl 89); Vulkan2 carries none. Shared = above idle (0.2 GB).

| config | ubatch | Vulkan2 peak | Vulkan0 peak (incl. 1.6 others) | shared Vulkan2 / Vulkan0 | L1 pp / tg | L3 pp / tg |
|---|---|---|---|---|---|---|
| standard | 1024 | 9.96 GB | 15.99 (full) | 0.18 / 0.96 (spill) | 4143 / 73.1 | 3454 / 69.6 |
| standard | 4096 | 12.47 | 16.01 (full) | 0.18 / 3.62 (spill) | 872 / 64.6 | 896 / 66.2 |
| RAM, 20 layers | 1024 | 9.75 | 12.74 | 2.42 / 8.47 (by design) | 2587 / 68.7 | 2838 / 65.8 |
| RAM, 20 layers | 4096 | 12.25 | 15.21 | 2.42 / 8.67 (by design) | 3548 / 67.1 | 4908 / 64.3 |
| disk, 20 layers, cold | 8192 | 13.76 | 16.02 (full) | 1.14 / 3.39 (~2.3 spill) | 2476 / 43.3 | 3033 / 38.9 |

In RAM mode Task Manager's "shared GPU memory" is mostly the offloaded experts and KV themselves (pinned
RAM read by the GPU: 7.9 GB on Vulkan0, 2.2 GB on Vulkan2), not a spill. In standard and disk mode the
shared growth is a spill (VRAM allocations the driver placed in system RAM); with ub 4096 the standard
layout spills 3.6 GB and prefill collapses to ~880 t/s.

Where the 9.2 GB of moved weights go (Vulkan0, 16 layers): decode caches 15 x 232 + 176 = 3.66 GB, prefill
VRAM ring 3 x 176 MiB = 0.53 GB, plus 1.39 + 0.53 GB on Vulkan2. Net, at the same ubatch 1024, the RAM mode
saves ~4.4 GB (Vulkan0 ~17.0 incl. spill -> 12.7, Vulkan2 ~unchanged). Every ubatch step 1024 -> 4096 costs
~2.5 GB per card (standard: Vulkan2 9.96 -> 12.47); 8192 more. The ubatch the offload modes need for fast
prefill (4096 RAM, 8192 disk) eats the whole saving. The model does not fit one 16 GB card in any of these
modes: the RAM mode at ub 1024 still needs ~20.9 GB of VRAM for llama itself.

The standard rows of this session are below the morning baseline (L3 3454 vs 5081) because Vulkan0 spills
with 1.6 GB taken by other processes (in the morning ~0.9 GB).

Levers, by expected effect: (1) find what grows with the ubatch (candidates: sparse-attention indexer
scores / mask of size n_kv x n_ubatch, MoE intermediates, Vulkan prealloc buffers) and chunk it so a large
ubatch for expert streaming costs no VRAM; (2) size the decode caches from a VRAM budget instead of a fixed
128/192 slots; (3) report the real numbers: fix the breakdown (disk tensors are not VRAM; list caches,
rings, staging) and keep `memrun.ps1` as the VRAM check; (4) move VS Code / Steam to the iGPU (Windows
graphics settings), ~0.7 GB on Vulkan0 for every mode.

### Memory breakdown format (2026-12-10)

`common_memory_breakdown_print` now prints one row per device as
`total = free + (self = model + context + compute + backend) + unaccounted | peak`. `backend` is memory the
backend allocated outside ggml buffers (decode caches, prefill rings, staging); `peak` is the device-memory
peak of this process as the backend measured it. A device without the backend proc prints `0` for `backend`
and `-` for `peak`; the older table has neither column. Disk-tier buffer types hold no memory and are not
listed at all. GUI2 reads both formats (`gui2/core/measured.py`), so older logs stay comparable.

## Open constraint: RAM

The master copy of the experts must live in RAM (19.3 GiB for Q4, more for Q6) next to the PLE table
(10.7 / 20.3 GiB, already streamed from NVMe) and the desktop; about 20 GiB of the 32 GiB is free.
Options: (a) all experts in RAM, PLE from disk; (b) only the cold experts in RAM, a static hot set
resident in VRAM only, plus a small dynamic slot pool; (c) cold experts on NVMe (decode misses
~0.3 ms random read each; prefill cannot stream a layer from disk per ubatch).

Tools: `build_logs/d159-offload/{inventory.py,route_sim.py,route_Vulkan*.txt}`.
