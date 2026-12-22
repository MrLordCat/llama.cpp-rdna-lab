# R173: ROCm feature parity - the memory tiers Vulkan already has

## Status

| | |
| --- | --- |
| State | paused 2026-12-20 after section 3x; the parity items P1-P7 are done and every commit is on `origin/master` (`0fa5ebeb7`) |
| Best result | at stock voltage on two cards: Qwen4 Q4 with ngram-v2 ROCm +11% / +6% prompt against Vulkan, decode level (section 3q); the README lanes without MTP ROCm leads the prompt by 5-11% (3u); the quality gate at upstream's level (3w, 3x) |
| Open question | Qwen3.8 with an f8 KV at the narrow verify widths: ROCm ub4 / ub64 KLD 0.00099 / 0.00094 against Vulkan 0.00080 / 0.00056 (equal at f16) |
| Next step | the first items under "Next" (quality after 3x, Q4 MTP at `-ts 21,21`); long contexts continue in [R176](R176_rocm_475k_context.md) |

Backend: ROCm/HIP. Opened 2026-12-16, after [R172](R172_rocm_decode_kernels.md)
explained the decode gap and closed its kernel hypotheses.

**User decision of 2026-12-16 that frames this lane:** nothing is pushed until
ROCm is closed, i.e. until the mechanisms the fork built for Vulkan exist on
HIP - weights in RAM, weights on disk, and the prompt cache in RAM or on disk
for Qwen4. The commits of R172 wait on `master` until then.

## 1. What Vulkan has and HIP does not

The fork's Vulkan-only surface in `src/` is exactly two files - everything else
(MTP, ngram-v2, the prompt cache, the PP/TG scheduler, QSA, the two-card
planner) is backend-agnostic and already runs on ROCm:

| Mechanism | Vulkan side | HIP side today | Note |
| --- | --- | --- | --- |
| **KV in RAM, per device** (`LLAMA_VK_KV_HOST_LAYERS`, `_DIRECT`, `_MODE`, `_POSITION`, `_AUTO_Q8`, `_INDEXER`, `_MTP`) | `ggml_backend_vk_host_direct_buffer_type_for_device`, hook in `src/llama-kv-cache.cpp:420` | nothing; `ggml_backend_cuda_host_buffer_type` is plain pinned staging memory, its device is the CPU | [D158] |
| **Experts in RAM** (`LLAMA_VK_EXPERTS_HOST` regex) | loader hook `src/llama-model-loader.cpp:1706`, VRAM expert cache with `expert_cache_step.comp` (`GGML_VK_EXPERT_CACHE_SLOTS`, `_WARM`) | nothing | [D159], [D160] |
| **Experts on disk** (`LLAMA_VK_EXPERTS_DISK`) | `ggml_backend_vk_disk_buffer_type_for_device`, `vk_disk.inc` (817 lines), pinned ring `GGML_VK_EXPERTS_DISK_RING`, partial reads `_PARTIAL`, `expert_disk_request` shader, padded `.vkpad` sidecar | nothing | [D159], [D160] |
| **Memory plans that use those tiers** | `serve.ps1` / `serve.sh` emit `LLAMA_VK_*`; GUI 2.0 knows `Vulkan_Host_Direct` | a ROCm device gets a VRAM-only plan | |
| **Keepalive window 50 -> 2000 ms** | measured and raised on Vulkan | `GGML_HIP_KEEPALIVE_WINDOW_MS` exists, default 50, never measured | [D169] §10 |
| **D170 precision defaults** | deterministic `TOPK_MOE`, f32 marks | HIP compiles the casts and ignores the `op_params` mark | [D170] |
| **Quality gate** | D171 table | the last ROCm gate is D163 | [D163] |

The prompt cache itself (`--cache-ram`, `--cache-disk`, the LCP lookup, the disk
spill thread) is server-side and backend-agnostic: it needs a ROCm verification
run, not a port.

## 2. What HIP makes easier than Vulkan

The Vulkan tiers carry machinery HIP does not need:

- **No padded layout.** Vulkan repads Q3_K/Q6_K blocks into a device layout
  (D153), which is why the disk tier needs a `<model>.vkpad` sidecar copy of
  every tensor. HIP pads only the trailing part of a row, and only when
  `ne[0] % 512 != 0`; Qwen4's expert tensors are 2048 and 512 wide, so their
  bytes on disk are exactly the bytes the kernel wants. A HIP disk tier can read
  from the GGUF itself - no sidecar, no first-start write of ~10 GB.
- **Host memory is dereferenceable without an import.** Vulkan has to import the
  host allocation into the device (`VK_EXT_external_memory_host`) and keeps a
  per-device buffer type because an import belongs to one device. `hipHostMalloc`
  with `hipHostMallocMapped | hipHostMallocPortable` gives one allocation that
  every device can read, and kernels take raw pointers, so the same memory can
  serve both cards. The per-device buffer type is still the right shape (the
  scheduler must see the GPU as the tensor's device), but there is no import
  that can fail at 14.4 GB the way D160 saw on Vulkan.

## 3. Phases

Each phase closes with a measurement in the same session as its control, both
cards, answers checked, and a line in section 6.

- **P1. Host-direct buffer type on HIP.** `ggml_backend_cuda_host_direct_buffer_type_for_device(dev)`:
  pinned, mapped, portable host memory whose buffer type reports the GPU as its
  device; `set_tensor`/`get_tensor` are plain memcpy. Closes with
  `test-backend-ops` unchanged on `ROCm0` and a `ROCm0_Host_Direct` line in the
  memory log of a server that allocates one.
- **P2. KV in RAM.** Generalise the `GGML_USE_VULKAN` block of
  `src/llama-kv-cache.cpp`: accept ROCm devices, add backend-neutral
  `LLAMA_KV_HOST_*` names and keep `LLAMA_VK_KV_HOST_*` as aliases. Closes with
  one 98K plan that puts N attention layers in RAM against the all-VRAM plan,
  answers correct in both.
- **P3. Experts in RAM.** Loader hook plus whatever `MUL_MAT_ID` needs. Step 1 is
  the naive version - the expert kernels read straight from mapped host memory -
  measured on prefill and decode; step 2, only if step 1 is too slow on decode,
  is a VRAM expert cache (the HIP twin of `expert_cache_step.comp` plus the id
  rewrite). Closes against D160's Vulkan numbers for the same plan.
- **P4. Experts on disk.** A disk buffer type for HIP, a pinned read ring and
  on-demand reads at dispatch, without the `.vkpad` sidecar (section 2). Closes
  with a Q6 plan whose expert layers live on disk, answers correct, decode
  measured against D160's Vulkan Q6 numbers.
- **P5. The 12-12...12-15 backlog** (DEFERRED section 2): the keepalive window,
  the verify cost of wide batches, the D170 precision defaults, and a ROCm
  quality gate on the D163 KLD set.
- **P6. Plans and GUI.** `serve.ps1` / `serve.sh` emit the ROCm tier
  environment, GUI 2.0 learns the ROCm host-direct buffer, and the README gets
  its ROCm column back.
- **P7. Prompt cache on ROCm.** Verification only: the D160 cold-turn harness
  (`build_logs/d160-prefix-cache/cold_turns.py`) on a ROCm build, RAM and disk
  tiers, three sessions, answers checked.

- **P2b. VRAM staging for the host tiers.** One mechanism, shared by P2, P3 and
  P4: when a dispatch reads host-resident rows with more than a few tokens,
  copy them into a VRAM scratch first and run the kernel there. Section 3a shows
  why it is not optional - without it, prompt reading runs at link speed.

Order: P1 -> P2 -> P7 -> P5 -> P2b -> P3 -> P4 -> P6. P1 and P2 unlock
long-context plans on ROCm for little code; P7 and P5 are checks that may need
none; P2b is the mechanism the heavy ports share, and P3/P4 are what the user's
"weights in RAM and on disk" means.

## 3a. P1 and P2 done: KV in RAM works on HIP, and prefill pays for it

**P1, the buffer type** (`ggml/src/ggml-cuda/runtime/runtime_buffers.inc`):
`ROCm<N>_Host_Direct` allocates `hipHostMalloc` memory with
`hipHostMallocMapped | hipHostMallocPortable`, checks once with
`hipHostGetDevicePointer` that the device sees it at its host address (a tensor
carries one pointer, so an address that differs would hand a kernel a wild
pointer), and wraps it in a CPU buffer whose `buft->device` is the GPU. 128-byte
alignment and the trailing quantized-row padding match the device buffer type,
so a tensor is laid out the same wherever it lives. The scheduler needed one
line: `ggml_backend_cuda_device_supports_buft` now accepts the type when it
names that device.

**P2, the placement** (`src/llama-kv-cache.cpp`): the tier is no longer
Vulkan-only. Every `LLAMA_VK_KV_HOST_*` name gained a backend-neutral
`LLAMA_KV_HOST_*` alias (the old names still win when both are set, because the
measured plans emit them), and the per-layer hook picks the host-direct type of
whichever backend owns the layer. On HIP the tier is always direct: this
backend's plain pinned buffer type belongs to the CPU, so using it would move
attention off the GPU instead of moving only its KV. The two automatic rules
(the qwen35 130K lanes) stay Vulkan-only - they were measured there.

Measured, Qwen4 Q4, L1, two cards, `-NoNgram`, answers 2/2 in every run, three
adjacent runs in one session:

| KV layers in RAM | prompt t/s | decode t/s | KV moved |
| ---: | ---: | ---: | --- |
| 0 (baseline) | 4542.2 | 84.37 | - |
| 2 | 1307.3 | 82.92 | 192 MiB on `ROCm1` |
| 8 | 403.4 | 74.28 | 288 MiB `ROCm0` + 480 MiB `ROCm1` |

Decode costs about **0.9% per layer** and prompt reading collapses: two layers
of ten already cut it by 71%, eight by 91%. That is the expected shape and it
names the next piece of work. Decode reads a layer's K/V once per token, so PCIe
latency hides behind the rest of the graph; prefill re-reads the whole cache for
every ubatch, so it runs at the speed of the link - and one of these cards sits
on PCIe 4.0 x4.

Vulkan does not have that cliff because its tier is not only a buffer: D158
stages blocks into a VRAM pool and caches them (`pipeline_kv_pool_cache_update`,
`_copy`, `_inval`). The same is true of the expert tiers - the Vulkan backend
stages whole tensors into VRAM for large ubatches and keeps a VRAM cache of the
routed experts for decode. So the HIP port of P3/P4 is not "allocate it in RAM";
the tiers are 90% staging and 10% allocation, and the staging has to be written
for HIP once and shared by KV, experts in RAM and experts on disk.

**P2b, added to the plan:** stage the host-resident K/V into a VRAM scratch for
large ubatches, so prefill reads RAM once per ubatch instead of once per
attention. Until P2b lands, the tier is for decode-bound long-context plans, not
for prompt-heavy ones.

## 3b. P7 done: the prompt cache needs no port, only this proof

The prompt cache (`--cache-ram`, `--cache-disk`, the LCP lookup and the disk
spill thread of D160) is server-side and never touched a backend, so the lane
owed it a run, not a port. `build_logs/d160-prefix-cache/cold_turns.py` on
`build-rocm102`, three agent sessions of ~22K interleaved through one slot,
`-dev ROCm1,ROCm0`, KV f8, ctx 65536, ub 4096. Every turn asks for a register
at a different depth, so a wrong restore of the KV, the indexer cache or the
recurrent state shows up as a wrong answer:

| arm | first turn | returning turn | answers |
| --- | ---: | ---: | ---: |
| `--cache-ram 0` | 7.32 s | 7.47 s | 9/9 |
| `--cache-ram 700 --cache-disk` | 7.50 s | **1.27 s** | 12/12 |
| the same, after a server restart | - | 1.10 / 1.41 / 1.45 s | included above |

A returning turn evaluates 451 to 481 tokens instead of 22 000: **5.9x** off the
time to first token, and the restart arm restores from the 3.3 GB the spill
thread wrote, so the disk tier survives a restart on this backend too. The
harness itself needed one fix - it prepended a `D:` toolchain path from the old
machine; the directory on `PATH` is now an argument (`--path-prepend`), which is
how the ROCm SDK gets in front.

Artifacts: `build_logs/d160-prefix-cache/r173_rocm_nocache/`,
`r173_rocm_cache/` (`turns.json`, `cmd.json`, server logs).

## 3c. P5, item 1: the D170 history dependence exists on HIP too, now fixed

D170 found that Qwen4's logits on Vulkan depended on what ran before: the MoE
router fusion was dropped whenever the allocator put the routing weights inside
the router logits of other rows, and where it put them changed per request. HIP
has the same guard (`ggml_cuda_check_fusion_memory_ranges(..., is_topk_moe)`,
which only exempts batches of up to 4 rows), so the question was open.

`build_logs/d169-ngram/repeat.py` (now with `D169_BIN` / `D169_DEV`) on
`build-rocm102`, Qwen4 Q4, two cards: one Russian prose prompt with the prompt
cache off, sent first, twice more, after a code prompt, and with the cache on.
First-token logprobs of `#` / `TCP`:

| scheduler | before | after |
| --- | --- | --- |
| default (TG limit 16) | -0.04755 / -4.07568, all 5 the same | -0.05794 / -3.81805, all 5 the same |
| TG limit 64 | -0.04376 / -4.3646, all 5 the same | the same as default |
| TG limit 1 (everything on PP) | first -0.04376 / -4.3646, later -0.04755 / -4.07568, the text splits at char 155 | the same as default |

So the default path was already stable on HIP, but the answer depended on the
scheduler limit and, with everything on the PP scheduler, on history.
`GGML_CUDA_TOPK_MOE_TRACE=1` (new) shows why: in the 43-44-row batches of that
run the fusion was dropped in 11 layers of 40 on the first request and in 6-7 on
the later ones.

Fix, the HIP twin of `GGML_VK_TOPK_MOE_STAGE`: when the ranges overlap, the
logits are copied into a pool scratch and the same fused kernel reads the copy.
The chain's only external sources are the logits and the bias (a model weight),
so the copy removes every overlap. `GGML_CUDA_TOPK_MOE_STAGE=0` restores the
drop. `test-backend-ops -o TOPK_MOE` 192/192 on `ROCm0` and `ROCm1`; afterwards
all 15 requests of the three scheduler settings give the same logprobs. Cost,
L3 adjacent pair, answers 2/2: 4264.6 / 78.80 with the staging against
4252.8 / 78.75 without - none.

Not done on HIP, on purpose: D170's f32 accumulator marks are read only by
Vulkan. HIP's MMQ accumulates in int32/f32 already and has no f16-accumulator
path to switch off; whether its q8_1 activations need the same treatment is the
KLD gate's question (P5, last item).

## 3d. P5, items 2 and 3: the keepalive window and the wide verify batches

**Keepalive window.** D169 §10 raised Vulkan's keepalive window from 50 to
2000 ms because en_math, the only prose prompt that rebuilds the PP scheduler,
decoded 25% slower in 3-5 of 20 requests when the window ran out during its
~85 ms host gap. `build_logs/d169-ngram/enm_loop.py` (now with `ENM_BIN` /
`ENM_DEV`) on `build-rocm102`, Qwen4 Q4, two cards, TG limit 64, 20 rounds; the
server log confirms the keepalive is active in both runs:

| `GGML_HIP_KEEPALIVE_WINDOW_MS` | ru_list median / min | en_math median / min | slow (<95%) |
| --- | --- | --- | ---: |
| 50 (default) | 90.1 / 89.3 | 89.8 / 89.1 | 0 of 40 |
| 2000 | 90.0 / 89.2 | 89.6 / 89.2 | 0 of 40 |

HIP does not have the effect, so the default stays at 50 ms - there is nothing
for a longer window to buy, and it keeps a spinning kernel alive for longer
after the last request.

**Wide verify batches.** The D169 v2.4 mechanism (ngram-v2 verifying long
drafts on the decode scheduler, with the parked graphs) lives in
`src/llama-context.cpp` and is backend-neutral, but had never run on ROCm. The
readme L1 lane cannot show it - the answer task drafts nothing (`acc=0/0`) - so
the measurement uses the S1 edit tasks of D165/D169
(`build_logs/d165-decode/s1_ngram.py`, now with `S1_BIN` / `S1_DEV` and a `v2`
variant), Qwen4 Q4, two cards, decode t/s:

| task | no drafts | ngram-v2 (default) | ngram-v2, TG limit 16 | accepted / drafted |
| --- | ---: | ---: | ---: | --- |
| py_hints | 87.6 | **368.0** | 334.7 | 511 / 659 |
| py_rename | 87.0 | **369.3** | 326.4 | 594 / 815 |
| c_comment | 88.2 | **388.3** | 378.3 | 524 / 660 |
| json_add | 89.0 | **240.1** | 228.6 | 254 / 409 |
| ps_param | 88.0 | **181.5** | 166.8 | 476 / 940 |
| md_fix | 87.7 | 714.3 | **725.2** | 677 / 693 |
| turn2_code | 88.3 | **141.9** | 134.6 | 291 / 501 |
| ru_edit | 88.3 | **198.5** | 160.4 | 132 / 343 |

ngram-v2 is worth 1.6x to 8.1x on ROCm, and the default (wide verify on the
decode scheduler) beats sending the wide batches to the PP scheduler in 7 of 8
tasks by 3-24% at identical acceptance. So the default is right on HIP as well.

Texts: 6 of 8 byte-identical to the no-draft run in both ngram arms, and the two
ngram arms are identical to each other in 8 of 8. `turn2_code` is the known
near-tie of D169; `ps_param` splits at char 1634, inside the prose explanation
after the script (`uniquely-named` against `uniquely named`), with the script
itself unchanged. On Vulkan the same set was 14 of 14; the difference is that
HIP verifies multi-row batches with MMQ (q8_1 activations, a different reduction
than the one-row MMVQ), which is exactly what the KLD gate (the last P5 item)
has to price.

## 3e. P5, item 4: the ROCm quality gate

The D163/D171 gate unchanged (wikitext-2 test, 3 x 16384, 24573 scored tokens;
upstream `59b716523` on Vulkan writes the base and reads it back at ub512 for the
noise floor), with the ROCm build added: `build_logs/d171-quality/ppl.ps1
-Impl rocm` and `rocm_matrix.ps1`. Everything in one session, on the build with
the R172 fusion and the router staging of section 3c; `build-rocm102` at
`-dev ROCm1,ROCm0 -ts 1,1`, ub 1024.

| Model | run | mean KLD | 99% KLD | top-1 | mean ln(PPL ratio) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 Q4 (PPL 5.8425) | upstream ub512 (noise floor) | 0.015889 | 0.171 | 94.93% | +0.075% |
| | fork Vulkan, f16 (control) | 0.018286 | 0.196 | 94.62% | +0.073% |
| | **fork ROCm, f16** | 0.019713 | 0.209 | 94.41% | -0.141% |
| | **fork ROCm, f8** | 0.020474 | 0.220 | 94.32% | +0.052% |
| Qwen3.8 Q4_K_M (PPL 5.4191) | upstream ub512 (noise floor) | 0.000671 | 0.0036 | 99.16% | +0.039% |
| | fork Vulkan, f16 (control) | 0.001228 | 0.0052 | 99.14% | +0.299% |
| | **fork ROCm, f16** | 0.001397 | 0.0050 | 99.13% | +0.289% |
| | **fork ROCm, f8** | 0.003300 | 0.0146 | 98.65% | +0.489% |

The upstream rows and the Vulkan control reproduce D171 digit for digit, so the
session is comparable with it.

- **Qwen4:** ROCm sits 0.0038 above upstream against a noise floor of 0.0159,
  0.0014 above the Vulkan fork, and its perplexity is inside the error bar
  (+-0.0016) with the opposite sign to Vulkan's. D163's ROCm f16 row was 0.0197
  too, so the R172/R173 changes moved nothing.
- **Qwen3.8:** ROCm f16 equals the Vulkan fork (0.0014 against 0.0012, top-1
  99.13% against 99.14%, perplexity +0.29% against +0.30%); f8 has the same small
  known cost as on Vulkan (D171: 0.0030 / 98.67%).

**The gate passes on ROCm.** It also prices the 2 of 8 S1 text splits of
section 3d: a backend that sits this close to upstream still flips greedy near
ties, the way upstream's own ub512 run disagrees on the top-1 of 5% of Qwen4
tokens.

## 3f. The ROCm device order in `serve.ps1`

`serve.ps1` broke ties between equal cards by the lower device number, which on
Vulkan keeps the output layer off the desktop card. ROCm numbers the same two
cards the other way round, so its plans came out as `ROCm0,ROCm1`, the opposite
of the order `AGENTS.md` and this lane use. Qwen4 Q4, L3, `-NoNgram`, same plan
(`-ts 21,21`), two adjacent pairs in both orders, answers 2/2 in every run:

| order | prompt t/s | decode t/s |
| --- | ---: | ---: |
| `ROCm0,ROCm1` (old plan) | 4189.3 / 4219.0 | 79.12 / 78.51 |
| `ROCm1,ROCm0` | **4268.7 / 4257.3** | **79.67 / 79.57** |

+1.4% prompt and +1.0% decode, with the same sign in both orders. The tie now
goes to the higher number on ROCm; the Vulkan plans are unchanged (checked with
`-PlanOnly` for Qwen4 and Qwen3.8 on both builds). `serve.sh` gets the same rule
in P6.

## 3g. P2b done: VRAM staging for large batches

`ggml_cuda_host_stage_begin/_end` in `runtime_graph.inc`, called around every
node: when a `FLASH_ATTN_EXT`, `MUL_MAT` or `MUL_MAT_ID` reads a host-direct
tensor and its batch has at least `GGML_CUDA_HOST_STAGE_MIN_TOKENS` tokens
(default 128, `0` turns staging off), the span each such source covers
(`ggml_nbytes`, so a strided KV view keeps its strides) is copied once into a
pool scratch on the node's stream, the node runs on the copy and the source
pointers are put back. A staged node runs alone - no fusion picks it up - so no
fused kernel can read the host copy behind its back. Below the threshold
(decode, MTP and ngram-v2 verify of up to 65 rows) the kernels keep reading RAM
directly, where one pass is all they make. The same mechanism serves the expert
tiers of P3/P4, since `MUL_MAT_ID` is in the list.

Qwen4 Q4, two cards (`ROCm1,ROCm0`), `-NoNgram`, answers 2/2 in every run:

| KV layers in RAM | L1 prompt | L1 decode | L3 prompt | L3 decode |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4440.3 | 84.47 | 4255.1 | 79.48 |
| 2, before P2b (3a) | 1307.3 | 82.92 | | |
| 2 | 4515.2 | 80.46 | | |
| 8, before P2b (3a) | 403.4 | 74.28 | | |
| 8 | **4463.7** | 72.67 | **4123.5** | 69.17 |

Prompt reading is back: eight of ten KV layers in RAM now cost nothing at 8K and
3.1% at 64K, against -91% before. Decode still pays about 1.7% per layer at both
lengths, which is the direct read over PCIe (one card is on x4). Vulkan avoids
most of that with the D158 VRAM block cache for decode; the HIP twin of that
cache is P2c, and it only matters for plans that actually put KV in RAM (long
contexts, Q6, one card).

## 3h. P3 step 1: experts in RAM on ROCm, and the gather that reaches link speed

**Placement** (`src/llama-model-loader.cpp`): expert tensors (`*_exps`)
matching `LLAMA_EXPERTS_HOST` - or the old `LLAMA_VK_EXPERTS_HOST`, which wins
when both are set - go into the host-direct buffer of their ROCm device. No
repadding (HIP reads the GGUF layout), no sidecar. The regex helpers left the
`GGML_USE_VULKAN` block so both backends share them, with neutral
`LLAMA_EXPERTS_HOST` / `LLAMA_EXPERTS_DISK` aliases.

**Prompt** needs nothing new: `MUL_MAT_ID` is in the P2b staging list, so a
large ubatch copies the whole expert tensor into VRAM once.

**Decode** got a dedicated path. Read straight from RAM, MMVQ's small scattered
PCIe reads reached about 3.6 GB/s. `ggml_cuda_expert_gather_kernel`
(`runtime_graph.inc`) now copies only the routed experts - slot `t*n_used+k`
takes expert `ids[t,k]` - with 16-byte streaming loads into a compact pool
tensor, writes the remapped ids (the slot numbers), and the unchanged MMVQ runs
from VRAM. It applies while the slots are fewer than half of the experts (with
8 of 256 routed, up to 15 tokens); above that, reading in place is no worse.
`GGML_CUDA_EXPERT_GATHER=0` turns it off.

Qwen4 Q4, two cards (`ROCm1,ROCm0`), `-NoNgram`, L1, answers 2/2 in every run;
the all-VRAM reference of the same session is 4440.3 / 84.47:

| experts in RAM | card (link) | ubatch | prompt | decode |
| --- | --- | ---: | ---: | ---: |
| layers 30-39, 5424 MiB, read in place | `ROCm0` (x4) | 1024 | 1096.5 | 19.56 |
| layers 30-39, gather | `ROCm0` (x4) | 1024 | 1097.8 | 26.08 |
| layers 0-9, 4512 MiB, gather | `ROCm1` (x8) | 1024 | 1785.8 | 44.38 |
| layers 0-9, gather | `ROCm1` (x8) | 4096 | **2673.4** | 44.42 |

- The gather is worth +33% decode on the x4 card. Per token it adds 26.5 ms on
  the x4 card for ~140 MB (5.3 GB/s) and 10.7 ms on the x8 card for ~117 MB
  (11 GB/s): both are at their link's speed, so this path cannot get faster -
  only fewer bytes can, which is what the Vulkan VRAM expert cache (D159) does
  by keeping the experts that were routed recently. That cache is P3 step 2.
- This also identifies the cards: `ROCm0` is the PCIe 4.0 x4 one, so an expert
  plan should put its RAM layers on `ROCm1`.
- Prompt reading follows the D160 recipe: ubatch 4096 copies each expert tensor
  a quarter as often, +50%.

## 3i. P3 step 2: the VRAM expert cache (the D159 twin)

**Mechanism** (`runtime_graph.inc`, registry in `runtime_buffers.inc`): each
host-resident expert tensor gets, on first small-batch use, a VRAM cache of
`GGML_CUDA_EXPERT_CACHE_SLOTS` experts (default 128, `<= 0` turns it off) plus
an int32 metadata block (`map[n_exp]`, `owner/ref/use[slots]`, a header and
the miss lists). Per `MUL_MAT_ID` two kernels run:

- `ggml_cuda_expert_cache_step_kernel` (one thread, CLOCK like D159): a hit
  sets the reference bit; a miss takes the first slot that is neither used by
  this call nor recently referenced, evicts its owner and records
  `(expert, slot)`; the remapped ids are the slot numbers.
- `ggml_cuda_expert_cache_fill_kernel` copies only the misses from RAM with
  16-byte loads; blocks past the miss count return at once.

The node then runs the unchanged MMVQ on the cache tensor (`ne[2] = slots`).
All state lives in device memory, so the path replays inside HIP graphs; no
host sync, no readback. The cache is not allocated while a stream is being
captured (that token takes the gather of section 3h). It is freed together
with the host-direct buffer it shadows. When the cache does not apply (more than
128 routed ids, ids not contiguous, misaligned tensor), the gather stays the
fallback.

Qwen4 Q4, two cards (`ROCm1,ROCm0`), `-NoNgram`, L1, answers 2/2 in every run;
gather numbers from section 3h:

| experts in RAM | card (link) | cache | VRAM for cache | decode |
| --- | --- | --- | ---: | ---: |
| layers 0-9 | `ROCm1` (x8) | off (`SLOTS=0`, = gather) | 0 | 44.40 |
| layers 0-9 | `ROCm1` (x8) | 64 slots | 1120 MiB | 74.08 |
| layers 0-9 | `ROCm1` (x8) | 128 slots (default) | 2240 MiB | **78.85** |
| layers 30-39 | `ROCm0` (x4) | off (gather, 3h) | 0 | 26.08 |
| layers 30-39 | `ROCm0` (x4) | 128 slots (default) | 2712 MiB | **72.53** |

- +78% decode on the x8 card and 2.8x on the x4 card; with the cache, decode is
  93% (x8) and 86% (x4) of the all-VRAM 84.47.
- Prompt reading is unchanged (1787.7 / 1783.3 / 1096.7): large batches still
  use the P2b staging.
- Bit-exact: the three response hashes (`bench-l1`, `early-record`,
  `middle-record`) are identical with the cache and with `SLOTS=0`. The cache
  changes where MMVQ reads the weights, not the math.
- Cost: the default keeps half of each tensor's experts in VRAM, so it gives
  back half of the VRAM the tier frees. 64 slots keep 94% of the gain for half
  the VRAM; the plan (P6) has to budget `slots/n_exp` of the RAM expert bytes on
  the card.

## 3j. P4: experts on disk, read from the GGUF itself

**Buffer** (`runtime_buffers.inc`): `ROCm<N>_Disk` holds no memory. Its tensors get addresses in a
non-canonical range unique per buffer (a dereference faults at once), and the loader registers file and offset
instead of loading (`ggml_backend_cuda_disk_tensor_set_source`). The file is the model shard itself: HIP reads
the GGUF block layout, so there is no `.vkpad` sidecar and no first-start write. The loader takes a tensor
only when its quantized rows need no trailing padding (`ne[0] % 512 == 0`, true for every Qwen4 expert
tensor); `LLAMA_EXPERTS_DISK` (or `LLAMA_VK_EXPERTS_DISK`) selects the tensors, after the RAM regex.

**Reads** (`runtime_graph.inc`) are host functions on the stream (`cudaLaunchHostFunc`), so they are
ordered with the kernels and replay inside HIP graphs:

- Decode: the cache step of section 3i runs on the GPU, a 528-byte copy brings its header and miss list to
  pinned memory, a host function reads only the missed experts from the file into the device's staging
  buffer (in miss order), and the fill kernel copies them into their slots.
- Large batches: a host function reads the whole tensor into the staging buffer, then an async copy moves it
  into the P2b scratch.
- A node reading a disk tensor is always staged, whatever `GGML_CUDA_HOST_STAGE_MIN_TOKENS` says; a node
  that would reach one unstaged aborts with its name instead of faulting the GPU.

One staging buffer per device (the largest disk tensor, 176 MiB Q4 / 210 MiB Q6), pinned and **fine-grained**.
The first version used the default coarse-grained allocation, and one run in four gave a near-tie flip on the
long answer (still correct and coherent). A 5 ms delay injected into every read did not change the output, so
the ordering held. The cause was the GPU's L2 keeping lines of the previous layer's experts, because the fill
kernels read the same staging bytes for every layer. Vulkan's disk tier uses device-uncached memory for the
same reason. With `hipHostMallocCoherent`, four runs in a row were identical to the RAM tier, at the same speed.

Qwen4 Q4, two cards, L1, ten expert layers (0-9) on `ROCm1` (x8); answers 2/2 in every run:

| experts 0-9 | prompt | decode | response hashes |
| --- | ---: | ---: | --- |
| RAM + cache (3i) | 1787.7 | 78.85 | reference |
| disk + cache | 815.2 / 815.1 / 815.2 / 807.3 | 60.68 / 60.87 / 60.75 / 60.83 | 3/3 identical, 4 runs |

The D160 single-card plans (`build_logs/r173-rocm/single_gpu.ps1`, one card x4, KV f8 with 10 layers in
RAM, 98K, `-b 4096 -ub 4096`, 64 slots; Vulkan numbers from D160 on `Vulkan2`, the x4 card too). Answers
4/4 (2 records x L1/L3) in both ROCm runs:

| model | experts VRAM / RAM / disk | ROCm L1 pp / tg | ROCm L3 pp / tg | Vulkan (D160) L1 / L3 |
| --- | --- | ---: | ---: | ---: |
| Q4 | 12 / 28 / 0 | 1166.3 / 41.16 | 1140.3 / 40.26 | 2696 / 62.9, 2501 / 57.7 |
| Q6 | 6 / 19 / 15 | 659.6 / 22.93 | 657.2 / 23.31 | 1714 / 41.9, 1695 / 41.0 |

- The mechanisms exist and are exact: Q6 with 15 expert layers on disk loads (9450 MiB `ROCm0_Disk`,
  11970 MiB `ROCm0_Host_Direct`, 6222 MiB on the card) and answers like the all-VRAM runs.
- **Speed is not at parity, and the gap is not the disk's.** The Q4 plan has no disk at all, and it already
  runs at 43% / 65% of Vulkan. On the two-card plan of section 3i the gap is small, because there the copies
  are a small part of each ubatch. Here they are most of it. Two Vulkan mechanisms are missing on HIP:
  1. Prefill copies are synchronous: P2b copies a tensor, then the node runs. Vulkan copies the next tensors
     into a VRAM ring on the transfer queue while the current layer computes, and for disk tensors it reads
     only the experts the decode cache does not hold. The Q6 numbers fit the serial sum: about 4 s of
     PCIe copy, 1.35 s of file reads and about 1 s of compute per 4096-token ubatch, against Vulkan's overlap.
  2. Decode starts cold: Vulkan warms the expert cache from the prefill copies (`GGML_VK_EXPERT_CACHE_WARM`),
     so the 128 decoded tokens of a level start with the prompt's hot experts cached. HIP starts from the
     previous request's state.

## 3k. Single-card speed: same-session Vulkan, the prefetch ring, and what the decode gap is

**The D160 rows are not the reference.** The device list has changed since D160 (only `Vulkan0` and `Vulkan1`
exist now; D160 ran on `Vulkan2`), and D159 timed `Vulkan2` misses at ~14.6 GB/s, which is the x8 card's
speed. So the plans were rerun on Vulkan, on the same card as ROCm (`Vulkan1` = `ROCm0`, the x4 card, by its
adapter LUID in the memory log), in the same session. The Vulkan build predates the neutral names, so it
gets `LLAMA_VK_*`.

**Link speed, measured** (`build_logs/r173-rocm/h2d_probe.cpp`, 256 MiB, best of 5):

| card | `hipMemcpyAsync` H2D | kernel reading mapped host memory | 0.5 MiB chunks (cache-fill grid) |
| --- | ---: | ---: | ---: |
| `ROCm0` (x4) | 7.22 GB/s | 6.73 (non-coherent 7.24) | 6.64 |
| `ROCm1` (x8) | 14.31 GB/s | 13.45 (non-coherent 14.46) | 13.30 |

The allocation flags do not change the copy speed. Default and coherent memory read at the same speed on
Windows, so the default is already fine-grained. That means the "coherent staging" change of section 3j
changed nothing. The 5.3 / 11 GB/s of section 3h were end-to-end per-token figures, not the link.

**What was added:**

1. **Prefetch ring** (`GGML_CUDA_EXPERT_PREFETCH`, default on). A large-batch expert node whose tensor lives in
   RAM or on disk takes its copy from a two-slot VRAM ring. When a node starts, the next such node of the
   graph is found and its copy is queued on a second stream into the other slot, after an event that says the
   slot's previous user has run. Disk reads (host functions) move to that stream as well. The ring is two
   copies of the largest tensor (2 x 176 MiB Q4, 2 x 210 MiB Q6). It replaces the per-node pool scratch for
   these nodes, and graph capture keeps the synchronous path.
2. **Prefill warm-up of the decode cache** (`GGML_CUDA_EXPERT_CACHE_WARM`, default on, the D159
   `GGML_VK_EXPERT_CACHE_FILL` twin). After the copy, one block counts the experts routed by the ubatch.
   The S most frequent (ties: lower id) take slots 0..S-1, copied VRAM to VRAM.
3. **CLOCK step in LDS.** The block stages map/owner/ref/use and the ids in LDS, so thread 0 walks shared
   memory instead of making dependent global loads.
4. **Parallel whole-tensor reads** (`GGML_CUDA_DISK_THREADS`, default 4), and a full fence after every read.
   The file-cache copy may use non-temporal stores.
5. Diagnostics: `GGML_CUDA_EXPERT_CACHE_STATS=N` (misses per call, needs `GGML_HIP_DISABLE_GRAPHS=1`) and
   `GGML_CUDA_DISK_VERIFY=1`. The second copies every filled disk-cache slot back to pinned memory and
   compares it with the file.

Results: single card x4, KV f8 with 10 layers in RAM, 98K, `-b 4096 -ub 4096`, 64 slots. Answers 4/4 in
every run. Each cell is L1 pp / tg, then L3 pp / tg:

| plan (experts VRAM / RAM / disk) | ROCm, prefetch off | ROCm, all of the above | Vulkan, same card and session |
| --- | --- | --- | --- |
| Q4 12 / 28 / 0 | 1256.1 / 40.30, 1137.5 / 40.33 | **1626.6 / 40.32, 1452.1 / 40.34** | 1670.0 / 56.01, 1539.5 / 52.93 |
| Q6 6 / 19 / 15 | 659.6 / 22.93, 657.2 / 23.31 (3j) | **840.6 / 21.65, 801.2 / 22.83**; 841.6 / 22.26, 801.6 / 23.13 | 1069.3 / 31.55, 1094.0 / 32.34 |

- **Prefill:** +30% / +28% (Q4) and +27% / +22% (Q6) from the ring. Q4 reaches 97% / 94% of Vulkan.
  Q6 reaches 79% / 73%; for its disk layers Vulkan reads only the experts the decode cache does not hold
  (D159 partial reads), which HIP does not do yet.
- **Decode** did not move with the warm-up (40.09 against 40.30) or with the LDS step (40.25). The stats
  show why: after the first window, 0.7-1.9 misses per call (8.8-24% of the routed ids), about
  62 MB per token through a 7 GB/s link. That is ~9 ms of the 24.8 ms token. The rest is the HIP
  decode floor of R172, which is 21% on the all-VRAM two-card plan and is paid here on all 40 layers of one card.
- Bit-exact: the Q4 response hashes (both bench texts and all four records) are identical with the ring on
  and off, and across the warm-up and LDS builds (6 runs).

**Open: rare near-tie flips with disk layers.** In 13 disk runs, two long answers flipped on a near-tie early
in decode: the first Q4 two-card run (section 3j) and one Q6 run. Each was still correct and coherent. All
other disk runs matched the RAM tier byte for byte. Facts so far:

- `build_logs/r173-rocm/hostfn_probe.cpp` finds no ordering fault in HIP. It tried copy, then a host
  function overwriting the source; D2H, then a host function reading; a host function writing, then H2D;
  and a host function writing memory that a kernel then reads. It ran in streams and in captured graphs,
  on both cards, 800 iterations each: 0 faults.
- `GGML_CUDA_DISK_VERIFY=1` compared 80,071 cache fills (decode misses and prefill warm-ups) with the
  file, without the fence: 0 differences.
- The all-VRAM base is deterministic (6 of 6 identical), and so are the RAM-tier runs (8 of 8). The
  all-VRAM text differs from the tier text (`1e1829de` against `8524ae57`), because staged nodes run
  unfused. That is a different kernel path, not run-to-run noise.

The cause is not found. The data reaching the kernels was verified exact in the run that was checked; the
next step is the verify mode on the Q6 plan and more repetitions, to tell a disk-path race from a rare
timing-dependent path elsewhere.

## 3l. P2c: the VRAM cache of host KV blocks (2026-12-18)

The HIP twin of D158 item 6, in `fattn-qsa-sparse.cu`: after the compaction of a one-token sparse FA call,
`kvpc_update` maps the selected 4-cell blocks to cache slots (CLOCK), `kvpc_copy` brings the misses in, and the
attention kernels read K, V and the mask through the rewritten list, in the same order, so the result is
bit-identical. `SET_ROWS` into host KV drops the blocks it writes (`runtime_compute.inc`, and the ROPE+SET_ROWS
fusion in `runtime_graph.inc`); host writes into a host-direct buffer and graphs that write host memory with
anything else reset the caches; a freed host-direct buffer frees them; graphs captured before a cache existed are
captured again (`kvpc_epoch`). On by default, `GGML_CUDA_KV_POOL_CACHE=0` reads in place,
`GGML_CUDA_KV_POOL_CACHE_SLOTS` (2048). 8.3 MiB per attention layer of the card.

One card (ROCm0, x4), Qwen4 Q4, 98K, KV of 10 layers and the experts of 28 layers in RAM, prefill / decode t/s:

| plan | L1 | L3 | prompts after the first decode |
| --- | --- | --- | --- |
| 64 slots, P2c off | 1621.7 / 42.20 | 1460.7 / 44.00 | 1639-1650 |
| 64 slots, P2c on | 1630.5 / 47.89 | 653.6 / 49.69 | **448-662** |
| 62 slots, P2c on | 1629.6 / 47.07 | 652.7 / 48.39 | **656-733** |
| **60 slots, P2c on** | **1627.5 / 46.08** | **1463.2 / 47.83** | 1643-1654 |
| 58 slots, P2c on | 1624.1 / 45.23 | not run | 1652 |
| 56 slots, P2c on | 1629.8 / 44.37 | 1465.1 / 45.63 | 1643-1652 |
| Vulkan1, 64 slots, D158 cache | 1676.2 / 56.34 | 1557.4 / 52.99 | 1558-1693 |

The 60-slot plan against 64 slots without P2c: decode +9.2% (L1) and +8.7% (L3), prefill unchanged. Against
Vulkan on the same card and session it is still -2.9% / -6.0% prefill and -18.2% / -9.7% decode (Vulkan hashes
`14fde5b0`, `e07ff077` for the bench texts, the records match).

Same binary, `GPU_RESOURCE_CACHE_SIZE=0`, adjacent: on 1601.5 / 47.34 and 1459.7 / 49.31, off 1595.1 / 41.78 and
1456.0 / 43.74 (decode +13.3% / +12.7%). The response hashes are the same with P2c on and off in every run
(`555f8c1b`, `7b37b6ab`, `e8f95fda`, `745da65c`), answers 4/4.

**Why 64 and 62 slots break the prompts.** HIP's PAL runtime keeps every freed allocation below
`max(VRAM/8, 64 MiB)` (about 2 GiB here) committed in its resource cache (`GPU_RESOURCE_CACHE_SIZE`,
`rocclr/device/pal/palresource.cpp`, `palsettings.cpp`). So the prompt buffers that `LLAMA_TG_DROP_PP_SCHED`
frees before decode stay committed. On a nearly full card, a new allocation during decode then leaves a later
prompt working from shared memory (2.2x slower), and freeing the block caches before the prompt does not help,
because they go into the same resource cache. `GPU_RESOURCE_CACHE_SIZE=0` fixes the single card (later prompts
1466) but was rejected: on the two-card lane it costs 5% prompt and 2% decode (L1 4882 / 105.1 and 4854 / 103.6
against 5091 / 106.2 and 5125 / 106.7, same hashes). The cache is therefore kept for the life of its KV buffer, as
on Vulkan, and the memory plan has to leave room for it: on this plan 60 slots work and 62 do not, a larger
margin than the cache's 83 MiB. The free VRAM reported at exit was 321 MiB for 64 slots with P2c (broken) and
521 MiB for 60 slots (works).

## 3m. ngram-v2 on ROCm against Vulkan: where the edit tasks lose (2026-12-18)

The L1/L3 bench text gives ngram almost nothing (1 of 63 drafted tokens accepted), so ngram-v2 was compared on
the D169 S1 edit set (`build_logs/d169-ngram/run.py`, now with `D169_BIN` for the ROCm binary), two cards, Qwen4
Q4. Where both backends write the same text, ROCm was 3-10% slower (ru_edit 217 against 243 t/s). The step logs
(`build_logs/r173-rocm/postverify.py`) split it:

| Step | ROCm | Vulkan |
| --- | ---: | ---: |
| decode, no draft (median) | 9.13 ms | 9.11 ms |
| verify, 32 rows | 47.9 ms | 43.8 ms |
| verify, 64 rows | 69.1 ms | 73.5 ms |
| first decode after a verify (mean) | 17.5 ms (+8.4) | 13.1 ms (+4.0) |

Three findings, in order:

1. **K19 missed the ngram layout** (R172 section 4ad, K19b, committed): with ngram on, every GDN layer ran its
   conv window as three launches. Fixed, bit-exact, ngram decode +1.6%.
2. **Capturing the verify graphs is slower.** They run uncaptured because `MUL_MAT_ID` with more rows than the
   MMVQ limit is marked as needing a sync. The MMQ path it takes keeps the expert ids on the device, so capture
   would be safe; it was tried and rejected: verify +10 ms (w32 58 against 48 ms, w64 80 against 69), edit tasks
   294.8 against 322.6 t/s, same texts. Large captured graphs replay no faster than direct launches on Windows HIP
   (as in R172).
3. **Four graphs in three slots.** ngram-v2 verifies 64 rows, and 32 after a re-anchor (v2.3, `RE_LEN` 31, sized
   for three graphs next to MTP). Without MTP, the default, four TG graphs rotate (w64, w32, decode, decode after
   a partial accept), but the target parked only two. The LRU rebuilt a graph after most drafts; on ROCm the
   rebuilt graph also goes through warm-up and capture again (`build_logs/r173-rocm/gseq.py` on a
   `GGML_TRACE_CUDA_GRAPH_STATE` log). `LLAMA_TG_GRAPH_SLOTS_TARGET` now defaults to 3 for such a target
   (`llama-context.cpp`). Slots are made on demand.

Edit set, 98K context (the lane's), same texts in every pair, OS memory counters (`build_logs/r173-rocm/slots_mem.ps1`):

| Lane | 2 slots | 3 slots | VRAM peak |
| --- | ---: | ---: | --- |
| Q4 ROCm | 321.5 | 327.6 (default build: 325.7) | unchanged |
| Q4 Vulkan | 339.2 | 345.3 | +36 MB |
| Q6 Vulkan (full card, 0 MiB free at exit) | 275.4 | **323.3** | +83 MB, shared unchanged |
| Q4 Vulkan ngram-v2 + MTP | 410.5 | 409.3 | - |

On Q6 the two-slot run lost ru_edit (58.6 against 222.1 t/s, verify mean 91 against 69 ms): a rebuilt graph
re-allocates on a card with no free VRAM. Next to MTP three graphs rotate, so nothing changes there. The L1/L3
lane is unchanged (one verify per request): ROCm 4990 / 105.48 and 4787 / 98.96, Vulkan 4754 / 97.77 and
4846 / 99.18, hashes as before, answers 4/4.

What is left of the ROCm gap on edits (Q4, 98K, three slots: ROCm 325.7-328.9 against Vulkan 345.3 t/s) is the
first decode after a verify: +6.6 ms over a plain decode on ROCm, +2.8 ms on Vulkan. With `LLAMA_UBATCH_TIMING_SYNC`
and the graph states per step (py_hints): replayed, that graph costs 9.95 ms (plain decode 8.98), run direct 15.8
and captured 17.8. It rarely gets to a replay: every 256 KV cells the KQ mask grows a tile and every TG graph is
rebuilt, and ngram commits 30-60 tokens per verify, so the graph that runs once per verify is new again after a
few verifies. It is the HIP launch cost of R172 (about 3500 direct launches), not a missing mechanism.

4. **Rejected: recapture on a D149 change.** A rebuilt graph on ROCm1 ran direct twice before its capture (its
   first run learns its D149 put, which reset the warm-up). Treating a D149 change as "capture again" instead
   made both cards go direct, capture, replay in step, but measured neutral: edits +0.4% / +0.2% (327.6 against
   328.9 and 328.4), L3 decode 102.68 / 102.44 against 103.17 / 102.93, same hashes. Not kept.

(The coarser KV padding for the TG graphs that this paragraph suggested was measured on 2026-12-20 and rejected:
the step after a verify costs the same with a pad of 1024, so the rebuild every 256 cells is not its cause. Section
3q.)

**The two-card lanes in one session** (evening of 2026-12-18; the machine ran ~6% slower than in the morning on
both backends, so only same-session pairs count):

| Lane | ROCm | Vulkan |
| --- | ---: | ---: |
| L3 plain | 4757 / 101.49 | 4635 / 98.55, 4628 / 98.36 |
| L3 ngram-v2 | 4749 / 97.91 | 4643 / 97.71 |

The morning's "L3 prompt 2% behind" was this drift: ROCm is ahead on prompt (+2.3..2.7%) and decode. With ngram
the L3 decode of ROCm drops more than Vulkan's only because of the text. The step log (`LLAMA_SPEC_STEP_LOG`)
shows one 63-token draft in the ROCm answer (`563b48df`, 1 token accepted: 80.6 + 19.5 ms) and none in the Vulkan
answer (`53427b32`). A plain step is faster on ROCm (median 9.78 against 10.02 ms).

5. **Rejected: the ngram verify warm-up on ROCm.** Vulkan warms the 64-row verify at start (D169 v2.2, a 1.2 s
   first-use cost on Qwen3.8). On ROCm the warm-up took 0.91 s of start-up, and the first verify of a session
   (`run.py`, py_hints) was 81.6 ms with it against 93.9 ms without, so it would cost start-up for 12 ms. Not kept.
   The ROCm D149 fix (R172 §4ab) was also re-checked against the drift: L3 4823 without it, 4761 with it, one
   pair, inside the run-to-run spread of this session; it stays.

## 3n. P6: the one-card `serve.ps1` plan on ROCm (2026-12-18)

Running the plan that `serve.ps1 -Model q4 -Devices ROCm0` prints (`build_logs/d165-decode/readme_run.ps1
-PlanBin/-RunBin build-rocm102/...`) found two faults:

1. **The 60 slots of section 3l never reached ROCm.** The expert cache read only `GGML_CUDA_EXPERT_CACHE_SLOTS`
   (default 128), and the plans write `GGML_VK_EXPERT_CACHE_SLOTS`. `ggml_cuda_expert_cache_slots`
   (`runtime_graph.inc`) now falls back to the Vulkan name, takes a bare number as the default and `ROCm<N>=S`
   per device, and ignores other backends' entries. The plan sets 60 on a ROCm card and 64 on Vulkan (`serve.ps1`,
   and `serve.sh` the same way); the log shows "60 of 256 experts".
2. **The second request aborted** (`runtime_backend.inc:37`, "unsupported buffer type") in `prompt_save`: the
   plan's `--cache-ram 2048` reads the sequence state through the backend's async get, and the KV of the layers in
   RAM lives in `ROCm0_Host_Direct`. The four async set/get calls now wait for the stream and copy through the
   buffer's own interface when the buffer is host memory (host-direct or pinned host); the host-direct `set_tensor`
   already drops the P2c blocks of the range it writes. Saves (78-871 MiB) and a restore (`found better prompt`,
   7913 tokens) ran, and the answer after the restore was right.

The plan on this machine: experts of 11 layers in VRAM and 29 in RAM, KV of 10 layers in RAM, 98K, ub 4096 (the
hand-picked runs of section 3l had 28 in RAM). Same card, same session, prefill / decode t/s, answers 4/4 in each:

| run | L1 | L3 | answer prompts (8K / 64K) |
| --- | --- | --- | --- |
| ROCm0, 60 slots, first run after the rebuild | 1461.3 / 48.40 | 1395.0 / 48.94 | 1610-1620 / 1451 |
| ROCm0, 60 slots, `LLAMA_UBATCH_TIMING=1` | 1600.1 / 49.31 | 1438.7 / 49.60 | 1613-1620 / 1445-1450 |
| Vulkan1, 64 slots | 1649.4 / 55.19 | 1533.3 / 51.96 | 1659-1663 / 1535 |

The slow bench prompts of the first run are a cold page cache, not ROCm (see "Two things that moved the numbers"
below). These three runs were also made before the GPU undervolt was restored; the comparison after it is further
down.

### The two-card Q6 plan, and the staging scratch

On two cards `serve.ps1 -Model q6` gives different plans per backend. Vulkan lists the physical heap (16304 MiB)
and, with `GGML_VK_FREE_OS=1`, what other processes hold, so its limit is 16304 - 350 and Q6 runs with
everything in VRAM. HIP lists the WDDM budget as the total (15419 MiB, 15268 free), and the script reads the
151 MiB difference as "other processes": the limit becomes ~15081, about 870 MiB lower on the same card, and the
plan moves the KV of all 10 attention layers and the experts of 2 layers to RAM (3298-4126 / 83-85, ngram off).

What the card actually holds (dedicated peak on the x4 card, memwatch; Vulkan's full plan peaks at 15,952 and runs
at full speed). "Stock" rows ran while the undervolt was lost (next subsection), "uv" rows after it was restored:

| Q6, two cards 21/21, ngram-v2 | state | x4 peak | prefill (warm 8K / 64K) | decode L1 / L3 |
| --- | --- | --- | --- | --- |
| ROCm, everything in VRAM (Vulkan's plan) | stock | 16,183, shared +260 | 1965-1988 / 1909-1922 | 106.0 / 100.9 |
| ROCm, the same, `LLAMA_TG_DROP_PP_SCHED=0` | stock | 16,177, both spill | 2554 / 712 | 105.5 / 102.2 |
| ROCm, KV of 10 layers in RAM | stock | 16,073 | 4234-4469 / 4077-4089 | 88.6 / 88.9 |
| ROCm, KV in RAM, staging fix below | stock | 15,940 | 4540-4651 / 4066-4076 | 88.5 / 89.1 |
| Vulkan, everything in VRAM | stock | 15,952 | 4585-4660 / 4782-4831 | 98.0 / 90.4 |
| ROCm, everything in VRAM, `-ub 512` | uv | 15,987 | 3509-3679 / 3616-3717 | 104.8 / 96.4 |
| ROCm, KV in RAM, staging fix | uv | 15,920-15,940 | 4488-4653 / 3987-4084 | 103.8-104.3 / 98.9-99.1 |
| Vulkan, everything in VRAM | uv | 15,952 | 4795-4946 / 5050-5116 | 106.9 / 99.4 |

Answers 4/4 in every run that finished (the `DROP_PP_SCHED=0` run timed out in its L3 answers). With everything in
VRAM ROCm decoded faster than Vulkan (stock: +8% / +12%), but its prompt working set does not fit: the card is
~230 MB fuller than under Vulkan for the same buffers. The ggml buffers are smaller on ROCm (self 15103 against 15257 MiB); the difference
is outside them: the legacy pool (93 MiB, 53 active), a 96 MiB block left behind in the HIP resource cache when the
re-reserve after the warm-up decode placed the buffers in another order (`GGML_TRACE_CUDA_BUFFER_ALLOC`), and the
kernel code (`ggml-hip.dll` is 75 MiB).

**The staging scratch (fixed).** With the KV in RAM, moving 480 MiB of KV per card out of VRAM saved only 110 MB
of peak, because the pool grew by 233 MiB (326 MiB allocated, 73 active): P2b staged each K/V span at its exact
size, each ubatch's span was ~3 MiB larger than the last, just past the pool's 5% look-ahead, so the pool
allocated a new scratch every ubatch and kept the old ones. `ggml_cuda_host_stage_begin` now asks the pool for the
rest of the view's parent (the layer's whole cache) so one scratch serves the whole prompt: pool 194 MiB on Q6 two
cards and on the Q4 one-card plan, x4 peak 16,053 -> 15,940, the same answers. The KV-in-RAM tier then fits and is
ROCm's best Q6 two-card plan: -6% / -20% prefill and -3% / 0% decode against Vulkan's full plan.

### Two things that moved the numbers

- **The GPU undervolt was lost and restored during this session** (between 17:12 and 17:46). Vulkan Q6 on two
  cards read 8K prompts at 4585-4660 before and 4904-4946 after, decode 98.0 -> 106.9. Only pairs measured on the
  same side of it are compared here.
- **The first prompts after a model switch read the per-layer token embedding table from disk.** It stays in the
  mmap'd second shard (11 GB on Q4, 20.7 GB on Q6), so when the page cache does not hold it the bench prompts of a
  run ran at 1261-3298 t/s and the answer prompts of the same size later in the same run at full speed. It hit
  whichever backend ran after a different model or under RAM pressure; warm prompts are compared.

### The planner on ROCm

Under `GGML_VK_FREE_OS=1` (the second listing of `serve.ps1`) the HIP backend now reports what Vulkan reports:
the adapter's dedicated VRAM as the total (DXGI, 16191 MiB) and that minus the other processes' share as free
(the PDH counter minus this process, whose HIP runtime alone holds ~190 MiB per device): `ROCm0` 16191 / 16156,
`ROCm1` 16191 / 16141, against 15419 / 15268 without it. `serve.ps1` takes that total, and takes 120 MiB more
off a ROCm card's limit for the ~230 MB ROCm holds beyond Vulkan (less the 113 MiB its total reads below
Vulkan's heap). Q4 on two cards stays in VRAM; Q6 gets KV in RAM with ngram-v2 instead of KV and 2 expert layers
in RAM without it. That plan, as `serve.ps1` prints it (`ROCm0,ROCm1` 21/21): answers 4/4, x4 peak 15,940,
warm prompts 4521-4618 / 4058-4073, decode 99.95 / 96.63 (the previous ROCm plan: 3298-4126 / 3679-3935 and
85.5 / 83.5, measured before the undervolt came back). `serve.sh` keeps its Linux rule (free minus 350): the
overhead was measured on Windows only.

**A tier between them: the first card's KV in RAM.** Only the first card overflows under Vulkan's plan, so its
5 attention layers' KV can go to RAM alone (`LLAMA_VK_KV_HOST_LAYERS=5`, `LLAMA_VK_KV_HOST_POSITION=first`) while
the other card keeps everything. Q6, 21/21, ngram-v2, after the restore, answers 4/4 in each:

| ROCm plan | x4 / x8 peak | warm prompts 8K / 64K | decode L1 / L3 |
| --- | --- | --- | --- |
| all KV in RAM (`serve.ps1` before this tier) | 15,940 / 15,114 | 4521-4618 / 4058-4073 | 99.95 / 96.63 |
| first card's KV in RAM, `ROCm0` (x4) first | 15,939 / 15,451 | 4430-4532 / 3979-3990 | 105.23 / 100.78 |
| first card's KV in RAM, `ROCm1` (x8) first | 15,384 / 16,007 | 4456-4560 / 4172-4185 | 105.95 / 101.59 |
| the same, as `serve.ps1` now prints it | 15,384 / 16,007 | 4510-4570 / 4177-4205 | 106.35 / 102.50 |
| Vulkan, everything in VRAM | 15,952 / 15,057 | 4904-4946 / 5094-5116 | 106.88 / 99.41 |

(The x8 card's 16,007 includes 17-68 MB of a desktop.) `Find-Plan` in `serve.ps1` and `find_plan` in `serve.sh`
now try this tier after "everything in VRAM" and before "all KV in RAM"; the card order stays the planner's
(`ROCm1,ROCm0` on a tie, section 3f), which puts the host KV on the x8 link. Vulkan's plans do not change: they
fit in VRAM. `serve.sh` was checked with a stub device list (free 16400 ... 15600 MiB: full, full without ngram,
first card, all KV). Against Vulkan's full plan ROCm now decodes -0.5% / +3.1% and reads prompts -8% / -18%; what
is left in the prompt is the staging of those 5 layers' K/V (about 19 GB over the link at 64K), which Vulkan
prefetches on its transfer queue and ROCm copies in line.

**Prefetch of the host KV (`GGML_CUDA_KV_PREFETCH`, default on).** The HIP twin of D158 item 5, in
`runtime_graph.inc` (`ggml_cuda_kv_prefetch_*`): a second stream copies the next attention layer's K/V span into one
VRAM stage (96 MiB at 98K) while the layers before it compute, and every `SET_ROWS` into that span also writes its
rows into the stage after the copy. A layer whose writes were not all mirrored falls back to the in-line copy. Same
binary, switch on / off, Q6, KV of the first card's 5 layers in RAM, warm prompts 8K / 64K:

| first card | prefetch on | prefetch off | 64K |
| --- | --- | --- | --- |
| `ROCm0` (x4), no ngram | 4613-4700 / 4461-4484 | 4392-4543 / 4034-4037 | +11% |
| `ROCm1` (x8), ngram-v2 (the usual plan) | 4426-4521 / 4392-4419 | 4429-4528 / 4185-4210 | +5% |

Answers 4/4 in all four, x4 peak 15,777 against 15,814. The bench texts with the prefetch have the hashes of the
eleven earlier Q6 ROCm runs (`68efea75`, `93f7093a`). On the one-card Q4 plan (29 expert layers in RAM) it gave
1610-1615 / 1477 against 1626-1633 / 1461 with the same hashes and 200 MB more VRAM, so a device that streams experts
keeps the in-line copy. (Checking the graph for expert nodes was not enough: a 4096-token ubatch there runs a part of
the graph that has none, and the stage was allocated anyway. The expert ring of the device is checked too, and a
layer without a `SET_ROWS` in the graph is left to the in-line copy.) Against Vulkan's full Q6 plan the 64K prompt is now at about -14% (4392-4419 against
5094-5116 earlier in the session; a later Vulkan run without answers read its bench prompt at 4981).

Two observations from these runs that are not explained:

- One run with the prefetch off gave other bench texts at both levels (`1ad4ad42`, `6f4c495c`, answers 4/4); its
  repeat gave the usual hashes. One run in fifteen on this lane, on the in-line path.
- Decode was lower than earlier in the session with the switch on and off alike: 99.9 / 98.1 and 99.5 / 98.0 on the
  `ROCm1`-first plan against 106.35 / 102.50 before. Vulkan fell too, but less (104.2 / 97.8 against 106.9 / 99.4),
  and the one-card decode did not fall (49.5-50.3 against 49.5-49.7). The two runs of the final code an hour later
  were at 102.8-103.2 / 99.9-100.3.

Final code on the usual plan (`ROCm1` first, ngram-v2), two runs: warm prompts 4500-4601 / 4402-4436, answers 4/4 and
the usual hashes in both; on the one-card plan the prefetch stays off and the peak is back at 15,233 MB.

The main lane after the restore (Q4, two cards, both `serve.ps1` plans: everything in VRAM, ngram-v2; answers
4/4 each): ROCm `ROCm1,ROCm0` 21/21 L1 5162 / 111.75, L3 4975 / 104.46, warm prompts 5210-5451 / 5031-5059;
Vulkan `Vulkan1,Vulkan0` 22/20 L1 4892 / 103.49, L3 5022 / 105.62, warm prompts 5068-5107 / 5087-5117. Each side
had one rejected 63-token draft (~100 ms; ROCm in L3, Vulkan in L1), so decode is level; prompts are +3-7% at 8K
and -1% at 64K for ROCm.

One card after the restore (Q4 serve plan, staging fix, warm answer prompts; answers 4/4): ROCm0 1621-1630 / 1461
prefill, 49.45 / 49.69 decode; Vulkan1 1668-1675 / 1546, 56.32 / 52.83. ROCm is -2.5% / -5.5% in prefill and
-12% / -6% in decode; the decode gap is the per-tensor expert cache of section 3k.

## 3o. One expert-cache step per layer, with the fusions (2026-12-19)

The gate, up and down experts of a layer are routed by the same ids, but each tensor had its own cache state: three
CLOCK steps and three fills per layer and token. A host-staged node also ran alone, so these layers lost the
gate+up+GLU kernel and the down+weights+sum epilogue (R172 K16 F1). Now the caches of such tensors form a group
(`ggml_cuda_expert_group_*` in `runtime_graph.inc`, the twin of Vulkan's `expert_groups`):

- The group is linked when its caches are created and keeps one state. The first node of the layer steps it, and one
  launch copies the missed experts of all RAM tensors. Disk tensors share the miss list and are read one by one
  through the staging buffer.
- The nodes of the group read the cached experts until the end of the graph pass. The cache is a regular device
  buffer now, so to the fusion code they are nodes on VRAM weights.
- A grouped cache is never stepped for one tensor alone, because that would move the shared map without filling the
  other tensors' slots. Where a group cannot be stepped, the node takes the gather (RAM) or the whole read (disk).
- `GGML_CUDA_EXPERT_CACHE_GROUP=0` gives the old path.

**Exactness** (Q4, bench texts 8K / 64K):

| run | hashes |
| --- | --- |
| one card, grouped and fused (`serve.ps1` plan) | `58b2f131` / `5d042ede` |
| the same with experts 0-9 on disk, `GGML_CUDA_DISK_VERIFY=1` | `58b2f131` / `5d042ede`, 100,029 fills checked, 0 bad |
| two cards, all experts in VRAM, same ubatch and 10 KV layers in RAM | `58b2f131` / `5d042ede` |
| one card, `GGML_CUDA_EXPERT_CACHE_GROUP=0` | `f013554d` / `a74900e4` |
| one card, `GGML_CUDA_DISABLE_FUSION=1`, grouped and not | `4083a9b1` / `e4450b97` in both |

So the shared state serves the same weights, and the changed text comes from the fusions alone: the tier now gives the
text of the all-VRAM run, which it did not before (section 3k). These are the kernels the gate of section 3e passed, so
KLD was not run again. Answers 4/4 on the RAM and on the disk plan; peak VRAM unchanged (15,233 MB).

**Speed.** The free-running bench is misleading here: +4.8% at 8K and -4.5% at 64K, because the texts split and route
other experts. `build_logs/r173-rocm/forced_decode.py` therefore forces one text on every arm with a grammar and takes
the server's time per token. Q4, one card (`ROCm0` = `Vulkan1`, x4), `serve.ps1` plans, one session, decode t/s:

| | grouped, 60 slots | per tensor, 60 slots | Vulkan, 64 slots (its plan) | Vulkan, 60 slots |
| --- | ---: | ---: | ---: | ---: |
| 8K, two requests | 47.10 / 47.98 | 45.35 / 45.67 | 47.13 / 47.35 | 45.48 / 46.12 |
| 64K | 50.13 | 48.27 | 53.13 | 50.91 |
| median ms per token, 8K / 64K | 18.2-18.3 / 18.67 | 18.8 / 19.15 | 17.0-17.3 / 17.50 | 17.9-18.3 / 18.34 |

That is +4% for ~0.8 ms per token, less than the 2 ms estimated. Against Vulkan's plan on the same text decode is
level at 8K and -6% at 64K; the -12% of section 3n at 8K compared different texts. At equal slots ROCm is +4% at 8K
and -1.5% at 64K, so what is left is the 4 slots ROCm gives up for VRAM on Windows (`DEFERRED.md` section 2). The
grammar costs every arm some CPU time per token, so these numbers are lower than free-running ones.

With `GGML_CUDA_EXPERT_CACHE_STATS` a layer misses 0.4-2.0 of its 8 experts per token (5-23%), 22-106 MB per token
over the ~7 GB/s link. The misses are the largest part of the one-card token on either backend.

**Q6 on two cards, the same method** (`serve.ps1` plans without ngram: ROCm with the KV of the first card's 5 layers in
RAM, Vulkan all in VRAM; one server each, every level twice, the first request after the model switch reads the
embedding table from disk):

| | ROCm, 1st / 2nd | Vulkan, 1st / 2nd | 2nd against 2nd |
| --- | ---: | ---: | ---: |
| decode 8K | 85.87 / 89.75 | 81.62 / 85.86 | +4.5% |
| decode 64K | 79.97 / 82.81 | 81.33 / 85.00 | -2.6% |
| prompt 8K | 3237 / 4378 | 3120 / 4439 | -1.4% |
| prompt 64K | 3605 / 4198 | 4468 / 4576 | -8.3% |

Decode is level. The 64K prompt pays for the host KV, which ROCm needs only for its extra VRAM on Windows.

## 3p. Two crashes, a boot-dependent text, and the GPU undervolt (2026-12-19/20)

**The crashes.** On 2026-12-19 the machine rebooted twice:

- 07:32: a Qwen3.8 two-card ROCm run (GPU undervolt on) stopped with `ROCm error: unspecified launch failure` on the
  second answer request. The same 8K request had passed a minute earlier. Windows then bugchecked with `0x7E` in
  `dxgmms2.sys`.
- ~07:56: the repeat of that run finished cleanly (answers 4/4, server stopped at 07:56:19), and the harness was
  starting the Vulkan run. After the reboot Windows logged WHEA 18: a fatal machine check in a CPU core (MCA bank 5,
  `MciStat 0xbea0000000000108`, "cache hierarchy error", APIC 10). The same signature was logged on 2026-12-16 (APIC 6),
  again a few minutes after a Vulkan run ended, when the next run started.

The new code of section 3o is inert for Qwen3.8: it has no expert tensors and no host KV. A machine check in a CPU
core is hardware, and these two came at a process change, the moment AGENTS.md already names (driver drops at
discovery and teardown). The candidates are the CPU's core voltage (AMD Ryzen Master is installed), the memory at
3933 MT/s with four mixed modules, or the CPU itself, which already lost PCIe lanes 8-15.

**A text that depends on the boot.** The Qwen3.8 bench text at 64K differed between three runs of the same
binary and plan:

| boot | GPU undervolt | L3 bench text | L1 and the four answers |
| --- | --- | --- | --- |
| A (until 12-19 07:32) | on | `4c5a9bb7` | as always (`29e677c3`, `e8f95fda`, `745da65c`) |
| B (07:33-07:56) | on | `582ef3ad` | as always |
| C (from 07:57, stock) | off | `c15e5389` in a bench run, and 3 of 3 in one more server process (`build_logs/r173-rocm/repeat_check.py`, logprobs bitwise equal) | as always |

In boot C the text did not depend on the card order either (`ROCm0,ROCm1` in the bench, `ROCm1,ROCm0` in the repeat).
Qwen4's 64K text did not change between boots: `dfe3e1a4` in every run of 2026-12-18 (undervolt) and in boot C, with
another card order and split (22,20 against 21,21). No software cause was found. ggml-cuda has no float atomics, and
no kernel is chosen by timing at run time. (Corrected in section 3t: Qwen3.8's quantized prompt matmuls did take
hipBLAS, after dequantization, and that is where the results differ.)

What fits: the -90 mV GPU undervolt with raised clocks sometimes computes wrongly under the heaviest load here (the
dense 27B reading a 64K prompt, ~40 s at full power), and once faulted. This is not proven. The test is
`python -I build_logs/r173-rocm/repeat_check.py rocm 5 3` with the undervolt on: requests that differ inside one
process prove it. The two unexplained text changes of this note, the Q6 run in fifteen (section 3n) and the disk-tier
near-tie flips (section 3k), were all measured with the undervolt on and would fit the same cause. Until the test is
run, compare 64K texts of Qwen3.8 only within one boot.

**The Qwen3.8 control after sections 3n-3o, stock voltage, one session** (`readme_run.ps1 -Preset qwen38 -NoNgram`,
answers 4/4 each):

| | prompt 8K / 64K | decode 8K / 64K |
| --- | ---: | ---: |
| ROCm | 1962.5 / 1545.0 | 33.32 / 30.14 |
| Vulkan | 1780.3 / 1431.7 | 32.88 / 28.62 |

ROCm is ahead by 10% / 8% in prompt and 1% / 5% in decode. With the undervolt, ROCm ran at 2021-2042 / 1613-1631 and
35.2-35.5 / 31.9-32.2, so stock voltage costs it about 4-6%. The Qwen4 Q4 two-card run in boot C (64K, no ngram): 4621
/ 102.45.

## 3q. ngram-v2 edits at stock voltage, and the TG KV pad rejected (2026-12-20)

The Qwen4 Q4 two-card `serve.ps1` lane with ngram-v2 (answers 4/4 each, hashes as on 2026-12-18: ROCm `1146c37b` /
`563b48df`, Vulkan `53427b32` at 64K): ROCm 5276 / 106.19 and 5155 / 98.99, Vulkan 4754 / 98.58 and 4851 / 99.96.
Prompt +11% / +6%; decode is level, each side had one rejected 63-token draft (ROCm at 64K, Vulkan at 8K).

**The edit set** (D169 S1, 98K, three graph slots, `build_logs/r173-rocm/slots_mem.ps1`): ROCm 341.3 t/s, Vulkan
345.8. The total mixes texts that differ between the backends (`c_comment`, `ps_param`, `turn2_code`). On the five
tasks with the same text ROCm leads on four (`py_hints` +2.3%, `py_rename` +0.9%, `json_add` +1.0%, `md_fix` +7.5%) and
trails on `ru_edit` (-4.4%, 132 of 343 drafted tokens accepted on both). On 2026-12-18 (undervolt on) the set was
-5% for ROCm (section 3m).

**A coarser KV pad for decode-sized batches, rejected.** Section 3m blamed the extra cost of the step after a verify
on the TG graphs being rebuilt every 256 KV cells. A switch gave batches of up to 128 tokens a pad of 1024 (prompt
batches kept 256). Same session, one run each:

| | pad 256 | pad 1024 |
| --- | ---: | ---: |
| ROCm, step after a verify (mean, 39 steps) | 13.43 ms | 13.23 ms |
| ROCm, other plain steps (median) | 9.10 ms | 9.07 ms |
| Vulkan, step after a verify (mean, 45 steps) | 11.81 ms | 11.78 ms |
| tasks with unchanged text | - | ROCm +0.0..0.9%, Vulkan -0.3..+1.5% |

The step after a verify did not get cheaper, and only 39 of 90 verifies are followed by a plain step, so all of that
cost is ~1% of the set. The pad changed the texts of the two near-tie tasks (`ps_param`, `turn2_code`) on both
backends. The switch was removed; the entry left `DEFERRED.md`.

## 3r. ngram verify batches of narrow matmuls on the decode kernels (2026-12-20)

**Where `ru_edit` lost.** Both backends write the same text, so the step logs line up step for step
(`build_logs/r173-rocm/step_pair.py`, the 3q runs). Of the 32 ms ROCm lost on that task, 30.7 ms were its seven
32-row verifies (43.8 against 39.4 ms each); the two 64-row verifies were 8 ms faster each on ROCm, plain steps level.
`ru_edit` re-anchors often (v2.3), so most of its drafts are 32-row ones.

**Which nodes.** Per-node GPU time of the verify graphs (ROCm `GGML_TRACE_CUDA_NODE_TIMING_EVENTS`, Vulkan
`GGML_VK_PERF_LOGGER`, `build_logs/r173-rocm/verify_ops.py`) and the routes (`GGML_TRACE_CUDA_MUL_MAT_ROUTE`):

| Matmul (per verify, both cards) | rows x K | ROCm route | ROCm, 32 rows | Vulkan |
| --- | --- | --- | ---: | ---: |
| `hc_attn_down_inject`, `hc_ffn_down_inject` (80) | 260 x 8192 q8_0 | MMQ, 3 tiles | 10.2 ms (~130 us each) | 1.5 ms |
| `ffn_gate_inp_shexp` (40) | 1 x 2048 f32 | hipBLAS sgemm | 1.5 ms (~38 us each) | 0.2 ms |
| `ffn_gate_inp` router (40) | 256 x 2048 f32 | hipBLAS sgemm | 1.25 ms | 0.4 ms |
| `ssm_beta_alpha` (30) | 64 x 2048 q8_0 | MMQ, 1 tile | 1.3 ms | - |

MMQ runs one block per 128-row output tile and each block walks all of K, so a 260-row weight keeps 3 of the
GPU's 32 WGPs busy; on HIP the MMQ kernel has no stream-k for RDNA (it is compiled out), and at 64 rows the same
node took 77 us. Vulkan splits K for such shapes. The hipBLAS calls cost ~30-40 us each whatever their size. ROCm
wins the rest of the graph (the expert matmuls), which is why the 64-row verify was faster than Vulkan's anyway.

**The change** (`ggml_cuda_mul_mat_slices`, `runtime_compute.inc`): a dense matmul of 9..64 columns whose weight
has at most 384 rows (three MMQ row tiles) runs on the decode kernels, MMVQ for quantized weights and MMVF for
f32/f16/bf16. The columns go in groups of 8 as the channels of one call with the weight broadcast over them, so it
is one quantize and one matmul launch, as with MMQ, and every weight row gets its own block. Slicing into one call
per 8 columns first cost 16 launches per matmul; the uncaptured verify graphs pay ~4.5 us of host time per launch,
and the 64-row verify got 5-9 ms slower. `GGML_CUDA_MM_SLICE_ROWS=0` turns it off. `test-backend-ops -o MUL_MAT`
against the CPU, with the route traced: 37/37 at n = 9 (one group and a tail column) and n = 16, all types.

Edit set, Q4, two cards, 98K, three slots, one session (step medians):

| | off | rows <= 512 | rows <= 260 | Vulkan |
| --- | ---: | ---: | ---: | ---: |
| verify, 32 rows | 46.05 ms | 38.50 ms | 38.48 ms | 43.29 ms |
| verify, 64 rows | 66.06 ms | 66.49 ms | 65.35 ms | 70.86 ms |
| `ru_edit` | 232.4 t/s | 250.8 | 250.7 | 240.3 |
| `py_hints` / `py_rename` / `md_fix` | 435 / 433 / 788 | 449 / 450 / 794 | 451 / 456 / 798 | 421 / 432 / 733 |
| set | 342.3 | 363.4 | 367.3 | 345.4 |

The default of 384 rows slices the same Qwen4 matmuls as 260. `ru_edit` went from -4.4% to +4.4% against Vulkan,
the whole set from -1% to +6%. Five of the eight texts are unchanged; `ps_param` and `turn2_code` (the near-tie
tasks of section 3q) and, at 260, `json_add` (one token) changed. On the L1/L3 lane with ngram-v2 (answers 4/4,
5275 / 105.90 and 5112 / 99.13) the 8K text is unchanged (`1146c37b`); the 64K text changed (`563b48df` ->
`ae813cbc`) at its one 64-row verify: all three ROCm texts (no ngram `dfe3e1a4`, the old and the new ngram one) share
their first 333 characters and part at that step on a near-tie ("a structured log/index dump" against "a generated
log/telemetry dump", sampled at temperature 0.2). Prompt batches (>= 512 rows) do not take this path, so the KLD gate
of section 3e is not affected.

## 3s. The one-card prompt: one mask upload and one K/V copy per layer (2026-12-20)

**Where it lost.** One-card Q4 plan (experts of 11 layers in VRAM and 29 in RAM, KV of 10 layers in RAM, 98K, ub 4096,
x4 card). Per ubatch (`LLAMA_UBATCH_TIMING_SYNC`, a ring of four slots) ROCm was 55 ms behind Vulkan at position 0 and
116 ms at 57K, so part of the loss grew with the prompt. On two cards with everything in VRAM at the same ubatch the two
backends' node times agree within 2% (`build_logs/r173-rocm/prompt_ops.py`), so it was not the kernels.

1. **The pool mask was uploaded once per QSA layer, on both backends** (`src/models/qwen4exp.cpp`). Above 1024 tokens
   the attention runs in slices (D159), and each layer made its own views of the two host inputs. The scheduler
   copies every view as a separate input: ~1.2 GB per ubatch at 57K, and its limit of 30 inputs cut the graph into three
   GPU splits, each waiting for the previous one (`GGML_SCHED_SPLIT_TIMING`). All layers now share one view per slice:
   5 -> 2 splits on ROCm, 6-7 -> 4 on Vulkan.
2. **Every slice copied the layer's K/V span from RAM again, on ROCm only.** Four copies of 59 MB per layer at 57K, in
   line and behind the expert copies queued on the link; the node time line (`prefetch_timeline.py`) shows the GPU idle
   for 20-26 ms before each `FLASH_ATTN_EXT`. Vulkan has kept the first copy since D159 (`kv_stage_valid`); this is the
   HIP twin (`ggml_cuda_kv_stage_keep`). The copy is kept only while the next flash attention of the graph reads the same
   spans and no node before it writes host memory. `GGML_CUDA_KV_STAGE_REUSE=0` turns it off.
3. **The expert prefetch ring has three slots instead of two** (`GGML_CUDA_EXPERT_PREFETCH_DEPTH`, 176 MiB each on Q4),
   as on Vulkan.

Prompt t/s at 8K / 64K and the VRAM peak, same session, stock voltage:

| step | ROCm0 | peak, MB | Vulkan1 | peak, MB |
| --- | --- | ---: | --- | ---: |
| before | 1610 / 1444 | 15,233 | 1643 / 1531 | 14,583 |
| ring of 3 | 1615 / 1462 | 15,410 | - | |
| + one mask upload | 1653 / 1551 | 14,458 | 1693 / 1668 | 14,294 |
| + one K/V copy per layer (default) | **1693 / 1704** | 14,458 | 1695 / 1667 | 14,294 |
| the same with a ring of 2 | 1693 / 1655 | 14,246 | - | |
| the same with a ring of 4, of 6 | 1693 / 1705, 1693 / 1704 | 14,770, 15,396 | - | |

ROCm went from -2% / -6% to level / +2%. The texts of both backends are unchanged at every step (ROCm `58b2f131`,
`5d042ede`; Vulkan `14fde5b0`, `e07ff077`), answers 4/4 on both.

| other tiers on one card | before items 2 and 3 | after | Vulkan1 |
| --- | --- | --- | --- |
| Q6, 6 layers in VRAM and 34 in RAM (the 64 GB plan) | 1053 / 1083 | 1159 / 1179 | 1153 / 1155 |
| Q6, 6 / 19 / 15 on disk, 8K | - | 793 | - |

The Q6 texts are the same before and after and between the RAM and disk tiers (`f22af148`, `a3e8574f`), answers 4/4 and
2/2. Decode did not change: 52.2 / 47.5 on Q4 against 56.1 / 52.3 on Vulkan, with 60 slots against 64 and other texts
(level at equal slots on a forced text, section 3o).

**Two cards are not affected** (ubatch 1024: no attention slices, no expert ring). Q4 `serve.ps1` plan with ngram-v2,
the commit before this section and this one in the order A B B A: prompt 5118, 5045 against 5046, 5112 at 8K and 5038,
5001 against 5017, 4992 at 64K, decode 105.5 / 98.5 on both, the same texts. Both builds read prompts 2-4% slower than
the same plan did two hours earlier (5275 / 5112, section 3r) while Vulkan did not move (4742 / 4833 against 4754 /
4851), so ROCm prompt speeds of different hours are not comparable on this machine; the cause is not known.

**Rejected on the way.** The KV prefetch of section 3n next to the expert ring: no gain with three slots (1464 against
1462), and with four it spilled VRAM (670 t/s at 64K). Staging K/V with a kernel instead of the copy engine: 1487 against
1486. Both were measured before items 1 and 2 and removed.

## 3t. Qwen3.8 read the same prompt differently: the hipBLAS GEMM (2026-12-20)

All runs of this section have the GPU undervolt on. Stock voltage has not been tested with these tools yet.

**The symptom.** Identical requests to one server process (`build_logs/r173-rocm/repeat_check.py`, no prompt cache)
gave different logprobs from token 0 on, so the prompt was read differently. ROCm: 2 of 5 requests on two cards
(Q4_K_M, 64K), 3 of 8 on ROCm0 and 2 of 8 on ROCm1 (IQ4_XS, 31K). Vulkan: 0 of 21 on the same plans. Qwen4's texts did
not change in any lane.

**Where.** Switching off the native f8 attention, the GDN kernels, the fusions or the graph capture changed nothing:
each arm differed by its second request. `GGML_CUDA_NODE_HASH` then hashed the output of every launched node. Six of
eight requests were wrong, and in all six the first node that differed was a `MUL_MAT` with bitwise equal inputs: five
times `ffn_out`, once the input projection of the linear attention, each time in another layer and ubatch.

These matmuls went through dequantization + hipBLAS (q4_K and q5_K above 256 columns, iq types above 128).
`GGML_CUDA_CUBLAS_VERIFY=1` repeats each step on the same inputs, 69,632 calls on ROCm0:

| step repeated | calls with another result |
| --- | ---: |
| weight dequantization | 0 |
| src1 conversion | 0 |
| hipBLAS GEMM, run three times | 15 |

A wrong result touches one block of 8-128 values, usually in the low bits. With every quantized matmul on MMQ
(`GGML_CUDA_FORCE_MMQ_RUNTIME=1`) 8 of 8 requests were the same, 46,404 node hashes each.

**What this does not say.** Either the undervolt makes this kernel compute wrongly (it is the densest float load
here), or the hipBLAS kernel itself has a hazard. Only the same test at stock voltage separates the two.

**MMQ as the default: faster, rejected by the quality gate.** MMQ is also faster on ROCm 10.2 once the dequantization
is counted, unlike in G08 (ROCm 7.2). One card, ubatch 1024, node events:

| type | MMQ against dequant + hipBLAS |
| --- | ---: |
| iq4_xs, iq4_nl | -22% |
| q4_K / q5_K | -21% / -16% |
| iq3_s / iq3_xxs | +3% / -2% |
| q3_K / iq2 / q6_K / q2_K | +16% / +46-48% / +90% / +312% |

With all types on MMQ the 31K prompt of the IQ4_XS model went from 1094-1097 to 1214-1217 t/s (+11%, order A B B A, two
requests per arm), decode unchanged. The quality gate (D171: wikitext-2, 3 x 16384 tokens, KV f16, KLD against upstream)
with q4_K, q5_K, iq4 and iq3 on MMQ up to 1024 columns:

| model | route | mean KLD | RMS dp | same top p |
| --- | --- | ---: | ---: | ---: |
| Qwen3.8 Q4_K_M | hipBLAS | **0.00108** | 1.07% | 99.13% |
| Qwen3.8 Q4_K_M | MMQ | 0.00506 | 1.95% | 98.15% |
| Qwen3.8 IQ4_XS | hipBLAS | **0.00698** | 2.23% | 97.38% |
| Qwen3.8 IQ4_XS | MMQ | 0.01125 | 2.66% | 96.92% |

MMQ rounds the activations to q8_1; that costs far more than the rare hipBLAS fault. The default therefore stays on
hipBLAS, and `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024;GGML_MMQ_RDNA4_IQ_MAX_NE11=1024` opts in.

**The r1 lanes with the undervolt** (code of section 3s, `serve.ps1` plans, all 20 answers right, no hardware events):

| lane | prompt 8K / 64K | decode 8K / 64K | texts |
| --- | ---: | ---: | --- |
| Qwen4 Q4, two cards, ngram-v2 | 5504 / 5329 | 111.8 / 104.7 | as at stock |
| Qwen4 Q4, ROCm1 | 2947 / 2762 | 72.4 / 67.6 | as at stock |
| Qwen4 Q6, two cards | 4844 / 4625 | 107.5 / 102.4 | as always |
| Qwen4 Q6, ROCm1 | 2150 / 2194 | 51.9 / 54.4 | as at stock |
| Qwen3.8 Q4_K_M, two cards, ngram-v2 | 2000 / 1582 | 35.3 / 35.9 | 8K as always, 64K new (`6abd9b72`) |

**A crash on the way.** `AMD_SERIALIZE_KERNEL=3;AMD_SERIALIZE_COPY=3` killed the server on its first request with heap
corruption (`0xc0000374` in `ntdll.dll`). Whether the HIP runtime or this code corrupts the heap is not known.

**The rebuilt default** (hipBLAS again) gave the old logprobs on ROCm0, 4 of 4 requests the same (31K, 1111-1131 t/s).
Right after that server exited, at ~12:56, the machine rebooted with a CPU machine check: `WHEA-Logger` 18, bank 5, status
`0xbea0000000000108`, APIC 6, the same record as on 12-16 (APIC 6) and 12-19 (APIC 10), again at a server exit and not
under load.

**The stock-voltage test gave no result.** It was started at 14:25:21, after that reboot had dropped the undervolt (the
voltage itself was not read back). Its server log is empty, and Windows came back at 14:32 from a bugcheck: `0x7E`
(`0xC0000005`) in `dxgmms2.sys`, no WHEA record. The faulting address ends in the same `a17c` as in the bugcheck of
12-19 07:33 (section 3p), so this looks like one fault in the Windows graphics memory manager or the driver below it. That
one came with the undervolt on, this one most likely without it, so the undervolt is not a sufficient explanation for it.

## 3u. The stock-voltage series before the push (2026-12-20)

The user dropped the undervolt for good on 2026-12-20 (the hot spot reached ~100 C with it), so the README lanes were
measured once more at stock, with the MTP lanes ROCm had not had yet. `build_logs/r173-rocm/stock_series.ps1`: the
`serve.ps1` plan of each binary through `readme_run.ps1`, ROCm and then Vulkan in each lane, one run each, 15 s between
runs, the Qwen4 PLE shard read into the OS cache before its first lane. Binaries: ROCm of 12:54 (HEAD sources), Vulkan
of 11:31 (section 3s). Tags `d162_st20r_*` / `d162_st20v_*`. Prompt / decode t/s, 8K | 64K:

| lane | ROCm | Vulkan | ROCm hashes |
| --- | --- | --- | --- |
| Qwen4 Q4, two cards | 5301 / 106.2 \| 5162 / 99.3 | 4794 / 98.2 \| 4905 / 99.9 | `1146c37b`, `ae813cbc` (as before) |
| Qwen4 Q4, two cards, MTP | 4847 / 131.7 \| 4576 / 134.5 | 4714 / 116.1 \| 4736 / 134.6 | `f6c19ebf`, `54a46eec` |
| Qwen4 Q6, two cards | 4730 / 101.8 \| 4481 / 97.3 | 4682 / 101.2 \| 4909 / 93.9 | `68efea75`, `93f7093a` (as with the undervolt) |
| Qwen3.8 Q4_K_M, two cards | 1908 / 33.3 \| 1509 / 33.9 | 1782 / 32.1 \| 1431 / 28.5 | `29e677c3`, `c15e5389` (as at stock in the morning) |
| Qwen3.8 Q4_K_M, two cards, MTP | 1717 / 59.6 \| 1449 / 57.5 | 1800 / 57.5 \| 1500 / 58.1 | `1946abda`, `27351727` |
| Qwen3.8 IQ4_XS, one card, 48K, MTP | 111 / 24.6 \| 31K: 106 / 49.4 | 1056 / 61.9 \| 31K: 866 / 57.0 | - |

Answers 46 of 46 (the ROCm one-card MTP run timed out in its 31K answer requests, its 8K answers were right). No WHEA or
bugcheck record during the series.

- **Texts.** At stock the Qwen3.8 ROCm 64K text is `c15e5389` again, on a third boot (section 3p: 4 of 4 in two
  processes). The Qwen4 and Q6 ROCm texts are the same as with the undervolt on. So the section 3t fault does not show at
  stock in these runs; whether hipBLAS alone can produce it stays unmeasured (the verify run, section Next).
- **Without MTP** ROCm leads the prompt by +10.6% / +5.2% (Qwen4 Q4) and +7.1% / +5.5% (Qwen3.8); Q6 is +1.0% / -8.7%
  because ROCm's plan keeps the first card's KV in RAM (`DEFERRED.md` section 2). Decode +8.2% / -0.6% (Q4), +0.6% /
  +3.6% (Q6), +3.7% at 8K (Qwen3.8). The Qwen3.8 64K decode is not comparable: the ngram drafts accepted 47 tokens in
  ROCm's text and none in Vulkan's.
- **MTP costs ROCm 9-10% of its prompt speed, Vulkan 0-2%.** Qwen3.8 8K: ROCm 1908 -> 1717 (+460 ms on 7901 tokens),
  Vulkan 1782 -> 1800; Qwen4 Q4 8K: ROCm 5301 -> 4847, Vulkan 4794 -> 4714. Both servers log the same windowed MTP
  draft prefill, so the extra time is in what ROCm does around it, not in the window. With MTP ROCm reads 3-5% slower
  than Vulkan except Qwen4 at 8K; decode is level or faster (Qwen4 8K +13%).
- **Qwen3.8 with MTP does not fit on one ROCm card.** The plan (IQ4_XS 13.2 GiB, q4_0 KV 864 + 192 MiB, 48K) is sized
  with the Vulkan headroom; the ROCm server logs `only 0 MiB of the 15419 MiB of ROCm1 are free after loading` and
  reads prompts at ~110 t/s from shared memory. The same model without MTP fits (section 3t ran it at 31K prompts,
  1110-1217 t/s). This is the Windows VRAM case of `DEFERRED.md` section 2, but `serve.ps1` should not plan it.
- The one-card Qwen4 pairs of section 3s (11:05-11:18, stock, x4 card) stand; they were not repeated.

## 3v. The MTP prompt overhead on ROCm: a split, an environment lookup and a drained pipeline (2026-12-20)

Section 3u: MTP cost ROCm 9-10% of its prompt speed and Vulkan 0-2%. One 8K request per arm through `readme_run.ps1`
with `LLAMA_UBATCH_TIMING=1` (`build_logs/r173-rocm/mtp_trace.ps1`, `mtp_trace.py`), later with `--log-prefix
--log-timestamps` (they need `ANSWERS_NO_CARD_CHECK=1`: `answers_generic.py` anchors its `n_ctx` check at the line
start) and `GGML_SCHED_SPLIT_TIMING=1`. Three causes, all three removed:

1. **Qwen4: the plan moved a layer.** With MTP, `serve.ps1` / `serve.sh` gave the last card one layer less (Q4
   `-ts 23,19` instead of `22,20`) for the MTP head, and every prompt ubatch waited for the first card: the target
   ubatches ran 8-12.5% slower. Both planners now keep the split of the plan without MTP when MTP still fits next to
   it (Q4: peak ~13.4 of 15.0 GB on ROCm1); Q6 still plans no MTP. `-ts 22,20` with MTP: ROCm 4847 / 4576 -> 5197 /
   5005, Vulkan 4714 / 4736 -> 4677 / 4862, decode unchanged, the same texts (`f6c19ebf`, `54a46eec`).
2. **Qwen3.8: three `getenv` calls per row.** On HIP the qwen35 draft also captures the first 4096 prompt rows of
   every 32768 (E315, D138: the history keeps the acceptance of long prompts). The target's staging loop called
   `llama_mtp_sparse_capture_pos` for every row of each captured ubatch and once more per row of the logical batch
   for the staging capacity, and each call read three environment variables: ~26,000 `getenv` per captured 1024-row
   ubatch, ~25 ms each on Windows (the log lines of the captured ubatches were 25-30 ms further apart than without
   capture, their own timings equal). The settings are now read once (`llama_mtp_env`).
3. **Qwen3.8: the deferred sparse block drained the pipeline.** The draft context consumed the deferred block just
   before the prompt tail was queued. Its decode waits on the host for the target's queued work (its stream waits on
   the staging copy, then the scheduler rebuilds its dropped prompt buffers and synchronizes for the CPU inputs), so
   the second card finished the last prompt ubatch alone and the first one idled: 226 ms between the scheduler
   rebuild and the first draft ubatch, which itself took 2 ms. With `LLAMA_TG_DROP_PP_SCHED=0` the same wait moved
   into the first draft ubatch (`compute_call=213 ms`). Now a sparse batch stages its rows `capture_all` rows higher
   than the tail (`llama_mtp_sparse_row_shift`, `common_speculative_prefill_tail::sparse_row_shift`), the tail no
   longer overwrites the block, and the block waits for the `process()` call of the tail, after the tail is queued,
   where the host waits for the first token anyway. A following sparse batch (64K and longer) still consumes the
   block before it is queued. The staging buffer grows by `capture_all` rows (5 MiB).

Prompt / decode t/s, 8K | 64K, one run each; ROCm `d162_st20cr_*` and `d162_st20br_*` (Q4 MTP, planner change only;
the build with the code of items 2 and 3 read 5175 / 133.6 | 4978 / 133.9 in `st20cr`, qwen4exp captures no sparse
rows), Vulkan `d162_st20bv_*` of the same session (its binary predates the code change; it captures no sparse rows
either, and rebuilt with the code it read Qwen3.8 MTP at 1805 / 1509 with the same texts, `st20cv`). Without MTP the ROCm texts are unchanged (`st20cr`: Q4 `1146c37b` / `ae813cbc`, Qwen3.8 `29e677c3` /
`c15e5389`):

| lane | ROCm before (3u) | ROCm now | Vulkan | ROCm hashes |
| --- | --- | --- | --- | --- |
| Qwen4 Q4, two cards, MTP | 4847 / 131.7 \| 4576 / 134.5 | 5197 / 133.1 \| 5005 / 134.9 | 4677 / 116.7 \| 4862 / 134.4 | `f6c19ebf`, `54a46eec` (as before) |
| Qwen3.8 Q4_K_M, two cards, MTP | 1717 / 59.6 \| 1449 / 57.5 | 1854 / 59.7 \| 1476 / 57.7 | 1797 / 57.4 \| 1503 / 58.1 | `1946abda`, `27351727` (as before) |

Same acceptance as before (Qwen3.8 78/144 and 171/479), answers 8 of 8. ROCm with MTP now reads the 8K prompts
+11% (Q4) and +3% (Qwen3.8) faster than Vulkan, 64K +3% and -1.8%; decode +14% / 0% (Q4) and +4% / -0.6%.

- **Sparse capture off was measured and rejected.** `LLAMA_SPEC_PREFILL_SPARSE_STRIDE=0` gave 1860 / 1488 t/s, but
  other texts (`760fd694`, `46214792`) and decode 52.2 / 64.9 (acceptance 71/166 and 182/447): the 8K text loses 12%,
  the 64K text gains 13%. With the two fixes sparse capture costs 0.7% of the 8K prompt (1856 against 1869 in adjacent
  runs), so the E315 default stays.
- Rejected on the way: `LLAMA_MTP_DEVICE_HANDOFF=0` (Q4 at 23,19: prompt -7% / +1%, decode -6%); `LLAMA_SPEC_PREFILL_TAIL_ALIGN=1`
  for qwen35 (ROCm prompt +1% with stride 0, Vulkan prompt neutral and 64K decode -11% on its text).
- Open: Q4 at `-ts 21,21` with MTP read 5355 / 5240 on ROCm (+3% / +5% over 22,20) with 8K decode -4.5%, one run; the
  last target layer computes the NextN output for every prompt row whenever the draft is active (`embeddings_nextn`
  unmasked, `qwen35.cpp` / `qwen4exp.cpp`), ~3% of the target time on both backends; the 64K block flush (item 3).

## 3w. The quality gate on the current ROCm build: prompt, decode and both verify widths (2026-12-20)

Build `build-rocm102` with sections 3r-3v (commit `9ce031ae3`), stock voltage, both cards (`-dev ROCm1,ROCm0 -ts 1,1`);
the Vulkan fork of the same session as control; upstream `59b716523` (Vulkan) writes the base logits with f16 KV.
Harness `build_logs/r173-rocm/quality_3w.ps1`, `quality_3w_dec.ps1` (`-Ctrl` for the control set),
`quality_sum.ps1`; logs `build_logs/d171-quality/r173q_*`, `r173d_*`, `r173e_*`. One run per cell (D171).

**Prompt route** (the D171 gate: wikitext-2, 3 x 16384, ub 1024). Mean KLD / top-1 / mean PPL ratio:

| Model | upstream ub512 (D171 noise floor) | Vulkan fork, f16 | **ROCm, f16** | **ROCm, f8** | Vulkan f8 (D171) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4 (PPL 5.8425) | 0.01589 | 0.01829 / 94.62% / +0.07% | 0.01803 / 94.66% / -0.25% | 0.01901 / 94.39% / -0.04% | 0.01884 |
| Qwen4 Q6 (PPL 5.8261) | 0.01644 | 0.01759 / 94.53% / +0.03% | 0.01668 / 94.89% / +0.11% | 0.01792 / 94.58% / -0.27% | 0.01909 |
| Qwen3.8 Q4_K_M (PPL 5.4191) | 0.00067 | 0.00123 / 99.14% / +0.30% | 0.00108 / 99.13% / +0.20% | 0.00297 / 98.61% / +0.45% | 0.00303 |

The upstream base (PPL) and the Vulkan control reproduce D171 digit for digit. ROCm is as close to upstream as the
Vulkan fork or closer on all three models (Q6 was not in section 3e; its f16 run is the closest fork run so far,
0.0002 above upstream's own noise floor), and f8 KV costs what it costs on Vulkan. The perplexity ratios are inside
their error bars (+-0.15% Qwen4, +-0.07% Qwen3.8) except Qwen3.8, which sits +0.2% above upstream as the Vulkan fork
does (+0.3%). Against section 3e (ROCm Q4 0.0197, Qwen3.8 0.0014) the R172 K24/K25 routing moved ROCm closer.

**Decode and verify** (D166 block B, smaller: wikitext-2, 4 x 1024; the base is upstream at ub 1024, so upstream's
own ub1 is the reference for the writing kernels). ub3 / ub4 are the MTP verify widths of the Q4 and Qwen3.8 plans,
ub64 is the ngram-v2 verify width:

| Model | upstream ub1 | Vulkan ub1, f16 | **ROCm ub1, f16** | **ROCm ub3/4, f8** | Vulkan ub3/4, f8 | **ROCm ub64, f8** | **ROCm ub64, f16** | Vulkan ub64, f8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | 0.0200 | 0.0194 | 0.0182 | 0.0212 | 0.0208 | 0.0224 | 0.0215 | 0.0208 |
| Qwen3.8 Q4_K_M | 0.00053 | 0.00058 | 0.00057 | 0.00099 | 0.00080 | **0.00242** | **0.00179** | 0.00056 |

Standard errors: Qwen4 +-0.0010-0.0014, Qwen3.8 +-0.00003-0.00013. Top-1: Qwen3.8 ROCm ub1 98.63% against 98.97% (upstream)
and 99.07% (Vulkan), +-0.26 each, not significant at one run.

- **Decode (ub1) is at upstream's level on both models**, and Qwen4 is level at every width.
- **Qwen3.8 at the ngram verify width is not:** ROCm ub64 reads 3x upstream's decode at f16 (0.00179) and 4x at f8,
  while the Vulkan fork reads 0.00056. Isolated in one run: `GGML_MMQ_RDNA4_Q4K_MAX_NE11=32` moves the q4_K/q5_K
  matmuls of 64 columns from MMQ to dequantization + hipBLAS and the same run reads **0.00041** (top-1 98.48%); the
  reference arm repeated 0.001789 exactly. q6_K stays on MMQ in that run and shows no excess. q4_K/q5_K carry a min
  term that q6_K does not have; the suspect (not verified) is how MMQ applies it: `dmin * m` rounded to half times the
  half sum of the unquantized activations, where MMVQ (ub1, at upstream's level) multiplies by the sum of the
  quantized ones, so its rounding stays a common factor of the dot product. Section 3t's rejected MMQ prompt route
  (KLD 0.0011 -> 0.0051 at ub 1024) is likely the same loss.
- The hipBLAS route is no fix for the verify: it dequantizes every weight to f16 on each call (not timed here).
- Qwen3.8 at the MTP verify width (ub4, MMVQ) reads 0.00099 against Vulkan's 0.00080, a smaller gap, not followed.

**Verdict.** The prompt route, decode and Qwen4 at every width pass the gate on ROCm. One lane does not: Qwen3.8 (and
other dense q4_K/q5_K models) through ngram-v2 verify on ROCm, ~1.2e-3 KLD above Vulkan at f16 - less than f8 KV
costs on the prompt (2e-3), but a real difference of the backend. Fixed in section 3x.

## 3x. The MMQ partial sums: the offset term on the quantized activations (2026-12-20)

**Cause.** Next to the q8_1 scale of every 32 activations, `quantize_mmq_q8_1` (`quantize.cu`) stored the sum of the
*unquantized* values (layout DS4: q4_0, q4_1, q5_1, q4_K, q5_K, iq1_s; D2S6, per 16 values: q2_K). The MMQ dot product
multiplies that sum by the offset of the type (q4_K: `dmin * m`) and the quantized activations by the scaled weights,
so per 32 values it computed `sum((a*qx) * (d*q)) - b*sum(x)` instead of `sum((a*qx - b) * (d*q))`. The offset term
misses the q8_1 rounding of the activations, and the result carries an extra `b * sum(d*q - x)`. `b` is about half
the weight range of the block, so the activation rounding costs ~4-5x the variance MMVQ pays: its q4_K dot sums the
quantized values (`vec_dot_q4_K_q8_1_impl_vmmq`, `dot2`). This is upstream's code.

**Fix.** The quantizer writes `d * sum(q)`: the scale as stored (half) times the exact integer sum, the same kernel
work. `GGML_CUDA_MMQ_SUM_UNQUANTIZED=1` restores the sum of `x`. Only MMQ changes (prompt and verify batches of the
types above, the Qwen4 experts at every MMQ width); MMVQ (decode, MTP verify up to 8 rows) does not.
`test-backend-ops` MUL_MAT and MUL_MAT_ID on q4_0, q4_1, q5_1, q4_K, q5_K, q2_K, iq1_s, ROCm0: 422 of 422 pass
(`build_logs/r173-rocm/tbo_ds4.ps1`).

**Quality**, the gates of section 3w, A/B in one binary (`quality_3x.ps1`, logs `r173x_*`, `r173y_*`), mean KLD / top-1:

| run | sum of x (old) | **d * sum(q)** | Vulkan fork | upstream |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8, 4 x 1024, ub64 f16 | 0.00179 / 98.09% | **0.00056 / 98.92%** | - | ub1 0.00053 |
| Qwen3.8, ub64 f8 | 0.00242 / 98.09% | **0.00094 / 98.58%** | 0.00056 | |
| Qwen4 Q4, 4 x 1024, ub64 f16 | 0.02155 / 93.74% | **0.01804 / 94.81%** | - | ub1 0.0200 |
| Qwen4 Q4, ub64 f8 | 0.02244 / 93.59% | **0.02063 / 94.42%** | 0.0208 | |
| Qwen4 Q4, prompt gate 3 x 16K, f16 | 0.01803 / 94.66% | **0.01628 / 94.74%** | 0.01829 | noise floor (ub512) 0.01589 |
| Qwen4 Q4, prompt gate 3 x 16K, f8 | 0.01901 / 94.39% | **0.01700 / 94.76%** | 0.01884 (D171) | |
| Qwen3.8 prompt gate, q4_K/q5_K MMQ to 1024 (3t route) | 0.00501 / 98.23% | 0.00164 / 98.93% | 0.00123 / 99.14% | ROCm default (hipBLAS) 0.00108 |

Qwen4 Q6_K_XL holds only q8_0 and q6_K, so it does not change. Qwen3.8 at the ngram verify width is now at Vulkan's
and upstream's decode level, and Qwen4 Q4's prompt gate is the closest fork run so far (0.0004 above upstream's own
noise floor).

**Speed and texts** (README lanes, ROCm two cards, `d162_st20dr_*`, answers 16 of 16). Prompt unchanged: Q4 5310 /
5132, with MTP 5174 / 4976; Qwen3.8 1916 / 1512, with MTP 1855 / 1473. The texts changed where MMQ runs: Qwen4
everywhere, Qwen3.8 at 64K and with MTP (its 8K text without MTP is unchanged, `29e677c3`). Decode moved with them:
on the new Qwen4 8K text ngram-v2 tries one 63-token draft and loses it (100.6 against 106.7 t/s). The same binary
with the switch on wrote the old texts (`1146c37b`, `ae813cbc`) at 106.7 (`d162_xor_*` / `d162_xnr_*`), so the kernels
are as fast as before. MTP acceptance on the new texts: Q4 67/117 and 149/273 (was 74/104, 149/210), Qwen3.8 74/156
and 168/259 (was 78/144, 171/479).

Still open:
- The q4_K/q5_K MMQ prompt route of section 3t (+16-21% on those matmuls at ub 1024): 0.0016 against 0.0011 on
  hipBLAS and 0.0012 on Vulkan (top-1 98.93% against 99.13%). The rest is the int8 activations themselves, so it
  stays off.
- f8 KV at narrow widths on Qwen3.8: ROCm ub4 0.00099 and ub64 0.00094 against Vulkan 0.00080 and 0.00056; equal at
  f16 and at the 16K prompt gate with f8 (0.0030).

## 4. Lane contract

- Qwen4-35B-A3B UD-Q4_K_M is the subject, Qwen3.8-27B the control; both cards,
  KV f8, `serve.ps1` plans, answers checked with
  `build_logs/d147-iq4xs/answers_generic.py`.
- A tier is only accepted when the answers match and the speed is recorded next
  to the Vulkan number for the same plan, measured in one session.
- No mode changes to make a number look better: the plan that is compared must
  be the plan that is claimed.
- `build-rocm102` only (ROCm 10.2 SDK in `../rocm102-venv`); the three SDK DLLs
  stay beside the binaries.

## 5. Guardrails

Same as [R172](R172_rocm_decode_kernels.md) section 5: one sequential owner for
the GPUs, the SDK `bin` on `PATH`, no full `test-backend-ops` run, and the
shared-build reminder (new strings live in `ggml-hip.dll` and `llama.dll`, not
in the exe).

## 6. Status

- 2026-12-16: lane opened, inventory of section 1 read off the code
  (`GGML_USE_VULKAN` appears in `src/` only in `llama-kv-cache.cpp` and
  `llama-model-loader.cpp`), and the two HIP simplifications of section 2
  verified in `runtime_buffers.inc` (`MATRIX_ROW_PADDING`, trailing only).
- 2026-12-16, section 3a: P1 and P2 done. `ROCm<N>_Host_Direct` exists, the KV
  tier places layers in it on either backend, answers 2/2 at 2 and 8 layers.
  Decode costs ~0.9% per layer, prompt reading collapses without staging, so
  P2b was added and the heavy ports were re-read as "staging first".

- 2026-12-16, section 3b: P7 done. The prompt cache works on ROCm in both
  tiers, 12/12 answers, a returning turn 5.9x faster, and the disk tier
  survives a restart. No backend code was needed.

- 2026-12-16, section 3c: P5 item 1 done. The D170 router-fusion history
  dependence existed on HIP (TG limit 1) and is fixed by staging the logits;
  logprobs identical across all scheduler settings, speed unchanged.

- 2026-12-16, section 3d: P5 items 2 and 3 closed without code. The keepalive
  window has no effect on HIP (0 of 40 slow at 50 and 2000 ms, default kept);
  ngram-v2 gives 1.6-8.1x on the S1 edits and the wide-verify default beats
  TG limit 16 in 7 of 8 tasks.

- 2026-12-16, section 3e: P5 closed. The quality gate passes on ROCm (Qwen4
  f16 0.0197 against a 0.0159 noise floor, Qwen3.8 f16 equal to the Vulkan fork).
- 2026-12-16, section 3f: `serve.ps1` plans ROCm as `ROCm1,ROCm0` (+1.4% / +1.0%).
- 2026-12-16, section 3g: P2b done. Staging restores prompt reading with KV in
  RAM (8 layers: 4463.7 at L1, -3.1% at L3); decode pays ~1.7% per layer.
- 2026-12-16, section 3h: P3 step 1 done. Experts in RAM work on ROCm (answers
  2/2); the routed-expert gather reaches link speed (decode 44.4 t/s with ten
  expert layers in RAM on the x8 card), ubatch 4096 gives prompt 2673 t/s.
- 2026-12-16, section 3i: P3 step 2 done. The VRAM expert cache lifts decode
  with ten RAM expert layers to 78.85 t/s (x8) and 72.53 t/s (x4), bit-exact
  against the gather; 128 slots cost 2.2-2.7 GiB VRAM, 64 slots keep 94%.
- 2026-12-16, section 3j: P4 mechanism done. Experts on disk work on ROCm straight from the GGUF (no
  sidecar), exact against the RAM tier (4 runs), graph-safe; the D160 Q6 plan (6/19/15) answers 4/4. Speed is
  below Vulkan on the single-card plans (Q6 660/22.9 against 1714/41.9) for reasons shared with the RAM tier:
  synchronous prefill copies and a cold decode cache.

- 2026-12-16, section 3k: single-card plans against Vulkan measured on the same card and session. The
  prefetch ring brings prefill to 97% / 94% (Q4) and 79% / 73% (Q6) of Vulkan, exact. Decode stays at
  72% / 70%: ~9 ms of misses per token plus the R172 floor. Open: two near-tie flips in 13 disk runs, with
  verified-exact data.
- 2026-12-17: paused together with R172 to work on the external one-card report (V174). The two-card decode
  floor of R172 is now at -5.5% against Vulkan (99.40 against 105.18 t/s, Qwen4 Q4 L1; was -20%). The
  single-card numbers of section 3k predate that work and need a fresh same-session run on resume. The
  baseline and resume commands are in R172 section 7. The items below stay open, and there is no push until
  they are closed.

- 2026-12-18, section 3l: P2c done and bit-exact (+13% decode with KV in RAM at equal slots). It needs about
  0.5 GiB of free VRAM after load on Windows HIP: the one-card Q4 98K plan takes 60 instead of 64 expert slots
  and still gains 9% decode. The one-card plan stays behind Vulkan (decode -18% / -10%).
- 2026-12-18, section 3n: P6 for one card. The plans' slot count now reaches the ROCm build (60 on ROCm),
  and the prompt cache no longer aborts with KV in RAM. On the `serve.ps1` plan ROCm is at -2.5% / -5.5% prefill
  and -12% / -6% decode against Vulkan on the same card, answers 4/4. The P2b staging scratch no longer grows
  the pool every ubatch (326 -> 194 MiB). On two cards the ROCm plan for Q6 is ~870 MiB too strict, and
  Vulkan's full plan is ~230 MB too large for ROCm; KV in RAM is ROCm's best Q6 tier (-6% / -20% prefill,
  -3% / 0% decode). HIP now lists the physical VRAM under `GGML_VK_FREE_OS=1`, and `serve.ps1` plans that tier.
  Later the same day: only the first card's KV in RAM (decode 106.35 / 102.50), and a prefetch of that KV on a
  second stream (64K prompts +5% on the usual plan, +11% with the x4 card first, same texts).
- 2026-12-19, section 3o: the expert tensors of a layer share one decode-cache state and keep their fusions. One-card
  decode +4% on a fixed text, level with Vulkan at 8K and -6% at 64K. The host and disk tiers now give the same texts
  as the all-VRAM run. ROCm's VRAM overhead on Windows is no longer pursued (`DEFERRED.md` section 2).
- 2026-12-20, section 3p: two reboots on 12-19 (a GPU fault, then a CPU machine check at a process change). The
  Qwen3.8 64K text changed with each undervolted boot and is stable at stock voltage; the undervolt is the suspect.
  At stock, ROCm leads Vulkan on Qwen3.8 by 8-10% in prompt and 1-5% in decode.
- 2026-12-20, section 3q: Qwen4 Q4 two cards with ngram-v2 at stock: ROCm +11% / +6% prompt, decode level. On the edit
  set ROCm leads on 4 of 5 same-text tasks; the coarser TG KV pad was measured and rejected.
- 2026-12-20, section 3r: narrow matmuls of the ngram verify batches run on the decode kernels. 32-row verify
  46.1 -> 38.5 ms (Vulkan 43.3); `ru_edit` +7.9% (now +4.4% against Vulkan), the edit set 342 -> 363-367 (Vulkan 345).
- 2026-12-20, section 3s: the one-card prompt deficit is closed. One mask upload per slice (both backends) and one K/V
  copy per layer (ROCm): Q4 1610 / 1444 -> 1693 / 1704 (Vulkan 1695 / 1667), Q6 1159 / 1179 (Vulkan 1153 / 1155), same
  texts. The VRAM peak of the Q4 plan fell by ~0.8 GB on ROCm and ~0.3 GB on Vulkan.
- 2026-12-20, section 3t: with the undervolt on, Qwen3.8 reads the same prompt differently in about a third or more of
  the requests. Located: the hipBLAS GEMM gives another result on equal inputs in about 1 of 14,000 runs. MMQ avoids it
  and is 11% faster, but fails the quality gate, so the default is unchanged. Open: the same test at stock voltage.
- 2026-12-20, section 3u: the README lanes at stock (the undervolt is dropped for good), with MTP. Without MTP ROCm leads
  the prompt by 5-11% (Q6 64K -9%, Windows VRAM), decode level or faster; texts stable across boots. MTP costs ROCm
  9-10% of its prompt speed against 0-2% on Vulkan, and Qwen3.8 with MTP does not fit on one ROCm card.
- 2026-12-20, section 3v: the MTP prompt overhead is gone. The planners keep the split without MTP (Qwen4 Q4 ROCm
  4847 / 4576 -> 5197 / 5005), the capture settings are read once, and the deferred sparse block of Qwen3.8 waits
  until the prompt tail is queued (1717 / 1449 -> 1854 / 1476). Same texts and acceptance; with MTP ROCm now reads
  3-11% faster than Vulkan at 8K, +3% / -2% at 64K.
- 2026-12-20, section 3w: quality gate on the current ROCm build. Prompt route (Qwen4 Q4/Q6, Qwen3.8) and decode at
  upstream's level, as close as the Vulkan fork or closer; Qwen4 level at every verify width. Open: Qwen3.8 at the
  ngram verify width (ub64) reads KLD 0.0018 against Vulkan's 0.0006, from the q4_K/q5_K MMQ.
- 2026-12-20, section 3x: fixed. The MMQ quantizer stores the sum of the quantized activations for the offset term
  (`d * sum(q)`); Qwen3.8 ub64 0.0018 -> 0.00056 (= Vulkan, = upstream decode), Qwen4 Q4 prompt gate 0.0180 -> 0.0163.
  Prompt speed unchanged, answers 16/16; Qwen4 texts and Qwen3.8 64K/MTP texts changed.

## Next

- Quality after section 3x: f8 KV at narrow widths on Qwen3.8 (ROCm ub4 / ub64 0.00099 / 0.00094 against Vulkan
  0.00080 / 0.00056; equal at f16). The q4_K/q5_K MMQ prompt route of section 3t now reads 0.0016 against 0.0011
  (hipBLAS): off until the int8 activations cost nothing measurable.
- The same sum of the unquantized activations is read by MMVQ for q4_0/q4_1/q5_0/q5_1 (`quantize_q8_1`, `ds8.y` in
  `vecdotq.cuh`); none of the current models holds those types, so it was not changed.

- MTP after section 3v: Q4 at `-ts 21,21` with MTP (+3% / +5% prompt on ROCm, 8K decode -4.5%, one run); the
  NextN output of every prompt row on the last target layer (~3% of the target time, both backends); a sparse block
  that a following sparse batch consumes still drains the pipeline once (64K and longer).
- `serve.ps1` / `serve.sh`: do not plan Qwen3.8 MTP on one ROCm card at 48K (section 3u); drop MTP or the context
  until the ROCm overhead fits.
- Section 3t at stock voltage, only if the undervolt is ever used again: `build_logs/r173-rocm/verify_run.ps1 -NoBuild
  -Tag stock`. The first try on 2026-12-20 ended in a bugcheck at its start. No differing GEMM means the undervolt
  computes wrongly; differing GEMMs mean a hipBLAS kernel fault, and then a replacement kernel is needed.

- (Closed 2026-12-19, section 3o: the Q6 two-card decode is level with Vulkan on a forced text.) Watch the in-line KV
  copy for another changed text.
- `serve.ps1`: the Q6 ROCm plan changes between runs (card order, ngram on or off) when a card's other processes
  cross the 64 MiB threshold; the desktop moves between 17 and 68 MB here.
- (Moved to `DEFERRED.md` section 2 on 2026-12-19: ROCm's extra VRAM on Windows and the full Q6 two-card plan.)
- (Closed 2026-12-19, section 3o: one-card decode. At equal slots ROCm and Vulkan are within +4% / -1.5%.) Compare
  decode of plans with expert tiers only on a forced text from now on.
- The disk flips of section 3k: verify mode on the Q6 plan, more repetitions, now at stock voltage first (section
  3p). With the undervolt back on: `repeat_check.py rocm 5 3` decides whether it computes wrongly.
- `serve.ps1` / `serve.sh`, one card: the fixed 2950 MiB of the plan predates section 3s, and the peaks at 98K are now
  0.3-0.8 GB lower. Recalibrate at 98K, 131K and 160K on both backends (V174 was about OOM at 131K, so not by guess);
  one more Q4 expert layer in VRAM takes ~450 MiB.
- Vulkan, one card: `GGML_VK_KV_HOST_PREFETCH=0` read the 64K prompt 2% faster than the default (1547 against 1517,
  with `LLAMA_UBATCH_TIMING_SYNC`, before section 3s). Repeat on the current code.
- Q6 prefill: partial disk reads (only the experts not in the decode cache, holes from VRAM).
- Decode on host tiers: fewer bytes per miss, or misses overlapped with the cached experts' matmuls.
- P6: RAM expert layers on `ROCm1` in the two-card plans; README and GUI still describe the scripts as Vulkan
  plans (the GUI has no tier planner, `docs/research/ENV_VARS.md` lists the ROCm switches).
- Open question for P2b: whether the KV staging can reuse the pool the backend
  already allocates for FA, or needs its own scratch per layer.

[D158]: D158_kv_cache_in_host_ram.md
[D159]: D159_vram_offload_beyond_kv.md
[D160]: D160_prompt_cache_disk_and_single_gpu.md
[D163]: D163_quality_gate_and_fp8_review.md
[D169]: D169_ngram_v2.md
[D170]: D170_qwen4_vulkan_precision.md
