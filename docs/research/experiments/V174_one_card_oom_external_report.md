# V174: one-card Qwen4 OOM at a 71.6K prompt - the first external report

Backend: Vulkan. Opened 2026-12-17 from
[Discussion #2](https://github.com/MrLordCat/llama.cpp-rdna-lab/discussions/2)
(`guilhermeotb`, "Field report: RX 9070 XT Vulkan benchmarks with Nail-Qwen4-35B-A3B").

Status: **closed 2026-12-17. §3 and §5 confirmed on the GPU; six fixes (§7.3, §7.6):
Vulkan backend, ggml-alloc, server error, one-card plan. Pushed (§7.7); the two
items left open are in [DEFERRED.md](../../../DEFERRED.md) §3.**
§1-§6 are the first analysis (no GPU, no code), kept as written. On 2026-12-17 the
user asked the main agent to work the report: §7 has the runs and the fixes. The
reporter got a short thank-you reply first; the reply with the results was written
in the chat for the user to post (§7.7).

## 1. The report

Machine: Windows 11 (build 26300), Ryzen 7 7800X3D, 32 GiB DDR5-4800 (2 x 16), one
RX 9070 XT as `Vulkan0` (driver 32.0.32029.2010; the iGPU `Vulkan1` unused).
Build `876af67a0` (the pushed state of 2026-12-15), Release/Ninja/Clang, Vulkan.
FA on, context mostly 131072, "expert placement automatic". He did not give the
command line, so we do not know whether `serve.ps1` made the plan.

| Profile | Prompt | Prefill t/s | Decode t/s | Result |
| --- | --- | --- | --- | --- |
| f8_e4m3, b/ub 4096/4096 | ~65K | 2317-2405 | 79.6-84.5 | ok (3 runs) |
| q4_0, b/ub 4096/4096 | ~65K | 2336 | 85.1 | ok (mean of 2) |
| q4_0, b/ub 1024/512 | 65,381 | 981 | 85.4 | ok |
| q4_0, b/ub 1024/512 | 302 | 419 | 82.8 (24,000 tokens) | ok, hit the output cap |
| q4_0, b/ub 1024/512, agent | 49K-108K | 1051-1067 | 75.1-79.5 | ok, the slot reached 115,094 tokens |
| **f8_e4m3, b/ub 4096/4096** | **71,601** | - | - | **`ErrorOutOfDeviceMemory` allocating 150,994,944 bytes, HTTP 500; the client retried in a loop** |

The ~68K f8 retest and the `-c 131072` vs `-c 65536` comparison were not run.

## 2. The model is our Q4 with another chat template

`peculiar-ragdoll/Nail-Qwen4-35B-A3B-GGUF` describes itself as "Unsloth's UD quants
... with the Sharp Qwen4 template v1.0.0 embedded". Checked locally
(`build_logs/nail-report/gguf_meta.py`, `verify.txt`):

- Shard 1: size and SHA-256 match HF (`30c9600e...`). The tensor data section is
  **byte-identical** to our `UD-Q4_K_M` shard 1 (`e0b2b1a4...` for both). The 911
  tensor infos are the same, and the only metadata difference is
  `tokenizer.chat_template` (18,929 chars against 11,373).
- Shard 2 (the PLE table) is the same file. Our copy hashes to HF's
  `419b9385...`, so `models/Nail-Qwen4-35B-A3B/UD-Q4_K_M/...-00002-of-00002.gguf`
  is a **hard link** to our shard 2.

Consequences:

- The `serve.ps1` `q4` preset sizes apply exactly. A wrong plan from a different
  tensor layout is ruled out.
- Speed A/B can use either file.
- Answer checks will differ. The Nail template appends a "terse" system prompt
  after the user's own (`chat_template_kwargs: {"terse": false}` turns it off).
  It also maps `reasoning_effort: "medium"` to `high`. Run `answers_generic.py`
  and the README quality checks with our unsloth file, or with `terse: false`.

## 3. The failed allocation: the QSA indexer TOP_K scratch in `prealloc_x`

Qwen4 hparams (GGUF): 10 full-attention layers (every 4th) plus the MTP layer,
`head_count_kv = 2`, K/V heads of 256. The indexer has 4 heads of 128,
`top_k = 2048`, and compress ratio 4.

- **The KV buffers are too small to match.** f8 K or V of one layer is 512 B per
  cell, so 37.7 MB at 73.7K cells. The f16 preconvert is 75.5 MB, and it is off
  for sparse prefill anyway. None of these is 151 MB.
- **The indexer is the match.** In prefill with ubatch > `LLAMA_QSA_CHUNK` (default
  1024), `build_qsa_sel_range` runs `ggml_top_k(score, n_top_pool)` on
  `score = [n_pool, nt]`, with `n_top_pool = 2048/4 = 512` and `nt = 1024`.
  `ggml_vk_topk` (`vk_ops.inc`) takes the tournament path for k = 512:
  `k_min_pipeline = 10 < num_topk_pipelines = 11`, workgroup 1024. Its first pass
  keeps `num_dst = floor(n_pool/1024)*512 + min(512, n_pool % 1024)` elements per
  row. It reserves a double buffer of ivec2 in `prealloc_x`:
  `x_sz = num_dst * nrows * 8 * 2`.

For the 71,601-token prompt: `n_kv` = 71,680 (padded to 256), `n_pool` = 17,920,
`num_dst` = 17*512 + 512 = 9,216, `x_sz` = 9,216 * 1,024 * 16 = **150,994,944**.

This buffer grows with the KV length, about 2 KiB per KV cell at 1024 rows. It
does not depend on the KV type. It is the same for ubatch 1024 and 4096, because
the chunk caps the rows at 1024. Ubatch 512 halves it:

| KV cells (prompt) | `prealloc_x` for TOP_K, ub >= 1024 | ub 512 |
| --- | --- | --- |
| 65,536 (his 65K runs) | 128 MiB | 64 MiB |
| 71,680 (the OOM) | **144 MiB** | 72 MiB |
| 98,304 (`serve.ps1` default context) | 192 MiB | 96 MiB |
| 108,544 (his longest agent prompt) | 216 MiB | 108 MiB |
| 131,072 (his `-c`) | 256 MiB | 128 MiB |

This also explains why his ub-512 profile ran to 115K: at 512 rows the buffer
never got past 108 MiB.

`prealloc_x` is grown lazily in `ggml_vk_preallocate_buffers` (`vk_graph.inc`) on
the first op that needs more. Graph reserve, `-fit`, and the `serve.ps1` plan
never see it. The create path is `ggml_vk_create_buffer_device_tagged`, which
prints the reported message and rethrows. Nothing catches it on this path, so the
decode fails and the server answers 500. The `kv_prefetch_stage` path, by contrast,
catches its own failure and falls back.

The old `prealloc_x` was freed before the failed create. For n_kv 67,584 it held
142.6 MiB, so the device had less than ~8 MiB of slack left at the end of that
prefill. Something other than the scratch had already filled the margin.

## 4. Other buffers that grow with context, and the plan's margin

Lazy, per device, depending on n_kv. None of them is in the reserve:

- **`prealloc_x`, the indexer TOP_K scratch:** about 2 KiB per cell (§3).
- **`prealloc_fa_k16/_v16` as the synchronous host-KV stage (D158):**
  `ggml_nbytes(k)` + `ggml_nbytes(v)` of one layer. That is 1 KiB per cell with f8
  and about 0.56 KiB with q4_0. Used only when the transfer-queue prefetch did not
  take the layer.
- **`kv_prefetch_stage` K + V:** the same size, in 16 MiB steps. It degrades
  gracefully when the allocation fails.

The one-card branch of `serve.ps1` budgets
`fixed = dense + L*S + 37 + ctxK*idx + 2950`, then keeps `400` MiB free. Only the
indexer cache term scales with the context. The 2950 constant was calibrated at the
98K default. At 131K the TOP_K scratch alone needs +64 MiB more than at 98K, and
the stages need about +32 MiB each. That fits in the 400 MiB margin only if nothing
else takes VRAM after the start.

So the likeliest story, still to be confirmed (§6):

- he ran 131K, a context above the calibrated default;
- something else held VRAM on the same card: the display, the browser UI he was
  using, or the client;
- the lazy buffers then grew past the margin.

If he used upstream `-fit` instead of `serve.ps1`, the same buffers are invisible
there too.

His RAM side, if `serve.ps1` planned it: `pinCap = 0.44*RAM - ctxK*10` comes to
about 13.1 GB at 131K on 32 GiB. That holds 28 expert layers in RAM, so with 10-11
layers in VRAM, 1-2 expert layers would be read from disk. Our 64 GB machine never
gets there.

## 5. After the OOM, the server may stay broken (hypothesis)

`ggml_vk_preallocate_buffers` resets `prealloc_x` before the create, and the create
throws. That leaves `prealloc_x == nullptr` and `prealloc_size_x` at the new 144 MiB.
At the next graph start `ggml_vk_preallocate_buffers(ctx, nullptr)` runs whenever
`prealloc_size_add_rms_partials` is set (`vk_backend_execution.inc` ~L2705). It
sees `prealloc_x == nullptr` and tries 144 MiB again, before any op of the new
request.

If the VRAM is still full, every request fails, short ones included, until the
server restarts. His client's retry loop would then be the server's state, not
only the client's policy. Check this with a short request right after a reproduced
OOM.

## 6. Next steps (main agent)

No GPU work has been done for this note. The driver-safety rules of `AGENTS.md`
apply.

1. **Reproduce on one card**, the x8 card of the README "1 card" rows:
   - set `$env:GGML_VK_MEM_REPORT = '1'` in the shell, then run
     `.\serve.ps1 q4 -ModelPath models\Nail-Qwen4-35B-A3B\UD-Q4_K_M\Nail-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -Ctx 131072 -Devices <x8 card>`;
     `serve.ps1` copies its own env vars but leaves this one alone;
   - send one prompt of >= 72K tokens. The L4 level (94K prompt at 131K context)
     passes through it.
   - Expected in the log: `alloc +128 MiB ... prealloc_x` near 65K, then `+144 MiB`
     near 71.6K, and so on.
   - Record the free VRAM that `serve.ps1` prints at start, and the peak
     device-local total from the `GGML_VK_MEM_REPORT` lines. Compare both with the
     plan.
   - Without a desktop on that card it may not OOM. Then the result is the measured
     margin, and the OOM can be provoked by occupying a known amount of VRAM
     before the start.
2. **Recovery:** after a reproduced OOM, send a 100-token request. Does it succeed?
   This tests §5.
3. **Options for the fix**, to be decided with the user, nothing chosen:
   - (a) size the lazy scratch for `n_ctx` at load, so an OOM moves to startup and
     the plan sees it;
   - (b) add the context-dependent lazy buffers to the one-card `fixed` term of
     `serve.ps1`/`serve.sh`: about 2 KiB per cell for TOP_K at 1024 rows, plus the
     KV stages;
   - (c) route the indexer TOP_K through the radix select. `pipeline_topk_radix_f32`
     needs no `prealloc_x`; measure the prefill cost first;
   - (d) make the failure recoverable: restore `prealloc_size_x`, or keep the old
     buffer until the new one exists. Map a device OOM during prefill to an error
     that clients do not retry.
4. **Points of the report worth a line in the reply once measured:**
   - His decode at 75-85 t/s is above our one-card Q4 rows (71-74). Our likely
     reading: his link (AM5, probably PCIe 5.0 x16) against our x8 card, since
     expert-cache misses cost link speed (D159).
   - Ub 512 cost 2.4x prefill and gave nothing for decode.
   - f8 and q4_0 KV ran at the same speed. q4_0 KV quality for Qwen4 is not in the
     D171 table.

Artifacts: `build_logs/nail-report/` (`gguf_meta.py`, a pure-Python GGUF reader
without numpy; `unsloth_q4_shard1.txt`; `verify.txt`; `unsloth_shard2.sha256`).

## 7. Runs and fixes (main agent, 2026-12-17)

Setup: `build-vulkan-gcc16` (its Vulkan code is the reporter's `876af67a0`; only
the ROCm PLE order changed since). One card, `Vulkan0` (the x8 card with the
desktop, 15,419 MiB free at start, 173 MiB held by others). The plan is
`serve.ps1 q4 -Ctx 131072 -Devices Vulkan0` with the Nail file: f8 KV in RAM,
b/ub 4096, 11 expert layers in VRAM, 29 in RAM. Peak = the device-local peak of
the process from the memory breakdown (`GGML_VK_MEM_REPORT=1`). Scripts:
`build_logs/nail-report/repro.ps1` (the plan from `serve.ps1 -DryRun`, port 8090
because 8080 is taken on this PC) and `repro.py` (requests on one server); logs in
`build_logs/nail-report/runs/<name>/`.

### 7.1 Reproduction: §3 holds, but this PC spills instead of failing

`base_74k`: a 71,526-token prompt (his was 71,601) passed at 2386 t/s. `prealloc_x`
grew by 8 MiB per ubatch to **144 MiB**, as §3 predicts. The peak was **15,334 MiB**
with 15,419 free: 85 MiB of slack, where the plan meant to keep 400. At the end of
the prompt the lazy buffers held prealloc_x 144, kv_prefetch_stage 96,
kv_pool_cache 83, fa_k16/v16 35 + 35, prealloc_y 8, split_k 4 MiB.

Moving more expert layers into VRAM (`LLAMA_VK_EXPERTS_HOST` with fewer layers)
did not give an OOM here:

| VRAM layers | Peak MiB | Prompt t/s | Result |
| --- | --- | --- | --- |
| 11 (plan) | 15,334 | 2386 | ok |
| 13 | 16,030 | 2129 | ok |
| 14 | 16,378 | 1748 | ok |
| 15 | 16,726 | 1859 | ok |

Past the 16,304 MiB of the card, WDDM moves memory to the shared segment and
prompt reading slows down. The shared segment is half of the RAM: 32 GiB here and
16 GiB on his 32 GiB machine. His plan pins about 13 GB of experts plus 1.3 GB of KV
there. **Likely reading** (not tested): on his machine the spill had nowhere to
go, so the same overrun was an `ErrorOutOfDeviceMemory`, while on ours it costs
speed.

### 7.2 §5 confirmed: one failure broke the server until restart

`GGML_VK_PREALLOC_FAIL_MIB=<n>` (new, a test hook) makes every lazy scratch
request above n MiB fail as out of device memory. With the tournament path forced
and n = 100, sequence 74K, short, short, 74K, short:

- **before the fix** (`inject_old`): all five requests got HTTP 500 "Compute error.".
  Each later graph failed at its start on the stale 105 MiB `prealloc_x` request,
  the 30-token ones included.
- **after the fix** (`inject_fix`): the long ones fail (the limit stays), and every
  short one answers "OK" (200).

### 7.3 Fixes (Vulkan backend)

1. **TOP_K: radix-select for k >= 256 over >= 64 rows** (`ggml_vk_topk`, `vk_ops.inc`).
   That is the indexer in prefill. Radix needs no `prealloc_x`, so the 2 KiB per KV
   cell is gone. It is also faster. `test-backend-ops perf -o TOP_K` on Vulkan0,
   k = 512, tournament vs radix in us (new cases in `test-backend-ops.cpp`):

   | n_pool x rows | 1 | 16 | 32 | 64 | 128 | 512 | 1024 |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | 8192 (32K) | 11.0 / 6.7 | 14.0 / 6.6 | 21.5 / 6.7 | 61.4 / 6.9 | 98.4 / 12.0 | 283 / 42 | 570 / 79 |
   | 17920 (72K) | **17.9 / 72.2** | 35.5 / 85.5 | 78.7 / 86.1 | 100 / 85 | 206 / 27 | 734 / 108 | **1464 / 196** |
   | 32768 (131K) | **17.9 / 80.1** | 68.7 / 112 | 102 / 110 | 161 / 32 | 310 / 74 | 1248 / 183 | **2514 / 466** |

   Few long rows (decode, draft verify) stay on the tournament, which is 4x faster
   there. Its scratch at up to 63 rows is at most 16 MiB at 131K. Over all TOP_K
   perf cases (`perf_topk_all.txt`), radix lost only where k < 256 or rows < 64. With radix forced,
   `test-backend-ops test -o TOP_K` passes 474/474. `GGML_VK_TOPK_PATH=radix|tournament`
   forces a path.
2. **A failed scratch growth fails only its graph** (`ggml_vk_prealloc_create`,
   `vk_graph.inc`): the size request is dropped and the error is logged
   ("out of device memory growing the scratch buffer ..."), then rethrown. §7.2.
3. **The graph reorder no longer hoists the next QSA slice's indexer**
   (`ggml_vk_graph_optimize`, slices of > 64 rows only). The compute buffer at
   131K and ub 4096 shrinks from 2205 to **1948 MiB**
   (`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1`: 1852). A/B, 2 runs each, at a 71.5K prompt:
   prompt 2525 / 2520 against 2519 / 2518 t/s, decode at 71K 64.3 / 65.8 against
   65.9 / 65.6, at a short prompt 77.8 / 80.1 against 80.3 / 80.3 (the first run of
   the session was low on both sides). Decode graphs are unchanged.

### 7.4 After the fixes

| Context, prompt | Prompt t/s | Decode t/s | Peak MiB | Plan MiB |
| --- | --- | --- | --- | --- |
| 131K, 71,526 (before) | 2386 | 56.8 (16 tok) | 15,334 | 14,938 |
| 131K, 71,526 | **2518-2525** (+5.5%) | 64.3-65.8 (128 tok) | - | 14,938 |
| 131K, 116,428 (fixes 1-2) | 2371 | 55.3 (16 tok) | 15,263 | 14,938 |
| 131K, 124,231 | 2355 | 55.7 (16 tok) | **15,018** | 14,938 |
| 98K, 96,860 | 2449 | 56.9 (16 tok) | 14,878 | 14,853 |

Answers (`readme_run.ps1 -Preset q4 -Devices Vulkan0 -Levels '1,3'`, unsloth file):
L1 2807 / 71.7, L3 2608 / 68.5, early and middle record 4/4. `test-backend-ops`
TOP_K 474/474, TOP_K_MASK 38/38, LIGHTNING_INDEXER 300/300.

The 74K answer text changed with fix 1 ("The provided context is a structured
log..." against "The context consists of..."). The indexer score is a sum of
ReLUs, so many pools score exactly 0, and the two algorithms break those ties
differently. Both pick a correct top-k set.

### 7.5 What was left after 7.3 (closed in 7.6 unless noted)

- **The plan margin.** With fixes 1-3 the peaks matched the plan within 25-80 MiB
  at 98K and 131K. About 200 MiB of the 400 that `serve.ps1` keeps is driver memory
  (dedicated counter against our peak). With the old binary at 131K the peak would
  overrun the plan by ~0.6 GB.
- **The re-reserve on odd ubatches.** At 98K the last ubatches (2652 and 4092
  tokens) made the allocator reserve the compute buffer again, in ~1 GiB pieces:
  1514 MiB → 2034 MiB. That was the peak of the 98K row. The compute buffer also
  grew ~16 MiB per 1K of context at ub 4096.
- **The error the client sees** was HTTP 500 "Compute error.".
- **ROCm** has its own TOP_K.
- **Reply to the reporter** (still open): the cause (the indexer TOP_K scratch,
  2 KiB per KV cell, outside the plan), the fix, and the stuck server. Ask him to
  update and rerun f8 b/ub 4096 at 131K. Add the §6.4 points: decode vs link speed,
  ub 512, and q4_0 KV quality not measured.

### 7.6 Second round (same day)

`GGML_ALLOC_TRACE_MIB=<n>` (new, `ggml-alloc.c`) logs each graph reserve and each
allocation and free of a tensor of n MiB or more. `build_logs/nail-report/alloc_trace.py`
prints the large tensors alive at the peak of every reserve.

What the compute buffer holds at its peak (one card, ub 4096, tensors >= 16 MiB):

- **98K:** the GDN activations of the ubatch (a CONCAT of 128 MiB and MULs of
  [4096, 8192] f32), plus the pool mask `[n_pool, 4096]` f16 of 192 MiB. That is
  993 MiB of large tensors in 1514 MiB. Apart from the pool mask, none of it
  depends on the context.
- **131K:** the QSA slice: pool mask 256, slice mask `[n_kv, 1024]` f16 256, scores
  128 MiB. That is 977 MiB of large tensors in 1914 MiB.
- **The 4092-token re-reserve at 98K:** only 509 MiB of large tensors were alive at
  its peak, yet the two 1 GiB chunks held 1010 + 1024 MiB. Fragmentation across
  chunks.

Fixes:

4. **One chunk for Vulkan compute buffers.** Vulkan reports its 1 GiB weight
   batching (`suballocation_block_size`) as `get_max_size`, and ggml-alloc used it
   as the chunk limit. The backend now answers the new proc
   `ggml_backend_buft_compute_max_chunk` with the device limit,
   min(maxBufferSize, maxMemoryAllocationSize). ggml-alloc takes it for compute
   buffers. Weights are still loaded in 1 GiB buffers.
   `GGML_VK_COMPUTE_SINGLE_CHUNK=0` restores the old chunks.
   - At 98K the 4092 graph fits in 1490 MiB and the prompt runs on one 1514 MiB
     buffer. The peak went from 14,878 to **14,441 MiB**.
   - At 131K the buffer went from 1948 to 1914 MiB.
   - At 160K (2332 MiB) the buffer is split again: this driver allows ~2 GiB per
     allocation.
   - Two cards, L1, 2 pairs (chunks of 1 GiB / one chunk): prompt 4837, 4825 /
     4830, 4818 t/s; decode 105.15, 104.77 / 104.60, 104.92 t/s. Answers 2/2 and the
     same hashes `84148edf,e8f95fda,745da65c`.
5. **An OOM in a graph is GGML_STATUS_ALLOC_FAILED, not an exception.** The fix is
   in `ggml_backend_vk_graph_compute`. `llama_decode` then removes the ubatch's
   positions from the memory module and returns -2. The exception had skipped that
   cleanup and returned -3. A capture cut short is retired. Other errors (a lost
   device) still throw. The server answers -2 with "Out of device memory while
   processing this batch... Free GPU memory, or restart with a smaller context
   (-c) or ubatch (-ub); shorter requests can still run." (HTTP 500).
   `inject_status`: both long requests get that message
   (`removing memory module entries ... pos = [49152, +inf)`), and both short ones
   answer "OK".
6. **The one-card plan gets a context term above 128K** (`serve.ps1`, `serve.sh`):
   `+ 14 * max(0, ctxK - 128)` MiB. Measured peak minus the old plan (Q4, Vulkan0):
   98K −412, 131K −39..+45, 160K +448 MiB. The compute buffer and the lazy KV stages
   grow ~14 MiB per 1K of context beyond the indexer cache, and up to 128K the 2950
   constant covers that.
   - The plans: 64K, 98K and 131K keep 11 VRAM layers, 160K goes 10 → 9, 200K 10 → 7
     (`build_logs/nail-report/test_serve_awk.sh` checks that `serve.sh` gives the
     same).
   - A first try started the term at 96K, which gave 9 layers at 131K: prompt
     2316 / 2318 against 2345 / 2346 t/s with 11, decode 63.4 / 64.7 against
     66.2 / 66.1. Not kept.

**ROCm TOP_K** has no such scratch. The indexer slices take `top_k_radix_row`
(one launch per row, no pool memory). The multi-row radix bounds its histograms
at 64 MB.

After all six fixes: one card, plan at 98K: L1 2804 / 73.2, L3 2602 / 69.7, answers
4/4. TOP_K 474/474, TOP_K_MASK 38/38, LIGHTNING_INDEXER 300/300, FLASH_ATTN_EXT
4333/4333.

Still open (moved to [DEFERRED.md](../../../DEFERRED.md) §3):

- **The pool mask.** It is `[n_pool, n_ubatch]` f16, built on the host and alive for
  the whole graph: 256 MiB at 131K, 320 at 160K. A per-token visible-pool count in
  the indexer would remove it. That needs an op change on every backend.
- **Past ~2 GiB** (160K at ub 4096) the compute buffer is two chunks again.

### 7.7 Close-out

- **Pushed on their own.** The local `master` carried the unpushed R172/R173 ROCm
  commits (the rule is to push them only once ROCm parity is closed), so the V174
  commits were cherry-picked onto `origin/master` (`876af67a0`), built there as a
  Vulkan profile and pushed. None of the ROCm commits touch `ggml-vulkan`,
  `ggml-alloc.c`, `tools/server` or `serve.sh`; the cherry-picks only met the R172
  TOP_K perf cases in `test-backend-ops.cpp` (kept with them, they are test cases)
  and the R173 ROCm device order in `serve.ps1` (another part of the file). Local
  `master` then merged `origin/master`, so the later ROCm push stays a fast-forward.
- **Reply to the reporter:** the cause (the indexer TOP_K scratch, 2 KiB per KV
  cell, outside the plan; his 150,994,944 bytes are its 144 MiB at 71.5K), the stuck
  server after the first failure, the six fixes, our numbers after them, a request
  to update and rerun f8 b/ub 4096 at 131K, and the §6.4 points: decode against link
  speed (a reading, not measured), ub 512 costing prefill, q4_0 KV quality not
  measured for Qwen4.
