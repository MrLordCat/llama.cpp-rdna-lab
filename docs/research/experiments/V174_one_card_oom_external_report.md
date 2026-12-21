# V174: one-card Qwen4 OOM at a 71.6K prompt - the first external report

Backend: Vulkan. Opened 2026-12-17 from
[Discussion #2](https://github.com/MrLordCat/llama.cpp-rdna-lab/discussions/2)
(`guilhermeotb`, "Field report: RX 9070 XT Vulkan benchmarks with Nail-Qwen4-35B-A3B").

Status: **third round done 2026-12-20 (§10): fixes 4-7 of §8.4 made and tested with
hooks (reserve ladder, host side of `pinCap`, margin with other processes, no BAR for the
host compute buffer); the QSA pool mask is a range now (-354 MiB prompt buffer at 131K,
bit-identical texts on Vulkan and ROCm); the one-card plan was refitted and run at 160K
and 200K.** Second round, 2026-12-20 (§9): both failures of the retest reproduced
with test hooks; fixes 1-3 of §8.4 made (one-card plan keeps the prompt buffer, disk
staging sized once and no abort, a failed reserve returns the out-of-memory error).
Reopened 2026-12-19: the reporter's retest passed the old OOM but hit two
other allocation failures in a long agent session (§8: analysis and fix candidates).
First round, closed 2026-12-17: §3 and §5 confirmed on the GPU; six fixes (§7.3,
§7.6): Vulkan backend, ggml-alloc, server error, one-card plan. Pushed (§7.7); the
two items left open are in [DEFERRED.md](../../../DEFERRED.md) §3.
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

## 8. Second report (2026-12-19): analysis and fix candidates

Code reading and arithmetic only. The GPUs were busy with the R173 lane, so nothing
here has been run. Each point says whether it is read from the code, a size match,
or a guess. Line numbers are those of the local `master` on 2026-12-19.

### 8.1 What he ran

`.\serve.ps1 q4 -Ctx 131072 -Devices Vulkan0` with the Nail file, plus `-Extra` with
f8 KV and b/ub 4096 (both are already the plan's values). So `serve.ps1` made the
plan, which §1 did not know. The link is PCIe 5.0 x16 (CPU-Z).

| Run | Result |
| --- | --- |
| one 71,530-token prompt | **ok**, 2636 t/s, peak VRAM 13,070 MiB, 16 tokens |
| agent session, 1 h 36 min | contexts up to 112,801 tokens; a 48,909-token prefill at 2605 t/s, decode 71.84 t/s |
| **failure A**, a prompt of ~61.6K in an agent session | `failed to allocate compute pp buffers`, 2,006,541,572 bytes, HTTP 500. 33 failed tasks: the first at 61,608 tokens, the retries at 4,096. `/health` stayed 200 |
| **failure B**, after a restart, a 438-token prompt | the prompt finished; the pinned import failed, 322.8 MiB fell back to VRAM, a 116 MiB disk-tier staging buffer failed, the process ended |

The §3 allocation is gone: 71.5K and 112K contexts passed.

### 8.2 Failure A: the prompt buffer is given back and cannot be taken again

**The size is expected** (size match). 2,006,541,572 bytes are 1913.6 MiB, the
1914 MiB that §7.6 measured for 131K at ub 4096.

**Why it is allocated in mid-session** (code):

- `LLAMA_TG_DROP_PP_SCHED` is on by default with `-np 1`. After a prompt,
  `sched_release_inactive_pp()` frees the PP scheduler with its buffers.
- The first batch wider than the decode scheduler calls `sched_reserve()` again
  (`llama-context.cpp` ~L2790). Every agent turn therefore asks for 1.9 GB anew.
- During decode that memory belongs to nobody. A desktop, a browser or the driver can
  take it, and the next prompt then fails.
- The reserve always uses `min(n_ctx, n_ubatch)` tokens over the full KV (~L821),
  whatever the batch holds. A 438-token turn also needs 1.9 GB.

**61,608 and then 4,096** (code; answers his question). Both are the first batch of
their request. The first request resumed a cached prefix and only added a suffix.
After the error the server clears the slot (`slot.prompt_clear`), so each retry starts
from zero and fails on its first 4,096 tokens. It did not get further.

**Fix 5 (§7.6) does not cover this path** (code). `sched_reserve()` throws
`std::runtime_error`, and `llama_decode` turns that into -3. The client gets "Compute
error.", not the out-of-memory text. That text also says "shorter requests can still
run", which is wrong here: anything wider than the decode scheduler needs the full
buffer.

**What took the memory is unknown.** The peak of 13,070 MiB suggests 5-6 expert layers
in VRAM (plan peaks 12,857 / 13,204), so about 13.3-13.9 GB were free at the start,
against 15.4 here. That would put ~1.5-2 GB of other processes on the card. The plan
keeps a fixed 400 MiB for their growth. The two-card branch already scales its margin
with `others`; the one-card branch does not. Two more candidates:

- the driver keeps about one freed cycle mapped (+230 MiB in D169 §10, two cards; the
  one-card plan was not measured, and its cycle is 1.9 GB);
- fix 4 made the buffer a single 1.9 GB allocation, where it used to be ~1 GiB pieces.
  `GGML_VK_COMPUTE_SINGLE_CHUNK=0` tests that.

### 8.3 Failure B: GPU-visible system memory runs out, and the disk tier aborts

**The 116 MiB buffer** (size match) is the decode staging of the disk tier: 64 experts
(`GGML_VK_EXPERT_IDS_MAX`) of 256 in a 464 MiB layer. Layers 8-31 have that size. From
layer 32 on it is 140.5 MiB, and the old buffer lives until the next synchronize, so
growth briefly holds 257 MiB.

**Why the process ends** (code). `ggml_vk_disk_create_buffer` calls `GGML_ABORT` when
the allocation fails (`vk_disk.inc` ~L754). Fix 5 cannot catch an abort. The buffer is
created on the first decode step with a disk layer, which is why the prompt finished and
generation never started.

**The 322.8 MiB** are most likely the host compute buffer of the PP scheduler: the pool
mask `[32768, 4096]` f16 is 256 MiB, the token and PLE embeddings are 32 + 32 MiB, and
the rest is small inputs. It is freed and imported again on every turn, like the VRAM
buffer. When the import fails, `ggml_vk_host_malloc` takes the BAR window, so a host
buffer uses VRAM on a card that is already short.

**The budget.** Windows gives the GPU about half of the RAM (D160: 14.4 of 29.7 GB). The
plan pins `0.44 * RAM`, counting experts and KV only:

| On 32 GB (31,900 MiB visible assumed) | MiB |
| --- | --- |
| 27 expert layers + KV at 131K (the plan) | 13,673 |
| host compute buffer | 323 |
| disk ring, 2 x 192 or 2 x 224 | 384-448 |
| disk decode staging | 116-257 |
| **sum** | **14,496-14,701** |
| limit, scaled from D160 | ~15,470 |

820-1030 MiB are not in the plan. The sum still fits on paper with ~0.8-1.0 GB to
spare, so something else was using the budget too: other processes, little free RAM, or
memory of the old process. **This note does not explain that part.**

### 8.4 Fix candidates

Nothing is chosen. The order is value against risk.

| # | Change | Where | Fixes | Risk, what to measure |
| --- | --- | --- | --- | --- |
| 1 | One-card plan sets `LLAMA_TG_DROP_PP_SCHED=0` | `serve.ps1`, `serve.sh` | A, and the re-import in B | PP and TG schedulers already coexist during a prompt, so the peak should not rise. Decode speed with the buffer held. ROCm got much slower with it (R173), so Vulkan only |
| 2 | Disk staging: allocate the largest size at load; on failure throw `vk::OutOfDeviceMemoryError` instead of `GGML_ABORT` | `vk_disk.inc`, `vk_dispatch.inc` ~L2266 | B: the server survives, or fails at start with a clear message | Check that fix 5 catches it and that no disk job stays queued |
| 3 | A failed PP reserve returns -2 and leaves the context usable | `llama-context.cpp` `decode()`, server text | A: the right message | `sched_need_reserve` is cleared before the throw; set it again. Correct the "shorter requests" sentence |
| 4 | Reserve ladder: on failure retry at ub 2048, 1024, 512 and run the batch at that size | `sched_reserve()` ~L821, `init_batch` ~L2808 | A: a slower prompt instead of an error | Use a separate effective ubatch; `llama_n_ubatch()` is also read by the server and the drafter. The QSA slice stays at 1024 rows, so the buffer does not halve. Measure the sizes |
| 5 | Host part of the plan: subtract the host compute buffer, ring and staging from `pinCap` when layers go to disk | `serve.ps1`, `serve.sh` | B | Costs 2-3 RAM layers on 32 GB, which then read from disk |
| 6 | One-card VRAM margin grows with `others` | `serve.ps1`, `serve.sh` | A on a card with a desktop | Up to 1-2 VRAM layers |
| 7 | Host compute buffer: after a failed import use plain RAM, not the BAR window | `vk_transfer.inc`, `vk_backend_buffers.inc` L251 | B | Slower uploads. KV and experts must keep a GPU-visible type, so only for the shared host type |

Suggested first batch: 1, 2, 3. Then 5 and 6 with measured numbers, and 4 as the safety
net. Retiring the pool mask (DEFERRED §3) would take 256 MiB off both buffers.

### 8.5 Runs for the main agent

When the cards are free, one card, `serve.ps1 q4 -Ctx 131072 -Devices Vulkan0`,
`GGML_VK_MEM_REPORT=1`:

1. **Agent shape:** long prompt, 200 tokens of decode, short turn, repeated 5-10 times.
   §7 used one or a few requests. Record the device-local peak of each turn and the OS
   dedicated counter (memory counters only, no engine counters).
2. **Reproduce A:** occupy VRAM during decode, then send a 400-token turn. Expect the
   1.9 GB request and HTTP 500. This PC may spill instead (§7.1). In that case add a
   test hook for the compute buffer like `GGML_VK_PREALLOC_FAIL_MIB`, which only covers
   the lazy scratch.
3. **Candidate 1:** the same loop with `LLAMA_TG_DROP_PP_SCHED=0`, two pairs: peak,
   prompt and decode t/s, time to first token of the short turn.
4. **Reproduce B:** force a 32 GB plan (27 RAM layers, 7 on disk) through
   `LLAMA_VK_EXPERTS_HOST` / `_DISK` and log the host allocations. The abort itself
   needs a fail hook in `ggml_vk_disk_create_buffer`.

### 8.6 What to ask the reporter

- The server log from the `serve.ps1` plan lines to the first error, for both failures.
- Task Manager, GPU page, at the failure: dedicated and shared GPU memory. Also free RAM
  and what else runs on the card (monitor, browser).
- A run with `$env:LLAMA_TG_DROP_PP_SCHED='0'` and `$env:GGML_VK_MEM_REPORT='1'` set
  before `serve.ps1`; the script leaves both alone. It tests candidate 1 on his machine.
  It has not been tried here on one card, so offer it as an experiment, not as the fix.
- If that fails too: `-Ctx 98304`, which lowers the compute buffer to about 1.5 GB
  (§7.6) and the pinned KV by 320 MiB.

## 9. Second round: runs and fixes (main agent, 2026-12-20)

One card (Vulkan0, RX 9070 XT, 104 MiB held by other processes), stock clocks,
`serve.ps1 q4 -Ctx 131072 -Devices Vulkan0` with the Nail file. The plan: experts of 11
layers in VRAM and 29 in RAM, f8 KV with 10 KV layers in RAM, ngram off, b/ub 4096.
`GGML_VK_MEM_REPORT=1`.

Harness in `build_logs/nail-report`:

- `repro.py` has an agent mode: one conversation with `cache_prompt`, so each turn
  prefills only its new part.
- `agent_sum.py` prints one row per request: TTFT, prefill and decode t/s, the OS
  dedicated peak, and the backend's own count from the request's part of the log.
- `memwatch_epoch.ps1` samples the OS memory counters (memory only) with epoch times.
- `hashes.py` hashes the answers.

### 9.1 Agent loop (§8.5 run 1, candidate 1 A/B)

The loop: a 58K-token first prompt, then seven turns (six of 453 tokens, one of 7.7K).
Every request answers in up to 200 tokens. The runs went base 1, keep 1, keep 2,
base 2 ("keep" = `LLAMA_TG_DROP_PP_SCHED=0`):

| | base 1 | base 2 | keep 1 | keep 2 |
| --- | ---: | ---: | ---: | ---: |
| 58K prompt, t/s | 2576 | 2688 | 2704 | 2699 |
| 453-token turns, time to first token, ms | 1274-1291 | 1255-1276 | 1152-1160 | 1139-1147 |
| 7.7K turn, t/s | 2339 | 2345 | 2447 | 2448 |
| decode, mean of the 8 answers, t/s | 68.66 | 69.91 | 69.81 | 69.94 |
| OS dedicated peak, MB | 14,586 | 14,586 | 14,585 | 14,585 |
| OS dedicated before the first request, MB | 9,660 | 9,660 | 10,970 | 10,972 |
| prompt buffer allocations (+1306 MiB device / +323 MiB host import) | 9 / 9 | | 1 / 1 | |

- **The 131K prompt buffer is 1306 MiB on the current master**; the report had 1914. The
  likely cause is c28352c95 (R173 §3s), where the Qwen4 QSA slices of all layers share
  one view of the pool mask. Not bisected.
- **By default the buffer is allocated again on every turn.** The host compute buffer
  (323 MiB, imported) is too; it is the one that fell back to the BAR in failure B.
  With the buffer kept, both are allocated once, at load.
- **Keeping it costs no peak.** A prompt holds both schedulers either way. The difference
  shows only between turns: 1.3 GB more held during decode.
- **A turn starts 0.12 s sooner** (−9%; the re-reserve). The 7.7K turn is 4.5% faster,
  decode is equal (base 1, the first run after the build, was the slowest in
  everything), and the 8 answers are the same in all four runs (`5b61ec0f` …
  `4bf05989`).

### 9.2 Failure A with a test hook

This PC spills instead of failing (§7.1), so I added a test hook:

- `GGML_VK_ALLOC_FAIL_MIB=<n>` makes ggml device buffers of n MiB or more fail.
- `GGML_VK_ALLOC_FAIL_FILE=<path>` arms it only while that file exists. The `repro.py`
  items `failon` / `failoff` create and remove the file.
- n = 1200 hits only the 1306 MiB prompt buffer. The weights are 1 GiB buffers, and
  the file does not exist at load anyway.

Sequence: 58K, turn, `failon`, turn, retry, `failoff`, retry, turn, `/health`.

| Step | default (buffer freed) | `LLAMA_TG_DROP_PP_SCHED=0` |
| --- | --- | --- |
| first turn while armed | HTTP 500 "Out of device memory ..." after 0.14 s | 200 (and two more turns plus a 7.7K one while armed, all 200) |
| retry while armed | 500 again on its first 4,096 tokens (the slot was cleared, the report's 61,608 then 4,096) | |
| after `failoff` | retry 200 (the whole 59K again, 21.6 s), next turn 200 | turn 200 |
| `/health` | 200 | 200 |

The log of the failed turn has `injected allocation failure of 1369735172 bytes`, then
`failed to allocate compute pp buffers; batch of 450 tokens not run, the reserve is
retried on the next call` (fix 3 below). Before fix 3 the same throw came out of
`llama_decode` as -3, "Compute error." (§8.2). That part is read from the code; the old
binary was not rerun.

**With the buffer kept, the hook never fires.** Nothing allocates the prompt buffer after
load, so failure A cannot happen on this path.

**The failed request loses its prompt cache** (`prompt_clear`). A reserve failure happens
before anything is written to the KV, so the server could keep the cache for this case.
It cannot tell this -2 from one in the middle of a batch, so this is left as is.

### 9.3 Failure B with a test hook

A forced disk plan: experts of layers 0-25 in RAM, 26-32 on disk and 33-39 in VRAM. The
decode staging of layers 26-31 is 116 MiB, and layer 32 needs 140.5. Two hooks were
armed from the start: `GGML_VK_DISK_STAGE_FAIL=1` (new) and the flag file.

- **First request, 1950-token prompt.** The prompt ran, but the first graph narrow enough
  for the decode path failed. That graph is the prompt's last 4 tokens, which the server
  sends as their own batch after it checkpoints the context at 1946 tokens. The log:
  `disk tier decode staging: injected allocation failure of 141.0 MiB`, then
  `out of memory while recording a graph of 5708 nodes`, then
  `removing memory module entries for seq_id = 0, pos = [1946, +inf)`. The request got
  HTTP 500 with the out-of-memory text, and **the process stayed up**. Before, this was
  `GGML_ABORT`.
- **Retry while armed:** the same.
- **After `failoff`:** the retry gave 200. `disk tier decode staging: 141.0 MiB` was
  logged once, at the size of the largest disk layer, and no growth followed. Two more
  turns gave 200 (decode 62-67 t/s).

### 9.4 Fixes

1. **The one-card plan keeps the prompt buffer** (`serve.ps1`, `serve.sh`, Vulkan only):
   `LLAMA_TG_DROP_PP_SCHED=0`. Measured in §9.1 and §9.2.
   - The one-card ROCm plan is unchanged: not measured, and ROCm keeps freed VRAM in its
     resource cache (R173 §3l).
   - `test_serve_awk_env.sh` checks that `serve.sh` sets it for Vulkan0 and not for ROCm0.
     `serve.ps1` prints the same plan.
   - §8.6 suggested that the reporter set it himself. The script now does that.
2. **Disk staging is sized once and no longer aborts** (`vk_disk.inc`,
   `vk_backend_buffers.inc`).
   - When the loader registers the disk tensors, the staging each layer needs (64
     experts of each tensor in the device layout) is summed per layer.
   - The staging is created once, at the largest layer's size. Before, it grew at the
     first larger layer and briefly held both buffers (257 MiB).
   - An out-of-memory failure of the creation throws `vk::OutOfDeviceMemoryError`.
     Fix 5 (§7.6) turns that into -2. Other failures still abort.
   - The old buffer is retired only after the new one exists.
3. **A failed reserve returns -2** (`llama-context.cpp`).
   - A compute-buffer failure in `sched_reserve()` throws `llama_sched_alloc_error`.
   - `decode()`, `encode()` and the scheduler switch in `process_ubatch()` catch it.
     They return -2 (or `GGML_STATUS_ALLOC_FAILED`), set `sched_need_reserve` again and
     log the batch size. The next call retries the reserve.
   - At load, the context still fails as before.
   - Server text (`server-context.cpp`): "shorter requests can still run" is gone. It
     now says the server keeps running and the request can be retried; if it fails
     again, free GPU memory or restart with a smaller `-c` or `-ub`.
4. **Test hooks:** `GGML_VK_ALLOC_FAIL_MIB`, `GGML_VK_DISK_STAGE_FAIL` and
   `GGML_VK_ALLOC_FAIL_FILE`, listed in `docs/research/ENV_VARS.md`.

Builds: Vulkan and ROCm `llama-server` both exit 0 (the ROCm build compiles the shared
files of fix 3).

**Open from §8.4** (moved to [DEFERRED.md](../../../DEFERRED.md) §3; all four made on
2026-12-20, §10):

- 4, the reserve ladder.
- 5, the host part of `pinCap`.
- 6, a one-card VRAM margin that grows with `others`.
- 7, the host compute buffer in plain RAM instead of the BAR.

With fixes 1-3, neither failure stops the session or the process any more. The
underlying shortage in B (GPU-visible system memory on 32 GB) is not fixed. Fix 1 only
removes the per-turn re-import of the 323 MiB host buffer. If B comes back, the next step
is fix 5: subtract the host compute buffer, the ring and the staging (~0.8-1.0 GB, §8.3)
from `pinCap`.

## 10. Third round (2026-12-20): the pool mask, fixes 4-7, the plan at 160K-200K

The user asked for every item of [DEFERRED.md](../../../DEFERRED.md). Four of them came from
this note. One card is Vulkan0, the plan is `serve.ps1 q4 -Devices Vulkan0` with 64 GB RAM,
stock voltage. Harness: `build_logs/deferred-1220/` (`onecard.ps1`, `rocm_mask.ps1`) and
`build_logs/nail-report/repro.ps1`.

### 10.1 The QSA pool mask becomes a range

The indexer's mask was f16 `[n_pool, n_tokens]`: 256 MiB at 131K and ub 4096, alive for the
whole graph, in the GPU compute buffer and in the host compute buffer. A token's visible pools
are always one run `[p0, p0 + nv)`. The op therefore takes an i32 `[2, n_tokens]` mask
(begin, count), and keys outside the run get -inf. Nothing is approximated.

- `ggml_lightning_indexer` accepts either mask (`ggml.h`, `ggml.c`). CPU (`ops.cpp`), Vulkan
  (`lightning_indexer.comp`, push constant `m_range`) and ROCm (`lightning-indexer.cu`, all
  three kernels) read both. qwen4exp builds the range (`build_inp_kpool`,
  `set_input_kpool`). `LLAMA_QSA_POOL_MASK_F16=1` brings the f16 mask back.
- `test-backend-ops -o LIGHTNING_INDEXER`, with new range cases (empty, full and random runs,
  1-4 streams, K f32/f16/q8_0/q4_0): Vulkan 396/396 and ROCm 372/372 on each card.
- **Two cards, Q4, Vulkan, 98K plan** (L1 + L3, a reversed pair): the six texts are identical
  and the answers are correct. Prompt +1.2-1.5% (L1 4880 / 4824, L3 5020 / 4952, reversed
  4876 / 4802). Decode is the same (98.55 / 98.42). Peaks are about 50 MiB lower per card.
- **One card, Q4, 131K** (L3):

  | | range | f16 mask |
  | --- | ---: | ---: |
  | prompt compute buffer, reserved | 952 MiB | 1306 MiB |
  | host compute buffer | 66 MiB | 323 MiB |
  | OS peak, dedicated / shared | 14,365 / 15,243 MB | 14,567 / 15,500 MB |
  | prompt / decode t/s | 2800 / 69.2 | 2787 / 69.5 |

  Texts identical, answers correct.
- **160K and 200K** (the old plan, 9 and 7 VRAM layers, L3): the prompt buffer is 1114 and
  1236 MiB, each in one chunk. §7.6 had 1852 + 480 MiB at 160K. The "past 2 GiB" row of
  DEFERRED closes: the buffer is far below the driver's 2 GiB per allocation now.
- **ROCm, two cards, Q4** (L1 + L3, ABBA against the f16 mask): see 10.8.

**The reserve undersizes the real graphs.** In 3 of the 6 one-card runs with the range the
prompt buffer grew during the run (both 131K runs and 200K at a 189K prompt): 952 -> 1106 MiB at 131K with a 64K prompt, and 1236 -> 1425 MiB at 200K with a
189K prompt ("compute buffer size ... does not match expectation"). It did not grow at 160K
(64K and 94K prompts) or at 200K with a 64K prompt. The reserve sizes the indexer for every pool
the cache can hold as new, which a cache edit can need. A real ubatch re-pools only its own few
pools, so its tensors are laid out differently. It is still 200 MiB below the old mask. The
peaks below and in 10.2 include the growth.

### 10.2 The one-card plan at 160K and 200K

With the mask gone, the fixed term of the one-card plan grew too fast with the context
(`+14 MiB per 1K past 128K`). The plan minus the measured peak (L3, old plan) was +573 MiB at
131K, +1006 at 160K and +1344 at 200K. The term is now
`2950 - 1.5 * ctxK + 4 * max(0, ctxK - 128)`, fitted to those peaks (`serve.ps1`, `serve.sh`).

| 64 GB, VRAM expert layers | 131K | 160K | 200K |
| --- | ---: | ---: | ---: |
| Q4, before | 11 | 9 | 7 |
| Q4, now | 11 | 11 | 10 |
| Q6, before | 6 | 5 | 3 |
| Q6, now | 6 | 6 | 5 |

Runs of the new Q4 plan with long prompts, answers checked:

| Context | prompt | prompt / decode t/s | peak, process | peak, OS dedicated | answers |
| --- | ---: | ---: | ---: | ---: | --- |
| 160K, 11 layers | 94,232 (L4) | 2611 / 67.7 | 14,187 MiB | 14,538 MB | 2/2 |
| 200K, 10 layers | 189,224 (L5) | 2394 / 64.8 | 14,412 MiB | 14,817 MB | 2/2 |

The card had 15,419 MiB free and the plan budgets 14,989 of it (margin 430, 10.5). The 200K
run includes the 190 MiB growth of 10.1 and stays 577 MiB under the budget.

### 10.3 Fix 4: the reserve ladder

A prompt reserve that fails for lack of memory now retries at half the ubatch, down to 512,
before it gives up with -2 (`llama-context.cpp`):

- `n_ubatch_run` (new, `llama-context.h`) is the ubatch the prompt scheduler was reserved for.
  `decode()` splits batches at it. Every new prompt reserve starts again from `-ub`.
- It applies to the prompt scheduler only, never below 512 and never below the decode
  scheduler's batch. `encode()` cannot split its batch and goes back to the full ubatch.
- The log says `failed to allocate compute pp buffers at ubatch 4096; retrying at ubatch 2048
  (slower prompt)`. `LLAMA_RESERVE_LADDER=0` turns it off.

Test: the one-card plan at 131K with `LLAMA_TG_DROP_PP_SCHED=1`, so that every prompt
reserves again, and `GGML_VK_ALLOC_FAIL_MIB=900`. The prompt buffer at ub 4096 is 952 MiB,
at 2048 it is 672. Sequence: 58K agent prompt, a turn, `failon`, three turns (400, 7,700 and
400 tokens), `failoff`, a turn, `/health`.

| Step | ladder (default) | `LLAMA_RESERVE_LADDER=0` |
| --- | --- | --- |
| three turns while armed | 200, 200, 200; each logs the retry at 2048; the 7.4K turn takes 5.1 s to its first token | 500 "Out of device memory ..." in 0.1 s, three times |
| after `failoff` | 200, 1.2 s to the first token (cache kept) | 200, but the cache was cleared: the whole 65,487 tokens again, 23.3 s |
| `/health` | 200 | 200 |

On the default one-card plan (fix 1, the buffer kept) the ladder has nothing to do. It
covers user settings that free the buffer and two-card plans that re-reserve.

### 10.4 Fix 5: the host side of `pinCap`

`pinCap = 0.44 * RAM - host KV - 70` (the host compute buffer, now 66 MiB). When layers go
to disk it also subtracts the ring and the decode staging, `448 + 0.31 * E`. On 64 GB nothing
changes. On 32 GB the plans move one or two layers from RAM to disk (`test_serve_plan.sh`,
the awk plan of `serve.sh`):

| 32 GB, VRAM / RAM / disk layers | before | now |
| --- | --- | --- |
| Q4 98K | 11 / 28 / 1 | 11 / 27 / 2 |
| Q4 131K | 11 / 27 / 2 | 11 / 26 / 3 |
| Q4 160K | 9 / 27 / 4 | 11 / 25 / 4 |
| Q4 200K | 7 / 26 / 7 | 10 / 24 / 6 |
| Q6 64K | 6 / 21 / 13 | 6 / 19 / 15 |

Not run on a 32 GB machine (this PC has 64 GB). The second machine of DEFERRED §1 is the place
for it.

### 10.5 Fix 6: the margin grows with other processes

The one-card margin is `400 + others / 4` when other processes hold 64 MiB or more on the card
(`serve.ps1`). This is the quarter the two-card plan already keeps (D168). Here 120 MiB of
others give 430. `serve.sh` keeps 400: Linux has no per-process reading of the card.

### 10.6 Fix 7: no BAR for the host compute buffer

The shared host buffer type (the scheduler's host compute buffer, the output buffer) asks
`ggml_vk_host_malloc` with `no_vram`. If the pinned import fails and the only host-visible
memory left is device-local (the BAR), it throws, and the buffer type falls back to plain RAM
with the warning `... MiB of pinned host memory not available (...); using plain RAM`. KV and
experts in RAM (host-direct) keep their path and their warning.

Test hook `GGML_VK_HOST_PIN_FAIL=1` (new): one card, 131K, L3. Three buffers went to plain RAM
(0.9, 66.4 and 2.1 MiB). Prompt / decode 2805 / 69.17 against 2800 / 69.2 pinned, answers
correct, OS peaks 14,365 / 15,173 MB.

### 10.7 DEFERRED

Deleted from DEFERRED §3: the pool mask (10.1), the compute buffers past 2 GiB (10.1), the
reserve ladder and the margin (10.3, 10.5), and the host side on 32 GB (10.4). The last one is
made but not run on 32 GB; it moved into the R1 row of DEFERRED §1 (the second machine).

### 10.8 ROCm: the range against the f16 mask

Two cards, Q4, the 98K plan of the ROCm binary (`build-rocm102`), L1 + L3 with the answers,
ABBA (`rocm_mask.ps1`):

| | range A | f16 A | f16 B | range B |
| --- | ---: | ---: | ---: | ---: |
| L1 prompt / decode | 5333 / 99.6 | 5299 / 100.7 | 5219 / 100.8 | 5200 / 100.4 |
| L3 prompt / decode | 5095 / 99.9 | 5081 / 100.0 | 5106 / 99.3 | 4946 / 99.9 |
| OS peak, MB per card | 12,988 / 12,606 | 13,176 / 12,657 | 13,176 / 12,657 | 12,988 / 12,606 |

All six texts are identical in all four runs, and the answers are correct. The speed is the
same within the spread of the runs (L1 5266 against 5259; L3 5021 against 5093, where one run
of the range read 4946). The first card peaks 188 MB lower.
