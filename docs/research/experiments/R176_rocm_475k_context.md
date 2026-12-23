# R176: Qwen4 at a 475K context on ROCm with an f8 KV cache (2026-12-22)

## Status

| | |
| --- | --- |
| State | open; section 6 done (sections 9-11). f8 against f16 at 475K: no measurable loss (section 11). ngram-v2 no longer slows turns it does not draft in (section 12) |
| Best result | the `serve.ps1 q4 -Ctx 486400` plan passes the agent bench `lab longctx` (section 10) on both backends. ROCm: 461,568-token fill in 136 s, 8/8 records, 10 turns at 1.0-1.4 s per turn prompt, decode 61-71 t/s (75-77 without ngram), spill 224 MiB. Vulkan: fill 126 s, spill 21 MiB. Section 11: ROCm reads a prompt at 262K of KV 6.4% faster, now 0.8% ahead of Vulkan |
| Open question | the fill at 475K: ROCm 132.6 s against Vulkan 126.0 (5%), though a 262K-deep ubatch is now faster on ROCm; likely the two-card prompt pipeline |
| Next step | the two-card prompt pipeline at long context; a cheap first-token check for long ngram drafts (section 12) |

- Question: can the models run at the 475K context of agent sessions on ROCm with an f8 KV cache, at
  acceptable speed and with no quality loss? The user set the thresholds: decode >= 40 t/s, and the first
  fill of 475K in <= 5 minutes.
- The serve.ps1 plan for 475K is wrong today: 2+ GB spill and 16 minutes to fill.
- Qwen3.8-27B: estimate only (section 7). It cannot reach the thresholds on this machine, wherever its KV
  lives.
- Harness and logs: `build_logs/r176-475k/` (git-ignored), then the repository bench `lab longctx`
  (`build_logs/lab/longctx/`). Code changes: sections 9 and 10.

## 1. Setup

- Two RX 9070 XT, `build-rocm102` at `4a2f4288b`, Qwen4-35B-A3B UD-Q4_K_M. The model's
  `context_length` is 1,048,576, so 475K needs no rope scaling.
- `-c 486400` (475 x 1024), KV `f8_e4m3`, indexer cache `q8_0` (the default with an f8 KV). The
  arguments are the `serve.ps1 q4 -Ctx 486400` plan for the ROCm binary (`-ts 22,20 -b 8192 -ub 1024`,
  everything in VRAM), with the speculative drafts removed so that decode is measured plain.
- `longctx.py`, one server per arm:
  1. **Fill.** A 470,262-token prompt: repository sources (code and docs) with 8 sealed records at
     depths of 1, 10, 22, 35, 50, 65, 80 and 95%. Each record has a rejected draft 45% further on.
     Eight questions follow, answered greedily.
  2. **Agent turn.** The same token ids, plus the answer, plus a 2,625-token user turn, then 256
     greedy tokens.
  3. **Three more turns** of about 1.1K tokens each, 64 tokens out.
  4. **Graceful stop.** GPU memory comes from the OS counters (memory counters only, once a second).
- Quality arms (`--force-file`): every arm gets the same 256 tokens (the f16 arm's answer to the
  turn) after the same 472,949-token context. The top-20 logprobs are read at each position.

## 2. The serve.ps1 plan at 475K spills

| | planned per card | real per card |
| --- | ---: | ---: |
| prompt (PP) compute buffer | 495 | 1874 / 1847 (chunk 1024) |
| decode (TG) compute buffer | in the 157 "that stay" | 314 / 315 |
| KV f8 + indexer q8_0 | 2375 + 631 | 2375 + 631 |

- The process wanted ~17.9 and ~17.4 GB against a 15.4 GB budget. 2.1 GB and 1.3 GB went to shared
  memory from the start: the fill ran at **485 t/s (970 s)**.
- The PP buffer depends on the QSA slice (`LLAMA_QSA_CHUNK`, default 1024):

| | PP buffer per card, MiB |
| --- | ---: |
| chunk 1024 | 1874 / 1847 |
| chunk 512 | 924 / 897 |
| chunk 256 | 686 / 659 |
| ub 512 (chunk 512 in effect) | 890 / 843 |
| chunk 256, ub 512 | 653 / 605 |

- The TG buffer does not depend on the rows it is reserved for: 313 MiB at 1 row, 314 at 16 (Qwen4
  has an MTP layer, so the default is 16), and 358 / 320 at 64 with ngram-v2.

## 3. Runs

Fill: 470,262 tokens. Turn 2: 2,625 new tokens, then 256 out. Turns 3-5: ~1.1K new tokens each.
Peaks are OS counters, card A / card B, dedicated / shared MB. The shared baseline is ~140.

| Arm | fill | needles | turn 2 prompt | turns 3-5 prompt | decode at ~470K | peaks |
| --- | --- | --- | ---: | --- | ---: | --- |
| plan as is (chunk 1024) | 970 s, 485 t/s | 8/8 | 12.3 s | - | 76.9 | 15863/2109, 16124/1304 |
| chunk 256 | **135 s, 3485 t/s** | 8/8 | 17.7 s | - | 76.7 | 15957/473, 15882/233 |
| chunk 256, PP kept | **135 s, 3490 t/s** | 8/8 | **1.58 s** | 0.74, 0.79, **10.0** s | **77.1** | 15957/474, 15860/233 |
| same, card A's KV in RAM, `-ts 24,18` | 321 s, 1464 t/s | 8/8 | 3.97 s | 1.64, 1.77, 4.35 s | 73.4 | 16078/3187, 14233/3084 |
| f16 reference, all KV in RAM | 813 s, 578 t/s | 8/8 | 9.38 s | 3.45, 3.83, 4.72 s | 72.0 | (KV in RAM) |
| chunk 256, PP kept, ub 512 | 146 s, 3212 t/s | 8/8 | - | - | 76.9 | 15993/191, 15385/205 |

- **Chunk 256** brings the fill under the threshold. The output is bitwise the same as chunk 1024
  (tokens and logprobs).
- **PP kept** (`LLAMA_TG_DROP_PP_SCHED=0`). On ROCm the two-card plan lets the server free the PP
  buffer after each prompt and allocate it again for the next one. Next to a full card that re-reserve
  made turn 2 take 17.7 s. Kept, turn 2 takes 1.58 s.
- **Still at the budget.** With both settings, the exit breakdown shows card A at 15072 self + 346
  unaccounted = 15418 of 15419 MiB, with ~330 MiB in shared memory. Turn 5 stalled at 10 s for the
  same work turns 3-4 did in 0.8 s (WDDM paging).
- **KV in RAM** is exact (bitwise the same output) but costs the fill 2.4x. ROCm's sparse FA reads the
  host KV in place, and the links are x8 / x4 here. So it is not the way to free VRAM at 475K.
- All arms answered all 8 records. They ignored every draft, including the 5 drafts placed after
  their record.

## 4. Quality: f8 against f16 at 475K

Teacher forcing over 256 positions after the 472,949-token context:

| P ‖ Q | KL mean | KL p99 | top-1 agree | mean \|dlogp\| of the forced token |
| --- | ---: | ---: | ---: | ---: |
| f16 ‖ f8 | 0.0079 | 0.090 | 96.9% | 0.033 |
| f16 ‖ f8 at ub 512 | 0.0077 | 0.080 | 97.7% | 0.033 |
| f8 ‖ f8 at ub 512 (noise floor) | 0.0075 | 0.086 | 97.3% | 0.031 |

- KL is over P's top-20. Q's 20th logprob bounds a token missing from Q's top 20.
- f8 against f16 sits at the floor that a different ubatch gives within f8 (the QSA top-k and MoE
  top-k are chaotic, D163). The 63-token needle answers are the same token for token.
- **Conclusion: no measurable quality loss from the f8 KV at 475K.**

## 5. What fills the compute buffers

`GGML_ALLOC_TRACE_MIB=8` + `build_logs/nail-report/alloc_trace.py`, 475K, chunk 256:

- **PP**, peak 686 MiB in 3 chunks (211 + 238 + 238), 504 MiB live:
  - `indexer_sel` (TOP_K_MASK) [486400, 256] f16: 237.5 MiB. This is the dense FA mask of one slice;
    the sparse FA kernel compacts it back to a list.
  - `indexer_score` [121664, 256] f32: 118.8 MiB.
  - The gathered pooled keys [128, 121664] f32: 59.4 MiB.
  - About 180 MiB is chunk fragmentation.
- **TG**: one GET_ROWS [128, 486400] f32 of 237.5 MiB, out of 313. This is the gather of every
  pool's member keys for re-pooling. The reserve sizes it for a cache edit that re-pools every pool
  (V174 section 10.1); a real decode step re-pools at most one pool.

The ROCm runtime and pools add ~740 MiB per card ("unaccounted" at 64K, where nothing spills).

## 6. Plan

1. **serve.ps1, long context.** Done: the chunk by context (section 9), `LLAMA_TG_DROP_PP_SCHED=0` on
   ROCm, the QSA slice buffers in the plan (`$qsaExtra`), no parked decode graphs past 384K (section 10).
   The PP/TG terms by context below stay to do.
   - Set `LLAMA_QSA_CHUNK=256` past ~200K.
   - Set `LLAMA_TG_DROP_PP_SCHED=0` on ROCm (on Vulkan already for one card).
   - Plan the PP buffer as about `n_kv x chunk x 3 B + 330` and the TG buffer as about
     `n_kv x 0.5 B + 75`, not as constants.
   - With these terms the planner would also have seen that 475K does not fit.
2. **qwen4exp, TG reserve.** Done (section 9): slices, 313 -> 110 / 82 MiB.
   - Reserve the re-pool gather for the ubatch's own pools.
   - Run a cache edit that re-pools many pools in slices, or pool straight from the q8_0 rows
     without the f32 gather.
   - Saves ~237 MiB per card at 475K, in the decode buffer that is always resident.
3. **qwen4exp + HIP sparse FA, PP.** Replaced by chunk 128 (section 9): 686 / 659 -> 416 / 396 MiB
   with no kernel change. The index list stays an option for later.
   - Hand the selected pools to the sparse FA as an index list instead of a dense [n_kv, chunk] f16
     mask.
   - Saves ~237 MiB per card and the 5 x 4 mask writes and reads per ubatch. With the mask gone the
     fragmentation shrinks too.
4. **Re-run 475K.** Done (section 10: needles, 10 agent turns with no stall; section 11: the KL).
   - Needles, teacher-forced KL against the f16 run, and 10+ agent turns with no stall.
   - Card A needs ~0.6 GB and card B ~0.35 GB to stay clear of the budget. Items 2-3 give ~0.47 GB per
     card. If card A is still short, ub 512 gives another ~35-80 MiB per card. An `LLAMA_QSA_IDX_TYPE`
     of q4_0 (~300 MiB per card) would be a quality change and needs its own KL check.

## 7. Qwen3.8-27B at 475K (estimate, no run)

- **The model.** Dense, 65 blocks, 16 full-attention layers with 4 KV heads of 256. Native context
  262,144: 475K needs YaRN (about x1.9), and quality there is untested.
- **KV at 486,400 cells.**
  - f8: 32 KiB per token, 15,200 MiB.
  - K f8 + V q4_0: 25 KiB, 11,875 MiB.
  - q4_0 both: 18 KiB, 8,550 MiB.
- **Weights:** IQ4_XS 13,688 MiB, Q4_K_M 15,797 MiB. Two cards hold ~30.8 GB, less ~1.5 GB of runtime
  and the compute buffers.
- **Dense attention reads the whole KV for every token.**

| Where the KV is | Bytes per token | Decode, upper bound |
| --- | --- | ---: |
| VRAM, q4_0 K and V, IQ4_XS weights (fits: ~22.2 GB + buffers) | 13.4 GB weights + 8.4 GB KV at ~640 GB/s per card, cards in turn | ~25-28 t/s |
| RAM over PCIe (x8 14.4 + x4 7.2 GB/s) | f8 15 GB | ~1.4 t/s |
| RAM over PCIe | q4_0 8.4 GB | ~2.5 t/s |
| attention on the CPU next to RAM (DDR4-3933, ~55 GB/s) | f8 15 GB | ~3.6 t/s |
| disk | - | lower still |

- **Prefill.** Dense FA grows with position. The L1/L3 two-card prompts (1783 / 1489 t/s) give
  ~0.56 ms + 4.0e-6 ms x position per token, which is ~1.5 ms per token on average over a 470K fill:
  **~12 minutes**.
- **Conclusion:** a RAM or disk KV tier makes Qwen3.8 fit at 475K but decodes at 1-4 t/s. The best case
  (q4_0 KV in VRAM) reaches ~25 t/s and a ~12-minute fill, both below the thresholds. A Qwen3.8 KV-tier
  study would not change that: the bytes read per token set the limit.

## 8. Harness

`build_logs/r176-475k/`:

- `longctx.py`: the arm runner. Flags: `--only-load`, `--force-file`, `--env`, `--set-arg=FLAG=V`,
  `--kv`, `--kv-host`, `--turns`.
- `cmp.py`: two arms, token by token.
- `tfkl.py`: teacher-forced KL.
- `memline.py`: memory timeline.
- `meta2.py`: GGUF header without numpy.

One arm is ~4 minutes with an f8 KV in VRAM and ~16 minutes with the f16 reference.

Notes for reuse:

- `n_probs` on a long greedy answer slows decode to ~30 t/s (it sorts the 248K vocabulary per token).
  Measure decode without it.
- Server log debug lines (compute buffer sizes) need `--log-verbosity 4`.

## 9. Re-pool slicing and chunk 128 (items 2-3 of section 6)

Code (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.*`, `src/llama-context.cpp`):

- **Re-pool in slices.** The pools a ubatch completes or regroups are pooled in slices of
  `max(LLAMA_QSA_REPOOL_SLICE, n_pool_max / 8)` pools (default 8192; 15,200 at 475K). Each slice is
  gathered, pooled, rotated and scattered before the next one, so the allocator reuses one slice of
  scratch. The reserve sizes one slice, not every pool the cache holds. The M-RoPE positions of the new
  pools are laid out per slice. A regroup of the whole cache (a mid-sequence edit) takes up to 8 slices;
  `graph_max_nodes` has room for them. `LLAMA_QSA_REPOOL_SLICE=0` builds the old one-slice graph.
- **`LLAMA_QSA_CHUNK` rounds to 128** (was 256). Nothing in the kernels needs 256.
- Item 3 of section 6 (an index list for the sparse FA instead of the dense mask) is not needed for now:
  chunk 128 halves the mask and the scores again with no kernel change.

Compute buffers at 475K (load only, card A / card B, MiB):

| | PP | TG |
| --- | ---: | ---: |
| before, chunk 256 | 686 / 659 | 313 / 313 |
| slicing, chunk 256 | 565 / 660 | 112 / 86 |
| **slicing, chunk 128** | **416 / 396** | **110 / 82** |

Run at 475K, chunk 128, PP kept, same session as an old-binary chunk-256 run:

| | fill | needles | turn 2 / 3 / 4 / 5 prompt | decode | peaks A, B (dedicated/shared) |
| --- | --- | --- | --- | ---: | --- |
| old binary, chunk 256 | 135.9 s, 3459 t/s | 8/8 | 1.59 / 0.74 s | 75.6-77.3 | 15957/219, 15370/234 |
| **new, chunk 128** | **137.1 s, 3431 t/s** | 8/8 | 1.57 / 0.75 / 0.78 / 0.80 s | 74.5-74.9 | **15726/207, 15113/222** |

- Chunk 128 costs no prefill speed: 148K fill 53.5 s against 52.7 s at chunk 256.
- **Bit-identical.** Forced slicing on real prefill ubatches gives the same tokens and logprobs:
  8 slices per ubatch at 64K (`LLAMA_QSA_REPOOL_SLICE=16`, first version), and 2 slices per ubatch
  at 16K with `-ub 2048`.
- Decode reads 74.5-74.9 against 75.6-77.3; the decode graph is the same one, so this is to be checked
  in the 10-turn run (r2 if it holds).

**Incident: the reserve must have the topology of the real graphs.** The first version sized the slice
from the number of new pools. The reserve (every pool new) then had 8, later 2 slices, while every real
ubatch has 1. With another node count ggml-alloc cannot reuse the reserved layout: it plans every
ubatch afresh as `n_kv` grows and grows its buffers when a plan does not fit. From ~150-200K tokens
each 8192-token batch added ~240 MiB per card, WDDM paged, and the 475K fill went from 135 s to over
20 minutes (one run stopped at 80% after ~24 minutes, three probes stopped at ~2 minutes).
`GGML_ALLOC_TRACE_MIB` showed it: one `reserve` line per ubatch. The ggml pool (`GGML_TRACE_CUDA_POOL`)
stayed at 33 MiB. The fix sizes the slice from the cache only, so the reserve is one whole slice.
Memwatch now appends every sample, so a run stopped early keeps its memory trace.

## 10. The agent bench (`lab longctx`) and what it found

(Since 2026-12-23 `lab agent` replaces it: [R178](R178_agent_sessions.md).)

The harness of section 8 became a repository bench: `python -I scripts/lab/lab.py longctx <lane>`, with
the lanes `longctx-q4-rocm` and `longctx-q4` (Vulkan). Both run the `serve.ps1 q4 -Ctx 486400` plan as users
get it, ngram-v2 included. `--ctx max` takes the model's `context_length` from the GGUF instead.

- **Session.** One server, one chat session through `/v1/chat/completions`. The fill is about `ctx - 20K`
  tokens (461,568 at 475K): rounds of `read_file` calls and tool results over the sources at a pinned
  commit. The 8 records and drafts of section 1 sit inside it, and their 8 questions end it. Then come 10
  turns: 8 tool results of ~6K characters, each with "explain step by step" and 128 tokens out, one mid
  recall, and a final recall of a record and of a fact from turn 2. Every turn sends the whole
  conversation, as an agent does, and the prompt cache has to carry it.
- **Checks.** Fill <= 300 s, 8/8 records, all recalls correct, median decode of the tool turns >= 40 t/s,
  every turn prompt <= 10 s, no cache miss. Shared-memory growth after load must stay <= 512 MiB.
- **Watchdog.** It stops the server gracefully when the fill is projected past 2 x 300 s, when the
  progress stalls for 240 s, or when a card's shared memory grows by > 1 GiB. A cache miss also ends the
  session. A broken plan costs ~3 minutes, not the 20+ of section 9.
- **Output.** `build_logs/lab/longctx/<lane>/<UTC>-<tag>/`: `result.json`, `summary.md`, `server.log`,
  `memwatch.csv`. A record of kind `longctx` goes to `runs.sqlite`.

The first run of the plan failed. It found three bugs that the section 8 harness could not see.

1. **The top-k tail was missing from the reserve** (`src/llama-context.cpp`).
   - Cause: since D165 H5 the server asks for the top-k logits only, whenever the request's sampler
     allows it (no `n_probs`). The graphs then end in 4 more nodes (`TOP_K`, `GET_ROWS`, two reshapes).
     The reserve at load is made before any request, without them.
   - Effect: every prompt ubatch was planned afresh, as in the incident of section 9. At 475K, card B
     spilled 1.2 GB at 43% of the fill, and the watchdog stopped it after 3 minutes. The section 8
     harness always asked for `n_probs`, which turns the top-k off.
   - Fix: the schedulers are reserved with the tail at a capacity: k rounded up to a power of two, at
     least 64. They are reserved again only when the tail comes or goes, or when a larger k is
     requested. A smaller k fits the plan. (A plain re-reserve on every change of k re-reserved at
     each turn: `ignore_eos` adds 5 logit biases, k 20 -> 25.) `LLAMA_TOPK_RESERVE=0` restores the old
     behaviour.
   - It also cost prompt speed on ROCm, wherever a client did not ask for `n_probs`. bench2 and the
     gates ask for logprobs, so they never saw it. Same binary, 89,578-token chat prompt at the 98K
     plan, r2:

     | | fix on | `LLAMA_TOPK_RESERVE=0` |
     | --- | ---: | ---: |
     | ROCm | 21.67 / 21.69 s (4134 t/s) | 31.13 / 31.10 s (2879 t/s) |
     | Vulkan | 20.62 / 20.72 s (4344 t/s) | 20.72 / 20.75 s (4320 t/s) |

     ROCm reads such a prompt +43.6% faster. Before the fix it was 33% behind Vulkan; now it is 5%
     behind. Decode and the turn prompts did not change. On ROCm each new plan of a large graph costs
     ~100 ms; on Vulkan almost nothing.
2. **Compute buffers were reallocated over and over** (`ggml/src/ggml-alloc.c`).
   - Cause: a buffer that needed to grow was freed and allocated at the new plan's size, which can be
     smaller. ROCm compute buffers are chunked at 256 MiB, so a plan with a larger first chunk forces a
     realloc. Example: a 139-token ubatch took the PP buffer 415.8 -> 254.4 MiB, and the next full
     ubatch took it back to 398.
   - Effect: ROCm keeps freed VRAM in its resource cache (R173 section 3l), so every realloc added its
     full size. Over turns 1-4, card A grew by 783 MiB. That is the sum of every buffer allocated
     (781 MiB), not of those still alive (357).
   - Fix: a buffer that must grow keeps every chunk at least at its current size, and keeps the chunks
     the new plan does not use. A chunk that grows again gets 1/16 headroom. When the kept sizes fail
     to allocate, the allocation falls back to the plan's own sizes.
   - `GGML_ALLOC_TRACE_MIB` now also logs every buffer (re)allocation, and the first nodes where a
     reserve graph differs from the closest earlier one. That is how points 1 and 3 were found.
3. **ngram-v2's parked decode graphs** (D148/D169, `serve.ps1`).
   - Cause: the target parks up to 3 decode graphs of other verify widths. Each has its own compute
     buffer (~116 MiB per card at 475K), sized by its first graph and grown with the KV. The plan
     counted none of them.
   - Effect: with fixes 1-2 the fill and decode pass, but card A still spilled 696-823 MiB. Turns 6-9
     then read their ~2K new tokens in 16-22 s instead of 1.2, with the same times to 0.01 s in every
     run.
   - Fix: `serve.ps1` sets `LLAMA_TG_GRAPH_SLOTS_TARGET=0` past 384K when ngram-v2 is on.

Runs at 475K (`longctx-q4-rocm` unless noted). The first four rows used `ignore_eos` tool turns: the
text after the end token repeats itself, the drafts copy it, and decode is not comparable. The bench
now lets the model answer.

| run | fill | records | median decode | slowest turn prompt | spill | result |
| --- | --- | --- | ---: | ---: | ---: | --- |
| plan before the fixes | stopped at 43% (3.2 min) | - | - | - | 1207 MiB | failed |
| + top-k in the reserve | 136.6 s | 8/8 | 44.3 | 2.80 s | 892 MiB | failed |
| + top-k capacity | 136.3 s | 8/8 | 70.1 | 21.6 s | 823 MiB | failed |
| + buffers keep their size | 136.2 s | 8/8 | 63.2 | 21.6 s | 696 MiB | failed |
| `--spec-type none` | 134.8 s | 8/8 | 76.4 | 1.38 s | 159 MiB | **ok** |
| ngram-v2, no parked graphs (the plan, r2) | 136.2 / 136.4 s | 8/8 | 70.8 / 71.3 | 1.40 / 1.41 s | 224 / 223 MiB | **ok** |
| Vulkan, the plan | 126.2 s | 8/8 | 163.2 | 1.50 s | 21 MiB | **ok** |

- **Decode.** With ngram-v2 the turns run 61-71 t/s where the drafts miss, and ~575 t/s where the
  answer quotes code the drafts can copy. Without ngram every turn runs 75-77 t/s.
- **Vulkan's median is higher** because more of its answers quoted code.
- **Turn prompts.** The ~2K new tokens of a turn take 1.0-1.4 s, the recalls 0.2-0.3 s. The prompt
  cache carried every turn.
- **The 98K plan is unchanged.** `readme-q4-rocm` gives 5209 / 5275 at 8K and 4891 / 4972 at 64K
  (decode ~99.5). With `LLAMA_TG_DROP_PP_SCHED=1` it gives 5163 / 4885, so keeping the PP scheduler on
  ROCm is not slower.
- **Gates.** `lab gate rocm` and `lab gate vulkan` pass with the KLD of the previous gate unchanged
  (0.019824 / 0.014362 and 0.020836 / 0.019373).

## 11. f8 quality with the current build, Qwen3.8 at its maximum, ROCm's long prompts

**f8 against f16 at 475K (section 6 item 4).** The current build repeated the teacher-forced f8 arm of
section 4: the same 470,262-token prompt, the same 256 forced tokens, top-20 at each position. It runs with
the section 9-10 changes and `LLAMA_QSA_CHUNK=128` (section 4 used 256).

| arms | KL mean | p99 | max | top-1 agree |
| --- | ---: | ---: | ---: | ---: |
| f16 against f8, current build | 0.00794 | 0.0903 | 0.2308 | 96.9% |
| f16 against f8, section 4 | 0.00794 | 0.0903 | 0.2308 | 96.9% |
| f8 section 4 against f8 now | 0.00000 | 0 | 0 | 100% |
| noise floor (f16 against f8 at ub 512) | 0.00774 | 0.0795 | 0.1999 | 97.7% |

The current build gives the same logits as the section 4 build, bit for bit. f8 costs no more than a change
of ubatch size: no measurable quality loss. The bench is built on f8: `lab longctx` records the plan's
`-ctk`/`-ctv` and refuses another type unless `--config kv=any`.

**Qwen3.8-27B at 262,144 (`lab longctx longctx-qwen38-rocm`, `--ctx max` from the GGUF).** The plan holds
Q4_K_M weights and f8 KV on both cards, with ngram-v2.

| fill (238,101 tokens) | records | recalls | median decode | slowest turn prompt |
| --- | --- | --- | ---: | ---: |
| 322.6 s (738 t/s) | 8/8 | 3/3 | 21.9 t/s | 7.4 s |

- **Thresholds.** Decode and the fill miss them, as section 7 expected for a dense 27B. Each token reads the
  13.4 GB of weights and up to 8 GB of KV.
- **The bench's spill check was wrong for it.** Its first run was stopped at the first ubatch for a 1.1 GB
  "spill" with the cards 1.4 GB below full.
  - The dense prompt graph at 262K reserves 1780 MiB on card A, 756 on card B and 1064 MiB of `ROCm_Host`.
    Its f32 KQ mask alone is 262,144 x 1024 x 4 bytes, on the host, copied to card A and cast to f16.
  - Pinned host memory counts as the card's shared memory, as do the copies of the context checkpoints
    (29 of 150 MiB in the fill).
  - The R176 spills that slowed runs all came with the card at 15.6-16.1 GB of 16.2.
  - Fix: shared growth counts as a spill only on a card whose dedicated use came within 1 GiB of its size
    (`thresholds.spill_near_full_mib`). On other cards only memory that moves from dedicated to shared
    counts: a dedicated drop met by a shared rise within two samples. The second Qwen3.8 run had one such
    move of 512 MiB at 14.3 GB. The earlier verdicts stay as they were (the 696-1247 MiB spills still
    count).
- **The prompt scheduler was rebuilt for every prompt.** It went from nothing to 1780 MiB at every request.
  `serve.ps1` now keeps it on ROCm for the dense model too (`LLAMA_TG_DROP_PP_SCHED=0`), as for Qwen4 in
  section 10.
- **Not done.** The f32 mask could be built in f16 on the host, which would save ~1 GiB on card A at 262K.

**ROCm against Vulkan on long prompts.**

- **The split.** A fit of `a*N + b*N^2` over the 90K and 470K chat prompts splits the gap of section 10
  (136 against 126 s at 475K). The per-token part of ROCm was 3.9% slower, the part that grows with the KV
  28% slower.
- **The profile.** One 1024-token ubatch at 262K of KV (`llama-bench -p 1024 -d 262144`, ROCm node events
  against the Vulkan perf logger, both cards; harness in `build_logs/r176-475k/opprof/`). 80 calls each
  (10 QSA layers x 8 slices of 128):

  | op | ROCm ms | Vulkan ms |
  | --- | ---: | ---: |
  | LIGHTNING_INDEXER | 84.4 | 63.2 |
  | TOP_K, k 512 over 65,344 pools x 128 rows | 27.6 | 7.6 |
  | TOP_K_MASK | 16.7 | 6.2 |
  | sparse FLASH_ATTN_EXT | 58.0 | 76.1 |
  | MUL_MAT (dense) | 54.4 | 73.8 |

  ROCm lost 52 ms on the indexer trio and won most of it back on attention and the dense matmuls.
- **TOP_K.**
  - Rows past the bit search's 16,384 columns went to the radix select in ten launches: 288 us on this
    shape against Vulkan's one-launch radix select.
  - ROCm's one-launch kernel (R172) did one LDS atomic per key. The indexer scores cluster, so in the first
    pass nearly every key of a row hit two or three bins.
  - Its gather scanned the row in column order, two barriers per 1024-column tile.
  - Now the histogram adds one count per run of keys in the same bin, and loads four keys at a time, as
    Vulkan does.
  - The gather counts per thread, takes one block scan and writes each thread's columns. That is the same
    set in another order. TOP_K is unordered, and its only consumer, the QSA mask, is unchanged. No
    atomics, so the order stays deterministic.
  - Long rows with k >= 256 over 64+ rows (Vulkan's rule) now take it. Below 64 rows the ten launches still
    win.

  | k 512 | ten launches | one launch now | Vulkan |
  | --- | ---: | ---: | ---: |
  | 24,576 x 128 | 154 us | 54 us | 50 us |
  | 24,576 x 1024 (98K, chunk 1024) | 1247 us | 474 us | 343 us |
  | 65,856 x 128 (262K) | 288 us | 158 us | - |
  | 117,760 x 128 (470K) | 639 us | 265 us | - |

  In the model: 345 -> 153 us per call.
- **LIGHTNING_INDEXER.**
  - The tile kernel for 4 heads took 8 tokens per block, so the f32 keys of a 128-token slice were read
    16 times. Tiles of 32 tokens (2 heads per pass, the same 49 KB of LDS): 65,344 x 128 1068 -> 902 us,
    24,576 x 1024 3182 -> 2684 us.
  - Every score is summed in the same order, so the output does not change.
  - Vulkan is faster still because it rounds the queries to f16 and takes f16 dot products. ROCm keeps the
    f32 queries of upstream CUDA.
- **TOP_K_MASK** is as fast on ROCm as on Vulkan in isolation (2048 x 131,072: 2620 against 2880 us). The
  model profile's 2.7x is likely the perf logger timing overlapped nodes. Left as is.

| ROCm, 1024-token prompt at 262K of KV | ms | t/s |
| --- | ---: | ---: |
| before | 460.6 | 2223 |
| + TOP_K | 444.0 | 2306 |
| + indexer tile 32 | 432.7 | 2367 |
| Vulkan | 436.2 | 2347 |

- **Gate.** `lab gate rocm` passes: golden hashes match, KLD unchanged (0.019824 / 0.014362).
- **New env vars.** `GGML_CUDA_TOP_K_ROW_LONG_MIN_ROWS`, `GGML_CUDA_LI_TILE_TOKENS`.
- **New perf cases** in test-backend-ops for these shapes, and two eval cases of the new TOP_K route.

## 12. ngram-v2 at 475K

**The defect: a copy of the context for every token.** With ngram-v2 the turns that drafted nothing still
decoded at 70.2 / 70.5 t/s, against 75-77 with `--spec-type none`: 14.2 against 13.1 ms per token.

- The cost grew with the context; at 98K prose was unchanged (D169).
- At every decode step that may draft, the server took the prompt's text tokens for the drafter with
  `server_tokens::get_text_tokens()`. That builds a filtered copy by value: 470K tokens, 1.9 MB, per token.
- Without media chunks the token list holds no `LLAMA_TOKEN_NULL`, and the copy equals the list.
  `get_text_tokens_ref` now hands over the list itself there. With media, it fills a scratch copy as
  before.
- ngram-v2's own lookup is incremental: a hash index, and a check of the last 64 tokens.

`longctx-q4-rocm`, the plan (ngram-v2, no parked graphs), with the section 11 kernels:

| run | fill | median decode | turns with no draft | turns with a rejected 63-token draft | copy turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| before (section 10, r2) | 136.2 / 136.4 s | 70.8 / 71.3 | 70.2-70.5 | 61-69 | ~575 |
| now (r2) | 132.5 / 132.7 s | 75.7 / 75.3 | 73.4-76.2 | 67.8-69.8 | ~600 |
| Vulkan now | 126.0 s | 166.5 | 64.0-68.1 | 68.5 | 152-677 |

`--spec-type none` gave 74.7-76.8 (section 10). Turns that draft nothing now decode as fast as with
ngram off.

**What is left is the price of the bet, not a defect.**

- **The rejected drafts.** Turns 8-9 make one or two 63-token drafts that are rejected at the first token.
  Each costs ~88 ms: a 64-row verify is ~7.7 decode steps at 475K, as at 98K (66.7 / 8.4 ms).
- **What they copy.** `lab longctx --dump-tokens` saves the conversation's token ids. The simulator
  (`build_logs/r176-475k/ngram/sim176.py`, after D169's `sim24.py`) traces each draft. Every long draft
  in the session starts at the first token of an answer and continues the previous answer.
  - In turns 3-4 the model repeats it: 63/63 accepted, ~600 t/s.
  - In turns 8-9 it does not.
  - Both look the same when drafted (a matched suffix of 19-20 tokens, 2-3 candidates).
  - A hit saves ~720 ms and a miss costs ~88, so the draft pays off from a hit rate of about 1 in 9.
- **The simulator against the run.** Turn 2 112.8 against 113.5 measured, turns 8-9 72.6 / 69.6 against
  67.8 / 68.6, 263 / 625 draft tokens accepted against 260 / 686. It is conservative on the copy turns
  (520 against 599).

Policies tried (session at 475K costs; S1 = D169's Qwen4 tasks at 98K costs, ngram alone; t/s):

| policy | session total | turns 8 / 9 | copy turns 3 / 4 | S1 mean | S1 py_rename |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2 (as is) | 95.5 | 72.6 / 69.6 | 520 / 531 | 213.0 | 476.5 |
| draft at most the matched length (`lc`) | 96.0 | 74.5 / 73.7 | 447 / 453 | 208.9 | 422.1 |
| back off after a first-token reject (`bo`) | 94.5 | 72.6 / 69.6 | 520 / 531 | 212.2 | 440.2 |
| no drafts | 75.8 | 75.8 / 75.8 | 75.8 / 75.8 | 119.0 | 119.0 |

- **`lc`** saves the misses but slows every copy run at its start: -14% on the copy turns, -11% on
  py_rename.
- **`bo`** cannot act: the miss is the first draft of a turn.
- **Decision.** ngram-v2 stays as it is. Over the session it gives 95.5 against 75.8 t/s without drafts;
  its worst turn is 8-10% below no drafts.
- **Not tried.** A cheaper check of a draft's first token would cut the misses without the cap: MTP's
  next-token guess, which does not fit at 475K, or a split verify of 8 + the rest, which costs ~21% on
  every accepted draft at 98K.

- **Gate.** `lab gate rocm` passes (ngram-v2 ub32: 309 drafts, as before; KLD unchanged).
- **The bench.** It keeps every turn's answer, prints drafts accepted / made per turn, and has
  `--dump-tokens`.
