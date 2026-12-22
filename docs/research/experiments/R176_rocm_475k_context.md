# R176: Qwen4 at a 475K context on ROCm with an f8 KV cache (2026-12-22)

## Status

| | |
| --- | --- |
| State | open; section 6 items 2-3 done (section 9), serve.ps1 terms and the 10-turn re-run left |
| Best result | Qwen4 Q4, two cards, 475K, f8 KV, `LLAMA_QSA_CHUNK=128` + `LLAMA_TG_DROP_PP_SCHED=0` + re-pool slicing: 470K fill in 137 s (3431 t/s), decode ~75 t/s, 8/8 needles, compute buffers 999 -> 526 MiB (card A) and 972 -> 478 MiB (card B), no spill |
| Open question | whether the ~470 MiB per card freed is enough for 10+ turns without a WDDM stall (section 6 item 4) |
| Next step | section 6 item 1 (serve.ps1 long-context terms with the new buffer sizes), then item 4 (10+ turns, KL against the f16 run) |

- Question: can the models run at the 475K context of agent sessions on ROCm with an f8 KV cache, at
  acceptable speed and with no quality loss? The user set the thresholds: decode >= 40 t/s, and the first
  fill of 475K in <= 5 minutes.
- The serve.ps1 plan for 475K is wrong today: 2+ GB spill and 16 minutes to fill.
- Qwen3.8-27B: estimate only (section 7). It cannot reach the thresholds on this machine, wherever its KV
  lives.
- Harness and logs: `build_logs/r176-475k/` (git-ignored). Code changes: section 9.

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

1. **serve.ps1, long context.**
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
4. **Re-run 475K.**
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
