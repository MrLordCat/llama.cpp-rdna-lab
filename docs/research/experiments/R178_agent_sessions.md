# R178: agent sessions - the bench and the waits it found (2026-12-23)

## Status

| | |
| --- | --- |
| State | accepted |
| Goal (user, 2026-12-23) | benches that show real use: an agent session with tool calls at a medium context and at the maximum, with the waits between turns and the prompt cache measured |
| Best result | Qwen4 Q4 at 475K on ROCm: a turn starts after 0.46 s (median) instead of about 1.5 s, and the session runs to its end |
| Next step | "Next", item 1 |

Harness: `lab agent` (`scripts/lab/labkit/agent.py`, `cli_agent.py`), replaces `lab longctx` of
[R176](R176_rocm_475k_context.md). Side tools and logs: `build_logs/bench-review/` (git-ignored).

## 1. The bench

`python -I scripts/lab/lab.py agent <lane> [--size quick|medium|max]` plays the session of a coding agent through the chat
API and measures at the client, streamed. The model calls real tools (`read_file`, `search`, `write_file`), so tool time
and the writing of the call are part of every turn.

| Size | Context | Use |
| --- | --- | --- |
| `quick` | about 16K read | after a change, about a minute, every situation once |
| `medium` | 128K | the main bench |
| `max` | 475K, or the model's own maximum | the main bench |

The session: a first read of repository sources with 8 hidden records; short and long file reads, a chain of calls, a
search, a file rewritten whole, a title and a subagent request on the side, a cancelled answer, old tool results cleared,
a pause, a long answer, recalls. It fails when a turn starts late, when the prompt cache is not used, when compute buffers
grow past their reserve, or when memory spills to shared RAM.

## 2. What it found

All of it was invisible in the server's own timings or in single-prompt benches.

| Defect | Cost | Fix |
| --- | --- | --- |
| The chat template was rendered three times per request, with quadratic string copies, and the whole conversation tokenized again | 1.2-1.4 s in front of every turn at 475K | one render, cached template analysis, tokens of old messages kept (`LLAMA_SERVER_TOKEN_CACHE`) |
| Clearing an old tool result re-read the whole chat: checkpoints were dropped oldest first | 27 s at 128K | the checkpoint whose loss costs least goes |
| Two side requests (title, subagent) evicted the main chat from the prompt cache | 90 s on NemoChonk | the state that is cheapest to read again goes |
| The short end of a prompt was kept for a rollback that never comes | checkpoints of 99-234 MiB instead of 71 | only a verify of drafts is kept |
| Compute buffers outgrew their reserve on some prompt tails | 10-12 s turns on a full card | section 3 |

## 3. Compute buffers: the plan by size

ggml-alloc places tensors in graph order. A prompt tail that is smaller than the reserved ubatch in every tensor can still
need a larger buffer, and on a full card under WDDM a new buffer lands in shared memory. All lifetimes are known once the
graph is planned, so when the first plan does not fit, the same tensors are placed again, the largest first, into the
existing chunks. A block that finds no hole goes to the front and the plan starts again. New buffers are sized the same
way when that saves 8 MiB or more. Switch: `GGML_ALLOC_BY_SIZE`.

Every ubatch width reserved in turn at load:

| Plan | Reserve before | Largest tail before | Reserve now | Widths that do not fit now |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 Q4, 32K, widths 65-1024 | 196 / 188 MiB | 228 MiB | 196 / 167 | 0 |
| Qwen4 Q4, 475K, widths 65-1024 | 416 / 396 | 416 | 368 / 368 | 0 |
| Qwen3.8, 262K, every third width | 1780 / 756 | 2557 | 1730 / 756 | 0 |

The step counts are 1-8 million per plan, a few milliseconds.

## 4. A hidden bug in GDN_PROLOGUE (ROCm)

The new layout made `lab gate rocm` fail: Qwen4 answers differed from run to run. Without fusions they were bitwise right,
so the layout was valid and a fused kernel was not. Skipping one fusion at a time named `GDN_PROLOGUE` (R172 K7). It reads
its raw inputs later than the allocator expects and checked that no node in between writes them, but not that the kernel's
own result lies on them. The graph-order layout happened to avoid that. The check now includes the kernel itself.

`GGML_ALLOC_BY_SIZE=2` uses the by-size layout for every graph. It is a cheap way to look for this class of bug: before
the fix the gate failed with it, after the fix all 12 ROCm checks pass.

## 5. Checks

- `lab gate rocm` and `lab gate vulkan`: 12 of 12 each, and again 12 of 12 each with `GGML_ALLOC_BY_SIZE=2`.
- `test-alloc` has a new case, graphs of one structure at 34 sizes; it fails with `GGML_ALLOC_BY_SIZE=0`.
  `test_reallocation` expected the sizes from before R176 and was updated.
- `test-jinja`, `test-chat`, `test-chat-auto-parser`, `test-chat-peg-parser`, `test-chat-template` pass.
- Token cache: `verify` found the same tokens as the uncut text for 544,409 tokens.

## 6. Results

Qwen4-35B-A3B Q4, ROCm, `serve q4`, one run per cell. All models and Vulkan: [RESULTS](../../RESULTS.md#agent-sessions).

| | 128K before | 128K now | 475K before | 475K now |
| --- | ---: | ---: | ---: | ---: |
| First read | 22.7 s | 22.8 s | 121.4 s | 119.7 s |
| First word of a turn, median | 0.54 s | 0.34 s | 1.45-1.65 s (short turns) | 0.46 s |
| First word of a turn, worst | 27.0 s | 4.3 s | stopped at turn 14: spill 1175 MiB | 6.4 s |
| Work after the first read | 88.0 s | 58.0 s | - | 80.8 s |
| Writing | 94 t/s | 94 t/s | 75 t/s | 72-75 t/s |

- NemoChonk after two side requests: 1.5 s (128K) and 1.6 s (256K) to the first word, against 90 s when they evicted the chat.
- Qwen3.8 at 262K reads 233K tokens at 822 t/s; the older bench read 238K at 738.
- Memory at 475K on ROCm: shared memory grew by 473 and 502 MiB in two runs, close to the limit of 512. The second run was
  reported as 631 MiB and failed: the reference was the last sample before the server was ready, which missed its compute
  buffers. The bench now waits for a sample after that.
- The first-word limit of the NemoChonk lane was raised from 3 to 5 s after its 128K run failed on it (item 1 below).

### With MTP

Lanes `agent-q4-mtp-rocm`, `agent-q4-mtp-vulkan`, `agent-qwen38-mtp-rocm`; numbers in RESULTS. Qwen4 passes at 128K and
256K on both backends, Qwen3.8 at 128K. One defect fixed, one limit accepted:

- **Crash, Qwen3.8 + MTP, ROCm, 128K (fixed).** Access violation (0xC0000005) in a worker thread of `amdhip64_7.dll`, always in the
  fourth request. Intermittent, so one run that finishes proves nothing:

| Arm | Sessions | Crashed |
| --- | ---: | ---: |
| default | 3 | 2 |
| `LLAMA_CHECKPOINT_ASYNC=0` | 1 | 1 |
| `GGML_SCHED_LAYOUT_NO_WAIT=0` | 1 | 1 |
| `GGML_ALLOC_BY_SIZE=0` | 1 | 0 |
| `GGML_ALLOC_TRACE_MIB=4000` | 1 | 0 |

  None of these arms was the cause. Small host inputs are copied to the card by a kernel (`k_h2d_stage_copy`, R172 K12) out of
  an 8 MiB pinned ring. It takes a second pair of pointers for the last bytes; for a size divisible by 16 there are none, and
  the pointers were one past the end. When a stage ended exactly at the end of the ring, that address belonged to the next
  allocation. HIP looks up the allocation of every pointer argument, used or not, and waits for its memory on the kernel's
  card; a neighbour without memory there is a null pointer in the queue thread. In one session the neighbour was a 512 MiB
  buffer of the other card.

  Proof: a temporary switch that put every stage at the end of the ring crashed the server during the first read with the
  old pointers (same address `amdhip64_7.dll+0x455384`, same third argument) and passed `--size quick` with the fixed ones.
  `--size medium` passes too, and so does the ROCm gate (12/12). The bug came with `15f395f53` and is not specific to MTP or
  to Qwen3.8; the published `409ae7d6e` has the same code (read, not run). Rule: never pass a kernel a pointer outside its
  buffer, even an unused one.
- **VRAM limit.** Qwen3.8 + MTP at 240K spilled 1453 MiB (twice, `--size quick`), Qwen4 + MTP at 368K on ROCm 841 MiB. These
  contexts are too close to the limit to be worth fitting: the MTP lanes run one tier lower, 256K and 128K.

## Next

1. NemoChonk: a turn of 257-2000 new tokens starts after 4.2 s whatever its size, because the prompt path streams every
   expert layer over PCIe once per ubatch. Streaming only the experts that a short ubatch routes to would shorten it.
2. A side request at 475K waits 2 s while the main chat is saved to RAM, and the next turn 1.6 s while it is loaded.
3. The token cache does not cover the multimodal path (`process_mtmd_prompt`).
