# R177: NemoChonk Nano 95B-A7B on ROCm (2026-12-22 opened)

## Status

| | |
| --- | --- |
| State | open |
| Goal (user, 2026-12-22) | large context, prompt 2000 t/s, generation 40 t/s: **reached** for long prompts and long answers; the first 256 tokens after a long prompt run at 36 t/s, agent turns at 33 |
| Best result | server, 256K context: 195K prompt at 2458 t/s, generation 49 t/s, 42 over 1,500 tokens after that prompt (upstream on 46K: 537 and 16.5-19.5) |
| Next step | "Next", item 1: the MTP block |

Commits: local. Harness: `build_logs/nemochonk/` (git-ignored): `bench.py`, `sweep.py`, `smoke.py`, `kld.py`,
`pinned.py`, `vramlog.ps1`. Related: [R173](R173_rocm_feature_parity.md) (RAM and disk tiers of the experts).

## 1. Hypothesis

The model is 49.7 GiB and two cards hold 32, so more than half of the experts live outside VRAM. Upstream computes
those layers on the CPU at decode and copies them to a card for prompts. The fork can stream them over both PCIe
links in parallel for prompts and serve decode from a VRAM cache of routed experts.

Upstream is the reference for correct output only; what is missing is built for this machine (user, 2026-12-22).

## 2. Conditions

- unsloth `NemoChonk-Nano-95B-A7B-Preview` UD-Q4_K_XL; 28 MoE layers of 1.6 GiB, 512 experts, 10 routed per token.
- ROCm 10.2, two RX 9070 XT, stock voltage. Links: ROCm0 x4 (7.2 GB/s), ROCm1 x8 (14.3 GB/s). RAM 64 GB.
- Upstream: `../llama.cpp-upstream-nc` at `471dec17a`, automatic placement (`-fitt 1536`).
- Fork layouts are given as MoE layers in VRAM / pinned RAM / disk tier (served from the OS file cache).

## 3. Baseline (upstream, ROCm)

| Run | Prompt | Generation |
| --- | --- | --- |
| `llama-bench` ub 2048, pp4096 / tg128 | 570 | 21.0 |
| `llama-bench` ub 4096, pp16384 / tg128 | 885 | 23.0 |
| server, ub 2048, 14.3K prompt | 407 | 20.6-22.9 |
| server, ub 4096, 46.5K prompt | 537 | 16.5-19.5 |

## 4. Results

### 4a. Port and correctness

Architecture, tokenizer, small-K matmul and one chat template construct (a sign after a keyword, `else -1`) were
added. The tokenizer matches upstream on five corpora (235K tokens). KLD against upstream, wikitext-2:

| Test | Fork | Upstream against itself (other ubatch) |
| --- | --- | --- |
| 8K x 2, ub 1024 | 0.00155 | 0.00143 |
| 16K x 1, ub 1024, sparse attention | 0.00201 | 0.00184 |
| the same, `GGML_CUDA_FA_SPARSE=0` | 0.00199 | |
| 512 x 2, one token at a time, 32 and 64 cache slots | 0.00126, identical | 0.00149 |

### 4b. Bugs found in the tiers

- **Row padding.** The matmul kernels read a quantized row up to a multiple of 512; copies of an expert tensor had
  no such tail. Qwen rows (2048, 512) never needed it, NemoChonk has 768. All VRAM copies now add and zero it.
- **Spin handoff abort.** A small batch that routes more experts than the cache takes reads whole tensors for
  seconds, and the second card spun past its 1 s limit. Such graphs now use the regular copy.
- **Pinned memory limit.** HIP on Windows fails with `unspecified launch failure` at about 24 GiB of pinned memory.
  The limit covers the process: allocations per card, with and without `Portable`, are mapped on both cards.
  Plans must stay below about 22 GiB including staging, masks and output buffers.

### 4c. Prompt

`llama-bench`, 32 cache slots, t/s:

| Step | Layout (VRAM/RAM/disk) | ub | Prompt |
| --- | --- | --- | --- |
| all streaming on ROCm1 | 11/12/5 | 2048 | 538 |
| larger ubatch | 9/12/7 | 4096 | 934 |
| streaming split over both cards | 9/12/7 | 4096 | 1049 |
| **disk read overlaps the PCIe copy** | 9/12/7 | 4096 | **1518** |
| attention selection in slices, 32K prompt | 9/12/7 | 4096 | 1605 |
| the same | 7/12/9 | 8192 | 2055 (VRAM and pinned RAM at the limit) |

The disk pipeline (`GGML_CUDA_DISK_PIPELINE=0` turns it off) and the slices (`LLAMA_QSA_CHUNK`) give the same KLD to
every printed digit as without them.

The cost per ubatch is almost only streaming, so every layer moved from RAM to disk adds about 0.27 s:
5/9/14 reads 924 t/s, 5/12/11 1119-1150, 9/12/7 1582 (32K prompt).

### 4d. Server

Real prompts, answers checked (three short questions and a fact hidden in the long text):

| Plan | Long prompt | Generation |
| --- | --- | --- |
| 32K context, ub 2048, 8/12/8, 64 slots | 14.3K: 525 (upstream 407) | 23-31 (upstream 20.6-22.9) |
| 64K context, ub 4096, 5/11/12, 64 slots | 46.5K: 827 (upstream 537) | 17-23 (upstream 16.5-19.5) |

These plans had to split VRAM between the prompt (ubatch buffers, streaming ring) and decode (expert caches): decode
with 64 slots missed 24-27% of the experts on ROCm0 (x4) and 12-19% on ROCm1, and prompts of 27-38 tokens streamed
whole tensors (4-10 t/s, upstream 15-57). Section 4e replaces them.

### 4e. The expert arena

Prompt and decode never run at the same time, but HIP on Windows keeps freed VRAM (R173 section 3l), so memory cannot
be handed over by freeing it. `GGML_CUDA_EXPERT_ARENA` makes one permanent block per card instead:

- the prompt borrows from the top: its compute buffer (2.7-2.9 GiB at ub 8192), the ring (1.6), the scratch pool;
- the expert caches own rows from the bottom. A row is one slot of every cache of the card, so a cache is a tensor
  with a wide stride and its slot numbers do not change when rows are added or dropped at a phase change.

Plan 5/9/14, ub 8192, f8 KV, 98K context, arena 8200 / 8300 MiB: 321 (ROCm0) and 173 (ROCm1) of 512 experts cached
in decode, 206 / 116 next to a prompt; peaks 15.01 / 15.0 GiB. The fixes on the way, server, t/s:

| Change | Effect |
| --- | --- |
| arena instead of 128 slots | story 33.1 -> 47.6 |
| visible cells as a range per token instead of a dense mask | pinned host buffer at 98K 3264 -> 192 MiB; ub 8192 no longer crashes |
| batches up to 256 tokens on the decode scheduler | prompts of 27-38 tokens 6-10 -> 62-84 |
| the step kernel writes the miss list to pinned memory (a 2 KB copy per disk layer cost 1.7 ms per token) | story 46.0 -> 50.2 |
| context checkpoints copied in stream order, no extra tail ubatch | 30K prompt 1563 -> 2007 |
| a new graph layout in the same buffers does not wait for the cards | second 30K prompt on a server 1594 -> 2338 |
| attention slices shrink as the context grows | compute buffer at 256K the same as at 98K |

Results on the server:

| Context | Arena, MiB | Prompt | Generation, story | Generation after the prompt |
| --- | --- | --- | --- | --- |
| 98K | 8200 / 8300 | 60K: 2275 | 50.1 | 44.6 |
| 256K | 7900 / 7750 | 60K: 2434; 195K: **2458** | 49.1 | 41.8 |
| 512K | 7400 / 6950 | 293K: **2270** | 47.0 | 39.5 |

The story is 700 tokens after a 34-token prompt; "after the prompt" is the mean of 1,360-1,500 tokens. **The length
matters:** the README lane (`readme-nemochonk`, 256K plan) gives 1411 / 33.7 on 6,609 tokens with 128 written and
2482 / 35.7 on 53,322 tokens with 256 written, answers 4/4. As the first long prompt after a start the second one gives
2273 / 35.8, 2276 / 35.9 and 2269 / 35.9 (three runs).

The hidden fact was found in every run. Upstream on a 46.5K prompt: 537 and 16.5-19.5.

Correctness with the arena on:

- KLD with f16 KV is identical to the earlier runs to every printed digit: 0.001298 at ub 2048, 0.001259 one token at
  a time. At ub 128 (the small-batch path) 0.001526, with f8 KV 0.001578; upstream against itself 0.00143.
- `turns.py`: the same 30K prompt twice, and a prompt restored from a checkpoint against the same prompt read cold,
  give the same 96 tokens and logprobs bit for bit; so do blocking checkpoints and the build before the layout change.

`q8_0` KV drops this model to the dense attention path (561 t/s): use `f8_e4m3` or f16.

### 4f. An agent session at 256K

Lane `longctx-nemochonk-rocm`, run `20261223T003641Z`: the prompt filled to 235,239 tokens in 99 s (2377 t/s), 8 of 8
records and 3 of 3 recalls correct. **Tool turns decode at a median of 33 t/s, below the goal of 40.** A turn reads a
file of about 2K tokens and writes 128-256; long answers after a long prompt reach the 42 t/s of section 4e. The
likely reason is that the prompt evicts cached experts and the answer ends before the caches are warm again, but this
is not proven: warming them with the experts of the last prompt tokens (tried, removed) gave no measurable gain. Each
turn also pays 4.3 s for its partial ubatch.

### 4g. This machine flips bits in RAM

Two symptoms, neither caused by the code as far as the checks below can tell:

- The Qwen4 golden check failed for one prompt on both backends. One 16 MiB block of the GGUF differed between the
  Windows file cache and the drive; after the page left the cache both gates passed with the same binaries.
- The same 30K prompt repeated on one server gave other logprobs in 1-3 of 30 rounds (`race2.py`). Turning off the new
  layout path, the async checkpoints or the ring wrap changed nothing.

| Check | Result |
| --- | --- |
| hashes per layer (`hashdiff.py`) | the first wrong layer follows a disk-tier MoE layer in 6 of 6 cases |
| `GGML_CUDA_PREFETCH_CHECK=1` | 4 of 3000 streamed tensors (2.57 TB) wrong, each in one 4 KiB block of 208,896; the bytes are not a stale piece |
| `GGML_CUDA_EXPERT_CACHE_CHECK` | 438K cached experts, 0 wrong |
| `ramcopy.py`: the CPU copies the GGUF from the file cache and compares, no GPU and no HIP | **2 single-bit flips in 4.09 TB**; the copy was wrong, the drive and the file cache agreed |

The disk tier is the only path where the CPU copies terabytes, and the rates are of the same order, so memory errors
are the best explanation. The last step is open: `race2.py` has to be clean after the memory runs at a lower speed.
The machine has four mixed DIMMs at 3933 MT/s and a history of WHEA 18 events.

Before blaming the code for a golden mismatch: `cachecheck.py FILE`, then `ramcopy.py 480 8`.

## 5. Decision

Kept: the port, the padding, the disk pipeline, the slices, the handoff guard, and everything in 4e. The arena is
opt-in (`GGML_CUDA_EXPERT_ARENA`); the checkpoint, layout and miss-list changes are on for every model on ROCm.
`serve.ps1 nemochonk` starts the plan with the arena sized for `-Ctx` (default 256K).

Other models on the final binaries:

- Quality gates (Qwen3.8 and Qwen4): `lab gate rocm` 20261223T025959Z and `lab gate vulkan` 20261223T030811Z passed.
- Qwen4 Q6 on one card (ROCm0, x4), no arena, 8K / 64K, prompt and generation. The `serve.ps1` plan (6 expert layers in
  VRAM, 34 in RAM): 1084 / 34.9 and 1196 / 35.6, repeated 1169 / 35.3 and 1198 / 36.0; the README has 1159 / 34 and
  1179 / 36. With 15 of them on disk: 1144 / 29.8 and 1173 / 30.5. The texts of all three runs are the same, answers
  4/4 in both layouts, and `GGML_CUDA_EXPERT_CACHE_CHECK` found 0 wrong slots of 110,160.

## Next

1. MTP: the head is a separate file (`mtp-...-Q8_0.gguf`, 3.4 GiB); the fork refuses a GGUF with it.
2. Decode: with every expert cached a token would still take about 19-20 ms of kernels; fusion of the hyper-connection
   and delta-net nodes is untouched.
3. Agent turns (section 4f): find why short answers decode at 33-36 t/s (count the misses per token first), and make a
   partial ubatch cheaper: it costs as much as a full one (4.5K new tokens: 994 t/s).
4. The arena for Qwen4 plans with experts in RAM or on disk: done for one card in [R180](R180_one_card_expert_arena.md).
