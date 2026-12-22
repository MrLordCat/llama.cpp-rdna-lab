# R177: NemoChonk Nano 95B-A7B on ROCm (2026-12-22 opened)

## Status

| | |
| --- | --- |
| State | open |
| Best result | `llama-bench` ub 4096: prompt 1518 t/s against 885 for upstream; server, 46K prompt: 827 against 537 t/s |
| Open question | what limits the disk tier at about 6 GB/s: 2, 4 and 8 read threads give the same speed |
| Next step | "Next", item 1: time the piece reads and check whether the two cards' host functions run in parallel |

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

The long context needs VRAM for ubatch buffers, which pushes layers to the disk tier: this is why the server is far
from the 1518 of the benchmark. Going over the WDDM budget (about 15.06 GiB) costs more than the layer it saves.

Decode with 64 slots misses 24-27% of the experts on ROCm0 (x4) and 12-19% on ROCm1. 32 slots are too few: 17-20 t/s.

**Worse than upstream:** prompts of 27-38 tokens read at 4-10 t/s against 15-57, because whole tensors are streamed
for a few tokens.

### 4e. A corrupted page in RAM looked like a regression

The Qwen4 golden check failed for one prompt on both backends. The code was not the cause: one 16 MiB block of the
GGUF differed between the Windows file cache and the drive (SHA256 of the two reads), and after the page left the cache
both gates passed with the same binaries. The damaged bits were not captured. The machine has a history of WHEA 18
events and runs four mixed DIMMs at 3933 MT/s, so RAM stability is the first suspect, not proven.
Check with `build_logs/nemochonk/cachecheck.py FILE` before blaming the code for a golden mismatch.

## 5. Decision

Kept: the port, the padding, the disk pipeline, the slices, the handoff guard, whole-tensor streaming for batches the
cache cannot serve. Quality gates: `lab gate rocm`, `lab gate vulkan` (Qwen3.8 and Qwen4)
passed, runs 20261222T200130Z and 20261222T200936Z.

## Next

1. Disk tier speed: time the piece reads; check whether the host functions of the two cards run in sequence and
   whether the file pages stay in the OS cache.
2. Short prompts: copy only the routed experts that are not in the VRAM cache.
3. Decode: use the prefetch ring (2 x 816 MiB per card, idle at decode) for cache slots.
4. A `serve.ps1` plan with the pinned and WDDM limits, and a lab lane.
5. MTP; validation beyond 64K context.
