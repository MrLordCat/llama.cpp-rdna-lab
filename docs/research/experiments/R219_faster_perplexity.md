# R219: llama-perplexity uses both cards (ROCm, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted |
| Best result | the same numbers in half the time: 40 chunks of Qwen3.8 27.5 -> **13.3 s**, of Qwen4 Q4 26 -> **12 s**; the gate 491 -> **358 s**. Models also start faster in the server: NemoChonk 51 -> 31 s (one start each) |
| Open question | none for perplexity. The first prompt after a start still costs 0.6-0.8 s more than the next ones (section 6) |
| Next step | section 6 |

Harness: `build_logs/r219-perplexity/` (git-ignored): `ab.ps1` (one run and its phases), `cmpbase.py` (two files of log-probs, value by value).

## 1. Where the time went

Qwen4 Q4 and Qwen3.8 Q4_K_M, two cards, `-c 512 -b 2048 -ub 512`, 40 chunks of wikitext-2.

| Phase | What was wrong |
| --- | --- |
| Start, 11-17.5 s | the weights were copied out of a mapped file by one thread at 3 GB/s, one page fault per 4 KiB |
| Rows, about 160 ms per batch of 2,048 tokens | every row of 248K logits travelled to the host (1 MB) and was scored there by plain C code, and the cards waited for that |
| Cards | they worked in turns. `process_ubatch` waited for both before a graph was used again |
| Files | 0.5 GB of log-probs per batch were read or written while nothing was computed |

## 2. What changed

1. **Loading** (`src/llama-weights-upload.*`). Two threads per buffer read the file straight into pinned memory and a queue copies it to the card; all buffers at the same time. Works for cards, pinned RAM and the halves
   of `LLAMA_TP`. The parts of a file that stay mapped are read afterwards. Every start still compares the weights with their checksums (R186).
2. **Scoring on the card** (`runtime_score.inc`, `ggml_backend_score_rows`). A row stays where it was computed; 16 parts of 48 bytes leave the card. The 16-bit log-probs of `--kl-divergence-base` are made there too.
   `llama_set_logits_sink` gives a program the logits of every ubatch on their device.
3. **A host path** for backends without that kernel: AVX2, 2-3 times as fast as the old code (`tools/perplexity/score-rows.cpp`).
4. **Batches in flight** (`tools/perplexity/score-queue.*`). The first card starts the next ubatch while the second still computes; files are read and written by threads of their own. At most three batches or 4 GiB.
   `GGML_SCHED_PIPELINE_COPIES` was 2 for perplexity on ROCm; since [R250](R250_what_one_model_has_and_another_lacks.md) one copy is as fast.

## 3. Speed

"Before" was measured the same day in the same shell with the build before the change, one run; "after" is the final build, two runs.

| Run | Whole program, s | Computing, s | Tokens/s behind the first batch |
| --- | --- | --- | --- |
| Qwen4 Q4, 40 chunks | 26 -> 11.9-12.1 | 6.4 -> 3.4 | 5,480 -> 8,010 |
| Qwen3.8 Q4_K_M, 40 chunks | 27.5 -> 13.3 (16.8 when the model had left the file cache) | 15.5 -> 8.7 | 1,590 -> 2,600 |
| Qwen4 Q4, 20 chunks, writes 2.5 GB of log-probs | 25 -> 12.1-12.2 | 5.5 -> 3.5 | |
| Qwen4 Q4, 20 chunks, KL divergence | 24 -> 11.2-11.5 | 5.1 -> 3.1-3.3 | |

The whole of wikitext-2 with Qwen4 Q4, 297K tokens: 46 s, 8,200 t/s from start to end (after only).

| Loading a model with the check of its weights, s | Before | After |
| --- | --- | --- |
| Qwen3.8 Q4_K_M from the file cache | 9.5, 13.1 | 2.1 |
| Qwen3.8 Q4_K_M, dropped from the file cache | 15.1 | 6.7 |
| Qwen4 Q4 from the file cache | 15.8, 16.1 | 4.8 |

`LLAMA_PARALLEL_LOAD=0` gives the old way of loading.

Both cards are busy now: an ubatch of Qwen3.8 takes 178 ms on the first and 164-220 ms on the second card, and one leaves the pair every 185 ms.

## 4. Same numbers

- PPL of every chunk, all lines of the KL divergence and its table are equal to the old build to the last printed digit.
- The file of log-probs: 1.27 billion values of 16 bits, none differs. The minimum in the header of a row differs by up to 2e-6, the rounding of a sum.
- The same on the paths that these runs do not take: a chunk larger than a batch, `-ub 64` and `-ub 2`, `LLAMA_TP=1`, `LLAMA_OUTPUT_HALVES=1` (a row in two halves on two cards), all rows on the host.
- `gate rocm` 12 of 12 with the KL divergences of the morning; `lab ext repeat readme-nemochonk-mtp` 0 of 70 requests differ.
- The Vulkan and CPU builds compile. Vulkan was not run (paused); there the rows are scored on the host.

## 5. Rejected

- **Direct copies between the cards** (`GGML_ROCM_ENABLE_PEER_COPY=1`): 62 -> 54 ms per ubatch with Qwen4, but they can damage tensors on Windows without an error (E295). Not in a tool that measures quality.
- **More readers per buffer, pieces of 16 or 32 MiB:** slower.
- **A larger default `-ub`:** the PPL of Qwen4 moves from 6.458 to 6.486 with 2048, so old and new results could not be compared.
- **`LLAMA_TP=1` for Qwen3.8:** 11.4-12.5 s of computing instead of 8.7 at this chunk size.

## 6. Next

- The first ubatch after a start takes 0.8 s instead of 0.06-0.2: the kernels of the prompt path are loaded into each card at their first use. The same delay is in the first prompt of a server. In `DEFERRED.md`.
- `-ub 1` (the decode check of the gate, 13-20 s) still runs the cards in turns.
- HellaSwag, Winogrande, multiple choice and `--ppl-stride` load faster, but read their logits as before.
