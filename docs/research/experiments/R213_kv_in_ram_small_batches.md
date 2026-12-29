# R213: the KV in RAM without a new scheme: small batches and MTP (Qwen3.8, one card, 2026-12-28)

## Status

| | |
| --- | --- |
| State | done, on by default; `serve.ps1 qwen38 -Mtp` on one ROCm card uses it |
| Best result | Qwen3.8 on one card behind 62K tokens writes 15-27 t/s, 3.3 before; a follow-up of 39 tokens waits 0.3-0.5 s, 6.2 before. The whole f8 KV is read, so nothing is approximated |
| At the largest context | 262K, a prompt of 200K tokens: read at 711 t/s, written at 6 t/s, no spill |
| Open question | how much the scheme of R212 adds behind 100K tokens, where the link sets the pace |
| Next step | section 6 |

Harness (git-ignored): `build_logs/r211-dense-kv/ppdepth.cpp` (loads a saved state and times batches behind it, with a hash of the logits), `build_logs/r210-one-card/deep.py` (a server, one long prompt, a chat on it).
Related: [R211](R211_dense_kv_in_ram.md), [R212](R212_groups_and_the_processor.md), [R173](R173_rocm_feature_parity.md) (the prefetch of the KV).

## 1. The question

R211 and R212 look for a way to read less of a KV that lies in RAM. Before building it into the engine, one risk had to be measured: a prompt needs the exact KV for every batch. How long does that take?

## 2. Long prompts lose nothing

Batches behind 102K tokens, 13 of 16 KV layers in RAM on one card, against two cards with all of it in VRAM:

| Batch | One card, KV in RAM, ms | Two cards, KV in VRAM, ms |
| ---: | ---: | ---: |
| 1,024 | 1,420 | 1,427 |
| 512 | 764 | 769 |
| 128 | 424 | 228 |
| 32 | **5,946** | 84 |
| 4 | **996** | 40 |
| 1 | **515** | 36 |

The prefetch of R173 copies the KV of the next attention layer on a second stream while the layers before it compute, and hides the link completely. That should hold up to 262K: the copy of a layer takes 40 ms there, the layers between two attention
layers 47 ms. What slows deep prompts down is the attention itself, 0.7 s per 1,024 tokens and 100K of depth.

**Small batches were the problem**, 32 tokens slower than 1,024.

## 3. Two causes

1. **Below 128 tokens the attention kernel read the KV in place.** It works on 16 query columns at a time (6 heads per token) and goes through the whole KV for each such block, at 6 GB/s: 12 times for 32 tokens. The limit of 128 was made
   for the sparse attention of Qwen4, which reads a few selected cells.
2. **A repeated graph of one token was captured and replayed.** A captured graph has no prefetch: every layer copied in line, into a second scratch as large as a layer. At 262K that is 512 MiB more, and the server spilled 879 MiB.

Now attention over the whole KV always works on the copy (`ggml_cuda_host_stage_fa_whole`), and graphs with such a node are not captured. Qwen4 keeps the limit.

**Corrected on 2026-12-29:** Qwen4 did not keep it in a short context, where its attention is not sparse yet. A first short request then took the stage of a whole layer, 464 MiB
at 475K, and the warm-up about as much again: 16,121 MiB (15,633 without a warm-up) instead of 15,162 with Q4 and MTP on one card, 700 MiB past the budget of Windows. Now the mask decides
(`ggml_cuda_fattn_is_qsa`), not the length of the context. Speed and answers of the test are the same.

| Batch behind 102K | Before, ms | After, ms |
| ---: | ---: | ---: |
| 32 | 5,839 | 360 (first of its size), then 230-290 |
| 20 | 5,748 | 230 |
| 4 | 964 | 208 |
| 1 | 500 | **203** |

203 ms is the link: 2.7 GB at 13.4 GB/s. The logits of ten batches (1,024 to 1 tokens) are the same bits as before.

The server at 262K of context, a prompt of 62K:

| | Before | After |
| --- | ---: | ---: |
| read, t/s | 1,136 | 1,137 |
| written, t/s | 3.3 | 8.0 |
| a follow-up of 39 tokens, s | 6.2 | 0.5 |

## 4. MTP pays now

A pass costs the same for 1 token and for 30. Drafts are then nearly free, and the answer stays that of the full KV. `serve.ps1` had MTP off for this card: with the KV in VRAM it does not fit, and with the KV in RAM it had been
slower ([D164](D164_fp8_cleanup_mtp_one_card.md)) - because of cause 1.

A prompt of 62K, then three answers of 128 tokens (on the prompt / code / Russian), t/s:

| Plan | Writes | Peak, MiB | Spill |
| --- | --- | ---: | ---: |
| no MTP | 8.0 / 8.0 / 8.0 | 16,195 | 341 |
| MTP, drafts of 3, 128K | 17.0 / 21.1 / 14.4 | 14,919 | 0 |
| MTP, drafts of 8, 128K | 19.4 / 24.7 / 16.2 | 14,934 | 0 |
| the same with ngram-v2 | 19.4 / 24.7 / 16.2 | 15,289 | 400 |
| drafts of 8, short draft context, 262K | 18.0 / 25.6 / 14.6 | 14,915 | 0 |
| drafts of up to 16, ended where they stop paying (R184) | 18.0 / 21.7 / 15.1 | 14,905 | 0 |
| **the plan of `serve.ps1`, 128K** | **19.0 / 27.0 / 15.4** | 14,906 | 0 |

- **The short draft context** is that of R207: 32K tokens, and only the tail of a prompt (`LLAMA_MTP_CTX=32768`, `LLAMA_SPEC_PREFILL_SPARSE_STRIDE=0`). At 262K it takes 64 MiB instead of 512.
- Longer drafts do not help: the head is right for about 3.5 tokens per pass.
- ngram-v2 found nothing to draft in these answers. For rewriting a file it should pay a lot here, 60 tokens for one pass, but its buffers spilled 400 MiB. Not measured.

At 262K, a prompt of 200K tokens, drafts of 4, the draft's KV in RAM as well: read at 711 t/s, written at 5.9 / 6.5 / 5.7 t/s, the hidden record found, peak 14,912 MiB, no spill.

## 5. Checks

| Check | Result |
| --- | --- |
| Logits before and after, ten batches of 1 to 1,024 tokens | the same bits |
| `lab ext repeat readme-qwen38-mtp-1card-rocm`, 128K | 0 of 71 repeated requests differ |
| Texts with and without MTP, where the chat before them is the same | equal, but the last 3 of 55 characters of the warm-up |
| `readme-q4-1card-rocm` L1, whose KV is in RAM too | 92.8 t/s, 92.2-92.5 before; answers right |
| `lab gate rocm` | 12 of 12 pass, bitwise equal to the golden texts |

One run per number. `serve.sh` was not changed: nothing here was measured on Linux.

## 6. What it means for R212

The groups are not needed for prompts, and up to about 60K tokens MTP over the full KV is as fast as they were expected to be, without any loss. Deeper, a pass is the size of the KV over 13.4 GB/s:

| Tokens in the context | A pass, s | MTP over the full KV, t/s | Groups of R212 (estimate) |
| ---: | ---: | ---: | ---: |
| 62K | 0.16 | 15-27 (measured) | 29 |
| 100K | 0.25 | about 11-16 (estimate) | 28 |
| 200K | 0.5 | 6 (measured, drafts of 4) | 24 |
| 262K | 0.64 | about 5 (estimate) | 23 |

**A way to keep the answer exact there too:** the groups write a draft of 30-50 tokens, and one pass over the full KV checks it. Their first choice agrees in about 98.5-99% of the tokens, so most of a draft should stand. By calculation that is about
12 t/s at 262K and 19 at 100K, with the same text as the full KV. This needs R212 in the engine, but turns its error into a matter of speed. [R214](R214_drafts_by_groups.md) measured the errors and
adds MTP on top of the groups: 17-25 t/s at 262K by calculation.

Several tokens at a time cost the processor about as much each as one alone: 5.7 ms for one, 20.6 for four, 38 for eight (3,000 cells per KV head, half of them shared with the token before).
