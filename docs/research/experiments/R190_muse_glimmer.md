# R190: Muse Glimmer 1.5 30B on two 16 GB cards, and attention without a mask (2026-12-25)

## Status

| | |
| --- | --- |
| State | done: the model runs on ROCm with `serve.ps1 muse`, up to 475K context |
| File | `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q6_K_XL, 26.25 GB, no drafter (user decision, 2026-12-25) |
| Speed | agent sessions: 80K tokens read at 1738 t/s and 22-23 t/s written at 128K, 435K tokens at 1076 t/s and 20 t/s at 475K ([section 5](#5-measurements)) |
| Later | [R191](R191_two_cards_one_layer.md): both cards on every layer, 42 t/s at 128K and 37 t/s at 475K. The numbers here are with the cards in turn (`LLAMA_TP=0`) |
| Side effect | Qwen3.8 reads a 102K prompt at 1547 t/s instead of 1261, with MTP at 1325 instead of 1221 |
| Not measured | images |

Harness: `build_logs/muse/` (git-ignored): `smoke.py` (server checks), `kld.py`, `fit.py`, `favar.ps1`, `rpccheck.ps1`.

## 1. The model

`meta-models/Muse-Glimmer-1.5-30B` (2026-12-18, Apache 2.0) replaces 1.0 from August. Dense, 52 layers, width 6656, FFN 19968,
vocabulary 202,048, 1M context, image and video input through a separate projector. Three of four layers see a window of 2048
tokens; 13 layers see everything, without RoPE. 32 query heads share two KV heads of 128, so a token takes 6.5 KiB of f8 KV,
against 32 KiB with Qwen3.8.

There is no MTP head. The only published drafter is DFlash-2, which `AGENTS.md` lists as closed. ngram-v2 needs no head and works.

## 2. Which file

Unsloth, against the BF16 file, 695K tokens in 10 areas (`unsloth.ai/docs/models/muse-glimmer`, read 2026-12-25). Not repeated here.

| File | GB | KLD | Top-1 | Top-1 at 32K |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 29.61 | 0.0054 | 98.60% | 97.14% |
| **UD-Q6_K_XL** | 26.25 | 0.0066 | 98.33% | 96.75% |
| UD-Q5_K_XL | 21.78 | 0.0105 | 97.49% | 95.90% |
| UD-Q5_K_L | 19.77 | 0.0129 | 97.14% | 95.31% |
| UD-IQ4_XS | 15.68 | 0.0312 | 94.86% | 92.41% |
| UD-Q4_K_XL (Meta's INT4, trained) | 15.69 | 0.0668 | 91.21% | not given |

- At 128K UD-Q6_K_XL and Q8_0 agree with BF16 equally often (98.74%).
- The trained 4-bit files are a different model, so KLD against BF16 overstates their loss. Meta gives an average accuracy loss of
  2.0% for INT4 and 1.3% for NVFP4.
- The estimate before the port gave Q6 128K of context and Q5 the longer ones. It took the overhead of Qwen3.8, half of which was the
  attention mask. Without the mask (section 4) Q6 holds 475K.

## 3. The port

- Architecture `muse-glimmer` (`src/models/muse-glimmer.cpp`), tokenizer pre-type `inkling2` (the o200k pattern; the same tokens as the
  original tokenizer on 7 texts, Russian among them), chat format with reasoning and tool calls, three gaps of the Jinja engine.
- **The window cache stays in f16** whatever the KV type is (`LLAMA_KV_SWA_F16=0`: off). It holds a few thousand cells however long the
  context is, takes 117 MiB on both cards together, and cuts the error of f8 KV from 0.0053 to 0.0020.
- **The plan** (`serve.ps1 muse`): ROCm, both cards, default context 262,144. Keys in f16 and values in f8 where that fits (up to
  256K), else both in f8 (475K). Both cards stay inside the WDDM budget. `-Mtp` is turned off with a note.
- `reasoning_effort` is low, medium, high or xhigh; the lanes use low.

KL divergence against upstream with f16 KV, same file, wikitext-2:

| KV of the 13 global layers | 4 x 4K tokens | same top-1 | 1 x 32K tokens, against the fork without flash attention |
| --- | ---: | ---: | ---: |
| K f16, V f16 | 0.0008 | 98.97% | 0.0003 |
| **K f16, V f8** (up to 256K) | 0.0010 | 99.01% | 0.0005 |
| **K f8, V f8** (475K) | 0.0020 | 98.56% | 0.0014 |
| K f8, V f8, the window in f8 too | 0.0053 | 97.67% | - |

## 4. Attention

The first version read a prompt at 100K of context at 896 t/s and wrote 18.4 t/s. The 13 global layers took 49% of the prompt time.
Four changes, all in shared code. Each has a switch in [ENV_VARS.md](../ENV_VARS.md).

1. **Tiles over the query heads.** With 16 query heads on one KV head, a decode step loads K and V once for all 16 instead of once per head.
   Existed for heads of 256, now also for 128. Writing at 98K: 18.4 -> 21.4 t/s.
2. **Bodies of eight waves for heads of 128**, and the f16 window layers on the matrix units: 3.0 -> 1.56 ms per window layer and
   1024 tokens, 27.2 -> 21.9 ms per global layer with f8 keys at 50K cells.
3. **Cell ranges instead of the mask.** In a chat every token sees one run of cells, so the mask is two numbers per row: the first cell and
   the count. The dense mask of 262K cells and 1024 rows takes 1 GiB in f32 on the host, and 512 MiB in f16 on each card, filled and sent with every
   ubatch. The kernel now also skips tiles outside the range. `ggml_flash_attn_ext` takes an I32 tensor `[2, rows]` for it.
4. **Two pipeline copies** (`GGML_SCHED_PIPELINE_COPIES=2` in the plan): the first card starts the next ubatch while the second still
   works. It was too expensive while each copy held a mask.

| State | Prompt at 98-100K, t/s | Writing there, t/s |
| --- | ---: | ---: |
| first version | 896 | 18.4 |
| 1 and 2, masks written in f16 at once | 963 | 21.7 |
| + 3, cell ranges | 1165 | 21.7 |
| + 4, two copies | 1256 | 21.7 |

(`llama-bench`, K f16, V f8, ubatch 1024, prompts of 4096 tokens at that depth.)

Peak memory per card in MiB, budget 15,420:

| Context, KV | with the mask | with ranges |
| --- | ---: | ---: |
| 128K, K f16 V f8 | 14,273 / 14,087 | 13,604 / 13,805 |
| 256K, K f16 V f8 | 15,727 / 15,015 | 14,181 / 14,478 |
| 475K, f8 | 16,010 / 15,801 and 3.9 GB in RAM | **14,454 / 14,811** |

**Where ranges apply:** flash attention on ROCm with f8 values, one sequence, every attention node of the graph on a card that takes
them. Everything else gets the dense mask, now in f16 from the start: Vulkan, RPC, several sequences, images (cells of one position
hide from each other), models with their own cell selection (Qwen4, NemoChonk). The log says `Flash Attention mask: cell ranges` or `dense`.

Not taken: 32 columns per block instead of 16 (34.9 ms and more against 21.9).

Ranges and the mask do not give the same bits: the compiler regroups sums another way and the fp8 softmax rounds after that. Both
repeat themselves exactly, and both are equally far from upstream (KLD 0.00107 with the mask, 0.00103 with ranges).

## 5. Measurements

Stock cards, `serve` plans, one run each, 2026-12-25. Every check of the agent sessions passed but two, both explained below: the host buffer and the first word at 475K.

| `lab agent`, first read | Context | Reading | First word: median / worst | Writing: short / long | A file back | Work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse, 80,490 tokens (medium) | 128K | 1738 t/s, 46.5 s | 1.19 / 15.5 s | 21.9 / 22.9 t/s | 80 t/s | 438 s |
| Muse, 435,337 tokens (max) | 475K | 1076 t/s, 404.8 s | 2.29 / 32.5 s | 20.0 / 20.1 t/s | 70 t/s | 519 s |
| Muse, 15,857 tokens (quick) | 475K | 1964 t/s, 8.3 s | 0.70 / 3.6 s | 22.6 t/s / - | 109 t/s | 195 s |
| Qwen3.8, 101,776 tokens (medium) | 128K | 1547 t/s, 65.8 s | 0.48 / 15.9 s | 32.1 / 29.0 t/s | 195 t/s | 161 s |
| the same on 2026-12-23 | 128K | 1261 t/s, 80.7 s | 0.81 / 21.1 s | 29 / 27 t/s | 162 t/s | 192 s |
| Qwen3.8 with MTP, 101,776 tokens (medium) | 128K | 1325 t/s, 76.8 s | 1.08 / 18.8 s | 61.9 / 52.4 t/s | 241 t/s | 127 s |
| the same on 2026-12-23 | 128K | 1221 t/s, 83.4 s | 1.13 / 21.0 s | 58 / 48 t/s | 193 t/s | 135 s |
| Qwen3.8, 232,603 tokens (max) | 262K | 1106 t/s, 210.3 s | 0.64 / 30.1 s | 23.5 / 23.4 t/s | 141 t/s | 238 s |
| the same on 2026-12-23 | 262K | 822 t/s, 283.0 s | 1.13 / 42.5 s | 23 / 23 t/s | 116 t/s | 274 s |

| `readme-muse`, 98K context | Prompt | Reading / writing |
| --- | ---: | ---: |
| L1 | 6,648 | 2148 / 22.8 |
| L3 | 52,626 | 1973 / 22.2 |

The L3 lanes of Qwen3.8 (`readme-qwen38-rocm`, `readme-qwen38-mtp-rocm`, 98K context, 64,287 tokens) against 2026-12-20:

| Qwen3.8 | before | now |
| --- | ---: | ---: |
| without MTP | 1512 / 34 | 1779 / 34.5 |
| with MTP | 1473 / 61 | 1629 / 69.6 |

On one ROCm card Qwen3.8 IQ4_XS gets ranges too (1103 / 40 after a 31K prompt). Its MTP plan has q4_0 KV, so it keeps the dense mask, and it still
does not fit; `serve.ps1` now turns MTP off there ([RESULTS](../../RESULTS.md)).

- **Muse at 475K, full session:** 8 of 8 records, 3 of 3 recalls, 13 of 13 tool calls, no spill, peak 15,054 / 14,345 MiB. One check failed: the first
  word of two answers came after 3.6 and 4.4 s, the limit is 3 s plus the new text. Before both the bench counted 1,061 and 1,757 tokens as read
  again, after a long answer. At 128K the same happens and stays inside the limit. A single ubatch at 450K takes about 3 s, because the two
  cards have nothing to overlap.
- 475K with a prompt of 280,050 tokens (`smoke.py`): 1333 t/s, 3 of 3 hidden facts found, 21.2 t/s without drafts, peak
  15,054 / 14,345 MiB.
- Writing is limited by memory bandwidth: 23.6 GB of weights per token. Most of the work time is the model's reasoning.
- Of the wait for a first word 0.2 s are outside the server's timings.
- **Qwen3.8's host compute buffer grows once**, from 40 to 43 MiB. A prompt right after a rejected draft has two inputs of a few bytes that the
  reserve does not count, and the allocator adds 1/16 to a buffer that grows. The 552 MiB the mask needed used to hide it. It is
  ordinary RAM and costs nothing, so the bench now allows 4 MiB there (its check failed in both Qwen3.8 sessions at 128K).
  On a card any growth is still an error.

## 6. Checks

- `test-backend-ops -o FLASH_ATTN_EXT`, the new cases against the CPU: 42 of 42 (heads of 128 and 256, 1-1024 rows, mask and ranges).
- `lab gate rocm`: ok. KLD against upstream: Qwen3.8 0.0005, Qwen4 Q4 0.020, golden texts 4 of 4 for each model.
- `test-chat`, `test-chat-template`, `test-jinja` pass. CPU and Vulkan build.
- RPC, one card behind `rpc-server` on the same machine, Vulkan, Qwen3.8: PPL 6.6828, two local cards 6.6829.
- `smoke.py`: primes, Russian text, a tool call, a file edit, a prompt of 91K tokens, a second turn from the cache.

## 7. Next

- Why the end of a long answer is read again in the next request, and whether the cache can keep it.
- K and V loads and the product with V take most of a global layer now. A kernel that loads whole rows and transposes in registers instead
  of the matrix loads of rocWMMA may be faster.
- The visible range is found by a scan over all cells for each token; it could be kept up to date instead.
- Images: `mmproj` (2.06 GB in Q8_0) and upstream #35153.
- Vulkan: ranges are in [DEFERRED.md](../../../DEFERRED.md).
