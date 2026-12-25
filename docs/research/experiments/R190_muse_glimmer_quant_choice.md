# R190: Muse Glimmer 1.5 30B, which file to run on two 16 GB cards (2026-12-25)

## Status

| | |
| --- | --- |
| State | open: research only, nothing downloaded, ported or measured here |
| Best result | proposal: `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q6_K_XL (26.25 GB) up to 128K, UD-Q5_K_XL (21.78 GB) for 256K-475K |
| Open question | does UD-Q6_K_XL hold 256K inside the WDDM budget with a smaller ubatch |
| Next step | the user's decision on the file and on drafting; then the port and a memory measurement at 128K |

Harness: `build_logs/muse/` (git-ignored): `gguf_head.py` reads tensor lists of remote GGUF files, `fit.py` computes section 3.

## 1. The model

`meta-models/Muse-Glimmer-1.5-30B` (2026-12-18, Apache 2.0) replaces 1.0 from August. Dense, 52 layers, width 6656, FFN 19968,
vocabulary 202,048, 1M context, image and video input through a separate projector. Three of four layers see a window of 2048
tokens; 13 layers see everything, without RoPE. Two KV heads of 128: 6.5 KiB of f8 KV per token, against 32 KiB for Qwen3.8.

There is no MTP head. The only published drafter is DFlash-2 (2.8B, 1.88 GB in 4 bit), which `AGENTS.md` lists as closed.
ngram-v2 needs no head; its rollback over a window cache has to be checked.

## 2. Published quality

Unsloth, against the BF16 file, 695K tokens in 10 areas (`unsloth.ai/docs/models/muse-glimmer`, read 2026-12-25). Not repeated here.

| File | GB | KLD | Top-1 | Top-1 at 32K |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 29.61 | 0.0054 | 98.60% | 97.14% |
| UD-Q6_K_XL | 26.25 | 0.0066 | 98.33% | 96.75% |
| UD-Q5_K_XL | 21.78 | 0.0105 | 97.49% | 95.90% |
| UD-Q5_K_L | 19.77 | 0.0129 | 97.14% | 95.31% |
| UD-IQ4_XS | 15.68 | 0.0312 | 94.86% | 92.41% |
| UD-Q4_K_XL (Meta's INT4, trained) | 15.69 | 0.0668 | 91.21% | not given |

- At 128K UD-Q6_K_XL and Q8_0 agree with BF16 equally often (98.74%).
- The trained 4-bit files are a different model, so KLD against BF16 overstates their loss. Meta gives an average accuracy loss of
  2.0% for INT4 and 1.3% for NVFP4. They remain the lossy choice, and NVFP4 ran at 79 t/s here on ROCm 7.2.
- AtomicChat's Q6_K (22.87 GB, no importance matrix) was measured on other text and cannot be placed in this table.

## 3. Memory and speed, estimated

Two cards, 30,840 MiB of WDDM budget. Weights without the token embedding (the fork moves it to RAM when a card gets tight), f8 KV,
plus the overhead measured on Qwen3.8 at ubatch 1024: 3.1-5.4 GiB at 128K, 4.2-6.3 at 256K, 6.1-7.8 extrapolated for 475K.
Speed is bytes per token at the 529 GB/s that Qwen3.8 reaches without drafts.

| File | Weights, MiB | Spare at 128K | Spare at 256K | Spare at 475K | Writing at 64K, no drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 26,865 | -2480..-44 | -4200..-2017 | no | 18.5 t/s |
| UD-Q6_K_XL | 23,655 | 730..3166 | -990..1193 | no | 20.9 t/s |
| UD-Q5_K_XL | 19,393 | 4992..7428 | 3272..5455 | 329..2080 | 25.4 t/s |
| UD-Q4_K_XL | 14,226 | 10,159..12,595 | 8439..10,622 | 5496..7247 | 34.3 t/s |

The overhead belongs to another model with recurrent state and other layer sizes. Treat a spare below ~1 GiB as "measure first".

## 4. Port

- Missing: the architecture (`muse-glimmer`, 188 lines upstream), the `inkling2` tokenizer pre-type, the chat template and tool parser.
- Present: the window KV cache (`llama-kv-cache-iswa`), kernels for every tensor type of these files (Q8_0, Q6_K, Q5_K).
- To check: f8 KV with 16 query heads per KV head, and long-context attention sums in half precision (upstream #35562, #35767).
- Images need `mmproj` (2.06 GB in Q8_0) and upstream #35153; next to UD-Q6_K_XL at 128K it
  may not fit (730..3166 MiB spare).
