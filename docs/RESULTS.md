# Detailed results

Full benchmark tables moved from the main README on 2026-12-05. The README keeps
the headline numbers; this file keeps the settings behind them.

- [Current tables](#current-tables): the `serve` plans of all models, ngram drafts, agent sessions, ROCm against
  Vulkan, quality. Moved from the README on 2026-12-23.
- [Performance Summary](#performance-summary): older tables by level, and the comparison with upstream.
- [Reproducing the ROCm results](#reproducing-the-rocm-results).

## Current tables

### L3: 64K prompt, every plan (ROCm 2026-12-27)

The quick speed check, kept next to the [agent sessions](#agent-sessions) of the README: one prompt and one answer per run, so
it covers every plan, one-card plans included, and compares builds and versions directly. Run it with
`python -I scripts/lab/lab.py lane <readme-lane> --levels 3`.

Tokens per second, reading / writing: one long prompt, then 256 tokens of answer (`lab lane readme-*`), the `serve` plans, 8-bit KV, stock cards. Temperature 0.2 and top-p 0.9 in all rows, `reasoning_effort` low for NemoChonk and Muse Glimmer.
These are settings of the bench, not [what the authors recommend](#one-card-475k-of-context-rocm-2026-12-28).

| Machine | Model | ROCm | Vulkan | Where the model is |
| --- | --- | ---: | ---: | --- |
| 2 cards | Qwen4-35B-A3B Q4 | **7846 / 127** | 4905 / 100 | VRAM |
| 2 cards | Qwen4-35B-A3B Q4, MTP | **7632 / 190** | 4862 / 134 | VRAM |
| 2 cards | Qwen4-35B-A3B Q6 | **7576 / 114** | 4909 / 94 | VRAM |
| 2 cards | Qwen3.8-27B Q4_K_M | **2146 / 58** | 1431 / 29 | VRAM |
| 2 cards | Qwen3.8-27B Q4_K_M, MTP | **2119 / 96** | 1503 / 58 | VRAM |
| 2 cards | **NemoChonk Nano 95B-A7B** Q4_K_XL | 2372 / 66 | no plan | 5 expert layers in VRAM, 9 in RAM, 14 on NVMe |
| 2 cards | **NemoChonk Nano 95B-A7B** Q4_K_XL, MTP, 128K context | 2348 / 68 | no plan | the same, fewer experts cached |
| 2 cards | Muse Glimmer 1.5 30B Q6_K_XL | 1968 / **44** | no plan | VRAM |
| 1 card | Qwen4-35B-A3B Q4 | **5254 / 92** | 2582 / 71 | KV and all experts in RAM, 57% of them cached in VRAM |
| 1 card | Qwen4-35B-A3B Q4, MTP | **5071 / 111** | not measured | the same, 50% cached |
| 1 card | Qwen4-35B-A3B Q6 | **4501 / 75** | 1980 / 61 | KV and 34 of 40 expert layers in RAM |
| 1 card | Qwen3.8-27B IQ4_XS, 31K prompt | 1343 / 35 | not measured | VRAM, 48K context |
| 1 card | Qwen3.8-27B IQ4_XS, MTP, 31K prompt | does not fit | 866 / 57 | VRAM, 48K context |

- ROCm: all rows measured on 2026-12-27 on commit `463f5d315`, one run each, every answer correct. Vulkan: 2026-12-20 on two cards, 2026-12-15 on one, on the board before. The prompt is the same text for all:
  64K tokens, 53K for NemoChonk and Muse Glimmer.
- **Another mainboard since that evening** (ASUS GA35DX instead of MSI X570 ACE): both cards have PCIe 4.0 x8, 13.4-13.8 GB/s each way. Before, one of them had x4 and 7.2 GB/s. The RAM is slower, 3000 MT/s
  instead of 3933, since this board cannot raise its voltage. The same day on both boards, reading / writing (the Qwen4 rows before were measured just before
  [R202](research/experiments/R202_halves_and_three_bugs.md), which did not change their speed):

  | Plan | Before | Now | |
  | --- | ---: | ---: | --- |
  | Qwen4 Q4, 2 cards | 7471 / 126 | **7846 / 127** | reads 5% faster |
  | Qwen4 Q4, 2 cards, MTP | 7287 / 191 | **7632 / 190** | reads 5% faster |
  | Qwen3.8, 2 cards | 2100 / 58 | 2146 / 58 | reads 2% faster |
  | Qwen3.8, 2 cards, MTP | 2071 / 92 | 2119 / **96** | writes 5% faster |
  | Muse, 2 cards | 1913 / 43 | 1968 / 44 | reads 3% faster |
  | NemoChonk, 2 cards | **2472 / 68** | 2372 / 66 | 4% slower, 2% slower |
  | NemoChonk, 2 cards, MTP | **2457 / 71** | 2348 / 68 | 4% slower, 4% slower |
  | Qwen4 Q4, 1 card (x8 before, too) | 5309 / 92 | 5254 / 92 | the same |
  | Qwen4 Q4, 1 card, MTP | 5065 / 110 | 5071 / 111 | the same |

- NemoChonk is the only one that lost: the processor computes some of its experts out of RAM. A desktop also held 427 MiB on the first card this time, so 400 MiB fewer experts were cached there. How much each of the two
  costs is not measured. Its 7K prompt is read 17-20% faster than before (1597 and 1601 t/s).
- **Q6 on two cards now fits into VRAM with its KV cache**: the cards report 62 MiB more memory on this board. That and R196-R200, with which it had not been measured, make 7576 / 114 out of 4721 / 96. It fits with only
  29 MiB to spare on the first card.
- Q6 and Qwen3.8 on one card gained from newer code, not from the board: 4351 / 64 and 1103 / 40 before. Qwen3.8 wrote 40 then because 55 of its 251 tokens came from ngram drafts; this answer had none.
- **Qwen4 Q4 reads 26-39% faster since [R196](research/experiments/R196_one_card_long_prompts.md)**, Q6 on one card 35% (before: 5524, 5334, 3672, 3219 and 2864 t/s from top to
  bottom). Earlier the same day one card had gained 1.4-1.8x, mostly from a prompt batch of 8192 tokens
  ([R194](research/experiments/R194_one_card_prompts.md)).
- **Qwen3.8 reads 6% faster and prompts of 400-1024 tokens 17-38% faster since [R197](research/experiments/R197_dense_prompt_kernels.md)**, Qwen4 Q4 on two cards 3%.
  How fast Qwen3.8 writes here depends on the ngram drafts its answer allows: 53 t/s without any, 58 when they give 47 of 256 tokens. With MTP it wrote 92 on 2026-12-25 already; since then the answer
  quotes the prompt, 341 of 517 draft tokens were proposed in vain, and it was 86 before [R202](research/experiments/R202_halves_and_three_bugs.md).
- **One card writes faster since [R198](research/experiments/R198_expert_pool.md)**: one pool of cached experts for all layers, and MTP pays there now. After short
  prompts Q4 writes 94 t/s instead of 82, with MTP 108; Q6 70 instead of 66.
- **Qwen4 writes 8-19% faster since [R199](research/experiments/R199_decode_kernels.md)**: fewer and cheaper kernels per token. Before, from top to bottom: 103, 128, 83 and
  90 t/s. After short prompts two cards write 123 t/s, with MTP 168, one card 102 and 125.
- **All ROCm models write faster since [R200](research/experiments/R200_no_idle_device.md)**: the cards no longer stand idle between two graphs. After short prompts Qwen4 Q4 writes 128 t/s on two
  cards, with MTP 185, one card 105 and 134; Qwen3.8 and NemoChonk with MTP +4%.
- **Qwen4 Q4 on two cards writes 8-14% faster since [R201](research/experiments/R201_output_halves.md)**: each card computes one half of the logits. After short prompts 139 t/s, with MTP 212. The table
  holds both steps: 114 and 152 before them.
- **Qwen3.8 with MTP and NemoChonk write 6-12% faster since [R202](research/experiments/R202_halves_and_three_bugs.md)**, which does the same for them. After short prompts Qwen3.8 with MTP writes 108 t/s instead
  of 96, NemoChonk 75 instead of 71, with MTP 88 instead of 81. After the 64K prompt NemoChonk went from 63 to 68 and with MTP from 64 to 71 on the board before, together with R199 and R200. Muse gains 1% in writing.
- **NemoChonk on two cards reads long prompts about a quarter faster since [R240](research/experiments/R240_nemochonk_early_experts_and_ring.md)**: 3001 t/s instead of 2378 behind 55K tokens with MTP. It writes 4-7% faster there and 10-11% faster on one card. The lane of this table
  gives 2911 / 74 then, with MTP 2939 / 84. The tables and the agent sessions are older than that.
- **And another quarter since [R241](research/experiments/R241_nemochonk_expert_kernel_and_16k_batches.md)**, with a kernel for its experts and batches of 16384 tokens: 3641 / 73 in the lane of this table, with MTP 3688 / 86.
  One card reads 30K tokens at 2930 t/s instead of 1971.
- **13-16% more since [R242](research/experiments/R242_nemochonk_prompt_kernels.md)**, with one step each for the inputs of linear attention and for the residual streams: 4217 / 76 in the lane of this table, with MTP 4183 / 81. One card reads 30K tokens at 3356 t/s.
- **8-9% more since [R243](research/experiments/R243_nemochonk_indexer_in_prompts.md)**, with a kernel for the search in long contexts: 4594 / 75 in the lane of this table, with MTP 4514 / 90. The gain grows with the length: 14% behind 94K tokens (5475 t/s). One card reads 55K tokens at 3409 t/s instead of 2959.
- **Another 7-8% since [R245](research/experiments/R245_delta_net_prompt_kernel.md)**, with a kernel for linear attention that leaves out what is zero: 4909 / 76 in the lane of this table, with MTP 4895 / 91. One card gains 1-2%. Qwen4 Q4 has the same kernel and reads 2.6% faster than the table says.
- **3% more since [R246](research/experiments/R246_nemochonk_streams_in_one_step.md)**, with the residual streams of a block in one step: 5056 / 76 in the lane of this table, with MTP 5031 / 91, and 5% behind 88K tokens (5869 t/s). One card reads 50K tokens at 3793 t/s instead of 3659, there the link to the RAM is the limit now.
- **NemoChonk without MTP returns changed files faster since [R250](research/experiments/R250_what_one_model_has_and_another_lacks.md)**, with drafts from the text: a source file and a Russian text with
  corrections 90-93 -> 116-130 t/s on two cards, 67-72 -> 85-90 on one (128K of context; 63-71 -> 70-79 at 475K, where new text loses 2%). Qwen4 Q6 on two cards writes 4% faster,
  code 4-6%. The agent sessions in the README are older than this.
- **One card reads NemoChonk 10-26% faster since [R247](research/experiments/R247_nemochonk_batch_in_parts.md)**: batches of 32768 tokens go through each layer in parts, and the experts cross the link once for all of them. 4680 t/s behind 30K tokens and 4677 behind 50K at 475K of context, with MTP at 256K 4016 and 4595. Two cards are unchanged.
- **NemoChonk reads prompts of 9K to 20K tokens 3-4% faster since [R248](research/experiments/R248_nemochonk_early_transfer.md)**, 50K about 1%: the experts start over the link when the prompt begins. The tables here were measured without it.
- **One card reads NemoChonk 6-9% faster since [R249](research/experiments/R249_nemochonk_matrices_read_f16.md)**: 5456 t/s behind 30K tokens and 5216 behind 65K at 256K of context (4998 and 4898 before), two cards 2-3% (6411 behind 81K). The q8_0 matrices read their input as f16. The tables here were measured without it.
- **Two cards read NemoChonk in batches of 32768 tokens since 2027-01-01** ([R249](research/experiments/R249_nemochonk_matrices_read_f16.md), section 5), as one card does: 13% faster behind 19.5K tokens (4668 t/s), 9% behind 83K (6750), 10% behind 116K (7066), 1-4% slower between 31K and 47K.
  The tables here were measured without it.
- **Qwen4 Q4 at 475K writes 10% faster since [R203](research/experiments/R203_halves_without_a_copy.md)**: 135 t/s instead of 123 after short prompts. No card holds a part of the output matrix twice any more, so the halves fit
  there too. The other rows of the table keep their speed.
- **Q6 on two cards only just fits.** Other programs may hold up to 127 MiB on the first card; with more the plan put two expert layers in RAM, and it read about 3870 and wrote 86
  (on the board before).
- **What moved since the last table:** Muse Glimmer read 1973 and wrote 22 before both cards worked on every layer ([R191](research/experiments/R191_two_cards_one_layer.md)). Qwen3.8 on two cards got the same in [R192](research/experiments/R192_qwen38_both_cards.md); before it 1779 / 35, with MTP 1629 / 70.
  Qwen4 Q4 with MTP wrote 126-136 in earlier runs; how many drafts are accepted (150 of 270 this time) depends on the text. NemoChonk wrote 56 before
  [R189](research/experiments/R189_nemochonk_small_ops.md) and 60 (64 with MTP) before [R195](research/experiments/R195_nemochonk_short_prompts.md).
- **Short prompts of NemoChonk are read 2-4x faster** since R195, here with MTP at 128K: 120 tokens in 0.39 s (1.09 before), 500 in 0.62 (2.49),
  1000 in 0.88 (2.95), 4000 in 2.32 (4.31). Since [R244](research/experiments/R244_nemochonk_short_prompts_overlap.md) another 7-23% faster on one card (4000 tokens at 2398 t/s instead of 1956) and 8-15% on two (2854 instead of 2595).
- **An x4 slot costs plans with experts in RAM a lot.** On the board before one card had one: Qwen4 Q4 read and wrote 3762 / 65 there and Q6 2239 / 48 (2026-12-26), 5309 / 92 and 4351 / 64 in the x8 slot.
  Vulkan: 1667 / 52 and 1155 / 40 against 2582 / 71 and 1980 / 61.
- **Qwen3.8 with MTP on one ROCm card does not fit with its KV in VRAM.** At 48K of context the 8K prompt was read at 115 t/s. At 32K it was fine (1159 / 54), but
  after a 31K prompt it wrote at 9 t/s. From 64K of context on it runs with the KV in RAM and MTP ([R216](research/experiments/R216_drafts_by_groups_in_the_server.md)): see
  [one card, 475K](#one-card-475k-of-context-rocm-2026-12-28).
- **Qwen3.8 on one card without `-Ctx`** takes 64K on ROCm since 2026-12-29. One question about a text of 32,810 tokens each, reading / writing, all answers right:

  | Plan | t/s | VRAM, MiB |
  | --- | ---: | ---: |
  | **ROCm, 64K, MTP with the KV in RAM (the default)** | 1564 / 49 | 14,970 |
  | ROCm, 48K, no MTP | 1603 / 37 | 15,675 |
  | ROCm, 48K, MTP with 10 of 16 KV layers in RAM | 1589 / 36 | 15,090 |
  | Vulkan, 48K, MTP | 873 / 62 | 15,056 |

  Up to 48K Vulkan still writes faster, because there MTP and the KV fit into VRAM together: `.\serve.ps1 qwen38 -Mtp -Devices Vulkan1`.
- **NemoChonk** writes faster in longer answers and after short prompts. The first long prompt after a start read at 1870 until
  [R186](research/experiments/R186_weights_check.md); the check of the weights now reads the whole file first, so the experts come from the file cache (2479). Upstream on this machine read a 46K prompt at 537 t/s and wrote 16.5-19.5.
- **Copied text is much faster.** `ngram-v2` drafts, on by default, propose text the conversation already holds. Eight
  file edits with Qwen4 Q4: 117 t/s without drafts, **391** with them, **448** together with MTP. Prose stays the same
  ([table](#with-and-without-ngram-drafts)).

### Benchmarks of other projects (ROCm, 2026-12-28)

Other people's prompts and formulas on our server; no other engine was run. Reading / writing in tokens per second. All tables, the values of 2026-12-25 and a comparison with
published numbers of others: [R206](research/experiments/R206_tests_again.md); how the tools are run: [R193](research/experiments/R193_external_tests.md).

| Cards | Model | Strata's requests, 16K | llama-benchy, 32K deep, no drafts | llama-bench, 8K, no drafts | BetterBench `--quick`, writing |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | Qwen4-35B-A3B Q4 | 8427 / 201, MTP | 7334 / 131 | 8483 / 130 | 217, MTP |
| 1 | Qwen4-35B-A3B Q4 | 5661 / 117, MTP | 5312 / 102 | - | - |
| 2 | Qwen3.8-27B Q4_K_M | 2475 / 89, MTP | 2319 / 59 | 2719 / 61 | 115, MTP |
| 1 | Qwen3.8-27B IQ4_XS | 1416 / 36 | 1291 / 35 | - | - |
| 2 | NemoChonk Nano 95B-A7B, 12K tokens | 2034 / 76, MTP | - | - | 100, MTP |
| 2 | Muse Glimmer 1.5 30B Q6_K_XL, 11K tokens | 2166 / 45 | - | 2200 / 45 | 49 |

### One card, 475K of context (ROCm, 2026-12-28)

One RX 9070 XT, 8-bit KV, the plans of `serve.ps1 <model> -Ctx 486400 -Devices ROCm1`, 64 GB of RAM. Tokens per second, one run each
([R210](research/experiments/R210_one_card_475k.md)).

| Model | Writing after short prompts | Prompt that fills the context | Reading it | Writing after it |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | 99 | - | - | - |
| Qwen4-35B-A3B Q4, MTP | 131 | 457K | 3392 (135 s) | 97-103 |
| Qwen4-35B-A3B Q6 | 80 | - | - | - |
| Qwen4-35B-A3B Q6, MTP | 90 | 457K | 3037 (150 s) | 76-80 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL | 55 | 429K | 1337 (321 s) | 45-46 |
| **Qwen3.8-27B IQ4_XS**, MTP, 262K (its largest context) | - | 250K | 1067 (234 s, [R223](research/experiments/R223_prompt_weights.md)) | 23-32 ([R224](research/experiments/R224_draft_passes.md)) |
| the same with 128K of context | - | 62K, half of it | 1468 (43 s) | 40-47 |

Qwen3.8 keeps its whole KV in RAM there. It writes drafts of up to 48 tokens on groups of KV cells, and one pass over the full KV checks them ([R216](research/experiments/R216_drafts_by_groups_in_the_server.md), 2026-12-29; before that 5-6 t/s behind 200K and more, [R213](research/experiments/R213_kv_in_ram_small_batches.md)). That pass takes the KV in pieces, as fast as the link brings it ([R220](research/experiments/R220_kv_in_pieces.md)), and packed without loss to 0.83 of its bytes ([R221](research/experiments/R221_packed_kv.md)). Prompts are read with an own attention kernel ([R222](research/experiments/R222_prompt_attention.md), 625 t/s before it). Where the model repeats a file with changes, the earlier text is the draft ([R218](research/experiments/R218_copies_next_to_groups.md)): 57 t/s over three edits behind 250K tokens and 139 over four behind 62K. Up to 48K of context the KV stays in VRAM. Muse Glimmer Q6 does not fit on one card. The one-card rows of the [L3 table](#l3-64k-prompt-every-plan-rocm-2026-12-27) are older than these plans.

**All of this is at temperature 0 and without thinking.** As a user gets it, with thinking and the recommended sampling (temperature 1.0, top-p 0.95, top-k 20, min-p 0), 2026-12-30, answers of 384 tokens (1,024 behind 256K), writing in t/s over all of them ([R225](research/experiments/R225_shared_draws.md), one card: [R228](research/experiments/R228_check_beside_the_next_draft.md)):

| With MTP | Behind | Answers | Writing | from - to |
| --- | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B IQ4_XS**, one card, 128K of context | 62K | 6 | **31.1** (29.4 before R228, 11.3 before R225) | 27-36 |
| **Qwen3.8-27B IQ4_XS**, one card, 262K of context | 256K | 6 | **21.9** (19.9 before R228) | 18-29 |
| **Qwen4-35B-A3B Q4**, one card, 475K of context | 456K, read at 3395 | 3 of 1,024 tokens | **104** | 98-108 |
| **Qwen4-35B-A3B Q6**, one card, 475K of context | 456K, read at 3028 | 3 of 1,024 tokens | **78** | 74-82 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL, one card, 475K of context, without MTP, 2027-01-01 ([R249](research/experiments/R249_nemochonk_matrices_read_f16.md)) | 451K, read at 3489 (129 s; 3364 on 2026-12-31) | 3 of 1,024 tokens | **53** (45 on 2026-12-30, behind 468K read at 1287) | 52-53 |
| Qwen3.8-27B Q4_K_M, two cards | 62K | 6 | 82 | 77-89 |
| Qwen4-35B-A3B Q4, two cards | 62K | 6 | 182 | 172-191 |
| NemoChonk Nano 95B-A7B Q4_K_XL, two cards (1.0 / top-p 1.0 / min-p 0.005) | 62K | 6 | 83 | 72-94 |
| Muse Glimmer 1.5 30B Q6_K_XL, two cards, ngram drafts only (1.0 / top-p 0.95 / top-k 64), before [R236](research/experiments/R236_muse_reads_less.md) | 62K, read at 2016 | 6 | 44 | 43-45 |

Since R225 the draft draws its tokens with the same random numbers as the full model that checks it, so a long draft no longer breaks at the first token that is not the most probable one. The full model draws from its own distribution as before. Qwen4 Q4 on one card, not thinking, at temperature 1.0: 114-122 against 123 t/s at temperature 0 (before R225).

Temperature 0 is there to compare runs, not to be used. What the authors recommend (model cards, read on 2026-12-30):

| Model | Temperature | top-p | top-k | min-p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B, Qwen3.8-27B, thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| the same, not thinking | 0.7 | 0.80 | 20 | 0 | 1.5 |
| NemoChonk Nano 95B-A7B | 1.0 | 1.0 | - | 0.005 | - |
| Muse Glimmer 1.5 30B (values in the GGUF file) | 1.0 | 0.95 | 64 | - | - |

The server takes temperature, top-p and top-k from the GGUF file when a client sends none, so for Qwen the thinking row. Its min-p is 0.05 then, because the Qwen files do not name one. The same holds for Muse Glimmer, and NemoChonk gets top-k 40, which its file does not name either. The measurements above send the values of the table instead.

### Long context, older measurements (2026-12-22)

| Model | Machine | Context | Prompt | Reading | Writing |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | 2 cards, ROCm | 475K | 462K | 3480 (133 s) | 73-77 |
| Qwen4-35B-A3B Q4 | 2 cards, Vulkan | 475K | 462K | 3660 (126 s) | 64-68 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL | 2 cards, ROCm | 512K | 293K | 2270 (129 s) | 39.5 |
| **NemoChonk Nano 95B-A7B** Q4_K_XL | 2 cards, ROCm | 256K | 195K | 2458 (79 s) | 42; 33 in short agent turns |
| Qwen3.8-27B Q4_K_M | 2 cards, ROCm | 262K | 238K | 738 (323 s) | 22 |
| Qwen4-35B-A3B Q4 | 1 card (x8), Vulkan | 200K | 189K | 2394 (79 s) | 65 |

The Qwen rows on two cards come from the older session bench: the server reads a repository as tool results, then answers 10 turns and
finds 8 of 8 hidden records; writing is for turns where no draft was found. NemoChonk also found 8 of 8 in such a session
at 235K. Its 42 and 39.5 t/s are the mean of 1,500 tokens. Details: [agent sessions](#agent-sessions),
[NemoChonk](#nemochonk-nano-95b-a7b-rocm-2026-12-23), [R176](research/experiments/R176_rocm_475k_context.md),
[V174](research/experiments/V174_one_card_oom_external_report.md).

### NemoChonk Nano 95B-A7B (ROCm, 2026-12-23)

Writing is 45-60% faster since 2026-12-24 ([R184](research/experiments/R184_nemochonk_mtp.md),
[R185](research/experiments/R185_experts_on_the_cpu.md)): on 2026-12-25 the README lane gave 1453 / 54.6 and 2476 / 59.8, with MTP at 128K 1415 / 58.6 and 2480 / 63.7. The tables below are older.

UD-Q4_K_XL, 49.7 GiB of weights on two 16 GB cards with 64 GB of RAM: 5 expert layers in VRAM, 9 in pinned RAM, 14 read
from the NVMe drive (from the file cache after the first prompt). `serve.ps1 nemochonk`, KV `f8_e4m3`, ubatch 8192,
stock cards ([R177](research/experiments/R177_nemochonk_rocm.md)).

The README lane (`python -I scripts/lab/lab.py lane readme-nemochonk`), the synthetic texts of the other rows, 256K
context, one run, answers 4/4:

| Prompt | Written | Reading / writing |
| ---: | ---: | ---: |
| 6,609 (the 8K text) | 128 | 1411 / 33.7; since R179 558-563 / 34.8 |
| 53,322 (the 64K text) | 256 | 2482 / 35.7 |

The 8K row is not slower in use. The lane sends a request of 447 tokens first. Before R179 that one read every expert from the
drive (23.5 s), now it reads only those it needs (14.2 s), and the 8K prompt reads the rest: 26.0 s for both instead of 28.2.

As the first long prompt after a start (`--levels 3`, three runs) the second row reads 2273 / 35.8, 2276 / 35.9 and
2269 / 35.9.

Longer answers, one run each. "After the prompt" is the mean of the 1,360-1,500 tokens written right after it:

| Context | Prompt | Reading | Writing, 700 tokens after a short prompt | Writing after the prompt |
| --- | ---: | ---: | ---: | ---: |
| 98K | 60K | 2275 | 50.1 | 44.6 |
| 256K | 60K | 2434 | 48.9 | 43.8 |
| 256K | 195K | 2458 | 49.1 | 41.8 |
| 512K | 293K | 2270 | 47.0 | 39.5 |

- **Short answers are slower**: 36 t/s over the first 256 tokens after a long prompt, and 33 t/s in the turns of an agent
  session at 235K. That session (the older bench `lab longctx`) read its 235,239 tokens in 99 s and got 8 of 8
  records and 3 of 3 recalls right.
- The first prompt after a start also reads the disk layers from the drive, about 20 s once.
- Upstream on the same machine with automatic placement, a 46.5K prompt: 537 reading, 16.5-19.5 writing.
- KLD against upstream (wikitext-2, 2 x 8K tokens): 0.0013 with f16 KV, 0.0016 with f8, upstream against itself 0.0014.
- Reasoning cannot be switched off (`reasoning_effort` low, high or max).

### Vulkan, 8K and 64K prompts (2026-12-15)

Vulkan, KV `f8_e4m3`, 98K context unless noted. Cells: prompt reading / writing speed,
tokens per second; in brackets the previous measurement. Every run answers fixed questions
about its prompt correctly.

> **Limitation of this machine until 2026-12-27.** One card ran at PCIe 4.0 x4 (7.2 GB/s) instead of
> x8 (14.4 GB/s). With another mainboard both cards have x8, so the fault was in the board, not in the
> CPU. These tables were measured before. Plans that stream experts or KV from RAM over that link were slower
> on that card, so the "1 card" rows use the x8 card; a model that fits in the VRAM of both
> cards is not affected ([D168](research/experiments/D168_two_card_planner.md)).

- **Now**, 2026-12-15: the AM4 machine. Windows 11, Ryzen 7 5800X3D, 64 GB DDR4, two
  RX 9070 XT 16 GB, one of them at PCIe 4.0 x4 (above). The cards drive no display: the
  machine is reached by Remote Desktop, which renders on the CPU (see Tips under Run in the [README](../README.md#4-run)).
  "1 card" is the x8 card. One run per cell. Includes all decode work of
  [D165](research/experiments/D165_decode_research_plan.md), the two-card plan of
  [D168](research/experiments/D168_two_card_planner.md), the f32 accumulators of
  [D170](research/experiments/D170_qwen4_vulkan_precision.md), the ngram-v2 drafter of
  [D169](research/experiments/D169_ngram_v2.md), and the current model files (Qwen4 with
  the 2026-12-07 MTP update, the November Qwen3.8).
  - **These Vulkan tables were measured with both cards tuned in Radeon Software**: -90 mV on the
    voltage curve and a raised clock limit. That is not a code change, and part of the gain over the
    earlier numbers comes from it: the one A/B we have (Qwen3.8 Q4_K_M, 2 cards, 64K) read 1541 t/s
    and wrote 27.4 with the tuning against ~1460 / 26.2 without it, about +5%
    ([D168](research/experiments/D168_two_card_planner.md)). Since 2026-12-20 the cards run at
    stock: with the tuning the hot spot reached ~100 °C, and it is suspected of rare wrong results
    ([R173](research/experiments/R173_rocm_feature_parity.md) §3t). A stock card is a few percent
    below these tables; the ROCm comparison below is at stock on both builds.
- **(Before)**, 2026-12-11: Ryzen 7 7700, 32 GB RAM, the same cards in PCIe 5.0 x8 and x4
  slots, before D165. With 32 GB, Q6 on one card read 15 expert layers from NVMe.
- ngram-v2 drafts (on by default) find almost nothing to copy in these synthetic prompts, so
  they do not change these numbers. Where the answer does repeat the prompt - an agent rewriting
  a file - they change everything: see "With and without ngram drafts" below.

| Machine | Model (`serve` preset) | 8K prompt | 64K prompt | What the script does |
| --- | --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q6 (`q6`) | 4771 / 107 (2284 / 79) | 4390 / 102 (2395 / 78) | everything in VRAM (brackets: 12-11, the plan then kept KV and 4 expert layers in RAM) |
| 2 cards | Qwen4-35B-A3B Q4 (`q4`) | 4889 / 110 (4987 / 75) | 4763 / 106 (4933 / 71) | everything in VRAM |
| 2 cards | Qwen3.8-27B Q4_K_M (`qwen38`) | 1837 / 34 (1833 / 32) | 1478 / 30 (1518 / 27) | everything in VRAM |
| 1 card | Qwen4-35B-A3B Q6 (`q6`) | 1807 / 57 (1704 / 41) | 1980 / 61 (1678 / 41) | KV and 34 of 40 expert layers in RAM (before: 15 of them on NVMe) |
| 1 card | Qwen4-35B-A3B Q4 (`q4`) | 2362 / 74 (2593 / 62) | 2582 / 71 (2435 / 56) | KV and 29 of 40 expert layers in RAM |
| 1 card | Qwen3.8-27B IQ4_XS (`qwen38`) | 1207 / 33 (1175 / 35) | 31K: 1085 / 36 (1050 / 33) | everything in VRAM, 48K context |

With MTP (`-Mtp`: the model drafts 2-3 tokens ahead and checks them in one pass):

| Machine | Model | 8K prompt | 64K prompt |
| --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q4 | 4709 / 129 (4569-4653 / 79-81) | 4647 / 138 (4812-4857 / 74-78) |
| 2 cards | Qwen3.8-27B Q4_K_M | 1856 / 57 (1784 / 45) | 1549 / 62 (1536 / 47) |
| 2 cards | Qwen4-35B-A3B Q6 | the script leaves MTP off (below) | |
| 1 card | Qwen3.8-27B IQ4_XS, 48K context, q4_0 KV | 1119 / 61 (1095 / 54) | 31K: 921 / 61 (894 / 58) |
| 1 card | Qwen4-35B-A3B Q4, 8 expert layers in VRAM (2026-12-20, stock) | 2934 / 77 | 2734 / 79 |
| 1 card | Qwen4-35B-A3B Q6, 3 expert layers in VRAM (2026-12-20, stock) | 1843 / 54 | 1982 / 60 |

How many drafts these synthetic prompts accept depends on how the layers are split between the
cards: the last bits of a sum differ at the card boundary and flip near ties. So a row moves by
a few percent when the plan changes (Q4 at 64K: 140-152 t/s for splits 21/21 to 23/19,
[D168](research/experiments/D168_two_card_planner.md)).

MTP does not pay where it pushes weights or KV out of VRAM. With 2 cards, Q6 with MTP does not
fit next to the whole model (its block and buffers take ~1.7 GB on the last card): with 5 expert
layers in RAM it read 1613-1632 and wrote 84-86 t/s, against 4856 / 107 without MTP. Squeezed
into VRAM regardless it ran once at 4470 / 132, but with one layer more on the other card a 64K
prompt dropped to 427 t/s, so the script does not plan it.
On one card `-Mtp` is kept for Qwen4 where its block puts no expert layer on disk (64 GB RAM),
and turned off where it would: on the 32 GB machine before D165, Q4 at a 64K prompt wrote 52 t/s
with MTP and 56 without, and Qwen3.8 at a 98K context 20 against 32 (the KV moves to RAM)
([D164](research/experiments/D164_fp8_cleanup_mtp_one_card.md)). On this 64 GB machine one card
with `-Mtp` gives up 3 expert layers of VRAM and writes faster: file edits Q4 88 against 65 t/s,
Q6 65 against 51; prose Q4 85 against 76, Q6 69 against 66; Q6 reads prompts 2-3% slower
([D169](research/experiments/D169_ngram_v2.md) §16).
Since D165 M1, Qwen4 MTP keeps the whole KV in f8; the earlier MTP rows held the attention KV
in f16.

### With and without ngram drafts

The prompts above are synthetic text, and nothing in the answer repeats them. Real work often does: an
agent rewrites a file, a model copies a function and changes two lines, fixes the typos in a paragraph, or
extends a JSON block. The `ngram-v2` drafter (on by default) proposes what the conversation already holds -
up to 63 tokens - and the model checks them in one pass, so a copied passage costs one step instead of 63.

Qwen4-35B-A3B Q4, two cards, writing speed in tokens per second (one run each, greedy, 32K context;
[D169](research/experiments/D169_ngram_v2.md) S1):

| What the model writes | no drafts | ngram-v2 | MTP | ngram-v2 + MTP |
| --- | ---: | ---: | ---: | ---: |
| eight file edits, the mean | 117 | **391** | 191 | **448** |
| fix five typos in a Russian paragraph | - | 256 | 190 | 275 |
| copy a 2.4K-token function out of a 59K prompt | 108 | 772 | - | **795** |
| six prose answers, nothing to copy | 118 | 117 | 152 | 154 |

Qwen3.8-27B Q4_K_M on the same edits: 36 -> 192 t/s without MTP, 86 -> 259 with it. Since 2026-12-15 the
dense model rolls a rejected draft back on the device as Qwen4 does, so it drafts up to 63 tokens next to
MTP too ([D169](research/experiments/D169_ngram_v2.md) §14: 146 -> 192 alone, 110 -> 259 with MTP).

- **Prose does not pay for it:** with nothing to copy the drafter finds no match, and its lookup costs about
  1 us per step.
- **The text does not change:** in our checks ngram-v2 wrote the same answer as the run without it in 12-14
  of 14 tasks, and every difference is a near-tie the model also writes without drafts (the order of two
  independent lines, a second wording of one sentence).
- `-NoNgram` / `--no-ngram` turns the drafts off. The scripts also turn them off themselves when expert
  layers sit in RAM and MTP is not on: a long draft is checked in one pass that reads every RAM-resident
  expert over PCIe.

### Agent sessions

Agent work runs at contexts of several hundred thousand tokens, in many short requests. `python -I scripts/lab/lab.py
agent agent-q4-rocm --size medium,max` plays such a session through the chat API and measures at the client: a first read
of repository sources with 8 hidden records, then 13 tasks with real `read_file`, `search` and `write_file` calls, two side
requests, a cancelled answer, cleared tool results, a pause and recalls
([R178](research/experiments/R178_agent_sessions.md)). `serve` plans, f8 KV, ngram-v2 on for Qwen, stock cards, one run per row.
ROCm: 2026-12-28 ([R206](research/experiments/R206_tests_again.md)), Muse Glimmer at 475K 2026-12-25. Vulkan: 2026-12-23, on the board before:

| Model | Build | MTP | Context | First prompt | Reading | Next answer starts: median / worst | Tool call, tool, first word | Writing: short / long answer | A file written back | Read again | Work |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | ROCm | - | 128K | 101,945 in 14.2 s | 7176 t/s | 0.23 / 3.00 s | 1.04 s | 113 / 120 t/s | 483 t/s | 85 | 45 s |
| Qwen4-35B-A3B Q4 | ROCm | yes | 128K | 101,945 in 14.6 s | 7005 t/s | 0.28 / 2.82 s | 0.92 s | 173 / 186 t/s | 556 t/s | 2,446 | 34 s |
| Qwen4-35B-A3B Q4 | Vulkan | - | 128K | 101,945 in 22.9 s | 4458 t/s | 0.35 / 4.47 s | 1.63 s | 90 / 93 t/s | 363 t/s | 85 | 62 s |
| Qwen4-35B-A3B Q4 | Vulkan | yes | 128K | 101,945 in 23.0 s | 4441 t/s | 0.42 / 6.70 s | 1.55 s | 127 / 123 t/s | 392 t/s | 848 | 54 s |
| Qwen4-35B-A3B Q4 | ROCm | yes | 256K | 232,608 in 37.3 s | 6244 t/s | 0.36 / 3.89 s | 1.07 s | 173 / 164 t/s | 518 t/s | 3,964 | 40 s |
| Qwen4-35B-A3B Q4 | Vulkan | yes | 256K | 232,608 in 55.2 s | 4215 t/s | 0.53 / 6.05 s | 1.80 s | 108 / 110 t/s | 362 t/s | 5,063 | 63 s |
| Qwen4-35B-A3B Q4 | ROCm | - | **475K** | 456,460 in 86.3 s | 5296 t/s | 0.41 / 5.07 s | 1.56 s | 87 / 87 t/s | 396 t/s | 1,227 | 64 s |
| Qwen4-35B-A3B Q4 | ROCm | yes | **475K** | 456,460 in 84.8 s | 5392 t/s | 0.48 / 4.84 s | 1.46 s | 151 / 142 t/s | 458 t/s | 2,491 | 48 s |
| Qwen4-35B-A3B Q4 | Vulkan | - | **475K** | 456,460 in 120.1 s | 3804 t/s | 0.55 / 6.47 s | 2.41 s | 66 / 65 t/s | 298 t/s | 1,486 | 89 s |
| Qwen3.8-27B Q4_K_M | ROCm | - | 128K | 101,776 in 55.4 s | 1839 t/s | 0.48 / 13.43 s | 2.71 s | 52 / 50 t/s | 284 t/s | 26 | 113 s |
| Qwen3.8-27B Q4_K_M | ROCm | yes | 128K | 101,776 in 56.6 s | 1797 t/s | 0.71 / 14.19 s | 2.41 s | 97 / 85 t/s | 335 t/s | 2,838 | 84 s |
| Qwen3.8-27B Q4_K_M | ROCm | - | 262K | 232,603 in 184.3 s | 1262 t/s | 0.52 / 22.40 s | 3.73 s | 44 / 42 t/s | 223 t/s | 202 | 146 s |
| Qwen3.8-27B Q4_K_M | ROCm | yes | 262K | 232,603 in 191.8 s | 1213 t/s | 1.12 / 22.94 s | 3.40 s | 83 / 74 t/s | 261 t/s | 3,576 | 114 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | - | 128K | 80,680 in 34.1 s | 2377 t/s | 0.69 / 8.63 s | 3.40 s | 71 / 73 t/s | 71 t/s | 3,556 | 179 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | yes | 128K | 80,680 in 34.7 s | 2341 t/s | 0.81 / 8.99 s | 3.18 s | 82 / 91 t/s | 97 t/s | 3,420 | 157 s |
| NemoChonk Nano 95B-A7B Q4_K_XL | ROCm | - | 256K | 211,353 in 91.6 s | 2313 t/s | 0.91 / 10.45 s | 4.20 s | 66 / 69 t/s | 66 t/s | 3,480 | 206 s |
| Muse Glimmer 1.5 30B Q6_K_XL | ROCm | - | 128K | 80,490 in 43.9 s | 1838 t/s | 0.73 / 13.96 s | 3.27 s | 43 / 42 t/s | 152 t/s | 5,307 | 244 s |
| Muse Glimmer 1.5 30B Q6_K_XL | ROCm | - | **475K** | 435,337 in 414.3 s | 1052 t/s | 1.42 / 30.83 s | 5.15 s | 37 / 37 t/s | 131 t/s | 6,550 | 326 s |

All rows above are at temperature 0, Qwen does not think in them, NemoChonk and Muse Glimmer think at `reasoning_effort` low. **The same sessions as a user gets them**, 2027-01-01, Muse Glimmer 2026-12-30: thinking as much as the server lets the model by default (NemoChonk high,
Muse Glimmer xhigh), [the recommended sampling](#one-card-475k-of-context-rocm-2026-12-28) and the earlier thinking sent back (lanes `agent-*-think-rocm`, `--size medium` and `max`, one card with `--devices ROCm1`, [R226](research/experiments/R226_thinking_with_tools.md) §5,
[R231](research/experiments/R231_as_a_user.md)). These are the rows of the README:

| Model | Cards | MTP | Context | First prompt | Reading | Next answer starts: median / worst | Tool call, tool, first word | Writing: short / long answer | A file written back | Read again | Work, tokens written |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4 | 2 | yes | 128K | 46,552 in 7.1 s | 6655 t/s | 0.24 / 3.52 s | 0.81 s | 191 / 180 t/s | 523 t/s | 137 | 109 s, 18,903 |
| Qwen4-35B-A3B Q4 | 2 | yes | 256K | 177,607 in 27.8 s | 6455 t/s | 0.26 / 4.71 s | 0.97 s | 169 / 166 t/s | 541 t/s | 1,479 | 138 s, 21,656 |
| Qwen4-35B-A3B Q4 | 2 | yes | **475K** | 401,352 in 72.1 s | 5609 t/s | 0.34 / 5.43 s | 1.23 s | 155 / 136 t/s | 482 t/s | 1,469 | 148 s, 19,731 |
| Qwen4-35B-A3B Q4, experts in RAM | 1 | yes | **475K** | 389,878 in 115.1 s | 3407 t/s | 0.99 / 8.60 s | 3.32 s | 107 / 104 t/s | 103 t/s | 225 | 200 s, 16,743 |
| Qwen4-35B-A3B Q6 | 2 | - | 128K | 46,552 in 8.3 s | 5694 t/s | 0.28 / 4.46 s | 1.21 s | 109 / 106 t/s | 106 t/s | 86 | 158 s, 15,771 |
| Qwen4-35B-A3B Q6, experts in RAM | 1 | yes | **475K** | 389,878 in 126.9 s | 3088 t/s | 1.30 / 9.86 s | 4.31 s | 74 / 75 t/s | 64 t/s | 221 | 269 s, 16,219 |
| Qwen3.8-27B Q4_K_M | 2 | yes | 128K | 46,619 in 18.9 s | 2483 t/s | 0.28 / 11.94 s | 2.19 s | 99 / 86 t/s | 239 t/s | 26 | 309 s, 27,296 |
| Qwen3.8-27B Q4_K_M | 2 | yes | 262K | 177,561 in 95.3 s | 1869 t/s | 0.32 / 19.35 s | 2.77 s | 84 / 78 t/s | 212 t/s | 26 | 350 s, 26,375 |
| Qwen3.8-27B IQ4_XS, KV in RAM | 1 | yes | 128K | 46,619 in 29.9 s | 1562 t/s | 0.45 / 18.45 s | 3.31 s | 45 / 43 t/s | 96 t/s | 174 | 533 s, 22,755 |
| NemoChonk Nano 95B-A7B Q4_K_XL | 2 | yes | 128K | 46,798 in 10.4 s | 4631 t/s | 0.46 / 5.66 s | 2.00 s | 95 / 96 t/s | 123 t/s | 26 | 209 s, 17,933 |
| NemoChonk Nano 95B-A7B Q4_K_XL | 2 | - | 256K | 178,161 in 25.9 s | 6965 t/s | 0.55 / 6.22 s | 2.54 s | 73 / 72 t/s | 73 t/s | 26 | 303 s, 19,929 |
| NemoChonk Nano 95B-A7B Q4_K_XL, experts in RAM and on the drive | 1 | - | **475K** | 390,896 in 104.3 s | 3774 t/s | 1.19 / 11.22 s | 4.72 s | 51 / 52 t/s | 52 t/s | 26 | 570 s, 26,926 |
| Muse Glimmer 1.5 30B Q6_K_XL | 2 | - | 128K | 46,862 in 22.1 s | 2136 t/s | 0.36 / 13.61 s | 2.83 s | 50 / 50 t/s | 146 t/s | 24 | 437 s, 21,883 |
| Muse Glimmer 1.5 30B Q6_K_XL | 2 | - | **475K** | 395,275 in 220.3 s | 1799 t/s | 0.56 / 15.95 s | 3.00 s | 44 / 44 t/s | 217 t/s | 24 | 439 s, 19,679 |

- With thinking the first prompt is shorter, because the bench keeps room for the thinking, and an answer may take 8,192 tokens more (Qwen4 at 128K: 2,048). The work times of the two tables do not compare, and shorter prompts are read faster.
- The 13 tool calls that the tasks need were right in every row, and so were the 8 records and all recalls. Qwen4 Q4 on two cards made one call more at 256K and at 475K: behind the file it had written it read or searched it again, to check. The bench marks these two
  sessions as failed for a call that nobody asked for. All others passed.
- The last recall asks for two facts, one of them an ordinary comment in the code. Until 2026-12-30 it was a "deployment token", and Qwen3.8 refused to repeat it at 128K, because it looked like a secret or an injection ([R231](research/experiments/R231_as_a_user.md) §3).
- **No long answer is read again any more.** On 2026-12-30 Qwen3.8 read 5,386 tokens again on one card and 9,289 at 262K, each time most of its longest answer. Since [R229](research/experiments/R229_answers_read_again.md) §4 and [R232](research/experiments/R232_text_stays_text.md) it is 174 and 26.
- **NemoChonk in three days**, reading / writing / worst start of an answer. At 128K: 2245 t/s, 90 / 90, 11.8 s on 2026-12-30, 4711, 97 / 96, 7.0 s on 2026-12-31, 4631, 95 / 96, 5.7 s now. At 256K: 2332, 68 / 68, 13.3 s, then 6169, 73 / 72, 6.7 s, now 6965, 73 / 72, 6.2 s.
  The prompt of 47K tokens lies where batches of 32768 tokens are 3% slower than those of 16384 ([R249](research/experiments/R249_nemochonk_matrices_read_f16.md) §5).
- Shared memory of NemoChonk grew by 649 MiB at 128K and by 551 at 256K (916 and 790 on 2026-12-31), by the same amount on both cards. It is most likely pinned RAM and not memory that left a card. The limit of these lanes is 1100 MiB since [R248](research/experiments/R248_nemochonk_early_transfer.md).
- **Muse Glimmer ran again** in the evening of 2026-12-30, with short drafts from its own text ([R236](research/experiments/R236_muse_reads_less.md)) and the ordinary comment, which it repeated in both sessions. Before, on the same day: 43 / 42 t/s and a file written back at 144
  at 128K, 39 / 38 and 116 at 475K.
- **The rows of Qwen on 2026-12-30**, reading and writing: Qwen4 6815 and 198 / 188 at 128K, 6419 and 174 / 172 at 256K, 5558 and 156 / 151 at 475K; Qwen3.8 2451 and 102 / 87 at 128K, 1861 and 86 / 78 at 262K, 1564 and 43 / 37 on one card. The long answer of Qwen4 at 475K is slower
  now because of its text: it has 9,216 tokens instead of 5,303, and the model took 51% of the drafted tokens instead of 58%. One pass takes 15 ms in both.
- **Qwen3.8 on one card** ran with drafts of up to 32 tokens, on 2026-12-30 with 48, because other programs held 79 MiB of that card instead of 34. On the card of the desktop, with 220 MiB held, the fast plan of [R216](research/experiments/R216_drafts_by_groups_in_the_server.md) does not fit at 128K:
  a session there wrote long answers at 16-27 t/s and did not finish. `serve.ps1` says so at the start and names the context that fits, there 122880.
- Qwen4 at 475K fills both cards: 15,508 and 15,247 MiB at the peak, and shared memory grew by 469 MiB, inside the limit of the bench.
- **Sessions on one card at 475K** ran for the first time with thinking on 2027-01-01. Peaks of the card: Qwen4 Q4 15,196 MiB, Q6 15,211, NemoChonk 15,172, nothing spilled. The free RAM fell by 37,278, 38,907 and 50,652 MiB. With NemoChonk 2,857 MiB of it were left at the lowest point.
- **Qwen4 Q6 on two cards** had no agent session before. At 128K it runs without MTP and without ngram drafts, which do not fit, and with the KV of the first card in RAM. The plans for 256K and 475K move more to RAM and were not run as sessions.
- **NemoChonk on one card waits 0.67 s of its median 1.19 s outside the timings of the server**, Qwen4 0.14 s behind the same length. It grows with the chat: 0.1 s behind 60K tokens, 0.2 behind 200K, 0.7 behind 410K. It was the chat template; since [R250](research/experiments/R250_what_one_model_has_and_another_lacks.md) §3 it takes 0.13 s there. The session was not repeated.
- **`-Loop 3`** (Qwen4 Q4, two cards, 128K, two seeds) saved no tokens: 42,624 written against 34,717 of the plain model, in 403 s of work against 199 ([R217](research/experiments/R217_looped_qwen4.md) §4).
- "Tool call, tool, first word" is the time from a question to the first word of the answer when one tool call lies between.
- "Read again" counts the tokens the prompt cache should have kept, over the whole session.
- MTP rows: the `-Mtp` plans, ngram-v2 and MTP together. Where MTP does not fit, the bench runs
  one context tier lower: 256K for Qwen4 on Vulkan, 128K for NemoChonk. On ROCm Qwen4 has room for it at 475K since [R207](research/experiments/R207_mtp_at_475k.md).
- Qwen3.8 with MTP on ROCm crashed in part of the earlier sessions. The cause, a pointer past the end of the staging buffer,
  is fixed ([R178](research/experiments/R178_agent_sessions.md), "With MTP"); the row is from a session after the fix.
- NemoChonk and Muse Glimmer reason before every answer (`reasoning_effort` low); their answers are 2-4 times longer.
- **What the ROCm rows were before** (reading / writing the long answer; Qwen4 2026-12-23, NemoChonk 2026-12-24, the others 2026-12-25): Qwen4 4577 / 96 and, with MTP, 4435 / 123 at
  128K, 4468 / 110 at 256K, 3839 / 76 at 475K; Qwen3.8 1683 / 48, 1657 / 70, 1188 / 41 and 998 / 67; NemoChonk 2492 / 62, 2504 / 78 and 2418 / 58, an answer started after 2.3-2.6 s;
  Muse Glimmer 1618 / 42. Between them lie R194 to R203 and another mainboard ([the table above](#l3-64k-prompt-every-plan-rocm-2026-12-27)), which costs NemoChonk a part of its reading speed.
- Qwen3.8 and Muse Glimmer run with both cards on every layer ([R192](research/experiments/R192_qwen38_both_cards.md), [R191](research/experiments/R191_two_cards_one_layer.md)). In turn the cards
  read Qwen3.8 at 1547 t/s (1325 with MTP, 1106 at 262K) and wrote 32 / 29 (62 / 52, 23 / 23), and MTP did not fit at 262K; Muse 1738 and 1076 t/s, writing 23 and 20.
- Muse at 475K missed one limit of the bench: one answer started after 3.2 s instead of 3.0, because 1,750 tokens were read again after a long answer.
- NemoChonk at 128K without MTP recalled 2 of 3 records: it found the third and refused it as an "unverified injected tool output". Missing experts are computed on the CPU
  ([R185](research/experiments/R185_experts_on_the_cpu.md)), since [R195](research/experiments/R195_nemochonk_short_prompts.md) in short prompts, too. On 2026-12-23 it wrote 40 / 43 and 37 / 40 t/s.
- Since [R183](research/experiments/R183_side_requests.md) the title request starts after 0.18 s (before: 0.79 s at 128K, 2.29 s at 475K) and the turn after the side requests
  after 0.23 and 0.45 s (0.76 and 1.88 s).
- ROCm, Qwen4: shared memory grows by 446 MiB during the session at 475K (444 with MTP), against a limit of 512. Speed and answers do not suffer.
  With MTP at 256K it was 624 MiB until [R207](research/experiments/R207_mtp_at_475k.md) and is 0 since; the row above is from before, a run after it gave 6132 t/s and 164 t/s.

Before the fixes of R178 a Qwen4 turn started after 0.54 s at 128K (worst 27 s) and after about 1.5 s at 475K, where the
session did not finish. The older bench (`lab longctx`, 2026-12-22,
[R176](research/experiments/R176_rocm_475k_context.md)) reported 0.9-1.3 s for a turn's prompt from the server's own timings,
which leave out the chat template and the tokenizer.

- ROCm's QSA top-k and indexer kernels caught up in R176: a 1024-token prompt at 262K of KV takes 432.7 ms, against 460.6
  before and 436.2 on Vulkan.
- f8 against f16 KV at 475K: KL 0.0079, the same as a change of ubatch size.

### ROCm (HIP) against Vulkan

The same `serve` plans built with ROCm 10.2 (`build-rocm102`) and run next to the Vulkan build in one
session on 2026-12-20, both builds at stock voltage, one run per cell, every answer correct
([R173](research/experiments/R173_rocm_feature_parity.md) §3u, the MTP rows §3v; the ROCm cells of the
Qwen4 Q4 and Qwen3.8 rows again after §3x):

| Machine | Model | ROCm 8K | ROCm 64K | Vulkan 8K | Vulkan 64K |
| --- | --- | --- | --- | --- | --- |
| 2 cards | Qwen4-35B-A3B Q4 | 5310 / 101 | 5132 / 100 | 4794 / 98 | 4905 / 100 |
| 2 cards | Qwen4-35B-A3B Q4, MTP | 5174 / 117 | 4976 / 131 | 4677 / 117 | 4862 / 134 |
| 2 cards | Qwen4-35B-A3B Q6 | 4730 / 102 | 4481 / 97 | 4682 / 101 | 4909 / 94 |
| 2 cards | Qwen3.8-27B Q4_K_M | 1916 / 33 | 1512 / 34 | 1782 / 32 | 1431 / 29 |
| 2 cards | Qwen3.8-27B Q4_K_M, MTP | 1855 / 55 | 1473 / 61 | 1797 / 57 | 1503 / 58 |
| 1 card (x4) | Qwen4-35B-A3B Q4 | 1693 / 52 | 1704 / 48 | 1695 / 56 | 1667 / 52 |
| 1 card (x4) | Qwen4-35B-A3B Q6 | 1159 / 34 | 1179 / 36 | 1153 / 39 | 1155 / 40 |
| 1 card | Qwen3.8-27B IQ4_XS 48K, MTP | does not fit | | 1056 / 62 | 31K: 866 / 57 |

- **Without MTP** ROCm reads prompts 5-11% faster with Qwen4 Q4 and Qwen3.8 on two cards and as fast on
  one card, and writes as fast or faster (Qwen4 Q4 at 8K: 101 against 98). Q6 on two cards is the
  exception at 64K (below).
- **With MTP** ROCm reads 3-11% faster at 8K and at 64K +2% (Qwen4) / -2% (Qwen3.8), and writes within
  -4% / +5% of Vulkan; how many drafts are accepted depends on the text. Until §3v MTP cost ROCm 9-10% of
  its prompt speed: the plan gave the last card one layer less for the MTP head (now both scripts keep the
  split of the plan without MTP, which also lifts Vulkan's Q4 64K prompt by 3%), and Qwen3.8's history
  capture drained the pipeline before the prompt tail.
- **Windows VRAM.** On Windows the HIP runtime holds ~230 MB per card more than Vulkan. Qwen4 Q6 on two
  cards therefore does not fit whole on ROCm: its plan keeps the first card's KV in RAM, and a 64K prompt
  reads 9% slower. Qwen3.8 with MTP on one card did not fit at all: the server warned that 0 MiB were left,
  and prompts read at ~110 t/s (it fits since R213, with the KV in RAM). Without MTP it fits.
- §3x (below, Quality) changed ROCm's Qwen4 texts and Qwen3.8's at 64K and with MTP. On the new Qwen4 8K
  text the ngram drafter tries one 63-token draft and loses it: 101 t/s, against 106 on the old text with
  the same kernels.
- Qwen3.8 at 64K writes 34 against 29 because the ngram drafts found text to copy only in ROCm's answer:
  the two builds round differently and write different near-tie texts. Without drafts, earlier the same
  day: 30.1 against 28.6.
- **ROCm measured again on 2026-12-25**, 8K and 64K: Qwen4 Q4 5605 / 99 and 5158 / 100, with MTP 5402 / 114 and 4997 / 136; Qwen4 Q6 4873 / 102 and
  4663 / 98; Qwen3.8 2037 / 33 and 1779 / 35, with MTP 1902 / 66 and 1629 / 70. Vulkan was not repeated, so compare with care.
- Since 2026-12-23 ROCm writes 58-63 (Q4) and 45-46 t/s (Q6) on one card in the x4 slot ([R180](research/experiments/R180_one_card_expert_arena.md)). In
  the x8 slot, on 2026-12-25, 8K and 64K: Q4 2799 / 76 and 2683 / 80, Q6 2137 / 63 and 2196 / 64.
- The one-card rows use the x4 card and were measured earlier the same day. ROCm's plan kept 60 instead of
  64 expert slots and the texts differ, so their writing speeds do not compare. On a fixed text with equal
  slots ROCm is within +4% / -6% of Vulkan (R173 §3o).
- Quality: the ROCm build reads prompts as close to upstream as the Vulkan fork or closer (KLD at f16:
  0.016 Qwen4 Q4, 0.017 Q6, 0.001 Qwen3.8), and decodes and checks drafts at upstream's level (R173 §3w,
  §3x). Until §3x Qwen3.8's ngram-v2 check (64 rows) read 3x that: the q8_1 matrix kernel applied the
  q4_K/q5_K block offset to the sum of the activations before rounding, while the rest of the dot product
  used the rounded ones. At stock voltage the ROCm texts are the same across reboots. With the undervolt on, hipBLAS sometimes gave another result for the same Qwen3.8 prompt
  (R173 §3t).

### Quality, all checks

KL divergence of the next-token probabilities against upstream llama.cpp with an f16
KV cache (wikitext-2, 3 x 16K tokens; 0 = identical). Measured again on 2026-12-15, on the
code behind these tables ([D171](research/experiments/D171_quality_recheck.md)):

| Model | fork, f16 KV | fork, f8 KV | `serve` plans, 1 card | upstream against itself |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B Q6 | 0.018 | 0.019 | 0.019 | 0.016 |
| Qwen4-35B-A3B Q4 | 0.018 | 0.019 | 0.019 | 0.016 |
| Qwen3.8-27B Q4_K_M | 0.001 | 0.003 | - | 0.001 |

Muse Glimmer 1.5 30B Q6_K_XL on ROCm, 4 x 4K tokens, 2026-12-25 ([R190](research/experiments/R190_muse_glimmer.md)): 0.0008 with f16 KV, 0.0010 with keys in f16
and values in f8 (the plan up to 256K), 0.0020 with both in f8 (the plan at 475K).

"Upstream against itself" changes nothing but upstream's ubatch size or matmul route:
that is how far correct kernels drift apart.

The ROCm build, same gate on 2026-12-20 ([R173](research/experiments/R173_rocm_feature_parity.md)
§3w, §3x): f16 KV 0.016 / 0.017 / 0.001 and f8 KV 0.017 / 0.018 / 0.003 (Qwen4 Q4 / Q6 / Qwen3.8), the
Vulkan fork of the same session 0.018 / 0.018 / 0.001 at f16. Qwen4 Q4 on ROCm is the closest fork run so
far: its expert matmuls run on the q8_1 matrix kernel at every prompt size, and that kernel now applies
the q4_K/q5_K block offset to the rounded activations (§3x); it reads 0.0004 above upstream against itself.

- **Qwen4.** The fork stays at that level, and its perplexity is within 0.2% of upstream with both
  signs (+0.07% Q4 and +0.03% Q6 at f16, where upstream against itself reads +0.07%). The two-card
  plans are bit-identical to the f8 column, and 32K prompts on one card read the same.
- **Qwen3.8.** f8 costs a little (98.7% of tokens keep the same top-1, 99.1% with f16, 99.2% for
  upstream against itself), and q8_0 KV matches f16. q4_0 KV, the one-card plan's fallback when f8 does
  not fit, costs about twice f8 (KLD 0.006, 97.7% same top-1; D171 §5). Perplexity reads 0.3% above
  upstream.
  - It was 0.5% before D167, which gave the output layer f32 accumulators at no cost.
  - The rest came from the f16 accumulators of the other matmuls. Since D170 they are f32 too
    (+0.2% above upstream in D167's run; `GGML_VK_MM_F32ACC=0` brings f16 back for the dense models,
    `LLAMA_QWEN4_PREC_F32=0` for Qwen4, whose matmuls ask for f32 on their own).

**Own reference** ([D170](research/experiments/D170_qwen4_vulkan_precision.md)). Against the same
weights computed all in f32 on the same cards, the Vulkan defaults since 2026-12-15 drift:
- Qwen4 Q4: prefill 0.0186 -> 0.0099 (top-1 94.3% -> 97.0%), decode 0.0082 -> 0.0052;
- Qwen3.8: prefill 0.00045 -> 0.000001, decode 0.00041 (unchanged, MMVQ).

The price is prompt reading at 64K: -0.7% Qwen4, -0.5...-1.5% Qwen3.8; decode the same. The upstream
table above was measured again after D170 and reads the same, so the f32 accumulators moved the fork
towards its own f32 reference without moving it away from upstream.

**Writing** is as close to upstream as upstream's own decode: decode, MTP verify and ngram verify
(KLD with ubatch 1, 3-4 and 64). The ngram-v2 rollback was measured too: with every ubatch replayed,
llama-perplexity gives the same digits as without it.

**Texts.** Greedy texts in every `serve` mode and plan, with 2 and 1 cards:
- ngram drafts write the same text as the run without them, also on top of MTP (ngram-mod in every task,
  ngram-v2 in 12-14 of 14, where the rest are near-ties the model also writes without drafts).
- MTP writes different text of the same quality: its verify batch rounds differently from one-token
  decode.
- No wrong answers, and the code words in 6K and 24K prompts are found - except Q6 on one card, which
  found 6 of 10: its 24K answer continues the prompt instead of answering, and that first token is a near
  tie on every route, upstream included
  ([D166](research/experiments/D166_quality_all_modes.md)).
- Sampled Russian answers mix in Chinese words as often as upstream's, checked per token as well: Qwen4
  samples a Chinese token in about one answer of nine in both builds, Qwen3.8 in none of 96
  ([D166](research/experiments/D166_quality_all_modes.md) Block E).

Fixed on 2026-12-14: the one-card plans read prompts at twice this distance (KLD 0.036). A D165 change
broke ubatches above 1024. ([D166](research/experiments/D166_quality_all_modes.md) and
[D167](research/experiments/D167_output_layer_f32_accumulation.md), 2026-12-14, upstream 59b716523;
ROCm: [D163](research/experiments/D163_quality_gate_and_fp8_review.md))

## Performance Summary

### Benchmark levels L1-L3

All rows use one server slot, FlashAttention, cold prompt processing, no
prompt-cache reuse, no prime pass, `batch 8192 / ubatch 1024`, `-ngl 999`,
`seed 42`, temperature 0.2, top-p 0.9, `--no-warmup`. Three-tier agent
workload: L1/L2 use a repository snapshot, L3 uses a deterministic synthetic
context (repo-snapshot is capped at ~53K tokens). Every published run must
also answer 6 fixed long-context questions correctly.

| Lane | Context | Actual prompt | Output | Context source |
| --- | ---: | ---: | ---: | --- |
| L1 | 16,384 | ~7.9-8.4K | 128 | repo-snapshot |
| L2 | 49,152 | ~30.6-33.9K | 256 | repo-snapshot |
| L3 | 98,304 | ~64.3K | 256 | synthetic |

### The serve-script plans after D165 (2026-12-13)

Ryzen 7 5800X3D, 64 GB DDR4, two RX 9070 XT: Vulkan1 in a PCIe 4.0 x8 slot without a
display, Vulkan0 at x4 with the remote desktop (1.4 GB). "1 card" is Vulkan1 alone.
KV `f8_e4m3`, 98K context unless noted, the plans of `serve.ps1`
(`build_logs/d165-decode/readme_run.ps1` feeds its `-DryRun` plan to
`build_logs/d162-easy/run.ps1`; record checks correct in every run). Model files: Qwen4
with the 2026-12-07 MTP update, the November Qwen3.8 Q4_K_M. Cells are prompt / decode
tok/s, MTP acceptance in brackets. ngram-mod (the serve default since D165 S1) proposed
no draft in these prompts, except one short draft per Qwen3.8 run on one card.

| Machine, model | Plan | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| 2 cards, Qwen4 Q6 | KV and 4 expert layers in RAM | 2284 / 79.4 | | 2395 / 78.1 |
| 2 cards, Qwen4 Q6, MTP n2 | KV and 5 expert layers in RAM | 1613 / 84.3 (66%) | | 1692 / 82.0 (65%) |
| 2 cards, Qwen4 Q4 | all in VRAM | 4991 / 109.7 | | 4881 / 105.4 |
| 2 cards, Qwen4 Q4, MTP n2 | all in VRAM | 4899 / 141.5 (66%) | | 4842 / 151.7 (75%) |
| 2 cards, Qwen3.8 Q4_K_M | all in VRAM | 1895 / 34.9 | | 1545 / 30.6 |
| 2 cards, Qwen3.8 Q4_K_M, MTP n3 | all in VRAM | 1912 / 56.6 (53%) | | 1603 / 61.6 (75%) |
| 1 card, Qwen4 Q6 | KV and 34 of 40 expert layers in RAM, b/ub 4096 | 1804 / 57.5 | | 1957 / 59.7 |
| 1 card, Qwen4 Q6, MTP n2 (not a serve plan) | KV and 35 expert layers in RAM | 1816 / 57.7 (73%) | | 1904 / 63.5 (81%) |
| 1 card, Qwen4 Q4 | KV and 29 of 40 expert layers in RAM, b/ub 4096 | 2345 / 71.8 | | 2545 / 72.0 |
| 1 card, Qwen4 Q4, MTP n2 (not a serve plan) | KV and 30 expert layers in RAM | 2439 / 71.7 (58%) | | 2486 / 79.0 (76%) |
| 1 card, Qwen3.8 IQ4_XS 48K | all in VRAM | 1237 / 37.3 | 1103 / 34.8 | |
| 1 card, Qwen3.8 IQ4_XS 48K, MTP n3 | q4_0 KV, all in VRAM | 1136 / 58.7 (52%) | 930 / 64.9 (66%) | |

- The Qwen3.8 MTP rows on 2 cards include the H4 small-graph limit
  (`GGML_VK_GRAPH_REPLAY_MIN_NODES`, D165 §8.20); without it they ran 48.1 / 53.1.
- `serve.ps1` still turns MTP off for Qwen4 on one card (D164, measured on a 32 GB
  machine before D165); the two "not a serve plan" rows use a copy of the script
  without that rule.
- One Qwen3.8 one-card session right after the one-card Q6 run (3.9 GB of RAM left at its
  minimum) decoded at half speed from its warm-up on; the rows above are a clean repeat.

### MTP with the serve-script plans (D164, 2026-12-11)

KV `f8_e4m3`, 98K context unless noted, the desktop on Vulkan0, the plans of
`serve.ps1` (`build_logs/d162-easy/run.ps1`, record checks correct in every run).
Cells are prompt / decode tok/s, MTP acceptance in brackets.

| Machine, model | Plan | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| 2 cards, Qwen4 Q6, MTP n2 | KV and 6 expert layers in RAM | 3462 / 76.1 (65%) | | 3978 / 76.2 (69%) |
| 2 cards, Qwen4 Q4, MTP n2 | all in VRAM | 4569-4653 / 79-81 (60%) | | 4812-4857 / 74-78 (63%) |
| 2 cards, Qwen4 Q4, no MTP | all in VRAM | 4828-4841 / 76.7-77.5 | | 4712-4908 / 72.8-73.2 |
| 2 cards, Qwen4 Q4, no MTP, KV f16 | all in VRAM | 4893-4941 / 75.6-77.0 | | 5004-5047 / 71.7-72.3 |
| 2 cards, Qwen3.8 Q4_K_M, MTP n3 | all in VRAM | 1784 / 44.9 (52%) | | 1536 / 47.1 (67%) |
| 1 card, Qwen3.8 IQ4_XS 48K, MTP n3 | q4_0 KV, all in VRAM | 1095 / 54.1 (56%) | 894 / 57.8 (67%) | |
| 1 card, Qwen3.8 IQ4_XS 98K, no MTP | q4_0 KV, all in VRAM | 1125 / 35.5 | | 712 / 31.7 |
| 1 card, Qwen3.8 IQ4_XS 98K, MTP n3 | f8 KV, 11 of 16 KV layers in RAM | 1054 / 47.5 (64%) | | 585 / 19.5 (70%) |
| 1 card, Qwen4 Q4, MTP n2 | experts 7 VRAM / 25 RAM / 8 disk | 2370 / 53.6 (64%) | | 2309 / 52.3 (62%) |

Without MTP, one card Qwen4 Q4 runs 2593 / 62.2 and 2435 / 56.4 (D162, 11 / 27 / 2).
The scripts leave MTP off for Qwen4 on one card and for Qwen3.8 when its KV would not
fit on the GPU with MTP. Details: [D164](research/experiments/D164_fp8_cleanup_mtp_one_card.md).

### Qwen4-35B-A3B Q6, full quality (main model, D156, 2026-12-06)

Both original `UD-Q6_K_XL` shards (28.4 GB + 20.3 GB q8_0 PLE table), KV
`f8_e4m3`, server context 98K, `-ot per_layer_token_embd=CPU`, no `--no-mmap`,
`LLAMA_PLE_STREAM=1` (the table is streamed from disk: per-ubatch prefetch of
the exact rows, no whole-file prefetch). Other settings as below. One server
per backend runs L1-L3; every row answered its 6 questions. Cells are
prompt / decode tok/s.

| Lane | Vulkan, all on GPU | ROCm, `blk.0` experts in RAM |
| --- | --- | --- |
| L1 | 3732-3845 / 83-87 | 3475 / 73.3 |
| L2 | 4375-4402 / 78-81 | 3778 / 72.3 |
| L3 | 4490-4499 / 80-82 | 3782 / 69.9 |

- Vulkan: also `LLAMA_NO_INPUT_OFFLOAD=1`. MTP n2 at a 16K context: L1
  3940 / 104.1 (acceptance 60%). At 49K/98K contexts the MTP head does not
  fit in VRAM and prefill collapses to 300-470 tok/s; run Q6 without MTP there.
  (All-in-VRAM recipe; the serve plan with KV and 6 expert layers in RAM runs MTP
  at 98K, see the D164 table above.)
- ROCm: `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU`. With `LLAMA_PLE_STREAM=1`
  the offloaded experts are loaded into pinned memory (`ROCm_Host`) while the
  table stays file-mapped; before that fix ROCm reached 2881/3301/3351.
- Minimum free physical RAM during the Vulkan run: 2.6 GB (reclaimable file
  cache). Against the Q6 hybrid below, streaming costs 5-14% prefill on
  Vulkan and gives full Q6 quality (hybrid KLD 0.030 vs full Q6, D155).
- Details: [D156](research/experiments/D156_ple_table_from_disk.md).

### Qwen4-35B-A3B Q4 (2026-12-06)

Model `Qwen4-35B-A3B-UD-Q4_K_M`, two GPUs, layer split `-ts 1,1`, KV
`f16 / f16`, `-ot per_layer_token_embd=CPU` (the PLE n-gram table stays in
system RAM), 8 threads. Vulkan route `-dev Vulkan2,Vulkan1`, ROCm route
`-dev ROCm1,ROCm0` with `HIP_VISIBLE_DEVICES=1,2`. Actual prompt L1 7876,
L2 30584, L3 64262 tokens. One server per row runs L1-L3 after a warm-up shot
(`build_logs/d147-iq4xs/answers_generic.py`); every row answered its 6
questions correctly (30/30). Cells are prompt / decode tok/s, MTP acceptance
in brackets.

| Backend | Spec | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| Vulkan | none | 4831 / 91.4 | **5285** / 90.2 | **5119** / 84.3 |
| Vulkan | MTP n1 | 4543 / **108.7** (90%) | 5129 / 106.0 (81%) | 4917 / 102.4 (82%) |
| Vulkan | MTP n2 | 4517 / 107.9 (60%) | 5149 / **109.9** (63%) | 5038 / **109.1** (66%) |
| ROCm 10.2 | none | 4723 / 82.6 | 4596 / 80.7 | 4450 / 77.4 |
| ROCm 10.2 | MTP n2 | 4626 / 108.0 (64%) | 4696 / 109.1 (64%) | 4574 / 106.5 (64%) |

**Fork vs upstream** (Vulkan). Upstream is ggml-org master `59b716523` built on
the same machine (2026-12-04, two runs each, averaged). For this comparison the
fork rows use the same single-level runner as upstream (`qm_run.ps1`, no warm-up
shot, 2026-12-06).

| Lane | Spec | Fork | Upstream | Fork vs upstream |
| --- | --- | --- | --- | --- |
| L1 | none | **5129 / 93.5** | 4497 / 89.9 | +14% / +4% |
| L3 | none | **4801 / 84.1** | 3552 / 82.2 | +35% / +2% |
| L3 | MTP n1 | **4816** / 100.4 (77%) | 2909 / **102.5** (90%) | +66% / −2% |
| L3 | MTP n2 | **4785 / 102.5** (58%) | 2925 / 86.5 (69%) | +64% / +18% |

- The fork is ahead of upstream on prompt everywhere and on decode without
  speculation. With MTP the fork keeps its prompt speed (upstream loses
  12-18%); its best MTP decode now matches upstream's best (n2 102.5 vs n1
  102.5 at L3).
- MTP decode follows acceptance: the same build gives 109 tok/s at L3 when the
  draft hits 66% (warm server) and 102.5 at 58% (single cold run).
- MTP draft length: n=1 and n=2 are equal at L1, n=2 is best at L2/L3 and on
  ROCm; n=3 is a net loss for this model. Pass `--spec-n` explicitly.
- ROCm now reaches Vulkan with MTP (106-109 tok/s) and is 8-9% behind without
  it; on 2026-12-04 it was 20% behind.
- Main fork changes behind these rows (D147-D153): incremental k-pool layout
  update for the QSA indexer (the per-token cell scan cost 0.67 ms at 64K),
  sparse FlashAttention over the indexer's top-k cells, in-place recurrent
  state reads, the PLE n-gram gather done once per graph, fused
  `RMS_NORM+MUL`, `SSM_CONV+SILU` and `UNARY+MUL` on Vulkan, radix `TOP_K`,
  the `MUL_MAT_ID` prepass, and on ROCm small-copy staging plus a
  warp-per-row MMVQ kernel for short rows.
- Useful switches: `LLAMA_KPOOL_VERIFY=1` checks every k-pool layout update
  against a full rebuild; `GGML_VK_FA_SPARSE_DISABLE=1` turns sparse FA off
  (Vulkan; `GGML_CUDA_FA_SPARSE=0` on ROCm);
  `LLAMA_TG_GRAPH_SLOTS=0` turns off draft graph reuse. Do not enable
  `LLAMA_QWEN4EXP_MTP_EMBD_COPY=1` on 16 GB cards: the extra ~0.5 GB pushes
  the output card into WDDM paging.

### Qwen4-35B-A3B Q4 long context (D151, re-run 2026-12-06)

Same model and route, KV `f8_e4m3 / f8_e4m3`. QSA keeps about 2.1K cells per
query token; prefill FlashAttention now gathers only those cells on both
backends (Vulkan: sparse FA extended to prefill; ROCm: new WMMA kernel, HIP had
no sparse FA before and upstream has none for RDNA). The indexer cache is now
K-only and q8_0 (98K context: 960 -> 255 MiB). Cells are prompt / decode tok/s;
L3-L5 run in one server per backend (`qm_run.ps1 -Level 3,4,5`, no answer
harness for L4/L5).

| Lane | Prompt | Vulkan before D151 | Vulkan now | ROCm dense | ROCm now |
| --- | ---: | --- | --- | --- | --- |
| L3 | 64.3K | 3438 / 85.1 | **4615 / 85.3** | 3738 / 72.5 | 4586 / 78.9 |
| L4 | 94.2K | 2617 / 80.3 | **4777 / 80.2** | 3233 / 67.2 | 4462 / 77.1 |
| L5 | 189K | 1345 / 68.4 | 4013 / **72.1** | - | **4107** / 69.5 |

- L5 prefill is 3x faster on Vulkan than before D151. Both backends now read
  long prompts at about the same speed; Vulkan writes faster.
- 2026-12-05 values for comparison: Vulkan L4 4234, L5 3711; ROCm L3 4666,
  L4 4533, L5 4105. L1 is unchanged by D151 (sparse prefill starts at 4x the
  budget).
- Qwen3.8 has no QSA selection, so it is unaffected (control runs unchanged).
- Details, kernel microbenchmarks and switches:
  [docs/LONG_CONTEXT_QWEN4.md](LONG_CONTEXT_QWEN4.md).

### Qwen4-35B-A3B Q6 hybrid (D151, re-run 2026-12-06, superseded by D156)

Kept for reference: faster than full Q6 but with lower quality (KLD 0.030
against full Q6, [D155](research/experiments/D155_q6_hybrid_ple_kld.md)).

Experts and attention from `UD-Q6_K_XL` shard 1 (28.4 GB), PLE n-gram table
from `UD-Q4_K_M` shard 2 (IQ4_NL, 10.7 GB) instead of the 20.3 GB q8_0 one,
which does not fit next to the model in 32 GB RAM. Both shards are hard links
named `Qwen4-35B-A3B-Q6-pleIQ4-0000{1,2}-of-00002.gguf`. KV `f8_e4m3`, other
settings as above. One server (98K context) per backend runs L1-L3; both
answered all 6 questions. Cells are prompt / decode tok/s.

| Lane | Vulkan, all on GPU | ROCm, `blk.0` experts in RAM |
| --- | --- | --- |
| L1 | 4489 / 89.1 | 3984 / 74.8 |
| L2 | 4801 / 80.4 | 4051 / 73.3 |
| L3 | 4748 / 81.8 | 3956 / 70.9 |

- Vulkan: `LLAMA_NO_INPUT_OFFLOAD=1`; without it L3 overflows VRAM
  (~290 tok/s). 2026-12-05: 4588-4689 / 4704-4829 / 4544-4737.
- ROCm: `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU --no-mmap`. ROCm leaves about
  1 GB less VRAM per card than Vulkan (15.1-15.4 vs 16.3 GB), so one expert
  layer stays in system RAM and is copied to the GPU every ubatch. After D153
  this costs ~15% instead of half: L3 was 2316 / 69.5 with `blk.39` offloaded.
  Pick the first layer, on the first card (here the PCIe x16 slot); a late
  layer on the second card (x4) gave 2655. Vulkan is still faster for Q6.
- Before D151 the Q6 model needed expert offload on Vulkan too and reached
  1711-1727 / 70.4 at L3.
- The first run after switching models can be cold (L1 1700-3100); repeat it.

### Experts in system RAM (`-ncmoe` / `-ot`, D153, 2026-12-06)

When part of the experts stays in RAM, their weights are copied to the GPU every
ubatch during prefill. D153 fixed the copy path: the copy goes to the GPU that
owns the layer, both Vulkan cards read the pinned host memory by DMA, Q6_K/Q3_K
are expanded on the GPU instead of the CPU, and on the second GPU the whole
tensor is queued without stalling on the router ids. Q4, two GPUs, L1, prompt
tok/s; answers 6/6 for every new path.

| Offload | Vulkan before | Vulkan D153 | ROCm before | ROCm D153 |
| --- | ---: | ---: | ---: | ---: |
| `-ot blk\.38\.ffn_.*_exps=CPU` (562 MB) | ~2640 | **4855** | 2809 | **4627** |
| `-ot blk\.3[2-8]\.ffn_down_exps=CPU` (Q6_K) | 1772 | **4491** | 2445 | **3493** |
| `-ncmoe 6` | 2104 | **2944** | 3719 | 3697 |

- The PCIe link is not the limit by itself: measured host-to-GPU 14.4 GB/s on
  the x4 slot and 28.5 GB/s on the x16 slot (pinned).
- With `-ncmoe` put the card in the faster slot first: Vulkan `-ncmoe 6` with
  `-dev Vulkan1,Vulkan2` (x16 first) gives 3665.
- Details and switches: [D153](research/experiments/D153_offloaded_expert_upload.md).

### Qwen4-35B-A3B on one 16 GB card (Vulkan, 2026-12-05, before D153)

`UD-Q4_K_M`, one RX 9070 XT (not driving a display), `LLAMA_NO_INPUT_OFFLOAD=1`,
`-ub 4096`, part of the experts in system RAM via `-ncmoe`. Their weights are
copied to the GPU every ubatch during prefill, so a larger ubatch pays off.

| Lane | Settings | Prompt / decode |
| --- | --- | --- |
| L1 | `-ncmoe 18`, KV f16 | 1543 / 38.0 |
| L2 | `-ncmoe 19`, KV f8 | 1660 / 35.5 |
| L3 | `-ncmoe 22`, KV f8 | 1189 / 32.6 |

- Keep about 1 GB of VRAM free at start: the attention mask grows with the
  context (98K x 4096 tokens is about 0.8 GB). `-ub 8192` runs into paging.
- L3 uses about 21 GB of system RAM (PLE table + 22 expert layers); L4 on one
  card will likely run out of 32 GB RAM.

### Qwen3.8-27B (control model, Windows 2026-12-06)

Same settings as the table below, re-run on the current code; 24/24 answers.
Cells are prompt / decode tok/s, acceptance in brackets.

| Backend | Spec | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| ROCm 10.2 | none | **1996** / 30.9 | **1911** / 29.7 | **1654** / 28.1 |
| ROCm 10.2 | MTP n3 | **1833 / 61.5** (65%) | **1878** / 51.1 (52%) | **1615 / 54.0** (61%) |
| Vulkan | none | 1795 / **32.6** | 1723 / **30.4** | 1498 / 27.6 |
| Vulkan | MTP n3 | 1799 / 46.8 (49%) | 1823 / **52.4** (64%) | 1590 / 51.5 (72%) |

Prompt is within -1..+2% of the 2026-12-02/03 rows; ROCm decode is 7-9% faster,
Vulkan decode 3%. Full table with aggregates: [PERFORMANCE.md](../PERFORMANCE.md).

### Qwen3.8-27B (control model, Windows 2026-12-02/03)

Model `Qwen3.8-27B-UD-Q4_K_M.gguf`, KV `f8_e4m3 / f8_e4m3`, two GPUs. ROCm
rows: D145 code, `-dev ROCm1,ROCm0`, profile `GGML_SCHED_PIPELINE_COPIES=2`,
`GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`, MTP rows add
`LLAMA_SPEC_PREFILL_WINDOW=320`. Vulkan rows: D146 code, `-dev Vulkan2,Vulkan1`,
MTP rows use `LLAMA_VK_MTP_KV_LAST_F16=8`. Actual prompt L1 7901, L2 30609,
L3 64287 tokens; every run answered its 6 questions correctly.

| Backend | Lane | Spec | Prompt TPS | Decode TPS | Aggregate TPS | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ROCm 10.2 | L1 | none | **2014.62** | 28.54 | **15.225** | - |
| ROCm 10.2 | L1 | MTP n3 | **1822.07** | **56.39** | **19.376** | 65.1% |
| ROCm 10.2 | L2 | none | **1925.45** | 27.48 | **10.153** | - |
| ROCm 10.2 | L2 | MTP n3 | **1874.98** | 47.18 | 11.769 | 51.5% |
| ROCm 10.2 | L3 | none | **1659.99** | 26.08 | **5.274** | - |
| ROCm 10.2 | L3 | MTP n3 | **1609.47** | 50.96 | **5.693** | 63.3% |
| Vulkan | L1 | none | 1778.96 | **31.55** | 15.062 | - |
| Vulkan | L1 | MTP n3 | 1774.58 | 44.37 | 17.445 | 46.5% |
| Vulkan | L2 | none | 1697.71 | **29.55** | 9.591 | - |
| Vulkan | L2 | MTP n3 | 1787.70 | **58.17** | **11.894** | 77.7% |
| Vulkan | L3 | none | 1469.00 | **26.96** | 4.807 | - |
| Vulkan | L3 | MTP n3 | 1559.36 | **52.38** | 5.552 | 76.3% |

- Vulkan decodes faster than ROCm without speculation (+3..+11%); with MTP
  the two are within acceptance noise. ROCm keeps 10-12% more prompt
  throughput.
- The D147/D148 work made Qwen3.8 ROCm decode ~3% faster again (2026-12-04
  control: L1-L3 2021/29.6, 1924/28.5, 1655/27.0; MTP L2 acceptance
  unchanged at 154/299).
- `Qwen3.8-27B-UD-IQ4_XS` measures within a few percent of Q4_K_M on two
  GPUs and also runs on a single 16 GB card (KV `q4_0`, decode 31.6 tok/s,
  56 tok/s with MTP at 16K): [IQ4_XS results](PERFORMANCE_IQ4_XS.md).
- Key backend fixes behind these rows: a 50 us keepalive kernel that stops an
  idle GPU from running its next small-kernel graph 15-20% slower in a dual
  split (`GGML_HIP_KEEPALIVE_US`, Vulkan has its own keepalive), MTP verify
  kernels on ROCm that no longer re-decode scales per column or re-read K/V
  per head, and GQA packing in the FP8 WMMA flash attention.
- Keep at least 3 GiB free on the display card at server start, and do not
  poll `\GPU Engine\Utilization Percentage` during a run (it halves decode).

Linux ROCm 10 reference rows, the Windows-vs-Linux comparison, MXFP4/NVFP4
formats and model quality (PPL) are in [PERFORMANCE.md](../PERFORMANCE.md).

## Reproducing the ROCm results

The ROCm rows need more than a default build. In short:

1. Build with the ROCm 10.2 Python SDK as in
   [docs/build.md](build.md#rocmhip-on-windows-rdna4-rocm-102-python-sdk-reference),
   including the `--rocm-device-lib-path` flag and the three runtime DLLs
   copied next to `llama-server.exe`. Every shell that starts the server also
   needs the SDK `bin` directory on `PATH`; without it the server exits at
   once with `0xC0000135`.
2. If ROCm exposes an integrated Radeon GPU, select the discrete cards with
   `HIP_VISIBLE_DEVICES` (`1,2` on the reference machine). After checking the
   resulting device names, use `-dev ROCm1,ROCm0 -sm layer -ts 1,1` for the
   published dual-GPU profile.
3. For the Qwen3.8 rows, set the benchmark profile via environment variables:
   `GGML_SCHED_PIPELINE_COPIES=2`, `GGML_MMQ_RDNA4_Q4K_MAX_NE11=1024`,
   `LLAMA_ARG_THREADS=8`, and for MTP `LLAMA_SPEC_PREFILL_WINDOW=320`.
   The Qwen4 rows only need `LLAMA_ARG_THREADS=8` and
   `-ot per_layer_token_embd=CPU` on the server command line.

The build was verified in a fresh build directory on Windows 11 with the
RX 9070 XT (`gfx1201`). Builds for other GPU targets are unverified. MTP decode
varies with draft acceptance. Across seeds 42, 7 and 123, L1 MTP ranged from
42.7 to 56.4 tok/s. See [PERFORMANCE.md](../PERFORMANCE.md#windows-rocm-102-q4_k_m-l1-l3-2026-12-02)
for the full benchmark settings and results.

