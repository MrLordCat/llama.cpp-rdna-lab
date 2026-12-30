# R237: what a long context costs NemoChonk while it writes (2026-12-30)

## Status

| | |
| --- | --- |
| State | closed: measured, a faster indexer kernel was built, tried and taken out again |
| Result | behind 187K tokens the search in the context (indexer) takes 0.55 of 14.2 ms per token, **4%**. A kernel that is 1.4 to 2.3 times as fast changed nothing that can be measured in the server |
| Open question | none |
| Next step | "Next", item 1: the time of a request outside the graphs |

Harness: `build_logs/r237-nemochonk-depth/` (git-ignored): `depth.py`, `ops.py`, `libench.hip`, `run.ps1`, `few-kernel.patch`, `sim2cards.py`. Related: [R230](R230_rdna_boosts_survey.md) candidate 5 (@briansp2020, rdna-boosts PR #679), [R185](R185_experts_on_the_cpu.md),
[R189](R189_nemochonk_small_ops.md).

## 1. The ceiling

`serve.ps1 nemochonk -Ctx 262144`, two cards, no MTP, greedy, 400 tokens behind each prompt:

| Behind | t/s | ms per token |
| ---: | ---: | ---: |
| 5.5K | 76.9 | 13.01 |
| 30K | 77.6 | 12.88 |
| 187K | 70.5 | 14.18 |

So everything that grows with the context costs 1.3 ms more at 187K than at 30K: indexer, top-k, mask and attention in 8 of 40 layers.

The neighbour went from 88.7 to 117.7 t/s behind 253K (29.4 -> 23.3 ms per step), with q8_0 KV on two R9700. That step holds three changes: the indexer kernels, their path for q8_0 keys, and an attention that reads q8_0 rows of the
selected cells only. Their notes do not say what each part brought. The 6.1 ms they saved are more than four times all that the context costs here, so most of it cannot be repeated.

The indexer alone: 63 us per layer on card 0 and 73 on card 1 (section 2), 3 and 5 layers, 0.55 ms together. The trace shows 0.90 ms for the same 8 launches, because its events add 25-45 us to each.

## 2. The kernel

The kernel for fewer than 8 tokens reads all keys again for every token (25.6 MB per layer at 188K) and adds up each dot product with 5 exchanges between lanes. The new one reads the keys once for all tokens and adds up the 32 products of a token
together, 31 exchanges instead of 160. `libench.hip`, both cards at the same time, each with the whole work, us on card 0 / 1:

| 188K keys | before | new | |
| --- | ---: | ---: | --- |
| 1 token | 63 / 73 | 44 / 50 | reading the keys alone takes 40 |
| 2 tokens | 125 / 144 | 62 / 71 | |
| 4 tokens | 254 / 295 | 109 / 124 | |

In the server:

| | before | new |
| --- | ---: | ---: |
| 256K plan, behind 187K, no MTP | 14.18 ms per token | 14.13 |
| 128K plan with MTP, behind 103K | 19.15 ms per pass of 2.08 rows | 19.13 of 2.12 rows |
| 128K plan with MTP, behind 30K | 18.61 ms per pass of 2.02 rows | 18.70 of 2.05 rows |

By calculation 0.17 ms of 14.2 were possible, and no kernel can save more than 0.23 at this depth, since the keys have to be read. A pass with MTP has only two rows on average, so sharing the keys hardly counts.

With MTP the server showed 2% more tokens per second (91.1 -> 93.3 and 94.4 -> 96.5). That is not the kernel: a pass took the same time, but more drafts were accepted (410 -> 427 and 447 -> 458 of about 600). The sums come in another order, up to 2% apart in
single scores, so the picks at the edge of the best 2,048 cells can differ, and with them the text and its drafts. One run each, so this is chance until shown otherwise.

Other results for no gain in time: taken out. The patch is kept in the harness folder.

## 3. What else the trace showed

- **The six matrices of the linear attention**, 103 us per layer in 32 layers, are the largest single item, 3.3 ms. They are 60.5 MB, so they run at the speed of the memory. Nothing to gain with the cards in turn.
- **Missing experts.** Behind 30K about 10 layers per token wait for the CPU, for 1.5 to 1.9 experts each, 150-190 us per layer: up to 1.8 of 12.9 ms. One expert takes 105 us there, the time to read its 3.4 MB from RAM at 32 GB/s, so the kernel of the CPU is
  not the limit.

## 4. Fewer missing experts, by simulation

The caches of NemoChonk give every cached layer of a card the same number of slots: 278 on card 0 (8 layers), 173 on card 1 (15 layers), and 5 layers lie in VRAM whole. Qwen4 has one pool for all layers since [R198](R198_expert_pool.md). `sim2cards.py` replays the
routing recorded for R210 (1,528 tokens) against the plan of two cards. It gives 16.4 misses per token, the server above had 16 to 17.

| Misses per token | without MTP | 3 rows per step (MTP) |
| --- | ---: | ---: |
| now | 16.4 | 20.6 |
| one pool per card for the layers that are cached now | 14.3 (-13%) | 17.8 (-14%) |
| one pool per card for all layers | 12.6 (-23%) | 15.2 (-26%) |

The wait is 1.8 ms of a token at most, so the pools save up to 0.23 and 0.41 ms, 2 and 3%. The second one also needs 5 more layers in RAM, 8 GB. Different fixed numbers of slots per layer would need no pool, but they would fit the texts they were counted on and no
others. Choosing by how often an expert is used is closed: 5% of the misses in [R184](R184_nemochonk_mtp.md) §6, nothing in R198.

## Next

1. About 170 ms per request outside the graphs ([R195](R195_nemochonk_short_prompts.md) §7): a third or more of the time of a prompt under 300 tokens.
2. One pool for the experts (section 4): a large change for 2-3%, after item 1.
3. For Muse Glimmer and Qwen3.8: the exchange between the cards in dense packets, half its price for passes of 3 rows ([R205](R205_qwen4_both_cards_measured.md) §3). Muse checks 2 to 4 rows in most passes since [R236](R236_muse_reads_less.md), by calculation 1-2%.
