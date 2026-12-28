# R208: prompts whose length is not a round number (ROCm, 2026-12-28)

## Status

| | |
| --- | --- |
| State | done for Qwen4 on ROCm, on by default |
| Best result | one card, Q4: a prompt of 4,064 tokens in **0.88 s instead of 1.21**, with MTP 0.99 instead of 1.35; 2,150 tokens in 0.83 s instead of 1.04. Strata's 4K request: 4,599 t/s instead of 3,368, with MTP 4,103 instead of 3,007 |
| Two cards | Q4: 5 to 15% less time where the last part of a prompt has 4 to 64 tokens |
| Price | none measured |
| Open | with MTP still 22% behind Strata at 4K. From 1,800 to 4,000 tokens a prompt on one card takes about the same 0.82-0.89 s: that is the transfer of the experts that are not in VRAM |
| Next step | rare experts of a prompt and the missing ones of a decode step on the CPU, section 7 |

Harness: `build_logs/r194-short-prompts/sweep.py` (`SWEEP_N` = lengths), `build_logs/r208-one-card-short/hist.py` (how many tokens an expert serves). Related:
[R206](R206_tests_again.md) (the gap), [R196](R196_one_card_long_prompts.md), [R198](R198_expert_pool.md).

## 1. How it was found

R206 read Strata's prompt of 4K in 1.37 s on one card, R196 had read 4,096 tokens in 1.00 s. The logs of SpeedBench showed the time jumping with the length: 2,048 tokens 0.83 s,
2,100 0.98 s, 2,154 1.07 s, 2,384 0.86 s. All sweeps before had used round lengths, 1024, 2048, 4096. A sweep of odd ones, Q4 on one card without MTP, ms:

| Tokens | 2048 | 2050 | 2100 | 2300 | 2304 | 2560 | 2700 | 3000 | 3072 | 3500 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 832 | 900 | 989 | 926 | 828 | 836 | 998 | 1031 | 839 | 1121 | 890 |

## 2. Three causes, three changes

1. **The wrong way to bring experts over.** A batch can wait for the routing of each layer and copy only what it needs, or copy all missing experts ahead of the routing, next to
   the compute part. R196 changed to the second way once four fifths of the missing experts were routed. That came true at 3,500 tokens. But waiting also costs the time of the
   compute part, during which the link idles, and by the clock the two are equal at about 1,800. Multiples of 256 always took the fast way, as the parts of a longer prompt.

   | Tokens of the batch | 300 | 700 | 1100 | 1500 | 1900 | 2300 | 2700 | 3100 | 3500 |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | missing experts that are routed | 46% | 54% | 66% | 67% | 70% | 75% | 78% | 79% | 82% |

   Now every batch that waits tells where the two ways are equal, from the bytes it left out and its size (`ggml_cuda_expert_select_count`). Batches from 300 to 1,500 tokens put it
   between 1,640 and 1,850, with and without MTP.
2. **A last slice of the attention under 128 rows.** Qwen4 attends in slices of 1,024 rows. A slice below 128 did not copy the KV from RAM to the card, it read it in place, 2 ms per
   row. The last two slices now share their rows (`qwen4exp_qsa_slice_tokens`). Only plans with the KV in RAM gain.
3. **A last part of 4 to 64 tokens on two cards.** There a prompt runs in parts of 1,024 tokens, and such a tail went to the decode scheduler, which built a graph of that width.
   It stays on the prompt scheduler now (`sched_pp_tail`). Plans with an expert arena keep the old way.

## 3. Conditions

`build-rocm102`, RX 9070 XT at stock, PCIe 4.0 x8 each, Ryzen 7 5800X3D, 64 GB RAM at 3000 MT/s, Windows 11. `serve` plans, 98K context, KV f8_e4m3. New prompts of text in two runs
per length.

## 4. Results

### 4a. One card, Q4, ms

| Tokens | 1100 | 1500 | 1900 | 2050 | 2100 | 2150 | 2300 | 2700 | 3100 | 3500 | 4064 | 4150 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 778 | 765 | 842 | 864-900 | 989 | - | 926-934 | 998-1007 | 1136 | 1121 | 1207 | - |
| change 1 | 749-790 | 780 | 816 | 821 | 955 | 1035 | 826 | 833 | 942 | 848 | 888 | 1130 |
| **changes 1 and 2** | **721** | - | - | **816** | **822** | **825** | - | - | **843** | - | **884** | **880** |

The 4,064 tokens of the row "before" are from R206; in a sweep where longer waiting batches came first they took 882.

### 4b. Strata's requests, one card, reading / writing in t/s / first word

| Drafts | 4K, R206 | 4K, now | 16K, R206 | 16K, now | Checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 3,368 / 107 / 1.24 s | **4,599 / 107 / 0.92 s** | 5,886 / 104 / 2.81 s | 5,920 / 105 / 2.79 s | 9/12, as before |
| MTP | 3,007 / 123 / 1.37 s | **4,103 / 128 / 1.02 s** | 5,661 / 117 / 2.93 s | 5,691 / 123 / 2.93 s | 10/12, as before |

Strata publishes 5,248 / 95 / 0.79 s for 4K with MTP. SpeedBench was not run again: most of its prompts have 1,800 to 2,060 tokens, where little changed.

### 4c. Two cards, Q4, ms

| Tokens | 1024 | 1030 | 1050 | 1080 | 1100 | 2060 | 2110 | 4150 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 160 | 190 | 197 | 215 | 182 | 307 | 330 | 556 |
| **now** | 159 | 176 | 179 | 183 | 184 | 286 | 290 | 521 |

With MTP the same, 20 to 37 ms less. One prompt in 17 has such a tail. Qwen3.8 on two cards did not change.

### 4d. Other plans on one card

Q6: 2,050 to 4,064 tokens in 1.31-1.36 s, without a jump (no odd lengths were measured before). L3: Q4 5317 / 93, Q6 4560 / 76, answers right; long prompts do not change.

## 5. Checks

| Check | Result |
| --- | --- |
| `lab ext repeat`, Q4 with MTP, one card and two | 0 of 72 differ, both |
| `lab gate rocm` (two cards) | 12 of 12, the stored answers unchanged, KLD as in [R207](R207_mtp_at_475k.md) |

## 6. What did not work

- **Even slices for NemoChonk**: no gain at any of six lengths, removed.
- **Even slices as the cause on two cards.** That was the first guess. The time stayed, because parts of 1,024 tokens are never sliced; a sweep in steps of 8 tokens showed the limit of 64.

## 7. Next

The transfer sets the time on one card. 5,365 of the 10,240 experts are not in VRAM when a prompt starts, about 10 GB, and x8 carries 12.9 GB/s.

- **Rare experts on the CPU**, as NemoChonk has it since [R195](R195_nemochonk_short_prompts.md). In 2,048 tokens 12% of all experts serve at most 8 tokens, in 1,024 25%, in 256 38% (`hist.py`, the routing
  recorded in R198). An estimate from the times of NemoChonk's experts, not a measurement: a third less time at 2,048 tokens, half at 300 to 1,000. The same code serves a
  decode step, where missing experts take 7.5 of 20 ms. It needs kernels for the card and for the CPU that give the same bits for the three matrices of Qwen4's experts.
- **Less room for the buffers of a short prompt.** Every prompt takes the space of a full batch of 8,192 tokens from the pool, about 875 experts. By calculation 0.07 s of 0.83 at 2,048
  tokens, and the answer after it would start with them still there.
