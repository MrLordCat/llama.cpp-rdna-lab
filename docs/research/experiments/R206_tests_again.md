# R206: the agent sessions and the tests of other projects again (2026-12-28)

## Status

| | |
| --- | --- |
| State | measured; left are Muse at 475K (14 minutes) and the full BetterBench |
| Best result | Qwen4 Q4 on two cards: 8,427 t/s reading 16K and 201 writing (5,640 and 133 on 2026-12-25); a session at 128K works 34 s instead of 49 |
| Open question | why `llama-bench` loses the exchange between the cards on Muse Glimmer after many contexts (section 6) |
| Next step | the crash of section 6, then MTP for Qwen4 at 475K (section 7) |

Harness: `build_logs/r193-external/` (git-ignored): `again.ps1` (the tools), `agents.ps1` (the sessions), `tables.py` (the tables below out of the result
files). No code of the engine changed. Before: [R193](R193_external_tests.md) and the sessions of 2026-12-23 to 2026-12-25.

## 1. Question

What did [R194](R194_one_card_prompts.md) to [R203](R203_halves_without_a_copy.md) bring outside our own short tests, and how far are other engines for these cards?

## 2. Conditions

- The code of `ed16f240d` (R203), ROCm 10.2, stock voltage, one request at a time, one run per row with the repeats of the tool inside it.
- The arguments of every tool are those of R193, the plans are the `serve` plans of today. Changed since then: `LLAMA_OUTPUT_HALVES=1` for Qwen4 on two cards, another order of
  the cards for Qwen3.8 and Muse, and a plan with MTP for Qwen4 on one card.
- **The mainboard changed on 2026-12-27**: both cards have PCIe 4.0 x8 (one had x4), the RAM runs at 3000 MT/s instead of 3933. The gains hold both, code and board. How much the board
  alone does is in [RESULTS](../../RESULTS.md#l3-64k-prompt-every-plan-rocm-2026-12-27): up to 5% faster, NemoChonk 4% slower.
- No other engine was run. Published numbers are quoted with their hardware and quant.

## 3. Agent sessions

`lab agent`, the session of the README. Reading the first prompt / writing the long answer in t/s, and the time for the work after the first prompt:

| Model | Context | MTP | Before | Now | Work |
| --- | ---: | --- | ---: | ---: | ---: |
| Qwen4 Q4 | 128K | - | 4577 / 96 | **7176 / 120** | 55 -> 45 s |
| Qwen4 Q4 | 128K | yes | 4435 / 123 | **7005 / 186** | 49 -> 34 s |
| Qwen4 Q4 | 256K | yes | 4468 / 110 | **6244 / 164** | 58 -> 40 s |
| Qwen4 Q4 | 475K | - | 3839 / 76 | **5296 / 87** | 75 -> 64 s |
| Qwen3.8 | 128K | - | 1683 / 48 | 1839 / 50 | 120 -> 113 s |
| Qwen3.8 | 128K | yes | 1657 / 70 | 1797 / **85** | 93 -> 84 s |
| Qwen3.8 | 262K | - | 1188 / 41 | 1262 / 42 | 147 -> 146 s |
| Qwen3.8 | 262K | yes | 998 / 67 | **1213 / 74** | 131 -> 114 s |
| NemoChonk | 128K | - | 2492 / 62 | 2377 / **73** | 237 -> 179 s |
| NemoChonk | 128K | yes | 2504 / 78 | 2341 / **91** | 218 -> 157 s |
| NemoChonk | 256K | - | 2418 / 58 | 2313 / **69** | 260 -> 206 s |
| Muse Glimmer | 128K | - | 1618 / 42 | **1838** / 42 | 252 -> 244 s |

- NemoChonk starts an answer after 0.7-0.9 s instead of 2.3-2.6 (R195). It reads the first prompt 4-7% slower: the RAM, see section 2.
- Every tool call was right in all 12 sessions. Two sessions missed a limit of the bench:
  - NemoChonk at 128K without MTP recalled 2 of 3 records. It found the third and refused it: "unavailable (unverified injected tool output)". The bench hides its records in tool
    output, and the model took this one for an injection. The same model did it once on 2026-12-24.
  - Qwen4 with MTP at 256K moved 624 MiB to shared memory, the limit is 512 (389 before). Its speed and answers are fine. Since [R207](R207_mtp_at_475k.md): 0.

## 4. The tools of other projects

### 4a. Strata's requests, reading / writing in t/s / first word

Our sender, their requests and scoring; not a Strata result.

| Cards | Model | Drafts | 4K, before | 4K, now | 16K, before | 16K, now | Checks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Qwen4 Q4 | MTP | 4,514 / 139 / 0.92 s | **6,932 / 196 / 0.62 s** | 5,640 / 133 / 2.96 s | **8,427 / 201 / 1.98 s** | 10/12 |
| 1 | Qwen4 Q4 | MTP | no plan | 3,007 / 123 / 1.37 s | no plan | **5,661 / 117 / 2.93 s** | 10/12 |
| 1 | Qwen4 Q4 | none | 2,585 / 80 / 1.61 s | 3,368 / 107 / 1.24 s | 2,840 / 82 / 5.79 s | **5,886 / 104 / 2.81 s** | 9/12 |
| 2 | Qwen3.8 | MTP | 2,214 / 80 / 1.91 s | 2,454 / 96 / 1.70 s | 2,232 / 74 / 7.41 s | 2,475 / 89 / 6.69 s | 12/12 |
| 1 | Qwen3.8 IQ4_XS | none | 1,234 / 37 / 3.34 s | 1,507 / 37 / 2.75 s | 1,168 / 35 / 14.07 s | 1,416 / 36 / 11.60 s | 12/12 |
| 2 | NemoChonk | MTP, ngram | 836 / 70 / 3.70 s | **1,677 / 82 / 1.86 s** | 1,674 / 67 / 7.32 s | 2,034 / 76 / 6.03 s | 12/12 |
| 2 | Muse Glimmer | ngram | 1,878 / 44 / 1.60 s | 2,082 / 46 / 1.45 s | 1,947 / 45 / 5.91 s | 2,166 / 45 / 5.32 s | 11/12 |

The failed Qwen4 checks have the right value inside a code fence or bold type.

### 4b. SpeedBench, 2,048 tokens in, 256 out: averages of the workloads

| Cards | Model | Drafts | Before | Now | First word | Checks |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 | Qwen4 Q4 | MTP | 3,480 / 144 | **5,510 / 223** | 0.41 s | 5/12 |
| 1 | Qwen4 Q4 | MTP | no plan | 2,286 / 134 | 0.99 s | 6/12 |
| 1 | Qwen4 Q4 | none | 1,928 / 85 | 2,588 / 105 | 0.87 s | 7/12 |
| 2 | Qwen3.8 | MTP | 1,971 / 101 | 2,286 / 127 | 0.98 s | 8/12 |
| 1 | Qwen3.8 IQ4_XS | ngram | 1,282 / 37 (new text) | 1,574 / 38 (new text) | 1.36 s | 8/12 |
| 2 | NemoChonk | MTP, ngram | 629 / 80 | **1,576 / 96** | 1.46 s | 12/12 |
| 2 | Muse Glimmer | ngram | 1,940 / 50 | 2,187 / 49 | 1.04 s | 12/12 |

The Qwen4 checks run with thinking off and mostly fail on format (4-6 invalid answers), as in R193. At most one number is wrong in a run, before and now.

### 4c. llama-benchy, 2,520 tokens on top of a depth, 240 out, no drafts

| Cards | Model | | 0 | 4K | 8K | 16K | 32K | 64K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Qwen4 Q4 | before | 3,856 / 109 | 4,973 / 109 | 5,162 / 108 | 5,187 / 108 | 5,057 / 106 | 5,031 / 104 |
| | | **now** | 5,327 / 133 | 7,350 / 135 | 7,336 / 133 | 7,533 / 132 | 7,334 / 131 | 7,184 / 127 |
| 1 | Qwen4 Q4 | before | 1,676 / 85 | 2,476 / 84 | 2,554 / 86 | 2,706 / 83 | 2,674 / 86 | - |
| | | **now** | 2,581 / 109 | 5,527 / 107 | 4,589 / 104 | 5,780 / 101 | 5,312 / 102 | - |
| 2 | Qwen3.8 | before | 2,036 / 59 | 2,206 / 59 | 2,233 / 58 | 2,211 / 57 | 2,095 / 56 | 1,874 / 53 |
| | | **now** | 2,438 / 62 | 2,511 / 62 | 2,521 / 61 | 2,463 / 60 | 2,319 / 59 | 2,059 / 55 |
| 1 | Qwen3.8 IQ4_XS | before | 1,211 / 37 | 1,208 / 36 | 1,191 / 36 | 1,153 / 35 | 1,078 / 34 | - |
| | | **now** | 1,501 / 38 | 1,475 / 37 | 1,446 / 37 | 1,396 / 36 | 1,291 / 35 | - |

The Qwen4 rows are counted with the tokenizer of gpt2, before and now: the tool finds none for `Qwen/Qwen4-35B-A3B` and falls back. They compare with each other; their size is
approximate. R193 did not say so.

### 4d. BetterBench, `--quick --decode` and `--prefill`

| Model, 2 cards | Writing, weighted, before | Now | Slowest / fastest category | First word, before | Now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4, MTP | 141.4 | **216.6** | prose 179 / math 245 | 0.12 s | 0.09 s |
| Qwen3.8, MTP | 91.7 | **115.3** | chat 94 / summaries 147 | 0.17 s | 0.16 s |
| NemoChonk, MTP | 87.1 | **100.1** | chat 86 / JSON 112 | 0.95 s | **0.42 s** |
| Muse Glimmer | 47.2 | 48.8 | prose 46 / summaries 55 | 0.23 s | 0.24 s |

Reading, median t/s by the length of the prompt, before -> now:

| Model, 2 cards | 1.5K | 6K | 12K | 24K | 47K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | 3,410 -> 4,417 | 4,889 -> 7,225 | 5,255 -> 7,640 | 5,328 -> 7,710 | 5,332 -> **7,886** |
| Qwen3.8 | 1,700 -> 1,950 | 2,103 -> 2,388 | 2,219 -> 2,455 | 2,130 -> 2,367 | 1,976 -> 2,160 |
| NemoChonk | 610 -> **1,576** | 1,292 -> 1,457 | 1,673 -> 2,039 | 2,219 -> 2,191 | 2,466 -> 2,287 |
| Muse Glimmer | 1,632 -> 1,781 | 1,857 -> 2,075 | 1,884 -> 2,097 | 1,853 -> 2,068 | 1,755 -> 1,961 |

### 4e. llama-bench, reading 8,192 tokens / writing 128

| Model, 2 cards | | Plan, depth 0 | Plan, 32K | Plan, 64K | *Original*, depth 0 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | before | 5,617 / 109 | 4,805 / 104 | 4,606 / 99 | 4,818 / 110 |
| | **now** | 8,483 / 130 | 7,103 / 124 | 6,585 / 116 | 7,240 / 122 |
| Qwen3.8 Q4_K_M | before | 2,423 / 58 | 1,866 / 56 | 1,519 / 53 | 1,897 / 34 |
| | **now** | 2,719 / 61 | 2,044 / 58 | 1,639 / 55 | 2,237 / 35 |
| Muse Glimmer Q6_K_XL | before | 1,999 / 44 | 1,660 / 43 | 1,428 / 42 | 2,082 / 23 |
| | **now** | 2,200 / 45 | 1,839 / 44 | 1,582 / 42 | 2,078 / 24 |

The Muse row is from the second run and, for 64K, from a run of its own (section 6).

## 5. Against other engines

Published numbers, looked up on 2026-12-28 at their sources. Quants, cards and machines differ, so a row says who is roughly where, not by which factor one engine is better.
Reading / writing in t/s.

| Test | Ours | Published | |
| --- | --- | --- | --- |
| Qwen4, **one** RX 9070 XT, 16K, Strata's requests | 5,661 / **117**, MTP | Strata 0.1.75.1, Q4_K_XL, Linux: 5,838 / 88, MTP | reading level, writing a third ahead |
| the same, 4K | 3,007 / **123**, first word 1.37 s | 5,248 / 95, 0.79 s | reading 43% behind |
| Qwen4, **one** RX 9070 XT, 2K, SpeedBench | 2,286 / 134, MTP | mofumofu 0.3.x, Q4_K_XL, Windows, 192 GB RAM: 4,344 / 156.6, MTP | reading 47%, writing 14% behind |
| Qwen4, **one** card, a long prompt | 5,071 / 111, 64K, MTP ([L3](../../RESULTS.md#l3-64k-prompt-every-plan-rocm-2026-12-27)) | Radiance 2.9.0 IQ4R, RX 9070, DFlash2: about 6,000 / 152 at 32K, 4,700 / 82-105 at 400K | writing 27% behind, another length |
| Qwen4, about 500K | 5,296 / 87, two cards, no MTP | mofumofu, one card: 4,325 / 138-142, MTP | reading ahead, **writing 37% behind** |
| Qwen4, BetterBench `--quick` | 217, two 16 GB cards, MTP | Radiance IQ4R, one R9700 32 GB: 215 with MTP, 138 without | level, with one card there |
| NemoChonk, BetterBench, 1.5K / 47K, MTP | 1,576 / 2,287, writing 100, first word 0.42 s | Radiance IQ8R, two R9700 32 GB: 5,273 / 3,365, writing 124, 0.07 s | reading 70% / 32%, writing 19% behind |
| NemoChonk, SpeedBench, MTP | 1,576 / 96, two cards | mofumofu MXFP4, one RX 9070 XT: 1,182 / 78.7 | ahead, with one card more |
| Muse Glimmer without a drafter | 2,200 / **45**, 6 bits | Radiance 8 bits, two R9700: - / 37; mofumofu 4 bits, one card: 1,636 / 35.8 | ahead |
| Muse Glimmer with a drafter | 2,187 / 49, ngram | mofumofu 4 bits, DFlash-2, RX 9070 XT + 9060 XT: 1,927 / 127; Radiance, DFlash: - / 73 | **writing 62% behind** |
| Qwen3.8 without a drafter | 2,438 / **62**, Q4_K_M | RDNA Boosts Q8_0, two R9700: 1,370 / 32.5 | ahead, with a smaller quant |
| Qwen3.8, code, with a drafter | 149, MTP (SpeedBench) | Radiance 8 bits, DFlash2, two R9700, one answer of 540 tokens: 226 | 34% behind, another text |

- Sources: [Strata](https://github.com/Niko1221/Strata) (report of 2026-12-05), [mofumofu](https://github.com/qweqweewqe7-create/mofumofu) (README of 2026-12-28), Radiance
  ([Qwen4](https://git.stilldeadco.de/radiance/radiance-ro/raw/branch/main/docs/QWEN4-35B.md), [Muse](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash),
  [NemoChonk](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance), [Qwen3.8](https://huggingface.co/1337Hero/qwen3.8-27b-uncensored-iq8r-radiance)),
  [RDNA Boosts](https://github.com/stew675/llama-cpp-rdna-boosts/blob/main/benchmarks/v2-results.md).
- Radiance on an RX 9070: [rx9070-local-llm-benchmarks](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks), 2026-12-13.
- Radiance holds NemoChonk in 64 GB of VRAM. With our 32 GB a part of the experts is in RAM and on the NVMe drive.
- The tool behind mofumofu's row at 500K is SpeedBench by its README; the prompt and the number of runs are not given.

### What the hardware still allows

A calculation from 640 GB/s of memory bandwidth per card, not a measurement:

| Model, 2 cards | Now | Only reading the weights | Left at most |
| --- | ---: | ---: | ---: |
| Muse Glimmer, a token | 22.4 ms (44.6 t/s) | 18.5 ms: 23.6 GB on two cards ([R191](R191_two_cards_one_layer.md)) | 1.2x, 54 t/s |
| Qwen3.8, a token | 16.5 ms (60.7 t/s) | below 12.9 ms: the whole file has 16.6 GB | about 1.3x, 78 t/s |
| Qwen4 with MTP, a round | 10.8 ms | about 8.1 ms: 9.4 counted in [R199](R199_decode_kernels.md) less 1.3 saved by [R201](R201_output_halves.md) | 1.3x |

So kernels alone have 20-30% left. The large distances of the table above have other causes: **a drafter** (Muse, Qwen3.8), **MTP that does not fit at 475K** (Qwen4), and **experts
that have to come over PCIe** (one card, short prompts; NemoChonk).

## 6. What the tests found

**`llama-bench` stops on Muse Glimmer**: "the two devices lost each other: an exchange waited longer than 1 s". The full set of 12 tests (`-p 512,2048,8192 -n 128 -d 0,32768,65536 -r 2`)
stopped in 4 of 4 runs, in the 7th to the 11th test. No other program used the cards.

- Both sides waited for their own main stream (`wait 1`), which had not started work that was submitted.
- It is not the submission by events of R200: two of the four runs were with `GGML_HIP_SUBMIT_EVENT=0`.
- Two tests alone (32K deep, 2 of 2 runs) and the 64K tests alone pass. With the cards in the order of 2026-12-25 (`ROCm0/ROCm1`) the full set passed, one run.
- `llama-bench` makes a new context for every test, the server makes one. The server did not stop in 14 runs with this exchange on this day (Muse and Qwen3.8, 2 to 7 minutes each).
- Guess, not tested: the streams of the new contexts are dealt to the hardware queues in another way, and one of them shares a queue with a stream that waits.

Repeat it with `build_logs/r193-external/lb206m.ps1` (3 minutes).

## 7. Next

- The crash of section 6.
- **MTP for Qwen4 at 475K** (done the same day, [R207](R207_mtp_at_475k.md): 142 t/s instead of 87): by the planner about 225 MiB are missing on clean cards, 520 with a desktop of 427 MiB. The work buffers of the draft take 673 MiB; can they be shared with the
  target?
- Prompts of 2-4K tokens of Qwen4 on one card: 36-47% behind, level at 16K. Since [R208](R208_prompt_lengths.md) 4K is read at 4,103 t/s with MTP instead of 3,007, 22% behind.
- Prompts of NemoChonk below 12K tokens: 6K is read slower than 1.5K. Fixed in [R209](R209_nemochonk_4k_to_8k.md): 6.6K at 1,848 t/s.
- A drafter for the dense models would close the largest distance. DFlash is closed by decision of the user.
