# R205: both cards on every layer of Qwen4, measured before building it (2026-12-28)

## Status

| | |
| --- | --- |
| State | closed 2026-12-28 by decision of the user: measured, not built. No code of the engine changed |
| Result | a round with MTP would take about 1.8 ms less (10.8 -> 9.0 ms, +20% in writing), a token without MTP 1.3 ms less (7.2 -> 5.9, +22%) |
| Price | long prompts about 20% slower. It does not fit at 475K, and Q6 fits nowhere |
| Sum | a recorded agent session at 128K: +1% time with MTP, -4% without (calculated) |
| Next step | none |

Harness (git-ignored): `build_logs/r205-qwen4-both/` (`both_test.cpp`, `helper_test.cpp`, `plans_tp.py`, `session2.py`). Related: [R191](R191_two_cards_one_layer.md), [R192](R192_qwen38_both_cards.md), [R199](R199_decode_kernels.md) §6.

## 1. Question

With Muse and Qwen3.8 each card computes one half of every layer, and they write 1.5-1.9 times as fast. For Qwen4 R200 estimated 2 to 2.5 ms of a round. Is that true, and what does it cost?

## 2. What can be cut

Time per launch on both cards, `readme-q4-mtp-rocm`, a target pass of 3 rows, 9.0 ms in all:

| | ms | |
| --- | ---: | --- |
| Experts and shared expert | 2.6 | can be cut |
| Input matrices of the linear and the full attention | 1.7 | can be cut |
| Output matrices of both | 0.9 | can be cut |
| Hyper-connections, router, block selection, norms, the rest | 3.9 | small kernels, both cards would compute all of them; only the delta net and the attention (0.4) shrink a little |

So at most 2.6 ms can be saved, less the price of 80 exchanges.

## 3. The large matrices alone, on both cards

`both_test.cpp` runs the real kernels on cold weights: 40 layers whole, 20 on each card in turn, against 40 layers in halves on both at once, with an exchange after the attention and after the experts. Best of 4 series of 10 passes, us per pass:

| | 1 row | 3 rows |
| --- | ---: | ---: |
| Whole layers, in turn | 3578 | 4823 |
| Halves, without exchange | 1885 | 2559 |
| Halves, exchange as in `xchg.cu` | 2371 (6.1 us each) | 3437 (11.0 us each) |
| Halves, exchange in dense packets | **2261** (4.7 us each) | **3013** (5.7 us each) |
| Saved | **1318** | **1810** |

The exchange in the tree sends 1024 packets per row, whatever the width. For the 2048 values of Qwen4 293 packets are enough. That halves its price with 3 rows and may help the other models too (not tested).

## 4. Prompts

Now the cards work as a pipeline, and both are busy. Stamps of 59 batches of 1024 tokens (L3, 64K): 11.2 s of kernels on both cards, 8.2 s of them could be cut. In halves a card would need about 117 ms per batch instead of 98, and it would wait for the exchange as well
(Muse and Qwen3.8 lost 2-13% to it). Calculated with 10%:

| New tokens | 1000 | 2000 | 4000 | 8000 | 64,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reading speed | +53% | +14% | -6% | -16% | -23% |

Short prompts gain, since the cards take turns there today.

## 5. Memory

By the rules of `serve.ps1`, clean cards, MiB left on the fuller card, Q4 with ngram drafts:

| Context | In turn | Both | In turn, MTP | Both, MTP |
| --- | ---: | ---: | ---: | ---: |
| 128K | 2801 | 2390 | 2093 | 989 |
| 256K | 1963 | 1391 | 1238 | **-173** |
| 475K | 530 | **-320** | -225 | **-2162** |

Three reasons: the small weights are held twice (490 MiB in all), the cache of the block selection too (632 MiB more per card at 475K), and no layer can move to the emptier card, while the MTP block lies on one of them. If one card selected the blocks for both, 475K without MTP
would have 312 MiB left, and with a desktop of 427 MiB on a card it would still not fit. Q6 lacks 462 MiB at 96K.

## 6. A session

`agent-q4-*-rocm`, 128K, medium, 29 requests of 2026-12-23, computed with the prices above (`session2.py`):

| | First read, 104K tokens | All requests after it | Together |
| --- | ---: | ---: | ---: |
| MTP | 13.3 -> 17.2 s | 29.4 -> 25.9 s | 42.7 -> 43.1 s (+1%) |
| without | 13.3 -> 17.2 s | 40.4 -> 34.6 s | 53.7 -> 51.8 s (-4%) |

## 7. A smaller version: the idle card helps

Layers stay as they are. The other card holds a copy of half of the input matrices of the attention, gets the input (bit for bit, as q8_1 blocks), computes its half of the rows and sends them back. Prompts, KV cache and states do not change. `helper_test.cpp`:

| Saved, us per pass | 1 row | 3 rows |
| --- | ---: | ---: |
| Input matrices, about 230 MiB more per card | 313 | 28 |
| and all experts (12 GiB more, only a limit) | 618 | 728 |

With 3 rows the results, 6144 floats a row, take as long on the way as the card saves. Not worth it either.

## 8. Reading

- The estimate of R200 was close: 1.8 ms instead of 2 to 2.5.
- The gain is real, but only up to 128K with MTP and 256K without, and one long read takes it away again. The main use, 475K, gets nothing.
- It would pay for work with short prompts and long answers.
