# R192: both cards on every layer for Qwen3.8-27B (2026-12-25)

## Status

| | |
| --- | --- |
| State | done on ROCm with two cards, on by default in `serve.ps1 qwen38` (`$env:LLAMA_TP = '0'` before the start: off) |
| Best result | agent sessions write 50 / 48 t/s at 128K (32 / 29 before) and 78 / 70 with MTP (62 / 52); prompts are read 9% faster, 25% with MTP |
| New | MTP now fits at the model's full 262K |
| Price | at 262K with MTP only a batch of 1024 fits, and prompts are read at 998 t/s |
| Open question | the same as in [R191](R191_two_cards_one_layer.md): a card kept busy by another program for more than 1 s stops the server |

Harness: `build_logs/r192-tp-qwen38/` (git-ignored): `bench.ps1`, `kl.ps1`, `srv.ps1`, `tl.ps1`. The exchange itself is described in R191.

## 1. Hypothesis

Qwen3.8-27B is dense: 15.1 GiB of weights for every token. With the cards in turn it writes 34 t/s in a short test. Half of the weights
on each card at the same time gave Muse Glimmer 1.9x. Qwen3.8 has more layers with less work in each, so the exchanges weigh more, and
three quarters of its layers are recurrent (gated delta net), for which there was no rule.

## 2. What is new against R191

- **Recurrent layers.** Their heads are cut in periodic chunks, because the kernel derives the K head from the index of the V head. The loader can now
  read a tensor in such chunks, and the weights check knows them. Full-attention layers are cut into contiguous halves.
- **States between the parts of a prompt.** A batch still travels in two parts. The second part continues the recurrent and convolution state where the first
  one left it.
- **MTP** stays whole on the second card, with the whole output matrix. The main graph uses a view of its half of that matrix.
- **The graph of a prompt is submitted in turns of a few layers.** The launch queue of HIP on Windows is limited. If one card's queue is full of kernels that wait
  for the other card, the host cannot launch what they wait for.
- **Fusions:** `XCHG_NORM` also takes the exchange with one norm, and up to 8 rows; `GDN_PROLOGUE` also takes q and k with an L2 norm.
- **The batch is 4096 where it fits.** Two parts of 2048 rows keep both cards busier than two of 512.

## 3. Conditions

Qwen3.8-27B UD-Q4_K_M, `build-rocm102`, two RX 9070 XT at stock, one of them in a PCIe 4.0 x4 slot, KV f8_e4m3. Sessions: the `serve` plan, ngram-v2,
one run per row.

## 4. Results

### 4a. Writing, step by step

`llama-bench`, 64 tokens, empty context:

| State | t/s |
| --- | ---: |
| cards in turn | 34.0 |
| both cards | 51.8 |
| `XCHG_NORM` for this model | 54.7 |
| `GDN_PROLOGUE` for this model | **56.5** |

Of 16.9 ms per token 14 ms are matrices (measured before the last fusion), 1.3-1.4 ms exchanges. Little is left to gain here.

### 4b. Reading 64K tokens

`llama-bench -p 65536 -b 8192`:

| Batch | in turn | both, 2 parts |
| --- | ---: | ---: |
| 1024 | 1736 | 1528 |
| 2048 | **1977** | 1735 |
| 4096 | not measured | **1928** |

With both cards the batch matters more. The old plan used 1024; in turn, a batch of 2048 would have been 14% faster too.

### 4c. Agent sessions

| Session | | Batch | First read, t/s | First word: median / worst | Writing: short / long | A file back | Work |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | in turn | 1024 | 1547 | 0.48 / 16.0 s | 32 / 29 | 195 | 161 s |
| | **both** | 4096 | **1683** | 0.46 / 14.4 s | **50 / 48** | 263 | **120 s** |
| 128K, MTP | in turn | 1024 | 1325 | 1.08 / 18.8 s | 62 / 52 | 241 | 127 s |
| | **both** | 4096 | **1657** | 0.73 / 15.3 s | **78 / 70** | 300 | **93 s** |
| 262K | in turn | 1024 | 1106 | 0.64 / 30.1 s | 23 / 23 | 141 | 238 s |
| | **both** | 4096 | **1188** | 0.56 / 23.3 s | **42 / 41** | 211 | **147 s** |
| 262K, MTP | in turn | | does not fit | | | | |
| | **both** | 1024 | 998 | 1.03 / 31.0 s | 72 / 67 | 240 | 131 s |

All tool calls and recalls were right. Runs: `20261225T175811Z-medium-ub4096`, `20261225T175408Z-medium-ub4096`, `20261225T184413Z-max-plan`,
`20261225T181924Z-max-plan2`.

`readme-qwen38`, answers right:

| Prompt | in turn | both |
| --- | ---: | ---: |
| 64,287 (L3) | 1779 / 35 | **1939 / 57** |
| the same, MTP | 1629 / 70 | **1909 / 92** |
| 7,901 (L1) | 2037 / 33 | **2416 / 57** |
| the same, MTP | 1902 / 66 | **2316 / 82** |

### 4d. Memory

Peaks of the fuller card: 11,850 MiB at 128K, 13,466 with MTP; 13,866 at 262K, 15,009 with MTP. At 262K with MTP a batch of 2048 failed: Windows moved
1.5 GB out of a card at a peak of 15,263 MiB, 65 MiB below the limit the plan had computed. The plan now keeps 150 MiB more and takes 1024 there. It puts the
card with more room second, because that one holds MTP.

## 5. Quality

KL divergence against the cards in turn, wikitext-2, 2 x 512 tokens:

| Path | Mean KLD | 99% |
| --- | ---: | ---: |
| in turn, one token at a time (the noise of another batch size) | 0.00041 | not noted |
| both, one token at a time | 0.00035 | 0.0030 |
| both, batches of 512 | 0.00021 | 0.0024 |

- `lab gate rocm`: ok (`20261225T183048Z`), the golden texts of Qwen3.8 and Qwen4 unchanged. The gate runs with the cards in turn; the split itself is
  covered by the table above and by the sessions.
- Muse Glimmer after the shared changes: 42.7 t/s and 2063 t/s for 4K tokens, no loss.
- Unit tests, CPU and Vulkan builds pass.
- `GDN_PROLOGUE` in its verify mode reports differences in one of its outputs. The likely cause is the check itself, whose replaced nodes run in place; this is
  not proven. Perplexity with and without the fusion is the same to the last digit.

## 6. What did not work

- **"The two devices lost each other" at the first MTP request.** One side had a `VIEW` node between the exchange and the addition, so only the other
  side fused them. Both sides must have the same nodes around an exchange.
- **The same error in longer prompts.** HIP grows the private memory of kernels inside a launch, and first waits until the card is idle. The card was waiting for
  the other one. A small kernel with 1 KiB of private memory now runs before the first exchange.
- **A stop of the server, found after the push** by SpeedBench ([R193](R193_external_tests.md)): `GGML_ASSERT(rows == 1 || xchg_rows_apart...)`. The last batch of a prompt had 3 rows, and the
  memory plan of one side let the output overlap the input. The rows are now copied aside first (`2e21a9d88`). KL divergence with 2, 3, 5 and 8 rows per batch: 0.00035-0.00038,
  without the fusion 0.00038-0.00041.
- **Four parts, or one part, per batch** read slower than two (1738 and 1476 t/s).
- **The bench flagged 10 MiB of extra host memory** with a batch of 4096: 160 -> 170 MiB. The allocator adds 1/16 to a buffer that grows; the old plan had 40 -> 43.
  The check now allows this 1/16 in ordinary RAM. Growth on a card still counts from the first byte.

## 7. Next

- Muse Glimmer with a larger batch: 1904 t/s with 2048 and 1929 with 4096 against 1807 with 1024 at 64K, for about 160 MiB more per card. Decided against: the memory is worth more than 5-7%.
- Short prompts and one card in an x4 slot: see R191.
