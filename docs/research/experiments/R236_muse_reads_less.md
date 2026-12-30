# R236: Muse Glimmer: read less of the weights, or get more from one reading (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | closed (2026-12-30): short drafts from the own text are in and on for `muse`; reading fewer weights is measured and not built |
| Best result | **agent sessions 43 -> 50 t/s at 128K, 39 -> 44 at 475K**; six tasks 52.9 -> 57.3 t/s; no second model, 70-270 MiB of VRAM per card |
| Open question | none |
| Next step | none |

Harness: `build_logs/r236-read-less/` (git-ignored): `norms.py`, `ffnsim.cpp`, `toplog.cpp`, `recycle.py`, `short.py`, `speed.py`, `exact.py`, `clean.py`, `run.ps1`. Related: [R191](R191_two_cards_one_layer.md) (both cards on
every layer), [R235](R235_drafts_for_muse.md) (drafting models, closed by the user), [R204](R204_short_ngram_drafts.md) (shorter ngram drafts for Qwen4, rejected).

The user's question: where does Muse spend time that can be saved without a loss of quality, and without a second model?

## 1. Where the time goes

A pass takes 22.1 ms in the server. 20.7 ms are 24.8 GB of weights at the speed of the memory (R191). So there are two ways only: read fewer bytes, or make more tokens from one reading.

## 2. Reading fewer bytes

**Packing without loss: nothing to gain.** The weights are close to random numbers for their number of bits. The FFN is 19.5 of the 24.8 GB:

| | Bits of a weight | Entropy | Packed size at best |
| --- | ---: | ---: | ---: |
| Q8_0, 10.7 GB | 8 | 7.67 | 96.9% |
| Q6_K, 8.7 GB | 6 | 5.79 | 99.4% |

The KV cache could be packed (R221) because neighbours in it are alike. Weights are not.

**Leaving out neurons that do little for a token.** An FFN has 19,968 neurons. `ffnsim.cpp` runs the real model and decides for every token and neuron how many bits of its three weight rows are needed: all, the upper ones, or none. What is not
read becomes an error of the measured size in the real activations. The neurons are not sparse: only 7% of them are below 1/32 of the mean share, and the 0.2% largest carry 38% of the output.

| Error allowed per part | Read, of 24.8 GB | KLD | 99% of the places below | Same best token |
| --- | ---: | ---: | ---: | ---: |
| none, but batches of 8 instead of 1,024 rows (the noise of the kernels today) | 24.8 | 0.0007 | 0.011 | 99.4% |
| 0.01 | 23.6 | 0.0006 | 0.012 | 99.5% |
| 0.03 | **21.2** | 0.0007 | 0.009 | 99.4% |
| 0.05 | 19.1 | 0.0017 | 0.023 | 99.0% |
| 0.1 | 16.0 | 0.0114 | 0.143 | 96.7% |

Weighing the error by how much a layer adds to the stream moves nothing (20.1 GB at 0.0017, 17.6 at 0.0039).

At the noise of today 14% of the bytes can stay unread, at most 3 of 22 ms. For that every weight has to be stored in two planes, every kernel for prompts and checks has to put them together again, and each layer gets a step that picks the rows, which
are then read in pieces instead of in one stream. It is also an extra error next to the noise, not instead of it. **Not built:** a large change for a gain that the picking would mostly use up.

## 3. More tokens from one reading

`ngram-v2` drafts only behind a match of 12 tokens, so in five of six tasks it does nothing. But a second token in a pass costs about 1 ms of 22. A guess pays from a chance of about 5% on, and guesses of that kind are in the text itself.

**The rule.** Where no long match is found, take what followed the last two tokens, or the last one, when they stood there before. Every guess belongs to a class: tokens of the context (1 or 2), how many of up to three earlier places agree
with it, and how many there are. How often a class is right is learned while writing. A token is drafted while the chance that it and all before it are right is above 5%, three at most. Nothing in it knows a language or a kind of text.

Simulated on the texts of R235 (`short.py`): 44.1 -> 50.3 t/s. Longer contexts (3, 5, 8 tokens), drafts of 6 and the memory of Muse's own probabilities (`recycle.py`: what Muse found most probable behind these tokens the last time) bring nothing more.

**The first run was slower,** 51.5 instead of 52.9 t/s. Each change of the number of rows built the graph again, 5-10 ms. The parked graphs of D148 were on for models with MTP or replay only. Now they are also on where
`LLAMA_TG_GRAPH_SLOTS_TARGET` is set, and `ngram-v2` with short drafts sets it to one graph per width: 0.6-1.2 ms instead of 5.5-10.

**Measured** in the server, both cards, 128K, Muse's own sampling and thinking, 760 tokens per task:

| Task | Before, t/s | Now, t/s | Right / drafted now |
| --- | ---: | ---: | ---: |
| code | 46.3 | **52.2** | 160 / 689 |
| Russian 1 | 46.2 | 46.2 | 51 / 432 |
| arithmetic | 47.7 | **60.3** | 238 / 601 |
| review of a file | 180.0 | **203.0** | 640 / 765 |
| story | 46.0 | 47.5 | 77 / 460 |
| Russian 2 | 45.6 | 46.9 | 55 / 333 |
| **all six** | **52.9** | **57.3** | |
| new code behind 50K tokens of code, two seeds | 44.4 / 46.4 | **53.1 / 54.0** | 443 / 1890 |
| Russian answer about the same code, two seeds | 45.3 / 43.9 | **51.1 / 49.3** | 359 / 2060 |
| **both, two seeds** | **45.0** | **51.8** | |

- **475K:** code, arithmetic and review together 62.9 -> 71.8 t/s. Memory of the server 13,955 / 14,003 -> 14,046 / 14,252 MiB, nothing more in shared memory.
- A least chance of 10% instead of 5% was not better (`LLAMA_NGRAM_V2_SHORT_MIN`).
- The texts are drawn, so the two columns of a row are not the same text. The sums are the safer numbers.

## 4. Is the answer the same?

A draft is only kept where Muse draws the same token itself, so quality cannot change by the rule. Bytes can: a pass over two rows adds the same numbers in another order. Greedy, 400 tokens per task (`exact.py`, `clean.py`):

| Compared | Mean difference of a log-probability | Largest |
| --- | ---: | ---: |
| no drafts at all / `ngram-v2` as before, in the story | 0.0130 | 0.099 |
| no drafts at all / short drafts, in the story | 0.0135 | 0.069 |
| no drafts at all / short drafts, all tasks | 0.0128 | 0.141 |

- The short drafts give the noise that `ngram-v2` gave before. In arithmetic and in the review all 400 tokens are those of the run without drafts.
- Where texts part, the two best tokens were nearly level: 50.0 / 49.2%, 38.7 / 37.5%, 32.5 / 30.7%, 36.6 / 31.9%, 35.6 / 29.9%.
- The server reports an accepted draft as 100% probable. Comparisons have to leave these tokens out.
- `lab gate rocm`: 12 of 12 (Qwen4 and Qwen3.8, where short drafts are off).

## 5. Switches

| | |
| --- | --- |
| `--spec-ngram-v2-n-short N` | up to N tokens (0-7), default 0. `serve.ps1 muse` sets 3; `-Extra '--spec-ngram-v2-n-short','0'` turns it off |
| `LLAMA_NGRAM_V2_SHORT_MIN` | least chance of a drafted token, 0.05 |
| `LLAMA_TG_GRAPH_SLOTS_TARGET` | parked graphs of the target, set to N + 1 when it is not given |

For models where a second row is expensive (MoE: other experts for each token) or that have MTP the default stays off.

## 6. Agent sessions

`lab agent agent-muse-think-rocm`, the same day before (R231) and after, one run each. All checks passed: 13 of 13 tool calls, 8 of 8 records, 3 of 3 recalls, no spill.

| | 128K before | 128K now | 475K before | 475K now |
| --- | ---: | ---: | ---: | ---: |
| Writing: short / long answer, t/s | 43 / 42 | **50 / 50** | 39 / 38 | **44 / 44** |
| A file written back, t/s | 144 | 146 | 116 | 217 |
| All written tokens, t/s | 45.6 | **54.0** | 42.4 | **49.3** |
| Question, tool call, first word of the answer, s | 3.74 | **2.83** | 3.81 | **3.00** |
| Right / drafted tokens | 1,985 / 7,791 | 6,435 / 28,075 | 1,824 / 6,399 | 6,000 / 24,239 |
| Peak of the cards, MiB | 13,057 / 13,393 | 13,177 / 13,780 | 13,980 / 14,315 | 14,100 / 14,702 |

Tool calls gain most: their form stands in the conversation already. The file written back depends on where the copy breaks, so 116 -> 217 is not a rule.
The question about an ordinary comment, which replaced the "deployment token" of R231, was answered in both sessions.

## 7. What else was looked at

Calculated afterwards on the texts of five tasks (`levers.py`, 51.8 t/s as built) and dropped:

- An index that keeps what Muse wrote in earlier conversations (7,600 tokens): 51.8 t/s.
- Passes over 5 to 8 rows as cheap per row as those over 2 to 4 (today 30-40 ms, another kernel works from the fifth row on): 51.9 t/s.
