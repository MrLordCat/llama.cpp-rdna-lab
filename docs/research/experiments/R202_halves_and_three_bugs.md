# R202: both cards compute the logits of every two-card model, and three bugs of R200 (2026-12-27)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | Qwen3.8 with MTP 96 -> **108** t/s (+11.5%), NemoChonk with MTP 81 -> **88** (+7.9%), without MTP 71 -> **75** (+5.8%), Muse +0.6% |
| Quality | the same texts and drafts, character by character |
| Cost | Qwen3.8 and Muse nothing, NemoChonk 408 MiB of its expert cache on the first card |
| **Bugs fixed** | three of [R200](R200_no_idle_device.md): wrong answers after prompts from the prompt cache, and two crashes. **Commits `e3784071b` and `c184a1c07` have them** |
| New check | `lab ext repeat <lane>`: does an answer depend on what the server did before? |

Switch: `LLAMA_OUTPUT_HALVES=0`, see [ENV_VARS](../ENV_VARS.md). Harness (git-ignored): `build_logs/r198-decode/dec.py` (six texts), `build_logs/r200-gaps/` (`func.py`, `prep.py`, `park.py`, `idle.py`).
Before this: [R201](R201_output_halves.md).

## 1. The halves for the other models

[R201](R201_output_halves.md) lets each card compute half of the logits of Qwen4. The other two-card models have larger output matrices, and with MTP they read them just as often.

| Model | Output matrix | One read | Where the first card gets its half from |
| --- | ---: | ---: | --- |
| Qwen3.8 Q4_K_M | 995 MiB | 1.69 ms | it holds one already: with `LLAMA_TP=1` ([R192](R192_qwen38_both_cards.md)) each card has half of every matrix |
| Muse Q6_K_XL | 1052 MiB | 1.78 ms | the same |
| NemoChonk Q4_K_XL | 816 MiB | 1.38 ms | a copy of 408 MiB; the expert cache of that card shrinks by as much |

Under `LLAMA_TP=1` the target computed in halves before, but sent its half of the logits to the other card. Now each card picks its own candidates, and the draft head uses both halves too.

`serve.ps1` turns the halves on for NemoChonk when at least 6000 MiB of expert cache remain on the first card. That holds for all its plans on idle cards: 7550 MiB at 128K, 7450 with MTP, 7300 at 256K, 6750 at 512K.

## 2. Speed

One run each, stock cards, 256 tokens, temperature 0, halves off and on in the same binary, in t/s:

| Text | Qwen3.8, MTP | | NemoChonk, MTP, 128K | |
| --- | ---: | ---: | ---: | ---: |
| | off | on | off | on |
| story | 79.3 | **88.8** | 74.3 | **79.6** |
| code | 105.3 | **117.0** | 83.6 | **90.3** |
| russian | 91.8 | **102.4** | 77.0 | **83.2** |
| math | 117.8 | **130.9** | 90.6 | **98.1** |
| edit | 520.7 | **540.5** | 84.5 | **91.4** |
| summary | 96.7 | **106.4** | 80.4 | **86.3** |

Without MTP: Qwen3.8 61.6 -> 62.1, NemoChonk at 256K 71.1 -> 75.2, Muse 45.1 -> 45.3. The fixes of section 3 cost nothing: Qwen3.8, NemoChonk and Qwen4 measured again after them within 1.5%.

`lab lane … --levels 3` (64K prompt, 256 tokens, one run), reading / writing:

| Lane | Last table | now |
| --- | ---: | ---: |
| Qwen3.8 Q4_K_M | 2096 / 57 | 2100 / **58** |
| Qwen3.8 Q4_K_M, MTP | 2070 / 86 | 2071 / **92** |
| NemoChonk | 2468 / 63 | 2472 / **68** |
| NemoChonk, MTP | 2451 / 64 | 2457 / **71** |
| Muse | 1766 / 42 | **1913** / 43 |

NemoChonk ran L1 before L3, as in the runs before. With L3 alone it reads about 4% slower, with or without halves, since the first long prompt after a start takes experts from the model file.

## 3. Three bugs of R200

R200 passed its tests: seven lanes with equal texts, the gate, 17 kinds of requests. All of that ran with the prompt cache off (`--cache-ram 0`), mostly with long answers and one kind of request at
a time. `serve.ps1` runs with the cache on.

### 3.1 Wrong answers after a prompt from the prompt cache

- **What happened.** `ggml_backend_tensor_get_async` got a faster way for up to 32 KB: a kernel writes the bytes into pinned memory, and the next `synchronize` of the backend copies them to their place.
  The copies of a sequence state do not call `synchronize`; they wait for an event. The small tensors of a state were saved with whatever stood in the buffer.
- **Who was hit.** Every ROCm model, whenever a short conversation was parked in the prompt cache or a checkpoint and came back.
- **How bad.** With the old way put back: Qwen3.8 with MTP answered 7 of 11 parked prompts with other probabilities (up to 0.8 in the logarithm), Qwen4 with MTP gave NaN, NemoChonk changed its answers
  to prompts of 15-115 tokens by up to 0.7.
- **Fix.** `get_tensor_async` is a plain copy again. The fast way has a name of its own, `ggml_backend_get_result_async`, and only the results of a decode use it.

### 3.2 Crash: "invalid argument" in the replay of a graph

A captured graph can hold a kernel of rocBLAS. Its arguments lie in one buffer (`extra`) instead of a list, and its grid counts threads instead of blocks. The replay launched it as one of ours. Qwen4 with
MTP stopped at a prompt of 502 tokens. Such graphs now go through `hipGraphLaunch`.

### 3.3 Crash: "device 1 waited more than 1 s for experts computed on the CPU"

With a gate, `synchronize` returns when the work before the gate has ended, and it also told the expert threads that the card is idle. They went to sleep, while the draft step behind the gate still had to
ask them for experts. NemoChonk with MTP stopped when the host took long between two steps, as with a grammar. The card now counts as idle only when all launched work has ended.

The other half of the same matter: a draft step that nobody waited for at the end of an answer left the threads awake, and an **idle server kept one core busy**. They now nap one second after the last launch:
0.14 cores with NemoChonk over 5 s, 0.00 with Qwen4.

## 4. `lab ext repeat`

`python -I scripts/lab/lab.py ext repeat <lane>`, 1.5 to 3 minutes per lane, prompt cache on. Exit code 1 when a token or a digit of a probability differs.

| Part | What it asks twice |
| --- | --- |
| short prompts | seven lengths, six times each, between random prompts |
| parked prompts | a conversation that goes on from its slot, and again from the prompt cache |
| kinds of requests | schema, grammar, tool call, probabilities, four samplers, one after another, with a pause of 1.5 s |

| Lane | Short | Parked | Kinds |
| --- | ---: | ---: | ---: |
| Qwen4 Q4, 2 cards | 0 of 35 | 0 of 13 | 0 of 8 |
| Qwen4 Q4, 2 cards, MTP | 0 of 35 | 0 of 7 | 0 of 8 |
| Qwen4 Q4, 1 card x8, MTP | 0 of 35 | 0 of 6 | 0 of 8 |
| Qwen3.8, MTP | 0 of 35 | 0 of 8 | 0 of 8 |
| NemoChonk, MTP | 0 of 35 | 0 of 13 | 0 of 8 |
| Muse | 0 of 35 | 0 of 13 | 0 of 8 |

A parked prompt is left out when the server had to read it again: nothing came from the cache then.

**The first two parts run without drafts.** With them one parked prompt of NemoChonk (1822 tokens) differed. The draft head had seen another part of the prompt, since the rest came from the
cache: its first draft had a probability of 0.523 instead of 0.534. So it proposed another number of tokens, the target checked batches of another width, and those round differently in the last digits. Without
drafts 0 of 28 differ, and 0 of 40 when the whole prompt is read twice.

## 5. Other checks

- `lab gate rocm`: 12 of 12 (`20261227T145821Z`). All other checks of the repository pass, with the CPU and Vulkan builds.
- 17 kinds of requests with halves on and off: equal for Qwen3.8 with MTP and for NemoChonk; three rounds in a row on NemoChonk: 0 of 51 differ.
- Texts and drafts of Qwen4, Qwen3.8 and NemoChonk are equal before and after the fixes.
- The agent sessions of the README were measured before R200, so the first bug did not touch them.

## 6. Open

- The first draft step and the target graph behind a gate: up to -0.3 ms per round.
- Halves without a copy: the second card keeps only its half, which frees 408 MiB there with NemoChonk and 260 with Qwen4 Q4. The first card is full with Qwen4 at 475K and with Q6, so a layer would have to
  move to the second one. All open work in order: [DEFERRED.md](../../../DEFERRED.md#next-on-rocm-2026-12-27).
- A shorter first ngram draft for Qwen3.8: in L3 341 of 517 proposed tokens did not fit.
- Muse answers a chat request with a GBNF grammar with HTTP 500: the grammar also binds its reasoning block, and the server cannot parse the result. Not a matter of the cards.
