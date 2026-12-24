# R185: missing experts computed on the CPU (NemoChonk, ROCm, 2026-12-24)

## Status

| | |
| --- | --- |
| State | done, 2026-12-24, on by default for NemoChonk on ROCm (`GGML_CUDA_EXPERT_CPU=0` turns it off) |
| Best result | agent sessions write 60 / 62 t/s at 128K (49 / 52 before) and 57 / 58 at 256K (45 / 48), short / long answers |
| MTP | five short tasks 75.8 t/s against 67.8 without it; agent session at 128K 67 / 70 t/s, a file written back 83 against 61 |
| Texts | the same bits whether an expert is computed on the card or on the CPU |
| Open | about one server start in ten gives slightly other numbers until it is restarted, probably RAM, see section 5 |

Related: [R184](R184_nemochonk_mtp.md) ("Next", item 1), [R177](R177_nemochonk_rocm.md), [R182](R182_arena_rows_after_a_turn.md).
Harness (git-ignored, `build_logs/nemochonk/`): `mtpacc.py`, `lpcheck.py` (exact logprobs against a reference), `kld.py`,
`parktest.py`, `cpuexp/lmoe_test.cpp` (card against CPU, bit for bit), `cpuexp/ppl.py`.

## 1. The idea

An expert that is not in VRAM is 3.2 MB. It takes 0.26 ms over the x8 link and 0.52 ms over the x4 link, only to turn 3 KB of
input into 3 KB of output. The CPU has the weights in RAM already, and computes one expert for one token in about 0.1 ms with 6
threads. So the inputs travel instead of the weights, and the expert goes to its cache slot in the background for the next token.

## 2. The same bits on both sides

The text must not depend on what the cache holds, so both sides follow one rule book (`latent-moe.h`):

- no fast math, every fused multiply-add written out, reciprocal and tanh from own polynomials;
- activations quantized to 8 bits per 32 values, sums in 32 partial sums that are added up in a fixed order.

`lmoe_test`: 5,099,520 outputs on the card and on the CPU (AVX2), none differs. A CPU without AVX2 and FMA keeps the old way.

## 3. One layer in four launches

The 27 graph nodes from the up projection to the weighted sum were about 18 kernel launches. Now they are four:

1. **begin** quantizes the input, steps the expert cache and posts the missing experts to a mailbox in pinned memory;
2. **up** and 3. **down** compute the experts that are in VRAM;
4. **sum** waits for the CPU's flag, if something was missing, and adds everything up.

A missing expert gets its slot at once, together with a ticket number. A second table says which ticket has really arrived.
Only when both agree does the card use the slot; until then the CPU computes the expert again.

## 4. What HIP on Windows does behind the scenes

- **Commands of a stream are ordered only if they touch the same allocation.** A copy of the small table overtook the copy of the
  weights, and the card used a slot that was not filled. The table now goes out after the event of the weights is over.
- **A card has four hardware queues, and streams are dealt to them in turn.** Every fourth stream shares the queue of the
  graphs, and a copy on it stops the running graph for milliseconds. The loader now tests its stream at the start
  and takes another one if it shares a queue (`ggml_cuda_stream_apart`). A pass of 3 tokens went from 23.1 to 20.5 ms on code and from 30.5
  to 22.5 ms on prose.
- Copies below 4 KiB take a detour of about 0.12 ms.
- **A new stream moves the others.** With the loader's stream the prompt's prefetch landed on the queue of the graphs: the L3 lane
  read 2103 instead of 2472 t/s. A 28K prompt and the agent session did not show it. The prefetch streams now look for a
  queue of their own too: 2486 t/s.

## 5. Checks

| Check | Result |
| --- | --- |
| Five tasks at 32K without MTP, 9 passes over them | 45 of 45 texts equal the reference computed on the card |
| The same with exact logprobs, 5 passes | 25 of 25 equal |
| The same with MTP | 5 of 5 texts and all drafts equal |
| Side requests (`parktest.py`) | 4 of 4 turns with exact logprobs |
| `GGML_CUDA_EXPERT_CACHE_CHECK=40` | 620 thousand cached experts, 0 wrong |
| KLD against upstream, c512, 2 chunks, ubatch 1 / 4 | 0.00148 / 0.00147, the same on the CPU and on the card; the old kernels 0.00126 / 0.00129 |
| Two agent sessions at 128K | every request equal |
| Passes back to back, with random delays in the CPU threads, 15,360 tokens | 4.3 million expert results, all equal to a run without delays |
| `GGML_ALLOC_BY_SIZE=2` (another tensor layout) | the outputs of all 1,876 fused nodes of a short request equal, first 12 logprobs equal |
| `lab gate rocm`, both layouts | pass; it ran before the last change of the prefetch streams, after it `--only zero-draft` with Qwen4: pass |

The KLD of the new kernels is 0.0002 higher than that of the old ones, on 510 tokens. That is about the error of one
measurement (0.00014).

**Some starts are slightly wrong, and the cause is not proven.** In 4 of about 40 starts the numbers differed from the reference: a text of the task
"review" twice, a KLD run with 0.0037 instead of 0.00148, and once every logprob from the first token on. The
last of these processes was asked three times and gave the same wrong numbers each time; the next start with the same settings gives the reference again.
That speaks against a race while tokens are computed. It looks like a weight damaged while the model is loaded: each start copies about 27 GB through RAM, 4 errors in
1.1 TB, and R183 counted 3 flipped bits in 0.64 TB of copies from the cards ([lessons](../../LESSONS.md)). Since [R186](R186_weights_check.md)
the weights are compared with checksums after loading and repaired; whether these starts end with that has to be seen.

## 6. Speed

Five short tasks at 32K, t/s:

| | experts over PCIe (R184) | new kernels, experts over PCIe | experts on the CPU |
| --- | ---: | ---: | ---: |
| without MTP | 55.0 | 56.2 | 67.8 |
| with MTP | 59.4 | 58.4 | 75.8 |

`lab agent`, one run each (128K without MTP: two runs, the same to 0.1 t/s):

| | 128K | 128K MTP | 256K |
| --- | ---: | ---: | ---: |
| First prompt, t/s | 2492 | 2462 | 2418 |
| Next answer starts, median / worst | 2.34 / 8.91 s | 2.39 / 9.08 s | 2.65 / 11.93 s |
| Writing, short / long answers, t/s | 59.9 / 61.9 | 67.5 / 70.1 | 56.8 / 58.3 |
| A file written back, t/s | 60.6 | 82.7 | 56.8 |
| Work after the first prompt | 237 s | 223 s | 260 s |
| Before (R184): writing | 48.7 / 52.2 | 48.5 / 53.5 | 45.2 / 48.4 |
| Before (R184): work | 290 s | 291 s | 311 s |

The README lane (`lab lane readme-nemochonk --levels 1,3`): 556 / 52.8 and 2486 / 56.1 t/s, without the new code 554 / 42.6
and 2472 / 44.4.

In the MTP session one of three recalls failed. The fact stands as a note inside a tool result, and in an earlier answer of this session the
model had called something in a tool result an injected instruction. The same session with all experts on the card recalled it. The two sessions
differ from the first long answer on; why is open, since the short tests with MTP are equal. Possible causes are the prompt
pieces that take another path when the CPU is off, and a damaged start as in section 5.

## Next

1. Why MTP gains 12% here and 80% with Qwen3.8. Known so far: a pass of 2 tokens costs 17.2 ms and one of 3 tokens
   20.5, against 14.0 for one (code), and the costs in `LLAMA_MTP_DRAFT_COST` are still those from before this change.
2. The same way for Qwen4 with experts in RAM (one-card plans). Its experts have another shape and activation.
3. One compute buffer for all graph slots, up to 0.6 GB more expert cache with MTP (R184).
