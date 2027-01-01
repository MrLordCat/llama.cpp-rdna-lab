# R217: Looped-Qwen4, the middle layers more than once (PR #3, 2026-12-29)

## Status

| | |
| --- | --- |
| State | adopted, **off by default** (user, 2026-12-29). `.\serve.ps1 q4 -Mtp -Loop 3` or `--loop-file FILE --loop 3` turns it on |
| Best result | 3 passes write 143 t/s on two cards with MTP (plain: 227), 70 on one card (plain: 112). As exact as the plain model against a CPU reference |
| Open question | none for agent work: in two sessions (2027-01-01) it saved no tokens and took twice as long. Harder planning and bug tasks, where the authors see the gain, were not tried |
| Next step | none, it stays off |

The first pull request from outside: [PR #3](https://github.com/MrLordCat/llama.cpp-rdna-lab/pull/3) by Theo59er. It ports the llama.cpp patch of [internet-projects/looped-qwen4](https://github.com/internet-projects/looped-qwen4) (MIT). The method and the weights are by Jason Titus (MIT).

## 1. What it is

Blocks 12-27 of Qwen4-35B-A3B run 2 or 3 times. Small trained layers (94 MB, one file for both) lead from one pass to the next. The weights of the model stay as they are, each further pass has caches of its own: 72 layers with a KV or a recurrent state instead of 40.

What the authors say (status of 7 Dec 2026): 3 passes tie the plain model overall, 82.6% against 82.0%. On planning and bug fixing they use about half of the thinking tokens, on open-ended math and competition code almost nothing is saved. So this is a mode for some kinds of work, not a better model.

## 2. The review: what the PR had right and what had to change

The formulas of the loop are those of the patch, line by line. Taken as they were: the flags, the names of the tensors, the graph.

| Finding in the PR | What it did | Now |
| --- | --- | --- |
| The scheduler copies only the experts that the first user of a tensor asks for. The second pass asks for others | **wrong results without any error** as soon as expert layers lie in RAM and go through the scheduler. KLD to the reference 0.123 instead of 0.023, perplexity 7.79 instead of 7.06 (8 layers). The original patch guarded this, the port lost it | `input_again` in `ggml-backend.cpp`: weights that are read again are copied whole |
| The cards share the 72 runs, not the 40 blocks | with `-ts 1,1` most of the weights would go to the first card; two cards cannot load it | `llama_hparams::block_of`: a layer knows the block of the file that it runs. Weights, cards and NVFP4 scales go by block, caches by layer |
| The number of the MTP block shifts, so MTP was switched off | 78 t/s instead of 143 | MTP works with the loop, 75-80% of its drafts are accepted |
| A loop file alone turned on 3 passes | | only `--loop N` does |
| The Vulkan part: no import of pinned memory past the buffer limit of the device | not tested here | left out, see `DEFERRED.md` (the focus is ROCm) |

Found on the way:

- **`--cache-disk` with MTP crashed the server at the start**, with every model that has its MTP block inside: the tag of the cache files asked a draft model that does not exist. An old error, not from the PR. Fixed.
- That tag did not hold `--override-kv` either. Runs with 2 and 3 passes would have read each other's states. Such keys are part of the tag now: a run with 2 passes ignores the 5 files of one with 3, a second run with 3 reads them back and writes the same five texts.
- The original patch divides by zero without a loop file when the model has an MTP block. The PR does not.

Tried and dropped: all passes on one card, to save the way between the cards. 77.9 against 77.6 t/s.

## 3. Speed

Qwen4 Q4_K_M, ROCm, 128K of context, f8 KV, no ngram drafts, temperature 0, one run. Writing over five short answers (about 300 tokens), prompt of 7,936 tokens.

| | Writing, t/s | Prompt, t/s | Peak of VRAM, MiB |
| --- | ---: | ---: | ---: |
| two cards, plain | 136 | 7408 | 12,537 / 12,326 |
| two cards, 3 passes | 78 | 3226 | 13,387 / 13,074 |
| two cards, MTP | 227 | 7689 | 13,012 / 12,575 |
| two cards, MTP, 2 passes | 178 | 4309 | 13,433 / 13,027 |
| **two cards, MTP, 3 passes** | **143** | 3142 | 13,844 / 13,460 |
| one card, MTP | 112 | 5578 | 15,496 |
| **one card, MTP, 3 passes** (`serve.ps1`) | **70** | 3100 | 15,094 |

The PR measured 41 t/s on one RX 9070 with Vulkan and Q4_XS: another card and another quant, so this is no comparison.

`serve.ps1 -Loop 3` counts the further caches in its plan: 256K of context fit on two cards, at 475K the KV goes to RAM (planned, not run). One card needs all 18 attention layers of the KV in RAM.

## 4. Quality

**The computation is right.** Reference: upstream `59b716523` with the original patch, on the CPU, f16 KV, 4 chunks of 1,024 tokens of wikitext-2. KLD to it, and how often the first choice is the same:

| | Plain | 3 passes |
| --- | ---: | ---: |
| two cards, f16 KV, `-ub 64` | 0.0235, 93.4% | 0.0198, 93.5% |
| two cards, f8 KV, `-ub 512` | 0.0247, 94.2% | 0.0233, 93.6% |
| one card, experts in RAM, f8 KV | 0.0244, 93.6% | 0.0219, 94.4% |
| 8 expert layers copied by the scheduler, f16 | | 0.0235, 94.4% |

The loop is no further from its reference than the plain model from its own. Perplexity of the reference: 7.18 plain, 7.11 with 3 passes.

**What it gives.** Nine short tasks with thinking (arithmetic, three bugs, two plans, one counting task), MTP, one run: both answer all nine right.

| | Tokens | Time |
| --- | ---: | ---: |
| plain | 4,544 | 18.9 s |
| 3 passes | 4,266 | 29.1 s |

Two of the three bugs took 22-26% fewer tokens, the third 9% more. These tasks are too easy and too few to show the halving that the authors report. To pay at 143 against 227 t/s the loop has to save more than 37% of the tokens.

**Agent sessions, 2027-01-01.** `lab agent agent-q4-mtp-think-rocm --size medium` (128K, two cards, MTP, thinking, recommended sampling), two seeds, with and without the loop:

| | Reading 47K tokens | Writing: short / long answer | Tokens written | of them without the long answer | Requests with thinking | Work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain, seed 42 | 6655 t/s | 191 / 180 t/s | 18,903 | 12,095 | 9 of 29 | 109 s |
| plain, seed 43 | 6764 t/s | 191 / 183 t/s | 15,814 | 10,226 | 8 of 29 | 90 s |
| 3 passes, seed 42 | 2791 t/s | 116 / 113 t/s | 26,032 | 16,816 | 14 of 29 | 243 s |
| 3 passes, seed 43 | 2835 t/s | 118 / 112 t/s | 16,592 | 10,910 | 10 of 29 | 160 s |

Together the loop wrote 23% more tokens, not 37% fewer, and worked twice as long. It writes at 62% of the speed and reads at 42%. All four sessions made the 13 tool calls as asked and answered every recall, so the plain model left nothing to improve here. Two draws are few: between the seeds the loop differs by 57%, the plain model by 20%. But no session with the loop came near the 11,000 tokens that would pay for its speed. The session with seed 42 ran twice and wrote the same 26,032 tokens.

## 5. Next

- Done on 2027-01-01: agent sessions with and without `-Loop 3` (section 4).
- Vulkan was built, not run with a loop.

## 6. Checks

2026-12-29:

- `gate rocm` 12 of 12 (486 s), golden hashes as before: without the loop nothing changed. It ran before the two changes of the disk cache tag, which only `--cache-disk` reaches.
- `lab ext repeat`, the same request twice: Qwen4 with 3 passes 0 of 71 differ, NemoChonk with MTP 0 of 73.
- Muse Glimmer, which the gate does not cover, loads and writes 45 t/s as before.
- The CPU and Vulkan builds and the unit tests of the lab pass.

`--loop 1` with the loop file gives the same tokens and log-probabilities as no loop file (five tasks). `serve.ps1` without `-Loop` makes the same plans as before (five presets).

Loop file: `hf download netprojects/Looped-Qwen4 Qwen4-35B-A3B/looped-qwen4-loop.gguf`, put as `models/Qwen4-35B-A3B/loop/looped-qwen4-loop.gguf`.

Harness (git-ignored): `build_logs/r217-loop/` (`loopq.py` the tasks, `kld.py` the KLD, `think.py` the first table of "What it gives"). The sessions: `serve.ps1 q4 -Mtp -Loop 3 -Ctx 131072 -Json` into a file, then `lab agent agent-q4-mtp-think-rocm --size medium --plan-file FILE --config seed=43`.
