# R200: no idle device between the graphs of a token (ROCm on Windows, 2026-12-27)

## Status

| | |
| --- | --- |
| State | done, default on (every ROCm model) |
| Best result | Qwen4 Q4 with MTP on two cards: 170 -> **185** t/s, one card 126 -> **134**. Without MTP +3.6%, Qwen3.8 with MTP +4%, NemoChonk with MTP +4% |
| Quality | the same texts and the same drafts, character by character, on seven lanes |
| **Correction** | this commit had three bugs that its tests did not see: wrong answers after prompts from the prompt cache, and two crashes. Fixed in [R202](R202_halves_and_three_bugs.md#3-three-bugs-of-r200) |
| Next step | the output matrix on both cards: done in [R201](R201_output_halves.md); then the first draft step and the target graph launched ahead as well |

Switches: `GGML_HIP_SUBMIT_EVENT=0`, `GGML_HIP_GRAPH_REPLAY=0`, `GGML_CUDA_MEMORY_SYNC=0`, `GGML_CUDA_SHARE_STREAM=0`, `GGML_CUDA_GATE=0`, `GGML_CUDA_COPY_KERNEL=0`, see
[ENV_VARS](../ENV_VARS.md). Harness (git-ignored): `build_logs/r200-gaps/` (`tl.ps1` + `gaps.py` timeline of one text, `ab.ps1` old against new path, one small test per question).
Before this: [R199](R199_decode_kernels.md).

## 1. Where the time went

After R199 a round with two drafts took 13.4 ms, and in about 1.4 ms of it no card worked. A round is a chain of five graphs: the target on the first and on the second card, the
catch-up of the draft head, and two draft steps. Between two of them the card stood still for 0.29-0.45 ms.

| Idle time before | Before | Now |
| --- | ---: | ---: |
| the catch-up graph | 0.38 ms | **0.02** |
| the first draft step | 0.29 ms | 0.15 |
| the second draft step | 0.33 ms | **0.04** |
| the target graph | 0.45 ms | 0.30 |

## 2. What was wrong

Small tests and the source of the HIP runtime gave five reasons.

1. **`hipStreamQuery` stops the runtime.** HIP on Windows collects launches; we used a query to send them off. The query puts a marker into the queue, and the worker thread of HIP waits
   for that marker. Only after the card has ended all earlier work does the thread encode the next launches (1.2 us each). Cost: 0.15-0.25 ms of idle card per graph. The record of an
   event (`hipEventRecord`, no timing) sends the work off too, and nobody waits.
2. **`hipGraphLaunch` is encoded late as well**, after the work before it has ended. The same kernels launched one by one are encoded at once, behind running work.
3. **A long last kernel delays the next submission.** Behind a kernel of more than ~20 us the card needs 70-90 us to go on, behind a short one 0-10 us. HIP cuts a long chain after 129 kernels,
   wherever that is.
4. **The host learned late that a graph had ended**: `hipStreamSynchronize` returns 25-180 us after the last kernel, and an "async" copy into pageable memory blocks until the copy is done.
5. The target and the draft head had a queue each on the same card. Handing work from one to the other needs events, about 0.1 ms each.

## 3. What was built

| Part | What it does |
| --- | --- |
| `ggml_cuda_submit` | sends launches off with the record of an event instead of a query, everywhere in the decode path |
| Replay of captured graphs | a graph that is a plain chain of kernels is launched kernel by kernel with the arguments from its nodes. First submission after 40 kernels, so that an idle card starts early, then every 100, each behind an empty kernel |
| Results through coherent memory (`runtime_host_io.inc`) | a kernel writes small results into pinned memory and sets a mark; the host sees the end within about 1 us. HIP is asked only before work outside the queue |
| One queue for target and draft head | graphs and copies stand in order, no events |
| **The gate** | the second draft step is launched while the first still runs, behind a kernel that waits for a word from the host. The host samples the token, writes its embedding into the input and sets the word: the card goes on 4 us later |
| Copies inside a graph by kernels | two tiny copies per attention layer were DMA commands and broke the chain. The short top-k now writes only its first k indices |

The gate opens only for a step that will probably come: always on two cards, on one card when more than 85% of the last steps were wanted. A step that nobody wanted costs nothing but its own time, its cells
are taken back. When the next step needs a new graph (the visible window grew), the launch is refused and the step runs as usual.

## 4. Results

One run each, stock cards, 98K context, 384 tokens, temperature 0, old and new path of the same binary (the first row against the binary before). Harmonic means:

| Lane | Texts | Old | New | |
| --- | --- | ---: | ---: | ---: |
| Qwen4 Q4, 2 cards, MTP | 4 without copies | 169.7 | **185.1** | +9.1% |
| Qwen4 Q4, 2 cards | 4 without copies | 123.8 | **128.3** | +3.6% |
| Qwen4 Q4, 1 card x8, MTP | 6 | 126.1 | **134.0** | +6.3% |
| Qwen4 Q4, 1 card x8 | 6 | 101.6 | **105.2** | +3.6% |
| Qwen3.8 Q4_K_M, 2 cards, MTP | 3 | 98.1 | **102.3** | +4.3% |
| Qwen3.8 Q4_K_M, 2 cards | 2 | 61.4 | 62.3 | +1.4% |
| NemoChonk Q4_K_XL, 2 cards, MTP | 3 | 78.5 | **81.6** | +4.0% |
| Muse Q6_K_XL, 2 cards | 2 | 44.7 | 45.1 | +0.9% |

A round of Qwen4 on the text "code": 13.4 -> **12.3 ms**; a token without MTP 8.07 -> 7.89 ms. Prompts are as fast as before.

## 5. Correctness

- All texts of all lanes above are equal between the old and the new path, and so are the numbers of drafts and of accepted drafts.
- `lab gate rocm`: 12 of 12 (`20261227T104646Z`), golden texts unchanged.
- `zero-draft` with `GGML_ALLOC_BY_SIZE=2`: Qwen4 equal; Qwen3.8 not, with the same digits when all switches are off. Known since [R191](R191_two_cards_one_layer.md) section 5: that layout keeps
  three kernels apart that round differently.
- **One mistake was found by comparing texts.** A refused step had already cleared the counters of the results of the step before it. The draft then came from ten equal probabilities, which is legal
  and only slower, but it changed how many rows the target checked at once, and so the last digits of its text.

## 6. What did not help

- **Waiting in a second queue of the same card**: a spinning kernel slows the kernels beside it (+0.4 ms on the target).
- More submissions at the start of a graph (after 8, 24 and 56 kernels): the card starts 40 us earlier and loses the same at the borders.
- Leaving more launches unsent and sending them later: they then wait for the end of the graph before them.
- The events of the timeline trace cost up to 0.1 ms per graph themselves. `GGML_TRACE_CUDA_TIMELINE=2` uses only stamp kernels.

## 7. What is left of a round

| | |
| --- | --- |
| Before the first draft step and before the target | 0.45 ms: the host samples and launches. Both can stand behind a gate too. A target graph that ran for nothing would spoil the recurrent state, so it may only be launched when it surely comes |
| The output matrix, read three times | 2.6 ms on one card. Half of it on each card: about -1 to -1.3 ms |