# R238: the time of a short request outside the graphs (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | paused 2026-12-30 by the user; section 2 is done and on by default |
| Best result | NemoChonk with MTP behind 20K tokens reads 30 new tokens in **159 ms instead of 211**, 250 in 379 instead of 430. Behind 100K about 48 ms per turn went, before the last change of section 2 |
| Open question | what else is in the 50 ms between the request and the first graph, and after the last token |
| Next step | "Next", item 1 |

Harness: `build_logs/r238-short-requests/` (git-ignored): `short.py` (a chat that gets N new tokens per turn), `same.py` (compares the logprobs of two runs), `marks.py on|off` (temporary time marks in the server), `run.ps1`.
Related: [R195](R195_nemochonk_short_prompts.md) §7, [R178](R178_agent_sessions.md) (checkpoints), [D169](D169_ngram_v2.md), [R225](R225_shared_draws.md).

## 1. Where the time went

`serve.ps1 nemochonk -Mtp -Ctx 131072`, a turn with 250 new tokens, ms:

| | behind 20K | behind 100K |
| --- | ---: | ---: |
| The checkpoint is read back | 6.6 | 7.0 |
| **The same checkpoint is saved again** | 12.5 | 13.1 |
| Graph of the prompt, main model | 302 | 405 |
| Rest of the second card, **new prompt scheduler for the draft head** | 36.5 | 41.4 |
| **The sampler gets the whole text** | 2.2 | 10.5 |
| **Checkpoint four tokens before the end, in new memory** | 16.5 | 17.2 |
| The last four tokens, both models | 28.8 | 30.0 |
| **The index of the n-gram drafts is built anew** | 2.1 | 10.3 |
| First token | 7.6 | 7.2 |

The rows of the sampler and of the index grow with the context.

## 2. What changed

1. **A checkpoint that is there is not saved again.** A request that starts from a checkpoint made a copy of the state it had just read.
2. **The slot keeps the memory of one dropped checkpoint.** 54 MiB of new memory cost 13-17 ms, mostly page faults. When nothing was dropped, the memory is made after the answer is out. Price: the RAM of one checkpoint per slot.
3. **The sampler takes the prompt in one go** (`common_sampler_accept_prompt`). Token by token the clock was read four times for each. No token is left out: the draws of R225 count them. 10.5 -> 0.2 ms.
4. **The n-gram index takes back what is different** instead of starting anew. A chat loses the reasoning of the last answer in every turn, so the end of the text never matched.
5. **The draft head of NemoChonk keeps its prompt scheduler.** Price: 62 MiB on the second card while it writes. A prompt needs them anyway, so the peak stays. Other models as before; `LLAMA_TG_DROP_PP_SCHED` still sets it for all.

1 to 4 work for every model.

## 3. Results

`short.py`, 20K tokens of context, 4 rounds, median, ms to read the new tokens:

| New tokens | before | after | |
| ---: | ---: | ---: | ---: |
| 30 | 211 | **159** | -24% |
| 60 | 240 | **197** | -18% |
| 120 | 346 | **301** | -13% |
| 250 | 430 | **379** | -12% |
| 500 | 628 | **573** | -9% |
| 1000 | 888 | **862** | -3% |

Behind 100K, changes 1 to 4 only, 2 rounds: 120 tokens 367-373 -> 319, 250 tokens 512 -> 469. The time outside reading and writing (template, response) is as before, about 50 ms with large scatter.

## 4. Checks

- The logprobs of all turns are the same as before: 0 of 30 turns differ behind 20K, 0 of 6 behind 100K.
- The index after taking back against one built anew, every entry: the same in all 7 requests of NemoChonk and in all 7 of Muse Glimmer (with short drafts, R236).
- `lab ext repeat`: 0 of 73 answers differ with NemoChonk and MTP (`20261230T204440Z`), 0 of 73 with Qwen4 Q4 and MTP (`20261230T204713Z`). NemoChonk goes 232 MiB over the VRAM budget as before (231-234 in the four runs of the day before this change).
- `lab gate rocm`: 12 of 12 (`20261230T204831Z`), on Qwen3.8 and Qwen4. The CPU profile builds.
- Not run: an agent session, and speed on other models. Changes 1 to 4 should help them as well, by less where the checkpoints are smaller.

## Next

1. The 50 ms outside reading and writing. `marks.py on` has the marks; the thread of the request and the main one have to be put on one clock (the first column).
2. The checkpoint is read back through a copy in pinned memory, 7 ms for 54 MiB.
3. The first draft of an answer takes 26-28 ms, a later one 16-20.
4. The last four tokens are a pass of their own for the checkpoint, about 30 ms.

The user asked for two more things of NemoChonk (2026-12-30), not started:

- **The early transfer of experts** ([R203](R203_halves_without_a_copy.md) §5), 9% at 8192 tokens and 14% at 6000. Two conditions with `ggml_cuda_lmoe_used` in `runtime_graph.inc` keep it off (`ggml_cuda_expert_select_waits` and
  `ggml_cuda_prefetch_graph_begin`). First a switch for them, then `build_logs/r203-halves/pf.py` with the bug of R203 put back, to see the error of R196 at all. It takes a run of more than 10 minutes, so ask first.
- **One pool for the experts of a card** ([R237](R237_nemochonk_far_into_the_context.md) §4), 2-3% at most, large.
