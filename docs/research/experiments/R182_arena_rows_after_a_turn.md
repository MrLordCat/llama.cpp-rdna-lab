# R182: the first words after a turn (ROCm, 2026-12-23)

## Status

| | |
| --- | --- |
| State | done, 2026-12-23; no switch |
| Best result | NemoChonk, turns after the schedulers were reserved again: first word 3.46 -> 3.02 s, first 8 tokens 18.9 -> 22.0 t/s |
| Limit | an ordinary agent session is in that state only for a short time: one of its 28 requests got faster (see "In an agent session") |
| Next step | none here; what is left of the slow start are real cache misses (see "Not worth it") |

Related: [R177](R177_nemochonk_rocm.md) 4f, [R179](R179_expert_selection.md), [R180](R180_one_card_expert_arena.md).
Harness (git-ignored): `build_logs/nemochonk/first.py` (speed by position in the answer), `cachesim3.py` (cache policies on a
routing trace).

## Problem

NemoChonk wrote the first tokens after a turn at 18 t/s and reached 42 t/s only after about 130 tokens. Misses per layer and
token on ROCm0 went from 4.0 in the first 8 tokens to 0.6 after 128.

## Cause

A model of the cache, fed with the recorded routing, gave 2.2 misses where the server had 4.0: the server had fewer rows than it
should. The arena log showed why.

1. A prompt after a request of another kind reserves the schedulers again: requests whose sampling needs only the best
   logits use other graphs than those that need all of them (reasoning budget, grammar; R176). In `first.py` that is the first prompt after
   the start. The decode scheduler was active, so the prompt scheduler waited in `sched_tg`, and `sched_reserve` freed it only after the new one was reserved: two prompt buffers at once.
2. In the arena the old one held the top, so the new one went below the prefetch ring, for good. The 2.6 GiB hole at the
   top was used by a few hundred MiB of scratch.
3. The caches own the rows below the lowest lent byte. Next to a prompt they kept 36 rows instead of about 110 on ROCm0 and 14
   instead of about 57 on ROCm1.

Few rows next to a prompt cost twice: the prompt finds fewer experts in the caches (R179) and the answer starts with fewer.

## Change

- `llama_context::sched_reserve` brings the prompt scheduler back before it is replaced, so its buffer is freed first. This also
  holds without an arena: there is no moment with two prompt buffers any more.
- A new prompt buffer in the arena releases the prefetch ring first; the next prompt makes a new ring below it.

## Results

`first.py`, 8 turns of 347-2906 new tokens with different tasks, 256 tokens written, mean over the turns:

| | First word, s | Tokens 1-8 | 8-16 | 16-32 | 32-64 | 64-128 | 128-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk before | 3.46 | 18.9 | 23.7 | 28.1 | 33.4 | 39.6 | 39.8 |
| NemoChonk after | **3.02** | **22.0** | **28.5** | **32.6** | **37.1** | **41.2** | 40.6 |
| Qwen4 Q6, one card, before | 2.83 | 32.9 | 44.8 | 45.1 | 42.5 | 44.6 | 46.6 |
| Qwen4 Q6, one card, after | 2.60-2.72 | 34.4 | 45.0 | 45.5 | 42.8 | 44.8 | 46.9 |

Speeds in t/s, one run per arm. Qwen4 gains little: its prompt buffer is 0.8 GiB, so the hole was small (61 instead of 67 rows).
The first long prompt is as fast as before.

### In an agent session

`lab agent agent-nemochonk-rocm`, the same session before (R179) and after, turns with the same number of new tokens:

| Turn | 128K before | 128K after | 256K before | 256K after |
| --- | ---: | ---: | ---: | ---: |
| 2052 new | 3.65 s | 3.65 s | 4.26 s | 4.00 s |
| 923 new | 2.82 s | 2.80 s | 3.04 s | 3.02 s |
| 701 new | 2.79 s | 2.78 s | 2.97 s | 3.01 s |
| subagent, 2396 new | 4.36 s | **3.69 s** | 4.42 s | **3.76 s** |

The main chat never made the hole. The title request before the subagent did, and the next request of the main chat reserved
once more and closed it by chance, because the old buffer was the low one then. So only the subagent request gained. The
change matters for clients that stay with plain requests after such a switch. The peak of shared memory fell by about 190 MiB in
both sessions (654 -> 462, 629 -> 437); the double buffer is the likely reason, not checked.

## Not worth it

- **Warming by the last tokens of the prompt** instead of the counts of the whole ubatch: implemented, no measurable gain on
  either model (first 64 tokens 1.95 against 1.95 s), removed. R177 had found the same. The model of the cache agrees once it
  gets the end of a prompt right: the server runs the last 4 tokens as a batch of their own.
- **Keeping the experts of the last answer:** better only if every answer is of the same kind, worse on mixed tasks.
- **Filling the empty rows before the answer:** about 2.5 GiB over PCIe per card (0.35 s on ROCm0) to save an estimated 0.1 s.

## Checks

- All 9 answers of the NemoChonk run and all 9 of the Qwen4 run are identical to the ones before the change.
- Gate rocm 12/12 (`20261223T184711Z`). It has no arena; the arena is covered by the runs above.
- The CPU and Vulkan builds compile; neither was run.
