# R228: the check beside the next draft (Qwen3.8, one card, 2026-12-30)

## Status

| | |
| --- | --- |
| State | closed (2026-12-30), on by default wherever drafts on groups run |
| Best result | thinking, answers of 1,024 tokens behind 250K: **21.9 instead of 19.9 t/s** (+10%); behind 62K, 384 tokens: 31.1 instead of 29.4 (+6%). 18 MiB of VRAM |
| Open question | behind 250K one token in 46 was wrong beside and one in 55 in turns, two standard deviations. §5 found no cause and no fault |
| Next step | none here; the rest of the ideas is in `DEFERRED.md` |

Before: [R216](R216_drafts_by_groups_in_the_server.md) (drafts on groups), [R220](R220_kv_in_pieces.md) (the KV in pieces), [R224](R224_draft_passes.md), [R227](R227_errors_of_drafts_on_groups.md) (which had calculated +6% and no room at 262K).
All with thinking, temperature 1.0, top-p 0.95, top-k 20 unless said otherwise, Qwen3.8 IQ4_XS, ROCm, one card, the plans of `serve.ps1`.
Harness (git-ignored): `build_logs/r228-beside/`. `rounds.py` and `account.py` read the server log, `hazard.py` counts errors by depth, `sim.py` / `choose.py` / `fair.py` calculate, `abuse.py` tests.

## 1. The idea

Drafts on groups work on VRAM and leave the link idle; the check waits for the link and leaves most of the card idle. They took turns. Now the model writes the next draft while the last one is checked. If the check finds a wrong token, that
work is lost, else the next draft is there already.

Two things had stopped it: a second set of buffers did not fit at 262K (170 MiB left), and the calculated gain was small.

## 2. How it works

- **A second `llama_context` of the same model** (`llama_beside_*` in `src/llama-ext.h`). It uses the same KV cells and the same groups and has a recurrent state and a HIP queue of its own. The MTP block works for it meanwhile.
- **No new VRAM.** Its state (about 150 MiB) and the ring through which a check gets the KV (5 pieces of 16 MiB) lie in the compute buffer for prompts, which nobody uses while an answer is written. A prompt takes it back first. At 262K the server takes 15,257
  instead of 15,239 MiB.
- **The last token of a draft is a guess.** It is not checked with the others: the second context starts with it, so no KV cell is written by both queues. The check brings the token of that place anyway, and it has to be the same.
- **A chain.** Right drafts follow each other. The first wrong token ends the chain; the target then writes a first draft of 12 tokens itself and the second context takes over again (15 ms more than the next link of a chain).
- **The end of the check is seen without waiting**: the mark in coherent memory of R200. `hipStreamQuery`, tried first, said "not ready" in 81 of 82 rounds although the work had ended; every wrong draft then cost up to five passes for nothing. 28.3 -> 30.6 t/s with the same text.
- **Timing never changes the text.** How many tokens the next draft gets is fixed before the check starts; passes that were not done meanwhile are made afterwards. The run with the wrong query and the one with the mark wrote the same tokens.

`LLAMA_SPEC_BESIDE=0` turns it off. One host thread drives both queues.

## 3. What the two cost each other

| | alone | at the same time |
| --- | ---: | ---: |
| a pass on groups | 44-46 ms | 51-53 ms |
| a check behind 62K | 152 ms | about 185 ms |
| a check behind 250K | 522 ms | about 580 ms |

R227 had measured the pass next to a plain copy over the link (56 ms) and expected more loss.

## 4. How long the next draft should be

The first rule was "as long as the check takes, at 26 ms per token". It fits hard text and is wrong for easy text: where every pass brings 4 tokens, a draft of 11 tokens was ready after 3 passes and waited for its check, and a file edit fell from 67 to 62 t/s.
The rule now takes the share of wrong tokens and the tokens per pass of the last drafts, both of which follow from the text alone, and picks the length with the shortest expected chain. Against the best length of the simulation it loses 1% at most, from 30K to 250K tokens and
from one error in 25 tokens to one in 600 (`choose.py`). The simulation gives the speed of both ways within 2-3% of what was measured, each with its own share of errors.

## 5. Results

Neighbouring runs of the same build, `LLAMA_SPEC_BESIDE=0` against the default:

| Behind | What | in turns | beside |
| --- | --- | ---: | ---: |
| 250K | thinking, 6 answers of 1,024 tokens | 19.9 (115 errors) | **21.9** (136) |
| 250K | the same with the first rule | 19.9 | 22.1 (135) |
| 250K | thinking, 9 answers of 384 tokens, the first rule | 20.7 (59 errors) | 20.6 (73) |
| 62K | thinking, 6 answers of 384 tokens | 29.4 | **31.1** |
| 62K | a Russian answer at temperature 1.0, 250 tokens | 34.0 | 38.3 |
| 62K | a module of 30 functions written again with a new name, 700 tokens | 67.2 | 72.4 |
| 62K | temperature 0, 3 answers | 42.0 | 41.6 (44.3 with the first rule) |

**The third row shows no gain, and most of that was luck.** An error costs about 0.9 s there, and an answer of 384 tokens has 5 to 10 of them: 59 against 73 errors hide 14%. With the same share of errors for both the calculation gives +7% behind 62K and +14% behind 250K for answers of 384
tokens, +9% and +18% for long ones, where the start of an answer (0.9 s without drafts behind 250K) weighs less.

**Errors do not add up in a chain.** The second context goes on from its own approximate state and never sees an exact one before the chain ends. Behind 250K, 13,280 tokens beside and 9,312 in turns:

| Tokens since the last exact state | 0-7 | 8-15 | 16-23 | 24-31 | 32-47 | 48-63 | 64-95 | 96 and more |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| beside, one wrong in | 39 | 53 | 41 | 32 | 45 | 47 | 58 | 58 |
| in turns, one wrong in | 40 | 59 | 51 | 98 | 57 | - | - | - |

In all, one token in 46 was wrong beside and one in 55 in turns (344 of 15,744 and 174 of 9,600), behind 62K one in 52 and one in 47. The first difference is two standard deviations. If the two queues disturbed each other it would look like this, so:

- **The same place gives the same error** (`firsterr.py`). At the start of an answer both ways write the same draft in the same passes, one of them in two contexts. In 17 of 21 answers the first wrong token was the same one, or there was none as far as the draft in turns went. The other four are what
  checks of another width give anyway (1.4% per token, R227).
- **The same question gives the same text** behind 250K too: 4 of 4 answers of 1,024 tokens asked again. One more, asked right behind the first reading of the whole prompt, parted from its repeat, which read only the last 240 tokens; the repeat of the repeat was the same.

## 6. Checks

- `abuse.py`, behind 62K: five kinds of questions, asked again after each other, after three requests cancelled in the middle of a chain and after another chat. 18 of 18 answers were the same text.
- Gate ROCm 12/12 with the old golden texts (`20261230T105301Z`): nothing changes for other models. One error path that is not reachable today was closed after it. `lab ext repeat` on `readme-q4-mtp-rocm` and `readme-nemochonk-mtp`: 0 of 143 differ.
- CPU and Vulkan build. A review by a second model found that lent memory was given back without waiting for the second queue; fixed, it had not been reachable.

## 7. Limits

- Only where drafts on groups run: one ROCm card, the whole KV in RAM, one sequence. It needs the compute buffer for prompts to stay (`LLAMA_TG_DROP_PP_SCHED=0`, set by `serve.ps1`),
  and that buffer to hold the state and 5 pieces of the ring. With `-ub 1024` it holds just that; where it is smaller, draft and check take turns as before.
- The times in the rule are those of this machine (RX 9070 XT, PCIe 4.0 x8). Another machine gets right text at a length that is not the best one.
- The launch of a check (12-20 ms) has nothing beside it: one host thread.
- A LoRA adapter or a control vector is not applied to the second context: its drafts would be wrong more often, the text stays right.
