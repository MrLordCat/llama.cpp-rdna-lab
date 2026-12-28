# R204: shorter ngram drafts after a missed one: rejected (2026-12-28)

## Status

| | |
| --- | --- |
| State | closed 2026-12-28, rejected, the code is removed |
| Best result | quotes +2.3% (Qwen3.8) and +1.4% (Qwen4 Q4), but almost all of it from one task of eight. Edits lose 0.4% and 1.5% |
| Ceiling | with perfect knowledge of every draft: quotes +9%, edits +6 to +10%, prose +1% (simulated) |
| Next step | none. A new rule needs a signal that tells a quote from a copy before the draft is checked |

Harness (git-ignored): `build_logs/r204-draft/` (`tasks.py`, `sim.py`, `cmp.py`, `summary.py`, the rejected change as `short.patch`). Related: [D169](D169_ngram_v2.md), [R201](R201_output_halves.md) §7.

## 1. Question

In L3 Qwen3.8 with MTP accepts 176 of 517 drafted tokens. About 300 of the 517 come from seven ngram drafts, which give 38 accepted tokens:

| Drafted | 63 | 31 | 31 | 63 | 31 | 31 | 52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accepted | 12 | 1 | 0 | 12 | 2 | 0 | 11 |
| ms | 141 | 76 | 57 | 117 | 56 | 56 | 89 |

The answer quotes lines of the prompt. Each quote looks like the start of a copy, and the draft gets the full 63 tokens. The drafts of 31 tokens come from re-anchoring (D169 v2.3) after such a draft broke off.

What a step costs with two cards, in ms, by the number of drafted tokens:

| | MTP | 3 | 7 | 15 | 31 | 63 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 | 24.7 (3 tokens) | 19.6 | 31.7 | 36.3 | 48.1 | 65.7 |
| Qwen4 Q4 | 10.8 (2 tokens) | 10.1 | 16.4 | 25.2 | 36.8 | 55.2 |

## 2. Conditions

ROCm, `readme-qwen38-mtp-rocm` and `readme-q4-mtp-rocm`, greedy, no prompt cache. 22 tasks: the 8 edits and 6 texts of D165 S1 and 8 new answers that quote (a code review, an explanation of C++, two questions
about a log, one of them in Russian, a table, unit tests, two lists of quotes, one in Russian). `sim.py` replays the answers with other rules and the costs above; about 40 rules were tried there.

## 3. The rule

After a draft with fewer than 15 accepted tokens the next ones are short, until one is accepted that far again. A match of 48 tokens or more gets the full length at once. Of all rules it gained most on quotes without a loss on edits in the simulation
(-0.1 and +0.1%, quotes +1.7 and +3.0%). A shorter first draft for everybody cost edits up to 4.5%, no re-anchoring 9 to 12%.

## 4. Measured

t/s without -> with the rule. Runs without it: four with Qwen3.8, three with Qwen4. With 15 tokens two runs, with 31 one.

| | Qwen3.8, 15 tokens | Qwen3.8, 31 | Qwen4 Q4, 15 | Qwen4 Q4, 31 |
| --- | ---: | ---: | ---: | ---: |
| Edits | 382.7 -> 381.0 (-0.4%) | -0.7% | 523.0 -> 515.1 (**-1.5%**) | -1.1% |
| Texts | -0.1% | 0.0% | -0.2% | 0.0% |
| Quotes | 128.3 -> 131.3 (+2.3%) | +0.7% | 217.3 -> 220.4 (+1.4%) | +0.5% |
| Quotes without `q_log` | **+0.6%** | -0.2% | **+0.5%** | -0.2% |

- One question about a log gains 7 to 12%: its lines are alike, and with Qwen3.8 37 drafts gave 93 accepted tokens out of 1403. The other seven tasks together gain nothing worth a rule. The Russian question about the same log loses 6 to 7% with Qwen3.8.
- `py_rename` loses 3 to 5% on both models: a renamed identifier ends a draft early, and the next one is a real copy again.
- **15 tokens are a fourth batch width.** The Qwen4 target keeps three graphs (3, 32 and 64 rows). 16 rows push one out, and the next steps wait for a new graph: `md_fix` lost 1.8% with the very same drafts. With 31 tokens, the width of a
  re-anchored draft, it lost nothing, but then the rule saves little.
- L3 with 15 tokens: Qwen3.8 99.2 instead of 96.3, same text. Qwen4 has one ngram draft there and does not change.
- Some answers change in the middle, as with every other batch width (rounding, see D169). Speeds of other texts are not exactly comparable.
- One Qwen4 run without the rule was slow as a whole (`md_fix` 837 instead of 970 t/s with equal drafts) and is left out above. With it the edits would have shown 0.0% and the rule would have passed. One L3 run with 31 tokens was slow too, MTP
  steps included (85.7 t/s), and says nothing about the rule.

## 5. Decision

Rejected. The condition set before the second pair was: edits within 0.5% and quotes faster on both models. Edits with Qwen4 miss it, and the gain rests on one task that was also used to find the rule. A rule that pays for one kind of text with another is
not wanted here either.
