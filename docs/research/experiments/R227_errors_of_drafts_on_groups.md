# R227: where the wrong tokens of drafts on groups come from (Qwen3.8, one card, 2026-12-30)

## Status

| | |
| --- | --- |
| State | closed (2026-12-30). Nothing changed in the code: every idea of this note brings 0-6% by calculation |
| Best result | an answer to "why one wrong token in 31 to 45": more than half of the errors behind 62K remain when the draft reads the full KV too. It is rounding noise, not the groups |
| Open question | the part of the noise that comes from activations at 8 bits was only calculated, not measured |
| Next step | none here. The check beside the next draft (§1) was built after all, without the VRAM: [R228](R228_check_beside_the_next_draft.md), +6% behind 62K and +10% behind 250K |

Before: [R225](R225_shared_draws.md) (17 to 23 tokens per check with thinking), [R224](R224_draft_passes.md) §6, [R214](R214_drafts_by_groups.md) (the threshold of the groups).
All with thinking, temperature 1.0, top-p 0.95, top-k 20, Qwen3.8 IQ4_XS, ROCm, one card.
Harness (git-ignored): `build_logs/r227-finer-groups/`. `lab.patch` holds the changes that the measurements needed; they are not in the code.

## 1. The check beside the next draft, calculated again

R224 had calculated +10-12% behind 62K and +3-22% behind 250K, at temperature 0. A check beside a draft only pays when the whole draft was right, and with thinking that happens less often. With the rounds of real answers
(`rounds.py`, `depth.py`; a pass beside a check takes 1.35 times as long, the check 1.23 times):

| t/s, best draft length for each | in turns (now) | beside |
| --- | ---: | ---: |
| behind 62K, six answers | 28.8 | 30.6 |
| behind 250K, three answers | 16.0 | 16.9 |

+6%, for a second set of buffers, two graphs at once and no room for it at 262K. **Not built.**
The calculation gives 28.8 for the run that measured 28.8, and 16.0 for the one that measured 18.4 (three answers, 30 errors counted where 36 were expected).

## 2. A way to measure errors without luck

An answer of 384 tokens has about ten errors, so counting them says little. Both sides draw with the same random numbers, so the chance of a different token follows from the two distributions `p` and `q` alone:
the same token comes out with the probability `sum over i of 1 / (sum over j of max(p_j / p_i, q_j / q_i))`. Summed over all places this gives the expected number of errors without the luck of the draw.
In the server: 22.1 of 1,000 expected, 23.6 counted. So the draws themselves are right, and what is left is the difference between the distributions.

## 3. More than half of it is noise

The tokens of six answers of the server, decoded again on a stand (`kvlab2`, behind 62K), against the full KV in batches of 64:

| The draft reads | Wrong of 1,000 | KLD |
| --- | ---: | ---: |
| **the full KV, in batches of 4 instead of 64** | **14.1** | 0.00090 |
| groups, threshold 0.0002 (now) | 23.6 | 0.00302 |
| groups, 0.00005 | 18.0 | 0.00158 |
| groups, 0.00002 | 16.1 | 0.00121 |

The first row has no groups at all. `shapes.cpp` compared batches of 1, 2, 3, 4, 8, 16, 32, 33 and 64 tokens behind 2,000 tokens: **every pair of widths differs in 11 to 15 draws of 1,000**, 1 against 2 as much as 4 against 64. No kernel stands out, and the
difference grows evenly over the 64 layers (0.05% behind the first, 2.3% behind the last).

The explanation that fits: results are rounded to few bits again and again, K and V to fp8, activations to 8 bits inside every matrix product. A difference in the last digit of a float moves some values over a rounding border, and each of them jumps by a whole step.
After a few layers the noise is as large as the rounding itself, however small the first difference was. With the KV in f16 instead of f8 the draws differ in 10 of 1,000 instead of 14.

Independent errors add as squares: 23.6² = 14.1² + 18.9². So a better kernel for the groups alone cannot come below 14, and taking away the noise alone brings no more than 2-5% of speed.

The same should hold for any model that is computed this way. It is why the same seed can give another text when the batches have other widths.

## 4. What was tried against the errors

| Idea | Result |
| --- | --- |
| A finer threshold everywhere | behind 250K: 0.0001 gives 16.4 instead of 16.0 t/s by calculation, less than the scatter between answers; 0.00005 gives 15.1, a pass takes 64 instead of 46 ms because the processor reads 25,000 cells. Behind 62K no gain. **0.0002 stays** |
| A threshold per layer | finer in layers 12-15 of 16 helps six times as much as in 0-3. But coarser early layers cost as much as they save: no mix lies below the curve of one threshold for all |
| Means of K at 4 bits | R212 had measured it with groups of 4: KLD 0.0011 instead of 0.0013. With groups of 8 it takes 128 MiB more at 262K. Not repeated |
| The rest of a draft behind a wrong token as the next draft | 2.6 tokens per error could be copied, half a pass per round, 3% at best |
| Rolling back inside a draft | suspected, not guilty: passes of 4 tokens with 1 to 4 right ones give the same errors as passes without rollback (12.7 and 12.9 of 1,000) |

## 5. What the time is made of

Behind 62K drafts take 76% of the time and checks 22%, behind 250K about 65% and 34%. A pass takes 43-46 ms, and reading 13.4 GiB of weights once takes about 22 of them at the nominal bandwidth of the card. By calculation, 10 ms less per pass would bring 15-20%, but R224 has already been through the passes.
**On one card with these weights Qwen3.8 is close to what this way of drafting can give.**

## 6. Checks

The measurements ran on a build with `lab.patch`; it was taken back afterwards, and the ROCm build is that of R226. No gate: no code changed.
