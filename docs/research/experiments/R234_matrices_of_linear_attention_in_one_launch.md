# R234: the matrices of NemoChonk's linear attention in one launch (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | NemoChonk with MTP writes 2.5-3% faster, the same text to the last character: 102.0 -> 105.1 and 106.1 -> 108.7 t/s in two passes over three tasks |
| Open question | none |
| Next step | "Next", item 1 |

Harness: `build_logs/r234-linear-attention-set/` (git-ignored). Related: [R230](R230_rdna_boosts_survey.md) candidates 3 and 4, [R191](R191_two_cards_one_layer.md) (`MMVQ_SET`), [R189](R189_nemochonk_small_ops.md).
The idea is from @briansp2020 (rdna-boosts PR #607, MIT). The kernels are written new on top of `MMVQ_SET`.

## 1. What was there

A layer of linear attention multiplies the same activation with six q8_0 matrices: beta (72 rows), alpha (24), gate (1536), Q (3072), K (9216), V (4608). There are 32 such layers.

The fork could already join such neighbours (`MMVQ_SET`, R191), but only up to four, and only for one token. A pass that checks drafts of MTP has 2 to 4 tokens, so there every matrix was a launch of its own,
also the two with 24 and 72 rows.

## 2. The change

| | Launches per layer |
| --- | ---: |
| `MMVQ_SET` takes six matrices and 2 to 4 tokens (`MMVQ_SET_ROWS`) | 6 -> 1 |
| Q, K and V go right to their place in the joined tensor (`MMVQ_SET_CONCAT`) | 2 -> 0 |
| `GDP_GATES` adds the bias of alpha itself | 1 -> 0 |

`src/models/nemochonk.cpp` puts the six products next to each other for batches of up to 32 tokens. Prompts keep their order.

**The same bits needed one kernel per type.** The first version chose between q8_0 and q6_K inside the kernel, as the one for a single token does. The file is compiled with `-ffast-math`, and that branch alone changed the order of
the sums: the text differed after 86 characters. With the type as a template parameter and the body of `mul_mat_vec_q` the text is the same. So a joined launch of several tokens takes matrices of one type.

## 3. Results

`serve.ps1 nemochonk -Mtp -Ctx 131072`, three tasks (code, Russian, a review of a C++ file), 1400 tokens, temperature 0 so that the texts can be compared, `reasoning_effort` high. Each state ran the tasks twice in one server; the first pass
is slower because the experts are not cached yet.

| State | First pass, t/s | Second pass, t/s | ms per pass over the model |
| --- | ---: | ---: | ---: |
| before | 102.0 | 106.1 | 18.96 / 18.23 |
| six matrices in one launch | 103.3 | 107.5 | 18.72 / 17.99 |
| **and the concatenations and the bias** | **105.1** | **108.7** | 18.40 / 17.79 |

Without MTP (256K plan, one pass): 78.3 t/s with all merges of this kind off, 80.7 with them. That includes what R191 brought for one token.

The neighbour measured +4.8% for the first line. There all experts lie in VRAM; here the processor computes a part of them, so launches are a smaller share of a pass.

Muse Glimmer takes `MMVQ_SET_ROWS` too when it checks n-gram drafts: same text, same speed (46.9 t/s).

## 4. Candidate 4 of R230 is not needed

@briansp2020's PR #674 joins the norm behind a block with the norm in front of the next one. On two cards `XCHG_NORM` (R191) does this already, together with the exchange between the cards and the residual, and it fires in the
plan of `serve.ps1`. Muse Glimmer Q6 does not fit on one card.

## 5. Checks

- NemoChonk, the three tasks of section 3: the same text as before the change, with and without MTP, and with `GGML_ALLOC_BY_SIZE=2` (another layout of the memory).
- `lab ext repeat readme-nemochonk-mtp`: 0 of 73 answers differ (`20261230T171847Z`).
- `lab gate rocm`: 12 of 12 (`20261230T172123Z`). It covers Qwen3.8 and Qwen4, not NemoChonk.
- Muse Glimmer on two cards: the same text.
- The Vulkan profile builds; nothing was run there.

Switches: `GGML_CUDA_FUSION_SKIP=MMVQ_SET_ROWS`, `MMVQ_SET_CONCAT`, or `MMVQ_SET` for all of them.

## Next

1. The rest of the convolution in front of the linear attention ([R189](R189_nemochonk_small_ops.md), "Next", item 1): two of its six launches are gone now.
