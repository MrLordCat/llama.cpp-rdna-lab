# R230: what rdna-boosts has that NemoChonk and Muse Glimmer could use (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | open: candidate 1 is in, written new ([R232](R232_text_stays_text.md)); the others are read and compared, not ported or measured here |
| Best result | five candidates (section 1), two of them with the same bits and a measured gain at the neighbour |
| Open question | whether DFlash is opened again for Muse Glimmer. It is closed by decision of the user, and nothing else found here makes that model much faster |
| Next step | "Next", item 1 |

Source: [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts), commit `b9c72d137`, MIT license. Whatever is taken from it names its author in the code and in the note.
Full reports: [NemoChonk](R230_rdna_boosts_nemochonk.md), [Muse Glimmer and shared parts](R230_rdna_boosts_muse.md). Related: [R189](R189_nemochonk_small_ops.md), [R190](R190_muse_glimmer.md),
[D169](D169_ngram_v2.md) §17 (their port of our ngram drafter).

## 1. Candidates

All gains are the neighbour's, on R9700 cards with 32 GB. There the experts of NemoChonk mostly sit in VRAM, here more than half of them do not.

| | What | For | Their gain | Bits | Author |
| --- | --- | --- | --- | --- | --- |
| 1 | Special-token strings such as `<\|im_end\|>` in tool results and messages stay text | every model | none, it is about correctness | - | @overdoingism, PR #360 |
| 2 | A leaf in a compute buffer is not a weight: 3 lines in `ggml_cuda_check_fusion_memory_ranges` | every model | none, guards against NaN answers | can only refuse a fusion | stew675 |
| 3 | The matmuls for Q, K, V and for gate, alpha, beta of the linear attention joined into one launch each | NemoChonk | +4.8% with MTP, the same UD-Q4_K_XL file | the same | @briansp2020, PR #607 |
| 4 | The norm after a block and the norm before the next one in one launch | Muse Glimmer | +2% | the same | @briansp2020, PR #674 |
| 5 | Indexer kernels for four heads on RDNA4 | NemoChonk far into a long context | 88.7 -> 117.7 t/s behind 253K, together with another change and with q8_0 KV | the same on f16 and f32 keys | @briansp2020, PR #679 |

## 2. DFlash for Muse Glimmer

On one R9700, UD-Q4_K_XL, q8_0 KV, the neighbour writes 37 t/s without a drafter. With DFlash-2 (depth 7, temperature 1.0) it writes 51 t/s of prose, 113 of reasoning and 141 of code. Here the Q6 file writes 42 t/s on two cards.

- The drafter is 1.88 GB (Q4_K_M, `unsloth/Muse-Glimmer-1.5-30B-GGUF`). At 128K each card has about 1.5 GiB left, at 475K about 0.6 ([R191](R191_two_cards_one_layer.md)). So it could fit at 128K when it is split over both cards, and not at 475K.
- The fork has no DFlash code, and nobody has measured it with both cards on every layer.
- Russian text has to be part of any test.

## 3. Checked in our code

- No fusion joins neighbouring matmuls; `src/models/nemochonk.cpp` builds Q, K, V, gate, alpha and beta one by one.
- The two norms of candidate 4 follow each other in the graph of `src/models/muse-glimmer.cpp`, on both cards as well.
- The server cuts the whole rendered chat into tokens with special tokens on (`tokenize_input_prompts(..., true, true)`), so such a string in a file that a tool reads becomes a real token. Seen in the code, not tried.
- The range check skips every leaf, as the neighbour's did before the fix. No wrong answer here is known to come from it.

## 4. Not for us

- **Keeping a restored prompt in the cache** and **reading short prompts first** help with several requests at a time. `serve.ps1` starts one slot.
- **Their host pool for experts and the staging of prompts.** The fork has its own design with a disk tier and experts on the CPU (R177, R184, R185).
- **NemoChonk split over both cards.** Large, and not combined with experts outside VRAM there either.
- **Faster Q4-Q6 prompts for dense models.** The fork has its own kernels since [R197](R197_dense_prompt_kernels.md).

## Next

1. Candidate 2, with the ROCm gate. Candidate 1 is done ([R232](R232_text_stays_text.md)).
2. Candidates 3 and 4, with the same texts before and after.
3. The share of the indexer in a NemoChonk step behind 256K and more. Candidate 5 only if it is worth it.
4. DFlash only after a decision of the user.
