# R230: what rdna-boosts has that NemoChonk and Muse Glimmer could use (2026-12-30 opened)

## Status

| | |
| --- | --- |
| State | open: candidates 1 ([R232](R232_text_stays_text.md)), 2 ([R233](R233_weights_in_the_compute_buffer.md)) and 3 ([R234](R234_matrices_of_linear_attention_in_one_launch.md)) are in, the fork had 4 already, 5 is measured and not worth it ([R237](R237_nemochonk_far_into_the_context.md)) |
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

- Neighbouring matmuls of the same activation are joined already, up to four of them and for one token only (`MMVQ_SET`, [R191](R191_two_cards_one_layer.md)); the first version of this note said that no fusion does it.
  `src/models/nemochonk.cpp` puts other nodes between Q, K, V, gate, alpha and beta, and a pass that checks drafts has 2 to 4 tokens.
- The two norms of candidate 4 follow each other in the graph of `src/models/muse-glimmer.cpp`, on both cards as well. There `XCHG_NORM` (R191) has them in one launch, which the first version of this note missed.
- The server cuts the whole rendered chat into tokens with special tokens on (`tokenize_input_prompts(..., true, true)`), so such a string in a file that a tool reads becomes a real token. Seen in the code, not tried.
- The range check skipped every leaf, as the neighbour's did before the fix. A fusion of the fork that does not use it gave wrong answers for the same reason ([R233](R233_weights_in_the_compute_buffer.md)).

## 4. Not for us

- **Keeping a restored prompt in the cache** and **reading short prompts first** help with several requests at a time. `serve.ps1` starts one slot.
- **Their host pool for experts and the staging of prompts.** The fork has its own design with a disk tier and experts on the CPU (R177, R184, R185).
- **NemoChonk split over both cards.** Large, and not combined with experts outside VRAM there either.
- **Faster Q4-Q6 prompts for dense models.** The fork has its own kernels since [R197](R197_dense_prompt_kernels.md).

## Next

1. Candidates 1 to 3 are done ([R232](R232_text_stays_text.md), [R233](R233_weights_in_the_compute_buffer.md), [R234](R234_matrices_of_linear_attention_in_one_launch.md)). Candidate 3 brought 2.5-3% here.
2. Candidate 4 is not needed: on two cards `XCHG_NORM` joins the two norms already (R234 §4).
3. Candidate 5 is closed: behind 187K the indexer takes 4% of a NemoChonk step, and a faster kernel changed nothing that can be measured ([R237](R237_nemochonk_far_into_the_context.md)).
4. DFlash only after a decision of the user.
