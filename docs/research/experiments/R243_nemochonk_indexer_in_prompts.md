# R243: NemoChonk, the search in long contexts and the slices of attention in a prompt (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | behind 94K tokens two cards read **5475 t/s instead of 4796**, behind 55K **4890 instead of 4448**. One card behind 55K **3409 instead of 2959** |
| Also | the KLD of NemoChonk had been measured with an f16 cache, the server runs f8. Measured with f8 now (section 5) |
| Open question | none for this step |
| Next step | "Next", item 1 |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `cost243.py` (a traced prompt batch by node), `li.ps1` and `libench.hip` (the kernel alone), `small.ps1`, `lp.py`, `lpdiff.py`, `allocpeak.py`. KLD: `build_logs/nemochonk/kld.py`.
Related: [R242](R242_nemochonk_prompt_kernels.md), [R237](R237_nemochonk_far_into_the_context.md) (the same search in decode, closed), [R176](R176_rocm_475k_context.md).

## 1. Conditions

As in R242: `serve.ps1 nemochonk`, two cards 256K of context, one card 475K, f8 cache, batches of 16384. Speeds are one run per number, 100 tokens of answer behind each prompt, old and new within the same hour.

## 2. The indexer

NemoChonk scores every earlier token for each new one (4 heads of 128 values), and attention then reads the best 2048. The tile kernel of R176 did it with plain vector code. `li_prompt_kernel` does it with the f16 matrix units:

- A tile is 16 keys times 16 queries, the queries being 4 heads of 4 tokens. A lane gets the four products of two tokens with its key, so a score needs nothing from another lane.
- The keys are read as they are stored (q8_0) and rounded to f16, as in the tile kernel. **The queries are now rounded to f16 as well**, the sums stay f32. So the last digits change, which is why section 5 is there.
- Every score is the same for any size of the slice.

Alone, on both cards at once (`li.ps1`): 82,176 keys x 768 tokens 7.07 -> 0.83 ms, 475,136 x 128 6.81 -> 0.85 ms, about 8 times faster at every size, 74 to 78 TFLOPS.

It runs for prompts of one sequence with q8_0 keys on RDNA4. Decode keeps its kernel. `GGML_CUDA_LI_PROMPT=0` brings the tile kernel back.

## 3. The slices of attention

A prompt batch goes through search and attention in slices, 384 tokens each at 256K of context. The outputs were joined one by one, and each join copied all slices before it: 42 joins per layer, 19 ms per layer at 16384 tokens.

A slice has read its queries when its output is ready, and both have the same size. So the output now takes the place of the queries, and nothing is joined. Same bits.

**The first version was slower by more than a third** (3253 t/s behind 94K). It wrote each output with a copy into a view of the queries, and the result was a view of the queries too. No node said that the memory was in use up to the last slice and free after it, so the queries of all layers stayed alive: 4449 MiB of compute buffer instead
of 3364, and one slot less in the ring of the experts. As a chain of `ggml_set_2d_inplace`, where each slice reads the result of the last one, the buffer is as small as before. `GGML_ALLOC_TRACE_MIB=60` showed it in two starts.

## 4. Speed

| reads, t/s | 30K | 55K | 94K |
| --- | ---: | ---: | ---: |
| two cards, R242 | 3752 | 4448 | 4796 |
| + indexer | 3882 | 4801 | 5340 |
| **+ slices = R243** | **3945** | **4890** | **5475** |
| two cards, MTP, R243 | 3758 | 4784 | 5435 |
| one card, R242 | 3234 | 2959 | |
| + indexer | 3367 | 3202 | |
| **+ slices = R243** | **3505** | **3409** | |

The gain grows with the length, because the search does: 5% at 30K, 10% at 55K, 14% at 94K. The 30K prompt is the first one after a start, which reads slower. Writing is unchanged (60, 70 and 67 t/s on two cards before and after, 49 and 53 to 54 on one).

## 5. Checks

| Check | Result |
| --- | --- |
| KLD against upstream, 8K x 2, batches of 2048, **f8 cache** | **0.00159**, tile kernel 0.00163 (each +-0.00005) |
| 12 texts of 9K to 90K tokens, 6 tokens each, tile kernel against the new one | the same 72 tokens, KLD of the 40 most likely 0.00027. A change of the batch size alone gave 0.0006 in R241 |
| slices joined against in place | every probability bitwise equal, also with `GGML_ALLOC_BY_SIZE=2` |
| `lab lane readme-nemochonk`, `-mtp` | 8 of 8 answers right, 4594 / 75 and 4514 / 90 t/s behind 53K (R242: 4217 / 76 and 4183 / 81) |
| `lab ext repeat readme-nemochonk-mtp`, `readme-q4-mtp-rocm` | 0 of 73 differ on both. 232 MiB of memory spill for NemoChonk, as before (DEFERRED.md) |
| `lab gate rocm` | 12 of 12, golden hashes unchanged. NemoChonk is not in it |

**The KLD runs before this note did not cover the search as the server runs it.** `kld.py` started `llama-perplexity` with its default f16 cache, where the keys of the indexer are f16 too. The first KLD of this note came out equal to that of R242 to the last digit, which cannot be with a kernel that rounds differently: the new kernel had not
run at all. The script takes f8 by default now. The changes of R241 and R242 (experts, linear attention, streams) do not depend on the type of the cache, so their KLD stands. The f8 cache itself costs 0.0004 against f16 (0.00163 and 0.00123); upstream against itself is at 0.00143.

## 6. What is left in a batch

Traced, ms per batch of 16384 tokens on card 0 / card 1, 2051 / 2245 in all (before the change of section 3):

| part | ms |
| --- | ---: |
| delta net of linear attention | 377 / 403 |
| experts | 280 / 378 |
| attention | 177 / 187 |
| input matrix of linear attention, the largest single one | 139 / 156 |
| choice of the best 2048 | 90 / 98 |
| joins of the slices (gone now) | 75 / 75 |
| indexer | 51 / 52 |

How much the delta net can give at most: with the kernel left out (the text is wrong then) two cards read 4130, 5410 and 5895 t/s behind 30K, 55K and 94K, one card 3546 and 3655. That is 5, 11 and 8%, and 1 and 7%.

## Next

1. Done in [R244](R244_nemochonk_short_prompts_overlap.md): the router in front of the mixer for prompts of up to 8192 tokens, 7 to 23% on one card and 8 to 15% on two.
2. The delta net computes what is known to be zero or is thrown away: half of the columns of u, two thirds of the queries, two of three outputs. Its limit is in section 6, about half of that looks possible to me, not measured. Same bits.
3. A rest of 2,000 tokens behind full batches still costs one card more than its share.
4. Last: the search for the error of the early transfer (R242, section 6), 15 to 20 minutes of runs.
