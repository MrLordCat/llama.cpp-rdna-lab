# R247: NemoChonk on one card, a batch of 32768 tokens in parts (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default on one card |
| Best result | one card reads **4642 t/s instead of 3693** behind 30K tokens, **4702 instead of 3851** behind 50K, 4678 instead of 4250 behind 82K. With MTP 4016 / 4595 / 4596 instead of 3426 / 3794 / 4186. Same bits for the same batch |
| Open question | none for this step |
| Next step | "Next": one card is near the limit of its kernels now, as two cards are |

Harness: `build_logs/r239-nemo-ideas/` (`depth.py`, `lp.py`, `lpdiff.py`) and `build_logs/r247-parts/` (`grow.py`: chats that go on, `partition.py`: the division for every length), both git-ignored. The build before this note: `build_logs/r247-parts/bin-r246`.
Related: [R246](R246_nemochonk_streams_in_one_step.md) (why one card waits for the link), [R241](R241_nemochonk_expert_kernel_and_16k_batches.md) (batches of 16384), [R240](R240_nemochonk_early_experts_and_ring.md) (the ring), [R207](R207_mtp_at_475k.md) (the small draft context).

## 1. The idea

On one card all 28 layers of experts lie outside VRAM, and all of them cross the link in every batch: 48 GB, about 3.5 s. That does not depend on the number of tokens in the batch. So a batch of twice the length halves this cost per token, but its buffers would take twice the memory.

A batch of 32768 tokens now goes through each layer in four parts of about 8192. The experts of all parts are computed first, one part after another, from the same copy in the ring. Then attention or linear attention and the rest of the layer follow, part by part. Only the residual streams are as long as the batch; everything else needs the memory of one part.

## 2. What changed

- `nemochonk.cpp` builds every layer per part. A part behind the first one starts from the states and the convolution columns that the part before it has just stored, and it sees the cells of the earlier parts.
- `ggml_mul_mat_id_set_part` marks the expert matrices: how long the whole batch is, and whether a later part reads the same matrix. The ring keeps such a slot until the last part has run, and does not send the matrix again.
- **Borders.** A part begins at a multiple of the attention slice and of 1024 tokens, the tile of the matrix kernels. With other borders the kernels for rests ran in the middle of the batch, and the probabilities differed (KLD 0.001). The last part takes the rest of the batch along.
- For that the attention slice skips 640 and 896 tokens (contexts between 96K and 110K and between 128K and 154K; 128K itself keeps its 768).
- `serve.ps1 nemochonk -Cards 1` sets `-b 32768 -ub 32768`. `LLAMA_PROMPT_PART=N` sets the length of a part, 0 turns parts off.
- **Two cards keep 16384.** They read 4201 / 5456 / 6034 t/s with 32768 against 4159 / 5352 / 6066 with 16384: the cards already overlap two batches. Changed on 2027-01-01: with the kernels of [R249](R249_nemochonk_matrices_read_f16.md) (section 5) two cards gain as well and take 32768.
- **MTP.** The draft context holds 32768 tokens, and a whole batch did not fit. It takes the last 28672 now. With 16384 the drafts accepted fell from 73% to 67% (400 tokens behind each of three prompts), and writing behind 30K tokens from 56.7 to 52.3 t/s; with 28672 it is 74% and 59.7 t/s.

## 3. Speed

New tokens per second, one run per number, R246 and R247 one after the other, 262144 tokens of context.

| one card | 30K | 50K | 82K |
| --- | ---: | ---: | ---: |
| R246 | 3693 | 3851 | 4250 |
| **R247** | **4642** | **4702** | **4678** |
| MTP, batches of 16384 | 3426 | 3794 | 4186 |
| **MTP, R247** | **4016** | **4595** | **4596** |
| 475K of context, R246 (from its note) | 3676 | 3793 | |
| **475K of context, R247** | **4680** | **4677** | **4624** |

82K tokens are five full batches of 16384, the best case of the old way, so the gain is smaller there.

| one card, 256K of context | 8.2K | 12.3K | 18.4K | 24.6K | 32.7K |
| --- | ---: | ---: | ---: | ---: | ---: |
| batches of 16384 | 1922 | 3142 | 3186 | 3278 | 4242 |
| **32768 in parts** | 1901 | 3134 | **4349** | **4731** | **4891** |

Writing: 50 to 56 t/s without MTP against 51 to 57, with MTP 57.6 to 59.7 against 56.7 to 58.6 (400 tokens). The working memory of a prompt takes 270 MiB more: 40 of 512 experts stay cached next to it instead of 43.

**The price.** A chat can go back to the ends of batches. They lie 32768 tokens apart on one card now, 16384 before. A chat that is changed in the middle is read again from further ahead, by up to 16384 tokens more, 3 to 4 s. A chat that only goes on does not notice. Accepted by the user.

## 4. Checks

| Check | Result |
| --- | --- |
| One card, batches of 16384 whole against parts of 8192: 10 texts of 8,460 to 16,388 tokens, with MTP 6 texts of 300 to 30,000 | bitwise equal |
| The build of that check against the final one, where the last part takes the rest: batches of 32768, 6 texts of 300 to 30,000 tokens | bitwise equal |
| One card, batches of 32768, 6 texts of 16K to 40K tokens: parts of 16384 against parts of 8192, a ring of two slots, `GGML_ALLOC_BY_SIZE=2` | bitwise equal |
| Batches of 16384 against 32768 in parts, texts above 16K tokens | other batches, so not the same bits: KLD 0.00004, the same first token at 66 of 66 positions |
| 8 chats with MTP that go on with 8K to 16K tokens behind an answer, half of them after a rollback of 3 tokens | bitwise equal |
| Two cards, R246 against R247, 6 texts | bitwise equal |
| `lab ext repeat`, one card, with MTP | 0 of 73 differ |
| the same without MTP, and with MTP on two cards | 0 of 73 each |
| `lab gate rocm` (Qwen3.8 and Qwen4) | 12 of 12, golden hashes unchanged |
| `lab lane readme-nemochonk`, `-mtp` (two cards) | 8 of 8 answers right, 5085 / 76 and 5015 / 90 t/s behind 53K, as before |
| The division for every length from 8193 to 32768 and every attention slice (`partition.py`) | no part below 3072 tokens, none longer than those of a full batch |
| Vulkan and CPU builds | compile, not run |

The repeat check reports 112 MiB of memory spill with MTP on one card. That is no spill: the tool counts all shared memory of a card from 1 GiB below full on, and this run peaks just above that line (15,278 MiB; 15,085 with batches of 16384). Nothing moved from the card to RAM in either run, and shared memory grew by 153 and 121 MiB.

A review of the change found a case that no run had hit: with 256K of context a batch of 18,433 tokens would have left a part of one token and stopped the server at an assert. The same review led to: no parts without flash attention or with attention that looks ahead, a copy per part with adapters, and a ring that never hands out a kept slot.

## 5. Agent sessions and the README (2026-12-31)

The lanes of [R231](R231_as_a_user.md) again, with thinking and the recommended sampling, one run each. They measure everything since R237, not only this note; two cards are the same here as in R246.

| | 2026-12-30 | now |
| --- | ---: | ---: |
| two cards, MTP, 128K: first prompt of 47K tokens | 2245 t/s, 21.0 s | **4711 t/s, 10.2 s** |
| worst start of an answer (20-24K new tokens) | 11.8 s | **7.0 s** |
| writing, short / long answer | 90 / 90 | **97 / 96** |
| two cards, 256K: first prompt of 178K tokens | 2332 t/s, 76.6 s | **6169 t/s, 29.2 s** |
| worst start of an answer | 13.3 s | **6.7 s** |
| writing, short / long answer | 68 / 68 | **73 / 72** |
| one card, 475K: a prompt that fills the context | 468K at 1287 t/s | **451K at 3364 t/s**, 483K at 3258 |
| writing behind it | 45 | **52-53** |

- All 13 tool calls, the 8 records and all recalls were right in both sessions, the ordinary comment of R231 §3 too. The hidden record was found behind 451K and 483K tokens.
- The session at 128K is marked as failed: 916 MiB of shared memory growth, 800 are allowed. Both cards grew at the same moments by 916 and 911 MiB, and neither lost dedicated memory, so it is most likely pinned RAM. The limit of the NemoChonk lanes is 1100 MiB since R248.
- One card takes 48 GiB of RAM behind a 32K prompt, 47 before.

## Next

1. One card needs about 7 s for 32768 tokens, and the experts cross the link in 3.5 of them. Longer batches would bring little: the kernels are the limit now. The q8_0 matrices are about a third of them (R246, "Next", item 2).
2. Done in [R248](R248_nemochonk_early_transfer.md): the search for the error of the early transfer. It is on by default now.
