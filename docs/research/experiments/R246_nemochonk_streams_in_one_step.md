# R246: NemoChonk prompts, the residual streams in one step per block and three small joins (2026-12-31 opened)

## Status

| | |
| --- | --- |
| State | done, on by default |
| Best result | two cards read **5869 t/s instead of 5572** behind 88K tokens, the compute buffer is **552 MiB smaller**. One card gains 1-2%, and 2-3% more with the small ring of R240. Same bits |
| Open question | none for this step |
| Next step | "Next", item 1: one card waits for the link, not for kernels |

Harness: `build_logs/r239-nemo-ideas/` (git-ignored): `depth.py`, `lp.py`, `lpdiff.py`, `cost243.py` (node trace by kind), `allocpeak.py`. The build before this note: `build_logs/r246-streams/bin-r245`.
Related: [R242](R242_nemochonk_prompt_kernels.md) (the streams of a prompt, first version), [R189](R189_nemochonk_small_ops.md), [R240](R240_nemochonk_early_experts_and_ring.md) (the ring), [R245](R245_delta_net_prompt_kernel.md).

## 1. What was found

At 16384 tokens the three residual streams are a tensor of 576 MiB. Reading or writing it once takes about 1 ms.

- **Written for nobody.** Since R242 the input of the next block names the streams as a source that it does not read, only to keep their memory. The merge counted it as a reader and wrote the streams to memory, once per layer.
- **Read three times.** Behind a layer the streams were stored, read for the mixer, read again for the router and the experts, and read again to be mixed for the next write.
- **The output of the delta net** (copy, SiLU gate, norm, scale) was one step while writing and four in a prompt, because the matrix of the gate stood between them.
- **The activation of the shared expert and of the dense layers**, `limit*tanh(x/limit)` and the squared ReLU, was two passes over 256 MiB.

## 2. What changed

- The kernel of the streams takes a second read (`HC_STREAMS_TWO`), and stores the streams only for a reader outside of it.
- A prompt mixes the streams right after the write, as small batches do since R189. So write, mix and both reads are one launch, and only the mixed streams stay in memory (`LLAMA_STREAMS_EARLY_PROMPT=0`: the old order).
- For that the experts come before the mixer in batches of 8192 tokens and more too. Before, they ran while the output of the delta net (578 MiB) was still in memory. This was the peak of the graph: 5070 MiB of buffers before, 4518 now.
- `GDP_OUTPUT` works for prompts, `SOFTCAP_RELU_SQR` is new.

Traced, ms per batch of 16384 tokens, both cards together:

| part | R245 | R246 |
| --- | ---: | ---: |
| streams | 360 | 219 |
| output of the delta net | 89 | 17 |
| activation | 69 | 34 |
| these three, of 3842 in all | 518 | 270 |

The streams now run at 570 GB/s, which is what the memory gives.

## 3. One card and the ring

R240 left the small ring off for one card: the kernel is 7% slower on the link than a copy by the runtime, and the kernels were the limit. They take less than half of the time now, so that measurement is out of date. `serve.ps1` turns the ring on for one card.

## 4. Speed

New tokens per second, one run per number, R245 and R246 one after the other, 100 tokens of answer behind each prompt.

| | 30K | 50K | 88K |
| --- | ---: | ---: | ---: |
| two cards, R245 | 4094 | 5196 | 5572 |
| **two cards, R246** | **4107** | **5292** | **5869** |
| one card, 475K of context, R245 | 3540 | 3659 | |
| one card, R246 | 3572 | 3725 | |
| **one card, R246 with the ring** | **3676** | **3793** | |

| | 1.2K | 5K | 17.5K |
| --- | ---: | ---: | ---: |
| two cards, MTP, R245 | 1233 | 2257 | 3499 |
| two cards, MTP, R246 | 1241 | 2312 | 3613 |

Writing is unchanged (60 to 74 t/s on two cards, 49 to 54 on one).

**Why one card gains so little.** A layer has two expert tensors of 817 MiB, and with this plan all 28 layers cross the link in every batch: 48 GB, about 3.5 of the 3.85 s of a batch at 13.7 GB/s. In the trace the card stood still for 0.68 s per batch, waiting for experts. Faster kernels only make it wait longer.

## 5. Checks

| Check | Result |
| --- | --- |
| Probabilities behind 6 texts of 300 to 30,000 tokens, R245 against R246: two cards, with MTP, one card, one card with the ring | bitwise equal |
| the same with `GGML_ALLOC_BY_SIZE=2` | bitwise equal |
| `lab ext repeat readme-nemochonk-mtp` | 0 of 73 differ. 235 MiB of memory spill, as before (DEFERRED.md) |
| `lab gate rocm` (Qwen3.8 and Qwen4) | 12 of 12, golden hashes unchanged |
| `lab lane readme-nemochonk`, `-mtp` | 8 of 8 answers right, 5056 / 76 and 5031 / 91 t/s behind 53K (R245: 4909 / 76 and 4895 / 91) |
| Vulkan and CPU builds | compile, not run |

No KLD: the bits are the same. Agent sessions were not run, the NemoChonk numbers of the README are older.

## Next

1. **A batch in parts, for one card.** Done in [R247](R247_nemochonk_batch_in_parts.md): 4702 t/s behind 50K tokens. The plan was: 32768 tokens go through each layer in four parts of 8192, so the experts cross the link once for all of them. The kernels of 16384 tokens take about 3.2 s, so up to about 5000 t/s instead of 3793 (calculated, not measured).
   - Order in a layer: streams, router and experts of every part, then the slots of the ring are free, then mixer and shared expert of every part.
   - Memory: the streams of all parts (1.1 GiB) and the working set of 8192 tokens, about 3 GiB instead of 4.4 (estimated).
   - Needed: `nemochonk.cpp` builds mixers for a part (state and convolution of the next part from the cell just written, indices of the cache as a view), the ring keeps a slot for all nodes that read the same tensor, and a part below 8192 tokens has to take the way of a full batch.
   - Price: checkpoints lie at the ends of batches, so a chat changed in the middle is read again from up to 32K tokens before the change instead of 16K.
2. Two cards: the link carries half as much per card, and the kernels are the limit from 50K on. The matrices in q8_0 are about a third of them and run near the peak of the cards. Done in [R249](R249_nemochonk_matrices_read_f16.md): they were not at the peak, but two cards wait for the experts, so only one card gains much.
3. Last: the search for the error of the early transfer (R242, section 6), 15 to 20 minutes of runs.
