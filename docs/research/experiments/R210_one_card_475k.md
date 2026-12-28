# R210: one card with 475K of context (ROCm, 2026-12-28)

## Status

| | |
| --- | --- |
| State | done for Qwen4 Q4, Q6 and NemoChonk, on by default in the one-card plans of `serve.ps1` |
| Best result | one RX 9070 XT, f8 KV, the context filled: section 6 |
| New | NemoChonk 95B runs on one card. Its MTP fits at 475K on two cards |
| Not possible | Qwen3.8 past about 48K without a large loss, Muse Q6 at all: section 1 |
| Next step | missing experts of Qwen4 on the CPU, starting with a speed test of the CPU side |

Harness: `build_logs/r210-one-card/` (git-ignored): `dec.py` of R198 (six texts of 384 tokens after short prompts, the server at 475K), `deep.py` (a prompt that fills the
context, then a chat on it), `sizes.py`, `clock.py` (the expert cache replayed), `pinned1.py`. Related: [R198](R198_expert_pool.md), [R185](R185_experts_on_the_cpu.md),
[R207](R207_mtp_at_475k.md).

## 1. What fits on one card

| Model | Without the experts | KV at 475K, f8 | One card of 16 GB |
| --- | ---: | ---: | --- |
| Qwen4 Q4, Q6 | 2.4 GiB | 4.6 GiB in RAM, its index 1.2 in VRAM | yes |
| NemoChonk Q4_K_XL | 4.4 GiB | 2.3 GiB in VRAM | **yes, new** |
| Qwen3.8 IQ4_XS, dense | 12.9 GiB | the model ends at 262K, 8 GiB there | up to about 48K in VRAM. Past that every token reads the rest of the KV over the link: at 262K about 0.5 s (estimate) |
| Muse Q6, dense | 23.1 GiB | 3 GiB | no: more than 8 GiB of weights per token over the link, 1-2 t/s (estimate) |

For the two dense models the link (13.5 GB/s) sets the limit, not the kernels.

## 2. The limit of pinned memory was the second card

R177 and R198 found that HIP on Windows fails near 24 GiB of pinned memory per process. So at 475K, where the KV takes 4.6 of it, 2 expert layers of Q4 stayed in VRAM whole and 11 of Q6 went to the
file cache, outside the pool.

The limit holds when the process sees both cards, since each block is mapped on both. `pinned1.py`, blocks of 1 GiB, 12 GiB of VRAM in use:

| Visible | Result |
| --- | --- |
| both cards | error 719 at 24 GiB, old blocks copy at 12.1 GB/s |
| **one card** | **31 GiB without an error** (not tried further), old blocks at 13.7 GB/s |

A one-card plan now sets `HIP_VISIBLE_DEVICES`, and the server knows its card as `ROCm0`. With 60 GB of RAM or more it plans up to 47% of it as pinned: all 40 expert layers of Q4 and Q6 next to the KV,
and 17 of 28 of NemoChonk. The arena also got 300 MiB more, because all plans had ended 500 to 700 MiB below the WDDM budget.

## 3. MTP on one card

- **Qwen4.** The rule turned MTP off as soon as one expert layer stayed in VRAM whole. It came from Q6 at 98K, where MTP lost 7% (R198). What counts is the share of the experts that the pool
  holds next to MTP: 30% there. At 475K it is 49% for Q4 and 37% for Q6 now, and MTP writes 33% and 13% faster. The limit is 33%.
- **NemoChonk.** Its draft context holds 32K tokens, as that of Qwen4 since R207, instead of the whole context (1.8 GiB at 475K). On one card MTP gains only where text repeats. On two
  cards it fits at 475K now, where the plan refused it, and gains 19%.

## 4. Which missing experts are worth a copy (NemoChonk)

A token on one card misses 70 of 280 experts. The CPU computed them and copied every one into the cache, and that took 15 of 26 ms: 150 us per expert, with 4, 6 or 8 threads alike. The
RAM was the limit. An expert is 3.2 MB; computing reads it once, and a copy out of the file cache touches the RAM three more times.

A replay of 1,528 recorded tokens, 87 slots per layer:

| Rule | Misses per token | Copies per token |
| --- | ---: | ---: |
| copy every missing expert | 71.4 | 71.4 |
| **only if it was used later than the expert it replaces** | **71.7** | **26.0** |
| only if it was used in the last 16 steps | 72.9 | 20.9 |
| one pool for all layers (as R198), every miss | 3-7% fewer | the same |

The rule has no constant to tune and knows nothing about the text. `ggml_lmoe_begin_kernel` keeps the last use of every expert next to that of every slot; an expert without a slot is computed on the
CPU, and that is all. `GGML_CUDA_EXPERT_CPU_ADMIT=0` copies everything again. On one card 39.8 -> 47.8 t/s with the same texts. On two cards, with half the misses, it changes nothing (78.6 and 77.9).

The pool that gave Qwen4 40% fewer misses is not worth building here.

## 5. Writing after short prompts, the server at 475K

Six texts, t/s, one run each:

| Plan | Before | Now |
| --- | ---: | ---: |
| Qwen4 Q4, one card | 97 | 99 |
| Qwen4 Q4, one card, MTP | off (125 when forced) | **131** |
| Qwen4 Q6, one card | 61 | 80 |
| Qwen4 Q6, one card, MTP | off | **90** |
| NemoChonk, one card | no plan (39.8 with the old rule of section 4) | **55** |
| NemoChonk, two cards | 79 | 78 |
| NemoChonk, two cards, MTP | did not fit | **93** |

The one-card plans peaked at 15,008 to 15,243 MiB of the 15,421 that Windows gives a process. Q6 with MTP moved 80 MiB to shared memory here, the other one-card plans nothing. The two-card plans of
NemoChonk moved 390 MiB, with MTP 452; the 390 are the same with the old rule. NemoChonk with MTP on one card wrote 49 with 13 layers pinned and was not measured again with 17.

NemoChonk reads a 53K prompt at 1,868 t/s on one card and 2,372 on two (13 layers pinned). Batches of 12,288 and 16,384 are not faster: the card computes all the time. The first long prompt after a start
reads the unpinned layers from the drive, about 10 s once.

## 6. The context filled

One card, `deep.py`: a prompt of repository text with a hidden record, then a chat on it. Every record was found, nothing spilled.

| Model | Prompt | Reading | Writing at that depth |
| --- | ---: | ---: | ---: |
| Qwen4 Q4, MTP | 457K | 3,392 t/s, 135 s | 97-103 |
| Qwen4 Q6, MTP | 457K | 3,037 t/s, 150 s | 76-80 |
| NemoChonk | 429K | 1,337 t/s, 321 s | 45-46 |

With 13 layers pinned NemoChonk had read 485K tokens at 1,264 t/s and written 43-44. The next turns of the chat read 27 to 420 tokens, not the prompt again; for Q6 this was
seen at 20K only, its run at 457K had the checkpoints of the server turned off.

## 7. Checks

| Check | Result |
| --- | --- |
| Six texts of NemoChonk: old rule, new rule, new plan with 17 layers pinned | equal to the last character |
| `GGML_CUDA_EXPERT_CACHE_CHECK=40`, NemoChonk, MTP, one card | 264,736 slots compared with the weights, 0 wrong |
| `lab ext repeat` at 475K on one card: NemoChonk MTP, Qwen4 Q6 MTP | 0 of 73 differ, both |
| README lane of NemoChonk, one card, 6.6K and 53K | 4 of 4 answers right |
| Agent sessions on one card, made before section 2: Qwen4 Q4 MTP at 475K, NemoChonk MTP at 128K | all recalls (3 of 3) and tool calls (13 of 13) right |
| Six texts of NemoChonk on two cards, old rule and new | equal to the last character |
| `lab gate rocm` (two cards, Qwen4 Q4 and Qwen3.8) | 12 of 12 pass |

The gate does not hold NemoChonk or a one-card plan; the rows above it cover those.

A mistake on the way: the first numbers for Q4 at 475K, 105 and 136 t/s, were those of runs of the day before at 98K. The lane had refused to start without `--devices`, and `dec.py` printed the last run
it found. It says so now, and all numbers above were read together with the context of their run.
