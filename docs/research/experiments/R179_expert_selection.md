# R179: short prompts load only the experts they need (ROCm)

| | |
| --- | --- |
| Status | **done**, 2026-12-23; default on |
| Problem | with experts in RAM or on disk, a turn of 257-4000 new tokens started after ~4 s whatever its size ([R178](R178_agent_sessions.md)) |
| Result | NemoChonk: 305 tokens 3.99 -> 1.87 s, 1447 tokens 4.10 -> 2.96 s; Qwen4 Q6 on one card: 309 tokens 3.55 -> 1.56 s |
| Switch | `GGML_CUDA_EXPERT_SELECT=N`: largest batch that selects, default 4096, 0 = off |

## Cause

A prompt batch copied every expert tensor outside VRAM whole into the prefetch ring, ahead of the layer that needs it
(R173 P2b, R177). For a full ubatch that is right: it routes to 90-95% of the experts, and the copies overlap the compute.
A short batch pays for the same 37 GiB.

Measured with a temporary counter in a NemoChonk session at 256K, share of the bytes that a batch needs and that are not
in the expert caches:

| New tokens | ROCm0: routed / to fetch | ROCm1: routed / to fetch |
| ---: | ---: | ---: |
| 300 | 68% / 48% | 52% / 41% |
| 706 | 77% / 57% | 61% / 51% |
| 1359 | 82% / 61% | 69% / 58% |
| 1978 | 87% / 65% | 74% / 64% |
| 4710 | 90% / 69% | 83% / 72% |
| 8192 | 95% / 75% | 90% / 80% |

## Change

For a short batch the layer waits for its routing, then builds a plan per expert: fetch over PCIe, copy from the cache
inside VRAM, or absent. The ring slot keeps the layout of the whole tensor, so the matmul and the warm-up of the caches are
unchanged. Three details matter:

- The plan is made once per layer, before its first tensor. The warm-up of that tensor changes the state that the caches of
  a layer share, while the other caches still hold what the old state says.
- The matmul kernels read the last row of an expert up to the row padding, which is the start of the next expert. An absent
  expert gets those bytes zeroed; bytes of another tensor could be a NaN there.
- A full ubatch of a long prompt keeps the old path. The backend takes the largest round batch seen so far as full.

If more than 90% of the experts would be fetched, the tensors are copied whole.

## Results

`build_logs/nemochonk/seltest.py`: one server per arm, the same turns, seconds for the prompt part.

| NemoChonk, 256K plan | whole | selected | | Qwen4 Q6, one card (ROCm0, x4) | whole | selected |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 305 | 3.99 | **1.87** | | 47 | 3.55 | **1.02** |
| 721 | 4.02 | **2.37** | | 309 | 3.55 | **1.56** |
| 1447 | 4.10 | **2.96** | | 734 | 3.63 | **2.00** |
| 1910 | 4.12 | **3.11** | | 1496 | 3.79 | **2.46** |
| 3378 | 4.31 | 3.99 | | 3816 | 4.20 | **3.33** |
| 5012 | 4.49 | 4.54 | | | | |

The gain ends near 4000 tokens, hence the default.

Agent sessions, NemoChonk: the median wait for the first word went from 4.19 to 2.58 s at 128K and from 4.35 to 2.73 s at
256K. The work after the first read went from 362 to 330 s and from 373 to 375 s: most of it is writing at 37-42 t/s, and the
answers are not of the same length in two runs. The 256K row was measured before the last change of the rule for full
batches, which makes its one read of 2,052 tokens about 0.5 s slower than now.

## Checks

- Tokens and logprobs of the selected arm equal the reference bit for bit in all 25 requests of three comparisons (two
  NemoChonk, one Qwen4 Q6).
- A second run of the **old** path differed from the first one in 7 of 9 requests (from 2e-4 in a logprob on). Repeated
  NemoChonk runs did that before (R177 section 4g, memory errors of this machine are the likely reason), so one different
  answer between two sessions proves nothing about a change.
- Quality gate ROCm 12/12. Its models keep all experts in VRAM, so it only shows that nothing else changed. It ran before the
  rule for full batches was refined; the copies and kernels are the same.

## Next

1. The first tokens after a turn still decode at 25-30 t/s when the answer is short: the caches are cold (R177 4f). Part of it
   was a hole in the arena, fixed in [R182](R182_arena_rows_after_a_turn.md).
2. Batches of up to 256 tokens take the decode path at ~8 ms per token; above ~200 tokens the selection is now faster.
3. The Vulkan tier copies whole tensors too.
