# D154: refresh of all published results after D151-D153 (2026-12-06)

Code: `6ef820f59` + uncommitted D153 (offloaded expert upload). Builds `build-vulkan-gcc16`, `build-rocm102`.
Driver: `build_logs/d154-refresh/run_all.ps1` (summary in `summary.log`). One run per point, no game in the
background. L1-L3 rows use `build_logs/d147-iq4xs/answers_generic.py`: one server for L1-L3 after a warm-up
shot, then 6 fixed questions. All 13 answer runs passed (78/78).

## Qwen4-35B-A3B Q4 (KV f16), prompt / decode, acceptance

| Backend | Spec | L1 | L2 | L3 |
|---|---|---|---|---|
| Vulkan | none | 4831 / 91.4 | 5285 / 90.2 | 5119 / 84.3 |
| Vulkan | MTP n1 | 4543 / 108.7 (60/67) | 5129 / 106.0 (114/140) | 4917 / 102.4 (115/140) |
| Vulkan | MTP n2 | 4517 / 107.9 (69/115) | 5149 / 109.9 (142/224) | 5038 / 109.1 (145/219) |
| ROCm | none | 4723 / 82.6 | 4596 / 80.7 | 4450 / 77.4 |
| ROCm | MTP n2 | 4626 / 108.0 (71/111) | 4696 / 109.1 (143/223) | 4574 / 106.5 (143/222) |

Same runner as the upstream rows (`qm_run.ps1`, single level, no warm-up shot), Vulkan: L1 5129/93.5,
L3 4801/84.1, L3 MTP n2 4785/102.5 (137/235), L3 MTP n1 4816/100.4 (111/144). The warm-server MTP rows have
higher acceptance (66% vs 58% at L3), which explains 109 vs 102.5 tok/s.

ROCm MTP n2 L3 went from 3344/68.5 (2026-12-04) to 4574/106.5. ROCm none L3 from 3284/57.5 to 4450/77.4.

## Long context (KV f8, `qm_run -Level 3,4,5`)

| | L3 | L4 | L5 |
|---|---|---|---|
| Vulkan | 4615 / 85.3 | 4777 / 80.2 | 4013 / 72.1 |
| ROCm | 4586 / 78.9 | 4462 / 77.1 | 4107 / 69.5 |

2026-12-05: Vulkan L4 4234, L5 3711; ROCm 4666 / 4533 / 4105.

## Q6 hybrid (KV f8), answers 6/6 each

- Vulkan, all on GPU, `LLAMA_NO_INPUT_OFFLOAD=1`: 4489/89.1, 4801/80.4, 4748/81.8.
- ROCm `-ts 19,23 -ot blk\.38\.ffn_.*_exps=CPU --no-mmap`: 2441/73.5, 2660/72.8, 2655/70.8. Late layer on
  the second card, x4 slot.
- ROCm `-ts 20,22 -ot blk\.0\.ffn_.*_exps=CPU --no-mmap`: **3984/74.8, 4051/73.3, 3956/70.9**. First layer
  on the x16 card; this is the new recipe (L3 was 2316/69.5 with `blk.39`).
  - With `GGML_SCHED_MOE_FULL_COPY_FIRST=1`: 3886 / 3941 / 3855. The partial copy stays the default on the
    first GPU.

## Qwen3.8-27B control (KV f8, profiles as in PERFORMANCE.md)

| Backend | Spec | L1 | L2 | L3 |
|---|---|---|---|---|
| ROCm | none | 1996 / 30.9 | 1911 / 29.7 | 1654 / 28.1 |
| ROCm | MTP n3 | 1833 / 61.5 (84/129) | 1878 / 51.1 (154/299) | 1615 / 54.0 (165/269) |
| Vulkan | none | 1795 / 32.6 | 1723 / 30.4 | 1498 / 27.6 |
| Vulkan | MTP n3 | 1799 / 46.8 (75/153) | 1823 / 52.4 (168/261) | 1590 / 51.5 (174/243) |

- Prompt is within -1..+2% of 2026-12-02/03. Decode: ROCm +7..9%, Vulkan +3%.
- The earlier "1923 vs 1843" Vulkan L1 observation was a `qm_run` run with KV f16. It is a different lane
  from the published f8 table, and the gain there was +4%.

Not re-measured: single card (`-ncmoe`, needs approval for single-GPU runs), upstream (kept from 2026-12-04).
