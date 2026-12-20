# Deferred work

Everything this fork has looked at and consciously put off: what it is, why it waits, where the
measurement that produced it lives, and what would close it. It is not a wish list - every entry
was reached in a measurement or a review, so each one names its note.

Rules: add an entry when you defer something instead of leaving it in a note's "Next" list; delete
the entry when the work lands or is rejected, and say so in the note it points to. Keep the date of
the last check.

Last reviewed: 2026-12-20 (the undervolt row removed: the user dropped the undervolt, and at stock the Qwen3.8 ROCm texts are stable, R173 §3u).

## 1. Needs hardware that is not here

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **R1: the README tables on the second machine** (one card, 32 GB, where the one-card MTP rule was measured) | that machine is not set up | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5 | `build_logs/d165-decode/readme_run.ps1` on it, plain and MTP |
| **R2: RPC over 2.5 GbE** - round trips and bytes per decode token, MTP over RPC, and what upstream changed in `ggml-rpc` since the fork's rpc-vulkan work | needs both machines | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5, [rpc-vulkan/](docs/research/rpc-vulkan/) | a paired run with the second machine as the RPC server |
| **Prefill without the x4 lane** | one card is stuck at PCIe 4.0 x4 until the CPU or the board is replaced; the README keeps the old x8 numbers in brackets | [README](README.md) machine section | re-run the README lanes after the swap |

## 2. ROCm and the 12-12...12-15 Vulkan work

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **ROCm VRAM outside the ggml buffers on Windows** - about 230 MB per card more than Vulkan (the HIP runtime, the pool, a block kept by the PAL resource cache), so Vulkan's full Q6 two-card plan does not fit and its 64K prompts stay ~14% behind | user decision of 2026-12-19: this is the Windows allocator, Linux handles it better, so no time goes into chasing Vulkan where it is the cause | [R173](docs/research/experiments/R173_rocm_feature_parity.md) §3l, §3n | the full Q6 plan on a Linux ROCm build, or a HIP runtime that returns freed VRAM |

Everything else was closed on 2026-12-16 in [R173](docs/research/experiments/R173_rocm_feature_parity.md) -
the D170 router-fusion history dependence (fixed by staging, §3c), the keepalive window (no effect on HIP, §3d),
the wide verify batches (the default is right on HIP, §3d) and the quality gate (passes, §3e). The ROCm memory
tiers are active work of R173, not deferred.

## 3. Vulkan, deferred on purpose

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **G2: small-K mat-vec (upstream #34261)** | covers `ffn_down_exps` only (K = 512), ceiling about +1%, and it changes the reduction order, so it is not bit-exact | [D165](docs/research/experiments/D165_decode_research_plan.md) §8.17 | the port plus the D163 KLD gate |
| **S2: DFlash2 drafting** - upstream #33695 is 1.35x on Qwen4 (code 199 -> 428 tok/s) and a 0.4B qwen4exp drafter exists as GGUF | the fork removed DFlash in September (the old drafter was 1.06 GiB); on 2x16 GB the VRAM has to come from somewhere | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 4 | watch upstream; measure only with a VRAM plan that fits next to MTP |
| **Replay rollback for `qwen35moe`** | only `qwen4exp` and `qwen35` have it; the MoE graph of that branch was never measured here | [D169](docs/research/experiments/D169_ngram_v2.md) §14 | the same three checks as §14: PPL digits, S1 speed, texts |
| **`-np` > 1 on the dense model** | with more than one slot ngram-v2 keeps the host checkpoint by design; the speed and the text comparison there exist for Qwen4 only | [D169](docs/research/experiments/D169_ngram_v2.md) §13 | `np2.py` with `D169_MODEL` set to Qwen3.8 |
| **One-card plans with experts in RAM or on disk** | ngram-v2 and MTP were not measured there with the current defaults; the scripts turn the drafts off without MTP for a measured reason | [D169](docs/research/experiments/D169_ngram_v2.md) §12, [D160](docs/research/experiments/D160_prompt_cache_disk_and_single_gpu.md) | `serve.ps1 q6 -Devices Vulkan0` lanes with answers checked |
| **Honest ubatch 4096 on Q6** | the old attempt predates the two-card planner of D168 | [D168](docs/research/experiments/D168_two_card_planner.md) | an L3 pair at ub 1024 and 4096 under the current plan |
| **`-ts 22,20` at 4658 t/s** | an old number from before the planner; never reproduced on the current build | [D168](docs/research/experiments/D168_two_card_planner.md) | one L3 run with the fixed split |
| **The QSA pool mask in the compute buffer** - `[n_pool, n_ubatch]` f16, alive for the whole graph: 256 MiB at 131K, 320 MiB at 160K (ub 4096) | the one-card plan now prices it (V174 fix 6); removing it needs a per-token visible-pool count in the indexer op on CPU, Vulkan and ROCm | [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §7.6 | the op change plus `test-backend-ops` and the answers check, then drop the 128K term of the plan |
| **Compute buffers past ~2 GiB split again** (160K at ub 4096: 1852 + 480 MiB) | this driver allows about 2 GiB per allocation; below that V174 fix 4 keeps one chunk | [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §7.6 | measure the fragmentation at 160K-200K with `GGML_ALLOC_TRACE_MIB`; act only if it costs VRAM |
| **One-card plan on 32 GB RAM: the host side** (V174 §8.4 fixes 5 and 7) - the plan pins `0.44 * RAM` for experts and KV only; the host compute buffer, the disk ring and the staging (~0.8-1.0 GB) come on top, and a failed host import falls back to the BAR | since V174 §9 a shortage there fails one request instead of the process, and the prompt buffers are no longer imported again every turn; not reproduced on this 64 GB PC | [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §8.3, §9.4 | the reporter's log of a new failure B, or a run with the RAM limited; then subtract those buffers from `pinCap` |
| **Reserve ladder and VRAM margin with `others`** (V174 §8.4 fixes 4 and 6) - retry a failed prompt reserve at a smaller ubatch; grow the one-card margin with what other processes hold | with the prompt buffer kept (V174 §9.4 fix 1) nothing allocates it after load, so failure A has no path left on the one-card plan | [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §8.4, §9.2 | a new report of failure A with the current plan |

## 4. Quality questions left open

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **q4_0 KV on the dense model** | the one-card + MTP plan falls back to it at 49K, and only f16, f8 and q8_0 were measured | [D171](docs/research/experiments/D171_quality_recheck.md), [README](README.md) quality table | one KLD column at `-ctk q4_0` |
| **Mixed languages in answers** | users report single words from another language; sampled Russian answers mix Chinese as often as upstream's, which is as far as the check went | [D166](docs/research/experiments/D166_quality_all_modes.md) | a prompt set with a per-token language check against upstream |
| **Run-to-run near-tie divergence** | two instances, one of them 14% slower on a copy task; re-anchoring was ruled out, the cause is not found | [D167](docs/research/experiments/D167_output_layer_f32_accumulation.md), [D169](docs/research/experiments/D169_ngram_v2.md) §13 | catch it with `LLAMA_NGRAM_V2_TRACE=1` and a logprob dump in the same session |
| **Why only the second card slowed after a keepalive restart** | GPU clocks cannot be read here without disturbing decode (the engine counters halve it) | [D169](docs/research/experiments/D169_ngram_v2.md) §10 | a clock trace that does not touch the decode loop |

## 5. Scripts, build and housekeeping

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **`serve.sh` on real Linux** | only its awk plan was exercised, through Git bash on Windows | [serve.sh](serve.sh), `build_logs/d169-ngram/serve_awk_test.sh` | one dry run and one start on a Linux box |
| **The retained BLAS path** | kept in the build system, disabled in every profile, never reviewed | [AGENTS.md](AGENTS.md), [docs/SUPPORTED_BACKENDS.md](docs/SUPPORTED_BACKENDS.md) | decide: review and enable, or remove |
| **Q3_K_S at 2000 prompt tok/s** | a model-scoped objective of the Q3 research lane, not a Q4 baseline claim | [AGENTS.md](AGENTS.md) performance policy, [QWEN_SPEED_RESEARCH.md](QWEN_SPEED_RESEARCH.md) | either reach it on that lane or close the lane |
| **bench2 cannot run ngram + MTP together** | autotune maps the combined modes to `none` or `mtp`, so its numbers miss the drafts | [GUI2.md](GUI2.md), `gui2/core/bench.py` | teach bench2 the combined spec types, or measure those lanes through the server |
