# Deferred work

Everything this fork has looked at and consciously put off: what it is, why it waits, where the
measurement that produced it lives, and what would close it. It is not a wish list - every entry
was reached in a measurement or a review, so each one names its note.

Rules: add an entry when you defer something instead of leaving it in a note's "Next" list; delete
the entry when the work lands or is rejected, and say so in the note it points to. Keep the date of
the last check.

Last reviewed: 2026-12-27, when the open items of R183-R202 were collected in the first section. On 2026-12-20 the user asked for every item to be done: §3 and §4 are empty now,
DFlash2 was rejected (it needs extra VRAM) and the BLAS backend removed. What is left needs the second machine
(§1), a Linux ROCm build (§2) or a Linux box (§5). Earlier the same day the undervolt row was removed (the user
dropped the undervolt; at stock the Qwen3.8 ROCm texts are stable, R173 §3u).

## Next on ROCm (2026-12-27)

Work is paused after [R202](docs/research/experiments/R202_halves_and_three_bugs.md). The user's focus is writing speed of the current models; no benchmark above
L3 with one run until the speed goals are reached. Gains are estimates unless a note measured them.

### Writing speed, in this order

| # | What | Expected | Read |
| --- | --- | --- | --- |
| 1 | **Halves of the output matrix without a copy** - the second card keeps only its half, the rare batches of more than 8 tokens join the two parts of the logits. Frees 408 MiB on the second card with NemoChonk, 260 with Qwen4 Q4. The first card needs its half all the same, and at 475K and with Q6 it is full, so a layer has to move to the second card there. Check first whether the layers can be split that way | halves for Qwen4 at 475K and for Q6, where writing gained 8-14% on Q4; more cached experts for NemoChonk | [R201](docs/research/experiments/R201_output_halves.md) §4, [R202](docs/research/experiments/R202_halves_and_three_bugs.md) §6 |
| 2 | **The first draft step and the target graph behind a gate.** The target only when it surely comes: a graph that ran for nothing spoils the recurrent state | up to -0.3 ms of a 10.8 ms round | [R200](docs/research/experiments/R200_no_idle_device.md) §7 |
| 3 | **A shorter first ngram draft for Qwen3.8 with MTP.** In L3 341 of 517 proposed tokens did not fit | not estimated | [R201](docs/research/experiments/R201_output_halves.md) §7 |
| 4 | **Missing experts of Qwen4 on the CPU** on one card, as NemoChonk does | 7.5 of 20 ms of a target pass are missing experts; 50 us each on the CPU, 152 over the link | [R198](docs/research/experiments/R198_expert_pool.md) §5 |
| 5 | **Both cards on every layer of Qwen4**, only the large matrices split. A large job | -2 to -2.5 ms per round | [R199](docs/research/experiments/R199_decode_kernels.md) §6 |
| 6 | One kernel for the convolution before the linear attention of NemoChonk, now 6 launches per layer | about 2% | [R189](docs/research/experiments/R189_nemochonk_small_ops.md) |
| 7 | The first layer of Qwen4 still runs its experts the old way | not estimated | [R199](docs/research/experiments/R199_decode_kernels.md) §6 |
| 8 | One compute buffer for all graph slots of NemoChonk | up to 0.6 GB more cached experts with MTP | [R184](docs/research/experiments/R184_nemochonk_mtp.md) |

### Reading speed and waiting

| What | Read |
| --- | --- |
| Qwen3.8: the feed-forward block of a prompt as one group kernel, without the detour of its results through VRAM | [R197](docs/research/experiments/R197_dense_prompt_kernels.md) §7 |
| NemoChonk: about 170 ms per request outside the graphs, a third of the time for prompts under 300 tokens | [R195](docs/research/experiments/R195_nemochonk_short_prompts.md) §7 |
| NemoChonk: the early transfer of experts, 7% at 8192 tokens. Off, because 8 of about 280 long prompts gave other probabilities; the cause is open | [R196](docs/research/experiments/R196_one_card_long_prompts.md) §6 |
| NemoChonk reads 1024 tokens in 3.9 s with the settings of the README lane and in 0.9 s with the `serve` plan | [R197](docs/research/experiments/R197_dense_prompt_kernels.md) §7 |
| Muse at 475K reads the last 1,000-1,800 tokens of a long answer again in the next request | [R190](docs/research/experiments/R190_muse_glimmer.md) §7 |
| Qwen4 writes slowly under a JSON schema (58 t/s when it was measured): the grammar rejects many first choices | [R183](docs/research/experiments/R183_side_requests.md) |

### Errors and limits

| What | Read |
| --- | --- |
| Muse answers a chat request with a GBNF grammar with HTTP 500 | [R202](docs/research/experiments/R202_halves_and_three_bugs.md) §6 |
| An exchange between the cards that takes more than 1 s stops the server | [R191](docs/research/experiments/R191_two_cards_one_layer.md) |
| Q6 on one card cannot keep all experts in RAM: HIP on Windows fails near 24 GiB of pinned memory per process | [R198](docs/research/experiments/R198_expert_pool.md) |
| The gate does not cover the halves under `LLAMA_TP=1` (Qwen3.8, Muse); they were compared by hand | [R202](docs/research/experiments/R202_halves_and_three_bugs.md) §5 |

### Measurements that wait

| What | When |
| --- | --- |
| The agent sessions of the README, older than R195-R202 | when the speed goals are reached, or on command |
| The full BetterBench, 20 passes ([R193](docs/research/experiments/R193_external_tests.md)) | last, only on command |
| Qwen3.8-Flash-Next on these cards | an idea for later, nothing was run |

## 1. Needs hardware that is not here

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **R1: the README tables on the second machine** (one card, 32 GB, where the one-card MTP rule was measured), with the one-card plan's host side on 32 GB (V174 fix 5: the host compute buffer, the disk ring and the staging come off `pinCap`, and on 32 GB the plans move one or two layers from RAM to disk; made on 2026-12-20, not run there) | that machine is not set up | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5, [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §10.4 | `build_logs/d165-decode/readme_run.ps1` on it, plain and MTP, at 98K and 131K |
| **R2: RPC over 2.5 GbE** - round trips and bytes per decode token, MTP over RPC, and what upstream changed in `ggml-rpc` since the fork's rpc-vulkan work | needs both machines | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5, [rpc-vulkan/](docs/research/rpc-vulkan/) | a paired run with the second machine as the RPC server |
| **Prefill without the x4 lane** | one card is stuck at PCIe 4.0 x4 until the CPU or the board is replaced; RESULTS.md keeps the old x8 numbers in brackets | [RESULTS](docs/RESULTS.md#current-tables) machine note | re-run the README lanes after the swap |

## 2. ROCm and the 12-12...12-15 Vulkan work

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **ROCm VRAM outside the ggml buffers on Windows** - about 230 MB per card more than Vulkan (the HIP runtime, the pool, a block kept by the PAL resource cache), so Vulkan's full Q6 two-card plan does not fit and its 64K prompts stay ~14% behind | user decision of 2026-12-19: this is the Windows allocator, Linux handles it better, so no time goes into chasing Vulkan where it is the cause | [R173](docs/research/experiments/R173_rocm_feature_parity.md) §3l, §3n | the full Q6 plan on a Linux ROCm build, or a HIP runtime that returns freed VRAM |

Everything else was closed on 2026-12-16 in [R173](docs/research/experiments/R173_rocm_feature_parity.md) -
the D170 router-fusion history dependence (fixed by staging, §3c), the keepalive window (no effect on HIP, §3d),
the wide verify batches (the default is right on HIP, §3d) and the quality gate (passes, §3e). The ROCm memory
tiers are active work of R173, not deferred.

## 3. Vulkan, deferred on purpose

All Vulkan work is paused since 2026-12-23 by user decision (AGENTS.md, "Current focus").

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **Expert selection for short prompts** - load only the experts a batch needs, as ROCm does | Vulkan is paused | [R179](docs/research/experiments/R179_expert_selection.md) | a port, bit-identical in `seltest.py`, with the first-word times of one-card Qwen4 Q6 |
| **Cell ranges instead of the attention mask** - two numbers per row, for Qwen3.8 and other dense models | Vulkan is paused | [R190](docs/research/experiments/R190_muse_glimmer.md) §4 | the I32 mask in the flash attention shaders and in `supports_op`, the `range=` cases of `test-backend-ops`, a Qwen3.8 prompt at 128K |

Closed on 2026-12-20: G2 ported, bit-exact here and no speed change (D165 §8.17);
replay rollback for `qwen35moe` dropped, the fork has no such model (D169 §14); `-np 2` on the dense model
measured (D169 §15); the one-card drafter lanes measured and `-Mtp` kept on one card where it puts no layer
on disk (D169 §16); ub 4096 on Q6 rejected and `-ts 22,20` is the plan's own pick now (D168, 2026-12-20);
the QSA pool mask replaced by a range, which also closes the split compute buffers past 2 GiB, the reserve
ladder, the margin with other processes and the BAR fallback of the host compute buffer (V174 §10). The host
side of the one-card plan on 32 GB is made and waits for that machine (§1, R1).

## 4. Quality questions left open

Nothing is deferred here. Closed on 2026-12-20: q4_0 KV on the dense model measured (KLD 0.0057, a fallback
only; [D171](docs/research/experiments/D171_quality_recheck.md) §5); mixed languages checked per token against
upstream, equal for Qwen4 and Qwen3.8 ([D166](docs/research/experiments/D166_quality_all_modes.md) Block E);
the run-to-run near-tie divergence not reproduced in 16 instances, plain and ngram-v2 + MTP
([D169](docs/research/experiments/D169_ngram_v2.md) §13); the keepalive slowdown traced to a lower graphics
clock on the output card ([D169](docs/research/experiments/D169_ngram_v2.md) §10).

## 5. Scripts, build and housekeeping

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **`serve.sh` on real Linux** | only its awk plan was exercised, through Git bash on Windows (`build_logs/deferred-1220/test_serve_plan.sh`: the one-card plans with and without `-Mtp`, 64 and 32 GB); there is no Linux machine, and the WSL on this PC has no distribution (the user asked on 2026-12-20 to remove it). It has no expert arena for one ROCm card either ([R180](docs/research/experiments/R180_one_card_expert_arena.md)) | [serve.sh](serve.sh), `build_logs/d169-ngram/serve_awk_test.sh` | one dry run and one start on a Linux box |

Closed on 2026-12-20: the Q3_K_S lane and its 2000 t/s objective, by user decision
([QWEN_SPEED_RESEARCH.md](QWEN_SPEED_RESEARCH.md)); bench2 runs `ngram-v2` and `ngram-v2-mtp` now
([GUI2.md](GUI2.md)); the CPU BLAS backend was removed rather than tested
([SUPPORTED_BACKENDS](docs/SUPPORTED_BACKENDS.md)).
