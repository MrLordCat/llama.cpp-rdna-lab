# Deferred work

Everything this fork has looked at and consciously put off: what it is, why it waits, where the
measurement that produced it lives, and what would close it. It is not a wish list - every entry
was reached in a measurement or a review, so each one names its note.

Rules: add an entry when you defer something instead of leaving it in a note's "Next" list; delete
the entry when the work lands or is rejected, and say so in the note it points to. Keep the date of
the last check.

Last reviewed: 2026-12-28. On 2026-12-27 the open items of R183-R202 were collected in the first section. On 2026-12-20 the user asked for every item to be done: §3 and §4 are empty now,
DFlash2 was rejected (it needs extra VRAM) and the BLAS backend removed. What is left needs the second machine
(§1), a Linux ROCm build (§2) or a Linux box (§5). Earlier the same day the undervolt row was removed (the user
dropped the undervolt; at stock the Qwen3.8 ROCm texts are stable, R173 §3u).

## Next on ROCm (2026-12-27)

The last finished work is [R216](docs/research/experiments/R216_drafts_by_groups_in_the_server.md) to [R228](docs/research/experiments/R228_check_beside_the_next_draft.md) (Qwen3.8 on one card with its KV in RAM; [R229](docs/research/experiments/R229_answers_read_again.md) ends the second reading of answers in a chat, [R225](docs/research/experiments/R225_shared_draws.md) also changes how every model draws its tokens, [R226](docs/research/experiments/R226_thinking_with_tools.md) keeps thinking on with tools), [R210](docs/research/experiments/R210_one_card_475k.md) (one card with 475K of context), [R207](docs/research/experiments/R207_mtp_at_475k.md) (MTP for Qwen4 at 475K), [R208](docs/research/experiments/R208_prompt_lengths.md) and [R209](docs/research/experiments/R209_nemochonk_4k_to_8k.md) (prompts of 2-8K tokens); [R204](docs/research/experiments/R204_short_ngram_drafts.md) (shorter ngram drafts) and [R205](docs/research/experiments/R205_qwen4_both_cards_measured.md) (both cards on every layer of Qwen4) were rejected. The user's focus is writing speed of the current models; no benchmark above
L3 with one run until the speed goals are reached. Gains are estimates unless a note measured them.

### Writing speed, in this order

| # | What | Expected | Read |
| --- | --- | --- | --- |
| 0 | **Qwen3.8 on one card past 100K.** Put off by the user, 2026-12-30: Qwen rests for now. Close to what drafts on groups can give, see [R227](docs/research/experiments/R227_errors_of_drafts_on_groups.md): finer groups and fewer rounding errors bring 0-5%. The check beside the next draft is done ([R228](docs/research/experiments/R228_check_beside_the_next_draft.md)). a) Something beside the launch of a check (12-20 ms per round): needs a second host thread. b) MTP drafts of a varying length inside a draft: needs one kept graph per width. c) Kernels for 32 to 64 rows: up to 60K tokens the card needs longer for 49 rows than the link, 138 against 128 ms (150 before R222). Wider passes on groups are closed: 2% with a perfect rule | a) 3% behind 250K, 6% behind 62K at most; b) 2-3%; c) up to 7% of a check behind 60K. Today, thinking with the recommended sampling, 27-36 t/s behind 62K and 18-29 behind 250K | [R224](docs/research/experiments/R224_draft_passes.md) §6, [R221](docs/research/experiments/R221_packed_kv.md) §4, §7, [R220](docs/research/experiments/R220_kv_in_pieces.md) §7, [R216](docs/research/experiments/R216_drafts_by_groups_in_the_server.md) §7 |
| 1 | **The first draft step and the target graph behind a gate.** The target only when it surely comes: a graph that ran for nothing spoils the recurrent state | up to -0.3 ms of a 10.8 ms round | [R200](docs/research/experiments/R200_no_idle_device.md) §7 |
| 2 | **Missing experts of Qwen4 on the CPU** on one card, as NemoChonk does | 7.5 of 20 ms of a target pass are missing experts; 50 us each on the CPU, 152 over the link. Prompts: a third less time at 2K tokens, half at 300-1,000 (estimates) | [R198](docs/research/experiments/R198_expert_pool.md) §5, [R208](docs/research/experiments/R208_prompt_lengths.md) §7 |
| 3 | One kernel for the convolution before the linear attention of NemoChonk, 4 launches per layer since [R234](docs/research/experiments/R234_matrices_of_linear_attention_in_one_launch.md) | about 1% | [R189](docs/research/experiments/R189_nemochonk_small_ops.md) |
| 4 | The first layer of Qwen4 still runs its experts the old way | not estimated | [R199](docs/research/experiments/R199_decode_kernels.md) §6 |
| 5 | **Muse Glimmer: leave weights unread that matter little for a token.** 14% of the bytes at the noise of the kernels, 23% at twice the error. Every weight would be stored in two planes, with new kernels for prompts, checks and writing and a step per layer that picks the rows. Not worth it unless the picking gets nearly free | at most 3 of 22 ms per token | [R236](docs/research/experiments/R236_muse_reads_less.md) §2 |
| 6 | One compute buffer for all graph slots of NemoChonk | up to 0.6 GB more cached experts with MTP | [R184](docs/research/experiments/R184_nemochonk_mtp.md) |

### Reading speed and waiting

| What | Read |
| --- | --- |
| Qwen4 on one card: a prompt of 4K is read 22% slower than by Strata (43% before R208), of 2K 47% slower than by mofumofu, level at 16K. The transfer of the experts sets the time; item 2 above would shorten it | [R208](docs/research/experiments/R208_prompt_lengths.md) §7 |
| Qwen4 on one card: a short prompt takes the space of a full batch from the expert pool, about 875 experts. By calculation 0.07 of 0.83 s at 2K tokens | [R208](docs/research/experiments/R208_prompt_lengths.md) §7 |
| NemoChonk: the time of a request outside the graphs. 50 ms per turn are gone (R238); left are about 50 ms before the first graph and behind the last token, 7 ms for reading the checkpoint back, 10 ms of the first draft and a pass of its own for the last four tokens | [R238](docs/research/experiments/R238_short_requests.md) "Next" |
| NemoChonk: the early transfer of experts, 9% at 8192 tokens and 14% at 6000 on the board since 2026-12-27. Off, because 8 of about 280 long prompts gave other probabilities. A bug fixed in R203 may be the cause; with it fixed 0 of 125 differ, and 0 of 124 more in R242, but the same test finds nothing without the fix either. Closes with a run that shows the error first; the user put that search at the end of the NemoChonk work. `GGML_CUDA_EXPERT_PREFETCH_EARLY=1` turns the transfer on; since R242 it gives 4 to 9% at 9K to 20K tokens and -2 to 3% from 30K on. Since R240 the link is the longest part of most layers of a long prompt, so leaving out what is cached counts more | [R240](docs/research/experiments/R240_nemochonk_early_experts_and_ring.md) "Next", [R203](docs/research/experiments/R203_halves_without_a_copy.md) §5, [R196](docs/research/experiments/R196_one_card_long_prompts.md) §6 |
| **One wrong check, seen once.** Qwen3.8 on one card, 2026-12-29: the first check behind a prompt of 32K that had just been read chose another token than in every later run. 81 repeats at that depth did not show it. Either a rare race of the KV in RAM or a memory error of this machine. Not to be hunted; if it comes again, run `build_logs/r224-draft-passes/flip3.py` with `GGML_CUDA_KV_PACK=0` and `GGML_CUDA_KV_STREAM=0` | [R224](docs/research/experiments/R224_draft_passes.md) §5 |
| The first prompt after a start takes 0.6-0.8 s longer than the next one: the kernels of the prompt path are loaded into each card at their first use, one card after the other. They could be loaded by a thread while the weights are read. Check that this is safe next to the uploads first | [R219](docs/research/experiments/R219_faster_perplexity.md) §6 |
| **The wait after a client clears old tool results**, 20 s for 25K tokens with Qwen3.8 on one card, 3 s with Qwen4 on two. The tokens behind the change are new for the model, and they are read near the limit of the kernels. The server could put the old results back while the context has room (matched by the messages in front, `tool_call_id` and the messages behind) and clear for real at about 70%. Not wanted by the user, 2026-12-30: the model would see what the client took out, and the client's token count would not fall | [R229](docs/research/experiments/R229_answers_read_again.md) §4 |
| `llama-perplexity -ub 1` (the decode check of the gate, 13-20 s) still runs the two cards in turns | [R219](docs/research/experiments/R219_faster_perplexity.md) §6 |
| Muse at 475K reads the last 1,000-1,800 tokens of a long answer again in the next request. Not seen in the session of 2026-12-30, where the client sent the thinking back (24 tokens in all); without that it was not tried again | [R190](docs/research/experiments/R190_muse_glimmer.md) §7, [R231](docs/research/experiments/R231_as_a_user.md) |
| **Qwen3.8 ends its answer inside the thinking when it is asked about its own chat format** without a file: it quotes a token and writes the real end token. The end token could be forbidden while the model thinks (the server knows where the thinking ends). `logit_bias` on `<\|im_start\|>` did not help. Qwen rests | [R232](docs/research/experiments/R232_text_stays_text.md) §5 |
| Requests with an image or audio still turn strings such as `<\|im_end\|>` in messages into tokens: `mtmd_tokenize()` would have to take the plain ranges | [R232](docs/research/experiments/R232_text_stays_text.md) §5 |
| Qwen4 writes slowly under a JSON schema (58 t/s when it was measured): the grammar rejects many first choices | [R183](docs/research/experiments/R183_side_requests.md) |

### Errors and limits

| What | Read |
| --- | --- |
| Muse answers a chat request with a GBNF grammar with HTTP 500 | [R202](docs/research/experiments/R202_halves_and_three_bugs.md) §6 |
| **`llama-bench` stops on Muse Glimmer with "the two devices lost each other"**, 4 of 4 full sets, after 6-10 new contexts. The server, with one context, did not stop in 14 runs | [R206](docs/research/experiments/R206_tests_again.md) §6 |
| NemoChonk gives wrong text (KLD 4.9 against upstream) without an arena: `GGML_CUDA_EXPERT_CACHE_SLOTS=32`, `GGML_CUDA_EXPERT_CPU_PROMPT=0`, batches of 2048. Not the kernel of R241, the ring of R240 or the resident experts of R196: the same without each. No plan of `serve.ps1` runs it like that, with an arena the same command gives 0.0012. The run takes one minute: `build_logs/nemochonk/kld.py`, log `r240-slots-noresident.log`. It was right on 2026-12-22 | [R241](docs/research/experiments/R241_nemochonk_expert_kernel_and_16k_batches.md) §6 |
| NemoChonk with MTP on two cards spills 235 MiB when the desktop holds next to nothing (54 MiB on 2026-12-29, 461 the day before): the plan of `serve.ps1` then gives 350-650 MiB more to the expert arenas and ends at 15,361 / 15,385 MiB. Answers are right, the speed was not compared. Since R247 it looks like pinned RAM instead: the growth is about the same on both cards and no memory leaves them. Open: the first card peaks at 15,449 MiB in an agent session, 28 above the budget of Windows, and the limit of the bench (800 MiB) counts pinned memory | [R217](docs/research/experiments/R217_looped_qwen4.md) §6 |
| **The CPU build crashes on models with IQ4 weights** (Qwen3.8 IQ4_XS): GCC for Windows puts a 32-byte AVX value on a stack that is only aligned to 16 bytes, in `ggml_gemv_iq4_nl_8x8_q8_0`. `--no-repack` avoids the kernel. The likely fix is the assembler flag `-muse-unaligned-vector-move` for this compiler, not tried. ROCm and Vulkan are not affected | [R226](docs/research/experiments/R226_thinking_with_tools.md) §4 |
| An exchange between the cards that takes more than 1 s stops the server | [R191](docs/research/experiments/R191_two_cards_one_layer.md) |
| The gate does not cover the halves under `LLAMA_TP=1` (Qwen3.8, Muse); they were compared by hand | [R202](docs/research/experiments/R202_halves_and_three_bugs.md) §5 |

### Measurements that wait

| What | When |
| --- | --- |
| The agent sessions of Qwen4 Q4 at 128K and of Qwen3.8 on one card with the server of R229; their rows of 2026-12-30 are from just before its last changes ([R231](docs/research/experiments/R231_as_a_user.md)) | on command, Qwen rests |
| The L3 table (`readme-*` lanes) runs at temperature 0.2 and top-p 0.9. It compares builds, so a change would cut the line to all older rows | only if the user wants it |
| The full BetterBench, 20 passes ([R193](docs/research/experiments/R193_external_tests.md)) | last, only on command |
| An agent session of Qwen4 with `-Loop 3` against plain MTP: does it save the 37% of tokens that it costs in speed ([R217](docs/research/experiments/R217_looped_qwen4.md)) | on command |
| Qwen3.8-Flash-Next on these cards | an idea for later, nothing was run |

## 1. Needs hardware that is not here

| What | Why it waits | Read | Closes with |
| --- | --- | --- | --- |
| **R1: the README tables on the second machine** (one card, 32 GB, where the one-card MTP rule was measured), with the one-card plan's host side on 32 GB (V174 fix 5: the host compute buffer, the disk ring and the staging come off `pinCap`, and on 32 GB the plans move one or two layers from RAM to disk; made on 2026-12-20, not run there) | that machine is not set up | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5, [V174](docs/research/experiments/V174_one_card_oom_external_report.md) §10.4 | `build_logs/d165-decode/readme_run.ps1` on it, plain and MTP, at 98K and 131K |
| **R2: RPC over 2.5 GbE** - round trips and bytes per decode token, MTP over RPC, and what upstream changed in `ggml-rpc` since the fork's rpc-vulkan work | needs both machines | [D165](docs/research/experiments/D165_decode_research_plan.md) §4 phase 5, [rpc-vulkan/](docs/research/rpc-vulkan/) | a paired run with the second machine as the RPC server |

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
| **No import of pinned memory past the buffer limit of the device** - five lines of [PR #3](https://github.com/MrLordCat/llama.cpp-rdna-lab/pull/3) in `vk_transfer.inc`: plain RAM instead of an error inside Vulkan | Vulkan is paused. The rest of the PR is merged; Looped-Qwen4 builds with Vulkan, it was not run there | [R217](docs/research/experiments/R217_looped_qwen4.md) §2 | a buffer above the limit on this machine, before and after, and `gate vulkan` |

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
