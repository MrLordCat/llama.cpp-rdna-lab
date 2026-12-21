# D166: quality of every serve mode after D165

Goal: check that the fork writes as well as upstream in every mode that `serve.ps1` ships, after the
D165 decode work and ngram-mod becoming the default. The modes are plain, ngram-mod, MTP and
ngram-mod + MTP, for every plan on 2 cards and on 1 card. Hard rule of the repo: no loss of
generation quality.

Machine: AM4, Ryzen 7 5800X3D, 64 GB DDR4, two RX 9070 XT. Vulkan1 is the x8 card without a display.
Vulkan0 is PCIe 4.0 x4 and holds the remote desktop (1.4 GB).

Blocks:
- **A**: reading prompts. KLD against upstream, the D163 method.
- **B**: the kernels of writing. KLD with ubatch 1 (decode), 3 and 4 (MTP n2/n3 verify) and 64 (ngram-mod verify).
- **C**: greedy texts in every mode and plan.
- **D**: language mixing in sampled Russian answers, fork against upstream.

ROCm was left out.

## Method

- Text: wikitext-2 test. Reference: upstream 59b716523, Vulkan, f16 KV, ubatch 1024, two cards. The fork
  runs on the same model file.
- Upstream checkout `../llama.cpp-upstream` (blobless clone, `build-vulkan`, gcc, `_WIN32_WINNT=0x0A00`
  for cpp-httplib). The per-batch scoring of the fork's `llama-perplexity` (D163) is ported to it by
  hand. Check: upstream Q6 ub512 against its ub1024 reference gives KLD 0.016440 and top-1 94.588%, the
  D163 numbers (0.0164, 94.59%).
- Upstream Q6 with f16 KV does not fit two cards next to the desktop. Its reference and its noise row
  keep the experts of layers 34-39 on the CPU (`-ot`). Upstream Qwen4 runs keep the PLE table on the
  CPU, as in D163.
- **A**: 3 x 16K tokens, b2048 / ub1024. Q6 also 1 x 32K. Noise floor: upstream ub512.
- **B**: 4 x 4K tokens, b4096, its own upstream reference (ub1024). Noise floor: upstream ub1, that is
  upstream's own decode against its own prefill.
- Serve plans are taken from `serve.ps1 -DryRun` (env and arguments, `plans/*.json`). The one-card MTP
  plans come from `serve_force_mtp.ps1`, because `serve.ps1` turns MTP off on one card.
- The plan rows of block A run b2048 with the plan's ubatch: `-b 8192` asks perplexity for an 8 GB
  pinned logits buffer. The one-card plans keep their b/ub 4096.
- Harness and logs: `build_logs/d166-quality/` (`run_ppl.ps1`, `matrix.ps1`, `ppl_sum.py`; texts:
  `texts.py`, `texts_sum.py`, `run_cd.ps1`).

## A bug found: D165 G5 broke prompt reading with ubatch > 1024

The first pass gave the one-card plans twice the KLD of D163:

| Run | KLD | top-1 | ln PPL ratio |
| --- | ---: | ---: | ---: |
| Q4 1 card (plan, ub 4096), before the fix | 0.035974 | 92.56% | +0.0103 |
| Q6 1 card (plan, ub 4096), before the fix | 0.036448 | 92.44% | +0.0114 |
| Q4 2 cards, all VRAM, f8, ub 4096, before the fix | 0.063454 | 90.78% | +0.0304 |
| Q4 1 card, plan with ub 1024 | 0.019761 | 94.10% | +0.0010 |
| Q4 1 card, plan, `GGML_VK_LI_GATHER_FUSE=0` | 0.019413 | 94.27% | +0.0013 |

Each escape hatch was tried on the Q4 one-card plan:
- `GGML_VK_ASYNC_HOST_INPUT=0`, KV in VRAM (`LLAMA_VK_KV_HOST_LAYERS=none`) and
  `GGML_VK_GRAPH_REPLAY=0`: bit-identical to the broken run.
- The G1 switches: 0.03585.
- Only the G5 switch fixed it.

**Cause.** With a ubatch larger than `LLAMA_QSA_CHUNK` (1024), the qwen4exp QSA prefill is chunked: one
indexer per 1024-token slice, and all of them read the same gathered keys (`p.pooled`). G5 skips the
GET_ROWS when its result has no other reader, but it checks only the graph it is given. Each slice adds
its own input views (pool mask, tail indices), so a scheduler split reaches its input limit (30) inside
the layer. The first slice can then sit in one graph with the GET_ROWS, and the other slices in the next
one. The GET_ROWS was skipped, and those slices scored stale keys.

The proof: after the fix the Q4 run is bit-identical to the run with the fusion off, so in these graphs
G5 had fused only slice indexers.

**Fix** (`ggml_vk_find_li_gather`): no fusion for an indexer whose query is a partial view of a larger
tensor, that is, a slice of the chunked prefill. Decode, MTP and ngram verify and every ubatch up to
1024 keep the fusion.

| Run (after the fix) | KLD | top-1 |
| --- | ---: | ---: |
| Q4 1 card, plan | 0.019413 (bit-identical to fusion off) | 94.27% |
| Q6 1 card, plan | 0.019437 | 94.19% |
| Q4 2 cards, f8, ub 4096 | 0.019417 | 94.33% |

Checks:
- `test-backend-ops -o LIGHTNING_INDEXER`: 300/300 on both cards.
- Speed: the prompt rate of the Q4 one-card perplexity run did not change (1297 t/s, against 1326 with
  the fusion off; perplexity includes the scoring).

Why D165 missed it:
- Its KLD checks ran at ub 1024 on two cards.
- Its text checks used prompts shorter than 1024 tokens.
- The README speed runs answer questions about 8K and 64K prompts and passed with the bug: the answers
  were still right.

Block C now has two long prompts for this reason.

Affected: every one-card `serve.ps1` plan for Qwen4 (b/ub 4096) and any user ubatch above 1024 with
Qwen4. The bug shipped in `473134a2c` (pushed with `1806a0479`). The two-card plans (ub 1024) and decode
were not affected.

**Longer prompts on one card** (one 32K chunk, the second half scored, after the fix; reference:
upstream f16 at 32K; one chunk leaves ΔPPL at about ±0.2%):

| Run | KLD | top-1 | ΔPPL |
| --- | ---: | ---: | ---: |
| Q6 1 card, plan | 0.01885 | 94.15% | -0.05% |
| Q6 2 cards, plan | 0.01928 (= f8, bit-identical) | 93.87% | +0.05% |
| Q4 1 card, plan | 0.01851 | 94.32% | +0.49% |
| Q4 2 cards, f8, all VRAM | 0.01960 | 94.00% | +0.48% |

## Block A: reading prompts (3 x 16K, after the fix)

KLD against the upstream reference; top-1 = same top token.

| Model | upstream ub512 | fork f16 | fork f8 | fork q8_0 | serve plans |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen4 Q6 | 0.01644 (94.59%) | 0.01902 (94.07%) | 0.01946 (94.22%) | 0.01919 | 2 cards = f8, bit-identical; 1 card 0.01944 |
| Qwen4 Q4 | 0.01589 (94.93%) | 0.01942 (94.17%) | 0.01981 (94.01%) | - | 1 card 0.01941 |
| Qwen3.8 Q4_K_M | 0.00067 (99.16%) | 0.00235 (97.42%) | 0.00467 (97.11%) | 0.00256 | see below |
| Qwen3.8 IQ4_XS | 0.00380 (98.20%) | - | - | - | 1 card f8 0.00841 (97.30%), q4_0 0.01039 (96.55%) |

- Qwen3.8 Q4_K_M:
  - f8 with the last 12 KV layers in f16 (the MTP plan's tail): 0.00309.
  - q4_0: 0.00850.
- Q6 at one 32K chunk: f16 0.01833, f8 0.01928.
- Repeats are bit-identical: Q4 f8 r1 = r2; Q6 f16 r2 = r3 = r4. The first Q6 run after the upstream
  runs differed in the 6th digit.

ΔPPL = PPL(Q) / the reference's own `Final estimate` - 1, as in D163:

| Model | upstream ub512 | fork f16 | fork f8 | others |
| --- | ---: | ---: | ---: | --- |
| Qwen4 Q6 | -0.03% | +0.05% | +0.26% | q8_0 +0.26%, 1 card -0.12%; 32K: f16 +0.04%, f8 +0.05% |
| Qwen4 Q4 | -0.01% | +0.24% | -0.06% | 1 card +0.05% |
| Qwen3.8 Q4_K_M | -0.02% | **+0.50%** | +0.97% | f8 + tail +0.38%, q8_0 +0.48%, q4_0 +1.20% |
| Qwen3.8 IQ4_XS | +0.08% | - | 1 card +0.62% | 1 card q4_0 +0.30% |

Qwen4 repeats D163 and D164 to the digit: Q6 f16 +0.05% and f8 +0.26%; Q4 f16 +0.24% and f8 -0.06%.
It sits where D163 put it: KLD 0.019-0.020 against upstream's own 0.016, with ΔPPL of both signs.

Qwen3.8 has lower KLD than Qwen4 on every row, but its ΔPPL is positive throughout. See the next
section.
- f8 costs about 0.002 KLD.
- The f16 tail of the MTP plan gives back a third of that.
- q8_0 matches f16.
- For IQ4_XS, upstream's own noise is 0.0038, because one token reaches KLD 14.5.

### Qwen3.8: the fork's coopmat matmul reads +0.5% PPL

With D163's August file the fork read Qwen3.8 at ΔPPL -0.06% (f16). With the November re-quant it reads
+0.50%. That is ten times the paired uncertainty (±0.06%). It is positive in all three chunks
(+0.25%, +1.23%, +0.20%), and chunk 2 carries most of it, as in D163/D164.

| Run (Qwen3.8 Q4_K_M, f16, A) | ΔPPL | KLD | top-1 |
| --- | ---: | ---: | ---: |
| upstream ub512 | -0.02% | 0.00067 | 99.16% |
| upstream, no coopmat (`GGML_VK_DISABLE_COOPMAT=1`) | +0.12% | 0.00209 | 98.86% |
| fork | +0.50% | 0.00235 | 97.42% |
| fork before D165 (`4c70fd55e`) | bit-identical to the fork | | |
| fork, D165 switches off (G1, GDN state, H1, H4) | bit-identical to the fork | | |
| fork ub512 | +0.44% | 0.00248 | 97.22% |
| fork, scalar FA (`GGML_VK_FA_FORCE_SCALAR=1`) | +0.53% | 0.00235 | 97.29% |
| fork, no coopmat | +0.18% | 0.00326 | 98.72% |

- **Not from D165 or this work:** the build from before D165 gives the same digits.
- **Not FA:** scalar FA changes nothing.
- **It goes with the fork's coopmat matmul route.** Without coopmat the fork reads like upstream's
  alternative route (+0.18% against +0.12%, top-1 98.7% against 98.9%). With coopmat, upstream's top-1
  stays at 99.2% (ub512), while the fork's drops to 97.4%.
- The mean KLD (0.0023) is no larger than upstream's own alternative route (0.0021). The cost sits in
  the tail: low-probability tokens get lower probabilities, and PPL weighs those while KLD does not.
- Qwen4 does not show it above its chaos floor: its ΔPPL scatters around zero.

Resolved in [D167](D167_output_layer_f32_accumulation.md). The cause is mostly the output layer: the fork ran it
as a coopmat matmul with f16 accumulators. Its MUL_MAT now asks for f32, at the same kernel time.
Qwen3.8 f16 reads ΔPPL +0.34%, KLD 0.00096, top-1 98.75%. The numbers of this document are from
before that change.

## Block B: the kernels of writing (4 x 4K)

| Model | upstream ub1 | fork ub1 | fork ub3 / ub4 (MTP verify) | fork ub64 (ngram verify) | fork ub1024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q4 | 0.02144 | f16 0.02166, f8 0.02256 | f8 ub3 0.02188 | f8 0.02305 | f16 0.02290 |
| Qwen4 Q6 (2-card plan placement) | 0.02155 | f16 0.02083 | f8 ub3 0.02124 | f8 0.02287 | f16 0.02237 |
| Qwen3.8 Q4_K_M | 0.00726 | f16 0.00808, f8 0.00701 | f8 + tail ub4 0.00789 | f8 0.00770 | f16 0.00605 |
| Qwen3.8 IQ4_XS | 0.00921 | 2 cards f16 0.01002, f8 0.01646 | 1 card q4_0 ub4 0.01631 | - | - |

Serve plans:
- Q4 1 card ub1 0.02241; with the MTP plan at ub3, 0.02225.
- Q6 2 cards ub1 0.02198 = Q6 1 card ub1, bit-identical: decode with experts in RAM is exact.
- Qwen3.8 IQ4_XS 1 card ub1 0.01606; a repeat gave 0.01607.

The fork's decode, MTP verify and ngram verify are as far from upstream's prefill as upstream's own
decode.

The IQ4_XS gap between f8 and f16 sits in chunk 4. There both upstream ub1 and the fork have tokens with
KLD 19-24. Over chunks 1-3, the fork with f8 gives 0.00238 against 0.00206 for upstream ub1: the same
cost of f8 as with Q4_K_M.

## Block C: greedy texts in every mode and plan

`texts.py` starts `llama-server` with each `serve.ps1` plan and the run's `--spec-type`. Chat runs
without thinking, temperature 0, seed 42. The prompt sets:
- P52: 52 chat prompts of D165 (Russian, English, code, arithmetic, translation), 400 tokens.
- L2: two long prompts with five code words each, 200 tokens.
- E8: eight file edits, 1500 tokens; only in the two-card runs.

The fixed G5 build was used.

L2 takes 6K and 24K tokens of wikitext-2 with the code words at 5/30/55/80/95% of the text. P52 and E8
are all shorter than 1024 tokens, so only L2 reaches the chunked QSA prefill of the one-card plans.

**Same text** (greedy; the share of answers that are identical between two runs):

| Pair | P52 | E8 | L2 |
| --- | ---: | ---: | ---: |
| Q4 2 cards: ngram-mod vs plain | 51/52 | 6/8 | 2/2 |
| Q4 2 cards: ngram-mod + MTP vs MTP | 52/52 | 7/8 | 2/2 |
| Q4 1 card: ngram-mod + MTP vs MTP | 52/52 | - | 2/2 |
| Q6 2 cards: ngram-mod + MTP vs MTP | 52/52 | 8/8 | 2/2 |
| Q6 2 cards: 5 expert layers in RAM vs 4, plain | 52/52 | - | 2/2 |
| Qwen3.8 2 cards: ngram-mod vs plain | 51/52 | 8/8 | 2/2 |
| Qwen3.8 2 cards: ngram-mod + MTP vs MTP | 52/52 | 8/8 | 2/2 |
| Qwen3.8 IQ4_XS 1 card: ngram-mod + MTP vs MTP | 52/52 | - | 2/2 |
| Q4 2 cards: MTP vs plain | 0/52 | 6/8 | 0/2 |
| Q6 2 cards: MTP vs plain | 0/52 | 6/8 | 0/2 |
| Qwen3.8 2 cards: MTP n3 vs plain (same KV) | 11/52 | - | 2/2 |
| Q4: 1 card vs 2 cards, plain | 1/52 | - | 0/2 |
| Q6: 1 card vs 2 cards, plain | 2/52 | - | 0/2 |

- **ngram-mod changes nothing.** Its drafts are verified exactly; a differing answer splits late (at 91%
  of the text on Q4), where a verify batch of a different width rounds one near-tie differently.
- **MTP writes different text, of the same quality.** This is the D165 M6 picture: a verify batch
  (3-4 rows) rounds differently from one-row decode, and Qwen4 amplifies every rounding difference
  (5% of tokens change their top-1 between correct routes, see block A). Block B and D165 M6 measured
  the verify as close to upstream and to a Q6 reference as plain decode.
  - About 6% of the MTP answers already differ at the first token (4 of 62 on Q4). With MTP the prompt
    is read with an output row for every token, a different route to the last row's logits.
  - The README sentence "MTP writes the same text" was wrong: the same holds for ngram-mod on top of
    MTP, not for MTP against plain.
- One card against two cards, likewise: different placement, different rounding, different greedy text.
  Moving expert layers between VRAM and RAM is exact on two cards (Q6 52/52).

**Answers** (all runs):
- Wrong answers to the six solvable tasks: none. The misses are answers cut at 400 tokens before the
  result. Qwen3.8 writes longer and is cut on 4-5 of 6; Qwen4 on 0-2.
- Code words: 10/10 in every run but one, Q6 on one card (6/10).
  - Its 24K answer starts with "..." and continues the text instead of answering.
  - `l2_probe.py` shows the first token is a near tie on every route, upstream included:

    | Route | "red" | "Here" | "..." | "Based" |
    | --- | ---: | ---: | ---: | ---: |
    | upstream, 2 cards, f16 | 42.7% | 29.9% | 17.9% | 7.8% |
    | fork, 2 cards (plan) | 70.1% | 9.7% | 16.9% | 2.5% |
    | fork, 1 card (plan) | 29.6% | 11.5% | 48.8% | 8.8% |
    | fork, 1 card, G5 fusion off | the same as the row above | | | |
    | fork, 1 card, ub 1024 | 9.6% | 35.8% | 41.3% | 9.4% |

  - The KL to upstream at this position is about the same for two cards (0.22) and one card (0.25): the
    tail of Qwen4's chaos.
  - Over 16K scored positions of a 32K prompt, the one-card plan is as close to upstream as two cards
    (see the bug section).
- Repetition loops (a piece of text 8 or more times in a row): none in any greedy answer.
- CJK characters inside Russian greedy answers: Qwen4 0-4 per run (single words such as "入侵цев",
  "패턴ы", the known Qwen4 slip), Qwen3.8 none.

Decode speed of these runs (tok/s, P52 / E8):

| Run | plain | ngram-mod | MTP | ngram-mod + MTP |
| --- | --- | --- | --- | --- |
| Q4, 2 cards | 115.8 / 114.4 | 117.4 / 177.7 | 151.1 / 188.0 | 151.3 / 209.5 |
| Q6, 2 cards (MTP plan) | 89.8 / 74.2 | - | 106.0 / 109.3 | 108.2 / 116.0 |
| Qwen3.8, 2 cards | 36.1 / 35.9 | 36.0 / 80.5 | 63.8 / 80.8 | 63.7 / 99.2 |
| Q4, 1 card (MTP plan) | 78.5 / - | - | 86.1 / - | 86.2 / - |
| Qwen3.8 IQ4_XS, 1 card (q4_0 KV) | 39.4 / - | - | 66.8 / - | 66.8 / - |

## Block D: language mixing in sampled Russian answers

The 24 prompts answered in Russian, sampled at temperature 0.7, top-p 0.8, top-k 20. Seeds: 1-3 for
Qwen4, 1-2 for Qwen3.8; Q4 also 4-9 (D2). The fork runs its two-card plans; upstream runs with f16 KV.

| Model | answers with CJK: fork plain | fork ngram-mod + MTP | upstream |
| --- | ---: | ---: | ---: |
| Qwen4 Q4 (seeds 1-3) | 8 / 72 | 8 / 72 | 9 / 72 |
| Qwen4 Q4 (seeds 4-9) | 12 / 144 | 12 / 144 | - |
| Qwen4 Q6 | 8 / 72 | 5 / 72 | 9 / 72 |
| Qwen3.8 Q4_K_M | 0 / 48 | 0 / 48 | 0 / 48 |

Other scripts (Hebrew, Arabic, Devanagari, Thai, Greek): none anywhere. Latin words per answer:
2.6-3.1 for every Qwen4 run (upstream 3.0), 1.9-2.4 for Qwen3.8 (upstream 2.1).

**Repetition loops.** Two Q4 answers with ngram-mod + MTP looped and then recovered: "合成" 26 times
(seed 2), "с числами, а не" 8 times (seed 6). Plain had none in 216 answers, upstream none in 72.

The server verifies drafts by sampling every row from the target model and accepting while the draft
matches (`common_sampler_sample_and_accept_n`), so drafts cannot change the distribution of the text.
Re-run of the two prompts with 40 seeds in each mode (D3): no loop in 80 plain and 80 ngram-mod + MTP
answers. Total: 2 of 296 against 0 of 296, which is chance (Fisher, one-sided p = 0.25). CJK answers in the same runs:
29 of 296 against 24 of 296.

## Block E: per-token language check against upstream (2026-12-20)

An item of [DEFERRED.md](../../../DEFERRED.md) §4: Block D counted whole answers with a CJK word. Users report
single foreign words, so this block looks at every sampled token and at the probability the model gave to
foreign-script tokens there. The same 24 Russian prompts and sampling as Block D (temperature 0.7, top-p 0.8,
top-k 20, 400 tokens, no thinking), with logprobs: for each position the top 10 candidates before sampling,
classified by script (Cyrillic, Latin, CJK, other; digits and punctuation neutral; code blocks skipped).
Fork: the two-card plans of the current build (Vulkan, f8 KV, the serve defaults); upstream as in Block D.
Tool: `build_logs/deferred-1220/lang_tok.py` (a paired bootstrap over the matched answers, 2000 resamples).

| Model, answers | CJK tokens sampled: fork / upstream | CJK mass per token (x1e-4): fork / upstream | positions with CJK mass >= 1%: fork / upstream | Latin tokens sampled |
| --- | --- | --- | --- | --- |
| Qwen4 Q4, 96 (seeds 1-4) | 13 in 11 answers / 13 in 12 | 8.76 / 9.86 | 1.64% / 1.84% | 1.38% / 1.48% |
| Qwen3.8 Q4_K_M, 48 (seeds 1-2) | 0 / 0 | 0.86 / 0.84 | 0.18% / 0.19% | 1.16% / 1.13% |

- **Qwen4 Q4: at upstream's level.** The fork puts 11% less probability on CJK tokens than upstream; the paired
  difference is -1.10 x1e-4 per token, 95% CI [-2.74, +0.50]: no difference. Other scripts: none sampled, mass
  0.24 / 0.23 x1e-4.
- **Qwen3.8: at upstream's level, and ten times cleaner than Qwen4.** Paired difference +0.02 x1e-4 per token,
  95% CI [-0.25, +0.31]. No CJK token was sampled in 96 answers of both builds. The one "other" token of the
  fork is the variation selector of an emoji (`🏃‍♂️` in a heading), not a foreign word.
- The CJK words come from the model: it gives them at least 1% probability at about 2% of the positions in
  both builds, and sampling at temperature 0.7 picks one in about one answer of nine. Not measured here: a
  `logit_bias` against the CJK tokens of the vocabulary would make them impossible to sample.

Artifacts: `build_logs/deferred-1220/lang_tok/` (answers with logprobs, server logs), `lang_tok_q4.txt`,
`lang_tok_q38.txt`.

## Verdict

- **One quality bug, fixed:** D165 G5 broke prompt reading with ubatch > 1024, that is, every
  one-card plan for Qwen4 (KLD 0.036, now 0.019).
- Every other mode reads prompts and writes as well as upstream:
  - plain, ngram-mod, MTP and ngram-mod + MTP;
  - 2 cards and 1 card;
  - f16, f8, q8_0 and the f16 tail.
- ngram-mod changes no text.
- MTP changes the greedy text, not its quality.
- Language mixing is at upstream's level, per answer (Block D) and per token (Block E, 2026-12-20).
- Qwen3.8 read +0.5% PPL above upstream through the fork's coopmat matmul, since before D165.
  D167 gives the output layer f32 accumulators: +0.34%, KLD 0.0023 -> 0.0010.

Artifacts: `build_logs/d166-quality/`:
- `matrix.ps1`, `run_ppl.ps1`, `ppl_sum.py`, `ppl_summary.txt`, `ppl/*.log`;
- `texts.py`, `prompts.py` (`prompts.json`), `run_cd.ps1`, `texts_sum.py`, `texts_summary.txt`,
  `texts/*.json`;
- `l2_probe.py`, `cjk_ctx.py`, `loop_ctx.py`, `plan.ps1`, `plans/*.json`.

The pre-D165 build is the worktree `../llama-pre-d165` (`4c70fd55e`).
