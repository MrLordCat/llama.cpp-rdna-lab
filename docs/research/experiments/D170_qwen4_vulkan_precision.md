# D170: Qwen4 on Vulkan: a deterministic MoE router fusion and f32 precision (2026-12-14)

Found while checking the texts of ngram v2 (D169). Qwen4 decode with no drafts gave different texts depending on
the scheduler limit, so drafted and plain texts could not be compared. This note finds the cause and fixes it.

Machine and lanes: AM4, two RX 9070 XT, `build-vulkan-gcc16`, two cards (`-dev Vulkan1,Vulkan0 -sm layer`).
Models: Qwen4-35B-A3B UD-Q4_K_M (qwen4exp, MoE) and Qwen3.8-27B UD-Q4_K_M (dense). The tools are in
`build_logs/d169-ngram/` (end of this note).

## 1. Finding: Qwen4 prompt logits depend on how the prompt is processed

`repeat.py` sends one prose prompt (48 tokens) several times with the prompt cache off: first after the server
start, twice more, after a different prompt, and once with the cache on. It records the top logprobs of the
first token. The server splits this prompt into 44 + 4 tokens, to keep a state checkpoint before the tail.

| Qwen4 Q4, spec none | logprob '#' / 'TCP', first request | later requests |
| --- | --- | --- |
| default (TG limit 16: 44 rows on PP, tail on TG) | -0.03644 / -4.18405 | the same |
| `LLAMA_TG_DROP_PP_SCHED=0` (PP kept, not re-reserved) | -0.03909 / -4.11363 | the same |
| TG limit 64 (all on TG) | -0.05315 / -3.88231 | -0.05937 / -3.60971 |
| TG limit 1 (all on PP) | -0.05937 / -3.60971 | -0.03566 / -4.25524 |
| `--ctx-checkpoints 0` (one 48-row batch) | -0.06800 / -3.46546 | the same |
| `--ctx-checkpoints 0`, TG 64 | -0.03680 / -4.11262 | -0.06201 / -3.42991 |

- **Not plain noise.** The same tokens give up to 0.7 nats apart on the second candidate, depending on the
  scheduler, on whether the PP scheduler was kept or re-reserved, and on the request before.
- **Qwen3.8 does not have it.** TG 64 equals TG 16 bit for bit, and the first request equals the later ones.
  One batch against 44 + 4 moves it by 0.04-0.08 nats.
- **Ruled out** (each changes nothing):
  - graph replay (`GGML_VK_GRAPH_REPLAY=0`) and graph reuse (`LLAMA_GRAPH_REUSE_DISABLE=1`);
  - the async cross-device and host-input copies (`GGML_VK_ASYNC_XDEV=0`, `_HOST_INPUT=0`,
    `GGML_SCHED_ASYNC_SPLIT_COPY=0`);
  - `LLAMA_QWEN4EXP_FUSED_HC=0`, `LLAMA_QSA_CHUNK=0` and `LLAMA_QWEN4_HC_SPLIT_SCALE=0`.
- **Not seen with all outputs.** In `llama-perplexity` (KLD against Q6_K_XL, 4 x 4096 tokens), a 64-row and a
  32-row ubatch give bit-identical results on the TG and the PP scheduler (`tgkld.ps1`: KLD 0.038052 and
  0.037581, ub 1024 0.038422). There every row is an output.
- **First hypothesis (wrong, see section 2):** a qwen4exp op reads a part of the compute buffer that this graph
  did not write.
- **Effect.** This was in the defaults (the 44 + 4 split), independent of ngram. It also explains part of the
  near-tie text splits of the earlier quality checks on Qwen4.

## 2. The cause, part 1: an allocation-dependent fusion

No op reads stale memory. There are two separate things.
1. **A fusion that depends on the allocation.** It explains the history dependence (this section).
2. **f16/bf16 rounding.** It sets the noise level that turns a tiny difference into a different answer
   (section 3).

The probe `GGML_VK_FUSION_SKIP` drops named fusions; repeat.py was run with TG limit 64.

| Fusions dropped | first request | later requests |
| --- | --- | --- |
| none | -0.05315 / -3.88231 | -0.05937 / -3.60971 |
| all | -0.04893 / -3.83529 | the same |
| only `TOPK_MOE` | -0.04893 / -3.83529 | the same |
| `GDN_STATE_CPY`, `LI_GATHER`, `ADD_RMS`, `TOPK_QSA`, or all the others | as "none" | as "none" |

How `TOPK_MOE_EARLY_SOFTMAX_NORM` becomes history-dependent:
- **The overlap check.** The Vulkan backend drops the MoE router fusion of a multi-row ubatch when an output
  overlaps a source. Example: the routing weights are allocated where the router logits of another row lie.
  The check is right, because the rows run in different workgroups.
- **The allocator decides the overlap.** Whether it happens depends on where the allocator put the tensors.
- **The pattern differs by request.** `GGML_VK_FUSION_TRACE=2` shows it per layer. The first request drops
  the fusion in layers 0-2, 7-14, 19-22 and 27-38. Later requests keep it in most of them.

The fused kernel itself is correct:
- `test-backend-ops -o TOPK_MOE`: 192/192.
- **Layer-by-layer dump (`tdump`, below).** Layers 0-2 are bit-identical fused and unfused; layer 3 differs
  by 7e-8 (softmax rounding).
- **All-f32 path** (section 3): fused against unfused gives KLD 0.0006.
- **Default build:** the same switch moves KLD by 0.012.

## 3. The cause, part 2: f16 accumulators, bf16 activations, q8 activations

**Method.**
- **Tool.** `tdump/tdump.exe` is the static Vulkan build linked to a cb_eval dump. It writes every graph
  node of one 128-token prompt.
- **Exact checks.** `cmp.py`, `cmpub.py` and `mm0.py`/`hc0.py`/`ple1.py` recompute single matmuls in float64
  from the real GGUF weights.

Findings:
- **The amplifier.** `hc_norm-4` differs by 3e-8, while `hc_gate-4` differs by 3.6e-5, two small Q8_0
  matmuls later. These run `matmul_q8_0_f32_f16acc`, whose f16 accumulators round partial sums in steps of
  about 5e-4. A tiny input change flips some of these roundings. Hyper-connection gates and MoE expert
  flips carry the result to the logits. `ssm_out` (K=4096) is 1.9e-3 from exact; f16 activations alone
  would give 1.7e-4.
- **bf16 activations.** The batched matmul of a BF16 weight converts the f32 activations to bf16. This
  affects PLE key/value in layer 1 and the indexer q/k of the 11 QSA layers. The PLE value of layer 1 is
  1.33e-3 from exact in a batch: exactly the bf16 rounding. The one-row mat-vec keeps f32 (1e-7).
- **Decode.** MMVQ quantizes the activations to q8_1.
- **The CPU is no reference here.** It quantizes the activations of Q8_0 matmuls to q8_0. Its hc_mixed of
  layer 0 is 1.4e-2 from exact; Vulkan ub128 is 3.7e-4. The CPU/Vulkan KLD of 0.026 (ctx 512 x 8, f16 KV)
  is mostly CPU error.

**Reference.** The same weights and cards with every shortcut off: f32 arithmetic everywhere, one token per
batch. It measures the rounding the fast kernels add, not the quantization of the weights.
- **Settings.** `GGML_VK_DISABLE_F16=1`, `GGML_VK_DISABLE_COOPMAT=1`,
  `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`, `GGML_VK_DISABLE_MMVQ=1` and `GGML_VK_MM_F32ACC=1`, at ubatch 1
  (f32 everywhere, the BF16 mat-vec included).
- **Check.** The same settings at ub512 with `LLAMA_QWEN4_BF16_CAST=f32` give KLD 0.0015 against it, and ub64
  against ub512 gives 0.0004.

Qwen4 Q4 against that reference (wikitext, ctx 512 x 8, f16 KV, two cards), before the changes of section 5:

| Run | KLD | top-1 |
| --- | ---: | ---: |
| prefill ub512, default | 0.0186 | 94.27% |
| prefill ub64, default | 0.0154 | 94.85% |
| prefill ub512, `GGML_VK_MM_F32ACC=1` | 0.0115 | 96.03% |
| prefill ub512, f32acc + `LLAMA_QWEN4_BF16_CAST=f16` | 0.0091 | 96.81% |
| prefill ub512, all f32 but bf16 activations (`t32`) | 0.0111 | 95.64% |
| decode ub1, default (MMVQ) | 0.0082 | 96.47% |
| decode ub1, `GGML_VK_DISABLE_MMVQ=1` | 0.0052 | 97.75% |

- **Size.** Default prefill sat as far from the f32 path as half of the Q4 against Q6 quantization loss.
- **Spread between ubatch sizes.** Default ub64 against ub512: 0.018. With f32acc: 0.010. All f32: 0.0004.
- **Cost** (llama-bench, two cards, ub 1024, pp2048 / pp512 ms):
  - default 452.1 / 152.2;
  - f32acc 449.5 / 151.7;
  - BF16 cast 452.7 / 152.4;
  - both 451.9 / 154.9;
  - tg128 with and without MMVQ: 1057.9 / 1056.4 ms.

  All within noise on this card. Section 5 has the 64K numbers, which are not all free.

Qwen3.8 Q4_K_M against its own reference (same settings):

| Run | KLD | top-1 |
| --- | ---: | ---: |
| prefill ub512, default | 0.00045 | 99.27% |
| prefill ub512, `GGML_VK_MM_F32ACC=1` | 0.000001 | 100% |
| decode ub1, default (MMVQ) | 0.00041 | 99.02% |
| decode ub1, `GGML_VK_DISABLE_MMVQ=1` | 0.000000 | 100% |

## 4. What this means

- **No stale-memory bug.** The history dependence is the TOPK_MOE overlap check meeting the allocator; the
  scheduler dependence is the same plus different kernels per batch shape.
- **Qwen4 is not inherently chaotic.** With f32 arithmetic, two ubatch sizes agree to 0.0004. The f16
  accumulators, bf16/q8 activation rounding and the HC/MoE amplification together make the noise.
- **Qwen3.8 hardly has the noise.** Its prefill is 0.00045 from its reference, below the f8 KV cost (0.003).
- **Candidate fixes** (prefill and decode, each measured alone): f32 accumulators, BF16 weights cast to f16
  before a batched matmul, and no MMVQ in decode. Section 5 has what went into the defaults.

## 5. What changed (defaults)

**1. The router fusion no longer depends on the allocation** (`GGML_VK_TOPK_MOE_STAGE`, Vulkan).
- **Trace.** `GGML_VK_FUSION_TRACE=3` shows that every dropped fusion was one overlap: the routing weights
  (`ffn_moe_weights_norm`, 8 floats per row) placed inside the router logits of other rows (`ffn_moe_logits`).
  Nothing else ever overlapped.
- **Staging.** In exactly that case the logits are now copied into the argsort tensor (same
  `[n_expert, rows]` layout and size), and the fused kernel reads them there:
  - each row reads its own row of the copy before it writes its ids into that row, as the kernel already
    does in place for one row;
  - the weights may overwrite the original logits, which nothing reads any more.
- **Result.** No fusion is dropped (`vk_fusion_overlap` 0 in every run).

**2. qwen4exp asks for f32 precision** (`LLAMA_QWEN4_PREC_F32`, `src/llama-model.cpp`).
- **MUL_MAT_ID:** `op_params[0] = GGML_PREC_F32`. MUL_MAT_ID has no op params; only Vulkan reads it.
  - Prefill: f32 accumulators.
  - Decode: f32 activations instead of MMVQ's q8_1 (`GGML_VK_MMVQ_PREC`).
- **MUL_MAT:** a hint in `op_params[1]`, read only by Vulkan, gives f32 accumulators (`GGML_VK_MM_F32ACC`).
  Not `op_params[0]`: HIP picks routes by it (cuBLAS f16, the D143 fp8 path).
- **MUL_MAT mat-vec keeps MMVQ.** The f32 LM head of every model stays on it: Qwen3.8 decode is 18% slower
  without MMVQ (3531 -> 4157 ms per 128 tokens).
- **Every model accumulates in f32 (follow-up, same day).** The commit kept dense models on f16: Qwen3.8's
  prefill is only 0.00045 from its reference, and f32 accumulators cost it 1.5% of 64K prompt reading
  (1484 against 1506-1509 t/s, twice in each order). The user accepted that price for the quality, so
  `GGML_VK_MM_F32ACC` now defaults to f32 for every mat-mat matmul; `0` restores the f16 accumulators except
  where a node asks for f32 (the state of the commit). The 1.5% can be revisited separately.

**3. BF16 weights cast to f16** (`LLAMA_QWEN4_BF16_CAST`, qwen4exp, batches above 8 rows).
- **CPU fallback found.** Vulkan did not list CPY bf16 -> f32 in `supports_op`, although `cpy_bf16_f32`
  exists. The cast therefore ran on the CPU and copied the weights to the host every ubatch:
  - 64K prompts read at 2587 instead of 4750 t/s;
  - `llama-bench` pp8192 with the serve plan: 2751 against 1678 ms;
  - pp2048 with `-b 2048` had not shown it.
- **Fix.** The type is listed now: `test-backend-ops -o CPY` 140/140, bf16 -> f32 included. pp8192 reads
  1672.7 ms with the cast and 1672.5 without it.

**Quality.** KLD against the all-f32 reference, wikitext 8 x 512, f16 KV, two cards:

| Model, path | before | now | top-1 before / now |
| --- | ---: | ---: | --- |
| Qwen4 Q4, prefill ub512 | 0.0186 | 0.0099 | 94.3% / 97.0% |
| Qwen4 Q4, prefill ub64 (ngram verify size) | 0.0154 | 0.0113 | 94.9% / 96.7% |
| Qwen4 Q4, decode ub1 | 0.0082 | 0.0052 | 96.5% / 97.7% |
| Qwen3.8 Q4_K_M, prefill ub512 | 0.00045 | 0.000001 (f32 for every model) | 99.3% / 100% |
| Qwen3.8 Q4_K_M, decode ub1 | 0.00041 | 0.00041 (unchanged, MMVQ) | 99.0% |

With f32 for every model, Qwen4 Q4 prefill ub512 stays at 0.009919 (its matmuls were f32 already), and
`test-backend-ops` MUL_MAT 944/944 and MUL_MAT_ID 771/771 pass on Vulkan1.

The old settings come back bit for bit with `GGML_VK_MM_F32ACC=0 LLAMA_QWEN4_BF16_CAST=0
GGML_VK_TOPK_MOE_STAGE=0 LLAMA_QWEN4_PREC_F32=0` (same PPL and KLD digits); `GGML_VK_MM_F32ACC=0` alone
gives the state of the commit.

**Determinism.** `repeat.py`, Qwen4 Q4: with TG limit 64, TG limit 1 and the default, the first request,
the repeats, the request after a code prompt and the cached one all give the same first-token logprobs, '#'
-0.04432 / 'TCP' -3.9299. Before, the same prompt gave 5 different pairs (section 1).

**Tests.** `test-backend-ops` on Vulkan0 and Vulkan1: TOPK_MOE 192/192, MUL_MAT_ID 771/771, MUL_MAT 944/944,
CPY 140/140.

**Speed.** L3 (64K prompt, 98K context, f8 KV, serve plan, two cards, ngram-mod, answers checked; t/s).
Adjacent runs in one build, the old settings by environment:

| Model | before | now |
| --- | --- | --- |
| Qwen4 Q4 | 4724, 4733 (4764, 4714) / 106.4-106.8 | 4699, 4688 (4714) / 106.3-107.3 |
| Qwen3.8 Q4_K_M | 1509, 1506 / 30.6 | commit: 1507 / 30.5; f32 for every model: 1484, 1484 (env), 1500.8 / 30.58 (default) |

- **Qwen4 prompt reading:** -0.7% at 64K; `llama-bench` pp2048 and pp8192 show no difference.
- **Qwen3.8 prompt reading with f32 accumulators:** -0.5...-1.5% at 64K; `llama-bench` pp2048 1262.4 against
  1263.3 ms.
- **Decode:** the same.
- **Answers:** all correct.

**Not measured:**
- ROCm. The BF16 cast and the MUL_MAT_ID mark are in the graph; HIP supports the casts and does not read
  MUL_MAT_ID's `op_params`.
- One-card plans (experts in RAM).

Measured afterwards:
- MTP and ngram verify speed with the new defaults: the README lanes of 2026-12-15 and
  [D169](D169_ngram_v2.md) §12 were all taken on this build (Qwen4 Q4 + MTP 4709 / 129 at 8K and 4647 / 138
  at 64K, ngram-v2 verify up to 64 rows).
- KLD against upstream (the README table): [D171](D171_quality_recheck.md) re-ran it on this build and the
  distance to upstream stayed inside upstream's own noise floor, so the f32 accumulators cost nothing there.

## Artifacts

`build_logs/d169-ngram/`:
- section 1: `repeat.py`, `repeat_*.json` and `*.server.log`, `tgkld.ps1`, `tgkld.txt`;
- `vkkld.ps1`: KLD runs against a named base (`-Model`, `-Base`; a run name starting with `+` writes the base),
  logs in `ppl/`; summaries in `vkkld_*.txt`; `cpukld.ps1`;
- `ftrace.py`: TOPK_MOE keep/drop per layer and request from `GGML_VK_FUSION_TRACE=2`;
- `tdump/`:
  - `tdump.cpp`, a cb_eval dumper with `TDUMP_OUT`, `TDUMP_FILTER`, `TDUMP_MAX` and `TDUMP_ASK_ONLY`, linked
    by hand against `build-vulkan-gcc16`;
  - `cmp.py` and `cmpub.py`;
  - the float64 checks `hc0.py`, `mm0.py`, `ple1.py` and `ties.py`.

L3 runs: `build_logs/d147-iq4xs/d162_{d169old*,d169new*,fin_*}_{q4,qwen38}_2gpu/` (`readme_run.ps1 -Levels 3`).
