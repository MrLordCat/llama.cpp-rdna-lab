# V175: Qwen4 PLE n-grams read the wrong history for a second sequence in a ubatch (2026-12-21)

## Status

| | |
| --- | --- |
| State | closed 2026-12-21, fix committed as `683070470` |
| Best result | perplexity with two chunks per batch at `-ub 1`, decode KLD 0.394 -> 0.0194 (Vulkan), 0.395 -> 0.0144 (ROCm); single-sequence output unchanged |
| Open question | none |
| Next step | none; `lab gate` covers multi-sequence batches |

Found by the first run of the stage 3 quality gate (`lab gate vulkan --report-only`,
[TOOLING_PLAN.md](../../../TOOLING_PLAN.md) §3): Qwen4 decode KLD against upstream was 0.394, Qwen3.8
0.0004. Measured on Vulkan (`build-vulkan-gcc16`), confirmed on ROCm (`build-rocm102`); upstream
`59b716523` writes the bases.

## 1. Symptom

`llama-perplexity --kl-divergence`, Qwen4-35B-A3B UD-Q4_K_M, wikitext-2, KV f16, two cards. The base
is upstream at the same `-c`, `--chunks`, `-b 2048` and `-ub` (the gate's like-for-like base).

| Fork run | mean KLD | chunk 1 | chunk 2 | same top p |
| --- | --- | --- | --- | --- |
| c512, 2 chunks, `-ub 1` | 0.394 | 0.014 | broken | 83.9% |
| c512, `-ub 1`, `-kvu` | 0.392 | 0.015 | broken | 83.5% |
| c512, `-ub 4` | 0.176 | | | 90.8% |
| c512, `-b 1 -ub 1` | 0.0203 | 0.021 | 0.020 | 95.9% |
| c512, `-b 2`, `-b 8`, `-b 64` with `-ub 1` | 0.0203 | | | 95.9% |
| c1024, 4 chunks, `-ub 64` | 0.0254 | | | 94.1% |
| c1024, `-b 64 -ub 64` | 0.0223 | | | |
| c1024, `-ub 1024` | 0.0210 | | | |

Upstream at `-ub 1` against its own `-ub 1` base: 0. Not the cause (each changed nothing at `-ub 4`):
`LLAMA_GRAPH_REUSE_DISABLE=1`, `LLAMA_RS_REPLAY=0`, `LLAMA_QWEN4EXP_FUSED_HC=0`,
`LLAMA_KPOOL_VERIFY=1` (no layout mismatch), `LLAMA_QSA_POOL_MASK_F16=1`, fusions off (Vulkan and
ROCm give the same 0.394/0.395). Qwen3.8 is not affected.

## 2. Cause

In KLD mode `llama-perplexity` sets `n_parallel = n_batch / n_ctx`: `-b 2048 -c 512` decodes two
chunks as sequences 0 and 1 in one batch, so the scored half of chunk 2 is sequence 1. Smaller
batches have one sequence per batch, which is why `-b <= 512` was clean and the per-chunk table
shows only chunk 2 broken. `-kvu` did not help, so stream indexing (k-pool, QSA) was ruled out.

`split_equal` puts one block per sequence into a ubatch (and takes `n_ubatch + 1` sequences at
`-ub 1`, so a `-ub 1` ubatch is `[seq 0 token, seq 1 token]`). The PLE n-gram hash
(`llm_graph_input_ple::set_input`, `src/models/qwen4exp.cpp`) looked up predecessor `s` of ubatch
token `i` at index `i - s`, and before the ubatch at history slot `s - i`. Both are right only
when the token's sequence starts at ubatch index 0. For sequence 1 they read EOS or the wrong
history token, so every one of its tokens at `-ub 1` gathered wrong PLE rows. At `-ub 64` only the
first `n_gram - 1` tokens of each sequence block are wrong, hence the small 0.0254 vs 0.0223.

## 3. Fix

`set_input` lists the ubatch tokens of each sequence and looks a predecessor up by the token's rank
`r` in its own sequence (`own[r - s]`, history slot `s - r`). With one sequence per ubatch `r == i`,
so single-sequence output is unchanged by construction.

| Run | before | after |
| --- | --- | --- |
| Vulkan, c512, `-ub 1` | 0.394 | **0.0194** (chunk 2: 0.0194) |
| Vulkan, c512, `-ub 4` | 0.176 | **0.0208** |
| Vulkan, c1024, `-ub 64` | 0.0254 | **0.0208** |
| ROCm, c512, `-ub 1` | 0.395 | **0.0144** |

## 4. Who was affected

- `llama-server` with `-np > 1` on Qwen4 when slots decode together: every sequence but the first
  of a ubatch got wrong PLE rows on its first tokens per ubatch, and on every token in decode
  (one token per slot per ubatch). One slot (`-np 1`, every plan in `serve.ps1`) was not affected.
- KLD runs with `-b >= 2*c`: the gate's prompt check (c1024, b2048). D171 (c16384) and the
  README quality table used one sequence per batch and stand.

## 5. Tooling notes

- The Vulkan executables link llama statically, so `build.ps1 -Profile vulkan` did not rebuild
  `llama-perplexity` and the first check of the fix measured the old code. The vulkan and rocm
  profiles now build `llama-perplexity` too, and `lab gate` refuses a KLD check when the fork
  `llama-perplexity` is more than 2 min older than `llama-server`.
- Gate bases are now named `<model>-c<ctx>-n<chunks>-u<ub>`: upstream itself moves by ~0.02 on Qwen4
  between `-ub 1` and `-ub 64`, so a base must use the check's own ubatch.
- Logs: `build_logs/stage3/kldchk/{chk,fix}_q4_*.{json,log}` (gitignored).
