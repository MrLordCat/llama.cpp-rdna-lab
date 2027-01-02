# R252: q3_K experts gave NaN on ROCm; the whole GSQ-RCO family was unreadable (2027-01-02)

## Status

| | |
| --- | --- |
| State | closed (2027-01-02): the kernel is fixed, gate 12/12, `MUL_MAT_ID` 786/786 on both cards |
| Best result | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` Q4_K_S now runs: PPL 7.082 against our 7.104, 3.1 GiB fewer expert weights, 2081 MiB less VRAM in the same plan, prompts 10% slower |
| Open question | none: `moe-prompt.cu` reads `q3_K` and `q2_K` since [R253](R253_q3k_q2k_in_the_prompt_kernel.md), which brought the 10% of prompt speed back. R253 also fixed `q3_K` experts in RAM, still NaN after this note |
| Next step | a decision on the lane: the file stays in `models/Qwen4-35B-A3B/GSQ-RCO-Q4_K_S/` |

Commits: the one this note is part of (local, not pushed). Harness: `build_logs/hub-scan/` (git-ignored) and `build_logs/uncensored/try.py`.
Related: [R251](R251_uncensored_models.md); the padded `q3_K` layout itself comes from the E201/E207/E209 lane.

## 1. What happened

The user asked to try the GSQ-RCO quantization family, the most downloaded third-party quantization of our own
Qwen4. On two cards it gave nonsense: perplexity 981 153 and, in the KLD run beside it, top-1 agreement 0.000%
over 4 096 tokens. The same file on our own CPU build gave PPL 5.298 next to 5.344 of our `UD-Q4_K_M` (two
chunks there against the four of the GPU runs, so a soundness check, not a comparison of the two numbers
above), so the file was sound and the ROCm path was not.

Disabling the fusions (`GGML_CUDA_MOE_PROMPT=0`, `GGML_CUDA_DISABLE_FUSION=1`) changed nothing, which ruled out
the fork's own prompt kernels.

## 2. The bug

```text
build-rocm102  test-backend-ops -o MUL_MAT_ID -p type_a=q3_K     2/5 on ROCm0 and ROCm1, NaN
build-rocm102  test-backend-ops -o MUL_MAT    -p type_a=q3_K    20/20
build-vulkan   test-backend-ops -o MUL_MAT_ID -p type_a=q3_K     5/5
q2_K, q4_K, iq4_xs in MUL_MAT_ID on ROCm                         pass
```

The three failing cases were `n_mats=8, n_used=4, m=70, n=2, k=256/512/768`; the two passing ones had `n=1` and
`n=32`. `GGML_CUDA_Q3K_PADDED_STORAGE=0` made all five pass, which named the culprit: on HIP this fork stores
`q3_K` in 112-byte padded blocks instead of the 110-byte ones (`block_q3_K_padded`, default on since the layout
was introduced, off everywhere else — hence Vulkan and the CPU were fine).

`GGML_TRACE_MMVQ_PATH=1` showed the route: `type=q3_K route=qwen-hot ncols_x=256 nrows_x=70 ncols_dst=2 ids=1`.
That is the branch in `mul_mat_vec_q_switch_ncols_dst`:

```cpp
if (has_ids && ncols_dst > 1) {
    // Multi-token MUL_MAT_ID path - dedicated MoE kernel
    mul_mat_vec_q_moe_launch<type>(...);   // q3k_padded_storage was not among the arguments
```

`mul_mat_vec_q_moe` read the weights with the plain `vec_dot_q_cuda`, that is as 110-byte blocks, out of a
buffer holding 112-byte ones. Every other `q3_K` reader in `mmvq.cu` takes the flag, and the one-token kernel
(`mul_mat_vec_q_warp_row`) is excluded for `q3_K` by an `if constexpr`; this one kernel was missed. On RDNA4 it
only fires for a MoE with **2 to 4 tokens at once** (`get_mmvq_mmid_max_batch_rdna4`; 5 and more go to MMQ),
which no model of this fork ever reached: our MoE files have no `q3_K` experts at all (Qwen4 Q4 is
`q5_K`/`q4_K`/`iq4_xs`/`q6_K`, Q6 is `q6_K`/`q8_0`, NemoChonk is `mxfp4`).

## 3. The fix

`ggml/src/ggml-cuda/mmvq.cu`: `mul_mat_vec_q_moe` and its launcher take `q3k_padded_storage`, and for
`GGML_TYPE_Q3_K` the kernel calls `vec_dot_q3_K_padded_q8_1` when it is set. The branch is a kernel-wide bool
under `if constexpr (type == GGML_TYPE_Q3_K)`, so every other type compiles exactly as before.

A second, smaller hole came out of the same sweep: with `GGML_CUDA_Q3K_PADDED_STORAGE_MMQ=0` (a diagnostic
switch) `ggml_cuda_mul_mat` forces `use_mul_mat_q = false` and falls back to a dequant path that knows the
padded layout. `ggml_cuda_mul_mat_id` has no such guard: it still calls `ggml_cuda_mul_mat_q`, where the flag
is now false, so the MMQ kernel read the padded buffer as raw blocks and quietly returned wrong numbers for the
`n=32` case. `runtime_compute.inc` now aborts there with the reason instead.

## 4. Results

| Check | Before | After |
| --- | --- | --- |
| `test-backend-ops -o MUL_MAT_ID -p type_a=q3_K` | 2/5 on both cards | **5/5** |
| `test-backend-ops -o MUL_MAT_ID` (every type) | — | **786/786** on both cards |
| GSQ-RCO Q4_K_S, PPL on two cards | 981 152 | **7.0815** |
| `lab gate rocm` | — | **12/12**, q4 and q38 bitwise equal, golden match |

The gate's own cells did not move (q4 prompt KLD 0.021828, decode 0.017178, both bitwise equal on zero-draft
and fusion), which is expected: the edited branch does not exist for any type our models use.

### The model that was blocked

`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, build `Q4_K_S` (19.5 GiB), with **our own** PLE shard passed as
`--ple`: `per_layer_token_embd.weight` is the only tensor of our shard 2, and the `ple.*` hashing metadata and
the vocabulary of the two files are identical (their chat templates are not: 11 373 against 11 670 characters,
which does not affect a perplexity run), plan `serve.ps1 q4 -Mtp`, context 98304, two cards:

| | ours `UD-Q4_K_M` | GSQ-RCO `Q4_K_S` |
| --- | --- | --- |
| experts in the file | 19.3 GiB | **16.2 GiB** |
| VRAM of the two cards | 12959 + 13614 MiB | **12784 + 11708 MiB** |
| PPL (4 x 1024, wikitext-2) | 7.1035 | **7.0815** |
| reads 77K tokens | 9687 t/s | 8705 t/s |
| writes (five answers) | 211 t/s | 206 t/s |
| answers, tool call | 5 of 5, right | 5 of 5, right |

So the same quality in 3.1 GiB less, and 10% slower prompts. The likely cause of the slowdown, not measured
separately: `moe-prompt.cu` takes only `q4_K`, `q5_K`, `q6_K` and `iq4_xs` (and `mxfp4` on NemoChonk's path),
while this build has 8 `q3_K` and 2 `q2_K` expert tensors out of 123. The VRAM figure is conservative —
`serve.ps1` planned with the weight tables of our larger file.

## 5. Decision

The fix is kept; it has no switch, because the old behaviour was simply wrong. The GSQ-RCO family is now
readable on this machine, which is a prerequisite for any decision about adopting one of its builds.

## Next

- Done in [R253](R253_q3k_q2k_in_the_prompt_kernel.md): `moe-prompt.cu` reads `q3_K` and `q2_K`. The smaller builds (`Q3_K_XL`
  and below) are not tried: the user does not go below Q4 (2027-01-02).
- A proper `serve.ps1` preset would be needed before any lane number: the current one plans with our file's
  expert sizes.
