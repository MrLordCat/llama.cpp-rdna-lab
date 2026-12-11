# D163: quality gate against upstream, BF16 PLE, FP8 review

Goal: show that the fork's speed work (D150-D162) did not cost quality on the three
README models, check whether the native BF16 PLE table helps Q6, and review the FP8
(f8_e4m3) implementation for correctness, efficiency and cleanliness before the push.

## Method

- Text: wikitext-2 test (`build_logs/d155-ple-kld/dl/wikitext-2-raw/wiki.test.raw`),
  3 chunks of 16384 tokens (the second half of each chunk is scored: 24573 tokens).
  At 16K the fork's sparse prefill (D151, Qwen4 only) runs on the second half of every
  chunk, so the comparison covers it; upstream runs the same QSA mask through dense FA.
- Reference: upstream 59b716523 (b12973), Vulkan, KV f16, b2048/ub1024, two cards
  (`-dev Vulkan2,Vulkan0 -ts 1,1`), PLE table on the CPU (`-ot per_layer_token_embd=CPU`).
  Every fork run is compared to it with `--kl-divergence`.
- Noise floor: the same upstream build with ub512 instead of ub1024. Nothing but the
  ubatch tiling changes, so anything at this level is not a regression.
- Harness: `build_logs/d163-quality/run_ppl.ps1` (one run) and `matrix.ps1` /
  `rocm.ps1` (the rows below). Logs and the reference files stay in
  `build_logs/d163-quality/`.

### Perplexity tool: one batch of logits in RAM

With a 248K vocabulary, `llama-perplexity` kept the logits of the whole scored half of
a chunk (16K: 8 GB) and, for `--kl-divergence-base`, the log-probs of the whole chunk
(another 8 GB). On a 32 GB machine with the PLE table in RAM the first upstream run
paged for 8 minutes without finishing a chunk (56 GB committed). Now every batch is
scored right after its decode (`tools/perplexity/perplexity.cpp`, `perplexity()` and
`kl_divergence()`): RAM holds one batch of logits and log-probs (2 GB at b2048).
The same change is applied by hand to the upstream checkout used as the reference
(not part of this repo).

Equivalence: Qwen4 Q4, ctx 4096, 1 chunk. Old and new fork tool wrote byte-identical
base files (SHA256 964BA41C...4173), PPL 7.8267 both; the new tool in KLD mode against
the old base: Mean KLD 0, max 0, same top 100%. Upstream port: the new path (b2048, two
batches) against the unchanged one-batch path (b4096, same ub1024): PPL 7.7848 both,
Mean KLD 0.000000, max 6e-5, same top 100%.

### How to read the PPL column

In KLD mode the tool's `PPL(base)` comes from the stored log-probs. They clamp
everything more than 16 below the max logit, which lowers it (Qwen3.8: 5.6364 against
the true 5.6482), so the tool's `PPL(Q)/PPL(base)` reads about 0.2% high for every row.
The tables use ΔPPL = `PPL(Q)` / the reference's own `Final estimate` - 1. The paired
uncertainty of ln PPL is about ±0.15% on Qwen4 and ±0.1% on Qwen3.8.

## Results

### Qwen4-35B-A3B Q6 (reference PPL 5.8261)

| run | ΔPPL | Mean KLD | 99% KLD | same top |
|---|---|---|---|---|
| upstream ub512 (noise floor) | -0.03% | 0.0164 | 0.172 | 94.59% |
| fork Vulkan, KV f16 | +0.05% | 0.0190 | 0.194 | 94.03% |
| fork Vulkan, KV f8 | +0.17% | 0.0196 | 0.211 | 93.99% |
| fork Vulkan, KV q8_0 (after the fix below) | +0.26% | 0.0192 | 0.187 | 94.24% |
| plan 2 (KV of 10 layers in RAM, expert cache, 4 expert layers in RAM), f8 | bit-identical to the f8 row | | | |
| plan 1 (one card, experts in RAM and on disk, PLE streamed), f8 | -0.10% | 0.0197 | 0.210 | 94.32% |
| fork ROCm, KV f16 | -0.22% | 0.0182 | 0.194 | 94.48% |
| fork ROCm, KV f8 | +0.14% | 0.0191 | 0.208 | 94.27% |

### Qwen4-35B-A3B Q4 (reference PPL 5.8425)

| run | ΔPPL | Mean KLD | 99% KLD | same top |
|---|---|---|---|---|
| upstream ub512 (noise floor) | -0.01% | 0.0159 | 0.171 | 94.93% |
| fork Vulkan, KV f16 | +0.24% | 0.0194 | 0.196 | 94.17% |
| fork Vulkan, KV f8 | -0.06% | 0.0202 | 0.210 | 94.11% |
| plan 1 (one card, experts in RAM and on disk, PLE streamed), f8 | +0.01% | 0.0194 | 0.202 | 94.27% |
| fork ROCm, KV f16 | +0.01% | 0.0197 | 0.207 | 94.37% |
| fork ROCm, KV f8 | -0.01% | 0.0200 | 0.214 | 94.14% |

Qwen4 is chaotic under any change of rounding: the QSA indexer picks the top-k KV pools
and the router the top-k experts, so a tiny difference flips a selection, and the flip
carries through the later layers. Changing nothing but the ubatch size in upstream gives
KLD 0.016 and 5% of tokens with a different top-1. Against that the fork sits at
0.018-0.020 on both backends and every KV type. ΔPPL scatters around zero
(-0.22%..+0.26%, both signs), and the two placement plans match the all-in-VRAM runs
(plan 2 bit for bit: it moves data, the kernels stay the same).

### Qwen3.8-27B Q4_K_M (reference PPL 5.6482)

| run | ΔPPL | Mean KLD | 99% KLD | max KLD | same top |
|---|---|---|---|---|---|
| upstream ub512 | +0.08% | 0.0012 | 0.0044 | 5.2 | 99.05% |
| upstream without coopmat (`GGML_VK_DISABLE_COOPMAT=1`) | -0.22% | 0.0042 | 0.0099 | 15.1 | 98.79% |
| fork Vulkan, KV f16 | -0.06% | 0.0047 | 0.0146 | 23.7 | 97.45% |
| fork Vulkan, KV f8 | +0.06% | 0.0059 | 0.0193 | 23.5 | 97.20% |
| fork Vulkan, KV q8_0 | +0.02% | 0.0043 | 0.0144 | 23.4 | 97.34% |
| fork Vulkan, KV q4_0 | +0.24% | 0.0114 | 0.0467 | 23.7 | 96.46% |
| fork ROCm, KV f16 | -0.03% | 0.0034 | 0.0052 | 23.7 | 99.07% |
| fork ROCm, KV f8 (native FP8 Q/P, default) | +0.35% | 0.0054 | 0.0177 | 23.8 | 98.37% |
| fork ROCm, KV f8, `GGML_ROCM_FATTN_F8_NATIVE_KQ=0` | +0.32% | 0.0052 | 0.0151 | 23.8 | 98.55% |

A dense model has a low floor, so the fork's 0.0047 needed a closer look:

- Fork switches leave it in place. Without integer dot and without sparse FA the run is
  bit-identical (neither engages on this model). Without fusion it is 0.0049, without
  coopmat 0.0047, and fork ub512 0.0039.
- Upstream against itself with a different matmul route (no coopmat) gives 0.0042 and a
  max of 15. That is the spread of correct kernel routes on this model; the fork is
  inside it.
- Per-token comparison of the two reference files (`build_logs/d163-quality/cmp_kld.cpp`,
  upstream f16 against a fork f16 base, mean 0.0041):
  - chunks 1 and 3: an even 0.0017-0.0021 in every quarter, with no growth along the
    context;
  - chunk 2 carries the outliers, in both directions:
    - pos 16274 and 16275: the fork is right where upstream is not; the next token `@` of
      wikitext's ` @,@ ` gets p 1.0 from the fork and 0.13 from upstream, and the token
      after it gets 0.29 from the fork and e^-14 from upstream;
    - pos 11548, 9833 and 14027: upstream is right and the fork is not.
  - The max KLD of about 23.7 is that one spot. ROCm f16, a different backend, has it
    too.
- PPL: fork 5.6447 against upstream 5.6482.

**Verdict A: no quality loss from the fork on any of the three models, on either backend.**
The fork differs from upstream about as much as upstream's own alternative routes do, and
ΔPPL stays within about 2σ with both signs.

The f8 KV cache costs Qwen3.8 KLD +0.001-0.002 over f16 on both backends; q4_0 costs
more (0.0114). ROCm's native FP8 attention, which also quantizes Q and P, adds 0.0002
mean KLD and 0.0026 at the 99th percentile over the f16-WMMA route on the same cache:
small, so the default can stay.

### B: native BF16 PLE table on Q6

The Q6 file carries a PLE table of 20.3 GB (8.5 bits per weight, i.e. Q8_0); the
BF16 table is 38.2 GB and is streamed from disk on 32 GB RAM. Reference: fork Q6, KV
f16, `--ple Qwen4-35B-A3B-engram-BF16.gguf_file` (PPL 5.8325).

| run | PPL | ΔPPL vs BF16 PLE | Mean KLD | same top |
|---|---|---|---|---|
| Q6 with its own PLE table | 5.8289 | -0.06% | 0.0132 | 94.83% |
| Q4 with its own PLE table | 5.8566 | +0.41% | 0.0315 | 92.55% |

**Verdict B: the BF16 table gives Q6 nothing measurable.** The difference is below
Qwen4's noise floor (0.016) and PPL moves the other way. Q4 is 0.4% behind Q6+BF16.

### C: sparse prefill at 32K

One 32K chunk (16383 scored tokens). Reference: the fork with dense FA
(`GGML_VK_FA_SPARSE_DISABLE=1`, PPL 6.8918). Sparse prefill computes the same masked
attention over the selected cells only.

| run | ΔPPL | Mean KLD | 99% KLD | same top |
|---|---|---|---|---|
| sparse prefill, KV f16 | -0.04% | 0.0114 | 0.108 | 94.94% |
| sparse prefill, KV f8 | -0.17% | 0.0138 | 0.124 | 94.55% |

**Verdict C:** below the ub512 floor; the sparse route changes the rounding, not the result.

### Found and fixed on the way

- **Qwen4 with a q8_0/q4_0 KV cache aborted at context creation** (`qwen4exp.cpp`
  `GGML_ASSERT(inp->self_k_rot == nullptr ...)` in `build_attn_qsa` and
  `build_attn_qsa_chunked`). A quantized cache turns on the Hadamard rotation
  (`attn_rot_k/v`), which the fork's QSA attention (D147/D159) did not apply. Upstream
  does. Now q/k/v are rotated before the cache write and the output is rotated back, as
  in `llm_graph_context::build_attn`. The indexer scores with its own query and keys, so
  the selection does not change. Q6 with q8_0 KV: KLD 0.0192 at ub1024 (one QSA slice)
  and 0.0189 at ub2048 (two slices, `build_attn_qsa_chunked`), the same level as f16.
- **`llama-perplexity` RAM** (see Method).

### Limits

- Perplexity covers prefill only. The decode routes (f8 small-direct, MTP verify, sparse
  decode) run other kernels on the same data; `test-backend-ops` covers them
  numerically.
- Each model gets 24573 scored tokens of one text (wikitext-2), at 16K context; plus
  one 32K chunk on Q6.

## FP8 review

Format of the fork: E4M3, exponent bias 7, exponent 15 reserved (largest value 240),
NaN = 0x7F, rounding half away from zero. Every byte the encoders produce is also a
valid OCP E4M3FN byte with the same value (0x7F is NaN in both), so gfx12 hardware
FP8 and SPIR-V `Float8E4M3EXT` read the cache unchanged.

### Correctness

1. **Subnormal round-up is clamped** in all four encoders: `ggml.c:525-526`,
   `ggml-cuda/fp8.cuh:23-24`, `vulkan-shaders/types.glsl:231-232`, and the Q encoder
   of `fp8_fa_cm1.spvasm` (1039, 1073, 1107, 1141). Inputs in [7.5/512, 8/512) round to
   8/512 = 2^-6, which is byte 0x08, but `min(man, 7)` returns 0x07 (7/512): up to
   12.5% error in that narrow band. The normal path carries into the exponent
   correctly (D096-L). `test_cpy_fp8_boundaries` contains 15/1024 but only checks that
   CPU and HIP agree, and they share the clamp. Fix: drop the clamp (man = 8 is already
   byte 0x08). Decoding does not change, so existing caches stay valid.
2. **Vulkan encodes NaN as 240.** `f32_to_fp8_e4m3` (types.glsl:220) has no NaN
   branch: NaN falls through to the overflow return 0x77. CPU and HIP write 0x7F.
   The Vulkan decoders also read exponent 15 as 0 (types.glsl:212, the fast decoder in
   flash_attn_base.glsl:264), so a NaN in K/V silently becomes a number on Vulkan.
3. **GLSL `round()`** (types.glsl:231) leaves the tie direction to the implementation;
   CPU/HIP use `llroundf` (half away from zero). `floor(x + 0.5)` matches them.
4. **The opt-in native Vulkan kernel** (`GGML_VK_FA_F8_NATIVE`, `fp8_fa_cm1.spvasm`)
   is not fit to recommend:
   - the subnormal branch of the Q encoder drops the sign (the sign OR exists only in
     the normal branch, 1057-1058), so negative Q components below 2^-6 turn positive;
   - the normal branch clamps the rounded mantissa to 7 (1054) instead of carrying:
     [1.9375, 2)·2^e encodes as 1.875·2^e, the bug D096-L fixed in the GLSL/CPU encoders;
   - the exponent comes from `Floor(Log2(x))`; an approximate `Log2` just below a power
     of two gives a negative mantissa, and `OpConvertFToU` of a negative is undefined;
   - Q pass 1 (835-929) computes a tile max and its inverse that are never read: Q is
     encoded unscaled (`%q2_vq` selects `%q2_v`; the scaled `%q2_vs` is dead), and the
     comment at 1020 still says "Q stored as f16";
   - it declares `Float8EXT` / `Float8CooperativeMatrixEXT`, but the device never
     enables `VK_EXT_shader_float8` (`vk_device.inc:36-41` only reads the extension name
     as an RDNA4 hint), which the spec does not allow;
   - D096_VERSIONS v108-v109 recorded full-layer mismatches against the fallback, the
     decode route measured 48% slower, and no PPL/KLD validation is recorded.
5. **ROCm native FP8 attention is on by default** on gfx12 with rocWMMA FA
   (`fattn-common.cuh:118-160`; `GGML_ROCM_FATTN_F8_NATIVE_KQ=0` turns it off). Besides
   the f8 cache it quantizes Q to E4M3 without a scale (`fattn-wmma-f16.cu:269`: values
   above 240 clamp, below 2^-10 flush) and the softmax P·128 (384-403), and the row sum
   uses the unquantized P (399). Vulkan keeps Q and P in f16. `docs/research/ENV_VARS.md:17`
   calls this switch opt-in. Quality cost: see the ROCm rows.

### Efficiency

6. **The default Vulkan f8 hot paths use the slow decoder.** The fast one
   (`fp8_e4m3_to_f32_fast`, one 32-bit load per 4 values, flash_attn_base.glsl:240-305)
   is compiled only into the scalar FA module (`vulkan-shaders-gen.cpp:739-741`). The
   cm1 f8 module (721-723) reads 4 bytes one by one and decodes with branches and
   `ldexp` (types.glsl:205-218). cm1 is what runs:
   - decode and MTP verify (`fa_f8_small_direct`, n_rows <= 8, default on,
     `vk_pipeline.inc:1093-1094`);
   - sparse prefill on raw f8 (`sparse_prefill_raw`, default on, `vk_dispatch.inc:2932`).
   The dense prefill preconvert (`dequant_f8_e4m3.comp`) has the same byte loads and
   decoder. HIP already uses an exact 3-op trick (`qsa_f8x2_to_h2_scaled`,
   `fattn-qsa-sparse.cu` ~505): `((t & 0x00800080) << 8) | ((t & 0x007F007F) << 7)` turns
   two f8 bytes into two f16 values scaled by 2^-8, subnormals included, and one f16x2
   multiply by 256 restores them. cm1 works on f16 tiles, so this fits directly. The
   decode is exact either way, so the outputs must not change; the gain needs a
   measurement (FA micro-bench f8 vs f16, then L3 decode/prefill).

### Cleanliness

7. **Build requirements for an opt-in kernel.** `ggml-vulkan/CMakeLists.txt` requires
   Python3 (10) and stops with FATAL_ERROR without spirv-as, spirv-dis and spirv-val
   (20-24), right after a WARNING that says the kernel "will not be built" without
   spirv-as (17-19). Only spirv-as is used (`vulkan-shaders-gen.cpp:441`, 765).
   `--python`, `--spirv-dis` and `--spirv-val` are parsed (1316-1323) and never used.
   `--fp8-fa-transform` is passed and never read. `vk_shaders.inc:564` links the native
   blob unconditionally. README (57-58) and `build.sh` (67-75) ask Linux users only for
   glslc and the Vulkan headers, so a clean Ubuntu/Fedora build stops at configure.
8. **Dead code.**
   - 29 `D096_FP8_*` regions in `flash_attn_cm1.comp` that the generator never defines.
   - `fa_q_f32_f8.comp` (no reference; the W11 audit already listed it).
   - The D5 hybrid (f8 K + f16 V): module `flash_attn_f32_f16_f8_e4m3_vf16`
     (generator 751-757) and the routes at `vk_pipeline.inc:1172-1174` and
     `vk_dispatch.inc:2948`. These are unreachable: `supports_op` rejects mixed K/V
     without coopmat2 (`vk_backend_registry.inc:737-743`), and with coopmat2 the tuning
     returns first (`vk_pipeline.inc:1152`).
9. **Docs.** `ENV_VARS.md:17` (see 5); `FP8_ATTENTION.md:39` describes
   `GGML_VK_FA_HALF_CMP`, which was removed.
10. **Tests.** The Vulkan encoder (SET_ROWS, `copy_to_quant.comp:262`), the path every
    f8 cache write takes, is not tested anywhere:
    - F8_E4M3 is not in `all_types` (test-backend-ops.cpp:8440);
    - Vulkan does not support CPY f32->f8, so `test_cpy_fp8_boundaries` is skipped on it.

### What the measurements say about FP8

The f8 cache costs Qwen4 nothing measurable over f16 (KLD +0.0006..+0.0008, inside the
chaos floor). On Qwen3.8 it costs KLD +0.001-0.002 on both backends. Items 1-3 touch
only rare values (NaN, the [7.5, 8)/512 band, exact ties), so they cannot show up in
these numbers. They are correctness and consistency fixes, not a quality fix.

### Plan (steps 1-4 done in [D164](D164_fp8_cleanup_mtp_one_card.md))

D164 differs from the plan in two places: the GLSL subnormal rounding is exact
(`floor(x + 0.5)` rounds (0.5 - 2^-25)/512 up), and the fast decoder gave no
measurable speed. Its quality re-check reads Qwen3.8 Vulkan f8 at KLD 0.0081 with the
binaries from both before and after D164; the 0.0059 in the Qwen3.8 table above was
not reproduced.

1. **Encoder fixes and tests** (small, no speed effect):
   - drop the subnormal clamp in `ggml.c`, `fp8.cuh` and `types.glsl`;
   - in GLSL: add the NaN -> 0x7F branch and use `floor(x + 0.5)`;
   - `test_cpy_fp8_boundaries` must expect 0x08 for 15/1024;
   - add a SET_ROWS f8 test with the same 32 values, so the Vulkan encoder is covered;
   - fix `ENV_VARS.md:17` and `FP8_ATTENTION.md:39`.

   The cache bytes change only for inputs in [7.5, 8)/512 and NaN, and decoding is
   unchanged, so saved prompt caches stay valid.
2. **Remove the native Vulkan FP8 kernel and the D096 leftovers**:
   - the spvasm, the `FA_F8_NATIVE` route and pipeline, and the transform script;
   - the CMake Python/spirv-dis/spirv-val requirements and the unused generator
     arguments;
   - the `D096_FP8_*` GLSL blocks, `fa_q_f32_f8.comp`, and the vf16 hybrid.

   A Vulkan build then needs only glslc, which also fixes the Linux configure trap (7).
   If the kernel should stay as research: build it only when spirv-as is found, guard
   the pipeline, and list spirv-tools in README and `build.sh`.
3. **Fast f8 decode in the cm1 FA and in `dequant_f8_e4m3.comp`**: 32-bit loads plus the
   shift trick (6). The conversion is exact, so outputs must stay bit-identical. Gate: FA
   micro-bench f8 against f16, then L3 decode/prefill with an f8 cache. The gain is
   unknown until measured.
4. **ROCm native FP8 Q/P**: measured cost 0.0002 mean KLD; keep the default, fix the doc
   only.
