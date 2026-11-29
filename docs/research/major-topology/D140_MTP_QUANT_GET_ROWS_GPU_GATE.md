# D140: MTP quantized embedding GET_ROWS on ROCm

Date: 2026-09-30; measured 2026-10-03. Status: **experimental, disabled by default; no validated speed win**.

## Scope

This is a new MTP latency investigation, separate from the closed D104
dual-layer decode search. It tests whether executing the draft token-embedding
lookup on GPU removes a CPU scheduler split. The Q4_K_M embedding table is
CPU-mapped in the default ROCm placement. This GPU route therefore moves the
whole table into VRAM.

The Qwen3.8-27B GGUF headers were read directly, without mapping tensor data:

| Local model | `token_embd.weight` | Stored bytes |
| --- | --- | ---: |
| Q4_K_M | Q4_K, 5120 x 248320 | 682 MiB |
| MXFP4 requant | MXFP4, 5120 x 248320 | about 644 MiB |

The MTP graph uses `nextn.embed_tokens` if present, otherwise
`model.tok_embd`. These two local GGUFs have no separate
`nextn.embed_tokens`, so the draft reuses the target's table. The new HIP
GET_ROWS kernel reads the selected quantized row and writes F32 output
(20 KiB per token). The target and draft share one table, but moving it from
CPU-mapped memory to GPU costs its full 644-682 MiB in VRAM.

## Hypothesis and code gate

The HIP backend's GET_ROWS support list omitted Q4_K and MXFP4. Consequently
`mtp_tok_embd` was assigned to CPU and its output copied to ROCm0.
`ggml/src/ggml-cuda/getrows.cu` now contains per-row decode kernels for those
two types. `GGML_HIP_MTP_GET_ROWS_GPU=1` opts in for GET_ROWS whose source is
the input or NextN embedding table, including the target's input lookup. The
model loader queries `supports_op` before the output tensor has a name, so an
output-name gate cannot change placement. `=all` exposes the path to
`test-backend-ops`. The default is unchanged.

Both changed HIP objects and the isolated
`build_logs/mtp-probe/bin/{test-backend-ops,llama-server}.exe` build compiled.

## 2026-10-03 result: correctness passes, VRAM cost dominates the decision

The focused ROCm0 GET_ROWS check passed `4/4`: Q4_K and MXFP4, contiguous
indices and views, compared against the CPU reference. An initial flag gate
on the output name `mtp_tok_embd` did **not** activate the GPU path: the loader
had already assigned the 682.03 MiB Q4_K input embedding to `CPU_Mapped`.
The split trace still showed `GET_ROWS:mtp_tok_embd-64` on CPU, followed by a
CPU-to-ROCm0 output copy. With the embedding source-weight gate, the split
moved to ROCm1 (`133` traced MTP splits, `0` CPU splits), while ROCm1's model
buffer grew from `6791.20` to `7473.23` MiB: **+682.03 MiB VRAM**. ROCm0
remained `8222.65` MiB. The `=all` diagnostic produced the same placement.

Matched Q4_K_M dual-ROCm L0 (`ctx8192`, 3995 prompt tokens, 64 output tokens,
MTP n3, q8/q8 KV, same isolated server build) produced:

| Route | Prefill tok/s | Decode tok/s | Accepted/drafted | ROCm1 model MiB |
| --- | ---: | ---: | ---: | ---: |
| CPU lookup, before | 1629.28 | 37.72 | 38/72 | 6791.20 |
| GPU lookup, full table on GPU | 1695.87 | 38.73 | 39/72 | 7473.23 |
| CPU lookup, after | 1641.28 | 38.05 | 38/72 | 6791.20 |

The apparent `+1.8%` decode gain against the adjacent after-control is below
the observed run drift, and acceptance differed by one token. A separate CPU
control pair ranged `34.28-37.72` tok/s. The benchmark did not retain output
text, so exact sequence agreement remains unverified. No long-context run or
default promotion follows from this short gate. The GPU route remains an
explicit experiment, not a VRAM-neutral MTP fix.

Existing phase timing on the CPU route (`28` draft cycles, `29` target cycles,
including warmup) showed median draft `12.02` ms, target `55.08` ms, verify
`0.96` ms and rollback `0.018` ms. The target's `decode_return` and
`common_speculative_process` medians were `29.38` and `25.73` ms, respectively;
the latter can include waiting for asynchronous target GPU work, so it is not
an isolated cost of the draft catch-up decode.

## VRAM-neutral pinned staging gate: host wait moved, wall speed did not

`GGML_SCHED_SPLIT_TIMING` isolated the 19-node draft catch-up graph. Its
median host-side `copy` phase was `24.716` ms, almost all of its `24.755` ms
submission interval; GPU graph submission itself was about `0.04` ms. A
sample 80 KiB `mtp_tok_embd` CPU-to-ROCm0 input copy accounted for `24.969` ms.
This was a wait for earlier ROCm0 work, not 80 KiB of transfer bandwidth.

A temporary, default-off `GGML_ROCM_MTP_ASYNC_CPU_STAGE=1` probe copied the
CPU lookup result and the following small graph inputs into pinned host slots,
then queued H2D on the ROCm0 stream. The 19-node graph's median host `copy`
fell to `0.247` ms and its total submission interval to `0.435` ms. Model
buffers stayed `CPU_Mapped=682.03`, `ROCm0=8222.65`, `ROCm1=6791.20` MiB;
no added VRAM was observed. Staging only `mtp_tok_embd` moved the wait to the
next 64-byte `leaf_9` input, so all small inputs had to be staged together.

The decisive adjacent greedy A/B/A used the same Q4_K_M binary, dual ROCm
order, MTP n3, q8/q8 KV and exact response hash:

| Lane | CPU controls decode tok/s | Pinned staging decode tok/s | Acceptance | Response hash |
| --- | ---: | ---: | ---: | --- |
| L0, 3995 prompt / 64 output | 40.01, 40.12 | 41.93 | control 39/71; staging 40/68 | identical |
| L2, 30609 prompt / 256 output, ctx 49152 | 38.824, 38.953 | 39.074 | all 169/255 | identical |

The L0 `+4.7%` did not carry to the production 49K lane: L2 gained only
`+0.48%` versus the centered controls, with unchanged acceptance and text.
Prefill was flat/slightly lower (`1739.07`, `1734.19`, `1742.45` tok/s).
The measured response SHA-256 values were `b601fcd172ab71484ebdad4ca00ad67a709c2429005a3550e0cb66f5afb6ec1b`
for L0 and `3eade2b468a5b1af15a57d94fba9263fecba453df4a565a3b2a6444529504996`
for L2, collected by `scripts/research/d140_output_hash_bench.py`. The raw
run names begin `d140-q4-l0-greedy-` and `d140-q4-l2-greedy-` under
`build_logs/bench/`.
The adjacent L2 `spec=none` control gave `1803.12` prompt and `23.2649`
decode tok/s, with the **same L2 response hash**. The centered MTP control is
`38.8885` decode tok/s (`1.67x` none); the pinned staging candidate would be
`1.68x`, an immaterial difference for its extra runtime complexity.
The host wait was removed, but the destination GPU still had to complete the
target graph before running the H2D and draft graph. The pinned staging code
was removed after this gate. The next useful MTP change must shorten GPU work
or safely overlap independent work, rather than move this wait between API
calls.

## Reproduction and decision gate

1. ROCm correctness: set `GGML_HIP_MTP_GET_ROWS_GPU=all`, then run
   `test-backend-ops test -o GET_ROWS -b ROCm0 -p n=5120`. This passed.
2. For a future explicit GPU-table trial, run adjacent Qwen3.8 Q4_K_M
   dual-ROCm MTP controls with `GGML_HIP_MTP_GET_ROWS_GPU` unset and set to
   `1`. Check text equality, acceptance, VRAM headroom and wall TPS.
3. Only promote after a reproducible win on the 49K production lane. The
   current short gate does not justify promotion.

No 100 tok/s or production-readiness claim follows from this prototype.