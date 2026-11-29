# D141: Batched greedy MTP verification on GPU

Date: 2026-10-03. Status: **closed, no material wall win; runtime probe removed**.

## Mechanism and boundary

D140 removed a host wait without shortening GPU work. This experiment instead
reduces verification output traffic and CPU sampling work: compute one argmax
per target output row on GPU and download token IDs rather than all logits.
The existing server backend sampler is disabled for speculative decoding
because it samples only the last output row of each sequence.

The tested prototype was opt-in (`LLAMA_MTP_VERIFY_GPU_GREEDY=1` together with
`--backend-sampling`), single-slot only, and requires temperature zero,
no history-dependent penalties, grammar, reasoning budget, logit bias,
probability output or non-monotonic sampling filters. Other requests retain
the existing sampler. It must preserve every verify row and output ordering;
enabling the ordinary last-row backend sampler alone would be incorrect.

At vocabulary 248320, four F32 logit rows are 3973120 bytes, versus 16 bytes
of selected IDs. The LM head still computes all logits. The ceiling is bounded
by transfer and CPU sampling, not the full target graph or autoregressive
draft work. Argmax adds a reduction and a small output tensor; no embedding
table is moved into VRAM. Allocation deltas must be checked in server logs.

## Locked lane and gates

- Model: `models/Qwen3.8-27B-UD-Q4_K_M.gguf`, the same D140 GGUF.
- Backend: dual ROCm `ROCm1,ROCm0`, layer split `1,1`, one slot.
- L0: ctx 8192, b8192/ub1024, q8_0/q8_0, MTP n3, 64 output cap.
- L2: ctx 49152, same batch/KV/split, MTP n3, 256 output cap.
- Temperature 0, top_p 1, base seed 42 (measured shot seed 43); thinking on,
  no prompt reuse. Actual prompts: 3995 tokens at L0 and 30609 at L2.
- EOS is respected (the `d141_greedy_hash_bench.py` wrapper overrides the
  benchmark's ignore-EOS argument) so the no-logit-bias gate is explicit;
  this is a separate lane from the D140 ignore-EOS measurements.
- One identical warmup request precedes each measured shot. Keep its hash
  and timing separate. Check no GPU server/bench process before each run.

First build and test multi-row ARGMAX against CPU. Then run short matched
control/candidate and compare full response hashes and acceptance. If sound,
run adjacent L2 A/B/A, with `spec=none` as the MTP reference. Confirm promising
deltas with three shots. Reject on any text mismatch, fallback masquerading
as activation, unexplained allocation growth, or a wall delta within drift.
Do not change production defaults from this probe.

## Correctness and activation

The isolated ROCm server and backend tests compiled. ROCm0 ARGMAX passed
`10/10` cases against CPU, including full-vocabulary shapes
`[248320,1,1,1]`, `[248320,3,1,1]`, `[248320,4,1,1]`. The tests use unique
shuffled values and check each row's selected index; they do not establish
equivalence of arbitrary sampler chains or tie-breaking after CPU top-k.

The working server log confirms a four-row greedy graph:
`logits_bytes=3973120 ids_bytes=16`. Both the graph builder and host extractor
had to support all rows. Decoder's separate one-output-per-sequence guard also
needed an exception; its backend sampler reports the supported name
`+greedy`, not `greedy`. Two initial HTTP-500 trials were excluded. The
wrapper now returns nonzero on a failed HTTP request instead of inheriting
bench2's successful process exit for a run containing request failures.

All successful measured MTP arms preserved the response SHA-256:

- L0: `b601fcd172ab71484ebdad4ca00ad67a709c2429005a3550e0cb66f5afb6ec1b`.
- L2: `3eade2b468a5b1af15a57d94fba9263fecba453df4a565a3b2a6444529504996`.

The L2 spec-none response has the same hash. Warmup hashes are separate;
MTP and none warmups differ, as in D140. This is a deterministic response
check on two prompts, not a general quality or stochastic-sampling guarantee.

## Measured gates

Each row below is one shot, with an identical preceding warmup request.
`gpu-argmax-r3` denotes the third prototype attempt, not three repetitions.

| Lane / run suffix | Prefill tok/s | Decode tok/s | Accepted/drafted | Aggregate output tok/s |
| --- | ---: | ---: | ---: | ---: |
| L0 control-before | 1482.23 | 32.2880 | 39/71 | 13.6828 |
| L0 gpu-argmax-r3 | 1460.31 | 32.5257 | 39/71 | 13.6072 |
| L2 control-before | 1579.86 | 32.1829 | 171/249 | 9.3673 |
| L2 gpu-argmax | 1600.99 | 31.5784 | 169/255 | 9.4029 |
| L2 control-after | 1560.54 | 38.9822 | 171/249 | 9.7779 |
| L2 none-after | 1756.07 | 22.7477 | 0/0 | 8.9247 |
| L2 gpu-argmax-check | 1608.81 | 39.0883 | 171/249 | 10.0097 |
| L2 control-check | 1616.46 | 38.7301 | 172/246 | 10.0213 |

The first L2 A/B/A is confounded by `+21.1%` control decode drift. External
GPU load was not measured, so no cause is assigned and these rows do not
support a speedup claim. The later adjacent candidate/control pair gives
only `+0.925%` decode, with differing acceptance. Its aggregate rate is
`-0.116%`; server-reported total times are `25575.130` versus `25545.661` ms.
L0 similarly gives only `+0.736%` decode and `-0.553%` aggregate. No r3
promotion campaign follows from a negligible end-to-end result.

Every checked L2 arm retains model buffers `CPU_Mapped=682.03`,
`ROCm0=8222.65`, `ROCm1=6791.20` MiB. The INFO logs do not establish total
compute-buffer or driver peak residency; no claim of measured zero total
VRAM growth follows from unchanged model allocations.

## Decision and retained artifacts

The route cut output bytes and passed the measured response checks, but did
not demonstrate a material end-to-end win. All D141 changes in
`src/llama-context.cpp`, `src/llama-graph.{h,cpp}` and
`tools/server/server-context.cpp` were removed with a narrow reverse patch.
Existing D140 changes were preserved. The D141 environment flag no longer
enables a route in the current source.

Retained tools and evidence:

- Full-vocabulary ARGMAX cases in `tests/test-backend-ops.cpp`.
- `scripts/research/d141_greedy_hash_bench.py`: EOS-respecting bench2 wrapper,
  persisted response hashes, and HTTP failure propagation.
- Raw runs `build_logs/bench/d141-q4-l0-*` and `d141-q4-l2-*`; invalid initial
  candidate trials contain errors rather than usable TPS rows.
- `build_logs/d141-output-hashes.jsonl`: hashes labelled by run; warmup then
  measured response, with explicit `ignore_eos=false`.
- `build_logs/d141-gpu-greedy-probe.patch`: exact removed runtime probe.

The current priorities remain reducing GPU work or improving accepted tokens
per verify pass. A new sampler-only prototype needs a measured CPU-sampling
share and GPU reduction timing before implementation. D141 does not justify
enabling backend sampling for general speculative requests.