# D143 model-level FP8 resume checkpoint

## Current checkpoint, 2026-10-12

Batch and requested-output successors are implemented and tested on native
Windows. Output policy (`GGML_HIP_D143_FP8_GUARD=output`, scope 2, eager,
phase trace OFF) leaves no-output decode work queued and validates before
requested results or state access. Numeric failure withholds results and
poisons the context; no-output success remains provisional. No automatic
FP16 replay is promised. All modes stay OFF by default.

Latest cold 49K result: 1716.8839 vs adjacent 1756.4341 prompt tok/s
(-2.25173%), control drift -0.38918%, matching control hashes. Mode-0 policy
cost is only about 0.30% vs ordinary controls; 896 FP8 calls use two checks.
The large synchronization regression is addressed but a model speed win is
still absent. PPL controls 12.6064/12.6064; node/output both 12.5491.

Numeric/poison, no-output, state-first and counter-cap fallback gates pass.
CPU and default-OFF ROCm builds pass. Artifacts: `build_logs/d143-model-output-guard/`
and `build_logs/d143-model-batch-guard/`; exact timed DLLs are in `measured/`.
Ten new model requests are separate diagnostic history records.

Next: separate cold library/metadata/allocation cost from a warmed, fully
uncached complete model request before selecting another optimization.
Verify cache_n=0 and the same frozen 49K contract; use both GPUs sequentially
under one owner. Do not rerun rejected blocking policies or reopen WSL.
The full closure criteria and remaining scope are in
[D143 remaining work](D143_REMAINING_WORK.md).

## Completed Windows continuation, 2026-10-09

The user resumed D143 after closing WSL. Continue native Windows only;
S001-S006 remain closed. The bounded experiment aggregates numeric flags
at backend graph completion with `GGML_HIP_D143_FP8_GUARD=graph`, mode 2,
eager policy and phase trace OFF. A numeric failure rejects the graph and
poisons its context until recreation, protecting recurrent/KV state from
subsequent reuse. Automatic FP16 replay is outside this prototype's contract.
Five dual-device correctness, four PPL and eight model processes completed.
Finite node/graph outputs match byte-for-byte; actual Inf/NaN and subsequent
poisoned-context graphs are rejected. Controls PPL 12.6064/12.6064; both FP8
guards 12.5491. Graph checks drop from 896 to 64 per full model request.

The first graph comparison fails drift/hash admission. A fresh repeat passes:
controls 1618.6703/1649.3288 prompt tok/s, graph guard 832.5845, **-49.04622%**
against mean 1633.99955; drift +1.89405%, matching hashes. All FP8 arms verify
896 calls without rejection and retain the original FP8 hash. Graph completion
guard is rejected for speed; retain it only default-OFF. Evidence:
`build_logs/d143-model-graph-guard/model-summary.json`, `quality-summary.json`
and `fixture-summary.json` in the same directory.

Next design: accumulate flags until existing llama batch/output completion
after inter-ubatch submission, propagate failure before publication, and keep
poisoned contexts unusable or implement verified state/KV replay. A blocking
backend-graph checkpoint is insufficient. No further run of this variant is
scheduled. Before a successor, run the fresh mode-0 Windows control using
the saved 49K frozen benchmark argv and repeat numeric/quality gates.
The historical checkpoint below remains evidence for the preceding design.

Updated: 2026-10-05. Model gate and causal diagnosis completed; per-node CPU
synchronization reproduces the 34.7% loss. Current model hook remains rejected
for production speed. The user lifted the game hold with "гпу свободны можно делать
бенчи". Four quality runs and twelve benchmark runs completed on both GPUs.
The HIP build option and runtime scope remain OFF by default.

Latest diagnosis: ordinary FP16 controls 1792.7215/1769.9057 prompt tok/s;
the same FP16 with 896 stream barriers gives 1162.6387 (-34.73139% against
the adjacent mean). All three output hashes match, control drift -1.27269%.
Eleven additional diagnostic requests are preserved; the preceding phase
and first barrier series failed comparison admission. Exact evidence:
`build_logs/d143-model-sync-control/diagnosis-summary.json`.

## Current evidence

The accepted standalone candidate uses native OCP E4M3, full-K row scaling,
compact GPU-prepared weight scales and transient FP8 packing. Three adjacent
dual-GPU, replicated-full-matrix sessions reduced GEMM point wall time by
14.68-17.29% (15/15 winning pairs). One captured FFN's output NRMSE to FP16
was 3.0691%. These are local point results; the model integration subsequently
lost speed and changed generation. Frozen point records: `build_logs/d143-fp8-lt-gpu-scales/` and
`build_logs/d143-real-activation/`.

An experimental model hook is prepared behind build option
`GGML_HIP_D143_FP8_Q4K=ON`, default OFF. Runtime mode `1` selects only
`blk.3.ffn_gate.weight`; `2` selects eligible Q4_K FFN gate/up weights.
The exact gfx1201, 17408x1024x5120, contiguous full-row route leaves other
dispatches on their existing path. Per-device metadata is 68 KiB per weight;
weight workspace is transient, from the GGML pool. Numeric guards synchronize
the stream before selecting FP8; include this overhead in model measurements.
Use eager execution for the first model gate and for all adjacent controls.

## Prepared artifacts and lane contract

- Source: `ggml/src/ggml-cuda/d143-fp8-q4k.cuh` and the guarded HIP/runtime hooks.
- Experimental build: `build_logs/d143-model-probe/`; primary
  `build-rocm72/` retains the option OFF.
- Build logs, recipes, ordered commands and preparation evidence:
  `build_logs/d143-model-prepare/`.
- Model: `models/Qwen3.8-27B-UD-Q4_K_M.gguf`.
- Prompt/context: frozen `build_logs/d143-g0b/prompt.txt` and `context.txt`.
- Performance lane: ROCm1,ROCm0, layer split 1,1, ctx49152, b8192/ub1024,
  q8_0/q8_0, flash attention, spec=none, one slot, 999 GPU layers, fit off,
  temperature 0/top_p 1/seed 42, no warmup, no reuse. Reuse the frozen
  manifest's bench2 arguments; do not substitute a synthetic short prompt.
- Always use both GPUs under one sequential owner; check for an existing
  server before execution. No extra hardware discovery and no hard kills.

## Completed model gates and next action

All 41 preparation fingerprints and the model stat matched before execution.
The frozen workload PPL controls are both 12.6064. Mode 1 gives 12.6532
(+0.37124%); mode 2 gives 12.5293 (-0.61159%). Both pass the short <=1%
screen, with finite PPL, positive route coverage and zero numeric/capture
fallbacks. This does not certify general model quality.

Primary model prefill: mode 1 is 1745.0215 vs adjacent mean 1772.85765 tok/s
(-1.57013%); mode 2 is 1151.5185 vs 1763.33975 (-34.69673%). An identical
request/EOS hash replay gives -1.46916% and -34.66875%. All three replay
control hashes match; both FP8 candidates change generation. Normal-policy
controls retain 1764.8927-1779.3675 prompt tok/s and 22.8888-23.0388 decode
tok/s. Each candidate series proves 32/896 accepted calls with no fallbacks.

Final evidence is `build_logs/d143-model-prepare/model-execution-summary.json`
and `quality-summary.json`. Twelve completed runs are in canonical history;
the previous 531 records are preserved. Original preparation manifests stay
frozen as historical evidence and retain their earlier game-hold status.

The requested follow-up diagnosis is complete. Retain FP8, phase sampling
and `GGML_HIP_D143_FP16_SYNC_CONTROL=2` as explicit default-OFF diagnostics;
the last option requires FP8 mode 0 and preserves ordinary FP16 arithmetic.
The sync-control overlay is `build_logs/d143-model-sync-control/`; prior
model binaries remain frozen. No additional run is scheduled for this design.

A successor should remove per-node host completion boundaries, cache
immutable weight validation and aggregate activation flags at an existing
ubatch completion. Withhold output and restore/replay affected state/KV on
validation failure. This safety design is not implemented; simply deleting
the guard is not a remedy. Recheck generation quality and run a trace-OFF
adjacent dual-GPU comparison before claiming model acceleration.