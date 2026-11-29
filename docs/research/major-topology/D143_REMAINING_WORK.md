# D143 remaining work

Updated: 2026-10-12. Native Windows ROCm, branch D143. No production promotion.

## What is established

- The isolated compact-scale FP8 GEMM point remains 14.68-17.29% faster.
- Per-node CPU synchronization reproduced the large model regression even
  with unchanged FP16 arithmetic. Backend-graph completion was also too early.
- Batch and requested-output validation are implemented as default-OFF
  diagnostics, with unchanged numeric kernels and bounded counter storage.
- Output policy preserves submission of no-output logical batches. The latest
  cold 49K/33308+256 run uses two validation reads for 896 selected FP8 calls.
  It gives 1716.8839 vs adjacent 1756.4341 prompt tok/s, **-2.25173%**.
  Drift -0.38918%, control hashes equal. Ordinary controls average 1761.749;
  the policy's own mode-0 cost is about 0.30%. This is still not acceleration.
- Full node/output fixture bytes match on both GPUs; actual Inf/NaN, context
  poisoning, requested-output rejection, provisional no-output failure,
  state query before getters and numeric failure after counter-cap fallback
  are covered. Automatic FP16 replay is not implemented.
- Frozen PPL controls 12.6064/12.6064; node/batch/output 12.5491. This screen
  passes its tolerance but does not certify general quality. FP8 generation
  still differs from FP16; the existing FP8 response hash is preserved.

## Remaining, in execution order

1. **Explain the remaining route cost.** Separate library/algorithm cold setup,
   metadata and first allocations from steady packing/GEMM/epilogue work.
   The latest output arm adds 436.7695 ms of prompt time vs adjacent mean;
   do not assign that amount to a component without measurement. The older
   phase trace suggested cold library cost but perturbed scheduling and had
   invalid event intervals. It is not a current route breakdown.
   Next worthwhile probe is an adjacent warmed comparison with a complete
   N=1024-route warm request on each arm, the same frozen workload and
   **cache_n=0** verified for every timed request. Keep cold-first results
   separate. A generic short warmup that never selects FP8 is insufficient.
2. **Admit a bounded optimization only from that evidence.** Preserve guards,
   transient weight packing, the immutable-weight metadata contract and both
   GPUs. A local kernel win must translate to the complete model request.
   Rejected node/graph/batch blocking policies need no more confirmation runs.
   If no supported successor yields a model win, close D143 with the negative
   outcome and preserve the useful diagnostics.
3. **Check quality beyond the short fixture if speed passes.** Predeclare
   corpus/generation tolerances, test a larger text sample and representative
   generations. Hash equality with FP16 is already absent and is not a quality
   score. Include finite endpoints, unsupported shape/capture behavior and
   repeated requests. Numeric-failure cases stay outside timing comparisons.
4. **Confirm a model win and harden the supported profile.** Only a promising
   short delta advances to three fresh adjacent native dual-GPU confirmations
   and a final longer workload. Preserve model, KV, ubatch, split, cache and
   background conditions. Then validate the relevant production MTP profile
   separately; D143 is a prefill experiment, not an MTP decode speed claim.
   Decide and test how a caller recreates a poisoned context or correctly
   restores/replays state/KV. Current rejection alone is the experimental
   contract, not automatic fallback or multi-slot production support.
5. **Close and integrate.** Keep one admitted route or remove unneeded runtime
   diagnostics by narrow owned patches, preserving artifacts. Update the
   production build/rollback path only after all gates pass. Otherwise leave
   D143 OFF. Commit/push and a general upstream merge are outside this request.

## Closed or outside this lane

- WSL S001-S006 stay closed; no WSL build, server, discovery or timing.
- Grouped/manual FP8 kernels failed their point gate; node and graph readback
  routes failed full-model speed. Their old results are evidence, not retries.
- Persistent FP8 weight caching changes VRAM residency and must not be
  described as the current compact-scale, transient-workspace route.
- The Q3 2000 prompt tok/s objective and unrelated backend/model expansion
  are outside this Q4 D143 lane.

Evidence and exact commands are preserved under
`build_logs/d143-model-batch-guard/` and `build_logs/d143-model-output-guard/`.
The latter keeps exact measured DLLs in `measured/`; later hardening covers
state-first/counter-cap failures and does not claim another speed result.