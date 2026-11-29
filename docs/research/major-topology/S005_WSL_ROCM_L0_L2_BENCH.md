# S005 — native dual-GPU WSL ROCm L0–L2 comparison

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

User-authorized benchmark task, 2026-10-08. Stop the previous interactive
server and measure the recovered S004 native ROCm route on both RX 9070 XT.
The installed SDK and backend source are unchanged by this benchmark task.

## Fixed measurement contract

Use the existing `scripts/bench2.py` harness through
`scripts/research/s005_wsl_rocm_bench.py`. It preserves the standard reports
and index, adds loaded-library provenance, and uses SIGINT with no hard-kill
fallback. Refuse concurrent servers; abort subsequent GPU work on failure.

- Linux ELF `build-rocm-wsl10/bin/llama-server`, ROCm 10.1, S004 minimal
  ROCDXG library, local `ROCm1,ROCm0`, layer split `1,1`, all layers on GPU.
- Qwen3.8-27B-UD-Q4_K_M; batch 8192, ubatch 1024, FP8 E4M3 K/V, FA on,
  parallel 1, fit off, cache RAM/checkpoints off.
- Both spec-none and MTP n3; one measured request per level/mode.
- Seed 42 (bench2 measured shot adds 1), temperature 0.2, top-p 0.9;
  server automatic warmup off, separate 512-token/16-output bench warmup on.
- Host-staged inter-GPU copies; SDMA off. These are required by the recovered
  WSL route and are part of its measured cost.
- L0: server context 8192, synthetic target 4096, decode 64.
- L1/L2: shared server context 98304, synthetic targets 8192/31744,
  decode 128/256. This matches the actual archived server command.

## Reference audit before measurement

Use `d138-mtp-l0-noneb` and `d138-smp-l0-cur` for L0, and
`post-d138-rocm-none` / `post-d138-rocm-mtp` for L1/L2. These are archived
dual-GPU Windows ROCm 7.2 runs with the same batch, KV and sampling settings.

The published post-D138 tables describe repo snapshots and level contexts,
but the raw events show synthetic input lengths 32100/124069 and a shared
98304-token server for levels 1–3. Current deterministic synthetic prompts
exactly reproduce those lengths; L0 is 16226 characters. Each reference also
records a successful separate warmup. Use this raw evidence for the repeat.

Prompt SHA-256 prefixes: L0 `c5297be831ed4dc7`, L1 `aced297460ddf561`,
L2 `372038c36eb6850e`. Record measured input-token counts as well: characters
alone do not prove tokenizer/chat-template equivalence across builds.

This is a comparison with historical results, not a controlled backend-patch
A/B: OS, SDK, driver, llama.cpp build and transfer path differ. Native Linux
ROCm 10 references in PERFORMANCE.md used P2P and are also a separate lane.

## Results

All six measured requests passed, with zero cached input tokens. Both GPUs
held model weights in every group (ROCm0 7887.90 MiB, ROCm1 6791.20 MiB;
CPU-mapped buffer 682.03 MiB), exactly matching the archived Windows buffer
sizes. All 66/66 layers were offloaded. Every server exited normally after
SIGINT; no server, benchmark, RPC worker or probe remained active.

Units below are tokens/second. Delta is WSL relative to the selected Windows
ROCm 7.2 reference, `100 * (WSL / reference - 1)`; one run per cell, not a
statistical regression claim. Input/output counts match the archive exactly.

| Level | Spec | WSL prompt | Windows prompt | Delta | WSL decode | Windows decode | Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | none | 1631.18 | 1915.05 | -14.82% | 21.92 | 27.47 | -20.22% |
| L0 | MTP n3 | 1453.38 | 1683.37 | -13.66% | 33.71 | 36.47 | -7.55% |
| L1 | none | 1637.81 | 2061.11 | -20.54% | 21.24 | 24.70 | -14.01% |
| L1 | MTP n3 | 1535.91 | 1817.82 | -15.51% | 40.79 | 36.73 | +11.05% |
| L2 | none | 1547.85 | 1879.06 | -17.63% | 21.45 | 25.74 | -16.67% |
| L2 | MTP n3 | 1520.51 | 1799.29 | -15.49% | 38.97 | 43.75 | -10.93% |

| Level | Measured input / output | WSL aggregate none / MTP | WSL MTP accepted / drafted |
| --- | ---: | ---: | ---: |
| L0 | 3995 / 64 | 11.9198 / 13.7722 | 37 / 75 (49.33%) |
| L1 | 7901 / 128 | 11.7968 / 15.4544 | 86 / 121 (71.07%) |
| L2 | 30609 / 256 | 8.0727 / 9.5879 | 174 / 240 (72.50%) |

The restored WSL route is functional through L2. Prompt throughput is
13.66–20.54% below these Windows references. Decode is lower in five of six
cells; L1 MTP is 11.05% higher. These measurements do not isolate whether
driver, SDK, current kernels or host-staged transfers explain the differences.

### Additional published native Linux reference

[PERFORMANCE.md](../../../PERFORMANCE.md) contains the 2026-09-09 native
Linux ROCm 10 Q4_K_M UD results below. That lane used P2P, repo-snapshot input
of 8450/33865 tokens and actual context 49152 for L1/L2. These are useful
historical values, but differ from this repeated synthetic/98304 contract;
no direct percentage comparison is asserted.

| Level / spec | WSL prompt / decode | Native Linux prompt / decode |
| --- | ---: | ---: |
| L1 MTP n3 | 1535.91 / 40.79 | 1836.97 / 50.13 |
| L2 none | 1547.85 / 21.45 | 1765.82 / 23.53 |
| L2 MTP n3 | 1520.51 / 38.97 | 1712.48 / 39.94 |

### Raw artifacts and validation

Each folder below is under `build_logs/bench/` and contains the standard
`run.json`, `metrics.csv`, `summary.md`, JSONL events and `server.log`, plus
`native-provenance.json` with loaded libraries, binary hashes, effective
context and required process environment. The normal bench index also
contains all six rows. Worktree HEAD was `e648079e8`; provenance hashes
identify the already-built native server independently of the dirty tree.

| Group | Run folder |
| --- | --- |
| L0 none | `s005-wsl-rocm10-l0-none--20261008T165220312800Z-44d3462e3cd14735a88f3c507ce84074` |
| L0 MTP | `s005-wsl-rocm10-l0-mtp--20261008T165248565418Z-a7b880d917a340a59e3df71b5409bd83` |
| L1/L2 none | `s005-wsl-rocm10-l12-none--20261008T165320830059Z-22ead8da5d284ad08f22307b767f2a58` |
| L1/L2 MTP | `s005-wsl-rocm10-l12-mtp--20261008T165425634916Z-c233fc4630c34495bf98aeeb892d98c1` |

Reference IDs: L0 none `20260926T055320026886Z-a111e09ed2e24e6ba9cc9d77f59c3289`,
L0 MTP `20260926T072803955552Z-19e671260b844eee82b4be9b9f02643e`,
L1/L2 none `20260926T104938418415Z-d595122a3cd94a96aefbf6f35610ecb6`,
L1/L2 MTP `20260926T105120405255Z-3edb9ae358b9458da89ab8837e469535`.

Launcher journal: `build_logs/wsl-rocm10-20261008/s005-bench-launch.log`.
Launcher syntax and editor diagnostics passed; diff whitespace check passed.
For every row, validated normal status, matching measured token counts,
successful 553-input/16-output warmup, effective context, both GPU buffers,
full offload and absence of OOM/device-loss/HIP error messages.