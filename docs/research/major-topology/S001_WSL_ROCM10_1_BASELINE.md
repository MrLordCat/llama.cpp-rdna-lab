# S001: WSL2 ROCm SDK 10.1.0 build and dual-GPU baseline

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

Date: 2026-10-06. Status: preparation; no WSL throughput claim yet.

## Scope and provenance

The user requested a benchmark, or a new build if none is usable in WSL.
This is platform validation, not a reopening of the rejected D143 FP8 hook.
The working tree is branch D143 at e648079e8 with pre-existing local changes.
Do not overwrite those changes or reuse the old native-Linux CMake cache,
which names /home/chris/rocm and a retired /run/media/chris source path.

The official AMD TheRock binary SDK is installed in /opt/rocm-10.1.0:
https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx120X-all-10.1.0.tar.gz
SDK .info/version is 10.1.0; its HIP component is 7.16 and compiler is Clang 24.
The AMD .run installer and a source build of TheRock were not used.
llama.cpp will be built with CMake/Ninja and the AMD compiler from that SDK.

## Build contract

- New build directory: build-rocm-wsl10; Release, Ninja, four build jobs.
- C/C++/HIP compilers and package prefix: /opt/rocm-10.1.0.
- HIP gfx1201, GGML_HIP_NO_VMM=ON, GGML_OPENMP=OFF, GGML_RPC=OFF.
- Full default HIP source profile and rocWMMA enabled; D143 FP8 hook OFF.
- Keep the built-in server WebUI enabled. Targets: llama-server, llama-bench.
- GPU readiness is checked only while no server or benchmark is running.
- Raw artifacts: build_logs/wsl-rocm10-20261006/; benchmark server shutdown
  must be graceful. Do not use server --help/--version as discovery probes.

## Measurement contract

- Model: models/Qwen3.8-27B-UD-Q4_K_M.gguf.
- Both GPUs in one run: ROCm1,ROCm0, layer split, tensor split 1,1.
- bench2 level 2: ctx49152, b8192/ub1024, q8_0/q8_0 KV, FlashAttention.
- spec=none, parallel=1, 999 GPU layers, fit off, no warmup or warmup shot.
- Frozen context: build_logs/d143-g0b/context.txt; 256 decode-token limit.
- temperature=0, top_p=1, seed=42; cold/no reuse. Record actual token counts.
- D143 runtime experiments, timing traces and output-device overrides OFF.
- User benchmark authorization: 2026-10-06. No background utilization
  measurement is available; record any observed concurrent workload.
- These new WSL rows do not establish a speedup against historical Windows
  rows without an adjacent matched comparison.

## Execution results

Pending GPU readiness, clean configuration/build and the first dual-GPU run.