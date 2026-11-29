# S004: native WSL dual-GPU ROCm recovery

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

Date: 2026-10-08. Status: native ROCm/HIP kernel, copy and Qwen generation gates passed.

The user rejected S003's Windows Vulkan/RPC execution and explicitly prioritized
ROCm. S003 does not satisfy that request. Its model, bridge and Windows worker
were stopped before this investigation. The accepted path runs a Linux ELF
llama-server and the Linux HIP backend in WSL, using both physical RX 9070 XT
GPUs. There is no RPC endpoint or Windows model-compute executable.

## Root cause and correction

A debug stack located the original GPU1 wait in
`RegionMemory::Freeze() -> BlitKernel::SubmitLinearCopyCommand() -> BusyWaitSignal`,
during the code-object copy preceding the application's first kernel.
AQL-to-PM4 translation completed; the AQL read index remained 0.

The ownership trace `s004-owner.log` established that queue node 2 used
system allocations owned by node 1 for its ring, service kernel, kernargs,
completion signal and copy source. Only the local-memory copy destination
belonged to node 2. In `hsaKmtMapMemoryToGPUNodes`, existing allocations
returned success without mapping the requested additional adapters.

The minimal patch registers the same CPU backing pages and GPU virtual
address on each requested device, with distinct allocation handles and
residency on each adapter. The original object owns those peer registrations;
they are unmapped and released before its CPU backing and virtual-address
reservation are freed. Aliases do not free the parent's virtual address.
Mapping errors propagate to the caller rather than reporting success.

Two other constraints are preserved explicitly:

- The upstream unique-ID fix uses `node_id + 1` instead of the common PCI
  model ID, producing driver UIDs 2 and 3 for the two identical adapters.
- `S004_NO_SUBALLOC=1` bypasses the global small-VRAM allocator, whose backing
  allocation hardcodes node 1. Direct allocations preserve the requested
  adapter. Disabling that allocator alone did not repair the failure.

After the HIP functional gate passed, the model loaded 66/66 layers onto
ROCm1/ROCm0 but stopped in `hipMemcpyPeerAsync` during
`common_context_can_seq_rm` initialization. The fork already has a host-staged
transfer path: `GGML_CUDA_NO_PEER_COPY_RUNTIME=1`. Enabling it avoids the
unmapped local-memory peer path and completed initialization and generation.
The CUDA spelling is an existing switch in the source layer compiled by HIP;
the executing backend is ROCm.

## Minimal implementation

Source: `rocm-systems@7da43026e4f2ef7600433c38c820732f7a205d22`, matching the
installed TheRock ROCm 10.1 SDK. Patch:
`scripts/research/s004_rocdxg_system_peers.patch` (four source files).

The process-local library is built under
`/root/.cache/llama-wsl-s003/native-final-build`. Installed `/opt/rocm-10.1.0`
files, Windows driver, production profiles and D143 runtime source were not
replaced. The final patch contains no scheduler, CPU-completion or GPU-header
retirement experiments.

The validated environment is:

```text
LD_LIBRARY_PATH=<candidate-build>:/opt/rocm-10.1.0/lib
S004_SYSTEM_PEERS=1
S004_NO_SUBALLOC=1
HSA_ENABLE_SDMA=0
GGML_CUDA_NO_PEER_COPY_RUNTIME=1
```

SDMA remains disabled in this functional lane. Default SDMA operation and
native local-memory P2P are not claimed to be repaired.

## Verification

| Gate | Result |
| --- | --- |
| Suballocator bypass alone | GPU0 passed; GPU1 timeout, rc 124 |
| CPU completion fallback | GPU1 timeout, rc 124 |
| SWS plus CPU completion | GPU1 timeout, rc 124 |
| System-page mappings, debug library | Both kernels and H2D/D2H passed, rc 0 |
| Minimal Release library | Both kernels and H2D/D2H passed, rc 0 |
| Final launcher build/probe | Both GPUs passed; fresh HIP probe compiled by SDK hipcc |
| ABI | All 113 versioned `hsaKmt` exports match the installed library |
| Native Qwen model with host staging | HTTP health 200; deterministic capital and arithmetic answers passed |

The native probe processes 16384 independent integers per physical GPU in one
process, verifies every kernel result and H2D/D2H roundtrip, and requires
normal exit. PCI identities are `0000:0b:00.0` and `0000:0e:00.0`.

The Qwen gate uses `/root/models/Qwen3.8-27B-UD-Q4_K_M.gguf`,
`-dev ROCm1,ROCm0 -sm layer -ts 1,1 -ngl 999`, context 1024, b/ub 128,
q8_0/q8_0 KV, flash attention and spec=none. Logs report all 66/66 layers
offloaded, with model buffers of 7887.90 MiB on ROCm0 and 6791.20 MiB on ROCm1.
Two sequential eight-token requests returned `Paris` and `56` as expected.
The same two answers passed again through the final launcher and minimal
Release library, recorded in `s004-final-capital.json` and
`s004-final-arithmetic.json`.

This establishes functional recovery on the tested stack. Subsequent
[S005 benchmarks](S005_WSL_ROCM_L0_L2_BENCH.md) passed all six L0–L2 none/MTP
requests, including actual context 98304 with FP8 KV and b8192/ub1024.
Long sessions and broader model correctness remain unmeasured.

Artifacts under `build_logs/wsl-rocm10-20261008/`:
`s004-rocm-stack.txt`, `s004-owner.log`, `s004-system-peers.log`,
`s004-model-main-stack.txt`, `s004-rocm-host-stage-model.log`,
`s004-rocm-capital.json`, `s004-rocm-arithmetic.json`,
`s004-release-dual-gate.log`, `s004-launcher-build.log`,
`s004-launcher-probe.log` and `s004-rocm-final-model.log`.

## Reuse

From the repository root, with GPU model/benchmark processes stopped:

```bash
bash scripts/research/s004_wsl_rocm.sh build
bash scripts/research/s004_wsl_rocm.sh probe
bash scripts/research/s004_wsl_rocm.sh server
```

The build command requires the pinned source checkout, its verified upstream
`libwkmi.a` archive, CMake/Ninja and mounted Windows SDK shared headers. It
checks whether the patch is already applied, and does not reset or overwrite
unrelated source changes. The upstream archive is 333088 bytes with MD5
`53126f6263d5ca1381b84e8a637e6a1e`; the S003 dependency download was verified.

Server default: native `build-rocm-wsl10/bin/llama-server`, local API/WebUI
`http://127.0.0.1:59656`. `S004_MODEL`, `S004_CONTEXT`, `S004_PORT`,
`S004_SERVER`, `S004_SDK`, `S004_SOURCE`, `S004_BUILD`, `S004_CACHE` and
`S004_WIN_SDK` can override paths and settings. The functional launcher defaults
to context 1024; S005 separately validates its documented L0–L2 benchmark lane.
Stop the server with Ctrl+C and wait for exit before starting another GPU job.

The operational recipe, dependencies and benchmark commands are collected in
[archived results and closure record](../RESULTS_LOG.md).

## Other explored path

Mesa Dozen 26.2.4 in WSL passed a native two-adapter Vulkan shader/copy probe.
The adapters have different LUIDs but the same UUID, requiring explicit
`GGML_VK_VISIBLE_DEVICES=0,1`. Its model launch exited with SIGSEGV (rc 139)
after context creation; generation did not pass. Vulkan investigation was
parked when the user prioritized ROCm, and is not the accepted model solution.
