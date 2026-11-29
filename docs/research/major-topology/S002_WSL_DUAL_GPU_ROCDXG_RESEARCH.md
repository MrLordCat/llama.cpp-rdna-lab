# S002: WSL dual-Radeon ROCDXG research

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

Date: 2026-10-08. Status: source and installed-binary investigation complete;
candidate fixes identified, hardware validation pending.

Follow-up: [S003](S003_WSL_DUAL_GPU_WORKAROUND.md) tested the candidates;
none recovered native WSL ROCm GPU1. A separate Windows Vulkan/RPC route
successfully runs a Linux model client across both physical GPUs.

Subsequent accepted result: [S004](S004_WSL_NATIVE_DUAL_GPU_RECOVERY.md) fixed
system-memory mappings and used the existing host-staged transfer path to
pass native Linux ROCm kernel/copy and Qwen generation gates on both GPUs.

## Scope

The user requested research into making both RX 9070 XT GPUs work in WSL,
and declined another inference benchmark. This investigation performed no GPU
discovery, kernels, model loads, benchmarks, driver changes or SDK replacement.
It does not change the D143 runtime or its production lane.

The earlier statement that two GPUs are categorically impossible in WSL was
too strong. The observed GPU1 failure belongs to the tested stack; neither
that failure nor the unsuccessful driver update proves a platform-wide limit.

## Existing observations, not repeated here

- WSL2, Arch user space; official SDK prefix `/opt/rocm-10.1.0`.
- Two RX 9070 XT, PCI `0000:0b:00` and `0000:0e:00`, device ID `0x7550`.
- Windows driver updated to `32.0.31041.5005` / `26.10.41.05` and WSL restarted.
- GPU0 completes kernel and copy probes. GPU1 permits `hipMalloc`/`hipFree`,
  but its first kernel launch and H2D probe time out.
- The HIP log stops inside the first launch after `Forcing SPIRV: false`;
  a sampled thread waits in `BusyWaitSignal::WaitRelaxed`.
- Isolating GPU1 with `HIP_VISIBLE_DEVICES=1` did not fix the failure.

These observations locate a failure before useful inference. They do not
identify the exact blocking HIP sub-operation. A kernel launch can load a code
object, copy its contents and initialize queues before dispatching the kernel.
The final log line alone does not distinguish those steps. Busy waiting is
also not proof of a dead device, and `dxg` errors seen on GPU0 are not by
themselves a GPU1 diagnosis.

## Verified defect: identical GPUs share KFDGpuID

AMD upstream [PR #10738](https://github.com/ROCm/rocm-systems/pull/10738),
`fix(libhsakmt): correct independent DXG state and metadata bugs`, explicitly
describes collisions between identical GPUs. It is open and unmerged as of
this investigation; a published SDK containing its fix was not established.
The author also changes CU metadata, failed-open cleanup and pkgconfig data;
those unrelated changes are not needed for an isolated ID experiment.

The checked `therock-10.1` reference resolves to commit
`7da43026e4f2ef7600433c38c820732f7a205d22` (2026-09-25). In
[`src/dxg/topology.cpp`](https://github.com/ROCm/rocm-systems/blob/7da43026e4f2ef7600433c38c820732f7a205d22/projects/rocr-runtime/libhsakmt/src/dxg/topology.cpp#L953),
the current assignment is `props.KFDGpuID = device->DeviceId();`.
The PCI device ID denotes a GPU model, not a unique physical adapter: both
cards therefore receive the key `0x7550`.

- `gpuid_to_nodeid()` iterates from the first node and returns the first match.
- `get_device_id_by_gpu_id()` uses the same key.
- ROCr [`Runtime::RegisterAgent`](https://github.com/ROCm/rocm-systems/blob/7da43026e4f2ef7600433c38c820732f7a205d22/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/runtime.cpp#L252)
  assigns `agents_by_gpuid_[agent->KfdGpuID()] = agent`; a duplicate key replaces
  the earlier entry. The two lookup mechanisms consequently disagree about
  the adapter associated with that key.

The candidate assignment in PR head
`06d49e43db342c6a73e87e55589e3da4ba201193` is
`props.KFDGpuID = node_id + 1;`: a nonzero, snapshot-local unique key.
Keep the actual PCI `DeviceId`, UUID and LUID unchanged. This applies to the
DXG implementation, not to native Linux KFD identifiers.

### Installed-binary confirmation

Inspected `/opt/rocm-10.1.0/lib/librocdxg.so.1.1.0` without loading it or
opening a GPU context. SHA-256:
`b5d64f8d1c8186d8c30fb3606b6148ee4df95a547f3db3a8795fc7adc0acad89`.

- DWARF places `HsaNodeProperties::KFDGpuID` at offset `0x168`.
- Instructions at `0x18a47`/`0x18a4d` copy the device ID to the PCI field.
- Instructions at `0x18b61`/`0x18b67` copy the same value to offset `0x168`.
- `llvm-symbolizer` attributes `0x18b61` to `WDDMDevice::DeviceId()` and
  `topology.cpp:953`; `0x17927` maps to the first-match comparison at line 432.

This confirms the ID defect in the installed binary, not merely in an online
source branch. It does **not** prove that this defect causes the observed
launch hang. No direct calls to the two reverse-lookup functions were found
in the inspected binary disassembly; source searches also find driver-ID
lookups in profiling. Treat the ID fix as a bounded candidate, not a promised
recovery of GPU1.

## Second candidate: SDMA command submission

AMD [PR #12156](https://github.com/ROCm/rocm-systems/pull/12156) describes a
DXG SDMA submission race: back-to-back indirect buffers can corrupt commands
and stall copies. The patch waits for the GPU progress fence before another
submission and moves `wptr_pre_` under the queue lock. It is also open and
unmerged as checked. The release source still submits without that added
completion wait in `src/dxg/wddm/queue.cpp:1137`.

The installed HSA runtime and release `core/util/flag.h` recognize
`HSA_ENABLE_SDMA=0`, `HSA_ENABLE_PEER_SDMA=0` and `HSA_ENABLE_SDMA_GANG=0`.
Disabling SDMA is a reversible, process-local diagnostic: it requests another
copy path. Whether it bypasses this GPU1 hang remains untested. Change
`HSA_ENABLE_SDMA` alone first, so that a successful result has an interpretable
cause; peer/gang flags are separate follow-ups. Do not assume a disabled copy
engine can repair every queue, mapping or code-object failure.

`HSA_ENABLE_SDMA_USER_QUEUE` appears in open
[PR #12067](https://github.com/ROCm/rocm-systems/pull/12067), but was not found
in the checked release flag source or installed runtime strings. It is not a
supported knob for this installed binary.

## Arch, Ubuntu and official support

AMD's [ROCm 10.1 installation instructions](https://rocm.docs.amd.com/en/latest/install/rocm.html)
describe WSL support as **Technical Preview** and provide Ubuntu procedures.
The [ROCDXG README](https://github.com/ROCm/librocdxg#known-issues-and-limitations)
lists Windows 11 and Ubuntu 22.04/24.04/26.04. Arch is outside that documented
matrix. The checked pages do not establish guaranteed support for this exact
pair of cards, but neither supplies a blanket prohibition of multiple GPUs.

GPU access uses the Windows driver through `/dev/dxg`; the standard WSL VM
kernel is shared across distributions. Arch can still affect user-space ABI,
libraries and loading. The prior assertion that the distribution cannot
matter at all was incorrect. Conversely, Ubuntu with the same buggy ROCDXG
binary retains the ID collision. A separate Ubuntu installation is a useful
controlled comparison, not an established fix and not a reason to delete Arch.

## Bounded recovery sequence

1. When hardware diagnostics are separately authorized, run a tiny functional
   probe exercising **both devices in one process**, with explicit PCI identity,
   return codes and completion checks. Compare unchanged runtime with only
   `HSA_ENABLE_SDMA=0`; do not substitute single-GPU performance measurements.
2. Prepare a side-by-side ROCDXG build from the matching `rocm-systems` source,
   applying only the unique-ID assignment from #10738. No need to rebuild
   llama.cpp for this thunk-library experiment. `WIN_SDK` selects
   `CMakeLists_wsl.txt`; include `projects/rocr-runtime` and the required
   `shared/amdgpu-windows-interop` source when using sparse checkout.
3. Check candidate exports against the installed library, including
   `hsaKmtGetDefaultHostGpu`. The old standalone `ROCm/librocdxg` 1.2.2 already
   failed that ABI check in the preceding session; its higher version number
   is not evidence of compatibility. Use the current integrated source.
4. Select the candidate only for the diagnostic process via `LD_LIBRARY_PATH`
   and verify which file was loaded. Keep the installed `/opt` library and
   profile intact. Compare stock, ID fix, SDMA bypass and their combination
   as distinct cases. Confirm two distinct `HSA_AMD_AGENT_INFO_DRIVER_UID`
   values after the ID fix, then check H2D/D2H and kernel completion on both.
5. If the SDMA bypass helps, evaluate #12156 separately against a matching
   base. If failures persist, compare a supported Ubuntu WSL environment and
   capture bounded HIP API/sub-operation traces before attributing them to
   a fundamental WSL limitation. Submit no external issue without instruction.
6. Only after both devices complete useful work, test bidirectional exchange
   and a short Qwen model load with `ROCm1,ROCm0`, layer split `1,1`. Host-staged
   exchange is a fallback if direct peer access is unavailable; it cannot fix
   a GPU that still fails its independent kernel/copy operations.

Recovery acceptance requires useful work on both physical GPUs, correct
outputs/copies, successful completion and graceful exit. The ID patch or a
successful allocation alone is insufficient. New throughput claims and
comparisons against historical Windows lanes are outside this research task.

## Additional evidence

- [ROCDXG #84](https://github.com/ROCm/librocdxg/issues/84): concurrent-copy
  context failures on gfx1200; a related failure class, not the same hardware
  or a confirmed fix for this case.
- [rocm-systems #13006](https://github.com/ROCm/rocm-systems/issues/13006):
  host-visible allocation residency regressions under WSL; relevant to the
  separate VRAM issue, not proof of the GPU1 launch cause.
- S001 records the build/lane preparation. Historical probes are in
  `build_logs/wsl-rocm10-20261006/`; no new hardware results were produced here.
