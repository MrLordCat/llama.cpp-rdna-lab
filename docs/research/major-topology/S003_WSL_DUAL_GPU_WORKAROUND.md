# S003: WSL dual-GPU workaround implementation

> Closed and rolled back on 2026-10-08 by explicit user decision. WSL is
> excluded from further work. This note retains the historical experiment;
> commands, flags and paths below refer to removed launchers, builds and SDK.
> See the [closure record](../RESULTS_LOG.md).

Date: 2026-10-08. Status: Windows Vulkan/RPC workaround validated on both GPUs;
native WSL ROCm recovery gates failed.

This is historical evidence, not the accepted solution: the user rejected
Windows model execution. [S004](S004_WSL_NATIVE_DUAL_GPU_RECOVERY.md) subsequently
recovered native WSL ROCm on both GPUs with system-page mappings and host-staged
inter-device copies. Use its native ROCm launcher for the requested workflow.

The user authorized implementing the candidates researched in [S002](S002_WSL_DUAL_GPU_ROCDXG_RESEARCH.md).
Keep the installed SDK, Windows driver, profile and D143 source untouched.
Candidate libraries are built separately and selected for individual processes.

## Acceptance and sequence

`scripts/research/s002_wsl_dual_probe.hip` processes 16384 independent integers
on each physical GPU in one process. It prints PCI identity, HSA driver UID,
the loaded ROCDXG library and each blocking stage. Success requires exact
kernel results, exact H2D/D2H roundtrips on both GPUs and normal process exit.
This is a functional gate; it produces no throughput or timing claim.

Compare stock against process-local `HSA_ENABLE_SDMA=0` first. If neither
passes, build compatible ROCDXG from the matching integrated source with only
the unique-ID fix from AMD PR #10738, validate exports and repeat those two
arms. Evaluate the SDMA submission fix #12156 separately if required.

GPU work has one sequential owner. No discovery runs concurrently with a
probe or model. A blocked small probe receives SIGTERM after a bounded wait;
no GPU model server is hard-killed. Stop testing if a process does not exit.

## Results

### Direct ROCDXG gates

Artifacts: `build_logs/wsl-rocm10-20261008/`. Every blocked small probe exited
after SIGTERM; no probe remained running. Installed SDK files were not replaced.

| Arm | Driver UIDs | Result |
| --- | --- | --- |
| Installed stock | `0x7550`, `0x7550` | GPU0 correct; GPU1 first launch timed out |
| Stock, `HSA_ENABLE_SDMA=0` | identical | Same failure |
| Matching rebuilt control | identical | Same failure |
| PR #10738 ID fix | `2`, `3` | Same failure |
| ID fix, `HSA_ENABLE_SDMA=0` | distinct | Same failure |
| ID fix + PR #12156 SDMA serialization | distinct | Same failure |

Integrated source: `rocm-systems@7da43026e4f2ef7600433c38c820732f7a205d22`,
side-by-side builds under `/root/.cache/llama-wsl-s003/`. Installed and rebuilt
libraries export the same 113 `hsaKmt` symbols, including
`hsaKmtGetDefaultHostGpu`. The DVC `libwkmi.a` dependency was downloaded from
AMD's public TheRock storage and its size and MD5 verified against upstream.

Debug traces reach PM4 translation of the first GPU1 service kernel. They
stop around packet invalidation; a sampled worker waits in
`dxgkio_wait_sync_object_cpu` / libc `ioctl`, while the caller waits in HSA.
This does not prove that a plain CPU header store is the sole cause.
An additional opt-in GPU-header-retirement experiment also failed, and is
not enabled in the installed SDK. A native-AQL experiment still reports
`aql_queue=0` from the driver and falls back to PM4; it is not an AQL success.

### Validated Windows Vulkan/RPC workaround

Use the fork's existing supported Vulkan/RPC transport: native Windows
`rpc-server.exe -d Vulkan1,Vulkan0` owns both GPUs; a Linux llama-server owns
the model request and uses its remote devices. This changes the execution
backend to Windows Vulkan; it does not repair native WSL ROCm 10.1.

The WSL network is NAT. `scripts/research/s003_wsl_rpc_bridge.py` binds only
`127.0.0.1:50152` and launches `s003_rpc_stdio.ps1` for binary stdio forwarding
to the Windows worker at `127.0.0.1:50153`. This avoids LAN exposure and
firewall or WSL networking changes. Neither endpoint uses a public listener.

A separate `build-wsl-rpc` profile is configured with Vulkan and RPC enabled.
The old `build-vulkan-linux` cache belongs to a different historical path;
its build files are not reused. Required Arch build packages: vulkan-headers,
vulkan-icd-loader, shaderc and spirv-headers. The Release build completed for
`llama-server`, `llama-bench` and `rpc-server`. Bridge Python and PowerShell
syntax checks pass. The final bridge returns the 28-byte binary HELLO reply
for protocol `5.0.1` and closes the control connection with exit code 0.

The Linux model process loaded `/root/models/Qwen3.8-27B-UD-Q4_K_M.gguf`
through the Windows worker, with `-dev RPC0,RPC1 -sm layer -ts 1,1`:

- All 66/66 layers offloaded; RPC0 model buffer 7475.34 MiB and RPC1 7899.17 MiB.
- Both devices received KV buffers, 17 MiB each, with `q8_0/q8_0` cache.
- HTTP health returned `200` and `{"status":"ok"}`.
- A deterministic four-token completion of `The capital of France is`
	returned ` Paris.\nThe` and exited normally.

This is functional evidence, not a performance result or a comparison with
the ROCm D143 lane. The validated context is 1024 tokens; larger contexts,
long sessions and throughput have not been tested. Vulkan on Windows executes
the kernels; native WSL ROCm 10.1 still fails on the second GPU.

The final launcher was also exercised end to end and repeated the same
four-token completion. Duplicate worker and occupied model-port guards
returned exit codes 3 and 1 respectively before launching GPU work.

Evidence: `rpc-devices.log`, `rpc-completion.json`, `rpc-completion-final.json`,
`rpc-health-final.json`,
`rpc-bridge-final-check.txt`, `rpc-worker-final.log`, `rpc-bridge-final.log`
and `rpc-model-final.log` under `build_logs/wsl-rocm10-20261008/`.

## Reuse

Run the following in three separate WSL terminals, in order, from the
repository root. The worker and server modes guard against duplicate launches.

```bash
bash scripts/research/s003_wsl_rpc.sh worker
bash scripts/research/s003_wsl_rpc.sh bridge
bash scripts/research/s003_wsl_rpc.sh server
```

The server provides the built-in WebUI/API at `http://127.0.0.1:59652`.
`S003_MODEL` overrides the model path; `S003_CONTEXT` overrides the default
1024-token context, but only that default has been validated. The launcher
uses the existing Windows `build-vulkan-gcc16/bin/rpc-server.exe` and the
new Linux `build-wsl-rpc/bin/llama-server`.

This RPC worker serves one connected model client at a time. Do not run a
second model or device-list client against the occupied endpoint. Stop the
model server with Ctrl+C and wait for its exit before stopping the bridge
and worker. The installed ROCm SDK, driver, profile and backend defaults
were not replaced.

No failed direct candidate is enabled by default.
