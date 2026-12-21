# Lab build scripts

Use PowerShell 7 or later. These scripts do not run the built executables.

## Environment

`env.ps1` resolves the selected profile and prepends its tool directories to PATH.
Dot-source it to change the current session. Previously managed entries are
removed when switching profiles. Use `-Print` to inspect the resolution without
changing the environment.

    . .\scripts\lab\env.ps1 -Profile vulkan
    pwsh -NoProfile -File scripts/lab/env.ps1 -Profile rocm -Print

Set `LAB_MINGW_BIN`, `VULKAN_SDK`, `LAB_ROCM_VENV` or `LAB_ROCM_SDK` to override the
default tool locations. ROCm uses the newest installed Windows SDK resource
compiler and puts its SDK bin directory first on PATH.

## Build

`build.ps1` builds the cpu, vulkan or rocm profile from the repository root.
It configures a missing cache, logs full output to `build_logs/build-<profile>.log`,
reports the target timestamps and stages the ROCm runtime DLLs when needed.
The default job count is the logical processor count.

    pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu
    pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu -Targets llama-server llama-bench
    .\scripts\lab\build.ps1 -Profile vulkan -Targets llama-server,rpc-server -Jobs 8
    .\scripts\lab\build.ps1 -Profile rocm -BuildDir build-rocm-new -DryRun
    .\scripts\lab\build.ps1 -Profile rocm -Reconfigure

`-DryRun` prints both commands without executing them. `-Reconfigure` explicitly
configures an existing cache. A build stops if a listed server or benchmark
process is running. The script returns a nonzero exit code on failure.

## Self-test

`selftest.ps1` checks the resolved paths, profile switching and build plans in
fresh child PowerShell processes. It does not configure, build or use the GPUs.

    pwsh -NoProfile -File scripts/lab/selftest.ps1
