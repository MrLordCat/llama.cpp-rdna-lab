# Build Guide

This fork supports CPU, Vulkan and ROCm/HIP builds. The reference builds are
Windows x64 builds.

## Requirements

- Git and 64-bit Python 3.11 or newer with `pip`;
- CMake 3.14 or newer and Ninja (tested with CMake 3.29 and Ninja 1.12);
- Visual Studio Build Tools 2022 with **Desktop development with C++**, the
  MSVC v143 toolset, and a Windows 10 or 11 SDK;
- the current AMD display driver, including the Vulkan runtime;
- for Vulkan builds: the LunarG Vulkan SDK (headers, loader and `glslc`;
  nothing else from it is needed since D164) and MinGW-w64 GCC 13+ on
  Windows (winlibs UCRT);
- for ROCm builds: the AMD ROCm 10.2 Python SDK (`rocm` wheels from
  `stable.repo.amd.com`, installed into a venv; see below). The December
  Windows ROCm Q4_K_M results use this SDK;
- OpenSSL development files for HTTPS support and HTTPS model downloads.
  The reference ROCm build check used a local GGUF and passed with HTTPS
  disabled after CMake could not find the OpenSSL library. To explicitly
  build without HTTPS, pass `-DLLAMA_OPENSSL=OFF`.

The Vulkan quick start uses MinGW-w64 GCC 13+ (winlibs UCRT on Windows). The
maintainer's `build-vulkan-gcc16` profile uses winlibs GCC 16.2. A manually
built MinGW executable needs runtime DLLs from the same toolchain, including
`libgcc_s_seh-1.dll`, `libstdc++-6.dll`, and `libwinpthread-1.dll`, either
beside the executable or on `PATH`. `build.ps1` copies the MinGW runtime DLLs
beside the server; for a manual build, put the toolchain's `bin` directory
before other MinGW installations on `PATH` when launching.

The tested ROCm build uses `clang.exe` and `clang++.exe` from the ROCm SDK
(AMD clang 24), not MSVC as the compiler, but still links against MSVC v143
and Windows SDK host libraries. A full HIP compilation is memory intensive:
the previous reference machine (32 GB RAM, used through 2026-12-11) built it
with `-j 4` as the safe default, and higher job counts need more RAM. Allow
roughly 30 GB of free disk space for source, two build trees, the ROCm SDK
(~2 GB in the venv) and one local model.

Install the Python side and verify the native tools before opening the GUI:

```powershell
python -m pip install --upgrade pip
python -m pip install -r gui2/requirements.txt
cmake --version
ninja --version
glslc --version
```

Start GUI 2.0 with `python run.py`, `start-gui.bat` on Windows, or
`./start-gui.sh` on Linux. Building and dependency installation are handled
outside the GUI. The Vulkan quick-start scripts and manual builds are below.

## Maintainer builds: `scripts/lab/` (PowerShell 7)

The maintainer machine builds all three profiles with one script that sets up
its own environment and keeps the settings of the existing build folders:

```powershell
pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu      # build-cpu
pwsh -NoProfile -File scripts/lab/build.ps1 -Profile vulkan   # build-vulkan-gcc16
pwsh -NoProfile -File scripts/lab/build.ps1 -Profile rocm     # build-rocm102, DLLs staged
pwsh -NoProfile -File scripts/lab/build.ps1 -Profile rocm -Targets llama-server,test-backend-ops -DryRun
. .\scripts\lab\env.ps1 -Profile rocm                         # this shell only, to run a binary
```

It expects the toolchains next to the repository (`..\toolchains\winlibs-ucrt\mingw64\bin`
for cmake 4.4, Ninja and GCC; `..\rocm102-venv` for the ROCm SDK) and the newest
`C:\VulkanSDK\<version>`; `LAB_MINGW_BIN`, `VULKAN_SDK`, `LAB_ROCM_VENV` and
`LAB_ROCM_SDK` override them. `-Jobs` defaults to the logical CPU count; on a
32 GB machine pass `-Jobs 4` for ROCm (see above). The manual recipes it
automates follow; details in [scripts/lab/README.md](../scripts/lab/README.md).

## CPU

```powershell
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j 4 --target llama-server
```

## Vulkan

From the repository root, the quick-start scripts build `llama-server` into
`build-vulkan/bin`:

```powershell
.\build.ps1 -MinGW C:\mingw64\bin
```

```bash
./build.sh
```

For a manual Windows build, replace `C:\mingw64\bin` with the winlibs UCRT
toolchain's `bin` directory:

```powershell
$env:VULKAN_SDK = "C:\VulkanSDK\<version>"
$env:PATH = "$env:VULKAN_SDK\Bin;C:\mingw64\bin;$env:PATH"

cmake -S . -B build-vulkan -G Ninja `
  -DGGML_VULKAN=ON `
  -DCMAKE_C_COMPILER=C:\mingw64\bin\gcc.exe `
  -DCMAKE_CXX_COMPILER=C:\mingw64\bin\g++.exe `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j 4 --target llama-server
```

## ROCm/HIP on Windows RDNA4 (ROCm 10.2 Python SDK, reference)

Verified on 2026-12-02 from a fresh build directory in a regular PowerShell
session with the SDK installed. The resulting server passed both L1 MTP answer
checks. From the repository root, install the SDK in a dedicated venv using
64-bit Python (3.13 in the verified setup). Keep the SDK path free of spaces
for the compiler flag below. CMake 4.4 was used for this ROCm build.

```powershell
$venv = Join-Path (Split-Path -Parent (Get-Location).Path) 'rocm102-venv'
python -m venv $venv
& "$venv\Scripts\python.exe" -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ `
  "rocm[libraries,devel,device-gfx1201]==10.2.0"
& "$venv\Scripts\rocm-sdk.exe" init
& "$venv\Scripts\rocm-sdk.exe" test
```

`device-gfx1201` is the RX 9070 / 9070 XT kernel pack. To look up other
targets, run `rocm-sdk targets`. In the same PowerShell session, configure and
build in a fresh directory:

```powershell
$sdk  = (& "$venv\Scripts\rocm-sdk.exe" path --root).Trim()
$sdkF = $sdk -replace '\\', '/'
$env:HIP_PATH  = $sdk
$env:ROCM_PATH = $sdk
$env:PATH = "$sdk\bin;$venv\Scripts;$env:PATH"

# CMake needs the Windows SDK resource compiler; clang finds MSVC by itself.
$rc = (Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\rc.exe' |
       Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1).FullName -replace '\\', '/'

cmake -S . -B build-rocm102 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_HIP=ON `
  -DAMDGPU_TARGETS=gfx1201 `
  -DGGML_HIP_ROCWMMA_FATTN=ON `
  -DGGML_HIP_NO_VMM=ON `
  -DGGML_OPENMP=OFF `
  -DCMAKE_C_COMPILER="$sdkF/lib/llvm/bin/clang.exe" `
  -DCMAKE_CXX_COMPILER="$sdkF/lib/llvm/bin/clang++.exe" `
  -DCMAKE_RC_COMPILER="$rc" `
  -DCMAKE_CXX_FLAGS="--rocm-device-lib-path=$sdkF/lib/llvm/amdgcn/bitcode"
cmake --build build-rocm102 -j 4 --target llama-server

# Ship the SDK runtime next to the binaries (see below).
Copy-Item "$sdk\bin\amdhip64_7.dll", "$sdk\bin\amd_comgr.dll", "$sdk\bin\rocm_kpack.dll" build-rocm102\bin
```

Three steps are easy to miss and each fails in a different way:

- **`--rocm-device-lib-path`**: the pip SDK's clang does not find the ROCm
  device libraries on its own, and its `hipcc` does not add the path either;
  without the flag the HIP sources fail to compile.
- **`CMAKE_RC_COMPILER`**: without a developer shell CMake stops at
  `No CMAKE_RC_COMPILER could be found`.
- **App-local runtime DLLs**: the driver installs an older HIP runtime in
  `System32` (10.0.3686 with driver 26.11.2) that cannot load the kernels of
  this build (`hipErrorInvalidKernelFile`, error 218, on the first kernel).
  Copy `amdhip64_7.dll`, `amd_comgr.dll` and `rocm_kpack.dll` from the SDK
  `bin` into `build-rocm102\bin`, and copy them again after an SDK update.
- **SDK `bin` on `PATH` at run time**: `ggml-hip.dll` also loads the SDK math
  libraries (`hipblas.dll`, `rocblas.dll` and their dependencies). A new
  terminal without `$sdk\bin` on `PATH` makes `llama-server.exe` exit at
  once with `0xC0000135` (`STATUS_DLL_NOT_FOUND`) and an empty log. Prepend
  `$sdk\bin` to `PATH` in every shell that starts the server, as in the build
  block above.

If ROCm enumerates an integrated Radeon GPU, set `HIP_VISIBLE_DEVICES` to
select the discrete cards before launch. The previous reference machine used
`1,2`.
The mask renumbers the visible devices, so check the names the server prints
at startup before using a route such as `-dev ROCm1,ROCm0`. A single card can
be used for models and contexts that fit its memory. The published Q4_K_M
L1-L3 profile was verified with two cards.

The kernels are tuned for RDNA4 (`gfx1201`), and only that target is built
and tested here. Builds for other AMD targets are untested; the RDNA4-specific
paths (FP8 flash attention, MMVQ launch shapes) do not apply to them.

### Legacy: HIP SDK 7.1 MSI

The pre-2026-11 route, kept for reference. It is not verified against the
current code and gives different performance (older clang, different
register allocation).

```powershell
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\7.1"
$env:ROCM_PATH = $env:HIP_PATH
$env:CMAKE_PREFIX_PATH = "$env:HIP_PATH\lib\cmake"
$env:PATH = "$env:HIP_PATH\bin;C:\Strawberry\perl\bin;C:\Strawberry\c\bin;$env:PATH"

cmake -S . -B build-rocm -G Ninja `
  -DGGML_HIP=ON `
  -DAMDGPU_TARGETS=gfx1201 `
  -DGGML_HIP_MMQ_MFMA=ON `
  -DGGML_HIP_ROCWMMA_FATTN=ON `
  -DGGML_HIP_NO_VMM=ON `
  -DGGML_OPENMP=OFF `
  -DCMAKE_C_COMPILER="$env:HIP_PATH\bin\clang.exe" `
  -DCMAKE_CXX_COMPILER="$env:HIP_PATH\bin\clang++.exe" `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-rocm -j 4 --target llama-server
```

Both ROCm routes use clang from the SDK but still need the Windows SDK and MSVC
host libraries. Missing `kernel32.lib`, `msvcrtd.lib`, or similar files indicates an
incomplete Build Tools environment. The fork includes rocWMMA 7.1 headers under
`third_party/rocwmma`; no separate rocWMMA SDK install is required for the
command above.

## Focused targets

```powershell
cmake --build build-vulkan -j 4 --target llama-server
cmake --build build-vulkan -j 4 --target test-backend-ops
```

## Validation safety

Do not use `llama-server --version`/`--help`, `hipMemGetInfo`, hard process
termination or `bash scripts/stage-vulkan-dlls.sh` as build checks. Prefer CMake
target success, Python syntax checks, `ctest` and a user-approved server run.

See [Supported Backends](SUPPORTED_BACKENDS.md) for the backend allowlist.
