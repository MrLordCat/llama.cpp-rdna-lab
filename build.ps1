<#
.SYNOPSIS
  Build llama-server with the Vulkan backend on Windows (MinGW-w64 GCC + Ninja).

.DESCRIPTION
  Checks the tools, configures build-vulkan, builds llama-server and copies the MinGW
  runtime DLLs next to it, so the server starts from any terminal.

  Needs: the AMD driver, the Vulkan SDK (https://vulkan.lunarg.com), CMake, Ninja and
  MinGW-w64 GCC 13+ (e.g. https://winlibs.com, UCRT build). Put the MinGW `bin` folder
  on PATH or pass -MinGW <folder>.

.EXAMPLE
  .\build.ps1
  .\build.ps1 -MinGW C:\mingw64\bin -Jobs 8
  .\build.ps1 -Clean
#>
param(
    [string]$BuildDir = 'build-vulkan',
    [string]$MinGW = '',
    [int]$Jobs = 0,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Need([string]$tool, [string]$hint) {
    $c = Get-Command $tool -ErrorAction SilentlyContinue
    if (-not $c) { Write-Host "missing: $tool - $hint" -ForegroundColor Red; exit 1 }
    return $c.Source
}

if ($MinGW) { $env:PATH = "$MinGW;$env:PATH" }
if ($env:VULKAN_SDK -and (Test-Path "$env:VULKAN_SDK\Bin")) { $env:PATH = "$env:VULKAN_SDK\Bin;$env:PATH" }

$cmake = Need 'cmake' 'install CMake 3.21+ (https://cmake.org/download)'
$ninja = Need 'ninja' 'install Ninja (https://github.com/ninja-build/ninja/releases) and put it on PATH'
$gcc   = Need 'g++' 'install MinGW-w64 GCC (https://winlibs.com, UCRT) and pass -MinGW <its bin folder>'
$glslc = Need 'glslc' 'install the Vulkan SDK (https://vulkan.lunarg.com); it sets VULKAN_SDK'
$gccBin = Split-Path $gcc
Write-Host "cmake : $cmake"
Write-Host "g++   : $gcc ($((& g++ -dumpversion) | Select-Object -First 1))"
Write-Host "glslc : $glslc"

if ($Jobs -le 0) { $Jobs = [Environment]::ProcessorCount }
if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }

& cmake -S . -B $BuildDir -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DLLAMA_BUILD_TESTS=OFF
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
& cmake --build $BuildDir --target llama-server -j $Jobs
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

# MinGW executables need the compiler's runtime DLLs beside them or on PATH: copy every DLL the server
# imports from the compiler folder, and their own imports (winlibs' libgomp needs libdl, for example)
$bin = Join-Path $BuildDir 'bin'
$objdump = Join-Path $gccBin 'objdump.exe'
$queue = New-Object System.Collections.Queue
$queue.Enqueue((Join-Path $bin 'llama-server.exe'))
$copied = @{}
while ($queue.Count -gt 0) {
    $file = $queue.Dequeue()
    $imports = @()
    if (Test-Path $objdump) {
        $imports = & $objdump -p $file | Select-String 'DLL Name: (\S+)' | ForEach-Object { $_.Matches[0].Groups[1].Value }
    } else {
        $imports = @('libstdc++-6.dll', 'libgcc_s_seh-1.dll', 'libwinpthread-1.dll', 'libgomp-1.dll', 'libdl.dll')
    }
    foreach ($dll in $imports) {
        $src = Join-Path $gccBin $dll
        if (-not $copied.ContainsKey($dll) -and (Test-Path $src)) {
            Copy-Item $src $bin -Force
            $copied[$dll] = $true
            $queue.Enqueue($src)
        }
    }
}
Write-Host "runtime DLLs copied: $(($copied.Keys | Sort-Object) -join ', ')"
Write-Host ''
Write-Host "built: $(Join-Path $bin 'llama-server.exe')" -ForegroundColor Green
Write-Host 'next : .\serve.ps1 q6   (or q4, qwen38; add -DryRun to only see the plan)'
