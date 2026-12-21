#Requires -Version 7.0

<#
.SYNOPSIS
  Configure if needed and build one lab profile.
.DESCRIPTION
  Resolves the build environment, runs CMake and Ninja from the repository root,
  and writes the complete output to build_logs/build-<profile>.log. Existing
  CMake caches are preserved unless -Reconfigure is specified. No executable
  produced by the build is run.
.EXAMPLE
  pwsh -NoProfile -File scripts/lab/build.ps1 -Profile cpu
.EXAMPLE
  .\scripts\lab\build.ps1 -Profile vulkan -Targets llama-server,rpc-server -Jobs 8
.EXAMPLE
  .\scripts\lab\build.ps1 -Profile rocm -BuildDir build-rocm-new -DryRun
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory)]
    [ValidateSet('cpu', 'vulkan', 'rocm')]
    [string]$Profile,

    [string[]]$Targets,
    [ValidateRange(0, 2147483647)]
    [int]$Jobs = 0,
    [string]$BuildDir,
    [switch]$Reconfigure,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments, DontShow)]
    [string[]]$AdditionalTargets
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$start = Get-Date
$repo = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
# llama-perplexity is a default GPU target because lab kld and lab gate run it: the Vulkan executables
# link llama statically, so a target left out keeps the old code (a fix looked like no change in V175)
$defaults = @{
    cpu = @{ Dir = 'build-cpu'; Targets = @('llama-server', 'llama-cli', 'llama-bench') }
    vulkan = @{ Dir = 'build-vulkan-gcc16'; Targets = @('llama-server', 'llama-bench', 'llama-perplexity', 'rpc-server') }
    rocm = @{ Dir = 'build-rocm102'; Targets = @('llama-server', 'llama-bench', 'llama-perplexity') }
}
if (-not $BuildDir) { $BuildDir = $defaults[$Profile].Dir }
if ($AdditionalTargets) {
    if (-not $PSBoundParameters.ContainsKey('Targets')) {
        throw 'Extra target names require -Targets.'
    }
    $Targets = @($Targets) + @($AdditionalTargets)
}
if ($Targets) {
    $Targets = @($Targets | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
}
if (-not $Targets -or $Targets.Count -eq 0) { $Targets = $defaults[$Profile].Targets }
if ($Jobs -eq 0) { $Jobs = [Environment]::ProcessorCount }
$buildPath = [System.IO.Path]::GetFullPath($BuildDir, $repo)
$exitCode = 1
$writer = $null
$state = @{
    Errors = 0
    Tail = [System.Collections.Generic.Queue[string]]::new()
}

function Format-LabCommand([string[]]$commandArguments) {
    $parts = @('cmake') + @($commandArguments)
    return (($parts | ForEach-Object {
        if ($_ -match '\s|"' -or $_.Contains("'")) { "'" + $_.Replace("'", "''") + "'" } else { $_ }
    }) -join ' ')
}

function Test-LabBuildIdle {
    $running = @(Get-Process llama-server,llama-bench,llama-perplexity,test-backend-ops,rpc-server -ErrorAction SilentlyContinue)
    if ($running.Count) {
        $names = ($running | ForEach-Object { "$($_.ProcessName) (PID $($_.Id))" }) -join ', '
        throw "Refusing to build while these processes are running: $names"
    }
}

function Invoke-LabCmake([string[]]$commandArguments, [bool]$isBuild) {
    $display = Format-LabCommand $commandArguments
    Write-Host $display
    $writer.WriteLine("> $display")
    & $cmake @commandArguments 2>&1 | ForEach-Object {
        $line = "$_"
        $writer.WriteLine($line)
        if ($line -match 'error|FAILED:|CMake Error' -and $state.Errors -lt 40) {
            Write-Host $line
            $state.Errors++
        }
        if ($isBuild) {
            $state.Tail.Enqueue($line)
            if ($state.Tail.Count -gt 5) { [void]$state.Tail.Dequeue() }
        }
    }
    return $LASTEXITCODE
}

Push-Location $repo
try {
    . (Join-Path $PSScriptRoot 'env.ps1') -Profile $Profile
    $cmake = Join-Path $env:LAB_MINGW_BIN 'cmake.exe'
    $mingwForward = $env:LAB_MINGW_BIN.Replace('\', '/')
    $configureArgs = @(
        '-S', '.', '-B', $BuildDir, '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release'
    )
    if ($Profile -in @('cpu', 'vulkan')) {
        $configureArgs += @(
            "-DCMAKE_C_COMPILER=$mingwForward/gcc.exe",
            "-DCMAKE_CXX_COMPILER=$mingwForward/g++.exe",
            "-DCMAKE_RC_COMPILER=$mingwForward/windres.exe",
            '-DBUILD_SHARED_LIBS=OFF',
            '-DGGML_HIP=OFF'
        )
        if ($Profile -eq 'cpu') {
            $configureArgs += @('-DGGML_VULKAN=OFF', '-DGGML_RPC=OFF')
        } else {
            $configureArgs += @('-DGGML_VULKAN=ON', '-DGGML_RPC=ON')
        }
    } else {
        $sdkForward = $env:ROCM_PATH.Replace('\', '/')
        $rcForward = $env:LAB_RC_COMPILER.Replace('\', '/')
        $bitcode = "$sdkForward/lib/llvm/amdgcn/bitcode"
        $deviceFlag = if ($bitcode -match '\s') {
            '--rocm-device-lib-path=' + [char]34 + $bitcode + [char]34
        } else { "--rocm-device-lib-path=$bitcode" }
        $configureArgs += @(
            '-DGGML_VULKAN=OFF', '-DGGML_RPC=OFF',
            '-DGGML_HIP=ON', '-DAMDGPU_TARGETS=gfx1201',
            '-DGGML_HIP_ROCWMMA_FATTN=ON', '-DGGML_HIP_NO_VMM=ON',
            '-DGGML_OPENMP=OFF',
            "-DCMAKE_C_COMPILER=$sdkForward/lib/llvm/bin/clang.exe",
            "-DCMAKE_CXX_COMPILER=$sdkForward/lib/llvm/bin/clang++.exe",
            "-DCMAKE_RC_COMPILER=$rcForward",
            "-DCMAKE_CXX_FLAGS=$deviceFlag",
            '-DBUILD_SHARED_LIBS=ON'
        )
    }
    $buildArgs = @('--build', $BuildDir, '-j', "$Jobs")
    foreach ($target in $Targets) { $buildArgs += @('--target', $target) }
    $configureNeeded = $Reconfigure -or -not (Test-Path -LiteralPath (Join-Path $buildPath 'CMakeCache.txt') -PathType Leaf)

    if ($DryRun) {
        $configureState = if ($configureNeeded) { 'would run' } else { 'would be skipped; cache exists' }
        Write-Host "configure ($configureState): $(Format-LabCommand $configureArgs)"
        Write-Host "build: $(Format-LabCommand $buildArgs)"
        $exitCode = 0
    } else {
        Test-LabBuildIdle
        $logDir = Join-Path $repo 'build_logs'
        if (-not (Test-Path -LiteralPath $logDir -PathType Container)) {
            [void](New-Item -ItemType Directory -Path $logDir)
        }
        $logPath = Join-Path $logDir "build-$Profile.log"
        $writer = [System.IO.StreamWriter]::new($logPath, $false, [System.Text.UTF8Encoding]::new($false))
        Write-Host "log: $logPath"
        $exitCode = 0
        if ($configureNeeded) { $exitCode = Invoke-LabCmake $configureArgs $false }
        if ($exitCode -eq 0) {
            Test-LabBuildIdle
            $exitCode = Invoke-LabCmake $buildArgs $true
        }
        if ($state.Tail.Count) {
            Write-Host 'Last 5 build output lines:'
            foreach ($line in $state.Tail) { Write-Host $line }
        } else {
            Write-Host 'Build output: none.'
        }
        if ($exitCode -eq 0 -and $Profile -eq 'rocm') {
            $bin = Join-Path $buildPath 'bin'
            if (-not (Test-Path -LiteralPath $bin -PathType Container)) {
                [void](New-Item -ItemType Directory -Path $bin -Force)
            }
            foreach ($dll in @('amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll')) {
                $source = Get-Item -LiteralPath (Join-Path $env:ROCM_PATH "bin/$dll")
                $destination = Join-Path $bin $dll
                $existing = Get-Item -LiteralPath $destination -ErrorAction SilentlyContinue
                if (-not $existing -or $existing.Length -ne $source.Length -or
                    $existing.LastWriteTimeUtc -ne $source.LastWriteTimeUtc) {
                    Copy-Item -LiteralPath $source.FullName -Destination $destination -Force
                    Write-Host "DLL $($dll): copied"
                } else {
                    Write-Host "DLL $($dll): up to date"
                }
            }
        }
    }
} catch {
    Write-Host "error: $($_.Exception.Message)"
    if ($writer) { $writer.WriteLine("error: $($_.Exception.Message)") }
    if ($exitCode -eq 0) { $exitCode = 1 }
} finally {
    if ($writer) { $writer.Dispose() }
    if (-not $DryRun) {
        foreach ($target in $Targets) {
            $exe = Join-Path $buildPath "bin/$target.exe"
            $file = Get-Item -LiteralPath $exe -ErrorAction SilentlyContinue
            if ($file) {
                $status = if ($file.LastWriteTimeUtc -gt $start.ToUniversalTime()) { 'rebuilt' } else { 'up to date' }
                Write-Host "$exe | $($file.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss.fff')) | $status"
            } else {
                Write-Host "$exe | MISSING"
                if ($exitCode -eq 0) { $exitCode = 1 }
            }
        }
        $status = if ($exitCode -eq 0) { 'OK' } else { 'FAILED' }
        $elapsed = ((Get-Date) - $start).TotalSeconds
        Write-Host ('build {0}: {1} (exit {2}) in {3:F1} s' -f $Profile, $status, $exitCode, $elapsed)
    }
    Pop-Location
}
exit $exitCode
