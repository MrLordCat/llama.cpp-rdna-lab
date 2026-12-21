#Requires -Version 7.0

<#
.SYNOPSIS
  Check the lab environments and build plans without building or using a GPU.
.EXAMPLE
  pwsh -NoProfile -File scripts/lab/selftest.ps1
#>
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$pwsh = Join-Path $PSHOME 'pwsh.exe'
$envScript = Join-Path $PSScriptRoot 'env.ps1'
$buildScript = Join-Path $PSScriptRoot 'build.ps1'
$script:passed = 0
$script:failed = 0

function Report-LabCheck([string]$name, [bool]$ok, [string]$detail) {
    if ($ok) {
        $script:passed++
        Write-Host "PASS $($name): $detail"
    } else {
        $script:failed++
        Write-Host "FAIL $($name): $detail"
    }
}

$required = @{
    cpu = @('cmake', 'ninja', 'gcc', 'g++', 'windres')
    vulkan = @('cmake', 'ninja', 'gcc', 'g++', 'windres', 'glslc')
    rocm = @('cmake', 'ninja', 'clang', 'clang++', 'rc', 'bitcode',
        'amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll')
}
$flags = @{
    cpu = @('-G Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=', '-DCMAKE_CXX_COMPILER=',
        '-DGGML_VULKAN=OFF', '-DGGML_HIP=OFF', '-DGGML_RPC=OFF')
    vulkan = @('-G Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=', '-DCMAKE_CXX_COMPILER=',
        '-DGGML_VULKAN=ON', '-DGGML_HIP=OFF', '-DGGML_RPC=ON')
    rocm = @('-G Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_HIP=ON', '-DAMDGPU_TARGETS=gfx1201',
        '-DGGML_HIP_ROCWMMA_FATTN=ON', '-DGGML_HIP_NO_VMM=ON', '-DGGML_OPENMP=OFF',
        '-DCMAKE_C_COMPILER=', '-DCMAKE_CXX_COMPILER=', '-DCMAKE_RC_COMPILER=',
        '--rocm-device-lib-path=', '-DBUILD_SHARED_LIBS=ON')
}
$quotedEnvScript = "'" + $envScript.Replace("'", "''") + "'"

foreach ($scriptName in @('env.ps1', 'build.ps1', 'selftest.ps1')) {
    $command = Get-Command (Join-Path $PSScriptRoot $scriptName)
    $helpContent = $command.ScriptBlock.Ast.GetHelpContent()
    $ok = $null -ne $helpContent -and -not [string]::IsNullOrWhiteSpace($helpContent.Synopsis)
    Report-LabCheck "$scriptName help" $ok 'comment-based synopsis'
}

foreach ($profile in @('cpu', 'vulkan', 'rocm')) {
    $lines = @(& $pwsh -NoProfile -File $envScript -Profile $profile -Print 2>&1 | ForEach-Object { "$_" })
    $code = $LASTEXITCODE
    Report-LabCheck "$profile env exit" ($code -eq 0) "exit $code"
    $resolved = @{}
    foreach ($line in $lines) {
        if ($line -match '^(.+?) \| (.+) \| exists=(yes|no)$') {
            $resolved[$Matches[1]] = @{ Path = $Matches[2]; Exists = $Matches[3] }
        }
    }
    foreach ($name in $required[$profile]) {
        $kind = if ($name -eq 'bitcode') { 'Container' } else { 'Leaf' }
        $ok = $resolved.ContainsKey($name) -and $resolved[$name].Exists -eq 'yes' -and
            (Test-Path -LiteralPath $resolved[$name].Path -PathType $kind -ErrorAction SilentlyContinue)
        $detail = if ($ok) { 'exists' } else { 'missing, not reported, or wrong type' }
        Report-LabCheck "$profile $name" $ok $detail
    }

    $dryLines = @(& $pwsh -NoProfile -File $buildScript -Profile $profile -DryRun 2>&1 | ForEach-Object { "$_" })
    $dryCode = $LASTEXITCODE
    Report-LabCheck "$profile dry-run exit" ($dryCode -eq 0) "exit $dryCode"
    $configure = @($dryLines | Where-Object { $_ -like 'configure (*' } | Select-Object -First 1)
    $missingFlags = @($flags[$profile] | Where-Object { -not $configure.Count -or -not $configure[0].Contains($_) })
    $detail = if ($missingFlags.Count) { "missing $($missingFlags -join ', ')" } else { 'all required flags present' }
    Report-LabCheck "$profile configure flags" ($missingFlags.Count -eq 0) $detail
    $buildLine = @($dryLines | Where-Object { $_ -like 'build: cmake --build *' })
    Report-LabCheck "$profile build command" ($buildLine.Count -eq 1) 'one build command'

    $probe = @'
$ErrorActionPreference = 'Stop'
$profileBefore = $PROFILE
$envNames = @('PATH', 'LAB_MANAGED_PATH', 'LAB_PROFILE', 'LAB_MINGW_BIN', 'LAB_RC_COMPILER', 'HIP_PATH', 'ROCM_PATH', 'VULKAN_SDK')
$before = @{}
foreach ($name in $envNames) { $before[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
. __ENV__ -Profile __PROFILE__ -Print | Out-Null
foreach ($name in $envNames) {
    if ($before[$name] -cne [Environment]::GetEnvironmentVariable($name, 'Process')) { throw "-Print changed $name" }
}
. __ENV__ -Profile __PROFILE__
$once = $env:PATH
. __ENV__ -Profile __PROFILE__
if ($once -cne $env:PATH) { throw 'PATH changed on the second dot-source' }
if ($profileBefore -cne $PROFILE) { throw 'PowerShell automatic PROFILE changed' }
$managed = @($env:LAB_MANAGED_PATH -split ';' | Where-Object { $_ })
$parts = @($env:PATH -split ';' | Where-Object { $_ })
if ($managed.Count -lt 1) { throw 'no managed PATH entries' }
for ($i = 0; $i -lt $managed.Count; $i++) {
    $dir = $managed[$i].Replace('/', '\').TrimEnd('\')
    $matches = @($parts | Where-Object { $_.Replace('/', '\').TrimEnd('\') -ieq $dir })
    if ($matches.Count -ne 1 -or $parts[$i].Replace('/', '\').TrimEnd('\') -ine $dir) {
        throw "wrong count or position for $dir"
    }
}
'OK'
'@
    $probe = $probe.Replace('__ENV__', $quotedEnvScript).Replace('__PROFILE__', $profile)
    $probeLines = @(& $pwsh -NoProfile -Command $probe 2>&1 | ForEach-Object { "$_" })
    $probeCode = $LASTEXITCODE
    $probeOk = $probeCode -eq 0 -and $probeLines[-1] -eq 'OK'
    $detail = if ($probeOk) { 'unique, stable, ordered; -Print is read-only' } else { $probeLines -join ' ' }
    Report-LabCheck "$profile PATH" $probeOk $detail
}

$targetArgs = @('-NoProfile', '-File', $buildScript, '-Profile', 'cpu', '-Targets',
    'llama-server', 'llama-bench', '-DryRun')
$targetLines = @(& $pwsh @targetArgs 2>&1 | ForEach-Object { "$_" })
$targetCode = $LASTEXITCODE
$targetBuild = @($targetLines | Where-Object { $_ -like 'build: cmake --build *' })
$targetOk = $targetCode -eq 0 -and $targetBuild.Count -eq 1 -and
    $targetBuild[0].Contains('--target llama-server --target llama-bench') -and
    -not $targetBuild[0].Contains('--target llama-cli')
Report-LabCheck 'File multiple targets' $targetOk "exit $targetCode"

$targetArgs = @('-NoProfile', '-File', $buildScript, '-Profile', 'cpu', '-Targets',
    'llama-server,llama-bench', '-DryRun')
$targetLines = @(& $pwsh @targetArgs 2>&1 | ForEach-Object { "$_" })
$targetCode = $LASTEXITCODE
$targetBuild = @($targetLines | Where-Object { $_ -like 'build: cmake --build *' })
$targetOk = $targetCode -eq 0 -and $targetBuild.Count -eq 1 -and
    $targetBuild[0].Contains('--target llama-server --target llama-bench')
Report-LabCheck 'File comma-separated targets' $targetOk "exit $targetCode"

$switchProbe = @'
$ErrorActionPreference = 'Stop'
$all = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($p in @('vulkan', 'rocm', 'cpu')) {
    . __ENV__ -Profile $p
    foreach ($dir in @($env:LAB_MANAGED_PATH -split ';' | Where-Object { $_ })) {
        [void]$all.Add($dir.Replace('/', '\').TrimEnd('\'))
    }
}
$current = @($env:LAB_MANAGED_PATH -split ';' | Where-Object { $_ } | ForEach-Object { $_.Replace('/', '\').TrimEnd('\') })
$path = @($env:PATH -split ';' | Where-Object { $_ } | ForEach-Object { $_.Replace('/', '\').TrimEnd('\') })
foreach ($dir in $all) {
    $count = @($path | Where-Object { $_ -ieq $dir }).Count
    if (($current -icontains $dir -and $count -ne 1) -or ($current -inotcontains $dir -and $count -ne 0)) {
        throw "stale or duplicated PATH entry $dir (count $count)"
    }
}
if ($path[0] -ine $current[0]) { throw 'current profile is not first' }
'OK'
'@
$switchProbe = $switchProbe.Replace('__ENV__', $quotedEnvScript)
$switchLines = @(& $pwsh -NoProfile -Command $switchProbe 2>&1 | ForEach-Object { "$_" })
$switchCode = $LASTEXITCODE
$switchOk = $switchCode -eq 0 -and $switchLines[-1] -eq 'OK'
$detail = if ($switchOk) { 'vulkan -> rocm -> cpu' } else { $switchLines -join ' ' }
Report-LabCheck 'profile switching' $switchOk $detail

Write-Host "selftest: $script:passed passed, $script:failed failed"
if ($script:failed) { exit 1 }
exit 0
