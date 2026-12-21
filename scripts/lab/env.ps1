#Requires -Version 7.0

<#
.SYNOPSIS
  Resolve the tools and set up one lab build environment.
.DESCRIPTION
  Dot-source this script to prepend the selected tools to the current session's
  PATH. Previously managed entries are removed when switching profiles. Use
  LAB_MINGW_BIN, VULKAN_SDK, LAB_ROCM_VENV and LAB_ROCM_SDK to override the
  default locations. -Print only reports the resolution; it changes no environment variables.
.PARAMETER LabEnvProfile
  Select the profile with -Profile. The alias protects PowerShell's automatic $PROFILE.
.PARAMETER LabEnvPrint
  Use -Print to report the resolved paths without changing the environment.
.EXAMPLE
  . .\scripts\lab\env.ps1 -Profile vulkan
.EXAMPLE
  pwsh -NoProfile -File scripts/lab/env.ps1 -Profile rocm -Print
#>
param(
    # The alias avoids overwriting PowerShell's automatic $PROFILE on dot-source.
    [Parameter(Mandatory)]
    [Alias('Profile')]
    [ValidateSet('cpu', 'vulkan', 'rocm')]
    [string]$LabEnvProfile,

    [Alias('Print')]
    [switch]$LabEnvPrint
)

& {
    param([string]$profileName, [bool]$printOnly)

    $repo = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
    $parent = Split-Path -Parent $repo

    function Full-LabPath([string]$path) {
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($path)
    }

    function Latest-LabVersionDirectory([string]$root, [string]$requiredChild) {
        $versions = @(Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
            ForEach-Object {
                [version]$version = $null
                if ([version]::TryParse($_.Name, [ref]$version) -and
                    (-not $requiredChild -or (Test-Path -LiteralPath (Join-Path $_.FullName $requiredChild) -PathType Leaf))) {
                    [pscustomobject]@{ Version = $version; Path = $_.FullName }
                }
            } | Sort-Object Version -Descending)
        if ($versions.Count) { return $versions[0].Path }
        return $null
    }

    $mingw = if ($env:LAB_MINGW_BIN) { Full-LabPath $env:LAB_MINGW_BIN } else {
        Join-Path $parent 'toolchains/winlibs-ucrt/mingw64/bin'
    }
    $items = [System.Collections.Generic.List[object]]::new()
    function Add-LabItem([string]$name, [string]$path, [string]$type, [string]$hint) {
        $items.Add([pscustomobject]@{
            Name = $name; Path = $path; Exists = (Test-Path -LiteralPath $path -PathType $type -ErrorAction SilentlyContinue)
            Hint = $hint
        })
    }

    Add-LabItem 'LAB_MINGW_BIN' $mingw 'Container' 'set LAB_MINGW_BIN'
    Add-LabItem 'cmake' (Join-Path $mingw 'cmake.exe') 'Leaf' 'set LAB_MINGW_BIN'
    Add-LabItem 'ninja' (Join-Path $mingw 'ninja.exe') 'Leaf' 'set LAB_MINGW_BIN'
    $profileDirs = @()

    if ($profileName -in @('cpu', 'vulkan')) {
        Add-LabItem 'gcc' (Join-Path $mingw 'gcc.exe') 'Leaf' 'set LAB_MINGW_BIN'
        Add-LabItem 'g++' (Join-Path $mingw 'g++.exe') 'Leaf' 'set LAB_MINGW_BIN'
        Add-LabItem 'windres' (Join-Path $mingw 'windres.exe') 'Leaf' 'set LAB_MINGW_BIN'
    }

    if ($profileName -eq 'vulkan') {
        $vulkan = if ($env:VULKAN_SDK) { Full-LabPath $env:VULKAN_SDK } else {
            $latest = Latest-LabVersionDirectory 'C:\VulkanSDK' ''
            if ($latest) { $latest } else { 'C:\VulkanSDK\<version>' }
        }
        $vulkanBin = Join-Path $vulkan 'Bin'
        Add-LabItem 'VULKAN_SDK' $vulkan 'Container' 'set VULKAN_SDK to the SDK root'
        Add-LabItem 'vulkan-bin' $vulkanBin 'Container' 'set VULKAN_SDK to the SDK root'
        Add-LabItem 'glslc' (Join-Path $vulkanBin 'glslc.exe') 'Leaf' 'set VULKAN_SDK to the SDK root'
        $profileDirs += $vulkanBin
    }

    if ($profileName -eq 'rocm') {
        $venv = if ($env:LAB_ROCM_VENV) { Full-LabPath $env:LAB_ROCM_VENV } else {
            Join-Path $parent 'rocm102-venv'
        }
        $sdk = if ($env:LAB_ROCM_SDK) { Full-LabPath $env:LAB_ROCM_SDK } else {
            Join-Path $venv 'Lib/site-packages/_rocm_sdk_devel'
        }
        $sdkBin = Join-Path $sdk 'bin'
        $kitBin = 'C:\Program Files (x86)\Windows Kits\10\bin'
        $rcKit = Latest-LabVersionDirectory $kitBin 'x64/rc.exe'
        $rc = if ($rcKit) { Join-Path $rcKit 'x64/rc.exe' } else { "$kitBin\<version>\x64\rc.exe" }
        Add-LabItem 'LAB_ROCM_VENV' $venv 'Container' 'set LAB_ROCM_VENV'
        Add-LabItem 'LAB_ROCM_SDK' $sdk 'Container' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        Add-LabItem 'rocm-bin' $sdkBin 'Container' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        Add-LabItem 'clang' (Join-Path $sdk 'lib/llvm/bin/clang.exe') 'Leaf' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        Add-LabItem 'clang++' (Join-Path $sdk 'lib/llvm/bin/clang++.exe') 'Leaf' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        Add-LabItem 'rc' $rc 'Leaf' 'install the Windows SDK with its x64 resource compiler'
        Add-LabItem 'bitcode' (Join-Path $sdk 'lib/llvm/amdgcn/bitcode') 'Container' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        foreach ($dll in @('amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll')) {
            Add-LabItem $dll (Join-Path $sdkBin $dll) 'Leaf' 'set LAB_ROCM_SDK or LAB_ROCM_VENV'
        }
        # Only the SDK bin: the venv Scripts folder holds the venv's python.exe and pip.exe, which would
        # shadow the system Python in a lab session; the build does not need it (clang and hip_DIR
        # come from the SDK itself).
        $profileDirs += $sdkBin
    }
    $profileDirs += $mingw

    function Normalize-LabPath([string]$path) {
        $value = [Environment]::ExpandEnvironmentVariables($path.Trim().Trim('"'))
        try { $value = Full-LabPath $value } catch { }
        return $value.Replace('/', '\').TrimEnd('\')
    }

    $remove = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($entry in @($env:LAB_MANAGED_PATH -split ';') + $profileDirs) {
        if ($entry) { [void]$remove.Add((Normalize-LabPath $entry)) }
    }
    $kept = [System.Collections.Generic.List[string]]::new()
    foreach ($entry in @($env:PATH -split ';')) {
        if ($entry -and -not $remove.Contains((Normalize-LabPath $entry))) { $kept.Add($entry) }
    }
    $newDirs = [System.Collections.Generic.List[string]]::new()
    $seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($entry in $profileDirs) {
        if ($seen.Add((Normalize-LabPath $entry))) { $newDirs.Add($entry) }
    }
    $finalPath = (@($newDirs) + @($kept)) -join ';'

    if ($printOnly) {
        foreach ($item in $items) {
            $exists = if ($item.Exists) { 'yes' } else { 'no' }
            Write-Output "$($item.Name) | $($item.Path) | exists=$exists"
        }
        Write-Output "PATH first entries: $((@($finalPath -split ';') | Select-Object -First 8) -join ' | ')"
    }
    $missing = @($items | Where-Object { -not $_.Exists })
    if ($missing.Count) {
        $details = ($missing | ForEach-Object { "$($_.Name): '$($_.Path)' ($($_.Hint))" }) -join '; '
        throw "Missing required $profileName build items: $details"
    }
    if ($printOnly) { return }

    $env:PATH = $finalPath
    $env:LAB_MANAGED_PATH = $newDirs -join ';'
    $env:LAB_PROFILE = $profileName
    $env:LAB_MINGW_BIN = $mingw
    if ($profileName -eq 'vulkan') { $env:VULKAN_SDK = $vulkan }
    if ($profileName -eq 'rocm') {
        $env:HIP_PATH = $sdk
        $env:ROCM_PATH = $sdk
        $env:LAB_RC_COMPILER = $rc
    }
} $LabEnvProfile ([bool]$LabEnvPrint)
