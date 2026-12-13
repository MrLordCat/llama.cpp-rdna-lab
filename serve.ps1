<#
.SYNOPSIS
  Start llama-server for a known model with settings picked for this machine.

.DESCRIPTION
  Reads the GPUs (llama-server --list-devices: total and free memory, the desktop
  included on Windows), the RAM, and picks where the weights, the KV cache and the
  MoE experts go:

    full     - everything on the GPUs
    kv-ram   - attention KV in RAM (D158)
    experts  - KV and some expert layers in RAM, the rest of a one-card Qwen4 on disk (D159/D160)

  Prints the plan and the command, then runs it (Ctrl+C stops the server).

.EXAMPLE
  .\serve.ps1 q6            # Qwen4-35B-A3B Q6, 98K context
  .\serve.ps1 q4 -Mtp       # Qwen4 Q4 with MTP (ngram-mod drafts are on by default; -NoNgram turns them off)
  .\serve.ps1 qwen38 -DryRun
  .\serve.ps1 q6 -Devices Vulkan2 -Ctx 65536
#>
param(
    [Parameter(Position = 0)][ValidateSet('q6', 'q4', 'qwen38')][string]$Model = 'q6',
    [int]$Ctx = 0,
    [switch]$Mtp,
    [switch]$NoNgram,
    [string]$Devices = '',
    [string]$Bin = '',
    [string]$ModelPath = '',
    [string]$Listen = '127.0.0.1',
    [int]$Port = 8080,
    [int]$Threads = 0,
    [switch]$DryRun,
    [string[]]$Extra = @()
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# --------------------------------------------------------------------------- models
# W: weight MiB on the GPUs (input embedding and PLE table stay on the CPU), E: one layer of experts,
# S: its 64-slot VRAM cache, L: layers, kv/idx: KiB per token of f8 KV / indexer cache (all layers),
# rs: recurrent state MiB per card, attn: attention (KV) layers.
$presets = @{
    q6 = @{ name = 'Qwen4-35B-A3B UD-Q6_K_XL'; moe = $true; W = 27792; E = 636; S = 159; L = 40; kv = 10; idx = 2.66; rs = 37; attn = 10
            file = 'models/Qwen4-35B-A3B/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
            hf = 'hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/Qwen4-35B-A3B' }
    q4 = @{ name = 'Qwen4-35B-A3B UD-Q4_K_M'; moe = $true; W = 21674; E = 459; S = 112; L = 40; kv = 10; idx = 2.66; rs = 37; attn = 10
            file = 'models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
            hf = 'hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B' }
    qwen38 = @{ name = 'Qwen3.8-27B (dense)'; moe = $false; kv = 32; kvq4 = 18; rs = 150; attn = 16
            file = 'models/Qwen3.8-27B-UD-IQ4_XS.gguf'; file2 = 'models/Qwen3.8-27B-UD-Q4_K_M.gguf'
            hf = 'hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-IQ4_XS*" --local-dir models'
            hf2 = 'hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*" --local-dir models' }
}
$p = $presets[$Model]

# --------------------------------------------------------------------------- binary
if (-not $Bin) {
    foreach ($c in @('build-vulkan/bin/llama-server.exe', 'build/bin/llama-server.exe')) { if (Test-Path $c) { $Bin = $c; break } }
    if (-not $Bin) {
        $found = Get-ChildItem -Directory -Filter 'build*' | ForEach-Object { Join-Path $_.FullName 'bin/llama-server.exe' } |
            Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($found) { $Bin = $found }
    }
}
if (-not $Bin -or -not (Test-Path $Bin)) { throw 'llama-server not found: run .\build.ps1 first, or pass -Bin <path>' }
$Bin = (Resolve-Path $Bin).Path

# --------------------------------------------------------------------------- GPUs and RAM
if (Get-Process llama-server -ErrorAction SilentlyContinue) {
    throw 'another llama-server is running; stop it first (its memory would count as taken)'
}
$gpus = @()
foreach ($line in (& $Bin --list-devices 2>&1 | ForEach-Object { "$_" })) {
    if ($line -match '^\s*(\w+\d+): (.+) \((\d+) MiB, (\d+) MiB free\)') {
        $gpu = [pscustomobject]@{ dev = $Matches[1]; name = $Matches[2]; total = [int]$Matches[3]; free = [int]$Matches[4] }
        # integrated GPUs share the RAM ("AMD Radeon(TM) Graphics", "Radeon 780M Graphics", "Intel(R) UHD Graphics")
        if ($gpu.name -match 'Graphics\s*$' -and $gpu.name -notmatch '\bRX\b') { continue }
        $gpus += $gpu
    }
}
if ($Devices) {
    $want = $Devices -split ','
    $gpus = @($want | ForEach-Object { $d = $_; $gpus | Where-Object { $_.dev -eq $d } })
} else {
    # most free memory first: the card without the desktop takes the front of the split
    $gpus = @($gpus | Sort-Object free -Descending | Select-Object -First 2)
}
if ($gpus.Count -eq 0) { throw 'no discrete GPU found (llama-server --list-devices)' }
$ramMiB = [int]((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1MB)
if ($Threads -le 0) { $Threads = [int](Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum }

# --------------------------------------------------------------------------- model file
$file = if ($ModelPath) { $ModelPath } else { $p.file }
if ($Model -eq 'qwen38' -and -not $ModelPath -and $gpus.Count -ge 2 -and (Test-Path $p.file2)) { $file = $p.file2 }
if (-not (Test-Path $file)) {
    Write-Host "model not found: $file" -ForegroundColor Yellow
    Write-Host 'download it with:'
    Write-Host "  pip install -U huggingface_hub"
    Write-Host "  $(if ($Model -eq 'qwen38' -and $gpus.Count -ge 2) { $p.hf2 } else { $p.hf })"
    exit 1
}

# --------------------------------------------------------------------------- plan
$n = $gpus.Count
$env_ = [ordered]@{ GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM = '1' }
$args_ = @()
$kvType = 'f8_e4m3'
$batch = 8192; $ubatch = 1024
$tier = 'full'
$ts = @()
$notes = @()
if ($Mtp -and $p.moe -and $n -lt 2) {
    # D164: its layer (0.5-0.8 GB), KV and draft buffers push expert layers to RAM and disk; Qwen4 Q4 wrote 53.6 t/s with MTP, 62.2 without
    $Mtp = $false
    $notes += 'MTP is off: on one card its layer takes VRAM from the experts, and Qwen4 wrote slower with it than without'
}

function Split-Weights([double[]]$budget, [double]$weights) {
    # layer split proportional to what each card can still take after its own buffers
    $sum = ($budget | Measure-Object -Sum).Sum
    return @($budget | ForEach-Object { [math]::Max(1, [math]::Round(10 * $_ / $sum)) })
}

if ($p.moe) {
    if ($Ctx -le 0) { $Ctx = 98304 }
    $ctxK = $Ctx / 1024.0
    $mtpCost = 0; if ($Mtp) { $mtpCost = 400 }
    if ($n -ge 2) {
        $ctxFull = $p.rs + $ctxK * ($p.kv + $p.idx) / $n
        $ctxHost = $p.rs + $ctxK * $p.idx / $n
        $budA = @($gpus | ForEach-Object { $_.free - 400 - $ctxFull - 221 })
        $budB = @($gpus | ForEach-Object { $_.free - 1100 - $ctxHost - 330 })
        $needA = $p.W + $mtpCost
        if (($budA | Measure-Object -Sum).Sum -ge $needA) {
            $tier = 'full'; $ts = Split-Weights $budA $p.W
        } else {
            $env_.LLAMA_VK_KV_HOST_LAYERS = "$($p.attn)"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
            $sumB = ($budB | Measure-Object -Sum).Sum
            if ($sumB -ge $needA) {
                $tier = 'kv-ram'; $ts = Split-Weights $budB $p.W
            } else {
                # expert layers of the last card (the most loaded one) go to RAM; the prefill ring costs ~1.5 layers once
                $ring = [math]::Round(1.55 * $p.E)
                $k = [math]::Ceiling(($needA + $ring - $sumB) / ($p.E - $p.S))
                $k = [math]::Min($k, [math]::Floor($p.L / 2))
                $first = $p.L - $k
                $env_.LLAMA_VK_EXPERTS_HOST = 'blk[.](' + ((($first)..($p.L - 1)) -join '|') + ')[.]ffn_.*_exps'
                $env_.GGML_VK_EXPERT_CACHE_SLOTS = '64'
                $tier = "experts ($k layers in RAM)"
                $b = @($budB); $b[$n - 1] += $k * ($p.E - $p.S) - $ring
                $ts = Split-Weights $b $p.W
            }
        }
    } else {
        # one card: last k layers of experts in VRAM, then RAM up to the pinned cap, the rest on disk
        $tier = 'experts'
        $batch = 4096; $ubatch = 4096
        $env_.LLAMA_VK_KV_HOST_LAYERS = "$($p.attn)"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        $env_.GGML_VK_EXPERT_CACHE_SLOTS = '64'
        $dense = $p.W - $p.L * $p.E
        $fixed = $dense + $p.L * $p.S + 37 + $ctxK * $p.idx + 2950 + $mtpCost
        $kv = [math]::Floor(($gpus[0].free - 400 - $fixed) / ($p.E - $p.S))
        if ($kv -lt 0) { throw "this card has $($gpus[0].free) MiB free; $($p.name) needs at least $([int]($fixed + 400)) MiB" }
        $kv = [math]::Min($kv, $p.L)
        $hostKv = $ctxK * $p.kv
        # Windows lets a GPU pin about half of the RAM; the disk layers also need free RAM as file cache
        # (D160: 19 Q6 layers 1714 t/s prefill, 20 layers 1058 t/s with 0.7 GB RAM left on 32 GB)
        $pinCap = 0.44 * $ramMiB - $hostKv
        $kr = [math]::Max(0, [math]::Min($p.L - $kv, [math]::Floor($pinCap / $p.E)))
        $kd = $p.L - $kv - $kr
        if ($kr -gt 0) { $env_.LLAMA_VK_EXPERTS_HOST = 'blk[.](' + ((0..($kr - 1)) -join '|') + ')[.]ffn_.*_exps' }
        if ($kd -gt 0) {
            $env_.LLAMA_VK_EXPERTS_DISK = 'blk[.](' + (($kr..($kr + $kd - 1)) -join '|') + ')[.]ffn_.*_exps'
            $notes += "experts of $kd layers are read from disk; for Q3_K/Q6_K tensors the first start writes a padded copy (up to ~$([math]::Ceiling($kd * $p.E / 1024)) GB) into <model>.vkpad next to the model"
        }
        $tier = "experts: $kv layers in VRAM, $kr in RAM, $kd on disk"
        $ts = @(1)
    }
} else {
    # dense Qwen3.8: f8 KV on the GPUs, else q4_0 KV, else KV layers in RAM
    $W = [int]((Get-Item $file).Length / 1MB * 0.937)
    if ($Ctx -le 0) { if ($n -ge 2) { $Ctx = 98304 } else { $Ctx = 49152 } }
    $ctxK = $Ctx / 1024.0
    $budget = (($gpus | ForEach-Object { $_.free - 400 - $p.rs - 130 }) | Measure-Object -Sum).Sum - $W
    $needF8 = $ctxK * $p.kv
    $needQ4 = $ctxK * $p.kvq4
    if ($Mtp -and $budget -lt $needQ4 + 300) {
        # D164: with the KV in RAM, MTP wrote 19.5 t/s at a 64K prompt on one card, plain decode 31.7
        $Mtp = $false
        $notes += 'MTP is off: with it the KV would not fit on the GPU, and MTP with the KV in RAM was slower than without; lower -Ctx to use MTP'
    }
    if ($Mtp) {
        # Vulkan keeps the last 8 (12 at 98K+) KV layers in f16 under MTP: +2 KiB per layer and token over f8
        $tail = 8; if ($Ctx -ge 98304) { $tail = 12 }
        $needF8 += $ctxK * 2 * $tail + 300
        $needQ4 += 300
    }
    if ($budget -ge $needF8) {
        $tier = 'full'
    } elseif ($budget -ge $needQ4) {
        $tier = 'full, q4_0 KV'; $kvType = 'q4_0'
        $notes += 'q4_0 KV keeps the whole context on the GPU (decode 3x faster than KV in RAM); lower -Ctx for f8 KV'
    } else {
        $h = [math]::Min($p.attn, [math]::Ceiling(($needF8 - $budget) / ($needF8 / $p.attn)))
        $env_.LLAMA_VK_KV_HOST_LAYERS = "$h"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        $tier = "kv-ram ($h of $($p.attn) KV layers in RAM)"
        $notes += 'decode reads the RAM-resident KV over PCIe on every token; a smaller -Ctx keeps it on the GPU'
    }
    if ($n -ge 2) { $ts = @($gpus | ForEach-Object { [math]::Max(1, $_.free - 1000) }) } else { $ts = @(1) }
}

$args_ += @('-m', $file, '-c', "$Ctx", '-fa', 'on', '-ctk', $kvType, '-ctv', $kvType, '-ngl', '999',
            '-dev', (($gpus | ForEach-Object { $_.dev }) -join ','), '-sm', 'layer', '-ts', ($ts -join ','),
            '-b', "$batch", '-ub', "$ubatch", '-t', "$Threads", '-np', '1', '-fit', 'off', '--jinja',
            '--host', $Listen, '--port', "$Port")
if ($env_.Contains('LLAMA_VK_EXPERTS_HOST') -or $env_.Contains('LLAMA_VK_EXPERTS_DISK')) {
    # the server keeps finished prompts in RAM (8 GiB by default); leave that RAM to pinned experts and file cache
    $args_ += @('--cache-ram', '2048')
    # pinned experts and the PLE table (10.7 GB for Q4) do not fit in RAM together: stream the table (D160)
    $env_.LLAMA_PLE_STREAM = '1'
}
# D165 S1: ngram-mod drafts what the conversation already holds (an agent rewriting a file). Next to MTP it
# takes the steps where it is sure: +10% on file edits, prose unchanged. Alone: edits +29% on average (a few
# rewrites whose matches break early run 7-17% slower), prose unchanged.
# Not with experts in RAM or on disk and no MTP: a long draft is verified as one batch, which streams every
# RAM-resident expert layer over PCIe; one rejected draft cost Q6 on one card 2.2 s (64K: 59.6 -> 39.5 tok/s).
# Next to MTP the drafts stay at 2 tokens and use the expert cache like decode.
$ngram = -not $NoNgram
$expertsOut = $env_.Contains('LLAMA_VK_EXPERTS_HOST') -or $env_.Contains('LLAMA_VK_EXPERTS_DISK')
if ($ngram -and $expertsOut -and -not $Mtp) {
    $ngram = $false
    $notes += 'ngram-mod is off: with experts in RAM a rejected draft streams them over PCIe'
}
$specTypes = @()
if ($ngram) { $specTypes += 'ngram-mod' }
if ($Mtp) { $specTypes += 'draft-mtp' }
if ($specTypes.Count -gt 0) { $args_ += @('--spec-type', ($specTypes -join ',')) }
if ($Mtp) {
    $draftN = 2; if (-not $p.moe) { $draftN = 3 }
    $args_ += @('--spec-draft-n-max', "$draftN")
}
$args_ += $Extra

# --------------------------------------------------------------------------- report
Write-Host "model : $($p.name)  ($file)"
foreach ($g in $gpus) { Write-Host ("GPU   : {0} {1}: {2} MiB, {3} MiB free" -f $g.dev, $g.name, $g.total, $g.free) }
Write-Host ("RAM   : {0} MiB, threads {1}" -f $ramMiB, $Threads)
Write-Host "plan  : $tier, context $Ctx, KV $kvType$(if ($Mtp) { ', MTP' })$(if ($ngram) { ', ngram-mod' })"
foreach ($nt in $notes) { Write-Host "note  : $nt" -ForegroundColor Yellow }
Write-Host ''
foreach ($k in $env_.Keys) { Write-Host "`$env:$k = '$($env_[$k])'" }
Write-Host ("& '{0}' {1}" -f $Bin, (($args_ | ForEach-Object { if ($_ -match '[\s|()\[\]*]') { "'$_'" } else { $_ } }) -join ' '))
Write-Host ''
if ($DryRun) { exit 0 }

foreach ($k in $env_.Keys) { Set-Item -Path "env:$k" -Value $env_[$k] }
Write-Host "starting; open http://$($Listen):$Port when it says 'server is listening'" -ForegroundColor Green
& $Bin @args_
