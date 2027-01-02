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
  .\serve.ps1 q4 -Mtp       # Qwen4 Q4 with MTP (ngram-v2 drafts are on by default; -NoNgram turns them off)
  .\serve.ps1 qwen38 -DryRun
  .\serve.ps1 qwen38 -Cards 1 -Ctx 262144      # one card: the one with the most room
  .\serve.ps1 q4 -Mtp -Cards 1 -Ctx 475136
  .\serve.ps1 q6 -Devices Vulkan1 -Ctx 65536   # a card by its name. Without one the ROCm build is taken if there is one, else Vulkan
  .\serve.ps1 nemochonk     # NemoChonk Nano 95B-A7B, 256K context: two 16 GB cards, 64 GB RAM, the ROCm build
  .\serve.ps1 muse          # Muse Glimmer 1.5 30B Q6, 256K context (up to 475K): two 16 GB cards, the ROCm build
  .\serve.ps1 q4 -Mtp -Loop 3   # Looped-Qwen4 (R217): the middle layers run 3 times. Off by default: it writes at 60% of the speed
  .\serve.ps1 q4 -Json      # the plan as one JSON object (for scripts), nothing started
#>
param(
    [Parameter(Position = 0)][ValidateSet('q6', 'q4', 'qwen38', 'nemochonk', 'muse')][string]$Model = 'q6',
    [int]$Ctx = 0,
    [switch]$Mtp,
    [switch]$NoNgram,
    [ValidateRange(0, 3)][int]$Loop = 0,   # Qwen4: passes over blocks 12-27, 2 or 3; 0 and 1: the plain model
    [ValidateRange(0, 2)][int]$Cards = 0,  # 1: use one card although there are two; 0: up to two
    [string[]]$Devices = @(),
    [string]$Bin = '',
    [string]$ModelPath = '',
    [string]$Listen = '127.0.0.1',
    [int]$Port = 8080,
    [int]$Threads = 0,
    [switch]$DryRun,
    # print the plan as one JSON object on stdout instead of the text report and exit (implies -DryRun);
    # scripts/lab reads it, so the scripts no longer parse the text with their own regexes
    [switch]$Json,
    [string[]]$Extra = @()
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# --------------------------------------------------------------------------- models
# W: weight MiB on the GPUs (input embedding and PLE table stay on the CPU), E: one layer of experts,
# S: its 64-slot VRAM cache, L: layers, kv/idx: KiB per token of f8 KV / indexer cache (all layers),
# rs: recurrent state MiB per card, attn: attention (KV) layers.
# Two cards (D168): lw / ex: file MiB of each layer / of its experts, out: output layer, mtpw: MTP block (blk.L),
# one: VRAM MiB of everything but the experts on one card, emb: token_embd, pad: what the Vulkan buffers add (Q6_K rows are padded); the KV layers are every 4th, from 3.
$presets = @{
    q6 = @{ name = 'Qwen4-35B-A3B UD-Q6_K_XL'; moe = $true; W = 27792; E = 636; S = 159; L = 40; kv = 10; idx = 2.66; rs = 37; attn = 10
            lw = @(678, 718, 678, 674) + @(678, 678, 678, 674) * 9; ex = @(630) * 40; one = 2442; out = 519.5; mtpw = 873; emb = 515.3; pad = 1.009
            file = 'models/Qwen4-35B-A3B/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
            hf = 'hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/Qwen4-35B-A3B' }
    q4 = @{ name = 'Qwen4-35B-A3B UD-Q4_K_M'; moe = $true; W = 21674; E = 459; S = 112; L = 40; kv = 10; idx = 2.66; rs = 37; attn = 10
            lw = @(496, 536, 496, 492, 496, 496, 496, 492) + @(512, 512, 512, 508) * 6 + @(610, 610, 610, 606) * 2
            ex = @(448) * 8 + @(464) * 24 + @(562) * 8; one = 2442; out = 519.5; mtpw = 566; emb = 333.4; pad = 1.0015
            file = 'models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
            hf = 'hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B' }
    qwen38 = @{ name = 'Qwen3.8-27B (dense)'; moe = $false; kv = 32; kvq4 = 18; rs = 150; attn = 16; ctxMax = 262144
            # R192, both cards on every layer: peak MiB of the fuller card besides half of the weights at a prompt batch of 1024,
            # MiB per 1K of context, and the same with MTP. Measured at 128K and 262K
            tpFix = 1590; tpK = 16; tpFixMtp = 2960; tpKMtp = 18.3
            # what larger prompt batches add. Each card computes a batch in two parts, and small parts read slowly: a prompt of
            # 100K tokens at 1360 / 1680 t/s with 1024 / 4096
            tpUb = [ordered]@{ 4096 = 810; 2048 = 270; 1024 = 0 }
            file = 'models/Qwen3.8-27B-UD-IQ4_XS.gguf'; file2 = 'models/Qwen3.8-27B-UD-Q4_K_M.gguf'
            hf = 'hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-IQ4_XS*" --local-dir models'
            hf2 = 'hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*" --local-dir models' }
    # R190: dense, no MTP block. lw / out: MiB of a layer / of the output layer (token_embd stays in RAM); fix: what a
    # card holds besides the weights and the KV that grows (window cache, buffers, runtime); kvK: MiB per 1K of context of
    # one global layer (every 4th, from 3) with f16 keys and f8 values, and with both in f8. Measured at 128K, 256K, 475K
    muse = @{ name = 'Muse-Glimmer-1.5-30B UD-Q6_K_XL'; moe = $false; L = 52; lw = 434.85; out = 1042; fix = @(1460, 1390)
            kvK = [ordered]@{ f16 = 0.75; f8_e4m3 = 0.5 }; ctx = 262144
            # R191: with both cards on every layer, what each of them holds besides half of the KV that grows. Measured at 128K, 475K
            tpFix = 12950
            file = 'models/Muse-Glimmer-1.5-30B/UD-Q6_K_XL/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf'
            hf = 'hf download unsloth/Muse-Glimmer-1.5-30B-GGUF --include "*UD-Q6_K_XL*" --local-dir models/Muse-Glimmer-1.5-30B/UD-Q6_K_XL' }
    # R177: a measured layout, not a search. fix: MiB per card besides the arena and the context (weights, recurrent
    # state, decode buffers, what the runtime holds), perK: MiB per 1K of context (f8 KV, indexer keys, decode buffer)
    # R240: 19 layers on the first card, both cards have an x8 slot now
    nemochonk = @{ name = 'NemoChonk-Nano-95B-A7B UD-Q4_K_XL'; moe = $true; ts = @(19, 22)
            ram = '17|18|19|20|22|23|24|25|27'; disk = '7|8|9|10|12|13|14|15|28|29|30|32|33|34'
            fix = @(7136, 6567); perK = @(2.79, 2.69); halfOut = 408   # R202: half of the output matrix
            # R210: one card. All experts outside VRAM, 17 layers in RAM (27 GiB) and 11 in the file cache
            soloRam = '3|4|5|7|8|9|10|12|13|14|15|17|18|19|20|22|23'; soloDisk = '24|25|27|28|29|30|32|33|34|36|37'; soloFix = 5000
            # R184: -Mtp. The MTP block is layer 40, its experts stay in its own file (the head of the model card). mtpPerK: of the draft
            # context, which holds 32K tokens at most since R210
            mtpTs = @(19, 23); mtpDisk = '40'; mtpFix = @(0, 165); mtpPerK = @(0.9, 3.8)
            head = 'models/NemoChonk-Nano-95B-A7B/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf'
            hfHead = 'hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "mtp-*Q8_0.gguf" --local-dir models/NemoChonk-Nano-95B-A7B'
            file = 'models/NemoChonk-Nano-95B-A7B/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
            hf = 'hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*" --local-dir models/NemoChonk-Nano-95B-A7B' }
}
$p = $presets[$Model]

# --------------------------------------------------------------------------- binary
$notes = @()
$autoBin = -not $Bin
$Devices = @($Devices -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($Cards -and $Devices -and $Devices.Count -ne $Cards) { throw "-Cards $Cards and -Devices $($Devices -join ',') contradict each other; -Devices alone is enough" }
function Find-RocmBuild {
    Get-ChildItem -Directory -Filter 'build-rocm*' | Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName 'bin/llama-server.exe' } | Where-Object { Test-Path $_ } | Select-Object -First 1
}
function Find-OtherBuild {
    foreach ($c in @('build-vulkan/bin/llama-server.exe', 'build/bin/llama-server.exe')) { if (Test-Path $c) { return $c } }
    Get-ChildItem -Directory -Filter 'build*' | Where-Object { $_.Name -notlike 'build-rocm*' } | Sort-Object { $_.Name -notmatch 'vulkan' }, Name |
        ForEach-Object { Join-Path $_.FullName 'bin/llama-server.exe' } | Where-Object { Test-Path $_ } | Select-Object -First 1
}
# nemochonk needs the expert arena of the ROCm build; muse was measured on ROCm only
$rocmOnly = $Model -in 'nemochonk', 'muse'
if (-not $Bin) {
    # ROCm first (2026-12-29): with a 64K prompt it reads 1.4-2.3 times as fast as Vulkan and writes 1.2-2 times as fast (docs/RESULTS.md), and
    # only there Qwen3.8 has a plan for contexts past the VRAM of one card (R216). A card named Vulkan0 asks for the other build
    if (-not ($Devices -like 'Vulkan*')) { $Bin = Find-RocmBuild }
    if (-not $Bin -and ($rocmOnly -or $Devices -like 'ROCm*')) {
        throw "$(if ($rocmOnly) { "the $Model plan" } else { "-Devices $($Devices -join ',')" }) needs a ROCm build (build-rocm*/bin/llama-server.exe), or pass -Bin <path>"
    }
    if (-not $Bin) { $Bin = Find-OtherBuild }
}
if (-not $Bin -or -not (Test-Path $Bin)) { throw 'llama-server not found: build it first (README.md, Quick start), or pass -Bin <path>' }
$Bin = (Resolve-Path $Bin).Path

# --------------------------------------------------------------------------- GPUs and RAM
if (Get-Process llama-server -ErrorAction SilentlyContinue) {
    throw 'another llama-server is running; stop it first (its memory would count as taken)'
}
function Read-Devices {
    $r = @{}
    # A ROCm build prints its device discovery on stderr, which with ErrorActionPreference=Stop
    # would abort the script as a NativeCommandError (R172, 2026-12-16).
    $eap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $lines = & $Bin --list-devices 2>&1 | ForEach-Object { "$_" } } finally { $ErrorActionPreference = $eap }
    foreach ($line in $lines) {
        if ($line -match '^\s*(\w+\d+): (.+) \((\d+) MiB, (\d+) MiB free\)') {
            $r[$Matches[1]] = [pscustomobject]@{ dev = $Matches[1]; name = $Matches[2]; total = [int]$Matches[3]; free = [int]$Matches[4] }
        }
    }
    return $r
}
$hipSmall = $env:LLAMA_HIP_SMALL -ne '0'   # R207: switches of the HIP runtime that leave ~140 MiB more on every card
$seen = @()                                # the names that $Bin lists

# the cards of $Bin that the plan uses
function Select-Cards {
    $listed = Read-Devices
    $script:seen = @($listed.Keys | Sort-Object)
    # what the other processes hold on each card (a desktop): GGML_VK_FREE_OS=1 drops the WDDM budget cap from "free"
    # (a binary older than D168 ignores it: every card then counts as shared and keeps within its budget)
    $env:GGML_VK_FREE_OS = '1'
    try { $listedOs = Read-Devices } finally { Remove-Item env:GGML_VK_FREE_OS }
    $gpus = @()
    foreach ($gpu in ($listed.Values | Sort-Object dev)) {
        # integrated GPUs share the RAM ("AMD Radeon(TM) Graphics", "Radeon 780M Graphics", "Intel(R) UHD Graphics")
        if ($gpu.name -match 'Graphics\s*$' -and $gpu.name -notmatch '\bRX\b') { continue }
        $os = $listedOs[$gpu.dev]
        # R173 section 3n: a ROCm build lists the WDDM budget as the total (15419 of 16191 MiB) and its own runtime as
        # taken; under GGML_VK_FREE_OS=1 it lists the physical VRAM and the other processes, as Vulkan does
        if ($os -and $os.total -gt $gpu.total) { $gpu.total = $os.total }
        $others = if ($os) { [math]::Max(0, $gpu.total - $os.free) } else { $gpu.total - $gpu.free }
        # D168: a card of its own took 326 MiB past the WDDM budget at full speed; on the card that also held a desktop
        # (143-269 MiB, dwm of a virtual display), 128 MiB past it cut prompt reading 4x; with an active RDP desktop
        # (1268 MiB) 175 MiB under the budget still spilled. 200 MiB: driver memory outside the ggml buffers.
        $limit = if ($others -lt 64) { $gpu.total - 350 } else { $gpu.free - 150 - [int]($others / 4) }
        # R173 section 3n: next to the same ggml buffers ROCm holds ~230 MB more than Vulkan (its pool, blocks kept by
        # the HIP resource cache, the kernel code), and its physical total reads 113 MiB below Vulkan's heap. Q6 on two
        # cards with everything in VRAM peaked at 16,183 MB there and read prompts at 1900-2000 t/s instead of ~4500.
        # R207: about 140 of it is gone with the switches of the runtime below
        $held = if ($hipSmall) { 0 } else { 120 }
        if ($gpu.dev -like 'ROCm*') { $limit -= $held }
        $limitLast = [math]::Min($limit, $gpu.free + 60)
        # R194: an idle program is not a desktop. AMD Software with 78 MiB on the first card cost Q6 two expert layers (3873 / 85
        # instead of 4721 / 96). With 89 MiB held there the plan of a clean card ran at 4690 / 96 without a spill. The last card
        # and Vulkan were not tested and keep the rule above.
        if ($gpu.dev -like 'ROCm*' -and $others -ge 64 -and $others -lt 128) { $limit = $gpu.total - 350 - $held - $others }
        # 12-15: the card that holds the output layer spills where the other one does not. Q6 at 98K, measured peaks:
        # 15,745 on the first card read prompts at 4856 t/s, while 15,724 on the last card gave 1708-4805 t/s from run
        # to run (its logits and output buffers come on top of the counted peak). Keep the last card inside the budget.
        $gpu | Add-Member others $others
        $gpu | Add-Member limit $limit
        $gpu | Add-Member limitLast $limitLast
        $gpus += $gpu
    }
    if ($Devices) {
        $gpus = @($Devices | ForEach-Object { $d = $_; $gpus | Where-Object { $_.dev -eq $d } })
    } else {
        # the two cards with the most room; a two-card Qwen4 plan then tries both orders. Equal cards keep the
        # listed order, and a tie in Find-Split then leaves the lighter part on the lower-numbered card: that is
        # where a desktop usually sits, and D168 measured the same split 4x slower with the output layer there.
        # R173: ROCm numbers the same two cards the other way round. At equal limits ROCm1,ROCm0 read a 64K prompt
        # 1.4% faster and decoded 1.0% faster than ROCm0,ROCm1 (Qwen4 Q4, two adjacent pairs in both orders), the
        # order AGENTS.md uses for ROCm, so on ROCm the tie goes to the higher number.
        $tie = @{ Expression = { $n = [int]($_.dev -replace '\D', ''); if ($_.dev -like 'ROCm*') { -$n } else { $n } } }
        $gpus = @($gpus | Sort-Object @{ Expression = 'limit'; Descending = $true }, $tie | Select-Object -First $(if ($Cards) { $Cards } else { 2 }))
    }
    return $gpus
}
$gpus = @(Select-Cards)
if ($autoBin -and -not $Devices -and -not $rocmOnly -and $gpus.Count -eq 0) {
    # a ROCm build in a window without its SDK, or on a card that ROCm does not know
    $other = Find-OtherBuild
    if ($other -and (Resolve-Path $other).Path -ne $Bin) {
        $binBefore = $Bin
        $Bin = (Resolve-Path $other).Path
        $gpus = @(Select-Cards)
        if ($gpus.Count) { $notes += "$binBefore lists no card, so this is the plan for the slower build. Is the bin folder of the ROCm SDK on PATH (docs/build.md)?" }
        else { $Bin = $binBefore }
    }
}
if ($autoBin -and $gpus.Count -eq 1 -and $gpus[0].dev -like 'Vulkan*' -and $Model -eq 'qwen38' -and $Ctx -ge 65536 -and -not (Find-RocmBuild)) {
    $notes += 'with a ROCm build (docs/build.md) this model writes many times faster at this context on one card (R216)'
}
if ($gpus.Count -eq 0) {
    if ($Devices -and $seen) { throw "no card named $($Devices -join ','): $Bin lists $($seen -join ', ')" }
    throw "$Bin lists no discrete GPU$(if ($Bin -like '*rocm*') { '. Is the bin folder of the ROCm SDK on PATH (docs/build.md)?' })"
}
if ($Devices -and $gpus.Count -ne $Devices.Count) { throw "no such card among $($Devices -join ','): $Bin lists $($seen -join ', ')" }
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
if ($hipSmall -and $gpus[0].dev -like 'ROCm*') {
    # R207: blocks for small allocations (125 MiB per card), a smaller staging buffer per queue, and freed VRAM goes back
    # to the card instead of into a cache of the runtime
    $env_.GPU_MAX_SUBALLOC_SIZE = '0'
    $env_.GPU_STAGING_BUFFER_SIZE = '1'
    $env_.GPU_RESOURCE_CACHE_SIZE = '0'
}
# R210: HIP maps pinned memory on every card the process sees, and with two cards it fails near 24 GiB per process. With one card visible
# 31 GiB went well (half of 64 GB is what Windows lends a GPU), so a one-card plan hides the other card (HIP_VISIBLE_DEVICES, below)
$hipPin = [math]::Min(0.44 * $ramMiB - 140, 23000)
if ($n -eq 1 -and $ramMiB -ge 60000) { $hipPin = 0.47 * $ramMiB - 140 }
$args_ = @()
$kvType = 'f8_e4m3'
$kvTypeK = ''   # the keys, where they differ from $kvType
$batch = 8192; $ubatch = 1024
$tier = 'full'
$ts = @()
# D169: ngram-v2 (on unless -NoNgram) verifies drafts of up to 63 tokens. On Qwen4 its replay rollback keeps the
# recurrent inputs of 64 pending tokens and the decode scheduler is reserved for 64 rows: L3 peaks +102 / +55 MiB
# per card without MTP, +108 / +136 with it. Planned as 140 MiB per card.
$ngramMiB = if ($NoNgram) { 0 } else { 140 }
$qsaExtra = 0   # R176: QSA slice buffers past the 98K size, set by the two-card Qwen4 plan
# one card with Qwen4 and -Mtp: decided in the one-card plan below (MTP only where it puts no expert layer on disk)

# D168: peak VRAM of the process (MiB) on a card that holds layers a..b-1 of a two-card Qwen4 at ub 1024. Calibrated
# on Q6, 2x RX 9070 XT, 98K (measured peak, the model's value in brackets): 21 layers 15745 (15754); 19 layers and
# the output 14861 (14857); the same with MTP 16410 (16525); 20 layers and the output 15547 (15548); 19 + output + MTP
# with 5 expert layers in RAM and the KV in RAM 14323 (14339); the first card next to it 15374 (15379); Q4 22 layers
# and token_embd 12853 (12882). 495: the compute buffer of the prefill graph (freed after it);
# 65 + 157 (261 with the KV in RAM): the buffers that stay; MTP: its block, KV and draft context (673); RAM experts:
# the prefetch ring (3 slots of an expert tensor) and 64 cache slots per layer.
function Card-Need([int]$a, [int]$b, [bool]$first, [bool]$last, [bool]$kvRam, [int]$kRam, [bool]$mtp, [int]$free) {
    $w = 0.0; $attnC = 0
    for ($i = $a; $i -lt $b; $i++) { $w += $p.lw[$i]; if ($i % 4 -eq 3) { $attnC += $(if ($i -ge 12 -and $i -lt 28) { $passes } else { 1 }) } }
    # R203: with $halves each card holds one half of the output matrix
    if ($last) { $w += $(if ($halves) { $p.out / 2 } else { $p.out }) } elseif ($halves) { $w += $p.out / 2 }
    # llama-model.cpp keeps the input layer on the CPU unless the first card keeps 3 GiB free next to its weights
    if ($first -and $w + $p.emb + 3072 -le $free) { $w += $p.emb }
    if ($kRam -gt 0) { for ($i = $p.L - $kRam; $i -lt $p.L; $i++) { $w -= $p.ex[$i] } }
    $w *= $p.pad
    $ctx = $p.rs + $ctxK * $p.idx * $attnC / $p.attn   # R207: only the attention layers have an indexer cache
    if (-not $kvRam) { $ctx += $ctxK * ($p.kv / $p.attn) * $attnC }
    # R176: 495 holds the QSA slice's mask and scores at 98K and chunk 1024 (288 MiB); $qsaChunk keeps them there up
    # to ~780K, past that they grow. The decode buffer gathers every pooled key (0.125 MiB per 1K) and one re-pool
    # slice: +57 MiB at 475K over 98K.
    $fixed = 65 + 495 + $qsaExtra + $(if ($kvRam) { 261 } else { 157 }) + 0.15 * [math]::Max(0, $ctxK - 96) + $ngramMiB
    if ($kRam -gt 0) { $fixed += 1.06 * $p.ex[$p.L - 1] + $kRam * $p.S }
    if ($passes -gt 1) { $fixed += 110 }   # R217: the loop tensors, recurrent states and buffers, measured with 3 passes
    if ($last -and $mtp) { $w += $p.mtpw; $fixed += Draft-Need $kvRam }
    return $w + $ctx + $fixed
}

# MiB of the MTP draft context of Qwen4 next to its block. R207: on ROCm it holds 32K tokens whatever the context, which takes
# 215 with its buffers at 256K and 475K; before, and with $env:LLAMA_MTP_CTX = '0', it was as large as the target's
function Draft-Need([bool]$kvRam) {
    if ($gpus[0].dev -like 'ROCm*' -and $env:LLAMA_MTP_CTX -ne '0') { return 250 }
    return 673 + $ctxK * $(if ($kvRam) { 0.27 } else { 1.27 })
}

$halves = $false

# R217: every further pass over blocks 12-27 is 16 layers with caches of their own, 4 of them with attention
$passes = [math]::Max(1, $Loop)
$loopKv = 1.0
if ($passes -gt 1) {
    if ($Model -notin 'q4', 'q6') { throw "-Loop is for Qwen4-35B-A3B (q4, q6): there are no loop tensors for $($p.name)" }
    $loopFile = 'models/Qwen4-35B-A3B/loop/looped-qwen4-loop.gguf'
    if (-not (Test-Path $loopFile)) {
        throw "$loopFile is missing (94 MB). Get it with: hf download netprojects/Looped-Qwen4 Qwen4-35B-A3B/looped-qwen4-loop.gguf --local-dir models/loop-tmp, then move it there"
    }
    $loopKv = 1 + 4 * ($passes - 1) / $p.attn
    $args_ += @('--loop-file', $loopFile, '--loop', "$passes")
    $notes += "$passes passes over blocks 12-27: writing takes about $(if ($passes -eq 3) { '1.7' } else { '1.3' }) times as long per token; meant for planning and bug fixing"
}

# the layer split (and with no -Devices the card order) that leaves the most room on the tighter card
# kvFirst: only the first card's attention KV goes to RAM
function Find-Split([bool]$kvRam, [int]$kRam, [bool]$mtp, [bool]$kvFirst = $false) {
    if ($mtp) {
        # R173 section 3v: MTP on the last card moved a layer to the first one (Qwen4 Q4 22,20 -> 23,19), and the prompt
        # pipeline waited for that card: 64K prompts ROCm 4977 -> 4554, Vulkan 4858 -> 4737 t/s, decode the same. Keep
        # the split of the plan without MTP when MTP still fits next to it.
        $s0 = Find-Split $kvRam $kRam $false $kvFirst
        $g1 = $gpus[$s0.order[1]]
        $need1 = Card-Need $s0.n0 $p.L $false $true $kvRam $kRam $true $g1.free
        $spare = [math]::Min($gpus[$s0.order[0]].limit - $s0.need[0], $g1.limitLast - $need1)
        if ($spare -ge 0) { return [pscustomobject]@{ order = $s0.order; n0 = $s0.n0; need = @($s0.need[0], $need1); spare = $spare } }
    }
    $best = $null
    $orders = @(@(0, 1), @(1, 0))
    if ($Devices) { $orders = @(, @(0, 1)) }
    foreach ($o in $orders) {
        $g0 = $gpus[$o[0]]; $g1 = $gpus[$o[1]]
        for ($n0 = 1; $n0 -le $p.L - [math]::Max(1, $kRam); $n0++) {
            $need0 = Card-Need 0 $n0 $true $false ($kvRam -or $kvFirst) 0 $false $g0.free
            $need1 = Card-Need $n0 $p.L $false $true $kvRam $kRam $mtp $g1.free
            $spare = [math]::Min($g0.limit - $need0, $g1.limitLast - $need1)
            if ($null -eq $best -or $spare -gt $best.spare) {
                $best = [pscustomobject]@{ order = $o; n0 = $n0; need = @($need0, $need1); spare = $spare }
            }
        }
    }
    return $best
}

# tiers: everything in VRAM, then the first card's attention KV in RAM, then all of it (D158), then k expert layers
# of the last card in RAM. R173 section 3n, Q6 on two ROCm cards (all in VRAM does not fit there): the first card's
# KV in RAM decoded 105.95 / 101.59 t/s at L1 / L3, all KV in RAM 99.95 / 96.63, at the same prompt speed.
function Find-Plan([bool]$mtp) {
    $s = Find-Split $false 0 $mtp
    if ($s.spare -ge 0) { return [pscustomobject]@{ rank = 0; k = 0; kvRam = $false; kvFirst = $false; split = $s } }
    $s = Find-Split $false 0 $mtp $true
    if ($s.spare -ge 0 -and $passes -eq 1) { return [pscustomobject]@{ rank = 0.5; k = 0; kvRam = $false; kvFirst = $true; split = $s } }
    $s = Find-Split $true 0 $mtp
    if ($s.spare -ge 0) { return [pscustomobject]@{ rank = 1; k = 0; kvRam = $true; kvFirst = $false; split = $s } }
    for ($k = 1; $k -le $p.L / 2; $k++) {
        $s = Find-Split $true $k $mtp
        if ($s.spare -ge 0) { return [pscustomobject]@{ rank = 2; k = $k; kvRam = $true; kvFirst = $false; split = $s } }
    }
    return [pscustomobject]@{ rank = 3; k = [int]($p.L / 2); kvRam = $true; kvFirst = $false; split = $s }
}

$cardLines = @()
if ($Model -eq 'nemochonk') {
    # R177: 5 expert layers in VRAM, 9 in pinned RAM (14.3 GiB: HIP on Windows fails near 24 GiB per process), 14 read
    # from the mapped file. What is left of each card is one block (the expert arena): the prompt borrows it for its
    # buffers, decode caches experts in all of it. Two RX 9070 XT (x4 + x8), 64 GB: prompts 2000-2450 t/s from 30K to
    # 195K tokens, decode 48-50 t/s, 42 after a 195K prompt.
    if ($n -gt 2 -or $gpus[0].dev -notlike 'ROCm*') { throw 'the nemochonk plan is for one or two 16 GB cards on the ROCm build' }
    if ($ramMiB -lt 60000) { throw "the nemochonk plan pins 15 GB of RAM (28 with one card) and needs as much again as file cache: 64 GB, this machine has $([int]($ramMiB / 1024)) GB" }
    # R210: everything but the experts takes 4.4 GiB, so one card holds the model with an arena of 8 to 10 GB: 475K of context with the f8
    # KV in VRAM, prompts at 1870 t/s, writing at 55 (two cards 78). -Mtp gains 19% on two cards at 475K, on one only where text repeats
    $solo = $n -eq 1
    if ($Mtp -and -not (Test-Path $p.head)) {
        $Mtp = $false
        $notes += "MTP is off: $($p.head) is missing; $($p.hfHead)"
    }
    if ($Ctx -le 0) { $Ctx = if ($Mtp) { 131072 } else { 262144 } }
    $ctxK = $Ctx / 1024.0
    if (-not $Devices) { $gpus = @($gpus | Sort-Object dev) }   # the RAM layers belong on the card with the wider link
    $ts = if ($solo) { @(1) } elseif ($Mtp) { $p.mtpTs } else { $p.ts }
    # R241, R247: the experts cross the link once per batch, and 32768 tokens go through each layer in parts behind one copy of them. Against
    # 16384 one card reads 10-26% faster; two cards 10-13% at 20K to 27K tokens, 8-17% behind most lengths above 60K, 1-4% slower at 31K to 47K (R249)
    $batch = 32768; $ubatch = 32768
    $arena = @()
    $ncDraft = 15
    $draftK = if ($env:LLAMA_MTP_CTX -eq '0') { $ctxK } else { [math]::Min($ctxK, 32) }
    foreach ($i in 0..($n - 1)) {
        $g = $gpus[$i]
        # the WDDM budget of a 16 GB card is 15421 MiB; past it the driver moves buffers to RAM and prompts run 2-10x
        # slower. The plan aims 41 MiB under it
        $room = [math]::Min(15380, $g.total - 700) - $(if ($g.others -ge 64) { [int](1.25 * $g.others) } else { 0 })
        if ($solo) {
            $held = $p.soloFix + ($p.perK[0] + $p.perK[1]) * $ctxK
            # 150: what the graphs of drafts of other lengths add during a session; 192: R247, the hidden states of 16384 more tokens
            if ($Mtp) { $held += $p.mtpFix[1] + ($p.mtpPerK[0] + $p.mtpPerK[1]) * $draftK + 150 + 192 }
        } else {
            $held = $p.fix[$i] + $p.perK[$i] * $ctxK
            # 192 as with one card, on the card that holds the MTP block: without them it peaked at 15617 MiB
            if ($Mtp) { $held += $p.mtpFix[$i] + $p.mtpPerK[$i] * $draftK + $(if ($i -eq 1) { 192 } else { 0 }) }
        }
        if (-not $Mtp -and -not $NoNgram) { $held += 70 }    # R250: the graphs of drafts from the text
        if ($i -eq 1 -and $halves) { $held -= $p.halfOut }   # R203: the first card holds that half
        if ($hipSmall) { $held -= 140 }                      # R207
        $a = [int][math]::Floor(($room - $held) / 50) * 50
        # below that the prompt buffers (4.2 GiB) and a ring of two slots (1.6) do not fit
        if ($a -lt 6000) { throw "$($g.dev): $a MiB left for the expert arena, the plan needs 6000; lower -Ctx or close programs that use this card" }
        if ($i -eq 0) {
            # R202, R203: each card holds half of the output matrix and computes its half of the logits, with MTP 81 -> 88 t/s.
            # $env:LLAMA_OUTPUT_HALVES = '0' turns it off
            $less = [int][math]::Floor(($room - $held - $p.halfOut) / 50) * 50
            $halves = -not $solo -and $env:LLAMA_OUTPUT_HALVES -ne '0' -and $less -ge 6000
            $env_.LLAMA_OUTPUT_HALVES = "$([int]$halves)"
            if ($halves) { $a = $less }
        }
        # R250: the cache of a layer has to hold the experts of every row of a check, ten each. Else the pass streams whole layers: 48 instead of 15 ms.
        # An expert takes 1.6 MiB in each of its two matrices: 107 fit on one card at 128K, 82 at 475K, 190 or more on two
        $nTensors = $(if ($solo) { 56 } else { @(20, 26)[$i] }) + $(if ($Mtp -and $i -eq $n - 1) { 2 } else { 0 })
        $ncDraft = [math]::Min($ncDraft, [int][math]::Floor(([math]::Floor($a / (1.6 * $nTensors)) - 1) / 10) - 1)
        $arena += "$($g.dev)=$a"
        $cardLines += "{0}: {1} layers, expert arena {2:N0} MiB" -f $g.dev, $(if ($solo) { 'all' } else { $ts[$i] }), $a
    }
    $env_.LLAMA_VK_EXPERTS_HOST = "blk[.]($(if ($solo) { $p.soloRam } else { $p.ram }))[.]ffn_(up|down)_exps"
    $env_.LLAMA_VK_EXPERTS_DISK = "blk[.]($(if ($solo) { $p.soloDisk } else { $p.disk })$(if ($Mtp) { "|$($p.mtpDisk)" }))[.]ffn_(up|down)_exps"
    $env_.GGML_CUDA_EXPERT_ARENA = $arena -join ','
    # R240: 2 reads long prompts 3% slower, 4 takes cached experts from the answer
    if ($null -eq $env:GGML_CUDA_EXPERT_PREFETCH_DEPTH) { $env_.GGML_CUDA_EXPERT_PREFETCH_DEPTH = '3' }
    # R246: one card as well sends the disk layers through the small ring (+2-3%): the link is its limit since the kernels are faster
    if ($solo -and $null -eq $env:GGML_CUDA_DISK_RING) { $env_.GGML_CUDA_DISK_RING = '4' }
    $tier = if ($solo) { 'experts: 0 layers in VRAM, 17 in RAM, 11 on disk' } else { 'experts: 5 layers in VRAM, 9 in RAM, 14 on disk' }
    $notes += 'the first prompt after a start reads the disk layers from the drive (~20 s once); later ones find them in the file cache'
} elseif ($p.moe) {
    if ($Ctx -le 0) { $Ctx = 98304 }
    $ctxK = $Ctx / 1024.0
    $mtpCost = 0
    if ($n -gt 2) { throw "Qwen4 plans cover one or two cards; pick two with -Devices" }
    if ($n -eq 2) {
        # R176: the prompt graph selects and attends in QSA slices of LLAMA_QSA_CHUNK tokens; the slice's f16 mask and
        # f32 scores take ctx x chunk x 3 bytes. At 475K and the default 1024 that was 1.4 GB more per card than
        # planned (fill 970 s instead of 137). The largest chunk that keeps them at the 98K/1024 size: 1024 to 98K,
        # 512 to 196K, 256 to 393K, then 128. The chunk does not change the output (bitwise) nor, at 160K and 475K,
        # the prompt speed (52.7 vs 53.5 s, 136 vs 137 s).
        $qsaChunk = 1024
        while ($qsaChunk -gt 128 -and $Ctx * $qsaChunk * 3 -gt 300MB) { $qsaChunk /= 2 }
        $qsaExtra = [math]::Max(0, $Ctx * $qsaChunk * 3 / 1MB - 288)
        if ($qsaChunk -lt 1024) { $env_.LLAMA_QSA_CHUNK = "$qsaChunk" }
        # R176: ROCm keeps freed VRAM in its resource cache (R173 section 3l), so freeing the prompt buffer after a
        # prompt and allocating it again for the next one held it twice: next to a full card at 475K turn 2 took
        # 17.7 s instead of 1.6. A prompt holds both schedulers anyway, so keeping it costs no peak.
        if ($gpus[0].dev -like 'ROCm*') { $env_.LLAMA_TG_DROP_PP_SCHED = '0' }
        $plan = Find-Plan $false
        if ($Mtp) {
            $planM = Find-Plan $true
            if ($planM.rank -gt 0 -and $gpus[0].dev -like 'ROCm*' -and $env:LLAMA_OUTPUT_HALVES -ne '0') {
                # R207: at 475K it only fits with the output matrix on both cards (R203)
                $halves = $true
                $planH = Find-Plan $true
                if ($planH.rank -eq 0) { $planM = $planH } else { $halves = $false }
            }
            if ($planM.rank -gt $plan.rank -or $planM.k -gt $plan.k) {
                # D168, Q6 on 2x16 GB: MTP needs ~1.7 GB more on the last card. With 5 expert layers in RAM it read
                # prompts at 1632 t/s and wrote 86 (4780 / 103 without MTP, all in VRAM); over-committing the card
                # instead ran once at 4470 / 132, but one layer more on a card dropped a 64K prompt to 427 t/s
                $Mtp = $false
                $notes += "MTP is off: its block and draft buffers (~$([int]($p.mtpw + (Draft-Need $false))) MiB) do not fit next to this model; with KV or experts moved to RAM for it, prompt reading drops ~3x"
            } else {
                $plan = $planM
            }
        }
        if ($ngramMiB -gt 0) {
            # D169: ngram-v2 costs ~140 MiB per card. Where that is what moves layers or the KV cache to RAM,
            # the drafts are not worth the plan below.
            $ngramMiB = 0
            $planNo = Find-Plan $Mtp
            if ($planNo.rank -lt $plan.rank -or ($planNo.rank -eq $plan.rank -and $planNo.k -lt $plan.k)) {
                $NoNgram = $true
                $notes += 'ngram is off: its buffers (~140 MiB per card) would move the layers or the KV cache to RAM, which costs more than the drafts give'
                $plan = $planNo
            } else {
                $ngramMiB = 140
                $plan = Find-Plan $Mtp
            }
        }
        # R201, R203: each card holds half of the output matrix and computes its half of the logits: Qwen4 Q4 writes 139 t/s instead
        # of 128, with MTP 212 instead of 185, same texts. It costs no VRAM, but moves 260 MiB to the first card, and near the limit
        # that takes another split of the layers. Only with everything in VRAM. $env:LLAMA_OUTPUT_HALVES = '0' turns it off
        if ($gpus[0].dev -like 'ROCm*' -and $env:LLAMA_OUTPUT_HALVES -ne '0' -and $plan.rank -eq 0) {
            $halves = $true
            $planH = Find-Plan $Mtp
            if ($planH.rank -eq 0) { $plan = $planH } else { $halves = $false }
        }
        # R176 section 10: with ngram-v2 the target parks up to 3 decode graphs of other verify widths (D148/D169), each
        # with its own compute buffer (~116 MiB per card at 475K), sized by its first graph and grown with the KV, and
        # ROCm keeps freed VRAM in its resource cache. At 475K they spilled the first card by 700-800 MiB and agent
        # turns 6-9 read their 2K new tokens in 16-22 s instead of 1.2. Without them a width switch rebuilds the
        # graph: decode 64-71 t/s at 475K on prose (575 where drafts copy quoted code; 75-77 without ngram).
        if (-not $NoNgram -and $Ctx -gt 393216) { $env_.LLAMA_TG_GRAPH_SLOTS_TARGET = '0' }
        $s = $plan.split
        $gpus = @($gpus[$s.order[0]], $gpus[$s.order[1]])
        $ts = @($s.n0, ($p.L + 2 - $s.n0))   # n_layer counts the MTP block: L + 2 split units with the output
        if ($plan.kvRam) { $env_.LLAMA_VK_KV_HOST_LAYERS = "$([int]($p.attn * $loopKv))"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1' }
        elseif ($plan.kvFirst) {
            $attn0 = @(0..($s.n0 - 1) | Where-Object { $_ % 4 -eq 3 }).Count
            $env_.LLAMA_VK_KV_HOST_LAYERS = "$attn0"; $env_.LLAMA_VK_KV_HOST_POSITION = 'first'; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        }
        if ($plan.k -gt 0) {
            $env_.LLAMA_VK_EXPERTS_HOST = 'blk[.](' + ((($p.L - $plan.k)..($p.L - 1)) -join '|') + ')[.]ffn_.*_exps'
            $env_.GGML_VK_EXPERT_CACHE_SLOTS = '64'
            $tier = "experts ($($plan.k) layers in RAM)"
        } elseif ($plan.kvRam) { $tier = 'kv-ram' } elseif ($plan.kvFirst) { $tier = 'kv-ram (first card)' } else { $tier = 'full' }
        if ($plan.rank -eq 3) { $notes += "even with $($plan.k) expert layers in RAM a card is $([int](-$s.spare)) MiB short: expect it to run slowly; lower -Ctx" }
        if ($gpus[0].dev -like 'ROCm*') { $env_.LLAMA_OUTPUT_HALVES = "$([int]$halves)" }
        $outLabel = if ($halves) { ' + half of the output', ' + half of the output' } else { '', ' + output' }
        $cardLines += "{0}: layers 0-{1}{2}, peak ~{3:N0} MiB of {4:N0}" -f $gpus[0].dev, ($s.n0 - 1), $outLabel[0], $s.need[0], $gpus[0].limit
        $cardLines += "{0}: layers {1}-{2}{3}{4}, peak ~{5:N0} MiB of {6:N0}" -f $gpus[1].dev, $s.n0, ($p.L - 1), $outLabel[1], $(if ($Mtp) { ' + MTP' } else { '' }), $s.need[1], $gpus[1].limitLast
    } else {
        # one card: last k layers of experts in VRAM, then RAM up to the pinned cap, the rest on disk
        $tier = 'experts'
        $batch = 4096; $ubatch = 4096
        $env_.LLAMA_VK_KV_HOST_LAYERS = "$([int]($p.attn * $loopKv))"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        # R173 section 3l: ROCm keeps freed VRAM in the HIP runtime's resource cache, and its decode block cache
        # of the host KV (P2c) is made after the prompt: with 64 slots on Q4 at 98K every prompt after the first
        # decode ran 2.2x slower, 60 slots leave room (+9% decode against 64 without P2c). The ROCm build reads
        # this Vulkan name too (GGML_CUDA_EXPERT_CACHE_SLOTS takes precedence).
        $env_.GGML_VK_EXPERT_CACHE_SLOTS = $(if ($gpus[0].dev -like 'ROCm*') { '60' } else { '64' })
        # V174: by default the prompt (PP) compute buffer (1.3 GB at 131K) is freed after each prompt and allocated
        # again for the next one. In an agent session on a card with a desktop that allocation failed mid-session.
        # Kept, it costs no peak (a prompt holds both schedulers anyway): Q4 at 131K, 400-token agent turns 1.14 s
        # instead of 1.27 s to the first token, decode and texts unchanged. Vulkan only: not measured on ROCm, which
        # keeps freed VRAM in its resource cache (R173 section 3l).
        if ($gpus[0].dev -notlike 'ROCm*') { $env_.LLAMA_TG_DROP_PP_SCHED = '0' }
        $dense = $p.W - $p.L * $p.E
        # V174 fix 6: what other processes hold on this card (a desktop, a browser) can grow during a session. The
        # two-card limit keeps a quarter of it free (D168: a desktop card spilled under its budget); so does this.
        $margin = 400 + $(if ($gpus[0].others -ge 64) { [int]($gpus[0].others / 4) } else { 0 })
        $hostKv = $ctxK * $p.kv * $loopKv
        $loopC = if ($passes -gt 1) { 260 } else { 0 }   # R217: as above
        # V174: the compute buffer (the QSA slice mask and scores) and the lazy KV stages grow with the context beyond
        # the indexer cache. 2026-12-20, with the pool mask gone (DEFERRED): the PP compute buffer is 952 / 1114 /
        # 1236 MiB at 131K / 160K / 200K (one chunk each; it was 1306 at 131K with the mask, 1914 before R173 3s),
        # 3.9 MiB per 1K past 128K instead of 14, and the 131K peak fell 202 MiB (1.5 per 1K of context). The real
        # graphs can need 150-190 MiB more than that reserve (131K at a 64K prompt, 200K at 189K); the measured peaks
        # this term was fitted to include it, and the plan at 200K was run with a 189K prompt.
        $planOne = {
            param([double]$mtpC)
            $fixed = $dense + $p.L * $p.S + 37 + $ctxK * $p.idx * $loopKv + $loopC + 2950 - 1.5 * $ctxK + 4 * [math]::Max(0, $ctxK - 128) + $mtpC
            $kv = [math]::Floor(($gpus[0].free - $margin - $fixed) / ($p.E - $p.S))
            if ($kv -lt 0) { return @{ kv = -1; need = [int]($fixed + $margin) } }
            $kv = [math]::Min($kv, $p.L)
            # Windows lets a GPU pin about half of the RAM; the disk layers also need free RAM as file cache
            # (D160: 19 Q6 layers 1714 t/s prefill, 20 layers 1058 t/s with 0.7 GB RAM left on 32 GB).
            # V174 fix 5: the same GPU-visible memory holds the host compute buffer (66 MiB at ub 4096 since the
            # pool mask is gone, 323 before) and, with layers on disk, the pinned disk ring (2 x 224 MiB) and the
            # decode staging (64 of 256 experts of the largest layer, ~0.31 E). On 32 GB that moves one RAM layer
            # to disk.
            $pinCap = if ($gpus[0].dev -like 'ROCm*') { $hipPin - $hostKv } else { 0.44 * $ramMiB - $hostKv - 70 }
            $kr = [math]::Max(0, [math]::Min($p.L - $kv, [math]::Floor($pinCap / $p.E)))
            if ($p.L - $kv - $kr -gt 0) {
                $pinCap -= 448 + [math]::Ceiling(0.31 * $p.E)
                $kr = [math]::Max(0, [math]::Min($p.L - $kv, [math]::Floor($pinCap / $p.E)))
            }
            @{ kv = $kv; kr = $kr; kd = $p.L - $kv - $kr; need = [int]($fixed + $margin) }
        }
        $one = & $planOne 0
        if ($one.kv -lt 0) { throw "this card has $($gpus[0].free) MiB free; $($p.name) needs at least $($one.need) MiB" }
        if ($Mtp -and $gpus[0].dev -notlike 'ROCm*') {
            # D164 (32 GB): the MTP block, its draft context and KV (the KV in RAM: 0.27 MiB per 1K) take VRAM from
            # the experts, and where that put layers on disk Qwen4 Q4 wrote 53.6 t/s with MTP, 62.2 without. With no
            # layer on disk MTP pays on 64 GB (D169 section 16).
            $oneM = & $planOne ($p.mtpw + (Draft-Need $true))
            if ($oneM.kv -ge 0 -and $oneM.kd -eq 0) {
                $one = $oneM
            } else {
                $Mtp = $false
                $notes += 'MTP is off: on this card its block would move expert layers to disk, and Qwen4 wrote slower with it than without (D164)'
            }
        }
        $kv = $one.kv; $kr = $one.kr; $kd = $one.kd
        if ($gpus[0].dev -like 'ROCm*' -and $kv -lt $p.L) {
            # R180: what the layers above leave of the card is one block, the expert arena (R177): prompts borrow it for
            # their buffers, answers cache experts in all of it.
            # 1040: recurrent state, decode buffers, the block cache of the KV and what the runtime holds (two plans).
            # R210: 300 less, all plans ended 500 to 700 MiB below the WDDM budget
            $left = $gpus[0].free - $margin - $ctxK * $p.idx * $loopKv - $loopC - $(if ($hipSmall) { 600 } else { 740 })
            if ($kd -eq 0) {
                # R198: all cached experts are one pool, so a layer that is in VRAM whole only wastes room on experts nobody asks
                # for: as many layers in RAM as can be pinned
                $room = $hipPin - $hostKv
                $inRam = 0; $sum = 0
                foreach ($e in $p.ex) { if ($sum + $e -gt $room) { break }; $sum += $e; $inRam++ }
                $kr = [math]::Max($kr, $inRam); $kv = $p.L - $kr
                $left -= $p.one + ($p.ex | Select-Object -Last $kv | Measure-Object -Sum).Sum
                # Q4, six texts: 94 t/s without MTP, 108 with it. Q6 with 6 layers outside the pool: 70 and 65, a step with
                # drafts misses too many of its 69 experts per layer
                # R210: what counts is how much of the experts outside VRAM the pool holds next to MTP: 30% there, 37% for Q6 at 475K now,
                # where MTP writes 13% faster (Q4, 49%: 33%)
                $pool = ($left - $p.mtpw - (Draft-Need $true)) / ($p.ex | Select-Object -First $kr | Measure-Object -Sum).Sum
                if ($Mtp -and $pool -lt 0.33) {
                    $Mtp = $false
                    $notes += 'MTP is off: too few experts of this model fit next to it on one card, it wrote 7% slower with it (R198)'
                }
                if ($Mtp) { $left -= $p.mtpw + (Draft-Need $true) }
            } else {
                $left -= $dense + $kv * $p.E
                if ($Mtp) {
                    $Mtp = $false
                    $notes += 'MTP is off: with experts on disk Qwen4 writes slower with it than without (D164, R181)'
                }
            }
            $arena = [int][math]::Floor($left / 50) * 50
            if ($arena -ge 4000) {
                $env_.GGML_CUDA_EXPERT_ARENA = "$($gpus[0].dev)=$arena"
                $cardLines += "{0}: expert arena {1:N0} MiB" -f $gpus[0].dev, $arena
                # R194: a prompt batch costs one pass of the RAM experts over PCIe whatever its size, and the larger compute
                # buffer comes out of the arena. 64K prompt, 4096 -> 8192: Q4 2746 -> 3283 t/s, Q6 2195 -> 2981; same decode, same peak
                $batch = 8192; $ubatch = 8192
            }
        }
        if ($kr -gt 0) { $env_.LLAMA_VK_EXPERTS_HOST = 'blk[.](' + ((0..($kr - 1)) -join '|') + ')[.]ffn_.*_exps' }
        if ($kd -gt 0) {
            $env_.LLAMA_VK_EXPERTS_DISK = 'blk[.](' + (($kr..($kr + $kd - 1)) -join '|') + ')[.]ffn_.*_exps'
            $notes += "experts of $kd layers are read from disk; for Q3_K/Q6_K tensors the first start writes a padded copy (up to ~$([math]::Ceiling($kd * $p.E / 1024)) GB) into <model>.vkpad next to the model"
        }
        $tier = "experts: $kv layers in VRAM, $kr in RAM, $kd on disk"
        $ts = @(1)
    }
} elseif ($Model -eq 'muse') {
    if ($n -ne 2 -or $gpus[0].dev -notlike 'ROCm*') { throw 'the muse plan needs two 16 GB cards and the ROCm build' }
    if ($Ctx -le 0) { $Ctx = $p.ctx }
    $ctxK = $Ctx / 1024.0
    if ($Mtp) { $Mtp = $false; $notes += 'MTP is off: this model has no MTP block' }
    # R191: both cards compute one half of every layer at the same time and exchange the halves: 42 t/s at 128K instead of
    # 23. $env:LLAMA_TP = '0' gives each card its own layers again
    $tp = $env:LLAMA_TP -ne '0'
    # f16 keys where they fit (KLD against an f16 cache at 32K: 0.0005, with f8 keys 0.0014), and the split that leaves
    # the fuller card the most room
    $best = $null
    if ($tp) {
        foreach ($type in $p.kvK.Keys) {
            $need = $p.tpFix + 13 * $p.kvK[$type] * $ctxK / 2
            $room = [math]::Min($gpus[0].limitLast, $gpus[1].limitLast) - $need
            $best = @{ type = $type; a = 26; room = $room; need = @($need, $need) }
            # f16 keys only with room to spare: at 475K they would end 200 MiB below the WDDM budget
            if ($room -ge $(if ($type -eq 'f16') { 400 } else { 0 })) { break }
        }
    } else {
        foreach ($type in $p.kvK.Keys) {
            $g = $p.kvK[$type] * $ctxK
            foreach ($a in 16..36) {
                $glob = [math]::Floor($a / 4)
                $need = @(($p.lw * $a + $p.fix[0] + $glob * $g), ($p.lw * ($p.L - $a) + $p.out + $p.fix[1] + (13 - $glob) * $g))
                # 150: at 262K with MTP and a batch of 2048 the second card spilled at 15,263 MiB, below its limit
        $room = [math]::Min($gpus[0].limitLast - $need[0], $gpus[1].limitLast - $need[1]) - 150
                if (-not $best -or $best.type -ne $type -or $room -gt $best.room) { $best = @{ type = $type; a = $a; room = $room; need = $need } }
            }
            if ($best.room -ge 0) { break }
        }
    }
    if ($best.room -lt 0) { throw "a context of $Ctx tokens is $([int]-$best.room) MiB too large for these cards; lower -Ctx" }
    $kvTypeK = $best.type
    $ts = @($best.a, ($p.L + 1 - $best.a))
    if ($tp) {
        $env_.LLAMA_TP = '1'
        foreach ($g in $gpus) { $cardLines += "$($g.dev): one half of every layer, $([int]$best.need[0]) MiB" }
    } else {
        $env_.LLAMA_TP = '0'
        $cardLines += "$($gpus[0].dev): layers 0-$($best.a - 1), $([int]$best.need[0]) MiB"
        $cardLines += "$($gpus[1].dev): layers $($best.a)-$($p.L - 1) and the output, $([int]$best.need[1]) MiB"
    }
    if ($kvTypeK -ne 'f16') { $notes += 'f8 keys: f16 keys do not fit at this context (the default 256K keeps them)' }
    $env_.LLAMA_TG_DROP_PP_SCHED = '0'
} else {
    # dense Qwen3.8: f8 KV on the GPUs, else q4_0 KV, else KV layers in RAM
    $W = [int]((Get-Item $file).Length / 1MB * 0.937)
    $soloRocm = $n -eq 1 -and $gpus[0].dev -like 'ROCm*' -and $gpus[0].free -lt 20000
    # R216: the longest drafts on groups of KV cells that fit next to a context of $k K, 0: none
    function Groups-At([double]$k) {
        if ($env:LLAMA_SPEC_KV_GROUPS -eq '0' -or $k -lt 64 -or $ramMiB -lt 64 * $k + 20000) { return 0 }
        foreach ($g in 48, 32) {
            $held = $W + 1664 + [math]::Max(2 * $k, 1.07 * $k + 212) + @{ 48 = 255; 32 = 160 }[$g]
            if ($gpus[0].limitLast - $held -ge 100 -and $gpus[0].limitLast - ($W + 1664 + 2 * $k) - 150 -ge 0) { return $g }
        }
        return 0
    }
    if ($Ctx -le 0) {
        # 2026-12-29, one ROCm card, behind 32K tokens: 64K with MTP on groups writes 49 t/s, 48K in VRAM without MTP 37, 48K with MTP 36. All
        # three read at 1560-1600
        $noMtp = $PSBoundParameters.ContainsKey('Mtp') -and -not $Mtp
        $Ctx = if ($n -ge 2) { 98304 } elseif ($soloRocm -and -not $noMtp -and (Groups-At 64)) { 65536 } else { 49152 }
    }
    if ($Ctx -gt $p.ctxMax -and -not $ModelPath) {
        $notes += "this model was trained for $($p.ctxMax) tokens and the server uses no more: planned for that instead of $Ctx"
        $Ctx = $p.ctxMax
    }
    $ctxK = $Ctx / 1024.0
    # D171: with ngram-v2 the dense model rolls its drafts back by replay too, and the recurrent buffer holds the
    # inputs of 64 pending tokens: 367 MiB over both cards against 150 (and 163 against 598 under MTP alone)
    $rsCard = if ($NoNgram) { $p.rs } else { 190 }
    # R176 section 11: as for Qwen4 (above), keep the prompt scheduler on ROCm. Dropped, every prompt rebuilt it from
    # nothing (1780 MiB on the first card at 262K, its f32 mask alone 1 GiB) and ROCm keeps the freed VRAM anyway
    if ($gpus[0].dev -like 'ROCm*') { $env_.LLAMA_TG_DROP_PP_SCHED = '0' }
    # R213: on one 16 GB ROCm card the KV and the MTP block do not both fit in VRAM (2026-12-25: prompts at 115 t/s). With the KV in RAM they
    # do, and a pass copies it over the link once, for one token or for thirty, so drafts cost next to nothing: 15-25 t/s behind 62K tokens
    # (8 without MTP) and 6 behind 200K. The draft context holds 32K tokens and reads the tail of a prompt only: the same speed, 448 MiB less
    $mtpRam = $false
    $kvGroups = 0
    # Without MTP every token reads the whole KV in RAM once, so past the VRAM it is the plan and not an option
    $autoMtp = $soloRocm -and $Ctx -ge 65536 -and -not $PSBoundParameters.ContainsKey('Mtp')
    if ($autoMtp) { $Mtp = $true }
    $mtpAsked = [bool]$Mtp
    if ($Mtp -and $soloRocm) {
        # measured: 14915 MiB at 262K with every KV layer in RAM (15002 here). 2 MiB per 1K: the VRAM copy of one KV layer, and a layer that stays
        $room = $gpus[0].limitLast - ($W + 1664 + 2 * $ctxK) - 150
        if ($room -ge 0) {
            $mtpRam = $true
            if ($autoMtp) { $notes += 'MTP is on: with a context of this size on one card the model writes several times faster with it; -Mtp:$false turns it off' }
            # R216: the model writes drafts of up to 48 tokens on groups of KV cells, the full KV checks them. They use the VRAM copy of one KV layer
            # (but at least 212 MiB + 1.07 per 1K), a wider rollback and wider graphs, and the KV a second time in RAM. R218: one spare graph of the
            # target instead of three is as fast. Peaks behind 250K tokens: 15255 MiB with 48, 15163 with 32. 64 spills at 262K, and where it fits it is
            # no faster than 48
            $kvGroups = Groups-At $ctxK
            # R218: next to groups ngram-v2 drafts long copies only, no longer than the groups. Its own buffers for 64 tokens spilled 400 MiB here
            if (-not $kvGroups) { $NoNgram = $true }
        } else {
            $Mtp = $false
            $notes += "MTP is off: next to this model and a context of $Ctx tokens it is $([int]-$room) MiB too large for the card"
        }
        if (-not $kvGroups -and $Ctx -ge 65536 -and $env:LLAMA_SPEC_KV_GROUPS -ne '0') {
            # what would do instead: the next smaller context with the fast plan, in steps of 8K
            $k = [math]::Floor(($ctxK - 1) / 8) * 8
            while ($k -ge 64 -and -not (Groups-At $k)) { $k -= 8 }
            $why = if ($ramMiB -lt 64 * $ctxK + 20000) { "needs $([math]::Ceiling((64 * $ctxK + 20000) / 1024)) GB of RAM at this context" }
                   elseif ($gpus[0].others -ge 64) { "does not fit next to the $($gpus[0].others) MiB that other programs hold on this card" }
                   else { 'does not fit on this card at this context' }
            $notes += "this plan writes a few tokens per second behind a long prompt. The fast one (R216) $why$(if ($k -ge 64) { "; it fits with -Ctx $([int]($k * 1024))" })"
        }
    }
    $budget = (($gpus | ForEach-Object { $_.free - 400 - $rsCard - 130 }) | Measure-Object -Sum).Sum - $W
    # R192: both cards compute one half of every layer at the same time: 56 t/s instead of 34, with MTP 72-98 instead of
    # 56-84. $env:LLAMA_TP = '0' gives each card its own layers again. Only with the f8 KV in VRAM
    $tp = $n -eq 2 -and $gpus[0].dev -like 'ROCm*' -and $env:LLAMA_TP -ne '0'
    if ($tp) {
        # the second card holds the MTP block: the one with more room
        if (-not $Devices -and $gpus[0].limitLast -gt $gpus[1].limitLast) { $gpus = @($gpus[1], $gpus[0]) }
        $need = @(($W / 2 + $p.tpFix + $p.tpK * $ctxK), 0)
        $need[1] = if ($Mtp) { $W / 2 + $p.tpFixMtp + $p.tpKMtp * $ctxK } else { $need[0] }
        # R203: next to MTP the second card had the whole output matrix, now only its half (995 MiB with Q4_K_M, 834 with IQ4_XS)
        if ($Mtp -and $env:LLAMA_OUTPUT_HALVES -ne '0') { $need[1] -= $(if ($file -like '*IQ4_XS*') { 417 } else { 497 }) }
        # 150: at 262K with MTP and a batch of 2048 the second card spilled at 15,263 MiB, below its limit
        $room = [math]::Min($gpus[0].limitLast - $need[0], $gpus[1].limitLast - $need[1]) - 150
        $tp = $room -ge 0
        if ($tp) {
            $ubatch = @($p.tpUb.Keys | Where-Object { $p.tpUb[[object] $_] -le $room })[0]
            $cardLines += 0, 1 | ForEach-Object { "$($gpus[$_].dev): one half of every layer$(if ($Mtp -and $_ -eq 1) { ' + MTP' }), up to $([int]($need[$_] + $p.tpUb[[object] $ubatch])) MiB" }
        } else { $notes += 'the cards take turns: halves of every layer on both cards do not fit at this context; lower -Ctx'
        }
    }
    if ($n -ge 2 -and $gpus[0].dev -like 'ROCm*') { $env_.LLAMA_TP = "$([int]$tp)" }
    $needF8 = $ctxK * $p.kv
    $needQ4 = $ctxK * $p.kvq4
    if ($Mtp -and -not $tp -and -not $mtpRam -and $budget -lt $needQ4 + 300) {
        # D164: with the KV in RAM, MTP wrote 19.5 t/s at a 64K prompt on one card, plain decode 31.7
        $Mtp = $false
        $notes += 'MTP is off: with it the KV would not fit on the GPU, and MTP with the KV in RAM was slower than without; lower -Ctx to use MTP'
    }
    # D169: ngram-v2 reserves the decode scheduler for its 64-row verify and parks the verify and decode graphs.
    # D171: next to MTP too, now that qwen35 rolls long drafts back by replay (measured peaks grew by 132 and 274 MiB)
    if (-not $NoNgram) { $budget -= $n * $(if ($Mtp) { 150 } else { 100 }) }
    if ($Mtp) {
        # Vulkan keeps the last 8 (12 at 98K+) KV layers in f16 under MTP: +2 KiB per layer and token over f8
        $tail = 8; if ($Ctx -ge 98304) { $tail = 12 }
        $needF8 += $ctxK * 2 * $tail + 300
        $needQ4 += 300
    }
    if ($mtpRam) {
        $h = if ($kvGroups) { $p.attn } else { [math]::Max(1, $p.attn - [math]::Floor($room / (2 * $ctxK))) }
        if ($kvGroups) { $env_.LLAMA_SPEC_KV_GROUPS = "$kvGroups"; $env_.LLAMA_TG_GRAPH_SLOTS_TARGET = '1' }
        $env_.LLAMA_VK_KV_HOST_LAYERS = "$h"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        $env_.LLAMA_MTP_CTX = '32768'; $env_.LLAMA_SPEC_PREFILL_SPARSE_STRIDE = '0'
        $tier = "kv-ram ($h of $($p.attn) KV layers in RAM)"
    } elseif ($tp -or $budget -ge $needF8) {
        $tier = 'full'
    } elseif ($budget -ge $needQ4) {
        $tier = 'full, q4_0 KV'; $kvType = 'q4_0'
        $notes += 'q4_0 KV keeps the whole context on the GPU (decode 3x faster than KV in RAM); lower -Ctx for f8 KV'
    } else {
        $h = [math]::Min($p.attn, [math]::Ceiling(($needF8 - $budget) / ($needF8 / $p.attn)))
        $env_.LLAMA_VK_KV_HOST_LAYERS = "$h"; $env_.LLAMA_VK_KV_HOST_DIRECT = '1'
        $tier = "kv-ram ($h of $($p.attn) KV layers in RAM)"
        $notes += 'decode reads the RAM-resident KV over PCIe on every token; a smaller -Ctx keeps it on the GPU'
        if ($n -eq 1 -and $gpus[0].dev -like 'ROCm*' -and -not $mtpAsked) { $notes += '-Mtp writes several times faster in this plan (R216)' }
    }
    if ($n -ge 2) { $ts = @($gpus | ForEach-Object { [math]::Max(1, $_.free - 1000) }) } else { $ts = @(1) }
}

# Windows lets this server take 127.0.0.1:8080 while another program listens on all addresses of port 8080: both run without an error, and
# whether a client reaches the one or the other depends on whether it says 127.0.0.1 or localhost
if (-not $Json) {
    $taken = @([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() | ForEach-Object { $_.Port } | Sort-Object -Unique)
    if ($Port -in $taken) {
        $asked = $Port
        $owner = @(Get-NetTCPConnection -LocalPort $asked -State Listen -ErrorAction SilentlyContinue |
            ForEach-Object { (Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue).ProcessName } | Where-Object { $_ } | Select-Object -Unique) -join ', '
        $owner = if ($owner) { $owner } else { 'another program' }
        if ($PSBoundParameters.ContainsKey('Port')) {
            $notes += "port $asked is also used by ${owner}: clients may reach that program instead of this server"
        } else {
            while ($Port -in $taken) { $Port++ }
            $notes += "port $asked is used by ${owner}, so this server takes $Port; -Port picks another one"
        }
    }
}

if (-not $kvTypeK) { $kvTypeK = $kvType }
$kvLabel = if ($kvTypeK -eq $kvType) { $kvType } else { "$kvTypeK/$kvType" }
$devArg = ($gpus | ForEach-Object { $_.dev }) -join ','
if ($n -eq 1 -and $devArg -like 'ROCm*' -and -not $env:HIP_VISIBLE_DEVICES) {
    $env_.HIP_VISIBLE_DEVICES = $devArg -replace '\D', ''
    if ($env_.Contains('GGML_CUDA_EXPERT_ARENA')) { $env_.GGML_CUDA_EXPERT_ARENA = $env_.GGML_CUDA_EXPERT_ARENA.Replace("$devArg=", 'ROCm0=') }
    $devArg = 'ROCm0'   # the only one the server sees
}
$args_ += @('-m', $file, '-c', "$Ctx", '-fa', 'on', '-ctk', $kvTypeK, '-ctv', $kvType, '-ngl', '999',
            '-dev', $devArg, '-sm', 'layer', '-ts', ($ts -join ','),
            '-b', "$batch", '-ub', "$ubatch", '-t', "$Threads", '-np', '1', '-fit', 'off', '--jinja',
            '--host', $Listen, '--port', "$Port")
if ($env_.Contains('LLAMA_VK_EXPERTS_HOST') -or $env_.Contains('LLAMA_VK_EXPERTS_DISK')) {
    # the server keeps finished prompts in RAM (8 GiB by default); leave that RAM to pinned experts and file cache
    $args_ += @('--cache-ram', '2048')
    # pinned experts and the PLE table (10.7 GB for Q4) do not fit in RAM together: stream the table (D160)
    $env_.LLAMA_PLE_STREAM = '1'
}
# D169: ngram-v2 drafts what the conversation already holds (an agent rewriting a file): the longest exact match
# of the last 12+ tokens, drafts of up to 63 tokens, re-anchored after each edit. Qwen4 Q4 on 2 cards, file edits:
# 391 t/s alone (117 without drafts), 448 next to MTP (191 with MTP alone); prose unchanged. D171: qwen35 rolls
# back by replay too, so Qwen3.8 drafts as long next to MTP: 259 t/s (110 before, 86 with MTP alone).
# Not with experts in RAM or on disk and no MTP: a long draft is verified as one batch, which streams every
# RAM-resident expert layer over PCIe; one rejected draft cost Q6 on one card 2.2 s (64K: 59.6 -> 39.5 tok/s).
# Next to MTP with experts in RAM the drafts are capped at the MTP depth and use the expert cache like decode.
$ngram = -not $NoNgram
$ngramLabel = ''
$expertsOut = $env_.Contains('LLAMA_VK_EXPERTS_HOST') -or $env_.Contains('LLAMA_VK_EXPERTS_DISK')
# R250: not so for NemoChonk, whose missing experts are computed on the CPU (R185): files that come back with changes 90 -> 116-130 t/s
if ($ngram -and $expertsOut -and -not $Mtp -and $Model -ne 'nemochonk') {
    $ngram = $false
    $notes += 'ngram is off: with experts in RAM a rejected draft streams them over PCIe'
}
$specTypes = @()
if ($ngram) { $specTypes += 'ngram-v2'; $ngramLabel = ', ngram-v2' }
if ($Mtp) { $specTypes += 'draft-mtp' }
if ($specTypes.Count -gt 0) { $args_ += @('--spec-type', ($specTypes -join ',')) }
# R236: Muse has no MTP, and a pass over 2-4 tokens takes 1 ms per token more than one over a single token (22 ms): where no long match is
# found, up to 3 tokens from what followed the last one or two tokens before. Six tasks 52.9 -> 57.3 t/s, none slower
if ($ngram -and $Model -eq 'muse') { $args_ += @('--spec-ngram-v2-n-short', '3') }
# R250: Qwen4 without MTP pays 1.8-2.7 ms for a second token next to 8.4 for the first, so one token, and only from a chance of 25% on.
# Q6 on two cards, eight tasks: 112 -> 117 t/s, arithmetic +10%, code +5%, prose and Russian as before
if ($ngram -and $p.moe -and -not $Mtp -and $Model -ne 'nemochonk') {
    $args_ += @('--spec-ngram-v2-n-short', '1')
    if ($null -eq $env:LLAMA_NGRAM_V2_SHORT_MIN) { $env_.LLAMA_NGRAM_V2_SHORT_MIN = '0.25' }
}
if ($ngram -and $Model -eq 'nemochonk' -and -not $Mtp) {
    $args_ += @('--spec-ngram-v2-n-max', "$ncDraft")
    $ngramLabel = ", ngram-v2 (drafts of up to $ncDraft tokens)"
}
if ($Mtp) {
    $draftN = 2; if (-not $p.moe) { $draftN = 3 }
    if ($Model -eq 'qwen38' -and $mtpRam) { $draftN = 8 }
    if ($Model -eq 'nemochonk') {
        # R184: the server ends a draft where the next token stops paying, so this is only the upper limit
        $draftN = [math]::Min(6, $ncDraft)
        $args_ += @('--shard', $p.head)
    }
    $args_ += @('--spec-draft-n-max', "$draftN")
    if ($ngram -and $kvGroups) { $args_ += @('--spec-ngram-v2-n-max', "$kvGroups") }
    if ($ngram -and $expertsOut) {
        $args_ += @('--spec-ngram-v2-n-max', "$draftN")
        $ngramLabel = ", ngram-v2 (drafts of up to $draftN tokens: experts in RAM)"
    }
}
$args_ += $Extra

# --------------------------------------------------------------------------- report
if ($Json) {
    $gpuList = @($gpus | ForEach-Object {
        [ordered]@{ dev = $_.dev; name = $_.name; total_mib = $_.total; free_mib = $_.free; others_mib = $_.others } })
    $plan = [ordered]@{
        preset = $Model; name = $p.name; model = $file; bin = $Bin; tier = $tier; ctx = $Ctx; kv = $kvLabel
        mtp = [bool]$Mtp; ngram = [bool]$ngram; threads = $Threads; ram_mib = $ramMiB
        gpus = $gpuList; split = @($cardLines); notes = @($notes); env = $env_; args = @($args_)
    }
    ConvertTo-Json -InputObject $plan -Depth 6 -Compress
    exit 0
}
Write-Host "model : $($p.name)  ($file)"
foreach ($g in $gpus) {
    $held = if ($g.others -ge 64) { ", other processes hold $($g.others) MiB" } else { '' }
    Write-Host ("GPU   : {0} {1}: {2} MiB, {3} MiB free{4}" -f $g.dev, $g.name, $g.total, $g.free, $held)
}
foreach ($c in $cardLines) { Write-Host "split : $c" }
Write-Host ("RAM   : {0} MiB, threads {1}" -f $ramMiB, $Threads)
Write-Host "plan  : $tier, context $Ctx, KV $kvLabel$(if ($Mtp) { ', MTP' })$ngramLabel"
foreach ($nt in $notes) { Write-Host "note  : $nt" -ForegroundColor Yellow }
Write-Host ''
foreach ($k in $env_.Keys) { Write-Host "`$env:$k = '$($env_[$k])'" }
Write-Host ("& '{0}' {1}" -f $Bin, (($args_ | ForEach-Object { if ($_ -match '[\s|()\[\]*]') { "'$_'" } else { $_ } }) -join ' '))
Write-Host ''
if ($DryRun) { exit 0 }

# The variables are for this server only. Left in the window they changed the next start there: Qwen4 after Qwen3.8 took its drafts and wrote
# 92 instead of 109 t/s, and a plan for two cards saw one
$before = @{}
foreach ($k in $env_.Keys) {
    $before[$k] = [Environment]::GetEnvironmentVariable($k)
    Set-Item -Path "env:$k" -Value $env_[$k]
}
Write-Host "starting; open http://$($Listen):$Port when it says 'server is listening'" -ForegroundColor Green
try {
    & $Bin @args_
} finally {
    # Ctrl+C comes here, too
    foreach ($k in $env_.Keys) {
        if ($null -eq $before[$k]) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "env:$k" -Value $before[$k] }
    }
}
