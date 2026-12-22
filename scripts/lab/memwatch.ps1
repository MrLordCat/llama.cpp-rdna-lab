# GPU adapter memory (dedicated / shared) and system RAM once a second until the -Stop file exists.
# Memory counters only: the GPU engine counters slow decode. Rows are appended every sample, so a run that is
# stopped early keeps its trace. Columns: t (Unix epoch seconds, one decimal), adapter, dedicated_mb, shared_mb.
# Used by scripts/lab/labkit/memwatch.py (lab longctx).
param([Parameter(Mandatory = $true)][string]$Out, [Parameter(Mandatory = $true)][string]$Stop, [int]$IntervalMs = 1000)
$ErrorActionPreference = 'Continue'
't,adapter,dedicated_mb,shared_mb' | Set-Content -Path $Out -Encoding utf8NoBOM
$names = '\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage', '\Memory\Available MBytes', '\Memory\Committed Bytes'
while (-not (Test-Path $Stop)) {
    $s = (Get-Counter -Counter $names -ErrorAction SilentlyContinue).CounterSamples
    $t = '{0:F1}' -f ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0)
    $rows = New-Object System.Collections.Generic.List[string]
    $by = @{}
    foreach ($c in $s) {
        if ($c.Path -match 'available mbytes') { [void]$rows.Add("$t,RAM_available,$([int]$c.CookedValue),0"); continue }
        if ($c.Path -match 'committed bytes') { [void]$rows.Add("$t,RAM_committed,$([int]($c.CookedValue / 1MB)),0"); continue }
        $a = $c.InstanceName
        if (-not $by.ContainsKey($a)) { $by[$a] = @(0, 0) }
        if ($c.Path -match 'dedicated usage') { $by[$a][0] = $c.CookedValue } else { $by[$a][1] = $c.CookedValue }
    }
    foreach ($a in $by.Keys) {
        [void]$rows.Add("$t,$a," + [string][int]($by[$a][0] / 1MB) + ',' + [string][int]($by[$a][1] / 1MB))
    }
    if ($rows.Count -gt 0) { $rows | Add-Content -Path $Out -Encoding utf8NoBOM }
    Start-Sleep -Milliseconds $IntervalMs
}
