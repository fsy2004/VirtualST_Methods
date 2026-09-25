$ErrorActionPreference = 'Stop'
$repoPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$sourcePath = Join-Path $repoPath 'src\c15_population_headroom.py'
$releasePath = Join-Path $PSScriptRoot 'release_v001.json'
$release = Get-Content -LiteralPath $releasePath -Raw | ConvertFrom-Json
if ($release.status -ne 'RELEASED' -or (Get-FileHash $sourcePath).Hash.ToLower() -ne $release.source_sha256) {
    throw 'H1 source must be independently reviewed and frozen before invocation.'
}
$ledgerPath = Join-Path $PSScriptRoot 'execution_v001.json'
if (Test-Path -LiteralPath $ledgerPath) { throw 'No repeated invocation on this receipt.' }
$pythonPath = (Get-Command python.exe).Source
if (-not $pythonPath.EndsWith('Python312\python.exe', [StringComparison]::OrdinalIgnoreCase)) { throw 'Expected existing Python312.' }
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$info = [Diagnostics.ProcessStartInfo]::new()
$info.FileName = $pythonPath
foreach ($argument in @('-B','-X','utf8','-u',$sourcePath)) { $info.ArgumentList.Add($argument) }
$info.WorkingDirectory = $repoPath
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
$process = [Diagnostics.Process]::new()
$process.StartInfo = $info
$started = [DateTimeOffset]::UtcNow.ToString('o')
$watch = [Diagnostics.Stopwatch]::StartNew()
$peak = 0L
$cpu = $null
$exitCode = $null
$reason = $null
$stdout = ''
$stderr = ''
try {
    if (-not $process.Start()) { throw 'Launch failed.' }
    $outTask = $process.StandardOutput.ReadToEndAsync()
    $errTask = $process.StandardError.ReadToEndAsync()
    while (-not $process.HasExited) {
        $process.Refresh()
        $peak = [Math]::Max($peak, $process.WorkingSet64)
        if ($process.TotalProcessorTime.TotalSeconds -ge 10) { $reason = 'CPU cap' }
        if ($watch.Elapsed.TotalSeconds -ge 30) { $reason = 'wall cap' }
        if ($peak -ge 536870912) { $reason = 'memory cap' }
        $outputSize = (Get-ChildItem -LiteralPath $PSScriptRoot -File | Measure-Object Length -Sum).Sum
        if ($outputSize -ge 2097152) { $reason = 'output cap' }
        if ($null -ne $reason) { $process.Kill(); break }
        Start-Sleep -Milliseconds 50
    }
    $process.WaitForExit()
    $watch.Stop()
    $exitCode = $process.ExitCode
    $stdout = $outTask.GetAwaiter().GetResult()
    $stderr = $errTask.GetAwaiter().GetResult()
    $cpu = $process.TotalProcessorTime.TotalSeconds
    $peak = [Math]::Max($peak, $process.PeakWorkingSet64)
} finally {
    $watch.Stop()
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'stdout_v001.txt'), $stdout)
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'stderr_v001.txt'), $stderr)
    [ordered]@{schema='virtualst.c15.h1.execution.v001';started_utc=$started;ended_utc=[DateTimeOffset]::UtcNow.ToString('o');source_sha256=(Get-FileHash $sourcePath).Hash.ToLower();wrapper_sha256=(Get-FileHash $PSCommandPath).Hash.ToLower();release_sha256=(Get-FileHash $releasePath).Hash.ToLower();python=$pythonPath;whole_cpu_seconds=$cpu;external_wall_seconds=$watch.Elapsed.TotalSeconds;peak_working_set_bytes=$peak;exit_code=$exitCode;stop_reason=$reason;prior_global_cpu=45.227795;prior_global_wall=159.8796805} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $ledgerPath -Encoding utf8
    $process.Dispose()
}
Write-Output $stdout
if ($stderr) { Write-Output $stderr }
if ($reason) { throw $reason }
exit $exitCode
