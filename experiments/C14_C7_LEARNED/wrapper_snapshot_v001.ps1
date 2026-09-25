param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('literal','prepare-table','supportive-fit','supportive-cal-eval','null-fit','null-cal-eval','hostile-fit','hostile-cal-eval')]
    [string]$Phase
)

$ErrorActionPreference = 'Stop'
$experimentPath = $PSScriptRoot
$repoPath = (Resolve-Path -LiteralPath (Join-Path $experimentPath '..\..')).Path
$sourcePath = Join-Path $repoPath 'src\c14_c7_learned_comparison.py'
$pythonPath = (Get-Command python.exe -ErrorAction Stop).Source
if (-not $pythonPath.EndsWith('Python312\python.exe', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'The exact existing Python312 executable is required.'
}
$ledgerPath = Join-Path $experimentPath 'execution_ledger_v001.json'
$ledger = if (Test-Path -LiteralPath $ledgerPath) {
    Get-Content -LiteralPath $ledgerPath -Raw | ConvertFrom-Json -AsHashtable
} else {
    @{ schema = 'virtualst.c14-c7.external-ledger.v001'; attempts = @() }
}
$priorAttempts = @($ledger.attempts)
foreach ($prior in $priorAttempts) {
    if ($null -eq $prior.whole_cpu_seconds -or $null -eq $prior.external_wall_seconds) {
        throw 'Unknown prior charge requires root review before another phase.'
    }
}
$priorCpu = 0.0
$priorWall = 0.0
foreach ($prior in $priorAttempts) {
    $priorCpu += [double]$prior.whole_cpu_seconds
    $priorWall += [double]$prior.external_wall_seconds
}
if ($priorCpu -ge 120.0 -or $priorWall -ge 300.0) {
    throw 'C14-C7 cumulative allocation already exhausted.'
}
$attemptIndex = $priorAttempts.Count + 1
$stdoutPath = Join-Path $experimentPath ('attempt_{0:d3}_stdout.txt' -f $attemptIndex)
$stderrPath = Join-Path $experimentPath ('attempt_{0:d3}_stderr.txt' -f $attemptIndex)
if ((Test-Path -LiteralPath $stdoutPath) -or (Test-Path -LiteralPath $stderrPath)) {
    throw 'Attempt output path already exists; preserve all prior attempts.'
}
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:C14_C7_WRAPPED = '1'
$env:C14_C7_LAUNCH_UNIX = [string]([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0)
$startUtc = [DateTimeOffset]::UtcNow.ToString('o')
$watch = [System.Diagnostics.Stopwatch]::StartNew()
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $pythonPath
$startInfo.ArgumentList.Add('-B')
$startInfo.ArgumentList.Add('-X')
$startInfo.ArgumentList.Add('utf8')
$startInfo.ArgumentList.Add('-u')
$startInfo.ArgumentList.Add($sourcePath)
$startInfo.ArgumentList.Add('--phase')
$startInfo.ArgumentList.Add($Phase)
$startInfo.WorkingDirectory = $repoPath
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$process = [System.Diagnostics.Process]::new()
$process.StartInfo = $startInfo
$peakLive = $null
$wholeCpu = $null
$exitCode = $null
$stdout = ''
$stderr = ''
$stopReason = $null
$lastOutputCheck = -1.0
try {
    if (-not $process.Start()) { throw 'Python process did not start.' }
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    while (-not $process.HasExited) {
        try {
            $process.Refresh()
            $sample = [int64]$process.WorkingSet64
            if ($null -eq $peakLive -or $sample -gt $peakLive) { $peakLive = $sample }
            $liveCpu = $process.TotalProcessorTime.TotalSeconds
        } catch {
            if (-not $process.HasExited) {
                $stopReason = 'live process resource sampling failed'
                try { $process.Kill() } catch { }
            }
            break
        }
        if ($priorCpu + $liveCpu -ge 120.0) { $stopReason = 'cumulative whole-process CPU cap' }
        if ($priorWall + $watch.Elapsed.TotalSeconds -ge 300.0) { $stopReason = 'cumulative external wall cap' }
        if ($peakLive -ge 536870912) { $stopReason = 'live working-set cap' }
        if ($watch.Elapsed.TotalSeconds - $lastOutputCheck -ge 1.0) {
            $lastOutputCheck = $watch.Elapsed.TotalSeconds
            $outputBytes = 0L
            Get-ChildItem -LiteralPath $experimentPath -Recurse -File | ForEach-Object { $outputBytes += $_.Length }
            $outputBytes += (Get-Item -LiteralPath $sourcePath).Length
            $testPath = Join-Path $repoPath 'tests\test_c14_c7_adapter.py'
            if (Test-Path -LiteralPath $testPath) { $outputBytes += (Get-Item -LiteralPath $testPath).Length }
            if ($outputBytes -ge 33554432) { $stopReason = 'owned new-output size cap' }
        }
        if ($null -ne $stopReason) {
            try { $process.Kill() } catch { }
            break
        }
        Start-Sleep -Milliseconds 100
    }
    $process.WaitForExit()
    $watch.Stop()
    $exitCode = $process.ExitCode
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    $stderr = $stderrTask.GetAwaiter().GetResult()
    $runtimeReported = $null
    try {
        $lastLine = @($stdout -split "`r?`n" | Where-Object { $_.Trim() })[-1]
        $runtimeReported = ($lastLine | ConvertFrom-Json -AsHashtable).runtime
    } catch { $runtimeReported = $null }
    try { $wholeCpu = $process.TotalProcessorTime.TotalSeconds } catch { $wholeCpu = $null }
    try {
        $postExitPeak = [int64]$process.PeakWorkingSet64
        if ($null -eq $peakLive -or $postExitPeak -gt $peakLive) { $peakLive = $postExitPeak }
    } catch { }
} finally {
    $watch.Stop()
    [System.IO.File]::WriteAllText($stdoutPath, $stdout, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText($stderrPath, $stderr, [System.Text.UTF8Encoding]::new($false))
    $attempt = @{
        attempt_index = $attemptIndex
        phase = $Phase
        started_utc = $startUtc
        ended_utc = [DateTimeOffset]::UtcNow.ToString('o')
        exit_code = $exitCode
        whole_cpu_seconds = $wholeCpu
        external_wall_seconds = $watch.Elapsed.TotalSeconds
        live_sampled_peak_working_set_bytes = $peakLive
        forced_stop_reason = $stopReason
        python_executable = $pythonPath
        runtime_reported = $runtimeReported
        numerical_thread_env = @{
            OPENBLAS_NUM_THREADS = $env:OPENBLAS_NUM_THREADS
            OMP_NUM_THREADS = $env:OMP_NUM_THREADS
            MKL_NUM_THREADS = $env:MKL_NUM_THREADS
        }
        stdout_file = [System.IO.Path]::GetFileName($stdoutPath)
        stderr_file = [System.IO.Path]::GetFileName($stderrPath)
        stdout_sha256 = (Get-FileHash -LiteralPath $stdoutPath -Algorithm SHA256).Hash.ToLowerInvariant()
        stderr_sha256 = (Get-FileHash -LiteralPath $stderrPath -Algorithm SHA256).Hash.ToLowerInvariant()
        source_sha256 = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
        config_sha256 = (Get-FileHash -LiteralPath (Join-Path $experimentPath 'config_v001.json') -Algorithm SHA256).Hash.ToLowerInvariant()
        wrapper_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
        test_sha256 = (Get-FileHash -LiteralPath (Join-Path $repoPath 'tests\test_c14_c7_adapter.py') -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $ledger.attempts = @($priorAttempts) + @($attempt)
    $ledger.last_updated_utc = [DateTimeOffset]::UtcNow.ToString('o')
    $temporary = "$ledgerPath.tmp"
    $ledger | ConvertTo-Json -Depth 15 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $ledgerPath -Force
    $process.Dispose()
}
if ($stdout) { Write-Output $stdout }
if ($stderr) { Write-Warning $stderr }
if ($null -ne $stopReason) { throw "C14-C7 resource stop: $stopReason" }
if ($null -eq $exitCode) { throw 'Whole-process launch/exit status unknown; ledger retains attempt.' }
exit $exitCode
