$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\fsy\Desktop\VirtualST_Methods'
$out = Join-Path $repo 'experiments\C14_ERROR_LAW_TILT'
$python = 'C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe'
$info = [System.Diagnostics.ProcessStartInfo]::new()
$info.FileName = $python
$info.WorkingDirectory = $repo
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
@('-B', '-X', 'utf8', 'tests/test_c14_error_law_tilt.py') | ForEach-Object { [void]$info.ArgumentList.Add($_) }
foreach ($name in @('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')) {
    $info.Environment[$name] = '1'
}
$startUtc = [DateTimeOffset]::UtcNow.ToString('o')
$wall = [System.Diagnostics.Stopwatch]::StartNew()
$proc = [System.Diagnostics.Process]::Start($info)
$peak = [int64]0
$finished = $false
while ($wall.Elapsed.TotalMilliseconds -lt 89000) {
    $proc.Refresh()
    $peak = [Math]::Max($peak, [int64]$proc.WorkingSet64)
    $peak = [Math]::Max($peak, [int64]$proc.PeakWorkingSet64)
    if ($proc.WaitForExit(20)) { $finished = $true; break }
}
if (-not $finished) { $proc.Kill(); $proc.WaitForExit() }
$stdout = $proc.StandardOutput.ReadToEnd()
$stderr = $proc.StandardError.ReadToEnd()
$wall.Stop()
$proc.Refresh()
$receipt = [ordered]@{
    schema = 'c14-a1-attempt-v001'
    command = "$python -B -X utf8 tests/test_c14_error_law_tilt.py"
    reason = 'final verification of required alias/refinement and all-infeasible bank assertions added within existing six groups'
    start_utc = $startUtc
    end_utc = [DateTimeOffset]::UtcNow.ToString('o')
    external_wall_seconds = $wall.Elapsed.TotalSeconds
    whole_process_cpu_seconds_post_exit = $proc.TotalProcessorTime.TotalSeconds
    peak_working_set_bytes_live = $peak
    peak_working_set_bytes_post_exit = [int64]$proc.PeakWorkingSet64
    exit_code = $proc.ExitCode
    killed_at_wall_limit = -not $finished
    one_thread_environment = $true
    stdout_file = 'attempt_003_stdout.txt'
    stderr_file = 'attempt_003_stderr.txt'
}
[System.IO.File]::WriteAllText((Join-Path $out 'attempt_003_stdout.txt'), $stdout)
[System.IO.File]::WriteAllText((Join-Path $out 'attempt_003_stderr.txt'), $stderr)
$receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $out 'attempt_003.json') -Encoding utf8
$receipt | ConvertTo-Json -Compress
if ($stderr) { Write-Output $stderr }
