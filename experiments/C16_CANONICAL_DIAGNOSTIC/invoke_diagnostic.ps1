param()
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\fsy\Desktop\VirtualST_Methods'
$base = Join-Path $repo 'experiments\C16_CANONICAL_DIAGNOSTIC'
$release = Get-Content -LiteralPath (Join-Path $base 'release.json') -Raw | ConvertFrom-Json
foreach ($entry in $release.files) {
    $actual = (Get-FileHash -LiteralPath (Join-Path $repo $entry.path) -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $entry.sha256) { throw "Frozen hash mismatch: $($entry.path)" }
}
$out = Join-Path $base 'run01'
if (Test-Path -LiteralPath $out) { throw 'Unique diagnostic attempt already exists' }
$null = New-Item -ItemType Directory -Path $out
$watch = [Diagnostics.Stopwatch]::StartNew()
$controller = [Diagnostics.Process]::GetCurrentProcess()
$controllerCpu0 = $controller.TotalProcessorTime.TotalSeconds
$psi = [Diagnostics.ProcessStartInfo]::new()
$psi.FileName = 'C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe'
$psi.WorkingDirectory = $repo
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.ArgumentList.Add('-u')
$psi.ArgumentList.Add((Join-Path $base 'diagnose.py'))
$psi.ArgumentList.Add('--output')
$psi.ArgumentList.Add((Join-Path $out 'diagnostic_result.json'))
$psi.Environment['__PYVENV_LAUNCHER__'] = Join-Path $repo 'work\c16-venv\Scripts\python.exe'
$psi.Environment['PYTHONDONTWRITEBYTECODE'] = '1'
foreach ($key in @('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')) { $psi.Environment[$key] = '1' }
$child = [Diagnostics.Process]::new()
$child.StartInfo = $psi
$limit = $null
$childCpu = 0.0
$combinedPeak = 0L
$exitCode = $null
$errorText = $null
try {
    if (-not $child.Start()) { throw 'Actual Python did not start' }
    $stdoutTask = $child.StandardOutput.ReadToEndAsync()
    $stderrTask = $child.StandardError.ReadToEndAsync()
    do {
        $child.Refresh()
        $controller.Refresh()
        $childCpu = [Math]::Max($childCpu, $child.TotalProcessorTime.TotalSeconds)
        $whole = $childCpu + $controller.TotalProcessorTime.TotalSeconds - $controllerCpu0
        $combinedPeak = [Math]::Max($combinedPeak, $child.PeakWorkingSet64 + $controller.PeakWorkingSet64)
        $bytes = (Get-ChildItem -LiteralPath $out -File -Recurse | Measure-Object Length -Sum).Sum
        if ($whole -gt 10) { $limit = 'CPU' }
        if ($watch.Elapsed.TotalSeconds -gt 30) { $limit = 'WALL' }
        if ($combinedPeak -gt 536870912) { $limit = 'MEMORY' }
        if ($bytes -gt 2097152) { $limit = 'OUTPUT' }
        if ($limit) { if (-not $child.HasExited) { $child.Kill($true) }; break }
        if (-not $child.HasExited) { Start-Sleep -Milliseconds 50 }
    } while (-not $child.HasExited)
    $child.WaitForExit()
    $exitCode = $child.ExitCode
    $stdoutTask.GetAwaiter().GetResult() | Set-Content -LiteralPath (Join-Path $out 'stdout.txt') -Encoding utf8
    $stderrTask.GetAwaiter().GetResult() | Set-Content -LiteralPath (Join-Path $out 'stderr.txt') -Encoding utf8
    $child.Refresh()
    $controller.Refresh()
    $childCpu = [Math]::Max($childCpu, $child.TotalProcessorTime.TotalSeconds)
    $combinedPeak = [Math]::Max($combinedPeak, $child.PeakWorkingSet64 + $controller.PeakWorkingSet64)
} catch { $errorText = $_.Exception.Message; if ($child.Id -and -not $child.HasExited) { $child.Kill($true); $child.WaitForExit() } }
$controller.Refresh()
$controllerCpu = $controller.TotalProcessorTime.TotalSeconds - $controllerCpu0
$receipt = [ordered]@{
    schema='virtualst.c16_canonical_diagnostic_attempt.v1'; actual_python_pid=$child.Id
    unique_attempt='run01'; exit_code=$exitCode; limit_stop=$limit; wrapper_error=$errorText
    child_cpu_seconds=$childCpu; controller_cpu_seconds=$controllerCpu
    whole_cpu_seconds=($childCpu + $controllerCpu); conservative_cpu_charge=[Math]::Ceiling($childCpu + $controllerCpu + 0.1)
    wrapper_wall_seconds=$watch.Elapsed.TotalSeconds; conservative_combined_peak_bytes=$combinedPeak
    global_prior_reserved_cpu=376.227795; global_prior_wall=225.1978099
    release_sha256=(Get-FileHash -LiteralPath (Join-Path $base 'release.json') -Algorithm SHA256).Hash.ToLower()
}
$receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $base 'attempt_001.json') -Encoding utf8
$receipt | ConvertTo-Json -Compress
if ($exitCode -ne 0 -or $limit -or $errorText) { exit 1 }
