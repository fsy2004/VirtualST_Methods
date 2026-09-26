param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('real')]
    [string]$Phase,
    [ValidateSet('run01')]
    [string]$Attempt = 'run01'
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = (Resolve-Path -LiteralPath (Join-Path $here '..\..')).Path
$controller = [Diagnostics.Process]::GetCurrentProcess()
$controllerStarted = [DateTimeOffset]$controller.StartTime.ToUniversalTime()
$invokedUtc = [DateTimeOffset]::UtcNow
$cpuCap = 250.0
$wallCap = 450.0
$memoryCap = 1L * 1024L * 1024L * 1024L
$outputCap = 32L * 1024L * 1024L
$receiptReserve = 256L * 1024L
$activeOutputCeiling = $outputCap - $receiptReserve
$globalPriorCpu = 53.602795
$globalPriorWall = 205.6051445
$globalCpuCap = 900.0
$globalWallCap = 1800.0
$pythonPath = 'C:\Users\fsy\Desktop\VirtualST_Methods\work\c16-venv\Scripts\python.exe'
$ledgerPath = Join-Path $here 'execution_ledger.json'
$lockPath = Join-Path $here 'source_lock.json'
$releasePath = Join-Path $here ("release_{0}_{1}.json" -f $Phase, $Attempt)
$startPath = Join-Path $here 'attempt_001_started.json'
$receiptPath = Join-Path $here 'attempt_001.json'
$stdoutPath = Join-Path $here 'attempt_001.stdout.txt'
$stderrPath = Join-Path $here 'attempt_001.stderr.txt'
$fixturePath = Join-Path $here 'fixture_result_run01.json'
$runPath = Join-Path $here 'run01'
$staticNames = @('execution_config.json', 'input_manifest.json',
                 'run_c16.py', 'invoke_c16.ps1', 'source_lock.json')

function Sha256([string]$path) {
    return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-Object([string]$path) {
    return Get-Content -LiteralPath $path -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable
}

function Write-ImmutableObject([string]$path, [object]$value) {
    $bytes = [Text.UTF8Encoding]::new($false).GetBytes(
        (($value | ConvertTo-Json -Depth 30 -Compress) + "`n"))
    $stream = [IO.FileStream]::new($path, [IO.FileMode]::CreateNew,
                                   [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    } finally { $stream.Dispose() }
}

function Owned-OutputBytes {
    $sum = 0L
    foreach ($file in Get-ChildItem -LiteralPath $here -Recurse -File) {
        if ($file.DirectoryName -eq $here -and
            ($file.Name -in $staticNames -or $file.Name -like 'release_*.json')) {
            continue
        }
        $sum += [int64]$file.Length
    }
    return $sum
}

function Safe-RepoPath([string]$relative) {
    if ([string]::IsNullOrWhiteSpace($relative) -or
        [IO.Path]::IsPathRooted($relative)) {
        throw 'Source-lock path must be a nonempty relative path.'
    }
    $path = [IO.Path]::GetFullPath((Join-Path $repo ($relative -replace '/', '\')))
    if (-not $path.StartsWith(($repo.TrimEnd('\') + '\'),
                              [StringComparison]::OrdinalIgnoreCase)) {
        throw "Source-lock path escapes the sole repository: $relative"
    }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Source-lock file missing: $relative"
    }
    return $path
}

# Any marker or output from a prior start consumes the only C16 invocation.
foreach ($path in @($ledgerPath, $startPath, $receiptPath, $stdoutPath,
                   $stderrPath, $fixturePath, $runPath)) {
    if (Test-Path -LiteralPath $path) {
        throw 'C16 run01 already has a start, ledger, receipt or output; retry is forbidden.'
    }
}
Write-ImmutableObject $startPath ([ordered]@{
    schema = 'virtualst.c16_attempt_started.v1'; attempt_index = 1
    phase = $Phase; attempt = $Attempt; invoked_utc = $invokedUtc.ToString('o')
    prior_global_cpu_seconds = $globalPriorCpu
    prior_global_wall_seconds = $globalPriorWall
    prior_c15_r1_r2_cpu_seconds = 8.234375
    prior_c15_r1_r2_wall_seconds = 44.1192588
})

$process = $null
$outStream = $null
$errStream = $null
$outTask = $null
$errTask = $null
$exitCode = $null
$stopReason = $null
$errorText = $null
$peakCombined = 0L
$childCpu = 0.0
$lockHash = $null
$releaseHash = $null
$fixtureReadError = $null
try {
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
        throw 'Pinned C16 venv Python executable is missing.'
    }
    $configPath = Join-Path $here 'execution_config.json'
    $manifestPath = Join-Path $here 'input_manifest.json'
    if (-not (Test-Path -LiteralPath $configPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw 'Frozen C16 config and copied input manifest are required.'
    }
    $config = Read-Object $configPath
    $configuredPythonPath = ($config.runtime_python -replace '/', '\')
    if ($config.schema -ne 'virtualst.c16_execution_config.v1' -or
        $config.phase -ne $Phase -or $config.attempt -ne $Attempt -or
        $configuredPythonPath -ne $pythonPath -or
        $config.runtime_versions.cvxpy -ne '1.7.5' -or
        $config.runtime_versions.clarabel -ne '0.11.1' -or
        $config.solver_name -ne 'CLARABEL' -or $config.solver_warm_start -ne $false -or
        $config.solver_fallback -ne $false -or
        $config.solver_options.Count -ne 5 -or
        $config.solver_options.max_iter -ne 200 -or
        $config.solver_options.tol_gap_abs -ne 1e-8 -or
        $config.solver_options.tol_gap_rel -ne 1e-8 -or
        $config.solver_options.tol_feas -ne 1e-8 -or
        $config.solver_options.max_threads -ne 1 -or
        $config.fixture_result.expected_tests -ne 9 -or
        $config.limits.whole_cpu_seconds -ne $cpuCap -or
        $config.limits.external_wall_seconds -ne $wallCap -or
        $config.limits.conservative_combined_peak_working_set_bytes -ne $memoryCap -or
        $config.limits.new_scientific_output_bytes -ne $outputCap -or
        $config.limits.receipt_ledger_reserve_bytes -ne $receiptReserve -or
        $config.limits.numerical_threads -ne 1 -or
        $config.limits.global_prior_cpu_seconds -ne $globalPriorCpu -or
        $config.limits.global_prior_wall_seconds -ne $globalPriorWall -or
        $config.limits.global_cpu_ceiling_seconds -ne $globalCpuCap -or
        $config.limits.global_wall_ceiling_seconds -ne $globalWallCap) {
        throw 'C16 config does not match the frozen external controller contract.'
    }
    if (-not (Test-Path -LiteralPath $lockPath -PathType Leaf)) {
        throw 'Reviewed C16 source_lock.json is required.'
    }
    $lockHash = Sha256 $lockPath
    $lock = Read-Object $lockPath
    $required = @(
        'src/c16_common_moments.py', 'tests/test_c16_common_moments.py',
        'experiments/C16_COMMON_MOMENTS/run_c16.py',
        'experiments/C16_COMMON_MOMENTS/invoke_c16.ps1',
        'experiments/C16_COMMON_MOMENTS/execution_config.json',
        'experiments/C16_COMMON_MOMENTS/input_manifest.json',
        'coordination/hub/C16_EXECUTION_CARD_v001.md',
        'workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.md',
        'workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.json',
        'workstreams/validation_design/C16_RUNTIME_v001.json',
        'experiments/C15_REAL_NATIVE_R2/source_lock.json',
        'experiments/C15_REAL_NATIVE_R2/run01/descriptive_summary.json',
        'experiments/C15_REAL_NATIVE_R2/run01/function_rows.json'
    )
    if ($lock.schema -ne 'virtualst.c16_source_lock.v1' -or
        $null -eq $lock.sha256) {
        throw 'Incomplete C16 source lock.'
    }
    foreach ($relative in $required) {
        if ($lock.sha256.Keys -notcontains $relative) {
            throw "C16 source lock omits: $relative"
        }
    }
    foreach ($relative in $lock.sha256.Keys) {
        if ($lock.sha256[$relative] -notmatch '^[0-9a-f]{64}$' -or
            (Sha256 (Safe-RepoPath $relative)) -ne $lock.sha256[$relative]) {
            throw "Source/config/reference changed before invocation: $relative"
        }
    }
    if ((Sha256 $manifestPath) -ne
        $config.saved_reference_artifacts.copied_input_manifest_sha256) {
        throw 'C16 input manifest differs from frozen C15-R2 bytes.'
    }
    foreach ($entry in @('source_lock', 'descriptive_summary', 'function_rows')) {
        $reference = $config.saved_reference_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Saved C15 reference changed: $entry"
        }
    }
    if (-not (Test-Path -LiteralPath $releasePath -PathType Leaf)) {
        throw 'Root C16 scientific release is absent.'
    }
    $releaseHash = Sha256 $releasePath
    $release = Read-Object $releasePath
    if ($release.schema -ne 'virtualst.c16_root_release.v1' -or
        $release.status -ne 'RELEASED' -or $release.phase -ne $Phase -or
        $release.attempt -ne $Attempt -or $release.source_lock_sha256 -ne $lockHash) {
        throw 'Root release does not bind this exact C16 source and phase.'
    }
    $controller.Refresh()
    if ($controller.TotalProcessorTime.TotalSeconds -ge $cpuCap -or
        $globalPriorCpu + $controller.TotalProcessorTime.TotalSeconds -ge $globalCpuCap -or
        ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds -ge $wallCap -or
        $globalPriorWall + ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds -ge $globalWallCap -or
        $controller.WorkingSet64 -ge $memoryCap -or
        (Owned-OutputBytes) -ge $activeOutputCeiling) {
        throw 'C16 resource cap reached before child start.'
    }

    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $pythonPath
    foreach ($argument in @('-B', '-X', 'utf8', '-u',
                             (Join-Path $here 'run_c16.py'),
                             $Phase, '--attempt', $Attempt)) {
        $info.ArgumentList.Add($argument)
    }
    $info.WorkingDirectory = $repo
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($name in @('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
                       'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                       'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')) {
        $info.Environment[$name] = '1'
    }
    $outStream = [IO.FileStream]::new($stdoutPath, [IO.FileMode]::CreateNew,
                                      [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $errStream = [IO.FileStream]::new($stderrPath, [IO.FileMode]::CreateNew,
                                      [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $info
    if (-not $process.Start()) { throw 'C16 Python launch failed.' }
    $outTask = $process.StandardOutput.BaseStream.CopyToAsync($outStream)
    $errTask = $process.StandardError.BaseStream.CopyToAsync($errStream)
    while (-not $process.HasExited) {
        $process.Refresh()
        $controller.Refresh()
        $childCpu = $process.TotalProcessorTime.TotalSeconds
        $c16Cpu = $controller.TotalProcessorTime.TotalSeconds + $childCpu
        $c16Wall = ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
        $combined = [int64]$controller.WorkingSet64 + [int64]$process.WorkingSet64
        if ($combined -gt $peakCombined) { $peakCombined = $combined }
        if ($c16Cpu -ge $cpuCap) { $stopReason = 'C16 whole-process CPU cap' }
        if ($c16Wall -ge $wallCap) { $stopReason = 'C16 startup-inclusive external wall cap' }
        if ($globalPriorCpu + $c16Cpu -ge $globalCpuCap) {
            $stopReason = 'global whole-process CPU ceiling'
        }
        if ($globalPriorWall + $c16Wall -ge $globalWallCap) {
            $stopReason = 'global external wall ceiling'
        }
        if ($combined -ge $memoryCap) { $stopReason = 'combined working-set cap' }
        if ((Owned-OutputBytes) -ge $activeOutputCeiling) {
            $stopReason = 'new scientific output cap with receipt reserve'
        }
        if ($null -ne $stopReason) {
            try { $process.Kill($true) } catch { }
            break
        }
        Start-Sleep -Milliseconds 100
    }
    $process.WaitForExit()
    if ($outTask) { [void]$outTask.GetAwaiter().GetResult() }
    if ($errTask) { [void]$errTask.GetAwaiter().GetResult() }
    $outStream.Flush($true)
    $errStream.Flush($true)
    $exitCode = $process.ExitCode
    $childCpu = [Math]::Max($childCpu, $process.TotalProcessorTime.TotalSeconds)
    $peakCombined = [Math]::Max($peakCombined,
        [int64]$controller.PeakWorkingSet64 + [int64]$process.PeakWorkingSet64)
} catch {
    $errorText = $_.Exception.Message
    if ($process -and -not $process.HasExited) {
        try { $process.Kill($true) } catch { }
        $process.WaitForExit()
    }
} finally {
    if ($outTask) { try { [void]$outTask.GetAwaiter().GetResult() } catch { } }
    if ($errTask) { try { [void]$errTask.GetAwaiter().GetResult() } catch { } }
    if ($outStream) { $outStream.Dispose() }
    if ($errStream) { $errStream.Dispose() }
    if ($process) {
        try { $childCpu = [Math]::Max($childCpu, $process.TotalProcessorTime.TotalSeconds) } catch { }
        try { $peakCombined = [Math]::Max($peakCombined,
            [int64]$controller.PeakWorkingSet64 + [int64]$process.PeakWorkingSet64) } catch { }
        $process.Dispose()
    }
    $controller.Refresh()
    $wholeCpu = [double]$controller.TotalProcessorTime.TotalSeconds + $childCpu
    $externalWall = ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
    $peakCombined = [Math]::Max($peakCombined, [int64]$controller.PeakWorkingSet64)
    if ($wholeCpu -ge $cpuCap) { $stopReason = 'C16 whole-process CPU cap after exit' }
    if ($externalWall -ge $wallCap) { $stopReason = 'C16 startup-inclusive wall cap after exit' }
    if ($globalPriorCpu + $wholeCpu -ge $globalCpuCap) {
        $stopReason = 'global whole-process CPU ceiling after exit'
    }
    if ($globalPriorWall + $externalWall -ge $globalWallCap) {
        $stopReason = 'global external wall ceiling after exit'
    }
    if ($peakCombined -ge $memoryCap) { $stopReason = 'combined peak working-set cap after exit' }
    $newOutputBytes = Owned-OutputBytes
    if ($newOutputBytes -ge $activeOutputCeiling) {
        $stopReason = 'new scientific output cap after exit'
    }
    $markerPath = Join-Path $runPath 'evaluation_opened.json'
    $evaluationOpened = Test-Path -LiteralPath $markerPath -PathType Leaf
    $fixtureResult = $null
    if (Test-Path -LiteralPath $fixturePath -PathType Leaf) {
        try { $fixtureResult = Read-Object $fixturePath }
        catch { $fixtureReadError = $_.Exception.Message }
    }
    $fixtureAccepted = $null -ne $fixtureResult -and
        $fixtureResult.schema -eq 'virtualst.c16_fixture_result.v1' -and
        $fixtureResult.success -eq $true -and
        $fixtureResult.expected_tests -eq 9 -and $fixtureResult.tests_run -eq 9 -and
        $fixtureResult.failure_count -eq 0 -and $fixtureResult.error_count -eq 0 -and
        $fixtureResult.skip_count -eq 0
    if ($exitCode -eq 0 -and -not $fixtureAccepted) {
        $errorText = 'Child exited zero without exact 9/9 fixture evidence.'
    }
    if ($exitCode -eq 0 -and -not $evaluationOpened) {
        $errorText = 'Child exited zero without a durable evaluation-opened marker.'
    }
    $receipt = [ordered]@{
        schema = 'virtualst.c16_external_attempt.v1'; attempt_index = 1
        phase = $Phase; attempt = $Attempt
        invoked_utc = $invokedUtc.ToString('o')
        finished_utc = [DateTimeOffset]::UtcNow.ToString('o')
        source_lock_sha256 = $lockHash; root_release_sha256 = $releaseHash
        python_executable = $pythonPath
        controller_cpu_seconds = [double]$controller.TotalProcessorTime.TotalSeconds
        child_cpu_seconds = $childCpu; whole_cpu_seconds = $wholeCpu
        external_wall_seconds = $externalWall
        prior_global_cpu_seconds = $globalPriorCpu
        prior_global_wall_seconds = $globalPriorWall
        updated_global_cpu_seconds = $globalPriorCpu + $wholeCpu
        updated_global_wall_seconds = $globalPriorWall + $externalWall
        conservative_combined_peak_working_set_upper_bytes = $peakCombined
        new_output_bytes_before_receipt = $newOutputBytes
        output_receipt_ledger_reserve_bytes = $receiptReserve
        exit_code = $exitCode; stop_reason = $stopReason; wrapper_error = $errorText
        evaluation_opened = [bool]$evaluationOpened
        evaluation_opened_marker_sha256 = if ($evaluationOpened) { Sha256 $markerPath } else { $null }
        fixture_accepted = [bool]$fixtureAccepted
        fixture_read_error = $fixtureReadError
        fixture_result_sha256 = if (Test-Path -LiteralPath $fixturePath -PathType Leaf) {
            Sha256 $fixturePath
        } else { $null }
        stdout = if (Test-Path -LiteralPath $stdoutPath -PathType Leaf) {
            [IO.Path]::GetFileName($stdoutPath)
        } else { $null }
        stderr = if (Test-Path -LiteralPath $stderrPath -PathType Leaf) {
            [IO.Path]::GetFileName($stderrPath)
        } else { $null }
        stdout_sha256 = if (Test-Path -LiteralPath $stdoutPath -PathType Leaf) {
            Sha256 $stdoutPath
        } else { $null }
        stderr_sha256 = if (Test-Path -LiteralPath $stderrPath -PathType Leaf) {
            Sha256 $stderrPath
        } else { $null }
        numerical_thread_environment = 'OMP,OMP_THREAD_LIMIT,OPENBLAS,MKL,NUMEXPR,VECLIB,BLIS=1'
    }
    Write-ImmutableObject $receiptPath $receipt
    $ledger = [ordered]@{
        schema = 'virtualst.c16_external_ledger.v1'
        cap = [ordered]@{
            c16_cpu_seconds = $cpuCap; c16_wall_seconds = $wallCap
            combined_peak_working_set_bytes = $memoryCap
            new_scientific_output_bytes = $outputCap
            numerical_threads = 1
            global_cpu_ceiling_seconds = $globalCpuCap
            global_wall_ceiling_seconds = $globalWallCap
        }
        prior_global_cpu_seconds = $globalPriorCpu
        prior_global_wall_seconds = $globalPriorWall
        prior_c15_r1_r2_cpu_seconds = 8.234375
        prior_c15_r1_r2_wall_seconds = 44.1192588
        attempt = $receipt
        updated_global_cpu_seconds = $globalPriorCpu + $wholeCpu
        updated_global_wall_seconds = $globalPriorWall + $externalWall
        updated_utc = [DateTimeOffset]::UtcNow.ToString('o')
    }
    Write-ImmutableObject $ledgerPath $ledger
    if ((Owned-OutputBytes) -gt $outputCap) {
        throw 'C16 final output including attempt receipt and ledger exceeds 32 MiB.'
    }
}
if ($errorText) { throw "C16 wrapper failure: $errorText" }
if ($stopReason) { throw "C16 resource stop: $stopReason" }
if ($null -eq $exitCode) { throw 'C16 child process did not complete.' }
exit $exitCode
