param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('fixture', 'real')]
    [string]$Phase,
    [ValidateSet('run01', 'run02')]
    [string]$Attempt = 'run01'
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = (Resolve-Path -LiteralPath (Join-Path $here '..\..')).Path
$controller = [Diagnostics.Process]::GetCurrentProcess()
$controllerStarted = [DateTimeOffset]$controller.StartTime.ToUniversalTime()
$invokedUtc = [DateTimeOffset]::UtcNow
$cpuCap = 200.0
$wallCap = 300.0
$memoryCap = 512L * 1024L * 1024L
$outputCap = 32L * 1024L * 1024L
# Leave room for the immutable attempt receipt and replacement ledger.
$outputReceiptReserve = 256L * 1024L
$activeOutputCeiling = $outputCap - $outputReceiptReserve
$ledgerPath = Join-Path $here 'execution_ledger.json'
$lockPath = Join-Path $here 'source_lock.json'
$releasePath = Join-Path $here ("release_{0}_{1}.json" -f $Phase, $Attempt)
$staticNames = @('execution_config.json', 'input_manifest.json',
                 'run_c15_native.py', 'invoke_c15_native.ps1', 'source_lock.json')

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
    if ([IO.Path]::IsPathRooted($relative)) { throw 'Absolute source-lock path is forbidden.' }
    $path = [IO.Path]::GetFullPath((Join-Path $repo ($relative -replace '/', '\')))
    if (-not $path.StartsWith(($repo.TrimEnd('\') + '\'),
                             [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Source-lock path escapes the sole repository.'
    }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Source-lock file missing: $relative"
    }
    return $path
}

$prior = @()
if (Test-Path -LiteralPath $ledgerPath) {
    $ledger = Read-Object $ledgerPath
    if ($ledger.schema -ne 'virtualst.c15_r1_external_ledger.v1') {
        throw 'Unrecognized cumulative C15 ledger.'
    }
    $prior = @($ledger.attempts)
}
foreach ($old in $prior) {
    if ($null -eq $old.whole_cpu_seconds -or $null -eq $old.external_wall_seconds) {
        throw 'Unknown prior resource charge; root review required.'
    }
    if ($old.stop_reason) {
        throw 'A prior resource stop closed the C15 card; no repair invocation is allowed.'
    }
}
$priorCpu = 0.0
$priorWall = 0.0
foreach ($old in $prior) {
    $priorCpu += [double]$old.whole_cpu_seconds
    $priorWall += [double]$old.external_wall_seconds
}
$index = $prior.Count + 1
if ($index -gt 3 -or $priorCpu -ge $cpuCap -or $priorWall -ge $wallCap) {
    throw 'C15 invocation count or cumulative resource cap exhausted.'
}
if ($index -eq 1) {
    if ($Phase -ne 'fixture' -or $Attempt -ne 'run01') {
        throw 'The first C15 invocation must be the literal fixture.'
    }
} elseif ($index -eq 2) {
    if ($prior[0].phase -ne 'fixture') { throw 'Invalid first C15 phase.' }
    if ($prior[0].exit_code -eq 0 -and -not $prior[0].stop_reason) {
        if ($Phase -ne 'real' -or $Attempt -ne 'run01') {
            throw 'The accepted fixture must be followed by real run01.'
        }
    } elseif ($Phase -ne 'fixture' -or $Attempt -ne 'run02') {
        throw 'Only one reviewed fixture repair may follow a failed fixture.'
    }
} else {
    if ($prior[0].phase -eq 'fixture' -and $prior[0].exit_code -eq 0 -and
        $prior[1].phase -eq 'real' -and $prior[1].attempt -eq 'run01' -and
        $prior[1].exit_code -ne 0 -and -not $prior[1].evaluation_opened) {
        if ($Phase -ne 'real' -or $Attempt -ne 'run02') {
            throw 'Only one pre-evaluation real repair may follow real run01.'
        }
    } elseif ($prior[0].phase -eq 'fixture' -and $prior[0].exit_code -ne 0 -and
              $prior[1].phase -eq 'fixture' -and $prior[1].exit_code -eq 0) {
        if ($Phase -ne 'real' -or $Attempt -ne 'run01') {
            throw 'A reviewed fixture repair must be followed by real run01.'
        }
    } else { throw 'No further invocation is registered.' }
}
if ($Attempt -eq 'run02') {
    $failedReceipt = Join-Path $here ('attempt_{0:d3}.json' -f ($index - 1))
    if (-not (Test-Path -LiteralPath $failedReceipt)) {
        throw 'Repair requires an immutable failed-attempt receipt.'
    }
    $expectedFailedHash = Sha256 $failedReceipt
    if (Test-Path -LiteralPath (Join-Path $here 'run01\evaluation_opened.json')) {
        throw 'Evaluation truth was opened in run01; repair is forbidden.'
    }
} else { $expectedFailedHash = $null }

$startPath = Join-Path $here ('attempt_{0:d3}_started.json' -f $index)
$receiptPath = Join-Path $here ('attempt_{0:d3}.json' -f $index)
if (Test-Path -LiteralPath $startPath) { throw 'A prior unclosed attempt exists.' }
if (Test-Path -LiteralPath $receiptPath) { throw 'Immutable attempt receipt exists.' }
Write-ImmutableObject $startPath ([ordered]@{
    schema = 'virtualst.c15_r1_attempt_started.v1'; attempt_index = $index
    phase = $Phase; attempt = $Attempt; invoked_utc = $invokedUtc.ToString('o')
    prior_cpu_seconds = $priorCpu; prior_wall_seconds = $priorWall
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
$pythonPath = 'C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe'
$stdoutPath = Join-Path $here ('attempt_{0:d3}.stdout.txt' -f $index)
$stderrPath = Join-Path $here ('attempt_{0:d3}.stderr.txt' -f $index)
try {
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
        throw 'Registered existing Python312 runtime is missing.'
    }
    if (-not (Test-Path -LiteralPath $lockPath -PathType Leaf)) {
        throw 'Reviewed source_lock.json is required.'
    }
    $lockHash = Sha256 $lockPath
    $lock = Read-Object $lockPath
    if ($lock.schema -ne 'virtualst.c15_r1_source_lock.v1' -or
        $lock.sha256.Count -lt 10) { throw 'Incomplete C15 source lock.' }
    foreach ($relative in $lock.sha256.Keys) {
        if ((Sha256 (Safe-RepoPath $relative)) -ne $lock.sha256[$relative]) {
            throw "Source/config changed before invocation: $relative"
        }
    }
    if (-not (Test-Path -LiteralPath $releasePath -PathType Leaf)) {
        throw 'Root scientific release is absent.'
    }
    $releaseHash = Sha256 $releasePath
    $release = Read-Object $releasePath
    if ($release.schema -ne 'virtualst.c15_r1_root_release.v1' -or
        $release.status -ne 'RELEASED' -or $release.phase -ne $Phase -or
        $release.attempt -ne $Attempt -or $release.source_lock_sha256 -ne $lockHash) {
        throw 'Root release does not bind this exact phase/source lock.'
    }
    if ($Attempt -eq 'run02' -and
        ($release.failed_attempt_receipt_sha256 -ne $expectedFailedHash -or
         $release.repair_class -ne 'demonstrated_pre_evaluation_implementation')) {
        throw 'Repair release lacks the exact preserved failure evidence.'
    }
    if ((Owned-OutputBytes) -ge $activeOutputCeiling) {
        throw 'New-output cap lacks receipt/ledger reserve.'
    }
    foreach ($name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                       'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                       'BLIS_NUM_THREADS')) {
        [Environment]::SetEnvironmentVariable($name, '1', 'Process')
    }
    if ($Phase -eq 'fixture') {
        [Environment]::SetEnvironmentVariable('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1', 'Process')
    }
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $pythonPath
    foreach ($argument in @('-B', '-X', 'utf8', '-u',
                             (Join-Path $here 'run_c15_native.py'),
                             $Phase, '--attempt', $Attempt)) {
        $info.ArgumentList.Add($argument)
    }
    $info.WorkingDirectory = $repo
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $outStream = [IO.FileStream]::new($stdoutPath, [IO.FileMode]::CreateNew,
                                      [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $errStream = [IO.FileStream]::new($stderrPath, [IO.FileMode]::CreateNew,
                                      [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $info
    if (-not $process.Start()) { throw 'Python launch failed.' }
    $outTask = $process.StandardOutput.BaseStream.CopyToAsync($outStream)
    $errTask = $process.StandardError.BaseStream.CopyToAsync($errStream)
    while (-not $process.HasExited) {
        $process.Refresh()
        $controller.Refresh()
        $childCpu = $process.TotalProcessorTime.TotalSeconds
        $totalCpu = $priorCpu + $controller.TotalProcessorTime.TotalSeconds + $childCpu
        $totalWall = $priorWall + ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
        $combined = [int64]$controller.WorkingSet64 + [int64]$process.WorkingSet64
        if ($combined -gt $peakCombined) { $peakCombined = $combined }
        if ($totalCpu -ge $cpuCap) { $stopReason = 'cumulative whole-process CPU cap' }
        if ($totalWall -ge $wallCap) { $stopReason = 'cumulative external wall cap' }
        if ($combined -ge $memoryCap) { $stopReason = 'combined working-set cap' }
        if ((Owned-OutputBytes) -ge $activeOutputCeiling) { $stopReason = 'new-output cap' }
        if ($null -ne $stopReason) {
            try { $process.Kill($true) } catch { }
            break
        }
        Start-Sleep -Milliseconds 100
    }
    $process.WaitForExit()
    if ($outTask) { $outTask.GetAwaiter().GetResult() }
    if ($errTask) { $errTask.GetAwaiter().GetResult() }
    $outStream.Flush($true)
    $errStream.Flush($true)
    $exitCode = $process.ExitCode
    $childCpu = $process.TotalProcessorTime.TotalSeconds
    $peakCombined = [Math]::Max($peakCombined, [int64]$controller.PeakWorkingSet64 +
                               [int64]$process.PeakWorkingSet64)
    if ($exitCode -eq 0 -and (Owned-OutputBytes) -ge $activeOutputCeiling) {
        $stopReason = 'new-output cap after process exit'
    }
} catch {
    $errorText = $_.Exception.Message
    if ($process -and -not $process.HasExited) {
        try { $process.Kill($true) } catch { }
        $process.WaitForExit()
    }
} finally {
    if ($outTask) { try { $outTask.GetAwaiter().GetResult() } catch { } }
    if ($errTask) { try { $errTask.GetAwaiter().GetResult() } catch { } }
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
    if ($priorCpu + $wholeCpu -ge $cpuCap) { $stopReason = 'cumulative whole-process CPU cap' }
    if ($priorWall + $externalWall -ge $wallCap) { $stopReason = 'cumulative external wall cap' }
    if ($peakCombined -ge $memoryCap) { $stopReason = 'combined working-set cap' }
    if ((Owned-OutputBytes) -ge $activeOutputCeiling) { $stopReason = 'new-output cap' }
    $markerPath = Join-Path $here ("{0}\evaluation_opened.json" -f $Attempt)
    $evaluationOpened = ($Phase -eq 'real') -and
        (Test-Path -LiteralPath $markerPath -PathType Leaf)
    $receipt = [ordered]@{
        schema = 'virtualst.c15_r1_external_attempt.v1'; attempt_index = $index
        phase = $Phase; attempt = $Attempt
        invoked_utc = $invokedUtc.ToString('o')
        finished_utc = [DateTimeOffset]::UtcNow.ToString('o')
        source_lock_sha256 = $lockHash; root_release_sha256 = $releaseHash
        python_executable = $pythonPath
        controller_cpu_seconds = [double]$controller.TotalProcessorTime.TotalSeconds
        child_cpu_seconds = $childCpu; whole_cpu_seconds = $wholeCpu
        external_wall_seconds = $externalWall
        cumulative_cpu_seconds = $priorCpu + $wholeCpu
        cumulative_wall_seconds = $priorWall + $externalWall
        conservative_combined_peak_working_set_upper_bytes = $peakCombined
        new_output_bytes_before_receipt = Owned-OutputBytes
        output_receipt_ledger_reserve_bytes = $outputReceiptReserve
        exit_code = $exitCode; stop_reason = $stopReason; wrapper_error = $errorText
        evaluation_opened = [bool]$evaluationOpened
        evaluation_opened_marker_sha256 = if ($evaluationOpened) { Sha256 $markerPath } else { $null }
        stdout = if (Test-Path -LiteralPath $stdoutPath) { [IO.Path]::GetFileName($stdoutPath) } else { $null }
        stderr = if (Test-Path -LiteralPath $stderrPath) { [IO.Path]::GetFileName($stderrPath) } else { $null }
        stdout_sha256 = if (Test-Path -LiteralPath $stdoutPath) { Sha256 $stdoutPath } else { $null }
        stderr_sha256 = if (Test-Path -LiteralPath $stderrPath) { Sha256 $stderrPath } else { $null }
        numerical_thread_environment = 'OMP,OPENBLAS,MKL,NUMEXPR,VECLIB,BLIS=1'
    }
    Write-ImmutableObject $receiptPath $receipt
    $newLedger = [ordered]@{
        schema = 'virtualst.c15_r1_external_ledger.v1'
        cap = [ordered]@{ cpu_seconds = $cpuCap; wall_seconds = $wallCap
                           peak_working_set_bytes = $memoryCap; new_output_bytes = $outputCap }
        attempts = @($prior) + @($receipt)
        updated_utc = [DateTimeOffset]::UtcNow.ToString('o')
    }
    $temporary = "$ledgerPath.tmp"
    if (Test-Path -LiteralPath $temporary) { throw 'Unresolved temporary ledger exists.' }
    $json = ($newLedger | ConvertTo-Json -Depth 30 -Compress) + "`n"
    [IO.File]::WriteAllText($temporary, $json, [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination $ledgerPath -Force
    if ((Owned-OutputBytes) -gt $outputCap) {
        throw 'C15 final output including receipt/ledger exceeds 32 MiB.'
    }
}
if ($errorText) { throw "C15 wrapper failure: $errorText" }
if ($stopReason) { throw "C15 resource stop: $stopReason" }
if ($null -eq $exitCode) { throw 'C15 child process did not complete.' }
exit $exitCode
