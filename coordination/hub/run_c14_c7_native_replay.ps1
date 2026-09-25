param([ValidateSet('SUPPORTIVE','NULL','HOSTILE-TYING')][string]$ProcessName='SUPPORTIVE')
$ErrorActionPreference='Stop'
$repoRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$experiment=Join-Path $repoRoot 'experiments/C14_C7_LEARNED'
$ledgerPath=Join-Path $experiment 'execution_ledger_v001.json'
$ledger=Get-Content -LiteralPath $ledgerPath -Raw|ConvertFrom-Json -AsHashtable
$previous=@($ledger.attempts)
$priorCpu=0.0; $priorWall=0.0
foreach($entry in $previous){
    if($null -eq $entry.whole_cpu_seconds -or $null -eq $entry.external_wall_seconds){throw 'Unknown prior charge'}
    $priorCpu += [double]$entry.whole_cpu_seconds
    $priorWall += [double]$entry.external_wall_seconds
}
if($priorCpu -ge 120 -or $priorWall -ge 300){throw 'Card allocation exhausted'}
$scriptPath=Join-Path $PSScriptRoot 'c14_c7_native_replay.py'
$resultPath=Join-Path $PSScriptRoot "C14_C7_${ProcessName}_NATIVE_REPLAY_v001.json"
$receiptPath=Join-Path $PSScriptRoot "C14_C7_${ProcessName}_NATIVE_REPLAY_EXECUTION_v001.json"
if((Test-Path -LiteralPath $resultPath) -or (Test-Path -LiteralPath $receiptPath)){throw 'Replay already attempted'}
$startInfo=[System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName='C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe'
foreach($argument in @('-B','-X','utf8',$scriptPath,'--process',$ProcessName,'--output',$resultPath)){$startInfo.ArgumentList.Add($argument)}
$startInfo.WorkingDirectory=$repoRoot
$startInfo.UseShellExecute=$false; $startInfo.CreateNoWindow=$true
$startInfo.RedirectStandardOutput=$true; $startInfo.RedirectStandardError=$true
foreach($key in @('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')){$startInfo.Environment[$key]='1'}
$proc=[System.Diagnostics.Process]::new(); $proc.StartInfo=$startInfo
$watch=[System.Diagnostics.Stopwatch]::StartNew()
$start=[DateTimeOffset]::UtcNow.ToString('o')
$peak=$null; $cpu=$null; $code=$null; $stopReason=$null; $out=''; $err=''
try{
    if(-not $proc.Start()){throw 'Replay process failed to start'}
    $outTask=$proc.StandardOutput.ReadToEndAsync(); $errTask=$proc.StandardError.ReadToEndAsync()
    while(-not $proc.HasExited){
        $proc.Refresh()
        $livePeak=$proc.WorkingSet64
        if($null -eq $peak -or $livePeak -gt $peak){$peak=$livePeak}
        if($priorCpu+$proc.TotalProcessorTime.TotalSeconds -ge 120){$stopReason='CPU cap'}
        if($priorWall+$watch.Elapsed.TotalSeconds -ge 300){$stopReason='Wall cap'}
        if($peak -ge 536870912){$stopReason='Memory cap'}
        $ownedBytes=0L
        Get-ChildItem -LiteralPath $experiment -Recurse -File|ForEach-Object{$ownedBytes += $_.Length}
        Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*c14_c7*' -File|ForEach-Object{$ownedBytes += $_.Length}
        if($ownedBytes -ge 33554432){$stopReason='Output cap'}
        if($null -ne $stopReason){$proc.Kill(); break}
        Start-Sleep -Milliseconds 100
    }
    $proc.WaitForExit(); $watch.Stop()
    $code=$proc.ExitCode
    $out=$outTask.GetAwaiter().GetResult(); $err=$errTask.GetAwaiter().GetResult()
    try{$cpu=$proc.TotalProcessorTime.TotalSeconds}catch{$cpu=$null}
    try{if($proc.PeakWorkingSet64 -gt $peak){$peak=$proc.PeakWorkingSet64}}catch{}
}finally{
    $watch.Stop()
    $attempt=[ordered]@{attempt_index=$previous.Count+1;phase='root-native-replay';process=$ProcessName;started_utc=$start;ended_utc=[DateTimeOffset]::UtcNow.ToString('o');exit_code=$code;whole_cpu_seconds=$cpu;external_wall_seconds=$watch.Elapsed.TotalSeconds;live_sampled_peak_working_set_bytes=$peak;forced_stop_reason=$stopReason;stdout=$out;stderr=$err;audit_source_sha256=(Get-FileHash -LiteralPath $scriptPath -Algorithm SHA256).Hash.ToLowerInvariant();wrapper_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant();source_sha256=(Get-FileHash -LiteralPath (Join-Path $repoRoot 'src/c14_c7_learned_comparison.py') -Algorithm SHA256).Hash.ToLowerInvariant();config_sha256=(Get-FileHash -LiteralPath (Join-Path $experiment 'config_v001.json') -Algorithm SHA256).Hash.ToLowerInvariant()}
    $attempt|ConvertTo-Json -Depth 8|Set-Content -LiteralPath $receiptPath -Encoding utf8
    $ledger.attempts=@($previous)+@($attempt)
    $ledger.last_updated_utc=[DateTimeOffset]::UtcNow.ToString('o')
    $ledger|ConvertTo-Json -Depth 15|Set-Content -LiteralPath $ledgerPath -Encoding utf8
    $proc.Dispose()
}
if($out){Write-Output $out}
if($err){Write-Warning $err}
if($null -eq $code -or $null -ne $stopReason){throw 'Replay did not complete within allocation'}
exit $code
