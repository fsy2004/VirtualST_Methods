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
$outputCap = 48L * 1024L * 1024L
$receiptReserve = 256L * 1024L
$activeOutputCeiling = $outputCap - $receiptReserve
$globalPriorCpu = 407.14967
$globalPriorWall = 399.6271766
$globalCpuCap = 900.0
$globalWallCap = 1800.0
$pythonPath = 'C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe'
$venvPythonPath = 'C:\Users\fsy\Desktop\VirtualST_Methods\work\c16-venv\Scripts\python.exe'
$venvPrefix = 'C:\Users\fsy\Desktop\VirtualST_Methods\work\c16-venv'
$basePrefix = 'C:\Users\fsy\AppData\Local\Programs\Python\Python312'
$ledgerPath = Join-Path $here 'execution_ledger.json'
$lockPath = Join-Path $here 'source_lock.json'
$releasePath = Join-Path $here ("release_{0}_{1}.json" -f $Phase, $Attempt)
$startPath = Join-Path $here 'attempt_001_started.json'
$receiptPath = Join-Path $here 'attempt_001.json'
$stdoutPath = Join-Path $here 'attempt_001.stdout.txt'
$stderrPath = Join-Path $here 'attempt_001.stderr.txt'
$fixturePath = Join-Path $here 'fixture_result_run01.json'
$runPath = Join-Path $here 'run01'
$identityPath = Join-Path $here 'interpreter_identity_run01.json'
$grantPath = Join-Path $here 'interpreter_grant_run01.json'
$journalPath = Join-Path $runPath 'solve_journal.jsonl'
$staticNames = @('execution_config.json', 'input_manifest.json',
                 'run_c17.py', 'invoke_c17.ps1', 'source_lock.json')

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

function Write-AtomicImmutableObject([string]$path, [object]$value) {
    $temporary = "$path.tmp"
    Write-ImmutableObject $temporary $value
    [IO.File]::Move($temporary, $path)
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

function Normalize-WindowsPath([string]$value) {
    if ([string]::IsNullOrWhiteSpace($value) -or
        -not [IO.Path]::IsPathRooted($value)) {
        throw 'Interpreter identity contains a missing or nonabsolute path.'
    }
    return [IO.Path]::GetFullPath(($value -replace '/', '\')).TrimEnd('\')
}

# Any marker or output from a prior start consumes the only C17 invocation.
foreach ($path in @($ledgerPath, $startPath, $receiptPath, $stdoutPath,
                   $stderrPath, $fixturePath, $runPath, $identityPath, $grantPath)) {
    if (Test-Path -LiteralPath $path) {
        throw 'C17 run01 already has a start, ledger, receipt or output; retry is forbidden.'
    }
}
Write-ImmutableObject $startPath ([ordered]@{
    schema = 'virtualst.c17_r4_attempt_started.v1'; attempt_index = 1
    phase = $Phase; attempt = $Attempt; invoked_utc = $invokedUtc.ToString('o')
    prior_global_cpu_seconds = $globalPriorCpu
    prior_global_wall_seconds = $globalPriorWall
    prior_c17_r3_cpu_seconds_charged = 7.875
    prior_c17_r3_outer_wall_seconds_bound = 46.849
    prior_c17_r2_cpu_seconds_charged = 5.90625
    prior_c17_r2_outer_wall_seconds_bound = 28.765
    prior_c17_cpu_seconds_charged = 2.859375
    prior_c17_outer_wall_seconds_bound = 24.9
    prior_c16_r1_cpu_seconds_reserved_not_measured = 320.0
    prior_c16_r1_outer_wall_seconds = 9.5915475
    prior_c16_r2_cpu_seconds_charged = 2.625
    prior_c16_r2_outer_wall_seconds = 10.0011179
    prior_canonical_diagnostic_cpu_seconds_reserved = 1.0
    prior_canonical_diagnostic_outer_wall_seconds = 4.4773667
    prior_c16_r3_cpu_seconds_charged = 2.703125
    prior_c16_r3_outer_wall_seconds_bound = 21.846
    prior_c16_r4_cpu_seconds_charged = 10.578125
    prior_c16_r4_outer_wall_seconds_bound = 47.592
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
$identityHash = $null
$grantHash = $null
$grantIssued = $false
$childPid = $null
try {
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath $venvPythonPath -PathType Leaf)) {
        throw 'Pinned C17 base interpreter or venv identity executable is missing.'
    }
    $configPath = Join-Path $here 'execution_config.json'
    $manifestPath = Join-Path $here 'input_manifest.json'
    if (-not (Test-Path -LiteralPath $configPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw 'Frozen C17 config and copied input manifest are required.'
    }
    $config = Read-Object $configPath
    $configuredPythonPath = Normalize-WindowsPath $config.runtime_python
    $configuredVenvPath = Normalize-WindowsPath $config.runtime_venv_executable
    if ($config.schema -ne 'virtualst.c17_r4_execution_config.v1' -or
        $config.card -ne 'coordination/hub/C17_R4_SCALAR_CLOSURE_CARD_v001.md' -or
        $config.c17_r3_card -ne 'coordination/hub/C17_R3_EXACT_CONGRUENCE_CARD_v001.md' -or
        $config.c17_r2_card -ne 'coordination/hub/C17_R2_LINEAR_CANONICAL_CORRECTION_v001.md' -or
        $config.c17_original_card -ne 'coordination/hub/C17_EXECUTION_CARD_v001.md' -or
        $config.phase -ne $Phase -or $config.attempt -ne $Attempt -or
        $configuredPythonPath -ne $pythonPath -or
        $configuredVenvPath -ne $venvPythonPath -or
        (Sha256 $pythonPath) -ne $config.runtime_python_sha256 -or
        (Sha256 $venvPythonPath) -ne $config.runtime_venv_executable_sha256 -or
        (Sha256 (Join-Path $venvPrefix 'pyvenv.cfg')) -ne $config.runtime_venv_cfg_sha256 -or
        $config.runtime_versions.cvxpy -ne '1.7.5' -or
        $config.runtime_versions.clarabel -ne '0.11.1' -or
        $config.solver_name -ne 'CLARABEL' -or
        $config.solver_dtype -ne 'float64' -or
        $config.solver_warm_start -ne $false -or
        $config.solver_verbose -ne $false -or
        $config.solver_fallback -ne $false -or
        $config.solver_options.Count -ne 5 -or
        $config.solver_options.max_iter -ne 200 -or
        $config.solver_options.tol_gap_abs -ne 1e-8 -or
        $config.solver_options.tol_gap_rel -ne 1e-8 -or
        $config.solver_options.tol_feas -ne 1e-8 -or
        $config.solver_options.max_threads -ne 1 -or
        $config.solver_acceptance.allowed_status_pairs.Count -ne 2 -or
        $config.solver_acceptance.allowed_status_pairs[0].Count -ne 3 -or
        $config.solver_acceptance.allowed_status_pairs[0].clarabel_status -ne 'Solved' -or
        $config.solver_acceptance.allowed_status_pairs[0].cvxpy_status -ne 'optimal' -or
        $config.solver_acceptance.allowed_status_pairs[0].report_label -ne 'full-status' -or
        $config.solver_acceptance.allowed_status_pairs[1].Count -ne 3 -or
        $config.solver_acceptance.allowed_status_pairs[1].clarabel_status -ne 'AlmostSolved' -or
        $config.solver_acceptance.allowed_status_pairs[1].cvxpy_status -ne 'optimal_inaccurate' -or
        $config.solver_acceptance.allowed_status_pairs[1].report_label -ne 'approximate-status' -or
        $config.solver_acceptance.require_original_validation_for_approximate -ne $true -or
        $config.solver_acceptance.raw_primal_dual_residual_max -ne 1e-7 -or
        $config.solver_acceptance.relative_objective_gap_max -ne 1e-7 -or
        $config.solver_acceptance.original_primal_feasibility_max -ne 1e-7 -or
        $config.solver_acceptance.psd_eigenvalue_relative_floor -ne -1e-7 -or
        $config.solver_acceptance.post_fit_projection_or_clipping -ne $false -or
        $config.status_reporting.Count -ne 6 -or
        $config.status_reporting.counts_by_arm -ne $true -or
        $config.status_reporting.max_primal_residual_by_arm -ne $true -or
        $config.status_reporting.max_dual_residual_by_arm -ne $true -or
        $config.status_reporting.max_scaled_primal_dual_gap_by_arm -ne $true -or
        $config.status_reporting.checkpoint_and_summary -ne $true -or
        $config.status_reporting.science_calls_only -ne $true -or
        $config.fitting.native_basis_columns -ne 4 -or
        $config.fitting.gene_block_count -ne 8 -or
        $config.fitting.nuisance_role_fits -ne 5 -or
        $config.fitting.new_scientific_gene_solves_max -ne 520 -or
        $config.fitting.analytic_nugget_stages_expected -ne 104 -or
        $config.fitting.total_scientific_stages_max -ne 624 -or
        $config.fitting.level_dim -ne 5 -or
        $config.fitting.shape_dim -ne 4 -or
        $config.fitting.energy_epsilon -ne 1e-6 -or
        $config.fitting.scientific_gene_objective_backend_scale -ne 8 -or
        $config.fitting.direct_split_three_family_gene_objective_scale -ne 8 -or
        $config.fitting.blend_stage_count -ne 2 -or
        $config.fitting.new_scientific_solves_by_arm.Count -ne 5 -or
        $config.fitting.new_scientific_solves_by_arm.C17_SPLIT_ENERGY -ne 104 -or
        $config.fitting.new_scientific_solves_by_arm.SPLIT_FIELD_BLEND_NUGGET -ne 104 -or
        $config.fitting.new_scientific_solves_by_arm.TIED_LEVEL_SHAPE_TRACE -ne 104 -or
        $config.fitting.new_scientific_solves_by_arm.SPLIT_ENERGY_FROBENIUS -ne 104 -or
        $config.fitting.new_scientific_solves_by_arm.DIRECT_SPLIT_MAE -ne 104 -or
        $config.fitting.analytic_stages_by_arm.Count -ne 1 -or
        $config.fitting.analytic_stages_by_arm.SPLIT_FIELD_BLEND_NUGGET -ne 104 -or
        $config.scored_arms.candidate -ne 'C17_SPLIT_ENERGY' -or
        ($config.scored_arms.new_genuine_controls -join ',') -ne 'SPLIT_FIELD_BLEND_NUGGET,TIED_LEVEL_SHAPE_TRACE,SPLIT_ENERGY_FROBENIUS,DIRECT_SPLIT_MAE' -or
        $config.scored_arms.saved_c15_scientific_references.Count -ne 10 -or
        ($config.scored_arms.saved_c16_scientific_references -join ',') -ne 'C16_COMMON_MOMENT,DIRECT_EXPANDED_MAE,COMMON_MEAN_PLUS_NUGGET,MOMENT_NO_CONDUCTANCE' -or
        $config.scored_arms.total -ne 19 -or
        $config.scored_arms.genuine_controls -ne 18 -or
        $config.split_field.level_dim -ne 5 -or
        $config.split_field.shape_dim -ne 4 -or
        $config.split_field.energy_gram_epsilon -ne 1e-6 -or
        $config.split_field.direct_linear_features -ne 11 -or
        $config.split_field.direct_h_features -ne 17 -or
        $config.split_field.rank_drop_or_whitening -ne $false -or
        $config.split_field.psd_lift_and_nonnegative_tau -ne $true -or
        $config.objective_mapping.matrix_representation -ne 'unrestricted_upper_triangle_affine_symmetric' -or
        $config.objective_mapping.candidate_penalty -ne 'alpha_R_e_alpha_plus_trace_Q_e_M_plus_tau' -or
        $config.objective_mapping.frobenius_control_penalty -ne 'alpha_R_e_alpha_plus_b_Q_e_b_plus_trace_Q_e_M_Q_e_M_plus_tau_squared' -or
        $config.objective_mapping.backend_scale_by_arm.Count -ne 6 -or
        $config.objective_mapping.backend_scale_by_arm.C17_SPLIT_ENERGY -ne 8 -or
        $config.objective_mapping.backend_scale_by_arm.SPLIT_FIELD_BLEND_NUGGET -ne 8 -or
        $config.objective_mapping.backend_scale_by_arm.TIED_LEVEL_SHAPE_TRACE -ne 8 -or
        $config.objective_mapping.backend_scale_by_arm.SPLIT_ENERGY_FROBENIUS -ne 8 -or
        $config.objective_mapping.backend_scale_by_arm.DIRECT_SPLIT_MAE -ne 8 -or
        $config.objective_mapping.backend_scale_by_arm.TINY_PSD -ne 1 -or
        $config.objective_mapping.blend_stage_backend_scale.Count -ne 2 -or
        $config.objective_mapping.blend_stage_backend_scale.mean -ne 8 -or
        $config.objective_mapping.blend_stage_backend_scale.nugget -ne 8 -or
        ($config.objective_mapping.required_views -join ',') -ne 'raw_primal_dual,canonical_quadratic_plus_offset,chain_inverted,reconstructed_expression,recomputed_original' -or
        $config.objective_mapping.relative_absolute_tolerance -ne 1e-7 -or
        $config.objective_mapping.canonical_offset_required_every_call -ne $true -or
        $config.objective_mapping.production_builder_fixed_point_regression -ne $true -or
        $config.objective_mapping.frobenius_full_cross_terms_verified -ne $true -or
        $config.objective_mapping.tied_equality_checked -ne $true -or
        $config.objective_mapping.blend_stage_objectives_checked_separately -ne $true -or
        $config.objective_mapping.absent_p_policy.Count -ne 6 -or
        $config.objective_mapping.absent_p_policy.allowed_phase -ne 'science' -or
        $config.objective_mapping.absent_p_policy.allowed_arm -ne 'SPLIT_FIELD_BLEND_NUGGET' -or
        $config.objective_mapping.absent_p_policy.allowed_stage -ne 'nugget' -or
        $config.objective_mapping.absent_p_policy.require_affine_original_objective -ne $true -or
        $config.objective_mapping.absent_p_policy.interpretation -ne 'implicit_zero_for_affine_blend_nugget' -or
        $config.objective_mapping.absent_p_policy.reject_other_absent_p -ne $true -or
        $config.objective_mapping.canonical_preparation_failure_journal_event -ne 'preparation_failed' -or
        $config.solver_coordinate_congruence.Count -ne 11 -or
        $config.solver_coordinate_congruence.roots -ne 'symmetric_positive_eigendecomposition_float64' -or
        $config.solver_coordinate_congruence.transform -ne 'gamma_R_root_alpha_beta_Q_root_b_W_Q_root_M_Q_root' -or
        $config.solver_coordinate_congruence.inverse -ne 'alpha_R_inv_gamma_b_Q_inv_beta_M_Q_inv_W_Q_inv' -or
        $config.solver_coordinate_congruence.fit_epsilon_unchanged -ne 1e-6 -or
        $config.solver_coordinate_congruence.allow_eigen_clip -ne $false -or
        $config.solver_coordinate_congruence.allow_rank_drop -ne $false -or
        $config.solver_coordinate_congruence.allow_extra_regularization -ne $false -or
        $config.solver_coordinate_congruence.root_identity_tolerance -ne 1e-7 -or
        $config.solver_coordinate_congruence.original_penalty_and_full_objective_recomputed -ne $true -or
        $config.solver_coordinate_congruence.original_output_upper_triangle -ne 'M' -or
        $config.solver_coordinate_congruence.transformed_psd_additional_only -ne $true -or
        $config.scalar_nugget_policy.Count -ne 11 -or
        $config.scalar_nugget_policy.method -ne 'lower_weighted_median' -or
        $config.scalar_nugget_policy.stages -ne 104 -or
        $config.scalar_nugget_policy.backend_science_max -ne 520 -or
        $config.scalar_nugget_policy.total_science_stages_max -ne 624 -or
        $config.scalar_nugget_policy.analytic_status_label -ne 'closed_form' -or
        $config.scalar_nugget_policy.tie -ne 'smallest_nonnegative_minimizer' -or
        $config.scalar_nugget_policy.h_zero_constant_loss -ne $true -or
        $config.scalar_nugget_policy.reject_negative_h -ne $true -or
        $config.scalar_nugget_policy.original_checks_required -ne $true -or
        $config.scalar_nugget_policy.canonical_zero_p_required -ne $true -or
        ($config.scalar_nugget_policy.analytic_journal_events -join ',') -ne 'analytic_before,analytic_certified,analytic_accepted,analytic_rejected' -or
        $config.fixture_result.schema -ne 'virtualst.c17_r4_fixture_result.v1' -or
        $config.interpreter_handshake.identity_path -ne 'experiments/C17_SPLIT_ENERGY_R4/interpreter_identity_run01.json' -or
        $config.interpreter_handshake.grant_path -ne 'experiments/C17_SPLIT_ENERGY_R4/interpreter_grant_run01.json' -or
        $config.interpreter_handshake.identity_schema -ne 'virtualst.c17_r4_interpreter_identity.v1' -or
        $config.interpreter_handshake.grant_schema -ne 'virtualst.c17_r4_interpreter_grant.v1' -or
        $config.interpreter_handshake.grant_status -ne 'GRANTED' -or
        (Normalize-WindowsPath $config.interpreter_handshake.expected_sys_executable) -ne $venvPythonPath -or
        (Normalize-WindowsPath $config.interpreter_handshake.expected_sys_base_executable) -ne $pythonPath -or
        (Normalize-WindowsPath $config.interpreter_handshake.expected_sys_prefix) -ne $venvPrefix -or
        (Normalize-WindowsPath $config.interpreter_handshake.expected_sys_base_prefix) -ne $basePrefix -or
        $config.interpreter_handshake.grant_wait_seconds_max -ne 30 -or
        $config.fixture_result.expected_tests -ne 10 -or
        $config.fixture_result.required_tests_run -ne 10 -or
        $config.fixture_result.tiny_backend_solves -ne 1 -or
        $config.limits.whole_cpu_seconds -ne $cpuCap -or
        $config.limits.external_wall_seconds -ne $wallCap -or
        $config.limits.conservative_combined_peak_working_set_bytes -ne $memoryCap -or
        $config.limits.new_scientific_output_bytes -ne $outputCap -or
        $config.limits.receipt_ledger_reserve_bytes -ne $receiptReserve -or
        $config.limits.numerical_threads -ne 1 -or
        $config.limits.global_prior_cpu_seconds -ne $globalPriorCpu -or
        $config.limits.global_prior_wall_seconds -ne $globalPriorWall -or
        $config.limits.prior_c17_r3_cpu_seconds_charged -ne 7.875 -or
        $config.limits.prior_c17_r3_outer_wall_seconds_bound -ne 46.849 -or
        $config.limits.prior_c17_cpu_seconds_charged -ne 2.859375 -or
        $config.limits.prior_c17_outer_wall_seconds_bound -ne 24.9 -or
        $config.limits.prior_c17_r2_cpu_seconds_charged -ne 5.90625 -or
        $config.limits.prior_c17_r2_outer_wall_seconds_bound -ne 28.765 -or
        $config.limits.prior_c16_r2_cpu_seconds_charged -ne 2.625 -or
        $config.limits.prior_c16_r2_outer_wall_seconds -ne 10.0011179 -or
        $config.limits.prior_canonical_diagnostic_cpu_seconds_reserved -ne 1.0 -or
        $config.limits.prior_canonical_diagnostic_outer_wall_seconds -ne 4.4773667 -or
        $config.limits.prior_c16_r3_cpu_seconds_charged -ne 2.703125 -or
        $config.limits.prior_c16_r3_outer_wall_seconds_bound -ne 21.846 -or
        $config.limits.prior_c16_r4_cpu_seconds_charged -ne 10.578125 -or
        $config.limits.prior_c16_r4_outer_wall_seconds_bound -ne 47.592 -or
        $config.limits.global_cpu_ceiling_seconds -ne $globalCpuCap -or
        $config.limits.global_wall_ceiling_seconds -ne $globalWallCap) {
        throw 'C17 config does not match the frozen external controller contract.'
    }
    if (-not (Test-Path -LiteralPath $lockPath -PathType Leaf)) {
        throw 'Reviewed C17 source_lock.json is required.'
    }
    $lockHash = Sha256 $lockPath
    $lock = Read-Object $lockPath
    $required = @(
        'src/c17_split_energy_r4.py', 'tests/test_c17_split_energy_r4.py',
        'experiments/C17_SPLIT_ENERGY_R4/run_c17.py',
        'experiments/C17_SPLIT_ENERGY_R4/invoke_c17.ps1',
        'experiments/C17_SPLIT_ENERGY_R4/execution_config.json',
        'experiments/C17_SPLIT_ENERGY_R4/input_manifest.json',
        'coordination/hub/C17_R4_SCALAR_CLOSURE_CARD_v001.md',
        'src/c17_split_energy_r3.py', 'tests/test_c17_split_energy_r3.py',
        'experiments/C17_SPLIT_ENERGY_R3/run_c17.py',
        'experiments/C17_SPLIT_ENERGY_R3/invoke_c17.ps1',
        'experiments/C17_SPLIT_ENERGY_R3/execution_config.json',
        'experiments/C17_SPLIT_ENERGY_R3/input_manifest.json',
        'experiments/C17_SPLIT_ENERGY_R3/source_lock.json',
        'experiments/C17_SPLIT_ENERGY_R3/attempt_001.json',
        'experiments/C17_SPLIT_ENERGY_R3/fixture_result_run01.json',
        'experiments/C17_SPLIT_ENERGY_R3/run01/solve_journal.jsonl',
        'experiments/C17_SPLIT_ENERGY_R3/attempt_001.stderr.txt',
        'workstreams/validation_design/C17_R3_IMPLEMENTATION_RESULT_v001.json',
        'coordination/hub/C17_R3_RESULT_REVIEW_v001.json',
        'coordination/hub/C17_R3_EXACT_CONGRUENCE_CARD_v001.md',
        'src/c17_split_energy_r2.py', 'tests/test_c17_split_energy_r2.py',
        'experiments/C17_SPLIT_ENERGY_R2/run_c17.py',
        'experiments/C17_SPLIT_ENERGY_R2/invoke_c17.ps1',
        'experiments/C17_SPLIT_ENERGY_R2/execution_config.json',
        'experiments/C17_SPLIT_ENERGY_R2/input_manifest.json',
        'experiments/C17_SPLIT_ENERGY_R2/source_lock.json',
        'experiments/C17_SPLIT_ENERGY_R2/attempt_001.json',
        'experiments/C17_SPLIT_ENERGY_R2/fixture_result_run01.json',
        'experiments/C17_SPLIT_ENERGY_R2/run01/solve_journal.jsonl',
        'experiments/C17_SPLIT_ENERGY_R2/attempt_001.stderr.txt',
        'workstreams/validation_design/C17_R2_IMPLEMENTATION_RESULT_v001.json',
        'coordination/hub/C17_R2_RESULT_REVIEW_v001.json',
        'coordination/hub/C17_R2_LINEAR_CANONICAL_CORRECTION_v001.md',
        'coordination/hub/C17_EXECUTION_CARD_v001.md',
        'src/c17_split_energy.py', 'tests/test_c17_split_energy.py',
        'experiments/C17_SPLIT_ENERGY/run_c17.py',
        'experiments/C17_SPLIT_ENERGY/invoke_c17.ps1',
        'experiments/C17_SPLIT_ENERGY/execution_config.json',
        'experiments/C17_SPLIT_ENERGY/input_manifest.json',
        'experiments/C17_SPLIT_ENERGY/source_lock.json',
        'experiments/C17_SPLIT_ENERGY/attempt_001.json',
        'experiments/C17_SPLIT_ENERGY/fixture_result_run01.json',
        'experiments/C17_SPLIT_ENERGY/run01/solve_journal.jsonl',
        'experiments/C17_SPLIT_ENERGY/attempt_001.stderr.txt',
        'workstreams/validation_design/C17_IMPLEMENTATION_RESULT_v001.json',
        'coordination/hub/C17_RESULT_REVIEW_v001.json',
        'workstreams/method_innovation/C17_COMMON_FIELD_DESIGN_v001.md',
        'workstreams/method_innovation/C17_COMMON_FIELD_DESIGN_v001.json',
        'coordination/hub/C16_R4_APPROXIMATE_POLICY_v001.md',
        'coordination/hub/C16_R3_OBJECTIVE_CORRECTION_v001.md',
        'coordination/hub/C16_R2_NUMERICAL_CONTINUATION_v001.md',
        'coordination/hub/C16_CANONICAL_DIAGNOSTIC_CARD_v001.md',
        'coordination/hub/C16_CANONICAL_DIAGNOSTIC_RESULT_v001.md',
        'coordination/hub/C16_EXECUTION_CARD_v001.md',
        'coordination/hub/C16_RESOURCE_DIAGNOSIS_v001.json',
        'workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.md',
        'workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.json',
        'workstreams/validation_design/C16_RUNTIME_v001.json',
        'experiments/C15_REAL_NATIVE_R2/source_lock.json',
        'experiments/C15_REAL_NATIVE_R2/run01/descriptive_summary.json',
        'experiments/C15_REAL_NATIVE_R2/run01/function_rows.json',
        'experiments/C16_COMMON_MOMENTS/source_lock.json',
        'experiments/C16_COMMON_MOMENTS/attempt_001.json',
        'experiments/C16_COMMON_MOMENTS/run01/failed_solver_certificate.json',
        'experiments/C16_COMMON_MOMENTS_R2/source_lock.json',
        'experiments/C16_COMMON_MOMENTS_R2/attempt_001.json',
        'experiments/C16_COMMON_MOMENTS_R2/run01/failed_solver_certificate.json',
        'experiments/C16_CANONICAL_DIAGNOSTIC/run01/diagnostic_result.json',
        'experiments/C16_COMMON_MOMENTS_R3/source_lock.json',
        'experiments/C16_COMMON_MOMENTS_R3/attempt_001.json',
        'experiments/C16_COMMON_MOMENTS_R3/run01/failed_solver_certificate.json',
        'coordination/hub/C16_R3_RESULT_REVIEW_v001.json',
        'workstreams/validation_design/C16_R3_IMPLEMENTATION_RESULT_v001.json',
        'experiments/C16_COMMON_MOMENTS_R4/source_lock.json',
        'experiments/C16_COMMON_MOMENTS_R4/run01/fit_checkpoint.json',
        'experiments/C16_COMMON_MOMENTS_R4/run01/descriptive_summary.json',
        'experiments/C16_COMMON_MOMENTS_R4/run01/new_arm_function_rows.json',
        'experiments/C16_COMMON_MOMENTS_R4/attempt_001.json',
        'workstreams/validation_design/C16_R4_IMPLEMENTATION_RESULT_v001.json',
        'coordination/hub/C16_R4_RESULT_REVIEW_v001.json'
    )
    if ($lock.schema -ne 'virtualst.c17_r4_source_lock.v1' -or
        $null -eq $lock.sha256) {
        throw 'Incomplete C17 source lock.'
    }
    foreach ($relative in $required) {
        if ($lock.sha256.Keys -notcontains $relative) {
            throw "C17 source lock omits: $relative"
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
        throw 'C17 input manifest differs from frozen C15-R2 bytes.'
    }
    foreach ($entry in @('source_lock', 'descriptive_summary', 'function_rows')) {
        $reference = $config.saved_reference_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Saved C15 reference changed: $entry"
        }
    }
    foreach ($entry in @('source_lock', 'fit_checkpoint', 'descriptive_summary',
                         'new_arm_function_rows')) {
        $reference = $config.saved_c16_reference_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Saved C16-R4 scientific reference changed: $entry"
        }
    }
    foreach ($entry in @('source_lock', 'attempt', 'failed_solver_certificate')) {
        $reference = $config.closed_r1_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C16-R1 evidence changed: $entry"
        }
    }
    foreach ($entry in @('source_lock', 'attempt', 'failed_solver_certificate',
                         'canonical_diagnostic')) {
        $reference = $config.closed_r2_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C16-R2 or canonical diagnostic evidence changed: $entry"
        }
    }
    foreach ($entry in @('source_lock', 'attempt', 'failed_solver_certificate',
                         'result_review', 'implementation_result')) {
        $reference = $config.closed_r3_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C16-R3 evidence changed: $entry"
        }
    }
    foreach ($entry in @('attempt', 'implementation_result', 'result_review')) {
        $reference = $config.closed_r4_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C16-R4 evidence changed: $entry"
        }
    }
    if ($config.closed_c17_artifacts.Count -ne 8 -or
        $config.closed_c17_artifacts.status -ne
        'CLOSED_INVALID_IMPLEMENTATION_PRE_EVALUATION; no C17 partial fit reuse') {
        throw 'Closed C17 provenance declaration changed.'
    }
    foreach ($entry in @('source_lock', 'attempt', 'fixture_result',
                         'solve_journal', 'stderr', 'implementation_result',
                         'result_review')) {
        $reference = $config.closed_c17_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C17 evidence changed: $entry"
        }
    }
    $closedC17Lock = Read-Object (Safe-RepoPath $config.closed_c17_artifacts.source_lock.path)
    if ($closedC17Lock.schema -ne 'virtualst.c17_source_lock.v1' -or
        $null -eq $closedC17Lock.sha256) {
        throw 'Closed C17 full source lock is invalid.'
    }
    foreach ($relative in $closedC17Lock.sha256.Keys) {
        if ($closedC17Lock.sha256[$relative] -notmatch '^[0-9a-f]{64}$' -or
            (Sha256 (Safe-RepoPath $relative)) -ne $closedC17Lock.sha256[$relative]) {
            throw "Closed C17 full source lock member changed: $relative"
        }
    }
    if ($config.closed_c17_r2_artifacts.Count -ne 8 -or
        $config.closed_c17_r2_artifacts.status -ne
        'CLOSED_UNCERTAIN_COMPUTATION_PRE_EVALUATION; no C17-R2 partial fit reuse') {
        throw 'Closed C17-R2 provenance declaration changed.'
    }
    foreach ($entry in @('source_lock', 'attempt', 'fixture_result',
                         'solve_journal', 'stderr', 'implementation_result',
                         'result_review')) {
        $reference = $config.closed_c17_r2_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C17-R2 evidence changed: $entry"
        }
    }
    $closedR2Lock = Read-Object (Safe-RepoPath $config.closed_c17_r2_artifacts.source_lock.path)
    if ($closedR2Lock.schema -ne 'virtualst.c17_r2_source_lock.v1' -or
        $null -eq $closedR2Lock.sha256 -or $closedR2Lock.sha256.Count -lt 102) {
        throw 'Closed C17-R2 full source lock is invalid.'
    }
    foreach ($relative in $closedR2Lock.sha256.Keys) {
        if ($closedR2Lock.sha256[$relative] -notmatch '^[0-9a-f]{64}$' -or
            (Sha256 (Safe-RepoPath $relative)) -ne $closedR2Lock.sha256[$relative]) {
            throw "Closed C17-R2 full source lock member changed: $relative"
        }
    }
    if ($config.closed_c17_r3_artifacts.Count -ne 8 -or
        $config.closed_c17_r3_artifacts.status -ne
        'CLOSED_UNCERTAIN_COMPUTATION_PRE_EVALUATION; no C17-R3 partial fit reuse') {
        throw 'Closed C17-R3 provenance declaration changed.'
    }
    foreach ($entry in @('source_lock', 'attempt', 'fixture_result',
                         'solve_journal', 'stderr', 'implementation_result',
                         'result_review')) {
        $reference = $config.closed_c17_r3_artifacts[$entry]
        if ((Sha256 (Safe-RepoPath $reference.path)) -ne $reference.sha256) {
            throw "Closed C17-R3 evidence changed: $entry"
        }
    }
    $closedR3Lock = Read-Object (Safe-RepoPath $config.closed_c17_r3_artifacts.source_lock.path)
    if ($closedR3Lock.schema -ne 'virtualst.c17_r3_source_lock.v1' -or
        $null -eq $closedR3Lock.sha256 -or $closedR3Lock.sha256.Count -lt 118) {
        throw 'Closed C17-R3 full source lock is invalid.'
    }
    foreach ($relative in $closedR3Lock.sha256.Keys) {
        if ($closedR3Lock.sha256[$relative] -notmatch '^[0-9a-f]{64}$' -or
            (Sha256 (Safe-RepoPath $relative)) -ne $closedR3Lock.sha256[$relative]) {
            throw "Closed C17-R3 full source lock member changed: $relative"
        }
    }
    if (-not (Test-Path -LiteralPath $releasePath -PathType Leaf)) {
        throw 'Root C17 scientific release is absent.'
    }
    $releaseHash = Sha256 $releasePath
    $release = Read-Object $releasePath
    if ($release.schema -ne 'virtualst.c17_r4_root_release.v1' -or
        $release.status -ne 'RELEASED' -or $release.phase -ne $Phase -or
        $release.attempt -ne $Attempt -or $release.source_lock_sha256 -ne $lockHash) {
        throw 'Root release does not bind this exact C17 source and phase.'
    }
    $controller.Refresh()
    if ($controller.TotalProcessorTime.TotalSeconds -ge $cpuCap -or
        $globalPriorCpu + $controller.TotalProcessorTime.TotalSeconds -ge $globalCpuCap -or
        ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds -ge $wallCap -or
        $globalPriorWall + ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds -ge $globalWallCap -or
        $controller.WorkingSet64 -ge $memoryCap -or
        (Owned-OutputBytes) -ge $activeOutputCeiling) {
        throw 'C17 resource cap reached before child start.'
    }

    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $pythonPath
    foreach ($argument in @('-B', '-X', 'utf8', '-u',
                             (Join-Path $here 'run_c17.py'),
                             $Phase, '--attempt', $Attempt)) {
        $info.ArgumentList.Add($argument)
    }
    $info.WorkingDirectory = $repo
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    if ($info.Environment.ContainsKey('PYTHONEXECUTABLE') -or
        $info.Environment.ContainsKey('PYTHONHOME')) {
        throw 'PYTHONEXECUTABLE or PYTHONHOME would override the frozen venv identity.'
    }
    $info.Environment['__PYVENV_LAUNCHER__'] = $venvPythonPath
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
    if (-not $process.Start()) { throw 'C17 actual Python interpreter launch failed.' }
    $childPid = $process.Id
    $childStartedUtc = [DateTimeOffset]::UtcNow
    $outTask = $process.StandardOutput.BaseStream.CopyToAsync($outStream)
    $errTask = $process.StandardError.BaseStream.CopyToAsync($errStream)
    while (-not $process.HasExited) {
        $process.Refresh()
        $controller.Refresh()
        if (-not $grantIssued) {
            if (Test-Path -LiteralPath $identityPath -PathType Leaf) {
                $identity = Read-Object $identityPath
                if ($identity.schema -ne 'virtualst.c17_r4_interpreter_identity.v1' -or
                    $identity.pid -ne $childPid -or
                    $identity.python_version -ne $config.runtime_versions.python -or
                    (Normalize-WindowsPath $identity.sys_executable) -ne $venvPythonPath -or
                    (Normalize-WindowsPath $identity.sys_base_executable) -ne $pythonPath -or
                    (Normalize-WindowsPath $identity.sys_prefix) -ne $venvPrefix -or
                    (Normalize-WindowsPath $identity.sys_base_prefix) -ne $basePrefix -or
                    (Normalize-WindowsPath $process.MainModule.FileName) -ne $pythonPath) {
                    throw 'Actual-interpreter PID or venv/base identity does not match.'
                }
                foreach ($name in @('cvxpy', 'clarabel', 'scs', 'numpy', 'scipy', 'osqp', 'cffi')) {
                    $package = $identity.packages[$name]
                    $expectedRoot = if ($name -in $config.interpreter_handshake.venv_packages) {
                        Normalize-WindowsPath $config.interpreter_handshake.venv_site_packages
                    } else {
                        Normalize-WindowsPath $config.interpreter_handshake.base_site_packages
                    }
                    $expectedModule = Join-Path (Join-Path $expectedRoot $name) '__init__.py'
                    if ($null -eq $package -or
                        $package.version -ne $config.runtime_versions[$name] -or
                        (Normalize-WindowsPath $package.module_origin) -ne $expectedModule -or
                        (Normalize-WindowsPath $package.distribution_location) -ne $expectedRoot) {
                        throw "Pinned C17 package identity changed: $name"
                    }
                }
                $identityHash = Sha256 $identityPath
                Write-AtomicImmutableObject $grantPath ([ordered]@{
                    schema = 'virtualst.c17_r4_interpreter_grant.v1'
                    status = 'GRANTED'; pid = $childPid
                    phase = $Phase; attempt = $Attempt
                    identity_sha256 = $identityHash
                    source_lock_sha256 = $lockHash
                    root_release_sha256 = $releaseHash
                    granted_utc = [DateTimeOffset]::UtcNow.ToString('o')
                })
                $grantHash = Sha256 $grantPath
                $grantIssued = $true
            } elseif (([DateTimeOffset]::UtcNow - $childStartedUtc).TotalSeconds -ge 30.0) {
                $stopReason = 'actual-interpreter identity handshake timeout'
            }
        }
        $childCpu = $process.TotalProcessorTime.TotalSeconds
        $c17Cpu = $controller.TotalProcessorTime.TotalSeconds + $childCpu
        $c17Wall = ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
        $combined = [int64]$controller.WorkingSet64 + [int64]$process.WorkingSet64
        if ($combined -gt $peakCombined) { $peakCombined = $combined }
        if ($c17Cpu -ge $cpuCap) { $stopReason = 'C17 whole-process CPU cap' }
        if ($c17Wall -ge $wallCap) { $stopReason = 'C17 startup-inclusive external wall cap' }
        if ($globalPriorCpu + $c17Cpu -ge $globalCpuCap) {
            $stopReason = 'global whole-process CPU ceiling'
        }
        if ($globalPriorWall + $c17Wall -ge $globalWallCap) {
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
    $controllerCpuPostExit = [double]$controller.TotalProcessorTime.TotalSeconds
    $wholeCpu = $controllerCpuPostExit + $childCpu
    $externalWall = ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
    $peakCombined = [Math]::Max($peakCombined, [int64]$controller.PeakWorkingSet64)
    if ($wholeCpu -ge $cpuCap) { $stopReason = 'C17 whole-process CPU cap after exit' }
    if ($externalWall -ge $wallCap) { $stopReason = 'C17 startup-inclusive wall cap after exit' }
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
    if ($grantIssued -and (Sha256 $identityPath) -ne $identityHash) {
        $errorText = 'Interpreter identity changed after the controller grant.'
    }
    $markerPath = Join-Path $runPath 'evaluation_opened.json'
    $evaluationOpened = Test-Path -LiteralPath $markerPath -PathType Leaf
    $journalExists = Test-Path -LiteralPath $journalPath -PathType Leaf
    $fixtureResult = $null
    if (Test-Path -LiteralPath $fixturePath -PathType Leaf) {
        try { $fixtureResult = Read-Object $fixturePath }
        catch { $fixtureReadError = $_.Exception.Message }
    }
    $fixtureAccepted = $null -ne $fixtureResult -and
        $fixtureResult.schema -eq 'virtualst.c17_r4_fixture_result.v1' -and
        $fixtureResult.success -eq $true -and
        $fixtureResult.expected_tests -eq 10 -and $fixtureResult.tests_run -eq 10 -and
        $fixtureResult.failure_count -eq 0 -and $fixtureResult.error_count -eq 0 -and
        $fixtureResult.skip_count -eq 0
    if ($exitCode -eq 0 -and -not $fixtureAccepted) {
        $errorText = 'Child exited zero without exact 10/10 fixture evidence.'
    }
    if ($exitCode -eq 0 -and -not $grantIssued) {
        $errorText = 'Child exited zero without an actual-interpreter identity grant.'
    }
    if ($exitCode -eq 0 -and -not $journalExists) {
        $errorText = 'Child exited zero without a durable per-solve journal.'
    }
    if ($exitCode -eq 0 -and -not $evaluationOpened) {
        $errorText = 'Child exited zero without a durable evaluation-opened marker.'
    }
    $markerHash = if ($evaluationOpened) { Sha256 $markerPath } else { $null }
    $fixtureHash = if (Test-Path -LiteralPath $fixturePath -PathType Leaf) {
        Sha256 $fixturePath
    } else { $null }
    $journalHash = if ($journalExists) { Sha256 $journalPath } else { $null }
    $stdoutName = if (Test-Path -LiteralPath $stdoutPath -PathType Leaf) {
        [IO.Path]::GetFileName($stdoutPath)
    } else { $null }
    $stderrName = if (Test-Path -LiteralPath $stderrPath -PathType Leaf) {
        [IO.Path]::GetFileName($stderrPath)
    } else { $null }
    $stdoutHash = if ($null -ne $stdoutName) { Sha256 $stdoutPath } else { $null }
    $stderrHash = if ($null -ne $stderrName) { Sha256 $stderrPath } else { $null }
    $controller.Refresh()
    $controllerCpuFinal = [Math]::Max($controllerCpuPostExit,
        [double]$controller.TotalProcessorTime.TotalSeconds)
    $wholeCpu = $controllerCpuFinal + $childCpu
    $externalWall = ([DateTimeOffset]::UtcNow - $controllerStarted).TotalSeconds
    $peakCombined = [Math]::Max($peakCombined, [int64]$controller.PeakWorkingSet64)
    if ($wholeCpu -ge $cpuCap) { $stopReason = 'C17 whole-process CPU cap after exit' }
    if ($externalWall -ge $wallCap) { $stopReason = 'C17 startup-inclusive wall cap after exit' }
    if ($globalPriorCpu + $wholeCpu -ge $globalCpuCap) {
        $stopReason = 'global whole-process CPU ceiling after exit'
    }
    if ($globalPriorWall + $externalWall -ge $globalWallCap) {
        $stopReason = 'global external wall ceiling after exit'
    }
    if ($peakCombined -ge $memoryCap) { $stopReason = 'combined peak working-set cap after exit' }
    $receipt = [ordered]@{
        schema = 'virtualst.c17_r4_external_attempt.v1'; attempt_index = 1
        phase = $Phase; attempt = $Attempt
        invoked_utc = $invokedUtc.ToString('o')
        finished_utc = [DateTimeOffset]::UtcNow.ToString('o')
        source_lock_sha256 = $lockHash; root_release_sha256 = $releaseHash
        actual_python_executable = $pythonPath
        venv_identity_executable = $venvPythonPath
        actual_python_pid = $childPid
        interpreter_identity_sha256 = $identityHash
        interpreter_grant_sha256 = $grantHash
        interpreter_grant_issued = [bool]$grantIssued
        controller_cpu_seconds = $controllerCpuFinal
        child_cpu_seconds = $childCpu; whole_cpu_seconds = $wholeCpu
        external_wall_seconds = $externalWall
        prior_global_cpu_seconds = $globalPriorCpu
        prior_global_wall_seconds = $globalPriorWall
        prior_c17_r3_cpu_seconds_charged = 7.875
        prior_c17_r3_outer_wall_seconds_bound = 46.849
        prior_c17_r2_cpu_seconds_charged = 5.90625
        prior_c17_r2_outer_wall_seconds_bound = 28.765
        prior_c17_cpu_seconds_charged = 2.859375
        prior_c17_outer_wall_seconds_bound = 24.9
        prior_c16_r1_cpu_seconds_reserved_not_measured = 320.0
        prior_c16_r1_outer_wall_seconds = 9.5915475
        prior_c16_r2_cpu_seconds_charged = 2.625
        prior_c16_r2_outer_wall_seconds = 10.0011179
        prior_canonical_diagnostic_cpu_seconds_reserved = 1.0
        prior_canonical_diagnostic_outer_wall_seconds = 4.4773667
        prior_c16_r3_cpu_seconds_charged = 2.703125
        prior_c16_r3_outer_wall_seconds_bound = 21.846
        prior_c16_r4_cpu_seconds_charged = 10.578125
        prior_c16_r4_outer_wall_seconds_bound = 47.592
        updated_global_cpu_seconds = $globalPriorCpu + $wholeCpu
        updated_global_wall_seconds = $globalPriorWall + $externalWall
        conservative_combined_peak_working_set_upper_bytes = $peakCombined
        new_output_bytes_before_receipt = $newOutputBytes
        output_receipt_ledger_reserve_bytes = $receiptReserve
        exit_code = $exitCode; stop_reason = $stopReason; wrapper_error = $errorText
        evaluation_opened = [bool]$evaluationOpened
        evaluation_opened_marker_sha256 = $markerHash
        fixture_accepted = [bool]$fixtureAccepted
        fixture_read_error = $fixtureReadError
        fixture_result_sha256 = $fixtureHash
        solve_journal_sha256 = $journalHash
        stdout = $stdoutName
        stderr = $stderrName
        stdout_sha256 = $stdoutHash
        stderr_sha256 = $stderrHash
        numerical_thread_environment = 'OMP,OMP_THREAD_LIMIT,OPENBLAS,MKL,NUMEXPR,VECLIB,BLIS=1'
    }
    Write-ImmutableObject $receiptPath $receipt
    $ledger = [ordered]@{
        schema = 'virtualst.c17_r4_external_ledger.v1'
        cap = [ordered]@{
            c17_r4_cpu_seconds = $cpuCap; c17_r4_wall_seconds = $wallCap
            combined_peak_working_set_bytes = $memoryCap
            new_scientific_output_bytes = $outputCap
            numerical_threads = 1
            global_cpu_ceiling_seconds = $globalCpuCap
            global_wall_ceiling_seconds = $globalWallCap
        }
        prior_global_cpu_seconds = $globalPriorCpu
        prior_global_wall_seconds = $globalPriorWall
        prior_c17_r3_cpu_seconds_charged = 7.875
        prior_c17_r3_outer_wall_seconds_bound = 46.849
        prior_c17_r2_cpu_seconds_charged = 5.90625
        prior_c17_r2_outer_wall_seconds_bound = 28.765
        prior_c17_cpu_seconds_charged = 2.859375
        prior_c17_outer_wall_seconds_bound = 24.9
        prior_c16_r1_cpu_seconds_reserved_not_measured = 320.0
        prior_c16_r1_outer_wall_seconds = 9.5915475
        prior_c16_r2_cpu_seconds_charged = 2.625
        prior_c16_r2_outer_wall_seconds = 10.0011179
        prior_canonical_diagnostic_cpu_seconds_reserved = 1.0
        prior_canonical_diagnostic_outer_wall_seconds = 4.4773667
        prior_c16_r3_cpu_seconds_charged = 2.703125
        prior_c16_r3_outer_wall_seconds_bound = 21.846
        prior_c16_r4_cpu_seconds_charged = 10.578125
        prior_c16_r4_outer_wall_seconds_bound = 47.592
        attempt = $receipt
        updated_global_cpu_seconds = $globalPriorCpu + $wholeCpu
        updated_global_wall_seconds = $globalPriorWall + $externalWall
        updated_utc = [DateTimeOffset]::UtcNow.ToString('o')
    }
    Write-ImmutableObject $ledgerPath $ledger
    if ((Owned-OutputBytes) -gt $outputCap) {
        throw 'C17 final output including attempt receipt and ledger exceeds 48 MiB.'
    }
}
if ($errorText) { throw "C17 wrapper failure: $errorText" }
if ($stopReason) { throw "C17 resource stop: $stopReason" }
if ($null -eq $exitCode) { throw 'C17 child process did not complete.' }
exit $exitCode
