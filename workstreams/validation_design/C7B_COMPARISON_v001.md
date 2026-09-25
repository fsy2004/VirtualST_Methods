# C7B fixed artificial native-query comparison

Status: **completed** (nine prespecified process/seed blocks). The full per-patient-role hashes, calibrated thresholds, fitted scales, each arm's per-seed metrics, paired differences, score tables, compiled matrices and numerical errors are in `experiments/C7_NATIVE_QUERY/results.json`. The immutable scientific choices are in `config.json`; `execution.json` records attempts and the source repair.

## Design and interpretation

The experiment asks whether native-null appearance variance propagated through a shared deformation improves useful native-query reporting at patient-level alpha 0.05 and physical support union cost at most two. All arms used the same 48 fit, 48 tune, 99 calibration and 256 evaluation artificial patients per process/seed. The true mean, context-dependent mixture probabilities, noise and geometry were given to every arm; only one or two appearance scales were fitted on a fixed grid. This tests a covariance restriction under unusually favorable nuisance knowledge. It does **not** test the full ten-parameter learner, an H&E encoder, unknown-nuisance robustness, real tissue, STFlow, GPSA or other modern models.

Seven fixed reports used the same native vectors, scores, 95th of 99 max-bad calibration rank, strict release and subset selector for every arm. Q6 used component-wise conditional-normal quadrature; the maximum reported quadrature error estimate was 8.01e-09, below 1e-6. Q7 is null to the program-loaded appearance term, while component mean variation can remain.

## Descriptive process means across three fixed seeds

| Process | Arm | Utility | FWER | Union cost | Brier | True-probability MAE |
|---|---|---:|---:|---:|---:|---:|
| SUPPORTIVE | TIED | 1.717 | 0.031 | 1.749 | 0.070 | 0.023 |
| SUPPORTIVE | FIXED-LIFT | 1.102 | 0.060 | 1.161 | 0.075 | 0.059 |
| SUPPORTIVE | UNTIED-NATIVE | 1.711 | 0.036 | 1.747 | 0.069 | 0.021 |
| SUPPORTIVE | ORDINARY-APPEARANCE | 1.035 | 0.029 | 1.240 | 0.071 | 0.037 |
| SUPPORTIVE | NATIVE-ISOTROPIC | 1.046 | 0.030 | 1.331 | 0.071 | 0.037 |
| SUPPORTIVE | MOMENT-GAUSSIAN | 1.635 | 0.030 | 1.665 | 0.070 | 0.017 |
| SUPPORTIVE | IDENTITY | 1.717 | 0.031 | 1.749 | 0.070 | 0.023 |
| NULL | TIED | 3.943 | 0.047 | 2.000 | 0.013 | 0.000 |
| NULL | FIXED-LIFT | 3.943 | 0.047 | 2.000 | 0.013 | 0.000 |
| NULL | UNTIED-NATIVE | 3.943 | 0.047 | 2.000 | 0.013 | 0.001 |
| NULL | ORDINARY-APPEARANCE | 3.943 | 0.047 | 2.000 | 0.013 | 0.002 |
| NULL | NATIVE-ISOTROPIC | 3.943 | 0.047 | 2.000 | 0.013 | 0.002 |
| NULL | MOMENT-GAUSSIAN | 3.943 | 0.047 | 2.000 | 0.013 | 0.001 |
| NULL | IDENTITY | 3.943 | 0.047 | 2.000 | 0.013 | 0.000 |
| HOSTILE-TYING | TIED | 1.888 | 0.027 | 1.917 | 0.070 | 0.034 |
| HOSTILE-TYING | FIXED-LIFT | 0.365 | 0.027 | 0.392 | 0.076 | 0.059 |
| HOSTILE-TYING | UNTIED-NATIVE | 2.484 | 0.049 | 1.844 | 0.068 | 0.007 |
| HOSTILE-TYING | ORDINARY-APPEARANCE | 1.178 | 0.051 | 1.368 | 0.073 | 0.045 |
| HOSTILE-TYING | NATIVE-ISOTROPIC | 0.717 | 0.009 | 0.930 | 0.073 | 0.044 |
| HOSTILE-TYING | MOMENT-GAUSSIAN | 1.888 | 0.027 | 1.917 | 0.070 | 0.035 |
| HOSTILE-TYING | IDENTITY | 1.888 | 0.027 | 1.917 | 0.070 | 0.034 |

These are summaries of three independent artificial seed blocks, not a confidence interval or a pass/fail test. Utility is the mean number of adequate selected reports; FWER is the fraction of evaluation patients with any selected inadequate report. Each seed's paired utility comparison is below.

## Per-seed primary comparison

| Process | Seed | TIED utility | FIXED utility | UNTIED utility | TIED−UNTIED | TIED FWER | UNTIED FWER | TIED cost | UNTIED cost | UNTIED fit (γ−, γ+, λ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SUPPORTIVE | 1729 | 1.957 | 1.168 | 1.957 | 0.000 | 0.043 | 0.043 | 2.000 | 2.000 | (0.6, 0.6, 'exact_tie') |
| SUPPORTIVE | 1730 | 1.719 | 0.949 | 1.469 | 0.250 | 0.039 | 0.027 | 1.758 | 1.496 | (0.7, 1.0, 0) |
| SUPPORTIVE | 1731 | 1.477 | 1.188 | 1.707 | -0.230 | 0.012 | 0.039 | 1.488 | 1.746 | (0.8, 1.1, 0) |
| NULL | 1729 | 3.949 | 3.949 | 3.949 | 0.000 | 0.043 | 0.043 | 2.000 | 2.000 | (0.0, 0.0, 'exact_tie') |
| NULL | 1730 | 3.969 | 3.969 | 3.969 | 0.000 | 0.027 | 0.027 | 2.000 | 2.000 | (0.2, 0.0, 0) |
| NULL | 1731 | 3.910 | 3.910 | 3.910 | 0.000 | 0.070 | 0.070 | 2.000 | 2.000 | (0.1, 0.1, 'exact_tie') |
| HOSTILE-TYING | 1729 | 1.965 | 0.398 | 2.688 | -0.723 | 0.035 | 0.059 | 2.000 | 2.000 | (0.1, 1.3, 0) |
| HOSTILE-TYING | 1730 | 1.723 | 0.426 | 1.785 | -0.062 | 0.023 | 0.027 | 1.750 | 1.531 | (0.0, 1.1, 0) |
| HOSTILE-TYING | 1731 | 1.977 | 0.270 | 2.980 | -1.004 | 0.023 | 0.062 | 2.000 | 2.000 | (0.0, 1.3, 0) |

In SUPPORTIVE, TIED exceeds FIXED-LIFT in all seeds, while UNTIED-NATIVE selects exact tying in one seed and slightly different scales in two; mean utilities 1.717 versus 1.711 do not show a stable exclusive hard-tying advantage. In HOSTILE-TYING, UNTIED-NATIVE has higher utility in all three seeds (means 2.484 versus 1.888). NULL gives identical utility for all arms; TIED selects γ=0.1 in one seed. MOMENT-GAUSSIAN often reaches the same selected-report utility, despite a different probability law. Improvements over FIXED-LIFT alone are insufficient for the claimed methodological effect.

## Execution and checks

- Exact overlap geometry, coverage, H L0=I, H N=0 and physical/Euclidean basis norms passed before generation. Matrix values and per-matrix SHA-256 hashes are in results.json.
- IDENTITY log-likelihood differed from TIED by at most 6.22e-15 and query probabilities by at most 2.22e-16. Across all nine blocks their context-level release masks and operational utility, FWER, selected count, wrong count, abstention and cost were identical. Tiny probability-error summaries and one threshold differ only at floating precision.
- The pre-outcome deterministic Q7 vector preflight initially failed on tuple division; the repaired, hash-bound config records it. The first scientific attempt failed while reading Windows peak working set after computing its first block; no block receipt was committed. Its exact prior source is compressed into execution.json and verifies against the config source hash. The 64-bit ctypes signature repair preserved the scientific configuration. The affected block and remaining eight then completed. Ten scientific block attempts and two recorded failures including preflight are retained.
- Measured inner repaired-run process CPU 0.547 s; conservatively charged CPU surrogate across all observed commands 10.697 s (limit 360 s). All-attempt observed command wall 10.697 s (limit 900 s). Repaired-run measured peak working set 78.1 MiB (limit 512 MiB); the first attempt's peak was unmeasured. One BLAS/OpenMP thread.

## Evidence boundary

This is computational evidence from a small artificial native-law fixture. It supports implementation feasibility and a specific gain over fixed lift in the supportive process. It does not establish a gain beyond the strong same-information native control, real patient utility, calibrated real-world error control, biological interpretation or an advantage over published methods. The stronger control's hostile-case benefit and the NULL outcome remain part of the result. Original real-patient S5 and independent confirmation remain open.

## Provenance

- Resolved config SHA-256: `35af166e90365f450005f157e34add027b9e49e29ae3d335ea853ad0bd060aad`
- Repaired source SHA-256: `5e1ae7e87cea8e98f9ac91b40bdadc7be604d80c7f5998ba9c6939a968f1c4ac` (pre-outcome source `cc9c1c158196aa99592f163fcac33b489ae6be4e2acca44490c730ad77d0eb96`; exact bytes recoverable and verified in execution.json)
- Results SHA-256: `70a6f3ef3ea4e988ee38c139c2a38942a0c491e19925fb6250417f384d377843`
- Execution SHA-256: `fe0dde5109dcabd39c9f9b79f2691d6e82d9ca807c9f552585046601c3533b8a`
- Runtime: Python 3.12.5, NumPy 2.4.6, SciPy 1.16.3, Windows 11; one numerical thread.

Resource accounting uses total observed command wall as a conservative CPU charge because the first failure and Python startup were not timed with process CPU. The measured peak applies to the repaired run only.

The frozen config binds the pre-outcome source. The repaired source is authorized and hash-bound by execution.json, which also retains the exact prior source bytes and failure.
