# Count-development saved-artifact diagnostic

2026-10-14. **Exploratory post-hoc**, after fixed run01 completed. Existing saved predictions/models/prior/traces only. No raw RNA reload, new features, fit, re-solve or alternate outcome endpoint. Exact input SHA-256 values and every section/pair are in [the JSON record](count_development_diagnostic_20261014.json).

## Fixed result retained

| Arm | Recorded primary deviance | Fit s | Predict s | Parameters |
|---|---:|---:|---:|---:|
| direct | 0.839535 | 10.449 | 0.643 | 25800 |
| direct_mlp | 0.737185 | 6.871 | 0.713 | 25872 |
| monotone | 0.840941 | 27.186 | 0.950 | 26009 |
| state | 0.840179 | 32.273 | 0.948 | 25865 |
| constant | 0.787655 | 0.000 | 0.000 | 0 |

All4 learned arms completed80updates. The original ranking is retained.

## Numerical versus fitted-field differences

| Arm | Max evaluation root residual | Max logmean numerical bound | Train forward/adjoint Krylov matvecs | Eval Newton/Krylov matvecs |
|---|---:|---:|---:|---:|
| monotone | 9.47e-06 | 2.66e-05 | 6778/3520 | 8/88 |
| state | 2.28e-05 | 6.38e-05 | 9194/3520 | 9/97 |

Tied/direct mean-field differences are 315–5.72e+06 times their combined saved evaluation solver L2 bounds. Every saved evaluation solver converged. Solver tolerance cannot explain the observed field separation or make the weak tied correction large. This does not certify the tiny state/direct deviance ordering: no outcome-specific score-error bound was computed. Full training-gradient numerical attribution also remains unavailable; no counterfactual was run.

## Fitted-map proximity

| Section | Tied/direct relative mean L2 difference | Spatial-centered Pearson | Tied/monotone relative mean L2 difference | Tied/MLP relative mean L2 difference |
|---|---:|---:|---:|---:|
| E1 | 0.02408 | 0.998608 | 0.008652 | 0.3476 |
| F1 | 0.02051 | 0.999147 | 0.008445 | 0.3675 |
| G2 | 0.0206 | 0.999101 | 0.008637 | 0.4042 |
| H1 | 0.01803 | 0.999550 | 0.006577 | 0.3447 |

Initial anchor-curvature eigenvalues range 9.34406e-05–0.0725584, against mu=1; condition(I+C*)=1.07246. Both implicit drives already match the explicit zero-edge initial tangent. At saved final tied states, count-moment/mu-state norm ratio is 0.01659–0.03209; nonlinear remainder/mu-state ratio is 0.003566–0.01002. These quantify local effective correction strength, not global image-map linearity.

MLP within-gene spatial squared norm is 0.3305–0.6907 times direct. Its final training mean score is 0.291893 versus direct 0.286397, while recorded development deviance is lower. This motivates an image-head/regularization hypothesis; saved artifacts cannot distinguish shrinkage,capacity,optimization,prior or source-shift causes.

Tied fitting costs 3.09x direct and 4.7x MLP in this local sequential run. Parameter differences are +65 and -7. Encoder extraction and prior construction are excluded.

The next construction question is whether a stronger useful count correction or better image drive/regularization changes generalization. This report neither selects/runs that change nor identifies a causal mechanism.

Resources: completed computation1.194s wall, peak RSS43.19MiB. CPU time is unavailable: Python and Windows counters returned zero, which is not reported as zero usage. Three bounded main diagnostic commands consumed6.393s total observed wall with single-thread NumPy requested; two earlier script-only failures changed no scientific result. Twenty saved prediction files+4models+1prior; no Torch or fit. Requested ceiling30sCPU/1GiB; CPU compliance is conservatively inferred from the short single-thread invocation, not directly measured.
