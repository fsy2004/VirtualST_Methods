# Precision development outcome and changed construction

2026-10-16 / D174. One adaptive development run, exact source/config/result identities
in manifests/precision_development_20261016.json. No failed arm or retry.

| Arm | Native deviance | Count MSE | Graph-difference MSE |
|---|---:|---:|---:|
| native_mean | 0.719317789 | 0.899036698 | 0.516979033 |
| diagonal_covariance | 0.810740342 | 1.031894035 | 0.518255629 |
| full_covariance | 0.757550356 | 1.084798568 | 0.535816177 |
| molecular_raw | 0.717388675 | 0.883179442 | 0.516135293 |
| constant | 0.787603827 | 0.661096521 | 0.480261521 |

Full improves diagonal primary6.561% with four favorable sources, but loses
native5.315% and raw5.598% with all four sources adverse. Full squared-error
means are worse. Removing the raw joint student term alone does not improve
native primary here. Constant remains best both squared-error averages.
Thus the prespecified useful covariance condition fails; retain the off-diagonal
versus-diagonal signal in its actual bounded meaning. Do not tune floor/ridge,
epochs or expand this weak learner's benchmark. The result does not identify why
the finite projection failed or refute the conditional proper-risk identity.

All20prediction fields preceded held counts, full/diag used identical geometry,
all mean artifacts reloaded exactly and old raw predictions matched bitwise.
Teachers4x40shared once plus3x80students:7fits400updates. Cached-head result
snapshot102.1110145s,662401024bytesRSS; total encoder/assay cost excluded.
Cumulative4realinvocations21fits1280AdamWupdates+16FW, same8adaptivecases.

Next substantive construction changes the conditional mean: H-only gene totals
times per-gene recursively conserved spatial probabilities, using shared signed
program split contrasts. Tree/flat matched-total-architecture controls and exact
masked native score precede a new finite freeze. Full support is computed once
before any gene/region query. Earlier mass-shape and known multiscale Poisson
algebra are foundations; no source-shift/novelty/causal utility claim follows.
