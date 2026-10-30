# D404 controlled finite inverse learning

Synthetic learnability diagnostic only. No real validation or production release.

Status: COMPLETED_SYNTHETIC_LEARNING_DIAGNOSTIC; elapsed 52.74s.

Endpoint: **MEAN_ESTIMATION_ERROR** to the known conditional native mean; no raw observed-count MSE or irreducible noise floor is reported.

Equicorrelated K and fixed n=4 imply exchangeable posterior marginal variance, so constant-by-site gene variance does not remove positional information. Local/global rank-one functional mean form is matched; numeric boxes induce different attainable coefficient/variance sets, so equality of entire bounded families is not claimed.

| law | learner | initial fresh mean error | terminal fresh mean error | fit objective initial -> terminal |
|---|---|---:|---:|---|
| signal_private | inverse | 2.66069 | 0.332855 | -4.04348 -> -2.40636 |
| signal_private | conditional_factor | 2.30191 | 0.474152 | -3.29228 -> -2.06279 |
| signal_private | constant | 2.68611 | 2.14239 | -3.56134 -> -2.70158 |
| no_H_signal | inverse | 0.89412 | 0.205637 | -3.2729 -> -2.45085 |
| no_H_signal | conditional_factor | 0.623229 | 0.673961 | -2.78957 -> -2.35308 |
| no_H_signal | constant | 0.913324 | 0.120499 | -2.96382 -> -2.45167 |
| stain_transport_flip | inverse | 1.9014 | 5.28487 | -6.30317 -> -3.39852 |
| stain_transport_flip | conditional_factor | 1.62499 | 5.65891 | -3.52006 -> -2.08886 |
| stain_transport_flip | constant | 1.92287 | 1.77054 | -3.78514 -> -2.74685 |

Manifest was written before generation and learning. Eight fitting and24 independent fresh constructed cases per law; fixed120 steps, no hypergrid/restart. JSON preserves all case errors and every-step objective terms/gradients.

Only eight constructed fitting cases per named law; no donor/sample generalization or real efficacy inference.
Oracle conditional means are assessment only and never objective/initialization/checkpoint inputs.
q is an approximate training posterior; analytic moments do not produce exact count marginal likelihood.
Fresh-H mean error is excess native-count MSE under the declared synthetic law, not a real20% endpoint.
The conditional factor is a strong direct-mean comparator with the same local/global same-feature information; equal steps do not prove each finite fit is adequate.
No tuning or repair based on outcomes; all initial/terminal losses, every-step gradients and failures retained.

## Actual observations

Under the shared-signal/private-image law, masked-count fitting changes deployed H-only means and lowers fresh conditional-mean error: inverse 2.660693 -> .332855; conditional factor 2.301915 -> .474152; constant 2.686114 -> 2.142387. This single fixed-seed constructed result supports learnability only.

Under no-H-signal truth, inverse fresh error .205637 exceeds constant .120499. Conditional factor fresh error worsens from .623229 to .673961 while fitting objective improves. Finite supervision does not automatically learn the unconditional boundary with eight cases.

Under deliberately misspecified high-variance stain transport flip, inverse fresh error worsens 1.901400 -> 5.284867, conditional factor 1.624992 -> 5.658908, whereas constant ends 1.770537. Better fitting loss does not certify transportability.

Final inverse gradient norms are .007882, .006077 and .244412 across the three laws. The stain fit has substantial residual gradient and its finite result is not a stationary solution. Fixed-budget conditional-factor residual gradients likewise preclude optimized-family superiority claims.

All nine learners completed the fixed120 updates without nonfinite failure. No changed seed, rank, sampling, objective, hyperparameter or post-outcome refit was used.

No refit or outcome-driven repair was performed. Gradient order is explicit in JSON.
