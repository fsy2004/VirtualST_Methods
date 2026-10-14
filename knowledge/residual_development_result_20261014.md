# Common-base residual development result

2026-10-14, D168. Revision0.6fixed run COMPLETE,74.2052s/599.31MiBpeakRSS. Three80-update residual fits, no failed arm/retry; all20fields persisted before held-count intake. Same4fitting/4adaptive evaluation source groups,128genes/16anchors/K8/native units/masks/unweighted score as the preceding run. The inherited nonlinear base and every shared tensor stayed exact; all four old base fields reproduced with maximum absolute difference0. Details/pins: experiments/RESIDUAL_DEVELOPMENT_20261014/summary_v001.json and manifests/residual_development_20261014.json.

| Arm | Primary deviance | Count MSE | Graph-difference MSE | New residual fit s | Historical base + residual fit s |
|---|---:|---:|---:|---:|---:|
| Unchanged MLPbase | 0.737185 | **0.907218** | **0.530154** | — | 6.871 |
| Explicit residual | 0.734449 | 0.951012 | 0.535429 | 11.063 | 17.934 |
| Local Fisher-block tangent | **0.734314** | 0.946632 | 0.534900 | **10.000** | **16.871** |
| Nonlinear count/spatial residual | 0.734671 | 0.953649 | 0.535401 | 25.843 | 32.715 |
| Fitting-only constant | 0.787655 | **0.661097** | **0.480262** | — | — |

Lower is better. The bold MLPsquared errors are the best image-model values; constant remains best overall on both. Local tangent's primary gain over the supplied MLP is0.002872,about0.390%, while both squared-error summaries worsen. Every residual worsens E1 and improves F1/G2/H1 at different magnitudes; retain all per-source values. The nonlinear root does not beat either cheaper residual control on primary, and costs more. No useful unique implicit increment is established. Do not expand0.6benchmark or retune its alpha/epochs to change this result. First explicit timing includes one-time runtime/optimizer overhead; these are local sequential cached-head timings, not general throughput or full-assay costs.

The H-only operating regime explains a narrower computational fact: implicit-anchor curvature is small against mu (source-average trace per coordinate0.00933–0.01973), and the final nonlinear remainder/mu-correction norm ratio is0.000430–0.000548. This confirms weak finite-amplitude nonlinearity in this fitted configuration; it does not identify the cause of generalization or dismiss every count-response model. The local tangent also omits off-node graph/skew, so the comparison is not an isolated test of nonlinear curvature. No numerical score-order certificate was computed. Exact prespecified diagnostic summaries are in the aggregate record.

## Constructive next algorithm

Change what is learned, rather than adding more solver validation. Current residual coordinates inherit a log-count-variance prior and see the8dimensional nonlinear image code. A task-aligned alternative learns low-rank image-predictable native-score residuals about the unchanged image base. For t=phi^T U v_g, use the fixed local objective

`sum w*m*[0.5*exp(eta0)*t^2-(Y-exp(eta0))*t]+ridge*(||U||²+||V||²)/2`.

Its curvature/score statistics are fitted only on declared training cases; alternate one P*Knormal solve for U and per-geneKnormal solves for V. Use per-gene sufficient statistics and Kronecker assembly, avoiding enormous per-cell Hessian tensors or division by tiny mean counts. This is a native-count Newton/reduced-rank improvement of an established route. It is a candidate gain, not a new theorem or a measured result. Preserve eta0's original decoder separately from residualV; replacing the shared baseQ would break exact base preservation.

The numerical prior component and constructed checks are the next source-only output, not a complete integrated0.7estimator or another real run. Its scope: protocols/SCORE_RESIDUAL_PRIOR_20261014.md. Primary Newton/mirror/PRRR reading: knowledge/residual_theory_transfer_20261014.md. M2ORT selected original Methods and fixed official-code reading adds a separate image-complement idea: knowledge/residual_vst_increment_20261014.md. Do not silently combine feature-complement, residual-coordinate and count-gain changes in a single result. Final scientific mainline remains user-reserved; useful improvements to existing methods remain eligible.
