# First fixed native-count development result

2026-10-14, D166. **Revision0.4 has no useful increment in this comparison. Revision0.5 is a repaired, unfitted prototype.** Exact aggregate values, per-source outcomes, parameters and timings: experiments/COUNT_DEVELOPMENT_20261014/summary_v001.json. Exact source/run identity: manifests/count_development_20261014.json. Frozen prospective contract: protocols/COUNT_DEVELOPMENT_20261014_v001.md.

| Arm | Native Poisson deviance, primary | Count MSE | Graph-difference MSE | Fit seconds |
|---|---:|---:|---:|---:|
| Compact direct | 0.839535 | 1.270052 | 0.682388 | 10.449 |
| Nonlinear explicit neighborhood MLP | **0.737185** | 0.907218 | 0.530154 | **6.871** |
| Untied centered softplus | 0.840941 | 1.273267 | 0.669354 | 27.186 |
| Count-tied state0.4 | 0.840179 | 1.269699 | 0.669274 | 32.273 |
| Fitting-only constant | 0.787655 | **0.661097** | **0.480262** | — |

Lower is better. These are equally averaged source-group summaries of E1/F1/G2/H1, after fitting A1/B1/C1/D1. All4learned arms completed the same fixed80updates; no failure, tuning menu, extra seed or checkpoint selection. The count-tied primary is about14.0% worse than MLP and its fit took4.70times as long in this local sequential CPU run. Direct timing includes initial runtime/optimizer overhead. The constant wins both squared-error outcomes: MLP is the stronger primary-endpoint image comparator, not a winner on every outcome.

The invocation took104.9137s, peak603.42MiB RSS. It opened8existing cached H&E archives and8requested128-gene native-count matrices. All20ordered fields and4model states were persisted before held-count intake; the pre-evaluation barrier, exact hashes, loss/solver traces, prediction arrays and no-pickle models remain under ignored work/count_development_20261014/run01. Head timing excludes original encoder extraction/training and the complete assay pipeline. No server/install/download or new molecular measurement.

The target remains the author's retained HER2ST captured-count catalogue/support, with missing fitting joins masked and published zeros retained. The128genes/16anchors/K8 and fitting-only prior/geometry were frozen before numeric intake. Familiar source groups remain adaptive development; four evaluation groups do not establish new confirmation or population inference. See knowledge/native_count_contract_20261014.md for assay, source-alias, filtering, crop-scale and pretraining-overlap limits. The literal producer uses grid truncation; all6974recorded coordinate tokens are integral, so the older half-even description caused no ID difference in these8cases.

## Constructive consequence

Do not enlarge the0.4benchmark or try to rescue it with unrecorded tuning. Saved-only diagnosis finds tied/direct fields differ by1.8–2.4%, with spatial-centered correlation0.9986–0.9996. Initial count curvature is weak against mu1; the final nonlinear moment remainder is0.36–1.00%of the mu-state norm. Saved evaluation numerical bounds are much smaller than fitted-field differences. This makes evaluation tolerance alone an unlikely explanation for field proximity; it does not certify the tiny state/direct score ordering or identify the causal training mechanism. Exact formulas, hashes and CPU-counter limitation: knowledge/count_development_diagnostic_20261014.md/.json.

The next construction preserves a nonlinear image base a(H), then solves a compact count/spatial residual delta around its decoded means. Spatial/skew terms act on delta; output reads a+delta. A zero residual map gives the exact base prediction and its initial base-gradient path. Source/tests exist in family='residual_state'; equations and gradient dependencies are in knowledge/count_residual_repair_20261014.md and tissue_state_model_20261014.md Section4.3. This is a parameterization/learning repair within an existing operator route, consistent with the user's useful-improvement criterion. It has no measured real advantage yet.

52distinct constructed checks passed before the final compact-query refinement; the3affected residual checks passed again afterward. These check numerical/gradient/query behavior, not predictive efficacy. The next finite development design should use one identical nonlinear base for explicit residual, local Fisher-block tangent and nonlinear-root residual controls, with matched residual training opportunity and total cost. Explicit/tangent controls and a0.5real comparison remain pending. No second real run was made here. Continue exact missing Methods/theory reading alongside that construction; coverage remains open.
