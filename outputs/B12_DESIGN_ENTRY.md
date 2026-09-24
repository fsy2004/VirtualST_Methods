# B12 design entry: learn geometry for useful calibrated reports

2026-09-24. Proposal only; no implementation, experiment, new source search, acquisition, or scientific approval is reported. Inputs: the full research mandate, current PLAN/STATE, D034–D035, and B11 design/results.

## Purpose and diagnosis

N3 should let histology predictions support reliable regional molecular comparisons and heterogeneity research at a declared patient-risk and measurement budget. B09–B11 have established computational components but no convincing gain over the strongest matched direct computation. B11's certificate construction outweighed its pruning benefit. This evidence supports ending that solver mechanism; it does not establish that real patients exhibit a particular residual structure.

**One next hypothesis:** learning the *shape* of a common-field error geometry for the calibrated report-selection task can retain more useful regional conclusions than fitting geometry for average residual reconstruction. Keep the strong point predictor and use the best verified direct solver. This deliberately changes the geometry axis; it makes no same-geometry speed claim. It returns to B08's operation-geometry hypothesis rather than adding another search bound.

## Actual method change

Write the perturbation cost as `c_M(e)=e' M e`, with positive-definite M on the existing declared field coordinates. Retain the complete common field, cross-query residual dependence, query operators, directions and strict weighted error threshold. Define `J_M(S)` and `T_M=max_bad S J_M(S)` exactly as before, replacing only the cost. Calibration still searches attacks within the whole report, not only observed errors.

Fit M by separating each patient's worst bad-report score T from scores J of useful, actually correct reports: minimize their utility-weighted hinge `[kappa+h(T)-h(J)]_+`, with `h(z)=z/(s+z)` and `h(infinity)=1`. Fix kappa before comparison and s from the original geometry's positive training scores. This structured contrastive objective differs from selecting geometry by inner empirical calibrated utility. Preserve patient-separated fitting/selection roles, then freeze M and independently calibrate q. Utility and support-union measurement cost are prespecified; repeated programs do not create extra tissue area. Learned nuisance steps remain inside fitting roles.

The mechanism is a task-specific separation loss on complete attack scores, rather than residual reconstruction. Within-patient separation may still worsen the across-patient calibration threshold: that is a substantive falsifier. Decision-focused metric learning, robust optimization and split calibration are inherited tools. Existing iCRC, functional predict-then-optimize and coherent-CP evidence in `literature/innovation_n3_b08.md` prevents calling their combination new theory.

## Mathematical obligations

Normalize overall metric scale: multiplying M and q by the same positive constant changes no release. Bound eigenvalues away from zero and cap condition number; do not create improvement by dropping unmodeled residual directions. In implementation, supply the same original-coordinate primal/dual checks to every metric arm.

For a metric and report-generation rule frozen before independent calibration, establish the usual implication: `T_M(test)<=q` ensures every released report has error proportion at most eta. This is the existing order-statistic argument, conditional on training, with exchangeable independent patients; it is not full-field containment or conditional patient coverage. Selection of M using final calibration labels invalidates this route. An insufficient patient count remains insufficient. A geometry-dependent q is mandatory: holding the old q fixed would manufacture a gain.

## One finite decisive entry test

First register six small rational mechanisms: correlated shared reference, cancellation in regional contrasts, independent errors, rotated correlation, rare localized error, and train-to-evaluation covariance shift. Retain all eight B11 systems as safety/negative controls. Cap each new system at eight queries and sixteen reports. Freeze twenty artificial fields in each of four roles: fitting, selection, final calibration and evaluation; freeze seeds, margins, utilities and costs before outcomes. Reuse exact J tables when only observed masks vary. Artificial fields are not patients or real calibration evidence. The covariance-shift case is an explicitly nonexchangeable stress test: the split-calibration guarantee is inapplicable there and must not be presented as proven shift protection.

Use one common full-rank metric family with at most two shape parameters and nine registered candidates, anchored to the original covariance geometry. Give every geometry-learning arm those same candidates and fitting information. This tiny exhaustive grid avoids attributing an optimizer advantage to search luck.

Compare:

- Original/shrinkage covariance geometry plus direct exact J/T and CRC.
- Reconstruction-selected geometry in the identical metric family, with independent calibration.
- Proposed report-utility selection with direct exact J/T and independent calibration.
- Generic decision-focused direct CRC selecting from that same family by inner calibrated utility, with equal budget and fitting opportunity.

The last comparator tests whether the contrastive objective adds anything beyond direct empirical utility optimization. Check equivalence and relevant existing structured metric-learning objectives before coding; generic absorption defeats a distinct-method claim. A gain over covariance alone cannot override that finding. Do not omit this control to preserve novelty.

All arms share predictor outputs, query bank, eta, alpha=0.05, reference information, two frozen physical-cost caps, calibration size, cache/witness reuse and stopping rights. No target RNA is available at deployment; measurement cost describes the same proposed follow-up supports for every arm. Count geometry selection, calibration and verification costs. Proposed ceiling: nine metric candidates, one fixed panel, 120 CPU seconds and 250 MiB working output; no timing-tuning campaign or extra candidate after results. Register exact finite draws and caps before execution.

Stop immediately for invalid bounds, leakage, scale-only gain or generic equivalence. Continue only if a non-equivalent mechanism survives the identity gate and improves held-out correct utility at matched risk/cost across the registered correlated regimes without hiding failures. This entry test can reject the idea; it cannot establish patient efficacy or novelty. A negative result closes this geometry hypothesis and returns N3 to its underlying defect, not another local solver loop.

## Parallel real-data bridge

Continue the already authorized source/patient/block, physical-support and predictor-lineage audit. R0 should measure whether useful regional reports actually fail after a strong predictor and direct CRC, and whether reconstruction geometry is responsible. Keep mean-fit, geometry-fit, calibration and evaluation patients separate. If independent calibration is inadequate, report a descriptive defect study without coverage claims. A computational proposal neither waits for this audit nor licenses fitting, acquisition or server execution.
