# R0A: ordinary amplitude calibration falsification

Prospective registration after the completed R0 negative/inconclusive gate, 2026-09-25. This is adaptive development of a simple control within N3, not confirmation or a new-method claim. R0 source outputs and protocol remain immutable.

## Evidence and prediction

R0 produced 26 main claims (18 correct, 8 wrong) among 1,608 fully observed contrasts; 216 observed contrasts exceeded tau=0.5 and 198 were unclaimed. All issued claims were in the high H&E-distance group. Independent residual-role arithmetic found negative MSE derivative at multiplicative scale c=1 in all five folds. The single falsifiable explanation is global amplitude compression. Test whether ordinary residual-role scalar calibration improves held-out regional error. Do not run the alternative query-ridge proposal, a threshold/panel search, or conditional geometry in this entry.

## Frozen data and fit

Bind the completed R0 config, summary, receipt, protocol and each fold metadata SHA256. Reuse the five recorded patient roles, eight-gene panels, feature/target scaling, source IDs, supports, encoder and tau=0.5. Each scalar sees only that fold's residual-role patients, never evaluation outcomes or tuning-role predictions (the latter are post-refit resubstitution outputs).

For the main local-plus-section-mean readout, x is saved predicted standardized contrast and y the corresponding observed contrast. Fit exactly one common nonnegative scalar per fold, shared by all genes and target rectangles. For each residual patient use its complete sections only, with equal patients, then sections, then eight genes and three contrasts. If any residual patient lacks a complete section, the scalar is unavailable. If weighted sum(x*x) is zero, mark the scalar unavailable; do not invent a slope. Otherwise c=max(0,sum(w*x*y)/sum(w*x*x)). No intercept, cap, tuning, gene-specific scale, retry or second mechanism is permitted.

On outer evaluation sections apply x_new=c*x. Observed values, true directions, thresholds and availability remain unchanged. This is a contrast-level diagnostic; it does not refit the point model, reinterpret scores as calibrated risk, or replace R0's saved geometry. Retain c, numerator, denominator, patient/section weights, residual objective at c=1 and c=c_hat, and exact source bindings before reporting evaluation effects.

## Controls and outputs

Compare scaled main with the unchanged raw main, mean control, local-only, main smoothing-only and main bias-only predictions. Reconstruct bias-only contrasts as x+(b_target-b_reference) using the saved raw residual regional bias; do not refit it. No combined correction is allowed.

For each arm, preserve patient-level contrast MAE and MSE (genes within section, then sections within patient), issued/correct/wrong/missed claim counts and fractions, and all denominators. At tau=0.5 a claim requires abs(prediction)>tau; correctness requires sign(prediction)*observed>tau, including threshold ties as failure. Save section-level transformed contrasts for the five scalars, and a compact fold/patient report. Aggregate counts are descriptive; patients remain inference units.

Primary falsification endpoint is the paired arithmetic patient-mean MAE improvement of scaled main over raw main. A nonpositive improvement closes global amplitude correction as a useful point-error remedy in this cohort. A positive improvement is only ordinary calibration evidence. Separately report patient-balanced correct and wrong claims per section: increasing correct claims with no increase in wrong claims is a descriptive favorable count comparison, not matched risk or coverage. Increased errors preclude a reliability-gain statement. If another unchanged simple control has equal or lower patient-mean MAE, record that absorption. Neither outcome authorizes a new conditional-geometry campaign.

R0's equal-size inversion gate is not reused as a covariance-identification test: with only three targets and eta=1/3, comparable distinct reports have one or two claims and J depends only on marginal query variances. No larger query family is introduced here. After this one test, stop this diagnostic and decide the next N3 question from its recorded result; preserve unfavorable results and seek new confirmation for any later adapted method.

## Resource and execution limits

Use existing local Python/NumPy and saved JSON artifacts, with no raw data reads, downloads, installs, encoder/ridge fits or server. Exactly five scalar fit attempts, at most 60 process CPU seconds, 600 wall seconds, 1.5 GiB process RSS and 20 MiB new outputs. Save a running/completed/failed exclusive receipt and preserve every failure. Outputs are under experiments/R0_AMPLITUDE/ and outputs/R0_AMPLITUDE_RESULTS.md. A resource or mathematical failure stops the entry; it does not renew the budget or permit another model. Independent arithmetic and source-role verification precedes interpretation.
