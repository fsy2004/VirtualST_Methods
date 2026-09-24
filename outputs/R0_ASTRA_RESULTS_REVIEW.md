# Independent R0 result review

2026-09-25. Reviewer: Astra ultra, as recorded in the root assignment. Sole repository: `C:\Users\fsy\Desktop\VirtualST_Methods`. This review reads the completed run and writes only this report and `experiments/R0_STNET/astra_results_review.json`.

## Decision and independent checks

The frozen descriptive entry gate is **not met**. The patient-mean MAE component passes; no patient qualifies across all three inversion variants, and the H&E high-minus-low effect is unavailable in every fold. This supports neither recurrent conditional-covariance failure nor evidence that such failure is absent.

The independent review verified five fold metadata hashes and 67 frozen-feature hashes, rebuilt held-out contrasts from regional means, recomputed patient/section/gene-balanced MAE and H&E distances/cutoffs, checked disjoint role assignments and residual-moment arithmetic, reconstructed all 324 shape-specific report records, independently recomputed their J values, and checked 1,206 section/shape/cap inversion audits. Maximum absolute J discrepancy was 1.39e-17. The review found no computational discrepancy in these checks. No new model was fitted.

Primary result identity: `experiments/R0_STNET/run01.json`, SHA256 `48b61dcaabd2377f723babbda14f32a683612dc51151e4243c72288b322210ee`. The review JSON retains source hashes, fold bindings, patient values, availability, pair examples and exact arithmetic checks. Full mandate and current PLAN were reread before this decision; their hashes are recorded there.

## Point predictions and simple controls

All 1,608 held-out section/gene/target contrasts have observed truth; 216 satisfy |observed contrast| > 0.5. No fold geometry is unavailable. The main patient-mean MAE is 0.219646 versus 0.259583 for the mean control, an improvement of 0.039937. Counts below describe nested observations, not independent replicates; the MAE averages patients equally, then sections and genes.

| Saved predictor/control | Patient-mean contrast MAE | Issued claims | Correct | Wrong | Missed true contrasts |
|---|---:|---:|---:|---:|---:|
| Main local + section mean | 0.219646 | 26 | 18 | 8 | 198 |
| Local only | 0.236757 | 37 | 22 | 15 | 194 |
| Main + fixed smoothing | 0.219874 | 26 | 18 | 8 | 198 |
| Local only + fixed smoothing | 0.236852 | 38 | 22 | 16 | 194 |
| Main + frozen bias correction | 0.242148 | 24 | 14 | 10 | 202 |
| Patient-balanced mean | 0.259583 | 0 | 0 | 0 | 216 |

Main claims occur in four patients and number 13, 6, 7, 0 and 0 across folds 0-4. Every one of these 26 claims lies in the high H&E-distance stratum; the low stratum contains no issued claim. Thus no within-patient high-minus-low comparison exists. A zero evaluable-fold count is not a zero H&E effect.

At the 100% support cap, patient BC23944 in fold 0 has ten feasible raw pairs, with two inversions under each regional shape; smoothing preserves two inversions. Bias-only correction leaves five feasible pairs for BC23944 but no inversion under either regional shape. Bias-only instead yields two feasible pairs and two inversions under both shapes for BC23287 in fold 2, which has no raw/smoothed feasible pair. No patient retains a shared inversion under both shapes in all three variants. At the 50% cap, all matched-pair denominators are zero.

One checked raw example is BC23944_E1, ENSG00000255823: target 2 is wrong and target 3 is correct. Their common mask is 13. J_bad/J_correct are 0.009258/0.004308 under propagated diagonal-regional shape and 0.016143/0.006553 under half-shrinkage. These two scores use identical common support. The review JSON retains this example and the distinct bias-only BC23287 examples; there is no qualifying all-variant example to present.

## What the inversion gate can identify

Across all three variants, counting pairs once rather than repeating shapes, the full-support audit has 17 one-claim and ten two-claim feasible pairs. There are no three-claim matched pairs: each gene has only one three-target subset, so it cannot supply distinct eta-bad and all-correct reports of that size.

For one- or two-claim reports with eta=1/3, one failed claim already exceeds the error fraction. Therefore J is the minimum singleton value margin_i^2/K_ii. Query off-diagonal covariance does not enter this inversion gate. Regional covariance can change marginal contrast variances, so the regional shapes can still yield different rankings. The current gate does not isolate dependence modeling from ordinary marginal/conditional variance modeling. Scalar amplification cannot resolve that identification limit, and this review proposes no expanded report family in the current batch.

## One next falsification: ordinary amplitude calibration

The main patient-average predicted contrast RMS is 0.137928 versus observed RMS 0.340244. Both ridge arms selected lambda=1 in fold 0 and lambda=10 in folds 1-4 using their registered spot-MSE criterion. Smaller predicted amplitude is an observed property, not proof that uniformly increasing predictions is correct. Local-only predictions have more claims but higher patient-mean MAE and more wrong claims; fixed smoothing does not repair the shortage.

An outcome-frozen arithmetic diagnostic on residual-role predictions gives the squared-error derivative at unit amplitude, 2 E[delta_hat^2 - delta_hat*delta], equal to -0.037255, -0.017717, -0.021389, -0.048375, -0.013751 across folds 0-4. Each is negative under equal patient/section/gene/query weighting. These fold diagnostics share some source patients and are not five independent replications. Saved tuning-role predictions were generated after the mean-fit-plus-tuning refit; their diagnostics are resubstitution and cannot be presented as fresh validation.

Choose **only one global nonnegative scalar per fold**, estimated from that fold's four residual-role patients:

`min_{c >= 0} sum w (delta - c delta_hat)^2`, with `w = 1/(P S_p 8 3)` for the complete current observations.

The closed form is `c = max(0, sum(w delta_hat delta)/sum(w delta_hat^2))`; a zero denominator is unavailable. Share c across the fold's eight genes and three contrasts. Preserve the encoder, point-model coefficients, patient roles, panel/scaling, tau=0.5, source support and cost rules. No intercept, gene-specific calibration, additional seed/penalty, threshold change or scalar grid is proposed. Do not also launch query-targeted ridge in this batch. Root must register the exact resource and missing-data rules before the five scalar fits; none was fitted in this review.

The primary comparison is the paired patient-mean contrast MAE difference against uncalibrated main predictions, retaining all existing simple controls. At unchanged tau, report correct, wrong and missed claims, patient error fractions, and geometry/report/H&E availability with denominators. If MAE does not improve, close this amplitude-only explanation after the one registered check. If MAE improves but errors increase, preserve the point-error/sensitivity tradeoff and claim no reliability gain or justification for conditioning expansion. A favorable result absorbed by ordinary amplitude calibration is a simpler baseline result, not N3 method novelty. Fixed-q curves still do not establish matched-risk utility, and the already viewed outer folds remain adaptive development evidence.
