# Autonomous data acquisition and count field test results

2026-10-01 Asia/Shanghai. Necessary public data are acquired, and two prospective runs are complete. The new conservative count field failed its frozen artificial comparison against strong controls. Separately, one patient's two Visium spatial reports passed their fixed working count-noise measurement screen. Prediction superiority remains unestablished; measured signal does not change the failed method result.

## Actual data and measurement

The complete original S1 lists302 Xenium targets and lacks both fixed CD3D/TRAC symbols and stable Ensembl IDs. That declared panel route is stopped without substituting genes. The original public No2A FFPE Visium archive is1,323,209,847B; its actual targeted-probe file includes both markers. The529MB Xenium H&E belongs to another cut and is kept separate from the paired No2A H&E. Input hashes, range failures, annotation-parser corrections and source rights are preserved in the [acquisition record](C:/Users/fsy/Desktop/VirtualST_Methods/literature/innovation_20261001/ncche_acquisition_report_v001.md).

The paired No2A geometry/image audit retains all2,575 source in_tissue sites and explicitly joins their barcodes. Counts use the combined fixed-marker count divided by all17,943 filtered gene-feature counts, scaled by5,000. This is an assay-specific targeted-probe denominator. The two operators were fixed from geometry before counts, without invasive/connective pathology labels.

| Technical report | Observed value | Fixed working 2SD margin |
|---|---:|---:|
| Right minus left native mean | 0.1688071398 | 0.01859206449 |
| Centered image x gradient score | 0.08862901525 | 0.009456982442 |

Both strictly exceed their margins; corrected ZERO energy is0.01812108898. One invocation fitted zero models and opened no other patient. Conditional independent-binomial sampling noise is a working model: probe/capture bias, spatial dependence and biological variability remain unestimated. Two reports from this one source patient do not establish patient independence, prediction efficacy or calibrated risk. The depth4 geometry projection preserves the first contrast algebraically because its operator is constant within each leaf. Its apparent retention is not a learned improvement; the gradient's corrected projection bias is negative and remains untruncated. See the [frozen measurement summary](C:/Users/fsy/Desktop/VirtualST_Methods/experiments/M1_VISIUM_NO2A_MEASUREMENT_V1/run01/summary.json) and [independent review](C:/Users/fsy/Desktop/VirtualST_Methods/coordination/hub/M1_NO2A_MEASUREMENT_RESULT_REVIEW_v001.md).

## Artificial method comparison

One card completed84 fits: seven arms, four configurations each and three independent-formula teacher regimes, with12fit/6tune/24test artificial patients per regime. All arms receive the same lawful features/count observations; every scaler is fitted only on fitting patients. There is no tuning refit. The504 patient-family rows contain1,512 report slots, including72 unavailable direct-head variance slots. Primary MSE averages the two latent-mean-fraction linear reports; its units differ from the scaled real measurement above.

| Family | Piecewise morphology | Native logit null | High frequency adverse |
|---|---:|---:|---:|
| conservative | 1.5382312e-05 | 0.00012652427 | 0.00010275227 |
| conservative_native | 1.7322287e-05 | 0.00013798989 | 0.00010179369 |
| tree_logit | 1.3542454e-05 | 0.00012498451 | 0.00010046548 |
| gaussian_tree | 2.1774802e-05 | 0.00024063597 | 0.00010731972 |
| flexible_context | 7.0617172e-06 | 1.6425884e-05 | 8.9126349e-05 |
| morphology | 4.0927408e-05 | 3.6813749e-05 | 9.4487684e-05 |
| direct_reports | 5.3513135e-05 | 6.0728167e-05 | 0.000302258 |

Supportive candidate MSE1.538231e-5 exceeds tree-logit1.354245e-5 and flexible-context7.061717e-6. It is about2.18 times the latter's error. This fails the predeclared requirement to beat all five distinct controls; native-only candidate is a descriptive ablation outside that gate. Stop scaling this fixed estimator. Conservation, binomial fitting and a common field do not supply a superiority claim by themselves. Different selected penalties, capacities and loss scales prevent causal attribution to one component. These are transparent project controls, not published-model reproductions or an impossibility result for all field learners.

The [frozen comparison summary](C:/Users/fsy/Desktop/VirtualST_Methods/experiments/M1_COUNT_FIELD_KNOWNLAW_V1/run01/summary.json) retains all endpoint/regime vectors. An [independent saved-model review](C:/Users/fsy/Desktop/VirtualST_Methods/coordination/hub/M1_COUNT_FIELD_RESULT_REVIEW_v001.md) reconstructed21 selected models,432 native fields and72 direct predictions, with exact saved prediction/report arithmetic in its runtime. Unselected model parameters were not retained, so all84 optimizations were not independently rerun.

## Verification and next construction

Root checked7 comparison locks and15 measurement locks, both final budgets and all saved arithmetic; earlier three frozen negative-summary hashes are unchanged. Comparison startup wall139.359s/CPU25.796875s/sampledRSS485,150,720B and measurement startup2.406s/CPU0.203125s/sampledRSS399,020,032B passed their respective caps. Sampled RSS does not prove a continuous peak. The targeted input cache is2,290,619,865B across the acquisition/image/geometry directories; preserved failed transfers and extracted files caused a documented expansion from the initial2GiB subset limit to2.5GiB. Original complete essential files total1,966,737,750B; network totals also include failed/unretained responses and overlaps. Existing dependencies sufficed, with no installation or server job.

Six candidate, five control, six measurement-algebra and one constructed reader check passed. These validate computation; artificial tests and one patient's measurement entry leave originalN3/realS5, calibrated claims and confirmation unmet. Per-site RNA, synthetic inputs/model arrays, source images and paper binaries remain ignored/local. No negative input/result was removed.

Two [new mechanism proposals](C:/Users/fsy/Desktop/VirtualST_Methods/workstreams/method_innovation/M1_POST_COUNT_FIELD_RECONSTRUCTION_20261001_v001.md) are specified, without implementation or efficacy claims. Prioritize R1 for the next finite construction: evaluate a bounded implicit H&E field before integration over a frozen support stencil, then compute all reports from the resulting native field. It must face equally informed same-stencil DeepSets, aggregation-first GLM, context/kernel and direct heads. Source geometry must justify the stencil; finer biology remains unidentifiable. R2 count-product first/second moments stays unselected because one patient cannot establish its conditional moment/reference structure, and Gaussian full means/covariances already suffice for its linear/quadratic reports. The next action is a small R1 implementation and lawful stencil/resource check, followed by a separate prospective supportive/null/adverse card. No extra dataset, fitting run or final mainline is automatically released by these proposals.
