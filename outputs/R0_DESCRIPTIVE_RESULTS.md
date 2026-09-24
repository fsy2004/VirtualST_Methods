# R0 ST-Net descriptive results

This is a frozen, patient-held-out **development** readout of the registered ST-Net source.
It is not final confirmation, a calibrated release, or a claim of method superiority.

## Provenance and availability

- Source result: `experiments/R0_STNET/run01.json` (SHA-256 `48b61dcaabd2377f723babbda14f32a683612dc51151e4243c72288b322210ee`).
- Pre-fit freeze: `data/derived/R0_STNET/run01/frozen_pre_fit.json` (SHA-256 `9cc090412eb1335d13aa84c79a848e8c4fa70c50cfb568944a8b4a6a47670fc9`).
- Eligible support: 23 author-reported patient groups, 67 sections, 30,187 paired spots. 1 structurally reviewed section was excluded.
- Exact ID join: 186/30,373 coordinate IDs lack counts; 36,862/67,049 count IDs lack coordinates. These are retained as separate availability denominators.
- Evaluation: 67 sections; 1,608 observed contrasts and 0 unavailable contrasts; 26 evaluable issued claims, 198 unclaimed true contrasts, and 0 zero-library spot occurrences.
- Fits: 40 ridge fits, 386.0 total CPU seconds (within the registered 1800-second ceiling). All five fold metadata and spot-prediction files matched their registered hashes.
- Geometry availability across five folds: raw 5/5, bias only 5/5, smoothing only 5/5. Using one propagated shape to count each raw report once, labeled good/bad/unknown reports total 22/15/0.

## Fixed descriptive entry gate

**Not met**. The gate was recomputed from saved section and report-family values, then checked against the driver's result.

| Criterion | Observed | Result |
|---|---:|---|
| Patient-mean main MAE improvement versus mean control | 0.040 over 23/23 patients | pass |
| Same report pair inverted under both propagated shapes in each of raw, bias-only, and smoothing-only variants | 0 patients / 0 folds (requires 6 / 3) | not met; sparse matched pairs |
| Positive within-patient H&E high-minus-low threshold-error effect | 0 folds (requires 3) | unavailable |

The inversion criterion uses the same bad/correct report pair within each variant for both propagated regional shapes at the 100% support cap. A missing fold geometry or zero feasible pairs supplies no qualifying evidence.

## Patient-level point and inversion results

MAE values average genes within section, then sections within patient. Positive improvement means lower main MAE than the mean control. `NA` denotes unavailable geometry, zero feasible matched pairs in either required propagated shape, or unavailable point evidence. A numeric zero means feasible pairs existed in both shapes but none inverted as the same pair.

| Fold | Patient | Sections | Main MAE | Mean control | Local only | Improvement | Raw shared inversions | Bias shared inversions | Smooth shared inversions | All variants |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | BC23270 | 3 | 0.270 | 0.275 | 0.289 | 0.005 | NA | NA | NA | no |
| 0 | BC23944 | 3 | 0.156 | 0.259 | 0.220 | 0.103 | 2 | 0 | 2 | no |
| 0 | BC23895 | 3 | 0.124 | 0.114 | 0.146 | -0.010 | NA | NA | NA | no |
| 0 | BC23377 | 3 | 0.230 | 0.235 | 0.243 | 0.005 | NA | NA | NA | no |
| 0 | BC23903 | 2 | 0.244 | 0.328 | 0.233 | 0.085 | NA | NA | NA | no |
| 1 | BC23901 | 2 | 0.335 | 0.345 | 0.349 | 0.010 | NA | NA | NA | no |
| 1 | BC24044 | 3 | 0.238 | 0.356 | 0.253 | 0.118 | NA | NA | NA | no |
| 1 | BC23288 | 3 | 0.230 | 0.272 | 0.259 | 0.042 | NA | NA | NA | no |
| 1 | BC23803 | 3 | 0.195 | 0.233 | 0.210 | 0.038 | NA | NA | NA | no |
| 1 | BC24220 | 3 | 0.301 | 0.390 | 0.331 | 0.089 | NA | NA | NA | no |
| 2 | BC23287 | 3 | 0.303 | 0.414 | 0.321 | 0.111 | NA | 2 | NA | no |
| 2 | BC23508 | 3 | 0.271 | 0.400 | 0.266 | 0.130 | NA | NA | NA | no |
| 2 | BC23506 | 3 | 0.112 | 0.118 | 0.119 | 0.006 | NA | NA | NA | no |
| 2 | BC23268 | 3 | 0.185 | 0.208 | 0.169 | 0.023 | NA | NA | NA | no |
| 2 | BC23209 | 3 | 0.250 | 0.291 | 0.259 | 0.042 | NA | NA | NA | no |
| 3 | BC23269 | 3 | 0.246 | 0.199 | 0.323 | -0.047 | NA | NA | NA | no |
| 3 | BC23450 | 3 | 0.269 | 0.291 | 0.266 | 0.023 | NA | NA | NA | no |
| 3 | BC23567 | 3 | 0.219 | 0.244 | 0.211 | 0.025 | NA | NA | NA | no |
| 3 | BC24105 | 3 | 0.224 | 0.265 | 0.236 | 0.041 | NA | NA | NA | no |
| 4 | BC24223 | 3 | 0.268 | 0.320 | 0.269 | 0.052 | NA | NA | NA | no |
| 4 | BC23810 | 3 | 0.112 | 0.095 | 0.158 | -0.018 | NA | NA | NA | no |
| 4 | BC23277 | 3 | 0.142 | 0.165 | 0.158 | 0.024 | NA | NA | NA | no |
| 4 | BC23272 | 3 | 0.128 | 0.150 | 0.156 | 0.022 | NA | NA | NA | no |

At the primary 100% support cap, feasible matched pairs and inversions retain their own denominators by fitted shape:

| Variant | Shape | Available folds | Patients with feasible pairs | Feasible pairs | Inversions |
|---|---|---:|---:|---:|---:|
| raw | `propagated_diagonal_regional` | 5/5 | 1/23 | 10 | 2 |
| raw | `propagated_half_shrinkage` | 5/5 | 1/23 | 10 | 2 |
| bias only | `propagated_diagonal_regional` | 5/5 | 2/23 | 7 | 2 |
| bias only | `propagated_half_shrinkage` | 5/5 | 2/23 | 7 | 2 |
| smoothing only | `propagated_diagonal_regional` | 5/5 | 1/23 | 10 | 2 |
| smoothing only | `propagated_half_shrinkage` | 5/5 | 1/23 | 10 | 2 |
A zero feasible-pair denominator is unavailable inversion evidence; it is not evidence that all comparable reports ranked correctly.

Across equally weighted patients:

| Quantity | Available patients | Mean | Median | IQR |
|---|---:|---:|---:|---:|
| Main contrast MAE | 23 | 0.220 | 0.230 | 0.171 to 0.268 |
| Mean-control contrast MAE | 23 | 0.260 | 0.265 | 0.204 to 0.324 |
| Local-only contrast MAE | 23 | 0.237 | 0.243 | 0.190 to 0.268 |
| Main improvement | 23 | 0.040 | 0.025 | 0.008 to 0.068 |
| H&E high-minus-low error | 0 | unavailable | unavailable | unavailable |

## H&E-distance stratification

The split uses the frozen mean-fit lower weighted median of distances between regional mean local embeddings. Effects average high and low error fractions within each evaluable patient, then patients within a fold.

| Fold | Patients with both strata / evaluation patients | High minus low | Positive |
|---:|---:|---:|---|
| 0 | 0/5 | unavailable | unavailable |
| 1 | 0/5 | unavailable | unavailable |
| 2 | 0/5 | unavailable | unavailable |
| 3 | 0/4 | unavailable | unavailable |
| 4 | 0/4 | unavailable | unavailable |

## Interpretation limits

The measured ST values are processed capture observations on the exact paired support, not an error-free biological field. Patient labels come from the source; tissue-block independence, original registration, scanner calibration, and encoder-pretraining overlap remain unresolved. The registered five outer folds have no independent final-calibration role. Fixed `q` values 0, 1, 4, and 9 are descriptive sensitivity settings, not calibrated releases or a finite 95% coverage guarantee. The small regional assay does not establish whole-slide performance, clinical utility, or novelty.

Machine-readable denominators, fold/variant availability, propagated-shape inversion counts, and verification receipts are in `experiments/R0_STNET/descriptive_results_audit.json`.
