# HELIX-B showdown

Runtime 7933.6 s on `cuda`.

## Assumptions & Choices

| Choice | Setting |
|---|---|
| E5 gene panel | Top 250 mean native abundance ranked with equal training-patient weight, using only complete coarse groups. STNet/HER2ST share assay IDs through the checksum-verified P3 Ensembl-symbol crosswalk. |
| E5 objective | Raw integer coarse NB2, gene-wise learned inverse dispersion, full and no-factorization edge Huber 0.02. AdamW lr 0.002, decay 0.0001, five initial dispersion units, gradient norm 5. |
| E5 morphology | All 196 ordered frozen Kaiko tokens, fixed seed-42 768-to-16 orthogonal projection and token-wise unit RMS. Sparse 4-neighbor tile and adjacent spot boundary edges with two-hop halos. |
| E5 capture | Spot-normalized quadrature over archived square crops; registered 10x spot disk on No_2A. Relative physical pixel offsets; RGB crop and token grid fix orientation. Rates are in counts per effective normalized capture area. |
| E5 factor anchors | Six training-only NMF components on positive-panel coarse RNA fractions, paired in fitted component order into three latent ctrl/stim archetypes. These are expression factors with exact model contrasts. |
| E5 tiling | Even lattice origin square 2x2; axial perfect-code 7-spot Visium lattice; drop incomplete groups from training and centered scoring; predict all native spots. |
| E5 validation | Five patient-grouped STNet folds and one all-STNet refit for the four disjoint HER2ST sections. No_2A four disjoint median-coordinate quadrants on one section, using the native registered Space Ranger hires image. |
| E5 scoring | Raw log1p and panel CPM log1p using each predicted or measured panel's own mass. Centered PCC and RMSE on log1p(raw); eight leading training-coarse PCA programs on the same transform. Constant centered predictions have undefined PCC. Capture error uses max(abs(direct mass), 1) as denominator and reports the worst group or section total. |
| E5 comparators | Uniform and broadcast Ridge alpha=10 in standardized frozen-token mean space. Uniform predicts coarse totals and splits; broadcast fits coarse totals divided by group size. |
| E6 observations | P3 top250_mean design panel, eight leave-one-donor folds, same 32 factorial regions and eight pooled molecular spots per condition for each holdout. IFN and control sentinel columns are excluded from inputs, fitting and design normalization. |
| E6 fitting | Resampled training-donor endpoint pools, balanced donor sampling, 96 mixtures per AdamW update (lr 0.002, decay 0.0001). Neural arms share panel RNA reconstruction and target-state supervision. Exact and exponential arms share positive anchors and residual amplitude 2. The exponential arm uses log-linear endpoints and residual tangency at ctrl. |
| E6 scoring | P3 fixed design-panel RNA shares and shared denominator >0.025. IFN sentinel calibrated using training donors only. Dual contrast residual measured on the actual conditional decoder spectra; donor drift reported separately. |
| Run | Seed 42, 12 E5 epochs, 500 E6 updates, 32 coarse groups per tile, 8 CPU threads. |

## E5 native-spot spatial prediction

Held RNA was opened for scoring after pure H&E prediction. No_2A uses within-section spatial folds.
The E5 truth resolves native spots. Subspot fields are evaluated through their capture integrals.

### STNet

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.469456 | NA | 0.897848 | 4.33652 | 0 |
| Coarse_Broadcast_Ridge | 0.0370946 | 0.504594 | 0.0552363 | 0.88022 | 4.31081 | 0 |
| iStar_Style_SumMIL | 0.073997 | 0.477779 | 0.0926938 | 0.84768 | 4.30456 | 1.26805e-13 |
| DeepSpot_Style_CoarseAgg | 0.0679166 | 0.481379 | 0.0874437 | 0.854485 | 4.2983 | 1.35577e-13 |
| HELIX_B_Full | 0.0627986 | 0.484831 | 0.0837917 | 0.856403 | 4.30584 | 9.76102e-15 |
| HELIX_B_NoBoundarySmooth | 0.0618585 | 0.484787 | 0.0825871 | 0.857314 | 4.30587 | 1.05326e-14 |
| HELIX_B_NoFactorization | 0.065167 | 0.483238 | 0.081802 | 0.858757 | 4.30546 | 1.04264e-14 |

### HER2ST

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.477249 | NA | 0.939848 | 3.94441 | 0 |
| Coarse_Broadcast_Ridge | 0.0819148 | 0.499326 | 0.0667327 | 0.921484 | 3.90241 | 0 |
| iStar_Style_SumMIL | 0.14232 | 0.476891 | 0.160691 | 0.900943 | 3.92035 | 8.92008e-14 |
| DeepSpot_Style_CoarseAgg | 0.141877 | 0.479929 | 0.163017 | 0.904572 | 3.90699 | 1.23179e-13 |
| HELIX_B_Full | 0.141398 | 0.482015 | 0.120772 | 0.877103 | 3.90753 | 9.58307e-15 |
| HELIX_B_NoBoundarySmooth | 0.140691 | 0.48239 | 0.118465 | 0.876813 | 3.90616 | 8.55681e-15 |
| HELIX_B_NoFactorization | 0.144619 | 0.480629 | 0.177461 | 0.880802 | 3.90028 | 9.27683e-15 |

### No_2A

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.373805 | NA | 0.83341 | 1.06517 | 2.53765e-16 |
| Coarse_Broadcast_Ridge | 0.213366 | 0.398426 | 0.0972453 | 0.80004 | 0.87057 | 0 |
| iStar_Style_SumMIL | 0.223716 | 0.371003 | 0.0771009 | 0.880683 | 0.816516 | 6.14992e-15 |
| DeepSpot_Style_CoarseAgg | 0.237522 | 0.368833 | 0.0875585 | 0.850389 | 0.811387 | 5.28449e-15 |
| HELIX_B_Full | 0.245259 | 0.42357 | 0.107652 | 0.817947 | 0.812413 | 5.49137e-15 |
| HELIX_B_NoBoundarySmooth | 0.243995 | 0.424689 | 0.106639 | 0.817054 | 0.813013 | 5.28895e-15 |
| HELIX_B_NoFactorization | 0.235147 | 0.433326 | 0.0372044 | 0.816214 | 0.820203 | 5.20292e-15 |

## E6 leave-one-donor molecular mixtures

Shared donor-macro scoring coverage 98.7%.

| Method | Abundance-change RMSE | State-change RMSE | All PCC | Direction accuracy | All RMSE | Max invariant residual |
|---|---:|---:|---:|---:|---:|---:|
| P3_Linear_DoubleContrast | 0.216666 | 0.296786 | 0.92178 | 1 | 0.34714 | 2.72005e-15 |
| Naive_Neural_Decoder | 0.200039 | 0.208562 | 0.920192 | 1 | 0.278861 | NA |
| Unprojected_ExpState_Neural | 0.149948 | 0.189983 | 0.955823 | 1 | 0.301318 | 1.82867 |
| HELIX_B_ExactDoubleContrast_Neural | 0.195731 | 0.203546 | 0.921666 | 1 | 0.273868 | 2.09947e-14 |

Exact vs exponential abundance-change RMSE reduction -30.5%.

