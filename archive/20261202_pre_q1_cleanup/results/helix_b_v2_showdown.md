# HELIX-B v2 showdown

Runtime 6491.2 s on `cuda`.

## Assumptions & Choices

| Choice | Setting |
|---|---|
| E5 gene panel | Top 250 mean native abundance ranked with equal training-patient weight, using only complete coarse groups. STNet/HER2ST share assay IDs through the checksum-verified P3 Ensembl-symbol crosswalk. |
| E5 objective | Raw integer coarse NB2, gene-wise learned inverse dispersion, log-rate edge TV 0.01 when boundary smoothing is enabled. Gate temperature 1. AdamW lr 0.002, decay 0.0001, five initial dispersion units, gradient norm 5. |
| E5 morphology | Fixed seed-42 orthonormal 768-to-64 streaming sketch stored as FP16. Shared 64d PCA whitening from up to 1024 uniform tokens per training section (run seed); eigenvalue floor 1e-6 of leading eigenvalue, followed by token-wise unit RMS. Sparse tile with a one-hop halo. |
| E5 capture | Spot-normalized quadrature over archived square crops; registered 10x spot disk on No_2A. Relative physical pixel offsets; RGB crop and token grid fix orientation. Rates are in counts per effective normalized capture area. |
| E5 factor anchors | Eight training-only NMF components on positive-panel coarse RNA fractions, with 1e-6 positivity floor and row closure. FP32 training and FP64 evaluation of the weighted orthogonal residual. |
| E5 calibration | One exponent per HELIX fit from centered coarse log1p MSE on disjoint parent blocks (2x2 lattice quads or adjacent Visium pairs); 41-point grid plus bounded refinement. Uniform block/gene weighting with normalized capture areas. NoCalibration uses the same fitted Full weights and raw output. |
| E5 tiling | Even lattice origin square 2x2; axial perfect-code 7-spot Visium lattice; drop incomplete groups from training and centered scoring; predict all native spots. |
| E5 validation | Five patient-grouped STNet folds and one all-STNet refit for the four disjoint HER2ST sections. No_2A four disjoint median-coordinate quadrants on one section, using the native registered Space Ranger hires image. |
| E5 scoring | Raw log1p and panel CPM log1p using each predicted or measured panel's own mass. Centered PCC and RMSE on log1p(raw); eight leading training-coarse PCA programs on the same transform. Constant centered predictions have undefined PCC. Capture error uses max(abs(direct mass), 1) as denominator and reports the worst group or section total. |
| E5 comparators | Uniform and broadcast Ridge alpha=10 in standardized frozen-token mean space. Uniform predicts coarse totals and splits; broadcast fits coarse totals divided by group size. |
| E6 observations | P3 top250_mean design panel, eight leave-one-donor folds, same 32 factorial regions and eight pooled molecular spots per condition for each holdout. IFN and control sentinel columns are excluded from inputs, fitting and design normalization. |
| E6 projective basis | FP64 SVD nulls all training-donor non-target ctrl/stim profiles and positive decoder anchors. Up to 32 target principal directions use the residual mean as a tie-breaker in the zero-variance subspace. The target endpoint contrasts are solved in that subspace. The bounded ratio applies its denominator floor on the unit circle. |
| E6 fitting | Balanced donor sampling from resampled training endpoint pools; projective model uses 24 paired regions of eight spots and cosine AdamW, lr 0.002, decay 0.0001, gradient norm 5. Legacy neural arms use 96 independent mixtures/update at a fixed learning rate. Decoder amplitude 2; exponential uses log-linear endpoints and residual tangency at ctrl. |
| E6 scoring | P3 fixed design-panel RNA shares and shared denominator >0.025. IFN sentinel calibrated using training donors only. Dual contrast residual measured on the actual conditional decoder spectra; donor drift reported separately. |
| Run | Seed 42, 12 E5 epochs, 600 projective updates, 500 legacy neural updates per donor fold, 32 coarse groups per tile, 8 CPU threads. |

## E5 native-spot spatial prediction

Held RNA was opened for scoring after pure H&E prediction. No_2A uses within-section spatial folds.
The E5 truth resolves native spots. Subspot fields are evaluated through their capture integrals.

### STNet

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.469456 | NA | 0.909236 | 4.33816 | 0 |
| Coarse_Broadcast_Ridge | 0.0300026 | 0.531772 | 0.0539609 | 0.892931 | 4.30979 | 0 |
| iStar_Style_SumMIL | 0.0529921 | 0.496363 | 0.0931827 | 0.835615 | 4.27015 | 1.06521e-13 |
| DeepSpot_Style_CoarseAgg | 0.0500722 | 0.502728 | 0.0820025 | 0.836661 | 4.25581 | 1.30253e-13 |
| HELIX_B_Full | 0.0491757 | 0.473208 | 0.0755961 | 0.828555 | 4.27433 | 9.83598e-15 |
| HELIX_B_NoCalibration | 0.048883 | 0.506016 | 0.0749099 | 0.838485 | 4.26637 | 9.83598e-15 |
| HELIX_B_NoBoundarySmooth | 0.049211 | 0.473208 | 0.0753438 | 0.828819 | 4.27432 | 1.00931e-14 |
| HELIX_B_NoFactorization | 0.0501562 | 0.472882 | 0.0846456 | 0.818323 | 4.26428 | 1.29813e-13 |

### HER2ST

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.477249 | NA | 1.01162 | 4.08595 | 0 |
| Coarse_Broadcast_Ridge | 0.0846028 | 0.516447 | 0.0760013 | 0.961628 | 3.96454 | 0 |
| iStar_Style_SumMIL | 0.14021 | 0.485358 | 0.127817 | 0.898618 | 3.88164 | 7.51011e-14 |
| DeepSpot_Style_CoarseAgg | 0.123572 | 0.49416 | 0.119128 | 0.927374 | 3.8733 | 1.0091e-13 |
| HELIX_B_Full | 0.121173 | 0.473962 | 0.1035 | 0.899536 | 3.88602 | 9.90302e-15 |
| HELIX_B_NoCalibration | 0.120491 | 0.496029 | 0.100021 | 0.910089 | 3.87997 | 9.90302e-15 |
| HELIX_B_NoBoundarySmooth | 0.120915 | 0.47398 | 0.104235 | 0.89888 | 3.88593 | 1.40645e-14 |
| HELIX_B_NoFactorization | 0.120667 | 0.473942 | 0.117747 | 0.901588 | 3.87487 | 9.90019e-14 |

### No_2A

| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform_Split | NA | 0.373805 | NA | 0.876572 | 1.26092 | 2.53765e-16 |
| Coarse_Broadcast_Ridge | 0.184226 | 0.43779 | 0.152631 | 0.804272 | 0.909397 | 0 |
| iStar_Style_SumMIL | 0.249634 | 0.408479 | 0.106597 | 0.792636 | 0.797809 | 6.51688e-15 |
| DeepSpot_Style_CoarseAgg | 0.281621 | 0.39775 | 0.103202 | 0.767302 | 0.779655 | 5.02115e-15 |
| HELIX_B_Full | 0.239827 | 0.40995 | 0.12311 | 0.787412 | 0.791439 | 5.73948e-15 |
| HELIX_B_NoCalibration | 0.239474 | 0.449776 | 0.125153 | 0.806056 | 0.798862 | 5.73948e-15 |
| HELIX_B_NoBoundarySmooth | 0.239274 | 0.410225 | 0.122819 | 0.787598 | 0.791409 | 6.11356e-15 |
| HELIX_B_NoFactorization | 0.232923 | 0.418436 | 0.102512 | 0.793344 | 0.806905 | 6.5902e-15 |

## E6 leave-one-donor molecular mixtures

Shared donor-macro scoring coverage 98.7%.

| Method | Abundance-change RMSE | State-change RMSE | All PCC | Direction accuracy | All RMSE | Max invariant residual |
|---|---:|---:|---:|---:|---:|---:|
| P3_Linear_DoubleContrast | 0.216666 | 0.296786 | 0.92178 | 1 | 0.34714 | 2.72005e-15 |
| Naive_Neural_Decoder | 0.200039 | 0.208562 | 0.920192 | 1 | 0.278861 | NA |
| Unprojected_ExpState_Neural | 0.149948 | 0.189983 | 0.955823 | 1 | 0.301318 | 1.82867 |
| HELIX_B_ProjectiveInvariantState_Neural | 0.145614 | 0.144563 | 0.921918 | 1 | 0.270718 | 3.76226e-15 |

Training nuisance projection max absolute coordinate 4.67e-17.
Held-donor non-target projection max endpoint L2 drift 0.0226.

Exact vs exponential abundance-change RMSE reduction 2.9%.

