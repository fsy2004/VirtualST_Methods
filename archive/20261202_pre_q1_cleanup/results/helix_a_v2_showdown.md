# HELIX-A v2 showdown

Mode **all-folds** · NVIDIA GeForce RTX 4060 Laptop GPU

## Assumptions & Choices

| Item | Choice |
|---|---|
| Cohort and split | STNet five patient folds, seed 42. HER2ST A1–D1 assessed once with the model refitted on all STNet patients; no external recalibration. |
| Top-250 / holdouts | Train-only raw mean ranks on the common assayed inventory. 200 seen and 50 unseen; exact proportional quota by rank quintile and PBMC coverage, stable SHA-256 order (seed 419). The holdout is fold-specific. Panel ranking reads candidate-gene training counts; held genes supply no downstream fitted ST features or targets. |
| Exposure | One million times counts divided by the observed seen-gene total for the measured log1p_CPM target. Missing assay genes stay masked. HER2ST scoring uses matching seen genes available in each assay; prediction uses H&E and fitted priors. |
| Fission | Poisson 40/40/20 thinning; independent 20% seen exposure pilot with a fold-fixed depth pseudocount. Cross-products target the conditional expected half-assay log response. The TIGEM native-count ST prior uses cross-covariances unbiased under Poisson sampling. Pearson, FEVE, correlations and contrast are plug-in ratios; log half-assay and measured full log1p_CPM have distinct noise regimes. |
| Reference | GSE96583 batch 2, eight public donors with equal donor weights, singlets, eight cell types x two conditions, 0.5% detection coverage. Residual 32-axis SVD fitted against 768 fixed public-only anchor genes; public prefix/family features and any supplied GMT channels. |
| Public gene features | GSE96583 plus public symbol-family indicators and optional GMT channels. |
| Gene episodes | Each optimizer step samples 40 of 200 seen genes as query and uses the other 160 as support. HELIX-A uses public features in both branches, with all 200 genes in the primary and structural losses. Its episode uses detached image programs, slide projection and support/teacher weights. At inference all 200 seen genes support the 50 unseen genes. |
| TIGEM protocol | Retains equal support/query CGL weighting. Unless --scrna-only is set, the 17 native-count ST features use training-patient-equal cross-covariance, recomputed from episode support during fitting and from all 200 seen genes for inference. Query rows have zero ST features. |
| Morphology | Frozen Kaiko CLS and row-major 14 x 14 FP16 tokens with QR projection (seed 419). Physical pixel 6-NN union with a 1.8-pitch local and global distance cap. Two facing rows by normal rank, four common tangential bins with fractional ties; 32 fixed random Fourier frequencies for squared MMD. |
| HELIX-A morphology | 64-wide DeepSets mean and population standard deviation with a variance floor of 1e-8, eight 16-wide attention slots and a 64-wide full CLS projection. Spot, sheaf low-pass, exact spot-minus-sheaf high-pass, four-head global context and its slide mean are fused at width 64. |
| Adaptation | Whole-slide H&E initializer, 25% masked, visible-neighbor reconstruction of frozen token means. Two updates with step 0.5, tether 0.1, rank-12 residual FiLM with LayerNorm, first-order training. A visible-only auxiliary reconstruction trains the reconstruction map. |
| Diffusion | Three frozen-geometry residual steps, eight SO(8) fibers, one incidence per physical edge. NoSheaf uses identity restrictions. NoPMGate removes explicit jump attenuation while retaining learned morphology gating. |
| Readouts | A public-only hypernetwork plus zero-initialized seen-gene residuals. The 32-wide cosine bridge starts at temperature 5 and blends weights per coordinate with initial beta 0.5. NoCrossGeneAttn sets the effective beta to zero. Initial log level/native biases are 5/2. Local log scores are centered, with separate slide level and native NB readouts. |
| Optimization | 30 fixed epochs per neural arm, AdamW lr=0.0015, cosine decay per epoch to 7.5e-05, weight decay 0.001, norm cap 5; each patient contributes one rotating slide per epoch. REx 0.05 on primary CGL. HELIX-A adds NB, edge, covariance and TTT auxiliary each at 0.10, mean squared residual 0.001, episodic CGL 0.30 and episodic weight MSE 0.50. TIGEM teacher weight is 0.05. Closed-form CGL/strong ridge penalties are 0.3/0.1. |
| Parameter budget | The 600,000-parameter cap applies to gradient-trained neural models. At 200 genes the CGL and strong ridge arms have 563,800 and 615,000 closed-form readout coefficients, respectively. |
| Scoring | Equal slides within patient and equal patients within cohort. Top-8 program axes fitted to training-patient mean fission log cross-covariance. E2 uses top 15% paired morphology jumps; E2 RMSE has a nonnegative moment floor, E2 Pearson uses cross-half variance. Mantel r is Pearson on the upper triangle over positive fission-variance genes. |
| Uncertainty | 5,000 seed-419 patient bootstrap resamples. Paired differences are Full minus comparator. Wins use higher PCC/r/FEVE, smaller MSE/Frobenius, and smaller absolute distance to 1 for contrast ratio. Ties reported separately; undefined metrics are omitted with their effective n recorded. |
| Matched-input controls | MIST-style local/full-slide attention per protocol; TIGEM-style GATv2 and DeepSpot-style subspot sets adapted to frozen Kaiko inputs. Semantic kNN uses eight cosine neighbors and StrongDecoupledRidge seen predictions. |

## STNet

| Arm | Endpoint | Patients | Mean | 95% CI |
|---|---|---:|---:|---:|
| CGL_Linear | E1_mse | 23 | 10.23 | 8.891 to 11.7 |
| CGL_Linear | E1_pcc | 23 | 0.1161 | 0.08685 to 0.1494 |
| CGL_Linear | E1_program_feve | 23 | 0.03611 | -0.008863 to 0.08038 |
| CGL_Linear | E1_within_mse | 23 | 7.429 | 6.395 to 8.502 |
| CGL_Linear | E2_contrast_ratio | 23 | 0.4325 | 0.4083 to 0.4596 |
| CGL_Linear | E2_edge_r | 23 | 0.2281 | 0.1777 to 0.2819 |
| CGL_Linear | E2_edge_rmse | 23 | 1.691 | 1.588 to 1.802 |
| CGL_Linear | E4_frobenius | 23 | 78.48 | 71.78 to 85.15 |
| CGL_Linear | E4_mantel_r | 23 | 0.2498 | 0.2019 to 0.3026 |
| StrongDecoupledRidge | E1_mse | 23 | 10.39 | 9.038 to 11.93 |
| StrongDecoupledRidge | E1_pcc | 23 | 0.09728 | 0.06747 to 0.1303 |
| StrongDecoupledRidge | E1_program_feve | 23 | -0.03402 | -0.08979 to 0.02255 |
| StrongDecoupledRidge | E1_within_mse | 23 | 7.589 | 6.553 to 8.715 |
| StrongDecoupledRidge | E2_contrast_ratio | 23 | 0.5489 | 0.5106 to 0.5934 |
| StrongDecoupledRidge | E2_edge_r | 23 | 0.184 | 0.1346 to 0.2414 |
| StrongDecoupledRidge | E2_edge_rmse | 23 | 1.779 | 1.68 to 1.878 |
| StrongDecoupledRidge | E4_frobenius | 23 | 88.14 | 79.51 to 96.32 |
| StrongDecoupledRidge | E4_mantel_r | 23 | 0.2098 | 0.1565 to 0.2653 |
| MIST_Style_Transformer | E1_mse | 23 | 9.722 | 8.518 to 10.94 |
| MIST_Style_Transformer | E1_pcc | 23 | 0.1105 | 0.07537 to 0.1488 |
| MIST_Style_Transformer | E1_program_feve | 23 | 0.04611 | 0.0251 to 0.06559 |
| MIST_Style_Transformer | E1_within_mse | 23 | 7.36 | 6.299 to 8.404 |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | 0.2349 | 0.2 to 0.2719 |
| MIST_Style_Transformer | E2_edge_r | 23 | 0.2401 | 0.173 to 0.3115 |
| MIST_Style_Transformer | E2_edge_rmse | 23 | 1.649 | 1.535 to 1.767 |
| MIST_Style_Transformer | E4_frobenius | 23 | 103.1 | 97.67 to 108.8 |
| MIST_Style_Transformer | E4_mantel_r | 23 | 0.22 | 0.1756 to 0.267 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | 10.57 | 9.318 to 11.87 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.08465 | 0.04565 to 0.1257 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | -0.007653 | -0.01722 to 0.002135 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | 7.448 | 6.32 to 8.548 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.1816 | 0.1495 to 0.2141 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.2089 | 0.1414 to 0.2823 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | 1.663 | 1.543 to 1.784 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | -0.008212 | -0.06548 to 0.05132 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.07776 | 0.03931 to 0.1209 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | 0.0004463 | -0.0504 to 0.05415 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.08091 | 0.04218 to 0.1236 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | 96.98 | 92.23 to 101.5 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | -0.01217 | -0.02924 to 0.007053 |
| DeepSpot_Style_SubSpot | E1_mse | 23 | 9.889 | 8.639 to 11.18 |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | 0.1167 | 0.08377 to 0.1552 |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | 0.07534 | 0.04969 to 0.102 |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 7.381 | 6.32 to 8.458 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | 0.2745 | 0.2485 to 0.3008 |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | 0.2561 | 0.1951 to 0.3218 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | 1.645 | 1.535 to 1.761 |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | 84.64 | 81.28 to 88.05 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | 0.2603 | 0.2169 to 0.3075 |
| Semantic_kNN_Impute | E3_covered_feve | 23 | -0.08872 | -0.2043 to 0.01262 |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | 0.08181 | 0.04644 to 0.1207 |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | -0.08576 | -0.1851 to 0.008994 |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | 0.08436 | 0.05116 to 0.1236 |
| HELIX_A_Full | E1_mse | 23 | 9.808 | 8.61 to 11.07 |
| HELIX_A_Full | E1_pcc | 23 | 0.09003 | 0.05392 to 0.1311 |
| HELIX_A_Full | E1_program_feve | 23 | 0.004474 | -0.004881 to 0.01407 |
| HELIX_A_Full | E1_within_mse | 23 | 7.396 | 6.312 to 8.514 |
| HELIX_A_Full | E2_contrast_ratio | 23 | 0.2183 | 0.1816 to 0.2586 |
| HELIX_A_Full | E2_edge_r | 23 | 0.232 | 0.1657 to 0.3058 |
| HELIX_A_Full | E2_edge_rmse | 23 | 1.651 | 1.538 to 1.767 |
| HELIX_A_Full | E3_covered_feve | 23 | 0.0126 | -0.06447 to 0.08124 |
| HELIX_A_Full | E3_covered_pcc | 23 | 0.08319 | 0.04745 to 0.1233 |
| HELIX_A_Full | E3_unseen_feve | 23 | 0.01335 | -0.0547 to 0.07783 |
| HELIX_A_Full | E3_unseen_pcc | 23 | 0.08621 | 0.05074 to 0.1262 |
| HELIX_A_Full | E4_frobenius | 23 | 93.96 | 89.02 to 98.57 |
| HELIX_A_Full | E4_mantel_r | 23 | 0.07453 | 0.05835 to 0.0915 |
| HELIX_A_NoSheaf | E1_mse | 23 | 9.813 | 8.62 to 11.03 |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.08584 | 0.04964 to 0.1274 |
| HELIX_A_NoSheaf | E1_program_feve | 23 | 0.002957 | -0.005551 to 0.01137 |
| HELIX_A_NoSheaf | E1_within_mse | 23 | 7.407 | 6.299 to 8.517 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.2008 | 0.1641 to 0.2432 |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.2123 | 0.1403 to 0.2882 |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | 1.655 | 1.54 to 1.773 |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | 0.01133 | -0.05891 to 0.07533 |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.07782 | 0.04168 to 0.1193 |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | 0.01382 | -0.05009 to 0.07412 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.0818 | 0.04555 to 0.1229 |
| HELIX_A_NoSheaf | E4_frobenius | 23 | 96.33 | 91.29 to 101 |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | 0.07216 | 0.05696 to 0.08771 |
| HELIX_A_NoPMGate | E1_mse | 23 | 9.81 | 8.645 to 11.01 |
| HELIX_A_NoPMGate | E1_pcc | 23 | 0.08891 | 0.05202 to 0.1292 |
| HELIX_A_NoPMGate | E1_program_feve | 23 | 0.001747 | -0.007403 to 0.0109 |
| HELIX_A_NoPMGate | E1_within_mse | 23 | 7.398 | 6.334 to 8.48 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | 0.2214 | 0.1863 to 0.2598 |
| HELIX_A_NoPMGate | E2_edge_r | 23 | 0.2296 | 0.1603 to 0.3061 |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | 1.652 | 1.541 to 1.762 |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | 0.006824 | -0.07729 to 0.0788 |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | 0.08141 | 0.04574 to 0.1208 |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | 0.008679 | -0.06884 to 0.07458 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | 0.0849 | 0.04881 to 0.1245 |
| HELIX_A_NoPMGate | E4_frobenius | 23 | 95.17 | 90.41 to 99.59 |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | 0.07317 | 0.05868 to 0.08918 |
| HELIX_A_NoTTT | E1_mse | 23 | 9.809 | 8.655 to 11.02 |
| HELIX_A_NoTTT | E1_pcc | 23 | 0.08924 | 0.05199 to 0.1304 |
| HELIX_A_NoTTT | E1_program_feve | 23 | 0.003614 | -0.006365 to 0.01274 |
| HELIX_A_NoTTT | E1_within_mse | 23 | 7.393 | 6.324 to 8.467 |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | 0.2239 | 0.1867 to 0.2652 |
| HELIX_A_NoTTT | E2_edge_r | 23 | 0.2314 | 0.1588 to 0.3081 |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | 1.651 | 1.542 to 1.764 |
| HELIX_A_NoTTT | E3_covered_feve | 23 | 0.01343 | -0.05213 to 0.07927 |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | 0.08183 | 0.04588 to 0.1236 |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | 0.01326 | -0.05075 to 0.07806 |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 0.0853 | 0.04775 to 0.129 |
| HELIX_A_NoTTT | E4_frobenius | 23 | 95.21 | 90.21 to 100.1 |
| HELIX_A_NoTTT | E4_mantel_r | 23 | 0.06965 | 0.05301 to 0.08706 |
| HELIX_A_SwappedZ | E1_mse | 23 | 9.811 | 8.615 to 11.09 |
| HELIX_A_SwappedZ | E1_pcc | 23 | 0.09004 | 0.05455 to 0.1298 |
| HELIX_A_SwappedZ | E1_program_feve | 23 | 0.005074 | -0.004251 to 0.01451 |
| HELIX_A_SwappedZ | E1_within_mse | 23 | 7.397 | 6.349 to 8.459 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | 0.2173 | 0.1811 to 0.2569 |
| HELIX_A_SwappedZ | E2_edge_r | 23 | 0.2321 | 0.1663 to 0.3032 |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | 1.651 | 1.538 to 1.764 |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | 0.01314 | -0.06202 to 0.08029 |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | 0.08317 | 0.04783 to 0.1235 |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | 0.01387 | -0.05188 to 0.0795 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | 0.08616 | 0.04991 to 0.1275 |
| HELIX_A_SwappedZ | E4_frobenius | 23 | 93.98 | 88.98 to 98.59 |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | 0.07466 | 0.05887 to 0.09201 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 9.802 | 8.615 to 11.07 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | 0.08818 | 0.05286 to 0.1288 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | 0.003201 | -0.007395 to 0.01378 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | 7.395 | 6.298 to 8.505 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | 0.2069 | 0.1732 to 0.2437 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.2236 | 0.1548 to 0.2958 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | 1.654 | 1.541 to 1.771 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | 0.0132 | -0.06224 to 0.07942 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.08076 | 0.04505 to 0.1223 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | 0.01316 | -0.05417 to 0.07795 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 0.08393 | 0.04749 to 0.124 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | 96.65 | 91.87 to 101.1 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | 0.07625 | 0.05809 to 0.09527 |
| HELIX_A_NoCrossGeneAttn | E1_mse | 23 | 9.84 | 8.632 to 11.1 |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 23 | 0.08905 | 0.05371 to 0.1305 |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 23 | 0.003884 | -0.005273 to 0.01302 |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 23 | 7.408 | 6.313 to 8.513 |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 23 | 0.2377 | 0.2058 to 0.272 |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 23 | 0.2317 | 0.164 to 0.3039 |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 23 | 1.655 | 1.545 to 1.77 |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 23 | 0.005719 | -0.0602 to 0.06978 |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 23 | 0.08201 | 0.04615 to 0.1244 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 23 | 0.005784 | -0.05517 to 0.0671 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 23 | 0.08526 | 0.04959 to 0.1261 |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 23 | 96.88 | 91.99 to 101.5 |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 23 | 0.0707 | 0.05729 to 0.08579 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 23 | -0.4181 | -0.9045 to -0.0211 | 65% |
| CGL_Linear | E1_pcc | 23 | -0.02611 | -0.03649 to -0.01528 | 13% |
| CGL_Linear | E1_program_feve | 23 | -0.03164 | -0.07351 to 0.01474 | 30% |
| CGL_Linear | E1_within_mse | 23 | -0.03254 | -0.07273 to 0.01251 | 70% |
| CGL_Linear | E2_contrast_ratio | 23 | -0.2142 | -0.2512 to -0.174 | 4% |
| CGL_Linear | E2_edge_r | 23 | 0.003922 | -0.02858 to 0.03546 | 57% |
| CGL_Linear | E2_edge_rmse | 23 | -0.04043 | -0.05424 to -0.02624 | 87% |
| CGL_Linear | E4_frobenius | 23 | 15.47 | 6.26 to 24.07 | 26% |
| CGL_Linear | E4_mantel_r | 23 | -0.1752 | -0.2172 to -0.1353 | 0% |
| StrongDecoupledRidge | E1_mse | 23 | -0.587 | -1.125 to -0.174 | 74% |
| StrongDecoupledRidge | E1_pcc | 23 | -0.00725 | -0.01951 to 0.004882 | 39% |
| StrongDecoupledRidge | E1_program_feve | 23 | 0.03849 | -0.01309 to 0.0941 | 61% |
| StrongDecoupledRidge | E1_within_mse | 23 | -0.1928 | -0.249 to -0.1342 | 87% |
| StrongDecoupledRidge | E2_contrast_ratio | 23 | -0.3306 | -0.3767 to -0.285 | 0% |
| StrongDecoupledRidge | E2_edge_r | 23 | 0.04804 | 0.01495 to 0.08106 | 74% |
| StrongDecoupledRidge | E2_edge_rmse | 23 | -0.1281 | -0.1623 to -0.09678 | 96% |
| StrongDecoupledRidge | E4_frobenius | 23 | 5.816 | -5.361 to 16.4 | 48% |
| StrongDecoupledRidge | E4_mantel_r | 23 | -0.1352 | -0.1805 to -0.09289 | 9% |
| MIST_Style_Transformer | E1_mse | 23 | 0.08513 | 0.01777 to 0.1607 | 35% |
| MIST_Style_Transformer | E1_pcc | 23 | -0.02049 | -0.0287 to -0.0135 | 4% |
| MIST_Style_Transformer | E1_program_feve | 23 | -0.04164 | -0.05956 to -0.01905 | 9% |
| MIST_Style_Transformer | E1_within_mse | 23 | 0.03635 | 0.01922 to 0.0559 | 22% |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | -0.01663 | -0.03572 to 0.0003928 | 48% |
| MIST_Style_Transformer | E2_edge_r | 23 | -0.008097 | -0.02609 to 0.01095 | 52% |
| MIST_Style_Transformer | E2_edge_rmse | 23 | 0.00179 | -0.003972 to 0.007553 | 43% |
| MIST_Style_Transformer | E4_frobenius | 23 | -9.156 | -17.46 to -1.339 | 48% |
| MIST_Style_Transformer | E4_mantel_r | 23 | -0.1455 | -0.1823 to -0.1092 | 4% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | -0.7639 | -0.8823 to -0.6559 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.005381 | -0.002322 to 0.01217 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | 0.01213 | 0.001087 to 0.02349 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | -0.05163 | -0.08935 to -0.02282 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.03668 | 0.01349 to 0.05916 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.02308 | -0.004619 to 0.05052 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | -0.01207 | -0.0214 to -0.002949 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | 0.02081 | -0.01214 to 0.04658 | 83% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.005425 | -0.00178 to 0.01191 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | 0.0129 | -0.01358 to 0.03619 | 65% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.005294 | -0.001775 to 0.0119 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | -3.024 | -4.633 to -1.435 | 91% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | 0.0867 | 0.06752 to 0.1086 | 96% |
| DeepSpot_Style_SubSpot | E1_mse | 23 | -0.08169 | -0.2471 to 0.07266 | 57% |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | -0.02671 | -0.03727 to -0.01778 | 4% |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | -0.07086 | -0.09518 to -0.04633 | 13% |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 0.01539 | -0.01652 to 0.04961 | 43% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | -0.05625 | -0.08386 to -0.02705 | 17% |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | -0.02412 | -0.05278 to 0.003854 | 30% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | 0.005846 | -0.002795 to 0.01533 | 39% |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | 9.317 | 4.366 to 14.22 | 26% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | -0.1858 | -0.2223 to -0.1508 | 0% |
| Semantic_kNN_Impute | E3_covered_feve | 23 | 0.1013 | 0.05518 to 0.1524 | 83% |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | 0.001384 | -0.00608 to 0.009201 | 57% |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | 0.09911 | 0.05777 to 0.1425 | 83% |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | 0.001848 | -0.006867 to 0.0103 | 65% |
| HELIX_A_NoSheaf | E1_mse | 23 | -0.005499 | -0.05907 to 0.0554 | 48% |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.004189 | 0.000966 to 0.007643 | 78% |
| HELIX_A_NoSheaf | E1_program_feve | 23 | 0.001517 | -0.002439 to 0.006267 | 35% |
| HELIX_A_NoSheaf | E1_within_mse | 23 | -0.01064 | -0.02725 to 0.002012 | 52% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.01753 | 0.00969 to 0.02523 | 83% |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.01967 | 0.004483 to 0.03608 | 65% |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | -0.003794 | -0.007501 to -0.0002843 | 65% |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | 0.001274 | -0.007408 to 0.008939 | 61% |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.005365 | 0.001715 to 0.009202 | 78% |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | -0.0004756 | -0.008086 to 0.006463 | 57% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.004408 | 0.001365 to 0.007939 | 74% |
| HELIX_A_NoSheaf | E4_frobenius | 23 | -2.377 | -4.235 to -0.7053 | 74% |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | 0.002371 | -0.003766 to 0.009037 | 48% |
| HELIX_A_NoPMGate | E1_mse | 23 | -0.002775 | -0.0587 to 0.05845 | 65% |
| HELIX_A_NoPMGate | E1_pcc | 23 | 0.001117 | -0.0006239 to 0.002874 | 57% |
| HELIX_A_NoPMGate | E1_program_feve | 23 | 0.002727 | -0.0009277 to 0.007284 | 48% |
| HELIX_A_NoPMGate | E1_within_mse | 23 | -0.001834 | -0.0125 to 0.01165 | 61% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | -0.003096 | -0.009358 to 0.00351 | 43% |
| HELIX_A_NoPMGate | E2_edge_r | 23 | 0.002391 | -0.00321 to 0.007936 | 65% |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | -0.0008686 | -0.003616 to 0.001962 | 65% |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | 0.005776 | -0.003408 to 0.01729 | 65% |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | 0.001776 | 4.543e-05 to 0.003598 | 65% |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | 0.004669 | -0.003728 to 0.01465 | 65% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | 0.001305 | -0.0001681 to 0.002845 | 65% |
| HELIX_A_NoPMGate | E4_frobenius | 23 | -1.218 | -2.721 to 0.07377 | 65% |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | 0.001355 | -0.006465 to 0.0107 | 52% |
| HELIX_A_NoTTT | E1_mse | 23 | -0.001934 | -0.06478 to 0.06325 | 61% |
| HELIX_A_NoTTT | E1_pcc | 23 | 0.000789 | -0.001579 to 0.003244 | 61% |
| HELIX_A_NoTTT | E1_program_feve | 23 | 0.0008607 | -0.001913 to 0.004199 | 43% |
| HELIX_A_NoTTT | E1_within_mse | 23 | 0.002833 | -0.009335 to 0.01998 | 70% |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | -0.005671 | -0.01654 to 0.00497 | 39% |
| HELIX_A_NoTTT | E2_edge_r | 23 | 0.0006271 | -0.005508 to 0.00653 | 61% |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | -6.597e-05 | -0.003413 to 0.003519 | 57% |
| HELIX_A_NoTTT | E3_covered_feve | 23 | -0.0008319 | -0.02537 to 0.01825 | 70% |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | 0.001361 | -0.001062 to 0.00385 | 61% |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | 8.864e-05 | -0.02109 to 0.01653 | 65% |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 0.0009122 | -0.001454 to 0.003341 | 48% |
| HELIX_A_NoTTT | E4_frobenius | 23 | -1.257 | -3.454 to 0.907 | 74% |
| HELIX_A_NoTTT | E4_mantel_r | 23 | 0.004877 | -0.002846 to 0.01334 | 48% |
| HELIX_A_SwappedZ | E1_mse | 23 | -0.003172 | -0.01012 to 0.003422 | 61% |
| HELIX_A_SwappedZ | E1_pcc | 23 | -1.001e-05 | -9.762e-05 to 7.522e-05 | 48% |
| HELIX_A_SwappedZ | E1_program_feve | 23 | -0.0006001 | -0.001411 to 2.317e-06 | 48% |
| HELIX_A_SwappedZ | E1_within_mse | 23 | -0.0009785 | -0.002944 to 0.0004262 | 61% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | 0.0009684 | -0.0003698 to 0.002675 | 43% |
| HELIX_A_SwappedZ | E2_edge_r | 23 | -8.821e-05 | -0.0005059 to 0.000253 | 57% |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | -0.0002742 | -0.0006464 to -4.105e-06 | 61% |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | -0.0005378 | -0.003444 to 0.001272 | 57% |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | 2.331e-05 | -8.544e-05 to 0.0001212 | 57% |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | -0.0005249 | -0.003107 to 0.001179 | 57% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | 4.617e-05 | -5.276e-05 to 0.0001338 | 61% |
| HELIX_A_SwappedZ | E4_frobenius | 23 | -0.02712 | -0.1388 to 0.07054 | 57% |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | -0.0001303 | -0.0009072 to 0.0008637 | 52% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 0.005257 | -0.01995 to 0.0327 | 57% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | 0.00185 | -0.0006145 to 0.004543 | 52% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | 0.001274 | -0.00273 to 0.00641 | 30% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | 0.001488 | -0.007843 to 0.01265 | 52% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | 0.01137 | -0.0008901 to 0.02416 | 70% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.008386 | 0.002218 to 0.0154 | 78% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | -0.003349 | -0.006671 to -0.000184 | 83% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | -0.0006038 | -0.008453 to 0.006594 | 61% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.002426 | -0.0003402 to 0.005533 | 48% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | 0.0001927 | -0.006935 to 0.006797 | 57% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 0.002277 | -0.0003977 to 0.005229 | 43% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | -2.689 | -4.446 to -1.083 | 74% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | -0.001722 | -0.01409 to 0.01203 | 43% |
| HELIX_A_NoCrossGeneAttn | E1_mse | 23 | -0.03237 | -0.08374 to 0.009073 | 65% |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 23 | 0.0009791 | -0.002057 to 0.004916 | 43% |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 23 | 0.00059 | -0.002517 to 0.003923 | 61% |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 23 | -0.01156 | -0.02088 to -0.003201 | 65% |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 23 | -0.01944 | -0.03222 to -0.006935 | 35% |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 23 | 0.0003072 | -0.01095 to 0.01001 | 52% |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 23 | -0.003784 | -0.006292 to -0.001075 | 74% |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 23 | 0.006881 | -0.0106 to 0.01969 | 78% |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 23 | 0.00118 | -0.002422 to 0.005557 | 43% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 23 | 0.007564 | -0.007571 to 0.01923 | 74% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 23 | 0.0009469 | -0.002483 to 0.005118 | 43% |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 23 | -2.926 | -4.511 to -1.618 | 100% |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 23 | 0.003827 | -0.004934 to 0.01228 | 65% |

## HER2ST A1–D1

| Arm | Endpoint | Patients | Mean | 95% CI |
|---|---|---:|---:|---:|
| CGL_Linear | E1_mse | 4 | 12.53 | 8.844 to 16.78 |
| CGL_Linear | E1_pcc | 4 | 0.1239 | 0.1039 to 0.1438 |
| CGL_Linear | E1_program_feve | 4 | 0.157 | 0.1305 to 0.1842 |
| CGL_Linear | E1_within_mse | 4 | 8.052 | 4.28 to 12.69 |
| CGL_Linear | E2_contrast_ratio | 4 | 0.36 | 0.2744 to 0.4456 |
| CGL_Linear | E2_edge_r | 4 | 0.2699 | 0.2188 to 0.328 |
| CGL_Linear | E2_edge_rmse | 4 | 1.858 | 1.483 to 2.284 |
| CGL_Linear | E4_frobenius | 4 | 50.01 | 43.94 to 56.08 |
| CGL_Linear | E4_mantel_r | 4 | 0.2345 | 0.2006 to 0.2716 |
| StrongDecoupledRidge | E1_mse | 4 | 12.78 | 9.011 to 17.2 |
| StrongDecoupledRidge | E1_pcc | 4 | 0.08743 | 0.08306 to 0.09273 |
| StrongDecoupledRidge | E1_program_feve | 4 | 0.103 | 0.06054 to 0.149 |
| StrongDecoupledRidge | E1_within_mse | 4 | 8.293 | 4.458 to 13.09 |
| StrongDecoupledRidge | E2_contrast_ratio | 4 | 0.4594 | 0.3665 to 0.5523 |
| StrongDecoupledRidge | E2_edge_r | 4 | 0.2206 | 0.1567 to 0.2725 |
| StrongDecoupledRidge | E2_edge_rmse | 4 | 1.924 | 1.529 to 2.361 |
| StrongDecoupledRidge | E4_frobenius | 4 | 59.16 | 52.12 to 66.35 |
| StrongDecoupledRidge | E4_mantel_r | 4 | 0.1606 | 0.1466 to 0.1777 |
| MIST_Style_Transformer | E1_mse | 4 | 12.24 | 8.771 to 15.79 |
| MIST_Style_Transformer | E1_pcc | 4 | 0.1711 | 0.1194 to 0.2229 |
| MIST_Style_Transformer | E1_program_feve | 4 | 0.153 | 0.09347 to 0.2126 |
| MIST_Style_Transformer | E1_within_mse | 4 | 7.889 | 4.154 to 12.36 |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.2424 | 0.1261 to 0.3624 |
| MIST_Style_Transformer | E2_edge_r | 4 | 0.3133 | 0.2555 to 0.3539 |
| MIST_Style_Transformer | E2_edge_rmse | 4 | 1.841 | 1.434 to 2.274 |
| MIST_Style_Transformer | E4_frobenius | 4 | 41.07 | 31.17 to 49.43 |
| MIST_Style_Transformer | E4_mantel_r | 4 | 0.2139 | 0.1561 to 0.2718 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 12.23 | 8.347 to 16.15 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | 0.1692 | 0.09841 to 0.2401 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.1135 | 0.06843 to 0.1522 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | 7.937 | 4.131 to 12.5 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.1691 | 0.1006 to 0.2411 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.2803 | 0.2644 to 0.3045 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | 1.848 | 1.45 to 2.272 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | 0.1185 | 0.07559 to 0.1536 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | 0.1669 | 0.08917 to 0.2446 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | 0.1157 | 0.0719 to 0.1526 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | 0.1728 | 0.1006 to 0.2458 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | 45.92 | 33.54 to 58.29 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | 0.02911 | -0.006122 to 0.07559 |
| DeepSpot_Style_SubSpot | E1_mse | 4 | 12.86 | 9.69 to 16.54 |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | 0.1704 | 0.1289 to 0.2211 |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | 0.1745 | 0.1377 to 0.2266 |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | 7.922 | 4.12 to 12.51 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.2433 | 0.1802 to 0.3063 |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | 0.3059 | 0.2741 to 0.3369 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 1.826 | 1.432 to 2.262 |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 41.62 | 34.65 to 48.6 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | 0.2659 | 0.2183 to 0.3238 |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.001534 | -0.04601 to 0.04133 |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.07052 | 0.04264 to 0.09841 |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.01866 | -0.02619 to 0.05531 |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.08176 | 0.05373 to 0.1098 |
| HELIX_A_Full | E1_mse | 4 | 12.3 | 8.897 to 15.91 |
| HELIX_A_Full | E1_pcc | 4 | 0.1699 | 0.1021 to 0.2376 |
| HELIX_A_Full | E1_program_feve | 4 | 0.1394 | 0.08189 to 0.1872 |
| HELIX_A_Full | E1_within_mse | 4 | 7.892 | 4.117 to 12.39 |
| HELIX_A_Full | E2_contrast_ratio | 4 | 0.2455 | 0.1408 to 0.3762 |
| HELIX_A_Full | E2_edge_r | 4 | 0.3085 | 0.264 to 0.3537 |
| HELIX_A_Full | E2_edge_rmse | 4 | 1.836 | 1.449 to 2.262 |
| HELIX_A_Full | E3_covered_feve | 4 | 0.1402 | 0.08426 to 0.1871 |
| HELIX_A_Full | E3_covered_pcc | 4 | 0.1618 | 0.08587 to 0.2377 |
| HELIX_A_Full | E3_unseen_feve | 4 | 0.1425 | 0.08362 to 0.191 |
| HELIX_A_Full | E3_unseen_pcc | 4 | 0.1684 | 0.09818 to 0.2385 |
| HELIX_A_Full | E4_frobenius | 4 | 45.34 | 33.09 to 57.59 |
| HELIX_A_Full | E4_mantel_r | 4 | 0.1914 | 0.103 to 0.2798 |
| HELIX_A_NoSheaf | E1_mse | 4 | 12.31 | 8.933 to 15.89 |
| HELIX_A_NoSheaf | E1_pcc | 4 | 0.1721 | 0.09845 to 0.2458 |
| HELIX_A_NoSheaf | E1_program_feve | 4 | 0.1505 | 0.07818 to 0.21 |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 7.856 | 4.108 to 12.28 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.2435 | 0.1337 to 0.3976 |
| HELIX_A_NoSheaf | E2_edge_r | 4 | 0.3064 | 0.2642 to 0.3569 |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | 1.839 | 1.446 to 2.263 |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | 0.1538 | 0.08602 to 0.2132 |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | 0.1686 | 0.08974 to 0.2475 |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | 0.1562 | 0.08382 to 0.2183 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | 0.1752 | 0.1013 to 0.2491 |
| HELIX_A_NoSheaf | E4_frobenius | 4 | 45.66 | 33.1 to 58.21 |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | 0.1855 | 0.08678 to 0.2843 |
| HELIX_A_NoPMGate | E1_mse | 4 | 12.36 | 8.931 to 16 |
| HELIX_A_NoPMGate | E1_pcc | 4 | 0.1697 | 0.1013 to 0.2381 |
| HELIX_A_NoPMGate | E1_program_feve | 4 | 0.1526 | 0.08953 to 0.2045 |
| HELIX_A_NoPMGate | E1_within_mse | 4 | 7.885 | 4.115 to 12.36 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | 0.271 | 0.1489 to 0.4191 |
| HELIX_A_NoPMGate | E2_edge_r | 4 | 0.3087 | 0.2678 to 0.3496 |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | 1.839 | 1.449 to 2.264 |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | 0.143 | 0.08169 to 0.1962 |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | 0.1621 | 0.0853 to 0.239 |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | 0.1468 | 0.08232 to 0.2008 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | 0.1688 | 0.09796 to 0.2397 |
| HELIX_A_NoPMGate | E4_frobenius | 4 | 44.46 | 32.3 to 56.63 |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | 0.194 | 0.1028 to 0.2851 |
| HELIX_A_NoTTT | E1_mse | 4 | 12.31 | 8.899 to 15.91 |
| HELIX_A_NoTTT | E1_pcc | 4 | 0.1709 | 0.1012 to 0.2405 |
| HELIX_A_NoTTT | E1_program_feve | 4 | 0.1468 | 0.08512 to 0.2013 |
| HELIX_A_NoTTT | E1_within_mse | 4 | 7.875 | 4.117 to 12.33 |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | 0.2532 | 0.144 to 0.3924 |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.3024 | 0.2608 to 0.344 |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | 1.838 | 1.45 to 2.262 |
| HELIX_A_NoTTT | E3_covered_feve | 4 | 0.1436 | 0.08396 to 0.197 |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | 0.1641 | 0.08776 to 0.2405 |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | 0.1464 | 0.0836 to 0.2011 |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | 0.1709 | 0.1001 to 0.2416 |
| HELIX_A_NoTTT | E4_frobenius | 4 | 44.12 | 32.16 to 56.09 |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.1849 | 0.09021 to 0.28 |
| HELIX_A_SwappedZ | E1_mse | 4 | 12.29 | 8.88 to 15.9 |
| HELIX_A_SwappedZ | E1_pcc | 4 | 0.1699 | 0.1023 to 0.2375 |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 0.1382 | 0.08222 to 0.1843 |
| HELIX_A_SwappedZ | E1_within_mse | 4 | 7.894 | 4.118 to 12.39 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | 0.243 | 0.1413 to 0.3681 |
| HELIX_A_SwappedZ | E2_edge_r | 4 | 0.309 | 0.2644 to 0.3538 |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 1.835 | 1.449 to 2.262 |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | 0.1393 | 0.08448 to 0.1845 |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | 0.1619 | 0.08611 to 0.2377 |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | 0.1417 | 0.08371 to 0.1886 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | 0.1684 | 0.09829 to 0.2385 |
| HELIX_A_SwappedZ | E4_frobenius | 4 | 45.34 | 33.09 to 57.59 |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | 0.1924 | 0.1042 to 0.2806 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | 12.1 | 8.468 to 15.85 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.1622 | 0.09672 to 0.2277 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.1264 | 0.07254 to 0.1803 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | 7.903 | 4.149 to 12.39 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.2167 | 0.1163 to 0.3428 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.3012 | 0.2279 to 0.3646 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | 1.84 | 1.448 to 2.272 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | 0.1259 | 0.07358 to 0.1775 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | 0.1569 | 0.08363 to 0.2301 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | 0.1277 | 0.07317 to 0.1815 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | 0.1625 | 0.09574 to 0.2292 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | 45.8 | 33.47 to 58.14 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | 0.1523 | 0.07455 to 0.23 |
| HELIX_A_NoCrossGeneAttn | E1_mse | 4 | 12.78 | 9.106 to 16.98 |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 4 | 0.1022 | 0.06207 to 0.1499 |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 4 | 0.0009378 | 0.0008373 to 0.001038 |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 4 | 8.207 | 4.293 to 13.09 |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 4 | 0.002969 | 0.002233 to 0.003705 |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 4 | 0.1598 | 0.1408 to 0.1902 |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 4 | 1.897 | 1.493 to 2.321 |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 4 | 0.00118 | 0.0009881 to 0.001371 |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 4 | 0.09684 | 0.04639 to 0.1479 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 4 | 0.001167 | 0.0009722 to 0.001363 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 4 | 0.1024 | 0.05562 to 0.1492 |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 4 | 31.06 | 24.84 to 37.01 |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 4 | 0.1302 | 0.09697 to 0.1729 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 4 | -0.2368 | -0.7768 to 0.378 | 75% |
| CGL_Linear | E1_pcc | 4 | 0.04602 | -0.001785 to 0.09382 | 75% |
| CGL_Linear | E1_program_feve | 4 | -0.01765 | -0.09434 to 0.04317 | 50% |
| CGL_Linear | E1_within_mse | 4 | -0.1596 | -0.2814 to -0.03401 | 75% |
| CGL_Linear | E2_contrast_ratio | 4 | -0.1145 | -0.1848 to -0.04414 | 0% |
| CGL_Linear | E2_edge_r | 4 | 0.03858 | 0.02818 to 0.04898 | 100% |
| CGL_Linear | E2_edge_rmse | 4 | -0.02137 | -0.04766 to 0.008013 | 75% |
| CGL_Linear | E4_frobenius | 4 | -4.667 | -15.72 to 9.564 | 75% |
| CGL_Linear | E4_mantel_r | 4 | -0.04309 | -0.1119 to 0.02576 | 50% |
| StrongDecoupledRidge | E1_mse | 4 | -0.4876 | -1.149 to 0.2489 | 75% |
| StrongDecoupledRidge | E1_pcc | 4 | 0.08245 | 0.01682 to 0.1481 | 100% |
| StrongDecoupledRidge | E1_program_feve | 4 | 0.03637 | -0.06712 to 0.1265 | 75% |
| StrongDecoupledRidge | E1_within_mse | 4 | -0.4006 | -0.6458 to -0.1841 | 100% |
| StrongDecoupledRidge | E2_contrast_ratio | 4 | -0.2139 | -0.2876 to -0.1402 | 0% |
| StrongDecoupledRidge | E2_edge_r | 4 | 0.08791 | 0.06127 to 0.1088 | 100% |
| StrongDecoupledRidge | E2_edge_rmse | 4 | -0.08739 | -0.1285 to -0.04267 | 100% |
| StrongDecoupledRidge | E4_frobenius | 4 | -13.81 | -31.38 to 3.751 | 75% |
| StrongDecoupledRidge | E4_mantel_r | 4 | 0.03084 | -0.07115 to 0.1328 | 50% |
| MIST_Style_Transformer | E1_mse | 4 | 0.05801 | -0.05707 to 0.208 | 50% |
| MIST_Style_Transformer | E1_pcc | 4 | -0.001266 | -0.01731 to 0.01494 | 50% |
| MIST_Style_Transformer | E1_program_feve | 4 | -0.01364 | -0.05141 to 0.02367 | 50% |
| MIST_Style_Transformer | E1_within_mse | 4 | 0.003382 | -0.04881 to 0.04963 | 50% |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.003123 | -0.01904 to 0.0158 | 75% |
| MIST_Style_Transformer | E2_edge_r | 4 | -0.004829 | -0.05722 to 0.03833 | 50% |
| MIST_Style_Transformer | E2_edge_rmse | 4 | -0.004359 | -0.02152 to 0.01481 | 75% |
| MIST_Style_Transformer | E4_frobenius | 4 | 4.273 | 0.2027 to 9.308 | 25% |
| MIST_Style_Transformer | E4_mantel_r | 4 | -0.02252 | -0.1434 to 0.08499 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 0.06266 | -0.425 to 0.5503 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | 0.0006417 | -0.014 to 0.01222 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.02588 | 0.01272 to 0.03903 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | -0.04443 | -0.1107 to -0.001502 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.0764 | 0.03576 to 0.1365 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.02824 | -0.02964 to 0.08611 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | -0.0122 | -0.02674 to 0.002333 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | 0.02179 | 0.008771 to 0.03481 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | -0.005069 | -0.02249 to 0.01058 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | 0.02682 | 0.01073 to 0.04291 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | -0.004413 | -0.02269 to 0.01183 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | -0.5759 | -0.7008 to -0.4509 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | 0.1623 | 0.1086 to 0.2372 | 100% |
| DeepSpot_Style_SubSpot | E1_mse | 4 | -0.5663 | -1.072 to -0.07553 | 75% |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | -0.0005518 | -0.02908 to 0.03606 | 50% |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | -0.03513 | -0.09281 to 0.03231 | 25% |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | -0.02923 | -0.1217 to 0.03628 | 75% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.002228 | -0.05861 to 0.08299 | 25% |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | 0.002571 | -0.0369 to 0.05851 | 25% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 0.009965 | -0.003466 to 0.02548 | 25% |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 3.718 | -4.534 to 13.07 | 25% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | -0.07446 | -0.1528 to 0.003165 | 25% |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.1387 | 0.131 to 0.145 | 100% |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.09128 | 0.04323 to 0.1393 | 100% |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.1239 | 0.1098 to 0.1364 | 100% |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.0866 | 0.04444 to 0.1288 | 100% |
| HELIX_A_NoSheaf | E1_mse | 4 | -0.01563 | -0.06023 to 0.03041 | 50% |
| HELIX_A_NoSheaf | E1_pcc | 4 | -0.002232 | -0.01297 to 0.006324 | 50% |
| HELIX_A_NoSheaf | E1_program_feve | 4 | -0.01109 | -0.02567 to 0.003706 | 25% |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 0.03608 | -0.009174 to 0.1085 | 25% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.00204 | -0.01912 to 0.01813 | 75% |
| HELIX_A_NoSheaf | E2_edge_r | 4 | 0.002119 | -0.01958 to 0.02895 | 25% |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | -0.002818 | -0.01082 to 0.005182 | 50% |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | -0.01352 | -0.02942 to 0.002376 | 25% |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | -0.006826 | -0.01463 to -0.001798 | 0% |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | -0.01364 | -0.02952 to 0.002247 | 25% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | -0.006821 | -0.01418 to -0.00192 | 0% |
| HELIX_A_NoSheaf | E4_frobenius | 4 | -0.3144 | -0.619 to 0.184 | 75% |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | 0.005896 | -0.01105 to 0.02509 | 50% |
| HELIX_A_NoPMGate | E1_mse | 4 | -0.0609 | -0.08739 to -0.03203 | 100% |
| HELIX_A_NoPMGate | E1_pcc | 4 | 0.0001651 | -0.0007651 to 0.001233 | 75% |
| HELIX_A_NoPMGate | E1_program_feve | 4 | -0.01319 | -0.02173 to -0.004653 | 0% |
| HELIX_A_NoPMGate | E1_within_mse | 4 | 0.007894 | -0.002605 to 0.01993 | 50% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | -0.02551 | -0.04481 to -0.008078 | 0% |
| HELIX_A_NoPMGate | E2_edge_r | 4 | -0.000183 | -0.01299 to 0.01262 | 50% |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | -0.003171 | -0.01615 to 0.006055 | 50% |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | -0.002775 | -0.007715 to 0.002035 | 50% |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | -0.0003278 | -0.001805 to 0.001239 | 25% |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | -0.004248 | -0.009843 to 0.001288 | 25% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | -0.0004755 | -0.001623 to 0.001045 | 25% |
| HELIX_A_NoPMGate | E4_frobenius | 4 | 0.8783 | 0.6889 to 1.033 | 0% |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | -0.002557 | -0.0177 to 0.009821 | 50% |
| HELIX_A_NoTTT | E1_mse | 4 | -0.01168 | -0.03213 to 0.004561 | 75% |
| HELIX_A_NoTTT | E1_pcc | 4 | -0.0009749 | -0.004236 to 0.001501 | 25% |
| HELIX_A_NoTTT | E1_program_feve | 4 | -0.007394 | -0.01519 to 0.0003965 | 25% |
| HELIX_A_NoTTT | E1_within_mse | 4 | 0.01739 | -0.0003982 to 0.05193 | 50% |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | -0.007658 | -0.01686 to -0.001166 | 25% |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.006132 | -0.004212 to 0.01648 | 50% |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | -0.001591 | -0.007199 to 0.002893 | 50% |
| HELIX_A_NoTTT | E3_covered_feve | 4 | -0.003312 | -0.01018 to 0.001807 | 50% |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | -0.002335 | -0.005306 to 0.0001927 | 25% |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | -0.003839 | -0.01018 to 0.001854 | 50% |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | -0.002515 | -0.005348 to -0.0002546 | 25% |
| HELIX_A_NoTTT | E4_frobenius | 4 | 1.22 | 0.7898 to 1.514 | 0% |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.006566 | -0.004819 to 0.01677 | 75% |
| HELIX_A_SwappedZ | E1_mse | 4 | 0.007741 | -0.001769 to 0.01725 | 50% |
| HELIX_A_SwappedZ | E1_pcc | 4 | 1.089e-05 | -0.0001854 to 0.0002811 | 25% |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 0.001168 | -0.0001495 to 0.002707 | 75% |
| HELIX_A_SwappedZ | E1_within_mse | 4 | -0.001593 | -0.003806 to 0.0004143 | 50% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | 0.002538 | -0.001594 to 0.007991 | 75% |
| HELIX_A_SwappedZ | E2_edge_r | 4 | -0.0004659 | -0.001165 to 0.0002333 | 50% |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 0.0007636 | 7.06e-05 to 0.001457 | 25% |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | 0.0009283 | -0.0002713 to 0.002214 | 50% |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | -8.165e-05 | -0.0003572 to 0.0003101 | 25% |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | 0.0008757 | -0.0001411 to 0.00205 | 50% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | -3.954e-05 | -0.0002933 to 0.0002531 | 50% |
| HELIX_A_SwappedZ | E4_frobenius | 4 | 0.002423 | -0.001688 to 0.005759 | 25% |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | -0.000987 | -0.001844 to -0.0001295 | 25% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | 0.1926 | -0.04363 to 0.4288 | 50% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.007667 | -7.957e-05 to 0.01646 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.013 | 0.002141 to 0.02614 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | -0.01093 | -0.05094 to 0.01795 | 50% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.02878 | 0.02446 to 0.03338 | 100% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.007355 | -0.01313 to 0.03473 | 50% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | -0.00347 | -0.01361 to 0.006672 | 50% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | 0.01432 | 0.005023 to 0.02631 | 100% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | 0.004934 | -0.0008106 to 0.01337 | 75% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | 0.01485 | 0.005042 to 0.02637 | 100% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | 0.005899 | -0.0005191 to 0.01578 | 75% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | -0.4613 | -0.5442 to -0.3462 | 100% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | 0.03915 | -0.002176 to 0.08047 | 75% |
| HELIX_A_NoCrossGeneAttn | E1_mse | 4 | -0.4836 | -1.073 to -0.1696 | 100% |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 4 | 0.06764 | 0.02884 to 0.1157 | 100% |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 4 | 0.1384 | 0.08105 to 0.1861 | 100% |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 4 | -0.3147 | -0.6462 to -0.05558 | 100% |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 4 | 0.2425 | 0.1385 to 0.3731 | 100% |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 4 | 0.1487 | 0.1219 to 0.1756 | 100% |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 4 | -0.06034 | -0.08147 to -0.04297 | 100% |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 4 | 0.1391 | 0.08324 to 0.1858 | 100% |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 4 | 0.06496 | 0.03577 to 0.1148 | 100% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 4 | 0.1414 | 0.08265 to 0.1896 | 100% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 4 | 0.06596 | 0.03495 to 0.1111 | 100% |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 4 | 14.28 | 7.982 to 20.85 | 0% |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 4 | 0.0612 | -0.00251 to 0.1407 | 75% |

## Compute

| Fold | Arm | Parameters | Peak allocated bytes | Peak reserved bytes | Seconds |
|---|---|---:|---:|---:|---:|
| STNet-1 | CGL_Linear | — | — | — | 1.728 |
| STNet-1 | StrongDecoupledRidge | — | — | — | 2.183 |
| STNet-1 | MIST_Style_Transformer | 137864 | 88367616 | 134217728 | 29.66 |
| STNet-1 | TIGEM_Style_GAT_GeneFiLM | 97505 | 91942912 | 127926272 | 31.23 |
| STNet-1 | DeepSpot_Style_SubSpot | 227576 | 91128320 | 125829120 | 14.94 |
| STNet-1 | HELIX_A_Full | 318018 | 145030656 | 197132288 | 80.19 |
| STNet-1 | HELIX_A_NoSheaf | 303346 | 127479296 | 171966464 | 69.13 |
| STNet-1 | HELIX_A_NoPMGate | 318010 | 144878080 | 197132288 | 80.71 |
| STNet-1 | HELIX_A_NoTTT | 318018 | 145030656 | 199229440 | 79.78 |
| STNet-1 | HELIX_A_NoCovEdgeLoss | 318018 | 142887936 | 195035136 | 75.65 |
| STNet-1 | HELIX_A_NoCrossGeneAttn | 318018 | 144715264 | 197132288 | 76.4 |
| STNet-1 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-2 | CGL_Linear | — | — | — | 1.647 |
| STNet-2 | StrongDecoupledRidge | — | — | — | 2.224 |
| STNet-2 | MIST_Style_Transformer | 137864 | 90127872 | 119537664 | 25.41 |
| STNet-2 | TIGEM_Style_GAT_GeneFiLM | 97505 | 91939328 | 140509184 | 31.69 |
| STNet-2 | DeepSpot_Style_SubSpot | 227576 | 92479488 | 123731968 | 15.52 |
| STNet-2 | HELIX_A_Full | 318018 | 148110848 | 199229440 | 80.17 |
| STNet-2 | HELIX_A_NoSheaf | 303346 | 129099264 | 169869312 | 67.86 |
| STNet-2 | HELIX_A_NoPMGate | 318010 | 147954176 | 197132288 | 81.52 |
| STNet-2 | HELIX_A_NoTTT | 318018 | 148110848 | 197132288 | 80.24 |
| STNet-2 | HELIX_A_NoCovEdgeLoss | 318018 | 145938432 | 195035136 | 77.07 |
| STNet-2 | HELIX_A_NoCrossGeneAttn | 318018 | 147795456 | 197132288 | 76.6 |
| STNet-2 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-3 | CGL_Linear | — | — | — | 1.453 |
| STNet-3 | StrongDecoupledRidge | — | — | — | 1.98 |
| STNet-3 | MIST_Style_Transformer | 137864 | 86157824 | 130023424 | 24.65 |
| STNet-3 | TIGEM_Style_GAT_GeneFiLM | 97505 | 90109440 | 134217728 | 30.99 |
| STNet-3 | DeepSpot_Style_SubSpot | 227576 | 91892736 | 132120576 | 14.96 |
| STNet-3 | HELIX_A_Full | 318018 | 141835776 | 197132288 | 78.64 |
| STNet-3 | HELIX_A_NoSheaf | 303346 | 126143488 | 169869312 | 66.13 |
| STNet-3 | HELIX_A_NoPMGate | 318010 | 141684224 | 197132288 | 77.39 |
| STNet-3 | HELIX_A_NoTTT | 318018 | 141835776 | 197132288 | 77.78 |
| STNet-3 | HELIX_A_NoCovEdgeLoss | 318018 | 139699200 | 195035136 | 74.25 |
| STNet-3 | HELIX_A_NoCrossGeneAttn | 318018 | 141520384 | 197132288 | 75.8 |
| STNet-3 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-4 | CGL_Linear | — | — | — | 1.486 |
| STNet-4 | StrongDecoupledRidge | — | — | — | 1.876 |
| STNet-4 | MIST_Style_Transformer | 137864 | 106804736 | 148897792 | 25.99 |
| STNet-4 | TIGEM_Style_GAT_GeneFiLM | 97505 | 111510528 | 155189248 | 31.7 |
| STNet-4 | DeepSpot_Style_SubSpot | 227576 | 108070912 | 121634816 | 15.71 |
| STNet-4 | HELIX_A_Full | 318018 | 181789696 | 236978176 | 84.66 |
| STNet-4 | HELIX_A_NoSheaf | 303346 | 155970560 | 199229440 | 69.08 |
| STNet-4 | HELIX_A_NoPMGate | 318010 | 181544448 | 234881024 | 79.57 |
| STNet-4 | HELIX_A_NoTTT | 318018 | 181789696 | 236978176 | 81.35 |
| STNet-4 | HELIX_A_NoCovEdgeLoss | 318018 | 177971200 | 232783872 | 78.96 |
| STNet-4 | HELIX_A_NoCrossGeneAttn | 318018 | 181224960 | 236978176 | 77.79 |
| STNet-4 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-5 | CGL_Linear | — | — | — | 1.324 |
| STNet-5 | StrongDecoupledRidge | — | — | — | 1.839 |
| STNet-5 | MIST_Style_Transformer | 137864 | 96794624 | 132120576 | 26.49 |
| STNet-5 | TIGEM_Style_GAT_GeneFiLM | 97505 | 103273472 | 140509184 | 32.86 |
| STNet-5 | DeepSpot_Style_SubSpot | 227576 | 98228736 | 138412032 | 15.84 |
| STNet-5 | HELIX_A_Full | 318018 | 171372032 | 226492416 | 84.4 |
| STNet-5 | HELIX_A_NoSheaf | 303346 | 146368512 | 190840832 | 72.66 |
| STNet-5 | HELIX_A_NoPMGate | 318010 | 171125760 | 226492416 | 82.2 |
| STNet-5 | HELIX_A_NoTTT | 318018 | 171372032 | 226492416 | 83.99 |
| STNet-5 | HELIX_A_NoCovEdgeLoss | 318018 | 167547392 | 222298112 | 81.37 |
| STNet-5 | HELIX_A_NoCrossGeneAttn | 318018 | 170807296 | 224395264 | 79.75 |
| STNet-5 | HELIX_A_SwappedZ | — | — | — | — |
| HER2ST-frozen | CGL_Linear | — | — | — | 1.541 |
| HER2ST-frozen | StrongDecoupledRidge | — | — | — | 2.244 |
| HER2ST-frozen | MIST_Style_Transformer | 137864 | 104413696 | 125829120 | 31.66 |
| HER2ST-frozen | TIGEM_Style_GAT_GeneFiLM | 97505 | 110539264 | 127926272 | 39.64 |
| HER2ST-frozen | DeepSpot_Style_SubSpot | 227576 | 107212800 | 125829120 | 18.82 |
| HER2ST-frozen | HELIX_A_Full | 318018 | 181164032 | 243269632 | 98.38 |
| HER2ST-frozen | HELIX_A_NoSheaf | 303346 | 153673216 | 205520896 | 83.61 |
| HER2ST-frozen | HELIX_A_NoPMGate | 318010 | 180900352 | 243269632 | 99.4 |
| HER2ST-frozen | HELIX_A_NoTTT | 318018 | 181164032 | 243269632 | 102.5 |
| HER2ST-frozen | HELIX_A_NoCovEdgeLoss | 318018 | 177205248 | 239075328 | 95.64 |
| HER2ST-frozen | HELIX_A_NoCrossGeneAttn | 318018 | 180599296 | 243269632 | 95.83 |
| HER2ST-frozen | HELIX_A_SwappedZ | — | — | — | — |

## Sources

- Public donor reference. [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)
- Topology-informed gene conditioning. [TIGEM](https://arxiv.org/abs/2611.33792)
- Subspot sets and spatial context. [DeepSpot](https://github.com/ratschlab/he2st)
