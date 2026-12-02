# HELIX-A v3 showdown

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
| Gene episodes | One seeded 40/160 query/support split of the 200 seen genes per optimizer step. All seen genes enter the primary and structural losses. Open episodes use only public priors and detached programs, support weights and teacher weights. Open ablations share the Full seen fit. They decode the same seen predictions and use all 200 support genes at inference. |
| TIGEM protocol | Retains equal support/query CGL weighting. Unless --scrna-only is set, the 17 native-count ST features use training-patient-equal cross-covariance, recomputed from episode support during fitting and from all 200 seen genes for inference. Query rows have zero ST features. |
| Morphology | Frozen Kaiko CLS and row-major 14 x 14 FP16 tokens with QR projection (seed 419). Physical pixel 6-NN union with a 1.8-pitch local and global distance cap. Two facing rows by normal rank, four common tangential bins with fractional ties; 32 fixed random Fourier frequencies for squared MMD. |
| HELIX-A morphology | 64-wide DeepSets mean and population standard deviation (variance floor 1e-8), 64-wide CLS projection, and 128-wide GELU fusion. The base directly concatenates the fused spot and physical neighbor mean. The final sheaf residual projection starts at zero and the scalar residual multiplier at 1. |
| Adaptation | Whole-slide H&E initializer, 25% masked, visible-neighbor reconstruction of frozen token means. Two updates with step 0.5 and tether 0.1. Each member uses adaLN-Zero with a 64-wide linear map and GELU. A visible-only auxiliary reconstruction trains the reconstruction map. NoTTT disables the adaptation, uses zero slide code in transport and skips member modulation. |
| Diffusion | Two frozen-geometry residual steps with eight SO(8) fibers and the 2*d_max spectral bound. NoSheaf removes the complete sheaf, high-pass and global residual. NoPMGate removes explicit jump attenuation and retains learned morphology gating. |
| Seen and native readouts | Three decoupled local/level members (one in SingleHead) with standard PyTorch Linear initialization. The packed local and level maps use the concatenated member programs divided by the number of members. Native NB uses detached programs, softplus mean plus 1e-5 and softplus dispersion plus 0.05 on the seen panel. |
| Open transfer | L2-normalized public priors, equal mixture of shifted cosine and Gaussian RBF kernels with bandwidths 0.25, 1 and 4. Float64 KRR selects ridge 0.01, 0.1, 1, 10 or 100 by exact support-only LOO weight MSE. A 32-wide public projection and cosine attention (temperature 5) plus a width-48 hypernetwork are blended with KRR, starting with 0.05 semantic weight and 1e-3 hypernetwork output weight SD. KRR_Only has no learned open component. NoCrossGeneAttn uses a separate hypernetwork trained in the same episodes without KRR or attention. |
| Structural losses | Edge and fission log-correlation Frobenius terms each have weight 0.10. NoCovEdgeLoss disables these two terms. Program risk and Mantel loss each have weight 0.10. Program eligibility uses the training-patient-equal centered cross-half signal above 1e-4. The slide-specific denominator is floored at 0.01. An undefined target Mantel correlation contributes zero loss. |
| Optimization | 30 epochs per neural arm, AdamW lr=0.0015, weight decay 0.001. Two linear warmup epochs at 0.5 and 0.75 of base LR, then cosine decay to 7.5e-05. Norm cap 5 is applied independently to the seen, NB and open parameter groups. Each patient contributes one rotating slide per epoch. REx 0.05 on primary CGL. HELIX-A uses first-order TTT, NB and TTT auxiliary weights 0.10, open CGL 0.30 and open weight MSE 0.50. TIGEM teacher weight is 0.05. Closed-form CGL/strong ridge penalties are 0.3/0.1. |
| Parameter budget | The 600,000-parameter cap applies to gradient-trained neural models. At 200 genes the CGL and strong ridge arms have 563,800 and 615,000 closed-form readout coefficients, respectively. |
| Scoring | Equal slides within patient and equal patients within cohort. Top-8 program axes use training-patient mean fission log cross-covariance. E2 uses the top 15% of paired morphology jumps. E2_beta_cal averages the centered edge slope over halves and eligible genes. E2 RMSE has a nonnegative moment floor. E2 Pearson uses cross-half variance. Mantel r is Pearson over upper-triangular pairs with positive fission variance. |
| Uncertainty | 5,000 seed-419 patient bootstrap resamples. Paired differences are Full minus comparator. Wins use higher PCC/r/FEVE, smaller MSE/Frobenius, and smaller absolute distance to 1 for contrast ratio and beta calibration. Ties are reported separately. Undefined metrics are omitted with their effective n recorded. |
| Matched-input controls | MIST-style local/full-slide attention per protocol; TIGEM-style GATv2 and DeepSpot-style subspot sets adapted to frozen Kaiko inputs. Semantic kNN uses eight cosine neighbors and StrongDecoupledRidge seen predictions. |

## STNet

| Arm | Endpoint | Patients | Mean | 95% CI |
|---|---|---:|---:|---:|
| CGL_Linear | E1_mse | 23 | 10.23 | 8.891 to 11.7 |
| CGL_Linear | E1_pcc | 23 | 0.1161 | 0.08685 to 0.1494 |
| CGL_Linear | E1_program_feve | 23 | 0.03611 | -0.008863 to 0.08038 |
| CGL_Linear | E1_within_mse | 23 | 7.429 | 6.395 to 8.502 |
| CGL_Linear | E2_beta_cal | 23 | 0.4844 | 0.3672 to 0.6107 |
| CGL_Linear | E2_contrast_ratio | 23 | 0.4325 | 0.4083 to 0.4596 |
| CGL_Linear | E2_edge_r | 23 | 0.2281 | 0.1777 to 0.2819 |
| CGL_Linear | E2_edge_rmse | 23 | 1.691 | 1.588 to 1.802 |
| CGL_Linear | E4_frobenius | 23 | 78.48 | 71.78 to 85.15 |
| CGL_Linear | E4_mantel_r | 23 | 0.2498 | 0.2019 to 0.3026 |
| StrongDecoupledRidge | E1_mse | 23 | 10.39 | 9.038 to 11.93 |
| StrongDecoupledRidge | E1_pcc | 23 | 0.09728 | 0.06747 to 0.1303 |
| StrongDecoupledRidge | E1_program_feve | 23 | -0.03402 | -0.08979 to 0.02255 |
| StrongDecoupledRidge | E1_within_mse | 23 | 7.589 | 6.553 to 8.715 |
| StrongDecoupledRidge | E2_beta_cal | 23 | 0.3085 | 0.2179 to 0.4119 |
| StrongDecoupledRidge | E2_contrast_ratio | 23 | 0.5489 | 0.5106 to 0.5934 |
| StrongDecoupledRidge | E2_edge_r | 23 | 0.184 | 0.1346 to 0.2414 |
| StrongDecoupledRidge | E2_edge_rmse | 23 | 1.779 | 1.68 to 1.878 |
| StrongDecoupledRidge | E4_frobenius | 23 | 88.14 | 79.51 to 96.32 |
| StrongDecoupledRidge | E4_mantel_r | 23 | 0.2098 | 0.1565 to 0.2653 |
| MIST_Style_Transformer | E1_mse | 23 | 9.729 | 8.54 to 10.94 |
| MIST_Style_Transformer | E1_pcc | 23 | 0.1043 | 0.0682 to 0.1435 |
| MIST_Style_Transformer | E1_program_feve | 23 | 0.04309 | 0.02215 to 0.06407 |
| MIST_Style_Transformer | E1_within_mse | 23 | 7.379 | 6.31 to 8.429 |
| MIST_Style_Transformer | E2_beta_cal | 23 | 1.052 | 0.7353 to 1.371 |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | 0.2493 | 0.2111 to 0.289 |
| MIST_Style_Transformer | E2_edge_r | 23 | 0.2412 | 0.1747 to 0.3116 |
| MIST_Style_Transformer | E2_edge_rmse | 23 | 1.653 | 1.54 to 1.771 |
| MIST_Style_Transformer | E4_frobenius | 23 | 101.3 | 95.8 to 106.9 |
| MIST_Style_Transformer | E4_mantel_r | 23 | 0.2194 | 0.1771 to 0.2646 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | 10.63 | 9.357 to 11.95 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.08477 | 0.04587 to 0.1255 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | -0.01026 | -0.02091 to 0.0004764 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | 7.457 | 6.329 to 8.568 |
| TIGEM_Style_GAT_GeneFiLM | E2_beta_cal | 23 | 1.202 | 0.7207 to 1.712 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.1698 | 0.1375 to 0.203 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.2096 | 0.1433 to 0.2825 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | 1.667 | 1.547 to 1.789 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | -0.01373 | -0.07451 to 0.04725 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.07788 | 0.0397 to 0.1207 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | -0.004677 | -0.05648 to 0.04847 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.08093 | 0.04211 to 0.1236 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | 96.6 | 91.63 to 101.4 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | 0.003107 | -0.01529 to 0.02109 |
| DeepSpot_Style_SubSpot | E1_mse | 23 | 9.849 | 8.625 to 11.1 |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | 0.1184 | 0.08548 to 0.1566 |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | 0.07061 | 0.045 to 0.09728 |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 7.378 | 6.319 to 8.454 |
| DeepSpot_Style_SubSpot | E2_beta_cal | 23 | 0.9382 | 0.7028 to 1.188 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | 0.2741 | 0.2482 to 0.3002 |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | 0.2531 | 0.1925 to 0.319 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | 1.646 | 1.537 to 1.761 |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | 85.2 | 81.57 to 88.83 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | 0.2606 | 0.2169 to 0.3089 |
| Semantic_kNN_Impute | E3_covered_feve | 23 | -0.08872 | -0.2043 to 0.01262 |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | 0.08181 | 0.04644 to 0.1207 |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | -0.08576 | -0.1851 to 0.008994 |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | 0.08436 | 0.05116 to 0.1236 |
| HELIX_A_Full | E1_mse | 23 | 9.79 | 8.588 to 11.03 |
| HELIX_A_Full | E1_pcc | 23 | 0.1182 | 0.08557 to 0.1559 |
| HELIX_A_Full | E1_program_feve | 23 | 0.07189 | 0.05229 to 0.09225 |
| HELIX_A_Full | E1_within_mse | 23 | 7.382 | 6.303 to 8.49 |
| HELIX_A_Full | E2_beta_cal | 23 | 0.8991 | 0.6871 to 1.133 |
| HELIX_A_Full | E2_contrast_ratio | 23 | 0.2954 | 0.2707 to 0.3203 |
| HELIX_A_Full | E2_edge_r | 23 | 0.2737 | 0.2141 to 0.341 |
| HELIX_A_Full | E2_edge_rmse | 23 | 1.644 | 1.533 to 1.759 |
| HELIX_A_Full | E3_covered_feve | 23 | -0.02683 | -0.1202 to 0.0524 |
| HELIX_A_Full | E3_covered_pcc | 23 | 0.08645 | 0.05171 to 0.125 |
| HELIX_A_Full | E3_unseen_feve | 23 | -0.02126 | -0.104 to 0.05424 |
| HELIX_A_Full | E3_unseen_pcc | 23 | 0.08945 | 0.05531 to 0.1282 |
| HELIX_A_Full | E4_frobenius | 23 | 85.11 | 81.44 to 88.99 |
| HELIX_A_Full | E4_mantel_r | 23 | 0.294 | 0.2452 to 0.3448 |
| HELIX_A_SingleHead | E1_mse | 23 | 9.826 | 8.597 to 11.05 |
| HELIX_A_SingleHead | E1_pcc | 23 | 0.1165 | 0.08305 to 0.1541 |
| HELIX_A_SingleHead | E1_program_feve | 23 | 0.07237 | 0.05679 to 0.08906 |
| HELIX_A_SingleHead | E1_within_mse | 23 | 7.387 | 6.306 to 8.531 |
| HELIX_A_SingleHead | E2_beta_cal | 23 | 0.9169 | 0.6933 to 1.155 |
| HELIX_A_SingleHead | E2_contrast_ratio | 23 | 0.2903 | 0.2668 to 0.3156 |
| HELIX_A_SingleHead | E2_edge_r | 23 | 0.2721 | 0.2138 to 0.3364 |
| HELIX_A_SingleHead | E2_edge_rmse | 23 | 1.644 | 1.536 to 1.757 |
| HELIX_A_SingleHead | E3_covered_feve | 23 | -0.02588 | -0.1129 to 0.05113 |
| HELIX_A_SingleHead | E3_covered_pcc | 23 | 0.08551 | 0.05019 to 0.1264 |
| HELIX_A_SingleHead | E3_unseen_feve | 23 | -0.02009 | -0.09779 to 0.05196 |
| HELIX_A_SingleHead | E3_unseen_pcc | 23 | 0.0886 | 0.05442 to 0.1283 |
| HELIX_A_SingleHead | E4_frobenius | 23 | 85.28 | 81.38 to 89.16 |
| HELIX_A_SingleHead | E4_mantel_r | 23 | 0.2912 | 0.2432 to 0.3419 |
| HELIX_A_NoSheaf | E1_mse | 23 | 9.812 | 8.606 to 11.06 |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.1163 | 0.08333 to 0.1542 |
| HELIX_A_NoSheaf | E1_program_feve | 23 | 0.06494 | 0.0461 to 0.08403 |
| HELIX_A_NoSheaf | E1_within_mse | 23 | 7.387 | 6.296 to 8.487 |
| HELIX_A_NoSheaf | E2_beta_cal | 23 | 0.9616 | 0.7081 to 1.229 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.2682 | 0.2436 to 0.2935 |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.2504 | 0.1903 to 0.3168 |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | 1.651 | 1.538 to 1.768 |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | -0.02814 | -0.1207 to 0.04936 |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.08262 | 0.0471 to 0.1223 |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | -0.02317 | -0.1051 to 0.05049 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.08579 | 0.05152 to 0.1259 |
| HELIX_A_NoSheaf | E4_frobenius | 23 | 87.55 | 84.01 to 91.12 |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | 0.292 | 0.2435 to 0.3422 |
| HELIX_A_NoPMGate | E1_mse | 23 | 9.782 | 8.595 to 11.02 |
| HELIX_A_NoPMGate | E1_pcc | 23 | 0.1182 | 0.0857 to 0.1548 |
| HELIX_A_NoPMGate | E1_program_feve | 23 | 0.07024 | 0.0506 to 0.09022 |
| HELIX_A_NoPMGate | E1_within_mse | 23 | 7.382 | 6.327 to 8.461 |
| HELIX_A_NoPMGate | E2_beta_cal | 23 | 0.8919 | 0.6795 to 1.129 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | 0.2978 | 0.2725 to 0.3234 |
| HELIX_A_NoPMGate | E2_edge_r | 23 | 0.2717 | 0.2113 to 0.3396 |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | 1.644 | 1.534 to 1.755 |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | -0.02678 | -0.1162 to 0.05158 |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | 0.08644 | 0.05289 to 0.1248 |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | -0.02134 | -0.104 to 0.05074 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | 0.08941 | 0.05506 to 0.1277 |
| HELIX_A_NoPMGate | E4_frobenius | 23 | 85.36 | 81.68 to 89.06 |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | 0.2961 | 0.2501 to 0.3473 |
| HELIX_A_NoTTT | E1_mse | 23 | 9.816 | 8.633 to 11.06 |
| HELIX_A_NoTTT | E1_pcc | 23 | 0.1184 | 0.08474 to 0.1549 |
| HELIX_A_NoTTT | E1_program_feve | 23 | 0.06757 | 0.04679 to 0.08835 |
| HELIX_A_NoTTT | E1_within_mse | 23 | 7.387 | 6.329 to 8.453 |
| HELIX_A_NoTTT | E2_beta_cal | 23 | 0.9075 | 0.6985 to 1.135 |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | 0.2958 | 0.272 to 0.3211 |
| HELIX_A_NoTTT | E2_edge_r | 23 | 0.2771 | 0.2182 to 0.3423 |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | 1.645 | 1.537 to 1.759 |
| HELIX_A_NoTTT | E3_covered_feve | 23 | -0.02654 | -0.113 to 0.04897 |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | 0.08518 | 0.05038 to 0.1248 |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | -0.0223 | -0.1033 to 0.05124 |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 0.08786 | 0.05365 to 0.1284 |
| HELIX_A_NoTTT | E4_frobenius | 23 | 85.87 | 82.3 to 89.52 |
| HELIX_A_NoTTT | E4_mantel_r | 23 | 0.2946 | 0.2472 to 0.3463 |
| HELIX_A_SwappedZ | E1_mse | 23 | 9.79 | 8.586 to 11.06 |
| HELIX_A_SwappedZ | E1_pcc | 23 | 0.1182 | 0.08481 to 0.1545 |
| HELIX_A_SwappedZ | E1_program_feve | 23 | 0.07182 | 0.05182 to 0.09253 |
| HELIX_A_SwappedZ | E1_within_mse | 23 | 7.382 | 6.348 to 8.432 |
| HELIX_A_SwappedZ | E2_beta_cal | 23 | 0.8988 | 0.6924 to 1.13 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | 0.2954 | 0.2703 to 0.3207 |
| HELIX_A_SwappedZ | E2_edge_r | 23 | 0.2736 | 0.2164 to 0.3384 |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | 1.644 | 1.533 to 1.756 |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | -0.02682 | -0.1234 to 0.05342 |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | 0.08645 | 0.05213 to 0.1256 |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | -0.02125 | -0.1043 to 0.05532 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | 0.08944 | 0.05553 to 0.129 |
| HELIX_A_SwappedZ | E4_frobenius | 23 | 85.11 | 81.26 to 88.94 |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | 0.294 | 0.247 to 0.3443 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 9.787 | 8.595 to 11.05 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | 0.1177 | 0.08553 to 0.1542 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | 0.06753 | 0.04668 to 0.08864 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | 7.385 | 6.304 to 8.492 |
| HELIX_A_NoCovEdgeLoss | E2_beta_cal | 23 | 0.9321 | 0.7032 to 1.182 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | 0.2838 | 0.2598 to 0.3087 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.2684 | 0.2068 to 0.3328 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | 1.646 | 1.536 to 1.762 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | -0.0268 | -0.1197 to 0.04994 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.08593 | 0.05191 to 0.1253 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | -0.02117 | -0.1007 to 0.0496 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 0.08892 | 0.05451 to 0.128 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | 87.19 | 83.47 to 90.71 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | 0.2949 | 0.2487 to 0.3477 |
| HELIX_A_KRR_Only | E1_mse | 23 | 9.79 | 8.562 to 11 |
| HELIX_A_KRR_Only | E1_pcc | 23 | 0.1182 | 0.08585 to 0.157 |
| HELIX_A_KRR_Only | E1_program_feve | 23 | 0.07189 | 0.0525 to 0.09204 |
| HELIX_A_KRR_Only | E1_within_mse | 23 | 7.382 | 6.314 to 8.478 |
| HELIX_A_KRR_Only | E2_beta_cal | 23 | 0.8991 | 0.6993 to 1.129 |
| HELIX_A_KRR_Only | E2_contrast_ratio | 23 | 0.2954 | 0.271 to 0.3212 |
| HELIX_A_KRR_Only | E2_edge_r | 23 | 0.2737 | 0.2132 to 0.3409 |
| HELIX_A_KRR_Only | E2_edge_rmse | 23 | 1.644 | 1.538 to 1.756 |
| HELIX_A_KRR_Only | E3_covered_feve | 23 | -0.02702 | -0.1138 to 0.05386 |
| HELIX_A_KRR_Only | E3_covered_pcc | 23 | 0.08609 | 0.05128 to 0.1275 |
| HELIX_A_KRR_Only | E3_unseen_feve | 23 | -0.01815 | -0.09949 to 0.05326 |
| HELIX_A_KRR_Only | E3_unseen_pcc | 23 | 0.08914 | 0.05422 to 0.1283 |
| HELIX_A_KRR_Only | E4_frobenius | 23 | 85.11 | 81.35 to 88.76 |
| HELIX_A_KRR_Only | E4_mantel_r | 23 | 0.294 | 0.2461 to 0.3435 |
| HELIX_A_NoCrossGeneAttn | E1_mse | 23 | 9.79 | 8.589 to 11.04 |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 23 | 0.1182 | 0.08506 to 0.1557 |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 23 | 0.07189 | 0.05348 to 0.09202 |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 23 | 7.382 | 6.303 to 8.47 |
| HELIX_A_NoCrossGeneAttn | E2_beta_cal | 23 | 0.8991 | 0.6828 to 1.13 |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 23 | 0.2954 | 0.2707 to 0.3209 |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 23 | 0.2737 | 0.2139 to 0.3382 |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 23 | 1.644 | 1.539 to 1.758 |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 23 | -0.0328 | -0.1369 to 0.05137 |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 23 | 0.08589 | 0.05156 to 0.1275 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 23 | -0.0283 | -0.1178 to 0.04836 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 23 | 0.08876 | 0.05389 to 0.1289 |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 23 | 85.11 | 81.3 to 88.99 |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 23 | 0.294 | 0.2465 to 0.3452 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 23 | -0.4359 | -0.8624 to -0.1097 | 78% |
| CGL_Linear | E1_pcc | 23 | 0.002108 | -0.007274 to 0.01096 | 65% |
| CGL_Linear | E1_program_feve | 23 | 0.03577 | 0.005244 to 0.07047 | 65% |
| CGL_Linear | E1_within_mse | 23 | -0.04685 | -0.07901 to -0.01391 | 70% |
| CGL_Linear | E2_beta_cal | 23 | 0.4148 | 0.296 to 0.5426 | 74% |
| CGL_Linear | E2_contrast_ratio | 23 | -0.1371 | -0.1545 to -0.1208 | 0% |
| CGL_Linear | E2_edge_r | 23 | 0.04558 | 0.02744 to 0.06276 | 87% |
| CGL_Linear | E2_edge_rmse | 23 | -0.04734 | -0.0578 to -0.03694 | 96% |
| CGL_Linear | E4_frobenius | 23 | 6.623 | 0.4669 to 12.5 | 26% |
| CGL_Linear | E4_mantel_r | 23 | 0.04425 | 0.02549 to 0.06371 | 87% |
| StrongDecoupledRidge | E1_mse | 23 | -0.6048 | -1.079 to -0.2616 | 83% |
| StrongDecoupledRidge | E1_pcc | 23 | 0.02097 | 0.01004 to 0.03206 | 78% |
| StrongDecoupledRidge | E1_program_feve | 23 | 0.1059 | 0.06258 to 0.1535 | 83% |
| StrongDecoupledRidge | E1_within_mse | 23 | -0.2071 | -0.2585 to -0.1594 | 100% |
| StrongDecoupledRidge | E2_beta_cal | 23 | 0.5906 | 0.4561 to 0.7389 | 83% |
| StrongDecoupledRidge | E2_contrast_ratio | 23 | -0.2535 | -0.2887 to -0.2206 | 0% |
| StrongDecoupledRidge | E2_edge_r | 23 | 0.08969 | 0.06732 to 0.1131 | 96% |
| StrongDecoupledRidge | E2_edge_rmse | 23 | -0.135 | -0.1661 to -0.107 | 100% |
| StrongDecoupledRidge | E4_frobenius | 23 | -3.033 | -11.53 to 5.116 | 57% |
| StrongDecoupledRidge | E4_mantel_r | 23 | 0.08423 | 0.06028 to 0.1098 | 96% |
| MIST_Style_Transformer | E1_mse | 23 | 0.06115 | -0.06817 to 0.2048 | 43% |
| MIST_Style_Transformer | E1_pcc | 23 | 0.01392 | 0.003313 to 0.02643 | 78% |
| MIST_Style_Transformer | E1_program_feve | 23 | 0.0288 | 0.01031 to 0.04975 | 74% |
| MIST_Style_Transformer | E1_within_mse | 23 | 0.002374 | -0.02976 to 0.02957 | 39% |
| MIST_Style_Transformer | E2_beta_cal | 23 | -0.1532 | -0.3666 to 0.07263 | 39% |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | 0.04606 | 0.02139 to 0.07252 | 78% |
| MIST_Style_Transformer | E2_edge_r | 23 | 0.0325 | 0.01042 to 0.05816 | 74% |
| MIST_Style_Transformer | E2_edge_rmse | 23 | -0.009534 | -0.01818 to -0.001638 | 65% |
| MIST_Style_Transformer | E4_frobenius | 23 | -16.22 | -22.89 to -9.607 | 87% |
| MIST_Style_Transformer | E4_mantel_r | 23 | 0.07461 | 0.04812 to 0.1043 | 96% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | -0.8414 | -1.03 to -0.6547 | 96% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.03348 | 0.02279 to 0.04489 | 96% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | 0.08215 | 0.06062 to 0.1036 | 91% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | -0.07488 | -0.125 to -0.03081 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E2_beta_cal | 23 | -0.3028 | -0.7368 to 0.07745 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.1256 | 0.1023 to 0.1503 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.06404 | 0.03289 to 0.09837 | 87% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | -0.02267 | -0.03372 to -0.01159 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | -0.0131 | -0.06082 to 0.02514 | 52% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.008573 | 0.001594 to 0.0163 | 57% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | -0.01658 | -0.0603 to 0.01796 | 52% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.00852 | 0.001059 to 0.01669 | 57% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | -11.49 | -15.68 to -7.182 | 83% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | 0.2909 | 0.2392 to 0.343 | 100% |
| DeepSpot_Style_SubSpot | E1_mse | 23 | -0.05958 | -0.128 to 0.001995 | 52% |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | -0.0001049 | -0.003601 to 0.003226 | 48% |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | 0.001275 | -0.01145 to 0.01392 | 52% |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 0.003825 | -0.00638 to 0.01408 | 52% |
| DeepSpot_Style_SubSpot | E2_beta_cal | 23 | -0.03904 | -0.08617 to 0.01074 | 61% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | 0.02128 | 0.01548 to 0.02812 | 100% |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | 0.02053 | 0.01002 to 0.03227 | 74% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | -0.002451 | -0.006087 to 0.001125 | 65% |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | -0.09556 | -2.322 to 1.896 | 48% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | 0.03341 | 0.02059 to 0.04695 | 87% |
| Semantic_kNN_Impute | E3_covered_feve | 23 | 0.0619 | 0.02068 to 0.1078 | 70% |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | 0.004649 | -0.005715 to 0.01474 | 65% |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | 0.0645 | 0.026 to 0.1117 | 70% |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | 0.005088 | -0.005307 to 0.01429 | 61% |
| HELIX_A_SingleHead | E1_mse | 23 | -0.03608 | -0.09147 to 0.01505 | 52% |
| HELIX_A_SingleHead | E1_pcc | 23 | 0.001701 | -3.377e-05 to 0.003362 | 74% |
| HELIX_A_SingleHead | E1_program_feve | 23 | -0.0004821 | -0.007599 to 0.006717 | 52% |
| HELIX_A_SingleHead | E1_within_mse | 23 | -0.004781 | -0.01173 to 0.00206 | 70% |
| HELIX_A_SingleHead | E2_beta_cal | 23 | -0.01771 | -0.04655 to 0.008597 | 61% |
| HELIX_A_SingleHead | E2_contrast_ratio | 23 | 0.005069 | 0.001684 to 0.008681 | 74% |
| HELIX_A_SingleHead | E2_edge_r | 23 | 0.001605 | -0.01008 to 0.01105 | 61% |
| HELIX_A_SingleHead | E2_edge_rmse | 23 | -0.000513 | -0.003026 to 0.002196 | 61% |
| HELIX_A_SingleHead | E3_covered_feve | 23 | -0.0009463 | -0.009298 to 0.006194 | 61% |
| HELIX_A_SingleHead | E3_covered_pcc | 23 | 0.000944 | -0.0003779 to 0.002201 | 65% |
| HELIX_A_SingleHead | E3_unseen_feve | 23 | -0.001173 | -0.008727 to 0.005866 | 57% |
| HELIX_A_SingleHead | E3_unseen_pcc | 23 | 0.0008437 | -0.0005856 to 0.002303 | 65% |
| HELIX_A_SingleHead | E4_frobenius | 23 | -0.1738 | -1.405 to 1.04 | 52% |
| HELIX_A_SingleHead | E4_mantel_r | 23 | 0.002772 | -0.006029 to 0.0102 | 65% |
| HELIX_A_NoSheaf | E1_mse | 23 | -0.02256 | -0.05628 to 0.008975 | 57% |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.001941 | 4.086e-05 to 0.003828 | 74% |
| HELIX_A_NoSheaf | E1_program_feve | 23 | 0.006946 | 0.002046 to 0.01268 | 78% |
| HELIX_A_NoSheaf | E1_within_mse | 23 | -0.005325 | -0.01233 to 0.001019 | 65% |
| HELIX_A_NoSheaf | E2_beta_cal | 23 | -0.06249 | -0.1186 to -0.009345 | 61% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.0272 | 0.0234 to 0.03083 | 100% |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.02329 | 0.01431 to 0.03406 | 87% |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | -0.006916 | -0.01123 to -0.002773 | 74% |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | 0.001313 | -0.004659 to 0.006569 | 70% |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.003839 | 0.001515 to 0.006398 | 78% |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | 0.001906 | -0.003822 to 0.007521 | 61% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.003653 | 0.001221 to 0.006335 | 74% |
| HELIX_A_NoSheaf | E4_frobenius | 23 | -2.442 | -3.679 to -1.287 | 78% |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | 0.002017 | -0.008405 to 0.01105 | 61% |
| HELIX_A_NoPMGate | E1_mse | 23 | 0.00782 | -0.006447 to 0.02213 | 39% |
| HELIX_A_NoPMGate | E1_pcc | 23 | 2.388e-05 | -0.0004882 to 0.0004814 | 65% |
| HELIX_A_NoPMGate | E1_program_feve | 23 | 0.001646 | 0.0004657 to 0.002854 | 74% |
| HELIX_A_NoPMGate | E1_within_mse | 23 | -7.363e-05 | -0.003517 to 0.002845 | 43% |
| HELIX_A_NoPMGate | E2_beta_cal | 23 | 0.007226 | 0.001317 to 0.01329 | 74% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | -0.00243 | -0.003635 to -0.001359 | 13% |
| HELIX_A_NoPMGate | E2_edge_r | 23 | 0.001967 | -0.0008329 to 0.005478 | 70% |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | -0.0005957 | -0.001315 to 0.0001352 | 65% |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | -5.016e-05 | -0.001937 to 0.001533 | 52% |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | 1.807e-05 | -0.0006599 to 0.0006765 | 65% |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | 7.849e-05 | -0.001657 to 0.001669 | 52% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | 3.282e-05 | -0.0006321 to 0.0006653 | 61% |
| HELIX_A_NoPMGate | E4_frobenius | 23 | -0.2554 | -0.4595 to -0.06632 | 65% |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | -0.002132 | -0.005026 to -3.131e-05 | 52% |
| HELIX_A_NoTTT | E1_mse | 23 | -0.02587 | -0.04542 to -0.007259 | 70% |
| HELIX_A_NoTTT | E1_pcc | 23 | -0.0001989 | -0.00181 to 0.001399 | 61% |
| HELIX_A_NoTTT | E1_program_feve | 23 | 0.004318 | 0.0005489 to 0.008088 | 70% |
| HELIX_A_NoTTT | E1_within_mse | 23 | -0.004931 | -0.0126 to 0.001085 | 65% |
| HELIX_A_NoTTT | E2_beta_cal | 23 | -0.008336 | -0.026 to 0.01046 | 61% |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | -0.0004238 | -0.002699 to 0.001935 | 39% |
| HELIX_A_NoTTT | E2_edge_r | 23 | -0.00345 | -0.01155 to 0.003329 | 48% |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | -0.001508 | -0.003314 to 0.0001644 | 61% |
| HELIX_A_NoTTT | E3_covered_feve | 23 | -0.0002932 | -0.005187 to 0.004406 | 57% |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | 0.001272 | -0.0003467 to 0.003148 | 74% |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | 0.001036 | -0.003914 to 0.006705 | 57% |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 0.001584 | -8.599e-05 to 0.003539 | 70% |
| HELIX_A_NoTTT | E4_frobenius | 23 | -0.7594 | -1.481 to 0.02095 | 70% |
| HELIX_A_NoTTT | E4_mantel_r | 23 | -0.0006031 | -0.008626 to 0.006196 | 52% |
| HELIX_A_SwappedZ | E1_mse | 23 | 0.0001331 | -0.00118 to 0.001415 | 39% |
| HELIX_A_SwappedZ | E1_pcc | 23 | 2.65e-05 | 4.586e-07 to 5.246e-05 | 70% |
| HELIX_A_SwappedZ | E1_program_feve | 23 | 7.224e-05 | -1.42e-05 to 0.0001698 | 57% |
| HELIX_A_SwappedZ | E1_within_mse | 23 | -8.951e-07 | -6.88e-05 to 8.668e-05 | 57% |
| HELIX_A_SwappedZ | E2_beta_cal | 23 | 0.0003342 | -0.0003157 to 0.001033 | 65% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | -5.689e-06 | -4.343e-05 to 2.98e-05 | 43% |
| HELIX_A_SwappedZ | E2_edge_r | 23 | 6.342e-05 | -0.0001413 to 0.0002798 | 52% |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | -2.465e-05 | -6.639e-05 to 1.687e-05 | 61% |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | -9.781e-06 | -6.348e-05 to 3.959e-05 | 52% |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | 6.277e-06 | -7.032e-06 to 2.163e-05 | 52% |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | -1.026e-05 | -5.918e-05 to 3.534e-05 | 57% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | 4.402e-06 | -8.172e-06 to 1.882e-05 | 43% |
| HELIX_A_SwappedZ | E4_frobenius | 23 | -0.001424 | -0.008788 to 0.005032 | 48% |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | 2.343e-05 | -4.908e-05 to 0.0001095 | 52% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 0.002943 | -0.02943 to 0.03635 | 52% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | 0.0005056 | -0.001013 to 0.001988 | 57% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | 0.00436 | 0.001327 to 0.007521 | 52% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | -0.003003 | -0.01387 to 0.004372 | 48% |
| HELIX_A_NoCovEdgeLoss | E2_beta_cal | 23 | -0.03299 | -0.06396 to -0.003862 | 57% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | 0.01161 | 0.008997 to 0.01436 | 96% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.005247 | -0.0008124 to 0.01128 | 70% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | -0.002519 | -0.005115 to -0.0003777 | 65% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | -3.128e-05 | -0.006161 to 0.004911 | 61% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.0005232 | -0.0009612 to 0.002024 | 57% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | -8.924e-05 | -0.005792 to 0.004586 | 61% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 0.0005236 | -0.001021 to 0.002107 | 52% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | -2.079 | -3.009 to -1.221 | 83% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | -0.0008765 | -0.009099 to 0.004902 | 70% |
| HELIX_A_KRR_Only | E1_mse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_pcc | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_program_feve | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_within_mse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_beta_cal | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_contrast_ratio | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_edge_r | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_edge_rmse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E3_covered_feve | 23 | 0.0001953 | -0.005511 to 0.00483 | 52% |
| HELIX_A_KRR_Only | E3_covered_pcc | 23 | 0.0003616 | -0.0004271 to 0.001111 | 65% |
| HELIX_A_KRR_Only | E3_unseen_feve | 23 | -0.003113 | -0.008796 to 0.0014 | 52% |
| HELIX_A_KRR_Only | E3_unseen_pcc | 23 | 0.000304 | -0.0004787 to 0.001036 | 61% |
| HELIX_A_KRR_Only | E4_frobenius | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E4_mantel_r | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_mse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_beta_cal | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 23 | 0.005972 | -0.005796 to 0.02413 | 57% |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 23 | 0.0005667 | -0.001026 to 0.002287 | 52% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 23 | 0.007041 | -0.003238 to 0.02202 | 57% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 23 | 0.0006857 | -0.000743 to 0.002179 | 52% |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 23 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 23 | 0 | 0 to 0 | 0% |

## HER2ST A1–D1

| Arm | Endpoint | Patients | Mean | 95% CI |
|---|---|---:|---:|---:|
| CGL_Linear | E1_mse | 4 | 12.53 | 8.844 to 16.78 |
| CGL_Linear | E1_pcc | 4 | 0.1239 | 0.1039 to 0.1438 |
| CGL_Linear | E1_program_feve | 4 | 0.157 | 0.1305 to 0.1842 |
| CGL_Linear | E1_within_mse | 4 | 8.052 | 4.28 to 12.69 |
| CGL_Linear | E2_beta_cal | 4 | 0.6162 | 0.4728 to 0.7595 |
| CGL_Linear | E2_contrast_ratio | 4 | 0.36 | 0.2744 to 0.4456 |
| CGL_Linear | E2_edge_r | 4 | 0.2699 | 0.2188 to 0.328 |
| CGL_Linear | E2_edge_rmse | 4 | 1.858 | 1.483 to 2.284 |
| CGL_Linear | E4_frobenius | 4 | 50.01 | 43.94 to 56.08 |
| CGL_Linear | E4_mantel_r | 4 | 0.2345 | 0.2006 to 0.2716 |
| StrongDecoupledRidge | E1_mse | 4 | 12.78 | 9.011 to 17.2 |
| StrongDecoupledRidge | E1_pcc | 4 | 0.08743 | 0.08306 to 0.09273 |
| StrongDecoupledRidge | E1_program_feve | 4 | 0.103 | 0.06054 to 0.149 |
| StrongDecoupledRidge | E1_within_mse | 4 | 8.293 | 4.458 to 13.09 |
| StrongDecoupledRidge | E2_beta_cal | 4 | 0.3767 | 0.3123 to 0.4798 |
| StrongDecoupledRidge | E2_contrast_ratio | 4 | 0.4594 | 0.3665 to 0.5523 |
| StrongDecoupledRidge | E2_edge_r | 4 | 0.2206 | 0.1567 to 0.2725 |
| StrongDecoupledRidge | E2_edge_rmse | 4 | 1.924 | 1.529 to 2.361 |
| StrongDecoupledRidge | E4_frobenius | 4 | 59.16 | 52.12 to 66.35 |
| StrongDecoupledRidge | E4_mantel_r | 4 | 0.1606 | 0.1466 to 0.1777 |
| MIST_Style_Transformer | E1_mse | 4 | 12.29 | 8.798 to 15.9 |
| MIST_Style_Transformer | E1_pcc | 4 | 0.1701 | 0.1257 to 0.2146 |
| MIST_Style_Transformer | E1_program_feve | 4 | 0.1583 | 0.1104 to 0.2096 |
| MIST_Style_Transformer | E1_within_mse | 4 | 7.901 | 4.147 to 12.41 |
| MIST_Style_Transformer | E2_beta_cal | 4 | 1.461 | 0.9993 to 1.947 |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.2525 | 0.1524 to 0.3526 |
| MIST_Style_Transformer | E2_edge_r | 4 | 0.3069 | 0.2487 to 0.3464 |
| MIST_Style_Transformer | E2_edge_rmse | 4 | 1.836 | 1.433 to 2.272 |
| MIST_Style_Transformer | E4_frobenius | 4 | 42.42 | 31.51 to 51.17 |
| MIST_Style_Transformer | E4_mantel_r | 4 | 0.2132 | 0.151 to 0.2754 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 12.23 | 8.422 to 16.05 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | 0.1718 | 0.09767 to 0.2459 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.1146 | 0.06675 to 0.158 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | 7.918 | 4.127 to 12.45 |
| TIGEM_Style_GAT_GeneFiLM | E2_beta_cal | 4 | 1.81 | 1.217 to 2.403 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.1626 | 0.09797 to 0.2304 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.2751 | 0.2639 to 0.29 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | 1.851 | 1.453 to 2.273 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | 0.119 | 0.07389 to 0.1586 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | 0.1689 | 0.08666 to 0.2511 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | 0.1161 | 0.06852 to 0.1591 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | 0.174 | 0.0978 to 0.2501 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | 45.9 | 33.56 to 58.25 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | -0.01952 | -0.04405 to 0.00231 |
| DeepSpot_Style_SubSpot | E1_mse | 4 | 12.78 | 9.484 to 16.55 |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | 0.1764 | 0.1333 to 0.2345 |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | 0.1837 | 0.1476 to 0.2212 |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | 7.911 | 4.1 to 12.51 |
| DeepSpot_Style_SubSpot | E2_beta_cal | 4 | 1.41 | 1.053 to 1.766 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.2428 | 0.1822 to 0.3035 |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | 0.3233 | 0.3024 to 0.3418 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 1.822 | 1.43 to 2.252 |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 39.8 | 32.56 to 47.03 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | 0.2704 | 0.214 to 0.34 |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.001534 | -0.04601 to 0.04133 |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.07052 | 0.04264 to 0.09841 |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.01866 | -0.02619 to 0.05531 |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.08176 | 0.05373 to 0.1098 |
| HELIX_A_Full | E1_mse | 4 | 12.75 | 9.579 to 16.33 |
| HELIX_A_Full | E1_pcc | 4 | 0.1541 | 0.1192 to 0.2082 |
| HELIX_A_Full | E1_program_feve | 4 | 0.1392 | 0.07895 to 0.199 |
| HELIX_A_Full | E1_within_mse | 4 | 8.003 | 4.144 to 12.72 |
| HELIX_A_Full | E2_beta_cal | 4 | 1.263 | 0.9248 to 1.601 |
| HELIX_A_Full | E2_contrast_ratio | 4 | 0.259 | 0.1985 to 0.3191 |
| HELIX_A_Full | E2_edge_r | 4 | 0.2926 | 0.2616 to 0.3315 |
| HELIX_A_Full | E2_edge_rmse | 4 | 1.829 | 1.438 to 2.261 |
| HELIX_A_Full | E3_covered_feve | 4 | 0.08204 | 0.06311 to 0.103 |
| HELIX_A_Full | E3_covered_pcc | 4 | 0.1312 | 0.07381 to 0.202 |
| HELIX_A_Full | E3_unseen_feve | 4 | 0.08109 | 0.05889 to 0.09983 |
| HELIX_A_Full | E3_unseen_pcc | 4 | 0.1357 | 0.08322 to 0.2038 |
| HELIX_A_Full | E4_frobenius | 4 | 45.47 | 38.01 to 52.93 |
| HELIX_A_Full | E4_mantel_r | 4 | 0.2719 | 0.2138 to 0.3435 |
| HELIX_A_SingleHead | E1_mse | 4 | 12.89 | 9.757 to 16.54 |
| HELIX_A_SingleHead | E1_pcc | 4 | 0.1511 | 0.119 to 0.2054 |
| HELIX_A_SingleHead | E1_program_feve | 4 | 0.1409 | 0.07195 to 0.2024 |
| HELIX_A_SingleHead | E1_within_mse | 4 | 8.016 | 4.145 to 12.76 |
| HELIX_A_SingleHead | E2_beta_cal | 4 | 1.239 | 0.9016 to 1.577 |
| HELIX_A_SingleHead | E2_contrast_ratio | 4 | 0.2643 | 0.2024 to 0.3255 |
| HELIX_A_SingleHead | E2_edge_r | 4 | 0.2872 | 0.245 to 0.3327 |
| HELIX_A_SingleHead | E2_edge_rmse | 4 | 1.828 | 1.435 to 2.261 |
| HELIX_A_SingleHead | E3_covered_feve | 4 | 0.07991 | 0.06141 to 0.09972 |
| HELIX_A_SingleHead | E3_covered_pcc | 4 | 0.1277 | 0.06975 to 0.2004 |
| HELIX_A_SingleHead | E3_unseen_feve | 4 | 0.07909 | 0.0577 to 0.1005 |
| HELIX_A_SingleHead | E3_unseen_pcc | 4 | 0.1324 | 0.08361 to 0.2023 |
| HELIX_A_SingleHead | E4_frobenius | 4 | 44.15 | 36.03 to 52.27 |
| HELIX_A_SingleHead | E4_mantel_r | 4 | 0.2808 | 0.2136 to 0.3681 |
| HELIX_A_NoSheaf | E1_mse | 4 | 12.83 | 9.794 to 16.28 |
| HELIX_A_NoSheaf | E1_pcc | 4 | 0.1617 | 0.1197 to 0.2188 |
| HELIX_A_NoSheaf | E1_program_feve | 4 | 0.1507 | 0.09774 to 0.2082 |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 7.975 | 4.128 to 12.65 |
| HELIX_A_NoSheaf | E2_beta_cal | 4 | 1.326 | 1.089 to 1.562 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.2452 | 0.188 to 0.2983 |
| HELIX_A_NoSheaf | E2_edge_r | 4 | 0.2941 | 0.2477 to 0.3405 |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | 1.828 | 1.43 to 2.266 |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | 0.08771 | 0.06233 to 0.1092 |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | 0.137 | 0.07612 to 0.2069 |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | 0.08592 | 0.05689 to 0.106 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | 0.1409 | 0.08364 to 0.2086 |
| HELIX_A_NoSheaf | E4_frobenius | 4 | 44.64 | 36.02 to 53.27 |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | 0.2798 | 0.2234 to 0.3513 |
| HELIX_A_NoPMGate | E1_mse | 4 | 12.77 | 9.623 to 16.33 |
| HELIX_A_NoPMGate | E1_pcc | 4 | 0.1559 | 0.121 to 0.211 |
| HELIX_A_NoPMGate | E1_program_feve | 4 | 0.1395 | 0.08045 to 0.1971 |
| HELIX_A_NoPMGate | E1_within_mse | 4 | 8 | 4.141 to 12.71 |
| HELIX_A_NoPMGate | E2_beta_cal | 4 | 1.296 | 0.9676 to 1.624 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | 0.2601 | 0.1993 to 0.3206 |
| HELIX_A_NoPMGate | E2_edge_r | 4 | 0.2991 | 0.2673 to 0.3381 |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | 1.828 | 1.437 to 2.259 |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | 0.08294 | 0.06489 to 0.1043 |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | 0.1328 | 0.07405 to 0.2037 |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | 0.08244 | 0.06086 to 0.1015 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | 0.1378 | 0.0849 to 0.2065 |
| HELIX_A_NoPMGate | E4_frobenius | 4 | 45.15 | 37.15 to 53.16 |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | 0.2676 | 0.2056 to 0.3433 |
| HELIX_A_NoTTT | E1_mse | 4 | 12.85 | 9.758 to 16.37 |
| HELIX_A_NoTTT | E1_pcc | 4 | 0.1547 | 0.1197 to 0.2103 |
| HELIX_A_NoTTT | E1_program_feve | 4 | 0.1374 | 0.07183 to 0.2029 |
| HELIX_A_NoTTT | E1_within_mse | 4 | 8.004 | 4.139 to 12.73 |
| HELIX_A_NoTTT | E2_beta_cal | 4 | 1.263 | 0.9326 to 1.594 |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | 0.262 | 0.1991 to 0.3249 |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.2921 | 0.261 to 0.3339 |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | 1.828 | 1.438 to 2.26 |
| HELIX_A_NoTTT | E3_covered_feve | 4 | 0.08707 | 0.06562 to 0.1085 |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | 0.1325 | 0.07543 to 0.2066 |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | 0.08567 | 0.06162 to 0.1092 |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | 0.1371 | 0.08431 to 0.2083 |
| HELIX_A_NoTTT | E4_frobenius | 4 | 45.66 | 38.02 to 53.29 |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.2693 | 0.2111 to 0.3454 |
| HELIX_A_SwappedZ | E1_mse | 4 | 12.75 | 9.58 to 16.33 |
| HELIX_A_SwappedZ | E1_pcc | 4 | 0.1542 | 0.1193 to 0.2082 |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 0.1392 | 0.07891 to 0.1989 |
| HELIX_A_SwappedZ | E1_within_mse | 4 | 8.003 | 4.144 to 12.72 |
| HELIX_A_SwappedZ | E2_beta_cal | 4 | 1.265 | 0.9248 to 1.605 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | 0.259 | 0.1985 to 0.3191 |
| HELIX_A_SwappedZ | E2_edge_r | 4 | 0.2932 | 0.2628 to 0.3317 |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 1.829 | 1.438 to 2.261 |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | 0.08212 | 0.0632 to 0.1031 |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | 0.1312 | 0.07384 to 0.2021 |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | 0.08117 | 0.05897 to 0.09994 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | 0.1357 | 0.08328 to 0.204 |
| HELIX_A_SwappedZ | E4_frobenius | 4 | 45.49 | 38.03 to 52.94 |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | 0.2719 | 0.2137 to 0.3435 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | 12.81 | 9.636 to 16.36 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.1513 | 0.1163 to 0.2121 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.1327 | 0.06382 to 0.1939 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | 8.012 | 4.141 to 12.75 |
| HELIX_A_NoCovEdgeLoss | E2_beta_cal | 4 | 1.324 | 0.9904 to 1.658 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.2532 | 0.1933 to 0.3115 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.2908 | 0.2589 to 0.3329 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | 1.83 | 1.437 to 2.261 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | 0.08245 | 0.0625 to 0.1049 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | 0.1314 | 0.07067 to 0.2107 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | 0.08249 | 0.05938 to 0.1056 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | 0.1375 | 0.08441 to 0.2149 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | 47.02 | 39.34 to 54.7 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | 0.2842 | 0.2271 to 0.3579 |
| HELIX_A_KRR_Only | E1_mse | 4 | 12.75 | 9.579 to 16.33 |
| HELIX_A_KRR_Only | E1_pcc | 4 | 0.1541 | 0.1192 to 0.2082 |
| HELIX_A_KRR_Only | E1_program_feve | 4 | 0.1392 | 0.07895 to 0.199 |
| HELIX_A_KRR_Only | E1_within_mse | 4 | 8.003 | 4.144 to 12.72 |
| HELIX_A_KRR_Only | E2_beta_cal | 4 | 1.263 | 0.9248 to 1.601 |
| HELIX_A_KRR_Only | E2_contrast_ratio | 4 | 0.259 | 0.1985 to 0.3191 |
| HELIX_A_KRR_Only | E2_edge_r | 4 | 0.2926 | 0.2616 to 0.3315 |
| HELIX_A_KRR_Only | E2_edge_rmse | 4 | 1.829 | 1.438 to 2.261 |
| HELIX_A_KRR_Only | E3_covered_feve | 4 | 0.08127 | 0.06231 to 0.1033 |
| HELIX_A_KRR_Only | E3_covered_pcc | 4 | 0.132 | 0.07408 to 0.2031 |
| HELIX_A_KRR_Only | E3_unseen_feve | 4 | 0.07948 | 0.058 to 0.09869 |
| HELIX_A_KRR_Only | E3_unseen_pcc | 4 | 0.1363 | 0.08341 to 0.2047 |
| HELIX_A_KRR_Only | E4_frobenius | 4 | 45.47 | 38.01 to 52.93 |
| HELIX_A_KRR_Only | E4_mantel_r | 4 | 0.2719 | 0.2138 to 0.3435 |
| HELIX_A_NoCrossGeneAttn | E1_mse | 4 | 12.75 | 9.579 to 16.33 |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 4 | 0.1541 | 0.1192 to 0.2082 |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 4 | 0.1392 | 0.07895 to 0.199 |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 4 | 8.003 | 4.144 to 12.72 |
| HELIX_A_NoCrossGeneAttn | E2_beta_cal | 4 | 1.263 | 0.9248 to 1.601 |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 4 | 0.259 | 0.1985 to 0.3191 |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 4 | 0.2926 | 0.2616 to 0.3315 |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 4 | 1.829 | 1.438 to 2.261 |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 4 | 0.08377 | 0.06511 to 0.1024 |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 4 | 0.1366 | 0.09222 to 0.1972 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 4 | 0.08136 | 0.06109 to 0.1009 |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 4 | 0.139 | 0.09528 to 0.2038 |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 4 | 45.47 | 38.01 to 52.93 |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 4 | 0.2719 | 0.2138 to 0.3435 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 4 | 0.2183 | -0.4843 to 1.413 | 75% |
| CGL_Linear | E1_pcc | 4 | 0.03028 | -0.006075 to 0.07509 | 75% |
| CGL_Linear | E1_program_feve | 4 | -0.01781 | -0.0795 to 0.06004 | 25% |
| CGL_Linear | E1_within_mse | 4 | -0.04863 | -0.1414 to 0.05213 | 75% |
| CGL_Linear | E2_beta_cal | 4 | 0.6467 | 0.4519 to 0.8515 | 50% |
| CGL_Linear | E2_contrast_ratio | 4 | -0.101 | -0.1346 to -0.07547 | 0% |
| CGL_Linear | E2_edge_r | 4 | 0.0227 | -0.05682 to 0.07193 | 75% |
| CGL_Linear | E2_edge_rmse | 4 | -0.02863 | -0.04817 to -0.01505 | 100% |
| CGL_Linear | E4_frobenius | 4 | -4.539 | -12.63 to 1.724 | 75% |
| CGL_Linear | E4_mantel_r | 4 | 0.03743 | -0.01765 to 0.09252 | 50% |
| StrongDecoupledRidge | E1_mse | 4 | -0.03245 | -0.8453 to 1.25 | 75% |
| StrongDecoupledRidge | E1_pcc | 4 | 0.06671 | 0.0306 to 0.1218 | 100% |
| StrongDecoupledRidge | E1_program_feve | 4 | 0.03622 | -0.02301 to 0.1099 | 75% |
| StrongDecoupledRidge | E1_within_mse | 4 | -0.2897 | -0.3859 to -0.1934 | 100% |
| StrongDecoupledRidge | E2_beta_cal | 4 | 0.8862 | 0.5866 to 1.205 | 75% |
| StrongDecoupledRidge | E2_contrast_ratio | 4 | -0.2004 | -0.2415 to -0.1642 | 0% |
| StrongDecoupledRidge | E2_edge_r | 4 | 0.07202 | 0.007562 to 0.128 | 75% |
| StrongDecoupledRidge | E2_edge_rmse | 4 | -0.09466 | -0.1161 to -0.0713 | 100% |
| StrongDecoupledRidge | E4_frobenius | 4 | -13.69 | -26.46 to -0.912 | 75% |
| StrongDecoupledRidge | E4_mantel_r | 4 | 0.1114 | 0.04999 to 0.1877 | 100% |
| MIST_Style_Transformer | E1_mse | 4 | 0.4662 | -0.01055 to 1.036 | 25% |
| MIST_Style_Transformer | E1_pcc | 4 | -0.01599 | -0.05697 to 0.009159 | 50% |
| MIST_Style_Transformer | E1_program_feve | 4 | -0.01913 | -0.08003 to 0.02928 | 50% |
| MIST_Style_Transformer | E1_within_mse | 4 | 0.1027 | -0.01655 to 0.3168 | 50% |
| MIST_Style_Transformer | E2_beta_cal | 4 | -0.1986 | -0.5165 to 0.09382 | 75% |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.006491 | -0.06745 to 0.0652 | 75% |
| MIST_Style_Transformer | E2_edge_r | 4 | -0.01428 | -0.06208 to 0.03352 | 50% |
| MIST_Style_Transformer | E2_edge_rmse | 4 | -0.007484 | -0.02271 to 0.008742 | 75% |
| MIST_Style_Transformer | E4_frobenius | 4 | 3.054 | -2.474 to 8.582 | 50% |
| MIST_Style_Transformer | E4_mantel_r | 4 | 0.05874 | 0.01656 to 0.09692 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 0.5172 | -0.1532 to 1.319 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | -0.01763 | -0.06415 to 0.02785 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.02463 | -0.06695 to 0.09795 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | 0.08518 | -0.03244 to 0.2709 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E2_beta_cal | 4 | -0.5472 | -0.8215 to -0.1761 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.09644 | 0.04924 to 0.1436 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.01753 | -0.0127 to 0.06528 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | -0.02169 | -0.05059 to -0.003045 | 75% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | -0.03694 | -0.07691 to -0.007635 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | -0.03771 | -0.06424 to -0.01119 | 0% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | -0.03505 | -0.07524 to -0.008923 | 0% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | -0.03832 | -0.06205 to -0.01459 | 0% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | -0.4318 | -9.681 to 6.268 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | 0.2915 | 0.2241 to 0.3589 | 100% |
| DeepSpot_Style_SubSpot | E1_mse | 4 | -0.02624 | -0.223 to 0.1484 | 50% |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | -0.02223 | -0.03668 to -0.00778 | 0% |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | -0.0445 | -0.06885 to -0.02252 | 0% |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | 0.09283 | 0.02148 to 0.2059 | 0% |
| DeepSpot_Style_SubSpot | E2_beta_cal | 4 | -0.1467 | -0.248 to -0.04549 | 50% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.01617 | -0.002457 to 0.03479 | 75% |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | -0.0307 | -0.05457 to -0.004595 | 25% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 0.00732 | -4.928e-05 to 0.01335 | 25% |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 5.672 | 3.544 to 7.8 | 0% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | 0.001576 | -0.009473 to 0.01081 | 75% |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.08051 | 0.04351 to 0.1168 | 100% |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.06065 | 0.0186 to 0.1104 | 100% |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.06243 | 0.02925 to 0.09083 | 100% |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.05389 | 0.02216 to 0.09866 | 100% |
| HELIX_A_SingleHead | E1_mse | 4 | -0.1362 | -0.2105 to -0.03713 | 75% |
| HELIX_A_SingleHead | E1_pcc | 4 | 0.003083 | -0.0004313 to 0.006627 | 75% |
| HELIX_A_SingleHead | E1_program_feve | 4 | -0.001706 | -0.008733 to 0.007006 | 25% |
| HELIX_A_SingleHead | E1_within_mse | 4 | -0.01243 | -0.03776 to 0.003316 | 50% |
| HELIX_A_SingleHead | E2_beta_cal | 4 | 0.02383 | 0.009113 to 0.03855 | 50% |
| HELIX_A_SingleHead | E2_contrast_ratio | 4 | -0.005281 | -0.007434 to -0.003233 | 0% |
| HELIX_A_SingleHead | E2_edge_r | 4 | 0.005433 | -0.003098 to 0.0206 | 25% |
| HELIX_A_SingleHead | E2_edge_rmse | 4 | 0.001168 | -0.002501 to 0.004416 | 25% |
| HELIX_A_SingleHead | E3_covered_feve | 4 | 0.00213 | -0.001479 to 0.007675 | 50% |
| HELIX_A_SingleHead | E3_covered_pcc | 4 | 0.003503 | -0.0005661 to 0.008955 | 75% |
| HELIX_A_SingleHead | E3_unseen_feve | 4 | 0.002002 | -0.001571 to 0.007776 | 50% |
| HELIX_A_SingleHead | E3_unseen_pcc | 4 | 0.003259 | -0.0003925 to 0.00863 | 75% |
| HELIX_A_SingleHead | E4_frobenius | 4 | 1.321 | 0.09569 to 2.79 | 25% |
| HELIX_A_SingleHead | E4_mantel_r | 4 | -0.008808 | -0.02329 to 0.005674 | 50% |
| HELIX_A_NoSheaf | E1_mse | 4 | -0.08153 | -0.267 to 0.05947 | 50% |
| HELIX_A_NoSheaf | E1_pcc | 4 | -0.007528 | -0.01375 to -0.0005528 | 25% |
| HELIX_A_NoSheaf | E1_program_feve | 4 | -0.01148 | -0.01821 to -0.002013 | 25% |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 0.0286 | 0.002282 to 0.06754 | 25% |
| HELIX_A_NoSheaf | E2_beta_cal | 4 | -0.06277 | -0.2104 to 0.07774 | 50% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.01381 | 0.006029 to 0.02651 | 100% |
| HELIX_A_NoSheaf | E2_edge_r | 4 | -0.001471 | -0.02545 to 0.01988 | 75% |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | 0.001288 | -0.005633 to 0.008006 | 50% |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | -0.005667 | -0.01161 to 0.0007735 | 25% |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | -0.005842 | -0.01194 to -0.0006442 | 25% |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | -0.004828 | -0.01117 to 0.002 | 25% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | -0.005277 | -0.01061 to -0.0004239 | 25% |
| HELIX_A_NoSheaf | E4_frobenius | 4 | 0.8259 | -0.7725 to 2.395 | 25% |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | -0.007812 | -0.01087 to -0.004967 | 0% |
| HELIX_A_NoPMGate | E1_mse | 4 | -0.01701 | -0.05705 to 0.01208 | 75% |
| HELIX_A_NoPMGate | E1_pcc | 4 | -0.001764 | -0.002934 to -0.0001807 | 25% |
| HELIX_A_NoPMGate | E1_program_feve | 4 | -0.0002836 | -0.001495 to 0.001935 | 25% |
| HELIX_A_NoPMGate | E1_within_mse | 4 | 0.003873 | 0.001486 to 0.006151 | 0% |
| HELIX_A_NoPMGate | E2_beta_cal | 4 | -0.03284 | -0.04987 to -0.01772 | 75% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | -0.00107 | -0.001816 to -0.0004475 | 0% |
| HELIX_A_NoPMGate | E2_edge_r | 4 | -0.006516 | -0.007359 to -0.005673 | 0% |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | 0.00139 | 0.0009258 to 0.001853 | 0% |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | -0.0008932 | -0.002631 to 0.001266 | 25% |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | -0.001665 | -0.003095 to -0.0002348 | 25% |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | -0.001351 | -0.002661 to 0.0003869 | 25% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | -0.002118 | -0.003292 to -0.0005077 | 25% |
| HELIX_A_NoPMGate | E4_frobenius | 4 | 0.3178 | -0.2545 to 0.9403 | 25% |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | 0.004382 | 0.0002624 to 0.008156 | 75% |
| HELIX_A_NoTTT | E1_mse | 4 | -0.1001 | -0.1909 to -0.02094 | 100% |
| HELIX_A_NoTTT | E1_pcc | 4 | -0.0005747 | -0.003037 to 0.002256 | 25% |
| HELIX_A_NoTTT | E1_program_feve | 4 | 0.001856 | -0.003829 to 0.007126 | 75% |
| HELIX_A_NoTTT | E1_within_mse | 4 | -0.0004761 | -0.008129 to 0.005726 | 25% |
| HELIX_A_NoTTT | E2_beta_cal | 4 | -0.0005075 | -0.02449 to 0.02348 | 50% |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | -0.003003 | -0.008761 to 0.001186 | 50% |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.0005023 | -0.001966 to 0.002861 | 50% |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | 0.0007742 | -0.0007317 to 0.002138 | 25% |
| HELIX_A_NoTTT | E3_covered_feve | 4 | -0.005031 | -0.01136 to 0.0002907 | 25% |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | -0.001345 | -0.004889 to 0.002199 | 50% |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | -0.004583 | -0.01004 to 0.0002253 | 25% |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | -0.001467 | -0.005364 to 0.002429 | 50% |
| HELIX_A_NoTTT | E4_frobenius | 4 | -0.1882 | -0.5845 to 0.2179 | 75% |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.002662 | -0.003911 to 0.009234 | 50% |
| HELIX_A_SwappedZ | E1_mse | 4 | -0.0008476 | -0.0024 to 0.0007049 | 50% |
| HELIX_A_SwappedZ | E1_pcc | 4 | -2.469e-05 | -9.366e-05 to 4.427e-05 | 50% |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 2.128e-05 | -8.899e-05 to 0.0001315 | 50% |
| HELIX_A_SwappedZ | E1_within_mse | 4 | 6.797e-05 | -0.0001226 to 0.0002586 | 50% |
| HELIX_A_SwappedZ | E2_beta_cal | 4 | -0.00218 | -0.006921 to 0.002222 | 50% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | -1.272e-05 | -9.174e-05 to 8.877e-05 | 25% |
| HELIX_A_SwappedZ | E2_edge_r | 4 | -0.0005392 | -0.001116 to 3.761e-05 | 50% |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 0.0001225 | 5.45e-05 to 0.0002041 | 0% |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | -7.903e-05 | -0.0001031 to -4.494e-05 | 0% |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | -7.228e-05 | -0.0001109 to -3.361e-05 | 0% |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | -8.308e-05 | -0.0001162 to -4.784e-05 | 0% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | -9.277e-05 | -0.0001615 to -4.217e-05 | 0% |
| HELIX_A_SwappedZ | E4_frobenius | 4 | -0.01508 | -0.03363 to -0.001066 | 100% |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | 7.72e-05 | -0.0001698 to 0.0003242 | 50% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | -0.05572 | -0.08028 to -0.03116 | 100% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.002845 | -0.00395 to 0.009554 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.006489 | -0.0007803 to 0.0154 | 50% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | -0.008983 | -0.02913 to 0.008372 | 75% |
| HELIX_A_NoCovEdgeLoss | E2_beta_cal | 4 | -0.06134 | -0.08734 to -0.03535 | 75% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.005842 | 0.003715 to 0.008462 | 100% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.001789 | -0.0007077 to 0.004286 | 75% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | -0.0006363 | -0.001892 to 0.0003836 | 75% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | -0.0004108 | -0.004226 to 0.005105 | 25% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | -0.0002789 | -0.008386 to 0.007488 | 50% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | -0.001397 | -0.00577 to 0.004526 | 25% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | -0.001863 | -0.0111 to 0.006704 | 25% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | -1.551 | -2.396 to -0.7074 | 100% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | -0.01225 | -0.01445 to -0.009586 | 0% |
| HELIX_A_KRR_Only | E1_mse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_pcc | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_program_feve | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E1_within_mse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_beta_cal | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_contrast_ratio | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_edge_r | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E2_edge_rmse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E3_covered_feve | 4 | 0.0007696 | -0.0003118 to 0.002533 | 50% |
| HELIX_A_KRR_Only | E3_covered_pcc | 4 | -0.0007949 | -0.00138 to -0.000191 | 25% |
| HELIX_A_KRR_Only | E3_unseen_feve | 4 | 0.00161 | 3.615e-05 to 0.00372 | 75% |
| HELIX_A_KRR_Only | E3_unseen_pcc | 4 | -0.000659 | -0.001121 to -0.0001965 | 25% |
| HELIX_A_KRR_Only | E4_frobenius | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_KRR_Only | E4_mantel_r | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_mse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_pcc | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_program_feve | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E1_within_mse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_beta_cal | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_contrast_ratio | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_edge_r | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E2_edge_rmse | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E3_covered_feve | 4 | -0.001726 | -0.01158 to 0.005601 | 50% |
| HELIX_A_NoCrossGeneAttn | E3_covered_pcc | 4 | -0.00544 | -0.02576 to 0.005865 | 75% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_feve | 4 | -0.0002692 | -0.007215 to 0.005898 | 50% |
| HELIX_A_NoCrossGeneAttn | E3_unseen_pcc | 4 | -0.003368 | -0.01926 to 0.005873 | 75% |
| HELIX_A_NoCrossGeneAttn | E4_frobenius | 4 | 0 | 0 to 0 | 0% |
| HELIX_A_NoCrossGeneAttn | E4_mantel_r | 4 | 0 | 0 to 0 | 0% |

## Compute

| Fold | Arm | Parameters | Peak allocated bytes | Peak reserved bytes | Seconds |
|---|---|---:|---:|---:|---:|
| STNet-1 | CGL_Linear | — | — | — | 1.875 |
| STNet-1 | StrongDecoupledRidge | — | — | — | 2.373 |
| STNet-1 | MIST_Style_Transformer | 137864 | 86858752 | 111149056 | 33.26 |
| STNet-1 | TIGEM_Style_GAT_GeneFiLM | 97505 | 90909696 | 136314880 | 32.13 |
| STNet-1 | DeepSpot_Style_SubSpot | 227576 | 91705344 | 117440512 | 15.21 |
| STNet-1 | HELIX_A_KRR_Only | 467131 | — | — | — |
| STNet-1 | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| STNet-1 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-1 | HELIX_A_Full | 492093 | 150155776 | 199229440 | 70.76 |
| STNet-1 | HELIX_A_SingleHead | 325741 | 141917696 | 180355072 | 60.36 |
| STNet-1 | HELIX_A_NoSheaf | 360346 | 125463040 | 165675008 | 50.26 |
| STNet-1 | HELIX_A_NoPMGate | 492085 | 149267456 | 197132288 | 68.17 |
| STNet-1 | HELIX_A_NoTTT | 456173 | 143878144 | 190840832 | 57.71 |
| STNet-1 | HELIX_A_NoCovEdgeLoss | 492093 | 148435968 | 197132288 | 65.95 |
| STNet-2 | CGL_Linear | — | — | — | 1.576 |
| STNet-2 | StrongDecoupledRidge | — | — | — | 2.036 |
| STNet-2 | MIST_Style_Transformer | 137864 | 89670144 | 119537664 | 25.67 |
| STNet-2 | TIGEM_Style_GAT_GeneFiLM | 97505 | 92126720 | 106954752 | 31.84 |
| STNet-2 | DeepSpot_Style_SubSpot | 227576 | 92803072 | 123731968 | 15.23 |
| STNet-2 | HELIX_A_KRR_Only | 467131 | — | — | — |
| STNet-2 | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| STNet-2 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-2 | HELIX_A_Full | 492093 | 152549888 | 201326592 | 69 |
| STNet-2 | HELIX_A_SingleHead | 325741 | 143408128 | 188743680 | 60.71 |
| STNet-2 | HELIX_A_NoSheaf | 360346 | 127605248 | 165675008 | 51.35 |
| STNet-2 | HELIX_A_NoPMGate | 492085 | 151651328 | 199229440 | 66.35 |
| STNet-2 | HELIX_A_NoTTT | 456173 | 146310656 | 192937984 | 55.5 |
| STNet-2 | HELIX_A_NoCovEdgeLoss | 492093 | 150819840 | 197132288 | 65.74 |
| STNet-3 | CGL_Linear | — | — | — | 1.272 |
| STNet-3 | StrongDecoupledRidge | — | — | — | 1.879 |
| STNet-3 | MIST_Style_Transformer | 137864 | 86374400 | 104857600 | 23.82 |
| STNet-3 | TIGEM_Style_GAT_GeneFiLM | 97505 | 91328512 | 106954752 | 29.95 |
| STNet-3 | DeepSpot_Style_SubSpot | 227576 | 90790400 | 125829120 | 14.51 |
| STNet-3 | HELIX_A_KRR_Only | 467131 | — | — | — |
| STNet-3 | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| STNet-3 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-3 | HELIX_A_Full | 492093 | 148542464 | 199229440 | 68.84 |
| STNet-3 | HELIX_A_SingleHead | 325741 | 140866048 | 188743680 | 60.99 |
| STNet-3 | HELIX_A_NoSheaf | 360346 | 125156352 | 163577856 | 49.9 |
| STNet-3 | HELIX_A_NoPMGate | 492085 | 147662336 | 197132288 | 66.41 |
| STNet-3 | HELIX_A_NoTTT | 456173 | 142346752 | 190840832 | 55.51 |
| STNet-3 | HELIX_A_NoCovEdgeLoss | 492093 | 146830848 | 195035136 | 65.31 |
| STNet-4 | CGL_Linear | — | — | — | 1.394 |
| STNet-4 | StrongDecoupledRidge | — | — | — | 1.931 |
| STNet-4 | MIST_Style_Transformer | 137864 | 106763776 | 136314880 | 25.47 |
| STNet-4 | TIGEM_Style_GAT_GeneFiLM | 97505 | 113817600 | 142606336 | 32.07 |
| STNet-4 | DeepSpot_Style_SubSpot | 227576 | 108471296 | 142606336 | 15.24 |
| STNet-4 | HELIX_A_KRR_Only | 467131 | — | — | — |
| STNet-4 | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| STNet-4 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-4 | HELIX_A_Full | 492093 | 190100480 | 243269632 | 73.03 |
| STNet-4 | HELIX_A_SingleHead | 325741 | 178865152 | 224395264 | 62.96 |
| STNet-4 | HELIX_A_NoSheaf | 360346 | 151643648 | 176160768 | 53.4 |
| STNet-4 | HELIX_A_NoPMGate | 492085 | 188971008 | 241172480 | 69.1 |
| STNet-4 | HELIX_A_NoTTT | 456173 | 182063104 | 232783872 | 56.42 |
| STNet-4 | HELIX_A_NoCovEdgeLoss | 492093 | 187287040 | 239075328 | 67.97 |
| STNet-5 | CGL_Linear | — | — | — | 1.479 |
| STNet-5 | StrongDecoupledRidge | — | — | — | 2.103 |
| STNet-5 | MIST_Style_Transformer | 137864 | 97401344 | 119537664 | 26.93 |
| STNet-5 | TIGEM_Style_GAT_GeneFiLM | 97505 | 104114176 | 125829120 | 33.18 |
| STNet-5 | DeepSpot_Style_SubSpot | 227576 | 99079680 | 119537664 | 15.8 |
| STNet-5 | HELIX_A_KRR_Only | 467131 | — | — | — |
| STNet-5 | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| STNet-5 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-5 | HELIX_A_Full | 492093 | 177445888 | 213909504 | 71.61 |
| STNet-5 | HELIX_A_SingleHead | 325741 | 167897088 | 213909504 | 62.65 |
| STNet-5 | HELIX_A_NoSheaf | 360346 | 140255744 | 169869312 | 53.03 |
| STNet-5 | HELIX_A_NoPMGate | 492085 | 176356864 | 211812352 | 68.53 |
| STNet-5 | HELIX_A_NoTTT | 456173 | 169484288 | 203423744 | 57.24 |
| STNet-5 | HELIX_A_NoCovEdgeLoss | 492093 | 174658560 | 209715200 | 68.93 |
| HER2ST-frozen | CGL_Linear | — | — | — | 1.73 |
| HER2ST-frozen | StrongDecoupledRidge | — | — | — | 2.371 |
| HER2ST-frozen | MIST_Style_Transformer | 137864 | 104910336 | 127926272 | 31.22 |
| HER2ST-frozen | TIGEM_Style_GAT_GeneFiLM | 97505 | 110858240 | 134217728 | 40.17 |
| HER2ST-frozen | DeepSpot_Style_SubSpot | 227576 | 105528832 | 127926272 | 18.72 |
| HER2ST-frozen | HELIX_A_KRR_Only | 467131 | — | — | — |
| HER2ST-frozen | HELIX_A_NoCrossGeneAttn | 489980 | — | — | — |
| HER2ST-frozen | HELIX_A_SwappedZ | — | — | — | — |
| HER2ST-frozen | HELIX_A_Full | 492093 | 186704384 | 241172480 | 86.77 |
| HER2ST-frozen | HELIX_A_SingleHead | 325741 | 176489984 | 230686720 | 76.08 |
| HER2ST-frozen | HELIX_A_NoSheaf | 360346 | 149376512 | 195035136 | 64.79 |
| HER2ST-frozen | HELIX_A_NoPMGate | 492085 | 185580032 | 241172480 | 83.79 |
| HER2ST-frozen | HELIX_A_NoTTT | 456173 | 178301952 | 211812352 | 69.53 |
| HER2ST-frozen | HELIX_A_NoCovEdgeLoss | 492093 | 183971328 | 239075328 | 83.97 |

## Sources

- Public donor reference. [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)
- Topology-informed gene conditioning. [TIGEM](https://arxiv.org/abs/2611.33792)
- Subspot sets and spatial context. [DeepSpot](https://github.com/ratschlab/he2st)
