# HELIX-A showdown

Mode **all-folds** · NVIDIA GeForce RTX 4060 Laptop GPU

## Assumptions & Choices

| Item | Choice |
|---|---|
| Cohort and split | STNet five patient folds, seed 42. HER2ST A1–D1 assessed once with the model refitted on all STNet patients; no external recalibration. |
| Top-250 / holdouts | Train-only raw mean ranks on the common assayed inventory. 200 seen and 50 unseen; exact proportional quota by rank quintile and PBMC coverage, stable SHA-256 order (seed 419). The holdout is fold-specific. Panel ranking reads candidate-gene training counts; held genes supply no downstream fitted ST features or targets. |
| Exposure | One million times counts divided by the observed seen-gene total for the measured log1p_CPM target. Missing assay genes stay masked. HER2ST scoring uses matching seen genes available in each assay; prediction uses H&E and fitted priors. |
| Fission | Poisson 40/40/20 thinning; independent 20% seen exposure pilot with a fold-fixed depth pseudocount. Cross-products target the conditional expected half-assay log response. Native-count ST priors are unbiased cross-covariances under Poisson sampling. Pearson, FEVE, correlations and contrast are plug-in ratios; log half-assay and measured full log1p_CPM have distinct noise regimes. |
| Reference | GSE96583 batch 2, eight public donors with equal donor weights, singlets, eight cell types x two conditions, 0.5% detection coverage. Residual 32-axis SVD fitted against 768 fixed public-only anchor genes; public prefix/family features and any supplied GMT channels. |
| Public-only run | GEO + public symbol family/GMT where supplied; 17 native-count ST descriptors for seen genes only. Use --scrna-only for the PBMC-only comparison. |
| ST prior and episoding | Train-patient equal cross-covariance at native scale. Recompute support-only semantic projections at every step; 40 simulated unseen genes get zero ST prior. Support and query carry equal CGL weight. Full 200 seen counts determine log exposure consistently across arms. |
| Morphology | Frozen Kaiko CLS and row-major 14 x 14 FP16 tokens with QR projection (seed 419). Physical pixel 6-NN union with a 1.8-pitch local and global distance cap. Two facing rows by normal rank, four common tangential bins with fractional ties; 32 fixed random Fourier frequencies for squared MMD. |
| Adaptation | Whole-slide H&E initializer, 25% masked, visible-neighbor reconstruction of frozen token means. Two updates with step 0.5, tether 0.1, rank-8 FiLM, first-order training. A visible-only auxiliary reconstruction trains the decoder through first-order updates. |
| Diffusion | Two frozen-geometry residual steps, eight SO(8) fibers, one incidence per physical edge. NoPMGate removes the explicit jump attenuation while retaining learned morphology gating. |
| Readouts | Shared morphology gate with separate log1p_CPM and native-count coefficients from the prior hypernetwork. Slide level and centered within-slide log scores are additive. Positive native means and gene-specific dispersions enter the NB likelihood. |
| Optimization | 18 fixed epochs per neural arm, AdamW lr=0.0015, decay=0.001, norm cap 5; each patient contributes one rotating slide per epoch. REx 0.05 on CGL, native NB 0.10, edge 0.10, covariance 0.10, TTT auxiliary 0.10, TIGEM teacher 0.05. Matched fixed budgets; CGL/strong Ridge penalties 0.3/0.1. No held-patient early stopping. |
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
| MIST_Style_Transformer | E1_mse | 23 | 9.868 | 8.59 to 11.22 |
| MIST_Style_Transformer | E1_pcc | 23 | 0.1082 | 0.07382 to 0.1453 |
| MIST_Style_Transformer | E1_program_feve | 23 | 0.04794 | 0.03018 to 0.06601 |
| MIST_Style_Transformer | E1_within_mse | 23 | 7.374 | 6.31 to 8.432 |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | 0.2353 | 0.1994 to 0.2722 |
| MIST_Style_Transformer | E2_edge_r | 23 | 0.2286 | 0.1616 to 0.3012 |
| MIST_Style_Transformer | E2_edge_rmse | 23 | 1.652 | 1.539 to 1.767 |
| MIST_Style_Transformer | E4_frobenius | 23 | 105.6 | 99.01 to 112.6 |
| MIST_Style_Transformer | E4_mantel_r | 23 | 0.2122 | 0.1688 to 0.2588 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | 11.12 | 9.729 to 12.55 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.08054 | 0.04212 to 0.1211 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | -0.007537 | -0.02028 to 0.003149 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | 7.476 | 6.338 to 8.613 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.1477 | 0.1128 to 0.1845 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.195 | 0.1294 to 0.2638 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | 1.671 | 1.552 to 1.792 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | -0.01848 | -0.09504 to 0.04772 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.07298 | 0.03513 to 0.1168 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | -0.01106 | -0.07759 to 0.04984 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.0763 | 0.03794 to 0.1197 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | 95.74 | 90.99 to 100.4 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | -0.004667 | -0.02601 to 0.01963 |
| DeepSpot_Style_SubSpot | E1_mse | 23 | 10.3 | 9.194 to 11.42 |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | 0.1145 | 0.08115 to 0.153 |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | 0.07744 | 0.05091 to 0.1042 |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 7.392 | 6.334 to 8.48 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | 0.2725 | 0.2449 to 0.3011 |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | 0.2548 | 0.1931 to 0.3222 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | 1.646 | 1.537 to 1.761 |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | 84.85 | 81.63 to 88.43 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | 0.256 | 0.2144 to 0.302 |
| Semantic_kNN_Impute | E3_covered_feve | 23 | -0.08872 | -0.2043 to 0.01262 |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | 0.08181 | 0.04644 to 0.1207 |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | -0.08576 | -0.1851 to 0.008994 |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | 0.08436 | 0.05116 to 0.1236 |
| HELIX_A_Full | E1_mse | 23 | 10.72 | 9.327 to 12.23 |
| HELIX_A_Full | E1_pcc | 23 | 0.08579 | 0.05081 to 0.1268 |
| HELIX_A_Full | E1_program_feve | 23 | -0.006876 | -0.015 to 0.001469 |
| HELIX_A_Full | E1_within_mse | 23 | 7.434 | 6.328 to 8.574 |
| HELIX_A_Full | E2_contrast_ratio | 23 | 0.2167 | 0.1775 to 0.2605 |
| HELIX_A_Full | E2_edge_r | 23 | 0.2304 | 0.1636 to 0.3001 |
| HELIX_A_Full | E2_edge_rmse | 23 | 1.66 | 1.547 to 1.777 |
| HELIX_A_Full | E3_covered_feve | 23 | 0.01279 | -0.05033 to 0.071 |
| HELIX_A_Full | E3_covered_pcc | 23 | 0.08042 | 0.04596 to 0.1202 |
| HELIX_A_Full | E3_unseen_feve | 23 | 0.012 | -0.04725 to 0.06955 |
| HELIX_A_Full | E3_unseen_pcc | 23 | 0.08339 | 0.04846 to 0.1231 |
| HELIX_A_Full | E4_frobenius | 23 | 92.96 | 88.56 to 97.17 |
| HELIX_A_Full | E4_mantel_r | 23 | 0.05526 | 0.04144 to 0.06953 |
| HELIX_A_NoSheaf | E1_mse | 23 | 10.74 | 9.314 to 12.24 |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.0841 | 0.0485 to 0.1254 |
| HELIX_A_NoSheaf | E1_program_feve | 23 | -0.005695 | -0.01355 to 0.002186 |
| HELIX_A_NoSheaf | E1_within_mse | 23 | 7.438 | 6.308 to 8.567 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.2046 | 0.1671 to 0.2439 |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.2192 | 0.153 to 0.2923 |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | 1.661 | 1.548 to 1.779 |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | 0.01517 | -0.04291 to 0.0703 |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.07826 | 0.04328 to 0.1181 |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | 0.0149 | -0.03931 to 0.06788 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.08138 | 0.04633 to 0.1209 |
| HELIX_A_NoSheaf | E4_frobenius | 23 | 92.62 | 88.01 to 96.93 |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | 0.05585 | 0.04159 to 0.06944 |
| HELIX_A_NoPMGate | E1_mse | 23 | 10.71 | 9.323 to 12.16 |
| HELIX_A_NoPMGate | E1_pcc | 23 | 0.08603 | 0.05039 to 0.1263 |
| HELIX_A_NoPMGate | E1_program_feve | 23 | -0.007391 | -0.01548 to 0.0008414 |
| HELIX_A_NoPMGate | E1_within_mse | 23 | 7.433 | 6.348 to 8.55 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | 0.2175 | 0.1786 to 0.2614 |
| HELIX_A_NoPMGate | E2_edge_r | 23 | 0.2335 | 0.1686 to 0.304 |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | 1.66 | 1.55 to 1.771 |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | 0.01102 | -0.05103 to 0.07054 |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | 0.08082 | 0.04527 to 0.1199 |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | 0.009893 | -0.05017 to 0.06602 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | 0.08377 | 0.04856 to 0.124 |
| HELIX_A_NoPMGate | E4_frobenius | 23 | 92.9 | 88.18 to 97.21 |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | 0.05761 | 0.04369 to 0.0719 |
| HELIX_A_NoTTT | E1_mse | 23 | 10.7 | 9.336 to 12.17 |
| HELIX_A_NoTTT | E1_pcc | 23 | 0.08594 | 0.04997 to 0.1256 |
| HELIX_A_NoTTT | E1_program_feve | 23 | -0.006054 | -0.01422 to 0.002102 |
| HELIX_A_NoTTT | E1_within_mse | 23 | 7.434 | 6.336 to 8.543 |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | 0.2174 | 0.1786 to 0.2633 |
| HELIX_A_NoTTT | E2_edge_r | 23 | 0.23 | 0.1634 to 0.301 |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | 1.66 | 1.55 to 1.776 |
| HELIX_A_NoTTT | E3_covered_feve | 23 | 0.01143 | -0.0518 to 0.06968 |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | 0.0805 | 0.04643 to 0.1206 |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | 0.01153 | -0.04989 to 0.06859 |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 0.08338 | 0.04822 to 0.1253 |
| HELIX_A_NoTTT | E4_frobenius | 23 | 92.46 | 88.05 to 96.63 |
| HELIX_A_NoTTT | E4_mantel_r | 23 | 0.05394 | 0.03947 to 0.06865 |
| HELIX_A_SwappedZ | E1_mse | 23 | 10.74 | 9.342 to 12.28 |
| HELIX_A_SwappedZ | E1_pcc | 23 | 0.08597 | 0.05049 to 0.1256 |
| HELIX_A_SwappedZ | E1_program_feve | 23 | -0.005995 | -0.01456 to 0.00285 |
| HELIX_A_SwappedZ | E1_within_mse | 23 | 7.445 | 6.377 to 8.538 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | 0.2123 | 0.1743 to 0.2566 |
| HELIX_A_SwappedZ | E2_edge_r | 23 | 0.2307 | 0.1658 to 0.3016 |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | 1.664 | 1.552 to 1.778 |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | 0.008958 | -0.0531 to 0.06713 |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | 0.08097 | 0.04643 to 0.1204 |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | 0.008212 | -0.04979 to 0.06509 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | 0.08384 | 0.04849 to 0.1245 |
| HELIX_A_SwappedZ | E4_frobenius | 23 | 92.68 | 88.24 to 97.02 |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | 0.05539 | 0.04115 to 0.06952 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 10.6 | 9.326 to 12 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | 0.08585 | 0.05085 to 0.1269 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | -0.005531 | -0.01241 to 0.001718 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | 7.434 | 6.324 to 8.567 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | 0.2392 | 0.1917 to 0.2913 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.2234 | 0.1623 to 0.2876 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | 1.663 | 1.551 to 1.779 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | 0.002275 | -0.06791 to 0.06465 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.07989 | 0.04453 to 0.1211 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | 0.005192 | -0.05799 to 0.06562 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 0.08331 | 0.04745 to 0.1237 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | 97.31 | 92.47 to 101.8 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | 0.04916 | 0.03399 to 0.06494 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 23 | 0.4911 | 0.06972 to 0.9219 | 26% |
| CGL_Linear | E1_pcc | 23 | -0.03035 | -0.04499 to -0.01729 | 22% |
| CGL_Linear | E1_program_feve | 23 | -0.04299 | -0.08467 to 0.001745 | 30% |
| CGL_Linear | E1_within_mse | 23 | 0.00551 | -0.05417 to 0.0778 | 74% |
| CGL_Linear | E2_contrast_ratio | 23 | -0.2158 | -0.2526 to -0.1794 | 0% |
| CGL_Linear | E2_edge_r | 23 | 0.002255 | -0.0279 to 0.02889 | 61% |
| CGL_Linear | E2_edge_rmse | 23 | -0.03081 | -0.04338 to -0.01708 | 83% |
| CGL_Linear | E4_frobenius | 23 | 14.47 | 6.145 to 22.63 | 26% |
| CGL_Linear | E4_mantel_r | 23 | -0.1945 | -0.2425 to -0.1483 | 0% |
| StrongDecoupledRidge | E1_mse | 23 | 0.3222 | -0.126 to 0.7677 | 39% |
| StrongDecoupledRidge | E1_pcc | 23 | -0.01149 | -0.02699 to 0.003409 | 35% |
| StrongDecoupledRidge | E1_program_feve | 23 | 0.02714 | -0.02561 to 0.0824 | 61% |
| StrongDecoupledRidge | E1_within_mse | 23 | -0.1548 | -0.2212 to -0.08321 | 78% |
| StrongDecoupledRidge | E2_contrast_ratio | 23 | -0.3322 | -0.3782 to -0.2871 | 0% |
| StrongDecoupledRidge | E2_edge_r | 23 | 0.04637 | 0.01384 to 0.0783 | 70% |
| StrongDecoupledRidge | E2_edge_rmse | 23 | -0.1185 | -0.1492 to -0.08999 | 96% |
| StrongDecoupledRidge | E4_frobenius | 23 | 4.816 | -5.851 to 15.05 | 43% |
| StrongDecoupledRidge | E4_mantel_r | 23 | -0.1545 | -0.2066 to -0.1053 | 4% |
| MIST_Style_Transformer | E1_mse | 23 | 0.849 | 0.6174 to 1.109 | 0% |
| MIST_Style_Transformer | E1_pcc | 23 | -0.02241 | -0.03615 to -0.01143 | 13% |
| MIST_Style_Transformer | E1_program_feve | 23 | -0.05482 | -0.07035 to -0.03782 | 13% |
| MIST_Style_Transformer | E1_within_mse | 23 | 0.06004 | 0.02963 to 0.0946 | 22% |
| MIST_Style_Transformer | E2_contrast_ratio | 23 | -0.01863 | -0.05088 to 0.01203 | 52% |
| MIST_Style_Transformer | E2_edge_r | 23 | 0.001736 | -0.02092 to 0.02599 | 48% |
| MIST_Style_Transformer | E2_edge_rmse | 23 | 0.008839 | 0.0005713 to 0.01662 | 22% |
| MIST_Style_Transformer | E4_frobenius | 23 | -12.61 | -21.52 to -4.286 | 61% |
| MIST_Style_Transformer | E4_mantel_r | 23 | -0.157 | -0.2 to -0.1171 | 4% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 23 | -0.4008 | -0.6913 to -0.1101 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 23 | 0.005247 | -0.01023 to 0.01818 | 65% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 23 | 0.0006612 | -0.00942 to 0.01183 | 48% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 23 | -0.04173 | -0.1016 to 0.007681 | 61% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 23 | 0.06899 | 0.04436 to 0.09307 | 87% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 23 | 0.03539 | -0.0004555 to 0.07778 | 61% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 23 | -0.01075 | -0.02379 to 0.0007268 | 61% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 23 | 0.03126 | -0.00537 to 0.0714 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 23 | 0.007438 | -0.006523 to 0.01997 | 70% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 23 | 0.02306 | -0.006126 to 0.05657 | 65% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 23 | 0.007086 | -0.006809 to 0.0198 | 65% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 23 | -2.784 | -5.247 to -0.5079 | 74% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 23 | 0.05992 | 0.03932 to 0.08125 | 87% |
| DeepSpot_Style_SubSpot | E1_mse | 23 | 0.4144 | -0.01916 to 0.8896 | 43% |
| DeepSpot_Style_SubSpot | E1_pcc | 23 | -0.02869 | -0.04374 to -0.01592 | 13% |
| DeepSpot_Style_SubSpot | E1_program_feve | 23 | -0.08432 | -0.108 to -0.06079 | 9% |
| DeepSpot_Style_SubSpot | E1_within_mse | 23 | 0.04205 | -0.005775 to 0.09565 | 48% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 23 | -0.0558 | -0.08529 to -0.02631 | 17% |
| DeepSpot_Style_SubSpot | E2_edge_r | 23 | -0.0244 | -0.05355 to 0.003315 | 26% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 23 | 0.01394 | 0.004337 to 0.02375 | 39% |
| DeepSpot_Style_SubSpot | E4_frobenius | 23 | 8.11 | 2.941 to 13.01 | 26% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 23 | -0.2008 | -0.2418 to -0.1605 | 0% |
| Semantic_kNN_Impute | E3_covered_feve | 23 | 0.1015 | 0.05029 to 0.1626 | 83% |
| Semantic_kNN_Impute | E3_covered_pcc | 23 | -0.001384 | -0.01392 to 0.009938 | 48% |
| Semantic_kNN_Impute | E3_unseen_feve | 23 | 0.09776 | 0.05132 to 0.1511 | 83% |
| Semantic_kNN_Impute | E3_unseen_pcc | 23 | -0.0009727 | -0.01371 to 0.01028 | 52% |
| HELIX_A_NoSheaf | E1_mse | 23 | -0.02004 | -0.05584 to 0.009311 | 61% |
| HELIX_A_NoSheaf | E1_pcc | 23 | 0.001691 | 0.0006648 to 0.002898 | 70% |
| HELIX_A_NoSheaf | E1_program_feve | 23 | -0.001181 | -0.002809 to 0.000378 | 43% |
| HELIX_A_NoSheaf | E1_within_mse | 23 | -0.00347 | -0.01057 to 0.002842 | 52% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 23 | 0.01209 | 0.004173 to 0.01996 | 78% |
| HELIX_A_NoSheaf | E2_edge_r | 23 | 0.0112 | 0.005693 to 0.01858 | 87% |
| HELIX_A_NoSheaf | E2_edge_rmse | 23 | -0.0008651 | -0.003469 to 0.001805 | 65% |
| HELIX_A_NoSheaf | E3_covered_feve | 23 | -0.002385 | -0.007489 to 0.002133 | 57% |
| HELIX_A_NoSheaf | E3_covered_pcc | 23 | 0.002166 | 0.0008025 to 0.003736 | 78% |
| HELIX_A_NoSheaf | E3_unseen_feve | 23 | -0.002908 | -0.00919 to 0.002112 | 65% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 23 | 0.002002 | 0.0008255 to 0.003365 | 78% |
| HELIX_A_NoSheaf | E4_frobenius | 23 | 0.3408 | 0.09984 to 0.5949 | 26% |
| HELIX_A_NoSheaf | E4_mantel_r | 23 | -0.0005937 | -0.003238 to 0.001471 | 39% |
| HELIX_A_NoPMGate | E1_mse | 23 | 0.008257 | -0.01375 to 0.03063 | 39% |
| HELIX_A_NoPMGate | E1_pcc | 23 | -0.0002344 | -0.001252 to 0.001019 | 30% |
| HELIX_A_NoPMGate | E1_program_feve | 23 | 0.0005151 | -0.0008432 to 0.001716 | 65% |
| HELIX_A_NoPMGate | E1_within_mse | 23 | 0.001397 | -0.00297 to 0.006464 | 43% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 23 | -0.0007929 | -0.005778 to 0.004001 | 43% |
| HELIX_A_NoPMGate | E2_edge_r | 23 | -0.003165 | -0.006915 to 0.000824 | 30% |
| HELIX_A_NoPMGate | E2_edge_rmse | 23 | 3.327e-05 | -0.00158 to 0.001696 | 39% |
| HELIX_A_NoPMGate | E3_covered_feve | 23 | 0.001765 | -0.001666 to 0.005732 | 48% |
| HELIX_A_NoPMGate | E3_covered_pcc | 23 | -0.0003999 | -0.001454 to 0.0007118 | 43% |
| HELIX_A_NoPMGate | E3_unseen_feve | 23 | 0.002104 | -0.002058 to 0.006311 | 61% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 23 | -0.0003783 | -0.001392 to 0.0007753 | 43% |
| HELIX_A_NoPMGate | E4_frobenius | 23 | 0.0593 | -0.2187 to 0.4066 | 65% |
| HELIX_A_NoPMGate | E4_mantel_r | 23 | -0.002354 | -0.004575 to -0.000462 | 48% |
| HELIX_A_NoTTT | E1_mse | 23 | 0.0127 | -0.006078 to 0.03293 | 43% |
| HELIX_A_NoTTT | E1_pcc | 23 | -0.000153 | -0.001311 to 0.001049 | 52% |
| HELIX_A_NoTTT | E1_program_feve | 23 | -0.0008222 | -0.002421 to 0.0006643 | 43% |
| HELIX_A_NoTTT | E1_within_mse | 23 | -0.0001905 | -0.005023 to 0.004017 | 52% |
| HELIX_A_NoTTT | E2_contrast_ratio | 23 | -0.000704 | -0.004945 to 0.00486 | 22% |
| HELIX_A_NoTTT | E2_edge_r | 23 | 0.0003825 | -0.004499 to 0.005578 | 57% |
| HELIX_A_NoTTT | E2_edge_rmse | 23 | 0.0004714 | -0.001497 to 0.002734 | 48% |
| HELIX_A_NoTTT | E3_covered_feve | 23 | 0.001355 | -0.002615 to 0.006263 | 48% |
| HELIX_A_NoTTT | E3_covered_pcc | 23 | -8.279e-05 | -0.001195 to 0.001174 | 52% |
| HELIX_A_NoTTT | E3_unseen_feve | 23 | 0.0004666 | -0.004734 to 0.005545 | 52% |
| HELIX_A_NoTTT | E3_unseen_pcc | 23 | 6.431e-06 | -0.001024 to 0.001184 | 48% |
| HELIX_A_NoTTT | E4_frobenius | 23 | 0.5004 | 0.1924 to 0.8615 | 30% |
| HELIX_A_NoTTT | E4_mantel_r | 23 | 0.001322 | -0.002546 to 0.004994 | 52% |
| HELIX_A_SwappedZ | E1_mse | 23 | -0.0226 | -0.05811 to -0.00183 | 70% |
| HELIX_A_SwappedZ | E1_pcc | 23 | -0.0001749 | -0.0004331 to 3.095e-05 | 43% |
| HELIX_A_SwappedZ | E1_program_feve | 23 | -0.0008803 | -0.003249 to 0.0006022 | 57% |
| HELIX_A_SwappedZ | E1_within_mse | 23 | -0.01045 | -0.02617 to -0.001021 | 70% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 23 | 0.004399 | -0.004942 to 0.01817 | 35% |
| HELIX_A_SwappedZ | E2_edge_r | 23 | -0.0003198 | -0.002 to 0.0008922 | 57% |
| HELIX_A_SwappedZ | E2_edge_rmse | 23 | -0.003354 | -0.008286 to -0.0004104 | 78% |
| HELIX_A_SwappedZ | E3_covered_feve | 23 | 0.003827 | -0.0006457 to 0.009442 | 65% |
| HELIX_A_SwappedZ | E3_covered_pcc | 23 | -0.0005474 | -0.00126 to -4.23e-05 | 48% |
| HELIX_A_SwappedZ | E3_unseen_feve | 23 | 0.003785 | -0.0006562 to 0.009681 | 70% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 23 | -0.0004514 | -0.0009821 to -4.543e-05 | 48% |
| HELIX_A_SwappedZ | E4_frobenius | 23 | 0.2778 | -0.255 to 1.137 | 61% |
| HELIX_A_SwappedZ | E4_mantel_r | 23 | -0.0001283 | -0.001209 to 0.0011 | 35% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 23 | 0.1186 | -0.02988 to 0.2854 | 39% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 23 | -5.431e-05 | -0.004596 to 0.004922 | 48% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 23 | -0.001345 | -0.006663 to 0.003646 | 43% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 23 | -0.0001224 | -0.01254 to 0.01309 | 52% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 23 | -0.02249 | -0.05118 to 0.004318 | 39% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 23 | 0.006985 | -0.00397 to 0.01856 | 52% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 23 | -0.002225 | -0.008626 to 0.003844 | 52% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 23 | 0.01051 | -0.002015 to 0.02482 | 65% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 23 | 0.0005316 | -0.003916 to 0.005732 | 39% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 23 | 0.006805 | -0.006986 to 0.02071 | 61% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 23 | 7.509e-05 | -0.004308 to 0.005145 | 43% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 23 | -4.351 | -6.138 to -2.813 | 87% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 23 | 0.006097 | -0.004784 to 0.01718 | 57% |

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
| MIST_Style_Transformer | E1_mse | 4 | 12.27 | 8.867 to 15.73 |
| MIST_Style_Transformer | E1_pcc | 4 | 0.1841 | 0.1073 to 0.2609 |
| MIST_Style_Transformer | E1_program_feve | 4 | 0.162 | 0.1028 to 0.2213 |
| MIST_Style_Transformer | E1_within_mse | 4 | 7.831 | 4.096 to 12.22 |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.2368 | 0.1293 to 0.3458 |
| MIST_Style_Transformer | E2_edge_r | 4 | 0.3208 | 0.2842 to 0.355 |
| MIST_Style_Transformer | E2_edge_rmse | 4 | 1.835 | 1.44 to 2.253 |
| MIST_Style_Transformer | E4_frobenius | 4 | 42 | 31.05 to 52.99 |
| MIST_Style_Transformer | E4_mantel_r | 4 | 0.2176 | 0.1649 to 0.2726 |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 12.29 | 8.481 to 16.11 |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | 0.181 | 0.1011 to 0.2609 |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.1341 | 0.0738 to 0.1879 |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | 7.869 | 4.099 to 12.33 |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.2039 | 0.1228 to 0.285 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.289 | 0.2446 to 0.3204 |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | 1.842 | 1.447 to 2.258 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | 0.1349 | 0.07979 to 0.1865 |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | 0.1773 | 0.08983 to 0.2648 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | 0.1332 | 0.07556 to 0.188 |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | 0.1827 | 0.1003 to 0.2652 |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | 46.02 | 33.62 to 58.42 |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | -0.04822 | -0.0804 to -0.002407 |
| DeepSpot_Style_SubSpot | E1_mse | 4 | 12.61 | 9.007 to 16.39 |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | 0.1868 | 0.1256 to 0.2479 |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | 0.2112 | 0.1568 to 0.2556 |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | 7.841 | 4.091 to 12.27 |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.2781 | 0.2031 to 0.3531 |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | 0.3242 | 0.3063 to 0.335 |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 1.818 | 1.427 to 2.247 |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 38.12 | 29.1 to 47.14 |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | 0.2346 | 0.2043 to 0.2749 |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.001534 | -0.04601 to 0.04133 |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.07052 | 0.04264 to 0.09841 |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.01866 | -0.02619 to 0.05531 |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.08176 | 0.05373 to 0.1098 |
| HELIX_A_Full | E1_mse | 4 | 12.75 | 9.237 to 16.49 |
| HELIX_A_Full | E1_pcc | 4 | 0.1602 | 0.09341 to 0.227 |
| HELIX_A_Full | E1_program_feve | 4 | 0.1465 | 0.06815 to 0.1942 |
| HELIX_A_Full | E1_within_mse | 4 | 7.929 | 4.202 to 12.32 |
| HELIX_A_Full | E2_contrast_ratio | 4 | 0.3478 | 0.2428 to 0.4528 |
| HELIX_A_Full | E2_edge_r | 4 | 0.2949 | 0.2148 to 0.353 |
| HELIX_A_Full | E2_edge_rmse | 4 | 1.842 | 1.453 to 2.285 |
| HELIX_A_Full | E3_covered_feve | 4 | 0.1094 | 0.04743 to 0.1782 |
| HELIX_A_Full | E3_covered_pcc | 4 | 0.1593 | 0.09304 to 0.2256 |
| HELIX_A_Full | E3_unseen_feve | 4 | 0.1242 | 0.05483 to 0.1965 |
| HELIX_A_Full | E3_unseen_pcc | 4 | 0.1659 | 0.1036 to 0.2283 |
| HELIX_A_Full | E4_frobenius | 4 | 45.9 | 33.43 to 58.36 |
| HELIX_A_Full | E4_mantel_r | 4 | 0.143 | 0.07459 to 0.2114 |
| HELIX_A_NoSheaf | E1_mse | 4 | 12.69 | 9.099 to 16.48 |
| HELIX_A_NoSheaf | E1_pcc | 4 | 0.158 | 0.09425 to 0.2218 |
| HELIX_A_NoSheaf | E1_program_feve | 4 | 0.1441 | 0.07123 to 0.1892 |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 7.924 | 4.194 to 12.34 |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.3438 | 0.2372 to 0.4504 |
| HELIX_A_NoSheaf | E2_edge_r | 4 | 0.2811 | 0.1991 to 0.3315 |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | 1.85 | 1.448 to 2.298 |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | 0.1159 | 0.06178 to 0.1821 |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | 0.1582 | 0.09445 to 0.2219 |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | 0.1277 | 0.05878 to 0.1962 |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | 0.1645 | 0.104 to 0.2251 |
| HELIX_A_NoSheaf | E4_frobenius | 4 | 45.77 | 33.3 to 58.24 |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | 0.1446 | 0.07458 to 0.2145 |
| HELIX_A_NoPMGate | E1_mse | 4 | 12.75 | 9.225 to 16.5 |
| HELIX_A_NoPMGate | E1_pcc | 4 | 0.1591 | 0.0926 to 0.2256 |
| HELIX_A_NoPMGate | E1_program_feve | 4 | 0.1453 | 0.06385 to 0.1944 |
| HELIX_A_NoPMGate | E1_within_mse | 4 | 7.939 | 4.212 to 12.32 |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | 0.3572 | 0.2529 to 0.4615 |
| HELIX_A_NoPMGate | E2_edge_r | 4 | 0.2887 | 0.2092 to 0.3432 |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | 1.847 | 1.457 to 2.291 |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | 0.1033 | 0.03605 to 0.1734 |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | 0.1585 | 0.09262 to 0.2245 |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | 0.1192 | 0.04927 to 0.1927 |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | 0.1651 | 0.103 to 0.2271 |
| HELIX_A_NoPMGate | E4_frobenius | 4 | 45.91 | 33.44 to 58.38 |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | 0.1447 | 0.07797 to 0.2114 |
| HELIX_A_NoTTT | E1_mse | 4 | 12.91 | 9.391 to 16.87 |
| HELIX_A_NoTTT | E1_pcc | 4 | 0.1508 | 0.09946 to 0.2021 |
| HELIX_A_NoTTT | E1_program_feve | 4 | 0.114 | 0.07059 to 0.1475 |
| HELIX_A_NoTTT | E1_within_mse | 4 | 7.953 | 4.17 to 12.51 |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | 0.261 | 0.1623 to 0.3657 |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.2797 | 0.2055 to 0.3263 |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | 1.843 | 1.444 to 2.284 |
| HELIX_A_NoTTT | E3_covered_feve | 4 | 0.1237 | 0.0769 to 0.1706 |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | 0.1511 | 0.1028 to 0.1994 |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | 0.1263 | 0.07444 to 0.1782 |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | 0.1564 | 0.1107 to 0.202 |
| HELIX_A_NoTTT | E4_frobenius | 4 | 45.38 | 33.02 to 57.74 |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.09717 | 0.01975 to 0.1746 |
| HELIX_A_SwappedZ | E1_mse | 4 | 12.75 | 9.225 to 16.49 |
| HELIX_A_SwappedZ | E1_pcc | 4 | 0.159 | 0.09291 to 0.225 |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 0.1402 | 0.06215 to 0.1864 |
| HELIX_A_SwappedZ | E1_within_mse | 4 | 7.941 | 4.197 to 12.34 |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | 0.3415 | 0.2483 to 0.4348 |
| HELIX_A_SwappedZ | E2_edge_r | 4 | 0.2923 | 0.2112 to 0.3517 |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 1.841 | 1.451 to 2.284 |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | 0.1075 | 0.04791 to 0.1754 |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | 0.1583 | 0.09291 to 0.2237 |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | 0.1211 | 0.04546 to 0.1921 |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | 0.1649 | 0.1034 to 0.2263 |
| HELIX_A_SwappedZ | E4_frobenius | 4 | 45.9 | 33.45 to 58.36 |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | 0.1424 | 0.0799 to 0.2048 |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | 13.3 | 10.07 to 17.11 |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.1562 | 0.1011 to 0.2113 |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.116 | 0.07612 to 0.1468 |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | 7.938 | 4.162 to 12.48 |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.2614 | 0.1634 to 0.3708 |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.291 | 0.2218 to 0.3378 |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | 1.841 | 1.443 to 2.279 |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | 0.1268 | 0.0873 to 0.1662 |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | 0.1547 | 0.09862 to 0.2108 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | 0.1275 | 0.08349 to 0.1715 |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | 0.1591 | 0.1067 to 0.2114 |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | 45.66 | 33.36 to 57.95 |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | 0.1335 | 0.08089 to 0.1862 |

### Paired comparisons and ablations

| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |
|---|---|---:|---:|---:|---:|
| CGL_Linear | E1_mse | 4 | 0.2205 | -0.2918 to 0.7573 | 50% |
| CGL_Linear | E1_pcc | 4 | 0.03634 | -0.01049 to 0.08317 | 50% |
| CGL_Linear | E1_program_feve | 4 | -0.01056 | -0.1111 to 0.0554 | 75% |
| CGL_Linear | E1_within_mse | 4 | -0.1232 | -0.3231 to 0.06237 | 50% |
| CGL_Linear | E2_contrast_ratio | 4 | -0.01221 | -0.05351 to 0.01187 | 75% |
| CGL_Linear | E2_edge_r | 4 | 0.02499 | -0.00399 to 0.05394 | 75% |
| CGL_Linear | E2_edge_rmse | 4 | -0.01512 | -0.03821 to 0.007971 | 50% |
| CGL_Linear | E4_frobenius | 4 | -4.114 | -15.38 to 10.18 | 75% |
| CGL_Linear | E4_mantel_r | 4 | -0.09149 | -0.1404 to -0.04261 | 0% |
| StrongDecoupledRidge | E1_mse | 4 | -0.03023 | -0.6528 to 0.6174 | 50% |
| StrongDecoupledRidge | E1_pcc | 4 | 0.07277 | 0.008111 to 0.1374 | 75% |
| StrongDecoupledRidge | E1_program_feve | 4 | 0.04347 | -0.08085 to 0.1336 | 75% |
| StrongDecoupledRidge | E1_within_mse | 4 | -0.3643 | -0.6875 to -0.07446 | 100% |
| StrongDecoupledRidge | E2_contrast_ratio | 4 | -0.1116 | -0.1554 to -0.08 | 0% |
| StrongDecoupledRidge | E2_edge_r | 4 | 0.07432 | 0.05587 to 0.08735 | 100% |
| StrongDecoupledRidge | E2_edge_rmse | 4 | -0.08114 | -0.1161 to -0.05127 | 100% |
| StrongDecoupledRidge | E4_frobenius | 4 | -13.26 | -31.04 to 4.519 | 75% |
| StrongDecoupledRidge | E4_mantel_r | 4 | -0.01756 | -0.09959 to 0.06446 | 50% |
| MIST_Style_Transformer | E1_mse | 4 | 0.4888 | 0.3202 to 0.7388 | 0% |
| MIST_Style_Transformer | E1_pcc | 4 | -0.02387 | -0.05347 to -0.003401 | 25% |
| MIST_Style_Transformer | E1_program_feve | 4 | -0.01555 | -0.03447 to 0.01744 | 25% |
| MIST_Style_Transformer | E1_within_mse | 4 | 0.09771 | 0.06324 to 0.1358 | 0% |
| MIST_Style_Transformer | E2_contrast_ratio | 4 | 0.1109 | 0.07218 to 0.1482 | 100% |
| MIST_Style_Transformer | E2_edge_r | 4 | -0.0259 | -0.09748 to 0.03588 | 50% |
| MIST_Style_Transformer | E2_edge_rmse | 4 | 0.007095 | -0.02642 to 0.03776 | 50% |
| MIST_Style_Transformer | E4_frobenius | 4 | 3.898 | 2.3 to 5.419 | 0% |
| MIST_Style_Transformer | E4_mantel_r | 4 | -0.07458 | -0.1857 to 0.01998 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E1_mse | 4 | 0.4613 | 0.167 to 0.7557 | 0% |
| TIGEM_Style_GAT_GeneFiLM | E1_pcc | 4 | -0.02084 | -0.05793 to 0.003164 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E1_program_feve | 4 | 0.01237 | -0.01173 to 0.03805 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E1_within_mse | 4 | 0.05949 | -0.009166 to 0.1229 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E2_contrast_ratio | 4 | 0.1439 | 0.1195 to 0.1875 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_r | 4 | 0.005972 | -0.07838 to 0.08471 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E2_edge_rmse | 4 | 0.0001963 | -0.03304 to 0.03344 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_feve | 4 | -0.02553 | -0.05148 to -0.0003842 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E3_covered_pcc | 4 | -0.01798 | -0.06157 to 0.006874 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_feve | 4 | -0.008975 | -0.02014 to 0.007849 | 25% |
| TIGEM_Style_GAT_GeneFiLM | E3_unseen_pcc | 4 | -0.01682 | -0.05957 to 0.0086 | 50% |
| TIGEM_Style_GAT_GeneFiLM | E4_frobenius | 4 | -0.1255 | -0.2757 to -0.02327 | 100% |
| TIGEM_Style_GAT_GeneFiLM | E4_mantel_r | 4 | 0.1912 | 0.1408 to 0.2601 | 100% |
| DeepSpot_Style_SubSpot | E1_mse | 4 | 0.1462 | -0.2629 to 0.6008 | 50% |
| DeepSpot_Style_SubSpot | E1_pcc | 4 | -0.02656 | -0.05753 to 0.01004 | 25% |
| DeepSpot_Style_SubSpot | E1_program_feve | 4 | -0.06477 | -0.09519 to -0.03435 | 0% |
| DeepSpot_Style_SubSpot | E1_within_mse | 4 | 0.08825 | 0.044 to 0.1127 | 0% |
| DeepSpot_Style_SubSpot | E2_contrast_ratio | 4 | 0.06969 | 0.03382 to 0.09969 | 100% |
| DeepSpot_Style_SubSpot | E2_edge_r | 4 | -0.02923 | -0.09142 to 0.02182 | 25% |
| DeepSpot_Style_SubSpot | E2_edge_rmse | 4 | 0.02486 | 0.01062 to 0.0391 | 0% |
| DeepSpot_Style_SubSpot | E4_frobenius | 4 | 7.774 | 1.431 to 13.94 | 25% |
| DeepSpot_Style_SubSpot | E4_mantel_r | 4 | -0.09158 | -0.1483 to -0.04037 | 0% |
| Semantic_kNN_Impute | E3_covered_feve | 4 | 0.1078 | 0.06256 to 0.1481 | 100% |
| Semantic_kNN_Impute | E3_covered_pcc | 4 | 0.0888 | 0.04517 to 0.1305 | 100% |
| Semantic_kNN_Impute | E3_unseen_feve | 4 | 0.1056 | 0.0767 to 0.1375 | 100% |
| Semantic_kNN_Impute | E3_unseen_pcc | 4 | 0.08416 | 0.04983 to 0.1204 | 100% |
| HELIX_A_NoSheaf | E1_mse | 4 | 0.06379 | -0.01095 to 0.1464 | 50% |
| HELIX_A_NoSheaf | E1_pcc | 4 | 0.002156 | -0.0008334 to 0.006076 | 50% |
| HELIX_A_NoSheaf | E1_program_feve | 4 | 0.002407 | -0.002731 to 0.006539 | 75% |
| HELIX_A_NoSheaf | E1_within_mse | 4 | 0.004672 | -0.01805 to 0.02739 | 50% |
| HELIX_A_NoSheaf | E2_contrast_ratio | 4 | 0.004011 | -0.01068 to 0.01708 | 75% |
| HELIX_A_NoSheaf | E2_edge_r | 4 | 0.01381 | -0.00635 to 0.02751 | 75% |
| HELIX_A_NoSheaf | E2_edge_rmse | 4 | -0.007737 | -0.01833 to 0.004265 | 75% |
| HELIX_A_NoSheaf | E3_covered_feve | 4 | -0.006473 | -0.02137 to 0.005829 | 50% |
| HELIX_A_NoSheaf | E3_covered_pcc | 4 | 0.001143 | -0.001406 to 0.004487 | 50% |
| HELIX_A_NoSheaf | E3_unseen_feve | 4 | -0.003491 | -0.01379 to 0.005505 | 50% |
| HELIX_A_NoSheaf | E3_unseen_pcc | 4 | 0.001387 | -0.000585 to 0.004014 | 75% |
| HELIX_A_NoSheaf | E4_frobenius | 4 | 0.1225 | 0.1069 to 0.1436 | 0% |
| HELIX_A_NoSheaf | E4_mantel_r | 4 | -0.001535 | -0.003948 to 0.000805 | 25% |
| HELIX_A_NoPMGate | E1_mse | 4 | 2.234e-05 | -0.01535 to 0.0194 | 75% |
| HELIX_A_NoPMGate | E1_pcc | 4 | 0.001086 | 0.0003955 to 0.001901 | 100% |
| HELIX_A_NoPMGate | E1_program_feve | 4 | 0.001139 | -0.001193 to 0.004305 | 75% |
| HELIX_A_NoPMGate | E1_within_mse | 4 | -0.009744 | -0.01554 to -0.003951 | 100% |
| HELIX_A_NoPMGate | E2_contrast_ratio | 4 | -0.009384 | -0.01461 to -0.004155 | 0% |
| HELIX_A_NoPMGate | E2_edge_r | 4 | 0.006244 | 0.003206 to 0.01032 | 100% |
| HELIX_A_NoPMGate | E2_edge_rmse | 4 | -0.004788 | -0.006963 to -0.002332 | 100% |
| HELIX_A_NoPMGate | E3_covered_feve | 4 | 0.006041 | 0.0006996 to 0.0122 | 100% |
| HELIX_A_NoPMGate | E3_covered_pcc | 4 | 0.0007847 | 0.0001407 to 0.001786 | 100% |
| HELIX_A_NoPMGate | E3_unseen_feve | 4 | 0.00508 | 0.0007447 to 0.009414 | 100% |
| HELIX_A_NoPMGate | E3_unseen_pcc | 4 | 0.0008734 | 0.0002395 to 0.001749 | 100% |
| HELIX_A_NoPMGate | E4_frobenius | 4 | -0.01278 | -0.021 to -0.006249 | 100% |
| HELIX_A_NoPMGate | E4_mantel_r | 4 | -0.001688 | -0.003599 to 0.0002434 | 25% |
| HELIX_A_NoTTT | E1_mse | 4 | -0.159 | -0.3309 to 0.01288 | 75% |
| HELIX_A_NoTTT | E1_pcc | 4 | 0.009413 | -0.006051 to 0.02713 | 50% |
| HELIX_A_NoTTT | E1_program_feve | 4 | 0.03244 | -0.001054 to 0.05419 | 75% |
| HELIX_A_NoTTT | E1_within_mse | 4 | -0.02404 | -0.1593 to 0.1003 | 50% |
| HELIX_A_NoTTT | E2_contrast_ratio | 4 | 0.08679 | 0.04846 to 0.1314 | 100% |
| HELIX_A_NoTTT | E2_edge_r | 4 | 0.01519 | -0.0062 to 0.04209 | 75% |
| HELIX_A_NoTTT | E2_edge_rmse | 4 | -0.0009539 | -0.01302 to 0.01111 | 50% |
| HELIX_A_NoTTT | E3_covered_feve | 4 | -0.01435 | -0.07724 to 0.04082 | 50% |
| HELIX_A_NoTTT | E3_covered_pcc | 4 | 0.008232 | -0.01182 to 0.02937 | 75% |
| HELIX_A_NoTTT | E3_unseen_feve | 4 | -0.002089 | -0.04706 to 0.04288 | 50% |
| HELIX_A_NoTTT | E3_unseen_pcc | 4 | 0.009554 | -0.007181 to 0.02789 | 75% |
| HELIX_A_NoTTT | E4_frobenius | 4 | 0.5136 | 0.4094 to 0.6178 | 0% |
| HELIX_A_NoTTT | E4_mantel_r | 4 | 0.04585 | 0.02128 to 0.06575 | 100% |
| HELIX_A_SwappedZ | E1_mse | 4 | -0.0003528 | -0.01885 to 0.01595 | 50% |
| HELIX_A_SwappedZ | E1_pcc | 4 | 0.001248 | 0.0005023 to 0.001994 | 100% |
| HELIX_A_SwappedZ | E1_program_feve | 4 | 0.006291 | 0.002894 to 0.008609 | 100% |
| HELIX_A_SwappedZ | E1_within_mse | 4 | -0.01198 | -0.02919 to 0.005714 | 75% |
| HELIX_A_SwappedZ | E2_contrast_ratio | 4 | 0.006255 | -0.01193 to 0.01795 | 75% |
| HELIX_A_SwappedZ | E2_edge_r | 4 | 0.002665 | 0.001025 to 0.004621 | 100% |
| HELIX_A_SwappedZ | E2_edge_rmse | 4 | 0.001517 | -0.0002666 to 0.0033 | 25% |
| HELIX_A_SwappedZ | E3_covered_feve | 4 | 0.001855 | -0.01072 to 0.01091 | 75% |
| HELIX_A_SwappedZ | E3_covered_pcc | 4 | 0.001041 | 0.0001371 to 0.001945 | 75% |
| HELIX_A_SwappedZ | E3_unseen_feve | 4 | 0.00318 | -0.00664 to 0.01052 | 75% |
| HELIX_A_SwappedZ | E3_unseen_pcc | 4 | 0.001066 | 0.0001727 to 0.001959 | 75% |
| HELIX_A_SwappedZ | E4_frobenius | 4 | -0.004556 | -0.01955 to 0.004758 | 50% |
| HELIX_A_SwappedZ | E4_mantel_r | 4 | 0.0006423 | -0.009538 to 0.01015 | 50% |
| HELIX_A_NoCovEdgeLoss | E1_mse | 4 | -0.5448 | -0.8321 to -0.1815 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_pcc | 4 | 0.00401 | -0.0123 to 0.02342 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_program_feve | 4 | 0.03047 | -0.007965 to 0.05197 | 75% |
| HELIX_A_NoCovEdgeLoss | E1_within_mse | 4 | -0.008904 | -0.1327 to 0.106 | 50% |
| HELIX_A_NoCovEdgeLoss | E2_contrast_ratio | 4 | 0.08639 | 0.04386 to 0.1359 | 100% |
| HELIX_A_NoCovEdgeLoss | E2_edge_r | 4 | 0.00394 | -0.008935 to 0.01956 | 50% |
| HELIX_A_NoCovEdgeLoss | E2_edge_rmse | 4 | 0.001782 | -0.01072 to 0.01428 | 50% |
| HELIX_A_NoCovEdgeLoss | E3_covered_feve | 4 | -0.01738 | -0.06781 to 0.03223 | 50% |
| HELIX_A_NoCovEdgeLoss | E3_covered_pcc | 4 | 0.004607 | -0.005578 to 0.02106 | 25% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_feve | 4 | -0.003241 | -0.04273 to 0.03625 | 50% |
| HELIX_A_NoCovEdgeLoss | E3_unseen_pcc | 4 | 0.006873 | -0.003156 to 0.02193 | 50% |
| HELIX_A_NoCovEdgeLoss | E4_frobenius | 4 | 0.2397 | 0.05558 to 0.4069 | 25% |
| HELIX_A_NoCovEdgeLoss | E4_mantel_r | 4 | 0.009471 | -0.008971 to 0.04149 | 25% |

## Compute

| Fold | Arm | Parameters | Peak allocated bytes | Peak reserved bytes | Seconds |
|---|---|---:|---:|---:|---:|
| STNet-1 | CGL_Linear | — | — | — | 1.823 |
| STNet-1 | StrongDecoupledRidge | — | — | — | 2.183 |
| STNet-1 | MIST_Style_Transformer | 137864 | 88369664 | 136314880 | 20.26 |
| STNet-1 | TIGEM_Style_GAT_GeneFiLM | 97505 | 89631744 | 127926272 | 18.91 |
| STNet-1 | DeepSpot_Style_SubSpot | 227576 | 91130368 | 125829120 | 9.416 |
| STNet-1 | HELIX_A_Full | 137173 | 125858304 | 272629760 | 43.48 |
| STNet-1 | HELIX_A_NoSheaf | 122501 | 111739392 | 253755392 | 36.97 |
| STNet-1 | HELIX_A_NoPMGate | 137165 | 125592576 | 272629760 | 41.18 |
| STNet-1 | HELIX_A_NoTTT | 137173 | 125858304 | 272629760 | 40.44 |
| STNet-1 | HELIX_A_NoCovEdgeLoss | 137173 | 124362752 | 270532608 | 38.67 |
| STNet-1 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-2 | CGL_Linear | — | — | — | 1.602 |
| STNet-2 | StrongDecoupledRidge | — | — | — | 2.227 |
| STNet-2 | MIST_Style_Transformer | 137864 | 90129920 | 119537664 | 15.49 |
| STNet-2 | TIGEM_Style_GAT_GeneFiLM | 97505 | 91879936 | 138412032 | 19.21 |
| STNet-2 | DeepSpot_Style_SubSpot | 227576 | 91938304 | 123731968 | 9.548 |
| STNet-2 | HELIX_A_Full | 137173 | 127477248 | 247463936 | 40.96 |
| STNet-2 | HELIX_A_NoSheaf | 122501 | 114233856 | 199229440 | 35.33 |
| STNet-2 | HELIX_A_NoPMGate | 137165 | 127202816 | 247463936 | 40.58 |
| STNet-2 | HELIX_A_NoTTT | 137173 | 127477248 | 247463936 | 39.82 |
| STNet-2 | HELIX_A_NoCovEdgeLoss | 137173 | 125918208 | 245366784 | 38.44 |
| STNet-2 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-3 | CGL_Linear | — | — | — | 1.268 |
| STNet-3 | StrongDecoupledRidge | — | — | — | 1.901 |
| STNet-3 | MIST_Style_Transformer | 137864 | 84729856 | 130023424 | 15.24 |
| STNet-3 | TIGEM_Style_GAT_GeneFiLM | 97505 | 87491584 | 134217728 | 18.24 |
| STNet-3 | DeepSpot_Style_SubSpot | 227576 | 90273792 | 132120576 | 9.141 |
| STNet-3 | HELIX_A_Full | 137173 | 121186816 | 262144000 | 40.13 |
| STNet-3 | HELIX_A_NoSheaf | 122501 | 108048896 | 243269632 | 34.06 |
| STNet-3 | HELIX_A_NoPMGate | 137165 | 120931840 | 262144000 | 39.74 |
| STNet-3 | HELIX_A_NoTTT | 137173 | 121186816 | 262144000 | 39.95 |
| STNet-3 | HELIX_A_NoCovEdgeLoss | 137173 | 119798272 | 260046848 | 37.33 |
| STNet-3 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-4 | CGL_Linear | — | — | — | 1.359 |
| STNet-4 | StrongDecoupledRidge | — | — | — | 1.883 |
| STNet-4 | MIST_Style_Transformer | 137864 | 106806784 | 148897792 | 15.59 |
| STNet-4 | TIGEM_Style_GAT_GeneFiLM | 97505 | 111451136 | 155189248 | 19.3 |
| STNet-4 | DeepSpot_Style_SubSpot | 227576 | 108072960 | 121634816 | 9.373 |
| STNet-4 | HELIX_A_Full | 137173 | 159421952 | 285212672 | 41.24 |
| STNet-4 | HELIX_A_NoSheaf | 122501 | 136825856 | 260046848 | 35.75 |
| STNet-4 | HELIX_A_NoPMGate | 137165 | 159036928 | 285212672 | 41.63 |
| STNet-4 | HELIX_A_NoTTT | 137173 | 159421952 | 285212672 | 41.3 |
| STNet-4 | HELIX_A_NoCovEdgeLoss | 137173 | 156427776 | 281018368 | 38.79 |
| STNet-4 | HELIX_A_SwappedZ | — | — | — | — |
| STNet-5 | CGL_Linear | — | — | — | 1.4 |
| STNet-5 | StrongDecoupledRidge | — | — | — | 2.054 |
| STNet-5 | MIST_Style_Transformer | 137864 | 96796672 | 132120576 | 15.74 |
| STNet-5 | TIGEM_Style_GAT_GeneFiLM | 97505 | 103214080 | 123731968 | 19.12 |
| STNet-5 | DeepSpot_Style_SubSpot | 227576 | 98230784 | 138412032 | 9.506 |
| STNet-5 | HELIX_A_Full | 137173 | 138710016 | 245366784 | 41.69 |
| STNet-5 | HELIX_A_NoSheaf | 122501 | 118059520 | 220200960 | 35.9 |
| STNet-5 | HELIX_A_NoPMGate | 137165 | 138378240 | 245366784 | 42.49 |
| STNet-5 | HELIX_A_NoTTT | 137173 | 138710016 | 245366784 | 41.13 |
| STNet-5 | HELIX_A_NoCovEdgeLoss | 137173 | 135851520 | 241172480 | 39.63 |
| STNet-5 | HELIX_A_SwappedZ | — | — | — | — |
| HER2ST-frozen | CGL_Linear | — | — | — | 1.669 |
| HER2ST-frozen | StrongDecoupledRidge | — | — | — | 2.247 |
| HER2ST-frozen | MIST_Style_Transformer | 137864 | 104165888 | 125829120 | 19.34 |
| HER2ST-frozen | TIGEM_Style_GAT_GeneFiLM | 97505 | 110479872 | 127926272 | 23.81 |
| HER2ST-frozen | DeepSpot_Style_SubSpot | 227576 | 107214848 | 127926272 | 11.6 |
| HER2ST-frozen | HELIX_A_Full | 137173 | 156832768 | 228589568 | 50.95 |
| HER2ST-frozen | HELIX_A_NoSheaf | 122501 | 136244736 | 201326592 | 44.72 |
| HER2ST-frozen | HELIX_A_NoPMGate | 137165 | 156458496 | 228589568 | 49.72 |
| HER2ST-frozen | HELIX_A_NoTTT | 137173 | 156832768 | 228589568 | 49.66 |
| HER2ST-frozen | HELIX_A_NoCovEdgeLoss | 137173 | 153936384 | 224395264 | 47.11 |
| HER2ST-frozen | HELIX_A_SwappedZ | — | — | — | — |

## Sources

- Public donor reference. [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)
- Topology-informed gene conditioning. [TIGEM](https://arxiv.org/abs/2611.33792)
- Subspot sets and spatial context. [DeepSpot](https://github.com/ratschlab/he2st)
