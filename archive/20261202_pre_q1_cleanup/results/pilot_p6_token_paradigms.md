# P6 Sub-Spot 196-Token Showdown

## Assumptions & Choices

| Choice | Implementation |
|---|---|
| Input and target | Native UMI panel plus native-library other. log1p(10000 * gene / max(1, full library)). STNet outer 42 and inner 42 + one-based fold, with independent top250_mean training panels. |
| P5 comparators | Replay CGL and StrongDecoupledRidge with frozen P5 choices. Base uses CGL section means and centered StrongDecoupledRidge. CGL_MatchedCLS uses its frozen P5 choice (8, 10) in all folds. |
| One-pass token representation | Seed 419 QR orthonormal 768-to-64 projection, FP16 storage. Compression preserves projected geometry and approximates original-space geometry. Store full 768D mean and SD, 32 direction quantiles, and two grid energies. Seed 41901 independently permutes positions within each spot. |
| Training maps | Patient-equal sampling of 4,096 spot-token pairs per fit patient. 64 MiniBatchKMeans clusters, 2,048 batch, three initializations, up to 40 epochs, partition seeds 419 + 100*fold + inner index. RFF 512 cosine features, positive-distance pair median over 8,192 training pairs, seeds 419 and 420. Use exact weighted SVD when either dimension is at most 128. Larger matrices use a fixed randomized range finder with seed 419. |
| Feature heads | CLS distribution control uses 48 training CLS PCs. L1 uses histograms and 96 PCs of the full token moments for spatial heads. K1 augments L1 with 512 RFF means at slide level and 96 training RFF PCs at spot level. Quantiles use fixed levels .1, .25, .5, .75, .9. All signed mean heads fit the CGL residual with ranks 3, 10, 24 and Ridge penalties .01, .1, 1, 10. Spatial heads fit centered Base residuals with the same penalties. Quantiles and VC use Top-8 score residuals and backproject. Each training patient and its slides receive equal total weight. |
| VC construction | Use the 364 row-major four-neighbor edges on the projected token grid. Unit-RMS centering places the 1e-6 floor on dimensionless variance, preserving exact scale invariance. One 4-D train covariance PCA maps each local and neighbor mean. Average local and 6NN scores. Center the 18NN PC1 percentile, roughness, and feature interaction blocks within section. |
| TAPD | 180 multiplicative steps with weighted per-read conditional log likelihood traced. Mean readout uses slide-average histograms and the same rates as each spot. Train CLS mean/SD and geometry Ridge with alpha 100 estimates section log mean molecular depth. Query depth is H&E-derived. Per-gene and other NB sizes use training moment residuals with observed training depth, clipped to [.05, 1e5]. Use deterministic Frullani–PGF composite Gauss–Legendre quadrature, order 8. |
| EB context | First 4 training PCs of centered local, 6NN and 18NN histograms. Patient-wise coefficients and variance estimates give nonnegative empirical prior variances. Tune common prior penalty multipliers 1, 10, 100 and the all-zero branch via grouped validation. Clip gene log-rate modulation to [-2, 2]. |
| Nonlinear probe | Eight HistGradientBoostingRegressor heads on centered CLS, histogram, RFF, quantile and grid features. Learn direct program scores on seed 4201 half A and replace the Base program component. Inner held patients on half A choose 20, 50 or 100 stages. Outer B is scored independently of that choice, with A/B cross moments for the primary P5-comparable FEVE and a separate B-only loss corrected by split disagreement. Fixed learning rate .075, 15 leaves, leaf size 40 and L2 1. |
| Combined | Within each outer fold, grouped inner component MSE selects a mean arm from quantiles/TAPD and a within arm from VC/TAPD/K1. Keep those fits and choices for the frozen external ensemble. |
| Fission and bounds | Reuse native-column P5 binomial half-splits at seeds 4201–4205 (CRC32 by section), patient-weighted training program PCs, half-depth cross moment FEVE, and Last–Penrose order 4/3 lower/upper variance bounds. Fission independence is conditional on the Poisson intensity. Resample patients 10,000 times at seed 1729. FEVE CIs resample moment numerators and denominators jointly. Wins use patientwise FEVE. |
| D1 | Weight held donors equally and compute projectable energy over fixed fold feature subspaces with at most 3 mean and 8 spatial columns. Within fission energy uses the A/B residual cross term. Held outcome projection is a diagnostic privilege. The estimate is scoped to each finite feature span. |
| D2 | Seeds 6501–6505 form nested training subsets of 6, 12 and 18 outer-training patients. Fit each subset separately, with fixed CGL and quantile penalties and a training-only panel. Score the shared measured subset within each seed. Train-only residual SVD loadings regress on frozen HGNC-reconciled symbols and training expression covariates. Marker R2 describes fold loading variation. |
| External | Freeze all five STNet fits. Mean their predictions on full A1–D1 H&E nodes, then align 1,123 RNA rows over the 125-gene intersection with P5’s reciprocal unique HGNC map and fold-1 program basis. |
| Qualitative gates | Operationalize Feature-Only as L1 gain >=1 percentage point with positive lower CI, and each structured gain <=1 point with lower CI <=0. Operationalize low D1 headroom for Info-Limit Pivot as <=1 point for the largest fold-aggregated additional program FEVE. |
| TAPD model | Primary variable totals with a global scale constraint and a separate equal-total convex arm. |

## STNet held-out comparison

| Arm | Mean MSE | Within MSE | Gene FEVE | Top-8 FEVE |
|---|---:|---:|---:|---:|
| Base_CGL_Ridge | 0.41083 | 0.71153 | 9.062% | 18.886% |
| CGL | 0.41083 | 0.71654 | 6.448% | 15.874% |
| StrongDecoupledRidge | 0.43357 | 0.71153 | 9.062% | 18.886% |
| CGL_MatchedCLS | 0.40962 | 0.72698 | -0.023% | 10.341% |
| CLS_Dist_Control | 0.41329 | 0.71230 | 8.694% | 18.412% |
| Token_Linear_L1 | 0.41287 | 0.71168 | 8.996% | 19.262% |
| TwoLevel_Quantiles | 0.41202 | 0.71125 | 9.307% | 18.825% |
| K1_RFF_DistReg | 0.41268 | 0.71187 | 8.897% | 19.121% |
| VC_SpatialGrid | 0.41322 | 0.71103 | 9.413% | 18.926% |
| VC_NoInteraction | 0.41322 | 0.71133 | 9.230% | 18.913% |
| VC_ShuffledGrid | 0.41149 | 0.71115 | 9.327% | 18.881% |
| TAPD_RateDeconv | 0.46800 | 0.76844 | -25.016% | -20.937% |
| TAPD_EB_Context | 0.46800 | 0.76347 | -22.683% | -14.746% |
| TAPD_RateDeconv_EqualRate | 0.46525 | 0.76485 | -22.894% | -18.068% |
| TAPD_RateDeconv_EqualRate_EB_Context | 0.46525 | 0.76043 | -20.905% | -12.329% |
| G_inf_NonlinearProbe | 0.41083 | 0.71342 | 8.959% | 16.541% |
| Combined_BestMean_BestWithin | 0.41202 | 0.71103 | 9.413% | 18.926% |

## HER2ST held-out comparison

| Arm | Mean MSE | Within MSE | Gene FEVE | Top-8 FEVE |
|---|---:|---:|---:|---:|
| Base_CGL_Ridge | 0.47306 | 0.71744 | -80.230% | 16.415% |
| CGL | 0.47304 | 0.71667 | -142.463% | 19.224% |
| StrongDecoupledRidge | 0.49787 | 0.71744 | -80.230% | 16.415% |
| CGL_MatchedCLS | 0.51875 | 0.72369 | -177.563% | 21.405% |
| CLS_Dist_Control | 0.47642 | 0.71698 | -94.404% | 17.098% |
| Token_Linear_L1 | 0.47628 | 0.71533 | -98.021% | 18.304% |
| TwoLevel_Quantiles | 0.47233 | 0.71486 | -94.358% | 17.830% |
| K1_RFF_DistReg | 0.47598 | 0.71519 | -95.278% | 18.408% |
| VC_SpatialGrid | 0.47164 | 0.71420 | -105.624% | 18.324% |
| VC_NoInteraction | 0.47162 | 0.71614 | -90.198% | 17.176% |
| VC_ShuffledGrid | 0.47135 | 0.71460 | -98.338% | 18.036% |
| TAPD_RateDeconv | 0.50725 | 0.74925 | -269.284% | 8.003% |
| TAPD_EB_Context | 0.50723 | 0.75222 | -166.972% | 4.600% |
| TAPD_RateDeconv_EqualRate | 0.50383 | 0.74702 | -252.567% | 8.853% |
| TAPD_RateDeconv_EqualRate_EB_Context | 0.50381 | 0.75109 | -148.066% | 4.875% |
| G_inf_NonlinearProbe | 0.47303 | 0.71086 | -156.428% | 21.959% |
| Combined_BestMean_BestWithin | 0.47236 | 0.71420 | -105.624% | 18.324% |

## D1 Held-feature projection

| Arm | Mean MSE projectable | Mean MSE actual gain | Program FEVE projectable | Program FEVE actual gain |
|---|---:|---:|---:|---:|
| CLS_Dist_Control | 0.15316 | -0.00246 | 6.739% | -0.475% |
| Token_Linear_L1 | 0.21736 | -0.00204 | 7.505% | 0.376% |
| TwoLevel_Quantiles | 0.21467 | -0.00119 | 7.345% | -0.061% |
| K1_RFF_DistReg | 0.20123 | -0.00186 | 7.377% | 0.234% |
| VC_SpatialGrid | 0.21925 | -0.00239 | 4.756% | 0.039% |
| VC_NoInteraction | 0.21925 | -0.00239 | 4.948% | 0.026% |
| VC_ShuffledGrid | 0.17069 | -0.00066 | 4.106% | -0.006% |
| TAPD_RateDeconv | 0.22708 | -0.05717 | 5.462% | -39.824% |
| TAPD_EB_Context | 0.22708 | -0.05717 | 5.328% | -33.632% |
| TAPD_RateDeconv_EqualRate | 0.22708 | -0.05442 | 5.462% | -36.955% |
| TAPD_RateDeconv_EqualRate_EB_Context | 0.22708 | -0.05442 | 5.328% | -31.215% |
| G_inf_NonlinearProbe | 0.22708 | 0.00000 | 5.520% | -2.345% |
| Combined_BestMean_BestWithin | 0.21467 | -0.00119 | 4.756% | 0.039% |

## D2 Mean error attribution

| Arm | 6 patients | 12 patients | 18 patients | Drop 12 → 18 | 95% CI | ≥10% |
|---|---:|---:|---:|---:|---:|---|
| CGL | 0.46534 | 0.42835 | 0.40830 | 4.68% | [3.40%, 6.04%] | False |
| TAPD_RateDeconv | 0.57659 | 0.50280 | 0.46359 | 7.80% | [6.21%, 9.55%] | False |
| TAPD_RateDeconv_EqualRate | 0.56502 | 0.49750 | 0.46178 | 7.18% | [5.60%, 8.81%] | False |
| TwoLevel_Quantiles | 0.50622 | 0.47610 | 0.43765 | 8.08% | [4.50%, 11.26%] | False |

| Training mean PC rank | Held-out projection residual MSE | 95% CI |
|---:|---:|---:|
| 3 | 0.34357 | [0.30242, 0.38784] |
| 5 | 0.30913 | [0.27193, 0.34948] |
| 10 | 0.26305 | [0.23297, 0.29648] |

| Residual PC | Share | Technical R² | Marker R² | Joint R² | Partial technical R² | Partial marker R² |
|---|---:|---:|---:|---:|---:|---:|
| PC1 | 18.71% | 22.68% | 5.52% | 26.24% | 21.89% | 4.54% |
| PC2 | 15.43% | 15.10% | 7.53% | 20.92% | 14.51% | 6.86% |
| PC3 | 11.42% | 16.24% | 7.05% | 22.12% | 16.37% | 7.12% |
| PC4 | 7.65% | 2.58% | 10.46% | 11.90% | 1.59% | 9.59% |
| PC5 | 6.63% | 5.59% | 3.75% | 9.33% | 5.75% | 3.91% |

## D3 STNet programs and patient-level directions

| Arm | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | Paired FEVE gain [95% CI] | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base_CGL_Ridge | 15.078% | 54.733% | 23.651% | 22.822% | 11.328% | 7.295% | 11.648% | 4.538% | -0.376% [-0.850%, 0.227%] | 12/23 |
| CGL | 15.190% | 54.511% | 18.864% | 21.860% | 10.218% | 2.215% | 4.138% | -0.003% | -3.388% [-4.754%, -1.972%] | 2/23 |
| StrongDecoupledRidge | 15.078% | 54.733% | 23.651% | 22.822% | 11.328% | 7.295% | 11.648% | 4.538% | -0.376% [-0.850%, 0.227%] | 12/23 |
| CGL_MatchedCLS | 15.063% | 53.469% | 15.398% | 17.380% | 3.024% | -17.305% | -0.861% | -3.442% | -8.922% [-12.875%, -5.690%] | 2/23 |
| CLS_Dist_Control | 15.522% | 54.643% | 23.217% | 23.286% | 10.519% | 3.540% | 12.342% | 4.225% | -0.850% [-1.272%, -0.471%] | 4/23 |
| Token_Linear_L1 | 15.585% | 55.465% | 23.925% | 24.036% | 12.049% | 5.965% | 12.436% | 4.637% | — | — |
| TwoLevel_Quantiles | 16.035% | 55.325% | 23.812% | 23.241% | 11.269% | 5.001% | 11.450% | 4.469% | -0.437% [-0.730%, -0.149%] | 8/23 |
| K1_RFF_DistReg | 15.848% | 55.484% | 23.792% | 24.051% | 11.717% | 4.990% | 12.509% | 4.575% | -0.142% [-0.406%, 0.062%] | 7/23 |
| VC_SpatialGrid | 16.348% | 55.561% | 23.759% | 22.430% | 10.929% | 5.882% | 12.041% | 4.455% | -0.337% [-0.759%, 0.158%] | 10/23 |
| VC_NoInteraction | 15.827% | 54.665% | 23.914% | 22.658% | 11.505% | 6.652% | 11.613% | 4.467% | -0.350% [-0.698%, 0.075%] | 10/23 |
| VC_ShuffledGrid | 16.091% | 55.169% | 23.691% | 22.509% | 11.203% | 6.150% | 11.822% | 4.410% | -0.382% [-0.764%, 0.082%] | 10/23 |
| TAPD_RateDeconv | -3.399% | 38.291% | -10.613% | -22.467% | -17.234% | -67.384% | -59.963% | -24.727% | -40.199% [-47.351%, -34.798%] | 0/23 |
| TAPD_EB_Context | -9.253% | 41.121% | -2.036% | -21.134% | -15.998% | -47.117% | -39.738% | -23.811% | -34.008% [-39.605%, -29.403%] | 0/23 |
| TAPD_RateDeconv_EqualRate | -2.638% | 38.350% | -8.280% | -19.599% | -13.613% | -61.251% | -55.574% | -21.941% | -37.331% [-43.662%, -32.370%] | 0/23 |
| TAPD_RateDeconv_EqualRate_EB_Context | -8.907% | 41.320% | -0.417% | -18.447% | -13.442% | -40.504% | -37.174% | -21.060% | -31.591% [-36.776%, -27.275%] | 0/23 |
| G_inf_NonlinearProbe | 16.120% | 54.969% | 21.640% | 20.448% | 8.050% | 4.541% | 7.470% | -0.907% | -2.721% [-4.605%, -0.906%] | 8/23 |
| Combined_BestMean_BestWithin | 16.348% | 55.561% | 23.759% | 22.430% | 10.929% | 5.882% | 12.041% | 4.455% | -0.337% [-0.759%, 0.158%] | 10/23 |

| Arm | BC23209 | BC23268 | BC23269 | BC23270 | BC23272 | BC23277 | BC23287 | BC23288 | BC23377 | BC23450 | BC23506 | BC23508 | BC23567 | BC23803 | BC23810 | BC23895 | BC23901 | BC23903 | BC23944 | BC24044 | BC24105 | BC24220 | BC24223 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base_CGL_Ridge | 15.70% | 26.60% | 2.09% | -0.63% | 18.36% | 15.80% | 25.26% | 6.90% | 8.30% | 5.67% | 1.67% | 30.10% | 16.22% | 11.59% | 12.01% | 1.23% | 14.29% | 26.70% | 13.40% | 23.67% | 14.93% | 26.94% | 19.34% |
| CGL | 15.76% | 27.27% | 4.75% | -7.07% | 15.32% | 6.26% | 23.66% | 1.92% | 5.22% | -1.69% | -4.24% | 26.09% | 13.86% | 3.18% | 2.70% | -10.40% | 8.84% | 29.31% | 4.25% | 23.59% | 10.76% | 21.20% | 17.20% |
| StrongDecoupledRidge | 15.70% | 26.60% | 2.09% | -0.63% | 18.36% | 15.80% | 25.26% | 6.90% | 8.30% | 5.67% | 1.67% | 30.10% | 16.22% | 11.59% | 12.01% | 1.23% | 14.29% | 26.70% | 13.40% | 23.67% | 14.93% | 26.94% | 19.34% |
| CGL_MatchedCLS | 3.99% | 27.48% | 1.67% | -13.82% | 7.21% | -19.80% | 16.29% | -26.23% | 3.58% | -7.99% | -12.93% | 27.63% | 12.43% | -6.29% | -4.01% | -30.64% | -2.00% | 29.42% | -9.99% | 16.27% | 2.36% | 16.16% | 18.74% |
| CLS_Dist_Control | 15.11% | 26.32% | -1.00% | -1.79% | 18.29% | 13.82% | 22.25% | 3.29% | 6.31% | 3.67% | -1.37% | 30.30% | 16.82% | 11.20% | 9.27% | -2.09% | 13.95% | 27.52% | 12.65% | 23.98% | 14.70% | 25.95% | 19.39% |
| Token_Linear_L1 | 17.40% | 27.62% | -0.38% | -2.07% | 18.69% | 13.16% | 25.85% | 4.41% | 7.52% | 4.30% | 0.20% | 30.94% | 16.55% | 12.00% | 10.85% | -0.17% | 14.09% | 28.57% | 12.08% | 24.52% | 17.02% | 26.72% | 19.90% |
| TwoLevel_Quantiles | 16.34% | 27.44% | -1.24% | -2.38% | 18.20% | 13.97% | 24.17% | 3.21% | 7.73% | 3.53% | 0.70% | 30.50% | 16.05% | 12.00% | 9.39% | -1.35% | 14.78% | 28.08% | 12.43% | 24.91% | 16.30% | 26.90% | 19.59% |
| K1_RFF_DistReg | 17.82% | 27.99% | -1.89% | -2.50% | 18.47% | 11.92% | 25.39% | 3.20% | 7.01% | 4.23% | 0.56% | 30.92% | 15.96% | 11.70% | 10.26% | -1.17% | 14.26% | 28.93% | 11.17% | 24.08% | 17.40% | 26.65% | 20.08% |
| VC_SpatialGrid | 15.98% | 27.28% | 2.54% | -1.82% | 18.23% | 13.43% | 24.16% | 6.48% | 8.28% | 5.02% | -1.64% | 30.27% | 16.13% | 11.35% | 10.27% | 0.68% | 14.59% | 27.94% | 12.81% | 24.77% | 15.40% | 26.63% | 19.46% |
| VC_NoInteraction | 15.91% | 27.09% | 0.27% | -1.67% | 18.17% | 14.75% | 25.00% | 7.03% | 8.14% | 5.02% | -0.85% | 30.13% | 16.28% | 11.49% | 10.70% | 0.58% | 14.42% | 27.75% | 13.10% | 24.33% | 15.42% | 27.07% | 19.26% |
| VC_ShuffledGrid | 15.82% | 27.18% | 2.30% | -1.80% | 18.42% | 14.46% | 24.37% | 6.48% | 8.15% | 5.03% | -0.99% | 30.11% | 16.25% | 11.31% | 10.47% | 0.85% | 14.41% | 27.88% | 13.47% | 24.13% | 15.35% | 26.84% | 18.94% |
| TAPD_RateDeconv | -10.75% | 0.16% | -37.51% | -72.39% | -31.24% | -79.79% | -19.44% | -34.41% | -31.96% | -70.27% | -39.07% | -6.48% | -12.35% | -52.17% | -44.31% | -53.84% | -21.12% | 3.84% | -59.67% | -17.39% | -16.12% | -10.18% | -24.39% |
| TAPD_EB_Context | -2.61% | -4.09% | -34.67% | -69.23% | -27.57% | -35.30% | -21.14% | -30.39% | -35.99% | -51.66% | -29.62% | 1.48% | -9.21% | -37.28% | -35.08% | -54.12% | -14.40% | 10.89% | -30.87% | -17.41% | -11.76% | -6.66% | -19.78% |
| TAPD_RateDeconv_EqualRate | -10.84% | 1.79% | -33.44% | -63.88% | -27.42% | -68.08% | -17.27% | -31.87% | -27.06% | -61.58% | -40.97% | -4.04% | -11.19% | -51.28% | -38.20% | -51.71% | -17.85% | 5.85% | -50.87% | -16.53% | -13.04% | -6.10% | -22.19% |
| TAPD_RateDeconv_EqualRate_EB_Context | -2.19% | -2.61% | -31.59% | -61.68% | -23.88% | -36.75% | -17.35% | -28.94% | -31.58% | -44.39% | -29.38% | 4.43% | -7.78% | -36.41% | -30.38% | -50.98% | -10.84% | 12.35% | -25.84% | -16.84% | -8.05% | -3.23% | -18.27% |
| G_inf_NonlinearProbe | 18.39% | 24.46% | 5.65% | -2.57% | 16.34% | 17.42% | 20.53% | 4.90% | 5.22% | 2.57% | 2.37% | 21.62% | 11.00% | 7.21% | 11.05% | -4.23% | 13.52% | 30.49% | 8.92% | 26.32% | 14.74% | 12.54% | 14.75% |
| Combined_BestMean_BestWithin | 15.98% | 27.28% | 2.54% | -1.82% | 18.23% | 13.43% | 24.16% | 6.48% | 8.28% | 5.02% | -1.64% | 30.27% | 16.13% | 11.35% | 10.27% | 0.68% | 14.59% | 27.94% | 12.81% | 24.77% | 15.40% | 26.63% | 19.46% |

## D3 HER2ST programs and patient-level directions

| Arm | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | Paired FEVE gain [95% CI] | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base_CGL_Ridge | 6.195% | 57.687% | 7.644% | 25.388% | 13.520% | 1.939% | 11.476% | 7.475% | -3.766% [-8.864%, 1.331%] | 2/4 |
| CGL | 9.026% | 61.843% | 5.444% | 30.398% | 16.205% | 6.084% | 21.057% | 3.736% | -0.653% [-4.370%, 3.064%] | 2/4 |
| StrongDecoupledRidge | 6.195% | 57.687% | 7.644% | 25.388% | 13.520% | 1.939% | 11.476% | 7.475% | -3.766% [-8.864%, 1.331%] | 2/4 |
| CGL_MatchedCLS | 12.730% | 60.118% | 8.900% | 27.029% | 24.616% | 8.443% | 21.694% | 7.708% | — | — |
| CLS_Dist_Control | 7.463% | 58.040% | 8.570% | 26.792% | 14.871% | 3.272% | 10.262% | 7.515% | -3.222% [-8.126%, 1.681%] | 2/4 |
| Token_Linear_L1 | 7.707% | 60.613% | 9.382% | 27.735% | 15.874% | 3.050% | 12.879% | 9.196% | -1.844% [-6.543%, 2.855%] | 2/4 |
| TwoLevel_Quantiles | 8.232% | 60.202% | 8.575% | 28.728% | 15.508% | 2.894% | 10.029% | 8.472% | -2.505% [-7.777%, 2.768%] | 2/4 |
| K1_RFF_DistReg | 7.984% | 60.093% | 9.534% | 28.448% | 16.013% | 3.132% | 13.326% | 8.734% | -1.900% [-6.719%, 2.919%] | 2/4 |
| VC_SpatialGrid | 9.095% | 60.971% | 9.244% | 25.786% | 16.638% | 5.610% | 10.425% | 8.822% | -2.755% [-7.482%, 1.409%] | 2/4 |
| VC_NoInteraction | 7.321% | 59.612% | 7.938% | 25.621% | 14.846% | 3.130% | 10.968% | 7.975% | -3.164% [-7.883%, 1.555%] | 2/4 |
| VC_ShuffledGrid | 8.617% | 60.460% | 8.952% | 26.283% | 15.971% | 5.142% | 10.555% | 8.313% | -2.846% [-7.473%, 1.484%] | 2/4 |
| TAPD_RateDeconv | -5.721% | 60.009% | -9.563% | 22.983% | 11.045% | -8.220% | 10.316% | -16.826% | -12.589% [-14.375%, -9.190%] | 0/4 |
| TAPD_EB_Context | -13.474% | 62.074% | -16.866% | 23.689% | 6.291% | -20.315% | 14.199% | -18.802% | -15.302% [-18.650%, -11.811%] | 0/4 |
| TAPD_RateDeconv_EqualRate | -4.990% | 59.310% | -8.191% | 25.281% | 11.494% | -6.374% | 10.978% | -16.685% | -11.609% [-13.784%, -9.131%] | 0/4 |
| TAPD_RateDeconv_EqualRate_EB_Context | -13.610% | 61.453% | -16.532% | 25.365% | 6.020% | -19.101% | 14.426% | -19.025% | -15.098% [-18.729%, -11.467%] | 0/4 |
| G_inf_NonlinearProbe | 12.837% | 62.174% | 11.574% | 32.876% | 19.373% | 12.343% | 17.235% | 7.263% | 1.962% [-2.701%, 9.928%] | 1/4 |
| Combined_BestMean_BestWithin | 9.095% | 60.971% | 9.244% | 25.786% | 16.638% | 5.610% | 10.425% | 8.822% | -2.755% [-7.482%, 1.409%] | 2/4 |

| Arm | D1 | B1 | C1 | A1 |
|---|---:|---:|---:|---:|
| Base_CGL_Ridge | 9.42% | 16.03% | 13.46% | 21.85% |
| CGL | 11.86% | 19.81% | 18.66% | 22.87% |
| StrongDecoupledRidge | 9.42% | 16.03% | 13.46% | 21.85% |
| CGL_MatchedCLS | 7.25% | 22.93% | 24.28% | 21.36% |
| CLS_Dist_Control | 9.78% | 16.77% | 14.19% | 22.20% |
| Token_Linear_L1 | 12.01% | 17.58% | 16.55% | 22.30% |
| TwoLevel_Quantiles | 11.18% | 17.53% | 14.13% | 22.97% |
| K1_RFF_DistReg | 11.82% | 17.67% | 16.11% | 22.63% |
| VC_SpatialGrid | 9.32% | 19.32% | 14.06% | 22.10% |
| VC_NoInteraction | 9.51% | 17.17% | 14.28% | 22.21% |
| VC_ShuffledGrid | 9.36% | 18.83% | 14.03% | 22.22% |
| TAPD_RateDeconv | -0.23% | 8.80% | 9.86% | 7.03% |
| TAPD_EB_Context | -2.38% | 3.99% | 5.92% | 7.08% |
| TAPD_RateDeconv_EqualRate | -0.44% | 9.47% | 10.17% | 10.18% |
| TAPD_RateDeconv_EqualRate_EB_Context | -4.49% | 3.90% | 5.86% | 10.16% |
| G_inf_NonlinearProbe | 20.94% | 21.57% | 22.96% | 18.20% |
| Combined_BestMean_BestWithin | 9.32% | 19.32% | 14.06% | 22.10% |

G_inf seed-4201 half-B variance-corrected program FEVE 16.684% with patient bootstrap 95% CI [11.634%, 20.839%].

## Execution audit

- Wall time 3400.5 s. Main peak working set 2.646 GB.
- Compact bank 0.998 GB. The main process read each token archive once.
- Worker configurations and native thread counters are recorded in JSON.
- Per-gene, per-patient and per-section errors, Last–Penrose bounds, fission estimates and all paired comparison statistics are recorded in JSON.

## Prespecified Go / Pivot decisions

| Gate | Arm | Passed | Component gates |
|---|---|---|---|
| Algorithm Go | TAPD_RateDeconv | False | st_feve=False, ci_positive=False, wins=False, within_mse=False, external_feve=False, external_wins=False |
| Algorithm Go | TAPD_RateDeconv_EqualRate | False | st_feve=False, ci_positive=False, wins=False, within_mse=False, external_feve=False, external_wins=False |
| Algorithm Go | K1_RFF_DistReg | False | st_feve=False, ci_positive=False, wins=False, within_mse=False, external_feve=False, external_wins=False |
| Algorithm Go | VC_SpatialGrid | False | st_feve=False, ci_positive=False, wins=False, within_mse=True, external_feve=False, external_wins=False |
| Mean Go | TwoLevel_Quantiles | False | mean_mse=False, ci_positive=False, wins=False, beats_l1=True, external_wins=False, moderate=False, below_convex_reference=False |
| Mean Go | TAPD_RateDeconv | False | mean_mse=False, ci_positive=False, wins=False, beats_l1=False, external_wins=False, moderate=False, below_convex_reference=False |
| Mean Go | TAPD_RateDeconv_EqualRate | False | mean_mse=False, ci_positive=False, wins=False, beats_l1=False, external_wins=False, moderate=False, below_convex_reference=False |
| Feature-Only | Comparison matrix | False | See the registered thresholds below. |
| Info-Limit Pivot | Comparison matrix | False | See the registered thresholds below. |

- Algorithm Go requires ≥23.89% STNet FEVE, positive L1 paired CI lower bound, ≥16/23 L1 wins, within MSE ≤0.71153, >21.405% external FEVE and ≥3/4 external wins versus CGL_MatchedCLS.
- Mean Go requires MSE ≤0.3698, positive lower paired CI and ≥16/23 wins versus Base, lower MSE than L1, and ≥3/4 external wins versus Base. The secondary 0.39 and reference 0.27251 are reported.
- Info-Limit Pivot uses maximum FEVE ≤22%, probe gain versus L1 <1 pp and maximum D1 value ≤1 pp.
