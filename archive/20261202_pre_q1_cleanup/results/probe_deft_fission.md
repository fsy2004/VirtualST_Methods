# P0 DEFT and FISSION-FEVE

STNet includes 23 patients, 67 sections and 30,187 spots. HER2ST includes A1, B1, C1 and D1 and 125 common scored genes. Runtime was 486.4 s and peak process working set was 2.513 GB.

## Assumptions & Choices

| Choice | Implementation |
|---|---|
| Assay and panels | Native integer counts and all available spots. Denominator sums every native column and clamps at one. top250_mean uses pooled training spots and stable Ensembl tie-breaking. Every inner and outer training partition ranks its own panel. |
| Patient independence | STNet outer seed 42 and inner seed 42 + one-based fold. P1 and Stage 2A split and panel receipts are checked. OOF losses weight observed cells within patients and then patients equally. Paired bootstrap resamples patients 10,000 times with seed 1729. |
| P1 replay | Original CLS-only CGL and Stage 2A StrongDecoupledRidge refit from the same training partitions and stored nested penalties using NumPy. Matched CGL uses patient-weighted slide means, spot-weighted within loss, multipliers 2 and 8, and penalties 0.1, 1 and 10. The Strong spatial penalty search replays the Stage 2A 0.1 to 1e5 decade grid. |
| H&E features | All 768 frozen Kaiko CLS channels at local, Euclidean 6-NN and 18-NN scales. Center each spatial block over the section and fit scales on training data. Slide depth uses CLS mean/SD and log spot count plus median log 6-NN density. The SPD arm adds means, SD and 10/90% quantiles of log covariance trace in log-matrix coordinates and leading three logged eigenvalues in a 12-dimensional fixed projection, ridge 1e-4, at up to 48 equally spaced spots per slice. Projection seed 419. T2 uses the common CLS-only bank. |
| DEFT NB | Predict native count log ratios relative to other from H&E CLS mean/SD by weighted Ridge (alpha 100, pseudocount 0.5). Fit one NB size per gene and other from training-only within-section moment residuals with size bounds 0.05 and 1e5. The independent NB model fixes composition within each section. The exponential of log depth sets expected total intensity and the PGF uses the random total for normalization. |
| Depth calibration | Center at the equal-patient training log median. Select slide block and Ridge penalty and spot Ridge penalty in grouped CV over 0.1, 1, 10, 100, 1e3, 1e4. Posterior uses a Gaussian centered at H&E log-median prediction with variance from cross-fitted residual MSE and seven Gauss–Hermite nodes. The centered spatial plug-in around predicted mean log depth uses 21 interpolation knots. |
| Alignment | SVD uses the intersection across all outer panels and test-slide observation masks. Center residual columns across rows. Equal weight per slide within patient. Align the singular-pair sign to the averaged analytic direction. Depth correlations use the matching slide or patient log median. |
| Fission estimand | Five fixed seeds 4201–4205 with slide-specific CRC32. Thin the full native integer table before extracting any panel. Sum each native half library separately. Retained panel counts and half libraries are invariant to panel selection. Conditional independence requires fixed-intensity independent Poisson sampling. |
| Variance bridge | Compute half-depth variance directly by half disagreement. Compare against half-depth S4/S3. Calculate full-depth S4/S3 independently. The fission-to-full bridge multiplies by the ratio of full and half LP midpoints. The bridge is LP-calibrated and shares information with the resulting full-depth check. Use an unscaled full-depth LP interval for latent risk on the full target. |
| Programs and FEVE | Use eight training-only PCs of patient-weighted centered log-CPM covariance. Restrict rows of the training loadings to observed genes. Aggregate moment numerators and denominators before taking ratios. FEVE and deattenuated r are plug-in ratios with undefined cases omitted and finite estimates kept unclipped. r ceiling is the estimated reliability square root on half-depth observations. |
| GD RRR | On an orthonormal training feature projection, whiten genes by channelwise fission SD calibrated to full depth. Use the known-noise rectangular Gavish–Donoho Frobenius shrinker and apply its response contraction to the base Ridge prediction. Train-only CV selects Ridge alpha in 0.1, 1, 10, 100 and rank cap in 8, 32, 128, 250. Diagonal whitening gives an approximate spiked-noise model under heteroscedastic spatial counts. |
| Curds & Whey | Use eigencoordinates of regularized CCA between the fitted Ridge responses and training responses. Apply positive-part C&W-GCV factors. Grouped CV selects Ridge alpha over 0.1, 1, 10, 100 and effective df multiplier over 0.25, 1, 4, 16, 64. Leverage is multiplier times mean Ridge smoother eigenvalue divided by distinct training patients, capped at 0.8. |
| External | Only HER2ST A1, B1, C1 and D1. Average five STNet-only frozen predictions and score the intersection of all five fold panels and four measured external panels after reciprocal unique offline HGNC mapping from P1. Use the first STNet fold PC loadings restricted to this intersection. Full H&E nodes enter prediction and RNA rows are paired after prediction. |
| Decisions | T1 shares use centered SVD. T2 gate uses the change in the macro of eight half-depth program FEVE ratios, relative to a positive Ridge FEVE. For the qualitative practical-gain criterion, use a 1% relative within-MSE margin and require both upper 95% confidence limits to fall below it. This operational margin was supplied when interpreting the results. |

## T1.1 P1 replay and residual spectrum

| P1 arm | Mean MSE | Total MSE | Within MSE | Within r | Largest absolute replay discrepancy |
|---|---:|---:|---:|---:|---:|
| CGL | 0.41083 | 1.12736 | 0.71654 | 0.12790 | 4.4e-10 |
| StrongDecoupledRidge | 0.43357 | 1.14510 | 0.71153 | 0.14299 | 8.71e-10 |

| Residual matrix | PC1 / PC2 / PC3 variance | Cumulative 1 / 2 / 3 | Absolute cosine | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|---:|
| slides 67 x 218 | 17.55% / 15.31% / 12.56% | 17.55% / 32.86% / 45.42% | 0.30590 | 0.06949 | 0.05455 |
| patients 23 x 218 | 17.43% / 16.19% / 12.88% | 17.43% / 33.62% / 46.50% | 0.19724 | -0.08317 | -0.12055 |

## T1.2 Privileged diagnostics

The scalar uses exactly one fitted coefficient on each test section. Both diagnostics use training/H&E-derived proportions and dispersions. They consume held-out RNA during diagnosis.

| Arm | Slide-mean MSE | Reduction | Paired gain 95% CI | Relative reduction 95% CI | Patient wins | Below 0.2725 |
|---|---:|---:|---:|---:|---:|---|
| Depth_1Scalar_Privileged | 0.38759 | 5.66% | [0.01304, 0.03620] | [3.27%, 8.52%] | 23/23 | False |
| Depth_Exact_Privileged | 0.39712 | 3.34% | [0.00216, 0.02965] | [0.53%, 7.00%] | 20/23 | False |

## T1.3 Held-out depth prediction

| H&E features | Target | Patient R² | Pearson r | Spearman rho |
|---|---|---:|---:|---:|
| nested_choice | median | 0.35876 | 0.61132 | 0.64427 |
| nested_choice | mean_log | 0.36975 | 0.61740 | 0.64526 |
| cls_geometry | median | 0.37283 | 0.62845 | 0.65711 |
| cls_geometry | mean_log | 0.37359 | 0.62149 | 0.64229 |
| cls_geometry_spd | median | 0.35792 | 0.61072 | 0.64427 |
| cls_geometry_spd | mean_log | 0.36899 | 0.61683 | 0.64526 |
| Centered CLS local + 6-NN + 18-NN | Within log depth | 0.12569 | 0.33999 | NA |

## T1.4 H&E-only deployment and frozen transfer

| Cohort / arm | Slide-mean MSE | Total MSE | Within r | Paired mean-MSE gain CI | Paired total-MSE gain CI | Paired within-r gain CI |
|---|---:|---:|---:|---:|---:|---:|
| STNet / CGL | 0.41083 | 1.12736 | 0.12790 | — | — | — |
| STNet / DEFT_Linear | 0.41075 | 1.12728 | 0.12790 | [-0.00426, 0.00457] | [-0.00426, 0.00457] | [-0.00000, 0.00000] |
| STNet / DEFT_PlugIn | 0.41087 | 1.12741 | 0.12790 | [-0.00487, 0.00470] | [-0.00487, 0.00470] | [-0.00000, 0.00000] |
| STNet / DEFT_Posterior | 0.41021 | 1.12674 | 0.12790 | [-0.00544, 0.00707] | [-0.00544, 0.00707] | [-0.00000, 0.00000] |
| STNet / DEFT_Posterior_Delta | 0.41021 | 1.13201 | 0.12266 | [-0.00544, 0.00707] | [-0.01316, 0.00510] | [-0.01189, 0.00178] |
| STNet / DEFT_Plus_CW | 0.41021 | 1.12115 | 0.14622 | [-0.00544, 0.00707] | [0.00005, 0.01277] | [0.01415, 0.02268] |
| HER2ST / CGL | 0.47304 | 1.18971 | 0.15611 | — | — | — |
| HER2ST / DEFT_Linear | 0.47063 | 1.18730 | 0.15611 | [-0.01411, 0.01935] | [-0.01411, 0.01935] | [-0.00000, 0.00000] |
| HER2ST / DEFT_PlugIn | 0.46968 | 1.18635 | 0.15611 | [-0.00730, 0.01656] | [-0.00730, 0.01656] | [-0.00000, 0.00000] |
| HER2ST / DEFT_Posterior | 0.47187 | 1.18853 | 0.15611 | [-0.00673, 0.00942] | [-0.00673, 0.00942] | [-0.00000, 0.00000] |
| HER2ST / DEFT_Posterior_Delta | 0.47185 | 1.18812 | 0.16206 | [-0.00672, 0.00946] | [-0.00592, 0.00899] | [-0.00353, 0.01543] |
| HER2ST / DEFT_Plus_CW | 0.47189 | 1.18852 | 0.16489 | [-0.00671, 0.00931] | [-0.00636, 0.01242] | [-0.00002, 0.01954] |

## T2.1 Fission and Last–Penrose

For half-depth transforms A and B and within-slide centering P, the conditional expectation of mean[(Pp−PA)(Pp−PB)] equals mean[(Pp−Pm½)²] under independent Poisson thinning. The expected half disagreement mean[(PA−PB)²]/2 is the observation variance after centering. For each gene, split the native library into its count and the complementary count. The order-k Poisson difference term sums squared mixed backward differences of log-CPM weighted by the corresponding binomial count coefficients. The alternating series through orders 4 and 3 gives S4 and S3, which bracket expected noise. The within-centering multiplier is 1−1/n. Full-depth latent risk is bracketed by observed within MSE minus S3 and minus S4. The log transform and the changing denominator affect the depth ratio, especially at small counts. The linear variance rule Vfull=Vhalf/2 is checked as a separate approximation.

| STNet variance diagnostic | Estimate | Patient bootstrap 95% CI |
|---|---:|---:|
| fission_half | 0.96772 | [0.85643, 1.08208] |
| half_lower | 0.95181 | [0.84118, 1.06525] |
| half_upper | 0.99970 | [0.88568, 1.11620] |
| full_lower | 0.54524 | [0.46031, 0.63733] |
| full_upper | 0.57338 | [0.48428, 0.67013] |
| naive_half_variance | 0.48386 | [0.42822, 0.54104] |
| lp_scaled_fission_full | 0.55474 | [0.46838, 0.64868] |
| full_half_ratio | 0.55454 | [0.52838, 0.58511] |

The previous project endpoints were 0.545242 and 0.573377. The JSON gives paired half-depth disagreement checks, full-depth bridge gaps and patient-level full-depth risk bounds.

## T2.2 Same-feature response heads

| Cohort / arm | Within MSE | Within r | Half risk gene / PC | Half FEVE gene / PC | Deattenuated r gene / PC | Ceiling gene / PC | Observed PC r | Full-depth latent risk interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STNet / StrongDecoupledRidge | 0.71153 | 0.14299 | 0.17880 / 2.41551 | 0.09062 / 0.18886 | 0.28837 / 0.41202 | 0.41170 / 0.75172 | 0.33036 | [0.13816, 0.16629] |
| STNet / CGL | 0.71654 | 0.12790 | 0.18333 / 2.44400 | 0.06448 / 0.15874 | 0.26347 / 0.37835 | 0.41170 / 0.75172 | 0.30361 | [0.14316, 0.17129] |
| STNet / CGL_MatchedCLS | 0.72698 | 0.11863 | 0.19394 / 2.49954 | -0.00023 / 0.10341 | 0.24060 / 0.37360 | 0.41170 / 0.75172 | 0.30139 | [0.15361, 0.18174] |
| STNet / Fission_RRR_GD | 0.71072 | 0.14711 | 0.17802 / 2.41829 | 0.09571 / 0.18812 | 0.29750 / 0.41199 | 0.41170 / 0.75172 | 0.33062 | [0.13735, 0.16548] |
| STNet / Fission_CurdsAndWhey | 0.71095 | 0.14622 | 0.17835 / 2.42742 | 0.09394 / 0.18777 | 0.29398 / 0.41210 | 0.41170 / 0.75172 | 0.33093 | [0.13757, 0.16570] |
| STNet / DEFT_Plus_CW | 0.71095 | 0.14622 | 0.17835 / 2.42742 | 0.09394 / 0.18777 | 0.29398 / 0.41210 | 0.41170 / 0.75172 | 0.33093 | [0.13757, 0.16570] |
| HER2ST / StrongDecoupledRidge | 0.71744 | 0.15690 | 0.25833 / 1.80362 | -0.80230 / 0.16415 | 0.24187 / 0.39706 | 0.49215 / 0.84041 | 0.34352 | [0.21066, 0.23207] |
| HER2ST / CGL | 0.71667 | 0.15611 | 0.25575 / 1.73832 | -1.42463 / 0.19224 | 0.25820 / 0.41401 | 0.49215 / 0.84041 | 0.34847 | [0.20989, 0.23131] |
| HER2ST / CGL_MatchedCLS | 0.72369 | 0.14716 | 0.26031 / 1.68767 | -1.77562 / 0.21405 | 0.25793 / 0.44856 | 0.49215 / 0.84041 | 0.35906 | [0.21691, 0.23833] |
| HER2ST / Fission_RRR_GD | 0.71662 | 0.16480 | 0.25748 / 1.80871 | -0.75932 / 0.15903 | 0.25491 / 0.39117 | 0.49215 / 0.84041 | 0.34131 | [0.20984, 0.23126] |
| HER2ST / Fission_CurdsAndWhey | 0.71663 | 0.16489 | 0.25752 / 1.80809 | -0.74885 / 0.16020 | 0.25638 / 0.39774 | 0.49215 / 0.84041 | 0.34455 | [0.20985, 0.23127] |
| HER2ST / DEFT_Plus_CW | 0.71663 | 0.16489 | 0.25752 / 1.80809 | -0.74885 / 0.16020 | 0.25638 / 0.39774 | 0.49215 / 0.84041 | 0.34455 | [0.20985, 0.23127] |

The archived P1 FixedEffectPoisson + V_i observed within MSE is 0.72098 and within r is 0.09190. The same-patient full-depth risk bracket is [0.14760, 0.17573] and pooled FEVE bracket is [0.05858, 0.06897]. The P1 receipt stores aggregate errors. Half-depth, gene-wise and program-wise scores for this arm require aligned spot predictions.

| STNet vs same-feature Ridge | Within MSE gain | Paired 95% CI | Wins | Relative program FEVE gain | External within MSE gain |
|---|---:|---:|---:|---:|---:|
| CGL_MatchedCLS | -0.01545 | [-0.01822, -0.01282] | 1/23 | -45.24754% | -0.00626 |
| Fission_RRR_GD | 0.00081 | [0.00059, 0.00101] | 21/23 | -0.39586% | 0.00081 |
| Fission_CurdsAndWhey | 0.00059 | [0.00021, 0.00093] | 18/23 | -0.57783% | 0.00080 |
| DEFT_Plus_CW | 0.00059 | [0.00021, 0.00093] | 18/23 | -0.57783% | 0.00080 |

Primary method references

- [Last and Penrose, Lectures on the Poisson Process](https://stoch.math.kit.edu/img/Last/lastpenrose2017.pdf)
- [Gavish and Donoho, Optimal Shrinkage of Singular Values](https://arxiv.org/abs/1405.7511)
- [Breiman and Friedman, Predicting Multivariate Responses in Multiple Linear Regression](https://www.stat.berkeley.edu/users/breiman/curds-whey-all.pdf)

## Prespecified Go / Kill decisions

| Probe | Go | Partial / Kill | Observed | Decision |
|---|---|---|---|---|
| T1 DEFT | Scalar reduction ≥30% and MSE ≤0.2876, cosine ≥0.60, patient depth R² ≥0.30 | Partial / Mechanistic requires reduction ≥30% and cosine ≥0.60 with R² <0.30. Kill if reduction <10%. | Reduction 5.66%, MSE 0.38759, cosine 0.30590, R² 0.35876 | Kill |
| T2 FISSION-FEVE + spectral shrinkage | Positive paired 95% CI, r ≥0.16, program FEVE gain ≥25%, ≥16/23 wins, HER2ST same direction | Kill if both matched shrinkage heads show no material within-MSE gain | Relative-gain CI upper ends 0.16% (GD), 0.15% (C&W) | Kill |

The tested scalar depth direction accounts for less than 10% of section-mean error. Residual biological and other technical variation remain possible.
These shrinkage heads leave the within-section bottleneck largely intact with the tested frozen H&E representation. The conditional-Poisson half-depth fission estimand remains available for evaluating new representations.
