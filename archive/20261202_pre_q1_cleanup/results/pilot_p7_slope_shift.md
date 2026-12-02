# P7 — Cross-patient slope shift

## Assumptions & Choices

| Item | Choice |
|---|---|
| Assay and scoring | P5/P6 native log1p CPM, masked top250_mean panels, 5 fissions, ordered Top-8 axes and patient moment aggregation. P5 transfer uses the first-fold loading restricted to 125 genes. |
| Folds and seed | P5 outer 5 at 42, with 18–19 source patients; historical 3 inner at 42+fold for L1 replay and StableSlope; an additional 5-way split at 42+fold for ensembles and amplitude. Token projection uses 419; per-fold diagnostics use 419+100×fold; patient bootstrap and Mantel use 1729. |
| Shared level | Each outer CGL prediction supplies the slide mean for every P7 arm. The historical 0.41083 is the STNet between-slide MSE, not a per-slide offset. External models are averaged after gene alignment. |
| Token storage | The on-disk float16 64D per-token projection is transient. Cache stores float32 768D mean/SD, projected mean and quantiles, grid roughness, fold histograms as uint8 counts, and float32 frozen probe RFF axes. |
| A1 | Within-section moments are spot×observed-gene weighted inside patient. Polar stretch is from the raw cross-covariance. Report proper plane angles and the reflection flag separately. |
| A2 | Twenty iid Gaussian and twenty within-section graph spectral sign randomizations per fold on identical spots, weights and rank. The spatial null preserves every Laplacian spectral cross-moment. Use the larger mean null for the pivot. |
| A3 | Use all 65 unordered pairs in both directions, training half-A residual ridge, lambda 0.1, with patient-first averaging. Each control uses one morphology-matched training section and the paired source spot count, sampling with replacement only if no training section is large enough. Use 999 two-sided joint patient permutations of symmetric raw transfer FEVE. |
| A4 | Direct half-A program heads with penalty 0.1; additive uses three interior hinges per feature. Tree rounds 20/50/100 selected on the first frozen grouped inner holdout with train-only axes and features. Constituent heads use the outer fold’s fixed probe and program coordinates after tuning. |
| B1 | StableSlope tunes shared rank 8/32, ridge and variance penalty by grouped residual MSE. REMA uses 32D, lambda 0.01, and per-program multivariate random effects with section-cluster sampling covariance. |
| B2 | 32D training CLS PCA for unlabeled hard anchors, three tail axes, patient-balanced 2/98% support and 32-spot minimum. ClipOnly is the clipped probe head with 0.5/99.5% feature and response support. |
| B3 | Five OOF L1 fits estimate patient fission alpha. Two nonnegative slopes on dispersion and regularized Mahalanobis distance, fixed alpha=1 at the training median, clipped to [0.2, 1.5]. |
| B4 | Fixed seed-419 token coordinates, local ridge 0.1, empirical Bayes shrinkage, eta=0.5 and effective neighbors ≥8. Fold-local Mantel or LOPO superiority over both controls gates deployment. Gated-Off folds use Base. Global A3 is descriptive. |
| Decision endpoints | Compare against L1 except A4 rescue against its same-input linear head. Tail rescue requires D1 ≥2 pp, all other external patients nonnegative and ≥2 fewer negative STNet patients. Encoder admission requires ≥3 pp on the same fixed 2,000 spots. |

## STNet and frozen HER2ST

| Arm | STNet Top-8 | Patient macro | Fixed six | Own worst six | Negative | Within MSE | Gene FEVE | Δ vs L1 (95% CI) | Wins | HER2ST Top-8 | A1 | B1 | C1 | D1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base_Ens5 | 18.961% | 14.833% | 3.467% | 3.467% | 1 | 0.71137 | 9.133% | -0.301 pp (-0.853 pp to +0.408 pp) | 12/23 | 16.494% | 21.914% | 16.214% | 13.423% | 9.881% |
| L1_Ens5 | 19.458% | 14.683% | 1.856% | 1.856% | 1 | 0.71133 | 9.160% | +0.196 pp (+0.046 pp to +0.384 pp) | 16/23 | 18.312% | 22.431% | 17.688% | 16.411% | 12.273% |
| A4_Base_Linear_Ridge_Ens5 | 6.354% | -4.293% | -22.972% | -26.258% | 13 | 0.72002 | 5.937% | -12.909 pp (-17.479 pp to -9.346 pp) | 1/23 | 20.054% | 18.379% | 22.082% | 24.271% | -6.160% |
| A4_Base_Clipped_Ridge_Ens5 | 6.607% | -3.823% | -21.855% | -24.892% | 13 | 0.71995 | 5.976% | -12.656 pp (-16.977 pp to -9.254 pp) | 1/23 | 19.891% | 17.767% | 21.643% | 23.953% | -6.345% |
| A4_Base_Bounded_Additive_Ens5 | -9.198% | -23.500% | -42.039% | -50.662% | 18 | 0.72785 | 2.235% | -28.461 pp (-35.790 pp to -22.556 pp) | 0/23 | 14.920% | 0.140% | 16.699% | 23.142% | -4.361% |
| A4_Base_HistGBM_GroupES_Ens5 | 18.261% | 13.827% | 2.479% | 2.479% | 2 | 0.71230 | 9.262% | -1.002 pp (-1.917 pp to +0.066 pp) | 7/23 | 21.213% | 20.117% | 20.950% | 20.408% | 20.753% |
| A4_Probe_Linear_Ridge_Ens5 | 16.326% | 10.196% | -4.418% | -4.712% | 8 | 0.71421 | 8.803% | -2.936 pp (-4.733 pp to -1.368 pp) | 3/23 | 20.758% | 18.438% | 19.536% | 22.648% | 19.761% |
| A4_Probe_Clipped_Ridge_Ens5 | 16.290% | 10.253% | -4.318% | -4.584% | 8 | 0.71422 | 8.762% | -2.972 pp (-4.686 pp to -1.475 pp) | 5/23 | 20.365% | 18.485% | 18.765% | 22.828% | 19.939% |
| A4_Probe_Bounded_Additive_Ens5 | 15.591% | 8.981% | -6.312% | -6.689% | 7 | 0.71342 | 9.352% | -3.672 pp (-5.821 pp to -1.862 pp) | 4/23 | 22.980% | 17.788% | 22.936% | 23.500% | 19.593% |
| A4_Probe_HistGBM_GroupES_Ens5 | 17.605% | 13.667% | 3.208% | 2.939% | 2 | 0.71219 | 9.486% | -1.658 pp (-3.289 pp to +0.056 pp) | 10/23 | 21.779% | 18.017% | 21.306% | 22.842% | 20.956% |
| Base_CGL_Ridge | 18.886% | 14.614% | 2.821% | 2.821% | 1 | 0.71153 | 9.062% | -0.376 pp (-0.850 pp to +0.227 pp) | 12/23 | 16.415% | 21.852% | 16.031% | 13.457% | 9.418% |
| Token_Linear_L1 | 19.262% | 14.337% | 1.047% | 1.047% | 3 | 0.71168 | 8.996% | +0.000 pp (+0.000 pp to +0.000 pp) | 0/23 | 18.304% | 22.304% | 17.578% | 16.552% | 12.015% |
| CGL_MatchedCLS | 10.341% | 2.154% | -14.989% | -18.901% | 10 | 0.72698 | -0.023% | -8.922 pp (-12.875 pp to -5.690 pp) | 2/23 | 21.405% | 21.359% | 22.933% | 24.282% | 7.249% |
| A4_Base_Linear_Ridge | 3.824% | -7.672% | -27.038% | -30.866% | 13 | 0.72173 | 5.174% | -15.438 pp (-20.506 pp to -11.474 pp) | 0/23 | 19.490% | 16.093% | 21.959% | 24.045% | -8.873% |
| A4_Base_Clipped_Ridge | 4.072% | -7.226% | -26.076% | -29.566% | 13 | 0.72170 | 5.197% | -15.191 pp (-20.035 pp to -11.375 pp) | 0/23 | 19.299% | 15.609% | 21.512% | 23.537% | -9.307% |
| A4_Base_Bounded_Additive | -14.172% | -30.046% | -50.249% | -59.207% | 21 | 0.73153 | 0.474% | -33.434 pp (-41.710 pp to -26.795 pp) | 0/23 | 13.561% | -3.674% | 15.313% | 23.063% | -8.432% |
| A4_Base_HistGBM_GroupES | 16.380% | 11.272% | -1.100% | -1.100% | 2 | 0.71435 | 8.230% | -2.882 pp (-3.727 pp to -2.112 pp) | 2/23 | 21.260% | 19.014% | 21.254% | 20.203% | 20.598% |
| A4_Probe_Linear_Ridge | 16.010% | 9.707% | -5.271% | -5.638% | 8 | 0.71473 | 8.571% | -3.252 pp (-5.128 pp to -1.605 pp) | 3/23 | 20.519% | 17.866% | 19.208% | 22.595% | 19.276% |
| A4_Probe_Clipped_Ridge | 15.940% | 9.696% | -5.265% | -5.637% | 8 | 0.71476 | 8.520% | -3.322 pp (-5.148 pp to -1.721 pp) | 3/23 | 20.184% | 17.932% | 18.538% | 22.808% | 19.456% |
| A4_Probe_Bounded_Additive | 15.203% | 8.324% | -7.379% | -7.799% | 9 | 0.71397 | 9.105% | -4.060 pp (-6.339 pp to -2.142 pp) | 3/23 | 22.920% | 17.272% | 22.925% | 23.416% | 18.954% |
| A4_Probe_HistGBM_GroupES | 16.541% | 12.314% | 1.448% | 1.376% | 2 | 0.71342 | 8.959% | -2.721 pp (-4.605 pp to -0.906 pp) | 8/23 | 21.959% | 18.198% | 21.574% | 22.961% | 20.939% |
| B1a_StableSlope | 19.491% | 14.364% | 0.940% | 0.940% | 3 | 0.71154 | 9.710% | +0.229 pp (-0.302 pp to +0.694 pp) | 11/23 | 19.514% | 22.846% | 19.256% | 17.391% | 11.604% |
| B1b_REMA | 19.414% | 14.189% | 0.034% | 0.034% | 3 | 0.71097 | 9.880% | +0.152 pp (-0.458 pp to +0.689 pp) | 10/23 | 19.899% | 23.298% | 19.759% | 17.312% | 14.191% |
| B2_SUPPORT | 15.919% | 11.161% | -0.946% | -1.880% | 4 | 0.71442 | 8.699% | -3.343 pp (-4.747 pp to -1.939 pp) | 4/23 | 18.777% | 18.976% | 18.770% | 18.175% | 14.693% |
| B2_ClipOnly | 15.940% | 9.696% | -5.265% | -5.637% | 8 | 0.71476 | 8.520% | -3.322 pp (-5.148 pp to -1.721 pp) | 3/23 | 20.184% | 17.933% | 18.538% | 22.808% | 19.456% |
| B3_AMP | 19.270% | 14.386% | 1.129% | 1.129% | 2 | 0.71172 | 8.970% | +0.008 pp (-0.101 pp to +0.114 pp) | 12/23 | 18.126% | 22.228% | 17.321% | 16.476% | 12.195% |
| B4_VC_EB | 12.108% | 9.419% | 2.988% | 1.956% | 1 | 0.71658 | 7.461% | -7.154 pp (-9.187 pp to -4.587 pp) | 4/23 | 14.245% | 15.049% | 14.908% | 10.940% | 11.998% |

Frozen HER2ST references. Base 16.415%, MatchedCLS 21.405%, historical HistGBM 21.959%.

## A1 · Direction and amplitude

| Cohort, arm and patient | Direction ceiling | Amplitude loss | Optimal scale | Amplitude axes | Direction axes |
|---|---:|---:|---:|---:|---:|
| STNet Base_CGL_Ridge / All | 20.446% | 5.832% | 1.012 | 0 | 50 |
| STNet Base_CGL_Ridge / BC23209 | 20.424% | 4.720% | 0.957 | 0 | 4 |
| STNet Base_CGL_Ridge / BC23268 | 31.541% | 4.940% | 1.499 | 0 | 0 |
| STNet Base_CGL_Ridge / BC23269 | 13.423% | 11.338% | 0.785 | 0 | 3 |
| STNet Base_CGL_Ridge / BC23270 | 11.373% | 12.006% | 0.770 | 0 | 1 |
| STNet Base_CGL_Ridge / BC23272 | 20.147% | 1.790% | 1.281 | 0 | 1 |
| STNet Base_CGL_Ridge / BC23277 | 18.753% | 2.953% | 0.879 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23287 | 31.810% | 6.555% | 1.096 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23288 | 16.008% | 9.103% | 0.690 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23377 | 16.405% | 8.105% | 0.908 | 0 | 4 |
| STNet Base_CGL_Ridge / BC23450 | 11.355% | 5.687% | 0.542 | 0 | 4 |
| STNet Base_CGL_Ridge / BC23506 | 13.124% | 11.458% | 0.640 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23508 | 32.386% | 2.284% | 1.268 | 0 | 1 |
| STNet Base_CGL_Ridge / BC23567 | 21.453% | 5.237% | 1.383 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23803 | 13.877% | 2.291% | 0.908 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23810 | 15.402% | 3.395% | 0.575 | 0 | 2 |
| STNet Base_CGL_Ridge / BC23895 | 7.559% | 6.326% | 0.507 | 0 | 4 |
| STNet Base_CGL_Ridge / BC23901 | 19.742% | 5.447% | 1.057 | 0 | 4 |
| STNet Base_CGL_Ridge / BC23903 | 35.644% | 8.946% | 2.179 | 0 | 0 |
| STNet Base_CGL_Ridge / BC23944 | 17.378% | 3.976% | 0.736 | 0 | 3 |
| STNet Base_CGL_Ridge / BC24044 | 27.104% | 3.438% | 0.981 | 0 | 1 |
| STNet Base_CGL_Ridge / BC24105 | 20.503% | 5.572% | 1.333 | 0 | 3 |
| STNet Base_CGL_Ridge / BC24220 | 29.789% | 2.848% | 0.921 | 0 | 1 |
| STNet Base_CGL_Ridge / BC24223 | 25.068% | 5.727% | 1.376 | 0 | 2 |
| STNet Base_CGL_Ridge / Base fixed six | 12.140% | 9.320% | 0.655 | 0 | 16 |
| STNet Token_Linear_L1 / All | 20.731% | 6.394% | 0.930 | 3 | 47 |
| STNet Token_Linear_L1 / BC23209 | 21.731% | 4.330% | 0.881 | 0 | 3 |
| STNet Token_Linear_L1 / BC23268 | 31.747% | 4.122% | 1.341 | 0 | 0 |
| STNet Token_Linear_L1 / BC23269 | 13.438% | 13.814% | 0.733 | 0 | 3 |
| STNet Token_Linear_L1 / BC23270 | 10.916% | 12.987% | 0.690 | 1 | 2 |
| STNet Token_Linear_L1 / BC23272 | 20.496% | 1.802% | 1.164 | 0 | 1 |
| STNet Token_Linear_L1 / BC23277 | 17.866% | 4.705% | 0.744 | 1 | 2 |
| STNet Token_Linear_L1 / BC23287 | 32.059% | 6.214% | 1.008 | 0 | 2 |
| STNet Token_Linear_L1 / BC23288 | 16.149% | 11.743% | 0.637 | 0 | 2 |
| STNet Token_Linear_L1 / BC23377 | 16.101% | 8.579% | 0.869 | 0 | 4 |
| STNet Token_Linear_L1 / BC23450 | 11.415% | 7.118% | 0.511 | 1 | 4 |
| STNet Token_Linear_L1 / BC23506 | 14.020% | 13.821% | 0.611 | 0 | 1 |
| STNet Token_Linear_L1 / BC23508 | 32.797% | 1.856% | 1.163 | 0 | 1 |
| STNet Token_Linear_L1 / BC23567 | 21.637% | 5.092% | 1.282 | 0 | 2 |
| STNet Token_Linear_L1 / BC23803 | 14.807% | 2.809% | 0.862 | 0 | 2 |
| STNet Token_Linear_L1 / BC23810 | 15.923% | 5.077% | 0.561 | 0 | 2 |
| STNet Token_Linear_L1 / BC23895 | 8.039% | 8.214% | 0.469 | 0 | 4 |
| STNet Token_Linear_L1 / BC23901 | 19.820% | 5.733% | 0.935 | 0 | 4 |
| STNet Token_Linear_L1 / BC23903 | 36.494% | 7.923% | 1.952 | 0 | 0 |
| STNet Token_Linear_L1 / BC23944 | 17.206% | 5.131% | 0.678 | 0 | 2 |
| STNet Token_Linear_L1 / BC24044 | 27.671% | 3.152% | 0.892 | 0 | 1 |
| STNet Token_Linear_L1 / BC24105 | 21.723% | 4.707% | 1.213 | 0 | 2 |
| STNet Token_Linear_L1 / BC24220 | 29.534% | 2.816% | 0.959 | 0 | 1 |
| STNet Token_Linear_L1 / BC24223 | 25.227% | 5.323% | 1.235 | 0 | 2 |
| STNet Token_Linear_L1 / Base fixed six | 12.329% | 11.283% | 0.608 | 2 | 16 |
| HER2ST Base_CGL_Ridge / All | 21.943% | 6.754% | 1.504 | 0 | 8 |
| HER2ST Base_CGL_Ridge / 10426 | 18.961% | 9.543% | 0.619 | 0 | 4 |
| HER2ST Base_CGL_Ridge / 10737 | 21.624% | 5.593% | 1.573 | 0 | 2 |
| HER2ST Base_CGL_Ridge / 5714 | 22.411% | 8.954% | 2.424 | 0 | 1 |
| HER2ST Base_CGL_Ridge / 9769 | 24.777% | 2.925% | 1.400 | 0 | 1 |
| HER2ST Token_Linear_L1 / All | 23.371% | 6.259% | 1.448 | 0 | 7 |
| HER2ST Token_Linear_L1 / 10426 | 19.540% | 7.525% | 0.666 | 0 | 3 |
| HER2ST Token_Linear_L1 / 10737 | 22.898% | 5.321% | 1.545 | 0 | 2 |
| HER2ST Token_Linear_L1 / 5714 | 26.296% | 9.745% | 2.355 | 0 | 1 |
| HER2ST Token_Linear_L1 / 9769 | 24.748% | 2.444% | 1.225 | 0 | 1 |
| HER2ST A4_Probe_HistGBM_GroupES / All | 25.454% | 4.536% | 1.356 | 0 | 4 |
| HER2ST A4_Probe_HistGBM_GroupES / 10426 | 25.488% | 4.548% | 0.908 | 0 | 2 |
| HER2ST A4_Probe_HistGBM_GroupES / 10737 | 25.117% | 3.542% | 1.639 | 0 | 0 |
| HER2ST A4_Probe_HistGBM_GroupES / 5714 | 29.385% | 6.424% | 1.753 | 0 | 0 |
| HER2ST A4_Probe_HistGBM_GroupES / 9769 | 21.826% | 3.629% | 1.125 | 0 | 2 |

The JSON contains the eight program axes, each patient’s orthogonal decomposition, and principal stretches.

## A2 · Projection and rank-matched nulls

| Quantity | Top-8 FEVE equivalent |
|---|---:|
| q | +7.505 pp |
| actual | +0.376 pp |
| mismatch | +7.408 pp |
| outside | +0.279 pp |
| diagonal | +6.919 pp |
| cross | +0.586 pp |
| parallel | +1.605 pp |
| orthogonal | +5.900 pp |
| iid | +0.124 pp |
| spatial | +2.051 pp |
| corrected_iid | +7.381 pp |
| corrected_spatial | +5.453 pp |
| nested_cls_increment | +4.089 pp |

One-patient deletion range +7.231 pp, +8.344 pp.

## A3 · Sister-section transfer

65 unordered pairs, 130 directions. Sister FEVE 14.076%; matched-pool FEVE -7.568%. Difference +21.644 pp with a paired 95% CI of +15.356 pp to +28.965 pp. Mantel r=-0.144087, p=0.225 (999 permutations).

## A4 · Same-input ladder and ensemble attribution

| Input and head | STNet single outer | STNet mean inner single | STNet inner ensemble | STNet ensemble variance gain | HER2ST mean single | HER2ST five-fold ensemble | HER2ST ensemble variance gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| A4_Base_Linear_Ridge | 3.824% | -0.702% | 6.354% | +7.056 pp | 16.197% | 19.490% | +3.292 pp |
| A4_Base_Clipped_Ridge | 4.072% | -0.394% | 6.607% | +7.001 pp | 16.052% | 19.299% | +3.247 pp |
| A4_Base_Bounded_Additive | -14.172% | -22.136% | -9.198% | +12.938 pp | 7.724% | 13.561% | +5.837 pp |
| A4_Base_HistGBM_GroupES | 16.380% | 15.269% | 18.261% | +2.992 pp | 19.968% | 21.260% | +1.292 pp |
| A4_Probe_Linear_Ridge | 16.010% | 14.730% | 16.326% | +1.596 pp | 19.558% | 20.519% | +0.961 pp |
| A4_Probe_Clipped_Ridge | 15.940% | 14.737% | 16.290% | +1.553 pp | 19.229% | 20.184% | +0.955 pp |
| A4_Probe_Bounded_Additive | 15.203% | 13.600% | 15.591% | +1.991 pp | 21.443% | 22.920% | +1.478 pp |
| A4_Probe_HistGBM_GroupES | 16.541% | 15.350% | 17.605% | +2.255 pp | 20.610% | 21.959% | +1.349 pp |

Historical D1 Base 9.42%, HistGBM 20.94%.

- Base clipped ridge plus five-fold ensemble recovers 23.901% of the same-input tree gain over mean single ridge, with a +9.392 pp improvement.
- Probe clipped ridge plus five-fold ensemble recovers 67.316% of the same-input tree gain over mean single ridge, with a +3.056 pp improvement.

## B4 · Fold-local deployment gates

| Fold | Status | Mantel p | Matched LOPO | Uniform LOPO | Shuffled LOPO |
|---|---|---:|---:|---:|---:|
| 1 | Enabled | 0.001 | 9.769% | 9.364% | 9.273% |
| 2 | Enabled | 0.004 | 10.455% | 9.763% | 9.708% |
| 3 | Enabled | 0.073 | 7.661% | 7.088% | 6.945% |
| 4 | Enabled | 0.066 | 8.728% | 8.103% | 7.970% |
| 5 | Enabled | 0.102 | 8.779% | 8.374% | 8.255% |

## Prespecified decisions

| Decision | Gate | Result |
|---|---|---|
| Algorithm Go | Δ≥1.5 pp vs L1; lower CI >0; ≥15/23 wins; ≤2 negative patients; fixed six Δ≥2 pp; Within MSE ≤0.71153; ≥3/4 external wins | False |
| Tail/Robustness Win | Δ<1.5 pp; fixed six Δ≥2.5 pp and lower CI >0; ≥2 fewer negatives; D1 Δ≥2 pp; A1/B1/C1 Δ≥0 | False |
| Encoder-Ceiling Pivot | Corrected A2≤2 pp, A3 H≤1 pp and no Algorithm Go | False |

### Frozen encoder prescreen

Use identical existing patient folds and paired section/spot IDs for Kaiko and each frozen candidate. Select the 2,000 spots by seeded patient/section-stratified sampling at seed 1729 before looking at RNA. Keep preprocessing H&E-only, projection rank 8, W, panel, five fissions and both 20-replicate nulls fixed.
Advance a candidate to full frozen feature extraction only once its conservative null-corrected projection FEVE exceeds Kaiko by at least 3 pp on those same spots.

The pivot is an operational decision for this tested backbone and protocol.
