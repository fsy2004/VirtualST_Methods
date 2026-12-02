# Stage 2A MorphoField-ST

Completed on NVIDIA GeForce RTX 4060 Laptop GPU with PyTorch 2.6.0+cu124 in 1082.8 s.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Cohorts and splits | Manifest-backed Kaiko embeddings and native counts. STNet five patient folds and HER2ST eight section LOSO, seed 42. Three inner patient folds use seed 42 + outer fold (one-based). Fold IDs, slide membership and both outer panels must exactly match Stage 1 before fitting. |
| Panels and exposure | 250 genes ranked by training-spot raw mean or population variance of log1p(10000 × count / native library). Recompute independently in each inner training fold. Retain every Stage 1 spot. H&E-only nodes remain in the graph. Missing held-out genes are excluded from scoring and missing inner validation genes have zero reliability. |
| Constant and Ridge | Constant is the training-spot mean. Standardized Ridge uses penalties (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0) on the mean squared objective with an unpenalized intercept. Tune separately by task and component with pooled inner patient-macro MSE. Use the smallest alpha on ties. |
| Linear components | Spot uses local H&E. Slide baseline uses H&E mean and population SD and one target mean per slide, with total fit weight equal for each training patient. Spatial uses centered local, k=6 and k=18 mean H&E blocks and slide-centered targets. Spatial linear predictions carry zero intercept and sum with the slide baseline. |
| Exposure head | Log1p(native library) is fit with patient-weighted slide Ridge on mean H&E and separate relative-spot Ridge on centered H&E. Its prediction is centered over query H&E nodes for raw and log1p raw reconstruction. Exposure does not enter CPM prediction. |
| Graph and PDE | Euclidean pixel XY and Stage 1 stable k=6 neighbors. Union of unordered edges, one weight per pair, g=1/(d/median edge distance+0.25). The same conductance is used in both directions. 16 channels start at exp(log_len)=0.25. Initialize c=0 and run 12 synchronous sweeps in float32 with the positive quadratic root. Use unit decay and unit uptake half-saturation. Isotropic uses p=1. NoSink uses b/a and retains receptor occupation for readout. |
| Neural architecture | Concatenate local and within-slide relative H&E, LayerNorm across input features, then Linear–GELU to 128. Secretion, receptor, symmetric permeability and intrinsic program maps are affine. Receptor modulation and the shared 32-program gene decoder are bias-free. The context arm uses a 21-unit GELU MLP on local z, mean six-neighbor z and their difference, replacing the PDE branch at closely matched capacity. |
| Objective and optimizer | Mean over slides and expressed slide-genes of allocation cross-entropy, with log(max(native library,1)) as the observed training offset and reliability N/(N+10). The conditional allocation term is scale-invariant with fixed exposure and reliability, while recomputing reliability after rescaling changes the objective. AdamW lr=0.001, weight decay=0.0001 on all trainable parameters, PyTorch default layer initialization and AdamW betas/epsilon, no dropout, float32 deterministic CUDA, shuffled batches of 6 intact slides. |
| Early stopping | Use the first of the common three grouped inner folds for every neural arm, at most 24 epochs, patience 4, strict decrease in patient-macro conditional loss, earliest minimum. Reset and refit on all outer training slides for the selected epoch count. Initialization and shuffle seed 42 + 100 × outer fold + zero-based panel index. |
| Calibration | Pool paired, within-slide centered outer-training contrasts, observations and predicted depths for per-gene intercept-free least squares, using in-sample outer-training predictions. CPM uses nonnegative gamma. Log1p raw uses nonnegative gamma and unconstrained beta on centered predicted depth. Near-zero normal-equation denominators (≤1e-12) give zero slope in the degenerate direction. |
| Reconstruction | CPM = alpha_cpm + gamma_cpm × delta. Log1p raw = alpha_lograw + v, where v = gamma_raw × delta + beta × relative predicted log depth. Raw = max(alpha_raw,0) × exp(v) / mean_H&E(exp(v)), evaluated with max subtraction. The raw mean is exactly the clipped raw Ridge baseline across all H&E spots. Linear arms use Ridge directly in each scale. |
| Scoring | Use Stage 1 metrics and patient macro-aggregation. Within r mean is the patient-macro mean; median and percentages use defined patient-averaged gene correlations. Pooled gene r uses pooled spots. Gain is the direction-corrected difference divided by absolute comparator value. Undefined correlations and gains at zero denominators are shown as em dash. Paired ties use 1e-12. |
| Moran and HER2ST | Freeze the exact Stage 1 log1p CPM Q4 from eligible genes (at least five patients with Moran I), sorted by Moran I then gene ID. Report the named markers independently. HER2ST models are trained within HER2ST, with A1–D1 reported as the STNet-disjoint assessment subset. |
| Physical diagnostics | Absolute residual is evaluated after the twelfth sweep on all held-out H&E nodes in each mode. Pool node-channel residuals and edge-channel gate values. Report length ranges over folds/channels and all channel values per slide in JSON. Divide decoded centered sum of squares between intrinsic and paracrine terms by allocating half of the cross term to each; these are signed variance contributions. |

## STNet

23 patients, 67 slides, 30,187 RNA spots, 89.19% zero counts. Patient median-library range 7.18×.
Exposure log1p depth within r 0.3229, across-slide mean r 0.4359.

| Panel / scale | Subset | Arm | Total MSE | Mean-bias MSE | Within MSE | Within r | Median | % > .2 | % > .3 | Pooled gene r | Within R² | Overall R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/log1p_cpm | all | ConstantMean | 1.174714 | 0.4428026 | 0.7319115 | — | — | — | — | -0.1983021 | -1.448117e-17 | -0.03685369 |
| top250_mean/log1p_cpm | all | StrongSpotRidge | 1.15414 | 0.4304857 | 0.7236544 | 0.09148599 | 0.07180408 | 8.856089 | 1.845018 | -0.009169739 | 0.009724078 | -0.02025556 |
| top250_mean/log1p_cpm | all | StrongDecoupledRidge | 1.145101 | 0.4335679 | 0.7115331 | 0.1429937 | 0.1194078 | 20.2952 | 5.166052 | 0.05265458 | 0.02425219 | -0.01348758 |
| top250_mean/log1p_cpm | all | DecoupledContextMLP | 1.15234 | 0.4335679 | 0.7187722 | 0.1124035 | 0.08504919 | 16.23616 | 4.428044 | 0.01022735 | 0.01855588 | -0.01782923 |
| top250_mean/log1p_cpm | all | MorphoField-Isotropic | 1.152687 | 0.4335679 | 0.7191186 | 0.1112039 | 0.08161808 | 15.86716 | 2.95203 | 0.005773042 | 0.0177124 | -0.0182627 |
| top250_mean/log1p_cpm | all | MorphoField-NoSink | 1.152477 | 0.4335679 | 0.7189089 | 0.1117742 | 0.08311964 | 15.86716 | 2.95203 | 0.008196259 | 0.01785293 | -0.01813224 |
| top250_mean/log1p_cpm | all | MorphoField-ST | 1.152704 | 0.4335679 | 0.7191363 | 0.1107851 | 0.08136537 | 15.86716 | 2.95203 | 0.005640711 | 0.01764798 | -0.01829147 |
| top250_mean/log1p_raw | all | ConstantMean | 0.7397092 | 0.3397248 | 0.3999844 | — | — | — | — | -0.2146068 | -9.654113e-18 | -0.03501674 |
| top250_mean/log1p_raw | all | StrongSpotRidge | 0.7085565 | 0.3216976 | 0.3868588 | 0.1529042 | 0.1404153 | 19.18819 | 3.321033 | 0.1097406 | 0.02865053 | 0.005620352 |
| top250_mean/log1p_raw | all | StrongDecoupledRidge | 0.6970997 | 0.3230123 | 0.3740874 | 0.2099792 | 0.2033269 | 51.66052 | 7.380074 | 0.1713423 | 0.05759645 | 0.01908723 |
| top250_mean/log1p_raw | all | DecoupledContextMLP | 0.7007335 | 0.3230123 | 0.3777212 | 0.1908661 | 0.1768015 | 34.31734 | 5.904059 | 0.1647088 | 0.04897641 | 0.01426932 |
| top250_mean/log1p_raw | all | MorphoField-Isotropic | 0.7005094 | 0.3230123 | 0.3774971 | 0.1920306 | 0.1769443 | 37.26937 | 5.535055 | 0.1655238 | 0.04932903 | 0.01452808 |
| top250_mean/log1p_raw | all | MorphoField-NoSink | 0.7003608 | 0.3230123 | 0.3773485 | 0.1926256 | 0.1777994 | 38.00738 | 5.535055 | 0.1659101 | 0.04970851 | 0.01475513 |
| top250_mean/log1p_raw | all | MorphoField-ST | 0.70047 | 0.3230123 | 0.3774577 | 0.1922879 | 0.1774046 | 37.63838 | 5.535055 | 0.1656006 | 0.04941086 | 0.01458418 |
| top250_mean/raw | all | ConstantMean | 147.0696 | 102.1489 | 44.92069 | — | — | — | — | -0.2251923 | -2.413528e-17 | -0.05861196 |
| top250_mean/raw | all | StrongSpotRidge | 147.0324 | 102.08 | 44.95241 | 0.1324058 | 0.1236167 | 12.17712 | 1.476015 | -0.110487 | -0.004346598 | -0.05743422 |
| top250_mean/raw | all | StrongDecoupledRidge | 144.578 | 100.8573 | 43.72063 | 0.1777393 | 0.1685439 | 26.93727 | 2.583026 | 0.01222922 | 0.04205936 | -0.004702819 |
| top250_mean/raw | all | DecoupledContextMLP | 144.651 | 100.8573 | 43.79365 | 0.1775969 | 0.164256 | 25.09225 | 4.059041 | 0.04006297 | 0.03651395 | -0.006318582 |
| top250_mean/raw | all | MorphoField-Isotropic | 144.6317 | 100.8573 | 43.77432 | 0.1788239 | 0.1658243 | 25.83026 | 3.690037 | 0.04072614 | 0.03712295 | -0.005991185 |
| top250_mean/raw | all | MorphoField-NoSink | 144.6058 | 100.8573 | 43.74846 | 0.179442 | 0.1663937 | 25.83026 | 4.059041 | 0.04135024 | 0.03809723 | -0.005540043 |
| top250_mean/raw | all | MorphoField-ST | 144.6303 | 100.8573 | 43.77297 | 0.1791179 | 0.1662477 | 25.83026 | 4.059041 | 0.04082346 | 0.03722411 | -0.005938283 |
| top250_hvg/log1p_cpm | all | ConstantMean | 1.225049 | 0.466452 | 0.7585974 | — | — | — | — | -0.1744873 | -9.654113e-18 | -0.03952815 |
| top250_hvg/log1p_cpm | all | StrongSpotRidge | 1.200905 | 0.4515807 | 0.7493239 | 0.08988086 | 0.06870498 | 7.348243 | 1.916933 | 0.01328494 | 0.01048361 | -0.02016147 |
| top250_hvg/log1p_cpm | all | StrongDecoupledRidge | 1.192102 | 0.4555072 | 0.7365948 | 0.1343559 | 0.1106834 | 15.01597 | 4.153355 | 0.05643055 | 0.0250678 | -0.01392099 |
| top250_hvg/log1p_cpm | all | DecoupledContextMLP | 1.198467 | 0.4555071 | 0.7429596 | 0.1064878 | 0.08103604 | 12.77955 | 3.194888 | 0.02017524 | 0.01996767 | -0.01784058 |
| top250_hvg/log1p_cpm | all | MorphoField-Isotropic | 1.199184 | 0.4555071 | 0.7436771 | 0.1039382 | 0.08081588 | 11.5016 | 2.236422 | 0.0148576 | 0.01900231 | -0.01841888 |
| top250_hvg/log1p_cpm | all | MorphoField-NoSink | 1.199123 | 0.4555071 | 0.7436162 | 0.1040604 | 0.07912429 | 11.82109 | 2.555911 | 0.01529495 | 0.01904048 | -0.01838343 |
| top250_hvg/log1p_cpm | all | MorphoField-ST | 1.199172 | 0.4555071 | 0.7436652 | 0.1039454 | 0.08028802 | 11.5016 | 2.236422 | 0.01487937 | 0.01899756 | -0.01841844 |
| top250_hvg/log1p_raw | all | ConstantMean | 0.6663794 | 0.3016581 | 0.3647213 | — | — | — | — | -0.186329 | -4.827057e-18 | -0.0412017 |
| top250_hvg/log1p_raw | all | StrongSpotRidge | 0.6377975 | 0.2842436 | 0.3535538 | 0.1517789 | 0.1353684 | 22.04473 | 3.194888 | 0.1178605 | 0.02793202 | 0.002733523 |
| top250_hvg/log1p_raw | all | StrongDecoupledRidge | 0.6304824 | 0.2878163 | 0.3426661 | 0.1999008 | 0.1874179 | 40.89457 | 7.028754 | 0.1557637 | 0.05566882 | 0.01348814 |
| top250_hvg/log1p_raw | all | DecoupledContextMLP | 0.6323876 | 0.2878163 | 0.3445713 | 0.1870936 | 0.1715524 | 34.50479 | 6.070288 | 0.1505572 | 0.05064074 | 0.01077066 |
| top250_hvg/log1p_raw | all | MorphoField-Isotropic | 0.6327081 | 0.2878163 | 0.3448918 | 0.1859327 | 0.1718736 | 34.82428 | 4.792332 | 0.1498319 | 0.04974272 | 0.01027855 |
| top250_hvg/log1p_raw | all | MorphoField-NoSink | 0.6327266 | 0.2878163 | 0.3449104 | 0.185908 | 0.1718164 | 34.82428 | 5.111821 | 0.1498409 | 0.04971073 | 0.01024509 |
| top250_hvg/log1p_raw | all | MorphoField-ST | 0.6327001 | 0.2878163 | 0.3448838 | 0.1859873 | 0.1721044 | 34.82428 | 4.792332 | 0.1498797 | 0.04976159 | 0.01029008 |
| top250_hvg/raw | all | ConstantMean | 72.12219 | 46.9308 | 25.19139 | — | — | — | — | -0.1911889 | 1.930823e-17 | -0.1613427 |
| top250_hvg/raw | all | StrongSpotRidge | 72.06227 | 46.94132 | 25.12096 | 0.1347064 | 0.1225618 | 15.65495 | 1.277955 | -0.1099927 | 0.003818902 | -0.1552877 |
| top250_hvg/raw | all | StrongDecoupledRidge | 70.33754 | 45.99125 | 24.34629 | 0.1707232 | 0.1560707 | 25.87859 | 2.875399 | 0.02848914 | 0.04064132 | -0.09389366 |
| top250_hvg/raw | all | DecoupledContextMLP | 70.35338 | 45.99125 | 24.36213 | 0.1747735 | 0.1594941 | 27.47604 | 3.514377 | 0.04019358 | 0.03368742 | -0.09535006 |
| top250_hvg/raw | all | MorphoField-Isotropic | 70.35382 | 45.99125 | 24.36258 | 0.1737602 | 0.1594499 | 26.83706 | 3.194888 | 0.03963227 | 0.03474063 | -0.09522265 |
| top250_hvg/raw | all | MorphoField-NoSink | 70.34898 | 45.99125 | 24.35773 | 0.1737256 | 0.1597368 | 26.83706 | 3.194888 | 0.03964311 | 0.03497639 | -0.09509455 |
| top250_hvg/raw | all | MorphoField-ST | 70.35291 | 45.99125 | 24.36166 | 0.1738119 | 0.1594893 | 27.15655 | 3.194888 | 0.0396655 | 0.0347986 | -0.09519695 |

### Full-model gains and paired patient results

| Panel / scale | Subset | Comparator | Total MSE gain % | Mean-bias MSE gain % | Within MSE gain % | Within r gain % | Median gain % | % > .2 gain % | % > .3 gain % | Pooled gene r gain % | Within R² gain % | Overall R² gain % | MSE W/L/T/U | Within r W/L/T/U |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/log1p_cpm | all | StrongSpotRidge | 0.1244098 | -0.7159859 | 0.6243423 | 21.09516 | 13.31581 | 79.16667 | 60 | 161.5144 | 81.48741 | 9.696528 | 11/12/0/0 | 17/6/0/0 |
| top250_mean/log1p_cpm | all | StrongDecoupledRidge | -0.6639778 | 3.830491e-08 | -1.068568 | -22.52446 | -31.85927 | -21.81818 | -42.85714 | -89.28733 | -27.23141 | -35.61717 | 7/16/0/0 | 5/18/0/0 |
| top250_mean/log1p_cpm | all | DecoupledContextMLP | -0.03159716 | -2.605489e-08 | -0.05065676 | -1.439845 | -4.331394 | -2.272727 | -33.33333 | -44.84679 | -4.892799 | -2.592607 | 8/15/0/0 | 8/15/0/0 |
| top250_mean/log1p_raw | all | StrongSpotRidge | 1.141259 | -0.4086677 | 2.430121 | 25.75716 | 26.34279 | 96.15385 | 66.66667 | 50.90185 | 72.46052 | 159.4887 | 14/9/0/0 | 21/2/0/0 |
| top250_mean/log1p_raw | all | StrongDecoupledRidge | -0.483479 | 2.37249e-07 | -0.9009476 | -8.425238 | -12.74904 | -27.14286 | -25 | -3.351022 | -14.21196 | -23.59196 | 8/15/0/0 | 7/16/0/0 |
| top250_mean/log1p_raw | all | DecoupledContextMLP | 0.03760719 | -1.068518e-08 | 0.06976739 | 0.7449431 | 0.3411359 | 9.677419 | -6.25 | 0.541472 | 0.8870736 | 2.2065 | 10/13/0/0 | 14/9/0/0 |
| top250_mean/raw | all | StrongSpotRidge | 1.633739 | 1.197779 | 2.623736 | 35.27955 | 34.4864 | 112.1212 | 175 | 136.9487 | 956.3964 | 89.66072 | 21/2/0/0 | 20/3/0/0 |
| top250_mean/raw | all | StrongDecoupledRidge | -0.03620365 | -4.451908e-09 | -0.1197204 | 0.7756723 | -1.362403 | -4.109589 | 57.14286 | 233.8189 | -11.49626 | -26.27072 | 11/12/0/0 | 13/10/0/0 |
| top250_mean/raw | all | DecoupledContextMLP | 0.01429663 | 0 | 0.04722194 | 0.8564432 | 1.212568 | 2.941176 | 0 | 1.898224 | 1.944918 | 6.018738 | 13/10/0/0 | 15/8/0/0 |
| top250_hvg/log1p_cpm | all | StrongSpotRidge | 0.1442454 | -0.8694896 | 0.7551737 | 15.64794 | 16.8591 | 56.52174 | 16.66667 | 12.00174 | 81.21206 | 8.645318 | 13/10/0/0 | 16/7/0/0 |
| top250_hvg/log1p_cpm | all | StrongDecoupledRidge | -0.5930981 | 1.303976e-07 | -0.9598676 | -22.63429 | -27.46153 | -23.40426 | -46.15385 | -73.63243 | -24.21527 | -32.30701 | 8/15/0/0 | 6/17/0/0 |
| top250_hvg/log1p_cpm | all | DecoupledContextMLP | -0.05887016 | -2.139638e-09 | -0.09496334 | -2.38752 | -0.9230716 | -10 | -30 | -26.24937 | -4.858376 | -3.239062 | 12/11/0/0 | 7/16/0/0 |
| top250_hvg/log1p_raw | all | StrongSpotRidge | 0.7992115 | -1.256899 | 2.452245 | 22.53831 | 27.13777 | 57.97101 | 50 | 27.16705 | 78.15248 | 276.4404 | 15/8/0/0 | 22/1/0/0 |
| top250_hvg/log1p_raw | all | StrongDecoupledRidge | -0.3517477 | 1.718378e-07 | -0.6471921 | -6.960177 | -8.170796 | -14.84375 | -31.81818 | -3.777507 | -10.61139 | -23.71011 | 7/16/0/0 | 9/14/0/0 |
| top250_hvg/log1p_raw | all | DecoupledContextMLP | -0.04941562 | 3.463079e-09 | -0.09069189 | -0.5912781 | 0.3217485 | 0.9259259 | -21.05263 | -0.4500014 | -1.736055 | -4.461916 | 9/14/0/0 | 10/13/0/0 |
| top250_hvg/raw | all | StrongSpotRidge | 2.37207 | 2.023954 | 3.022562 | 29.03012 | 30.12969 | 73.46939 | 150 | 136.0619 | 811.2201 | 38.69639 | 22/1/0/0 | 21/2/0/0 |
| top250_hvg/raw | all | StrongDecoupledRidge | -0.02184901 | 2.478842e-08 | -0.06312283 | 1.809163 | 2.190429 | 4.938272 | 11.11111 | 39.23025 | -14.3763 | -1.388048 | 13/10/0/0 | 13/10/0/0 |
| top250_hvg/raw | all | DecoupledContextMLP | 0.0006685272 | 0 | 0.001930584 | -0.5501899 | -0.003015617 | -1.162791 | -9.090909 | -1.313847 | 3.298503 | 0.1605725 | 10/13/0/0 | 11/12/0/0 |

### Held-out PDE diagnostics

| Panel / arm | Residual mean | Residual max | Slides ≥1e-4 | Length min / med / max | p mean | p SD | p10 | p90 | Paracrine % | Intrinsic % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/MorphoField-Isotropic | 0.000138841 | 0.002397507 | 67 | 0.2368 / 0.2612 / 0.2910 | 1 | 0 | 1 | 1 | 4.766076 | 95.23392 |
| top250_mean/MorphoField-NoSink | 0.0001684554 | 0.002686501 | 67 | 0.2360 / 0.2626 / 0.2917 | 0.6550058 | 0.1804015 | 0.4054379 | 0.8783368 | 5.702368 | 94.29763 |
| top250_mean/MorphoField-ST | 2.550608e-05 | 0.001822382 | 43 | 0.2376 / 0.2597 / 0.2933 | 0.6413273 | 0.1757536 | 0.3893635 | 0.8669308 | 4.114073 | 95.88593 |
| top250_hvg/MorphoField-Isotropic | 0.0001512002 | 0.001523167 | 67 | 0.2433 / 0.2614 / 0.2760 | 1 | 0 | 1 | 1 | 4.839537 | 95.16046 |
| top250_hvg/MorphoField-NoSink | 0.0001709288 | 0.002175331 | 67 | 0.2397 / 0.2628 / 0.2755 | 0.6672733 | 0.1843489 | 0.4102058 | 0.8848698 | 5.638572 | 94.36143 |
| top250_hvg/MorphoField-ST | 3.08708e-05 | 0.001138717 | 65 | 0.2375 / 0.2609 / 0.2754 | 0.6595703 | 0.1986047 | 0.3668356 | 0.8910303 | 4.206188 | 95.79381 |

### Full-model raw mass calibration

| Panel | Median predicted / observed | Min | Max |
| --- | --- | --- | --- |
| top250_mean | 1.172882 | 0.3385594 | 2.847991 |
| top250_hvg | 1.13171 | 0.5018707 | 2.635593 |

### Stage 1 Moran I Q4 recovery · top250_mean

| Gene / stratum | Moran I | Stage1-SpatialContextRidge | StrongSpotRidge | StrongDecoupledRidge | DecoupledContextMLP | MorphoField-ST |
| --- | --- | --- | --- | --- | --- | --- |
| MGP / ENSG00000111341 | 0.1817453 | 0.002981608 | 0.02727563 | 0.01791638 | 0.02910566 | 0.007722247 |
| FTH1 / ENSG00000167996 | 0.1812652 | 0.05046774 | -0.001951871 | 0.06956474 | 0.04005529 | 0.04743575 |
| B2M / ENSG00000166710 | 0.1977333 | 0.1556239 | 0.169149 | 0.1576719 | 0.1599582 | 0.1353799 |
| KRT19 / ENSG00000171345 | 0.1268374 | 0.09733666 | 0.05835115 | 0.152186 | 0.1156194 | 0.1313269 |
| C4B / ENSG00000224389 | 0.1284515 | 0.1544805 | 0.1407912 | 0.1519698 | 0.1345432 | 0.1229715 |
| Q4 mean r (n=67) | — | 0.2112985 | 0.1602312 | 0.2242532 | 0.2115075 | 0.2065995 |

### Stage 1 Moran I Q4 recovery · top250_hvg

| Gene / stratum | Moran I | Stage1-SpatialContextRidge | StrongSpotRidge | StrongDecoupledRidge | DecoupledContextMLP | MorphoField-ST |
| --- | --- | --- | --- | --- | --- | --- |
| MGP / ENSG00000111341 | 0.1817453 | 0.002981606 | 0.02727563 | 0.01791637 | 0.05535264 | 0.04135949 |
| FTH1 / ENSG00000167996 | 0.1812652 | 0.05046774 | -0.001951875 | 0.06956474 | 0.05210859 | 0.04668139 |
| B2M / ENSG00000166710 | 0.1977333 | 0.1556239 | 0.169149 | 0.1576719 | 0.1404946 | 0.1439551 |
| KRT19 / ENSG00000171345 | 0.1268374 | 0.09733666 | 0.05835115 | 0.152186 | 0.1080177 | 0.1000609 |
| C4B / ENSG00000224389 | 0.1284515 | 0.1544804 | 0.1407912 | 0.1519698 | 0.1260624 | 0.1156775 |
| Q4 mean r (n=76) | — | 0.2009625 | 0.1562167 | 0.2116164 | 0.1968225 | 0.1918914 |

## HER2ST

8 patients, 8 slides, 3,481 RNA spots, 88.26% zero counts. Patient median-library range 5.91×.
Exposure log1p depth within r 0.4221, across-slide mean r 0.1366.

| Panel / scale | Subset | Arm | Total MSE | Mean-bias MSE | Within MSE | Within r | Median | % > .2 | % > .3 | Pooled gene r | Within R² | Overall R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/log1p_cpm | all | ConstantMean | 1.425616 | 0.5623242 | 0.863292 | — | — | — | — | -0.4190089 | 8.326673e-17 | -0.1149783 |
| top250_mean/log1p_cpm | stnet_disjoint | ConstantMean | 1.352971 | 0.6167904 | 0.7361809 | — | — | — | — | -0.3970546 | -2.775558e-17 | -0.3204482 |
| top250_mean/log1p_cpm | all | StrongSpotRidge | 1.350138 | 0.4910265 | 0.8591114 | 0.1204323 | 0.09930406 | 20.43011 | 5.017921 | 0.01959674 | -0.001016688 | -0.05816932 |
| top250_mean/log1p_cpm | stnet_disjoint | StrongSpotRidge | 1.196804 | 0.4670197 | 0.7297845 | 0.1394657 | 0.1143223 | 30.65693 | 10.58394 | 0.09982119 | 0.002188068 | -0.1547465 |
| top250_mean/log1p_cpm | all | StrongDecoupledRidge | 1.382077 | 0.5437974 | 0.8382801 | 0.152725 | 0.1398136 | 29.7491 | 7.526882 | -0.09768484 | 0.02891634 | -0.07913715 |
| top250_mean/log1p_cpm | stnet_disjoint | StrongDecoupledRidge | 1.241999 | 0.5321095 | 0.7098897 | 0.1733603 | 0.1711656 | 40.87591 | 17.51825 | -0.08011959 | 0.03656989 | -0.2021536 |
| top250_mean/log1p_cpm | all | DecoupledContextMLP | 1.397163 | 0.5438524 | 0.8533102 | 0.1033661 | 0.07020112 | 15.82734 | 3.597122 | -0.114396 | 0.01390076 | -0.0897485 |
| top250_mean/log1p_cpm | stnet_disjoint | DecoupledContextMLP | 1.255331 | 0.5322196 | 0.7231112 | 0.11584 | 0.08374362 | 22.71062 | 10.25641 | -0.08783031 | 0.02153298 | -0.2126921 |
| top250_mean/log1p_cpm | all | MorphoField-Isotropic | 1.396173 | 0.5438476 | 0.8523254 | 0.1055465 | 0.07794058 | 17.6259 | 4.676259 | -0.1122379 | 0.01509108 | -0.08893244 |
| top250_mean/log1p_cpm | stnet_disjoint | MorphoField-Isotropic | 1.254426 | 0.53221 | 0.7222164 | 0.1170412 | 0.08892512 | 24.26471 | 10.29412 | -0.08735205 | 0.02267281 | -0.2118289 |
| top250_mean/log1p_cpm | all | MorphoField-NoSink | 1.397134 | 0.5438335 | 0.8533009 | 0.1046278 | 0.07779821 | 14.38849 | 4.676259 | -0.1140995 | 0.01327215 | -0.08999816 |
| top250_mean/log1p_cpm | stnet_disjoint | MorphoField-NoSink | 1.256201 | 0.5321818 | 0.7240195 | 0.1144959 | 0.08916525 | 20.95588 | 8.823529 | -0.09396667 | 0.0192173 | -0.2140808 |
| top250_mean/log1p_cpm | all | MorphoField-ST | 1.396208 | 0.5438478 | 0.8523604 | 0.1056325 | 0.07679627 | 17.6259 | 4.676259 | -0.1121312 | 0.01506631 | -0.0889521 |
| top250_mean/log1p_cpm | stnet_disjoint | MorphoField-ST | 1.254477 | 0.5322105 | 0.7222663 | 0.1173838 | 0.09181352 | 24.26471 | 10.66176 | -0.08653363 | 0.02264606 | -0.2118542 |
| top250_mean/log1p_raw | all | ConstantMean | 0.9015652 | 0.4356082 | 0.465957 | — | — | — | — | -0.5072193 | 0 | -0.1367172 |
| top250_mean/log1p_raw | stnet_disjoint | ConstantMean | 1.155212 | 0.5778234 | 0.5773888 | — | — | — | — | -0.4598542 | -2.775558e-17 | -0.3402879 |
| top250_mean/log1p_raw | all | StrongSpotRidge | 0.7509443 | 0.3387697 | 0.4121746 | 0.2904059 | 0.2928787 | 84.58781 | 46.95341 | 0.240084 | 0.07262955 | 0.0008638297 |
| top250_mean/log1p_raw | stnet_disjoint | StrongSpotRidge | 0.8728158 | 0.3966427 | 0.4761731 | 0.3968041 | 0.4077186 | 90.87591 | 78.83212 | 0.3131895 | 0.1422647 | -0.03007827 |
| top250_mean/log1p_raw | all | StrongDecoupledRidge | 0.7848338 | 0.3630519 | 0.4217819 | 0.3273233 | 0.3281803 | 91.39785 | 63.44086 | 0.188561 | 0.05054818 | -0.05526037 |
| top250_mean/log1p_raw | stnet_disjoint | StrongDecoupledRidge | 0.8930471 | 0.4155771 | 0.47747 | 0.4731256 | 0.4779452 | 95.25547 | 90.14599 | 0.2862308 | 0.1490724 | -0.05176595 |
| top250_mean/log1p_raw | all | DecoupledContextMLP | 0.7676263 | 0.3631163 | 0.40451 | 0.30943 | 0.3093051 | 89.60573 | 55.55556 | 0.2152224 | 0.08339287 | -0.03405141 |
| top250_mean/log1p_raw | stnet_disjoint | DecoupledContextMLP | 0.871235 | 0.4157059 | 0.4555291 | 0.4369275 | 0.4434645 | 95.25547 | 89.78102 | 0.3231507 | 0.1803955 | -0.03037225 |
| top250_mean/log1p_raw | all | MorphoField-Isotropic | 0.7672391 | 0.3631131 | 0.404126 | 0.311208 | 0.3135581 | 90.32258 | 56.2724 | 0.2162342 | 0.08380548 | -0.03370757 |
| top250_mean/log1p_raw | stnet_disjoint | MorphoField-Isotropic | 0.8704297 | 0.4156995 | 0.4547302 | 0.4364609 | 0.4421957 | 95.25547 | 88.68613 | 0.3240192 | 0.1813677 | -0.02966755 |
| top250_mean/log1p_raw | all | MorphoField-NoSink | 0.7677785 | 0.3631085 | 0.40467 | 0.3111272 | 0.3112207 | 91.03943 | 56.63082 | 0.2159836 | 0.08300953 | -0.03411173 |
| top250_mean/log1p_raw | stnet_disjoint | MorphoField-NoSink | 0.8715077 | 0.4156904 | 0.4558173 | 0.4360405 | 0.4424771 | 95.25547 | 88.32117 | 0.3229423 | 0.1797816 | -0.03071708 |
| top250_mean/log1p_raw | all | MorphoField-ST | 0.7672182 | 0.3631132 | 0.404105 | 0.311237 | 0.3137758 | 90.32258 | 56.2724 | 0.2162983 | 0.0838228 | -0.03368944 |
| top250_mean/log1p_raw | stnet_disjoint | MorphoField-ST | 0.8703798 | 0.4156997 | 0.4546801 | 0.4365002 | 0.4429399 | 95.25547 | 88.68613 | 0.3241448 | 0.1814255 | -0.02962605 |
| top250_mean/raw | all | ConstantMean | 134.7143 | 66.17451 | 68.53982 | — | — | — | — | -0.4723544 | -2.081668e-16 | -0.12713 |
| top250_mean/raw | stnet_disjoint | ConstantMean | 203.0364 | 101.3628 | 101.6736 | — | — | — | — | -0.3844326 | 2.775558e-17 | -0.2118587 |
| top250_mean/raw | all | StrongSpotRidge | 128.1844 | 65.86512 | 62.31924 | 0.2853687 | 0.2878907 | 85.30466 | 43.01075 | 0.1479697 | 0.07815465 | -0.05544281 |
| top250_mean/raw | stnet_disjoint | StrongSpotRidge | 194.4928 | 102.7675 | 91.72527 | 0.402548 | 0.4124155 | 92.33577 | 81.0219 | 0.2206923 | 0.08087629 | -0.1519804 |
| top250_mean/raw | all | StrongDecoupledRidge | 133.777 | 71.23436 | 62.54264 | 0.3025194 | 0.3047194 | 88.88889 | 51.97133 | 0.1023135 | 0.07954897 | -0.1425799 |
| top250_mean/raw | stnet_disjoint | StrongDecoupledRidge | 200.6471 | 109.1436 | 91.50354 | 0.4496779 | 0.464419 | 93.79562 | 88.32117 | 0.2198635 | 0.09755361 | -0.216402 |
| top250_mean/raw | all | DecoupledContextMLP | 134.1101 | 71.25159 | 62.8585 | 0.2959712 | 0.3012149 | 87.09677 | 50.17921 | 0.1134733 | 0.04319656 | -0.1644207 |
| top250_mean/raw | stnet_disjoint | DecoupledContextMLP | 199.4364 | 109.178 | 90.25831 | 0.4219576 | 0.4272373 | 94.52555 | 85.76642 | 0.2251466 | 0.07733977 | -0.2280243 |
| top250_mean/raw | all | MorphoField-Isotropic | 134.0272 | 71.2507 | 62.7765 | 0.297909 | 0.3030266 | 87.4552 | 50.89606 | 0.1150971 | 0.04262901 | -0.1640738 |
| top250_mean/raw | stnet_disjoint | MorphoField-Isotropic | 199.0177 | 109.1763 | 89.84141 | 0.4213173 | 0.4263143 | 95.62044 | 85.40146 | 0.2261688 | 0.08020437 | -0.2254453 |
| top250_mean/raw | all | MorphoField-NoSink | 134.5252 | 71.2387 | 63.28652 | 0.2976358 | 0.3049376 | 89.24731 | 52.32975 | 0.1146261 | 0.04093324 | -0.1648111 |
| top250_mean/raw | stnet_disjoint | MorphoField-NoSink | 200.0865 | 109.1523 | 90.93418 | 0.4205569 | 0.4249584 | 94.89051 | 85.76642 | 0.2245809 | 0.07537053 | -0.2278153 |
| top250_mean/raw | all | MorphoField-ST | 134.0454 | 71.25057 | 62.79483 | 0.2978728 | 0.3032199 | 87.81362 | 50.89606 | 0.1151932 | 0.04233837 | -0.1642926 |
| top250_mean/raw | stnet_disjoint | MorphoField-ST | 199.0494 | 109.176 | 89.87337 | 0.4212313 | 0.424947 | 95.62044 | 85.40146 | 0.2263107 | 0.07975746 | -0.2257654 |
| top250_hvg/log1p_cpm | all | ConstantMean | 1.42579 | 0.5657174 | 0.8600722 | — | — | — | — | -0.3821734 | 5.551115e-17 | -0.1149608 |
| top250_hvg/log1p_cpm | stnet_disjoint | ConstantMean | 1.336296 | 0.6182942 | 0.7180021 | — | — | — | — | -0.3853678 | -8.326673e-17 | -0.3218831 |
| top250_hvg/log1p_cpm | all | StrongSpotRidge | 1.354831 | 0.4964607 | 0.8583707 | 0.1165037 | 0.08891845 | 18.87417 | 4.635762 | 0.01852037 | -0.003112735 | -0.06023206 |
| top250_hvg/log1p_cpm | stnet_disjoint | StrongSpotRidge | 1.19062 | 0.476577 | 0.714043 | 0.135136 | 0.1040746 | 29.18149 | 9.964413 | 0.07909346 | -0.0001493521 | -0.1638382 |
| top250_hvg/log1p_cpm | all | StrongDecoupledRidge | 1.383959 | 0.5481066 | 0.8358524 | 0.1492406 | 0.132113 | 27.15232 | 8.278146 | -0.07616512 | 0.02826618 | -0.08043468 |
| top250_hvg/log1p_cpm | stnet_disjoint | StrongDecoupledRidge | 1.227379 | 0.5349347 | 0.6924442 | 0.1717577 | 0.1699867 | 39.50178 | 18.50534 | -0.08229301 | 0.03596827 | -0.2051094 |
| top250_hvg/log1p_cpm | all | DecoupledContextMLP | 1.398918 | 0.5481721 | 0.8507455 | 0.09543912 | 0.06547574 | 12 | 3.333333 | -0.1000923 | 0.01119505 | -0.09178487 |
| top250_hvg/log1p_cpm | stnet_disjoint | DecoupledContextMLP | 1.245506 | 0.5350658 | 0.7104401 | 0.09096926 | 0.07124409 | 17.02899 | 2.898551 | -0.1405119 | 0.0121809 | -0.2213415 |
| top250_hvg/log1p_cpm | all | MorphoField-Isotropic | 1.397779 | 0.5481857 | 0.849593 | 0.09840922 | 0.06347248 | 14.33333 | 4.333333 | -0.1001402 | 0.01377685 | -0.09048248 |
| top250_hvg/log1p_cpm | stnet_disjoint | MorphoField-Isotropic | 1.24213 | 0.5350929 | 0.7070373 | 0.09984224 | 0.07546751 | 18.77256 | 6.498195 | -0.127205 | 0.01853875 | -0.217244 |
| top250_hvg/log1p_cpm | all | MorphoField-NoSink | 1.397744 | 0.5481845 | 0.8495598 | 0.09880434 | 0.06591021 | 14.33333 | 4.333333 | -0.09982125 | 0.01382236 | -0.090453 |
| top250_hvg/log1p_cpm | stnet_disjoint | MorphoField-NoSink | 1.24209 | 0.5350905 | 0.7069999 | 0.1004066 | 0.07671669 | 19.13357 | 6.498195 | -0.1271508 | 0.0186 | -0.2171994 |
| top250_hvg/log1p_cpm | all | MorphoField-ST | 1.397776 | 0.5481857 | 0.8495906 | 0.09857477 | 0.06359063 | 14 | 4.333333 | -0.100178 | 0.01378056 | -0.09048024 |
| top250_hvg/log1p_cpm | stnet_disjoint | MorphoField-ST | 1.242135 | 0.535093 | 0.7070417 | 0.09987609 | 0.07501004 | 18.77256 | 6.498195 | -0.1271733 | 0.01853537 | -0.2172475 |
| top250_hvg/log1p_raw | all | ConstantMean | 0.845833 | 0.4149308 | 0.4309021 | — | — | — | — | -0.4554051 | -6.938894e-17 | -0.1449972 |
| top250_hvg/log1p_raw | stnet_disjoint | ConstantMean | 1.08613 | 0.5564866 | 0.5296436 | — | — | — | — | -0.4340052 | -8.326673e-17 | -0.3438985 |
| top250_hvg/log1p_raw | all | StrongSpotRidge | 0.7130795 | 0.3248113 | 0.3882683 | 0.266294 | 0.2595644 | 70.19868 | 33.77483 | 0.2056002 | 0.06106444 | -0.01008287 |
| top250_hvg/log1p_raw | stnet_disjoint | StrongSpotRidge | 0.8388663 | 0.3933094 | 0.4455569 | 0.363236 | 0.3803969 | 85.40925 | 68.68327 | 0.2636314 | 0.1296781 | -0.05398703 |
| top250_hvg/log1p_raw | all | StrongDecoupledRidge | 0.7411129 | 0.3486799 | 0.392433 | 0.3019579 | 0.300139 | 77.81457 | 50.33113 | 0.1642767 | 0.0513369 | -0.06054828 |
| top250_hvg/log1p_raw | stnet_disjoint | StrongDecoupledRidge | 0.8563425 | 0.4112065 | 0.4451361 | 0.4389762 | 0.4446801 | 91.45907 | 81.49466 | 0.2395575 | 0.1378155 | -0.07577316 |
| top250_hvg/log1p_raw | all | DecoupledContextMLP | 0.729561 | 0.3487554 | 0.3808056 | 0.2896944 | 0.2849524 | 79.4702 | 42.05298 | 0.186061 | 0.07474475 | -0.04627158 |
| top250_hvg/log1p_raw | stnet_disjoint | DecoupledContextMLP | 0.8402827 | 0.4113575 | 0.4289252 | 0.4055147 | 0.4168514 | 90.74733 | 79.00356 | 0.2694768 | 0.1642087 | -0.05825237 |
| top250_hvg/log1p_raw | all | MorphoField-Isotropic | 0.7292772 | 0.3487471 | 0.3805301 | 0.2897265 | 0.2857019 | 78.47682 | 42.38411 | 0.186315 | 0.07445532 | -0.04662155 |
| top250_hvg/log1p_raw | stnet_disjoint | MorphoField-Isotropic | 0.8388695 | 0.4113409 | 0.4275287 | 0.407687 | 0.4152321 | 91.81495 | 79.35943 | 0.271858 | 0.1663334 | -0.05684586 |
| top250_hvg/log1p_raw | all | MorphoField-NoSink | 0.7292889 | 0.3487462 | 0.3805427 | 0.2897839 | 0.285723 | 78.47682 | 42.38411 | 0.186321 | 0.07441616 | -0.04663776 |
| top250_hvg/log1p_raw | stnet_disjoint | MorphoField-NoSink | 0.8388866 | 0.4113392 | 0.4275475 | 0.4078082 | 0.4138115 | 91.81495 | 79.7153 | 0.271864 | 0.1662735 | -0.05687667 |
| top250_hvg/log1p_raw | all | MorphoField-ST | 0.7292748 | 0.3487472 | 0.3805276 | 0.2896943 | 0.2856974 | 78.47682 | 42.38411 | 0.1862998 | 0.07446192 | -0.04661774 |
| top250_hvg/log1p_raw | stnet_disjoint | MorphoField-ST | 0.8388676 | 0.411341 | 0.4275266 | 0.4076645 | 0.4152177 | 91.81495 | 79.35943 | 0.2718568 | 0.1663384 | -0.05684298 |
| top250_hvg/raw | all | ConstantMean | 119.2917 | 61.38865 | 57.90305 | — | — | — | — | -0.4264262 | -2.63678e-16 | -0.1318806 |
| top250_hvg/raw | stnet_disjoint | ConstantMean | 179.3149 | 94.95938 | 84.35555 | — | — | — | — | -0.3675091 | -1.387779e-16 | -0.2392083 |
| top250_hvg/raw | all | StrongSpotRidge | 114.9659 | 61.76185 | 53.20403 | 0.2605029 | 0.2613456 | 70.86093 | 30.13245 | 0.1185116 | 0.07211196 | -0.0687756 |
| top250_hvg/raw | stnet_disjoint | StrongSpotRidge | 174.8752 | 97.80011 | 77.07511 | 0.3669817 | 0.3735514 | 86.121 | 69.75089 | 0.1766994 | 0.07171383 | -0.1927961 |
| top250_hvg/raw | all | StrongDecoupledRidge | 121.5953 | 67.82531 | 53.76996 | 0.2787074 | 0.2794062 | 75.16556 | 41.72185 | 0.1346598 | 0.07447229 | -0.1729526 |
| top250_hvg/raw | stnet_disjoint | StrongDecoupledRidge | 181.1303 | 103.266 | 77.86431 | 0.4136464 | 0.4270953 | 88.6121 | 78.29181 | 0.1779494 | 0.08094096 | -0.2450139 |
| top250_hvg/raw | all | DecoupledContextMLP | 121.824 | 67.848 | 53.97601 | 0.2776217 | 0.2758618 | 78.1457 | 39.40397 | 0.1436338 | 0.05421802 | -0.1820366 |
| top250_hvg/raw | stnet_disjoint | DecoupledContextMLP | 181.3196 | 103.321 | 77.99862 | 0.3895291 | 0.4022982 | 89.32384 | 77.2242 | 0.1779478 | 0.05352475 | -0.2596463 |
| top250_hvg/raw | all | MorphoField-Isotropic | 121.4261 | 67.84851 | 53.57763 | 0.2784021 | 0.2756915 | 76.82119 | 39.40397 | 0.1449368 | 0.05216196 | -0.1837061 |
| top250_hvg/raw | stnet_disjoint | MorphoField-Isotropic | 180.2889 | 103.322 | 76.96699 | 0.3927854 | 0.399143 | 89.67972 | 76.86833 | 0.1814624 | 0.05832508 | -0.2573997 |
| top250_hvg/raw | all | MorphoField-NoSink | 121.4567 | 67.84797 | 53.60873 | 0.2783923 | 0.275457 | 76.82119 | 39.40397 | 0.1448964 | 0.05153726 | -0.1840705 |
| top250_hvg/raw | stnet_disjoint | MorphoField-NoSink | 180.3283 | 103.3209 | 77.00739 | 0.392825 | 0.4002141 | 89.67972 | 76.86833 | 0.1814662 | 0.05782462 | -0.2576769 |
| top250_hvg/raw | all | MorphoField-ST | 121.4274 | 67.84852 | 53.57887 | 0.2783693 | 0.2753696 | 76.82119 | 39.40397 | 0.1449226 | 0.05214497 | -0.1837302 |
| top250_hvg/raw | stnet_disjoint | MorphoField-ST | 180.2828 | 103.322 | 76.96078 | 0.3927672 | 0.3991859 | 89.67972 | 76.86833 | 0.1814713 | 0.05839454 | -0.257366 |

### Full-model gains and paired patient results

| Panel / scale | Subset | Comparator | Total MSE gain % | Mean-bias MSE gain % | Within MSE gain % | Within r gain % | Median gain % | % > .2 gain % | % > .3 gain % | Pooled gene r gain % | Within R² gain % | Overall R² gain % | MSE W/L/T/U | Within r W/L/T/U |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/log1p_cpm | all | StrongSpotRidge | -3.412265 | -10.75732 | 0.7858158 | -12.28889 | -22.66552 | -13.72586 | -6.808839 | -672.1934 | 1581.901 | -52.91928 | 2/6/0/0 | 5/3/0/0 |
| top250_mean/log1p_cpm | all | StrongDecoupledRidge | -1.022429 | -0.00928276 | -1.679663 | -30.83485 | -45.07239 | -40.7515 | -37.87256 | -14.78879 | -47.89692 | -12.40246 | 1/7/0/0 | 3/5/0/0 |
| top250_mean/log1p_cpm | all | DecoupledContextMLP | 0.06830495 | 0.0008395164 | 0.1113037 | 2.19256 | 9.394645 | 11.36364 | 30 | 1.979759 | 8.384736 | 0.887368 | 5/3/0/0 | 4/4/0/0 |
| top250_mean/log1p_cpm | stnet_disjoint | StrongSpotRidge | -4.81888 | -13.95888 | 1.030192 | -15.83322 | -19.68891 | -20.85084 | 0.7352941 | -186.6886 | 934.9796 | -36.90408 | 1/3/0/0 | 2/2/0/0 |
| top250_mean/log1p_cpm | stnet_disjoint | StrongDecoupledRidge | -1.004638 | -0.01897286 | -1.743459 | -32.28915 | -46.35982 | -40.63813 | -39.13909 | -8.005591 | -38.07458 | -4.798652 | 0/4/0/0 | 1/3/0/0 |
| top250_mean/log1p_cpm | stnet_disjoint | DecoupledContextMLP | 0.06803085 | 0.001715745 | 0.1168397 | 1.332661 | 9.636435 | 6.842979 | 3.952206 | 1.476348 | 5.169176 | 0.3939386 | 2/2/0/0 | 2/2/0/0 |
| top250_mean/log1p_raw | all | StrongSpotRidge | -2.167129 | -7.185862 | 1.957809 | 7.173115 | 7.13506 | 6.779661 | 19.84733 | -9.907212 | 15.41144 | -4000.01 | 3/5/0/0 | 6/2/0/0 |
| top250_mean/log1p_raw | all | StrongDecoupledRidge | 2.244499 | -0.01689409 | 4.191009 | -4.914494 | -4.389222 | -1.176471 | -11.29944 | 14.71 | 65.82754 | 39.03507 | 7/1/0/0 | 4/4/0/0 |
| top250_mean/log1p_raw | all | DecoupledContextMLP | 0.05315539 | 0.0008451453 | 0.1001127 | 0.5839723 | 1.445398 | 0.8 | 1.290323 | 0.4999107 | 0.515548 | 1.063013 | 4/4/0/0 | 6/2/0/0 |
| top250_mean/log1p_raw | stnet_disjoint | StrongSpotRidge | 0.2790935 | -4.804582 | 4.513694 | 10.00395 | 8.638616 | 4.819277 | 12.5 | 3.49798 | 27.52675 | 1.503475 | 2/2/0/0 | 4/0/0/0 |
| top250_mean/log1p_raw | stnet_disjoint | StrongDecoupledRidge | 2.538193 | -0.02951819 | 4.77306 | -7.741147 | -7.324122 | 0 | -1.619433 | 13.24596 | 21.70297 | 42.76924 | 3/1/0/0 | 1/3/0/0 |
| top250_mean/log1p_raw | stnet_disjoint | DecoupledContextMLP | 0.09815794 | 0.00147654 | 0.1863873 | -0.09778886 | -0.1182988 | 0 | -1.219512 | 0.307616 | 0.5709518 | 2.456867 | 2/2/0/0 | 2/2/0/0 |
| top250_mean/raw | all | StrongSpotRidge | -4.572346 | -8.176474 | -0.7631479 | 4.381732 | 5.324677 | 2.941176 | 18.33333 | -22.15085 | -45.82745 | -196.328 | 3/5/0/0 | 5/3/0/0 |
| top250_mean/raw | all | StrongDecoupledRidge | -0.2006232 | -0.0227474 | -0.4032188 | -1.535972 | -0.4920744 | -1.209677 | -2.068966 | 12.58845 | -46.77698 | -15.22839 | 1/7/0/0 | 5/3/0/0 |
| top250_mean/raw | all | DecoupledContextMLP | 0.04824197 | 0.001431839 | 0.1013023 | 0.6425024 | 0.6656375 | 0.8230453 | 1.428571 | 1.515641 | -1.986704 | 0.07793628 | 4/4/0/0 | 5/3/0/0 |
| top250_mean/raw | stnet_disjoint | StrongSpotRidge | -2.342807 | -6.23591 | 2.018963 | 4.641252 | 3.03855 | 3.557312 | 5.405405 | 2.54579 | -1.383391 | -48.549 | 2/2/0/0 | 3/1/0/0 |
| top250_mean/raw | stnet_disjoint | StrongDecoupledRidge | 0.796305 | -0.0296925 | 1.781538 | -6.326 | -8.499225 | 1.945525 | -3.305785 | 2.932336 | -18.24243 | -4.326837 | 1/3/0/0 | 1/3/0/0 |
| top250_mean/raw | stnet_disjoint | DecoupledContextMLP | 0.1940361 | 0.001868889 | 0.426485 | -0.1721229 | -0.5360714 | 1.158301 | -0.4255319 | 0.5170397 | 3.126065 | 0.9906577 | 3/1/0/0 | 1/3/0/0 |
| top250_hvg/log1p_cpm | all | StrongSpotRidge | -3.169757 | -10.41874 | 1.02288 | -15.38912 | -28.48433 | -25.82456 | -6.52381 | -640.9073 | 542.7155 | -50.2194 | 2/6/0/0 | 4/4/0/0 |
| top250_hvg/log1p_cpm | all | StrongDecoupledRidge | -0.9983861 | -0.01443612 | -1.643607 | -33.94907 | -51.86648 | -48.43902 | -47.65333 | -31.52745 | -51.24717 | -12.48909 | 1/7/0/0 | 2/6/0/0 |
| top250_hvg/log1p_cpm | all | DecoupledContextMLP | 0.08159087 | -0.002475813 | 0.1357587 | 3.285502 | -2.879108 | 16.66667 | 30 | -0.08565852 | 23.09515 | 1.421397 | 2/6/0/0 | 4/4/0/0 |
| top250_hvg/log1p_cpm | stnet_disjoint | StrongSpotRidge | -4.326704 | -12.27839 | 0.9805276 | -26.09214 | -27.92663 | -35.66963 | -34.78597 | -260.7886 | 12510.51 | -32.59878 | 1/3/0/0 | 1/3/0/0 |
| top250_hvg/log1p_cpm | stnet_disjoint | StrongDecoupledRidge | -1.202215 | -0.02958304 | -2.108109 | -41.85058 | -55.87298 | -52.47666 | -64.88475 | -54.53714 | -48.46745 | -5.917859 | 0/4/0/0 | 0/4/0/0 |
| top250_hvg/log1p_cpm | stnet_disjoint | DecoupledContextMLP | 0.2706808 | -0.0050729 | 0.4783638 | 9.791031 | 5.285986 | 10.23888 | 124.1877 | 9.49287 | 52.16744 | 1.849636 | 2/2/0/0 | 4/0/0/0 |
| top250_hvg/log1p_raw | all | StrongSpotRidge | -2.271173 | -7.369165 | 1.993625 | 8.787367 | 10.06803 | 11.79245 | 25.4902 | -9.387372 | 21.9399 | -362.3459 | 3/5/0/0 | 6/2/0/0 |
| top250_hvg/log1p_raw | all | StrongDecoupledRidge | 1.597338 | -0.01928969 | 3.033724 | -4.061372 | -4.811652 | 0.8510638 | -15.78947 | 13.40611 | 45.04559 | 23.00731 | 6/2/0/0 | 4/4/0/0 |
| top250_hvg/log1p_raw | all | DecoupledContextMLP | 0.039227 | 0.002369396 | 0.07298253 | -5.012276e-05 | 0.2614449 | -1.25 | 0.7874016 | 0.1283591 | -0.3783956 | -0.7481172 | 2/6/0/0 | 2/6/0/0 |
| top250_hvg/log1p_raw | stnet_disjoint | StrongSpotRidge | -0.0001490169 | -4.584594 | 4.046707 | 12.23131 | 9.153808 | 7.5 | 15.54404 | 3.120013 | 28.27024 | -5.290067 | 2/2/0/0 | 4/0/0/0 |
| top250_hvg/log1p_raw | stnet_disjoint | StrongDecoupledRidge | 2.040653 | -0.032712 | 3.95598 | -7.132886 | -6.625517 | 0.3891051 | -2.620087 | 13.48288 | 20.69647 | 24.9827 | 3/1/0/0 | 1/3/0/0 |
| top250_hvg/log1p_raw | stnet_disjoint | DecoupledContextMLP | 0.1684158 | 0.004017649 | 0.3260807 | 0.5301488 | -0.3919104 | 1.176471 | 0.4504505 | 0.8831597 | 1.296977 | 2.419442 | 2/2/0/0 | 2/2/0/0 |
| top250_hvg/raw | all | StrongSpotRidge | -5.620369 | -9.855065 | -0.7045271 | 6.858415 | 5.366082 | 8.411215 | 30.76923 | 22.28556 | -27.68888 | -167.1444 | 1/7/0/0 | 5/3/0/0 |
| top250_hvg/raw | all | StrongDecoupledRidge | 0.1380643 | -0.03421609 | 0.3553785 | -0.1213202 | -1.44471 | 2.202643 | -5.555556 | 7.62126 | -29.98071 | -6.231536 | 2/6/0/0 | 5/3/0/0 |
| top250_hvg/raw | all | DecoupledContextMLP | 0.3255732 | -0.0007641413 | 0.7357801 | 0.2693014 | -0.1784092 | -1.694915 | 0 | 0.8972934 | -3.823548 | -0.9303331 | 4/4/0/0 | 2/6/0/0 |
| top250_hvg/raw | stnet_disjoint | StrongSpotRidge | -3.092233 | -5.646092 | 0.1483416 | 7.026367 | 6.862387 | 4.132231 | 10.20408 | 2.700592 | -18.57284 | -33.49125 | 0/4/0/0 | 3/1/0/0 |
| top250_hvg/raw | stnet_disjoint | StrongDecoupledRidge | 0.467934 | -0.05419428 | 1.160397 | -5.04761 | -6.534697 | 1.204819 | -1.818182 | 1.979183 | -27.85539 | -5.041391 | 1/3/0/0 | 1/3/0/0 |
| top250_hvg/raw | stnet_disjoint | DecoupledContextMLP | 0.5718117 | -0.001003581 | 1.330592 | 0.8312677 | -0.7736085 | 0.3984064 | -0.4608295 | 1.980098 | 9.098198 | 0.878233 | 3/1/0/0 | 1/3/0/0 |

### Held-out PDE diagnostics

| Panel / arm | Residual mean | Residual max | Slides ≥1e-4 | Length min / med / max | p mean | p SD | p10 | p90 | Paracrine % | Intrinsic % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top250_mean/MorphoField-Isotropic | 0.0001271241 | 0.0007066131 | 8 | 0.2426 / 0.2503 / 0.2569 | 1 | 0 | 1 | 1 | 2.292436 | 97.70756 |
| top250_mean/MorphoField-NoSink | 1.965338e-05 | 0.0004754066 | 5 | 0.2442 / 0.2503 / 0.2571 | 0.4975782 | 0.1256379 | 0.3280836 | 0.6538393 | 3.089297 | 96.9107 |
| top250_mean/MorphoField-ST | 3.216495e-06 | 0.0001321435 | 1 | 0.2435 / 0.2509 / 0.2566 | 0.5039083 | 0.1322718 | 0.3202401 | 0.6703707 | 2.304912 | 97.69509 |
| top250_hvg/MorphoField-Isotropic | 0.0001312074 | 0.0008699447 | 8 | 0.2444 / 0.2501 / 0.2581 | 1 | 0 | 1 | 1 | 2.603715 | 97.39629 |
| top250_hvg/MorphoField-NoSink | 2.47329e-05 | 0.0003871918 | 5 | 0.2437 / 0.2502 / 0.2578 | 0.5024437 | 0.1330831 | 0.3320201 | 0.6705924 | 3.373098 | 96.6269 |
| top250_hvg/MorphoField-ST | 3.942766e-06 | 0.0001547635 | 2 | 0.2441 / 0.2501 / 0.2583 | 0.5048168 | 0.1359635 | 0.3391834 | 0.6744891 | 2.606925 | 97.39308 |

### Full-model raw mass calibration

| Panel | Median predicted / observed | Min | Max |
| --- | --- | --- | --- |
| top250_mean | 1.284574 | 0.4872639 | 2.005732 |
| top250_hvg | 1.252417 | 0.5486155 | 2.094895 |
