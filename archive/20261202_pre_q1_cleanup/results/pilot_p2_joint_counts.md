# Paradigm II minimal discriminative pilot

**No-Go.** On 14,957 held-out STNet pairs from 23 patients and 67 slides, Paradigm II scored 149.254076 nat/pair. The strongest rival, `SignedLowRank_PoissonLognormal`, scored 140.838142. The paired gain was -8.415934 nat/pair (95% CI [-10.516605, -6.612553], 0/23 wins). Gain versus the same-marginal geometric rival was -0.080989 nat/pair.

The exact shift covariance was +0.127329 on same-gradient gene-pairs and -0.0225566 on opposite-gradient gene-pairs. The corresponding empirical residual cross-products averaged +590.134 and +571.721. The cross-products include H&E mean error and shared depth. An externally unmeasured registration error cannot be identified from their agreement alone.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Data and panel | Native integer counts, no offsets, normalization, censoring or depth filter. Rank genes present in every training slide by pooled raw count mean (ID breaks ties). Re-rank the top eight separately in every inner training partition and in the outer/full STNet refit. Missing validation genes are omitted from that slide's likelihood. |
| Splits | Stage 2A STNet patient folds use seed 42. Three inner folds use seed 42 plus the one-based fold number. External field refit uses all STNet and three inner folds with seed 48. No HER2ST RNA is used in fitting, calibration or preprocessing. |
| Mean field training | Training-only patient/slide-balanced PCA uses 96 Kaiko axes. A standardized weighted ridge head predicts log(raw spot mean + 0.5) from slide PC means and SDs, with penalty 2. A second ridge head predicts within-slide-centered log1p(raw count) from centered local, 6- and 18-neighbor PCs, with penalty 0.5. The raw slide mean has a patient-balanced training-only multiplicative retransformation. Each patient, then slide, has equal fitting weight. Spot weight is uniform within slide. |
| Physical field | Original ST lattice at 200 µm pitch, circular 50 µm radius. Positive continuous Gaussian lattice interpolation with 100 µm bandwidth and a constant component. H&E-only nearest anchors fill the finite bounding rectangle plus three pitches on each side. Disk masses use the noncentral chi-square CDF and nominal gradients use the analytic boundary integral. One gene-wise scale fixes the nominal integrated slide mean to the H&E slide head. The field is an interpolation of spot-level embeddings. |
| Geometry and pairing | Nine shifts: zero and eight directions of length 50 µm. Direction weights are isotropic and learned total nonzero mass is shared across directions, genes and blocks. One deterministic maximum-cardinality cardinal-neighbor matching per slide uses physical spot coordinates and no expression or gradient. Unmatched H&E spots remain in the field and pairs missing an assay partner are omitted from scoring. Gene-pair strata use the sign of the nominal gradient dot product in counts²/µm² with a 1e-14 flat tolerance. The shift radius is a platform-scale perturbation. |
| Gamma and coupling | Fit one global shape/rate kappa and one nonzero shift mass by pooled inner out-of-fold patient-macro joint NLL (kappa bounded 0.01–1000, mass 0–1). The geometric rival keeps the same shared block Gamma and enumerates all 81 independent shift combinations, matching each spot vector's marginal. Fixed independent NB shares its Gamma across genes within a spot and draws separate Gammas across spots. |
| Signed statistical rival | Rank-two common/contrast lognormal attenuation uses one variance and pair-dependent signed correlation. Correlation is 0.98*tanh of an intercept, standardized H&E cosine distance and absolute log nominal spot-total ratio. It sees no gradients or shifts. Fit on the same inner OOF fields and patient-macro likelihood with a 0.002 ridge penalty on the two correlation slopes. Mode-adaptive Gauss–Hermite integration uses 9 nodes per dimension in fitting and 15 in final scoring; the marginal zero quadrature uses 15 nodes. |
| Estimand and inference | Joint likelihood scores all 16 count channels in each STNet spot pair with a single block shift and Gamma. Average pairs within patient then weight patients equally. Positive delta favors Paradigm II. Report percentile paired patient bootstrap (10,000, seed 1729), including reselecting the strongest rival in each resample. Gene-specific diagnostics score the projected two-count joint law and reuse the same fitted blocks. Zero calibration reports both the absolute patient-macro rate gap and the mean within-patient absolute error. |
| Directional gate | Go requires gain ≥0.10 nat per spatial pair against the strongest rival, two-sided paired CI lower bound >0, and positive opposite-gradient projected gain against the geometric rival. Observed and predicted total covariance sign flips and brightness-adjusted covariance are mechanism diagnostics. |
| External transfer | A1, B1, C1, D1 with no STNet donor or image matches. Exact Ensembl stable-ID to display-symbol crosswalk from Ensembl REST. Carry the same frozen parameters and field into HER2ST and score the intersection of the eight full-STNet genes with all four source gene inventories. No depth adaptation. This checks direction on a reduced common panel. |

The platform geometry comes from [He et al.](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf) and [Andersson et al.](https://www.nature.com/articles/s41467-021-26271-2). The frozen symbol crosswalk uses [Ensembl stable-ID lookup](https://rest.ensembl.org/documentation/info/lookup).

For each gene, the interpolated density is proportional to the H&E anchor mean plus a sum of Gaussian bumps weighted by the anchor deviations from that mean. A common Gaussian lattice normalizer bounds the sum of the bump weights by one, so this is a positive weighted combination of the anchor means and the constant component. Integrating one bump over a displaced disk gives a noncentral chi-square CDF. The resulting multivariate negative binomial likelihood is a mixture over shared offsets.

## STNet patient-macro joint score

| Arm | NLL, nat/pair | Gain of Paradigm II | Paired 95% CI | Patient wins |
| --- | --- | --- | --- | --- |
| IndependentPoisson | 226.01158 | 76.757505 | [+48.882374, +113.763917] | 23/23 |
| FixedReg_IndependentNB | 141.41904 | -7.8350342 | [-9.737185, -6.146309] | 0/23 |
| IndependentShift_SharedMarginal | 149.17309 | -0.080988587 | [-0.121211, -0.042660] | 2/23 |
| FixedReg_SharedGamma | 149.82114 | 0.56706206 | [+0.316962, +0.895073] | 23/23 |
| SignedLowRank_PoissonLognormal | 140.83814 | -8.4159338 | [-10.516605, -6.612553] | 0/23 |
| ParadigmII_SharedShift_SharedGamma | 149.25408 | — | — | — |

Go criteria are evaluated individually below. Bootstrap re-selection of the best rival gave [-10.516605, -6.612553].

| Criterion | Passed |
| --- | --- |
| meets_0_10 | False |
| positive_ci | False |
| opposite_improves_vs_independent_shift | True |

## Calibrated shift and shared depth

| Fit | Inner pairs | Kappa | P(nonzero shift) | PLN sigma |
| --- | --- | --- | --- | --- |
| 1 | 12327 | 2.7604135 | 1 | 0.69690834 |
| 2 | 12176 | 1.4123655 | 1 | 0.81684296 |
| 3 | 11267 | 1.0652512 | 1 | 1.0080947 |
| 4 | 11784 | 1.347804 | 1 | 0.9139129 |
| 5 | 12274 | 1.1921501 | 1 | 0.88355163 |
| 6 | 14957 | 1.6723186 | 1 | 0.89513827 |

Nonzero shift mass reached the upper bound in 5/5 outer fits. The fitted mass describes the fixed candidate lattice under this likelihood.

## Gradient and covariance diagnostics

NLL gains here use the projected two-count joint law in nat per gene-pair. Covariances are in counts². Subtracting the matched independent-shift covariance removes the shared Gamma baseline with identical spot marginals.

| Cohort | Stratum | Gene-pairs | Gain vs strongest | Gain vs independent shift | Observed covariance | Brightness | Shift | Predicted total | Observed above independent shift | Predicted above independent shift | Fraction negative total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STNet | same | 100289 | -1.0626618 | -0.016637842 | 590.13432 | 347.5572 | 0.12732895 | 347.68453 | 242.67622 | 0.22643358 | 0 |
| STNet | opposite | 19367 | -1.0747396 | 0.0024865531 | 571.72139 | 363.49318 | -0.02255663 | 363.47062 | 208.21109 | -0.039679821 | 0 |
| HER2ST A1–D1 | same | 1427 | -1.7374036 | -0.012271608 | 1236.1366 | 156.74988 | 0.029625253 | 156.77951 | 1079.4044 | 0.047340329 | 0 |
| HER2ST A1–D1 | opposite | 235 | -2.186525 | 0.0025087541 | 1364.4499 | 174.35694 | -0.0071434132 | 174.3498 | 1190.0887 | -0.011414976 | 0 |

## Zero calibration

Each cell lists the observed rate, predicted rate, absolute gap between those macro rates, and mean absolute within-patient rate error. Gene and panel windows are scored separately.

| Cohort | Scope | Arm | Single spot | Two spots merged |
| --- | --- | --- | --- | --- |
| STNet | gene | IndependentPoisson | 0.081934 / 0.002465 / 0.079470 / 0.079470 | 0.053767 / 0.000435 / 0.053332 / 0.053333 |
| STNet | gene | FixedReg_IndependentNB | 0.081934 / 0.037464 / 0.044470 / 0.054312 | 0.053767 / 0.003179 / 0.050588 / 0.050862 |
| STNet | gene | IndependentShift_SharedMarginal | 0.081934 / 0.037404 / 0.044530 / 0.054328 | 0.053767 / 0.016734 / 0.037032 / 0.044388 |
| STNet | gene | FixedReg_SharedGamma | 0.081934 / 0.037464 / 0.044470 / 0.054312 | 0.053767 / 0.016761 / 0.037005 / 0.044382 |
| STNet | gene | SignedLowRank_PoissonLognormal | 0.081934 / 0.021922 / 0.060012 / 0.062872 | 0.053767 / 0.005237 / 0.048530 / 0.049165 |
| STNet | gene | ParadigmII_SharedShift_SharedGamma | 0.081934 / 0.037404 / 0.044530 / 0.054328 | 0.053767 / 0.016737 / 0.037030 / 0.044387 |
| STNet | panel | IndependentPoisson | 0.001232 / 0.000000 / 0.001232 / 0.001232 | 0.000000 / 0.000000 / 0.000000 / 0.000000 |
| STNet | panel | FixedReg_IndependentNB | 0.001232 / 0.002368 / 0.001136 / 0.002131 | 0.000000 / 0.000010 / 0.000010 / 0.000010 |
| STNet | panel | IndependentShift_SharedMarginal | 0.001232 / 0.002364 / 0.001133 / 0.002128 | 0.000000 / 0.001045 / 0.001045 / 0.001045 |
| STNet | panel | FixedReg_SharedGamma | 0.001232 / 0.002368 / 0.001136 / 0.002131 | 0.000000 / 0.001046 / 0.001046 / 0.001046 |
| STNet | panel | SignedLowRank_PoissonLognormal | 0.001232 / 0.000040 / 0.001192 / 0.001210 | 0.000000 / 0.000002 / 0.000002 / 0.000002 |
| STNet | panel | ParadigmII_SharedShift_SharedGamma | 0.001232 / 0.002364 / 0.001133 / 0.002128 | 0.000000 / 0.001045 / 0.001045 / 0.001045 |
| HER2ST A1–D1 | gene | IndependentPoisson | 0.124893 / 0.000054 / 0.124839 / 0.124839 | 0.074218 / 0.000000 / 0.074218 / 0.074218 |
| HER2ST A1–D1 | gene | FixedReg_IndependentNB | 0.124893 / 0.026011 / 0.098882 / 0.098882 | 0.074218 / 0.000855 / 0.073364 / 0.073694 |
| HER2ST A1–D1 | gene | IndependentShift_SharedMarginal | 0.124893 / 0.025987 / 0.098906 / 0.098906 | 0.074218 / 0.009084 / 0.065134 / 0.069182 |
| HER2ST A1–D1 | gene | FixedReg_SharedGamma | 0.124893 / 0.026011 / 0.098882 / 0.098882 | 0.074218 / 0.009093 / 0.065126 / 0.069176 |
| HER2ST A1–D1 | gene | SignedLowRank_PoissonLognormal | 0.124893 / 0.022387 / 0.102506 / 0.102506 | 0.074218 / 0.003706 / 0.070513 / 0.072006 |
| HER2ST A1–D1 | gene | ParadigmII_SharedShift_SharedGamma | 0.124893 / 0.025987 / 0.098906 / 0.098906 | 0.074218 / 0.009085 / 0.065133 / 0.069182 |
| HER2ST A1–D1 | panel | IndependentPoisson | 0.008809 / 0.000000 / 0.008809 / 0.008809 | 0.001736 / 0.000000 / 0.001736 / 0.001736 |
| HER2ST A1–D1 | panel | FixedReg_IndependentNB | 0.008809 / 0.003993 / 0.004816 / 0.007210 | 0.001736 / 0.000017 / 0.001719 / 0.001740 |
| HER2ST A1–D1 | panel | IndependentShift_SharedMarginal | 0.008809 / 0.003990 / 0.004819 / 0.007212 | 0.001736 / 0.001291 / 0.000445 / 0.002200 |
| HER2ST A1–D1 | panel | FixedReg_SharedGamma | 0.008809 / 0.003993 / 0.004816 / 0.007210 | 0.001736 / 0.001292 / 0.000444 / 0.002200 |
| HER2ST A1–D1 | panel | SignedLowRank_PoissonLognormal | 0.008809 / 0.001140 / 0.007668 / 0.008425 | 0.001736 / 0.000067 / 0.001669 / 0.001747 |
| HER2ST A1–D1 | panel | ParadigmII_SharedShift_SharedGamma | 0.008809 / 0.003990 / 0.004819 / 0.007212 | 0.001736 / 0.001291 / 0.000445 / 0.002200 |

## Frozen HER2ST A1–D1 directional check

Scored 554 pairs across four disjoint donors. The common panel was TFF3, TMSB10, GAPDH (3/8). Absent genes reduce this external endpoint to 6 observed count channels.

| Arm | NLL, nat/pair | Gain of Paradigm II | Patient wins |
| --- | --- | --- | --- |
| IndependentPoisson | 164.87103 | 65.107604 | 4/4 |
| FixedReg_IndependentNB | 96.415301 | -3.3481252 | 0/4 |
| IndependentShift_SharedMarginal | 99.809636 | 0.046209354 | 3/4 |
| FixedReg_SharedGamma | 100.07443 | 0.31099993 | 4/4 |
| SignedLowRank_PoissonLognormal | 95.618209 | -4.1452172 | 0/4 |
| ParadigmII_SharedShift_SharedGamma | 99.763426 | — | — |

## Data and numerical audit

The STNet matching covered 29,914 of 30,187 native spots. Unmatched spots contributed H&E anchors.

| Cohort | Patients | Slides | Native spots | Native zero fraction | Library median / max | Patient median-library fold range |
| --- | --- | --- | --- | --- | --- | --- |
| STNet | 23 | 67 | 30187 | 0.8919084 | 3440 / 31588 | 7.1765217 |
| HER2ST_A1_D1 | 4 | 4 | 1123 | 0.82491613 | 4715 / 35768 | 5.6144843 |

Adaptive PLN quadrature on systematic paired subsamples changed by at most 3.58398e-10 nat on STNet and 4.60624e-10 nat on HER2ST when increased from 15 to 21 nodes per dimension. JSON includes the five exact splits, inner calibrations, patient deltas, gene errors and gradient strata, spot and library distributions, and slide-level support.

CPU thread budget 32, elapsed 483.2 s. Slide preparation uses a 32-worker pool with one BLAS thread per worker. The installed OpenBLAS backends report 24, 24 threads during the fitting phase. Reproduce with `python -B scripts/07_pilot_p2_joint_counts.py`.
