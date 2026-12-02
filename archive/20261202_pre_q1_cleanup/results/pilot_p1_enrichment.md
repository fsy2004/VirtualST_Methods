# Paradigm I minimal discriminative pilot

Completed on NVIDIA GeForce RTX 4060 Laptop GPU in 1051.3 seconds.
STNet includes 23 patients, 67 slides and 30,187 RNA spots. Native zero fraction is 89.19% and the median library range across donors is 7.18×.

**Decision: do not advance.** ParadigmI_Cond2x2_NuclearNorm (mean + V_i) achieved -0.1367% deviance reduction against FixedEffectPoisson_Realloc (mean + V_i) with 5/23 patient wins and a 95% paired delta interval [-0.015964, -0.004366].
The 5% reduction gate failed, the 15/23 gate failed, and the positive CI gate failed.

The conditional arm improved on the positive baseline by 0.1434% with 20/23 wins. That gain used 0.518% of the certified same-marginal headroom. The conditional arm's deviance was 8.268761 versus 8.264312 at 1–500 UMI and 8.208112 versus 8.194652 above 3440 UMI.
Adding covariance reduced deviance with positive paired intervals for FixedEffectPoisson_Realloc, ParadigmI_Cond2x2_NuclearNorm. The interval favored mean-only inputs for StandardPoisson_Realloc and included zero for Matched_DynamicMIL_Realloc.

## Same-marginal headroom

| Quantity | Macro deviance | Recoverable % |
| --- | --- | --- |
| Positive baseline | 7.2333592 | 0 |
| Certified optimum lower endpoint | 5.2315413 | 27.674802 |
| Certified optimum feasible endpoint | 5.2315415 | 27.6748 |
| IPF of Y + ε | 5.737736 | 20.676744 |

Maximum slide certificate width 4.986e-07. Maximum held-out scaling residual 1.93e-11. Maximum log cross-ratio residual 2.887e-15. Maximum outer-fit Fisher proximal residual 0.0001488, with a stopping target of 1.5e-4.

## STNet arm metrics

| Arm | Native deviance | 1–500 UMI | >3440 UMI | CPM within r | CPM total MSE | CPM mean-bias MSE | CPM within MSE | Log raw within r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PositiveBaseline_mu0 | 7.2333592 | 8.2717787 | 8.2253668 | 0.043011005 | 1.444214 | 0.71532283 | 0.72889117 | 0.18138065 |
| StandardPoisson_Realloc (mean) | 7.2373604 | 8.2726983 | 8.2370863 | 0.049278428 | 1.4436164 | 0.71490316 | 0.72871323 | 0.18010522 |
| FixedEffectPoisson_Realloc (mean) | 7.2200234 | 8.2665593 | 8.2041875 | 0.07243921 | 1.4377451 | 0.71333521 | 0.72440985 | 0.18913461 |
| ParadigmI_Cond2x2_NuclearNorm (mean) | 7.229592 | 8.2710998 | 8.2185051 | 0.05031217 | 1.4426657 | 0.71488959 | 0.72777608 | 0.1836409 |
| StandardPoisson_Realloc (mean + V_i) | 7.2426307 | 8.2720674 | 8.2401965 | 0.052865263 | 1.4417 | 0.7133869 | 0.72831313 | 0.17261103 |
| FixedEffectPoisson_Realloc (mean + V_i) | 7.2131268 | 8.2643118 | 8.1946518 | 0.091897583 | 1.4315908 | 0.71061413 | 0.7209767 | 0.19222177 |
| ParadigmI_Cond2x2_NuclearNorm (mean + V_i) | 7.2229883 | 8.2687608 | 8.2081116 | 0.064909421 | 1.4390708 | 0.7137493 | 0.72532154 | 0.18721379 |
| Matched_DynamicMIL_Realloc (mean) | 7.2365184 | 8.2625923 | 8.2225464 | 0.090925836 | 1.4266561 | 0.70339915 | 0.7232569 | 0.17492763 |
| Matched_DynamicMIL_Realloc (mean + V_i) | 7.2433252 | 8.2629851 | 8.2293032 | 0.093088886 | 1.4255671 | 0.70180409 | 0.72376302 | 0.17342706 |

## Paired patient comparisons

| Contrast | Native deviance reduction | 95% CI lower | 95% CI upper | Reduction % | Wins |
| --- | --- | --- | --- | --- | --- |
| PositiveBaseline_mu0 | 0.010370905 | 0.006220106 | 0.015061445 | 0.14337606 | 20/23 |
| StandardPoisson_Realloc (mean) | 0.014372167 | 0.0087982796 | 0.020246846 | 0.198583 | 20/23 |
| FixedEffectPoisson_Realloc (mean) | -0.0029648684 | -0.0050672381 | -0.0010592214 | -0.041064527 | 6/23 |
| ParadigmI_Cond2x2_NuclearNorm (mean) | 0.0066037062 | 0.0038446292 | 0.0095816569 | 0.091342724 | 20/23 |
| StandardPoisson_Realloc (mean + V_i) | 0.01964247 | 0.013423717 | 0.026913252 | 0.27120629 | 21/23 |
| FixedEffectPoisson_Realloc (mean + V_i) | -0.0098614734 | -0.015963911 | -0.0043659116 | -0.13671565 | 5/23 |
| Matched_DynamicMIL_Realloc (mean) | 0.013530115 | -0.00098504852 | 0.028623989 | 0.18696996 | 15/23 |
| Matched_DynamicMIL_Realloc (mean + V_i) | 0.020336918 | 0.0046025352 | 0.034591351 | 0.28076771 | 17/23 |

### Covariance-only feature increment

| Contrast | Native deviance reduction | 95% CI lower | 95% CI upper | Reduction % | Wins |
| --- | --- | --- | --- | --- | --- |
| StandardPoisson_Realloc | -0.0052703026 | -0.010658606 | -0.00018797189 | -0.072820784 | 8/23 |
| FixedEffectPoisson_Realloc | 0.006896605 | 0.0020665903 | 0.012241307 | 0.095520535 | 16/23 |
| ParadigmI_Cond2x2_NuclearNorm | 0.0066037062 | 0.0038446292 | 0.0095816569 | 0.091342724 | 20/23 |
| Matched_DynamicMIL_Realloc | -0.006806803 | -0.015803427 | 0.0020317667 | -0.09406185 | 8/23 |

### Per-gene deviance gains

| Contrast | Genes | Positive | P10 | Median | P90 |
| --- | --- | --- | --- | --- | --- |
| candidate_vs_strongest | 271 | 59 | -0.033079029 | -0.010527843 | 0.015165305 |
| StandardPoisson_Realloc_covariance | 271 | 108 | -0.015275311 | -0.0023541295 | 0.018261594 |
| FixedEffectPoisson_Realloc_covariance | 271 | 192 | -0.015572776 | 0.0054837979 | 0.029478372 |
| ParadigmI_Cond2x2_NuclearNorm_covariance | 271 | 187 | -0.0072701896 | 0.0034126401 | 0.025768687 |
| Matched_DynamicMIL_Realloc_covariance | 271 | 100 | -0.028908572 | -0.0030537826 | 0.021236379 |

## Real image covariance

First outer PCA basis minimum trace 93.718353. Minimum covariance eigenvalue 0.130968. Minimum frozen CLS cosine 0.999916. The matrix is the weighted Gram of centered patch tokens and is positive semidefinite. Its trace is the mean squared patch-token distance to the spot mean.
First outer PCA basis median across STNet slides of within-slide RGB variation–trace Spearman ρ is 0.5034. High RGB variance decile exceeds low decile median trace in 63/67 slides. The RGB measure is an image-level heterogeneity witness.

## Strong non-count references

| Scale | Arm | Total MSE | Mean-bias MSE | Within MSE | Within r |
| --- | --- | --- | --- | --- | --- |
| log1p_cpm | CGL | 1.1273639 | 0.41082865 | 0.71653525 | 0.12790333 |
| log1p_cpm | StrongDecoupledRidge | 1.145101 | 0.43356791 | 0.71153306 | 0.14299365 |
| log1p_raw | CGL | 0.68823763 | 0.30865327 | 0.37958436 | 0.19047533 |
| log1p_raw | StrongDecoupledRidge | 0.69709969 | 0.32301232 | 0.37408738 | 0.20997918 |
| raw | CGL | 145.66117 | 100.80815 | 44.853017 | 0.16276258 |
| raw | StrongDecoupledRidge | 144.57796 | 100.85733 | 43.720631 | 0.17773926 |

## Frozen HER2ST A1–D1 directional check

Matched_DynamicMIL_Realloc (mean + V_i) had the lowest external macro deviance (12.141250). The conditional arm won 0/4 against the strongest STNet comparator.

| Arm | 4-donor macro deviance |
| --- | --- |
| PositiveBaseline_mu0 | 12.396442 |
| StandardPoisson_Realloc (mean) | 12.46652 |
| FixedEffectPoisson_Realloc (mean) | 12.285875 |
| ParadigmI_Cond2x2_NuclearNorm (mean) | 12.362575 |
| StandardPoisson_Realloc (mean + V_i) | 12.440195 |
| FixedEffectPoisson_Realloc (mean + V_i) | 12.201196 |
| ParadigmI_Cond2x2_NuclearNorm (mean + V_i) | 12.302665 |
| Matched_DynamicMIL_Realloc (mean) | 12.159571 |
| Matched_DynamicMIL_Realloc (mean + V_i) | 12.14125 |

| Contrast | Native deviance reduction | 95% CI lower | 95% CI upper | Reduction % | Wins |
| --- | --- | --- | --- | --- | --- |
| PositiveBaseline_mu0 | 0.093776778 | 0.048026617 | 0.13952694 | 0.75648142 | 4/4 |
| StandardPoisson_Realloc (mean) | 0.16385545 | 0.071344936 | 0.23971113 | 1.3143639 | 4/4 |
| FixedEffectPoisson_Realloc (mean) | -0.016790107 | -0.038890361 | 0.0031469993 | -0.13666188 | 2/4 |
| ParadigmI_Cond2x2_NuclearNorm (mean) | 0.059910537 | 0.030914667 | 0.088642396 | 0.4846121 | 4/4 |
| StandardPoisson_Realloc (mean + V_i) | 0.13752971 | 0.055902639 | 0.22063191 | 1.105527 | 4/4 |
| FixedEffectPoisson_Realloc (mean + V_i) | -0.10146863 | -0.15330272 | -0.038722845 | -0.83162857 | 0/4 |
| Matched_DynamicMIL_Realloc (mean) | -0.14309358 | -0.2014558 | -0.06193168 | -1.1767979 | 0/4 |
| Matched_DynamicMIL_Realloc (mean + V_i) | -0.16141467 | -0.28506024 | -0.057667938 | -1.3294732 | 0/4 |

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Patients and panels | Stage 2A STNet five donor folds at seed 42. Three inner donor folds at 42 + outer fold. Rank eligible genes by pooled native spot mean inside each training split. Score observed genes only, preserving every predicted marginal and spot. HER2ST A1–D1 is assessed by the five individually frozen STNet outer refits, averaging fold-specific scores per donor. |
| Native targets | No count smoothing, library offsets or transformations enter training labels. CPM diagnostics use the repository's 10,000-count convention. Truth uses observed native libraries after prediction. Prediction uses the H&E panel row total times a training patient-weighted native-to-panel mass ratio. |
| Kaiko token support | The frozen ViT-B/16 checkpoint uses 224×224 inputs and outputs 196 final-layer spatial tokens. Match each cohort's frozen crop convention and RGB 0.5/0.5 preprocessing. Use all patches with equal square-area weights. Cache per-crop FP16 activations without cohort-level fitted statistics. |
| Feature preprocessing | For each fit, learn orthonormal 16D PCA from four patch tokens per training crop sampled with replacement using independent slide seeds derived from 42 and the section ID. Covariance uses all 196 projected tokens. Use svec with √2 on off-diagonal elements and training spot mean and SD scaling. Covariance ablation differs by the 136 covariance features. |
| Positive baseline | Train-only 32D Kaiko CLS PCA. Log slide gene mean with 0.05 pseudocount, patient-weighted Ridge penalty 4, and multiplicative train-only mean calibration smoothed by 0.002. Within-slide exact column-profile Poisson with centered local, 6-NN and 18-NN means, L2 0.035. Normalize each predicted gene profile to mean one on query H&E. |
| Oracle | Reverse-KL minimization at fixed H&E marginals with a primal-dual interval ≤5e-7 count deviance per cell. Separately score the requested IPF of Y + 1e-6. One absent STNet gene contributes only its fixed column mass to the solver and that constant is removed before scoring. |
| Reallocation | Positive float64 IPF relative marginal tolerance 2e-11. No clipping. Exact row and column effects for the fixed-effect training objective are profiled to 4e-6 relative row residual. Absorb all-zero observed rows/columns at the boundary. Equal train patient mass for all count arms. |
| Composite likelihood | Use every undirected 6-NN union edge and one seeded randomized spanning gene path of 249 pairs on each edge. Outer path seed 42 + 100 × outer fold. Inner path adds the one-based inner fold. Fixed-margin cells have zero score and remain in the denominator. Sum the full Fisher support using centered adjacent PMF ratios. |
| Tuning and optimization | Select each arm independently by pooled inner patient-macro native deviance and deterministic grid-order tie break. Grid {'StandardPoisson_Realloc': (0.015, 0.15), 'FixedEffectPoisson_Realloc': (0.015, 0.15), 'ParadigmI_Cond2x2_NuclearNorm': ((0.003, 0.006), (0.015, 0.04)), 'Matched_DynamicMIL_Realloc': (0.001, 0.01)}. Nuclear norm plus L2 by accelerated proximal gradient with backtracking. Poisson arms use full-map L-BFGS. Dynamic MIL uses a 48-unit residual network with a learned 6-neighbor attention head and the fixed-effect Poisson objective. |
| External gene alignment | Strict one-to-one HGNC-approved symbol matching from STNet Ensembl identifiers to exact HER2ST columns. Fit on STNet alone and transform every external H&E spot and all 250 genes before applying observed scoring masks. No HER2ST recalibration. |
| References | StrongDecoupledRidge is the audited Stage 2A OOF reference. Refit the CGL-Linear shared affine objective using frozen CLS and equal patient/slide weights. Select within-loss multipliers {2, 8} and L2 {0.1, 1, 10} per scale by nested patient-macro MSE. References retain their own output scales. |
| Inference and gates | Pool spot-gene deviance within donor, average donors equally, and use 10,000 paired donor bootstrap resamples at seed 1729. Use empirical strongest matched non-Paradigm arm as comparator. Advance requires ≥5% reduction, ≥15/23 wins and a positive 95% interval lower limit. The external check is directional. |

[Component-guided loss](https://arxiv.org/abs/2609.32857) · [HGNC complete set documentation](https://www.genenames.org/download/archive/)
