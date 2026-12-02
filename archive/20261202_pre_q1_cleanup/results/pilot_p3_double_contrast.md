# Paradigm III minimal discriminative pilot

**No-Go on the local spatial screening gate**

The pilot asks whether an exact abundance-orthogonal contrast can recover within-lineage state from held-donor PBMC mixtures, and whether that contrast improves a held-patient spatial G2/M proxy.

Both objectives minimize `vᵀΣv`. For `M = [A, U, b]` and `Σ = LLᵀ`, the solver obtains the minimum-norm `z` satisfying `(L⁻¹M)ᵀz = r` and takes `v = L⁻ᵀz`. The right-hand sides are `[0, 0, 1]` for c and `[eₜ, 0, 0]` for d. The deployed ratio divides `Σᵢ wᵢ(cᵀxᵢ)` by `Σᵢ wᵢ(dᵀxᵢ)` after both sums.

## Assumptions & Choices

| Choice | Protocol |
|---|---|
| Execution | NumPy/SciPy on CPU with 32 configured threads, fixed seed 42, frozen local Kaiko and native count caches. No downloads or intermediate files. |
| Exact solver | Whiten with the chosen covariance and solve the equality constraints by SVD at relative rank tolerance 1e-11. No penalty or slack relaxes either constraint system. |
| GSE96583 units | Batch 2 Cell Ranger UMI counts, declared barcode crosswalk, eight donors, eight annotated singlet lineages and both conditions. CD14+ monocytes are the target; remove doublets, ambiguous assignments and unlabelled singlets. |
| GSE96583 panels | Intersect native Ensembl IDs with the STNet all-section intersection, subtract the fixed validation genes and controls, and use all remaining genes or the top 250 by mean raw UMI across cells of the seven training donors. Use each panel's library to express RNA shares. Equal-donor ctrl profiles form A and the paired shifts of the seven other lineages form U. |
| GSE96583 covariance | Diagonal donor-by-lineage/condition proportion variance, averaged across strata, plus mean count-shot variance at 2,500 panel molecules and a fixed 1e-12 floor. Report exact minimum variance for this covariance. |
| GSE96583 mixture | Within each held donor, 32 factorial blocks with four conditions and eight equal-weight spots per region. Each spot bootstraps 16 cells per target condition and four per other lineage-condition, then pools their real counts into profiles. Target design-panel share is uniform in 0.08–0.18 or 0.55–0.80, crossed with target stim share 0.15 or 0.85. Background shares are Dirichlet(0.7) with independently varied stimulation (0.05–0.95). Multipliers yield weighted pseudobulk UMI profiles. Regional ratio uses the sums of the two contrasts and gates d at 0.025 after averaging. Both controls are affine-calibrated on condition fractions from training-donor reference mixtures. |
| GSE96583 native integer check | In a second held-donor benchmark, sum native counts of exactly 64 sampled cells per spot. Choose six or 40 target cells, with 15% or 85% stimulated after integer rounding. Draw remaining lineage-condition shares from Dirichlet(0.7). Use the same eight-spot aggregation and record the resulting RNA shares and UMI depths. The exact matched-pair claims apply to the weighted factorial only. |
| GSE96583 independent state | Target-only IFN sentinels divided by the sum of sentinel and independent constitutive control counts and calibrated with the seven training donors' target ctrl/stim endpoints. No clipping. Assigned stim share is a secondary reference. Contrasts and control fits exclude every validation gene. Coefficient cosine uses the union coordinate space and zero for unselected genes. |
| STNet split and G2/M | Five outer patient folds, three inner patient folds, seed 42 and inner seed 42 + outer fold. Use human MSigDB M5901, exact unique local Ensembl–symbol mapping, and alternating SHA-256 order for the disjoint G2/M split, with RPA2/RPS6KA5 reserved to design because they are absent from at least one external section. Marker and technical control panels are prespecified and disjoint from validation. |
| STNet molecular reference | Within training patients, marker rate scales are the mean of patient 90th percentiles. A uses low-cycle archetypes from each lineage proxy ≥0.65 with ≥5 lineage-marker and ≥2 design-control UMIs, using patients with ≥6 such spots. The initial 4-control-UMI and 8-spot rule supported as few as three stromal and two immune patients in a training partition. The change retained the purity cutoff and was based on training anchor availability before opening H&E or validation outcomes. Per-patient bottom/top quartiles of log1p(design G2/M / design controls), rounded up, define low/high anchors. U contains stromal and immune high-low directions and a basal-versus-luminal proxy difference in low-cycle epithelial spots with measured subtype markers. A, b and U comprise design G2/M counts divided by total G2/M design, marker and design-control UMI counts. Covariance is the patient-balanced composition residual covariance with 20% diagonal shrinkage and 2e-9 final diagonal floor. Reference SNR is mean epithelial proxy share divided by contrast SD for a unit state shift or for its abundance readout. |
| STNet H&E | The frozen 768-dimensional Kaiko vectors are projected to 64 dimensions with a fixed seed-42 Gaussian projection, separately unit-normalized for center and mean of six same-slide neighbors, and combined with equal squared-distance weight. Exact RBF sums use equal total prior mass per reference patient. Inner tuning uses four bandwidths and three denominator floors on independent patients and design-side targets. For each bandwidth, the inner OOF fifth percentile of kernel mass is the support cutoff. Prefer ≥80% inner patient-macro coverage, then least design-proxy RMSE. Below 80%, maximize observed coverage before minimizing RMSE. |
| STNet heads | Composition only predicts three marker-based fractions with the same kernel and outputs state zero. Direct fits a patient-balanced Ridge head on raw design G2/M and tunes its penalty by raw-program RMSE. Matched uses the identical RBF weights on the same raw program. Both raw heads use the same fixed affine conversion from the training epithelial endpoints. The ratio head aggregates c and d before dividing. Coverage and scoring masks are shared. |
| STNet/HER2ST scoring | After predictions were sealed, a separate validation-only normalizer and the STNet training-side anchor strata define held-out G2/M proxy units. Use held-out G2/M proportion minus the marker-composition-weighted validation archetype baseline, divided by the epithelial proxy (floor 0.10) and the independent training epithelial high-low shift. The outcome is unavailable for zero validation-library or marker-empty regions. Same-slide disjoint pairs require epithelial proxy ≥0.20, total lineage L1 gap ≤0.12, epithelial gap ≤0.05 and measured basal/luminal proxy gap ≤0.20. Direction gives half credit for tied predictions and excludes tied truth. Average metrics over patients; paired intervals bootstrap patients (10,000 seed-42 draws). |
| HER2ST transfer | Apply the five frozen outer STNet models to A1–D1. Average supporting folds, requiring at least three. Use STNet validation calibrations and no external refit. Confirm specimen codes and native H&E identities against STNet. |
| Decision gates | For PBMC molecular feasibility, require coverage ≥80%, ≥10% lower matched-abundance macro RMSE than the best unorthogonalized control, and matched-state RMSE no worse than the best control. The STNet screening gate requires ≥10% lower patient-macro matched-pair RMSE and improved direction over the strongest matched control on common coverage. Paired cell-level biological validation is a separate requirement. |

## A. GSE96583 held-donor molecular benchmark

Batch 2 contains 29,065 native cells × 35,635 genes. 24,673 annotated singlets remain, with 98.386% matrix zeros and median library 1246 UMI. The 11,790-gene STNet common panel intersects GSE96583 at 11,323 exact Ensembl IDs. Withholding 24 intersecting validation genes leaves 11,299 full-panel design genes. The complete independent panel includes 27 genes. All eight donors supplied both conditions and all eight lineages. [GEO CD14+ Monocytes source](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583).

| Panel | Feasible folds | Max residual | Condition range | c VIF range | d VIF range | c cosine median | d cosine median | Covered regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_common | 8/8 | 3.607e-15 | 14.1594–15.1171 | 4.0806–4.4883 | 5.5671–6.1431 | 0.839130 | 0.876411 | 1022/1024 (99.80%) |
| top250_mean | 8/8 | 2.720e-15 | 32.3024–37.3595 | 5.0875–5.7301 | 7.3695–9.6115 | 0.962933 | 0.945057 | 1011/1024 (98.73%) |

Feasibility is the largest absolute constraint residual. Condition numbers are for the column-standardized, covariance-whitened constraint matrix. VIF compares each objective variance with its own one-constraint solution. Cosine stability uses all 28 held-donor-fit pairs.

| Panel | Head | All RMSE | All Pearson r | Same abundance Δ RMSE | Direction | Same state Δ RMSE |
|---|---|---:|---:|---:|---:|---:|
| full_common | ParadigmIII_DoubleContrast_Ratio | 0.302019 | 0.968340 | 0.250858 | 1.0000 | 0.120893 |
| full_common | NaiveProgram | 0.320173 | 0.713623 | 0.274362 | 1.0000 | 0.356368 |
| full_common | UnorthogonalizedContrast | 0.314925 | 0.764053 | 0.297421 | 1.0000 | 0.348762 |
| top250_mean | ParadigmIII_DoubleContrast_Ratio | 0.347140 | 0.921780 | 0.296786 | 1.0000 | 0.216666 |
| top250_mean | NaiveProgram | 0.307961 | 0.762647 | 0.285291 | 1.0000 | 0.333297 |
| top250_mean | UnorthogonalizedContrast | 0.310481 | 0.753289 | 0.283623 | 1.0000 | 0.343382 |

Regions are recombined from held-donor single cells with observed counts. The two perturbation conditions are biologically observed, and the abundance contrast is imposed by weighting. Matched-state comparisons measure unwanted sensitivity to changing RNA share. The full JSON records every donor, validation-gene error, strongly confounded diagonals, target-share error and residual constraint drift on held-donor reference profiles.

| 64-cell native integer mixtures | Covered regions | Ratio RMSE | Naive RMSE | Unorthogonalized RMSE |
|---|---:|---:|---:|---:|
| full_common | 1021/1024 (99.71%) | 0.308410 | 0.306120 | 0.280816 |
| top250_mean | 1001/1024 (97.75%) | 0.336812 | 0.299536 | 0.268351 |

## B. STNet held-patient spatial proxy and frozen HER2ST direction

STNet contains 23 patients, 67 slides and 30,187 spots. Native zeros are 89.191% and the median native library is 3440 UMI. 77 design and 75 independent validation genes are present under the fixed crosswalk, with zero overlap. Of the 200 canonical members, 48 were absent from the STNet common panel or unresolved by the exact local symbol crosswalk. [MSigDB M5901](https://gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_G2M_CHECKPOINT.html).

| Outer fold | Train/Test patients | Exact rank | Max residual | Condition | c/d VIF | c/d SNR | h | d floor | Deployed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18/5 | 7/7 | 1.108e-15 | 5.1682 | 1.6935/5.2820 | 0.5515/0.2310 | 0.40 | 0.20 | 5,110/5,300 |
| 2 | 18/5 | 7/7 | 7.111e-16 | 4.3720 | 1.6863/3.5866 | 0.4324/0.2999 | 0.40 | 0.20 | 4,963/5,625 |
| 3 | 18/5 | 7/7 | 8.882e-16 | 4.7254 | 2.1240/3.9144 | 0.3283/0.2649 | 0.80 | 0.05 | 7,144/7,440 |
| 4 | 19/4 | 7/7 | 1.195e-15 | 5.2907 | 1.6920/5.5274 | 0.4490/0.2540 | 0.40 | 0.05 | 6,133/6,389 |
| 5 | 19/4 | 7/7 | 1.262e-15 | 4.4533 | 1.6902/3.9493 | 0.4682/0.3244 | 0.40 | 0.05 | 5,294/5,433 |

Patient median libraries ranged from 1,150 to 8,253 UMI (7.18-fold). The separate training-side validation epithelial high–low shifts ranged from 0.007645 to 0.018220 in held-gene panel fractions. These shifts set the unit of the reported coarse RMSE. Dividing spot-level residuals by the validation shift and an epithelial share can amplify sampling and composition errors.

| Cohort | Head | Covered-spot RMSE | Covered-spot Pearson r | Matched-pair Δ RMSE | Matched direction |
|---|---|---:|---:|---:|---:|
| STNet | CompositionOnly_Head | 35.136196 | — | 28.304308 | 0.500000 |
| STNet | DirectProgram_Head | 35.067918 | 0.028750 | 28.297100 | 0.503223 |
| STNet | UnfactorizedMatched_Head | 35.083463 | 0.037581 | 28.302249 | 0.498090 |
| STNet | ParadigmIII_DoubleContrast_Ratio | 35.089512 | 0.025803 | 28.304325 | 0.497378 |
| HER2ST A1–D1 | CompositionOnly_Head | 40.385769 | — | 22.511834 | 0.500000 |
| HER2ST A1–D1 | DirectProgram_Head | 40.407079 | -0.003603 | 22.519681 | 0.475981 |
| HER2ST A1–D1 | UnfactorizedMatched_Head | 40.366996 | -0.014497 | 22.515936 | 0.538909 |
| HER2ST A1–D1 | ParadigmIII_DoubleContrast_Ratio | 40.364572 | -0.007520 | 22.513617 | 0.533293 |

STNet deployed on 94.89% of 30,187 spots (94.31% patient macro). 28,543 covered spots had a scorable proxy. The matched analysis includes 9,988 pairs in 23/23 patients.

HER2ST A1–D1 deployed on 94.39% of 1,123 spots (94.37% patient macro). 1,047 covered spots had a scorable proxy. The matched analysis includes 244 pairs in 4/4 patients.

The STNet relative pair-RMSE gain versus DirectProgram_Head is -0.0255% (95% patient bootstrap interval -0.0843% to +0.0298%). The ratio improves pair RMSE in 10/23 matched patients.

## Interpretation and go/no-go

- PBMC `full_common` scored **No-Go**, with +8.57% relative matched-abundance RMSE gain. It met the matched-state abundance-sensitivity criterion.
- PBMC `top250_mean` scored **No-Go**, with -4.64% relative matched-abundance RMSE gain. It met the matched-state abundance-sensitivity criterion.
- STNet coarse screening scored **No-Go**.

STNet tests whether frozen H&E predicts a held-gene coarse G2/M signal beyond marker-derived composition and the matched direct heads. Marker-enriched spots still contain mixed lineages. Stromal and immune proliferation, residual epithelial subtype mixture, coarse capture and count noise can change the validation signal. The paired endpoint controls the measured proxy only.

A paired multi-patient H&E–Xenium study can measure lineage and subtype counts and G2/M transcripts within epithelial cells. It would enable blinded within-type pseudobulk truth, same-composition pairing from measured cells, and the prespecified ≥10% held-patient RMSE improvement with improved direction at matched coverage. HER2ST provides an independent coarse directional check only.

The JSON contains the exact fold certificates, input identities, held-donor and held-patient errors, per-validation-gene diagnostics, tuning traces, coverage and hashes of frozen predictions.

The end-to-end run took 223.0 seconds on CPU. The program requested 32 threads. The observed OpenBLAS pools reported 24 threads. SciPy Matrix Market used its automatic CPU-count setting.
