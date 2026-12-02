# P4 morphology-stratified count pilot

Status: **partial**.

ValueError: special directives must be the first entry.

## Phase 0 full-depth Poisson sampling and privileged diagnostics

Sister-section, convex and neighbor RNA comparisons are privileged diagnostics (特权诊断，非部署指标).

| Endpoint | Estimate | Patient bootstrap 95% CI |
|---|---:|---:|
| lower | 0.546550 | [0.461463, 0.638856] |
| upper | 0.574752 | [0.485530, 0.671773] |
| within_lower | 0.545242 | [0.460309, 0.637333] |
| within_upper | 0.573377 | [0.484280, 0.670130] |
| slide_lower | 0.001308 | [0.001061, 0.001593] |
| slide_upper | 0.001375 | [0.001117, 0.001671] |
| sibling_mse | 0.049531 | [0.040001, 0.060116] |
| convex_mse | 0.272514 | [0.237400, 0.311079] |
| convex_dual_gap | 0.000000 | [0.000000, 0.000000] |
| neighbor_gene_r | 0.159119 | [0.144769, 0.175011] |
| neighbor_gene_r2 | -0.059147 | [-0.070348, -0.046720] |
| neighbor_program_r | 0.496579 | [0.473145, 0.520636] |
| neighbor_program_r2 | 0.265456 | [0.239446, 0.291896] |

## Assumptions & Choices

| Item | Choice |
|---|---|
| Assay | Native counts, all spots and full library including other. CPM is log1p(10000 × Y / max(L,1)). Unobserved genes are masked; other is re-aggregated only for conditional diagnostics when needed. |
| Splits and units | Outer donor folds seed 42 and inner seed 42 + one-based outer fold; top250_mean re-ranked per training split. Patient-macro metrics and paired percentile bootstrap, 10,000 draws, seed 1729. |
| Morphology | Fold-only 32 CLS PCs, 16 token PCs (four deterministic tokens sampled per training spot for PCA), 32 log-SPD PCs. All 196 frozen tokens contribute sample covariance and mean. CLS neighborhoods use 6/18 nearest nonself spots. Standardization is fit inside each split. |
| Dictionary | K = 8/16, ranks 2/4/8, L2 = .001/.01/.1, weighted k-means seeded 42. Slide ecology is centered and RMS-scaled using patient-balanced training slides. Algebraically absorb the RMS scale and stratum factor K into fitted loadings when predicting. Softmax bandwidth is the median training minimum Euclidean distance. |
| Fixed effect | Within-slide fixed effects project local 0/6/18-neighbor CLS, token mean and log-SPD against the full soft-stratum design. Design blocks are scaled using training data. Group L2 candidates are recorded per fold, including the zero branch. |
| Count model | Stratum is independently drawn per spot. Two symmetric depth states are shared by the slide; pair signs are conditionally independent between disjoint pairs and have symmetric Rademacher marginals, with edge-specific signed correlation. The gene program and all dispersion parameters are training estimates. |
| Regional readouts | Deterministic nonoverlapping local groups are made from nearby P2 pairs (unmatched spots form singleton units before grouping). Region mean scores use aggregated expected counts; probability is assessed as well because coupled and independent expected totals are identical. |
| External transfer | Exactly A1/B1/C1/D1; train on STNet only. Average five frozen predictions before scoring. Point and full-mixture endpoints use common measured genes across the five folds and four patients. Pair mixture NLL averages probabilities before taking the logarithm. |
| External mapping | Frozen P1 HGNC crosswalk receipts are reconciled by stable ID and filtered for reciprocal uniqueness on the union of available fold mappings. A symbol absent from that offline support is treated as unmapped. |
| Program panels | Four fixed curated breast tissue marker sets, intersected with the supported panel. Report independently named program coverage and scores for every available group, including a coverage check for the program gate. |
| Poisson bounds | S4/S3 are sample estimates of expectation inequalities under conditional independent full-depth Poisson sampling. Bootstrap intervals apply to the endpoint estimators separately. |
| Probe C | Use outer-fold panel inventory for a fixed 251-channel score. Mean regressions train separately on each inner training partition and never consume its held patient RNA. Fit independent NB and one shared-spot PLN on the resulting training OOF means. Shared-spot PLN and Poisson have identical multinomial composition given the full library. NB conditioning uses tilted Fourier coefficients with Chernoff and spectral tail bounds of 2e-15 on the tilted probability scale. |
| Optimization and quadrature | 24 CP alternating ridge sweeps, 16 patient-weighted count epochs, Adam learning rate .012 and NumPy seed 42 + outer fold. Count loss is pair NLL per count channel plus equally weighted CPM MSE, stochastically evaluated on six or 48 training spots per batch. Composite Frullani Gauss-Legendre order 10 per segment in fitting, order 16 in scoring, and 32 in convergence audits. |
| Pair receipts | Use P2's canonical cardinal geometry and CSR-order maximum matching. The NumPy implementation reproduces SciPy 1.16.3 traversal and verifies held-out pair counts, single/merged zero rates, and per-gene count means against P2 receipts. |

Elapsed wall time: 81.3 s.

## Dual Go / Pivot

| Gate | Check | Verdict |
|---|---|---|
| **Point Go** | **All required checks** | **Pending** |
| **Probability & Program Go** | **All required checks** | **Pending** |
| **Dual Go / Pivot** | **Decision** | **Undetermined** |
