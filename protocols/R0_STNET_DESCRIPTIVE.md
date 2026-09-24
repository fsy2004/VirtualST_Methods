# R0: patient-held-out regional-query defect study

2026-09-24. Prospective development protocol. Basis: mandate, PLAN v2.5, D038-D040, B12 results/source audit. B12's metric campaign remains closed; R0 is not confirmation.

## Population, inputs and execution boundary

Use registered ST-Net Mendeley v5: up to 68 sections in 23 **author-reported patient groups**. Include all structurally eligible sections. Keep sections/spots within patient; HEST/HER2ST do not augment the count. Record unresolved block identity and encoder-pretraining overlap.

The R0 domain is the **exact coordinate-ID/count-ID intersection**, followed by structural image exclusions. Freeze hashes; preserve coordinate-only `excluded_coordinate_ids` and count-only `excluded_count_ids`, original set sizes, intersection size, and both missing-ID fractions per section/patient/cohort. Never require complete coordinate/count overlap, nearest-match, or impute. One-sided missingness alone does not invalidate a section/patient. It may reflect processed capture missingness; conclusions remain conditional on this metadata-defined paired support, not image-only whole-slide deployment.

Follow pinned HEST STReader semantics: X=image column, Y=row. For 224-pixel RGB crops use Python ties-to-even rounding, raw orientation, and exclude border-crossing spots before regions. Preserve original centers and separate exclusion reasons. No expression values or prediction outcomes select support; ID intersection does not validate RNA-image alignment.

Before RNA fitting, review every section's coordinate overlay plus five crops nearest the coordinate centroid/quadrant centers. Save reviewer/date, pass/questionable/gross-mismatch and reasons. Quarantine questionable or displaced/flipped/scaled overlays; exclude corrupt/unresolved inputs and insufficient support. RNA-blind review establishes coarse plausibility, **not original registration accuracy**. Scanner calibration is unavailable; scale remains estimated. Outcomes concern processed ST correspondence.

Use one lawful frozen pathology ViT, pinned transform, weight/license hashes and checked dimension. D040's Kaiko route requires its pilot checks. No fine-tuning, encoder search or test-RNA adaptation. Register acquisition/extraction separately.

## Patient roles and target panel

Freeze seed 20260924 and balanced five-fold patient assignments. Per outer fold, reserve three training patients for penalty selection and four others for residual fitting; remaining patients form mean-fit. Use the frozen patient ordering for roles. With 23 groups, final mean refit uses 14/15 patients and evaluation four/five. If attrition prevents these roles, revise before outcomes, without borrowing evaluation patients.

Before values are analyzed, intersect exact unique gene-ID headers across eligible sections to freeze the common target universe; report header differences. This availability check may inspect held-out headers, never their expression. Define y_g=log(1+10,000 count_g/library_total), with library_total over **all assayed IDs in that section**, not the intersection/panel. Zero-total labels are unavailable; retain image predictions. Test totals are never predictors.

Select eight common-universe genes using **mean-fit RNA only**. Ensembl headers make MT-/RPL/RPS prefixes inoperative: remove that exclusion before outcomes; all assayed IDs are eligible, without annotation lookup. Require detection fraction >=10% in at least half the mean-fit patients, using equal-section detection fractions within patient. Rank by within-section variance, averaging sections then patients equally; round scores to 12 decimal places, then tie by exact ID, retaining raw scores. Freeze IDs/scaling before tuning. Fewer than eight eligible genes fails the contract. Panels may differ between folds; no biological-program or identical-gene pooled claim follows.

For fitting, scaling and tuning, each valid spot has weight 1/(P*S_p*N_ps): equal patients, sections within patient, then spots within section. Normalize over valid labels and record denominators. Use population variances (ddof=0); gene/feature scaling uses these weighted mean-fit moments. Hash roles, common universe, selection/scaling rules, penalties and query/cost settings before RNA fitting.

## H&E deployment rule and simple strong readout

Partition the coordinate-supported tissue bounding rectangle at its x/y midpoints into four fixed spatial rectangles. Membership uses coordinates and image/tissue eligibility only. Require at least eight retained spots in each rectangle; otherwise record the section as unsupported. The lower-x/lower-y rectangle is reference R0. These are spatial regions, not inferred tumor or immune states.

Predict the eight targets with patient-weighted ridge on local embeddings concatenated with section-mean embedding. Fit feature/target standardization on mean-fit only; inverse-transform predictions before query construction. With unpenalized intercept b, minimize `sum_i w_i||z_i-b-x_i B||² + lambda||B||_F²` for standardized targets z, lambda in {0.1,1,10}. Select lambda by weighted standardized tuning MSE, ties favoring larger lambda. Refit on mean-fit+tuning with frozen panel/scaling. Evaluation outcomes choose nothing.

Controls are a mean-refit patient-balanced gene-mean predictor and local-embedding-only ridge using the same three penalties and roles. A fixed smoother (average predictions over each spot and its four nearest image-coordinate neighbors) is reported without tuning. If these explain the defect, do not attribute it to a new error model. Frozen-feature ridge is an economical readout, not a claim to defeat every published predictor.

## Query, report and cost contract

Within each gene, contrast each target rectangle's mean normalized expression with R0. Scale by the frozen mean-fit spot standard deviation; a zero scale excludes that gene prospectively and fails the eight-gene contract. Let delta be the observed standardized contrast and delta_hat its prediction. Claim direction d=sign(delta_hat) only when |delta_hat|>tau=0.5. Its margin is |delta_hat|-tau; failure means d*delta<=tau. No observed expression defines regions, direction or claim eligibility.

Per gene, reports are the seven nonempty contrast subsets, removing subsets of unissued claims only; the section family has at most 56 reports. Unit weights and eta=1/3 remain fixed. Record missed true contrasts. This limited assay is not the final whole-slide scope.

Predicted regional means always use all structurally retained spots. Any unavailable label makes that region's observed mean unavailable; contrast truth requires both complete regions. Unknown report correctness never changes deployment F/J/cost, nor counts as correct, wrong or abstention. Report labeled and unknown denominators separately.

Cost is union capture-support area of reference/targets, counting repeated genes once, at 50%/100% of retained section support. Save unique spots, pixel area and estimated physical area. This is a replay area proxy, not actual assay savings; arms share supports.

## Error dependence, utility and geometry attribution

On complete residual-role sections obtain four regional errors e=(observed-predicted)/frozen_gene_SD. Define b=mean_patient(mean_section(e)), H=mean_patient(mean_section(ee')), V=H-bb'. A residual patient with no complete section makes that fold's geometry unavailable. Add diagonal floor `10^-6*max(trace(H)/4,1)` to three shapes:

1. Diagonal **query** second moments: an intentionally independence-based control.
2. Diagonal **regional** second moments propagated through the fixed contrast matrix A.
3. Regional second moment shrunk 50% toward its diagonal, propagated through A.

For 2/3, A has rows e_j-e_0: diagonal regional errors already generate shared-reference dependence. Beating 1 is insufficient. Patient T=max over sections/reports, labeled unknown unless the family has complete truth.

Bias-only sensitivity adds gene_SD*b to predicted regional means, recomputes directions/margins, and applies all shape rules to H_b=mean[(e-b)(e-b)']=H-bb' using the same residual role. Smoothing-only similarly refits residual moments. No penalty/threshold retuning or combined sensitivity.

Report each patient's contrast MAE, threshold-error fraction, missed contrasts and shared-reference error clusters, with equal section/gene contributions. Compare reference residuals/cross-query products with fitted shapes. Show patient values, paired differences, median/IQR and folds; nested observations are not replicates.

For descriptive q in {0,1,4,9}, enumerate 16 support masks, selecting at most one passing report/gene. Maximize total claims under **joint union-cost**, with lexicographic ties. Report correct utility, errors, report error proportions and cost: **not calibrated releases** or matched risk. Outcome-matched frontiers are retrospective.

An inversion compares same-section/same-gene reports with equal claim count: one eta-bad, one all-correct, with J_bad>J_good. Both must fit their minimal common support mask (union of their required supports) under the cap; charge that identical mask to both. Preserve feasible-pair counts; no pairs means unavailable evidence, not zero inversions.

There is no independent final-calibration role. Keep alpha=.05: fewer than 19 independent calibration patients implies q=infinity under the stated split rule. Pooled outer-fold scores do not repair this because their fitted pipelines differ. No 95% split guarantee or claim that CRC failed follows from R0.

## Decision and finite budget

Primary mechanistic gate uses the 100% cap; 50% is availability-aware sensitivity. Require lower patient-mean query MAE than the mean control, and at least six patients across three outer folds with inversions under **both** shapes 2/3. Each qualifying patient must retain an inversion in raw, bias-only and smoothing-only variants; pairs may differ, but within each variant the same pair must invert under both shapes. Missing comparisons cannot qualify.

H&E distance is Euclidean distance between regional mean local embeddings after mean-fit per-feature scaling. Freeze the lower weighted median over mean-fit contrasts, weights 1/(P*S_p*3), without gene replication; high means strictly above it. Require positive fold-mean within-patient high-minus-low threshold-error fraction in three folds, using only patients with both evaluable groups; retain all effects/availability. These are descriptive entry criteria, not significance or causality.

That observation could motivate **H&E-conditioned regional error geometry**, against ordinary conditional variance modeling plus direct CRC. If only mean fit, registration, shared-reference algebra, or small calibration size explains failure, correct that component and retain the simpler baseline. No new surrogate campaign follows automatically.

Budget: five folds, three penalties/arm, one seed/encoder, <=40 ridge fits, 30 local CPU minutes, 1 GiB outputs. Stop resource overruns with receipts; extraction is separately budgeted. Save predictions, roles, panels, shapes, decisions, exclusions and timings. This is adaptive development requiring fresh confirmation later; no server or new approval gate without a concrete resource dependency.
