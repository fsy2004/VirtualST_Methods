# Localization discriminator after the A0 construction

Date: 2026-11-18. Status: OPEN_CONSTRUCTION; proposed learning and evaluation, not executed. Scope: the finite directional saturable allocation in `molecular_architectures_20261118.md` A0. No data download, fitting, server work or Git operation. This appendix adds a separable localization target and a falsifiable comparison; it does not replace the live PLAN.

## 1. Changed learning operation: expression and conditional location

For one complete, nonoverlapping H-defined source territory c, retain A0's conserved program field X_cpx and gene mixture W_pg. Define

    m_cg = sum_p B_cp W_pg
    lambda_cxg = sum_p X_cpx W_pg
    p_cxg = lambda_cxg / m_cg
    sum_x p_cxg = 1.

Here m is effective detectable abundance for a gene within the territory; p is that gene's spatial probability distribution. They are different quantities. A high-expression gene need not have a high distal fraction. For a fixed H-defined distal region D, the identifiable prediction is F_cg(D)=sum_{x in D} p_cxg. A0's f_cp is a requested program localization fraction: saturation, returned source mass, gene mixing and kernel support mean it is not F_cg(D).

Aggregate the native molecule coordinates into disjoint physical bins within the territory; preserve zeros. Let N_cg=sum_x y_cxg. Train a total-count loss and conditional location loss:

    L_total = sum_cg [m_cg - N_cg log m_cg]
    L_loc   = -sum_cgx y_cxg log p_cxg.

With unit detection and a complete partition these sum, up to target-only constants, to the independent-Poisson count loss. Conditioning on N removes the direct total-amplitude reward from L_loc. It does not make independent Poisson noise biologically true; under overdispersion use this as a conditional cross-entropy objective and evaluate at donor level, or fit a prespecified count/conditional distribution. For incomplete capture, normalize over the measured support and use its integrated mean for the total term; never treat missing outside support as zero.

Proposed finite fitting rule: initialize the existing image budget head on territory totals; then alternate one budget update on L_total with one geometry/fraction/capacity update on L_loc, holding the budget output fixed in the latter update. Update W on the joint objective. Tune the total/localization weighting only within training donors; finish joint fine-tuning and save both heads and all geometry/calibration settings. This prevents early expression error from being absorbed immediately by displacement and gives localization a dedicated gradient. Because p still depends on predicted B through saturation, this is optimization separation, not mathematical identification of independent mechanisms. Give the same total/localization objective, alternation opportunity and H context to the direct competitor.

At evaluation compute patient-level mean per-gene conditional cross-entropy (each gene's numerator divided by its observed N when N>0), plus native count MSE and total-count error. Fix gene inclusion from fitting donors. Zero-total territories contribute to count errors and have no localization information; report their prevalence. Evaluation N is used only in scoring, never supplied to the deployed predictor. A model that wins count MSE but not conditional location has not established the proposed localization benefit.

## 2. Exact separability and native-scale sensitivity

Let a transfer perturbation move effective gene mass a_g from a normalized birth field S to destination field K. For capture operator Q,

    delta lambda_g = a_g (K-S)
    delta mu_g = a_g Q(K-S).

Thus the transfer is invisible whenever QK=QS. In particular, a coarse spot that contains the entire birth and destination has exactly zero sensitivity to this conservative redistribution, regardless of molecule depth. Fine bins may detect it, but a 2-micrometer label alone guarantees nothing: registration blur, source overlap, sparsity and the actual displacement determine Q(K-S). For baseline means mu_0, the local Poisson information diagnostic is

    I_g = sum_j [Q(K-S)]_j^2 / mu_0,jg.

This is a design diagnostic under a noise model, not measured evidence. Compute it on fitting geometry or H-only test geometry without selecting test genes/results. Coarsening is a deterministic loss of information about this perturbation; aggregation can improve a noisy empirical correlation while erasing the localization contrast.

For source/transport aliasing, form the Jacobian J_T of candidate native means with respect to localization parameters and J_N for source budgets, source profiles and allowed background. Whiten rows by the assumed count variance and project J_T onto the orthogonal complement of col(J_N). A zero residual gives a local observational equivalence: the source/background can reproduce the same change. Nonzero residual singular values identify locally distinguishable combinations, not globally unique transport parameters. Compute both fine-bin and coarse-bin residuals. Restrict shared source profiles/background and constrain H geometry before fitting; otherwise a fully flexible birth field can simply set S'=lambda/m and reproduce every localization output with no transport.

The useful claim is a better H-to-destination distribution under a constructive constraint. Static endpoints do not identify transport velocity, motor action or biochemical capacity.

## 3. Topology versus direct morphology: the actual discriminator

Use three matched-information models on the same native labels and held patients:

1. **A0:** shared budgets, directed destination kernels, shared saturating capacity and source return.
2. **Direct conditional field:** identical image backbone/context and source territory, budget head and program count; a flexible H-conditioned spatial decoder predicts normalized program destination fields. It has the same total/conditional losses and comparable optimization opportunity. It can use lumen distance, nuclear distance, polarity and territory masks. This tests whether routing restrictions generalize beyond ordinary morphology readout.
3. **Generic nonlinear routing:** the current strong comparator with the same kernels/budgets and a learned occupancy gate. This tests the specific saturating rule, rather than only whether distant context helps.

Operation controls remove direction or capacity separately. A topology control permutes source-to-destination connectivity among training territories matched on tissue type, distance, area and local morphology while retaining the same inputs/parameter budget. It tests use of the proposed relation, but is not biological ground truth. A test-time arrow reversal merely measures model dependence; without an observed outcome under that reversal it cannot validate transport.

Prospectively define two H-only evaluation strata: clear oriented epithelial units and ambiguous orientation. Within the clear units, compare distal-versus-birth conditional fractions for genes selected on fitting donors and matched local morphology/area. The candidate should improve patient-level conditional loss particularly where birth and destination occupy different native bins and where a reproducible H polarity cue is present. If a compartment/distance-aware direct decoder matches it, retain the useful predictor but attribute no special transport advantage. If gains occur only in totals, broad cell-type contrasts or coarse maps, the localization hypothesis has failed its intended discriminator.

Do not infer true cell ownership from nearest dark pixels. Initial evaluation may use H-defined epithelial territories and molecule positions without adopting RNA-derived cell assignments as predictor inputs. Where several cells share a territory, call the target territory localization, not intracellular localization. Establishing the latter requires usable H-only cell boundaries and an independently assessed assignment error.

## 4. Capacity, conservation and overlap

A0 U_cpx and C_x must have compatible units: expected detectable panel counts per physical atom. A capacity density rho_x has counts per square micrometer; use C_x=rho_x area_x. Splitting an atom into n equal atoms must split both U and C by n: accepted occupancy then splits by n and conserves the integrated answer. A per-pixel C with unchanged value after image resampling violates this property. Lengths and areas need fixed physical calibration.

With D_x=sum_p U_cpx, total accepted mass at x is C_x D_x/(C_x+D_x), strictly below C_x for finite positive inputs. The derivative with respect to D is C_x^2/(C_x+D_x)^2. This is a saturation scale in detected-panel units, not binding-site occupancy or an absolute intracellular molecule limit. Fixed W and a fixed observed panel are part of its definition. Removing genes changes the meaning of inferred capacity; a cross-panel transfer requires an explicit detection/panel model.

Conservation is exact per source/program because rejected mass returns to S. It applies to the complete latent territory, not an arbitrary observed subset. Physical competing capture requires nonnegative Q with each atom allocated at most once. Overlapping computational windows may each summarize the same field, but their repeated counts are correlated and cannot be summed as new mass or treated as independent replicates. Report score on a disjoint native partition; derive overlapping summaries afterward. A0's disjoint territories share capacity across programs within a territory, not across neighboring cells.

## 5. Closest verified primary methods and feasible public data

**PixNet, original preprint v4, 25 November 2025.** It learns a dense H-to-gene map and aggregates it over queried spots, including 2-micrometer Visium HD evaluation. Its Methods describes pyramidal image features, dense decoding and sparse spot supervision. Therefore dense H-only output, flexible capture integration and small-bin predictions already have a close parent. Our testable difference is conserved source/program allocation with competition plus conditional localization learning. The paper's high-resolution output does not independently identify subcellular transport. [Primary full text](https://arxiv.org/html/2503.01347v4).

**Pixel2Gene, 2026.** Its Methods rescales H&E to 0.5 micrometers per pixel and aggregates registered Xenium coordinates into 16-by-16-pixel, 8-by-8-micrometer superpixels. Multiscale H features feed per-gene expression prediction; the paper includes H-only out-of-sample prediction. This is a concrete direct morphology comparator in the fine spatial domain. A0 must demonstrate a gain beyond that direct H-to-expression operation; choosing a smaller raster is not the contribution. [Primary paper and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13160145/). Full Methods text was returned in the primary-source search result; a subsequent direct page opening encountered a browser challenge.

**Public molecular-coordinate candidate:** 10x *Xenium v1 Human Breast FFPE with Biomarkers & Housekeeping Genes Custom Panel*, published 11 December 2025. The official page explicitly lists **12 samples and 12 donors**, a 280-gene panel, post-Xenium H&E/image-alignment files, and transcript Zarr in the output bundle. It describes normal and breast disease samples across four slides. The sample/donor identifiers still need a manifest audit before any split. [Official dataset](https://www.10xgenomics.com/datasets/xenium-ffpe-human-breast-biomarkers). Official output documentation specifies transcript-level gene identity, x/y/z coordinates in micrometers and quality values; these permit native location labels instead of using only cell totals. [Coordinate schema](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs).

**Registration caution with a verified alternative:** the older *FFPE Human Breast with Pre-designed Panel* page lists **3 samples, 2 donors**, and sections from two tumor tissues, with registered H&E. Its provider explicitly limits confidence in exact subcellular correspondence because microscopy optics differ. Therefore 3 samples are not 3 patients, and registration must be assessed at the tested displacement scale. This two-donor resource is suitable for construction checks, not credible broad held-patient inference. [Official dataset and registration statement](https://www.10xgenomics.com/datasets/ffpe-human-breast-with-pre-designed-panel-1-standard).

## 6. Prospective patient-level decision

For the 12-donor candidate, verify donor identity, gene panel, coordinates, alignment and H-visible oriented structures before selecting the final cohort. Use fixed outer donor folds with inner fitting-donor selection; no patches or serial sections from one donor cross folds. Tune all comparators on the same folds and fit-only gene choices. Keep registration uncertainty margins derived from image landmarks; report results across prespecified plausible alignment perturbations. Molecule coordinates and DAPI may assess registration/labels but never supply query features to the H-only model.

Primary construction discriminator: paired donor-level conditional-location loss, with native MSE and territory-total error retained as co-reported performance endpoints. Report each donor and the paired donor-resampled interval; millions of molecules do not enlarge the independent donor count. A 12-donor result would be a limited patient-held-out signal, not a universal generalization claim. Preserve the project's original improvement target separately; do not reinterpret a localization-only gain as achieving its native-count target. This appendix specifies a real-data design and remains unexecuted.
