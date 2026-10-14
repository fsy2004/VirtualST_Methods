# A substantive alternative: gene-conditioned image reading with a mass–shape count field

2026-10-14. Source/math-only proposal after PLAN5.66/D168 and the new instruction to prioritize substantive algorithm construction. Requested gpt-6.1-sol/ultra; runtime identity is not independently attested. No data arrays, fitting, tests, new paper download, installation or server execution in this work. This is an independent alternative retained alongside the count-kernel operator being constructed by root; it is not an added module in that operator, a replacement of preserved results or a claim of efficacy. Exact source observations and search scope are in `literature/substantive_model_20261014/vst_sources.jsonl`.

## 1. Recommended change and the actual defect

Build a **gene-conditioned mass–shape count field**. A gene query reads retained local image tokens and neighboring image tokens directly; it does not have to pass through the previous K=8 RNA-derived loading matrix or the frozen base's low-dimensional coordinates. A separate image-only whole-section head predicts each gene's total expected captured count. The spatial head allocates that predicted mass across the canonical support. Joint fitting uses the original native-count mean score exactly, including missing observations.

The immediate evidence is narrow but consequential. The fixed v0.4 comparison gave primary mean 0.840179 for the tied model versus 0.737185 for the nonlinear MLP, with 4.70 times its fitting time. In v0.6 the best compact residual gave 0.734314 versus the unchanged base's 0.737185, only 0.390% relative improvement; every residual worsened E1 and both squared-error summaries. These are the same adaptive eight-case HER2ST setting, not independent confirmation. See `manifests/count_development_20261014.json`, `manifests/residual_development_20261014.json` and the saved summaries.

Root's parallel new `SourceRegretCountOperator` is a different standalone estimator: its offset is the fitting source-balanced per-gene captured-count mean, followed by learned full-image coefficient matrix B. It does not inherit the old MLP, its checkpoint or its Q. Its proposed changes concern complete image coordinates, direct native-count fitting, learned rank directions, source-regret aggregation and complete gene queries. Finite convexity is an optimization property of that fixed-dictionary problem, not a claimed new algorithm by itself. The mass–shape design below remains a separate candidate and is not silently included in that implementation.

Those outcomes show that the tested solver/residual designs have not earned a useful increment. They do not prove that the RNA-SVD basis or image compression caused the failure. Source inspection nevertheless identifies a concrete restriction: corrections constructed only from `[a, section_mean(a), neighbor_mean(a)]` cannot use image information discarded before `a`, and the old Q fixes which coordinated gene responses are available. The unfit v0.7 component changes residual directions and native-score learning but initially retains the same compressed image inputs. The proposed alternative changes that information path and the complete estimator, rather than adding another small correction to it.

The falsifiable hypothesis is that a gene-specific reader of richer lawful H&E features, trained as a calibrated whole-field count predictor, improves patient-level accuracy or paired-data efficiency enough to justify its extra decoding cost. A cost or transfer advantage is a possible outcome, not an established property.

## 2. Three closest original-method reads

**GenST, formal PMLR316 version.** Its image coefficients select a learned gene dictionary followed by a nonlinear decoder; fitting combines self/cross reconstruction and coefficient/latent alignment on log-normalized expression. Cached original Methods3.2.1–3.2.3, printed pp4–6, and pinned official `modules.py` were reread. This already avoids a fixed *linear* gene decoder, so nonlinear gene decoding alone is not our distinction. Improve the known route by supervising gene-specific image reading with a native-count field objective, without mandatory RNA-code/image-reconstruction teachers. [Original paper](https://proceedings.mlr.press/v316/wood26a.html).

**HyperST, formal CVPR2026 version.** Original Methods3.2–3.4/Eq8–11 and selected official forward/loss code use spot/niche images, RNA alignment during training, and an image-concatenation MLP with MSE on selected log counts. Thus richer context is an existing useful treatment. Our change makes information selection depend on the requested gene and separates global gene mass from spatial allocation under the native score. It does not assume that the existing hierarchical treatment is ineffective. [Original paper](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_HyperST_Hierarchical_Hyperbolic_Learning_for_Spatial_Transcriptomics_Prediction_CVPR_2026_paper.html).

**TransformerST, journal version, DOI10.1093/bib/bbae052.** Selected original Methods/Eq1–17 and two official code paths were read, advancing a remaining body/contract gap. The main graph combines predicted image expression with measured spot RNA; cross-scale reconstruction aggregates spot information and uses coarse reconstruction. The inspected IDC script defaults to RNA without its optional vision branch. Its main reconstruction task therefore differs from H&E-only deployment. Its useful inspiration is retaining image detail before final aggregation; we adopt no target-slide RNA or inferred single-cell truth. [Original article](https://academic.oup.com/bib/article/25/2/bbae052/7618072).

These are selected-depth reads of three lineages, not a novelty-complete search, full-version reconciliation or independent reproduction. Methods details outside these exact sections and TransformerST's supplement remain open. No prior-art match automatically rules out substantial improvement.

## 3. Estimand and legal information

For section s, canonical image-defined support I_s has N_s nodes, assay/catalogue identities are fixed, and genes g belong to a fit-defined observed catalogue. The target is the expected *captured count* `E[Y_sig | H_s]` in those declared assay units. It is not absolute molecule abundance, a normalized expression rate or identified cell state. Deployment receives H&E features, image-derived support/physical coordinates, fitted state and gene IDs; it receives no target RNA, totals, RNA-derived QC or composition labels. A fixed output assay is part of the model contract, not an observed target library size.

Training cases provide Y only where the recorded mask o_sig=1. Retain observed zeros. Fit preprocessing, gene catalogue, image scaling and any feature projection on training patients only. Patient/source groups remain outer units; repeated adaptive HER2ST evaluation does not become fresh confirmation. A gene never measured in training has no identified gene-specific scale merely because it has an embedding.

## 4. The image reader: select information before compressing it

Let t_siℓ in R^D be retained tokens of the **same declared image encoder**, with token/crop positions ℓ. Tokens may be spatial feature-map positions or a fixed set of local and neighboring image crops. Include physical offset/crop type in p_siℓ; choose neighbors from image geometry only. The first implementation should avoid a new backbone or additional RNA reference. A pooled feature can be accepted as P=1 for compatibility, but that mode cannot recover detail already discarded by its encoder. Multiple neighboring pooled vectors add contextual information, not intra-patch detail.

For learned gene query q_g in R^d, define

```
k_siℓ = W_k scale_fit(t_siℓ) + P_k p_siℓ
v_siℓ = W_v scale_fit(t_siℓ)
A_sigℓ = softmax_ℓ(q_g^T k_siℓ / sqrt(d))
r_sig = sum_ℓ A_sigℓ v_siℓ
s_sig = w_s^T GELU(W_r r_sig + W_q q_g + b_s).
```

The attention is over a bounded local token set, not all N_s squared node pairs. Gene queries are learned from the same native-count supervision; no RNA-PCA coordinates are required. Nonlinear query–token interactions allow different genes to read different aspects of one spot. This is a shared statistical reader, not G independently fitted large networks, and not a guarantee of discovering biological programs.

Compute an image-only section descriptor c_s from fixed first/second moments of training-scaled image features, optionally pooling retained tokens by declared crop type. The global mass branch has independent gene embeddings a_g and parameters:

```
m_sg = b_g + w_m^T GELU(W_c c_s + W_a a_g + b_m)
M_sg = N_s * exp(m_sg).
```

Using independent mass/shape embeddings initially prevents mass gradients from changing a shared gene query. If the image encoder is fine-tuned later, its sharing and compute must be explicit. The initial core can freeze the lawful encoder while learning the query readers and both heads. It must read the complete image feature tensor, not only old MLP coordinates. Initial dimensions such as d=32 and hidden width64 are implementation choices, not a new real-run schedule or a claimed optimum.

## 5. A whole-field count parameterization

For every gene, normalize over the **same complete canonical image support**:

```
log Z_sg = logsumexp_{i in I_s}(s_sig)
pi_sig = exp(s_sig - log Z_sg)
lambda_sig = M_sg * pi_sig
log lambda_sig = log N_s + m_sg + s_sig - log Z_sg.
```

Thus sum_i lambda_sig=M_sg. Shifting all s_sig by a gene/section constant leaves pi and lambda unchanged. The shape field has an exact gauge invariance; mass has its own learned output. A query subset of genes or nodes is decoded from this same field. Never re-normalize over the requested node subset, observed-RNA subset, random training mini-batch or exported ROI. Changing the declared canonical support defines a new image case and may change the output.

For complete observations define T_sg=sum_i Y_sig. Algebra gives the native mean score, up to Y-only constants,

```
ell_sg = sum_i [lambda_sig - Y_sig log(lambda_sig)]
       = M_sg - T_sg log M_sg - sum_i Y_sig log pi_sig.
```

This is an identity for the count *mean score*. It needs no conditional multinomial sampling law, independent Poisson noise or separable overdispersion assumption. At fixed complete H, the population optimum over unrestricted M and pi is

```
M* = sum_i E[Y_i | H]
pi_i* = E[Y_i | H] / sum_j E[Y_j | H]
lambda_i* = E[Y_i | H].
```

If all conditional means are zero, the optimum is the M→0 boundary and shape is unidentified. Finite numerical floors constrain this boundary and must be recorded. Neural restrictions and regularization also qualify the unrestricted optimum.

The output-coordinate gradients are especially simple:

```
d ell / d m = M - T
d ell / d s_i = T*pi_i - Y_i.
```

T appears only in the training score/gradient. It is never supplied to the forward mass head or deployed predictor. Each shape gradient sums to zero. This removes a redundant constant-shift direction from spatial fitting without normalizing away the captured-count target.

### Missing rows, missing panels and weighting

Current cached joins include six missing fitting rows, so the complete-case expression cannot be used blindly. For each gene let `A_sg=sum_i o_sig*pi_sig` and `Tobs_sg=sum_i o_sig*Y_sig`. The exact observed score is

```
ell_obs = M*A - Tobs*log M - sum_i o_i*Y_i*log pi_i
d ell_obs / d m = M*A - Tobs
d ell_obs / d s_j = M*pi_j*(o_j-A) + Tobs*pi_j - o_j*Y_j.
```

Here A depends on shape: the M*A term couples mass and shape, so the complete-case separation into two independent output objectives no longer holds. Alternatively compute the original masked native score directly and use this identity as a constructed check. An absent gene has no loss, not zero expression. Under response-dependent missingness, an observed-score fit does not automatically identify the complete-field mean; this proposal does not create a missingness model. Predicting unobserved nodes is model-based extrapolation.

Use fixed patient/section/observed-cell weights, e.g. average the observed native score within section, then within patient/source group. Apply each weight to the entire corresponding score. Do not divide a section's gradient by its observed random T while still claiming unchanged native risk. Fit-only deterministic numerical scaling is available, but its target/risk and zero-count behavior must be explicit.

## 6. What this can do about patient/platform nuisance

If a source changes a gene's expected counts by a positive section-wide factor c_sg, the target normalized mean shape is unchanged, while its mass is multiplied by c_sg. The two output channels can therefore learn these two effects separately. This is the mechanism worth testing for transfer; it is not identification of technical versus biological variation. Native score shape gradients still carry count-dependent amounts of information, so the model is not automatically invariant to finite-sample source weighting.

Unknown capture efficiency that has no H&E correlate cannot be recovered from an image. Spatially varying capture, gene-dependent spot bias, platform-dependent support and biological patient effects can change shape. Consequently the first native-count claim should remain within a declared assay. Cross-platform shape transfer and canonical-assay output are distinct later claims; one cannot silently promise the captured total of an unseen assay. Avoid adding a patient-ID intercept to deployment or adversarially removing all patient information, which can erase biology without solving this ambiguity.

## 7. Finite training/inference algorithm and substantial code core

Implement a standalone estimator rather than modifying the frozen residual family:

```
FIT(training image cases, observed counts/masks, fixed model configuration):
    establish fit-only catalogue, feature scaling and complete support IDs
    initialize learned gene queries and mass embeddings reproducibly
    set b_g = log(training patient-balanced observed count mean + declared floor)
    initialize final mass adjustment and spatial score readout to zero
    for each predetermined training update:
        choose training patient/section by the fixed grouping rule
        prepare all canonical H-only local/context tokens and section descriptor
        for each scheduled gene block:
            compute whole-support s, logZ, m and log lambda
            accumulate the exact masked native score and declared regularizer
        differentiate the same objective; make one scheduled optimizer update
    save complete learned state, scaling, catalogue, assay/support and source ancestry

PREDICT(fitted estimator, complete image case, requested gene/node IDs):
    prepare tokens and section descriptor without loading outcomes
    for each requested gene block:
        pass over all canonical nodes to compute stable logZ
        decode requested nodes using the same logZ and image-predicted M
    return ordered positive captured means; persist before held-out truth intake
```

The zero final spatial readout gives pi=1/N and the mass intercept initializes a lawful nonzero constant count field. Earlier query layers receive zero gradient through that head on the first update, while the final readout learns immediately; use one fixed initialization, not outcome-selected restarts. No old checkpoint is required, and inherited MLP selection is not hidden in this estimator.

Core implementation comprises (1) a gene-conditioned token reader, (2) an independent image mass predictor, (3) stable complete-support normalization with exact masked native loss, (4) finite section/gene-block fitting and (5) complete no-pickle serialization/query ordering. This is substantial algorithm code even before renting compute. Necessary constructed checks are the loss/gradient identities including partial masks, constant initialization, token/node permutation behavior, chunked-versus-dense normalization and query subset consistency. They establish implementation behavior only. No small real benchmark is requested in this slice.

With a gene block of B genes and P local tokens, attention scores cost O(N*B*P) memory and O(N*G*P*d) arithmetic overall; projection costs are additional. There is no repeated nonlinear root or dense N-by-N graph. Gene blocking avoids materializing all N*G*P attention scores. Whole-support normalization can stream node blocks with stable logaddexp and a second decoding pass. Exact memory-saving training requires retaining or deterministic recomputation of the normalization graph; a spot mini-batch softmax is a different estimator. Dropout must be controlled across recomputation. Exporting the complete N*G field still has its unavoidable output cost. These are resource formulas, not measured speedups.

## 8. Why this is a useful model construction, and the decisive comparator

The main change is where molecular information is allowed to enter the predictor: each gene reads image detail before a common expression bottleneck is imposed, and its spatial field is learned jointly with a distinct global abundance output. Native mass–shape factorization is established count modeling algebra; attention and nonlinear dictionaries are established foundations. Their task-specific combination is eligible for substantial improvement, but neither terminology nor representational expressivity establishes novelty or usefulness.

The eventual decisive comparison is a direct native-count head with the **same complete H&E token input, gene reader, parameter budget and fitting opportunity**, plus the strong MLP and constant predictor retained in their appropriate scope. For the direct head, predict unconstrained local log rates with access to the same section descriptor. The mass–shape field can re-express arbitrary positive fields when sufficiently flexible; useful differences would come from its separated learning problem, regularization and calibration, not a claim that a universal direct network cannot represent it. A learned full-feature spectral native-count operator from the parallel mathematics work is also a serious alternative, not another module that must be stacked here.

A substantial gain in accuracy or paired-data efficiency would support further development; a faster equally accurate implementation could support a cost claim after total encoder/decoding cost is measured. Similar performance from the matched direct head would credit richer image reading or capacity and limit the mass–shape mechanism claim. No result in this file selects a final mainline, supplies held-out no-harm, demonstrates unseen-platform calibration or supports cellular-resolution truth. The immediate next action is implement this whole estimator core, then decide whether a finite real comparison is warranted under a new explicit configuration.
