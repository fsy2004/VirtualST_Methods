# Closest VirtualST methods: coverage and constructive correction

2026-10-14, D160 with D161 direct-user clarification. Requested `gpt-6.1-sol/ultra`; independent runtime identity unavailable. This is a selected primary Methods/code pass on eight existing lineages. It supplies no trained result, scientific execution, complete literature claim or final algorithm selection. Stable IDs, exact versions, cache/source hashes, read depth and deferred material are in `vst_sources.jsonl`; access/query accounting is in `vst_search.json`.

## Recommendation changed by these sources

Improve the existing gene-query/count-decoding route with **an observation-tied molecular operator**, and compare it with the strongest explicit conditional decoder. The same gene intensity should determine both predicted counts and the internal state curvature/moment response. This replaces the generic local potential in the previous tissue-state candidate with a concrete task-specific operator. Existing continuous states, gene priors, graphs, VQ/dictionaries, panel masks and selective queries are useful starting points and direct controls. A substantial useful improvement of a known route is an eligible contribution; unprecedented foundations, a new paradigm and a new theorem are optional.

The strongest source-bound modeling issue is a target mismatch: high-capture selected counts, normalized expression rates and H&E-only captured-count means differ. Pixel2Gene explicitly filters low total-count bins; Morpho-FM fits counts with an observed library-size factor but deploys relative rates; DeepSpot-M uses masked log-normalized regression and RNA-smoothed reference metrics. Those are legitimate declared tasks, but they do not automatically optimize the new native captured-mean target. Replacing their loss alone would be a target correction/control. The proposed larger change ties that target to the model's internal inference equation.

No selected method below was found to solve the proposed same-decoder count-moment root or use its native-count curvature as an implicit state preconditioner. This is bounded to the actual Methods/code read, not a field-wide absence or priority claim. The root agent owns broader theory, coverage reconciliation and the final model specification.

## Contracts that must remain separate

| Stable lineage | Mathematical object actually checked | Deployment information / native output |
|---|---|---|
| `deepspotm_2026` | Per-gene image cross-attention and embedding-generated output weights; masked regression | H&E + stored gene descriptors; normalized/log expression queries; target-assay adaptation is a separate mode |
| `ghist_plus_2026` | Cell graph, reference mixtures with residual corrections, VQ tissue prototypes, observed-gene imputer | H&E prediction branch versus retained-target-RNA panel completion; cell-level expression in declared preprocessing |
| `genst_wood` | Paired continuous-coefficient dictionaries and nonlinear cross-modal decoder | H&E coefficients transferred to gene dictionary/decoder; log-normalized fixed-panel prediction |
| `pixel2gene_2026` | Shared MLP predicting selected native bins or local bags; MSE | H&E after fitting on measured high-quality regions; enhancement and new-sample prediction are distinct settings |
| `hyperst_2026` | Multi-scale image/RNA hyperbolic alignment and entailment regularization plus MLP | Image spot/niche features; fixed-panel log-transformed expression |
| `h2o_2026` | scGPT/visual contrastive representation learning, neighborhood and diameter FiLM, MLP | Center/neighbor H&E + declared diameter category; log-count expression head |
| `morphofm_2026` | CellFM-conditioned gene decoder, MIL rate pooling, NB fitting | H&E feature field; normalized rates at inference; observed target library factor belongs to fitting |
| DOI `10.1016/j.media.2026.104008` / family `PMID_41775138` | PH2ST dual hypergraphs plus sparse measured ST prompts | H&E **and measured RNA prompts from the target slide**; prompt-assisted unmeasured-region prediction |

PH2ST is present in the 2026 master/biomedical registries but has no matching row in the current `studies.jsonl` checked in this pass. Root should reconcile it by DOI/PMID. This report does not invent a canonical merge or treat PH2ST as STAG. The two are different author groups and lineages.

## Primary mechanisms, deductions and useful corrections

### 1. DeepSpot-M: a strong selective gene-query starting point

Original source: [medRxiv v1](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full), Methods4.2-4.6, and [pinned decoder](https://github.com/ratschlab/DeepSpotM/blob/4d7793c890c500f51033444cc755f02b9d523628/src/deepspotm/modules.py#L713). A gene descriptor generates a query and router weights; the query repeatedly cross-attends image patch tokens, then a gene-specific projection predicts expression. Measured-gene masks exclude unavailable labels. The checked decoder has no gene-query self-attention: requested queries can be subsetted independently. Single-source routing uses frozen descriptors for router weights while query embeddings can train; multisource code also contains trainable descriptor parameters with a detached router pathway.

Deduction: panel-independent subset computation supplies a reusable interface and direct control. Improve this route through coupled count inference or useful numerical-work reduction. Compare its proper-count target against a count-refitted version of this explicit query architecture, alongside the published smoothed-reference score. Complete-main reading from D154 remains historical; this is a new selected code/Methods pass.

### 2. GHIST+: a substantive state, context and mask-completion route

Original source: [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.06.09.731252v1.full), MethodsEq.1-10. Morphology-derived cells receive edge-weighted local context. Predicted reference weights produce a baseline `sum_r w_ir R_r`; composition and graph corrections modify it. VQ tissue prototypes provide shared tile context and help select representative regions. This is already a structured molecular-state model; it cannot be reduced to an independent linear gene head.

The [pinned panel head](https://github.com/SydneyBioX/GHIST_plus/blob/c5c895174c19903cc27d2661934b9b726bdb9306/model/panel_completion.py) receives observed expression residuals, an observed-gene mask and optional morphology residuals. [Imputation inference](https://github.com/SydneyBioX/GHIST_plus/blob/c5c895174c19903cc27d2661934b9b726bdb9306/tools/inference_gene_mask_imputer.py#L640) preserves observed target-gene values and completes the others. That branch is a different information contract from H&E-only prediction.

Deduction: heterogeneous masks and tissue-state sharing provide useful existing machinery; a same-decoder intensity/moment-balance root changes its explicit mixer/reference-residual inference. An unrestricted residual already escapes a fixed reference cone, so claiming that GHIST+ cannot predict outside that cone would be false.

### 3. GenST: nonlinear dictionary decoding is more general than a fixed expression basis

Original source: [PMLR316, pp.52-65](https://proceedings.mlr.press/v316/wood26a.html), Sections3.1-3.2.3. Encoders form gene/image coefficient vectors, dictionaries form latent combinations, and an MLP decodes genes. Image-derived coefficients are swapped into the gene dictionary. Reconstruction, latent-distance and coefficient-cosine losses align modalities. Abstract terminology mentions VQ-VAEs, but [checked source](https://github.com/ox-ibme-bio-imaging/GenST-workshop-version/blob/2bf3793755c759dd52b122ed2035a06a7f39b578/production/models/modules.py#L35) uses continuous sigmoid coefficients, with an optional stochastic branch; no discrete nearest-code assignment was needed in the read path.

Deduction: its nonlinear gene decoder does not impose a fixed linear cone of expression. A new state model cannot claim that distinction from GenST merely by decoding nonlinearly. The stronger modification is learning count-consistent inference without a separately aligned RNA-code teacher or image reconstruction objective. Whether removing those objectives helps is an empirical hypothesis; they may instead regularize scarce paired data well.

### 4. Pixel2Gene: selected high-capture labels change the target

Original source: [PMC preprint full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13160145/), MethodsS15-S19, and [pinned training implementation](https://github.com/yaosicong1999/Pixel2Gene/blob/4f690ca2c629cc1a079fd07bf16ab2044e8cc460/scripts/impute_filter_train.py#L60). Histology/texture masking excludes unsuitable tissue; within histological clusters, low total-UMI bins are removed, for example the bottom30%. The model fits a shared four-layer256-wide MLP using MSE, with mean aggregation when a local bag is used. The inspected training path applies training-derived feature standardization and gene-wise min-max count normalization.

Deduction: retention based on the scored count can make the learned target `E[Y|H,retained]`. For identical H with counts0 or2 equally likely, retaining only positive observations changes the optimal squared-error prediction from1 to2. This is an analytic selection example, not a measured Pixel2Gene failure. For native captured means, retain zeros and all independently QC-valid bins, then fit a proper count-mean score. If a latent high-quality biological rate is intended, model capture explicitly rather than silently equating selected and unconditional targets.

### 5. HyperST: hierarchy is a modeling relation rather than information identification

Original source: [formal CVPR2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_HyperST_Hierarchical_Hyperbolic_Learning_for_Spatial_Transcriptomics_Prediction_CVPR_2026_paper.pdf), Sections3.1-3.4/Eq.1-11; [pinned model](https://github.com/liesgame/HyperST/blob/93ce2379d66ebf0ce186d1ccf2fa9d570f276289/HyperST/model.py). It extracts spot/niche image features, with corresponding RNA and neighboring-mean RNA representations during training. Lorentz distance contrastive alignment and entailment cones enforce assumed spot/niche and image/gene hierarchy; concatenated image representations drive an MLP with MSE. RNA representations regularize training and are not required to carry predicted values through the image decoder.

Deduction: neighboring averages can discard an individual spot's state; they do not logically entail that state. The hierarchy is an inductive assumption, not a theorem that image-visible information determines all RNA. A constructive alternative is to let the count decoder's local sensitivity define molecular compatibility and retain separate local drives, instead of imposing one universal information partial order. This may lose useful hierarchy regularization; it needs a matched control.

### 6. H2O: scale conditioning does not enforce a measurement law

Original source: [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.04.21.717342v1.full), MethodsEq.1-21, and [pinned CLIP module](https://github.com/TencentAILabHealthcare/H2O/blob/a9e054a1afac58fb650a6a065e3f2ef97b94d9f2/code/model/CLIP.py#L89). scGPT represents training RNA; image/RNA contrastive alignment and expression MSE train the image model. Neighbor images are aggregated and a diameter-category embedding applies FiLM before expression decoding. Its explicit test branch returns image-decoded expression without reading target expression.

Deduction: diameter/context features already address support-dependent morphology. They do not impose count additivity across supports or an identified capture-rate model. The new single-assay native-mean task can use declared support as input, but cannot claim cross-support conservation unless it actually adds and verifies a common measure/aggregation operator. The proposed observation-tied root addresses native predictive inference; higher physical resolution remains a separate claim.

### 7. Morpho-FM: improve an existing count-fitting and molecular-prior route

Original source: [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1.full), Methods architecture/MIL/count/dense sections. A morphology adapter conditions CellFM's gene decoder. Nonnegative per-instance rates are mean-pooled over a disk support, then multiplied by a training location size factor equal to observed total count divided by training mean library size. NB likelihood learns rate and gene dispersion. Dense inference omits the location-specific factor and returns relative expression rates. The [checked model](https://github.com/StickTaTa/Morpho-FM/blob/9ca946b88b83d85b02e262e7d03e919cd05cf795/src/st_pipeline/model/morpho_cellfm_mil.py#L59) confirms rate aggregation and scaling.

Deduction: its count likelihood, transcriptomic prior and dense/support consistency form a strong starting point. The intended improvement estimates H&E-only captured means, while the observed target factor is unavailable in that deployment contract. A standard prediction CLI still routes size factors into bag outputs; that path must be reconciled with rate-only dense inference before use. No leakage or published-performance conclusion follows merely from a fitting-only offset.

### 8. PH2ST: sparse target RNA is an actual inference input

Original source: [formal MedIA article](https://api.repository.cam.ac.uk/server/api/core/bitstreams/78c35230-0f1f-4a50-87b9-b854959eb8e7/content), Sections3.1-3.5/Eq.1-13+, and [pinned prompt source](https://github.com/NIUYI0511/PH2ST/blob/5d09189cf22bcf7696f99ba3de3e519b29e7b079/src/model/PH2ST/PH2ST.py#L181). A sparse observed target-slide expression matrix is projected to prompts; global/local image hypergraphs and attention fuse those prompts with image context. Sampling patterns represent sparse molecular availability. The code explicitly fills selected prompt rows with measured labels before prediction.

Deduction: this is prompt-assisted reconstruction, not an H&E-only competitor under equal information. It can be a later measured-input mode/control using existing public observations, with a separate task contract. Masking all prompts yields a meaningful architectural reduction only after retraining and validation; zeroing them in a trained prompted model is not automatically a fair H&E baseline.

## Constructive replacement: same-decoder count-moment inference

### Specific weak assumption and changed object

The nearest methods treat an image encoder's latent output as sufficient to decode expression, possibly after a reference/dictionary/graph correction. Their checked inference equations do not require the internal correction to share the predicted molecular observation law. The earlier generic convex potential has the same weakness: arbitrary local convex features could define a stable hidden network without a count-related interpretation.

Replace that generic local term by the cumulant of the **same** molecular decoder. Use a fixed canonical anchor gene universe A, training-only or lawful public query descriptors, and an H-only program drive `b_i(H)`. Requested output genes never redefine A. Let

\[
\lambda_{ig}(z_i,H)=\exp(q_{ig}(H)^Tz_i+\beta_{ig}(H)),\quad
\Psi_H(z)=\frac\mu2\|z\|^2+
\sum_i\sum_{g\in A}\alpha_g\lambda_{ig}(z_i,H)
+\frac12 z^T L_Hz,
\]
\[
F_H(z)=\nabla\Psi_H(z)+S_Hz-b_H
=Q_H^T(\alpha\odot\lambda_A)+(\mu I+L_H+S_H)z-b_H=0.
\]

Here `mu>0`, `alpha_g>0`, `L_H` is a positive-semidefinite sparse spatial operator, and `S_H` is skew and fixed in z. Q and beta are fixed given H during each solve. Queries read `lambda_g(z*,H)` from the same decoder. Native measured counts train the whole mapping through a proper mean score `lambda-y log lambda`, patient balancing and observed-gene masks. No target library size enters H-only inference. Canonical state/masks are enabling contracts with prior art; **the intended correction is decoder-tied molecular moment response and its solver**, not their combination under a new name.

The local state Jacobian is now

\[
J_F=\mu I+L_H+S_H+
Q_H^T\operatorname{diag}(\alpha\odot\lambda_A)Q_H.
\]

The last term is a count-intensity-weighted molecular sensitivity/Fisher-form operator. A highly active, strongly sensitive gene changes both output and the inferred correction. A gene's descriptor-only similarity or a generic MLP feature no longer independently chooses that curvature. Use its block-diagonal positive part as a preconditioner; the sparse spatial/skew remainder carries coupled context. Conditional convex duality, exponential-family moment inversion, Fisher geometry and monotone solving are established mathematics. No new general theorem is proposed.

### What can be proved, and what can be absorbed

For fixed H, the displayed symmetric Jacobian is at least `mu I`; continuity/coercivity give a unique state. The residual/state bound `||z_hat-z*||<=||F(z_hat)||/mu` still holds. Implicit learning solves `J_F^T v=dLoss/dz` and uses the direct gradient minus `v^T dF/dtheta`. Generic conjugate gradients are inappropriate for nonsymmetric S; use a suitable matrix-free solve.

Exponential curvature has no global finite Lipschitz upper bound on unrestricted state space. Local/trust-region coefficient/state bounds are required for claimed Newton/forward-step or second-order query certificates. A full residual bound remains a numerical approximation statement, not biological correctness. High-count genes can dominate curvature; fixed training-derived positive alpha values can temper this operator. Outcome-dependent score weights would change the mean target and require a different estimand.

There is a consequential exact reparameterization: write `T_H(z)=grad Psi_H(z)+S_Hz`. If an unrestricted encoder can output any b(H), then any desired z(H) is realized by `b(H)=T_H(z(H))`. Thus the root does not create an exclusive representable class. Its value must arise from bounded/shared parameterization, count-coupled statistical structure, parameter/data efficiency or measured inference work. Give the forcing map a small shared morphology-to-program budget and compare it against a parameter/information-matched explicit decoder. Do not move the novelty claim to unspecified integration.

With small `mu` and small anchor intensities, directions weakly covered by Q can remain poorly conditioned; with large counts, stiffness can grow. A poor or tissue-mismatched anchor prior can impose the wrong geometry. The sign and orientation of a predictive program relation do not identify causal regulation. Multiple biological states compatible with H remain irreducible predictive variation; a unique fitted root is a modeling choice.

### A stronger scale-aware alternative, if native support becomes the bottleneck

The same idea can operate on a shared nonnegative molecular field and a declared linear support operator A: native support means are `m=A lambda(z)`, with observed counts supervising m. Genuine count additivity then comes from A rather than a diameter embedding. This is a distinct inverse/support formulation with existing iStar/Morpho-FM/MIL ancestry; coarse observations do not identify all fine spatial components. It needs actual fine truth or a deliberately native-support-only claim. Do not add it to the first candidate unless the support problem is selected; the single-assay count-moment operator already provides a concrete implementation frontier.

## Short algorithm and discriminator

```text
1. Fit a bounded shared image→drive map and H-conditioned gene directions.
2. Form one canonical anchor cumulant, sparse spatial coupling and optional skew.
3. Solve the coupled moment equation using block-Fisher preconditioning,
   matrix-free nonsymmetric Newton/adjoint solves and recorded residuals.
4. Query native means from the same decoder; tighten only requested numerical
   tolerances when the additional work is justified.
5. Train on all independently QC-valid observed native counts; retain zero counts,
   missing-panel masks and patient fitting boundaries.
```

The first small future discriminator should separate target repair from changed inference. Under the same lawful encoder/prior/patient roles, compare an explicit gene-query model refit to the proper native target, a generic monotone model with that target, the same-decoder moment model, and its uncoupled/local reduction where needed. Hold forcing capacity and count target constant. A useful result is a patient-level native-mean/spatial-response gain or lower total solve/training cost at fixed useful quality. If changing the target alone explains the gain, report that correction. If the tied operator improves only solver stability without predictive benefit, separate the computational result. No large benchmark queue is released by this note.

## Coverage, access and deferred work

Eight web search queries and four direct preprint-version API lookups were made; the latter are separately labeled and conservatively counted within the16-query allowance. Four preprint APIs were actually accessible. DeepSpot-M returns several date rows all labeled v1, including duplicate June24 metadata, while the cached PDF watermark is June22: these are not three studies or verified distinct versions. GHIST+, Morpho-FM and H2O each return one v1 and `published=NA`; that field is not proof of absence of a later journal version elsewhere.

Existing paper caches were reused for all eight lineages; no fresh complete-core read is claimed. A formal HyperST PDF was newly acquired and its Methods checked. GenST's actual PMLR PDF link yielded an exact duplicate of both prior caches, retained as version-confirmation acquisition; a guessed conventional PMLR path first returned404. New saved paper payload: two files, 8,478,172 bytes, including 4,663,447 redundant GenST bytes; no saved file exceeds20MiB. H2O's40,596,738-byte historical cache was read in place and is not a new download.

Eight official code repositories were pinned. Twenty-three small source files total444,454 bytes were acquired/read selectively; acquiring a file does not imply every function was read. Anonymous GitHub API metadata hit its rate limit on two requests; authenticated read-only `gh api` supplied the remaining repository identities without printing credentials. No code was imported/executed. One cached-XML print encountered console encoding and was repeated with UTF-8; no scientific operation was involved.

Deferred: complete supplements and exact later-version diffs; DeepSpot-M ExtendedData raw-reference comparisons and paper/source-date reconciliation; GHIST+ all configuration/reference-construction modes and the full mask-imputer training path; GenST complete training notebook/optional stochastic variants; HyperST complete supplement/proofs and exact patient/source split audit; H2O all data/training scripts and later publication search; Pixel2Gene all alternate preprocessing/prediction paths; Morpho-FM supplement, full decoder wrapper and dense-versus-standard CLI reconciliation; PH2ST all sampler and evaluation paths. Parent's coverage index owns further lineage/citation expansion. These open items prevent a completeness or reproduction claim, while the checked equations suffice to revise the concrete candidate now.

No dataset, weight, runtime install, server, numerical model, scientific array, fit, test, public release, contact or automation was used. Active research artifacts are text and machine-readable metadata only; no presentation diagram or PDF deliverable was created.
