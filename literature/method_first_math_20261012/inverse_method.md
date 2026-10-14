# Inverse and resolution learning: selective coarse-to-fine transfer

2026-10-12; D156 / PLAN5.31. Independent inverse package. Requested gpt-6.1-sol/ultra, no fallback; independent runtime identity unavailable. Full USER_RESEARCH_PROMPT.md and current PLAN.md were separately read untruncated before AGENTS.md, STATE.md, latest decisions, project entry and protocol. Root owns integration/core/Git. Source research and symbolic derivations only.

## Recommendation and comparative position

Retain **operator-aware transfer from abundant coarse supervision to scarce public fine supervision** as an independent candidate for useful fine-support correctness. The changed object is the inverse learning update in morphology-function space: coarse data may correct image-to-expression directions it stably observes, while public fine labels anchor directions nearly erased by spatial pooling. This is a concrete estimator, not a claim of new mathematical primitives or demonstrated superiority.

Its potential is narrower than a general super-resolution promise. The strongest existing treatments already include native count aggregation (XFuse), cell/patch MIL (sCellST, iStar, Morpho-FM), public fine teachers (SpotZoomer), and joint coarse/fine molecular supervision (MINT). The project has not demonstrated that near-null coarse supervision causes their real fine errors. General spectral regularization is established mathematics. A final algorithm contribution would require a consequential same-information gain against ordinary mixed fine/coarse GLS, anisotropic Tikhonov and modern same-feature MIL.

**Critical correction:** with a fixed linear feature map and exact support operator, an exact coarse-null direction already receives zero gradient from ordinary aggregate loss. Projecting that gradient changes nothing. A claimed improvement must concern near-null/noisy or misspecified directions, explicit smoothing/aggregate pseudo-label bias, or a constrained nonlinear representation that actually prevents harmful rotations. A nullspace label alone is not an algorithmic distinction.

## 1. Actual VirtualST evidence and strongest competing mechanisms

| Primary lineage | Selected source mechanism/finding | What can and cannot be concluded |
|---|---|---|
| [sCellST, Nature Communications 2026](https://www.nature.com/articles/s41467-025-67965-1) | Cell scores are mean-pooled under spot supervision; MSE and library-scaled NB considered. Nine Xenium slides have reported median gene PCC 0.06-0.15; staining, segmentation and assay differences discussed. | Fine prediction is weak in that reported setting. Causation by inverse conditioning is untested. NB alone did not improve the constructed simulation. Slide count is not verified patient count. |
| [Pixel2Gene v1](https://www.biorxiv.org/content/10.64898/2026.02.21.707168v1) | Native8um fine-bin MLP/MSE; morphology-group bottom30% UMI filtering; separate same-slide reconstruction and H&E-only patient transfer. | Fine labels and fine prediction already exist. Selected reading does not establish a recurrent boundary failure; missing-region maps lack RNA truth. Match all-bin/count-loss versions before attributing benefit to inverse learning. |
| [Morpho-FM v1](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1) | Positive grid rates, disk mean MIL, library-scaled NB; dense map reaggregated on the original supports. The paper explicitly calls that internal consistency rather than unmeasured-grid truth. | Coarse fidelity is already imposed. It cannot alone establish native fine accuracy. Mean rate is legitimate for its declared target; changing it to a sum requires changing the observation target/units. |
| [XFuse](https://github.com/ludvb/xfuse/blob/master/xfuse/model/experiment/st/st.py), current official code | Pixel metagene mass and scale; sparse support sums; NB observation model. | A nonnegative field/count support law is occupied. Current-master source is not verified as publication-version implementation; full paper unread in this batch. |
| [iStar](https://www.nature.com/articles/s41587-023-02019-9) | Hierarchical features plus weak spatial support supervision; normal software consumes target counts, image, coordinates and radius; separate cross-section prediction mode. | A strong same-feature weak sum/MIL control. Dense output and successful aggregation do not identify every subspot coefficient. Full main remains inaccessible in this batch; use qualified primary excerpts and official README. |
| [MINT, MICCAI2026](https://papers.miccai.org/miccai-2026/0658-Paper5167.html) | Published MINT molecular-pretraining lineage, distinct from latent-cell MINT. Spot and Xenium patch MSE coexist; all-zero patches excluded;577HEST samples,44Xenium samples oversampled5x. | Multiscale public fine/coarse training is already implemented. A new dual-head or extra fine labels is not the proposed distinction. Its reported HEST ridge benchmark is spot-level, not proof of native fine error. |
| [SpotZoomer](https://pubmed.ncbi.nlm.nih.gov/42474135/) | Fine HD teacher, pseudo-coarse sums, MNN/triplet transfer, target coarse sum-MSE adaptation. | Strong public fine-to-coarse transfer comparator in target-RNA mode. Its Xenium raster target uses uniform cell-overlap redistribution, a geometric proxy. This package used the previously acquired selected reading; no new complete read. |
| [STARS, 2026](https://www.nature.com/articles/s41467-026-72872-0) | Gene/image alignment, graph/crossattention, target-ST adaptation and optional scRNA profile averaging. | Match its measured-input/reference contract; do not enter that mode as H&E-only. Subcell proportional splitting/reference agreement are not independent native molecule truth. |
| [MINT latent-cell v1](https://www.biorxiv.org/content/10.64898/2026.09.16.751717v1) | Primary abstract describes FUGW adjacent-section alignment, Slide-tags reconstruction and Visium cell disaggregation, with claimed Xenium/HD checks. | Current abstract only. Full endpoint failed ordinary access; equations not read, so no detailed estimator criticism or superiority claim. This is a distinct lineage from MICCAI MINT. |

The evidence supports the importance of fine-support correctness and a discrepancy between output density/coarse consistency and verified resolution. It does not prove that every existing fine predictor fails, that morphology contains every missing molecular state, or that inverse conditioning explains the observed sCellST errors.

## 2. Mathematical sources actually inspected

| Source and depth | Direct contribution to this construction | Transfer limit |
|---|---|---|
| [Law et al., 2018 arXiv v1](https://arxiv.org/abs/1805.08463), selected sections2-3.1/AppendixB methods, PDF33pages | Aggregate exponential-family mean models; positive GP intensity and Poisson support sums; inducing-variable variational inference. | Already supplies count-aware functional disaggregation and uncertainty. No claim that a field+Poisson/GP is new. Aggregate covariance/assay exposure still require a correct task observation law. |
| [Zhang et al., NeurIPS2020](https://papers.neurips.cc/paper_files/paper/2020/hash/5b0fa0e4c041548bb6289e15d865a696-Abstract.html), selected sections2-5.3, PDF13pages | General aggregate likelihood; mean-regression consistency under its assumptions, and equivalence-class consistency when identification is weaker. | Conditional independence/i.i.d. construction does not automatically hold for spatial bags and nested slides. Fixed-composition spatial bags provide the counterexample below. |
| [Blanchard and Muecke, arXiv1604.04054v1](https://arxiv.org/abs/1604.04054), published FoCM18:971-1013 (2018), DOI10.1007/s10208-017-9359-7; selected sections1-2.5 | Normal operator, sampling nullspace, spectral cutoff/Tikhonov/Landweber; inverse risk distinguished from observable prediction risk. | Minimax results assume a specified linear operator, source/eigenvalue conditions and i.i.d. noise/design. No inherited theorem for nonlinear patient-dependent VirtualST learning. |
| [Javanmard et al., ICLR2024 lineage](https://arxiv.org/abs/2401.11081), v1PDF selected sections2.1-2.2/3,23pages | Instance-to-bag-mean regression adds within-bag variation regularization; interpolation trades bias and variance. | Their Gaussian/random-disjoint-bag asymptotic regime is not spatial ST. Source Lemma2.1 Eq3 has normalization inconsistent with normalized losses as printed; this report derives and uses its own correctly normalized identity below. |
| [Chen et al., curated versus random bags](https://arxiv.org/abs/2305.09557), selected primaryHTML sections3.1-3.3 | Loss gradients can be recovered under specific curated categorical-feature/additive-model bags. | Native ST supports cannot be freely regrouped without individual molecular labels. H&E similarity alone does not reveal the new bag RNA total. |
| [PriorBoost, ICML2024](https://research.google/pubs/priorboost-an-adaptive-algorithm-for-learning-from-aggregate-responses/), primary abstract only | Curated/adaptive bag construction is an existing strong idea. | Real ST measurement bags are fixed. With public fine labels pseudo-bags are possible, but create no new molecular information versus direct fine supervision. No algorithm/theorem transfer claimed from abstract alone. |
| [Inverse learning in Hilbert scales, 2023](https://link.springer.com/article/10.1007/s10994-022-06284-8), selected primary example/link-condition discussion | Regularization depends on the forward operator and smoothness scale, rather than output pixel spacing. | An appropriate histology/assay link condition is unknown. This is a source lead, not a proved VirtualST rate result. |

All reading is selected, not complete scientific-core reading. Exact acquisition/cache identities and failed access are in inverse_sources.jsonl and the ignored receipts.

## 3. Irreducible versus modifiable limitations

For a tissue fine vector z and coarse aggregation A, Az=y leaves z+h observationally equivalent whenever Ah=0. Nonnegativity may bound h but usually does not remove all such alternatives. Image conditioning changes this question: a shared relation z_i=f(H_i) can be learned across varying bags if their morphology designs identify f. Public fine labels can directly anchor formerly unobserved directions. Therefore a per-slide nullspace is neither a universal H&E impossibility theorem nor proof that any fitted detail is true.

Write a fixed image basis Phi and coefficient beta, so expected fine captured mass is Phi beta and expected coarse mass is B beta=A Phi beta. The relevant learning nullspace is ker(B), not necessarily ker(A). Repeated diverse morphology bags may shrink it. If every bag contains equal quantities of morphology states +1 and -1, Phi_i=(1,t_i) and A averages those pairs, B's contrast column is zero. Models beta=(a,b) and (a,-b) yield identical coarse data even though every image visibly distinguishes t. More bags with the same composition do not identify b. A fine-labelled training support or sufficiently varied bag compositions changes the design; a larger network does not.

For ordinary squared aggregate loss,
    grad_beta L_C = B^T W_C(B beta-y_C).
If Bv=0, v^T grad L_C=0. Protecting only that exact-null direction is an alias. With a nonlinear predictor f_theta, B should become A J_theta only as a local tangent approximation. Parameter/feature changes rotate J and its subspaces; a spectral certificate from one iteration does not guarantee protection. The initial candidate fixes the feature map so its claims are exact for that finite class.

A second exact identity distinguishes weak aggregate training from pseudo-label smoothing. For one k-unit bag,
    k^-1 sum_i (f_i-ybar)^2
      = (fbar-ybar)^2 + k^-1 sum_i(f_i-fbar)^2
      = (fbar-ybar)^2 + (2k^2)^-1 sum_ij(f_i-f_j)^2.
Assigning the coarse mean to each fine unit penalizes genuine within-bag contrasts. Ordinary sum/mean MIL avoids that particular penalty; it still faces conditioning and finite-label/model-mismatch uncertainty.

## 4. Changed object and exact finite estimator

Primary capability: lower error of the conditional mean of **captured RNA on fixed native fine supports** in unseen patients, using the same public fine/coarse labels as competitors. H&E-only deployment uses image and declared support geometry. Target RNA is not input. Start with one assay/common panel and an anchored exposure contract; do not mix logCP10k, total biological molecules and captured-count mass.

Choose a frozen bounded nonnegative morphology basis phi(H,u) in R^d. It may be frozen encoder features transformed into a fixed nonnegative basis, trained inside development. Let phi sum to1 and beta_g>=0. This ensures a nonnegative mean without clipping and keeps observation linear:
    lambda_sg(u)=phi(H_s,u)^T beta_g;
    E[Y_sag|H_s]=[A_sa Phi_s beta_g]_a.
A includes true physical overlap/exposure weights before any nonlinear normalization. Incorrect segmentation, unknown capture, unanchored assay offsets or registration can invalidate this mean law. Bin/cell area and capture units must be explicit. Missing panel genes are masked, not zeros.

Let fine rows F_s=Q_s Phi_s correspond to actual fine supports. Coarse rows B_s=A_s Phi_s. Known/estimated training noise precisions W_C,s and W_F,s may be used for quasi-GLS; unbiased conditional mean is required, Gaussian counts are not. Patient-balanced geometry summaries avoid counting many nested spots as independent patients:
    C = mean_s B_s^T W_C,s B_s;
    G = mean_s F_s^T D_s F_s + eta I.
D defines the prespecified fine predictive metric. eta is a regularization floor; unsupported feature directions stay unsupported, not identified by eta. Everything is constructed from development images/labels/noise contracts. No target RNA is used.

Whiten the coarse operator relative to the fine target metric:
    T = G^-1/2 C G^-1/2 = U diag(rho_j) U^T.
A small rho_j means that a unit fine-prediction change along that morphology direction scarcely changes measured coarse means. This is **learning resolvability**, not a spatial optical resolution or biological uncertainty certificate.

First fit a fine-only nonnegative predictor beta_F. Set b_F=G^1/2 beta_F. For threshold tau, retain U_R={u_j:rho_j>=tau}. Learn a coarse residual update a, constrained so the final coefficient remains nonnegative:
    a_hat = argmin_a mean_s ||y_C,s-B_s[beta_F+G^-1/2 U_R a]||^2_W_C,s
                         + lambda ||a||^2;
    beta_hat=beta_F+G^-1/2 U_R a_hat >=0.
For an interior solution the closed form is
    a_hat=[U_R^T T U_R+lambda I]^-1
           U_R^T G^-1/2 mean_s B_s^T W_C,s(y_C,s-B_s beta_F).
If a nonnegativity boundary is active, solve the stated constrained quadratic objective; the unconstrained formula is not exact there. Fine low/near-null directions remain anchored by beta_F; supported directions borrow coarse information. A soft spectral filter is an eligible alternative, not an extra module.

This is a two-information inverse update/anchoring policy. It is not a new theorem or distribution. Generalized anisotropic Tikhonov can represent it, and becomes an essential comparator. Ordinary well-formulated mixed fine/coarse GLS may be equally good or better under a common correct mean model. The concrete hypothesis is that abundant coarse data contain enough task/observation mismatch and weakly observed fine directions that directional transfer beats a single globally chosen coarse-loss weight.

Algorithm: (1) freeze assay/support/image basis/panel and fine metric; (2) fit beta_F from available public fine labels; (3) construct sparse A, F, B and patient-balanced C,G; (4) form finite generalized spectral directions; (5) choose tau/lambda in a small patient-grouped development boundary; (6) fit constrained coarse residual update; (7) deploy Phi(H_new) beta_hat and aggregate to each requested support; (8) report fine native error and coarse guardrail, with transfer-disabled and full-transfer controls. No numerical algorithm was run here.

## 5. Revealing counterexample and risk boundary

Exact-null example: coarse pairs have t=+1,-1, true beta=(a,b) with a>|b|. Fine truth is a+b and a-b, coarse means are a. Fine labels identify b. Pseudo-label/within-bag smoothing suppresses b; selective inverse update retains it. **Ordinary exact sum-MIL plus the same fine labels also retains b**, so this example distinguishes harmful smoothing only, not the proposed method from its strongest baseline.

Near-null source-mismatch example: in whitened coordinates let one coarse-sensitive fine direction have information rho=epsilon^2. Let a fine-only unbiased estimate have mean b, while coarse supervision has mean b+d in that direction (d is a declared conditional-mean/observation mismatch, not assumed biological truth). A scalar-weight joint quadratic fit has expected coefficient
    b_joint = b + [alpha epsilon^2/(1+alpha epsilon^2)] d,
under normalized unit fine information. As alpha grows with abundant coarse data, its bias approaches d. A threshold excluding epsilon^2 preserves the fine-only expectation b. It may reduce squared bias while losing legitimate variance reduction. If d=0, that exclusion can be worse. This is an analytic model-mismatch counterexample, not an observed VirtualST result.

For a retained direction in the unconstrained fixed-design model with coarse noise variance proportional to rho, the residual inverse update has noise amplification proportional to
    rho/(rho+lambda)^2.
The filtering floor bounds that amplification; it does not remove anchor error or prove patient generalization. A hard cutoff wastes weak but real information if coarse data are correctly modelled and numerous. Fine labels may themselves be biased/noisy or lack that morphology direction; then anchoring protects an incorrect/unsupported quantity. No protection guarantee exists after free nonlinear encoder changes.

Failure regimes: morphology-invisible expression; absent fine examples for a null direction; coarse/fine assays with unknown calibration; fine labels too sparse to estimate G/beta_F; unknown support/exposure; real useful weak modes incorrectly discarded; strong common-mean conditions where ordinary GLS wins; shift in new-patient morphology basis; inability to separate systematic source bias from noisy fine references. Denser output remains a prediction until native measured fine accuracy is established.

## 6. Compact discriminating check and feasibility

Only a short method error check is proposed, no broad campaign. At identical frozen image features/panel/public labels, compare fine-only; conventional joint fine/coarse GLS/MIL with scalar weight; spectral/anisotropic Tikhonov; the residual selective update; coarse-mean pseudo-label training as a mechanism negative control. A modern MINT-feature+joint head and Pixel2Gene fine/count all-bin controls prevent an encoder/data explanation. Target-ST mode would additionally require XFuse/iStar/SpotZoomer/STARS under matched measured inputs.

A small existing public fine-RNA development source can supply native fine labels and deliberately pooled coarse counts to audit the exact operator first. Such pooling is a semisynthetic support stress, not evidence of real assay mismatch/cost savings. Public real coarse training data can then be added under a single-assay/calibration contract. Parent data packages establish leads; this package performed no new dataset access campaign or binary data acquisition.

The first falsifier is whether conventional mixed training actually harms or fails to improve true fine patterns relative to the same fine-only model, and whether error is concentrated in empirically weak observation directions. If no consequential gap survives scalar/spectral GLS and modern joint training, stop this candidate. If gains occur only against coarse pseudo-label smoothing, report a known correction rather than a major new inverse method. If no useful image-linked fine signal exists, stop the resolution claim. Fine independent RNA supports/held-out patients are required for eventual efficacy; no need for new wet-lab measurement.

A fixed basis yields d-by-d summaries rather than a per-pixel dense inverse and makes a rented-compute prototype plausible; actual d, memory/time, encoding/pretraining overlap and rental cost are unmeasured. Do not assert asymptotic speed or financial savings from symbolic dimensions.

## 7. Actual scope and access

24 actual fresh search-query strings in six four-query web batches; finite targeted search, not complete review. 16 registry rows:9 inherited/refreshed VirtualST lineages and7 newly selected mathematical lineages. Four new valid PDFs,6,668,172 bytes total; each below20MiB and owner below60MiB. Six download attempts: two initial failures (nonexistent spectral v2 404; OpenReview403), followed by lawful arXivv1 alternatives. Main/supplement selected-read distinctions retained; complete scientific-core reads0. No paper/full-text upload; lawful local scholarly access only. Existing cache reused without duplicate paper acquisition.

No arrays decoded, numerical science, simulations, tests, fits, new scientific implementation, installation, server work, bulk datasets, weights, external contact/publication/automation or core/Git mutation. Acquisition scripts and text extraction are source-processing/admin activity, not scientific code. Requested model settings are recorded, runtime unattested. The user retains final mainline selection.

The most defensible independent recommendation is to keep selective inverse transfer as a **narrow mathematical alternative with a strong conventional comparator**, and to avoid an unsupported claim that coarse consistency or generalized-eigenvalue novelty alone establishes effective resolution. It can be combined with a response construction only if they address the same defined fine-support correctness problem; stacking them without a shared falsifier is unwarranted.

