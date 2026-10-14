# Divergent method discovery: comparative problem and mathematical construction

2026-10-12. D155/D156. A finite source-bound design review, not an algorithm selection, scientific result or publication claim. Public existing data and rented computation; no new molecular measurement. The user explicitly asks for divergence and mathematical method improvement before extensive validation. Earlier source-bound D154 recommendation remains frozen history and receives no inherited priority. Final scientific mainline belongs to the user.

## Proposed outcome

The strongest current **problem** is learning gene-specific spatial variation that reliably transfers across patients and, where legal gene priors support it, genes. Recommend this as the next method-investigation priority because its deficit is directly documented even in recent gene-prior models, whereas several rival directions currently have sharper mathematical structure but weaker evidence that their structural restriction causes the dominant prediction error. This is a comparative judgment from the bounded reading, not a proof that it is globally the best direction.

The proposed mathematical **method option** is to learn the transfer geometry of deployed image-gene responses from native observed interactions, rather than inherit gene similarity from global abundance or supervise an independent difference head. The operator package supplies a concrete nonlinear conditional-response kernel with episode-based geometry learning and frozen-response additive calibration. It is not the only admissible implementation of the problem. A same-capacity nonlinear query predictor with the same response objective is an essential strong direct treatment. If that simpler estimator works as well, retain it and attribute the gain appropriately.

The strongest alternative **construction** is budgeted adaptive expression-field refinement: it changes which expensive image information is acquired computationally and provides an explicit expression-risk objective. It has weaker direct evidence that removable full WSI cost is the project's binding problem. Two other serious alternative problems are allocating representation capacity to morphology-predictable expression and avoiding harmful coarse-to-fine transfer; their present estimators are much closer to established PRRR/PLN or generalized spectral regularization. Joint count-process consistency and generic cross-platform alignment currently have less direct linkage to the mean-prediction deficit. None is rejected merely because previous authors worked on it.

## 1. Six directions compared on one standard

| Direction / primary useful capability | What is documented | Concrete modifiable mathematics | Strongest direct treatment / key caution | Current disposition |
|---|---|---|---|---|
| D-RESPONSE: spatial accuracy and response transfer | Chen/Hicks v2 separates abundance gains from selective spatial gains; GeneQuery has weak cold-gene/cross-tissue author PCC; DeepSpot-M shows some positive spatial transfer | Learn image-gene response similarity from paired count-supported interactions and held-patient/gene training episodes; use the same response in training and deployment | DeepSpot-M already context-conditions gene queries; COAST differential supervision; centered/PCC losses already exist. Nonlinear direct query and conditional-response MLP are strong rivals | Preferred problem for next investigation; kernel geometry remains a proposed mechanism, not accepted novelty or efficacy |
| D-PREDICTIVE-SPACE: useful accuracy per latent rank and paired sample | Fixed program/retrieval restrictions are exact where applicable; program-diffusion prediction .054 vs NNLS oracle .184 indicates a large activation-learning gap; GenST already learns nonlinear multimodal codes | Separate predictable conditional mean from RNA-private variation; choose predictive capacity through deployed image-only loss rather than total RNA variance | Task-driven dictionary learning, count reduced-rank regression and covariate Poisson-lognormal PCA already provide much of the construction. Convex-hull escape alone is insufficient | Serious alternative for models that force RNA reconstruction/activation targets; broad causal deficit not yet identified |
| D-INVERSE: fine-support accuracy from mixed coarse/fine public supervision | Coarse operators do not uniquely determine fine fields; source fine agreement is limited in sCellST; MINT/Pixel2Gene/Morpho-FM already use strong fine/coarse/field treatments | Analyze support observation spectrum in a morphology-function basis; transfer stable coarse components and conservatively preserve fine-supported weak components under mismatch | Exact null directions already receive zero gradient in ordinary fixed-feature sum/MIL. Null projection alone is an alias. Mixed GLS/spectral Tikhonov and ordinary weighted fine/coarse learning are strong direct treatments | Serious alternative if near-null source/observation bias or explicit smoothing harms real fine response; that cause remains unmeasured |
| D-COMPUTE: lower full pipeline computation at fixed useful quality | HiST's reported downstream speed uses precomputed embeddings; MoLF/DriftST already give one-step output. Adjacent PathCTM prices full image selection/encoding; project encoder dominance remains unmeasured | Adaptive orthogonal expression field; cross-fitted correctable expression-risk supervision; ancestor-closed tree budget inference; charge selected patches/tiles, scout, solver and output | Generic wavelet/early-exit/adaptive sampling/tree optimization already exist. Cheap image signals may miss useful fine detail. Dense NG export still costs at least its output size | Strong distinct alternative construction; full-cost bottleneck, scout reliability and useful quality/cost gain remain prospective |
| D-COUNT-MEASURE: coherent native count/support laws | Fixed-shape NB cannot be extended arbitrarily across independent supports; XFuse already has additive NB shapes and latent coupling | One multigene gamma-Cox measure with image-conditioned factors, native support likelihood and shared pairing uncertainty | Levy-Cox, NB/PFA and pciSeq are established. Correct joint covariance need not improve per-gene mean MSE; nonnegative factors exclude negative absolute covariance | Stochastic foundation/conditional alternative, not the leading mean-accuracy repair |
| D-SOURCE-OBSERVATION: useful source/platform transfer | STP-Bench documents negative pooling within its benchmark; other models report positive cross-source/platform transfer | Native assay/support/panel observation heads and response-aware source learning rather than forced marginal feature alignment | Ordinary source conditioning, multihead/masked count regression, mixture models and DRO; unknown context-dependent capture and arbitrary label shift are not identifiable from H&E | Important problem but current corrective method insufficiently identified; retain in broad map |

This comparison is not a numerical score and does not impose a survivor quota. A structural deficiency is not automatically a dominant empirical cause. A familiar mathematical foundation is not automatically an exact alias. Each direction needs a changed estimator/learning behavior plus useful effect; neither obligation substitutes for the other.

The earlier adjacent-technology package remains relevant without reopening its old molecular-acquisition proposal. Virtual staining/protein generation suggests task-specific support, pairing and joint-marker objectives, but its geometry assumptions do not establish that H&E determines RNA. Virtual-cell models suggest useful conditional distribution/set learning, but their RNA prompts are additional information and cannot be borrowed as H&E-only inputs. CellOT's distributional success does not identify each cell's true trajectory; similarly, an expression distribution with permuted tissue locations can look realistic while failing spatial prediction. AQuA-style failure detection and calibrated-metric audits are useful checks, not substitutes for a better estimator. These source-bound lessons support the changed observation/response target and adaptive compute comparison; they do not justify another generic generative module. Detailed original reads/depths are frozen in literature/direction_discovery_20261012/adjacent_synthesis.md and adjacent_sources.jsonl.

## 2. Why response transfer currently leads

The [gene-prior audit v2](https://www.biorxiv.org/content/10.64898/2026.09.15.751768v2.full) reports much broader mean-expression transfer than spatial-pattern transfer, while preserving high-variance and DeepSpot-M positive findings. Its decoder already uses MSE plus a gene-correlation term. Thus the open problem survives both modern priors and a simple correlation objective. This selected indexed primary reading is not a whole-manuscript reproduction; all original versions/access limits remain in the source ledger.

For a fixed gene, the exact decomposition

    mean_i (yhat_ig-y_ig)^2
      = (mean_i yhat_ig - mean_i y_ig)^2
        + mean_i [(yhat_ig-mean_i yhat_ig)-(y_ig-mean_i y_ig)]^2

explains how abundance improvements can dominate overall MSE. It does not prove MSE is inherently wrong. Uniform all-pair squared loss equals a centered-error objective up to scale; that identity is not a new method. The desired contribution concerns response transport and the geometry/noise through which it is learned.

[DeepSpot-M](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full) already has morphology-conditioned cross-attention, modality routing, masked genes and gene-dependent output vectors. The construction must improve learning/transfer under finite paired supervision, not claim that existing networks cannot express the interaction. [COAST](https://papers.miccai.org/miccai-2026/0178-Paper5249.html) reports improved author PCC with differential training, but its deployed absolute head and supervised differential head need not match. Tying them is an ordinary direct correction. This positive evidence makes response learning plausible, while preventing a false novelty claim for simply adding differences.

The alternative representations have valuable mathematics, but current evidence is narrower. A fixed reference cone can be restrictive; nevertheless changing the basis cannot fix image information that was never predictive. Program-space diffusion's oracle gap warns against assuming basis restriction is the main error. Nonlinear GenST already escapes a fixed convex hull. Similarly, a coarse operator's exact null space is a fundamental information limit; ordinary correctly specified sum supervision does not inject gradient there. A selective inverse method must address a real near-null/noise/source/regularization conflict beyond that identity. Adaptive computation may matter, but faster latent generation alone is not full WSI savings.

## 3. Concrete preferred method option

### 3.1 Estimand and information

Start with a declared single-assay/native-support **expected captured-count** target. For patient p, H&E/context features x_pi and lawful fixed gene priors q_g are deployment inputs. Y_pig are training native counts for actually measured genes. Missing genes are absent observations, not zeros. Target-patient RNA, library totals, nuisance refits and RNA-derived contexts are unavailable in strict H&E inference. Native captured counts are not absolute intracellular RNA.

Write the working mean law as

    log lambda_pig = a_pi + b_pg + S(x_pi,q_g) + o_pig.

Row and column terms may mix measurement and biology. A rectangle r=(p;i,j;g,h) defines

    L_r S = S(x_i,q_g)-S(x_j,q_g)-S(x_i,q_h)+S(x_j,q_h).

It is a relative gene-spatial interaction, not all biological variation. Common-mode spatial change and gene abundance are intentionally outside this response object. Unknown nonseparable gene-by-location detection does not cancel.

Under independent Poisson counts, conditional on both 2x2 table margins,

    P(T=t | margins,delta) proportional to
      choose(C_g,t) choose(C_h,R_i-t) exp(t delta),
    delta=L_r S+L_r o,
    max(0,R_i-C_h) <= t <= min(R_i,C_g).

This Fisher noncentral hypergeometric law is established statistical transfer. The negative-log-likelihood score is E_delta[T]-T and curvature Var_delta[T]. Singleton margins give no response information. It directly models count-supported interaction without arbitrary log pseudocounts. Global/row-shared random exposures can cancel; cell-by-gene NB/private program noise generally does not. Native biological heterogeneity can invalidate the working law. Overlapping rectangles are a composite objective, never independent patients or calibrated uncertainty.

### 3.2 Learn a task-specific transfer geometry

Learn a small joint image-gene embedding

    z_A,k(x,q)=phi(x)^T A_k psi(q),
    kappa_A((x,q),(x',q'))
      = exp[-||z_A(x,q)-z_A(x',q')||^2/(2 tau^2)].

With frozen strong encoders and bounded low-dimensional projections, the metric can express different gene-sharing neighborhoods in different morphological contexts. The kernel is PSD by ordinary Gaussian composition. Norm/lengthscale constraints remove scale tradeoffs; latent metric coordinates are not unique biological mechanisms.

Fix training image/gene reference distributions and double-center the response convention. Applying rectangle functionals to both kernel arguments gives a PSD response kernel K_rs=L_r L_s kappa with16 signed evaluations. This is standard functional-kernel mathematics. A linear tensor kernel collapses to a bilinear mean and can suffer a rank-one metric degeneracy; it is not a sufficient new method. Nonlinear joint geometry avoids that exact bilinear identity, but broader deep kernels and MLPs remain rivals.

In a training-only Nyström feature basis b_C, set S(x,q)=b_C(x,q)^T beta, v_r=L_r b_C. Fit

    beta*(A) = argmin_beta sum_r w_r ell_r(v_r^T beta+L_r o)
                            + lambda/2 ||beta||^2.

For fixed geometry and positive ridge, the Hessian is

    sum_r w_r Var_delta(T_r) v_r v_r^T + lambda I.

This gives a concrete damped Newton/CG inner algorithm. Learn A through held-patient/gene-block **training episodes**, optimizing query interaction likelihood after the support fit, with implicit differentiation through the converged inner solution. Query labels here are method-training labels, not untouched validation. Retain derivatives of learned inducing/reference features. This replaces raw-label alignment with learning how responses transfer to legally unobserved training blocks.

### 3.3 One response is deployed; abundance calibration cannot rewrite it

After Stage1, refit then freeze the response coefficients, image/gene features, geometry and reference gauge. Fit only additive calibration:

    lambdahat_ig=exp[o_ig+ahat(x_i)+bhat(q_g)+Shat(x_i,q_g)].

Absolute regression can estimate a,b. It must not update any object in S if the separation claim is retained. Because the link is exponential and calibration is additive in log rate, all deployed rectangles equal the trained response. Softplus after summing scores would break this property. Fixed references make gene outputs independent of what other genes a user requests. No target RNA calibration is performed.

This does not guarantee source-invariant absolute counts. New-source calibration shifts remain a limitation. It does not identify biological capture or certify whole-transcriptome spatial accuracy. It defines an executable estimator, not an achieved new paradigm.

### 3.4 Algorithm and real computational boundary

1. Use native measured count/support/panel contracts and legal fixed H&E/gene priors. Construct informative observed rectangles with declared composite weighting, normalized within patient.
2. Fix finite inducing/reference sets and episode roles. Solve the regularized response fit per support episode; train joint geometry on held training patient/gene query likelihood.
3. Refit and freeze Stage1 response. Fit additive reference-assay calibration without gradients into Stage1.
4. Query selected genes/locations from H&E only; chunk output and preserve reference/observation contracts.

A dense inner solve costs O(R M^2+M^3) per iteration, with O(RM+M^2) storage. Joint embedding and full field inference still involve NG, and kernel inference adds M per query. This is not an efficiency winner by naming a small head. Gene priors and informative count rectangles may be costly or unavailable. Strong cached encoders can make a small investigation feasible with rented computation; exact resource use remains unmeasured.

## 4. What would make alternatives better

D-PREDICTIVE-SPACE should replace the preferred mechanism if RNA-activation/reconstruction supervision demonstrably allocates rank to image-invisible variation and a predictive/private count construction beats ordinary supervised reduced-rank query regression. Law of total covariance separates Cov(E[Y|H]) from E[Cov(Y|H)]; a large RNA variance need not be predictable. This identity suggests a useful objective, but nonlinear-image Poisson-lognormal regression and PRRR already contain much of the model. No claim of a new distribution is needed or available.

D-INVERSE should lead if mixed coarse training demonstrably damages fine-supported weak modes under known support/noise/source mismatch, and a selective transfer estimator has a concrete difference from ordinary mixed GLS and anisotropic Tikhonov. Native8um public labels can anchor fine detail without a new assay. A denser prediction grid is insufficient, and no theory identifies unseen fine allocations from identical coarse observation columns.

D-COMPUTE should lead if full-pipeline encoding/IO is the binding bottleneck and its learned molecular-detail refinement policy changes that cost while preserving useful native prediction. The completed package specifies an orthogonal spatial field with fixed coarse coefficients and optional detail blocks b_v. For native observed coefficient D_v, the gain target is

    rtilde_v=2 <D_v,b_v>_A-||b_v||_A^2.

For a predictor fitted independently of that target and E[Y|I]=m(I), this estimates correctable mean-field squared-risk reduction conditional on cheap context. It requires no independent-Poisson noise assumption. Raw coefficient energy would also prioritize unpredictable/noisy detail. An ancestor-closed tree knapsack selects refinements maximizing predicted gains under an actual encoding budget. Orthogonality and selection-independent block predictors are necessary for additive optimization; clipping/joint attention/count likelihood can break the exact policy interpretation. Scout, DP and fragmented IO are charged. This is a concrete task-specific estimator using established components, not a demonstrated new theorem or cost advantage. Thumbnail-invisible hotspots and widespread useful detail can force nearly exhaustive inspection; dense NG export remains unavoidable under a dense-output contract.

The efficiency package additionally derives a sharp direct control: under independent prior pairing and ordinary conditional flow matching, an optimal instantaneous velocity followed by one Euler step gives the conditional latent mean rather than the conditional law. MeanFlow/iMF already supplies average-velocity correction. A nonlinear decoder's value at the latent mean need not equal the gene mean, but correcting the latent law does not make one sample a Bayes point predictor. MoLF's actual reconstruction/load-balancing losses can change the optimum; no observed collapse is asserted. Retain direct expression-mean regression and average-velocity transfer rather than pitching generic one-step sampling as a new route.

D-COUNT-MEASURE should lead for an application requiring joint gene/region count behavior or evidence that joint training improves mean prediction. A valid gamma-Cox law already gives support projectivity and covariance, but identical correct marginal means can coexist with different joint laws; joint correctness alone cannot lower mean MSE.

D-SOURCE-OBSERVATION should lead if assay/source bias is identifiable through known observation metadata and overlap, with a corrective learner beyond ordinary source conditioning. Marginal feature invariance cannot reconstruct an unobserved target response sign when sources have identical image distributions and opposite expression responses.

## 5. Past project accumulation that remains useful

Reuse audited patient/source identifiers, native support/observation contracts, training-only transforms, deployment-input controls, simple/direct estimators, experiment provenance and informative negative results. The195-path asset audit routes these parts. Refactor only after the selected method/data contract; do not inherit old transformed labels or old experiment gates as native-count truth.

Old A1-A3/N3 families and D145/RelativeV2 failures are frozen evidence, not active runners or permissions. D145's37 accepted fits did not pass the prior utility comparison; RelativeV2's positive mean did not remove patient-specific harms. These negatives argue for a changed learning problem/estimator rather than extending the old parameter menu. The completed1248-file/17,871,830-byte cleanup remains recorded; no further deletion is performed in this phase. Raw inputs, canonical source bytes and adverse evidence stay intact.

## 6. Minimum correctness checks, not a validation campaign

The design-level checks are: nuisance cancellation and count-law support; PSD/functional construction and fixed query gauge; deployed-response equality under the actual calibration link; and explicit failure examples. The source-bound symbolic examples establish those limited mathematical properties. They do not establish model novelty or scientific efficacy.

One later small public-data comparison should distinguish the same-encoder ordinary count query, tied/centered response treatment, conditional bilinear/MLP and learned geometry while retaining absolute/common-mode error. This is a short discriminating method check, not an immediate broad benchmark/calibration/confirmation campaign. It requires a finite prospective scientific/resource protocol; no numerical work is executed or released here.

Informative failure regimes include uninformative count margins, image/prior-indistinguishable genes, image-invisible RNA states, nonfactorable capture, misspecified conditional law, source calibration shifts and joint queries far outside training support. If a simpler model explains the gain, use that result and revise attribution. The user may select a better alternative from the comparison; no model is locked by this report.
