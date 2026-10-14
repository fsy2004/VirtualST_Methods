# Divergent method discovery: comparative problem and mathematical construction

2026-10-12. D155/D156. A finite source-bound design review, not an algorithm selection, scientific result or publication claim. Public existing data and rented computation; no new molecular measurement. The user explicitly asks for divergence and mathematical method improvement before extensive validation. Earlier source-bound D154 recommendation remains frozen history and receives no inherited priority. Final scientific mainline belongs to the user.

## Proposed outcome

The strongest current **problem** is learning gene-specific spatial variation that reliably transfers across patients and, where legal gene priors support it, genes. Recommend this as the next method-investigation priority because its deficit is directly documented even in recent gene-prior models, whereas several rival directions currently have sharper mathematical structure but weaker evidence that their structural restriction causes the dominant prediction error. This is a comparative judgment from the bounded reading, not a proof that it is globally the best direction.

The proposed mathematical **method option** is to learn the transfer geometry of deployed image-gene conditional means through disjoint-patient spatial-response training episodes. Independent review identified two substantive repairs to the initial conditional-response package: its global gauge misses section-specific gene baselines, and its fixed-margin conditional law is not generally a proper score for captured-count means. The primary integrated construction therefore uses a mean-compatible full quasi-score, a section-specific H&E-only response gauge, and a response objective on the same deployed count-mean predictor. Conditional interaction likelihood remains an assumption-dependent alternative, not the default mean target. A same-capacity nonlinear query predictor with the same episodic objective is an essential strong treatment; simpler effective estimators remain eligible.

The strongest alternative **construction** is budgeted adaptive expression-field refinement: it changes which expensive image information is acquired computationally and provides an explicit expression-risk objective. It has weaker direct evidence that removable full WSI cost is the project's binding problem. Two other serious alternative problems are allocating representation capacity to morphology-predictable expression and avoiding harmful coarse-to-fine transfer; their present estimators are much closer to established PRRR/PLN or generalized spectral regularization. Joint count-process consistency and generic cross-platform alignment currently have less direct linkage to the mean-prediction deficit. None is rejected merely because previous authors worked on it.

## 1. Six directions compared on one standard

| Direction / primary useful capability | What is documented | Concrete modifiable mathematics | Strongest direct treatment / key caution | Current disposition |
|---|---|---|---|---|
| D-RESPONSE: spatial accuracy and response transfer | Chen/Hicks v2 separates abundance gains from selective spatial gains; GeneQuery has weak cold-gene/cross-tissue author PCC; DeepSpot-M shows some positive spatial transfer | Learn image-gene transfer geometry with a proper full mean score and held-patient spatial-response episodes; use the same captured-mean predictor in training and deployment | DeepSpot-M already context-conditions gene queries; COAST differential supervision; centered/PCC losses already exist. Nonlinear direct query and conditional-response MLP are strong rivals | Preferred problem for next investigation; repaired mean-compatible geometry remains a proposed mechanism, not accepted novelty or efficacy |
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

## 3. Concrete preferred method option: response geometry with a mean-compatible learner

This integrated design corrects the frozen initial operator/draft construction; those original files remain unchanged as provenance. Known mathematics is attributed as a foundation. There is no new theorem or demonstrated gain.

### 3.1 Estimand, legal information and the section-specific gauge

Predict m_pig=E[Y_pig|legal H&E and gene information] for native **captured counts** under a declared assay/support distribution. Index p denotes one paired slide/section observation episode; sections from the same patient remain grouped together for fitting and held-patient episodes. Target-patient RNA, observed target library totals, RNA-derived contexts and free target intercept refits are not inference inputs. Absolute biological RNA and unknown gene-by-location capture are not identified.

Let c_p be a legal whole-section H&E summary and x_pi a local/context representation containing that same legal global context. Fix a deterministic H&E-only whole-tissue reference rule H0_p and a fixed gene-prior reference G0 before fitting. They depend on the full deployment image domain, never on a requested ROI, query panel or target RNA. Finite predetermined image anchors can implement H0_p; their extraction/averaging cost is charged.

For an underlying image-gene function f, define

    C_p f(x,q)=f(x,q)-E_X~H0_p f(X,q)-E_Q~G0 f(x,Q)
                        +E_X,Q f(X,Q).

Reference image queries carry c_p. This selects a section-specific response convention and removes within-section row/column additions. A within-section rectangle L_r satisfies L_r C_p=L_r. With each query augmented by its legal whole-image reference, C_p is a fixed linear evaluation functional; C_p C_p' applied to a PSD kernel remains PSD even when references differ across sections. This is conventional functional-kernel algebra.

The gauge is a convention, not identification from sparse labels. Missing-panel connectivity, degenerate margins, unobserved morphology and cold genes can leave unsupported directions. Different genes with indistinguishable legal priors cannot acquire distinct responses by naming a kernel. Fixing G0 preserves query-panel invariance; fixing the whole-image reference rule preserves predictions when only the requested ROI changes.

### 3.2 Learn context-dependent sharing

Use fixed lawful image/gene encoders and bounded training-only projections phi,psi. Learn

    z_A,k(x,q)=phi(x)^T A_k psi(q),
    kappa_A((x,q),(x',q'))
       = exp[-||z_A(x,q)-z_A(x',q')||^2/(2 tau^2)].

This standard PSD construction permits different response-sharing neighborhoods for the same genes in different image contexts. Norm/lengthscale constraints remove scale tradeoffs; rotations are not unique biological mechanisms. A linear tensor version collapses to a bilinear mean under a learned regularizer. The nonlinear version changes that exact mean class, but deep kernels, input-dependent coregionalization and same-capacity MLPs are strong rivals.

With training-only inducing queries, form Nyström features b_A and section-centered features b_C,p=C_p b_A. Write one deployed predictor:

    eta_pig = o_pig + u(x_pi,c_p)^T alpha
                       + w(c_p,q_g)^T gamma + b_C,p(x_pi,q_g)^T beta,
    mhat_pig = exp(eta_pig).

u contains legal local/global row features; w contains legal section-gene features, for example fixed global-image/gene-prior products. These baseline features are fixed during the inner fit and use no free target identity or target-RNA intercept. The section-gene term is constant across locations within p and can recover image-predictable section-specific gene abundance. The baseline is ordinary regression, not the new contribution. o is permitted only when genuinely known at deployment; otherwise zero defines the assay-specific captured-count target.

The same mhat is used for all training response scores and inference. No independent difference head is fitted. S=C_p b_A beta selects the log-rate interaction convention. Rectangles of eta equal L_r S+L_r o. This equality concerns **log-rate odds**; calibration changes can alter raw count spatial differences, which are explicitly handled by the mean branch below.

### 3.3 A proper full mean score and a concrete inner algorithm

For fixed A and fixed baseline features, concatenate theta=(alpha,gamma,beta) and t_j(A) for each actually measured native entry j. Fit

    theta*_e(A) = argmin_theta
       sum_j in support_e w_j [exp(t_j^T theta+o_j)-Y_j(t_j^T theta+o_j)]
       + lambda/2 ||theta||^2.

Weights and measured-panel/inclusion masks are fixed from legal inputs independently of the scored support outcomes, or fitted in an independent patient boundary; outcome-dependent count filtering does not inherit the mean-score claim. Nonnegative patient weights prevent spot-rich patients alone defining the target distribution. Missing genes are not zeros. This Poisson **mean quasi-score** is proper for positive conditional means regardless of independent-Poisson sampling: its population excess at a proposed rate m relative to the true mean m* is m-m*-m* log(m/m*), nonnegative. Regularization and model misspecification still introduce approximation/bias; the claim is about the underlying score, not universal finite-sample recovery.

At fixed geometry and positive ridge,

    grad J = sum_j w_j (mhat_j-Y_j)t_j + lambda theta,
    Hessian J = sum_j w_j mhat_j t_j t_j^T + lambda I.

Thus the inner objective is strongly convex in the finite coefficients. Damped Newton or Newton-CG with line search gives a concrete fitting procedure; no numerical solver was executed. If baseline features are freely nonlinear/trainable inside this inner solve, this convexity claim no longer applies. Keep their learned projection in the outer geometry or use the explicitly fixed-feature version.

### 3.4 Train the geometry on transferred spatial means

Each method-training episode has support patients and disjoint query patients. Gene withholding may additionally be imposed, but it does not replace patient separation. All episode query labels are method-training material. For measured gene g and two native locations i,j in a query section, define

    d_hat = mhat_pig - mhat_pjg,
    d_Y = Y_pig - Y_pjg,
    L_response = sum_(p,i,j,g) omega_(pijg) (d_hat-d_Y)^2.

For a predictor fitted on disjoint patients and finite second moments,

    E[(d_hat-d_Y)^2 | legal query H&E, fitted predictor]
      = [d_hat-(m_pig-m_pjg)]^2 + Var(Y_pig-Y_pjg | that information).

No independent-gene, independent-spot or Poisson count law is needed for this identity; independent patient/source roles remain assumptions. Spatial count covariance contributes to the constant noise term. If the fitting boundary shares query-patient molecular noise, the claimed conditional-mean target can change. Fixed query weights or weights fitted only on support patients preserve the intended target. Uniform complete pair weights reduce to centered MSE, an established identity; the proposed change is learning the nonlinear transfer geometry through this objective, not renaming centered loss.

Choose A by minimizing this query response score plus a declared nonnegative full-mean guard score and geometry regularization after the support inner fit. Differentiate through the converged inner Hessian:

    d theta*/d A = -Hessian^-1 partial_A grad_theta J.

Retain derivatives of kernel, projection, inducing/reference features. Fixed image/G0 reference rules remain unchanged. This is standard bilevel/implicit-differentiation mathematics. It explicitly asks which legal image-gene neighborhood transports native spatial mean changes to another patient, while maintaining a complete count-mean predictor.

After geometry learning, refit the complete mean coefficients on the declared fitting material and deploy that same predictor. Do not add a separate postfit calibration while claiming it preserves raw response. This mean branch deliberately gives up the initial conditional-only nuisance-isolation claim: abundance and interaction can influence geometry through the full mean score. Its target is observed conditional mean/response, not isolated biology. A same-feature nonlinear count query and a same-capacity MLP with identical episodic scores are mandatory strong alternatives. A method gain cannot be credited to geometry merely because the other objective differs.

### 3.5 Conditional interaction branch: legitimate only under its count-law contract

Under independent Poisson means a_pi b_pg exp(S_pig+o_pig), conditioning both 2x2 table margins yields the standard Fisher noncentral hypergeometric law

    P(T=t | margins,delta) proportional to
      choose(C_g,t) choose(C_h,R_i-t) exp(t delta),
    delta=L_r S+L_r o,
    max(0,R_i-C_h) <= t <= min(R_i,C_g).

The score/curvature are E_delta[T]-T and Var_delta[T]. Separable global/row-shared random exposures may cancel. Overlapping rectangles form a composite objective, not independent observations. The original conditional meta-kernel plus frozen-response calibration is an eligible alternative when this conditional-law contract is justified; section-specific C_p and b(c_p,q_g) repair its missing baseline. Only log-odds rectangles are preserved by additive log calibration.

It is not generally a proper score for odds of captured means under cell-by-gene noise. A static counterexample has diagonal cells independently Gamma(1,rate1)-Poisson and off-diagonal cells Poisson(1). All four means are1. Conditional on every row/column margin being1, diagonal-table probability divided by off-diagonal-table probability is1/4. Fisher's optimal delta is log(1/4), although the mean log odds is0. This exact algebra motivates the primary full-mean branch; no experiment is needed to expose the mismatch. Genuine conditional association, captured-mean association and biological state are separate objects.

### 3.6 Cost and boundaries

For J measured support entries and D finite coefficients, a dense Newton step costs O(JD^2+D^3) and O(JD+D^2) storage; CG can use Hessian-vector products. Kernel/reference construction and global H&E summaries add actual work. Full gene/location output still involves NG, and Nyström evaluation adds M per query. Charge the section-reference averaging and baseline features; a small head is not automatically a cheap WSI pipeline.

The construction is public-data compatible without new measurements and may start with a fixed native single assay/common panel. It remains untested. Its foundations are GLM quasi-scores, nonlinear learned kernels, linear-functional gauges and bilevel learning. A mathematical novelty claim is neither required nor established. Useful prediction gain and substantive task contribution remain separate prospective obligations.

## 4. What would make alternatives better

D-PREDICTIVE-SPACE should replace the preferred mechanism if RNA-activation/reconstruction supervision demonstrably allocates rank to image-invisible variation and a predictive/private count construction beats ordinary supervised reduced-rank query regression. Law of total covariance separates Cov(E[Y|H]) from E[Cov(Y|H)]; a large RNA variance need not be predictable. This identity suggests a useful objective, but nonlinear-image Poisson-lognormal regression and PRRR already contain much of the model. No claim of a new distribution is needed or available.

D-INVERSE should lead if mixed coarse training demonstrably damages fine-supported weak modes under known support/noise/source mismatch, and a selective transfer estimator has a concrete difference from ordinary mixed GLS and anisotropic Tikhonov. Native8um public labels can anchor fine detail without a new assay. A denser prediction grid is insufficient, and no theory identifies unseen fine allocations from identical coarse observation columns.

D-COMPUTE should lead if full-pipeline encoding/IO is the binding bottleneck and its learned molecular-detail refinement policy changes that cost while preserving useful native prediction. The completed package specifies an orthogonal spatial field with fixed coarse coefficients and optional detail blocks b_v. For native observed coefficient D_v, the gain target is

    rtilde_v=2 <D_v,b_v>_A-||b_v||_A^2.

For a predictor fitted independently of that target and E[Y|I]=m(I), this estimates correctable mean-field squared-risk reduction conditional on cheap context. It requires no independent-Poisson noise assumption. Raw coefficient energy would also prioritize unpredictable/noisy detail. An ancestor-closed tree knapsack selects refinements maximizing predicted gains under an actual encoding budget. Orthogonality and selection-independent block predictors are necessary for additive optimization; clipping/joint attention/count likelihood can break the exact policy interpretation. Scout, DP and fragmented IO are charged. This is a concrete task-specific estimator using established components, not a demonstrated new theorem or cost advantage. Thumbnail-invisible hotspots and widespread useful detail can force nearly exhaustive inspection; dense NG export remains unavoidable under a dense-output contract.

For the exact gain claim, first fit and freeze coarse/detail branch predictors on a patient group A, then form E3 labels and fit the scout on disjoint patients B, and deploy those same frozen branch predictors. The sufficient condition is E[<D_v-theta_v,b_v>_A | cheap context]=0 under the declared conditional-mean and patient-independence contract. Being merely absent from the current label is insufficient if shared patient noise entered the fit. Out-of-fold labels target their particular predictor versions; a final branch refit changes that target. A refitted/ensemble version therefore requires a justified new outcome-independent risk-label/scout construction or an explicit approximation claim. Predictor hashes/roles form part of the algorithm, not a separate validation campaign.

The efficiency package additionally derives a sharp direct control: under independent prior pairing and ordinary conditional flow matching, an optimal instantaneous velocity followed by one Euler step gives the conditional latent mean rather than the conditional law. MeanFlow/iMF already supplies average-velocity correction. A nonlinear decoder's value at the latent mean need not equal the gene mean, but correcting the latent law does not make one sample a Bayes point predictor. MoLF's actual reconstruction/load-balancing losses can change the optimum; no observed collapse is asserted. Retain direct expression-mean regression and average-velocity transfer rather than pitching generic one-step sampling as a new route.

D-COUNT-MEASURE should lead for an application requiring joint gene/region count behavior or evidence that joint training improves mean prediction. A valid gamma-Cox law already gives support projectivity and covariance, but identical correct marginal means can coexist with different joint laws; joint correctness alone cannot lower mean MSE.

D-SOURCE-OBSERVATION should lead if assay/source bias is identifiable through known observation metadata and overlap, with a corrective learner beyond ordinary source conditioning. Marginal feature invariance cannot reconstruct an unobserved target response sign when sources have identical image distributions and opposite expression responses.

## 5. Past project accumulation that remains useful

Reuse audited patient/source identifiers, native support/observation contracts, training-only transforms, deployment-input controls, simple/direct estimators, experiment provenance and informative negative results. The195-path asset audit routes these parts. Refactor only after the selected method/data contract; do not inherit old transformed labels or old experiment gates as native-count truth.

Old A1-A3/N3 families and D145/RelativeV2 failures are frozen evidence, not active runners or permissions. D145's37 accepted fits did not pass the prior utility comparison; RelativeV2's positive mean did not remove patient-specific harms. These negatives argue for a changed learning problem/estimator rather than extending the old parameter menu. The completed1248-file/17,871,830-byte cleanup remains recorded; no further deletion is performed in this phase. Raw inputs, canonical source bytes and adverse evidence stay intact.

## 6. Minimum correctness checks, not a validation campaign

The design-level checks are: section-gauge and log-odds identities; proper mean score/strongly convex fixed-feature inner fit; donor-separated raw response score; PSD/query-reference construction; and explicit count-law/information-limit counterexamples. The source-bound symbolic examples establish those limited mathematical properties. They do not establish model novelty or scientific efficacy.

One later small public-data comparison should distinguish same-encoder ordinary count query, tied/centered response treatment, bilinear/nonlinear kernel and same-capacity episodic MLP under the same proper-mean and response scores, while retaining absolute/common-mode error. The conditional-law branch is a separate declared-assumption control. This is a short discriminating method check, not an immediate broad benchmark/calibration/confirmation campaign. It requires a finite prospective scientific/resource protocol; no numerical work is executed or released here.

Informative failure regimes include uninformative count margins, image/prior-indistinguishable genes, image-invisible RNA states, nonfactorable capture, misspecified conditional law, source calibration shifts and joint queries far outside training support. If a simpler model explains the gain, use that result and revise attribution. The user may select a better alternative from the comparison; no model is locked by this report.

## Independent design correction record

The frozen v001 draft and all seven source packages are retained. Independent review prompted section-specific H&E-only centering/global-gene calibration and a change from conditional-law supervision to a primary mean-compatible estimator. The counterexample, proper-score algebra and raw/log-response distinction are design corrections, not scientific validation. The exact critic findings/responses and one final source-bound consistency check are linked in the accompanying JSON. Mainline remains unselected by the user.
