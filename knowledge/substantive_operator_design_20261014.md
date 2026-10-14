# Full-image native-score spectral operator

2026-10-14. **Construct a complete conditional count estimator, rather than another potential-strength repair or an ALS prior.** The recommended change is supervised spectral learning of the entire image-to-gene coefficient operator under the actual native mean score. It replaces the fixed eight-dimensional residual input/output bottleneck and local quadratic factor fitting with a rank-adaptive convex matrix problem and a count-curvature line solver. Existing count regression and conditional-gradient methods are its foundations. This report specifies a proposed useful improvement; no efficacy, new theorem or unprecedented model class is claimed. No source edits, data arrays, fits or tests were performed here.

## 1. Change the learned object

The current0.7 implementation is computationally correct, but it only solves a fixed-base quadratic surrogate in bilinear factors U,V. If supplied the old phi=[a,mean(a),neighbor(a)], its input still contains only the base's eight predictive coordinates. Its fixed rank cannot discover an image feature absent from phi. Conditional ridge solves are exact; their joint factor objective is nonconvex, a poor initial V can miss score directions, and even surrogate improvement need not improve the actual count loss. Turning its V into another frozen prior would leave the complete learning problem unresolved.

Instead learn B in R^(D x G), the full conditional image-to-log-count correction. For fixed lawful image features define

`phi_i(H) = [1, h_i, image_section_mean(h), native_neighbor_mean(h)_i]`.

Here h is the complete existing histology embedding with fitting-only scaling, not the eight-dimensional base a. With768features, D=2305. No new encoder training or download is required. The existing histology embedding already is a nonlinear image representation; this first estimator learns a linear operator in that feature space, not a linear function of raw pixels. There is no compulsory RNA-variance basis or fixed rank8 decoder.

Keep a lawful frozen image-derived base eta0(H), independently of B, and predict

\[
\eta_{ig}(H)=\eta^0_{ig}(H)+\phi_i(H)^T B_{:g},
\qquad \widehat m_{ig}=\exp(\eta_{ig}).
\]

The existing nonlinear base is an eligible first offset; a fitting-only gene intercept is another complete-model offset if prospectively selected. B=0 preserves whichever base is specified. Base outputs keep their original Q_base and a; B never overwrites that decoder. The residual's rank may grow beyond8 and is selected through the supervised count objective and finite optimization, rather than RNA variance. This changes both representation and learning, not just a solver tolerance.

## 2. One coherent convex objective

For section s in fitting source p, let n_obs,s be its observed native gene cells and n_sec,p its fitting sections. Define

\[
W_{ig}=\frac{m_{ig}}{|P|\,n_{sec,p}\,n_{obs,s}},
\quad \eta=\eta^0+\Phi B,
\]
\[
\min_{\|B\|_*\le\tau}\quad
f(B)=\sum_{ig:m_{ig}=1} W_{ig}
\{\exp(\eta_{ig})-Y_{ig}\eta_{ig}\}
+\frac{\lambda_2}{2}\|B\|_F^2.
\]

The mask in W is redundant in the displayed observed-entry sum, but makes the operator formulas unambiguous. Tau>0 is the nuclear-norm capacity budget; lambda2>=0 is a separate fixed coefficient ridge. Lambda2>0 makes the matrix objective strongly convex and its constrained minimizer unique. Without that ridge, convexity remains, while coefficient uniqueness need not. Neither regularization nor low rank gives an unbiased conditional-mean guarantee at finite capacity.

This is the same proper native mean score used in the project, with source/section/observed-cell balancing. It does not assume actual Poisson variance or independent spots. Stored zero counts remain supervision. Missing cells are selected out before arithmetic; no positive-count filter, total-count offset or pseudo-response division is introduced. Partial panels simply alter the observed terms. Their missingness/retained-support contract still matters; an entirely unmeasured gene has no identified new residual scale. Keep the first assay/support definition fixed.

The gradient and Hessian action are

\[
G=\nabla f(B)=\Phi^T R+\lambda_2 B,
\quad R=W\odot(\widehat m-Y),
\]
\[
\mathcal H_B[D]=\Phi^T[W\odot\widehat m\odot(\Phi D)]
+\lambda_2D.
\]

Every gene/node has its own current count curvature. This is not a single average Fisher matrix, fixed Newton surrogate, independent Gaussian expression fit or arbitrary latent potential. Nuclear capacity shares supervised directions across genes while retaining the declared native risk.

## 3. Spectral direction and actual count-curvature step

Start B0=0. Compute the largest singular triplet (u,sigma,v) of G and define

\[
A=-\tau uv^T,\qquad D=A-B.
\]

A is the rank-one optimizer of the linearized objective over the trace ball. Thus the next direction is selected from image-predictable **current native score**, not from RNA variance. No nonzero bilinear seed is needed. A step

`B_next=(1-gamma)*B+gamma*A`, `0<=gamma<=1`,

stays feasible and adds at most one new spectral atom. Learn the step from the actual count score. Put d_ig=phi_i^T D_:g and eta_gamma=eta+gamma*d. Then

\[
h'(\gamma)=\sum_{obs}W_{ig}(e^{\eta_{\gamma,ig}}-Y_{ig})d_{ig}
+\lambda_2\langle B+\gamma D,D\rangle,
\]
\[
h''(\gamma)=\sum_{obs}W_{ig}e^{\eta_{\gamma,ig}}d_{ig}^2
+\lambda_2\|D\|_F^2\ge0.
\]

Use bracketed one-dimensional Newton on [0,1] with finite-trial rejection and an actual objective-decrease check. If h'(1)<=0 the endpoint is optimal on this segment. Otherwise retain a valid derivative-sign bracket, accepting Newton proposals only inside it and bisecting when needed. Gamma0≈-h'(0)/h''(0), clipped to the interval, is an initial guess, not an unconditional step. A finite line-search failure is visible; do not clip the predicted intensities or substitute the local quadratic objective.

With the exact leading singular value, the Frank-Wolfe gap is

\[
g(B)=\langle G,B\rangle+\tau\sigma_1(G),
\quad h'(0)=-g(B),\quad f(B)-f(B^*)\le g(B).
\]

This is an optimization certificate for the specified fitting objective. It is neither patient generalization nor biological uncertainty. A finite iteration cap returns a feasible approximate estimator with its actual gap/status. If G=0, return before creating an arbitrary atom.

**Implement exact SVD first.** A power iteration normally underestimates the largest singular value, so substituting its value does not certify the displayed gap. A future approximate oracle needs a documented accuracy bound or a separate valid norm upper bound; otherwise label its gap estimate uncertified. The first D-by-G gradient can be modest even when the sample field is much larger. This is an implementable exact reference, not a reason to require a large approximate spectral framework first.

The exponential gradient is not globally Lipschitz on all coefficient space. The constrained formulation supplies the needed bounded domain: |phi_i^T B_:g|<=tau*||phi_i||2. For finite fitting features/base offsets, this gives finite rates and curvature on the trace ball. These constants may be loose; they do not prove practical speed. This repairs the assumption mismatch that would arise from directly importing unconstrained globally smooth trace-regularization results.

## 4. Matrix-free structure, learning and queries

No D*G-by-D*G Hessian, whole-tissue Jacobian, dense node kernel or per-query adjoint is needed. Row/gene blocks accumulate the score. For a right vector v and left vector u,

`Gv = Phi.T@(R@v)+lambda2*(B@v)`,

`G.Tu = R.T@(Phi@u)+lambda2*(B.T@u)`.

These define a later matrix-free spectral oracle. For the first exact prototype it is acceptable to accumulate G explicitly and call `torch.linalg.svd`; call this a dense coefficient-gradient reference with matrix-free Hessian structure, not a completely matrix-free implementation. Streaming controls the N-by-G working field. Exact SVD/gradient work and any repeated passes must be counted.

The complete training procedure is:

1. Pin fitting sources, assay/support, gene universe, masks, lawful base identity and the full-image feature construction; fit scaling only on fitting images. No fitting pass may consume evaluation RNA.
2. Initialize B=0, then repeatedly recompute the actual mean/score, obtain a supervised spectral atom, take the safeguarded count-curvature line step, and record objective, feasibility, rank, exact/approximate gap and work.
3. Stop at the declared score-gap tolerance or finite work limit. Keep the last accepted iterate; do not select by held-out outcome.
4. SVD-compress the fitted operator, B=U_r diag(s) V_r^T. Retaining all nonzero numerical singular values preserves the model; further truncation changes it and needs an explicit output-error/work decision.
5. Persist factors, gene order, full feature/scaler ancestry, base identity, weights, tau/lambda2, final status and fitting groups.

Deployment forms image-only phi and its existing base representation, then answers any requested fixed-universe genes by

\[
\eta_{query}=\eta^0_{query}
+(\Phi U_r)\operatorname{diag}(s)V_{query}^T.
\]

The same learned operator serves every query subset; no target count, library total or RNA-derived state enters. Compact base computation retains its own a/Q_base; the correction uses independent learned spectral factors. Query storage scales with requested outputs, while gene factors still cost O(Gr). Rank is an actual fitted property, not a prespecified number of biological programs. Never-observed genes/unseen assays do not acquire an identified scale by querying them.

## 5. Why this is a substantial next slice

| Current limitation | Construction that changes it |
|---|---|
| Residual sees only base a in R8 | Full existing image embedding/context enters Phi directly |
| RNA-variance Q or fixed-rank ALS directions | Actual count-score gradient selects image/gene spectral directions |
| One base-point quadratic surrogate | Current exponential mean/curvature and actual count loss at every step |
| Bilinear joint nonconvexity and zero-factor traps | Convex matrix variable with a trace-ball oracle and numerical gap |
| Nonlinear root and backward solve for every learned response | Direct factorized conditional operator; fitting uses no equilibrium adjoint |
| Query state tied to inherited Q | Base and learned residual factors remain separate |

This is a complete estimator and learning algorithm. A component named `fit_spectral_count_operator(training_cases, radius, coefficient_ridge, steps, gap_tolerance, base_id)` can accept `(ImageCase, CountObservation, full_phi, eta0)` tuples, returning a gene-ordered factorized operator and diagnostics. A query component returns only its correction, with the application wrapper adding the immutable image base. Full feature-width ancestry must be recorded: using the old24features would fail to implement the representation change even if the optimizer runs correctly.

The meaningful first code slice is the exact gradient/oracle, constrained update, one-dimensional native-score solver, factorized query and missing-panel/source-weight contract. Relevant tiny checks are analytic/native derivatives, monotonic actual objective/trace feasibility, a dense small convex reference, masked zeros, and base-preserving/factorized queries. These are computational obligations, not another broad scientific validation stage. A later real comparison needs its own finite prospective resource contract; no real invocation is performed by this design.

## 6. Established competitors, cost and limits

[PRRR](https://link.springer.com/article/10.1186/s12859-022-05054-6) is an established log-link low-rank covariate-to-count model; its Methods Eq6-7 already occupy the general formulation. Its factor/MAP/variational treatment is a strong direct route. The proposed useful improvement is full histology feature access, source/mask-aware native fitting, adaptive spectral capacity and an actual-objective convex training path. The separate nn-PRRR transcript-total input cannot silently enter H&E-only deployment. Existing generalized trace regression is also prior art, not a novelty veto.

[Jaggi2013](https://proceedings.mlr.press/v28/jaggi13.pdf) supplies the trace-ball rank-one oracle, line-search/fully-corrective alternatives and dual-gap foundation. [Dudik et al.2012](https://proceedings.mlr.press/v22/dudik12/dudik12.pdf) supplies closely related lifted rank-one trace-regularized learning; its displayed globally smooth loss assumption requires care for exponential counts. These are original algorithmic ancestors. The claimed contribution must be a useful improved VirtualST estimator, not renaming their general optimizer. A nuclear-penalized generalized-regression lead was located but its publisher body was inaccessible; no untouched theoretical niche is asserted.

The old ALS component remains useful as a working-surrogate comparator; the strong nonlinear image model remains the image-information reference. A nonconvex low-rank head optimized directly through the same native score is another strong existing treatment. These are meaningful comparisons after a model exists; they are not new controls demanded before this source construction.

Full dense gradient work is O(NDG), exact SVD O(DG*min(D,G)), and dense coefficient storage O(DG). At D2305/G128, one float64 coefficient matrix is about2.25MiB; that estimate is not a runtime measurement. A rank-r query costs O(NDr+N*r*G_query), plus the fixed base. Streaming/power methods can reduce storage but may add data passes and affect certification. Plain Frank-Wolfe can converge slowly and grow rank; a bounded active-atom corrective solve is a later optimization refinement, not a free speed promise. Current fixed features can still miss histological signals; optimizing the encoder jointly would remove the present convex guarantee. Trace capacity is coordinate-scale dependent, so fitting-only feature scaling is part of the model.

The low-rank/log-link assumption and regularization can bias means. Patient/source dependence, retained count support, pretraining overlap, capture variability and MNAR panels retain their actual limits. Larger functional capacity can overfit few patients; convex optimization does not solve that statistical problem. Tau, ridge and work budget must be selected prospectively without another held-out-guided scalar-strength campaign. The purpose is a substantially different trainable operator with a credible path to useful accuracy/data efficiency/compute, whose advantage remains to be measured.

## Source/read-depth record

Three fresh search expressions (limit4): `Jaggi 2013 Revisiting Frank Wolfe projection free sparse convex optimization trace norm matrix pmlr`; `Dudik Harchaoui Malick 2012 lifted coordinate descent trace norm regularization low rank convex learning`; `Poisson reduced rank regression nuclear norm convex optimization count matrix covariates`.

Selected original bodies: Jaggi ICML2013 PDF9pages, Algorithm1, Section2 gap, Algorithms2-4 and Sections4.2/5 trace-domain discussion; Dudik AISTATS2012 PDF10pages, Sections2.4/3 and Algorithm1, including the stated global-smoothness condition; PRRR publisher2022 Methods Eq6-9 plus MAP/variational paragraphs. These are selected mechanism/proof reads, not complete-paper reviews or independent reproductions. Existing `literature/residual_transfer_20261014/sources.jsonl` and the cached PRRR PDF were consulted as source/version locators; current publisher content was read directly.

Code inspected: current project `score_residual_prior.py` (conditional quadratic U/V systems) and `model.py` (base-code residual input and tied shared loading), already read in this continuation. Their inspected SHA256 values are `4809a2a0b15ae9922d17f18ab13b899a985b6db49f2a9ddfac832549d57ba15b` and `fec046c8ac952c9e241920e8fe0623b696269c8722369954beac4b78272edaba`, respectively. The PRRR repository landing page was accessible; its source-directory route was restricted and the read-only GitHub API was rate limited. Therefore its implementation was not inspected, borrowed or represented as reproduced. The generalized trace-regression publisher body returned403. No new source payload was saved locally and no large download/install occurred; exact web transfer bytes are not exposed. The mathematical-design assignment wrote only this document; the later authorized feature implementation is recorded below.

## 7. Selected source-construction refinement and feature module

The parent selected a source-regret convex kernel/count operator as the complete source candidate for this round; the user still reserves the final scientific mainline. A standalone fitting-only native-mean intercept can replace the inherited nonlinear eta0, so the new estimator need not carry the old8-dimensional image bottleneck at any layer. For fixed observed-cell weights, the unconstrained constant optimum for gene g is `sum(W*m*Y)/sum(W*m)`. All-zero genes require an explicit finite lower mean bound or a declared fixed pseudocount rule; an all-missing gene has no identified fitting offset. No evaluation count enters either choice.

One coherent source-regret extension is, for fixed source reference scores c_s and source-prior probabilities p_s,

`R_s(B)=L_s(B)-c_s`,

`J(B)=rho*log(sum_s p_s*exp(R_s(B)/rho)) + lambda2*||B||F²/2`,

with positive rho, the same trace ball, and source-specific native scores L_s that average sections and observed cells. This remains a convex objective. Reference scores are fitting-only constants, so shifting them changes source emphasis without changing a source's count derivative. Source weights are `q_s=softmax(log(p_s)+R_s/rho)`; recompute them at every objective/line-search evaluation. For direction D,

`J'(gamma)=sum_s q_s*L_s'(gamma)+lambda2*<B+gamma*D,D>`,

`J''(gamma)=sum_s q_s*L_s''(gamma)+Var_q(L_s'(gamma))/rho+lambda2*||D||F²`.

The covariance term is necessary for exact scalar Newton curvature. The rank-one trace-ball oracle and optimization gap apply to this complete gradient as before. This construction aims at fitting-source compromise relative to fixed references; it provides no distribution-free guarantee for unseen sources. Stable log-sum-exp and the actual count objective remain necessary.

`src/virtualst/operator_features.py` now implements `FullImageDictionary(feature_width, fourier_width=64, bandwidth=1., seed=20261014, dtype=torch.float64)`. It uses the existing fitting-source/section-equal FeatureScaler. Let x concatenate every standardized local, whole-section-mean and undirected-neighbor-mean image coordinate, and let z=x/sqrt(3F). The returned dictionary is `[1, z, sqrt(2/M)*cos(z@omega+phase)]`; omega is a fixed local-generator normal matrix divided by bandwidth and phase is fixed uniform on[0,2pi]. Isolated graph nodes use their own local standardized feature as neighbor mean. No RNA, gene identity or old latent coordinate enters this module. Linear skip paths retain all3F coordinates, while the fixed nonlinear features broaden the function class without jointly training the encoder or losing matrix convexity.

The module exposes output_width, configuration, fit_groups, fit_case_ids and set_fit_ancestry. Every numerical fitted/random state is a tensor buffer. Provenance is separate JSON metadata restored after no-pickle state loading; the module deliberately adds no dictionary-valued extra state. Four tiny constructed checks passed in0.229s: exact partial/empty-graph contexts, fitting-source balance and no deployment refit, local random seed/dtype/invalid inputs, and exact no-pickle buffer/ancestry roundtrip. The first attempted dotted unittest invocation did not import the non-package tests directory; the corrected `unittest discover -s tests -p test_virtualst_operator_features.py` executed all four. No real arrays or count fits were run.

Feature source SHA256: `c8d20dec276d81493f04113cf911dc42f4e4b0140dbb18f838d5a1cb9f214666`. New test SHA256: `077a9eeda06bbd4ab4a5926898ae519d2c00d3052767ab60bbb04c11170f8608`. These identify the feature implementation slice, not the separately owned solver or complete-estimator code.

## Search audit for this construction assignment

Actual new web search queries: **3**, against a delegated ceiling of4. Exact strings:

1. `Jaggi 2013 Revisiting Frank Wolfe projection free sparse convex optimization trace norm matrix pmlr`
2. `Dudik Harchaoui Malick 2012 lifted coordinate descent trace norm regularization low rank convex learning`
3. `Poisson reduced rank regression nuclear norm convex optimization count matrix covariates`

Selected original-source reads represent **3 method/theory lineages**, with overlap to other agents to be deduplicated by paper identity:

| Primary URL | Version identity | Actual selected reading depth |
|---|---|---|
| https://proceedings.mlr.press/v28/jaggi13.pdf | Jaggi, *Revisiting Frank-Wolfe: Projection-Free Sparse Convex Optimization*, ICML2013, PMLR28 | Original9-page PDF: Algorithm1, Section2 gap, Algorithms2-4 and Sections4.2/5 trace-domain mechanism; selected algorithm/proof passages, not full-paper review |
| https://proceedings.mlr.press/v22/dudik12/dudik12.pdf | Dudik, Harchaoui and Malick, *Lifted Coordinate Descent for Learning with Trace-Norm Regularization*, AISTATS2012, PMLR22 | Original10-page PDF: Sections2.4/3 and Algorithm1; specifically checked globally smooth loss assumption and lifted rank-one update; selected passages |
| https://link.springer.com/article/10.1186/s12859-022-05054-6 | PRRR journal article, BMC Bioinformatics2022, DOI10.1186/s12859-022-05054-6 | Publisher Methods Eq6-9 and MAP/variational paragraphs; log-link low-rank formulation and separate nn-PRRR transcript-total input. This is a reread of an existing project lineage, not a new independent paper |

Additional original-code access: https://github.com/tianafitz/PRRR landing page was readable, but its source-directory route was restricted and the read-only GitHub API was rate limited. No implementation body was inspected. https://www.sciencedirect.com/science/article/pii/S0304407619300818 was an inaccessible generalized trace-regression lead (403); it is not counted as a substantive primary-body read. Existing project source locators/cached-paper records were reused; no new paper payload was saved. Exact web transfer bytes are unavailable. This audit adds no new query, source read, array operation or test.

The feature/test hashes above describe this agent's handed-off slice. The parent subsequently changed the test import to `virtualst` for the declared `PYTHONPATH=src` execution and reported14 combined new checks passed in2.174s; no claim is made that the historical test hash identifies that later integrated revision.
