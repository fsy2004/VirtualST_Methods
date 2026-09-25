# N3 innovation brief: learning boundary-exchange errors across query supports

2026-09-25. First bounded design synthesis for guidance hub `01a0d6d2-d079-7a30-8388-e521aca6e7c4`. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. Status: **one central improvement hypothesis, not an accepted architecture, a novelty finding, or a demonstrated advantage**. No experiments, patient outcomes, data acquisition, installation, server use, or Git mutation occurred in this branch. All historical scientific budgets remain closed.

## Recommendation and the scientific question

Investigate a **morphology-conditioned boundary-exchange residual model**: a small set of random local exchanges affects adjacent tissue supports with opposite signs and couples several genes/programs through a shared boundary loading. Recombine these exchanges, patient-wide errors, and nonconservative local errors to predict the joint error of any legitimate regional report. The intended improvement is better transfer of joint tail behavior to new support sizes, unions, overlaps, and references with limited patients, potentially with cheaper repeated report evaluation.

The central question is precise: **when part of a predictor's error is displacement or redistribution of a spatial molecular pattern near an image-visible boundary, can tying the signed cross-support and cross-program errors to that boundary improve new-patient report decisions over equally informed flexible risk and conditional-distribution learners?** This is mathematically motivated. A recurrent real-data mechanism has not been established. No new defect audit is a prerequisite for deriving it; evidence will be necessary before claiming it works.

Do not promote the broad statement “use a coherent conditional field.” Integral GPs, Neural Processes, hierarchical reconciliation, and STFlow already supply much of that structure. D057's conditional dictionary/Brier proposal also has a kernel feature-mean interpretation, with an explicit finite-bank identification limit in `coordination/reviews/PARENT_INNOVATION_REVIEW.md`. The recommended restriction is more specific than support consistency: **sparse signed boundary interactions, shared cross-program loadings, and a transferable non-Gaussian innovation law**, with whole-support anchors retaining what contrasts remove.

## What the previous construction loses

D056 showed a query-contract mismatch and its repair, while risk lookup and K4 absorb the corrected panel result. Its deterministic one-half ceiling applies only to that frozen visible-type/margin/max-T panel. It does not rule out different learners. D057's four-region residual dictionary has no intrinsic rule for transporting its joint patterns to a new patient's support geometry. Learning a new probability weight for the same region-index vector does not supply such a rule.

An additive regional covariance can represent dependence on one grid, but estimating unrelated covariances for each support arrangement wastes any reusable boundary mechanism. Conversely, a rich full-field generator can learn that mechanism; it must be a strong control. The opportunity is a useful inductive restriction and estimator, not representational superiority over every conditional law.

## Estimand and information contract

Keep a strong fitted mean predictor fixed for this first mechanism question. Let native measured supports be graph vertices `v`, with known quadrature/area weights `w_v`, an image/coordinate-defined adjacency graph, and `G` fixed genes or programs. Define

`r_vg = w_v [Y_vg - mu_vg(X)]`.

`Y` is the declared measured and transformed target, not latent biological truth. A regional mean/contrast is a linear operator on this same field: `q_(a,c)(r)=sum_v a_v c^T r_v`. For a regional mean, `a_v=1/area(R)` on `R`; raw integrated totals use `a_v=1_R(v)`. The support measure, gene scaling, normalization and denominator must be frozen. Additivity of weighted transformed values does **not** assert molecular mass conservation, and `log(mean counts)` cannot be interchanged with `mean(log counts)`.

Deployment sees H&E, permitted coordinates/support metadata, the frozen mean, and the query/report contract. It sees no target RNA. Initially restrict queries to legitimate unions/contrasts of supported measured atoms; a continuum drawing does not create observed tissue between spots. Graph edges must not bridge missing tissue by convenience. Learned graphs, loadings, scales and feature transformations belong entirely to fitting roles.

## Proposed object and algorithm

Give each undirected graph edge `e=(u,v)` a canonical orientation and incidence column `C_e`, with `-1` at `u`, `+1` at `v`. Let `g_e(X)` be a frozen `G`-vector that describes the predicted molecular change across that image boundary. A first transparent candidate uses a suitably scaled difference of the fixed mean predictions; a learned loading is a later, separately costed variant, not an automatic addition. Write

`r_v = B_v(X) Z + sum_e C_ve g_e(X) xi_e + eta_v`.  (1)

Here `Z` is a low-dimensional patient-wide random error, `xi_e` a scalar boundary innovation shared by the programs, and `eta_v` a nonconservative local error vector. Conditional on allowed image features, the first restricted model makes edge innovations mutually independent and independent of `Z` and local innovations. Distribution parameters are shared through a small function of local image/physical descriptors, rather than fitted separately for each patient or edge. Non-Gaussian laws are allowed. This is a modeling assumption with clear failure cases, not a recovered biological decomposition.

For query `(a,c)`, its boundary coefficient is

`d_e(a,c) = (a_v-a_u) c^T g_e`.

Thus

`q_(a,c)(r) = b_(a,c)^T Z + sum_e d_e(a,c) xi_e + sum_v a_v c^T eta_v`.  (2)

For a finite report operator `A`, let `F_e=C_e tensor g_e` and let `E_v` embed a local program vector at vertex `v`. Under the independence assumption, the **complete joint characteristic function** is

`Phi_(X,A)(t) = Phi_Z(B^T A^T t | X)`

`                 * product_e phi_e(F_e^T A^T t | h_e)`

`                 * product_v phi_eta,v(E_v^T A^T t | h_v)`.  (3)

This equation is inherited probability algebra. It specifies exactly which information is shared across all report operators. Simulation must use one common set of latent draws for all reports of a patient; independently resampling each query would destroy this object. A probability model should be parameterized through valid innovation distributions, rather than an arbitrary network called a characteristic function.

Training has three linked roles. First fit or freeze the mean, graph, image descriptors and `B,g` within proper fitting boundaries. Second learn innovation-law parameters using **joint multiregion contrasts together with whole-support anchors**, under equal-patient weighting. A bounded characteristic-function score, full-field likelihood where tractable, or another proper joint score is possible; the exact choice is not yet frozen. Third select any limited report-sensitive refinement using the complete permitted report event, with independent tuning roles. Brier loss, characteristic scores and decision losses are inherited choices, not the proposed novelty. Marginal pairwise differences alone are inadequate: they can erase skewness, whereas joint shared-reference contrasts can retain it.

A report score may be `s_theta(X,Q)=1-P_theta(Q is bad | X)` or a specified alternative. Keep the common N3 max-bad statistic `T_i=max_(Q actually bad) s_theta(X_i,Q)` and strict split-quantile release. This is a separate calibration wrapper, not a new guarantee. Any Monte Carlo approximation must be frozen as part of the score and used symmetrically, or carry explicit one-sided numerical bounds. It must never be silently treated as an exact probability.

### A sharper estimator candidate within the same hypothesis

The bare model in (1) is not enough to justify a new method. A concrete next estimator can exploit a **mixed fourth-cumulant contraction that removes nuisance components**, rather than fit an unrestricted entire residual distribution first. This is classical cumulant/method-of-moments reasoning applied to the boundary structure, not a claim to have invented cumulants or independent-component analysis.

For this derivation only, combine the patient-wide term and any correlated Gaussian residual into `W`, an arbitrary joint Gaussian vector conditional on the full allowed `X`. Retain mutually independent node innovations `eta_v`, independent edge innovations, and independence among these components. All needed fourth moments exist; `W` need not have diagonal covariance. For a simple graph with one edge `e` joining `u,v`,

`K_uv,gh(X) = cum(r_ug, r_ug, r_vh, r_vh | X)`

`            = g_e,g^2 g_e,h^2 kappa_4(xi_e | X)`.  (5)

To verify (5), use multilinearity of cumulants. Gaussian terms vanish above order two; each independent node term appears at only one of the two nodes; every other edge misses one of the nodes. Only edge `e` contributes. For conditionally centered variables `U=r_ug-E[r_ug|X], V=r_vh-E[r_vh|X]`, the left side is

`E[U^2 V^2 | X] - E[U^2 | X] E[V^2 | X] - 2 E[UV | X]^2`.

As a **restricted first class**, if `xi_e` is symmetric compound Poisson with a fixed nonzero jump magnitude `a`, then `kappa_4(xi_e)=lambda_e a^4`. Thus (5) identifies the edge jump intensity wherever `g_e,g g_e,h != 0`, without identifying or parametrizing the Gaussian covariance or the node-noise distribution. At several programs, the contractions must share the prescribed squared-loading ratios. This is a stronger, observable restriction than merely matching a covariance matrix.

The known jump magnitude is an analytical restriction, not an established tissue property: unknown `a` identifies only `lambda a^4`, and arbitrary marks identify only `lambda E[J^4]`. This squared-loading contraction also cannot verify loading signs. Total conditional second moments still have to be accurately estimated in the subtractive terms, even though their Gaussian/node decomposition need not be identified.

Proposed fitting pseudocode is: (i) freeze the graph/loadings and a small edge-descriptor regression class; (ii) estimate conditional means and the required second/fourth cross-moments using patient-held-out nuisance fitting; (iii) construct mixed-cumulant targets, preserving the product-estimation correction rather than pretending plug-in targets are unbiased; (iv) fit nonnegative intensities against `g_e,g^2 g_e,h^2 a^4`, weighting patients equally and keeping near-zero loadings explicit; (v) estimate the retained nuisance law separately and use one common joint generator for reports. Regressing the multiplied identity is preferable to dividing by a tiny loading. The exact nuisance estimator, weights and correction are derivation tasks, not frozen implementation choices.

What is established here is a **population invariance** to arbitrary conditional Gaussian covariance and independent node-noise distributions under the assumptions. What is not established is a lower finite-sample error, an orthogonal/debiased score, efficient estimation with few patients, or improved report utility. Same-family cumulant, full-likelihood and flexible risk controls must be given this contraction too. If those controls reproduce the estimator, it is an implementation identity; a substantive advance still needs a useful different fitting/information-sharing rule or demonstrated major method improvement.

Two serious pitfalls belong in the next derivation. A non-Gaussian shared patient factor adds its own mixed cumulant, requiring identifiable anchors or invalidating (5). Also, conditional Gaussianity given full `X` does not imply Gaussianity after pooling only a small local descriptor: heteroscedastic mixtures can create fourth cumulants. Local pooling needs a sufficient conditioning model or a valid correction. Finite fourth moments define the target, whereas stable root-n estimation of naive fourth-moment products typically needs stronger moments; heavy tails and small patient counts can make this estimator much worse than likelihood. These failures are not fixed by adding more query labels.

For a conditionally zero-mean Gaussian nuisance with conditional variances `v_u(X),v_v(X)` and covariance `c_uv(X)`, the unconditional mixed fourth cumulant is `Cov_X(v_u,v_v)+2 Var_X(c_uv)`. Thus pooling before conditional subtraction can create a false edge signal even when every conditional nuisance law is Gaussian. Systematically negative observed contractions or failure of the cross-program loading ratios must be retained as model criticism, not hidden by nonnegative truncation. The final independent formula check confirmed (5) and these restrictions without modifying the frozen child challenge or starting C5.

## Derived consequences and their limits

**Internal-boundary cancellation.** If `a` is constant on a merged region, every edge wholly inside it has `a_v-a_u=0`. For unnormalized totals on adjacent disjoint sets, their common-boundary contributions cancel when the regions are united. For means, the area-weighted sum identity must be used. This is exact incidence algebra, not a theorem of biological conservation.

**Signed cross-program dependence.** After subtracting the patient-wide term, a single edge between different vertices contributes

`Cov(r_u,g, r_v,h | X) = -Var(xi_e | h_e) g_e,g g_e,h`.

Local node noise contributes no between-node covariance under the restricted model. Same-program edge covariance is negative; cross-program signs depend on the boundary loading. A Gaussian model with the identical block-Laplacian covariance captures this consequence exactly.

**Higher-order transfer.** When cumulants exist, the edge contribution to a joint `k`th cumulant of query errors is

`sum_e kappa_k(xi_e | h_e) product_(j=1..k) d_e(a_j,c_j)`.  (4)

The same learned local law therefore predicts changes in joint tails under support composition. Gaussianity eliminates all edge cumulants above order two. Nonzero cumulants do not by themselves prove useful report probability estimates; threshold events depend on the full relevant joint law.

**A sharp support-size prediction.** On a fixed regular two-dimensional graph with homogeneous bounded edge variance and a compact region of `m` equal-area atoms, the mean's exchange variance scales as `|cut(R)|/m^2 = O(m^(-3/2))`; independent interior variance is `O(m^(-1))`, and an intercept-like patient component is `O(1)`. This is a derived model consequence, not a universal tissue law. Irregular boundaries, dependent displacements, heterogeneous loadings and changes in mesh resolution can invalidate it. Refining a numerical mesh cannot be allowed to manufacture independent innovations.

**Potential cost structure.** Once query coefficients are formed, the flux component of a region total depends on cut edges, not all interior edges. Anchors, patient factors and nonconservative node noise remain charged. Preprocessing, fitting, coefficient construction, numerical integration/sampling, complete-family calibration and verification must all be included. A same-family baseline receives this identical sparse compiler; comparing against an intentionally dense implementation would show no new method advantage.

**Possible sample-efficiency source.** Edge-law parameters are shared across many geometry configurations, while the incidence/loadings determine their report effect. This can reduce the number of separately learned support interactions if the restriction is approximately right. Spots and edges do not become independent patients. No rate, effective-sample-size gain, or strict dominance over correctly specified likelihood has been proved.

## Equivalence challenge: the actual proposed change

Every generated field induces a report-risk function. A sufficiently flexible constrained kernel risk learner with all image, support, gradient and incidence descriptors can represent the same risk map. A full conditional field generator can also represent (1). Replacing residual coordinates by edge coordinates is not enough: on a connected graph every zero-sum vector has a divergence representation, and edge cycle components are invisible. The actual restriction is independent/shared local innovations with **fixed sparse incidence and tied cross-program loadings**, plus separately retained nonconservative terms.

A direct risk learner explicitly parameterized by (3), or a conditional field model with precisely (1) and the identical objective, is an implementation-equivalent arm. It is not a scientific victory. If generic likelihood or ordinary structured risk learning with the same restriction absorbs all gains, classify this as a structured-model application unless a further estimator or computational improvement survives. The present architecture is a concrete research hypothesis; substantive originality is unresolved.

The rejected first ideas are informative: conditional masses plus Brier is a feature-mean learner; bare projectivity is a stochastic-process property; positive local convolution plus a global factor is an established moving-average construction; nuisance-annihilating contrasts alone do not identify the lost distribution. The boundary-exchange restriction is the deeper revision because it specifies **which signed local interactions should transfer and which should cancel**. It must still defeat the following controls.

## Strongest fair controls

| Control | What it must receive and why it is decisive |
|---|---|
| Flexible direct report-risk learner | Same complete native training outcomes, image features, exact support masks/operators, overlap/area/perimeter, `B,g,C`, event-feasibility constraints, parameter and tuning budgets; rich kernel/attention model and full query augmentation rights. Tests whether explicit innovation laws help at all. |
| Flexible direct conditional field/distribution model | A GP plus non-Gaussian/mixture or latent-process alternative, and a feasible STFlow-style joint generator; same mean and inputs, matched information and reasonable capacity/tuning. Samples pass through the identical report/calibration rule. |
| Gaussian boundary model | Exactly the same signed block-Laplacian, node and patient covariance and query compiler. Absorbs every covariance-only gain. |
| Same boundary family, ordinary fitting | Joint likelihood/characteristic or energy-score fitting and direct calibrated-utility learning when valid roles exist. No deprived controls, artificial mode caps or weak tie rules. Separates structural sharing from the proposed fitting choice. |
| Functional distributional forest / D057 kernel-weighted distribution | Same functional/operator information and full field dictionary, including the 2026 Kundu–Linero lead identified by the parent. Tests standard conditional distribution pooling. Its full theory is not yet read. |
| Source-matched uncertainty and direct CRC | Preserve appropriate H&E-only versions of STimage/TISSUE/UTOPIA and original strong mean/shrinkage/direct-score controls when task-aligned. Extra target RNA is a separate information budget. |

Equal parameter count alone is not equal opportunity; report useful capacity curves and compute. Never withhold supplied query descriptors or full native outcomes. Training support combinations can be varied for a mechanism study, but any comparator can derive the same combinations from the same field. New-patient support shift is the meaningful target, not a deliberately uninformed lookup table.

## Anticipated gains, counterexamples and unresolved assumptions

The favorable regime is a fixed-scale measured field with appreciable image-linked boundary redistribution, reasonably transferable edge descriptors, non-Gaussian shared-program local errors, and varied regional supports. Predicted gains are better held-out joint-tail/proper-risk behavior and eventually more useful reports at matched patient-level risk and cost. None is observed yet.

Failure regimes are concrete. Uniform amplitude errors or distant coordinated biology favor `Z/eta` or richer generators. A flat/inaccurate mean makes gradient-tied loadings uninformative. Positive long-range local correlations, correlated boundary displacement or tissue tearing violate the independent-edge restriction. If the nonconservative remainder can fit arbitrary dependence, the restriction and its prospective benefit disappear. If it is too weak, risk is underestimated. Strongly Gaussian residuals remove the proposed tail distinction. Irregular graph resolution, incorrect physical areas, normalization coupling, RNA capture noise and registration uncertainty can mimic or erase the effect. The model does not identify a real deformation or a true cell state.

The decomposition is generally nonidentifiable without restrictions: `B Z` can trade with smooth edge/node terms, cycle flux cannot be observed, and parallel/indistinguishable incidence-loadings can merge. Define an observable equivalence class, not a unique biological edge flux. A query outside the measured operator's identified span can remain prior-driven even with exact training fit. Finite-bank proper loss cannot solve that on its own.

A useful explicit warning is the scalar complete-graph covariance counterexample. With random-intercept variance `tau^2`, edge variances `v_e`, local variances `s_i^2`, and `n` vertices, simultaneously changing `tau^2` to `tau^2+c`, every `v_e` to `v_e+c`, and every `s_i^2` to `s_i^2-nc` leaves the entire covariance unchanged whenever the new variances remain admissible. The Gaussian laws then coincide. Observed nonedges on a known sparse graph can anchor `tau^2` at the population level under the model assumptions. This does not automatically identify image-conditional non-Gaussian laws from a few patients.

## Derivation tasks and next implementation target

The next local mathematical task is to fix a **small observable model class** around (5), then derive a valid conditional cross-moment estimator and its nuisance/misspecification sensitivity. The exact question is whether patient-held-out moment construction can retain the population removal of Gaussian and node nuisance without introducing a larger conditional-estimation error than same-family likelihood or direct report-risk fitting. Either derive a finite-sample/separation statement with explicit assumptions, or exhibit the absorption/variance counterexample. Also determine how identified edge intensity changes the complete report law when the nuisance law is retained. Work on known graph geometry and symbolic distributions; do not create another favorable scored toy panel. Use the child challenge's quotient/cumulant derivations and preserve its counterexamples.

If the hub retains the hypothesis, the first implementation target is a pure support-to-boundary coefficient compiler and a joint-law evaluator accepting `(native_support, C, B, g, innovation_parameters, report_operator)`. Its acceptance tests are orientation invariance, area-weighted union/cancellation, joint shared-latent reuse, Gaussian equivalence, and explicit unknown handling. This can be specified without patient outcome reads; it is not yet authorization to execute or replace original code. Prefer a separate new experimental entry after the hub freezes the model class, role contract and finite budget.

The minimal discriminating **study proposal** is one fixed new-patient development comparison at unchanged measurement scale and query semantics, with support compositions generated from image/coordinates only. Compare all essential controls, retain full native outcomes for every learner, and evaluate patient-balanced joint report loss plus the predicted signed/support-size error pattern. Include null regimes where the Gaussian or amplitude model should suffice; do not select only boundaries showing the desired errors. A later operational comparison needs sufficient independent final calibration and evaluation under one frozen predictor. The current R0 residual roles (four patients per fold), tuning-in-refit and absent final calibration do not meet that requirement; cross-fold pooling does not fix it. No alpha change or old-run replay is proposed.

The hub's decision should be whether this restriction merits the next bounded derivation, **not whether novelty or advantage has been established**. If the stronger controls absorb it, retain the result and revise the structural mechanism; a new name or extra loss term is not a repair.

At this checkpoint, the branch recommends **further mathematical specification, not a scientific run**. The current restriction is more concrete than D057's event-loss proposal, but it can still be a standard structured latent model in N3 coordinates. An increment beyond that direct transfer has not yet been derived or demonstrated. The next pass should resolve an identifiable, transferable estimator or a complete cost advantage against the same-family control; otherwise report the collapse and a concrete revised question rather than treating this candidate as accepted innovation.

## Evidence, provenance and scope

See `PRIMARY_SOURCE_NOTES.md`, `SEARCH_LOG.json`, `RECOVERY_20260925_01.json`, and `challenge/` for sources, read depth, derivations and independent criticism. Primary sources are cited there at inspected sections. Existing source records were read first. The search was targeted, not exhaustive; no priority claim follows. Resource deviation: eight searches and eight distinct primary documents, but 23 open/find primary operations exceeded the 16-operation ceiling by seven. The mistake was counting distinct documents instead of the project's operation convention; it was reported to the hub and network work was stopped. Newly cached text: zero bytes.
