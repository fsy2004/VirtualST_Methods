# Conditional spatial-error processes: equivalence challenge and one structural repair

2026-09-25. Independent Astra ultra mathematical challenge; owned scope `workstreams/method_innovation/challenge/`. No experiment, new patient outcome, data, network, install, Git mutation, server or automation. This is a prospective derivation, not a novelty or empirical superiority finding. D058 permits invention before another defect audit. The bootstrap review separately owns the finite-dictionary Brier/operator-kernel identity; that derivation is deliberately excluded here.

## 1. What the proposed process actually changes

Let `X` denote allowed H&E/context and fixed preprocessing, `E_X` the residual field on the declared measured scale, and `a` a physical linear query. Write `E_X(a)=<a,E_X>`. A report event is a specified measurable function of finitely many queries and margins. Learning a conditional field law `P_X` and pushing it through those functions produces all report risks. For any `a=c1 a1+c2 a2`, the identity `E_X(a)=c1 E_X(a1)+c2 E_X(a2)` and marginalization of any larger query vector follow automatically. They are consistency requirements, not an estimator advantage.

If the field is conditionally Gaussian with mean `mu_X(s)` and covariance `K_X(s,t)`, the query law is exactly Gaussian with

`m_X(a)=integral a(s)mu_X(s) ds`,

`K_X(a,b)=double integral a(s)K_X(s,t)b(t) ds dt`.

Thus every Gaussian boundary/interior/patient decomposition is an additive integral GP. An ordinary latent generator `E_X=F_theta(X,U)` likewise supplies exact pushforwards when the same `U` is used for all queries. A latent neural process or field generator can implement the same construction; separately resampling each query is an avoidable baseline error. On a finite observed domain, subtracting the fixed point predictor from a conditional expression generator is an exact residual-generator reparameterization. The local STFlow record already establishes joint whole-slide generation as a direct comparator [S3].

A fully informed conditional-risk learner can compute the same report probabilities from `P_X`. A learner with the same image, support, margin and operator inputs must receive the same feasible-event constraints and all virtual query labels computable from each fitting field [S1]. These equivalences do **not** preclude finite-sample benefit from a restrictive model, a different estimator or cheaper inference. The necessary difference must be stated at that level.

## 2. Challenge to nuisance-annihilating local-innovation learning

Consider the parent's prospective construction

`E_X(a)=b_X(a)^T Z + integral kappa_X(a,u) L_X(du)`,

`kappa_X(a,u)=integral a(s)k_X(s,u) ds`.

For an independently scattered innovation measure with local log-characteristic exponent `psi_X(u,t)` and independent `Z`, the exact joint characteristic function satisfies

`log phi_E(t1,...,tq)=log phi_Z(sum_j tj b_X(aj)) + integral psi_X(u,sum_j tj kappa_X(aj,u)) du`.

This is a standard moving-average/random-measure representation, not a new consequence of report learning. Projecting observations by `D` with `D B=0` removes the first term, but creates four precise limitations.

1. **Quotient-only identification.** For arbitrary random `V`, `D(E+B V)=DE`. A contrast-only objective cannot identify the omitted shared law, even with infinite data. Recombining an unestimated patient component is unjustified. When targets themselves annihilate `B`, this omission is harmless; otherwise one needs unprojected/anchoring information and explicit independence assumptions.
2. **Marginal differences lose skewness.** For iid innovations, `phi_(epsilon1-epsilon2)(t)=|phi_epsilon(t)|^2`. Innovation laws `epsilon` and `-epsilon` have identical pairwise-difference marginals; odd cumulants disappear. This does not condemn **joint** contrasts: with `Y1=epsilon1-epsilon3`, `Y2=epsilon2-epsilon3`, multilinearity and independence give `cum(Y1,Y1,Y2)=-kappa3(epsilon)`. Joint contrast fitting can retain local asymmetry; whole-support anchors are needed for the erased shared component, not universally for skewness.
3. **Physical support aliasing.** With observed operator matrix `H`, any `v` in `ker H` gives indistinguishable observations under `E` and `E+U v`. A proposed new query `a*` distinguishes them if `a* v != 0`. No loss identifies finer support outside the observed operator span without a structural assumption. If `H=I` on fixed measured atoms, all new within-span queries are already computable for every fitting patient; only the patient-generalization problem remains.
4. **Kernel/innovation confounding.** Scaling `k` by `c` and `L` by `1/c` leaves the process unchanged. Freely learned loadings add rotations and low-frequency/shared-component confounding. A finite-range declaration alone does not resolve them. Kernel normalization, fixed physical scale, component restrictions and an injective observation design must be specified.

The decisive same-family control is the **same innovation model fitted by ordinary full or projected likelihood/characteristic moments**. In the Gaussian subcase, `DE ~ N(0,D Sigma_theta D^T)`; Gaussian contrast likelihood is the usual restricted-likelihood construction when `B` represents fixed nuisance means. For a random patient term it is an information-discarding projection whose benefit depends on nuisance robustness. Naming the contrast stage does not distinguish it from this control. Fitting independent contrast marginals where they share atoms also changes the objective to a composite likelihood; it does not create independent observations.

## 3. One sharp strengthening: a conservative, shared-program edge component

Restrict one residual component to local exchange on a **fixed image-derived sparse graph**. Work with atom-integrated quantities on a declared additive measurement scale. Let `C` be an oriented incidence matrix: column `e=(i,j)` is `e_i-e_j`. Let a frozen mean/image pipeline supply a program-loading vector `g_e` for each edge; its construction uses no evaluation RNA. Define

`r_(i,g)=(B Z)_(i,g) + sum_e C_(i,e) g_(e,g) xi_e + eta_(i,g)`.

Conditional on `X`, require: independent edge innovations `xi_e`; edge laws tied through a prespecified, bounded morphology map `theta -> law(xi_e|h_e)`; independence between edge, patient and interior components; and interior vectors `eta_i` independent across distinct atoms. Within-atom program dependence is allowed. Edge orientation is bookkeeping: reversing it reverses the innovation/loading sign consistently. For scalar queries `a=(a_(i,g))`, put

`t_e(a)=sum_(i,g) a_(i,g) C_(i,e) g_(e,g)`.

Then, for every available cumulant order `k`,

`cum(E(a1),...,E(ak)) = cum_Z(b(a1)^T Z,...,b(ak)^T Z)`

`+ sum_i cum_eta_i(a1_i^T eta_i,...,ak_i^T eta_i)`

`+ sum_e kappa_k(xi_e) product_l t_e(al)`.

This follows immediately by multilinearity and independence; it is not a claimed new theorem. The same expression supplies a query-native characteristic function without separately generating a fine field.

**The restriction doing work is independent, local, shared-program exchange with query-invariant parameters.** Conservation alone is insufficient: on a connected graph every zero-sum vector lies in `image(C)`, so an unrestricted `C xi` is merely a coordinate change. The cycle nullspace makes latent edge realizations nonunique. Claim only identification of the observable divergence unless the independent-edge model and design give more.

The proposed strengthening has sharp consequences beyond projective consistency:

- For a scalar program, integrated error on `S` contains only cut edges. Internal edges cancel exactly on forming `S union T`. For disjoint `S,T`, after removing the shared term, edge covariance is `-sum_(edges between S,T) Var(xi_e)` (with the corresponding program-loading products). Nonadjacent disjoint supports have zero edge covariance under the stated local model.
- For adjacent nodes and one edge, cross-program covariance after shared-component removal is `-v_e g_e g_e^T`: rank one with a fixed sign pattern. Freely chosen cross-program covariance violates the restriction. A frozen `g_e` is necessary; unrestricted fitted loadings substantially weaken the test.
- For homogeneous scalar innovations on a regular two-dimensional graph, a compact region with `m` equal-area atoms has mean edge variance proportional to `|cut(S)|/m^2 = O(m^(-3/2))`. Independent interior variance scales as `O(m^(-1))`; an intercept-like patient component remains `O(1)`. This scaling assumes regular geometry, bounded edge variances and fixed resolution; irregular boundaries can invalidate it.
- A non-Gaussian innovation predicts cross-support higher cumulants from the **same** `t_e`. For two disjoint supports joined by one edge with unit scalar loading, the edge contribution is `cum(F_S,F_S,F_T)=-kappa3(xi_e)` and `cum(F_S,F_S,F_T,F_T)=kappa4(xi_e)`. The Gaussian process with identical covariance has zero cumulants above order two. These are discriminating predictions, not promised utility gains.

A physical transport interpretation requires mass-conserving density pushforward. A coordinate perturbation `f(s+u)` alone is not automatically a divergence. Log-normalization, capture variation, biological state, point-model error and registration uncertainty can violate conservation. Accordingly this is a **testable residual component**, alongside `eta` and `BZ`; it is neither an assertion of a real registration defect nor a causal error decomposition.

## 4. Identification, fair controls and the prospective gain

Even this restriction needs anchors. In the scalar random-intercept case,

`Cov(r_i,r_j)=tau^2-v_(ij)` on an edge, and `tau^2` for a nonedge,

`Var(r_i)=tau^2+sum_(e incident i) v_e+s_i^2`.

Thus a known simple graph with observed nonedges can distinguish the shared variance from edge variances in the population conditional covariance. A complete graph gives an explicit confounding family: `tau^2 -> tau^2+c`, every `v_e -> v_e+c`, and every `s_i^2 -> s_i^2-nc` leave covariance unchanged when all variances remain admissible. Image-conditional pooling, graph variation and repeated independent patients must supply identification; many edges from one patient do not do so automatically.

A limited conservative-subspace benefit can be derived exactly. If an identified flux target lies in `S=image(F)` and `P_S` is its orthogonal projector, then `||hat f-f||^2=||P_S hat f-f||^2+||(I-P_S)hat f||^2`. Projection removes only estimation error outside the known subspace. This neither proves report-tail improvement nor licenses projecting the full residual when `eta` and `BZ` are present. A fair baseline receives the same projector, so this elementary reduction alone is not an N3 contribution.

The possible finite-sample gain is pooling one local law across new graph cuts and frozen program loadings, instead of estimating unrelated covariance/tail laws for each support. This is a bias/variance hypothesis. The graph often has more edges than nodes, so incidence coordinates alone do not reduce dimension. Parameter tying and the shared-program restriction are indispensable. No rate or utility theorem is established here.

Freeze the following equal-information controls before implementation:

1. Same `C,g,B,eta` and innovation family fitted by full likelihood, projected likelihood, and ordinary characteristic-moment estimation; all get joint contrasts and anchors. This is the strongest estimator-absorption control.
2. Matched block-Laplacian integral GP with covariance `B Sigma_Z B^T + F diag(v) F^T + blockdiag(Sigma_eta)`, where `F_(i,g),e=C_(i,e)g_(e,g)`. It exactly absorbs the Gaussian version. A non-Gaussian general process/generator receives the same graph and loading information.
3. Flexible conditional report-risk learning supplied complete operators, margins, physical cuts, loadings, relevant cumulant features and the same fitting-field virtual labels. Preserve the feasible-event constraints and patient-balanced objective [S1].

Use held-out patients **and** prespecified support recombinations (area, boundary length, overlap and reference changes) while exposing every legitimate descriptor to all arms. A test that changes only a categorical label does not test this mechanism. Match model/search budget, uncertainty calibration, query bank, strict ties, missingness and numerical accuracy. A proper-loss win must still translate to the complete calibrated policy; the existing stability bound does not ensure that [S1]. No current cache or closed budget is reopened.

Characteristic evaluation can cost only the touched edges, but matched sparse GP/innovation controls get that same reuse. Fourier inversion or joint report-event integration can remain difficult as report dimension grows; no total runtime advantage follows from avoiding a sampled field.

**Disposition.** Bare process coherence collapses into ordinary conditional-field modeling. The conservative edge/shared-program restriction supplies one falsifiable strengthening and a concrete support-transfer target. It remains a standard structured latent model at the representation level. Advance only a precisely different estimator with a justified nuisance/finite-sample or computational benefit over the same-family controls. Failure of conservation, local independence, fixed loadings, support identifiability, or incremental gain narrows or rejects this component; it does not close N3.

### Local source anchors and boundaries

- [S1] `experiments/N3_METHOD_REVISION/next_method_diagnosis.md`, lines 13-37 and 39-63: candidate probability learner, equally informed feasible-risk controls, stability and role limits. The finite-dictionary identity is assigned elsewhere.
- [S2] `outputs/N3_METHOD_REVISION_RESULTS.md`, lines 38-44: panel-specific ceiling and the remaining physical-support generalization question; `experiments/N3_METHOD_REVISION/failure_attribution.md`: solver identity versus learning-object change.
- [S3] `literature/mechanism_n3_b06.md`, lines 11-25 and 28-36: recorded STFlow, aggregation consistency/CCLE, excursion and shared-factor baselines. These are historical local primary-source reading records, not refreshed literature or exhaustive priority evidence.
- [S4] `experiments/N3_METHOD_REVISION/competition_check.md`: residual mixtures and decision-aware calibrated learning are recorded precedents.
- [S5] `DECISIONS.md`, D034/D056-D058; `coordination/USER_DIRECTIVE_20260925.json`: active method-first scope. All new mathematical statements above are explicit local derivations or marked assumptions; no new external source was read.

