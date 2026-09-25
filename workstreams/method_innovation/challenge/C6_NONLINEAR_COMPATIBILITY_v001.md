# C6 nonlinear compatibility: an explicit native-support witness and its limits

2026-09-25. Independent Astra ultra challenge, PLAN v4.2 / L0 / WP1-WP2 / C6. This is a new bounded conceptual card; C1/C5 remain frozen. No network, outcome read, scientific program, simulation or experiment. The hub owns general support/gauge/mean analysis and the parent owns the complete learner and primary-source comparison. This note supplies a small exact nonlinear witness, fair controls and a minimal future comparison.

**Live amendment D061 / PLAN4.3:** success means improved N3 reporting/generalization at matched information, risk and total cost against strong actual controls. Borrowed deformation theory and ordinary likelihood are allowed. The equivalences below localize effects and define controls; they are not originality vetoes or a prerequisite for bounded implementation.

## 1. An explicit finite native observation law

Take three measured one-dimensional native intervals I_v of equal width h=1/4 centered at x_v in {-1,0,1}. On the declared enlarged domain [-2,2], fix two scalar profiles

`f_1(s)=2+s`, `f_2(s)=1+s^2`.

They are prescribed model inputs in this analytical fixture, shared by every arm. Let a single patient-level translation xi~Uniform[-d,d], 0<d<=1/4, act as T_xi(s)=s+xi. Every moved native interval remains in the declared domain. This invertible translation is used as a scalar-field pullback, with no density or biological-transport interpretation. Exact native averaging gives

`F_v1(xi)=2+x_v+xi`,

`F_v2(xi)=1+x_v^2+h^2/12+2x_v xi+xi^2`.  (1)

This is an integrated-support calculation, not evaluation at an interval center. Write v2=E(xi^2)=d^2/3. Define a mean-preserving conditional error law around the same fixed predictor mu for all arms:

`Y_v = mu_v + [F_v(xi)-E F_v(xi)] + eta_v`,

where independent node vectors eta_v are also independent of xi. A complete first learner can use eta~N(0,sigma^2 I_6), sigma>0; the zero-noise limit is used only for exact discrimination. Thus

`r_v1=xi+eta_v1`,

`r_v2=2x_v xi+(xi^2-v2)+eta_v2`.  (2)

Centering is part of this declared error model, not an automatic consequence of a zero-mean displacement. The hub's support/mean note supplies the general caveat. In vector notation, fixed known vectors a,b satisfy

`r=a xi+b(xi^2-v2)+eta`,

with entries a_v1=1, a_v2=2x_v, b_v1=0, b_v2=1. Every report operator A has one joint law

`A r=(A a)xi+(A b)(xi^2-v2)+A eta`.  (3)

The same xi and eta draw must serve the entire report family. Report truth remains the specified linear operation on actual native observations. Within-span query labels are available to every native-field learner.

## 2. A dependence signature beyond matched covariance

Define the observable linear contrast `Q_v=r_v2-2x_v r_v1`. Without node noise,

`Q_v=xi^2-v2=(r_u1)^2-v2` for every u,v.  (4)

The shared displacement therefore imposes a curved relation across genes and supports. It is stronger than smoothness or covariance matching. Symmetry gives Cov(xi,xi^2-v2)=0, while

`Var(xi)=d^2/3`, `Var(xi^2-v2)=4d^4/45`.

Consequently the full covariance is

`Sigma=(d^2/3) a a^T+(4d^4/45) b b^T+sigma^2 I`.

A Gaussian with precisely this covariance has no mixed cumulants above order two. In contrast, for distinct nodes u,v,

`cum(r_u1,r_u1,Q_v)=Var(xi^2)=4d^4/45 > 0`.  (5)

The calculation uses E(xi^4)=d^4/5 and E(xi^2)^2=d^4/9. It remains true with arbitrary independent node vectors having the required moments: no single node term reaches both u and v, so it contributes no such mixed cumulant. Independent additive joint Gaussian nuisance also leaves (5) unchanged.

A genuine first-order approximation retains only `a xi+eta`, even if it receives the exact same bounded, non-Gaussian xi law. Its Q_v contains only node noise and its mixed cumulant is zero. Thus this discrepancy is caused by curvature, not solely by replacing a uniform latent variable with a Gaussian. The exact remainder here is `b(xi^2-v2)` after centering; its magnitude is O(d^2).

For a threshold-report example, let u and v be distinct nodes and consider

`B={r_u1 > d/sqrt(3), Q_v < 0}`.

Under the zero-noise shared-translation law P(B)=0: the first inequality forces xi^2>d^2/3. Under the full covariance-matched Gaussian, r_u1 and Q_v are independent and

`P_G(B)=[1-Phi(1)]/2 > 0`.  (6)

This event uses two legitimate linear native queries and fixed thresholds. A stronger marginal-matched control draws U,V independently Uniform[-d,d] and uses `r=a U+b(V^2-v2)`. Its r_u1 and Q_v have the exact same individual distributions as the candidate, yet

`P_ind(B)=(1-1/sqrt(3))/(2 sqrt(3)) > 0`.

Therefore the witness can distinguish dependence even when those report marginals agree. For independent Gaussian node noise with sufficiently small positive sigma, the gap persists by convergence of event probabilities: the limiting laws put no mass on either event boundary. No numerical value of the allowable sigma or finite-patient power is claimed.

### What an independent-edge comparator can and cannot explain

On the three-node chain, endpoints u=-1 and v=1 share no edge. A model consisting of independent local edge innovations, independent node noise and a joint **Gaussian** global term has zero mixed cumulant in (5), because no independent non-Gaussian component touches both endpoints. Its covariance can still be matched.

That qualification is essential. C1 allowed a flexible non-Gaussian patient factor Z. Choosing `Z=(xi,xi^2-v2)` with the loadings a,b reproduces (2) exactly. An unrestricted nonlinear latent field can do the same. Thus (5) does not reject the full flexible C1 family, and withholding that global-factor control would manufacture a distinction. The constructive restriction is the tying of these dependent latent effects to one shared displacement and the known profile derivatives, not an inability of all latent models to represent the resulting law.

## 3. Supportive, exact-null and hostile cases

**Supportive case.** Equations (1)-(6), with an appreciable curvature term and small independent noise, provide a clear joint-report gap against tangent and marginal-/covariance-matched controls. They support testing the shared nonlinear restriction. They do not establish a real deformation defect, a finite-sample advantage or originality.

**Exact null cases.** If both fixed profiles are affine, their native warp map is exactly linear in xi; a tangent model receiving the same latent law is identical. If the profiles are constant, a bounded translation has no observable effect and all variation is eta. With Gaussian eta, the covariance-matched Gaussian is then exact. More generally, any report satisfying A b=0 removes this particular curvature contribution, so nonlinear inference cannot improve that report through this mechanism. The latter is an exact same-query null and should not be excluded from the test panel.

**Hostile case: gene-specific state/displacement effects.** Keep the same marginal translation width but use independent xi_1,xi_2~Uniform[-d,d]:

`r_v1=xi_1+eta_v1`,

`r_v2=2x_v xi_2+(xi_2^2-v2)+eta_v2`.

At the middle node Q_0=r_02, the pair `(r_u1,Q_0)` has the same single-query marginals as the shared model and zero covariance in both, but its mixed cumulant is zero and event B has the positive independent probability above. A learner forcing one displacement predicts the wrong dependence despite fitting the marginals. The two-latent control can use the same d and sigma parameter count; the difference is the sharing assumption, not extra labels. This is a concrete failure caused by gene-specific variation that need not be interpreted as actual movement.

**Mechanism nonidentification.** A purely non-geometric state model `a Z_1+b Z_2` with the joint law `(Z_1,Z_2)=(xi,xi^2-v2)` is observationally identical to the supportive case. Neither cumulants nor report outcomes can distinguish those mechanisms. The candidate must be evaluated as a predictive restriction, not a recovered biological deformation.

**Noise/patient limitation.** Independent node noise can leave the population cumulant intact while making its empirical variance large. Positive population separation does not imply detection from four residual patients per fold. A test should evaluate fitted joint probabilities/proper loss and retain patient-level variation, not declare success because a third-order population moment exists.

## 4. Ordinary fitting and honest nonlinear controls

With known profiles and eta~N(0,sigma^2 I), the shared model has an implementable per-patient likelihood

`p_(d,sigma)(r)=(1/(2d)) int_(-d)^d Normal_6[r; a z+b(z^2-d^2/3),sigma^2 I] dz`.  (7)

A one-dimensional quadrature implements the integral; patient-mean log likelihood is the ordinary fitting objective. At H&E-only deployment, only the fitted conditional d(X), noise parameters, fixed profiles and support metadata may be used. RNA can inform fitting roles but cannot provide a target-patient warp. This is a concrete probabilistic deformation likelihood; the fitting engine itself is inherited.

The nearest comparison is an ordinary probabilistic deformation model using the same native integral map and prior. It is an identical/matched-architecture control, and localizes any observed gain to representation rather than a special optimizer. Whether this exact representation already exists must be decided from actual primary mechanisms; generic containment alone is insufficient. Existing C1 primary notes establish probabilistic shared alignment and joint field generation as precedents, while the parent owns the new deformation-source reads.

A small **free quadratic latent decoder** is particularly informative:

`r=a beta_1 U+b beta_2(U^2-1/3)+eta`, `U~Uniform[-1,1]`.

Its curvature coefficient is unconstrained. The uniform translation subfamily is beta_1=d, beta_2=d^2. It exactly contains the supportive law without interpreting its latent variable as a warp. Give it the same a,b/profile information, noise, native fields and quadrature/tuning budget. Do not force a universal approximator argument when this concrete two-coefficient model already tests the relevant alternative.

For exact parameter parity in an analytical microcomparison, fix the same known noise level for all arms and let the translation model learn `(d,kappa)` with symmetric density `p(U) proportional (1-U^2)^(kappa-1)`, kappa>0, on [-1,1], using xi=d U and exact E(xi^2)=d^2/(2kappa+1). Compare it to the two free decoder coefficients `(beta_1,beta_2)` above. Uniform truth is kappa=1. Both use one scalar latent and two learned parameters, but distribute flexibility differently. This fixture does not provide known noise in real data: a future real comparison must learn the same noise family for all arms and report actual parameter/search/cost differences. Also retain the stronger decoder with additional latent-law flexibility instead of treating raw parameter equality as sufficient fairness.

A free nonlinear decoder victory would reject the hard geometric tying for that setting. Equality could show that the restriction loses little, or merely insufficient power. A shared-deformation victory would support a useful inductive restriction at the tested sample size; it would not prove prior-art novelty or biological identification. Modern joint generators and fully informed report-risk learners remain necessary at later realistic scale.

## 5. The smallest meaningful future implementation comparison

No implementation is authorized or executed here. A separate finite card could use exactly the three native intervals/two profiles and the supportive, affine-null and independent-gene hostile laws above. The minimum interfaces are `native_map(z, profiles, supports)`, `patient_likelihood(parameters, r)`, and `joint_report_probability(A, margins, parameters)`. One-dimensional quadrature suffices for the shared/free-decoder models; independent-gene likelihood factorizes into corresponding low-dimensional integrals.

Freeze one training-patient count, repetitions/resource ceiling, nuisance settings and parameter/search ranges before generated or real outcomes are inspected. Compare shared deformation, same-base tangent, full covariance-matched Gaussian, marginal-matched independent factors, the free quadratic decoder and the ordinary-deformation identity arm. The oracle laws first verify the exact null and report contradiction; patient fitting then tests estimation. An oracle comparison alone cannot establish learning superiority.

Use native fields equally, a predeclared optimization/tuning/evaluation operator split, and a strong fully augmented query control with its exposure labeled. Include at least the nonlinearity-sensitive pair in (6), a legitimate support union/contrast, and an A b=0 null. Evaluate proper joint-report loss, the explicit event-probability discrepancy and noise sensitivity. Preserve all cases; do not select a favorable support after observing errors. Independent patients are the inferential units. These artificial checks would establish only mathematical/implementation behavior; original S5 still requires appropriate real-patient falsification and a later operational comparison requires valid separate calibration.

## 6. Exact remaining ambiguity: known lift versus native observations

Equation (1) is valid under its explicitly supplied quadratic profiles. It does not claim that native averages identify those profiles. An unobserved perturbation V with H V=0 can satisfy H T_xi V != 0 after translation, changing the predicted report law without changing undeformed native averages. Thus the curved witness survives exact measured-support integration **conditionally on the chosen lift**, not arbitrary hidden-lift uncertainty. This is a fixture assumption to expose equally to every arm, not a source of measured fine truth.

The parent's final single revision is probabilistic native-null lifting, not a robust ball: `Y=mu+(H W_k L0 mu-weighted_mean)+H W_k N zeta+eta`, with `H N=0`. A common latent zeta and geometry state k supply the whole report vector. If zeta is Gaussian with covariance Lambda and independent Gaussian eta, the conditional component covariance is `H W_k N Lambda N^T W_k^T H^T+Sigma_eta`. Geometry can therefore reveal uncertainty invisible to unwarped native averaging and produce a mixture with geometry-dependent covariance. The polynomial witness is a useful known-lift ablation; it does not establish that this extra uncertainty is learned from native data. The actual prior, fitting restrictions and direct controls are the parent's learner scope.

**Disposition under D061.** The exact nonlinear witness and null/hostile cases define a useful small test. Flexible global factors and ordinary deformation models are strong controls and permitted building blocks. The next dependency is the parent's fully specified probabilistic native-null learner followed by a bounded implementation comparison of target report error and complete cost. No originality certificate is required. Whether the added support-uncertainty treatment improves N3 outcomes remains an empirical question; no advantage is claimed here.
### Local anchors

`coordination/hub/C6_COUPLED_GEOMETRY_PROMPT.md` and PLAN4.2 define the new representation card. `coordination/hub/C6_SUPPORT_GAUGE_NOTE.md` supplies the authoritative local support/scalar-density/mean caveats. C1 `INNOVATION_BRIEF.md`, model (1), report law (3), and its control table establish the independent-edge and flexible-global baselines; `PRIMARY_SOURCE_NOTES.md` records the previously read GPSA/STFlow/latent-process precedents and their depth limits. C5 `C5_ESTIMATOR_DERIVATION_v001.md` and its frozen challenge establish why the earlier estimator/inference route is closed. All new equations here are explicit researcher derivations; no new source or empirical result is asserted.

