# C6: a native-support conditional deformation learner

2026-09-25. Owner: method task 01a0d6d3-336f-73f0-a5ac-e74e7b11c480, accepted gpt-6-astra / ultra. Governing plan: v4.3, D061. This is a conceptual specification and analytical comparison, with zero scientific runs. C1/C5 remain frozen. The companion JSON records recovery, source operations, limits and hashes.

## 1. Decision and target effect

Advance one precisely specified adaptation to a finite implementation card: a small conditional Gaussian mixture whose component means and covariances are tied to one shared spatial deformation. Its sole central revision propagates a fixed-dimensional native-null appearance field through that deformation. This uses established deformation/appearance modeling and ordinary likelihood fitting. It needs no new-theorem or priority certificate before a fair test.

The N3 hypothesis is useful reporting on new patients and legitimate native-query combinations at matched patient-level error risk and physical measurement cost. A shared geometry restriction may estimate joint report errors more efficiently than a less structured field model when independent patients are scarce. The native-null revision may reduce false confidence where different unresolved within-support profiles would produce different errors after a warp. Both effects are conjectures. Too much constrained appearance variance can also increase abstention and hurt utility.

Source overlap does not reject this pathway under D061. No improved utility, finite-sample superiority, real deformation defect, latent biological motion or literature-priority claim is established. The next dependency is an implementation and discriminating comparison, not another generic originality audit. The implementation must retain direct native mixtures and a strong nonlinear latent control; the candidate's law is not beyond their expressive capacity.

## 2. Actual observable and physical convention

For each patient, observe the complete native expression vector Y in R^(nG), permitted H&E features X, and registered physical support. Native supervision is H_native=I. Every legitimate linear report A_Q Y is computable from this field by every comparator. No query label is hidden to manufacture an information advantage.

Use one declared assay transformation first; the example models continuous transformed native expression, not count mass or latent abundance. Negative values under Gaussian noise are allowed only on this declared working scale. A count model would require a separate observation layer and a new specification. Weighted averages of transformed expression and transforms of aggregated counts are different estimands. Truth for this card is A_Q applied to measured transformed native values.

The refinement below is an internal computational lift. It is not an acquisition operator for missing native outcomes and supplies no fine measured truth. Let H average J fine cells into n measured supports with known physical weights. Let L0 be a fixed piecewise-constant right inverse, H L0=I. Let N have fixed rank r, H N=0, and N^T M N=I for a declared physical-volume metric M. Its shape, scale and rank are fixed before learning. Enlarging the mesh must not silently add variance degrees of freedom or change the meaning of its fitted amplitude.

Use a scalar pullback f(T(s)), with exact overlap matrix

`W_ij(T)=|C_i intersect T^(-1)(C_j)| / |C_i|`.

It averages a piecewise-constant scalar over destination fine cell C_i. H W L0 is consequently an exact finite support map under the chosen lift. Coverage requires T(C_domain)=C_domain or a separately declared boundary rule. The construction below has fixed endpoints and no padding. Row sums are one; weighted columns need not conserve mass. Density pushforward would instead require the appropriate Jacobian. Spatially transformed log expression is not molecular transport.

The updated hub note `coordination/hub/C6_SUPPORT_GAUGE_NOTE.md` v002 governs the smoothness caveat: a piecewise-constant overlap map need not be differentiable. Its example F(delta)=max(delta,0) has symmetric-displacement mean h/2. Classical almost-everywhere gradients miss interface crossings. This learner uses exact overlap and exact mixture centering throughout; it claims no Taylor remainder for the piecewise-constant lift.

## 3. One complete small parameterization

The implementation fixture has domain [0,3], three native unit intervals, two equal fine halves per native interval (J=6), and two fixed gene/program channels G=2. H has entries 1/2 on each native pair; L0 duplicates each native value onto its pair. M=(1/2)I_6 in these physical units. The three columns of N_sp contain (1,-1) on their respective fine pairs and zero elsewhere, so H N_sp=0 and N_sp^T M N_sp=I_3. This explicitly fixes refinement scale and rank. Choose the fixed program vector g=(1,1)^T/sqrt(2), shared with controls. Other gene panels/programs require training-only construction and a new frozen configuration.

Use exactly three deformations, indexed k in {-1,0,1}:

`T_k(s)=s+k d sin(pi s/3), d=1/4`.

They are smooth, preserve endpoints, and have derivative at least 1-d*pi/3>0. Each is a valid invertible map of the domain. W_k is the exact area-overlap scalar map. Compute inverse-boundary locations by monotone root finding to a registered tolerance; account for this numerical error. No sampled Gaussian displacement can escape the domain. The same k acts on both channels and every report in the patient field. This is an uncertainty representation, not a recovered physical displacement.

The frozen mean mu(X) is a 3 by 2 native matrix. Define m_k=vec(H W_k L0 mu) using node-major vectorization, pi_k(X)=softmax_k(beta_k^T h(X)), and mbar=sum_k pi_k m_k. Here h has three entries: an intercept and two permitted, prespecified frozen H&E summaries. Their exact real-data extraction depends on the eventual encoder/source contract; a small artificial implementation supplies these three inputs directly. Center/scale features using the fitting role only. The reference component beta_0=0 leaves six fitted beta coefficients.

Define D_k=(H W_k N_sp) tensor g, a 6 by 3 matrix, and b=(1,1,1)^T/sqrt(3) tensor g. The non-geometric covariance is

`Omega=I_3 tensor diag(sigma_1^2,sigma_2^2)+tau^2 b b^T`.

The complete generative rule is

`k | X ~ Categorical(pi(X)); zeta ~ N(0,gamma^2 I_3); eta ~ N(0,Omega)`,

`Y=mu + (m_k-mbar) + D_k zeta + eta`.                                      (1)

Conditional on X, k,zeta,eta are mutually independent. One common draw defines the complete field. Non-geometric node and shared-program errors are retained. Unrestricted state errors can violate this family; they must not be forced into a motion explanation.

The direct fixed-lift transfer is gamma=0. Adding D_k zeta is the **one central revision** used in C6. At k=0, D_0=0; a native-null appearance perturbation has no native effect without deformation. At other k it can become observable. This is a constrained shape/appearance model whose native predictive consequences can be fitted; it does not identify the true hidden fine profile. Norm/rank/area scaling make gamma a defined model parameter rather than an arbitrary mesh artifact.

There are ten learned scalar parameters: six beta coefficients and sigma_1,sigma_2,tau,gamma. For standardized expression units, the initial implementation may use beta in [-5,5], sigma_g in [10^-3,10], tau,gamma in [0,10]; these are prospective numerical bounds, not empirically validated biology. Fix them in the run card. The mean, support, d, H,L0,N_sp,g,b and feature extractor are fixed. All arms receive the same objects or their derived native matrices.

For the C7 stage A generic vector interface, use H_full=H tensor I_2, L0_full=L0 tensor I_2, W_full=W tensor I_2 and N_full=N_sp tensor g. Its current Euclidean-normalized prototype uses N_Euc=N_full/sqrt(2). The identical law then uses gamma_Euc=sqrt(2)gamma here. Either convention is legitimate when explicit; the normalized basis and gamma cannot be changed independently. Stage A is a mathematical API, not the physical-scale fixture or fitted comparison.

Exact centering ensures E(Y|X)=mu(X). E(k)=0 alone would not ensure this. Pi-dependent centering is included in likelihood derivatives. Any arm using another family must match this frozen-mean contract or explicitly be classified as a different mean learner.

## 4. Likelihood, fitting and complete report law

The native law is the ordinary finite mixture

`p_theta(y|X)=sum_k pi_k(X) N_6[y; mu+m_k-mbar, Sigma_k]`,

`Sigma_k=Omega+gamma^2 D_k D_k^T`.                                          (2)

Sigma_k is positive definite because sigma_g>0. For a stack A of all report rows, the exact pushforward is

`Law(A Y|X)=sum_k pi_k N[A(mu+m_k-mbar), A Sigma_k A^T]`.                    (3)

Redundant report rows can yield singular projected covariance; use the native full-rank Gaussian or a rank-reduced report basis. Do not add artificial noise to make a singular report covariance invertible. Never draw a new k or zeta independently for each query.

Fit theta by bounded patient-balanced native negative log likelihood,

`L(theta)=(1/P) sum_p { -log p_theta(Y_p|X_p)/(n_p G) } + lambda ||beta||_F^2`. (4)

For the fixed three-node fixture n_p=3. With multiple slides, specify their joint block law or average slide losses within patient; the latter is composite fitting, not a claim of conditional slide independence or extra patients. Set lambda prospectively, or choose from a tiny frozen list using independent patient tuning with equal opportunities for all arms. The native field likelihood may use the full observed field even when certain report patterns are excluded from query-specific optimization. This does not create unavailable report outcomes for controls.

A concrete implementation uses Cholesky/log-sum-exp likelihood and bounded optimization, e.g. L-BFGS-B with five deterministic starts and at most 300 iterations each. Starts, tolerance and failure handling must be frozen, shared where applicable, and charged to the next resource card. There is no claimed global optimum for mixture fitting. Check objective/gradient/finite probabilities and retain all failures. No optimizer was run in C6.

Training roles are separate: fit/tune the mean and preprocessing; freeze them; fit residual-law parameters; select settings using tuning patients; freeze the full score; calibrate on separate eligible patients; evaluate on untouched patients. A valid cross-fitting alternative needs its own role argument. Four historical R0 residual patients per fold do not establish conditional learning rates, and incompatible folds cannot become one calibration cohort.

Deployment inputs are X, native supports, fixed mean pipeline, fitted theta and query descriptors. No target RNA, RNA-derived target features or target-patient MAP warp are used. Integrate over the image-conditioned prior pi, rather than aligning the new patient using its RNA. Training posterior responsibilities may aid optimization but are not deployment observations.

For the small model, native likelihood costs O(K(nG)^3) using dense factorization, with K=3 and nG=6; low-rank identities can reduce larger costs but whole-slide scale is unknown. Query probability may be computed using mixture Gaussian rectangle integration or common field draws at a declared numerical error. Compilation, inverse-map accuracy, factorization, draws and event evaluation count for every arm. Ordinary Gaussian/mixture software can implement the same inference.

## 5. Report event and N3 outcome

For each predeclared report Q with rows a_Qj, predict zhat_Q=A_Q mu and define the adequate-error event

`E_Q={max_j |a_Qj(Y-mu)| / epsilon_Qj <= 1}`, with epsilon_Qj>0.

Use `r_theta(X,Q)=P_theta(E_Q|X)` from the single native law. Direction/molecular meaning and required point-estimate margin are specified by Q before outcome access. A report may contain a regional contrast and a regional program level; all rows have actual native weights. The event concerns the stated tolerance around reported values, not proof of a biological state.

For the existing max-bad patient calibration rule, T_p=max over Q whose E_Q is false of r_theta(X_p,Q), using T_p=-infinity when no report is bad. With m exchangeable independent calibration patients and frozen complete family/score, take rank ceil((m+1)(1-alpha)), with +infinity if this exceeds m; release Q only when r_theta>q. The same procedure applies to every arm. The rank argument controls a new patient's probability of any excessive-error released report under its exchangeability assumptions, not all molecular sign errors. Approximate numerical scores require a declared treatment and consistent calibration/deployment implementation; their model probability is not automatically a coverage guarantee.

Primary eventual utility is patient-mean total weight of correctly released useful reports subject to the predeclared patient error target and physical budget. Measure costs on the union of native supports requested by released reports, avoiding double charging overlap. Use the same deterministic budget selector and tie rule for every arm. Include abstention, bad releases, unavailable truth, total report count, physical cost and computational cost. Fixed-q curves and artificial calibration are developmental behavior, not real clinical/molecular guarantees. At alpha=.05 the historical split rule needs at least 19 eligible calibration patients for one finite rank, not proof of adequate study size.

## 6. Analytical consequences and falsification

**Shared nonlinear dependence beyond covariance.** The independent challenge uses exact native interval averages of f_1(s)=2+s and f_2(s)=1+s^2 with common xi~Uniform[-d,d]. Centered errors are r_v1=xi and r_v2=2x_v xi+xi^2-d^2/3. Thus Q_v=r_v2-2x_v r_v1=xi^2-d^2/3, and for separated u,v, cum(r_u1,r_u1,Q_v)=4d^4/45. The event {r_u1>d/sqrt(3),Q_v<0} has zero probability without node noise but positive probability under matched Gaussian and marginal-matched independent factors. The witness uses a declared known smooth profile, not fine truth recovered from native averages. It explains why shared curvature can matter. It is not itself the new fixed-refinement implementation fixture.

A C1 model with independent local edges, independent nodes and Gaussian global nuisance cannot produce that remote mixed cumulant on the three-node chain. **Full C1 with a non-Gaussian global Z=(xi,xi^2-d^2/3) can reproduce it exactly.** The explicit free quadratic decoder in the challenge must therefore remain a strong control. Such representational containment does not prove equal finite-sample estimation, and is not a rejection under D061.

**Native-null appearance witness.** On a separate explicitly periodic two-native-cell/four-fine-cell analytical fixture, let H average adjacent halves, N have Euclidean-orthonormal alternating columns (1,-1,0,0)^T/sqrt(2) and (0,0,1,-1)^T/sqrt(2), W_0=I and W_1 be a cyclic shift of one fine cell. This Euclidean normalization belongs only to this algebraic fixture; it must not be substituted for the physical normalization in section 3. Then D_0=0 and

`D_1 D_1^T=(1/4)[[1,-1],[-1,1]]`.

With constant mean, P(k=1)=p, zeta variance gamma^2 and independent native noise variance sigma^2, the contrast Z=(1,-1)(Y-mu) has conditional variances 2sigma^2 and 2sigma^2+gamma^2. Its marginal variance is 2sigma^2+p gamma^2, and fourth cumulant is 3p(1-p)gamma^4. Geometry can activate a native-null component even when the mean deformation signal vanishes. A covariance-matched Gaussian misses this mixture; a non-Gaussian single-edge or native variance-mixture model can reproduce it. This witness verifies the mechanism algebra, not unique superiority. Periodicity is a declared toy boundary, not the real-tissue boundary rule.

**Nulls.** Gamma=0 gives the ordinary fixed-lift deformation learner exactly. W_k=I for all k makes D_k=0 and m_k=mu, leaving Omega. For a differentiable linear observation map J xi and Gaussian xi, a tangent Gaussian with matched mean, covariance and complete non-geometric residual/dependence is identical. With a bounded discrete latent, linearization alone need not be Gaussian: use the same latent prior to isolate curvature. A report with A D_k=0 for all k and A(m_k-mbar)=0 cannot benefit from this geometry. These null reports stay in the panel.

**Hostile cases.** Gene-specific independent shifts violate a shared k even with identical marginal errors; independent factor controls can win. Non-geometric amplitude/state variation can resemble the warp and confound the decomposition. If true hidden fine variation lies outside the chosen N or its distribution is non-Gaussian/dependent on k, the covariance rule can be wrong. If gamma=0 in truth, fitting it can waste scarce patient information and reduce useful reporting. Boundary artifacts, wrong support/transform, high non-geometric noise and uninformative H&E features can erase the benefit. Preserve every case rather than selecting favorable supports.

No latent identification theorem is required to compare the observable law. Conversely, predictive success cannot establish a unique biological mechanism. The exact lift and residual restrictions are assumptions to falsify, not facts learned from the complete native labels.

## 7. Nearest actual mechanisms and strongest controls

New reading used exactly four focused queries and six primary open/find operations; two opens were blocked. No source text cache or PDF was saved. The companion JSON contains the operation-level log. This is a targeted mechanism check, not an exhaustive 2026 literature freeze.

| Actual source and read depth | Inherited mechanism and implication |
|---|---|
| [Ashburner et al., An algorithm for learning shape and appearance models without annotations](https://arxiv.org/html/1807.10731), returned v1, 2018-07-27; Methods 2 through 2.1.1, equations 2-19. Formal 2019 DOI metadata located but final body not reconciled. | Appearance a=mu+W_a z and velocity v=W_v z share latent factors; warped appearance enters likelihood. Gaussian priors, regularization, geodesic deformation and interpolation are explicit. Ordinary shape plus appearance is therefore inherited. Its model is a direct-transfer foundation. The inspected sections did not establish the particular H N=0 restriction used here; this is not a priority claim. |
| [Shu et al., Deforming Autoencoders](https://arxiv.org/html/1806.06503), arXiv 1806.06503/ECCV 2018 lineage; Intro and Methods 2/2.1/2.4, equations 1-6; returned version suffix unavailable. | Separate appearance/deformation decoding, common warp, reconstruction and regularization supply an actual image-model control. Do not label a shape/appearance decoder new. Our valid one-dimensional warp is proved directly; no borrowed claim about positive Jacobian diagonals is needed. |
| [GPSA formal 2023 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10482692/), DOI 10.1038/s41592-023-01972-2; freshly read Main/Results, inherited C1 Methods depth; a fresh Methods open was blocked. | Slice-specific GP coordinate warps followed by GP phenotypes/LMC already couple alignment and multifeature prediction. Target RNA used for alignment would violate this card's H&E-only deployment contract. Compare an appropriately restricted adaptation or label different information explicitly. |
| [STFlow arXiv 2506.05361v1](https://arxiv.org/html/2506.05361v1), inherited C1 sections 2-3.4/equations 2-9/Algorithms 1-2, no new C6 read. | H&E-conditioned joint field generation is an essential realistic competitor. Joint samples can generate all native reports. Do not claim the candidate alone supplies a coherent joint law or that this is the latest STFlow version. |

The complete small comparison needs the following parallel controls, with native fields, X, support, g, mean, preprocessing, query descriptors/augmentation and reasonable fitting resources shared:

1. Fixed-lift ordinary deformation, gamma=0, and an ordinary deformation-plus-appearance arm with unconstrained appearance modes. Do not deny the actual predecessor an appearance term.
2. Native direct Gaussian mixture using the same pi and component centering, with fixed normalized native covariance bases in place of D_k and comparable learned scale count. Supply the geometry-derived matrices as permitted inputs. A stronger arm may learn its bases with clearly reported extra parameters and equal tuning opportunity.
3. A representation-granted native mixture with covariance exactly Omega+gamma^2 D_k D_k^T. It is algebraically identical to (2), so serves as implementation/representation identity control. Equality is expected and does not invalidate a useful task adaptation.
4. Same-prior linearized deformation where a valid smooth lift exists, full mean/covariance Gaussian, C1 with Gaussian global nuisance, and stronger C1 with a flexible nonlinear global factor. For exact-overlap maps, do not create an invalid classical derivative at a kink.
5. Parameter-matched nonlinear latent field, plus a stronger flexible decoder under a reported capacity/search budget. The challenge's free quadratic decoder is a concrete curvature comparator. A Gaussian-mixture native covariance control is the concrete revision comparator; parameter count alone does not guarantee fairness.
6. A flexible report-risk learner with complete descriptors and feasible event constraints, including a fully augmented query control whose exposure is labeled. GPSA/STFlow and suitable strong H&E predictors with downstream uncertainty belong in the later realistic comparison, not a misleading six-dimensional reproduction claim.

One fully specified strong native control for the first fitting card keeps the same six beta coefficients, Omega and component means, but replaces gamma^2 D_k D_k^T by gamma_k^2 D_k D_k^T for k=-1,+1. The identity component has D_0=0. This is an eleven-parameter native mixture, containing the ten-parameter candidate. Give it shrinkage toward gamma_-=gamma_+ chosen with the same tuning allowance, including exact tying as a permitted setting. It can express the candidate and heterogeneous hidden-appearance amplitudes. This control tests whether hard tying helps scarce-patient estimation beyond a strong regularized native model; an identical selected rule is a valid equality result. It is additional to, not a substitute for, the free native-basis/nonlinear controls at realistic scale.

## 8. Minimal next implementation card, not executed

The next hub-owned card should give Sol the section 3 ten-parameter fixture and equations (1)-(4), plus the existing child analytic fixtures only as mathematical checks. Interfaces: native_overlap(T,support), native_log_density(theta,X,Y), complete_report_probability(theta,X,A,epsilon), patient_score_and_selector. No real encoder is needed for the first computational fixture: h is a supplied permitted three-vector. Every numerical tolerance and optimizer start is registered before generation.

First implement identities H L0=I, H N_sp=0, physical norm, valid T, row coverage, exact centering, full report pushforward, shared draws and gamma=0/native-mixture identity. Check one independently calculable probability/moment and boundary case. These are behavior checks, not performance evidence.

Then freeze one fit/tune/evaluation patient-count setting, one context distribution, three processes and a small fixed seed set under a separately declared wall/CPU/memory cap. Processes: (i) shared deformation with nonzero native-null appearance, (ii) gamma=0/identity null, (iii) gene-specific shifts or native state-mixture errors not following D_k. Use the same data across arms. No parameter or outcome search after inspection. Retain null reports and supports that cancel D_k. A supportive candidate-generated process is only a correctness/inductive-bias test; the hostile process and eventual real patients are essential.

Freeze optimization/tuning/evaluation operator-pattern fingerprints. Include a regional union, a signed regional contrast and a two-member joint error event; all derive from the same native field, and evaluation-combination outcomes remain mathematically available to every arm. Label the fully augmented control honestly. Query family and split use geometry/H&E and a fixed rule, not residual outcomes.

For the artificial fitting test, compare candidate, gamma=0, direct native covariance mixture, exact native-mixture identity arm, and a free nonlinear latent model. Report held-out joint-event proper loss, probability error where the artificial law is known, abstention/utility at matched risk and physical cost when valid artificial calibration roles are provided, and total fitting/inference cost. The exact identity arm should match within numerical tolerance; a discrepancy diagnoses implementation. A gain over gamma=0 alone does not meet the mainline objective. The primary decision is whether any useful-reporting benefit survives the strong native/nonlinear controls without excess risk/cost; surrogate-loss gain alone is insufficient.

If the candidate matches or loses to the direct native model, preserve that result and diagnose optimizer error, weak-information regime, wrong support law or absence of a useful restriction. Do not add a second C6 revision, more seeds, favorable queries or new modules automatically. A missing outcome advantage is not a reason to demand new mathematics. A next design card requires a concrete changed hypothesis.

This frozen comparison design is sufficiently specific to prepare implementation, but actual numerical resource caps, patient counts and real feature extraction belong in the next finite card. Original S5 still needs a lawful, patient-identified small real development comparison. Existing R0 cannot provide final calibration by relabeling or pooling. No current source acquisition or server task is requested by this specification.

## 9. Checkpoint claims and remaining dependency

Established analytically: a complete native mixture learner with ten fitted parameters; exact report law and mean preservation; valid bounded one-dimensional deformations; a physically normalized native-null appearance restriction; nonlinear and geometry-activated dependence witnesses; exact identity/null controls and concrete hostile cases. Source learning identifies inherited shape/appearance and joint-field machinery. The hub's corrected nondifferentiable-overlap caveat is incorporated.

Unknown: fitted predictive benefit, robust risk/cost utility, learnability with available independent patients, correct real support/lift/noise assumptions, two-dimensional/whole-slide scaling, clinical or biological interpretation, and literature priority of the task-specific restriction. No scientific result was produced. The next action is a separately frozen Sol implementation/falsification card targeting the N3 effect with the specified controls. This method branch freezes at the C6 checkpoint and launches no experiment.
