# C5: conditional frequency estimation and a controlled report-law approximation

2026-09-25. Parent: PLAN v4.1 L0/WP2/C5. Owner: method task `01a0d6d3-336f-73f0-a5ac-e74e7b11c480`, accepted Astra ultra. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. This is a text-only mathematical checkpoint. No outcome array, experiment, simulation, scientific program, new literature retrieval, installation, server or Git mutation was used.

## Disposition

The mixed-cumulant lead has a useful finite-frequency replacement, but the resulting conditional one-step estimator is ordinary empirical-characteristic-function (ECF)/GMM machinery. Its bias correction is real; a distinct N3 fitting advantage has not survived. Correctly specified efficient likelihood or optimal GMM can use more information and cannot be dismissed by an invariance argument.

The **one central revision** developed after this absorption is an inference rule: after any common full-law fit, replace a selected subset of weak compound-Poisson boundary components by covariance-matched Gaussian increments, with a bound for **every event of the complete report vector**. This gives a precise approximation-error/operation-count tradeoff under a genuine Gaussian-smoothing condition. It retains Gaussian and node nuisance in the report law. It is compatible with all ordinary fitters and does not establish a statistical fitting advantage, prior-art novelty, measured end-to-end acceleration, patient utility or calibration. The hub may evaluate this as a bounded inference candidate; it is not an accepted N3 architecture.

## 1. A complete observable model and target

For a first exactly specified model, observe one complete native residual pair per independent patient at a fixed permitted context `x`, or a genuinely sufficient stratum. Native observation is `H=I`. Supports, assay transform, area weights, fixed point predictor and gene/program loading are identical for every arm. Absorb those weights into the known vector `l=(l_1,l_2)`; an oriented same-program edge has opposite signed entries. Define

`R = G + l Xi + (Eta_1,Eta_2)^T`,

`G ~ N(0,Sigma)`, `Xi = a(N_+ - N_-)`, `N_+,N_- independently Poisson(lambda/2)`,

`Eta_i ~ symmetric Cauchy(0,gamma_i)` independently, with all components mutually independent.

Here `a>0` and `l` are fixed; `lambda,gamma_i>=0` and `Sigma` positive semidefinite are fitted. Cauchy node errors make the no-moment frequency construction explicit, not a claim about tissue errors. A zero location is a model assumption, not a consequence of subtracting a fitted mean; a later nonzero conditional location must be fitted and retained. More general independent node laws are allowed in the cancellation and approximation derivations, but a complete fit then needs their law as an additional nuisance model. Unknown mark magnitudes or a free mark distribution change the identification problem.

The full characteristic function is

`phi_theta(s,t) = exp[-(Sigma_11 s^2 + 2 Sigma_12 st + Sigma_22 t^2)/2`

`                         - gamma_1 |s| - gamma_2 |t| + lambda{cos[a(l_1 s+l_2 t)]-1}]`. (1)

It is positive and nonzero at every finite frequency. Thus it specifies the full pair law, including the nuisance required for tail probabilities. A physical report matrix `A` gives `Z=A R`; a registered report is a Borel event `B_Q` of `Z`, with the fixed mean prediction, margins, directions and positive weights included in the event definition. Its score is `r_theta(x,Q)=1-P_theta(Z in B_Q|x)`. The same latent draw supplies every member of the report. Within-span queries are computable from every native training pair; no comparator is deprived of their outcomes or descriptors.

For the graph extension used in Section 5, replace `l Xi` by `sum_e F_e Xi_e`, with fixed `F_e=C_e tensor g_e`, mutually independent symmetric compound-Poisson edges, and independent node vectors. A genuine conditional Gaussian vector `G` remains. `A` is patient-specific on the measured physical support. Weighted transformed-value additivity is not molecular mass conservation; unobserved finer supports remain assumption-driven.

## 2. What the fourth-moment and finite-frequency estimators actually require

### 2.1 Mixed cumulants: a target can exist while its naive estimator has infinite variance

With conditionally centered `U=R_1,V=R_2` and the relevant mixed moments finite,

`K_22 = E(U^2 V^2)-E(U^2)E(V^2)-2 E(UV)^2 = l_1^2 l_2^2 lambda a^4`. (2)

Gaussian cumulants and independent node terms cancel. This is classical algebra. The Cauchy example in (1) does not satisfy the moment requirements, so (2) cannot be applied there. With independent Student-type node errors having finite second but infinite fourth moments, the mixed target in (2) can still be finite while `Var(U^2 V^2)` is infinite. More precisely, root-n finite-variance analysis needs the variance of the actual mixed-moment influence function: `E(U^4 V^4)<infinity` together with the needed lower moments is sufficient. Separate marginal eighth moments are sufficient but not always necessary. Unbiased k-statistics remove finite-n product bias, not an infinite influence variance. Empirical centering needs its own mean-estimation terms; it cannot be ignored for a general asymmetric law.

Conditioning precedes cumulant subtraction. For zero-mean conditionally Gaussian nuisance with variances `v_1(X),v_2(X)` and covariance `c(X)`, raw pooling creates

`cum(W_1,W_1,W_2,W_2) = Cov(v_1,v_2)+2 Var(c)`.

Thus many heterogeneous edges/patients are not replicates at a fixed conditional law. Cross-fitting does not make a misspecified context sufficient.

### 2.2 The hub frequency identity and an actual estimator

Let the six frequencies be `(2s,2t),(2s,0),(0,2t),(s,t),(s,0),(0,t)` and coefficients

`alpha=(1,-1,-1,-4,4,4)`, `L=sum |alpha_j|=15`.

For `m_j(x)=E[exp(i omega_j^T R)|X=x]`, write

`T(m)=sum_j alpha_j log|m_j| = c(s,t) lambda(x)`, (3)

`c=h(2s,2t)-4h(s,t)`,

`h(s,t)=cos[a(l_1 s+l_2 t)]-cos(a l_1 s)-cos(a l_2 t)+1`.

Taking log modulus suffices for this symmetric edge target and avoids arbitrary complex-log branches; it does not identify general asymmetric edge laws. Independent node CFs must be nonzero at all six frequencies. Under (1) this is automatic, but magnitudes can be extremely small. For the signed unit edge and `s=t`, `c=-16 sin^4(as/2)`, so a negative interaction stencil is compatible with positive intensity. Near zero, the signal is fourth order. Zero loadings, zero/aliased frequencies and rank-deficient multiple-edge designs identify no individual intensity. The hub's independent identity/domain check contains the full algebra and conditioning counterexample.

For the simple fixed context, set `hat m_j=n^-1 sum_p exp(i omega_j^T R_p)`. A plug-in estimate is `hat lambda=T(hat m)/c`; a minimum-magnitude diagnostic and `|c|` threshold must be declared before its use. Empirical values crossing a magnitude threshold are an explicit unavailable/ill-conditioned result, not evidence of zero intensity. Nonnegative constrained refitting may be used, but the unconstrained estimates and model discrepancy must remain available.

Here is a concrete correction for heterogeneous conditioning. Fit conditional CF regressions `hat m_j(X)` on independent nuisance-training patients, then on score patients form

`S(R,X;hat m)=T(hat m(X)) + sum_j alpha_j Re{[exp(i omega_j^T R)-hat m_j(X)]/hat m_j(X)}`. (4)

On an independently scored patient, conditional on the nuisance fit, the exact conditional mean bias relative to `T(m)` is

`sum_j alpha_j Re{log[hat m_j/m_j] + m_j/hat m_j - 1}`. (5)

If `|m_j|>=rho>0` and `|hat m_j-m_j|<=rho/2`, the locally defined log ratio gives

`|E(S|X,fit)-T(m)| <= (2/rho^2) sum_j |alpha_j| |hat m_j-m_j|^2`,

`Var(S|X,fit) <= 4 L^2/rho^2`. (6)

The first-order regression error cancels: for `u=(hat m-m)/m`, `log(1+u)-u/(1+u)` is bounded in modulus by `2|u|^2` when `|u|<=1/2`. Bounded complex exponentials give the variance bound. Dividing by `c` multiplies bias by `1/|c|` and variance by `1/c^2`. At one fixed context, averaging `n_score` independent score patients divides this variance bound by `n_score`. It does not divide by the number of dependent edges. This finite conditional argument uses an honest split. General cross-fitted fold averages reuse training patients across folds and require their own dependence/asymptotic argument.

For a small specified intensity regression `lambda_beta(h(X))>=0`, solve patient-balanced moments based on `S-c(X)lambda_beta(h(X))`, without dividing by small `c(X)`. Full `X` must suffice for the nuisance CF even if the intensity depends only on a local descriptor `h`. Root-n behavior would require suitably small squared nuisance error (typically an `o(n^-1/4)` regression rate in the relevant norm), nonvanishing CF magnitudes, well-conditioned moment design, and patient-level regularity. Four residual-role patients supply no credible general high-dimensional conditional-rate assertion. Truncating denominators keeps a program finite but changes (5); errors outside the stated event need explicit accounting.

### 2.3 A complete ordinary fit, not just an intensity number

Model (1) is identifiable from the six population log magnitudes whenever `st c != 0`. After `lambda=T/c`, let

`b_1(u)=log|phi(u,0)|-lambda{cos(a l_1 u)-1}`.

Then `Sigma_11=[2 b_1(s)-b_1(2s)]/s^2` and `gamma_1=[b_1(2s)/2-2 b_1(s)]/|s|`; use the corresponding axis for `Sigma_22,gamma_2`. Finally `Sigma_12=[lambda h(s,t)-D(s,t)]/(st)`. These identities show where the retained nuisance law comes from in this small class. They do not imply a stable estimator, and a recovered non-PSD covariance is a model/estimation failure, not permission to omit covariance from report probabilities.

A valid ordinary implementation is constrained ECF minimum distance on these and any predeclared additional frequencies:

`hat theta = argmin_(theta in Theta) [bar z-phi_theta(Omega)]^* W [bar z-phi_theta(Omega)] + kappa R(theta)`, (7)

where real/imaginary components are stacked, `Theta` enforces nonnegative rates/scales and PSD `Sigma`, and an explicit tie rule/compact parameter domain ensures a defined solution. `W=I` is basic ECF fitting; a regularized inverse covariance of whole-patient moment vectors is a two-step GMM control. Frequency bank, regularization, weights, conditional class and selection patients must be shared fairly. Full likelihood of the convolution law, joint projected likelihood with whole-support anchors, and composite likelihood are additional actual fitting procedures. Projection that removes an edge or the needed shared law must not be the sole control.

Equations (3)-(7) supply a complete estimator map and nuisance fit, but they do not produce an N3-specific fitting innovation. An ordinary GMM implementation using (4) has the same estimating equations, not merely the same representational capacity. In a correctly specified regular finite-dimensional model, efficient likelihood or optimal GMM can be more efficient than a single nuisance-annihilating stencil. With one scalar intensity and known nuisance, multiplying its estimation error by a report derivative also multiplies every estimator's local MSE by the same constant; it cannot create different optimal weights. A bounded CF score is a useful improvement over an unstable raw fourth moment in heavy tails, but the ECF control receives exactly that improvement.

## 3. Absorption result and the one revision it motivates

The attempted distinction was Gaussian/node-nuisance removal followed by a conditional first-order correction. Its actual equations are standard one-step/GMM equations. Conditional model misspecification, near-zero CFs and weak frequency response remain. It is therefore not promoted as a new estimator.

The single constructive revision changes **which non-Gaussian components need to be evaluated at deployment**, with a specified approximation error. It uses a shared complete fitted law rather than independently shrinking each report's intensity. This avoids claiming uniform tail improvement from fewer jumps and avoids treating unneeded latent intensity precision as the report objective. It changes inference, not the patient information or statistical model-fitting budget.

## 4. Exact shared-law approximation and its bound

Fix one complete registered family represented by a finite vector `Z=A R`. Reduce redundant rows by an exact linear basis first, retaining the map from this basis to every report; call its dimension `k`. For a fitted graph law, put

`d_e=A F_e`, `S=A Sigma_G A^T`, and assume `S` is positive definite in these coordinates.

`S` must be a Gaussian component **actually present independently in the original fitted law**. It cannot be manufactured from the covariance of the jumps about to be removed. Other Gaussian noise can be included. Arbitrary independent node errors and retained edge terms remain as additional convolution factors. The positive-definite statement below has a directional extension: if `S` is singular, replace only edges with `d_e in range(S)`, use the inverse on that range (equivalently `S`'s Moore-Penrose inverse), and keep every edge with a component outside that range exact. Gaussian differentiation then occurs only in its genuine supported subspace; the other report coordinates remain in the event. Small positive eigenvalues still make the bound large. Numerical rank decisions require a declared conservative tolerance and cannot be used to invent positive smoothing.

Choose one subset `J` of edges, fixed given the fitted parameters, image/support and complete family, and replace, for every `e in J`,

`d_e a_e (N_e+ - N_e-)` by `d_e a_e sqrt(lambda_e) Z_e`, `Z_e~N(0,1)`.

This defines one valid common field law and hence a common report-vector law. Reversing edge orientation changes no symmetric-mark law. The replaced component has identical mean and covariance; if the node law lacks a covariance, this statement concerns the finite-variance edge/Gaussian component, not a nonexistent total covariance. All retained Gaussian and node terms are still sampled/evaluated.

Define

`b_e = lambda_e [a_e^2 d_e^T S^-1 d_e]^2 / sqrt(24)`.

For **every Borel event** `B` of the complete vector,

`|P_theta(Z in B)-P_tilde_theta,J(Z in B)| <= min(1, sum_(e in J) b_e)`. (8)

This is a locally derived Gaussian-smoothing/Lindeberg bound using standard Taylor and Gaussian identities, not a claim of a new general theorem. The independent Astra challenge checked the derivation and conservative constant.

Proof. For one edge interpolate its jump intensity from `lambda` to zero while adding Gaussian variance at rate `lambda a^2 d d^T`. All other components, including the original independent `N(0,S)`, remain. Smooth the event indicator by this fixed Gaussian: `f_B(z)=E[1_B(z+G_S)]`. The interpolation derivative is the expectation of

`lambda{(a^2/2) D_d^2 f_B(z) - [f_B(z+ad)+f_B(z-ad)]/2 + f_B(z)}`.

Symmetric Taylor expansion bounds its magnitude by `lambda a^4 sup|D_d^4 f_B|/24`. Differentiating the Gaussian convolution gives

`sup_z |D_d^4 f_B(z)| <= (d^T S^-1 d)^2 E|H_4(V)| <= sqrt(24)(d^T S^-1 d)^2`,

where `V~N(0,1)` and `H_4(V)=V^4-6V^2+3`, whose second moment is `24`. Integrate the interpolation over `[0,1]`. Replace several independent edges successively and apply the triangle inequality; the same base `S` remains at every step. This proves (8) without moments of the independent node noise. Smooth-generator differentiation is justified by bounded Gaussian-convolution derivatives and finite compound-Poisson intensity. The bound is invariant to invertible changes of report coordinates.

## 5. The actual inference rule, uncertainty and complete cost

Fix a numerical approximation tolerance `epsilon` before outcome-dependent selection. It is not patient risk `alpha` and never changes `alpha=.05`. Fit a complete law by a registered ordinary fitter, or use the exact same fitted parameters across inference arms. Then:

1. Compile the full declared family to `A`, exact row dependencies and `d_e`. Remove edges with `d_e=0` or `lambda_e=0` in **both** arms; internal-edge cancellation or a zero-rate component alone is not a gain.
2. Compute the genuine Gaussian covariance `S`. Keep unsmoothed edge directions exact; use the directional extension above for eligible edges, or conservatively fall back to exact inference for a singular matrix. Do not add a variance floor after fitting to force eligibility. A positive-floor model used during fitting is a distinct shared modeling assumption whose bias remains.
3. Form `b_e` from (8). With equal edge-operation costs, sort positive `b_e` ascending and take the largest prefix with sum at most `epsilon`. This maximizes the number of removed components under that unit-cost proxy. General actual-cost weights require a declared knapsack/heuristic rule; the error bound survives any selected subset satisfying its budget, while claimed optimality does not.
4. Compile `S_tilde=S+sum_(e in J) lambda_e a_e^2 d_e d_e^T`. Evaluate the common approximated vector using this Gaussian, the retained exact compound-Poisson edges and the unchanged node laws. Use the same joint draw for all events. A different family may trigger a newly declared recompilation, but outputs from different recompilations are not asserted to be marginals of one globally invariant approximate process.
5. Return the score with its approximation allowance and condition flags. Save the selected subset, `S`, budget sum, model/family fingerprints and numerical integration rule. The exact law and original parameters remain available.

For one family the approximating characteristic function is

`tilde Phi_A(t)=exp[-t^T S_tilde t/2]`

` * product_(e notin J) exp[lambda_e{cos(a_e d_e^T t)-1}]`

` * product_v phi_Eta,v((A E_v)^T t)`.

This specifies complete report-tail probabilities, not just `lambda`. Selection is based on the complete vector, not a report-by-report modification of the same shared edge. A family too large/high-rank to admit cheap whitening can erase the benefit; this cost is part of the comparison.

The fitting, inner-selection and evaluation operator-pattern memberships remain those required by PLAN v4.1. Fitting the native field does not imply fitting a held-out report-specific loss, but full-query augmentation controls must be retained where feasible and their exposure labeled honestly. Deployment compilation can use evaluation geometry/descriptors after the learning rule is frozen; it cannot use evaluation RNA to choose edges, tolerance, frequencies or parameters. A new patient using a seen operator rule and an unseen operator composition are different transfer claims.

### Fitting error, numerical error and calibration are separate

Equation (8) is conditional on a fitted law. If its unknown discrepancy from the true report law is `Delta_fit` in event probability, the approximation error relative to truth is at most `Delta_fit+epsilon`; the construction provides no bound on `Delta_fit`. Estimating a small intensity or a smoothing covariance inaccurately can invalidate a claimed truth-level bound while leaving a fitted-law bound correct.

With `B_MC` independent common model draws and `L` fixed report events, ordinary Hoeffding/union bounds give simultaneous Monte Carlo error at most `sqrt[log(2L/delta)/(2B_MC)]` with probability at least `1-delta`. Reports need not be independent. Extra calibration/deployment patients require the corresponding union accounting if a uniform numerical statement is desired. This is numerical integration uncertainty, not independent patient evidence. Exact or deterministic integration is a matched control when feasible.

A fair comparison fixes the **total** numerical probability tolerance `e_total`, not merely the same draw count. The exact sampler can devote all of it to Monte Carlo error. An approximator spending `epsilon<e_total` on (8) has only `e_total-epsilon` left for Monte Carlo error. Under this conservative common bound, its required draw count is larger by the factor `[e_total/(e_total-epsilon)]^2`; allocating half the error allowance to approximation requires four times as many draws. Extra node and report-event work on those draws can erase a per-draw edge saving. The displayed operation example is therefore favorable only after this factor and compilation amortization are included. Neither arm may quietly use a looser probability tolerance.

At the same frozen fit, a uniform score error `e` changes complete max-bad statistics and a finite fixed-rank split quantile by at most `e` each. Strict decisions therefore agree outside a `2e` score-gap band, subject to identical family/empty-event semantics. This deterministic comparison does not show that enough patients have useful gaps. A frozen approximate score can also be calibrated in its own right under the ordinary patient assumptions. R0 has no independent final-calibration role; none is created here.

### Strong computational controls and costs

Use an ordinary exact latent sampler with the same compiled supports. It may either draw each distinct edge's two Poisson counts, or superpose all jumps: `N~Poisson(sum_e lambda_e)`, then draw edge/sign marks using a precomputed categorical/alias table. It may aggregate identical signed jump vectors/intensities exactly. Repeated signs are symmetric; opposite vectors of the same magnitude can merge. The baseline chooses the cheaper valid route. Do not compare against needlessly repeated event simulation or a dense native-field generator when query-native sampling suffices. Full/projected/composite likelihood and ECF/GMM arms can all use the proposed approximation; any fitting comparison must give them that right.

Let `M` be the number of distinct active nonmergeable jump vectors, `Lambda=sum lambda_e`, `M_ret` and `Lambda_ret` their retained analogues. Conventional exact draw work is governed by the smaller of per-edge count generation and superposition work, roughly `k min(M,Lambda)` component operations per draw, in addition to Gaussian, node and event evaluation. This is an operation model, not a measured library runtime or universal lower bound. Approximation replaces that term by `k min(M_ret,Lambda_ret)` plus the Gaussian-vector cost. It incurs whitening/factorization, edge weights, sorting and covariance compilation, conservatively `O(k^3+M k^2+M log M)`, before any draw. Node sampling, all event tests, conditional-model fitting, parameter selection, calibration, I/O and memory remain charged. Competing Fourier/inversion methods, discrete convolution/FFT where applicable, saddlepoint approximations and standard normal-approximation tools also matter; their complete matched comparison and prior-art check are not done in this zero-network card.

An essential approximate control is ordinary global/local small-jump Gaussian replacement, with the same complete projected coefficients, genuine Gaussian anchor, error budget and selection/compilation rights. A global native-coordinate jump cutoff and a report-projected cutoff can differ in which edges they retain, but withholding projected coefficients from the former is not fair. If this control uses the same Gaussian-smoothing charges and subset rule, it is algorithmically identical to Section 5. That is an explicit absorption possibility, not evidence of a win over it. The bound and supportive operation example distinguish controlled approximation from a conventional exact sampler; they do not yet distinguish this task-specific application from the strongest existing approximation method.

## 6. Supportive, null, adverse and absorption cases

**Supportive analytic operation regime.** Take one scalar report with genuine base Gaussian variance one, zero additional node noise, `M` independent rate-one edges, known jump magnitudes one and distinct nonmergeable projected loadings `d_e=g_e/sqrt(M)` with `1<=g_e<=2`. These coefficients can arise from a prespecified scaled contrast of two equally weighted sets of measured atoms and distinct frozen image/program loadings; no extra supervision is used. Edge variance stays between one and four, while

`sum_e b_e <= 16/(sqrt(24) M)`.

All edges can therefore be replaced at that tolerance. After compilation, conventional per-edge or superposition sampling needs order `M` component work per draw and Gaussian sampling needs order one. Identical loadings would instead merge exactly into one compound-Poisson term, so they are explicitly excluded from this operation example. This derives a conditional operation-count reduction with nonnegligible aggregate edge variance; it is not an experimental speed result, a lower bound against every sampler, or a scientific performance comparison. Many repeated draws are needed to amortize compilation. A generic smoothing-based Gaussian approximation can obtain the same bound; N3 priority is unverified.

**Null/absorption cases.** With Gaussian edges the Gaussian control is exact. If `A F_e=0`, every competent compiler already discards that edge. Identical jumps can merge exactly. Low total intensity favors the superposition sampler without approximation. A single scalar-intensity sensitivity only rescales estimator MSE and creates no new GMM estimator. A same-family fitter using the same approximation yields the same inference result; the gain belongs, if measured, to a reusable inference rule rather than an exclusive estimator. Large node/event/fit costs can dominate all saved edge work.

**Adverse smoothing and family cases.** With no genuine Gaussian smoothing, a pure fixed-jump lattice law and its nondegenerate Gaussian replacement can have total variation one: the event consisting of the lattice has probabilities one and zero. Thus jump covariance cannot be substituted for the base `S`. Near-singular `S`, a few large projected jumps, a high-dimensional complete family, or a tiny required tolerance can force exact inference. A larger family may reveal a direction hidden by a single convenient report; subset selection must be recomputed for the complete registered family. Correlated edges, dependence on the Gaussian/node components, non-symmetric unknown marks, and an incorrectly fitted law invalidate the stated derivation or require a new one.

**No tail dominance.** The hub's analytic example compares `J=4(N_+-N_-)`, `N_+,N_-~Poisson(1/32)`, with `G~N(0,1)`. Their means and variances agree. At absolute margin one, `P(|J|>1)<P(|G|>1)`; at margin three the ordering reverses. See `coordination/hub/C5_REPORT_LAW_NOTE.md` for exact elementary bounds. The inference rule controls an absolute discrepancy; it never treats Gaussianization as a uniformly conservative or beneficial probability change.

## 7. What this checkpoint establishes and the exact next dependency

| Item | Status |
|---|---|
| Complete small native model and report law | Specified in (1), including Gaussian/Cauchy nuisance and physical query pushforward; assumptions explicit |
| Conditional cancellation and one-step correction | Derived; classical characteristic/GMM machinery; no fitting novelty |
| Finite-patient consequence | Bounded score variance and quadratic conditional-regression remainder under nonzero-CF and split assumptions; raw moment estimator can have infinite variance |
| Single revised inference rule | Fully specified subset Gaussian replacement for a complete report vector; one common approximated law per declared family |
| Supportive error/cost consequence | Bound (8), exact null/adverse cases and a conventional operation-count separation; no runtime measurement |
| Strong fitting/inference controls | Same native fields/descriptors/conditioning/query rights; ordinary full/projected/composite likelihood, ECF/GMM, Gaussian, flexible field/risk; exact superposition/grouped sampler and applicable inversion controls |
| Innovation, true-model accuracy, utility, scale | Unresolved; no priority, finite-patient advantage, calibrated utility or journal-level claim |

The **next precise dependency** is a hub disposition of this one inference target: determine whether error-controlled, covariance-preserving replacement of independent boundary jumps gives a material complete-pipeline benefit beyond existing Gaussian/Lindeberg/compound-Poisson approximation procedures, at a declared complete-family tolerance, against grouped/superposed exact sampling and applicable inversion. A bounded next card should first reconcile that exact prior-art/algorithm distinction, then, if retained, freeze the common fitter or oracle-parameter contract, family/rank, smoothing assumption, candidate and strongest-control algorithms, deterministic error allowance, supportive/null/adverse cases, measured pilot resource cap and no-outcome implementation scope. It need not demand a theorem of superiority. No such run or new search is authorized by this artifact.

If the hub concludes that standard approximation already absorbs this rule, retain the cancellation/bound as reusable tools and return to a different central N3 learning mechanism. Do not rename the same fitter or add another report loss. This does not close N3. Current C5 ends at the first checkpoint with an explicit inference candidate and unresolved originality/whole-pipeline value, rather than forced architecture acceptance.

## Evidence and resource boundary

Inherited source scope: frozen C1 `INNOVATION_BRIEF.md`, `PRIMARY_SOURCE_NOTES.md`, `SEARCH_LOG.json`, and `challenge/operator_process_challenge_v1.md`; the parent Brier review; validation map/role ledger. No new external paper was opened, and source depth/priority limitations remain as recorded there. Additional live local mathematical inputs are the hub's `C5_CHARACTERISTIC_IDENTITY_CHECK.md`, `C5_REPORT_LAW_NOTE.md`, and the reused Astra challenger's new `C5_FINITE_FREQUENCY_CHALLENGE_v001.md/json`. These are independent checks of local algebra, not scientific validation or literature novelty evidence.

The companion JSON binds recovery hashes, accepted model provenance, timings, original frozen-file hashes, actual zero-run resource use, changed-file ownership, checkpoint status and unresolved points. Frozen C1 artifacts remain untouched. Only the hub integrates core files or Git.
