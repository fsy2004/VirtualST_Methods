# C16: query-trained common first/second-moment object

2026-09-27, independent Astra design for root selection. **DESIGN ONLY; no implementation or numerical release.** This is an adaptive within-N3 reconstruction after observed C15-R2 failure. Preserve all C15 sources, attempts, results and its closed budget. Root owns the active plan, execution card and Git. Recovery: `manifests/context_recovery_c16_method_v001.json`.

## 1. Decision and evidence boundary

Select one finite estimator: a common native mean and positive-semidefinite second-moment surrogate trained directly on the unchanged normalized absolute C/G/H losses. Change the mean representation and loss as well as the H object. Do not call the fitted surrogate identified conditional moments, a calibrated law, biological heterogeneity, or a new mathematical invention.

Actual saved `experiments/C15_REAL_NATIVE_R2/run01/descriptive_summary.json` records FAIL_DESCRIPTIVE: candidate C/G/H = 0.4242185411/0.1600274453/0.6838322030; best genuine reference is FULL_NATIVE for C (0.3924054979), IMAGE_CONDUCTANCE for G (0.1595118235), DIRECT_FUNCTIONAL for H (0.2985582184). No primary truth is missing. The direct H advantage occurs in all five evaluation patients; full-native C wins in two, and image-conductance G wins in four. C magnitude error is 0.5880162180 versus FULL_NATIVE 0.5293926880, whereas contrast error is 0.2058216385 versus 0.2097559111. These describe this adaptive packet, not causal diagnoses or population effects.

C15 fitted a native-MSE mean with a section-centered amplitude column. It could not freely rescale the section's predicted level with that column, and its extra morphology term barely changed family error relative to local spatial regression. C16 tests whether (i) lawful level/native directions plus query-aligned fitting improve C/G and (ii) a shared feasible second moment improves measured H beyond a simple nugget and unconstrained direct prediction. An H-only improvement cannot pass the unchanged C/G/H rule.

### Serious alternative considered

A finite coherent field law `Y_k = mu + s B a_k`, with image-conditioned weights `pi_k(X)`, could predict each query by the weighted median of `F_q(Y_k)` and train its pushforward distributions with a proper distribution score. That targets MAE decisions more literally and retains common native samples. It also needs defensible atom directions/amplitudes, weights or a generative fit, and enough patients to distinguish their distributions. Joint atom learning and query medians introduce nonconvex/order-statistic fitting; four fit patients supply little identification, and borrowing another patient's residual map requires an unprovided anatomical transport. It is a serious future alternative, **not** a second candidate or extra test in this card. The selected lift supplies a small convex falsification without cross-patient support alignment. Its restricted decision class can lose to the median law; convexity is a computational reason, not a superiority claim.

## 2. Fixed information and five-column native basis

Use exactly C15 fold0: fit/tune patients `BC24223, BC24044, BC23508, BC23450`; adaptive evaluation patients `BC23270, BC23944, BC23895, BC23377, BC23903`; original eight genes, inherited scales `s_g`, 26 sections, all retained native spots, original four quadrant masks, count normalization and physical-support metadata. No RNA-derived deployment feature, new patient, feature encoder, gene, query, exclusion, or support cap. Fixed original predictor `mu` and original provenance remain unchanged.

For each fitting role T, fit a FULL_NATIVE nuisance `nu_T` by the original 777-feature patient/section/spot-weighted residual ridge, **fixed lambda 1**. This lambda is an adaptive design choice informed by C15, not newly selected inside the screen. Refit its full feature standardizer on T. Apply that same fitted nuisance to both T and its held-out patient. Final fit uses all four fit patients, never evaluation RNA. Thus there are four inner-three-patient nuisances and one final-four-patient nuisance. A final-four-patient nuisance must never enter an inner fold.

The supervised nuisance's predictions on its own T are in-sample stacked features. This is permitted training information but can bias residual fitting and generalization; it is not honest out-of-fold moment estimation. All new controls get the identical nuisance predictions and role boundaries. No final-calibration or likelihood interpretation relies on these residuals. A further nested cross-fit is not part of this minimal predictive screen.

For each section/gene, form dimensionless raw columns

`D_g = [1, mu_g/s_g, (P_sp mu_g-mu_g)/s_g, (P_he mu_g-P_sp mu_g)/s_g, (nu_T,g-mu_g)/s_g]`.

`P_sp`, `P_he` and h0 follow the frozen symmetric-union-four-neighbor rule and fit-only weighted-median bandwidth from C15_PRECISION. The second column is **uncentered at section level**. Standardize each nonintercept column using equal-patient, equal-section, equal-native-spot weights on T, once per gene: subtract its **global fitting-role mean**, divide by its fitting-role population SD. SD <= 1e-12 means a zero column at fit and deployment. Keep the intercept 1. Save all means/SDs/masks and use them unchanged on held-out/evaluation sections. This gives `B_g` with d=5; global centering preserves between-section predicted-level variation. No query-specific standardization is applied to the common native basis.

## 3. Executable common object and readout

For each gene fit `b_g in R^5`, symmetric `M_g in R^(5x5)`, and dimensionless `tau_g >= 0`, subject to

`K_g = [[1, b_g']; [b_g, M_g]] >= 0`.

For any deployment section with its own native support, define

`m_g = mu_g + s_g B_g b_g`,

`S_g = mu_g mu_g' + s_g mu_g b_g' B_g' + s_g B_g b_g mu_g' + s_g^2 B_g M_g B_g' + s_g^2 tau_g I`,

`Sigma_g = S_g - m_g m_g' = s_g^2 [B_g (M_g-b_g b_g') B_g' + tau_g I] >= 0`.

This is 21 free scalars/gene, 168 total, plus fixed nuisances. The Schur complement guarantees feasibility on real-valued native fields. It does not enforce nonnegative log-expression support. Independent gene blocks yield one joint eight-gene field object; cross-gene covariance is unmodelled. No covariance over purportedly aligned spots of different patients is fitted.

For the exact existing linear C/G operator `a_q`, predict `f_q = a_q' m_g`. For H with quadrant population-variance matrix `A_q = diag(w_q)-w_q w_q'`, predict

`h_q = mu_g' A_q mu_g + 2 s_g (B_g' A_q mu_g)' b_g + s_g^2 tr(B_g' A_q B_g M_g) + s_g^2 tau_g tr(A_q)`.

Compute all products with weighted sums and d-by-d matrices; never materialize native n-by-n matrices. Here `tr(A_q)=1-1/n_q` for equal spot weights. `tau_g` is a dimensionless nugget; its native covariance is `s_g^2 tau_g I`. All linear and quadratic readouts are affine in `(b,M,tau)`. The same S evaluates any predeclared union/operator, including secondary between-region H, without separate heads. Retain `H(m)` and the structured/nugget contributions separately.

If these were true conditional moments, h would equal conditional expected H. Under the proposed MAE fitting they are **coherent decision surrogates**, not estimators with that identification guarantee. MAE targets querywise medians, which need not have feasible common moments. A concrete adverse case: a two-spot field takes `(0,0),(2,2),(4,0)` with probabilities `.40,.35,.25`. Marginal median field is `(2,0)` and its population spot variance is 1, while median measured variance is 0. Every feasible moment object with that mean has expected variance >=1. The direct query control can attain those incompatible medians; the common object must compromise. This is an analytical counterexample, not a simulated result. N3 risk release remains separate and uncalibrated.

## 4. Objective, penalty, tuning and solver

For fitting role T, gene g, family F and its question count `n_F=(7,2,4)`, define normalized error using exactly `a_C=s_g`, `a_G=s_g/d_q`, `a_H=s_g^2`. Minimize

`L_T = (1/|T|) sum_p (1/n_sections(p)) sum_section (1/3) sum_F (1/8) sum_g (1/n_F) sum_q |(f_q(theta_g)-F_q(Y_g))/a_qg| + (lambda/8) sum_g [||b_g||_2^2 + ||M_g||_F^2 + tau_g^2]`.

For H, `f_q` means h above. No native-MSE auxiliary term, adaptive family weight or extra covariance penalty is added. Every free coefficient is penalized, including b's intercept. Frobenius penalty is `sum_j M_jj^2 + 2 sum_(j<k) M_jk^2`; do not penalize each stored upper-triangle entry just once. The fixed K00=1 is not penalized. Because M must dominate bb', penalizing M also indirectly shrinks b: this is a chosen joint convex regularizer, not a covariance-only prior. The strictly convex quadratic regularizer plus convex MAE epigraph and PSD constraints gives a unique coefficient optimum (up to numerical tolerance), even when queries do not identify a covariance direction. The unique regularized solution does **not** identify the true covariance.

Select one common lambda in `{0.01,0.1,1}` by four-patient LOPO, minimizing held-out equal-family normalized MAE with the same section/gene/question hierarchy. In every inner role refit nuisance, bandwidth and every standardizer using only its three train patients. Ties within `1e-10` prefer larger lambda. Refit once on all four using the selected lambda, and serialize every fit and choice before any fresh evaluation-label access. Existing observed evaluation outcomes make this an adaptive screen regardless of the new checkpoint.

Proposed solver: CVXPY canonicalization with **CLARABEL**, float64, `max_iter=200`, `tol_gap_abs=tol_gap_rel=tol_feas=1e-8`, `max_threads=1`, no warm-start dependence or solver fallback. Freeze exact installed package versions and all remaining options before release; parent metadata reports CVXPY/Clarabel not yet installed. Their necessary installation is authorized, but this file does not install anything. Use one multi-gene convex problem per role/arm and lambda parameters to reuse canonicalization; no stochastic seed or restarts.

Accept only full `Solved`/CVXPY `optimal`, never `optimal_inaccurate`. Retain backend primal/dual residuals and objective gap; require residuals <=1e-7 and `|primal_objective-dual_objective| <= 1e-7*max(1,|primal_objective|,|dual_objective|)`. Retrieve the raw Clarabel solution through the solve-via-data interface if the high-level statistics omit those fields; do not invent them. Independently recompute the original objective, all epigraph violations, tau nonnegativity, and eigenvalues of each small K. Require normalized original feasibility violation <=1e-7, including `lambda_min(K)>=-1e-7*max(1,||K||_2)`; record the unmodified raw solution and objective. No post-fit PSD projection, H clipping, relaxed tolerance, solver substitution or evaluation-driven repair. A numerical failure is computational uncertainty, not method failure.

## 5. Minimum genuine controls and identity checks

Keep **all ten scientific C15 arm outputs** as immutable source/hash-bound references, including the failed candidate. Reuse means re-score/read saved predictions under identical truths, not re-fit or reopen an old card. Retain original strongest C/G/H references explicitly. An unchanged reference packet must have exactly matching patient/section/gene/question IDs, truth, validity and cost hashes; disagreement is a validity stop.

Fit exactly three new genuine controls with identical T, nu_T, h0, gene/scales, legal B and three-lambda LOPO MAE opportunity:

1. **DIRECT_EXPANDED_MAE.** Separate gene/family direct regressions for normalized residual `r_q=(F_q(Y)-F_q(mu))/a_qg`. Linear feature row: `[1, a_q' mu/a_qg, (s_g a_q' B_j)/a_qg for j=1..5]` (7 entries). H row: `[1, H(mu)/s_g^2, 2 B_j' A_q mu/s_g for j=1..5, c_jk B_j' A_q B_k for j<=k, tr(A_q)]` (23 entries), with c=1 diagonal and 2 off-diagonal. Here `a_qg` is the scalar loss normalization, while `a_q` is the native linear operator. Use fit-only family/gene weighted means and population SDs, with intercept unchanged. **For this direct-feature standardizer only, SD<=1e-12 uses scale1 and retains `(x-fit_mean)` at both fitting and deployment; it does not force the transformed column to zero at deployment.** This preserves the raw feature span even if a feature constant on training sections varies on a held-out section; structurally zero columns remain zero. Native B keeps section2's shared zero-column convention. Save both scaler conventions explicitly. Each family/gene regression minimizes its patient/section/question-weighted MAE plus `lambda ||beta_Fg||^2`, penalizing all coefficients; select its shared lambda by the same equal-C/G/H held-out score. Its function class contains the candidate's readouts, plus independent intercept/amplitude/family flexibility; the different regularized fit need not select the same coefficients. Preserve negative H outputs and all incoherence diagnostics, with no clipping. It is a genuine opponent, not an algebra identity.

2. **COMMON_MEAN_PLUS_NUGGET.** On the identical B, fit b by equal-C/G normalized MAE plus `(lambda/8) sum_g ||b_g||^2`, assigning those two families weight 1/2. With that b fixed, fit each `tau>=0` by normalized H MAE plus `lambda tau^2`, predicting `H(m)+s_g^2 tau tr(A_q)`. Tune the one shared lambda on all C/G/H held-out errors. This isolates query-aligned mean fitting with simple homoscedastic variance completion; it has a coherent common field with Sigma=`s_g^2 tau I`, though its two-stage fit differs from the joint candidate. Save H(m) before its correction as an additional diagnostic, not another selected arm.

3. **MOMENT_NO_CONDUCTANCE.** Exactly the candidate objective/PSD object after dropping only raw column `P_he mu-P_sp mu`; d=4. Refit the retained standardizers/penalty with the stated conventions. It still contains image information through FULL_NATIVE and mu; never label it no-image. This tests added conductance rather than falsely claiming to remove histology.

The candidate must beat these genuine controls as well as the retained originals separately in C/G/H for the same descriptive advancement rule. No candidate-only tuning or learned nuisance is withheld from controls. FULL_NATIVE and DIRECT_FUNCTIONAL remain meaningful actual references; none is an official modern-method reproduction.

**Exactly nine literal checks, without new scientific experiments:**

1. Independent linear/quadratic readout from a saved small moment object agrees with its native algebra.
2. Exactly one tiny actual CVXPY/Clarabel backend solve: d=2, minimize `||b||^2+||M-I_2||_F^2+(tau-1)^2` subject to the same block-PSD and tau constraints. The known optimum is `b=0,M=I_2,tau=1`, objective0. Check the raw backend residual/gap fields, independent feasibility and agreement with that optimum within1e-6; exercise rejected diagnostic branches with literal/mock fields without extra solver calls. This verifies the backend interface before scientific fitting. Also verify the Schur covariance identity algebraically.
3. Zero-covariance limit `(M=bb',tau=0)` equals the deterministic common-field readout.
4. Equal-support union identities hold for the same moment object.
5. C/G loss scaling and gradient-distance cancellation match the frozen operators.
6. Symmetric off-diagonal factor2 is applied in both quadratic readout and Frobenius penalty.
7. Intercept/constant-field H contribution is zero and nugget contribution is `s^2 tau(1-1/n)`.
8. Inner-role exclusions hold for nuisance, bandwidth and native/direct standardizers; uncentered level remains globally rather than section centered; direct constant-training-feature scaling retains deployment variation and the raw feature span.
9. Truth, complete-function availability, IDs and physical union-cost contracts match the frozen C15 references.

A numerical algebra copy is an identity check exempt from the superiority requirement. The three controls above are not identities. Literal correctness supplies no real-data efficacy evidence. These are implementation fixtures, not additional scientific variants or simulated-effect experiments.

## 6. Smallest discriminating test and stop rule

Propose one new, separately frozen local card: the same four-fit/five-evaluation real packet; candidate plus three newly fitted controls plus frozen C15 references. One compound invocation runs exactly the nine required literal checks and, only if accepted, the real screen; zero retry allowance. Five shared 777-feature nuisance fits; per arm 12 inner-lambda and one final fit. Scientific multi-gene solves total at most 65 (candidate13, direct13, no-conductance13, mean+nugget26), plus exactly one tiny deterministic backend fixture solve from literal2, all within the same cumulative cap. No second hyperparameter grid or standalone pilot. No array has been opened and none of these fits has been run by this designer.

Proposed ceiling for root's finite card: 250 whole-process CPU seconds, 450 external wall seconds, 1 GiB peak and 32 MiB new output, one numerical thread, charged cumulatively including fixtures, common preparation, failures and all controls. Installation has a separate logged dependency/size receipt before science release; it is not evidence of scientific performance. Old science remains charged and this proposed suballocation is not automatic permission to consume global balance. No server, encoder execution, raw-cache duplication, dataset expansion or background job is needed. Existing C15 execution took 6.390625 CPU/34.8590394 external wall; that observation does not establish C16 runtime feasibility.

Save immutable nuisance and moment/direct fits before evaluation, full patient/section/gene/question predictions and errors, moment components, choices, solver certificates/residuals, support/validity costs and resources. Preserve per-patient paired changes and C magnitude/contrast subtables. Do not claim five-patient significance. Record training and held-out fit scores to expose nuisance in-sample optimism; a small training error is not a gain.

Apply unchanged descriptive logic: source/role/truth/cost failure => STOP_INVALID; missing required primary truth => UNCERTAIN_APPLICABILITY; any required arm incomplete, solver invalid or cap reached => UNCERTAIN_COMPUTATION; otherwise **strictly lower mean normalized MAE than the best genuine arm separately in each C,G,H** => DESCRIPTIVE_SIGNAL_ONLY, else FAIL_DESCRIPTIVE. A tie is failure, with no post-hoc threshold, family weighting, clipping, patient exclusion or result-selected rerun. If differences are at numerical precision, retain raw gate result but do not claim a robust signal; solver evidence must resolve any claimed strict ordering. A failed candidate closes this finite estimator before more folds/features. No alternative model is automatically unlocked.

Attribution is subordinate to that gate: if only H improves, it fails; if nugget accounts for H, structured covariance has no demonstrated benefit; if expanded direct matches or wins, coherence has no demonstrated predictive value; if no-conductance wins, conductance has no demonstrated addition. If C/G decline while H rises, inspect the common-moment/MAE conflict before adding data or a larger covariance. If all observed differences vanish, stop rather than redescribe the same estimator.

Expected null: if Y=mu deterministically on the registered queries, b=M=tau=0 is feasible with zero loss and penalty, and C16 cannot strictly beat the frozen predictor. If residual dispersion is only a transferable scalar nugget and the mean is already adequate, the simple-nugget control should absorb the benefit; no structured-moment advantage is expected. An adverse case is morphology/support shift that makes the native nuisance direction misleading; another is the explicit incompatible-median example above. Four fit patients may select an unstable regularizer even without a coding defect. The mean+nugget control is essential for exposing C/G harm from covariance/mean coupling. A positive whole-estimator comparison still does not causally apportion benefit among the changed basis, loss and constraint.

Independent final calibration remains n=0, q=+infinity, zero calibrated useful releases for every arm. Original N3 +1-question AND5%, full-control, risk, applicability and real S5 requirements remain unmet/untestable with this packet. A positive descriptive screen only justifies a fresh prospectively frozen comparison and eventually independent calibration/confirmation; it is neither an initial-mainline pass nor an endorsement of publication readiness.

## 7. Source check and untested assumptions

- [Boyd and Vandenberghe, Convex Optimization, Appendix A.5.5](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf): primary book's block PSD/Schur-complement identity checked live. The lift and convexity here are standard algebra adapted to the current target; no novelty claim.
- [Gneiting, Making and Evaluating Point Forecasts](https://arxiv.org/pdf/0912.0902), section2: primary full-text lines230-232 checked live; absolute error elicits a median. This supports the explicit limitation, not an efficacy prediction.
- [Clarabel solver settings](https://clarabel.org/stable/api_settings/) and [CVXPY solver documentation](https://www.cvxpy.org/tutorial/solvers/index.html): current official documents checked for SDP support and the named tolerances. This establishes documented capability, not local installation or a successful solve.

No broad review or ST-method novelty search was performed in this design batch. The previous STFlow/program-space diffusion references already establish that a common stochastic field is not unprecedented. Untested assumptions are transferable native directions, useful low-dimensional covariance/level structure, compatibility of jointly useful C/G/H decisions, and sufficient patient variation to tune 168 regularized coefficients plus nuisances. Measurement noise and omitted structure can both enter tau; neither is identified biologically. All claimed benefit awaits the one real comparison and its strongest genuine controls.
