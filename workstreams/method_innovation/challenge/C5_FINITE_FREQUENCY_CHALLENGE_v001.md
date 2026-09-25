# C5: finite-frequency correction, estimator absorption and joint-law approximation

2026-09-25. Independent Astra ultra challenge under PLAN v4.1 / L0 / WP2 / C5. Text and symbolic reasoning only. The hub's Sol worker owns elementary D/K stencil algebra and logarithm domains; these are not rederived here. Frozen C1 files are unchanged. The companion JSON records full recovery, model acceptance, time and zero scientific execution.

## 1. Exact one-step bias and a conditional variance bound

Fix a held-out patient and condition on the nuisance-training sample and the full allowed X. Let Z_j=exp(i omega_j^T R), m_j=E(Z_j|X), real alpha_j, and T(m)=sum_j alpha_j log|m_j|. Take the hub's already specified cancellation target T(m)=c(X)lambda(X) as given. The proposed pseudo-outcome is

`S = T(mhat) + sum_j alpha_j Re[(Z_j-mhat_j)/mhat_j]`.

Its exact conditional mean bias relative to T(m) is

`B(X)=sum_j alpha_j {log|mhat_j/m_j| + Re[m_j/mhat_j-1]}`.  (1)

In particular, the conditional derivative of E(S|X) with respect to mhat at mhat=m is zero: the derivatives of the log and reciprocal terms cancel. This is a standard one-step/orthogonal correction, not exact debiasing.

Assume |m_j|>=rho>0 and |mhat_j-m_j|<=rho/2 for every selected frequency. The entire segment between m_j and mhat_j then has modulus at least rho/2. Taylor expansion of log|z| around mhat_j gives remainder bounded by `2|mhat_j-m_j|^2/rho^2`; its linear term is Re[(m_j-mhat_j)/mhat_j]. Hence

`|B(X)| <= (2/rho^2) sum_j |alpha_j| |mhat_j-m_j|^2`.  (2)

No sign of the bias is asserted: complex perturbations and signed stencil coefficients allow either sign. Conditional correlations between frequencies must not be discarded. By Minkowski and E|Z_j-m_j|^2=1-|m_j|^2,

`Var(S|X, training) <= [sum_j |alpha_j| sqrt(1-|m_j|^2)/|mhat_j|]^2`

`                     <= 4 [sum_j |alpha_j|]^2/rho^2`.  (3)

The raw CF observations are bounded, so this conditional bound needs no fourth or eighth moment of R. It does need the nonvanishing-CF and nuisance-accuracy event. Bounded observations alone do not stabilize division near a CF zero. Clipping mhat denominators cannot establish the assumed lower bound on the true m.

For S/c(X), bias is divided by |c(X)| and variance by c(X)^2. A uniform result needs |c(X)|>=c0>0, or an explicitly restricted target. Regressing the multiplied equation `S ~= c(X)lambda_theta(h(X))` can avoid literal division but cannot create information where c is near zero.

### Conditioning and patient roles

Estimating a pooled CF given only a local edge descriptor is generally wrong: `log E[phi_X|h]` does not equal `E[log phi_X|h]`. Conditional Gaussian mixtures can generate the apparent non-Gaussian signal. The proposed score addresses nuisance-estimation error only if m_j estimates the CF conditional on the full relevant X, or a proved sufficient reduction. After constructing the corrected target, regression to h can estimate a justified conditional average or a correctly specified lambda_theta(h); it cannot retroactively fix omitted conditioning.

Patient cross-fitting prevents a patient's outcomes from training that patient's nuisance fit. It does not supply a conditional-regression rate. For a regular integrated target with fixed rho, c0 and coefficients, the usual root-n one-step argument requires an appropriate nuisance squared-error remainder o(n^(-1/2)), typically L2 error o(n^(-1/4)), together with the other target/empirical-process conditions. Pointwise estimation of lambda(X) additionally needs a regression model or smoothing assumptions. The simple n^(-1) averaging variance statement applies directly within an independent held-out fold given its training sample; general cross-fit dependence needs its own argument. Repeated edges/reports remain clustered within patients.

## 2. Actual same-family estimator absorption

**Empirical CF / one-step GMM.** The displayed score is exactly ordinary one-step estimation of a smooth conditional-mean functional. An ordinary characteristic-function GMM control receiving the same stencil, conditioning model, sample splits and correction reproduces it. This is an estimator identity, stronger than a function-class argument. A plain plug-in control deliberately denied the correction is insufficient.

For several corrected stencil targets S_k with E(S_k|X)=c_k lambda up to nuisance remainder, let Omega be their conditional covariance. At a fixed context, any linear unbiased contraction w satisfies w^T c=1 and has variance w^T Omega w. The optimal contraction is

`w*=Omega^(-1)c / (c^T Omega^(-1)c)`,

with the appropriate identifiable-subspace inverse if necessary. Its variance is `(c^T Omega^(-1)c)^(-1)`. Same-family optimally weighted GMM must receive covariance estimation/regularization rights. For a single scalar lambda and differentiable scalar report probability p(lambda), local squared report error is `p'(lambda)^2` times lambda MSE. This common factor cannot change the optimal weights when p' is nonzero. Target weighting alone is therefore not a new scalar-estimation rule. Multiple parameters, nonlinear finite-sample bias and regularization can change a target-specific tradeoff, but ordinary target-risk/penalized GMM controls can implement that tradeoff too.

**Full/projected likelihood.** With a correctly specified regular finite-dimensional nuisance family, full-likelihood estimators retain information beyond finitely many CF moments; there is no general efficiency dominance for this score. A same-family projected/composite likelihood remains a necessary control, given the same complete joint projections and anchors. Unknown arbitrary node distributions may make ordinary parametric likelihood misspecified or expensive. That is a potential robustness/cost regime, not a win established by comparing against the wrong likelihood. Population cancellation still requires full-X conditioning and mutual conditional independence. The complete nuisance law remains necessary for report probabilities even if lambda is identified.

**Finite-sample limits.** Very small |c|, nearly zero |m|, high-dimensional X, few independent patients and covariance-weight estimation can erase the bounded-observation benefit. Matched GMM can choose stable frequencies, shrink weights and cross-fit too. No estimator advantage is established by equations (1)-(3).

## 3. Covariance-preserving intensity shrinkage: validity and a hostile report

For a fitted joint model with independent Gaussian covariance Sigma_G, independent symmetric compound-Poisson edges of rates lambda_e and known jumps a_e F_e, and retained independent node laws, replace rates by gamma_e and set

`Sigma_G(gamma)=Sigma_G + sum_e (lambda_e-gamma_e) a_e^2 F_e F_e^T`.  (4)

This defines one valid joint law if all gamma_e>=0 and Sigma_G(gamma) is positive semidefinite. Componentwise 0<=gamma_e<=lambda_e guarantees this when Sigma_G is already PSD. More generally, fixing the Gaussian-plus-edge total covariance V requires

`V - sum_e gamma_e a_e^2 F_e F_e^T >= 0`.

Arbitrary per-query rates gamma_e(Q) do not define one common field. Two identical operator rows with different shrinkage produce different marginals for what must be the same random variable. A rate vector chosen once for an entire predeclared report bank can be coherent; changing the bank then changes the declared fitted-law contract.

With total covariance fixed, the log-CF sensitivity to gamma_e is

`b_e(t)=cos(a_e F_e^T t)-1+(a_e F_e^T t)^2/2 >= 0`.

This is O((a_e F_e^T t)^4) near zero. Its sign does not order tail probabilities. A hostile example is a scalar symmetric compound-Poisson xi with unit jumps and lambda=epsilon, no other noise. Full Gaussian replacement has the same variance epsilon. For the report event B={R>1/2},

`P(xi in B) >= (epsilon/2) exp(-epsilon)`

from exactly one positive jump, whereas the replacement tail is `1-Phi(1/(2 sqrt(epsilon)))`, exponentially smaller as epsilon approaches zero. Thus Gaussian transfer can severely understate a legitimate threshold-event risk while preserving covariance exactly. Negative results cannot be repaired by giving each threshold its own law.

## 4. Parent's single inference revision: a valid Gaussian-replacement bound

The parent subsequently sharpened the revision to an inference rule: fit the same full law ordinarily, then replace a fixed subset E0 of edge laws for **one complete report vector Z=A R**. This separates the approximation question from fitting superiority.

Assume a genuinely present independent Gaussian component G0~N(0,S) in the report vector, with S positive definite after reducing redundant linear coordinates. For replaced edge e set d_e=A F_e and let xi_e be symmetric compound Poisson with rate lambda_e and jumps +/-a_e. Replace d_e xi_e by an independent Gaussian with covariance `lambda_e a_e^2 d_e d_e^T`. All other components retain their laws. Then the parent's conservative bound is correct:

`sup_B |P(Z in B)-P(Z_tilde in B)|`

` <= min{1, (1/sqrt(24)) sum_(e in E0) lambda_e [a_e^2 d_e^T S^(-1)d_e]^2}`.  (5)

Here B ranges over Borel report events. A short independent derivation is as follows. For a smoothed indicator f_B(x)=P(x+G0 in B), Gaussian differentiation and the fourth Hermite polynomial give

`sup_x |D_d^4 f_B(x)| <= E|H4(N)| ||S^(-1/2)d||^4`

`                        <= sqrt(24) (d^T S^(-1)d)^2`.

The symmetric-jump generator is `L_J f=[f(x+a d)+f(x-a d)-2f(x)]/2`, while its covariance-matched Gaussian generator is `L_G f=(a^2/2)D_d^2 f`. Symmetric Taylor expansion bounds their difference by `a^4 sup|D_d^4 f|/24`. Interpolate each replaced CP rate from lambda_e to zero while increasing its Gaussian covariance from zero to lambda_e a_e^2 d_e d_e^T. The same independent G0 remains throughout. Convolution by all remaining components cannot increase the derivative bound. Integrating the generator difference over interpolation time and summing edges proves (5). This is standard semigroup/Taylor/Gaussian-smoothing reasoning, not a priority claim.

### Necessary qualifications

- S must already be available at interpolation time zero and independent of the edge/node innovations. It cannot be the covariance of the jumps being removed. A PSD split Sigma0<=Sigma_G in the native fitted Gaussian term supplies S=A Sigma0 A^T; redundancy reduction must preserve all report events. Small eigenvalues make the bound large.
- The subset and all parameters must be fixed conditional on allowed inputs and the full A. Query-by-query independent replacement destroys the joint construction. Selecting the subset using model parameters and A is legitimate; selecting it from realized target truth or simulated outcomes changes the procedure.
- Equation (5) controls approximation of the fitted model. It does not include estimation error, model misspecification, numerical probability-integration error or calibration-selection effects. Lambda alone does not determine the target report law.
- Without smoothing, a nondegenerate pure CP lattice law and its Gaussian replacement have total variation one: the lattice itself has probabilities one and zero. The practical threshold counterexample above also remains. Arbitrarily small genuine smoothing can still make a uniform bound vacuous.
- A favorable regime is many small jumps: with fixed jump variance v=lambda a^2, the single-edge bound scales as `v a^2 (d^T S^(-1)d)^2`. Averaging/support composition can further reduce d. This is a mathematically specified approximation regime, not evidence that tissue errors occupy it.

### Actual comparison and exact next dependency

The inference proposal is now specified enough for a future bounded falsification once its full algorithm and resource card are frozen; no superiority theorem is required first. The baseline is a strong exact latent sampler with shared-latent reuse and sparse report compilation. It must be allowed a **total-intensity Poisson draw followed by categorical edge marks**, plus standard aggregation/caching, rather than forced per-edge simulation. Low-rate sparse jumps may be cheaper to simulate exactly than to factor or sample a dense Gaussian. Charge covariance construction/factorization, subset selection, amortization, Monte Carlo error and memory. Any generic same-family Gaussian-approximation method receives the same error budget and sparse coefficients; all fitting arms receive this inference option. Thus a speedup cannot be attributed to a special estimator.

The exact next dependency is a fully specified globally coherent replacement policy: the existing Gaussian PSD allocation, the complete reduced report matrix, edge error charges from (5), an allowed total approximation budget, an explicit subset-selection/cost rule, and a comparison with strong exact and generic approximate samplers at the same total probability-error target. A tail-event bound must retain nuisance-fitting and Monte Carlo errors separately. Whether this produces useful end-to-end savings is unresolved; novelty remains unverified.

## Sources and scope

Recovery read AGENTS.md; entire USER_RESEARCH_PROMPT.md and PLAN v4.1; STATE.md; D034/D056-D059; coordination/hub/C5_ESTIMATOR_PROMPT.md; and the entire frozen workstreams/method_innovation/INNOVATION_BRIEF.md. C1 equations (1)-(5), its conditional-pooling caveat and same-family control table supply the model. All calculations above are analytical derivations for this task; no new literature, outcomes or scientific code were accessed. The elementary hub D/K stencil identity remains the separate Sol reviewer's scope.
