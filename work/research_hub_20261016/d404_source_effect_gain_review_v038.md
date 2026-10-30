# D404 source-effect native-risk interpretation review V038

Status: MECHANISM_VALID_UNDER_COMMON_CONDITIONAL_MEAN; TOTAL_NATIVE_GAIN_IS_FLOOR_LIMITED. Symbolic scientific-interpretation review only. No numerical oracle, fitting, program, scientific data or broad checks.

Snapshot read: `d404_whole_reconstruction_v038.md`, 2026-10-30T23:55:21.2355338+08:00, SHA256 `b8c013e34e40125297232a61e258e517006513a4b0a986af09455b2217c65463`. The selected current operation is marginalized source-effect/GLS native regression; preceding sharing and moment-budget branches are history/controls. Only this NEW review artifact is written.

## Target conditioning and the source-private floor

For Y_s=X_s beta+Z_s u_s+epsilon_s, an H-only new-source mean X_q beta requires E[Z_q u_q+epsilon_q|WHOLE query H, admitted support/masks]=0. E[u|a local crop]=0 is insufficient when field composition or another field summary predicts u. Zero conditional means for u and epsilon separately are a useful sufficient specification. Fitting must obey the corresponding conditional mean law given its H and admission masks. Informative missingness can violate that law even if the unmasked marginal source effects were centered.

For a truly new independent source, condition on its lawful H and the trained predictor. The native squared-risk decomposition is irreducible Var(Y_q|H_q)+squared conditional-mean error. Integrating over independent training and query fields gives R=F_q+estimation variance+bias squared, with the terms averaged over the specified native endpoint. Source-private variation remains in F_q because no query RNA identifies its realized value. Integrating a random effect does not remove its future native risk.

The scalar intercept model makes this exact without a Gaussian distribution: Y_si=beta+u_s+epsilon_si, E u_s=0, Var u_s=tau^2, independent sources, and within-source epsilon conditionally independent with mean zero and marginal variance sigma^2. Then each fitting-source sample mean has variance v_s=tau^2+sigma^2/n_s. The target PER-NATIVE-ROW floor is F=tau^2+sigma^2. Averaging squared errors over n_q query rows still has this floor; it does not become tau^2+sigma^2/n_q. The latter is the variance of a source-AVERAGED RESPONSE endpoint, which is a different prediction problem. These second-moment equations do not require negative Gaussian counts; compatible bounded source effects and nonnegative count observations can be used when the mean is sufficiently positive.

## Exact intercept risks and gain ceilings

With m independent fitting sources and an unpenalized intercept, equal-source estimation beta_EQ=(1/m)sum_s Ybar_s is unbiased and has V_EQ=sum_s v_s/m^2. Fixed known-covariance GLS weights each source mean by v_s^(-1), with V_GLS=1/sum_s v_s^(-1). For the new-source native endpoint,

R_EQ=F+V_EQ, R_GLS=F+V_GLS,

gain_GLS=(V_EQ-V_GLS)/(F+V_EQ).

This is a reduction in the estimation component only. The perfect-mean ceiling against that specific equal-source estimator is V_EQ/(F+V_EQ). Reaching 20% even with the true beta requires V_EQ>=F/4. A coefficient-variance improvement of 20%, 50%, or more need not approach a 20% native-risk improvement when F dominates.

For two sources, V_EQ=(v1+v2)/4 and V_GLS=v1 v2/(v1+v2). Therefore native gain equals

(v1-v2)^2 / {(v1+v2)[4F+v1+v2]}.

The variance-difference formula in the owner's source is correct; its denominator must be the total native risk above when interpreting the project endpoint. When v1=v2 there is no fixed-covariance gain over equal-source weighting. More rows do not make a source infinitely informative if tau^2>0: its information saturates at 1/tau^2.

In this PARTICULAR homogeneous tau/sigma intercept law, n_s>=1 implies v_s<=F, hence V_EQ<=F/m and the perfect-mean ceiling is at most 1/(m+1). This ceiling is not a universal theorem for heterogeneous covariances, high-dimensional coefficients, biased comparators or different query populations. It applies only to this explicit law and endpoint. For m>=4, the perfect-mean ceiling is at most 20%, and actual GLS still has positive estimation error.

A sharper TWO-source statement holds in the same law: since 0<=v1,v2<=F, actual oracle-GLS gain is at most 1/5. If v1+v2<=F, its maximum at a fixed sum occurs as one variance tends to zero, giving gain at most F/(4F+F)=1/5. If the sum exceeds F, its maximum occurs with one variance equal to F and the other equal to the sum minus F; the resulting expression decreases from 1/5 to zero. The 20% limit requires the extreme boundary of one nearly noiseless source mean and another with variance nearly F, for example tau->0, one source n=1 and the other n->infinity. Positive source-private tau and finite source sizes make it smaller. Thus this simple illustration supports the mechanism, not an ordinary route to the required real improvement.

For a ridge-penalized intercept with coefficient penalty lambda, let A=sum_s v_s^(-1) and k=A/(A+lambda). The estimate is k times unpenalized GLS, so total risk is F+(1-k)^2 beta^2+k^2 V_GLS. This exhibits the additional shrinkage bias. If the intercept is explicitly unpenalized, lambda=0 for this calculation. Other baseline/centering conventions change the bias term and must be carried into the reported risk rather than omitted.

## Reconcile random source effects with predictive U-statistic assumptions

The conditional source-OLS identity needs a common SUPERPOPULATION conditional mean, not identical realized source coefficients. With E[u_s|ALL fitting H,masks]=0, conditional cross-source independence, and full-rank sourcewise designs,

Bhat_s=beta+C_s^(-1) X_s'W_s Z_s u_s+C_s^(-1)X_s'W_s epsilon_s.

The last two terms are admissible zero-mean source-specific operator errors. They can be heteroskedastic, correlated within source and correlated across genes. Random coefficients that differ between realized sources are therefore compatible with the preliminary U expectation. They are not automatically proof that its common conditional mean assumption is false.

For a precise reconciliation, beta=0 and independent random coefficients u_s=+1/-1 with equal probabilities satisfy the common marginal conditional mean. With two sources and no additional error, U=u1*u2. A realized (+1,-1) pair gives U=-1, while the four equally likely pairs give expectation zero, exactly beta^2. Earlier language treating every noiseless realized sign contrast as a failure of the common superpopulation law must be restricted. It is a failure when the DIFFERENT source coefficients are fixed conditional means under the target conditioning, or when their conditional expectation given H/masks is not centered around the common beta. It is merely a noisy negative U realization when they are independent centered random effects integrated in that conditioning.

The distinction changes the estimand. Predicting the realized patient's conditional curve after conditioning on its latent u is different from predicting an unseen source from H only. If H predicts part of u, move that predictable component into X or another lawful fixed-mean representation. If the source type has an unobserved systematic shift, neither GLS centering nor cross-source replication identifies its new-source realized sign. Persistent cross-source dependence, for example a shared batch effect not conditioned out, also invalidates the zero cross-error product used by the U-statistic.

## Data-adaptive covariance is not fixed-covariance unbiased GLS

A direct GLS solve is conditionally unbiased for a correct mean when its covariance weights are fixed given the design and independent of mean errors. A pilot-derived D or selected Omega generally depends on training RNA. Conditioning on those weights need not leave zero-mean residuals. Exact linear-system solution proves numerical optimization for that realized objective, not finite-sample unbiasedness or the known-covariance efficiency formula.

An elementary counterexample uses two independent source means beta+epsilon1,beta+epsilon2 with epsilon_s equally +/-1. Give inverse-covariance weights (2,1) to the larger versus smaller observed source mean, with any tie rule. The four weighted estimates are beta+1, beta-1, beta+1/3, beta+1/3, hence expectation beta+1/6. Every observation can be a nonnegative integer if beta>=1. If the larger observation is downweighted instead, the bias reverses. This is not a claim that the proposed pilot literally implements this rule; it disproves an automatic finite-unbiasedness guarantee for RNA-dependent weights.

A disjoint covariance-pilot sample, conditioned on with the H design, can restore the fixed-weight argument for subsequent independent fitting groups under the shared model. Feasible GLS on the same data may still be useful, but needs its own approximation/asymptotic conditions or honest held-source native-risk assessment. Cross-fitting and covariance selection do not by themselves make a ratio-weighted estimator exactly unbiased, especially when its random denominator and other groups' outcomes are coupled. Rebuilding the full recipe on all fitting data after selection is ordinary adaptive training; its risk must include that adaptation cost. Covariance uncertainty is especially consequential when there are few independent sources.

## Meaningful positive and losing regimes against strong controls

A meaningful favorable regime has a correct flexible shared H mean, substantial within-source correlated error, heterogeneous source precision or unequal row counts, and enough independent sources to estimate or select a covariance recipe. Marginalization can then prevent many nearly redundant rows from dominating mean estimation. Equal-source fitting already limits dominance by source size, so improvement over it specifically requires exploitable precision/geometry differences and enough reducible estimation error relative to F_q. In multivariate/high-dimensional regression the estimation term can be larger than in the intercept example, but covariance and regularization choices also become harder.

The same-family conventional mixed-effects/GLS estimator with the SAME H map, covariance recipe, coefficient penalty and solve is IDENTICAL. It must tie. A distinct usable increment is a better finite method of choosing a count-aware working covariance or sharing covariance information, evaluated against that estimator's strongest fitted recipe, constant-D/source-effect removals, and ordinary source-equal adaptive regression. The covariance-model narrative alone does not establish an increment. A flexible full-field direct or mixed-effects predictor can also encode H-predictable composition without requiring the selected linear basis to be exact.

Losing regimes include nearly equal precisions (little to gain over source equality); large source-private F_q (little endpoint headroom); noisy covariance/pilot weights; a too-small H basis; informative masks; source means or assay/capture shifts not centered given whole H; and target composition/covariance shifts unsupported by fitting sources. If precision correlates with a different fixed conditional mean, inverse-variance weighting changes the source mixture and targets the wrong mean, rather than merely becoming inefficient. Source-equal ridge and flexible mixed/direct controls can then win. Clipping nonnegative at query can reduce the same signed predictor's squared error but supplies no missing headroom or transport identification.

Disposition: the owner has a complete conventional mixed-effects prediction mechanism with a real information-saturation argument. Its gain must be reported after adding the independent new-source native floor, and its relationship to predictive U replication must distinguish centered RANDOM source variation from FIXED conditional-law heterogeneity. The known-covariance equations are explanatory bounds, not the deployed pilot-weighted estimator's measured performance. No numerical rerun or additional checks were performed. Writer stopped.

Scope safeguard: the <=20% two-source limit above is ONLY for the homogeneous per-native-row tau/sigma intercept submodel with n_s>=1 and hence v_s<=F_q. The general two-source gain expression allows gains exceeding20% when training/source and query variances differ: with F_q and v2 fixed and v1 tending to infinity, the oracle-GLS gain tends to one. That is a different covariance/target setting, not a contradiction. Neither illustration bounds a multifeature/full-field method or real data. The original >=20% objective remains active and unproven; no impossibility claim is made.
