# D404 restricted inverse mathematical core

OPEN_CONSTRUCTION. Invented CPU float64 tensors only; seed 4042102. This closes checked algebra and derivative paths, with no real scientific or engineering release.

The executable constructs the full correlated-H/shared-private posterior with an nr latent Cholesky, normalized determinant-lemma image evidence, private-integrated clipped-native mean, and a free training-only diagonal-plus-rank-two Gaussian count ELBO. Query has no RNA/q argument. No observation-space covariance is formed outside the independent tiny oracle.

Oracle maximum errors: {"mean_max_abs": 4.163336342344337e-16, "covariance_max_abs": 3.3306690738754696e-16, "normalized_image_evidence_abs": 0.0, "posterior_min_eigenvalue": 0.5644780859132745, "evidence_quadratic": 10.082979124566249}.

Central finite differences (step 1e-6), worst scaled errors: {"complete_objective": 3.5251559986952816e-10, "image_evidence": 2.9758659943458266e-10, "native_mse": 3.9407525967072316e-10, "posterior_covariance_squared": 9.814962653490404e-10}. Every scalar theta/phi coordinate enters the complete objective check; individual image evidence, posterior covariance and native MSE paths are checked separately for every theta coordinate. Raw upper-triangle sigma coordinates are intentionally inactive because the covariance uses tril; their complete-objective ridge derivatives are still checked.

Analytic Eclip and Eexpclip agree with independent deterministic normal integrals at zero variance, both clip thresholds, moderate tails, narrow/broad variance and saturated tails. Quadrature tail bound: 3.21e-32.

Permitted q cross-covariances: {"analytic_vs_full_q_rate_variance_max_abs": 2.7755575615628914e-17, "discarding_crosscov_changes_rate_variance_max_abs": 0.03474592548791222, "KL_vs_dense_oracle_abs": 2.886579864025407e-15, "native_mean_vs_full_oracle_numerical_integral_max_abs": 8.881784197001252e-16}. Integrating private variance changes this synthetic mean by 0.144352381; A=0 gives exactly H-invariant means (difference 0).

No fit is performed: finite optimizer adequacy, real descriptor/geometry instantiation, bounds/projection during training, reload, numerical conditioning at production scale and useful estimation advantage remain open. Analytic ELBO is not exact marginal count likelihood; latent coordinates are statistical, not causal. All parameter dimensions, numerical checks, objective values and limitations are in the adjacent JSON.
