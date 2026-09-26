# Conditional reconstruction note before the C15-R1 outcome

2026-09-27 Asia/Shanghai. Root-owned reasoning note; no numerical work, source change, new experiment release or C15 endpoint change. The frozen eleven-arm C15-R1 comparison remains the next decisive action. This note records a possible changed learned object only if the actual result warrants reconstruction.

## What the current screen can discriminate

C15-R1 estimates a complete native point field with four coefficients per gene. Its squared native-error objective estimates a mean-like field; all downstream functions, including within-quadrant measured variance H, are evaluated on that one field. The strongest direct control instead fits the measured functions themselves. Comparing them is useful precisely because these estimator choices need not agree.

For a quadratic operator H(Y)=Y' A Y and true conditional moments m=E[Y|X], Sigma=Cov(Y|X), E[H(Y)|X]=m' A m+tr(A Sigma). Thus H(m) omits conditional variation. This algebra is not a diagnosis that the fitted C15 field equals m, not a guaranteed correction, and not a statement about latent biological heterogeneity. The primary MAE is minimized by a conditional median, which need not equal this expectation. Keep the existing measured H target and MAE unchanged.

The mean representation also matters independently: the centered amplitude column cannot freely recalibrate section-level mean amplitude. Any actual C/G failure must be inspected alongside the full native and direct controls; an H-only explanation cannot account for all failures. Do not infer a specific cause from one aggregate loss.

## A changed object to consider, not an automatically released follow-on

One low-dimensional alternative is a **common native first/second-moment estimator**, rather than a fitted point field with separately patched variance. Given lawful native columns B, represent

`E[Y|X] = mu + B b`,

`E[YY'|X] = mu mu' + mu b' B' + B b mu' + B M B' + tau I`,

with `[[1,b'];[b,M]] >= 0` (positive semidefinite) and `tau >= 0`. This implies a positive semidefinite covariance `B(M-bb')B' + tau I`. Linear C/G expectations and quadratic H expectations are affine in the lifted variables `(b,M,tau)`. Patient-balanced convex functional loss plus a convex penalty could therefore fit the common moment object directly without a Gaussian likelihood, sampling a native field, or a nonconvex precision optimizer. A common moment representation preserves support-union moment identities across questions.

This is semidefinite moment regression, not a new mathematical theorem or proof of advantage. A direct-H model may dominate it. With four fitting patients, some covariance directions are unidentified; tau can absorb measurement noise and omitted variation. The mean basis could remain too restrictive for C/G. Any actual follow-on must specify the basis, exact fitting loss/solver/tolerances, inner fitting boundaries, controls, finite budget and stop rule before outcomes. Necessary controls include unconstrained direct function regression, a common moment model without image relations, and a strong native mean plus simple residual-variance correction. A mere H gain from adding a variance term would not establish a relation-learning contribution.

The independent source reviewer found no immediate algebraic contradiction in this lifting; that opinion is not numerical or scientific validation. No fitting, solver implementation, support expansion or C16 release follows from this note.

## Narrow competition refresh

Two web queries on 2026-09-27: `distribution regression conditional mean covariance operator spatial prediction quadratic functionals kernel score`; `histology spatial transcriptomics probabilistic prediction uncertainty variance 2025 2026 method`. This is a targeted refresh, not a search-saturation or novelty audit. Existing local evidence already lists STFlow, Program-space Diffusion and an STevs lead; do not count them as newly discovered independent methods.

- [STFlow, ICML 2025 official PMLR abstract](https://proceedings.mlr.press/v267/huang25t.html), read live: the authors model a joint slide-level expression distribution with flow matching. A common stochastic native field therefore has a direct precedent. No published numerical claim was independently reproduced here.
- [Program-space Diffusion, arXiv:2608.14330v1](https://arxiv.org/abs/2608.14330), abstract/version page read live: the authors generate transcriptional program activations conditioned on histology. A changed output space alone does not establish novelty. The repository's earlier full-text audit remains the source for its detailed limitations.
- STevs CVPR Findings 2026 official indexed abstract was retrieved by search; direct HTML opening returned HTTP 403. No full-text claim or guarantee is imported.

Methodological consequence: if reconstruction becomes necessary, test whether the chosen finite estimator improves the original molecular functions against strong same-information controls. A distributional or moment label supplies no presumed advantage. Complete R1 first.
