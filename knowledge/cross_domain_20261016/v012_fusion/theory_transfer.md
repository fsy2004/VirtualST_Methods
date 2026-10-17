# Source theory and the fused native-count learner

2026-10-17 / D234. The development direction is selected; final claims and
confirmation remain unfrozen. This source-linked transfer is separate from the
hub's independent analytic-bound check and from any executed scientific fit.

## Original foundations and actual depth

- **Chiquet, Mariadassou and Robin,2018**, [Variational inference for probabilistic
  Poisson PCA](https://arxiv.org/abs/1703.06633), DOI10.1214/18-AOAS1177.
  Reused original arXivv5 PDF (2018-04-30; same journal lineage), read pp6-9 and
  pp13-14 for Eqs4/6-9, Gaussian q, offsets and Poisson moments; pp8/13 visually
  checked. This extends/reuses the earlier selected pp5-14 reading, not a complete
  formal/preprint diff or a reproduction. The paper already supplies low-rank
  Gaussian latent count models and analytic Gaussian variational expectations.
- **Neal and Hinton,1998**, [A view of the EM algorithm that justifies incremental,
  sparse, and other variants](https://www.cs.toronto.edu/~hinton/absps/em.htm),
  DOI10.1007/978-94-011-5014-9_12. Author-hosted14-page PDF acquired; text extraction
  has broken character encoding. Original pp2-5 were read visually, especially
  Eq2-3, Lemmas1-2 and Eq5. No full-paper text-complete claim. The free-energy
  identity explains variational bounds; exact EM equivalence uses the actual
  conditional posterior, not an arbitrary restricted Gaussian approximation.
- **iSTAR2024**, [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11260191/),
  DOI10.1038/s41587-023-02019-9. Reuse frozen V009/V010 Methods/core-code depth and
  recheck masked-mean/export code. Local/context features, positive pre-aggregation
  gene outputs and support supervision are known foundations. Common-mask mean
  fitting plus export rescaling recovers spot sums; no sum/mean bug is asserted.
- **Aitchison and Ho,1989**, DOI10.1093/biomet/76.4.643, is an ancestry record:
  official metadata/abstract verified, full text not obtained. It is not counted
  as a newly deep-read source or used to authenticate unread equations.

Exact cache/source/version/rights/access and read-depth pins are in the root
source JSONL. Small original papers/renders stay in ignored work; no author code
was imported or executed. The risk-learning note supplies the two original
selection sources and the conditions that cannot be inherited by this model.

## What is inherited, and what must change

Standard Poisson PCA uses a Gaussian latent vector and an **affine log-rate for
each observed coordinate**, with conditionally independent Poisson emissions.
Its Gaussian variational expectation is analytic because the only nonlinear
emission term is an exponential of an affine Gaussian form. Rotation ambiguity,
offset dependence and finite variational approximation remain explicit.

The fusion instead computes atomic intensities and then an observed support sum:

`lambda_jg(z)=m_jg*exp(L_jg z-.5||L_jg||^2)`,
`mu_ig(z)=sum_j W_ij lambda_jg(z)`, `z~N(0,I)`.

Here `m,L,W` are functions of H/declared geometry/saved fitting state and optional
fitting bank, independent of the realized draw and query RNA. Nonnegative W has
at least one active atom for every observed support. Model moments give
`E[lambda_jg]=m_jg` and `E[Y_ig]=sum_j W_ij m_jg`. This mean correction is a known
Gaussian exponential-moment reparameterization, not a new theorem or measured
count calibration. Native aggregation is generally a **sum of lognormals**, not
another lognormal with the same simple coordinate log-rate. Therefore the
standard analytic Poisson-PCA ELBO cannot simply be copied through W.

At atomic coordinates a=(j,g), b=(k,h), the model implies
`Cov(lambda_a,lambda_b)=m_a*m_b*(exp(L_a dot L_b)-1)`.
Native covariance follows by multiplying the intensity covariance through W and
adding the Poisson diagonal for genuinely independent original emission factors.
Low rank of the Gaussian log-loading structure does **not** imply equal low rank
of intensity/count covariance after the elementwise exponential. No dense full
covariance need be materialized to evaluate the proposed bound or direct mean.
These are model deductions, not identified biological interactions.

## The extra native-support variational bound

For one training case use **one shared** `q(z)=N(a,diag(s^2))`, with positive s.
Unlike independent per-observation latent rows in Poisson PCA, this one z couples
the case's supports/genes. Its KL is charged once per case. Define

`b_jig = log W_ij + log m_jg - .5||L_jg||^2` on active atoms,
`u_ig = logsumexp_j(b_jig + L_jg a)`,
`v_ig = sum_j exp(b_jig + L_jg a + .5 sum_k L_jgk^2*s_k^2)`.

Convexity of logsumexp gives `E_q[log mu_ig(z)] >= u_ig`; Gaussian moments give
`E_q[mu_ig(z)] = v_ig`. Since observed Y is nonnegative, the tractable bound is

`B(q,theta) = sum_observed [Y_ig*u_ig-v_ig-lgamma(Y_ig+1)]`
`             - .5 sum_k[a_k^2+s_k^2-1-log(s_k^2)]`.

It is a further lower bound on the conventional Gaussian-q ELBO, which in turn
is below the model log marginal likelihood. It does not evaluate that Gaussian-only
ELBO exactly. An equivalent allocation view uses fixed categorical probabilities
`r_jig` in `sum_j r_jig*(E_q log rate_jig-log r_jig)`; optimizing those fixed
probabilities gives `softmax_j(b_jig+L_jg a)` and recovers u. This is a standard
Jensen/variational-allocation construction, not an independent novelty claim.
Ordinary fixed allocations do not remove its Jensen gap. The hub's dedicated
theory record owns the independent algebra/edge-case verification.

Useful equality checks are single-atom supports and equal active projected
loadings within a support; L=0 also removes the logsumexp gap. Zero observed counts
retain their negative expected-rate contribution. Missing entries must be removed
before arithmetic; NaN multiplied by zero is not masking. Empty observed supports
are rejected. Repeated/multiscale aggregates of the same RNA cannot be multiplied
as independent Poisson observations. Whole-case positive weights/normalizations
must scale its data term **and KL consistently**; arbitrary entry weighting with
a mismatched KL is a different weighted/composite objective.

At `L=0,q=prior`, joint-branch first derivatives can be zero: a fixed nonzero
loading initialization is needed to avoid that exact stationary branch in the
first implementation. This is an initialization property, not evidence that
nonzero covariance improves prediction. Chiquet's original Gaussian scale
notation must not be confused with log-scale: `logsd=0` gives s=1. Finite parameter
domains and stable exponential/logsumexp evaluation remain numerical requirements.

## What the bound does not inherit

Neal-Hinton's `F=log p-KL(q||posterior)` is tight at the true posterior. Restricting
q and adding the native Jensen bound introduces gaps that vary with parameters.
Increasing B, or using AdamW on its negative, does not automatically increase
the actual marginal likelihood, certify a joint optimum or improve predictive MSE.
Likewise, Poisson-PCA block concavity/optimization statements do not transfer to
the nonlinear image/gene decoder, reference gate, mean-normalization and W mixture.

The proposed objective keeps patient-weighted native `MSE(Y,W*m)` direct and the
joint bound auxiliary, with bounded declared penalties. A proper point score
does not make the full finite/regularized multiterm objective mean-optimal. A
nonzero joint strength can improve shared learning or bias its mean; patient-risk
selection must be allowed to choose zero. A latent law may model H-invisible
variation while adding no mean benefit. Generated samples are model draws,
not assay replicates, calibrated uncertainty or fine-resolution measurements.

## Reference and risk are algorithm changes with separate assumptions

All reference effects in m and L must share the real disable state. Merely zeroing
one retrieval weight does not remove an ungated reference residual or covariance
path. Gate magnitude is not a calibrated reliability score: correction scale can
compensate for it. Restrict/penalize actual contributions and train the exact
no-reference path with dropout. Use dimensionless fitting-only molecular values;
the native scale comes from H and fitting state, never target library depth.

Validation-patient RNA belongs only to its scoring step. Rebuild bank, teacher,
panel and learned transforms on each inner training boundary. Query-patient
membership masking after fitting bank transforms on all patients is weaker than
full query-patient reference-fit exclusion; strict exclusion removes the entire
alias group **before** the bank-dependent molecular fit/build. A fixed independent
external transform can have a separate declared ancestry. Final all-fit refitting
creates the deployment bank; it cannot stand in for the inner-fold banks.
This exclusion concerns bank-dependent fitted preprocessing/values. Shared query,
key and decoder parameters are legitimately learned on the inner training set;
excluding a training target from every model parameter is not the claim.

Low-dimensional strength selection is ordinary grouped risk selection unless an
actual differentiable finite-step bilevel algorithm is implemented. It need not
pretend to solve an exact stationary bilevel problem. Few-patient criterion noise,
repeated reuse and incomplete alias knowledge limit the evidence. All inner/final
fits, bank/preprocessing costs and effective search opportunities are charged.

## Plausible contribution, still to be demonstrated

The proposed distinction is the **complete native-task learning computation**:
unrestricted positive mean with shared/shrinkable gene exceptions; optional fully
gated molecular reference; normalized correlated count deviations aggregated at
native supports; direct mean risk plus a tractable support-aware auxiliary bound;
and fitting-patient risk allocation of a few strengths. PLN, native MIL, Gaussian
variational inference, retrieval and nested selection are credited foundations.
This inspected combination is not proof that no prior paper already implements it.

A useful method-level claim needs a concrete failure the changed computation
addresses, native-expression benefit under the stated information budget, and
the relevant no-reference/no-joint/ordinary-selection contrasts when warranted.
Familiar foundations do not veto substantial improvement. More modules, a bound
identity or one selected micro gain do not establish novelty, mechanism or journal
readiness. No new primary gate, arm set, panel, numerical configuration or server
experiment is selected by this literature transfer.
