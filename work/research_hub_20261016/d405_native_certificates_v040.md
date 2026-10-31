# D405 fixed-H native-head optimization certificate

Status: constructed numerical enabler; both full goals **ACTIVE_UNPROVEN**.
Owner scope: these four new V040 certificate files only. No frozen solver or
canonical source changed; no real arrays, fits, held scores or ranking accessed.

## Convex native A

For each gene, original masked source-entry weights give
`H_g = sum_n w_ng x_n x_n^T + lambda I`, `r_g = sum_n w_ng y_ng x_n`,
`c_g = sum_n w_ng y_ng^2`, and `F_g(a)=a^T H_g a-2r_g^T a+c_g`.
The Hessian is `2H_g`, not `H_g`. Native code's effective ridge is already in
H, including any declared per-output scaling. No mask/output renormalization.

Convexity gives `F(a)-F(a*) <= grad F(a)^T(a-a*) <= grad F(a)^T(a-z)` where
`z_i=lower_i` for nonnegative gradient and `upper_i` otherwise. Thus the sum
of box Frank-Wolfe gaps bounds **conditional** native-head excess at fixed
image/tissue parameters. Positive ridge is unnecessary; rank deficiency works.
For numerical H with smallest eigenvalue no less than `-delta`, the same Taylor
identity gives `excess <= gap + delta*||upper-lower||^2`. The API rejects
materially indefinite/asymmetric matrices and explicitly reports the remaining
weak-convexity correction plus cancellation/reduction guards.

Optional `ridge_lower_bound` is the caller-guaranteed included ridge (one tensor
entry per gene), checked against the matrix eigenvalues and reduced by the
numerical matrix margin. For positive resulting `mu`, strong convexity gives
`excess <= max_{d in [lo-a,hi-a]} {-g*d-mu*||d||^2}`. This is coordinatewise
solvable: evaluate the positive and negative displacement optima, with the
explicit gradient-error envelope, and sum their maxima. Take the minimum of
this bound and guarded FW. This is at least as useful as the unconstrained
`||g||^2/(4mu)` form while retaining correct boundary behavior. At `U=100000`,
`H=1,r=2,a=1`, exact excess is 1, raw FW exceeds 100000, and the new bound is
within 0.000001 of 1. Disabled strong bounds are returned as tensor infinity;
serialize the finite combined bound and compact summary rather than that marker.

Normalization is `c_g + sum_i H_gii * reference_amplitude_gi^2`, in original
loss units. The caller supplies a positive physical amplitude reference from
fitting information and records it. It is a declared reference-energy ratio,
not an optimum-relative loss ratio. This energy remains positive for zero counts
with nonzero design/ridge. Identically zero H/r/c is exactly flat and gets ratio
zero, without a numerical `1+loss` or absolute tolerance. Original objective
rescaling multiplies numerator and denominator equally. Replicating all outputs
while dividing weights and ridge by their number preserves aggregate and worst
output ratios: a tiny `1/G` gradient cannot manufacture this adequacy.

`quadratic_box_certificate(a,H,rhs,constant,lower,upper,
reference_amplitude=...,observed_entries=...)` returns pure float64 tensors.
`summary` is compact; per-output tensors support the next solver block without
requiring huge serialized gene reports. Aggregate across blocks by summing
numerators/reference energies/coverage, and taking the maximum output ratio.
Record both aggregate and maximum-output tolerance, total outputs and observed
entries. Call on the final **retained** state after any full-objective rollback.

Expanded `aHa-2ra+c` can catastrophically cancel at near-perfect large-count
fits; neither the denominator nor the gap uses that expanded loss. The reported
gradient/gap roundoff guard addresses cancellation in `Ha-r` under ordinary
float64 arithmetic. These are conventional floating-arithmetic safeguards,
not interval proofs. They do not reconstruct roundoff already lost while
accumulating H/r/c. For audited tight numerical certification, compute moments
with compensated/pairwise accumulation or recompute a direct residual gradient
from original masked rows and check the two gradients within an accumulation
error budget; count this work explicitly. No current V039 accumulation guarantee
is silently added by this module.

## Nonconvex logWalsh B

`local_box_certificate(theta,gradient,lower,upper,step=...,
reference_energy=...,objective_unit=...,observed_entries=...)` reports the
normalized box linear residual, feasible projected linear descent and relative
projected displacement. The original gradient includes the native coefficient
penalties; Gauss-Newton is not the exact Hessian. An inverse GN row-sum scale is
a usable step proposal, with actual original-F backtracking still required.

Denominator is explicit nonnegative reference energy plus a strictly positive
original loss-unit reference, e.g. original total observed weight times one-count
energy. Both scale with objective weights. For ridge-only/unobserved outputs use
an explicitly declared positive coefficient-penalty energy reference; fully flat
outputs can be counted separately by the integration owner. Never insert a fixed
absolute `1` after per-output normalization. Scale step inversely when scaling
the objective. At zero loss the reference remains meaningful. A zero first-order
residual also occurs at a nonconvex maximum: **no global excess or minimum claim**.

## Evidence

`python -m work.research_hub_20261016.d405_native_certificates_v040_check`
passes ten bounded CPU check groups: independent exact constrained active-set
solution, boundary KKT, original masks/source weights/ridge, zero counts, flat and
rank-deficient cases, objective/output scaling (257 copies), large-count
cancellation, positive-ridge large-box tightening, nonlinear descent/scope, and
invalid inputs. The JSON receipt pins
source/check bytes. These checks establish numerical contracts only; no real
fitting adequacy, useful changed predictor or scientific benefit is established.
