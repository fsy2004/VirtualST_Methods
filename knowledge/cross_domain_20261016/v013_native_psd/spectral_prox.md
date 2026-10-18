# Spectral proximal fitting of the fixed-feature native PSD head

2026-10-18 / D239 / literature V003. Original-source transfer and elementary
task algebra only; no implementation, numerical fit, model call or scientific
result is produced here. This is one of four focal sources in the v013 packet.

## Original source and actual reading

Beck and Teboulle, [A Fast Iterative Shrinkage-Thresholding Algorithm for Linear
Inverse Problems](https://www.tau.ac.il/~becka/FISTA.pdf), SIAM Journal on Imaging
Sciences2(1),183-202,2009, DOI10.1137/080716542. Author-hosted published PDF:
772359B, SHA25644e3495c2878c6339b898685897bec08bf3ff5bf0510a722b7dc85c133b79f55.
Read Secs2.2-2.4,3's step/majorization rule,4's constant/backtracking algorithms
and Theorem4.4; visually checked printed pp189/190/193/195 (PDF7/8/11/13).
The author PDF succeeded through a direct bounded request after web-tool timeouts.
Copyright is SIAM; public author hosting does not imply unrestricted redistribution.
PDF/text/renders remain ignored work, not Git. No source algorithm was executed.

Eq2.5-2.6 defines a proximal quadratic upper model. Lemma2.1 supplies the smooth
Lipschitz-gradient majorizer; Lemma2.2 its optimality condition; Lemma2.3 the key
descent inequality. Sec2.2 assumes convex smooth f with Lipschitz gradient,
continuous convex g and an existing minimizer. **Remark2.1 explicitly extends the
analysis to real Hilbert spaces and closed convex constraints**; the symmetric
matrix space with Frobenius inner product and PSD cone is an applicable adaptation.
Theorem4.4 bounds objective values by `2*alpha*L*||x0-xstar||^2/(k+1)^2` under its
exact step conditions. It does not certify an arbitrary capped implementation,
monotone FISTA values, iterate convergence, a neural optimum or held prediction risk.

## Fixed-feature native objective and convention

For fixed feature parameters theta and one gene, set

`S_i(theta)=sum_j W_ij phi_j(theta) phi_j(theta)^T`,
`prediction_i=tr(Q S_i)`, `Q=Q^T >=PSD 0`.

These are algebraically sufficient support moments for this head. They are not a
claim of statistical sufficiency of the image representation. If gene features
are genuinely different, the appropriate moment is S_ig unless a fixed transform
reduces them to a common phi. Squaring a pooled feature does not reproduce the
average of squared features when within-support variation is present.

Use an explicit convention throughout this note:

`f0(Q)=.5*sum_i a_i*(tr(Q S_i)-y_i)^2`,
`r(Q)=lambda_T*tr(Q)+lambda_F/2*||Q||_F^2+I_PSD(Q)`,
`F(Q)=f0(Q)+r(Q)`.

All a_i are fixed nonnegative weights from the declared patient/gene/mask
population. Missing entries are removed before arithmetic; zero counts remain.
A fixed positive prediction offset can be included in the residual without
changing affinity in Q. A nonlinear post-fit floor/clamp is not automatically
the same convex objective. PSD guarantees nonnegativity, not strict positivity.

`grad f0(Q)=sum_i a_i*(tr(Q S_i)-y_i)*S_i`.
The Hessian is the constant PSD operator `D -> sum_i a_i*tr(D S_i)*S_i`.
A safe Lipschitz upper bound is `sum_i a_i*||S_i||_F^2`; a certified tighter
operator norm or valid backtracking can replace it. No Lipschitz constant is
inherited when theta/reference coordinates change. Lambda_F>0 gives strong
convexity/coercivity and a unique head even with rank-deficient design. Trace alone
does not generally ensure uniqueness, although positive trace regularization is
coercive on the PSD cone for this nonnegative least-squares objective.

The positive-function paper uses inconsistent printed factors for its squared
Frobenius coefficient between main and dual/supplement formulas. Our convention
above is explicit: Frobenius gradient is `lambda_F*Q`, strong-convexity modulus
lambda_F, and the shrink denominator below is `1+t*lambda_F`. Do not copy a source
coefficient name without mapping its factor of two.

## Spectral prox and finite optimization meaning

For symmetric `V=U diag(d) U^T`, elementary spectral minimization gives

`prox_(t r)(V)=U diag(max(d-t*lambda_T,0)/(1+t*lambda_F)) U^T`.

This is a task-derived closed-cone prox, not an equation attributed verbatim to
FISTA. Symmetrize numerical input consistently. Signed off-diagonal Q entries
are permitted by PSD and produce signed cross terms; entrywise nonnegativity or
diagonal-only clipping is a different hypothesis class. In upper-triangle storage,
`tr(QS)` includes twice each off-diagonal product. An isometric svec convention
uses sqrt(2) off-diagonal entries; plain vech Euclidean norms are not matrix
Frobenius norms. Full symmetric matrices avoid a hidden change of penalty/gradient.

ISTA uses a prox after a gradient step. FISTA uses the same prox at a particular
extrapolated point and has the source's faster objective-value bound. A FISTA
extrapolated matrix need not itself be PSD; its raw quadratic f0 remains defined
there, and the proximal candidate is PSD. Treating every extrapolate as a positive
intensity for another nonlinear/count loss changes the problem. Original FISTA
does not promise monotone objective values; clipping, ad hoc restarts, inexact
eigensolves, minibatching or altered accept/reject rules need separate analysis.
The source asymptotic/rate theorem is not a finite-wall-time optimality certificate.

Exact KKT for this convex head is

`Q >=PSD 0`, `H=grad f0(Q)+lambda_T I+lambda_F Q >=PSD 0`, `H Q=0`.

With a full-rank factor parameterization Q=VV^T, factor first-order stationarity
only gives `H V=0`. In particular V=0 can have zero factor gradient while H has a
negative eigenvalue and the PSD problem is not optimal. The companion original
Journée reading supplies the exact local-minimum/rank conditions; they are not
guarantees for every stationary Adam iterate.

## A computable strong-convexity certificate, derived for this task

Let `P=prox_(t r)(Q-t*grad f0(Q))` be the actual feasible proximal point, and compute
fresh gradients at Q and P. Prox optimality yields

`v=grad f0(P)-grad f0(Q)+(Q-P)/t in partial F(P)`.

If lambda_F>0, the strong subgradient inequality gives
`F(P)-Fstar <= ||v||_F^2/(2*lambda_F)` and
`||P-Qstar||_F <= ||v||_F/lambda_F`.
This elementary deduction needs the stated objective, an actual accurate prox,
fresh arithmetic and its actual strong-convexity coefficient. It is not quoted as
FISTA Theorem4.4 or independently numerically verified by this literature packet.
Finite eigensolve/feasibility/gradient errors require error accounting; a nominal
step count or small update is not this certificate. Without strong convexity, a
small gradient mapping alone does not supply this gap bound. A primal-dual bound
with its actual feasibility conditions is a separate route. For this particular
quadratic loss and lambda_F>0, let `A(Q)_i=sqrt(a_i)*tr(QS_i)` and
`b_i=sqrt(a_i)*y_i` (subtract any declared fixed prediction offset from y_i first).
The regularizer conjugate is
`r*(X)=||positive_part(X-lambda_T I)||_F^2/(2*lambda_F)`, and any dual vector u gives

`D(u)=-.5||u||^2-b^T u-r*(-A* u) <= Fstar <= F(Q)`.

Thus `F(Q)-D(u)` is a primal-dual upper bound on head suboptimality at a feasible
Q; `u=A(Q)-b` reuses the residual and its adjoint gradient. This is a standard
Fenchel-duality deduction with the displayed coefficient convention, not a
verbatim FISTA theorem. With lambda_F=0 the conjugate instead needs explicit dual
cone feasibility; the division formula is invalid. Numerical cancellation and
approximate eigenvalue feasibility must be accounted for before calling a saved
number a certificate. No such certificate was numerically evaluated here.

The bound applies at P and to the **penalized head objective**, not automatically
to raw MSE alone, validation risk or the outer neural objective. Charge the fresh
gradient/eigensolve and report residuals, feasibility, penalty, objective and cap
states. A global head certificate with poor held prediction would narrow the
remaining explanations to features/regularization/family/information rather than
leave this specific inner optimization gap unquantified. It still cannot prove
absence of H&E signal or scientific failure of the whole task.

## Profile and information boundaries

After theta moves, rebuild/update the exact moments and solve the new inner head;
an old head certificate does not apply to the changed design. Exact envelope
partial gradients concern the value of the same minimized penalized objective,
under the conditions in `profile_derivatives.md`. They are not gradients of an
arbitrary held-risk or unpenalized component. Approximate heads introduce a
gradient error; bounding it additionally needs mixed-derivative/control assumptions.

Reference residual coordinates require fitting-patient/alias-excluded bank-derived
values and transforms. Any baseline used to construct residuals needs declared
fit ancestry. Shared predictor parameters can legitimately use inner fitting
labels, but that is not independent residual-reference fitting. Hold the bank
construction fixed within a head problem; changing reference membership or
data-dependent coordinates changes its design and certificate.

If a joint law is trained after mean freeze, freeze the entire m path: image and
reference projections, transforms, banks/gates, feature adapter and Q. Freezing
Q alone while updating shared features does not freeze the mean. No stochastic
law benefit follows from this PSD head, and this note releases no source, card,
panel, threshold, rank search, server fit or additional review gate.
