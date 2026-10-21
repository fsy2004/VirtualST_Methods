# Normalized complete-B operator learning by a quadratic sphere solve

Record `NTRI-NORMALIZED-INITIALIZER-20261021-001`; D297; 2026-10-21.
Status: COMPLETE INTERNAL ALGORITHM CONSTRUCTION; UNIMPLEMENTED, UNEXECUTED,
UNMEASURED, UNRELEASED. The finite algorithm has explicit COMPLETE/INCOMPLETE
returns; it does not promise a successful solve on every admissible input.
Owner `/root/field_operator_learning_math_v023`; sole hub V023
`01a15dd6-7a22-79b1-a298-f0797a3259f7`; sole repository
`C:/Users/fsy/Desktop/VirtualST_Methods`. Only this MD and its companion JSON
are owned. Source, frozen actual card and canonical records are not changed.

## 1. Positive learning operation and its scope

Replace the local-field model's finite U-only tangent-SGD initializer, as a NEW
internal option, by **one complete-B sufficient-statistic construction and a
normalization-aware quadratic sphere solve**. This learns the signed response
coefficients against the already refreshed molecular teachers without repeatedly
replaying the fixed image reader for ordinary small U steps. When admitted, the
returned coefficient direction has a certified small gap for the full stated
initializer objective, including the original response-unit admission. The
operation changes how the response is learned; the subsequent native-risk joint
learner and H-only estimator remain essential parts of the complete method.

The existing initializer is already valid finite learning. Source inspection
shows `_initialize` recomputes adaptive image rows, r, the full B unit, the U
gradient and a fresh objective for each ordinary U update. It does not claim an
optimum. Here fixed-image computation is compiled into E/M/h, and normalization
is eliminated algebraically before optimization. The proposed gains are more
complete operator learning, less dependence on the initial U direction, and
fewer fixed-reader traversals. Dense statistics/factorization can instead lose
on time or memory. Neither gain has been measured.

This is not a replacement of the native-risk inverse with teacher prediction.
The initializer fits r from training-only teacher coordinates; deployment still
infers coordinates from H through the learned whole-case inverse. A better
teacher-fit objective need not give better native counts. The existing actual
job was reported RUNNING by ROOT during this task. Old cold-input failures and
unexecuted field checks provide no scientific failure or benefit of this option.

## 2. Exact fixed-input problem

For case s, let n_s be its full original support count, p(s) its patient,
`N_p=sum_{s:p(s)=p} n_s`, P the number of distinct B patients, m the response
channel count, K the local inverse width and D the shared molecular width.
Every summation below covers the exact declared complete B roster. No case
average, minibatch count, observed-gene count or D substitutes for N_p or K.

Freeze W/S, all local sender frames F_sj, the normalized teacher rows T_sj,
reader/tail/background and their execution flags, response r_s, full-case
nuisance N_s, graph/kernel/inventory, context modulation, preparation and count
units. W belongs to the frozen ancestry, but does not occur in operator energy.
Write N_s as an (n_s m)-by-q matrix, q=m+3, and

    R_s = I_q + N_s' N_s,
    Q0_s = I - N_s R_s^-1 N_s' = (I+N_s N_s')^-1 > 0.

Zero-or-unit full-case nuisance columns imply `Q0_s >= I/(q+1)` in exact
arithmetic. The initializer uses this fixed Q0, with omega=1 and gamma=1;
learned precision and rho are not optimized to make teacher fitting easier.

Let u be the vector containing the same D-width Uself/Uedge coefficients as
the source. With all the preceding inputs fixed,

    Araw_s(u) = sum_{a=1}^p u_a A_sa,
    p = C m D + 3 C^2 m D = m t,
    t = D L,  L=C+3C^2.

The actual block is Braw_ij(u) F_j: **the sender frame** occurs on each edge.
All frame and context dependencies are frozen only in this initializer.
Define `a_s=1/(P N_p K)`, `b_s=1/(P N_p m)` and

    E_ab = sum_s a_s tr(A_sa' Q0_s A_sb),
    X_s u = Araw_s(u) T_s,
    M = sum_s b_s X_s' Q0_s X_s,
    h = sum_s b_s X_s' Q0_s r_s,
    c0 = sum_s b_s r_s' Q0_s r_s.                         (1)

Then E/M are symmetric positive semidefinite, `nu(u)^2=u'Eu`, and the exact
current mathematical objective is

    J(u)=sum_s b_s ||r_s-X_s u/nu(u)||_Q0_s^2,
    ||u||_2=1,  nu(u)>=epsilon_nu=10^-8.                 (2)

No W term is added to E, and no ridge, case-dependent unit or unit clamp is
introduced. Both E and M include the identical full-case nuisance projection.
Teacher X contains F_j T_j; trace E contains every F_j column regardless of
whether that column is active in a particular teacher realization.

Set v=u/nu(u). The homogeneous scale disappears:

    minimize f(v)=c0+v'Mv-2h'v,
    v'Ev=1,  ||v||_2<=Rmax=1/epsilon_nu=10^8.           (3)

For any v satisfying (3), `u=v/||v||`, `nu(u)=1/||v||` and the same normalized
operator is recovered. Conversely every u admitted by (2) produces (3).
These are exact-arithmetic identities. Final floating values must pass fresh
original-source sphere/unit/objective checks; the identities are not substitutes
for that verification.

## 3. Structural gauge, exact quotient and the deployment distinction

There is a useful **known all-H structural nullspace** before any B-dependent
rank question. Put Rdim=D-K. Group self coefficients over morphotype b, and
separately group edge coefficients over sender morphotype b for each fixed
recipient a/kernel t. In each group write U_b=[P_b,Q_b] with P_b in R^(m by K)
and Q_b in R^(m by Rdim). For any L_g in R^(m by Rdim), set

    Delta P_b=-L_g S_b,   Delta Q_b=L_g, for every b.     (4a)

For an exact simplex inventory c_j and S_j=sum_b c_jb S_b,
`sum_b c_jb(Delta P_b+Delta Q_b S_j)=0`. Right multiplication by the local
chart root inverse leaves zero. Self blocks use this same identity with j=i;
edge recipient/kernel/context weights multiply the zero. Thus (4a) vanishes
for **every lawful H inventory**, not just the observed B roster. It is a
representation redundancy of the fixed-S field, not lack of training support.

The independent structural-null dimension is
`q_g=m*(D-K)*(1+3C)`. Each group/channel has Rdim independent columns because
the Q_b portions repeat an identity. An orthonormal complement B_g has
`d_g=p-q_g=m*(C D-(D-K))*(1+3C)` columns. Mathematically replace u=B_g theta,
E_g=B_g' E B_g, M_g=B_g' M B_g, h_g=B_g' h before the remaining B quotient.
Since B_g is orthonormal, the Euclidean norm/floor constraint is preserved.
One should not expect a generic full-p E to be SPD in the exact field model.

A particularly constructive canonical projection needs only small systems:

    L_g [C I_Rdim+sum_b S_b S_b']
        =sum_b P_b S_b'-sum_b Q_b,
    P'_b=P_b-L_g S_b,  Q'_b=Q_b+L_g.                    (4b)

The small matrix is SPD, with eigenvalues at least C. This is the orthogonal
minimum-norm representative of the structural-gauge class, obtained by
differentiating sum_b(||P_b-L_g S_b||_F^2+||Q_b+L_g||_F^2). For an old
unit u with positive energy, n=||u_perp|| is in (0,1]; normalization gives
`u_new=u_perp/n`, `nu_new=nu_old/n>=nu_old`, while Araw/nu is unchanged on
every H in exact arithmetic. Merely setting one sender's Q_b to zero is a
nonorthogonal gauge choice and can increase norm or spoil unit admission;
(4b) is the repair. This is no bitwise finite-solver invariance claim.

The source accepts finite-precision simplex/frame values. Frozen binary64
F_j may not satisfy the ideal chart identity exactly, and a finite inventory
sum can differ from one. Therefore this version uses a deterministic numerical
complement of (4a) to generate candidates, but retains the original full-p
statistic/certificate in Section 6. It does not erase such discrepancies by
declaring the computed gauge exactly null. Truly reducing certificate matrices
to d_g would require an exact representation-identity certificate or a uniform
error-transfer bound for omitted directions. That extension is not silently
assumed here. The present dense budget remains in p. The structural relation
nevertheless supplies a well-motivated candidate subspace and removes arbitrary
gauge components from the proposed direction, subject to final certification.

Projection at a changed S during native joint learning would preserve an exact
forward map at that instant but change optimization coordinates and future
steps. This option applies its canonical construction only to initialization;
it does not insert extra projections into the current native joint algorithm.

Since every a_s>0 and Q0_s>0,

    n in ker(E)  iff  Araw_s(n)=0 for EVERY s in B.       (4)

Indeed n'En is a sum of nonnegative squared Q0-weighted Frobenius norms, so it
vanishes exactly when all the blocks vanish. Therefore X_s n=0, Mn=0 and h'n=0.
Writing v=v_R+v_N in range(E) plus ker(E) leaves f and v'Ev unchanged, while
`||v_R||<=||v||`. Thus some global optimum of the admitted B problem, whenever
feasible, lies in range(E). Zero B-null component maximizes the recovered unit
margin among representatives with the same range component.

This equivalence is about **the B initializer**. A morphotype or interaction
feature absent throughout B can be present at new H. Its coefficient direction
is B-null, yet Araw_newH(n) can be nonzero. Setting v_N=0 therefore selects a
canonical minimum-Euclidean-norm representative and an explicit inductive bias;
it is not an all-H equivalence to every previous unit coefficient vector.
For example, a self morphotype with c_ia=0 on all B contributes no training
block, but its coefficient becomes visible when c_new,a>0. A previous arbitrary
null coefficient and the canonical zero coefficient can give different new-H
responses despite identical B objective. Joint native learning on the same B
does not automatically resolve that unsupported feature. This is a losing regime.

If E=0, (2) has no admitted direction. With nonzero E, existence under the
unit floor requires `lambda_max(E)>=epsilon_nu^2`; equality is a boundary case
whose finite-precision admission can remain unresolved.

## 4. Generalized sphere solution before the norm admission

For the mathematical nonzero spectrum write

    E=V_e diag(e_1,...,e_d) V_e', e_i>0,
    Z=V_e diag(e_i^-1/2), v=Zw,
    H=Z'MZ, g=Z'h, ||w||=1.                              (5)

No positive eigenvalue is deleted in (5). The equality-sphere objective becomes
`c0+w'Hw-2g'w`. H is PSD, but its equality-constraint multiplier can be
negative. Let H=O diag(d_i) O', `d_1=min_i d_i`, `b=O'g` and I1 be the whole
minimum eigenspace. A global solution has

    (H+lambda I)w=g, ||w||=1, H+lambda I >= 0.           (6)

For lambda>-d_1 the regular solution is unique and satisfies

    sum_i b_i^2/(d_i+lambda)^2=1,
    w=O [b_i/(d_i+lambda)]_i.                           (7)

The left side decreases strictly wherever g is nonzero. Its limit is zero at
infinity. If g has a nonzero minimum-eigenspace component, it tends to infinity
at -d_1. If that component is zero, the endpoint limit is
`r0^2=sum_{d_i>d_1} b_i^2/(d_i-d_1)^2`. A regular root exists if r0>1;
orthogonality alone is not sufficient for the genuine hard case.

If the minimum-eigenspace component is zero and r0<=1, set

    lambda=-d_1,
    w0=(H-d_1 I)^dagger g,
    w=w0+sqrt(1-||w0||^2) a,
    a in eigenspace(d_1), ||a||=1.                      (8)

For r0=1 the added term is zero and w=w0. For r0<1 the minimizer set has
minimum-eigenspace dimension k_min: two choices if k_min=1, a continuum if
k_min>1. When g=0, w0=0 and a is simply a minimum eigenmode. Such a solution
can avoid the given teacher outputs rather than improve the inverse; it is
not evidence of successful molecular learning.

Deterministic tie rule: first maximize alignment with the previously declared
direction in the whitened coordinates (project its w_previous onto I1 and
normalize). If that projection is zero or the old direction has no positive B
energy, project original parameter coordinate vectors through Z' into I1 in
increasing original flattened-U index order; choose the first nonzero projection
and normalize with positive alignment to that coordinate. This depends on the
minimum-eigenspace projector rather than arbitrary signs of an eigenbasis.
Record k_min, whether the hard radius is zero, solution multiplicity
(ONE/TWO/CONTINUUM), selected tie index and whether previous alignment was used.
Continuity here is measured in whitened w, not asserted in Euclidean U.

For a solution of (6), the direct identity

    f(Zx)-f(Zw)=(x-w)'(H+lambda I)(x-w)>=0, ||x||=1

proves global minimality for this sphere. The mathematical lower bound is
`c0-lambda-g'(H+lambda I)^dagger g` when g is in the shifted range; (6) attains
it. This is a derivation for the stated equality problem, not an unsupported
transfer of an inequality trust-region theorem. In particular, lambda>=0 must
not be imposed: H=I, g=0 has sphere value c0+1 and lambda=-1, whereas its ball
minimum is at zero.

### The existing unit floor remains an actual constraint

After (7)/(8), (3) additionally requires `||Zw||<=10^8`. The ordinary sphere
minimum can violate this even when other admitted directions exist: a very
small positive e_i can have a favorable normalized objective but require a
huge v. This packet's finite algorithm **returns INCOMPLETE_UNIT_CONSTRAINT**
if its chosen candidate cannot satisfy the original unit admission. It does
not call it a constrained optimum, add a null component, clamp nu, delete a
small eigenvalue and declare equivalence, retry seeds, or silently solve a
ridge-modified problem. Another tied minimum might satisfy the floor even if
the declared tie choice does not; this version can conservatively return
incomplete in that case. A successful candidate that is a certified global
sphere minimum and is admitted is also optimal for (3). Otherwise only the
finite gap certificate below justifies a COMPLETE return.

## 5. Compact all-B accumulation without a raw response basis

The source flattens Uself as (a,channel,d) and Uedge as
(a,b,kernel,channel,d), in that order. Construct a fixed permutation to the
channel-major matrix `Z_U[channel, feature*D+d]`, feature ordered as C self
types then (a,b,kernel) with kernel=0,1,2. The permutation and inverse are
persisted by recipe; no numerical coefficient is reinterpreted by reshape.
The symbol Z_U here is unrelated to whitening Z in (5).

For each existing self/edge block (i,j), define phi_ij in R^L:
self entries c_ia on i=j; edge entries
`s_context*c_ia*c_jb*k_ijt` on j->i. Unused entries are zero. Set

    L_ij=phi_ij tensor F_j     [t by K],
    Araw_ij=Z_U L_ij,
    P_i=sum_j L_ij T_j        [t-vector].                  (9)

The current graph admits unique self-free directed edges plus one self block
per support. Duplicate or overlapping block identities are rejected; an
alternative graph would have to sum them BEFORE forming norms/Gram terms.
P_i produces the row response `Z_U P_i`. For support/channel row order,
`X[(i,c),(c',a)]=1[c=c'] P_i[a]`; channel-major flattening of response would
give the familiar I_m tensor P form after its own explicit row permutation.

For a single case, use q=m+3 and the same R_s as above. Accumulate

    G_E=sum_(i,j existing) L_ij L_ij',
    J_jk[a,(c,l)]=sum_i N_i[c,a] L_ij[l,k]   [q by p],
    E_s = I_m tensor G_E - sum_j sum_k J_jk' R_s^-1 J_jk;

    G_P=sum_i P_i P_i',
    Xi[a,(c,l)]=sum_i N_i[c,a] P_i[l]         [q by p],
    d[(c,l)]=sum_i r_i[c] P_i[l], bN=sum_i N_i' r_i,
    M_s=I_m tensor G_P-Xi' R_s^-1 Xi,
    h_s=d-Xi' R_s^-1 bN,
    c_s=sum_i ||r_i||^2-bN' R_s^-1 bN.                    (10)

E=sum a_s E_s; M/h/c0=sum b_s (M_s/h_s/c_s). Formula (10) retains nuisance
couplings across receivers and all B patient denominators. One J_jk and its
solved copy suffice: iterate sender then local coordinate, release before the
next k. This is the componentwise version of a qK-by-p nuisance sender table.
It avoids an `(nm)*(nK)*p` raw design and avoids retaining all n sender tables.
P_i is accumulated by receiver; G_E and J_jk by sender. Deterministic receiver
and sender adjacency traversals are required and their construction/read cost
is charged. No patient mixing is hidden in a one-case cache.

L_ij can be formed as a t-by-K tile or generated coordinate by coordinate from
phi and the sender frame. Select the tile size before allocation. G_E/G_P are
t-by-t; the two complete p-by-p statistics are still generally dense. Scalar
loops/blocked outer products can avoid p-by-p temporary products, but cannot
remove the p-squared stored statistics in this version. The existing CPU source
order and these reordered contractions need not be bitwise identical; their
rounding discrepancy is accounted for and directly checked in final replay.

## 6. Finite precision, certification and honest termination

The exact quotient in Section 3 is not an eigenvalue cutoff theorem. The
following is ONE finite dense algorithm, with success conditional on a numerical
certificate. It permits a spectral candidate to be approximate while certifying
the original full-p problem. This makes small positive eigenvalues, unresolved
null multiplicity and near-hard cases visible rather than hidden repairs.

### Frozen arithmetic target and outward bounds

The target of the certificate is exact real arithmetic on the pinned finite
input snapshots: r,N,F,context scalar, inventory, graph kernels, teachers and
integer denominators. F and the context scalar are the exact stored binary64
outputs of the declared source recipe at entry, not fresh trainable variables.
Their source regeneration must match recorded bytes in final replay. Products
in (9)/(10) define the reference linear map. Original source arithmetic may use
a different association, so its final objective must agree within a separately
bounded rounding budget. There is no claim that arbitrary floating evaluation
is exactly a linear map or that an initializer certificate solves native risk.

Use CPU binary64 point arithmetic for proposals and binary64 outward interval
arithmetic for certificates. For each elementary add/subtract/multiply/divide,
take the minimum/maximum of endpoint operations and widen each result by one
`nextafter` toward -/+ infinity. Division requires a denominator interval not
containing zero. For sqrt, require a nonnegative interval and widen its two
rounded square roots. Sum products in fixed index order with outward intervals;
never infer a zero or a sign from cancellation at the midpoint. Include
subnormal results by outward widening; overflow, NaN, or an unresolved
denominator is INCOMPLETE_ARITHMETIC. Fast midpoint Gram calculations can
accompany this pass, but their errors are enclosed by the interval sums.

R_s inverse action: form its interval entries from the same nuisance snapshot;
perform interval Cholesky with the usual scalar recurrence and interval
forward/back substitution. Every diagonal-pivot lower bound must be strictly
positive. These operations enclose each exact R_s solve, including nuisance
subtraction in (10); failure is incomplete, not a changed precision metric.
Keep full E/M/h/c0 endpoint enclosures. This costs extra arithmetic and storage
and can be conservative; ordinary torch `allclose` alone is not this certificate.
No interval implementation is asserted to exist in the current source.

### Candidate computation (bounded; no optimum claim from truncation)

Symmetrize the midpoint E and M as a declared proposal operation while retaining
the original endpoint enclosures. Build the known structural-gauge columns
(4a) in original coefficient order, grouped by channel and self/recipient/kernel.
Use deterministic Householder QR with fixed signs/order to obtain a numerical
orthonormal complement B_g; process repeated small group blocks rather than
claiming an unbounded full-Q workspace. Require finite values and
`||B_g'B_g-I||_F<=10^-10`, and record the full E/M map residual in the omitted
structural directions. These are candidate diagnostics, not an exact-null
certificate. If QR/work bounds cannot be satisfied, return
INCOMPLETE_STRUCTURAL_COMPLEMENT. Use B_g' Ehat B_g, B_g' Mhat B_g and B_g' hhat
for the candidate problem, carry B_g through the final direction lift, and
retain ORIGINAL full-p endpoint statistics for all gap/floor checks.
Set Eprop=B_g' Ehat B_g. Compute Eprop eigenpairs with a deterministic
cyclic Jacobi routine, fixed pair order, at most 64 full sweeps, explicitly
bounded workspace and finite residual/orthogonality checks. Reject a proposal
eigensystem failing residual `||Eprop V-V diag(ehat)||_F <=
10^-10 max(1,||Eprop||_F)` or orthogonality `||V'V-I||_F<=10^-10`.
These residual checks only admit a proposal; they do not certify exact rank.

Set the prospective *proposal* threshold
`tau_prop=64*2^-52*max(1,||Eprop||_F)`. Use ehat>tau_prop to build a candidate
whitener; record all omitted intervals and their total count. No omitted
direction is called exact null without an independent algebraic certificate.
An empty retained space returns INCOMPLETE_NO_RESOLVED_DIRECTION. A tiny but
useful mode can therefore be missed at this stage; the full-p gap check must
reject any materially suboptimal candidate. Changing this threshold after
observing a failure is not part of this version.

Compute H/g and its deterministic Jacobi eigensystem with the same 64-sweep
cap. At point arithmetic, group a minimum-eigenvalue cluster using
`tau_H=64*2^-52*max(1,||Hhat||_F)` only to propose a hard-case construction.
Record this as NUMERIC_MINIMUM_CLUSTER, never a proof of true multiplicity.
Try the exact mathematical branches (7)/(8) on this proposal system: nonzero
minimum projection or r0>1 selects a regular root; a numerically unresolved
projection can select the hard proposal but still needs the original gap check.

For the regular branch write delta=lambda+d_min>0 and evaluate
`sum_i b_i^2/(d_i-d_min+delta)^2`. Begin the upper bracket at
`max(||g||,2^-1022)` (rounded upward); this yields a value <=1 in exact proposal
arithmetic. Permit at most 32 doublings to establish the upper sign. Treat zero
as the analytical lower endpoint with its pole/endpoint limit; use at most 256
deterministic bisections. Stop when the unit residual <=10^-12 or the endpoints
become adjacent representable numbers; otherwise return INCOMPLETE_ROOT.
Overflow, unresolved endpoint sign or unresolved tiny delta is incomplete.
The ordinary norm correction to form an exactly specified candidate direction
is recorded and re-certified; it is not a clamp of the source response unit.
The hard proposal uses (8), the declared previous/canonical tie rule and a
nonnegative radius check. Negative radius from rounding is not clamped to zero;
it returns INCOMPLETE_HARDCASE. No random tie breaking or seed retry occurs.

### Full-p certificate, including omitted directions

Round the proposed stored unit-U payload first, then let x denote that exact
nonzero binary64 payload and recompute every certificate on x. Its mathematical
unit representative is u=x/||x||; set v=x/sqrt(x'Ex). Interval evaluation must prove
`x'Ex>0` and `(x'Ex)/(x'x)>=10^-16`. This proves nu(u)>=10^-8 and
||v||<=Rmax exactly for the pinned reference problem. A boundary interval
straddling the floor is INCOMPLETE_UNIT_CONSTRAINT. The stored binary64 x must
also pass the source sphere guard and independently recomputed source unit;
no floor tolerance can admit a value below 10^-8. Homogeneity makes the exact
reference normalized response the same for x and its mathematical unit
representative. Source rounding and the source's own unit-floor check remain
separate obligations. No subsequent coefficient rounding or normalization is
allowed after this certificate.

For any real lambda and mu>=0 with

    Kdual=M+lambda E+mu I >= 0,

and any finite y, set d=h-Kdual y. For every feasible v in (3), completing a
square gives the **valid, possibly conservative** lower bound

    f(v) >= c0-lambda-mu Rmax^2-y'Kdual y-2 Rmax ||d||.  (11)

Use outward interval lower/upper evaluations in (11). This needs no assertion
of strong duality for the two-constraint problem. If Kdual>0 and a certified
linear solve for Kdual y=h is available, the usual stronger bound is
`c0-lambda-mu Rmax^2-h'Kdual^-1 h`. Both bound the ORIGINAL full-p feasible
set, not only the retained proposal space. Also use the intrinsic lower bound
zero because (2) is a sum of squared residuals. Take the largest valid lower
bound obtained and record which one was decisive.

Try the pair (lambda_hat,0), then for j=0,...,31 try the two pairs
`(lambda_hat+2^j delta_lambda,0)` and `(lambda_hat,2^j delta_K)`, then (0,0).
Here `delta_lambda=64*2^-52*max(1,||Hhat||_F)` and
`delta_K=2^-52*max(1,||Mhat+lambda_hat Ehat||_F)` are rounded upward.
This is exactly 66 prospective certificate pairs, with no outcome-driven
extension. Upward lambda shifts can resolve full-rank near-hard PSD ambiguity
at a modest explicit dual-bound cost; shifts do not change the proposed U.
Both shifts are used ONLY in the certificate, never added to the fitted
objective or the statistic E.
With lambda>=0,mu>=0, PSD follows algebraically from (1), including singular
matrices, so (11) with y equal to the candidate v is available without a
matrix inverse. With lambda<0, require positive-pivot interval Cholesky of
Kdual for the stronger solve bound. If that fails, that certificate attempt
is discarded. A successful scalar-only bound must still meet the gap test.
Exactly singular negative-lambda hard cases may consequently be unresolved;
this version then returns INCOMPLETE_CERTIFICATE. It does not pretend a tiny
positive shift has zero cost: mu*10^16 is fully included in the bound.

Set prospectively `eps_opt=10^-7*max(1,c0_upper)` and
`eps_replay=10^-8*max(1,c0_upper)`; these are NEW proposed algorithm tolerances,
not edits to current study thresholds. Form an upper enclosure f_upper of
the candidate normalized reference objective directly from (1) or fresh
streaming residuals, enclosing the normalization. Require

    gap_upper=f_upper-max(0,valid_lower_bounds)<=eps_opt.  (12)

Require the interval widths used for f and the chosen bound to be <=eps_opt/4
each; broad enclosures must not be interpreted as convergence. Store the
certificate lambda/mu/y digest, residual upper bound, PSD route, primal upper,
dual lower, gap, exact floor enclosure and omitted spectral intervals. Exact
zero hard cases can use the zero loss lower bound when their residual objective
is actually within tolerance; otherwise numerical ambiguity remains incomplete.
The exact hard-case mathematics is complete; universal finite success is not
claimed. A matrix-free or arbitrary-precision replacement is not smuggled into
this algorithm if this dense finite certificate cannot close.

Fresh complete-B source replay must regenerate identical frozen F/context/r
snapshots, evaluate the original U-only objective and global unit, and bound
its arithmetic difference from the reference value by eps_replay. Specifically
require max(abs(J_source-f_lower),abs(J_source-f_upper))<=eps_replay, using
outward evaluation; merely lying inside an enlarged interval is insufficient.
Report reference gap and source-rounding budget
separately. No COMPLETED_GLOBAL_OPTIMUM wording is permitted: the successful
status is COMPLETE_CERTIFIED_INITIALIZER_TOLERANCE with the numerical gap.

## 7. Explicit memory and work admission

All caps are fixed in a NEW prospective initializer configuration before any
future computation: per-array bytes, aggregate resident bytes, reserved dense
workspace bytes, elapsed deadline, operation/count ceilings and deterministic
kernel recipes. Reuse caller limits by the minimum of each applicable cap;
this record changes no actual cap. Shape products use checked integer
arithmetic. Reject before allocation, not after a giant design is materialized.

| Storage object | Maximum binary64 payload | Lifetime |
|---|---:|---|
| E/M endpoint enclosures | 4 p^2 scalars | statistics through certificate |
| E/M midpoint proposals | 2 p^2 | proposal phase |
| eigensystems, whitener, H and factors, dual endpoints/factors, product scratch | reserved within a further 14 p^2 | arena-managed, known algorithm only |
| G_E/G_P with interval endpoints | 4 t^2 | one complete case |
| Xi, J_jk, solved tables and their interval work | at most 8 q p | sender k streamed; no n multiplier |
| R_s/factor/solve scratch | at most 8 q^2 | one case |
| h/d/candidate/eigenvalues/interval vector work | at most 32 p scalars | phase-dependent |
| L, frame and teacher contraction tile | at most 8 t K+8 t scalars | one block/receiver/sender |
| case snapshots | n(DK+K+m+mq+C) scalars plus original graph and adjacency | one case; actual input ownership charged |

A conservative NEW dense-workspace reservation is therefore

    8*[20p^2+4t^2+8qp+8q^2+32p+8tK+8t]

plus the complete admitted case snapshot/adjacency and existing live caller
state. Each listed array independently obeys the per-array cap; the sum and
all simultaneously live caller allocations obey the aggregate cap. Existing
model/baseline/tail state, all-B teacher tensors already retained by the current
teacher interface, prepared cases, bank buffers, source leases and rollback
snapshot are INCLUDED in the live-state estimate. They are not made free by
being caller-owned. If an implementation keeps additional copies or invokes an
eigensolver with unknown scratch, admission fails until their maximum liveness
is bounded. A runtime RSS guard complements this declared allocation bound;
neither replaces the other. File cache and source hash work are reported as
resource costs even when excluded from language-level array payload.

If 8p^2 exceeds a per-array cap or the arena plus resident state exceeds the
aggregate cap, return INCOMPLETE_DENSE_BUDGET before statistics. No shrinking
C/m/D, moving to a server, secret low-rank truncation, disk-backed dense solve
or uncompleted matrix-free promise occurs. This version deliberately addresses
moderate p. Its p-squared cost grows as `(D/K)^2` versus the old K-width
coefficient parameterization. Original field capacity increases remain:
GK->GD dictionary entries, C(D-K)K chart entries and p_K->p_D response entries;
inverse unknown count remains nK. No equal-capacity claim follows.

An executable conservative work estimate includes, per case, frame construction,
two graph orientations and raw contractions; `O((n+e)t^2 K)` for raw G_E,
`O(n t^2)` for G_P, `O(n m q t)` for Xi, and
`O(n K (q^2 p+q p^2))` for the streamed nuisance sender corrections, plus q-cube
Schur work. Sparse feature structure can reduce actual multiplications, but
only counted executed contractions earn that reduction. Spectral proposal
cost includes the structural-gauge small SPD systems/complement QR and at most
two 64-sweep cyclic Jacobi solves, each O(p^3) as a worst-case
envelope; root work is at most 32 bracket expansions plus 256 bisections.
Certificate attempts are at most 66 multiplier pairs, each potentially a
dense interval factorization/solve; count attempts and failures. These bounds
can be expensive. Tightening the implementation to reuse a successful PSD
route does not erase completed work.

The complete ledger separates: source/case/image passes; physical/logical/hash
bytes and checkpoint traversal; inventory/chart/context work; teacher input
digest and original teacher-fit work; response reader forward rows; graph
sort/traversal and kernel evaluations; every interval scalar/Gram contraction;
Schur/eigen/factor/linear solve attempts and returns; eigensweeps/rotations;
root/dual attempts; candidate projection; final source replay; fixed-state
digests; leases; rollback/persistence; and wall/RSS high water. There is one
operator initializer invocation/commit, not one arithmetic operation. It is not
recorded as zero optimization because SGD updates are absent. Upstream direct
and atlas fits and subsequent native updates remain in total all-patient cost.

## 8. Complete future execution, handoff and deployment

1. After the existing direct/atlas initialization has COMPLETELY returned,
   validate its full B ancestry and final refreshed K teachers. No RNA scan,
   new teacher fit or teacher-centering variant is introduced by this stage.
   Authenticate original B/support/patient/gene order, fixed scales, W/S, graph,
   nuisance, inventory, context, reader and source/kernel versions. Snapshot
   coefficients, flags, gradients, RNG and any caller optimizer state.
2. Preflight all shapes, aggregate memory/work/deadline bounds, deterministic
   response rendering and identities. Open complete source/bank leases using
   the caller's original session, including inherited assay identity obligations
   without using C or held RNA. Hashes and lease exit costs are charged.
3. Make one complete B fixed-response/statistics pass in canonical case order.
   Evaluate each fixed reader response once, record r/F/context digests and
   build (10) with outward bounds. Stream per-case r/F instead of retaining a
   whole-B image-response graph. The retained original teacher table and bank
   still count toward resident state. All statistics belong to one immutable
   old model; a changed flag, buffer, prepared identity or source invalidates
   the entire accumulation.
4. Run the bounded spectral proposal and full-p certification. If any required
   step fails, return a named INCOMPLETE receipt and no new U. Do not silently
   fall back to SGD and report this algorithm as complete. An explicitly
   separately configured SGD control is a different future learner.
5. Keep the certified candidate private. Make a second complete B fixed-reader
   traversal for final source replay, exact input-digest comparison, objective
   and unit verification. No learned update occurs between the two passes.
   If an independently owned response cache is instead declared prospectively,
   its full write/read/hash/resident or disk costs must replace the saved
   traversal in the ledger; this packet defaults to two traversals and no new
   response cache. Finish original bank/source checkpoints and leases before
   publishing a completion receipt. Deadline includes these final operations.
6. Commit only U and its initializer provenance after all checks and successful
   lease exits, under the original transaction's rollback discipline. W/S/r/
   precision/context/teachers/count units and their flags must match entry.
   U has no Adam moments. Every exception restores parameter/gradient/optimizer/
   flag/RNG state; retain failure ledger and partial statistics provenance as
   incomplete, with no fitted model. Persistence failure also prevents commit.
7. Discard teacher rows from the forward path, as in the current learner.
   Resume the finite native-risk joint learning of W/S/U, reader/tail/background,
   context and precision at the new U. Recompute the all-B unit as these change;
   E/M/h are now STALE and may not be reused. Use the actual finite F-solver
   adjoints and the complete U/context/S global-scale derivative. This solver
   creates no license to replace finite adjoints with exact-root derivatives.
8. After native training, recompute/bind final B nu to S/U/context/preparation,
   verify the full native risk, seal C predictions, fit only the C scalar alpha,
   and export the same H-only field family without a B+C refit. Final scientific
   selection remains the user's.

Persisted training provenance adds initializer name/version, original and
channel-major U layout recipe, fixed-input digests, B patient/support totals,
all proposed numeric/resource limits, statistics digests, candidate retained
dimension, omitted intervals, hard/near-hard classification and tie record,
certificate and final replay receipt, total cost and successful transaction.
It does not store training r/T/E/M/h as deployment dependencies. Runtime state
remains W/S/U/context, the image/direct/response/precision states, frozen
inventory/preparation/panel, count scales, final B nu and C alpha. On a new
complete H case: build F, Braw F and r; divide by saved final B nu; execute
the existing finite whole-case inverse; decode `ReLU(d0+c_R W F_i z_i)` and
mix by alpha. No label, target RNA, teacher, target depth or new-H scale fit
is available. The initializer receipt does not turn this into a causal or
identified biological operator.

## 9. Internal counterexamples and repairs

* Optimizing Araw T first and normalizing afterward solves a different objective:
  the direction that minimizes unnormalized least squares need not minimize
  (2). Deriving v before the solve removes that mismatch.
* Using I instead of Q0, receiver F_i on an edge, case-local nu, or N_s rather
  than N_p changes E/M/h. Equations (9)/(10) retain the actual sender map,
  nuisance cross-couplings and full patient weights.
* E necessarily has the fixed-S structural gauge (4a), even with informative
  H and SPD Q0. Orthogonal removal of this exact gauge preserves every H map
  and improves the unit margin; unverified floating compression still needs
  the original certificate. Remaining B-only null directions can affect unseen
  H. Their canonical zero choice is an extrapolation bias, not identification.
* A small positive E eigenmode can require ||v||>10^8. Returning incomplete
  preserves the original admitted model; an unconstrained solution is not
  repaired by changing the normalizer.
* A repeated minimum eigenvalue or zero g breaks a regular-only secular
  implementation. Equation (8) gives the actual solution family. Finite near-
  hard classification earns completeness only through the full-p certificate.
* E/M floating cutoff can remove the best direction. Original-matrix bounds
  in (11)/(12) expose that loss; the exact quotient proof does not authorize
  treating every numerically small eigenvalue as zero.
* A globally excellent teacher fit can overfit B residuals, learn image nuisance,
  favor a teacher-null response mode or give poor positive-ridge inverse codes.
  Native-risk joint learning remains necessary and may worsen or erase any
  initializer advantage. No native-risk monotonicity claim is made.
* Dense p-squared storage and sender corrections can exceed the cost of a few
  ordinary U steps. The operation has a moderate-p admission regime, not a
  universal speedup. Its conservative interval certificate can reject a valid
  solution, especially with negative lambda, singular E or the large norm cap.

Grouped future evidence, only after mechanism/source maturation and under
ROOT's actual authorization, compares this initializer with the same field,
same W/S/teachers/reader seed and same subsequent native schedule using ordinary
U-SGD. Report initializer objective gap and all-patient total cost together
with the fixed native-count endpoint; multiple seeds are an evidence design,
not retries inside this solver. Same-D common-frame/direct contextual controls
remain relevant to the broader field operation. These comparisons are evidence
for the construction, not the contribution itself and not a new card here.

## 10. Original mathematical sources and actual evidence boundary

Moré and Sorensen, [Computing a Trust Region Step, ANL-81-83](https://digital.library.unt.edu/ark:/67531/metadc283525/m2/1/high_res_d/metadc283525.pdf),
December 1981 report underlying the 1983 journal paper: original introduction,
Section 2 lemmas and hard-case construction, and opening Section 3 algorithm
were read. Their shifted-system, secular-equation and minimum-eigenspace repair
are credited foundations. The source treats a ball; our normalization fixes an
equality sphere, and its multiplier sign and norm-floor qualification were
derived explicitly above. No paper runtime or convergence result is claimed
for this new implementation.

Adachi, Iwata, Nakatsukasa and Takeda,
[Solving the Trust-Region Subproblem by a Generalized Eigenvalue Problem](https://people.maths.ox.ac.uk/nakatsukasa/publishedpdf/TRSrev2rev.pdf):
original introduction/optimality conditions, secular reduction, and Section 4
hard-case definitions and construction were read. Their ellipsoidal and hard-
case treatment supports the mathematical comparison. We do not implement their
generalized-eigenvalue solver, transfer their sparse complexity claims, or
claim that a bounded two-constraint problem inherits strong duality from it.

The task-specific change is the complete-B response normalization reduction,
its sender-frame/nuisance sufficient statistics and its integration as U-only
learning before native-risk inversion. Sphere/trust-region algebra, statistics
compilation and numerical certificates individually have established foundations;
priority over all existing methods is unestablished.

Live reads: D297 principles and innovation guidance, current ownership/model
policy, FULL positive_operation_v002 MD/JSON and root intake, FULL NEW field
model/learning/operator/teachers as text, and relevant inherited raw blocks,
reference energy, initializer, native backward and transaction source paths.
Source input pins/read depth are in the companion JSON. No source was imported,
parsed as Python, compiled or executed. No original assay arrays, pixels, weights,
process/GPU/server state or credentials were accessed. No scientific numerical
calculation, fit, test, new agent, app chat, external message or Git operation
was performed. Two documentation writes and document-only metadata validation
are the entire mutation scope. Requested critical routing was read from live
policy; hidden runtime identity is not attested and no fallback was used.

This record leaves the existing actual invocation/card/source intact, leaves
the 53 newly authored field checks UNEXECUTED, and selects no final mainline.
The complete solver construction is available for ROOT intake; implementation,
numeric feasibility and utility remain unmeasured. Final verified receipt:
**ALLSTOP**.
