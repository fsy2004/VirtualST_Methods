# Current-response tensor metric for complete native-count learning

Record `NTRI-NATIVE-TENSOR-METRIC-20261021-001`; 2026-10-21.
Owner `/root/native_tensor_metric_math_v024`; sole repository
`C:/Users/fsy/Desktop/VirtualST_Methods`; hub
`01a15e53-1f4a-7ca3-a01c-cd984db6b1a6`.
Status: COMPLETE INTERNAL MATHEMATICAL CANDIDATE; UNIMPLEMENTED, UNEXECUTED,
UNMEASURED, UNRELEASED. Only this MD and its companion JSON are owned.
The final scientific mainline remains user-owned. Full-metric v001, the separate
full-Gram GEMM construction, all previous sources/cards/results, and prior STOP
roles are preserved. This packet is a changed approximate learning rule.

## 1. Positive operation, source facts and chosen design

Replace the native-joint U response metric by the product of two current-response
partial-trace factors. Correlations among morphology-response features and among
global molecular-frame coordinates are retained within their respective factors.
An L-by-L and a D-by-D factor replace a (LD)-by-(LD) factor; the same complete
native covector drives a true metric-sphere KKT direction. This creates a concrete
learning capability at factor storage O(L^2+D^2) and factorization O(L^3+D^3),
while accepting loss of feature/frame dependence. It adds no predictive capacity.
Improved native progress per gradient or wall time remains a hypothesis.

ROOT supplied the partial traces and normalized-factor seed. The chosen operation
retains that seed, fixes one canonical dimensionless tau=1 for this first candidate,
and makes the product metric have mean eigenvalue one. All formulas below allow
tau>0 for analysis; no tau search, adaptive damping, retry, or second learning-rate
owner is specified. The actual step is exclusively FitConfig.operator_learning_rate.
Internal repairs completed here: distinguish raw from normalized and regularized
equivalence; retain actual finite frame traces; aggregate the molecular marginal
once per sender; qualify tensor-basis invariance; prove a lawful dependence-loss
counterexample; retain a true KKT projection for radial finite covectors; and bind
the entire new learner to an owned outer provenance envelope.

Live D310 source intake reports 36 distinct constructed PASS contracts plus one
host file-symlink SKIP, with two invented public CPU fits, eight optimizer attempts,
seven commits and one rollback; it is frozen computational evidence for full
metric v001, not this tensor learner. Its scalar Gram production cost is unmeasured.
Actualv002 remains CLOSED after 7200.015 s, with no held score and no retry.
Neither that throughput failure nor these constructed checks establishes field
efficacy. This candidate does not reopen the actual card or solve the much larger
direct-arm cost by assertion.

## 2. Complete estimator and lawful information

For B case s, support i, morphology simplex c_si and chart parameters S_a,

    S_si = sum_a c_sia S_a,
    F_si = [I_K; S_si] (I_K + S_si^T S_si)^(-1/2),
    Rraw_sij = Braw_sij(U,context) F_sj,
    R_s = Rraw_s / nu_B,
    z_s = F_finite(R_s,Q_s,r_s,rho),
    f_si = ReLU(d0_si + c_R W F_si z_si),
    mu_si = d0_si + alpha (f_si-d0_si).                         (1)

W is G-by-D with orthonormal columns; each S_a is in its existing Frobenius ball;
the full existing coefficient vector u=U has Euclidean norm one. F_si is D-by-K;
the inverse unknown width remains K, and D can exceed K. Local frames enter BOTH
sender response and the native decoder. The fixed B private direct model d0,
gene panel, H preparation, reference units and original finite solver remain.
The target is expected observed captured counts on declared native supports;
no absolute molecule, causal perturbation or cell-state identification follows.

P is the number of B patient groups; N_p is the sum of ORIGINAL support counts
over all B cases belonging to p; D_p is that patient's observed native-entry count.
With c_B fitted on B, the native objective and actual response unit are

    R_B = sum_observed (f_sig-Y_sig)^2 / (P D_p c_B^2),
    Q0_s = I - N_s (I+N_s^T N_s)^(-1) N_s^T,
    a_s = 1/(P N_p K),
    nu_B^2 = sum_s a_s tr(Rraw_s^T Q0_s Rraw_s), nu_B>=1e-8. (2)

The nuisance matrix N_s is unrelated to support denominator N_p. Zero observations
remain observed; missing entries are excluded before arithmetic. Use all B cases
and complete patient denominators. D_p/mask counts must NEVER replace N_p K in the
response metric. No C/held targets, teachers, target depth or extra backbone call
are inputs to the factor construction.

Every gradient remains the old-state actual finite native backward. In particular,
if V_s is the adjoint of normalized R_s and c=sum_s <V_s,Rraw_s>, then

    grad_Rraw_s = V_s/nu_B - a_s Q0_s Rraw_s c/nu_B^3.        (3)

Serial case reversal plus one complete-B nu VJP includes S through BOTH frame
uses and nu, U/context through response and nu, W through the decoder, and all
image/response/background/precision Euclidean paths. The tensor metric is detached
optimizer state; its derivative is not added to the loss. Existing zero-RHS
first-order convention, detached finite stopping decisions and ReLU kinks remain.
First-order loss claims require a smooth stable actual finite trace/active set
where the supplied g is the derivative. Homogeneous u^T g=0 by itself proves no
such derivative equivalence. No exact-root implicit gradient is substituted.

## 3. Exact marginal construction and the approximation it chooses

Set C=morphotype count, L=C+3C^2, t=LD, p=mt. Source U is feature/channel/D with D
fastest. Self feature indices are a; edge features are C+(a*C+b)*3+kernel. Permute
to channel/feature/D and reshape each channel to X_c in R^(L by D). Every feature,
including currently unused edges, remains in L; no dummy-coordinate deletion.
For each unique self or directed self-free block r=(s,i,j), phi_r in R^L contains
c_sia for self, or context_s*c_sia*c_sjb*k_sijt for edge. Define H_j=F_sj F_sj^T.
With the OLD S and context, the frozen full geometry is exactly

    G0 = sum_r a_s (phi_r phi_r^T) tensor H_j,              [t,t]
    A  = Tr_D G0 = sum_r a_s tr(H_j) phi_r phi_r^T,         [L,L]
    B  = Tr_L G0 = sum_r a_s ||phi_r||^2 H_j,               [D,D]
    T  = tr(G0) = tr(A) = tr(B) > 0.                         (4)

G0 is conceptual here and NEVER allocated. These are uncentered second moments,
not centered covariances. The actual finite F trace is used: tr(H_j)=||F_j||_F^2,
not the ideal constant K. Unique blocks are essential; duplicate graph entries
are rejected before squaring. The actual original Q0 unit (2) is unchanged.

The canonical marginal reconstruction and dimensionless factors are

    Ghat0 = (A tensor B)/T,       tr(Ghat0)=T,
    Abar = L A/T,                tr(Abar)=L,
    Bbar = D B/T,                tr(Bbar)=D,
    P_tau=(Abar+tau I_L)/(1+tau),
    Q_tau=(Bbar+tau I_D)/(1+tau),
    M_tau=P_tau tensor Q_tau,    M_U=I_m tensor M_tau.        (5)

Exact arithmetic gives PSD A,B and strictly SPD P_tau,Q_tau for tau>0. Their
eigenvalues lie in [tau/(1+tau),(L+tau)/(1+tau)] and the D analogue. Thus

    tau^2/(1+tau)^2 I <= M_tau <= (L+tau)(D+tau)/(1+tau)^2 I,
    tr(M_tau)=t, cond_2(M_tau)<=(1+L/tau)(1+D/tau).           (6)

This is an SPD response-coordinate metric, not a Fisher or native Hessian.
The bound can be WORSE than the full metric's 1+t/tau bound. Its main guaranteed
capability is smaller structured storage/solves, not universally better condition.
For canonical tau=1 the factors are (Abar+I)/2 and (Bbar+I)/2. This value is a
prospective construction choice, not a tuned or scientifically validated value.
No primal ridge, gauge quotient, spectral truncation, new latent teacher or
normalizer clamp is introduced.

### 3.1 Exact separability and exact regularization distinction

If G0=X tensor Y with nonzero PSD X,Y, its partial traces give
Ghat0=G0 and Abar tensor Bbar=tG0/T. This also holds if all sender H_j are the
same, or all normalized phi outer products are the same. It does not require
full rank. Conversely the reconstruction is exact exactly when G0 equals the
product of its trace-normalized marginals; it is not a generic sum identity.
No best-Frobenius-Kronecker-approximation assertion is made.

Even in that exact separable regime, factor damping differs from isotropic full
damping. To compare equal mean scales define

    F_tau=(t G0/T + tau I_t)/(1+tau).

Then, in the separable regime,

    M_tau-F_tau = -tau/(1+tau)^2
                     (Abar-I_L) tensor (Bbar-I_D).           (7)

For tau>0, equality requires Abar=I or Bbar=I (including one-dimensional modes).
The frozen SOURCE full metric is tG0/T+tau I=(1+tau)F_tau, without the denominator.
Therefore even equality in (7) gives a scalar-different direction at the SAME eta.
A fair future comparison must state this scale difference; changing the old
method's scale would be an explicit new control, never a silent equivalence claim.
As tau grows without bound, (5) tends to I and its step tends to ordinary sphere
SGD at the ORIGINAL eta. As tau goes to zero, weak/null factor directions can
amplify error and reject. These analytic limits are not extra execution modes.

### 3.2 What dependence is discarded, and conditional comparison bounds

For each nonzero block, let x_r=||phi_r||^2, y_r=tr(H_j),
w_r=a_s x_r y_r/T, P_r=phi_r phi_r^T/x_r, Q_r=H_j/y_r. Zero x_r blocks contribute
nothing. Sum w_r=1. Define rho=G0/T, rho_A=A/T, rho_B=B/T. Then

    Delta = rho-rho_A tensor rho_B
          = sum_r w_r (P_r-rho_A) tensor (Q_r-rho_B),
    ||Delta||_2 <= ||Delta||_F
       <= epsilon := sqrt[(1-tr(rho_A^2))
                        (sum_r w_r tr(Q_r^2)-tr(rho_B^2))]. (8)

This is Cauchy-Schwarz in the Frobenius tensor space, since tr(P_r^2)=1.
For exact orthonormal frames, tr(Q_r^2)=1/K. Thus (8) quantifies the dependence
discarded when normalized feature outer products and frame projectors vary
together. Independence under w is sufficient, not necessary, for Delta=0.
No stochastic independence of patients or biological variables is inferred.

For general G0,

    M_tau-F_tau = -t Delta/(1+tau)
                 -tau (Abar-I) tensor (Bbar-I)/(1+tau)^2.    (9)

Consequently ||M_tau-F_tau||_2 is at most
e=t epsilon/(1+tau)+tau||Abar-I||_2||Bbar-I||_2/(1+tau)^2.
If e < f_min=tau/(1+tau), then
(1-e/f_min)F_tau <= M_tau <= (1+e/f_min)F_tau, including tangent restrictions.
One may upper-bound the two spectral norms by Frobenius norms. This is an
explicit CONDITIONAL analytical closeness bound; it can be vacuous. It is not
computed or asserted as a certified rounded diagnostic in the first learner.
Producing a future finite certificate would also require outward bounds for
all assembled moments, not inserting rounded purities into (8).

Without any closeness condition the following loose dimension/tau bounds hold:

    [tau^2/((1+tau)(t+tau))] F_tau <= M_tau
       <= [(L+tau)(D+tau)/(tau(1+tau))] F_tau.               (10)

They follow only from the min/max eigenvalue bounds and can be very weak. The
full-metric nuisance relation E<=I_m tensor G0<=kappa_N E still concerns G0;
it does NOT transfer directly to M_tau with the same kappa_N or ideal m+4.
Any composition must first use a valid (9)/(10) comparison and the matching
regularized full reference, carrying every factor and scale explicitly.

There is a stronger unconditional IDEAL bound specific to the present frame law,
suggested by ROOT and independently derived here. Since F_j^T F_j=I_K, H_j is a
rank-K orthogonal projector: H_j<=I_D and tr(H_j)=K. Set r=D/K>=1 and C0=tG0/T.
Then G0<=(A/K) tensor I_D, C0<=r Abar tensor I_D, and Bbar<=r I_D. Write
Qprod=(Abar+tau I) tensor (Bbar+tau I). Its PSD expansion gives
Qprod>=tau Abar tensor I+tau^2 I, hence

    C0+tau I <= (r/tau)Qprod,
    [tau/(r(1+tau))] F_tau <= M_tau
        <= [(L+tau)(r+tau)/(tau(1+tau))] F_tau,
    cond_2(M_tau) <= (L+tau)(r+tau)/tau^2.                  (10a)

The first inequality uses r*tau>=tau; the upper comparison uses
M_tau<=(L+tau)(r+tau)/(1+tau)^2 I and F_tau>=tau/(1+tau)I.
This requires NO independence or small Delta. It supplies a coarse response-
geometry control for the actual ideal local-frame family while retaining the
dependence-loss counterexample. Constants can remain large; it is not near-
equivalence or native curvature control. For
Eref=(t E/T+tau I_p)/(1+tau), the original nuisance bound implies
Eref<=I_m tensor F_tau<=kappa_N Eref. Composition therefore yields

    [tau/(r(1+tau))] Eref <= M_U
      <= kappa_N [(L+tau)(r+tau)/(tau(1+tau))] Eref.         (10b)

The additional factors in (10b) cannot be suppressed to report just m+4.
If exact products of stored frame leaves instead satisfy a verified uniform
||F_j^T F_j-I||_2<=eps<1, then replace r by
r_eps=D(1+eps)/(K(1-eps)); H_j<=(1+eps)I and tr(H_j)>=K(1-eps)
prove both required marginal bounds. Rounded assembled moments and stored
Cholesky products require their OWN perturbation/error qualification before
claiming (10a)/(10b); no uniform frame-error or rounding certificate was computed.
Finite admission below relies on stored-factor SPD and covector sign, not on
asserting these ideal comparison constants for every binary64 execution.

### 3.3 Lawful counterexample and internal response to it

Take C=2,D=2,K=1, one-hot inventories e1/e2 at equal B support weight, a self-only
graph, and charts S1=s,S2=-s with 0<s<=beta. Then
F_+=(1,s)^T/sqrt(1+s^2), F_-=(1,-s)^T/sqrt(1+s^2) are legal local frames. In the
two active self-feature blocks, G0 is proportional to diag(H_+,H_-). A is
proportional to diag(1,1), and B to H_++H_-. Swapping the charts gives DIFFERENT
G0 with IDENTICAL A and B. All L=C+3C^2 coordinates remain; edge coordinates
have zero raw weight and retain their metric shift. This is a symbolic family,
not generated data or an executed numerical example.

In feature 1, v=(-s,1)^T/sqrt(1+s^2) satisfies v^T H_+ v=0 but
v^T[(H_++H_-)/2]v=2s^2/(1+s^2)^2>0. Thus no finite universal constant c makes
Ghat0<=c G0: the approximation adds energy in some full-geometry null directions.
U can have nonzero self coefficients along the first molecular coordinate so
that the actual Q0 response energy is positive; a degenerate nu is not needed
for the counterexample. The original nu floor still requires its ordinary check.
For ideal frames A=K sum a_s phi phi^T, so changing charts cannot affect A;
only the pooled B responds. This precisely locates the information discarded.

The repair is to retain the complete g/native model and honest approximation
scope, use strictly positive factor regularization and original transaction
checks, and preserve full G as a comparator. SPD KKT descent survives dependence
loss, but native curvature matching and transfer may deteriorate. The first
candidate does not add data-driven mixtures, clustering, extra factors or a
correlation-dependent fallback. Such changes need their own complete mechanism.

## 4. Metric sphere update with two small factor systems

Let row-major vec_D(X) flatten the L-by-D matrix with D fastest. Then
(P tensor Q)vec_D(X)=vec_D(P X Q^T). Factor P_tau=C_P C_P^T and Q_tau=C_Q C_Q^T
once each. For each channel and each RHS V in {G_c,X_c}, solve

    P_tau Z = V;             Q_tau Y^T = Z^T,
    hence Y=P_tau^(-1) V Q_tau^(-1).                        (11)

These are two SPD solves per RHS/channel, implemented as four triangular
operations; with BOTH U and g there are four SPD solves per channel, not two
total. Counts with scalar RHS columns are 4m(D+L) triangular RHS solves. Never
form a full Kronecker matrix or explicit inverse. Let h=M_U^(-1)g and b=M_U^(-1)u.
Use the one global sphere, not independent per-channel spheres:

    beta_KKT=<u,h>/<u,b>,
    d=-h+beta_KKT b,
    u_trial=(u+eta*d)/||u+eta*d||, eta=FitConfig.operator_learning_rate. (12)

The exact KKT equations for min_d <g,d>+0.5<d,M_U d>, subject to <u,d>=0,
give (12), <u,b>>0, <u,d>=0 and

    <g,d>=-<d,M_U d><=0,
    strict unless g is parallel to u.                       (13)

Adding any scalar multiple of u to g leaves d unchanged. Euclidean projection
AFTER preconditioning is a different rule and can ascend for a covector with a
radial component. No assumption that floating g is exactly tangent is needed.
The retraction is defined since ||u+eta*d||^2=1+eta^2||d||^2 in exact arithmetic.
On the smooth stable branch of (3), (13) gives U-only first-order native descent.
It gives no finite-step decrease, global minimum, joint Adam/W/S decrease, native
Hessian approximation or statistical/biological guarantee.

A useful CONDITIONAL regime is an invariant tangent chart with native quadratic
curvature proportional to Abar tensor Bbar and positive factor eigenvalues.
Along product eigenmodes the preconditioned rates are proportional to
(1+tau)^2 [lambda_A/(lambda_A+tau)] [lambda_B/(lambda_B+tau)]. On a complete
Cartesian collection of these modes, their condition ratio contracts relative
to lambda_A lambda_B. When native curvature is unrelated, or the tangent is not
invariant, this argument does not apply. This is an analytic capability example,
not a performance observation. Marginalization can erase the geometry that made
the full response metric useful; step size alone can also explain apparent gains.

## 5. Units, basis changes and representation limits

A global positive response-unit rescaling phi->a phi multiplies A,B,T by a^2.
Both normalized factors and the update are unchanged when the complete normalized
forward/nu/native covector also remains the same. The algebra is exact; binary64
bitwise invariance, branch preservation and overflow avoidance do not follow.
A negative a changes normalized response sign unless the WHOLE lawful model is
reparameterized. Context changes edge versus self strength and are not uniform
unit changes. Rebuild factors at every old S/context state; W alone is absent.

For orthogonal R in feature space and V in molecular-coordinate space, consistent
product-basis transformation sends G0 to (R tensor V)G0(R tensor V)^T, transforms
the marginals covariantly, preserves trace/isotropic shifts/sphere, and transforms
the KKT rule covariantly. This is a coordinate-level result conditional on the
entire forward family, W/F/U and gradients being transformed consistently. The
atlas [I;S] and its ball may not represent an arbitrary rotated family. General
orthogonal rotations mixing feature and molecular modes need not preserve the
tensor factorization; general nonorthogonal transformations fail already at the
sphere and shifts. Arbitrary channel mixing also requires the response/precision/
nuisance system to transform consistently. No broad natural-gradient invariance
is borrowed from K-FAC. Adding unused dimensions changes L/D and normalized units.

## 6. Factor assembly and exact work meaning

The minimal first implementation uses deterministic CPU64 compensated upper-
triangle rank-one accumulation. It has no BLAS-dependent summation claim and
does not require the independent full-Gram GEMM proposal. In canonical case order,
build original unique adjacency in sender/receiver/original-index order. For each
sender j evaluate its existing local frame once, h_j=||F_j||_F^2, H_j=F_j F_j^T
once, and a case context once. Accumulate a scalar w_j=sum_outgoing_including_self
a_s||phi_r||^2. For every such block add a_s h_j phi_r phi_r^T to A, and its
independent scalar a_s h_j||phi_r||^2 to T. Once per sender add w_j H_j to B.
Symmetrically mirror the accumulated triangle. This exactly computes (4) over
real arithmetic without constructing G0 or any t-by-t block.

Pseudocode (specification only):

    preflight_shapes_and_all_live_reservations()
    bind old U,S,context,g,preparation,full_B_rosters,source_leases
    verify original field domains and old complete-B nu
    A,Ac,B,Bc,T,Tc := zero bounded CPU64 compensated accumulators
    for case in canonical_B:
      a := 1/(P*patient_N[patient(case)]*K); context := old_case_context
      reject duplicate/self/out-of-range graph edges
      for sender in original_support_order:
        F := existing_local_frames(single_sender, oldS)
        h := scaled_squared_norm(F); H := checked_symmetric_products(F,F^T)
        w := 0
        for self_then_original_outgoing_block:
          phi := existing source-order feature recipe
          x := scaled_squared_norm(phi)
          compensate(A, a*h*outer(phi,phi)); compensate(T,a*h*x)
          compensate(w,a*x)
        compensate(B,w*H)
    check independent trace(A),trace(B),T and original input identities
    P,Q := normalized marginal shifts with canonical tau=1
    C_P,C_Q := single checked Cholesky of P,Q
    h,b := two-sided solves for full g and u; check all residuals
    d,trial := checked global metric KKT plus scaled sphere retraction
    return cached detached trial and UNCOMMITTED proof

No trace substitution K, per-channel retraction, held calibration, RNA metric,
moment-history accumulation or stale cached factors is allowed. The source's
local-frame eigendecomposition is the inherited positive principal-root operation;
there is no new metric eigenvalue cut or jitter. A future bounded GEMM marginal
implementation would need its own rounding/operation receipt; it is not silently
interchangeable with this arithmetic recipe.

Let n=sum_s n_s, e=sum_s e_s, R=n+e. Besides existing frame/context work, accumulation
costs O(n D^2 K + R L^2 + n D^2 + R L), versus O(R L^2 D^2) full Kronecker scalar
updates. The two factorizations cost O(L^3+D^3); both RHS families and their residuals
cost O(m(L^2 D+L D^2)). The full metric uses O((LD)^3) factorization and O(mL^2D^2)
solves. Geometry storage changes from t^2 to L^2+D^2; the ratio is
1/D^2+1/L^2 for single raw matrices. Work on p parameters, native gradient/solver,
chart construction, source I/O and verification remains. With D=1 or a dominant
single mode there may be little saving; this is not a measured speedup.

Prospective explicit-buffer reservation, in binary64 scalars, is

    12(L^2+D^2) + 16p + 6DK + 8L + 8D + 4K^2,             (14)

plus 2p int64 permutation entries and separately bounded graph/metadata. The
twelve factor-sized slots cover accumulator/compensation, normalized factor,
Cholesky, factor-product, residual and independently hashed/copy/scratch buffers;
16p covers U/g, solutions, two-sided intermediate/residual, tangent/trial and
copies. An implementation must document slot lifetimes and reject if more are
simultaneously required. No t^2/p^2 slot is admitted even as verification scratch.
Per-array largest payload is max of 8L^2,8D^2,8p,8DK,8K^2 and all inherited arrays.

Before optimizer creation, snapshot, hash copy, guard or native backward: checked
integer shape products; original array/support/edge caps; known live model,
baseline, prepared H, bank/prefix, gradients plus upcoming gradients, Adam moments,
rollback copies, cached W/S/U proposals, native graph/solver and chart-root payloads;
metadata/serialization/hash copies; and a required positive caller declaration
for opaque native/autograd/eigh/allocator/library workspaces. Their sum plus (14)
must fit the prospective resident cap. An external reservation is NOT an RSS
certificate; sampled RSS and future resource qualification remain separate.
An unavailable workspace bound or failed cap produces INCOMPLETE_TENSOR_BUDGET,
not a diagonal/full-G/SGD fallback. Recheck admission each native transaction.

A conservative new explicit-arithmetic budget recipe may use

    O_bound=64R(L^2+L)+64n(D^2K+D^2)+32(L^3+D^3)
          +256m(L^2D+LD^2)+4096(p+n*C^2+e*C^2+DK+K^2+cases). (15)

This is a prospective ceiling for the specified scalar loops and checks, subject
to source review of their actual counts; inherited frame/nu/image/native/hash
work is counted separately, not declared FLOP-certified by (15). Check deadline
and used new-operation count inside bounded tiles, factor rows and solve batches.
Reject before each allocation/operation if the admitted cap would be crossed.
Keep separate counts for entries/returns, charts/context, R blocks, A triangular
updates, n B triangular updates, two factor attempts/returns, scalar triangular
RHS/solves, residual products, source logical/physical/hash bytes, native forward/
backward/nu VJP, transactions/rollback, C seals and persistence. All failed work
counts. Setup, warm, atlas, teacher refresh, U-init, joint, C and deployment costs
belong in a whole-method report, not only the tensor kernel.

## 7. CPU64 admission, rounding and failure semantics

Prospective TensorMetricConfig owns canonical tau=1, metric_rtol=1e-10,
tangent_rtol=1e-10, stationary_atol=1e-12, stationary_rtol=1e-10, resource limits
and arithmetic recipe; it owns NO eta. Retain exact FitConfig eta and all existing
model tolerances/nu floor. Only named finite numeric values and strict scalar
types are accepted; booleans are not numeric configuration. No setting changes
after observing a failed candidate or step.

1. Admit original CPU64 finite frame/inventory/graph/chart/U domains, complete B
   identity and patient_N, detached H data, existing nu>=1e-8. Metric tensors are
   no-grad old-state values. T>0 is guaranteed ideally by complete self blocks
   (T>=1/C with ideal simplex/orthonormal frames), but actual checks are mandatory.
2. Fix compensated reduction/product order. Use max-scaled norms; evaluate sums
   of squares without an overflowing naive norm. If a required square/product,
   reciprocal, weight or trace cannot be finitely represented, reject. Nonzero
   multiplicands rounding to zero are unresolved underflow, not a sparse zero.
   Zero phi blocks are legitimate; no source block is deleted due to rounding.
   Validate finite A/B/T, exact symmetry by mirrored triangle, positive stored
   diagonals where required by later factorization, and independent trace agreement
   |tr(A)-T|,|tr(B)-T|<=metric_rtol*max(T,|tr(A)|,|tr(B)|).
   Use the same separately accumulated positive T in BOTH factors; do not repair
   mismatch by independently renormalizing them. Record discrepancy and factor
   trace deviations. Divide A/T before multiplying L (and B/T before D) to avoid
   unnecessary multiplication overflow, with all finite checks.
3. Cholesky each proposed factor once, require finite positive diagonals, and
   independently verify ||C_P C_P^T-P||_F<=rtol*max(1,||P||_F), likewise Q.
   The stored positive-diagonal factors define the ACTUAL arithmetic SPD metric
   P*=C_P C_P^T, Q*=C_Q C_Q^T, M*=P* tensor Q*. Residuals measure approximation
   to proposed P/Q, not an exact spectral certificate for rounded raw moments.
   No nearest-PSD projection, eigenvalue clipping, diagonal jitter or refactor retry.
4. Apply (11) to both full U and g. Check each intermediate P*Z=V and final
   Q*Y^T=Z^T residual, plus the two-sided complete P*Y Q*=V residual, using bounded
   L-by-D scratch. Bound with rtol*(||V||_F+||P*||_F||Y||_F||Q*||_F); scale
   norm products/sums to avoid overflow and reject unresolved bound overflow.
   Intermediate bounds use their actual RHS and one factor. Exact zero RHS
   returns exact zero, with zero residual. Do not materialize M* for a check.
5. Compute stationarity using g_T=g-u*(u^Tg)/(u^Tu). If ||g_T|| is below the
   prospective absolute+relative threshold, d=0 and trial=u, with a small-U-block
   label only; complete factor/solve work and all other updates still occur.
   Otherwise require finite u^Tb>0 and beta_KKT; form d and remove its final radial
   residual once: d<-d-u*(u^Td)/(u^Tu). Require cleanup norm<=tangent_rtol*
   max(1,||d_before||) and final |u^Td|<=tangent_rtol||u||||d||. A nonstationary
   zero/nonfinite direction rejects, never relabels the full learner stationary.
6. For nonzero d, compute an outward interval containing the exact real dot of
   stored binary64 g,d: nextafter both sides of every rounded product and every
   addition; overflow or an upper endpoint >=0 rejects. Subnormal rounding must
   be enclosed. This certifies sign against the supplied stored covector only.
   Compute energy=sum_c ||C_P^T D_c C_Q||_F^2; record |g^Td+energy| as rounding
   diagnostic, with no claim that floating cleanup leaves exact KKT identity.
   Do not negate a failing direction or silently change tau/eta.
7. Form finite u+eta*d; reject overflowing components. Normalize by its maximum
   absolute component and then scaled length, never requiring the unscaled norm
   to be representable. Check original sphere tolerance and inverse permutation.
   Original source/current-state hashes must still match before returning.

Failures are named INCOMPLETE_TENSOR_BUDGET, INCOMPLETE_TENSOR_TRACE,
INCOMPLETE_TENSOR_FACTOR, INCOMPLETE_TENSOR_SOLVE, INCOMPLETE_TENSOR_DIRECTION,
or preserved original domain/source/lease/solver/deadline errors. Retain phase,
partial work and original exception; failure never authorizes a retry. Near the
actual nu floor or a branch change, a finite admitted tensor step may fail the
new original-unit/native verification and cause full rollback. That is an
incomplete finite learner, not proof that the scientific family cannot work.

## 8. Complete finite learning and transaction integration

Prospective NEW package `native_response_tensor_metric_v001` would compose frozen
FieldResidualPredictor and original functions, with five owned files: __init__,
contracts, metric, learning, persistence. No source is created by this record.
Suggested interfaces: TensorMetricConfig; preflight_tensor_resources;
build_tensor_proposal; validate_tensor_proof; joint_tensor_metric;
fit_native_tensor_metric; TensorMetricFitResult; preflight_h_only/save_h_only/
load_h_only. Old metric validators hardcode t^2 shapes and one factor and must
not be reused by relabeling this two-factor proof.

The COMPLETE schedule remains: exact B/C roles and at least two conservative B
patient groups -> B-only original panel/count/preparation and full H rosters ->
private direct warm -> rank-D residual axis and local-atlas learning -> final
K-teacher refresh with fixed s_Z/c_R -> ordinary U-only initializer -> tensor
native joint updates -> full B finalize -> C scalar -> H-only export. The frozen
quadratic initializer is not automatically adopted. Teachers are discarded before
native joint learning and never supplied at inference. No final B+C refit.

For every native step, preflight BEFORE optimizer/snapshot/backward. The existing
transaction snapshots all parameters, gradients, optimizer state, flags/modes and
RNG; opens source/assay leases; validates the bank; and clears gradients. Inside
its backward closure, call actual native_backward, require all finite and complete
solver/backward receipts, then build both factors/KKT U proposal at THAT immutable
old S/context. Compute W tangent positive-diagonal QR proposal and every S chart
ball proposal from the same old gradients and their original rates. Cache detached
owned W/S/U and the UNCOMMITTED tensor proof before returning from backward.

The inherited transaction calls Euclidean AdamW.step BEFORE proposal(). Therefore
proposal() ONLY copies cached W/S/U; it must not rebuild factors, evaluate context,
or recompute manifold proposals. U/W/S receive no Adam moments. Provisional
verification recomputes the true COMPLETE-B nu under NEW U/S/context and complete
finite native risk under ALL new parameters, and checks original domains/count
units/prepared state/source identities/lease exits/bank checkpoint/deadline.
Accept finite complete risk, not necessarily smaller risk. Commit all parameter
and optimizer state atomically; append proof only AFTER the whole transaction
returns committed. On any failure restore the entire snapshot, clear all cached
proposals/proof, retain failure and attempted work, and terminate incomplete.
No partial U commit, extra native pass retry, step search or fallback is allowed.

After scheduled updates, finalize full B risk and true nu binding including S/U/
context; seal ALL direct/candidate C predictions before C target arithmetic; fit
only original alpha in [0,1] using original masked patient weighting and finite
C-risk rule. Alpha's finite C property gives no unseen-patient guarantee. Export
only after source/end-lease/count/unit/report checks; final persistence is part
of the total deadline. Source proof preparation is not a commit receipt.

## 9. New proof, full report and mandatory outer provenance

Use NEW closed schema `virtualst.tensor_metric.proof.v001` with exact keys for:
config/tau and sole FitConfig eta; dimensions/layout/permutation; old preparation,
sorted B cases, patient_N and exact support/graph/inventory identities; U/S/context/
native covector digests; A/B/T and independent traces; normalized P/Q and Cholesky
digests; positive factor diagonals/residuals; both intermediate and complete
two-sided solve checks; global KKT/tangent/outward sign/energy/retraction diagnostics;
resource reservation and all finite work counts; explicit qualifications. Digests
authenticate recorded bytes under the owned pipeline, not truth of an arbitrary
user-created mathematical assertion. Pure validator checks configuration, shapes,
denominators, arithmetic relationships and bounds BEFORE costly permutation hashes.

Use `virtualst.tensor_metric.full_fit.v001`, actual mode
`native_tensor_metric_field_inverse`, and `native_tensor_metric_joint` stage rows.
Every configured warm/U-init/joint commit and every atlas/refresh receipt must be
present; exactly one sequential proof per committed tensor-joint step. Compare
proof case/patient/support/prepared identities to actual initialization and final
preparation ancestry. Require exact original scale binding, final-B verification,
teacher exclusion, C sealing/calibration, no final refit, source closure, finite
counts and failures. No old full-fit metric report is fabricated.

Export a NEW owned directory outer envelope
`virtualst.native_response_tensor_metric.h_only.v001.directory`, binding complete
new config, full report, proof list, source closure, exact forward/ capsule identity,
metadata hash/bytes, numeric bytes and a documented compatibility projection.
Only after validating the new full report may an explicit projection produce the
old compact forward-family completion counts for the unchanged field capsule;
retain the true tensor stage labels in the outer report. Existing MetricFitResult
and metric loader are not automatically compatible with this new method.

New-method entry and study checker MUST require this outer envelope. A stripped
inner forward capsule may still load through the OLD field API; it certifies the
forward family, not the tensor training method. The new provenance rule cannot
retrofit authentication into that old loader. Hash closure is local reproducibility
binding, not an external cryptographic attestation of historical execution.

Require strict no-follow regular members, no junction/symlink/reparse escape,
bounded inventory, complete two-layer aggregate metadata/numeric quotas, exact
source closure and device/limits BEFORE factory. Recheck both layers after factory
and before parameter restore, and after restore before return; close the engine
on failure. Write exclusive partial outputs and atomic final metadata; failed or
partial outer inventories remain unloadable. Preserve the existing host symlink
SKIP as unverified evidence, not a new passed contract.

Deployment uses saved W/S/U/context, image/direct/response/precision, preparation/
gene/geometry state, c_B/s_Z/c_R, final B nu, finite solver recipe and C alpha.
Only H plus lawful geometry and frozen fit state are supplied. A requested output
subset still uses complete-case H inverse. No new-case factor fit, B revisit, RNA,
teacher, metric factor, optimizer or target depth is needed. A later resumable
trainer must save all optimizer/RNG/config state and rebuild factors at the exact
resumed S/context; current H-only deployment is not evidence of trainer resume.

## 10. Remaining risks, learning from originals and next finite obligations

This rule may lose from feature/frame dependence, B morphology shift, poor raw-
response/native-curvature alignment, weak-factor amplification, global-sphere
interaction with structural or B-only null components, added geometry overhead,
large Euclidean-update cost, native branch changes or inadequate image/teacher
information. Factor regularization mixes marginal energies; it does not preserve
all full-G null directions or cure prediction bias. No gauge projection is used.
All accepted source and failed actual outcomes remain informative comparisons.

Established source credit (selected original reads, not full-paper reproduction):

- Gupta, Koren and Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization*,
  ICML 2018, PMLR 80:1842-1850. Original Section 1.1/Algorithm 1 and Section 4/
  Algorithm 2 maintain accumulated gradient mode Grams and use inverse 1/(2k)
  powers (matrix exponent 1/4). Tensor-structured storage/preconditioning is
  established. Here factors are current H-response partial traces and use full
  inverses inside a native sphere KKT rule; Shampoo's online-convex regret and
  measured runtime results are not transferred. [Official paper](https://proceedings.mlr.press/v80/gupta18a/gupta18a.pdf).
- Martens and Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate
  Curvature*, ICML 2015, PMLR 37:2408-2417. Original Sections 1.2/2 Equation 1 and
  3.2 use a Fisher score-block expectation approximation and two-sided inverse
  products; Section 6 discusses factored damping and additional scaling. That
  expectation approximation is explicitly inexact in general. Our metric is
  response energy, not Fisher, and fixed tau=1 does not inherit K-FAC's adaptive
  damping/scaling effectiveness or invariance theorem. [Official paper](https://proceedings.mlr.press/v37/martens15.pdf).

The current task-specific construction combines complete-patient current sender
geometry, its precise marginal approximation, complete finite native-count
covector and global sphere transaction with unchanged local-frame count inference.
No blanket novelty/priority, biological causality or publication-level claim is
made. ROOT's primary-reading seed is pinned separately; the derivations and
counterexample above are this packet's analytical construction.

Future necessary constructed obligations, ONLY after a new source scope matures:
independent dense tiny G partial traces and a deliberately dependent chart law;
exact-separable unregularized identity AND deliberate regularized inequivalence;
layout/trace/positive-unit/product-orthogonal covariance; independent two-sided
KKT/radial-covector/finite sign checks; rounding underflow/overflow/rejection;
old-state ALL-manifold-before-Adam and late-lease rollback with zero committed proof;
complete public invented warm/atlas/refresh/U-init/tensor-joint/C/export/fresh-process
new-H/subset path; strict outer provenance/tamper/source/quota/old-inner limitation.
Existing v001 tests are references, not evidence that these obligations passed.

After sustained mechanism/resource maturation, one prospective grouped comparison
may compare ordinary sphere U learning, frozen full-G metric (and any separately
declared mean-scale control), and this tensor rule with matched lawful information,
native objectives, initial states, complete counts and total cost. Tau remains
the declared canonical value within the candidate. Do not run real data after
each source version or reopen the closed actualv002. Scientific efficacy and final
mainline selection remain pending.

## 11. Read depth and terminal receipt

FULL read: current USER_RESEARCH_PROMPT and PLAN in bounded segments; AGENTS,
STATE, principles, innovation and live model policy; scientific-brainstorming and
construction-learning; native_metric_learning MD/JSON, native_metric_root_intake,
metric_source_intake; current metric.py, learning.py, persistence.py and contracts.py;
ROOT native_tensor_primary_reading_hub024. Selected TEXT only: inherited native
learning native_backward/_risk/_optimizer/_transaction and adjoining stages;
field model frame/operator/scale/native readout and atlas principal-frame operation.
The companion JSON records exact read-source raw-byte pins and qualifications.
Historical memory served model-routing lookup only; live policies were checked.

Actions: two new documentation files, read-only text/Git-status/primary-paper
access, document JSON parsing and raw-byte hashes. No scientific numerical
execution, imports, AST, compile, tests, fits, original RNA/pixels/weights,
process/GPU/server/credential access, install/download, source/card/fixture/Git/
canonical edit, new agent/app chat or external message. Registered parent status
messages only. One primary web request failed transiently before a successful
read. Requested critical routing is gpt-6-astra/ultra, with no fallback or hidden
runtime attestation. All previous roles remain STOP.

Final two-document state: **ALLSTOP**.
