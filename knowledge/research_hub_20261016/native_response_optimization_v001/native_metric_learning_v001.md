# Native-risk operator learning in a shared response geometry

Record `NTRI-NATIVE-METRIC-20261021-001`; D307; 2026-10-21.
Status: COMPLETE INTERNAL LEARNING-ALGORITHM CONSTRUCTION; UNIMPLEMENTED,
UNEXECUTED, UNMEASURED, UNRELEASED. Owner
`/root/field_operator_learning_math_v023`; sole hub V023
`01a15dd6-7a22-79b1-a298-f0797a3259f7`; sole repository
`C:/Users/fsy/Desktop/VirtualST_Methods`. Only this MD and its companion JSON
are owned. The normalized-initializer packet and accepted field source remain
frozen. This construction selects no final scientific mainline or actual card.

## 1. Positive operation and the actual evidence that motivates its scope

This construction changes the **native-count-risk learning rule** of the
local-field inverse. At each joint update, form a small shared Gram of the
current sender-frame response features, normalize its average scale, and use
its positive metric to compute a constrained U descent direction. The same
native risk and actual finite inverse supply every gradient. W/S and the
response/image/precision parameters continue their complete joint learning.
The useful capability is to balance native-task updates in coefficient
directions that induce very different amounts of response change, while
solving only t-dimensional systems shared across m channels instead of a
p-by-p parameter system, where p=m t. Accuracy and total-cost gains remain
proposed; conditioning of the response representation is the concrete change.

The current result authority is D305's saved result manifest. The single
actualv002 comparison ended at 7200.015 s, supervisor 7202.156 s, during the
fourth ECO arm's warm stage: four fit entries, three returned/exported arms,
57 optimizer attempts, 56 commits and one rollback. Held-truth callbacks and
prediction/truth seals were absent; no held efficacy score exists. Preserve
the closed invocation without retry, cap extension or source substitution.

Saved update intervals were 2250.311 s for full-F direct18, 1760.469 s for
same-B direct18, 556.109 s for inverse warm6, 259.734 s for inverse U-init6,
and 730.608 s for inverse native-joint6. These are recorded update event
intervals, not complete phase costs or hardware/disk attribution. U-init alone
was 3.6074% of the 7200 s budget. The previous sphere initializer cannot be
presented as a demonstrated whole-comparison throughput repair. This packet
instead changes task-native learning; it also adds geometry work per update.
Fewer required expensive native passes is a hypothesis, not a measured saving.

D306 accepted 53 distinct constructed field contracts by reusing 51 passes
from the initial run and two focused passes after test-harness repairs; the
nine production files were unchanged. Three public invented field fits
returned. This is computational evidence for the frozen field operation,
not real-field efficacy and not evidence for the new metric algorithm below.

## 2. Fixed estimator, native objective and complete gradient

Use the accepted local-field forward map. For full case s, support i,

    S_si=sum_a c_sia S_a,
    F_si=[I_K; S_si] (I_K+S_si' S_si)^-1/2,
    Araw_sij=Braw_sij(U,context) F_sj,
    A_s=Araw_s/nu_B,
    z_s=F_finite(A_s,Q_s,r_s,rho),
    f_si=ReLU(d0_si+c_R W F_si z_si).                   (1)

W is a G-by-D orthonormal dictionary; each S_a lies in its Frobenius ball;
U is the single concatenated coefficient unit sphere. The inverse has n_s K
unknowns. The raw coefficients have D columns. The local **sender** frame F_sj
appears in each response block and the matching local frame appears in the
native decoder. The private d0, B-fitted inventory/geometry/count scales and
teacher-free deployed forward remain exactly the stated estimator family.

Let N_p be the sum of full original supports across every declared B case of
patient p, D_p the count of observed native entries for that patient, and P the
number of B patients. The joint objective is

    R_B=sum_(s,i,g observed) (f_sig-Y_sig)^2/(P D_p c_B^2).

Missing entries are excluded before arithmetic; observed zero counts remain
observations. All independent inference remains at patient/source-group level.
The optimizer's response-energy metric uses N_p and K, whereas native risk
uses D_p and c_B; these denominators must not be interchanged.

The actual unit is still

    Q0_s=I-N_s(I+N_s' N_s)^-1 N_s',
    a_s=1/(P N_p K),
    nu_B^2=sum_s a_s tr(Araw_s' Q0_s Araw_s), nu_B>=10^-8. (2)

N_s is the complete-case nuisance design, q=m+3 columns. Learned precision
Q_s and ridge rho retain their original positive parameterizations. There is
no substitution of a raw or diagonal unit for (2).

Compute every old-state native gradient through the **actual finite F path**,
including every complete B case, decoder W/S, response S/U/context, image
reader/tail/background and precision. If G_As is the actual leaf adjoint,

    Cscale=sum_s <G_As,Araw_s>,
    Graw_s=G_As/nu_B-a_s Q0_s Araw_s*Cscale/nu_B^3.       (3)

The original serial reversal followed by the all-B nu VJP implements this
chain. S contributes through F in both (1) and (2). Changing the optimizer
metric creates no permission to detach those native dependencies. With exact
homogeneity, U'g_U=0 follows from (3), even for an arbitrary supplied A leaf
adjoint. That radial identity by itself does **not** prove that a custom
adjoint is the ordinary derivative of the actual finite objective.

In particular, the accepted solver has an explicitly qualified zero-RHS
first-order convention, detached stopping decisions, and a finite iterative
trace. At zero-RHS special branches, iteration-stop boundaries or ReLU kinks,
the native backward convention need not be a Frechet derivative of a locally
unchanged numerical branch. The new algorithm uses that declared convention
without replacing it by an exact-root implicit gradient. First-order native
descent claims below apply only on a smooth stable finite-solver trace and
active set where g_U is the true derivative. Other cases retain the specified
update and fresh finite verification, without an unconditional descent claim.

## 3. Shared small response Gram and the nuisance comparison

Write Lfeatures=C+3C^2, t=D Lfeatures and p=m t. Permute the source Uself
layout (morphotype,channel,d), followed by Uedge
(receiver type,sender type,kernel,channel,d), into a channel-major matrix
Z_U of shape m-by-t. Feature order is C self types, then (a,b,kernel=0,1,2);
the exact forward and reverse permutations are fixed by recipe.

At the immutable old S/context, let phi_sij be the fixed feature vector:
self entries c_sia for i=j; edge entries
`s_context*c_sia*c_sjb*k_sijt` for j->i. Other entries are zero. Define

    L_sij=phi_sij tensor F_sj  [t by K],
    Araw_sij=Z_U L_sij,
    G0=sum_s a_s sum_(i,j existing) L_sij L_sij' [t by t]. (4)

Only unique self blocks and unique self-free directed edge blocks are admitted.
Their squared Frobenius norms add without cross-block terms. Duplicate graph
entries must be rejected or combined before squaring; the current source
requires uniqueness. In channel-major parameter order, the raw-response
quadratic metric is

    E0=I_m tensor G0,
    d'E0 d=sum_s a_s ||Araw_s(d)||_F^2.                  (5)

This is exact for the specified linear response map at fixed S/context. W
does not enter G0. No teacher, r, RNA target, learned precision, image-backbone
forward or gradient replay is needed to form it. Prepared H identities and
their source leases/checkpoints still carry real verification cost.

Let E be the true Q0 trace metric from (2): nu_B^2=U' E U. For any d,

    d'E d <= d'E0 d <= kappa_N d'E d,
    kappa_N=1+max_s ||N_s||_2^2
             <=1+max_s ||N_s||_F^2.                  (6)

To prove (6), use Q0_s=(I+N_s N_s')^-1, whose eigenvalues lie in
[1/(1+||N_s||_2^2),1], then sum positive a_s-weighted trace inequalities.
When nuisance columns are exactly zero or unit, kappa_N<=q+1=m+4. With the
source's finite column-norm tolerance, use the actual Frobenius upper bound,
including accumulation error, or the qualified ideal bound
`1+q*(1+2e-10)`. A tolerance check does not make the ideal m+4 bound exact.
The inequality concerns raw response energy, not native-risk Hessians or
statistical information. No nuisance matrix is assembled in the new metric.

The complete self roster also prevents a zero geometry trace in the ideal
model. Its contribution is

    sum_s a_s sum_i ||c_si tensor F_si||_F^2
      = (1/P) sum_p sum_(s,i in p) ||c_si||^2/N_p >=1/C, (7)

because F_si'F_si=I_K and c_si is a simplex vector. Thus tr(G0)>=1/C even if
a particular U is in an operator nullspace. Finite code must check its actual
positive trace and frame/inventory domains; (7) does not rescue an invalid
current nu_B. An admitted model still must satisfy (2).

## 4. Positive regularized metric with explicit units

Choose a dimensionless tau>0 prospectively in the NEW optimizer configuration.
At each old state define

    s0=tr(G0)/t,
    delta=tau*s0,
    G_delta=G0+delta I,
    Gbar=G_delta/s0=G0/s0+tau I,
    M_U=I_m tensor Gbar.                                (8)

This regularizes only the optimizer metric. The actual A, nu_B, finite solver,
rho and native loss are unchanged. No primal U penalty, pseudo-teacher term,
normalizer floor, gradient ridge or extra training label is introduced.

For exact G0 PSD and s0>0, Gbar is SPD with eigenvalues in [tau,t+tau], so
`cond_2(Gbar)<=1+t/tau`. Its mean eigenvalue is 1+tau. This bound is a useful
numerical admission estimate, not a claim that native-risk conditioning is
bounded by the same number. The coefficient-space metric has no p-by-p
allocation: factor Gbar once and solve independently for channel rows.

The nuisance comparison also survives this SAME metric regularization. Define
the conceptual full metric M_ref=(E+delta I_p)/s0 without constructing it.
Because kappa_N>=1, (6) implies

    M_ref <= M_U <= kappa_N M_ref.                     (8a)

Thus the small shared metric is within that factor of the equally regularized
full nuisance-profiled raw-response metric; the bound also holds when both
quadratic forms are restricted to the sphere tangent space. This is a concrete
way to obtain much of that response geometry without its p-square nuisance
Gram. It remains a response-metric approximation, not a bound on native Hessian
conditioning or generalization.

The trace scaling is consequential. If every response feature is multiplied
by the same nonzero scalar a, G0 and delta multiply by a^2, while Gbar remains
unchanged. If the forward normalization also scales by |a| and a is positive,
the normalized forward/native gradient are unchanged, hence this U update is
unchanged. For negative a the normalized response changes sign unless another
lawful model reparameterization also changes r or coefficients; there is no
blanket sign-invariance claim. Using G_delta^-1 without s0 would instead
change the learning step by a^-2 for a purely positive response-unit change.

Trace normalization makes tau dimensionless and holds response units out of
the nominal native learning rate. It does not create arbitrary parameterization
invariance. Orthogonal feature-basis changes transform the unregularized Gram,
isotropic metric term, Euclidean sphere and update covariantly when the entire
same model family is transformed consistently. A general nonorthogonal basis
change does not preserve the sphere, trace-normalized isotropic term or update.
Channel mixing also must transform r/precision/nuisance consistently; arbitrary
channel rescaling alone is not a symmetry. Context changes edges relative to
self blocks rather than multiplying all features uniformly, so rebuilding G0
responds to a real changed operator geometry.

Local D/K/C, the feature ordering and unused features remain fixed in a fit.
Adding dummy directions changes t and therefore s0/delta; one cannot claim
unchanged training after such a parameterization edit. D increases dictionary,
chart and response capacity as already recorded for the field. This optimizer
adds t^2 storage, not new predictive capacity.

## 5. Correct metric sphere direction for every supplied native covector

At the old coefficient U=u with u'u=1, tangent vectors satisfy u'd=0. Use the
Riemannian metric `<d,e>_M=d'M_U e` restricted to this sphere. For the actual
native covector g, the negative metric-gradient direction is the unique solution
of the strictly convex tangent quadratic

    minimize_d g'd+(1/2)d'M_U d subject to u'd=0.         (9)

Set b=M_U^-1 u, h=M_U^-1 g, beta=(u'h)/(u'b), then

    d=-h+beta b.                                        (10)

The denominator is strictly positive. Equation (10) follows by solving
M_U d+g+lambda u=0 and enforcing u'd=0. It needs only two sets of m row solves
with the same t-dimensional factor. In channel-major matrices, solve
H_g Gbar=g_Z and H_u Gbar=Z_U, use Frobenius products for beta, and map d back
through the inverse source permutation. No p-square operator is formed.

Unlike `-(I-uu')M_U^-1 g`, (10) is the actual M-metric tangent projection for
a general covector, including a finite radial component. The direct identities
are

    u'd=0,
    g'd=-g'M_U^-1g+(u'M_U^-1g)^2/(u'M_U^-1u)
        =-d'M_U d <=0.                                (11)

Strict inequality holds unless g is parallel to u, equivalently the constrained
covector is zero. Adding any radial multiple c u to g leaves (10) unchanged.
These facts do not require the homogeneous identity u'g=0. The simpler
Euclidean-after-preconditioning projection has a descent derivation when g
is exactly tangent, but it is a different metric rule and can lose that
guarantee when a radial component is present. Equation (10) is the single
chosen rule in this packet.

For a symbolic counterexample, take u=e_1, g=(a,b), and an SPD inverse metric
with off-diagonal entry c and lower diagonal entry d0. Euclidean projection
after preconditioning gives directional product `-b*(c*a+d0*b)`, which can
be positive for a suitable radial a. Formula (10) instead cancels that radial
covector and satisfies (11). No numerical array or test was generated here.

With the prospectively fixed positive operator learning rate eta_U, form

    U_trial=(u+eta_U d)/||u+eta_U d||.                   (12)

For an exact tangent d, the denominator squared is 1+eta_U^2||d||^2, so this
retraction is defined. Its derivative at eta_U=0 is d. On a stable smooth
native branch where g is the true native derivative, (11) gives a strictly
negative directional derivative unless the U block is stationary. It does
not give a global optimum, a finite-step decrease or a decrease of the combined
W/S/Euclidean proposal. No line search is part of this finite version. A large
step may worsen risk or fail nu admission; fresh verification and rollback
rules are explicit below, without hidden step/metric/seed retries.

There is no differentiation through G0/s0/delta/Gbar or the linear solves when
forming this first-order optimizer update. They are chosen at the old state
and detached as optimizer coefficients. Computing a Riemannian gradient at a
point needs the metric at that point, not its derivative. This is not a
meta-learning objective or a Hessian-vector algorithm. The original native
gradient through U/S/context/nu is still computed in full.

## 6. What geometry this approximates, and what it does not

Equation (6) says G0 captures the nuisance-profiled **raw operator** geometry
within a qualified finite factor while sharing work across channels. It does
not identify the Fisher information, the generative tissue law or the Hessian
of native risk. The terminal native gradient decides which changes reduce the
task loss; the geometry only rescales and correlates its coefficient direction.

Even the exact differential of the normalized operator has an extra rank-one
term. With other parameters fixed and E defined above, its Q0-weighted pullback
is

    E_normalized=E/nu_B^2-(E u)(E u)'/nu_B^4.           (13)

This follows from `d(Araw/nu)[v]=Araw(v)/nu-
Araw(u)*(u'E v)/nu^3`. Metric (8) is a trace-scaled raw-response surrogate;
it does not silently equal (13), and neither is automatically a good native
loss Hessian. The native inverse, ridge, active count decoder, assay mask,
gene frame and image reader introduce further task curvature. Fixed-B metric
regularization addresses conditioning and singular directions, not these
statistical or modeling deficiencies.

A concrete conditional capability can be stated analytically. In a local
smooth sphere tangent chart, suppose two native quadratic curvatures are
proportional to the corresponding positive G0 eigenvalues lambda_1/lambda_2,
with no normal/tangent mixing. Euclidean U learning has their raw curvature
ratio. Metric learning has mode rates proportional to
`lambda_i/(lambda_i+delta)`, with a common s0 scalar. The ratio moves toward
one as delta decreases, provided those task/geometry alignment assumptions
hold. This explains how native progress per expensive gradient could improve.
It is an illustrative algebraic regime, not a fitted model, generated array,
measured learning curve or general convergence theorem.

The competing explanation is equally concrete: an apparent improvement may
come mostly from a changed effective step length or regularization, rather
than better directional geometry. Native curvature can also be unrelated or
opposed to G0, making preconditioning slower. Future grouped evidence must
separate native progress and full update cost; the construction itself is
the changed native update, not that comparison.

## 7. Finite numerical and domain contract

All quantities below are NEW prospective optimizer settings, fixed before a
future fit: tau>0, eta_U, the existing native step count, `metric_rtol=1e-10`,
`tangent_rtol=1e-10`, `stationary_atol=1e-12`,
`stationary_rtol=1e-10`, and parent-compatible array/aggregate/work/deadline caps.
Tolerances are optimizer arithmetic checks, not replacements for scientific
screen thresholds. This document does not select tau from outcomes or change
an existing actual configuration.

1. Validate original sphere, W/chart domains, fixed count units, exact B case
   and patient rosters, unique graph blocks and complete N_p. Evaluate the
   actual old nu prepass with its unchanged nu>=10^-8 guard. A valid G trace
   cannot rescue a zero/tiny operator unit.
2. Generate finite CPU64 phi and F at this old state. Accumulate a deterministic
   symmetric G0 in bounded tiles. Use pairwise or compensated accumulation with
   a declared fixed order; record maximum symmetry discrepancy before the
   declared `(G0+G0')/2` rounding operation and require it to be at most
   metric_rtol*max(1,||G0||_F). All intermediate products, trace,
   s0, delta and normalized entries must be finite and s0/delta strictly positive.
   Reject unresolved underflow/overflow or out-of-domain frame/inventory data.
   There is no eigenvalue clipping, rank selection or jitter retry.
3. Form the proposed Gbar from these stored values, factor once by Cholesky,
   and require finite strictly positive factor diagonals. Verify the factor
   residual `||C C'-Gbar||_F <= metric_rtol*max(1,||Gbar||_F)` using an independent
   bounded dot accumulation. The stored positive-diagonal C defines the actual
   SPD arithmetic metric C C'. The residual records its discrepancy from the
   proposed geometry; it does not certify an exact eigenvalue bound for rounded
   G0. A failed factor/residual check is INCOMPLETE_METRIC_FACTOR.
4. Perform two triangular solves for each of the m g rows and each of the m U
   rows. Check both full solve residuals against
   `metric_rtol*(||rhs||_F+||C C'||_F*||solution||_F)`; for an exactly zero RHS
   return/check the exact zero solution. Use scaled norms to avoid overflow.
   There is no repeated factorization, iterative solve rescue or enlarged tau.
5. If `||g-u*(u'g)/(u'u)||<=stationary_atol+stationary_rtol*||g||`, record
   U_BLOCK_SMALL_COVECTOR and set d=0; this does not declare the full learner
   stationary or skip other parameter updates. Otherwise require finite
   `u'b>0`, compute (10), and remove its final rounding-level radial residual
   once by `d<-d-u*(u'd)/(u'u)`. Record that correction and require its norm
   <=tangent_rtol*max(1,||d_before||). Reject a larger correction. If this
   nonstationary branch produces a zero/nonfinite direction, return
   INCOMPLETE_METRIC_DIRECTION; it cannot be relabeled a stationary U block.
6. Verify `abs(u'd)<=tangent_rtol*||u||*||d||` and a strictly negative bounded
   dot g'd for every nonzero admitted direction. Bound the scalar dot by a
   fixed outward-rounded accumulation of stored g and d; its upper endpoint
   must be <0. A nonnegative or unresolved sign returns
   INCOMPLETE_METRIC_DIRECTION, not a negated direction or an SGD fallback.
   This is a sign check against the supplied covector. It is a native
   directional-derivative check only under the smooth-branch qualification.
   Record -g'd, d'(C C')d and their numerical discrepancy; do not claim exact
   equality for floating arithmetic. Optional diagnostics cannot waive failures.
7. Form (12) with the source's scaled norm technique, check finite values and
   the original sphere tolerance. Proposed S/context changes require a fresh
   complete-B true nu and finite native-risk evaluation before commit. If the
   new unit falls below 10^-8 or any solver/domain/lease/deadline fails, roll
   back the ENTIRE joint update and return an incomplete fit. Do not clamp nu,
   retune eta_U/tau, retry the gradient or switch to a different metric.

The exact geometry is PSD by construction and the exact shifted metric is SPD;
the finite implementation still has these explicit rejection paths. No exact
native Hessian, eigenvalue cutoff theorem or numerical objective-gap certificate
is claimed for this optimizer. This is a different contract from the previous
quadratic teacher initializer's full-p certificate.

Tau controls a real tradeoff. As tau becomes very large, Gbar approaches tau I
and the direction approaches ordinary tangent descent with effective rate
eta_U/tau. As tau tends to zero, weak or structurally null modes can amplify
rounding/noisy native covectors; finite conditioning can force rejection.
Normalizing by s0 avoids absolute units but does not make every tau safe.
Near the actual nu floor, the native gradient can be highly sensitive and a
valid metric proposal can leave the admitted model domain; rollback is honest
incompleteness, not a claim that the method has no feasible descent direction.

## 8. Null directions and current model representation

The fixed-S field has the structural gauge proved in the frozen initializer
packet: in each self or fixed-recipient/kernel group,
`Delta P_b=-L S_b, Delta Q_b=L` across all sender types cancels for ideal
simplex/chart inputs. Additional B-only null directions may affect new H.
Thus G0 need not be invertible even when every original response source is
valid. Metric regularization handles those directions without assigning them
an invented biological identity or pretending they are numerical zero.

This version performs no gauge quotient, parameter deletion or gauge
projection. Existing U coordinates and sphere stay the model's coordinates.
The metric may interact with a current null component through the sphere
constraint. That is part of the declared optimization trajectory, not an
all-H-equivalence theorem for all B-null directions. A small numerical covector
in a null direction can be amplified by 1/tau, which is why the finite checks
and regularization are needed. When S changes, its structural gauge changes;
G0 is rebuilt at the next old state. There is no stale quotient reuse and no
claim that a metric based on frozen binary64 charts identifies an exact ideal
nullspace.

## 9. Bounded accumulation and resource accounting

The metric needs one H-only geometry traversal at each native update. For a
case, compute its old context scalar once. Traverse supports in sender order,
construct the current F_j in a bounded row block, and process its self block
and outgoing edges. Let H_j=F_j F_j' [D by D]. Then

    L_ij L_ij'=(phi_ij phi_ij') tensor H_j.              (14)

Generate this Kronecker contribution in feature/D tiles and add a_s times it
to G0; never allocate the t-by-t contribution separately from the accumulator.
This costs O(t^2) scalar contributions per block after H_j, rather than
repeating a K sum for every block. Self/edge feature sparsity may reduce the
executed work, but every executed contraction/traversal is counted. Computing
H_j costs O(D^2 K) per sender. Sorted adjacency may be reused only with its
exact original graph identity and recorded allocation/validation cost.

No n*m-by-n*K response basis, p-by-p matrix, n-by-q-by-p nuisance design or
all-case autograd graph is needed. F_j can be generated once per sender block;
its bounded cache must be released before moving on. The existing prepared
inventory/graph/nuisance and native solver state remain caller resources and
are included in resident accounting. Recomputing charts in this metric pass
is extra work unless a specifically bound old-state cache is actually reused.

| Additional working storage | Conservative payload |
|---|---:|
| G0, compensated accumulator, normalized metric, factor, residual scratch and bounded copies | at most 8 t^2 binary64 scalars |
| Permuted U/g, solved rows, direction/trial, permutation/scalar work | at most 12 p binary64 scalars plus 2 p int64 indices |
| Frame/H_j/feature tiles | bounded b D K + b D^2 + 4 Lfeatures + 4 D^2 scalars |
| Adjacency/shape and receipt work | explicitly bounded O(n+e) indices and metadata |

Reserve these quantities plus all simultaneous baseline/model/prepared/bank/
native-solver/gradient/optimizer/rollback resources before allocation. Each
t^2 array must satisfy the original per-array cap and the aggregate reservation
must fit the admitted resident cap. If existing native gradient graphs are
still live, they count too; free the metric-pass frame temporaries before
native reversal where possible. Caller ownership does not make memory free.
An unknown factorization workspace must be bounded before use. Sampled RSS
monitoring supplements, and does not replace, explicit allocation admission.
If t^2 does not fit, return INCOMPLETE_METRIC_BUDGET; this version has no
undeclared diagonal, low-rank or matrix-free fallback.

Per update the new work is bounded by chart construction,
`O(sum_s n_s D^2 K + sum_s(n_s+e_s)t^2)` accumulation, one O(t^3) Cholesky,
O(m t^2) work for the two channel-RHS families, bounded factor/solve residual
verification and O(p) tangent/retraction work. There is no p-cube factor.
The storage ratio of t^2 to p^2 is 1/m^2, but this is a formula rather than
a measured wall-time gain. The p-vector work and native model costs remain.
Raw shape products use checked integer arithmetic; deadline/operation checks
occur inside sender/feature tiles and between factor/solve phases.

All passes, input/parameter hashes, source checkpoints, chart/context evaluations,
graph traversals, Gram tiles/scalar products, factor attempts/returns, triangular
RHS/solves, residual checks, direction/retraction, fresh forward/backward native
work and final persistence count. The H-only metric contains no target RNA or
backbone forward, but surrounding leases and complete native verification still
can read/hash original source files and invoke actual image/RNA paths. Record
physical/logical/hash bytes separately; do not reinterpret counters as disk
profiling. Charge old-state Gram recomputation on every joint step. A cache
after S/context change is invalid even though W alone does not affect G0.

The saved 730.608 s native-joint interval and much larger direct-arm work do
not establish which part can improve. At an unchanged step count this metric
adds work. Its potential efficiency comes from better task progress for a
given number of costly native gradients, which must be measured with the full
warm/teacher/initializer/joint/verification/C/deployment cost included.

## 10. Complete finite learning transaction

Use the accepted finite preparation, private direct warm fit, rank-D/local
atlas fit, final K-teacher refresh/count-unit freeze and ordinary U-only
initializer. This packet does not automatically adopt or implement the frozen
quadratic initializer option. The only changed learning stage is the NEW
native joint updater. Its prospective complete schedule is:

1. At each scheduled native step, snapshot all parameters, gradients, ordinary
   optimizer state, flags/modes, RNG and original prepared/source identities.
   Open the original full B leases. No C or held target is used. Bind old
   S/context/U, complete case/patient rosters, graph/inventory/chart recipe and
   numeric limits. Preflight all new resource/workspace bounds.
2. Perform the existing actual old nu prepass and complete native backward
   with one shared nu adjoint and full global VJP; this supplies g_U, g_W, g_S
   and every Euclidean gradient. Still INSIDE the new backward closure, build
   and factor Gbar from the same immutable old S/context. The metric is
   detached optimizer state. Check all finite gradients and complete
   forward/backward solver receipts. No parameter/flag/buffer may change
   between native reversal, metric formation and manifold proposal creation.
3. Compute U_trial by (10)/(12). Compute W_trial using the existing embedded
   tangent W gradient and positive-diagonal-R QR retraction. Compute every
   S_trial using the complete S gradient followed by its Frobenius-ball
   projection, with the current declared chart learning rate. The ordinary
   AdamW optimizer updates only image/response/background/context/precision
   Euclidean parameters from the same old gradients. U/W/S acquire no Adam
   moments. Cache all W/S/U proposals inside that backward closure before it
   returns to the inherited transaction. This placement is essential: the
   inherited transaction calls Euclidean optimizer.step() BEFORE proposal().
   The new proposal() callback may ONLY copy already computed proposals;
   rebuilding Gbar there would incorrectly use Adam-updated context. Produce
   all old-state manifold proposals before publishing any new model state.
4. Provisionally apply the complete proposal inside the rollback transaction.
   Verify every domain and frozen count/baseline/source identity; recompute
   actual complete-B nu with NEW U/S/context; evaluate the full finite native
   risk with NEW W and every Euclidean parameter; require complete solver
   receipts. Record old and verified risk and their difference. Verification
   accepts finite/domain-complete risk, not necessarily lower risk. In
   particular, AdamW momentum/decay and simultaneous changes mean the joint
   first-order term is not certified negative by the U proof.
5. Complete the original bank checkpoint, prepared-state/source checks,
   successful lease exits and deadline checks, then commit all parameters and
   optimizer state together. A metric/factor/solve/direction/domain/native
   solver/lease/persistence failure restores the entire snapshot and produces
   a named incomplete fit with the original failure ledger retained. There
   is no partial U-only commit, cap/rate/tau enlargement or retry. Free all
   old metric tensors and record exact work whether the step commits or fails.
6. Continue for the original prospectively declared number of native steps.
   Rebuild Gbar after each accepted S/context state change. A small U covector
   does not shorten the other schedules or declare a native optimum. The
   joint learner is a finite algorithm, not a convergence certificate.

After the schedule, perform the existing final full B native-risk/unit binding,
including S/U/context and all predictor identities, seal C direct/candidate
predictions before C target arithmetic, fit only the existing scalar alpha,
and export. No final B+C refit occurs. All final verification and persistence
are inside the total deadline/cost contract. Ordinary progress on any future
implementation follows ROOT's scope; no actual study is released here.

## 11. Saved state and H-only deployment

The prediction family and target-free computation are (1). Deployment needs
only the final saved W/S/U/context, image/direct/response/precision states,
frozen preparation/inventory/panel/geometry, c_B/s_Z/c_R, final B nu, finite
solver convention and C alpha. It needs no teacher, target RNA/depth, native
gradient, metric factor or new-case Gram fit. A requested output subset still
follows the complete-case H forward/inverse and uses the saved B unit.

Persist NEW training provenance: optimizer name/version; exact tau/eta/schedule/
numeric/resource configuration; coefficient permutation; per-step old metric
input identity and trace/s0/delta; Gram/factor digests and discrepancy checks;
solve/tangent/sign/radial-gradient diagnostics; native solver gradient-branch
qualifications; old/verified risk; all nested cost and commit/rollback records.
G0/C are not deployment dependencies. A resumable training checkpoint must
save the complete model/ordinary optimizer/RNG/config and recompute G at the
resumed old state, or authenticate an exactly matching cached metric. It must
not use a metric from a prior S/context.

The current accepted persistence capsule and 24-file source closure are frozen.
The concrete future integration can reuse the exact FieldResidualPredictor and
its inner forward capsule, wrapped in a NEW owned metric-method envelope. The
outer record must bind MetricConfig, metric source/proof closure, complete
actual learning receipt and the inner capsule hash. The actual stage label
is native_metric_joint under a new metric full-fit schema. If generic forward-
family stage counts are needed by the inner compact receipt, obtain them via
an explicit validated compatibility projection; retain and bind the original
metric stage labels and never forge an old full-fit optimizer receipt.

The scientific method entry/checker must require the outer envelope and verify
both layers. A bare inner forward capsule may remain loadable by the existing
old API; provenance alone cannot prevent someone stripping the outer layer.
Thus new-method authenticity is a boundary of the owned metric entry/checker,
not a claimed capability of the old loader. This is an integration contract,
not implemented compatibility or a new validation result. Existing 53 contracts
do not validate the changed optimizer or new outer envelope. Predictor capacity
remains that of the same local field; trained values/new-H predictions can differ.

## 12. Internal repairs, limits and future evidence

The construction resolves specific failure modes internally: use true metric
tangent projection when finite g is radial; normalize the metric trace to
remove a pure positive response-unit dependence; regularize metric null modes
without a primal ridge; use the qualified nuisance norm bound rather than
equating floating unit columns with exact unit columns; retain global S/nu
derivatives; recompute the geometry after context/S changes; and count all
new work instead of relabeling it a free solve.

It can still lose when G0 poorly tracks native curvature, extra t^2/t^3 work
dominates, tau suppresses informative weak directions or amplifies numerical
null directions, the native branch changes, ordinary Euclidean updates dominate,
teacher/baseline/image information is inadequate, or the new unit leaves the
admitted domain. B-dependent geometry can weight frequent training morphologies
poorly for a shifted new source. None of these is fixed by a mathematical
preconditioner alone. The current actual outcome remains a throughput failure
with efficacy unknown, not a rejection of the field's scientific operation.

After mechanism/source maturation, one grouped future comparison can hold the
field, native gradients, warm/atlas/initializer state, case/patient weights,
learning schedule, finite solver and scientific endpoints fixed while changing
ordinary U sphere-SGD versus this metric U update. Record the complete cost,
native risk and effective update lengths, including any incomplete arms. An
explicit prospectively matched scalar-step control can distinguish directional
conditioning from step-size changes; it is evidence, not an internal retry or
an invitation to rescue a failed fixed endpoint. Real utility/generalization
and final scientific mainline remain unselected.

## 13. Original source credit and stopped receipt

Mishra and Sepulchre, [Riemannian Preconditioning](https://arxiv.org/html/1405.6055v3),
SIAM Journal on Optimization 26(1), 635-660 (2016), DOI
[10.1137/140970860](https://doi.org/10.1137/140970860): original Sections 1-3,
especially the metric-gradient definition, constrained quadratic characterization
and retraction in Section 3.1, were read selectively. The accepted author paper
was also opened through the Cambridge repository. Metric selection and
Riemannian preconditioning are established foundations. Their local Hessian/SQP
and quotient results are not transferred into a native-field convergence or
generative-information claim here; their backtracking algorithm is not this
fixed-step learner.

The task-specific construction is the current sender-field shared Gram, its
complete B patient normalization and qualified nuisance-energy comparison,
trace-normalized metric sphere update using the full finite native gradient,
and its complete learning/transaction/deployment contract. General
preconditioning is not claimed as new, and priority over all related operator
learning methods remains unestablished. The prior sphere/teacher initializer
is reused only for the linear-response layout and qualified structural gauge,
with both of its files kept byte-frozen.

Actual work: live D305-D307/result and field-intake text reads; relevant frozen
source text and existing mathematical packet reuse; selected primary-paper
web reads; two new documentation files and document-only JSON/hash checks.
No source/test/canonical/index/Git edits, imports/AST/compile/tests/scientific
numerics/fits, original arrays/pixels/weights, process/GPU/server/credential
access, installs, new agents, app chats or external messages occurred. Requested
critical routing follows live policy; no hidden runtime identity or fallback
is claimed. Final verified two-document receipt: **ALLSTOP**.
