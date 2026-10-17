# Native count-scale conditioning: a complete bounded block solver

2026-10-17. Status: COMPLETE_STOPPED, mathematical construction only.
Owner: `/root/native_count_solver_construction`; only this file, its JSON companion,
and the declared small original-paper cache were written. Requested critical routing:
gpt-6-astra/ultra; this is a dispatch specification, not runtime attestation.

## 1. Decision, unchanged scientific object, and actual evidence

Recommend **sequential amplitude-bias profiling, an observed-log-mean
Gauss-Newton head/profile block, and an ordinary-gradient late-image block**.
Each block tests the same full penalized native-count objective. The head block
uses explicit Jacobian actions and bounded linear solves on cached current image
features. It needs neither a full neural Hessian nor forward-mode differentiation
through attention. This is an implementable next solver construction for the
accepted H-only model, not a new endpoint, selected mainline, or measured benefit.

The preserved v001 expected-pixel run has native MSE 1.0428598583317748e-5 for
GEM and 9.49310763040123e-6 for identical-family BP. GEM stopped at outer51 after
all eight final trials were rejected, with frozen-neural-Q gradient norm
0.003011724477000186. BP stopped at128 MAX_STEPS. Source/gradient/profile-oracle
checks agree, both learn the specified expected law, and neither result is a
joint optimum certificate. These are immutable finite results. In particular,
the obstruction derived below is **not an attribution of that stall** and is not
evidence about the scale of any real biological counts.

Current source readiness is separate. The actual-token probe is unmeasured in
the evidence available to this construction; its closed/current GPU32 head class
is not silently reused as the CPU64 conditional solver specified here. METHODV012
is the implementation role after the hub's separate actual continuation; this
packet does not change its registry, ownership, probe or source. No real card,
numeric biological input, weights, pixels, cached features, model construction,
optimizer or iterative learner was opened or executed for this packet.

## 2. Model, units, masks, weights, and penalties

Use the accepted fixed GLOBAL partition into nonoverlapping encoding windows and
their local atoms. Each atom j has one local encoding owner. It may contribute to
several rows of a sparse nonnegative A, so its adjoint sums all such contributions.
Context supplies features but no extra mass. Preserve complete local/context
attention sequences, including CLS, when processing a window pair. A comes from
the fixed H/geometry contract, independently of RNA values and missingness.

For the physical convention, V is selected-panel expected captured count intensity
per declared reference area and A integrates the dimensionless area/kernel weight.
For unresolved capture/MPP, use the already-declared pitch-square image-bag
convention and its fixed A normalization. In both cases mu is in **expected
observed native counts**, not absolute molecules, measured target depth or cells.
Changing sum versus mean normalization changes units and is not a solver repair.

Let a_j=exp(u_j), w_j=softmax(r_j), V_jk=a_j w_jk,
B_k=softmax(eta_k), S=AV, and mu=SB. B has positive entries and row sums one.
The profile cone and all image capacities remain matched to identical-forward BP.
No RNA-derived depth, label, feature, latent allocation or per-test-patient
calibration enters deployment.

Define O_i={g:M_ig=1}, y_ig=where(M_ig,Y_ig,0), n_i=sum_{g in O_i}y_ig,
t_i=sum_{g in O_i}mu_ig. Missing values must be removed by `where` before any
arithmetic: zero times NaN is not masking. Zero observed counts remain observed.
Omit all-missing rows from the data score; reject empty/nonpositive A rows for
scored supports. Nonnegative weights omega_i are fixed by the prospective
source/section/spot rule and mask population; zero-weight rows contribute no
derivative. Do not renormalize weights between trial steps.

For fixed kappa>0, beta>0 and lambda_R>=0, minimize

    L = sum_i omega_i [(kappa+n_i) log(kappa+t_i)
                      - sum_{g in O_i} y_ig log(mu_ig)]
        - beta sum_kg log(B_kg)
        + lambda_R ||theta-theta_ref||^2.

theta comprises the declared trainable image/head parameters. The existing
parameter reference and which parameters receive the penalty must remain fixed.
The profile prior is a positive simplex barrier/Dirichlet-type MAP term, not
pseudocount editing of RNA. kappa, penalties, panel and source weighting are
fit-only choices, prospectively shared by relevant controls. The working law's
unrestricted expected score targets its observed conditional mean; finite
families, regularization, informative masks and source shift remain limitations.

## 3. A specific count-scale obstruction in exact EM

Set one atom, gene, support and profile, A=w=B=1, y>0, and old amplitude a>0.
There is no parameter penalty in this illustrative scalar subproblem. With
e~Gamma(kappa,kappa), its E-step is ehat=(kappa+y)/(kappa+a). The amplitude
Q objective is y log(a_new)-ehat*a_new plus a constant. Its unique maximizer is

    a_plus = y / ehat = y (kappa+a)/(kappa+y),
    a_plus-y = [y/(kappa+y)] (a-y).

Thus the error contraction is exactly r_EM=y/(kappa+y) for every positive old a,
not merely a local expansion. For fixed kappa and large y/kappa, even an exact
M-step makes little scale progress. In log amplitude at a=y, complete-data
curvature is y and observed curvature is kappa*y/(kappa+y); their ratio supplies
the corresponding missing-information interpretation. Finite neural Q steps,
mixed supports, penalties and shared parameters need not follow this recurrence.

A literal illustration y=10000, kappa=1, a=5000 gives
a_plus=5000.499950005 and r_EM=0.9999000099990001. The closed expression
ceil(log(.05)/log(r_EM)) is29959 iterations for95% amplitude-error reduction.
No sequence of29959 updates was executed. These numbers are not a real-data
description or a new fitted toy result. As kappa approaches infinity the
Poisson limit instead gives one-step a_plus=y. At y=0 the unpenalized optimum
is a boundary, so the positive-interior contraction statement does not apply.

This supplies a lawful reason to investigate an observed-target scale correction
even when allocation code and Q maximization are correct. It does not establish
that this bottleneck dominates a shared, regularized H&E learner.

## 4. Two concrete repairs, then the selected construction

**Recommended:** update the existing amplitude bias against the observed score;
then optimize the joint terminal amplitude/gate/profile block with positive
observed-log-mean curvature and full-objective acceptance; then update selected
late-image parameters with a checked ordinary-gradient step. Shared amplitude
covariates, gates and B can change together, so the repair can address local
conditioning and profile/shape coupling in addition to a single global total.
Its linear algebra is confined to the small terminal block; expensive image
replay is confined to the late-image update and its bounded trial evaluations.

**Serious alternative:** retain a full accepted GEM block, then profile the
existing amplitude bias against the observed penalized score. Start the next
iteration with a fresh E-step. This ECME-style ordering preserves the accepted
allocation machinery and repairs the scalar obstruction cheaply. It may be
insufficient when spatial amplitude/gate/profile coupling is limiting. Continuing
an old E-step's surrogate after the observed-target bias change is not justified.
This is a separate prospective solver comparison, not permission to rerun v001.

The recommended algorithm is an observed-objective block method, not EM and not
a claimed new general optimization theorem. The useful hypothesis is reduced
native-score optimization error per measured total cost in this H-only model.

## 5. Native curvature and a useful exact positive refinement

All following row vectors/matrices are restricted to O_i. Write D_i=diag(mu_i).
The data gradient and actual Hessian in mean coordinates are

    g_i = omega_i [(kappa+n_i)/(kappa+t_i) 1 - y_i/mu_i],
    H_mu,i = omega_i [diag(y_i/mu_i^2)
                     - (kappa+n_i)/(kappa+t_i)^2 11^T].

H_mu is generally indefinite: an all-zero count row has a negative rank-one
Hessian. Directly passing this matrix to an SPD linear solver would be incorrect.
At the working mean, the expected curvature is

    I_i = omega_i [D_i^-1 - 11^T/(kappa+t_i)].

For omega_i>0 and v!=0, Cauchy-Schwarz gives

    v^T I_i v >= omega_i*kappa/(kappa+t_i) * sum_g v_g^2/mu_g > 0.
    I_i^-1 = omega_i^-1 [D_i + mu_i mu_i^T/kappa].
    I_i^-1 g_i = mu_i-y_i; equivalently g_i=I_i(mu_i-y_i).

The last identity is saturated mean-space algebra. Restricting mu=AVB through
an image model still requires solving a coupled pullback problem, whose answer
depends on kappa. It does not permit assigning free training residuals to atoms
or imply that a neural mean can jump to y in one update.

I is expected **working curvature**, not measured noise calibration. Under the
working law Cov(Y)=D+mu mu^T/kappa. Deterministic weighted score covariance uses
omega_i^2 while expected weighted curvature uses omega_i. Arbitrary true noise,
patient dependence and misspecification do not inherit Fisher uncertainty claims.

For the recommended refinement, put z_i=log(mu_i). The row loss is

    ell_i(z)=omega_i[(kappa+n_i) log(kappa+sum_g exp z_g)-y_i^T z].

Its exact z-Hessian is strictly positive definite:

    H_z,i = r_i D_i I_i D_i,
    r_i=(kappa+n_i)/(kappa+t_i)>0.

This follows directly from log-sum-exp with a positive fixed kappa term. For
any parameter block q, J_z=D^-1 J_mu, so its generalized Gauss-Newton matrix is

    F_q = J_mu^* C J_mu,          C_i=r_i I_i.

This is the **observed-log-mean Gauss-Newton** matrix used below. It is not the
full parameter Hessian: terms involving second derivatives of log(mu(q)) are
omitted. It is positive semidefinite, costs the same operators as the working
Fisher J^*IJ, and uses the actual n_i without requiring the working noise law to
be true. When total predictions are far below n_i, r_i>1 makes this block more
conservative than the working Fisher at identical damping. That is an algebraic
direction comparison, not a measured acceleration claim. J^*IJ remains a clear
optional direct metric comparison; no extra candidate search is authorized here.

For stable action, let x=v/mu, m=sum(v)/t, epsilon=kappa/(kappa+t). Then

    I v = omega [(x-m 1)+epsilon*m 1],
    v^T I v = omega [sum_g mu_g(x_g-m)^2+epsilon*t*m^2].

Multiply both by r for C. Compute epsilon directly, never as1-t/(kappa+t).
Use CPU64 and pairwise/compensated sums; this avoids subtracting two large
quadratic totals. Near a good fit, g=I(mu-y) with an accumulated residual sum is
also useful. Extreme kappa/t or tiny means can still exhaust finite precision;
report that failure instead of clipping data or silently altering the score.

For a complete common panel, pure gate/B tangents preserve the native total;
their rank-one term vanishes and their metric cross term with a GLOBAL amplitude
bias vanishes. This does not separate all image-amplitude directions from shape.
Partial masks generally destroy even the former simplification: use observed
t_i throughout, not (Aa)_i.

## 6. Exact existing-bias conditional profiling

Suppose the existing exponential amplitude head has intercept b. At fixed other
parameters, b<-b+c gives mu_i(c)=exp(c)mu_i. No additional calibration parameter
is introduced, and b remains part of the later joint head block. Let b_ref be
its original fixed penalty reference, and lambda_b its actual existing penalty
coefficient, possibly zero if that parameter was excluded. Up to constants,

    f(c)=sum_i omega_i[(kappa+n_i) log(kappa+exp(c)t_i)-n_i*c]
         + lambda_b*(b+c-b_ref)^2.
    f'(c)=sum_i omega_i*kappa*(exp(c)t_i-n_i)/(kappa+exp(c)t_i)
          +2lambda_b*(b+c-b_ref).
    f''(c)=sum_i omega_i*kappa*(kappa+n_i)*exp(c)t_i
                         /(kappa+exp(c)t_i)^2 +2lambda_b.

This is strictly convex for at least one positive-weight observed support; with
lambda_b>0 it is coercive and has one finite root. With lambda_b=0 and some
positive weighted observed count, f' runs from a negative value at minus infinity
to sum_i omega_i*kappa>0 at plus infinity, giving one finite root. If all such
counts are zero, the infimum is at minus infinity. If all data rows are absent
and lambda_b=0, it is flat; the run has no useful data objective. Do not manufacture
a finite optimum with count clipping. Partial masks are already incorporated in t.

Implementation: evaluate f'(0); bracket by a fixed bounded expansion schedule in
c; use safeguarded Newton inside that bracket, otherwise bisect. Every root
evaluation costs O(N) using cached t,n,omega. Enforce the prospective scalar
evaluation cap, root gradient/bracket tolerances and finite exp/logaddexp domain.
Accept the finite candidate only if the original penalized scalar objective is
nonincreasing within declared CPU64 evaluation tolerance; retain the old b on a
nonfinite value, absent bracket or failed decrease. Record ROOT_TOLERANCE_REACHED,
ROOT_BUDGET, SCALE_BOUNDARY_NO_FINITE_ROOT, SCALE_UNIDENTIFIED or TIME_LIMIT as
appropriate. A tolerance-limited root is not an exact numerical minimizer.

Apply accepted c to b and rescale V and S, or recompute the cheap head, then
rebuild current g,C and any linear operator. This is sequential conditional
profiling followed by joint block descent. It is not an eliminated-parameter
profile Fisher; no Schur-complement claim is made. The one-scalar correction is
available equally to a strengthened BP control if later comparisons warrant it.

## 7. Terminal head/profile operator: explicit, matrix-free, same family

Write the current existing terminal affine head as

    h_j=f_phi(H)_j with its constant intercept coordinate appended,
    u_j=h_j^T alpha,     r_j=h_j^T W,
    q=(alpha,W,eta),     a=exp(u), w=softmax(r), B=softmax_rows(eta).

All nonlinear head layers preceding the final affine maps are in phi, together
with selected backbone block11, norm and fusion. Blocks0..10 stay frozen. This
split does not remove or add an image layer. If the eventual source does not have
these affine/exponential terminal maps, its actual derivatives and scale path
must first be reconciled; a softplus output is not globally rescaled by a bias.

At fixed current h, a parameter direction dq has

    du=h dalpha;                 dr=h dW;
    dV_jk=V_jk [du_j+dr_jk-sum_l w_jl dr_jl];
    dB_kg=B_kg [deta_kg-sum_l B_kl deta_kl];
    dS=A dV;                    dmu=dS B+S dB.

For a masked cotangent Z with zeros off O,

    Z_V=A^T(Z B^T);             Z_B=S^T Z;
    Z_u,j=sum_k V_jk Z_V,jk;
    Z_r,jk=V_jk [Z_V,jk-sum_l w_jl Z_V,jl];
    J^*Z=(h^T Z_u, h^T Z_r,
           B .* [Z_B-rowsum(B.*Z_B)]).

The gradient is g_q=J^*g+grad(R_q). Neural ridge contributes its actual
2lambda_R(q_neural-q_ref) gradient and2lambda_R identity Hessian on included
head coordinates. The profile prior is

    R_eta=beta sum_k[G logsumexp(eta_k)-sum_g eta_kg],
    grad R_eta,k=beta(G B_k-1),
    H_Reta,k=beta G [diag(B_k)-B_k B_k^T].

Here G is the full fitted panel size, not the number observed in a particular
row. Use the full prior once, even for genes with no observations in a mask.
If parameter penalties differ from the scalar ridge above, use their actual
gradient and a declared PSD curvature; do not call a changed prior a solver-only
comparison.

For tau>0 and fixed positive diagonal scale D_q with a positive finite floor,
define the linear operator

    H_tau d = J^* C(Jd) + H_Rq d + tau D_q d.

Apply it analytically, without forming a dense Jacobian, parameter Hessian or
N*J*K*G allocation. Softmax shifts and nonidentifiable factors make the data
term only semidefinite; tau D_q supplies positive definiteness. Keep full logits
and use damping; do not silently recenter W when its ridge reference is not
shift invariant. Row shifts of eta are harmless to B/prior but must not be
mistaken for identified scientific factors.

Use zero-start, bounded preconditioned CG for H_tau d=-g_q, with a declared
positive preconditioner such as D_q^-1. A diagonal scale can be fixed from
parameter units and current H-only feature RMS, with its computation counted;
it is frozen during that solve. No expensive exact Fisher diagonal is assumed.
Record every matvec, residual, damping attempt and linear deadline. Explicit
residual verification adds one matvec. Require finite d and g_q^T d<0.
Bounded CG is an approximate linear solve of the exact declared operator, not
an exact Newton step. A failed/indefinite numerical solve is logged. Under a
fixed finite damping-attempt budget, increase tau and retry; if it still fails,
use one declared negative preconditioned-gradient direction or terminate that
block as LINEAR_SOLVE_FAILED. Do not silently extend the budget.

At the accepted current q0, test q0+s d, s in a fixed finite backtracking
schedule, using the **full original L**, including B prior and head penalties.
Armijo requires L(q0+s d)<=L(q0)+c_A*s*g_q^T d within the prespecified arithmetic
tolerance. A tolerance-only near-equality is recorded as numerical plateau,
not strict improvement. Rejected proposals restore q, damping/preconditioner
state and all cache identities. On acceptance refresh V,S,t,B,g,C before the
next head solve. Positive exp/softmax coordinates enforce mathematical feasibility;
under/overflow or a nonpositive representable entry is a rejected numerical
proposal, never silent clipping. Complete rejected trials and deadlines are
distinct states. Finite trial exhaustion with nonzero gradient is a stall.

## 8. Precision contract and complete alternating training cycle

Use a **future CPU64 affine/profile head on GPU32-to-CPU64 penultimate features**.
The selected image prefix/late computation remains in its declared GPU32
precision; cast its ordinary output h to CPU64 before the final affine head.
Store/train alpha,W,eta in CPU64. All scalar roots, head gradients, CG,
line-search predictions, penalties and saved deployment head calculations use
those same actual CPU64 parameters. An accepted CPU64 candidate is never rounded
back into a different GPU32 head for scoring or deployment. Identical-family BP
must use this same bridge/head precision. The strong unrestricted MIL arm must
declare an analogous CPU64 positive terminal decoder after the same image features.
This contract is a new adapter; it is not a measured capability of the token probe.

Initialization remains identical across family solvers, uses training-only
information, and is charged once per actual fitting object. Save unequal seeded
gates/profiles and the original ridge reference. A prospective finite card fixes
all outer/head/root/CG/trial caps, tau schedule, gradient and loss tolerances,
precision, chunk sizes, memory/time limits and selection rules before fitting.
Those real numeric budgets and scientific choices are intentionally not supplied
or released by this mathematical packet.

One outer cycle, with every accepted state checkpointed, is:

1. Obtain current h for every unique global window pair using the declared
   prefix cache and one no-grad late-image pass, unless the valid accepted h cache
   from the prior cycle is already available. Cache complete prefix sequences
   including CLS with ordinary no-grad tensors, not inference-mode tensors for
   later trainable layers. Prefix keys cover source, base weights, windows,
   transforms, padding, context association, dtype and frozen layer boundary.
2. Hold phi and h fixed. Build the current native score, profile the existing
   amplitude bias, then take at most H_max accepted/attempted head/profile blocks
   as prospectively specified. Every accepted head step uses Section7 and current
   observed derivatives. There is no E-step or frozen Q in this recommended path.
3. At the latest accepted head q, compute fresh native g and g_V. The image
   cotangent is g_h=alpha*g_u+W*g_r for nonconstant h coordinates. Replay complete
   window-pair chunks with phi fixed and backward
   sum_j <h_j(phi),stopgrad(g_h,j)>. Maintain the differentiable GPU32-to-CPU64
   copy. Add the phi ridge derivative once globally; accumulate all chunks,
   then form one full image gradient. No parameter update occurs inside replay.
   Replay h must match the cached first pass under declared deterministic
   transforms, dropout/RNG and stateful-layer conventions. A mismatch stops.
4. Form d_phi=-P_phi g_phi with a fixed positive diagonal preconditioner and
   verify g_phi^T d_phi<0. Test the prospective bounded global step schedule on
   the original observed L at fixed q. Each trial makes a full no-grad late-image
   pass over all complete window pairs, builds its own h cache and native score,
   and includes the phi penalty once. Accept by full-objective Armijo. Reuse the
   accepted candidate h as the next cycle's first pass. Restore all phi and
   preconditioner state and the old h cache after rejected/failed trials.
5. Recompute or reuse only valid final-state observed derivatives for diagnostics.
   Check the finite stopping rules below; otherwise continue within the card.

The image replay scalar is a gradient construction, not an observed loss and
not an Armijo test. Head monotonicity alone would not make an unchecked AdamW
image update monotone; the explicit observed acceptance in step4 is required.
Every accepted block decreases the declared objective under exact arithmetic and
the acceptance condition. This does not prove a global minimum, convergence under
an arbitrary finite cap, or improved prediction. A strong ordinary BP/AdamW
control may use its own fair, declared training schedule and need not inherit
this solver's line search.

## 9. Costs, buffers, repeated calls, and diagnostics

Let N=number of scored native supports, J=atoms, E=nnz(A), K=profiles,
G=panel genes, d=penultimate feature width including intercept,
P=d(1+K)+KG=head parameter count, Wn=unique local/context window pairs,
Cw=complete-window chunks, and gc=gene chunk size. Counts/input storage is
additional and must be included in actual peak measurements. The following
counts refer to logical operations, not measured wall time or GPU feasibility.

For full native mean caching, a head forward costs
O(JdK+EK+NKG), a J action O(JdK+EK+2NKG), and a J* action
O(JdK+EK+2NKG). One H_tau product costs one J, one row C action,
one J*, prior/damping actions: O(2JdK+2EK+4NKG+NG+KG+P).
It forms no P-by-P matrix. The RHS costs one J* plus the score derivative;
each head Armijo trial is one head/native forward and objective, not a backward.
CG with m iterations and an explicit residual check costs m+1 H_tau products;
all damping retries add their actual separate m+1 counts. Scalar root evaluations
cost O(N) each after current t is available, with no new image or J calls.

A **streamed native buffer mode** avoids resident N*G intermediates. Hold S,dS
and the N*K adjoint accumulator; stream genes. For each normal-operator call,
first accumulate dt=sum_O(dS B+S dB), then rescan genes to recompute mu,dmu,
apply C using t,dt, and accumulate ZB^T and S^TZ. That is seven N*K*G-class
products rather than four when mu is cached: two directional products in the
first scan, then two directional products, one mean product and two adjoint
products in the second. dV,dS are formed once per call. A streamed score plus
gradient uses two gene scans (four N*K*G-class products including its two
adjoints); a score-only trial uses one scan, accumulating both log terms and t.
Do not hide rescans or input I/O in a nominal matrix-free cost claim.

Resident numerical buffers are O(Jd+JK+NK+KG+P+N*gc) in this streaming mode,
plus sparse A, input data, CG vectors, prefix cache and one chunk's image
activation graph. Full-mean mode adds O(NG). Accepted and trial h caches may
temporarily require2Jd; store/spill them only under a measured finite memory/I/O
budget. Prefix cache can be much larger than the small head; its ordinary tensor
storage and disk/RAM bandwidth count in full. No N*J*K*G or mandatory J*G array
is allocated.

Prefix construction costs Wn window-pair prefix evaluations (record actual local
and context view calls separately), decoding/transforms/device transfers and
cache writes. A cold first pass costs Cw late-image forward calls. With a valid
current h cache, each image gradient needs Cw replay forwards and Cw backwards
plus one global penalty contribution; otherwise add Cw no-grad first-pass
forwards. Each image Armijo trial costs Cw late-image forwards plus the head/
native objective and cache writes. Count rejected trials identically. Final
prediction, export/reload verification, all fresh gradients, initialization,
features, profile roots and I/O are separate ledger entries. A full outer cycle
does not have a fixed cheaper-than-BP cost without actual measured caps/trials.

Diagnostics at the same **fresh final (phi,q)** include observed L, each actual
penalty, full-head gradient, image gradient, existing-bias derivative, profile
simplex residual and profile observed KKT residual. For direct B coordinates,
g_B=S^Tg-beta/B and c_k=sum_g B_kg*g_B,kg; report
max_{kg}|g_B,kg-c_k|, with tiny-B conditioning disclosed. A small eta-gradient
alone can hide a near-boundary discrepancy. Report units/norm/scaling and the
exact parameter point. Compare native means and objective, not arbitrary factor
recovery. No frozen-old-Q diagnostic is labeled fresh joint stationarity.

Stop on the first card boundary or invalid state. Distinguish TIME_LIMIT,
MEMORY_LIMIT, MAX_OUTER/MAX_HEAD/MAX_CG, PROFILE_ROOT_LIMIT,
NONFINITE, REPLAY_MISMATCH, LINEAR_SOLVE_FAILED and STALLED_LINE_SEARCH. If a
deadline interrupts a bounded search, history and top status both say TIME_LIMIT,
and retain attempted/rejected/accepted counts separately. Only a fresh common-
state check satisfying the declared gradients/KKT and objective-change condition
may say FIRST_ORDER_TOLERANCE_MET; it is not a global-optimum certificate.
On interrupted or rejected trials return the latest complete accepted state,
including its optimizer/preconditioner/cache version, and preserve the failure.

## 10. H-only deployment and checkpoint separation

Deployment is H+fixed geometry -> frozen prefix -> selected late image layers
-> current penultimate features -> CPU64 affine amplitude/gate head -> V -> AVB.
Save base hash/version, selected phi, CPU64 alpha/W/eta or B, fit panel and order,
geometry/window partition, transforms/context/padding, dtype/cast behavior,
penalty/score conventions and fit ancestry in explicit tensor/JSON state. Save
existing amplitude b as part of alpha; there is no held-data calibration action.
Native mu is the output. Any image-private state, absolute molecules or finer
biological interpretation requires separate evidence.

A resumable training checkpoint may additionally contain accepted-step counters,
damping/RMS state, ridge anchors and lawful training-cache references. These
are separated from a deployment bundle; RNA, masks, score gradients, old
allocations and training data are never deployment inputs. A reload probe must
exercise this new CPU64-head path, not assert equivalence from the old probe.

## 11. Material critiques converted into repairs and fair comparisons

The scalar repair can only adjust a global scale. The recommended joint head
block includes spatial amplitude covariates, gates and profiles; native spatial-
difference and mass/allocation diagnostics distinguish their possible benefit.
Head conditioning may still be irrelevant when late features or source capture
dominate. The ordinary late-image update remains necessary, and all feature
caches refresh after it. A global affine head does not repair the profile cone.

Losing regimes include: morphology uninformative for RNA; source/capture shift;
poor A/registration; missingness changing the estimand; K too small; gates or
profiles near numerical boundaries; extremely small kappa/t; large d,K,G making
CPU64 CG scans dominate; rapid representation change invalidating cheap cache
reuse; and head optimization that overfits noisy development counts. A stronger
optimizer can lower training loss while worsening held-source prediction. A
nearly-Poisson or already well-conditioned head can make the extra solver cost
unhelpful. No broad validation is justified by the derivation alone.

Required prospective comparisons retain identical input pixels/context, geometry,
panel, masks, weights, score, initializer and deployment information. Compare
the recommended solver against strong ordinary BP on the identical CPU64-head
family, with adequate matched total compute and tuning opportunity; compare the
shared-profile family against strong unrestricted positive per-token MIL with
the same native support and late adaptation. MIL has mu=A Lambda and upstream
gradient A^Tg; it can stream native means and avoid resident J*G. Matching equal
step counts alone is inadequate. If a bias-profiled BP control explains all gain,
credit that simpler repair. Retain existing pooled/unpooled and frozen/adapted
contrasts when the prospective real design needs them; this packet does not add
unbudgeted real arms, choose validation roles/panel/effect cutoffs, or reopen v001.

## 12. Smallest new discriminator and next source slice

Completed here, exactly two literal arithmetic invocations, zero iterative
learning: (1) the closed-form scalar rate and fixed2x2 curvature identities,
with one fixed3x3 SPD linear solve solely to check descent; (2) a fixed3-atom,
3-support,2-profile,3-gene sparse matrix calculation with five observed entries,
an observed zero, partial masks and one all-missing row. The JSON records literal
inputs and results. Maximum inverse/adjoint errors were6.94e-17/5.55e-17;
the central difference of the native score along a fixed matrix direction
agreed within7.07e-10. There was no trajectory, learner, fit or old packet replay.

Next implementable **NEW source-only** slice: an analytic native C action;
existing-bias root with true penalty; cached-head J/J* and prior Hessian actions;
bounded CG/descent/Armijo transaction; explicit call ledger; and the future
CPU64-head adapter contract. Use frozen v001 score/operator as read-only
references, not edited dependencies. Add direct derivative/adjoint comparisons
against explicit tiny literal Jacobians and a full-versus-streamed operator
check; test root boundary and deadline/rollback semantics. These checks must
remain non-fitting until a separately frozen new finite learner packet is
actually authorized. No real adapter/card or numerical payload is implied.

The smallest subsequent learning discriminator, if separately released, is one
new count-scale/heterogeneous-shape fixture with the same forward family and
matched strong BP, tracking native objective, fresh gradients and all work. It
must be prospectively finite and distinct from the immutable old teacher packet.
Its purpose would be optimizer behavior, not biological efficacy. Actual token
runtime feasibility, source-patient and panel contracts, validation ownership,
meaningful-effect criterion and real resource budgets remain prospective.

## 13. Original sources, read depth and transferred obligations

Only three closely relevant lineages were consulted; no new broad literature
survey or prior-art veto was performed. The scalar recurrence, masked curvature,
head pullback and complete solver above are explicit task derivations.

1. Dempster, Laird and Rubin1977, *Maximum Likelihood from Incomplete Data via
   the EM Algorithm*, DOI10.1111/j.2517-6161.1977.tb01600.x. The accepted
   reconstruction JSON records prior browser reading of Sections2-3 but no local
   cache. This packet recovered the [university-hosted original PDF](https://www.maths.usyd.edu.au/u/jchan/GLM/Dempster1977EM.pdf),
   and directly read PDFpp7-12 / printedpp6-11: Q definition2.17, penalized-mode
   extension, GEM3.5, likelihood difference3.10, local rate3.19/3.26 and missing-
   information discussion. Transfer: Q ascent explains correctness without
   guaranteeing rapid convergence; our scalar rate is directly derived. The
   original general convergence statements are not adopted as unconditional
   modern guarantees for this neural block method. Cached PDF SHA256
   b0988a82c1c10274298c83b31d88a22422e61f5fb3371749fdaeb22587166db1.
2. Liu and Rubin's ECME lineage: [1994 original article](https://doi.org/10.1093/biomet/81.4.633)
   metadata/abstract only; publisher full PDF requires access. Their original
   1998 *Maximum Likelihood Estimation of Factor Analysis Using the ECME Algorithm
   with Complete and Incomplete Data*, Statistica Sinica8:729-747, was read from
   the [author-hosted primary PDF](https://www.stat.purdue.edu/~chuanhai/teaching/Stat598A/LiuRubinSinica1998.pdf):
   Sections1-4 / PDFpp1-9 and the cost qualification on PDFp14. Transfer:
   alternate cheap conditional complete-data updates with selected observed-
   target maximizations, check actual objective improvement, and measure time
   as well as iterations. Their Gaussian factors/uniqueness parameters are not
   our captured-count model; no original speed factor transfers. PDF SHA256
   0d03448be6ec796c4076f354bd4a9f1159b45c4c398105f54db9363bbac9aacf.
3. Wedderburn1974, *Quasi-likelihood functions, generalized linear models, and
   the Gauss-Newton method*, DOI10.1093/biomet/61.3.439:
   [publisher metadata/abstract](https://doi.org/10.1093/biomet/61.3.439) directly
   read; full original Methods unavailable through the accessed publisher route.
   Used only to credit the mean/working-variance scoring and Gauss-Newton
   lineage. No theorem or implementation detail is attributed to an unread
   section. The positive observed-log-mean operator here is derived explicitly.

The two primary PDFs and their local text extractions total below10MiB in the
owned work cache; they are reading material, excluded from Git/redistribution.
An initial4MiB bounded DLR request was discarded after exceeding that cap;
the completed4,671,818-byte original was then acquired under the total10MiB
cache budget. No installs or large data/weight downloads occurred. The companion
JSON pins source/depth, inputs, arithmetic counts, unresolved scope and stop state.
