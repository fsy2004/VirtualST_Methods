# PMRI initial learning: a nonzero relation readout with exact null fallback

2026-10-18 / D260 / ROOT V015 / `/root/pmri_initial_learning_revision_v005`.
Requested routing: gpt-6-astra/ultra, no fallback; not runtime attestation.
Status: COMPLETE_INTERNAL_MATHEMATICAL_REVISION / ALLSTOP. Only this MD and its
JSON receipt are owned. Frozen native_relation_v001 and its 31 constructed PASS
checks remain evidence of their executed computation. This revision is neither
implemented nor scientifically measured, and creates no experiment queue.

## 1. Decision and source-level defect

Retain the complete PMRI representation, patient-excluded raw-mean objective,
current-state compiler/VJP and deployment rule. Initialize its final relation
readout **with ordinary nonzero fan-in weights**, train that path after the same
direct warmup, and retain exact direct fallback whenever the supplied relation
code is zero. Do not require equality to the direct predictor for every nonzero
code at initialization. This is a learning/initialization correction supporting
PMRI, not a new scientific method or an efficacy result.

Frozen `model.py:231-243` constructs nonzero upstream relation modules, then
overwrites `relation_readout.weight` with zeros at line 233. Its actual formulas
are (`model.py:368-440`):

    zeta = [u, u^2],
    C_pg = mean_(i in O_pg) (zeta_pi-a_pg)(Y_pig-b_pg),
    r_pg = Phi(a_pg,v_pg,asinh(C_pg/c0)) - Phi(a_pg,v_pg,0),
    D_qsgp = Read_R(h0_qsg + U_R r_pg,T_qs) - Read_R(h0_qsg,T_qs),
    Delta_qsgp = w_R^T D_qsgp,
    f_qsgp = softplus(ell_D,qsg + Delta_qsgp),                (1)

with c0=1 in captured-count units. For available C=0, r=0 and D=0.
At w_R=0, dDelta/dw_R=D=0 and dDelta/d(upstream)=w_R^T dD=0.
The raw-risk relation route is therefore first-order silent at this state,
including its reference-probe gradient. This is compatible with correct
dense/streamed gradient agreement: the correct derivative can be zero.

This does **not** imply every full-source trajectory is stuck. The probe shares
image/local/context parameters with the direct path (`model.py:310-378`), so
direct supervision can change C. The explicit regularizer can also move nonzero
upstream weights. Those effects may rescue the branch; they need not expose a
useful missing relation. The source-level claim concerns the relation loss route
at that state, not all parameter gradients or all future training trajectories.
The sentence in v003:317-318 that an all-zero C correctly leaves no induced signal
is a statement about its current value, not absence of learnable H information.

## 2. Exact finite counterexample and useful derivative

Let every demonstration/query patient contain the five equally weighted visible
values x in {-2,-1,0,1,2}. Let H reveal x and define nonnegative integer counts

    g(x)=35x^4-155x^2+72 = {12,-48,72,-48,12},
    Y=100+g(x)             = {112,52,172,52,112}.             (2)

Direct finite sums give E[g]=0, E[xg]=0 by symmetry, and
E[x^2 g]=(96-96)/5=0. Thus neither x nor x^2 has centered count covariance,
although Y is deterministic from H and its unrestricted H-only Bayes risk is 0.
For the modifiable probe u_e=x+e*x^3,

    C1(e)=Cov(u_e,Y)=0,
    C2(e)=Cov(u_e^2,Y)
         =2e E[x^4 g]+e^2 E[x^6 g]
         =(576/5)e+288e^2.                                 (3)

Here E[x^4g]=(384-96)/5=288/5, E[x^6g]=(1536-96)/5=288,
and E[g^2]=(288+4608+5184)/5=2016. Hence C2'(0)=576/5.
This is an exact finite nonnegative-integer law, not acquired scientific data.

To exhibit a complete stationary finite predictor family, set

    b0=softplus_inverse(100),
    ell_D=b0+a0+a1*x+a2*x^2,
    r(e)=asinh(C2(e)),
    f(x)=softplus(ell_D+w*r(e)*g(x)).                        (4)

The last factor is a specified H-only conditional-reader sensitivity. This
example does not assert that the actual random neural reader already equals
g(x); its alignment is an explicit assumption. Phi can select the second
transformed covariance coordinate. Identical reference laws mean averaging
P-1 branches (P>=2) leaves (4) unchanged.

For L=E[(f-Y)^2], at a0=a1=a2=e=w=0 all five parameter derivatives are zero:
the three direct derivatives are proportional to E[g], E[xg], E[x^2g],
while dL/dw contains r=0 and dL/de contains w=0. L=2016. This is a stationary
point of this unregularized finite family; the direct tangent is exactly
span{1,x,x^2}. It is not a stationary-point claim for the full neural source.

Keep a0=a1=a2=e=0 and instead initialize w nonzero. f still equals 100 exactly,
but with s0=sigmoid(b0)=1-exp(-100),

    dL/de = -2*w*s0*C2'(0)*E[g^2]
           = -(2322432/5)*w*s0,                            (5)
    dL/dw = 0.

Thus the first probe update has an actual raw-task descent direction for either
sign of w. A sufficiently small negative-gradient step in e reduces this smooth
loss. Ordinary numerical scaling divides (5) by c_global^2; an auxiliary direct
loss has no e derivative in this finite family. This local deduction is not
monotonicity of finite Adam steps, convergence, or a measured neural fit. The
ROOT exact-Fraction receipt independently records the same rational quantities;
this task verified them analytically and ran no model or numerical fit.

## 3. Why the repair works, and its precise condition

At available C=0, write J_R=D_h Read_R(h0,T), K_pg=D_z Phi(a,v,0), and
let h be a direction in the probe parameters. Counts and observed sets are fixed.
Then

    D_h C_pg = Cov_Opg(D_h zeta,Y),
    D_h Delta_qsgp = w_R^T J_R U_R K_pg D_h C_pg/c0.          (6)

The a and v contributions cancel between the two identical Phi evaluations at
C=0. Phi's own parameter derivative also cancels at that instant. Consequently
nonzero w_R can give a nonzero covariance/probe gradient even though w_R, U_R,
Phi and the relation reader can initially have zero raw-risk parameter gradients.
Probes move first; nonzero codes can subsequently train those other modules.
No claim of simultaneous nonzero gradients to every relation parameter is made.

At an all-null state m=d, the exact episode-risk directional derivative is

    D_h L_episode = w_R^T B_h,
    B_h = [2/(P*(P-1)*c_global^2)]
          sum_(q,s,g observed) [(d_qsg-Y_qsg)*sigmoid(ell_D,qsg)/n_obs,q]
          sum_(p!=q, available) J_R,qsg U_R K_pg D_h C_pg/c0. (7)

This exposes the needed condition: for some accessible probe direction h,
B_h is nonzero and w_R is not orthogonal to it. A continuous independent draw
of w_R avoids that orthogonality with probability one *conditional on a fixed
nonzero B_h*, in ideal real arithmetic. Finite pseudorandom implementation is
not that theorem, and nonzero weights alone do not establish B_h!=0. Probe
tangents, decoder sensitivity, query residuals and patient/gene aggregation all
matter. Regularization/shared-direct contributions are additional terms.

The existing exact VJP remains applicable. If A,V,D are total loss adjoints of
a,v,C, then for each observed reference entry i,

    grad_zeta_i = A/n + 2*V*(zeta_i-a)/n + D*(Y_i-b)/n,
    grad_u_i    = grad_zeta_i,linear + 2*u_i*grad_zeta_i,square. (8)

At C=0 the relation contributions A=V=0, whereas D need not vanish after the
repair. Preserve availability as n>=2; zero C is a diagnostic, not a mask that
cuts (8). Exact constant counts have Y_i-b=0 and genuinely give no such reference
gradient. Constant probe values can still have nonconstant parameter tangents,
so their current variance flag must not automatically disable differentiation.
Frozen `relations.py` already uses n>=2 and retains D at zero C.

## 4. One complete revised learning algorithm

The estimand remains the mean observed captured count on the declared native
support, with measured zeros retained and missing entries excluded. For each
fitting patient q, R_q(f)=sum_observed(f-Y)^2/n_obs,q and R=P^-1 sum_q R_q.
Fix outer fitting ancestry, panel/order, transforms, image-prefix identity,
patient aliases, seeds, finite phase lengths/rates, precision and deadline before
execution. No such real configuration is released here. P=1 explicitly uses the
direct model. Actual held patients occur in none of these fitted ancestors;
episode query patients still supervise shared weights and are not OOF estimates.

**Initialization.** Retain the same nonzero direct/probe/Phi/U_R/reader
initialization and the bias b_g=softplus_inverse(max(q_g,1e-6)), with q_g fitted
inside the outer boundary. The ordinary direct readout is nonzero, so the initial
direct prediction is not asserted to equal q_g. For conditional readout width d,
draw w_R,j independently from Uniform[-1/sqrt(d),1/sqrt(d)] using a recorded
private initialization stream; require a finite positive norm. This ordinary
fan-in scale has E||w_R||^2=1/3 and introduces no tunable small multiplier,
code-dependent scale search, zero gate or new module. Record the distribution
and actual initialized tensors. Keep common tensors identical across comparison
arms by copying the common initial state or named independent RNG streams; do
not shift their random draws when changing w_R. The source's zero overwrite is
the conceptual edit for a future NEW implementation; v001 is not edited here.

**Warmup.** For T_w fixed updates, freeze selected late-image and relation-only
parameters including the already nonzero w_R; optimize the direct decoder/context
with R(d)/c_global^2 + lambda*Omega. Do not evaluate a conditional loss or decay
frozen relation parameters. Shared context/local changes can affect later probe
values. This is the existing direct scale warmup, not a fitted code freeze.

**Joint and terminal phases.** Enable selected image and all relation parameters
together, with w_R's stored nonzero value. For joint index j=0,...,T_j-1 use
beta_j=1-(j+1)/(T_j+1); for T_f terminal updates use beta=0. Optimize

    m_qsg = (P-1)^-1 sum_(p!=q) f_qsgp,
    L = [P^-1 sum_q R_q(m_q) + beta*R(d)]/c_global^2
        + lambda*Omega,                                    (9)
    Omega = .5*[||theta_image-theta_anchor||^2/N_image
                 + ||theta_new||^2/N_new].

No probe warmup on a zero covariance target, branch-only preliminary fit or
second-order escape is added. The raw query residual now supplies a first-order
reference-probe path under (7). Finite phase lengths remain prospective ordinary
configuration; increasing them is not part of this repair.

At each accepted state, deterministically compile current reference a,v,C without
retaining image graphs; use differentiable moment leaves and fresh Phi graphs
for each query case. Form the complete mean across other patients before its
squared loss. Accumulate patient-equal query/Phi gradients and all moment
adjoints, replay reference probes at the same state with (8), and add the one
regularizer. Only frozen-prefix caches are reused. Clip the complete gradient
once by g <- g*min(1,clip/||g||). Apply one AdamW update with beta1=.9,
beta2=.999, epsilon=1e-8 and optimizer weight_decay=0, using the declared image
and new-parameter rates; the explicit Omega is the sole L2 term. Standard Adam
moments are updated from this complete clipped gradient with bias correction.
Snapshot/commit parameters and optimizer together. Partial accumulation or
failed transactions preserve the previous accepted state. No query-only update,
detached code learning, between-pass change or stale-code approximation is allowed.

**Fallback and tradeoff.** Equation (1) gives f=d for r=0 at every parameter
state, including nonzero w_R initialization. This identity has a potentially
nonzero derivative normal to the C=0 surface; its value need not be perturbed to
learn away from that surface. If one instead insists f(r)=d for *all* r in a
neighborhood at initialization, ordinary smooth differentiation necessarily gives
D_r f=0 there, blocking this code-to-probe route. We discard that optional global
initial-equality requirement. With nonzero initial codes, joint-phase prediction
can differ from direct and the loss can jump on enabling the branch. Neither
null fallback nor an auxiliary direct loss gives a no-harm guarantee; shared
updates can also worsen the direct branch. Finite-risk/compute behavior remains
an empirical issue, not a reason to reinsert a silent gate.

## 5. Strong matched learning comparisons

The future comparison is fixed at the mechanism level, without launching a card:

* **Probe-matched adapted direct:** independently train the same adaptable
  backbone/context, initial/direct reads and the same u/zeta probe family on
  native risk. Use d_plus=softplus(ell_D+A_D([h_D,zeta(H)])), where A_D is an
  ordinary one-hidden-layer width-d GELU scalar MLP with nonzero final weights.
  Thus the control's probe can learn directly from Y and access the same
  higher-order image features, without any RNA-derived deployment input or
  reference codes. Use R(d_plus) in warmup, (1+beta)R(d_plus) in joint/terminal
  phases, the same scaling/anchor convention, and full-patient accumulation.
  It is deliberately a stronger control than frozen v001 `mode=direct`, whose
  probe-specific parameters are not in its direct prediction path. Do not claim
  this strengthened control is already implemented or tested. Probe-specific
  blocks follow the same warmup freeze and are enabled at the joint phase.
* **Same-statistics output-only induction:** independently train identical
  probes, Phi, patient-excluded moments, compiler/VJP and nonzero w_R. Use the
  same d_plus and a width-d output adapter
  D_out=A_R([h_D,zeta(H),r])-A_R([h_D,zeta(H),0]), followed by
  f_out=softplus(ell_D+A_D([h_D,zeta(H)])+w_R^T D_out). Use (9) with d_plus
  and average complete native means. Codes may alter the output mapping but
  cannot alter token selection. Null subtraction is deterministic. Nonzero
  downstream initialization is essential for this control too.

Use the same patient/support/panel information, common initial tensors, prospective
training opportunity and finite numerical rules. The matched probe family means
the same architecture/initialization with independently learned parameters, not
candidate-trained features secretly donated to a control. Induction arms use the
same code construction, not necessarily identical final code values after their
different learning objectives. These strengthened controls can have additional
head parameters; declare them and their actual work
rather than assert exact capacity equality. Charge the extra query probe read,
reference compilation/VJP, conditional/null reads, backwards, rejected work and
finalization separately, alongside total work. A PMRI gain over an untrained or
weaker-probe direct branch would not resolve the learning question. Fixed-read
compute remains a relevant explanation; no useful increment is established here.

## 6. Deployment, saved state and remaining failure

For one final accepted Theta, freshly compile every fitting-patient/gene code
with that exact state and original observed sets. Atomically bind the code tensor,
patient/gene axes/availability, predictor/selected-image weights, input geometry
and transforms, base/prefix identity, precision and source hashes to one state ID.
Persist initialization recipe/seed, fitting-only constants/ancestry and phase
configuration; the recoverable training checkpoint additionally needs accepted
weights, optimizer moments, phase position and RNG state. This is a specification,
not a claim that v001 implements a serialized resumable trainer. A deadline without
final current codes returns NO_COMPLETE_PREDICTOR, preserving the training state.

Deployment receives only new H/geometry and the saved fitted state; it evaluates
(1) and averages P complete native means. No query RNA, RNA mask, reference raw
counts, fitted count intercepts or callable RNA encoder is required. Unavailable
codes contribute d with the fixed patient denominator. Saved codes cost O(PGr)
and conditional reads O(PGJd); the initialization correction adds no inference
module or pass. It does not reduce the existing compiler/reference-backward cost.

An exact remaining losing law uses (2) but restricts u_e=(1+e)x. Then every
allowed zeta lies in span{x,x^2}, C(e)=0 for all e, and D_e C=0. Nonzero w_R
cannot help; with the direct tangent above the same first-order stationary
example remains. Even with a richer probe, J_R U_R K can annihilate its useful
direction, query-residual alignment can vanish, or patient contributions in (7)
can cancel. A code can demonstrate only fitting-patient variation; useful
between-patient-only signal need not occur in centered within-patient C.

The earlier hidden scale law Y=S_p(a+b*x), S_p independent of H and other patients,
S in {1,3} equally likely, remains unresolved: the H-only conditional mean is
2(a+b*x), with irreducible squared error (a+b*x)^2. Few-patient shortcuts,
nontransferable relations, code noise, finite optimization, direct sufficiency and
extra total cost also remain. This repair removes one avoidable multiplicative
gradient obstruction; it cannot certify representation adequacy, transfer,
source invariance, a useful effect size or final mainline selection.

## 7. Read/provenance and stop receipt

Read full PMRIv003 lines 1-597 (307-447 recovered separately after tool truncation),
rootVJPv004 1-146, frozen model.py 1-506, training.py 1-366 and source intake 1-153.
Selected frozen relations.py 24-65,127-150,238-283,300-350 establish availability,
stable covariance and reference VJP; native_query training.py 120-130 establishes
the exact inherited regularizer. Read the ROOT exact-arithmetic receipt 1-27.
Companion JSON pins these exact local sources. Mandate/PLAN/principles, current
STATE/latest D258-D260 decisions, AGENTS, model policy, innovation/skill routing
and D260 registry ownership were read for authority. Global memory was used only
to locate live model-policy rules, not as current scientific evidence.

CNP's demonstration-conditioned learning principle and same-function limitation,
GenAR's molecularly conditioned computation and the earlier spatial retained-token
foundations retain their qualified credit in v003. No primary paper/code was
newly retrieved or independently reread here; this correction follows the inspected
PMRI graph and elementary chain rule. No novelty claim attaches to fan-in
initialization, covariance differentiation, Adam or residual subtraction.

ALLSTOP: only these two owned records were written. No new source edit/import,
compilation/test, constructed fit, scientific input/base weights, real fit/card,
server operation, helper, Git command, canonical/index edit or continuing process.
The 31 PASS evidence was read from its frozen receipt and was not rerun. ROOT owns
integration and any later NEW implementation; real validation stays grouped after
mechanism maturation. Exact final record hashes accompany completion.
