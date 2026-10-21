# A morphology-conditioned molecular subspace field for native response inversion

Record `NTRI-POSITIVE-20261021-002`; direct user D297; 2026-10-21.
Status: COMPLETE INTERNAL CONSTRUCTION, UNIMPLEMENTED, UNMEASURED, UNRELEASED.
Sole repository `C:/Users/fsy/Desktop/VirtualST_Methods`; sole hub V022
`01a159f5-d263-7541-b2f8-825bd1fd417f`. This worker owns only this MD and its
companion JSON. This option does not amend the running resource work, frozen
actual protocol, source, estimand or final scientific mainline.

## 1. Positive technical operation

The existing optimized NTRI already implements a substantive positive operation:
learn an H-conditioned, signed multi-region molecular-residual response; combine
the whole case's morphology through its regularized inverse; decode the result
into native captured-count corrections using a task-learned gene frame. Its
contribution subject is this estimator and complete learning computation.
Comparable designs and falsifiable questions are evidence for it. They are not
substitutes for the mathematical operation.

This packet completes ONE additional internal construction: **a morphology-
conditioned molecular subspace field, used inside both the response operator
and the native count decoder**. Each support retains K inferred coordinates,
but their gene direction can vary smoothly with the frozen H-only morphotype
inventory. A common D-dimensional molecular dictionary supplies a shared
coordinate system. The local frame enters the response's sender columns before
the whole-case inverse, so its learning changes both which molecular directions
are available locally and how all morphology observations determine them.

The useful capability is specific: represent context-dependent residual gene
relationships at the same local inverse dimension K, while jointly separating
their distributed morphology responses. For example, one local coordinate can
increase two genes together in one morphology context and increase one while
decreasing the other in another context. The current common K-frame cannot
represent both independent directions in its fully active readout regime.
This is a changed representation and inference operation, with an explicit
increase from K to D in the **global union** of admissible gene directions.
It is not a claim of equal total capacity, free extra rank or measured accuracy.

The construction is warranted as a complete constructive option from an actual
architectural restriction. No scientific failure of current NTRI has been
observed: the closed old actual invocation produced no returned predictor or
efficacy score during cold input cost failure. Current I/O, cache and guard
repairs enable execution; they do not justify biological or predictive claims.

## 2. Existing operation, recovered exactly

Full `model_construction_v001.md/json`, D276 biology and competition MD packets,
their root qualifications, current D297 principles/innovation guidance and
relevant current model/operator/learning source were read. D285's dated
UNIMPLEMENTED text is historical; the current optimized source exists. No source
was imported or executed in this task.

For case s and support i, the implemented molecular correction is

    z_s = Fsolve(A_s, Q_s, r_s, rho),
    A_s = Araw_s / nu_B,
    f_si = ReLU(d0_si + c_R V z_si),
    mu_si = d0_si + alpha (f_si-d0_si).                         (1)

Here `Fsolve` denotes the saved finite solver contract, not automatically the
exact root. Its exact-root reference is

    (A_s' Q_s A_s + rho I) z_s = A_s' Q_s r_s.                 (2)

`d0` is a private frozen full-gene direct artifact, including its selected image
tail. `V in St(G,K)` is task learned. The response observation r concatenates
fixed morphology channels and a bounded adapted image reader, then subtracts a
learned frozen-inventory/context background. Araw has signed self and directed
sender/recipient morphotype contractions. Its concatenated coefficient U lies
on a unit sphere. On each complete case,

    Q = Omega-Omega N(N' Omega N+gamma I)^-1 N' Omega,
    Q0 = I-N(I+N'N)^-1 N',
    nu_B^2 = sum_s tr(Araw_s' Q0_s Araw_s)/(P N_patient(s) K).  (3)

N has whole-case zero-or-unit nuisance columns; Omega repeats the bounded
mean-one relative channel weights. Positive rho/gamma, B-only c_B/s_Z/c_R and
saved final nu_B have the existing definitions. `c_R=c_B*s_Z`; the native loss
is divided by c_B squared. Training uses all B patient denominators and the
complete global scale derivative; C chooses only alpha after B freeze and all
C prediction sealing. New H uses the saved B unit, never query RNA/depth.

Exact static source observations:

* `ResidualPredictor.readout` uses `z @ self.V.T` for every support. V changes
  during learning but remains one common G-by-K frame across all cases.
* `raw_operator` and `scale` depend on U, fixed inventory/context and geometry;
  they currently do not depend on V.
* `native_backward` reverses complete case losses and then one all-B scale VJP;
  `_joint` retracts V and U after accumulating the old-state gradient.

Therefore (away from ReLU cutoff) all current residual corrections lie in one
common rank-K subspace. Spatial coefficients and a sophisticated inverse can
select coordinates inside that subspace, but cannot rotate its gene directions
with local morphology. ReLU can change output geometry when entries are cut off;
the rank argument explicitly concerns the pre-rectified correction or the fully
active regime. It is not an unconditional rank bound on the final clipped map.

## 3. Shared dictionary and smooth local molecular frames

Keep the same observed captured-count target, assay/support convention, B/C
roles and native weighted risk. Let `c_i in simplex(C)` be the existing frozen
H-only morphotype inventory. No RNA-derived type label or query teacher enters
it. Fix integers K<D<=G and R=D-K before any future fit. A minimal proposed
configuration is `D=min(2K,G)` when G>K; this is an internal option, not an edit
to the current K, panel or protocol. If G=K this extension is unavailable.

Learn a shared dictionary `W in St(G,D)` and C small chart matrices
`S_a in R^(R x K)` with `||S_a||_F<=beta`. Set beta=1 as this option's bounded
default; any other choice belongs to a future prospective configuration.

    S_i = sum_a c_ia S_a,
    E_i = [ I_K ; S_i ],
    R_i = (I_K+S_i' S_i)^(1/2),
    F_i = E_i R_i^-1,             V_i = W F_i.                (4)

Thus F_i'F_i=I_K and V_i'V_i=I_K. `R_i>=I`, and its largest eigenvalue is at
most sqrt(1+beta^2). The frame is defined for every simplex inventory, including
unseen mixtures of fitted morphotypes. Averaging S in a common chart avoids
cancellation of separately rotated or sign-flipped frames. Only K-by-K roots
and solves are needed. Repeated eigenvalues do not make the polar map singular.

All local subspaces remain within angle arctan(beta) of the anchor represented
by the first K columns of W. This is an explicit modeling restriction, useful
for sharing a finite number of patients. It can miss strongly separated states
or changes invisible to the frozen inventory. It supplies no biological naming
or uniqueness of the coordinates. W may rotate during task learning; the exact
joint W/S/U state defines the predictor.

The molecular field in shared coordinates is `u_i=F_i z_i in R^D`, and its
native pre-rectified correction is `delta_i=c_R W u_i`. The number of inferred
unknowns remains nK. The global correction union can have dimension D. Sharing
and heterogeneity are consequently explicit, rather than hidden in a claim
that a K-coordinate method has unchanged total expressive capacity.

## 4. Put the same frame inside the forward response

Define a signed raw response from the common molecular coordinate u_j to
receiver morphology, with the existing self/edge recipe but output width D:

    Braw_ij = 1[i=j] sum_a c_ia Uself[a]
       + 1[j->i] s(cbar) sum_abt c_ia c_jb k_ijt Uedge[a,b,t],
    s(cbar) = 1+.25 tanh(w_ctx' cbar+b_ctx),
    Araw_ij = Braw_ij F_j.                                    (5)

Uself has shape C-by-m-by-D and Uedge C-by-C-by-3-by-m-by-D; concatenate them
onto the same single Frobenius sphere convention. The graph, kernel directions,
geometry, whole-case nuisance normalization and background retain their declared
H-only recipes. Araw remains a sparse map from nK molecular coordinates to nm
morphology channels. F_j belongs to the **sender**, including its self block.

Use (3), now with this composite Araw, to define the all-B unit nu_B. It depends
on S and U/context; W does not enter because the response is represented in the
common orthonormal dictionary coordinates. Q0 and c remain fixed. Require the
same explicit positive-energy admission; no denominator clamp or seed retry.

The complete new forward operation is

    A_s = Braw_s diag(F_s1,...,F_sn) / nu_B,
    z_s = solve(A_s' Q_s A_s+rho I, A_s' Q_s r_s),
    f_si = ReLU(d0_si+c_R W F_si z_si),
    mu_si = d0_si+alpha(f_si-d0_si).                           (6)

One can view (6) as a regularized response inverse restricted to an H-conditioned
subspace at every support. The local chart changes both the forward response
columns and the gene readout. Altering a chart can therefore change the evidence
combination and the inferred coordinates throughout the coupled case. A decoder-
only morphotype mixture would not implement this operation.

This composition also handles local coordinate orientation coherently. For
orthogonal O_j, substituting F_j O_j, z_j'=O_j' z_j and hence Araw_ij O_j leaves
both reconstructed morphology and native correction unchanged; isotropic rho
preserves the exact-root objective. The all-B trace unit is also invariant to
this orthogonal block change. This is an algebraic property of the
composite operation. It does not say every such rotated frame is expressible
inside the bounded chart parameterization, or that biological factors become
identified. It does not assert rotation-equivalent finite PCG traces. Retain
the exact saved coordinates and finite arithmetic.

The original common-frame operation is contained as a special case: set all
S_a=0, set response coefficients on the last D-K coordinates to zero, and let
the first K columns of W equal the old V. Completing W orthonormally then gives
the old A, scale and count correction for the same other saved parameters.
This is a statement about the mathematical family, not a promise that a new
initialization/fitting schedule reproduces an already fitted predictor.

## 5. Concrete capability and internal repairs

Take G=D=2, K=1, W=I, and two H-distinguishable morphotypes. Let S_A=+1 and
S_B=-1, so `V_A=(1,1)'/sqrt(2)` and `V_B=(1,-1)'/sqrt(2)`. Native conditional
residuals `t_i V_A` and `t_i V_B`, with nonzero t in both contexts, have two
independent gene directions while each support requires only one coefficient.
Choose a positive d0 and bounded t so every count readout is strictly positive.
One fixed rank-one frame cannot represent both directions; (4) can exactly.

This is also compatible with a complete positive-ridge inverse, rather than
only an isolated decoder: take admitted self blocks Braw proportional to I and
zero edges, producing full-column-rank A after the global unit. For any such
H-only A/Q with `M=A'QA>0`, the response

    r=A(t+rho M^-1 t)

gives `(M+rho I)^-1 A'Qr=t`. This establishes existence of realizable positive-
ridge predictions in the extended computation. It does not establish that
actual H has these channels, that the bounded actual reader learns them, or
that finite training reaches this state. No constructed data were generated
or run. With Q and A fixed, the needed response is finite for positive M; near
singularity can make its required magnitude incompatible with the reader.

The local inverse dimension remains nK rather than nD. A direct global D-frame
predictor can represent these same corrections; it is not expressively beaten.
The distinctive useful tradeoff is conditional K-dimensional molecular fields
inside a shared D-dimensional gene dictionary, with whole-case response fusion.
Whether this restriction improves sample efficiency, prediction or computation
relative to a full-D inverse is an empirical question, not a claimed result.

Internal alternatives were completed and repaired as follows:

1. Independently learn one orthonormal V_a per morphotype, then average them.
   Opposite sign conventions can cancel identical subspaces. Equation (4)
   averages bounded charts about one common anchor and never loses column rank.
2. Use a varying decoder V_i but keep A's K columns independent of it. This is
   a valid contextual residual predictor but does not tie which local molecular
   directions generate the inferred morphology. Equation (5) changes both paths.
3. Expand every support to D coordinates. This is a complete full-D inverse and
   can be the better method when heterogeneity is not chart-aligned; the proposed
   rank-K field is a specific conditional restriction, not a universal upgrade.
4. Change F but detach it inside nu_B or A. That trains a different estimator
   from (6). The complete derivative below includes both dependencies, rather
   than interpreting a more convenient gradient as the same construction.

## 6. Complete learning procedure

Use the current patient-weighted observed native risk

    R_B(f)=sum_(s,i,g observed) (f_sig-Y_sig)^2 /
                                      (P D_patient(s) c_B^2). (7)

The population target is the weighted masked-risk projection under the declared
assay/support/selection law. It equals unconditional E[Y|H] only under the
already recorded observation assumptions. Zeros remain observations; absent
entries and patient denominators retain their original meanings.

**Stage A, common preparation and private reference.** Fit B panel/c_B/frozen
inventory and a full-gene direct d0 on its declared finite schedule; freeze all
of d0. Retain the current independent direct reference ownership and pixel paths.

**Stage B, initialize the local molecular field.** Let Eobs=(Y-d0)/c_B on observed
entries without patient residual-mean removal. Initialize W by the finite masked
rank-D residual factor recipe, using D as this NEW learner's declared width.
Initialize each S_a with one saved small, bounded, nonzero seed draw; no retries.
Then perform a declared finite alternating schedule on

    J_atlas = mean_p [ sum_(i,g observed in p)
                 (Eobs_ig-(W F_i t_i)_g)^2/D_p
                    + eta_axis sum_(i in p)||t_i||^2/N_p ]
              + eta_chart sum_a ||S_a||_F^2/C.                (8)

For fixed W/S, each teacher row is the unique masked ridge solution

    t_i=(V_i' M_i V_i+eta_axis D_p/N_p I)^-1 V_i' M_i Eobs_i.

Missing entries are gathered before arithmetic. Holding these optimal rows
fixed gives the profiled W/S first derivative; the finite alternating procedure
does not claim a joint optimum. Take one W tangent/QR step and one projected
S-ball step, then refresh row solutions. After the final W/S step refresh ALL
rows again. Fit `s_Z^2=sum_p sum_i ||t_i||^2/(P N_p K)`, normalize teachers by
s_Z, set c_R=c_B*s_Z and freeze these scalars. The same positive-scale rejection
applies. Initial D-factor work, every teacher solve and all atlas steps count.

Eta_axis, eta_chart, update counts/rates and seed belong to a future prospective
configuration; they are not inferred from outcomes. Eta_chart regularizes the
initializer only. Nonzero S initialization avoids forcing all additional frame
directions to wait for a symmetry-breaking native gradient, without guaranteeing
escape from stationary states. In-B residual teaching remains vulnerable to
baseline overfit; no crossfit or extra source data are silently introduced.

**Stage C, fixed-teacher response initializer.** Freeze W/S, normalized teachers,
r, Q0, context modulation and all image/background state. Update only U on
`sum_s ||r_s-(Araw_s/nu_B) Tteacher_s||_Q0^2/(P N_p m)`.
Differentiate the complete B scale. Do not shrink the observation, learn its
weight or adjust rho to reduce this initializer. Discard teacher arrays from
the model forward path afterward.

**Stage D, final task learning.** Minimize (7) through the complete H-only (6),
with d0, c_B/c_R/s_Z, inventory, geometry and Q0 frozen. Learn W, S, U, response
reader/tail/background, context and relative omega/gamma/rho. Native risk is
the terminal objective; (8) does not remain an unbounded auxiliary task.
Use the derivative and simultaneous update below. No teacher enters this path.

**Stage E, final B binding and C mixture.** Recompute nu_B from final S/U/context,
bind the full new state, seal all C d0/f before target arithmetic, fit the same
single scalar alpha, and export. There is no final B+C refit of the candidate.
The numerical finite-C checks remain necessary; finite-C gain is not a
new-patient guarantee. None of these stages was implemented or run here.

## 7. Derivatives and finite executable update

For the exact-root reference, with `K_s=A_s'Q_sA_s+rho I`, `K_s v_s=t_s` and
`e_s=r_s-A_s z_s`, the response adjoints retain

    G_As=Q_s e_s v_s'-Q_s A_s v_s z_s',
    bar_r=Q_s A_s v_s,  bar_Q=sym(A_s v_s e_s'),
    bar_rho=-v_s' z_s.                                      (9)

The first implementation, if selected, must use leaf adjoints from its actual
finite F solver, including the existing special zero-RHS convention, rather
than silently substitute (9). Both routes have the same outer chain rule.
Let `a_s=1/(P N_p K)`, `Cscale=sum_s <G_As,Araw_s>`. Then

    Graw_s=G_As/nu_B-a_s Q0_s Araw_s Cscale/nu_B^3.           (10)

This expression includes global scale dependence for U/context AND S. On each
allowed block, since Araw_ij=Braw_ij F_j,

    grad_Braw_ij=Graw_ij F_j',
    H_Fj,response=sum_i Braw_ij' Graw_ij.                     (11)

Only admitted self/edge blocks contribute to this contraction. Q0 Araw need not
be explicitly dense: reuse the complete nuisance sender-table formula on the
composite blocks, with the small nuisance solve. Duplicate edge blocks still
must be combined before squared norms. The existing K-width reference-energy
identity applies after composing Braw_ij F_j, not to Braw alone.

Let `ell_i=2 M_i(f_i-Y_i)/(P D_p c_B^2)` multiplied by the declared ReLU active
indicator. The decoder adds

    t_i = c_R F_i' W' ell_i,
    grad_W = c_R sum_i ell_i (F_i z_i)',
    H_Fi,decode = c_R W' ell_i z_i'.                          (12)

Combine H_F from (11) and (12) before differentiating (4). For E=[I;S],
R=(E'E)^(1/2), F=E R^-1, and H=partial L/partial F, solve the small Sylvester
equation

    R X+X R=sym(F' H R^-1),
    grad_E=H R^-1-2 E X,
    grad_S=the last Rdim rows of grad_E,
    grad_Sa=sum_i c_ia grad_Si.                               (13)

`Rdim=D-K` distinguishes the row count from the square-root matrix R. To derive
(13), use `R dR+dR R=d(E'E)` and `dF=dE R^-1-F dR R^-1`.
The Sylvester operator is invertible because every eigenvalue sum is >=2.
This gives a well-defined VJP even at repeated eigenvalues, avoiding a claim
that differentiating arbitrarily chosen eigenvectors is valid. All current
learned precision/background/image dependencies also receive their derivatives.

At one immutable old state, accumulate the complete gradient over B. Retract W
by tangent SGD and positive-diagonal-R QR, U by sphere tangent SGD/unit
normalization, and each S_a by Euclidean SGD followed by the Frobenius-ball
projection `T -> T min(1,beta/||T||_F)` with the zero case defined as T. W/U/S
have no Adam moments; Euclidean response/image/precision parameters use the
declared ordinary optimizer. All proposals commit together only after new
complete scale/risk/solver/finite-domain checks. Failure rolls back parameters,
optimizer, flags and RNG together. This is a finite learning algorithm, with no
monotone-risk or optimum guarantee.

The bounded-storage pass order is: B geometry/inventory/chart/energy prepass;
serial full-case solver plus gene-block native reversal, collecting decoder and
response S/W gradients and one scalar bar_nu; one all-B chart/response energy
VJP; one simultaneous proposal; fresh full-B finite verification. This extra
VJP still needs no backbone replay because c is frozen, but it now DOES require
chart recomputation and S derivatives. Existing independent-case F replay
coverage does not prove this new composite dependency.

## 8. H-only inference, state and computation

Persist W, every bounded S_a, K/D/beta/chart/root convention, U/context, the
complete response and private d0 image/head states, c_B/s_Z/c_R, saved nu_B,
relative omega/gamma/rho, alpha, original panel/order, frozen inventory/transform,
geometry/nuisance recipe, finite solver convention and B/C/source identities.
The nu binding must include **S and chart specification** as well as U/context
and B preparation. W also belongs to the joint predictor identity even though
it does not occur in the energy formula. No teacher, raw RNA, patient-specific
latent/nuisance coefficient, optimizer or target depth is deployed.

For a new complete H-only case: compute the original fixed inventory/graph and
nuisance statistics; build F_i from saved S; build Braw_ij F_j using the saved
global B unit; compute current d0/r from the lawful image paths; execute the
whole-case inverse; form u_i=F_i z_i; stream W gene blocks and the frozen d0
head into (6); only then select requested support/gene outputs. No chunk-local
frame fitting, query normalization or target RNA calibration is allowed.

The exact-root numerical error bound is unchanged:

    ||mu(z)-mu(z*)||_2 <= alpha c_R ||b-Kz||_2/rho,

because block-diag(WF_i) is an isometry and ReLU is 1-Lipschitz. It is numerical
error relative to the specified model, not a biological confidence interval.

The tradeoff is explicit. Parameters for W grow from GK to GD; chart parameters
add C(D-K)K; response coefficients grow with D/K. Building effective m-by-K
blocks costs a contraction through D per self/edge, plus the existing crossed
morphotype/kernel work. One can cache effective blocks with (n+E)mK storage,
or recompute them; both costs cannot be claimed away. PCG still acts on nK,
uses those m-by-K blocks and the same nuisance work. Chart construction costs
O(n(D-K)K^2+nK^3), with O(nDK) optional cache. Gene decoding uses u_i and costs
O(nDK+nGD), streamable by gene blocks. None of these formulas establishes an
actual wall-time or memory advantage, and raw assay/H preparation remains.

## 9. Original mechanisms carried into this construction

Evidence here reuses the selected original reading recorded in D276 and D285;
it does not upgrade those sources to a new full-paper/code audit. No new web
search was necessary for the stated construction. Links identify the originals,
while the exact recorded depth and version limits remain in the inherited files.

| Original operation, inherited evidence | Technical relation and precise proposed change |
|---|---|
| Mairal/Bach/Ponce, [Task-Driven Dictionary Learning](https://arxiv.org/html/1009.5358v2), DOI 10.1109/TPAMI.2011.156; D285 selected sections II/III/regression | Supervised dictionary/code learning and constrained dictionary updates are foundations. Here the admissible native residual subspace varies with H, and its frame is composed into both a signed multi-region response and native decoder; its training has the all-B scale dependency (10). No sparse-code theorem is transferred. |
| Adler/Oktem, [Learned Primal-Dual Reconstruction](https://arxiv.org/html/1707.06474); selected original equations/algorithm and D285 rereading | Learning the deployed inverse by target loss and differentiating forward/adjoint work are foundations. The present response is learned observational structure, with native count directions and no known physical CT operator. |
| [XFuse](https://doi.org/10.1038/s41587-021-01075-3), qualified original code c420abb; selected image/ST files | Shared morphology/expression latent generation and H-only inference are prior art. This option uses a discriminative native-risk estimator with a signed composite response Braw diag(F), local orthonormal subspaces and a positive quadratic inverse; it claims neither first inverse nor a validated generative law. |
| [Program-space Diffusion v1](https://arxiv.org/html/2608.14330v1), inherited sections 2.1-2.4/equations 1-9 | Fixed cNMF coordinates and conditional activation generation are prior art. Here an H-conditioned local molecular subspace changes the response columns and count readout jointly; global coordinated-gene representation itself is not new. |
| [GC-MoE v1](https://arxiv.org/html/2606.02424v1), inherited sections 3.1-3.2.5; [SciSt](https://doi.org/10.1093/bib/bbaf613), selected exact architecture Methods | Type-specific gene structure, morphotype routing, molecular prompts and neighborhood attention are prior art. This option uses no external scRNA teacher/type graph; its changed operation is local-frame-constrained whole-case response inversion, not the existence of context-specific gene programs. |

The biological bridge remains the qualified Pelka/Keren/Levental evidence:
composition and tissue context can accompany different molecular/architectural
relations. Equation (4) turns context dependence into a concrete predictive
gene-subspace operation. It does not identify cell types, causal signaling,
absolute molecules or intervention effects. No claim of priority over every
existing method is supported by this bounded inherited reading.

## 10. Limits, integration and stopped receipt

The current inverse may already be sufficient; this option has no measured
increment. The frozen inventory may fail to distinguish relevant contexts;
local molecular directions may vary too much for the shared chart; the learned
reader/inverse can be redundant with a direct contextual predictor; D capacity
can overfit a few patients; private d0 can leave poor in-B residual teachers;
ReLU can still create dead regions. Hidden capture scale and source shifts
remain unresolved. A narrower chart improves none of these automatically.

For a future selected implementation, the changed behavior is concentrated in
local-frame residual preparation, composite response/energy, complete S/W
gradient replay and an owned new state schema. The old source/schema and current
actual protocol remain frozen. Necessary mathematical checks would concern the
composite dense/sparse operator, chart VJP (including repeated eigenvalues),
complete all-B scale derivative and target-free persisted inference. These are
future computational checks, not the contribution or a new validation campaign.

The explanation most directly relevant to eventual evidence is explicit: a
full-D common-frame inverse and a same-dictionary/chart direct contextual
predictor can use the same gene capacity. They distinguish the usefulness of
conditional local subspaces and coupled inverse learning from simply adding
directions. Those comparisons do not select the scientific mainline or alter
ROOT's already prospective same-model resource/actual checks.

Actual actions: two new documentation artifacts only; read-only source/Git and
metadata inspection; no production/test/canonical/index edits, imports, AST,
compile, tests, fits, scientific arrays/pixels/weights, server/credentials,
installs, external messages, new agents or app chats. Document JSON parsing and
hashing are metadata verification only. Current model routing was read from
live policy; no hidden runtime identity or fallback is claimed. System memory
was used only to route the live-policy lookup, not for scientific facts.

ROOT may integrate this complete internal option into the sole plan at the
appropriate scientific frontier. Final estimand and scientific mainline remain
the user's. No efficacy, clinical benefit, novel-priority or readiness claim is
made. Terminal receipt after final byte/hash verification: **ALLSTOP**.
