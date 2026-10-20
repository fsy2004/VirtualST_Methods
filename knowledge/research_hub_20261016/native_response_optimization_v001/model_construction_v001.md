# Residual-native response learning with a fixed scale convention

Record `NTRI-OPT-20261020-001`; D285; 2026-10-20. Status: complete internal
mathematical construction, UNIMPLEMENTED and UNMEASURED. Sole repository
`C:/Users/fsy/Desktop/VirtualST_Methods`; sole plan PLAN13.1. This worker owns
only this file and its companion JSON. Root owns integration/source release,
canonical records, indices and Git. Requested critical route gpt-6-astra/ultra
is configuration, not independent runtime attestation.

## 1. Result and bounded recommendation

Advance one optimized member of the native tissue-response family. It predicts
the same expected observed native captured counts from H&E and lawful geometry.
Keep the signed source-region to receiver-morphology operator and whole-case
inverse, but align its molecular coordinates, observation scale and learning
allocation with the residual prediction task it actually performs:

1. Fit and freeze a complete full-gene direct predictor `d0`. The inverse then
   learns an explicit residual improvement over that fixed reference.
2. Initialize molecular axes from `Y-d0`, and update their orthonormal frame by
   the final native prediction risk. Raw within-patient RNA variance no longer
   permanently determines which genes the correction may change. A frozen
   B residual-coordinate scale aligns the count and morphology units.
3. Normalize nuisance **columns on the complete case**; remove the avoidable
   dependence of nuisance shrinkage on the number of otherwise identical
   supports. Retain a finite nuisance ridge, not a hard biological projection.
4. Give the learned response one B-reference energy unit. Use the same saved
   unit for every new case; differentiate its complete B dependence in training.
   Relative response precision has fixed mean one. Ridge strength is therefore
   expressed relative to a declared response scale.
5. Initialize only the response operator against a frozen response/teacher
   pair. Then learn the complete H-only inverse by native count risk. The
   initializer cannot improve its score by shrinking its observation or weight.

These are coupled estimator/representation/learning changes, not a larger rank,
more steps or a new seed. Residual learning, task-driven dictionaries, normalized
parameterizations, nuisance profiling and Tikhonov inversion are established
foundations. The proposed own-family contribution is their task-specific use
to learn a transferable distributed native-count residual response. Prediction
benefit and novelty priority remain unestablished. Final mainline remains the
user's; this record completes a concrete candidate for ordinary implementation.

## 2. Recovered facts and what they imply

The full mandate and current plan were recovered separately; truncated plan
output was recovered in bounded parts. Live AGENTS, principles, STATE, HANDOFF,
model policy and D285 registry were read. D276 biology/math and competition
records plus root qualifications, D282 full-slide construction, actual v002
model/operator/solver/training/preprocessing/observations/geometry, and D284
stream source/intake were inspected. Exact static input pins are in the JSON.
No source was imported, parsed as Python AST, compiled, tested or fitted.

| ID | Actual source fact | Deduction, not a measured failure |
|---|---|---|
| S-AXIS | `preprocessing._axis_fit` fixes an orthonormal V from patient-centered raw counts; `training._residual_teachers` instead uses patient-centered residuals after direct warmup. | The fixed correction subspace can miss a predictable residual direction even with a perfect inverse. |
| S-INIT | The initializer trains reader, background, A, omega and gamma through `e'Qe`; lambda is absent. Its extra block penalty is positive. | Its score can fall by changing the quantity being reconstructed or its precision, without improving count prediction. No claim that the actual finite initialization did collapse. |
| S-NUISANCE | N repeats m channel constants and three stain columns without whole-case norm scaling; gamma is one bounded scalar. | A constant morphology mode receives stronger shrinkage as support count increases, at fixed coefficients. |
| S-JOINT | Direct and reader share adaptive image weights; direct remains trainable while the extra direct-risk coefficient decays to zero. | Direct/correction can reallocate or cancel prediction. The direction learned by the inverse is not anchored to the original direct residual after warmup. |
| S-LEARNER | Fixed channels are a seeded projection of standardized frozen descriptors; the learned reader is bounded tanh. A depends on frozen inventory/global summary/geometry. | Fixed channels prevent arbitrary complete observation collapse in general, but do not prove informativeness or independence. The reader can still make the inverse redundant. |
| S-CONTEXT | The global summary is frozen-inventory mean; the graph has directed, row-normalized distance/x/y kernels. | It is global H context, not an observed cell-interaction graph or an adaptive full-slide molecular context. |
| S-F | D284 implements CPU inverse/direct F replay. V is still frozen preparation state; case-local gradient accumulation assumes no learned all-B normalization. | The new V and B scale require new model/state/replay contracts. Existing 52 contracts cannot be relabeled as evidence for them. |

### 2.1 Actual initial parameter scale

Source defaults are `m=8,K=2,C_m=3`; raw self/edge coefficients are sampled
uniformly in `[-.05,.05]` then tanh-transformed. `omega_raw=0` gives omega=5.05.
`lambda_raw=-3` maps to approximately **0.4752113**, not 0.001, and `gamma_raw=0`
maps to **5.0005**. Lambda does not receive an initializer task gradient.

For a theoretical ensemble of those independent initial coefficient draws,
`v_U=E[tanh(U)^2]=1-tanh(.05)/.05`, approximately `0.0008325008`.
Conditional on a fixed inventory and graph, ignoring profiling gives the exact
self contribution per latent-coordinate column:

    E[diag(A_self' Omega A_self)_(i,k)]
      = 5.05 * 8 * v_U * sum_a c_ia^2.

It ranges from about 0.01121 for uniform three-category inventory to 0.03363
for one-hot inventory: approximately 0.0236 to 0.0708 times initial lambda.
For nonself terms, conditional on context scale `s_c`, the corresponding mean
column energy is the average of

    5.05 * 8 * v_U * s_c^2
      * sum_(i<-j) ||c_i||^2 ||c_j||^2 sum_l k_ijl^2

over sender j. The actual kernels satisfy
`sum_l k_ijl^2 = w_ij^2(1+dx_ij^2+dy_ij^2) <= 2 w_ij^2`;
`s_c<=1.25` and receiver weights sum to one. Thus the **mean** initial diagonal
energy has an ensemble upper bound about 0.13874 before profiling, about
0.292 times lambda. Q<=Omega only reduces that energy. Uniform inventory and
several neighbors generally give a smaller ensemble mean.

These are formula deductions, not evaluations of seed41, a real inventory or
an actual spectrum. A few eigenvalues can exceed the mean substantially; no
claim that all modes are ridge dominated or that gradients vanish follows.
Reader/background magnitude and finite training can change correction size.
Correcting an initial logit alone would be an ordinary initialization repair.

### 2.2 The relevant gauges

With `Q(Omega,gamma)`, simultaneous `Omega->t Omega, gamma->t gamma` gives
`Q->tQ`. Also scaling lambda by t preserves the exact inverse. For fixed Q,
`A->aA, r->a r, lambda->a^2 lambda` preserves z. Source tanh/bounds/fixed
channels limit these transformations, so they are not unrestricted exact
symmetries of every source parameter. They nevertheless show why separately
interpreting a learned coefficient norm, precision or raw lambda as information
strength is unjustified. Fixed V removes some latent decoder scale freedom,
but not these observation/regularization tradeoffs.

## 3. Biological meaning, estimand and information boundary

Retain the D276 hypothesis: molecular differences can associate with distributed,
signed responses in tissue architecture across local and neighboring regions.
Morphotype-dependent recipient and source coefficients represent this statistical
association; they are not measured ligand/receptor effects. Pelka, Keren and
Levental evidence is inherited at the selected reading depth recorded in D276.
No new biological experiment or stronger causal interpretation is introduced.

The optimized model asks which remaining native-count directions after a
complete direct image estimate are predictable through that response structure.
Residuals can contain composition, count noise, capture and model error. They
are not true intracellular states. V remains an inspectable numerical gene
frame, now task learned, and has no universal biological coordinate identity.

For patient p with all cases s, let
`D_p=sum_(s in p,i,g) M_sig` and `P=#B patients`. The trained objective is

    R_B(mu) = sum_(s,i,g observed) (mu_sig-Y_sig)^2 /
                                      (P D_patient(s) c_B^2).       (1)

The raw reporting score restores c_B squared. Under arbitrary missingness and
weights this is the weighted masked-risk projection, with population optimum
`E[w M Y|H]/E[w M|H]` where defined; equality to unconditional `E[Y|H]` needs
the observation assumptions in the root intake. Preserve observed zeros,
unknown patient/source identities, original assay axes and frozen held roster.
No empty held case is silently removed.

B alone fits panel, scalar c_B, image/inventory transforms, d0, residual frame/scale,
operator, reader and all calibration constants below. C only chooses one scalar
alpha after the B model and all C predictions are sealed; no final F refit.
Independent full-F direct can use B+C under the common original B panel set.
No target RNA/depth/calibration, teacher, target-derived compartment or source-ID
embedding enters deployment. All coordinates/supports/quality selection must
be H-only or explicitly declared benchmark selection conditions.

## 4. Complete optimized estimator

### 4.1 Frozen reference predictor and task coordinates

Fit `d0_g(H)=softplus(W0_g h0(H)+b0_g)` by (1) for a finite prospective warm
schedule with a full-gene direct head and the same lawful image/context inputs
as the direct controls. Freeze **all** its weights, selected image tail, flags,
preparation and input recipe. After this boundary it has no gradients or Adam
moments in the response learner. It is an owned prediction artifact.

Initialize V in `St(G,K)={V:V'V=I}` from masked patient-balanced residuals
`E_sig=(Y_sig-d0_sig)/c_B`, with the same finite row-ridge/QR factor-learning
foundation as v002 but **without patient residual-mean removal**. This deliberate
change permits systematic H-predictable gene-mean corrections. It does not
remove source effects. An initial factor objective is

    mean_p [sum_(s,i,g observed in p)(E_sig-(z_si V')_g)^2 / D_p
            + eta_axis sum_(s,i in p)||z_si||^2 / N_p].            (2)

Use masked row ridge `eta_axis D_p/N_p`, a finite V gradient/retraction schedule
and saved actual values, not a claim of optimum. During final learning V is a
model parameter updated by (1), rather than immutable preprocessing state.
`c_B` remains the original scalar and V always has orthonormal columns. Rank
need not increase.

After the last axis update, recompute the masked row-ridge teachers Zteacher
under that actual final initial V; do not retain a preceding iteration's stale
Z. Define one frozen B-only coordinate scale

    s_Z^2 = sum_p sum_(s,i in p)||Zteacher_si||^2 /
                                         (P N_p K),              (2a)
    Tteacher=Zteacher/s_Z,           c_R=c_B*s_Z.

Require `s_Z>=1e-8` under this dimensionless convention and a finite positive
c_R. Otherwise this response fit returns `INCOMPLETE_RESIDUAL_SCALE`, with
the already fitted direct artifact separately available; it does not return
a completed inverse or silently add warmup/crossfit/data. This explicit unit
prevents the common small-warm-residual versus O(1) morphology mismatch.
During response learning s_Z and c_R stay frozen even as V changes. They add
one fitted scalar, no network, target-patient information or adaptive
post-result tuning. The native loss remains divided by **c_B squared**, never
by c_R squared. Independent residual controls receive the same statistic
construction inside their own fitting boundary.

The no-centering choice is for residual prediction, not a new assumption of
cross-source comparability. Source transfer and mean versus contrast error are
separate evaluation obligations. There is no out-of-patient teacher claim:
d0 and (2) use B. If d0 overfits B, these residuals can understate generalization
error; Section 8 retains this failure rather than hiding an extra crossfit.

### 4.2 H response and signed operator

Reuse the declared fixed morphology inventory and full-case graph. A separate
response image tail starts from an owned copy of the frozen d0 selected tail,
then adapts. Let a_i contain its weighted retained local tokens and the original
frozen context CLS. Use the actual source response family

    r_i = [F_i, tanh(Wr2 tanh(Wr1 a_i+br1)+br2)]
            - background(c_i,cbar).

F, inventory, stain and cbar retain the original frozen B-only definitions. The
background/readers may train in the final native-risk stage; they are all fixed
in the initializer. Keeping the fixed block anchors an observation convention,
but does not guarantee absence of cancellation or learned-reader shortcuts.

Replace elementwise tanh coefficient boxes by a single Euclidean unit sphere
for the concatenated self/edge coefficient tensor U: `||U||_F=1`.
The actual signed contraction is otherwise unchanged:

    A_si^raw = self(i=s) sum_a c_sa U_self[a]
       + nonself(i->s) s(cbar) sum_abt c_sa c_ib k_sit U_edge[a,b,t],
    s(cbar)=1+.25 tanh(w_ctx' cbar+b_ctx).                       (3)

The sphere removes an unused raw global radial degree of freedom; self/edge
relative magnitudes and signs remain free. Every element is bounded by one.
No sign, symmetry, physical diffusion or molecule conservation is imposed.
A global latent orthogonal rotation is allowed by this coefficient sphere,
but the learned V/A decomposition still has rotation ambiguity; save its exact
joint numerical state and make no factor-identification claim.

### 4.3 Whole-case nuisance units and relative precision

Let Nraw be the current `m+3` nuisance columns (channel constants and repeated
stain summaries). On the complete case, set

    N[:,a] = Nraw[:,a] / ||Nraw[:,a]||_2  if the norm is nonzero;
             0                         otherwise.              (4)

Evaluate the norm with a stable scaled sum of squares; zero is an exact declared
branch. N is H-only, fixed throughout adaptive updates, and computed before any
output subset or image chunk. It is not independently rebuilt per component.
Do not claim invariance to a general rotation/change of nuisance span: column
normalization fixes units but retains possible collinearity and nonorthogonality.

Set `ell_j=(log 2)*tanh(v_j)` and
`omega_j=m exp(ell_j)/sum_l exp(ell_l)`. Thus mean channel precision is exactly
one in real arithmetic; entries are bounded between 1/4 and 4, with a tighter
dimension-specific range. The actual initialized omega is one. Retain
`gamma in [.1,10]`, initially exactly one via its inverse logistic map, and

    Q_s = Omega - Omega N (N' Omega N+gamma I)^-1 N' Omega.      (5)

These are relative predictive weights and a nuisance penalty, not estimated
physical noise. During the initializer omega=1 and gamma=1 are fixed. During
native learning they may change through (5). Since N has at most q unit columns,
`||N||_2^2<=q`; the reference metric below has eigenvalues at least `1/(1+q)`.
No near-hard projection is inferred from a large support roster alone.

### 4.4 One fitted response unit, with no query renormalization

Define fixed reference `Q0_s=I-N_s(N_s'N_s+I)^-1 N_s'`, using (4).
It is independent of learned omega/gamma and of r. Let
`a_s=1/(P N_patient(s) K)` and compute from **every complete B case**

    e_B(U,w_ctx,b_ctx)=sum_s a_s tr((A_s^raw)' Q0_s A_s^raw),
    nu_B=sqrt(e_B),           A_s=A_s^raw/nu_B.                 (6)

The admissible model requires `nu_B>=1e-8` in the declared dimensionless
coefficient convention; nonfinite, negative-beyond-roundoff or too-small energy
is an incomplete proposed state, never silently clamped/inflated. Initial
construction uses the same finite named random coefficient draw, then its sphere
normalization; if the actual B inventory gives inadequate energy, stop this fit
with its evidence. Do not secretly retry seeds or substitute an operator.

This normalization removes a **single common coefficient gain** while preserving
relative self/edge, channel, molecular-direction, tissue and case amplitudes.
It is invariant to positive global rescaling of all raw coefficients away from
the admission boundary, before the sphere convention. It is not invariant to
arbitrary column transforms, and does not attempt to erase H-dependent gains.

Only B determines the unit. At final B freeze recompute and bind nu_B to the
final U/context/B-preparation identity. Export this scalar. New H uses that
saved scalar; it never recomputes an all-new-slide or per-column normalization.
Replacing (6) by `mean(block^2)` or `trace(A' Omega A)` would be a different
normalization because the profiled nuisance term is material.

### 4.5 Native inverse and calibrated prediction

Use a dimensionless ridge `rho in [.01,10]`, initially exactly one:

    K_s=A_s' Q_s A_s+rho I,
    z_s=solve(K_s,A_s' Q_s r_s),
    f_sig=ReLU(d0_sig+c_R (z_si V')_g),
    mu_sig=d0_sig+alpha(f_sig-d0_sig).                          (7)

Train f at alpha=1 by (1). There is no direct curriculum because d0 is fixed,
and no response reconstruction term remains in the terminal objective.
The exact linear system is SPD with `K_s>=rho I`. Positive count predictions
need not be integers. No latent posterior, true cell state or causal response
is identified.

For a fresh primal residual b-Kz, the exact-arithmetic bound relative to the
stated root is `||z-z*||<=||b-Kz||/rho` and
`||mu(z)-mu(z*)||<=alpha*c_R*||b-Kz||/rho`, since `||V||_2=1`.
This uses c_R at readout and preserves c_B in the loss denominator. The bound
is numerical model-solve error, not biological uncertainty or a whole-gradient
certificate; finite arithmetic and D282's adjoint/primal qualifications remain.

The finite-C scalar and exact deployed arithmetic remain the accepted recipe:
seal d0 and f for all C cases; accumulate patient-weighted
`a=sum w(f-d0)(Y-d0), b=sum w(f-d0)^2`; clip a/b to [0,1] or choose zero for
zero b/no usable C; perform the declared saved-float rechecks. This only
minimizes aggregate finite-C risk. It offers no unseen-patient nonharm guarantee.

## 5. Learning schedule, exact derivatives and finite updates

### 5.1 Warmup and initializer cannot trade away the task

The finite algorithm is:

1. Fit common B panel/scalar and frozen image inventory; fit full d0; freeze it.
2. Fit initial V and residual row teachers from (2); refresh teachers at that
   final V, fit s_Z by (2a), and use Tteacher=Zteacher/s_Z. Persist teachers
   only in a fitting workspace. Record their actual residual magnitude and
   rank, without calling fitted residuals independent targets.
3. Freeze V, response reader/background/image tail, r0 and Q0. Initialize only
   U in (3) by the complete B objective
   `sum_s ||r0_s-(Araw_s/nu_B) Tteacher_s||^2_Q0 /(P N_p m)`.
   Context modulation is fixed at its initial state in this stage. U has the
   sphere constraint; no fake coefficient penalty proportional to the fixed
   mean normalized energy is added. Nu_B and its derivative are still global.
   Lambda/rho, omega and gamma have **no initializer gradients**.
4. Discard the teacher from the model forward path. Optimize (1),(3)-(7)
   jointly over response image/readers/background, U/context, relative precision,
   rho/gamma and V, with d0 frozen. The terminal target is the deployed
   H-only inverse before scalar C mixing.
5. Freeze B, bind final nu_B and joint state, seal C predictions, select alpha,
   export and reload the complete H-only artifact. No final B+C response refit.

This initializer is a working cross-modal warm start. Normalized teacher RMS
and response energy do not imply arbitrary r0 can be exactly reconstructed:
response channels, rank, morphology association and the ridge still constrain
the problem. It can be poor because RNA residuals are noisy or the fixed initial
response does not contain their signal. There is no asserted exact initializer
fit, calibrated inverse or optimum. A no-teacher start is an independent
mechanism control, not an
automatic second run or permission to discard an unfavorable initial fit.

### 5.2 F first, with a complete all-B scale derivative

Use the frozen v002 solver's **F finite arithmetic** as the first source contract,
including its small-nonzero-RHS early stop and qualified exact-zero-RHS custom
adjoint. The new A/Q/rho inputs change the estimator; source reuse does not
claim F is the exact inverse derivative. Its finite unroll storage remains
iteration dependent. All-RHS implicit I is separately optional future source;
D282's primal/adjoint/dKz qualifications continue to apply.

For explaining the exact root, with `K v=t`, `e=r-Az`, the response adjoints are

    G_A = Qe v' - QAv z',    bar_r=QAv,
    bar_Q=sym(Av e'),        bar_rho=-v'z.                      (8)

The actual first implementation obtains corresponding leaf adjoints from F.
In both contracts the chain rule through (6) is essential. With
`G_s=partial L/partial A_s` from each complete case,

    C_scale=sum_s <G_s,A_s^raw>,
    bar_nu=-C_scale/nu_B^2,
    partial L/partial A_s^raw
       =G_s/nu_B - a_s Q0_s A_s^raw * C_scale/nu_B^3.           (9)

Q0 is fixed, so the second term cannot be mistaken for a gradient of learned
precision. Native Q gradients still update omega/gamma through (5). Equation
(9) also applies to the initializer's finite objective with its own G_s.
No case-local stop-gradient or running-average nu is equivalent.

An exact low-storage replay at one immutable parameter snapshot needs:

* A geometry/inventory-only B prepass computing the complete e_B and nu_B.
* Serial case F/image/gene reversal with nu as a shared independent leaf:
  accumulate all ordinary model gradients and one scalar `bar_nu`.
* A second geometry/operator-only B pass reversing
  `bar_nu * sqrt(sum_s a_s trace(Araw_s' Q0_s Araw_s))`.
  It adds the second term of (9) without another image-backbone pass.
* Only after **all** those terms exist may one optimizer transaction commit.

No image dependence of A is introduced here: its inventory/context remain
frozen H features. If a future A uses adaptive image features, this second pass
would additionally require their replay/VJP and cannot reuse the stated cost.

### 5.3 Exact profiled energy without dense A or Q

Let reference `R0=I+N'N`, and `B_j=sum_i N_i' Araw_ij` of shape q by K,
including the self and every admitted nonself block for sender j. Then

    trace(Araw' Q0 Araw)
       = sum_(i,j allowed) ||Araw_ij||_F^2
          - trace(R0^-1 sum_j B_j B_j').                       (10)

The graph has unique receiver/sender blocks and self is separate. If future
geometry admits duplicate blocks, combine them **before** the squared norm;
summing their squared norms would miss cross terms. Morphotype/kernel
contractions likewise happen before squaring.

Store B_j in n*q*K entries or use a sorted sender/block traversal; R0 is q by q.
Only contractions, a q by q factorization and solves are needed. The derivative
on any allowed block is `2[Q0 Araw]_ij`, obtainable as
`2(Araw_ij-N_i R0^-1 B_j)`. Charge the N/block contractions and the extra B
passes. The subtraction in (10) needs a cancellation check and stable reductions.
Q0's explicit lower bound limits its real-arithmetic cancellation ratio by q+1.
An alternate nonnegative mathematical identity is
`||Araw-N H||_F^2+||H||_F^2`, `H=R0^-1 N'Araw`, accumulated with sparse/block
terms and small Grams only if its actual arithmetic/storage is specified; an
expanded small-Gram evaluation may reintroduce cancellation. It is not a
promised stable implementation or a license to hide dense Nm by NK work.
A tiny negative floating result is not proof of no information. Fail an
unresolved finite energy check rather than silently replace the normalization.

### 5.4 Learn the molecular frame, without ambiguous QR/moment semantics

For one gene block, `g_sig=2M_sig(f_sig-Y_sig)/(P D_p c_B^2)` and
`a_sig=1{d0_sig+c_R(z_si V')_g>0}` with the declared zero ReLU derivative.
Accumulate

    t_si=c_R sum_g a_sig g_sig V_g,
    G_V[g,:]=c_R sum_(s,i) a_sig g_sig z_si.                    (11)

There is no gradient to d0, its hidden representation or its selected tail.
Native gene blocking must now retain the full G by K V gradient; it remains
small relative to the full gene head. The response reader/image receives the
complete bar_r from F and any background paths, once.

Use an explicitly finite mixed optimizer, not unproved manifold Adam:
ordinary AdamW only for Euclidean response/image/precision/context parameters;
plain projected gradient for U and V. At the common old state,

    T_V=G_V-V sym(V'G_V);  Vtrial=qf_posdiag(V-eta_V T_V),
    T_U=G_U-U <U,G_U>;    Utrial=(U-eta_U T_U)/||U-eta_U T_U||.  (12)

`qf_posdiag` uses QR with positive R diagonal; it does not use a
largest-loading sign switch or column permutation. Validate rank and
orthonormality after finite arithmetic. U/V have no Adam moments and no hidden
moment transport. Euclidean parameters use their complete old-state gradients.
Snapshot all parameters, optimizer/RNG/flags, and old nu bindings; apply one
simultaneous proposal; recompute nu and the complete native objective; require
admissibility, finite outputs, complete solver/replay and time/resource bounds.
Otherwise roll back every component. This is not a monotone-risk or optimum
guarantee. Step counts/rates/caps are prospective finite execution parameters,
not selected on C or held outcomes.

## 6. Deployment and whole-slide resource contract

The saved state has its own schema. It contains panel/order/c_B/s_Z/c_R, frozen
observation transforms, the original reference selected tail, frozen direct
selected tail/head, adaptive response selected tail/reader/background, learned
V, U/context, relative omega/gamma/rho, **final saved nu_B**, alpha, geometry,
nuisance norm recipe, exact F solver conventions, base/source identities and
B/C ancestry digests. Initial V is provenance; final V is model state. Do not
place final V back into v002 `ResponsePreparation.V` or forge its identity.

No residual teacher, B numeric assay, optimizer, learned patient offset or query
RNA is exported. Nuisance coefficients and inverse z are recomputed from the
new complete H-only case. Normalize N on the complete query case but use the
saved B nu. Compute all context/graph/observations before output subsets. If
alpha=0 after valid C selection, a saved explicitly direct deployment leaf can
skip inverse work; a failed inverse is never silently replaced by that leaf.

Frozen direct predictions need not be cached as n by G. Cache its compact
hidden h0[n,w] and stream d0 gene blocks from the frozen head. During response
fitting d0's image tail need not remain on the accelerator. At cold preparation
and deployment, reference, direct and response tail roles can be loaded and
run **serially** with distinct typed ownership and source/prefix leases.
No illegal sharing of existing owner-bound caches or parameter storage is
assumed. One common frozen base identity does not by itself prove shared-cache
compatibility; any optimized dual binding needs its own contract. Serial
factories, weight reads, extra tail evaluations and h0 storage are charged.

Compared with D282/D284, additional mandatory work/storage includes:

| Item | Exact planning term or limitation |
|---|---|
| Frozen baseline compact cache | 8*n*w bytes plus full G*w direct-head parameters; target-free and state/image-bound |
| Learned V | 8*G*K for V and another for its gradient/proposal; no Adam moments |
| Reference-scale energy | n*q*K working entries, q*q factors/Grams; O((n+E)*m*q*K) contraction work before reuse, not E-only |
| Full-B dependency | One energy prepass and one scale-gradient pass per update, plus proposal/finalization recomputation |
| Complete nuisance norms | q full-case reductions, before any chunks/subsets; q=m+3 |
| Frozen direct versus response images | Separate selected-tail values; reference and direct cold passes plus response training passes, no claimed free extra encoder |
| F solver | Retains its finite iteration graph and live zero-RHS adjoint reports; no constant-memory claim |
| Outputs and assays | Original assay/streamed preparation and 8*n*G per sealed arm remain; the new model does not remove these costs |

Cold preparation, actual WSI/RGB codec, eco/adapters and device feasibility are
owned by the separate D285 scope. Their current source-only design is not
execution evidence. Enforce complete rosters and finite CPU/accelerator/disk
plans; do not reduce supports, panel, comparisons or steps after an opaque load
fails. A CPU metadata inventory cannot establish a real image fit's feasibility.

The intended clinical research use remains retrospective native-scale molecular
region characterization from existing H&E, evaluated with independent measured
spatial truth. Patient-specific hidden capture scale, finer-than-native truth,
clinical decisions and therapeutic response remain outside established evidence.

## 7. Internal alternatives, counterexamples and repairs

**C-AXIS: useful low-variance residual outside the fixed span.** Let G=2,K=1,
`Y=(mu1+x,mu2+epsilon*z)` and x have much larger within-patient variance than
epsilon*z. If `d0=(mu1+x,mu2)`, a raw-variance axis e1 cannot correct gene2,
even with oracle inverse coordinates. A residual axis e2 can. Initialize (2)
and permit the native gradient (11) to move V. This proves a representation
restriction of a particular fixed axis, not that real data have this structure.
Rare useful directions can still be missed at rank K; no rank increase is
automatically authorized by the counterexample.

**C-ROSTER: nuisance shrinkage changes with homogeneous tissue extent.** For
`A=aI_n`, `r=r0*1_n`, one nuisance constant, Omega=omega I, the old constant-mode
precision is `q_n=omega*gamma/(omega*n+gamma)` and
`z_i=a q_n r0/(a^2 q_n+lambda)`. At fixed a/r0/penalties it tends to zero as
n grows. With (4), `q=omega*gamma/(omega+gamma)` is independent of n.
This is a change to an avoidable scale convention, not proof that every
support-roster change should be invariant: new H, graph or tissue composition
can legitimately change predictions. Correlated constant/stain columns retain
their actual coupled Q; this scalar argument cannot replace that calculation.

**C-INIT: smaller precision is not better residual fit.** In a scalar nuisance
case `q=omega*gamma/(omega*nuisance^2+gamma)`. Lowering q reduces
`q(r-a z_teacher)^2` at unchanged residual. A learned r may also reduce its own
scale. Freeze r/Q/V and update only U in the initializer. Native risk then
determines whether any initialization is useful. Lambda was absent originally;
do not invent a lambda initialization benefit.

**C-LOCAL-NORM: amplitude contains legitimate information.** Suppose identical
operator shapes have cases `A(H1)=a A0`, `A(H2)=b A0`, with different a,b and
equal r. Per-case normalization makes both A identical and destroys a
potentially predictive amplitude distinction. Per-column normalization can
likewise erase molecular-direction response gains. One B scalar in (6)
preserves a/b and relative columns. Its use is a selected statistical convention,
not an assertion that raw response gain has a physical unit.

**C-DETACH: all-B normalization silently changes case gradients.** Two B cases
with different A have a common nu; a loss from case1 changes the gradient of
case2's raw operator through nu. Detaching nu or differentiating a local copy
omits (9). The prepass/shared-scalar/replay algorithm repairs this exact issue.
No existing D284 per-case equivalence proves the new global dependency.

**C-NEARZERO: divide-by-small-energy is not a repair.** Unit-norm coefficient U
can still yield zero A on a B inventory through cancellations/unobserved
morphotypes. Do not normalize that state with a tiny denominator and claim
information. The explicit nu admission bound and complete proposal rollback
keep the model finite; they narrow admissible fits. Initial rejection is a
retained failure, not an invitation to seed search.

**C-UNITS: a good direct fit leaves much smaller count residuals.** With raw
`(Y-d0)/c_B` coordinate magnitude epsilon but morphology r0 of order one,
unit-energy A and rho=1 need not produce epsilon-scale z. Operator-only
initialization cannot freely change that global gain. Equation (2a) scales
teachers to a declared coordinate unit and restores the original residual
amplitude only in c_R at count readout. It reduces this initialization unit
mismatch; it does not guarantee r0 and teacher directions are related or make
the initializer exactly solvable. Near-zero s_Z is retained as an incomplete
residual fit, not falsely described as a completed inverse fallback.

**C-BASE: a frozen residual reference can be the wrong learning allocation.**
If d0 memorizes B, residual training can vanish although held prediction is
poor. No H-only architecture can discover that from zero B residual alone.
The finite warm schedule and patient/source held assessment remain necessary;
this construction does not assert warmup prevents memorization. No hidden
patient-crossfit is added. A later genuine crossfit would refit panel/transforms
within its required boundaries or explicitly disclaim independent nuisance
ancestry, charge all extra fits, and be a NEW learner.

Freezing d0 can also inhibit beneficial shared representation refinement and
adds one selected image-tail role. A jointly trained v002 or independently
trained direct/context model may therefore win. This is a substantive tradeoff,
not a universal correction theorem. The fixed reference makes what the inverse
learns and what alpha switches off explicit; evidence must justify its cost.

**C-ROTATION/BOOTSTRAP:** V is task learned and may rotate with U; fixed saved
coordinates, orthonormality and joint persistence do not identify biology.
At a zero latent/readout gradient, V need not move toward a missing direction;
the residual initialization helps the specified axis example but supplies no
general escape-from-stationarity guarantee. Equation (12) avoids sign jumps
and invented Adam transport, not nonconvex optimization.

**C-RELU:** if all relevant observed pre-ReLU values are negative, the native
task gradient through those outputs is zero even when the inverse solves
accurately. A small positive d0 for low-count genes does not prevent a negative
correction from causing this. The constrained initializer, s_Z scaling and
rho=1 provide no theorem avoiding a dead active set. Preserve the exact
zero subgradient and record observed active/cutoff counts, correction magnitude
and gradient norms by patient; do not silently introduce a leaky head, altered
loss or changed initialization after seeing it. This is a genuine losing
optimization regime, not evidence of absent H signal or a successful optimum.

**C-SHORTCUT:** the learned reader could already predict the residual, with the
inverse functioning as a costly readout. A matched residual direct/backprojection
and graph control must be independently learned with the same fixed observation
and image opportunity. A native-risk gain alone is insufficient to assign it
to biological distributed inversion.

**C-SOURCE/HIDDEN-SCALE:** uncentered residual axes can learn staining/capture
shortcuts. H-identical cases with different invisible capture factors cannot
be individually recovered. Column-normalized nuisance retains rather than
identifies nuisance-aligned biology. Source-conservative groups, native mean
and spatial-contrast errors, and no target-depth correction remain decisive.

An alternative retaining joint direct learning with a persistent direct loss is
implementable but still permits direct/response reallocation and adds a new
task-weight choice. A prior-centered latent inverse adds a learned local prior
but can become another residual direct path. Neither is selected for this
first optimized mechanism. All-B patient-excluded operator fitting is also
possible, but adds different fitting boundaries and nested costs; it is not
smuggled into the present training or called completed cross-patient learning.

## 8. Independent comparisons and smallest decisive checks

The smallest substantive explanations are:

* **Independent full-F strong native direct:** common B panel, B+C fitting,
  same input/encoder opportunity; primary comparator chosen prospectively.
* **Independent same-B direct:** same warm inputs/budget opportunity; do not
  count the inverse's saved d0 checkpoint as an independently fitted control.
* **Independent same-B residual graph direct:** fit its own full-gene baseline,
  freeze it, and learn a residual contextual/eco predictor with the same
  initial residual frame, permitted frame adaptation, response observations,
  geometry and response-tail opportunity. It receives every extra teacher or
  fitted statistic used by the inverse. Separate optimizer/state and full cost.
* **Residual direct/backprojection restriction when needed:** isolates learned
  frame/extra residual read from the repeated response solve. It is independently
  fitted, not an untrained branch toggled only at evaluation.

A finite initial group should include the first three comparisons with the
optimized inverse; add the last only when the live mechanism question requires
it and resources permit. Exact matched widths/parameter counts, pretraining
resources and work allocations belong to the prospective protocol. Equal step
counts alone are not equal optimization opportunity. Current four-arm runner
cannot silently relabel its old B_eco or direct modes as these new learners.

Before science, implement only checks that resolve the changed computation:

1. Independent small dense Q/A/K versus block trace (10), F solve and derivative;
   include collinear/zero nuisance columns, no edges and combined duplicate
   block negative reference. Demonstrate the C-ROSTER formula with complete
   identical homogeneous constructions, while changed-H controls may differ.
2. Independent all-B differentiable graph versus serial replay for every active
   parameter, including (9), V, U, context, relative omega/gamma/rho and reader/
   image; unequal cases sharing patient denominators. A deliberately detached
   nu reference must disagree in a nonzero cross-case example.
3. Fixed-r/Q initializer derivatives and parameter membership: rho/precision,
   reader/background/image/V/d0 are unchanged; U changes only through its
   sphere update. Original initializer scaling counterexample stays distinct
   from a new empirical claim.
4. Residual-axis analytic construction with a fixed incorrect raw axis and a
   useful residual axis. Check representability and output, not a disguised
   benchmark on data generated solely to favor the complete method.
5. One invented full learner transaction: warm/freeze/axis/init/native update/
   global scale replay/C seal/export/new-H reload and output subset; all frozen
   baseline bytes remain unchanged; V orthonormal and U unit norm; s_Z/c_R
   are fitted only once from refreshed B teachers; late scale/
   solver/replay failures roll back every parameter and optimizer state.

The fifth is a computational workflow, not real scientific validation. Reuse
old unchanged geometry/solver facts through exact source pins; do not rerun
52 or69 settled contracts wholesale. Required independent real results remain
unmeasured. Once mechanism/source/resource obligations mature, the root may
prepare one finite grouped minimal real comparison under D285, locally if
actual complete inputs/resources suffice; otherwise report the concrete server
task before starting it. This worker executes neither route.

## 9. Exact smallest NEW source frontier and completion state

Proposed package `src/virtualst/native_response_optimized_v001/`, exactly seven
production files, after root registers ownership:

| File | Required owned behavior |
|---|---|
| `__init__.py` | Closed public model/fit/export/load API and schema identity |
| `contracts.py` | Own config, staged memberships, frozen-direct/frame/nu state, finite F mode, full-B transaction and resource declarations |
| `preparation.py` | B-only panel/observation composition, d0 freeze receipt, residual (2) axes/refreshed teachers and (2a) scale, complete-case nuisance norms; compose the separately owned cold assay/provider boundary |
| `operator.py` | Sphere coefficients, original signed contractions, exact reference-energy (10), scale binding and energy VJP; import unchanged inspected geometry/solver foundations only |
| `model.py` | Separate frozen direct/response roles, learned V, normalized A, relative Q/rho, actual (7), compact response features; no stale v002 preparation mutation |
| `learning.py` | Complete stages, all-B scale prepass/adjoint replay, (11)-(12), full patient denominators and atomic finite transaction; independently learned residual/direct controls |
| `persistence.py` | Strict preflight/own schema, final nu/V joint state, serial role reconstruction and complete H-only deployment/gene streaming |

The existing v002 F solver is an exact pinned dependency; no new solver file is
required for this first mechanism. Existing stream regions/prefix can only be
composed through a typed adapter that respects their exact model/owner guards;
its learning function is not directly reusable because it insists on the
frozen v002 class/V and lacks (9). If the cold/provider design requires another
adapter file, root must record it explicitly rather than claim seven implemented
files from a proposal. The study runner needs a NEW schema/arm contract after
the learners exist; old source/results remain frozen.

No source implementation, run queue, fitted model, efficacy result, clinical
readiness or final-mainline selection is produced by this packet.

## 10. Original-source credit and evidence depth

The inherited D276 primary biological/competition record is reused without
upgrading its reading depth. XFuse already provides shared morphology/RNA
latent generation and H-only inference; SciSt uses molecular prototypes to
change image decoding; contextual and program-based predictors are established.
These facts constrain any later novelty statement.

The retrieved earlier `MFREF_TDL` record identifies Mairal, Bach and Ponce,
*Task-Driven Dictionary Learning*, TPAMI 2012,
DOI [10.1109/TPAMI.2011.156](https://doi.org/10.1109/TPAMI.2011.156).
This task reread the primary [arXiv v2](https://arxiv.org/html/1009.5358v2),
Sections II, III-A/B and regression III-C1: supervised loss through learned
dictionary codes and norm constraints are prior foundations. Its sparse-code
smoothness assumptions/theorems do not automatically transfer to masked,
dependent native counts or this finite F solver.

The original [Adler and Oktem v3](https://arxiv.org/html/1707.06474),
Sections I-A/B through III-B and equations1-8/Algorithm2 were reread.
End-to-end reconstruction loss and forward/adjoint operations are established;
their known CT operator differs from our learned observational A. No CT
performance or physical-operator theorem is inherited. D282's selected original
DEQ reading supplies the separate implicit-derivative reference; no new I
implementation or stronger derivative claim is made here.

All new improvements above are mathematical constructions/deductions or
proposed benefits. No new scientific measurements support them. Only these two
documents were written; no scientific arrays, model weights, WSI/CUDA,
imports/AST/compile/tests/fits, server/credential access, installs/downloaded
paper files, Git actions, canonical/index/global-memory changes or app chats.
Primary web pages were read and internal registered messages were sent.

Terminal receipt: COMPLETE_STOPPED / ALLSTOP after final document pinning.
