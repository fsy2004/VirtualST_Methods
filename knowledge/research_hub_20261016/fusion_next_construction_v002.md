# Native quadratic mean projection after the first fused-native failure

2026-10-18 / PLAN8.01 / D238 / critical mathematical construction.
Status: COMPLETE_STOPPED; proposed next implementation, not a selected scientific
mainline or an efficacy/novelty result. Sole owner: /root/fusion_next_math. Only
this file and its JSON companion are owned. Root owns integration and scientific
release; METHODV014 owns any subsequently assigned implementation.

## 1. The changed mechanism

Use **positive quadratic atomic means with convex native-risk head projection**.
For fixed image features, replace the nonlinear softplus gene head by one PSD
matrix per gene. Native aggregation then acts on small image second-moment
matrices, and every gene head is fitted by a strongly convex raw-MSE problem.
Profile these heads before updating the shared image adapter. A fitting-only
reference is an optional extra feature coordinate inside the same PSD matrix;
its cross terms can increase or decrease a prediction while preserving positivity.

This construction changes the mean family, the observation computation and the
training estimator together. It is not a larger training cap, a new random seed,
another Adam setting, a relaunch of a closed source, or merely an analytic VJP for
the previous joint bound. PSD nonnegative-function models and variable projection
are established foundations; the proposed useful contribution is a task-specific
native estimator that learns morphology heterogeneity and reference corrections
with certified conditional head accuracy at finite cost. Its utility is unmeasured.

Selective A/B/C/D interpretation: A retains a nonnegative expected observed count
mean and changes its parameterization; B retains the exact declared native W;
C retains removable fitting-only reference information in a convex interaction;
D controls capacity by patient-grouped predictive risk and records head accuracy.
The lognormal auxiliary is omitted from the next mean-training objective. A later
conditional law may be fitted with the mean frozen, but would need its own useful
claim; it is not a hidden extra step in this algorithm.

### Actual starting evidence

The first fused card is closed with primary full/direct -7.8469795431%, reference/
direct -2.981608%, full/reference -4.526634%. All 27 fits were time-capped; final
direct/reference/full committed 31/19/8 updates and selected gamma 0/0/.1. Saved
final fitting raw-MSE reports 233.716641/249.070376/259.908645 use different
reference-dropout modes; all-reference final fitting MSE is unknown. These facts
do not establish that the mean family, references or H&E lack signal.

The source uses a 1536->32 tanh adapter, shared/gene-residual logits, softplus
atomic means, W aggregation, gated retrieval, and a Jensen-lowered joint bound.
Atomic per-gene differentiation and random reference-dropout make the finite
training trajectories and saved diagnostics unequal. Root's separate invented
shape profile localizes costs but supplies no new scientific observation.

Root's H-only geometry reconstruction reports exact saved-identity matches:
16 native fitting supports and 3600 positive W edges per fitting case, and 32
scoring supports/7200 positive edges per scoring case; row sums are approximately
one. This is an **image-bag average convention**, not physical captured area.
The general derivation below retains row masses a_i=sum_j W_ij without changing W.

## 2. Lawful inputs, positive means and native sufficient matrices

Within a fitting boundary T, j indexes image atoms, i original native supports,
g the boundary-defined gene panel, and p resolved patient groups. Keep masks
M_ig, observed zero counts, raw Y_ig, support IDs and patient aliases explicit.
No derived aggregates become new independent observations. Let d=32 initially,
using the same actual frozen final-patch-plus-context H basis as the failed micro:

    phi_j(theta) = [1 ; tanh(Theta h_j+b)/sqrt(d)] in R^(d+1).

The feature recipe/precision and seeded affine initialization are declared and
identical between matched new arms. This slice adapts the small affine adapter;
it does not claim pixel/backbone adaptation. The division by sqrt(d) bounds
||phi||^2 <= 2 and is part of the persisted model, not learned gene scaling.

For a direct model set z_jg=phi_j. For a reference model append one coordinate:

    z_jg^(r) = [phi_j ; r*v_jg],       r in {0,1}.
    m_jg^(r) = epsilon_m + z_jg^(r)^T Q_g z_jg^(r),   Q_g >=PSD 0.
    mu_ig^(r) = sum_j W_ij m_jg^(r)
              = epsilon_m*a_i + <S_ig^(r), Q_g>.
    S_ig^(r) = sum_j W_ij z_jg^(r) z_jg^(r)^T >=PSD 0.

Use epsilon_m=1e-8 as a declared positive floor. Q_g has raw-count-per-W-weight
units; no query RNA total, library size, posterior or RNA-derived image label is
an input. Positivity holds at **every future H/geometry input**, not only at fitted
supports. This is an algebraically valid positive computational field; no atom,
cell, physical-resolution or absolute-molecule truth follows.

For a reference model write Q_g=[[A_g,c_g],[c_g^T,d_g]]. Store/compute only

    C_i = sum_j W_ij phi_j phi_j^T,
    t_ig = sum_j W_ij phi_j v_jg,
    u_ig = sum_j W_ij v_jg^2.
    mu_ig^on = epsilon_m*a_i + <C_i,A_g> + 2*t_ig^T c_g + u_ig*d_g,
    mu_ig^off = epsilon_m*a_i + <C_i,A_g>.

C_i is shared across all genes. Reference coordinates require only t and u;
there is no need to store N*G complete PSD feature matrices. The reference
contribution 2*t^T*c+u*d may be signed. PSD couples it to A and d, so it cannot
make the complete mean negative. Disabling references sets the entire appended
coordinate to zero **before bank access**. The off predictor need not equal a
separately fitted direct model; report that distinction.

The useful morphology difference is explicit. With bar_phi_i=sum W*phi/a_i,

    C_i = a_i*(bar_phi_i bar_phi_i^T + Cov_Wi(phi)).

Thus the direct mean contains a_i*tr(A_g Cov_Wi(phi)) in addition to a squared
pooled-feature prediction. Equal pooled features can have distinct predicted
expression through within-support heterogeneity. This is not a claim that
heterogeneity explains the previous real failure; it defines a discriminable new
representation. Nonnegative A makes this covariance contribution nonnegative.

## 3. Reference coordinate: fixed retrieval, complete patient exclusion

Use only the fitting boundary's original native paired observations. Each bank
row k stores a fixed H-only key

    key_k = normalize(sum_j W_kj h_j / a_k),

the gene mask, patient/case/support IDs, and nonnegative count density Y_kg/a_k.
For a query belonging to fitting patient p, exclude **all** p rows before every
value-scale computation. For a new patient, the permitted bank is all T. A
boundary may be an inner-training set, so every inner fit rebuilds this state.

Using the permitted set U, let s_g^U be the patient-equal observed gene-density
mean, floored at 1e-6. Query keys are normalize(h_j). With fixed temperature
beta=sqrt(d), define

    w_jk = softmax_k(beta*query_key_j^T key_k), over k in U,
    r_jg = sum_k w_jk M_kg*(Y_kg/(a_k*s_g^U)) / sum_k w_jk M_kg,
    v_jg = sqrt(r_jg/(1+r_jg)).

Set v=0 where the denominator is zero or no permitted bank exists. The ratio is
nonnegative, dimensionless and bounded after this map; missing values never
enter arithmetic as NaN. Softmax/cosines use the frozen H basis and do not depend
on theta or Q in this slice. Therefore v can be cached once per fitting boundary
and permitted patient view. Do not inherit v001's learned key projection or its
gradient graph. Bank scaling uses only U, including inside each exclusion view.

This deliberately avoids an additional learned residual bank: PSD cross terms
and native-risk refitting already fit a signed reference adjustment. Building
cross-fitted residual targets would require exclusion from their nuisance fits as
well as bank rows; with three inner-training patients that extra nesting is both
expensive and weakly informed. It is an alternative, not an unimplemented claim
of this candidate. A reference can contain useful molecular shape or only patient
artifacts; patient-level predictive selection, not retrieval similarity, decides
its demonstrated value.

## 4. Complete objective, scales and common anchors

Let n_p=sum_{i in p,g} M_ig across all slides of patient p and P=|T|. Exclude any
patient with no observed entries by the predeclared data rule. For a reference
arm use a **deterministic** on/off working-risk mixture: pi_on=.8, pi_off=.2.
A direct arm has only pi_off=1. This replaces random per-step dropout; both modes
are always represented in the same objective and saved diagnostics. It is a
weighted prediction risk, not a duplicated likelihood.

For each observed row and mode k=(i,r), set

    a_kg = G*pi_r/(P*n_p),
    ytilde_kg = Y_ig - epsilon_m*a_i,
    A_g(Q)_k = <S_ig^(r),Q>.

The patient-equal mean objective is

    J(theta,Q) = (1/G) sum_g F_g(Q_g;theta)
                  + nu/(2*n_theta) ||theta-theta0||_F^2,
    F_g = .5 sum_k a_kg*(A_g(Q_g)_k-ytilde_kg)^2
          + rho_g/2 ||Q_g-Q0_g||_F^2 + <T_g,Q_g>,
    Q_g >=PSD 0,  rho_g>0.

Its data term is exactly half the declared patient-equal raw native MSE mixture.
Gene count scaling in a_kg only cancels the external 1/G; targets are not
standardized and the final score remains raw MSE. Record on, off and mixture
risks separately at each accepted state. rho is dimensionless; T has count units.

For each boundary compute q_g, the patient-equal observed mean of Y_ig/a_i,
using that boundary alone. Set Q0_g=q_g*e0*e0^T. This anchor represents the common
positive gene-density baseline epsilon_m+q_g, including the actual W scale.
It is immutable during the fit. To avoid shrinking the intercept through a
trace penalty, use

    T_g = tau_g*diag(0,1,...,1,kappa_ref),
    tau_g = c_trace*rho_g*(q_g+epsilon_anchor),
    epsilon_anchor=.01, c_trace=.1, kappa_ref=1 initially.

For a direct model omit the final reference entry. rho penalizes the intercept
toward q_g; the trace term acts on morphology/reference directions. Do not
silently substitute tau*trace(Q), a zero-centered ridge, or a B-factor penalty:
those are different estimators. A compact proposed first control menu has common
rho_g=rho in {1e-3,1e-2}, with fixed c_trace, nu and all other constants; root
must freeze the actual new card before fitting. nu=1e-3 is the source default,
not a claimed validated value. Record these constants and every selected control.

Initialize Q_init=Q0+epsilon_rank*(q_g+epsilon_anchor)*I, epsilon_rank=1e-6.
The same exact Q_init and theta0 are used for profiled and factorized controls.
This is a declared tiny positive initialization perturbation, not an exactly
constant initial field. Full rank matters for the B B^T control: zero columns of
B are invariant under ordinary gradient updates and would create a false solver
advantage. Profile the first head before taking an adapter gradient. Q=Q0 alone
would make the first adapter gradient zero; the first solved head can activate
morphology, and the shared full-rank initialization avoids an artificial dead start.

## 5. Literal convex head algorithm and conditional certificate

Fix theta, the masks, bank views, W and the control. Each F_g is strongly convex
with modulus rho_g on the PSD cone, so it has one minimizer. This statement is
conditional on the representation; it does not make the complete theta problem
convex or certify generalization. Use a batched/gene-streamed proximal-gradient
solver, with all matrix inner products over symmetric matrices in Frobenius norm.

Put the squared loss and anchored ridge in f_g; put <T_g,Q>+I_PSD in h_g:

    grad f_g(Q) = A_g^*[a_g*(A_g(Q)-ytilde_g)] + rho_g*(Q-Q0_g),
    A_g^*(b) = sum_k b_k*S_kg,
    L_g = sum_k a_kg*||S_kg||_F^2 + rho_g,
    Z = PSDplus(Q - (grad f_g(Q)+T_g)/L_g).

PSDplus symmetrizes its finite argument, diagonalizes it, replaces negative
eigenvalues by zero, and reconstructs the matrix. L_g is a safe upper bound for
the gradient Lipschitz constant. A tighter bound may be computed from the small
weighted operator Gram, but cannot be called an exact norm without checking it.
An equivalent split putting ridge in the prox gives

    Z = PSDplus((Q-t*A_g^*[a_g*(A_g(Q)-ytilde)]
                    +t*rho_g*Q0_g-t*T_g)/(1+t*rho_g)).

Either split is valid; do not mix the step/certificate formulas between them.
The first split is the normative minimal implementation. Fixed t=1/L gives
monotone objective descent in exact arithmetic. A proposed monotone FISTA
acceleration must restart to the ordinary step whenever its objective rises.
Acceleration is optional and must not obscure accepted-state reporting.

For the first split compute, at the **new** point Z,

    e_g = grad f_g(Z)-grad f_g(Q)+L_g*(Q-Z).

The proximal optimality condition gives e_g in partial F_g(Z). Strong convexity
then yields the computable conditional bound

    0 <= F_g(Z)-min F_g <= ||e_g||_F^2/(2*rho_g) = certificate_g.

Proof: strong convexity at Z lower-bounds F_g(Q*) by F_g(Z)+<e_g,Q*-Z>
+rho_g||Q*-Z||^2/2, whose last two terms are at least -||e_g||^2/(2*rho_g).
This certificate does not require an unconstrained stationary point or a fixed
PSD active set. Floating-point roundoff is reported as numerical accuracy, not
an exact interval arithmetic proof. Report min eigenvalue, primal objective,
certificate, normalizer and stopping status. A clock cap is not convergence.

Stop when mean_g certificate_g <= atol+rtol*max(1,initial_head_objective), or at
the prospectively fixed iteration/time limit. Source defaults atol=1e-8 and
rtol=1e-5 are mathematical-check defaults; runtime feasibility controls the
subsequent prospective finite card, never a post-outcome tolerance change. Commit
only fully evaluated finite states, with their diagnostics computed within the
same budget. On expiration return the latest accepted state and its saved bound.

### Independent primal-dual check (optional implementation, exact derivation)

For observed-mode rows only, all a_kg>0. Define

    C(alpha)=Q0-(A_g^*alpha+T_g)/rho_g,
    D_g(alpha)= -ytilde^T alpha -.5 sum_k alpha_k^2/a_kg
                 -.5*rho_g*||PSDplus(C(alpha))||_F^2
                 +.5*rho_g*||Q0||_F^2.

Every finite alpha is dual feasible; D_g is a lower bound on min F_g. It follows
by conjugating the weighted quadratic and completing the square of the PSD
regularizer. The primal minimizer associated with alpha is PSDplus(C(alpha)).
Taking alpha=a_g*(A_g(Q)-ytilde) supplies the gap F_g(Q)-D_g(alpha)>=0.
The nonnegative gap is another conditional head certificate, with
||Q-Q*||_F <= sqrt(2*gap/rho_g). It can be used to cross-check the residual
certificate on tiny constructed cases; it is not necessary to run a second
scientific optimizer or to compute an expensive post-cap diagnostic.

## 6. Profiled adapter fitting, including PSD boundaries

Let V(theta)=min_Q J(theta,Q). rho>0 gives a unique conditional Q*(theta).
For continuously differentiable S(theta), the value derivative is

    grad_theta V = partial_theta J(theta,Q*(theta)).

This is the constrained value/envelope identity: a fixed feasible set and unique
minimizer suffice here. It does **not** require differentiating Q* through an
eigendecomposition, does not require an interior PSD solution, and is not the
unconstrained least-squares residual-Jacobian formula from classical VarPro.
For an approximate head, the same partial gradient is approximate; label its
head certificate. Vanishing head gap controls Q error by strong convexity, but
does not alone bound the adapter gradient without derivative-size assumptions.

There is a direct efficient cotangent. Let e_igr=mu_igr-Y_ig and partition each
Q as above. With the a weights in section 4,

    B_i = (1/G) sum_g sum_r a_igr*e_igr*A_g,
    d_ig = (2/G)*a_ig,on*e_ig,on*c_g,
    grad_phi_j J = 2 sum_i W_ij B_i phi_j
                    + sum_i,g W_ij v_jg*d_ig.

Add the adapter anchor derivative and backpropagate this one J-by-(d+1)
cotangent through phi(theta). Direct arms omit the second term. Process the
reference sum in gene chunks; do not construct J*G*d graphs. Compare this exact
partial derivative to ordinary autograd/finite differences in constructed tests.

A complete finite outer algorithm is:

1. Validate immutable W/H/identity/masks once at the boundary; build its legal
   reference views and cache v. Initialize theta, anchors and full-rank Q.
2. At current theta compile C,t,u and solve the convex head to its declared
   tolerance or head sub-budget; save primal value and certificate
   Delta=(1/G)*sum_g certificate_g, using the certificate for each actual saved Q.
3. Form the partial adapter gradient at that head. If its norm is zero, report
   stationarity of this checked block or the head-accuracy limitation; do not
   manufacture a random wake-up after seeing outcomes.
4. Propose theta'=theta-eta*g, with a predeclared bounded backtracking list.
   Recompile statistics and warm-start/re-solve the head at theta'. Every trial
   solve, rejected proposal and feature pass is charged.
5. Let U_new be the candidate full primal value, L_old=U_old-Delta_old the old
   lower bound on V, and c_A in (0,1) a fixed Armijo coefficient. Accept only if

       U_new <= L_old - c_A*eta*||g||^2.

   This certifies descent of the **profiled regularized mixture objective** even
   with approximate heads. It does not certify pure raw-MSE monotonicity or held
   risk improvement. If the old bound is too loose, a fixed, prebudgeted head
   refinement is allowed; otherwise return a truthful head-limited stall.
6. Commit theta, Q and all on/off/mixture/certificate diagnostics atomically.
   Stop on the outer step limit, bounded line-search failure or clock cap.

Suggested source defaults: initial eta=1, halving backtracking, at most 6 trials,
c_A=1e-4, at most one head refinement before a head-limited stall. These are
finite algorithm defaults for construction, not an approved real-run card.
Model/head/time limits and control menu are frozen together by root before real
outcomes. No unbounded inner solve or post-deadline full forward is licensed.

## 7. Patient-risk selection, deployment and stored state

For each small predeclared rho control, leave out one entire fitting patient.
Rebuild the panel, mean anchors, all molecular scales and all reference views
inside the remaining training patients, fit the finite algorithm, then predict
the excluded patient using H/W and that training state. Its RNA is used only to
score patient-equal raw MSE. Selection uses the **on-mode** deployment risk for
reference arms and off/direct risk for direct arms, not the mixture training loss.
Average patients equally, use a deterministic index tie-break, then rebuild/refit
on all permitted fitting patients. Cache sharing across controls is allowed only
for identical boundaries and immutable H/W/reference transforms, with cost charged
once; fitted states from one boundary cannot silently serve another.

An exported mean predictor stores theta, each PSD Q_g, epsilon_m, feature scaling,
panel/order, support convention, bank keys/positive values/masks/exclusion scales
and IDs, selected control, feature/source/config identities and exact finite-fit
status/certificate. The training-only anchors, immutable theta0, solver histories
and optional continuation state belong in the training receipt; they are not
additional query information. Q can be stored in symmetric full form or an exact
eigenfactor with all retained numerical eigenvalues and reconstruction tolerance;
silently truncating its rank changes the model.

Deployment computes H, phi, the permitted reference view if enabled, and C/t/u;
it returns epsilon_m*a+<S,Q>. No posterior, target RNA, target totals, per-query
fit or optimizer is called. One may compute Wm explicitly as an equivalence
check on invented inputs; normal native prediction need not materialize J*G.
Omitting reference state must take the declared no-bank path, not reconstruct a
bank from the new patient's RNA. Optional field queries remain computational
extrapolations without fine-scale truth.

## 8. Finite cost and strong comparisons

For fixed theta, head iterations touch O(N*d^2 + N*G*d + G*d^2) retained
statistics/state, not J*G neural graphs. Each batched PSD step costs roughly
O(N*G*d^2 + G*d^3), independent of atom count after moment compilation. Compiling
moments costs O(nnz(W)*d^2 + nnz(W)*G*d) for an enabled reference; adapter passes
also cost O(J*D*d). Reference retrieval/cache and all moment passes are charged.
These are operation counts, not measured wall-time promises. With d=32 the
direct/full matrices have sizes 33/34; they are not 1536-square PSD matrices.

Same-information direct control: the current strong positive softplus native MIL
with the same frozen 1536 H, panel, W, patient splits, observed raw loss and finite
fitting opportunity. If its implementation is repaired for redundant validation,
label the new comparator source and preserve the old result. The closed old card
is never retried. A next prospective card may execute a frozen comparator once
as part of a new comparison; root fixes its identity before results.

Essential mechanism control: **the identical new PSD forward family**, initialized
from the same full-rank Q_init, but parameterized Q_g=B_g B_g^T with square B_g
(full attainable rank), fitted by ordinary joint BP of B and theta. Evaluate
regularizers on Q, not B. Both algorithms use the same efficient C/t/u forward
statistics, reference caches, precision and selection opportunity. A deliberately
slow atomic BP implementation would confound operator compilation with solver
behavior. The PSD control can be nonconvex in B, despite its complete PSD range.

An independently fitted PSD direct/off model isolates reference utility. The
full model's off prediction is a fallback diagnostic and cannot replace that
comparison. A pooled-feature quadratic control replacing C_i by
a_i*bar_phi_i*bar_phi_i^T diagnoses the within-support covariance contribution on
constructed data; it is not automatically another real-data arm.

The smallest complete real comparison for all proposed attributions is four
arms: fixed softplus direct primary; PSD direct/profile; PSD reference/profile;
identical PSD reference/full-rank BP. Fix the primary and its success screen
prospectively. If finite resources require three arms, start with the direct PSD
candidate and identical direct PSD BP, alongside the primary softplus direct;
defer reference utility rather than claim it from a missing comparison. Do not
change comparator/score after observing results. Root, not this packet, freezes
the exact new card/caps/arm list. These same eight HER2ST cases remain adaptive.

## 9. Smallest implementation and discriminator

Proposed NEW package: src/virtualst/native_psd_v001/. Root has reserved the
generic psd_solver.py and its focused checks; METHOD's eventual scope must
exclude root-owned files. Other minimal modules: model.py (positive forward and
bank switch), moments.py (C/t/u and cotangent), training.py (profile/selection),
and strict persistence/adapter integration. Reuse inspected geometry/H-only
contracts instead of altering fused_native_v001. No new decoder/backbone, dataset,
genes, rank search, fine-scale target or real job is part of this helper's work.

Necessary constructed checks before one new finite scientific card:

1. Tiny unequal and overlapping W, multiple genes and missing entries: Wm equals
   trace(SQ), means stay positive, masks retain zeros, empty rows fail, reference
   disable never touches a poison bank, and reloaded H-only predictions agree.
2. A fixed-phi tiny convex problem with an interior and a PSD-boundary solution:
   head objective agrees with an independently solved low-dimensional reference;
   primal-dual gap and residual certificate bound observed objective error. Check
   anchored intercept and general T, not only tau*I. No model fit on real data.
3. Analytic native moment/adapter cotangent versus autograd and finite differences;
   profiled value differences with sufficiently accurate head solutions, including
   a case at the PSD boundary. Approximate-head qualification is tested explicitly.
4. Two bags with the same pooled phi and different within-bag covariance. A
   declared positive quadratic expected-count teacher distinguishes them. Check
   learnability and same-forward factor control, not recovery of arbitrary Q.
   Also include a teacher outside the quadratic family so the limitation is visible.
5. One real-shape invented bounded runtime/persistence roundtrip, recording moment
   compilation, reference cache, head iterations/eigensolves, adapter passes,
   rejected trials, certificates and peak memory. Deadline returns the last
   complete state; no cap-expired diagnostic pass. This is an engineering test.

Then the new frozen finite real card records all per-patient native raw risks,
absolute MSE, relative effect, each on/off risk, head gaps, adapter progress,
selected control and all fitting costs. A conditional head gap that is small
with poor held prediction shifts attention toward representation/regularization/
transfer; a large gap leaves optimization uncertain. A better head fit with worse
held MSE is direct evidence against equating optimization with useful learning.

## 10. Losing regimes and what the replacement does not erase

- With few patients, each gene's PSD matrix can fit training morphology or
  capture artifacts. Trace/anchor shrinkage and patient selection may still be
  insufficient; four fitting patients cannot establish stable transfer.
- If expression depends on higher-order/local arrangements not expressed by
  the fixed tokens and quadratic feature moments, the conditional solver can be
  accurate while the family is wrong. No universal-approximation theorem for a
  universal kernel transfers to this finite 32-feature tanh adapter.
- Within-support covariance also responds to stain/context artifacts. Its extra
  representational capacity is a mechanism to test, not guaranteed biology.
- A reference with wrong tissue/capture/source conditions can harm all held
  patients. PSD positivity cannot protect predictive accuracy. Exact exclusion
  prevents a specific information leak; it does not remove domain shift.
- Small rho makes the conditional problem weakly conditioned and the certificate
  conservative; PSD eigendecompositions and repeated profiling can themselves
  dominate the cap. That is an observable computational failure, not permission
  to extend a closed budget.
- Adapter optimization remains nonconvex. The robust line-search test may stall
  because a head bound is loose, the step is poor or the representation is locally
  unhelpful. Record these causes separately; no global full-model optimum follows.
- This replaces the earlier working-count/profile-cone learner as well as the
  failed softplus fusion head: the new raw-MSE convex PSD block has signed
  cross-feature terms, observable native moment statistics and a conditional
  certificate. Earlier positive-mixture/profile, source-query, precision and
  fusion results remain immutable. Its constants are proposed before new outcomes;
  no historical failure is reclassified as this method's result.

## 11. Original sources and actual depth

1. U. Marteau-Ferey, F. Bach, A. Rudi, *Non-parametric Models for Non-negative
   Functions*, NeurIPS 2020. Original official paper:
   https://papers.nips.cc/paper_files/paper/2020/file/968b15768f3d19770471e9436d97913c-Paper.pdf
   Read original sections 2-3.1 (definitions, PSD model, convexity, spectral
   regularization, finite formulation and dual; printed pp2-6) and the start of
   section 4 (universality assumptions). Its PSD nonnegative-function and dual
   foundations directly changed this construction. The native linear observation
   functional, missing/patient weights, gene anchors, fully gated extra coordinate
   and native moment cotangent above are task-specific derivations. No appendix
   proof, paper-code reproduction or empirical result is claimed here.
2. D. P. O'Leary and B. W. Rust, *Variable Projection for Nonlinear Least Squares
   Problems*, original author manuscript:
   https://www.cs.umd.edu/~oleary/software/varpro/varpro.pdf
   Read sections 1-2.3 and the boundary of 2.4 (printed pp2-8): separability,
   constrained linear block, QR/SVD guidance and full residual Jacobian. This
   motivates eliminating the head block. Its unconstrained Jacobian formula is
   not applied to a PSD active set; our constrained value-gradient and certificate
   are derived above. No convergence or wall-time guarantee is borrowed.

Szabo et al. distribution-regression official abstract was screened while
considering a clipped/kernel mean alternative. It did not supply the selected
mechanism and no theorem from it is used. Bloop/PCGrad were mentioned by root;
this candidate implements neither gradient-surgery method and makes no novelty
claim for preserving a primary gradient. The original fusion theory remains the
source for the old joint law; that law is not silently reinterpreted here.

## 12. Scope and completion receipt

This helper read only task instructions, relevant local text/source and primary
webpages; wrote only its two owned construction files. No Git command, real
dataset/feature/fitted-model/weight access, local/server numerical test, model fitting,
server command, scientific invocation, remote write or subagent creation occurred.
Source-reading pins and the final Markdown digest are in the JSON companion.
Verification is symbolic derivation plus scoped file/JSON readback and hashing.
Root's source implementation and the separate saved-diagnosis worker are distinct
work; their results are not claimed by this packet. COMPLETE_STOPPED.
