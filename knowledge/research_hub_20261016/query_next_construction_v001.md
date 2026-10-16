# Learn the endpoint experiment and its reconstruction weights

2026-10-17. One forward construction for hub
`01a1464b-be4d-7c22-9887-e7928c04f1bf`, under D186/D191. Status: complete
mathematical/algorithm specification; **not implemented, fitted, measured, or
selected as the final mainline**. Sole constructor write scope: this file and
its same-stem receipt. No real numerical payload, fit, source/test/canonical
edit, install, Git action, or message to another chat was performed.

The proposed object is an H-conditioned **joint endpoint experiment and query
estimator**. It learns which four native endpoints to observe AND the weights
with which their observable edge values reconstruct the fixed query. A learned
matrix of edge second moments supplies the task loss; an explicit finite convex
optimization produces the acquisition distribution and estimator together.
This is a substantial next computation beyond a fixed geometry packet with a
linear correction. Its usefulness remains an empirical question.

## 1. Starting evidence and the precise correction

The old H-only pair-outer candidate lost to calibration and additive controls
in all four adaptive evaluation sources. Its source-equal MSE was239.59955
versus114.61143 and162.08654. It remains stopped. The later sparse-assisted
config `4ba3ed3265a68d712552d1b531e5e303edd7c4561b33dda8668bc05645fa6263`
ran once: five fitted objects/six components/four closed solves/zero optimizer
updates completed, but E1 sparse prediction took316.6279944s against300s and
the process exited1 at405.9174316s. Predictions were not persisted or scored.
There is no new efficacy result. The run/archive are immutable. Runtime repair
is separate from this scientific construction. Live sources: DECISIONS D190-191,
`manifests/query_sampling_development_20261017.json`, and the hub's read-only
verification. The cumulative ledger is8real invocations/40fitting objects/
1540AdamW+100Armijo+16Frank-Wolfe; previous adverse results remain.

The accepted sparse method chooses its endpoint law by geometry. Training
learns a contrast helper for that fixed law. Yet its actual risk is
`tr(C_design M_residual(H))`, not `tr(C_design)`: two tissues with identical
geometry can have different high-variance edges and different cross-edge
dependence. Geometry-only packets cannot respond to that difference. This is
an explicit modeling restriction, not a newly observed failure of the unscored
run. The correction changes both the experiment and the reconstruction weights
using a learned, H-only second-moment prediction before any target RNA.

The smallest serious instance uses **b=0**. H learns where joint edge values
are uncertain/redundant rather than another absolute query-mean head. This
isolates the new acquisition computation and avoids estimating residual moments
from the same in-sample fitted helper. The general equations allow a frozen
helper later, but no such extra iteration is part of this instance.

## 2. Same target, explicit assisted information

Preserve the current six genes, unit weights, original integer4x4 tiles,
origin0, internal cardinal edges, occupied/unavailable ROI bank and denominator.
Let E contain N distinct undirected edges, n be its active-vertex count, and

    A_i = Y_i,CXCL9 + Y_i,CXCL10,
    B_i = Y_i,CD3D + Y_i,CD3E + Y_i,CD8A + Y_i,CD8B,
    t_e = (A_i B_j + A_j B_i)/2,  e={i,j},
    u = 1_N/N,   T = u' t,   B = min(4,n).

T is the same realized captured-count query, in count-squared units. Its MSE
is count-fourth. This is not a capture-free interaction or physical contact.
Different count-noise or latent-intensity estimands require another declaration.

Training uses the existing lawful paired H/count source groups; all fitting
and learned normalization remain inside B1/C1/D1. Deployment receives H, retained
catalogue/query geometry, frozen learned state and six counts at exactly B
chosen active native endpoints. No target total, target molecular normalization,
full target count matrix or target-RNA policy update enters inference. A1 remains
CD3E-unavailable; unexpected missing active rows fail the unchanged population.
No endpoint/edge is imputed as an observed zero. Isolated catalogue vertices may
remain H context but are never assay/padding choices. All eligible incomplete
geometries remain; there is no complete-tile-only selection.

The retrospective public-ST experiment spends6B scalar entries per hypothetical
acquisition. Exact enumeration of many acquisitions can cumulatively expose a
whole field inside an isolated simulator; this does not establish a physical
four-site assay or a measured laboratory cost. H-only development remains open,
and the user retains the final capability/mainline choice.

## 3. A joint design variable that makes inference lawful

For n>B enumerate each distinct S subset of active vertices with |S|=B and
at least one observable query edge. Write J_S={e in E: endpoints(e) subset S}.
Sets with J_S empty are excluded by geometry, before RNA. Every original edge
appears in some J_S; sampling B endpoints around that edge proves feasibility.

Assign nonnegative probability mass q_Se to each admissible pair (S,e), subject
to one constraint per ORIGINAL edge:

    q_Se >= 0,     q_Se=0 if e not in J_S,
    sum_(S:e in J_S) q_Se = u_e.
    p_S = sum_(e in J_S) q_Se,
    a_Se = q_Se/p_S when p_S>0.

Thus sum_S p_S=1 and sum_e a_Se=1. Draw S from p, observe its six-gene rows,
and return

    T_hat(S) = u' b + a_S' (t-b),       b=0 in this slice.

Only observable t_e occur in this expression. For ANY fixed realized t,H and
any H/training-only q satisfying these equations,

    E_design[T_hat | t,H] = u'b + sum_S q_S'(t-b) = T.

No iid edge, correct H model, unbiased source population, Gaussian count law,
or accurate moment predictor is needed for this design expectation. The
coefficients must be fixed before target RNA: changing them after seeing counts
would invalidate this proof. Nonnegative a summing to1 is an explicit stability
restriction, not a necessary condition for all unbiased estimators. With b=0
the estimate is already nonnegative and inside the observed-edge range; no
post-hoc projection is involved. With general b, every realization is invariant
to adding a common constant to b.

Define the design covariance

    C(q) = sum_S q_S q_S'/p_S - uu'
         = sum_S p_S(a_S-u)(a_S-u)' >= 0.

The exact fixed-field risk is `(t-b)'C(q)(t-b)`. If M(H) is a proposed residual
SECOND MOMENT E[(t-b)(t-b)'|H], its modeled risk is

    R_M(q) = tr(M C(q))
           = sum_S q_S' M q_S/p_S - u'Mu.                   (1)

A covariance alone omits a nonconstant conditional residual mean. Since C1=0,
only `P M P`, P=I-11'/N, matters. The model below deliberately learns that
contrast second moment, including systematic H-associated mean patterns.

Each quadratic-over-linear term in (1) is a convex perspective for PSD M.
The closed extension is0 at q_S=0,p_S=0. Hence joint optimization over p and a
becomes a convex problem over q; independently optimizing two arbitrary neural
outputs p and a would obscure these constraints. This perspective operation is
standard convex analysis, not a new theorem claim.

## 4. Explicit reference laws and the robust objective

Embed the accepted FINAL-S packet and padded-SRS/RB laws in this state space:
`q_packet,S=p_packet,S*a_packet,S` and similarly q_SRS, with zero mass for states
absent from a law. Their supplied exact mean constraints make both feasible.
No old unpadded weights or unweighted history counts may replace these laws.

A useful full-support reference is obtained by selecting an edge uniformly,
then uniformly adding B-2 endpoints. Let

    c = choose(n-2,B-2),
    q_cover,Se = 1/(N*c) for e in J_S,
    p_cover,S = |J_S|/(N*c),
    a_cover,Se = 1/|J_S| on J_S.

This last average is unbiased under p_cover. Uniformly selecting endpoint
sets and then averaging their observed edges is generally a DIFFERENT, biased
law. This reference is ordinary probability sampling and final-observation
conditioning, not a novel sampling operation.

Use one fixed exploration mass eta=.05. The optimization domain is

    q = eta*q_cover + (1-eta)*z,
    z>=0 with sum_(S:e in J_S) z_Se=u_e.                    (2)

The explicit comparator/initial point is

    z_ref=(q_packet+q_SRS)/2,
    q_ref=eta*q_cover+(1-eta)*z_ref.

This is a known-law mixture conditioned on the FINAL S; do not retain a hidden
mixture-component label during estimation. It is a feasible old-method reference
with the same B budget, not a promise to beat either unmixed old design. Both
old designs also remain independent scientific controls.

The fitted source models below yield PSD contrast matrices M_s(H), one per
training source. When a matrix is nonzero, normalize its shape to trace N-1
and add a fixed contrast uncertainty term:

    K_s = (N-1)*M_s/tr(M_s) + delta*P,     delta=.01.

For tiny magnitudes normalize first by max(abs(M_s)) and then by its trace;
do not underflow a nonzero matrix into a zero one. An identically zero matrix
supplies no learned directional information and is recorded as such, rather
than inventing an orientation. Keep the isotropic guard K_0=P regardless.
If all learned matrices are identically zero, return q_ref. No ROI is removed.

The delta term is an explicit modeling regularizer against falsely learned
zero-variance directions, not estimated target noise or a calibration theorem.
It is fixed here, not a floor to tune after evaluation. For every retained
learned matrix let d_s=R_Ks(q_ref)>0; let d_0=R_P(q_ref)>0. Positivity follows
from delta>0, full-support q_ref and a noncensus active population. Use kappa=2
as a fixed isotropic-risk allowance. Solve the SINGLE convex problem

    minimize_q rho(q),
    rho(q) = max { R_Ks(q)/d_s for learned sources s,
                   R_P(q)/(kappa*d_0) },                  (3)
    subject to (2).

The reference has rho=1 when a learned source exists. A solution no worse than
the reference has no larger risk under every declared K_s and at most2times
its isotropic contrast risk. The factor2 is an explicit mathematical tradeoff,
not a clinical tolerance. It prevents an unconstrained large trace penalty while
allowing correlation-aware designs to improve source risks when the best trace
is already attained. Including an isotropic ratio capped at1 in the same minimax
objective can pin the objective at1 and hide large improvements in all learned
directions; the allowance makes that tradeoff visible.

For any nonnegative combination of the declared K_s, the source-risk comparison
extends by linearity. With an isotropic component it extends with the stated
factor2 allowance. It does NOT imply a same-factor comparison for arbitrary
true target second moments, a merely Loewner-dominated matrix, or each raw
unregularized M_s separately. A wrong uncertainty family can lose badly on real
data. Source-specific scalar multiplication cancels from the normalized risk;
arbitrary spatial or covariance-shape shift does not.

## 5. Complete learned second-moment model; no missing-edge zero labels

Reuse the lawfully fit, pinned PCA8 input and common52-column H compiler/scaler
only after their exact B-D ancestry is verified. If a new scaler is needed, fit
it on the declared training boundary and charge it. There is no rank search.
For each ROI let X_R be the N_R by52 edge matrix in the ORIGINAL edge order,
and L_R its unsigned edge-vertex incidence (both endpoint entries1/sqrt(2)).
Set D_R=diag(1+||X_Re||^2/52) and P_R=I-11'/N_R.

For source s fit one symmetric52by52 PSD matrix Gamma_s and two nonnegative
scalars nu_s,omega_s. Its conditional second-moment prediction is

    M_s,R = P_R [ X_R Gamma_s X_R' + nu_s D_R
                  + omega_s L_R L_R' ] P_R.               (4)

The first term predicts H-associated cross-edge second moments, including
positive and negative contrast relationships. The diagonal term represents
edge-specific variation; the incidence term represents shared-endpoint
variation. This is a PSD finite-family second-moment regressor, not a joint
integer-count distribution or a claim that biological noise is Gaussian.
It is quadratic/nonlinear in H and predicts the object needed by acquisition,
rather than a second linear readout of the ROI query.

Every training matrix is formed at its own N_R using only that ROI's REAL
eligible edges and count rows. There is no 24by24 target matrix with nonexistent
edges labeled zero. Shared parameters in (4) transfer across variable geometry;
L_R and P_R are recomputed from the actual graph. Fixed lattice slots are used
only for the separate direct comparator's explicitly masked feature encoding.

Define a training-only source scale

    sigma_s^2 = mean_(R in s) ||P_R t_R||^2/max(1,N_R-1).

If this is exactly zero, record a zero-contrast source and its zero fitted
moment model; the unit fallback sigma_s=1 is only for avoiding0/0. Otherwise
take sigma_s=sqrt(sigma_s^2). Let y_R=P_R t_R/sigma_s, and fit

    min_(Gamma PSD, nu>=0, omega>=0)
       mean_(R in s) [ || y_R y_R' - M_s,R ||_F^2
                       /max(1,(N_R-1)^2) ]
       + lambda_M (||Gamma||_F^2 + nu^2 + omega^2),
    lambda_M=1.                                          (5)

Here M in (4)-(5) is dimensionless; its shape is all (3) uses. No target scale
is estimated and no count target is renormalized. Three source fits preserve
competing source shapes rather than letting the largest absolute count scale
dominate a pooled matrix fit. These are only three source models, not evidence
of patient-population robustness. Their many matrix entries are dependent labels
from the same ROI, not additional independent observations.

The unregularized population Frobenius score targets the conditional second
moment by the ordinary squared-loss projection identity. A finite family with
lambda1 is a regularized approximation; it has no distribution-shift guarantee.
All eligible training ROIs retain their original source/ROI weight. Census
ROIs can inform this shared moment model even though their OWN reconstruction
loss is zero; this use of their paired training labels is explicit. N=1 gives
zero contrasts. Held target census cases still bypass prediction entirely.

Equation(5) is a strongly convex quadratic over a PSD cone and two half-lines.
Implement projected gradient in the Euclidean product norm (Frobenius norm for
Gamma). For E_R=M_s,R-y_R y_R', a_R=1/[n_s*max(1,(N_R-1)^2)], the gradients are

    grad_Gamma = 2 sum_R a_R X_R' P_R E_R P_R X_R + 2lambda_M Gamma,
    grad_nu    = 2 sum_R a_R tr(E_R P_R D_R P_R) + 2lambda_M nu,
    grad_omega = 2 sum_R a_R tr(E_R P_R L_R L_R' P_R)+2lambda_M omega.

Project Gamma by symmetric eigendecomposition and max(eigenvalue,0), and the
two scalars by max(.,0). This is the declared constrained fitting operation,
not post-hoc clipping of a learned risk matrix. Use deterministic zero
initialization, float64, and a backtracking quadratic-majorization check with
at most40 halvings. A safe finite Lipschitz upper bound is
`2 sum_R a_R ||A_R||_F^2+2lambda_M`, where A_R is the linear map from the
orthonormal symmetric-vector coordinates of Gamma,nu,omega to vec(M_s,R).
It can be accumulated without storing all training design matrices.

For accepted step x_old -> x_new with step1/L, compute

    v = grad f(x_new)-grad f(x_old)+L*(x_old-x_new).

Projection gives v in grad f(x_new)+normal_cone(x_new). Strong convexity2lambda_M
therefore gives a numerical objective-gap bound `||v||^2/(4lambda_M)`.
Stop at gap/max(1,|f|)<=1e-6; otherwise stop at2000 accepted steps or60seconds
per source and persist the feasible iterate and actual gap as unresolved
optimization. Do not claim the exact optimum or silently extend the budget.
These are proposed finite defaults, not timing observations or an actual run
release. Charge all accepted/rejected work and source scales in the fit ledger.

## 6. A finite optimizer using the available numerical runtime

The hub checked NumPy/SciPy available and cvxpy/clarabel/scs absent. The minimum
implementation below requires no new solver package and no differentiable layer.
One can represent (3) as an SOCP, but that is not a hidden fallback. The selected
algorithm is conditional gradient on a smooth maximum, with an explicit bound
on the ORIGINAL nonsmoothed objective.

Let f_k(q) be each normalized risk in(3), K its number, and

    F_tau(q) = tau*log(sum_k exp(f_k(q)/tau)),   tau=1e-5.
    rho(q) <= F_tau(q) <= rho(q)+tau*log(K).

Use log-sum-exp stabilization. Since every p_S has a positive lower bound from
(2), all derivatives are defined. For a block and an unnormalized PSD moment,

    grad_(q_S) R_M = 2 M_(J_S,J_S) a_S
                    -(a_S' M_(J_S,J_S) a_S)*1.            (6)

Divide by that risk's denominator and average with the softmax weights to obtain
grad F_tau. Calculate risk as `sum_S p_S*(a_S'M_JJ a_S)-u'Mu`, avoiding a tiny
quadratic numerator divided by a tiny probability. For contrast matrices u'Mu
is theoretically0; retain numerical checks rather than asserting bitwise zero.

The linear minimization oracle has no combinatorial solver:
for each edge e, choose the lexicographically first admissible S with the
smallest gradient entry, assign z_Se=u_e there and0 elsewhere, and form
`q_vertex=eta*q_cover+(1-eta)*z_vertex`. The feasible set is a product of
per-edge simplexes, so this is the exact oracle. Define

    gap_FW = <grad F_tau(q), q-q_vertex> >= 0.

Update by the convex combination `q_next=(1-alpha)q+alpha*q_vertex` using
Armijo backtracking from alpha1, factor1/2, sufficient decrease
`F_next <= F_current - .5*alpha*gap_FW`, at most40 trial steps. Preserve the
best TRUE rho encountered, initialized at q_ref. Therefore the returned design
never has modeled rho above1 merely because an intermediate smooth step does.

At every iterate,

    lower = F_tau(q)-gap_FW-tau*log(K) <= min_feasible rho,
    upper = rho(best_feasible_q).

Keep the largest lower bound and smallest upper bound. Stop when
`upper-lower<=1e-3`; otherwise stop at2000 accepted iterations or2seconds per
ROI, whichever occurs first. These fixed caps define a finite approximate
algorithm. Return the best feasible law, certificate bounds, attained source
and isotropic risk ratios, counts/timing and unresolved status. If no accepted
improvement occurred this is the explicit reference law. This is not a
replacement geometry, missing ROI, new fit or unlogged solver substitution.
The scientific comparison tests the returned bounded algorithm and reports
how often its global optimization gap remains unresolved.

The only tolerances for accepting a deployed law are: finite values; no
negative mass beyond roundoff; per-edge conservation infinity residual<=1e-10;
total probability and per-state weight-sum residual<=1e-10; floor residual
<=1e-12; modeled ratios<=1+1e-8 at the returned best law. Do not independently
clip/renormalize rows: that can destroy edge conservation. Store and update z
as convex combinations of feasible vertices, derive q then p and a, and reject
an invalid numerical state. If construction fails, return the exact declared
reference with a failure receipt before RNA. No actual result has validated
these numerical tolerances. The residual bound on design bias is
`|bias| <= ||sum_S p_S a_S-u||_1*||t-b||_infinity`; exact mathematical identities
and finite-precision acceptance are distinct claims.

No positive-probability state is pruned by a magnitude threshold. The chosen
floor makes p>0 on EVERY legal S. Only geometry-empty states are omitted. If a
later zero-floor version is implemented, it needs the closed perspective at
q=p=0 and may remove exactly zero states only; that version is outside this
slice. For n<=B, request the complete active population once and return the
known T in all arms. No moment fit/design optimization/direct recalibration
can improve a census target. Original unavailable cases keep their status.

### Actual dimensional cost, not a timing claim

For full4x4/n16/N24/B4, pure-geometry enumeration performed in this construction
gave1820 vertex sets;1415 contain a query edge. Counts by |J_S| are
768/534/104/9 for1/2/3/4 observable edges. Thus

    number of q entries = N*choose(n-2,B-2)=2184,
    sum_S |J_S|^2 =3984.

Use sparse fixed-size blocks padded to at most4 WITH structural masks. A
risk/gradient pass costs O(K*3984), not a dense1820by24 covariance solve.
The compiler costs O(choose(n,B)*N), shared by geometry; it has no count labels.
The moment matrices cost at most NbyN each, and source Gamma matrices52by52.
At most2000 optimizer passes and all line searches remain real deployment
computation and must be timed; the O notation is not evidence that the previous
300s stage cap is met. K<=4 here. No actual array/model/prediction was opened
to obtain these geometry counts.

## 7. Why cross-edge learning can matter: a precise constructed law

Take four disjoint query edges, each consuming two unique endpoints. They can
be embedded as an induced matching in a4x4 catalogue. Let
`t=c*1+Z*(1,1,-1,-1)`, with c>=|Z|. These are nonnegative edge values and can
be represented by integer program-count fixtures when c,Z are integers.
Their query is exactly c. A uniform two-edge mean (four endpoints) has variance
`E[Z^2]/3`. Choosing one positive and one negative edge, while balancing every
edge's overall weight to1/4, has zero risk at the SAME four-endpoint budget.
Both designs have the same isotropic trace1/4. Diagonal variances are equal,
so a diagonal uncertainty model cannot see which pairing cancels the contrast.

This establishes the possible mechanism, not its occurrence in HER2ST. With
the fixed exploration floor the optimized law cannot be the pure zero-risk
law, but its mixture with the reference remains feasible and its risk can be
small. Conditioning shared final S can further reduce that mixture's risk.
Conversely, reversing the true contrast pattern without changing the H-derived
model can make the selected pairings harmful. Actual shape transfer, not a
convexity theorem, determines the scientific gain.

## 8. Matched controls and a direct alternative that can win

Freeze only comparisons needed to identify the new object:

1. The explicit q_ref molecular-only estimator: isolates learned experiment
   construction from known-law mixing and endpoint information.
2. A diagonal-moment design: use the SAME fitted unprojected matrix in(4),
   remove its off-diagonal entries, then apply P, shape normalization and the
   SAME optimizer/floor/limits. This isolates learned cross-edge relationships;
   it is not an extra covariance-family fit or a rank/epoch search.
3. Full-moment joint design, b=0: the candidate.
4. Same-input direct conditional-query ridge, trained on the candidate's
   ACTUAL finite acquisition law and allowed to shrink its output.
5. Existing packet and padded-SRS designs, each with its OWN accepted trained
   H-helper family. These keep the strongest completed direct model-assistance
   construction as a scientific comparator. Reusing its frozen fitted objects
   must carry the original fitting cost/ancestry; otherwise charge the new fits.

The direct control uses the accepted362-column compiler with a precise change:
replace the24 helper-b columns by the24 candidate a_S coefficients; with b=0
these would otherwise be useless zero columns. Its two estimator features are
the candidate estimate and the q_ref estimator evaluated at THIS same S.
The latter is only a lawful input feature under the candidate law, not claimed
design-unbiased under that different law. Add p_S as one extra column, giving
363columns. All six per-position counts, masks, per-position PCA8, observable
edge products and known geometry remain. Neither estimator feature calls for
unobserved counts. The candidate's parameters/design metadata are available to
the control; withholding their useful readout would weaken the comparison.

Fit weighted ridge under `w_R*p_R,S`, original source-equal/ROI-uniform weights,
training-only column scaling, unpenalized intercept and fixed lambda1 on other
coefficients. Use exact expected mask weights, not lucky sampled training masks.
Retain original census weight but give known-T census predictions zero loss.
Blockwise accumulation of weighted normal equations avoids storing all masks
across the training bank. Report this cost: up to1415 masks per full ROI and
363columns; mask repetition creates no additional independent source/ROI.

Policy/moment fitting on the same training ROIs used to fit this direct stack is
explicit stacked fitting, not cross-fitted generalization evidence. Both are
sealed before held RNA. A direct control may beat design-unbiased reconstruction
through bias/shrinkage; that is a substantive outcome, not an invalid comparison.
The proposed gain must exceed the strongest same-budget control, not merely the
failed H-only predictor. A future broader method comparison can be justified
by this result; it is not a new prerequisite for this finite slice.

## 9. Exact training, deployment and persisted state

**Training sequence:** verify the existing bank and H transform ancestry;
construct each actual ROI graph; fit/reuse the common H-only edge scaler;
compute source scales and fit the three moment models by(5); compile reference
and candidate laws from each ROI's H; fit the direct control using those
training laws; then freeze all models/H contexts/geometry/designs before any
held molecular decode. This trains no H-only mean head. No held-fit reset,
selection of a better source model, or target-scale correction is allowed.

**Deployment sequence:** receive H+catalogue; compile the exact eligible graph
and law using only frozen training state; persist its H/query/geometry identity,
p/q/a, risk/optimization receipt and RNG seed/state BEFORE acquisition; draw one
S; request exactly its B active endpoint rows and six genes; form its observable
t values; apply the saved weights once. The direct control consumes the same
typed observation. No subsequent S can update this hypothetical acquisition's
state, and no arbitrary-ID provider callback enters inference.

Persist no-pickle state: gene/program/query and original denominator identity;
native active vertices/edge order; PCA/scaler/source/count ancestry and pins;
all three sigma/Gamma/nu/omega states and moment-fit gaps; eta/delta/kappa/
lambda/tau and optimizer limits; geometry state list/CSR incidence; q_ref,
q/p/a and their hashes; certificate lower/upper bounds, constraints, iterations,
times and numerical residuals; direct scaler/coefficients; exact requested IDs,
six-gene receipt, acquisition seed, prediction, census/unavailable status and
whole pipeline cost. H-derived test designs are allowed transductive inputs;
their provenance must never refer to target RNA.

For the retrospective evaluator, preserve the existing isolated simulator:
all H/models/designs seal first, each held field decodes once, each independent
replicate receives ONLY typed S rows, predictions persist before separate
full-truth scoring. Design optimization never sees the evaluator or simulator.
Pure algorithmic state is cached by geometry/H/model identities; RNA-derived
summaries are not shared across hypothetical acquisitions. Batched arithmetic
does not remove those information boundaries or the need to charge all costs.

## 10. Minimum implementation and one real discriminator

Implement one NEW disjoint namespace, not edits to the executed archive:

    fit_moment_shapes(training_ROIs, frozen_H_compiler) -> MomentState
    compile_reference(geometry) -> q_packet, q_SRS, q_cover, q_ref
    optimize_design(H_context, geometry, MomentState) -> JointDesign, Certificate
    reconstruct(typed_EndpointCounts, JointDesign) -> Prediction
    fit_direct(training_ROIs, JointDesigns) -> DirectState

The first meaningful source slice is the moment learner, sparse optimizer,
typed inference and matched diagonal/direct inputs on constructed variable
graphs. Essential checks are: exact edge-mass conservation/unbiasedness;
census and all-zero moments; the four-edge correlation example and reversed
pattern loss; permutation consistency; missing-edge/row exclusion without zero
labels; analytic moment/optimizer gradients; FW lower-bound validity against a
tiny enumerable/one-dimensional optimum; source/model/hash persistence and
typed outside-S rejection. A common-mode-only matrix must reveal no contrast
risk; it must not be marketed as protection. Test finite-cap/unresolved states
and reference return explicitly. These checks establish computation only.

Then prepare ONE new prospective same-bank actual discriminator, preserving
all304 occupied/67fit/189evaluation records and unavailable/census weights.
Freeze this exact mechanism and controls, same B/all6genes, source-equal
ROI-uniform exact design risk, solver/fit limits, fitting ledger and total
cost before held decode. This note does not release a new real invocation or
retry config4ba3ed32. Constructed timing of full n16 geometry and363-column
normal-equation accumulation must inform the new finite resource card; no
actual source timing is invented here and no old ceiling is extended.

The primary scientific question is whether H-learned experiment/weight design
delivers a substantial reduction of real query risk beyond both the strong
direct conditional predictor and the old design-own helper controls at the
same molecular budget. Report absolute and relative effects in each of the
four adaptive sources, mean primary risk, cross-edge versus diagonal contrast,
reference-versus-learned contrast, cost and unresolved optimizer fraction.
Acquisition states are averaged within ROI, never counted as independent people.
Do not silently import an old pass threshold into a new primary contract; any
operational effect screen belongs in the new prospective card. No clinical
utility threshold or confirmation claim is supplied by this construction.

Likely losing regimes are H-uninformative or shifted second moments; tiny
training sources making covariance shapes unstable; rare edges with nearly
uninformative observed counts; a biased direct conditional mean winning MSE;
fixed exploration reducing concentration benefits; an uncertainty envelope
forcing near-reference designs; or design/fit computation dominating savings.
No gain from changing p/a, or gain entirely explained by the diagonal control,
is informative. Preserve that result and change the responsible object rather
than increase B, change genes/supports, tune eta/delta/rank/epochs, or expand
the same adaptive benchmark to rescue this fixed construction.

## 11. Source credit and actual reading depth

Existing packet/PPI/difference estimation, probability sampling, endpoint
conditioning and Thompson-style compatible-final-observation averaging are
foundations. The accepted `query_sampling_math_v001.md`, query_sampling_v001
METHOD/DRAFT and v005 `conditional_allocation_contract.md`, `network_sampling.md`
and `sampling_control.md` were read. Their original-paper depth remains as
recorded there; this constructor does not claim to have reread Thompson,
PPI, S2-omics or all source code. S2's histological-diversity selection remains
important prior art for image-guided acquisition, with a different physical
measurement unit and objective. Sparsequery or unbiasedness alone is not new.

Only narrow primary mathematics/AI reading was added because it changed the
construction/implementation:

| Original source | Actual depth this turn | Consequential use |
|---|---|---|
| Boyd and Vandenberghe, *Convex Optimization*, [author lecture slides](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf), slide3.35/PDFp79 | Read the perspective definition and quadratic-over-linear example; author book PDF fetch failed twice, so no full-book-read claim | q=p*a produces a convex perspective. The task's constraints, risk and algorithms are derived here. |
| Agrawal et al., *Differentiable Convex Optimization Layers*, [NeurIPS2019 original paper](https://proceedings.neurips.cc/paper/2019/file/9ce3c52fc54362e22053399d3181c638-Paper.pdf), Sections3-4.2/PDFpp3-5 | Read parameterized/conic setup, DPP square-root parameter rewrite and reusable canonicalization; no experiments/code/reproduction | A PSD coefficient matrix can be supplied through its square root for an SOCP; graph structure can be reused while H-dependent coefficients change. The minimum algorithm does NOT claim/require differentiable programming or a unique differentiable argmin. |
| [Clarabel official solver settings](https://clarabel.org/stable/api_settings/) | Read documented finite iterations/time and feasibility/duality-gap settings; paper abstract only, no solver run | Confirmed what an installed conic alternative would need to certify. Since the live runtime lacks it, this note specifies the explicit conditional-gradient solver instead and makes no installed-availability claim. |

The full q/p/a risk derivation, variable-geometry matrix regression, source-shape
objective, positive reference and finite optimizer above are this task's
construction from known tools. Convex experimental design, robust optimization,
PSD moment fitting and conditional gradient are established methods. No priority
claim, exhaustive novelty search, or scientific gain follows from combining
them. A meaningful methods contribution would be the measured useful
same-information improvement produced by this complete computation.

Read-only mathematical assistance independently checked the perspective,
product-of-simplexes parameterization, full-support reference, moment versus
covariance distinction, common-mode counterexample, sparse dimension and SOCP/
conditional-gradient formulas. It wrote no files and used no real data or fits.
This is a construction check, not independent empirical validation. The sole
hub integrates this packet and dispatches source implementation; final mainline
remains user-owned.
