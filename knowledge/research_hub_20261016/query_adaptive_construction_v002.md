# Two-round RNA-adaptive acquisition with conditional unbiased reconstruction

2026-10-17. Conditional mathematical pre-research for sole hub
`01a146b5-10ea-79d2-9910-eb87c35f02d4`. Requested critical-reasoning route:
`gpt-6-astra/ultra`, no fallback; tool dispatch is not hidden-runtime attestation.
**One complete proposed mechanism; no implementation, scientific fit, numerical
experiment, efficacy result, or final-mainline selection.** The ninth real
invocation was running when this task was assigned. No current numerical
payload, prediction, fitted model, result, failure artifact or case plan was
read. Its outcome is neither assumed nor diagnosed here. The 37 execution
sources and existing METHOD/LITERATURE roles remain untouched.

The new object is a **conditional acquisition policy after a two-endpoint RNA
pilot**. The remaining two-endpoint allowance targets edges whose difference
from that pilot is predicted to be large or uncertain. A conditional difference
estimator remains exactly design-unbiased; probability-weighted conditioning
on the final four observed endpoints reduces its variance. Uniform pilot and
symmetric padding make the final answer an observed-edge convex combination;
a positivity floor additionally bounds the parent correction. This changes the within-acquisition
information flow, rather than tuning the existing H-only endpoint law.

## 1. Conditional applicability and target

The current joint design chooses all B endpoints and reconstruction weights
using H before any RNA. Its fixed-law restriction is visible in
`query_next_construction_v001.md`, Sections 3/9, and the prospective
`protocols/QUERY_JOINT_DESIGN_FALSIFIER_20261017_v001.md`. This is a structural
restriction, **not evidence that the current candidate failed**. If a first
local RNA observation reveals tissue-state information that H leaves ambiguous,
the best remaining locations can change. The proposed correction spends the
same molecular entries in two rounds. It is useful only if that conditional
information changes where to look enough to offset pilot cost, reweighting,
model error and sequential latency.

Keep the same native integer 4x4/origin-0 ROI, original active vertices V,
distinct internal cardinal edges E, N=|E|, n=|V|, B=min(4,n), six genes, and
original occupied/unavailable population. In all equations below N is the
number of original eligible edges, never an observed-edge denominator.

    A_v = Y_v,CXCL9 + Y_v,CXCL10
    B_v = Y_v,CD3D + Y_v,CD3E + Y_v,CD8A + Y_v,CD8B
    t_{uv} = (A_u B_v + A_v B_u)/2
    T = (1/N) sum_{e in E} t_e.

This is the same realized captured-count query, with count-squared units and
count-fourth squared error. Inputs at deployment are H, lawful catalogue and
geometry, frozen training state, and six raw counts at exactly B selected
native endpoints. This is RNA-assisted reconstruction. H-only forecasting
remains an open route. No capture-free interaction, biological cell contact,
physical assay feasibility or clinical utility is implied.

All fitting and learned scaling stay in the declared B1/C1/D1 boundary. The
same six-gene availability rules apply, including A1 unavailable CD3E. Missing
active rows or genes are errors/statuses, not zeros. Isolated catalogue vertices
may supply H context but are not assay or padding choices. Variable/incomplete
eligible graphs are retained; no complete-tile filtering is introduced.

## 2. Exact two-round experiment

For n<=4, observe all active endpoints once and return the known T. No learner,
policy or direct regression can improve a census. An edge-empty ROI follows the
existing unavailable/empty status; it is not assigned a new zero target.

For n>4, necessarily N>=3. Use the following complete fixed algorithm:

1. Choose pilot edge I uniformly from E, p_i=1/N, using H-independent randomness.
   Observe its two endpoints and all six genes. This reveals t_i and 12 counts.
2. Using only H, geometry, frozen state and these 12 counts, compute one
   nonnegative contrast second-moment score m_if for every f in E\{i}.
   Section 5 specifies its full fitted form. Solve

       minimize_q sum_{f != i} m_if/q_if
       subject to sum_{f != i}q_if=1,
                  q_if >= a_N = 1/[2(N-1)].                 (1)

   This half-uniform lower bound is fixed by the desired coefficient bound,
   not fitted or selected from evaluation outcomes.
3. Draw F from this actual saved conditional q_i. Query the endpoints of F
   that were not already observed. Their union U has three or four endpoints.
4. If |U|=3, uniformly draw one padding endpoint from V\U and query all six
   genes there. If |U|=4 no padding is needed. The final S has exactly four
   distinct active endpoints. Padding is independent of newly seen F/padding
   counts. Its probability is

       g(S|i,f) = 1 / choose(n-|V(i) union V(f)|,
                            4-|V(i) union V(f)|)

   when U subset S and |S|=4, and zero otherwise.
5. Return the final-observation estimator in Section 4. Each hypothetical
   acquisition starts fresh; no RNA summary or update survives into the next.

Round 2 changes a conditional probability, not learned parameters. It performs
no target fit. The pilot is deliberately uniform: the stable final-estimator
identity in Section 4 depends on this choice. Learning a value-of-information
pilot policy is outside this candidate.

Every edge is observed with positive probability. Before extra edges induced
by padding are counted,

    Pr(e is I or F) >= 1/N + (N-1)/N * 1/[2(N-1)] = 3/(2N).

Every endpoint incident to an edge is consequently observable. The final-set
support contains exactly the four-vertex sets with at least two induced query
edges; singleton-edge sets are unnecessary for coverage. Both endpoints of
every term used by an estimator are observed. This is a unique-endpoint budget,
not a claim that two sampled edges always cost four new endpoints.

## 3. A lawful parent estimator and its stability limits

For a realized ordered pair (i,f), define

    Z_if = t_i + (t_f-t_i)/(N q_if).                         (2)

For any fixed finite t/H and any lawful q_i computed from the observed pilot,

    E[Z_IF | I=i, Y_{V(i)}, H, t]
       = t_i + (1/N) sum_{f != i}(t_f-t_i) = T.              (3)

Here t is fixed for the design expectation, not an input to the policy.
The centered correction is a conditional zero-mean estimation error. Formula
(3), followed by iterated expectation over I, proves exact design-unbiasedness.
It needs no correct conditional-RNA model, iid spots, independent overlapping
edges, source exchangeability or Gaussian counts. It also shows why seeing
the pilot permits adaptation, whereas plugging RNA into the old fixed q_Se
conservation argument would not preserve that argument.

The pilot contributes the already known edge exactly in the equivalent form

    Z_if = [t_i + (N-1)t_i + (t_f-t_i)/q_if]/N.

The common pilot baseline is predictable before F. It is not a newly fitted
b(H), a learned shrinkage coefficient or an unobserved molecular total.

For d_if=t_f-t_i, the exact conditional variance is

    Var(Z_IF | I=i,t,H)
      = [sum_{f != i} d_if^2/q_if - (sum_{f != i}d_if)^2]/N^2. (4)

The second term does not depend on q_i. Thus (1) is exactly the conditional
Bayes-risk decision when m_if=E[d_if^2 | H,I=i,Y_{V(i)}]. It is a score-based
approximation with a fitted m. It optimizes this parent risk, not the final RB
risk; the latter has an additional conditioning reduction that can change
rankings. No global RB-optimality claim is made.

Let K_N=2(N-1)/N<2. Then c_if=1/(Nq_if) satisfies 0<c_if<=K_N, and

    Z_if=(1-c_if)t_i+c_if t_f,
    sum(coefficients)=1,
    ||coefficients||_1 <= max(1,2K_N-1)<3.                 (5)

Writing l=min_{e in J(S)}t_e and u=max_{e in J(S)}t_e, every compatible
parent and their RB average lie in

    [ l-(K_N-1)(u-l),  u+(K_N-1)(u-l) ].                  (6)

For a constant realized edge field, every estimate equals that constant,
regardless of the learned scores. All-zero counts therefore give exact zero.
An observed zero pilot alone never licenses declaring the whole ROI zero.

These parent bounds alone do not guarantee nonnegativity: for N>=3, t_i=1,
t_f=0 and q_if=a_N give Z_if=1-K_N<0. The primary final estimator, however,
has the stronger nonnegative identity derived next. Any diagnostic parent
predictions remain raw; clipping would lose their unbiasedness. The stability
floor is not a count cap. With D=max_E t-min_E t, (4) gives Var(Z|i)<=2D^2,
hence Var(Z)<=2D^2; unbounded counts preclude an absolute risk bound.

There is no proved fatal variance boundary that forces a biased estimator at
B=4: (2) is valid with finite bounded coefficients on every finite field.
It can nevertheless be less accurate than a biased direct predictor or the
current joint estimator on a specific field. Those are comparator questions.

## 4. Computable conditioning on the final four endpoints

Let D_S=(S,Y_S) include the final unordered endpoint IDs and their six-gene rows.
Let J(S) be all original edges with both endpoints in S. A compatible history
is an ordered (i,f), i!=f, with i,f in J(S), plus the uniquely specified padding
set S\(V(i) union V(f)). Its fixed-population probability is

    w_if(D_S) = (1/N) q_if(H,Y_{V(i)}) g(S|i,f),
    p(D_S) = sum_{i,f in J(S),i!=f} w_if(D_S).              (7)

This p is the probability of that endpoint set for the particular finite
population. It varies with RNA; it is not the old H-only p_S. Compute

    Z_RB(D_S) = sum_if w_if(D_S) Z_if(D_S) / p(D_S).         (8)

For every actually possible D_S, p>0. Expanding the parent gives observable
edge coefficients, initially expressed as signed contributions,

    a_e(D_S) = (1/p) sum_if w_if [1(e=i)(1-c_if)+1(e=f)c_if]

and return sum_{e in J(S)}a_e t_e. Their sum is one and their L1 norm is <3.
They depend on observed RNA, so the old proof for an unchanged H-only law
cannot simply be reused. Unbiasedness follows from (3) and conditioning:

    E_design Z_RB=T,
    Var_design Z_RB = Var_design Z - E Var(Z | D_S) <= Var Z. (9)

The uniform-pilot/symmetric-padding choice gives a consequential simplification.
Every compatible (i,f) has compatible reverse (f,i), and g(S|i,f)=g(S|f,i).
Therefore the numerator's inverse-q corrections cancel exactly:

    sum_if w_if Z_if
      = (1/N) sum_if q_if g_if t_i
                       + (1/N^2) sum_if g_if(t_f-t_i)
      = (1/N) sum_if q_if g_if t_i.

Define r_i(D_S)=sum_{f in J(S),f!=i}q_if g_if. The primary implemented form is

    Z_RB(D_S)=sum_{i in J(S)} r_i t_i / sum_i r_i
             = E_design[t_I | D_S].                       (14)

Thus a_i=r_i/sum_j r_j is nonnegative, sums to one, and uses observed edges
only. The final estimate lies in [min_{J(S)}t,max_{J(S)}t], is nonnegative
without clipping, has coefficient L1 norm one, and preserves every constant
field. It also satisfies the independent same-design bound

    Var(Z_RB) <= Var(t_I)=(1/N)sum_E(t_e-T)^2.              (15)

Its expectation can be verified directly: summing p(D_S)Z_RB over S gives
(1/N)sum_i t_i sum_f q_if sum_S g(S|i,f)=T. This is ordinary conditioning of
the initial uniform-edge estimate, also equal to conditioning the conditional-
difference parent. It is not an UMVU claim, a comparison against every
four-endpoint method, or an original Rao-Blackwell theorem.

Indeed, for each fixed full field, E_design[a_e(D_S)]=1/N for every edge e:
sum_S p(D_S)a_e(D_S)=(1/N)sum_f q_ef sum_S g(S|e,f)=1/N.
The identity is field-dependent through the actual adaptive law; it does not
permit choosing arbitrary RNA-dependent weights under an unchanged H-only law.

The final range guarantee does not require the floor; the floor secures full
second-round exploration, bounded parent correction and robust optimization.
For this specification it is retained. Nonuniform pilot probabilities or
asymmetric padding generally destroy the cancellation and may allow negative
RB values. They are not permitted substitutions. Keep both (8) and (14) as
an independent implementation identity check, but compute the primary final
answer through (14) to avoid unnecessary inverse-weight cancellation error.

**No hidden outside-S RNA is needed.** For each hypothetical pilot i in J(S),
its two endpoint rows are inside S. Re-evaluate the frozen score model for all
f in E\{i} using those 12 counts and the full H/geometry. Candidate-edge RNA
never occurs in that score model. Thus the normalization of q_i needs only H
and that observed pilot, even for f outside J(S). The enumeration in (7) then
uses only f inside J(S). Padding normalization uses n and the known union size.
No unconditional edge inclusion probability, inaccessible alternate-pilot RNA,
full target matrix or molecularly derived ROI scale occurs anywhere.

All compatible histories need their actual p*q*g weights. A uniform average of
histories or reuse of the old geometry-only p_S generally biases the answer.
The original pilot label/order can be discarded only after constructing (8).
Data-dependent stopping, padding, fallback, hidden retraining, or random policy
states not included in the frozen law would invalidate this exact formula.

On the 4x4 cardinal graph, |J(S)|<=4. Therefore at most 12 ordered pairs enter
(7); at most four conditional-q vectors must be rebuilt. Every weight is at
least 1/[2N(N-1) choose(n-3,1)] for the three-endpoint histories, or the larger
no-padding bound for disjoint edges. With n<=16,N<=24 this elementary bound is
at least 1/14352 per compatible history. This removes small-denominator
catastrophes in exact arithmetic without pruning any positive history.

Numerically use float64, compensated sums, stored effective sampling
probabilities and exact combinatorial padding denominators. Solve and check
q before drawing F. If the score calculation fails before that draw, use
uniform q and record the deterministic fallback branch; the same policy and
branch must be reproducible for every compatible pilot during RB. An invalid
after-assay RB computation is an error, not a silently substituted estimator.
Never repair p/a by independent clipping. Persist checks of q normalization,
floor, sum(a)=1, finite values and history normalization. Finite-precision
residuals are reported separately from the mathematical identities.

## 5. Fully specified pilot-conditioned moment learner

Only a conditional contrast SECOND MOMENT is learned. The predictor includes
pilot molecular information through explicit H-by-RNA interactions. It is
shared across variable graph sizes and does not label missing edges as zero.
No dense target covariance, full-population minimax or deployment FW is used.

Reuse the already lawful B-D-fitted PCA8 endpoint representation only with its
ancestry verified. For each edge, form 16 H numbers: the eight endpoint means
and eight absolute endpoint differences. Fit the means/standard deviations of
these numbers on eligible training edges with equal source and ROI weights.
Transform each standardized number x by s(x)=x/sqrt(1+x^2). Zero training
standard deviations use divisor one and are recorded; no target scaling occurs.
Write the resulting bounded edge vector as h_e in [-1,1]^16.

For a pilot i, construct 13 molecular numbers: log1p of the six per-gene
endpoint sums, log1p of the six absolute endpoint differences, and log1p(t_i).
Fit their means/standard deviations on training pilots with uniform i within
ROI, then apply the same bounded transform to obtain v_i in [-1,1]^13.
The deployment calculation touches just the pilot rows. The log/scale affects
policy features only; raw t and the scientific target are never transformed.

Let z_if have six fixed geometry entries: whether i and f share an endpoint;
absolute midpoint row and column differences divided by three; same horizontal/
vertical orientation; n/16; N/24. All lie in [0,1]. Define the complete feature

    phi_if = [1, h_i, h_f, z_if, v_i, vec(h_f v_i')]/sqrt(260),
    dimension d=1+16+16+6+13+208=260, ||phi_if||_2<=1.        (10)

Edge and endpoint orders use native coordinates, not arbitrary row IDs.
The symmetric sums/differences make swapping endpoints within an edge
irrelevant. The model may miss directional pilot information; this finite
family is an explicit approximation, not universal conditional-state recovery.

For each fitting source s and eligible ROI R, let w_R=1/(3 n_s) using the
original retained fitting population and source weights. Form all ordered
distinct ORIGINAL edge pairs, with pair weight

    w_Rif = w_R/[N_R(N_R-1)].

N_R<2 contributes no contrast pair but retains its original population mass;
census ROIs with N_R>=2 may train this shared conditional model. Normalize the
nonempty pair weights to sum one for the fitting objective, recording the
excluded-from-moment zero-pair mass; never remove these ROIs from evaluation.
Pairs and matrix entries remain dependent labels, not additional patients.

Set sigma^2=sum w_Rif (t_Rf-t_Ri)^2. This single training-only source-balanced
scale has count-fourth units. If it is exactly zero, store ZERO_CONTRAST_MODEL
and use uniform q for every deployment pilot. Otherwise define
y_Rif=(t_Rf-t_Ri)^2/sigma^2. Fit one theta by

    minimize_{||theta||_2<=10}
      L(theta)=sum w_Rif [ y_Rif exp(-theta'phi_Rif)
                          + theta'phi_Rif ]
                       + (lambda/2)||theta||_2^2,
      lambda=0.001.                                      (11)

Then m_if=sigma^2 exp(theta'phi_if). The common sigma^2 cancels from (1), so
deployment can use exp(theta'phi_if) directly. The log-score is bounded between
-10 and 10; no overflow, epsilon-dependent zero policy or target count scale
is required. The stated radius and penalty are finite prospective defaults,
not previously measured or tuned choices.

The predictor learns the exact squared difference directly. It does not fit a
conditional mean and reuse optimistic in-sample mean residuals as variance
labels; no extra cross-fitting loop or unbounded nuisance fitting is hidden.

For a fixed feature vector, the population unpenalized loss
E[y] exp(-eta)+eta is minimized at exp(eta)=E[y]. Thus the quasi-score targets
the conditional second moment, not E|d| or a log-moment. This is a distribution-
free expected-loss calculation; no Gamma-distributed count claim is needed.
Finite linear features, radius and regularization make an approximation. The
convex loss has

    grad L = sum w (1-y exp(-eta))phi + lambda theta,
    Hessian L = sum w y exp(-eta)phi phi' + lambda I.        (12)

Use zero initialization, projected gradient onto the radius-10 Euclidean ball,
and a quadratic-majorization line search with at most 40 halvings per accepted
step. Projection is x*min(1,10/||x||), with projection(0)=0. A finite global
Lipschitz bound is exp(10) sum w y||phi||^2+lambda; practical backtracking avoids
always taking this pessimistic step. For accepted theta_old -> theta_new at
step 1/L_k, let

    r = grad L(theta_new)-grad L(theta_old)
                               + L_k(theta_old-theta_new).

Convex projection gives r in grad L(theta_new)+normal_cone(theta_new), hence
the objective gap is <=||r||^2/(2lambda). Stop at relative gap <=1e-6 or at
500 accepted steps/60 seconds, whichever occurs first. Persist the feasible
returned theta, objective, bound, timings and accepted/rejected work; an
unresolved fit remains a valid but possibly weak acquisition policy. The
resource defaults require constructed timing before any future real card;
they are not measured runtime promises or a release to run.

Equation (1) has a simple finite water-filling solution. With l=a_N and
r_f=sqrt(m_if),

    q_if=max(l,c*r_f),  sum_f max(l,c*r_f)=1.               (13)

Sort r, successively assign floor entries, and on the remaining set A use
c=(1-l*|A^c|)/sum_{f in A}r_f. Stop when every assumed free entry is >=l and
every floor entry <=l. At most N-1 membership removals are needed. All-zero
scores return uniform q; the exponential model normally gives positive scores.
The equal-score case is uniform. Use the effective normalized floating-point
q both for sampling and for (2)/(7), and check the floor before acquisition.

The matched **no-RNA selection** control refits (11) with v_i and h_f v_i'
set to zero, preserving the same 260-dimensional scaling, loss, constraints,
training weights and budget. It receives the pilot RNA for estimation (2)
but cannot use it to select F. Uniform q is a separate unfitted control.
These comparisons separate conditional acquisition from merely using t_i as
a baseline or changing the reconstruction formula.

## 6. Tiny analytic benefit, a counterexample, and a losing regime

Take three disconnected cardinal edges on six active vertices. They can be
embedded in an incomplete 4x4 native graph, for example edges
(0,0)-(0,1), (0,3)-(1,3), (3,0)-(3,1), with no other retained vertices.
B=4 observes two complete edges. Fix identical H across two equiprobable
worlds t=(0,1,4) and t=(0,4,1). Nonnegative integer program counts realize these
edge values: on each disconnected edge set A=2 at one endpoint and B=t_e at
the other, with all other program counts zero. Allocate each program total
to one of its listed genes. No scientific data are involved in this algebra.

Use uniform pilot. For pilot edge 1 (value zero in both worlds), q to the two
other edges is (1/2,1/2). If another pilot has value 1, assign probability 1/4
to edge 1 and 3/4 to the remaining edge. If it has value 4, assign 4/7 to edge 1
and 3/7 to the other. These are the constrained conditional contrast-optimal
probabilities, since the absolute differences are respectively (1,3) or (4,3).

In world (0,1,4), the final-pair probabilities and final RB estimates are

| Observed edges | Probability | Z_RB |
|---|---:|---:|
| {1,2} | 1/4 | 1/3 |
| {1,3} | 5/14 | 32/15 |
| {2,3} | 11/28 | 23/11 |

Their weighted mean is T=5/3, and exact MSE is 587/990, about 0.592929.
Symmetry gives the same risk in the other world.

For comparison, consider all H-only two-edge laws with a fixed linear
constant-preserving estimator on each observed pair and universal design-
unbiasedness over all finite edge fields. This contains the nonnegative
q_Se joint-reconstruction family on this matching. Symmetrizing labels 2/3
cannot increase the two-world Bayes risk (the risk perspectives are convex).
Write P12=P13=x, P23=1-2x. Unbiasedness and constant preservation give pair12/
pair13 weight c=1-1/(6x) on edge 2/3, and pair23 weights (1/2,1/2). Then

    R_fixed(x)=9x/2 -79/36 +17/(36x),
    min R_fixed=sqrt(17/2)-79/36, about 0.7210315,
    x*=sqrt(17/162).

The optimum is feasible for the same uniform-pilot/floor-constrained parent
family: q21=q31=3x*-1/2, q12=q13=1/2. Singleton-edge final states in the broader
endpoint law can be embedded in two-edge states with zero coefficient on the
extra edge, preserving their estimates; they do not defeat this bound for the
specified fixed linear family. The adaptive RB risk is about 17.77% lower.
This is an analytic information-use separation from the fixed linear design
family, not a theorem that the fitted 260-feature policy will attain it.

**Strong direct control matters even here:** both worlds have the same T.
A prior-aware constant predictor 5/3 has zero Bayes risk on this example,
although it is not universally design-unbiased. The example therefore cannot
establish superiority over all H-only methods or direct conditional predictors.
It is intentionally not a utility demonstration or a substitute for real data.

For an explicit losing field, deploy the same adaptive rule at t=(0,1,0),
using uniform q for any zero-valued pilot. Its final RB MSE is 1/15. Uniform
q with its own RB has MSE 1/18: the learned adaptive policy is 20% worse even
after conditioning. The positive floor preserves validity, not performance.

Another nontrivial counterexample concerns coverage/identifiability. With
three disconnected edges and B=4, at least one edge is not fully observed in
a realization. Keep all observed rows fixed; increase a count at an unobserved
endpoint while its partner program count is positive. The same observed path
can then correspond to arbitrarily different T. Positive sampling coverage
and unbiasedness do not make T point-identified by one observed sample. No
finite distribution-free confidence interval follows without a known count
bound or additional assumptions. No B=4 asymptotic or patient-level coverage
claim is imported from active-testing papers.

Likely losing regimes also include: pilot RNA contains only shared amplitude
and does not change relative edge-risk scores; sparse counts make its apparent
state mostly capture noise; source shift reverses the pilot-to-neighbor mapping;
the first two endpoints are spent on an uninformative pilot; the current
H-only joint law already captures useful spatial compensation; the fitted
parent-risk score does not improve final conditional risk; the strong biased
direct model wins; or sequential
latency exceeds the information saving. A shared positive multiplicative change
of all m_if cancels in (13), so predicting only global intensity is insufficient
to create adaptive selection.

## 7. Strong equal-information comparisons

The minimum new mechanism contrasts are adaptive RB versus the refitted
no-RNA-selection RB and uniform two-edge RB. The unfrozen parent-versus-RB
contrast can be calculated on the same histories without another fitted
object; it tests conditioning, not adaptation.

Keep every current frozen joint-design/packet/padded comparator relevant to
the same target/bank/B as an external fixed-method control, including the
current full_joint_molecular and full_joint_direct. Use their actual frozen
predictions if available and compatible; otherwise charge any freshly required
fit. Do not replace a strong existing arm with a weakened two-edge control or
silently select a favorable old source result. Their ninth-invocation efficacy
is not known or read by this constructor.

Add a **same-adaptive-observations direct query predictor**. Start with the
accepted 362-column direct compiler: all six observed genes at each native
position, observation/occupancy masks, per-position PCA8, observable edge
products and geometry. Replace the 24 helper columns with nonnegative a_e(D_S)
from (14). Supply Z_RB and the no-RNA policy's same-S RB readout as its two
estimator features; the latter is a legal feature, not claimed unbiased under
the adaptive law. Append p(D_S), giving 363 columns. Append 24 conditional
moment summaries, in original cardinal slots:

    u_f(D_S)=mean_{i in J(S),i!=f} exp(theta'phi_if),

with a structural mask/zero for nonexistent original edges, giving 387 columns.
There are at least two induced edges in a supported S, so the mean is defined
for every existing f. These summaries use only available S-pilot rows and H.
Frozen policy state is available to the comparator; the candidate's useful
readout is not withheld. All learned feature scaling stays inside training.

Fit source/ROI-balanced ridge with unpenalized intercept and fixed lambda=1
on the other standardized columns. Use exact final-set weights w_R*p_R(D_S)
under the candidate's ACTUAL RNA-adaptive law, not an H-only marginal law or
uniform observed-set weighting. The training full field may enumerate all
histories to build this distribution; deployment may not. Retain census mass,
with known-T bypass and zero census prediction loss. Accumulate weighted normal
equations in blocks; persist scales, coefficients, actual weights and cost.
This is explicit stacked fitting on the existing training bank, not cross-fit
evidence. A biased direct estimator can legitimately win raw MSE. Its finite
feature class is a strong specified comparator, not the Bayes-optimal oracle.

All arms spend the same six genes at B unique active endpoints and the same
paired fitting boundary. Two-round RNA access is the changed capability; it
adds a sequential decision/latency requirement even though scalar assay entries
are unchanged. Physical purchase/turnaround equivalence is unmeasured.

## 8. Deployment boundaries, persistence and compute

The old instruction to seal every complete target law before any target RNA
cannot apply to an RNA-adaptive experiment. Preserve its purpose through a
different explicit boundary: seal the policy, all fitted state, H contexts,
geometry, pilot law, padding rule, limits and comparator models before any
held RNA decode. Then each fresh acquisition journals its conditional law
after pilot read and before F read. Future held RNA cannot alter that law.

The retrospective evaluator may decode a held field once inside its isolated
simulator. It supplies typed pilot rows first, then only newly requested
F/padding rows, with an allowance counter for unique endpoints. The policy
has no arbitrary-ID callback, full-truth pointer, other-replicate cache or
target scale. Final RB receives exactly H+frozen policy+D_S and can be checked
by replacing/removing the S-external simulator counts without changing it.
All predictions and history probabilities persist before separate full-truth
scoring. Exact enumeration across hypothetical acquisitions cumulatively uses
the field; B=4 remains a per-acquisition budget, not total experimental cost.

Persist no-pickle state: original gene/query/support/denominator identity;
PCA and train-only H/RNA scaler ancestry; feature schema/order; theta, sigma,
lambda, radius, fit objective/gap/status/work; graph and native ordering;
uniform pilot/floor/padding rule; effective conditional q and its pilot-only
input identity; requested IDs, unique-endpoint budget and typed receipts;
final S, compatible histories, weights/p, nonnegative final a, parent/RB/direct outputs;
RNG state and two-stage event ordering; all fallbacks, unresolved states and
finite-precision residuals. No user credential or source identity is changed.

Dimension/resource bounds, without a timing claim:

* One fit has d=260 parameters. A full ROI supplies at most 24*23=552 pair
  records. The current 67-fit-ROI card implies at most 36,984 such records,
  not independent observations. A dense float64 feature matrix would be
  76,926,720 bytes; stream/recompute it if preferable. Gradient work per pass
  is O(number_of_pairs*d); no 260-by-260 matrix is required.
* One acquired pilot requires <=23 score evaluations and one <=23-item sort.
  Final RB needs <=4 such vectors and <=12 histories. An H representation is
  compiled once per ROI; no deployment fit or FW iteration exists.
* On a full 4x4 grid there are 104 ordered edge pairs sharing a vertex and
  448 disjoint ordered pairs. Sharing pairs have 13 possible padding choices;
  hence 104*13+448=1800 histories. The existing geometry counts imply
  534+104+9=647 final sets with at least two edges. These are symbolic counts,
  not newly executed enumeration or runtime measurements.
* Exact evaluator and direct-fit work can still dominate. Each training final
  set recomputes legal adaptive probabilities and the 387-feature normal
  equations. Cache only within a simulator/training field with explicit
  ancestry; never transfer RNA-derived caches into another hypothetical
  acquisition. Charge the direct fit and exact scoring, not only online q.

For incomplete graphs derive all counts from the actual retained edges and
active endpoints. Shared endpoints reduce newly needed rows, then padding
restores the same budget. Disconnected components remain accessible because
q has global support. No disconnected/low-degree ROI is discarded. Finite
counts must fit the declared numeric representation; overflow is an explicit
data/implementation failure, never a silent zero or clipped scientific target.

## 9. Conditional next implementation and smallest actual discriminator

**Do not start this candidate's implementation or real invocation merely
because this note exists.** The hub first observes and integrates the current
joint-design evidence; the user retains scientific-mainline ownership. This
note supplies a ready alternative if that evidence and the fixed-law question
make RNA-adaptive acquisition worth testing. H-only improvement remains open.

If the hub selects this mechanism for the next authorized slice, use a new
namespace rather than editing any executed source. The complete interfaces are

    fit_conditional_contrast(training_ROIs, frozen_PCA) -> MomentState
    prepare_geometry_and_H(H, catalogue, MomentState) -> PreparedContext
    select_pilot(PreparedContext, rng) -> TwoEndpointRequest
    select_second(PreparedContext, typed_PilotCounts) -> ConditionalLaw
    finish_request(ConditionalLaw, rng) -> FAndPaddingRequest
    reconstruct_final(PreparedContext, typed_FinalCounts) -> RBPrediction
    fit_direct(training_ROIs, adaptive_policy) -> DirectState.

Constructed verification should cover the actual theorem boundaries: exhaustive
tiny-history expectation and RB variance; the analytic three-edge gain and loss;
constant/all-zero fields; raw negative parent values and nonnegative final
values; inverse-weight/convex-average identity; census/edge-empty/
incomplete disconnected geometry; exactly B unique endpoints; only pilot RNA
entering q; outside-S RNA invariance of RB; nonuniform padding weights; score
and gradient formulas; water-filling KKT/floor; parent bound and final convex weights;
native-coordinate permutation; sealed policies and staged assay logs; saved
and reloaded state reproducing probabilities and estimates. These are proposed
source checks, not scientific evidence or checks executed in this task.

Then prepare one prospective finite actual comparison on the unchanged bank,
with the same source/ROI weighting and unavailable/census mass. New fits are
the shared scalers, adaptive moment model, no-RNA moment model and adaptive
direct model; every closed solve, gradient/line-search step, inherited object
and enumeration cost is charged. Source-only constructed timing must determine
the resource card before any held numerical input. No current or old config
retry, changed ceiling, extra source, gene, B or geometry rescue follows here.

Primary mechanism question: does using pilot RNA to choose the remaining
endpoints improve exact source-equal ROI MSE beyond the separately refitted
no-RNA selection policy, and does its final estimator beat the strongest
same-budget existing/direct alternative? Freeze the chosen screen before fit/
held decode. A concrete proposed screen, consistent with the user's substantial
gain criterion, is >=20% lower source-equal MSE against each decisive fixed arm
and strictly lower MSE in every adaptive evaluation source. This is a suggested
new development screen, not an inherited release, clinical threshold or
statistical significance claim. It is intentionally more demanding than the
toy's 17.77% mechanism separation.

Report all absolute/relative source and ROI risks, bias/variance, parent
negative-output frequency and final range checks, q movement from the no-RNA/uniform controls,
parent-to-RB reduction, fit gaps/fallbacks, total cost and sequential latency.
Average histories within ROI; do not treat trajectories as patients. No broad
benchmark expansion is warranted if adaptation fails its matched contrast,
if only the new reconstruction explains improvement, or if a strong direct/
fixed-law method wins. Preserve that outcome and change the responsible
mechanism rather than tune this floor, penalty, radius, genes or budget.

## 10. Sources, actual reading depth and novelty boundary

The existing `knowledge/reading_index.jsonl` was searched first. Its relevant
recent sampling detail is routed through the v005 packet rather than indexed
as a new primary-paper entry. Read the frozen v005 `network_sampling.md` and
`sampling_control.md`, the current fixed-law construction and prospective card.
No current execution artifact was consulted. The original-author Thompson
preprint's local page-13/14 text extraction was then read directly.

| Primary source | This task's actual reading | Borrowed operation / consequential change |
|---|---|---|
| Steven K. Thompson, *Adaptive Cluster Sampling*, [1989 original-author preprint](https://www.math.ku.dk/bibliotek/arkivet/preprints-fra-ims/1989/preprint_1989_-_no_5_thompson__steven_k._-_adaptive_cluster_sampling.pdf); [JASA 1990 version](https://doi.org/10.1080/01621459.1990.10474975) | Existing packet plus original preprint PDF-page-13/14 text; final published full text and all examples not reread | Condition an unbiased parent on the final labelled sample. Unequal adaptive/padding probabilities in (7) are explicitly derived here; no equiprobable-history shortcut. |
| Kossen, Farquhar, Gal and Rainforth, [*Active Testing: Sample-Efficient Model Evaluation*, ICML 2021](https://proceedings.mlr.press/v139/kossen21a/kossen21a.pdf) | Original PDF text, Sections 2-3.4, equations 3-9 and Algorithm 1; no code, supplement or reproduction | Observed labels can update future stochastic acquisition while valid weighting preserves the finite-pool target. Its item budget is not an endpoint budget. |
| Francois Caron, [*Prediction-Powered Active Testing*, arXiv:2607.08347v1, 9 July 2026](https://arxiv.org/html/2607.08347v1) | Original HTML Sections 2.1, D.1, E.2-E.4; equation/proof passages for conditional expectation, second moments and myopic proposals. No code/reproduction/full empirical audit | The score must target the square root of the predictive second moment for this variance objective, rather than substituting an expected absolute residual into an oracle formula. Predictable residual and overlap arguments inform (3)-(5). Its asymptotic intervals are not transferred to B=4. |

Farquhar/Gal/Rainforth, *On Statistical Bias in Active Learning*, was located
through the original OpenReview record; that PDF returned a browser challenge,
and the arXiv PDF request failed. It was not newly deep-read and supplies no
independent proof citation here. The derivation above is self-contained; LURE,
importance sampling, predictable difference estimation, positive-probability
exploration, convex quasi-likelihood and Rao-Blackwellization are established
foundations. A read-only critical-math delegate independently checked the
conditional estimator, adaptive-history computability and analytic examples.

The task-specific proposal is the full fixed-budget endpoint protocol, learned
pilot-conditioned contrast score, bounded conditional correction, exact
RNA-dependent final-observation reduction and matched direct comparison.
Meaningful novelty remains a **hypothesis about useful measured capability**.
Neither first use of adaptation, new probability-sampling theorem, field-wide
priority, universal superiority nor scientific gain is claimed.

Constructor ownership ends with this note and its same-stem JSON receipt.
No canonical file/index, execution source, existing worker artifact, raw input
or system memory was edited. Final status: **COMPLETE_STOPPED**.
