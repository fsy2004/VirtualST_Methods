# Native patient-predictive molecular regression: complete next construction

2026-10-18 / HUB V013 / critical helper `/root/native_transfer_math`.
Status: COMPLETE_STOPPED mathematical construction, proposed for NEW implementation.
This packet performs zero scientific calls, imports, model constructions, fits,
tests, array/original-input reads, server operations, or Git operations. Ownership
is limited to this file and its companion JSON. It does not select a final mainline
or reopen the closed NativePSD card/source/output.

## 1. Evidence and changed mechanism

Closed card `5287346c3c5a89d207a4e6423993620a5ee9dc22f408eae1c8e660c8df2b7b41`,
source `202b1445f489621135ff9ff5a6dbbdd3ebf719b48e98442607c9c8f297b8384b`,
has 216 frozen pins. Its fixed reference-profile versus softplus-direct primary
mean case-relative raw-MSE reduction is -19.8058183886%; direct PSD's explanatory
+11.2974785792% remains below the strictly greater than 20% minimum. No primary
swap follows from this construction.

The complete frozen model/training/solver/reference/moment source was read.
The former route fits independent full 34-by-34 PSD heads per gene, anchored to
fitting densities, on .8 reference-on/.2 reference-off TRAIN raw risk, then accepts
adapter updates by decreased profiled TRAIN objective. The fitted reference values
are wholly patient-excluded and lawful; exclusion does not guarantee transfer.

The METHOD saved-JSON diagnosis gives reference-profile final on-MSE175.1832,
mixture175.2133, held148.6994, zero accepted adapter updates, and conditional
penalized-head gap0.0008578626. Reference BP has fitting on-MSE212.8113 and
held134.7302. Different selected penalties and trajectories preclude a pure solver
causal comparison. Two final reference adapter trials provably worsen the
conditional profile value within their numerical certificates; the third trial
expires after its head returns. Another inner fit has a real candidate-reuse
opportunity after incumbent-bound refinement. Thus runtime/step geometry and
predictive transfer concerns coexist; tighter head optimization alone is not the
demonstrated remedy, and a failed head does not establish absence of H signal.

Root's saved masked-residual identity yields case-equal direct-PSD MSE118.4733 =
61.8527 gene-mean residual component +56.6206 centered component, versus reference
148.6994 =88.6306+60.0688. About88.6% of their excess is gene-mean residual error.
This localizes error without identifying depth, tissue composition or assay cause.
No held-derived correction is applied.

**The replacement is a patient-predictive, coupled regression estimator.** It
retains the frozen H directions supported by fitting covariates, represents
between-patient H context and within-patient spatial variation separately, shares
gene readout structure with a full residual escape path, and learns that structure
by predicting an excluded fitting patient through an exact inner quadratic solve.
Patient residual offsets are shrunk only in that inner solve and disappear from
query prediction. This changes the estimator and representation-learning target;
it is not a rho/rank/cap/seed rescue of NativePSD.

## 2. Target, inputs and native geometry

For patient p, atom features H_p in R^(J_p x1536) are frozen image features with the
same declared encoder/context/transform identity in every arm. Native weights
A_p are nonnegative with a_s=sum_j A_sj>0. Y_sg are OBSERVED captured counts in the
fit-defined panel, and M_sg are original observed-entry masks. Zeros are observed
values; missing entries can be NaN and must be masked before arithmetic.
The output is a nonnegative prediction of the native conditional count mean,
judged by patient-equal raw count MSE. It is not absolute molecule abundance.

Use exactly v_s=sum_j A_sj e(H_j)/a_s, where e(h)=h/max(||h||_2,1e-12).
No target-dependent normalization, RNA total or fitted query scale enters e or v.
Current unit bags have a_s=1. General positive mass multiplies the native readout
below; it is never silently discarded or renormalized to a different count target.
All row/atom IDs, duplicate-edge behavior, geometric bounds and feature identity
retain the existing validated support contract.

Each case receives an immutable **16-support H-context pack** before outcomes.
Sort the frozen available native support IDs by
SHA256(`native-transfer-context-v001|20261018|case_id|support_id`), lexical IDs for
ties, and take16. Reject fewer than16; do not duplicate pads or use observed RNA
availability/QC counts to choose context. Fitting cases have the same16 available
fitting supports, so all enter context. Scored cases have32 frozen available
supports;16 form context and all32 remain scored. These support inventories are
already conditioned on their declared source selection; this is not a whole-slide
or RNA-independent tissue-sampling claim. Context positions and their hash must
be saved before labels are scored. The context feature is

    m_p = (1/16) sum_(s in context_p) v_s;   d_s = v_s - m_p.

Compute m_p once from the declared pack, not from a prediction minibatch or from
the subset requested by a caller. Queries must supply that pack's H/geometry as
well as the requested supports. Missing context is an input-contract error.
This avoids a 16-versus32 averaging-count shortcut while retaining the limitation
that context is a sampled native-support distribution. No extra image acquisition
or full-slide access is assumed. The context is per case; multi-case patients
must remain grouped in partitions and receive a prospectively fixed case/context
weighting extension before such data are used.

## 3. Fitting-only complete H span and relative adaptation

For an inner-head fitting patient set S, independently reconstruct every learned
preprocessing ancestor using S only. Let P=|S|, N=16P and mbar_S=P^-1 sum_p m_p.
Compute thin SVDs of the P-by1536 matrix with rows m_p-mbar_S, and the N-by1536
matrix with rows d_s. Let V_b and V_w contain ALL numerically nonnull right
singular directions, with the fixed float64 threshold

    tol = max(number_of_rows,1536) * eps_float64 * largest_singular_value.

Retain singular values strictly greater than tol. Zero matrices have empty
bases. Store singular values, tolerance and rank; no selected rank or numerical
floor is tuned on RNA. A threshold-borderline rank is reported, not silently
changed. Signs follow largest-absolute-loading-positive with lexical coordinate
ties; repeated singular subspaces may rotate without changing the isotropic
branch estimator. All bases are fixed statistical preprocessing for that S;
there is no SVD/basis gradient or pixel/encoder adaptation in this slice.

Let s_b^2=P^-1 sum_p ||m_p-mbar_S||^2 and
s_w^2=P^-1 sum_p (1/16)sum_(s in p)||d_s||^2. A nonempty branch is divided by
its own positive RMS; an empty branch has no columns. An exact-zero scale with
nonempty rank is rejected. No query statistics estimate either scale. Define

    x_s = a_s [1,
               beta_b (m_p-mbar_S)^T V_b / s_b,
               beta_w d_s^T V_w / s_w].                         (1)

The signed native density anchor is fitted under the SAME raw-risk weights:

    w_sg = G M_sg / (P n_obs,p),
    q_g = sum_s w_sg a_s Y_sg / sum_s w_sg a_s^2,
    y_sg = Y_sg - a_s q_g.                                    (2)

Here n_obs,p counts all ORIGINAL observed entries in that patient's selected panel,
before any duplication; G is the episode panel size. Require n_obs,p>0 and at
least one fitting observation per selected gene. At unit mass and complete
masks, q is the patient-equal mean used in the early proposal. Equation(2) also
defines it correctly for arbitrary masks and masses. q is an anchor, not a
query calibration. The intercept in (1) remains penalized and can correct q.

Since fitting16=context16, rank(V_b)<=P-1 and rank(V_w)<=N-P, so k=dim(x)<=N<=64.
This keeps every fitting-supported direction of the stated two-branch LINEAR H
model, not every possible image signal or nonlinear token interaction. Projection
of query directions orthogonal to fitting spans is the ordinary zero-ridge-weight
extension for this family. Novel morphology outside that span remains a losing
regime. Mean and within branches can overlap in original H space but have distinct
readout coefficients; their roles do not constitute identified biology.

## 4. Coupled inner estimator with fitting-only patient offsets

Let X be N-by-k, Z_sp=a_s 1{patient(s)=p}, L be G-by-r with fixed r=4, and solve
for C in R^(k xG), V in R^(k xr), D in R^(P xG):

    J_S(C,V,D;theta) =
      1/2 sum_g || W_g^(1/2) [y_g-X(C_g+V l_g)-Z D_g] ||^2
      + lambda/2 (||C||_F^2+||V||_F^2) + gamma/2 ||D||_F^2,     (3)

where W_g=diag(w_:g), l_g is the column transpose of row L_g, and lambda,gamma>0.
This is a unique strongly convex SIGNED quadratic problem for fixed theta.
It is not the minimization of the rectified training risk defined below.

B=C+VL^T is the transferable native readout. For fixed B, minimizing the C,V
penalty gives lambda/2 tr[B (I+LL^T)^-1 B^T]. Thus the gene geometry is full-rank
Omega=I+LL^T. C remains available for every gene: no gene is forced into a
four-profile nonnegative cone. The shared output factor is a regularizer, not a
claim of four biological programs or identified cell states.

D models shrinkable residual patient offsets after the H-predictable mean branch.
There is no hard subtraction of all patient RNA means. Given residual r_g,
D_g=(Z^T W_g Z+gamma I)^-1 Z^T W_g r_g. The H mean branch remains able to explain
between-patient molecular biology; gamma controls how much unexplained fitting
offset is absorbed. Because D is zero at query and outer loss is queried on
other patients, removing predictable biological variation is penalized by the
actual deployment prediction objective. This is a modeling incentive, not an
identifiability or invariance guarantee. An arbitrary RNA library-depth multiplier
independent of lawful H/context cannot be recovered for a new patient; the model
can only learn a distributional conditional mean under the fitting population.

## 5. Exact masked Schur solve and differentiation

Do not form an (kG+kr+PG)-square Hessian. Define F=[X,Z],
R=diag(lambda I_k,gamma I_P), and for each gene

    H_g = F^T W_g F + R,
    E_g = F^T W_g X,       b_g = F^T W_g y_g,
    K_g = X^T W_g X - E_g^T H_g^-1 E_g,
    u_g = X^T W_g y_g - E_g^T H_g^-1 b_g.                       (4)

All H_g are SPD even if that gene is missing in an entire patient. The Schur
system for column-major vec(V) is

    [lambda I_(kr) + sum_g (l_g l_g^T) tensor K_g] vec(V)
          = vec[sum_g u_g l_g^T].                             (5)

Then recover [C_g;D_g]=H_g^-1(b_g-E_g V l_g). Use float64 Cholesky/triangular
solves, never explicit inverses; cache factors within the forward/backward
transaction. Equations(4)-(5) solve (3) exactly in arithmetic, for arbitrary
observed masks, without gene-wise imputation as observations. Invalid unobserved
payloads are replaced only after applying the mask. No hidden jitter, diagonal
repair or spectral projection changes (3). A numerical failure aborts that
proposal with a receipt; no finite CG solve is relabeled exact.

Verify the original (unprofiled) normal-equation residual r over C,V,D and report

    J(v)-J(v*) <= ||r||_2^2 / [2 min(lambda,gamma)].             (6)

This is the conditional signed-quadratic certificate only. Numerical tolerances
must be checked on the actual residual and relative scales; kappa/Cholesky failure
is reported. It does not certify meta stationarity, raw-risk optimality, patient
transfer or an outer-gradient error without the relevant derivative bounds.

Differentiate through the actual Cholesky solves in (4)-(5); X depends only on the
two scalar beta values after its S-only bases are fixed. The equivalent implicit
formula is H_inner dv*/dtheta = -partial_theta grad_v J; for outer gradient, solve
H_inner a=grad_v L_out and use partial_theta L_out-a^T partial_theta grad_v J.
Autodiff and implicit expressions must agree on a tiny independent dense example.
All derivatives include how L changes both the readout and its inner solution.
The former fixed-head envelope partial derivative is insufficient for this
excluded-patient objective.

## 6. Actual native output and positivity

For any query, use the head from OTHER fitting patients or the final all-fit head:

    signed_sg = a_s q_g + x_s B_g,
    mu_sg = max(0,signed_sg).                                 (7)

There is no query D, RNA calibration, teacher, posterior or new head fit. Raw count
regression requires nonnegativity; exact zeros are legal and no epsilon is added.
For Y>=0, (max(0,s)-Y)^2 <= (s-Y)^2 pointwise. That elementary projection fact
does not make the signed ridge solution the optimizer of rectified risk.
Outer training and all scoring evaluate (7), with derivative0 at s=0. Save the
fraction rectified and both signed/projected risks as diagnostics; dead negative
scores can impair outer gradients and must not be concealed.

Rectification is AFTER native aggregation. Therefore the model does not promise
positive atomic densities or additivity across arbitrary unions/refinements of
supports. Its capability is prediction on the declared native protocol; fine,
cell, arbitrary-resolution and conserved-mass claims are excluded. The exact
native A mapping and its scale remain part of (1) and (7).

## 7. Patient-predictive outer training and complete nesting

Theta comprises log beta_b, log beta_w, log lambda, log gamma and the gene-indexed
L rows. Initialize beta_b=beta_w=lambda=gamma=1. L is nonzero to avoid the zero
factor's zero first derivative: initialize four entries per gene deterministically
from the first four signed 32-bit SHA256 blocks of
`native-transfer-L-v001|20261018|gene_id`, interpreted little-endian and divided by
2^31, then multiplied by0.1/sqrt(G_owned), where G_owned is the fixed number of
gene rows owned by that outer boundary; no RNA-derived factor initialization.
Parameter bounds are
beta_b,beta_w in[1/4,4], lambda,gamma in[.01,10], and ||L||_2<=2. Hence every
output covariance eigenvalue stays between1 and5. These are prospective design
constants for the new slice, not efficacy-selected settings.

For an outer-training boundary T, every meta episode holds out one whole patient
p in T; S=T\{p}. Rebuild panel, q, H spans and scales using S only, solve (3),
then predict p with (7) and p's lawful H context. Query RNA enters only the outer
supervised loss and its gradients. Let c_T^2=max(1,patient-equal mean observed Y^2
on T's final panel), used only to make the OUTER objective dimensionless:

    L_meta(theta;T) = (1/|T|) sum_p rawMSE_p(mu_(T\p),Y_p)/c_T^2
                      + 1e-3 R(theta).                        (8)

R is the mean squared displacement of the four log scalars from0 plus
||L-L0||_F^2/(number_of_owned_gene_rows*4). Log bounds stay explicit. c_T is an
outer-training supervised scale; it never enters an episode's inner head,
H features, q, deployed scale or reported raw endpoint. Report raw meta-risk
separately. Meta queries are training examples for theta, never held evidence.

**Panel nesting is explicit.** Use the same source-native panel ranking rule as
the old runner, refitted separately on S (top128 available observed genes, ties
lexical). The outer T panel is independently fitted on T. Theta owns L rows by
gene ID for the union of these episode panels and the T panel, initialized by
gene hash; the normalization above uses this fixed union. Each episode restricts
L and scores its S-defined panel. Genes absent from every episode retain their
initial rows until the final T head. This heterogeneous-target meta objective is
not the risk of one common128-gene panel. It avoids using a meta query's RNA to
choose its inner target panel; all of T still legitimately supervises theta.
An L spectral constraint is applied to the whole owned union, so every restricted
panel satisfies the same bound. No target-gene ID leakage claim is inferred from
an assay annotation's known gene inventory.

For any outer validation patient v in the four fitting patients, train the entire
algorithm (including meta theta) afresh on T=F\{v}; its internal episodes use
S=F\{v,p}, i.e. two patients in this micro. The outer v is absent from every
learned preprocessing, parameter, panel and nuisance ancestor. Evaluate v once
on the T-defined panel and freeze any prospective control/checkpoint selection
rule before this evaluation. After selection, retrain theta on all F with its
three-patient inner heads, then fit ONE final four-patient head and freeze it.
E1/F1/G2/H1 RNA enters only the saved-prediction scoring stage once. Existing
viewed E-H outcomes make this adaptive development, never fresh confirmation.

The minimum new candidate has ONE fixed configuration, so outer LOPO is a
development diagnostic rather than a hidden hyperparameter search. Do not select
between meta/ERM or rewrite the primary using its results. If more controls are
proposed before a new card, the count and selection loss must be frozen and every
whole nested training repeated; no warm-start parameter information crosses an
outer validation boundary.

Finite outer algorithm: precompute S-only bases/panels once per episode; start
from common theta0; compute (8) and its complete gradient through all episode
heads; take bounded projected gradient proposals in log coordinates and L.
Normalize the four-scalar gradient block and the L block separately by
max(1,L2/Frobenius norm), so a proposed block displacement is at most eta.
Use eta0=.1 and at most6 halvings, accepting only a finite fully recomputed
objective with actual positive directional decrease and Armijo coefficient1e-4.
Project scalar boxes and the L spectral ball; charge projection SVDs. Stop after
20 accepted outer iterations, the first exhausted trial set, a zero projected
direction, or the prospective wall cap. Save the latest verified complete theta
and its objective/cost transaction; an expired proposal never replaces it.
Reserve time for the final all-T head/composition/export from that same measured
profile; if no complete final head is produced, report NO_COMPLETE_PREDICTOR and
do not score a partial substitute. The wall cap is chosen from a constructed
measured-shape profile BEFORE any actual outcome and belongs to the NEW card.
No old45s cap is extended/reused as
a rescue. Convergence of the nonconvex outer problem is not claimed.

## 8. Deployment state and information boundaries

Persist the selected final panel/order; base/feature/geometry identities;
context rule and context protocol; e normalization; final SVD bases/singular
values/tolerances; mbar and scales; q, beta values and B; dtype/shape/contracts;
all fitting patient identities and preprocessing provenance; exact source/config
pins and training receipts. For deployment, L,C,V,D, training targets and optimizers
are unnecessary once B is composed. Keep them only in a separate fit-state audit
artifact if needed, with D unavailable to the prediction API. Inference must
work in a fresh process from H/geometry/context plus saved predictor only.

A new image computes e, exact support v, fixed-pack m, saved-basis x, and (7).
No retrieval bank is added in this slice; output coupling is learned from paired
training data. Test target-throwing proxies, new patient IDs, reordered supports,
chunked prediction and context-invariant subset calls. Patient grouping belongs
to metadata and partitioning, not a learned new-patient ID feature.

## 9. Cost, controls and the smallest informative discriminator

For P=4, N=64, G=128, D_H=1536, r=4, k<=64:
gene solves have order(k+P)<=68 and the coupled solve order(kr)<=256. This is
not an8192-by8192 dense factorization. Principal arithmetic per head is
O(G[(k+P)^3+N(k+P)^2+(k+P)^2 k]+G k^2 r^2+(kr)^3);
the normal/gradient solve uses comparable orders. Gene factors cost at most
128*68^2 float64 entries (~4.7MB), the coupled Hessian256^2 (~0.52MB), and
preprocessing stores modest N-by1536/basis arrays. Autograd intermediates and
the frozen H cache must be measured, not inferred from these lower-order storage
figures. One SVD preprocessing per distinct boundary costs O(D_H N^2), with no
per-outer-update SVD of the1536-dimensional image basis.

One meta-gradient requires P inner heads; every acceptance trial recomputes P.
One20-accepted-iteration fit with six attempted trials per iteration has at most
P*(1+20*(1+6))=141P head calls before its final all-T head (actual caching may
reduce this bound). Nested4 outer diagnostic fits plus the final fit are real
fitting work; charge every inner solve, Cholesky, projection, gradient, objective,
H/context preprocessing, final composition, reload and prediction. No speed claim
follows until measured. Exact low-dimensional algebra makes this feasible in
principle, not a measured guarantee of server cost.

Three indispensable NEW matched estimators share H, context16, panels, A/masses,
source/patient splits, loss units, precision and prospective resource accounting:

1. **Candidate meta:** equations(1)-(8), learning theta by other-patient prediction.
2. **Same-forward ERM:** same parameter family, preprocessing, q, inner solve,
   constraints, initialization and final deployment; replace(8)'s episode risk
   with raw risk on T using its all-T solved head, with D OMITTED from that scored
   prediction exactly as at deployment. This isolates outer predictive training
   topology as far as finite optimization permits. Report differing solve counts
   and both optimization curves; equal steps are not equal compute or optima.
3. **Direct ridge:** same support-H/context geometry and SVD spans, L=0, D absent,
   beta_b=beta_w=1, lambda=1, no outer optimization. This recognized simple
   statistical comparator tests whether the elaborate learner adds value. Report
   q-only prediction from (2) as a zero-fit readout diagnostic, not a tuned model.

Retain a contemporaneous credible softplus-direct primary only if a NEW card
prospectively names it; the old saved comparison cannot be silently reused as a
matched experiment when context/preprocessing changed. Recommendation: new
softplus-direct as the useful-pipeline primary for continuity, direct ridge and
same-forward ERM as explanatory comparators. Root/user owns the actual new card,
including that choice; this packet does not freeze a retrospective primary.
The strict >20% mean case-relative raw-MSE minimum and approximate30% target stay
in force, with all case values and no3-of4 hard gate. A primary pass does not
automatically establish a meta-learning contribution over the direct controls.

Computational discriminator before any actual fit: one tiny masked unequal-mass
problem compares (4)-(5) to an independently assembled dense normal system;
compare C,V,D,B, objective, residual/gap and implicit/autodiff/finite-difference
gradients away from ReLU kinks. Include a missing entire patient-gene, zeros,
masked NaNs, rank-deficient H, zero between/within branch, and PSD/conditioning
failure without silent repair. Test exact native A pooling, reload identity,
no query-RNA access and fixed context under query batching. One constructed
64-by128-by1536 profile measures complete forward/backward/memory costs. These
are computational evidence only, not efficacy.

Smallest learning discriminator: an invented multi-patient law with a shared H
local effect plus an H-predictable patient mean and residual patient offset;
also an equal-H/independent-count-scale counterexample and unrelated-gene case.
Freeze finite data/budgets before generation. Compare candidate/ERM/ridge/oracle
only to establish the intended mechanism and its failure boundary; do not tune
the actual candidate until a chosen synthetic win. These checks are to be run
by the implementation owner, not performed in this packet.

Smallest actual discriminator is ONE NEW prospective four-fit/four-held adaptive
micro on the frozen source/support/panel protocol, with all new model predictions
persisted before one held score access. Report raw count risk and the descriptive
gene-mean/centered decomposition, rectification, fitting/meta/outer-LOPO curves,
normal residuals, all cases and total costs. No new cohort or larger download is
needed to distinguish these computations. The primary cannot change after seeing
the new outcomes; failed old cards and all failed/new fits remain preserved.

## 10. Assumptions, losing regimes and source credit

Possible benefit is lower finite-patient variance and more appropriate transfer
of H-predictable gene means, learned against actual excluded-patient error. This
is a hypothesis. The model may lose when nonlinear molecular effects lie outside
the two linear H branches, rare morphology is outside fitting spans, genes have
incompatible predictive structure, only two-patient inner episodes are unstable,
sampled H context poorly represents a case, clipping kills useful gradients,
patient nuisance absorbs true signal, or source count depth is independent of H.
It can overfit the four training patients at the meta level. No covariance,
context or nuisance coefficient is a causal/biological parameter.

Foundation credit, based on original targeted reads:

- Bertinetto et al., *Meta-learning with differentiable closed-form solvers*,
  ICLR2019, sections3.1-3.4/equations1-6 and AppendixB: differentiating predictive
  episode loss through ridge and using sample-space algebra are existing methods.
  Their new task receives labeled support; our deployed patient receives none.
  Here the labeled support is OTHER fitting patients and the final head is frozen.
  [Author PDF](https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/bertinetto19meta-learning.pdf)
- Dinuzzo and Fukumizu, *Learning low-rank output kernels*, ACML2011,
  sections2-5/equations1-5: separable input/output kernels and factorized output
  regularization are existing foundations. We retain a full isotropic residual,
  and learn coupling by patient-predictive raw-count risk; no new output-kernel
  theorem is claimed.
  [Original PMLR paper](https://proceedings.mlr.press/v20/dinuzzo11/dinuzzo11.pdf)
- Dinuzzo, *Learning Output Kernels for Multi-Task Problems*,2013, section2.1/
  equations1-2: arbitrary missing output components and weighted output-kernel
  regression are established. The Schur derivation here specializes a finite
  positive-ridge hierarchical linear model with patient offsets to our support
  geometry; it is not credit for inventing missing-output regression.
  [Author preprint](https://arxiv.org/pdf/1301.3816)

The root's additional distributional-transfer literature intake may support the
H-context interpretation; no unreceived theorem or clinical effect is assumed
here. Full source-to-task differences are in the equations above. No claim of
novelty, efficacy, unbiased validation, absent-H signal, independent confirmation,
fine resolution or journal readiness is made. Final scientific mainline remains
user-owned. **STOP: only these two new construction records were written.**
