# Lane A original: pooled nonlocal signed native relations

Status: ONE_TEXT_ONLY_FINITE_ESTIMATOR_OPTION, NOT_SELECTED, UTILITY_UNKNOWN.
D140 / PLAN4.76. One original, zero conceptual revisions. No implementation,
scientific import, numerical payload, fit, oracle, forward, resource fixture or
card is released. Root 01a0f8b4-ad43-7ec2-b3fc-a6fc11a64087 owns core/source/cards/Git.
The companion JSON records the exact assignment, source pins and reading limits.

## Result and consequential hypothesis

Consider a small, convex estimator of image-conditioned signed relations among
ALL measured native image supports, followed by their complete-graph potential.
The finite change is the nonlocal forcing and its pairwise statistical objective,
rather than another anchor/gauge solver. It is also exactly a restricted bilinear
conditional native field. That native formulation and a direct signed-edge kernel
treatment are essential absorption controls. This is a conventional relation /
set-conditioned regression increment, with no priority, new primitive or theorem
claim.

The explicit hypothesis is that local native-neighbor correction labels can miss
between-component or distant repeated-morphology contrast information, while the
complete image distribution helps estimate transferable contrasts. The hypothesis
has NOT been observed in the current graphs or isolated as a cause of V2 harms.
Complete-graph molecular relations are supervised computational pairs, not new
physical observations or an assertion of molecular interaction. Neighbors, spatial
geometry and full image context must also be available to the native challenger.

The actual guarded run produced no held field: first-fit fresh gap failure,
0 predictions, 115 unused fits closed. Its numerical failure gives no support to
this hypothesis and authorizes no solver repair. The actual V2 mean gain remains
40.961663539%, with only B1/E1 improving and A1/D1/F1/G2 harmed; the unchanged
4/6-win gate failed, and three fresh rivals remain UNKNOWN. Negative fitting
excesses in all eight selected outer fits do not establish held transfer.

## Object and information boundary

Keep y_pi=(CD3D+TRAC)_pi / entire section-specific published feature-catalog total
and beta_p=5000 a_p^T y_p. No changed denominator, assay, native support, fine
molecular location, region, report, or biological residual. All eight held native
fields are required; fixed V6 is A1/B1/D1/E1/F1/G2, with C1/H1 primary unavailable.
The frozen gradient a and its support are used only by the evaluator.

Fitting inputs: complete F-patient native embeddings and declared H&E depth,
anchored-tumor, tumor and stroma metadata; immutable native IDs/order; F-only native
fractions y and valid_native masks. Supervision uses all unordered pairs whose
two endpoints are valid within each fitting patient. No fitted patient is silently
dropped: fewer than two valid endpoints makes the role unavailable.

Deployment inputs: complete target native embeddings and the same declared
image/metadata objects, plus F-fitted nuisance objects. Neither target RNA, target
library/validity, molecular component mass, queried a nor target-fitted scaling
enters the predictor. Existing count-ID metadata may remain in the evaluator;
it is not a predictor feature or a molecular-validity selector. External pathology
annotations are declared extra H&E input. Encoder pretraining overlap remains
UNVERIFIABLE. Patient/source independence remains unconfirmed.

Text inspection confirms the existing FitTruth.fraction / valid_native interface
and its 1/5000 unscaling in load_truths. It does not grant a new native-RNA read.
Existing H/h/T/r report statistics alone cannot generally reconstruct the new
nonlinear-feature endpoint cross-moments. Root's separate metadata-only availability
audit and a NEW source/role/card contract are dependencies; no old card or validator
may be invoked for this proposal.

## Exact finite estimator

Let F be the fitting patients. Standardize each of the 768 embedding columns using
patient-equal moments over ALL F image sites, independently of native RNA validity:
mu=(1/|F|) sum_p mean_all_i e_pi; s_k^2=(1/|F|) sum_p
mean_all_i (e_pik-mu_k)^2. Drop exactly zero-scale columns; retain every other column.
Append the frozen image-only depth-with-anchored-mask convention and tumor/stroma/
anchor indicators. Apply the same patient-equal image-only scaling to appended
nonconstant metadata. No count_present, operator coefficient or measured library
is included. Call the resulting d-dimensional vector x_pi. For d=0 set z_pi=0.

Generate ONE fixed matrix R in R^(8 by d) with independent N(0,1/d) entries, using
seed42 and a prospectively recorded PCG64 + row-major standard-normal algorithm.
It is generated after d/order freeze and before labels; no seed, feature-width,
projection, bandwidth or feature-menu search. Set z_pi=tanh(R x_pi), entrywise.
R is a fixed finite representation, not an additional trained image encoder.
The trainable skew matrix A has exactly 28 upper-triangle parameters alpha_kl
(k<l), A_kl=alpha_kl, A_lk=-alpha_kl, A_kk=0. No parameter clipping/bounds.

Use the frozen-A-style F-only point baseline, shared unchanged by fresh rivals:
sigma_F=max(SD of patient-equal valid F fractions, 1e-6), c_p=mean_all_i x_pi,
q_pi=[x_pi,c_p]. Fit beta0 free and beta with objective
|F|^-1 sum_p |V_p|^-1 sum_i in V_p
(y_pi/sigma_F-beta0-q_pi^T beta)^2 + .01 ||beta||^2.
Return raw b_F(pi)=sigma_F(beta0+q_pi^T beta). This fixed point baseline is NOT
the audited tuned ROW; the latter remains a separate necessary rival.
Refit the baseline/scales within every declared inner/outer F role; in-sample
F residual labels are declared, without cross-fitting/debiasing claims.

Let r_pi=(y_pi-b_F(pi))/sigma_F on valid F endpoints.
For every pair i<j in V_p, oriented by immutable native ID, define
d_pij=r_pj-r_pi and h_A(p,i,j)=z_pi^T A z_pj.
Endpoint reversal changes both signs. Define m_p=|V_p|(|V_p|-1)/2 and fit

J_lambda(alpha) = |F|^-1 sum_p m_p^-1 sum_(i<j in V_p)
                   [h_A(p,i,j)-d_pij]^2 + lambda ||alpha||^2,
lambda in {.01,.1}.

Positive lambda gives a unique 28-parameter ridge minimizer. This is supervised
pairwise least squares with a task-specific restriction; no correlated-edge
likelihood, binomial-capture independence or new identifiability theorem is claimed.
Patient-equal weighting prevents pair count from becoming an inference unit.

No quadratic pair array is required. For each fitting patient, using valid
endpoints, accumulate n=|V|, s=sum_i z_i, S=sum_i z_i z_i^T,
t=sum_i r_i z_i, v=sum_i r_i and w=sum_i r_i^2.
For skew basis matrices E_k, the exact quadratic statistics are

H_kl = .5 tr(E_k^T S E_l S),   g_k = s^T E_k t,
sum_pair [h-d]^2 = .5 tr(A^T S A S) - 2 s^T A t + n w - v^2.

Thus alpha_hat=(|F|^-1 sum_p H_p/m_p + lambda I)^-1
               (|F|^-1 sum_p g_p/m_p).
Use a fresh finite/symmetry/SPD/normalized-original-equation-residual check in a
future source contract. Proposed normalized residual <=1e-10; failure means
computation uncertainty, without silent jitter/truncation/restart. No solve is
performed now. Alpha=0 is a valid no-signal estimator, not a failure fallback.

At deployment, pool zbar_p=mean_ALL_native_i z_pi. Set
u_pj=zbar_p^T A_hat z_pj; f_raw,pj=b_F(pj)+sigma_F u_pj;
f_pj=clip(f_raw,pj,0,1) ONCE. Predict complete native fields before any query.
The report is 5000 a_p^T f_p. A singleton/no-image-contrast patient gives u=0.
Raw mean(u)=zbar^T A zbar=0; clipping need not preserve it or offset cancellation.

Tuning is whole-patient: tuner B1 for held A1, otherwise A1; seven unique inner F6
and eight outer F7 roles; two lambda slots for every fresh tuned rival. Use clipped
tuner fixed-gradient loss. Exact ties choose first canonical slot (.01 then .1).
No near-tie tolerance, seed search, held-label tuning, patient filtering or new
graph/support/clip menu. These choices are prospective text, not a released run.

## Canonical tuple and exact relations

Object: one complete native fraction field with baseline mean and a shared
image-conditioned nonlocal signed-relation potential.
Conditioning: local H&E x and nonlinear full-native empirical image moment zbar;
declared H&E metadata, immutable native order; no target molecular input.
Objective: patient-equal valid-endpoint pairwise residual-difference ridge.
Estimator: fixed eight-feature image map, 28 shared skew coefficients, unique ridge.
Coupling: all native pairs through a complete-graph projection, equivalently zbar^T A z.
Inference: pool full image set, evaluate one native field, clip once, answer later.

For the complete graph with uniform edge weights, incidence D and sum(u)=0,
the established Hodge least-squares decoder of h gives exactly
u_j=n^-1 sum_i h_ij=zbar^T A z_j.
This identity is a correctness/attribution alias, not an efficacy rival or new
graph solver. [HodgeRank section5.1](https://arxiv.org/pdf/0811.1067v2) establishes
the weighted edge projection and minimum-norm potential; our specialized pooling
and quadratic expressions are hand derivations, not paper-provided biology.

Old D132 candidate2 learns a width8 nonlinear local-edge residual predictor and
uses (D^T W D+M)^-1 D^T W h. Its local labels cannot identify a residual constant
within each disconnected component. Old C changes the same-h decoder to a gauge;
it remains direct-Hodge identity and retains baseline component means. This proposal
changes h, supervision pairs, image-distribution conditioning and the finite fit.
It can learn cross-component relations; it does not magically identify them or
repair the old same-h gauge by another solver.

The native parameterization T_A(p,j)=zbar_p^T A z_pj is EXACTLY the same output
class and parameter count. Its coefficients on pair products are skew-restricted:
T=sum_(k<l) alpha_kl [zbar_k z_jl-zbar_l z_jk].
This is a conventional bilinear conditional native regression. A native implementation
using the induced pairwise objective is EXACT ESTIMATOR IDENTITY. Standard native
least squares on the same T changes fitting, not information/class/capacity.

If all native endpoints are valid, let u=zbar^T A z,
c_ij=h_ij-(u_j-u_i), rbar=mean_i r_i. Orthogonality gives

sum_(i<j) [h_ij-(r_j-r_i)]^2 =
 n sum_i [u_i-(r_i-rbar)]^2 + sum_(i<j) c_ij^2.

The extra cycle term is an image-dependent quadratic parameter penalty. It is not
a biological signal, uncertainty certificate or independent extra supervision.
If only V is valid, this identity applies on V with zbar_V and rbar_V; prediction
still uses zbar_ALL. That difference is a potentially serious selection/transfer
bias, explicitly unresolved; do not substitute target validity or delete target
sites to make the identity hold.

A full-context/native conditional DeepSets treatment contains this simple pooled
formula by construction; the present argument needs no unrestricted universality
claim. The original [Deep Sets](https://papers.nips.cc/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf)
representation theorem has countable-domain/fixed-size qualifications. The candidate
is a restricted finite estimator, not extra image information beyond an equally
informed native treatment. It lies within the older CS patient-conditioned field
family w(m), now with m=mean tanh(Rx) and a skew bilinear restriction; this is FAMILY
OVERLAP / CLASS INCLUSION, not identity to the previous product-kernel KRR fit.
[Marginal transfer](https://jmlr.org/papers/volume22/17-679/17-679.pdf) already uses an
unlabeled task distribution with local features. No transfer guarantee is inherited
for this adaptive one-source cohort.

It also overlaps C15's broader conditional-relation/operator concept; it is not
the executed four-basis C15 ridge or the full773 affine guard/query-risk estimator.
Their actual negative/untested meanings remain unchanged. The native conditional
mean is still oracle-sufficient for these linear squared-risk reports; possible
gain is finite estimation/representation bias and variance. EMPIRICAL ABSORPTION
is entirely UNKNOWN.

## Analytical witnesses and assumptions

Supportive possible behavior: two separated clusters, each with at least five
native supports, give a four-nearest-neighbor graph with no cross-cluster edges.
Every cluster has constant image code z_A=(t,0), z_B=(0,t), 0<t<1, equal size.
A_12=kappa/t^2 gives cross-cluster h=kappa, within-cluster h=0 and
u_A=-kappa/2, u_B=kappa/2. If the true standardized baseline residual equals these
constants, local residual-edge labels are all zero, whereas the complete-pair
representation can learn the missing contrast. Ridge shrinks a positive fitted
signal rather than giving exact truth. This witness explicitly builds in
image-identifiable transferable relation labels; the same-capacity native T can
match or outperform it. It proves no advantage against the required controls or
actual HER2ST defect.

Null: alpha=0, identical z or zbar=0 gives baseline. Pure cycle forcing has no
potential. If cycle energy vanishes and all endpoints are valid, pairwise fitting
is just centered native fitting up to its exact normalization/penalty. With
constant pooled context, T is ordinary restricted nonlinear-feature regression.
Exact native-with-induced-objective/Hodge code must tie, not be beaten.

Adverse: cycle penalty can suppress useful potential parameters; a native-loss
estimator may win. A stain/marginal reversal can reverse relations. Many pairs
repeat the same noisy endpoints and create no additional independent patients.
Validity-associated image distributions make zbar_V differ from zbar_ALL.
Adding image sites with changed context can change the full field even if the
regional molecular truth is unchanged. Identical permitted images with opposite
molecular contrasts cannot be identified. Baseline absolute means remain wrong
when wrong; final clipping can alter a globally centered contrast.

Assumption ledger:
- Transferable nonlocal signed contrasts are visible in x/z: CENTRAL UNTESTED;
  fail on hidden state/stain reversal; test final patient utility versus native/
  edge controls, without interpreting residuals as biological states.
- Eight fixed nonlinear image features carry the useful context: ARBITRARY FINITE
  REPRESENTATION; may be too weak; no feature-width/seed search after outcomes.
- Skew bilinear restriction / cycle penalty helps small-patient estimation:
  UNTESTED BIAS-VARIANCE PREMISE; test exact-class native-loss challenger.
- Valid-label pair fitting transports to full-native deployment: UNRESOLVED;
  preserve complete IDs/masks and mismatch diagnostics; no target-RNA selection.
- Baseline means and final clipping permit useful contrasts: UNKNOWN;
  preserve raw/clipped full fields and evaluator results for every patient.
- Author individual/source roles support limited development assessment only:
  one adaptive source, independence unconfirmed, pretraining unverifiable;
  patient-equal effects, no edge significance or new calibration theorem.

## Minimal interface, strongest opponents and cheapest real falsifier

A future module would expose prepare(F_image_objects,F_truth_objects,source_roles),
fit(preparation,lambda) and predict(model,target_image_object)->complete raw/clipped
native fields. A text-only native-ID adapter is required because ImagePatient has
no IDs; geometry IDs may be passed only by a new source-checked metadata join.
Grid coordinates are needed by the neighbor control, not by this candidate's
complete-pair pooling. F-only y/validity is a genuine required label interface;
old report scalars are insufficient. No new RNA/source-read permission is implied.

Candidate sufficient statistics need O(n*8^2 + 28^2*8^3) work per patient and
O(28^2+d*8) estimator memory, without materializing n^2 pairs or solving a native
Laplacian. Baseline and strongest controls may dominate. These are mathematical
dimensions, not measured cost/success or a numerical release. A later package
must measure actual complete-source costs, retain failed checks, and freeze new caps.

Prospective mandatory rivals (four including ROW):
1. Immutable audited tuned ROW, with its exact prior field/role/score provenance.
2. Exact-class 28-parameter centered native-loss T_A: same R/features/baseline,
   complete-image zbar, F-only labels, lambdas and clipping. Fit
   mean_patient (|V|/m_p) sum_valid [C_V(r)-C_V(T_A)]^2 +lambda||alpha||^2,
   where C_V centers within fitting-valid endpoints only. The normalization matches
   the native-loss term of the pairwise identity rather than granting a different
   effective ridge scale. This is the most direct
   challenge to pairwise/cycle fitting; both fields center over ALL sites at deploy.
3. Direct nonlocal antisymmetric Gaussian edge KRR: same complete-pair labels,
   full endpoint x and complete image context, same full-native gauge decoder.
   k_A(pair,pair')=[k(pair,pair')-k(pair,rev pair')-
   k(rev pair,pair')+k(rev pair,rev pair')]/4, with fixed F-only scale.
   Dense exact cost is UNKNOWN. A prospectively frozen Nyström approximation,
   its image-only landmarks/approximation bounds/capacity and complete-pair
   inference cost need independent resource acceptance if exact KRR is infeasible.
   No post-outcome weakening or silently missing challenger is permitted.
4. Strong neighbor-plus-global conditional native treatment: same full x/z/context,
   native coordinates, image-only four-neighbor descriptors and F-only native
   labels; whole-image pooling and patient-centering available. A conventional
   conditional MLP/DeepSets or feasible full-context kernel must be concretely
   frozen, with two tuning slots and actual capacity/resource accounting.
   Exact configuration remains a prospective critic/source dependency, not a
   completed comparator or candidate architecture menu.

Cheapest order: check the exact pooling/edge-statistic/native-induced-objective
identities and role isolation in one NEW minimal source package; no artificial
efficacy campaign is needed. After source/resource/card acceptance, fit all eight
candidate held fields and apply the immutable ROW necessary conjunction first.
Only if it passes should the same prospective invocation compute the required
fresh rivals; every selected rival must satisfy the same unchanged gate:
strictly lower positive V6 mean MSE, >=10% relative reduction, and >=4/6 strict
patient wins. Preserve C/H unavailability and all raw/clipped native fields.
The criterion is a pragmatic adaptive-development gate, not a biological MID.

Failure against ROW or ANY selected strong rival, exact-class native absorption,
a gain confined to edge fitting, or gain explained by unmatched information/
tuning/capacity closes this exact estimator/menu. Missing native labels/joins,
uncertified numerical output, incomplete controls or cap exhaustion means
UNCERTAIN; no silent repair, old allowance or replay. Fifteen unique F roles and
two correction slots imply at most30 candidate correction fits plus15 shared
point-baseline fits; fresh rivals need their own recorded costs. This is a count
derivation only, NOT an approved fit budget. No old unused115/80/163 or repair2/2
is reused.

A pass supports a scoped finite-estimator adaptive-development increment from
nonlocal relation organization beyond these concrete controls. It supports no
biological residual, causal diagnosis, independent transfer, calibrated risk,
untouched confirmation, realized assay saving, full N3 or journal-grade claim.
Independent criticism may reasonably close this option if its restriction is
gratuitous or necessary strong controls/labels cannot be supported.

## Read depth and freeze

Entire AGENTS, mandate and PLAN4.76 were read separately untruncated. Operative
STATE/D140/D034/ROUND_ENTRY, entire ledger MD/all18 operative JSON family records,
the full old canonical candidate2 and C.original, complete C MD and complete
guarded failure-route MD were read. Some whole-JSON/STATE combined outputs were
truncated; bounded operative rereads are recorded without fabricated full reads.

Three selected primary lineages / TWO actual new search queries, no broad survey:
HodgeRank v2 section5.1 operative equations22-25/Theorem5.1/proof;
official Deep Sets2017 sections2.2/3.1; JMLR22(2),2021 selected sections3.1 and
5/5.1/5.2 and metadata/license. No full-paper, author-code, reproduction or remote
PDF byte-hash claim. Hodge arXiv nonexclusive-distribution license was inspected;
DeepSets paper-specific license remains unverified; JMLR PDF states CC-BY4.0.
No code/material is redistributed. Exact URLs/read-depth/access limits are in JSON.

No NEW sibling original was opened. Mandatory common plan/ledger and explicitly
requested historical originals are disclosed exposure; independence is pre-new-
sibling construction, not blindness to history. Both originals must freeze before
root permits cross-reading. This pair has no pending writes at final receipt.
