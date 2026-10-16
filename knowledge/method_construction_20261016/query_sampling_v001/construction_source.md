# From the failed raw query predictor to molecular-budgeted query reconstruction

2026-10-17. Critical original-method construction for the current hub. Status:
mathematical proposal, implementable, **unmeasured and not a selected mainline**.
Authoring scope is this ignored note only. No count table, numerical feature
cache, pixel, fitted field array, install, download, scientific fit or production
source was opened/changed by this constructor. The saved result summary and
current source contracts were read; the hub supplied its subsequent independent
raw-count/risk verification. This is not a new active plan.

**Final implementation reading order:** Sections3–4 define the generic SRS/RB
core already released by the hub for SOURCE-only prototyping. Section11 supplies
the substantive balanced-packet acquisition extension and its equal4endpoint
padded-SRS control; its final-history covariance governs the candidate fit.
Section12 fixes the actual PCA8/52column edge compiler and362column direct
conditional-query control. Section7's amended simulator barrier governs any
future assisted real test. There is no real-run release or mainline selection
in this note. Read these together before freezing a new config.

## 1. What actually failed, and what remains unidentified

The fixed config547f344c query-pilot fit shared full768D standardized two-softplus
program means and then tested mean-product, constant, calibration, additive and
pair-outer query predictors. A=CXCL9+CXCL10 and
B=CD3D+CD3E+CD8A+CD8B are unit-weight captured counts. The query uses original
integer4x4 tiles, origin0, internal cardinal edges in both directions and its
fixed denominator. Inputs were H&E plus the provided retained catalogue C.

The actual engine completed. Its later CLI summary serialization failed and was
repaired without refitting; the executed source is archived. The saved primary
source-equal MSE values are34.4032479658/22.3709914839/114.611427675/
162.086541477/239.599546909 respectively. Pair-outer loses to calibration in all
four evaluation sources; offset and centered losses both worsen. The100-step
mean solver ended at max_steps with gradient norm0.0728269092. This rejects this
finite pair-outer candidate. It does not establish a stationary nuisance mean,
correct conditional covariance, or an information-theoretic failure of all H-only
learners. More head steps/ranks/lambda values would not be this construction.

The hub's independent check reproduced all source metrics to1.7053e-13, and
reported training source query means9.48530/2.04494/3.03304 versus evaluation
means0.129661/0.306277/0.006144/0.090044. Evaluation nonzero ROI counts were
27/48,48/53,3/41,17/47. These establish a large observed magnitude/sparsity
difference. They do not distinguish morphology-associated case mix, biological
program abundance, assay/capture effects, model misspecification or finite
optimization. Six genes do not identify global library/capture depth.

Evidence pointers:
`experiments/QUERY_PILOT_20261017/result_summary_v001.json`,
`work/research_hub_20261016/actual_result_recheck_v001.{md,json}`,
`archive/20261017_query_pilot_v001_executed/snapshot_manifest.json`.
The constructor used the summary directly and the hub's supplied recheck
conclusions, rather than independently reopening raw evidence.

### H-only identification boundary

Let the deployment information be O=(H,C), and consider an admissible family
with native intensity Lambda_ip=c_sp X_ip, for p in{A,B}. For the fixed positive
neighbor kernel K,

    q_s(O)=E[sum_ij K_ij Lambda_iA Lambda_jB | O,s].

Two deployment worlds may have the identical distribution of O and identical
observed training data, but different unobserved positive scales(c_A,c_B).
For deterministic X at a fixed O with q0>0, their conditional query means are
q1=c_1A c_1B q0 and q2=c_2A c_2B q0. Any H-only estimate f has

    ((f-q1)^2+(f-q2)^2)/2 >= (q1-q2)^2/4.

Consequently the worst of its two squared errors is at least this bound. With
unbounded unconstrained scales the uniform minimax risk is unbounded. More
image encoder capacity cannot identify which indistinguishable world occurred.
This is a counterexample to unrestricted transport, **not a claim that the
actual image contains no information about actual assay/program scale**.
Transport is possible with extra restrictions, e.g. stable P(Y|H,C), observed
assay covariates identifying its change, or a specified target-domain molecular
measurement. Marginal train/test differences alone do not refute stable
P(Y|H,C); covariate shift can also produce them.

Even complete captured counts cannot separate biology from capture under an
unrestricted product Lambda=cX: (c,X) and(tc,X/t) give the same observation law.
The proposed method below estimates a captured-count query. It does not resolve
that separate biological interpretation problem.

### Why normalizing the endpoint is not a repair of the failed test

With fully observed program totals M_A,M_B on a specified support, the ratio
Q/(M_A M_B) is a different, dimensionless allocation query. Under independent
Poisson sampling with a deterministic normalized shape, conditioning on program
totals produces multinomial allocations and removes a program-wide scalar
intensity. A latent allocation law requires care: totals can change the mixture
weights if latent shape and abundance are dependent. Gene-specific or spatial
capture effects need not cancel in the two program totals at all.

Those facts make conditional allocation a legitimate NEW question, not an
improved score for the failed raw query. Exact totals formed by summing all ST
rows are oracle aggregate assistance; two scalar inputs are not automatically
two cheap measurements. C1/D1 have missing rows in retained C, so sums over
available rows are not totals over C. A1 lacks CD3E. No zero-filling, changed
support, denominator or gene panel is implied.

## 2. One constructive correction: use images to reduce a declared molecular budget

The proposed route is **targeted-RNA-assisted spatial-query reconstruction**.
It preserves the old raw captured-count query as the quantity to reconstruct,
but explicitly supplies a small random subset of native supports at deployment.
Its question is: can H&E and the pair/endpoint geometry reduce reconstruction
error at the SAME measured-support budget as strong molecular-only and direct
conditional-query controls?

The changed mechanism has two linked parts:

1. Pair measurements reveal endpoints, and the same endpoints can determine
   multiple queried pairs. Average over all sampling histories compatible with
   those observed endpoints. This changes inference using actual information
   reuse, without additional molecular observations.
2. Fit the image auxiliary field to the exact reconstruction variance of that
   sampling design. Do not train it to transport an absolute source mean.

The first part is a task-specific Rao--Blackwellization of an established
model-assisted difference estimator. The second is design-specific auxiliary
learning. Neither PPI, Rao--Blackwellization nor a linear predictor is claimed
new. A useful contribution would require substantial measured accuracy per
measured support beyond their direct transfers. This proposal supplies a
concrete opportunity for that increment and an exact way to falsify it.

### Estimand and units

Within one eligible ROI, let E be the N distinct undirected cardinal edges.
The original bidirectional query is exactly

    t_e(Y) = (A_i B_j + A_j B_i)/2, e={i,j},
    T(Y) = (1/N) sum_e t_e(Y).

t_e and T have units count^2; squared error/variance have units count^4.
The pairing symmetrization here is an algebraic restatement of the existing
bidirectional query, not an additional direction or a new endpoint.

The finite population consists of the N fixed edge values in THIS ROI. Counts,
images and geometry can be arbitrarily dependent. Sampling-design expectation
below conditions on that whole realized finite population. This estimates the
realized captured-count T, whereas an H-only prediction estimates its conditional
mean from H. Both can be scored against the same realized T, but have different
deployment information. Under the separately stated Poisson second-moment
premise, averaging additionally over count noise recovers the corresponding
latent-intensity query; the design argument itself needs no Poisson assumption.

### Lawful inputs

Training: source-separated H&E features and paired native integer counts for
the fixed six genes on the already eligible ROI bank; all learned image
transforms are fitted inside the training boundary. Retain source-level weights
and unknown patient/pretraining/selection ancestry as before.

Deployment: H, retained C, fixed native geometry/query, frozen auxiliary model,
a recorded random sampling design, and six-gene counts at the sampled UNIQUE
native endpoints only. No whole-source total, unseen target count, target-RNA
feature selection, or target-label recalibration is allowed. The count provider
must expose exactly the approved IDs and six genes; inference never receives a
whole target count matrix and a promise not to use it.

In existing public paired ST, masking selected endpoints is a non-oracle
information experiment: each prediction consumes just those entries. It is
still retrospective sampling, not proof that a particular assay can purchase
those entries independently, cheaply or at the same capture characteristics.
Report unique native supports, six-gene entries, and any actual available assay
cost separately. No new wet-lab experiment is required for this minimum test.

## 3. Exact sampling and query algorithm

Choose an integer edge-probe budget m before looking at target RNA. For the
smallest useful implementation, use m=min(2,N). This is an information-budget
choice, not a selected fraction achieving a desired accuracy. N=1/2 then gives
a complete query; retain those cases and report their census status. Empty or
otherwise unavailable queries follow the original unavailable contract.

Sample F uniformly without replacement from the C(N,m) m-edge subsets. Observe
only the native endpoint union S=V(F). The worst-case support cost is2m, often
smaller because queried edges share endpoints. An actually measured native
support is charged once even when it participates in several pairs.

Let b_e=b_theta(H,e) be an auxiliary prediction fixed before target sampling.
It may be signed and need not be a molecular mean or a coherent count field.
The ordinary difference/PPI comparator is

    T_D(F)=bar(b)+(1/m) sum_{e in F}(t_e-b_e).

Writing r=t-b and u=1_N/N, its exact design expectation is T and

    Var_design(T_D)=(1-m/N) S_r^2/m,
    S_r^2=(1/(N-1)) sum_e(r_e-bar(r))^2.

This formula is valid for overlapping/shared-node edge values because it treats
the values as fixed and randomizes edge selection. It is not an iid spot model.

### Use every compatibility implication of the observed endpoints

For each possible measured endpoint set S, define

    Omega_S={F': |F'|=m, V(F')=S},
    n_S=|Omega_S|,
    alpha_e(S)=#{F' in Omega_S:e in F'}/n_S,
    a_e(S)=alpha_e(S)/m,
    p_S=n_S/C(N,m).

All these quantities depend only on geometry and the declared design, so they
are computed and saved before any molecular values. Every edge with nonzero
a_e(S) has both endpoints in S; its t_e is therefore actually observed. Also
sum_e a_e(S)=1 and E_design[a(S)]=u.

The candidate estimate is

    T_RB(S)=bar(b)+sum_e a_e(S)(t_e-b_e).

It is E[T_D(F)|S,Y_S,H] under the fixed-population design. The count values do
not alter the probabilities of compatible sampling histories. Therefore

    E_design[T_RB]=T,
    Var_design(T_D)-Var_design(T_RB)
       = E_design[Var(T_D|S)] >= 0.

The comparison uses the same realized endpoint set, RNA values, auxiliary b and
random acquisition. The candidate merely removes needless sampling-history
randomness after the observable input is fixed.

Both estimators are invariant, for EVERY realized sample, to b -> b+c1.
If t-b is a constant over the ROI, both estimates are exact at any m>=1. Thus
an arbitrary ROI-wide additive prediction offset is eliminated algebraically.
Multiplicative or spatially varying errors still contribute variance; this is
not an assay-scale identification theorem. A bad image field can be worse than
the molecular-only estimator despite the unbiasedness.

### Small exact example and strict-improvement condition

Take a four-node square, N=4 edges and m=2. Selecting either pair of opposite
edges reveals all four nodes. These are the two histories in Omega_S for that
full-node S. Each edge then has a_e(S)=1/4 and T_RB is the exact full query.
Ordinary T_D still fluctuates between the two opposite-pair residual averages.
Whenever those averages differ, this event gives a strict variance reduction.
Adjacent-edge samples reveal three nodes and have their own compatibility group.
The probability of the full square event is2/6. No prediction accuracy assumption
is involved. For a tree/path with no ambiguous compatibility group at this budget,
Rao--Blackwellization can do nothing. This is a necessary losing control.

For the current original4x4 native tile, N<=24 and m=2 requires at most276
edge-subset enumerations. Irregular retained-catalogue graphs are enumerated as
they actually exist; do not insert missing lattice vertices. Use canonical
native-ID order and integer bitsets for endpoint unions. Cache ONLY geometry
design objects under their exact ID/edge/query/m hash, not any RNA-derived object.

### Actual molecular budget

For vertex i with native degree d_i,

    E_design|S| = sum_i [1-C(N-d_i,m)/C(N,m)],

with impossible binomial coefficients interpreted as zero. Save the full support
cost distribution and the realized |S|. Do not equate m edge probes with m
spots, count each orientation as a new assay, or call six scalar totals six
independent measurements. The RB and ordinary-difference comparison has
identical cost sample by sample. Other designs must be compared at the same
unique-support budget, with their own explicit sampling law.

## 4. Train the quantity that controls reconstruction risk

Define the geometry-only covariance operator

    C_RB = sum_S p_S (a(S)-u)(a(S)-u)^T.

It is PSD and C_RB1=0. Conditional on a fixed held-out field,

    E_design[(T_RB-T)^2]=(t-b)^T C_RB(t-b).

For the direct SRS difference estimator,

    C_D = (1-m/N)/(m(N-1)) * (I-11^T/N), N>1.

Use the zero matrix for census cases. C_D-C_RB is PSD by the conditional
variance identity. This exact acquisition-risk operator, not an arbitrary
graph smoothing penalty, defines the learned object.

### Complete minimum parameterization

Let X_R contain a fixed legal image descriptor per undirected edge. A practical
first descriptor can reuse the existing fit-only frozen image transform: endpoint
sum, endpoint absolute difference and symmetrized outer-product coordinates.
The exact transform/rank/ancestry must be frozen prospectively and shared with
controls. This note does not authorize searching encoder/rank choices.

Center the descriptor columns within each fixed ROI:

    Xc_R=(I-11^T/N_R) X_R,
    b_R=Xc_R theta.

Thus bar(b_R)=0, and b is explicitly a count^2 contrast field. No unobservable
absolute source intercept is learned, and no signed auxiliary value is presented
as a negative molecule count. The minimum implementation can accept supplied X
matrices; it needs no new neural encoder or mean-head refit.

With w_R=1/(number_of_training_sources * eligible_ROIs_in_source), fit

    L(theta)=sum_R w_R (t_R-Xc_R theta)^T C_RB,R(t_R-Xc_R theta)
             + lambda ||theta||^2, lambda>0.

The parameter, objective and units are different from the failed raw-query
regressor. Source weights and the single supplied lambda are fixed in the NEW
config; there is no outcome-triggered grid. The same feature/lambda opportunities
go to the relevant controls. This is a finite-family estimator, not a guarantee
that those contrasts transfer across patients or assays.

The complete fitting equations are

    A=sum_R w_R Xc_R^T C_RB,R Xc_R + lambda I,
    h=sum_R w_R Xc_R^T C_RB,R t_R,
    theta=A^{-1}h,
    grad L=2(A theta-h).

Use a symmetric stable linear solve, check its residual against the configured
numerical tolerance, and save A/h or their reproducible hashes plus theta. For
a future nonlinear b_theta, the exact gradient is

    2 sum_R w_R J_b,R^T C_RB,R(b_R-t_R)+2lambda theta,

but that nonlinear extension is unnecessary for the first discriminator.

### Why this is more than changing a head

Ordinary image-to-count training is asked to predict an absolute scale and is
scored without target molecular input. This construction estimates a fixed query
using a declared molecular sampling design; image training learns only the
contrasts that reduce the design's residual reconstruction variance. The sampling
mask is an inference input, the loss operator changes with that mask's geometry,
and posterior averaging over measurement histories reuses observed endpoints.
An arbitrary expressive network could represent a similar function, but a
matched direct conditional-query predictor is needed to determine whether this
structured estimator is actually useful at the small-data/budget frontier.

## 5. Inference, persistence and hard information boundaries

Fit and deployment states must include: base gene/program definitions and weights;
raw-count unit kind; native catalogue/support/ROI/query identities; undirected
edge order and original bidirectional equivalence; m; exact sampling design;
geometry cache hash; n_S, a(S), p_S or a deterministic reproducer; source/fit IDs;
feature transform and theta; regularization; numerical solve residual; code/config
pins; and the six-gene endpoint provider contract. No pickle is needed.

Before target counts, save b_R for the entire eligible query bank and the complete
sampling/design plan. For one deployment replicate:

1. Draw F from the persisted design and record its RNG state/edge IDs.
2. Compute S, request precisely six-gene rows at S and persist a retrieval receipt.
3. Form every t_e needed by a(S) from those rows, compute T_RB and T_D, and record
   the actual distinct support/gene-entry budget.
4. Do not refit theta, an intercept, a shrinkage weight or a normalization from
   this same target sample. If a future method learns target coefficients, its
   separate acquisition/cross-fitting design requires a new derivation and cost.

A1 and original missing-query ROIs remain unavailable. Sampling cannot make a
missing target gene or an unmeasured endpoint zero. Do not resample around
unexpected missing RNA or shrink the fixed denominator. The unchanged eligible
bank is the initial population; this does not certify selection from H alone.

The unbiased raw estimate can be negative. A prospectively matched max(0,.)
projection weakly reduces squared error against this nonnegative target, but
loses exact design-unbiasedness and the raw quadratic-risk equality. Keep raw
estimation as the mechanism primary analysis; an explicitly fixed common
projection may be a separate secondary prediction analysis. Do not transfer
the raw guarantee to the projected result or use projection after seeing outcomes.

The inferential uncertainty here is from randomized acquisition in a fixed ROI.
It is not patient-population uncertainty, count-noise uncertainty or model
calibration. Do not produce iid-edge/spot confidence intervals. The smallest
slice needs exact design risk, not an unsupported coverage claim.

## 6. Closest transfers and fair discriminating comparisons

All molecular-assisted competitors receive exactly the same H, S, six-gene Y_S,
geometry and training cases; sampling-history F is available when their estimator
uses it. Train-only count tables may be fully observed. Target totals are absent.

**Molecular-only:** set b=0. Report both ordinary edge-sample averaging and the
same endpoint-conditioned RB estimator. If molecular-only RB explains the gain,
do not credit histology or learned molecular structure.

**Direct established transfer:** the ordinary difference/PPI estimator with the
SAME frozen b_RB. This isolates the exact endpoint-history averaging. Also fit
the same auxiliary family against C_D rather than C_RB, which gives the generic
difference estimator its own appropriate training objective instead of a weak
uncalibrated image baseline. Report that direct transfer at the same supports.

**Same-input direct conditional query:** fit a compact ridge predictor for T from
legal ROI image summaries, the observed-mask encoding, known |S|/degrees, observed
six-gene count summaries and the molecular-only RB estimate. Construct its
training masks using the SAME p_S distribution, with source/ROI weights, and
fit transforms only on B-D. It may use nonnegative projection if that rule is
matched and fixed for the comparison. Training mask augmentation does not create
new independent samples. A direct query MLP is a later stronger option only if
the compact comparison indicates a reason; it is not necessary to test the
information-reuse identity.

For a fully precise minimum direct ridge, use the feature vector

    z_R,S=[1, image_ROI_summary, indicator(native IDs in S),
            |S|, sum_{i in S} A_i, sum_{i in S} B_i,
            sum_{i in S} A_i^2, sum_{i in S} B_i^2,
            molecular_only_RB(R,S)].

Within-ROI IDs in this vector are original4x4 lattice positions plus retained-
catalogue occupancy, not source-specific RNA identifiers. Its normal equations
are ordinary weighted ridge with weight w_R p_S for each training(R,S). Save its
same-input expectations before evaluation. This is a strong low-cost conditional
mean control, not a proof that all neural conditional models have been matched.

The old H-only predictors are information-budget references, not the sole
scientific comparator. Beating them after acquiring target RNA is not the
methodological increment. The contribution must survive comparison with
molecular-only sampling, direct model assistance and a same-input direct query.

## 7. Smallest decisive checks and one NEW real-data question

### Constructed checks before any new real fit

Use integer six-gene fixtures or direct typed program counts and native graph IDs.
Enumerate the entire finite design; no Monte Carlo simulation is needed.

- Four-cycle/m2: enumerate6 edge subsets; verify grouping, α sums, E[a]=u,
  exact mean T, variance decomposition, strict improvement for unequal opposite-
  pair residual averages, and identical unique-support cost for both estimators.
- Path/no-ambiguity and census cases: equality of ordinary/RB estimators; zero
  variance at census, correct N=1 handling and no fake gain from empty graphs.
- Offset/counterexample: arbitrary b+c1 leaves every estimate unchanged;
  anti-predictive b can increase variance versus b=0; multiplicative spatial
  error is not falsely removed.
- Linear solver: exact objective/normal equation residual and analytic gradient
  against a small finite difference; C_RB PSD, C_RB1=0 and C_D-C_RB PSD up to
  declared floating tolerance. This checks the changed computation.
- Input boundary: observation provider refuses any unrequested ID/gene, missing
  active endpoint and altered catalogue/query. No same-sample refit or total
  derivation; persistence roundtrip preserves the exact design and prediction.

These establish an implementable estimator, not a scientific effect. They should
be one compact necessary test batch, not a generic whole-repository audit.

### Prospective finite real comparison

Use the exact earlier eligible ROI population and its source split first:
B1/C1/D1 fitting; E1/F1/G2/H1 adaptive evaluation; A1 unavailable. Keep original
gene programs, count units, geometry, query denominator and unavailable bank.
No new data or weights are needed to test the mechanism.

Freeze one new config for m=min(2,N), the shared feature input, the auxiliary and
direct-query fits, the comparison arms above, exact design enumeration, source-
equal primary MSE and resource ceiling. Charge all new fitting objects and
preparation/enumeration costs distinctly. It must not reuse/overwrite the old
exclusive invocation output or relabel the old query-pilot as this experiment.

Before any E-H numeric decode, seal all image helpers, fitted models, feature
transforms and the complete geometry/acquisition design. Then an isolated,
immutable retrospective acquisition simulator may decode the held six-gene
field ONCE. It exposes only typed requested S rows to each fresh inference
replicate; the inference function never receives a full matrix, callback with
arbitrary IDs, or simulator/evaluator pointer. A separate evaluator uses the
full truth after the corresponding predictions are persisted. This is an
implementable RNA-assisted simulation barrier, not a claim that no component
has opened full held counts before all assisted predictions.

For each ROI enumerate the finite acquisition design and group by S. Different
S are separate hypothetical acquisitions: carry no target-derived summaries,
cached learned state or selected coefficients between them. The union across
all simulated replicates can cover the full field; the budget applies to EACH
hypothetical acquisition, not cumulatively across the simulation. Charge the
one simulator decode, all prediction/enumeration costs and separate scoring.
Exact design expectations are preferable to selecting a lucky acquisition seed:

    risk_s = mean_{R in s} sum_S p_S (T_hat(R,S)-T_R)^2.

The ordinary comparator uses the corresponding sum over F. This quantity
averages acquisition randomness within source; sources/patients are not replaced
by hundreds of independent design replicates. Report each source, unique-support
budget distribution, unavailable/census fractions, absolute errors and paired
differences. The same repeated-adaptive cases cannot establish external
confirmation or an actual assay-cost reduction.

Decisive interpretation:

- The RB/non-RB SAME-b contrast should satisfy its exact inequality. A violation
  is an implementation or mismatch error, not an unfavorable scientific result.
- Its magnitude may be negligible because few sampled endpoint sets contain
  ambiguous graph histories. If so, do not turn its theorem into a useful effect.
- A useful image contribution requires lower error than molecular-only RB at
  identical measured supports. A useful structured-method increment also needs
  a substantive advantage over properly trained ordinary model assistance and
  the same-input direct conditional-query comparator.
- If this budget provides little recoverable signal, if sparse rare edges make
  reconstruction too variable, or if direct conditional prediction wins, retain
  that outcome. Do not enlarge m, change the genes or normalize T to rescue the
  prespecified test. Such changes would be separate prospective questions.

No arbitrary useful-effect percentage is supplied. The actual absolute error,
error reduction versus strongest same-information comparator, support budget
and use case determine whether further work is warranted.

## 8. Boundaries and constructive alternatives kept open

This proposal cannot provide RNA-free raw-scale transport, reconstruct a whole
joint gene-expression law, recover unseen physical cell contacts, infer biological
capture-free interaction, or prove that current array sites can be assayed at
the retrospective sampling cost. Correlated/biased measurement errors remain
part of the captured target unless independently modeled. Unknown catalogue QC,
patient aliases and encoder-pretraining overlap remain unchanged.

Within the genuinely H-only route, a conditional allocation model is still a
serious alternative: an H-conditioned latent tree can couple binomial splits of
A/B while conditioning on declared root totals during training. Tree message
passing gives a normalized conditional likelihood; shared-path/LCA recursions
give pair moments. Its H-only output would be a dimensionless expected allocation
query under stated shape/abundance assumptions. Multiplying by actual target
root totals is an explicitly assisted raw-query operation. Exact whole-support
totals from all public ST constitute an oracle-aggregate experiment, and current
missing rows forbid treating available-row sums as totals on C. This alternative
needs its own prospective target and a separate complete implementation packet;
it is not an extra module of the estimator above or a retroactive raw-score fix.

For H-only raw predictions, another legitimate direction is a richer observation-
aware model that uses actual image/assay metadata to predict scale and source
variation. The pilot does not exclude it. It must expose its transport assumptions
and outperform strong direct mean/query controls; adding a covariance law alone
does not identify the missing scale.

## 9. Original-source reading that changed this computation

The mandate/PLAN, current principles/AGENTS/STATE/model policy/innovation packet,
PROJECT_MEMORY and hub moment/query contract notes were recovered. Those cached
notes supplied the prior second-moment and measurement distinctions; they are
not claimed as independent primary-paper rereads. A narrow new primary lookup
was necessary for the design-based correction; no broad literature review was
restarted. The separate literature worker owns its current allocation/Bulk2Space
competition packet.

| Original source actually opened | Depth on2026-10-17 | Consequential use |
|---|---|---|
| Angelopoulos et al., *Prediction-Powered Inference*, arXiv2301.09633, original author PDF, https://arxiv.org/pdf/2301.09633 | Mean-estimation algorithm and proof locations; AppendixB finite-population setup, B.1 and mean corollary; not all40pages or code | Fixed finite-population target and an explicitly sampled rectifier. Avoid importing iid confidence intervals or a claim that image imputation is valid by itself. |
| Kossen et al., *Active Testing: Sample-Efficient Model Evaluation*, ICML2021 official PMLR PDF, https://proceedings.mlr.press/v139/kossen21a/kossen21a.pdf | Sections2–3, equations3–8, Algorithm1 and nearby assumptions; not an experimental reproduction or code read | Acquisition is part of the estimator and must be corrected. Here use a transparent fixed-size design and exact graph enumeration instead of silently treating selected edges as representative. |
| Mozer, *PPI is the Difference Estimator*, arXiv2603.19160v1, https://arxiv.org/html/2603.19160v1 | Sections2–3 on difference/GREG lineage and finite-population variance | Credit classical model-assisted estimation. Its broad language around fitted GREG and validity is not adopted as an exact guarantee: this note's proof fixes b before the target design. |

The new derivations here are the task-specific endpoint-history conditioning,
exact graph acquisition-risk matrix and its auxiliary fitting objective. Their
elementary identities are derived above. A targeted prior-art check may find
closer graph-sampling/Rao--Blackwell antecedents; no priority or theorem novelty
is claimed. The decisive research question is the practical same-budget gain.

## 10. Recommended immediate implementation scope for the hub

Create a NEW disjoint source namespace for (a) geometry-only edge-subset grouping,
(b) typed endpoint acquisition/receipts, (c) ordinary/RB query estimators,
(d) C_RB and contrast-risk fitting, and (e) the same-input direct ridge control.
First implement generic small graphs and the exact enumerative checks above.
Then integrate the frozen existing eligible bank through an explicit isolated
count-provider adapter and one new finite prospective config. Preserve every
old source pin/result and keep the existing method worker as owner.

This is an executable exploratory correction in the already-open molecular-input
route. The user retains the final scientific mainline choice. The next actual
result should decide whether graph-aware molecular assistance buys a useful
increment, rather than initiating another tuning campaign around the failed
H-only pair-outer head.

## 11. Acquisition correction: balanced graph packets at a real endpoint budget

This addendum strengthens the same estimator, rather than introducing an
unrelated candidate. The generic SRS/RB machinery above remains the first source
prototype and direct comparison. Before a real freeze, its geometry shows why
uniform two-edge sampling alone may produce only a small practical increment.

For a complete4x4 graph with24edges, a geometry-only exact calculation gives

| Design/estimator | Expected unique endpoints | trace(C) |
|---|---:|---:|
| Uniform2edges, ordinary difference | 3.8115942029 | 0.4583333333 |
| Same observed endpoints, RB | 3.8115942029 | 0.4420289855 |
| Uniform2edges, random padding to4endpoints, then exact RB | 4 | 0.4161092531 |
| Balanced packets defined below | 4 | 0.25 |

These are **constructed geometry calculations only**, executed in a small
JavaScript enumeration without any real counts/features. trace(C) is expected
query error only under the illustrative residual second moment I (and any
constant component annihilated by C). Under that illustration, uniform2edge RB
improves ordinary difference by3.56%; balanced packets improve the properly
padded/RB comparison by39.92%. Native count-pair residuals share endpoints and
can have strong positive covariance, so these numbers are not real-data gains
or a general risk ordering. Real risk is r^T C r, not trace(C).

### A complete balanced packet design

Partition E into nonempty edge packets P_1,...,P_J. Each packet may use at most
B=min(4,number_of_active_query_vertices) distinct endpoints. Write n_j=|P_j|.
Select packet j with probability p_j=n_j/N. Measure its endpoint set S_j and
estimate

    T_packet(j)=bar(b)+(1/n_j) sum_{e in P_j}(t_e-b_e).

Every edge belongs to exactly one packet. Thus E[a]=u with
a_e(j)=1(e in P_j)/n_j, and every a(j) sums to1. The estimator is design-unbiased
and exactly invariant to additive offsets in b. Its covariance/risk operator is

    C_packet=sum_j p_j(a(j)-u)(a(j)-u)^T.

The auxiliary normal equations and gradients in Section4 apply with this C.
No estimated importance probability or train/test total is needed.

An interpretation retaining the ordinary difference baseline is to draw a
packet, draw min(2,n_j) internal edges uniformly, and nevertheless measure the
whole declared packet endpoint set. Average the sampled residuals with weight
1/min(2,n_j). This is unbiased globally. Conditioning out that internal history
gives exactly the packet estimator. For a four-cycle one may equivalently draw
one of the two opposite-edge pairs, both revealing the same four endpoints.
The extra observed edges, not another molecular assay, complete the average.

For the complete4x4 graph, use the five four-cycles with top-left cell coordinate
(0,0),(0,2),(1,1),(2,0),(2,2). Their edge sets are disjoint and cover20edges.
Pair the remaining4edges lexicographically into two2edge packets. Every one of
these7packets has exactly4distinct endpoints; probabilities are4/24 for each
cycle and2/24 for each pair. Their edges partition the ORIGINAL query exactly.

Seven is minimal **within edge-partition packets using at most4endpoints on
this complete4x4 graph**. Any four grid vertices contain at most4edges. Six
packets would therefore all have to be four-cycles; a partition into cycles
would give every vertex even degree, contradicting the degree3 boundary
vertices of this graph. The construction attains7. It is not an optimum over
all possible unbiased estimators, overlapping designs, correlated-residual
models, incomplete graphs or real assay costs. With isotropic unit residuals,
trace(C_packet)=(J-1)/N, which explains the stated restricted trace optimum.

### Incomplete tiles: deterministic, truth-blind partition

Do not exclude an original eligible ROI because it lacks these five cycles.
Use this finite rule on its actual graph (n<=16): enumerate vertex subsets U of
size<=B, and repeatedly choose the U containing the largest number of still-
unassigned induced edges; break ties by smaller |U| and then lexicographic
original lattice slots. Assign all those remaining edges as the next packet,
remove them, and continue. This always terminates because an unassigned edge
itself is admissible. No RNA, predicted count or outcomes enter this rule.
It recovers a valid partition, not necessarily the minimum packet count on an
irregular graph. Save the whole resulting packet list and geometry hash.

To make molecular costs exactly equal across designs on every ROI, predeclare
padding from S_j to B distinct ACTIVE query vertices, uniformly without
replacement from the remaining active vertices. These extra counts are supplied
to every direct conditional comparator; the simple packet estimator is allowed
to ignore them. If B=n this is a census of active vertices. The inference
population and original query denominator remain unchanged. Isolated vertices
outside the active query are not used for padding, avoiding a new missing-count
population. Required original active rows must already be available.

On irregular graphs, different packet/padding histories can produce the SAME
final S. Apply the same Rao--Blackwell operation to these histories too. If
h=(j,P) has probability w_h=p_j/C(n-|S_j|,B-|S_j|) and history vector
a_h=1_{P_j}/n_j, group by final S and use

    p_S=sum_{h:final(h)=S} w_h,
    a_final(S)=sum_{h:final(h)=S} w_h a_h / p_S.

The final candidate is bar(b)+a_final(S)^T(t-b), and its fitting operator is
the covariance of this FINAL a_final, not the pre-padding C_packet when these
differ. All nonzero entries remain observed in S, a_final sums to1, and its
design mean is u. This makes the deployed prediction a function of H/S/Y_S
alone and removes accidental packet-history information differences from the
direct comparator. The complete4x4 packets already have4endpoints and distinct
S, so their stated trace0.25 is unchanged.

### Equal-cost direct design baseline

The direct SRS acquisition comparator samples m=min(2,N) edges uniformly, then
pads their endpoint union to the SAME B by the same uniform rule. It gets all
six-gene values on all B selected endpoints. Its ordinary difference estimate
still uses its original sampled edges; a stronger control conditions that
estimate on the FULL padded S. A history (F,P) has known probability

    w(F,P)=1/[C(N,m) C(n-|V(F)|,B-|V(F)|)],
    S=V(F) union P.

For each S calculate

    p_S=sum_{(F,P):union=S} w(F,P),
    a_e(S)=[sum_{(F,P):union=S} w(F,P)1(e in F)/m]/p_S.

This is the weighted generalization of the earlier uniform-history grouping.
All predictions use only S. It remains unbiased, offset-invariant and no worse
than its ordinary-difference parent. Enumerate this geometry before RNA;
full4x4/m2/B4 has only900 such histories. Do not use the old unpadded n_S weights
after padding, and do not claim4endpoint packet risk beats a3.81endpoint design
at equal cost without this correction.

For the new real discriminator, the substantive acquisition comparison should
therefore be **packet design versus padded SRS/RB design, both at B supports**,
each with b=0 and with its own design-trained common auxiliary family. The
same-S ordinary/RB contrast is the mathematical mechanism check. The direct
conditional-query model below receives the candidate's exact packet/padding
distribution. Freeze these specific contrasts; do not open a menu of budgets
or graph partitions after the result. The generic unpadded core can still be
implemented and checked first without altering its equations.

## 12. Fixed real H compiler and one strong direct conditional-query control

This is a concrete next adapter specification, not a new real-run release.
Source inspection verified that the frozen pilot's `WeightedPCAProjection`
provides `transform(H,feature_producer_identity=...)` and saves fitted ancestry,
row identities, standardizer and components. No numeric projection/cache was
opened by this constructor. The source is
`src/virtualst/method_construction_20261016/query_pilot_v001/learning.py`.

### Freeze the actual image representation rather than an unspecified feature

For this minimum comparison reuse the already fitted, hash-pinned pilot PCA8
projection as a frozen feature input, after the adapter verifies its B-D fit
ancestry and image-producer identity. Reuse does not refit it and does not attest
independent pretraining. Its preparation/storage cost remains disclosed. No
mean-head checkpoint or target RNA is needed. If the historical artifact cannot
be used under the new contract, explicitly fit the same transformation on the
same lawful training H boundary as a new charged object; do not silently
substitute a transform or reduce its declared rank.

Let z_i in R^8 be the output. For every undirected edge define exactly52columns:

    x_e=[(z_i+z_j)/2, |z_i-z_j|,
         svec((z_i z_j^T+z_j z_i^T)/2)].

The first two blocks each have8columns. svec orders diagonal and upper triangle
lexicographically, retaining8diagonals and28off-diagonals; multiply off-diagonal
entries by sqrt(2). Explicit coordinate order is part of persisted state.
The descriptor is invariant to swapping endpoints. Unlike the failed pilot,
these are edge contrasts used in an assisted estimator, not an absolute
conditional count mean or a claim to preserve all768encoder dimensions.

Fit a52column H-only mean/SD using source/ROI-balanced training edge weights
w_R/N_R; use unit scale for exact constant columns. Transform and then center
columns within each fixed ROI to obtain Xc_R. Use exactly the same compiler,
52column scaler and supplied positive lambda for packet and padded-SRS auxiliary
fits. All new fitting counts are recorded. This is a bounded same-representation
experiment; no PCA-rank, feature-menu or lambda search is part of it.

### Direct comparator uses all supplied per-position RNA, not only two sums

Use original4x4 local lattice slots, never compact renumbering after missingness.
Place horizontal edge slots first (12 row-major slots), then vertical slots
(12 row-major slots). Retain fixed occupancy/availability masks. Input feature
padding below is accompanied by explicit masks and does not reclassify an
unobserved molecular count as an observed zero.

One fixed direct-ridge design is the following362columns:

1. intercept (1);
2. the entire frozen PCA8 field in16native slots, with geometric absence padded
   to0 (128), plus the16catalogue occupancy indicators;
3. the16observed-endpoint indicators;
4. all SIX observed gene counts in16slots, zero feature fill only outside S (96);
5. the24native-query edge-occupancy indicators,24observed-edge indicators and
   the24observed symmetrized t_e values (72);
6. molecular-only packet/RB estimate and the candidate assisted estimate (2);
7. observed sum A, sum B, their squares and their product (5);
8. the candidate frozen auxiliary b_e in the24edge slots (24);
9. N and |S| (2).

Total:1+128+16+16+96+72+2+5+24+2=362. A fixed-width vector is convenient here,
not evidence that363 or a larger network could not do better. It gives the
control all per-position PCA information used by the candidate, all individual
gene observations, all determinable observed edges, explicit masks, and the
candidate's own output as a feature. It can learn to retain, recalibrate or
shrink that output. The two assistance-derived scalar features are computed
from the current S only; they do not use an unobserved total.

For each training ROI enumerate its candidate packet/padding design. Build
these features with weight w_R p_history (or aggregated p_S when features
coincide). Fit column mean/SD only under those weighted training rows; leave the
intercept unscaled/unpenalized and give constant columns unit scale. Fit one
weighted ridge with an explicitly supplied positive penalty on all other
columns. Its normal equations are the usual

    (Z^T D Z + lambda_direct diag(0,1,...,1)) beta = Z^T D T.

The source/ROI targets are repeated across simulated masks, which is deliberate
expected-acquisition-risk training, not extra independent data. Both candidate
helper fits and this direct comparator are frozen before any E-H numeric decode.
No target-sample slope/shrinkage is fitted at inference. The direct comparator
may have lower MSE because exact design-unbiasedness is not required of it;
that is a substantive comparator outcome, not a reason to disqualify it.

If prediction features include fitted b, use the fitted model consistently for
all training/evaluation masks and disclose this stacked fitting. A later
cross-fitted stack would be another fitting opportunity, not a silent repair.
For this minimal test the ordinary trained-on-training feature use is explicit;
it introduces no held-target label access. Known source count dependencies and
the very small number of source groups still limit generalization.

These fixed compiler/control definitions close the implementable input and
comparison scope. A more powerful same-input comparator can be justified later
by this result, but it is not an unbounded prerequisite for the finite first
discriminator.
