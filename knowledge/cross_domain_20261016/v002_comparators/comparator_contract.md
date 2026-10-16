# Comparator contract for native spatial queries

2026-10-17. Finite v002 source-to-algorithm packet. V001 remains permanently
frozen. This packet audits STFlow's formal paper and pinned source, PSSD's formal
paper/supplement/source, and Alpha Spatial's October2026 preprint/source. ASTRA
and VirTues received input-contract triage only. No scientific fit, new model,
dataset/weight acquisition, install, server or Git/canonical edit is included.

## Result that changes the comparison

**Adjacent-program products from H&E-predicted maps are already prior art.**
Alpha Spatial explicitly evaluates within-stratum neighboring program couplings
(MethodsEqs15-16) and clinical group associations. Consequently a program-pair
output or an adjacent-bin statistic cannot supply our contribution by itself.
The remaining question is useful **conditional expected-query** accuracy,
supervision or total-cost improvement over a strong deterministic map/direct
query baseline and, where information matches, a spatial joint generator.

The models are not interchangeable probabilistic controls:

| Source and actual computation | What it can supply | Matching boundary |
|---|---|---|
| STFlow: whole-slide current generated-expression differences enter local attention; iterative joint field draw | A coupled conditional model from which a fixed spatial query can be sampled | Default target log1p; single released prediction is not an analytic expectation; source corrections and independent selection needed |
| PSSD default release: independent per-spot noise; attention within a spot's gene tokens, coordinate modulation | Within-spot multigene generation and a modern mean-map comparator | Original target log1p(total-normalized1000), with GO/Gene2Vec and UNI+CONCH information; preserve units, input budgets and cross-spot factorization |
| Alpha Spatial: per-cell temperature0 autoregressive JSON decoding; deterministic map aggregation | A strong map-producing foundation route and explicit adjacent-program statistic | Greedy numeric decoding is not a count conditional mean or a whole-slide joint sample; extra pretraining, localization/context and units must be charged |
| ASTRA, triage | Histology-plus-observed-RNA reconstruction under count-bearing parent supports | Target RNA changes deployment information; not H-only control |
| VirTues, triage | Multiplex-protein-image representations and niche/cell analyses | Measured protein channels change input information; not routine H&E-only control |

Detailed original locators, code commits, actual depth and acquisition failures are
in `stflow.md`, `pssd.md` and `newest.md` and their paired literature subdirectories.
No model's paper headline determines its result for our new fixed query.

## One estimand before any model comparison

Keep the v001 clinical programs unchanged: A={CXCL9,CXCL10},
B={CD3D,CD3E,CD8A,CD8B}. Let the support graph/kernel K, normalization denominator
and native assay be fixed. For a common base vector of observed measurements,

    T_ab(Y)=(a^T Y)(b^T Y)-a^T diag(Y)b,
    F_K(H)=E[sum_ij K_ij T_iA,jB(Y) | H].

Kernel normalization is absorbed into K. Under the declared Poisson second-order
measurement premise this is a latent captured-intensity query; without that
premise name the observed-assay conditional query. On disjoint programs and
different native supports the correction is0. The target does not become a
cell-contact/TLS event, private molecular realization or treatment-response
claim by adding a stochastic decoder.

Alpha Spatial's published statistic differs: it averages predictions in calibrated
55-um squares, standardizes within ROI-membership strata, forms symmetric adjacent
program z-products and subtracts a row-permutation expectation. Those nonlinear
field normalizations are not the fixed raw captured-intensity query above. Its
main280-gene PCC benchmark instead sums predictions in55-um circles and uses each
method's own predicted panel total for CP10,000/log1p. Neither statistic can be
substituted for the fixed native query after inspecting results. A future choice
to adopt that standardized statistic needs its own explicit prospective target.

## Minimum strong direct baseline

Use the same fitting-only image features/context, source roles, gene panel and
observed masks for every arm. Fit the legal common program means and evaluate
their direct product Q_mu. Fit a residual ridge/MLP to **T_K-Q_mu** using the same
query/edge supervision granularity and legal image-pair/ROI features. Include a
constant/composition residual and the same context opportunity. This deterministic
baseline already computes analytic query predictions; a no-sampling claim does
not distinguish a structured moment model from it.

The Alpha Spatial statistic can be applied to the common predicted mean map as a
separate, accurately attributed map-query control when that target is declared.
It requires no new2B model weights. Running the actual released AS checkpoint is
a different richer-pretraining comparator, with segmentation, instructions,
tokenizer/generation and registration costs. It is not currently authorized or
locally demonstrated, and its training pipeline/comparator adaptations are absent
from the inspected release.

## Minimum spatial-joint control: transparent STFlow adaptation

Retain the published current-state neighbor interaction, not only image attention.
Use all the same legally observed program-gene counts/features as the other arms.
Separate adaptation decisions from reproduction:

1. Pin dynamic G, feature dimension and legal native coordinates. The current
   official constructor has an unexpected keyword and attention input width
   literal50. Correcting these interfaces is required for a six-gene adaptation;
   substituting another44genes silently would change supervision.
2. Pin the output target and inverse/readout map. With truly raw input counts and
   log1p training, transform **each draw** before the nonlinear query. Do not
   exponentiate the mean log prediction. Declare negative/overflow handling; no
   target clipping or target-library rescaling is implicit in the original method.
3. Choose the paper's5-model-call schedule or the release's default5-grid-point
   schedule (4calls/3updates) explicitly. Keep a fixed independent whole-field
   prior draw per replicate. Do not sample independent spots and call the result
   STFlow's joint distribution.
4. Allocate inference tensors from H/config rather than deployment labels. The
   released forward consumes labels.shape only, but the trainer uses test_i
   labels repeatedly for best-epoch selection. Put model selection inside fitting
   sources or freeze its budget; do not adopt that released selection boundary.
5. Charge encoder, exact native KNN construction, training and query draws. The
   released graph builder materializes an N-by-N distance matrix each forward;
   local attention's linear-in-N cost is not the entire released pipeline. Exact
   graph caching must preserve neighbor/tie rules and be given equal credit.

For independent joint draws and declared scale map g,

    Qhat_K = (1/S) sum_s T_K(g(Phi_theta(H,C,xi_s))).

Do not multiply separately averaged program means: that removes conditional
covariance. Monte Carlo variance estimates are numerical uncertainty under the
fitted model, not patient-level biological uncertainty. A finite-variance premise
is needed. No analytic query expectation is implemented in the inspected STFlow
source; this is not a theorem that no analytic approximation is possible.

The code snapshot has no repository license declaration. Keep it as an ignored
reading artifact; implementation reuse/redistribution rights remain unresolved.
A documented method-equivalent implementation with attribution must identify all
departures and may not claim the paper's published scores were reproduced.

## PSSD's appropriate role and cost accounting

PSSD is a relevant modern flow predictor, but its default released sample path
factorizes across supports conditional on fixed inputs. Under independent row
noises, for distinct supports its model expectation of a program product is the
product of model means. Within-spot genes can remain dependent. A single sampled
map can exhibit spatial patterns driven by H/coordinates; that is not evidence
for conditional cross-support molecular covariance. Do not correlate row noises
after training to manufacture a spatial copula and call it the released model.

Its original supplement's timing compares different default sampling budgets:
PSSD100steps x20draws versus STFlow5steps x1draw. Main-text Euler and default-code
Heun also differ in velocity evaluations. Use actual model-call counts, draw
counts and total cost for the same query-quality objective; a paper's timing
table under another budget is not a measured advantage here. Preserve the paper's
main/supplement donor-count discrepancy and slide-level split/panel ancestry
limits in the detailed note. Do not inherit those splits as patient independence.

The source target is R_ig=log(1+1000 Y_ig/T_i), where T_i is the loaded assay
catalogue total, not the final query-panel sum. Without a model for T, inverse
transformation cannot recover raw-count moments at H-only deployment. Held totals
may define normalized evaluation truth, but cannot rescale the prediction into
raw counts. A faithful normalized-space arm must give every method that same
declared target and training-information contract. A raw-query arm can use an
explicitly refitted `PSSD-count-log` adaptation, with per-draw inverse transform;
it is not a reproduction of the published target. Count GO/Gene2Vec priors and
the extra UNI+CONCH image representation as information. Offer matched priors/
features across applicable controls or label the original model a richer-resource
comparison. Its missing-Gene2Vec auto-filter is not permission to delete a query
gene or convert it to zero.

## Information matching for the other candidates

The above full-observed-gene controls are not automatically legal for the fewer-
paired-gene/reference route. STFlow is fixed-vocabulary supervised regression and
does not in this release answer never-trained reference-covered genes. A reference
completion readout is a disclosed extension, with the same reference and mean
information for all methods; mean completion does not prove second-moment
completion. Full paired Q supervision makes a richer-information ceiling.

Likewise an aggregate-event-count/local-joint-anchor learner has fewer observations
than full expression supervision. STFlow/PSSD/AS trained on complete local gene
counts are not equal-budget event controls. Use the existing molecular-field
event/count extension and independent-event likelihood as direct controls; label
full-expression generators as richer supervision unless an explicit matching
observed-data objective is constructed and tested.

## Smallest next implementation and present readiness

No scientific run is released by this packet. The immediate implementation target
is one common native query/mask/order/readout interface, common direct residual
baseline, and a documented state-coupled STFlow adapter if the fixed target merits
the cost. Constructed checks must separate prediction from target RNA, dynamic G,
missing/padding, schedule counts, same-draw query averaging, nonlinear scale and
cross-support coupling. Their success would establish computation only.

All six clinical genes remain absent from the old128panel; A1 raw header lacks
CD3E. Missing is not zero and a query cannot silently drop a gene/support or
renormalize after exclusions. Existing JPEG/scanner support remains uncalibrated;
native lattice adjacency does not establish55-um bins or cell contacts. A new
prospective panel/mask/source/scale contract remains necessary before any real fit.
The existing eight cases stay adaptive. If a structured candidate cannot beat
the same-query direct/map-product control or a matched generator at the declared
cost/information, preserve that result and do not move the target.
