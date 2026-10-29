# Native contextual calibration implementation

2026-10-29 / V036. AUTHORED UNEXECUTED source construction. No Python imports,
checks, data/weights/pixels, encoder calls, scientific processes or fitting were
executed. No qualification outputs were read. No existing four-family study arm
was added or changed. The algorithm usefulness and >=20% goal remain unmeasured.

## Owned source and callable interfaces

New `src/virtualst/native_image_learning/native_contextual.py` contains:

- `NativeContextModel`: candidate family `native_contextual_calibrated_v1`.
- `NativeGenericContextModel`: generic contextual shape with identical
  N-softmax total/prototype/finite-CD block; family
  `native_contextual_generic_calibrated_v1`.
- `NativeContextTrainingScene(NativeTrainingScene)`: explicit native-index-only
  supervision adapter, including ordered native/panel IDs, masks and observation
  units. Existing S supervision/microdomain guards are untouched.
- `initialize_native_contextual(seed=..., config=..., dtype=..., device=...)`:
  initializes either exact family reproducibly without changing caller CPU RNG.
- `fit_native_contextual(model, scenes, schedule=ProfileSchedule(...), identity=...)`:
  typed adapter to actual shared finiteCD/statistic/backtracking/rollback fitting;
  it is not a copy of the S learner.
- `NativeContextPredictor` and `NativeGenericContextPredictor`: distinct
  inference schemas, inheriting the common save/query transaction. Wrong-schema
  load must fail before allocating the model. `model_from_config` admits only
  these exact family IDs.

Adjacent `check_native_contextual.py` supplies `run_check()` returning two
computational-contract records, plus executable `main()`. It is authored and
UNEXECUTED. This writer touched only the new source, checker and this note.

## Complete changed computation

The candidate receives existing native descriptor/prefix evidence through the
shared full-domain encoder/scaler. Native observations remain statistical
indices. There is no area, capture integration, physical field or subspot claim.
The full H-only summary uses the encoder's canonical full native-index list.

Each bounded component embedding, local H and full summary predicts bounded
dimensionless capacity Z and anchored composition p. Positive normalized sender
and receiver tables define component emissions and affinities. Bounded H and
coordinate-distance attention assigns strictly positive normalized weights over
each supplied graph row; isolated nodes receive a self edge. Full-domain bounded
attention pools emissions once. Exactly T restarted neighbor/global recurrences
retain direct emission at every step. Every recurrence, attention normalization,
global reduction, sender/receiver and encoder path is differentiated literally.
There is no equilibrium solve, implicit adjoint or finite-PCG derivative issue.

The fixed all-binary configuration set contains empty/singletons and coactivation.
Optional bounded state-conditioned pair effects allocate no parameters when
disabled. Capacity, composition and exact configuration occupancy contract with
atom-free native-varying response `exp(beta + h D V - fixed_global_constant)`.
Beta/D/h are bounded, V has nonzero unit-norm effective columns, and distinct
nonzero initializations preserve joint response gradients. The constant is
scene-wide, independent of native rows and genes, and cancels in q. It is not
local normalization. Lost positive exposure/loading norm/normalizer fails rather
than clipping. R=0 is a complete static-response statistical comparator.

The complete canonical native shape sums to one per component/gene. The total
basis sums to the canonical native index count N. Its fitted coefficients are
counts per native reference, never tissue density. Shared-total coefficients
are calibrated from observed, group-weighted fitting-native means; missing counts
are excluded and genes without any observed fitting entry fail. Every objective
uses the same fixed initialized coefficients and finite cyclic sweep count.
The actual finite coefficient trajectory and projection tie convention remain
in the reverse graph; there is no envelope/optimality assertion.

The generic comparator removes all sender/receiver/state/configuration/response
factor parameters. It uses the same full H, bounded component embedding, the
same restarted neighbor/global operator and a generic bounded positive neural
response. It retains exactly the candidate's N-softmax basis, c initialization,
coefficient ridge, finite-CD schedule, group weighting, shared fit transaction
and query normalization. Its output-loading quadratic and the candidate's
effective-D quadratic use the same saved regularization weight but are different
shape priors. Capacity/penalty equivalence and sufficient fitting opportunity
must be designed prospectively; equal parameter counts or scientific fairness
are not asserted from this source. No generic formation parameters are dormant.

## Integration verified by static source reading

Root owns and has authored the following generic seams in `profile_fit.py`:
initialization callback, predictor-class callback, exact native family/schema
load dispatch, source pins including native_contextual/native_fit, and native
contract labels separating statistical graph from physical contact/area.
The existing once-per-full-panel regularizer and streamed `predict_mean`
dispatch are reused. The new constructors, callbacks and schemas match those
source seams on static reading; execution remains unreleased.

Actual fitting returns the last accepted private theta with its matching finite
c and objective. The adapter attaches terminal half raw-risk and separate
coefficient/theta/model penalty values algebraically from this accepted state;
no query counts or fresh objective evaluation are used. Tiny cancellation errors
in the derived raw risk are retained, not silently clamped. Finite CD KKT residual
and gradient norms remain optimization diagnostics, not global convergence.

## Whole-domain cost and persisted state

The fixed graph is supplied by the admitted native input producer; its saved
`graph_recipe_id` must identify the coordinate-neighbor/tie construction. This
consumer validates structural axes through the existing evidence/encoder and
does not independently prove graph producer provenance or reconstruct it. Graph
edge weights are fixed input metadata; attention uses graph SUPPORT, H and
coordinate distance. No physical edge-weight law is inferred. Changing a query
subset does not change edges, summaries, N, global attention or denominators.
Changing the full sampling layout may change outputs; no density invariance.

State/recurrence memory is bounded explicitly by declared value estimates;
response parameters, coefficient matrix, edge-feature materialization and native
gene outputs also have finite caps. Response blocks slice native rows and genes
with checkpoint recomputation while retaining full recurrence operands. Generic
output blocks use the native-output cap. Shared profile fitting replays complete
encoder/context per gene block at fixed theta and releases each backward tape.
Prediction encodes full H once and detaches output gene blocks before continuing,
so response/recurrence query tapes are released. All canonical outputs precede
ordered native/gene subset selection. No dense N-by-N graph/covariance appears.

Counters retain encoder/tail transfers/visits from the shared encoder, recurrence
and edge-channel visits, full reductions, checkpoint response visits, output
values and fitting CPU initialization values. Shared fitting counts CD work,
objective attempts/retries, accepted states, state clone bytes and elapsed time.
These are declared operation counts, not measured peak allocator/kernel work;
actual peak memory/runtime remain unmeasured. Caps do not prove adequacy on real
prefixes or scientific panels.

Predictor persistence includes exact family/schema, complete config/bounds/T,
encoder/scaler/ancestry, full response/context state, fitted c, panel and assay
units, fitting identities, initialization and finite schedule/source pins.
New scenes retain their own full-domain/native-list IDs. Query consumes only
saved state plus full lawful H/geometry, with no counts/teachers/local fitting.
This is inference persistence, not optimizer/RNG training-resume persistence.
The direct-positive-total alternative is not silently stacked or implemented.

## Authored verification and scope limit

`run_check()` creates tiny invented native descriptors including an isolated
node. For BOTH candidate and generic it checks full q/N identities, streamed
versus retained shapes, finite full/split gene objective/gradient equality,
once-per-panel regularization, a recurrence-parameter finite difference through
finite CD, actual shared fitter, terminal decomposition, saved reload on a new
scene, ordered query subsets and wrong-family schema rejection. It asserts no
pass now. A collective source freeze/release must precede execution.

Neither source nor invented checks establish group transfer, H information,
biological specificity or the >=20% endpoint. The convex native-mean total hull,
overlap/redundancy, source artifacts and H-private gene response remain real
limitations. The existing M/F/Q/K7/constant comparison remains independent.

Read depth: complete new E0_CONTEXTUAL_CALIBRATION and JSON, existing original
contextual design and prior source/interface slice, fresh shared profile fitting
initialization/statistics/finite-CD/objective/gradient/transaction/load paths,
NativeTrainingScene validation, common encoder interface and native geometry
contracts. This node made no new primary-paper reads or claims of reviewing
qualification results. Earlier source/derivation reading remains at the stated
depth in contextual_implementation.md.
