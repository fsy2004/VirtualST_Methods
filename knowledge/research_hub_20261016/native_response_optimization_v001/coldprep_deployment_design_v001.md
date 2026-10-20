# D285 cold preparation, assay access and H-only deployment design

Status: COMPLETE SOURCE-ONLY INTERFACE CONSTRUCTION; UNIMPLEMENTED, UNEXECUTED,
UNMEASURED. Owner /root/response_coldprep_design, sole hub V020
01a15477-32e0-7ad2-b644-bc55f90c5ee0, 2026-10-20. Only this Markdown and its JSON
companion are owned writes. No imports, AST, compilation, tests, fits, numerical
data/weight reads, server, credentials, Git, canonical/index, chat or global-memory
operations were performed. Source-byte inspection/hashing is not source execution.
The critical optimized model is still being constructed by ROOT's separate owner;
this document fixes resource/information seams, not that unsettled model.

## 1. Concrete remaining problem and reuse

D282 already specifies complete preparation, teachers, initialization, C stacking,
global geometry, distinct frozen-reference/adaptive roles and H-only state.
D284 closes the first F gradient/step/prediction slice with 52 distinct constructed
contracts and preserved failures; its intake explicitly leaves preparation and
assay resident. Those are historical same-source computational receipts, not new
validation here. This design completes the missing interface, rather than
restarting the adjoint construction or its closed check queue.

Actual obstacles in inspected source:

| Source | Current behavior | Consequence for a new streamed implementation |
|---|---|---|
| response_v002/contracts.ResponseTrainingCase | Clones whole counts/mask; validate constructs another NativeTrainingCase and hashes full targets | A block-shaped wrapper around this class is not original-assay streaming |
| response_v002/preprocessing._align/_axis_fit | Aligns full case to union/panel, concatenates each patient's cases, retains complete centered data and Z | Memory scales with original assay/union and patient panel, before any neural replay |
| native_relation_v001/preprocessing.fit_preprocessing | Full union-aligned counts/masks retained for every patient; image hashes and full target hashes enter provenance | Panel/scalar fitting needs true original-column block access and honest replacement provenance |
| response_v002/observations.raw_descriptors/fit_observation_state | Exact NativeResponseSlide/NativeImageEncoder; all local/context tokens and all B descriptors concatenated | Bounded prefix replay alone does not make cold preparation bounded |
| stream_v001/contracts.PreparedSlide.from_slide | Requires a real full resident slide; custom source is compared to its pixels, then whole-slide observation/graph construction | New source manifests need their own H preparation; no fake old slide or identity injection |
| stream_v001/StreamTrainingCase.block | Keeps cloned full assay and performs repeated whole-target checks before slicing | It bounds returned target blocks, not original target storage or guard cost |
| stream_v001/learning._admit/_training_admission | Exact old model/prepared/case types; original v002 tensor identities required | A NEW capsule cannot be passed to old entry points by duck typing |
| stream_v001/prefix | CPU-only, live encoder/source binding, role-specific shards, no disk restoration API | New CPU64/GPU32 execution and reopened shards require an explicit new contract |
| response_v002/model._context | Strongly owns the resident slide, observation, graph and input-bound cache | No materialized slide survives in the NEW predictor or prepared-case handle |
| response_v002/persistence | Bounded old schema; complete metadata/numeric validation before factories; selected-only restore | Reuse the validation discipline, not the old schema tag for incompatible ancestry |

The new useful engineering capability is bounded original assay/image materialization
through a complete native-support fit and saved predictor. It is not a scientific
accuracy, novelty, clinical or measured resource claim. Whole-case compact tables,
global graph, finite solver graph, full heads/gradients/optimizer and output disk
remain explicit costs.

ROOT subsequently relayed the active critical construction (proposed math, not
accepted source): a fixed warm-direct baseline with its private frozen selected
tail, residual-task coordinate initialization followed by a learned Stiefel frame,
one differentiable B-global response normalization, and complete-case unit-norm
nuisance columns. This changes which state is fitted/frozen/learned. The finite-v002
axis recipe below is a baseline compatibility recipe, not a prescription to retain
raw-count fixed axes in the optimized model. No implementation is started while
the critical construction is unsettled.

ROOT relayed current local metadata: RTX4060 Laptop 8 GiB, about 7.2 GiB free,
15.7 GiB RAM/about 4.76 GiB free; local Kaiko ViT-B16 checkpoint/timm isolated
runtime and all eight HER2ST raw JPEG/count/selection inputs are present.
These are ROOT-supplied feasibility observations, not independently reread by this
worker; they do not prove a complete fit will fit. The design therefore prefers a
prospective local complete path when its later admitted budgets suffice. It does
not default to a rented server or open those assets now.

## 2. Stable external Interface: source session, capsule and prediction

Proposed NEW schemas/functions below do not exist. They belong in the eventual
NEW model family selected by ROOT; current accepted packages remain unchanged.
Use a closed registered recipe, not arbitrary callbacks or unvalidated executable
metadata. The small external Interface is:

```python
admit_sources(H_cases, fit_cases, *, source_plan, limits, ledger) -> SourceSession
prepare_native(session, *, B_case_ids, preparation_recipe,
               reference_factory, directory, deadline) -> PreparationCapsule
prepare_H(session, H_case_id, capsule, *, reference_factory,
          directory, deadline) -> PreparedHCase
fit_native(session, capsule, *, B_case_ids, C_case_ids, model_recipe,
           execution_plan, directory, factory, deadline) -> CompleteFit | IncompleteFit
save_h_only(predictor, directory, *, deadline) -> DeploymentReceipt
preflight_h_only(directory, *, limits, current_source_pins) -> CheckedDeployment
load_h_only(checked, *, factory, execution_plan, deadline) -> SourcePredictor
predict_native(predictor, session, H_case_id, *, request, sink,
               directory, deadline) -> PredictionSeal
```

SourceSession owns immutable manifest copies and bounded reader handles, never a
ResponseTrainingCase, NativeResponseSlide, whole NativeHOnlyBatch, target tensor,
RGB array or backbone. close() ends leases and releases handles. References held by
a lease are limited to declared reader/encoder handles; a handle cannot smuggle
the full slide into the capsule. An explicitly resident adapter may retain a
borrowed resident object, but declares its resident bytes and remains resident.

HCaseManifest has exact schema
virtualst.native_response_source.h_case.v001 and keys:
schema, case_id, model_patient_id, reported_patient_id, source_id, alias_ids,
support_ids, image, geometry, input_recipe, identity.
Unknown reported patient/source remains null with no invented label. model_patient_id
is the declared conservative grouping key, not inferred clinical identity.

* image = {source_identity, format_recipe, snapshot, dimensions, rgb_convention,
  coordinate_transform, storage, capabilities}. Source content identity differs
  from common input_recipe identity and model patient identity.
* geometry = {centers, component_ids, coordinate_recipe, support_order_identity,
  identity}. centers is a bounded numeric ArrayRef [N,2] CPU64 in the complete
  declared pitch coordinates; component_ids has exactly N entries. Both enter
  identity. Bounds, components, ordering and all global centers are admitted
  before rendering any chunk. Unknown physical MPP/capture remains unknown.
* input_recipe contains the exact nominal local/context boxes, white padding,
  bilinear pixel-center/halo/normalization, patch positions/coverage weights and
  ordered geometry names of the existing source recipe. A changed decoder level,
  orientation, coordinate conversion or resampling creates a new recipe identity.
* Each ID is bounded, ordered and unique on its declared axis. A geometry or
  image reference carries complete file/semantic byte specifications, not mtime
  alone. HCaseManifest contains no assay, mask, teacher, library size or target
  schema. A complete native support roster is identity-bearing even when a later
  request returns a subset.

FitCaseBinding is separate:
{schema, H_case_identity, case_id, model_patient_id, assay_manifest_identity,
original_support_order_identity, role, identity}. AssayManifest contains exact
ordered ORIGINAL gene_ids and support_ids, captured-count/observed semantics,
storage recipe and source identities. Bind equality of original support order and
case/patient, not merely equal row count. The input alias graph must conservatively
group shared reported-patient/alias/original image identities; known overlaps
across B/C/held or different model groups fail. This extends the v002 admission
rule without declaring unknown patients independent.

The three reader methods inside SourceSession are:

```python
read_assay(case_id, row_start, row_stop, original_col_start,
           original_col_stop, *, lease) -> AssayBlock
read_views(H_case_id, row_start, row_stop, *, lease) -> NativeHOnlyBatch
read_geometry(H_case_id, row_start, row_stop, *, lease) -> GeometryBlock
```

Each returns owned bounded arrays plus original slice/axis/content receipts and
does not retain the returned arrays. Bounds are nonempty exact integers, reject
bool, and must fit the admitted block plan before I/O/allocation. AssayBlock has
float64 counts and bool observed of exactly [rows,columns]; NaN iff unobserved,
finite nonnegative original integer-valued captured counts at observed entries.
A zero count can be observed. A missing fitted gene is synthesized NaN/False by
the panel alignment function, never supplied as an observed zero.

The panel alignment function maps the saved panel IDs to original assay columns,
coalesces adjacent original columns into bounded reads, then restores requested
panel order. It never reads all original columns to return a small panel unless
the underlying format explicitly forces that I/O and the plan charges it.
Duplicate/unknown requested output genes fail; an original assay can legally
omit a fitted panel gene. A training patient missing any selected gene globally
is a preparation failure. Missing C/held genes remain missing observations.

The first physically bounded assay adapter is a versioned counts/mask tile or
bounded row-range file reader with exact original axes; all physical tile sizes
are admitted before opening numeric payloads. For a large row-major NPY file use
bounded seek/range reads, not whole np.load then slice; a mapped full file does
not by itself prove bounded resident/page-cache memory. For TSV/H5/other layouts
a concrete bounded decoder/conversion receipt is necessary before claiming
support. A one-pass bounded ingestion may create canonical original-assay tiles,
but retains raw-file hashes, original order/dtype, conversion recipe and physical
read/decode work. An aligned panel cache is optional additional disk, not the
original assay, and cannot replace original ancestry.

## 3. Identities, pass leases and original-state compatibility

Identity domains are explicit:
original raw bytes -> decoded original assay/image recipe -> ordered case
manifest -> fitted capsule -> parameter snapshot -> deployment -> prediction seal.
Raw source bytes, semantic arrays, chunk partition roots and legacy tensor hashes
are different named fields. Canonical count hashing states dtype/endian/NaN-byte
convention and original C order. A merkle/ordered chunk-root identity depends on
its specified partition and is never relabeled as tensor_identity of the whole
old tensor. An optional legacy digest is computed only by actually streaming the
old header+complete original C-order byte sequence; its scan is charged.

A lease reduces repeated validation without weakening this execution contract:

1. Admit bounded manifests/axis/header inventories, shape arithmetic, byte quotas
   and known alias/group rules. Full hash original files once; verify frozen base
   identity once when constructing a declared encoder. Record attempted/returned
   bytes/calls and immutable snapshot capability actually supplied by the reader.
2. A controlled pass binds source roots, complete geometry, source closure,
   reader object versions, frozen/selected encoder state, module topology/eval
   flags, recipe, canonical support/gene traversal, precision and parameter
   snapshot. Per-block work checks range, axis/slice, leaf hash, live versions and
   expected flags. It does not hash/clone the whole source or state_dict per block.
3. On an actual immutable snapshot capability, retain its snapshot token until
   pass close. Read-only Python/NumPy flags and mtime are not that capability.
   For ordinary mutable files retain admission byte roots, verify every used
   bounded block against them and full-hash at pass end. Whole-source mutation
   invalidates the pass. This is cooperative integrity under the reader contract,
   not a malicious-Python sandbox or filesystem authenticity claim.
4. Close only after all pass/block receipts and end checks succeed. Caches/results
   remain provisional until then. Failure invalidates associated artifacts and
   rolls back the whole relevant optimizer/output transaction; no silent reopen,
   retry or lazy acceptance of an unverified source. Snapshot acquisition/release
   and end-validation work are counted.
5. Adaptive selected values may change between optimizer transactions. Their
   snapshot cannot change between first/replay/verification portions that require
   a fixed value. A new post-update verification lease binds the proposal snapshot.
   Frozen prefix/reference selected values cannot change within their complete
   fitting/deployment use. Guards use live versions cheaply and content hashes at
   controlled boundaries, not selected_state_dict clones per block.

A phase may use multiple passes under one immutable snapshot lease; ordinary
mutable-source multi-pass operations use an enclosing transaction whose final
full-source check precedes commit. Full hashing at every read is unnecessary;
omitting source integrity entirely is not acceptable.

The existing RGBViewSource calls the existing make_h_only_views wrapper, which
itself hashes full RGB twice per call in addition to outer validation hashes.
Therefore wrapping that entry point unchanged would retain block-count times
whole-RGB work. A NEW renderer wrapper must reuse/port the inspected numerical
ROI/grid/weight operations under this pass lease, with bounded used-ROI receipts
and admission/end checks. It must not disable guards in the old wrapper. The
actual accepted weight formula is clipped patch intersection divided by clipped
bag area, with row sum approximately one and no post-normalization; token
positions are 2*(index+.5)/14-1. The older deployment design's earlier proposed
nominal-patch-area weighting is not the current source recipe and is not reused.

There are two explicit compatibility routes:

* RESIDENT_V002: actual validated old cases, actual ResponsePreparation and actual
  NativeResponseModel use unchanged old entry points/serializer. Optional read-only
  resident adapters disclose borrowed RGB/assay bytes, repeated old validation and
  all original old identities. This retains existing evidence and cannot claim
  original-assay streaming or the NEW backend contract.
* SOURCE_CAPSULE_V001: NEW manifests/capsule/prepared handle/predictor/schema and
  execution entry points. No subclass trick, __new__ old object, monkeypatch,
  old schema tag, fake slide identity, forged NativePrefixCache owner, relaxed old
  validator or injection into ResponsePreparation metadata. A genuine resident
  comparison adapter can expose the same source values under the NEW Interface,
  preserving a cross-route equivalence oracle without making the objects identical.

This split is required because old model and learning admission use exact types,
whole tensor identities and resident ancestor keys. Merely changing their inputs
cannot implement the NEW route.

## 4. Cold preparation: finite source recipe, explicit accumulation recipe

PreparationRecipe is a closed versioned plain record. It separates
count_statistic_recipe, panel_rule, coordinate_recipe, observation_recipe,
nuisance_recipe, initializer_recipe and numeric_reduction_recipe.
ROOT may replace coordinates or nuisance construction in the optimized mechanism.
The capsule stores the selected recipe and pure shape specification, including
actual V or replacement-coordinate dimensions and N column meaning. It does not
globally assume K=2, m=f+l, q=m+3, descriptor dimension 3e+8, orthonormal V or any
particular grid beyond the registered recipe. The finite-v002 comparator recipe
below DOES require its actual orthonormal V[G,K], m=f+l and q=m+3.
An unknown recipe is rejected, not inferred from matching tensor shapes.

### 4.1 Patient statistics, panel, constants and scalar

Use sorted original case IDs and sorted patient IDs; union genes are lexical.
All cases of one patient share gene statistics and D_p. Let n_pg be the exact
observed count per original gene; eligible genes satisfy n_pg>0 for every B patient.
The source ranks eligible genes by descending mean_p(sum_observed Y/n_pg),
then lexical gene ID. An explicit common gene SET still uses the fitting cohort's
ranking within that set, as full-F control currently does; it need not retain B's
order. Preserve both B requested order and actual fitted order with a saved
bijection for scoring/output alignment.

A bounded implementation first scans original masks/values for validity and exact
integer n_pg, assay observed totals, and source identities. After denominators are
known, scan values again and accumulate patient means using source scaling
Y/n_pg before reductions. It must not accumulate an unbounded sumY/sumY2 then
divide: that can overflow where the current source's scaled reduction is finite.
Panel second moments use source order Y/sqrt(D_p)/sqrt(P), square, then sum.
Use finite checks on the actual scaled terms/accumulators and explicit numeric
caps; never silently clamp count magnitudes or discard patients/genes.

After panel selection one complete panel-mask pass computes exact D_p and per-gene
n_pg on the panel, including every case and every support. B D_p=0 fails.
Then source constant minimizer and scale are:

    initial_mean_g = [sum_p sum_i M_pig*Y_pig/D_p]
                     / [sum_p n_pg/D_p]
    second_moment = sum_p sum_ig M_pig*(Y_pig/sqrt(D_p)/sqrt(P))^2
    c_B = sqrt(max(1, second_moment))

The constant minimizer is not the panel-ranking patient-equal per-gene mean.
One optional extra scaled panel traversal produces these terms; n_pg and D_p
from sufficient statistics avoid rescanning masks when identities are unchanged.
Store exact counts plus floating means/normalizers, original source receipts,
panel ranking/ties/requested-set identity and every traversal's actual work.
Patient x union-gene statistics can be sharded; it is not an N x G table.

### 4.2 Finite axes, without patient concatenation

For the finite-v002 recipe compute the observed patient per-gene mean over all
its cases and center (Y-mean_pg)/c_B only at observed entries. Keep seed, private
CPU generator, initial normal draw, reduced QR, and largest-absolute-loading
positive sign convention. Shapes/rank and QR tie behavior are validated explicitly.

At axis step t use V_old and, per patient with all its N_p rows, ridge
rho_p=axis_ridge*D_p/N_p. For each bounded row block:

1. Visit panel gene blocks to accumulate each row's K x K masked Gram and K RHS;
   solve (V_M'V_M+rho_p I) z=V_M'centered for EVERY row, including empty rows as
   current _axis_fit does. No N*K*K store is required: B_s*K*K is enough.
2. Persist z in owned N*K shards; reread panel blocks to accumulate
   gradient=mean_p(2*residual'Z/D_p) and curvature=mean_p(2*||Z||²/D_p).
   Residual here uses V_old. All patient normalization remains complete.
3. After all patients, set step=1/(1+curvature), V_new=signed_qr(V_old-step*grad).
   Reread panel blocks using SAVED z and V_new to compute the recorded objective
   mean_p(masked residual²/D_p + axis_ridge*||Z||²/N_p).

The current objective is evaluated with updated V and previously solved Z;
refitting Z for that objective changes the finite recipe. The chosen bounded
recomputation plan pays THREE selected-panel traversals per axis step: Gram/RHS,
old-V gradient, new-V objective. Row solves = axis_steps*sum_B N_s; QR calls =
axis_steps+1. An alternate sufficient-statistic cache needs a separately pinned
storage/work recipe. Patient cases are never joined into one response nuisance
solve merely because axis statistics share the patient.

### 4.3 Frozen-reference descriptors and inventory

Reference encoder is eval, adapt_late=False, every reference parameter frozen,
float32 image path; admission and pass close compare architecture, selected
identity, frozen fingerprint, topology and flags. The reference selected state
must be established BEFORE capturing its own selected-version lease. Rebinding an
adaptive role or freezing it after claiming a reference prefix receipt is invalid.

Read one original view block. With ordinary no_grad, build its OWN reference
local197/context197 prefix, run the frozen local block11/norm, and compute:
normalized-native-weight local mean/std, frozen context prefix CLS, local/context
RGB channel means, and original geometry. The finite-v002 output is CPU64
[block,3e+8]. Use normalized float64 weights with the same variance epsilon and
promotion recipe. Release image/tokens/cache after descriptor shard and receipts
are sealed. No reference NativePrefixCache is passed into the adaptive encoder.
Adaptive prefix construction is a separate later paid operation initially.

Store raw descriptor shards [N,3e+8] on disk, in original case/support order.
Complete patient support totals give weights 1/(P*N_p); no assay mask changes
these H-only weights. Mean uses one shard pass; variance a second centered pass
about the frozen mean, sqrt and clamp_min(1e-6). Do not use E[x²]-E[x]² instead.
Seeded signed QR projection is fitted once and saved. Fixed-descriptor shards
allow later finite inventory passes without rereading pixels.

The first weighted center uses the original private generator AFTER the projection
normal draw and torch.multinomial over the COMPLETE canonical weight vector.
The smallest faithful implementation admits 8*N weight bytes even when descriptor
rows are streamed; replacing this with a custom cumulative RNG sampler is a NEW
random recipe. If that vector cannot be admitted, reject that exact recipe or
explicitly select a different preregistered recipe; do not claim unchanged finite
behavior. Each later farthest-first iteration scans all fixed descriptors,
excludes selected global indices and resolves equal maximum scores by first global
index. Each k-means step scans assignments against old centers, accumulates
weighted cluster means, retains empty centers, then scans again for objective
against updated centers. Counts include every center-distance and objective pass.
Softmax inventory, fixed channels and stain are produced in bounded row blocks.

PreparedHCase stores complete compact fixed/inventory/stain, one complete inventory
mean, full original graph/geometry references and identities. It does not retain
raw images, whole token arrays or original counts. Graph construction ports the
existing normalization-by-radius, same-component bins, neighbors sorted by global
index, math.fsum normalization and all cross-chunk edges. Candidate checks may
be quadratic; cap candidate work before unbounded inner loops as well as E.
A graph constructed on a requested subset is invalid. Compact N x f/C/3 storage
and full geometry/graph can be admitted resident or disk-backed under a named plan;
the finite solver's actual requirements decide admissibility, not this Interface.

### 4.4 Numerical meaning

Preserving finite formulas, iteration counts, seeds, ordering and branch rules
does not guarantee identical floating reductions. Blocked GEMM/summation,
CPU/GPU kernels, QR/multinomial implementation, reductions and overflow paths can
change values, rankings, chosen centers, QR signs, ReLU signs and solver stopping.
The capsule stores framework/backend/dtypes, support/gene block order, reduction
recipe, seeds, intermediate objectives/step sizes and relevant discrete decisions.
Declare tolerances prospectively against a genuine same-input resident reference.
No blanket bit-exact, exact selected-panel equality near ranking ties or arbitrary
device equivalence is asserted. A changed ranking/center/solver branch is disclosed
as a changed finite outcome, never rounded away by the checker. This source-only
design chooses no scientific tolerance or outcome threshold.

## 5. Entire learner: warmup through C, with no hidden resident NG

The detailed phase formulas in the bullets below define FINITE_V002_COMPAT only.
The optimized construction preserves the source/axis/information/transaction
Interface while replacing declared phase math. Its model recipe must assign each
artifact a lifecycle: fitted preprocessing, initialization-only, frozen predictor
state, learned parameter, or per-step derived statistic. A learned coordinate
frame is model-owned state with its own gradient/retraction/optimizer contract;
the capsule may save an initial frame but cannot silently freeze the final frame
or treat it as the old immutable preparation.V. Gene streaming must accumulate
its learned-frame gradient as required by the settled construction.

For the currently proposed optimized model, the phase plan additionally requires:

* Pin the warm-direct baseline snapshot, heads and PRIVATE frozen selected tail;
  retain their prediction identity across later response learning. A mutable
  adaptive-tail reference is not a frozen baseline. Its output can be gene
  streamed, but every needed baseline forward/read is charged.
* Produce residual-task initial coordinates under the declared snapshot and
  residual centering/mask recipe, then transition them to the learned Stiefel
  state. The old raw-axis fit is an independent comparator, not this initializer.
* Add a named complete-B response-statistic prepass at each required parameter
  snapshot. A single B-global normalization scalar is shared by all cases; do
  not replace it with per-H-case normalization or a cached previous-step scalar.
  Gather case loss contributions to that global statistic, then apply exactly
  ONE summed normalization VJP under the same snapshot. Per-case independent
  reverse/replay without this cross-case contribution is incomplete. The critical
  owner is deriving its exact formula, work/replay schedule and nuisance coupling;
  this document deliberately supplies no invented derivative.
* Generate complete-case unit-norm nuisance columns from the full support
  roster under the NEW nuisance recipe. Their norms and meaning cannot be
  inherited from old constant/stain columns or recomputed per image block.
* At final theta_B, complete the declared B normalization pass, bind its scalar
  to the final parameter identity, full B ancestry and preparation/source roots,
  and export it with learned V and the frozen baseline state. Query/C/held H
  never refits this B statistic. If the scalar cannot be finalized or its
  identity does not match exported parameters, the predictor is INCOMPLETE.

These are pending mathematical integration obligations relayed by ROOT, not
executed behavior or a claim that the optimized model is accepted/final. Decoder,
assay, pass lease, prediction sink and factory preflight are independent of which
closed model recipe ROOT subsequently accepts.

The NEW model-owned execution adapter must consume PreparationCapsule and
PreparedHCase directly. Its pure model_state_spec(model_recipe,capsule_schema)
provides exact parameter names/shapes/dtypes and trainable memberships before a
factory; its complete-case operations provide compact feature/readout blocks and
response/eco execution. It cannot call old NativeResponseModel by manufacturing
old preparation/slide objects. Existing head/solver arithmetic can be ported or
factored only in a NEW scope with old pins and behavioral obligations. ROOT fixes
that concrete adapter after the optimized mechanism is internally mature.

* Warmup: full patient-normalized direct (eco for eco arm) observed native risk,
  support/gene compression, one full-B optimizer transaction then complete no-grad
  proposal verification. Snapshot includes owned parameter/Adam/RNG/flags/buffers;
  connected zero vs absent gradients remains meaningful. Complete D_p is immutable.
* Residual teacher: freeze the warmup prediction snapshot. One direct readout
  traversal accumulates each patient's observed (Y-d)/c_B per-gene mean across all
  its cases. A second readout traversal centers residuals and forms row Gram/RHS
  with frozen coordinates. Finite-v002 teacher ridge is constant axis_ridge,
  DISTINCT from axis fit ridge axis_ridge*D_p/N_p. Empty teacher rows return zero
  and skip a solve. Persist only teacher Z[N,K], not direct/target NG. Frozen image
  or hidden features can be cached once, with complete paid readout traversals.
* Response initializer: image/direct parameters are outside the optimizer;
  reuse fixed image features at the warmup snapshot, recompute learned reader/
  background r under current response parameters. Use source
  e'Qe/(P*N_p*m), e=r-A*teacherZ; self/edge mean-square penalty weighted
  N_case/(P*N_p). Lambda has no loss path: grad=None is retained. Optimizer
  membership/reset follows the recipe. Removing unconsumed image gradients is
  an explicit work optimization; equality concerns fitted parameters/updates,
  not an invented equality of unused gradient buffers.
* Joint: one parameter snapshot for complete B first pass, finite F solver or
  separately named new derivative contract, gene-compressed adjoints and replay,
  then one update and full verification. beta=1-(j+1)/J for inverse; terminal beta=0.
  No sampled denominator, chunk-local inventory mean or response graph. Updated
  h/r are invalid after each update; frozen preparation/prefix requires a lease.
* B finalization: additional complete no-grad branch traversal, clear transient
  state, retain actual work. Completing the last optimizer step is not completing
  the predictor.
* C: freeze B predictor. Seal complete H-only d/f for ALL C cases before any C
  target arithmetic; then compute exact observed patient D_p. Report unusable
  patients, use only nonempty patients for a,b and direct risk. alpha=clip(a/b,0,1)
  or zero for no usable C/b=0. Disk rechecks use d+alpha*(f-d), at most 33 attempts,
  halve through the source schedule and finally zero. Risk checks reread sealed
  values/targets, not image/refit. Failure to pass its own saved-arithmetic check
  fails the attempt; it establishes only aggregate finite-C risk.
* Controls: direct and eco alpha=0, no C mixing; each arm independently fits
  weights/optimizer and own transforms. Full-F direct uses B+C and the original
  B panel SET, retains its own fitted order/scale then maps output to B order.
  Eco needs its own complete graph message/receiver/sender adjoints; inverse VJP
  cannot be substituted. Until implemented it is honestly pending, not silently
  routed to direct. All held arm/case predictions seal before once-only truth.

The C seal payload is 16*N_C*G float64 bytes; predicted held means 8*N_held*G
per arm. Store block sinks with exact axes, complete cover and content roots.
A caller request can reorder/subset saved OUTPUT only after full inventory/global
response solution. H-only predict accepts no assay, count mask, teacher or C state
handle. Saved-only rescore consumes saved predictions/truth, without source/model
factory, refitting or recollecting held truth.

## 6. Device and backbone residency are explicit recipes

The old PrefixStore accepts CPU only. The proposed
CPU64_HEAD_SOLVER__GPU32_IMAGE_v001 recipe keeps prepared compact tables, heads,
solver/PCG and optimizer on CPU64, sends bounded view/prefix/tail work to GPU32,
copies pooled features to CPU64 and carries the cast/copy VJP back to GPU32.
Charge synchronization/transfer bytes and keep no inference-mode saved tensors.
Device moves, batching and cross-device gradient accumulation are new numerical
execution behavior; compare to a stated reference with tolerances. CPU-only
remains a separately selected supported execution plan, not a runtime fallback.
GPU support cannot be inferred from accepted CPU fixtures.

For an initial memory-conscious NEW route choose SERIAL_DISTINCT_ROLE_INSTANCES:
construct frozen reference, finish all required H descriptors/observations for the
current phase, save reference selected state/spec/receipts, close/release it, then
construct adaptive instance and its independent tail/prefix stores. A new H
prediction may need a reference phase before the adaptive phase; factory instance
reconstruction is paid, and absence of overlap is verified by lifetimes and actual
resource records. No optimizer or fit occurs on reopen. Current v002 model needs
two resident encoder objects and therefore cannot implement this schedule unchanged.

A possible later FROZEN_SHARED_PREFIX_DISTINCT_TAILS recipe can own one frozen
patch/blocks0..10 foundation and separate frozen reference/adaptive block11/norm
tails. It may compute identical prefix bytes once and fan out under NEW typed role
receipts. It requires its own module/spec/identity, alias/eval/flag rules and
cross-route equivalence; it cannot double-bind an old PrefixStore or forge cache
owners. It is not part of the minimal slice and cannot be silently selected after
a memory failure. Reference/adaptive tail bytes remain distinct; do not count one
base factory once while actually rebuilding it, or claim zero prefix cost because
the base is shared. Root's optimized model may make this worthwhile later.

Factory pooling is explicit: logical factory requests, attempts/returns, fresh
base loads, immutable-content hash checks, transferred parameter bytes, live
instance IDs, reuse leases and releases are separate counters. A same-content base
reload is not free. Initial base strict weight load occurs before encoder
fingerprints/leases. Restoring selected tail state is allowed before selected
leases; rewriting whole state_dict after frozen-prefix guards are captured is
not. Shared object/storage is forbidden in RESIDENT_V002 and only legal under a
NEW recipe that specifies it.

## 7. Capsule and deployment schema; validate before any factory

PreparationCapsule schema virtualst.native_response_source.preparation.v001 has
exact top keys:
schema, preparation_recipe, dimension_spec, input_recipe, B_roster, original_inputs,
panel, count_statistics, coordinates, observations, reference, arrays, work,
source_pins, identity.
It stores ID/hash-only original ancestors and bounded numeric fitted state.
No target/image/cache/teacher is a fitted deployment array. Large preparation
audit statistics/rankings can be separate bounded referenced records during fit;
the exported capsule contains bounded deployment-required summaries and ID/hash
references to the audit. Audit-root identity remains bound even if that fitting
audit is absent at deployment; absent audit is not independently reauthenticated.
In particular, an enormous original-assay gene inventory need not be duplicated
in every model artifact. Any redaction/summary has an explicit schema and digest.

coordinates declares role=initialization_only or frozen_predictor_state under its
recipe; an initial frame is never confused with the learned final model frame.
For the optimized recipe, final V is in parameter_spec/numeric_members and final
B-global normalizer is in frozen derived predictor state with
{recipe, value_spec, final_parameter_identity, B_ancestry_identity,
preparation_identity, complete_pass_receipt_identity}. Its pure validator binds
the learned frame, frozen warm-baseline head/tail, final response parameters and
normalizer without reading training targets or invoking a model factory.

Pure dimension_spec validates per-recipe axes, gene/order/rank, nuisance column
semantics, descriptors, inventory, all tensor shapes and bounded products.
For finite-v002 state it includes c_B scalar >=1, nonnegative initial_means[G],
orthonormal V[G,K], observation mean/scale/projection/centers, and exact frozen
reference selected image tensors. Root's optimized coordinate/nuisance recipe may
declare different valid state; do not weaken finite-v002 validation to accept it.

NEW deployment schema virtualst.native_response_source.h_only.v001 contains:
schema, model_recipe, preparation, parameter_spec, execution_semantics,
fit_ancestry, calibration, source_pins, numeric_members, identity.
parameter_spec is pure, closed and exact, including active/inactive owned heads
if its model constructor requires them, all declared reference/baseline/adaptive
selected tails with their ownership roles, alpha and
all fitted state. No pickle, executable class names, arbitrary imports or code
from metadata. optimizer, RNG, teachers, raw targets/images and prefix shards are
excluded. Fit ancestry contains declared B/C/arm identities, mask/count hashes,
recipe IDs and fit completion seal, not training arrays. Calibration binds the
actual C prediction seal and recipe/alpha; it does not supply held RNA.

Use an exclusive plain artifact directory with bounded metadata and numeric NPY
members written incrementally; avoid building an entire NPZ/BytesIO archive and
all arrays in RAM. Numeric inventory includes exact file names, shape/dtype,
payload/header/file byte counts, data/file SHA256, endian/NaN convention and
aggregate quotas. Only allow closed file names, regular files, no symlinks or path
escape, duplicate JSON keys/members, extras or failure marker. Individual state
members may be row-sharded for genuinely large full-gene heads/V, using an exact
cover spec; no arbitrary ragged state or undeclared shard merging. Save numeric
members first, fsync, internally validate the draft manifest against all numeric
members, then install completion metadata last. Public preflight still requires
the exact completed inventory. Interrupted
outputs are unloadable, with best-effort failure receipt preserving original I/O
exceptions. Do not mask a write failure by retrying an output root.

preflight_h_only completes ALL metadata/domain/source closure/shape/bounds/hash/
finite/positivity/orthogonality/identity/ancestry/flags-spec checks before ANY
factory. Read numeric state in bounded members/row blocks. The resulting
CheckedDeployment is a typed immutable validated manifest+numeric-root lease,
not an enormous in-memory array dict. Load revalidates its root/lease immediately
before use to prevent replacing files after preflight. For a four-arm study,
preflight every leaf before the first reload factory.

Only after successful preflight and execution-plan admission:
factory -> declared base fingerprint/architecture -> selected-only restore ->
NEW model constructor from capsule/state -> canonical modes/flags and final
prediction identity -> live predictor. Construction itself may allocate parameters;
its pure parameter_spec and quotas precede factory. Selected reference versions
are captured after its own restore; whole frozen-base copies cannot invalidate
prefix leases. After load, no targets/audit source need to reopen. H-only deployment
builds a new complete H manifest/observations/graph, applies the saved transforms,
computes compact h/r and full-case z, then streams output. Export is not a
checkpoint-resume promise.

## 8. Known memory, actual work and deterministic branches

Let N be complete case supports, G_a original assay genes, U union genes, G fitted
panel, P patients, D descriptor width, e image width, C inventory width, f fixed
width, m response channels, K coordinate width, q nuisance columns, w head width.
All are admitted configurable dimensions derived from recipe/spec, not global
constants. Source-plan bytes are numeric payload bounds, not continuous RSS.

| Storage/work object | Honest initial accounting |
|---|---|
| assay returned block | 9*B_s*B_g bytes plus alignment indices/copies; original store remains physical disk or disclosed resident |
| patient-gene stats | integer n_pg plus floating scaled means, potentially P*U; shard if necessary, exact mask counts distinct from float sums |
| axis live/work | O(8*(B_s*K*K+B_s*K+B_s*B_g+G*K)); Z is 8*N*K disk; three panel traversals/axis step |
| reference live views | 8*B_s*3*224² bytes plus geometry/ROI, cat/device copies, prefix/late activations; library workspace unknown |
| descriptor storage | 8*N*D raw disk, optional 8*N*f projected disk, 8*N weight vector for exact multinomial recipe |
| adaptive prefix | local+context float32 8*N*197*e plus 8*N*196 weights disk and headers/manifests; live B_s only |
| prepared H | 8*N*(f+C+3) plus 8*C summary; full geometry/IDs/graph 40*E and graph construction workspace additional |
| teacher | 8*N*K disk plus 8*P*G means (can shard); two readout traversals, nonempty-row ridge solves |
| response/solver | Full blocks/nonimage finite F graph retained unless ROOT's new mechanism replaces them; no constant-memory whole pipeline claim |
| parameters | Full heads/V/selected tails and base residency, gradients, Adam moments, rollback and transient copies; count inactive owned heads too |
| C/held artifacts | C pairs 16*N_C*G; held means 8*N_held*G per arm; truth, rescore and complete manifests additional |

Every stage reports ledger deltas for attempted/returned/failed calls and logical
bytes separately: full source/base hash, bounded region/assay reads, physical read
amplification, conversion/decoded bytes, prefix/reference/adaptive forwards, local
tail/VJP, CPU-GPU transfers, descriptor/statistic passes, ranking/selection/QR/
axis/teacher solves, graph candidate/edge work, primal/adjoint/matvec/factor work,
output/seal writes, C saved-risk scans and export/preflight/reload factory work.
Counter ownership is explicit; sum deltas, not nested cumulative copies. An
exception without an internal receipt leaves that opaque work UNKNOWN, not zero.
Report sampled process RSS/VRAM with interval/scope if later measured; allocator,
driver/page-cache/library hidden workspace, Python overhead and opaque-call partial
work remain UNKNOWN until measured. Cooperative deadlines cannot preempt a
decoder/kernel/factory. Reserve budget before each admitted allocation/read/emit.

Deterministic branch rules fixed BEFORE outcomes:

1. Select named resident-v002 or source-capsule route and exact recipe/backend/
   residency policy. Unsupported kind/device/recipe fails before factories.
2. Exact requested original axes/roster, conservative grouping, lawful H recipe
   and full geometry must pass. No shrinking panel/roster/rank/steps/radius or
   replacing eco after a cap failure.
3. Preflight manifests/header products/bytes, complete model payload including
   gradients/Adam/rollback and known phase overlap. Choose block sizes from a
   predeclared finite search over the SAME model/roster before data arithmetic.
   Pick the largest admitted pair by a declared order; record all rejections.
   When unknown workspace prevents safe admission, do not claim local feasibility
   from payload formulas alone.
4. If local complete plan is admitted, use it; no rental need follows merely from
   a full-slide label. If no local full plan is admitted, finish the exact smallest
   scientifically informative prospective protocol/resource inventory. An explicit
   sampled ROI falsifier is a narrower task, not full-slide equivalence.
5. If the mature minimum discriminator concretely requires server resources,
   ROOT reports exact source/data/task/budget/output and its local failure reason
   before any server start; this design itself starts nothing.
6. Any changed source/state, incomplete solver, numerical failure, opaque I/O
   error, budget or deadline marks actual partial work and rolls back its entire
   provisional transaction. No silent direct/CPU/implicit fallback or cap rescue.
   A full fit is COMPLETE only after B phases, C recipe, export and preflight;
   held scientific completion additionally requires all seals/truth/rescore.

## 9. Minimum complete executable slice after ROOT settles the mechanism

The next slice is one NEW vertical source-to-saved-prediction path, not an
arbitrary list of many files. Its single acceptance scenario is:

bounded original-assay reader + complete H source -> B panel/scalar/coordinates/
frozen observations -> direct warmup -> residual teacher -> initializer -> joint
F or the separately selected optimized derivative -> B finalization -> all-C H
seal and scalar calibration -> incremental own artifact -> pure preflight before
factory -> fresh H complete-support prediction sink.

The minimum real adapters are a physically bounded original numeric assay reader
and the existing JPEG/resident-RGB H recipe exposed with honest resident decoder
cost. Actual tiled WSI support is not necessary for the locally present JPEG
discriminator. JPEG full decode can remain resident and declared; it does not
justify claiming a WSI region reader. Bounded post-decode view/prefix/assay/head
work can still make the complete local path useful. A genuinely bounded image
decoder is a later adapter if full RGB cannot be admitted.

Keep only two externally meaningful modules: Preparation (sources, identities,
leases, cold fit and prepared H) and Predictor (model-owned phase execution, sink
and state). They can have internal files as needed; file count is not evidence
of completeness. The optimized response mechanism's concrete math/parameter/
nuisance specification is the sole outstanding semantic dependency. The current
document does not authorize guessing it or writing a placeholder executor.

One genuine old-resident and one NEW bounded-source adapter establish the seam.
A tiny invented same-values resident reference checks finite preparation/state/
prediction meaning; targeted negatives cover original gene reorder/absence,
same-patient multiple cases, all-missing row, cross-chunk edges, ties/seed stream,
source/tail/axis mutation, incomplete read/late failure, preflight-before-factory
and output subset after full solve. Verify only the new obligations after writers
stop; old 52/69 evidence is not rerun by default. Counts of actual fits/updates/
factory calls follow the entire slice, including failed attempts. No such
execution occurred here.

A direct-only prefix+one-gradient demo would leave teacher/initializer/C/export
gaps and cannot be called complete source-stream fitting. Eco/four-arm orchestration,
source-format ingestion beyond the concrete local adapter, shared-base codec,
F-to-I changes and actual WSI remain separately named extensions when omitted.
Before scientific comparison all required independent controls must be complete,
with actual same opportunity/work reports; engineering completion alone does not
release real validation or select a scientific mainline.

Worker terminal state: COMPLETE_SOURCE_DESIGN / ALLSTOP. Only the authorized two
documents were written; static input pins and precise read scopes are in JSON.
ROOT owns intake, future source scope, validation release, canonical records/Git
and final integration. Scientific queue unchanged; no server or credential action.

