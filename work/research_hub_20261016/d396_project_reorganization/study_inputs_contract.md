# D396 selected native inputs and provenance bridge

Status: AUTHORED_UNEXECUTED, 2026-10-29. Owner scope is only the two new source
modules, this contract and `check_study_inputs.py`. No scientific import/check,
array header/payload, image/weight read, fit, encoder, server, installation,
download, deletion, Git/index/canonical edit was executed. Source inspection
alone does not establish payload availability/integrity or scientific benefit.

## Source decisions and original evidence

The complete prospective authority is
`work/research_hub_20261016/paradigm_evolution_20261026/prospective_native_comparison.md/json`;
it is not located in this report directory. PLAN19.0 and D396 failure audit keep
the inherited G128 F4/H4 task, three observation IDs, all197 local/context tokens,
original image-only ancestry, equal-group raw-count endpoint and strong M/F/Q/K7.
No new learners or weaker control are added by these adapters.

`knowledge/research_hub_20261016/image_context_study_v001/local_data_interfaces_v001.json`
is the existing selected source manifest. Its eight `cases[].source` records
give exact counts/selection path, bytes, SHA256, case/source/group aliases and
selection inventory; its `panel.genes` supplies ordered128 genes. The new
`plan_case_inputs` reads only that metadata and source path stats, requires the
complete8-case PrefixPlan.native_ids mapping and binds the metadata SHA256 into
each plan digest. Missing/stat-mismatched raw sources are failures, with no
fallback to a numerically convenient assay. Counts are original `.tsv.gz` for
every F and H case; converted arrays are not opened by this implementation.

The actual source mapping remains:

| Case | Reported group | Raw count source family |
|---|---|---|
| A1 | HER2ST_2021_A | work/research_20260929/her2st_cohort_inputs/A1/A1.tsv.gz |
| B1 | HER2ST_2021_B | data/HER2ST/85df7411b987a7dec3feff9718b869a7a82091ec/B1/B1.tsv.gz |
| C1 | HER2ST_2021_C | work/research_20260929/her2st_cohort_inputs/C1/C1.tsv.gz |
| D1 | HER2ST_2021_D | work/research_20260929/her2st_cohort_inputs/D1/D1.tsv.gz |
| E1 | STNET_HER2ST_BC23567 | work/research_20260929/her2st_cohort_inputs/E1/E1.tsv.gz |
| F1 | STNET_HER2ST_BC23810 | work/research_20260929/her2st_cohort_inputs/F1/F1.tsv.gz |
| G2 | STNET_HER2ST_BC23903 | work/research_20260929/her2st_cohort_inputs/G2/G2.tsv.gz |
| H1 | STNET_HER2ST_BC24044 | work/research_20260929/her2st_cohort_inputs/H1/H1.tsv.gz |

Selections use metadata-pinned original ST-spotfiles paths, except B1's
selection is beside its data/HER2ST count source. No table above proves present
material integrity; the planner and future selected readers establish their
separate stat and byte/hash stages.

Original parsing evidence: `src/virtualst/data.py:_native_integer` and
`load_her2st_counts`; original geometry/pitch:
`src/virtualst/native_response_optimized_v001/adapters.py:_her2st_h`;
cached ID producer corroboration: `src/virtualst/cohort.py:_selection_map`.
The old H constructor hashes image/count members; it is deliberately not called
for geometry. No module is imported during the source review.

## Callable contracts

`read_native_geometry(CaseInputPlan)` opens only authenticated selection TSV.
IDs are the exact original `int(float(x/y))` producer IDs in original order and
must equal the whole prefix axis. Pixel centers remain authenticated source
values. Scale matches original nominal image pitch: median distances of existing
+x/+y lattice neighbors, rounded with ties-to-even. It is not mpp or measured
capture diameter. Graph is the undirected union of each row's8 nearest pixel
neighbors, distance ties by literal native ID, unique pairs i<j and weight1;
degree>64 fails instead of truncating. Maximum1000 natives; no self edges.
Domain/coordinate/C0 identity binds complete inventory, source pin, geometry,
scale and graph rule. `GeometryRecord.as_scene_geometry()` lazily imports torch
and instantiates native_index with areas/capture/reference_area all None.
No subset rebuilds a scene graph/context. Missing RNA cannot remove H rows.

`read_native_counts(plan,CountReadAuthorization)` is an explicit deferred call.
The authorization binds plan digests and fitting versus sealed_truth phase;
ordinary fitting admits F cases only. It authenticates exact compressed bytes,
streams the complete gzip within128MiB expanded/16MiB compressed caps, bounds
source rows100000 and selected entries2million, joins literal native/gene IDs,
and interprets only selected numeric tokens. Decimal parsing follows original
nonnegative integer semantics through2**53. Duplicated genes/native rows,
malformed widths, invalid selected numbers and changed hashes fail. Stored
zeros are observed. Missing rows/genes receive NEW zero storage/False masks.
No historical NaN is silently treated as observed zero. Receipts retain source
pin, byte/hash/parse counts, missing axes and observed-zero counts.

`NativeSupervision.as_training_scene(family,evidence)` calls existing classes:
M/K7 NativeTrainingScene and F/Q FunctionTrainingScene include native_ids;
S STrainingScene omits native_ids and still strictly requires E1 microdomain.
No E0-to-atom adapter exists. CPU float64 count tensors and bool masks retain
exact source counts; no target normalization/offset enters H evidence.

`StudySourceIdentity.native_identity()` emits M/K7 source_identity and the three
observation keys plus admission/flags. `function_identity()` emits EXACTLY
source_id,input_admission_id,calibration_flags,observation_contract, as F/Q
requires. `profile_identity()` additionally requires explicit git for S.
Frozen `StudySceneIdentity` binds scene/group/full native/gene/domain/C0/coordinate
and observation identity. `prediction_identity` dispatches actual prediction
types and actual model family_tag constants, validates all axes/units/full scene,
rejects unions as native M results and exposes a cloned nonnegative mean plus
JSON work receipt. It does not invent calibrated uncertainty.

`StudyInputs(plans,fitting_authorization,truth_authorization,evidence_loader,
tail_loader,seal_verifier)` supplies controller methods `evidence(case_id)`,
`supervision(case_id)` (F only), `original_tail()` (once; caller retains state),
`release_truth_once(seal)` (all H only after independent disk seal verifier).
The latter marks truth attempted before the first read, so a partial failure
cannot silently retry. Every attempted read supplies an immutable JSON success
or failure receipt via `attempt_receipts`; failed work counters remain UNKNOWN
unless the supervisor records them. Controller must persist those receipts.
Seal verification failures read no truth and leave no consumed payload attempt.

Prefix and original-tail callbacks must use existing `cache_io` catalogue,
`plan_prefix_admission`/`iter_prefix_evidence`, and original14 ancestry
`plan_original_tail`/`load_original_tail_state`. These are not duplicated here.
Tail loader closure adapts existing3-tuple return to `(state, provenance)` while
persisting its third work receipt. The controller should retain F supervision
and original state rather than reread per fold; loading work remains explicit.

## Integration and unexecuted evidence

The controller/scorer owner agreed these precise method names and callback
seam. Its `saved_scoring.verify_prediction_seal(output,seal)` supplies the
independent verifier for all68 prediction fields and44 fit receipts. A permissive
callback is not valid real admission. The fixture checker deliberately uses
an invented verifier only to exercise the call order, with explicit synthetic
sources. `run_checks(exclusive_new_fixture_directory)` is AUTHORED UNEXECUTED;
it checks exact IDs, missing/zero masks, graph/scale consistency, integer/cap
failure, F-only access, seal-before-read, once-only truth and API key sets.
Root decides inclusion into the single frozen integrated invocation.

Source-inspection failures retained here: the initially requested prospective
path under d396_project_reorganization did not exist; actual path was located
above. A PowerShell brace-expanded rg command failed parsing and was replaced
with directory search. Neither failure accessed materials or ran checks.

Canonical import caveat: package `native_image_learning/__init__.py`
currently eagerly imports scientific modules. These new modules are individually
lazy, but canonical package import inherits that eager behavior. Root explicitly
accepts retaining canonical module identity and does not require an init rewrite
solely for wording. No import has been attempted to evade the freeze. Payload admission,
actual source-union freeze, behavior checks and hardware qualification remain
unexecuted. The full15.70GiB RAM/8188MiB GPU information boundary is preserved;
this work neither weakens control inputs nor claims measured fit feasibility.
