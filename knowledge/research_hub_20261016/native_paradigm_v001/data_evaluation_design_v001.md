# Native paradigm data, image views and saved-array evaluation design

2026-10-19 / D274 / HUB V018 / WAVE1. Status: SOURCE DESIGN COMPLETE; proposed
interfaces below are not implemented or executed by this packet. Sole repository:
`C:/Users/fsy/Desktop/VirtualST_Methods`. This delegate owns only this NEW Markdown
record and its companion JSON. ROOT owns shared contracts and integration. No
scientific intake, numerical result, release, final-mainline choice or performance
claim follows from this design.

## 1. One small interface, three internal modules

The data/evaluation module makes lawful populations, identity, ordering and saved
array scoring difficult to bypass. The fitting runner receives only fitting
`NativeTrainingCase` objects; prediction receives only `NativeHOnlyBatch`; the
original held-truth reader is supplied only to the evaluator. A prediction seal
is issued after all five model states and every held H-only prediction are saved
and reverified. Reverification never calls a model, image reader or original
truth reader.

Proposed NEW implementation locations, subject to ROOT's common contract:

| Module | Small external interface | Return / main invariant |
|---|---|---|
| `native_paradigm_v001/data.py` | `prepare_study(manifest) -> NativeStudyPlan` | Pure bounded metadata validation; no image/RNA/header/weight read |
| same | `bind_training_population(plan, F_cases, *, panel_size) -> TrainingPopulation` | Validated F/B/C tuples and immutable B-defined common panel; accepts no held cases or truth callback |
| `native_paradigm_v001/image_views.py` | `make_h_only_views(image_rgb, *, case_identity, support_geometry, recipe, limits) -> ViewBuildResult` | Real CPU RGB-to-accepted-`NativeHOnlyBatch` rendering, geometry and cost receipt; no RNA argument |
| `native_paradigm_v001/evaluation.py` | `evaluate_saved_predictions(plan, fit_refs, prediction_refs, *, store, truth_reader) -> EvaluationRef` | Verify complete persisted five-arm seal; open each original held observation once; save truth; score saved arrays |
| same | `score_saved(evaluation_ref, *, store) -> EvaluationReport` | Read only saved arrays/metadata and recompute all case/hierarchy/contrast values; no callback/model/input path |

`NativeStudyPlan`, `TrainingPopulation`, `ViewBuildResult`, `EvaluationRef` and
`EvaluationReport` are owned immutable records, with JSON-safe metadata and owned
array accessors. Internal `PredictionSeal` / single-use truth tickets are not
caller-constructible public state. They enforce the cooperative runner contract;
they are not a security sandbox against arbitrary malicious Python code.

The real adapters are a caller-array adapter and the existing permit-bound
file-intake pattern. Both satisfy the same image/count identity contract. A
future file adapter must retain explicit release, byte/dimension bounds and
orientation checks; this packet does not decode any file or authorize a run.

## 2. Source facts that determine this design

* Accepted `NativeHOnlyBatch` has one local/context 224 view and 196 token weights
  per original support; `NativeTrainingCase` adds counts/mask separately
  (`native_query_v001/contracts.py:37-129`). Its generic count contract permits
  nonnegative continuous values, so the NEW dataset adapter must additionally
  enforce original captured-integer semantics.
* Frozen execution/micro adapters establish support order from selection before
  RNA, preserve raw RGB/orientation, use explicit side L and the global
  image-bag geometry, and consume the held attempt before decoding
  (`he_st_native_execution_v001/adapter.py:285-414`,
  `he_st_native_micro_v001/adapter.py:139-195`). These return the older
  `ImageInput`, not a production `NativeHOnlyBatch` bridge.
* Frozen global geometry distributes a native pitch-square bag over globally
  aligned atoms, possibly in multiple full windows. Its coefficients are
  intersection area divided by clipped bag area, with no post-normalization
  (`he_st_native_geometry_v001/geometry.py:204-285`). This is an image-bag
  average, with no calibrated capture kernel or physical fine-field claim.
* The native learner's renderer already specifies CPU32 bilinear nominal-box
  sampling, white at each interpolation tap and `(uint8/255-.5)/.5`
  (`he_st_native_learner_v001/render.py:12-29,62-100`). Older token geometry uses
  bicubic context resizing (`he_st_tokens_v001/geometry.py:90-115`); these recipes
  are distinct and must never be selected by a hidden fallback.
* Frozen execution already demonstrates the required event pattern: all models,
  all predictions, one held intake per case, persisted truth/predictions, then
  independent scoring (`he_st_native_execution_v001/runner.py:117-191` and
  `contracts.py:77-111`). Its fixed old arm IDs/case lists are not reused as the
  NEW paradigm's registry.
* `he_st_native_scoring_v001.score_case` supplies pure NumPy native SSE/MSE and
  mask-aware diagnostics; `aggregate_scores` explicitly makes case-equal relative
  reduction primary and separately reports a ratio of mean MSE
  (`he_st_native_scoring_v001.py:102-177,247-309`). Patient/source hierarchy is NEW
  composition; using the old aggregate's defaults would change the intended
  estimand or import obsolete thresholds.

Source bytes, hashes and inspected ranges are pinned in the companion JSON.
Frozen459 matching is ROOT-supplied context, not a check rerun by this delegate.

## 3. Exact metadata schemas and identity levels

Use versioned schemas `virtualst.native_paradigm.study_plan.v001`,
`case_identity.v001`, `common_panel.v001`, `image_views.v001`,
`prediction_set.v001`, `evaluation.v001` and `evaluation_report.v001`, each with
the common `virtualst.native_paradigm.` prefix. Reject unknown top-level fields;
carry qualified evidence in explicit `evidence_refs` records, not arbitrary
unbounded metadata. `null` plus a status is required for an unknown identity;
the string `UNKNOWN` must not become a shared patient or independent source ID.

Each `CaseIdentity` contains the following exact named groups:

| Group | Required fields and meaning |
|---|---|
| observation | `case_id`, `slide_id`, `observation_source_key`, `dataset_id`, `assay_id`, `count_unit`, `count_reader_recipe_id`, `native_support_convention`, `support_units` |
| source | `reported_source_group_id`, `analysis_source_group_id`, `source_identity_status`, `source_evidence_refs` |
| patient | `reported_patient_id`, `reported_patient_namespace`, `analysis_patient_group_id`, `patient_identity_status`, `global_donor_alias_status`, `patient_evidence_refs` |
| aliases | `known_alias_edges` with typed endpoints and relation (`same_patient`, `serial_section`, `same_slide`, `same_image_rehost`), `unresolved_alias_questions`, `alias_evidence_refs` |
| image/support | ordered `support_ids`, `support_order_sha256`, `centers_xy_identity`, `image_reference`, `selection_reference`, `image_shape_hw`, `coordinate_transform_id`, `input_recipe_id`, `geometry_identity` |
| roles/history | `outer_role` in `F`/`HELD`, `inner_role` in `B`/`C`/`NOT_APPLICABLE`, `split_group_id`, `adaptive_history_status`, `clinical_join_status` |

References are bounded `{path, bytes, sha256}` metadata from caller authority;
metadata-only preparation may use existing manifest pins and file sizes, but
cannot read/hash image/RNA/weight payloads. IDs are distinct, ordered, bounded
strings. Support IDs remain image-selection IDs; no RNA-dependent filtering or
row renaming. `assay_id` and support units are explicit strings with provenance;
unknown physical diameter or capture kernel stays unknown.

The study plan binds ordered cases, expected arm IDs, fitting/held split groups,
B/C groups, alias policy, all case identities, common input recipe, panel rule,
scenario protocol, aggregation/contrast contract, source closure identity,
limits and optional prospective decision rule. It has no learned values or held
count/header summaries. Runtime receipts bind the actual image/count identities
to the predeclared references without replacing their ancestry.

Known aliases/serial sections are kept in one split group by a deterministic
connected-component rule. No known group crosses F/held or B/C. A confirmed
cross-source alias also joins analysis source groups before source-equal
aggregation. An unresolved alias is not evidence of disjointness: explicit
`UNKNOWN` status remains in every output. Protocols requiring proven independent
groups reject unknown independence; an explicitly adaptive descriptive protocol
may proceed with that limitation and no independence claim.

Repeated references to the same original count-observation/support identity do
not create extra evidence. Reject duplicate observation roster entries unless a
separate predeclared repeated-measurement estimand explains their weighting.
Known image rehosting alone does not prove that two RNA exports are identical;
record both image alias and original count ancestry. No post-outcome deduplication
or case dropping is permitted.

### Retained HER2ST limitations

The current identity intake binds A1/B1/C1/D1/E1/F1/G2/H1 to reported study
patients A-H. All eight remain repeatedly adaptive and from one cohort. Within-
study reported-patient labels do not prove global donor independence. E-H image
sources match known STNet rehosts, while the current count ancestry is the author
HER2ST matrices; the RNA exports are not interchangeable. Global donor aliases,
current-export missing-row causes and encoder pretraining overlap remain unknown.

The clinical workbook's F/G/H/I IDs conflict with current F/G/H folder IDs; no
clinical attribute, subtype or donor join is inferred from a folder letter.
Store `clinical_join_status=CONFLICT_NO_LETTER_JOIN` and the intake evidence ref.
The legacy printed-oligo(dT) 1k ST captured counts are neither Visium nor cells;
per-image calibrated physical diameter remains unavailable. These are live
receipt-derived limitations, not fresh payload verification.

## 4. B/C/F, panel and array contracts

The exact NEW core arm order agreed with the orchestration design is:
`jco_query`, `jco_readout`, `joint_regression`, `fixed_extra_read`, `full_F_direct`.
For this exact five-arm mode require at least three F patient groups, at least
two B groups and a nonempty C group; F is exactly B disjoint-union C. A low-patient
replacement remains an explicitly different protocol, not an arm substitution.

The first three independent neural/preprocessing/basis fits use B and use C only
for final coefficients; fixed-extra-read and independent direct fit all F with
their own scales/initialization/weights. All arms use the same B-defined gene SET.
The NEW outer handle reorders every arm's returned gene columns by gene ID into
the exact B panel ORDER before saving predictions. It rejects duplicate, missing
or extra IDs; shape equality or set equality alone is insufficient.

`bind_training_population` runs the accepted `fit_preprocessing(B,panel_size)`
panel rule before C target inspection. Store selected ordered genes, actual B
case/patient IDs, rule/source identity and preprocessing ancestry in the panel
record. The rule requires every selected gene observed in every B patient and
ranks by its accepted patient-equal mean rule; it is not changed by this packet.
The actual fitted B-arm panel must agree again before sealing. Full-F learners
may rerank internally, but cannot reselect a different set. A missing full-F
panel gene that the frozen preprocessor cannot retain yields
`UNSUPPORTED_COMMON_PANEL` before a full-F fit; never select replacement genes
using F or held headers. Common starts do not imply identical full-F gene-keyed
head initialization or final features.

| Value | Exact shape/type and meaning |
|---|---|
| H | accepted `NativeHOnlyBatch`, CPU32 local/context `[N,3,224,224]`; CPU64 `native_weights[N,196]`, `token_positions[N,196,2]`, `geometry[N,Q]`; ordered geometry names include `log_native_mass` |
| fitting case | accepted `NativeTrainingCase(H,gene_ids,Y,M)`; CPU64 `Y[N,G_assay]`, CPU bool `M[N,G_assay]`; no held case accepted |
| original/saved truth | NumPy float64 `Y[N,G_panel]`, bool `M[N,G_panel]`; integer finite nonnegative Y on M, NaN exactly on `~M` |
| saved prediction | NumPy float64 `mean[N,G_panel]`, finite nonnegative on every entry including truth-missing entries; continuous native means are allowed |
| saved axes | exact ordered support and common panel gene ID lists, plus case/source/patient/assay/recipe/model/source-closure identities |

Zero is observed, including an all-zero row. Absent rows/genes are NaN/False.
Gather observed entries before residual arithmetic. Original string-to-float
decoding must retain the frozen reader's finite nonnegative exactly representable
integer check; a generic float parser followed by rounding is insufficient.
No held library size, RNA depth, count normalization, scale fitting, gene ranking,
mask-derived feature or teacher payload enters H or prediction. A fully empty
held observation is an explicit evaluation failure and is never dropped.

The common prospective scenario protocol for the first three arms is
`canonical_plus_whole_patient_and_geometric_block_deletion_original_B_v001`.
ROOT will implement NEW composition because frozen JCO and regression currently
have different deletion sets. The study plan binds the protocol ID and H-only
predeclared block manifest; each model receipt binds its exact semantic scenario
declarations, dictionary and calibration identities. Model-specific scenario
hashes need not equal each other, but the declared deletion semantics must match.
This design does not claim the frozen implementations already share a certificate.

## 5. Actual RGB -> H-only bridge

`make_h_only_views` must perform real sampling, not wrap precomputed embeddings
or demand that a caller manufacture all tensors. It has no decoder, count reader,
backbone or device transfer. Its result includes accepted H, image/support/recipe
identities and actual rendering/array/hash cost counters.

### RGB and orientation

Accept an owned/copyable contiguous-compatible NumPy `[height,width,3]` array with
an explicit encoding: `RGB_UINT8_0_255` (uint8) or `RGB_FLOAT32_0_1` (finite
float32 in [0,1]). Reject RGBA, grayscale, CHW, nonfinite/out-of-range floats and
unlisted dtypes; never infer scale from maxima, quantize floats, auto-rotate or
apply stain/intensity normalization. Convert uint8 to CPU32 u=rgb/255; use declared
float input as u. The encoding is identity-bearing, even for numerically matched
values. Caller supplies a source/transform record tying raw orientation and any
explicit pixel-coordinate transform to the same support centers. Image shape,
dtype/encoding, source reference, coordinate transform and pixel bytes are hashed
only in authorized runtime, not WAVE1.

### Support and view recipe

Proposed recipe ID: `native_support_local_context_pitch_square_rgb_v001`; ROOT
must freeze its canonical recipe payload and final input identity before source
implementation. A different coordinate/weight/normalization rule needs a new ID.

* Require finite CPU64 centers `[N,2]` in global image x/y pixels, origin0,
  aligned to original ordered support IDs and within the image. Explicit positive
  integer `side_pixels=L`, grid14, output224 and `context_scale=2` are part of
  geometry. No L/center is estimated from RNA or hidden library depth.
* For support i, local nominal box is center +/- L/2; context is center +/- L.
  Feature sampling uses full nominal boxes, retaining white padding outside the
  source image. Do not clip then resize. Use the native renderer's output-center
  rule, CPU32 bilinear `grid_sample`, `align_corners=False`, white-at-each-tap
  formula `sample(u-1, zero_padding)+1`, then `(sample-.5)/.5`. Pin backend/version.
  Preserve both full 197-token sequences through the encoder; zero membership
  does not crop tokens before self-attention.
* Declare `support_kind=PITCH_SQUARE_CLIPPED_IMAGE_BAG`,
  `capture_kernel_status=UNKNOWN`, and `support_units=IMAGE_PIXEL_CONVENTION` for
  the initial bridge. The observable RNA support remains its original native
  captured-count label. This square is the image representation convention, not
  a claim to know the physical capture kernel. `KNOWN_CAPTURE_KERNEL` requires a
  separate evidence-backed geometry recipe and currently returns
  `UNSUPPORTED_CAPTURE_RECIPE`; it cannot silently become a pitch square.
* Partition the local nominal box into 14x14 source-pixel cells. Recommended
  weights are exact cell intersection areas with the image-clipped bag divided
  by the clipped bag area, matching the retained image-bag average convention.
  Compute and check the row sum with the prospective tolerance; do not repair it
  by post-normalization. Padded cells have zero measurement weight. Set the
  `log_native_mass` feature from the actual sum of this dimensionless image-bag
  weight row, never from RNA. Count units are unaffected by image weights.
* Recommended token positions are centers of these nominal local cells in global
  source x/y coordinates, transformed by `(2*x/W-1,2*y/H-1)` in that order.
  Recommended initial geometry names are only `('log_native_mass',)`; ROOT owns
  freezing exact position normalization/names in the shared contract. An
  unresolved recipe cannot execute or be given a completed identity.

This NEW support-centered14-grid view recipe deliberately has its own identity.
The frozen global-origin atom/window representation may need more than 196
tokens across multiple full windows for one off-grid support. It cannot be
losslessly packed into one accepted support row by copying A, truncating tokens,
rebinning or changing the window owner. Reject a legacy global geometry object
as `UNSUPPORTED_LEGACY_GLOBAL_LAYOUT`; retain its source/normalization behavior
unchanged. Any future global-layout adapter needs its own accepted computation
and equivalence tests. Sharing the sampling formula does not establish identical
image features or predictions between those layouts.

Before allocation enforce image/ROI, support-count, returned-view, grid,
geometry and peak-workspace caps. Views alone require
`2*N*3*224*224*4` bytes; additional arrays and transient buffers are budgeted
separately. Report ROI pixels/bytes, render calls, local/context views, host
seconds, owned copies and identity-hash bytes. Large calls may return explicit
bounded chunks with original IDs under a separately frozen batching rule; a
partial batch is never represented as a complete case. No image decode, physical
fine resolution, molecular additivity or fine-field identification is claimed.

## 6. Five-arm barrier and once-only original truth

The main runner owns fitting and H-only model calls. The evaluator takes only
saved references after `PREDICTION_SEALED` events. Its exact required order is:

1. `STUDY_PLAN_FROZEN`, `TRAINING_POPULATION_BOUND`, `B_PANEL_FROZEN`; all fitting
   source/recipe/panel/scenario identities are explicit before C supervision.
2. Each of five accepted final model artifacts is persisted and independently
   validated; then `ALL_FIVE_FITS_SEALED`. No unfinished fit becomes an implicit
   direct substitute. Optimizer-limited accepted-state finalization is reported
   separately from an unfinished model/calibration/export.
3. For every core arm and every expected held case, predict H-only, reorder by
   gene ID, save CPU64 array plus full axis/identity metadata, and verify bytes.
   No held truth callback is passed into a predictor. Save all `5*H` references.
4. Evaluator revalidates the exact five model set and exact case-by-arm rectangle,
   source/protocol/model/panel identities, support order, case geometry/assay/
   image/input-recipe identities and every saved array/hash. Cross-arm metadata
   for the same case must agree. Persist an exclusive `prediction_set.v001` seal;
   only then emit `ALL_CORE_PREDICTIONS_SEALED` and issue private truth tickets.
5. For each held case consume its ticket BEFORE limits/header/decode. Open the
   original count observation exactly once for all arms, align by the sealed
   support/panel IDs, validate native integer/NaN/zero rules, save Y/M and metadata,
   verify saved truth, then discard live truth. A failed attempt remains consumed.
6. After all original truths are saved, emit `ALL_HELD_TRUTHS_SEALED`. The scoring
   module now rereads predictions and truth only from the saved store. Persist
   every case score and explicit hierarchy/contrast report, then final evaluation
   manifest. `COMPLETE_SAVED_EVALUATION` requires every expected case and arm.

The truth reader interface is internal `open_original(case_id, *, ticket)` and
has no header/peek/statistics method. Its reference metadata may be prepared
without payload I/O. Source read attempts, successful reads and failed attempts
are distinct counters. Prediction and truth writes are exclusive and bounded;
partial directories retain failure receipts and cannot be loaded as complete.

`score_saved` resolves only verified in-store references from an evaluation
manifest, hashes arrays, validates IDs/dtypes/shapes/finite values/masks and
recomputes case scores and aggregations. It rejects source/model/recipe/axis
tampering, missing arms/cases, extra prediction aliases or changed protocol.
Calling it repeatedly opens no original input and performs no model forward.
Compare its canonical report to stored reports in the independent verifier.

## 7. Native risk and descriptive hierarchy

Use raw count-unit squared error over observed entries. For case c and arm a:
`SSE[a,c]=sum_(i,g:M) (mean[a,c,i,g]-Y[c,i,g])^2`,
`n[c]=sum M`, `R_case[a,c]=SSE[a,c]/n[c]`. Nonfinite subtraction, squaring or
reduction yields an explicit failed evaluation, never an omitted case.

For a declared patient group p with several slides/cases, use
`R_patient[a,p]=sum_(c in p) SSE[a,c] / sum_(c in p) n[c]`.
This is patient risk over all of that patient's actual observed common-panel
entries; it does not give an extra independent vote to every slide. Then:

* `patient_equal_raw_MSE[a]=mean_p R_patient[a,p]`.
* `R_source[a,s]=mean_(p in s) R_patient[a,p]` and
  `source_equal_patient_equal_raw_MSE[a]=mean_s R_source[a,s]`.
* Preserve `case_equal_raw_MSE[a]=mean_c R_case[a,c]` as a separately named
  descriptive value, including the existing historical comparison when selected.

These are explicitly different finite estimands. Resolved source groups must
partition resolved patient groups. A patient/source ambiguity, cross-source
alias or missing identifier must be resolved by the predeclared grouping policy;
it cannot be assigned a synthetic unique patient/source to enable a macro score.
Reported-within-study patient groups can be used descriptively with qualified
identity status, while global independence stays unknown. If a requested
hierarchy cannot be formed, return `UNAVAILABLE_UNKNOWN_GROUPS` with the exact
missing units; do not silently substitute case equality. In the current one-
cohort HER2ST identity record, no multi-source generalization follows from any
source grouping. A differing legacy `observation_source_key` alone is not proof
of an independent acquisition source.

The plan must explicitly select `primary_metric_id`, `comparison_unit`,
`candidate_arm`, `reference_arm`, weighting and any decision rule; there is no
default primary or inherited 20/30-percent threshold. Retain all five arm metrics
and pairwise candidate contrasts without selecting a best held arm/checkpoint.
If historical `mean_case_relative_reduction_percent` is selected, preserve it
exactly; reporting a patient/source macro does not overwrite that primary.

For a case contrast define `Delta_case[c]=100*(1-R_case[candidate,c]/R_case[ref,c])`.
`mean_case_relative_reduction_percent=mean_c Delta_case[c]` differs from
`relative_case_mean_MSE_reduction_percent=100*(1-mean_c R_case[candidate,c]/mean_c
R_case[ref,c])`. For example reference risks [1,9] and candidate [0,9] give 50%
versus 10%; this is a handwritten algebra illustration, not a computed result.
Patient/source relative contrasts carry equally explicit metric names and the
same declared aggregation level. Absolute MSE difference is reported separately.
Reuse the existing zero-reference convention: zero/zero gives zero reduction;
positive candidate with zero reference is undefined. Record undefined units and
return a null aggregate instead of adding epsilon or dropping those units.

No spot/gene/block/scenario/sample-size p-value or confidence interval is emitted.
Means, ranges, wins and differences are descriptive for this adaptively reused
finite dataset. A future inferential protocol needs validated donor/source units
and a separate prospective specification; no efficacy conclusion is chosen here.

## 8. Failure states and minimum invented integrated check

Exact error codes proposed for immutable failure receipts:
`INVALID_IDENTITY`, `UNKNOWN_INDEPENDENCE_UNSUPPORTED`, `KNOWN_ALIAS_SPLIT`,
`CLINICAL_JOIN_CONFLICT`, `INVALID_NATIVE_COUNTS`, `INVALID_MASK`,
`UNSUPPORTED_COMMON_PANEL`, `UNSUPPORTED_CORE_FIVE_POPULATION`,
`UNRESOLVED_IMAGE_RECIPE`, `UNSUPPORTED_CAPTURE_RECIPE`,
`UNSUPPORTED_LEGACY_GLOBAL_LAYOUT`, `IMAGE_VIEW_LIMIT`, `INCOMPLETE_MODEL_SET`,
`INCOMPLETE_PREDICTION_SET`, `PREDICTION_IDENTITY_MISMATCH`,
`TRUTH_BEFORE_PREDICTION_SEAL`, `TRUTH_ALREADY_ATTEMPTED`,
`TRUTH_IDENTITY_MISMATCH`, `EMPTY_HELD_OBSERVATION`, `PARTIAL_WRITE`,
`DEADLINE_EXCEEDED`, `NONFINITE_SCORE`, `SAVED_ARRAY_TAMPER`,
`UNAVAILABLE_REQUIRED_PRIMARY`.
Unknown groups allowed by a descriptive protocol are a qualified status;
`UNAVAILABLE_UNKNOWN_GROUPS` affects only that explicitly requested hierarchy.
A required primary that is unavailable leaves the evaluation without a complete
primary result. No failure changes the case set, panel, held budget or final arm.

The smallest subsequent integrated check is one invented run with F3=B2+C1 and
two held cases, two supports, two genes, the exact five stub H-only predictors
and literal nonnegative predictions. It uses handwritten arrays only; there is
no optimizer, learning trajectory, actual biological payload, weight or server.

* A throwing original-truth accessor checks that all five model and ten
  prediction artifacts have been durably verified before any original open.
  Removing the last prediction must leave original-open attempts at zero.
* Each original held accessor succeeds once and throws on a second call. Include
  one genuine observed zero, one absent gene/support entry (NaN/False) and
  distinct patient/source metadata. After successful evaluation, replace every
  original reader/model with an unconditional throwing object; saved-only
  rescoring and verification must still succeed with unchanged identities.
* Return one full-F stub with reversed internal gene order; common-ID reordering
  must recover the correct saved order. Missing/duplicate genes, swapped support
  IDs and tampered recipe/source/model hashes must fail before original truth.
* Give two slides to one reported patient in a separate literal saved-score
  fixture to distinguish case versus patient/source weighting. Check the exact
  [1,9] / [0,9] relative-effect illustration, zero-reference undefined state,
  unknown donor/source preservation and no pseudo-replicate inference fields.
* A separate tiny RGB-only bridge fixture exercises in-image and clipped-edge
  supports, explicit uint8/float32 equivalence for matching values, white padding,
  axis/weight/log-mass identity, bounds and legacy-layout rejection through the
  public `make_h_only_views` interface. It does not instantiate an encoder.

These are planned checks, not checks executed by this WAVE1 delegate. Existing
native scoring/reader/renderer behavior is reused with source-linked credit;
only the NEW hierarchy, bridge and cross-module event contracts need additions.

## 9. Bounded production gaps and handoff

1. ROOT must freeze exact image-view position normalization/geometry names,
   canonical recipe payload and shared identity schemas, then implement the
   actual array bridge. Legacy global layout requires explicit rejection.
2. ROOT must supply NEW five-arm composition and the unified patient+block
   scenario protocol without editing frozen dependencies, including full-F
   direct's supported common-panel path and explicit output reordering.
3. Existing file intake targets older ImageInput; a new accepted adapter must
   bind original selection/support/count identity to the new H-only bridge,
   preserve bounds/orientation and integrate exclusive saved-array storage.
4. Global donor aliases, one-cohort source isolation, F-H clinical mapping,
   pretraining overlap, current-export missing-row causes and physical capture
   calibration remain evidence gaps. This packet does not solve them by metadata
   naming. An actual dataset may therefore support only qualified adaptive
   descriptive evaluation.
5. Dataset-specific payload/encoder readiness and any scientific release remain
   unmeasured/unreleased here. The minimum invented integrated check follows
   shared-contract implementation; no broad old-suite or new efficacy test is
   requested by this design.

ALLSTOP: this NEW two-file design scope is complete. No source/test/canonical/
index/Git edits, source imports/AST/compile/tests/fits, scientific arrays,
biological image/count/weight reads, server/credential access, new agents or app
messages were performed. Only static source/metadata inspection, owned design
record writes, JSON readback and file-byte/hash inspection were used. No writer
or process remains for this delegate; ROOT owns integration and subsequent work.
