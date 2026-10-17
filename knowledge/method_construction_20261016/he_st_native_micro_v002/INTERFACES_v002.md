# Native micro v002 producer/checker contract

2026-10-17 / D227 / source construction only. Four NEW micro_v002 prefixes only.
Old packages/results are immutable. Root V010 owns independent checker/canonical/
Git/server/actual preparation/release/run. METHOD uses constructed inputs only.

## Numerical and session interfaces

`cache.SafeWindowEncoder` subclasses frozen WindowEncoder with the same constructor.
It exposes `bind_batch(batch, *, budget, ledger=None)` and
`commit_fence(kind, *, budget, ledger=None)` returning the fence dictionary below.
`invalidate(reason)` permanently invalidates the live session/cache; ordinary
`controlled_pass`/features cannot be used afterwards. Frozen selected-state tensor
names and arithmetic stay unchanged. Cache storage is private bytes with fresh owned
CPU replay scratch; no writable torch/frombuffer alias to canonical storage.
The full prefix digest is shared across images, checked at global fences. Bind
source/base/pixels/geometry/windows once. Cheap identity/storage/version guards
are per window. Any potentially writable input/geometry alias gets global raw
content validation; cached proof is not a replacement for raw-prefix fences.

`transactions.bp_step` and `observed_step` match frozen training function options,
adding `commit_callback=None`, `step_index=1`. Return the frozen StepOutcome type.
They call `encoder.commit_fence` at exact BP/head/image acceptance boundaries.
`diagnostics['verified_commits']` is a list of commit dictionaries. Callback API:
`commit_callback(learner, commit, budget, ledger)`; it may export/publish a checkpoint
only within original budget after the fence, and may raise. A raised callback
does not accept that candidate. Costs/counts are never rolled back. Return flags
and q/phi correspond to the last VERIFIED checkpoint. Preserve separately verified
head state if image later rejects/fails. Entry cap returns without snapshots/hash.
Use an explicit work-budget view ending10s before the original300s deadline;
original budget still governs all fences/export/cleanup. Too little remaining
time means TIME_LIMIT with `candidate_status='UNVERIFIED_CAP'`, not a free hash.
The callback may return an optional prepared object exposing `publish()` and
`rollback()`. Export is staged first; the transaction checks budget, calls publish,
checks budget again, and rolls publication back on any failure before accepting.
None-return callbacks retain the simple callback protocol. Pointer/latest/logical
committed counts must restore on rollback; physical work/cost counts do not.

`transactions.selected_state_digest(learner)` is canonical SHA256: start with bytes
`virtualst.native_micro_selected_state.v002`, then sorted selected-state names,
append frozen canonical JSON `[name, numpy_dtype_name, shape_list]`, then C-order
little-endian raw float32/float64 bytes. This is independent of ZIP/NPY headers
and training/deployment architecture labels; checker can recompute from saved
metadata/archive name mapping. No gradients/optimizer/RNA enters this digest.

Commit dictionary, exact required fields:

```text
schema: virtualst.native_micro_verified_commit.v002
commit_id: digest(all other commit fields)
kind: INITIAL_VERIFIED | BP_VERIFIED | HEAD_VERIFIED | IMAGE_VERIFIED
step: nonnegative int (0 only INITIAL_VERIFIED)
verified: true
selected_state_sha256: canonical digest above
fence: returned fence dictionary
```

Fence required fields: `schema=virtualst.native_micro_fence.v002`, `fence_id`
(digest of other fence fields), `kind` (commit kind), `epoch` nonnegative int,
`verified=true`, `frozen_prefix_sha256`, `source_identity_sha256`,
`input_identity_sha256`, `cache_identity_sha256`. All digests64 lowercase hex.
Epoch increments only after completed successful audits. Constructor/initial
binding is not automatically a successful commit. A corrupt prefix invalidates
the live encoder; rollback can restore selected/optimizer only, not its frozen
weights. Prior VERIFIED disk artifacts remain usable with a trusted fresh base.
INITIAL_VERIFIED may audit an explicitly EMPTY cache set while all bound inputs,
source and base are fully checked (cache_identity is digest([])); a partially
populated cache set is rejected. Later commit kinds require complete caches.
Frozen GlobalBatch.identity still independently hashes image/geometry during
global passes. Session counters cover session-owned proofs, not every frozen
global-batch hash; no total-pixel-hash-once or actual speedup claim is made.

## Model provenance and deployment

Every selected model directory has EXACTLY `metadata.json`, `state.npz`,
`training_provenance.json`. First two use the unchanged safe v001 H-only format,
as an explicitly declared frozen-v001 DEPLOYMENT view of NEW selected tensors.
`fit_ancestry.method_id='native_micro_v002'`; run_id/config_sha256=card_id,
fit_id=arm_id; source_ids and seed unchanged. Use allowed source_pins/config_refs
to bind NEW execution policy, effective v001 training/streaming and source/config
bytes. Deployment implementation_identity alone is not full training provenance.

Provenance exact required fields (no extra fields):

```text
schema: virtualst.native_micro_training_provenance.v002
training_method_id: native_micro_v002
card_id, arm_id, source_digest
policy_id: sealed_bytes_global_commit_block_scaled_v002
policy_pin: portable repo-relative {path,bytes,sha256} for REPAIR_POLICY_v002.md
config_pin: portable repo-relative {path,bytes,sha256}
effective_source_pins: sorted portable repo-relative {path,bytes,sha256} list
effective_source_digest: frozen digest(effective_source_pins)
last_verified: commit above plus card_id/arm_id/source_digest/status=VERIFIED
execution:
  final_status: exact transaction status
  candidate_status: VERIFIED | UNVERIFIED_CAP | REJECTED
  retained_verified_step: nonnegative int
  audit_reserve_seconds: 10
  executed_bp_updates, committed_bp_updates, committed_head_updates, committed_image_updates: nonnegative ints
files:
  metadata: {path: metadata.json, bytes, sha256}
  state: {path: state.npz, bytes, sha256}
deployment_engine: virtualst.he_st_native_learner_v001
```

Source pins are copied from actual card.source_pins for ALL new v002 Python
modules plus effective frozen learner/{encoder,contracts,model,render,streaming,
training,persistence}.py, frozen score/operator and numeric solver Python sources.
All these must be present in the card. Config pin names
knowledge/method_construction_20261016/he_st_native_micro_v002/micro_config_v002.json.
There is no circular hash: provenance binds exported metadata/state, not itself;
outer model manifest pins all three files. Commit content digest must equal the
selected archive tensors. Model optimization status remains a separate truthful
outer model status, not a promise that the budget was not exhausted.
The bound `last_verified.commit_id` is recomputed after adding card/arm/source/status
fields. Final outer model `details` mirrors `training_method_id`,
`last_verified_commit_id`, `last_verified_step`, `candidate_status`,
`last_verified_commit` (complete bound object), `audit_reserve_seconds`,
`execution_counts` (the execution block above), and `cap_explanation` (bounded text).
Configuration fixed keys include `audit_reserve_seconds=10` and
`image_metric={"fusion":0.001,"late":0.00001}`.
No circular hash: H-only metadata binds policy/config/source refs; provenance binds
both H-only file pins and last_verified; outer manifest binds all three files.

## Orchestration/card

Genuinely NEW v002 card/release/seal/result schemas, method ID and work scopes.
Keep frozen individual model/prediction/truth/score formats and exactly3states/
12H-only predictions/4once-held reads. Support plan is the unchanged H-only rule,
128panel/roles/seed. Old Stage0 raw card/result/supervisor/CUDA texts remain exact
embedded ancestry; old proof covers its unchanged listed core, not NEW policy.
Full new source closure includes the NEW root checker (root supplies path), this
interface/configuration and effective v001 source. No actual release writer.

Image descent fixes D across8trials: fusion.001, backbone blocks11/final norm.00001.
Nominal slope is -gTDg; actual slope is g64 dot(installedFP32-oldFP32 in FP64).
Armijo uses F0+c*actual_slope+unchanged tolerance, never another t factor. q,
gradient and original phi fixed during trials. Count invalid/non-descent trials,
skip their objective, report allzero actual displacement as PRECISION_LIMITED.
Preserve NUMERICAL_PLATEAU under original tolerance. No moments metric/new variant.
