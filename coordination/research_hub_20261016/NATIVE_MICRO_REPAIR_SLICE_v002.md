# NEW native micro v002: concrete runtime and image-solver repair

2026-10-17 / D227 / root V010. D223 authorizes constructive code/algorithm
iterations and necessary minimum real tests. This is an ordinary NEW source
iteration, not a final scientific mainline or a reinterpretation of microv001.
Sole repo VirtualST_Methods. Routine gpt-6.1-sol/ultra, no fallback.

## Trigger and unchanged scientific contract

Actual v001 result is immutable: observed PRIMARY -68.6146769183% (all4worse),
preplanned BP +30.4237556683% (all4better),17m33.95s,independentcheckerPASS.
Both BP arms committed4updates then300s limit; observed accepted1head, noimage,
STALLED_LINE_SEARCH with nonzero gradients. Raw-g image trials1..1/128 all
overshot. PerBP~184s cachevalidation includes~162s binding/~97s frozenhash;
24 full validations/update versus244 prefix forwards once perarm.
Evidence knowledge/research_hub_20261016/native_micro_actual_result_v010.json.

Keep the native mean/observation/working objective/penalties/initialization/anchors,
three arm IDs/order, A-D fit/E-H score, original128panel/seed20261017/H-only16/32
support rule/full bags/context/zeros/missing, primary observed-vs-frozen target30/
strict>20/no win-count gate,64BP/12outer/8image trials/300sarm/2400s job unchanged.
No oldrun/card/output/cap/seed/panel rescue, extra arm, grid or held calibration.
All8 cases remain adaptive and one cohort. BP signal remains secondary evidence.

## METHOD V013 write ownership

Only NEW disjoint prefixes:

- src/virtualst/he_st_native_micro_v002/
- tests/he_st_native_micro_v002/
- knowledge/method_construction_20261016/he_st_native_micro_v002/
- work/method_construction_20261016/he_st_native_micro_v002/

All v001 sources/tests/receipts/results, root checker/scorer and canonical/Git
files are immutable or root-owned. Do not write outside these prefixes. No
server/transport/actual payload/model/fit or actual release by METHOD. New
constructed checks only, bounded targeted invocations <=60s each where feasible;
no blanket old suite. Independent subagents may own disjoint cache/training vs
integration files; record exact scopes and explicit STOP receipts. No new worker
chat/repository/worktree. Root owns the independent v002 verifier in separate
tools/tests/knowledge/work paths and all actual preparation/release/execution.

## Implemented mechanism required

1. Explicit NEW WindowEncoder subclass/session plus NEW fitting driver. Frozen
   RealBackend.fit hardcodes old imports, so use explicit NEW driver, not hidden
   monkeypatching. Reuse immutable v001 collect/objective/two-pass derivative,
   numeric head solver, tensor layout and initializer/anchors. Copy only necessary
   transaction envelopes to expose exact commit fences.
2. Once-bind shared source/base/frozen-prefix raw digest and per-input immutable
   pixel/geometry/window identity. Private canonical cache stores immutable bytes
   per complete [2,197,D] window, never a writable alias. Each replay produces
   fresh owned CPU scratch then unchanged CUDA FP32 values. Public access copies;
   charge conversion transient memory/time. Seal or globally rehash any mutable
   geometry/input alias. RGB is already bytes-backed; readonly flags alone are
   not proof of immutability.
3. Cheap per-window topology/object/storage/shape/dtype/device/stride/offset/
   requires_grad/_version guards and existing selected-state replay raw checks.
   Full shared-prefix raw-storage hash/source/input/cache proof at GLOBAL BP
   commit and each observed head/image acceptance boundary. Detect .data/storage
   mutation before publishing a checkpoint, with an explicit changed detection
   timing (commit boundary, not every per-image pass boundary). Never replace
   byte fences with _version alone. Corrupt prefix invalidates live encoder/cache;
   preserve last VERIFIED artifact, do not export/continue that live base.
4. Fence/deadline failure never accepts provisional parameters/optimizer state.
   BP restores both; observed preserves independently verified head/image states.
   Reserve10s audit/export allowance INSIDE the same300s arm budget; check before
   and after costly fences. If too little time remains, retain existing VERIFIED
   artifact and report UNVERIFIED_CAP/TIME_LIMIT; no post-deadline fresh GPU passes
   for reporting. Cleanup/rollback/metadata cost remains charged. Reserve is a
   declared policy, not a guaranteed runtime bound. Entry-capped work returns
   without snapshots/hashes/model work. Keep executed vs committed counts distinct.
5. NEW observed image direction at verified post-head state: fixed positive block
   metric eta_fusion=.001, eta_late=.00001 (including final norm), copied from the
   declared BP block rate scales. Known direct preconditioning, no novelty or
   AdamW-equivalence claim. p=-Dg; nominal sigma=-sum eta||g||². Across same8 trials
   t=1..1/128 restore phi0, install actual FP32 candidate, calculate delta64 from
   installed FP32 minus original FP32 and s=g64·delta64. Require finite/nonzero
   negative actual slope and F_installed<=F0+c*s+UNCHANGED original tolerances.
   Do not multiply s by t again. Log raw norm², metric norm², displacement, actual
   slope and numerical plateau. All-zero displacement is PRECISION_LIMITED, not
   stationarity; one nonmoving block does not erase another's movement. Invalid
   or non-descent candidate consumes trial but skips objective. Allreject restores
   phi0, keeps VERIFIED head. No new second-moment metric in this version.

## Card, result and persistence integration

Use genuinely NEW v002 card/release/seal/result schemas and owned scopes. Reuse
metadata-only historical Stage0 ancestry and saved raw-byte checks from microv001;
the actual old Stage0 proves only its unchanged listed core. Bind all v002 sources,
effective v001 training/streaming dependencies, this construction/configuration
(within METHOD-owned knowledge), exact support plan and independent v002 checker.
Raw base/saved Stage0 cards must stay byteidentical or explicitly embed both raw
copies. Do not repeat the old token probe or old Stage0 invocation.

Exact current v001 selected H-only tensor/metadata schema and numerical deployment
may be reused as an explicit old-core deployment view of the NEW selected tensors.
Deployment source_identity identifies deployment only; training version must be
honestly declared: fit_ancestry.method_id='native_micro_v002', same card/run/config
and fit source IDs/seed, plus NEW source pins/config references. No cache/RNA/
optimizer in H-only deployment. Root's new verifier will validate the new method
identity independently rather than spoofing the frozen v001 checker.

Each selected artifact directory contains metadata.json, state.npz and a NEW
training_provenance.json. ArtifactStore per-item schemas can stay unchanged;
NEW verifier expects these3 exact files. Provenance schema
virtualst.native_micro_training_provenance.v002 binds card_id/arm_id/source_digest,
training_method_id, new policy/config and effective source pins, last VERIFIED
commit/fence identity/status/step and exact metadata/state file pins. Include
initial VERIFIED state as distinct from updates; costs/accepted-state losses/caps
must remain truthful. Agree exact fields in INTERFACES_v002.md before finishing
producer; root checker consumes that contract. Keep3models/12predictions/4truth
barrier and original saved truth/prediction/score schema. New parent must not call
the old5arm gate. No actual release creator.

## Minimal decisive constructed checks

- Multi-image cached outputs/tokens/mu/objective/all selected gradients and one
  BP parameter+optimizer state equal old computation with valid uncapped inputs;
  same observed decision under identity metric, then declared block metric tests.
- Ordinary mutation, replacement and persistent .data write, cache numpy alias,
  wrong/expired tokens and input/cache ancestry mismatch rejected before commit.
- BP post-update audit rollback (moments/counters); observed before/after head/
  image fence failure retains last VERIFIED checkpoint. Costs never roll back.
- Entrycap, exhausted-before-audit, finite FP32 signed displacement, allzero/
  non-descent/nonfinite,8reject/plateau paths; no additional trial/late/backward
  calls except declared new numerical direction/guard work.
- Complexity assertions: prefix forward=W once, full sharedprefix hash grows
  with initialization/global fences/explicit exports, not images*pass boundaries;
  pixel hash with new input bindings. Walltime alone is insufficient proof.
- Old-core H-only reload prediction equivalence and NEW provenance tamper refusal.

Deliver source+tests, exact source copies/pins, version-qualified checks and a
compact completion/STOP receipt with helpers stopped. Root then reads actual
source, builds its independent literal runner/checker roundtrip and freezes one
NEW prospective real micro. No claim of a speedup/effect before actual evidence.

Integration clarification: INITIAL_VERIFIED can precede prefix-cache construction,
with an explicit empty-cache identity and complete source/base/input proof; a
partial cache is rejected and every later commit requires all image caches.
No extra prefix forward is performed just to save the initialized state.
Unchanged frozen GlobalBatch.identity still independently hashes inputs during
global passes. Session binding counters exclude that residual unledgered path;
do not claim total pixel hashing occurs only once. The shared frozen-prefix
fence complexity correction remains the concrete delivered scheduling change.
