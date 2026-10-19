# D266 / Complete the fixed-dictionary native reference-risk method

2026-10-18 direct user: keep developing the complete method/paradigm, then validate.
The primary route remains sustained D253 internal construction. This NEW package
implements the accepted FULL reference-usev006 and ROOT intake, not a real card.
Sole repo VirtualST_Methods; ROOT V016 owns canonical/Git/integration. Routine
helpers requested gpt-6.1-sol/ultra, no fallback/runtime assertion. All old source,
v00222checks/query38/relation31/scientific245pins and adverse results are frozen.

## Complete computation and precision

NEW `src/virtualst/native_envelope_v001/` has exactly NINE source files:
__init__, contracts, training, risk, certificate, basis, dictionary, model,
persistence.py. Compose the exact immutable native_relation_v002 class; its
23-file closure plus NEW9 gives32sourcefiles. Never patch old module globals.
Only invented CPU inputs and targeted unresolved contracts may run after ALLSTOP.

Fit the complete current-state PMRI on patient-grouped B. The caller declares
nonempty B patient IDs and a block_manifest BEFORE C supervision; C is the
remaining fitting patients, outer held patients appear nowhere. All learned
panel/scales/weights/moments/basis use B only. B internal episode exclusion is not
OOF. C independently supervises coefficients against a frozen dictionary. Final
code/basis/weights must equal that calibrated dictionary; no full-data refit.
Same native genes/assay/support/masks, whole-patient grouping and counts units.
Gene weights missing throughout C are0. Full-F probe-matched direct remains a
strong independently trained comparator; same-statistics output-only mode reuses
the same envelope organization. Active capacity/work differ.

Use CPU64 mixture/risk/solver. Encoder precision remains frozen image32/head64.
Candidate mean is the complete native convex combination with direct remainder,
not code/logit averaging. Numerical recipe `native_mixture_cpu64_v001` explicitly
renormalizes only roundoff-level simplex excess, checks nonnegativity/finite
values, and returns exact d for zero corrections or entrywise all-null ACTIVE
branches. Zero effective-weight branches never influence the exact-null decision,
so calibration retention and deployment pruning have identical floating outputs.
Certificate rescoring uses THAT actual float forward; Gram arithmetic alone is
not the authority after a numerical repair. Negative/nonfinite coefficients or
substantive simplex violations reject. No global no-harm or count-tail theorem.

The NEW contracts.CalibrationCase is fitting-only, with owned read-only NumPy
arrays: case_id/patient_id; direct[N,G], branches[S,P,N,G], basis[N,K],
counts[N,G], observed[N,G]bool; ordered scenario_ids/gene_ids/reference_ids.
It validates only observed counts (finite nonnegative integer), retains missing
values outside mask, and is NEVER a prediction argument or deployment payload.
All cases agree on axes. Global scale is learned on B, passed explicitly.

## ROOT / contracts.py, training.py, __init__.py and integration

ROOT defines checked arrays/JSON/hash utilities, CalibrationCase, SolverConfig
and mix_native(direct,branches[P,N,G],basis,coefficients[K,P,G]). SolverConfig:
ridge>0, outer_steps/inner_steps>=1, dual_step>0, gap_tolerance>=0,
certificate_shrinks>=0; finite prospective values, no outcome search.

`fit_envelope(cases, *, B_patient_ids, block_manifest, backbone_factory,
base_reference, relation_config, panel_size, config, device='cpu')` is the complete
new trainer. EnvelopeFitConfig declares total seconds, base FitConfig, SolverConfig,
basis_anchors, and finalization_fraction. Reserve compilation/rescore/export.
Default query; readout uses independent v002 output-only learner. Train once on B,
freeze it; compile scenarios/basis, produce ALL C H-only predictions before target
arithmetic, fit coefficients, strict rescore, verify final canonical code identity,
then construct predictor. Counts/masks never enter H forward or basis.

For fewer than3 fitting patients, the prospective labelled DIRECT_LOW_PATIENT_MODE
fits independent v002 direct on F; P=0 bank/coefficient shape[K,0,G]. If B has<2
while F>=3 reject the invalid split. No usable C: B direct output with zero
correction, DIRECT_NO_CALIBRATION_MODE. A complete calibrated zero result is
distinct from incomplete finalization. Any deadline/identity mismatch returns
NO_COMPLETE_PREDICTOR with checkpoint/report, never a completed PMRI fallback.
No new actual source/data/base weights/server study is queued.

## Solver/certificate helper / risk.py, certificate.py

Own tests/native_envelope_v001/test_risk_certificate.py and risk_completion.json.
`fit_coefficients(cases, *, scale_squared, config, deadline=inf)` -> CoefficientFit
with owned coefficients[K,P,G] and JSON report. Gene-stream G/b using complete
cross-reference/basis terms and actual observed-entry patient denominators.
Per gene E_qv=w'G_qv w-2b_qv'w, objective canonical-average E+ridge||w||².
W is product of K nonnegative capped P simplices. Constrain every nonempty q/v.
No diagonal-only approximation or worst-excess objective. Keep feasible zero.
Finite projected quadratic/dual updates, ROOT weak affine lower bound, feasible
ray repair and explicit MAX_STEPS/gap uncertainty; no Slater assumption.

`certify_coefficients(cases, coefficients, *, scale_squared,ridge,deadline)`
returns strict empirical feasibility/objective report. `repair_and_certify(...)`
returns CertificateResult(coefficients,report), shrinks along ray as needed and
retains structural zero. Use exact Fraction.from_float on SAVED finite native
predictions/counts and scale for authoritative calibration risk differences;
this is an exact certificate of those floating outputs, not new patients. Do
not claim rigorous optimizer gap unless LB rounding is bounded; otherwise gap
is explicitly NUMERICAL_DIAGNOSTIC. Exact zero is complete only if the complete
training/calibration/finalization pipeline finished within its deadline.
Fraction row-simplex checks prevent accepting a floating overshoot as exact W.

Tests resolve specific math: empty-scenario repaired optimum1/(1+lambda),
conflicting patient laws force0, off-diagonal Gram effects, weak bounds and
finite stopping, original-entry exact feasible versus unsafe candidates/missing
targets. No broad synthetic efficacy/seed/parameter search. All helpers draft
tests without importing/compiling/executing source; ROOT alone executes once
after settled interfaces and explicit ALLSTOP.

## Dictionary/basis/model helper / dictionary.py, basis.py, model.py

Own test_dictionary_model.py and model_completion.json. `compile_scenarios(model,
B_cases,block_manifest,*,deadline=inf,caches=None)` -> ScenarioBank. Bank owns
codes[S,P,G,R],available[S,P,G] and scenario_ids/reference_ids/gene_ids,
model_identity,canonical_identity,metadata; first scenario is `canonical` and
must equal exact installed base compiled state. Block manifest maps EXACT B
case_id -> ordered block-ID sequence matching native supports. Geometry/case
provenance is caller-declared; do not learn blocks from RNA or C. Same patient's
block may span cases. Each (patient,block) changes only that reference's moments/
code, n<2 becomes unavailable0. Use stable observed-set centering. Old frozen
compiler correctly rejects changed fitting inputs: implement NEW deletion
moments, never bypass/monkeypatch its guard. Verify original B count/mask/image
ancestry against base preprocessing. Deletions do not remove B from theta's
training ancestry and are not variance estimates. Charge all replays/compiles.

`fit_basis(model,B_images,*,anchors,deadline=inf,caches=None)` -> BasisState
own mean[D_u],scale[D_u],anchors[K,D_u],metadata and identity. K1 constant pi=1,
no extra query probe. K>1 uses B-only u (first probe_width coordinates of
zeta=[u,u²]), std floor and deterministic farthest anchors with stable-ID ties;
reduce K for fewer distinct B probes and record it. `basis_values(state,u)`
is a pure stable softmax. Metadata binds dictionary ID and B images, not C.

`decompose_batch(model,H_batch,bank,basis,*,prefix_cache=None,deadline=inf)`
-> (direct[N,G],branches[S,P,N,G],pi[N,K],costs): H-only, no labels; reuse ONE
encoded image state for probe/direct/conditional reads. Charge dense projections,
conditional/null reads, CPU bridge and basis work; no unimplemented caching
speedup. Frozen v002 `_probe_from_state(encoded)` may be reused without editing
it. Produce each complete conditional native mean; do not average branches here.

`NativeEnvelopePredictor(base_model,basis,coefficients,*,provenance)` owns copies,
binds exact class/source/schema, compiled bank and parameter versions. It offers
architecture(), prediction_identity(), predict_mean(H_batch,*,gene_ids=None),
coefficients (owned accessor), basis (owned accessor), costs. Reject stale base,
wrong axes/recipe/gene order, mutable metadata/payloads. P matches exact compiled
B axis; coefficient order[K,P,G]. H-only input only. Predict canonical bank only;
skip exact-zero branches and constant basis, count actual active work. No counts,
C records, risk matrices, deleted banks or optimizer in prediction object.

## Persistence helper / persistence.py

Own test_envelope_persistence.py and persistence_completion.json. Exact new class
and schema virtualst.native_envelope.h_only.v001. Exclusive NEW directory with
base/{metadata.json,state.npz} (frozen v002 export), envelope.json,envelope.npz.
The outer bounded plain JSON + NPZ_STORED includes only coef/basis arrays and
lawful ID/hash provenance, binds ALL32sourcefiles and exact base artifact hashes.
No extra directory members, symlinks, pickle, target/moment/calibration/optimizer
payloads. Preflight outer inventory/axes/shape/recipe, array hashes, source and
base identities BEFORE caller factory. Then frozen load_h_only, construct exact
predictor, require prediction identity. Head-only base restoration remains old
component evidence; test only changed outer state and one fresh-process new-H.
Save/load signatures match old (model,directory,ancestry=None)/(directory,
backbone_factory,device='cpu'). Incomplete export remains un-loadable with a
failure receipt. Coefficient/basis changes invalidate joint state. Current v002
alone cannot accept these new fields and remains byte-identical.

## Ownership and completion

Source helpers may write ONLY their registered NEW paths/receipts and scratch.
No scientific imports/compile/tests/fits/server/Git/canonical by helpers. Receipts
under knowledge/research_hub_20261016/native_envelope_v001/; scratch work/.../
native_envelope_v001/. ROOT owns all integration and a finite changed-contract
set after all writers STOP. PYTHONPATH src + tests/native_query_v001 +
tests/native_relation_v001 + tests/native_envelope_v001; unique fixture name.
Reuse old evidence. Complete trainer, controls, deployment, failure/cost and
strict-certification behavior before any grouped real validation. No per-version
automatic experiment or additional ordinary human approval stage.
