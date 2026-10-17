# Stable root runner / independent saved-checker outputs

D234 NEW fusion-native micro. Root owns run_fusion_native_v001.py and IO; the
temporary checker writer owns only verify_fusion_native_v001.py plus its NEW tests.
Old cards, method schemas and raw inputs are not opened by a saved-only checker.

JSON canonical form: sorted keys, compact separators, allow_nanFalse; SHA256.
card_id=digest(card without card_id); source_digest=digest(sorted source_pins).
Each pin is {path,bytes,sha256}; output pins use output-relative portable paths.

card.json: schema virtualst.fusion.native_card.v001, card_id, seed, cases (case_id,
patient_id,role fit/held, source_key, image/counts/selection pins,width,height,
window_side), arm_ids=[direct_mean,reference_mean,fused_joint], fit_case_ids,
held_case_ids, support_policy={fit:16,held:32}, panel={size:128,rule}, source_pins,
source_digest, model constructor config, controls (arm->two explicit dictionaries),
fit={max_steps,seconds,lr}, limits (wall_seconds,RSS_bytes,GPU_bytes,...),
output_relative. Every source/card/release is frozen before actual fitting.

owner_release.json identifies exact card_id/source_digest, authorityD234 and ONE
finite invocation. lease.json has card_id, pid, started_utc, reservation. Source
revalidation at admission is root responsibility; checker verifies saved identities,
not current original source or input files. Never recursively re-pin old ancestry.

support_plan.json contains the eight case plans, chosen original support IDs,
coordinates, selected indices and input selection pins, saved before image/count
intake. Frozen H-only features are features/<case>.npz (h,row,col,weight,n_supports,
support_ids,metadata_json), no RNA. finalresult.features[case] includes its output
file pin and feature_identity (that exact NPZ SHA). Checker need not load large h;
it may hash saved file and compare model-prediction ancestry.

models/<arm>/ contains NEW core H-only persistence files. finalresult.models[arm]
is {files:[output-relative pins],identity:digest(sorted files),directory:<relative>}.
Model identity excludes optional training optimizer/q artifacts, which are separate.
All three selected model manifests must match prediction metadata.

predictions/<arm>__<case>.npz contains EXACT arrays mean(float64[N,G]),
support_ids(unicode[N]),gene_ids(unicode[G]),metadata_json(unicode scalar).
Metadata has schema virtualst.fusion.prediction.v001,card_id,arm_id,case_id,
model_identity,panel_identity,feature_identity,units=expected_observed_native_count,
backbone_adapted=False. Means finite/nonnegative; exact final-panel/source order.
There are exactly12 prediction files for3arms x4held cases.

prediction_seal.json schema virtualst.fusion.prediction_seal.v001,card_id,
predictions map '<arm>/<case>'->{path,bytes,sha256}, identity=digest(other fields).
The IO HeldGate currently stores ABSOLUTE saved prediction paths in this seal;
checker resolves only under the same output directory and rejects escapes. A
relocated local mirror needs an explicit original_output_root mapping; it never
reads those original paths. Reservation held_read_<case>.json identifies case/card/
seal and RESERVED_ONCE_BEFORE_ORIGINAL_READ. Four held cases consumed once each.

truth/<case>.npz contains EXACT counts(float64[N,G]),observed(bool[N,G]),
support_ids,gene_ids,metadata_json scalar. Metadata schema virtualst.fusion.truth.v001,
card_id,case_id,source_key,input_counts_sha256,seal_identity. Observed counts finite
nonnegative integer, including0; missing counts exactlyNaN/False. Four truth files.

panel.json is final {schema:virtualst.fusion.fit_panel.v001,training_case_ids,
patient_ids,gene_ids,rule,size,identity=digest(other fields)}. Each inner fold has
its own panel receipt fitted only on train IDs, excluding its held fitting patient.
selection.json maps arm to {selected_index,candidate_risks,folds,final_fit_report}.
Each fold record has control_index,held_case_id,train_case_ids,panel,raw_mse,
fit_report_path. There are24 fold records and3 final-fit records if complete.
One case per conservatively declared patient in this micro; no spot-level inference.

fit_runs/<id>.json preserves FULL core report per inner/final fit. Core exact report
field names will be consumed by root after final source; checker may verify count
of actual reports, fit controls and boundary IDs without inventing unknown counters.
No extra fit is constructed by checker. fitting_summary.json records actual started/
returned neural_fit calls, selected_states, and any source-reported bank/posterior/
optimizer counts with exact name provenance. Planned27 is not silently assumed
actual27. Cap/missing counters remain explicit and cannot yield a complete PASS.

events.jsonl has event,seq (strict increasing integer),elapsed_s (nondecreasing),
plus relevant fields. IO adds PINNED_INPUT_READ(case_id,kind,bytes,sha256),
COUNT_GZIP_TRAVERSAL(case_id,role), IMAGE_DECODE, FROZEN_TOKEN_FORWARD. Root adds
FIT_STARTED/FIT_RETURNED(fit_id), PREDICTION_SAVED(arm_id,case_id,pin),
PREDICTION_SEALED(seal_identity), HELD_TRUTH_SAVED(case_id,pin), RESULT_SAVED.
Exactly four FIT and four held original count-file reads/traversals. Every held
count read/traversal occurs after all12 predictions and the prediction seal.

scores/<arm>__<case>.json={card_id,arm_id,case_id,mse,sse,n_observed}; recompute from
saved arrays. aggregate.json={card_id,per_case:[{case_id,mse:{arm:value}}],primary,
comparisons,scope}. Primary: reference_arm direct_mean,candidate_arm fused_joint,
case_relative_reduction_percent map,mean_case_relative_reduction_percent,median,
wins,minimum_percent20,target_percent30,status(TARGET_MET ifmean>=30;
ABOVE_MINIMUM ifmean>20; BELOW_MINIMUM otherwise). Undefined zero reference MSE
is UNKNOWN, never infinity. comparisons keys reference_vs_direct and
fused_vs_reference have analogous descriptive relative reductions and mean/wins.

finalresult.json has schema virtualst.fusion.native_result.v001,status COMPLETE,
card_id,source_digest,mode(actual or constructed),panel_identity,models,features,
aggregate,fitting_summary,scope. Compare it to saved aggregate/summary and exact
output pins; scientific scope remains adaptive sampled-support one-cohort.
Actual mode requires supervisor_result.json status PASS,exit_code0,resource cap
flags false and samecard. Constructed mode explicitly supplies no scientific proof.
Missing/failure/cap pipelines do not pass as completed efficacy evidence.

Checker API: verify(output,*,mode='actual',original_output_root=None)->dict,
CLI --output PATH --mode actual|constructed [--original-output-root PATH]. It reads
saved output only, adds0 original-RNA/image/model/fit accesses, returns diagnostics
or raises ValueError for inconsistency. Tests use one handcrafted COMPLETE invented
3model/12prediction/4truth fixture, then specific corruption/barrier regressions.
Do not require an arbitrary number of helper-only tests or rerun old suites.
