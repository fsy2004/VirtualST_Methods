# D274 / Complete native molecular-image paradigm composition

Sole repo and sole PLAN12.0. Direct user authorizes continuous completion by
modules. Preserve accepted envelope/JCO/controls source, tests, receipts and
scientific negatives. Routine helpers gpt-6.1-sol/ultra. This is a NEW composed
algorithm/source scope, not a final mainline or real-data/server release.

## Source inventory and ownership

NEW native_paradigm_v001 is exactly TEN source files: __init__,contracts,data,
image_views,calibration,fit,deployment,evaluation,resources,runner.py. ROOT owns
__init__/contracts/fit/evaluation/resources/runner and shared integration fixture.
Training helper owns calibration.py/test_calibration.py/calibration_completion.json.
Persistence helper owns deployment.py/test_deployment.py/deployment_completion.json.
Data helper owns data.py,image_views.py/test_data.py,test_image_views.py/data_completion.json.
Receipts live in knowledge/research_hub_20261016/native_paradigm_v001/. Each helper
writes only its NEW files and disjoint work scratch. No helper imports, AST parse,
compile/tests/fits, actual data/weights/CUDA/server/credentials, Git/canonical/index
edits or new agents. Final source/receipts require explicit ALLSTOP; ROOT alone
executes focused NEW contracts after all writers stop. Source acceptance is separate.

Shared contracts.py already defines ARM_IDS in EXACT order:
jco_query,jco_readout,joint_regression,fixed_extra_read,full_F_direct;
REFERENCE_ARMS first3; SCENARIO_RECIPE canonical_wholepatient_patientblock_original_B_v001;
COMPOSITION_RECIPE native_molecular_image_complete_pipeline_v001.
ParadigmFitConfig(seconds,base_config,solver_config,basis_anchors=1,
finalization_fraction=.2,base_fraction=.6) is the PER-ARM finite recipe, not a study
total. ArmFitResult(model,report,checkpoint=None) is a genuine leaf result.
Canonical/identity/owned_array/array_identity/checked_sha/deadline_check and native
types/configs are reexported; checked_ids rejects strings and permits empty=True.
ROOT adds study/data result types only after coordinating their exact signatures.

After calibration helper's explicit ALLSTOP, ROOT reassigned NEW evaluation.py,
test_evaluation.py/evaluation_completion.json to that helper as a disjoint next
phase. Its calibration files remain stopped until a supported ROOT repair request.

## Genuine common calibration / training helper

Public NEW seam:
calibrate_native_arm(arm_id,dictionary,*,B_cases,C_cases,block_manifest,
                    basis_anchors,solver_config,deadline=inf)->ArmFitResult.
Accept only first3 arms. dictionary is exact trained compiled JCO base for
query/readout OR exact own ControlDictionary(kind=joint_regression). This seam
performs NO neural fit. ROOT fit.py trains B once and supplies original B/C.

scenario_declarations(B_cases,block_manifest) returns ordered scenario_ids and
plain declarations. Start canonical, then each sorted original B patient: whole
patient, then sorted geometric block deletions. EXACT IDs are canonical and
delete:+identity({kind:'patient'|'block',patient_id,block_id:null|block}).
All declarations use original support IDs and original theta ancestry, fixed
original B denominator, and no target-dependent selection. They are sensitivity
scenarios, not OOF fits or variance replicates.

compile_common_scenarios(arm_id,dictionary,B_cases,block_manifest,*,caches=None,
deadline=inf) returns a genuine accepted JointScenarioBank for query/readout or
ControlScenarioBank for regression. Reuse raw-beta controls bank only if exact
declaration/ID/order/ancestry matches. For JCO create actual canonical codes plus
whole-patient and block codes using accepted compile_contrast_moments on original
B with exclusions, solve_joint with ALL original B patients, actual codes_from_beta
and actual availability. Never install deletion codes or fake a compiled state.
Canonical replay before scenarios and final replay must equal the frozen bound
dictionary identity under canonical flags. Preserve failures and partial costs.

Fit full-z B-only basis through genuine family routines. Use the SAME declared
scenario semantics, numeric risk/solver/certificate configuration and patient-total
observed-entry denominator for all3. Seal ALL C H-only predictions BEFORE any
C align_case call in this module. Original F input validation elsewhere is not
misrepresented as absence of all C file access. C is fitting coefficient supervision.
Require finite_search_completed and strict complete saved-float certificate.
No usable C yields explicit complete structural direct only AFTER exact final
replay; interruption/replay/export mismatch never becomes complete zero.

Construct genuine NativeJointOperatorPredictor with its accepted exact six-key
provenance, or own NativeExplanationPredictor with exact P10. Store richer F/panel/
composition/source/scenario declaration identity in NEW report/outer artifact;
no extra-field injection into frozen schemas. Report complete_predictor, status,
calibration.strict, scenario_recipe/scenario_ids/declarations, B/C identities,
all actual compilation/basis/prediction/target/solver/replay costs. Full-F fixed
and direct are separate no-C arms and do not enter this seam.

## H-only deployment / persistence helper

Implement FullFDirectPredictor(base_model,*,provenance) around exact complete
NativeJointOperatorModel(mode=direct), canonical flags and genuine original
empty compiled codes[0,G,R]/available[0,G]. OWN mode FULL_F_DIRECT. Never use old
DIRECT_LOW_PATIENT_MODE or fabricate a basis/coefficient/operator.
Direct provenance EXACT10: mode,F_patient_ids,F_case_ids,panel_B_patient_ids,
panel_B_case_ids,panel_gene_ids,panel_identity,study_identity,arm_id,
fit_ancestry_identity. The last binds the separately stored ID/hash-only actual
original/restricted F input and NEW training/composition ancestry record.

Implement the own direct architecture/spec/plain state/preflight/selected-only
image+head restore in deployment_design_v001. Preserve true empty compiled
metadata and identity, no raw inputs/optimizer/Gram/beta/basis/coefficients.
All own schema/array/hash/axis/source/ancestry checks precede caller factory.
After factory compare frozen architecture/fingerprint, restore selected image
and heads only, preserve canonical flags and install the genuine checked empty
CompiledJointState. Initial base loading is caller-owned, never automatic download.

Uniform interface:
predictor_handle(arm_id,family,predictor,*,panel_gene_ids,provenance)->FittedArmHandle.
LOCK family is the exact arm_id (one of the same5 closed strings); validate the
underlying class/config/kind. Fields arm_id,family,gene_ids,operator_ids,provenance,
costs; methods predict_mean(H,*,gene_ids=None), prediction_identity(), architecture().
Full-G leaf arithmetic then reorder/subset by gene ID to caller common panel;
owned CPU64 finite nonnegative output. No gene-subset compute/speed claim.

Outer handle provenance ROOT supplies an ID/hash-only dict with exact keys:
study_identity,panel_identity,panel_B_patient_ids,panel_B_case_ids,F_patient_ids,
F_case_ids,composition_identity,training_recipe_identity,fit_ancestry.
fit_ancestry is a bounded plain ID/hash-only record, its identity is checked by
the direct leaf where required. Do not require the old leaf to accept these keys.

save_h_only_bundle(handles,directory,*,study_identity,input_recipe,deadline=inf,
ancestry=None)->manifest; preflight_h_only_bundle(directory)->PreparedBundle;
load_h_only_bundle(directory,*,backbone_factory,device='cpu')->ordered handles.
Streaming production seam: HOnlyBundleWriter(directory,*,study_identity,input_recipe,
deadline=inf,ancestry=None).add(handle)->plain arm entry; finish()->manifest-last;
fail(error,phase='bundle_export')->unloadable marker. Writer keeps metadata ONLY.
load_h_only_arm(directory_or_prepared,arm_id,*,backbone_factory,device='cpu')
preflights ALL leaves, then constructs ONLY the requested arm. ROOT fit/export/drop
loop releases completed model/optimizer/checkpoint before the next arm; saved
prediction reload is serial. All-resident load/save convenience is explicit,
not the runner's production memory policy or a measured memory/speed claim.
Exclusive manifest.json + arms/<arm_id>/metadata.json,state.npz. Exact all5 inventory
for a complete bundle. Manifest LAST; partial/expired failure receipt unloadable.
Preflight ALL leaves and outer relationships before FIRST factory, then delegate
genuine frozen JCO/control leaf loaders or NEW direct loader. Bind NEW source,
composition/common-calibration recipe, common panel/order, study/input recipe,
F/B ancestry and leaf byte pins. Never duplicate model parameters in outer JSON.

## Native RGB/data modules / data helper

Use concrete real array sampling, not only a wrapper of precomputed views.
Initial exact recipe: native_support_centered_patch14_clipped_average_bilinear_v001.
RGB encoding ONLY uint8 HxWx3; no implicit float range, rotation, stain normalization
or count-derived feature. Caller supplies explicit H-only orientation/coordinate
transform metadata; no decoder or file/network/weight loader here.
side_pixels L is positive integer, grid14/output224/context_scale2 fixed. For each
original support center inside image, nominal local square center+/-L/2 and
context center+/-L. Use old native renderer CPU32 bilinear grid_sample pixel-center,
white-at-each-tap sample(rgb/255-1,zeros)+1 and (sample-.5)/.5; no clip-then-resize.
Reuse/copy exact numerical recipe with credit and ROI/work guard, not global input.

14x14 weights = cell intersection with CLIPPED BAG / CLIPPED BAG AREA; check sum1
without post-normalization, exact geometric zeros. Token positions are row-major
local patch centers x/y =2*(index+.5)/14-1. Geometry names EXACT
('log_native_mass','valid_fraction'), values log(actual sum weights), clippedArea/L².
These are image conventions, not physical capture or RNA library mass. Recipe ID
binds algorithm/L/backend/version/normalization/axes; image dimensions/pixels/IDs/
centers separately bound per case. KNOWN_CAPTURE_KERNEL and legacy-global layouts
are explicitly unsupported under this recipe. This LOCK supersedes design packets'
alternative nominal-token-area/global-position/float proposals; no prior runs changed.

image_views.py public:
NativeViewRecipe(side_pixels:int) with identity,metadata()/to_jsonable();
make_h_only_views(rgb,*,case_id,patient_id,support_ids,centers_xy,recipe,
                 source_identity,coordinate_transform_id,max_work_bytes,
                 deadline=inf)->NativeViewResult(image,receipt).
Receipt holds plain actual H-only image/centers/recipe/array identities and measured
render/hash/storage costs; no raw pixels duplicated into metadata. Module data.py
owns CaseIdentity, NativeStudyPlan and fitting/held admission; exact small field
schema/signatures must be coordinated with ROOT BEFORE implementing their call sites.
Preserve known aliases in one split component; UNKNOWN IDs stay null plus status,
never shared string UNKNOWN. Require F>=3 groups, B>=2, C nonempty for complete5arm
mode; B/C and F/held disjoint conservative groups. Same8HER2ST remains adaptive,
global donor unknown, clinical F-H conflict has no letter join.
Fit common panel only by accepted original-B preprocessing rule; C/F/held do not
replace its genes. F controls may refit own scales/rank same gene SET; wrapper
restores common panel ORDER. No claim all5 gene-keyed initial tensors are identical.

## ROOT fitting/evaluation/resources/runner

Fit all5 independent arms, with genuine B base fits + NEW shared calibration for
first3, fullF fixed-extra accepted fit, and fullF direct base+own leaf. Require all
arms complete, correct common panel and requested exports; partial results remain
partial and retain actual work. Per-arm and study total clocks start before
preprocessing/restriction; cooperative limits are not preemptive guarantees.
Record function entries/returns/errors separately from returned fit objects and
attempted/returned/committed/rejected updates; never sum alias counters or leaf
hardcoded scientific_fits=0 as actual scientific work. Unobserved work is UNKNOWN.

Prediction side takes held H-only inputs. ALL5 arm x held-case outputs must be
persisted and sealed before once-only original held truth callbacks. Saved truth
and predictions have exact common panel/support axes and float64/bool domains.
Independently re-evaluate saved arrays without models/fits/original-reader access.
Patient/source hierarchical descriptive risk and both contrast formulas are
explicit caller protocol fields; old case-relative defaults/thresholds are not
silently imported. No spot/seed pseudo-replication or independent confirmation claim.

One grouped invented CPU public-path literal after complete interfaces/ALLSTOP
must cover RGB->H, all5 real fits, common scenarios, fullF direct empty state,
common output order, complete bundle/same+fresh-H load, all predictions before
throwing held-truth accessor, saved-only recheck and truthful work. Additional
checks only for unresolved geometry/ancestry/calibration/state/failure contracts.
No old suites, actual encoder/data/weights/CUDA/server or scientific invocation.
