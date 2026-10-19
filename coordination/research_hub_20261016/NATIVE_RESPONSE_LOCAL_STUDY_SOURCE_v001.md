# D279 / Local-only numerical extension and own-method study evidence

2026-10-19 direct user says server is being switched off; continue locally.
No rented-server probes/connections, credential reads, installs, real data/weights,
CUDA, actual card or scientific job. Same sole repo/PLAN12.5. Preserve accepted
responsev001 TEN sources/57contracts and all459older authority entries raw bytes.
No final scientific mainline or clinical/efficacy claim. Routine6.1-sol/ultra.

## Exact ownership and module versions

NEW native_response_v002 copies current accepted TEN sources with only own family
schema tags changed to v002 initially. Existing image schemas and named seed
streams unchanged. ROOT owns namespace/source/training integration and tests;
numerics helper owns ONLY v002/solver.py and test_solver_v002.py/new receipt.
No runtime monkeypatch of frozen v001 functions or state-codec aliases.

NEW native_response_study_v001 has exactly FIVE sources: __init__,contracts,
resources,evaluation,runner.py. ROOT contracts/resources/integration fixture and
final grouped execution. Evaluation helper evaluation.py/test_evaluation.py/receipt;
runner helper runner.py/test_runner.py/receipt. Shared study_fixture.py ROOT owns.
Helpers source-only: no imports/AST/compile/tests/fits, no old edits, source outside
scope, Git/canonical/index/server/credentials/newagents. ALLSTOP receipts required;
ROOT alone executes NEW contracts after all source writers stop.

## Scalable zero-RHS response solve

Numerics preserves ordinary nonzero finite PCG and A=0 connected b/lambda.
Replace general A!=0,b=0 dense-limit branch by a matrixfree custom first-order
autograd operation at arbitrary NK. Primal z=0 is exact. On backward solve
K v=upstream_gradient with actual finite PCG/true residual, then compute
grad_theta [v_detached^T A^T Q r] at the saved inputs; since z=0 the dK*z term
vanishes. grad_lambda is zero at this branch; all A/r/Omega/N/gamma dependencies
remain. No detached-zero or arbitrary 128 dimension cap; no dense Q/K. Mutable
plain solver receipt records backward entries, attempted/returned iterations,
residual/error bound and failures. Incomplete adjoint raises a named error with
solver_report (ROOT training rolls back), never silent zero gradient. Deadline
still applies during backward. No higher-order derivative guarantee. Qualify
finite adjoint error rather than claiming exact inverse gradient.

ROOT v002 training keeps raw live plain solver-report refs until backward finishes,
so derivative work is retained rather than deepcopy-before-backward loss. No
learned tensor/cache in final reports. Pure inference needs no adjoint. Tests:
NK>128 general zero backprojection and zero r, independent dense gradient across
all tensor inputs, no dense factor/storage, exact A0, failed adjoint transaction,
unchanged ordinary forward/finite gradients, fresh-H state version separation.

## Study contracts and closed four arms

ARM_IDS exactly ('response_inverse','full_F_direct','B_direct','B_eco'). Native
responsev002 classes only. Independent fits: inverse B+C scalar; fullFdirect all
F=B+C under ORIGINAL B gene SET; Bdirect/eco B only. Named mode mapping inverse,
direct,direct,eco. FullF order/scales may differ; all predictions ID-reordered to
the original B panel ORDER. No shared trained parameters, teachers or finalrefit.

StudyPlan(slides,*,roles,study_id,protocol): slides ordered NativeResponseSlide
sequence, roles exact case_id->'B'|'C'|'HELD'. B>=2 conservativegroups,C>=1,held>=1;
same-group/knownpatient/alias cannot cross roles, unknown reported patient/source
stay None. No source independence inferred from case/slide labels. Metadata stores
original slide.metadata + slide.identity (H hashes/IDs, not arrays). Exact input
recipe/coordinate conventions across study. Full roster/support order preserved.
Properties identity,study_id,case_ids,B_case_ids,C_case_ids,F_case_ids,held_case_ids,
protocol,input_recipe_id; case(case_id)->plain dict with case_id,model_patient_id,
reported_patient_id,source_id,role,support_ids,slide_identity,input_recipe_id,
coordinate_recipe,alias_ids. metadata()/from_metadata and validate_slide(slide).
No strong slide/RNA/factory refs retained by plan. Protocol exact6 fields as old
evaluator but new closed ARM IDs: assessment_kind(CONSTRUCTED/ADAPTIVE_DEVELOPMENT),
aggregation(CASE/PATIENT/SOURCE),primary_arm,comparator_arm,primary_contrast
(MEAN_CASE_RELATIVE only CASE,RELATIVE_OF_AGGREGATE),allow_unknown_independence.
No confirmation, defaultsuccess, epsilon denominator or pvalues.

StudyConfig(model_config:ResponseConfig,arm_fit_configs:dict,total_seconds,
export_reserve_seconds,prediction_reserve_seconds,panel_size): exact arm keys,
ResponseFitConfig each; total>=sum(per-arm seconds)+both reserves. No silently
squeezing later arms. Defaults not required. Actual clock starts BEFORE fitting
loader/Bpanel preparation; include all preprocessing/export/reload/prediction/
truth/rescore. If remaining cannot give the next arm its declared seconds plus
reserved downstream work, report incomplete BEFORE that fit. Do not silently
reduce the arm's neural opportunities. Config metadata()/identity plain.

## Prediction, once-held truth and saved-only evaluator

evaluation.PredictionWriter(plan,directory,*,panel_gene_ids,panel_identity,
model_refs,deadline=inf), add(arm_id,slide,means),finish(),fail(error,phase).
model_refs exact4prediction_identity hashes; means full declared support x common
B panel finite nonnegative owned CPU64 array/tensor. Exact4xheld roster/header/
source/slide/panel/model/hash/domain inventory. Manifest LAST and exclusive root;
partial/failed output unloadable. preflight_prediction_set(plan,directory) checks
ALL records before any original truth callback.

evaluate_saved_predictions(plan,predictions_directory,output_directory,*,truth_reader,
deadline=inf): callback exactly once per declared held case only AFTER complete
prediction seal. It returns immutable native_paradigm_v001.data.NativeTruth
(pure owned integer-domain Y/M/metadata); this is a lawful reusable truth container,
not old arm-ID/evaluation logic. Exact support SET; original truth extra/reordered
genes allowed if common B panel covered. Store ORIGINAL truth arrays/order plus
common-panel alignment hashes and self-contained copied predictions. Every frozen
held case needs usable panel observations; no silent drop. Empty case=>incomplete.
score_saved(directory) uses saved arrays/metadata ONLY, no models/factory/fit/
original truth reader. Independently realigns and recomputes report; reject forged
saved risk and boolean-byte coercion, IDs/domain/inventory/source/plan tampering.

Risk: percase SSE/nobs; perpatient SUM_SSE/SUM_NOBS across all its cases; aggregate
patient equal. Known sources connected by one same patient conservatively union;
source-component mean of its patient risks, then equal-source-component aggregate.
Null source stays null, source aggregate unavailable, never pool into UNKNOWN.
Both meanCaseRelative and relativeOfAggregate independently reported; zero
comparator undefined None/status. No patient pseudo-replication via spots/seeds.
Source/code identities and all arm/plan/panel refs in savedreport provenance.

## Finite serial runner / explicit actual work

runner.run_study(plan,*,fitting_loader,held_loader,truth_reader,backbone_factory,
base_reference,config,output_directory,device='cpu')->plain report; never return
live all-arm models. fitting_loader(plan)->dict case_id:ResponseTrainingCase for
exact F; held_loader(case_id)->NativeResponseSlide exact planned original H.
Start StudyLedger BEFORE loader; expose opaque loader work as UNKNOWN.
ROOT StudyLedger(directory,*,seconds,run_id) with deadline,check(),event(kind,phase,
**plainfields),record_fit(arm_id,report),finish(status,**plainfields), metadata().
Own sampled RSS if available is NOT continuous/process-tree peak. No alias sums.

Fit/export/drop one model each. Preserve original B panel from inverse fit before
other arms; independent F control gets common panel via panel_gene_ids. Artifact
bundle/arm_id/{metadata.json,state.npz}. Save reports plain only; models/cache/
optimizer released before next fit. Wrap factory with weakrefs to reject any
reused live backbone or parameter alias across independent fits, without keeping
all encoders alive. Counts attempted/returned factory, phase-fit/reload separately.
Any incomplete fit/export aborts study with partial reports, never final bundle.
Preflight ALL4 exported leaves before first RELOAD factory. Serial reload->predict
all declared heldcases->drop perarm. Holds no model when truth callback runs.
All4xheld means sealed then evaluation and independent score_saved. Resource,
fit/predict/eval/partial markers are explicit. Never relabel old closed arm IDs.

Root public invented workflow after ALLSTOP: real RGB/globalgeometry ->4genuine
independent fitted arms ->serial export/reload/predictions->seal->onceheld truth->
independent saved-only rescore, plus necessary unresolved derivative/state/failure
contracts. This is local computational evidence only, no scientific efficacy.
