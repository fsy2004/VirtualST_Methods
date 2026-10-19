# NEW native joint-operator implementation / V017

2026-10-19. This is ordinary implementation of the complete PMRI-JCO candidate,
not a final mainline decision or scientific study release. Normative mathematics:
knowledge/research_hub_20261016/native_envelope_v001/paradigm_native_inference_construction_v002.md
and its JSON, accepted by a separate ROOT mathematical intake before dispatch.
Preserve every existing source/test/result, including the completed envelope.
Only NEW source/fixtures below may be written. No real data, actual base weights,
server, credentials, scientific fit, old suite or automatic per-version study.

## Fixed inventory and ownership

NEW package src/virtualst/native_joint_operator_v001 has TEN files: __init__,
contracts, moments, operator, model, training, dictionary, basis, calibration,
persistence.py. NEW tests use tests/native_joint_operator_v001/ and unique fixture
joint_fixture.py. ROOT owns __init__/contracts/training, fixture/test_fit and all
integration/canonical/Git. Three disjoint routine helpers own:

1. moments.py/operator.py/test_operator.py and operator_completion.json;
2. model.py/dictionary.py/basis.py/test_joint_model.py and model_completion.json;
3. calibration.py/persistence.py/test_joint_persistence.py and persistence_completion.json.

Receipts: knowledge/research_hub_20261016/native_joint_operator_v001/. Scratch:
work/research_hub_20261016/native_joint_operator_v001/. Routine routing is
gpt-6.1-sol/ultra; no fallback/hidden identity assertion. Helpers only draft NEW
source/tests and owned receipts; no imports/compilation/tests/fits/server/Git or
canonical edits. ROOT executes a focused set after settled interfaces/ALLSTOP.
Coordinate interface questions with ROOT; never edit another owner's file.

## Common contracts and immutable bases

Reuse immutable native_query_v001 NativeHOnlyBatch/NativeTrainingCase/encoder,
preprocessing and existing read/context primitives. Reuse appropriate optimizer
transaction and pure envelope numerical mixture/risk/certificate routines through
explicit typed adapters. No monkeypatch, global validator changes, old-schema
field injection or fake reference-patient ID for the joint operator.
Specifically fit_preprocessing/align_case come from native_relation_v002, whose
complete original five-input B ancestry and singleton bookkeeping are preserved;
do not substitute native_query's learned gene-group preprocessing.

contracts.py supplies JointOperatorConfig(width,heads,probe_width,code_width,seed,
mode,operator_ridge,operator_pooling), D=3*probe_width; modes query/readout/direct.
All widths/seed bounded; positive finite ridge/pooling, fixed recipe and precision.
Defaults width32/heads4/probe8/code16/seed0/query/ridge.1/pooling1 are construction
defaults, not tuned scientific settings. ROOT supplies canonical JSON/hash,
checked-ID/deadline/owned-array helpers by reexport of pure frozen utilities.
CompiledJointState has operator_ids (empty direct; otherwise
('joint_native_contrast',)), separate training_patient_ids, gene_ids,
codes CPU64[O,G,R], model_identity and bounded deployment-only metadata.
All accessors own copies; mutation/axes/state/version mismatches reject.

Use canonical imports. No true query RNA, RNA-derived depth/state, C labels or
latent teachers enter image encodings, code reads, basis or prediction. B owns
all learned preprocessing/panel/count scale/model/operator/basis; C owns only
final coefficients. Patient grouping and observed masks remain explicit.

## Model and full moment/operator interfaces

NativeJointOperatorModel(encoder,preprocessing,*,config) exposes architecture,
prediction_identity, image_parameters/new_parameters/relation_parameters,
set_image_adaptation/set_relation_learning, encode/probe/probe_from_encoded,
codes_from_beta(beta[G,D]), means_from_codes(encoded,codes[O,G,R]),
install_codes/compiled_state/_versions/_check_compiled and predict_mean.
encode returns owned ephemeral H-only state with z[N,D], h0/hD/ellD and image
tokens/weights/positions/geometry/context/summary. Probe z=[l,l*l,l*k] uses bounded
tanh local/context coordinates. All modes include the same 3r-probe direct
adapter. Query conditions one image read; readout conditions only the output
adapter. Paired Phi and reads preserve exact null VALUE with live derivatives;
nonzero private fan-in w_R and common named starting streams are required.
Do not call inherited module-global architecture/state validators on NEW fields.
Pure prediction_state_spec and prediction_identity_from_state validate the exact
NEW heads/selected image inventory without constructing a backbone.

compile_contrast_moments(model,cases,preprocessing,caches=None,*,deadline=inf)
returns ContrastMoments with CPU64 operator_gram[P,G,D,D], cross[P,G,D],
mean_z[P,G,D], mean_y[P,G], n[P,G], available n>=2, ordered patient/gene IDs,
model identity, exact fitting ancestry and cost/centering metadata. Stable
first-observed-anchor centering; combine all cases of each patient. Gather
observed targets before arithmetic. Unavailable gives exact zero G/c; constant
counts retain valid G and zero c. Preserve the derivative at actual zero c.
Full Gram, not diagonal variance; do not claim streaming memory not implemented.

solve_joint(moments,reference_ids,*,config,deadline=inf) -> JointSolveState:
nonempty fixed ordered S; omega=1/|S| including unavailable patients; K_p=G_p+tau I,
J_p=tau solve(K_p,G_p),h_p=tau solve(K_p,c_p),
A=lambda I+sum omega J_p,b=sum omega h_p,beta=solve(A,b),
v_p=solve(K_p,c_p+tau beta). Output beta[G,D], local_v[P_S,G,D], factors,
selected patient IDs, immutable input binding and complete numerical/work report.
Use symmetric CPU64 Cholesky solves, no explicit inverse or outcome-chosen jitter.
Document fixed roundoff symmetrization and accept only finite SPD/residual checks;
normal/Schur residual tolerance1024*eps*(1+D*(|S|+1))*
(1+matrix_inf_norm*solution_inf_norm+rhs_inf_norm) is NUMERICAL acceptance,
not a rigorous optimizer/eigenvalue or population certificate. Failures reject,
never become an unlabelled zero branch. Charge factors/backsolves/assembly.
The reusable local-K cache is first checked using the fixed full B matrix count;
each selected local normal equation, Schur and complete block residual is checked
using the actual |S| above. This is the explicit cache/episode numerical recipe.
Failed primitives retain distinct attempted/returned work, including partial
error.costs, in the outer trainer receipt rather than disappearing on rejection.

joint_adjoint(state,beta_adjoint[G,D],*,deadline=inf) returns owned full-input
G/c adjoints (zero for patients outside S): a=solve(A,t),u_p=tau solve(K_p,a),
dc_p=omega u_p,dG_p=-omega sym(u_p v_p^T). No stale factors or parameter update.
reference_vjp(model,cases,preprocessing,moments,gram_adjoint,cross_adjoint,
caches=None,*,deadline=inf) replays same-state probes and backpropagates
sum_g [2*dG_pg*(z-a_pg)+dc_pg*(Y-b_pg)]/n_pg on observed sets.
Autograd through z's square/product/tanh gives both local/context gradients.
Moment/target hashes and model versions are checked across passes; costs explicit.

## ROOT trainer and fitting-only scenarios

fit_joint_dictionary(cases,*,backbone_factory,base_reference,joint_config,
panel_size,config,device='cpu') -> model/report/checkpoint. Reuse immutable
BaseFitConfig (warmup/joint/terminal), patient-equal all-observed native MSE/c_B^2,
direct_weight_t, one regularizer/clip/atomic parameter+optimizer transaction.
Each q uses solve on B without its entire patient; code/Phi/query adjoints and
ALL reference adjoints accumulate before one update. Warmup trains direct only;
no detached operator learning. Shared theta/preprocessing trained by q means
episodes are not OOF. Final canonical solve uses all B BEFORE C. Keep canonical
loader-reconstructible execution flags; mathematical freezing does not toggle
requires_grad after compilation. DEADLINE/incomplete finalizer is never complete.
In direct mode bypass moments/solve/Phi/reference VJP completely. Warmup uses
R(d)/c_B^2; joint/terminal use (1+direct_weight_t)*R(d)/c_B^2, as the candidate's
two terms coincide. Direct compilation has an empty operator axis and supports
one fitting patient. Freeze the NEW context-probe parameters together with the
local probe during warmup while A_D continues to learn. No phantom direct solve
or reference work is counted.

compile_joint_scenarios(model,B_cases,block_manifest,*,caches=None,deadline=inf)
returns JointScenarioBank codes[S,1,G,R], operator_ids, gene_ids, scenario_ids,
canonical/model identities, separate B ancestry and owned metadata. First equals
installed canonical codes. Predeclared (patient,block) deletion recomputes that
patient's moments with actual remaining observed sets then ALL joint codes; B
patient denominator stays fixed. Theta retains original B training ancestry.
Canonical code replay uses exact same ordered B cases, flags and arithmetic.
No code averaging or empty-gene patient renormalization.

fit_h_basis(model,B_images,*,anchors,caches=None,deadline=inf) returns owned
BasisState on frozen full z, D=3r, existing deterministic standardized/farthest
anchor recipe and K1 constant specialization. No C inputs. basis_values pure.
decompose_joint_batch(model,H_batch,bank,basis,*,prefix_cache=None,deadline=inf)
returns direct[N,G],branches[S,1,N,G],pi[N,K],costs. One image encoding, actual
dense projection/conditional/null/probe/bridge costs; no unimplemented KV reuse.

## Complete calibration, deployment and persistence

fit_joint_envelope(cases,*,B_patient_ids,block_manifest,backbone_factory,
base_reference,joint_config,panel_size,config,device='cpu',export_directory=None)
trains B once, freezes canonical/basis/scenarios, seals ALL C H-only predictions,
then aligns C targets and fits nonnegative coefficients[K,1,G] each<=1 using
the immutable envelope solver/certificate. Numeric adapter explicitly declares
operator axis; operator IDs are never labelled B patients in public state.
Reuse canonical objective, every nonempty patient/gene/scenario constraint,
actual n_obs, exact saved-float rescore, zero/null behavior and failure limits.
No C refit or endpoint/panel change. Lowpatient<3 uses explicit fullF direct;
unusableC gives explicit Bdirect only after complete finalization. FullF
independent same-probe direct helper preserves common B panel; unsupported
common panel is explicit. Same-statistics output-only is independently trained.

NativeJointOperatorPredictor owns exact NEW model/code/basis/coefficients and
plain ID/hash provenance; predict_mean(H_batch,*,gene_ids=None) returns CPU64 native
means. Skip exact-zero active reads, preserve complete-mean convex mixture and
identity checks. No raw counts/images, G/c/beta/v, C/scenarios, optimizer or teacher
in prediction artifacts; B patient IDs and code hashes are legitimate ancestry.

save_h_only/load_h_only use a fresh exclusive plain directory, NEW schema and
bounded JSON+NPZ_STORED exact arrays. Validate inventory/source closure/exact head
and image array dtype/shape/hash/code/basis/coefficient axes before caller factory.
Restore only selected image and checked new heads; frozen encoder state untouched.
Bind actual imported source closure, no invented total. Whole fitting+compile+
strict rescore+export deadline applies; partial output remains un-loadable with a
failure receipt. New H fresh-process reload must reproduce the fitted predictor.

After ROOT integration, run only unresolved NEW fullGram/Schur/adjoint/currentstate
gradient/ancestry/null/complete-fit/reload contracts on invented CPU inputs.
All helpers first return explicit ALLSTOP receipts. A successful computational
slice is not method efficacy and does not trigger a real card/server job.
