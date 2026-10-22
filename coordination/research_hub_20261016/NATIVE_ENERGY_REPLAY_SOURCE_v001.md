# Native energy replay A1: complete source contract

D315,2026-10-21. Sole owner V025 01a15ed2-39fb-7cd1-a890-cdd92261b90b.
Math: native_energy_adjoint_v001 MD/JSON and native_energy_adjoint_root_intake_v001.json
in knowledge/research_hub_20261016/native_response_optimization_v001.
All accepted748authority entries and20actual source/runtime pins remain frozen.

## Operation, source and ownership

NEW src/virtualst/native_response_energy_replay_v001 contains exactly FIVE files:
__init__.py,contracts.py,backward.py,learning.py,persistence.py.
ROOT owns contracts/learning/__init__, shared fixture/learning tests, tools and
all canonical/index/Git. The NEW backward helper owns ONLY backward.py,
test_energy_backward.py and energy_backward_implementation_v001.json. The NEW persistence helper owns ONLY
persistence.py, test_energy_persistence.py and energy_persistence_implementation_v001.json.
No imports/AST/compile/tests/numerics/fits until all source authors ALLSTOP.
No old package copying/monkeypatching. Reuse actual frozen scalar/native/field/
tensor helpers explicitly, including actual tensor builder and validator.

EnergyReplayConfig(max_extra_bytes:int,max_cases:int=1024): both strictly positive
exact ints. It owns no eta/tolerance/alternative/fallback. A1 fixes source scalar
division/addition/sqrt tape; energy capture sorted B, native original prep order,
replay reverse sorted. Scalar replay is exact CPU64 energy equality.
Original tensor/field/FitConfig remain unchanged. Original all-B nu>=1e-8 and
whole-patient original support denominators P*Npatient*K remain unchanged.

preflight_energy_resources(model,prepared,*,tensor_config,energy_config,config,
limits,ledger,deadline) calls actual frozen tensor preflight and admits explicit
extra scalar/proof/identity scratch before original guards/snapshots/optimizer.
Keep its SUM_N/E native graph bound and repeated builder admission. Extra plus
frozen total must fit tensor_config.max_resident_bytes and max_extra_bytes.
No larger admitted B/RSS/whole-study speed claim.

## Backward and proof

backward.capture_scale_tape and native_backward_replay use exact original field
whole-B validation and field_raw_blocks/reference_energy. Capture only detached
scalar energies; create scalar leaves and original term=e/(P*Npatient*K),
first-term then ordered additions and sqrt. Use a SEPARATE ONE native nu leaf
for original _residual_case native finite-PCG/image reversal. Reverse scalar tape
with actual nu.grad, replay one complete old-state case energy with actual seed,
release its graph before next case. No zero-kappa/zero-energy case skipping.
Original S/U/context/decoder/W/Euclidean/image/precision paths all retained.
No singleton model.scale, ideal inverse derivative or analytic B substitution.

native_backward_replay(model,prepared,bank,session,*,tensor_config,energy_config,
config,limits,ledger,deadline,replay_hook=None) returns loss,reports,energy_proof.
replay_hook(stage,cid,model) is optional explicit failure injection before replay
identity check; normal execution passes None.
validate_replay_proof(proof,*,tensor_config,energy_config,config,field_spec,
ledger=None,deadline=inf) is pure and closed.
Proof schema virtualst.energy_replay.proof.v001. Exact root keys:
schema,complete,recipe,resource_policy,energy_config,tensor_config,field_spec,
config,old_state,native_order,energy_order,replay_order,nu,kappa,cases,
gradient_records,resources,work,qualifications.
old_state EXACT keys: preparation,B_case_ids,patient_N,prepared,parameters,buffers,
flags,modes,source_pins. Prepared rows use actual frozen tensor old_state row schema
(case_id,patient_id,supports,edges,identity,graph,inventory).
parameters/buffers map actual named state to dtype/shape/sha256 records;
flags/modes maps actual named parameter/module to bool. Gradients excluded there.
cases list in ENERGY order, each row EXACT keys:
case_id,patient_id,supports,denominator,energy,replayed_energy,scalar_upstream.
gradient_records maps every actual named parameter to record or None, after full
native+scale reversal, before proposals. U entry must equal nested tensor
proof.old_state.native_covector. Whole actual source closure in old_state.source_pins.
Complete proof binds all native/capture/replay attempts/returns and fixed A1
qualifications; no response tensors/graphs in public proof or collector.
The backward helper documents resources/work exact closed schemas in its implementation
and reports them to ROOT/persistence; fixed root/old_state/case keys above remain unchanged.

## Complete learning and actual own report

joint_energy_replay(...,*,tensor_config,energy_config,failure_hook=None,
replay_hook=None,updates=None,tensor_proofs=None,energy_proofs=None) owns orchestration.
All native derivatives plus frozen tensor U proposal and W/S projections cached
inside backward before Adam. proposal only copies; original _transaction,
_risk/source/prepared/bank/leases/RNG/flags rollback remain. Own stage
native_energy_replay_joint. Append BOTH proof rows only after committed return.

fit_native_energy_replay(session,bank,B_case_ids,C_case_ids,*,engine,config,
field_spec,field_config,tensor_config,energy_config,limits,ledger,deadline,
directory,panel_set=None,failure_hook=None,replay_hook=None) returns
persistence.seal_fit_result(...,tensor_config=tensor_config,energy_config=energy_config).
Own report schema virtualst.energy_replay.full_fit.v001,
mode native_energy_replay_tensor_field_inverse.
Report exact original full field fit keys plus:
tensor_config,energy_config,tensor_proofs,energy_proofs,replay_source_pins.
Each proof row {stage:'native_energy_replay_joint',index:int,proof:dict}.
tensor_proofs contain ACTUAL frozen tensor builder proof, never a relabeled trainer.
elapsed_scope EXACT:
Before final report persistence; ENERGY_REPLAY_FIT_RETURN includes sealing and persistence
optimizer_meaning EXACT: Finite complete-patient schedule, not optimum
Other original fields/stages warm/operator_initializer/field_coordinates/energy/
calibration/units/Bfinal/preparation/time remain real values under their original APIs.

## Persistence and strict provenance

Own EnergyReplayFitResult and CheckedEnergyReplayDeployment. Public:
current_source_pins(*,ledger=None,deadline=inf);
seal_fit_result(model,prep,alpha,nu,report,*,tensor_config,energy_config,ledger=None,deadline=inf);
save_h_only(result,directory,*,limits,ledger,deadline,source_pins=None);
preflight_h_only(directory,*,limits,source_pins=None,ledger=None,deadline=inf);
load_h_only(checked,*,factory,device,limits,ledger,deadline)->predictor,engine,provenance.
Authenticate actual frozen tensor closure34 + own five source files (expected39,
must verify actual traversal), all NEW imports resolved in that union.

Validate own actual full report before projection. Require every configured stage/
atlas/teacher refresh and paired energy+tensor proof per committed joint step.
Validate energy proof by ROOT validator. Crossbind energy old prep/B/patient_N/
prepared rows/old U-S-context to actual prep/field initialization and ACTUAL tensor
proof old_state; gradient_records.U == tensorproof native_covector.
Full sources equal report replay_source_pins and all energy old_state.source_pins.
Use original field initialization/calibration/energy/compact pure primitives ONLY;
do not synthesize an old tensor/fullmetric full-fit report to bypass own validation.

After own report admission project ONLY unchanged compact field forward counts,
construct original FieldPredictor. Own outer schema:
virtualst.native_response_energy_replay.h_only.v001.directory
binds complete own config/report/paired proofs/source closure and exact original
field forward capsule identity/hash/bytes/explicit compatibility projection.
NEW entry always requires outer. Bare inner old field API remains loadable without
new-trainer authentication and must be disclosed.
Require no-follow regular files/no symlinks/junctions/reparse, bounded inventory,
aggregate outer+inner metadata+numeric quotas and exact limits/device before factory.
Recheck both layers/sources/leases after factory before restore and after restore;
close engine on failure; exclusive partial output/atomic final metadata.

## Necessary invented evidence and boundaries

Shared _energy_fixtures exposes energy_fixture/new_ledger/LEDGERS and
DESCENDANT_LEDGER_SNAPSHOTS. Each fixture dict has directory/session/stores/config/
limits/ledger/deadline/engine/bank/B/C/field_spec/field_config/tensor_config/
energy_config and optional model/prep/prepared. factory exported.
Short exclusive root work/research_hub_20261016/energy_replay_v001/h25_c01.
Necessary complete gradients/unit/zero-case/radial/order/graph-lifetime/replay
mutation/resource/oldstate/rollback and actual publicfit/strict own outer/same+
freshprocess newH/subsets. No old suite rerun; inherited evidence reused explicitly.
No real data/weights/server/scientific card/oldactual retry, no efficacy/mainline.
