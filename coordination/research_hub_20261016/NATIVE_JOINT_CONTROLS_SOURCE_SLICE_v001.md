# D271 / Defined simpler explanation controls, separate from frozen JCO

These two controls were defined before any real JCO outcome in the accepted
paradigm_native_inference_construction_v002 packet. Implement them in NEW
src/virtualst/native_joint_controls_v001/: __init__,contracts,controls,
calibration,persistence.py (exact FIVE files). No accepted JCO/envelope/base
source/test/receipt edits. No science/data/baseweights/server/credentials or
old-suite invocation; only necessary NEW computational checks after ALLSTOP.
Same sole PLAN/repo/hub; routine helpers gpt-6.1-sol/ultra.

## Two exact operations and information budgets

joint_regression: keep the same bounded/product image z and common direct d,
the complete patient-excluded fullGram/partial-pooling beta, but predict
f=relu(d+z@beta.T) in native count units. ReLU derivative at zero is zero;
do not use clamp_min's different boundary derivative. No division by c_B or
asinh/Phi in this native response readout. The loss is native patient-equal
MSE/c_B^2 plus the same scheduled direct auxiliary and one regularizer. Exact
implicit beta/reference gradients, one atomic update and truthful stopping
remain. Fit B only, freeze beta_B and model before C, then the same finite
one-branch C envelope and strict actual-float rescore. Deploy canonical beta
[G,D] as a fitted control parameter; the candidate's no-beta artifact rule
does not apply to this explicitly NEW control schema.

fixed_extra_read: independent full-F adapted image fit on caller's common
B-defined evaluation panel. Use an independent trainable dimensionless gene
code[G,R], privately initialized with ordinary nonzero fan-in, outside the
immutable base model. One conditioned/null image read uses this LIVE parameter
in every training case, never a detached initial copy. It has G*R extra active
parameters, explicitly disclosed; it is not tied to the h0 gene embedding and
no equal-active-capacity claim is made. No contrast moments/solves/reference VJP
at any stage. Panel/scale/initialization still legitimately use F labels.
Warmup direct only; joint/terminal train f plus scheduled direct auxiliary,
using raw native labels. Final K1/coefficient1 means complete fixed-extra-read
output, NOT_APPLICABLE_CALIBRATION and no finite-C certificate. F ancestry is
distinct from the candidate B that supplied the common-panel rule.

Neither is a new final mainline. These isolate differentiable regression and
extra image computation as explanations for a future grouped comparison.

## Safe module reuse and states

Use exact NativeJointOperatorModel as an UNCOMPILED image/head implementation,
config.mode=query for both. It supplies encode/probe/means_from_codes and the
pure architecture/head spec/identity. Its _compiled_state stays None; never call
base.forward/predict_mean/operator_ids, JCO compiled predictor/_model_check,
fit_h_basis, fit_joint_dictionary or the old artifact loader to impersonate a
control. No module-global substitutions or new parameters attached to base.
Reexport appropriate immutable pp/transaction/moment/solve primitives.

ControlDictionary(base_model,*,kind,beta=None,fixed_codes=None,provenance) owns
CPU64 beta[G,D] only for joint_regression OR fixed_codes[G,R] only for
fixed_extra_read. Validate exact kind, exact uncompiled base, canonical flags,
model version/identity and separate B/F provenance; owned accessors and identity
guard. Control IDs are ('joint_regression',) or ('fixed_extra_read',), not patient
IDs and not a fake JCO joint-operator identity. It exposes base_model/kind,
gene_ids/operator_ids, architecture(), identity, predict_parts(H,...), costs.

fit_control_dictionary(cases,*,kind,backbone_factory,base_reference,joint_config,
panel_size,config,device='cpu') returns ControlFitResult(model,report,checkpoint).
ControlFitConfig aliases the same BaseFitConfig. Nonnegative observed integer
counts, missing-value gathering, exact original B/F preprocessing ancestry,
private common initial tensors, warmup freezes both probes, final canonical
flags and accepted-state optimizer transaction. fixed supports one patient;
regression episodes require >=2. Report every real factor/backsolve and failure
cost; skip all operator work for fixed. No false OOF claim for shared weights.
The fixed code parameter is separate in the optimizer/regularizer, persisted
only in its OWN new control state. Canonical compilation/replay for regression
recomputes beta from original B; fixed copies the final learned code value.

decompose_control_batch(dictionary,H_batch,payloads,*,prefix_cache=None,
deadline=inf) returns (direct[N,G],branches[S,1,N,G],z[N,D],costs), actual CPU64
numpy values. payloads[S,G,D] are regression betas or fixed[S=1,G,R] code values.
Encode H once and use complete G arithmetic for every scenario. This is a
fitting-only primitive; public prediction never accepts payloads/targets.
predict_parts(H) returns direct,canonical_branch,z,costs. Public H input is
NativeHOnlyBatch only; array source/axis/finite/version changes reject.

NativeExplanationPredictor(dictionary,basis,coefficients,*,provenance) owns
frozen state; predict_mean(H_batch,*,gene_ids=None) returns native CPU64 means.
Use exact same full-mean mixture recipe as certification; zero coefficients
return exact direct, fixed coefficient1 returns the complete fixed branch.
No gene-subset arithmetic change or unimplemented cache speed claim.
architecture(), prediction_identity(), owned dictionary/basis/coefficients,
gene_ids/operator_ids/provenance/costs form its small public interface.

Pure dictionary_state_spec(dictionary_architecture) and
predictor_state_spec(predictor_architecture), plus identity-from-plain-array
helpers, must permit persistence preflight BEFORE factory. Control metadata
has explicit own schemas/kind, base architecture/prediction identity, ordered
gene/geometry axes, B/F ancestry and exact auxiliary payload hash/shape.
No compiled JCO state, raw G/c, raw RNA/images/targets/scenarios/optimizer.

## Calibration and complete controls

fit_control(kind,cases,*,B_patient_ids,block_manifest,backbone_factory,
base_reference,joint_config,panel_size,config,panel_gene_ids=None,
device='cpu',export_directory=None) -> ControlFitResult.
ControlEnvelopeFitConfig keeps existing seconds/base_config/solver_config/
basis_anchors/finalization_fraction/base_fraction, with constructor validation.

For regression train B once, fit full-z B-only basis, predeclare patient/block
deletions and recompute affected masked moments then full B beta with fixed
patient denominator. Preserve original theta ancestry. Seal ALL C H-only
predictions before target alignment; use typed control-axis numeric adaptation,
canonical finite QCQP/exact stored-float certificate and no after-C refit.
Use patient total n_obs over common panel. Missing C genes zero coefficients;
unusable C explicit B-direct only after complete finalization. Low-F<3 regression
has an explicit independent full-F direct mode or an explicit unsupported result;
do not silently fit an empty reference solve. Canonical replay/unfinished export
never becomes complete zero.

For fixed require caller panel_gene_ids from the candidate B rule, restrict F
by gene ID and preserve the common evaluation panel; unsupported missing-panel
conditions explicit before fitting. All F labels fit its own weights/scales.
Fit constant basis and exact all-one coefficients after complete finalization,
without any C split/solver/certificate. Distinct provenance labels this FULL_F
FIXED_EXTRA_READ control. Existing independent full-F direct stays separately
preserved; this is not a replacement for it.

Fit basis on frozen z from actual B/F H only. Reuse pure BasisState/basis_values
as a numeric implementation, respecting its exact metadata whitelist; bind its
dictionary_identity to ControlDictionary's OWN identity. Self-contained ancestry
check/fit does not call the old compiled-only fit_h_basis.

## New persistence and ownership

Plain exclusive metadata.json/state.npz, bounded JSON and NPZ_STORED, exact
kind-specific arrays and source closure. Preflight base pure head/image spec
plus beta OR fixed codes, basis and coefficients, dtypes/shapes/hashes/IDs BEFORE
backbone_factory. Restore selected image and checked base heads only, no
whole-state frozen-prefix rewrite; reconstruct uncompiled base and own control
dictionary/predictor. Preserve canonical execution flags. Partial writes/deadline
get a failure receipt and are unloadable; no external target/teacher payload.
New schemas never pass through a JCO artifact validator accepting extra fields.

ROOT owns __init__/contracts and integration fixture/test_fit/canonical/Git.
Three helpers have disjoint files and receipts under knowledge/research_hub_
20261016/native_joint_controls_v001/: controls.py/test_controls.py/control_
completion.json; calibration.py/test_calibration.py/calibration_completion.json;
persistence.py/test_persistence.py/persistence_completion.json. Only NEW scoped
source/tests/receipts/scratch writes; no imports/compile/tests/fits/data/server/
credentials/Git/canonical by helpers. Draft interfaces together, report any gap,
then explicit ALLSTOP. ROOT alone runs focused dense/streamed control gradients,
fixed-code live learning/no-solver, native boundary, B/C/provenance and fitted
new-H persistence checks. All current accepted38/31/frozen source bytes preserved.
