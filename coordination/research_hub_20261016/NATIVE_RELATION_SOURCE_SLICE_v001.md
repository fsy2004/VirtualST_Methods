# D259 / PMRI executable learning and compiled H-only state

2026-10-18, user continues. NEW native_relation_v001 only; preserve ALL previous
source, accepted CMQR38 contracts and scientific failures. D253 sustained internal
construction remains. No actual data/weights/CUDA/server/card/scientific run.
Math: cmqr_internal_refinement_v003.md and pmri_streamed_gradient_root_v004.md in
knowledge/research_hub_20261016/innovation_rebuild_20261018.

## Shared dependencies and ownership

Reuse immutable native_query_v001 contracts NativeHOnlyBatch/NativeTrainingCase/
FittedPreprocessing, NativeImageEncoder and _ContextEncoder/_ImageRead. These are
credited dependencies, not old-source edit scopes. The new package source closure
binds all native_query_v001 Python files plus virtualst/__init__.py. No old tests
are rerun absent an actual dependency change. Reuse _optimizer_transaction only
as the generic selected-parameter/optimizer transaction; its imported closure is
explicit. Native images remain CPU32 supplied rendered224 views, geometryCPU64;
image device32 -> new heads64 is differentiable. No real loader/download.

ROOT: contracts.py, training.py, __init__.py; relation_fixture.py and
test_training.py; all canonical/Git. Helper relation_model: model.py/test_model.py.
Helper relation_moments: preprocessing.py, relations.py/test_relations.py.
Helper relation_persistence: persistence.py/test_persistence.py. Each helper owns
only NEW exact files and completion/scratch in native_relation_v001/{role}.
Helpers write tests, no imports/compiles/test execution; ROOT executes one bounded
integrated set after all source writers STOP. Routine gpt-6.1-sol/ultra only.

## Contracts (ROOT)

contracts.py re-exports immutable input/preprocessor/encoder types and defines
CompiledRelationState(patient_ids,gene_ids,codes,available,model_identity,metadata).
CPU64 codes[P,G,R], CPU bool available[P,G], finite; unavailable entries exactly0.
Detached owned copies returned by properties; bounded JSON identities. P=0 allowed
only as an explicit direct model's empty fitted reference state. Raw fitting
targets/images/caches/optimizers do not enter this deployment object. Model identity
is a64char hash of architecture+selected image+all head tensors, excluding codes.

## Model helper

RelationConfig(width=32,heads=4,probe_width=8,code_width=16,seed=0,mode='query').
mode is query/readout/direct. No hard gene grouping, provisional predicted count,
teacher forcing or patient-ID embedding. NativeRelationModel(encoder,preprocessing,
*,config). APIs: architecture(), prediction_identity(), preprocessing,
image_parameters(), new_parameters(), relation_parameters(),
set_image_adaptation(bool), set_relation_learning(bool), train/eval.

encode(batch,*,prefix_cache=None) returns an internal H-only state with local
tokens, fixed context summary, first query h0, second direct state hD and ellD.
probe(batch,*,prefix_cache=None)->zeta[N,L], L=2*probe_width float64, deterministic
image-only learned attention summary u followed by cat(u,u.square()).
codes_from_moments(a,v,C,available)->r[P,G,R], all new-network device64 except bool.
Use Phi(cat(a,v,asinh(C))) - Phi(cat(a,v,zeros_like(C))) and unavailable=0. Both
evaluations deterministic. Gene-specific moments, shared Phi; no count intercept.

means_from_codes(encoded,codes)->mean[N,G], direct[N,G]. codes[K,G,R] can be0
only for direct mode. Compute full perpatient conditional means then mean over K;
never average codes/logits first. query mode implements Delta=wR*(ReadR(h0+UR*r,T)
-ReadR(h0,T)), direct logit ellD+Delta. readout uses the same-code MLP after hD
with exact zero-code subtraction. direct mode returns the complete equal-two-read
adapted path. Keep wR=0 at initialization and all preceding factors nonzero;
ROOT sets a nonzero constructed wR in the gradient comparison, not a fit campaign.

install_codes(CompiledRelationState) compares model_identity once, takes an owned
state copy and captures parameter/buffer versions. compiled_state property returns
an owned copy. forward/predict_mean require current compiled state; reject stale
weights or mutated code arrays by version guards without perforward hashing.
predict_mean(batch,*,gene_ids=None,prefix_cache=None) returns requested order,
only H inputs; no query mask/counts. Stable state/modes. architecture is bank-free
JSON and contains config, encoder, gene IDs and fitted preprocessing identity/
metadata/global scale/recipe/geometry. Module construction preserves CPU/CUDA RNG.
prediction_state_spec(architecture) provides pure exact nonencoder tensor shapes/
dtypes before factory. Keep every prediction tensor registered; no raw tensor
payload attributes except the private owned compiled state. Head/model state may
use group_index=arange(G) only for FittedPreprocessing compatibility, never a fitted
grouping or a model input. Model uses no old CMQR feedback modules.

## Preprocessing and moments helper

fit_preprocessing(cases,*,panel_size)->FittedPreprocessing. Same patient-equal
eligible panel/raw ranking/weighted constant q/globalY2 as CMQR, NO grouping fit.
Set singleton group_index=arangeG as a compatibility schema field and metadata
grouping='not_fitted_not_used'. Source closed copies/genuine zero/missingness.
align_case may re-export the immutable existing safe align_case.

RelationMoments stores CPU64 a,v,C,b, n CPU int64[P,G], stable anchors/offsets,
available bool[P,G] (n>=2), patient_ids and exact observed membership ancestry.
P can be>=1. L=2probe_width. Cases perpatient are aggregated. Implement
accumulate_moments(model,cases,preprocessing,caches,*,deadline)->RelationMoments.
Every probe value uses CURRENT model state, ordinary no_grad; cached F0 only.
Use stable anchor-offset means and another no-grad probe pass for centered v/C;
retain only small patient/gene moments, not all reference image graphs/targets.
Deadline checks before/after each case; raise TimeoutError if incomplete.
Record case/probe pass costs on model.costs or moments.metadata; no hidden fitting.

moment_vjp(moments,patient_id,zeta_cpu,counts,observed,da,dv,dC)->CPU64[N,L].
Adjoints may be tensors on model device; convert detached toCPU64. Each observed
gene contributes da/n+2dv*(zeta-a)/n+dC*(Y-b)/n, using stable stored anchor offsets;
zero unavailable genes; sum over genes. Counts/mask aligned and excluded before
arithmetic. Helpers' constructed check compares independent dense autograd moment
gradients with this VJP, including multiple cases/NaNs/constants/nonlinear probes.
Root supplies a fake probe object for compiler arithmetic or real model fixture.

## Trainer (ROOT)

FitConfig seconds, positive warmup/joint/terminal steps, image_lr/new_lr/clip/
weight_decay and finalization reserve fraction. Full patient denominators
n_obs,p cover all cases, no percase averaging. Explicit mode direct supportsP>=1;
query/readout requireP>=2, otherwise explicit error requesting caller's direct
mode (no silently relabeled PMRI predictor). Private RNG factory, fresh model.

Warmup freezes image/relation weights and trains direct native MSE. Thereafter,
compute current moments, create a/v/C leaves, then for each query case REGENERATE
small Phi graph from the same leaves, exclude its patient's complete code row,
form all-reference mean, native SSE/(P*n_obs,p*globalY2) plus decaying direct loss.
Backward query/Phi graphs; accumulate moment adjoints. Recompute each reference
probe graph at SAME Theta, apply moment_vjp, then one selected/head regularizer
and one global clip/update. No optimizer update between query/reference passes.
No permanent cached selected-tail features or stale moment values.

Only complete gradients propose a selected+optimizer atomic transaction. Reserve
finalization wall time prospectively; latest training state is not a completed
PMRI predictor until final codes compile under exact accepted state and install
jointly. Return NO_COMPLETE_PREDICTOR on incomplete compilation; no direct fallback
disguised as PMRI. Charge prefix/probe/query/reference/Phi/conditional/null/direct
passes, backwards, attempted/executed/committed/rejected work and code compilation.
Store no costly postdeadline diagnostic pass. Full fitting report stays separate.

## Persistence helper

save_h_only(model,new_directory,*,ancestry=None),
load_h_only(directory,*,backbone_factory,device='cpu')->(model,metadata).
Use bounded JSON+ZIP_STORED NPZ. Save exact nonencoder registered state, selected
image tail, compiled codes/available and identity/provenance. NO moments/raw fitting
H/RNA/optimizer/caches/factory/pickle/torch.load. Bind complete NEW package sources
and frozen native_query_v001 dependencies. Can reuse explicitly credited immutable
generic ZIP/NPY/path/JSON guards; specialize metadata/spec, no old-source edits.
Validate all inventory/dtype/shape/hash/nonfinite/identity and code state before
factory where possible. Factory base/frozen fingerprint then selected-image and
HEAD-ONLY copies; never copy frozen base tensors. Verify model prediction identity,
install compiled codes and check a fresh new-H prediction. Pure schema knows
P,G,R and availability shape before allocation; source closure requires all new
planned files to exist. Exclusive output, bounded failure records retained.

## Focused checks and limits

One invented tiny CPU backbone/G4/2or3patient set. Targeted dense-vs-streamed FULL
gradient (query+Phi+reference), current-state code binding, null/unavailable exact
direct fallback, patient exclusion/gene order/subset invariance, mask/patient
weights, selected-tail gradient and unchanged frozen prefix, one tiny finite
warmup/joint/terminal fit, deadline/transaction and joint compiler failure, one
fresh-process new-H persistence and before-factory corruption matrix. These are
computational checks only; no synthetic efficacy campaign or old full suite.
