# D288 / Optimized residual-native vertical source contract

Sole owner ROOT V021, after D287 joint review root20/app10 COMPLETE. Sole repo
C:/Users/fsy/Desktop/VirtualST_Methods. Final D285 model MD/JSON and coldprep
MD/JSON/feasibility FULL-read by ROOT; their mathematical conventions control.
All existing source/results stay immutable. NEW package:
src/virtualst/native_response_optimized_v001. Exactly11 initially registered
production files, not the seven-file proposal: __init__, contracts, source,
imaging, adapters, preparation, model, operator, persistence, learning, study.
Additional files require explicit ROOT registration. No optimized source has
executed at registration. ROOT alone executes focused constructed checks after
ALLSTOP. No old suites/scientific payload/weights/CUDA/server/credentials now.

## Selected implementation recipe and shared interfaces

Two external modules: Preparation (sources/cold preparation/image bank) and
Predictor (complete fitting/state/H-only outputs). Internal files below implement
them. Own exact schemas/types; never forge old preparation/cache owners/arm IDs.
Import only unchanged v002 operator/solver functions on genuinely admitted raw
tensor blocks. Preserve finite F and qualified zero-RHS adjoint, live failures.

Select OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001 explicitly. This is an
engineering extension of D285's optional shared-prefix recipe, not old-cache reuse.
One genuine factory backbone supplies immutable patch/blocks0..10 prefix and
initial block11/norm. Freeze/eval; full local/context197 tensors are stored in
owned bounded disk shards with source/base/recipe/version/flag identities.
Reference, private warm baseline and adaptive response tails are OWN distinct
module/storage copies. Same frozen foundation prefix may be read by these
three declared roles; no NativePrefixCache objects are constructed/forged.
Reference descriptors use initial tail, response starts from warm baseline tail.
Factory/prefix/hash/transfer/tail reads are paid. Validate against independent
distinct old genuine encoders for new invented same-values forward/gradient.
CPU64 heads/solver, CPU32 or explicitly selected GPU32 image tail with cast/copy
VJP. No runtime device fallback. On actual local admission this recipe is fixed.

contracts.py ROOT provides FitConfig, Limits, Ledger, stable_id, tensor_record,
file_record, check_deadline, checked_ids, IncompleteFit. Helpers may use own
private classes but must preserve these shared external names and signatures.
Public interface changes go through ROOT; no placeholder/NotImplemented paths
for the accepted vertical route. No requirements for actual vendor WSI.

### source.py / adapters.py / imaging.py (source-image helper)

HCase(case_id, patient_id, support_ids, centers_xy, component_ids, image_path,
side_pixels, source_id=None, alias_ids=(), reported_patient_id=None,
coordinate_recipe='declared_image_pitch') owns H-only metadata, no assay.
centers_xy CPU64[N,2] in pixels; graph coordinates centers/side_pixels.
image path accepts real JPEG/PNG or constructed PNG. Original support roster
is retained including rows absent from author count matrix (missing, not zeros).
HCase.identity and validate() bind full support/geometry/image content.

DirectoryAssay(directory) exposes gene_ids/support_ids/identity and
read(row_start,row_stop,col_start,col_stop)->(Y64,Mbool), physical bounded
NPY row-range reads or physical tiles, never whole np.load then slice.
write_assay(directory,Y,M,support_ids,gene_ids,limits,ledger) writes invented
fixtures; actual TSV ingestion is separately streaming. Values integer >=0 when
observed, NaN iff unobserved. Complete original axes and raw provenance retained.

SourceSession(H_cases, assays, *, limits, ledger) holds dictionaries keyed by
case ID, assays only authorized fitting cases. .cases, .assays; .case(cid),
.assay_block(cid,start,stop,gene_ids)->aligned Y/M with absent genes missing;
.lease(case_ids, include_assays=True) context manager admission/end full hashes
and bounded per-read checks, invalidation on late mutation. .H_only() returns
H-only source view with no assay methods/payload for prediction.
Known alias/image/patient groups cannot cross declared roles; unknown source
identity remains unknown. Implement robust original patient/source overlap checks.

adapters.ingest_her2st(files, output, *, limits, ledger, deadline)->(HCase,
DirectoryAssay) ports actual frozen local HER2ST selection/count-coordinate
reading from existing source, with bounded gz-TSV conversion, original gene IDs,
all selection rows, raw hashes/zero-missing semantics and explicit pitch recipe.
No data opened now. Inspect existing exact source for format; don't guess it.

ImageEngine(factory, *, device, base_reference, limits, ledger) calls genuine
factory once and validates 12blocks/196patch/1CLS and float32/eval/frozen prefix.
.prepare(session_H,case_ids,directory,deadline)->ImageBank writes shards and
reference raw descriptors using exact inspected local-token mean/std,
context-prefix CLS/local-contextRGB/geometry recipe. Port numeric ROI rendering
under new lease; don't call old whole-RGB-hash wrapper per chunk.
.new_tail(state=None,trainable=True)->owned nn.Module whose forward(chunk)
returns CPU64 adaptive weighted-local-mean + prefix-contextCLS [b,2e]; the
image module executes on selected device32, cast/copy remains differentiable.
Tail .state_dict exact keys 'block.*','norm.*', pure .spec metadata. Engine
.image_spec and .initial_tail_state are plain specs/owned CPU state. Release
full foundation after preparation when no longer required; keep tail template.
ImageBank .case_ids,.embedding_dim,.image_spec,.identity;
.rows(cid,start,stop) returns own ImageChunk with local/context197, weights,
geometry, rgb summaries; .descriptor_rows(cid,start,stop)->CPU64[b,3e+8].
.validate() verifies source/shard/recipe identities before/after controlled pass.

### preparation.py / model.py (model-preparation helper)

Preparation owns gene_ids,c_B,initial_means, observation state mean/scale/
projection/centers, image_spec, B_case_ids,B_patient_ids,patient_D,patient_N,
ancestry and identity. Export numeric state has no targets/teachers/pixels.
prepare_native(session,bank,B_case_ids,*,config,limits,ledger,deadline,
panel_set=None)->Preparation: complete original assay statistics, B panel/scalar,
patient-balanced frozen image inventory. Exact existing finite formulas, source
pre-scaling/order and complete patient denominators; raw residual axes are NOT
part of this cold preparation. Own full-F fit ranks within common B panel SET.

PreparedCase owns hcase/fixed[N,f]/inventory[N,C]/stain[N,3]/summary[C]/
nuisance[N,m,m+3]/graph and identity. No assay/image payload.
prepare_H(hcase,bank,prep,*,config,limits,ledger,deadline)->PreparedCase;
full original roster/unique graph/candidate cap, nuisance column normalized over
complete case. H-only function accepts no session.assay object.

DirectPredictor(prep,config,engine) nn.Module owns independent tail and two
CPU64 linear layers. .adaptive_rows(pc,bank,start,stop)->CPU64[b,2e];
.hidden(adaptive,pc,start=0)->CPU64[b,width] with tanh and fixed/inventory/summary;
.readout(hidden,g0,g1)->positive native mean via softplus; initialize output bias
inverse-softplus(initial_means). .freeze() freezes all private weights/tail/flags;
.validate_frozen() hashes/checks complete frozen snapshot; no later gradients.

residual_coordinates(session,B_case_ids,prepared,bank,baseline,*,config,limits,
ledger,deadline)->(V, teachers_dict, s_Z, receipt). Masked UNcentered
(Y-d0)/c_B, finite row ridge eta_axis*D_p/N_p, finite gradient/QR then REFRESH
teacher at actual final initial V. s_Z patient-balanced RMS over all rows/K;
Tteacher=Z/s_Z, c_R=c_B*s_Z. Fail if s_Z<1e-8, no fallback/extra fit.

ResidualPredictor(prep,config,engine,baseline,V,s_Z,*,mode='inverse') nn.Module:
baseline is complete private frozen DirectPredictor, own response tail copies
its selected state; learned CPU64 V, U sphere, reader/background/context/precision/
rho/gamma. mode only inverse/residual_eco. Residual ECO has own baseline/frame/
scale/tail and graph message learner (K-coordinate residual output), no inverse
disguised as ECO; same observations/teachers/frame opportunities.
.adaptive_rows and .response(adaptive,pc) -> r[N,m];
.raw_operator(pc)->(self_raw,edge_raw); .scale(prepared_B)->differentiable nu;
.coordinates(adaptive,pc,nu,*,deadline)->(z[N,K],report). For ECO nu ignored
and no solver; actual graph messages must train.
.baseline_hidden(pc,bank,limits,deadline)->CPU64[N,w], compact only;
.readout(z,baseline_hidden,row_start,row_stop,g0,g1)->(f,d0) using learned V,
fixed c_R and ReLU; no resident N*G output needed.
.initializer_loss(pc,adaptive,teacher,nu)->Q0 residual numerator/(N_patient*m*P).
.initializer_scale(prepared_B) uses fixed zero initial context for U-only
initialization, while .scale is the trainable-context joint/final-B normalizer.
For inverse initializer U ONLY; context0/readers/V/image/precision/rho/baseline fixed.
For ECO separate teacher regression initialization of graph residual, all work charged.
.euclidean_parameters(), .frame_parameters()=(U,V), excluding baseline.

Deployment functions in model.py:
state_bundle(predictor)->(plain_meta,CPU_tensor_dict); restore_bundle(meta,state,
engine)->Predictor. Pure model-owned bundle_state_spec(meta) and
validate_bundle(meta,state) run BEFORE any factory; state may be a lazy Mapping.
Predictor(model,prep,alpha,nu,receipt) owns complete state,
.iter_predictions(pc,bank,*,limits,deadline) yields (r0,r1,g0,g1,muCPU64).
Final nu binding covers final response U/context, prep/B ancestry and completed
energy pass; s_Z/c_R/V/U/alpha finite domains validated, baseline guard active.
Use own closure/spec, not old schemas. Export has no teacher/assay/optimizer/RNG.

### operator.py / persistence.py (numeric-state helper)

normalize_nuisance(stain,m)->CPU64[N,m,m+3] stable nonzero column norms/zero rule.
build_graph(centers_pitch,components,*,radius,max_edges,max_candidates)->dict
using original unique self-free directed three kernels, normalized radius math,
global order/components/candidate cap. No old HCase manufacture.
raw_blocks(inventory,graph,U,context_weight,context_bias,*,m,k)->self/edge
using U flattened concatenated self[C,m,k] and edge[C,C,3,m,k]. Unit sphere
validated by model; original signed contractions/context1+.25tanh preserved.
reference_energy(self_blocks,edge_blocks,graph,nuisance)->scalar implements
exact profiled trace with n*q*k sender table and cancellation/lower-bound checks;
reject duplicate/self edges BEFORE square, zero/collinear nuisance tested.
global_scale(prepared,U,context_weight,context_bias,*,patient_N,k)->nu using
sum_case energy/(P*N_patient*K), finite nu>=1e-8, no clamp, complete gradients.
project_frame(V,grad,lr) positive-R-diagonal QR; project_sphere(U,grad,lr).
Finite F uses unchanged virtualst.native_response_v002.solver.solve_response.

save_h_only(predictor,directory,*,limits,ledger,deadline,source_pins=None) ->
receipt; exclusive incremental NPY directory, closed numeric names/specs/hashes,
complete metadata last, failure receipt preserves original I/O exception.
preflight_h_only(directory,*,limits,source_pins=None)->CheckedDeployment:
ALL pure schema/domain/numeric/shape/hash/Vorthogonality/Usphere/nu-binding/
ancestry/source checks BEFORE any factory. Load rechecks complete root immediately.
load_h_only(checked,*,factory,device,limits,ledger,deadline)->Predictor and its
image engine (return tuple predictor,engine); model.restore_bundle after factory.
Factory validation may add checks, never substitute for preflight. All4 leaves
must preflight before first study reload factory. No pickle/NPZ/extra files/path
escape/duplicate JSON keys/undeclared arrays. Actual source closure includes
all11NEW and used frozen dependencies; ROOT supplies pins when complete.

### learning.py / study.py / contracts.py / __init__.py (ROOT)

ROOT complete warm/residual/init/joint/finalB/C path, full-B finite F replay,
independent direct/full-F/residual-ECO learner orchestration, transaction rollback
parameters/buffers/grads/Adam/RNG/flags and independent dense comparisons.
Compact detached adaptive first pass -> CPU head/F and gene-block adjoints ->
tail replay for all chunks. Shared nu leaf accumulates all case adjoints then
ONE geometry-only B-scale VJP. One simultaneous AdamW Euclidean / projected
U,V update, complete proposal risk/nu validation before commit. No optimum claim.
Freeze B; seal ALL C d0/f before C target; scalar clipping + saved-float halving
checks; no final response F refit. Four independent arms under NEW names, serial
fit/export/drop -> all-leaf pure preflight -> serial newH reload/all predictions
seal -> once-only held truth -> saved-only independent risk rescore.
Inverse and NEW residual-ECO receive the same C scalar recipe. Direct predictors
use alpha0 with no residual branch; do not inherit old ECO alpha0 semantics.
ECO teacher initialization here updates graph/readout heads with fixed adaptive
features; joint learning adapts its own image tail and frame.

## Ownership and acceptance

source-image: source.py,imaging.py,adapters.py; tests/test_source_image.py only.
model-preparation: preparation.py,model.py; tests/test_model_preparation.py only.
numeric-state: operator.py,persistence.py; tests/test_operator_persistence.py only.
ROOT: __init__.py,contracts.py,learning.py,study.py and remaining integration/
gradient/study fixtures. Helpers may write ONLY own completion JSON in
knowledge/research_hub_20261016/native_response_optimization_v001/implementation_*.
No other canonical/index/Git writes or agent/chat creation. Return explicit
ALLSTOP including incomplete files/uncertain cases; no helper source execution.
ROOT checks interfaces then only necessary NEW constructed obligations, one
genuine invented complete vertical workflow and separate independent controls.
Scientific release waits for mature workflow and NEW finite actual protocol;
server OFFLINE/no probes/connection/credentials, finalmainline user-owned.
