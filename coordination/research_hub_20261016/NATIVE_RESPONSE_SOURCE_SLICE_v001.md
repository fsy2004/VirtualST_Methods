# D277 / Native tissue-response inversion source contract

2026-10-19; sole PLAN12.3 and sole repo. Internally accepted construction:
native_paradigm_v001/biological_mathematical_paradigm_v001.md/json plus
biological_paradigm_root_intake_v001.json. Implement NEW native_response_v001;
preserve all old source/receipts/negative evidence. No scientific data/weights,
server/credentials/card/job. Routine helpers gpt-6.1-sol/ultra, source only; ROOT
alone imports/runs necessary NEW contracts after every source writer ALLSTOP.

## Closed inventory and ownership

Exactly TEN .py files: __init__,contracts,geometry,observations,preprocessing,
operator,solver,model,training,persistence. ROOT owns __init__/contracts/geometry/
training and shared response_fixture/test_training/test_integration. Numerics
helper owns operator/solver and their tests; preparation helper observations/
preprocessing and their tests; model-state helper model/persistence and their
tests. Each owns its own NEW completion JSON in knowledge/.../native_response_v001.
No helper writes canonical/index/Git, imports/AST/compile/tests/fits or newagents.
Coordinate exact interfaces before incompatible changes. Explicit ALLSTOP needed.

## Shared contracts (ROOT)

Reexport NativeHOnlyBatch, NativeImageEncoder from canonical native_query_v001;
canonical/identity from that immutable contract. Own checked_ids rejects strings.
ResponseConfig defaults: rank2,morphotypes3,fixed_channels4,learned_channels4,
width16,seed41,radius2.5,max_edges100000,axis_steps4,inventory_steps4,
axis_ridge.1,lambda_min.001,lambda_max10,gamma_min.001,gamma_max10,
weight_min.1,weight_max10,mode='inverse'. Closed modes inverse/direct/eco.
solver_iterations64,solver_rtol1e-9,solver_atol1e-10; positive dimensional/config
bounds; scalar c_B only. FLOAT32 image path; FLOAT64 learned heads/operator/solve
on same declared compute device (CPU first proof; CUDA only if actually exercised).
Detached preparation/axis fitting and C mixing are CPU64. No old claimed numeric
bridge is silently imported. ResponseFitConfig: warmup_steps2,initializer_steps2,
joint_steps2,learning_rate.01,weight_decay0,seconds90. All work counts distinct.

NativeResponseSlide(image,centers_xy,component_ids,*,source_id=None,
reported_patient_id=None,alias_ids=(),coordinate_recipe='pitch_normalized_image_v001'):
image exact NativeHOnlyBatch; centers finite owned CPU64[N,2], no grad; components
unique-value labels per support (repeats permitted), no crosscomponent edges. IDs
are original full slide; reported patient/source may remain None. image.patient_id
is a conservative model split group. Own metadata/identity include full H tensor
dtype/shape/bytes digests, exact centers/components/recipe and source/alias status.
Properties image/case_id/patient_id/support_ids/centers_xy/component_ids; validate()
checks original input tensor versions plus domain, metadata() returns owned plain
dict. Do not derive global coordinates from local PM1 positions or support IDs.
ResponseTrainingCase(slide,gene_ids,counts,observed): owned CPU64/bool original
integer captured counts, NaN iff missing, no grad; validates original full roster.
Properties case_id/patient_id and as_native_case() for exact existing B-only panel
fit/alignment. No held RNA or state supplied to model. No pure cell state claim.

## Geometry (ROOT)

build_graph(slide,*,radius,max_edges) -> plain tensor dict receiver:int64[E],
sender:int64[E],kernels:float64[E,3],n_supports:int. Exclude self (self operator
separate), samecomponent only, distance<=radius, deterministic receiver/sender
order. Radius in declared pitch-normalized image coordinates, not micrometers.
Use spatial hash radius cells (avoid mandatory NxN allocation). Raw w=exp(-d²/r²),
normalize per receiver over admitted nonself neighbors, kernels=[w,w*dx/r,w*dy/r]
where delta is sender minus receiver. Empty edges legal. Explicit edge cap failure.
Return graph identity and counted candidates/edges/construction work; full slide
graph fixed before any requested support/gene subset. Source construction cost
includes morphotype contractions, not just A/A^T applications.

## Preparation / exact exported interfaces

observations.raw_descriptors(slide,reference_encoder) -> CPU64[N,3E+8] and receipt:
frozen encoded native-weighted local mean[E], weighted local std[E], contextCLS[E],
local RGB channel means[3], context RGB means[3], geometry logmass/validfraction[2].
Require exact native two-name geometry and finite inputs. No RNA-derived inputs.
All reference image parameters frozen. Standard deviation sqrt(clamp(var,0)+1e-12).
fit_observation_state(B_slides,reference_encoder,*,config) -> ObservationState.
B-only support descriptors standardized with patient-equal fitting weights, scales
clamp>=1e-6. Private seeded CPU QR projection P[3E+8,fixed_channels], fixed order/
sign; deterministic finite weighted kmeans on projected normalized descriptors,
morphotypes centers; if fewer rows than C reject. No RNA fitting of inventory.
ObservationState.transform(slide,reference_encoder)->dict(fixed[N,m_fixed],
inventory[N,C],stain[N,3],costs). inventory=softmax(-squared_distance_to_centers).
stain are standardized local RGB channel means. Expose state_dict()/metadata()/
identity and from_state(state,metadata); owned copies, strict domains/dimensions.
State includes reference architecture/fingerprint and selected image state digest
binding; caller-owned reference encoder must match. Store reference selected state
in preparation separately (no whole-backbone overwrite during reload).

preprocessing.fit_preparation(B_cases,reference_encoder,*,config,panel_size)
-> ResponsePreparation. Use immutable native_relation_v001 preprocessing for B-only
panel/order/q and global_scale_squared; c_B=sqrt(global_scale_squared)>=1 scalar.
Gene axes: B within-patient observed gene means, normalized centered Y/c_B,
masked patient-balanced rankK ridge alternation with deterministic QR/sign.
Save finite objectives/steps; no optimum claim. V CPU64[G,K], orthonormal. No raw
counts/teacher saved in prediction state. Initial means from B native weighted
constant optimum. Explicit zero/missing behavior; empty selected B patient fails.
ResponsePreparation exposes gene_ids,c_B,V,initial_means,observation_state,
reference_selected,reference_architecture,input_recipe_id,geometry_feature_names,
B_patient_ids,B_case_ids,metadata(),identity,state_dict(),from_state(state,metadata).
state_dict flat string->CPU tensors; metadata plain IDs/hashes/config/costs only.
preprocessing.align_case(case,preparation)->owned CPU64 Y/boolM common gene order,
allow extra/reordered original genes, missing gene NaN/False.

## Response operator / numerical solver

operator.response_blocks(inventory,graph,self_coeff,edge_coeff,context_scale=1.)
-> (self_blocks[N,m,K],edge_blocks[E,m,K]). inventory[N,C] simplex;
self_coeff[C,m,K],edge_coeff[C,C,3,m,K]; bounded model coefficients may be signed.
self=inventory contraction; edge=sum_ab_l c_receiver,a c_sender,b kernel_l U_ab_l.
Graph tensors move explicitly to coefficient device; all floating torch64. Count
contraction operations truthfully. Do not claim E-only memory with cached E*m*K.
operator.apply_response(self_blocks,edge_blocks,graph,z[N,K])->[N,m];
operator.adjoint_response(...,v[N,m])->[N,K]. Own differentiable scatter/index_add;
no coalescing patient/slide axes, preserve exact full context.

solver.profile_precision(v,omega,nuisance,gamma): v[N,m] or[N,m,T], omega[N,m]>0,
nuisance[N,m,q], gamma positive scalar torch64; Qv by Schur small solve, no dense Q.
solver.solve_response(self_blocks,edge_blocks,graph,r,omega,nuisance,lambda_,gamma,
*,max_iterations,rtol,atol,deadline=inf)->(z,report). Matrixfree K=A^TQA+lambdaI.
Use actual differentiable finite PCG operations (no implicit-exact claim), detached
stopping criterion; report primal residual norm, tolerance, iterations,complete,
matvec/call/factorization costs and ||rho||/lambda. Return incomplete report when
budget/residual fails; model rejects incomplete inverse output. A=0/r=0 legal,
nonzero derivative at A=0 must not disappear: do NOT short-circuit zero RHS into
detached zeros; use an autograd-safe exact-zero treatment with first-order
derivatives or require differentiable dense solve for that degenerate branch and
charge it. Numeric small dense oracle only in tests. No model fit in solver.

## Model / saved state

NativeResponseModel(encoder,reference_encoder,preparation,*,config). Actual encoders
distinct objects/parameters, reference adapt_lateFalse/all frozen, adaptive keeps
canonical selected-only block11/norm flags. Reference selected/architecture exact
preparation binding. Fixed inventory and frozen reference branch do not change
when adaptive encoder learns. Cache H-only frozen features/prefixes with version
guards; clear_caches() before finalization/export. No labels in caches.
Adaptive retained token native-weighted mean + contextCLS => vector[2E]. A small
float64 tanh reader makes learned_channels. Full direct softplus MLP head uses
same features+fixed+inventory+slide mean inventory. Initialize final direct bias
to inverse_softplus(B initial means), nonzero fan-in weights under private named
CPU RNG. A background linear reader of inventory+slide summary predicts m channels.
r=concat(fixed,adapted_reader)-background. A conditioning uses fixed inventory and
global summary ONLY; self/edge raw parameters through tanh. One bounded scalar
context modulation=1+.25*tanh(linear(meaninventory)), explicit restriction.
omega perchannel positive bounded sigmoid; lambda/gamma bounded sigmoid scalar.
nuisance[N,m,m+3]: perchannel constants plus local standardized RGB stain times
ones across channels. Narrow finite-gamma profiling, no causal deconfounding claim.
response_parts(slide,*,deadline=inf) returns dict direct,response,inventory,graph,
self_blocks,edge_blocks,omega,nuisance,lambda_,gamma,features (ephemeral tensors).
forward(slide,*,branch=None,return_details=False,deadline=inf): branch=direct,
inverse,eco,deployed. inverse uses solve then ReLU(d+c_B*z@V.T), zero ReLU boundary
derivative; alpha torch64 scalar buffer default1; deployed inverse model mixes
d/f using alpha; direct/eco models use their own closed mode. Details include
mean,direct,latent,parts,solver_report where used. predict_mean(slide,*,support_ids=None,
gene_ids=None) computes complete slide first, then extracts requested IDs, returns
owned finite nonnegative CPU64. No model/shape mutation in prediction.
Independent eco branch directional message MLP on receiver/sender adaptive+fixed
features and3kernels, receiver index_add then residual hidden update, positive
fullG head; no V restriction/response solve. Active parameters/costs disclosed.
architecture()/prediction_identity()/head_state_dict() pure plain/tensors; source
identity binds actual NEW TEN files and local dependency closure before export.

persistence.save_h_only(model,directory,*,deadline=inf) manifest/metadata LAST,
exclusive bounded JSON + NPZ numeric arrays; no pickle, no fitting payload/cache.
preflight_h_only(directory) validates exact inventory/schema/IDs/shapes/dtypes/
hashes/source ancestry BEFORE factory. load_h_only(directory,*,backbone_factory,
device='cpu') creates two declared base instances, validates frozen architecture,
restores reference/adaptive SELECTED image tensors and owned heads only; never
load_state_dict over whole immutable backbone. Source/state/hash mismatch zero
factory. Store enough preparation and shapes for pure validation. On IO/deadline
failure produce named unloadable failure marker. Genuine fresh-H roundtrip required.

## ROOT complete finite learning

fit_response(B_cases,C_cases,*,backbone_factory,base_reference,config,fit_config,
panel_size,device='cpu',panel_gene_ids=None)->ResponseFitResult(model,report,checkpoint=None).
Validate patient/source/alias/conservative-group and exact input ancestors before
fit. Warmup direct -> fixed residual teacher -> response-only initialization ->
joint deployed inverse native-risk stage. Default beta direct curriculum reaches0
at terminal joint step. Independent direct/eco modes skip inverse teacher work and
receive declared warmup+joint opportunities; count unequal fitting work explicitly.
Every patient's observed-entry denominator spans ALL its supplied cases. Atomic
optimizer state/weights rollback on nonfinite/incomplete proposals; deadline and
latest complete state semantics explicit. All B preparation work and fit stages
charged; no claim MAX_STEPS optimum. Finalize frozen B model before C; all C d/f
H predictions sealed before this stage's target arithmetic, C selects only one
alpha=clip(sumw(f-d)(Y-d)/sumw(f-d)^2,0,1); exact zero/no usableC=>0 only after
complete B/C prediction. Recompute actual saved-float risk and preserve partials.
No final F refit or inherited PMRI perpatient/deletion certificate.

ROOT integration locks: preparation.fit_preparation also admits optional
panel_gene_ids=None, used for independently fitted full-F controls with the
original B panel SET. Save original and restricted ancestry separately. Direct/
eco modes have canonical active parameter flags; freeze means no further optimizer
and no_grad, NEVER toggling execution flags under an unchanged model identity.
Response initialization optimizer uses response_parameters() only (encoder and
direct warmup stay fixed); its objective is morphology Schur risk plus1e-3 mean
response-block L2, normalized perpatient across all support rows. Joint stage
includes all active parameters and terminal direct curriculum beta0. Saved-float
C mixing checks the clip optimum, halves atmost32 if roundoff raises actual C
risk, then alpha0; complete predictions required before this repair. These are
numerical implementation rules, not perpatient/population safety guarantees.

Actual NEW contracted checks + one invented RGB/global-geometry->realBfit/Cmix->
export->same/freshprocessnewH/subsetprediction after ALLSTOP. Independent full
adjoint/gradient/block-system reference, invisible/signed modes, mask/patient
weighting, source/state/preflight and interrupted solve behavior. No old-suite
rerun, scientific fit or efficacy/clinical-readiness claim.
