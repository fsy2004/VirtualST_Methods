# D256 / Native molecular query learning: internal source construction

2026-10-18. Current human: continue project. D253 priority stays sustained internal
algorithm construction, with grouped real validation after maturation. Implement
the complete CMQR path in NEW native_query_v001 only. CCCT stays an independent
mathematical route. No raw data, actual base weights, scientific fit, server,
new card or old-source mutation is part of this slice.

## Mechanism and scope

The authoritative construction is innovation_rebuild_20261018/own_formulations_v001.md
sections2–4 plus root_refinement_v002. Native mean: task-trained late local image
block -> first gene queries/means -> predicted group means -> group image reads
-> second gene queries/native means. A direct adapted gene-query control uses
the same module family with feedback disabled. No true RNA enters any forward.
No finite positive profile cone, integer output rounding, or fine-cell claim.

The forward accepts rendered local/context image views with an explicit recipe,
not a raw-file reader. Its real encoder supports the existing12-block timm/Kaiko
API through an explicitly supplied base reference. It executes the real late
block after a frozen prefix, retaining all spatial tokens. Small constructed
backbones are test fixtures only. Loading actual weights is never automatic.
Actual native crop/WSI IO and prospective real admission remain future work.

## New shared interfaces (ROOT owns contracts.py)

`NativeHOnlyBatch`: frozen container of case_id:str, patient_id:str,
support_ids:tuple[str], local_views:Tensor[N,3,224,224],
context_views:Tensor[N,3,224,224], native_weights:Tensor[N,196]>=0 with positive
row mass, token_positions:Tensor[N,196,2], geometry:Tensor[N,Q],
input_recipe_id:str, geometry_feature_names:tuple[str]. Rendered images are
ordinary finite float32 tensors, no truth/target field. Weights/positions/geometry
are finite float64 tensors on CPU; geometry names explicitly describe coordinates
and log support mass. Duplicate IDs and zero mass fail. `select(indices)` keeps
per-support views/context unchanged, so batching does not redefine context.

`NativeTrainingCase`: image:NativeHOnlyBatch, gene_ids:tuple[str],
counts:Tensor[N,G] float64 CPU, observed:Tensor[N,G] bool CPU. Observed counts
finite/nonnegative; missing entries NaN. All fitting code masks before arithmetic.
Multiple cases for one patient are grouped; cases/support IDs are unique percase.

`FittedPreprocessing`: gene_ids:tuple[str], group_index:CPU int64[G],
scales:CPU float64[G], initial_means:CPU float64[G], global_scale_squared:float,
metadata:JSON mapping. Arrays detached owned copies. `state_dict()`/`metadata`
contain bounded fitted identities; ROOT contract provides validation/creation.
Group IDs are contiguous0..K-1, all nonempty; no readout cone is imposed.

`EncodedNative`: local:Tensor[N,196,D] with late graph when enabled,
context:Tensor[N,197,D] detached frozen-prefix outputs, weights:Tensor[N,196],
positions:Tensor[N,196,2], geometry:Tensor[N,Q]. All returned on encoder device;
weights/geometry are count-free values. Encoder output_dtype=float32.

`QueryOutput`: mean[N,G], initial_mean[N,G], group_mean[N,K], all floating;
mean/initial_mean native captured-count means, group_mean defined by summing final
gene means. No labels or model-state changes in prediction.

## Encoder (ROOT)

`NativeImageEncoder(backbone,*,base_reference:dict,adapt_late=True,device='cpu')`.
Require the12-block/oneCLS/196patch timm feature APIs used by the existing source.
Freeze blocks0..10 and embeddings, retain blocks11/norm as selected image weights.
Local prefix computation uses ordinary no_grad, then trainable late block/norm;
context uses frozen prefix before block11, no learned batch/target statistics.
`forward(batch)->EncodedNative`; `set_adapt_late(bool)`,
`architecture()`, `selected_state_dict()`, `load_selected_state_dict(state)`.
Expose embedding_dim:int and compute_device:torch.device. A ROOT-owned
`NativePrefixCache` stores both full197-token frozen-prefix sequences before
block11. `encoder.prefix_cache(batch)` prepares it once; `forward(batch,cache=None)`
can replay it while recomputing the actual trainable local late block. Context
prefix remains detached. Cache binding checks source/frozen-parameter and input
tensor versions; full input/state digests are recorded at construction rather
than repeatedly scanning all pixels/base weights inside every attention read.
It is ephemeral H-only computation, never a deployment numeric-state dependency.
`base_reference` is required for real models and records the existing base/source
pins; no downloaded loader is called here. Supplied backbone_factory on reload
resolves the lawful base; factory objects themselves are not serialized.
Keep pretrained backbone float32/eval; gradients still flow through selected late
parameters. Source old WindowEncoder fused low-width h is NOT this retained-token
interface; do not use it as a surrogate for the new path.

## Model (helper query_model)

`QueryConfig`: width:int (default32), heads:int(default4), seed:int,
feedback:bool=True, head_dtype:str='float64'. width divisible by heads.
`NativeQueryModel(encoder:NativeImageEncoder, preprocessing:FittedPreprocessing,
*,config:QueryConfig)`. Register fitted scale/q/group buffers and all new heads.
Each new-module construction uses a private saved seed, preserving caller RNG.
Head modules stay declared dtype on encoder device; backbone remains float32.
`forward(batch,*,local_only=False,feedback=None,prefix_cache=None)->QueryOutput`;
`predict_mean(batch,*,gene_ids=None,prefix_cache=None)` is no_grad/eval inference, returns requested
gene order but constructs full provisional group state; rejects unknown/duplicates.
`.architecture()` returns JSON config, encoder and fitted metadata.

Implement equations3–7 literally with learned geometry-aware attention. Nonnegative
native_weights define log-pi attention prior; zero-weight positions are excluded.
Context prefix tokens are projected to width, then a trainable one-block context
encoder/attention summary; no across-support/patient batch normalization. Position
features provide an explicit trainable attention bias from each local2D position.
Leaf queries have learned gene IDs and local/context/geometry inputs. Heads have
the unrestricted gene-specific local skip. Initial count heads zero, q bias uses
softplus_inverse(max(q,1e-6)) for initialization only. Group messages normalized
before unconstrained learned U_M: claim normalized latent only, not hard bound.
No detach on predicted means/group state. Feedback=False omits group/self count
messages but keeps both leaf image reads/depth so the flat path is a complete
matched implementation. local_only zeros context and adds an explicit omission
embedding; does not compare or average over other query supports.

Expose `set_image_adaptation(bool)` and `image_parameters()`/`new_parameters()`
for ROOT trainer; train(mode) keeps backbone eval but new modules follow mode.
No fixed-data fitting or real-weight construction in this helper.
Call encoder(batch,cache=prefix_cache); model exposes encoder.embedding_dim and
uses encoder.compute_device for head construction. Fitted metadata includes
input_recipe_id and geometry_feature_names, identical across fitting cases;
prediction enforces this recipe/feature order while allowing new case/patient IDs.

## Fitted preprocessing/loss (helper query_preprocessing)

`fit_preprocessing(cases,*,panel_size:int)->FittedPreprocessing` uses fitting cases
only. Union gene IDs aligned with explicit missingness; eligible genes have at
least one observed value in every fitting patient. Rank patient-equal per-gene
raw means descending with lexical gene ties, select exactly panel_size.
Initial q_g minimizes the constant predictor under eq2: weights1/n_obs,p over
selected-panel observed entries, normalized separately per gene. scales=max(1,q).
global_scale_squared=max(1,patient-equal observed selected-panel meanY²).
Group from patient-equal within-patient pair-centered log1p correlations; observed
pairs only, >=2pairs and positive variance otherwise0 with flags. Deterministic
average linkage with lexical gene-ID cluster tie-breaking; K=ceil(sqrt(G)).
Groups/scales never fitted in prediction. Save ancestry/ranking/group choices,
pair-availability flags and identity. No SciPy/install dependency is required.

`align_case(case,preprocessor)` -> (counts,observed) in fitted gene order, detached.
`loss_terms(output,counts,observed,preprocessor)` -> differentiable scalar sums:
`final_sse`, `initial_sse`, `group_sse`, `observed_entries`, `complete_group_rows`.
group_sse=sum_(support,k all members observed)[(sum_g err_g)/sum_g scales_g]^2 /K.
No normalization by current case entries inside SSE; ROOT weights raw sums by
1/(P*n_obs,p), group_sse by1/(P*n_support,p). Exclude missing payload before ops.
`local` raw SSE is ROOT-computed from local_only output. Target-dependent losses
are fitting-only functions, not imported by the deployment predictor.

## Training (ROOT)

`FitConfig` has explicit positive warmup_steps/structured_steps/raw_steps,
prospective finite seconds/gradient clip/image_lr/new_lr/weight_decay/group_max.
The defaults may define1/6/3internal updates; any constructed check declares its
small counts. No scientific config or source release follows. Full-patient
gradient accumulation across cases is exact eq2; one optimizer step after all
fitting patients, not one step per case. Costs include case forwards/backwards,
local-mode forwards, late/frozen prefix calls and accepted/expired steps.
Warmup freezes late image weights; structured unfreezes them, gradually removes
initial/local/group auxiliaries; final phase final raw loss only plus declared
regularization. Use own optimizer parameter groups; no query RNA/state.
Deadline/finite check before atomic optimizer commit; an expired/nonfinite proposal
does not replace accepted model/optimizer state. Report partial statuses explicitly.
Exact scheduling/transaction implementation will be documented by ROOT.

## Persistence (helper query_persistence)

`save_h_only(model,directory,*,ancestry=None)` exclusive JSON+NPZ_STORED;
`load_h_only(directory,*,backbone_factory,device='cpu')` -> (model,metadata).
Persist fitted panel/groups/scales/q/architecture/recipe/provenance and selected
late image weights plus new model buffers/heads, not full frozen base or raw
images/targets/optimizers/teachers. Bind full source closure and base_reference.
Use bounded strict JSON/ZIP/NPY parsing before construction; reject object arrays,
duplicate members, extra tensors, wrong dtype/shapes/hashes/nonfinite state.
Read inspected existing safe parser source as guidance, reuse only genuinely
compatible helpers with explicit source pins; do not mutate old packages.
Factory is supplied by caller at load, never serialized, no pickle or torch.load
for the predictor archive. Source-only fixture reload never loads actual weights.
Preprocessor methods/model state field details are coordinated from shared contract;
write robust functions after model module exists, do not invent a parallel model.

## Ownership and checks

NEW prefix src/virtualst/native_query_v001 and tests/native_query_v001.
ROOT: __init__.py, contracts.py, encoder.py, training.py; canonical records/Git.
query_model: model.py and test_model.py only, optional owned scratch/completion.
query_preprocessing: preprocessing.py, losses.py and test_preprocessing.py only.
query_persistence: persistence.py and test_persistence.py only; depends on finalmodel.
Each helper writes its own completion under knowledge/research_hub_20261016/
native_query_v001/{model,preprocessing,persistence}_completion.json and scratch
work/research_hub_20261016/native_query_v001/{role}/. No shared/source-old edits.

Necessary constructed checks answer new interface/math questions: actual late-token
gradient path and frozen prefix; proper masked patient/group arithmetic; no true
RNA in forward; fixed context/subset prediction; new-H save/reload and corrupted
state rejection. No synthetic learning campaign, old suites, real RNA/weights,
scientific fits or server. Helpers write checks but ROOT runs the integrated
bounded set once after modules settle; compile-only is not scientific completion.
