# D274 WAVE1: production H inputs and uniform lawful deployment

Status: COMPLETE SOURCE-BASED DESIGN, PROPOSED AND UNIMPLEMENTED. Owner:
`/root/control_persistence`; sole HUB V018
`01a153a8-7814-7143-b4c6-9648fc7b805b`. Only this Markdown and its JSON companion
are owned writes. All accepted source/tests/receipts remain frozen. This record
does not authorize or report imports, parsing, compilation, tests, fits, base
weights, CUDA, data, credentials, servers or scientific validation.

## 1. Recovered computation and the actual deployment gap

The accepted v002 mathematical construction retains native captured-count means,
whole-patient B/C ancestry, bounded/product H coordinates, a joint partially pooled
response, exact current-state learning and a fixed native-mean risk envelope.
Query and readout are separate image-use operations. Regression and fixed extra
read are independent explanations; the full-F direct learner is another independent
arm. Uniform deployment must preserve these actual objects and information budgets.
It does not establish efficacy, equal active capacity, equal work, a physical fine
field, causal regulation or population safety.

The actual source evidence has moved beyond the historical unimplemented v002
construction. The current JCO/control source intakes govern accepted computational
conduct; controls intake explicitly qualifies invented CPU fixtures and the
actual-three-step same/fresh-H roundtrip. Production encoder/WSI/CUDA conduct is
unverified. Input pins are in the companion JSON, calculated from read-only bytes.

| Arm | Actual complete leaf | Current deployment route | New outer behavior |
|---|---|---|---|
| `jco_query` | `NativeJointOperatorPredictor`, base `mode='query'` | JCO `save_h_only/load_h_only` | Delegate unchanged own JCO leaf schema; verify family/config binding |
| `jco_readout` | Same exact predictor class, base `mode='readout'` | Same JCO leaf serializer | Delegate unchanged leaf; do not relabel token query |
| `joint_regression` | `NativeExplanationPredictor`, own beta, uncompiled query base | Controls serializer | Delegate exact P10 control leaf |
| `fixed_extra_read` | Own fixed-code predictor, full F, canonical K1/ones | Controls serializer | Delegate exact P10 leaf, no C certificate |
| `full_F_direct` | `fit_joint_direct_control(...).model` is exact `NativeJointOperatorModel(mode='direct')` | No correct existing leaf serializer for this return object | Add a NEW own direct wrapper/leaf schema |

`fit_joint_direct_control` restricts each F case to the caller B-defined panel,
fits its own preprocessing/weights on full F, checks the retained gene SET and
returns `BaseFitResult(result.model, report, result.checkpoint)`. Its model is not
a JCO envelope predictor. `compile_joint_codes` genuinely compiles `operator_ids=()`
and CPU `codes[0,G,R]`/`available[0,G]`, while retaining actual F training ancestry.
Existing JCO `save_h_only` requires exact `NativeJointOperatorPredictor`. Its
`DIRECT_LOW_PATIENT_MODE` additionally requires fewer than three fitting patients.
Using that label for an independent full-F direct model with F>=3 is false. An
extra-field injection or old-validator substitution is not proposed.

## 2. Proposed direct leaf: exact state, identity and restore

Proposed NEW module boundary: `native_paradigm_v001.direct` and its own persistence
adapter. Names below are a design contract, not available functions.

```python
FullFDirectPredictor(base_model, *, provenance)
direct_state_spec(direct_architecture) -> dict[str, array_spec]
direct_identity_from_state(direct_architecture, heads, selected_image,
                           empty_codes, empty_available) -> str
save_full_f_direct_h_only(predictor, directory, *, ancestry=None, deadline=inf)
preflight_full_f_direct_h_only(directory) -> PreparedDirect
load_full_f_direct_h_only(directory, *, backbone_factory, device='cpu')
```

The wrapper accepts the exact complete `NativeJointOperatorModel`, exact encoder,
`mode='direct'`, canonical flags, genuine complete empty-axis `CompiledJointState`
and a base/compiled identity match. It keeps the base compiled; it does not create
a pretend operator. `predict_mean(H_batch, *, gene_ids=None)` accepts only
`NativeHOnlyBatch`, calls the actual direct base prediction, and returns owned
finite nonnegative CPU float64 `[N,G_requested]`. It preserves module modes and
canonical requires_grad flags; no target, mask, teacher, prefix-cache argument or
query solve is public. Own `architecture`, `prediction_identity`, `gene_ids`,
`operator_ids=()`, `provenance` and `costs` complete the small interface.

Direct architecture has exactly these proposed keys:

`schema, kind, base_architecture, base_prediction_identity, compiled_empty,
gene_ids, operator_ids, provenance, source_pins`.

Use own schema `virtualst.native_paradigm.full_f_direct.h_only.v001`, kind
`full_F_direct` and provenance mode `FULL_F_DIRECT`. `compiled_empty` has exact
keys `operator_ids, training_patient_ids, gene_ids, code_width, model_identity,
metadata, identity`. Preserve the actual compiler metadata verbatim: `kind='direct'`,
original fitting case IDs/preprocessing identity, null operator input/solve IDs,
and its current compiler/ridge/pooling recipe fields. Those recipe fields remain
identity-bearing even though the direct arm performs no regression solve.

Direct provenance is ID/hash-only and has exactly these proposed keys:

`mode, F_patient_ids, F_case_ids, panel_B_patient_ids, panel_B_case_ids,
panel_gene_ids, panel_identity, study_identity, arm_id, fit_ancestry_identity`.

F patient/case IDs must equal the actual complete fitted preprocessing/compiler
ancestry. Panel-B IDs identify the original candidate B rule,
and must be a consistent subset of F. Ordered `panel_gene_ids` is the caller's
common panel, whose SET equals actual base genes. `fit_ancestry_identity` binds an
ID/hash-only record in direct top metadata ancestry: schema, original F case/patient
IDs and count/mask/image hash records, actual restricted preprocessing identity,
training-recipe identity and NEW composition identity. Its restricted preprocessing
identity must equal the actual restored base preprocessing; original case IDs equal
F and patient membership agrees. This replaces duplicate per-case provenance
inside the wrapper architecture. The record is self-contained for a standalone
direct leaf and hashed before factory; original raw inputs are not reopened by
deployment. It binds the trainer's recorded ancestry, not an independent
reauthentication of absent raw data. The training helper and deployment owner
agreed this handle/provenance direction.
Final shared-contract names remain ROOT-owned.

The exact direct NPZ inventory is:

| Name | Shape | dtype |
|---|---|---|
| `head.<name>.npy` | Every entry of immutable JCO `prediction_state_spec(base_architecture)` | As pure spec, float64 heads plus int64 group_index |
| `image.<name>.npy` | Exact declared selected `blocks.11.*`/`norm.*` image spec | Exact declared image dtype, ordinarily float32 |
| `compiled.codes.npy` | `[0,G,R]` | float64 |
| `compiled.available.npy` | `[0,G]` | bool |

No basis, coefficients, beta, Gram/cross, scenarios, optimizer or raw inputs are
saved. Empty arrays have zero data bytes but valid bounded NPY headers and hashes;
their serialized files are not zero-byte placeholders. Retain all heads required
by the immutable pure base spec, including inactive direct relation heads; trimming
them would change reconstruction/identity and requires a separate architecture.

Own top metadata follows the proven bounded two-file pattern with exact keys:
`schema, kind, direct_architecture, direct_architecture_sha256, source_pins,
preprocessing, adapt_late, ancestry, base_prediction_identity,
compiled_empty_identity, prediction_identity, arrays, archive, identity`.
Only plain exclusive `metadata.json/state.npz`, ZIP_STORED, finite little-endian
arrays, bounded JSON/member/header/element/byte inventories are accepted. The
own schema validator owns all cross-bindings. Generic bounded ZIP/NPY helpers and
the base pure head spec may be reused without old artifact schema injection.

Identity recipe: reconstruct fitted preprocessing from checked head arrays;
recompute immutable base `prediction_identity_from_state` from exact heads and
selected image arrays; reproduce actual empty `CompiledJointState.identity` with
ordered F/gene axes, model identity, actual compiler metadata and tensor records.
Its tensor records use the existing `tensor_identity` convention (`torch.float64`
or `torch.bool`, shape, SHA256 of contiguous CPU bytes), including SHA256(empty).
Then define own predictor identity as canonical SHA256 of
`{architecture: direct_architecture, base_prediction_identity,
compiled_empty_identity}`. Metadata identity binds the canonical metadata excluding
its own identity. These are compatibility/integrity hashes, not signatures.

Every schema, source pin, recipe, shape/dtype/hash, identity, empty axis and ancestry
check runs before caller factory. After preflight: call the explicit factory on
the checked base reference; construct the exact encoder; compare frozen-prefix
fingerprint/encoder architecture; restore selected image only; construct exact
base with `JointOperatorConfig(mode='direct')`; copy validated heads only; check
canonical flags and base identity; construct/install the genuine validated empty
CompiledJointState; check its identity and wrap. Never call a whole-base state_dict
rewrite after the version-bound encoder has been constructed. No finalization fit
or compiler replay occurs at deployment.

## 3. Production H input recipe and actual numerical bridge

Actual `NativeHOnlyBatch` requires CPU tensors: local/context `[N,3,224,224]`
float32; nonnegative `native_weights[N,196]` float64 with positive row sums;
`token_positions[N,196,2]` and `geometry[N,Q]` float64; fixed non-grad geometry;
ordered case/patient/support/geometry-feature IDs and `input_recipe_id`. Geometry
must include `log_native_mass=log(sum(native_weights))` to 1e-10 tolerances.
Model inference binds the exact recipe and ordered geometry names learned at fit.

The source has no production constructor for this type: a bounded `rg` search of
`src` found only its `select` method constructing it. The older production adapter
returns `CaseImage/ImageInput` with global image-bag atoms/windows/COO support
operator. A native bag can intersect multiple global windows and more than 196
global atoms. That is not the per-support 196-token input of the new family.
Flattening global windows or selecting an arbitrary owning window would silently
change the representation and is rejected.

Proposed complete NEW adapter recipe, to be frozen as a new identity before any
later production fit: `support_centered_nominal_bag_patch14_v001`.

* Use existing raw RGB/selection/EXIF/hash admission only through an appropriate
  future permit; patient/source mapping is explicit H metadata. For each selected
  native support use the already declared center and nominal square bag side L.
  The local view is exactly that nominal bag, and context is its centered 2L box.
  Render both complete 224-square images with the existing renderer's pixel-center,
  CPU float32 bilinear, white-before-normalization, align_corners=False recipe.
  A narrow immutable view descriptor supplies nominal/context boxes; do not mutate
  old global geometry objects or claim old global-atom equivalence.
* Divide the nominal local bag into 14x14 patch cells. Let w_j be the intersection
  area of patch j, the native bag and image bounds, divided by nominal patch area
  `(L/14)^2`. Keep exact geometric zeros; never add epsilon area or renormalize
  invalid tokens. Thus `sum(w)=196*valid_fraction>0`. These weights describe image
  coverage, not RNA library size or calibrated capture mass.
* Row-major token positions are dimensionless local cell centers
  `((col+.5)/14-.5, (row+.5)/14-.5)`. Proposed ordered geometry is exactly
  `['log_native_mass','valid_fraction']`; compute both from H geometry before RNA.
  The source accepts this dimension, but these production feature choices are
  proposed and have not been empirically evaluated.
* `input_recipe_id` hashes schema, local/context box rule, complete renderer
  transform/version metadata, patch/weight/position definitions and ordered
  geometry names. Per-image binding separately hashes actual pixels, dimensions,
  source/patient/support IDs/order and geometric boxes; it is not the common
  recipe ID. All five arms consume identical owned H batches under this rule.

This proposes a per-support representation for the same declared observed-count
endpoint. It changes the old global image field representation and claims neither
global-field reconstruction nor finer physical resolution. If a later task needs
the global multiwindow field itself, it needs a NEW variable-token model/interface
instead of pretending this 196-token API supports it.

Proposed adapter/factory seams:

```python
build_native_h_batch(case_image, *, patient_id, recipe, max_work_bytes,
                     deadline, ledger) -> NativeHOnlyBatch
make_backbone_factory(root, *, expected_base_reference, loader_policy,
                      deadline, ledger) -> callable(base_reference)
```

Factory metadata is explicit. Current `he_st_tokens_v001.loader.base_reference`
describes a pinned local Kaiko vitb16 checkpoint, exact weight/runtime/license
hashes, timm constructor and version. This is source configuration, not evidence
that these assets, packages, GPU or permission exist now. The future wrapper
compares the passed reference to the expected plain record before any load,
uses the pinned loader with `device='cpu'`, charges its attempts/hash/read time,
and lets NativeImageEncoder make the single intended transfer to the arm device.
No automatic download, timm fallback, network lookup or guessing another model.
The loader legitimately performs its initial strict whole-backbone weight load
before encoder construction; the forbidden rewrite is a later frozen-prefix
rewrite during adapted artifact restoration.

Actual encoder constraints: timm-style 12 blocks, one CLS prefix, 196 patches,
explicit embed_dim, patch_embed/_pos_embed/patch_drop/norm_pre/norm callables,
disjoint selected/frozen parameter aliases. Frozen prefix runs blocks0..10 on
all 197 local/context tokens under no_grad, stores CPU32 full sequences and
binds input tensor versions/hashes, encoder owner and frozen prefix versions.
Only local full197 passes trainable block11/norm; CLS is removed afterwards.
Context remains the frozen full197 sequence from the prefix. Altering this
boundary, pooling before block11 or substituting the old WindowEncoder changes
the model and is not an adapter operation.

The current bridge is **same-device image32 to head64**, not a CPU head promise.
`_image_state` checks image32 encoded local/context and casts them to float64 on
`encoder.compute_device`; all learned heads and geometry are float64 there.
Fitting numeric moments/solves, basis/certification and final output use explicit
detached CPU64 copies; reference VJP replays the differentiable image/head graph
under the same accepted state. JCO/control envelope predict_mean already returns
CPU64; raw direct base predict_mean returns model-device64, which the new direct
wrapper copies to CPU. Never detach the local late output before head loss in
training; never move the exact model's heads to CPU behind its device contract.

## 4. Uniform handle, outer artifact and before-factory preflight

Agree with training helper: the proposed exact uniform constructor seam is
`predictor_handle(arm_id, family, predictor, *, panel_gene_ids, provenance) -> FittedArmHandle`.
The handle owns an arm ID, family, leaf, ordered
common panel and ID-only provenance. The five closed family choices map explicitly
to the table above. Its public `predict_mean(H, *, gene_ids=None)` returns owned
CPU64 values in requested caller-panel order; absence of gene_ids means common
panel order. Validate subset/duplicate/unknown IDs, call the complete leaf then
select/reorder; no gene-subset arithmetic or speed promise. Full-F preprocessing
can rerank the same genes, so SET equality alone never establishes output order.
Handle identity binds own schema, arm/family, actual leaf prediction identity,
common panel/order, study identity and input recipe. A uniform handle does not
convert B fitting into F fitting or identify internal d with full-F direct.

Proposed outer entry points:

```python
save_h_only_bundle(handles, directory, *, study_identity, input_recipe,
                   deadline, ancestry=None) -> manifest
preflight_h_only_bundle(directory) -> PreparedBundle
load_h_only_bundle(directory, *, backbone_factory, device='cpu') -> ordered handles
```

Outer own schema: `virtualst.native_paradigm.h_only_bundle.v001`. Exclusive tree:
`manifest.json` plus `arms/<arm_id>/metadata.json,state.npz`; exact expected closed
arm inventory, safe bounded IDs/paths and no links/reparse/extra files. Manifest
records ordered families, leaf schemas/config mode, leaf prediction identity,
exact two child-file byte/hash pins, common ordered panel/panel-B ancestry, study
and input-recipe identity, NEW composition/training/common-calibration recipe
identity and its source closure, base-reference/frozen-prefix
expectations and complete status. It contains no parameters duplicated from leaves
and no truth/optimizer/scenarios. Write complete manifest LAST only after every
exclusive leaf succeeds and is reread/preflighted; any failure/deadline produces
an outer failure receipt and no loadable complete bundle.

Preflight ALL leaves and the outer relationships before the FIRST backbone factory
call. An invalid last arm cannot trigger valid earlier-arm weight loads. Frozen
JCO/control `_preflight` is a numeric/schema helper suitable for an explicitly
version-pinned NEW adapter; it invokes no factory. A closed dispatch delegates
unchanged leaf loaders afterwards, allowing their own final preflight to repeat.
Direct uses its NEW preflight. No module-global validator substitution, new extra
keys in an old schema or fake reference/operator axes. A new public prepare/construct
seam may later avoid repeated validation, but no accepted source is changed here.

Preflight does not prove a future factory supplies correct weights; after it runs,
compare exact encoder architecture/frozen fingerprint before adapted selected-state
restore, then verify every base/leaf/outer identity. Distinct independent arms need
distinct backbone/encoder ownership. Serial arm loading/prediction is preferable
when resource caps cannot hold five encoders; it is not an unimplemented cache.

## 5. Resource and identity hazards that the next implementation must expose

* Raw owned views cost `2*N*3*224*224*4 = 1,204,224*N` bytes before temporary
  renderer work. Prefix caches cost `2*N*197*E*4`; late replay bridges both full
  sequence arrays to the model device. FP64 local/context conversion and attention
  activations add substantial live memory. Full-G head/attention work is mandatory
  in current leaf predictors; no hidden chunking or supported batch size is assumed.
* `_source_pins` rereads and AST-parses transitive bytes repeatedly through current
  identity/accessor checks. The observed control persistence resource issue is a
  known production cost, not an efficacy result. Measure/report file bytes/time and
  source identity work. The optional early bad-ancestry/existing-destination export
  optimization remains deferred; it is not a prerequisite or accepted edit here.
* Prefix caches bind one concrete encoder/input object and versions. They cannot
  be handed across independently constructed arm objects even for equal values.
  No persistent training-RGB/prefix cache is part of a lawful artifact.
* Whole-base equal-value state rewrite, changing requires_grad flags after compile,
  losing dtype+shape in image hash recipes, reordering patients/genes/supports or
  normalizing zero token areas can invalidate actual identities or the computation.
  Selected-image plus checked-head restore and exact canonical flags are required.
* A direct/F result cannot inherit B-only scalers; it keeps full-F preprocessing
  and an explicit B panel rule. Fixed code active capacity G*R and its no-C status
  remain visible. Current accepted leaves have different scenario builders:
  JCO uses canonical+block deletion while regression also adds whole-patient
  deletions. ROOT has chosen NEW common calibration composition for query/readout/
  regression: canonical+WHOLE_PATIENT+BLOCK scenarios using their genuine trained
  bases and existing leaf predictor classes. The outer artifact must bind that
  NEW composition, actual scenario/training recipe, F/common-B-panel ancestry and
  source closure; delegated leaf source guards still bind the exact frozen code.
  This is a NEW computation at fitting time, not an artifact loader silently
  removing scenarios or re-certifying old outcomes. Fixed/direct remain no-C arms.
* Existing direct fit has no export_directory argument. Its wrapper/orchestrator
  must reserve wall/memory for completed export/reload and keep an expired/partial
  export incomplete. Current preprocessing can consume time before fit deadline
  checks; no hard preemptive budget guarantee is supplied by these local functions.
* Base reference and frozen prefix identities are source/runtime compatibility
  requirements. No current local encoder availability, model version, CUDA speed,
  production memory fit or scientific efficacy follows from these definitions.

## 6. Smallest meaningful later literal and completion evidence

After implementation, ROOT can group one finite invented CPU literal: three
distinct patients, B=two and C=one, at least three native supports per fitting
patient, four common genes, genuine zeros and one missing observation. Use a small
constructed 12-block one-CLS/196-patch encoder. Build H through the NEW production
recipe seam from a small synthetic RGB and metadata, then fit all five arms with
one warmup, one joint and one terminal opportunity each. This is a proposed 5-arm
computational literal, not an extra scientific experiment or a performed fit.

Require complete handle/output panel consistency, common initial tensor claims
only where actually checked, genuine F>=3 direct empty operator state with no basis
or coefficients, fixed full-F canonical K1/ones, and exact accepted B/C identities.
Save one exclusive bundle, run all-leaf preflight before a counted factory, reload
in the same process and one fresh process, and predict a new unseen-patient H batch
with reversed requested genes. Compare CPU64 means to same-state pre-export output;
reject fitting/truth objects at the predict interface. Check frozen parameter and
buffer IDs/versions/bytes during selected-only restore and preserve canonical flags.

One corrupted final leaf or mismatched common-panel/source/recipe/ancestry must
reject with zero factory calls. Inject one postwrite deadline/IO failure and verify
that the outer bundle is unloadable while receipts retain the failure. Report each
actual model fit, returned complete object, attempted/committed step, nested solve,
load, source traversal and output separately. Reuse same-version passing evidence;
do not invoke old suites or real assets merely to demonstrate the new adapter.

The later production image/CPU64/factory check is a separate resource-bound literal
with an explicitly pinned real loader/runtime/device if and when ROOT dispatches it.
This design creates no such job, server connection, download or release.

## 7. Receipt and STOP

Only `deployment_design_v001.md/json` were written. All source and prior receipts
were read as text; source pins use file SHA256 only. No source AST was parsed and
no project modules, tests, factory or model were invoked. No remaining writer or
process. Explicit ALLSTOP after the companion JSON and both file pins are returned.
