# D261 / Nonzero-start PMRI and independently learned probe-matched controls

2026-10-18, user continues. Implement accepted D260/v005 in NEW native_relation_v002.
Old native_relation_v00131PASS and native_query_v00138contracts remain byte-frozen.
No data/base weights/CUDA/server/card/scientific run. All helpers routine6.1-sol/ultra.

## Responsibility and unchanged scientific graph

ROOT owns __init__.py/contracts.py/preprocessing.py/relations.py aliases, training.py,
tests/v002_fixture.py/test_fit_v002.py, canonical and Git. model helper owns model.py
and test_model_v002.py; persistence helper persistence.py/test_persistence_v002.py;
learning helper test_learning_v002.py only. Receipts under knowledge/research_hub_20261016/
native_relation_v002/{model,persistence,learning}_completion.json; scratch work/.../
native_relation_v002/{role}. Read D260 pmri_initial_learning_revision_v005.md/json,
PMRIv003 and streamed-VJPv004 as needed. No old-source edits or execution by helpers.
ROOT executes one focused bounded integrated set once all source writers STOP.

Retain target/native units, fit-only panel/q/globalY2, exact fitting pixel/count/mask
ancestry, patient-excluded relation compiler, full query+reference gradient before
one update, current-code finalization and H-only deployment. Actual held patients
are excluded from all fitted ancestors; episode query labels still train shared
weights/preprocessing and are not OOF evidence. Different patient functions/source
capture and few-patient restrictions remain. New init is an ordinary learning
correction, not a new-method claim or efficacy finding.

## Model and control definitions (model helper)

Keep public APIs from v001: RelationConfig fields width/heads/probe_width/code_width/
seed/mode; NativeRelationModel, encode/probe/direct_mean/codes_from_moments/
means_from_codes/install_codes/compiled_state/predict_mean; image/new/relation
parameter access and flags; bank-free architecture/prediction identity/state spec.
Reuse immutable v001 model as base if suitable; no global monkeypatches.

Use v002 schema virtualst.native_relation_model.v2 and one extra bank-free JSON
field learning_recipe='fanin_probe_controls_v002'. Pure prediction_state_spec and
prediction_identity_from_state must validate this exact recipe then specify NEW
registered head inventory; prediction identity includes the full v002 architecture.
If normalizing a copy to reuse v001 shape validation, never mutate caller metadata.
Override every inherited method whose module-global v001 validator would reject
v002 architecture, particularly prediction_identity()/architecture().

wR=relation_readout.weight uses ordinary fan-in Uniform[-1/sqrt(width),+1/sqrt(width)]
with finite positive norm, private recorded deterministic named seed. No zero gate
or tuned multiplier. Keep all common tensors identical across modes at the same
seed; new control modules cannot shift common random draws. A viable scheme is
immutable v001 base construction plus independent private SHA256(seed,name)-derived
streams for the nonzero readout/new control modules. Preserve caller CPU/CUDA RNG.
Record exact algorithm/stream names in source/recipe. Bias still invsoftplus(q),
ordinary direct readout remains nonzero. Null code yields exact direct output
for every weight state, while derivative normal to C0 is retained.

Candidate mode=query keeps ellD and conditional image read from v001. Modes direct
and readout use d_plus=softplus(ellD + A_D([hD,zeta(H)])); A_D is width-sized hidden
GELU MLP to scalar with nonzero final weights. zeta=[u,u²] is the SAME image-only
probe family, independently learned per arm. Compute it from the same encoded
H state when possible; no extra late encoder replay solely for a direct probe.
Expose it on an extended encoded state (subclass of v001 EncodedRelation is fine).
Probe-specific parameters freeze during direct warmup and enable jointly later;
A_D is a direct-head parameter and trains during warmup. Candidate query does not
silently acquire this extra A_D path. Instantiate deterministic modules consistently
across modes, but declare inactive/extra head capacity; do not claim equal active
parameter count or identical final learned features.

Readout control uses A_R([hD,zeta,r])-A_R([hD,zeta,0]) as a width-vector, then the
same nonzero wR and softplus of ellD_plus. Codes alter output mapping only, never
token selection. Query mode retains Read_R(h0+UR*r,T)-Read_R(h0,T). Mean sequential
ONLINE over complete branch native means, no code/logit averaging or zero-code
detach/branch masking. New pure state spec covers A_D and expanded A_R shapes.
Direct mode requires empty bank; conditional modes require exact ordered fitted
patient axis. Inherited compiled guards/owned state remain as in v001.

## Trainer (ROOT)

New training.py reuses/copies frozen v001 finite engine with NEW model class and
v002 report schema; never mutate v001 globals. Warmup direct-only R(d)/globalY2,
freeze selected image and relation-only/probe parameters including nonzero wR.
Joint beta_j=1-(j+1)/(Tjoint+1); terminal beta0. For query/readout use episode R(m)
+beta R(d); for direct control m=d_plus so use (1+beta)R(d_plus) in joint/terminal.
Same patient denominators/full accumulation, regularizer once, clip once, AdamW
decay0 + explicit L2, snapshots/rollback. Same-state moment leaves/recomputed
small Phi graphs/reference VJP and final code compiler. No raw query RNA forward.
Codes/weights must commit jointly; no complete predictor on finalizer deadline.
Record learning recipe, initialization and active/inactive control paths/costs.

## Persistence (helper)

Same save_h_only/load_h_only signatures and bounded source-bound JSON+NPZ_STORED.
New top schema virtualst.native_relation.h_only.v002; new exact model type/schema
and pure v002 state spec. Source closure binds NEW7planned files plus full frozen
native_relation_v0017files/native_query_v0018files/virtualstroot (23sourcefiles).
Reuse immutable generic ZIP/NPY guards. Validate learning_recipe/new adapter shapes,
compiled code/model binding and exact fitted patient axes before factory. Factory
base fingerprint, selected image then HEAD-ONLY state copy, install current codes;
never copy frozen base. No target/moment/rawimage/optimizer/cache/factory objects.
One fresh-process new-H check; focus on changed recipe/shape/type/closure, reuse
old component guard evidence instead of re-running an unrelated full old suite.

## Check frontier

Model: common initial tensors/private RNG, nonzero wR/exact null fallback with
live derivative, probe-matched direct gradient, output-only no conditional image
read, exact v2 state inventory/identity/compiled guards/gene order.
Learning: precise integer-law algebra and zero-v-nonzero readout derivative,
ACTUAL new model C0 Jacobian versus frozen v001, no detach at zero. No broad toy
efficacy/seed/rank search. A continuous-randomness theorem is not a finite guarantee.
ROOT: independent dense-v-streamed full gradient in all3modes, including direct
(1+beta) weighting, one finite query fit/compile/export/newH roundtrip and finalizer
failure. Shapes and source bytepins checked against final settled source. These
are computational contracts only; real validation stays grouped after maturation.
