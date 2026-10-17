# Fused native v001 interfaces

2026-10-18 / D234 / METHOD V014. Four NEW fused_native_v001 prefixes only. Root V011 owns
canonical/Git/server/actual payload/card/release. METHOD constructed inputs only.
No modification to previous source, cards, scientific outcomes or common indexes.

## Cases and reference bank

`AtomicCase(case_id, patient_id, features, row, col, weight, n_supports,
targets=None, observed=None, support_ids=None, *, feature_identity='declared',
measurement_id=None, derived_observation=False)` lives in contracts.py.
features is floating Torch[J,D] (graph preserved); row/col are int64 COO indices,
weight finite nonnegative floating[E], W fixed (no weight gradient), N positive.
Feature, weight and target float32/float64 dtypes may differ on the same device;
aggregate casts W weights to the field dtype, without detaching query features.
Each row has positive mass. Targets/mask are jointly present or absent, observed
counts finite nonnegative integer-valued, missing exactly NaN/False, zeros observed.
Strict case/patient/support IDs. measurement_id defaults to case_id as an explicit
caller declaration; known duplicate measurement origins/derived aggregations must
be rejected by training/joint validation. `without_truth()` returns a fresh
H-only case preserving features graph. `aggregate(values)` computes W@values with
Torch index_add, preserving gradients; `row_mass` is the W row sum.
`validate_cases(cases, require_truth=False)` checks common D/device/dtype/gene
width, unique case/measurement IDs and no derived joint-factor observations.

`ReferenceBank.from_cases(cases,gene_ids,*,epsilon=1e-6)` lives in reference.py.
It is fitted only within the supplied boundary. Support keys are W*h/row_mass;
gene scales are patient-equal observed means of Y/row_mass, floored at epsilon.
Molecular values are dimensionless centered ratios Y/(row_mass*gene_scale)-1,
zeros for missing plus an explicit value_mask. No incompatible raw-count average.
Persist `base_keys`, `values`, `value_mask`, `gene_scale`, row `patient_ids`,
`case_ids`, ordered gene_ids, feature identities and fitted case/patient IDs.
Bank tensors are detached owned copies; current learned key projections are
recomputed by model from base_keys every query. `allowed(exclude_patient)` returns
a bool row mask; exclusion applies to the WHOLE patient/alias group.
`view(exclude_patient=None)` returns a BankView with base_keys/values/value_mask/
gene_scale and effective fit case/patient IDs, containing ONLY allowed rows.
For known fitting patients, from_cases precomputes separate patient-excluded
transforms/values FROM allowed cases, not merely masking rows normalized with
the excluded patient's RNA. For new patients the final default fit-only view is
used. `state_dict()` returns safe Tensor dictionary; `from_state(metadata,state)`
reconstructs owned copies for persistence. ReferenceBank metadata contains no
model-projected current keys and no query-derived calibration.
`metadata()` and `identity` are stable finite canonical JSON/digests.
Constructor accepts the above state explicitly to support safe persistence.

## Model and point prediction

`FusionModel(input_dim,gene_ids,hidden=32,shared_rank=8,latent_dim=2,seed=20261017,
*,loading_cap=1.,loading_init=.01,reference_cap=2.,dtype=torch.float64,
reference_quality_features=('max_cosine','normalized_entropy'))` in model.py.
Its `config()` returns JSON constructor configuration (dtype as name), no tensors.
`Fields` dataclass has `m`, `L`, `gate`, `reference_contribution`,
`reference_loading_contribution`; iteration yields m,L.
`fields(case,bank=None,*,exclude_patient=None,reference_enabled=True)` returns
atomic m[J,G]>0 and bounded L[J,G,q]. During any query, exclusion defaults to
case.patient_id. If reference disabled/missing/no allowed bank rows, use EXACT
same no-reference path in both m and L, without touching bank in disabled branch.
All reference effects share the explicit gate; no ungated reference loading or
residual. Bound total L with loading_cap*tanh; nonzero seeded final loading
weights AND biases initialize enabled joint model. loading_init=0 is explicit
zero-loading comparator. No targets/observed/posterior accessed by fields.
The gate consumes H hidden features and CURRENT allowed-bank projected-key
maximum cosine plus softmax entropy divided by log(M), with entropy exactly zero
for M=1. Quality is computed after whole-patient exclusion; it contains no query
RNA. The fixed quality-name tuple accepts its exact JSON list on reconstruction.
Learned coefficients may respond to compatibility; there is no calibrated OOD
detection claim. Saved `reference_enabled` is ANDed with the call flag before
bank access. `joint_training_enabled` records whether gamma>0 during fitting;
its constructor default is False, and it does not establish distributional utility.
`predict_mean(case,bank=None,*,exclude_patient=None,reference_enabled=True)`
returns W*m exactly, without sampling/RNA/q. Query features are never detached.
`initialize_mean(gene_means,*,epsilon=.01)` sets the SAME initial atomic count
mean q=fit-only patient-equal rate means+.01 across all arms, by zeroing shared/
gene-residual/reference-mean output factors and setting inverse-softplus bias.
It does NOT zero the seeded final loading heads. Returned init metadata records
fitting-boundary scales/initialization-only epsilon, with FP64 roundoff disclosed.
`sample_counts(case,bank=None,*,n_samples=1,generator=None,reference_enabled=True)`
is separate model-generated Z/conditional-Poisson simulation, not measured truth.
`regularization(fields,*,residual=0.,reference=0.,adapter=0.,loadings=0.)` returns
declared scalar penalties; reference penalty acts on actual gated contribution.

## Posterior and analytic auxiliary

Parent implements `DiagonalPosterior(latent_dim,*,logsd_min=-3.,logsd_max=1.,location_cap=5.,
dtype=torch.float64,device='cpu')` in joint.py; `parameters_values()` returns a,s,
free per-TRAINING-case parameters only. No amortized RNA network. q starts prior
a=0,s=1. Tensor `.location` and `.logsd` properties give bounded a and log SD.
`jensen_elbo_bound(case,m,L,location,logsd,*,gene_chunk=32)` returns scalar SUM-observed
further-Jensen lower bound on ELBO, minus one Gaussian KL. Explicitly NOT exact
marginal likelihood. Zero-weight edges are excluded from logsumexp; all-missing
case contributes -KL. Reject derived counts. Exact geometric and q-rate formulas
follow the completed root fusion_theory_v001.md derivation.
`prior_covariance(case,m,L)` returns tiny-example dense covariance only under a
strict max_entries bound; normal training never materializes quadratic covariance.

## Training and grouped control selection

`Control(gamma=0.,residual=1e-3,reference=1e-3,adapter=1e-3,loadings=1e-3,
reference_enabled=True,reference_dropout=.2)` frozen dataclass in training.py.
gamma is fixed WITHIN each candidate and selected by other-fitting-patient risk,
not a free scalar allowed to trivially collapse the auxiliary loss. Joint-enabled
candidate has loading_init=.01 (recorded); gamma0 makes no fitted-law claim.
`fit_model(cases,gene_ids,control,*,model_kwargs=None,max_steps=32,seconds=30.,
lr=.01,seed=20261017)` returns `FitResult(model,bank,report)`; posterior/optimizer
stay training-only and are not members of model/bank/deployment state. Return
latest finite accepted model/q/optimizer state on cap/failure, with separate
optimizer attempts/executed/committed and actual time/objective/gradient history.
The post-step verification objective is followed by a fresh deadline check.
If that pass crosses the cap, restore model, all q and optimizer state, retain
attempt/executed counts, leave committed unchanged and return time_cap with
cap_phase='post_step_objective; proposal_rolled_back'. No fresh expired diagnostic
forward is started.
Model/q state rollback cannot roll back costs. Inputs with h gradients remain
connected; frozen-feature first micro is narrower than pixel adaptation.

`patient_mse(model,cases,bank,*,reference_enabled=True)` aggregates squared error
over all observed entries within each patient, then equal mean over patients.
No patient with zero observed entries is silently scored/dropped. `fit_model`
uses that same direct term. Auxiliary sums complete case bounds within each
patient, divides by that patient's POOLED observed-entry count n_p, THEN averages
patients. KL is once per slide, not per gene/chunk or normalized separately by
case. Raw bound/KL and this normalization are reported explicitly.

`select_and_refit(cases,gene_ids,controls,*,model_kwargs=None,max_steps=32,
seconds_per_fit=30.,total_seconds=300.,lr=.01,seed=20261017,
boundary_builder=None,max_controls=8)` -> `SelectionResult(model,bank,report)`.
LOPO folds use full patient IDs. Every control/fold calls boundary_builder on ONLY
inner training cases; default uses FIXED caller panel and records no panel learning.
Custom callback signature `boundary_builder(inner_cases,requested_gene_ids)` ->
`(prepared_inner_cases, prepared_gene_ids, transform_query, boundary_metadata)`;
transform_query takes an H-only case and must return an H-only case aligned to
the learned feature transform; validation Y may only be sliced/reordered for
scoring by the returned gene IDs, never supplied to preprocessing fitting or
prediction. For simplicity callback may change gene panel/feature transforms only
if metadata records fitted_case_ids/patient_ids exactly matching inner boundary.
Final refit calls builder again on all fitting patients, rebuilds its bank, and
returns the saved final gene coordinate system. Charge ALL inner/final fits,
attempt/executed/committed updates and measured time. Small explicit list only,
deterministic earliest-index tie break; no final scientific confirmation claim.

## Persistence and evidence

Parent persistence.py exposes `save_h_only(model,bank,directory,*,ancestry=None)`
and `load_h_only(directory,*,device='cpu',dtype=None)` -> `(model,bank,metadata)`.
NEW JSON + bounded NPZ_STORED format, no pickle, q/optimizer/targets absent.
The exclusive NEW directory contains exactly `metadata.json` and `state.npz`.
save_h_only returns the metadata dictionary. Top-level keys are schema, config,
config_sha256, bank, flags, expected_feature_identity, conventions, source_pins,
ancestry, arrays and archive. Ancestry is bounded plain JSON data and cannot run
callbacks. Source compatibility requires exact bytes/SHA256 for the fixed seven
package files: __init__.py, contracts.py, reference.py, model.py, joint.py,
training.py and persistence.py. These are integrity/compatibility pins, not an
authenticity signature or a trainer checkpoint.
Persist exact model config/state, normalized bank/base keys/transforms/panel,
feature/support convention, current source/config ancestry and file/member hashes.
New H-only input reload prediction roundtrip is required. Joint/generated samples
do not establish utility or measured cell-level truth.
Saved reference/joint flags and expected_feature_identity are explicit metadata.
Export requires a nonempty expected_feature_identity equal to the bank's single
declared feature recipe; an unfitted constructor must receive that declaration
from its caller before export.
Original bank dtypes must survive its metadata identity check; an optional model
dtype cast does not rewrite those bank identities. Loading returns an eval model.
Arbitrary boundary_builder/transform_query callbacks are not serialized. Callers
must supply the declared H recipe or reconstruct their lawful learned transform
separately; source/config ancestry cannot execute a transform or restore a trainer.
Metadata is bounded to 2 MiB, archive to 256 MiB, members to 256, NPY header to
16 KiB and total tensor elements to 32 million. The 64-patient/20-million excluded
transform limit also applies. Only declared numeric dtypes and C-order NPY1/2
payloads are accepted. Config dimensions are bounded before constructing a model
(input 8192, genes 4096, hidden 1024, rank 256, latent 32 maxima), subject to the
tighter total-element/archive limits. Loading rejects symlink/reparse paths,
duplicate/extra/traversal/compressed/encrypted members and unsupported headers;
all member headers precede payload allocation, and finite/hash/semantic checks
precede Torch deployment construction. No state may silently re-enable reference
or imply useful joint prediction merely from its saved training flag.
