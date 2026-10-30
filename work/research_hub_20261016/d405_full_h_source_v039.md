# D405 full-information model adapter and complete finite learning

Status UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION. The two new
Python modules implement the full197 input adapter, complete Walsh initializer
and learner, and a distinct native/covariance-PGF reference with its actual
shared warm initializer. They do not instantiate the old response/calibration
operation. Parked/original modules and all frozen Walsh/GMM/audit/recovery
sources were read only and remain unchanged. Author verification was AST
parsing only: no source imports, raw token/weight/model loads, forwards, fits,
new images, extraction, install/download/server or Git action occurred.
Runtime correctness/resources and useful scientific gain remain unverified.

## Actual input and exact alias binding

FullHField requires a canonical full native universe, finite CPU float64 pixel
positions and an explicit raw provider. It has NO .features pooled-descriptor
facade. The five mandatory roles are local/context [n,197,768] float32,
weights [n,196] float64, geometry [n,2] float64 and RGB [n,6] float64. Weights
are H-only nonnegative positive-mass patch weights; geometry's valid-fraction
channel lies in [0,1]. Array layout is CLS plus14x14 row-major patches.

TensorRoleProvider is explicitly CONSTRUCTED_TENSORS_ONLY and rejected by
default unless FullHConfig.allow_constructed=True. It cannot claim real image
admission. AliasRoleProvider is a different type, restricted to existing F
A1/B1/C1/D1; it uses the exact recovery mapping, checks every target member
size/SHA/shape/dtype/contiguous row coverage and prefix/recipe lineage, and
rejects missing/changed physical bytes, reparse escapes and remapping. It
requires the audited original ordered ID hash for each F case. No fallback to
another cache, pooled768, partial B-D data, restoration or extraction exists.

full_field_from_recovery explicitly verifies the supplied recovery/audit JSON
pins and raw NPZ pin, then reads ONLY audited spot_ids/pixel_xy from that NPZ.
It does not read its pooled embeddings. Actual image inputs come from all five
197-role providers. The field binds all raw role hashes/layouts, positions,
support order and full recipe. FullTrainingField.align_counts performs an
exact spot+symbol left join, preserving every H node; missing rows/genes remain
NaN/false, while observed zeros remain true. FullPartitionContract binds the
actual source-exclusive fitting subset and full recipe identity. Real F uses
HER2ST_2021_A/B/C/D, never the shared catalogue ID. Full raw H, count-mask/value
and count-ancestry signatures are checked at fitting boundaries.

No real role arrays or original14 weights were loaded by this author. The
recovery evidence established retained-byte availability in its separate
immutable audit; this source does not silently reopen those arrays or held H.

## Original14 frontend before ANY reduction or normalization

The existing reviewed OriginalKaikoTail architecture is reused directly.
Caller must inject all14 original block11/norm parameter tensors and an
OriginalTailProvenance whose pure-tensor identity equals the fixed original
initial-tail identity. Random/fake14 or RNA-adapted role weights are rejected.
This task supplies no fabricated original state and opens no weight file.

Both complete local197 and complete context197 are passed through the SAME
original tail and final norm. context_policy is explicitly shared_tail; the
old role_features helper's frozen-prefix-CLS shortcut is NOT used. Local CLS
participates in self-attention; all196 late patches enter H-weighted mean and
standard deviation. Context uses the late CLS after all197 context tokens.
The derived vector is exactly2312 channels:

    local late weighted mean768 + std768 + context late CLS768
      + geometry2 + local normalized RGB means3 + context RGB means3.

Variance uses the declared positive std_epsilon1e-12. Raw prefixes are NEVER
fitting-rescaled before the original tail. Source-equal mean/variance scaler
statistics are fitted on INITIAL-tail derived2312 H vectors using only fitting
sources/all their H supports, frozen thereafter, and saved with exact raw
signatures. A learned bounded-parameter2312->768 tanh projection is followed by
the actual shared whole-H local16 attention and exact all-key block-softmax
context. This is a learned bottleneck AFTER consuming full raw information,
not replacement by unrelated pooled768. Compression is not mathematical
sufficiency. All native context is evaluated before output-ID slicing.

The original tail is trainable by default. Local/context tail, weighted
moments, projection and whole-H context remain in the objective's autograd
path. Non-reentrant checkpointing recomputes tail activations using unchanged
raw batches/current parameters; it does not detach the tail. No feature graph
or trainable-tail output cache persists across optimizer changes. Tail updates
are projected in a declared box AROUND ORIGINAL parameters (default delta.1),
preserving original initialization; other frontend parameters have bound8.
Frozen-tail policy is explicit and shared across references if selected.

## CPU masters and optional functional CUDA tail

Default is CPU throughout, with float32 tail/projection/context and float64
moments/scaler/native body. Explicit device=cuda:0 keeps EVERY trainable master
parameter on CPU. Each field forward creates differentiable float32 CUDA copies
of the original-tail parameters/buffers, shared only across its native chunks,
uses torch.func.functional_call on the actual OriginalKaikoTail, and returns
CPU2312 vectors. CPU-master gradients traverse the copies. No CUDA parameter
graph is retained across field forward/backward or fitting updates. There is
no AMP, fp16, backend switch or silent CPU fallback. An unavailable explicitly
selected device raises SOURCE_GAP. Other mixed-device policies are rejected.

Unit batch/checkpoint/device/backend are saved choices; default batch1 is a
finite source policy, not measured RAM admission. Checkpointing still retains
CPU raw inputs required for backward, complete whole-H context and model state.
Work records requested tail-role rows including recomputation, forward/batch
counts and functional/input transfer bytes. These are not empirical RSS or a
16GB host/8GB GPU guarantee. Optional CUDA code was not run in this author pass.

## Complete preferred Walsh operation, not a seeded substitute

make_shared_front verifies original14, fits initial full-H normalization and
stores a fingerprint of ALL initial frontend tensors, scaler/config/raw recipe
and original ancestry. Every clone verifies that fingerprint plus exact raw/RNA
training signatures. Mutable shared fronts cannot masquerade as common starts.

make_full_walsh_warm actually performs same-weight source-equal fullA/N>=3
factorial moments, saved finite contractions, rank/gap/positivity/reconstruction
admission, and finite P<=3 exact cube reconstruction with SPIN conversion/bounds
and recorded functional projection displacement. The frozen pure factorial_row,
saved_contractions, recover_spectral and reconstruct_cube are reused. Its
legacy factorial_moments wrapper assumes pooled .features signatures, so a new
typed accumulator keeps the SAME arithmetic/weights and FULL raw signatures;
no dummy field or monkeypatch hides real inputs.

After admission, actual finite H conditional updates adapt the full frontend
and prior with U/v FIXED. Native B uses the actual GN/simultaneous box-QP
helper with H fixed; total-map warm updates use the native objective without
a stale d cache. Rank/gap/cube/cap failures retain the ACTUAL original seeded
model and preserve their reason. Warm step budgets/work/RNA consumption and
projection records are saved. This is an initializer, not latent identity.

paired_full_flat_warm copies ALL learned shared frontend, scalers, original14,
Walsh LOW/native/total and basis tensors, adding only zero HIGH blocks. The
complete initializer work is charged to both arms. fit_full_walsh_from_warm
checks its full state/partition/raw/count signature and actually continues the
same exact conditional EM/native/degree-L2 objective, finite joint projected
backtracking and native GN/QP visits. fit_full_walsh composes both stages.
Full-H/tail gradients are used in warm and joint steps. Post-warm alpha0 is
explicitly WARMSTART_ONLY_TEACHING when auxiliary information was consumed.

The finite Walsh statistical body and original weights/masks/source means are
unchanged from the frozen all-LOW/HIGH law. No old response, profiled stock or
calibration solver is instantiated. The full raw frontend replaces the input
seam, not the scientific count/native law.

## Distinct native/PGF reference with actual shared RNA warm

FullPGFPredictor is a separate positive native A*f head on the SAME complete
frontend. make_full_pgf_warm actually executes FitSpec.initializer_steps on
the original identity-PGF/native objective, with source-private C/f and native
head fitting, then bounded native-head NNLS. It saves learned frontend/A plus
private C and frozen RNA-independent probe bank in a TRAINING-ONLY warm bundle.
Its complete signature includes actual raw/RNA ancestors and C/front/A/bank.

Full/diagonal/identity covariance-PGF continuations restore the SAME bundle,
recompute fitting-only precision from targets, and continue the existing
distinct weighted objective/native-head solver. Source-private C, weighting
and probes do not enter query. FitSpec.gradient_cap is honored as ONE common
float64 gradient norm/factor across all active parameters, including CPU-master
tail; norm/factor are recorded. OverlapFitSpec has no such cap and remains
uncapped. Initializer budget is preserved in the warm record, not silently
ignored by a new full-input entry point.

Native loss continued from a PGF warm is WARMSTART_ONLY_TEACHING. A SEPARATE
clean fit_full_native path starts from shared H-only normalized original front
and fitting native count means, with NO PGF warm/targets/head; it is labelled
CLEAN_NATIVE_NO_PGF_WARM. Changing the final weight to zero cannot erase earlier
RNA teaching. All common/initializer/continued work remains charged; no ranking
or equal-resource claim follows merely from shared input availability.

## Scoped H caching, state and new-H query

Only native B GN and native A NNLS may enter fixed_H_cache: H/prior/total are
fixed there, so detached full current f/prior/d can be reused without another
tail evaluation per gene/trial. Native coefficients and actual penalties are
still recomputed. Guard keys include all non-native parameter versions, ALL
buffers/scalers, configs/recipe/scaler ancestry, raw-provider metadata/tensor
versions and actual positions/IDs. Mutation rejects stale cache use. External
file immutability is verified at fit boundaries; per-trial guards do not rehash
1.4GB. Cache is always cleared on exit. Total/H/joint updates run uncached.

The NEW strict d405.full197.predictor.v039 artifact retains original14 tensors
and original ancestry, learned tail/projection/context/body, actual full raw
recipe/hash, scaler identities/statistics, numeric policy, full panel/Walsh
degree contract and fitting ancestry. It excludes raw banks/providers/reference
paths, counts, masks, source-private C/weighting/posteriors and optimizer state.
Original material metadata may retain its base provenance strings; no training
bank path is used as a query dependency. Reload revalidates original14 identity,
learned tail delta/other bounds, tensor/buffer closure and frontend computation
contract. save_prediction is explicit caller-invoked immutable publication;
load_prediction uses weights_only=True. No save/load ran here.

New query MUST supply a real FullHField/provider with the same full raw recipe,
not a pooled array, target RNA, library total or private source input. File
provider scope is currently F-only; held input admission requires a separate
explicit extension and never happens automatically. Missing prefixes block
query; no extraction/fallback is triggered. The actual original14 material and
resource behavior must be checked by root before runtime completeness/admission
is claimed. Source existence or a future software pass does not establish
scalar cancellation, source transport, latent identity or real >=20% utility.
