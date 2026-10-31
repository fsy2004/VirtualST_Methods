# D405 full-information model adapter and complete finite learning

Status UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION. The two new
Python modules implement the full197 input adapter, complete Walsh initializer
and learner, and a distinct native/covariance-PGF reference with its actual
shared warm initializer. They do not instantiate the old response/calibration
operation. Parked/original modules and all frozen Walsh/GMM/audit/recovery
sources were read only during initial adapter construction. A later explicitly
authorized single-file assembly repair is recorded below. Author verification was AST
parsing only: no source imports, raw token/weight/model loads, forwards, fits,
new images, extraction, install/download/server or Git action occurred.
Runtime correctness/resources and useful scientific gain remain unverified.

The previously tested fullH30 and bounded actual-image probe are preserved at
Git `1b19acfc61747d2b844f9547d50af0aed9c8bf40`. Current full-panel learning
changes below have only AST evidence from this author. The full197 model/input
module itself is unchanged; no preserved test is silently promoted to the new
probe/solver/ridge behavior.

## Subsequent full-panel column-assembly repair

Exact executed sources and actual failed receipts are preserved at Git
`0971abe4de96b485661525b62f5a2850683694a9`. Qualification run01 exited before
any frontend/model optimization at its repeated absolute5GiB RAM gate;
its stale RUNNING progress cannot override terminal supervisor/failure records.
The separate H-only actual952-by13538 resource probe completed forward at
21.078s, failed to finish backward under its intended240s budget, and was
terminated by root at497.47s. Its observed approximately3.017GB peak is PARTIAL
failed-resource evidence, not an upper bound for fitting. No new RAM admission
threshold or retry qualification is inferred from it.

One specifically authorized edit changes ONLY native_from_maps column assembly
in d405_overlap_model_v039.py: concatenate auxiliary/native blocks, compute the
inverse original-panel column order, then index_select once. The old G individual
target[:,j] views followed by stack could induce G dense N-by-G SelectBackward
scatters. The new tensor assembly/backward is O(NG), plus O(G log G) temporary
index sorting, preserving every original column. It adds no registered buffer,
schema, parameter, normalization or data change. Forward/gradient equivalence
and actual fullG backward require independent root checks; author ran AST only.
New body SHA is
`02dbebd9c23fc676d52e20dcc9a98d73551341d2989f94357f4c6b1c26dfa93a`.
Historical checks at old body SHA are not current-byte evidence. Root's next
resource probe uses an external owned supervisor; source/runner/core elsewhere
remain frozen and original run01/card are untouched.

## Current full-panel closure (no reduction to128)

The fixed original panel is never shortened by these APIs. The motivating
F-only header intersection has13538 symbols, with about91 million pairs;
this is header metadata, not RNA-mean gene selection. Bounded probe count does
not bound the number of native outputs or remove gene/mask rows.

`d405_full_native_solver_v039.py` supplies FullFitSpec and FullWalshFitSpec.
Both default to native_solver=legacy for compatibility; native_solver=batched
explicitly activates the new solvers. Block defaults are gene64, row128 and
native_qp_steps64; these are finite source defaults, not a frozen scientific
hyperparameter selection/resource admission. Protocol ownership chooses actual
penalties, budgets and modes before real execution.

For small candidate probe families, probe_recipe=auto returns the EXACT legacy
bank dictionary. When family count exceeds the declared legacy enumeration cap,
it uses the versioned rank_unrank_v1 recipe, never enumerating all pairs or
triples. The fixed ordered panel hash and seed choose an offset/coprime modular
stride; at most1024 coprime-search attempts, then declared stride1 fallback.
Unique bounded ranks are mapped to lexicographic combinations by integer
binary-search unranking in O(degree*log G) per probe. Bandwidths retain the
original ID-hash grid. Bank recipe/ranks/seed/panel hash are saved and checked
on restoration. It receives no counts/masks or expression ranks; temporal
`selected_before_count_values` is an algorithmic input-independence flag, not
a pristine-data claim about historically adaptive F.

Batched native B caches the actual full-H prior once while H is fixed. All B
genes are visited in blocks. Exact weighted residual/Jacobian/Gram arithmetic
uses row_block by gene_block by D temporary tensors and each original source
weight1/(S*ALL observed native entries in source). Per-gene damped box QPs use
simultaneous scalar-step projected iterations; native original Fg is evaluated
for each proposed gene, with independent Armijo acceptance. No Python loop
per gene calls full-H/full-panel F. The global identity F=constant+sum_g Fg is
tracked, followed by TWO actual full-composite evaluations and full rollback
on nonfinite/increased F or a separability discrepancy. Gene/mask/endpoint
weights are unchanged. Retry/QP/KKT/stall/bound work is reported per block.

Batched native A forms each gene's exact masked Hessian/rhs using the same
cached full f and original source-entry weights. Simultaneous scalar-step
projected NNLS updates are monotone per original gene quadratic; the solver
has no cyclic Python axis/gene-coordinate loops. Fixed QP budgets report actual
projected KKT and approximate stationarity separately from exhaustion/rejection.
Two full-F evaluations validate the complete candidate and roll back all A on
failure. A PGF teacher is constant in this block, so its original loss is
retained through that full objective. No convergence certificate is invented.

The PGF/native A ridge is now EXPLICITLY separable from encoder ridge:
native_A_penalty=None and encoder_penalty=None recover legacy predictor_penalty.
native_A_normalization=per_output divides ONLY A's effective lambda by original
full G. Defaults none preserve the old law. Objective AND legacy/batched native
Hessian use that SAME effective lambda; the old ridge is not accidentally
retained in one solver. Encoder/total/tail penalty remains independently set.
Custom objectives build data/private losses with zero legacy predictor ridge
then add the actual new H/A metric, avoiding subtractive gradient cancellation.
Walsh native_coef_normalization=per_output similarly divides its constant,
singleton and HIGH B penalties by full G in BOTH objective and solvers; all
other degree penalties remain unchanged. This scalar normalization preserves
signed-bit-permutation invariance. No numeric penalty choice is frozen here.

For B dimension D, per-block accumulation costs O(N*K*Gblock*D+N*Gblock*D^2),
plus eigendecompositions/finite QP matrix-vector work and original-Fg trials;
memory includes row_block*Gblock*D plus Gblock*D^2 and K*Gblock float64 values.
A costs O(N*G*K^2) accumulation with Gblock*K^2 Hessians, row_block*Gblock and
row_block*K buffers, plus finite Gblock*K^2 iteration work. All original counts
and existing full-H caches/model state remain additional. No16GB/8GB guarantee
or scientific success follows from these arithmetic bounds.

`init_policy=native_first_moment_seed` (or make_full_walsh_seeded) is a REAL clean
same-architecture native initialization: native A composition/total and B first
moments plus declared RNG only. It never calls factorial moments, spectral/cube
admission or H-conditional teacher warm, and is NOT an engineered spectral
failure. Continuing it with alpha0 is labelled
CLEAN_NATIVE_NO_CONDITIONAL_OR_SPECTRAL_TEACHING. The complete spectral path
and its WARMSTART_ONLY_TEACHING semantics remain separately available. This
removal does not alter the input universe, state family, native endpoint or
mainline-selection status.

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
