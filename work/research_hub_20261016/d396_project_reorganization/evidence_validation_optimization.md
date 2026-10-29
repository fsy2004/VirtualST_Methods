# D396 evidence-admission computation reconstruction

2026-10-29. AUTHORED_UNEXECUTED. This scope edits only evidence.py/encoder.py,
adds this record and check_evidence_validation.py. No scientific import, checker,
array/weight/image/count read, fit or resource execution occurred. Existing
qualification_run01 remains an ended finite resource-pricing failure, with its
four completed3-update learners, saved/reloaded H-only queries and no H truth.
Root-supplied timing/RSS/GPU figures motivate this reconstruction; this source
does not claim an observed speedup or a new qualification pass.

## Responsible operation and replacement

`ImageEvidenceEncoder.forward` calls `scene.validate()` on every complete encode,
including F/Q anchor refresh/replay and postupdate objectives. The old
`SceneEvidence.validate` runs isfinite over both complete stored views and checks
invalid-token zero storage every call. F4 views occupy about1.38GB in the current
retained778-wide representation. Those immutable-input traversals are distinct
from necessary encoder/anchor replay and repeat despite the constructors owning
detached cloned tensor storage. This is an identified source operation, not a
claim that every elapsed second comes from validation.

All dataclass/persistence fields are unchanged. A module-private weak-reference
admission registry stores only structural/tensor metadata, never tensor payloads,
and releases an entry with its owner. The owner key is actual Python object
identity, not scene_id/source digest supplied by a caller. An RLock serializes
admission/guard comparisons. The registry is process-local; a copied/unpickled or
explicitly reconstructed new object must establish its own full validation.

SceneGeometry, NativePrefixAux and SceneEvidence constructors still perform
complete initial numerical validation. Every existing finite/mask/zero/prefix,
graph/degree/unit-mass/geometry/assay-source-kind requirement remains. On unchanged
reuse, `.validate()` compares object/nested object identity and every dataclass
field against the admitted snapshot. Each tensor guard includes:

- Tensor identity and ordinary `_version`, requires_grad, dtype/device/layout;
- shape/stride/storage offset, tensor/storage data pointers, storage nbytes and
  underlying storage identity, conjugate/negative view flags;
- sparse COO parent version/coalesced/nnz plus indices/value storage/version
  metadata without iterating sparse numeric entries.

The guard visits a fixed small number of tensor descriptors and immutable
metadata tuples, independent of the number of stored prefix values. It does not
copy/scan prefixes, fit target statistics, omit a view or change observations.
The same fast guard checks nested geometry, identity, limits and exact auxiliary
objects, so mutating those cannot preserve a stale scene admission.

Any observed in-place operation, storage/shape/stride change, requires_grad
change, tensor or nested-object rebinding, or metadata change rejects the same
owner permanently. Even an in-place add0 that leaves numerical values equal is
rejected through its version counter. `.validate(full=True)` performs explicit
complete revalidation of an unchanged owner and rejects observed mutations
instead of re-admitting them. Intentional new data requires normal constructor or
dataclasses.replace, which makes fresh owned clones and validates them fully.
Full revalidation also checks nested geometry/auxiliary numeric contents.

Owned clones and generated prefix positions are created with inference_mode
disabled locally so version counters remain available even when the caller
constructs evidence during inference_mode. Source caller arrays cannot alias the
owned storage. Sparse capture remains cloned/coalesced and fully validated.

This is a cooperative PyTorch ownership contract. Hostile `.data`, direct raw
storage/NumPy/foreign-pointer writes that bypass PyTorch version counters, private
registry tampering, and concurrent writes racing compute are unsupported. The
guard is not a content hash or an adversarial sandbox. Loading source integrity
still comes from the existing actual source/member hash admission; initial numeric
validation is never replaced by those identity labels. A before/after version
snapshot catches supported mutations during full validation, but simultaneous
mutation while kernels use an already checked tensor is outside this API.

Encoder.forward keeps calling scene.validate and now records
evidence_guard_checks/evidence_full_validations in its existing work dictionary.
No model parameter/state schema, numerical expression, ordered token input,
full scene graph/context, anchor or gradient is removed. Existing preflight
work/staging checks and post-encoder finite checks remain.

## Identical batch48 computational proposal

For two retained197x778 float32 views, current preflight prices three staged
feature buffers. At batch48 that is exactly
`3 * 48 * 2 * 197 * 778 * 4 = 176562432 bytes` (~168.38MiB), below the unchanged
268435456-byte staging cap. Thus48 is source-admissible for this fixed input
shape without dropping a token/view/auxiliary channel. Scene totals/full-domain
operations still occur after concatenating every chunk; checkpoint replays all
chunks, and all trainable-parameter gradient paths remain.

The root may prospectively choose48 uniformly across all four families before
outcomes. This owner does not alter controller/resource/prospective chunk policy.
Existing actual batch8 low GPU peaks suggest headroom but do not prove batch48
forward/backward/export feasibility or a timing benefit. GPU activations/SDPA,
checkpoint replay and fitting wrappers require the next single concentrated
qualification. Larger chunks can change floating-point summation/dispatch
rounding; mathematical input/gradient preservation is tested at a meaningful
small interface, and existing numerical tolerances are not weakened.

## Authored behavioral evidence

`check_evidence_validation.run_check()` is authored only. Tiny invented evidence
checks full initial validation of BOTH197-token views, zero extra value scans on
guarded reuse, explicit full rescans, source-buffer clone isolation, invalid
initial input rejection, and12 independent mutation/rebind cases. It verifies
that full=True cannot readmit mutated input, and that inference-mode construction
retains effective version guards. Separate E1 sparse COO public index/value view
mutation checks preserve source-measure admission as well. An actual tiny checkpointed encoder compares
guarded reuse versus explicit full validation and chunks1 versus3, including
complete output and parameter covectors. It does not use real arrays or weights.

The checker awaits root source freeze/integration. No PASS or measured speedup is
asserted. Any later failure remains associated with its actual source revision;
this reconstruction does not erase the ended qualifier or relax its6h/72h prices,
200/600update budgets, original-tail identity, G128/F4H4, controls or once-only H
truth boundary.
