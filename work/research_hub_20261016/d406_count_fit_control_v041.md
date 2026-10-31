# Count bounded finite control V041

Status: SOURCE_CONSTRUCTION_AND_INVENTED_CHECK_ONLY. Both whole scientific goals
remain ACTIVE_UNPROVEN. Actual action3997569d2c0c403e0dec69fde21b9b4ab54e7ca24437bbbb130c34d1926586d3,
root01a19081-3bfd-7892-8b14-23aafb13e512 epoch2. No real-array/model/original14
read, numerical real fit, held outcome, install, download or server operation.
No fitting-only5400s admission is implied. Seven parked items remain untouched.

## Changed operation and stable shared API

`d406_fit_control_v041.FitControl(*, deadline=None, memory_limit_bytes=None,
min_available_bytes=None, memory_sample=None, cancel=None, checkpoint_path=None,
identity=None, max_events=256, event_sink=None)` provides `check(phase,work=None)`,
`emit(event)`, `accept(state,phase="accepted",work=None)` and
`stop(terminal,phase,detail=None)`. Deadline is an absolute monotonic clock value.
Memory callback returns an integer private-byte sample, or a dictionary containing
private_bytes and available_bytes; an available-floor request requires the latter.
Sampler failure/unknown memory cannot pass a requested cap. Windows process and
host memory APIs use explicit64bit handle/pointer signatures. Callback failures
retain IO_FAILURE. Bounded JSON events reject NaN/Infinity; count and8MiB aggregate
limits apply, with16KiB per event. Routine trial events contain finite booleans and
trial indices, not potentially nonfinite objective floats.

`FitStopped` has terminal, accepted_state, phase and detail. Accepted state is
recursively detached, CPU-cloned and copied. Atomic torch checkpoint writes include
identity/phase/work/state and trainer_resume=False. A publish failure preserves the
previous file and previous accepted state; IO_FAILURE remains sticky at later
checks. Only complete teacher initialization/outer boundaries or complete native
theta+cN states are published, never individual partially refit genes or rejected
trials. Stops before first complete state legitimately carry None. Temporary files
are owned and removed on failed publication. No trainer/optimizer resume is offered.

Actual `prepare_teacher_bundle`, `fit_teacher`, `fit_core`, and
`fit_full_countfield` accept optional control=None. Core forwards through teacher,
E, H, source/field, gene-head and native trial operations, checking after heavy
calls and before acceptance. Full adapter checks each feature field and forwards
the same control to the core. Count auto-adds current source, fitting identity and
spec identity before accepted snapshots. Source changes require fresh teacher
bundles, enforced by the existing source identity guard. Query schema, Gamma
anchors, source weights, masks/zeros and generic-fairness semantics are preserved.

## Finite diagnostics

`h_support_gap(theta,gradients,spec)` minimizes the linear form over ordinary
unary/mix boxes, Potts interaction boxes, or EACH centered-symmetric Frobenius ball
of radius interaction_bound*sqrt(K-1). It includes the full surrogate gradient and
all penalties. `teacher_diagnostics(...,control=None)` refreshes count posteriors,
computes the fixed-q convex H bound and normalized gap, and records fresh-q emission
surrogate gain and displacement. Nonconvex outer GEM has NO global certificate.
Teacher report records actual H movement and flags OPTIMIZATION_INCOMPLETE unless
local residuals and positive movement meet the declared diagnostic thresholds.
A stationary initialization is not independently certified by these tests. Controlled teacher exits early only after a complete accepted outer boundary with positive actual H movement and both declared residual thresholds met. Geometry creation is checked before/after each field; extra diagnostic E/objective work is separately counted.

`native_raw_risk_scale(fields,entry_weights,control=None)` returns the max of1count²
and the fitting source-equal observed-entry constant-predictor risk (direct residual
SSE). `refit_native(...,warm=None,control=None)` continues the SAME fixed quadratic
from its configured initial sweep budget (default256) up to4096 with all genes
retained. It requires sumU/sumE<=1e-4, maxU/E<=1e-3 and sumU<=1e-3*Rscale. It reports
aggregate, worst block/gene indices and sweep counts. Cap failures explicitly raise
HEAD_INCOMPLETE carrying the previous complete state. Native full trial rejection
is reported LINESEARCH_STALLED; a finite accepted return is only local diagnostic
conduct, never scientific adequacy or global convergence.

## Evidence and limits

The checker runs via `python -m work.research_hub_20261016.d406_count_fit_control_v041_check`.
Eleven independent named constructed checks passed in12.172s CPU1. Result JSON maps
the exact tested Count and helper SHA256 and confirms source_bytes_unchanged through
the tests. It also records prior failed attempts and their repairs. These include
a caught control keyword collision and a historical query fixture class-identity
error; neither was a scientific outcome. Root review also found two squared-symbol docstrings damaged by the initial default encoding; both are restored to ASCII n**2 and all non-ASCII source differences were inspected. The final11 checks were rerun after this and the bounded early-exit/geometry instrumentation corrections. No old105 immutable-AST checker was run.

Checks cover live private/available memory distinction and unsupported sampling,
deep accepted snapshots, real atomic replacement failure preserving the old file,
sticky IO and sink exceptions; actual public cancellation after E, deadline before
H trial acceptance, memory stop during head sweeps, cancellation before native
trial acceptance; actual public trial exception rollback and rejected-trial
exclusion; exact pinned historical2be no-control coefficients/theta/query predictions
bitwise unchanged; native continuation2to6sweeps and all three head criteria;
forced4096cap HEAD_INCOMPLETE with no partial gene publication; an independent
K2 scalar-interval support-function oracle including orthogonal gradient removal;
actual full-adapter authored forwarding with constructed features/front only; and a deliberately settled-diagnostic fixture verifying early exit at the accepted outer boundary with honest one-event accounting.

Cooperative checks can overshoot a single heavy call; this is NOT instantaneous
hard-deadline execution. Convex bounds use ordinary FP64 guards, not intervals.
Atomic tests used the designated result.json path then replaced it with this final
JSON receipt, with no extra durable artifacts. Full-adapter checkpoints salvage the
core accepted theta+cN state, not an independently complete frozen-front deployment
bundle. Head-cap tests deliberately perturb certificate outputs to exercise failure
semantics. Scientific benefit, real finite adequacy and the>=20% outcome are untested.

Writer stopped after successful scoped source checks. Root owns subsequent metadata,
GNN consumer action/admission, canonical integration, Git and any future real fitting.
