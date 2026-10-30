# Training target provider and positive teacher baseline source

2026-10-30; source authored, syntax inspected ONLY. Scientific status remains
OPEN_CONSTRUCTION. S0 pilot HELD; local only; server OFFLINE. No source imports,
invented checks, fitting, data/weight reads, encoder execution or scientific runs
were performed by this slice. Root owns integration, checks and any release.

## Exact interfaces

`training_targets.RawTrainingTargets(scenes)` and
`FrozenTrainingTargets(scenes, targets_by_scene_id, *, metadata)` expose
`.is_raw`, `.target(scene, first=0, last=None)` (gene slice), `.validate(scenes)`,
`.identity()`, `.provenance()` and `.training_receipts()`. Target access returns
owned detached float64 copies on the original scene device. Original count and
mask bytes, exact gene/row/group/scene identities and Z are bound and rechecked.
Raw scene counts retain their original storage and integer assay values.
Signed Z is permitted ONLY with metadata `target_space='signed_surrogate'`;
positive baseline uses `nonnegative_surrogate`; raw uses `original_raw_counts`.
No target clipping occurs. Missing targets have original false masks/zero storage.
Compact provenance retains identity hashes rather than full row-ID lists or
tensor arrays. Endpoint is always `original_Y`.

`crossfit_teacher.ImageOnlyTeacherFeatures(scene_id, group_id, native_ids,
gene_ids, values, source_identity, supervision_ancestry='image_only')` clones and
binds image-only NxF features. This is declared provenance, not proof of ancestry.
`TeacherSchedule(steps=20, learning_rate=.01, hidden=16, rank=4, seed=0,
backtracking_trials=8, backtracking_factor=.5)` supplies fixed finite CPU64 work.
`generate_crossfit_targets(scenes, *, alpha, features=None, gene_blocks=None,
schedule=None, fit_group_ids)` returns one provider. Features map exact scene IDs
to typed feature bindings; blocks are a tuple of tuples of gene IDs partitioning
the exact panel. Declared group set must equal the actual supplied fitting set.
At alpha0 the factory immediately returns raw targets without consulting feature,
teacher, block or group configuration. Consumers use is_raw to retain the original
initializer/arithmetic branch exactly. No automatic alpha selection is supplied.

## Finite operation and exclusions

For every whole fitting group d and gene block J, a fresh shared MLP with rank
bottleneck and positive output fits only scenes outside d. Inputs are frozen H
features plus log1p complementary counts and their masks. J is sliced out before
all RNA transformations; no library size/scaling/normalization is constructed.
Raw observed block counts supervise equal-group masked original-unit MSE. Each
retained group/block and gene needs observed fitting labels; missing coverage
fails explicitly. Missing complementary genes have mask-aware zero storage.

Full-objective deterministic gradient updates use a finite backtracking budget;
only finite nonincreasing-risk proposals are committed. Every proposed step has
a receipt, gradient norm, objective/finite status and accepted/rejected status.
Failed trials cannot replace the last accepted teacher. Teacher state is frozen
before held-group target generation. Z=(1-alpha)Y+alpha*t is stored only where Y
was observed. The factory rechecks raw bytes and H features before returning.
No teacher or RNA input enters student query. Root must consume this SAME fixed
provider for finite initialization, calibration and outer objective, and for the
mechanism-generic comparison. Native evaluation continues to use original Y.

Successful provider provenance includes fit/group/gene exclusions, final teacher
state hashes, schedule, objective summaries, aggregate fitting/inference work and
the detailed trial receipt hash. `training_receipts()` returns training-only
trial details. `TeacherFitError.receipt` preserves all prior/current fit records,
factory work and failure; `.accepted_state` retains the last small CPU teacher
state when available. Work includes all objective/backward/scene-forward calls,
attempted/accepted/rejected parameter updates, parameter count, prediction values,
covariate log1p/mask/H reads and target blend values. Encoder work is zero here.
Future resource comparisons must additionally account for the externally
constructed image features and all student/outer-selection work.

## Scope relative to the latest scientific repair

The positive teacher is explicitly a BASELINE producer. Frozen compressed image
features are not automatically sufficient for the full student's H sigma-field;
finite teacher bias can attenuate student-recoverable image signal. Neither
unbiased native-risk gradients nor biological denoising/efficacy is claimed.
The latest reconstruction proposes a signed student-H residual bridge with nested
exclusion. That preferred operation remains OPEN and is NOT implemented here.
The provider supports signed surrogate semantics for a future faithful producer;
supporting signed arrays does not establish its estimator, fitting DAG or benefit.

Source pins and syntax evidence are in `teacher_source.json`. Two files were
parsed via Python ast.parse, without importing or executing their modules.
