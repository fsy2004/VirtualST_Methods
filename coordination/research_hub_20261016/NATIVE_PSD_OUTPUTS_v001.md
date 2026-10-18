# Four-arm native PSD finite output contract

2026-10-18 / D240. Root-owned runner and independent saved-only checker.
All source and proposed controls are frozen before a NEW actual invocation.

Arms in exact order: softplus_direct, psd_direct_profile,
psd_reference_profile, psd_reference_bp. Fitting A1/B1/C1/D1, scoring E1/F1/G2/H1.
Two explicit controls per arm; eight inner fits and one final fit per arm=36.
Primary is case-equal relative raw-MSE reduction psd_reference_profile versus
softplus_direct; around30% target, strict>20% minimum. No three-of-four gate.
Explanations: PSD direct versus softplus; PSD reference versus PSD direct;
PSD reference/profile versus same-forward PSD reference/BP. All cases retained.

## Files

Exclusive output contains card.json, owner_release.json, lease.json, events.jsonl,
support_plan.json, panel.json, selection.json, fitting_summary.json,
aggregate.json, runtime.json, finalresult.json, supervisor_result.json.
Directories: features/8cachedNPZ; models/4arms; predictions/16NPZ; truth/4NPZ;
scores/16JSON; fit_runs/36JSON. Prediction seal and four held-read reservations
follow the inspected immutable HeldGate protocol with the exact16 model/case keys.

NEW card schema virtualst.native_psd.card.v001; result
virtualst.native_psd.result.v001; release virtualst.native_psd.owner_release.v001.
Release exact fields schema/card_id/source_digest/authority=D234/
allowed_stage=one_finite_actual_micro/invocations=1. All identities are SHA256 of
sorted compact JSON (allow_nanFalse, default ensure_asciiTrue), excluding their
own identity field. Source digest is of sorted exact source pins.

Cases carry source image/count/selection pins and a NEW features pin pointing to
the immutable old run's H-only NPZ. Admission source pins and feature metadata
bind pure H recipe/supports/basis. Execute reads and copies each byte-pinned H NPZ
once into NEW features/, validates shape/COO/weights/supports/basis/patient. No
pixels/base model are decoded this cycle. Record parent feature-generation cost,
one original parent base construction and its adaptive provenance separately;
new measured load/copy/validation/fit/prediction costs are never omitted.

Each fit wrapper has fit_id/card_id/arm_id/control_index/held_case_id/
train_case_ids/panel_identity/engine/report. report is the unmodified source
receipt. engine is softplus_adam, psd_profile or psd_factor_bp. Every panel uses
only its exact three- or four-patient fitting boundary; all arms use the same
final panel. Selection records eight folds, each panel/score/report path, two
patient-equal candidate risks, selected_index/control, and final_fit_report.

PSD source receipts should expose these exact common accounting fields (or an
explicit final INTERFACES mapping before source acceptance):

- model_constructions, bank_constructions, posterior_count=0.
- optimizer_attempts/executed/committed: Adam only; zero for profile.
- head_solve_calls, head_attempted_iterations, head_spectral_proposals,
  head_committed_iterations, head_restarts.
- outer_attempts, outer_accepted, reference_cache_builds, moment_compilations,
  adapter_forwards. A batch/pass unit must be defined; do not infer counts.
- latest_finite_state, elapsed_seconds, seconds_limit, status, failure.
- Latest native on/off/mixture raw MSE, objective, mean head gap and their state
  provenance, plus any unknown/capped diagnostic. Raw risks use original Y and
  original observed denominators, not the offset head targets or extra mode rows.

Fitting summary sums36 reports by engine/arm. Keep neural/Adam work, convex-head
iterations/spectral proposals and outer trials separate; a model reload is not
a new fit. No count is invented from4saved models. If some work is unavailable,
report unknown explicitly instead of a fabricated zero.

## Saved predictions, truth and independent check

Prediction NPZ: float64 mean[N,G], support_ids, gene_ids, metadata_json. Metadata
contains card/arm/case, model_identity, panel_identity, Hfeature_identity,
units=expected_observed_native_count, backbone_adapted=False. All finite/nonnegative.
Save/pin16 predictions, seal once, then permit original held counts once each.
Truth NPZ: counts, observed(bool), support_ids, gene_ids, metadata_json identifying
card/case/source/input-count SHA/seal. Preserve observed zeros/missing NaNs.

Model manifest lists all exact files under one arm directory, sorted/pinned,
identity=digest(files). Mixed old-softplus/new-PSD artifact schemas are explicit;
checker reads metadata/archives safely, never constructs a Torch model.
Feature identities are per-case cache SHA; the common feature BASIS is separate.

Checker opens SAVED output only: source/original paths are metadata, not read.
It verifies card/result/release/supervisor PASS/no exceeded caps; full arm/case,
panel/source/feature/model/prediction/truth identities; exact36fit boundaries and
source counters; minimum-risk control choice; recomputed16MSEs/primary and all
explanations; event and16prediction->seal->4held-read barrier. Absolute seal paths
can be mapped with explicit original_output_root for a relocated saved mirror.
No original RNA/image/weight/H source input, model/optimizer/refit/scientific call.
PASS is saved consistency, not independent scientific confirmation.

Constructed mode uses the same complete input/selection/fit/save/reload/score
runner and current checker on invented arrays. It may use tiny dimensions and
steps, but keeps4arms/36fitreports/16predictions/4truths/5panels and JSON boundary.
Exact version-qualified literal integration precedes actual release. Preserve
every failure/new output after a concrete repair, never overwrite old fixtures.
