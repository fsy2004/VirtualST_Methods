# Native transfer: root integration and saved-output contract

2026-10-18 / D247. Proposed NEW pipeline, not an actual scientific release.
Source must finish and pass one complete invented runner/checker roundtrip before
root freezes a new finite card. Old cards/results/source pins remain unchanged.

## Finite design and information

Arms in order: softplus_direct, span_ridge, hierarchical_erm, patient_meta.
Primary candidate patient_meta versus contemporaneous softplus_direct, patient/case
equal mean relative original-observed-entry native count MSE, strict>20% minimum,
around30% target. All four held-case outcomes are retained; no3of4 hard gate.
Explanations patient_meta/hierarchical_erm and patient_meta/span_ridge distinguish
useful pipeline gain from an increment over simpler/within-family controls.

ONE prospective fixed configuration per arm. Four whole-patient outer diagnostic
fits plus one final all-fit fit per arm imply20 wrapper fit calls. There is no
outcome-selected configuration, panel intersection, checkpoint swap or warm start.
The diagnostic outer fold RNA never enters that fold's meta training. Each meta
wrapper has its own internal excluded-patient heads/gradients and panel union;
charge those convex solves separately, rather than calling20 the total head cost.

Fit cases A1/B1/C1/D1 have16 supports and held E1/F1/G2/H1 have32. Reuse the frozen
pure-H cached supports only by exact pins/feature-basis/selection checks. Preserve
support-selection seed20261017 as a distinct field from estimator/model seed20261018.
Using the new model seed to recompute cached support selection would silently
change inputs and must fail. Context16 is chosen by the new source's metadata hash
over the available16/32 support inventory, saved before held score access.
Declared current source/patient aliases and adaptive single-cohort limitations stay.

Read each fitting original count stream once into the allowed fitting scope.
For a wrapper train=T, build the full assay gene-ID UNION from T only, align with
explicit missing masks, and supply full permitted arrays to the NEW estimator.
Its internal S-only panels must be refitted from S; the final T-only panel must
match the root's existing select_panel rule exactly. Old softplus uses that T panel.
All final model gene orders must equal the root all-F128 panel before predictions.
Never open a held RNA header, total, availability mask or value before the seal.

## Output files

Exclusive output contains card.json, owner_release.json, lease.json, events.jsonl,
support_plan.json, context_plan.json, panel.json, diagnostic_folds.json,
fitting_summary.json, aggregate.json, runtime.json, finalresult.json,
supervisor_result.json. Directories features/8NPZ, fit_runs/20JSON, models/4arms,
predictions/16NPZ, truth/4NPZ and scores/16JSON.

New card schema virtualst.native_transfer.card.v001, result
virtualst.native_transfer.result.v001, release
virtualst.native_transfer.owner_release.v001. Release exact fields:
schema/card_id/source_digest/authority=D234/allowed_stage=one_finite_actual_micro/
invocations=1. Identities are canonical sorted compact JSON with allow_nanFalse/
ensure_asciiTrue, excluding their own identity field. Source digest sorts exact
source pins by path. Every scientific input pin is declared before invocation.
Actual and constructed fixture modes are explicit; actual gate stays strict.

Fit wrapper fields: fit_id/card_id/arm_id/held_case_id/train_case_ids/
all_fitting_gene_union_identity/final_panel_identity/engine/report. Engine is
softplus_adam or native_transfer. report is the unmodified source receipt.
Every report identifies original fitting patients/cases, episode panels/q/bases
ancestors, context IDs, source/model controls, complete final predictor state and
deadline/cost units. A NO_COMPLETE_PREDICTOR cannot be saved or scored.

diagnostic_folds lists exactly four reports per arm and their train/held metadata,
fold panels and raw MSE. They are diagnostics and never choose an arm/configuration.
Final all-F report is separate. source metadata and wrapper counts are not inferred
from the four saved models. Save all nested source-reported solve/factorization/
objective/gradient/projection/accepted/rejected/expired/final-head counts and
unknown fields explicitly. Do not require a per-gene diagonal-array history when
that would copy a large training payload into Git.

## Saved H-only predictions and independent check

Prediction NPZ contains mean(float64)[N,G], support_ids, gene_ids, metadata_json.
Metadata binds new card/arm/case/model/panel/H basis+cache/context identities,
units expected_observed_native_count and backbone_adaptedFalse.
All16 predictions are sealed before4 once-only held count streams using HeldGate.
Truth NPZ contains saved counts, observed(bool), support/gene IDs and metadata
binding card/case/source/count-input SHA/seal. Preserve observed zeros/missing NaNs.

Model manifests bind sorted exact metadata/NPZ files per arm. Old softplus and
NEW composed-transfer schemas are explicit. The saved checker constructs no model,
loads no source input/Hcache/weights, imports no Torch training package and fits
nothing. Bound archive member/header/expanded sizes and reject object arrays.
It verifies card/release/supervisor status and caps, all exact20 fit boundaries,
final training ancestry/panels,16 model/case predictions,4 truth IDs, source counter
units, recorded contexts, event order and16predictions->seal->4held reads.
Recompute16 MSEs/primary/all comparisons from saved arrays. Recompute descriptive
gene-mean/centered residual decomposition without fitted held calibration. Reading
relocated output may use an explicit original_output_root to check seal paths.
Saved PASS means consistency, not independent scientific confirmation.

The NEW transfer predictor state contains q/B/mbar/scales/bases/betas and legal
identities; it contains no fitting nuisanceD, training targets, optimizer, teacher
or callable. Outer parameter L is unnecessary after composing B. The checker
verifies actual source schema/contracts/pins without instantiating the model.

## Constructed integration and release boundary

Root runs ONE complete final-version invented pipeline through IO, S-only panels,
all20 wrappers,4exports/reloads,16predictions/4truth/strict seal and saved checker.
Tiny explicit fixture dimensions/context size are allowed; new actual source
code paths and exact JSON boundaries remain exercised. Preserve every failure.
Count constructed nested solves/updates separately from science.

Choose finite new actual wall/RSS/threads/fit caps from the complete constructed
profile and current server resources before outcomes. No old cap extension or
reinvocation follows. Actual card/output are new and invoked once only after
source acceptance/private inspected sync. Final scientific mainline stays user-owned.
