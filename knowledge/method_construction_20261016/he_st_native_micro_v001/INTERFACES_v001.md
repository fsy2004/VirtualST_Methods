# Native micro v001 integration contract

2026-10-17 / D223 owner dispatch. Sole repo VirtualST_Methods, METHOD V013 owns
only four new he_st_native_micro_v001 prefixes. All accepted prior packages are
immutable. This is a distinct three-arm micro experiment, not the five-arm card.
Actual preparation/transfer/server/runtime is root-owned; METHOD uses handwritten
fixtures only. Root alone canonical records, independent checker/scoring and Git.

## Public source interfaces

- `adapter.prepare_support_plan(root, base_card)` reads only the eight pinned
  original selection TSVs, before any RNA, and returns PLAN_SCHEMA JSON. It
  records full source-order IDs/centers, ranked selection indices (SHA256 of
  canonical `[20261017, case_id, index, support_id]`, smallest hashes), chosen
  source-order indices/IDs/centers, source selection pin and full count. Fit16,
  score32 exactly; reject too few rows. No image/count reads or model creation.
- `adapter.load_image(permit, case_id, *, ledger=None)` rebuilds complete native
  footprint/global-P14/context geometry for the frozen subset before full RGB
  decode, reusing frozen parsing/render identity/byte guards. It verifies plan
  against the original source-order selection. Same frozen CaseImage type.
- `adapter.load_fitting(permit, *, ledger=None)` uses selected images and frozen
  count reader with missing rows preserved. It returns the frozen FitData shape,
  four case-equal observed-gene means and active-row weights. All8plans are
  card-bound before the first fitting count stream. `bind_prediction` and
  `load_counts` may re-export the frozen functions because case expected counts
  are the MICRO counts, with original full-row counts kept separately.
- `card.prepare_card(root, base_card_path, support_plan_path, stage0_result_path,
  output_path, *, output_relative=None)` reads metadata/source only, binds a
  genuinely NEW card schema and exact three arms/16fit32score/seed128panel,
  BP64/observed12/300s per arm/2400s overall. Root supplies an existing passed
  Stage0 result+card ancestry; receipt must bind same base/host/frozen runtime.
  No actual release creator.
- `card.validate_release(root, card_path, release_path, *, backend_kind)` returns
  `MicroPermit`, explicitly extending frozen ExecutionPermit only for inherited
  real-backend/lease type compatibility. `require(stage)` validates the NEW schema,
  exact card/release/source/support plan/stage0 pins. Both stages are declared
  `cuda_interface` (receipt-bound runtime admission, no repeated stage0 calls)
  and `fit_predict_score`. Fixture versus actual remain distinct. Re-export
  frozen acquire_lease/verify_lease, operating on the new permit's own scope.
- `backend.MicroBackend`: inherits frozen RealBackend.fit/cleanup, overrides
  runtime-stage0 receipt reuse, load_fitting, predict image loading, held binding.
  Calls existing CPU64 objective, initialization/anchors and finite checkpoints.
- `runner.run_pipeline(permit, backend, *, lease=None, scoring_api=None)` writes
  RESULT_SCHEMA, using frozen ArtifactStore per-model/prediction/truth primitives,
  three models and twelve predictions. It seals plan before fitting, all3models
  before prediction and all12predictions before a frozen ObservationGate is issued.
  The gate is constructed only after NEW three-arm validation; old five-arm
  observation_gate() is never called. Common saved Y/M per held case, opened once.

## Card and artifact fields

Card mirrors useful frozen field names (`card_id`, `mode`, `source_digest`,
`sources`, `cases`, `host`, `runtime_expected`, `panel`, `assay`, `support`,
`proposal`, `limits`, `output_relative`) to reuse individual primitives. It adds
`support_plan` (full embedded JSON, plus metadata file pin), `stage0` (external
passed result/card refs+host/base binding) and explicit `experiment_kind`.
Each case keeps source payload pins and original full count in
`original_selection_rows`; `expected_support_count` and `selection_rows` equal16
or32. `support_plan.cases` is an ordered list of eight case records. Its rows use
`case_id`, `selection`, `full_support_ids`, `full_centers_xy`,
`selected_indices`, `support_ids`, `centers_xy`, `original_selection_rows`.

Keep original frozen per-item artifact schemas and layout: models/ARM/manifest,
predictions/CASE/ARM.{json,npz}, truth/CASE.{json,npz}, scores/CASE.json,
aggregate.json, events.jsonl, card.json, support_plan.json, seal.json,
finalresult.json. New seal/result schemas make exact3/12 explicit; failure.json
retains partial progress and publishes no primary. Root's independent checker
must expect these new schemas and exact3arm inventory; scorer already accepts
explicit expected_arms. No old file/result is rewritten.

## Interpretation

Mean case-relative observed rawMSE reduction target>=30 and useful>20 is MICRO
only, with every case/arm/cost/status and ratio-of-means descriptive. No3/4hard
gate or strongest-control primary veto. No full-support/generalization/journal
claim. Preserve all prior adverse evidence and distinguish cap/optimization,
implementation, family/representation, task/measurement and unresolved signal.
