# Joint release and bounded count adapter

Source-only implementation, tested using invented 768-column cache/TSV/gzip/PCA
fixtures. No real numerical invocation or release is represented by this packet.

`verify_joint_release(config_path, expected_config_sha256, fixture_root=None)`
requires the NEW `virtualst.query_joint_design.actual_release.v1` schema, exact
eight-arm order/options, 25 distinct operational pins and the dynamic local AST
closure. Its marker subclasses the old sampling marker only to reuse the audited
immutable lease/pin state and strict H loader. Lease/start records use NEW joint
schemas. Verification itself neither claims output nor decodes numerical inputs.
Production output is a fresh child of
`work/method_construction_20261016/query_joint_design_v001`.
An explicit fixture root is a distinct existing child of
`work/research_hub_20261016/joint_adapter_v001`; its release identity records
`scientific_evidence=false`.

`load_joint_inputs(release)` returns frozen `JointInputs` with `images`,
`coverage`, `projection`, `load_fitting_counts(case_id)` and
`open_held_case(case_id, barrier, allowed_joint_laws, allowed_control_designs)`.
The frozen sampling H/PCA ancestry loader and bounded original six-gene reader
are reused transparently. A1 has no count provider; fitting permits B1/C1/D1.
Every fitting/held decode attempt is single use, including failures.

The held API requires all eight case plans plus exactly these sealed model IDs:
`projection`, `edge_scaler`, `packet_helper`, `padded_rb_helper`, `moment_B1`,
`moment_C1`, `moment_D1`, `joint_direct`. These are eight sealed roots, including
historical PCA; they do not imply eight new fitted objects. The prospective
new-object/component ledger belongs to the runner.

Joint law maps use `solution.fingerprint -> (population, solution)` with exact
typed immutable values; control maps use `finite_design.fingerprint -> design`.
Both final-S banks must match the sealed plan fields
`allowed_joint_solution_fingerprints` and
`allowed_control_design_fingerprints`. Native catalogue coordinates, source,
query and active count-row coverage are checked before the one held-case decode.
Original isolated catalogue vertices remain H context and are never assayed.

A held case exposes only `observe_joint(JointRequest)`,
`observe_control(AcquisitionRequest)` and evaluator-only
`truth_for_evaluation(population_or_design, predictions_path=..., expected_sha256=...)`.
The first two return only exact requested S rows in typed `EndpointCounts` and
share the same private decoded count field. Identical request fingerprints may
be observed once; callers deduplicate common laws/requests across arms.

Evaluation requires `predictions/<case>_predictions.json`, its supplied SHA,
matching case/source and both law-bank lists, status
`ALL_JOINT_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION`, and a verified
`predictions` pin for `predictions/<case>.npz`. It returns raw t in the ORIGINAL
edge order. Missing active counts fail; no row/edge repair or zero imputation.

Full release/barrier hashing brackets held decode and first evaluation; the
runner additionally brackets whole-case prediction. Sparse observations reuse
the old runtime-fixed `_SessionSnapshot`: each before/after verification directly
checks four no-follow lstat control paths, with no repeated ancestry/resolve
walk. Two checks mean eight lstat calls per observation. This provides
point-in-time workflow integrity, without an adversarial-writer guarantee.

The two new focused modules passed 8+8 checks. Real-schema/closure integration
with the runner remains the hub's task after its entry file is complete. No old
83/14-test suite or failed scientific configuration was rerun.
