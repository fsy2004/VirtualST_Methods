# B07 N3 role pipeline handoff

Scope: `src/n3_pipeline.py`, `tests/test_n3_pipeline.py`; existing B06 files unchanged. No network, installation, scientific data fitting, GPU/server work, Git mutation, or scientific validation.

## Contract and use

`N3Plan(**json_dict)` accepts the following exact fields: `mean_fit_patients`, `geometry_fit_patients`, `calibration_patients`, `evaluation_patients`, `mean_model_sha256`, `program_sha256`, `episode_rule_sha256`, `tau`, `alpha`, `eta`, `feature_dim`. Every role must be nonempty, contain explicit known unique source-patient IDs, and be pairwise disjoint. Lists/tuples serialize to the same plan signature. One episode per patient, 0–24 equal-area target atoms, one fixed program/reference and fixed candidate rule. An empty image-selected episode remains a patient with zero score, never disappears from K.

Current computational support caps are `MAX_CANDIDATES=256` and `MAX_REFERENCE_ATOMS=4096`. Both enter the frozen plan/source signature. Exceeding either raises without truncation. These are implementation scope limits, not evidence-based biological cutoffs: episode construction and reference pooling must be fixed before label access; do not remove regions after viewing outcomes to fit the cap. Root runner also supplies a cooperative total phase budget. This API alone is not a hard-real-time process supervisor.

`N3Episode` fields are `patient_id`, `episode_id`, `atom_ids`, `reference_atom_ids`, `atom_features`, `reference_features`, `predicted_contrasts`, `atom_areas`, `candidates`, `candidate_order`, the three scope SHA256 fields above, optional `reference_weights`. Reference supports must be nonempty and disjoint from target atoms. Input features are finite floating tensors. Nonempty target margins must satisfy `abs(predicted_contrast) > tau`; empty episodes use `(0, feature_dim)` atom features and empty target/candidate sequences. Selection of these atoms is a predeclared H&E-only rule, not performed from observed labels in this module.

`N3Labels(patient_id, episode_id, atom_ids, observed_contrasts)` is separate. It validates patient/episode/order. The file adapter additionally validates the program/reference/contrast transformation declarations before label file access. These declarations and hashes cannot prove the original transformation or source identity: real manifests still require transformation script/panel/reference and provenance evidence.

```python
fit = fit_geometry(geometry_episodes, geometry_labels, plan,
    max_steps=100, max_wall_seconds=budget_seconds, seed=seed,
    hidden_dim=32, learning_rate=0.001, quadrature_points=20, device='cpu')
cal = calibrate_pipeline(fit, calibration_episodes, calibration_labels,
    plan, patients_exchangeable=True)
prediction = predict_episode(fit, cal, image_only_evaluation_episode, plan)
# Save the prediction before separately reading evaluation labels.
evaluation = evaluate_prediction(prediction, evaluation_labels, plan)
metadata = export_pipeline(fit, cal, plan)  # Save AFTER predictions to preserve locks.
# Save fit.model.state_dict() separately. Do not pickle the module or pipeline.
fit2, cal2 = restore_pipeline(metadata, safely_loaded_state_dict, plan)
```

The example step count is an interface illustration, not an approved real experiment or selected scientific hyperparameter. Root CLI owns finite run configuration, disk hashes, provenance checks, safe loading, role-before-label access and execution records.

## Implemented boundaries

- Mean predictor is supplied with its declared fixed artifact hash and fitting-patient list; no mean fitting occurs here. Geometry learns only positive score scales using geometry-role labels and a patient-equal joint mask likelihood. Mean predictions/features remain detached.
- A partial time-budget fit cannot be calibrated. Time is cooperative: initialization/active tensor operations may overrun; trace records completed steps. Gradient and post-optimizer parameter nonfiniteness are rejected.
- The four score families `shared_reference`, `marginal_max`, `marginal_sum`, `residual_shared_reference` use the same mean prediction, one geometry model, same calibration episodes/K, alpha, eta and candidate order. Each score gets its own correct quantile/oracle, without family-specific fitting or tuning.
- Calibration is consumable once for a completed fit. Frozen plan/source signatures, model state, scores and budgets are checked at inference. Repeating the identical patient prediction is allowed; changing that patient's image episode after its first prediction is rejected by a persisted input-signature ledger.
- Each family has its original marginal new-patient guarantee under assumptions. Returning four reports is not simultaneous four-family coverage and does not authorize picking the best family after seeing outcomes. No conditional calibration PAC guarantee or arbitrary-shift claim is added.
- `predict_episode` has no RNA/labels argument. Measured truth is only used by fitting/calibration/evaluation functions with the relevant separate role.
- Measured same-sign but below-threshold/tied effects are wrong. Empty report FDP and area are zero. Areas are supplied support units, not inferred physical diameters.
- JSON export uses explicit rational and positive-infinity tags, no nonstandard JSON `Infinity` or Python objects. Restore loads only an already safely read state_dict, validates source version, signatures and exact saved score-to-quantile consistency, and restores CPU evaluation mode plus patient locks. External file SHA checks remain required. Hashes are not authorship authentication.
- Restoring a snapshot saved before a later prediction cannot recover that later prediction lock; export at the end of the run. Cross-run data-use history remains in the run index, not guaranteed by Python object immutability.

## Test-driven evidence

1. Initial seven tests failed with missing `n3_pipeline` module; implementation passed 7 tests in 3.256 s.
2. Added empty-episode and changed-patient-episode cases: empty episode raised ValueError and changed episode failed to raise (1 error, 1 failure). After fixes, 9 tests passed in 3.372 s.
3. Added safe export/restore cases: import failed because `export_pipeline` was absent. After implementation, 11 tests passed in 2.895 s.
4. Parent review identified unbounded candidate/reference counts. A new test constructed 257 distinct valid candidate subsets and 4097 reference atoms; both were incorrectly accepted (2 failing subcases). After explicit signature-bound caps, all 12 tests passed in 3.530 s. The final run measured 1.15625 process CPU seconds including test import.

Final command: `python -m unittest discover -s tests -p test_n3_pipeline.py -v`.
The first six observed test commands took about 48.2 s tool wall time including repeated Python/PyTorch startup; their reported test-body durations sum to 13.195 s. The cap regression/final commands added 18.27 s tool wall time and 6.572 s test-body time. Only the last run's OS process CPU time was explicitly instrumented (1.15625 s); aggregate process CPU was not separately measured. No performance/coverage claim follows from these artificial tests.

Final owned-source hashes after the parent resource-bound review:

- `src/n3_pipeline.py`: `4b9e5b0338b3beb7a4cce32076ae995844e2629ae2f51c8b7ff7c24f8cee7e3b`
- `tests/test_n3_pipeline.py`: `7cfc4445ca939ff1182690d1824928498266d0f55519fccb4763feee27a499e7`

Fixture helper: `tests/test_n3_pipeline.py::fixture()` returns `(plan, episodes_by_patient, labels_by_patient)`; its `fitted`/`calibrated` helpers use one artificial CPU update. Avoid mixing top-level `n3_pipeline` dataclasses with a separately imported `src.n3_pipeline` module in the same process; use a consistent import namespace or reconstruct through the disk adapter.

## Still not established

Source identity/independence, H&E-only origin and actual frozen mean-model provenance; calibration exchangeability; true label/reference transformations; independent patient counts on a real source; utility over strong same-geometry baselines; scientific validity or novelty; CUDA and full-slide scaling; unattended training resume. The exact oracle remains a <=24-atom bounded-episode method.
