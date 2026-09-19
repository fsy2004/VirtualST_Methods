# B07 N1 matched-objective implementation

Date: 2026-09-19; scope: new `src/n1_benchmark.py`, `tests/test_n1_benchmark.py` only. No B06 source edits, network, installs, real data fit, checkpoint downloads or Git actions.

## API

```python
result = run_n1_comparison(
    sections, contract, 'model',
    modes=('conditional', 'poisson', 'nb', 'product_moment', 'protected', 'joint'),
    max_steps=100, max_wall_seconds=600, max_total_wall_seconds=3600,
    seed=7, rank=8, hidden_dim=32, learning_rate=.001, relation_weight=1.,
)
single = result['fits']['protected']
# single['model'], ['trace'], ['status'], ['steps_completed'],
# ['common_initial_sha256'], ['parameter_counts'], ['support_audit'],
# ['contract_audit'], ['elapsed_seconds'], ['configuration'], ['limits']
```

`fit_n1_mode` accepts the same fields plus `mode=...` for exactly one fit. `FeatureSection` and source contract remain the B06 types. `_feature_support`, `_ids`, `_positive`, `_patient_mean`, `audit_contract`, `fit_row_groups` are reused from frozen existing modules; validation is not claimed to prove physical coverage or source identity.

`predict_n1_mode(model, image_features, image_context, *, record, spot_ids, gene_ids, spot_edges, gene_edges)` never accepts counts/RNA-derived target margins. Its mode is stored in `MatchedField`. The `_completed_steps` buffer is serialized in state_dict: an initialization returned by a zero-step budget exit cannot pass the release helper. Checkpoint callers must reconstruct the saved mode/configuration before loading state_dict; this module does not implement file persistence.

## Actual modes and fairness

All modes allocate the exact B06 field: common relation adapter, gene embedding, spot-level head and image-context gene-level head. All receive the same fixed features/context and seeded initialization. Initialization hashes and allocated/active parameter counts are returned. Fixed frozen-encoder features are detached. No RNA is fed to the prediction network.

- conditional: exact Fisher four-cell composite conditional NLL updates the interaction field; row/column head remains untrained and is withheld.
- product_moment: the existing unnormalized cross-product risk updates the interaction field; untrained levels withheld. This targets mean odds under the documented cross-product/covariance assumptions, not a conditional probability law.
- poisson: full field `Q(H)+row+column` trained with point Poisson NLL. There is no interaction detach.
- nb: the same full point field with NB NLL plus one learned inverse dispersion per fixed gene; dispersion is `softplus(raw)+1e-8`. The G extra parameters are separately counted. NB need not satisfy Fisher conditioning.
- protected: conditional NLL updates H; point Poisson updates only row/column through `Q(H).detach()+row+column`.
- joint: conditional NLL and point Poisson both update H. Same loss coefficient and optimizer configuration as protected.
- optional product_protected: the same protected point readout with product moment replacing conditional NLL. It is outside the default six modes, but can be explicitly frozen by the caller.

Each mode uses separate relation and level Adam parameter groups/optimizers at the same fixed learning rate. NB dispersion is included in the level optimizer. A relation-only mode allocates but does not activate level parameters; the report distinguishes this from pretending equal active parameter counts. No tuning or adaptive stopping other than the explicit step/wall limits is performed. A raw training loss comparison across these different objectives is invalid.

Patient outer weights are equal. Within patient relation loss is weighted by fixed quartet count; point loss by spot×gene cells. Zero-information quartets remain in the denominator. Multiple slices do not increase a patient's total outer weight. Repeating an identical source section as a new artificial record in the test leaves fitted parameters unchanged; real source aliases are rejected by the contract and cannot use this fixture trick.

Connectivity applies to protected conditional readouts. In fully point-supervised Poisson/NB/joint, the point objective directly supervises all cells, including component×gene degrees of freedom absent from a disconnected contrast graph. These baselines are therefore allowed empirical point outputs on a complete declared support even when the comparison graph is disconnected. This is not a claim of patient-level identifiability or OOD validity. Result support metadata distinguishes `connected_cartesian_design` from mode-dependent `point_release_allowed`.

## Tests and corrections

1. Initial RED: module missing (`ModuleNotFoundError`), then minimal implementation.
2. First run: 7/8 passed, native NB reference differed by 5.910849e-9. Recomputed reference showed PyTorch `log_prob(integer_counts)` uses lower precision in its count-factorial term; `log_prob(counts.double())` exactly equaled this implementation. Corrected the reference dtype without changing the model formula.
3. GREEN 8 tests in 3.492 s.
4. Additional required boundary RED: zero-step budget model could still be published by the helper.
5. Added serialized completed-step buffer and release rejection; final GREEN 8 tests in 3.329 s.

Final command: `python -m unittest discover -s tests -p test_n1_benchmark.py -v`.
Behavior tests cover common initialization/capacity and NB extras, actual point-to-interaction gradients, protected==conditional relation updates, joint divergence, NB mathematical likelihood/gradient, equal patients under artificial repeated sections, count/role/ID/hash/mode rejection, disconnected/relation-only point release, deterministic repeated fit, budget status and zero-step release refusal.

Test-run reported computation: approximately 13.3 s across four 8-test runs; total shell wall including imports and the small NB diagnostic approximately 47.1 s, within the 60 s allowance. All inputs are tiny artificial tensors; no scientific effect, superiority, novelty or official-method reproduction is established. CPU passed; CUDA untested. The wall-time limit is cooperative and can overrun during initialization or one already executing tensor operation. Full spatial×gene Cartesian enumeration remains bounded by explicit quartet/support budgets, not a scalable sampling method.
