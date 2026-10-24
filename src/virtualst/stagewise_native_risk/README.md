# Fixed-descriptor stagewise native risk

Construction-only NumPy float64 implementation. Scientific efficacy UNKNOWN;
no scientific run/card is authorized by this package. The frozen image/context
extractor is external and is not wired to the real-data pipeline here.

`BaseReference(content_id, feature_recipe, context_recipe, native_recipe)` names
the shared foundation content and fixed extraction/support recipes. Callers must
resolve and verify that reference before producing descriptors. `FixedFeatures`
contains `(values, feature_ids, base_reference, row_ids)`; values are immutable,
and context must already have been computed on the lawful scene and then sliced,
never recomputed for a query subset. The API checks identity/order, not the
truthfulness of a caller's provenance or the encoder's content bytes.

`NativeBatch(features, targets, mask, groups, gene_ids, row_ids)` is training-only.
Count arrays may contain NaN outside the boolean mask. True observed zeros count.
Panel means any gene observed inside the current training boundary. Group labels
must identify the actual reported inference unit across slides. IDs are strings.

`Config` declares all finite work, seeds and architecture. `initialize_expert`
provides deterministic identical initial states for a future matched control;
no joint control or comparative scientific claim is implemented here.

`fit_trajectory(batch, config, base_reference, receipt_path=None,
artifact_path=None, deadline=None, kmax=None)` returns `FitResult` with status,
model, prefix models, events and error. The absolute deadline uses
`time.monotonic()`. ERROR and DEADLINE return the last accepted baseline/prefix
when one exists; before the first valid baseline it is None. `STALLED_VALID`
pads the remaining prefixes. Errors never qualify as a completed selection.

`fit_grouped` takes the same arguments except kmax, requires four groups, runs
four exclusion trajectories and one from-scratch all-F refit. It returns
`SelectionResult(status,model,folds,selected_k,validation_risks,refit,error)`.
Validation risks are raw MSE, shape `(4,kmax+1)`. Training risks use half MSE.
Fold model provenance contains exact boundary groups/rows and denominators;
scaler fields are `mean,scale`, gene order is `panel`.
Final `provenance['selection']['coverage']` reports each excluded group's panel,
eligible/all-observed entry counts, native rows and training denominators.
`SelectionResult.work` aggregates all trajectory work, validation expert forwards,
the final metadata export and elapsed selection wall time.

The predictor accepts **only** `FixedFeatures` with matching feature order and
base/recipe identity. `model.predict(features, gene_ids=None)` returns panel
predictions, or requested gene order with NaN for absent genes. The corresponding
output availability is `isfinite(prediction)`; no truth/calibration is accessed.
Immutable byte-backed parameter arrays prevent re-enabling array writes.

`model.save(path)` atomically writes one NumPy ZIP; `Predictor.load(path)` uses
no pickle and checks the prediction-state hash. Only baseline/small experts,
scaler, panel, coefficients, configuration and compact provenance are stored;
foundation weights and optimizer state are absent. Loading is for package-made
trusted local artifacts, not an untrusted-archive security boundary. Trainer
resume is not supported. Supplying artifact_path preserves the latest accepted
small-state file on handled training failures; without it the state is in memory.
Failure handling never retries a failed save. The terminal receipt/returned
status is authoritative for a failed fit; the prior saved artifact may still
carry PARTIAL status. `persisted_state` identifies the last successful disk save,
while `last_state` identifies the retained in-memory predictor. If receipt I/O
also fails, the returned error records that secondary failure.

The append-only JSONL receipt records all complete trials, error phase, work,
gradient norm, analytic/actual line changes and last state hash/path. Forward
counts are full expert evaluations (gradient calls include one such forward);
row blocks are gradient accumulation partitions, never optimizer minibatches.
Counters include checkpoint gradients, terminal evaluation and validation
forwards; wall time includes preprocessing and export. Prediction outside fitting
is a caller operation and must be timed/counted by the future integrated driver.
