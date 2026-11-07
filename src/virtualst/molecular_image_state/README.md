# Molecular image-state learner

Complete CPU reference implementation of construction_v047.md section D. It fits a molecular-conditioned posterior and image observation model, teaches an H-only state distribution, and optimizes the native deployment mean. Source maturity: tested constructed behavior, real-data comparison next.

## Interfaces
`ImageCase(features[N,F], ids)` contains only H-derived features of a fixed complete case. `TrainingCase(image, counts[N,G], mask[N,G], patient, observation)` adds fitting-only RNA and optional optical-density pixels `[N,P,3]`. Missing counts may be NaN; observed zeros participate. Multiple cases sharing a patient are grouped. Feature moments give equal weight to patients; native loss gives equal patient weight and equal observed-entry weight within each patient.

`Learner(Config(...)).double().fit(cases, panel=..., steps=..., learning_rate=...)` returns a separate `Predictor` and objective history. All tensors must use the model dtype/device. The feature recipe, panel, assay units and data partition are defined by the caller; this package neither reads datasets nor extracts image features. Use the same feature recipe at query. Cases define nuisance/context pooling scope; a changed crop changes the observation contract.

`Predictor.predict(image, indices=None, draws=None, seed=None)` integrates the positive native decoder using H-only latent draws. Full context and all outputs are evaluated before output slicing. The saved seed/draw convention makes repeated calls reproducible. Finite Monte Carlo predictions are not exact integrals or uncertainty intervals. `save(path)` persists only deployment parameters, fitting feature moments, config, ordered panel and patient provenance. `Predictor.load(path)` loads on CPU; it is prediction persistence, not optimizer resume.

## Observation arms and controls
- `features`: generic reconstruction of fitting-standardized H features.
- `optical_density`: positive spatial concentrations times positive unit-norm color columns, with one nuisance draw shared across the case.
- `optical_generic`: generic nonlinear reconstruction of the SAME optical-density tensor; direct observation-mechanism removal control.

The optical modes require actual optical-density tensors from an explicitly specified RGB/intensity conversion; feature vectors are never relabelled as pixels. `molecular_weight=0` removes molecular input to the teacher and its native reconstruction term. `image_weight=0` removes image reconstruction supervision. `distill_weight=0` removes teacher-to-deployment KL. `native_weight` controls the actual deployment-risk term. These define explicit ablations, not interchangeable claims of matching all parameter counts or compute. The inherited formation_capture and strong direct native learner remain external comparators.

The current molecular summary is masked log1p counts concatenated with the mask. Both posterior and conditional prior use this summary. State and nuisance priors are Gaussian; image reconstruction uses a fixed squared-error surrogate. Joint full-batch Adam implements a finite schedule. This is a concrete version of the broader construction; learned molecular embeddings, calibrated image noise and a biological latent interpretation are not assumed.

## Validation
`PYTHONPATH=src python -m unittest discover -s tests/molecular_image_state -v` checks both observation paths and generic control, finite joint updates, patient moments, exact missing-value exclusion from gradients, Gaussian KL, independent-draw native-risk algebra, full-context subset equality, and fresh-process prediction reload. Fixtures contain only invented tensors. Tests do not estimate a scientific performance gain.
