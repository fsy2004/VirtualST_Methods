# Current architecture entry / D231 / 2026-10-17

Actual local/context token learning and selected late-image adaptation have now
run in two finite native-count micros. The v002 transaction-proof/block-step
correction is implemented and independently verified; its fixed primary meets
the engineering screen, while old four-step BP has lower absolute MSE in every
case. See STATE, the v001/v002 actual result receipts and
knowledge/research_hub_20261016/project_reanchor_hub010_v001.md.
User requested overall-direction discussion before further experiments. No new
source slice, experiment or final mainline is selected. Historical architecture
snapshots below retain their dates and do not define the current queue.

## Historical D210 architecture entry

# Architecture entry / D210, 2026-10-17

PLAN/STATE and the active role registry govern current work. The earlier snapshot
below is historical; its NEXT/current-model phrases do not release an experiment.
Current reconstruction follows the complete H&E-to-ST chain:

1. H&E pixels, registration, native support and image-only tissue information.
2. Explicit local/context representation and the information lost by pooling.
3. ST observation unit, count/noise/mask/capture and lawful prediction target.
4. Own estimator/optimization algorithm, with representation and solver controls.
5. H-only deployment, patient/source evaluation and measured useful improvement.

Recent frozen-Kaiko downstream variants did not test task-adapted pixel encoders
or retained local tokens/true multiscale views. The new scientific construction
is under D210 review, not a selected or implemented final mainline. See
knowledge/research_hub_20261016/project_reconciliation_20261017.md for all families.
Source prototypes stay immutable; accepted v002 RNA support guard is required
instead of the historical relative-moment v001 buffer entry.

## Historical D169-D170 implementation snapshot

# A short path for the next method

2026-10-14. Short implementation path now exists in src/virtualst; historical sources remain unchanged. Full audit: knowledge/architecture_audit_20261014.md/.json. Fresh identity check: 195/195 historical source/test paths unchanged. Numerical innovation is concentrated in the estimator.

## Current coupling

FeatureStore imports private training validators; old data readers contain task targets, fixed patient menus and BFS/report operators. Version-specific runners repeat scheduling and mix inference with old metrics/gates. These were real historical experiments and stay replayable. The new default entry stops pointing to them; no mass move of 195 files is needed.

## Proposed deep modules

| Module | Small interface | Behavior owned |
|---|---|---|
| Cohort | open_cohort(manifest), image(case), training(role) | Source groups, bounded loading, immutable support IDs, separate truth access |
| Observation | compile_observation(assay, target_spec) | Native units, panel, missingness, support and legitimate exposure |
| Estimator | fit(training, spec), predict(model, image, queries) | Preprocessing, new operator, solver, objective, decoder and fitted state |
| Development run | run(spec, cohort, estimator) | Finite schedule, persist-before-evaluate, resource/failure record, paired patient report |

Implemented files are src/virtualst/{cohort,data,observation,model,solver,development,residual_development,score_residual_prior}.py. Cohort owns bounded source-pinned H&E loading/native IDs/graph and header-only panel freeze; data owns separate native-count intake/prediction persistence; observation owns units/masks/scaler; model owns controls/prior/common-state queries; solver is its numerical interior. Development owns the finite matched0.4run with model/field persistence before evaluator truth.0.6explicit/tangent/implicit residual controls and their finite runner have executed.0.7adds an isolated native-score prior reference. D169adds count_operator.py, operator_features.py and operator_solver.py: a complete full-image/rank-adaptive/exact-count estimator with mean/entropic source-risk and fit/infer/query/no-pickle persistence. Its small-panel dense spectral oracle is the current numerical interior; a fresh finite real-run config remains next. No registry across all historical models is needed.

Selective reuse: feature_io bounded byte/header checks; method_contract source/input/fit ancestry; r0_readout patient weights and fit-only scaling; pure state round-trip patterns. Extract behavior without importing old marker/normalization/arm menus. Preserve frozen source, negative results, raw inputs, lawful model/feature caches and original source records.

Local task graph: docs/tasks/T0-method-contract.md through T5-discriminator.md. PLAN.md is the sole active stage plan. Rationale: docs/adr/0001-native-state-estimator.md.


D170complete alternative: molecular_circuit.py owns pure differentiable count-tree
messages; molecular_field.py owns image-only graphregionparameterization, rawjoint
fitting, source cross-fit/complementarygene target generation, studentmean+joint
learning and H-only queries/no-picklepersistence. SoftCountTargets is distinct
from native integer CountObservation. Shared FeatureScaler/FullImageDictionary
reuse their train-only contracts. The0.8spectral estimator remains a comparator.
