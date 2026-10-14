# A short path for the next method

2026-10-14. Proposed architecture; source has not been refactored. Full audit: knowledge/architecture_audit_20261014.md/.json. Fresh identity check: 195/195 historical source/test paths unchanged. Numerical innovation is concentrated in the estimator.

## Current coupling

FeatureStore imports private training validators; old data readers contain task targets, fixed patient menus and BFS/report operators. Version-specific runners repeat scheduling and mix inference with old metrics/gates. These were real historical experiments and stay replayable. The new default entry stops pointing to them; no mass move of 195 files is needed.

## Proposed deep modules

| Module | Small interface | Behavior owned |
|---|---|---|
| Cohort | open_cohort(manifest), image(case), training(role) | Source groups, bounded loading, immutable support IDs, separate truth access |
| Observation | compile_observation(assay, target_spec) | Native units, panel, missingness, support and legitimate exposure |
| Estimator | fit(training, spec), predict(model, image, queries) | Preprocessing, new operator, solver, objective, decoder and fitted state |
| Development run | run(spec, cohort, estimator) | Finite schedule, persist-before-evaluate, resource/failure record, paired patient report |

Proposed files are src/virtualst/{data,observation,model,development}.py; add minimal shared data types only when the first slice needs them. No module exists merely because this table names it. Start with one actual adapter and two real estimators (direct and proposed). Ordinary MIGNN is the first meaningful additional control. Avoid a registry over all old models.

Selective reuse: feature_io bounded byte/header checks; method_contract source/input/fit ancestry; r0_readout patient weights and fit-only scaling; pure state round-trip patterns. Extract behavior without importing old marker/normalization/arm menus. Preserve frozen source, negative results, raw inputs, lawful model/feature caches and original source records.

Local task graph: docs/tasks/T0-method-contract.md through T5-discriminator.md. PLAN.md is the sole active stage plan. Rationale: docs/adr/0001-native-state-estimator.md.
