# Current knowledge entry

Start with [project.json](project.json), [the sole plan](../PLAN.md) and [STATE](../STATE.md). Current method selection, ownership and next work live there. This page routes retrieval; source records and historical paths retain their identities.

| Need | Read | Meaning |
|---|---|---|
| Mandate or user steering | [USER_RESEARCH_PROMPT](../USER_RESEARCH_PROMPT.md), [principles](../protocols/RESEARCH_PRINCIPLES_20261014.md) | Scope, resources and constructive scientific priorities |
| Active mechanism | current_recommendation.spec/manifest in project.json | Full equations, source, executed/unknown states and current next operation |
| Molecular construction | [CONSTRUCTION](methods/molecular_grounded_virtualst/CONSTRUCTION.md), [COMPUTATION](methods/molecular_grounded_virtualst/COMPUTATION.md), [INPUT_CONTRACT](methods/molecular_grounded_virtualst/INPUT_CONTRACT.md), [manifest](methods/molecular_grounded_virtualst/construction.json) | Full generic stochastic formation/capture and same-law H-only learning implemented; targeted invented checks passed, scientific utility/actual atomfeatures pending. [Review coverage](methods/molecular_grounded_virtualst/reconstruction_20261025/coverage.json) routes92 history entries and original-source read limits; prior outcomes retained |
| Reusable finite learner | [stagewise implementation](methods/stagewise_native_risk/implementation.json) | Constructed software baseline and exact evidence limits |
| Module, area or dependency | [project_components](project_components.json), [PROJECT_MAP](../PROJECT_MAP.md) | Stable IDs, mixed/active/frozen status, inputs/outputs and evidence routes |
| A consequential decision | [decision_index](decision_index.jsonl) -> exact source section | Manual and historical locators preserved; current decisions supersede dated queues |
| What was actually read | [reading_index](reading_index.jsonl) -> original source/depth | Title groups and manual provenance; counts are lookup rows, not independent studies |
| Failure or prior comparator | [failure map](research_hub_20261016/project_reset_20261024/failure_reassessment_v001.md) | Distinguishes utility negatives, computational contracts, throughput failure and unknown causes |
| Data, execution or recovery | Original manifests/protocols and [storage catalogue](../manifests/artifact_storage_catalogue.jsonl) | Assay/source identity, immutable runs, retained bytes and restore dependencies |

## Bounded queries

From the sole repository, `python tools/project_context.py` returns current pointers; active spec/manifest come from project.json. `--component ID` returns one named component/area; `--decision Dxxx` retrieves its original section. `--refresh-decisions` merges decision locators after actual decision edits and retains manual/history rows.

The reading-index builder preserves ungenerated/manual rows and accepts an explicit `--date YYYY-MM-DD`; it reads source metadata and writes prepared index/summary files. Use it when a title-source refresh is needed, after checking current writer scopes. A summary-only metadata correction can preserve the existing index byte-for-byte.

## Historical snapshots

The D152 discovery/recommendation, directions.jsonl, evidence.jsonl, data.jsonl, materials.jsonl and repository_audit.json remain dated navigation/evidence snapshots. Their recorded source versions, pending choices and old queues are interpreted in that date's context. Current modules and outcomes are routed through project.json/components.

`tools/project_knowledge.py inventory` and `validate` reconstruct the older20261012 overlay. Inventory walks/hashes its declared repository scope and overwrites snapshot outputs; validate writes a dated validation receipt and uses historical recommendations/baselines. Read those modes for historical reconstruction rather than using them as current generic maintenance.

Current explanations are English. Original language, source versions, read-depth qualifications, negative results and raw/weight/license resources remain traceable through original paths and Git. Read [retention](../docs/PROJECT_RETENTION.md) for storage actions.
