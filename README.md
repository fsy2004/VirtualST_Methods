# VirtualST Methods

Active research: improve virtual spatial expression prediction using public paired data and rented computation. Innovation includes making an existing method substantially better. Current proposal improves gene-query/count decoding with an observation-tied tissue-state moment operator; see knowledge/tissue_state_model_20261014.md Section4.2. Revision0.3 is implemented and passes26constructed checks; its useful accuracy/data-efficiency/compute gain awaits a small real matched comparison.

## AI retrieval and continuation

- PLAN.md: single active layered plan; STATE.md: actual frontier.
- protocols/RESEARCH_PRINCIPLES_20261014.md: direct user constraints, gpt-6.1-sol/ultra, useful improvement criterion, method-first progress and AI-only documentation.
- knowledge/project.json: canonical paths and historical source/evidence routes.
- knowledge/reading_index.jsonl: deterministic lookup of existing reading observations; original rows govern depth and version. Build with python tools/build_reading_index.py.
- literature/coverage_expansion_20261014/COVERAGE_FRONTIER.md: collected/unread methods and version gaps. All-method coverage remains open.
- docs/ARCHITECTURE.md and docs/tasks/: short cohort/observation/estimator/development path and local dependencies.
- knowledge/PROJECT_MEMORY.md and knowledge/decision_index.jsonl: durable lessons and original decision locators; docs/agents/context.md and skill-routing.md define layered context and narrow skill use.
- knowledge/skills_maintenance_20261014.json:33installedskills/78validpersonalentrypoints, pinned sources/backups/adaptations. Context/innovation skills are file-based local adaptations. REA runtime is not installed by its skill.

After compaction read the entire USER_RESEARCH_PROMPT.md and current PLAN.md separately, then current principles, STATE, latest decisions, live Git and the exact pending source. Conversation is Chinese; active files are English and serve AI management. Presentation artifacts are unnecessary unless requested.

Prior source snapshots, adverse results, exact run endpoints and original code remain in place. Historical source/negative meaning is preserved; old runners, markers, gates and unused budgets are not the next default. Metadata QA does not establish scientific benefit. Routine inspected small-text sync to owned private fsy2004/VirtualST_Methods is authorized; raw data, paper payloads, weights and credentials stay outside Git.

Current implementation: src/virtualst/{solver,model,observation,data}.py. Check with `python -m unittest discover -s tests -p "test_virtualst_*.py" -v`. Exact behavior logs/source pins: experiments/COUNT_OPERATOR_20261014 and manifests/count_operator_implementation_20261014.json. Native cached-data meaning/limitations: knowledge/native_count_contract_20261014.md.
