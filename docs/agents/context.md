# Layered context and long project continuity

| Layer | Authority | Update trigger |
|---|---|---|
| Principles | USER_RESEARCH_PROMPT.md + protocols/RESEARCH_PRINCIPLES_20261014.md | Direct user steering / scientific scope |
| Durable memory | knowledge/PROJECT_MEMORY.md + project.json + decision_index.jsonl | Stable lesson, chosen architecture or important belief change |
| Active work | PLAN.md + STATE.md | Hypothesis, stage, dependency or actual next step changes |
| Current executable work | PLAN L3 + current method manifest + exact source/config/result pointers | One authorized current algorithm operation or run |
| Historical task graph | docs/tasks/ and dated ADRs | Retrieve for the original mechanism/version |
| Evidence store | literature/, manifests/, experiments/, src/, tests/, historical Git | Actual acquired source, implementation or result |

Read low-resolution pointers first, then the exact relevant source; after compaction honor the full-mandate/current-PLAN recovery in AGENTS.md. Do not load every old report into every context. A context summary must preserve goal, latest user corrections, chosen/unselected decisions, equations/algorithm path, current inputs, negative-result meaning, dirty ownership, resource constraints and one next action.

Run python tools/project_context.py to inspect a small current pointer packet; active spec/manifest resolve from project.json. Use --component ID for a bounded stable-ID module/area query. Run with --refresh-decisions after new decision entries; it regenerates a header/line/hash index, not interpretations. Exact source files and live Git override summaries. For a substantive handoff update canonical STATE/HANDOFF and pointers, not a parallel task_plan/findings/progress system. A same-version verified result can be reused; no new agent is created merely to validate a summary.

Use project files as persistent memory. External memory databases, schedulers, hooks and model fine-tuning are not prerequisites. New skills supplement this structure; they do not create competing plans or automatically execute examples from their documentation.


## Actual compaction and user-authorized fresh conversation

Follow docs/agents/continuation.md on an observed current automatic-compaction
event: verified canonical handoff, one new6.1-sol/ultra continuation, actual child
identity and transfer of writer ownership. Historical summaries/long replies are
not triggers. A correction ledger keeps only evidence/oldfailure→newbehavior→next
action. Current model routing is knowledge/model_policy.json. Material changes in
method/reading update PLAN/STATE and original evidence, not parallel plan files.
