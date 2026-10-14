# Local issue tracker

Use one Markdown file per task in docs/tasks/. Fields: Status, Blocked by, Output, Done when. PLAN.md controls stage scope and authorization; task readiness does not authorize a server run or override scientific input boundaries. Update an existing task instead of creating a second plan. No GitHub Issues or external messages are configured.

## Wayfinding operations

The map is the existing PLAN.md, not another issue or file. Decisions live once in DECISIONS.md with generated knowledge/decision_index.jsonl pointers; tasks live in docs/tasks/. Frontier means an unfinished task whose declared Blocked by dependencies are resolved. For a genuinely parallel authorized task add an owner field before work and avoid shared-file writes. Notes for this project explicitly permit continuous authorized investigation/implementation across multiple decisions; generic single-ticket/session stops and generic grilling rounds do not override the user's request to keep moving. Research branches, GitHub Issues, push or external messages are not created merely because an upstream example uses them.
