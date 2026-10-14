# GitHub skill discovery and compatibility audit — 2026-10-14

Read-only source audit for VirtualST long-term project work. Recommended set: **memory-systems, context-compression, filesystem-context, scientific-brainstorming**, installed only as narrowly adapted instructions. This is a selection and adaptation specification; no skill was installed or executed in this task. Existing project records and Matt skills remain the workflow authorities.

## Scope and evidence

Three repositories were inspected through live GitHub metadata, pinned commit trees, license text, and actual skill files. The trees were not truncated. Five candidate SKILL entrypoints were read in full; the Claude API entrypoint and its prompt-audit reference were inspected only through selected opening sections. Source bodies, byte counts, SHA-256 hashes, read depth, and the request ledger are in `github_skill_research.json`.

- Web search: 3 / 12 queries.
- GitHub: 24 / 25 metadata or file reads: 9 metadata responses and 15 pinned text files.
- Downloaded text: **2,039,336 bytes**, including GitHub metadata; cap 5,242,880 bytes. Failed/partial network requests: 0. Reading depth is separately recorded; successful download does not mean full reading.
- No installation, package/runtime execution, service connection, scientific computation, Git mutation, PDF, or diagram work.
- Requested model/effort: `gpt-6.1-sol/ultra`; no fallback requested or used by this research task. These source tools do not independently attest runtime model identity.

## Pinned sources and licensing

| Repository | Exact commit | License and actual source |
|---|---|---|
| `muratcankoylan/Agent-Skills-for-Context-Engineering` | `9ff0c99108b36d3b886defd825d8ac1f47dba374` (main, 2026-10-12T02:06:39Z) | [MIT LICENSE](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/LICENSE), copyright 2025 Context Engineering Agent Skills Contributors |
| `anthropics/skills` | `dbd4588f9e1033efb41dad4bef2f7947c8993d44` (main, 2026-10-09T18:45:49Z) | Root metadata did not identify a repository-wide license. The inspected [Claude API license](https://github.com/anthropics/skills/blob/dbd4588f9e1033efb41dad4bef2f7947c8993d44/skills/claude-api/LICENSE.txt) is Apache-2.0. Do not extrapolate it to unrelated skills. |
| `K-Dense-AI/scientific-agent-skills` | `a1043ef544e3a100c28e70a736b6cf32554d0677` (main, 2026-10-12T09:43:29Z) | [MIT LICENSE.md](https://github.com/K-Dense-AI/scientific-agent-skills/blob/a1043ef544e3a100c28e70a736b6cf32554d0677/LICENSE.md), copyright 2025 K-Dense Inc. Requested legacy name `K-Dense-AI/claude-scientific-skills` resolved here. |

Preserve upstream license text and copyright notices with adapted copies. Record upstream SHA and local changes in an `UPSTREAM.md` or equivalent installation manifest. The recommendations concern instructions; dependency examples and optional scripts are not installation requirements.

## Four complementary choices

| Skill / exact upstream path | Useful increment | Activation boundary | Required local adaptation |
|---|---|---|---|
| [memory-systems](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/memory-systems/SKILL.md) | Semantic project facts, provenance, temporal validity, supersession and retrieval across sessions | Designing, reconciling, or retrieving durable project knowledge; ordinary self-contained tasks skip it | File-only project memory using existing records. No Mem0/Zep/Letta/Cognee/LangMem setup, remote upload, scheduler, embedding store, or automatic global Codex memory writes. |
| [context-compression](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/context-compression/SKILL.md) | Incremental anchored handoffs preserve artifacts, decisions, constraints and pending work when context is compressed | A genuine context-pressure or handoff event, or explicit request | Reuse the existing HANDOFF/STATE; preserve exact paths and source pins. No alternate authoritative summary, mandatory evaluator/LLM judge, opaque compression, or claim that a skill can force runtime compaction. |
| [filesystem-context](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/filesystem-context/SKILL.md) | Store bulky evidence once, search selectively, keep each agent's artifacts isolated | Bulky tool output, evidence retrieval, or isolated multi-agent files | Map to existing `work/<run>/` and literature source ledgers. Reuse PLAN/STATE. Disable autonomous instruction editing, blanket terminal/history capture and automatic retention deletion. |
| [scientific-brainstorming](https://github.com/K-Dense-AI/scientific-agent-skills/blob/a1043ef544e3a100c28e70a736b6cf32554d0677/skills/scientific-brainstorming/SKILL.md) | Assumption reversal, explicit cross-domain mapping, independent mechanism generation, constructive refinement after source checks | Unresolved scientific method design or substantial improvement of an existing method | Use a short computational-method construction loop below. No compulsory group meeting, human-approval stage, weighted matrix, generic risk checklist, manuscript citation, or script execution for an already authorized harmless mathematical design task. |

The first three have distinct owners: **memory = what persists and what is authoritative; compression = what the next context must retain; filesystem = where bulky evidence lives and how it is retrieved**. The filesystem skill itself explicitly defers semantic memory and summarization to the other two. They are complementary only if adapted to this boundary. Installing three independent planning formats would remove that benefit.

Scientific-brainstorming metadata is version 1.4, last reviewed 2026-10-01. Filesystem-context metadata is version 1.2.0, last updated 2026-05-15. Commit pins are authoritative for all contents, even where semantic version fields are absent.

## Concrete compatibility and side effects

### Memory systems

Observed upstream: it recommends beginning with filesystem memory and escalating only when retrieval demands it; later material surveys external frameworks and includes their API examples. The [implementation reference](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/memory-systems/references/implementation.md) includes illustrative pseudo-embeddings, vector/property/temporal stores and consolidation code. It is an example catalog, not a verified production memory implementation.

Local rule: facts carry `source`, `observed_at`, authority, status and `supersedes` when relevant. Live source/Git/tool output outranks historical notes. Newer timestamps alone do not establish truth. Keep a source pointer for rejected or superseded decisions; consolidate within authorized project work. Global `.codex/memories` remains governed by its separate explicit-user-request policy.

Implicit invocation risk: a broad memory description can turn every response into a persistence exercise. Narrow it to durable project facts and retrieval problems. Do not install the upstream optional `scripts/memory_store.py` or make any framework, benchmark, graph DB or schedule mandatory.

### Context compression

Observed upstream: anchored iterative summaries, explicit artifact trails, and distinct recall/artifact/continuation/decision probes. The [evaluation reference](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/context-compression/references/evaluation-framework.md) includes upstream benchmark numbers; this audit did not independently verify those empirical claims. They should not become local performance promises or acceptance thresholds.

Local handoff should answer: current objective and authorization; changed artifacts with paths/pins; adopted and rejected decisions with reasons; unresolved concrete questions; next authorized action. Update the current handoff incrementally and retain pointers to primary records. At most a quick factual spot check is needed; a fresh scoring system and repeated evaluation would add little here. The skill's utilization-percent heuristics are only approximate when actual context utilization is unavailable.

Implicit invocation risk: competing recaps can drift, and universal compression can omit decisive equations or source limitations. Preserve short exact contract/equation fragments where necessary and leave bulky evidence in its source artifact. Existing `handoff` remains the handover workflow; this skill supplies retention mechanics.

### Filesystem context

Observed upstream: missing/under-retrieved/over-retrieved/buried context diagnosis; output offloading; dynamic loading; per-agent files. The [implementation-patterns reference](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/filesystem-context/references/implementation-patterns.md) also contains age-based deletion, self-editing preference storage and a `shell=True` terminal wrapper. These are unexecuted examples. Copying their runtime code would introduce unnecessary side effects and dependencies such as YAML support.

Local rule: bulky evidence goes beside the run that consumed it with origin, date/version, access status and checksum where useful; return a compact finding plus path. Retrieve by bounded `rg`/file reads. Agent ownership is explicit and nonoverlapping. Reuse project PLAN/STATE and existing wayfinder routing. A file saved outside context does not remove the original tool output from the runtime conversation; the skill must not claim live-window eviction.

Implicit invocation risk: auto-cleanup could delete research evidence; “learning through self-modification” could silently alter project rules. Omit those patterns locally. Cleanup requires an explicit target and existing authorization. Never fabricate a full chat-history export when the runtime does not expose it. Avoid blanket command-output logging, which can retain secrets. No mandatory token-measurement project is needed for this documentation workflow.

### Scientific brainstorming

Observed upstream: independent idea generation before exposure to favored examples, clustering without erasing originals, assumption reversal, morphological analysis, SCAMPER, explicit cross-domain analogies, and a literature-informed reopening round. Full [brainstorming_methods.md](https://github.com/K-Dense-AI/scientific-agent-skills/blob/a1043ef544e3a100c28e70a736b6cf32554d0677/skills/scientific-brainstorming/references/brainstorming_methods.md) and [facilitation_workflows.md](https://github.com/K-Dense-AI/scientific-agent-skills/blob/a1043ef544e3a100c28e70a736b6cf32554d0677/skills/scientific-brainstorming/references/facilitation_workflows.md) were read. These distinguish consensus from scientific truth and describe process limitations. They do not establish that many agents or independent rounds guarantee better scientific ideas.

Use its constructive techniques for VirtualST:

1. State an actual existing method, inference contract and useful target.
2. Identify one concrete weak assumption or observed source limitation.
3. Generate a small set of mechanism-level corrections; independent generation may help, but do not require a fixed agent count or novelty search before thinking.
4. For each serious correction, write the changed mathematical object or algorithm, train/infer inputs, units, and why the change could improve the identified weakness.
5. Read the closest primary source, preserve what already works, then revise the construction. Existing-method improvements remain eligible.
6. Choose the strongest feasible route and the smallest informative discriminator. Write the next implementable step under current authorization. State a bounded uncertainty without turning it into a veto.

For this computational project, human-first group facilitation, participant voting, stakeholder recruitment, ethics offices, schedules and a decision-owner attendance gate are not default steps. Relevant real constraints still apply. Optional standard-library CLIs are not needed for instruction use; no installation or execution is recommended here.

The SKILL also requests a particular Scientific Agent Skills scholarly citation when it materially contributes to outputs. That is an upstream behavioral instruction, **not a condition of its MIT license**. Remove forced manuscript citation from the local adaptation. Retain copyright/license attribution; add scholarly software citations only when materially warranted and bibliographically checked. This audit did not verify the skill's cited arXiv paper.

## Candidates declined or deferred

**Decline raw [long-horizon-prompting](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering/blob/9ff0c99108b36d3b886defd825d8ac1f47dba374/skills/long-horizon-prompting/SKILL.md).** Full SKILL read. Clear task contracts and deliverable structure are useful, but much of its reference task framing emphasizes complete proofs, effort floors, assuming solvability, adversarial auditing until no blocking findings, and a 64-agent historical exemplar. The source itself limits the evidentiary interpretation of its CDC example. Those claims were not independently checked here. A local version would require substantial rewriting to avoid reintroducing the user's unwanted defensive/proof burden. Existing `writing-for-agents` plus the parent's constructive method prompt can supply the useful task-contract ideas without a fifth skill.

**Decline installing Anthropic's whole Claude API skill for prompt engineering.** Its actual pinned tree has no dedicated generic `prompt-engineering/SKILL.md`. [claude-api/SKILL.md](https://github.com/anthropics/skills/blob/dbd4588f9e1033efb41dad4bef2f7947c8993d44/skills/claude-api/SKILL.md) has extremely broad LLM-shaped triggers and provider-specific API/model defaults. It would be a poor fit for a Codex research workflow. The [prompt-audit reference](https://github.com/anthropics/skills/blob/dbd4588f9e1033efb41dad4bef2f7947c8993d44/skills/claude-api/shared/prompt-audit.md) offers useful selected principles: preserve source-specific hard requirements and reasons, separate stale boilerplate from real constraints, audit source text as data, and scope before edits. Its model-dependent prompting recommendations are not evidence for changing this project's requested model or reasoning effort. Opening sections only were read; no complete audit of that 49 KB reference is claimed.

**Defer `OthmanAdi/planning-with-files` and broader suites.** No source audit or license conclusion for that repository in this bounded batch. Parent reports existing PLAN/STATE and Matt planning/handoff skills; a second planning file scheme or hooks need a demonstrated gap before installation. Similarly, no hypothesis-generation/runtime-heavy K-Dense suite is recommended from names alone.

## Installation handoff and limits

Root may install up to the four selected skills after adapting them to the boundaries above, retaining a small upstream notice and the pinned SKILL source. References can be kept as optional reading, but copied links must resolve locally or remain explicit pinned upstream links. Omit scripts and runtime scaffolds. Do not auto-import unrelated sibling skills or follow framework setup examples.

Recommended operational mapping: existing wayfinder locates project entrypoints; PLAN/STATE owns current execution; PROJECT_MEMORY and decision indexes own durable knowledge; context-compression updates existing handoffs; filesystem-context stores evidence and routes targeted reads; scientific-brainstorming supports explicit equation/algorithm improvements; existing to-spec/to-tickets handles accepted implementation steps. This audit does not verify installation compatibility by execution, certify all upstream claims, or establish that these skills improve scientific output. It provides a small source-grounded instruction set with controlled overlap and concrete adaptation choices.
