# D405 — Scientific discovery prompts: inspectable operations and failure experience

## V048 original AlphaEvolve reading / 2026-11-08

Read all44 pages of the [Google DeepMind white paper](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/AlphaEvolve.pdf), including all appendices, code diffs, proof, result tables and references; visually inspected pages6/18/41/43/44. Exact source SHA is3bd3647f94fcd7b29c7c197585dfaf42127db79999222cba6a8cb9d5abc1583e. This updates the historical reuse-only depth below. The linked result notebook/verification code remains a separate unread artifact, and Figure3 explicitly contains abbreviated illustrative prompts rather than a complete campaign prompt release.

The central search variable can be a construction, a constructor, a search algorithm, or a search algorithm paired with an intermediate construction. This choice changes the search bias: compact constructors may favor symmetry, while tailored search procedures can refine asymmetric configurations. For the mathematical examples, each new procedure receives the preceding construction and a fixed compute budget; different procedures can therefore contribute different stages of an eventual solution. This is more specific than repeated idea generation. The prompt contains the current program, selected earlier programs, executed scores/output, problem context and optional evolved instructions. The database balances preservation of useful solutions with diversity rather than retaining only one winner. These are operations to consider after the current full-source learning, not authorization to launch new experiments or an agent population.

The evaluator determines what the loop can establish. Matrix-product candidates are rounded and checked as exact tensor decompositions; scheduling and tiling preserve a valid operation by their interface; compiler-IR changes are initially tested against a reference, with a separate reported human correctness check. A programmatic score can support a precisely checked property, while patient-level biological utility and mechanistic interpretation require different evidence. In VirtualST we should evolve or reconstruct a complete learning/inference operation under matched information and prospective evaluation, keeping the empirical endpoint fixed and avoiding repeated adaptive selection on held patients.

The ablation compares evolution, problem context, full-file scope, model capability and meta-prompt evolution on two task families, with three runs reported. It supports these components in that setup, not a universal causal rule for biology. The full tensor table retains two worse targets as well as matches/improvements. AppendixB4 also explicitly corrects an initially overlooked stronger prior construction, then reports a further improvement after adopting its refined approach. Prior art supplied a better construction to build on; it did not terminate development. The engineering cases separately test new workloads/shapes before deployment. This is a useful model for separating development feedback, independent evidence and the contribution of a changed algorithm.

Access date: 2026-10-31 (Asia/Shanghai). Status: RESEARCH_TRANSFER; no scientific execution or improvement claim. Input to V038's sole PLAN21.4/D405 reconstruction. The two scientific goals remain useful molecular/tissue/observation-native H-only ST and prospective REAL grouped native-count MSE improvement >=20% over the strongest distinct same-information comparator, including generic/removal controls. Both remain UNPROVEN.

## What changes the scientist's work

The fresh evidence supports changing the assignment's **object and acceptance surface**. A celebrated discovery agent's literal prompts can still preserve an initial idea, prioritize manuscript production, or permit an uninformative comparison. Asking it to be more creative, work longer, generate more ideas or inspect more papers does not resolve these defaults. Give the owner a complete scientific question and freedom to reconstruct the learner, then require a derived contrast in what the operation learns or predicts. This is our transfer proposal, not a measured causal effect of prompting.

The most useful new failure is AutoResearchClaw's own T10 audit: a complete, numerically traceable manuscript can contain conditions that all compute the same thing. VirtualST needs a mechanism-separating construction and a later real comparison; more registry entries alone cannot establish progress.

## Scope and provenance

Read live repository AGENTS.md, model_policy.json and the deep-research skill; checked dirty Git state and left it intact. Historical D403 primary_research.md supplied the already-read OpenAI FirstProof, Claude zeta, AlphaEvolve/FunSearch, co-scientist and distributed-biology context. Those are **reused historical depth**, not newly audited transcripts. This fresh pass targets public code prompts, author retrospectives, independent empirical experience and concrete failures. It is a targeted research pass, not a systematic review. Queries, URLs, versions, depth and exclusions are in d405_discovery_practice.jsonl.

No source, canonical policy, skills, Git state, scientific run, server, installation, dataset download, public post or external message was changed. Only the three assigned research files were written. Local scientific checks are described as proposals; none ran here.

## Actual prompts and code

### S1 — AI Scientist v1: template-conditioned creativity

The [original generate_ideas.py](https://raw.githubusercontent.com/SakanaAI/AI-Scientist/main/ai_scientist/generate_ideas.py), selected lines13–65 and loading loop, supplies experiment.py and previous ideas directly to idea generation. Reflections preserve the original direction unless a serious issue is found; numerical novelty/feasibility ratings and an unchanged-output completion marker structure the response. This is static code on unpinned main, not an executed prompt study.

**Transfer:** expose prior evidence but let reconstruction start from the scientific problem before seeing the parent's implementation. A self-rating is bookkeeping, not evidence that a substantive construction occurred. A familiar method remains eligible if its changed operation proves useful.

### S2 — AI Scientist v2: improved machinery can retain local-edit defaults

GitHub API resolved main to `96bd51617cfdbb494a9fc283af00fe090edfae48` (committer date 2025-12-19). Reopened [pinned ideation code](https://raw.githubusercontent.com/SakanaAI/AI-Scientist-v2/96bd51617cfdbb494a9fc283af00fe090edfae48/ai_scientist/perform_ideation_temp_free.py), selected lines25–113. It connects literature search to hypothesis, experiments and risks, but reflection retains the original idea's spirit. The [manager](https://raw.githubusercontent.com/SakanaAI/AI-Scientist-v2/main/ai_scientist/treesearch/agent_manager.py), selected lines137–160, separates implementation, baseline tuning, creativity and ablation; baseline tuning prohibits architecture changes, and dataset counts are prescribed. These defaults are unsuitable as VirtualST innovation criteria. Preserve tool-grounded questions and lineage; replace template loyalty with complete fit/query reconstruction. The causal contribution of any individual prompt clause was not isolated.

### S3 — AI Scientist v2: a fallback is not a scientific ablation

The [parallel_agent.py](https://raw.githubusercontent.com/SakanaAI/AI-Scientist-v2/main/ai_scientist/treesearch/parallel_agent.py), selected improvement/ablation sections and lines1745–1800, asks for component removals and tracks prior ablations. Yet after parsing failures its ablation fallback returns adding a layer while its log mentions removing dropout. This is a static semantic inconsistency, not a reproduced runtime defect. **Transfer:** the scientific owner should verify that a control actually removes the claimed operation and that condition implementations differ where intended. Labeling a branch “ablation” cannot establish that. The experiment driver saves node/stage summaries, useful for provenance but insufficient to judge scientific novelty.

### S4 — AutoResearchClaw: publicly inspectable 2026 prompt bank

GitHub API resolved main to `be4ba4755bf1b52220f25e13b2293b5956590070` (2026-08-19). Read selected [pinned default templates](https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/be4ba4755bf1b52220f25e13b2293b5956590070/prompts.default.yaml): hypothesis generation requires rationale, measurable prediction and failure condition; review checks claims against actual evidence and trial counts. Conversely, writing templates impose section minimums and prohibit shortening revisions; sandbox examples steer toward small NumPy experiments. **Transfer:** retain falsifiable questions and claim-to-evidence checks; remove manuscript-length, proposal-count and toy-experiment completion criteria. These defaults do not establish the paper's exact experimental prompt version.

The separate [hypothesis skill](https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/.claude/skills/hypothesis-formulation/SKILL.md), read in full, emphasizes competing explanations and distinguishing predictions. Its hypothesis-count quota is not imported. A predictor's group-risk gain does not establish an intervenable biological cause.

## Measured and retrospective experience

### E1 — Independent AI Scientist v1 evaluation

[Beel, Kan and Baumgart, arXiv:2502.14297v1](https://arxiv.org/html/2502.14297v1), 20 February2025; read setup, experiment and manuscript sections. This independent study used GPT-4o and a CPU FunkSVD pipeline, so it does not evaluate present models or v2. Five of twelve ideas failed to execute. Their e-fold example intended to vary a parameter but held it fixed and did not rerun its baseline; four of seven manuscripts contained incorrect or hallucinated numerical results. The small, task-specific study supports auditing implementation and scientific contrast, not a universal impossibility claim. The authors' broad conclusion against autonomy is stronger than this bounded setup alone establishes.

### E2 — AutoResearchClaw's 2026 self-audit

[arXiv:2605.20025v1](https://arxiv.org/html/2605.20025v1), 19 May2026; read §3.3–3.4, Appendix B and G–I selections. In T10, full autonomy logged 51 metric keys but eight CV strategies all returned identical zero bias/variance; checks warned, yet the run continued. CoPilot's intervention specifically demanded distinguishable contrasts and bounded computation. This is author-reported, selected case evidence, not an independent replication or proof that another model can replace human judgment. The paper also separates runtime recovery from hypothesis repair and reports several upstream causes collapsed into one drafting-stage failure. Transfer: a traceable number needs a scientifically meaningful contrast; classify the failed joint before repair.

### E3 — FARS: scale still leaves evidence failures

[arXiv:2606.31651v1](https://arxiv.org/html/2606.31651v1), 30 June2026; read §3.1–3.3 and selected §5.3 audit passages. FARS uses persistent artifacts and a machine-readable execution contract, preserving negative trajectories. It also chooses the best available proposal after repeated failed automated review. In its author-run review study, 124/282 reviews mention an integrity failure mode; these are **reviews**, not 124 independently failing papers. The paper distinguishes formal integrity flags from methodological weaknesses. Full FARS prompts and public project code were not audited here. Transfer: do not equate a circuit breaker's selected draft with maturity; root must inspect load-bearing source/outputs and failure scope. An execution contract becomes appropriate after a complete scientific mechanism, not as a shortcut through its construction.

### E4 — Kosmos: designer experience and its caveats

The [5 November2025 launch retrospective](https://advances.edisonscientific.com/research/announcing-kosmos/), caveats/time-estimation sections, acknowledges rabbit holes and statistically significant but scientifically irrelevant findings. Its months-saved estimate comes from beta-user estimates, not measured elapsed human work. Do not import it as a productivity fact for VirtualST.

The [18 May2026 designers' retrospective](https://advances.edisonscientific.com/research/how-we-built-kosmos/), lines9–20, describes moving a persistent predictive world model into a collaborative code-writing agent, replacing bespoke tool routing with a documented software environment. This is first-party design experience, not a public system-prompt release or isolated test of world-model effectiveness. Transfer: retain explicit predictions and evidence that updates them, rather than accumulating disconnected reports. Neither page licenses additional infrastructure or downloads.

### E5 — Practitioner experience with visible failures, not vendor validation

[Erdős Problem a Day's guide](https://erdosproblemaday.com/guide), read main instructions/failure catalogue, recommends a precise statement, independently recomputed constructions and cold refutation. Its admitted failures include a load-bearing lemma assuming the target and an incomplete configuration list. Its [about page](https://erdosproblemaday.com/about) identifies Patrick White, a non-mathematician, and AI checking/attempt generation. These are firsthand, AI-assisted accounts; the site's own labels are not independent expert verification.

The [attempt ledger](https://erdosproblemaday.com/progress), header and selected correction entries, reports 616 attempted while the guide still says595. Its header reports zero “closed by us”; “closed” includes others' results checked by the site. The #1063/#1151 entries disclose overclaiming and stale-status mistakes. Counts are dated page claims, not an audited discovery yield. No solver certificates or full proof corpus were replayed. Transfer: independently reconstruct a critical operation, test the checker on known good/bad cases, and preserve corrections without turning finite checks into general claims.

### E6 — First-person scientific values require accurate attribution

[How AI does, and does not, change the way I do math](https://terrytao.wordpress.com/2026/09/29/how-ai-does-and-does-not-change-the-way-i-do-math/), 29 September2026; read main post. It is a **Rachel Webb guest post hosted by Terence Tao**, despite the site's author label. Webb describes using broader access to known mathematics to explore larger research possibilities while retaining an interest/understanding criterion. It is personal perspective, not a benchmark or a published discovery prompt. Transfer: ask what new tissue/molecular/observation behavior becomes learnable and useful; technical correctness and larger throughput alone do not settle the scientific question.

## Integration recommendation

Use d405_discovery_prompts.md as original project-specific briefs, not copied magic words. Root should hand a reconstruction owner the estimand, admitted information and real failure evidence before the inherited preferred equations. Require the changed whole learner and a mathematical separating regime, including a regime where it loses. Preserve alternatives and repairs until the mechanism is coherent; avoid preset idea quotas, tiny-edit quotas or familiar-method novelty vetoes. Root integrates the repair into dependencies.

When the mechanism is ready, the later prospective REAL contrast remains against the strongest distinct same-information comparator and generic/removal controls at the correct grouped native-count endpoint. Distinct code names and many metrics do not establish distinct operations. No result here authorizes the held S0 pilot, restarts an old experiment queue, establishes >=20%, or substitutes prompt research for scientific construction.
