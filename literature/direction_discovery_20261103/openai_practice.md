# OpenAI scientific innovation practice: bounded primary-source audit

Checked on 2026-11-03. This audit follows identified official cases and their accessible primary-source chains. It is not an exhaustive census of 2026 publications, a reconstruction of private prompts, or independent verification of scientific results. No experiments, installations, model calls, or canonical source edits were performed.

## Search scope and current coverage

Queries: `site:openai.com science discovery FrontierScience prompts 2026`; `site:openai.com science Navier Stokes 2026 transcripts code`; `site:openai.com science discovery 2026 prompts github`. Additional discovery followed the Science index, paper bibliographies, and official paper/code links. Search results were treated as leads; the table records actual reading depth.

| Source | Sections actually read | Prompt availability and limits |
|---|---|---|
| [early_science](https://cdn.openai.com/pdf/4a25f921-e4e0-479a-9b38-5367b47e8fd0/early-science-acceleration-experiments-with-gpt-5.pdf) | 89-page paper: searched prompt, chatgpt.com, github; read matching contexts pp.8,12,38,54,65–66 and bibliography | Exact selected prompts printed in paper; whole paper/proofs not audited |
| [first_proof](https://cdn.openai.com/pdf/26177a73-3b75-4828-8c91-e8f1cf27aaa0/oai_first_proof.pdf) | Appendix A, printed pp.69–72, A.1–A.4 | Public templates are post-deadline programmatic approximation, not original manual transcripts |
| [first_proof_context](https://openai.com/index/first-proof-submissions/) | Official process and correction paragraphs | Human selection, expert input; problem 2 subsequently judged incorrect |
| [spears](https://cdn.openai.com/pdf/1c108ff1-863e-4a42-b970-a8474dcb8dd1/brian-spears-burn-wave-gpt-convo.pdf) | 111-page transcript: opening brief; printed p.41 and p.54 interventions; later code presence | Actual selected conversation turns read; no independent numerical reproduction |
| [january](https://cdn.openai.com/pdf/f4b4a5da-b2de-418d-9fcd-6b293e9dc157/oai_ai-as-a-scientific-collaborator_jan-2026.pdf) | 20-page report: introduction, pp.5–8 and pp.11–13 | Workflow/usage report, not full prompt or orchestration disclosure |
| [frontierscience](https://openai.com/index/frontierscience/) | Official benchmark scope and limitations | Does not measure genuinely novel hypothesis generation or physical experimental interaction |
| [navier_process](https://openai.com/index/navier-stokes-solution/) | How we found the proof and concurrent-work sections | Process description; complete original prompts not publicly established |
| [navier_paper](https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf) | 166-page PDF retrieved, not proof-audited | Retrieval is not independent theorem verification |
| [navier_code](https://github.com/openai/NavierStokesAndEuler) | README and file tree | Lean result formalizations and checking instructions; not agent orchestration code; not built |
| [geometry](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) | Official discovery account | No exact user prompt recovered |
| [geometry_remarks](https://cdn.openai.com/pdf/74c24085-19b0-4534-9c90-465b8e29ad73/unit-distance-remarks.pdf) | 19-page companion: opening, provenance and process footnote | Human-digested verification; reported one-shot mathematical generation followed by exposition edits |
| [physics](https://openai.com/index/new-result-theoretical-physics/) | Official process description | Candidate formula, later proof and author verification; no original user transcript recovered |
| [physics_paper](https://arxiv.org/abs/2602.12176) | Abstract and version history | Not full mathematical audit |
| [chemistry](https://openai.com/index/ai-chemist-improves-reaction/) | Official process and linked-record description | Explicitly describes abridged/rewritten reasoning record |
| [chemistry_paper](https://cdn.openai.com/pdf/7136bb75-6d47-4834-8fff-c07c0e06708a/tempo-improves-generality-and-decreases-oxidative-deboronation.pdf) | 20-page PDF retrieved; prompt locator search | Not a complete experimental or prompt audit |
| [chemistry_record](https://cdn.openai.com/pdf/609ab000-868b-4d20-9b5b-b5bab8c5bf3a/blogpost_cot.pdf) | 15-page record retrieved; user-prompt locator search | Rewritten/abridged record, not raw CoT or exact user conversation |
| [protein](https://openai.com/index/gpt-5-lowers-protein-synthesis-cost/) | Lab-in-loop and executable-experiment validation sections | Experimental optimization; full prompt/data chain not audited |
| [guidance](https://developers.openai.com/api/docs/guides/reasoning-best-practices) | How to prompt reasoning models effectively | Contains historical o-series examples; not basis for changing project model policy |
| [science_index](https://openai.com/science/) | Current four linked case routes followed | Navigation inventory, not complete 2026 publication census |

Early-science bibliography shared conversations were individually opened. Five returned a title but zero readable lines; the Zhivotovskiy link returned `400 Timeout fetching`. These pages are not counted as transcript reads. Exact URLs and outcomes are in the paired JSON. Coester's two bibliography entries duplicate the same URL. The Spears PDF initially timed out but a retry succeeded; its final status is accessible and selectively read.

## What the public prompts and processes actually establish

**Early science:** selected prompts are printed directly in the 89-page paper. The symmetry example (p.8) first failed, then used a simpler flat-space problem before revisiting the original. The immune-cell example (p.12) supplies experimental conditions and a figure. The integration example (p.38) specifies coordinate conventions, parity, an acceptable asymptotic fallback, and prior literature. The mathematical examples (pp.54,65–66) explicitly acknowledge human observations and more concrete constructions. Exact short excerpt: “What are the Lie point symmetries of (I.2)?” (p.8). These support contextualized scientific tasks and intermediate scaffolding, not a universal discovery recipe.

**First Proof:** Appendix A describes seed approaches, full solution construction, proof/reference checking, repair, and typesetting. A.3.2 allows a new approach when repair is impossible. Exact excerpt: “Keep working hard until you have a complete and rigorous solution.” (p.70). The appendix is a post-deadline programmatic approximation of earlier manual work. Its fixed candidate count and revision cap are experimental choices, not project requirements. Official correction of problem 2 shows why self-review and confidence cannot certify correctness.

**Spears transcript:** the actual long-form conversation contains a broad model-building brief and repeated human interventions about unclear trends, numerical resolution, and assumptions. Exact excerpt: “I'm not sure the trend is clear. Repeat with a finer grid overall” (printed p.41). This illustrates expert-directed numerical investigation; attractive plots do not independently establish a scientific mechanism. Only selected turns and code presence were inspected, not every calculation.

**2026 cases:** the Navier–Stokes account describes alternative problem formulations, related easier problems, intermediate-result feedback, cross-group consolidation, and subsequent formal checking. Public Lean artifacts encode results; they are not the discovery system's orchestration source. The geometry companion describes one-shot mathematical generation followed by human-assisted exposition, so multiagent orchestration is not established as necessary for every success. The physics case separates a candidate formula from proof and author verification. Chemistry's released reasoning record is explicitly rewritten/abridged. Protein production is an experimental optimization loop with feasibility checks; that alone does not establish a new biological mechanism. These are attributed process accounts, not independently reproduced outcomes.

The January report supports combining general reasoning with authoritative retrieval and specialized scientific tools. FrontierScience explicitly leaves novel hypothesis generation and real physical experimentation outside its scope. Official prompting guidance favors clear goals, constraints, and success criteria; it does not justify requesting private reasoning traces or overriding the project's model policy.

## Transfer to VirtualST: original project brief

The following is an original project prompt, not a company prompt quotation:

> Reconstruct the scientific problem of learning spatial molecular structure from tissue images under H-only deployment. State the prediction target, observable information, and non-identifiable components. Search primary methods across relevant fields, including inverse problems, statistical physics, control, information theory, and clinical measurement where their mechanisms genuinely match. Develop promising directions into complete constructions: variables, observation model, objective, training and inference, assumptions, and failure cases. Do not stop at module names, a fixed idea quota, or a novelty score. Identify the critical claim or smallest counterexample that determines whether each construction can work. Use existing evidence and mathematical reasoning to repair the construction; branch explicitly when a repair changes its scientific assumptions. Preserve the established native20 constraints without treating existing RFF or teacher modules as the boundary of innovation. State what remains undecidable without real data and which independently checkable result would justify the next authorized experiment.

Proposed project graph (design inference): scientific question and information boundary → cross-field primary mechanism → complete candidate construction → critical dependency and counterexample → repair or reconstruction → independent mathematical/factual check → authorized real validation. A related easier problem can contribute an intermediate mechanism. Each node should retain parent assumptions, sources, falsification conditions, and reasons for revision. Cross-branch sharing should transfer checked results and failure conditions, not confidence scores.

## Failure modes and stopping

Renaming familiar methods is not a new construction. A model agreeing with its own proof is not an oracle. Fixed candidate counts or iteration budgets do not establish maturity. A benchmark score is not evidence of new hypothesis quality. Numerical acceleration and engineering optimization should be distinguished from a validated new scientific claim. Repeated repair without new information should expose its unresolved dependency.

Stop a branch when its claim has appropriate evidence, a critical premise is falsified, or a specific external information requirement is identified. Preserve an honest unresolved status when necessary. Public evidence does not provide a complete private company prompt library or executable universal discovery system.
