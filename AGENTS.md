# VirtualST_Methods — Active Project Rules (V2 Clean Reset)

Sole active workspace: `C:/Users/fsy/Desktop/VirtualST_Methods`.
Communication with user: Chinese. Code, file names, metrics, and technical docs: English.

## 1. Strict Anti-Regression Rules (Mandatory)
- **Ignore legacy clutter**: `archive/legacy_v001_v059/` and `work/_legacy_temp_v001_v059/` are frozen read-only history. Do NOT load old `PLAN.md`/`STATE.md`/`DECISIONS.md`/`ScientificGraph`/`hub0XX`, do NOT inherit old 72-spot/deferred-real-fit rules, and do NOT clone packages into `*_v001`/`*_v002` folders.
- **No silent assumptions or defaults**: Any choice not explicitly fixed in the current task prompt (gene panel, filtering, normalization, target transform, split, loss, regularization, seed) MUST be explicitly declared in an `Assumptions & Choices` table. If an ambiguity materially changes conclusions, stop and report it rather than silently guessing.
- **Real data first, zero toy-only acceptance**: Never treat synthetic/toy tensor unit tests as scientific progress. Every model or diagnosis must inspect actual real data distributions (shapes, zero fraction, library size / patient shift, outliers, per-patient & per-gene error breakdown).
- **Clean modular architecture**: Active code lives ONLY in `src/virtualst/{data,baselines,models,eval,server,tournament}/`, CLI entrypoints in `scripts/`, minimal interface/leakage tests in `tests/`, and compact reports/metrics in `results/`. Start from `README.md` and `PROJECT_INDEX.json` for the locked research priorities and active entry points.
- **Zero temporary clutter**: Put ephemeral caches/intermediate dumps only in `work/tmp/` and clean them up when done. Never pollute repo root, `src/`, or `results/` with scratch files.
- **No defensive bloat**: Implement the real scientific operation cleanly and simply (<300 lines per core module where reasonable). No speculative fallback layers, no bureaucratic checklists, no boilerplate disclaimers.

## 2. Scientific & Validation Discipline
- **Goal**: Develop a genuinely novel, physically/biologically identifiable H&E -> spatial transcriptomics algorithm (Nature Methods standard) that delivers BOTH a substantive new mechanism AND clear empirical gains over matched-information strong baselines on real multi-patient held-out cohorts.
- **Patient-level independence**: Always split and aggregate metrics by patient/donor (never leak slides or spots of the same patient across train/test). Keep inference strictly H&E-only (no query RNA, no query library size, no query-fitted offsets).
- **Protected data**: Never modify or delete `data/`. Read exact paths from `DATA_MANIFEST.json`.

## 3. Model & Quota Discipline
- Default model: `gpt-6.2-sol` (`high`). Escalate to `gpt-6.2-astra` only when explicitly instructed for hard mathematical/architectural derivations.
- Subagents are permitted only for clearly bounded, non-overlapping subtasks; never spawn open-ended literature/PDF reading loops.
