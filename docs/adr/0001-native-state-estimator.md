# ADR 0001 — Concentrate the next method in a native-state estimator

Status: proposed research architecture, 2026-10-14; linked to D159. User final scientific mainline remains reserved.

Context: existing readers/runners bind historical markers, patients and gates. The new hypothesis needs jointly learned tissue states and a native count observation, while preserving a strong direct comparison.

Decision: specify one estimator owning all operator/solver/decoder learning; keep cohort identity and observation units separate; use one finite development runner for matched estimators. Preserve historical code/results in place and change active navigation. First model equations: knowledge/tissue_state_model_20261014.md.

Consequence: faster method iteration with fewer orchestration edits and no wholesale migration. Extra adapters and infrastructure are added only when used. If the scientific direction changes, replace the estimator/observation contract rather than rewriting source identity or historical evidence.
