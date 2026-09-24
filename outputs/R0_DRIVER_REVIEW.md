# R0 driver integration review

2026-09-25 (Asia/Shanghai). Independent read-only review by Astra; no source edits, network access, source RNA values, fits, or tests. Scope: `src/run_r0_stnet.py` against the frozen R0 protocol and the current readout/geometry contracts. Full mandate/PLAN recovery, live state/decisions, source, and relevant synthetic test definitions were read. N3 and the scientific protocol remain unchanged.

## Decision

Two integration issues require resolution before the real run. The root accepted both and assigned repairs; this review does **not** claim those repairs have been implemented or tested. No additional blocking denominator, role-isolation, score, shared-cost, or inversion-matching error was identified in the inspected snapshot.

### R0-D1: Missing residual truth aborts the entire completed readout

`r0_geometry.py:195-201` raises `ValueError` when any residual-role patient has no complete four-region section. The driver calls `evaluate_fold` without availability handling at `run_r0_stnet.py:846-853`. Its outer exception handler at lines 923-930 then marks the run failed and rethrows. Point endpoints have only been computed in memory at line 838; their summary and the current fold's predictions are not yet saved. Consequently, this expected missing-truth condition can discard the usable point/query deliverable after all 40 ridge fits.

The frozen protocol instead makes that fold's geometry unavailable. Minimal fix: distinguish this specific availability failure using a typed exception or an explicit precheck, save its residual-patient/section reason, retain point outputs and the other folds, and make the unavailable geometry ineligible for the mechanistic gate. Do not catch general `ValueError`, arithmetic, or source-contract failures as benign missingness. The remedy needs no new scientific threshold or role reassignment.

### R0-D2: Count-cache storage is outside the enforced derived-output ceiling

`_cache_counts` (lines 543-580) creates source-bound all-assay matrices under `count_cache_dir`. `derived_bytes` (794-795) counts only files immediately inside `output_dir`; it excludes these caches and the separate summary. Cache creation has no storage ceiling. Therefore the existing one-GiB readout-output check is not a bound on all new derived storage.

Minimal fix: keep the scientific output ceiling, but prospectively register an independent count-cache ceiling, conservative preflight estimates from retained rows/header widths and possible integer width, and actual on-disk accounting including reused/partial cache files. Check before allocation and retain a failure receipt. The root selected a separate three-GiB cache resource entry; its implementation was pending at review close. Include the summary/receipt in output accounting or explicitly reserve a small bounded allowance. This is a resource clarification, not a scientific protocol amendment.

## Contracts checked without another identified blocker

- **Missing truth and patient weighting:** lines 633-647 restrict MAE/missed-contrast denominators to finite observed contrasts and threshold errors to issued, observed claims. Unknown truth is not a correct outcome. Genes are averaged within a section, then sections within a patient (677-700); patients are retained individually. H&E high-minus-low uses only patients with both evaluable groups (694-706). Main-versus-mean MAE uses all truth-available queries, not only issued claims.
- **Training boundary:** `run_readout` selects genes/scalers on mean-fit only, tunes the three fixed penalties on separate patients, and refits fit+tuning using the frozen scalers. Library totals use every assay gene, while target availability uses the common header intersection. Section-mean embeddings use image features only. The driver's H&E distances use mean-fit feature scales, and its lower weighted median uses mean-fit patients/sections/three contrasts without gene replication (595-620).
- **Geometry and controls:** only residual-role errors fit patient-balanced first/second moments. Bias correction uses centered residual moments; smoothing has its own residual fit. The driver requests exactly raw, bias-only, and smoothing-only variants (846-849). Unknown report truth remains unknown; numerical scores are not certificates.
- **Shared support and inversions:** one 16-mask cost table per section is reused by all variants. Selection operates across genes with union support and strict `J > q`. Inversions use equal-size reports, the same gene and section, an eta-bad versus all-correct alternative, and their identical minimal common support. `_geometry_summary` intersects the exact report-pair signature between propagated diagonal and half-shrinkage within each variant (727-768); it allows different pairs across variants. Feasible-pair counts remain separately available, so absence of pairs cannot establish absence of a defect.
- **Source binding and roles:** preflight verifies catalog, protocol, QC, encoder receipt/checkpoint/license/code/transform and embedding hashes; exact retained IDs, source XY/grid, patient IDs and assay headers are checked. Count-cache values are rechecked against verified source rows. The deterministic five-fold roles are frozen before count-value fitting. This binding relies on the separate RNA-blind visual/QC ledger for structural exclusions and capture-area construction; it does not validate original registration or encoder pretraining nonoverlap.
- **Fit budget:** two arms times three penalties plus one refit times five folds equals 40 fits; readout enforces this count. The driver charges source loading, readout, geometry and writing to its 1,800-process-CPU-second budget with cooperative checkpoints. Checkpoints are not a hard preemptive timeout within an individual operation.

## Remaining delivery limits

The compact summary contains the inputs to the frozen overall decision but does not itself calculate the final conjunction: positive patient-mean MAE improvement, six qualifying patients across three folds, and positive H&E effects in three evaluable folds. Apply this fixed rule explicitly at result reporting; do not substitute a median MAE improvement. Full fixed-q per-section selections are saved in fold artifacts; any later patient utility aggregation must preserve equal-section/patient weighting and unknown denominators. These are reporting requirements, not additional fits.

The source hashes in `experiments/R0_STNET/driver_review.json` identify this review snapshot. Repaired code needs a targeted integration check before execution. No real-data defect, method gain, finite calibration guarantee, or scientific completion is established by this review.
