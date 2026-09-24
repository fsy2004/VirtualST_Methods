# B11 results: a safe completion bound without a demonstrated net gain

2026-09-24. These are computational development results on fixed artificial rational inputs. They are not patient-level efficacy, a novelty result, or a whole-slide performance claim.

## Decision

The node-conditioned energy bound passed the checked safety cases but did not outperform the strongest matched comparison in this panel. The revised ancestor-dual transport also failed the net-gain gate. Retain both versions as negative computational evidence and reusable certificate components; neither is promoted to the N3 main algorithm. N3 reliable spatial molecular queries remains the selected research direction.

## What was changed and tested

The candidate preserves the complete original query factor B, signs, margins and positive rational weights. It uses a verified dual on a forced attack subset to lower-bound the residual energy needed for any strictly bad completion. The baseline has the same normalized-energy inequalities, exact primal/dual/Farkas checks, warm starts, factorization, cache, branch order and incumbents. A cached direct enumeration comparator is included. The independent exact oracle is separate from all three proposal methods.

The first version computed a node QP before the additional completion bound. On correlated6 it reduced QP calls from 35 to 22 but was slower overall. The second version carries an ancestor dual into a child, charges newly forced residual constraints, and tests the bound before proposing a child QP. The baseline also receives cheap-bound-first ordering. This is an adaptive revision after run01, documented before run02 in run02_amendment.md; the panel and timing schedule did not change.

Eight systems and 37 reports cover diagonal heterogeneity, the calibration-leaf failure, original correlated residuals, antipodal constraints, general correlation, mixed signs/margins, unequal weights and near collinearity. Each arm ran three repetitions with rotated order. Construction and rational verification are included; common module imports are excluded. Zero invalid intervals or false releases were observed against the oracle at the registered radii. This finite check supplements the algebraic argument; it does not prove safety for arbitrary code inputs by testing alone.

Five targeted behavior tests additionally check all 54 small ternary branch allocations and their feasible ancestor duals, strict weights, original correlated geometry, interruption at several budgets, zero rows, antipodal constraints and frozen-system guards. The initial antipodal assertion failed because warm-started OSQP returned an infeasibility vector that failed exact Farkas verification. An exact antipodal-pair certificate was then given to all three arms; the failed log and original source are preserved. An unverified solver status never became a certificate.

## Run02 paired timing summary

Median total milliseconds include one solver construction and all reports for the case. These short local timings with three repetitions are exploratory and have no formal uncertainty estimate. No tiny timing difference is treated as a scientific improvement.

| Case | Strengthened generic search (ms) | Candidate (ms) | Direct enumeration (ms) | Generic / candidate QP calls |
|---|---:|---:|---:|---:|
| diagonal6 | 14.075 | 16.406 | 15.081 | 11 / 11 |
| calibration_leaf6 | 32.294 | 32.426 | 32.715 | 11 / 11 |
| cross_local2 | 8.904 | 7.713 | 6.296 | 3 / 3 |
| antipodal4 | 8.682 | 14.204 | 4.377 | 5 / 5 |
| correlated6 | 33.125 | 31.302 | 16.558 | 35 / 24 |
| mixed_sign6 | 13.662 | 21.971 | 26.377 | 9 / 8 |
| unequal6 | 11.301 | 16.060 | 16.044 | 7 / 7 |
| nearly_collinear6 | 19.111 | 18.534 | 14.330 | 20 / 17 |

Candidate run02 was slower than the faster comparator in every case by the recorded median. Correlated6 improved over the strengthened branch-and-bound median but remained about 1.89 times the direct-enumeration time. On nearly_collinear6, ancestor transport saved three QP calls but left one interval nonexact while direct enumeration returned exact bounds for all five reports. These observations fail the registered computational improvement criterion. Calibration uses an upper bound on J for each genuinely bad full report, then their maximum; observed error labels must not restrict the attack search to observed failed queries. A separately registered post-comparison check reused run02 intervals and compared 96 family T intervals against exact_family_score (eight systems, four fixed masks, three arms); all contained the exact T. The diagonal suffix-error example retained full-report J=9/4, while incorrectly limiting attacks to observed errors would give 3. This is a finite mathematical check, not a patient-calibration experiment.

Peak native memory was not instrumented, so no memory-gain claim is made. The search remains a finite explicit-bank reference, with a 16-query implementation guard; this is not proof of scaling beyond the measured cases. Both negative versions and all three timing repetitions remain visible.

## Resource record and next method decision

Run01 measured 0.593750 CPU seconds and 1.534506 wall seconds; run02 measured 0.359375 CPU seconds and 1.820695 wall seconds inside their comparison runners. Test/import accounting is separate in the test receipts. CPU resolution is coarse on this host. No real fitting, GPU, server, package installation, weight acquisition or additional performance search occurred.

The next algorithm decision must address the cost of constructing certificates and the actual report-family decision problem. Merely adding tighter per-node inequalities or more timing repetitions is not justified by these results. Prepare a bounded comparison of a family-level decision or primal-dual strategy only after stating a difference from direct QP/CRC with the same reuse; preserve all B11 cases as regression and negative controls. A public-data dependency cannot substitute for this method redesign. Real independent patients are still required before any claim of retained molecular utility.

Later plan update (D036): outputs/B12_DESIGN_ENTRY.md makes the next hypothesis concrete as geometry learning for calibrated report utility, with the strong predictor and best direct solver held fixed. It supersedes the provisional next-strategy wording above. B12 remains unexecuted; its generic direct-CRC identity/absorption gate precedes any implementation.

## Public-source preparation completed in parallel

The official ST-Net Mendeley v5 landing, file API and metadata were reread. All 273 filename/size/content-hash declarations and the metadata bytes match the prior B07 record. The metadata contains 68 sections and 23 source patient labels. The full source file list declares 758,214,615 bytes; the image/count/spot-coordinate core declares 757,994,033 bytes, plus 7,857 bytes for metadata. This is an acquisition manifest, not a scientifically selected cohort or an acquired raw dataset. Source: [Mendeley v5](https://data.mendeley.com/datasets/29ntw7sh4r/5).

manifests/public_data_b11.json now binds every core component to source patient label, section, role, version, URL, destination, declared bytes and SHA-256. The landing states CC BY 4.0. The patient/block independence audit, source overlap, original JPEG-coordinate transform, physical scale, lawful strong representation and pretraining lineage, four independent patient roles and scientific run budget remain unresolved. No raw image/count/coordinate file was downloaded in B11.

## Auditable artifacts

- experiments/B11_completion_search/config.json and run02_amendment.md: fixed design and recorded adaptive change.
- experiments/B11_completion_search/run01/result.json and run01/sources/: first result and executed source snapshots.
- experiments/B11_completion_search/run02/result.json and run02/sources/: second result and exact executed source snapshots; final private-helper/strict-JSON cleanup has separate test receipts.
- experiments/B11_completion_search/tests_initial.txt, tests_final.txt and tests_run02.txt: failed and successful behavior checks.
- src/n3_completion_search.py and tests/test_n3_completion_search.py: active revised implementation and tests.
- manifests/public_data_b11.json and literature/search_b11_sources.jsonl: three official-source reads; 203,086 metadata bytes cached, no keyword search.

The independent implementation review inspected all 333 stored run02 report intervals and found no release-safety defect in report(). Its two narrow interface/JSON findings were resolved as recorded in outputs/B11_IMPLEMENTATION_REVIEW.md. Strict-JSON result_portable.json derivatives retain explicit infinite bounds while the original raw outputs remain unchanged. The final source passed five targeted behavior tests; no performance claim is assigned to the cleanup revision. A fresh local reproduction can use `python -m src.run_b11_completion_search --output work/b11_reproduction_new` under a registered run budget; an existing output directory is refused.
