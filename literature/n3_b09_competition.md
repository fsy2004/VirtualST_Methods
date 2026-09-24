# B09/N3: strong comparator, distinguishable contribution, and real-experiment gate

**2026-09-19; D028/D029; independent competition/feasibility review.** This agent wrote only this file and its search log. Findings are an audit and experiment design, not N3 efficacy, speed, or novelty. The full original request and SHA-256 were checked; PLAN v1.7, STATE, v0.3, and current Git controlled the review. The `env-resume` flow was used, with no relevant memory hit.

## Verdict and decisive comparator

**Duality in a shared query space, certificate reuse, shared constraints, and branch pruning can form a sound computational prototype, but alone do not establish a new statistical mechanism.** Given the same `L`, queries, margins, allowed report family, and exact score, the field primal and query dual represent the same attack. Exact solutions must give identical `T`, `q`, and releasable reports. The computational version's falsifiable possible gain is tighter safe bounds within a time limit, a larger tractable report family, and more retained measured-support information. Whether mature generic optimizers already deliver it is untested.

The first decisive baseline must have low-rank/shrinkage geometry, the same `F`/CRC, structured input, warm starts, legitimate factorization and subproblem caches, identical numerical verification, and the same overall time budget. Cold exhaustive search, independent marginal scores, and reject-all alone are too weak. If the direct solution performs as well, keep the simpler successful method and withdraw the complex mechanism explanation; the N3 problem itself remains.

## Exact strong-comparator contract

Let `B=diag(d) A L` with margin `m`. For a specified failed set `E`, the direct problem is

`I(E)=min_xi ||xi||^2, subject to B_E xi <= -m_E`.

Lagrangian algebra gives a global lower bound for every `lambda>=0`:

`D_E(lambda)=lambda^T m_E - (1/4) lambda^T (B_E B_E^T) lambda <= I(E)`.

Every validated feasible `xi` gives upper bound `I(E)<=||xi||^2`. Conditions for strong duality of a feasible QP belong in the specification; a single valid dual-witness lower bound uses only weak duality and does not require solver convergence or strong duality. This is direct algebra, not a project theorem. Projection onto the row space of `B` keeps all constraints without increasing norm, so query-space dimension reduction is another equivalent representation of the direct problem.

If an implementation reads only Gram matrix `G`, it must correspond to frozen `B B^T`. An exact certificate for an independently rounded `G` certifies only that rounded problem. Compute `G` exactly from original inputs or provide an error envelope. Storing `G` for `M` queries costs `O(M^2)`; avoiding spot dimension is not free whole-slide scaling. Account for sparse `A`, low-rank `B`, or matrix-operator paths and actual memory.

| Axis | Fixed factors | Baseline versus candidate | Supported inference |
|---|---|---|---|
| C0 exact consistency | `L/A/m`, weights, `eta`, `F`, all patient scores | Independent primal QP/small exhaustive cases versus dual/reuse oracle | Same numerical semantics should agree; disagreement is an implementation issue, not utility gain. |
| C1 same-geometry computation | C0 plus wall time per patient, CPU/thread/memory caps | Warm-start/cache generic QP with report search versus certificates/shared pruning | Bound gap, time to fixed gap, finite-budget `q` upper bound, reports and use; computational mechanism only. |
| C2 geometry learning | Score, solver, training patients/labels/representation budget | Diagonal and low-rank-plus-positive-diagonal/shrinkage covariance versus proposed new geometry | Independent-patient calibration/use differences; no new geometry was implemented here and C1 cannot substitute. |
| C3 score object | Geometry, `F`, predictor, numerical safety | Full-field/full-error score and same-`F` direct operation CRC | Max/sum are auxiliary; if `F` differs, a smaller `q` cannot be credited to method alone. |
| C4 actual use | Target/reference/measurement support/cost and risk semantics | Strong predictor + strongest C1/C2 direct method versus full N3, then repeat with a second strong predictor | Correct regional program differences, patient error tail, important regions missed. |

Count matrix construction, compilation, certificate validation, calibration, and deployment in cost; report cold-start and amortized multi-report times. A baseline may share global `B` and valid subproblem results. If the candidate has exact rational validation, send baseline primal/dual proposals through the same validator. Cache keys must at least bind patient/field, geometry, query support, margin, direction, and threshold version; radius-specific conflicts also bind `q` or its valid range. Do not reuse a numerical certificate across patients, or a conflict proved at an old small radius after increasing `q`.

## Inherited tools and the remaining opportunity

- [CVXPY Solver Features, warm start](https://www.cvxpy.org/tutorial/solvers/index.html#warm-start) explicitly supports starting from previous solutions and reusing factorization. Shared QP computation is mature generic capability, not standalone novelty. Documentation speed is not this machine's measurement.
- [OSQP solver documentation](https://osqp.org/docs/solver/index.html#infeasible-problems) describes primal/dual residuals, infeasibility certificates, tolerance checks, and polishing through active-set guesses and a linear solve. Strict-witness validation is a safety contract; generic QP is not certificate-free. A tolerance-level “infeasible” message is not automatically this project's strict release certificate.
- Query Gram, QP duality, monotone set containment, certificate caching, and branch-and-bound are inherited/direct algebra. The official SCIP conflicts page failed to load in this batch; this page cannot be cited as a checked account of a specific conflict algorithm. Earlier B08 generic-optimization conclusions were not strengthened by the failure.

**Falsifiable opportunity:** real spatial report families might have shared references, overlapping supports, and program relations that repeatedly reuse the same attack core. A small validated certificate set could then cover many reports, tighten calibration upper bounds, and reduce unresolved deployment decisions under equal time. Show task-structured amortized gain and use, not merely a new Gram representation.

Counterexamples to include are no shared reference/negligible overlap, matched marginals with changed correlation, a dense query graph, nearly singular geometry, strong local heterogeneity, many bad calibration reports, and certificates close to `q`. Synthetic cases check a computation explanation; real patients are needed for use. Fewer oracle calls only on favorable synthetic repetition do not establish whole-slide scalability.

Before execution, success is relational: at equal geometry/safety, reach the same gap with fewer **total** resources, or within fixed resources produce tighter valid bounds and more correct reportable information. Effect threshold and budget must be fixed from real input size and intended use; no arbitrary “2× faster” rule is set now. If a mature solver with equal caching absorbs C1 gain, that mechanism fails. Persistent reject-all because of loose computation must be traced to numerical/combinatorial tightness, not called biological uncertainty.

## Scientific neighbors reread only at their B08 depth

This batch reused the item-level B08 evidence in `innovation_n3_b08.md`, `innovation_root_b08.md`, and `innovation_review_b08.md`, and revisited only necessary local caches:

1. [Formal STimage](https://doi.org/10.1038/s41467-026-68487-0), `work/b08_n3/stimage.xml` Sec25/Eq7, for NB output and ensemble total-variance decomposition. It describes gene/spot variance; that section alone does not identify cross-query covariance. It is still a strong-predictor/native-UQ starting point. No 30-model training was reproduced or complete version delta audited.
2. [iCRC v2](https://arxiv.org/html/2510.07750v2), `work/b08_n3/icrc.txt` Thm 3.4/Prop. 3.5/Assump. 3.6, for fixed-`lambda` expectation conservatism, high-probability error bound, and additional majorant-consistency condition. A fixed-point result does not allow choosing a point after inspecting utility on the same calibration data. Risk–utility curves and decision calibration have prior art. Full proofs were not independently checked.
3. RAC/AC-RAC, coherent/functional CP, TISSUE, UTOPIA, STFlow, and S2-omics/SpatialFinder retained B08 reading depths; their full bodies were not reread here. No new study family or saturation claim follows. A task distinction alone is not novelty.

## First real defect study: dependencies and fields still blocking execution

R0 should ask whether shared errors on prespecified regional program queries actually harm a research conclusion after a fixed strong H&E predictor, and whether cheap shrinkage geometry/direct CRC already suffices. Retraining a full-slide generator or using N1 as the only predictor is unnecessary.

| Dependency | Disk evidence then | Must close before run |
|---|---|---|
| Identity/input | B07 source table: 68 slides/23 patient labels, 22 with three slides and one with two; original RNA/images not acquired. | Accession→patient→block→slide, interlibrary duplicates, original hashes/exclusion history. Label count is not independence certification. |
| Minimal resources | B07 first-two-slides-per-patient cost scenario: 510,205,571 bytes including metadata; full core input 757,994,033 bytes; only B1 one-slide structural audit local. | Exact list after scientific eligibility, acquisition authorization, license, unpacked storage/read time. First-two is a cost scenario, not frozen inclusion. |
| Strong predictor | Phikon candidate weights 345,579,424 bytes, license/institutional eligibility unresolved; no audited full feature cohort. | Choose legal strong expression predictor/representation; pin version, fit and pretraining lineage. An image encoder alone is not an expression predictor. |
| Measurement support | Original ST-Net metadata lack scan scale; processed HEST scale cannot automatically be assigned to original JPEG. | Original image/spot linkage, physical support/registration; region aggregation units, count transform, program weights, noise sensitivity. |
| Patient roles | Mean/geometry/calibration/evaluation must be patient-disjoint. | Actual IDs per role and every learned step; check external frozen model provenance/overlap too. |
| Calibration count | Conventional 95% upper split quantile needs at least 19 independent calibration patients to be finite. | With 23 total labels and 19 calibration, only four remain for the other three roles. Not mathematically impossible, but adequacy of fit/evaluation is unknown. Never treat 23 as 23 calibration or silently change `alpha`. |
| Query/risk | v0.3 permits multiple programs/references and unequal weights; older R0 draft still 24 equal-area atoms and one program. | `F` generator, query candidates, direction, `tau`, `eta`, `alpha`, area/weight semantics, reference measurement cost, H&E-only access boundary. |
| Computation/endpoints | `n3_run.json` remained draft with null fields. | `predefined_endpoints`, fit, `patients_exchangeable`, `max_run_wall_seconds`, protocol/manifest hashes, `resource_authorization_evidence`; no guessed defaults at run time. |

Sizes came from then-current `outputs/B07_RESOURCES.md` and pinned resource manifest, not a fresh service check or unpacked/RAM budget. HER2ST's eight patients cannot meet that same 95% calibration requirement; HER2ST/HEST overlap cannot increase `K`. Combining with ST-Net needs duplicate/exchangeability checks rather than trusting names.

Minimum sequence: obtain a legal fixed strong predictor and genuinely registered inputs; on independent development patients, diagnose empirical error/covariance for prespecified queries while retaining every patient and failed case. If `K` is insufficient, run R0 as an empirical defect diagnosis without finite-CP claim. Controlled R1 needs enough role-separated patients or audited extra independent fitting data/frozen predictor to spare current patients for calibration, fixed before test outcomes. Maintain 95% as specified until resource/design is solved rather than concealing the shortfall by switching to 90%.

`protocols/n1_n3_pilot.md` labels itself a B05 unfrozen draft with expected FDP. `experiments/R0_R1_draft/n3_manifest.json` still limits 24 equal-area atoms/one reference. Neither can directly execute B09's weighted multi-query tail-risk task. The lead agent should update a single active run contract before future real execution while preserving old records; this reviewer did not change shared files.

## Original review operations and unknowns

Zero keyword queries and four original-site reads: CVXPY succeeded once; SCIP returned Internal Error; OSQP original and targeted reread succeeded. These are two successful official pages, with a targeted reread not counted as a new source (`search_b09_competition.jsonl`). No local cache bytes, raw data, weights, installation, training, server, scientific CPU run, or new paper family. The algebra above was checked analytically, not in a new performance run.

Unknowns remained real-patient frequency of exploitable structure; time/gap against equally cached/verified generic solvers; independently useful new geometry; legal strong predictor and enough independent patients; measurement support, license, and a complete runtime budget. Prototype/behavior review could continue, but real R0/R1 could neither start nor be declared complete.

## Added implementation review and behavior verification, 10:17–10:24Z, no new network

The reviewer read `src/n3_joint_field.py` and an independent small-case oracle and, under the added assignment, exclusively added `tests/test_n3_joint_field.py` without changing source. A substantive calibration-scope hole was found: initial `PatientCalibration` stored only `design_id` and dropped `CalibrationUpper.family_fingerprint`. Nineteen zero scores from an empty report family could yield `q=0`; a deployment with the same design ID but newly nonempty family could enter certification. The counterexample came from static call-chain analysis, with **no saved pre-fix failing test run**, so it is not described as a pre-fix execution.

The lead agent then fixed the prototype to require one explicit report bank across calibration patients and deployment, validating family fingerprint and query ID/order; it retains fit patients, rejects duplicate fit IDs, and requires a deployment `patient_id` distinct from fit/calibration IDs. Added regressions actually rejected mixed `F`, expansion from empty `F`, query-order change, and role reuse. An H&E-generated patient-specific `F` rule was not yet implemented; the fixed-bank interface was a prototype boundary, not a narrowed final scientific aim.

Numerical review found that dual lower bounds recompute from original exact `B/m`; floating QP only proposes multipliers, and approximate Gram is not used in final witness checks. Primal upper bounds require exact satisfaction of each original `B` constraint; projection or unverified residual never issues a finite upper bound. V2 spectral capacity uses exact Gershgorin or rational PSD check on the original matrix, followed by exact weighted-grid downward rounding that preserves strict excess of a bad report. Bank binds complete system fingerprint and radius, rejecting reuse after geometry or `q` changes. These certify supplied finite inputs, not that they are the correctly fitted real geometry or continuous upstream model.

Final 22 tests covered field→query sign/threshold/binary-float mapping; original-`B` primal/dual bounds; low-rank infeasibility; positive/zero/negative margin and `q` ties; NaN/inf; empty/out-of-range reports; shared-reference cost and unknown support; tampered dual and changed geometry/radius; strict rational weights; node-limited calibration UB ≥ independent exact `T`; 18/19-patient quantile gate; duplicate/unknown/cross-role IDs; mixed design/`eta`/`F`/query semantics and expanded deployment `F`.

| Prespecified artificial fixture | Radius/error threshold | Exact `J` | Candidate behavior | Interpretation |
|---|---|---|---|---|
| `B=I3`, `m=w=1`, V1 pair cuts only | `q=2, eta=2/3` | 3 | Undecided; pair attack cost 2 at release boundary is not a strict conflict. | V1 incomplete; safe indecision is not method success. |
| `B=I6`, `m=w=1`, V2 | `q=2, eta=1/3` | 3 | Error-weight UB 2, certified. | V2 resolves this orthogonal energy-accumulation fixture, not patient efficacy. |
| `B=diag(2,1,1,1,1,1)`, `m=w=1`, V2 with all 63 nonempty-subset proposals | `q=2, eta=1/3` | 9/4 | Error-weight UB 4, undecided. | Material relaxation gap remains; exact `J>q` does not ensure candidate certifies it. |

First 21 tests passed, then a query-semantics regression was added and all 22 passed; second run wall time 1.369 s and process CPU 0.25 s; combined process CPU **0.53125 s** within 30 s. Command: `python -c` invoking `unittest.defaultTestLoader.discover('tests', pattern='test_n3_joint_field.py')` with `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. Final test-file SHA-256: `f8d54dc8016aec19f83296602e7efee923645111786e997cb633166ad0a4ac19`. These were needed behavior tests, not real training or scale-speed comparisons; the second was a relevant rerun after the new regression.

**Interface limits:** `design_id` declares a freeze but cannot prove every patient's `B/weights` came from the same frozen model/rule. A real adapter must audit geometry-model, program/weight/threshold rule, and training lineage. `ReportFamily` costs declared support unions but cannot verify that support includes every actual measurement/reference used by a query; `from_field` and physical-support provenance need real audit. String deduplication cannot prove 19 IDs are 19 independent people or that upstream images contain no RNA-derived input. Source manifests, adapters, and pre-run review must close these; 22 tests do not.
