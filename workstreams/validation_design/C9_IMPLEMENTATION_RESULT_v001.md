# C9C conditional-order reporting: six-block development result

2026-09-25. Executor: Sol ultra validation task `01a0d6d3-3784-79b2-9f45-e92fd5e0ec1f`. This report closes only the registered **artificial development** phase. The seed-41001 fixed check remains unopened. The exact frozen method, numerical choices and gate are in `workstreams/method_innovation/C9_METHOD_REVISION_v001.md` and `coordination/hub/C9_EXECUTION_PROMPT.md`.

## Result and decision

**The C9C development gate fails.** ORDER-PL and PAIR-PL have identical per-patient utility in both SUPPORTIVE seeds. GAUSS-PROBIT, GAUSS-SHRINK and KERNEL-NATIVE also match ORDER-PL exactly in both seeds. NATIVE-SOFTMAX matches in seed 31001 and differs by only `0.000732` correct atomic claims per patient in seed 31002, with a negative paired-bootstrap lower limit. Each control had the same native data, descriptors, query rights, action selector and selected-action calibration. The required gain was at least `0.05` over **each** of six learned controls in **each** seed, with a positive Bonferroni lower limit. NULL abstention also fails the declared `<=0.01` nonempty fraction.

The two supportive oracle diagnostics each emit a fully correct gradient on about 96% of evaluation patients, clearing the registered `>=0.10` activity check. That check does **not** establish enough comparative headroom for the `0.05` gain bar. Several learned controls already achieve `1.959717` and `1.958740` of the maximum two correct claims per patient; even a perfect candidate could gain at most `0.040283` and `0.041260` against them in these two evaluation sets. The registered gate therefore fails, while this saturated fixture cannot decisively estimate potential gain in a less saturated regime. It is a learned/artificial result; it neither establishes real-patient ineffectiveness nor supports a literature-wide impossibility claim. No scientific setting, threshold, comparator or gate was altered after outcomes.

| Learned control | ORDER-PL minus control, seed 31001: mean / lower | Seed 31002: mean / lower |
|---|---:|---:|
| PAIR-PL | 0 / 0 | 0 / 0 |
| GAUSS-PROBIT | 0 / 0 | 0 / 0 |
| GAUSS-SHRINK | 0 / 0 | 0 / 0 |
| NATIVE-SOFTMAX | 0 / 0 | 0.000732 / -0.000488 |
| QUERY-SOFTMAX | 1.086182 / 1.048907 | 1.538330 / 1.507892 |
| KERNEL-NATIVE | 0 / 0 | 0 / 0 |

The lower value is the predeclared one-sided paired multinomial-bootstrap percentile (`10,000` draws, `0.05/6` per control). The five difference counts and analysis seed for every comparison are in the per-block result JSON and independently recomputed in `postrun_audit.json`. The single large QUERY-SOFTMAX gap cannot overcome the zero gaps to stronger controls.

## Risk, abstention and hostile boundary

| Process / seed | ORDER-PL correct claims per patient | Any-wrong fraction | Nonempty fraction | Mean verification footprint |
|---|---:|---:|---:|---:|
| SUPPORTIVE / 31001 | 1.959717 | 0.040283 | 1.000000 | 3.000000 |
| SUPPORTIVE / 31002 | 1.958740 | 0.041260 | 1.000000 | 3.000000 |
| NULL / 31001 | 0.049072 | 0.043213 | 0.050781 | 0.152344 |
| NULL / 31002 | 0.052979 | 0.040771 | 0.050293 | 0.150879 |
| HOSTILE / 31001 | 0.599854 | 0.051025 | 0.325439 | 0.976318 |
| HOSTILE / 31002 | 0.535645 | 0.042969 | 0.289307 | 0.867920 |

Every emitted gradient used exactly three unit-area native ROIs under the cap of three; abstention used zero. This is a declared verification-footprint proxy, not actual assay saving. Exact two-sided 95% binomial intervals, wrong atomic claims, fully correct gradients, all-arm utility/risk/cost and selected-action thresholds are in the block results. The marginal rank argument controls a new-patient any-wrong event over calibration and test draws under exchangeability; a realized seed's empirical fraction can exceed `0.05`.

HOSTILE exposes the intended boundary. KERNEL-NATIVE gains `0.056396` utility over ORDER-PL in seed 31001 (`0.656250` versus `0.599854`) with observed any-wrong fractions `0.057617` versus `0.051025`. GAUSS-SHRINK gains `0.066650` in seed 31002 (`0.602295` versus `0.535645`) with observed fractions `0.051514` versus `0.042969`. These gains require restricting any PL applicability claim under correlated errors; the higher realized risks are shown rather than hidden. Across all 81 contexts and 24 action scores, ORDER-PL's mean absolute joint-good probability error against the true-law oracle was `0.041479` and `0.037884` in the two HOSTILE seeds, respectively. This is a descriptive model-error diagnostic, not a new success gate.

The one-sided 99% exact-binomial lower bound exceeded `0.05` only for the privileged ORACLE in HOSTILE/31001: observed risk `0.060547`, lower bound `0.052184`. Its true-law event risk conditional on this particular saved calibration threshold was `0.056381`, computed as the 81-context mean of `1{c(x)>q}(1-c(x))`. This warrants the prespecified pause on positive validity interpretation for that realization. It is consistent with a marginal guarantee that averages over independent calibration draws; it is not a conditional-calibration guarantee. The candidate already fails the utility and NULL conditions.

## Implementation, repair and provenance

The study uses four disjoint unit-area native ROIs, one artificial log-program, 81 image-feature contexts, one gradient action with two nonalias strict relations, three-ROI footprint, and independent fit/tune/calibration/evaluation roles of `128/512/999/4096` artificial patients. Seven learned arms and a true-law diagnostic were fit/wrapped identically where applicable. The optimization settings produced `342` recorded setting diagnostics across the six valid blocks; all report successful status and finite tuning loss. Maximum recorded Gaussian quadrature error estimate was `9.99985132619532e-10`. Seven deterministic checks passed before each source freeze. The repaired preflight added explicit cross-support lexicographic ties and extreme-mean Gaussian integration to the original PL identity, finite-difference gradient, joint-event and rank/infinity fixtures. These checks verify implementation behavior, not scientific benefit.

Three first-version blocks (all processes for seed 31001) completed before independent review detected a noncanonical cross-support action order, clipping instead of drawing the frozen bounded uniform nuisance, and an extreme-mean infinite-bound quadrature failure. Their exact source, configuration, tests, outputs, hashes and resource receipts remain under `experiments/C9_ORDER_REPORTS/lineage_v1/`; `status.json` marks the outputs scientifically invalidated. The repaired version globally sorts action IDs, draws `U` on its specified interval and integrates conditional normal mass over a finite central domain with a `2 Phi(-10)` tail bound. It reran all affected registered blocks and then completed seed 31002. No new seed, process, panel, parameter grid or gate was introduced. Attempt numbers are `1–3` invalidated first version and `4–9` repaired six-block execution.

The repaired source/config were frozen before any repaired role array. Config SHA-256: `e49e2d31e4552f87ac8b2ea49f34564ab479cf9d88e93c751be6634e6bea4579`. Frozen source hashes are recorded in that config and the companion result JSON. The runner records each role NPZ SHA/size, each per-block result and artifact NPZ SHA/size, all 81 context action probabilities and choices, fitting parameters and diagnostics, calibration actions/T/q, and per-evaluation-patient selected action, two truth bits, support mask, cost, score, utility and loss. `verify_saved_results.py` was created **after** the runs solely for independent replay; its `postrun_audit.json` (SHA-256 `6230d50ef44af9cdb61533cc991fa4d52001db906a8cafe3632f5e67aa73c534`) checks source/file hashes and recomputes orders, global ties, T/q, emission, truth, utility, cost, intervals and bootstrap comparisons from saved arrays. The hub separately replayed the six blocks.

All nine scientific attempts used `13.328125` measured process-CPU seconds. Repaired attempts used `74.7269694` seconds of externally observed command wall time; the first three attempts retain `35.0541836` seconds of runner wall subtotals with a startup allowance, and are conservatively charged `50` seconds because their separate external shell wall was not saved. Cumulative wall charge is `124.7269694` seconds. Peak working set was `98,078,720` bytes. The last scientific attempt recorded `4,942,234` experiment-output bytes, including preserved first-version material; final report/index bytes are listed separately in the artifact index. All are below the registered CPU `900 s`, wall `1800 s`, memory `512 MiB` and output `64 MiB` ceilings. The two deterministic preflights plus the hub extreme-value check are conservatively charged `9.273618` seconds against their separate `120 s` cap. One numerical thread was used. No network, installation, server, real patient outcome or Git operation occurred in this branch.

## Next dependency

This is a **failed development test** of the conditional-order learning rule under the registered artificial protocol. The sealed seed `41001` must remain unopened for this failed configuration. A changed method requires a new prospective finite card, all strong controls and a fresh untouched check allocation. The broader N3 regional-expression/heterogeneity objective and lawful real-patient S5 falsification remain open; this fixture does not settle either.

Machine-readable verdict and concise numbers: `workstreams/validation_design/C9_IMPLEMENTATION_RESULT_v001.json`. Full per-arm/block evidence: `experiments/C9_ORDER_REPORTS/`.
