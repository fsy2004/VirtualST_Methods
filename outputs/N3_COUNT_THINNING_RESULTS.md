# D054: conditional half-depth reference-label stability

The single registered counts-only run is complete and closed. It found no opposing above-threshold directional pair among 41,496 available paired contrasts, while 9,960 of the 51,456 requested pairs were unavailable. This does not establish directional stability: the patient-balanced fixed-denominator opposing-rate bounds are 0% to 20.003%. Observable label disagreements were threshold-to-zero transitions. The result supports neither a new N3 mechanism nor an explanation of the original model's sparse claims.

## Design and interpretation

The original 67 eligible sections, 23 author-reported patient groups, frozen eight-gene outer-fold panels, training-only SDs, four coordinate regions, reference region 0 and strict threshold 0.5 were retained. The original 1,608 full-count contrasts were all available. Exactly 32 complementary half-depth allocations per section used one PCG64 stream, seed 20260925 and NumPy 2.4.6. Eight panel counts plus the exact nonpanel remainder were allocated independently by Binomial(count, 0.5); their complements form the second half. Normalization used each half's all-assayed-gene library total. Counts, coordinates, source/QC identities and frozen metadata were verified against registered bindings.

Allocations are conditional on already captured counts. They are dependent complementary halves, not independent technical recaptures, new patients or a model comparison. No predictions, old gates, fitted models or alternate seeds/depths were used. No full-depth uncertainty, latent biological truth, coverage guarantee or assay-cost saving follows.

## Registered results

Rates average within sections, then equally across available sections within each patient and equally across patients. They are not pooled spot or allocation rates. Missing binary outcomes additionally receive fixed-denominator lower/upper bounds; these bounds are identification limits under unknown labels, not confidence intervals.

| Endpoint | All fixed contrasts | Original full-count above-threshold subset |
|---|---:|---:|
| Requested allocation-contrast pairs | 51,456 | 6,912 |
| Available / unknown pairs | 41,496 / 9,960 | 4,560 / 2,352 |
| Available patient groups | 23 | 20 |
| Opposing direction, available-case rate | 0% | 0% |
| Opposing direction, fixed-denominator bounds | 0–20.003% | 0–23.907% |
| Ternary discordance, available-case rate | 8.303% | 22.807% |
| Ternary discordance, fixed-denominator bounds | 6.404–26.407% | 17.266–41.173% |
| Mean absolute paired contrast difference | 0.134998 | 0.134155 |
| Mean absolute A-to-full difference | 0.080925 | 0.083700 |
| Mean absolute B-to-full difference | 0.079623 | 0.085612 |
| Mean-half minus full contrast | -0.006577 | -0.003941 |

Every observed ternary disagreement was a threshold-to-zero transition, so its rate and bounds equal the discordance entries. The subset retains the original 216 above-threshold contrasts and has no selected gene/region/depth adjustment. The all-query patient means of absolute paired difference ranged from 0.081742 to 0.188521, median 0.130748, in the original frozen standardized units. Full patient/section/allocation records are retained.

The patient-balanced fraction of allocations containing any opposing contrast had lower/upper bounds 0% and 71.739%. This maximum-over-queries endpoint is distinct from the average-query rate. It is not evidence that an opposing event occurred.

All 9,960 unavailable pairs arose in the half-depth calculation while the corresponding full-count contrast was available. Unknowns affected 328 query identities, 24 sections and 17 patient groups; 296 queries had no available pair in all 32 allocations. Seven sections from six groups never had an available paired contrast. All 23 groups still had some available contrasts elsewhere. A zero half-library invalidates its region under the frozen rule; none was silently dropped or imputed. Available-case rates cannot remove this selection limitation.

## Ordinary controls and independent verification

All 67 sections passed exact nine-category and whole-library rejoin for every allocation. Deterministic proportional-half normalization left contrasts unchanged, with maximum observed absolute error zero. These establish arithmetic behavior, not scientific effectiveness.

The untuned first-order binomial delta approximation was evaluated without fitting a correction. Across the 1,312 query identities with available pairs and a positive approximate SD, the median empirical paired RMS / approximate paired SD was 1.392845 (range 0.821057–2.492157). The equal-patient mean of section-mean ratios was 1.410573. The approximation often understated observed conditional spread in this panel. Nonlinear normalization, finite depth and availability conditioning limit this diagnostic; no Gaussian interval or new method is established. All fixed-threshold distances and approximate single-half standardized margins are saved in numeric_validation.json, without selected subgroup tests.

Root's stdlib verifier recomputed summaries from the saved half contrasts. A separate comparison checked 59,954 numeric fields, including every allocation and query summary, section/patient/cohort aggregation and denominators; maximum absolute difference was 8.88e-16. It read no count/prediction array and performed no redraw or scientific rerun. Independent Astra reviewed the frozen runner's thinning law, variance factor, missingness and aggregation before execution. The original runner, source review, offline behavior tests, exclusive start, raw derived contrasts, final result and verification are retained under experiments/N3_COUNT_THINNING/.

## Resources and closure

The sole scientific invocation exited 0: 7.359375 process CPU seconds, 41.797 measured wall seconds including preflight/input, and 108,826,624 bytes peak observed RSS. These are below the 300 CPU/600 wall second and 1 GiB RSS caps. Additional-array projection charged twice each mapped matrix plus panel/draw temporaries and a 64 MiB margin against 256 MiB; all source matrices were uint32. The runner enforced at least 512 MiB available system RAM. Saved half-contrast JSONL is 3,323,630 bytes. Closeout records final evidence size against the 16 MiB budget. No GPU, network, installation, raw-data acquisition or server was used by this experiment.

The implementation was frozen within a conservative 20 minute 24 second interval from registration to the agent's freeze check, below its 30 minute development ceiling; a separate monotonic implementation-start timestamp was not collected. Scientific source and aggregation contract were frozen before count-array use.

Close D054 unconditionally, as registered. Zero observed opposing witnesses plus substantial unknowns cannot establish stability or exclude a count-depth limitation. Threshold crossings and approximate-variance underestimation do not justify a new learner, amended missingness rule, pooled-count estimand, selected stable panel or query-ridge fallback. Prior B09–B12, R0, R0A and D048–D053 evidence remains frozen. A later study requires a separately justified consequential defect, matched strong controls and a finite protocol. No ready server dependency is established.
