# Independent R0A amplitude review

2026-09-25. Astra ultra. The completed result was independently reconstructed from the original source-bound R0 fold JSONs. The fitter was neither imported nor run; original results and sources remain unchanged.

The registered scalar diagnostic is **complete**. Its small point-error improvement comes with more wrong claims, so it establishes no reliability or N3 method gain.

## Verification and actual result

All ten registered source hashes, the result/receipt/config/runner bindings, five residual-only scalar calculations and objectives, 1,608 transformed evaluation contrasts, 402 section-arm metrics and 138 patient-arm metrics matched. Maximum absolute numerical discrepancy was 2.22e-16. All 23 evaluation patients and all 1,608 truths remain available. Detailed patient pairs and bindings are in `experiments/R0_AMPLITUDE/astra_verification.json`.

| Fold | Independently verified scalar |
|---|---:|
| 0 | 1.454366230 |
| 1 | 1.239541126 |
| 2 | 1.408111054 |
| 3 | 1.432259882 |
| 4 | 1.097063303 |

| Endpoint | Raw main | Scaled main |
|---|---:|---:|
| Patient-mean contrast MAE | 0.219646021 | 0.218326757 |
| Patient-mean contrast MSE | 0.089281030 | 0.087015144 |
| Correct issued claims | 18 | 32 |
| Wrong issued claims | 8 | 14 |
| Missed above-threshold true contrasts | 198 | 184 |
| Patient-balanced wrong claims per section | 0.115942 | 0.202899 |

The paired arithmetic patient-mean MAE improvement is 0.001319263779; 14 patients improve and nine worsen. These nested claim counts are descriptive, not independent replicates. None of the unchanged mean, local-only, smoothing-only or bias-only controls has equal or lower mean MAE than scaled main. That comparison supports a small ordinary amplitude-calibration effect; the correction itself is already a simple baseline. More recovered true contrasts accompanied by more wrong claims is not matched-risk utility. The preregistered wrong-claim rule precludes a reliability-gain statement.

## Close this diagnostic; repair identification before new methods

Keep the original R0 entry gate unmet. R0A does not establish a recurrent conditional-covariance defect, direct CRC failure, final confirmation, or coverage. Its outcome supports neither another scalar/penalty search nor the alternative query-ridge sequence. Close the single registered amplitude test.

The current R0 equal-size pair gate remains structurally insensitive to query off-diagonals: distinct matched reports have one or two claims, so eta=1/3 requires one attacked claim and J=min_i margin_i^2/K_ii. Changing query dependence while preserving marginal query variances cannot alter that gate. Regional covariance can change those marginal variances, which ordinary marginal or conditional variance methods must receive fairly. The small amplitude correction does not remove this identification limit.

The next local question is: **Can one predefined, physically meaningful regional reporting operation distinguish off-diagonal error dependence at identical point margins, marginal error scales and measurement cost, and leave an unmet method component beyond capable direct CRC and generic optimization?**

Make one finite output: a concise operation-identifiability/direct-control contract. It should specify the molecular use and available information, the query/report and shared-support cost algebra, one dependence-sensitive symbolic example with identical marginal variances, a marginal-only null, and whether the same strong direct computation already realizes the effect. Select the operation from its scientific use before viewing new RNA outcomes. This is a design/algebra task, without executing a new report family, reading new data, fitting another model or running a parameter grid.

Stop this covariance mechanism entry if the proposed statistic reduces to marginal energies, its declared cost admits no relevant comparison, or the claimed gain is the existing direct computation. Do not substitute a favorable alternative operation within this entry. Only a biologically motivated, identifiable discriminator and a distinct unmet method component would justify a separately registered real-data test. This preserves N3's goal of reliable regional molecular queries while closing an unsupported mechanism story. None of the current evidence demonstrates a server need.
