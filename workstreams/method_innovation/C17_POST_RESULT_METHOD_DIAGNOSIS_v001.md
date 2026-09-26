# C17 post-result method diagnosis

2026-09-27. **Reject this finite estimator; no next estimator selected.** N3 remains selected. This is a method diagnosis, not an execution card, numerical continuation, or universal rejection of common fields.

## Observed result and the claim it rejects

The [frozen R4 summary](../../experiments/C17_SPLIT_ENERGY_R4/run01/descriptive_summary.json), SHA256 `005f5275e53c947f44f031c5de476501ab91d977abc8739ef5e9ed94e25fab67`, records completed evaluation and `FAIL_DESCRIPTIVE`. All 520 scientific backend fits and 104 analytic nugget stages completed. Computational closure supplies the intended comparison, not scientific support for its mechanism.

| Fitted estimator | Selected lambda | C | G | H |
|---|---:|---:|---:|---:|
| C17 split energy | 0.01 | 0.438545091 | 0.178386636 | 0.257625251 |
| Split field blend+nugget | 0.1 | 0.430350454 | 0.171834644 | 0.249353448 |
| Tied level/shape trace | 0.01 | 0.421253396 | 0.175612587 | 0.257882549 |
| Split energy Frobenius | 1 | 0.405381041 | 0.167782645 | 0.282111182 |
| Direct split MAE | 1 | 0.404700161 | 0.173052406 | 0.317541122 |
| Best of all18 controls, separately | — | 0.392405498 | 0.155233658 | 0.243463202 |

The last row names three different references: FULL_NATIVE, C16_COMMON_MOMENT and MOMENT_NO_CONDUCTANCE. It is a comparison threshold, never a deployable stitched model. Candidate patient wins against these references are 0/5, 1/5 and 1/5. Magnitude and contrast both worsen versus FULL_NATIVE: 0.598372263 versus0.529392688 and0.225442196 versus0.209755911. The proposed preservation of native level information with useful spatial improvement did not occur.

The [C17 design](C17_COMMON_FIELD_DESIGN_v001.md) relied on independently learned level/shape coefficients and jointly fitted PSD moments, with native-energy trace regularization removing the earlier dominant quartic mean penalty. The result rejects the predictive necessity and superiority of that combined construction in this adaptive packet. Correct annihilation identities and a more interpretable penalty did not produce the claimed useful effect.

## What the controls establish, and what they do not

**The simple explanation absorbs the proposed gain.** The unrestricted affine blend uses the same mean class and only scalar variance completion; it has lower mean error in all three families and lower C/G error in every evaluation patient. H superiority is an average, not patientwise dominance. Thus the candidate's H improvement over selected older arms does not require its jointly learned structured covariance. The blend itself still loses to the strongest old references, so this does not solve N3 or justify promoting the control.

**Additional split capacity is unsupported here.** At the same selected lambda0.01, tied trace improves C/G while H is almost unchanged. The untied mean class contains the tied class; greater expressiveness is therefore not a demonstrated explanation for better held-patient action. This comparison rejects the necessity of the extra freedom in the tested estimator. It does not prove that tying is universally optimal or that every common-field class lacks sufficient capacity.

**Removing quartic shrinkage is not a demonstrated remedy.** Frobenius improves C/G relative to the trace candidate while worsening H. Its selected lambda1 and different penalty geometry prevent treating this as a controlled causal estimate of the quartic term. Numerical lambda values across different penalties are not comparable amounts of shrinkage. The pattern is compatible with excessive fitted flexibility or an objective tradeoff, but neither cause is identified. Evaluating favorable unselected lambdas would be a new adaptive search, not diagnosis of the frozen estimator.

**Sequential fitting has no isolated causal verdict.** The blend changes the fitting order, mean-family weights, covariance class, selected regularization and scalar tie convention. Its advantage challenges the need for the joint object; it does not establish that joint optimization itself caused failure. The weighted-median scalar closure only determines tau after the mean is fixed. It cannot cause the observed C/G difference and is not a methodological innovation.

**PSD coherence alone is neither vindicated nor disproved.** Direct split improves candidate C but still misses FULL_NATIVE and has poorer H. Conversely, the older coherent no-conductance moment fit remains the strongest H reference. These outcomes do not support a general claim that coherence prevents accurate reports, nor that direct heads universally dominate common objects. Five repeatedly used evaluation patients cannot identify a population-level cause.

## Next method-construction dependency

No immediate successor is justified by these aggregates. Do not append another penalty ratio, smoother, centering rule or joint/sequential variant to this four-direction basis. Keep the candidate, all18 opponents and every failed attempt intact; there is no relaxed gate, familywise oracle, additional lambda run or automatic R5.

The next concrete design dependency is to settle **which common object and decision functional can represent the intended query actions**, before selecting another estimator. The current moment map is

`d_C/G=a'm`, `d_H=m'Am+tr(A Sigma)`, `Sigma>=0`,

so `d_H>=H(m)`. Absolute-error-optimal query decisions instead target conditional medians; these need not be a feasible common moment vector, as the retained C16 counterexample already demonstrates. This mathematical limitation is real, but the saved aggregate errors do not show that it caused C17's failure.

A bounded next construction should supply an explicit `X -> common object -> d_q` map and fitting objective, and resolve this compatibility question: retain moment actions and justify their useful task assumption, or define another coherent decision map with exact report semantics. In particular, querywise medians of one field law need not preserve additive identities between linear point reports. An unspecified generative model is not a solution. The deliverable must show the simplest equally informed affine-blend/direct-query rival, how its proposed action differs substantively, and one finite falsification preserving strict superiority over every retained genuine control in C/G/H. Fit-only preprocessing/nuisances and H&E-only deployment remain mandatory. This is a construction dependency, not a selected distributional hypothesis, theorem requirement, empirical-defect audit or experiment release.

Independent calibration remains n=0, q=infinity, with zero calibrated claims. The packet remains adaptive development; original N3 initial-effect and real-S5 requirements are unmet. Fresh confirmation belongs after a credible method signal, not as a repair for this failure.

## Recovery and verification boundary

Read the full mandate and PLAN4.35, AGENTS/STATE, D034/D094-D097, the [R4 scalar card](../../coordination/hub/C17_R4_SCALAR_CLOSURE_CARD_v001.md), C16/C17 designs and saved summaries, each new arm's `final_*.json` selected lambda, and relevant current joint/blend source. PLAN4.35/STATE still described pre-evaluation work at this read; the completed frozen summary is authoritative and root owns closure updates. No project imports, raw/native arrays, function-row replay, fitting, optimizer calls, code edits or Git operations were performed. Only this diagnosis file was written.
