# C16-R4 independent result review

2026-09-27. Reviewer: /root/c15_source_review. Disposition: **ACCEPT_COMPLETED_FAIL_DESCRIPTIVE**.

The sole released R4 invocation completed the declared computation and real comparison. Its candidate fails the unchanged descriptive gate in C and H. This is a completed negative method result, not an unresolved solver stop. R4 is closed; this review authorizes no further invocation.

The review used saved receipts, journal, checkpoint and certificate metadata, aggregate patient scalars, and file hashes. No scientific imports, tests, fitting, solver calls, native/evaluation-array access or numerical replay were performed. Settled source acceptance was reused; independently checked saved scalar diagnostics are finite-accuracy evidence, not a proof of exact optimizer ranking.

The exact source lock is `ddbf0963ab1188c04180facd54003e873edf8de5173a8fdbf0cf5fd2e2ab2b08`: all 70 members match. Nineteen explicit provenance links, all 25 checkpoint artifact references and all 520 unique gene-certificate references match their saved hashes. The root release, actual-interpreter identity/grant (PID 13080), fixture result, journal, checkpoint, evaluation marker, summary and implementation receipt are linked in the companion JSON. The checkpoint records evaluation truth unopened; the later marker binds that checkpoint. Five recorded nuisance roles have the declared three-patient inner fits and four-patient final fit. The C15 binding records 29,744 rows, zero truth/scale/cost mismatch and candidate-identity normalized difference at most 3.6041e-15. Identity is excluded from the 13 opponents.

All 10 fixtures passed with one tiny backend solve. The journal contains 521 begun and accepted calls, including the tiny solve, with no rejection; 520 are scientific. Of these, 515 are full-status and five approximate-status (candidate three; no-conductance two), accepted under the prospectively frozen matched-status policy. Per-arm counts and maximum residual/gap agree across journal, checkpoint and summary. All 520 saved original-objective checks, 312 applicable PSD records and 65 aggregate objective checks satisfy their applicable frozen thresholds. The largest scientific primal residual is 1.816007245225148e-8 and scaled primal-dual gap 4.452832025325648e-8. Recorded validation and durable certificate linkage support completion under the declared policy; they do not make a tiny predictive advantage robust.

| Family | Candidate normalized MAE | Best genuine control | Control MAE | Candidate minus control | Patient wins |
|---|---:|---|---:|---:|---:|
| C | 0.4202763276887165 | FULL_NATIVE | 0.39240549788845613 | +0.027870829800260344 | 3/5 |
| G | 0.15523365821040142 | COMMON_MEAN_PLUS_NUGGET | 0.1558696248488199 | -0.0006359666384184726 | 2/5 |
| H | 0.31317869426155814 | MOMENT_NO_CONDUCTANCE | 0.24346320156517381 | +0.06971549269638433 | 0/5 |

All 14 arm/family means were checked against saved patient scalars, with no discrepancy at 1e-12; there are no missing required questions. The frozen rule requires strict improvement over the best of 13 controls in every family. The small G mean advantage cannot rescue the C/H failures. Final calibration remains n=0, q=infinity and zero calibrated claims. These five repeatedly used evaluation patients provide adaptive development evidence, not independent confirmation or completion of the original N3 utility gate.

No-conductance H (0.24346320156517381) improves on old DIRECT_FUNCTIONAL H (0.2985582184425259) and on the full candidate in all five patients. This supports examining the representation and regularization assumptions in a separate method reconstruction. It does not promote the ablation to a prespecified winner or isolate conductance as the cause: selected lambda is 0.1 for that ablation versus 1 for the candidate, and the parameter spaces differ. No status or tolerance change is needed to reinterpret this completed result.

The receipt reports exit 0 and no cap/wrapper stop. Controller CPU 1.65625 plus actual-interpreter CPU 8.921875 equals 10.578125 seconds. Wrapper wall is 46.6134792 seconds, conservative combined peak working set 398,635,008 bytes, and final owned output 19,931,429 bytes, within the 250 CPU / 450 wall / 1 GiB / 32 MiB card. Root's 47.592-second outer completion observation is an upper bound, not exact runtime. Charging that bound gives 390.509045 reserved CPU and 299.1131766 conservative wall seconds globally; the retained R1 CPU reservation remains a reservation, not measured CPU.

The final implementation result MD/JSON hashes are `079cc518c6283b72ce9a30baf58cf78550b9eb3cda857569c2561dd0782397b0` and `d34e6e389294c1395e4948bfcb151718756da72d27d3ffb6c175abd2a8b73371`. PLAN 4.31 / D093 now records the completed negative result and a separate design-only reconstruction. No scientific source or prior result was changed by this review.
