# R0A ordinary amplitude falsification

This is one prospectively registered simple-control diagnostic using the completed R0 development folds. It is adaptive development, not final confirmation, a calibrated-risk release, or a new method.

## Source and fit

The original R0 artifacts were read with their registered SHA-256 bindings. One common nonnegative scalar was attempted per fold using only complete sections from that fold's four residual-role patients. It is shared across eight genes and three target contrasts, with no intercept or tuning.

| Fold | Complete residual sections by patient | Numerator | Denominator | c | Residual MSE at 1 | Residual MSE at c |
|---:|---|---:|---:|---:|---:|---:|
| 0 | BC24223:3, BC24044:3, BC23508:3, BC23450:3 | 0.059625 | 0.040997 | 1.454366 | 0.097245 | 0.088781 |
| 1 | BC24223:3, BC23944:3, BC23508:3, BC23450:3 | 0.045839 | 0.036981 | 1.239541 | 0.102884 | 0.100762 |
| 2 | BC24223:3, BC23944:3, BC24044:3, BC23450:3 | 0.036899 | 0.026204 | 1.408111 | 0.103706 | 0.099341 |
| 3 | BC24223:3, BC23944:3, BC24044:3, BC23508:3 | 0.080143 | 0.055956 | 1.432260 | 0.083115 | 0.072660 |
| 4 | BC23269:3, BC23944:3, BC24044:3, BC23508:3 | 0.077709 | 0.070834 | 1.097063 | 0.084647 | 0.083979 |

## Held-out patient results

Primary paired patient-mean MAE improvement (raw minus scaled): **0.001319** over 23 patients.
Registered interpretation: Positive paired MAE improvement supports only ordinary amplitude calibration in adaptive development; no conditional-geometry expansion follows.

| Arm | Patients with MAE | Patient-mean MAE | Patient-mean MSE | Issued | Correct | Wrong | Missed true |
|---|---:|---:|---:|---:|---:|---:|---:|
| scaled main | 23 | 0.218327 | 0.087015 | 46 | 32 | 14 | 184 |
| raw main | 23 | 0.219646 | 0.089281 | 26 | 18 | 8 | 198 |
| mean control | 23 | 0.259583 | 0.130487 | 0 | 0 | 0 | 216 |
| local only | 23 | 0.236757 | 0.099698 | 37 | 22 | 15 | 194 |
| main smoothing only | 23 | 0.219874 | 0.089492 | 26 | 18 | 8 | 198 |
| main bias only | 23 | 0.242148 | 0.105052 | 24 | 14 | 10 | 202 |

Claims use the unchanged |predicted contrast| > 0.5 rule; a claimed contrast is correct only if signed observed contrast is strictly greater than 0.5. Unknown observed truth remains a separate denominator. Counts are nested descriptions; patients are the comparison units.

| Comparison (patient-balanced counts per section) | Raw main | Scaled main | Difference |
|---|---:|---:|---:|
| Correct claims | 0.275362 | 0.492754 | 0.217391 |
| Wrong claims | 0.115942 | 0.202899 | 0.086957 |

Simple-control absorption: none at equal or lower patient-mean MAE.
Wrong-claim increase: yes.

| Fold | Patient | Sections | Raw MAE | Scaled MAE | Raw minus scaled | Raw correct/wrong | Scaled correct/wrong |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | BC23270 | 3 | 0.2705 | 0.2757 | -0.0053 | 0/0 | 0/0 |
| 0 | BC23944 | 3 | 0.1564 | 0.2075 | -0.0511 | 6/5 | 6/9 |
| 0 | BC23895 | 3 | 0.1241 | 0.1304 | -0.0063 | 0/0 | 0/0 |
| 0 | BC23377 | 3 | 0.2296 | 0.2360 | -0.0064 | 0/0 | 0/0 |
| 0 | BC23903 | 2 | 0.2437 | 0.2190 | 0.0246 | 2/0 | 4/0 |
| 1 | BC23901 | 2 | 0.3350 | 0.3331 | 0.0020 | 0/0 | 0/0 |
| 1 | BC24044 | 3 | 0.2384 | 0.2204 | 0.0179 | 6/0 | 6/0 |
| 1 | BC23288 | 3 | 0.2296 | 0.2294 | 0.0001 | 0/0 | 0/0 |
| 1 | BC23803 | 3 | 0.1951 | 0.1914 | 0.0037 | 0/0 | 3/0 |
| 1 | BC24220 | 3 | 0.3013 | 0.2823 | 0.0190 | 0/0 | 0/0 |
| 2 | BC23287 | 3 | 0.3027 | 0.2863 | 0.0164 | 4/3 | 7/5 |
| 2 | BC23508 | 3 | 0.2707 | 0.2312 | 0.0395 | 0/0 | 6/0 |
| 2 | BC23506 | 3 | 0.1125 | 0.1317 | -0.0192 | 0/0 | 0/0 |
| 2 | BC23268 | 3 | 0.1847 | 0.1805 | 0.0043 | 0/0 | 0/0 |
| 2 | BC23209 | 3 | 0.2496 | 0.2368 | 0.0128 | 0/0 | 0/0 |
| 3 | BC23269 | 3 | 0.2459 | 0.2697 | -0.0237 | 0/0 | 0/0 |
| 3 | BC23450 | 3 | 0.2687 | 0.2674 | 0.0013 | 0/0 | 0/0 |
| 3 | BC23567 | 3 | 0.2186 | 0.2169 | 0.0017 | 0/0 | 0/0 |
| 3 | BC24105 | 3 | 0.2244 | 0.2216 | 0.0027 | 0/0 | 0/0 |
| 4 | BC24223 | 3 | 0.2680 | 0.2665 | 0.0016 | 0/0 | 0/0 |
| 4 | BC23810 | 3 | 0.1123 | 0.1162 | -0.0039 | 0/0 | 0/0 |
| 4 | BC23277 | 3 | 0.1416 | 0.1419 | -0.0003 | 0/0 | 0/0 |
| 4 | BC23272 | 3 | 0.1284 | 0.1295 | -0.0010 | 0/0 | 0/0 |

## Evidence boundary

The five folds share some source patients and do not provide independent confirmation. The scalar is an ordinary residual-role calibration of contrast amplitude. It does not change R0's covariance identification limit, source supports, panel, threshold, risk calibration, or original geometry. No finite 95% coverage, clinical benefit, whole-slide utility, or method novelty follows. The original R0 negative/inconclusive gate remains preserved.

Exact patient and section denominators, transformed evaluation contrasts, source hashes, and resource receipts are in `experiments/R0_AMPLITUDE/run01.json` and `run01_receipt.json`.
