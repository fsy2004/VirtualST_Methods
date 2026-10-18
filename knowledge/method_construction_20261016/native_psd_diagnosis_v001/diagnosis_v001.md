# Closed NativePSD run: saved-JSON and frozen-source diagnosis

2026-10-18 / METHOD V014 / hub V013. This is a diagnosis of closed card
`5287346c3c5a89d207a4e6423993620a5ee9dc22f408eae1c8e660c8df2b7b41`, source
`202b1445…`, retaining its 216 frozen pins. Inputs are saved JSON and exact
byte-matched computational source. No arrays, original inputs, imports, model
construction, fitting, tests, server or Git activity were used. Root's separately
produced saved-array decomposition is consumed as pinned JSON. The companion
JSON contains all 36 fit summaries, selection folds, identities and evidence pins.

The fixed primary failed: reference-profile versus softplus-direct mean
case-relative MSE reduction was **-19.8058184%**. Direct-profile's explanatory
**+11.2974786%** remains below the strict >20% minimum. Neither comparison changes
the primary or selects a scientific mainline.

## Selection and saved-state evidence

| Arm | Inner risk c0 / c1 | Selected | Final fitting raw MSE | Held case-mean MSE | Final update/state |
|---|---:|---|---:|---:|---|
| softplus direct | 401.8204 / 401.4176 | penalty .01 | 243.3098, off | 127.3549 | 24 Adam commits, time cap |
| PSD direct profile | 601.3821 / 590.3872 | rho .01 | 135.8061, off | 118.4733 | 4 outer accepts, step limit |
| PSD reference profile | 540.3087 / 567.6239 | rho .001 | 175.1832 on; 175.3337 off; 175.2133 mixture | 148.6994 | 0 outer accepts; old-head refinement, time cap |
| PSD reference BP | 437.2243 / 436.1415 | rho .01 | 212.8113 on; 216.5470 off; 213.5584 mixture | 134.7302 | 26 Adam commits, time cap |

All 32 inner and four final report boundaries agree with selection/card metadata.
Each inner fold trains on the other three A1–D1 patients, using its own 128-gene
panel. The final panel uses A1–D1 only; its identity is `bede1ed7…`. Inner panels
overlap the final panel by 114/122/109/112 genes for held A1/B1/C1/D1. These
are consistent saved boundaries and static information flow, not a new execution
audit of original inputs or proof of clinical patient independence.

C1 contributes 56.68%/38.11%/42.06%/49.81% of selected inner risk sums for
softplus/direct-profile/reference-profile/BP. Softplus and BP control margins
are only 0.1002% and 0.2477% of the worse candidate risk. Reference-profile
outperforms direct-profile on selected inner case-relative risk by +9.0457%
(2/4 folds), but loses -39.5784% on final held cases (0/4). The ranking reversal
is observed; panels, patients, fitting size (3 versus 4), fit/score supports
(16 versus 32), selected penalties and finite trajectories differ. Inner and
held raw risks are not interchangeable estimates of one fixed evaluation problem.

Lower final fitting error yet worse held error is observed for the selected
reference-profile pipeline versus reference-BP. It supports a predictive-transfer
concern, while independently selected rho and different adapter trajectories
prevent a pure solver, reference or overfitting-cause attribution. The same
reference head's on/off training difference is only 0.08581%; its off mode is
not a separately fitted direct model, and held off-mode risk is not available.

## Final reference adapter: two evaluated steps really worsen the profile value

Five head calls consume 37.360641 of 43.031806 source seconds (86.82%). Initial
head fitting and old-head refinement use 13.526480s; trial heads use 23.834161s.
The remaining 5.671165s cannot be separated into exact phases from these logs.
The final saved head has mean gap 0.0008578626 and `certified_gap`, at unchanged
initial adapter theta. This certifies only its conditional penalized head.

Let U be the saved mean-gene penalized objective including the adapter prior,
Delta the normalized head gap, and V(theta) its exact conditional minimum.
The source gives **U-Delta <= V(theta) <= U**. The theta-only prior shifts both
bounds equally. Two complete trial records therefore give a stronger conclusion
than rejection by a conservative Armijo threshold:

| Trial | eta | Old U / Delta | Candidate U / Delta | Candidate lower bound minus old upper |
|---|---:|---:|---:|---:|
| 0 | 1 | 96.303613 / .104548 | 97.661511 / .768674 | +.58922354 |
| 1 | .5 | 96.247837 / .000858 | 98.148141 / .799236 | +1.10106880 |

Subject to the finite-precision conditional certificate, both proposed theta
values have worse profiled objective than the incumbent. Removing only the
old-gap subtraction would not make these two candidates improve it. Trial 2
(eta .25) is only `entered`: its core head receipt returned, then
`expired_stage=after_head_solve` prevented full candidate evaluation/commit.
It must not be labeled a verified third candidate. Smaller steps were not reached.

The outer update is theta-eta*g with eta starting at 1, independently of
`fit.lr=.003` used by Adam. The first two parameter displacement norms are
371.6274 and 182.0774. Their scale is observed in saved gradients; parameter
or feature arrays were not read, so tanh saturation or a causal failure mechanism
is not established. The final small head gap does not certify outer stationarity,
adapter-gradient accuracy, unpenalized risk or held prediction.

## A distinct inner-fit candidate-reuse opportunity

In `psd_reference_profile__c0__D1`, outer1/trial0 has candidate U=57.20473691,
rejected against 56.59100275 from incumbent U=58.17985608, Delta=1.58833567.
Refining the SAME incumbent theta later gives U=57.90334198, Delta=.15599656.
Its tightened lower bound 57.74734542 exceeds that already evaluated candidate's
upper bound by **.54260851**, proving a profile-value improvement was available.
Using the original gradient Armijo term also yields an accepting threshold
57.74682776. The frozen code recomputes the gradient and proceeds to eta .5,
without reconsidering the prior candidate; the fit subsequently caps.

This is a concrete acceptance-efficiency opportunity: retain verified candidate
states and recompare them when the incumbent bound tightens. It requires a NEW
algorithm/version to implement and has no measured held benefit. It cannot be
used to relabel the final ref-profile's two genuinely worse trials. Selected
inner reference c0 fits did accept 3/2/3/1 outer updates; the whole optimizer did
not uniformly fail to learn.

## Reference-estimator and transfer evidence

Root's exact masked residual identity is
MSE = sum_g(n_g/n)*mean_residual_g^2 + centered residual MSE. Case-equal means:

| Arm | Raw MSE | Gene-mean residual component | Centered component | Mean case predicted/observed selected-panel total ratio |
|---|---:|---:|---:|---:|
| PSD direct profile | 118.4733 | 61.8527 | 56.6206 | 1.4287 |
| PSD reference profile | 148.6994 | 88.6306 | 60.0688 | 2.0869 |

Of reference-minus-direct's 30.2261 excess MSE, 26.7779 (about 88.6%) is in the
gene-mean residual component. That component increases in all four cases;
centered error improves in H1. This localizes much of the observed excess to
gene-wise mean error rather than uniformly worse centered variation. It does
not isolate capture depth, tissue composition, source shift or model bias, and
does not license held-RNA scaling, calibration or refitting. Totals concern the
fit-defined selected panel and sampled supports, not whole-transcriptome depth.

## Costs, computation and limits

| Arm | Status counts | Sum source fit seconds | Head calls | Outer accepts | Adam commits |
|---|---|---:|---:|---:|---:|
| softplus | 9 cap | 390.1177 | unavailable/not applicable | unavailable/not applicable | 280 |
| PSD direct | 4 cap / 4 step limit / 1 head-limited | 314.9123 | 74 | 29 | 0 |
| PSD reference profile | 6 cap / 3 step limit | 361.3087 | 56 | 24 | 0 |
| PSD reference BP | 9 cap | 387.6873 | 0 | 0 | 267 |

All 36 reports retain finite saved states and failure=null. Nominal card fit
budget is 45s; the runner passes 43s to every source fit, reserving 2s. Source
elapsed can slightly exceed 43s around nonpreemptible work; the saved supervisor
passes its declared limits. Sum source fitting time is 1454.0261s, distinct from
1499.104s supervisor time. Count units remain separate: 557 Adam attempts/returns,
547 commits; 130 head calls, 19956 attempted iterations, 20048 spectral proposals,
19916 head commits, 92 restarts; 101 outer trials/53 accepts. A cap or step limit
is not convergence; even certified inner heads can have poor patient transfer.

Frozen source matches the card for seven relevant files. Computation uses compact
C/t/u moments and analytic fixed-Q cotangents; weights pool ORIGINAL observed
entries per patient before .8on/.2off duplication. Targets are offset by
epsilon_m*row_mass only for the QP; saved raw risks use original Y. q anchors and
non-intercept trace penalties are fitted inside each boundary. Raw-H reference
coordinates are fixed and wholly patient-excluded during fitting, cached once per
case; theta trials recompile moments. A three-patient inner query is trained
against two-patient reference views and validated against three; final training
views use three patients, while new held queries use four. This is lawful but
creates a reference-view/finite-sample transfer concern, not proof of its cause.

The supported diagnosis has coexisting finite optimization, acceptance-efficiency
and reference/patient-transfer limitations. It establishes no absent-H-signal,
biological-state, causal, independent-confirmation or journal-level conclusion.
Same eight adaptive HER2ST cases, one seed, one cohort and unresolved source/
clinical aliases/capture/pretraining limits remain. No old card or result is
reopened, and no cap/rank/step/seed rescue was performed. **COMPLETE_STOPPED.**
