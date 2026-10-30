# D404 native-risk accounting at the frozen synthetic law

Status: POSTHOC_DIAGNOSTIC, no refit or independent confirmation. Original
learning source/results remain immutable. The new script reconstructs the original
8 fitting and 24 fresh synthetic cases using their frozen seeds. It never calls
fit/main, updates a model, or selects a predictor. CPU execution completed exit0.

For each frozen H, m=E[Y|H], and a predictor f independent of fresh Y,

    E[(Y-f)^2|H] = Var(Y|H) + (m-f)^2.

Under the declared mixed Poisson law with clipped Gaussian log rate T,

    v(H) = m(H) + E[exp(2 clip(T))|H] - m(H)^2.

The second moment follows from exp(2 clip(T,-L,L)) =
exp(clip(2T,-2L,2L)); hence use mean2t, variance4s2 and limit2L.
This includes RNA-private variation and H-unresolved tissue variation, not only
Poisson shot noise. Native index/gene/case averaging follows the ORIGINAL fresh
endpoint, without its training masks. Correlation across entries does not change
this mean marginal squared risk; it would matter for uncertainty statements.

| Frozen synthetic law | Common v | Inverse excess | Factor excess | Inverse expected count-risk gain vs factor |
|---|---:|---:|---:|---:|
| Shared signal |2.739377|0.332855|0.474152|4.39693%|
| No H signal |4.428302|0.205637|0.673961|9.17875%|
| Stain transport flip |2.665939|5.284867|5.658908|4.49307%|

These are conditional expectations over native Y at the reconstructed frozen H,
not realized observed count MSE. Original stored per-case excess errors are reused;
terminal predictions cannot be independently recomputed because terminal model
parameters/predictions were not serialized. Input tensors also were not serialized
in the original inverse JSON: source, seeds, traces and errors were retained. The
new replay checks fitting observed-entry counts against the original result but
cannot prove byte identity with inputs that were never saved. Do not claim a fresh
reproduction of the learned predictors or silently rerun them.

For target reduction t, candidate excess must obey

    e_candidate <= (1-t) e_reference - t v.

At t=.2, a necessary condition is e_reference >= v/4. For shared-signal frozen H,
even zero excess would reduce this factor's count risk by only about14.75%.
This is a property of this synthetic law/control on these H, not an impossibility
bound for real histology or a reason to pick an easier reference/endpoint.

Two explicit diagnostic constants were also computed, separately from the
original finite120step constant. The population oracle uses the known marginal
Gaussian count law and is unavailable to a real learner. The posthoc fitting-only
constant exactly minimizes original case-equal masked squared error:

    c_g = [sum_c sum_i M_cig Y_cig/O_c] /
          [sum_c sum_i M_cig/O_c], O_c=sum_ig M_cig.

It is a new analytic control exposed after outcomes, not a preregistered result or
an optimizer of the original composite Poisson/MSE/ridge objective. Its excess
errors are2.153100, .121528 and1.778186. The original finite constant's errors
2.142387, .120499 and1.770537 are slightly lower here; no neglected huge constant
optimization failure is established. Under no-H truth the population oracle
excess is numerical zero, confirming an unconditional boundary at the law level.

Consumer: complete scientific method reconstruction must improve an estimable
H-only native mean relative to a strong same-information predictor. Larger excess
percentages, covariance fit and inverse terminology cannot certify raw-risk gain.
This diagnostic changes interpretation, not the original >=20% real grouped goal,
the current mechanism maturity, or permission to prepare a real pilot.

Exact source hashes and per-law risk records: d404_native_risk_diagnostic_v038.json.
Independent review is complete in d404_native_risk_review_v038.json. A separate
dense observation-space Gaussian solve and quadrature over576 regenerated
site/gene pairs agree (second-moment max error1.57e-13, common-floor max error
1.78e-15). Pure-MSE constants independently agree within4.45e-16. This verifies
the named accounting only; the original terminal-predictor and input-byte limits
remain. No further checks are needed absent a changed diagnostic or new concern.
No old experiment was restarted.
