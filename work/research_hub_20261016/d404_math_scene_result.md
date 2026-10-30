# D404 field-correspondence mathematical core

Status: OPEN_CONSTRUCTION. These are executed, named small mathematical checks,
not a fitted estimator, scientific validation, production interface or real gain.
Owner RootV037 / PLAN21.2. The parked encoder/response/CD queue was not used.

Executable: `d404_math_scene.py`; numeric record: `d404_math_scene_result.json`.
Command executed locally:

```powershell
python C:/Users/fsy/Desktop/VirtualST_Methods/work/research_hub_20261016/d404_math_scene.py
```

Final source SHA256:
`0eece3572fc4dd99f566ee45a465fcb87970b8c936ac0e7a152e9827e0036bd5`.
Python3.12.5, installed PyTorch2.6.0+cu124, CPU float64, one Torch thread,
seed404. No dependencies, weights, data or project source modules imported.

## Actual computation

The core retains three native query rows and three reference rows, including a
reference gene missing value stored as NaN behind its explicit mask. A full
query-reference coupling includes a null column. Its energy contains H-only
unary cost, real-only pair distortion Q, prior-weighted Pearson columns and
prior-relative KL. Four clipped prior-relative mirror updates differentiate
through the entire finite map. H-only symmetric niche relations use the same
softplus distance rule on both query and reference. An H-only unique-anchor
start is used by the branch computation; the lower-level finite-map check uses
the unary start to isolate it.

At every projection, bounded bisection solves the interior fixed-overlap scalar
equation. A custom backward implements the implicit derivative of that equation;
it does not autodifferentiate bisection decisions. Residual, bracket width and
D qualification must all pass. The failing-state branch routes its declared
prior to fallback, with no gradient through its failed solve. At overlap0 there
is an exact null coupling; overlap1 uses exact real-row softmax. Endpoint-face
entropy uses 0log0=0 and ignores absent-coordinate entropy derivatives; no
unconstrained derivative across an endpoint face is asserted.

Observed count values transfer without renormalizing missing probability into
tiny matches. The remaining mass receives the native fallback for every query
row. A learned scalar scene gate differentiates through both unary and Q score
paths and mixes that transfer with fallback. The local branch uses the same
bank, masks and fallback. The deployed mean is l+gamma(j-l). `query_mean`
accepts query H and saved bank/parameters/fallback/gamma, with no query RNA.

For one prospectively fixed all-gene group, `profile_gamma` solves the bounded
scalar ratio exactly with positive count-squared ridge. Only this exact
profiled objective uses the envelope derivative; the finite correspondence,
relations, scene gate and fallback remain in its graph. Training RNA appears
only as masked labels in this function and the synthetic loss check.

## Named checks and observed results

| Named check | Actual maximum error/result |
|---|---:|
| Row masses / fixed overlap | 5.55e-17 / 0 |
| Duplicated-column coupling / masked prediction | 4.16e-17 / 1.78e-15 |
| Duplicated-column energy / aggregate parameter gradient | 5.55e-17 / 2.84e-14 |
| Q against direct four-index sum / analytic P gradient | 1.67e-16 / 1.11e-15 |
| Full-energy P gradient against autodiff | 4.44e-16 |
| Null unconstrained Q derivative | exactly0 |
| Projection implicit gradient vs central FD, scaled error | 2.45e-12 |
| Finite coupling transfer gradient vs central FD, scaled error | 1.53e-10 |
| Profiled loss gradient vs central FD, scaled error | 1.83e-10 |
| All-missing / forced failed-root fallback | exact fallback for all rows |
| Count scaling c3, ridge scaling c9 | gamma difference1.67e-16 |
| Zero contrast | exact gamma0 |

The split operation duplicates one original reference row, with identical H,
relations, counts and masks, and divides its prior into two equal parts. It is
not a regridding or cell-resolution claim. In the real/null derivative check,
real row mass differs from full query mass by up to0.10676; substituting full
query masses would therefore be a materially different derivative.

Final projection residuals are at most2.22e-16 and D is approximately0.2007 in
the named finite-map fixture. FD step is1e-5; tests remain away from clip,
anchor-selection, admission and gamma-boundary ties. Gamma is0.4947970958,
profiled penalized objective0.0400955609, data risk0.0205096276, local data
risk0.5305246200, ridge0.08 count-squared. The synthetic labels deliberately
create an interior gamma case: this numerical comparison has no predictive
benefit interpretation.

The observed-count risk check independently constructs each linear estimator's
query Poisson variance, reference Poisson variance and squared bias, then compares
that calculation against the specified closed formula. At means10/20 with no
reversal, per-nonzero-site risks are47.5 for local averaging,30 for hard correct
copying and28.26923077 for oracle shrinkage gamma10/13. Including a zero-rate
anchor gives31.66666667,20 and18.84615385. Hard copying is harmful for means2/3:
risk5 versus local4. Reversal probability0.6 gives hard risk90 versus local47.5,
and oracle bounded gamma0. Maximum formula/moment discrepancy is3.55e-15.
These calculations use independent Poisson query/reference counts and mapping
errors independent of counts. They are not fitted assay noise or alignment rates.

## Repairs and limits

The specification's material derivative repairs are executable: Q uses real
marginals with exactly zero unconstrained null derivative; Pearson gradients
divide by reference prior; entropy and initialization are relative to prior;
root gradients use the defining equation; gate and learned relation paths remain
attached. No interior derivative failure was observed on the first named run.

Inspection then identified the endpoint 0log0 hazard and absent-coordinate
entropy derivative. The face-aware repair was followed by an expanded endpoint
check that failed with `TypeError: 'NoneType' object is not subscriptable`:
the new overlap0 shortcut returned failure instead of its exact null coupling.
That return was repaired, and exact endpoint fallback was distinguished from
failed qualification. The final full named-check invocation exited0 and reports
`named_checks_passed=true`. Both endpoint finite-map energies and branch means
are finite; their overlap errors are below1e-12.

This isolates one scene, one H-only anchor start, one interior overlap and one
gene group. It does not instantiate donor episodes, the full state bank,
multi-start tie enumeration, a finite outer fit, selection or serialization.
The split check covers the correspondence/transfer core, not duplicate-anchor
enumeration. D_min1e-8 is an admission threshold, not a proof that every allowed
clipped-logit state has adequate conditioning; failures remain fallback states.
Nonconvex usefulness, initialization adequacy, observed-group generalization,
assay noise, native endpoint improvement and the original real>=20% goal remain
open. No real experiment, benchmark, production test suite or server was run.

Only `d404_math_scene.py`, `d404_math_scene_result.json` and this record were
written by this owner. Existing canonical/source/test/legacy dirty files were
not edited.
