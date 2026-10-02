# D137 guarded mean learner: author freeze after repair1

Essential engineering checks passed. Independent source acceptance is pending. The initial attempt used7 public fit callbacks,2 small independent convex-oracle optimizations and26 passing checks. Root-preserved exact initial files and explicitly allocated NEW package repair1/2 to strengthen mean acceptance. One targeted mean callback added5 passing checks without refit/coefficient change or full-suite replay. Cumulative author use is8/12 callbacks,2/2 generic oracles and1/2 shared repairs.

## Frozen files and API

Source src/m1_guarded_mean_learner.py SHA256 d4293a84907931932d982ab389eaae3b9f11341f905d29c21338ed0342d954e7 (19943B).
Test tests/test_m1_guarded_mean_learner.py SHA256 fb18340b535e45ff0c33dd0f1b475d5aa52e949b7a1bce4064db761ace39962e (13859B).
Immutable dependency remains85472ec7c8035e69117e52a7057f9117a932205b15eecb4e7f4b2ed512966ce6.

The companion JSON retains exact pretest source/test, initial source-preparation draft, first PASS stdout/journal, initial metadata failures, repair entry and pre-targeted source/test, targeted stdout/journal and final pins. Root archive initial_guarded_package_v001 independently preserves the exact initial4-file package. Initial snapshot telemetry was corrected1->6 with no replay; all actual calls remain explicit.

Exports: FeatureMap, FittingPreparation, CorrectionModel, ImagePatient, FitTruth, NumericalFailure, DIMENSION, prepare_fitting, fit_correction(prep,arm,lambda_,tau=None), predict_correction(model,image,baseline_packet,alpha=1), model_snapshot. Exact arms are GUARDED_MEAN_REPORT_CORRECTION, DIRECT_HARD_MAX_RELATIVE_CORRECTION and MEAN_TRUST_CORRECTION; lambda menu .001/.01/.1/1. GUARD/hardmax alpha remains1; mean permits shrink. model.status/model.diagnostics and NumericalFailure.code/.diagnostics expose acceptance or explicit computation uncertainty. Deployment state has no fitting truth/report/native statistics and returns one complete baseline/correction/raw/clipped field.

## Fixed algorithm and acceptance

GUARD uses mean report excess plus positive ridge under native trust and exact scalar report bands. Exactly r0 rows have free equality multipliers, nonzero rows have nonnegative upper/lower multipliers; nearzero r is not rounded. Hardmax uses a true simplex dual and max(E) primal without entropy. New arms use one analytic-gradient SLSQP concave dual, full773 orthogonal/Woodbury evaluation, no rank truncation/whitening/fallback/restart. Caps300 iterations/800 joint evaluations include final dual evaluation.

One immutable native radial check/construction precedes one complete fresh GUARD/hardmax certificate per ordinary fit. Scaling preserves exactly feasible bands containing0; it does not automatically restore arbitrary band violations. Exact h0 returns zero only after the valid support/nullspace certificate. Other failed finite/face certificates mean uncertainty.

Mean fits once with the immutable old objective/solver/coefficient. It preserves immutable_mean_certificate and immutable_mean_counters, then applies the same new weak-bound certificate with uniform pi, old mu, mean primal and no report bands. Thus each ordinary mean callback has2 certificate attempts (old+new), not2 fits or optimizations. Legitimate exacth0/unique-zero nullspace acceptance is explicitly retained. A stronger certificate rejection rejects the new control without changing coefficients or falling back.

Native tolerance1e-9*(1+N0); band tolerance1e-9*(1+max(abs(l),abs(u))); gap tolerance1e-7*(1+abs(primal)+N0); relative linear residual tolerance1e-9. Numerical acceptance is approximate at fixed tolerances, not an exact minimizer or deployment guarantee.

## Global weak bound and cost

For the full stored native eigensystem, compute R=H-Vdiag(d)V' and O=VV'-I with conservative gamma GEMM/subtraction/row-sum bounds. Then h_floor=min(0,min(d))*(1+O_bound)-R_bound bounds original H without eigenprojection/truncation. Fresh original K/b assembly error is bounded; ell=lambda+mu*h_floor-K_assembly_bound is rounded down and rejected if nonpositive. Positive ridge or Cholesky success alone is insufficient.

A fresh original-coordinate solve yields an exact-residual norm bound including floating GEMV and K/b assembly error. With positive ell, b'K^-1b<=2b'x-x'Kx+residual_bound²/ell. Quadratic/constant rounding allowances give a weak dual lower bound; original native/band feasibility and primal-minus-lower-bound gap accept or reject. Finite multiplier attainment is not assumed. The source fixes standard finite binary64 gamma conventions; independent review remains required.

Each NEW full certificate costs4 dense native spectral products,2 report Gram products,3 full original matrix matvecs and1 full Cholesky/solve. An ordinary mean callback additionally charges its executed immutable old certificate (1 report Gram,5 full matrix matvecs,1 full Cholesky/solve) and old dual solves. Nullspace spectral norms/products and direct helper calls are recorded separately; no runtime/memory guarantee follows this small correctness run.

## Actual cumulative accounting

| Item | Actual |
|---|---:|
| Public fit callbacks; accepted / deliberate rejected |8;7 /1 |
| Fit optimizer iterations / joint evaluations |37 /45 |
| Fit certificate attempts (including old mean checks) |9 |
| Native radial checks / applications / extra GEMVs |6 /0 /6 |
| Small generic oracle optimizations |2 |
| Oracle iterations / objective evaluations / gradient evaluations |8 /9 /8 |
| Gradient-only dual evaluations |22 |
| Additional direct certificate arithmetic calls |2 |
| Fitting/manual preparation eigendecompositions |10 |
| Independent2D closed-form linear solves |1 |
| Accepted / deliberate rejected prediction attempts |1 /4 |
| Deployment snapshot calls |6 |

There are67 small dual Cholesky/solve pairs including gradients and both executed immutable mean callbacks. Ordinary/direct full certificates have9 full Cholesky/solve pairs in total. Seven NEW native spectral checks contribute28 dense spectral products; all old/new certificate report Grams total16 and full certificate matrix matvecs31. Two nullspace checks separately execute6 spectral-norm SVDs,2 native-null products,2 report-null products and2 native-objective GEMVs by immutable-source branch accounting. These are helper operations, not additional fits.

Initial26 checks cover inactive-guard mean identity, active direction/native/bands, independent guarded QCQP/hardmax epigraph, analytic gradients, exactr0/free equality, nearzero non-rounding, exacth0 zero, unsupported null rejection, direct hardmax-zero weak bound, bad-primal rejection and field/query/truth/recipient/alpha isolation. Targeted5 checks confirm unchanged mean coefficients against an independent2D linear solution, old certificate retention, new positiveell weak bound, mean primal and complete old/new operation charging. Small in-memory/manual convex inputs establish only these engineering properties.

No real NPZ/RNA/image payload, scientific fit/card, RESOURCE fixture, old source/original/core/Git edit occurred. Four author callbacks remain reserve; no oracle margin or optional replay. Root cache/runner integration, independent source acceptance, separately authorized3-fit RESOURCE measurement, concrete caps/private/card freeze and a new scientific invocation remain dependencies. Old negative/UNKNOWN/closed allowances and user mainline/material boundaries persist.
