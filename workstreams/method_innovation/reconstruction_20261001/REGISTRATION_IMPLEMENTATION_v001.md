# REG-R1 correctness implementation v001

2026-10-01 Asia/Shanghai. Owner: /root/discovery_readonly, under root's scoped D114 authorization. Root alone owns scientific cards, core integration and Git. This implements the selected DISC-P1/V1 descendant for computational review. The implementer authored DISC-P1; this receipt and its self-tests are not independent scientific review or evidence of efficacy. No scientific teacher, report-score computation, calibration, source-RNA read or scientific run was performed. Transport remains unselected.

## Frozen object and lawful interfaces

`src/m1_registration.py` exposes `RegistrationField`, independent `binomial_log_likelihood`, `registration_objective`, `registration_posterior`, and `frozen_configs`. Public features have shape `[P,K,N,D]`, H&E/coordinate/metadata-only prior `[P,K]`, fitting numerator/eligible totals `[P,N]`. Fixed positive P,K,N,D; no sample mask. Zero-total sites with zero numerator contribute zero likelihood and remain in the fixed N normalization. Counts/totals must be finite nonnegative integers, numerator <= total; priors are finite nonnegative and patient-wise normalized.

`logits(features, prior)` returns differentiable `[P,K,N]`. `objective(features, prior, counts, totals)` returns the penalized fitting objective. `fit(features, prior, counts, totals, max_iter=80)` returns the module. `predict(features, prior)` accepts exactly those two inputs and returns one query-independent native field `[P,N]`. It accepts no target RNA, counts, query, operator or posterior. Fitting arrays and nuisance responsibilities are not retained on the module.

Shared field is one MLP, `z = b_out + w_out @ tanh(W x + b_hidden)`, reused across all patients/sites/shifts. Flex context uses the same one-hidden-layer template on the full flattened K*D bank at each site, its global native-site mean, and supplied K-vector prior. It emits one logit per site, replicated across shifts; ordinary `mean_field` fitting is the flexible-field comparator. The shared learner receives the same bank and prior, with a shift-wise function restriction. Native mode explicitly restricts fitting and prediction to the declared center bank index (default0).

## Exact objective and inference

Let `ell_pki = C_pi log sigmoid(z_pki) + (L_pi-C_pi) log sigmoid(-z_pki)` and `ell_pk = sum_i ell_pki`. The primary objective is

`J_joint = -(1/P) sum_p [logsumexp_k(log rho_pk + ell_pk)/N] + lambda mean(theta^2)`.

Normalization is outside logsumexp. Every parameter, including biases, enters the mean-square ridge term. Count combinatorial constants are omitted: their per-patient site sum is independent of k and theta, so restoring them changes each objective by the same data constant and leaves fit gradients and nuisance responsibilities unchanged. An optional binomial helper restores the constants for audit.

The SAME shared class has six fitting modes:

| Mode | Patient data log-likelihood before negative patient averaging |
|---|---|
| joint | `logsumexp_k(log rho_pk + sum_i ell_pki)/N` |
| site_mixture | `sum_i logsumexp_k(log rho_pk + ell_pki)/N` |
| expected_log | `sum_k rho_pk sum_i ell_pki/N` |
| mean_field | Binomial log likelihood at `sum_k rho_pk sigmoid(z_pki)`, averaged over N |
| native | `sum_i ell_p,center,i/N` |
| MAP | `max_k(log rho_pk + sum_i ell_pki)/N` (first-index tie rule) |

Stable log-sigmoid and logsumexp are used, including separate log-mixture probability/complement in mean_field; no probability clipping changes the objective. Fit-only posterior is `softmax_k(log rho_pk + ell_pk)`. All modes except the explicitly center-only native control deploy the PRIOR average `sum_k rho_pk sigmoid(z_pki)`, including MAP. They never deploy a fitting-RNA posterior or hard fitting assignment.

One-site joint equals site_mixture; it does not universally equal expected_log or mean_field. A point prior at the native center collapses all six modes. A shift-invariant shared field collapses predictions and constrained field gradients; MAP retains the additive data-independent `-log(max_k rho_pk)/N` objective constant. These qualifications are tested rather than claiming stronger false scalar equalities.

## Frozen fitting and opportunities

Shared menu: width4/8 x ridge0/.01. Flex context: width8/16 x ridge0/.01. Seed0 is the single permitted deterministic initialization; local torch Generator initialization neither resets nor consumes global RNG. Hidden weights use uniform +/-1/sqrt(input dimension), output weights +/-1/sqrt(width), biases +/-0.1. No preprocessing or tuning is learned in this package.

CPU float64 and torch single thread. One full-batch LBFGS optimizer per fit, lr0.5, history10, tolerance_grad1e-7, tolerance_change1e-9, max_iter=max_eval<=80. No line search (`line_search_fn=None`), so additional line-search evaluation budget is exactly0. A closure guard independently enforces the objective-evaluation cap. Actual closure evaluations, iterations and objective trace are recorded in `fit_stats`; reaching the bound is not a convergence claim. Root controls future patient/tuning roles and equal report-selection opportunities.

## Computational verification and one resource fixture

TDD red stage: the owned new test module failed because `src.m1_registration` did not yet exist. An earlier `unittest tests.test_m1_registration` command hit the repository's absent tests-package import route; the corrected discovery command demonstrated the intended missing-module failure. No numerical bug repair was needed. Green stage: all11 behavior tests passed in0.194s before the resource fit. They cover the independent scalar-binomial oracle, optional constant, outside normalization, one-site and point-prior identities, generally distinct joint/site estimators, shift-invariant gradients/MAP constant, finite-difference gradients for every mode, extreme logits/zero and full/zero-total counts, invalid input rejection, fit-only posterior, prior-only deployment/API RNA exclusion, deterministic initialization, patient/site equivariance and mean-square ridge/menu.

Run behavior checks (no fits):

`C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe -B -m unittest discover -s tests -p test_m1_registration.py -v`

The separately invoked `run_resource_fixture()` in the owned test file runs exactly one explicitly fixed dummy fit: features `arange(192).reshape(4,3,8,2)/191-.5`, constant prior [.5,.25,.25], literal integer numerators and all totals5. No scientific latent truth, report operator or efficacy endpoint exists. Concatenated float64 feature/prior/count/total bytes SHA256: `25b2806866a647d210b342365b21d614d6264a6941febdd7a9fe9a53d606aa5e`. Config shared/width4/ridge.01/joint/seed0. Python3.12, torch2.6.0+cu124, psutil7.2.2; computation used CPU only.

| Actual one-fit measurement | Value |
|---|---:|
| Objective closure evaluations / iterations | 80 / 79 |
| Fit wall including optimizer construction / CPU | 3.61548870s / 0.375s |
| Optimizer-only wall / CPU | 0.17110350s / 0.046875s |
| RSS sample interval / count | 0.05s / 58 |
| RSS start | 406556672 bytes |
| RSS end / maximum sampled | 491921408 / 491921408 bytes |
| First / last evaluated dummy objective | 3.4543874028292776 / 3.264413551095955 |

RSS is sampled process resident memory, not a continuously monitored peak. Time excludes Python/torch startup imports; optimizer-only time excludes optimizer construction. The last evaluated objective is a numerical trace entry, not a scientific score or a post-step convergence guarantee. Parameters and `[4,8]` predictions are finite; predictions lie in [0,1], iteration/evaluation bounds hold and no fitting-input attributes are retained. Resource invocation count1. Numerical repair count0. No resource rerun or configuration grid occurred.

## Review boundary and next dependency

The source, behavior tests and this receipt are the only new implementation files owned by this branch. The original initial records remain byte-identical. INITIAL_AI_CRITIC_v001 now explicitly labels registration criticism as authored-original DISC-P1 self-criticism, not independent scientific evidence. No other files, scientific data, cards or Git state were mutated by this implementation branch.

Root's independent code review must precede any prospective scientific card. The separate theory agent supplies non-candidate teacher/evaluator families and hostile registration/depth/misspecification cases; root supplies augmented direct-report/flexible controls and frozen roles/menu/caps. This package establishes the checked arithmetic/API behavior and measured tiny resource use only. Real registration-prior validity, finite comparative gain, patient transfer, uncertainty and original N3 usefulness remain unestablished.
