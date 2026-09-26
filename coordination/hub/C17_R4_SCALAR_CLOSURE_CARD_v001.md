# C17-R4: direct solution of the scalar nugget stage

2026-09-27. Prospective formulation under D097, following a return to the actual one-dimensional objective after the closed R3 attempt. Source construction only until final independent source acceptance and a separate root release. No R3 restart, failed-fit reuse, solver/precision search or threshold relaxation.

R3 passed10/10/tiny1 and accepted497 of498 science calls, completing three inner folds plus the fourth candidate grid. Index499, fourth-fold blend/nugget lambda1/gene6, returned Solved/optimal and passed raw residual/gap and canonical-expression checks, then failed the inherited original-objective/epigraph gate. The failed component scalars were not saved; its precise subcondition and cause are unknown. No checkpoint/evaluation exists. Preserve R3 as CLOSED_UNCERTAIN_COMPUTATION_PRE_EVALUATION / NOT_EVALUATED. All old attempts remain closed. The independently reviewed scalar formulation below, rather than another generic-solver adjustment, motivates this separate finite card.

## Scalar objective and deterministic solution

Every fixed-mean SPLIT_FIELD_BLEND_NUGGET nugget stage has the same backend-scale8 objective

    min over tau>=0: P(tau) = sum_j w_j * abs(h_j*tau - y_j) + lambda*tau,

where w_j=24*row.weight, h_j=row.xt, y_j=row.y-row.xa@alpha-row.xb@b-row.xm@vec(b*b'), with mean coefficients frozen by that stage's own preceding fit. Require finite inputs, nonnegative weights/h, and lambda>0 from the unchanged grid. Reject negative h rather than clipping or changing its meaning. Keep every h=0 row's constant loss; never divide by zero. Zero-weight rows contribute zero loss but retain their original row/epigraph record.

For h>0, abs(h*tau-y)=h*abs(tau-y/h). Thus form breakpoints y/h with weights w*h, plus a breakpoint0 of weightlambda. The lower weighted median is the first ordered breakpoint where cumulative mass reaches half the total; use stable deterministic sorting and deterministic summation. The smallest nonnegative minimizer is max(0,lower_median). This restriction to the nonnegative domain is an exact optimization rule, not projection of a failed numerical fit. Retain negative targets normally. All-zero h gives tau0. No epsilon-based merging of distinct breakpoints or tuning of numerical thresholds.

The objective and feasible set are unchanged. **New tie convention:** choose the smallest nonnegative minimizer when an optimal interval exists. Earlier generic solver selection within a nonunique optimum was unspecified. This tie rule can change deployment predictions and is prospectively disclosed; do not claim bitwise or universal predictive identity to earlier attempts. Candidate/joint/tied/Frobenius/direct estimators are otherwise unchanged. No C17 evaluation has been opened to select this convention.

## Independent scalar certificate and original checks

Use the original scalar LP dual

    max over u: D(u)=-sum_j u_j*y_j,
    abs(u_j)<=w_j,  lambda+sum_j h_j*u_j>=0.

For tau>0 construct u from breakpoint signs, choosing values in [-w,w] at tied active breakpoints to make the slope zero; for tau0 choose a feasible right subgradient. h0 rows retain their constant-loss dual contribution. Verify finite values, nonnegative tau, dual bounds and slope, complementarity and primal-dual gap at the unchanged1e-7 relative/absolute policy. Check the original residuals, t_j=abs(h_j*tau-y_j), every epigraph inequality, and original-coordinate PSD/tau for M=b*b'. Recompute original loss/penalty and complete objective independently, including the correct original-gene scale1/8. No clipped primal/dual solution may hide a failed certificate; arithmetic failure closes the attempt.

Retain the actual production LP builder for zero-solver canonicalization: assign the analytic tau and t, audit its zero P/c/OFFSET and variable mapping, and compare canonical value, expression and independently reconstructed original scalar objective. This is canonicalization only, never a backend call. Do not call a helper that requires solved Problem.value, assign fake solver status, or label these records Clarabel residuals. Save a separately typed closed-form primal/dual certificate, with all diagnostic scalars available on rejection. All520 other scientific backend solves keep the R3 exact-congruence representation, original-coordinate checks and existing Clarabel status/accuracy settings. The scalar stage is solved this way uniformly for all104 role/gene/lambda cases, not as a fallback on failures.

## Finite execution, accounting and ownership

One new compound real/run01, exactly ten existing literal test categories and one tiny backend solve. Extend zero-solver production checks within those categories to cover a positive scalar optimum, boundary0, a flat optimal interval and the prescribed lower endpoint, negative targets, h0 constants, invalid negative h, and deliberate primal/dual/epigraph rejection. No standalone tests or extra optimizer probe. Retain transformed joint/Frobenius/tied/blend mean and affine canonical regressions. Same source-only review then root release boundary.

The full run has at most520 scientific backend calls (104each candidate,tied,Frobenius,direct,blend mean),104 closed-form nugget stages and five nuisance fits. Journal backend and analytic stages separately with honest before/accepted/rejected events and exact context. Require both counts and all624 stages before checkpoint; do not count an analytic evaluation as a backend solve or invent its status. Fixture backendtiny1 is separate. Durably save each accepted gene/stage certificate. Preserve complete checkpoint before evaluation RNA or saved C15/C16 row decoding. All fits start fresh, without R3 partial reuse.

Same four fit/five adaptive evaluation patients,26sections,8genes,13questions,three shared lambdas and equal-family LOPO. Candidate plus four newly fitted controls and all14 saved scientific references gives19 arms/18 controls;strict candidate superiority separately in allC/G/H. New rows13,520 and evaluated rows27,664. Same ncal0/qInfinity/zero calibrated claims, adaptive development and unmet originalN3/realS5. Record the new scalar tie convention in checkpoint and summary. No change to data, features, original energy Grams/epsilon, penalties, endpoint or strong-control availability.

New paths only: src/c17_split_energy_r4.py; tests/test_c17_split_energy_r4.py; experiments/C17_SPLIT_ENERGY_R4/{run_c17.py,invoke_c17.ps1,execution_config.json,input_manifest.json,source_lock.json}. Inherit all118 final R3 lock members and bind its source-lock file, actual attempt/fixture/journal/stderr and completed result/review receipts. Main Sol core/runner/lock/results; helper Sol tests/wrapper/config/manifest; Astra narrow source/result review; root card/core/recovery/release/Git. Old source/results unchanged. No numerical invocation before acceptance/release.

Global prior407.14967reservedCPU/399.6271766conservativewall preserves all charges includingR1's320CPU reservation. R3 used7.875CPU/39.6682828wrapperwall/380968960Bpeak;root46.849s is a conservative observation bound, not runtime. New cap250CPU/450startup-inclusivewall/1GiB/48MiB/one thread within900/1800global. One attempt,zero retries/repairs/fallbacks. If any part fails, close the card, record the unresolved computational limitation, and do not immediately append another numerical continuation. No server/install needed.
