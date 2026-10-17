# CPU64 observed-target native head/profile solver

2026-10-17. NEW source-only candidate mechanism; scientific mainline unselected.
The implementation follows the complete count-scale derivation and the D216
global source contract. It does not read images, weights, RNA files or old runners.

`HeadState(alpha[d], W[d,K], eta[K,G])` stores immutable CPU float64 values.
`HeadProblem` fixes `h[J,d]`, canonical sparse `SupportOperator`, observed
`Y[N,G]`, boolean `M`, row weights, kappa, beta, and the actual alpha/W ridge
coefficients/reference. Its final feature is exactly one. Missing counts and
cotangents are removed with `where` before arithmetic. No clipping, weight
normalization, gate recentering, hidden count normalization or eta ridge occurs.

The resident forward is `a=exp(h alpha)`, `w=softmax(h W)`, `V=a*w`,
`B=softmax(eta)`, `S=A V`, `mu=S B`. `evaluate` returns the full original masked
score and both penalties once, plus immutable current arrays and native score
gradient. `jvp` returns the FULL native mean direction; `adjoint` masks its input.
`gradient`, `image_cotangent`, `prior_hvp`, `curvature_action`, `normal_action`
and `diagnostics` use the same state. The image cotangent has zero final constant
column and excludes image penalties, which the image learner must add once.
An evaluation from another problem or another head is rejected.

`profile_bias` updates only existing `alpha[-1]`, with its actual ridge anchor.
It brackets the convex scalar derivative and uses safeguarded Newton/bisection,
then checks the full original score. No-data/no-ridge and allzero/no-ridge have
distinct nonfinite-root boundary statuses. The profile is sequential conditional
calibration; it is not a Schur-complement-eliminated Fisher.

`solve_head` performs optional bias calibration and finitely many joint GGN
transactions. The analytic normal operator is `J* C J + H_prior + tau D`, with
`C_i=r_i omega_i (diag(1/mu_i)-11'/(kappa+t_i))` on observed genes and stable
centered action. It uses positive fixed `D`, zero-start PCG, an extra explicit
residual matvec, finite damping attempts, an optional declared gradient fallback
(disabled by default), and full-objective Armijo. All returned accepted parameters
remain exact CPU64. There is no cast back to GPU32.

Every public optimization primitive requires an explicit `SolverBudget`; all
root/CG/damping/trial/head/time caps are finite. `WorkLedger` counts executed
primitive work, including failed attempts. `StepResult` contains the latest
complete accepted state/evaluation, objective, history, ledger and accepted
damping. Rejected proposals never mutate that state. TIME_LIMIT differs from
trial exhaustion, numerical failure and linear failure. Deadline checks surround
individual NumPy primitives; they are cooperative and do not hard-interrupt a
single BLAS/operator call. HEAD_GRADIENT_TOLERANCE_REACHED is only a head check;
MAX_HEAD/MAX_CG/ROOT_BUDGET are not optimum certificates.

This slice implements FULL-MEAN mode only: resident `N*G` means and cotangents,
plus `J*d`, `J*K`, `N*K`, `K*G` and PCG vectors; no `N*J*K*G` or `P*P`
production matrix. Per forward cost is `O(J*d*K+E*K+N*K*G)`; an operator product
uses one J action, one C action, one adjoint and prior/damping. The conservative
`workspace_estimate(state)` is checked before forward/operator work; its default
256MiB bound concerns numeric arrays, not measured process RSS or prefix caches.
Gene streaming is not implemented or claimed. Dense matrices appear only in tiny
independent tests. No throughput, biological utility or learning advantage follows.

The bounded focused check and exact source/test/dependency/log hashes are in
`completion_v001.json`. Primitive bias/head acceptances there are fixed-literal
behavior checks, not fitted image learners or scientific attempts. No toy learning
trajectory, actual encoder invocation or old experiment is run.
