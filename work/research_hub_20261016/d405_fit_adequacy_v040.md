# D405 run02 fitting adequacy reconstruction (V040)

Status: INADEQUATE CERTIFICATION; both full scientific goals ACTIVE/UNPROVEN.
This is fitting-only metadata evidence, not model ranking or scientific loss.
Executable: `d405_fit_adequacy_v040.py`; exact records/pins in the companion JSON.
Four trusted warm/fit containers were CPU-deserialized; no tensor values were
inspected, no raw input or prediction-state file opened, and no fit/inference or
held/query operation ran. Four artifact hashes/bytes match original worker
receipts and remain unchanged. Six inspected source hashes match the frozen card.

## What actually executed

C is the hard LOW-sharing programme branch, P3/R8; its B solver fits four
coordinates/gene (constant plus three singles), not eight full-Walsh coordinates.
The 8 auxiliary outputs are handled by the shared conditional/total mechanism;
native B diagnostics cover only 13,530 remaining genes. All eight spectral
contractions were rejected for `negative_composition_or_tiny_weight`, producing
`SEEDED_FALLBACK`. Configured warm H/B/total budgets of 1/1/1 were conditional on
spectral admission: actual counts are **0/0/0**. Two continuation GEM gradient
updates and two native B passes executed. Gradient events record the fixed-q
entropy-inclusive surrogate; native before/after record the re-evaluated marginal
composite. Their adjacent numbers need not coincide. Original marginal rollback
is checked in source, but that exact before/after pair is not separately persisted
in the gradient event.

R is an independent K32 native A*f reference with 192 private conditional targets
(64 directions times orders1/2/3). It executed two identity-precision warm gradient
updates plus one native A solve, followed by two full-precision continuation outer
transactions, each containing one joint gradient and one A solve. Warm final
2.398628177853489 and continuation initial2.398610938762448 use different teacher
precision; their difference is not another parameter update. Warm objectives and
C objectives have different terms/scales and cannot rank methods.

## Final conditional solver certificates

| Saved report path | KKT max | Required tolerance | Genes failing | Bound hits / coefficient denominator |
|---|---:|---:|---:|---:|
| C completed_fit.payload.report.events[3] | 1.400274302e-3 | 1e-6 | 230/13,530 | 0/54,120 |
| R completed_fit.payload.report.events[1].native_head | 9.394175826e-6 | 1e-8 | 9,703/13,538 | 303,163/433,216 (69.97964%) |

These are actual retained-original-objective native projected-gradient mappings,
not just GN quadratic/QP residuals. C QP residuals describe the damped local
quadratic proposal; its final maximum2.349949728e-4 is not the final native KKT.
Neither certificate covers the whole learned model. No final projected gradient
for full frontend/prior/auxiliary/total/private teacher was serialized.

R's old808,843 bound-hit sum is221,099 warm +284,581 outer0 +303,163 outer1;
the same coefficients are counted at different times. Only final303,163/433,216
is a final A occupancy. Source combines lower and upper hits; side-specific counts
are not stored. Existing final body aggregate max547.146 is below A_upper100,000,
so final A cannot be at the upper cap. Lower-bound sparsity alone is not a defect.
R native cap64 was reached by11,002 warm,10,389 outer0 and9,585 final genes.
Reached-cap count and final failing-KKT count differ and must stay distinct.

## Acceptance, gradients and numerical scales

C's27,064 accepted flags mean two joint +two global native +27,060 per-gene
acceptances, with no rejected flag. It is not27,064 outer iterations. All native
gene steps were1; no invalid QP/fallback occurred. Joint steps accepted0.01 on
first trial; raw gradient norms0.351052 and0.380780 increased. This does not show
joint convergence. Final tail displacement L2 is0.0001032485.

R's9 accepted flags mean four gradient (two warm), three global native (one warm)
and two outer acceptances. All accepted, but each continuation gradient rejected
five trial steps and accepted the sixth/final0.000625. Gradient norms12.0700 and
7.33335 were clipped by factors0.414250 and0.681817; effective steps were
0.0002589063/0.0004261355. Warm gradients were about9.39e-4 with step0.02.
The change in gradient scale after head fitting/precision switch matters for
line-search opportunity. Final tail displacement L2 is0.002377331. Neither tiny
tail displacement nor finite norms is a fit-quality certificate.

## Actual teacher denominator and observable support

Source `d405_conditional_moment_v039.py:full_objective` zeros missing residuals and
divides each source/order quadratic by `3 sources * 3 orders * ALL source H nodes
* 64 probes`. It therefore uses a coverage-weighted criterion; it is not the
eligible-row mean asserted by a per-probe-observed-denominator protocol draft.
Do not label an unexecuted draft as the executed objective.

The private precision **report metadata** stores common/available counts, extracted
without inspecting C/Omega tensors: A345/B293/D306 for every probe and each
order1/2/3. All blocks use common-row covariance with no fallback. Thus every
order has944 eligible of952 full H supports, with8 zero teacher-residual rows.
C metadata separately records complete-A rows346/295/306=947; comparison shows
three complete but zero-total rows and five native-count-missing supports. Exact
per-source full-H denominators are not reconstructed from these phase reports.
Changing to eligible-row denominators would change the fitted criterion and must
be a newly frozen version, not a retrospective interpretation.

## Finite work and a complete prospective adequacy rule

Run02 consumed509.266 serial seconds including fresh-worker setup. Excluding the
shared initial-front creation, C warm+continuation logged42 frontend forwards,
30,464 tail-role rows and18,461,184,000 input-transfer bytes; R logged87 forwards,
62,832 rows and38,076,192,000 bytes. These include actual line-search traversals;
they do not count distinct model fits. Existing peak process RSS is3.361GB/3.323GB
and allocated CUDA peak254.25MB/254.54MB. This demonstrates the bounded two-step
operation only; duration/memory of complete optimization and additional controls
cannot be certified by multiplying iteration counts. There is no live job here.

The following is a **proposed prospective rule**, not a new execution release:

1. Freeze objective/denominators, parameter units, regularization, lawful inputs,
   source weights, initialization/fallback and work caps first. Keep identity warm
   and full-precision continuation separate; charge all actual work to each arm.
2. Native blocks must pass their actual retained KKT tolerances (C1e-6; R1e-8)
   for every gene, with finite/valid solvers and successful original-objective
   guards. A finite64-step solve with remaining failures is incomplete. Resolve
   the active hard genes within the finite budget using warm retained iterates
   and a declared solver/step-scale policy; do not reset or hide them in averages.
3. Re-evaluate every learned block's projected-gradient mapping at the final
   accepted state, after the last native update. Predeclare physical scales and
   the mapping step; proposed dimensionless max residual threshold is1e-4.
   Store the mapping recipe and actual original-composite before/after for GEM.
4. Require two consecutive complete sweeps with relative actual objective decrease
   <=1e-5 (denominator max(1,abs(before))) **and** the native/joint certificates.
   Otherwise classify convergence, line-search stall, numerical invalidity and
   budget exhaustion separately. Tiny objective change alone cannot pass.
5. Give each complete same-information control an adequate declared opportunity,
   rather than equal outer counts. Persist independent initializer/continuation
   counts, rejected trials, cap hits, bounds with denominators and last accepted
   checkpoint. Fairness includes failed C spectral work and successful R warm,
   plus all precision fitting/restarts. Stop prospectively at work caps; unresolved
   certificates remain OPTIMIZATION_INCOMPLETE and cannot settle scientific gain.

Current resolving changes are concrete: reconcile the objective denominator;
make C initialization failure explicit in the chosen control contract; complete
the hard native coordinates; supply final joint stationarity and step scaling;
then freeze a finite complete-control fitting rule before any grouped comparison.
This audit does not establish useful H-only prediction, molecular mechanism or20%.
