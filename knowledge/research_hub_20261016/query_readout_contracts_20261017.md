# Query readout units and the first prospective data contract

2026-10-17 / D183. Hub synthesis of frozen comparator v002, direct-query source
and independent static mathematical review. These are implementation obligations
and an exploratory DRAFT direction, not a new mainline or a real-run release.
Primary reading stays in the frozen domain ledgers; this note is not an author-
result reproduction. Only constructed tests have been completed.

## Distinguish the sampled object before contracting a query

For a fixed quadratic query Q and its base-overlap diagonal D, let T(Y)=Q(Y)-D(Y).
Under the stated second-order capture premise E[T(Y)|Lambda,H]=Q(Lambda).

| Model output law | Appropriate model query expectation | Boundary |
|---|---|---|
| Latent captured-intensity draw Lambda | Mean of Q(Lambda_draw) | Do not subtract shot noise from an intensity |
| Integer observed-count draw Y | Mean of T(Y_draw) | Uses the same observation query as evaluation; latent interpretation still needs the measurement premise |
| Inverse-log continuous count surrogate | Explicit continuous-surrogate query readout | Not a native integer observation; projection/discretization/negative handling are adaptation choices |
| Deterministic predicted means | Q(mu) | A plugin mean-product statistic; not E[Q] unless the relevant conditional covariance vanishes |

For disjoint programs on different native supports D=0. A continuous nonnegative
surrogate can therefore supply a declared real-valued query point prediction
without rounding. This does not grant it an integer-count or latent-Poisson law.
Keep that readout separate from strict integer training/evaluation observations.
For a same-coordinate Poisson(1) example, E[Y^2]=2 but E[Y(Y-1)]=1; constant latent
intensity1 has Q=1 and would be incorrectly changed to0 by a shot-noise correction.

Each model draw must represent the same joint field. Transform EACH draw before
the nonlinear query. Q of an S-draw average generally retains only1/S of the
cross covariance term. expm1(mean(log1p draw)) is not mean(expm1(draw)). Query MC
standard error is fitted-model numerical uncertainty, not independent-patient
uncertainty. No such sampler is executed by this intake.

STFlow's inspected pinned release has whole-field current-state coupling and a
single stochastic test draw, not an analytic query expectation. It needs a
transparent dynamic-G/RNA-free/fit-side-selection/schedule/graph-cost adaptation.
PSSD's default conditional sample path factorizes across spots; normalized1000Y/T
does not identify raw count moments without the unavailable total's joint law.
Alpha Spatial already evaluates predicted-map adjacent program statistics; that
is a strong prior-art plugin comparator, distinct from a conditional moment law.
Do not reuse unlicensed code or acquire actual foundation weights by implication.

## Common means and valid populations are caller obligations

The generic finite_law_query and second_moment_query functions do not prove that
a caller's law has the frozen common mean. Before a same-mean comparison, align
base IDs exactly and check FiniteAtomReadout.base_means against the actual common
mean values. A checkpoint name binds metadata but cannot certify equality. Do
not rescale Monte Carlo draws to force an empirical mean match.

The ridge correctly fits T-Q_mu and rejects unavailable rows, including rows
given zero weight. It must receive a predeclared legitimate population; an
independent coverage ledger retains unavailable cases/ROIs. This is preferable
to changing its contract or silently dropping rows inside fitting/scoring.

## Concrete exploratory contract being prepared

Keep the six external clinical genes and their fixed program weights. A1 lacks
CD3E, so the literal target is unavailable there. Keep A1 in the eight-case
coverage manifest; do not zero-fill, remove CD3E, substitute a gene or claim an
eight-case complete comparison. A DRAFT observed-target population can use
B1/C1/D1 fitting and E1/F1/G2/H1 adaptive evaluation. These are source groups,
not verified independent patients or confirmation.

The current DRAFT is fixed native-lattice4x4 ROI tiles and within-tile cardinal
edges, with geometry-only origin/boundary/edge denominator set before RNA values.
The original sum programs have unit gene weights. Missing any active base makes
the fixed query unavailable; do not shrink denominators. Source catalogue
eligibility/QC ancestry must be audited: a geometric kernel conditional on a
provided catalogue does not prove that catalogue was selected from H alone.
Unknown scanner scale remains unknown; no55um/contact claim follows.

Prepare a common fitting-only image transformation, stronger positive program
mean learner, Q_mu, a training-query constant, calibration ridge and direct
image/pair-outer residual ridge. Pair PCA reduces interaction cost; it must not
silently define an unfairly weak common mean predictor. Declare actual feature
dimension, objective, regularization, optimizer, caps, fixed positive-output rule
if any, source weights, nuisance fitting and all costs before numeric intake.
The primary contrast is direct versus calibration, not only versus mean product.
Report source-equal query risk and a predeclared source-centered ROI-loss
decomposition to expose gains confined to slide mean/capture calibration.

All predictions and model artifacts must persist before E-H numerical truth.
Keep unavailable coverage distinct from the estimable population; no data-driven
gene/band/source changes rescue this slice. A small direct-query result would
measure feasibility under this finite model, not operator superiority or clinical
utility. A real-run configuration, source closure and finite resource budget
remain to be prepared and checked. No new scientific run is released here.


## Frozen typed-unit clarification and target-cone choice

The v003 typed_readout_contract.md is accepted at7smalltextpins+manifest, using
existing originals/code only. It separates actual measured truth, generated
integer counts, latent intensities, transformed observations, continuous
surrogates and deterministic point maps. Semantic kind matters even when a
latent atom happens to be an integer. Under the same correct observation model,
MCQ(Lambda) is the Rao--Blackwell readout of MCT(Y); this is a fitted-model
identity, not tissue-model correctness. PSSD normalized-law factorization alone
does not determine raw dependence if a shared total process is added.

For the CURRENT strict nonnegative integer observations and nonnegative forms,

 T_ab(Y)=sum_l!=m a_l b_m Y_l Y_m + sum_l a_l b_l Y_l(Y_l-1) >= 0.

Nonnegative kernel contraction preserves that property. Thus a predeclared
max(0,f) forecast projection for EVERY primary arm weakly improves squared
error pointwise when f<0; save raw diagnostics and never clip the true target.
This is an elementary known-target-cone argument, not an observed gain or new
theorem. Signed weights or continuous surrogate polynomials require separate
reasoning. The frozen generic ridge remains unconstrained; any new runner policy
is explicit and matched prospectively. Earlier broad signed-target caveats do
not override this strict native nonnegative query contract.

The next necessary source audit is catalogue selection/QC and integer-lattice
provenance, in a new v004_support_population scope. All v003 files stay frozen.


The separate nonnegative_target_addendum.md/manifest is accepted without changing
the frozen v003 seven pins. Forecast projection is applied after the final MC
or deterministic scalar estimate; per-draw projection would change the model's
queried functional. The algebraic native-target nonnegativity needs integers and
nonnegative weights, not the Poisson premise; that premise is still needed for
the latent-intensity expectation interpretation. Source catalogue/QC provenance
is being checked independently; paper analysis QC alone does not prove the exact
released selection/export stage.
