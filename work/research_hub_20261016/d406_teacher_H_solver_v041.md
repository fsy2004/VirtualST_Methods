# Same-law conditional teacher H optimizer — V041

SOURCE IMPLEMENTED / TARGETED CHECKS PASS / NO REAL EXECUTION. Actual actor
/root/current_qualification, admissiona7d3af6e10fb0809a6a7d809bec84c2a60d5ec7b10412158e371daad51941114,
owner01a19081-3bfd-7892-8b14-23aafb13e512, epoch2/revision74. The preceding51fc
owner-label admission was closed without source edits or tests. Both scientific
goals remain ACTIVE_UNPROVEN. Root integrates the independent native head only
after this actor stops; no actual fitting occurred while sources were edited.

## Scientific object and actual feedback

This changes the finite optimizer for the same existing weighted Poisson
tree-mixture/Gamma-MODE teacher. Observation law, original objective, source and
support weights, state parameterization, complete assays, count masks/zeros,
all genes, fixed scale grid, prior anchor and feasible constraints are unchanged.
Actual parent scalar evidence showed20 GEM events/80 H updates/178 original-J
evaluations, fresh H gap55.101274 dominated by unary55.030064, and emission
movement about1.31e-7. The teacher was OPTIMIZATION_INCOMPLETE;935.421s is a root
walltime observation. The separately completed42.062s head report had all13538
outputs/12,820,486 entries but212 blocks at256 sweeps. These motivate different
optimizer/head work; neither is a native benefit or method-loss conclusion.
This task read source and scalar records, never actual teacher.pt or arrays.

The implementation consumes the original conditional-H contract and root notes:
weighted exact q supplies a tangent EM bound, and same-q emission/H decreases
permit one final original-objective guard for the whole outer transaction.
Original J need not decrease between provisional inner iterates. The source H
surrogate is nonnegative cross-entropy plus nonnegative penalty; its existing
normalization max(1,abs(S)) is retained. Gap55 is never relabeled adequate.

## Implementation and APIs

CountFieldSpec adds teacher_h_solver='legacy' by default. The exact old numeric
legacy path is retained. Selecting 'compact_pqn' routes BOTH public and controlled
fit_teacher through the same new `fit_teacher_atomic` implementation.
The native `refit_native` function is unchanged, verified against immutable0d
source by AST; helpere070 and context40 sources are frozen and unchanged.

The new module provides:

- `compress_posterior(posts,trees)`: marginalizes D once into joint tree mass,
  node and pair moments, validating finite masses and node/edge consistency.
- `compressed_surrogate(...)`: exact old fixed-q loss and gradient with original
  penalty, replacing repeated D summation with sufficient moments.
- `compact_bfgs(pairs,...)`: gamma*I plus at most8 positive-curvature rank-two
  BFGS terms as vector actions. Storage is O(8D); no18520-square Hessian is built.
- `solve_H(...)`: constrained quadratic optimization by at most30 cheap projected
  steps, requiring decreasing quadratic model and a genuine descent direction.
  The actual surrogate then enforces monotone Armijo. PQN becomes available
  after two accepted SPG steps. Failed PQN clears history and tries SPG and a
  documented conservative SPG direction. Full parameters use original exact
  box/centered-symmetric radial-ball projection. Candidate interpolation is
  projected again to remove floating box overshoot before strict bundle checks.
- `objective_and_posts(...)`: one original-J evaluation returns its exact q;
  the accepted q is reused for fresh diagnostics and the next outer iteration.
- `fit_teacher_atomic(...)`: same-q emission proposal plus all provisional H
  steps, followed by one original J guard. BOTH theta and cT are published only
  after finite nonincreasing J and fresh exact diagnostics. No inner state is
  presented as an original-objective accepted checkpoint. Rejected outer guard
  rolls both blocks back and retries once with half emission displacement and
  conservative SPG at the SAME frozen q. A second rejection returns
  NUMERICAL_TRANSACTION_FAILURE with the last accepted state.

Deadlines, memory/cancel and accepted-checkpoint I/O retain the existing
FitControl semantics. Cancellation before atomic publish leaves both previous
blocks intact. A finite total counted-call ceiling returns CALL_BUDGET_EXHAUSTED
without publishing the interrupted provisional outer. WorkLimit prior to the
initial accepted state remains an exception, never a fabricated fitting result.

Fresh diagnostics use the unchanged true unscaled FW/support gap, with
normalized gap<=1e-3 AND emission relative gain<=1e-4. Extra entropy/strong-
convexity bounds are not used. Cap exhaustion or objective movement is not a
stationarity certificate. A genuinely adequate fresh initial state is explicitly
SUPPORTED_STATIONARY_INITIALIZATION; zero movement is not invented as improvement.

## Work caps, identities and driver

The DRAFT card selects outer40/inner64/Armijo20/memory8/quadratic30 and total
counted calls500000, with source maximum2000000. Total deadline/memory policy
still dominates. The total counter includes named original calls, posterior
field inference, tree sum-products, surrogate value/gradient, emission-statistic
fields/proposals, projections and quadratic matvecs. It is an algorithm-call
counter, not FLOPs or a claim every kernel is measured. The report separately
retains actual inner routes/trials, outer attempts, rejected guards and fresh
diagnostics. Normal outer work uses one candidate original J, initialization
uses one J, and fallback failures are charged explicitly. Final canonical
bundle target formation remains separately charged by the Count producer.

Optimizer module SHA enters teacher_relevant_spec, fitting identity, teacher
report and accepted-state provenance. Later optimizer edits invalidate teacher
bundles. The current driver pins the new Count/optimizer plus unchanged context/
helper, supports new finite caps without importing Torch in its supervisor,
and the DRAFT protocol has the same exact five-source map. Runtime OS2GiB
reserve, fit startup5GiB/private8GiB and existing phase/time budgets remain.
No actual old fit card/output was changed and DRAFT execution remains denied.

The existing prepared-H artifact currently pins its whole old runner/Count map.
This patch does not bypass that provenance check or relabel the old artifact.
If root reuses unchanged H features, a separate explicit derivative mapping
must verify the actual original front/source subclosure, raw recipe and
normalization signatures, native keys/coordinates and exact descriptor hash,
while retaining the original artifact/producer. No such migration was performed.

## Optional old-teacher initialization is deferred

`prepare_teacher_bundle(initializer_bundle=...)` explicitly rejects non-None
initializers. No old producer is rewritten and no stale bundle is re-signed.
Root can salvage the935s teacher only with a separately implemented new-run
initializer: verify artifact SHA and immutable old0d producer/canonical digest;
recompute exact old fitting identity from original old teacher spec/producer,
ordered panel/full H/source/assay/masks/observed values; compare mathematical law,
fixed D, topology, penalties, source weights and Gamma anchor; check theta/cT
shapes, finite bounds and feasibility; preserve old producer/report/full historical
work and parent run; reset q, curvature history, counters and deadline; then
recompute the new-source objective/diagnostics before any new acceptance. Charge
historical and incremental work distinctly. That is a new optimization run,
not trainer resume, free teacher cost, or a forged current-source bundle.
This source task intentionally never opened the actual old .pt.

## Targeted constructed verification

`python work/research_hub_20261016/d406_teacher_H_solver_v041_check.py`
passed23 checks in2.828s, CPU1. Tiny invented two/three-node
fields had distinct patient sources and exact assay IDs, two genes, observed
zero counts and K2. Independent enumeration of complete latent states verifies
weighted EM equality DeltaS=DeltaJ+sum_f a_f KL(q_old||q_new), including D and
unequal support weights. Tests verify compressed loss/gradient equivalence,
actual compact PQN route and feasible descent, matrix-ball projection, normal
original-call count, original-guard double rollback/fallback, cancel-before-
commit, total-call rollback, and fresh gap against independent current
teacher_diagnostics. Public/control new paths are bitwise equal on the fixture.

Immutable0d source was loaded from Git into an owned tiny fixture, without any
old model or data, to verify the default legacy numeric path and unchanged
native-head function. Tests also verify old initializer explicit rejection,
stale old producer rejection, new optimizer SHA, same signed canonical teacher
across actual Count and unrestricted G, scalar saved-state/new-H-only prediction
roundtrip, driver current pins/DRAFT noexecution/Torch-free source guard,
and unchanged tested sources. No old105/full scientific suite was run.

The ordinary two-outer check observed3 original-J calls,6 posterior field
inferences and monotone accepted original values. This is local constructed
behavior, not a forecast of full2314/13538 resource/adequacy or native benefit.
No actual H/original14/prefix/RNA/model read, real resource job, real fit,
query score, ranking or20percent claim occurred. Owned work temporary fixtures
were cleaned. The seven admitted durable paths are the sole write scope.

## Exact tested sources and stop

- Count: `1ba2ec57b08a37199d119dea43be4e55e0da11f703c6997d3b61968933167205`
- H optimizer: `0ea6ff9b2dbc95756e674bf786b548a1c7b6af911dbdf92fd8066837c4622805`
- Driver: `a55f8a2ca5e49a8f57c76f963da06f01a6fdbc4705d13bed564c7a70227f0307`
- Frozen helper: `e0704a7d3d87deb76e0485e70775afdf08a6c70013a880bd9ec9d73a232c0c6c`
- Frozen context: `40eac3b8a8c307d6191f2693e915d9bef55db865ea750e91a4a8d0be9c45b1a4`
- Checker: `05e054d0c596bf44911941cc0fa4afa66b3209d0753771c71d2cfccdb2e35a76`

Prior exact source is preserved in Git1ad65b5d51652b9d38cbeb6e5b4e93ed2165a41d.
No Git/graph/canonical record was edited. Actor STOPPED after source checks.
Root owns independent review, native-head integration and the final joint
check/freeze. Neither a teacher refit nor any qualification starts automatically.
