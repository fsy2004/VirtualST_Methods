# D405 overlap non-oracle spectral/cube initialization bridge

Status **UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION**. This new
module implements the current spectral section of
`d405_programme_learning_v039.md`. Frozen overlap model/fit and all earlier
sources remain untouched. The owner performed AST parsing only, no imports,
fits, real data/label access, installations, downloads, server or Git actions.
Root/independent checker owns mathematical and integrated evidence for the new
pinned bytes. Earlier overlap25 checks are historical prerequisites and do not
validate this initializer.

Root/independent checker actually executed the first initializer revision
`a48b9609ef1b2a5e29e9f481ab549a66a93bb74d62daadfd4678628920210392`:
21 constructed checks passed before the admitted H-warm branch raised TypeError.
Its receipt construction used `dict(step=loop_index, **event)` while an accepted
`_warm_step` event already supplied `step=learning_rate`; H/B/total sites shared
the collision. This FIRSTFAIL is preserved and is not an efficacy result. The
current source repairs all three sites by naming the loop index
`phase_iteration`, retaining `step` for the actual learning rate. The owner
did not run tests or fits after repair; new-byte integrated checks are pending.

## Actual factorial operation and source boundary

The caller supplies canonical fitting TrainingFields, PartitionContract and a
fixed ordered auxiliary block. The inherited partition validates source
isolation, panel/feature recipe, observations and source denominators. Training
signatures are recorded before and checked after moment accumulation and every
whole initialization/fit. No held/source-query input is accepted. N>=3 and the
ENTIRE auxiliary block observed are mandatory for moments only. Conditional H
warm fitting uses every complete auxiliary row, including N<3 and N0. Native
warm/GEM risk retains original full-panel observation denominators and masks.

For every eligible row, the accumulator computes

    M1_i = y/N,
    M2_i = (outer(y,y)-diag(y))/(N*(N-1)),
    M3_eta_i = [outer(y,y)*(eta'y-eta[:,None]-eta[None,:])
                -diag(y*(eta'y)-2*eta*y)]/[N*(N-1)*(N-2)].

Repeated indices therefore receive the factorial corrections. The module
allocates dense M2 and a finite C by A by A contracted-M3 bank, never an A cubed
tensor. Each source's SAME eligible rows and SAME normalized row weights are
used for every order and contraction. Active sources are averaged equally;
zero-N3 sources are reported and excluded from this moment normalization.
Neither missing auxiliary genes nor ineligible sources are fabricated as zero
observations. Saved seeded finite contraction directions are independent of
counts; caller-provided directions are retained exactly. Their values and all
source eligibility/count/weight records are retained in initializer evidence.

This pooled spectral law still assumes shared emissions and eligibility that
introduces no extra programme-dependent selection beyond H/total. Source
weighting cannot repair a wrong selection law. Descriptors remain native
supports; E0 crops are not cells.

## Spectral admission and actual failure behavior

`recover_spectral` symmetrizes M2, records ALL eigenvalues and negative mass,
rejects excessive negative mass or a deficient top-K eigenvalue, and whitens
only admitted positive leading directions. No ridge is added to manufacture
rank. Each saved contraction is symmetrized, diagonalized and tested for an
eigenvalue gap. Unwhitened column sums recover candidate compositions and
weights; tiny sums, negative entries beyond tolerance and tiny weights reject
the contraction. Tiny admitted composition errors may move to the declared
positive floor and renormalize, with actual max displacement recorded.
Weights likewise normalize with recorded displacement. Such projection changes
the empirical identities and is never called exact recovery.

Each candidate must reconstruct M1, M2 and EVERY saved contracted M3 within the
declared relative residual bound, not only the diagonalized contraction.
Admitted contractions rank by (maximum reconstruction residual, negative gap,
saved index), a fixed criterion independent of held outcomes. Repeated gaps,
rank failure, positivity/projection failure and all-rejected contractions have
explicit reasons. Spectral rank requires K<=|A|; this differs from a universal
identification promise and is particularly fragile for weak overlapping effects.

The complete `make_warm_start` wrapper keeps the original seeded overlap model
unchanged when admission fails. It reports `SEEDED_FALLBACK` and the actual
reason, not successful spectral recovery. P>3, insufficient auxiliary rank,
oversize dense blocks and failed cube reconstruction also take this actual
fallback. Malformed contracts/data are errors rather than scientific fallback.

## Finite unknown hypercube reconstruction

For admitted interior composition rows, form nonreference log ratios. P<=3,
K<=8 is the ACTUAL cube/assignment cap. Enumerate every base and ordered P
singleton-neighbor tuple, construct subset sums and solve the K-point one-to-one
assignment by exact bitmask dynamic programming. It uses no scipy dependency,
installation or heuristic nearest-neighbor duplication. Refit v/U against the
assigned binary design; test full column rank, natural-coefficient projection
displacement and maximum log-ratio cube residual. Deterministic sorting retains
materially tied assignments up to a fixed cap and records how many existed.
Retained alternative coefficient tensors remain training-private evidence;
`assignment_index` selects a declared retained start. It does not confer
biological labels or automatically select a mainline.

Full candidate counts are 2 for P1, 24 for P2, and 1680 for P3. Search evaluates
at most the configured cap; reaching the cap before completion yields explicit
`cube_search_cap_exhausted` and actual seeded fallback, even if a partial search
encountered an attractive fit. The default2000 covers the full P3 search.
Assignment costs O(K*2^K) per candidate (dense K by K costs), plus small least
squares/SVD; the full search is not claimed scalable to P6. Natural v/U boxes
and rank tests may reject a geometrically plausible but inadmissible cube.
Axis complements/permutations remain finite assignment ambiguity. For P3 a
selected axis assignment also selects the fixed named chain interpretation;
other retained ties are competing finite starts, not automatically equivalent
H-dependent tree fits. Higher-P tree transformations are not implemented.

## Complete warm fitting and frozen-GEM connection

`make_warm_start` first initializes the admitted seeded overlap model from
fitting H/counts. After spectral/cube admission it inserts recovered bounded
v/U and starts the prior uniform. It then actually performs these separately
budgeted finite operations:

1. H encoder/node/edge conditional-likelihood updates with v/U FIXED. Every
   complete A row participates; exact configuration probabilities enter. Each
   projected backtracking trial lowers the phase objective or restores the
   incumbent. If initializer fit alpha0, this H-teacher phase is skipped.
2. Native b/W updates with fixed H and auxiliary geometry, optimizing the full
   original native MSE plus declared ridge (only B parameters can change).
3. Total-head updates with the same native objective (only d parameters can
   change, so the variable native part is A). No observed total is an input to
   the H-only map at prediction.

Unknown B responses are learned from fitting B counts, never inferred from
auxiliary geometry alone. Each phase records attempted steps, accepted/stalled
outcomes and finite proposals; admission does not imply warm convergence.
Uniform prior/head initialization does not supply true activities. The H phase
can begin through head gradients and subsequently update encoder gradients.
No labels/known state emissions are accepted as initialization arguments.

`fit_from_warm` validates the exact source partition, original training
signatures and a hash of ALL warm model tensors, deterministic configuration,
config/panel/block metadata and H scaler values/identity. It then actually runs
the frozen overlap exact-posterior `_step` with the full native/conditional EM
objective for the declared finite GEM budget. It returns the existing strict
H-only prediction artifact with initializer/phase ancestry and a separate fit
report. Private moments, recovered composition tables, posteriors and original
counts are not inserted into prediction tensors. A consumed/mutated warm
model cannot silently pass the same fingerprint for a second new fit.

## Fair flat reference and teaching-control interpretation

`paired_flat_warm` constructs a flat-capable predictor, copies EVERY shared
H/preprocessing/configuration/emission/native/total tensor, and leaves every
flat residual table/head at zero. It preserves exact fitting signatures,
source eligibility and initializer records. The entire moment/cube/H/B/total
work is charged to both arms. Actual full-objective equality is a required
independent check, not a source-only claim of execution. `make_warm_start` with
free_flat config uses this same structured projected warm state automatically.
An additional raw-flat spectral start is NOT implemented or silently granted.

After spectral or conditional warm information, final GEM alpha0 is explicitly
`WARMSTART_ONLY_TEACHING`, not overall no-auxiliary/native-only learning. Even
when the conditional warm phase is skipped, moment/emission initialization
uses fitting auxiliary RNA. The report records RNA consumption, initialization
fit specification, actual H/B/total step counts and signatures. The original
seeded `fit_overlap(alpha=0)` is the distinct native-loss-only comparison; it
does not receive hidden spectral/conditional warm steps. Same-start comparisons
must charge all initialization costs to both methods.

## Costs and unresolved scientific joints

Default dense auxiliary cap128, finite contractions<=64 and P<=3 bound the
implementation. Moment storage is O(C*A²) plus per-source accumulators, not
O(A³). Row accumulation costs O(n*C*A²); eigendecomposition/whitening costs
O(A³+C*K³+C*A²K). All original H/conditional/native graphs, nK responsibilities
and finite warm/GEM backtracking remain charged. No empirical memory or runtime
qualification follows. Small discarded negative eigenmass, projected simplex
displacements and finite search work are visible rather than repaired silently.

Rank/gap insufficiency, weak states, count noise, few independent sources,
near-cube ambiguity, nonshared composition and source/H transport can invalidate
the useful initializer or its target bridge. Source-level covariance and actual
overlap support remain the evidence units; spectral algebra cannot establish
unknown biological programmes or real prediction gain. Stable observable
hypercube geometry and improved source-group native functional estimation are
still consequential open learning questions. No real scientific fit, ≥20%
gain, mainline selection or broad scientific success is claimed.
