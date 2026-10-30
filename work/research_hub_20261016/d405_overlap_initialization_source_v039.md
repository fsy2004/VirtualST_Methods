# D405 V039 spectral initializer for NEW spin LOW/HIGH law

Status UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION. This record
supersedes its binary-chain initializer description. Immutable old sources,
overlap25/initializer33 checks and FIRSTFAIL receipts are at Git
903aaef4e3709faf0b7a736f330fd7159f5fd489. The first initializer A48B... actually
passed21 constructed checks before an admitted H-warm receipt TypeError;
all three loop indices were repaired to phase_iteration while step remains
learning rate. That history is preserved, not reused as current-law evidence.
Owner performed AST parsing only on this revision; no import, fit, data/labels,
server, install, download or Git operation.

## Unchanged non-oracle moment/recovery boundary

factorial_moments validates the actual fitting PartitionContract, panel,
source exclusion and signatures. Only fully observed fixed A blocks with N>=3
enter moments. ALL orders use the SAME eligible rows/weights: row means within
source followed by equal ACTIVE-source averaging. Zero-eligible sources are
reported and do not become fabricated zero observations. Complete A rows with
N<3/N0 remain available to later conditional fitting. Native risk always keeps
all observed original panel entries and source denominators.

The actual corrected moments remain

    M1=y/N,
    M2=(outer(y,y)-diag(y))/(N*(N-1)),
    M3_eta=[outer(y,y)*(eta'y-eta_row-eta_col)
             -diag(y*(eta'y)-2*eta*y)]/[N*(N-1)*(N-2)].

Only a finite saved contraction bank and dense A by A second moments are
stored, not an A cubed tensor. The contraction seed/list, active weights,
source row counts and exact fitting signatures are retained. Conditional
selection must preserve common emissions; source averaging cannot repair an
incorrect latent-dependent mask/total selection law.

Spectral admission checks eligible source/row counts, K<=A, M2 rank and
negative eigenmass, finite contraction gaps, column sums, interior composition
and weight floors, actual tiny-simplex projection displacement, and reconstruction
of M1/M2/EVERY saved M3 contraction. No ridge manufactures rank. Candidate
contractions use a fixed reconstruction/gap/index score. Failure returns the
ACTUAL original seeded model unchanged, with its reason. Invalid data/contract
is an error, not falsely called a scientific fallback.

## Binary cube geometry converted BEFORE NEW spin admission

P<=3/K<=8 remains the finite initializer cap (model enumeration P<=6 is a
separate cap). Enumerate base/singleton choices, generate binary subset sums,
solve exact one-to-one assignment by bitmask DP, and refit binary logratios.
Full candidates are P1=2, P2=24, P3=1680; default cap2000 covers P3. Cap
exhaustion produces actual seeded fallback even if partial search found a fit.
No scipy/install or heuristic duplicate nearest assignment is used.

The refit is then converted BEFORE coefficient admission/projection:

    v_spin = v_binary + .5*sum_p U_binary[:,p],
    U_spin = .5*U_binary.

Rank and new symmetric spin degree-family bounds are checked on these SPIN
coefficients, not old binary boxes. The cube residual uses [1,2z-1] times
projected spin coefficients. Both coefficient displacement and log-ratio
FUNCTIONAL displacement are recorded for admitted starts, and maximum attempted
displacements/bound-rejection counts remain visible on failed/capped searches.
Projection beyond the declared tiny threshold rejects rather than claiming
unchanged recovered emissions. v/U returned by reconstruct_cube now have SPIN
semantics; callers must not convert them a second time.

Materially tied assignments are tested modulo signed axis permutations using
a declared coefficient tolerance. Gauge copies are recorded and do not consume
repeated fitting starts; approximately different fits beyond that tolerance
remain separate representatives up to the finite tie cap. The new all-pair
prior and degree-invariant bounds/penalties close this gauge family, removing
the old named-chain ambiguity. This is a model/objective invariance statement,
not automatic invariance of every finite optimizer trajectory.

## Complete finite warm learning and fair comparison

make_warm_start initializes directly in the NEW spin law. After spectral/cube
admission it inserts admitted SPIN v/U, starts NEW spin singleton/all-pair heads
uniform, and performs declared finite H conditional fitting with v/U FIXED.
No old nonlinear binary H model is converted or silently reused. Then actual
native b/W GN/QP and total-map warm steps run, followed by fit_from_warm using the
current full exact conditional-GEM/native objective and degree penalties.
B response W/b are directly initialized/fitted SPIN coefficients; auxiliary
geometry alone does not recover unknown B emissions. Each phase uses finite
projected backtracking with incumbent fallback and records actual attempts,
accepted/stalled outcomes, iteration index and learning rate.
The B warm stage actually calls current native_gn_blocks, not legacy small-step
b/W gradient descent. It uses exact source-weighted native Jacobians, scalar
trace damping, finite simultaneous box-QP iterations, projected-KKT diagnostics
and original native objective Armijo acceptance. U/H remain fixed for this
phase. fit_from_warm also runs native_steps B GN visits at every outer iteration;
its joint EM/GD steps update only H/prior/A/total, under the same full objective.
Both pooled and HIGH arms receive this identical solver family and all actual
warm/fit matrix, cache, QP, retry and full-F work is charged.

parameter_penalty is the SAME degree-family metric as full GEM: actual prior
head parameter norm, emission/native Walsh coefficient norm, and common
encoder/total ridge. HIGH is disjoint and not penalized twice. No function-norm
or observed-H-risk equivalence is asserted for prior head parameter penalties.

paired_flat_warm copies every shared H/scaler/configuration/Walsh/LOW/total
tensor and keeps all disjoint HIGH tensors zero. Exact fingerprint includes
config, panel/block, scalers and all deterministic basis/degree tensors.
Training signatures/partition must match before full GEM; a consumed/mutated
warm model cannot silently pass its original fingerprint. All moment, cube,
warm and GEM work is charged to both comparisons. No extra raw-flat start is
silently granted. Prediction artifacts contain current Walsh schema/basis and
plain initializer ancestry, excluding private moment arrays/counts/posteriors.
Old binary schema is explicitly rejected; recover its loader at Git903aaef.

Any final alpha0 after spectral/auxiliary warm information is labelled
WARMSTART_ONLY_TEACHING rather than overall no-auxiliary/native-only. Actual
conditional warm steps (skipped when initializer alpha0), native warm steps,
RNA-consumption scope and initializer fit specification are saved in ancestry.
The original seeded alpha0 path remains the separate no-spectral-warm comparison.

## Costs, failure and scientific limits

Dense auxiliary cap128, contractions<=64, P<=3 and finite candidate/step caps
bound the source. Storage includes O(S*C*A^2) source moment accumulators,
O(K^2) Walsh basis and full nK posteriors; no empirical RAM/runtime qualification
is claimed. Exact DP costs O(K*2^K) per candidate, with explicit full search
counts. Warm/GEM uses actual K enumeration and all-pair/HIGH costs, plus H
attention/gradients/backtracking. Spectral failure is an initialization result,
not a negative biological finding or scientific gain.

Stable emission rank/gaps, overlap support, informative hypercube geometry,
source-level native Jacobian/row-space directions, correct scalar cancellation
and target transport remain unproven. Auxiliary-null bits and unsupported query
functionals survive this basis repair. E0 crops are not cells. No actual
scientific fit, broad success, mainline selection or >=20% result is claimed.
