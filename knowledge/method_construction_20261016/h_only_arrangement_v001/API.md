# Source-only H-only arrangement alternative

2026-10-17. METHOD V010 implementation for sole hub V005. This is a reviewable
alternative, not an adopted scientific estimand, mainline, actual-data release,
count-restoration model or demonstrated performance improvement. The frozen
adaptive execution namespace was not edited or rerun.

## Inputs and target

`contract.HOnlySection` contains native IDs/coordinates, an explicitly H-only
undirected graph, all image-feature coordinates, gene catalogue, producer/input
identities, source/section/assay and optional patient identity (`None` stays
unknown). `Quartet(i,j,g,h)` requires distinct locations and distinct genes.

`TrainingSection(image,counts,observed,quartets,input_ancestry,role='fitting',
count_units='raw_native_integer_counts',count_transform='none')` binds raw integer
counts and explicit masks. A quartet is eligible only when all four entries are
observed. Observed zeros stay in the objective; unknown entries remain masked
and may retain NaN. Normalized/log-transformed declarations and nonintegers are
rejected. Original sections with no eligible quartets keep their population mass.

For A=Y_ig Y_jh and B=Y_ih Y_jg, the output T is the log ratio of conditional
cross moments and p=sigmoid(T). It is not a ratio of separate means, a mean of
per-draw ratios, an odds from pooled gene totals or an absolute-count prediction.
Under the stated separable observation factors/zero technical cross-covariances,
those factors cancel from the population moment ratio. This does not prove
finite fitted-parameter invariance or real capture correction.

## Complete implementation

- `kernel.prepare_overlap_kernel(image)` stores only closed-neighborhood tuples
  and computes K_ij=|N_i intersect N_j|/sqrt(|N_i||N_j|). No dense n-by-n matrix is
  required. K=S S^T is PSD with unit diagonal; isolated supports retain self context.
- `scaler.fit_scaler(records,allowed_fit_sources=...,held_sources=...)` uses equal
  sources, equal sections within source and uniform supports within section.
  It preserves every H coordinate, then appends complete-section and closed-
  neighbor means. Producer, gene order, assay and graph rule are fixed at query.
- `model.ArrangementNet(D,G,width=64,rank=4,seed=20261017)` shares two SiLU layers
  and predicts a and nonzero-initialized u. Analytic scores are
  `a_ig+a_jh-a_ih-a_jg + K_ij*(u_ig dot u_jh-u_ih dot u_jg)`.
  `quartet_output_gradients` supplies independently checked scatter derivatives.
- `learning.fit_arrangement(...,mode='field'|'mean_only'|'direct_pair')` fits
  `A*softplus(-T)+B*softplus(T)` with source/section/eligible-quartet weights.
  It never normalizes by A+B or discards double-zero products. `mean_only` has
  rank zero. `direct_pair` uses the same H encoder plus a free pair head,
  antisymmetrized over both location and gene reversals. Parameter counts are
  disclosed instead of claiming identical capacity.
- Source-only defaults are 100 AdamW updates, 60 seconds, width64/rank4, lr.001,
  explicit L2.001 and zero AdamW weight decay. All work is charged; clock checks
  occur between complete finite operations, so no actual-data cap promise is
  made. Tests use shorter declared constructed schedules. No grid or rescue
  option, actual configuration or scientific invocation was created.

## Strong PPML control

`ppml.profile_table(f,counts,observed,ProfileOptions(...))` computes the exact
extended support face using the residual bipartite SCC rule. Cross-SCC observed
zeros are forced-zero predictions; they remain in the original mask/denominator.
It fits active nuisance effects by bounded log-IPF, with per-component gauge and
explicit margin residuals. No epsilon, pseudocount, nuisance ridge or zero removal
is used. Defaults: 1000 sweeps, 5 seconds/profile, relative margin tolerance1e-10.

`fit_ppml_mean(...)->PPMLFitResult` uses the same scaler/two-SiLU rank0 network,
source/section/original-observed-cell weights and explicit L2. Unpenalized row and
section-gene nuisance effects are freshly profiled for each current neural field
and again after its last update. Tree-only faces retain data-only raw-loss
constants but have no shape gradient. `UNRESOLVED`, `NONFINITE` and
`ALL_NO_SHAPE_INFORMATION` return no deployment. Only `RESOLVED` provides one;
this means resolved nuisance profiles after the declared schedule, not neural
optimality. Nuisance values are not exported as deployment inputs.

Correct conditional means suffice for true-nuisance PPML's population score
under NB dispersion. Finite two-way profiling is generally biased; the small-
section counterexample is preserved and tested. This comparator is necessary
and remains eligible to outperform the moment field.

## H-only deployment and persistence

The returned `DeploymentModel` exposes `prepare(image)->PreparedArrangement` and
`query(prepared,quartets)->ArrangementPrediction(T,p,...)`. Neither accepts counts,
masks, labels, target totals or target nuisance. Complete H context is prepared
once; query batching preserves it. Arrays use immutable byte owners and exact
binding checks. a/u are ratio-model representatives, not calibrated captured means.

`save(new_directory)` and `DeploymentModel.load(directory)` use JSON plus float64
NPZ with `allow_pickle=False`, source/array/metadata hashes and preserved fitting
ancestry/options/cost. Architecture and NPY headers are checked before network
or array allocation; numeric payloads are bounded to64MiB. This is a payload
bound, not a total Python/Torch RSS claim. PPML failure statuses cannot deploy.

## Verification and remaining controls

The settled new namespace passed43 tests in5.545 seconds (12.5481797 seconds
including interpreter/import overhead), one CPU thread. It covers raw units,
all-four masks/zeros, sparse PSD kernel, orientation/permutation, Gaussian moment
algebra, a nonfactorizing population cycle, stationary-loading cancellation,
gradients, finite fitting weights, strict H-only querying, exact persistence,
bounded malformed-artifact rejection and PPML extended-face/envelope/failure rules.
These are constructed computational checks; no real arrays or scientific fits.

Implemented controls: rank0 moment field, free antisymmetric direct pair network,
and raw-count row-plus-section-gene PPML mean model. Not implemented in this slice:
a new raw count-law molecular-tree fit/readout, shared-amplitude raw cross-moment
PPML, and exact N1 conditional-Poisson/constant diagnostic wrappers. The hub's
free-mean projection diagnostic remains separate and is not imported or stacked
into this learner. Source/section replication, gene-pair clinical utility,
technical covariance/capture assumptions and independent-field evidence remain
unresolved. Overlapping quartets are not independent patients or latent fields.
