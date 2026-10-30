# D405 programme estimator: V039 source record

Status: **UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION**. This is
an implementation of the current Transition3-4 object in
`d405_compositional_programs.md`. Source existence and finite software updates
do not select a scientific mainline or establish either full D405 goal. No real
data, label, model fit, encoder extraction, server, install or download was run
by this source owner. Only AST parsing was executed before independent checks.
The JSON companion pins exact source and consumed algebra evidence.

## Implemented changed operation

`d405_programme_model_v039.py` reuses the actual canonical `HField`,
`TrainingField`, `FeatureScaler` and `WholeHEncoder`; the fitter reuses
`PartitionContract`, field identities and training signatures. Every native H
node, its recorded geometry, nearest-neighbor local context and all-key
whole-field attention stay inside that existing encoder. The encoder outputs
a learned simplex f; bounded affine-plus-tanh heads produce BOTH node eta(H)
and chain-edge J(H). This differs from the document's illustrative two-layer
tanh f: it is an explicit restricted simplex representation with the existing
encoder, not an assertion of unrestricted potential maps or a new backbone.
The edge head is absent under `edge_zero=True`. E0 crops are not cells;
programmes are unlabeled statistical rate modifiers with arbitrary identities.

Binary programme rates are exactly exp(b_g+W_g z), with learned bounded W and
b. `chain_log_partition` performs exact two-state log-domain sum-product.
`chain_moments` differentiates the partition for node AND edge moments; its
`create_graph=True` path retains sufficient-statistic derivatives when fitting
q. `tilted_mean` uses the difference of shifted/unshifted log partitions and
exponentiates without rate clipping. Bounds restrict the model before scoring;
they never replace a rate by an ad-hoc clipped value. Source T and local xi
have independent mean-one Gamma priors. Query means integrate these priors
and use H plus saved predictor state only.

The decoder is a model of multiplicative modulation of aggregate captured
rates; additive physical molecule superposition is not its justification.
No latent biological identity, actual capture, mpp or registration is inferred
from these interfaces.

## Full objective and finite learner

The actual objective is source-equal observed-entry native MSE plus alpha
times negative WHOLE source ELBO scaled by 1/(S*N_s_observed), plus the declared
sum-of-squares ridge on predictor parameters and learned r. The source ELBO
includes all support tree KLs, observed profiled local-Gamma contributions,
and ONE global Gamma KL per source even when several H fields share a source.
All-missing supports remain in H/context and have a tree factor; absent gene
entries never enter target arithmetic. Observed zeros remain observations.
Missingness uses the inherited working-MAR contract; it is an assumption.

The profiled local term includes every explicit dispersion derivative:

    y*(digamma(a_s)-log(d_s)+b+W*rho) - lgamma(y+1)
      + r*log(r)-lgamma(r)+lgamma(r+y)
      - (r+y)*log(r+(a_s/d_s)*B)

This is an optimized augmented-factor ELBO, not a plug-in NB likelihood and
not the exact marginal likelihood. q-tree node and edge potentials are free
within declared boxes. Dispersion r is learned within fixed positive bounds;
the source prior shape k is fixed in configuration.

The initializer uses seeded standard finite encoder weights, small nonzero
seeded head/W weights, zero head biases, pooled fitting observed gene means for
b (projected to its declared box), a declared positive constant r, q-tree equal
to initialized prior, and qT equal to its prior. No witness spin, programme,
rate, gene-effect or other oracle latent seed is accepted by the API.

Each declared outer iteration performs, in this order:

1. For each source, compute the incumbent optimal local xi means blockwise;
   update qT exactly holding those means fixed; evaluate the fully reprofiled
   objective. Retain the incumbent if finite full-objective acceptance fails.
2. Perform a fixed number of sweeps of projected backtracking updates, one
   complete q-tree per field at a time. Every trial reprofiles xi and checks
   the actual full objective with the model and other q-trees held fixed.
3. Perform a fixed number of projected backtracking model/r updates holding q
   fixed, recomputing the full profiled objective at every trial. Nonfinite
   gradients or exhausted line searches retain the incumbent and are recorded.

Every accepted change has a nonincreasing computed full objective. This is a
finite local optimizer without stationarity/global-optimum guarantees. No
gradient or rate clipping is used. Finite rejected trials, projected stalling
and nonfinite gradients remain distinct events. A nonfinite initializer raises
instead of fabricating a fitted state. No hidden optimizer continuation is
claimed. `ProgrammeFitSpec(alpha=0)` implements same-map MSE removal; q updates
are skipped. `ProgrammeConfig(edge_zero=True)` removes prior dependence edges;
posterior q retains chain edges because counts may induce dependence even with
an independent prior. These are actual controls, not performance results.

## Prediction artifact and cost

`fit_programme` returns strict `prediction_state` plus a separate fitting
report. The prediction artifact contains learned H encoder, bounded potential
heads, b/W, frozen preprocessing, panel/config and explicit fitting/selection
ancestry. It excludes training counts/masks, q-trees, source Gamma posteriors,
dispersion r and optimizer state. Dispersion affects fitting but is absent at
query because E[xi]=1. `predictor_from_state` validates exact tensor key closure,
dtype, shape, finiteness and declared bounds. `predict_from_state` requires a
new HField and may select target IDs while retaining the whole supplied H
context. The API has no target RNA, library size, fitted-source multiplier,
private source decoder or query source argument.

The artifact records the source filenames; the companion JSON pins exact
source/dependency hashes externally. The artifact is prediction persistence,
not training resume. No filesystem save format or atomic publication wrapper
is added here; the caller must preserve its tensor/plain-data artifact and
report together using an admitted wrapper. An actual future reload/new-H check
is necessary evidence for that boundary; source inspection alone does not
claim it has passed.

Chain/tilt arithmetic costs O(nPG) per objective pass in addition to the full H
encoder; finite trials multiply passes. q storage is O(nP+S), with no nG local
posterior storage. Gene blocks and non-reentrant activation checkpointing
recompute tilt messages during backward instead of accumulating all nPG
message activations. Counts, predictions, objective graphs, complete H
attention, higher-order q gradients and rejected trials still cost memory/work;
this implementation is not resource-qualified. No wall-time/RAM claim follows.

## Consumed evidence and consequential open learning joints

The root-authored immutable oracle and JSON were read, not rerun by this
owner. They enumerate invented binary states to check partition/moments,
native/second moments, spin recoding, local-Gamma profile equality/derivatives,
full dispersion derivatives and sequential Gamma/reprofile nondecrease. Their
reported tolerances are prerequisite algebra evidence only, and do not test
this new complete implementation. Independent root/checker validation must
pin the resulting Python bytes separately. No biological efficacy is inferred.

The following issues remain actual learning questions:

- Mean-field separation of qT, qZ and local xi can bias H-dependent edge
  learning even when each tree and local profile is computed exactly. A finite
  accepted ELBO step does not establish recovery of true coactivity.
- Source/H transport, independent mean-one T/xi, fixed source k and common
  gene r are unproven. Conditional source/H confounding can preserve fitting
  count laws while changing new-source population means.
- Latent programme permutations/redundancy, arbitrary chain ordering and limited
  overlapping observations may make eta/J/W nonidentifiable or unstable.
- Small r can absorb joint-count teaching information as noise. Finite source
  replication and strong same-information controls remain necessary.
- Native MSE can be learned directly by a flexible H predictor; the exact
  programme law has no universal dominance over generic interactions or a
  strong joint teacher. Required matched controls and grouped gain remain open.
- The independent Astra proposed bounded small-P discrete-source exact-EM
  alternative remains a separate construction. It was not stacked into this
  Gamma/tree learner. Changing the source prior also changes the model, so a
  future exact/variational comparison must match the actual same law.

No >=20% gain, scientific maturity, mainline selection, resource admission,
new-source generalization or patient-level inference is claimed.
