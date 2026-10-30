# D405 covariance-weighted PGF reference

Status CONSTRUCTED_UNSELECTED. This is an implemented strong comparison, not a
new biological interpretation, efficiency theorem, real fit or20% result.
Only the six assigned PGF-GMM files were added; original joint model/fit and
parked source were not edited. No original arrays, held labels, server, install,
large acquisition, Git or scientific comparison was used.

Canonical module: work.research_hub_20261016.d405_pgf_gmm_v039.
Use original make_warm_start ONCE inside an admitted fitting fold, then pass
that unchanged bundle to fit_pgf_full, fit_pgf_diagonal and fit_pgf_identity.
The original legacy fit_identity_pgf_control remains separately named and
unchanged. Its missingness normalization is different from this new identity
control; the two APIs are not falsely equated.

## Source and deployed information

The original RNA-independent fixed probe bank supplies target
t_ip=exp[-sum_{g in probe p} bandwidth_pg*y_ig] in [0,1]. A probe is observed
only if all its required genes are observed; missing targets are never zero
counts. The source-private fitted map is C_s f(H), with C in [0,1]. The native
functional is the separate A f(H), using the original full-H encoder, scaler,
simplex representation, native source-entry MSE, A bounds and native NNLS solver.
All full/diagonal/identity controls restore exactly the SAME f/A/scaler/C warm
parameters, original bank, regularization coefficients and finite fit budgets.

Fitting-source IDs are the actual patient isolation keys bound by the inherited
PartitionContract. Covariance construction validates that exact fitting set;
there is no held-source input. H rows with absent counts remain in the H field.
Sources, masks, target counts, C, Omega and the probe bank are training-only.
Return objects preserve the original strict predictor-only schema. New query
uses only the saved original NativePredictor state and HField; training teacher
state is not a prediction input. This is saved prediction, not trainer resume.

## Fixed source/degree precision construction

For source s and nonempty degree family b with d_b probes, collect common H
rows at which every probe in that block is observed. If n>=minimum_common_rows,
use the same rows for full and diagonal modes and calculate the PSD sample
target covariance Sigma0=Z_centered'Z_centered/(n-1). It is not a covariance of
pairwise-deleted entries. This is variation of fitting TARGETS across eligible
rows, unconditioned on H/current residuals; complete-case availability may select
a different target distribution. It is not a between-patient covariance or a
consistent efficient conditional residual-GMM weight asserted by this source.

Full mode uses

 Sigma=(1-gamma)Sigma0+gamma diag(Sigma0)+epsilon I,
 Omega=d_b Sigma^-1/trace(Sigma^-1).

Diagonal mode replaces Sigma0 by its diagonal before adding the same epsilon.
Identity mode sets Omega=I. Full gamma=1 is bitwise the diagonal construction,
including under insufficient-row fallbacks. Trace normalization fixes average
precision eigenvalue1 within each family rather than silently changing family
scale. A one-probe family is consequently equivalent to identity weighting.

If common rows are insufficient, the saved configuration chooses identity OR
a diagonal estimate using each probe's available target sample variance. A probe
with fewer than minimum_probe_rows uses declared variance1. Actual counts and
defaulted probe coordinates are recorded. No off-diagonal covariance is inferred
from disjoint masks. Constant targets get positive jitter; a numerical covariance
failure retains its reason and falls back explicitly to identity. Cholesky
inverse and trace normalization are checked for finite positive precision.
Omega is detached and remains EXACTLY fixed during all subsequent fitting.

Defaults: full mode, gamma=.25, epsilon=.001, minimum_common_rows=3,
minimum_probe_rows=2, insufficient='diagonal'. Tuning/fold selection is not
implemented or executed here; any later choice uses fitting sources only.

## Complete objective and finite operation

Let N_s count ALL H supports in source s, E_s count observed native gene entries,
F count nonempty fixed degree families, and r_ip=M_ip[(C_s f_i)_p-t_ip].
The code constructs r only on observed coordinates before inserting algebraic
zero residuals elsewhere, avoiding NaN*0. Cross terms require BOTH probe
coordinates observed at the same support. These residual zeros are not RNA
imputation. The complete fitted objective is

 R=(1/S)sum_s sum_observed(i,g) (A_g f_i-y_ig)^2/E_s,
 Q=(1/(S F))sum_s sum_b sum_{i in full H_s} r_ib' Omega_sb r_ib/(N_s d_b),
 J=R+fit_spec.pgf_weight*Q
   +fit_spec.predictor_penalty*sum_predictor ||parameter||^2
   +fit_spec.private_penalty*mean(C^2).

The legacy identity loss divides each probe by its own AVAILABLE-row count
before fixed family averaging. New identity divides by ALL H rows and retains
the fixed family size. With missingness these objectives differ deliberately;
with fully observed probes the normalizations agree. This choice keeps one
coherent quadratic weighting and the same masked loss for all new controls.
It does not provide a missingness-bias correction theorem.

Each finite gradient operation evaluates the ENTIRE J across fitting sources,
clips the common gradient norm by the original cap, projects predictor/C bounds,
and backtracks within the declared original FitSpec. The original bounded
native-head coordinate solver then proposes A under the same J and penalty.
Outer acceptance independently checks the complete actual objective and restores
BOTH predictor and C if a proposal increases it. Incumbent finite failures and
NNLS convergence diagnostics remain explicit. No mini-batch or likelihood-only
acceptance is substituted. The PGF weight0 setting is not claimed identical to
the existing native-only API: C penalty and joint gradient scaling remain unless
the actual original native-only fit is selected separately.

Finite costs include original shared PGF initialization, per-source/degree dense
covariance O(n_common*d_b^2+d_b^3), fixed inverse storage sum_s,b d_b^2, and
quadratic residual work O(sum_s,b N_s*d_b^2) per complete evaluation, plus all
H/native/C forward/backward visits, backtracks and NNLS work. The original finite
probe bank cap bounds this prototype; no broad real-panel memory qualification
or adequate scientific optimization is established.

## Executed source checks and limits

Tiny invented CPU source checks passed27 properties, then29 after adding explicit
production non-diagonal-weight distinctness and unchanged-Omega evidence.
Both attempts/source pins are retained. No failed check was fabricated.
Independent pair-difference scalar covariance/inverse, complete scalar quadratic
and native risk/penalty gradients, masks/absence, fullgamma1=diagonal, fallbacks,
identical initializer state, actual three-mode finite fits, harmful-proposal
restoration and fresh-process strict three-model H-only reload passed.
Latest compute time about4.72s. Test tensor sizes and budgets are in the checker.

Full composite1.044074005455363 -> .9679957885951471; diagonal
1.0442240947452246 -> .9681512174207477; identity
1.0426211556161256 -> .9665035362586304. These are DIFFERENT weighted training
objectives on invented tensors, not a scientific ranking. In this fixture each
native NNLS proposal reported projected-gradient residual0; it is not a global
learning-convergence certificate or a guarantee for real inputs.

Implementation SHA256:
26f54739abd2af7be1758ae1e8b90669d507ba9d9f91dfb3ab593896f2d1be8c.
Checker SHA256:
6df67cedeba22a76c64cd23073d030c027ec0084e7f203bb69f56198e71265cb.
Dependency model/fit remain f947af59... / f98e9483...; full exact pins and
result identities are in the JSON source record. Both scientific goals remain
UNPROVEN. The next consumer may use this reference in construction and a later
separately authorized prospectively frozen comparison; this source pass releases
no pilot and supplies no current reference ranking.
