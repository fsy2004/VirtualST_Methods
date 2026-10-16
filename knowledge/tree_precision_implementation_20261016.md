# Fixed tree count-covariance precision core

Date: 2026-10-16. Source: `src/virtualst/tree_precision.py`. Independent tests:
`tests/test_virtualst_tree_precision.py`. This record concerns an implemented
linear algebra object and its tiny constructed verification. It contains no
dataset fit, measured scientific improvement or real-scale cost claim.

## Statistical object

An H-only categorical-tree Poisson pilot supplies root/transition probabilities,
leaf-state rates lambda, and prior node probabilities r. Let B be the K by K-1
Helmert basis perpendicular to the all-ones vector. The centered projected
categorical state u_v = B.T (onehot(z_v)-r_v) has an exact second-moment innovation
representation:

    u_root = epsilon_root
    u_child = A_child u_parent + epsilon_child
    A_child = B.T T_child.T B
    Q_root = Cov(u_root)
    Q_child = sum_k r_parent(k) Cov(B.T onehot(z_child) | z_parent=k).

Innovations at different nodes are uncorrelated. A Gaussian tree with these A,Q
therefore reproduces all categorical-tree state covariances. At leaf i,
L_i = lambda_i.T B and pilot count mean mu_i yield the count covariance

    C = R + L Cov(u) L.T,     R = diag(mu).

This is an exact statement about first and second moments; its Gaussian working
representation is used to weight raw-count mean residuals. The original pilot
count probability model remains the categorical-tree Poisson model.

`compile_precision(state, observed, diagonal_floor=1e-8, innovation_ridge=0.)`
detaches and clones the pilot before compilation. Its returned operator contains
no differentiable teacher parameter paths. Missingness restricts the covariance
to observed coordinates before inversion. Inverting a principal covariance
submatrix differs from selecting a principal block of the full precision.

## Explicit working-covariance choices

Independent shot-noise entries use R_jj=max(mu_j,diagonal_floor). Thus floor=1e-8
has no effect when all means exceed it. `innovation_ridge`, when explicitly
positive, adds ridge times identity to the root and every child innovation Q.
The state/transition matrices and raw target count labels are unchanged.

The object exposes:

- `mean`: original pilot mean [N,G].
- `mask`: cloned observed-coordinate mask [N,G].
- `noise_diagonal`: the independent working shot-noise variance max(mu,floor).
- `diagonal`: the full working count covariance's marginal variance, including
  latent-intensity variance, for all support/gene cells before masking.
- `n_observed`/`nobs` and serializable `metadata` including floors, ridge scope,
  dimensions, and numerical-roundoff repairs.

With ridge zero and floor inactive, this full covariance equals the pilot's
exact categorical-tree Poisson count covariance. A positive ridge or active
floor explicitly defines a different working covariance. Structural-zero or
float64-underflowed root/transition probabilities are rejected by this Cholesky
core. The categorical count inference core independently supports structural zeros.

## Static elimination and differentiable application

Only observed loadings contribute local information J_leaf=L_obs.T R_obs^-1
L_obs. Internal J values sum child information messages. With Q=C_chol C_chol.T,

    M = C_chol.T J C_chol
    P = (I+M)^-1
    U = C_chol^-1 A
    S = C_chol P C_chol.T
    G = C_chol P U
    J_message = U.T [M(I+M)^-1] U.

The last bracket is constructed by eigendecomposition with eigenvalues
lambda/(1+lambda), avoiding I-P subtraction. Covariances Q are built as positive
weighted outer products of centered Helmert rows, avoiding diag(p)-p p.T
cancellation. Every Cholesky failure is explicit; the implementation adds no
automatic jitter. Negative eigenvalues of symmetrized M are clipped only within
64*q*float64_eps*max(1,max_abs_eigenvalue) per matrix. Metadata records the repair
count, smallest eigenvalue and maximum tolerance; larger negative values fail.

For a residual r, application computes h_leaf=L_obs.T R_obs^-1 r_obs, passes
G_child.T h_child upward, then uses z_root=S_root h_root and
z_child=S_child h_child+G_child z_parent downward. Finally,

    P_obs r_obs = R_obs^-1 (r_obs - L_obs z_leaf).

`apply(residual)` returns this fixed linear action in [N,G] with zeros elsewhere.
Unobserved values are selected out before arithmetic, so missing NaNs never
participate. `quadratic(residual)` returns 0.5*r_obs.T P_obs r_obs/n_observed;
an empty mask returns exact zero with zero residual gradients. For K=1 the
latent dimension is zero and the action is independent shot-noise precision.

Application uses the existing detached compiled depth topology for its upward
and downward passes, with O(D) Python depth iterations and O(V q^2+M q) tensor
arithmetic for M observed cells and q=K-1. Compilation and stored state use
hidden-state-sized matrices and support/gene loadings. There is no (N G) by
(N G) matrix, no dense observed precision and no adaptive CG. Very ill-conditioned
float64 inputs may fail explicit positive-definiteness/finite-range checks;
Woodbury residual subtraction can also lose accuracy at extreme signal/noise
ratios. Tiny tests do not establish numerical reliability at arbitrary extremes.

## Verification evidence

Five unittest groups passed locally (0.537 s):

1. Independent enumeration of categorical assignments gives count covariance
   as diagonal mean plus latent-rate covariance. Direct dense solve agrees with
   apply for K=2/3 tiny singleton, branched and mixed-degree trees, and the full
   diagonal agrees with the enumerated covariance diagonal.
2. Missing NaNs are ignored, observed zero residuals remain coupled coordinates,
   and empty observation masks return zero action/value/gradient.
3. The operator is linear and symmetric with positive quadratic forms on tested
   nonzero vectors. Quadratic gradients equal P*r/nobs. Teacher parameter
   gradients are absent, and mutating original teacher/mask data leaves the
   compiled operator unchanged.
4. K=1, explicit floor/ridge, normalization and invalid dtype/shape/topology,
   structural-zero probabilities and residual validation are covered.
5. An irregular tree with repeated rate columns reproduces the dense covariance
   solve while retaining independent Poisson shot noise per gene coordinate.
   A partial observation mask checks covariance marginalization explicitly.

Command:

    $env:PYTHONPATH='src'; python -m unittest discover -s tests -p test_virtualst_tree_precision.py -v

The initial test run failed because the new module did not yet exist. No test
reference calls the precision implementation to construct its target covariance.
Integration into a cross-fitted raw-count GLS student remains the main agent's
separate task; this core accepts no target count labels during compilation.
