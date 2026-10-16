# Molecular covariance teaching with preserved raw-count targets

2026-10-16. Proposed next estimator, derived while the first finite 0.9 real
comparison is still pending. This note opens no scientific arrays, performs no
fit, and changes no current implementation. It owns only this note and
`literature/teaching_iteration_20261016/theory_sources.jsonl`. Key-innovation
reasoning requested gpt-6-astra/ultra; independent runtime attestation is unavailable.

## Decision and recovery

**Use an out-of-source molecular learner to estimate the covariance of raw count
errors, then train the image mean with the resulting coupled quadratic score.**
The teacher supplies an H-only precision operator; it supplies no replacement
labels. A finite categorical tissue tree admits an exact, small-state Gaussian
representation of its first two moments. This gives an exact precision solve by
tree messages, with no dense spot-by-gene covariance and no iterative root at
deployment. The final output remains the captured-count mean on native supports.

The concrete change is from conditional molecular pseudo-labels to correlated
raw-response estimation. It uses established generalized least squares/GEE and
Gaussian elimination, with a task-specific covariance construction and computation.
No first-ever method, efficiency theorem for neural networks, or measured gain is
claimed. The independent root reached the same moment representation and supplied
the PSD innovation construction below; agreement is not scientific validation.

Live PLAN5.68/STATE/D170 and `molecular_field.py` establish the present 0.9 route:
three-state image-conditioned region tree; rates
`log lambda_igk = b_g + f(H_i)_g + d_kg`; joint-likelihood teachers trained on other
source groups; target-block-excluded conditional means; alpha-blended targets;
student mean score plus a positive raw joint term. All model parameters, including
the shared image encoder, currently receive the composite objective. The prior
0.6 result has at most 0.390% primary gain, worsened squared-error summaries, and no
unique implicit-response increment. Its 0.7 successor is local native-score
low-rank ALS; 0.8 uses full-image count risk and spectral conditional gradients.
Those are retained comparators, not renamed here.

Two specific weaknesses motivate the change. Cross-source fitting does not remove
conditional teacher bias `E[t_hat | H] - E[Y | H]`. Furthermore, a misspecified
joint likelihood can improve its fit by moving shared mean/image parameters.
Molecular states that explain capture or image-invisible variation need not be
useful labels for the H-only predictor. These are structural concerns, not a claim
that they caused a real 0.9 failure before its result exists.

## Two distinct routes and the selected implementation

**Route A: covariance teaching for the raw mean.** Learn an H-only working
covariance on other sources. Fit the final H-only predictor to raw counts using
`0.5 * (Y-mu)^T C(H)^(-1) (Y-mu)`. Every fixed SPD working covariance has the same
unrestricted population mean target, including an incorrect learned covariance.
Off-diagonal terms can share the response information without asserting that an
RNA-conditional teacher is unbiased. This route can change finite-sample mean
estimation and is selected for the next substantive learning mechanism.

**Route B: an explicitly mean-preserving residual count law.** Give the image mean
and residual tree disjoint parameters. Normalize every state multiplier to have
prior expectation one, fit the image mean only by its raw proper mean score, and
fit residual dependence only by the joint likelihood with that mean frozen.
This provides an exact joint count law and program/region queries whose mean
cannot be moved by the dependence fit. B alone does not improve the mean; its
potential benefit is a better-defined joint capability. It can later improve A's
covariance nuisance, but that additional change is unnecessary for A's first
implementation: the current out-of-source CircuitState already supplies all
required moments.

This ranking avoids crediting a reparameterization with an accuracy gain. Complete
B is specified first because it clarifies the separation of objects used by A.

## B. Mean-preserving residual count law

Let `mu_theta,ig(H)>0` be a standalone image mean. Let a separately parameterized
tree supply `p_psi(Z|H)`, prior leaf probabilities `r_ik`, and state offsets
`d_kg`. Define, in log space,

```
log a_igk = d_kg - logsumexp_l(log r_il + d_lg)
lambda_igk = mu_theta,ig * a_igk
Y_ig | Z,H ~ Poisson(lambda_ig,Z_i).
```

Thus `sum_k r_ik a_igk=1`, `E[Y_ig|H]=mu_theta,ig`, and the latent rate residual
`lambda_ig,Z_i-mu_theta,ig` has conditional expectation zero. No observed total,
normalization using Y, or target RNA is needed. Signed cross-gene covariances are
possible even though all conditional rates are positive. Identical offsets give
independent Poisson emissions; the familiar finite-state expressivity limit remains.

For formal variables z, the exact joint PGF is

```
G(z | H) = sum_Z p_psi(Z | H)
                    exp(sum_ig lambda_ig,Z_i * (z_ig-1)).
```

The existing sum/product tree evaluates this expression or its derivatives. A
region/program sum sets selected z entries to a common variable and others to one.
Its first derivative is exactly the sum of the prescribed means. Exact masked
joint likelihood and target-disjoint conditional-count queries retain their
existing computational meaning. A conditional query after observing RNA can have
a different mean; only the H-only prior mean is fixed by the normalization.

Training is genuinely separated:

```
theta <- minimize sum_observed w * [mu_theta - Y*log(mu_theta)] + R_theta
psi   <- minimize -sum_sections w_section * log p_psi(Y_observed | H,
                                                  stop_gradient(mu_theta))
                  / n_observed + R_psi.
```

Fit theta first; then freeze it while fitting psi. Encoders/trainable parameters
must be disjoint, or the complete mean path must be frozen during the psi update.
A detached mean tensor alone is insufficient if joint gradients still update
shared mean-encoder parameters through the gates. A frozen image dictionary can
be shared. Psi optimization differentiates through its prior normalization.
For an independent rate-offset coordinate, its local contribution is
`d log lambda_igk / d d_jg = 1{k=j} - r_ij*a_igj`.

Changing theta after fitting psi preserves the algebraic mean identity but does
not preserve an earlier joint calibration result. Persist separate mean and
residual identities; fit/evaluate a final residual law before making joint claims.
The first A implementation needs neither this extra fit nor a new joint claim.

## A. Fixed covariance gives a proper raw-count mean objective

For one fitting section, stack its observed cells into `Y_Omega`; let H include
the lawful image/support inputs and condition on the declared observation pattern.
A teacher fitted outside the entire source group supplies a fixed SPD matrix
`C_Omega(H)`. It is computed from the teacher's H-only prior, never its posterior
conditioned on this section's RNA. Define

```
r_theta = Y_Omega - mu_theta,Omega(H)
L_A(theta) = sum_sources 1/P sum_sections 1/C_p
               [r_theta^T C_Omega(H)^(-1) r_theta / (2*n_observed)]
            + R(theta).
```

For any fixed candidate mean a, with `m=E[Y_Omega|H]` and fixed `W=C_Omega^(-1)`,

```
E[0.5*(Y-a)^T W*(Y-a) | H]
  = 0.5*(a-m)^T W*(a-m) + 0.5*trace(W*Cov(Y|H)).
```

Therefore the unique unrestricted minimizer is m for every SPD W. This is an
elementary quadratic-risk identity; it does not assume Gaussian or Poisson truth,
a correct teacher mean, a correct teacher covariance, independent genes, or
independent spots. Finite second moments are needed. Conditioning also includes
the external fitting data used to construct W; independence of held-out source
groups is required to transfer this population argument to source cross-fitting.
Unknown donor aliases remain unresolved. Outcome-dependent retention changes the
target population; this method does not undo the author-retained native catalogue.

For a common population mean, sources must also be interpretable as draws from
the target population, or share the claimed conditional mean after conditioning
on lawful H. If the four groups are instead fixed heterogeneous distributions
with distinct `E[Y|H,source]`, fold-specific precision can reweight their compromise.
The identity does not preserve the original source-balanced Poisson projection
or establish transfer across source/capture mean shifts.

For `eta=log(mu)` and `u=C_Omega^(-1) r`, the observed derivative is

```
d L_A / d eta_ig = -w_section/n_observed * mu_ig * u_ig.
```

Use this derivative through the same H-only mean architecture in all mean-training
arms. The working covariance, all its factorizations, its pilot means and nuisance
parameters stay frozen. Differentiating a theta-dependent covariance changes this
identity. A covariance estimated using the current target residual is likewise
not covered. The score is a different empirical objective from native Poisson
deviance. Restricted architectures, regularization and limited optimization can
therefore favor a different projection; no no-harm guarantee follows.

The closest statistical source is Liang and Zeger (1986), Sections2-3 and6:
their working-covariance estimating equations separate marginal mean parameters
from unspecified dependence and require independent subjects plus regularity for
their asymptotic conclusions. The present fixed quadratic objective uses the same
principle with a nonlinear H-only count mean and a tree-derived covariance. Its
elementary population identity above does not import the paper's asymptotic
guarantees into four adaptive sources or a neural network. [Primary paper](https://www.maths.usyd.edu.au/u/jchan/GLM/Liang%26Zeger1986GEE.pdf).

## Exact covariance of a categorical count tree

This construction accepts the existing CircuitState directly. Let `r_v` be prior
state probabilities, `T_c[k,l]=p(Z_c=l|Z_parent=k,H)`, and `lambda_igk` the positive
leaf count rates. Define

```
mu_ig = sum_k r_i,k * lambda_igk
C = diag(vec(mu)) + Cov_Z(vec(lambda_i,g,Z_i)).
```

The first term is positive conditional Poisson variance; the second is PSD.
Thus C is SPD whenever the teacher means are positive and finite, even if the
teacher is a poor model of actual counts. Native observed zeros remain outcomes.
For missing cells use the principal submatrix `C_Omega,Omega`; selecting rows of
the full inverse would be wrong.

Let `X_v` be the K-dimensional one-hot state vector and `B` a deterministic
K-by-(K-1) orthonormal Helmert basis of the subspace perpendicular to the all-ones
vector. With `s_v=B^T(X_v-r_v)`, the categorical tree has the exact moment recursion

```
s_root = epsilon_root
s_c = A_c*s_parent + epsilon_c
A_c = B^T*T_c^T*B
Q_root = B^T [diag(r_root)-r_root*r_root^T] B
Q_c = B^T {sum_k r_parent,k *
                  [diag(T_c[k,:])-T_c[k,:]^T*T_c[k,:]]} B.
```

The innovations have mean zero and are pairwise uncorrelated across nodes,
including ancestors and siblings. This follows by conditioning each child
innovation on its predecessors and using the tree Markov property. Independence
of the categorical innovations is neither asserted nor needed for covariance.
The algebraically equivalent `diag(r_c)-T_c^T diag(r_parent) T_c` is less attractive
numerically because it subtracts two matrices. A manifestly PSD implementation
can accumulate each row's weighted outer products
`sum_l T_l (e_l-T)(e_l-T)^T`, then project with B.

Replace these innovations by independent Gaussian vectors with covariances Q.
The resulting Gaussian tree reproduces the categorical tree's covariance exactly.
It does not reproduce its joint distribution. For each leaf i,

```
L_i[g,:] = lambda_ig,: * B
e_i = L_i*s_i + xi_i,          Cov(xi_i)=D_i=diag(mu_i).
```

The Gaussian vector e has exactly covariance C. For an observed subset select
only the corresponding rows of L_i and diagonal entries of D_i. Empty leaves
send zero observation information. The latent tree still includes those nodes.
For K=1 there are no latent coordinates: precision is simply `r/mu`.

## Exact precision by cached small-state messages

Write `q=K-1`. The Gaussian negative log density, for a supplied raw residual r,
has the quadratic form

```
0.5*sum_i (r_i-L_i*s_i)^T D_i^(-1) (r_i-L_i*s_i)
+0.5*s_root^T Q_root^(-1) s_root
+0.5*sum_c (s_c-A_c*s_parent)^T Q_c^(-1)(s_c-A_c*s_parent).
```

Its minimizer is the latent Gaussian posterior mean. Begin leaf evidence with
`J_i=L_i^T D_i^(-1)L_i` and `h_i=L_i^T D_i^(-1)r_i`; internal observation J,h are
zero. Sum incoming child messages to obtain each node's complete subtree J,h.
The conventional upward messages are

```
J_c_to_p = A_c^T [Q_c^(-1) - Q_c^(-1)(Q_c^(-1)+J_c)^(-1)Q_c^(-1)] A_c
h_c_to_p = A_c^T Q_c^(-1)(Q_c^(-1)+J_c)^(-1)h_c.
```

Do not implement the subtractive information expression literally. A stable
positive formulation for strictly positive transition probabilities is:

```
Q_c = F_c F_c^T                              # Cholesky
M_c = F_c^T J_c F_c
P_c = (I+M_c)^(-1)                           # Cholesky solves, no explicit inverse
U_c = solve_triangular(F_c,A_c)
S_c = eig_map(M_c, eigenvalue -> eigenvalue/(1+eigenvalue))
J_c_to_p = U_c^T S_c U_c
h_c_to_p = U_c^T P_c F_c^T h_c.
```

Cache J, F, the factor of `I+M`, U and message factors once from H. For each new
residual only h and the posterior means change. Downward means are

```
sbar_root = F_root (I+F_root^T J_root F_root)^(-1) F_root^T h_root
sbar_c = F_c P_c (F_c^T h_c + U_c*sbar_parent)
u_i = D_i^(-1) [r_i-L_i*sbar_i] = [C_Omega^(-1)r]_i.
```

All inverses above denote linear solves. Finite softmax probabilities imply
positive Q on the Helmert subspace mathematically. Near-deterministic probabilities
can still make floating-point Q ill-conditioned. Reject nonfinite/non-SPD states;
do not silently jitter or clip them while claiming an exact original covariance.
If explicit covariance regularization becomes necessary, name and persist that
new working covariance. It retains the proper-score identity if fixed and SPD.

Cache setup costs `O(N_observed*q^2 + V*q^3)`, in addition to the teacher forward
pass. A new residual costs `O(N_observed*q + V*q^2)`; storage is linear in observed
cells times q and in tree nodes times q squared. There is no `(NG)^2` matrix.
The final image mean performs no precision solve at deployment.

A finite conjugate-gradient solve whose coefficients depend on the current
residual is generally not a fixed linear precision map; plugging it into a
quadratic-loss claim needs separate care. Exact small-state messages avoid that
issue. A fixed H-only SPD polynomial approximation would also preserve propriety,
but is unnecessary here.

## Minimal complete fitting and deployment algorithm

1. Keep the current source-group folds, native panel/masks, H-only dictionary
   boundary and section/source weights. For each omitted group fit the current
   joint teacher on other groups. This reuses the existing four-teacher procedure;
   an extra mean-pilot fit is not required by the initial A implementation.
2. On omitted fitting sections, evaluate that teacher using H only. Build the
   precision cache from its prior CircuitState, observed-mask selection and mean.
   No complementary counts, query blocks or conditional posterior are used.
   Record teacher fit groups/cases, image/support/panel identities, precision
   construction, native mask, numerical factors and covariance identity.
3. Initialize an independent H-only mean student once using the same declared
   architecture/seed as its raw/diagonal controls. Its learnable parameters are
   disjoint from all teacher caches. Train the raw quadratic score above for the
   declared finite opportunity; there is no joint student term or alpha blend.
4. For every step compute all available residuals using observed raw counts,
   apply cached precision, sum source/section-normalized loss, backpropagate and
   update theta. Persist the requested trace and final state, not a selected
   evaluation checkpoint. Weight decay/regularization remains a stated choice.
5. Deploy only the fitted image mean, scaler/dictionary and fitted gene catalogue.
   `infer(ImageCase)` and ordered `query(state, genes)` never accept RNA. Save the
   nuisance ancestry and covariance-training recipe with the final mean's report;
   nuisance teachers are not required for ordinary prediction. Joint uncertainty
   queries are outside this first mean-estimator implementation.

Suggested small interfaces, matching existing source types:

```python
@dataclass(frozen=True)
class TreePrecisionState:
    # H-only teacher mean, selected mask, L, A, PSD Q, cached factors, identity
    # q-dimensional latent messages; no observed count values or soft targets
    ...

def prepare_tree_precision(circuit: CircuitState, observed, *, ancestry) -> TreePrecisionState:
    ...

def apply_tree_precision(cache: TreePrecisionState, residual_observed):
    # Exact C_Omega^{-1} residual; linear in the supplied residual
    ...

def native_coupled_score(mean, observation: CountObservation, cache):
    # Select mask before arithmetic; return 0.5*r.dot(apply(cache,r))/n_observed
    ...

def fit_covariance_teacher(training_cases, *, source_fold, options):
    # Current joint teacher is a sufficient first nuisance estimator
    ...

def fit_covariance_student(training_cases, precision_by_case, *, mean_options):
    # No pseudo-labels, no joint likelihood term, fixed nuisance state
    ...
```

The exact quadratic forward and its derivative require the same fixed linear
map. Either differentiate through its residual-only arithmetic or supply the
analytic derivative `dL/dmu=-C^(-1)r`; do not accidentally detach the entire loss.
`observed` determines a principal covariance restriction, not imputed zeros.

## What would distinguish useful coupling from a renamed old learner

The immediate structural comparator is the **same teacher and same mean student
with diagonal covariance**, `C_diag=diag(C)`, including the exact mixture marginal
variances. This controls heteroskedastic reweighting, nuisance fit cost and mean
architecture. The raw Poisson-score student uses the same mean architecture;
the unchanged image baseline and 0.8 remain broader strong comparators. This is a
prospective minimal discriminator, not a request to add a new benchmark campaign
or change the already frozen 0.9 run.

0.7 estimates a low-rank log-mean correction using a local count-score Hessian.
0.8 chooses parameter-space atoms from the gradient of true count risk. A instead
couples **observed spot-by-gene residuals** through a covariance learned from RNA
and the H-only tree; it can operate on an unchanged nonlinear mean architecture.
Its precision operator includes cross-leaf and cross-gene terms. It does not
replace the nonlinear mean with a local ALS surrogate or change the output query
into the old implicit count-equilibrium solve.

The useful mechanism is that an error coherent with a learned shared capture or
molecular fluctuation contributes less independent evidence than many unrelated
errors. Image-visible systematic differences remain in the conditional mean.
This is a hypothesis of useful estimation, not automatic biological separation.
Weights can suppress an important rare direction when the mean class is wrong;
source mean shifts are not removed by covariance modeling. An almost-collapsed
teacher supplies almost-diagonal covariance and should not be expected to help.
With identical unrestricted linear designs and constant separable response
covariance, GLS can coincide with separate least squares; correlation alone is
not sufficient. Shared/nonlinear mean structure, H-dependent covariance or
cross-region dependence must create a useful finite-data difference.

Necessary small constructed checks are one dense covariance/solve comparison
against enumerated tiny categorical states, linearity/symmetry/positive quadratic
form and the loss derivative, mask-as-principal-submatrix behavior including
empty leaves/observed zeros, and teacher-source/H-only ancestry. The root owns
implementation and actual checks. No such new check or scientific result is
claimed by this derivation note.

## Why count thinning is not the selected repair

The existing coupled-bootstrap Poisson paper was reread from its cached original
text (introduction and risk/target definitions). It explicitly studies independent
Poisson observations and a shrunken-mean fixed-design risk; it does not establish
new-patient performance. [Original lineage](https://arxiv.org/abs/2212.01943).
In a mixed-Poisson biological model, two binomial thinnings can be independent
conditional on latent rates while remaining dependent given H. They share the
latent variation the image cannot identify. Even within one count,
`Cov(Y_split1,Y_split2|H)=p(1-p)[Var(Y|H)-E(Y|H)]`; this is zero only under an
equidispersion condition. Thinning therefore does not by itself repair an
RNA-conditional teacher's H-conditional bias. The selected quadratic identity
does not require this extra thinning assumption or discard counts.

## First real feedback and its effect on this construction

Added after the derivation above. Read only the root's aggregate receipt
`work/molecular_development_20261016/run01/result.json`, SHA-256
`b5a77f6dcf508bfe276f181afd2a21cfaa5c08febc389193f5644b9ba1cdd457`.
No NPZ, individual prediction/count array, additional fit or search was opened.
All five arms report COMPLETE, with 20/20 prediction fields and no failed arm.
The receipt's resource snapshot records 127.527254 seconds, sampled peak RSS
695816192 bytes, one Torch CPU thread and all three reported native pools at one
thread. This snapshot time is distinct from any later outer-process timing.

| Arm | Source-mean Poisson deviance, primary | Count MSE | Graph-difference MSE | Recorded fitting seconds |
|---|---:|---:|---:|---:|
| Molecular raw | 0.717389 | 0.883179 | 0.516135 | 21.275 |
| Molecular soft teaching | 0.783372 | 0.811216 | 0.487873 | 39.007 |
| 0.8 spectral mean | 0.748842 | 0.721359 | 0.492527 | 41.814 |
| Unchanged image MLP | 0.737185 | 0.907218 | 0.530154 | Historical 6.871; no new fit |
| Fitting constant | 0.787604 | 0.661097 | 0.480262 | 0.026 |

Soft teaching worsens the primary endpoint against the matched molecular raw
student in all four evaluation groups, by 9.198% in the source-mean aggregate.
Its lower aggregate squared errors do not reverse that primary result; the
constant still has the lowest squared-error aggregates. The raw circuit improves
the unchanged MLP's primary aggregate by 2.685%, with improvement in three groups
and deterioration on E1 (1.179925 versus 1.062132). Both molecular students have
60830 trainable parameters and 80 final updates; the old MLP had 25872 trainable
parameters. Thus the modest raw gain cannot yet be attributed specifically to
tree dependence, molecular states, or architecture at matched capacity. The soft
arm adds four teachers and 160 teacher updates, without primary benefit here.

This supplies a concrete reason to replace the *use of the teacher*: the tested
soft-label procedure lost on its declared native-count objective despite extra
fitting cost. It does not identify teacher bias, over-shrinkage, state collapse,
source/capture effects, or optimization as the cause. Covariance teaching was
derived before this receipt and changes the estimator rather than rescuing the
old alpha or schedule: retain raw Y; remove the student's joint term; hold the
teacher-derived H-only precision fixed. The planned same-mean-network native
score, diagonal-C score and full-C score comparison separates the new coupled
estimation from marginal variance reweighting. No new validation campaign follows
from this note. The existing unrestricted-mean propriety conditions, heterogeneous
source limitation, finite-class projection caveat and GLS counterexample remain
unchanged; these repeatedly adaptive sources provide no independent confirmation.
