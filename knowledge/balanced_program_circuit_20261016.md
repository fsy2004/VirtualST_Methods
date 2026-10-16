# Balanced program circuits: expected margins and composition-only latent variation

2026-10-16. B2 is a source-only alternative to the current covariance-learning
experiment, not an added arm or an efficacy result. This note formalizes the
root's proposed two-sided mean/total constraint. Owned files are this note and
`literature/teaching_iteration_20261016/balanced_sources.jsonl`; no scientific
arrays, fits or core implementation were changed. Requested key-reasoning model:
gpt-6-astra/ultra; independent runtime attestation unavailable.

## Assessment and precise purpose

**B2 is a substantive restriction of the molecular latent object, beyond B1's
one-sided mean anchoring.** It reserves latent states for relative allocation
across a declared gene panel, while the H-only mean predicts every gene's count
level. Each latent state has the same expected full-panel total. Consequently,
the complete-panel total alone contains no latent-state evidence given H. This
removes a common-amplitude latent mode by construction; it does not identify
biological programs or prove that amplitude variation is technical.

The important qualification is **complete declared panel**. Missing genes and
complementary-gene queries can reintroduce state-dependent observed subtotal
rates. Furthermore, the observed total still controls the precision of
composition evidence. Thus the statement "RNA count totals cannot influence the
posterior" is too strong. The valid statement is that the complete-panel total
likelihood contributes no state discrimination under the specified model.

B2 is worth a minimal independent construction for program/dependence learning.
It is not automatically a better covariance nuisance than B1: it removes latent
overdispersion and cross-spot covariance of complete-panel totals, including
potentially useful biological or capture variation. The current raw/diagonal/full
precision experiment proceeds unchanged. No additional validation campaign is
requested here.

## 1. Two prescribed expected margins

At native support i, let positive `mu_ig(H)` be a separately fitted H-only captured
count mean, `M_i=sum_g mu_ig`, and `c_ig=mu_ig/M_i`. The count panel Gamma is fixed
and ordered before a prediction. Let `r_ik` be the H-only prior leaf-state
probabilities from the existing tree. They are positive and sum to one. Let
`d_kg` or `d_ikg` be finite learned interaction logits. Set temperature to one in
the initial construction; an additional temperature is unnecessary.

For each i, solve the rectangular information projection

```
P_i = argmin_{P>=0, P*1=r_i, P^T*1=c_i}
            sum_kg P_kg * (log(P_kg)-d_ikg-1)
lambda_igk = M_i * P_ikg / r_ik.
```

Equivalently this minimizes generalized KL from P to `exp(d)`; normalization of
the positive base matrix only changes an irrelevant constant. Strictly positive
margins and base give a unique positive P. The scaling vectors have a gauge:

```
log P_kg = d_kg + a_k + b_g.
```

The two identities are

```
sum_k r_ik*lambda_igk = M_i*sum_k P_ikg = mu_ig
sum_g lambda_igk = M_i*sum_g P_ikg/r_ik = M_i, for every k.
```

Both prescribed margins come from H and fitted parameters. No observed library
total, target-RNA scaling, observed state assignment or test-time RNA enters P.
This is a latent-state-by-gene **expected** table. It is not D155's conditioning
on observed spot-by-gene row/column margins or its Fisher conditional likelihood.
The earlier counterexample to Fisher mean targeting is not overridden: the mean
branch here retains its separate raw proper score.

Adding `u_k+v_g` to d leaves P unchanged at convergence. Remove this redundancy
using a fixed double-centering gauge for d; the free interaction dimension is
`(K-1)*(G-1)`. Its cross-product ratios satisfy

```
P_kg*P_lh/(P_kh*P_lg)
  = lambda_gk*lambda_hl/(lambda_hk*lambda_gl)
  = exp(d_kg+d_lh-d_kh-d_lg).
```

These are established loglinear association parameters, not new primitives or
regulatory effects. The task change is placing this table inside an H-conditioned
count tree with protected means and a declared program-amplitude separation.

## 2. Complete count law and exact total cancellation

Retain the existing H-only latent-tree prior `p_psi(Z|H)` and conditional Poisson
emissions. Define `p_ikg=lambda_igk/M_i=P_ikg/r_ik`. Each state-specific p is a
probability vector over Gamma. If every panel gene is observed at i and
`T_i=sum_g Y_ig`, then

```
product_g Pois(Y_ig;lambda_igk)
  = Pois(T_i;M_i) * Multinomial(Y_i;T_i,p_ik).

p(Y | H)
  = [product_i Pois(T_i;M_i)]
      * sum_Z p_psi(Z|H) product_i Multinomial(Y_i;T_i,p_i,Z_i).
```

Hence the vector of complete-panel totals is independent of the entire Z tree
conditional on H. Its entries are mutually independent Poisson variables under
this specific emission model. Their likelihood factor can be removed from
posterior state messages and from the dependence objective. A zero-total complete
leaf contributes no state evidence. A high total multiplies composition evidence:
`sum_g Y_ig log p_ikg = T_i*sum_g (Y_ig/T_i)log p_ikg`. Equal composition at different
totals therefore gives different posterior concentration, even though total alone
has the same probability in every state. No equal-per-spot evidence claim follows.

There is an identifiability consequence: for an isolated leaf with total at most
one, the marginal observed probability is fixed by mu and supplies no dependence
information. Multiple counts or cross-leaf dependence are needed to learn the
remaining association. This is not a prohibition on learning sparse genes from
shared multi-gene tissue evidence.

For a full-panel region sum, set all gene PGF arguments within each selected leaf
to z. Since every state has the same total rate, the tree PGF simplifies exactly
to `exp[(sum_i_in_region M_i)*(z-1)]`. Other program/subpanel PGFs remain mixtures.

## 3. What masks and gene queries change

For an observed subset O_i of Gamma, the available subtotal has state-specific
rate `s_ik(O_i)=sum_g_in_O_i lambda_igk`. In general this is not constant in k.
The correct masked leaf score remains

```
e_i(k)=sum_g_in_O_i [Y_ig*log(lambda_igk)-lambda_igk-logGamma(Y_ig+1)].
```

Do not drop its `-s_ik(O_i)` term or replace it by `-M_i`. The observed subtotal
may then discriminate states. This applies both to genuinely absent genes and
to target-excluded complementary evidence. It also applies when a 2048-gene
balanced context is queried on only 128 genes: the 128-gene total is a subpanel,
not the total protected by the 2048-gene constraint. Missing observations remain
marginalized, not filled with zero. Current aggregate receipt counts already show
that a universal complete-128-panel assumption is not justified for every source.

Two coherent options exist; neither is silently substituted into the MVP:

* Preserve one canonical full-panel law and state the limited cancellation
  claim. Arbitrary masks/queries use its correct marginal likelihood. This is
  the simplest initial specification.
* If cancellation on actual observed sets is essential, define fixed disjoint
  gene blocks from fitting-only assay/availability signatures and balance each
  block separately. An observed set that is a union of complete blocks then
  has a state-independent subtotal. This also forbids latent reallocation
  between blocks; singleton blocks remove all state variation for those genes.
  Complement/query partitions must be unions of these blocks for the same result.

Rebalancing separately after seeing each requested query or missingness pattern
would generally create incompatible joint laws. It is not an innocuous mask
implementation. Keep the canonical panel/block partition in the fitted identity.

## 4. Disjoint training objectives and state learning

Use separate parameters and optimizers for the native mean and dependence:

```
L_mean(theta)=sum_observed w_ig [mu_theta,ig-Y_ig*log(mu_theta,ig)] + R_mean(theta)

L_dep(psi)=sum_sources 1/P sum_sections 1/C_p
              [-log p_psi(Y_observed | H,stop_gradient(mu_theta))/n_observed]
          + R_dep(psi).
```

Fit the mean, then freeze its complete trainable branch while learning gates and
d. A fixed image dictionary may be shared. A shared trainable image encoder
violates the intended separation unless frozen during dependence updates; simply
detaching mu while updating that encoder through gates is insufficient.
For complete leaves the state-dependent term can be written as a multinomial
composition score. Partial leaves require the full masked score in Section3.
This dependence objective is not a distribution-free proper score for biological
composition, and it must not be used to alter the protected mean target.

At every forward pass, compute the actual tree prior r, balance P using that r
and detached mu, build positive rates, and perform the existing exact tree
likelihood/posterior pass. Gate gradients include both their direct effect on
the tree prior and their effect on rates through r and the balancing solution.
Freezing r inside balancing while optimizing the gates is a different estimator.

Use small seeded asymmetric **interaction** logits after gauge removal. At d=0,
`P=r*c^T`, all states emit mu, and both state interactions and gates can have
zero likelihood gradient by symmetry. Pure row-amplitude initialization is
eliminated by B2's gauge and cannot break that symmetry. K=1 or G=1 is a legitimate
degenerate independent-Poisson case with no program interaction.

## 5. Exact limiting derivatives; cheap state-dimensional adjoint

These equations describe the exact positive balancing solution. They do not
automatically describe a truncated Sinkhorn forward pass. Suppress i and write
an upstream derivative `E_kg=dL/d log(lambda_gk)`; in the tree NLL,
`E_kg=q_posterior,k*(lambda_gk-Y_g)` on observed genes and zero otherwise, before
normalization weights. Let `e_r=E*1`, `e_c=E^T*1`.

Differentiating the row/column constraints gives

```
[diag(r)   P      ] [da] = [dr-(P elementwise dd)*1  ]
[P^T       diag(c)] [db]   [dc-(P elementwise dd)^T*1].
```

The block matrix has gauge null vector `(1_K,-1_G)`. Solve its adjoint on a fixed
gauge, never by an unqualified inverse:

```
diag(r)*x + P*y = e_r
P^T*x + diag(c)*y = e_c

grad_d = E - P elementwise (x[:,None]+y[None,:])
grad_r = x-e_r/r
grad_c = y
grad_logM = sum_kg E_kg.
```

Simplex gradients are defined modulo constants. Add the usual direct tree-prior
score to the chain through `grad_r`. For a differentiable mean, which is disabled
in L_dep, `grad_logmu,g=c_g*(sum E+y_g-sum_h c_h*y_h)` follows from
`c=softmax(logmu)` and `logM=logsumexp(logmu)`.

The apparently large adjoint reduces to a `(K-1)`-dimensional solve. With
`v_g=P[:,g]/c_g`,

```
S = diag(r)-P*diag(1/c)*P^T
  = sum_g c_g [diag(v_g)-v_g*v_g^T]
S*x = e_r-P*(e_c/c),          1^T*x=0
y = (e_c-P^T*x)/c.
```

Use the same fixed Helmert basis B as the precision core:
`x=B solve(B^T*S*B, B^T*(e_r-P*(e_c/c)))`.
Accumulate S as a sum of categorical covariance matrices to reduce cancellation.
Positive P gives positive S on that subspace. Cost is `O(G*K^2+K^3)` per leaf;
no G-by-G solve is necessary. Tiny c or nearly deterministic assignments still
produce poor conditioning and require explicit numerical failure handling.

## 6. Finite log-domain Sinkhorn contract

The initial solver can be implemented directly in Torch without an external OT
package. For each batch leaf, with `logK=d`, iterate alternating updates

```
a_k = log(r_k)-logsumexp_g(d_kg+b_g)
b_g = log(c_g)-logsumexp_k(d_kg+a_k)
logP_kg = d_kg+a_k+b_g
loglambda_gk = logM+logP_kg-logr_k.
```

After both updates, check **both** row and column errors. Use log-relative errors
as well as any absolute mass residual, because a tiny row's absolute error can
look small while its state total is badly wrong:

```
delta_row,k=logsumexp_g(logP_kg)-logr_k
delta_col,g=logsumexp_k(logP_kg)-logc_g.
```

These errors have exact interpretations for the returned finite P:

```
log[sum_g lambda_gk / M] = delta_row,k
log[sum_k r_k*lambda_gk / mu_g] = delta_col,g.
```

Persist iteration count, tolerance, maximum row/column log errors, absolute
residuals and convergence status. A fixed maximum with failed tolerance is a
failure, not an exact projection. No silent rate renormalization or clipping
may restore one margin while hiding destruction of the other.

If `abs(delta_row)<=epsilon`, the residual complete-total log-likelihood ratio
between two states is bounded by
`2*T*epsilon + 2*M*sinh(epsilon)`.
Thus finite balancing does not literally eliminate total evidence, especially
for large T. Its declared tolerance must support the claimed numerical accuracy.

For the MVP, automatic differentiation through the actual unrolled iterations
gives derivatives of that finite computation (locally at its stopping path).
It is not an exact KKT derivative. Conversely, the implicit adjoint in Section5
is exact only at the exact constrained solution; applied to an approximate P it
is an approximation whose residual/gradient error must be described. Holding
the balancing duals fixed in backward propagation is not either derivative.
Forward feasibility alone does not certify an implicit gradient near a singular
Schur system. Store the chosen differentiation convention in the model identity.

Unrolled memory grows with iterations times N*K*G, so 2048-gene scale is not
proved by a 128-gene toy check. A future efficiency improvement can exploit K<<G:

```
F(a)=sum_g c_g*logsumexp_k(d_kg+a_k)-r^T*a
v_kg(a)=softmax_k(d_kg+a_k)
grad F=sum_g c_g*v_:g-r
Hessian F=sum_g c_g*Cov(Categorical(v_:g)).
```

A damped Newton method in the Helmert subspace solves only K-1 variables;
`P_kg=c_g*v_kg` keeps columns exact throughout. This is a known dual formulation
specialized to the small-state task, not an instruction to replace the requested
first Sinkhorn implementation or run another experiment.

## 7. Consequences for covariance learning

The existing Gaussian moment embedding remains valid for the resulting finite
categorical-Poisson circuit. At exact balance, every leaf rate residual satisfies
`sum_g (lambda_ig,Z_i-mu_ig)=0` pointwise. Therefore the latent rate covariance
annihilates each leaf's full-panel all-ones vector, including cross-leaf blocks.
This is stronger than annihilating only the whole-section total direction.
With `C=diag(mu)+Cov(lambda)` and s_i the full-panel sum vector for leaf i,

```
Cov(lambda)*s_i=0
C*s_i=diag(mu)*s_i
Var(T_i|H)=M_i,      Cov(T_i,T_j|H)=0 for i!=j.
```

In Poisson-whitened coordinates, the total direction `diag(mu)^(1/2)*s_i` is an
eigenvector of the working covariance with eigenvalue one. Program covariance
therefore cannot downweight an overdispersed total direction. This is a material
cost if the precision learner needs to absorb shared capture fluctuations.

A concrete later repair, if total overdispersion matters, is a separate positive
amplitude A independent of Z given H, with E[A|H]=1, multiplying all rates at a
leaf. A gamma A yields a negative-binomial total while preserving gene means and
composition-only Z. This is an additional observation model with its own fitting
and covariance law, not already implemented and not automatically selected here.
Alternatively keep B2 explicitly as a program/composition component, without
claiming that its Poisson covariance captures all nuisance variation. It cannot
prove that excluded amplitude variation is biologically unimportant.

## 8. Wider molecular context without changing the queried target

Using up to 2048 existing native RNA genes as teacher context is a separate
data-information change, not inherent to balancing. Fix target Q=128. Choose
context Gamma within each nuisance teacher's other-source fitting boundary,
using audited existing gene headers and declared availability rules; keep every
target gene and explicitly reject a fold lacking its required fitting support.
Learn the context mean and program law only there. No evaluation RNA or observed
total may choose Gamma, set its scale or normalize deployment predictions.

The fitted law is over Gamma. For the 128-gene precision query, select its rows
from the already balanced rate table and take the corresponding principal count
covariance. Do not rebalance on Q. Full-context total cancellation then applies
to Gamma only; program counts in Q can legitimately vary against the complement.
Keep context identity/order, masks, fitting groups, mean version and query mapping
in persistence. Existing public RNA makes this plausible without new measurement,
but all expanded fitting/forward/backward costs remain unmeasured in this note.

## 9. Closest foundations and task-specific change

Cuturi's original NIPS2013 paper, Sections2 and4/Lemma2, gives the prescribed-margin
transport polytope, positive matrix scaling, entropy-regularized solution and
Sinkhorn updates. Its numerical discussion notes slowing/underflow with extreme
kernels. Here matrix rows are latent states, columns are native genes, and the
constraints are chosen to control a count decoder, not to estimate a transport
distance. [Primary PDF](https://papers.nips.cc/paper/2013/file/af21d0c97db2e27e13572cbf59eb343d-Paper.pdf).

The already cached Hammond, van der Heijden and Smith paper, Sections2.1/2.4,
constructs loglinear tables with prescribed margins and odds-ratio dependence.
It is a close statistical foundation for separating association and margins.
The project reuse is the H-dependent latent-state count table and disjoint
learning objective, not a new marginal-preservation theorem.
[Original version](https://arxiv.org/html/2303.08568v2).

Csiszar1975 was located as an earlier I-projection foundation, but both attempted
primary pages exposed no substantive body; no theorem from it is claimed read.
Exactly two new search expressions were used and recorded. No code was copied.

Existing project readings of CSOmap and Geneformer supply conceptual transfers:
global competition makes a local state increase require compensating allocation
elsewhere; relative molecular structure can be separated from a count-amplitude
head. Neither method supplies this likelihood, proves tissue-program validity,
or establishes B2's accuracy. Source/version/reading limits remain in
`knowledge/foundational_paradigms_20261016.md`; no new primary reread of those
papers is claimed here.

## 10. Minimal interface and continuation

```
balance_program_rates(log_mean, log_leaf_prior, log_interaction,
                      max_iterations, tolerance, differentiation)
    -> log_rate, balance_receipt

balanced_circuit(gates, detached_log_mean, interaction, balance_options)
    -> CircuitState, balance_receipt
```

Reuse the current exact count-tree messages and query ordering. The mean branch
is the protected H-only predictor; the dependence branch is separately fitted.
Gene subsets/masks select from one canonical fitted law. Persist expected-margin
scope, gene order, gauges, solver/differentiation settings and finite residuals.
The core finite-state law remains normalized even when balancing has residual
error, but the prescribed means/totals then hold only to reported tolerance.

The minimum behavior evidence should address the changed claims: both expected
margins and the nonzero interaction/gauge behavior; the complete-total
factorization versus a deliberately incomplete mask; finite-iteration gradients
versus the selected differentiation rule; convergence failure and extreme finite
margins. These are implementation requirements for the root/continuation, not
tests executed by this reasoning task. No additional scientific benchmark is
proposed. The two material design boundaries are the intended balanced panel or
blocks, and whether B2 is a program-only law or also claims to explain total-count
overdispersion. Ordinary minimal implementation can proceed under the limited
complete-panel/program-only interpretation without deciding that B2 is the final
scientific mainline.
