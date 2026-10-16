# Mathematical review of typed query readouts

2026-10-17. Existing evidence only; symbolic review, no new source, model import,
fit or scientific test. V001/v002 remain immutable.

## Objects and identity

Use one common base indexed by exact native support and gene IDs. Distinguish
an observed native-integer count draw Y; a nonnegative latent captured-intensity
draw Lambda; a conditional mean output mu; a transformed observed signal R;
and a continuous inverse-transform surrogate S. Numerical appearance does not
establish their type. A greedy decoded numeric prediction is not automatically
a draw or a conditional mean.

For fixed nonnegative forms a,b, define

```
Q_ab(x) = (a^T x)(b^T x),
D_ab(x) = a^T diag(x)b,
T_ab(x) = Q_ab(x)-D_ab(x).
```

Under the SAME fitted joint model `(Lambda,Y)|H`, assume
`E[Y|Lambda,H]=Lambda`, `Cov(Y|Lambda,H)=diag(Lambda)`. Then

```
E[T_ab(Y)|Lambda,H]=Q_ab(Lambda),
F_theta(H)=E_theta[Q_ab(Lambda)|H]=E_theta[T_ab(Y)|H].
```

Conditional independent Poisson counts suffice but are stronger than these
second-order premises. With integrability, MCQ(Lambda) and MCT(Y) estimate the
same F_theta. MCQ(Y) instead adds `E[D_ab(Lambda)|H]`; applying T to Lambda
subtracts that term. For deterministic scalar Lambda=2 and Y~Poisson(2),
`E[Y^2]=6`, `E[Y(Y-1)]=4`, `Lambda^2=4`, but `T(Lambda)=2`.

With finite variances, conditioning T(Y) on Lambda gives Q(Lambda), so its
Monte Carlo variance cannot exceed that of the noisy-count readout. This is
within-model numerical uncertainty, not biological accuracy or patient uncertainty.
Both estimators retain model bias `F_theta-F_true`.

For general conditional mean m and covariance Sigma_tot, the exact identity is

```
E[T_ab(Y)|H]
 = E[Q_ab(m)|H] + a^T E[Sigma_tot-diag(m)|H]b.
```

If m=Lambda and `Sigma_tot=diag(Lambda)+Sigma_res`, the extra term is
`a^T E[Sigma_res|H]b`. Mean mismatch additionally contributes
`E[Q_ab(m)-Q_ab(Lambda)|H]`; using diag(Lambda) instead of diag(m) would miss
another diagonal difference. Shared capture targets captured intensity, retaining
the squared capture factor; it does not yield capture-free biological products.

For a count-only generator without explicit Lambda, MCT(Y) estimates the
well-defined `tau_theta(H)=E_theta[T_ab(Y)|H]`. A latent interpretation requires
a compatible measurement model and its premises; arbitrary integer output is
insufficient. Matching observed data remains a statistical requirement.

The mean-product baseline is Q_ab(mu), with no shot-noise subtraction. Even for
the true mean, `F=Q_ab(mu)+a^T Cov(Lambda|H)b`. Disjoint genes or different
nonoverlapping supports make D=0; they do not equate means with second moments,
remove normalization factors, or validate continuous samples as count draws.

## Nonlinear inversion and totals

Invert EACH DRAW before applying the requested polynomial. For Y=0 or3 with
equal probability and R=log1p(Y), `E[Y]=1.5`, whereas
`expm1(E[R])=expm1(log2)=1`. Neither inversion nor quadratic contraction commutes
with averaging. Clipping/rounding changes the modeled law and must be declared.

PSSD uses `R_ig=log1p(1000Y_ig/L_i)`, where L_i is the total over the loaded
normalization catalogue. Write `P_ig=expm1(R_ig)/1000`. Recovering raw means
requires `E[L_i P_ig|H]`, not `E[L_i|H]E[P_ig|H]`; the omitted term is their
conditional covariance. Raw pair products require
`E[L_i L_j(a^T P_i)(b^T P_j)|H]`. A predicted mean total cannot replace that
joint law. Held RNA totals cannot become deployment inputs.

Exact example: two supports each have two genes with profile `(1/2,1/2)`.
Totals `(2,2)` give queried raw-gene product1; totals `(4,4)` give4, with the
same R=`log501`. Mixing these cases equiprobably gives raw product expectation2.5,
while multiplying raw marginal means gives2.25. Thus even deterministic normalized
profiles do not determine raw pair moments.

Audited PSSD factors across spots conditional on fixed legal image/coordinate
inputs and fitted parameters. This implies product expectations for functions
of its normalized outputs on distinct supports. A newly added shared latent total
can introduce raw cross-support dependence. Factorization conditional on that
total does not imply factorization after integrating it out. Any H-only total
model is a charged adaptation. STFlow's inspected continuous log1p output likewise
requires per-draw inversion and verified input-scale ancestry; it is not an
explicit sampled Lambda/Y hierarchy.

## Dispatch and rejection rules

* `native_count_draw`: validate measurement/count-generator provenance, integer support,
  nonnegativity, exact IDs/masks and whole-draw dependence; use T, then average.
  Reject surrogate/mean/intensity inputs despite integer-looking values; never
  silently round, clip, zero-fill missing measurements or replace the denominator.
  Generated count samples are model readouts; only actual observations enter
  the native truth-label API.
* `latent_intensity_draw`: use Q, then average. `conditional_mean`: use Q(mu)
  as the explicitly labeled mean-product baseline. Reject T on either type.
* `transformed_draw`: require log base, scale, catalogue, draw identity and all
  inverse parameters. Missing modeled totals makes raw recovery unavailable;
  normalized-space output is a different estimand.
* `continuous_count_surrogate`: prohibit the strict native-label API. A separately
  declared polynomial extension Q(S)-D(S) may supply a model readout/prediction,
  with no integer-count or unbiased latent-intensity claim. It can be negative
  even for S>=0: scalar S=1/2 gives -1/4. Reject undeclared domain repairs.

Preserve program/support overlap on the common base, legal input provenance,
units, query availability and sampling semantics in every branch. Fixed kernels
contract the corresponding readouts linearly; they do not repair type errors.

Existing evidence: `../critical_math.md`; `../v002_comparators/{stflow,pssd,newest}.md`;
`../../method_construction_20261016/direct_query/METHOD.md`. Their recorded source
depth applies; this note adds algebraic clarification, not independent reproduction.
