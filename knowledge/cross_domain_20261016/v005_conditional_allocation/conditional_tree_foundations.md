# Standard conditional-count tree foundations

2026-10-17. Routine foundation packet; the conditional-tree route is now backup.
No new algorithm family, theorem, scientific fit or novelty claim. Earlier
allocation code/models and all prior packets are unchanged.

## Primary equations actually read

Kolaczyk–Nowak2004, [author original](https://nowak.ece.wisc.edu/msla.pdf),
DOI10.1214/009053604000000076: Sections2–3, PDFpp3–11/printed502–510, including
Theorem1/Eq4's recursive likelihood factorization and its argument; Poisson and
multinomial cases on pp9–10. The multinomial root is a point mass at n; the
Poisson root remains random. Relevant equations were checked in original pixels.
Risk proofs and neural generalization results are not imported. The earlier
`precision_next_sources.jsonl` reading record and local allocation lineage were
reused; no prior local copy of this original was found.

Minka, [Dirichlet-tree original note](https://tminka.github.io/papers/dirichlet/minka-dirtree.pdf),
July1999/revisedOctober2004: all6pages read; Eqs2–5 define independent node
Dirichlet branch vectors; Eqs9–10 give leaf moments; Theorem2 states subtree
ratio independence; Eqs14,16,19 give posterior/evidence/predictive laws. Formula
pages2–4 were visually checked. This note credits Dennis1991/1996; those originals
were not separately acquired/read. Definitions and the recursions below are
established probability identities, not new project results.

## Conditional law and conserved means

Fix exact nonoverlapping native base coordinates and a tree. For independent
`Y_i|Lambda,H ~ Poisson(Lambda_i)`, let `L=sum_i Lambda_i>0`, `pi_i=Lambda_i/L`
and observed `N=sum_i Y_i`. Direct cancellation of the joint mass gives

```
Y | Lambda,H,N=n ~ Multinomial(n,pi).
N_v=sum_{i below v}Y_i; N_left|N_v ~ Binomial(N_v,p_v),
p_v=(sum_left Lambda_i)/(sum_below_v Lambda_i),
N_right=N_v-N_left; pi_i=product of path branch probabilities.
```

For fixed splits this binary-tree likelihood equals the flat multinomial; a
tree parameterization alone changes no information. H-dependent restricted
sharing can change the estimator, requiring a matched comparison.

Conservation does not identify allocation. With N=2, either `(1,1)` deterministically
or `(2,0)/(0,2)` equiprobably has mean `(1,1)` and exact total2, but cross moments
are1 versus0. Neither an exact total nor identical means selects the law.

If Lambda is random, conditioning N generally updates its distribution. The
conditional leaf law is then a mixture of multinomials, not necessarily one
multinomial using normalized unconditional mean rates. Declare whether N is an
actually supplied measurement, a modeled variable, or a training-only aggregate.

## Independent beta splits and second moments

Conditional on H,n, independently draw node gates `P_v~Beta(alpha_v,beta_v)`,
then binomially split parent counts. These gates must be independent of their
incoming counts for the following factorizations. Writing `s=alpha+beta`,

```
h=E[P]=alpha/s,
k=E[P^2]=alpha(alpha+1)/(s(s+1)),
E[P(1-P)]=h-k=alpha*beta/(s(s+1)).
```

Let `m_v=E[N_v]`, `f_v=E[N_v(N_v-1)]`, with root `(m,f)=(n,n(n-1))`. Then

```
m_left=m_v*h;                 m_right=m_v*(1-h),
f_left=f_v*k;                 f_right=f_v*(1-2h+k),
E[N_left*N_right]=f_v*(h-k);   E[N_v^2]=f_v+m_v.
```

The marginal split is beta-binomial; for fixed incoming t its variance is
`t*h*(1-h)*(s+t)/(s+1)`. Fixed gates replace k by h². For any leaf pair,

```
E[Y_i]=n E[pi_i],
E[Y_iY_j]=n(n-1)E[pi_i*pi_j]+1[i=j] n E[pi_i].
```

Compute `E[pi_i*pi_j]` by multiplying node mixed moments
`E[P^r(1-P)^q]=(alpha)_r(beta)_q/(s)_(r+q)` along their paths, where r,q count
the two paths' branches and `(a)_r` is the rising factorial. This retains shared
ancestry. Independent node gates do not make leaf counts independent. A shared
latent gate across nodes/genes additionally requires joint gate moments or
integration conditional on that latent variable; multiplying marginal gate
means generally loses dependence. A shared image input alone does not create it.

## Observed-count query versus conditioned intensity

Define `Q_ab(x)=(a^T x)(b^T x)`, `D_ab(x)=a^T diag(x)b`. Under the multinomial law,

```
E[Q_ab(Y)-D_ab(Y)|n,pi]=n(n-1)(a^T pi)(b^T pi).
```

This is NOT the unconditional Poisson intensity identity. For fixed
Lambda=(1,1), conditioning N=2 gives `E[Y_1Y_2|N]=1/2`, whereas
`Lambda_1 Lambda_2=1`. The overlap correction is already0 in that example.
More generally a conditional latent-intensity query requires
`E[L^2(a^T pi)(b^T pi)|N,H]`, not the expression with n(n-1).
For n>=2 the corrected statistic divided by n(n-1) targets the conditional
proportion product; n=0/1 supplies no such factorial-product label. H-only
dimensionless allocation prediction is a different target from reconstruction
conditioned on a measured N or an H-only raw-count field.

## Margins, measurement budget and strongest controls

Exact compatible totals on a disjoint tree cut permit conditional reconstruction
below those nodes. Independent-gate priors permit corresponding subtree
factorization; observed child counts update beta parameters conjugately. Unknown
child totals cannot be inserted into that update. Crossing/overlapping margins
require the joint constrained law/normalizer; independent beta-binomial factors
cannot simply be reused. Noisy totals, masked catalogues and physical-support
gaps require their own observation contract.

The strongest minimum rival uses the same legal H/context, supplied totals,
catalogue and supervision: `pi_i=softmax_i f_theta(H,geometry,allowed measured totals)`, followed by the
conditional multinomial mean/moments above. Include no-H size/uniform allocation
and fitting-only/reference allocation with identical totals. Full-ST-derived
totals are oracle reconstruction inputs, not demonstrated cheap measurements.
Neither an allocation tree nor a same-mean off-panel bridge establishes unobserved
second moments or assay savings.

Current hub transfer obligation: for sparse measured-edge reconstruction, budget
the unique actually measured endpoints and six genes, not merely sampled edges;
shared endpoints correlate edge labels. Keep the image helper out of source and
fixed before evaluation. Fitting its correction coefficient on the evaluation
sample can invalidate exact design-unbiasedness. The hub owns that separate
sampling construction/proof; this packet supplies no PPI algorithm or new test.
