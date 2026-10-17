# Strong mean comparator: exact boundary and fitting seam

2026-10-17 / D202. Read-only routine delegate arrangement_ppml_contract completed
and STOPPED with no file writes, data/model/current-result access, fits or tests.
Root integrated its symbolic derivation and checked the exact PGF algebra.
This repairs qualifications in frozen h_only_next_construction_v003 section7.1;
the completed original is preserved. This is not a selected mainline.

## Train and deploy

Use the SAME complete-section H-only descriptors, fit-only scaler and two-SiLU
shared encoder opportunity as the field. For observed native integer counts and
fixed mask E_c, keep every observed zero and its original denominator:

    f = f_theta(H_c), eta_ig = alpha_ci + beta_cg + f_ig,
    L = sum_c [1/(S*n_source(c)*|E_c|)] sum_Ec [exp(eta)-Y*eta]
        + lambda*||theta||^2/2.

Nuisance alpha/beta are fitting-section-only and unpenalized. Explicit L2 with
zero AdamW weight decay implements this stated penalty. Profile them at each
current f, detach the converged nuisance, and use envelope gradient
sum_c v_c sum_Ec (mu_hat-Y)*grad(f)+lambda*theta. After the last neural update,
profile again before publishing a deploy state. Log-IPF must meet a prospective
row/column-margin tolerance inside bounded sweeps/time; exhaustion is UNRESOLVED,
not a proof of separation or convergence.

Deployment is prepare(image_only_section), then query(prepared,i,j,g,h) returning
T=f_ig+f_jh-f_ih-f_jg and p=sigmoid(T). Do not save nuisance as deployment inputs,
estimate target nuisance, or accept target counts/mask/totals/labels. Exp(f) is
not calibrated captured expression. Persist scaler/network/catalogue/H rules,
ancestry and fit/cost receipt without pickle. Spatial/gene orientation and mean
cycle identities hold exactly.

## General mask: exact extended-profile face

Positive row/column margins do not ensure a finite two-way nuisance fit. For
E={11,12,22} with Y11=Y22=1 and Y12=0, mu12 is forced to0 at the optimum.
Compute the exact support face for each fixed fitting count table:

1. Build a directed bipartite graph: row i -> gene g for EVERY observed cell;
   add reverse gene g -> row i iff that observed count is positive.
2. Compute strongly connected components. An observed edge permits positive
   fitted mass iff its endpoints share a component.
3. Cross-component observed cells are necessarily observed zeros. Keep them in
   receipts, original mask and |E_c|; explicitly return forced_zero=True, mu=0,
   loss=gradient=0. These are boundary predictions of the original profile,
   not missing entries or pseudo-count repair.
4. On the active face, bounded log-IPF uses positive row/column margins:

       alpha_i = log(r_i)-LSE_g(beta_g+f_ig),
       beta_g  = log(c_g)-LSE_i(alpha_i+f_ig).

   Center beta per active connected component and shift alpha oppositely.
   No nuisance ridge, epsilon or mean floor. Fail closed on nonfinite/unresolved.

The facial-support construction follows residual circulation: a zero edge can
gain mass iff its residual return path closes a cycle; averaging such feasible
perturbations yields a table positive on every permitted edge. Fixed f changes
the positive kernel, not the margin polytope. For all-zero sections there is no
shape information. More generally, if the active bipartite cycle rank
|E*|-|R*|-|G*|+#components is0 in EVERY section, arbitrary f is absorbed by the
nuisance; return NO_SHAPE_INFORMATION rather than reporting a trained contrast.
General separation source: Correia et al., arXiv:1903.01633v3, section3.1.
https://arxiv.org/html/1903.01633v3 . The small SCC specialization above is a
task derivation, not a claim that their full general algorithm was reproduced.

## Fixed-mean identity versus finite two-way profiling

The true-nuisance population score E[(mu-Y)grad(f)|H,alpha,beta]=0 needs a correct
mean, not Poisson variance. Shared latent dependence and NB dispersion alone do
not invalidate that identity. It does NOT grant finite-section two-way-profile
unbiasedness: generally E[inf_nuisance L] differs from inf_nuisance E[L]. Relevant
original fixed-effect theory has explicit asymptotic designs, not a theorem for
our finite neural sections: https://arxiv.org/html/1909.01327v4 , sections2.3/A.8.

A symbolic counterexample is explicit. Each independent2x2 section has counts
[[a,b],[c,d]], all mean1, a~NB(shape1,mean1), b/c/d independent NB(shape r>1,mean1).
Set f11=theta and other f=0. At theta0, full-table extended IPF has
mu11=(a+b)(a+c)/t and profile derivative (bc-ad)/t, defined0 when t=0.
Let L1=2-z, Lr=1+(1-z)/r, P1=1/L1, Pr=Lr^(-r). Then its expected derivative is

    integral_0^1 z P1 Pr^3 (L1-Lr)/(L1 Lr^2) dz > 0.

Repeated small sections retain this mismatch. The mean comparator remains
necessary, with this finite-profile limitation visible. In the latent-field
candidate its mean-product contrast differs from the arrangement target by the
cross-moment correction Kij(u_ig dot u_jh-u_ih dot u_jg). Actual fit/regularization/
misspecification further limit pointwise interpretation.

## Necessary implementation checks and actual root constructed check

Require full-mask independence fit mu=r*c/t; the two diagonal positives in a
fully observed2x2 retain ALL four active cells with mu=.5; triangular mask above
marks12 forced-zero; zero rows/columns and all-zero sections use no log(0) or
epsilon; profile finite-difference agrees with envelope gradient; placeholders
outside mask have no influence; bounded unresolved/nonfinite statuses prevent
deployment; gauge/H-only/query-batch/persistence contracts hold.

Root ran work/research_hub_20261016/check_ppml_facial_support_v001.py ONCE.
Every absent/observedzero/observedone configuration in2x3 was checked:729 cases,
945 feasible nonnegative integer tables, SCC support exactly equals the union
of positive feasible cells. The symbolic NB integral for r2 is numerically
0.011041106774588668. Receipt ppml_facial_support_check_v001.json records0.0257563s,
zero actual payload reads/fits/invocations. This is a finite constructed check;
the circulation proof supplies the general derivation, not the enumeration.
