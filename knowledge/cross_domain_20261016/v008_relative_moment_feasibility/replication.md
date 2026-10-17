# Relative-moment replication and evaluator feasibility

2026-10-17. Source/metadata contract only. D207; literature V002 delegate
`/root/relative_replication`. No numerical intake, fit, configuration or release.
This note audits the accepted construction; it proposes no new estimator or
universal consistency/inference theorem.

**Decision:** a source-conditioned, evaluator-assisted adaptive pilot is a viable
conditional route. Independent donors alone do not identify donor-specific pair
margins, and pooling their observed moments can destroy the capture-invariant
target. Existing metadata establishes neither a valid spatial dependence radius
nor adequate nuisance calibration. Those are concrete pre-run obligations, not
proof that real conditional-moment learning is impossible.

## 1. Replication means a sampling law, not identical images

For edge e=(i,j), let X_e=Y_i Y_j', T_e=N_i N_j and z_e be the prospectively fixed
lawful H/edge descriptor. The nuisance target is

    r_cg(z)=E[Y_ig N_j | z,c] / E[T_e | z,c],
    s_ch(z)=E[N_i Y_jh | z,c] / E[T_e | z,c].

The accepted biological output remains D_e=C log M_e C and S_e=w'D_e v. If the
model conditions on complete H, a finite descriptor z may replace H only under
a declared sufficiency/shared-regression assumption: the relevant conditional
moments depend on H through z and the declared source context. Coarsening H can
itself mix different moment laws. It is not an innocuous implementation detail.

Independent, exactly repeated H-fields would suffice but are unnecessary.
Independent donor-fields with continuous H can support a restricted shared
conditional regression if (i) that conditional family is correctly specified or
has a stated approximation target; (ii) training covariate support overlaps the
scored domain; (iii) independent fields/effective blocks supply enough information
relative to fitted complexity; (iv) finite moment and a suitable uniform law of
large numbers hold; and (v) the finite fit/calibration is adequate. Smoothness
is an alternative restriction, with its own dimension/bandwidth/sample needs.
Unique H fields do not license an unrestricted per-edge conditional table.

Independent donors can therefore train a shared association D(z), while nuisance
margins remain donor/section-specific. A learned arbitrary intercept for donor c
cannot predict a new donor's unknown capture profile without a model for that
profile or local calibration RNA. Shared D across donors is a biological/assay
transport assumption, separate from consistency of any within-source q_c(z).

## 2. The decisive pooling counterexample

For each source c and full-H edge, require E[Y_ig|R,H,c]=d_ci b_cg R_ig
and Cov(Y_ig,Y_jh|R,H,c)=0 for every queried i!=j,g,h, including g=h.
Fixed positive d_ci,b_cg under that conditioning give
A_c=E[X|H,c]=d_ci d_cj diag(b_c) M_c diag(b_c). Using z instead of H
requires the sufficiency condition above; factors cannot casually be pulled
outside a coarser expectation. Random efficiencies correlated with R or
gene-dependent cross-support contamination can violate this factorization.
Nonzero technical covariance adds E[Cov(Y_ig,Y_jh|R,H,c)|H,c] to each cell;
it need not be a row/column log potential and need not cancel from D.
Thus C log A_c C=C log M_c C within that conditioning. This does not commute with
mixing sources.

Take true M_1=M_2=ones(2,2), all d=1, and fixed b_1=(3,1), b_2=(1,3).
The individual observed matrices are [[9,3],[3,1]] and [[1,3],[3,9]]. Each has
odds 1 and D_c=0. Their equal-weight population average is [[5,3],[3,5]], with
odds 25/9 and S=log(25/9)>0 for w=v=(1,-1). This is symbolic arithmetic, not a
constructed experiment or a claim about the actual assay.

The general pooling target is C log(sum_c pi_c A_c(z)) C. Equal individual D_c
does not make this the common D. Common observed conditional table *shape*
A_c(z)=kappa_c(z) A_0(z) is one sufficient pooling condition; merely sharing
latent M or D is insufficient. A more general pooling claim must establish the
same log-odds condition for the actual mixture, not just call donors independent.

The safe shared-regression route retains c in the nuisance model and scores
each field with its own r_c,s_c, while sharing only the declared D(z). Correct
source-specific margins and a common representable D make each source's expected
score proper separately; a positive fixed source-weighted sum then has that
common optimum. Under misspecification, product mass and source heterogeneity
change the finite projection. Capture invariance does not remove that effect.

## 3. What the observations do and do not replicate

For T>0, X/T=(Y_i/N_i)(Y_j/N_j)' is rank one. Setting its own empirical margins
makes the D=0 table fit that realization exactly. Replication must estimate
conditional population moments through shared structure; multiplying entries of
the same product matrix supplies no independent association observation.

Overlapping edges share counts. Disjoint endpoints need not be independent
because of long-range biology, section effects or technical coupling. The original
HER2ST article calls same-person sections replicates; Supplementary Figure 1
specifies six A-D sections separated by32um and three consecutive E-H sections,
all16um thick. These are correlated sections from one donor, not independent
donors or automatically identical-H independent fields. Section order/name alone
does not certify separation of the underlying RNA random field.

V007's exact filechain resolves B/C/D as three fitting reported patients and
E/F/G/H as four other reported patients in one repeatedly adaptive cohort.
It also preserves known STNet aliases. This is useful outer grouping, not fresh
confirmation or evidence for the conditional regression/dependence assumptions.
No additional section or ROI is selected here.

## 4. A concrete dependence contract for cross-fitting

One defensible exact working contract is **conditional finite-range dependence**:
given H and source/section context, the sigma-fields of latent R and assay noise
on two support sets are jointly independent whenever their physical separation
exceeds a fixed rho. All counts entering an edge are included in its support set.
Then nuisance RNA outside a scored core's rho-buffer is independent of core RNA
under that contract. In the accepted Gaussian representative, zero cross-block
K plus independent conditional assay noises can supply this property. Zero
cross-support technical *covariance* alone does not supply joint independence.
The real assay has not been shown to obey this exact contract.

A weaker mixing route must state a conditional strong-mixing bound for the
**whole nuisance-training set and scored core**, including their cardinalities,
not just a decay curve for two spots. For a growing-domain justification, the
buffer b_n must make that bound vanish; the restricted regression and scored
moment class must have a uniform weighted LLN; product-marginal responses must
have finite 2+delta moments; log probabilities must be controlled on the declared
positive domain; and the number of effective calibration blocks must grow.
One concrete LLN requirement is that, for each relevant centered response V_e,

    sum_e,f omega_e omega_f |Cov(V_e,V_f | H,c)|
       / (sum_e omega_e)^2 -> 0,

with the corresponding uniform requirement for the fitted nuisance class.
Summable spatial dependence plus bounded support density/edge degree can make
such a contract plausible; a fixed tissue area with increasingly dense spots or
an arbitrary neural family does not establish it. These are explicit working
assumptions, not a theorem transferred from the point-process paper or a finite
sample error/coverage guarantee.

For a finite pilot, rho/buffer, coordinate units, fold cores and all edge-fold
assignments must be frozen before RNA. Buffers cannot be chosen after seeing
the candidate's gain. If a stated dependence justification or sufficient
complementary calibration mass is absent, label the evaluator conditional/adaptive
and unresolved; do not silently score a smaller edge population.

## 5. Viable evaluator route and a falsifiable minimum gate

1. Seal every candidate's H-only D/S before opening held-source RNA. Freeze the
   gene/program domain, legal H descriptor, all source/section weights, native
   edges and score-fold mapping. Keep every predeclared zero-product edge.
2. For each held source c and fold k, fit the same restricted directional
   population-margin regression on complementary RNA outside both scored
   endpoints and the fixed buffer. Fit c-specific nuisance capacity/intercepts
   using that source's calibration RNA; use pooled parameters only under a
   declared shared-margin restriction. Do not freeze margins estimated from
   other donors as though their capture profiles automatically transported.
3. Predict and freeze rhat_c,s_hat_c on scoring cores. Balance each sealed kernel,
   direct control, learned constant and D=0 null to these *identical* margins.
   No held RNA updates D/S, H features or a deployment model. Charge every held
   evaluator nuisance fit, calibration fraction, buffer loss of training
   information, optimizer update and balancing/solve failure.
4. Assess margin adequacy on the scored cores, with no refit/tuning after this
   assessment. Under the exact independent-core working contract, a minimal
   necessary calibration condition is, in each prespecified H/lag stratum A
   and both directions,

       E[1(z in A) (Y_ig N_j - T_e rhat_cg(z)) | calibration data,c] = 0.

   The mixing route replaces exact zero by its prospectively declared error
   tolerance, including the dependence remainder; it has no exact finite-sample
   conditional unbiasedness claim. Estimate the fixed stratum residuals and their
   patient/block uncertainty; report
   support/mass and positivity failures. Nonzero systematic residuals falsify the
   margin condition. Agreement in a few strata is necessary evidence, not proof
   of pointwise correctness. Also check remaining cross-block residual dependence
   beyond the frozen buffer: substantial dependence falsifies the chosen exact
   finite-range contract; a near-zero empirical covariance does not prove it.
   Prespecify an error tolerance tied to the proposed S decision and a fixed
   margin-sensitivity condition before any real result; none is chosen here.
5. Report common-null, direct and learned-constant comparisons and the fixed S
   operation per donor. Pool *donor score differences* with fixed weights, not
   gene-product tables. Use donors as outer scientific units. Current E-H results
   would remain adaptive development evidence, with only four reported held
   donors and no new confirmation claim.

This is an evaluator-assisted test of an H-only kernel, not an H-only full-table
prediction. Finite wrong margins can create spurious association and reverse
model rankings; the accepted uniform2x2 wrong-margin counterexample remains
binding. Local score orthogonality does not validate held losses automatically.
If calibration/dependence checks fail or lack information, the relative-moment
claim remains unresolved rather than being rescued by a CE improvement.

## 6. Primary-source depth and boundary

Fresh cache reading: Hessellund et al., arXiv2012.02155v2, Sections2.3/3/3.1
(layout lines204-355), Section3.3(lines435-467), Section6(lines1539-1578).
Equation6 retains the full type-pair conditional table and removes common
background factors. Its random pair CV does not make overlapping pairs
independent; Section6 leaves confidence bands and asymptotic cross-PCF inference
for further work. No independent-product, patient-replication or neural-estimation
theorem is imported. [Original v2](https://arxiv.org/abs/2012.02155v2),
[journal lineage](https://doi.org/10.1111/rssc.12530).

Fresh targeted original HER2ST JATS read: Sec2/p1 and Sec30/p1; fresh cached
Supplementary Figure1 caption lines51-57. V007's earlier whole-page visual audit
and source/filechain receipt are reused without claiming another visual or
payload audit. [Original study](https://doi.org/10.1038/s41467-021-26271-2).
Exact bytes, hashes, source locators and completion receipt are in
`literature/cross_domain_20261016/v008_relative_moment_feasibility/replication/`.

COMPLETE_STOPPED after the pinned receipt. All writes stay inside this delegated
v008 scope; v001-v007, common indexes, canonical records and Git are untouched.
