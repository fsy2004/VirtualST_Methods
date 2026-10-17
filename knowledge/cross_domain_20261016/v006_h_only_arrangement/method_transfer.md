# H-only arrangement: the closest second-order transfer and necessary controls

2026-10-17. Finite source/mathematics audit for the completed, conditional
`h_only_next_construction_v003` proposal. No scientific data, current adaptive
outcome, model, fitted array or weights were read. No implementation/run/mainline
is selected. Known foundations remain constructive starting points.

## New primary source and actual depth

Hessellund, Xu, Guan and Waagepetersen, [Second-Order Semi-Parametric Inference
for Multivariate Log Gaussian Cox Processes](https://doi.org/10.1111/rssc.12530),
JRSS Series C71(1):244-268, published21January2022. The original
[arXiv2012.02155v2](https://arxiv.org/abs/2012.02155v2), revised3January2022,
was acquired (8,551,234B; actual27pages) and fully extracted; its abstract-page
comment about32pages was not treated as the actual file page count. Root read
Sections2-3.1,3.3-3.4 and6, and viewed original PDFpp5-6. Formal publisher HTML
was inspected for identity and matching core equations. Full simulations,
clinical results, supplements and author software were not independently read/
run. The preprint and publication are one lineage. Three targeted queries chose
this single new deep source; no exhaustive novelty assertion follows.

The paper separates first-order intensity from second-order cross intensity.
It specifies a shared unmodeled spatial factor, correlated log-Gaussian latent
fields, and conditional type-pair probabilities. Eqs4-7 and Section3 show a
practical route to fit dependence without estimating that common factor. Its
coherence, nuisance cancellation and conditional composite likelihood are prior
foundations. Its own conclusion leaves confidence bands/asymptotic inference
unresolved; none is imported here.

## What transfers, and one essential non-transfer

Write location as x,y and gene/type as g,h. The source has

```
rho_gh(x,y)=rho0(x)*rho0(y)*f_g(x)*f_h(y)*g_gh(||x-y||),
p_gh(x,y)=rho_gh(x,y)/sum_kl rho_kl(x,y).
```

The unknown common spatial factor cancels in p. Restricting the compared marks
to the unordered pair {g,h}, with the two possible orientations, gives the
derived binary ratio

```
p_orientation=rho_gh(x,y)/(rho_gh(x,y)+rho_hg(x,y)).
```

This is a close direct-transfer template for comparing two molecular arrangements.
The restriction and native-count weighting below are our deductions, not an
algorithm attributed to the paper. The source's first-order f is fitted in a
two-step procedure; it is not a pretrained H-only neural estimator for an unseen
patient. A common-background cancellation is not proof of arbitrary assay
correction, causal interactions or patient transport.

**Crucial computation:** in the source's stationary/isotropic LGCP,
`g_gh(r)=g_hg(r)` because the cross term is a symmetric loading product. Thus

```
log[rho_gh(x,y)/rho_hg(x,y)]
    =log f_g(x)+log f_h(y)-log f_h(x)-log f_g(y).
```

Its correlated field can be useful for PCFs while contributing exactly zero
extra term to THIS orientation target. Therefore a generic stationary LGCP
module alone is not the proposed changed capability. The v003 H-dependent
loadings u_ig yield
`K_ij*(u_ig' u_jh-u_ih' u_jg)`, which need not cancel. That nonstationary,
cross-location/type structure and its cross-field predictive benefit must be
tested. If u_ig becomes a gene-only constant vector, the dependence term
cancels even when covariance is nonzero. This is a precise losing control and
an implementation identity, not a reason to reject useful known-route work.

## Native counts and the precise score

The proposed observations are A=Y_ig*Y_jh and B=Y_ih*Y_jg at distinct native
supports and genes. Under the separately declared separable measurement
operator, their expectations are C*M+ and C*M-. The empirical loss

`A*softplus(-T)+B*softplus(T)`

has expected gradient `(E[A]+E[B])*sigmoid(T)-E[A]`, targeting the ratio of
conditional second moments. This is the already supplied v003 derivation,
reconciled with the conditional type-pair foundation. Count products share
measurements and are not independent binomial trials. No literal binomial
distribution or point-process consistency theorem is inferred from the logistic
appearance. E[A/(A+B)], the sign probability Pr(A>B), the ratio of first moments,
and a ratio of second moments are different targets.

Actual Visium observations aggregate finite supports. If one instead starts
from a continuous molecular point process, its cross moment is a double integral
over both support areas; the ratio of those integrals is generally not the ratio
of their center-point intensities. The discrete R_ig definition can directly
model the native-support intensity without claiming that continuum equivalence.
Common support/gene efficiencies must factor outside the relevant expectations;
random capture correlated with R or gene-by-location efficiencies can defeat it.
No gene values or assay-calibration data were inspected in this audit.

Zero products remain zero-information contributions. Unit normalization by A+B,
RNA-dependent quartet selection, pseudocounts or outcome clipping changes the
expected-score target. Source/section weights do not remove the empirical
product-mass weighting or give finite misspecified parameters capture invariance.
These limits were already explicit in v003 and are retained.

## Same-information controls that change the inference

All controls receive identical legal H, native graph, gene catalogue, fitting
boundaries and quartet eligibility. They are scored on the SAME arrangement
target, with predictions sealed before held RNA. This audit does not create an
additional mandatory large benchmark or tune a baseline menu.

| Control | Role and exact comparison boundary |
|---|---|
| Shared-neural row+section-gene PPML mean model | A strong first-moment learner; only fitting-source nuisance effects, H-only double contrasts at deployment. Ordinary NB dispersion does not invalidate a correctly specified mean score. The hub owns the current exact PPML implementation seam. |
| Same encoder, u=0 mean-only product score | Isolates the changed dependent moment family from changing the training loss. A stationary gene-only loading LGCP yields the same zero dependence contrast. |
| Antisymmetrized shared direct pair network, same product score | Tests whether field coherence helps over a flexible direct query with the same observations/capacity opportunity. It can win. |
| Same coherent field, raw second-moment PPML with shared nuisance amplitudes | Tests per-quartet mass profiling against retaining lawful shared mass structure. Exact nuisance optimization/gauge must be specified; this note does not silently invent a runnable control. |
| Existing count-law H-only cross-moment readout | Tests task-directed fitting against a generative count-law approach; any refit and preparation must be charged, without reading/reusing current fitted states here. |

The earlier `literature/mechanism_n1_b06.md` already supplied compatible double
contrasts, independent-Poisson fixed-margin conditioning and its geometric-NB
counterexample. Those ideas are not new. V003 deliberately changes the target
to a dependent cross-moment ratio and retains shared hidden state. NCE, the
2005/2006 PPML paper,2019 multivariate LGCP and Fog are recorded as prior
critical-author readings, not upgraded to independent root full-paper reads.
This bounded packet adds the closer2022 conditional-second-order foundation.

### Reused VirtualST joint-law audit: an actionable readout change

The frozen v002 comparator contract and relevant STFlow/PSSD note sections were
reused, without upgrading their original-paper depth or editing those packets.
STFlow's ICML2025 source audit (commit880c2ee...) identifies generated molecular
state exchange between spots, so it can support a spatially coupled generator
comparison. For joint draws X^(s), the current target requires

`Mplus_hat=mean_s X_ig^(s)*X_jh^(s)` and
`Mminus_hat=mean_s X_ih^(s)*X_jg^(s)`, followed by their ratio/propensity.

Neither multiplying separate draw means nor averaging each draw's arrangement
ratio estimates this target in general. The existing count-tree control can use
its analytic moments; a generator comparison charges complete joint draws and
their Monte Carlo error separately from patient uncertainty. A real STFlow
adaptation still has its documented interface, selection, units and unresolved
software-license requirements; this task does not claim it is ready to run.

PSSD's audited default row-independent flow (formal2026 source, code c25e7ce...)
factorizes cross-support moments conditional on H, so it is a potentially strong
mean-map control rather than a new cross-support dependence control. Its original
total-normalized log1p units cannot silently become raw-count moments. Even a
dimensionless ratio of expected products is not generally invariant to random,
RNA-derived row-total normalization: both realized channels get the same random
weight, which can change their ratio AFTER expectation. Fixed separable factors
cancel; endogenous normalization is a different observation operator. This
deduction directly constrains fair reuse of both generative and point-map outputs.

## Decision implications and smallest useful evidence

A nonzero latent u, low training loss or a within-slide count cycle does not
establish the new capability. A single positive observed table has an exact
product-cycle identity; a population nonzero cycle needs independent fields or
defensible pooling. The source's random pair-fold model selection is not a
patient-independent evaluation recipe for our task. Keep patient/study grouping,
all aliases and technical dependence explicit. Sparse products can make a
correctly specified mean model substantially more efficient, as v003 already
derives; no count threshold or post hoc exclusion is proposed here.

The useful minimum is a held-field advantage over the strongest legal mean and
direct-pair controls on a prespecified arrangement operation, with source/patient
units and original native support. Data feasibility and byte/license/encoder
gaps are separately recorded in `hest_resources.md`. Metadata feasibility does
not select the clinical gene pair, approve an acquisition, validate capture
separability or prove that changing the scientific output meets the user's goal.
