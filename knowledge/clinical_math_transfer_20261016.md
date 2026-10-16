# Clinical structure and conditional-distribution learning: constructive transfer

2026-10-16. Root selected primary reading and a project derivation, not a real
analysis or treatment recommendation. Source observations and access failures
are in literature/paradigm_learning_20261016/clinical_math_sources.jsonl.

## Clinical use changes what a useful prediction preserves

Original OSCC work (Arora et al., Nature Communications2023,
doi:10.1038/s41467-023-40271-4) studies tumour-core/leading-edge expression,
neighbouring cell composition and interactions. Selected abstract/results and
source Methods passages were inspected; no independent clinical reproduction.
The relevant lesson is that a useful spatial output includes coordinated
regional molecular organization. Its authors' prognostic and in-silico drug
findings are not clinical validation of a new VirtualST predictor.

The CRC boundary study (doi:10.1038/s41467-024-54710-3) similarly motivates
preserving tumour/stroma-boundary organization. Initial publisher text/search
results were accessible, but the PDF request returned a3038-byte HTML access
response. Keep it as an access-failure payload, not a downloaded/read paper.
The Cell2026 AI-predicted-ST paper (doi:10.1016/j.cell.2026.04.023) already exists
in project metadata. DOI redirection, PMC captcha and EuropePMC fulltext500
prevented a new original-body read here. Its clinical performance must not be
adopted from metadata. These sources motivate research questions, not a changed
patient-treatment endpoint or newly available clinical cohort.

Constructive implication: define a model whose fitting shares evidence across
genes and tissue contexts, then retain joint regional patterns as explicit
queries. An image model that gets the same separate means right can still
represent coordinated programs poorly. Whether this matters for useful accuracy
or paired-data efficiency requires a matched comparison. The clinical question
guides the learned object; it does not justify attaching a new risk score.

## Mathematical reading that changes the design

Hu, Zou and Nan, arXiv2609.01842v1,2026-09-01, *Conditional Distribution
Estimation Given Functional Covariates Using Deep Operator Networks*: downloaded
the original PDF (2,845,414bytes,sha256
78599aee7b0f6a82c85ecc6560a121d95544e4907e1c2610ff9f08cb624b9643)
under its arXiv private-reading terms. Read selected original pp2-4/Eq1-6,
architecture and Table1 comparisons through HTML; full application/proofs not
systematically read. The model predicts a continuous response hazard via
branch/trunk networks, then integrates it to a CDF. A valid conditional law
follows from the positive hazard construction; basis width is not a claim of
cellular/molecular identifiability.

Their continuous hazard likelihood does not transfer literally to nonnegative
integer RNA counts. Their comparison reports similar mean-MSE values even when
conditional-distribution estimation improves. Consequently a richer law should
not be presented as a proven mean-accuracy gain. For our setting, choose a
normalized discrete-count circuit and make its cross-gene inference participate
in training; a distribution wrapper around an unchanged mean is insufficient.

## Root constructive derivation, to reconcile with the independent designer

Consider an H-only prior over a section-level latent state z and spot-level
states l. For each image-derived spot representation h_i, use

```
p(Y_observed | H) = sum_z pi_z(H_section)
  product_i [sum_l w_zl(h_i,H_section)
                   product_{g observed at i} Pois(Y_ig; mu_zlig(H))].
```

This is a normalized hierarchical mixture of count distributions. Unobserved
genes contribute1; no NaN is evaluated and observed zeros retain probability
mass. Variable spot count is supported by a product plate. At deployment,
H-only means are sum_z,l pi_z*w_zl*mu_zlig. A single finite sum/product message
pass also gives exact model marginals and rectangular count-event queries.
This supplies a joint object and a learning mechanism; it is not new mixture
theory and does not assert a gene-regulatory causal network.

Training uses whole-section count likelihood. Reverse sum/product messages
give posterior r_z and r_zli from fitting counts. Gate-logit derivatives are
prior-minus-posterior; log-mean derivatives are posterior-weighted(mu-Y).
Thus observed genes change responsibilities, and their shared contexts affect
learning for other genes/panels. Deploying that RNA posterior on a new H-only
section would violate the primary task; deployment uses the image prior.

The important next improvement could be a structured gene/region circuit with
shared programs rather than a flat image-conditioned Poisson mixture. Keep a
same-parameter mean-risk control. Do not automatically combine this alternative
with source-regret/nuclear learning or the earlier gamma-Cox/support model.
The independent designer's completed proposal and active PLAN govern which
object is selected for implementation; this section records a constructive
derivation, not an established final architecture or scientific result.
