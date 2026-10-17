# Overall method direction for discussion

2026-10-17 / D230. Latest user choice: discuss overall direction before arranging
further experiments. This document selects no final mainline, source slice,
configuration, data acquisition or experiment. Root synthesis incorporates the
COMPLETE_STOPPED read-only gpt-6-astra/ultra conceptual helper. Requested model
settings do not independently attest the hidden runtime.

## Evidence that motivates the question

Actual results: native_micro_actual_result_v010.json and
native_micro_v002_actual_result_v010.json in this directory. The original fixed
primary failed (-68.6147%); the repaired fixed primary met its screen (+45.1366%).
The planned BP contrasts are +30.4238% and +40.0471%, respectively. All findings
remain adaptive, sampled-support, one-cohort evidence on the same8 HER2ST cases.

The old four-step BP mean raw MSE.4025114 remains below repaired observed.5320884
in all four held cases. First four BP working objectives match exactly across
versions; the changed cache/commit scheduling permits more work inside the same
arm cap. Further updates reduce the working objective but held raw MSE worsens.
Raw fitting MSE was not computed. Overfitting, mismatch of finite-family score
projection and raw-MSE evaluation, and other generalization effects are hypotheses,
not identified causes. Observed-over-BP mean gain7.6380%/median1.7421% is heterogeneous.
The whole45.14% primary pipeline gain cannot be credited to the solver alone.

The main research question remains H&E-to-native expected observed captured counts.
Internal profiles are not identified biological states; pitch-square support is a
declared computational convention. No fine/cell truth or independent confirmation
has been established. The repair is useful engineering evidence, with substantive
method utility still requiring stronger attribution and transferable benefit.

## Direction A: learn shared structure and adaptation by patient predictive risk

Proposed useful outcome: higher expression-prediction accuracy on new patients
with fewer paired ST training patients. Keep local/context image tokens and native
aggregation. Relax the hard finite profile cone using a shared component plus a
shrinkable gene residual:

    mu_ig = sum_j A_ij softplus(B_g^T u_theta(H)_j + r_theta,g(H)_j).

B and u represent reusable molecular/image structure; r permits gene-specific
departures. This is a predictive factorization, without cell-state interpretation.
The residual and selected image adapter groups receive separate shrinkage. Their
strengths are low-dimensional shared parameters rather than a large new network.

Training algorithm proposed for discussion:

1. Define the panel and legal preprocessing inside each fitting boundary. Form
   development partitions by conservatively resolved patient/source groups.
2. For fixed shrinkage parameters alpha, fit the shared representation, residual
   and limited image adapters on inner training patients using the declared native
   count working score plus group penalties. Preserve zeros/missing distinction.
3. On other training patients, evaluate native raw-MSE predictive risk and learn
   a small set of shrinkage/initialization parameters across these inner splits.
   Their RNA is training information. No deployment-patient RNA is used.
4. Fix the learned rule and refit on all fitting patients. Save encoder/adapters,
   shared decoder, residual, shrinkage values, panel, transforms and support rules.
5. New-patient deployment uses H&E, lawful geometry and saved state only. It does
   not fine-tune using target RNA, observed depth or RNA-derived labels.

The hypothesized mechanism is selective freedom: image/molecular directions that
repeat across patients may adapt, while weakly supported directions share/shrink.
This addresses both sparse labels and rigid structural bias. Patient-level early
stopping, straightforward adapted unrestricted MIL and ordinary regularized models
are substantive alternatives that could fully explain the benefit. They must be
kept as meaningful comparisons if this direction is later selected.

Risk: very few independent patients cannot support flexible outer learning. The
current four fitting cases do not justify a large meta-model or population claim.
A substantial improvement of a known route is eligible; neither the factorization
nor bilevel learning alone establishes novelty or utility.

Foundation: MAML (Finn et al., ICML2017),
https://proceedings.mlr.press/v70/finn17a.html, abstract verified2026-10-17. MAML
learns parameters for fast adaptation using labeled data from a new task. Here
the proposed outer/inner construction must be confined to training patients;
deployment has no RNA adaptation. The page abstract is not a proof of this transfer.
Task-specific iSTAR/HyperST mechanisms and reading depths are preserved in
knowledge/cross_domain_20261016/v011_native_micro/methods_mechanisms.md and the
versioned source records. No new exhaustive literature or novelty search is claimed.

## Direction B: assay/source-conditioned observation model

Proposed useful outcome: comparable native-count predictions under declared
measurement conditions across sources. A possible complete model is:

    Y_sig ~ NB(e_si c_sg [A_s lambda_theta(H)]_ig, phi_g)
    predicted_mu_sig = E[e_si c_sg | H, lawful protocol, saved training state]
                       [A_s lambda_theta(H)]_ig.

Training would fit image-conditioned structure, source-dependent scale and
dispersion using paired counts and actual protocol/source information, with an
explicit scale convention. Save all observation-layer parameters with the image
model. At deployment, predict or marginalize unobserved measurement variation;
never substitute target RNA totals. Any protocol input must be lawful, declared
and matched in comparisons; current H-only geometry contract cannot silently gain
extra information. Unknown-source handling must be specified before implementation.

Source and disease-composition confounding can prevent a meaningful decomposition.
Without calibration, arbitrary capture scale on a novel platform is not recoverable
from H&E. Internal reference scale is not absolute molecular abundance. This route
therefore needs actual multi-source measurement information and a distinct utility
claim; current one-cohort evidence cannot establish it.

Foundation: scVI (Lopez et al., Nature Methods2018),
https://pmc.ncbi.nlm.nih.gov/articles/PMC6289068/. Conceptual helper reports reading
the original model definition; root PMC access encountered a browser challenge.
Root separately verified the original Nature Methods abstract at
https://www.nature.com/articles/s41592-018-0229-2 on2026-10-17, which explicitly
describes modeling observed expression while accounting for batch and sensitivity.
This is bounded source use, not a fresh full-paper audit. scVI's target-RNA latent
inference is unavailable to our H&E-only deployment; direct reuse is insufficient.

## Recommendation for discussion

Direction A is better connected to the current learning trajectory and public
paired-data setting. Direction B is a different main problem if cross-source
measurement transfer is the user's first priority. Neither should become another
open-ended optimizer/configuration queue. First agree on the intended useful
capability, then complete its mechanism and experimental design. The user retains
the final scientific direction; no next experiment has been queued.
