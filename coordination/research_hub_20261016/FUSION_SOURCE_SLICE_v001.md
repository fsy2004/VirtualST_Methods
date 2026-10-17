# Fused native-count learner: new source slice

2026-10-17 / D234 user authorizes proceeding with the selective A/B/C/D fusion,
using the existing supplied server and more primary literature/theory. This is a
development direction, not final scientific confirmation or a publication claim.
Sole repository C:/Users/fsy/Desktop/VirtualST_Methods; hub V011 owns canonical
records, integration, exact prospective cards, remote transport/release and Git.

## Disjoint ownership

METHOD V013 01a14978-b8c1-7513-8c37-ab17b11bbfd4 owns ONLY four NEW prefixes:
src/virtualst/fused_native_v001/; tests/fused_native_v001/;
knowledge/method_construction_20261016/fused_native_v001/;
work/method_construction_20261016/fused_native_v001/.
No edits to old packages/results/cards, canonical records, common indexes or Git.
Source/constructed checks only at this scope; hub integrates actual data/server run.

LITERATURE V003 owns only new v012_fusion subdirectories under its existing
literature/cross_domain_20261016, knowledge/cross_domain_20261016 and ignored work
scope. Critical theory helper owns only knowledge/research_hub_20261016/
fusion_theory_v001.md and fusion_theory_v001.json. These are independent scopes.

## Required integrated object

Reference: knowledge/research_hub_20261016/abcd_fusion_construction_v001.md.
Implement a Torch-native small learner consuming actual atomic H-derived features
h[J,D], nonnegative sparse support operator W[N,J], count targets Y[N,G], observed
mask and conservatively grouped case/patient IDs. Inputs can have gradients; do not
detach the query image features. Existing actual image encoders can supply h later.
An initial frozen-backbone micro is explicitly narrower than full pixel adaptation.

Provide the following stable conceptual API, with exact concrete signatures agreed
in METHOD's INTERFACES_v001.md before root integration:

- AtomicCase(case_id, patient_id, features, row, col, weight, n_supports,
  targets=None, observed=None, support_ids=...): strict ID/shape/device/finite
  checks, zeros distinct from missing, nonnegative W, no empty observed support.
- ReferenceBank.from_cases(cases, gene_ids): fitting-only identities, atom-to-support
  image keys and dimensionless molecular values using fit-only gene transforms;
  query own patient excluded at all training-reference accesses. No incompatible
  raw count averaging. Current key projections are computed from saved base keys,
  not silently reused after parameter changes. Stable identity/panel/state metadata.
- FusionModel(input_dim,gene_ids,hidden,shared_rank,latent_dim,seed,...): shared mean,
  shrinkable gene residual, optional learned reference correction and scalar/group
  gate; ALL reference effects in mean and L share the explicit enabled/disabled
  state. A missing bank/disabled reference returns exact no-reference computation.
- fields(case,bank,exclude_patient=...,reference_enabled=...): m[J,G]>0 and
  L[J,G,q]. L is bounded to keep exponential moments finite and stable. h-only
  branches never use targets, posterior states or target RNA-derived quantities.
- predict_mean: W*m, no sampling, RNA or posterior required. sample_counts is
  separate and explicitly model-generated. No cell/physical fine truth assertion.
- Per-training-case diagonal Gaussian variational q with optimized location/logsd,
  stored separately from the deployment state. A training-only amortized teacher
  is unnecessary for the first finite implementation. No posterior at prediction.

Use positive normalized-lognormal intensity
lambda_jg=m_jg*exp(L_jg*z-.5||L_jg||^2), z~N(0,I_q), conditional Poisson native
counts. Hence model E[Y|H,R]=W*m. Mean raw-MSE is a direct training term, joint
likelihood is auxiliary; no mean benefit follows from that model identity alone.

## Analytic joint bound to implement after theory confirmation

For q=N(a,diag(s^2)), define
log_rate_geometric_ig=logsumexp_j[log W_ij+log m_jg+L_jg*a-.5||L_jg||^2],
rate_q_ig=sum_j W_ij*m_jg*exp(L_jg*a+.5 sum_k L_jgk^2*s_k^2-.5||L_jg||^2).
Jensen/allocation yields lower log-likelihood bound
sum_observed[Y_ig*log_rate_geometric_ig-rate_q_ig-lgamma(Y_ig+1)] minus
.5 sum_k[a_k^2+s_k^2-1-log(s_k^2)]. Theory helper checks this derivation.
Treat gamma-scaled negative bound as auxiliary, not an exact marginal likelihood
or exact ELBO without qualification. No Monte Carlo is needed for this bound.
No independent factors for duplicate/multiscale aggregates of the same counts.

Fit with patient-equal native MSE + gamma*negative_joint_bound + bounded declared
penalties on gene residual/reference contribution/image adapter/loadings.
Implement optimizer gradients, patient-equal masks and separate actual optimizer
attempt/executed/committed counts with latest finite state on a cap. Ordinary AdamW
is sufficient; no old special GGN solver required. Costs include inner/final fits.

## D training rule and persistence

Implement a bounded patient-grouped selection wrapper over a small explicit list
of controls, with each inner fitting boundary rebuilding reference bank and any
learned normalization/panel/teacher. Evaluate inner held patients using only H
features, legal W, inner fitted bank and saved state; their Y only enters scoring.
Exclude query's full patient/alias group from training bank. Reference dropout
must train the exact fallback. Final refit uses selected controls and all fitting
patients; save one fixed final bank. This is adaptive development, not confirmation.
Constructed checks may use fixed gene panels to avoid fake fold-learning claims;
provide the boundary contract needed for a real panel-building callback.

Export a NEW safe H-only model+bank format; loading/predicting cannot require
targets, q, optimizer, old unsafe class views or hidden global state. Include exact
gene/support/base-feature identity and source/config ancestry; no credentials.
Use explicit constructed dataclasses/fixtures, not scientific payloads.

## Necessary bounded verification and completion

Check support aggregation; positivity/missing vs zero; exact mean identity against
analytic moment/constructed finite integration; lowrank covariance identity on a
tiny example; finite differences/autograd for mean and joint bound; L=0 bound
reduction; q=prior and masked/empty corner cases; reference patient exclusion and
exact whole-path disable; no RNA/variational-state access at inference; saved state
reload on NEW H input; nested reference/preprocessing fit identities; truthful
selection/final-fit counters; and one end-to-end invented fitting/selection/export/
new-input-prediction roundtrip. Keep these computational, not scientific evidence.
Use available runtimes only, no installs, old test-suite replay or server activity.
Return completion pins, actual checks/results/time, scope and COMPLETE_STOPPED.
Root will inspect changed behavior and independently verify a literal roundtrip;
no repetitive audit ladder. Send concrete mathematical/interface issues promptly.
