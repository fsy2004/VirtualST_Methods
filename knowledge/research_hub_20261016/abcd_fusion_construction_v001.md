# One coherent A/B/C/D fusion with explicit scope choices

2026-10-17 / HUB011 / D233 conceptual construction. User asks whether the four
directions can be combined with tradeoffs. This develops that fusion without
selecting a final scientific mainline or releasing code, data acquisition, a
configuration or an experiment. Parent: direction_options_v002.md. Its adverse
history and two actual native-micro results remain unchanged.

## Core problem and roles

Useful target: improve expected observed native-count prediction on new patients
with limited paired ST, using H&E, declared geometry and saved fitting state only.
A joint law may supply a separately evaluated distributional capability. Joint
samples do not create information unavailable from H&E or guarantee better MSE.

- A defines the conditional mean plus correlated count-generating model.
- B initially supplies a fixed, declared same-protocol observation operator W.
  It is essential task structure, not an independent novelty claim. Learning
  cross-assay capture kernels and arbitrary physical super-resolution is deferred.
- C supplies an optional fitting-only molecular embedding prior/correction.
  Every reference-dependent branch has a genuine zero-reference path.
- D selects a few sharing, residual, adapter and joint-loss strengths by prediction
  risk on other fitting patients. It is the training rule, not another inference net.

Retain existing lawful input/persistence, unique-atom support aggregation and bounded
image-streaming ideas where compatible. The old finite profile cone, specialized
observed GGN solver, expensive diffusion schedules and new platform calibration are
not mandatory components. No old source or result is changed by this construction.

## Mean, reference and stochastic model

Let h_j=E_delta(H)_j retain local/context image information. W_ij is the fixed
nonnegative mapping from declared computational atoms to observed native supports.
Without verified capture geometry, use the existing declared image-bag convention;
do not describe it as an identified physical molecular field.

For fitting-only bank R, let u_j=Retrieve(h_j,R) be a molecular EMBEDDING or
composition summary. Do not directly average raw counts from incompatible supports,
areas or assays. The native count scale is learned by the image-conditioned decoder
from fitting RNA. A fixed training-only normalized reference representation is an
auxiliary input; it is not inverted using the deployment patient's RNA library size.

One mean and covariance-loading construction is

    m_jg = softplus(b_g(h_j) + r_g(h_j) + eta_jg(H,R)*c_g(h_j,u_j))
    L_jg = L0_jg(H) + eta_jg(H,R)*L1_jg(H,R).

b includes shared gene structure; r is a shrinkable gene-specific exception.
c and L1 contain ALL reference-conditioned paths. Missing/disabled R forces eta=0,
with no remaining R input in b,r,L0 or the gate's disabled value. Reference dropout
trains that exact path. Eta is a learned predictor of usefulness, not a calibrated
OOD certificate. Gate magnitude alone does not measure contribution, because c can
rescale; constrain/penalize the reference contribution and assess the actual output.

For each slide, use a small shared latent Z~N(0,I_q) and loadings with q columns:

    lambda_jg = m_jg * exp(L_jg Z - .5*||L_jg||^2)
    E[lambda_jg | H,R] = m_jg
    E[Y_ig | H,R] = sum_j W_ij*m_jg.

The equality follows from the Gaussian exponential moment under this model.
m,L,eta,W are independent of the realized draw Z and query RNA. This is a model
identity, not a measured property of true counts, a new theorem, or proof of utility.
A shared low-dimensional spatial basis for L avoids a resident (atoms*genes)^2
covariance. Physical cell states and biological-versus-technical variation remain
unidentified. No interpretation of a sampled fine map as actual measured fine truth.

A minimal working count law is conditional Poisson with mean W*lambda on the
original measured supports. This Poisson-lognormal family already introduces
overdispersion and dependence; adding a second flexible noise mechanism immediately
would complicate attribution. Its adequacy remains an empirical modeling question.
Use only legal observed entries, retaining zeros versus missing distinctions.
Do not multiply likelihood factors as independent observations for repeated or
overlapping aggregations of the SAME original RNA counts. Such derived supports
are consistency constraints or a declared dependent/composite score, not new data.

## Unified training rule

Use patient/source groups as outer independent units, with conservative aliases.
For low-dimensional controls alpha, propose the inner objective

    J_train = mean_patient MSE(Y, W*m)
              + gamma * [-E_q log p(Y | W*lambda) + KL(q || N(0,I))]
              + Omega_alpha(shared/residual/adapter/reference/loadings).

q_psi(Z|H,Y,R) is a training-only variational posterior. The mean MSE uses W*m
computed solely by the deployment path, not posterior teacher latents. The native
raw-MSE term corresponds to the proposed predictive target; the count-law term is
auxiliary, and its likelihood gain is not substituted for predictive improvement.
Alpha contains only a few shared shrinkage weights, image-adapter regularization
and gamma, rather than a per-patient or per-gene meta-network. Zero reference or
joint-loss strength is allowed when the corresponding branch has no useful effect.

The outer objective is average predictive raw MSE on OTHER FITTING patient groups
after the inner fit. Their RNA is training information used for rule selection,
not deployment input. A finite implementation may use bounded low-dimensional
selection or a justified approximate bilevel update; no optimizer/equivalence,
budget or numerical hyperparameters are fixed by this conceptual record.

Training sequence:

1. Inside every fitting boundary, fit the panel, learned preprocessing, molecular
   teacher/embedding and bank using only its permitted training patients. The outer
   validation patient's RNA never enters them. Never construct one full-data bank
   and reuse it as if it were nested. Fit a final common coordinate system afterward.
2. During inner training queries, exclude the entire query patient/source alias
   group from its reference bank, not merely the current spot. Train both reference
   and reference-dropped paths. The posterior q can use that query's training RNA,
   but no information from q may enter the mean/retrieval deployment branch.
3. Fit the shared encoder/mean and joint branch under the inner objective. For a
   small first construction, use a soft finite prototype bank with current key
   projections recomputed or explicitly refreshed after parameter changes. A
   stale learned retrieval index is not a valid current-parameter computation.
4. Select only the small control set by other-fitting-patient predictive risk.
   Compute those predictions without validation RNA/teacher input. Any repeated
   outer reuse remains adaptive method development, not independent confirmation.
5. Freeze the selected rule and rebuild/final-fit teacher, bank and model on all
   fitting patients. Persist encoder, mean, optional loadings, gate/correction,
   final fixed bank, panel/transforms and support convention. The final bank may
   contain all fitting patients, while deployment query patients remain excluded.

Deployment: H&E/declared geometry -> image features -> optional fixed-bank embedding
-> gated positive mean/loadings -> W*m. This point output requires no stochastic
sampling and no RNA encoder, target depth, target fine-tuning or RNA-derived label.
If a joint distribution is later supported, sample Z and the count observation
separately. Missing reference sets eta=0; distribution claims require their own
adequate evaluation and do not follow from a good mean score.

## Take, defer and remove

TAKE: A's explicit mean/joint separation; B's native observation/support mapping;
D's low-dimensional patient-risk capacity control; a true H-only mean branch.
OPTIONAL: C's gated fitting-only reference corrections and a cheap low-rank joint
branch. They remain connected through the same mean, representation and risk rule.
DEFER: cross-assay capture learning, arbitrary-resolution claims, large external
reference banks/foundation-model pretraining, flexible deep flow/diffusion sampling,
and distributional utility claims beyond what evidence will eventually support.
REMOVE: raw-count mixing across incompatible sources/supports, query-RNA scale
calibration, un-gated reference residuals, target-RNA posterior means at deployment,
and duplicated pseudo-independent multiscale supervision.

A targeted algebra correction to v002: its C sketch had w*t+d(H,R), so w=0 alone
did NOT remove reference dependence through d. This v001 fusion gates every
reference route, including L1. The parent dated sketch is retained for provenance.

## Essential scientific distinction and future informative comparisons

The proposed central hypothesis is that matched observed-count supervision,
selective reference sharing and joint structure can improve learning across patients
when paired labels are scarce. All three effects are unknown. A low-dimensional
patient-risk rule must not simply memorize a tiny cohort. A generative branch can
learn H-invisible variation and add no point-prediction benefit. A missing molecular
state in the bank can require fallback; gate reliability is an empirical question.

Useful comparisons for eventual mechanism attribution are the same image mean
decoder without reference/joint loss; the same reference decoder without joint loss;
and the same architecture with ordinary regularization/patient early stopping.
These are conceptual discriminators, not a released arm set, mandatory new primary
gate, experiment/card, patient/panel choice, data request or scientific run.

Primary foundations/read depths remain in direction_options_v002.md and the v011
Methods/history records. No fresh exhaustive novelty audit is claimed. Root worked
the unified math and information flow; /root/macro_algorithm_options requested
gpt-6-astra/ultra returned the complete-gating correction and mean/ELBO/risk formula,
COMPLETE_STOPPED read-only with no scientific execution. Requested routing does not
attest hidden runtime identity. Existing METHODV013/LITV003 roles remain stopped.
