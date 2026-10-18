# Patient-excluded molecular relation induction for native image queries

2026-10-18 / D253-D257 / critical internal construction by
`/root/cmqr_internal_refinement_v003`. Sole repository: VirtualST_Methods.
Requested routing: gpt-6-astra/ultra; this is configuration, not independent
runtime attestation. Status: complete internal alternative, unimplemented and
unmeasured. This record does not replace CMQR, combine it with CCCT, select the
scientific mainline, or release a study. Only this MD and its JSON receipt are owned.

## 1. The substantive change

CMQR teaches an adapted image encoder through gene queries, then lets provisional
gene/group counts alter a subsequent image read. The strong `feedback=False`
control already retains two gene-conditioned image reads and local adaptation.
An extra read, auxiliary group score or small regularizer therefore is not the
missing construction.

The alternative here learns **how a molecular relation demonstrated in one
fitting patient should change image reading in another patient**. Each gene gets
a continuous relation code from that patient's paired morphology and expression
variation. The model uses that code to query the target image. Training excludes
the query patient's demonstrations from its forward context. At deployment,
codes are precomputed, compact fitted state; only the new H&E and lawful geometry
are supplied. No provisional target count conditions an image query, no hard
gene partition is fitted, and no target RNA is supplied.

This is called PMRI below, for patient-excluded molecular relation induction.
It changes the learned object from a fixed coexpression partition plus a
self-conditioned count trajectory to a **shared rule for inducing an image
read operator from molecular demonstrations**. The intended benefit is reuse
of a learnable morphology-to-molecular relation across genes and patients when
patient numbers are small. The benefit is a hypothesis. Genes, supports and
reference/query pairs do not become independent patients.

PMRI is also more expensive than current CMQR in a specific way: it retains
one compressed relation code per fitting patient and gene and evaluates several
conditional reads. This different fitted-state budget is explicit. It is not
the current CMQR deployment artifact or a drop-in implementation request.

## 2. Original learning principles reconstructed before transfer

### 2.1 Closest spatial source: GenAR, then the existing CMQR repair

GenAR changes ordinary multioutput image regression into an identity-conditioned
next-scale gene computation. Its original v1 Methods 3, Algorithm 1 and equations
1-5 use fitting-expression ordering and pooled count targets. The official pinned
code trains with true preceding-scale histories, while predicted argmax embeddings
initialize the next positions. Deployment builds history from generated outputs.
The changed object is a learned conditional computation along the gene axis.
It is not just a larger final head.

The inspected code's final loss is categorical Gaussian-soft-token KL, whereas
v1 describes a Gaussian-NLL CountHead. Thus the mean/count-token distinction and
train/deploy history difference must remain explicit. CMQR has already repaired
those for this task with continuous means, H-only history in both phases and
direct raw-count supervision. It still estimates a fixed gene grouping from few
patients and lets noisy provisional counts steer another image read.

PMRI keeps the useful principle that molecular structure should change the
computation. It changes the source of that conditioning: transferable relations
learned from fitting demonstrations replace the target's own provisional count.
No source author is credited with this specific construction, and no novelty
claim follows from making that change.

Basis: local GenAR v1 Methods text lines 55-82; pinned official
`multiscale_genar.py` lines 376-431, 580-657, 782-905 and 1026-1100.
The latter inference range establishes generated-history input, not a complete
sampling-path audit. Source pins and the inaccessible 2026 journal Methods remain
in the companion receipt and earlier source packet.
Original links: [GenAR v1 Methods](https://arxiv.org/html/2510.04315v1)
and [official code at 15ed1370](https://github.com/oyjr/genar/blob/15ed137010f97dcfc3a203ea924562125a52629d/src/model/genar/multiscale_genar.py).

### 2.2 The missing learning principle: Conditional Neural Processes

Garnelo et al.'s original CNP Methods 2.2-2.3 replaces a predictor for one fixed
function with a shared conditional predictor. It embeds observed input/output
pairs, aggregates them with a permutation-invariant operation, and conditions
predictions at new inputs on that representation. Random context/target subsets
teach this conditioning rule across functions. The paper's training targets can
include context observations. Its regression implementation predicts Gaussian
means and variances; consistency with a single Bayesian process is not guaranteed.

The transferable principle is amortized induction from demonstrations. Here the
task is a gene's native image-response relation; patients supply different
demonstrations of that relation. CNP's ordinary point split is inappropriate for
patient transfer, so we replace it with a patient-disjoint forward-context split,
use native squared mean risk, and induce retained-token queries. We do not import
Gaussian uncertainty or a Bayesian interpretation.

The source's context and targets are observations of the **same sampled
function**. Different patients here can have different biological and capture
functions. The transfer therefore requires a useful shared component of the
image-expression relation, or lawful H features that let the learned rule adapt
that relation, under the admitted population. This is an empirical task-transfer
assumption, not inherited CNP conditional-mean identification. Other patients'
counts cannot reveal a genuinely hidden query-patient function or count scale.

Original primary source, directly read on 2026-10-18: [CNP, ICML 2018,
Methods 2.2-2.3, PDF pp2-3](https://proceedings.mlr.press/v80/garnelo18a/garnelo18a.pdf).
The PDF was read through the web tool; no local source copy, CNP implementation
or experiment was acquired. This was one targeted learning-principle lookup,
not another broad literature search.

### 2.3 What remains inherited and what changes

TRIPLEX's allocation of supervised adaptation to retained local image tokens
with cheaper image context remains a useful foundation. Its paper-era code
lines 113-232 was reread: the target encoder retains 49 tokens and the four
output branches receive direct/consistency losses. PMRI borrows the adaptable
local/context division, not its normalized expression target or consensus loss.
[Pinned paper-era TRIPLEX code](https://github.com/NEXGEM/TRIPLEX/blob/58d4c863c5fe045ea0d07dd3ee50b2cd7584f7cb/models/TRIPLEX.py#L113).
iSTAR's retained-token/support principle is reused through the accepted spatial
packet; its original code was not independently reread in this helper turn.

The I-JEPA, TriDeNT and MultiVI templates were read in full as prior learning;
none is silently added as a new stage. In particular, a count-derived code here
is a conditioning object learned under raw mean risk, not a teacher pseudo-label
claimed to have the correct conditional mean. CCCT remains separate.

## 3. Internal revisions that produced the final mechanism

| Revision | Complete initial idea | Specific losing mechanism | Actual change retained below |
|---|---|---|---|
| R0 | A CNP-style gene task encoder averages paired image/count examples and conditions a token reader; random supports supply context and targets | Same-patient context can reveal a patient's expression intercept; context and query share stain/patient shortcuts, unlike deployment | Demonstration patients and query patient are disjoint in the forward pass; encode centered image-count relations; keep absolute counts in a separate directly supervised path |
| R1 | One centered first-order image-count covariance per patient/gene induces the query | Symmetric nonlinear relations can have zero first-order covariance; averaging heterogeneous codes before a nonlinear reader can erase usable relations | Include explicitly nonlinear image probes; retain patient codes separately through the nonlinear read and average final native means |
| R2 / final PMRI | Shared relation-to-query rule, patient-excluded episode risk, direct adapted path, exact final code compilation and mean-space aggregation | Small P still permits shared-parameter overfit; fitted code noise and unrepresented morphology remain | Define exclusion honestly, retain exact direct fallback, use same-state code compilation, and compare to the same-code non-query predictor; no claim that exclusion solves unknown source shift |

These are mathematical/design revisions performed in this record. They are not
implemented versions or scientific trials. Sections 8-9 give the actual losing
laws, derivations and remaining limitations.

## 4. Target, lawful inputs and patient boundary

For patient p, native support s and gene g, retain the original target

    mu*_g(H_s,Gamma_s) = E_*[Y_sg | H_s,Gamma_s].                 (1)

Y is the observed captured count, including genuinely measured zero; M marks
observed entries. The population star includes the declared patient/source and
support weighting. Absolute molecules, cell truth and arbitrary-resolution
additivity are not implied. Gamma and native support membership use the existing
declared pitch-square convention where physical capture is unresolved.

For any prediction f, define

    R_p(f) = sum_(s,g):M_psg=1 (f_psg-Y_psg)^2 / n_obs,p,
    R(f)   = (1/P) sum_p R_p(f).                                (2)

Missing values are gathered out before arithmetic. The empirical observed-entry
risk is the precise target. Its conditional-mean interpretation requires the
same mask/selection assumptions as CMQR; informative QC does not become harmless.
All case aliases belonging to one patient stay together.

An **actual outer held patient** is absent from all ancestors: panel selection,
initial means/numerical scale, base adaptation, relation statistics, module
training, stopping, saved codes and any reference inventory. Only admissible
H/geometry is presented at its deployment. Any later inner assessment used for
selection must also refit those ancestors in its own fitting partition.

A **training episode query patient q** is different: its demonstration code is
excluded from that episode, but its targets train the shared parameters. The
outer-fitting panel and global training constants can also have used its labels.
This is a training objective, not a cross-fitted estimate or independent
leave-patient-out evaluation. There is no claim that every ancestor of a training
episode excludes q. Calling these episode predictions OOF would be incorrect.

P=1 gives the explicitly defined direct model only. P=2 permits one reference
per training query but offers extremely weak evidence about patient transfer;
the algorithm's existence does not repair that limitation.

## 5. Representation and the deployable molecular operator state

### 5.1 Image path and direct mean path

Use the same lawful image/context inventory and frozen-prefix boundary as CMQR:

    T_s = F_phi(F_0(H_local,s)),
    c_s = C_psi(K_s,Gamma_s),
    h_sg^0 = Read_0(e_g + U_L tbar_s + U_C c_s + U_G geom_s,T_s),
    h_sg^D = Read_D(h_sg^0,T_s),
    ell_sg^D = b_g + w_g^T tbar_s + w_D^T h_sg^D,
    d_sg = softplus(ell_sg^D).                                  (3)

Read is the existing residual attention/feed-forward type of computation, with
attention weights proportional to declared positive token membership times the
exponentiated learned query/key score. Zero-membership tokens are excluded.
Position and support geometry are retained. The latent h^0, not a predicted
count, can initialize further queries. The direct path is an equally adapted,
equal-depth gene-query count predictor, not a deliberately weak pooled head.

### 5.2 A gene's relation to morphology within each fitting patient

A small shared probe reader E_eta produces u_ps from positioned T_ps, lawful
context and geometry. It uses learned image-only queries and has no count input.
Let

    zeta_ps = [u_ps, u_ps elementwise_squared].                  (4)

The explicit square is the minimum repair of the symmetric losing example in
section 8. It is not claimed to span every molecular relation. E_eta itself is
nonlinear and task trained. Probe width and count are finite declared design
parameters; no rank sweep or architecture search is prescribed here.

For gene g in patient p, O_pg is its observed fitting-support set and n_pg its
size. For n_pg >= 2, compute exact finite-set moments

    a_pg = mean_(s in O_pg) zeta_ps,
    v_pg = mean_(s in O_pg) (zeta_ps-a_pg)^2,
    ybar_pg = mean_(s in O_pg) Y_psg,
    C_pg = mean_(s in O_pg) (zeta_ps-a_pg)(Y_psg-ybar_pg).         (5)

Products in v and C are coordinatewise. The denominator is n_pg, defining the
finite algorithm; this is not an unbiased independent-support covariance claim.
With masks, each gene uses its actual observed supports. No missing count is
replaced by zero. These are image-count relations for each gene, not gene-gene
coexpression estimates or inferred biological programs.

Construct the shared relation code

    r_pg = Phi_eta(a_pg,v_pg,asinh(C_pg / c0))
                              - Phi_eta(a_pg,v_pg,0),            (6)

where c0 is the fixed unit constant one in the declared captured-count convention,
not an estimated target-patient library factor. Feature scale is part of E_eta.
The subtraction makes r=0 for zero C even if Phi has a bias or image-only input.
No norm bound on a downstream update is asserted. For n_pg<2, set r_pg=0 and
record unavailable, without evaluating nonexistent covariance arithmetic.
Record n_pg and separate degenerate flags for constant observed counts, zero
image-probe variance and zero centered relation. The count flag uses the actual
observed set's centered count sum of squares; image variance uses v_pg. In exact
arithmetic either constant-count or constant-image case has C=0. A zero relation
can also be a legitimate lack of association, not missingness. These flags are
audit state, not a pretext to substitute zeros for absent entries; numerical
zero tolerances, if later used, belong to the declared precision contract.

The count intercept ybar is used only to form the centered relation and is not
sent to Phi. The image-only a,v let Phi interpret a relation in its morphology
distribution. In particular, different morphology/stain coordinate systems
need not be averaged into one code before they are interpreted. This can still
learn source shortcuts; centering removes one exact nuisance, not all confounding.

The code can represent opposing genes separately: for Y_1=a+b x and Y_2=a-b x,
their signed C values oppose one another, even though the group total is constant.
There is no mandatory positive profile cone, common total or hard membership.
Finite code width and reader capacity remain restrictions.

### 5.3 Induce a read, then aggregate in count-mean space

For a query support s and reference patient p, use

    k_sg,p = h_sg^0 + U_R r_pg,
    Delta_sg,p = w_R^T [Read_R(k_sg,p,T_s)-Read_R(h_sg^0,T_s)],
    f_sg^(p) = softplus(ell_sg^D + Delta_sg,p).                 (7)

The same Read_R and w_R appear in both terms. Hence r=0 gives Delta=0 exactly
and f^(p)=d. Implementations may share/cache the null-code read. Gene embeddings
may enter h^0, while the relation encoder and conditional reader are shared
across genes and patients. Patient IDs are used for exclusion/provenance only;
there is no learned patient-ID embedding.

The conditional reader changes token attention before the native readout. A
parameter-only or output-only conditioning model is a real comparison, not an
equivalent implementation of (7). Neither d, an initial mu nor a group sum is
an input to (4)-(7). Count uncertainty in the target image is therefore not
recycled as a new molecular observation.

During training query patient q uses

    m_qsg = (1/(P-1)) sum_(p != q) f_qsg^(p).                    (8)

At new-patient deployment use

    m_sg = (1/P) sum_(p in fitting patients) f_sg^(p).            (9)

Unavailable r_pg contributes the direct prediction d with the same fixed patient
denominator. Dropping unavailable patients and renormalizing by an outcome-related
subset is not this algorithm. Predictions are nonnegative continuous means.
There is no rounding, cap, generated RNA token or probability-model assertion.

The average is taken **after** each softplus and nonlinear image read. Averaging
codes, logits, attention maps or hidden states first defines a different model.
No nonlinear decoder-of-mean identity is being used. Uniform patient averaging
defines an estimator; it does not by itself make that estimator the true mean.

## 6. Objective, complete fitting updates and the gradient path

Let Theta include phi, psi, E/Phi_eta, gene embeddings, all direct and conditional
readers/readouts. F_0 is frozen. Compute q_g, the patient-equal observed-entry
constant minimizer, and c_global^2, the common patient-equal Y^2 numerical scale,
within the outer fitting boundary exactly as in CMQR. These affect initialization
and objective scale, not the reference-code count intercept in (6).

The complete training objective is

    L_t(Theta) = [R_episode(m_Theta) + beta(t) R(d_Theta)]
                    / c_global^2 + lambda(t) Omega(Theta),     (10)
    R_episode = (1/P) sum_q R_q(m_q from (8)).

Omega uses the same late-image anchor/new-module regularization convention as
the matched adapted direct model. There is no group loss, latent agreement,
RNA reconstruction, count splitting or extra density likelihood. Every target
in both prediction scores is the actual native Y, so no tower identity for a
pseudo-target is required. Squared risk retains the original mean target for an
unrestricted predictor; finite representation, episode conditioning and
regularization can change its fitted projection.

One finite fitting algorithm is:

1. Freeze the actual outer fitting patients, native supports, context inventory,
   panel/order, exact missingness and base-prefix identity. Define finite T,
   rates, precision, gradient clip and regularization before execution. These
   ordinary finite parameters are uninstantiated here; no real card is created.
2. Initialize direct biases from q_g with the same initialization-only positive
   floor as CMQR. Initialize attention/probe/Phi/U_R weights nonzero from a saved
   seed; set w_R=0. The direct model and conditional model therefore start at the
   same native prediction. On enabling w_R, its derivative can be nonzero when
   a relation exists; later gradients can reach Phi/U_R/probes. An all-zero C
   correctly leaves no induced signal. Avoid two permanently zero factors.
3. First ceil(.1T) updates: freeze late image and the relation branch; train the
   direct decoder/context on R(d)/c_global^2 plus its regularization. This is
   scale warmup, not a separately selected frozen representation model.
4. Remaining updates: enable the relation branch and late image adaptation.
   Recompute current T, image probes and all patient/gene moments at the current
   Theta. For each q build all p!=q branches and their mean (8). Optimize (10),
   with beta declining linearly from 1 to 0 by ceil(.7T), then beta=0 through T.
   The final phase optimizes the same episode mean used to teach deployment;
   it does not return to same-patient context or discard the relation mechanism.
5. Use a full patient-equal gradient accumulation before each AdamW update.
   All code ancestors are differentiable: gradients from q's raw count error
   pass through its conditional image read, the other patients' relation codes,
   their probe readers and their adapted image tokens. There is no implicit
   stop-gradient or stale-code approximation. Each loss uses n_obs,q exactly.
   Frozen prefixes alone may be cached. Count all reference and query passes,
   backward/recompute work and discarded updates.
6. Retain the latest complete state at the declared finite stop. Finalize the
   deterministic, stochastic-layer-off prediction state; recompute every r_pg
   with that exact state and the original fitting supports/masks. Export those
   codes and that image/decoder state atomically. Do not export moving-average
   codes from earlier epochs or re-fit a same-patient decoder after the episodes.
   Reserve final code compilation and serialization within the finite total
   budget. The manifest binds code hashes, encoder/decoder hashes and one final
   accepted-state ID. Until that common state commits, no complete deployment
   artifact exists. If compilation cannot finish, return NO_COMPLETE_PREDICTOR
   with the recoverable training checkpoint; do not pair old codes with new
   weights or silently report a direct-only model as completed PMRI.

The basic definition uses deterministic support-preserving transforms and no
dropout in the final code compiler. Any later stochastic augmentation scheme has
to define its own moment estimator; independently cached old augmented codes are
not exact gradients of (10). This is an implementation contract, not a request
to run another constructed check or experiment now.

For memory-limited future implementation, compute moments by streaming sufficient
sums of zeta, zeta^2, Y and zeta*Y with deterministic recomputation for backward.
The derivative of a newly recomputed token must be taken at the same Theta as
the associated means. Gene chunks and reference chunks can be accumulated
without feeding a chunk-local statistic to another gene. A single reference
sample per query optimizes a different loss than the squared loss of their
average; it must not be silently called an unbiased implementation of (10).

Why this is a different learning computation: a count residual on patient q
trains a shared rule for how the paired variation in patient p should steer
local token selection. Ordinary direct ERM learns fixed gene queries; CMQR learns
how an image's own predicted expression steers its next query. These are different
gradient graphs even if a sufficiently large direct network can represent the
eventual frozen mapping. Representation containment is not an argument for
sample-efficiency or for equivalence of the fitting algorithms.

## 7. Saved state and exact H-only deployment

Export base encoder identity/license/hash and frozen-prefix boundary; adapted
late weights; context encoder/inventory rule; support transform/units; panel and
gene order; the complete direct and conditional reader state; **final r_pg**,
reference-patient axis order and availability; initial/statistical constants
needed by the predictor; precision; training configuration/seed; and fitting
patient/support provenance. Reference IDs remain audit metadata, not covariates.

Raw fitting H, per-support Y, ybar_pg, demonstration pairs and a callable RNA
encoder are not required by inference. The predictor loads the compiled r_pg
tensor, not original observations. This is exact for the final equations because
(7)-(9) depend on the demonstrations only through r_pg. It does not claim a
universal sufficient statistic of the biological distribution. The compiler
and training moments may be retained separately for reproducibility, but they
are not loaded into the H-only prediction artifact.

Unlike CMQR's B/c state, r contains learned image-count relations per patient and
gene. This additional fitted-reference information/storage budget must be declared
and matched by the same-code comparison. It is learned entirely from the same
authorized fitting H/RNA as the direct model; it is not a new external modality
or target-patient observation. There is no zero-shot claim for an unseen gene.

Deployment computes (3), all conditional reads for each requested gene, then
(9), once with fixed parameters. Querying a subset of genes needs only those
genes' saved codes and direct paths. No all-gene provisional total is needed.
Retained token/context construction still uses the fixed lawful image inventory.
Changing the query RNA mask cannot affect prediction because no query RNA mask
or RNA payload is an input to the deployable predictor.

For P reference patients, G genes, J tokens, width d and code width r, saved codes
cost O(PGr), and conditional attention costs O(PGJd), in addition to the shared
direct reads and image encoder. Patients can stream through a running sum of
native means; there is no required P-by-G-by-J resident attention tensor. Training
also costs relation-moment construction and its backward through reference
images. This is a finite-patient compute tradeoff, not a measured speed result.

## 8. Analytical losing cases and actual repairs

### 8.1 Patient context leakage is useful for the wrong task

Let Y_psg = A_pg + b_g x_ps, x have zero within-patient mean, and H contain x plus
a stain marker that uniquely tags each fitting patient. Suppose the new patient's
A_pg is unpredictable from lawful H. A random-support CNP can recover A_pg from
that same patient's context counts and achieve near-zero error as support count
grows. Deployed without new-patient RNA, that intercept is unavailable. Increasing
the number of supports does not create information about a new patient's A.

PMRI repairs this direct mismatch twice: the query patient's demonstrations are
absent in (8), and C_pg is invariant to Y_psg -> Y_psg+a for a constant within
patient/gene shift. The direct H predictor learns the ordinary population mean
intercept from its raw objective. The **entire fitted model** is not invariant
to those shifts: q_g, training targets and fitted weights legitimately change.
Only the relation descriptor has the exact intercept-invariance property.

This repair does not identify capture efficiency or erase biological patient
variation. If H predicts an intercept, the direct path can retain it. If the
only transferable signal is between-patient, C may be zero and all branches
reduce exactly to d; the proposed induced mechanism then contributes nothing.

### 8.2 Centered linear relations can erase a real gene signal

Take x in {-1,0,1} with probabilities {1/4,1/2,1/4} and

    Y = a + b(x^2-1/2),        a > |b|/2.

The native mean is nonnegative, Cov(x,Y)=0, but Cov(x^2,Y)=b/4. A relation code
using only x is identically null despite perfect visible information. Adding
more patients or a covariance shrinkage parameter cannot repair that missing
statistic. Equation (4) changes the representation: its square probe carries the
nonzero relation, allowing the query operator to learn this task. The nonlinear
probe reader can learn additional distinctions, but this finite construction
does not claim to be complete for all H-to-Y relations. A direct adapted path
remains necessary when the code is blind.

### 8.3 Pooling the relation codes can lose even when every branch is correct

Let H include x in {-1,1}, a>|b|, two reference codes be r_+=(1,1) and
r_-=(-1,-1), and an admissible nonlinear native predictor be

    f(x;r) = a + b x r_1 r_2.

Both reference-conditioned predictors equal the correct a+b x. Yet decoding
their mean code rbar=0 gives a, with squared error b^2 at either x. This represents
one way a context coordinate and its molecular relation can change sign together.
It is a constructed algebraic law, not evidence that real patients have these
exact codes. A learned encoder might canonicalize such codes, but ordinary mean
pooling does not guarantee that it does.

The retained repair is to keep per-patient conditioning through every nonlinear
read and average native means, as in (8)-(9). For any fixed scalar y and predictions
f_p, the exact identity is

    (mean_p f_p-y)^2 = mean_p (f_p-y)^2 - mean_p (f_p-mean f)^2.  (11)

Thus mean-space aggregation cannot exceed the mean component squared error on
that same entry. It can still be worse than the best component or the direct
model. It is not a Bayesian marginal or a guarantee that its conditional mean is
mu*. Correlated component biases survive averaging.

Changing the reference count from P-1 in training to P at deployment does not
apply a nonlinear decoder to an unseen set size. For fixed Theta/H/codes,

    m_all - m_without_p = (f^(p)-m_without_p)/P.                (12)

This is an algebraic sensitivity statement. It is not a transfer bound or a
claim that a training patient's self-conditioned prediction is permissible.

### 8.4 Remove the provisional-count amplification path, not all errors

Locally, a CMQR-type second stage can behave as

    mu^0 = mu* + delta,        mu^1 = mu* + kappa delta.

For |kappa|>1 a wrong initial count is amplified. Normalizing a group latent
before an unconstrained projection does not bound kappa. CMQR's terminal raw
loss can learn a useful correction, but architecture alone does not prove it.

In PMRI, neither the direct output d nor any initial count enters a query, so
the particular derivative through a provisional-count state is absent. Under
fixed Theta and H, a reference observed count still affects its code through

    d C_pg / d Y_pug = (zeta_pu-a_pg)/n_pg,                     (13)

and then through Phi and one conditional image read. Asinh contributes its
ordinary derivative; it is not a robustness certificate. Code noise, arbitrary
reader Jacobians, an erroneous direct logit and shared parameter overfit can
still produce large errors. The trained-parameter dependence on the full fitting
data is not included in this local fixed-Theta derivative.

### 8.5 A remaining failure that exclusion cannot repair

For a concrete count-scale failure, let x be visible in H, let integers a>|b|,
x in {-1,1}, and let every patient have a hidden S_p in {1,3}, equally likely
and independent of H and all other patients. Set Y_ps=S_p(a+b x_ps). Even exact
other-patient relation codes cannot reveal S_q. The optimal H-only native mean
is 2(a+b x), with conditional irreducible squared error (a+b x)^2. More supports
estimate a fitting patient's S_p accurately but do not identify the new S_q.
PMRI can at best learn the stated population mean; estimating it from finitely
many reference scales can introduce additional error. This is precisely where
the original CNP same-function context assumption fails to transfer. The direct
model can represent that population mean without the conditional branch.

If all observed patients share a stain-expression association that reverses in
the unseen source, every patient-excluded episode can favor the same shortcut.
Neither episodic training, centering, nonlinear probes nor averaging identifies
the unseen relation. Similarly, if the gene's useful variation is absent from
every reference patient, no code can demonstrate it. The lawful alternative is
the complete direct adapted path/comparator; declaring the absent relation zero
and retaining d is the specified computational fallback. No causal invariance
or universally safe selection rule is claimed. Resolving this failure needs
appropriate evidence about the intended deployment population, not another
theorem about code aggregation.

## 9. Comparison to the actual complete alternatives

| Algorithm | What conditions image computation | Fitting computation | Saved molecular state | Main unresolved risk |
|---|---|---|---|---|
| Direct adapted query model | Gene identity and H/context | Direct patient-equal raw-risk training | Gene/prediction weights and ordinary fit preprocessing | Finite supervised adaptation and weak reuse of relations |
| CMQR | H-derived initial gene/group counts plus gene/H state | Differentiation through the finite self-conditioned reread and native curriculum | B, scales, gene/query/encoder weights | Unstable groups, misleading provisional counts, finite optimization |
| PMRI | Other fitting patients' compressed gene-specific image-count relations plus query H | Patient-excluded forward context; raw query risk trains relation extraction and conditional image reads | P-by-G learned relation codes and predictor state | Few patients, inadequate probes, shared shortcuts, reference-code noise/cost |

The necessary strong mechanism comparison is **the same PMRI statistics/codes
and patient-excluded objective, used only after the direct image representation**:

    f_readout^(p) = softplus(ell_D + A_theta(h_D,r_pg)
                                          - A_theta(h_D,0)),

followed by the same mean-space aggregation. This shares fitting information,
reference axes and episode sampling but cannot let r_pg change which image tokens
are read. It distinguishes useful molecularly conditioned image computation from
ordinary output adaptation or extra fitted-reference statistics. Its capacity
and total work must be reasonably matched, not weakened to make PMRI look useful.

The existing `feedback=False` adapted model remains the complete simple control.
CMQR remains a different substantial route, with its prior evidence and source
intact. A fixed-ID, extra-read model also clarifies whether PMRI mainly buys more
image-query compute. These are comparison definitions for future grouped
judgment, not an automatically launched multi-arm study.

Why few-patient learning might improve: all genes train one relation-to-query
rule, rather than requiring a reliable hard grouping and a separate strategy
for every gene. A gene's relation is learned from variation in other patients
and judged on raw counts in the query patient. One patient's many supports can
estimate its demonstration relation better, while exclusion forces its utility
to be learned across patients. The uncertainty of that transfer still depends
on P and the observed patient diversity, not the number of genes or episodes.

Why it might lose: the direct encoder already extracts all useful distinctions;
the relation code bottleneck is too crude; within-patient variation is sparse;
conditional branches agree in their bias; context/source shortcuts dominate;
or P repeated reads and reference-backward work cost more than their useful
increment. Nothing in the construction establishes a field-over-direct effect,
mean improvement percentage, calibrated uncertainty or publication contribution.

## 10. Read record, limits and completion boundary

Complete local packets read: `spatial_templates.md`, `crossfield_templates.md`,
`source_intake_v001.json`, `construction_intake_v001.json`, and
`own_formulations_root_refinement_v002.md`. The original formulation's exact
sections 2-4, lines 60-357, were reread fully with line numbers. Its sections
5-8 were used through the prior complete source/root packets, not claimed as
another independent full CCCT original-source audit here. Local GenAR and
TRIPLEX source read ranges are specified above and in the JSON receipt. No
downloaded research code was imported or executed.

The original CNP Methods were read directly to settle the missing conditional
learning principle. Its software and wider neural-process literature were not
audited; no CNP performance claim or priority claim is made. GenAR journal
Methods and HESpotEx main Methods remain the prior access gaps. Existing source
paper/code-version differences are preserved. The final code need not copy any
upstream implementation, and this note does not settle a future license review.

The derivations in sections 5-8 are this task's deductions and design choices.
The proposed accuracy/data-efficiency/transfer effect is a hypothesis. There are
zero scientific data reads, imports, compilations, tests, constructed fits, real
fits, weights loads or server operations in this helper task. One initial Git
status was read for workspace safety; no Git mutation, canonical/registry edit,
other-owned file edit or new chat/subagent occurred.

The construction is complete enough to inspect its target, code compiler,
gradient graph, objective, finite update schedule, deployment, cost and losing
cases. It is not a chosen mainline or an implementation/experiment instruction.
The root owns integration into the sole PLAN and any later scope decision.

ALLSTOP: only the two owned construction records were written. No further work,
process or writer remains active in this helper scope. Exact final MD/JSON SHA256
values are reported in the completion message; the JSON pins the MD without
attempting a circular self-hash.
