# Repair: acquire paired genes for the shared image predictor

2026-10-16. Source-only mathematical construction assigned by the V008 owner.
Status: proposed, unselected, unimplemented and unfitted. This note replaces no
canonical plan, old endpoint, experiment or negative result. Owned companion:
`literature/method_increment_20261016/query_math_sources.jsonl`.
Requested route: gpt-6-astra/ultra; hidden runtime identity independently unattested.

## Decision in one paragraph

Keep the frozen positive reference dictionary as a useful known foundation. Repair
the acquisition rule so a candidate gene contributes the information from **all
its paired training images to the actual shared image-predictor parameters**.
Optimize the resulting global, fixed-query curvature criterion, acquire genes
monotonically, and compare final predictors after identical fresh refits. This
is an application and adaptation of established optimal-design/BAIT ideas. Its
possible useful increment is better paired-label allocation for H-only prediction
under a fixed reference and label budget. Neither an RNA decoder, off-panel output,
positivity nor the trace objective is a new primitive. A material finite-data gain
over strong existing implementations is the scientific requirement.

## Why the previous formulation needs this change

The earlier proposal correctly distinguishes a conditional mean from a latent
state and supplies the right unconstrained query row-space condition. Its
per-image matrix I_A,i treats each coefficient beta_i as a separate parameter.
Training instead estimates one image function from many images. Inverting each
I_A,i and averaging cannot generally substitute for summing information about the
shared parameters and then inverting. The previous score therefore does not
measure the information of its claimed image learner.

The real historical failures remain distinct: molecular soft teaching worsened
the primary endpoint on all four evaluation sources; full covariance improved
its diagonal ablation but lost to native/raw controls on all four; allocation had
mixed source outcomes dominated by section mass; added coarse supervision failed
its primary screen. Those results do not establish that the new dictionary spans
the required means or that image-directed panel acquisition works. They motivate
changing information use, rather than another score or head adjustment alone.

PERSIST already permits task-specific targets. Its original Results report that
PERSIST-Ephys with eight genes was roughly as accurate as the other tested panels
with 64, while neither panels nor all 1,252 genes exceeded 35% explained variance.
That is a useful contribution template with a clear ceiling, not a transferable
effect-size promise. Its Methods use differentiable discrete feature selection
and separate training, validation and testing. Our comparator must allow PERSIST
to target the same Q genes in the unpaired reference.
[Original PERSIST article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10097645/).

BAIT explicitly designs labels using shared model-parameter information, uses
last-layer approximations for neural networks, recomputes representations between
rounds and applies trace/Woodbury updates. Its classical guarantees have additional
model assumptions; they do not transfer to this count model or few-source tissue
data. Here the acquisition unit is a complete gene column and the target curvature
is a distinct withheld-gene query. Both changes must be represented in the actual
matrices. [BAIT, original NeurIPS paper](https://proceedings.neurips.cc/paper/2021/file/4afe044911ed2c247005912512ace23b-Paper.pdf).

The sibling's official RedeHist code reading already identifies an H&E-derived
abundance times full-reference expression path with target model expression
zeroed during prediction. Therefore H -> abundance -> full reference and off-panel
prediction cannot serve as our distinction. This is a cross-agent observation,
not an independent RedeHist reread in this note. SOFisher also already studies
adaptive spatial-omics acquisition, although its sampled objects are FOVs and its
policy uses previously observed molecular phenotypes; it supplies neither this
gene-acquisition rule nor H-only query evidence. [Original SOFisher article](https://www.nature.com/articles/s41467-026-73404-6).

## 1. Exact estimand, capture, and lawful information

Let G contain the fixed 128 reference-covered genes. Before examining new paired
outcomes, split G deterministically into disjoint Q (64 query genes) and Gamma
(64 eligible anchors). The final paired-gene budget is 32 distinct genes from
Gamma, including every seed and every acquired gene. All Q counts are unavailable
to paired selection, training, preprocessing, checkpoint choice and early stopping.
Unpaired reference RNA may contain every gene in G. Thus these are paired-label
held-out genes, not genes absent from all molecular data.

Use one compatible count assay and fixed native support first. The output is

    m_g(H) = E_train-law[Y_g | H],

the conditional captured-count mean under the declared, source-weighted training
law. It is not absolute molecules, capture-free expression, or a calibrated mean
for an unseen capture regime. H includes only legal image features and genuinely
available non-RNA metadata. No target RNA library size, panel total, inferred RNA
size factor, target abundance or section-specific RNA intercept is an input.

If a biological coefficient Z and gene-common capture C satisfy

    E[Y_G | Z,C,H] = C B Z,

then the legitimate image coefficient is beta(H)=E[C Z | H], giving
m(H)=B beta(H). It is generally incorrect to replace this by
E[C|H] E[Z|H]. No image-only procedure identifies biological abundance separately
from unobserved capture through this equality. A training-only learned count
intercept is legal but predicts the training capture distribution, not a future
section's realized depth.

Gene-dependent assay efficiencies are more serious: if target means are
D B beta(H) with unknown diagonal D, anchor data constrain D_A but not arbitrary
D_Q. Full rank of B_A does not repair this. The first proposal therefore uses
same-assay spot-level RNA as its reference. A later scRNA-to-ST transport claim
needs an additional justified observation/calibration model and comparison.
Normalization of dictionary columns fixes a scale convention; it does not prove
cross-assay transport or identify biological programs.

## 2. Reference dictionary and an honest rank budget

Fit B >= 0 and Z_j >= 0 on unpaired reference counts only, minimizing a declared
masked Poisson mean score; normalize each B column to sum to one over G and absorb
the scale into Z. Keep zeros and missing masks distinct. Freeze B before any
paired image learning. Q may be used in this unpaired fit; no Q-H pair may be.
Nonnegative factorization is established and its factors need not be unique.

The scientific assumption is directly m_G(H)=B beta(H), beta(H)>=0. The stronger
latent equation E[Y|Z,H]=BZ is sufficient, not established by fitting an RNA
dictionary. Linearity then preserves conditional means; a nonlinear decoder
evaluated at a predicted latent mean would not have the same property.

For fixed B and arbitrary interior nonnegative coefficients, query means are
identified from exact anchor means precisely when

    ker(B_A) subset ker(B_Q),
    equivalently row(B_Q) subset row(B_A).

For a particular boundary coefficient, the feasible set
{z>=0 : B_A z=a} may be smaller; positivity does not eliminate the general
interior null-space ambiguity. If a requested row is unsupported, neural sharing
or regularization can supply an extrapolation but does not convert it into
identification from the anchors.

A full-column-rank seed requires at least K anchor genes. K=32 exhausts a
32-gene budget before adaptation; K>32 makes a full-rank seed impossible.
The repaired first slice fixes K=8 before looking at paired Q outcomes and uses
eight seed genes. This leaves 24 genuine acquisitions. If a reference-only check
shows that K=8 loses the required query structure, that is a failure of this
finite slice, not permission to silently raise K or redesign Q. Larger models
require a newly declared label/representation budget.

Select the seed from B_Gamma by a deterministic rank-revealing row selection.
Record its numerical rank, singular spectrum, conditioning and query residual
||B_Q-B_Q B_A^+ B_A||_F/||B_Q||_F. Tolerances concern numerical support, not
biological adequacy. A rank-deficient candidate pool cannot supply the proposed
full-rank seed. A ridge inverse must never be reported as repair of missing query
directions. Rows of B that are all zero cannot support positive means; they remain
an explicit catalogue/model failure, not a reason to remove Q after assessment.

Full rank only controls algebraic ambiguity. Query amplification B_Q B_A^+ and
count-weighted conditioning can still be severe. The new acquisition rule seeks
better conditioning for the fitted image map; it does not correct dictionary bias.

## 3. One complete image learner

For the minimum construction, use the already available image features. Fit their
standardization and a fixed 16-dimensional projection on paired fitting images
alone, append an intercept, and denote the resulting vector phi(H) in R^17.
No evaluation images are used for this fit; no extra encoder or weights are added.
Persist the transformation. This small feature restriction is explicit and shared
by mechanistic comparators; it is not evidence that discarded image information
is recoverable. A later richer feature model would be a separately defined slice.

Let W be an 8 by 17 matrix and theta=vec(W) in column-major order. Define

    eta_i = W phi_i,
    beta_i = softplus(eta_i),
    mu_ig = b_g^T beta_i.

Use stable positive arithmetic. Nonzero B rows and positive beta imply positive
means. The 136-parameter shared head makes the full acquisition curvature feasible
to specify exactly, avoiding an unreported last-layer or diagonal approximation.
It is a modest nonlinear positive regression head, not a new histology encoder.

Let a_i be fixed weights balancing known sources and sections, and M_ig the
genuine observation mask. At any acquired panel A, fit

    L_A(W) = sum_i a_i sum_{g in A} M_ig [mu_ig - Y_ig log(mu_ig)].

Weights and masks are independent of a hidden gene's observed value. Do not
renormalize loss separately by each candidate's observed count total. Equal gene
weighting and the fixed image weights must also define the acquisition matrices.
No RNA-derived latent pseudo-labels or target-query loss enters this training.

With D_i=diag(sigmoid(eta_i)), a full-batch gradient is

    grad_W L_A = sum_i a_i
        D_i B_A^T [M_iA * (1-Y_iA/mu_iA)] phi_i^T.

Initialize W deterministically with zero non-intercept coefficients and a common
positive coefficient c=max(10^-6, sum_r w_r sum_g M_rg Y_rg /
sum_r w_r sum_g M_rg sum_k B_gk), computed only on the unpaired reference r and
fixed G; its intercept is softplus^-1(c). This is one numerically identical
initialization across panels and rounds. The small lower bound concerns
initialization only.
Optimize the same score
with full-batch gradient steps and Armijo backtracking: start a declared step,
halve until L(W-alpha grad) <= L(W)-10^-4 alpha ||grad||_F^2. For this first slice,
start alpha=1 at each step, allow at most 50 halvings and 100 accepted steps, and
stop when ||grad||_F/(1+|L|)<=10^-6. Exhausting backtracking is a recorded fitting
failure. Use the same caps and criterion across panels. Store actual
steps, final gradient norm and failures. Softplus does not make this a convex
problem; convergence or equal global optima are not promised. This explicit solver
can be replaced only prospectively, not after looking at evaluation Q outcomes.

At the unrestricted conditional-mean level the score targets E[Y_A|H] without
needing independent Poisson truth. The finite shared-head family may be
misspecified and its optimum is a projection. Under source heterogeneity the
weighted training law is the target law; source-balanced weights alone provide
no new-source transport guarantee.

## 4. Global query-directed gene acquisition

Freeze an H-only, source-stratified design subset of at most 128 fitting images
and its weights before revealing anchors. It approximates the full training-image
design measure and never uses held-out evaluation images. With the current fitted
W, compute the derivative of each mean with respect to the SAME parameter vector:

    x_ig = grad_theta mu_ig = phi_i tensor (D_i b_g).

With program-major/row-major flattening instead, use (D_i b_g) tensor phi_i.
The ordering is a storage convention; derivatives and saved parameters must agree.

Define the gene-block and target matrices on this subset:

    F_g = sum_i a_i M_ig x_ig x_ig^T / mu_ig,
    F_A = sum_{g in A} F_g,
    T_Q = sum_i v_i sum_{q in Q} w_q x_iq x_iq^T / mu_iq.

Here v_i is the fixed source-balanced design measure and w_q=1/64. Availability
masks must be known without reading values. If querying a gene would expose only
some spots, use exactly those spots in F_g and charge its actual label exposure.
Q means and derivatives come from frozen B and current W, never paired Q counts.

The scalar objective at a fixed fitted W is

    Phi(A) = tr(T_Q F_A^-1).

For B_A full column rank, every seed gene observed at every design image, the
design phi vectors spanning R^17, and strictly positive softplus derivatives,
F_A is positive definite in exact
arithmetic: zero quadratic form requires each coefficient row's linear image
prediction to vanish on a spanning feature set. This is a statement about the
specified finite head and design pool, not arbitrary neural networks. Check
conditioning in floating point; report an unusable design instead of inventing
observability with an unexplained ridge. Missing masks require checking the
actual joint observed Jacobian rank; separate
gene and image rank checks alone no longer suffice. Under a future larger head,
parameter symmetries and unseen image directions would require an explicit
identifiable quotient or a declared prior, and the formula could be only an
approximation.

These are expected working-Poisson/Gauss-Newton score curvatures. For nonlinear
mu, the observed Hessian also contains residual times second-derivative terms.
The displayed matrix is not automatically that observed Hessian. Under a correct
mean it is the expected score Hessian. Calling its inverse an actual covariance
also needs a correct sampling law and appropriate weighting. In particular,
source weights give a sandwich variance with squared weights; within-section
dependence and cross-gene covariance add further terms. We use Phi as a global
query-conditioning acquisition criterion, not a calibrated variance, coverage
certificate or proved neural generalization bound.

For a gene g, factor F_g=U_g U_g^T, where the columns before compression are
sqrt(a_i M_ig/mu_ig) x_ig. Put C=F_A^-1. Its exact fixed-iterate decrease is

    Delta_g = tr((I+U_g^T C U_g)^-1 U_g^T C T_Q C U_g).

For a singular generic implementation, do not project candidates only onto the
CURRENT range(F_A) and then apply this SPD formula. For example, F_A=diag(1,0),
T_Q=diag(1,0), F_g=[[1,1],[1,1]] has query trace 1 before and after addition:
the true gain is zero. Projecting F_g onto the current first coordinate would
incorrectly report gain 1/2. New nuisance directions and their coupling matter.
Either choose one fixed quotient spanning all candidate and query Jacobians and
require seed SPD there, or recompute each augmented pseudoinverse with explicit
query-support checks. No current-subspace Woodbury shortcut is valid merely
because the current Q is supported.

This is a whole-gene block update. Replacing it by a single rank-one b_g update
loses the shared-image learning geometry. An exact rank-revealing factorization
may reduce U_g to at most 136 columns; approximate truncation must be declared.
Woodbury or direct Cholesky solves compute the same quantity. All matrix costs,
feature projection, reference learning and provisional fits belong in total cost.
The old O(M J K^2) estimate does not describe this global-parameter algorithm.

Starting from eight seed genes, make six rounds of four additions. Within a round,
freeze W and T_Q, greedily add the gene with greatest Delta (deterministic ID
tie-break), and update F_A before choosing the next gene. Reveal only the four
selected genes after the batch is fixed; refit W on the cumulative panel. Recompute
all means, derivatives and matrices after that refit. The fixed-iterate decrease
is nonnegative for PSD T_Q, but refitting changes the criterion and no greedy
global-optimum or cross-round monotonicity guarantee follows. Do not delete
already revealed genes from the cumulative budget.

After 32 distinct genes have been revealed, discard provisional weights. Freshly
refit the final head from the same reference-only numerical initialization above
and with the same
optimization opportunity used for comparator panels. This prevents a longer
curriculum from being mistaken for panel quality. Acquisition remains fully
adaptive within fitting sources, so the reference and each provisional fit must
remain inside the corresponding fitting boundary in any later outer assessment.

## 5. What really differs, and the exact equivalence limits

The concrete changed object is the selection of paired gene columns according to
their ability to constrain query predictions made by a shared image learner.
The score depends on both the image feature geometry and anchor-learned response
states. It is not just an RNA reconstruction panel, nor the former per-spot
coefficient score. For example, differentiating through softplus changes which
coefficient directions the image head can locally move. Reusing b_g alone does
not describe those image-head directions.

There is no unconditional reason this difference must help. In a separable regime
with gene blocks F_g=S_H tensor C_g and query T_Q=S_H tensor C_Q, with full-rank
S_H, the trace reduces to dim(S_H) tr(C_Q (sum_A C_g)^-1). Image geometry then
cancels and the criterion is an ordinary static molecular design up to a common
factor. Nearly separable designs can be nearly equivalent. A changed panel is
necessary to attribute any gain to acquisition, but a changed panel is not by
itself evidence of usefulness.

For exact predicted anchor means a(H)=B_A beta(H), NNLS completion

    z_hat(H) in argmin_{z>=0} ||B_A z-a(H)||^2

has zero residual; whenever the query row-space condition holds,
B_Q z_hat(H)=B_Q beta(H). This equality is exact, even if latent coefficients
are nonunique. A corresponding exact-anchor Poisson projection also returns
the same supported query means. NNLS already ensures positive, coherent
reference-cone output. The earlier suggestion that positivity/coherence alone
distinguishes the direct learner from NNLS should therefore be removed.

Finite-data differences can still matter. Training an unconstrained anchor MLP
then projecting its imperfect predictions is generally a different objective
from jointly training B_A beta_theta(H). But if the anchor predictor has the same
reference-coupled parameterization and same loss, the two descriptions become
the same estimator. There is no new statistical information in merely moving
the same projection into a network diagram. Likewise PERSIST can target Q and
use a flexible reference decoder; task specificity is not an unused capability.

Accordingly, the contribution hypothesis is narrow and testable: *the global
image-learner acquisition rule yields materially better H-only prediction of
fixed paired-label-held-out genes than a strong reference-only Q-directed panel,
at the same reference, distinct paired-gene budget and final learning opportunity*.
Reference transfer, a smaller panel, a new name or a different selection list
cannot establish that hypothesis without the comparison.

## 6. Deployment and persisted fitted state

Deployment consumes native-support H only. Apply the saved image transformation,
compute beta=softplus(W phi), and return B_requested beta in the requested gene
order. Region query means sum native beta vectors before the gene multiplication.
This additive mean construction supplies no finer physical resolution. It does
not require target RNA, a target size factor, NNLS, latent sampling or reference
refitting at deployment.

Persist: fixed G/Q/Gamma identifiers and hashes; raw-reference/source ancestry and
fit-only preprocessing; B and normalization/rank/conditioning records; source and
assay/support identity; initial seed, every acquired gene and reveal time; fitted
image transform, feature producer/version and pretraining-overlap status; final W;
optimizer/init/tolerance/iteration records; every acquisition state's scores or a
reproducible pinned state; design image IDs/weights; legal-input and count-mask
contracts; all cost accounting; immutable validation partition identities. The
scientific artifact must distinguish completed fits from proposed source records.

## 7. Exact smallest remaining discriminator, not launched

First implement only this K=8, 16-feature, 136-parameter version plus a strict
masked-label interface. Before real fitting, constructed checks must establish:
query-label access is impossible; analytic gradient and global gene-block update
match direct differentiation/inversion; the singular new-nuisance counterexample
above returns gain zero and rejects naive current-range Woodbury; all 32 acquired
IDs include the seed;
the supported exact-anchor NNLS equivalence holds; and the separable control
collapses to static design. These validate changed behavior, not scientific value.

Then one finite masked-cache invocation can use the already proposed partition:
C/D RNA only for reference; A/B H plus revealed anchors for learning; E-H as the
unchanged adaptive evaluation sources. C/D are spot-level RNA references, not a
new single-cell reference or additional independent patients. Reference-only
choice of panel and dictionary is allowed; A/B paired Q and all E-H outcomes
remain unavailable until all final fields are persisted.

Use a Q-targeted PERSIST panel of 32 genes chosen freely from Gamma on the same
reference, not an arbitrary top-variance panel or a general-purpose target that
handicaps the baseline. PERSIST's exact code/normalization and same-assay input
handling still require inspection before a run is frozen; this note has read its
original selected Methods/Results, not executed or audited its implementation.
Charge that reference selection cost. Do not force PERSIST to retain our seed.

The minimal informative comparison is the crossed pair of panels (PERSIST versus
global acquisition) and final learners (coupled positive head versus anchor-image
MLP followed by same-B NNLS): four final fits. Each learner must have the same
declared architecture/opportunity across the two panels. Add one 128-paired-gene
coupled-head fit as a richer-information reference and one reference-only constant.
Both MLP/NNLS arms get exactly the same legal image features, reference, anchor
counts and source weights. Additional reference decoder transfer is not credited
to acquisition. Report capacity differences across learner families and full
selection/provisional/final cost. This is a finite mechanism discriminator, not
a broad tuning sweep.

Score exactly the same Q genes on each evaluation source. Predeclare captured-
count deviance plus within-section spatial/gene metrics so section mass alone
cannot masquerade as useful localization. Keep absolute errors, source directions
and reference-constant improvements visible. A retention statistic
(D_constant-D_method)/(D_constant-D_full) is interpretable only when its denominator
is positive; the fitted full-label model is an empirical reference, not a proven
upper bound. No retrospective change to old experiment endpoints is involved.

Interpretation is decisive: if panel crossing gives no useful advantage, the
acquisition mechanism has no demonstrated increment; if only the coupled learner
helps both panels equally, credit finite-data reference-constrained learning;
if a constant or same-reference NNLS explains the apparent off-panel performance,
do not credit image information. If Q lacks useful image-predictable variation or
reference transport fails, preserve that outcome and reconsider the method.
A 32-versus-128 paired-column difference is the experimental information contract,
not established laboratory savings, a fourfold useful gain, or a publication claim.

No implementation, scientific arrays, fit, download, install, server, index,
canonical-state or Git mutation was performed for this note. The owner/hub must
assign any next execution after reviewing this complete proposed construction.
