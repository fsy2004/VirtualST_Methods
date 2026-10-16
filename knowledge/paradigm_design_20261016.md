# Predictive tissue circuits and molecular teaching

2026-10-16. Mathematical design for an authorized new construction, not a selected
scientific mainline or an efficacy result. The requested key-reasoning role is
gpt-6-astra/ultra; independent runtime attestation is unavailable. This package
reads source and derives models; it opens no scientific arrays and runs no fit.

## Recommendation

Build an **image-conditioned latent tissue tree whose native-count likelihood
is an exactly evaluable arithmetic circuit**, then use its conditional molecular
messages to construct cross-fitted training targets for an H&E-only mean learner.
Call the scientific hypothesis **molecular teaching for data-efficient VirtualST**.
The primary proposed benefit is more accurate native captured-count means from
limited paired patients. Exact multi-gene/region queries are a second capability
of the object, not a replacement for that primary benefit.

This changes three consequential computations. Training evidence is integrated
across genes and spatial regions by exact latent-state messages; image gates are
trained against those joint responsibilities; and the mean learner receives
held-patient-out, target-excluded molecular predictions rather than every sparse
count being its only supervision. At deployment the trained model integrates
image-derived state probabilities, without target RNA, RNA totals or iterative
molecular reconstruction. The conditional mean is an exact finite sum.

The closest mathematical foundations already include conditional sum-product
networks, hidden Markov trees and cross-feature denoising. The proposed useful
increment is their task-specific integration with native support, patient
cross-fitting, complete target exclusion and an H&E-only count-mean objective.
This is an implementable research construction, not a first-ever circuit,
mixture, teacher, EM method or Rao-Blackwell theorem.

## 1. Recovery and three different objects

Live PLAN/STATE and the source-regret contract establish that 0.4 was negative,
0.6 achieved at most 0.390% primary improvement with worse squared-error
summaries, and 0.8 is implemented but unfitted. Those observations motivate a
different learner; they do not prove that noise or dependency misspecification
caused the failures. Existing project work already derives count random measures,
gamma-Cox support laws, nonlinear equilibrium states, response kernels and
gene-conditioned mass/shape fields. They are foundations and alternatives, not
new ideas in this note.

| Candidate mathematical object | Complete core | Potential useful operation | Main reason for ranking |
|---|---|---|---|
| A. Conditional tissue probability circuit | A finite image-conditioned latent tree over native supports, with shared count emissions; exact upward/downward inference and patient-cross-fitted conditional-mean teaching | Native-count mean prediction; borrowing molecular information during training; exact image-only means and bounded query families | Preferred. It directly changes supervision and exposes an auditable variance/bias mechanism. It can be implemented without new assays or a new encoder. |
| B. Positive spatial influence resolvent | Nonnegative local production S(H), a sparse nonnegative T(H) with column sums at most a<1, U=(I-T)^(-1)S, and nonnegative gene decoder C | Path-resolved contributions and the response to deleting a predictive source or connection; native mean UC | Distinct from the old count-moment equilibrium, but still a strong spatial inductive assumption. It may merely reproduce graph smoothing and overstate biological transport. Keep as a separate alternative. |
| C. Image-to-molecular-atlas coupling | Nonnegative transport P between image supports and a fixed training/reference molecular atlas; predict M=PC, fit a native-count score plus transport cost and entropy, with H-only predicted row and column masses | Reference-state allocation, explicit reference dependence, efficient panel extension when atlas genes are measured | Distinct correspondence object. Yet atlas mismatch, assay mismatch and image-invisible state composition can dominate. It requires additional reference and observation contracts, so it is less immediately executable. |

For B, the condition ||T||_1<=a<1 gives U=sum_{r>=0}T^r S and a truncation bound
||U-U_L||_1<=a^(L+1)||S||_1/(1-a). For a scalar query c^T U, an adjoint solves
(I-T)^T v=c and d(c^T U)=v^T(dS+dT U). These are ordinary Neumann-series and
linear-system identities. Deleting an edge is a change to a fitted statistical
propagation model, not a tissue intervention. This candidate should beat a
matched diffusion/attention model before it receives a biological interpretation.

For C, a concrete training problem is

    min_theta,C  sum_obs [M_ig - Y_ig log M_ig] + lambda R(theta,C)
    P_theta(H) = argmin_{P>=0, P1=r_theta(H), P'1=c_theta(H)}
                    <D_theta(H,atlas),P> + epsilon sum P(log P-1),
    M = P C.

Marginals must be predicted from H or fixed from training, never set using target
RNA. Their common total must agree. Count-library scaling and reference units
need explicit modeling before interpreting M as captured counts. Sinkhorn and
implicit differentiation are mature foundations. Tangram is an important adjacent
comparison, but its publisher page was inaccessible in this read; no detailed
new Tangram claim is made here. Atlas correspondence is not selected by this note.

## 2. Primary reading and its actual contribution

The existing reading index was queried before new searching. The project
CellOracle read establishes an instructive ambition: a learned object should
support a useful operation, not just a larger response table. Its perturbation
interpretation does not transfer to this H&E task. Existing sCellST, Morpho-FM,
XFuse, program-diffusion and tissue-state notes were used to avoid rediscovery.

* [Shao et al., PGM 2020](https://proceedings.mlr.press/v138/shao20a/shao20a.pdf),
  selected Sections 2-5 and the count-data setup: conditional gates and normalized
  leaves give a valid conditional circuit; smoothness/completeness and
  decomposability retain efficient marginalization. Poisson leaves are already
  used. Neural conditional circuits are therefore the strongest direct-transfer
  baseline, not an omitted competitor. The 2022 IJAR extension was identified;
  it was not read completely.
* [Crouse, Nowak and Baraniuk, 1998](https://repository.rice.edu/items/5b84d16a-255a-4f1c-8870-0840f5ace39c),
  repository abstract and author-PDF front matter only: multiscale hidden-state
  dependence and efficient EM are established. The full algorithm/proof was not
  read in this slice. The equations below are explicit project derivations.
* [Batson and Royer, ICML 2019](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf),
  selected definition, Propositions 1-2, single-cell example and partition
  discussion: target-excluded denoising is established and its original risk
  identity requires appropriate noise independence. That theorem is not assumed
  for arbitrary captured spatial counts. Our conditional-expectation identity
  targets the observed count itself and instead requires a correct conditional
  predictor.
* [SAVER, Nature Methods 2018](https://www.nature.com/articles/s41592-018-0033-z),
  publisher abstract and source-indexed discovery text only: borrowing expression
  information across genes/cells is established. Full Methods and supplement were
  not accessible/read here. SAVER-style molecular denoising followed by the same
  image learner is a necessary practical comparator if this direction advances.

Exact six search strings, dates, versions, reading depths and failed accesses are
recorded in `literature/paradigm_learning_20261016/astra_sources.jsonl`. No source
reports this project's efficacy. No exhaustive novelty search is claimed.

## 3. Inputs, support and the changed latent object

For one section let H contain allowed image embeddings, the image-derived native
adjacency, support IDs, and fixed assay/panel metadata. The target is

    m_ig(H) = E[Y_ig | H],

where Y_ig is the retained native captured count. Observed zeros remain evidence;
missing entries are marginalized. H-only inference is distinct from a hypothetical
conditional query or a training-time molecular teacher.

Build a rooted tree T(H) whose leaves correspond one-to-one to native supports.
Internal nodes group supports; they are not additional observations. With the
current ImageCase, only adjacency and embeddings are guaranteed: use deterministic
graph partitions, with pooled full image features and subtree size as descriptors.
Do not call graph depth a physical distance. Physical coordinates or micrometre
scale become permissible descriptors only after an explicit adapter provides them.
The same deterministic builder must be used in fitting and deployment.

Let Z_v in {1,...,K} be a latent categorical state at every tree node. Its
image-conditioned distribution is

    p_theta(Z | H) = pi_theta(Z_root | H)
                       product_{v!=root} T_theta,v(Z_parent(v), Z_v | H).

Root probabilities and every transition row are softmax-normalized. Transition
networks share parameters across variable-size sections and consume the child/
parent region descriptors, image contrast and graph depth. A root-plus-leaves
tree is the smallest executable special case; a recursive partition allows local
and regional dependence to differ. Reusing one learned transition generator avoids
a separate free matrix per training section.

At support i, with leaf node ell(i), use the initial emission

    Y_ig | Z_ell(i)=k,H ~ Poisson(lambda_igk),
    log lambda_igk = b_g + f_theta(H_i)_g + d_kg.

The initial f can be a full-feature nonlinear head. All encoder coordinates remain
available; the model does not inherit the old eight-coordinate bottleneck.
The learned d_kg couples genes through a state-dependent count profile. Centering
d over k fixes an intercept gauge; permutation ambiguity remains. These are
predictive components, not identified cell types, regulatory programs or cell
numbers. Named biological programs are separate fixed query vectors over genes.

Conditional Poisson independence is a working full-distribution assumption.
Gene-specific NB emissions can later absorb residual count dispersion while
keeping the same circuit, but adding them is not the central contribution. A
Poisson circuit can represent overdispersion and both signs of marginal gene
covariance through state mixing. It still cannot represent every count law.

## 4. Exact masked likelihood and posterior messages

For the actual observed set Omega, construct leaf log evidence by selecting valid
entries before arithmetic:

    e_ell(i)(k) = sum_{g:(i,g) in Omega}
                    [Y_ig log lambda_igk - lambda_igk - logGamma(Y_ig+1)].
    e_v(k)=0 for internal nodes.

An entirely missing leaf has e=0; it is not an observed all-zero vector. Define
upward messages

    u_v(k) = e_v(k) + sum_{c child of v} a_c(k),
    a_c(k) = logsumexp_l[log T_c(k,l) + u_c(l)],
    log Z_Y = logsumexp_k[log pi(k)+u_root(k)].

This log Z_Y is the log probability of observed counts, with every unobserved
entry integrated out exactly under the finite model. For an all-missing case it
is zero, up to floating arithmetic. The tree likelihood is a smooth decomposable
conditional circuit: children of a product cover disjoint observed variables,
and alternatives at a sum cover the same scope.

Define outside messages o_root(k)=log pi(k) and

    o_c(l) = logsumexp_k[o_v(k)+e_v(k)
                         +sum_{s sibling of c}a_s(k)+log T_c(k,l)].

Then

    q_v(k) = exp[o_v(k)+u_v(k)-log Z_Y],
    q_vc(k,l) = exp[o_v(k)+e_v(k)+sum_{s!=c}a_s(k)
                       +log T_c(k,l)+u_c(l)-log Z_Y].

Compute sibling sums robustly. Do not subtract infinite log values; initial
finite softmax logits and finite rates make the intended inputs strictly positive.
Use logsumexp throughout. Posterior rows and edge marginals must be consistent.

For negative log likelihood, direct derivatives with respect to logits are

    dL/d root_logit(k) = pi(k)-q_root(k),
    dL/d transition_logit_c(k,l) = q_v(k) T_c(k,l)-q_vc(k,l),
    dL/d log lambda_igk = 1{(i,g) in Omega} q_ell(i)(k)(lambda_igk-Y_ig).

All parameters in image encoders, gates and emissions receive the appropriate
chain rule. This is an exact finite-model score, not a variational surrogate or
Monte Carlo estimate. Automatic differentiation of the log circuit should agree
with these formulas.

The structural learning mechanism is concrete: counts from gene g can change the
responsibility q for another gene's state; sibling-region evidence changes a
shared ancestor and consequently the image-gate target. Independent Poisson
regression has no such posterior responsibility. A flat conditional mixture has
gene sharing but lacks the same region-dependent message paths. This difference
can help or harm finite-data learning and must be compared at matched information
and reasonable capacity.

Fit a teacher by the source/section-balanced observed joint score

    L_teacher = sum_sources 1/P sum_sections 1/C_p
                    [-log Z_Y / n_obs(section)] + lambda R(theta).

Normalization is outside the joint log probability; dividing each emission by
n_obs before message passing would define a different, generally unnormalized
power model. Deterministic source weights change the population weighting, not
the per-section normalization. The full joint likelihood is a stronger model
commitment than 0.8's proper mean score.

## 5. Image-only inference, covariance and query operations

Without RNA, propagate prior state marginals downward:

    r_root=pi,        r_c(l)=sum_k r_parent(k) T_c(k,l),
    m_ig(H)=sum_k r_ell(i)(k) lambda_igk.

This is the exact model mean and contains no posterior computed from target RNA.
One state evaluation supports arbitrary ordered subsets of the fitted gene
catalogue. New genes require an independently justified descriptor decoder and
training evidence; a query API alone does not give cold-gene generalization.

At a common leaf, for distinct genes g,h,

    Cov(Y_ig,Y_ih | H) = sum_k r_i(k)lambda_igk lambda_ihk-m_ig m_ih.

For different leaves, replace r_i(k) by the joint leaf-state distribution obtained
through their lowest common ancestor and transition products. For the same count,
add its conditional Poisson mean. These are model covariances, not empirical
coexpression estimates or independent biological evidence.

For evidence A disjoint from query cells Q, rerun the upward/downward pass using
only A, obtaining q^A. Then

    t_ig(A,H)=E_theta[Y_ig | H,Y_A] = sum_k q^A_ell(i)(k)lambda_igk, (i,g) in Q.

If a queried cell is itself clamped as evidence, its conditional mean is its
specified value, not the above mixture mean. The first API should reject overlap.
Evidence may be training measurements or an explicitly hypothetical scenario;
ordinary deployment prediction never invokes this conditional interface.

For a fixed region/program sum S=sum_{(i,g) in B}Y_ig, replace the selected leaf
factors by Poisson PGFs exp[lambda_igk(z-1)], unselected factors by one, and evaluate
the same sum/product circuit. This gives the exact PGF G_B(z). Moments use its
derivatives at one. For P(S>=t), truncated nonnegative polynomial convolution
computes coefficients 0,...,t-1 exactly, then subtracts their sum from one; no
finite-count-support approximation is needed for those lower coefficients.
The convolution work grows with t and the number of simultaneous constraints.
Arbitrary overlapping multivariate program-threshold queries are not linear-cost
operations. They need an explicit bounded query algorithm; the initial core can
limit itself to moments and point-evidence conditioning.

A plausible future use is a morphology-defined tumour/stroma interface query:
the model probability that a measured cytotoxic panel count is concentrated on
one side while an inflammatory panel is active nearby. Thresholds/supports must
be prespecified and evaluated against actual paired counts. This is a statistical
query about captured RNA, not a diagnosis, treatment response or virtual knockout.

## 6. The substantive learning increment: patient-cross-fitted molecular teaching

Joint modeling alone need not improve a mean. The additional algorithm uses the
circuit to change the supervised mean estimator.

1. Partition fitting material by genuine patient/source groups into F folds.
   Every section of a group stays together. This is an internal fitting operation,
   not independent validation. Fit one circuit teacher theta^(-f) on other folds,
   including its scaler and every learned preprocessing step.
2. On each omitted fitting section, partition observed count cells into query
   blocks Q and complementary evidence A using an outcome-independent rule.
   For each Q, mask all its entries before computing t_Q from theta^(-f).
   Other genes and/or other native supports may provide evidence. The teacher
   must never see Y_Q, its sum, a normalization using it, or a copied equivalent.
3. Form nonnegative soft targets

       Ytilde_Q = alpha Y_Q + (1-alpha) t_Q,       0<alpha<=1.

   Alpha is fixed prospectively or selected only inside training boundaries.
   Alpha=1 is the exact raw-label control. A soft target is not an integer
   CountObservation and must use a separate typed object/score.
4. Fit the final H-only mean learner with

       L_student = sum_observed w_ig
                         [m_phi,ig(H)-Ytilde_ig log m_phi,ig(H)] + lambda R(phi).

   The primary final learner can use the same circuit prior/mean parameterization,
   so all deployment operations remain H-only. A direct MLP using identical soft
   targets is an essential control: a gain there belongs to the teaching algorithm
   rather than to the final tree architecture. The simplest complete version
   keeps final distributional likelihood claims with the fitted teachers; fitting
   only a mean does not identify the student's joint law.

**Exact idealized identity, not an empirical guarantee.** Fix one omitted patient
and condition on its legal image information H. If

    t=E[Y_Q | H,Y_A],

then the tower property and conditional projection identity give

    E[Ytilde | H] = E[Y_Q | H] = m(H),
    Cov(Y_Q,t | H) = Var(t | H),
    Var(Ytilde | H) = alpha^2 Var(Y_Q | H)
                         +(1-alpha^2) Var(t | H)
                   = Var(Y_Q | H)-(1-alpha^2)E[Var(Y_Q | H,Y_A)|H].

Thus the ideal soft target retains the native conditional mean and removes part
of the count innovation inaccessible to the molecular evidence. This is an
ordinary conditional-expectation/Rao-Blackwell identity. It requires finite second
moments and the true conditional predictor. It does not require independence of
all native genes or identify latent biological abundance. The original
Noise2Self noise-independence theorem is not being inherited.

The proper mean-score derivative with eta=log m is m-Ytilde. Therefore the ideal
target changes gradient noise while preserving the population score root. This
is the route to a possible paired-data-efficiency gain. It does not create new
independent patients, and finite flexible-model generalization does not follow
from scalar target variance alone.

For a final student using the tree mean, the exact partial derivatives are also
explicit. Set r to its H-only prior marginals, c_ig=w_ig(1-Ytilde_ig/m_ig), and

    dL_student/d log lambda_igk = c_ig r_i(k) lambda_igk,
    a_ell(i)(k)=sum_g c_ig lambda_igk,       a_internal=0,
    b_v(k)=a_v(k)+sum_{c child of v}sum_l T_c(k,l)b_c(l).

Then

    dL_student/d root_logit(k)
      = pi(k)[b_root(k)-sum_j pi(j)b_root(j)],
    dL_student/d transition_logit_c(k,l)
      = r_parent(k)T_c(k,l)[b_c(l)-sum_j T_c(k,j)b_c(j)].

These treat gate/rate outputs as independent variables; their common image-network
parameters accumulate every chain-rule contribution. Posterior q from actual RNA
must not replace the prior r in this student mean objective. Missing targets
contribute neither c nor a.

A simple mechanism example makes the proposed sharing concrete. Let Z be a
two-state tissue pattern with p(Z=1|H)=pi(H), and let one sparse gene obey
Y_g|Z,H~Poisson(lambda_Z). If complementary measured markers identify Z well,
the teacher target approaches lambda_Z. The image learner can then learn a
morphology-to-state gate from a multi-gene label while state profiles are shared
across supports and patients. In the ideal limiting case,

    Var(Y_g|H)=E[lambda_Z|H]+Var(lambda_Z|H),
    Var(t_g|H)=Var(lambda_Z|H).

The removed component is Poisson count variation. This is a symbolic favorable
case, not proof that real native counts obey it. The ideal projection identity
also becomes trivial if the teacher already knows m(H) perfectly: it is not a
free source of knowledge. More informative molecular evidence can increase
Var(t|H) by exposing image-unpredictable state variation. The practical rationale
is that shared count profiles and joint state labels may be easier to estimate
than thousands of separate noisy image responses, not that molecular conditioning
always creates a more predictable label. That finite-data hypothesis is exactly
what the matched teacher and raw-label controls must resolve.

**Teacher error is the serious limitation.** For a fitted teacher,
b(H)=E[t_hat|H]-m(H), and

    E[Ytilde|H]-m(H)=(1-alpha)b(H).

Cross-fitting prevents patient memorization and excludes the target label; it
does not make b zero. A teacher can erase a rare image-visible program by
replacing its sparse counts with a common profile. A source/capture shift can
make such bias systematic. Constructive repairs are: retain a fixed raw-count
fraction; fit an adequate image path in the teacher; exclude the entire correlated
query block rather than one conveniently chosen scalar; and evaluate raw-count
prediction after teaching. Do not tune alpha repeatedly on the same historical
HER2ST cases. If cross-gene teaching is weak, alpha=1 retires the teacher component
without changing the native mean task. A larger state count is not the automatic
repair for an information failure.

Teacher and student roles must remain explicit in persistence. A final mean-only
student cannot be advertised as a calibrated joint-count model because its latent
emissions/gates were initialized from a circuit. Keep teacher circuit likelihood
queries as a separately identified fitted model, or fit and evaluate a declared
joint-plus-mean final objective. Do not silently combine scores and claim the
pure mean optimum is unchanged under misspecification.

## 7. Finite prototype interface and complexity

The agreed numerical core is:

    parent: int[V], parent[0]=-1, 0<=parent[v]<v for v>0
    leaf_nodes: int[N], unique, covers exactly the graph leaves,
                row i corresponds exactly to native support i
    log_root: float[K], normalized
    log_transition: float[V-1,K,K], normalized over last axis
                    row v-1 is child v; axes are parent state, child state
    log_rate: float[N,K,G]

Validate one connected rooted tree, finite parameters, unique leaf/support IDs,
panel order and normalized probabilities. The pure kernel should expose
`log_prob(counts, observed)`, `prior_marginals()`, `mean(gene_indices)`,
`posterior(counts, observed)`, and target-disjoint `conditional_mean(...)`.
The H-only estimator exposes `fit`, `infer`, `query`, `predict`, and no-pickle
save/load with fitted preprocessing, catalogue and ancestry. Teacher operations
are separate from `infer(ImageCase)` so deployment cannot accidentally obtain RNA.

An implementation can compute posterior marginals using explicit messages or
autograd derivatives of log Z with respect to normalized log probabilities.
Explicit formulas give an independent small-case reference. For N supports,
G genes and K states, likelihood work is O(NGK+VK^2), excluding image features.
Streaming genes accumulates N-by-K leaf evidence before one tree pass. H-only
mean querying costs O(VK^2+NG_query K), with no sample averaging. Dense requested
output still costs at least O(NG_query). F teachers add real training/IO costs;
this proposal is primarily about data efficiency, not a current speed claim.

Do not initialize all state profiles identically: identical d makes the latent
states exchangeable and can produce a permanently symmetric collapsed solution.
Use small deterministic seeded asymmetric offsets or fitting-only initialization,
then preserve that seed. Count rates must remain mathematically positive and
finite; reject overflow rather than clipping it silently into a different model.

Minimum behavior checks: exhaustive latent enumeration on a tiny tree versus
messages; analytic edge/root/leaf scores versus autograd; missing NaN excluded and
observed zero included; all-missing likelihood zero; H-only prior mean equals
enumeration; posterior query excludes targets; root/leaf ordering and normalized
marginals; fractional soft labels kept outside the native integer contract; exact
fitted persistence. These establish computation, not scientific utility.

## 8. Public-data supervision, key comparisons and losing regimes

Paired H&E plus native counts are sufficient for the initial model. No cell
annotation, regulatory graph, scRNA reference or new assay is required. A tree is
a computational factorization over measured supports, not inferred finer truth.

Project public-data records dated 2026-10-12 identify CRC GSE280315 (native 8 um
counts with H&E) and hippocampus GSE264692 (H&E capture areas with donor grouping)
as relevant routes. The attempted current GEO reads were blocked; those detailed
availability/count claims remain the earlier project's checked snapshot, not a
fresh verified download. Existing HER2ST fixtures can exercise the adapter but
remain repeatedly adaptive development. The algorithm needs enough independent
training groups to cross-fit teachers meaningfully. Several slides from one
patient cannot substitute for that requirement.

Heterogeneous observed panels are marginalized coherently by the teacher.
Cross-panel borrowing still requires overlap and stable shared states. Entirely
disjoint panels with no bridge observations do not identify cross-panel molecular
dependence. Different assays do not share captured-count units merely because
gene names match. Start with one assay/support contract; source-specific emission
heads would require a declared target-assay deployment contract later.
Ignoring absent entries presumes a fixed/ignorable observation mask for the
declared retained target. If count-dependent filtering determines availability,
the learned distribution is conditional on that retention or needs its selection
model; circuit marginalization alone does not remove selection bias.

One useful first comparison should distinguish the following mechanisms, without
turning this into a new large benchmark:

* Same H features and similar capacity, direct native-count MLP or 0.8 mean model.
* Same tree/mixture mean parameterization trained only on raw proper mean score.
* Direct neural conditional circuit trained on the masked joint likelihood.
* Patient-cross-fitted molecular teaching into the same mean learner, compared
  with raw supervision and a simple molecular denoiser teacher.

The primary endpoint remains a raw native-count mean outcome, patient balanced.
Joint log probability and any clinically motivated program-region event are
secondary unless the user selects a different primary capability. If the circuit
only improves density while mean accuracy and paired-data efficiency remain
unchanged, the advertised primary mechanism has not succeeded. If a flat mixture
or simple denoiser explains the gain, retain the useful simpler method and revise
the attribution.

The most important losing regimes are image-invisible molecular states, too few
patients for cross-fitting, capture-driven latent states, imperfect tree
factorization, panel-disconnected supervision and rare program shrinkage. Graph
partitions can invent boundaries: a finite mixture of several H-only trees can
reduce this artifact while retaining exact finite summation, but that is a later
motivated repair, not a mandatory added module. Latent labels and graph edits
remain statistical descriptions. No causal gene perturbation is claimed.

## 9. Difference from 0.8 and present completion boundary

0.8 learns a fixed-feature-to-log-mean coefficient matrix under a nuclear ball;
its coefficient problem is convex and its exact SVD gap certifies fitting
optimization. This proposal learns a conditional distribution over hierarchical
latent tissue configurations, uses exact marginalization and posterior teaching,
and has nonconvex parameters. It exchanges 0.8's convex optimization guarantee for
a structured sharing and supervisory mechanism. Its mean can also be represented
by sufficiently large generic predictors; representational non-absorbability is
not the claim. Useful finite-data gain is the open hypothesis.

This note supplies the mathematical model, gradients, lawful training/deployment
split, cross-fitting algorithm, query limits, complete first core interface and
constructive failure response. Root owns implementation and testing; this note
does not claim those are complete. The final scientific mainline remains the
user's decision. No real scientific fit, server computation, installation,
dataset download, field-wide priority claim or clinical efficacy result was made.
