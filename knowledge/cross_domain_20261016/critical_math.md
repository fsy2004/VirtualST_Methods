# Critical construction: fixed spatial second moments

2026-10-17; review of the 2026-10-16 cross-domain packet. Symbolic construction,
not a scientific fit or final mainline choice. Requested critical-reasoning route:
gpt-6-astra/ultra; hidden runtime identity is not independently attested. Sources
were inherited at their recorded reading depth from `st.md`, `math.md`, `ai.md`
and `clinical.md`; this review did not independently reread all originals.

## Decision

**Proceed with a precisely defined direct query estimator as the minimum
algorithmic target. Do not yet privilege the lognormal operator.** One fixed
chemokine–T-lineage neighbor query does not provide a mathematical advantage for
a coherent field over a direct regressor given identical image information.
The credible operator hypothesis is sharing across several genuinely useful
queries or substantially cheaper deterministic expectation evaluation than a
joint generator. Neither benefit has been measured; neither is supplied by
renaming the output or by the factorial correction, which is zero for the proposed
disjoint-program, distinct-support pairs.

A constructive alternative is a **mean-preserving nonnegative finite-atom
moment model** below. It repairs a real representational defect of the lognormal
family, retains analytic queries, and can be compared without changing the target.
Its finite-data advantage is conditional, and a matched factorized direct model
can share the same advantage. This is a known-foundation method candidate, not a
new-model or first-moment-learning-principle claim.

## 1. Exact target, observation law and proper score

Index base measurements by native support and measured gene. Let H include only
legal image/geometry information, Lambda be nonnegative **captured intensity**,
and a,b be fixed nonnegative weights on that base vector. Define

    Q_ab(Lambda) = (a^T Lambda)(b^T Lambda),
    F_ab(H) = E[Q_ab | H],
    T_ab(Y) = (a^T Y)(b^T Y) - a^T diag(Y)b.

**[Derived identity; standard foundation]** It suffices that
E[Y|Lambda,H]=Lambda and Cov(Y|Lambda,H)=diag(Lambda). Conditional independent
Poisson capture is sufficient, but stronger than necessary for this identity.
Then E[T_ab|Lambda,H]=Q_ab and E[T_ab|H]=F_ab. Arbitrarily overlapping programs
or regions use the same base-vector correction; distinct region names do not
remove overlap. Different native supports, or disjoint genes at the same support,
have zero correction.

For a fixed H-only kernel K and programs A,B, sum these products with the declared
normalization: T_K=sum_ij K_ij T_iA,jB / sum_ij K_ij, and likewise F_K. Require a
positive denominator; an empty query is unavailable, not zero. Provided the risks
exist,

    E[(f(H)-T_K)^2 | H] = (f(H)-F_K(H))^2 + Var(T_K|H).

Thus an independent evaluation loss difference between two frozen predictors
targets their difference in conditional-mean squared error. The same difference
also equals their risk difference against the realized latent Q_K: its irreducible
conditional variance cancels too. Finite fourth moments are sufficient for the
usual product-risk integrability; second moments alone are insufficient.

**[Limits]** Shared capture Y|X,S ~ Poisson(S X) makes the corrected target involve
E[S^2 X_i X_j|H]. It does not recover biological coactivity or separate capture
from biology. With residual measurement covariance Sigma, the residual bias is
a^T E[Sigma-diag(Lambda)|H]b. Unknown technical variation cannot be removed by
calling it a latent state. Without the measurement premise, E[T_K|H] remains a
well-defined observed-assay query and must be labeled accordingly. Do not change
it through target-library normalization, clipping or response-dependent weights.

Every nonzero-weight gene on every participating support must be observed. A
complete-case query estimates its specified observable-support population; it
does not identify the omitted full-slide query without a missingness model.
Zeros remain observations. Gene absence and NaN are not zero. Masks and support
eligibility must be fixed in the prospective contract; outcome-selected inclusion
invalidates the simple population interpretation.

**[Different estimands]** F=mu_A mu_B+Cov(Gamma_A,Gamma_B|H). Means do not determine
F; F does not determine a threshold probability. For example, X~Bernoulli(1/2)
and X' taking 0,1/2,2 with probabilities 1/4,2/3,1/12 both have E[X]=1/2 and
E[X^2]=1/2, but P(X>3/4)=1/2 versus 1/12. Setting both programs to the same X
gives identical first and second moments with different joint exceedance events.
An expected neighbor product is neither a contact event nor a cell interaction.

## 2. What the lognormal construction earns and where it fails

For flattened support-program index l,

    Gamma_l = mu_l exp(Z_l-C_ll/2),  Z|H ~ N(0,C),
    C_lm = kappa(s_l,s_m) u_l^T u_m,
    M_lm = mu_l mu_m exp(C_lm).

**[Valid construction]** A PSD spatial kernel and Gram loadings make C PSD by the
Schur product theorem; this supplies a genuine nonnegative joint law. The query
kernel K and covariance kernel kappa are different objects. Native adjacency is
a legal query kernel but its matrix need not be PSD. A Gaussian kernel on native
Euclidean lattice coordinates is one valid covariance choice; arbitrary graph
distance functions or hard truncation to adjacent edges are not automatically
valid. Evaluating only selected entries of a valid full kernel does not truncate
the underlying law.

Signed loadings permit negative cross-covariance. Nonnegative loadings with a
nonnegative kappa force M_lm>=mu_l mu_m and would exclude anticorrelation.
All-zero loadings give zero loading gradients: dC/du=0 there. Use a fixed small
nonzero initialization if fitting this model; evaluate the exact zero-loading
mean-product model separately. Bounded loadings restrict the model and prevent
arbitrarily large exponentials; they are not evidence of true bounded variation.

**[Exact representational counterexample]** Let B~Bernoulli(1/2),
Gamma=(B,1-B). Both means are 1/2, both variances 1/4, and M_12=0. A lognormal
fit matching these marginal moments must have C_11=C_22=log(2). PSD implies
C_12>=-log(2), so M_12>=1/8. It cannot approach the true zero while retaining
those diagonal moments. Inflating unobserved variances is not a repair of a
model advertised as matching the marginals. In general its lower bound is

    M_lm >= mu_l mu_m exp[-sqrt(C_ll C_mm)] > 0.

The disjoint-program restriction repairs overlap liftability, but not this
restriction. For overlapping programs, the hub's exact example W=[[1,0],[1,1]]
and M=[[4,2],[2,8]] violates Gamma_2>=Gamma_1 despite defining a valid
program-level lognormal law. Gene-level atoms/factors are required to preserve
such deterministic program relations; matching program means is insufficient.

**[Identifiability limit]** Fitting only AB neighbor entries leaves the rest of
the field, including diagonals, unidentified. An AB block U_A U_B^T is an ordinary
bipartite low-rank factorization: it always has the PSD Gram completion formed
from the concatenated factors. Without diagonal/other-query constraints, its
advertised PSD coherence need not impose an additional useful restriction on
the queried cross-block. A full operator cannot be inferred merely because a
parameterization supplies one. Additional diagonal targets must be charged as
supervision and supplied to the direct control too.

## 3. Constructive repair: mean-preserving positive atoms

Let R be a small prespecified number of latent atoms. Shared H-only functions
produce p_r(H)>0 with sum_r p_r=1 and nonnegative a_lr(H). Normalize

    d_l = sum_r p_r a_lr > 0,
    v_lr = a_lr/d_l,
    P(J=r|H)=p_r,
    Gamma_l = mu_l v_lJ.

Then, exactly,

    E[Gamma_l|H] = mu_l,
    M_lm = mu_l mu_m sum_r p_r v_lr v_mr.

**[Derived construction]** This has compatible first and second moments of an
actual nonnegative finite law, including a PSD covariance. Equivalently its
augmented moment matrix is a convex sum of
[1;Gamma^(r)][1;Gamma^(r)]^T; merely checking that M is positive and PSD would
not ensure compatibility with an independently supplied mean. For fixed atom
values the moment outputs are linear in p; jointly learning atoms or neural p
is not a convex optimization problem.

With p=(1/2,1/2), v_1=(2,0), v_2=(0,2) and mu=(1/2,1/2), this model represents
the exclusion counterexample exactly. Exact zeros require a nonnegative mapping
allowing zeros, such as projection onto a simplex; softplus atoms approximate
them but do not attain them. Keep d_l positive. A fixed lower bound on p limits
the largest representable relative moment to 1/min_r p_r and is an explicit
bias choice. R controls a low-rank moment restriction and cannot represent every
spatial covariance. A single shared J supplies global dependence; it does not
establish local biological latent states.

For overlapping gene programs, put the atoms at base gene-support level and
form every program/region by its fixed linear map. Then means, pair moments and
all exact additive identities agree automatically. This costs more than the
disjoint-program first slice and does not infer unmeasured genes. The reference
mean bridge E[Lambda|H]=B beta(H) does not imply Lambda=B X: the off-panel identity
M_Q=R M_A R^T needs a suitable realization-level or second-moment bridge in
addition to B_Q=R B_A.

### Complete fitting and deployment contract

1. Use fixed measured programs, native geometry, image features and source roles.
   Fit mu on fitting sources with a proper mean score, for example
   sum_l(mu_l-Z_l log mu_l). Its mean propriety does not require a weighted
   program sum Z to itself be Poisson. Freeze the identical mean checkpoint for
   every second-stage arm; any nuisance cross-fitting uses the same source
   boundary and final-refit rule for all arms.
2. Define the actual finite query bank and weights before comparative outcomes.
   Optimize the source-balanced risk

       L(theta)=sum_d w_d sum_q w_dq
                [sum_lm K_dq,lm M_theta,lm(H_d)-T_dq]^2.

   Kernel normalization is included in K. Fix scales using fitting data only.
   Add marginal-diagonal queries only as a declared multi-query target and give
   their labels/weights to all matched controls. A regularizer changes the
   finite-sample objective; it does not inherit unrestricted risk optimality.
3. Use ordinary differentiation through the atom normalization and analytic
   contraction. Initialize atoms distinctly with one prespecified deterministic
   small perturbation. At all a_lr=1, the first-order change in the normalized
   M vanishes because sum_r p_r dv_lr=0: this collapse is stationary for the
   covariance directions, just like all-zero lognormal loadings. Keep the
   collapsed mean-product prediction as its own control.
4. Persist fitted image transforms, mu, atom/gate parameters, gene definitions,
   source ancestry, native support and query rules. Deployment computes these
   from H and geometry, then the analytic moment contraction; no target RNA,
   target library size or patient-specific posterior enters it. Computing E
   requested pairs costs O(E R), plus feature/parameter evaluation. Store O(N P R)
   atom values; a dense (NP)^2 matrix and sampling are unnecessary. General
   whole-slide queries still cost according to their pair sparsity.

This is a complete proposed estimator, not an implemented model. Its strongest
motivation is handling a fixed bank of additive molecular queries under limited
data while allowing exclusion; for one scalar query its structural burden may
have no practical return.

## 4. A real statistical advantage exists only under a testable restriction

**[Derived finite-dimensional benchmark]** At a fixed H, suppose q noisy moment
estimates average n independent observations, with E[t]=m and Cov(t)=Sigma/n.
Let P project onto a *known* r-dimensional linear sharing space. Then

    E||Pt-m||^2 = ||(I-P)m||^2 + tr(P Sigma P)/n.

If m lies in that space, sharing removes tr((I-P)Sigma)/n of variance. For
isotropic noise this gives r sigma^2/n instead of q sigma^2/n. Off-space bias
can reverse the benefit. The n units in this argument are independent draws,
not overlapping edges from one slide; learned image features and estimated
sharing spaces add further error. A related convex-set projection inequality
requires the true moment vector to belong to the specified closed convex set;
the nonlinear lognormal/learned-atom family does not inherit it automatically.

This is the legitimate possible data-efficiency mechanism. It is not a universal
operator theorem: a multitask direct regressor with the same factor sharing can
obtain it. For q=1 there is no cross-query dimensional reduction. For the current
single AB query, no representational or statistical domination of a strong direct
estimator has been established. Coherent answers to *additional* queries would
be a useful capability only if those queries are fixed, supported and tested;
post hoc query expansion would not demonstrate it.

**[Exact cost statement, conditional on the fitted model]** Analytic contraction
has no Monte Carlo error. A sample average of a joint generator's Q has variance
Var_model(Q|H)/S after S independent draws. This can matter for query accuracy or
large query banks. It is not a demonstrated speedup over STFlow's actual inference
or over direct regression, which is also deterministic. Charge representation
learning, all query-label formation, optimization and common feature costs.

## 5. The smallest fair rival and useful next algorithm

For the same frozen means set Q_mu(K)=sum_lm K_lm mu_l mu_m. Fit

    f_direct(H,K)=Q_mu(K)+z(H,K)^T beta,
    beta=argmin_beta sum_dq w_dq [z_dq^T beta-(T_dq-Q_mu,dq)]^2
                             +lambda ||R beta||^2.

Use an intercept, Q_mu, the same ROI/full-image context, pooled program-side image
features, and kernel-weighted cross-program image outer products in z. For an
oriented A-to-B query preserve orientation; symmetrize only if the query is
symmetric. Fit scaling/ridge inside the training boundary. Add a same-input,
comparable-opportunity residual MLP before attributing nonlinear benefit to
coherence. If enforcing positivity, apply the same declared output rule to every
eligible model. Ridge residual fitting is a proper direct F objective because
the target is T-Q_mu; it is not a fitted-mean-centered covariance pseudo-label.

Avoid an easy but misleading repair: replacing that label with
(Z_A-m_A)(Z_B-m_B) minus the overlap correction. Its conditional expectation is
Cov(Gamma_A,Gamma_B|H)+(mu_A-m_A)(mu_B-m_B), which is useful for a covariance
estimand but is not T-m_A m_B. Adding m_A m_B back has first-order mean-estimation
error and does not preserve the exact raw-F risk identity. Do not silently grant
this control-variate construction an oracle-mean guarantee.

Match the supervision granularity. If the field trains on every local edge, its
direct rival must also see those edge labels and pair/context features, then
aggregate. If the intended endpoint and training loss are ROI-query risk, both
must train on that same query bank. Edge-wise squared loss and squared loss of an
edge average have different finite-family optima; neither can be substituted
without disclosure. Many deterministic labels from the same Y are not new data.

**Next implementation target:** a pure query-label/mask/overlap and contraction
interface, the fixed-mean residual ridge baseline, and a small numerical comparison
of the lognormal and mean-preserving atom readouts on constructed laws. These
checks must include the exact exclusion case, a positive lognormal case, a
redundant overlapping program, empty/missing queries, initialization gradients
and exact reload. This authorizes no scientific fit by itself. A structured
learner should proceed to a real test only with a fixed multi-query/cost hypothesis
that could improve on this direct interface; a single-query direct estimator
remains a legitimate useful known-route candidate.

## 6. Position against the two other mathematical routes

**[Source claims and live code]** STFlow (ICML2025) already learns a whole-slide
joint law; program diffusion arXiv:2608.14330v1 already generates H-conditioned
cNMF programs; LLP-MM arXiv:2610.21262v1 already trains factorial label moments
under conditional label independence. Their source/version/reading limits are
in `st.md`. No new general moment principle or first joint-spatial output follows
here. Matched STFlow query readouts are a later strong comparator if the cheap
direct comparison supports the target.

The AI packet's exact aggregate-event likelihood/Markov automaton is technically
coherent for its stated path/event and exact count observations. It can change
the *required supervision* if genuine aggregate labels and local joint anchors
exist. Existing `molecular_circuit.py` already exactly marginalizes native Poisson
counts, `molecular_field.py` supplies H-conditioned state gates/rates, and
`tree_precision.py` already compiles categorical-tree covariance. An event/count
query extension of that family is therefore the necessary nearest local rival.
The four-support counterexample in `ai.md` proves that all unary probabilities
and the entire total-count law can still fail to identify adjacency events.
Local joint anchors or a disclosed restriction must resolve that ambiguity.
Aggregate labels synthesized from full ST do not demonstrate lower assay cost.
Thresholding also introduces an extra clinical/assay definition. Without a real
weak-observation resource or distinct supported event use, this route is less
ready than the direct observed-query target. Old teaching/precision failures
concern their evaluated mean objectives; they neither establish event utility
nor refute every later query extension.

The mathematics packet's coupling LP is the appropriate companion when only
unpaired reference marginals and paired anchors are available. It reports
functional sensitivity over admissible H–RNA couplings; entropy cannot identify
the missing coupling. A one-support scRNA reference does not supply a spatial
state distribution. Pointwise LP intervals for different queries can be attained
by different couplings and must not be presented as one joint attainable map.
JN2009's known-linear convex-model theorem does not transfer to estimated
references/neural bridges. The LP is a useful information diagnostic and may
guide measurement choice, but no narrow-set or paired-data benefit is currently
established. It cannot supply missing clinical gene labels for this supervised
second-moment test.

## 7. Information receipt and finite stopping rule

**[Observed metadata, no count rows read]**
`work/research_hub_20261016/clinical_query_header_receipt.json` records all six
proposed genes absent from the old 128-gene panel. The eight raw headers contain
all six except A1, which lacks CD3E. Header presence does not establish usable
counts. Do not drop CD3E, substitute genes, exclude A1 or treat it as observed
zero. A new explicit program/panel/complete-query mask and source-role contract
is required before any scientific test. The current fixed clinical query is
therefore **not ready under the old contract**.

`manifests/m1_her2st_geometry_v001.json` defines Manhattan-one native lattice
adjacency and has null scanner_mpp/capture diameter/area. Use lattice steps only;
nominal pitch does not establish a micrometer band or cell contact. The eight
HER2ST cases remain adaptive material with unresolved patient aliases. No
independent confirmation has been created, and this review performs no fit.

After that contract is resolved, the smallest informative scientific test is
one prespecified observed native query, identical means/features/folds, and
source-level paired risk differences among mean product, direct residual
ridge/MLP, and one chosen structured readout. Give all arms the same additional
diagonal/query labels if used. Include an H-only composition/constant residual
control; use composition-preserving spatial rearrangements as diagnostics only,
since arbitrary permutations need not be exchangeable biological nulls.

If direct regression matches or beats the field at the declared cost, retain the
direct query estimator and stop the operator-specific superiority claim. If the
field's gain disappears after equal supervision/context or is only global mass
recalibration, reject its proposed sharing mechanism. If mean products are already
adequate within the prospectively chosen useful-effect margin, stop expanding
the coactivity route. That margin and cost budget require a concrete research use;
no numerical clinical threshold is established here. Do not rescue outcomes by
changing genes, kernel, rank or data roles. A favorable adaptive result would
justify further development, not clinical validation or a final mainline decision.

## Claim/source ledger

| Statement | Type | Evidence/boundary |
|---|---|---|
| Unbiased corrected moment and proper query score | Own derivation of standard moments | Explicit second-order measurement assumptions and finite risk |
| Lognormal exclusion lower bound; atom repair; stationary collapse | Own exact algebra, independently checked by mathematics delegate | Representation/computation only; no tissue result |
| Sharing variance reduction | Own finite-dimensional calculation | Known correct sharing space and independent observations; no neural or donor-count guarantee |
| Substantial query/data/cost improvement | Unmeasured conjecture | Must exceed direct equal-information estimation and total-cost controls |
| Joint ST generation and factorial label objectives already exist | Source claims from primary-reading packet | [STFlow](https://proceedings.mlr.press/v267/huang25t.html), [program diffusion](https://arxiv.org/abs/2608.14330v1), [LLP-MM](https://arxiv.org/abs/2610.21262v1); exact reading receipts in `st.md` |
| Convex functional estimation and dependence-sensitive bounds | Source theorems with restricted premises | [JN2009](https://www2.isye.gatech.edu/~nemirovs/AnnStat_Saddle_2009.pdf), [Zhang–Richardson](https://arxiv.org/abs/2405.08806v2); `math.md` supplies theorem locators |
| Clinical motivation, not conditional-covariance advantage | Source observations plus proposed transfer | [Wu2021](https://doi.org/10.1038/s41588-021-00911-1), `clinical.md`; no response/contact/causal claim |
| Exact aggregate likelihood alternative | Source transfer plus specified chain derivation | [LLP-PVC](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6fc46679a7ba2ec82183cf01b80e5133-Abstract-Conference.html), `ai.md`, existing molecular source inspected |

No new source breadth, download, installation, dataset row inspection, scientific
fit, code edit, canonical/index edit or Git staging was performed for this review.
