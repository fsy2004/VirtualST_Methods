# D: patient-grouped predictive-risk selection

2026-10-17 | D234 / PLAN8.00 / LITERATUREV003 | bounded original-source reading.
Scope: exactly two studies; source metadata, access and hashes are in
`literature/cross_domain_20261016/v012_fusion/risk_sources.jsonl`.
This supplies foundations and a task-specific training contract. No fitting,
implementation execution, project-outcome analysis, card, panel, numerical grid,
new threshold or final scientific-mainline choice was made.

## Original sources and what they establish

**F18.** Franceschi, Frasconi, Salzo, Grazzi and Pontil (2018),
[Bilevel Programming for Hyperparameter Optimization and Meta-Learning](https://proceedings.mlr.press/v80/franceschi18a.html),
PMLR80:1568-1577. Read main Secs2-4, Eq1-10, Algorithm1, Theorems3.1-3.2 and
Remark3.3; read supplement AppendicesA-B and the limitation in AppendixC. These
are targeted original-method/theory reads, not a code audit or exhaustive paper audit.

Their exact formulation is

    f(lambda) = inf{E(w,lambda): w in argmin_u L_lambda(u)}.

Their finite-dynamics alternative is

    w_0 = Phi_0(lambda),  w_t = Phi_t(w_{t-1},lambda),
    f_T(lambda) = E(w_T(lambda),lambda).                    [Eq5-6, PDF p3]

State includes optimizer auxiliaries when needed. Smooth dynamics support
forward/reverse differentiation; finite early stopping also defines a learning
rule in its own right. Exact convergence requires compact Lambda, jointly
continuous objectives, unique inner minimizers, bounded minimizer map, a uniform
Lipschitz condition for E and uniform inner convergence [Theorem3.2, PDF p4].
Strong convexity with uniform smoothness/curvature bounds is one sufficient route
[Remark3.3, p5]. AppendixB stacks fold-specific models and averages validation
loss [supplement pp11-12]. AppendixC explicitly separates better optimization
of f from better test performance. These conditions are unestablished for our
nonconvex fused learner. No theorem is transferred as its guarantee.

**CT10.** Cawley and Talbot (2010),
[On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html),
JMLR11(70):2079-2107. Read Secs4.1,4.4,5,5.1,5.3 and their surrounding
protocol definitions; inspected Table8's setup. No source-code execution or
reproduction was done. For a fixed hyperparameter vector theta their unnumbered
identity [p2086, PDF p8] is

    E_D[(g(theta;D)-G(theta))^2]
      = (E_D[g(theta;D)]-G(theta))^2 + Var_D[g(theta;D)].

They empirically demonstrate selection-criterion overfitting and evaluation bias;
model selection belongs inside each evaluation trial [Sec5.1, p2095]. Tuning on
all data before later resampling retains information about eventual test data
[Sec5.3, pp2102-2103]. Few controls can still overfit. This does not prove a
patient-grouped protocol unbiased in our setting, give a small-cohort confidence
bound, or establish a VirtualST benefit.

## Our finite D object

The following is OUR application of these foundations and the D234 information
contract. Neither study tested histology-to-expression, patient aliases, banks,
native support maps, molecular teachers or this generative model.

Let F be fitting patient/source groups after conservative alias consolidation;
Q is a genuinely held deployment/evaluation group set, excluded from every fit
below. A group contains all its slides, spots and aliases. A spatial spot split
does not create new independent patients. Define inner selection folds V_k in F
and T_k=F\V_k. This note fixes no actual identities, counts or fold choice.

For each predeclared small control vector alpha, define the actual finite
algorithm, including initialization, seed, optimizer, stopping and resource rules:

    S_{k,alpha} = FiniteFit_alpha(T_k; seed, budget, init),
    mu_{k,alpha,p} = Predict(H_p,W_p; S_{k,alpha}), p in V_k,
    r_{p,alpha} = Sum_{(i,g) in O_p} (Y_pig-mu_pig)^2 / |O_p|,
    Rhat_F(alpha) = (1 / number_of_validated_groups)
                   * Sum_{p in union_k V_k} r_{p,alpha},
    alpha_hat = declared_tie_rule(argmin_{alpha in A} Rhat_F(alpha)).

This displayed score assumes one held prediction per group; repeated folds need
an explicit within-group aggregation before the group mean. O_p and any slide,
gene or support weights must be declared. Averaging cases directly can overweight
a patient with more slides; averaging all spots overweights denser groups. Empty
observed sets cannot silently contribute zero. Raw native-count MSE is the direct
risk; joint-score improvements cannot replace it. The finite inner objective is
the D234 patient-equal mean loss plus declared auxiliary bound and penalties.

A is a small explicit list of strengths for shared/residual structure, adapter,
reference contribution and auxiliary joint loss. Record the literal candidates
and realized cost; do not label enumeration a learned hypernetwork, hypergradient,
or exact bilevel solution. Zero-strength branches are allowed by the construction;
this reading selects no actual alpha. Fixed seeds/budgets make the compared
algorithms auditable, not converged or equally optimized. Charge every candidate,
fold, failed attempt, preprocessing fit and final refit.

## Fold fit identities and retrieval exclusion

1. **Selection fold:** fit Q_k (panel), learned transforms, molecular teacher if
   present, bank and model using T_k only. V_k RNA enters only r_{p,alpha} after
   H-only predictions. Q RNA enters none of this. Fixed external transformations
   may be reused only with declared provenance and actual independence. An
   alpha-independent fit object may be cached within the SAME allowed T_k; this
   does not authorize a full-F cache across different folds.
2. **Training query p in T_k:** remove the complete p/alias group BEFORE fitting
   bank-dependent molecular transforms/teacher/prototypes and constructing its
   query bank: B_{k,-p}=BuildBank(T_k\{p}). Filtering keys only after a full-T_k
   molecular fit is weaker: its fitted statistics can still depend on p RNA.
   Record member IDs AND fit-ancestor IDs to distinguish these cases. The common
   panel and shared query/key/decoder parameters theta may legitimately learn
   from T_k training labels, including training-query p. They are not
   leave-patient-out model weights. Strict exclusion applies to bank-derived
   molecular statistics/values and their fit ancestors, not to this supervised
   model training. If B_{k,-p} is empty, use the exact trained H-only
   fallback; do not quietly restore self references.
3. **Validation query p in V_k:** retrieve only from B_k built on T_k and use its
   saved coordinate system. No p RNA, library size, posterior q, RNA-derived
   teacher target or validation-driven scale update enters Predict. Validation
   geometry/H and legal W are allowed. Refresh trainable image key projections
   according to the actual current parameters; stale index reuse changes the
   algorithm and cannot be hidden inside the hyperparameter story.
4. **Final refit:** after selecting alpha_hat, rebuild the panel/transforms/teacher,
   bank and model on ALL permitted F. During this refit the same full-patient
   training-query bank exclusion applies. Persist the final F bank, identity maps,
   transforms, panel, support convention and selected model. This final common
   coordinate system replaces neither fold states nor their risk records. Q RNA
   stays unavailable, including for final bank normalization. A deployment query
   overlapping F/aliases must still be excluded or rejected under a declared rule.

Strict train-query bank exclusion may require multiple fit objects and more work
than a single bank plus masks. This is an explicit computational implication,
not an instruction to run additional experiments here. Per-case variational
posteriors use training RNA only; they are omitted from the exported predictor.

A real learned panel must be rebuilt within each boundary. If panels differ by
fold, specify the evaluated gene target and aggregation so risk values describe a
well-defined algorithm/task. A genuinely predeclared fixed panel is acceptable
when that is the actual scope; a fixed constructed panel cannot demonstrate
fold-learned panel behavior. No held-RNA intersection or retrospective gene choice
may make the fold panels appear comparable.

## Finite dynamics, implicit gradients and uncertainty

For an optional future differentiable rule, the chain rule through smooth finite
updates is J_0=dPhi_0/dalpha,

    J_t = (d_w Phi_t) J_{t-1} + d_alpha Phi_t,
    d_alpha E(w_T,alpha) = partial_alpha E + J_T^T grad_w E.

This is a deduction from the finite algorithm, not a new theorem. Bank/panel
selection, stop/reject branches and nearest-neighbor discontinuities need their
own treatment; silently stopping their gradients differentiates a different
program. For a locally smooth isolated stationary solution with nonsingular
Hessian, implicit differentiation instead gives

    d_alpha E(w_star,alpha)
      = partial_alpha E - (nabla^2_{w,alpha} L)^T
                            (nabla^2_{w,w} L)^(-T) grad_w E.

That local formula needs stationarity, differentiability and invertibility and
does not establish a global inner optimum. It is not the derivative of an
arbitrary capped AdamW trajectory. No such computation or assumption check was
performed here; the first bounded explicit-grid implementation needs neither.

Rhat_F is a noisy, selection-used quantity. Report its patient vector, paired
candidate differences under matched folds, dispersion and actual group count.
Spots/genes are not independent replicates for patient uncertainty. Overlapping
training folds also prevent treating fold scores as independent draws. Any
resampling interval needs its own patient-group and selection-aware definition;
no nominal confidence or optimality certificate follows from this note. With
very few patients, resolution and stability can remain poor even for a small A.

For evaluation of the COMPLETE selection algorithm, each additional evaluation
split would have to repeat selection/preprocessing inside its training portion.
Its held RNA is scored only after that split's predictions. Such nesting addresses
within-protocol selection leakage; it does not erase previous adaptive use of the
same patients, identify causal effects, establish source transport, or create
independent confirmation. A later untouched study remains a distinct evidence
stage. This record releases no study or larger search.

## Source QA and completion

Critical equation/page QA used actual local PDF renders: F18 main PDF pp3-5 and
supplement pp11-12; CT10 pp2086,2094-2095,2102 (PDF pp8,16-17,24).
F18 Sec3 contains a prose `arg max` typo while Eq2/7 and the argument specify
inner minimization; the equations and complete assumptions control this reading.
The initial CT10 pdftoppm render omitted Symbol glyphs; TeX Live pdftocairo
rendered theta and the variance identity legibly, cross-checked against extracted
text. Both renders are preserved locally; the defective render was not treated as
complete equation evidence. The publisher supplement is a 12-page combined PDF,
not a separate two-page-only file. Exact permissive-license versions were not
established from the paper pages; access/rights limits remain explicit in JSONL.

Status: COMPLETE_STOPPED. Exactly two original-study records. All writer/helper
and paper-download/text-extraction/render processes launched by this delegate are
terminal; no children were spawned. No author/model code imports or execution,
numerical fitting/tests, server/GPU/data/weights/features/biological pixels,
credentials/contact, app-chat messages, canonical/shared-index or Git operations.
Only this new MD, its new JSONL and ignored `work/.../v012_fusion/risk/**` were written.
