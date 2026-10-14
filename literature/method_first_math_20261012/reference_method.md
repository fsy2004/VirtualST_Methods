# Reference-space and predictive-subspace alternative

2026-10-12. D156 / PLAN5.31. Independent reference package. Sole repository `C:/Users/fsy/Desktop/VirtualST_Methods`; root owns integration and Git. Requested `gpt-6.1-sol/ultra`, no fallback; independent runtime identity is unavailable. Full mandate and current PLAN were read separately and completely before the operative rules, state, D153–D156, protocol and defect map. Symbolic construction/source reading only.

## Recommendation and status

The stronger alternative to investigate is **allocating the molecular representation to H&E-predictable variation, while marginalizing RNA variation that the image cannot determine**. Its primary prospective capability is native-support prediction correctness at a smaller predictive rank, potentially improving the cost–quality tradeoff. Fixed-bank convex-hull escape is a secondary conditional opportunity. The observations below do not establish that either mechanism causes current errors.

A concrete count model and fitting algorithm are specified below. Its statistical building blocks are established predictive reduced-rank regression, task-driven dictionary learning and Poisson-lognormal factor regression. The probabilistic model is a constrained direct transfer of those families; mean centering is a reparameterization. This package does **not** establish a major new estimator. The useful unresolved task contribution is whether separate predictive/private rank allocation and removal of RNA-realization alignment correct an important VirtualST deficit. Established mathematics does not disqualify a useful substantial improvement; equally, this assembly cannot be called new mathematics merely because it has a new application name.

## What is documented, and what is conjectured

| Source | Current source-supported fact | Mechanism interpretation and boundary |
|---|---|---|
| [Program-space diffusion](https://arxiv.org/abs/2608.14330), v1 p4 and p7 Table1 | Training-only cNMF/NNLS basis is fixed; at 2,000 genes, all-gene PCC is .054 versus .184 for its RNA-access NNLS oracle in the same Pearson-residual target space | The latent-prediction gap is documented. The oracle uses target RNA and is a reconstruction diagnostic, not an attainable H&E ceiling. RNA-optimal factors being poorly predictable is a hypothesis; encoder information, loss, target transform and sampling also matter. |
| [HyCLoST](https://papers.miccai.org/miccai-2026/0480-Paper3824.html), official MICCAI2026 p3–4 | Deployed predictions average retrieved training expression vectors | Convex-hull restriction is exact for this average. Harm occurs only where a useful target lies outside the bank range. Hyperbolic alignment changes neighbors, not the averaged output range. |
| [FOCST](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014762), published PLOS2026 p8 | Retrieval/interpolation is deployed; ZINB and autoencoder decoders serve training | Bank-span restriction follows for a linear combination. Its weight sign/normalization was not code-audited here, so no unconditional convex-hull claim is assigned. |
| [GenST](https://proceedings.mlr.press/v316/wood26a.html), PMLR316/wood26a p5–8 | Learnable cross-modal codebooks and a nonlinear gene decoder already exist; joint image/RNA self-reconstruction, expression cross-reconstruction and latent/coefficient alignment are trained together. GenST leads three author cohorts and UNI-MLP the other three | A nonlinear decoder can already leave a linear RNA cone. Gene-only reconstruction scores exceed image predictions, but this is not proof that alignment causes the gap or that gene-only scores are a true H&E upper bound. |

These are author results and exact model deductions, without independent reproduction. GenST's metrics include profile-wide abundance/ranking behavior and slide-based random partitions; they are not evidence of unseen-patient spatial-response recovery. Its PMLR metadata says 2026 while the paper header says MICCAI2025 workshop; the existing and current PDFs have identical bytes. More flexible output geometry already exists, so another unrestricted decoder alone offers a weak method argument.

## Mathematical limitation: reconstructive rank versus predictive rank

Let `Y` be a square-integrable multigene target at a fixed measured support, `H` the legal image/context input, and `m(H)=E[Y|H]`. For any image-measurable predictor `f`,

\[
E\|Y-f(H)\|^2
=E\|Y-m(H)\|^2+E\|m(H)-f(H)\|^2.
\]

The cross term vanishes by conditional expectation. With a fixed intercept `EY`, orthonormal output dictionary `D` and otherwise unrestricted image coefficient function, the best predictor restricted to `EY+span(D)` is

\[
f_D(H)=EY+DD^\top[m(H)-EY].
\]

Its rank-dependent error is `tr((I-DD^T) Cov(m(H)))`. Thus its optimal rank-`r` output space maximizes explained **conditional-mean variation**, not total RNA variation. The covariance decomposition is

\[
\operatorname{Cov}(Y)
=\operatorname{Cov}(m(H))+E[\operatorname{Cov}(Y|H)].
\]

The two leading eigenspaces need not agree. This is an elementary population derivation, not a new theorem, count-space PCA recommendation or assertion that conditional means are known. A count proper-score model must use its own nonlinear geometry; the Euclidean argument is an exact diagnostic analogy.

### Analytic counterexample

Take independent symmetric binary `H,U` with values ±1. Set two nonnegative latent rates `R=(c+aH,c+bU)` for `c>b>a>0`, then let genes be conditionally independent `Y_g|H,U ~ Poisson(R_g)`. The total covariance is diagonal with entries `c+a²` and `c+b²`. A rank-one RNA PCA direction selects gene2 because `b>a`. Yet

\[
E[Y|H]=(c+aH,c),\qquad
\operatorname{Cov}(E[Y|H])=\operatorname{diag}(a^2,0).
\]

A rank-one output model along gene2 loses the only image-predictable response; one along gene1 captures it. RNA reconstruction and H&E prediction optimize different objects. This is a symbolic counterexample to a general implication, not an experiment or a proof that cNMF behaves identically on current data. If the dominant RNA directions are also image-predictable, the alleged rank mismatch disappears.

## Concrete candidate: predictive mean with marginalized private RNA variation

### Estimand and deployment information

Start with `m_g(H)=E[Y_g|H]` for **captured counts under a declared assay distribution and native support**, at genes measured in paired training. This is distinct from true transcript abundance and from a fraction. H&E deployment receives no target RNA, target library total, inferred cell composition or RNA latent code. A fixed/recorded non-RNA exposure offset may be used only when its value is legal and known at deployment. Otherwise use offset zero and accept an assay-specific captured-count estimand. Standardized biological abundance cannot be identified just by relabeling target-derived library totals as exposure.

Let `x_i=phi(H_i)` be legal image/context features. A predictive image code `z_i=F_theta(x_i)` has dimension `r`. Learn gene loadings `d_g` jointly with the image predictor:

\[
\eta_{ig}=o_{ig}+b_g+d_g^\top z_i,
\qquad m_{ig}=e^{\eta_{ig}}.
\]

An optional sparse-code implementation is `z_i=argmin_z ||x_i-Az||²/2+lambda1||z||1+lambda2||z||²/2`, with `lambda2>0`, learned `A` and a predictive count outer loss. That is the task-driven dictionary baseline, not a new algorithm. A conventional nonlinear count query or PRRR on the same fixed features is also mandatory. The essential choice is that `d_g` represents the deployed conditional mean, never a fixed cNMF reconstruction target requiring the image to imitate every RNA activation.

Model the remaining RNA variation with a separate `q`-dimensional latent variable:

\[
U_i\sim N(0,I_q),\qquad
Y_{ig}|H_i,U_i\sim\operatorname{Poisson}
\left(m_{ig}\exp[p_g^\top U_i-\tfrac12\|p_g\|^2]\right).
\tag{1}
\]

The subtraction makes the random multiplicative factor mean one. Marginalizing `U` gives exactly

\[
E[Y_{ig}|H_i]=m_{ig},
\]
\[
\operatorname{Cov}(Y_{ig},Y_{ih}|H_i)
=\mathbf 1_{g=h}m_{ig}
+m_{ig}m_{ih}(e^{p_g^\top p_h}-1).
\tag{2}
\]

Private factors account for residual joint variability and are **integrated**, not predicted as a tissue-specific RNA realization. They are statistical unexplained variation, not discovered biological states or proof of molecular invisibility. With constant private covariance, (1) is mean-centered covariate Poisson-lognormal regression with a low-rank mean predictor; this equivalence is explicit. It can absorb more than independent NB marginals but has no universal superiority claim.

This model does not define a fraction merely by normalizing `m`. In general `E[lambda_g/sum_h lambda_h|H]` differs from `m_g/sum_h m_h`. For equiprobable rates `(1,1)` and `(9,1)`, the expected first fraction is `7/10`, whereas the ratio of mean rates is `5/6`. A conditional fixed-library/fraction target would need its own logistic-normal/multinomial observation model and marginalization. Likewise, spot-level rate predictions do not automatically specify an additive continuous spatial measure or establish finer effective resolution.

### Fitting and inference

1. Fit `theta,b,D` directly from paired training observations by the deployed mean score
   \[
   L_{mean}=\sum_{p\in patients}\frac1{n_p}
   \sum_{i\in p}\sum_{g\in panel_i}
   [m_{ig}-Y_{ig}\log m_{ig}]+\rho R(theta,D).
   \]
   A fixed independent panel/weight policy defines the target. Mean score minimization estimates the conditional mean even under overdispersion when the mean model is correct; it does not require genuinely Poisson data. This is an established quasi-likelihood fact. Patient balancing prevents a large patient's spot count from alone defining the fitting distribution, but does not make spots independent.
2. At fixed predictive mean, fit private `P` and training-only variational laws `q_i(U)=N(a_i,diag(s_i²))` using the observed-data lower bound of (1). Missing panel entries contribute no observation likelihood; systematic panel/capture missingness needs its own contract. Mean-centered variational rates are
   \[
   E_{q_i}[\lambda_{ig}]
   =m_{ig}\exp[p_g^\top a_i-\tfrac12\|p_g\|^2
                  +\tfrac12\sum_kp_{gk}^2s_{ik}^2].
   \]
3. Allocate predictive rank `r` by held-patient **deployed mean loss**, and private rank `q` by residual joint likelihood within fitting material. Never select `r` by full RNA reconstruction or count private rank as predictive capacity. This is a design prescription, not a proven new rank-selection theorem. With scarce patients both selections may be unstable.
4. Deploy `m(H)` with no `a_i`, RNA encoder or RNA-bank query. For a stochastic captured-count output integrate the private prior in (1); do not plug in a training posterior or call a simulated private realization the patient's state. Point prediction costs one image-code/readout pass; stochastic sampling is optional. No empirical cost was measured.

The staged version deliberately prevents a well-fitting private covariance from changing the main prediction target under likelihood misspecification. Its private branch supplies a joint observation model and a diagnostic, **not an automatic accuracy gain**: frozen mean predictions are unchanged if `P` is removed. Any claim that private-factor fitting itself improves mean accuracy would require a separately specified statistically valid weighting/estimation law and discriminating evidence; that mechanism is not smuggled into this recipe. Joint fitting is the ordinary nonlinear-covariate PLN comparator.

### Why it differs from the deployed bank/cone route, and what remains conventional

`exp(b+D z(H))` is a nonlinear expression manifold. Its parameters are optimized for image-conditioned predictions instead of RNA-only reconstruction; `r` and `q` have different roles. This alters the learned object and training/deployment contract relative to fixed cNMF/NNLS activation matching. It does not add a residual expression head.

The count model, exponential link, conditional-mean score, predictive dictionary and private covariance are established. Mairal et al. explicitly allow nonnegative variants and general supervised losses; PRRR already uses a log-link low-rank predictor; Chiquet et al. already combine covariates, offsets, Gaussian factors and Poisson emissions. With matching choices, our deterministic core is PRRR or ordinary count regression, and our joint model is PLN. A two-stage fit or separate rank choice alone should be described as a task adaptation/control unless a substantive new inference advantage is established. This is the honest method-distinction boundary.

## Conditional escape and its limit

For a bank containing `(1,1),(2,1),(1,2)`, no convex average has coordinate sum above3. In contrast the multiplicative rate family `m(s,t)=(2^s,2^t)` produces `(2,2)` at `(1,1)`, a combination outside that hull. Additive independent effects in log rate can extrapolate a missing joint context without a stored joint-state exemplar.

But if an unknown interaction gives `m(s,t)=(2^s,2^t exp(k st))`, all observed contexts with `st=0` are identical for every `k`; their unseen joint context is unidentifiable from those observations. A nonlinear decoder or generative prior cannot resolve this missing information. [CPA](https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562/) already studies compositional latent recombination with nonlinear decoding under known perturbation/covariate labels; ordinary H&E has no such intervention labels. Its indexed primary text also reports that simple baselines can match genetic-combination averages and that sparse combination coverage hurts DEG prediction. Novel context output is therefore a prospective interpolation/extrapolation capability, not recovered biological novelty.

## Strongest existing treatments and indispensable direct comparisons

- [**Task-driven dictionary learning**](https://arxiv.org/abs/1009.5358), TPAMI2012 / arXivv2: inner elastic-net code, supervised outer loss, active-set differentiation and projected stochastic updates (p3–6, Eq4/7/12/16/17, Algorithm1). Its theorem assumes compact continuous-data support/densities and differentiable losses; count outcomes and patient-dependent spots do not inherit the theorem automatically.
- [**PRRR/nn-PRRR**](https://link.springer.com/article/10.1186/s12859-022-05054-6), BMC2022: Eq6 uses `Poisson(exp(xUV^T))`; Eq8 instead uses an additive nonnegative rate with an RNA-derived size factor. The latter offset is unavailable for strict H&E deployment. PRRR, same-feature nonlinear count query and mean-only baselines directly test whether ordinary predictive rank suffices.
- [**Poisson PCA with covariates**](https://arxiv.org/abs/1703.06633), AOAS2018 / arXivv5: Eq9 already separates covariate effects and residual Gaussian factors; selected p5–14 cover the variational bound, observed masks and marginal moments. Its loading factors are rotation-ambiguous; covariance is the relevant object. Diagonal variational inference approximates the posterior, and missing-at-random is a stated boundary.
- [**Exponential-family PCA**](https://proceedings.neurips.cc/paper_files/paper/2001/file/f410588e48dc83f2822a880a68f78923-Paper.pdf), NIPS2001: p2 and p8 distinguish low-rank natural parameters from nonnegative low-rank mean parameters. Changing a cone into an exponential manifold is a known construction, not a mathematical novelty claim.
- [**GenST**](https://proceedings.mlr.press/v316/wood26a.html), official published bytes: nonlinear codebook decoder with cross-modal expression supervision is the strongest close VirtualST structural control inspected here. Compare a variant with reconstruction/alignment loss removed under the same encoder/target/rank budget before assigning causality to latent alignment. Learned codebooks and nonlinear decoding are occupied mechanisms.

## Failure regimes, feasibility and finite next check

The proposal fails when informative image features are missing, conditional mean is intrinsically high-dimensional, rare response directions cannot be learned from the available patients, private variation shifts its mean with source/assay, or unknown capture factors prevent transport of captured-count means. Signed predictive/private loadings are rotation ambiguous and are not uniquely identified gene programs. Imposing orthogonality of predictive and private loadings can be wrong: a gene direction can contain both predictable and unexplained variability. Patient-specific intercepts or private posteriors cannot be deployed to an unseen patient without legal information; this model does not identify source invariance by itself.

Public paired H&E/raw-count ST can support the mean/private fitting contract without new measurements. No new reference atlas, intervention annotation or pretrained transcriptome weights is required by this minimal candidate. Current project public-data feasibility records, not a new acquisition campaign, locate candidate sources. Their donor identity, encoder overlap, capture assumptions and small patient count remain constraints. A large number of spots does not repair them. Compute feasibility is qualitative: the mean readout has order `G*r` arithmetic per support after the encoder; private fitting adds `G*q` terms and variational state. No rented job, timing estimate or total-cost result is asserted.

The minimum future discriminator is a single matched-feature, matched-target public development test of fixed RNA-derived rank versus directly predictive rank, with identical rank/encoder/fitting budget and patient exclusion. Then ask whether changing the conditional-mean object retains response omitted by the RNA basis. Separate expression mean and spatial-response error; keep the private covariance branch as a diagnostic and compare ordinary count query/PRRR and GenST-style joint decoding. A rank/cost benefit should be judged at equal useful native-support quality, not by parameter count alone. No benchmark/calibration/confirmation campaign is opened here.

Stop promoting this route as a major method if predictive rank does not retain a useful omitted response; if a simple PRRR/count query gives the same benefit; if improvement depends only on a larger encoder, smoother truth or target-derived exposure; or if source/patient effects dominate. An ordinary control can still be the most useful next implementation, but then report the improvement at that level. No source-only formula demonstrates efficacy, causal state recovery or Nature Methods fit.

## Actual finite scope

Twenty web search queries, within24; nine registered source rows, five new mathematical/adjacent primary lineages, four inherited VirtualST lineages. All reads are selected; no complete scientific-core main read or supplement read is claimed. Four legitimate new PDF payloads total9,122,943B, including redundant GenST4,663,447B matching the existing cache. A publisher download returned3,038B HTML rather than a PDF and is retained as failed access; total actual local acquisition9,125,981B. Task-driven author-hosted acquisition first failed TLS verification with zero payload; lawful official arXiv final-draft access then succeeded. PMC normal opens returned challenges; no challenge bypass. Exact licenses/access/depth/pins are in `reference_sources.jsonl`, actual queries/failures/counts in `reference_search_log.json`, payload receipts ignored under `work/method_first_math_20261012/reference/`. No scientific implementation, data arrays, fit, test, simulation, server, installation, large dataset/weight download, public content, contact, automation or Git mutation occurred.
