# Conditional native-count random measures: a constructive method option

2026-10-12, D155. Requested gpt-6.1-sol/ultra; runtime identity unattested. The entire mandate and PLAN5.30 were read separately, then rules/state/D155/protocol/live Git. Ownership: this report, count_sources.jsonl, count_search_log.json and ignored work/method_first_math_20261012/count/. No scientific numerical implementation, arrays, fit, simulation, server job or scientific test was run. This is selected primary-source mathematical reading and static derivation, not efficacy evidence.

## Recommendation and evidence boundary

Develop **H&E-conditioned multigene count random measures with native observation operators** as a serious model alternative. The correction is to learn a joint law for counts over physical supports, rather than extend a spot-wise NB loss to arbitrary regions. A finite image-conditioned gamma-Cox construction gives an explicit likelihood, support-dependent dispersion, spatial/gene covariance and tractable latent-count inference. Its prospective capability is accurate native-count spatial response across support sizes, with coherent gene-program reports. It is not established to improve per-gene mean accuracy.

The probability primitive, kernel convolution, gamma-Poisson augmentation and uncertain molecular assignment are established. The task-specific contribution would have to come from a learned image-conditioned measure plus an appropriate observation/learning contract and useful matched gain. This package recommends the construction as a **conditional alternative or stochastic foundation**, not an independently justified final winner: the project has not shown that residual dependence/support-law mismatch causes its observed VirtualST accuracy failures. A root response/operator construction may address the mean/response bottleneck more directly.

## 1. Actual task evidence, mechanisms and exact conflict

The source reread supports three distinct findings:

| Source | Read mechanism / actual source finding | Consequence and qualification |
|---|---|---|
| [sCellST, published 2026](https://www.nature.com/articles/s41467-025-67965-1) | Mean pooling of cell scores; log-CP10k/robust-scaled MSE retained. Raw-count NB variants use observed library scaling and a learned gene parameter; authors found no advantage in their constructed simulation. Xenium validation reports median gene PCC 0.06-0.15 across nine slides. Selected Methods/loss and Xenium result reread. | Fine prediction remains weak in that reported setting. The NB comparison counters any claim that changing a marginal loss is sufficient. Its cause is not identified by this package; nine slides are not nine verified independent patients. |
| [Morpho-FM v1, June 2026 preprint](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1) | Positive normalized grid rates; disk mean-MIL; mean scaled by measured library factor; gene-specific NB shape theta_g=exp(phi_g). Dense output omits that factor and reaggregates with the same disk mean. The paper explicitly bounds reaggregation as an internal consistency check. Selected Methods/count/support/dense inference reread. | A normalized mean field is specified, while a joint law over new supports is not. Native polygon/count geometry and support-dependent count variation are possible corrections. Dense output is not direct fine truth. |
| [XFuse official current ST model](https://github.com/ludvb/xfuse/blob/master/xfuse/model/experiment/st/st.py) | Lines 337-379 form positive pixel metagene weights; lines 522-530 sum them by sparse support labels and use NB total_count=rsg with gene/slide logits. Global/image latent variables precede that law. | XFuse already has support-additive NB shape and latent gene coupling. It is false to claim that XFuse generically violates count conservation or lacks all gene dependence. Current master bytes are not proved to be publication-version code; no reproduction. |

**Static mathematical conflict, not an observed author failure.** Suppose disjoint native supports A and B have independent NB(mu,theta) counts. Their sum has mean 2mu and variance 2mu+2mu^2/theta. Applying NB(2mu,theta) to the union gives variance 2mu+4mu^2/theta. Thus a fixed per-gene shape reused at every resolution cannot describe this independent-increment random measure. In the equal-success-probability case, the correct shape adds to 2theta. XFuse's inspected additive shape handles that case. If latent activity is shared across A and B, the sum variance must also include their covariance; additive shapes alone no longer suffice.

Morpho-FM does not claim this multiscale stochastic extension, so the conflict limits such an extension rather than refuting its existing mean-field claims. Mean pooling of normalized rates also remains legitimate for its declared mean estimand; it is not raw-count addition. Logging/normalization and count integration cannot be interchanged. The useful modifiable issue is a missing or misspecified **joint native observation law**, not an assertion that NB or field integration is new.

## 2. Primary mathematical transfer actually read

| Primary lineage and reading depth | Selected equation/algorithm | Direct transfer and remaining task change |
|---|---|---|
| [Hellmund, Prokesova and Jensen, Levy-based Cox point processes](https://data.math.au.dk/publications/thiele/2007/imf-thiele-2007-16.pdf), university report November 2007; published Adv. Appl. Prob.40:603-629 (2008). Selected sections 3,4.1, Corollary4,4.4.2 and AppendixB; not full main/supplement. | Eq15 integrates a nonnegative kernel against a Levy basis. Eqs18-21 derive intensity and pair correlation. Section4.4.2 permits a fixed discrete gamma basis. Eq43/Proposition12 give the probability generating functional. | Kernel-smoothed gamma-Cox counts and their generating functional are directly established. Replace coordinate-only kernel/base intensity with shared image-conditioned parameters, couple actual support geometry and train across paired patients. No inherited consistency/asymptotic theorem for the neural learner. |
| [Zhou and Carin, Negative Binomial Process Count and Mixture Modeling](https://mingyuanzhou.github.io/Papers/Mingyuan_PAMI_9.pdf), author accepted-manuscript PDF created 2013-10-13; TPAMI37:307-320 (2015), DOI10.1109/TPAMI.2013.211; arXiv1209.3442 is same lineage. Selected sections2.1.2,2.2.1,3,4.2-4.5 and7/PFA assignment; not full paper. | Gamma-process Levy density; NB characteristic/count law Eq5-6; posterior Eq7; conditional multinomial allocation; PFA latent Poisson allocations on pp8-9. Section4.5 explicitly notes restrictive shared mixture proportions. | Conjugate gamma-Poisson inference and count factorization are strong direct controls. Image conditioning, physical support and pairing uncertainty are the task changes. Finite factors are sufficient initially; infinite-process naming adds no value. |
| [Qian et al., pciSeq](https://www.nature.com/articles/s41592-019-0631-4), online2019/issue2020. Official EuropePMC author-manuscript XML; selected Notation, Probability model, Variational Bayes and Algorithm summary; results and supplements not fully read. | Native RNA spot process with spatial cell kernel, gamma count variation and gene efficiency. Eqs1-5 alternate probabilistic read/cell/class/efficiency updates. | Molecular assignment and gene-efficiency uncertainty are already treated with gamma-Poisson/VB. pciSeq consumes measured RNA and a scRNA class prior. H&E-only deployment cannot reuse its new-slide molecular posterior; learn an image-conditioned prior during training instead. Source prose contains differing gamma-scale conventions; use the explicit source joint model/update equations when tracing parameters. |

Cached and new-source identities, selected locations, access failures and rights are in count_sources.jsonl/count_search_log.json. Selected reading is never promoted to a full scientific-core read. This finite targeted search does not establish literature completeness or absence of another image-conditioned construction.

## 3. Changed object and estimand

Let H_s be an H&E slide in physical coordinates, P a frozen measured common gene panel, and R a requested physical region. Learn the conditional law of a **captured-count measure** N_s=(N_sg:g in P), not separate predictions indexed by spot size. A count is detected assay RNA, not total biological RNA. Start with one assay/panel so unknown biological abundance and capture need not be separated.

Use image-defined finite anchors t and a small factor index k, collapsed below into r=(t,k). No RNA-derived cell labels are necessary. Let K_sr(u;H_s)>=0 be a bounded local kernel, normalized to integrate to one on the tissue domain; let p_rg>=0 with sum_g p_rg=1. The anchor support and kernel at deployment depend only on H&E/geometry. Set

    U_sr | H_s ~ Gamma(alpha_theta(H_s,r), rate beta_theta(H_s,r)), independently over r;
    lambda_sg(u | U,H_s) = sum_r p_rg K_sr(u;H_s) U_sr;
    N_sg | U,H_s ~ Poisson random measure(lambda_sg(u) du).

Conditional on U the gene processes are independent. Shared U creates marginal gene/spatial dependence. Gamma factor amplitudes model unexplained observed-count variation; they are not automatically cell states or purely biological fluctuations. The mean field is

    m_sg(u | H_s) = sum_r p_rg K_sr(u;H_s) alpha_sr/beta_sr.

A lawful H&E-only mean response report is M_g(R)=integral_R m_sg(u)du; a relative-panel report is M_g(R)/sum_h M_h(R). The latter is a ratio of mean counts, not the expectation of a random molecular fraction. Absolute biological RNA remains unidentified. The learned object additionally returns a joint count law for any finite set of supports/genes.

## 4. Native observation law, projectivity and noise inverse

Let T_delta be a coherent block-level registration transform. Let q_ag(u) be a known or separately anchored assay observation weight. For the single-assay captured-count estimand, absorb unknown q into lambda and take q=1. Unknown q and biological intensity have a product ambiguity; a prior or larger network does not identify them.

For disjoint native measured supports R_j, define

    B_jg,r(delta) = integral q_ag(u) 1{T_delta u in R_j} p_rg K_sr(u) du;
    Y_jg | U,delta,H ~ Poisson(sum_r B_jg,r(delta) U_r).

Do not treat observed library L_j=sum_g Y_jg as an exogenous independent Poisson exposure. Either model its distribution jointly, use an independently anchored exposure, or derive a conditional-total likelihood. Training-only nuisance parameters never become target-RNA deployment features. Known failed capture can be masked by assay QC; zeros alone do not distinguish failed capture from low RNA.

Integrating U gives the exact finite-dimensional probability generating function (PGF):

    G_delta(z | H) = product_r [ beta_r / (beta_r + sum_jg B_jg,r(delta)(1-z_jg)) ]^alpha_r.

This is a project derivation from the gamma Laplace transform and the read Cox PGFL. It is a valid count law for positive alpha,beta and finite nonnegative B. It need not be NB per support: a sum of gamma components with different rates/loadings generally is not gamma. Replacing it with an arbitrary per-support NB discards the constructed law.

It follows directly that

    E Y_jg = sum_r B_jg,r alpha_r/beta_r;
    Cov(Y_jg,Y_lh) = 1{j=l,g=h} E Y_jg
                     + sum_r B_jg,r B_lh,r alpha_r/beta_r^2.

A union is formed by adding counts from the **same underlying realization**. Setting fine-support PGF variables equal yields the union PGF. Independent draws for fine/coarse heads are not such a realization. Bernoulli thinning at rate c maps B to cB and therefore changes the count law exactly; it is a mathematical property, not evidence of physical assay savings.

For overlapping reports, first refine observed supports into disjoint intersections. More generally the PGF denominator uses

    beta_r + sum_g integral q_ag(u)p_rg K_sr(u)
              [1-product_j z_jg^1{T_delta u in R_j}] du.

This gives overlap covariance without counting the same molecule twice in the training likelihood. Coarse sums derived from a fine sample are deterministic reports, not additional independent supervision. Distinct or adjacent physical sections require separate realization variables, even if an image registration is available.

Registration candidates delta_d and prior weights pi_d must be image/landmark-derived within fitting boundaries. The exact observation likelihood is

    p(Y | H) = sum_d pi_d integral p(Y | U,delta_d,H) p_theta(U | H) dU.

The same transform is shared across the registered block and genes. This changes the inverse problem: count evidence contributes to one coherent pairing explanation, not independent jitter per gene. Log mixture differs from mean jitter log-loss by Jensen. Unknown broad pairing can blur the identifiable mean; RNA cannot choose the transform at H&E-only deployment. Integrating a conventional latent variable is a direct technique; task benefit remains unknown.

## 5. Concrete finite algorithm

Use a fixed image encoder and a bounded common panel. Learn alpha,beta and local K from H&E; learn p globally on fitting patients. Fix global factor/kernel scale gauges by the stated normalizations. Do not claim factor uniqueness; permutation and other factor ambiguities persist.

For each image-derived transform d, augment disjoint observed Y_jg with latent component counts n_jg,r whose sum_r equals Y_jg. Use a structured variational distribution q(delta=d)=rho_d and, conditional on d, gamma q(U_r) plus multinomial q(n_jg). Coordinate updates are

    w_jg,r,d proportional to B_jg,r(d) exp{E_q log U_r};
    E n_jg,r,d = Y_jg w_jg,r,d;
    a_r,d = alpha_r + sum_jg E n_jg,r,d;
    b_r,d = beta_r + sum_jg B_jg,r(d);
    q(U_r | d) = Gamma(a_r,d, rate b_r,d);
    rho_d proportional to pi_d exp{F_d},

where F_d is that candidate's current full variational lower bound including gamma prior, count allocation and entropy. Gamma expectation/log expectation use a/b and digamma(a)-log(b). The w formula is a variational update; the exact Gibbs allocation conditional on U uses B_jg,r U_r. The gamma conditional posterior with allocated counts is exact, while factorized q and exp(F_d) registration weights are approximations, not exact marginal posterior weights.

Alternate these updates with fitting shared theta,p,K by maximizing sum_s logsumexp_d(log pi_sd+F_sd). All-zero B with positive Y is a support/measurement-model error, not an epsilon repair. Only actually observed panel entries contribute. Local sparse kernels make allocations proportional to support-gene-nonzero-factor entries; gene chunks must preserve accumulated factor sufficient statistics across the block. Exact integration can audit very small cases later, but no such numerical check was run here.

At deployment, compute p_theta(U | H_new) and requested count law/mean from H&E only. Training posterior q(U | Y,H) is supervision. Requiring q from target RNA changes the task to reconstruction and must be labelled/comparable separately.

The learning change is consequential even with the same mean class. For one shared factor and channels i, B_i>=0, U~Gamma(alpha,beta), T=sum_i y_i, C=sum_i B_i, marginal log-likelihood has the form

    logGamma(alpha+T)-logGamma(alpha)+alpha log beta
      -(alpha+T)log(beta+C)+sum_i y_i log B_i-sum_i log(y_i!).

Its score for B_i is y_i/B_i-(alpha+T)/(beta+C). Independent gamma factors produce y_i/B_i-(alpha+y_i)/(beta+B_i). Thus joint learning shares evidence through program totals and changes gradients, not just reported uncertainty. This is a standard gamma-Poisson derivation. It does not guarantee a better finite-sample mean estimator.

## 6. Small analytical counterexamples and where it loses

**An independent-NB treatment misses a real joint capability.** Let U~Gamma(1,rate1) and Y_1,Y_2|U iid Poisson(U). Each marginal is NB(mean1,shape1), but P(Y_1=Y_2=0)=1/3 and Cov(Y_1,Y_2)=1. Independent correct marginal NB models give joint zero probability1/4 and covariance0. The program total variance is6 versus4. These are static exact calculations. Their per-gene optimal mean predictions are both1: joint-law correctness alone does not improve mean MSE. A useful direction must therefore either need joint count reports or show a mean-learning benefit from coupled training.

**No magic fine resolution.** Suppose every observed support covers the same two anchors, and B has identical columns for them under every measured gene/support. Swapping their image-conditioned amplitudes leaves the whole observed count distribution unchanged. Coarse data cannot identify their allocation, even with correct cross-gene laws. Fine native supervised public supports, meaningful asymmetric measurements or justified transport assumptions are necessary; more generated pixels are not evidence.

**A genuine exclusion.** Nonnegative kernels/loadings with independent gamma amplitudes imply nonnegative covariance between disjoint absolute-count channels. It cannot represent residual anti-correlated programs. Conditioning on a fixed panel total can create compositional negative correlation, but does not fix negative covariance in the unconditioned count law. A signed/log-Gaussian or other richer process is a separate alternative, not an automatic extra module.

**Potential loss regimes.** Accurate fixed maps with nearly independent counts may make the gamma process unnecessarily expensive; small paired-patient cohorts may not identify conditional covariance reliably. Wide kernels smear real boundaries; segmentation-derived anchors propagate image errors; broad registration mixtures and unanchored exposure may hide response. Low rank can miss gene-specific signals. A strong context-conditioned latent field (including XFuse-like constructions) can contain the same finite model, so naming the process is no distinctness claim. Separate target-RNA modes must receive matching information and compute.

## 7. Direct controls and minimum public feasibility

The strongest mathematical direct control is a fixed-map kernel gamma-Cox/PFA model with the same encoder, mean parameterization, local factors and panel, plus a source-appropriate XFuse-like latent field. Also compare support-additive independent NB, fixed-map joint gamma-Cox, ordinary jitter expected log-loss, and the same conditional construction without uncertain pairing. sCellST's count variant and Morpho-FM's field/count law prevent claiming gains merely from native counts or pooling. In H&E-only mode XFuse/pciSeq cannot retain target RNA/reference information unavailable to the candidate.

Public-only feasibility is plausible, not completed data access. D154 records CRC P1/P2/P5 same-section H&E plus native8um raw captured counts (GSE280318/GSE280315), with public anonymous metadata/HEAD access; all remain development material. A single-assay 8um fit can train the observation model and form8/16/32um reports from original fine measurements. Molecular point-location likelihood needs separately audited transcript coordinates/quality filters/geometry; cell totals redistributed to grids are not molecule-level truth. The adjacent HD/Xenium sections are not same-molecule replicas. Exact donor mapping, asset rights, exposure/capture assumptions and encoder overlap remain prerequisites. No new wet-lab measurement is required; no dataset payload or weights were acquired in this package.

Minimum checks completed here are symbolic: PGF at z=1 equals1; coefficients define a gamma-Poisson mixture; mean/covariance follow derivatives; union/overlap/thinning use one realization; allocation preserves observed integer totals; Gamma shape/rate are positive; a shared transform and observed-only mask preserve information contract; identical observation columns yield the stated nonidentifiability. Detailed benchmarking/calibration/confirmation is deferred. No efficacy, theorem novelty, biological state identification, whole-transcriptome validation or physical cost reduction is established.

## 8. Root fixed-margin response option: concise noise audit

For independent Poisson mu_ig=a_i b_g exp(S_ig), conditioning both table margins cancels row/column factors and gives the standard fixed-margin noncentral-hypergeometric/log-linear law. Global or row-shared gamma exposures multiplying all genes also cancel after conditioning row totals; overdispersion alone is not a universal objection.

Independent cell-by-gene NB or program-specific random amplitudes generally do not cancel. For NB(r_ig,mu_ig), conditional table weights include Gamma(r_ig+n_ig)/Gamma(r_ig) and [mu_ig/(r_ig+mu_ig)]^n_ig, in addition to1/n_ig!. The resulting odds are not generally the Poisson exp(S) odds. Nonseparable gene-by-location capture remains inseparable. Fixed-margin learning intentionally discards common-mode abundance, and low count/near-degenerate margins carry little contrast information. These are model/estimand boundaries; they do not disqualify an appropriate conditional response method.
