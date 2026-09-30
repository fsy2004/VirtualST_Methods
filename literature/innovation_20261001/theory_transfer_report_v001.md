# Theory transfer for a common histology-derived expression field

2026-10-01 Asia/Shanghai. Independent theory stream; requested/accepted model gpt-6.1-sol / ultra, without fallback. Scope: source reading, mechanism construction, and provenance. No model fit, numerical efficacy experiment, core-file edit, Git mutation, or server computation was performed by this stream. These are testable proposals, not efficacy or novelty findings.

The most economical next computational prototype is a **finite-rank output operator evaluated on each patient's own H&E/support descriptors**, with a count-aware observation objective when its measurement model is justified. Its decisive comparison is the same-rank, same-descriptor ordinary regression/operator control. A **conditional coefficient law** is a distinct alternative for a prospectively measurable nonlinear heterogeneity report. It has no inherent Bayes advantage for the current linear compartment contrast. Structured nuisance robustness is a third distinct hypothesis, retained as a stress-driven alternative rather than another module to add immediately.

The old M1A and C17 cards remain closed. M1A's patient-equal MSE 0.037036624017 exceeded morphology/composition 0.023965524930; its old operational gate was independently unattainable. No source read rescues that estimator, endpoint, threshold, or run. The root's new count-measurement pilot is a separate prospective estimand and has now stopped at measurement entry; no favorable support or threshold revision is inferred here. At most two of the following constructions should become implementable candidates, and only one should enter a prospectively frozen scientific comparison when an attainable measurement target exists.

## Evidence actually read

| Primary source and version | Reading depth in this stream | Mechanism and material limit |
|---|---|---|
| Kundu and Linero, [Conditional Distribution Estimation for Functional Responses with Random Forests](https://arxiv.org/abs/2608.08247v1), arXiv v1, posted 2026-08-08 | All 65 PDF pages of extracted scientific text, including the full supplement, proofs, algorithms, captions, and references; missing truncated output was reread. Plot pixels and code were not inspected/reproduced. | Honest forest partitions use MMD between response-function laws; the output is a weighted empirical law. Common-domain dense functional observations, regularity, sufficient sample size, and additional tightness assumptions matter. Mean-shift simulations explicitly favor the functional linear model under L2 scoring. |
| Kissas et al., [Learning Operators with Coupled Attention](https://jmlr.org/papers/v23/21-1521.html), JMLR 23(215), 2022 | All 63 PDF pages of extracted scientific text, including appendices, benchmark definitions, captions, and references. Plot pixels and official code were not reproduced. | Learns coefficient-to-function maps with kernel-coupled output modes. Universal approximation is not a finite-sample prediction theorem. Sparse observations of many independent PDE functions are different from many spots in four patients. |
| van Maarschalkerwaart et al., [A Distributionally Robust Framework for Learned Reconstructions in Inverse Problems](https://arxiv.org/abs/2606.30230v1), arXiv v1, posted 2026-06-29 | All 37 PDF pages of extracted scientific text, including all appendix proofs, main experiments, captions, and references. Code was not available as a pinned inspected implementation. | Restricts transport to a known measurement process with the latent signal marginal fixed. H&E is not a known noisy linear measurement of RNA; only carefully justified acquisition nuisances can be borrowed. |
| Reinhardt, Wang and Zech, [Statistical Learning Theory for Neural Operators](https://jmlr.org/papers/v27/25-0543.html), JMLR 27(102), 2026 | Complete scientific main text, PDF pp.1–27; p.28 auxiliary lemma also read. Remaining proof appendices and references pp.29–82 were not read. This is a main-text read, not an entire-PDF read. | Nonasymptotic ERM bounds trade approximation against class entropy under independent noisy function pairs. Dimension-free algebraic FrameNet rates require holomorphic operators, coefficient decay, bounded network classes, and suitable design support. Those properties are unverified for H&E-to-RNA. |

Exact versions, source queries, lawful access/license, cache paths, sizes, hashes, and reading depth are in `theory_sources_v001.jsonl` and `theory_queries_v001.jsonl`. All paper/text caches are ignored local files. Three full-text reads and one complete-main read do not establish comprehensive literature saturation, author-result reproduction, or a new algorithm.

## Two consequences that control transfer

Let X_p denote the permitted H&E and support descriptors and Y_p the expression field at measured support. For a fixed linear report A_Q Y_p and squared error, integrability gives

\[
\mathbb E[A_QY_p\mid X_p]=A_Q\mathbb E[Y_p\mid X_p].
\]

Consequently, a conditional law can improve a linear report only through a better finite-sample estimate of its mean, a different legitimate loss/action, or additional information. Merely representing more uncertainty does not lower the oracle linear-report MSE. Conditional mean fields, report-weighted fields, flexible direct heads, and morphology/composition controls remain serious treatments. For nonlinear g_Q, generally g_Q(E[Y|X]) differs from E[g_Q(Y)|X]; this is the actual opening for a different learned object. For a quadratic native-support heterogeneity matrix M_Q, the identity is

\[
E[Y^TM_QY\mid X]=\mu_X^TM_Q\mu_X+\operatorname{tr}(M_Q\Sigma_X).
\]

This identity makes a conditional Gaussian moment field the strongest simple rival for quadratic heterogeneity: a full non-Gaussian law is unnecessary if those two moments suffice. It does not reopen C17's failed estimator, and learning covariance is not a biological state claim. Count noise contributes to the measured quadratic truth unless an independently justified correction is available.

Secondly, a coordinate-continuous prediction is not identified finer-resolution expression. The learned field must be compared at measured support; reports use the frozen physical/support operator. Cross-patient native indices have no anatomical meaning. Every proposed mode or coefficient is evaluated on the new patient's descriptors, not copied as an aligned training-patient map. If only coarse aggregates are observed, two latent fields with the same aggregate can have different fine-scale heterogeneity. Neither attention nor inverse-problem terminology removes this nullspace.

## T1: H&E-aligned conditional coefficient law

**Estimand and learned object.** Predict the conditional distribution of a measured native expression field, or the conditional expectation of a prospectively defined nonlinear heterogeneity functional of that field. Begin with one externally justified program, one mean anchor F_0(X_p), and a small H&E-defined basis B_p=B(X_p) in R^{n_p x K}. The basis may use compartment membership, fixed scale morphology neighborhoods, or boundary-distance descriptors, all available from H&E. Its parameters, scales, feature normalization, and rank are fitted/frozen within training roles. No target RNA constructs the deployment basis. The coefficient coordinates must have the same descriptor meaning across patients.

For each training patient, construct a low-dimensional response

\[
z_p=(B_p^TW_pB_p+\lambda I)^{-1}B_p^TW_p[Y_p-F_0(X_p)],
\qquad Y_p\approx F_0(X_p)+B_pz_p.
\]

This is a projection/observation model, not a claim that the residual is a latent biological state. Both the noise sensitivity of z_p and residual projection tail must be retained. Sparse noisy truth may make these labels too unstable; then the construction stops or requires a legitimate observation-model modification rather than treating estimates as error-free.

Adapt the fDRF idea to learn a law of z conditional on a low-dimensional global H&E summary h_p. A split maximizes (n_L n_R/n^2) MMD_kappa^2 between left/right coefficient samples, with an honest estimation set separate from split construction. The resulting law and deployment field are

\[
\widehat P(z\mid h)=\sum_{p\in fit}w_p(h)\delta_{z_p},\quad
f^{(p)}_{new}=F_0(X_{new})+B(X_{new})z_p,
\quad \widehat E[g_Q(Y)\mid X_{new}]=\sum_pw_p(h_{new})g_Q(f^{(p)}_{new}).
\]

The same law is inferred once and supplies every lawful Q. H&E-relative representation is the proposed transfer; the paper itself assumes functions on a shared domain and does not establish this adaptation. Copying training patient maps by site index is prohibited. Patient-group honesty is essential; independent spots cannot substitute for independent patient-function pairs. With four patients, a distributional forest has little empirical support: a lean prototype should use a fixed small coefficient representation and explicit kernel/kNN or mixture weights before a large forest. No finite-patient coverage claim follows.

**Finite-sample prediction.** A low-dimensional conditional law can pool repeated functional patterns and retain response modes whose conditional mean cancels. It may outperform a mean-only plug-in for nonlinear reports when conditional shape is H&E-predictable and the chosen modes carry the report. It loses through projected-out modes, coefficient noise, nearest-neighbor bias, scarce patients, and inability of an empirical law to generate coefficient behavior beyond observed training support. Source fDRF consistency requires honest regular forests, regular predictor density, Lipschitz conditional embeddings, bounded continuous characteristic kernels, and extra uniform tightness for weak functional convergence. L2 convergence alone does not validate maxima, peaks, or point evaluation. An injective response transform is necessary to retain characteristicness; truncated FPCA only assesses a projected law.

**Strongest rivals.** Same basis and mean anchor with conditional Gaussian moments; conditional mixture regression; weighted kNN field/coefficient law; a flexible direct g_Q head with the same report labels and context; morphology/composition. For quadratic g_Q, Gaussian moments must be included. Their gain absorbs a claim that non-Gaussian functional law is needed.

**Known-law null/adverse.** If the only predictable variation is a conditional mean shift, a correctly specified mean field is sufficient for linear A_Q and can be the best finite-sample treatment; the source's supplemental mean-shift experiment supplies this adverse example. If g_Q only depends on discarded basis modes, the method fails even with exact z prediction. If conditional morphology is unchanged while RNA state shifts across a new center, weighting old empirical atoms cannot recover the shift.

**Cheapest real discriminator.** Before model fitting, verify within fitting roles that one prespecified measured nonlinear g_Q has noise-supported between-patient signal and that the H&E-relative basis retains it. Then compare the same finite representation under law inference, conditional Gaussian moments, mean plug-in, and direct report regression with grouped patient assessment. Improvement in energy score alone does not pass the molecular-report gate. Repeatedly used patients remain development, including E–H if historically seen for other targets. No claim of an untouched cohort follows from a new endpoint.

## T2: finite-rank support-weighted output operator — lean default

**Estimand and learned object.** Estimate one common native conditional mean field. Let q_{pj} combine lawful local H&E descriptors, position relative to H&E compartments/boundaries, and declared support geometry. Let m_{pj} be prespecified support/quadrature weights. Nominal array pitch does not prove capture area; if only equal-site support is justified, use that interpretation explicitly.

A LOCA-inspired low-rank model forms coupled output modes and coefficient amplitudes. Use the paper's symmetric normalization (Eq.4, PDF p.8), adapted to the declared support measure:

\[
k_{pj\ell}=\gamma\exp[-\beta\|q_{pj}-q_{p\ell}\|^2],\quad
d_{pj}=\sum_\ell m_{p\ell}k_{pj\ell},\qquad
\kappa_{pj\ell}=k_{pj\ell}/\sqrt{d_{pj}d_{p\ell}}.
\]

Positive weights and positive self-kernel give positive degrees. The amplitude gamma cancels in this normalized kernel; fixing it avoids a redundant parameter. This is not row-normalized kernel regression: the sum of a row of the weighted normalized kernel need not be one. Softmax below normalizes across output modes, not across spatial neighbors.

\[
u_{pjk}=\sum_{\ell=1}^{n_p}m_{p\ell}\,\kappa_\eta(q_{pj},q_{p\ell})g_{\eta k}(q_{p\ell}),\quad
\phi_{pjk}=\operatorname{softmax}_k(u_{pj:}),
\quad f_{pj}=F_{0,pj}+\sum_{k=1}^K\phi_{pjk}\beta_{\theta k}(h_p).
\]

The normalized kernel and its bandwidth, feature map g, and coefficient predictor are training-fitted objects; all q/m for deployment are H&E/support only. Modes are rebuilt on each patient's support. Quadrature must be invariant to harmless reordering and, when the declared support measure requires it, duplication/refinement with mass preserved. Kernel coupling occurs among native output descriptors and is independent of the query bank. Each Q applies A_Q to this same f. A fixed query family may define a training loss, but cannot alter inference into a query-specific field. In original LOCA, g depends on output position and is independent of the input function; conditioning q/g on H&E here is an adaptation, not a theorem covered by the original statement.

For a prospective measured marker-fraction target with training count C_{pj}=CD3D+TRAC, declared panel library L_{pj}, and f=s pi, a bounded observation version can be

\[
\pi_{pj}=\operatorname{sigmoid}\{a_{0,pj}+\sum_k\phi_{pjk}\beta_k(h_p)\},\quad
\mathcal L=\frac1{N}\sum_p\left[(A_pf_p-r_p)^2+
\frac{\lambda}{n_p}\sum_j\{-C_{pj}\log\pi_{pj}-(L_{pj}-C_{pj})\log(1-\pi_{pj})\}\right]+\tau\|\theta,\eta\|^2.
\]

C,L are training/evaluation measurements, not deployment features. The exact scale s, library denominator, valid-support policy, aggregate/transform order, and fit/report weights require the root's frozen measurement contract. The binomial component is valid only conditional on the declared library and marker probability; it models sampling, not all biological or technical variance. Depth-weighted likelihood and patient-equal report loss target different weightings, so lambda and any depth caps must be finite and prospective. An unlogged marker-fraction target does not inherit the old logged target's scientific interpretation. This equation is a candidate observation objective, not a completed fit or source theorem.

**Minimal computational implementation.** Use a single program, a frozen encoder, one mean anchor, K=2–4, fixed H&E descriptor columns and small g/beta maps; begin with fixed kernels and a small finite parameter menu. A linear-amplitude version permits inexpensive deterministic known-law checks before any nonconvex count fit. Test native permutation equivariance, patient-support evaluation, query independence, training-only preprocessing, valid probability bounds, and exactly reconstructed report A_Q f. Record startup-inclusive resource use with those fixtures. Dense kernel construction is quadratic in native sites; block/local or low-rank quadrature is a computational approximation that needs its own exact small-case check. These checks establish mathematical/software behavior only.

**Finite-sample prediction.** Sharing a few descriptor-aligned modes can reduce estimator variance when the target contrast lies in a low-dimensional H&E-conditioned output space and native measurement is noisy. It can fail through truncation bias, oversmoothing rare or sharp compartments, incorrect morphology correspondences, or learned-mode overfitting with very few independent patients. A support-aware representation may help report stability under changes in sampling, but unchanged fixed-kernel ridge can already implement much of this effect. The source's universal approximation result neither proves more-correct reports nor a sample advantage. The 2026 theory makes the relevant tradeoff explicit: approximation error plus stochastic complexity/entropy, with sample n counting independent noisy function pairs. Holomorphy, smooth coefficient decay, homogeneous additive white/sub-Gaussian noise, and global ERM are unverified here; thousands of spots do not justify those rates.

**Strongest rivals.** Morphology/composition and anchored native/report-weighted fields; same q, m, rank, nonlinear capacity, losses, supervision, and tuning for an uncoupled output basis (DeepONet/PCA-style); fixed morphology kernel/smoother with ordinary regression; ordinary ridge/CGL on exactly the proposed modes; flexible native conditional mean/direct report head. A field evaluated through the same actual A_Q is required for every common-field arm. An algebraically identical implementation is a correctness identity, not an opponent the candidate must beat. Task-aligned strong VirtualST methods become necessary after a credible basic signal, with matched lawful inputs and context.

**Known-law null/adverse.** A linear conditional mean already in the morphology/ridge feature span should erase the advantage. A field with narrow high-amplitude features outside the retained modes should favor a less constrained native model. Source LOCA itself reports cases where clean FNO has smaller absolute error and a poorly chosen kernel underperforms the uncoupled treatment; low relative noise inflation is not universal absolute accuracy. A plain kernel mode control matching the gain stops the attention-specific mechanism claim.

**Cheapest real discriminator.** Once a measured report passes a prospective noise/headroom entry criterion, run a small patient-grouped comparison of matched finite-rank coupled and uncoupled fields, including morphology/anchor controls, under the same report objective and tuning budget. Compare paired patient report error, fitting/inference cost, and native-support consistency. A parameter-count or ordinary smoothing explanation is an absorption result. The stopped A–D measurement pilot provides no authorization to lower its threshold, change its support, or run a model on its unavailable/insufficient target.

## T3: common-field robustness to a justified acquisition nuisance

**Estimand and learned object.** Estimate the same native mean field, with useful report error preserved under a prespecified family of H&E acquisition perturbations that leave measured RNA/support truth fixed. Examples may include stain variation or mild optical blur; a registration transform must co-transform support/operator geometry. Changing crop membership while holding labels fixed is not a valid nuisance.

For report metric M_p=sum_Q v_Q A_Q^T A_Q and an admissible nuisance set T_epsilon derived independently of outcomes, fit

\[
\widehat\theta=\arg\min_\theta\frac1N\sum_p\sup_{t\in\mathcal T_\epsilon}
\|f_\theta(tX_p)-Y_p\|_{M_p}^2+\lambda\|f_\theta(tX_p)-Y_p\|_{W_p}^2,
\quad \widehat r_Q=A_Q f_{\widehat\theta}(X_{new}).
\]

All Q share a field; inference has no target RNA. The source's structured transport formulation fixes the latent-signal marginal and perturbs its measurement law. In its own known forward problem, a Lipschitz reconstructor has conditional risk upper bound (sqrt(R)+L_G sqrt(epsilon))^2; compactness/continuity and convex admissible measure classes underlie its duality. This does not bound unseen biological P(Y|H) shifts. H&E-to-RNA has no verified known physical forward operator, so a learned inverse or data-consistency constraint cannot be claimed here. No code reuse was made.

**Finite-sample prediction.** Restricting nuisance variation may improve report stability with scarce training data if the transformations correspond to actual target-preserving acquisition variability. The same restriction may suppress informative fine morphology, blur predictions, and worsen clean accuracy. A small Lipschitz constant alone can be achieved by an inaccurate near-constant field. Large ambiguity radii trade fidelity for robustness, as the source discusses. Radius choice is prospective; no data-selected robustness claim.

**Strongest rivals and null/adverse.** Equal-exposure ordinary stain/blur augmentation, direct adversarial training, spectral/Jacobian regularization of the same field, fixed preprocessing, and the same robust direct report head. At epsilon=0 the objective reduces to ordinary fitting; under a shift in RNA state with unchanged H&E, acquisition robustness cannot help; overly large blur destroys a narrow molecular pattern. Standard regularization absorbing the gain stops a new-paradigm claim.

**Cheapest real discriminator.** Identify one real, documented acquisition nuisance and freeze its intensity from image-quality information, without target-report feedback. Compare clean and nuisance report error for the same field class with ordinary augmentation, constrained adversarial fitting, and plain smoothness regularization. Synthetic perturbations can test behavior but cannot establish across-center molecular transfer. This is deferred unless actual acquisition variability causes the targeted failure.

## Construction decision and remaining evidence

T2 is the lean computational default for a linear measured report; T1 is the serious different-object alternative for an attainable nonlinear heterogeneity target. T3 should enter only through an observed acquisition-nuisance dependency. Borrowing these methods is legitimate, but their names, universal approximation, and source results do not establish innovation. The consequential question is whether a particular shared-field estimator improves molecular reporting beyond strong same-information treatments at finite patient sample size and measured support.

The immediate parent-owned work is a deterministic T2 prototype/resource test and a targeted higher-depth measurement source dependency. Real scientific fitting remains gated by an attainable prospectively specified report. Root alone integrates core/Git and decides the scientific card; this report proposes neither final mainline nor B/M2/server promotion. New patients, assay interpretation, pretraining overlap, registration, count dependence, and biological consequence remain auditable requirements. Independent agent agreement is mechanism critique, not scientific evidence.
