# A nonseparable conditional response kernel for open-gene VirtualST

2026-10-12; D155; owner `response_operator`. Status: **mathematical construction, unselected and untested**. Requested dispatch is gpt-6.1-sol/ultra; runtime identity is independently unattested. This package changes no scientific implementation, data, result, core file or Git state. Full mandate and PLAN were read separately before operative rules/state/protocol/live Git. Source ledgers distinguish selected reading from complete reading.

## 1. Concrete defect and the limits of the evidence

The useful problem is **transferring a gene's spatial response to a new patient/source or an untrained gene**, with heterogeneous measured panels. The primary evidence supports room for improvement, without establishing the cause or an image-information ceiling:

- [GeneQuery v1](https://arxiv.org/abs/2411.18391): Sec.3/Eqs.2–10 uses an image–gene conditional regressor, additive feature fusion and MSE. Table3 HER2 unseen-gene ALL PCC is .051/.057/.049 for 20/40/60% seen genes; Table4 cross-tissue ALL average .038 and same-tissue .069. These are author results from a weak-transfer setting; the renamed BIBM2025 body remains unread. They do not prove that descriptions caused the weakness.
- [DeepSpot-M v1](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full): Methods4.4–4.6 already gives each gene an image-conditioned cross-attention representation and a gene-generated output vector/bias. Its objective is masked MSE on logCP10k; headline PCC uses an RNA-PCA k5-smoothed reference. It is an essential strong foundation. Claiming that its gene representation is static or that it cannot express context interactions would be false.
- [COAST](https://papers.miccai.org/miccai-2026/0178-Paper5249.html): Sec.3.3–3.4 uses independent linear absolute and signed-difference heads. The latter supervises `Wdiff(ft−fk)+bdiff`, while deployment uses `Wreg ft+breg`; the two need not coincide. The difference head is integrable within a fixed feature episode, so unconditional nonintegrability is not a valid criticism. Its differential objective improves author PCC at weight1 (.4262 versus .3785 without it); tying deployed and supervised responses is an eligible direct control, not a full new method.
- [MoLF](https://proceedings.mlr.press/v306/hu26at.html): Sec.3/Eqs.1–13 learns a fixed-panel VAE manifold and image/cancer-conditioned latent flow with experts. It addresses multimodal profile generation and heterogeneous tissue dynamics. It neither establishes cold-gene response transfer nor serves as a weak baseline to dismiss.

The complementary task-defect package investigates Chen/Hicks v2, including mean-dominated embedding gains and an existing MSE+PCC objective. Do not infer its exact numbers from this package's selected sources. Its finding rules out treating simple centering/correlation as sufficient construction.

**Modifiable hypothesis:** train the cross-gene transfer geometry from count-level, within-patient image–gene interactions, and ensure those learned interactions are the ones deployed. A global gene metric can pool molecularly similar genes in a morphology regime where their responses differ. Marginal regression can favor abundance; ordinary within-gene spatial allocation still contains local capture. These are structural/explanatory hypotheses, not independently reproduced explanations of the author results.

## 2. Mathematical foundations, with direct-transfer boundaries

[Dinuzzo et al., ICML2011](https://icml.cc/Conferences/2011/papers/54_icmlpaper.pdf), Sec.3–4/Eqs.1–10/Algorithm1, learns a separable output kernel `K(x,x')L` and a vector-valued function, alternating a Sylvester equation and a PSD output-kernel update. Its invex result concerns that exact squared-loss objective. A single learned gene-similarity matrix is therefore a direct transfer; its optimization theorem is not inherited here.

[Huusari & Kadri, JMLR2021](https://jmlr.org/papers/v22/19-665.html), Def.11/Thm.12–13/Eqs.10–18/Algorithm1, learns nonseparable input–output kernels through a PSD joint geometry, raw-label alignment and kernel ridge inference. This provides the operator/PSD foundation. Merely replacing gene indices with embeddings or reproducing their linear tensor kernel is a known transfer. Their generalization bound does not treat dependent spots, count likelihoods, heterogeneous panels or source shift.

[Solak et al., NIPS2002 proceedings](https://proceedings.neurips.cc/paper_files/paper/2002/hash/5b8e4fd39d9786228649a8a8bec4e008-Abstract.html), Sec.2/Eqs.4–9, combines function and derivative observations through a common kernel, enforcing consistency through one underlying function. Here rectangular finite differences are linear functionals, and their kernel is obtained by applying each functional to the two kernel arguments. The source's Gaussian observation formulas do not justify a Gaussian approximation to sparse RNA counts. The functional-kernel identity is standard.

The proposed contribution would have to be the **task-specific estimator and its useful transfer behavior**: conditional interaction supervision, nonseparable nonlinear response geometry learned through heldout episodes, one integrated deployed field, and an explicitly separated additive calibration. No new probability primitive, operator theorem or established priority claim is asserted.

## 3. Object, information and observation model

Let patient/source sample `p` provide contextual H&E representations `x_pi`, gene priors `q_g`, a measured panel `G_p`, and native-support counts `Y_pig`. The prior can be lawful fixed text/molecular embeddings. It cannot contain heldout target-patient RNA. Context may use the target H&E slide; this is declared H&E transductive context, with no target RNA.

Within a sample use the working observation model

\[
 Y_{pig}\ \perp\ Y_{pjh}\mid\lambda,\qquad
 Y_{pig}\sim\operatorname{Poisson}(\lambda_{pig}),\qquad
 \log\lambda_{pig}=a_{pi}+b_{pg}+S(x_{pi},q_g)+o_{pig}.
 \tag{1}
\]

`a_pi` may mix biology, cell amount and capture; `b_pg` may mix gene abundance and assay detection. Neither is scientifically identified by (1). A known offset `o_pig` is allowed only when available under the declared information contract. Target library size derived from target RNA is unavailable in H&E-only inference. Unknown factorable exposures can be absorbed in `a,b`; nonfactorable unknown gene-by-location efficiency cannot.

For a rectangle `r=(p;i,j;g,h)` with both genes measured at both spots, define

\[
 L_r f=f(x_{pi},q_g)-f(x_{pj},q_g)
       -f(x_{pi},q_h)+f(x_{pj},q_h).
 \tag{2}
\]

Then `log(lambda_ig lambda_jh/(lambda_jg lambda_ih)) = L_r S+L_r o`: both additive row and column terms cancel. This estimand is a relative spatial–gene interaction. It excludes gene-common spatial changes and slide-wide gene means. Those biologically meaningful components remain in the calibration channel below.

For the 2×2 table, write row1 margin `R1`, gene-column margins `Cg,Ch`, observed top-left count `T=Y_pig`, and `delta=L_r S+L_r o`. Conditional on margins,

\[
 p(T=t\mid R_1,C_g,C_h,\delta)
 =\frac{{C_g\choose t}{C_h\choose R_1-t}e^{t\delta}}
 {\sum_{u=\max(0,R_1-C_h)}^{\min(R_1,C_g)}
 {C_g\choose u}{C_h\choose R_1-u}e^{u\delta}}.
 \tag{3}
\]

This is the conventional Fisher noncentral-hypergeometric conditional law, audited by root's statistical package. Its negative log likelihood satisfies `ell'(delta)=E_delta[T]−T`, `ell''(delta)=Var_delta[T]`. A fixed-margin table with one possible value carries zero interaction information. Do not manufacture log ratios by pseudocounts or turn zero curvature into a measured response.

The Poisson assumption is substantive: independent cell-by-gene Gamma/NB noise, molecule sharing, gene-dependent contamination and heterogeneous cell mixtures can invalidate (3). A global or row-shared random multiplier acting on all genes is different: its separable nuisance can disappear after conditioning the relevant totals, so blanket rejection of every overdispersed model is incorrect. Overlapping rectangles yield a composite objective, not independent replicated observations or calibrated uncertainty. Prefer a prespecified disjoint table cover within an episode, or retain normalized composite weighting and declare the dependence. Normalize total weight within patient so rich panels/spots do not become independent patients.

## 4. A nonlinear nonseparable transfer geometry

Use shared contextual-image features `phi(x) in R^d` and gene features `psi(q) in R^m`. For `k=1,...,r`, learn matrices `A_k in R^(d×m)` and define

\[
 z_{A,k}(x,q)=\phi(x)^\top A_k\psi(q),\quad
 \kappa_A((x,q),(x',q'))
 =\exp\!\left[-\frac{\|z_A(x,q)-z_A(x',q')\|^2}{2\tau^2}\right].
 \tag{4}
\]

The joint metric on `phi⊗psi` is PSD, `D=sum_k vec(A_k)vec(A_k)^T`, rank at most `r`. Bound or fix `sum_k ||A_k||_F²=1` and bound `tau` away from zero/infinity to remove the scale tradeoff. Orthogonal rotations of the `z_A` coordinates leave the kernel unchanged; `A_k` are not identifiable biological mechanisms. The ordinary Gaussian-kernel construction proves PSD for arbitrary image–gene query sets. At fixed images its entries define an operator-valued kernel on gene functions; using priors instead of output indices permits cold queries.

The kernel changes **which measured responses can transfer to which image–gene query**. Molecular similarity alone cannot require the same neighborhood in tumor, stroma and immune contexts. All features and metric fits belong inside their fitting boundary. A high-capacity trainable `phi,psi` may overfit few patients; the least expensive construction starts with frozen strong encoders and low-dimensional projections learned in Stage1.

### Why a linear tensor replacement is insufficient

If (4) is replaced by `(phi⊗psi)^T D(phi'⊗psi')`, any finite representer mean can be written `phi(x)^T W psi(q)`. This is a bilinear model under a learned regularizer, not a new learned-function class. Worse, for one scalar coefficient vector `w` and PSD `D` with `tr(D)=1`, minimizing `w^T D^dagger w` can put all metric mass along `w`; a rank1 metric suffices. It does not learn a rich transfer geometry by naming an operator. The nonlinear Gaussian in (4) avoids the exact bilinear mean identity; heldout episodes below, rather than a raw-label alignment, select geometry for actual transfer. Neither step guarantees good generalization or unique geometry.

### A structural discrepancy from product kernels and fixed coregionalization

Take scalar `phi(x)=x`, `psi(g)=g`, `A=1`, and choose `2 tau²=1`. Then `kappa((x,g),(x',h))=exp[−(xg−x'h)²]`. For `x=1,x'=2,g=0,h=1`, a cross-image gene block contains entries `exp(−4)` and, after swapping genes, `exp(−1)`. They are unequal. A fixed-output LMC kernel `sum_l k_l(x,x') B_l(g,h)` with symmetric PSD `B_l` has symmetric gene blocks, regardless of the number of components. It cannot reproduce this kernel exactly.

The discrepancy survives quotienting: take genes `0,1,2`, uniform fixed gene centering, and image reference `x0=0`. Terms involving `x0` vanish after gene centering. The antisymmetric circulation of the remaining cross-image block is

\[
 (e^{-4}-e^{-1})+(e^{-9}-1)+(e^{-4}-e^{-16})\ne0.
 \tag{5}
\]

Double gene centering retains a nonzero antisymmetric component when this circulation is nonzero. This is an analytic covariance-geometry counterexample, not a demonstration of expression accuracy. Input-dependent LMC, transformable kernels, deep kernels and same-capacity MLPs can be stronger than fixed LMC; they must be treated as substantive rivals. Nonseparability does not by itself mean novelty or usefulness.

## 5. Quotient gauge and functional inference

Fix training-reference distributions `H0` over image contexts and `G0` over gene priors before final fitting. Define the double-centering operator

\[
 C f(x,q)=f(x,q)-\mathbb E_{X\sim H_0}f(X,q)
 -\mathbb E_{Q\sim G_0}f(x,Q)
 +\mathbb E_{X,Q}f(X,Q).
 \tag{6}
\]

This declares one gauge for the quotient by `a(x)+b(q)` and satisfies `L_r C=L_r`. It neither estimates true capture nor gives an absolute biological scale. Fixed references make an output independent of the other genes included in a user's query. Re-centering over a requested panel would change predictions when that panel changes and is prohibited. Panels need not match across patients; references are image/prior objects, not target RNA.

Let `kappa_C=C_z C_z' kappa_A`. It is PSD because applying fixed linear functionals to a PSD kernel preserves PSD. The rectangular observation kernel is

\[
 K^\square_{rs}=L_r^{(z)}L_s^{(z')}\kappa_A(z,z')
 =L_r^{(z)}L_s^{(z')}\kappa_C(z,z').
 \tag{7}
\]

Its 16 signed evaluations handle both anti-aligned and aligned interactions without declaring that all genes must respond positively. The usual representer form for a regularized functional likelihood is

\[
 \widehat S_A(z)=\sum_{r=1}^{R}\alpha_r L_r^{(z')}\kappa_C(z,z'),\qquad
 \widehat\alpha=\arg\min_\alpha
 \sum_r w_r\ell_r((K^\square\alpha)_r+L_r o)
 +\frac\lambda2\alpha^\top K^\square\alpha.
 \tag{8}
\]

For fixed kernel this is convex; singular Gram directions represent the same function, not identified coefficients. No local/global optimality guarantee is made for learning `A`.

This is inference from sparse count-supported functionals into one gene-query field. It does not fit unrelated pair scores and later invent a field. For any image triplet, spatial differences of the same deployed score sum to zero. Rectangular cycles satisfy the corresponding additive identities. This consistency is conventional functional integration; its advantage must be distinguished from a tied COAST head.

For feasible inference choose `M` training-only inducing queries `u_l`, define whitened Nyström features `b(z)=K_UU^(−1/2) k_U(z)` on its positive subspace, and apply `C` to them. Set `S(z)=b_C(z)^T beta` and `v_r=L_r b_C`. Replace (8) by

\[
 \widehat\beta_A=\arg\min_\beta
 \sum_r w_r\ell_r(v_r^\top\beta+L_r o)+\frac\lambda2\|\beta\|^2;
 \quad H_\beta=\sum_r w_r\operatorname{Var}_{\delta_r}(T_r)v_rv_r^\top+\lambda I.
 \tag{9}
\]

Use damped Newton/CG with stable log-sum-exp for each finite support in (3). These are algorithm instructions, not executed numerical code. Approximation changes the estimator; inducing support/rank must be disclosed. Ordinary squared-loss GP/KRR uncertainty does not carry over to this count/composite model.

## 6. Learn geometry for transfer, then freeze it

Single-fit geometry can merely memorize a response. During **Stage1**, learn `A`, permitted projections and kernel parameters in patient/gene-block episodes. Each episode `e` has support rectangles from training patients and seen genes; query rectangles use a heldout training patient and/or withheld gene block. All query outcomes belong to method training, never untouched confirmation. Genes absent from an assay are missing, not zeros. Cold-gene blocks and paralog overlap require the eventual declared split contract.

\[
 \beta_e^*(A)=\arg\min_\beta J_{\mathrm{support},e}(\beta,A),\qquad
 \min_A\frac1{|E|}\sum_e
 \sum_{r\in\mathrm{query},e}\widetilde w_r
 \ell_r(v_{r,A}^\top\beta_e^*(A)+L_r o)
 +\rho\,\Omega(A).
 \tag{10}
\]

`J_support` is (9), not raw MSE or label-kernel alignment. Holdout episodes select a conditional transfer neighborhood; they cannot assure arbitrary organ invariance. For fixed inducing coordinates/projections and a positive ridge, the inner Hessian is positive definite. Implicit differentiation is obtained by `d beta*/d A = −H_beta^(−1) partial_A grad_beta J`; autodifferentiating a converged inner solve is a computational alternative. If inducing/reference features change with `A`, their derivatives must be retained. After geometry learning refit the response coefficient on the authorized Stage1 training sample, then freeze **image features, gene features, kernel, references and response**.

During **Stage2**, fit only ordinary additive calibration on the declared reference assay/support:

\[
 \widehat\lambda_{ig}=\exp[o_{ig}+\widehat a(x_i)
                      +\widehat b(q_g)+\widehat S(x_i,q_g)].
 \tag{11}
\]

Absolute Poisson/NB regression may estimate `a,b`; their parameterization is a direct baseline, not the innovation. It must not update anything used in `S`. Equation (11)'s log link ensures additive calibration cannot change any rectangle of the deployed log rate. Softplus after adding scores would break that exact property. A jointly optimized absolute loss could feed nuisance into the response encoder/metric; it would lose this strict separation and must not inherit the two-stage claim.

At deployment evaluate H&E/prior queries, integrate the frozen response, and add frozen reference-assay calibration. No target margins, counts, RNA library size, fitted target nuisance or target-RNA adaptation is used. Output expected native-support **reference-assay counts**, not actual capture-corrected molecule abundance. Uncalibrated source changes in `a,b` remain an absolute-prediction limitation.

## 7. Executable algorithm and cost boundary

1. Register native count/support/exposure and training patient/panel contracts. Obtain fixed lawful image/gene priors and H&E-only contexts. Fit any projection within its declared training boundary.
2. Fix references, inducing queries, rank/lengthscale/ridge ranges and finite patient/gene episodes. Construct only rectangles with measured cells; record overlap/composite weighting and zero-information tables.
3. For each geometry step and episode, evaluate nonlinear joint kernels, form functional features, solve (9), evaluate heldout conditional likelihood, and update geometry through the converged inner solution under its norm constraint.
4. Refit Stage1 response on all authorized training material and freeze it. Fit Stage2 additive log-rate calibration without gradients into response objects.
5. At inference chunk selected genes/spots, evaluate (11), and retain the same fixed gauge regardless of requested panel. Store the frozen prior/reference/inducing contracts.

No `N×G` output covariance is required. With cached joint embeddings, functional–inducing kernel evaluation is `O(R M r)` up to reference-centering costs; a dense Newton Hessian costs `O(R M²+M³)` per inner iteration and `O(R M+M²)` storage. Precomputing `A_k psi(q_g)` costs `O(G r d m)` and then joint embeddings `O(N G r d)`. Full-transcriptome inference still scales with `N G M`; low training cost does not automatically mean cheap whole-slide queries. Fixed-reference averages add predictable computation and can be cached; they must not be silently dropped.

Illustrative design dimensions `d=32,m=64,r=8` give 16,384 geometry coefficients; `M=128` gives a 128×128 inner solve. These are symbolic engineering examples, not benchmarked choices or resource authorization. A frozen lawful encoder plus this small head is feasible in principle with rented compute and public paired counts. Three CRC patients can support mathematical development and limited falsification; they cannot establish broad source transfer. Public HPC/other registered counts may add donor diversity only after actual pairing/panel/source identity is checked. No new wet-lab measurement is required, and no data download or compute job was run here.

## 8. Strong comparisons, losing cases and compact error check

The minimum rival set is the same contextual encoder/prior with (i) ordinary Poisson/NB query regression, (ii) tied COAST/query or within-gene allocation, (iii) the exact rectangle law with a bilinear score, (iv) the exact rectangle law with a separable kernel, (v) nonlinear joint kernel with ordinary absolute regression, and (vi) same-capacity nonlinear MLP with the exact rectangle law. Original DeepSpot-M/COAST and applicable MoLF remain task-matched strong methods. An adaptive kernel/LMC with comparable capacity is a valuable rival if geometry, rather than observation law, is the claimed benefit. These comparisons separate noise conditioning, capacity, functional inference and learned transfer geometry.

Explicit loss regimes:

- If real response geometry is separable, this method spends variance/compute on extra parameters; regularized product kernels can win.
- If two genes have identical usable priors and no distinguishing metadata, every deterministic query mechanism predicts the same response for them. Nonseparability cannot invent missing gene information.
- If a biological field changes every gene equally, rectangles vanish. Common-mode accuracy comes entirely from Stage2 and may fail under source/capture shift.
- If source modifies gene-by-location detection, or the count model is misspecified, row/column conditioning does not cancel the artifact.
- If margins are mostly uninformative, conditional learning discards substantial mean information without enough interaction information to compensate; absolute regression can win.
- If new morphology/prior queries are far from training joint support, a Gaussian kernel can shrink response toward zero or the reference calibration. Cold-gene extrapolation is a limitation, not an uncertainty guarantee.
- If a same-capacity MLP or direct conditional bilinear/query model gives the same useful behavior, credit the simpler estimator and do not claim geometry-specific benefit.

The first later check should be small: confirm invariant conditional parameter algebra, gauge/query-set consistency and deployed-response cycles; then use one declared public development source to compare exact response-law bilinear/separable/nonlinear-geometry treatments and ordinary query models. Retain absolute error/common-mode loss alongside response error. Stop this mechanism if response geometry adds no useful heldout patient/gene improvement, or if gains are explained by capacity/source information. This is a short falsifier, not a newly released benchmark, calibration or confirmation campaign.

**Current conclusion:** there is a coherent modifiable object and executable construction beyond conditional Poisson allocation, centered MSE or a renamed bilinear head. Its foundations are established. Novelty relative to broader metric/meta-kernel literature and useful VirtualST gain remain separate, unproved obligations. User final mainline selection remains reserved.
