# State-dependent molecular formation and capture

2026-10-25 mathematical working draft, with D391 finite implementation on 2026-10-26. [COMPUTATION.md](COMPUTATION.md) and [INPUT_CONTRACT.md](INPUT_CONTRACT.md) describe `src/virtualst/formation_capture/`; targeted invented computational checks passed. No real fitting, efficacy validation or final-mainline selection. The previous rank-one source is preserved exactly at `7e49aba:knowledge/methods/molecular_grounded_virtualst/CONSTRUCTION.md`; its outcomes remain unchanged. This construction replaces that source as the object under discussion, not as an empirically superior estimator.

## 1. Positive technical operation

Learn an H&E-conditioned distribution of positive molecular capacity and competing state composition on image-defined tissue microdomains. Within each random realization, state-dependent sender emission reaches state-dependent receivers. Competitive receiver occupancy changes multigene formation nonlinearly. Capture then integrates the formed positive measure into native assay counts. Training RNA updates a posterior through this same count observation law and teaches an H-conditioned prior; deployment integrates that prior without target RNA.

The intended improvement is statistical sharing across genes, tissue context and supports while preserving molecular uncertainty inside the nonlinear formation operation. Reaggregation consistency alone is not statistical novelty or useful gain: simpler additive heads provide it. The substantive hypothesis is that this particular state-dependent formation and count-coupled learning yields better native prediction or data efficiency than equally informed ordinary models.

This is one representative paradigm, not three concatenated modules. State controls emission, susceptibility and formation simultaneously; the same count likelihood couples its training posterior. The representative uses continuous microdomain composition, a Gaussian latent law and a competitive occupancy response. Discrete cell marks, conjugate Gamma mass, extra source random effects, scene mixtures and kinetic simulators are alternatives, not stacked defaults.

## 2. Molecular foundation and explicit hypotheses

The explanatory chain is regulation -> nascent/mature RNA stocks -> protein stocks -> cell structure/adhesion/ECM, with local biochemical and mechanical feedback into regulation. A minimal kinetic scaffold is `du/dt=alpha-beta*u`, `ds/dt=beta*u-gamma*s`, `dp/dt=k*s-delta*p`. RNA-velocity work [S1] uses distinct nascent/mature observations to constrain parts of this chain. Ordinary H plus total counts does not identify these rates. Protein turnover [S4] likewise separates molecular stocks from rates. H&E observes section/stain-dependent structure, not every instantaneous molecular variable.

Specific shape/RhoA perturbations [S3] establish a reciprocal morphology-regulation example, not universal H-to-mechanics inversion. These facts motivate uncertain state and receiver-dependent response. SpotClean [S2] establishes a separate assay redistribution issue; its target-RNA fitting is unavailable at H-only query. Biological context formation and assay mixing must therefore remain different operators.

Our proposed bridge is that microdomain structure constrains a distribution of molecular capacity/composition; these affect sender propensity and receiver susceptibility; rapidly averaged competitive occupancy modulates an effective expression profile. No real ligand, receptor, cell type, causal effect, RNA velocity or physical rate is identified. The occupancy derivation below is an explicit minimal hypothesis, not a claim that all transcription, splicing and degradation equilibrate.

## 3. Inputs, assay units and geometry

For scene d, lawful query inputs are H&E `H_d`, image/registration geometry `G_d` and a declared assay convention. Training additionally observes integer native counts `Y_dig` and masks `M_dig`. Missing entries are absent; observed zeros remain observations. The estimand is `E[Y_dig | H_d,G_d,assay]`, in native captured-count units. It is not normalized expression or absolute molecules per cell.

Root input metadata in `reconstruction_20261025/coverage.json` confirms raw H&E JPEGs for all eight HER2ST sections, eleven paths because three are STNet aliases. Existing cache contains 768-dimensional spot vectors, no verified microdomain cache or segmentation. Array pitch is reported as 200 micrometers; actual capture diameter, JPEG micrometers-per-pixel and registration are unverified. Do not invent a 100-micrometer footprint or rename overlapping spot descriptors cells.

Future feature construction uses a deterministic nonoverlapping image-coordinate tessellation independent of assay queries, with a fixed tissue-mask recipe. Atom a has area `A_a>0`, normalized footprint `phi_a(x)` with integral one, and local plus context descriptor `h_a in R^F`. Atoms are integration microdomains, not identified cells. Overlapping image crops can supply context, but their crop area is not an additive mass unit. Cell-aware segmentation is an alternative that must be supplied equally to controls. No new encoder forward, segmentation or geometry estimation has occurred.

For native capture weight `w_i(x;chi)`, define `C_ia(chi)=integral w_i(x;chi)phi_a(x)dx`, an `I x A` matrix. Chi includes registration, footprint and collection convention. Until calibrated, use explicitly convention-specific fixed C, with bounded geometric sensitivity alternatives. This is not a known measurement inverse or a calibrated uncertainty distribution. Do not fit an unconstrained blur and tissue intensity jointly or estimate target chi using target RNA.

Physical capture probabilities for disjoint bins require nonnegative C and total capture probability from each atom at most one. A geometric convention may instead use dimensionless weights with scale absorbed into assay-aligned intensity; it must not be advertised as molecular probability. Unknown gene efficiency, chemistry and source capture are not repaired simply by changing C. The initial scope is one supported assay convention. Off-tissue counts or external calibration could later identify a small nuisance model, but neither is silently presumed available.

## 4. Full latent law and state-dependent formation

Use A atoms, I capture bins, G genes, S>=2 composition components and K>=2 context/occupancy channels. These are capacity parameters, not counts of biological cell types/pathways. A rank-one/scalar replacement is a reduced control, not execution of this full operation.

At each atom let `w_a=(z_a,v_a1,...,v_a,S-1) in R^S`, with

    p_theta(w|H) = product_a Normal(w_a; mu_theta,a(H),diag(sigma_theta,a(H)^2)),
    Z_a=exp(z_a),    p_as=softmax(v_a1,...,v_a,S-1,0)_s.

Z is positive effective atom-integrated capacity and p is continuous microdomain composition. Explicitly parameterize `mu_z,a=log A_a+log delta_theta,a(H)-sigma_z,a^2/2`, where delta is positive expected capacity per reference image-area unit. Thus `E[Z_a|H]=A_a delta_a`: equal predicted density gives half the expected mass to a half-area boundary atom. A is the fixed relative pixel-area convention defined below, not verified physical area. This does not claim tessellation invariance. The anchored last composition logit removes its shift gauge. The initial diagonal prior is an approximation; it does not establish biological independence. H predicts this distribution, not a target library size. Numerical clipping/floors, if used, are declared model approximations and saved.

Let `E,R in R_+^(S x K)` be sender and receiver profiles. Define

    t_ak=Z_a sum_s p_as E_sk,     r_ak=sum_s p_as R_sk.

Let `W(H,G)` be a symmetric nonnegative tissue conductance graph, `L=diag(W1)-W`, and J a separate nonnegative immediate-contact averaging matrix with zero diagonal. Distance/adjacency define support; bounded image-interface modulation is predictive, not measured ECM permeability. For each channel,

    D_A=diag(A_a),
    (D_A+tau_k L)u_:k=t_:k,    tau_k>=0,
    c_ak=eta_k(J D_A^(-1)t_:k)_a+(1-eta_k)u_ak,    0<=eta_k<=1,
    gamma_k=exp(kappa_k)>0,     x_ak=gamma_k r_ak c_ak/d_k.

Use relative image-pixel areas normalized to a fixed reference atom area until physical calibration is established. This finite-volume convention distinguishes source amount t from field exposure u and remains positive definite for positive areas; contact averages source density. It does not establish invariance under changing tessellation. Tau is dimensionless and is not a measured micrometer diffusion length. Fix `d_k=1` in the uncalibrated representative. Normalize E and R columns by fixed positive sum conventions; gamma retains the effective dimensionless affinity/on-off-ratio gain needed to position occupancy saturation independently of arbitrary captured-count units. It is not separately identified physical kinetics. J/L change formation; C maps formation into capture. They are never interchangeable. A geometric graph Green operator is a structured neural operator, not evidence of physical paracrine transport.

### Fast occupancy elimination

Suppose an abstract site has unoccupied state0 and occupied states1..K. Conditional on slow w/H, transition `0->k` has rate `gamma_k r_ak c_ak`, and `k->0` has rate d_k. Stationarity gives

    omega_a0=1/(1+sum_k x_ak),
    omega_ak=x_ak/(1+sum_l x_al).

The conserved quantity is one occupancy unit, not scene RNA. Only rate ratios matter; no physical time is recovered. Treating these stationary proportions as a formation-rate average assumes fast mixing or many independent regulatory units. Finite-rate switching would add temporal burst variability, so the following Poisson law is an effective model, not the exact marginalized finite-rate CTMC.

Let `B_skg>0`, k=0..K, be effective multigene formation profiles. Define

    b_akg=sum_s p_as B_skg,
    F_ag(w,H)=Z_a sum_(k=0..K) omega_ak(w,H)b_akg(w),
    Lambda_g(dx)=sum_a F_ag phi_a(x)dx,
    lambda_ig(w,H,C)=sum_a C_ia F_ag(w,H),
    Y_ig|w,H,C ~ Poisson(lambda_ig), independently on disjoint native entries.

B absorbs production/processing/lifetime/capture convention; those processes are not separately identified. Profiles may suppress a gene relative to unoccupied state while remaining positive. B rows need not sum one, so occupancy can change total panel expression. Fix the mean over `(s,k)` of `sum_g B_skg` to one using differentiable `B=positive_raw_B/global_norm`. The exact common scale symmetry is `Z->cZ, B->B/c, gamma->gamma/c`: t/u/c exposure scale by c, occupancy stays fixed and F is unchanged. Prior logmass location shifts by log c; if an existing training state is explicitly transformed, q logmass location must shift too to preserve KL. The selected normalized parameterization avoids posthoc state rescaling, but requires its full normalization chain. Priors/penalties are defined in these fixed gauge coordinates and can break other reparameterization symmetries; they are not claimed scale-invariant biology. Z and scene total remain free. No fixed scene mean is imposed.

State uncertainty enters sender t, receiver r and profile b before nonlinear occupancy and capture. This dependence is what must survive implementation. Replacing it by a fixed H graph followed by a fixed bank would discard the intended mechanism.

## 5. Prior integration, covariance and shared-event queries

The deployed estimand is `mu_ig=E_[p_theta(w|H)] lambda_ig(w,H,C)`. Every realization passes through complete formation before averaging. In general `E[F(w)]!=F(E[w])`, and substituting `E[Z],E[p]` also fails because sender capacity, receiver susceptibility, occupancy denominator and gene profiles interact. The project already recognized nonlinear-observable averaging; this construction changes the joint object and count-law learning rather than claiming that identity is new.

For distinct entries, `Cov(Y_ig,Y_jh|H,C)=Cov_w(lambda_ig,lambda_jh)`; diagonal variance adds mu. Composition/occupancy competition can yield negative cross-gene covariance, while shared mass can yield positive covariance. Neither sign nor calibration is guaranteed. This repairs the representational restriction of independent positive Gamma factors, not a demonstrated defect in current tissue data.

For unions of the same disjoint native bins use one shared vector Y and `Y_Q=QY`: `mu_Q=Qmu`, `Cov(Y_Q)=QCov(Y)Q'`. Overlapping same-gene unions share shot-noise covariance `sum_i Q_qi Q_ri mu_ig`; do not draw them independently. Fractional Q gives weighted summaries, generally not integer counts. A new finer assay C* defines a different observation law, whose molecular-event coupling to old counts is not determined by mean additivity. Changing latent tessellation is not an invariance of the fitted model. No single-cell/super-resolution accuracy follows.

## 6. Same-law posterior learning

For each fitting scene use `q_psi(w)=product_a Normal(w_a;nu_a,diag(sq_a^2))`, with `sq=exp(ell)`. Scene-specific q starts at the H prior and is optimized using training counts. It is not persisted as a deployment input. Although q factorizes, its optimization uses the coupled count likelihood; the factorization misses posterior correlations and can understate uncertainty.

The main learner minimizes a joint negative ELBO and prior-native mean-risk objective, not posterior reconstruction alone. Define the unnormalized negative ELBO per scene:

    J_d=E_q sum_(ig:M=1)[lambda_ig-Y_ig log lambda_ig+log(Y_ig!)]
          +KL(q_psi||p_theta(.|H)),
    KL=.5 sum_j[log(sp_j^2/sq_j^2)
               +(sq_j^2+(nu_j-mup_j)^2)/sp_j^2-1].

For group b let `n_b=sum_(d in b,ig) M_dig` and let D be the number of fitting groups. Use

    Jtotal=(1/D) sum_b (1/n_b) sum_(d in b) [J_d+rho R_d]+penalty,
    R_d=.5 sum_(ig:M=1) [mu_dig(H,C)-Y_dig]^2.

The whole scene KL and its likelihood receive the same group normalization; no extra atom-normalized KL is silently substituted. Rho is a fixed positive prospective configuration coefficient converting squared-count units to the log-score scale (inverse squared-count units under this convention). It is not tuned to the failed15-gene result or selected after held outcomes. The rho0 likelihood-only and pure prior-mean raw-risk versions are named alternative learners. Known patient/source grouping determines weighting; unknown patients remain unknown. Native count observations are never replaced by a soft matrix. Conditional source assignments under exactly this observation law are

    N_i:g | Y_ig,w ~ Multinomial(Y_ig; r_iag),
    r_iag=C_ia F_ag/lambda_ig.

Posterior allocation is `E_q[r_iag]`, not `E_q[C F]/E_q[lambda]`. Allocations can supply diagnostics or gradient bookkeeping; they are not independent teacher truth. Nonlinear occupancy destroys Gamma conjugacy, so earlier Gamma coordinate updates cannot be reused. The Gaussian pathwise learner below optimizes this actual joint model.

## 7. Exact derivative chain and approximation boundary

For sample `w=nu+sq*epsilon`, `epsilon~N(0,I)`, set `g_ig=1-Y_ig/lambda_ig` on observed entries and zero otherwise. Backpropagate `G_ag=sum_i C_ia g_ig`. Write `fbar_ag=sum_k omega_ak b_akg`. Then

    q_ak=dJ/domega_ak=Z_a sum_g G_ag b_akg,
    dJ/db_akg=Z_a omega_ak G_ag,
    dJ/dZ_a|direct=sum_g G_ag fbar_ag,
    dJ/dx_ak=[q_ak-sum_(l=0..K)omega_al q_al]/(1+sum_l x_al).

The competition subtraction includes unoccupied state0. The channel-scale gradient is `dJ/dkappa_k=sum_a x_ak(dJ/dx_ak)`; receiver and exposure covectors are respectively `gamma_k c_ak(dJ/dx_ak)` and `gamma_k r_ak(dJ/dx_ak)` with d=1. Continue through the field:

    gu_:k=(1-eta_k)gc_:k,
    (D_A+tau_k L)'v_:k=gu_:k,
    gt_:k=eta_k D_A^(-1)J'gc_:k+v_:k,
    dJ/dtau_k=-v_:k' L u_:k,
    dJ/deta_k=gc_:k'(J D_A^(-1)t_:k-u_:k).

For learned graph conductances the additional differential is `-tau_k v'(dL)u`; for edge(a,b) it is `-tau_k(v_a-v_b)(u_a-u_b)`. Add sender derivatives through `t=Z(pE)`, receiver derivatives through `r=pR`, and direct profiles through `b=pB`. Areas are fixed geometry in this derivative. The p-logit covector is `p_s(gp_s-sum_t p_t gp_t)` with the last anchored logit removed; z receives Z times its total mass covector. E/R/B normalization also requires its chain rule. Thus native residuals traverse random-state sender, receiver competition and capture, not only an image head.

Pathwise q gradients are

    dJ/dnu=E_q[d likelihood/dw]+(nu-mup)/sp^2,
    dJ/dell=E_q[(d likelihood/dw)*sq*epsilon]+sq^2/sp^2-1.

With q fixed, H-prior KL gradients are `(mup-nu)/sp^2` and `1-(sq^2+(nu-mup)^2)/sp^2` for mup and log sp. H-dependent graph parameters also receive their likelihood gradients. Under the selected `mup_z=log A+log delta-sp_z^2/2`, the log-density covector equals the mup_z covector, and the log sp_z covector additionally includes `-sp_z^2*(dJ/dmup_z)`. Area is fixed. For the prior-risk path apply the same transformation to each reparameterized prior draw, including its variance/sample path. No discrete relaxation or hidden categorical-score estimator is used.

### Unbiased prior-mean risk and its full gradient

Use two independent prior-draw batches A/B, each with Lr joint draws, to form `muhat_A,muhat_B`. Then

    Rhat_d=.5 sum_observed (muhat_A-Y)(muhat_B-Y),
    d Rhat/d theta=.5 sum_observed [(muhat_B-Y)d muhat_A/dtheta
                                      +(muhat_A-Y)d muhat_B/dtheta].

The estimator's expectation is R_d, and its pathwise gradient is unbiased under the stated regularity and exact forward computation. Both branches differentiate through the prior sample and the full formation/capture graph. Squaring one batch mean instead would add an unintended latent integration-variance penalty. The native covector to each lambda sample in batch A is `(muhat_B-Y)/(2Lr)`, and analogously for batch B; multiply by rho and group weight, then reuse the entire adjoint chain above. Q updates do not receive R because R uses the H prior, not q. During global steps q is held fixed for the ELBO term, while both independent prior batches and all H-dependent graph/profile paths remain differentiable. Rhat can be negative/noisy in a realization; neither it nor a stochastic global step supplies an ascent/descent certificate.

Fresh iid Gaussian samples give unbiased fixed-parameter ELBO/pathwise estimates under regularity; finite integration and numerical solves introduce practical error. Exact sparse Cholesky is an option when feasible. Iterative solves require primal and adjoint residual tolerances; implicit gradients are approximate at finite tolerance. Unrolled finite-solver derivatives define another algorithm and must be named. None establishes a physical equilibrium.

## 8. Finite learner, prediction and persistence

The complete schedule is:

    Initialize shared H-prior/formation parameters from fitting information only.
    Initialize diverse profiles and scene q from H prior; do not duplicate states.
    For T outer cycles under fixed group weights:
      For each scene, take Jq q-optimizer steps using Lq fresh joint samples.
      Hold q fixed; take Jtheta shared-parameter steps using Ltheta fresh q samples
        for the ELBO and two independent Lr prior batches for rho*Rhat.
      Every sample computes state -> fields -> occupancy -> F -> C F -> count score.
      Add exact Gaussian KL and prior-risk gradients through both prior batches;
        enforce declared positivity/gauge parameterizations.
      Record objective estimates, numerical state and all actual work.
    Save the declared terminal checkpoint and finite configuration.

Budgets are prospective configuration parameters, not chosen from held results. A stochastic step does not certify ELBO ascent or marginal likelihood convergence. No noisy backtracking is called guaranteed acceptance. Separate random streams can estimate reporting objectives; optimizing permanently against a tiny fixed quadrature set risks integration overfit. Numerical failure preserves the last finite snapshot and status; it does not justify dropping entries or changing the scientific target.

Query uses H/G -> the same atoms/features -> H-prior parameters -> Lpred shared joint prior draws -> full formation -> C projection -> average lambda. There is no target RNA, q, source allocation, target total or source posterior. The result is a finite approximation to the exact prior mean; save the seed and budget and report relevant Monte Carlo integration error. Antithetic samples may help but do not guarantee variance reduction. All region queries share the same draws to preserve reaggregation consistency. Evaluating formation at a mean latent is a reduced comparator, not an acceleration of the full method.

One sample costs approximately `O(A S K G+nnz(C)G)` plus K sparse field solves; iterative solves add `O(K Tsolve |edges|)`, and training adds adjoints. Each global step uses Ltheta posterior samples plus 2Lr prior samples; q steps and Lpred query samples are additional. Actual work multiplies by all q/shared/sample budgets. Feature extraction, graph construction, replay and failed steps count separately. Streaming reduces memory only if it preserves the full derivative dependencies. No measured runtime is claimed.

Save extractor/source/pretraining identity; atom/mask/feature recipe; relative-area reference and density-prior parameterization; coordinate transforms and unresolved calibration flags; C/J/L conventions; genes/masks; shared parameters including gamma and gauge/penalty coordinates; fitting-only scalers; q family and finite schedule including rho/Lr/group normalization; solver/tolerance definition; independent random streams; terminal status; group/source identities and Git source. Training q may be retained for reproducibility but excluded from query loading. Do not copy weights/full source closures into every event.

## 9. Historical differences and strong ordinary alternatives

The indexed full review is `reconstruction_20261025/history.jsonl` (92 registered lineage/diagnostic rows, not92 independent experiments; reading provenance explicit). D170 already used RNA posterior -> H prior; R already averaged nonlinear molecular observables; native_relation already decoded references before averaging; NTRI already had receiver-by-sender morphology blocks. XFuse has image-conditioned variational latent metagenes and support aggregation; sCellST has H-only weakly supervised cell aggregation. None of those capabilities is claimed new here.

The proposed difference is one state-dependent positive formation law with explicit capture and same-law posterior learning. Sender emission depends on random mass/composition; receiver competition depends on that realization; composition also selects formation profiles. C15's rich design contracted into a finite ridge learner; repeating such contraction to a fixed bank, scalar amplitude or mean state would not test this object. Historical scientific negatives, numerical failures and untested proposals stay distinct.

Nested and matched alternatives:

* Same H, atoms, C and full nonlinear prior-mean computation trained on raw native squared error. This isolates variational count teaching. Squaring one finite Monte Carlo mean adds integration variance; two independent batches give unbiased cross-product risk `.5*(mu_hat_A-Y)*(mu_hat_B-Y)`, with gradients through both batches.
* Deterministic w under the same formation map tests uncertain-state integration. `tau=0,eta=0` gives `u=t/A` and retains local random-state occupancy while removing cross-atom coupling. An explicit response-off flag sets x=0, or `B_skg=B_s0g` removes occupancy response. These answer different questions. Normalized E cannot be set to zero within its parameterization; the off flag is an explicitly reduced model. These contractions are not the full paradigm.
* Atomwise free positive gene head plus the same C; positive factor head; DeepSets/attention; global/spectral GNN with identical geometry/context/reference information. They share rebin consistency and may outperform the hypothesis.
* Same latent prior/capture with generic neural formation, matched for capacity/work. This isolates competitive parameterization rather than generic latent flexibility.
* Strong direct native prediction, fitting group/gene mean, stagewise and grouped-Gamma models. Extra microdomain information or references must be shared; otherwise their benefit cannot be attributed to formation biology.

Credible losing regimes include little morphology-associated molecular variation, invisible acute activation, wrong microdomain state approximation, inappropriate fast occupancy averaging, context operators crossing wrong interfaces, restrictive profiles, wrong capture/registration, and q explaining RNA-private variation instead of teaching H. More posterior fit cannot fix the last issue. Direct native-risk learning can be superior. These are hypotheses, not established causes of earlier failures.

## 10. Source trace and evidence limits

Full access/depth records are in `reconstruction_20261025/molecular_foundation.md` and `reconstruction_20261025/theory_transfer.md`; the following source facts are deliberately bounded.

* **S1:** [La Manno et al., Nature2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6130801/), DOI10.1038/s41586-018-0414-6. Main mechanism/estimation/failure text read through official EuropePMC XML; supplementary theory/code unread. Dynamic stocks motivate marginalization, not H-derived velocity.
* **S2:** [Ni et al., SpotClean2022](https://www.nature.com/articles/s41467-022-30587-y), DOI10.1038/s41467-022-30587-y. Primary model, estimation and background requirements read; supplement/code unread. Capture mixing is separate from signaling; present HER2ST kernel remains unknown.
* **S3:** [McBeath et al., Developmental Cell2004](https://collaborate.princeton.edu/en/publications/cell-shape-cytoskeletal-tension-and-rhoa-regulate-stem-cell-linea/), DOI10.1016/S1534-5807(04)00075-9. Original abstract only, PDF access failed. Specific mechanochemical feedback evidence, not general H inversion.
* **S4:** [Schwanhausser et al., Nature2011](https://www.nature.com/articles/nature10098), with2013 correction. Abstract/correction notice only; quantitative attribution is disputed by a primary reanalysis. No global variance percentage or rate is imported.
* **S5:** [Deep Sets, NeurIPS2017](https://papers.neurips.cc/paper/6931-deep-sets.pdf). Sections2-3 and selected experiments read; theorem domain restrictions retained. General invariant pooling and additive output measures differ.
* **S6:** [NCEM](https://pmc.ncbi.nlm.nih.gov/articles/PMC10017508/), DOI10.1038/s41587-022-01467-z. Original Models/objectives/optimization and linear/nonlinear/LR/CVAE variants read via XML. Receiver-sender interactions are established foundations; molecular/type inputs differ from H-only query.
* **S7:** [NicheNet](https://www.nature.com/articles/s41592-019-0667-5), DOI10.1038/s41592-019-0667-5. Primary algorithm figure description and selected validation text read, not full supplement/code. No network score is a measured transport constant.
* **S8:** [Lucy1974](https://adsabs.harvard.edu/pdf/1974AJ.....79..745L), theory-worker pp745-747/equations1,5,10-14 reading. Source assignment assumes an observation kernel; H itself is not a known linear RNA measurement.
* **S9:** [Gopalan et al.2015](https://www.cs.columbia.edu/~blei/papers/GopalanHofmanBlei2015.pdf), theory-worker model/appendix reading. Poisson allocations transfer; conjugate Gamma updates do not survive the nonlinear law.

* **S10 XFuse:** theory worker freshly read all182 lines of [official image.py at c420abb](https://raw.githubusercontent.com/ludvb/xfuse/c420abb013c02f44120205ac184c393c14dcd14d/xfuse/model/experiment/image.py) and operative sections of [pinned st.py](https://raw.githubusercontent.com/ludvb/xfuse/c420abb013c02f44120205ac184c393c14dcd14d/xfuse/model/experiment/st/st.py), web zero-based308-352/485-492/522-605. These build positive scaled metagenes, aggregate supports into NB counts and inherit an image-only guide. Targeted primary-index rendering of [author preprint](https://ai.stanford.edu/~bryanhe/publications/xfuse.pdf), Methods p5 equations11-13, exposed multiscale latents/image variational factors/joint likelihood; full published Methods inaccessible. No full-code audit or final-paper equivalence claimed. H-only generative latent fields/additive observation are prior art; proposed differentiation is the specified stochastic nonlinear formation and same-law posterior/prior learning.
* **S11 sCellST2026:** theory worker freshly read original cached Methods MIL/model-loss/training sections at `work/direction_discovery_20261012/vst/scellst_live_main.txt`; [published DOI10.1038/s41467-025-67965-1](https://www.nature.com/articles/s41467-025-67965-1) and PMC12858858 re-access were blocked. Positive cell predictions and mean aggregation already provide H-only weak supervision. Its NB alternative uses observed library scaling; retained analyses use normalized-log MSE. Those information/target choices cannot silently enter native H-only prediction here. The2025 DOI string does not contradict its2026 publication record.
* **S12 ASTRA2026:** [v1 primary preprint](https://www.biorxiv.org/content/10.64898/2026.09.30.755663v1.full) direct access403; theory worker's targeted primary-index rendering exposed abstract/Main/arbitrary-parent input text, not supplementary equations/code. Inference receives H&E, measured RNA and parent-support masks: zero-shot fitting is not RNA-free query. Arbitrary-support geometry is relevant prior art with a different information contract; no performance figures are imported.

These fresh primary readings are attributed to the theory worker and recorded in theory_transfer Sections11-12; this writer read those records, not every linked source independently. No literature saturation/priority claim is made. The competitive occupancy stationary law is our explicit minimal model derivation, not source-validated tissue kinetics. Logistic-normal composition, predictive graph conductance and posterior factorization are modeling choices. D391 implements this full generic operation and records finite numerical choices separately in COMPUTATION.md; actual atom-feature acquisition, real-data comparison and scientific efficacy remain pending.
