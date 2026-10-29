# Shared morphology state, combinatorial formation and observable count-law learning

D392 /2026-10-26. Integrated working representative; no real fitting, efficacy, biological identification or final-mainline selection. Existing CONSTRUCTION/COMPUTATION and eb41d58 remain the previous implemented representative. Detailed completed alternatives and source-depth records remain in `work/research_hub_20261016/paradigm_evolution_20261026/{molecular,morphology,learning}.md`. This document is the new operation's mathematical authority. Actual finite implementation and checks will be reported separately after all source writers freeze.

## Purpose and lawful target

Learn which morphology scales jointly constrain molecular capacity/composition, allow simultaneous rather than exclusively competing response channels, and train the **deployed** native-count distribution directly. The intended useful change is coupled: shared morphology-compatible uncertainty reaches sender/receiver states; coactivation changes their nonlinear multigene formation; joint count-law signals teach dependence that native means alone cannot constrain. Each change remains separately selectable. Familiar hierarchical Gaussian, partition-function and proper-score foundations are credited below. No new information is created by the latent law.

Query inputs are fixed lawful image evidence, relative atom geometry, an H-only hierarchy and an explicit capture convention. Training additionally contains integer native counts, an observation mask and known group identities. Native bins are disjoint. Missing entries are absent, observed zeros remain observed. The estimand is E[Y|H,G,assay], with a model for its conditional distribution. No target total, RNA posterior, reference count retrieval or source-specific target adaptation enters prediction. Actual atom evidence acquisition and physical capture calibration remain unresolved; source-only support for supplied evidence does not produce them.

The fixed-data interface is `EvolvedQuery(query:QueryInputs,evidence:FixedImageEvidence,hierarchy:AreaHierarchy)`. The legacy query supplies geometry/C/IDs/metadata and lawful fixed microdomain descriptors for identity/control purposes. The new model encodes its explicitly supplied token evidence internally; it never passes learned features through the immutable QueryInputs constructor. Evidence/hierarchy/atom ordering must match. Arbitrary spot descriptors cannot be relabeled token evidence or atoms.

## 1. Joint H-conditioned state

Fixed evidence contains A atoms, bounded T tokens per atom and F token channels, token validity/area weights, recipe/provenance and atom IDs. A fitting-only weighted channel standardizer is learned from fitting evidence, never RNA. Its moments, fitting IDs and recipe are persisted. A trainable token network and weighted pooling make fine features; bounded-degree local graph and area-weighted down/up hierarchy communication make contextual features g. A local representation control omits multiscale communication; it must not retain unused coarse-network parameters.

For parent incidence P and atom areas D_l, restriction is R_l=D_(l+1)^-1 P' D_l, so R_l 1=1. Prolongation P preserves constants. These are morphology operations, distinct from random-state field formation and capture. The finite up/down network follows morphology.md A1 and its saved depth/width/bounds; no whole-slide dense attention is implied.

The supplied finite parent maps define an implicit orthogonal weighted-Haar matrix Q, with first local column sqrt(A_child/A_parent) and deterministic contrast signs/order. Each terminal region at the last supplied level has one root coordinate. The caller may stop before merging an entire connected component, so several terminal roots may lie inside one component. The result is an orthogonal forest, not necessarily one tree per component. Each root innovation is shared over its own terminal subtree; deterministic graph context and the formation field may still connect different terminal regions. It is represented by local bounded-size transforms, not a dense AxA matrix. Let aeff_j=1/max_a(Q_aj^2/A_a); this is geometry-only and prevents a fixed coefficient scale from vanishing as a root region grows. Define

    sigma_js=sqrt(aeff_j)*s_js(g),  xi_js=sigma_js epsilon_js,
    r=D_A^(-1/2) Q xi,  epsilon iid N(0,1),
    V_as=sum_j Q_aj^2 sigma_js^2/A_a,
    z_a=log A_a+log delta_a(g)-V_a0/2+r_a0,
    v_as=m_as(g)+r_as, s=1..S-1.

Then Z=exp z has exact untruncated expected mass A*delta, and p=softmax(v,0) is composition. All samples retain the complete joint state. The independent-noise control uses atom innovations with its own exact variance correction; it is an explicit alternate prior, not a silently diagonalized hierarchy. Basis-coordinate scale and -V/2 gradients both flow through the H network. The hierarchy variance diagonal uses recursive squared-transform propagation. Full Q/dense covariance is unnecessary.

## 2. State-dependent combinatorial formation, then capture

Keep t=Z(pE), r=pR and the original finite-volume/contact field:

    (D_A+tau_k L)u_k=t_k,
    c_k=eta_k J D_A^-1 t_k+(1-eta_k)u_k,
    x_ak=gamma_k r_ak c_ak.

E/R are positive column-normalized profiles, gamma positive, and geometry/area/C conventions remain explicit. Learned symmetric conductance modulation uses internal differentiable g; all random-state sender/receiver paths remain. Existing sparse finite PCG and first-order implicit adjoint are retained, including finite-residual failure boundaries.

For finite legal configurations q in Qset subset {0,1}^K, including zero and all singletons,

    log w_aq=sum_k q_k log x_ak + sum_(k<l) J_a,kl q_k q_l,
    J_a,kl=sum_s p_as J_s,kl,
    omega_aq=softmax_q(log w_aq),
    F_ag=Z_a sum_s,q p_as omega_aq B_sqg,
    lambda_ig=sum_a C_ia F_ag,
    Y_ig|w ~ Poisson(lambda_ig).

The lean representative enumerates all configurations at small K with J=0 (independent binding sites); optional bounded pairwise J adds cooperative preferences. The exclusive control enumerates only zero/singletons. Occupancy='independent' creates no J parameters; exclusive creates no unused pair-profile terms. Default positive structured profiles are softplus(base_sg+sum q_k main_skg+sum q_kq_l pair_sklg), with the declared positive floor, divided by the mean over(s,q) of gene sums. A full profile table is a distinct finite-capacity option if implemented.

For an unrestricted positive B table, the abstract transformation Z->cZ, B->B/c, gamma->gamma/c leaves F invariant and explains the old common scale gauge. The implemented softplus structured family is not generally closed under arbitrary B/c: inverse-softplus scaling can introduce higher-order configuration terms beyond the selected base/main/pair polynomial, and a fixed positive floor adds another constraint. Therefore the present global normalization is an explicit unit/model constraint on this structured profile family, not a proved harmless gauge fixing of every unnormalized structured model. It leaves Z's predicted mass and gamma's response scale learnable; no posthoc parameter/state rescaling is performed. Its full normalization derivative remains required. Bounds/positivity floors are saved model choices.

For K=2, independent full weights are 1,x1,x2,x1x2. A high joint profile supports an AND-like response low along each single-input axis and high when both increase, unlike the old exclusive convex ratio at fixed upstream x. This is an algebraic derivation, not an expressive separation from arbitrary upstream neural networks or a biological promoter identification.

For atom covector G=C' dL/dlambda, let d_aq=Z_a sum_g G_ag sum_s p_as B_sqg. Then dL/dlogw_aq=omega_aq(d_aq-sum_v omega_av d_av), dL/dlogx_ak=sum_q q_k dL/dlogw_aq and dL/dJ_skl=sum_a p_as sum_q q_kq_l dL/dlogw_aq. Composition additionally receives the J_a path, direct profile path and receiver/sender paths. Differentiable normalization and the original field adjoint complete the chain. Every latent realization reaches F before expectation/capture; no mean-state replacement is made.

## 3. Mean-anchored observable-law objective

No q is fitted in this representative. For selected **observed native** entries E and a vector t in (0,1)^|E|,

    c_t(Y)=exp(sum_e Y_e log t_e),
    a_t(lambda)=exp(sum_e lambda_e(t_e-1)),
    G_theta(t|H)=E_prior a_t(lambda(w,H)).

Poisson shot noise is integrated analytically by E[t^Y|lambda]=exp(lambda(t-1)). It is not exp(lambda log t). Independent prior rate batches A/B give means muhat_A/B and transform means Ghat_A/B. Use

    Rhat_d=.5 sum_(observed e) (muhat_A,e-Y_e)(muhat_B,e-Y_e),
    Shat_d=mean_(sampled probes) (Ghat_A-c_t)(Ghat_B-c_t),
    Jhat=(1/D)sum_b [sum_(d in b) Rhat_d/n_b
                     + beta sum_(d in b) Shat_d/d_b] + penalty.

n_b is observed native entry count; d_b is fitting scene count. beta>0 is prospective and saved, converting a dimensionless transform score to the selected squared-native-count convention. The primary mean term remains the original full masked native-entry target; probe sampling does not change it. Whole fitting groups receive equal weight in each component. Additional parameter penalty, if chosen, is applied once and explicitly changes the unpenalized statistical target.

Both batches are independent complete base-noise draws conditional on deterministic H context. Within each branch, shared coarse noise reaches all relevant atoms. Draws can be reused across probes and the two score terms. Squaring one finite batch average adds an unwanted integration-variance penalty. Both branches differentiate; Shat/Rhat may be negative in a realization and do not supply deterministic descent guarantees.

For a probe and branch A draw l,

    dShat/dlambda_l,e=(Ghat_B-c_t)*a_t(lambda_l)*(t_e-1)/L.

The native risk adds (muhat_B,e-Y_e)/(2L), with respective group/probe normalization and beta. Branch B is symmetric. Send the total covector through capture, structured profiles, complete occupancy, receivers/fields/senders, p/Z, hierarchy and H encoder. Use expm1(log_t) for near-one t. No discrete Poisson sample or likelihood-ratio gradient is needed, and no Hessian is required.

At population level E_Y[(Gtheta-c(Y))^2]=(Gtheta-Gtrue)^2+Var(c(Y)). A continuous probe law with positive density on an open product interval determines the selected finite count-vector law through PGF analyticity. Finite probes only constrain their sampled observables; singleton/pair probes do not identify arbitrary higher-order dependence. Native mean MSE has no oracle advantage from fitting a richer law. The mean anchor repairs weak tail/large-rate gradients of a bounded transform score; beta/scales still affect finite misspecified compromises.

## 4. Concrete finite probe law and fitted scales

The implemented initial probe families are singleton, same-bin cross-gene pair, cross-bin same-gene pair, cross-bin cross-gene pair, and full observed vector. These are support/index-defined, not RNA-value-selected. Family weights are fixed positive prospective numbers. For a scene, determine eligible families from its mask/IDs, renormalize those weights and record the resulting probabilities. Within a family, choose uniformly from eligible anchor entries, then uniformly from its eligible partner entries; this is the declared oriented-pair law, not claimed uniform over unordered pairs. Full uses all observed entries. Probes do not become independent biological samples.

For each selected E independently sample every coordinate v_e uniformly on a positive interval [vmin,vmax] after drawing a common scale component from a saved finite mixture. Set log t_e=-v_e/(s_g * |E|^support_power) times that component's positive scale. s_g=1+equal-group mean observed fitting count for gene g, using only groups with that gene observed. If no fitting group observes a gene, fitting fails rather than inventing its scale. This scale is a training transform bandwidth, not a query library size or output normalization. All scales and fitting membership are saved. The full-dimensional independent coordinates distinguish more than the distribution of sum Y; a shared scalar t alone would not.

Near/far or morphology-boundary strata and regional blocks are completed extensions in learning.md, but are not silently claimed present in this first sampler. Any later geometry-stratified law needs its own explicit sampling probabilities and cost. Full probes may saturate in large scenes despite support scaling; low-support and small-scale components preserve useful finite gradients but do not guarantee distribution learning.

For overlapping same-event unions QY, the correct transform is exp(sum_e lambda_e[exp((Q'log t)_e)-1]); treating each union as an independent Poisson count is wrong. The low-level shared-event transform accepts a supplied nonnegative Q and maps its log probes back to native entries. Fractional Q produces a Laplace transform of weighted summaries, not necessarily a count PGF. The default fitting probe families use native entries only.

## 5. Why joint supervision can teach shared states, and its limits

Our derivation: rates (aZ,bZ) with shared nondegenerate Z and (aZ1,bZ2) with iid Zi have identical means and marginals. Joint PGFs differ by Cov(exp(-a(1-t1)Z),exp(-b(1-t2)Z))>0. Thus joint probes expose a shared-law distinction that marginal losses cannot. Mixed PGF derivatives at1 yield E[lambda_e lambda_f] for distinct entries; same-entry second derivatives yield E[Y(Y-1)]=E[lambda^2], separating shot noise. The implementation does not estimate these derivatives from sparse groups; it scores bounded observables.

Generic shared source overdispersion may mimic coarse tissue noise. For an independent mean-one lognormal source multiplier, normalized covariance R_ef=exp(Sigma_gh)Rbase_ef+exp(Sigma_gh)-1; same-gene-pair spatial contrasts cancel the support-constant nuisance term. This motivates future spatial strata, not latent identifiability. No source random-effect module is included in this working representative. Source equalization alone is not nuisance removal. Capture-nullspace variation and interchangeable formation/prior explanations remain unconstrained.

Molecular history/stock filters, finite feedback, parent-capacity cascades, finer microtexture models, RWS and PGF characteristic-function alternatives remain fully developed in the worker drafts; they are not stacked into this representative. In particular, equal-marginal stationary stock history preserves the mean and has no automatic mean-prediction advantage.

## 6. Finite fitting, query and persistence

Initialize diverse parameters with a saved seed. Preflight every supplied scene, input identity/panel, token and geometry/device/dtype contract, unique scene/group memberships and finite prospective budgets. Fit evidence/probe scales on exactly those fitting scenes; no held group participates. For each finite global step, traverse the fitting scenes, encode deterministic context, draw independent A/B base noise, run full formation/capture, draw the declared probes, accumulate the two correctly weighted score terms and penalty, and perform one first-order optimizer update. Record attempted/returned/committed steps, all draws/probes, context/evidence visits, actual nested solver work and elapsed time.

Each step snapshots model/optimizer and publishes a new accepted state only after finite checks and a complete candidate snapshot. A numerical/deadline failure restores the previous accepted state, preserving consumed RNG and attempted work. Snapshot failure cannot leave an uncommitted optimizer state mislabeled accepted. The finite schedule is not convergence or monotonic descent. Shared parameters are trained jointly; there is no q step, source posterior or detached pseudo-target.

Query checks exact invariant input recipes and ordered panel, uses the saved evidence scaler, encodes H, samples full joint state, forms/captures rates and averages them. Return native mean, MC numerical standard error and model predictive variance mean+Var(lambda). Shared-event unions use Qdiag(mu)Q' shot covariance plus shared latent covariance; the existing Prediction result algebra can be reused. Query contains no training counts. A new image/hierarchy may have a different atom count while obeying the same saved recipe/depth limits.

Deployable persistence has a new explicit schema, exact wrapper/prior/formation configs, learned state, dtype, evidence/probe scales and fit IDs, panel, invariant provenance and finite schedule/receipt. Reload reconstructs the **new** classes explicitly and never calls the old FormationCapture factory. Training-terminal state separately contains optimizer and RNG states; no automatic resume API is claimed. Save is atomic new-file publication and does not overwrite a checkpoint. Counter snapshots describe actual work, not learned parameters. No full training tensor or q enters deployment.

Finite costs: bounded-branch hierarchy and encoder O(A) in node count at fixed width/depth; full formation keeps K sparse field solves per draw; full occupancy enumeration adds 2^K deterministic configurations at small declared K; two branches multiply complete forward/adjoint work by2L. Probe arithmetic costs O(L sum_probe |E|), and full probes retain scene dependence. Do not cut the formation graph for score subsampling. Exact costs include all replay/snapshots/failed attempts, with wall time separately measured. No realistic-scene performance is asserted.

## 7. Controls, provenance and current evidence

Independent choices: multiscale versus local image representation; hierarchical versus independent noise; exclusive versus independent-multisite versus pairwise-cooperative occupancy; mean-only versus positive-beta mean-anchored PGF score. A beta0 explicit control can remove the transform objective and its probe work, rather than constructing unused parameters. Generic positive formation, ordinary equally informed multiscale GNN and existing strong direct native heads remain important explanatory controls. Matching information/area/C/panel is essential. No new real comparison is released here.

Primary source inheritance and new reads are exact in the three worker records. Gneiting & Raftery2007 DOI10.1198/016214506000001437, author PDF Sections5.2-5.3/equations37-39 supplies proper kernel/characteristic-function scoring; our PGF/count-shot-noise algebra, unbiased two-branch learning and count/capture gradient are derived transfers. Bornschein & Bengio arXiv1406.2751v3 Sections2.1-2.3 and Rainforth et al. PMLR80/2018 Sections1-2 motivate the retained posterior-as-proposal alternative, not an implementation claim. Morphology's MGKNv2/LAPGAN selected original methods and inherited pinned XFuse reads supply multiscale precedents; molecular's Sanchez/Kondev2008, Shahrezaei/Swain2008 and Kumar2015 selected original model passages supply bounded configuration/stock inspiration. Exact URLs, versions, access failures and read limits remain in the worker ledgers; no full-paper/code audit or novelty-priority claim is made.

All current benefits are hypotheses. One authored tiny invented checker will target the new score gradient, shared versus independent law, complete finite integration and fresh-process persistence after all writers freeze. Existing core checks are not scientific evidence for this evolved model. No real pixels, encoder, fit, card, server or routine suite has been executed in this integration.

## 8. Implemented source boundary before root verification

New files are `evidence.py`/`hierarchy.py` (fixed token evidence, bounded H-only hierarchy and differentiable image prior), `cooperative.py` (structured configuration profiles and external-prior formation), `count_law.py` (native/PGF/shared-event scores and finite mask-only probe sampler), and `evolved.py` (input/scaler contracts, wrapper, finite learner and new-schema predictor). Old core/learner and their factories remain unchanged. The current token stem is a small learned MLP on supplied tokens, not a newly executed convolutional/raw-pixel encoder. Multiscale and local representations allocate only their actual networks. The full configuration profile tensor S*|Qset|*G and coefficient tensor L*A*S*|Qset| are materialized; gene chunks do not remove these costs. Limits keep K/configuration counts explicit.

`fit_evolved` builds scales internally from exactly the supplied fitting scenes; it rejects duplicate scenes, inconsistent recipes/panels and known patients split across groups. Caller groups are recorded without an automatic independence claim. The finite full fitting sum traverses every scene per step, with no group minibatch approximation. Probe sampler receipts include normalized eligible-family probabilities, anchor counts and actual coordinate/partner-scan work. beta0 is an explicit native-mean control: it does not sample or score probes. Fitted count-transform scales remain persisted provenance even in that control.

`check_evolved.py` is authored, not yet executed by this writer. It contains one complete invented successful one-step fit and one deliberate nonfinite optimizer-return fit to test rollback; these are two tiny computational invocations. It also checks exact PGF rate derivatives, analytic shared/independent rate-mixture distinction, overlapping shared-event transform, caller-state preservation, actual hierarchical synthesis and fresh-process new-scene reload. Its temporary checkpoint evidence is retained under the task's work directory. Execution is coordinated by root only after every writer freezes. An eventual pass would establish these finite contracts only.
