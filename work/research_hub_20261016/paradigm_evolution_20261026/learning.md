# Learning the H-predictable count law through complete formation

2026-10-26 / D392 / learning stream. Construction draft for cross-challenge and continued implementation; no efficacy or mainline claim. Sole write scope is this file. Read live AGENTS, PLAN18.3 (the dispatch named18.2), STATE, model policy, innovation guidance, scientific-brainstorming and construction-learning; full active CONSTRUCTION/COMPUTATION and operative core/learner source; reused reconstruction20261025 theory/history synthesis at its recorded depth. No data arrays, image/encoder work, fits, tests, server, install or canonical changes.

## 1. The useful changed operation

Two complete alternatives change how training RNA teaches the deployed law, while retaining random-state sender/receiver formation and separate native capture:

1. **Direct count-transform learning:** learn the H-only predictive distribution by matching its analytically marginalized Poisson probability-generating transform to observed native counts. Random tissue states still pass through full formation. Poisson shot noise is integrated exactly. No scene RNA posterior is optimized or distilled, so no private posterior coordinate reconstruction competes with the deployed predictor.
2. **Posterior-as-proposal marginal learning:** use RNA to construct an adaptive proposal for the same-law posterior, then importance-weight complete-data score gradients to learn the H-only marginal count law. The posterior helps integrate the objective; its variational approximation error is no longer directly an additive penalty on the model's population target. Finite importance bias and degeneracy remain real limitations.

These are different finite estimators of the same conditional count-law goal, not three extra heads or an additional weighting of the old ELBO. Both can support shared multiscale state, molecular history and richer occupancy, provided their joint sampling and observation law are explicit. The first is especially attractive when a whole-scene posterior has too many dimensions for useful importance weights. The second exploits RNA-adapted proposals when the posterior can be approximated well. Keep both until their operation, not terminology, resolves the relevant limitation.

## 2. What the current learner actually does, and what it cannot establish

`learner.py` alternates scene-specific diagonal-Gaussian q updates with global updates of masked Poisson NLL + KL(q||p_H) + fixed-rho unbiased prior-mean squared risk. Global q samples are detached from q parameters, and prior-risk samples use independent streams. This correctly executes its declared same-law objective. It does not force a posterior mean into a target bank.

However, negative ELBO equals negative marginal log likelihood plus KL(q||true posterior). A restricted q can therefore favor a generative model that makes its own posterior easier to approximate. More posterior steps address optimization error, not restricted-family error. Moreover, mean-risk alone does not identify conditional heterogeneity: distinct latent laws with the same captured mean tie. These are structural possibilities, not diagnosed explanations of earlier failed real methods.

At an ideal correctly specified population optimum, posterior teaching is not inherently wrong: averaging the exact posterior over Y conditional on H recovers the prior. The issue is finite groups, flexible H memorization, misspecified observation/source nuisance, and restricted/finite posterior inference. Neither an RNA teacher nor a distribution score creates information absent from H.

Observation units remain native integer entries e=(i,g), masks remove absent entries and retain zeros, independent evaluation units remain known patient/source groups. For every method below:

    xi ~ base noise
    w = T_theta(H,G,xi)
    F = complete nonlinear formation_phi(w,H,G)
    lambda = C F
    Y_e | xi,H,G,C ~ Poisson(lambda_e)

The target is the conditional native-count law and its mean E_xi lambda. No target library size, normalized RNA, q, or fitted target source effect enters query. Latent coordinates have no truth status. Capture-null directions remain unidentifiable from these observations even when the predictive count law is learned perfectly.

## 3. Construction A: direct count-generating-transform score

### 3.1 Estimand and exact shot-noise integration

For an observed finite entry subset E, choose t_e in (0,1), and define

    c_t(Y) = product_(e in E) t_e^Y_e
    a_t(lambda) = exp(sum_(e in E) (t_e-1) lambda_e)
    G_theta(t|H,C) = E_xi a_t(lambda_theta(xi,H,C)).

The conditional Poisson identity is E[c_t(Y)|lambda]=a_t(lambda). Thus G is exactly the joint probability-generating function (PGF) of the model's captured counts on E. This is our elementary derivation from the existing observation law, not a claim imported from the kernel-score paper. It uses lambda*(t-1), **not lambda*log(t)**. It integrates the declared effective Poisson noise, not a different count model.

Choose a fixed measure nu on (0,1)^|E| with positive density on an open product interval. The population loss for a conditional law is

    S(theta;Y,H,E)= integral [G_theta(t|H,E)-c_t(Y)]^2 nu(dt).

Conditional expectation under the true data law equals

    integral [G_theta(t|H,E)-G_true(t|H,E)]^2 nu(dt)
      + integral Var_true(c_t(Y)|H,E) nu(dt).

The second term is independent of theta. Equality of the continuous PGFs on an open product interval determines the finite count-vector law by analyticity; hence the ideal full-support objective identifies that observable distribution. This is a derived population statement, requiring the stated support and correct conditional/missingness target. It is not finite-sample calibration, latent identification, or an oracle mean-MSE advantage.

Finite probe sets identify only their transforms. Singleton probes constrain marginals; pairs add pair dependence; neither identifies all higher-order joint dependence. Random dense probes with positive probability and continuous full-dimensional support retain population identification for a fixed finite observed vector, but can be statistically weak in high dimension. Sparse/projection probes are useful declared restricted targets, not full-law certificates.

### 3.2 Finite unbiased objective and all updates

For each sampled probe t, form two independent batches of L complete prior realizations, giving A_t=L^-1 sum_l a_t(lambda_l^A), B_t analogously. Use

    Shat_t=(A_t-c_t)(B_t-c_t).

Its expectation over independent branches equals the squared transform discrepancy. Do not square one finite average: that introduces Var(a_t)/L and systematically favors lower latent variation. Both branches must differentiate. For a rate in branch A,

    d Shat_t / d lambda^A_(l,e)
      = (B_t-c_t) a_t(lambda_l^A) (t_e-1)/L,

with the symmetric branch-B derivative. Sum/average over probes and send this covector through C, profiles, occupancy, receivers, fields, senders, composition and the H-prior reparameterization. No derivative of a discrete Poisson draw is required. q and KL are absent. The existing first-order implicit field adjoint is sufficient; no optimizer Hessian or posterior trajectory differentiation is needed.

An equivalent L>=2 U-statistic uses distinct latent pairs:

    Shat = [sum_(l != m) a_l a_m]/[L(L-1)] - 2 c mean_l a_l + c^2.

The numerator is (sum a)^2-sum a^2, so O(L) arithmetic per probe suffices. This single-batch form needs independent draws, excluding within-batch antithetic correlations unless the estimator is changed. Two independent branches can each contain internally unbiased correlated/antithetic averages; branch independence remains mandatory. Stochastic Shat may be negative without contradicting nonnegative expected discrepancy.

Finite algorithm:

1. Fit descriptor scaler on fitting scenes only; freeze ordered panel, capture convention, group IDs, probe distribution and transform scales. Initialize diverse formation and H-prior parameters as in the current core.
2. For each of T finite global steps, sample a known fitting group uniformly, a scene by a saved within-group rule, then an observed-entry subset E by a saved geometry/panel rule independent of its count values. Sample R probes t.
3. Draw independent whole-scene latent branches. Within each draw, shared hierarchy/history noise remains shared; run the complete coupled formation and capture before evaluating a_t. Entry subsampling never cuts the formation graph or independently resamples its atoms.
4. Average Shat over probes and selected supports with the stated group/scene/subset probabilities. Backpropagate the full two-branch covectors, then take one finite first-order optimizer step. Save finite-state transaction and attempted-work evidence as current learner does. There is no monotone-descent claim.
5. Repeat the prospective schedule; save terminal shared model and probe/scaler/identity configuration. Query uses only H/G/C and ordinary complete prior draws, returning native mean, latent variance plus shot noise and shared-event queries.

For a full deterministic fitting sum, define S_b as the average over scenes within b and their declared subset distribution; optimize D^-1 sum_b S_b. Unlike the old entry-sum log score, a joint transform is one bounded object, so blindly retaining 1/n_b would change group importance. Persist the selected normalization. Uniform scenes within group is explicit, and does not pretend all spots are independent. If sampling uses another probability, apply its exact inverse-probability factor or declare the changed target. Missing entries are omitted from E. An observed zero contributes t^0=1. Informative missingness still changes the observed conditional target unless separately modeled.

### 3.3 Saturation challenge and two coherent repairs

For high counts or large E, a_t and c_t become nearly zero, making the gradient uninformative. A fixed t=.5 everywhere would be an unacceptable default for high native counts. Use fitting-only scales s_e>0 and t_e=exp(-v_e/s_e), where v is sampled from a saved mixture of small and moderate positive scales. Scale by gene and support-size convention using fitting groups only; never divide target counts by a target total. Counts and predicted means remain native units. A continuous v distribution on a positive open interval preserves the PGF population separation; a tiny fixed bank does not.

Repair A1 mixes singleton, neighboring-entry, cross-gene, regional and occasional full observed-vector probes under explicitly positive probabilities. Smaller supports preserve gradients; broader probes teach shared heterogeneity. For different scene sizes the support recipe is defined by lawful geometry and ordered genes. This is a composite observable objective with the exact limitations above; it is not a fabricated dense full-law success.

Repair A2 replaces the real PGF with the complex characteristic function:

    b_omega(Y)=exp(i sum_e omega_e Y_e)
    a_omega(lambda)=exp(sum_e lambda_e [exp(i omega_e)-1])
    Phi_theta=E_xi a_omega(lambda).
    Shat=Re[(A-b) conjugate(B-b)].

Derivative in branch A is Re[conjugate(B-b) a_A (exp(i omega_e)-1)]/L, and branch B is symmetric. Characteristic functions determine count distributions when omega is integrated over a full-support interval of the torus; this also follows from the primary scoring-rule source's characteristic-function construction. Complex phases can retain contrast where nonnegative PGFs compress very different large counts, but introduce oscillation and still suffer damping exp(sum lambda(cos omega-1)). Frequencies near zero and sparse supports remain necessary for finite efficiency. A2 is a complete alternative implementation using real/imag pairs, not an automatic additional loss.

Small v/omega expansion shows that these scores increasingly emphasize mean errors near zero; broader probes learn distributional shape. This explains a tradeoff rather than guaranteeing native squared-error improvements. The strongest simple comparator is the exact same full formation/prior trained by the existing two-branch native-mean risk alone. If only mean accuracy matters and heterogeneity modeling consumes finite data, it may win.

### 3.4 Useful capability, persistence and finite work

The changed operation is a differentiable score of the actual H-only observable law with analytic shot-noise marginalization. It does not require log density of a complex hierarchy, a target posterior, or stable scene-wide importance weights. It can teach cross-gene/spatial mixture behavior that mean-risk alone cannot distinguish. Full nonlinear uncertainty remains inside a_t(lambda(w)); replacing lambda by its expectation changes the PGF and erases the very heterogeneity being learned.

Each step uses 2L complete formation forwards and their adjoints, plus O(R*L*|E|) transform arithmetic. Reusing each complete draw across probes is valid; probes need not be independent of each other for unbiased averages. Memory can stream probes after rate draws; reverse-mode storage for the whole formation remains. No arbitrary scene graph truncation is introduced. Persist core config/state, hierarchy/history recipe when used, fitting scaler, gene/assay/area contracts, probe distribution and scale fit IDs, normalization, streams, optimizer schedule/status. No q is necessary in training or deployment. No source code has yet been changed.

## 4. Construction B: same-law posterior-as-proposal marginal learner

### 4.1 Objective and information graph

Keep the same full conditional joint density p_theta(Y,w|H)=p_theta(w|H) p_phi(Y|w,H,C). Use observed entries only. Target the group-weighted negative marginal log likelihood, rather than ELBO:

    J=-sum_d alpha_d log integral p_theta(Y_d,w|H_d) dw,
    alpha_d=1/(D*n_group(d))

when retaining the old complete-entry normalization. q_psi(w|Y,H) is a fitting-only proposal. It does not supply deployment latent labels. All proposal support must cover the joint density; finite Gaussian scales give positive support in the base latent coordinates.

Draw L samples w_l~q, calculate log weights

    r_l=log p_H(w_l)+sum_observed log Pois(Y_e;lambda_e(w_l))-log q(w_l),
    pi_l=softmax_l r_l.

For fixed sampled w and detached pi, the model ascent direction is

    g_theta=sum_l pi_l partial_theta log p_theta(Y,w_l|H).

This is the self-normalized importance approximation to the exact posterior expectation of the complete-data score (Fisher identity). It is biased at finite L; do not call it an unbiased marginal gradient. The proposal changes estimator quality, not the exact target. An implementation must detach w for this complete-data score even when w was obtained by q reparameterization, and detach pi in the surrogate. Otherwise unwanted proposal/sample-path gradients change the stated estimator. All direct H-dependent formation/graph paths remain in partial_theta, with w held fixed.

For the H-prior Gaussian, its score uses posterior-weighted (w-mu)/sigma^2 and ((w-mu)^2/sigma^2-1) for mu/log sigma, with the existing area/density correction. Formation receives weighted Poisson native residual 1-Y/lambda in the negative-score convention and the full current adjoint. For hierarchy w=T(H,xi), perform the identity in the **base coordinate xi or hierarchy latents**, whose joint density is known; do not invent a nonsingular atom-space density for a rank-deficient hierarchical map. If T contains learned deterministic H-dependent mappings, retain those in the likelihood score with base latents fixed.

### 4.2 Proposal updates and finite schedule

Use a correlated proposal in base coordinates, for example q=N(nu, diag(s^2)+UU'), with modest rank r. Sample nu+s*eps+U*eta and evaluate its density by Woodbury and determinant lemma in O(m*r^2+r^3); m is base latent dimension. This captures shared scene/multiscale posterior dependence missing from diagonal q. It is not a claim that rank r recovers every interaction posterior.

With the current weighted samples detached, update psi by minimizing -sum_l pi_l log q_psi(w_l|Y,H). This inclusive-KL-style wake update encourages coverage. A finite scene-specific q can use trainable nu/s/U and requires no new RNA encoder. Periodic sleep updates are an alternative: simulate w~p_H and Y~the same count law, then fit q(w|Y,H). Scene-local q without an amortized RNA mapping cannot use novel simulated Y consistently, so **the default here is wake-only local q**; sleep is not silently attached.

Initialize q at the H prior plus a saved small correlated factor. For T cycles, take Jq proposal steps using fresh importance samples, then one or Jtheta global complete-score steps with fresh samples and fixed q. Use exact logsumexp arithmetic for weights, record ESS=1/sum pi^2, maximum weight and proposal/sample work, and preserve numerical failures. These are integration diagnostics, not effective independent patient counts or scientific success. Keep finite budgets prospective. Global updates do not have guaranteed marginal likelihood ascent. Save q/optimizer only in separate training state; deploy the H prior through full formation as before.

### 4.3 Degeneracy challenge and repair limits

For many correlated entries, one scene likelihood can concentrate its weights on one draw even with a reasonable local q. More draws can be expensive without solving the exponential mismatch. Low-rank q, hierarchy-aligned base coordinates and inclusive proposal fitting help coverage but do not guarantee it. A full repair can use annealed importance/SMC with invariant posterior-tempered moves, but requires complete transition/differentiation/work design and is not claimed completed here.

A useful finite alternative is a **composite marginal score** over declared observed native subsets: each subset's posterior weights use its likelihood, while each draw still computes the full tissue formation graph. This reduces information concentration per score and keeps shared latent coupling. It targets the selected subset marginals, not the whole-scene likelihood. Singleton subsets alone cannot learn cross-entry dependence; include lawful cross-gene/spatial subsets. This is a coherent changed objective, and must not be presented as an exact acceleration of full marginal MLE. Construction A learns the analogous selected observable law without importance ratios, so it is the direct stronger alternative when this repair is needed.

At L=1 the normalized-weight model update becomes an unweighted q-sampled complete-data update and loses the intended importance correction. That is a limiting control, not evidence that the full method has been executed. The strongest direct transfer is ordinary RWS on the same latent/core law; our contribution is the count/capture/base-coordinate integration and its finite information contracts, not invention of wake-sleep.

## 5. Source/group nuisance without an impossible invariance promise

Group equalization prevents large sources dominating the empirical objective; it does not remove source confounding. Source ID must not become a target RNA-derived adaptation key. If unknown source efficiency alters native counts and cannot be inferred from lawful H/metadata, the target E[Y|H,assay] necessarily averages that uncertainty. Removing every between-group component could delete genuine H-predictable biology and change the target.

A completed optional nuisance model makes this boundary explicit. Let one u_b~N(0,Sigma_u) be shared by fitting scenes from group b, independent of tissue base noise conditional on declared lawful assay metadata. Set

    lambda_dig = exp(u_bg - .5 Sigma_u,gg) [C_d F_d(w_d)]_ig.

A low-rank Sigma_u=VV'+diag(v^2) supplies multigene source covariance. The mean-one lognormal factor preserves E_u lambda conditional on the tissue draw. It changes covariance and likelihood but not the H-only mean by algebra under the specified independence. This is a source-noise hypothesis, not identified capture efficiency. Positive profile scale gauges remain as before; u is centered by construction rather than posthoc cancellation of fitted tissue means.

For A, sample u once per **group realization**, independently across A/B branches, share it across every scene included in that group's probe, and score native counts with the same transform formula. All V/v paths use ordinary reparameterized gradients. For B, include u jointly in q/base coordinates and its density, with one shared u for group scenes; take posterior-weighted scores. Persist Sigma_u and its lawful conditioning recipe. At a new group, integrate a fresh u from its prior; never load a fitted training u or infer it from query counts. Repeated query scenes known to share a new group can share its prior draw without observing RNA.

This separates unexplained group variation in a declared probability model. It cannot statistically identify source versus biology from one confounded scene per group. The independence assumption may be wrong, and mean-one nuisance can still alter finite fitting of tissue parameters. The simplest comparison is no nuisance with the identical learner; the historical grouped-Gamma construction is a stronger alternative for positive common variation. Treating source-conditioned known assay metadata as lawful requires actual availability at query, not a label invented from training counts.

## 6. Cross-stream integration and direct explanations

The morphology stream proposes `hierarchy.sample(H,geometry,eps_levels)->[L,A,S]` with shared coarse and area-centered detail coordinates. A needs only a reparameterized sample interface, so it can preserve this without an atom-space log determinant. B needs base-coordinate log densities and q in that same coordinate space. Parent-mass conservation does not prove invariance of nonlinear formation after changing tessellation; both learners target the actual fixed tessellation/capture law.

The molecular stream proposes bounded shared-history noise (AS+R rather than independent AS*T) and exact Boolean occupancy enumeration. A can integrate either through its lambda interface. A historical trajectory still provides no identified kinetic rate; it can be a useful structured function class with gene-class persistence. If every history model is only an unconstrained universal static decoder in disguise, its finite sharing/parameterization/cost must supply the useful increment. Boolean AND/coactivation has a clearer changed algebra: joint occupied configurations produce terms proportional to x1*x2 absent from the original single-site denominator 1+sum x. A generic equally informed nonlinear formation model remains the direct explanation to beat.

Neither method teaches atom truth in C's nullspace. Native and legitimate unions of observed bins can teach a common observable law; an unmeasured smaller capture region remains model extrapolation. For overlapping unions QY, a transform probe is exp((Q' log t)'Y), so its conditional expectation is exp(sum_e lambda_e [exp((Q' log t)_e)-1]). Do not multiply independent Poisson PGFs for overlapping query rows. Fractional Q gives weighted summaries; the same expression is a Laplace transform, not necessarily an integer-count PGF. This formula preserves shared captured events exactly.

## 7. Primary source learning and changed operation ledger

Fresh sources below were opened through primary author/arXiv/PMLR pages on2026-10-26. No new source code or full empirical reproduction was performed. Prior XFuse/sCellST/Gamma/Lucy/D170/R-lineage facts are reused from `reconstruction_20261025/theory_transfer.md` and active CONSTRUCTION at their explicitly bounded reading depths; this draft does not upgrade those depths.

| Source and exact version | Read depth and source fact | Our derivation/change |
|---|---|---|
| Bornschein & Bengio, Reweighted Wake-Sleep, arXiv1406.2751v3,20Dec2014, https://arxiv.org/html/1406.2751v3 ; DOI10.48550/arXiv.1406.2751 | Sections2.1-2.3, equations1-4 and surrounding limitations freshly read. Importance proposals yield unbiased likelihood estimates, while self-normalized score gradients are finitely biased. Separate model/proposal updates are supplied. | Apply complete-score learning to the same nonlinear formation/capture law, preserve native masks/groups, use hierarchy base coordinates, discard q at deployment, expose whole-scene importance degeneracy and a named composite alternative. RWS itself is existing work. |
| Rainforth et al., ICML2018/PMLR80, https://proceedings.mlr.press/v80/rainforth18b/rainforth18b.pdf ; arXiv1802.04537 | Introduction/Section2 equations1-2 and stated gradient-SNR finding freshly read; theorem proof and experiments not reread. Restricted variational families can affect generative fitting; tightening an IWAE objective need not improve inference-network learning. | Do not simply increase importance samples in the same shared ELBO objective. Separate proposal learning from model scoring; no transferred convergence or SNR guarantee for our local q. |
| Gneiting & Raftery, JASA2007, DOI10.1198/016214506000001437, author PDF https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf | Introduction optimum-score formulation and Section5.2-5.3, equations37-39 and characteristic-function example freshly read. Positive-definite-kernel scores are proper; integrated full-support characteristic-function discrepancy is strictly proper. No complete20-page proof audit. | Derive Poisson PGF and characteristic-function analytic noise integration, exact two-branch/U-statistic gradients through formation, masks/shared-event support rules and finite probe limitations. The kernel-score principle is reused; task-specific transform computation is our proposed construction, with no priority claim. |

## 8. Ready for constructive continuation

The first implementable slice is a separate `CountTransformSchedule`/learner over the current complete core with a declared observed-subset/probe sampler and two independent reparameterized prior branches. It can reuse transactional state, finite solver accounting and H-only Predictor without retaining q. A low-level transform score must accept rates, integer counts, masks and explicitly validated probe support; overlapping union transforms require the base-entry coefficient formula above. Native means remain predictions from complete prior draws.

This is not a release of real fitting or an instruction to run another card. Before implementation integration, the main mathematical cross-question is which observable dependence the selected probe family actually constrains, and whether useful mean teaching survives native-count saturation at realistic support sizes. A tiny equation check would later be justified for the exact PGF/CF covariance and gradients, not as scientific validation. The molecular/morphology streams can proceed simultaneously because the sampler-to-full-rate boundary is explicit.

All efficacy remains unmeasured. The currently strongest constructive direction is direct observable-law learning because it removes the private-posterior optimization route and analytically handles the count noise while retaining the full random tissue computation. Marginal RWS remains a complete contrasting learner when useful posterior proposals exist. No final-mainline selection is asserted.

## 9. Joint-probe repair after molecular/morphology cross-reading

Read the peers' complete M1 construction and morphology A1-A4/base-coordinate proposal. The exact-enumeration derivative has the required softmax subtraction and composition-to-J path; it can accept the transform rate covector in Section3.2 unchanged. The area-weighted basis prior must include -V/2 and its scale derivatives; a sampler-only learner avoids confusing its correlated atom law with a diagonal atom density. Both peers independently raised the same important failure: marginal probes cannot teach shared noise.

### 9.1 An explicit shared-versus-independent counterexample

Take two disjoint native entries with positive random rates. Under a shared model, lambda1=a Z and lambda2=b Z with E[Z]=1 and Var(Z)>0. Under an independent model, lambda1=a Z1 and lambda2=b Z2 with iid Zi distributed as Z. Their marginal count laws and means are identical. Every singleton PGF score therefore ties at population level. For a joint t1,t2 probe,

    G_shared=E exp(-[a(1-t1)+b(1-t2)]Z),
    G_independent=E exp(-a(1-t1)Z) * E exp(-b(1-t2)Z).

Their difference is Cov(exp(-a(1-t1)Z),exp(-b(1-t2)Z)), positive for nondegenerate Z and positive a,b,t<1. Thus a joint score genuinely observes a distinction unavailable to singleton training; it is not simply another weighting of mean errors. Exact Poisson marginalization ensures that the distinction concerns shared rate variation, not independent shot noise.

More generally, at t=1 the mixed derivative d^2 G/dt_e dt_f equals E[Y_e Y_f]=E[lambda_e lambda_f] for distinct native entries. Subtracting the product of first derivatives yields Cov(lambda_e,lambda_f). For the same entry, the second derivative gives E[Y(Y-1)]=E[lambda^2], so Poisson shot noise is separated by the factorial moment. These are interpretation identities; the implementation scores bounded transforms, not noisy empirical derivative estimates from a handful of groups.

The hierarchy can alter cross-support covariance before formation; formation itself can also couple initially independent atoms. Consequently a learned joint count dependence does **not** identify hierarchy variance separately from the field/occupancy law. Compare the same complete formation under hierarchy versus independent atom noise, and hierarchy under generic positive formation. This is a principled distinction between observable teaching and latent explanation.

### 9.2 Source-shared overdispersion can mimic coarse noise: a usable contrast

For the mean-one source multiplier of Section5 and base rates L_e independent of u, distinct entries e=(i,g), f=(j,h) satisfy

    Cov(Y_e,Y_f)
      = exp(Sigma_u,gh) Cov(L_e,L_f)
        + [exp(Sigma_u,gh)-1] mu_e mu_f.

Hence normalized covariance R_ef=Cov(Y_e,Y_f)/(mu_e mu_f) obeys

    R_ef = exp(Sigma_u,gh) Rbase_ef + exp(Sigma_u,gh)-1.

For two support pairs with the same gene pair and lawful assay convention, R_ef-R_vw cancels the support-constant nuisance term, leaving exp(Sigma_u,gh)*(Rbase_ef-Rbase_vw). This gives a concrete reason to include near/far and within/across-morphology-boundary pair probes at comparable support conventions. A source multiplier alone cannot reproduce a varying normalized spatial covariance pattern under these assumptions. The equation does not establish that its assumptions hold or that a handful of scenes estimates it accurately.

Do not fit an empirical covariance matrix and call it a new truth target. Instead sample paired native-entry probes from these geometry-defined strata and score their joint count law through the same two-branch objective. Their varying support relationships let the likelihood-free score see patterns that one scene-total probe would conflate. The native means inside the model are preserved; no empirical target-total normalization occurs. If an unconstrained nuisance is allowed a different spatial loading at every atom, this separation disappears. The restricted source model's intended role and losing regime must remain explicit.

### 9.3 Coactivation teaching beyond means

M1's full configurations retain shared random x in the exact partition. If two molecular realizations produce the same captured mean but different coactivation-induced cross-gene or cross-support mixture law, joint PGF/CF probes can distinguish them by the conditional-law argument. They need not identify J or a promoter configuration. If the full observable laws are equal, no score can distinguish their biological narratives; retaining the simpler representation is then a computational/statistical choice.

An instructive stylized construction has two genes conditionally high together only when both channels activate. A model that makes the two gene activations independent can match each marginal and mean, but misses joint tail/coabsence probabilities. Joint transform probes teach the missing dependence. Conversely, changing B or upstream H functions can mimic the same joint law, so a generic full-latent decoder remains a necessary direct comparison. This is a distributional capability, not a claim that transformed-law optimization automatically improves raw mean MSE.

### 9.4 Concrete finite probe family

For a later implementable representative, define a saved distribution over observed-entry subsets: singleton; same-bin cross-gene pair; same-gene spatial pair stratified by declared native-coordinate distance and H-only boundary relation; cross-gene spatial pair; a modest regional block; and a low-probability full observed vector. All selection probabilities are positive, specified prospectively and independent of realized RNA values. Missing genes restrict eligible observed subsets without turning missing entries into zeros. A component with no eligible subset is skipped and its probability renormalization recorded, changing the actual conditional score accordingly.

For each selected E, draw positive continuous probe coordinates using fitting-only scales. Joint coordinates must vary independently over an open product region: using only one common t for all entries identifies the **sum-count** distribution and can miss allocation/dependence distinctions. This is an important repair to a tempting cheap implementation. A shared scalar magnitude can be combined with independently varying coordinate ratios, provided the resulting distribution has the required full-dimensional support. Finite R remains an approximation and many probes reuse one group observation; R is never a sample-size multiplier.

## 10. Native-mean learning and bounded-score failure repair

A bounded transform score can assign a small difference to two distributions whose rare tails produce very different native means. Strict propriety does not imply useful finite raw-MSE learning. Worse, at badly oversized initial rates a fixed PGF probe can underflow to zero and have essentially zero gradient. This is a substantive learning failure, not cured by claiming that the population optimum is correct.

Three complete choices should stay distinct:

* Pure transform score with a broad continuous scale mixture and small-support probes targets the count law, but accepts this finite tail/mean weakness.
* Pure two-branch native-mean risk targets the existing primary mean estimand with full nonlinear uncertainty integration, but leaves variance/dependence unconstrained.
* A **mean-anchored count-law score** uses a feature map containing both native coordinates and bounded transform coordinates. Its objective is native mean squared discrepancy plus a prospective positive coefficient times integrated transform discrepancy. This remains a proper conditional-law score under finite second moments; it is strictly proper when the transform component separates laws. It is a complete alternative learner, not a claim that a coefficient is the innovation.

For the third choice, each global step reuses the same two independent full prior rate batches for the native mean cross-product and transform cross-product. Dependence between these two terms is harmless; independence is required across A/B branches for each product. The rate covector is the **sum** of the existing native-risk covector and Section3.2's transform covector. Every latent/formation parameter receives both. q remains absent. Coefficient and transform scales are saved before outcome inspection, with their native-count-unit conversion stated. This removes the current ELBO/private-posterior component while keeping a direct native-mean training signal and adding an observable dependence signal. At fixed marginal mean, only the transform term distinguishes heterogeneity; at saturated transforms, the mean term still supplies gradient.

A small-slope probe mixture is still needed, since mean gradients alone cannot initialize useful distributional shape. The coefficient affects finite compromises under misspecification and cannot be certified by propriety. Use the same parameterization/MC budgets for the pure-mean comparator. No setting is selected from an unseen real outcome here, and no empirical advantage is asserted.

Cross-stream conclusion after repair: the most coherent next candidate is M1 combinatorial formation with either the existing prior or morphology A's explicit hierarchical sampler, trained by the mean-anchored observable count-law learner. Keep formation, prior and learner changes independently selectable in source; do not require all three for a valid run. This is an implementation candidate, not final-mainline adoption or a real-study release.

## 11. Exact implementation-facing PGF algebra and model boundary

For one observed native subset with n entries, use `log_t[R,n]` strictly negative and finite, `rates_a[L,n]`, `rates_b[L,n]`, and native integer `y[n]`. The complete score algebra is:

    coefficient = expm1(log_t)                  # t-1, accurate near t=1
    observed = exp(log_t @ y_float)             # [R]
    feature_a = exp(rates_a @ coefficient.T)     # [L,R]
    feature_b = exp(rates_b @ coefficient.T)
    pgf_loss = mean((mean(feature_a,0)-observed)
                   *(mean(feature_b,0)-observed))
    mean_loss = .5 * mean((mean(rates_a,0)-y_float)
                         *(mean(rates_b,0)-y_float))

This mean_loss is **subset-averaged**; it is not automatically the original full-entry native risk. For the mean-anchored representative, compute the original masked whole-native-vector mean loss with its group normalization separately, then the subset/probe-averaged transform term with its declared group/scene weighting. Reusing the same full rate batches makes this straightforward. Subset-only mean scoring is an alternative with exact inverse-probability weighting if preserving a specified full-entry risk. Avoid silently letting probe sampling overrepresent certain native genes/regions in the primary mean component.

Use fixed `log_t` independent of current model parameters within a step. A model-adaptive probe law would change the score and its derivative; detaching such a law does not magically preserve a single fixed proper objective. Fitting-only scales and random probes from a frozen recipe avoid this. Whole vectors are indexed by the observation mask before arithmetic; no masked NaN/garbage count participates in a dot product. Native rates are nonnegative and finite. Real PGF exponents are nonpositive, so overflow cannot occur; numerical underflow and zero gradients remain the finite saturation issue of Section10, not a reason to clip rates or alter counts.

Minimum model interface:

    context = encode(lawful_H_evidence, fixed_geometry)
    base_a = sample_base(context, independent_rng_a, L)
    base_b = sample_base(context, independent_rng_b, L)
    w_a = state_from_base(context, base_a)
    w_b = state_from_base(context, base_b)
    rates_a = capture(full_formation(w_a, context, fixed_geometry), C)
    rates_b = capture(full_formation(w_b, context, fixed_geometry), C)

Context may be deterministic and reused across branches without compromising latent independence. Shared stochastic augmentations would need to be conditioned on explicitly or independently sampled according to the intended prior law; an undocumented shared random augmentation can invalidate the cross-product independence. The first representative should use deterministic preprocessing/encoding and independent base RNGs. The morphology peer's later geometry-calibrated basis scale `sigma_j=sqrt(aeff_j)*s_j(H)` remains compatible; all sigma and -V/2 paths stay differentiable.

A future numerical check should compare PGF against an elementary two-point mixed-Poisson law analytically, exercise shared versus independent two-entry laws with identical marginals, and compare autograd to the explicit rate covector. That resolves the actual new computation. It need not rerun already verified core gradients or claim scientific gain. No such check was executed in this construction stream.

## 12. Root mathematical reread clarifications before execution

The integrated structured profile parameterization is not generally scale-closed. The familiar abstract invariance Z->cZ, B->B/c, gamma->gamma/c holds for a free positive table, but softplus of a base/main/pair configuration polynomial need not represent its inverse-softplus-scaled table without higher-order terms. A fixed positive floor further restricts that family. EVOLUTION therefore records global normalization as an explicit structured-family unit/model constraint, not a universal lossless gauge fixing. The implemented operation and differentiable normalization are unchanged; no numerical check is needed for this wording repair.

The actual AreaHierarchy is a forest stopped at the supplied final parent level. Each terminal region supplies one root coordinate, and one connected graph component may contain multiple terminal roots. Coarse noise is shared over that root's subtree; context/formation can still couple different terminal regions. EVOLUTION no longer asserts one root per graph component. Orthogonality and the exact variance synthesis apply to the supplied forest without forcing additional merges. This is an implementation-convention clarification, not a new scientific/resource choice.
