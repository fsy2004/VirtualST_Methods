# Molecular observables conditioned on histology

Construction notes, 2026-10-24. Owner: math/AI-transfer contributor; integration owner: scientific construction lead. Proposal only; no source/test/model/data execution. The frozen stagewise implementation remains reusable. A finite failed configuration is evidence for repairing its computation, not a veto on this direction.

## 1. Bottleneck and productive transfer

The current failure map identifies two useful targets: complex nested optimization consumed finite work without consistent native-count benefit, and D353 excess was concentrated algebraically in gene-mean errors. This suggests learning a compact molecularly meaningful output structure with explicit scene and local prediction. It does not establish the biological cause of those errors.

The promising change is to predict **conditional molecular observables**, including response observables, rather than one molecular latent point. Histology is incomplete information about molecular state. Averages of nonlinear molecular responses need not equal responses of an averaged state. A finite observable representation can carry the information required by selected gene/pathway/perturbation queries without repeatedly running a molecular foundation model on every image support.

New primary reading:

- Song et al., ICML 2009, [original paper](https://icml.cc/2009/papers/538.pdf), read rendered pp1–4, §§2–4, equations1–9 and start of dynamics section. Conditional feature expectations permit linear readout of function expectations; the conditional operator is estimated with regularization. The paper explicitly qualifies its function-space assumption and allows signed empirical coefficients. Transfer: use a finite learned molecular observable bank and image-conditioned expectation regression. Its distributional consistency theorem is not asserted for four correlated fitting groups.
- GEARS [official model.py](https://raw.githubusercontent.com/snap-stanford/GEARS/master/gears/model.py), read entire199-line file on current mutable branch. Gene and perturbation embeddings are graph-refined; perturbation embeddings are summed and passed through an MLP; a cross-gene decoder produces a residual added to input expression. Transfer: represent intervention composition before nonlinear response decoding and share gene geometry. Its actual forward uses basal expression; it is not already an H-only predictor. Paper full-text access failed here, so no claim of a fresh complete paper audit.
- scGPT [official model.py](https://raw.githubusercontent.com/bowang-lab/scGPT/main/scgpt/model/model.py), read initialization, `_encode`, `generate`, and forward sections through line402. It combines gene and expression embeddings, obtains a cell embedding, and offers gene-conditioned generation. Transfer: reuse a molecular gene/state coordinate system and a decoder, while supplying image-predicted state statistics. Presence of a generation method alone does not establish native captured-count calibration or perturbation validity.

Historical routing inspected: `knowledge/reading_index.jsonl` entries for conditional mean embeddings, Geneformer, CellOT and perturbation literature; no new full-paper claim for those historical entries. Current evidence reused from `knowledge/research_hub_20261016/project_reset_20261024/failure_reassessment_v001.md`. These sources motivate the computation below; the formulas and proposed repairs are this construction.

## 2. Complete finite observable learner

Let X contain lawful local H&E descriptors, fixed neighborhood geometry, and scene descriptors. Let S be a molecular state represented by an available frozen molecular encoder/decoder pair. Native supports may contain mixtures of cell states; S can instead denote a finite mixture state if the source model supports that operation. Let D_g(s) be its baseline molecular readout and T_p a separately learned molecular response operator for query p. Define

    f_(p,g)(s) = D_g(T_p(s)),        T_0(s)=s.

Choose a finite declared query bank P0 and molecular states s_j from permitted molecular training/reference material. Form a matrix F[j,(p,g)]=f_(p,g)(s_j). Center by molecular-reference means and compress F with a weighted low-rank factorization F≈Psi A. Then psi(s_j)=Psi[j,:] is a response-aware observable code, not necessarily the molecular model's own latent. The weights can emphasize the fitted native gene panel plus a small biological query set. Retain a constant coordinate.

For a molecular conditional distribution q(s|X),

    u(X)=E_q[psi(S)|X],
    r_(p,g)(X)=a_(p,g)^T u(X)+b_(p,g).

This is a finite approximation to conditional function expectation. Approximation error has two separable parts: molecular function-bank compression and image prediction of u. If a readout residual satisfies |f-a^T psi-b|≤epsilon on the represented states, its expectation error is at most epsilon there. This elementary bound does not certify unrepresented states or the underlying molecular model.

Two practical parameterizations:

1. **Small positive prototype measure.** Keep J molecular prototypes and predict pi(X)=softmax(h_phi(X)), with u(X)=sum_j pi_j(X)psi(s_j). Decode each prototype response once, then use matrix multiplication per query. The same pi is reused across all queries. This preserves joint consistency and positivity when prototype count readouts are nonnegative. Its convex envelope is enlarged by adding genuinely missing molecular states or context-dependent local decoder adapters, not by calling an exhausted mixture optimizer a scientific failure.
2. **Moment regression.** Predict u directly using a small H encoder and ridge/linear readouts. This is cheaper and need not enforce every moment as a valid distribution. Use for native prediction and finite query readouts when full generative sampling is unnecessary. A nonnegative native decoder supplies the raw-count prediction. The two parameterizations are alternatives, not required simultaneous branches.

Training information determines the attainable target. With paired native RNA, compute a training-only molecular teacher code t_i from permitted RNA preprocessing and, where available, posterior mixtures. Train the H network with

    L = R_native(m_phi) + gamma sum_i omega_i ||u_phi(X_i)-t_i||^2_K
        + lambda ||adapter||^2.

Here R_native is the existing observed-entry, equal-reported-group squared-count risk. K weights observable coordinates by readout importance and reliability. Native observation masking happens before subtraction. Teacher representations do not replace captured-count labels. Molecular outputs can be normalized/log-like; calibrate a positive native count bridge on fitting data:

    m_ig = softplus(b_g + q_g^T u_phi(X_i) + r_g^T h_phi(X_i)) + epsilon.

The residual term preserves capacity when the molecular bank misses morphology-predictable biology. An initial comparison can use a linear positive decoder or the existing small positive expert; no differentiated iterative head is needed. Fit finite Adam steps with a fixed checkpoint schedule. At deployment compute X, then u/h and native or molecular-query readout; RNA, teacher extraction and optimizer are absent.

For a response scenario, use the molecular readout a_(p,g)^T u+b directly, or apply the fitted basal count bridge only if its invariance across the queried intervention is declared. A normalized molecular response is not silently relabeled an absolute native captured-count change.

## 3. Make the molecular basis learnable from H

A high-variance molecular coordinate may encode technical variation or cell-state detail invisible to the current H representation. Regressing all coordinates equally can waste scarce optimization capacity. Use a small supervised compression inside the fitting boundary.

Let Z be centered H features, T the teacher observable matrix, and W row weights reflecting the actual group design. Whiten teacher covariance with C_T=T^TWT+rho I. Compute

    B = C_T^(-1/2) T^T W Z (Z^T W Z + lambda I)^(-1) Z^T W T C_T^(-1/2).

The leading eigenvectors V define coordinates T C_T^(-1/2)V that are relatively predictable from Z. This is an explicit finite-dimensional supervised-subspace transfer, closely related to classical multivariate regression/correlation machinery; no novelty of that machinery is claimed. Use shrinkage and very small rank. Since Z may itself improve, this basis is an initialization or occasional outer refresh, not a constantly differentiated eigenproblem.

Repair the danger of discarding useful but initially invisible molecular axes: preserve a small residual native head and retain a few prespecified response coordinates regardless of initial image predictability. Improve morphology features with the retained teacher targets, then refresh only when a useful learned representation exists. A low initial association is not proof that richer image/context features cannot predict the coordinate.

The native output bridge learns cross-gene sharing through molecular geometry. Gene-query completion becomes a plausible new capability when a gene's molecular loading is known, although missing-gene count calibration requires explicit information. This can improve the familiar basal prediction task before any intervention scenario is deployed.

## 4. Scene/local factorization that survives query deployment

Represent u_i = u_scene(X_scene) + u_local(X_i, neighborhood) - mean_scene u_local. Both scene operations use H only. During fitting, teach the scene and centered local components separately, with raw native risk still supervising their sum. The centering population is the declared complete native scene, not the arbitrary minibatch.

This prevents a local branch from learning an unstable scene offset by accident and makes scene-mean error directly trainable. Molecular coordinates share information between gene means. For masked panels, compute teacher scene summaries only over their observed support and record coordinate eligibility; do not manufacture missing assay values. If a coordinate cannot be reliably estimated from that panel, omit its teacher loss while retaining the supervised native pathway.

The proposal is a feature/learning decomposition, not a claim that scene means identify capture efficiency. It addresses the observed error location while allowing morphology-correlated capture and composition signals to contribute to prediction.

## 5. Response composition, counterexamples and repairs

**Nonlinear averaging is the central constructive issue.** Suppose S is equally likely -1 or +1 conditional on X and f_p(s)=s^2. The true conditional response is1; a point-latent predictor E[S|X]=0 followed by f_p returns0. A two-prototype measure, or the additional moment E[S^2|X], solves it. For affine f_p the two approaches agree. This gives a small decisive test of the changed computation.

**Basal aliasing is not cured by a larger decoder.** For D(s)=s, a point mass at0 and the symmetric two-point mixture have the same basal mean but different squared-response expectation. Basal count fit alone cannot select between these distributions. Useful repairs are: paired H/molecular-state-mixture teacher supervision; external response-trained structure; richer native gene panels that distinguish the states; or return the response range over the fitted basal-equivalent mixtures. Choose the first available source that supplies genuine information rather than adding arbitrary certainty. A model-derived scenario can still be useful for hypothesis generation while the response target remains unmeasured.

**Perturbation combinations.** A purely additive latent operator may miss interactions. Following the transferable GEARS operation, use a set-invariant query embedding c(P)=MLP(sum_p e_p), then response readouts conditioned on c(P). An explicit pairwise term sum_(p<q) e_p^T A(s)e_q is a smaller alternative when only a few combinations matter. Train these operators on molecular perturbation data; H learns the basal state measure. Non-additivity in the operator does not by itself establish patient-specific causal transport.

**Molecular state shift.** A fixed prototype bank can miss tumor or disease states. Add native residual capacity first; inspect whether error concentrates outside the bank. If so, introduce a few learned local state anchors initialized from fitting RNA and regularized toward the reference, or use the moment model. This repairs the bank limitation without abandoning molecular structure at the first miss.

**Finite sample behavior.** A failing teacher-distillation configuration can mean teacher mismatch, loss imbalance, rank choice, or optimization starvation. Distinguish these through the single changed operation: compare native-only, same-sized random/ordinary expression basis, and response-aware molecular basis with matched H features. An apparent gain over a weakened baseline is insufficient; a negative finite result motivates a targeted mechanism change.

## 6. Smallest decisive progression

No run is released by this note. First use a tiny known-mixture construction: H determines mixture weights, two states share a basal moment, and a nonlinear response distinguishes them. Compare point-latent and expectation-of-response prediction, plus affine-response control. This tests aggregation and the information supplied by teacher moments, not biological efficacy.

Then the first useful data question is narrow: can a compact molecular observable teacher improve native prediction or sample efficiency with the existing H features at matched finite work? Preserve the strongest available fixed/direct native comparator; include ordinary low-rank expression structure so the molecular contribution is visible. Teacher-code prediction error and gene-mean/local error decomposition explain a result, but native performance is the main answer. Only after a useful basal/representation signal should response scenarios be expanded and judged against appropriate response evidence.

Recommended integration: start with a response-aware molecular observable bank plus scene/local H prediction and native residual decoder. Retain prototype expectation as the coherent response deployment option. The scientific increment is a shared H-conditioned molecular expectation representation that answers basal and response queries, with nonlinear aggregation performed in molecular output space. This is a construction to improve, not a selected mainline or a claim of causal patient simulation.

## 7. Owner integration: unnormalized native measure

The scientific owner selected a leaner first operation for construction: positive unnormalized amplitudes a_k(H), with h_p(H,g)=sum_k a_k(H)B_p[k,g]+epsilon. B_p is the molecular prototype response expectation. Native basal counts train amplitudes directly, so this first slice needs no invented response teacher. This is a productive refinement of the normalized-prototype alternative above: it jointly models total captured amplitude and composition and avoids replacing E[total times composition|H] by a product of separate conditional means. Fix dictionary units/normalization because rescaling a and B otherwise leaves basal prediction unchanged.

The accompanying single discriminator compares a finite native-measure learner with a same-sized direct positive native head followed by the same known molecular linear response map. The latter can tie or win; that result would locate the gain in the supplied response structure rather than attribute it to mixture parameterization alone. A response-before-pooling comparison uses the same learned amplitudes to isolate nonlinear aggregation. An exact basal-null example retains the underidentified response regime. These are small constructed learning/operation questions, with no real biological or causal outcome claimed.

## 8. Fixed-budget weighted observable quantization and native bridge

The actual first result supports keeping response expectation but improving the native bridge: molecular native MSE was1.18064e-5 versus direct9.37471e-6, while response MSE was1.52547e-4 versus direct-plus-operator1.77199e-4. Source is retained `constructed_discriminator/run01/result.json`; no outcomes are inferred from the theory.

New primary reading: Lloyd, *Least Squares Quantization in PCM*,1982, [original paper mirror](https://web.stanford.edu/class/ee398a/handouts/papers/Lloyd%20-%20Least%20Squares%20Q%20in%20PCM.pdf), pp130–131, §§IV–V, equations13–14 and partition argument. With fixed partition and squared loss, the probability-weighted centroid is optimal; with fixed representatives, nearest assignment supplies the complementary step. The scalar result motivates the explicit finite weighted vector objective here; no global-optimality assertion is imported.

For state prior rho_j and declared observable geometry f_j=[standardized B0_j, sqrt(gamma) standardized(Bp_j-B0_j)], minimize sum_j rho_j||f_j-c_assignment(j)||² at fixed K. Both scaling and centroid calculation must use the declared prior. Average all already-decoded queries using the same cluster weights. This makes the information retained task-dependent without adding H-fit parameters. The positive bank can retain rare consequential responses through explicit query weights; prevalence weighting alone does not ensure that.

Independent constructive repair: separate compression approximation from amplitude learning. Given an actual conditional mass a_j(H), compute oracle compressed mass a_bar_k=sum_(j in k)a_j. Its query error isolates the dictionary/within-cluster approximation. Learned-versus-oracle response error measures a different object, and the two squared errors do not simply add because their cross term may have either sign. Evaluate every compressed bank under the same reference prior even if its construction used equal weights.

The owner's new bridge preserves a strong direct basal predictor d(H) and adds only molecular response structure not already represented by a basal linear operator Lp:

    query_p = positive_part[d(H)Lp + a(H)(Cp-C0 Lp)].

Choose basal L0=I, so the response branch cannot damage the native direct prediction. This is a useful repair of the observed native loss rather than requiring more steps for the old cone. A strong direct comparator receives exactly the same Lp and positive-part operation. Compare compression and learning contributions before attributing any gain to molecular grounding.

The predeclared next discriminator has12 reference states, fixedK3, nonuniform weights,32 training and23 new H rows, three compression arms and one shared direct fit,250 steps each with seed17. Arms are weighted basal-only, weighted joint basal/response, and equal-reference joint; no seed/budget search follows outcomes. Report common-prior observable distortion, oracle-mixture error, learned error, and direct-residual bridge. A concentrated single-state query is the losing regime: a prior-optimal centroid can fail a conditional mixture shift. This gives a concrete repair target—subdivide a response-sensitive cluster or learn a within-cluster correction—without treating finite failure as a rejection of the molecular approach.

## 9. Recoverable native-response operators and a dynamic extension

D368's learned response error remained7.1953 times its oracle aggregation error. That is a concrete reason to align reference construction with the basal information used by the H learner. Returning immediately to a differentiated NNLS hierarchy would reintroduce finite-solver cost exposed by earlier project lineages. A cheaper complete alternative is a molecular-reference-trained residual operator on native mixtures.

For permitted molecular amplitudes A, build X=A B0_observed and response targets Yp=A Bp. Fit weighted Lp from X to Yp, then fit a low-dimensional signed residual r_theta(X) jointly across queries. A small tanh code and linear readout minimize weighted squared residual error with a fixed finite schedule. Force the residual for observed basal genes to zero. Deployment is positive_part[d(H)Lp+r_theta(d(H))], where d is the frozen H-only native predictor. Unlike arbitrary coreset membership, the code is an explicit function of native basal information. Actual mixture scenarios are needed: training r on pure cells alone and feeding it averaged native counts changes its input law. The molecular operator can be compared on true held basal input before testing H predictions, separating reference recoverability from morphology learning.

New primary transfers:

- CellOracle, Kamimoto et al.2023, [original Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9946838/), context-dependent GRN inference and signal-propagation subsections around rendered lines375–408 freshly read. It uses regulatory candidate structure and cluster-specific regularized linear gene models to propagate perturbation effects. Transfer: construct state-conditioned response dynamics with molecular evidence instead of attaching an arbitrary response label to a latent direction. Selected Methods reading is not a full paper/code reproduction.
- Williams, Kevrekidis and Rowley2015, [original EDMD paper](https://robotics.caltech.edu/wiki/images/f/fa/DataDrivenApproximation.pdf), pp1314–1316, §2.2, equations10–13 freshly read. Lifted observable transitions are fitted by least squares, K=G^+A, with an explicit finite-dictionary residual. Transfer: learn a compact molecular observable basis whose evolution under response operators is approximately closed. No convergence theorem is imported to this finite H learner.

A substantive next paradigm is an **H-initialized molecular observable dynamics**: construct molecular pairs S,T_(p,dt)(S) from a legitimate response model/data; fit Psi(T(S))≈Psi(S)K_(p,dt) and gene readout D≈Psi C; predict u(H)=E[Psi(S)|H]; query u(H)K_(p,dt)C. This creates dose/time/query composition from one H-inferred expectation. Closure error and response supervision are explicit; molecular-model simulated pairs support model-derived scenarios, not measured patient intervention truth. When Psi is nonlinear, Psi(E[S|H]) is still wrong in general. Teach its aggregate expectations from valid mixture reference information or use observable coordinates recoverable from native measurements. The immediate residual operator is a finite static instance that can establish whether this extra molecular computation is learnable before a dynamic expansion.

The new discriminator keeps one bank and three modest fits: mixture-trained residual, pure-state-trained residual, and one shared H direct model. Same-mixture weighted linear prediction is the strong no-neural-operator control. Report true-basal and H-predicted-basal response errors separately, plus a nonnegative basal-null mixture pair. That pair quantifies an actual ambiguous response fiber; improving the recoverable component remains useful even when the fiber is nontrivial.

## 10. Actual recovery result redirects learning to molecular sensitivities

The retained `recoverable_discriminator/run01/result.json` reports true-basal response MSE1.68684e-6 for the linear reference map versus1.95360e-6 for the nonlinear residual; H-input response MSE is about0.01544 for both. The nonlinear-reference capacity is not the demonstrated bottleneck in this constructed law. Pure-state transfer loses substantially. This supports mixture-matched reference learning and a changed H-training operation, rather than a new residual depth or larger iteration cap.

Proposed next operation, not yet executed: let f(H) predict native counts and e=f-Y. For a fixed molecular response Jacobian J (native-gene by response-output orientation), optimize e M e^T with M=I+kappa JJ^T/c. Fix c from the reference and kappa before execution. For a linear response map L, the added term is exactly ||(f-Y)L||²: training-label-derived response relevance changes the native gradient without pretending that actual responses were observed. Its output covector is eM. A response-dynamics extension uses a finite weighted sum of time/intervention sensitivity Gramians in place of JJ^T. The original positive dynamics supplies those derivatives; no patient causal claim is introduced.

The essential simple control is diag(M), with matched average scale. It asks whether the useful improvement is weak-gene reweighting or the cross-gene directions supplied by the molecular mechanism. Compare raw-native and query errors at the same finite fitting budget; an improvement explained entirely by diagonal weighting is a useful simpler repair, not a failed direction. If a fixed response metric harms native accuracy, adjust the representation/optimization objective rather than hide the tradeoff behind a frozen native branch. Masked assays require an explicitly eligible observed-gene subproblem; applying dense M to NaN-filled targets is not valid.

## 11. After the paired-H loss: a mean-anchored molecular spatial field

The first actual paired-H comparison was negative: equal-F-group gene means achieved1.4648 mean H-group MSE, versus3.1158 anchor,4.4423 identity continuation and5.1489 full-contrast continuation. These rounded values are the root-reported saved run02 outcome, not a new recomputation. Mean-bias/centered-error attribution awaits the separate saved-output decomposition; a weak mean prior is already a demonstrated comparator problem.

Reused original project source: `src/virtualst/mean_preserving_circuit.py` and `knowledge/mean_preserving_count_construction_20261016.md`, freshly read. They normalize positive latent-state rates to preserve each native row's prescribed mean and isolate dependence gradients. The next proposal transfers the information-projection operation across spatial supports instead of latent molecular states; the old implementation does not already implement scene normalization.

For full H scene s containing N_s native supports, keep the strong fitting mean mu_g fixed initially and set

    p_ig = exp(z_ig) / sum_(j in scene s) exp(z_jg),
    m_ig = N_s mu_g p_ig,
    z_ig = q_theta(H_i, fixed neighborhood_i)^T V_g.

V can contain the measured molecular program and a small native residual basis. The network learns where shared gene programs are spatially allocated. Zero logits exactly recover the constant predictor; zero fitting mean gives zero output for that gene without an artificial floor. Whole-scene expected total is N_s mu_g for every H, so this first operation changes spatial allocation while preserving the useful baseline mean. It does not infer cell counts or perturbation outcomes.

Train observed-entry raw risk, optionally with a declared graph roughness penalty on the small program field q. For c_i=dR/dm_i and p_j=m_j/(N_s mu), the exact logit covector is

    dR/dz_j = m_j c_j - p_j sum_i m_i c_i.

The second term traverses the complete scene, including image supports whose RNA row is absent. Missing targets enter no residual, but their logits affect normalization. No detached trainable scene average or minibatch-dependent denominator is valid. Fixed descriptors allow full-scene logits/reductions and row-block reverse products without an iterative head solver. A finite convex commit against the constant prediction can retain a legitimate zero-progress result; fixed-F descent alone does not establish held improvement.

This first mean anchor may suppress real scene-level biological variation. A later scene-mean branch should be learned separately from scene image summaries against fitting group means with shrinkage toward mu, while the allocation branch learns within-scene structure. It should not recover arbitrary scene offsets indirectly through local field training. If the saved decomposition shows that centered spatial errors also dominate, preserve the constant option and repair field capacity, noise pooling or image information; do not assume normalization alone supplies signal. The useful change is a complete molecularly structured spatial redistribution estimator with exact scene gradients, not another metric multiplier or larger optimization cap. No new script, source implementation or run is released by this note.

The subsequently verified decomposition puts67.63% of full-versus-FMean excess in centered error and32.37% in mean bias; full-versus-identity gives26.75% and73.25%, respectively. These comparator-dependent algebraic terms are not causes. Mean preservation alone cannot explain away the primary failure. Bounded, shared program scores and an unchanged option are therefore substantive parts of the construction.

At the uniform field, the count tangent is mu_g times the logit loading. To represent mapped count direction v, use L_g=v_g/mu_g on positive means and zero on mean-zero/direction-zero coordinates, then normalize the entire loading by one common factor. This preserves the tangent direction; inserting independent per-gene floors would rotate it. Bounded program activation limits finite spatial contrasts, while the exact nonlinear allocation need not equal the linear tangent away from zero.

A complete prospective transfer-control alternative is a group-cross-fitted amplitude. Fit the same field on each three-group F boundary and predict its excluded complete scene using that boundary's mean. With group-equal held residual e and candidate spatial direction v, compute alpha_CF=clip(sum(w*e*v)/(sum(w*v²)+lambda),0,1), including unchanged alpha0. Refit the field on all F and keep alpha_CF fixed for deployment. This uses four fitting-fold trajectories plus one refit; it is a genuine extra cost, not one fit. It addresses observed spatial variance without H-based rescue, though neither its small-group estimate nor the all-F refit is guaranteed to transfer. Current tiny construction tests do not implement or evaluate this prospective selector and do not require a learning gain.

## 12. Separate image-only scene budgets

The fixed field budget is now complemented by a small independent estimator in `src/virtualst/scene_budget.py`; this is source construction, not a newly measured gain. Its initial scope is explicit: one complete scene per reported group, one target row per group. Target gene means use observed native entries only. Scene image descriptors concatenate the mean and population SD of all frozen descriptor rows, including supports with absent RNA. Thus unequal numbers of spots do not turn into unequal donor replication.

For each excluded F group, fit descriptor and gene-target mean/SD only on the remaining groups. Standardized descriptors are divided by sqrt(descriptor dimension), so uniformly duplicating all coordinates does not multiply the kernel scale. A fixed ridge1 solves the group-size dual system; no feature selection, nested nonlinear head or iteration-cap search is used. Transform predictions back to count coordinates and clip negatives to zero. The fold's pooled group mean is the constant comparison. Fit eta in[0,1] by the actual held-group raw-mean risk against that baseline, accepting only the existing finite improvement rule; eta0 is valid. Refit the same ridge on all F and deploy `(1-eta)*pooled_F + eta*positive_ridge(scene_H)`.

Both the unshrunk closed-form candidate and pooled baseline are retained in cross-fitted arrays for direct comparison; histories record the fitting boundaries, scalers, scalar A/B/eta and work. Four F groups require five tiny linear solves and zero Adam updates. The fitted artifact stores only image descriptor/gene identity, scalers, coefficients, pooled counts, eta and configuration. Prediction uses the complete H scene and fixed state, with no RNA or per-query fitting. The output is an explicit gene-mean vector; an allocation module can consume it but cannot update its parameters or alter the budget through a shared trainable branch.

This improves a concrete restriction: real scene mean shifts become representable while the strong constant mean remains available. It can still lose with four noisy/adaptive groups, shifts outside the descriptor support, or distinct tissue organizations sharing mean/SD. Its group-to-scene contract must be redesigned before treating multiple slides from one donor as independent targets. Cross-fitted shrinkage is not a generalization guarantee. Constant pooled means and the same unshrunk ridge are essential controls; any future richer scene representation must preserve that comparison and record its extra cost. No actual F or H run was performed while constructing this module.

## 13. D381 next operation: image-conditioned signed molecular exchange (2026-10-25)

**Decision, proposed and unexecuted.** After the current matched-rank discriminator,
implement finite signed molecular exchange *inside* the native allocation map.
This replaces a single shared loading with an image-dependent propagation
operator acting on gene-specific evidence. It uses the existing measured response
ratio and frozen H features; it requires no new molecular acquisition. Current
rank-one and separate scene-budget source remain frozen. This section reports no
new fit, test or efficacy result.

Source reconstruction: [CellOracle original Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9946838/)
uses context-specific gene models and propagation after perturbation; section9
records the previously read Methods scope. [GEARS official source](https://raw.githubusercontent.com/snap-stanford/GEARS/master/gears/model.py)
uses graph-refined gene representations and a cross-gene residual decoder;
section1 records the previous code-reading scope. Their useful change is
contextual propagation between genes instead of an independent readout. Our
available Kang contrast is **not** their regulatory graph, intervention model,
or evidence of a breast-tissue mechanism. The signed co-response graph below is
a proposed associative inductive bias derived from that contrast. The finite
positive lift and its derivatives below are our construction, not a claimed
source theorem. Existing source-linked history and reading index are reused;
no fresh full-paper reading or external evidence is claimed.

### Object and internal revision

A fixed endpoint cone again ties every prediction to the measured response; a
signed linear smoothing penalty only changes the objective. Select instead a
finite, H-conditioned signed exchange computation, with an ordinary full-gene
input and exact identity endpoint. This permits context-dependent coactivation
and opposite-direction activation while retaining directions absent from the
reference. It is neither a perturbation forecast nor molecule conservation.

Within each fitting fold, retain its active genes A={g:mu_g>0}, scalers and
complete-scene contracts. Let r_g be the already available external dimensionless
response/control contrast; use its existing missing/support mask. On supported
nonzero pairs g<h set sigma_gh=sign(r_g*r_h) and

    c_gh = |r_g*r_h| / max(1, max_g sum_(h != g) |r_g*r_h|).

Unsupported/zero-reference genes have no reference edges and retain independent
image prediction. This does not fabricate correlations from missing values.
At H support i let h_i=tanh(x_i U+a), v_ig=tanh(h_i W_g+b_g), and lift the
bounded gene evidence into two positive channels:

    u_i,g,+^(0)=(1+v_ig)/2;  u_i,g,-^(0)=(1-v_ig)/2.

Use symmetric edge descriptors e_gh=[1, |r_g-r_h|/s, |r_g+r_h|/s,
|r_g*r_h|/s^2], with s=max_g |r_g| (all-zero r gives identity). An H-dependent
gate a_i,gh=sigmoid(h_i^T B e_gh+b) learns which molecular relations can help
predict native counts from that image context. c is fixed; B,b learn only from
paired F raw-count loss. No RNA-derived context gate exists at deployment.

Build a symmetric 2|A| graph: connect (g,+) to (h,+) and (g,-) to (h,-) when
sigma=+1; connect (g,+) to (h,-) and (g,-) to (h,+) when sigma=-1. Each edge
has weight w_i,gh=c_gh*a_i,gh. Let L_i be its graph Laplacian and

    P_i=I-L_i/2;  u_i^(k+1)=P_i u_i^(k), k=0,1 (K=2 fixed),
    z_ig=u_i,g,+^(2)-u_i,g,-^(2),
    m_ig=N_scene * mu_g * softmax_scene(z_.g)_i.

Rows of L have degree<=1 by construction, so P is nonnegative and stochastic;
channels stay in[0,1], z stays in[-1,1], and the existing exp(+-2) allocation
bound holds. Complementary channels remain complementary because the lifted
operator commutes with channel swap and preserves constants. Two exchanges
propagate signed, image-specific information along paths without an equilibrium
solve. Native scene budgets are restored by the last normalization, not by
claiming gene-space exchange represents biochemical conversion. With K finite,
independent gene directions are attenuated selectively rather than projected
onto a fixed response axis. No channel state is interpreted as expression count.

### Complete learning and deployable state

Minimize the existing observed-entry, equal-reported-group raw-count squared
risk plus fixed ridge on U,W,B. Use the existing finite full-scene optimizer and
checkpoint/constant-commit schedule; initialize U,W exactly as the corresponding
free-gene control, B=0,b=logit(.1). Reference magnitudes are fixed before F folds;
feature scalers and mu are fold-local. Keep K=2 and the same finite steps; no
per-edge fitting targets or learned response labels are introduced. The ordinary
identity propagation uses the same v and exact same parameter initialization.

The complete-scene logit covector remains dR/dz_jg=m_jg*c_jg-p_jg*sum_i m_ig*c_ig.
Lift it with opposite signs into the final two channels. Reverse through each
exchange by du^(k)=P_i^T du^(k+1). For each lifted edge (a,b), its contribution is

    dR/dw_ab = -1/2 sum_(k=0,1)
                (du_a^(k+1)-du_b^(k+1))*(u_a^(k)-u_b^(k)).

Sum both channel-copy edges for one gene pair; multiply by c_gh*a*(1-a),
backpropagate through h^T B e+b, and add the independent v path into h. This
includes the image dependence of the operator; detaching P is wrong. Mask RNA
before residual arithmetic, but propagate all full-scene support logits.

Use the existing group-excluded wrapper and its saved crossfit arrays to learn
one spatial shrinkage against the constant, then refit once on all F. Keep the
separate image-only scene-budget estimator fixed/independently fitted when
composing it; no target means are read from H. Save gene IDs/support, r and c,
edge descriptors/signs, scalers, U,W,B,b, K, mu, selected checkpoint and shrinkage,
source/config identities, fold predictions and operation counts. Deployment is
H features -> gene evidence -> two exchanges -> full-scene normalization ->
frozen convex shrinkage; queries only slice the computed scene. No RNA, teacher,
optimizer, eigendecomposition or molecular simulator is present at deployment.
For G active genes the dense reference implementation costs O(N G^2 K) and
O(G^2+N G K) streamed working state; do not claim the old rank-one runtime.

### Decisive comparison, losing regime and implementation boundary

Strong ordinary control: the current full-gene bounded allocation network with
same image features, native loss, budget and crossfit rule. Strong same-information
control: a shared gene-conditioned MLP receiving h_i, a learned gene embedding
and the same r_g/sign/support values, producing bounded z directly, with disclosed
matched or greater parameter/work allowance. It can use the entire measured
program without forced exchange. Include identity exchange and H-independent
exchange to distinguish molecular information from generic smoothing and
context routing; these are one grouped comparison, not separate H studies.

A credible loss is reference-transfer mismatch: IFN co-response in CD14 cells
can merge unrelated breast-tissue image signals or suppress useful gene-specific
variation. A noisy gate fitted to four groups can amplify this mismatch; the
constant/shrinkage endpoint protects neither every future group nor the all-F
refit. With weak molecular edges the extra computation may simply tie identity.
A genuine gain must beat the strongest direct same-information alternative in
native risk; lower graph energy is not evidence of utility or mechanism.

Next code-ready scope, only after the current source/evidence boundary closes:
a separate molecular_exchange_field module reusing existing fold/budget/risk and
shrinkage interfaces, with the explicit two-step reverse pass above. First resolve
positivity/bounds, signed-channel derivative and identity equivalence in one
small constructed check; then integrate a single concentrated F-only comparison
if the root judges the completed discriminator evidence supports it. Do not
alter the running rank-one implementation or prescribe an H run per edit.

### Bounded new-source distinction (2026-10-25)

Freshly checked [Tracing causal cascades underlying biological state changes](https://www.nature.com/articles/s41592-026-03273-w): published22October2026, explicitly a Research Briefing, not the primary Methods article. Its main link is Zhang et al., [CauTrigger: deciphering biological system state transitions by hierarchical causal decomposition](https://www.nature.com/articles/s41592-026-03274-9), an Article published the same day. The accessible primary abstract describes a hierarchical latent-variable model with do-calculus and separation of causal/spurious factors; the page exposes data/code availability but gates the Methods behind subscription. Reading depth here is article type, abstract, availability and main-link verification only; no derivation, identification assumptions or code were inspected. It does not presently justify replacing section13's associative signed-exchange operation or labeling its gates causal. A future causal extension would need the actual identification assumptions and suitable regulatory-layer observations; existing response signs plus native prediction loss supply neither. This bounded lead changes source classification, not the selected computation or its execution status.

### Section13 implementation refinement (2026-10-25; not executed)

The independent `src/virtualst/molecular_exchange_field.py` now implements the
same two-channel operation in its algebraically equivalent G-dimensional signed
form. Each row constructs its own G-by-G operator; reverse propagation rebuilds
that row's operator and includes the gate-to-hidden path. No N-by-G-by-G tensors
are retained. With frozen features of dimension F and hidden width H, working
memory is O(N(F+H+G)+G^2), excluding input/optimizer state; graph work is
O(N G^2 K), K=2, in addition to network/gradient work. The explicit positive lift
is available only for small inspection checks.

To match the existing ordinary free-gene computation, gene evidence has no extra
gene intercept and W starts at zero (the current adaptive rank-one source uses
tiny random W and therefore differs). U uses the same seeded initialization as
the old free-gene arm. Dynamic/static modes have FH+H+HG+4H+1 stored parameters;
identity stores the same schema but its 4H+1 gate parameters are inactive. Static
mode uses an all-ones context so its learned edge gate is H-independent; dynamic
mode uses the actual hidden vector. B starts at zero and gate logit at logit(.1).
Ridge applies to U,a,W,B, excluding the gate logit; identity excludes B as well.
Reference descriptor scale uses only supported nonzero positive-budget genes
within the fold, and unsupported ratios are sanitized to zero. All-zero or
empty reference graphs are exact identity; zero-budget genes cannot exchange.

The fitted artifact saves ratio/support and reconstructs its deterministic graph
on reload; no teacher/targets are persisted in prediction state. Separate result
persistence retains histories and crossfit predictions/baselines/mask plus row,
group, scene and gene IDs. Three authored constructed checks cover the full
masked joint derivative, positive-lift equivalence/bounds/identity, and a tiny
transfer-fit/persistence/full-scene-slicing/stalled contract. Neither these tests
nor any model execution has been run by the implementation contributor. Ordinary
free-gene and same-information MLP remain required substantive comparators; the
latter is not implemented or silently treated as covered by identity exchange.

Pre-execution review repair: pair-strength normalization now uses log-domain
pair masses and log-summed degrees, preserving the specified graph for extreme
finite mixed-scale ratios; descriptor scaling touches active genes only.
Crossfit training evidence additionally saves frozen native targets, enabling
independent masked raw-risk rescoring without original-input reads. Prediction
artifacts remain target-free. These contracts are added inside the same three
authored tests; no tests or models were executed during this repair.
