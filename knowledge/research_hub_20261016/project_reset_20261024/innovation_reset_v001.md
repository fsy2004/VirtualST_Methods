# Scientific reset: finite native-risk learning with a conditional molecular teaching alternative

2026-10-24. Status: CONSTRUCTION_COMPLETE_FOR_SOURCE_REVIEW; ALLSTOP. This is a mathematical/source packet, not an implemented method, scientific card, selected mainline, or measured gain. Canonical owner V032; requested constructor routing Astra/low is configuration, not runtime attestation. No model, numeric test, payload/weight read, installation, server, or new chat was used. The latest affected wrapper failure in failure_reassessment_v001 supersedes the older PLAN13.70 pending wording.

## Recommendation and evidence

Construct a **positive function-space learner with finite, exact raw-risk mixture updates** first. Its scientific operation is learning new morphology-dependent native predictors against the current prediction error while freezing the previous useful predictor, then committing a coefficient whose raw-risk effect is explicitly known. This removes differentiated finite inner heads, repeated fold head solves per image step, and the requirement that an entire coupled neural parameter update improve at once. It can retain the strong fixed-wide representation and learn additional image features. It is a substantial learning-algorithm change eligible for useful improvement, not a claim to invent boosting.

Keep **conditional spatial-count teaching followed by a native-risk bridge** as the coherent alternative when scalar count heterogeneity plausibly dominates representation learning. It removes a particular nuisance from a training score, then restores the exact native target through raw-risk fitting. Conditional allocation already exists in this project's September work: the change sought here is its use to initialize an H-only representation inside the finite native-risk learner, with an explicit bias bridge and losing regimes. A conditional likelihood or mean/local split alone is not a new contribution.

Evidence favors changing finite learning rather than asserting an information impossibility: D230 scheduling changed a finite screen, D243 conditional head accuracy did not produce whole-model gain, D305 exhausted the whole-comparison budget without a score, D353 fixed-wide survived while jointly learned dynamic/context arms lost, and D362 stopped in outer acceptance. These do not prove our proposed mechanism will help. D353's 95.9593% squared gene-mean component identifies where excess error sits algebraically; it identifies neither capture nor biology. Equal-H hidden scale proves only its constructed information limit. Four reported groups and one adaptive source cannot support a general transfer claim.

## 1. Common estimand and observation boundary

Let d index reported fitting groups, i declared native supports and g the fit-defined genes. M_dig distinguishes missing assay from observed zero. Let X_d contain the complete lawful H&E/geometry protocol, and Y_dig be observed captured counts in the established support convention. The target is m*_dig(X_d)=E[Y_dig | X_d, deployment population], with masks handled according to the assay contract. It is not absolute molecules, deconvolved cells, a realized hidden RNA state, or normalized expression. The common empirical target is

    R(m)=1/2 sum_d sum_(i,g observed) w_dig (Y_dig-m_dig)^2,
    w_dig=1/(D N_d), N_d=sum_ig M_dig.

The weights preserve equal reported-group contribution and native raw count units. If deployment missingness differs or is informative, this estimates the corresponding observed-entry risk, not unobserved genes automatically. Gene/support masks and denominator convention must be fixed within a future comparison.

A useful possible law is Y_dig | X,U ~ Poisson(A_dg B_di b_dig(X,U)), with a shared group/gene factor A and spot factor B; this is a hypothesis, not an empirical assertion. More generally only finite second moments are needed for Candidate A. Under squared loss, R decomposes into conditional variance plus squared error of the conditional mean. An H-independent capture multiplier contributes irreducible variance; its population mean can still be learned. If capture is associated with tissue, E[A b|X] need not equal E[A|X]E[b|X]. Neither model may silently replace that product expectation or insert held RNA totals.

Fitting inputs are paired F images, geometry, counts/masks, reported groups and declared frozen encoder identity. Deployment inputs are H images/geometry and saved fitted state only. Query RNA, depth, nuisance estimates, teacher predictions requiring RNA, or F-H clinical identities are excluded. All normalization, panels and optional selection stay within F boundaries. Native units retain their actual image-bag convention; no area/cell claim is added.

## 2. Candidate A: positive stagewise native-risk learning

### Parameterization and changed computation

Initialize m_0 with a same-information direct/fixed-wide predictor trained in the current F boundary, or with the nonnegative F gene mean if that baseline is not yet available. Do not import a fit that saw a held group. Let h_k(X)>=0 be a new bounded-capacity morphology predictor. Define

    m_k(X)=(1-alpha_k) m_(k-1)(X)+alpha_k h_k(X), 0<=alpha_k<=1.

All previous predictors are immutable during stage k. This guarantees nonnegative predictions for arbitrary future X, permits decreases where h_k<m_(k-1), and has no dead ReLU projection of an unconstrained signed final mean. It is a global convex mixture, not target-dependent inference gating. Expanded mixture weights are nonnegative and sum to one; they are saved. The restriction is a real inductive bias: the ensemble cannot exceed its trained experts' pointwise envelope. Experts can have arbitrary positive amplitudes, so the model is not restricted to the initial mean.

For a native-support implementation, cache a shared frozen image prefix and give each expert one small trainable tail/adapter. For example z_i^k=tail_(theta_k)(prefix(H_i)); fixed lawful neighborhood K gives c_i^k=sum_j K_ij z_j^k; v_i^k=[z_i^k,c_i^k,z_i^k*c_i^k,mean_j z_j^k]. Let h_ig=softplus(b_g+[tanh(v_i^k W_k)]_i L_kg)+epsilon. A full-width direct output is also a mandatory capacity control; the low-rank factor is a resource choice, not an innovation claim. If the existing atom-to-native W interface is used, build positive atomic outputs and apply exactly that W; do not switch between pooled native and atom conventions mid-comparison. The first code slice chooses one existing native convention and tests it.

A trainable tail is essential if the claim is representation learning. A frozen-prefix-only MLP version is the simplest strong comparator. New independent tails must not duplicate entire foundation weights: one shared read-only base plus small per-stage deltas is sufficient.

### Complete stage objective and finite updates

Set e=Y-m_(k-1) on F. For fixed beta>0, fit the new expert approximately using

    Q_k(theta)=< -e, h_theta-m_(k-1) >_w
               + beta/2 ||h_theta-m_(k-1)||_w^2
               + eta/2 ||theta-theta_anchor||^2.

Here all prior predictions are stop-gradient. Equivalently its data term regresses h_theta onto m_(k-1)+e/beta; negative pseudo-targets are allowed as training targets, while h remains positive. beta=1 is direct raw-target fitting plus the anchor penalty; beta<1 emphasizes underfit residual directions. This exposes exactly when the method degenerates into an ensemble of direct learners and supplies that comparator. beta is fixed in the construction/selected only using F, never tuned on H. No claim is made that a nonlinear weak learner reaches its optimum.

Use ordinary finite Adam updates of theta for Q_k, streamed by native row blocks and group-weighted gradient accumulation. Keep the lowest *evaluated full-F Q_k* expert encountered, including initialization. Gradient clipping, if used, is specified as an optimizer rule and does not change the declared objective. Prefix activations are immutable, and each optimizer step changes only the active expert. Every stage's data, anchor and target are fixed throughout that stage. No derivative flows through an iterative head, patient split, acceptance decision or previous expert.

After expert fitting, evaluate v=h_k-m_(k-1) once and accumulate

    A=<e,v>_w, B=<v,v>_w.
    alpha=clip(A/(B+lambda),0,1), lambda>=0.

For B=0 set alpha=0. This exactly minimizes R(m_(k-1)+alpha v)+lambda alpha^2/2 on [0,1]. The unpenalized risk difference is -alpha A+alpha^2 B/2, so this coefficient never increases exact-arithmetic F raw risk; lambda is step shrinkage, not evidence of generalization. There is no nested solve or outer backtracking. In floating computation recompute the actual terminal raw risk once; accept only if it decreases beyond a scale-aware rounding threshold. Otherwise retain the previous predictor and return STALLED_VALID, with the candidate receipt. A stalled stage is not an exception and is not called a converged neural optimum. Nonfinite source/gradient outputs remain genuine errors.

This is the entire training target/schedule: sequential Q_k weak-learner fits followed by finite one-dimensional R updates. It does not optimize an unmentioned joint likelihood. A maximum number of stages and finite optimizer work per stage are chosen before a future comparison. For the first implementation use at most three small experts as an architecture ceiling, not a scientifically selected hyperparameter or released run. A global joint refit of all experts is excluded from the initial method because it reinstates the coupling under investigation.

### Group selection, deployment and saved state

Select the stage prefix K (including K=0) and, if necessary, one prespecified shrinkage choice using leave-one-reported-group-out complete training trajectories entirely within F. Each fold constructs its own baseline/normalization/experts; a fold prediction must never come from the all-F ensemble. Choose minimum mean raw validation risk with a fixed tie-to-smaller-K rule, then refit that fixed schedule on all F. This is ordinary grouped model selection, not differentiable patient-meta learning. With only four groups it is noisy and consumes extra fits; a prespecified K avoids this selection but trades away its protection. Do not pretend spot splitting adds donor information or use H for stage selection.

Deployment evaluates shared prefix once, the K stored small experts and the stored mixture. No RNA posterior or optimizer runs at query time. Persist base identity, native-support/feature recipe, F panel/scalers, small expert parameters, scalar coefficients, selected K, fit/selection provenance and a compact receipt. A K=0 export is a valid baseline result, not method success. Preserve the accepted previous state after any failure; failed candidates are not silently substituted for final state.

### Why it could help and when it cannot

The potential gain is more useful image-learning progress per unit compute and less destruction of a good predictor: most F work is a single active neural path; repeated fold/head inversions and head-branch differentiation disappear. The exact raw line step separates weak-learner quality from coefficient/positivity failures. Old experts preserve earlier features while the new expert learns unexplained directions. This differs from putting a residual branch inside one simultaneously optimized network. It still can overfit four groups, retain a weak frozen prefix, or simply average equally biased models.

Counterexample/repair 1: if h is trained with beta=1 and the same initialization/regularization as m_0, it may reproduce m_0. The correction is a residual-directed Q_k with beta<1 and a trainable new tail, not a longer repeated direct fit. A beta=1 same-budget ensemble remains an essential comparator.

Counterexample/repair 2: F raw descent can come entirely from independent capture noise. F group selection and few stages reduce capacity; they do not prove removal of that noise. Candidate B changes the teaching score when the nuisance law is credible. No all-F descent theorem is transferred to held risk.

Counterexample/repair 3: convex mixtures cannot form a needed signed basis combination from positive experts. Permit an expert to learn the complete missing positive pattern, or compare a direct signed-output/clipped predictor; do not quietly permit negative alpha and lose the positivity contract. If the envelope restriction dominates, this candidate loses.

Counterexample/repair 4: copied trainable foundation tails can erase the cost benefit. Share the prefix and store deltas, count all active expert forward work, and cap K. Do not claim memory feasibility from dimensions or fake8 evidence.

The strongest cheap comparisons are the same frozen-prefix raw ridge/NNLS or direct head, D353 fixed-wide refitted in the same boundary, one trainable direct expert with identical total parameter/work budget, and beta=1 convex ensembling. A gain against a weakened frozen control would repeat D230's comparability error. Distinguishing evidence is accepted raw-risk progress, held risk, and end-to-end cost at matched information and work—not a head residual.

## 3. Candidate B: conditional spatial teaching with a native-risk bridge

This is an alternative initialization/training mechanism for a morphology expert, not a replacement main endpoint and not a required stack on A.

Assume, for the teaching law only, Y_dig | A_dg,X ~ independent Poisson(A_dg exp(f_theta(X)_ig)) across i on an observed support set. Conditional on T_dg=sum_i Y_dig, the spatial allocation is multinomial with

    pi_dig=exp(f_dig)/sum_(j observed) exp(f_djg),
    L_cond=-sum_d,g omega_dg sum_i Y_dig log pi_dig.

A_dg cancels even if random, provided it is shared across those supports and the conditional Poisson factorization holds. Arbitrary spot capture B_di does not cancel. The score identifies relative spatial intensity, not total count; f is defined up to a gene/scene constant. Zero totals contribute zero information. Missing supports change the conditioned subset; preserve its mask and never use held assay masks as a deployment RNA input.

Choose omega_dg=1/(D G_d max(T_dg,1)) for a deliberately group/gene-balanced teaching score. This is conditional loss rescaling by the conditioned total, not a likelihood for independent equally weighted genes. Its population target is the conditional allocation under the assumed law; it is not automatically the ratio of raw conditional means. It learns morphology localization from normalized within-scene supervision, reducing dominance of high-amplitude scenes in representation gradients. That is the proposed statistical mechanism. It does not identify pure biology or technical capture separately.

Use f_ig=[tanh(tail_theta(prefix(H_i)),fixed-neighborhood-context)] L_g with a small factor, trained by finite Adam on L_cond+eta||theta-theta_anchor||²/2, group-weighted accumulation. Save the best evaluated teaching objective within the declared finite training work. Then discard the per-scene normalization as a deployed output mechanism and initialize a positive native-count expert h_theta from the learned tail. Fit its complete raw-risk Q_k in Candidate A, or ordinary R if B is tested alone. The teaching head may initialize the raw head but is not a latent teacher at deployment. The final predictor is selected/refit using raw-risk F group selection, including the no-teaching expert. Thus any conditional bias must survive an explicit raw native target bridge to count as useful.

An optional total-times-allocation decoder h_ig=t_g(X)pi_ig(X) is mathematically possible with t learned from H. It is **not recommended as the first implementation**: E[T pi|X] need not factor and the normalization changes when query support extent changes. An unrestricted positive raw decoder avoids claiming that product identity and preserves the native support contract. This repairs a common but invalid shortcut from conditional fitting to absolute prediction.

The old B06/N1 record already contains this one-sided conditional allocation baseline and a more elaborate two-margin interaction model; h_only_next_construction_v003 contains a second-moment arrangement task. No novelty is claimed for conditioning or scale cancellation. Here the core remains raw native expectation, the trainable H representation is the transferred object, and native-risk stage fitting can reject the teaching initialization. This is a concrete learning bridge rather than relabeling an auxiliary estimand as successful expression prediction.

The old fused-native PLN uses normalized-lognormal loadings, reference gates, shared/residual mean logits and a joint bound. B neither estimates a latent random-effect posterior nor adds a noise decoder: it eliminates a restricted nuisance from a teaching score and pays only for a shared H encoder. It also differs from the previously derived Noise2Self complementary-count teacher: no RNA-input teacher is learned and no ideal conditional-expectation variance theorem is claimed for a finite network.

Counterexamples: if all predictive biology is a scene-wide gene amplitude, conditioning throws away exactly the useful signal; raw training alone should win. If spot-specific capture tracks morphology, conditional allocation can learn capture or erase needed effects. Independent NB variation does not inherit the exact independent-Poisson conditional law in general (the old B06 counterexample remains relevant). If tissue composition changes the nuisance and relative pattern jointly, balanced conditional teaching can bias the raw head. Repairs are limited and explicit: use teaching only as initialization, raw-fine-tune all expert parameters, retain the direct skip/baseline, and select on F raw risk. Adding an arbitrary dispersion head is not a proof of repair.

The strongest same-information competitor is the identical architecture with ordinary group-balanced raw/Poisson training and the same amount of image backward work; another is simple per-scene normalized-target pretraining followed by the same raw bridge. B earns a useful contribution only if its score yields better native expression, paired-data efficiency or transfer than those. It may also lose to A alone; the two are alternatives, not a compulsory multi-module method.

## 4. Actual prior-operation comparison

| Lineage | Actual operation inspected | Proposed changed operation |
|---|---|---|
| D234–D238 fused native | Shared low-rank plus residual logits, softplus means, learned reference retrieval/gating, normalized-lognormal loadings; patient-weighted raw mean plus joint machinery. Selected training/model source and prior construction read. | A freezes complete previous positive predictions and trains one new function against a fixed residual-directed target; its scalar native-risk commit is exact. No reference bank, latent loading law or joint bound. |
| D241–D243 PSD | Positive quadratic feature moments, convex PSD gene heads, profile adapter updates and finite line trials. Source control/boundary and complete construction core read. | A has no per-gene PSD head or differentiated/profile solve; positivity is architectural and accepted-state movement is a scalar mixture. |
| D248–D252 transfer | Between/within features, hierarchical signed solve, ReLU prediction, learned scalar/output covariance, patient-excluded outer objective. Selected actual training source read. | A uses grouped selection of complete trajectories, not outer derivatives through hierarchical heads; B changes image supervision instead of adding context/meta weights. |
| D301–D305 response | Whole-support native response comparison; saved reassessment read, not all response source reread. | A removes the inverse/operator solve from its active path. D305 is unscored throughput evidence and does not reject the old scientific family. |
| D353 | Literal local/context/product feature composition, softplus amplitudes, fixed/dynamic softmax gene programs; joint Adam Poisson loss with replay and eight committed states. Forward and training source read. | A optimizes residual-directed raw risk one expert at a time and preserves prior experts; fixed-wide is a strong base/comparator. B conditions a molecular teaching score then returns to raw-risk fitting. |
| D354–D362 projection | Patient-excluded finite NNLS head unrolling, cached descriptors, fold covector accumulation, tail replay, strict full-outer-objective descent and exception on exhausted trials. Entire current fit/training read. | A never differentiates finite head iterations, performs no fold solves per neural step, and returns valid stagnation explicitly; folds are used only for ordinary complete-trajectory selection. |
| Earlier conditional/mean/residual and PLN proposals | B06/N1 allocation and double conditioning; v003 arrangement field; prior Noise2Self teacher argument; fused PLN. Selected sections read. | Reuse foundations explicitly. No mean/local split, noise module or conditional target is counted as new by itself. The candidate change must be the complete finite learner/representation bridge with a useful measured increment. |

## 5. Maturation and one concentrated discriminator

The next Astra implementation should first make A's exact finite operation executable in a small isolated module: positive expert, raw-risk sufficient sums/coefficient, stage driver and minimal persistence. Before any real card, settle the mathematical questions together: weighted masked line update including zero/negative A; floating acceptance and valid stagnation; stop-gradient separation of old experts; exact deployment mixture; group-selection leakage; and shared-prefix/delta state accounting. These are concrete implementation contracts, not a general theorem campaign. B's conditional cancellation, zero totals and its biased-total counterexample should be resolved in the same construction batch if B proceeds. No version implies a new real run.

After the mechanism is stable, one prospective grouped comparison can distinguish explanations using A, its same-budget direct/ensemble control, fixed-wide, and B only if its bridge has matured. Keep H raw native primary, all per-case absolute errors, both correctly labeled percentage aggregates, and total preprocessing/fitting/selection/export/inference work. Capture terminal F raw objective, accepted K, A/B/alpha values and per-group stage effects. A reduces F risk but worsens held groups -> statistical/generalization restriction; no useful direction despite functional updates -> representation/oracle restriction; optimizer decreases Q but A<=0 -> weak-oracle target/regularization mismatch; source/nonfinite failure -> implementation. These are discriminators, not retrospective causal verdicts.

The >20% threshold belonged to an existing accuracy primary and remains failed there. It is not a theorem of meaningful innovation. A future cost or paired-data efficiency claim needs its own prospective utility criterion and scientific decision, without retroactively changing D353. Independent donors, pretraining overlap, assay/platform and clinical F-H identity require resolution for external validity. More supports cannot repair that independent-unit gap. Current adaptive cases can be exploratory development evidence only.

## 6. Lean active path and failure receipts

Reuse existing lawful image source/bank, shared frozen prefix, native support/mask contracts, one raw-risk reducer, and the existing simple H-only deployment boundary. Keep D353 fixed-wide and direct baselines as competitors, not forked copies. For A omit PLN/reference retrieval, native response inverse, PSD/NNLS projection and differentiated patient-meta heads from the active dependency graph. Preserve their authoritative source/results as frozen history. Do not delete them or copy their entire pin sets into each new record.

Proposed architecture budget: shared frozen prefix, one baseline, at most three small expert deltas, one active optimizer, streamed native-row loss accumulation, one compact model artifact and one append-only event receipt. This is a design ceiling, not measured memory/runtime feasibility. Save a content reference to existing base weights, not duplicate weights per expert/run. One manifest points to exact reused source identities; only changed/new dependencies are added. Root owns index/PLAN consolidation and recoverable archive decisions.

For every stage/trial save status, objective definition and finite work, baseline/candidate/terminal raw risk, Q values, gradient norm, A/B/alpha, observed denominators, phase and exception type, and last accepted small-state reference. Write candidate failure metadata before propagating an exception. Atomic accepted-state storage needs only active deltas/optimizer for the current expert plus references to immutable earlier experts. No full foundation clone, no full pinset repeated per event, no giant raw tensor in JSON. For the old D362 failure, preserve its missing nested receipt as missing; do not infer the reason from this new algorithm or retrofit an imaginary trial history.

## 7. Reading provenance and limits

Local reading reused failure_reassessment_v001 (all table/causal/workflow text and its 19-authority index), live policy/PLAN/STATE headers, principles/innovation instructions, selected original implementation files identified above, the prior mechanism-competition index/selected text, h_only_next_construction_v003 sections1-2, fusion_next_construction_v002 sections1-2, B06/N1 conditional equations/counterexample, and own_formulations_v001's complementary-count conditional-projection passage. Local earlier paper records are inherited primary-reading evidence, not a fresh full read of every cited paper. The companion JSON pins the local files read and verifies the reassessment's listed authorities without rereading raw payloads.

Fresh primary reading: Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, author manuscript dated 24 February1999, PDFpp1-5, sections1-4.1/Eqs1-11 and Algorithms1-2. Its functional gradient, constrained weak learner and line minimization supply the foundation; our positive convex experts, masked group weights and finite native commit are task construction. The publisher iframe and Stanford URL did not yield readable article text; the original manuscript was read at the IIT Bombay academic mirror. No full experiments/proofs or official code audit is claimed. https://www.cse.iitb.ac.in/~soumen/readings/papers/Friedman1999GreedyFuncApprox.pdf

Fresh primary reading: Lee, Green and Ryan, *On the Poisson Trick and its Extensions for Fitting Multinomial Regression Models*, arXiv1707.08538v1, section2.1/Eqs1-10. This supports the Poisson/multinomial conditioning identity and profiled nuisance calculation. Its correlated-response extension/ECM and empirical claims are not imported. The rendered page shows inconsistent header dating (v1 July2017, body August2026), so the arXiv version ID and actual section read identify the source. https://arxiv.org/html/1707.08538

No formal novelty search or confirmed scientific gain is claimed. The actionable frontier is implement A's complete changed finite learning operation, retain B as a targeted representation alternative, and let source review/mathematical counterexamples mature the comparison before concentrated real validation. Final scientific mainline remains the user's.
