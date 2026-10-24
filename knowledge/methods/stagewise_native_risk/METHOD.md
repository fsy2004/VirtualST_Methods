# Stagewise native-risk learning

CURRENT construction, 2026-10-24; D365 fixed-descriptor implementation and 14 constructed contracts verified at e6f787a; real utility remains unknown. See implementation.json. This is a reusable baseline under the D366 molecular-method frontier, not a selected scientific mainline. Final scientific mainline is user-owned. No scientific card/run is released. This file incorporates the reset and constructive review; their original records remain unchanged. Requested Astra/low routing is configuration, not runtime attestation.

## Purpose and lawful target

Preserve a useful positive native predictor while learning one independent morphology expert against its fixed error, then commit an analytically chosen convex mixture. The change is finite learning computation: no differentiated iterative head, patient-meta gradient or simultaneous update of every accepted expert. Functional boosting is the credited foundation; useful improvement, not priority of the components, is the proposed contribution.

For reported group d, native support i and fit-defined gene g, Y_dig is observed captured count and M_dig its assay mask. Multiple slides from one group share its denominator. Let O_d={(i,g):M_dig=true}, N_d=|O_d|>0, D=number of eligible fitting groups, and w_dig=1/(D N_d). Select observed entries BEFORE subtraction/reduction; zero times missing NaN is not masking. Observed zeros remain observations. The target is E[Y_dig|lawful whole-scene H&E/geometry] under the deployment population, fitted through

    R(m)=1/2 sum_d sum_Od w_dig (Y_dig-m_dig)^2.

This is expected captured expression in the established native support convention, not absolute molecules or cell truth. Assay-absent outputs remain NaN/false outside the fitted panel. Informative missingness limits the estimand to the declared observed-entry risk. No held RNA/depth/calibration, RNA label, teacher latent or clinical F-H identity enters deployment.

Only finite second moments are needed for this risk. A possible observation law Y|X,U~Poisson(A_dg B_di b_dig(X,U)) explains why unobserved capture and morphology may mix; it is unverified. E[A b|X] need not factor. No technical/biological decomposition is identified. All eight existing cases are adaptive, from one source/four reported groups; donor independence, pretraining overlap and clinical F-H mapping remain unresolved. Spots are not extra donors.

## First expert and baseline: fixed context, complete derivatives

Choose the lean complete architecture first: immutable pretrained image descriptors z_i and fixed lawful neighborhood/scene descriptors c_i, computed with no trainable dependence. Use x_i=standardize_F([z_i,c_i]) and

    h_theta(X)_ig=softplus([tanh(x_i U+a)] V[:,g]+b_g)+epsilon,
    epsilon>0 fixed; theta=(U,a,V,b).

The small adapter/head is trainable; the image prefix and context are frozen. This learns a nonlinear representation of fixed image features, NOT a raw-pixel/backbone adaptation. Row-block backward is exact because c and x have no trainable dependence; never replace them silently by detached trainable scene means. A future trainable-context version would require complete cross-row covectors/replay and is outside this first implementation.

Use the current native-support descriptor/geometry contract without changing its units. If an atom-to-native interface is later used, require its nonnegative W and identical W for every predictor; it is not part of this initial slice. Standardizers use only training-boundary images. Gene availability/panel construction uses only that boundary's permitted assay metadata/counts as declared below.

The baseline m_0 is one instance of this positive expert trained on R with a declared finite Adam schedule. Evaluate initial and scheduled complete checkpoints; choose smallest actual R, tie to earlier checkpoint. Its finite schedule and architecture are fixed before comparison. This avoids making a weak gene-mean comparator the sole starting point. D353 fixed-wide and frozen direct heads remain external strong controls, refitted lawfully; their old fitted weights cannot leak into a fold. Hyperparameter dimensions, epsilon, seed, checkpoint cadence and finite work limits belong to one implementation configuration, not an implicit tuning search.

## Stage objective, checkpoint selection and accepted state

At stage k, freeze m=m_(k-1), all prior experts and their F predictions. Define e=Y-m on observed entries. Initialize one new expert deterministically from its declared anchor. With fixed beta>0 and eta>=0, train

    Q_k(theta)=-<e,h_theta-m>_w + beta/2||h_theta-m||_w^2
               + eta/2||theta-theta_anchor||^2.

The data term equals beta/2||h_theta-(m+e/beta)||_w^2 minus a constant. Its prediction derivative is beta(h-m)-e. m, e and anchor are stop-gradient; negative pseudo-targets are NOT clipped. beta=1 is raw-target training with anchoring; beta<1 emphasizes residual directions. Keep beta/lambda fixed initially, not searched across the four groups.

Use finite Adam updates, accumulating all observed row-block/group-weighted gradients at one parameter state before each optimizer step. Apply the anchor penalty ONCE per complete step, not once per row/patient. Save optimizer state only for the active expert. At initialization and every declared full checkpoint, accumulate Q and the quantities below. A finite neural optimizer is not an exact weak-learner oracle.

For each checkpoint let v=h-m and compute in a declared accumulation precision

    A=<e,v>_w; B=<v,v>_w;
    alpha=clip(A/(B+lambda),0,1), lambda>=0;
    alpha=0 if B=0, including B=lambda=0.
    candidate(X)=(1-alpha)m(X)+alpha h(X).

For exact arithmetic,

    R(candidate)-R(m)=-alpha A+alpha^2 B/2.

Thus alpha minimizes R(m+alpha v)+lambda alpha^2/2 on [0,1] and never increases fixed F raw risk. A<=0 gives alpha=0. B=0 implies A=0 on scored entries. This is a training-risk statement, not a generalization/convergence theorem. Nonnegative global mixture weights preserve nonnegativity on arbitrary future H. Strict positivity additionally depends on the baseline and experts, not on residual signs.

Q controls expert gradient training; it does NOT select the committed checkpoint. At each already scheduled complete checkpoint evaluate the actual scalar-mixture raw risk and retain the one with greatest admissible raw reduction, tie to earliest checkpoint. Include alpha=0/unchanged m independently of expert capacity. Q ordering and line-risk ordering can differ when beta/eta differ; selecting the lowest Q alone is not the algorithm.

Use one explicit floating rule: accumulate actual baseline and candidate R in float64 and require delta_actual>tau, where tau=64*u64*max(1,|R_old|,|R_candidate|). Save the tolerance constant/precision, predicted delta, actual delta, A and B. This is an acceptance policy, not a universal rounding bound. Reject nonfinite values as errors. An analytically positive step failing this finite predicate leaves m unchanged. The final implementation must also preserve deterministic reduction/order and account for lower-precision expert evaluation; no exact descent claim extends beyond recomputed accepted values.

After finite expert work, commit ONLY its best admissible evaluated checkpoint/alpha and make it immutable. Otherwise terminate the trajectory as STALLED_VALID, preserving m; do not generate unlimited replacement experts. Use Kmax<=3 as the initial architecture ceiling. Exporting a valid baseline or stalled prefix establishes software completion, not scientific gain. Deadline/interruption and nonfinite/source error are distinct statuses; retain the last accepted predictor, label partial results, and do not turn them into a successful completed selection.

## Fold-local selection and all-F refit

For each of D reported fitting groups, run one complete trajectory on F minus that group. Rerun baseline fitting; reconstruct panel, scalers and any supervised initialization solely inside that fold. A public frozen encoder may be shared, subject to unresolved pretraining overlap. Fix each fold's panel and eligible validation entries across every prefix. Prefer an externally prespecified common assay panel if already justified; otherwise report differing fold coverage and use the same fixed within-fold observed entries for all K. Never import an all-F RNA-selected panel. Reject an empty eligible training/validation group explicitly; do not exclude it because its outcome is inconvenient.

Evaluate prefixes K=0..Kmax on the excluded group with raw mean squared error over its eligible observed entries. A valid stall pads all later prefixes with the identical prediction, preserving coverage and comparability. Select minimum equal-group validation risk, tie to smaller K. No H evaluation participates. This is ordinary grouped trajectory selection, not differentiation through group-held heads.

Refit baseline and chosen K stages from scratch on all F, constructing its own panel/scalers and recomputing all coefficients. Follow the same seed/work/checkpoint rules; do not copy fold coefficients. All-F refit can stall earlier and export fewer accepted stages. K=0 means the baseline was selected. A deadline/error invalidates a completed selection claim unless all required prefixes/folds were actually obtained. For F4 this is FOUR fold trajectories plus ONE all-F trajectory: five, not one. Prefix reuse avoids extra per-K refits, not this cost.

## Deployment, compact artifact and failure diagnostics

Deploy shared frozen prefix/context once, evaluate baseline and retained small experts, then apply saved recursive mixtures. Expanded weights are nonnegative and sum to one. No optimizer, RNA input or per-query calibration runs. Shared weights do not imply shared trainable activations; inference evaluates every retained expert.

Persist one artifact with base-weight content reference (no copied foundation), feature/context/native recipe, panel/order/mask contract, F scaler, baseline and retained small expert tensors, scalar coefficients, selected K/accepted count, exact configuration, status and compact fit/selection provenance. Save only active optimizer state when resumption is explicitly required. Earlier experts are immutable references; do not clone their full states for every trial. Roundtrip must reproduce the same deployment operation.

One append-only receipt records boundary IDs and denominator counts, phase/status, work counters, checkpoint Q/A/B/alpha, baseline/candidate/terminal raw risks, predicted/actual delta and tolerance, gradient norm, accepted-state reference and error type/message. Write failure metadata before propagating; preserve last accepted small-state reference. Count baseline, fold/refit, all checkpoint forwards, optimizer/backward work, preprocessing, export and inference. No full weight/pinset/tensor arrays in each event. The old D362 nested receipt is missing; this contract does not reconstruct its unknown cause.

## Mechanism, comparisons and losing regimes

The hoped-for benefit is useful finite learning progress without destroying accepted features: one active expert, fixed residual target and exact scalar native-risk commit replace coupled neural/inner-head transactions. Prior predictions are cached. It can still lose from fixed image representation, four-group overfit, identical experts, count noise or the positive-mixture envelope. beta=1 with identical initialization may simply relearn the same predictor. Nonincrease of F risk does not remove independent capture noise or show held improvement. If all experts miss a morphology feature, mixing cannot invent it. A raw-pixel adaptation claim would require a different complete architecture.

Use identical lawful information, target/support/panel rules and full budget accounting. Strong controls are fixed-wide from D353, frozen-feature direct/ridge/NNLS, beta=1 stagewise ensemble, and a matched JOINT-expert control: same prefix, expert architecture/count, native mixture class and initial expert states, trained jointly on raw risk with simplex mixture weights. Declare its mixture initialization and optimizer; do not silently give it fewer checkpoints/folds or omit stagewise selection cost. A single larger direct net is useful but cannot isolate freezing from ensembling. Equal total budget means baseline+four folds+refit+checkpoint overhead, with any allocation difference reported. No cost advantage is currently established.

Actual differences: fused-native already had shared/residual means, reference gates and PLN loadings; PSD had convex positive quadratic heads/profile adapter steps; patient-meta had between/within features and excluded-group hierarchical solves. D353 used local/context/product features, positive gene programs and simultaneous Poisson/Adam updates. Projection differentiated finite NNLS heads and required outer backtracking decrease. Here fixed-error expert training and analytic mixture commits change the finite learning operation. No credit is claimed for a residual branch, positivity, adapter or group selection alone.

Preserve the evidence: D230's positive relative screen had comparator drift; D238/D243/D252 had negative finite primary results; D305 was unscored throughput failure; D353 dynamic primary was -20.0871% while fixed-wide +17.2120% missed its strict >20% primary. Its 95.9593% mean-residual component is algebraic, not a capture diagnosis. D362 acceptance failed with unknown numerical cause. Current full-dimensional feasibility and real utility remain unknown. Old endpoints stay unchanged; a future cost/data-efficiency criterion is prospective and human-owned.

## First implementation boundary and next question

Build only fixed-context positive expert/baseline, masked raw/Q reducers, scalar checkpoint selection, finite stage/group trajectory driver, compact artifact and failure receipt. Reuse existing lawful image/native IDs and source interface; exclude reference retrieval/PLN, response inverse, PSD/NNLS profiling, patient-meta gradients, trainable global context and molecular teachers from this first active path. Preserve their source/results as frozen evidence; root owns archival/index/PLAN edits.

One construction batch should settle line arithmetic including zero/negative A, masks, immutable old predictions, checkpoint choice, valid stall/error semantics, fold-local provenance/prefix padding, matched initialization and deployment roundtrip. Invented checks must allow legitimate zero progress; do not require generic learning success. Then one concentrated future comparison asks: does preserving accepted predictors while learning residual-directed experts improve held native expression or total cost versus matched direct/joint learning? No version-to-real-run loop or new card follows automatically.

Conditional count teaching remains an optional later initialization: its one-sided multinomial operation already exists in B06/N1. It is excluded now; its scalar-capture assumptions and raw-target bridge must mature before inclusion. It neither replaces the native task nor supplies an automatic noise correction.

## Foundations and source trace

Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, 24Feb1999 author manuscript, pp1-5/sections1-4.1/Eqs1-11/Algorithms1-2, supplies functional gradient fitting and scalar loss minimization. This is inherited original reading from the reset; the independent reviewer could not reopen its mirror. No full-paper/code/novelty audit is claimed. https://www.cse.iitb.ac.in/~soumen/readings/papers/Friedman1999GreedyFuncApprox.pdf

Detailed inspected-source/evidence provenance remains in project_reset_20261024/{innovation_reset_v001,innovation_constructive_review_v001,failure_reassessment_v001}.{md,json}; method.json references these once. This compact current method supersedes draft algorithm choices, particularly lowest-Q checkpoint selection and trainable global context. Original files remain historical, unchanged. Scientific efficacy is UNKNOWN; final mainline remains user-owned.
