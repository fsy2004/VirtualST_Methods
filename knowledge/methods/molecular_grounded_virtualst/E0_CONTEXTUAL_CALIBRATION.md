# E0 contextual captured-stock calibration

2026-10-29. Design only, separate future consumer. Existing frozen scientific source and the four-family prospective comparison are unchanged. No real qualification outputs were read; no arrays, weights, scientific process or new encoder/extraction were used. The >=20% goal is unmet.

## Target and changed operation

Estimate native captured-count conditional means E[Y_ig|full lawful H evidence, native geometry, assay]. A native row is an assay observation index whose image crops can overlap. It is not an integration atom, cell, physical area or molecular stock measurement. Here effective captured stock names the prediction target; production, lifetime, capture efficiency and tissue kinetics are not separately identified.

The proposal couples learned sender/receiver context to a shared nonlinear gene response BEFORE native shape normalization, then jointly learns image structure through a finite nonnegative conditional calibration. The spatial operation is a finite statistical context operator on native indices, not a diffusion/capture law. This changes the full estimator and its training computation. Familiar message passing, configuration averaging, low-rank modulation and variable projection are foundations, not novelty claims.

## Lawful full-domain information

Use admitted native descriptors or original image-only ordered local/context prefixes with exact layout/ancestry, canonical native IDs and lawful native coordinates. Existing prefixes require actual admission; this document supplies none. Fitting-only scaler and the same properly initialized trainable tail as eligible controls yield ordered local features x_i. A bounded-degree coordinate neighbor graph uses a saved deterministic tie rule; learned H attention weights are row stochastic. Whole-domain mean and diagonal second moments s summarize the COMPLETE canonical native list with declared index weights. These are statistical summaries of overlapping views, never area integrals. Local/context ordered processing precedes pooling. The common evidence budget and trainable ancestry match M/F/Q/K7.

Changing a requested row subset cannot change the graph, scaler, s, canonical N, or normalizers. A genuinely different complete sampling layout is a different scene input and may change predictions. No sampling-density invariance or physical reaggregation is asserted.

## Full finite contextual operation

For l=1..L, bounded distinct component embeddings and (x_i,s) predict z_il and anchored state logits. Set Z_il=exp(z_il), p_ils=softmax_s(v_il). Z is dimensionless statistical capacity, with a saved bounded parameterization. Positive column-normalized sender E_sk and receiver R_sk give t_ilk=Z_il sum_s p_ils E_sk and r_ilk=sum_s p_ils R_sk.

Let P_k(H,coordinates) be sparse row-stochastic neighbor attention, including a defined self edge for isolated nodes. Let b_lk=sum_i alpha_ik t_ilk with alpha=softmax_i of bounded H scores over the full domain. Set u^0=t and for exactly T steps

    u^(j+1)_ilk = (1-a_k) t_ilk
                   + a_k [(1-d_k) (P_k u^j_lk)_i + d_k b_lk],
    e_ilk = gamma_k r_ilk u^T_ilk.

a in [0,a_max<1], d in [0,1], gamma positive bounded. This is the defined finite map; it requires no equilibrium solver, PCG tolerance or implicit adjoint. Full-domain b is computed once per state and participates at every step. Differentiation traverses all T steps, P, alpha, sender, receiver and encoder. T is fixed model depth, not a silently converged field. Its positive map is stable in the sup norm for fixed attention; learned attention derivatives still require actual optimization control. It may oversmooth at large a/T; direct restart t retains local signal.

For a fixed bounded configuration set q including empty/singletons, logw_ilq=sum_k q_k log(e_ilk)+sum_k<h q_k q_h j_ilh, omega=softmax_q(logw). j is bounded and H/state-conditioned; a no-pair variant allocates no dormant pair parameters. Let h_i=tanh(W x_i+U s+b), rank R, and

    B_isqg=exp(beta_sqg + sum_r h_ir D_sqr V_gr),
    f_ilg=Z_il sum_sq p_ils omega_ilq B_isqg,
    q_ilg=f_ilg/sum_j f_jlg.

Bound logits and D; normalize nonzero V columns to unit norm with diverse initialization. Gene blocks compute B only for their genes. A common full-domain constant per component/gene may be subtracted for stable q and cancels analytically; local state/configuration normalization changes the estimator and is forbidden as a gauge claim. State/configuration sharing and V couple all genes, while each gene retains its base beta. No gene labels beyond the fitting panel are predicted without calibration.

pi_l=softmax_l a(s); v_m=N*softmax_m b(s). Shared-total representative has T_g=sum_m v_m c_mg and mu_ig=T_g sum_l pi_l q_ilg. N counts canonical native rows; c is count-per-native-reference prototype, never tissue density. Statistical component labels are not identifiable molecular states. Sum_i mu_ig=T_g by construction, not biological conservation.

## Internal repairs and the retained restriction

A free multiplicative scene amplitude outside v would evade the coefficient penalty, so the representative fixes sum_m v_m=N. Conversely the resulting mean-count density lies in the convex hull of c rows; this is a real limitation, especially across assay/source scale shifts. It is not cured by increasing contextual response rank. A separately declared direct positive total T_g=N*softplus(d_g(s)) with the SAME q is a complete alternative: fit all parameters jointly by the finite raw-risk optimizer below, remove c/CD and its penalty, and retain every context/response gradient. This sacrifices conditional quadratic calibration and cannot be called its exact special case. The candidate does not stack both totals.

A scene-common gene shift inside B cancels in q; morphology information affecting only scene abundance therefore must enter the total learner. A constant shift that varies across native rows remains an active response signal. The design has independent full-context routes to total and shape to address this distinction. It still cannot recover H-private expression.

Symmetric components/configurations can produce dead gradients: initialize small nonzero distinct logits, D nonzero, V diverse, positive sender/receiver and native-scale total. For fitting gene g use c_init,g=max(0,sum W Y/sum W) repeated across prototypes. At uniform q=1/N this reproduces the fitting-native mean. Then perturb shape near that scale. Genes with no observed fitting entries fail panel admission; observed zero genes have zero reference with explicitly recorded positive numerical initialization if needed. No missing count is treated as zero.

## Objective, finite calibration and gradient

W=1/(B*n_b) on observed entries in fitting group b, zero otherwise. Minimize

    F_J(theta)=.5 sum W (mu(theta,c_J)-Y)^2
               +lambda_c ||c_J||^2/(2M)+penalty(theta).

The design A_di,m,g=v_dm qbar_dig has H_g=A_g'WA_g+lambda_c I/M and b_g=A_g'WY, lambda_c>0. Accumulate exact scene Gram/rhs from sum_i W qbar^2 and sum_i W qbar Y, without native-by-M materialization. Starting from SAME fixed fit-only c_init on every objective evaluation, execute J cyclic sweeps c_j=max(0,c_j+(b_j-(Hc)_j)/H_jj). Differentiate executed updates, with zero derivative at exact projection tie. No history-dependent warm start or envelope approximation is permitted.

The full derivative includes (Hc_J-b)'dc_J/dtheta. For upstream covector g_q, dF/df_ilg=(g_q,ilg-sum_j g_q,jlg q_jlg)/sum_j f_jlg. That traverses response, state, restart attention and encoder. For g_f, derivative to a response logit is sum_l g_f,ilg Z_il p_ils omega_ilq B_isqg; contract with D,V for h and the corresponding factors for D,V. Softmax occupancy gives g_logw,q=omega_q(g_omega,q-sum omega*g_omega). All component mixing/total v paths also remain. Reverse the T context recurrences literally; no residual-based implicit field derivative enters this E0 candidate.

Use deterministic full fitting-group forward/gradient, a finite schedule and bounded backtracking with accepted-state rollback. Each trial recomputes the same finite objective, initial c and J; fixed masks/views ensure comparable values. Terminal accepted theta MUST have its matching c_J, raw risk, penalty and work receipt. Report gradient norms, accepted/stalled updates and CD stationarity residual, not global optimality. At projection ties this is the specified piecewise derivative; no classical smooth convergence theorem is asserted. Direct-total alternative uses the same procedure without the CD block.

## Compute and saved-state contract

Shared context costs O(L*T*K*(edges+N)) plus attention and encoder work, storage O(L*T*N*K) for naive reverse or checkpoint replay with counted recomputation. Response costs conservatively O(N*S*Q*G*R+L*N*S*Q*G), blocked in G; storage O(N*S*Q*Gblock+L*N*K+N*R+S*Q*R+G*R), plus encoder/optimizer and recurrence graph. Calibration is O(Nobs+D*G*M^2+G*J*M^2). No dense N-by-N attention or covariance is required. Full-scene denominator and global attention reductions cannot be replaced by minibatch normalizers.

A bounded exact-memory schedule encodes each scene at current theta, performs full native context, accumulates gene-block statistics, and replays complete scene/encoder/context for each needed gene-block backward while theta stays fixed. This is expensive but complete; checkpoint improvements must preserve its gradient. Count CPU/GPU transfers, encoder/tail visits, neighbor-edge visits, full-domain reductions, gene replay, CD updates, objective retries, peak state bytes and elapsed time. No measured adequacy or speed claim is made.

Persist variant/schema, encoder/scaler and clean ancestry, graph/tie/full-domain summary recipe, T and all bounds, component/state/configuration/response parameters, panel/assay/count-unit conventions, coefficients c_J for calibrated variant, fitting identities and initialization, finite schedules, source identity and numerical dtype. Training checkpoint separately stores optimizer/RNG/accepted objective/work. Prediction encodes a new FULL native scene with fitted state, computes f,q,pi,v and mu without any RNA or local solve. Subsets select canonical rows afterward; same-event unions sum native means. Persisting c avoids fitting at query. Replacing the total variant requires a distinct schema and loader, not reinterpretation of c.

## Strong comparisons and useful claim

Keep the current M/F/Q/K7/constant comparison entirely unchanged. Any later admitted test of this new family needs those independent equally informed controls, and a generic positive contextual shape with IDENTICAL total v/c, J, penalties, full-context evidence and optimizer opportunity. Generic shape replaces the sender/receiver/configuration contraction with a matched-capacity contextual positive map; it does not lose ordered features or full domain. Static-response and direct-total alternatives discriminate context sharing and convex total-hull restrictions only if prospectively included; no new arm is authorized by this document.

The useful hypothesis is that shared conditional response couples noisy gene supervision while full finite calibration spends optimization capacity on H structure instead of poorly scaled output fitting. Adequately optimized generic shape winning would reject the practical value of the formation-inspired restriction at that budget. Constant/native controls winning may reflect missing transferable H information, excessive sharing or scale shift, not automatic biological impossibility. Graph attention can amplify stain/source artifacts; overlapping crops give redundant evidence, not more independent samples. The full canonical sampling dependence limits cross-layout transfer. Few independent groups, gene-specific regulation and incomplete optimizer trajectories remain meaningful losing regimes.

## Source-ready consumer and open joint

Implement as a NEW native-index family, never pass native rows through TotalShapeModel.require_atoms or fabricate areas/capture. Reuse the existing encoder/provenance and finite algebra only through typed adapters. Expose NativeContext.forward(full_scene)->native components, NativeResponse.block(...), NativeCalibration.statistics/finite_solve, and a saved-only predictor. Exact-axis/assay validation is mandatory; existing S geometry guards remain unchanged. There are no current source edits or scientific checks.

The main open joint is statistical adequacy under the actual finite resource budget and group transfer, not a missing mathematical forward/backward. A later targeted computational question may compare complete streamed versus retained finite gradients/save-load on an invented scene after authorization and source closure; it cannot establish useful gain. No new primary reading campaign is needed for this node. Current frozen resource results are neither inspected nor used here.

Reading/provenance: fresh reread of CONTEXTUAL_RESPONSE solver/E0 sections, total_shape.py native/microdomain guards and shape/mean operation, profile_fit.py exact scene statistics. Reused this agent's earlier targeted full LEARNING_SYNTHESIS Sections3-7 and later source sections, CONSTRUCTION/EVOLUTION selected derivations and D396 molecular/failure/AI-workflow records at their already stated depths. Original primary occupancy/stock, aggregation, GP and variable-projection foundations remain source-linked in those records; no claim of a new full-paper read. C15's intentionally restricted solve, D172's mixed native/constant outcome and D353's trainable-tail positive below-target fragment retain their finite scope. The contribution is this completed changed native learner; usefulness and molecular meaning remain unmeasured.
