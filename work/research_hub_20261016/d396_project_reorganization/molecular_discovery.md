# D396 molecular discovery: observation-conditioned formation

Design only; no source implementation, execution or efficacy claim. Existing sources remain unexecuted. The real >=20% goal remains unmet. This memo reuses primary-source interpretations already recorded in CONSTRUCTION/EVOLUTION and the original-source failure ledger; it does not claim new paper reading. Current user routing supersedes historical model-policy clauses.

## Decision

Prioritize a substantive reconstruction of S as **local tissue-stock formation with a shared, spatially varying molecular response law and assay-aligned conditional scale learning**. Retain the full sender/receiver/configuration computation, but replace its static gene-response table by an H-conditioned, strongly shared response surface. The crucial intervention is where morphology enters transcription: it must alter both the abundance/composition of tissue and the response of that tissue to its neighborhood. Increasing occupancy configurations alone primarily enriches a response law whose gene profiles remain globally fixed.

This is a proposed statistical improvement, not an identified molecular mechanism. H&E supplies morphology, nuclear/cytoplasmic appearance and organization conditional on stain/section; it does not measure transcription rates, RNA lifetimes, receptor abundance or capture efficiency independently. The biological formation chain motivates a low-dimensional shared effective stock response. It does not justify recovering each kinetic stage.

## Why current S is useful but incomplete

S decouples captured gene magnitude from normalized spatial shape, preserving the complete formation computation and solving a useful conditional scale block. Its q= C psi / sum(C0 psi) is an assay-conditioned density shape, not RNA conservation. The current shared table B(state, configuration, gene) forces the same state/configuration combination to have one effective response across tissue contexts. More states can approximate context-specific response but spend capacity jointly on composition, sender and receiver roles. Context modulation of the response allows state identity to retain a shared role while effective stock sensitivity changes smoothly.

A second issue is that canonical captured-total prediction can absorb source-specific chemistry. It is estimable only as an H-conditional captured total within the declared assay/source distribution. The model must never normalize by target counts. Splitting a production head and a degradation head would introduce an unidentifiable ratio; fitting both is therefore rejected as a default.

## Complete candidate R: shared contextual response within S

Use the same lawful H-only encoder, full-domain context, fixed atom areas, fixed C0 and panel as S and matched controls. Let x_a and s denote local and complete-scene descriptors. Components l=1..L generate capacity Z_al and composition p_als. Keep current state-dependent emission t, receptor r, finite-volume/contact fields c, and selected bounded configuration occupancy omega_alq. All of these are recomputed during every forward pass, with the same positivity/gauge conventions as the current source.

Construct a bounded response coordinate h_a=tanh(W_h x_a + U_h s + b_h), dimension R, shared across all genes and components. Define

    log B_asqg = beta_sqg + sum_r h_ar D_sq,r V_gr
    B_asqg = exp(log B_asqg - logsumexp_(s,q)(log B_asqg))
    psi_alg = Z_al sum_sq p_als omega_alq B_asqg
    q_ilg = sum_a C0_ia psi_alg / sum_ja C0_ja psi_alg.

Per-atom per-gene normalization of B is a deliberate response-family constraint, NOT the harmless gene-wise global gauge of current S: local normalization can change shape. Consequently include an explicit alternative with global (over atoms as well as states/configurations) normalization; a scene-wide common gene scale cancels in q and preserves the intended log-linear family. Prefer this global normalization or stable log-sum-exp arithmetic that cancels only a scene-wide gene constant. Do not silently deploy the local-normalized formula as a gauge fix.

The selected representative therefore uses B_asqg=exp(beta_sqg + sum_r h_ar D_sq,r V_gr - b_g), where b_g is one scene-wide numerical centering constant. Its derivative must be retained or analytically cancelled by q; clipping would define another model. Bound h, constrain columns of V to unit norm, and penalize D so the response interaction cannot escape its penalty by rescaling V. Fixed finite bounds on beta/D keep exp safe; these are explicit capacity restrictions. Initialize D small nonzero and V diverse, avoiding the zero-times-zero dead gradient.

T_g=sum_m Vtotal_dm c_mg uses current S-a area-scaled simplex features; mu_ig=T_g sum_l pi_l q_ilg. This preserves a small exact conditional nonnegative quadratic scale problem. The spatial modulation is shared across genes through rank R, and gene-specific effective stock amplitudes remain in T. R=0 is current fixed-response S, exactly.

### Learning and finite updates

Minimize group-balanced native raw squared risk plus lambda_c ||c||²/(2P), lambda_D ||D||² and the prospectively fixed encoder/formation penalties. At each outer theta state, build A_igm=Vtotal_dm qbar_ig. Starting from the common fitting-native c_init, execute the current declared J projected cyclic-coordinate sweeps:

    c_j <- max(0, c_j - ((Hc)_j-b_j)/H_jj),
    H=A'WA+(lambda_c/P)I, b=A'WY.

Differentiate through every executed sweep, including A, H, b and initialization if trainable. Do not substitute the envelope gradient unless the solve and its accuracy support that separate algorithm. Backpropagate q quotient to psi, to response h/D/V/beta, occupancy, receiver, sender, complete field solves and encoder. Use the source's full adjoint/replay discipline for complete-domain context; do not detach h or cut context at target batches. Accept only complete finite model/optimizer/terminal-objective states. All coordinate sweeps, complete field operations and attempted updates count toward compute.

Update constrained variables through bounded/normalized parameterizations; optimize unconstrained theta with a fixed prospective first-order schedule. No target-scene q, target RNA, teacher pseudo-truth or unexplained loss addition is introduced. Raw risk trains a mean, so mixture scenarios and predictive dispersion remain unidentified; do not advertise calibrated uncertainty.

### H-only query and persisted state

Encode complete H domain using saved evidence recipe and scaler. Compute h, component states, fields, configuration response, psi and canonical q using fixed C0. Predict T with fitted c; integrate finite components exactly. Native subsets use the original full-domain normalization. Return mu; shared-event unions are Qmu. Save encoder, response parameters and dimensions/bounds, formation parameters, c, all evidence/area/C0 recipes, panel, fit IDs/group mapping, optimizer-independent prediction schema and source/runtime provenance. Training terminal separately retains optimizer and RNG. No target counts or fitted local posteriors are deployment inputs.

## Alternatives and ranking

1. R above: changes the shared response operation while retaining S scale learning. Best first mechanism-specific candidate; extra flexibility could overfit, so low rank and direct controls are essential.
2. Shared global function F/Q: strong substantive learning-paradigm alternatives, already constructed. Their fitted global function state is lawful; comparing F to independent Q separates probabilistic constraints from quadratic mean expressivity. They may win without molecular formation. Keep eligible.
3. Explicit production/processing/degradation kinetics: defer. Total RNA plus H cannot identify the rates, and adding unconstrained ratios increases gauges rather than useful information. A future perturbation/time/nascent-RNA dataset could change this choice.
4. Additional cooperative occupancy orders: lower priority. They may improve shape but do not directly repair context-independent response or scarce transferable H information.

## Source-to-change and inherited failure repairs

CONSTRUCTION's RNA-stock chain and inherited velocity/protein-turnover sources motivate effective stock response rather than physical-rate recovery. EVOLUTION's inherited Sanchez/Kondev, Shahrezaei/Swain and Kumar reads motivate bounded configuration averaging, retained without claiming a measured binding mechanism. S supplies conditional-scale separation; this proposal changes its static response law rather than stacking a new unrelated auxiliary score.

C15's reduced fixed-field failure motivates retaining every response-to-image gradient. D172 shows soft-target improvement depends on endpoint and teacher approximation, so this candidate directly fits native mean risk. D353's constant/fixed-K7 strength motivates fitting-native scale initialization and keeping those strong controls. Eight-update outcomes cannot establish converged capacity limits; fair finite-budget curves and terminal objectives are required. Existing negative results constrain their original estimators/endpoints, not this unexecuted candidate.

## Decisive concentrated check

After root's data/runtime admission, compare current S (R=0), R, generic positive contextual shape with identical S scale solver, and strongest matched native M/F/Q/K7/constant controls under identical H information, area/C0/panel, patient grouping, tuning opportunity and prospective work accounting. Separate fixed encoder and trainable encoder regimes only if both are planned; no weaker evidence control can explain a gain. Include a parameter/compute-matched generic contextual model, because R's extra rank alone could cause improvement.

Freeze primary grouped native raw MSE aggregation and strongest-control selection using fitting/development information before fresh evaluation. Report reduction 1-risk_R/risk_best with donor/source-level uncertainty and paired group outcomes; require >=0.20 on the declared aggregate, not a switch to favorable case-relative averaging. Existing adaptively inspected groups provide development evidence only. If no untouched grouped set exists, label the result accordingly and do not promote it to confirmation.

Mechanism discriminator: R beating S but not generic contextual shape supports added context-response capacity, not molecular specificity. Generic shape beating R rejects the claimed practical advantage of the constrained formation response at that budget. Strong fixed controls winning with valid optimization points to information/regularization limitations. Nonfinite solves or deficient completed work remain computational/optimization failures. No biological causal effect follows from any predictive win.

Only the two assigned research files were authored. No arrays, encoder weights, model fits, source checks, server work or installations were performed.
