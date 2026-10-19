# Native tissue-response inversion: a biological-to-mathematical candidate

Record ID: `NTRI-CONSTRUCTION-20261019-001`  
Date: 2026-10-19. Authority: direct user D276, PLAN12.2, registered `/root/biological_paradigm`.  
Status: COMPLETE INTERNAL CONSTRUCTION; unimplemented and unmeasured; final mainline unselected.  
Owner: this two-file construction scope only. Root V019 owns integration, canonical records and any source release. Requested routing is gpt-6-astra/ultra; this records the request, not independent runtime attestation.

## 1. The proposed scientific operation

Develop **native tissue-response inversion (NTRI)** as an independent candidate. Learn a composition- and geometry-dependent mapping from native molecular contrast coordinates to multiple local and neighboring morphology responses. On a new H&E slide, combine the observed responses through a regularized joint inverse, then train and calibrate the resulting complete predictor against expected observed captured counts. The central computation is a rectangular, signed response operator and its adjoint, not a gene-program name, a graph smoothing penalty or an added biological loss.

The useful hypothesis is specific: a molecular difference may have weak or ambiguous appearance in its own region but participate in a reproducible pattern across several recipient regions; conversely, one morphology pattern can combine several molecular differences. Shared response inversion could exploit these distributed, partly redundant measurements more efficiently than learning each output independently from finite paired patients. It can also fail when the biological coupling is weak, changes across patients, or is already learned well by a direct contextual model. No such defect or gain has yet been established empirically in this project.

This changes PMRI-JCO materially. PMRI-JCO learns morphology-to-count response slopes across reference patients and turns a compiled slope into a molecular image query. NTRI instead jointly infers a field on the **new slide**, from morphology observations and a saved count-coordinate-to-morphology operator; it needs a validated global spatial graph and performs an H-only linear solve. PMRI-JCO remains a developed comparator. Its completed source and adverse historical results are preserved; none is evidence for this new candidate.

The proposed contribution, if supported, is the task-specific estimator and learning bias: anchored native-count directions, directed multi-region morphology responses, nuisance profiling in morphology space, observed-direction shrinkage, and direct native-risk training of the same H-only inverse used in deployment. Tikhonov inversion, linear algebra, low-rank coordinates and convex mixing are credited foundations. Priority over all prior work is not established.

## 2. Biological mechanism, observables and the exact inference boundary

**Biological facts from selected original sources.** Pelka et al. found coordinated malignant, myeloid and T-cell programs and spatially profiled their co-localization in colorectal tumors. Their discussion proposes positive and negative immune feedback; the human spatial associations do not alone identify intervention responses. Keren et al. showed different spatial organization at similar immune abundance and used compartment-preserving randomization to distinguish marker organization from cell composition. Levental et al. experimentally linked collagen crosslinking/stiffness, integrin signaling and invasion in mammary model systems, including dependence on oncogenic context. These provide different evidence strengths, not interchangeable causal demonstrations in H&E. Sources and actual reading depth are in Section 13.

An appropriate biological abstraction is:

    cell identity, intracellular state, local extracellular conditions
      -> molecule abundance and cellular behavior;
    cellular behavior, neighboring cells, ECM and mechanics
      -> local morphology, packing, interfaces and tissue architecture;
    tissue preparation/stain/scanning -> additional observed image variation;
    molecule abundance, support/capture and assay -> observed captured counts.

Some arrows are reciprocal and time dependent. The abstraction does not assert that measured RNA causes every image feature, or that current RNA uniquely determines morphology. Secreted signals can alter another cell's recruitment or behavior; mechanical organization can change several cells' shapes; morphology can retain history after transient molecular changes. A static H&E section is therefore a partial, delayed and many-to-one readout of a tissue system.

The image-side observations are nuclear/texture/packing/interface information represented by image features, plus an H-derived inventory of morphological compartments. They are **not measured chemokines, integrin activation, true immune subtypes or cell states**. Sender and receiver below mean a source native region and a response native region in a statistical model; they are not experimentally established ligand-producing and receptor-bearing cells. A causal GRN, KO/OE or treatment simulation is outside this candidate.

The mathematical response operator represents an association learned from paired data after specified morphology nuisance adjustment. Biological studies motivate its structured dependence on recipient morphology, source morphology, separation and interfaces. They do not supply numerical coefficients, a physical diffusion equation, or a causal identification theorem. Its biological relevance would require supporting evidence beyond good prediction; its immediate scientific claim is a better H-only native-count estimator.

## 3. Estimand, independent units and lawful inputs

For patient/source group p, declared native support s, panel gene g, image H, lawful global geometry Gamma and observed-entry mask M, retain

    mu*_psg = E[Y_psg | H_p, Gamma_p],
    R_p(mu) = sum_(s,g: M_psg=1) (mu_psg-Y_psg)^2 / n_obs,p,
    R(mu) = patient/source-weighted mean of R_p(mu).                 (1)

The target population and source weights must be declared prospectively; aliases, serial sections and uncertain source identity are conservatively grouped. Empty patient observation sets are recorded and excluded before division. Zeros are observed counts; missing entries are gathered before arithmetic. All accessible native supports are covered in prediction and evaluation under the declared accessibility rule. Native count scale is learned, not supplied by held library totals. No arbitrary-support integration, fine-cell truth or absolute-molecule claim follows.

Default ancestry is one predeclared F=B disjoint-union C split inside each outer fitting boundary. B supplies the common panel/order, positive numerical count scale c_B, all image transforms, morphology inventory, molecular axes, response parameters, nuisance recipe and neural weights. C supplies **only one scalar mean-space mixing coefficient**, after both B-fitted prediction arrays are sealed. Outer held images may enter only the saved H-only prediction procedure; held expression and RNA-derived QC, depth, states and labels do not enter any fitted ancestor. No final full-F refit replaces the B model after C.

The separate full-F direct comparator can learn on all F under the common B-defined panel. A same-B direct comparator isolates the cost of reserving C. This is a NEW calibration protocol, not the existing PMRI patient/deletion envelope and not a claim that the old certificate applies.

At inference the inputs are RGB/WSI, validated support geometry and H-only image quality/tissue masks under a saved recipe. A support list selected using RNA QC must be declared as a benchmark selection condition, not silently treated as clinically available H-only input. Clinical virtual grids must use the fitted native support/pitch convention and an image-only inclusion rule; they do not become measured ST by construction.

## 4. Complete representation and the anchored molecular coordinates

Let p contain N native regions. The image encoder retains local tokens and a declared larger context. Its selected late layers may adapt under the native objective; base model identity, preprocessing, pretraining-overlap status and trainable boundary are saved. The complete positive direct path d_psg(H) uses the same lawful image/context family as the strongest direct comparator and outputs every panel gene. This is a full count baseline, not a composition-only head.

Build a soft H-only morphological inventory c_ps in the C_m-simplex from B-fitted token prototypes and their saved transform. Prototypes, their reference image encoder and all inventory transforms are fitted without RNA labels and frozen for the inverse stages; adapting the separate prediction encoder must not change c. They represent morphotypes, not named cell types. Obtain a slide context h_p from fixed summaries of that inventory and H-only quality/architecture features. Do not use patient-ID embeddings or an unrestricted per-slide learned coefficient. Native support area/pitch conventions are explicit inputs where appropriate.

The response observation is x_ps in R^m. It contains a fixed block of standardized H-only morphology descriptors and an adapted token-reader block. Fixed descriptors can be simple texture/packing summaries or a fixed projection of the existing retained image features; the exact recipe must be chosen before fitting, and does not require a new cell annotation dataset. The adapted block is a bounded reader of retained tokens. B-only scales standardize both. Fixed channels cannot collapse during native training; collapse or zero use of the learned channels remains an observable losing outcome, not an excuse to add channels after results. All controls receive the same descriptor inputs and encoder opportunity.

An image background a_psi(c_ps,h_p) predicts the portion of morphology accounted for by the fixed inventory and slide context. Define r_ps=x_ps-a_psi(c_ps,h_p). This subtraction does **not** identify a pure cell-state effect. Imperfect inventory can leave composition in r, and real state can affect the inventory; Section 9 specifies the resulting comparison and interpretation.

Fix molecular axes V in R^(G x K), V^T V=I, from B-only within-patient centered counts divided by c_B. A precise finite recipe is masked patient-balanced rank-K factor fitting:

    min_(V,Z: V^T V=I)
       sum_p sum_(s,g observed) (Ytilde_psg - (V z_ps)_g)^2/n_obs,p
       + eta sum_p sum_s ||z_ps||^2 / N_p.                       (2)

Ytilde centers each observed gene within its own patient on its actual observed support set; unavailable centered genes are omitted. Optimize a predeclared finite alternating schedule: solve each z row by masked ridge, then take a gradient step in V and orthonormalize by QR with a deterministic sign convention. Save actual objective, iterations, ordering and arrays, not an assertion of a global optimum. Repeated-eigenvalue/rotation ambiguity can remain across refits; the **saved numerical V** fixes the coordinate system for this predictor. It does not identify a universal biological program.

After (2), freeze V. Each coordinate is a fixed signed direction in selected-panel native count contrasts, with an inspectable gene loading. No external scRNA reference or pathway prior is required. The full d path avoids restricting the entire transcriptome to this rank-K correction space. Within-patient centering removes intercepts only for learning these contrast directions; the final raw-count objective and d retain full observed means. Capture variation can still enter V, and is not declared removed.

## 5. The actual response operator and nuisance profile

For each ordered pair of native regions r -> s inside a prospectively fixed H-only graph, define a block A_sr(H) in R^(m x K):

    A_sr = 1[r=s] U_self(c_s,h_p)
         + sum_(a,b,l) c_sa c_rb k_l(Gamma_s,Gamma_r,H) U_abl(h_p). (3)

The edge kernels k_l use declared distance bands, direction relative to image-derived boundaries and bounded interface/quality features. Their support and row normalization are fixed by the recipe. U matrices may be signed; source and recipient roles are distinct. They are shared across patients, not fitted per held slide. In the first implementation h_p modulation is a bounded affine function of the small fixed global summary, not an unconstrained network that can hide an entire direct prediction in A. Include the self term so isolated regions are valid. Zero outside-neighbor entries are real zeros, not missing unobserved expression.

A is rectangular: NK molecular-coordinate unknowns produce Nm observed morphology channels. It has no row-sum-one, nonnegative, reciprocal or molecule-conservation requirement. Those conditions would be inappropriate for signed morphology contrasts. This is the biologically motivated coupling that changes computation: a source region can contribute different signs and magnitudes to distinct receiver channels, with effects depending on both morphotypes and the interface. It is not a Markov transition or a ligand-receptor graph.

The conditioning branch for A uses the frozen inventory/global-summary/geometry/quality recipes, not the adapted response vector r or an unrestricted image embedding. This limits coadaptation but does not make the branches statistically independent: both are functions of H. Accordingly (4) is an effective predictive structural objective, not an identified generative law p(r|z,H) with a newly independent observed r. Fixed versus adapted response channels, molecule-specific off-diagonal blocks and equal-capacity direct operators must be compared; low morphology reconstruction error alone cannot validate the inferred counts.

Let Omega be a diagonal positive matrix of bounded H-only response weights. Its lower and upper bounds are declared before fitting. Fixed image quality channels or a bounded small predictor can supply weights, with the same rule in training/deployment. A weight is statistical precision in the objective, not a measured noise variance.

Let N_H be a small, predeclared nuisance design in morphology-observation space: channel constants and explicitly measured stain/quality summaries. Do not add all low-frequency spatial modes by default: those can contain genuine biology. The nuisance coefficients u are inferred from H along with z. For lambda>0 and gamma>0 define

    E(z,u;H)= 1/2 ||r-Az-N_H u||^2_Omega
             +lambda/2 ||z||^2 +gamma/2 ||u||^2.                (4)

After profiling u,

    Q=Omega-Omega N_H (N_H^T Omega N_H+gamma I)^(-1) N_H^T Omega,
    K_H=A^T Q A+lambda I,
    zhat=solve(K_H,A^T Q r).                                   (5)

Use solves, never a stored dense inverse. Q is SPD for gamma>0 and Omega SPD; it is a **profiled precision**, not an idempotent projection. Correlated columns in N_H remain valid because gamma regularizes its small system. Setting gamma=0 would be a different pseudoinverse/rank-sensitive algorithm and is not the default. Q retains a controlled part of nuisance-aligned information; it cannot decide from H whether a shared direction is nuisance or biology.

The native inverse branch and final calibrated mean are

    f_psg = max(0, d_psg + c_B (V zhat_ps)_g),
    mu_psg=(1-alpha)d_psg+alpha f_psg,  0<=alpha<=1.             (6)

At the rectification boundary use the declared zero derivative. The final output is trained as a count conditional-mean estimator. Neither zhat nor max(0,d+c_B V zhat) is asserted to be the posterior mean under a correct molecular generative model. No nonlinear decoder-of-posterior-mean argument is used.

## 6. Learning the complete inverse, gradients and calibration

**B fitting.** First fit the complete direct path on raw native risk for a fixed warmup schedule. Fit (2) and freeze V. The Z from (2) defines the axis fit and is not directly added to d: that would double-count molecular contrasts already predicted by the direct path. Instead form B-only residual teacher targets (Y-d_warmup)/c_B, center each observed gene within patient, and solve each row's masked ridge projection onto the fixed V to obtain Z_res. Initialize A/a from paired morphology and Z_res: minimize the patient-balanced version of (4) with z fixed to Z_res and a bounded coefficient ridge. These are fitting residuals, not out-of-patient estimates. Their possible underestimation through direct overfit is recorded, and a no-teacher initialization comparator is necessary. The native-risk stage below determines final predictive use.

This initialization learns a predictive cross-modal association, subject to count error; it is not an independent biological measurement. Store initializer diagnostics separately. Ranks, schedule and ridge are fixed before C and outcomes. Start U with ordinary bounded nonzero initialization and perform finite regression steps; an exactly zero A still has a nonzero first derivative of z with respect to A whenever Qr is nonzero, so there is no hard zero-reference mask. No initializer convergence or global optimum is assumed.

Then discard both teacher arrays Z and Z_res from every deployment forward call. Joint/terminal training uses the **same H-only (3)-(6)** as deployment, before alpha calibration:

    L_B(theta)= mean_p R_p(f_theta)/c_B^2
                + beta_t mean_p R_p(d_theta)/c_B^2
                + eta_theta ||theta||^2.                     (7)

The direct curriculum beta_t follows a declared schedule and reaches zero in the terminal phase. The response reconstruction objective is initialization only; it does not remain an uncontrolled competing likelihood that can improve images while sacrificing native counts. Train the selected image layers, response reader, d, a, U, and positive bounded lambda/gamma/weights as declared. V, panel, inventory prototypes and preprocessing stay fixed. No C labels choose representation, rank, graph, schedule or nuisance span.

This is the essential regression-reversal repair: learning is judged by forward **count prediction error after the inverse**, not by how well observed RNA predicts images. The complete parameterization is a discriminative estimator with a structured inverse bias. It is not claimed consistent without approximation, optimization, sampling and transport assumptions. Patient-balanced gradients require complete patient denominators; support chunks only accumulate the same objective and do not become independent samples.

For an exact solve, let t=partial L/partial zhat, solve K_H v=t, and e=r-A zhat. The implicit differential is

    dL = v^T[(dA)^T Q e + A^T(dQ)e + A^T Q dr
              -A^T Q(dA)zhat -(d lambda)zhat].               (8)

Equivalently, the response adjoints are

    grad_r L = Q A v,
    grad_A L = Q e v^T - Q A v zhat^T,
    grad_Q L = sym(A v e^T),
    grad_lambda L = -v^T zhat.                               (9)

The explicit direct/readout derivatives in (6)-(7) are added. Differentiate the complete Schur expression for Q through Omega, N_H and gamma using solves; do not detach an H-conditioned nuisance map. Differentiate both source and recipient coefficients in (3), and all image features contributing to r and the direct path. V is fixed, so there is no stale teacher-code gradient. Full-slide inference is coupled: a query loss backpropagates through all receiver observations that affect the solve, not just its own crop.

For a finite solver, either differentiate its actual fixed iterations or qualify (8) as an approximate implicit gradient using actual primal and adjoint residuals. Do not call an inaccurate finite solve the exact gradient. A future targeted independent derivative check should assemble one small block system and compare to these equations; it is not a scientific efficacy experiment.

**C fitting after freeze.** Compute and seal complete d_C and f_C under the frozen B artifact. For weights w_psg=(number of usable C patients times n_obs,p)^(-1), let e=f-d and t=Y-d. The one global coefficient is

    alpha=clip_[0,1]( sum_C w e t / sum_C w e^2 ),            (10)

with alpha=0 if the denominator is exactly zero or C has no usable targets. In real arithmetic it minimizes the stated C native risk over this segment; no per-patient safety, generalization or coverage follows. Floating-point implementation must rescore the actually saved means, but does not inherit PMRI's rational certificate. No C refit changes the dictionary, V, neural parameters or graph. An alpha of zero is a complete calibrated direct result with all previous work charged.

This simple common scalar is deliberately less expressive than a morphology/gene-specific gate. Its role is ordinary reference-free mean stacking, not the proposed innovation. More elaborate calibration is a different construction, not a rescue after an adverse result.

## 7. Observability, a constructive example and the competing explanation

At fixed H and Q, let W=Q^(1/2) A=U diag(sigma_j) T^T. Equation (5) yields

    zhat=sum_j [sigma_j/(sigma_j^2+lambda)] t_j u_j^T Q^(1/2)r. (11)

Thus the method uses the **response direction and its observable strength together**. Null directions receive no correction, while weak directions are shrunk. This is a property of the fitted operator, not proof that all true invisible molecular modes are known. Correlated responses must be assessed through the full operator; a large diagonal of A^TQA alone does not establish identifiability.

A nontrivial noise-free example has two source contrasts, two response channels and

    A=[[1,1],[1,-1]],  r=[z1+z2,z1-z2].

The inverse combines r1+r2 and r1-r2, recovering the two contrasts as lambda tends to zero. A single local response cannot distinguish them. This requires a signed cross-response; a nonnegative scalar Laplacian smoother of those same responses cannot implement the contrast subtraction. With lambda>0 the estimates are multiplied by 2/(2+lambda), making the shrinkage explicit. The example is algebra, not evidence that these exact responses occur in H&E.

A flexible signed graph network or contextual transformer **can** implement this map. The claim is consequently a finite-data/transfer/computation bias, not access to new information or a strict expressivity advantage. A biologically weak operator could be worse than such a direct network. A physical diffusion inverse is also familiar; this construction does not obtain novelty simply by renaming it.

Complete independent competing learner `DIRECT-ECO`: use the identical image inputs, fixed inventory, global geometry, panel, numerical scale and adaptable encoder; initialize from the same common tensors; update native support states by independently learned directional edge messages

    h_s^(l+1)=h_s^l + F_l(h_s^l, sum_r G_l(h_s^l,h_r^l,c_s,c_r,k_sr)),
    mu_dir=softplus(W_out h_s^L+b_out),                        (12)

and train only native raw risk on B or independently on full F. It has no response teacher or inverse. Match active parameter counts and reasonable total fitting/inference opportunity; provide a fixed-depth/operator-application-matched variant when comparing inference cost. Do not tie its fitted weights to NTRI or force it to learn only NTRI's chosen molecular axes. A low-rank direct V-coordinate version is a **separate** comparison that isolates basis use.

If DIRECT-ECO and the strong independent direct token model match or exceed NTRI with equal information, the current inverse mechanism has not earned a useful contribution. The next action would concern its response/representation assumption, not a quota of extra algorithms or broader benchmarking.

## 8. Global geometry, finite computation and saved H-only state

This requires a NEW interface. Current local PM1 token positions are not global native centers, and existing `log_native_mass`/`valid_fraction` fields do not define a sender/receiver graph. Do not infer coordinates from IDs, modify frozen JCO schemas or quietly reuse its per-support batch as a global tissue field.

`NativeResponseSlide` must bind image identity, ordered support IDs, validated global centers/boundaries, coordinate origin and units, pixel/physical transform when known, declared native bag convention, H-only mask/quality recipe, connected components and deterministic edge construction. If physical MPP is unknown, use an explicitly saved pitch-normalized image convention and make no biological micrometer/contact-distance claim. Duplicate/missing IDs, ambiguous coordinate frames and registration mismatches are rejected before prediction.

Prediction first computes observations and geometry for the complete declared slide/component, then solves (5), then extracts requested supports and genes. Changing minibatch size or requesting a subset cannot change the context or solve. There is no implicit zero boundary at arbitrary tile borders. Separate slides and disconnected declared tissue components never receive cross-edges. Whole-slide nuisance columns and global context can still couple components; compute their shared small-system statistics on the entire declared slide before component work. Componentwise solving is exact only if the nuisance design is also block-separable; otherwise solve the full declared slide. A local approximate mode would require its own error boundary and is not silently substituted.

Use block-sparse products A z and A^T v. Qv requires diagonal weighting and one small nuisance solve; do not form Q. K_H v=A^T Q A v+lambda v. Use a declared finite PCG budget and block-Jacobi preconditioner from self/diagonal blocks; retain the same arithmetic/order contract at training and deployment. For small fixtures, independently assembled Cholesky is the mathematical reference. Predeclare residual tolerances, maximum iterations, time and memory before real runs. A failed complete solve returns a named incomplete-prediction state with diagnostics; it does not quietly relabel d as an inverse prediction.

For residual rho=A^TQr-K_H z_t and exact SPD assumptions,

    ||z_t-zhat||_2 <= ||rho||_2/lambda,
    ||f(z_t)-f(zhat)||_2 <= c_B ||V||_2 ||rho||_2/lambda.       (13)

This bounds numerical solver error relative to the stated model. It is not a confidence interval or biological error bound. Rectification is 1-Lipschitz, and alpha<=1 preserves the same final-output bound. Floating arithmetic needs an appropriate implemented residual policy, not a claim that real-arithmetic SPD certifies every solve.

With E directed graph edges, forward/adjoint products cost O(E m K), storage O(N(m+K)+E) when blocks are generated from shared coefficients, plus coefficient and image-cache work. One PCG iteration uses an A/A^T pair and nuisance work O(Nm q+q^2) for q nuisance columns after its factorization. G-gene decoding costs O(NGK) plus the complete direct head, and can stream genes. Shared coefficients in a naive fully crossed morphotype basis cost O(C_m^2 L m K); a predeclared low-rank factorization is allowed but becomes an explicit restriction to compare. Costs of feature extraction, all B fitting, initialization, V estimation, backward solves, C prediction/calibration and export count. No measured runtime advantage is claimed.

Save only: schema/model/code identities, gene order and c_B, V, morphology/prototype transforms, exact descriptor and encoder states, direct/background/readers, U parameters, lambda/gamma/weight recipes, geometry/edge/nuisance rules, solver budget/precision, alpha, and B/C ancestry digest. Raw paired counts, teacher Z, patient-specific nuisance coefficients, query graph matrices, C labels and optimizer are not needed in H-only state. Query H-derived caches are optional reconstructible artifacts bound to slide/recipe identities, not learned molecular evidence. Training checkpoints remain separate from deployable state.

## 9. Internal counterexamples and actual repairs

**C1: reversing a regression is wrong.** Let a signed molecular contrast Z have variance 1 and morphology X=Z+epsilon with independent noise variance s^2. Inverting E[X|Z]=Z gives X, whereas E[Z|X]=X/(1+s^2) in the Gaussian law. For A=1, Q=1 and lambda=s^2, (5) gives the latter conditional mean. Our method learns the complete count-risk estimator, not a noiseless inverse of a fitted conditional mean. The Gaussian calculation illustrates the repair; it does not assert Gaussian RNA or that learned lambda is a known physical variance. Finite-data lambda can still be wrong.

**C2: a hidden change has no morphology.** If the entire lawful H is identical and Y takes values 1 and 3 equiprobably, the best squared-risk mean is 2 and conditional variance is 1. No neighbor solve recovers which case occurred. Likewise, X=Z^2 with symmetric signed Z leaves its sign unresolved. The constrained inverse has no justified sign measurement; count-risk fitting must average the ambiguous targets. If the conditional **count** mean depends on Z^2, the unrestricted direct path can learn it. No mode/latent interpretation converts this ambiguity into an identified molecular state. In a nonlinear probabilistic alternative one must integrate the count decoder, not decode only a posterior mean or mode.

**C3: composition can mimic state.** Two regions can have the same total immune proportion but different arrangement; two regions can also have the same H-derived morphotype inventory and different unobserved molecular subtype mixture. Residualizing x by c separates a modeled component, not biology. Pin c without RNA labels; keep composition-only and rearrangement-controlled comparisons, and test whether the inferred correction adds native predictive value within matched inventory strata. If residual improvement disappears after a stronger composition predictor, report a composition mechanism. Marker-based reference deconvolution is auxiliary evidence with its own circularity and uncertainty, not truth supplied at deployment.

**C4: capture and image nuisance correlate.** Suppose staining batch B affects X and captured Y=S_B times biological expression. The inverse can learn an accurate development shortcut that fails in a new source. Within-patient centering and the image nuisance span remove only specified components. Omega/Q do not identify or remove unobserved S_B. Use source-conservative outer groups, measured nuisance sensitivity and independent source evaluation; preserve native count scale and report both mass and spatial contrast error. If hidden capture scale is independent of H, only its conditional average is predictable. A response basis dominated by capture can be a genuine losing regime; no held-depth correction is permitted.

**C5: the biological prior or signed coupling is wrong.** A true association may reverse with disease context, or may be nonlocal beyond the chosen graph. Self terms and context-conditioned signed blocks allow some reversals; they do not cover arbitrary ones. The complete direct path remains expressive; a frozen C coefficient can choose zero. This protects a finite calibration option, not unseen patients. Compare self-only, unsigned/shared-context and complete signed operators, with independently learned controls. Persistent harm under correct computation rejects this operator family; do not enlarge radius/rank after viewing results and call the old test passed.

**C6: latent gauge and image-reader collapse.** If A and a free decoder rotate together, their factors have no unique biological interpretation. Freeze the B-measured V and save its exact orientation/scale; this pins the computational molecular directions. Image response axes can still rotate, and even anchored molecular axes are statistical. Keep the fixed morphology-channel block and inspect norms/response use. Zero or collinear learned channels, zero alpha or nearly baseline output are valid complete losing results. Do not claim recovered immune programs from loading similarity alone.

**C7: nuisance removal can erase real biology.** If a real spatial response lies in a constant/stain-aligned span, a strict projection would remove it. Use finite gamma, retain the complete direct/global path, and compare the predeclared narrow nuisance span with no nuisance adjustment. Collinearity still cannot be resolved as causal nuisance versus biology without extra evidence. Q's numerical condition or small residual must never be marketed as correctness.

**C8: the inverse is only an expensive smoother.** Setting A to identity and using a Laplacian penalty reproduces familiar graph smoothing. Our default has identity ridge, rectangular signed A and repeated forward/adjoint cross-channel fusion. Compare a single backprojection, self-only A, equal-budget DIRECT-ECO and a conventional Laplacian smoother of direct predictions. If these explain the improvement, revise the mechanism claim accordingly. The two-source algebra in Section 7 distinguishes operations, not real effectiveness.

**C9: teacher observation error and baseline double-counting.** Z in (2), and the residual teacher Z_res, contain sampling/capture noise; reverse regression can suffer attenuation and wrong direction weights. Reconstructing the entire count contrast and adding it to an already trained d would double-count signal, so response initialization uses the residual teacher while V remains a fixed gene coordinate system. No Poisson thinning, independent capture or valid-instrument assumption is imposed to fix observation error algebraically. Use the response regression only to initialize, and train the deployed H-only inverse by observed count risk. A separately initialized no-teacher control tests whether the teacher helps. This avoids a false errors-in-variables consistency claim but does not guarantee a useful learned response.

## 10. Completed alternatives and the reasons for the current recommendation

The naive alternative fits E[x|RNA] and directly pseudoinverts it at deployment. It is completely specified by (2)-(3) with lambda=0 and no discriminative stage, but C1/C2/C9 invalidate its interpretation and can make its output unstable. The repair changes the estimator itself: positive ridge, native count-risk learning after the inverse, and a full H-only direct path. This is not a cosmetic extra loss.

A fully probabilistic alternative posits z~N(m0,S0), u~N(0,gamma^-1 I), x=Az+Nu+epsilon with known conditional Gaussian noise, and a lognormal conditional count mean E[Y_g|z]=exp(b_g+v_g^Tz). Its exact Gaussian posterior has mean m and covariance S; the count mean is exp(b_g+v_g^Tm+v_g^TSv_g/2), followed by native-support accounting under a declared model. It can train by a specified marginal likelihood/integration procedure and deploy with the saved prior/operator plus H-only posterior integration. It is a viable mathematical construction **under those laws**, but captured counts, spatial molecular heterogeneity and image errors do not currently justify them. Treating its S as calibrated biological uncertainty would overreach. XFuse is a strong prior-art comparator for a shared generative image/expression route. The present recommendation is the discriminative estimator because it fixes the intended native mean directly while making its inverse bias testable.

The independent direct alternative (12) is also complete and could win. It replaces the inverse with learned message passing and trains on the same native objective; no hidden biological state is needed. We retain it as a genuine competing explanation, alongside the developed PMRI-JCO and its simple response-regression control. Existing implementation investment does not select any final mainline.

## 11. Exact comparisons and what would disprove the claimed mechanism

Use one grouped future study after the mathematics/source contracts mature. No run/card is released here. The essential comparisons are driven by explanations:

| Explanation or claim | Strong necessary comparison | Result that defeats or narrows the claim |
|---|---|---|
| Distributed response inversion adds utility | Independent full-F direct contextual/token model; same-B DIRECT-ECO with identical image/geometry information | No material native prediction benefit at comparable fitting opportunity, or only benefit over a weak local baseline |
| Signed multi-region inverse is responsible | Independently learned self-only operator, one-backprojection operator, matched-depth direct graph model and conventional smoothing | Equal benefit from local/backprojection/smoothing; then inverse attribution fails |
| Useful molecular axes and teacher | Same V low-rank direct model; inverse with independently initialized/no reverse teacher; same-data paired teacher for direct comparator when used | Gain fully explained by V, extra labels or teacher initialization |
| More than morphotype composition | Strong composition-only model, compartment/morphotype-matched strata, geometry-preserving controls | Gain disappears after adequate composition control; report composition prediction rather than state inference |
| Meaningful biological response structure | Spatial native-count performance at interfaces/heterogeneous neighborhoods; shuffled sender/recipient assignments preserving declared coarse geometry, as an explanatory perturbation | No relation between true coupling structure and performance, or shuffled structure performs equally |
| Source transfer and count scale | Conservative patient/source/alias outer splits; complete native-support raw error, mass and contrast components | Source/batch shortcut or invisible scale dominates; do not rescue using held RNA totals |
| Current competition | Task-aligned GHIST, GC-MoE, Program-space Diffusion, XFuse and strong native direct adaptations using official implementations where feasible | Existing methods already provide the useful operation or outperform under equal lawful inputs |

These rows are not a mandatory large ablation grid. A finite grouped design should choose the smallest set that separates the live explanations with actual resource bounds. Patient/source groups, not spots, genes, edges, modes or seeds, supply inference units. All accessible native supports are predicted; any scoring mask and excluded supports are recorded. Public pretraining/segmentation/reference differences must be disclosed and, when relevant, information matched.

The primary native endpoint and comparator must be prospectively specified; preserve current project utility expectations without converting another paper's PCC increase into raw-MSE percentage. Report failures and costs as well as averages. Existing adaptive HER2ST material remains adaptive. Improving bulk prognosis or a pathway score is not validation of the spatial count map.

## 12. Clinically feasible operation and source frontier

The first feasible use is retrospective **spatial molecular-region triage** from existing digitized pathology: produce fitted-panel native-compatible maps over the accessible tissue, rank regions with a locked molecular contrast, and display image regions plus model response/conditioning diagnostics for research review. The whole pipeline uses existing paired-ST training material and H&E at inference; it does not require new patient wet-lab measurements to operate.

Validation of that use still needs existing independent spatial molecular reference data and patient-level assessment of region localization, native count error and failure cases. A molecular program label must be defined from training sources and evaluated without circular target-derived selection. If a later clinical endpoint is studied, compare with an equally informed direct H-only clinical predictor and simple composition/pathology features. Since mu=f(H), any downstream c(mu) is still a function of H: benefit can be data-efficient transfer, an interpretable intermediate or practical cost, not extra information absent from H. Current work does not establish treatment decisions, patient benefit or replacement of measured assays.

Before source implementation, settle a NEW `NativeResponseSlide`/operator state contract, graph boundary and actual observation feature recipe with root. A compact implementation would have: lawful slide/ancestry contracts; B axis/feature preparation; response apply/adjoint; nuisance-profiled linear solve; native model and complete gradients; B fit/freeze plus scalar C mixing; H-only persistence/prediction. These are suggested interfaces, not edits to the current ten-file PMRI package. Numerical checker components can be reused only through inspected typed interfaces; old source acceptance does not validate this algorithm.

Targeted constructed verification, after source authorization, should resolve exactly the nontrivial contracts: apply/adjoint equality; block joint system versus profiled solve; complete finite/implicit derivative; signed two-source and null-direction algebra; masks/centering; full-slide subset and batching invariance; new-H reload with no target molecular inputs; interrupted-solve status and numerical bound. No such check or scientific fit was executed here. Real validation follows complete construction and these necessary behavior contracts, in one informative group rather than a per-version loop.

## 13. Primary-source and reading ledger

All following source access is dated **2026-10-19**. Search is targeted, not exhaustive. No publication-performance number is used as an independently reproduced result. Local prior reading was retrieved through `knowledge/reading_index.jsonl` before extending it.

| ID and source | Actual read depth this task | Source-to-construction change and boundary |
|---|---|---|
| BIO-PELKA-2021, Pelka et al., *Spatially organized multicellular immune hubs in human colorectal cancer*, Cell, DOI 10.1016/j.cell.2021.08.003. [Primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC8772395/) | Primary indexed full-text Results subsection on hub 6, Figure 7 caption, spatial validation, Discussion and limitations; ordinary PMC/EuropePMC/PDF opens were intermittently blocked. Not complete Methods/supplement/code. Prior index recorded abstract-only access. | Multi-cell coordinated programs and adjacent-region co-activity motivate response recipients and context. Human co-variation is not proof of a causal coefficient or H&E observability. |
| BIO-KEREN-2018, Keren et al., *A Structured Tumor-Immune Microenvironment in Triple Negative Breast Cancer Revealed by Multiplexed Ion Beam Imaging*, Cell, DOI 10.1016/j.cell.2018.08.039. [Primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC6132072/) | Original abstract/introduction, Results on image processing/composition and spatial organization, Figures 1-3 captions, context-dependent enrichment paragraphs; not entire STAR Methods, supplement or code. | Composition-conditioned architecture is relevant; preserve morphotype background and compare within-composition arrangement. Multiplex proteins, not ordinary H&E, supplied molecular identities. |
| BIO-LEVENTAL-2009, Levental et al., *Matrix Crosslinking Forces Tumor Progression by Enhancing Integrin Signaling*, Cell, DOI 10.1016/j.cell.2009.10.027. [Primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC2788004/) | Primary indexed Results passages around Figures 5-6 and Discussion covering crosslinking/ErbB2/integrin interventions. Direct full-text opens were unstable/challenged. Not complete experimental methods/supplement. | Response depends on tissue and oncogenic context; cell/ECM organization can carry distributed consequences. It does not establish an RNA-to-H&E forward law for patient tissue. |
| BIO-SVCA-2019, Arnol et al., *Modeling Cell-Cell Interactions from Spatial Molecular Data with Spatial Variance Component Analysis*, Cell Reports, DOI 10.1016/j.celrep.2019.08.077. [Primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899515/) | Primary search-rendered abstract, Introduction and STAR Methods model overview/nomenclature; direct PMC open challenged. Detailed covariance derivation/code not read. | Distinguish intrinsic, neighbor and environmental variation; source itself includes co-occurrence among possible interaction explanations. Do not infer causality from covariance components. |
| MATH-STUART-2010, *Inverse problems: A Bayesian perspective*, DOI 10.1017/S0962492910000061. [Original paper](https://web.stanford.edu/class/ee378a/REFS/stuart.pdf) | Section 2.2 and beginning 2.3, printed pp457-462/PDF pp7-12, equations 2.1-2.13 and Examples 2.1-2.2; introductory context. Not entire 110-page PDF/proofs. | Regularized inverse, posterior/MAP distinction and unresolved directions motivate (4)-(5) and C1/C2. No Bayesian theorem transfers without its assumed likelihood/prior. |
| MATH-ADLER-2018, Adler and Oktem, *Learned Primal-Dual Reconstruction*, arXiv:1707.06474 / DOI 10.1109/TMI.2018.2799231. [Original](https://arxiv.org/html/1707.06474) | Sections I-A/B, II, III-A-D and IV-B equations/algorithms/training gradient; selected evaluation setup only. Code and full results not audited. | Learn the whole inverse by target-space reconstruction error and use forward/adjoint operations. Their known physical CT operator is unlike our learned observational response; no CT efficacy is inherited. |
| COMP-XFUSE-CODE, official XFuse image model, commit c420abb013c02f44120205ac184c393c14dcd14d. [Pinned original code](https://raw.githubusercontent.com/ludvb/xfuse/c420abb013c02f44120205ac184c393c14dcd14d/xfuse/model/experiment/image.py), paper DOI 10.1038/s41587-021-01075-3 | Full 182-line image.py read: decoder, Gaussian image likelihood, image-only guide. Paper publisher open failed. Companion competition agent inspected additional ST code and author paper claim; those are delegated evidence, not self-read here. | Shared latent image/expression generation and H-only inference are prior art. Distinction must be the signed anchored response inverse and target-risk estimator, not merely a generative biological story. Code-paper exact version equivalence remains open. |
| COMP-PROGDIFF-2026, arXiv:2608.14330. [Primary](https://arxiv.org/abs/2608.14330v1) | Reused indexed original-method record `literature/cross_domain_20261016/st/source_registry.jsonl` entry XD-ST-PROGDIFF: pp3-9/formulas1-9 read in earlier task; not independently reopened here. | Programs and conditional generation are established foundations; basis use is not the claimed difference. |
| COMP-CURRENT-20261019, companion `mechanism_competition_v001.md/json` | Live messages identify primary-verified GHIST, GC-MoE, SciSt, ST-Net, sCellST and XFuse distinctions. Exact companion final pins are owned by that agent/root, not fabricated here. | These are required strong comparisons. No unsupported claim that all earlier methods only regress independent genes or require query RNA. |

The current competition search is insufficient to claim the first inverse VirtualST method. In particular, XFuse prevents the broad claim that RNA-to-morphology modeling or image-only latent inversion is new. GHIST and GC-MoE prevent claiming cell types, neighborhood context or biological gene structure as new. The actual candidate distinction remains an experimentally testable computational restriction, which may be a useful improvement to familiar inference foundations.

## 14. Assumption-to-evidence and completion receipt

| Stable ID | Status | Proposition and consequence |
|---|---|---|
| A-NATIVE | Target definition | Count means are assay/support/selection conditioned; hidden capture scale is averaged, not recovered. |
| A-RESPONSE | New empirical hypothesis | Some native molecular contrast has a transferable signed multi-region morphology association after declared context. Failure defeats the inverse mechanism. |
| A-SPATIAL | Required input contract | Valid H-only global geometry and complete context exist. Current PM1 positions do not establish this. |
| A-AXES | Modeling restriction | B rank-K axes capture useful correction directions; d remains full gene. Rank deficiency can lose useful state variation. |
| A-NUISANCE | Modeling restriction | Narrow nuisance profiling helps prediction; no deconfounding theorem. Collinearity can remove or preserve the wrong signal. |
| A-INVERSE | Derived algebra | Positive ridge gives a unique real-arithmetic solve and the stated residual bound; numerical implementation remains untested. |
| A-MEAN | Statistical target | Native raw risk trains a conditional-mean projection; neither exact mean recovery nor latent biological identification is established. |
| A-TRANSFER | Empirical unknown | Patient/source relationships and response geometry transport. B/C calibration does not establish it. |
| A-CLINICAL | Proposed use | Retrospective molecular-region triage can operate with H&E only; clinical utility and spatial accuracy are unmeasured. |

Only this MD and its companion JSON are written. No source, canonical file, common index, existing plan or other agent artifact is edited. No project scientific imports, AST/compile/tests, symbolic/numeric experiments, fits, scientific arrays, base weights, WSI/CUDA, server/credentials, installs, large downloads, Git mutations, external messages, new agents or chats occurred. Read-only Git status was used to identify existing dirty state. Primary web reading and registered internal coordination messages supplied evidence and challenges. System memory was used only for operating preferences, verified against live policy; it supplied no current scientific result.

Remaining root decisions concern integration of this mature candidate against the competition packet, not a new ordinary approval gate. Numerical source and a bounded grouped study remain future work, and final scientific mainline remains the user's. The central unresolved scientific question is whether the constrained signed response inverse earns native prediction/transfer benefit over equally informed direct contextual learning.

ALLSTOP: this two-file construction scope is complete after the final metadata/hash receipt. No source writer or background process remains active in this scope.
