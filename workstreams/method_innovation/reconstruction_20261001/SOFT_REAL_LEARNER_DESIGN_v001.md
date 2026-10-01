# Finite semantic-gradient soft-reference learner v001

2026-10-01, `/root/virtualst_readonly`, gpt-6.1-sol/ultra requested; runtime identity separately unavailable. Design only, existing TR_SOFT_R1 lineage, second correctness package. No RNA/count outcomes, fitting, core/Git/cards or downloads. The new A–D measurement card was reported active without results; this design freezes before viewing them. Previous gradient/source files remain unchanged. Original V2 transport proposer and V1/REG reviewer overlap is disclosed; this is an independent learner specification, not scientifically independent hypothesis discovery.

## Choice and endpoint

Use fixed image costs and image-derived capacities, a convex ridge residual head, and four configurations. Do not train a metric/capacity network or differentiate through transport. This tests the finite inductive effect of globally coupled reference allocation against strong same-information estimators; the primitive is known semi-unbalanced entropic transport, not novel by itself.

Keep the frozen pathology-defined tumor-depth operator `a_p`, CD3D+TRAC numerator, source-catalog denominator and scale5000. Fraction `y_i=C_i/L_i`; primary truth is `beta_p=5000 a_p'y_p`. A common native field supplies every report. Seven geometric reports, H1 unavailable; E1's279 unanchored tumor sites remain audited. No operator/marker/threshold rescue. Method execution is conditional on the new A–D headroom gate and a separately frozen real-method card.

## Roles and preparation

Request eight adaptive HER2ST outer LOPO roles A,B,C,D,E,F,G,H. Fixed inner tuning recipient is respectively B,C,D,E,F,G,A,A. For outer p, inner fitting F contains six whole patients; outer refit F contains seven. H1 remains in fitting/reference roles when permitted and keeps its unavailable primary slot. Each model's fitting recipients use references `R=F minus recipient`; hence inner supervised recipients have five reference patients, outer supervised recipients six. Tuning recipient receives all six fitting references; outer held patient receives all seven. Exclude the recipient's entire source lineage from reference values/prototypes. There is no separate tiny R/L split. Cross-fitting is patient-based; all results remain adaptive development from one source.

Use existing frozen `work/m1_encoder_full_v001` Kaiko768 embeddings and exact native IDs. No extraction/fine-tuning. Pretraining overlap is unknown. Fit patient-equal embedding centering/covariance on F images only; take six leading PCs, deterministic sign by largest absolute loading, divide by fitting PC SD, clip scores to[-6,6]. Reject insufficient positive-rank PCs. All arms use these transformations. Local descriptor `phi` has ten entries: six PCs, normalized tumor depth, anchored-tumor flag, invasive-tumor flag, connective-tissue flag. Undefined depth is0 plus flag0; neither creates a primary query weight. Global `g` has six entries: mean PC1/PC2, tumor/stroma fractions, anchored-tumor fraction, mean depth over all native sites. Native area mass is uniform `mu_i=1/N`, never sequencing depth.

For each `(F,R)`, fit K4 prototypes from R H&E/count-ID support before numeric outcomes: patient-equal site weights; farthest-first initialization beginning at lexicographically first descriptor/ID; stable ties; exactly20 weighted Lloyd updates; lexicographic final center order. Empty/duplicate atoms reject the slot without changing K. Cost is `c_ik=||phi_i-prototype_k||^2/10`. Base capacity `b_k` is positive patient-balanced H&E cluster mass. Fixed global head is `nu_pk=softmax_k(log b_k-sum_i mu_i c_pik)`.

Reference values are fractions, not depth-pooled counts: on valid fitting-reference sites let `w_pi=1/(|R| n_valid,p)` and `r_k=sum_{cluster k} w_pi y_pi/sum_{cluster k} w_pi`. Every R patient must have valid native supervision; every atom needs positive valid weight. Only finite nonnegative integer counts, exact fixed headers and L>1 are eligible; invalid fitting values are recorded, never zero-filled or expression-filtered. Prototypes/b remain RNA-blind. Different catalog denominators and reference-range limitations persist. No evaluated RNA enters any bank, scale, feature or coupling.

## Coupling and finite learner

For tau(.5,2), kappa1 solve

`Pi*=argmin_{Pi1=mu,Pi>=0} <Pi,c>+tau KL(Pi||mu nu')+KL(Pi'1||nu)`.

Use the independently verified float64/log-domain primitive, maximum10000 sweeps, fresh returned q/residuals. Require row-relative residual<=1e-12, row-centered stationarity<=`1e-9(1+max|c|+tau+kappa)`, finite original objective/readout, and fresh convex Frank–Wolfe gap `sum_i mu_i(gbar_i-min_k gradJ_ik)` within the same absolute tolerance. Cap failure makes that slot unavailable. Finite-kappa column mismatch is a diagnostic, not failure. Hard transport has its separately checked equality-column solver.

Raw fraction field is `t_i=sum_k Pi_ik r_k/mu_i`. Save pure SOFT/ROW/HARD fields and their raw semantic reports for every evaluated configuration, without residual heads or extra fits. Shared residual basis is `psi_i=[1,phi_i,g,vec(phi_i g')]` (77 columns), with patient-equal H&E-only fitting standardization; constant columns use scale1. Fraction scale sigma is fitting-patient-equal native SD, floor1e-6. Predict `f_i=clip(t_i+sigma psi_i'w,0,1)`; report `5000 a'f`. This head can leave the raw reference convex range before clipping; do not attribute its extrapolation to transport.

Fit w before clipping by the strictly convex objective

`J(w)=mean_p mean_valid_i[(t_i+sigma psi_i'w-y_i)/sigma]^2 + mean_available-gradient_p[(a_p'(t+sigma psi'w-y))/(sigma||a_p||_2)]^2 + lambda||w||^2`.

Lambda(.01,1), all coefficients penalized. These two tau by two lambda choices are the entire four-config menu. Solve the weighted normal equations by Cholesky, recompute final objective and gradient; require `||Hw-h||inf/(1+||h||inf)<=1e-9`, finite outputs. There is no iterative candidate outer optimizer, no80-call default, and no implicit-gradient claim. Record raw/final fields, clipping fraction, objective and residual.

## Opponents and mean attribution

All arms receive identical images, geometry, reference preparation, global context, target/feature scales, fitting roles and four opportunities.

1. **Weighted row:** `W_ik=softmax(log nu_k-c_ik/tau)`, t=Wr, same residual fit. This is exact kappa0, not unweighted retrieval.
2. **Hard capacities:** same cost/nu/tau, q=nu, same residual fit.
3. **Independent bounded nu-mean diagnostic:** scalar projection `t_i=clip((Wr)_i+d,min r,max r)`, unique mean condition `mu't=nu'r`;100 bisections, mean residual<=1e-12; same residual head. This attribution diagnostic is independent of soft q but is not a substantive primary opponent.
4. **Learned global-bias row:** `W_ik=softmax(log nu_k-c_ik/tau+b_pk)`. Let atom descriptor v have ten prototype entries divided by6 and `(r_k-mean_y_F)/sigma` clipped to[-6,6] then divided by6. Define g_scaled by dividing only mean PC1/PC2 by6; append1. Set `b_pk=v_k'B[1;g_scaled]`, B11x7, bounds[-2,2]. Fit B and the same residual w to the actual J plus `lambda||B||²`, using variable projection: solve w exactly at each B, then use analytic envelope gradient. For bias derivative, `dt_i/db_k=W_ik(r_k-t_i)`; chain through v/g and both site/report losses. This rival never reads candidate Pi/q. CPU float64 L-BFGS-B, zero B start, maxiter1000/maxfun2000/maxls20/ftol1e-12/gtol1e-6; count every objective/gradient call. Recompute final w/objective and projected-gradient residual `||B-clip(B-gradJ,-2,2)||inf<=1e-6`. Acceptance establishes stationarity, not global nonconvex optimality. Failure remains visible and prevents claiming victory over this strong rival.
5. **Reference-context field:** `f=clip(Wr+sigma psi_ref'w,0,1)`, with `psi_ref=[psi_i, W_i1 r_1,...,W_i4 r_4]` (81 columns), row retrieval only, same native/report objective and tau/lambda menu. Its free head is a strong full-context alternative.
6. **Direct semantic report:** ridge fraction slope with row-report offset `a'Wr`, basis `[a'psi,a'(W diag(r)),g,nu'r,min r,max r]` (90 columns), only available fitting-patient reports, lambda as above. Fit `mean_p[((a'Wr+sigma h_p'theta-a'y)/sigma)^2]+lambda||theta||²`, unique penalized solution and gradient check. At deployment clip the fraction slope to `[sum negative a,sum positive a]`, then multiply5000. It is a fixed semantic-query adaptation, without a common-field promise.

Also fit the **candidate-dependent q-mean row ablation** with mean target `q_soft'r`, using the same bounded projection/residual head. It is not an independent competitor; each required soft solve is charged/shared explicitly. A row softmax with the candidate's self-consistent column bias is an identity check, not another fit or rival.

Crucially `a'1=0`: an unclipped constant mean correction to nu'r or q'r changes neither raw gradient. Emit these two no-fit constant-correction null diagnostics. Bounded projection may change the gradient through clipping; report that fraction and retain unbounded raw-gradient identity. Downstream residual refitting can change the complete learner, so this identity alone does not establish equivalence of final fitted pipelines. Neither constant-correction identity is an efficacy opponent.

## Counted budget and decision

Each arm has eight outer tasks ×(four inner fits + one selected outer refit)=**40 supervised fits**. Candidate plus five primary rivals =240; bounded nu diagnostic adds40 and dependent q ablation40, total cap320. No H1 outcome is invented; all eight requested slots remain. At most120 `(F,R,recipient)` preparations and240 soft plus240 hard solves (two tau values, lambda-independent reuse); q ablation shares tagged soft work and cannot claim solver-free cost. Bias cap is40×2000 calls; ridge fits use one normal-equation solve each. Coupling/head/feature/reference work counts together.

Proposed whole-card ceilings, requiring a prior deterministic resource fixture: wall1800s, CPU1200s, RSS2GiB, output32MiB, one invocation, no restart/extra configuration. Numerical failure/cap exhaustion gives unavailable slots. Any nonconverged global-bias slot makes the scientific comparison UNCERTAIN_OPTIMIZATION, blocks positive efficacy advancement, and retains every adverse/unavailable slot and available descriptive loss. Select each arm by its fixed inner recipient's observed slope squared error, ties by menu order; retain all configs/roles/failures. No outcome-dependent fold change. This is a cheap real falsification after measurement and primitive entry, not another artificial teacher campaign or confirmation claim.

Sources/depth: full current mandate160lines and PLAN4.53/94lines; STATE/DECISIONS D117 and live HEAD/status reconciled. Entire SOFT_TRANSPORT_NUMERICAL_SPEC_v001 and encoder source read; primary Chizat scaling attribution is reused from that source record, no new paper/full-primary read claimed. Frozen REG_FEEDBACK_REAL_CONTRACT_v001 supplies prior personally read HER2ST XML sections/HPA classification/author annotation provenance and rights. Pinned GitHub per-file rights/Zenodo identity remain unresolved; authorized private local work only. JSON binds exact configurations, roles, hashes and exposure. No scientific results were viewed in this task.
