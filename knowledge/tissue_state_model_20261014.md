# Image-conditioned tissue-state inference

2026-10-14, revision0.7source component. Two real adaptive comparisons found no unique useful implicit-solver increment. Current construction learns native-score/image-predictable residual directions around an independently frozen nonlinear image base (Section4.4). The0.6response controls remain implemented comparisons;0.5unfitted source and0.4negative are preserved. The0.7component is not yet integrated or fit on real data. User retains finalscientificmainline; publicpaireddata/rentedcompute/no newmeasurement remain the setting.

Sections1-4.3 retain the count-operator lineage and its original rationale; Section4.4, PLAN and current result manifests govern the active score-residual frontier.

## 1. Problem and choice

**Primary problem: native-support expression prediction accuracy under limited paired patients.** Learn coordinated spatial molecular variation from image-visible tissue structure without collapsing every gene into an independently fitted response or a fixed RNA reconstruction basis. Predict conditional captured-count means at the assay's measured support. Computational precision is a secondary algorithmic capability. Effective cellular resolution and realized assay-cost reduction are later claim-dependent questions.

The motivating evidence has three levels. External benchmarks identify transfer/heterogeneous preprocessing difficulties; this does not prove every current model fails. The project's historical D145 and RelativeV2 runs show specific adaptive development failures, not field-wide defects or a result for this proposal. Primary methods below establish that spatial graphs, gene priors, program-space prediction and equilibrium solvers already exist. Our hypothesis is that **learning an image-conditioned nonlinear tissue-state operator directly through native count observations** improves sample-efficient spatial mean prediction relative to matched direct, graph and ordinary equilibrium models. That hypothesis remains open.

CellOracle illustrates a valuable change in computational object: network-constrained state response. Here the computational object is a joint image-conditioned tissue state, not an inferred physical knockout. RNA regulatory/motif resources can guide training-fold parameter structure; observational H&E does not identify causal edges or hidden true TF activities.

## 2. Nearest treatments and proposed difference

| Treatment | Existing contribution relevant here | Concrete difference to construct |
|---|---|---|
| CellOracle | Context-specific network inference and propagated expression shifts | H&E-only deployed state solver; train through native observed means, not perturbation truth |
| STAG / HistoGPA / HESpotEx | Spatial/higher-order relations, context-dependent priors or graph decoding | A nonlinear joint root problem whose state, observation and solver are learned together |
| GHIST+ | Heterogeneous-panel mask-aware gene-conditioned imputation and tissue-state prototypes; selected primary/code refinement in the D160 package | Panel masks or state prototypes alone are occupied; compare continuous observation-tied moment inference with its actual imputer |
| Program-space diffusion, arXiv2608.14330 | Training-fold cNMF activations, fixed linear reconstruction, conditional diffusion | Joint nonlinear count-space estimator; no fixed NNLS teacher coordinates or mandatory sampling chain |
| Morpho-FM | Transcriptomic prior count decoder; selected Methods/code now recorded in coverage_expansion_20261014/vst_methods.md | Compare captured-mean versus relative-rate output under its actual exposure contract |
| DEQ / MON / MIGNN | Implicit differentiation, unique equilibria, monotone/skew parameterizations and graph splitting | Foundations and mandatory direct-transfer controls; our task-specific operator and query algorithm must earn their benefit |
| D157 response kernel | Proper mean fitting with transferable spatial-response geometry | Retained simpler candidate/control; the new state model does not inherit its estimator or old gates |

The contribution may be a substantially improved existing route. A graph or equilibrium model is eligible when its concrete correction solves a consequential task problem; an unprecedented model class is unnecessary. The proposed correction here is the **observation-tied count-moment tissue operator and its shared forward/adjoint algorithm** (Section 4.1); gene-query numerical stopping is an optional secondary contribution. Compare with ordinary MON/MIGNN using the same information to learn whether the correction is useful. A general network can approximate the same input-output map; finite-data sharing, better learning or inference efficiency can still constitute innovation.

## 3. Inputs and estimand

For a section p, H contains lawful histology embeddings, positions, physical support metadata and image-derived context c_p. The support nodes are the native measured units; there are N_p nodes. Deployment may jointly use the complete H&E section (declared transductive image context). It receives no target RNA, target RNA library size, RNA-derived compartment or fitted target adaptation.

For fixed assay a and gene g, target m_ig(H,a)=E[Y_ig | H,a], in captured-count units. This includes image-unpredictable capture variability; absolute molecule abundance is not identified. An exposure offset is allowed only if independently known at deployment. Otherwise absorb assay/context into the mean; never use observed target library totals as hidden offsets.

q_g is a fixed-universe gene descriptor derived from lawful public annotations or training-only RNA. A missing measured gene is missing supervision, not a zero count. First implementation uses one audited assay/cohort and one fixed panel. Different assays require a new observation adapter; no universal scale equivalence is assumed. New unseen-gene transfer is a separate question, not automatically granted by q_g.

## 4. A constructive nonlinear operator

Let z=(z_1,...,z_N), z_i in R^K, be compact predictive molecular coordinates. K is a design variable, not the number of true cell states. Define

\[
F_H(z)=\nabla_z\Phi_H(z)+S_Hz-b_H=0,\qquad S_H^T=-S_H,
\]
\[
\Phi_H(z)=\frac{\mu}{2}\|z\|^2+
\sum_{i,k}v_{ik}(H)\,\mathrm{softplus}(a_{ik}(H)^Tz_i+c_{ik}(H))
+\frac12\sum_{(i,j)\in E_H}w_{ij}(H)\|B_{ij}(H)(z_i-z_j)\|^2.
\]

mu>0, v>=0 and w>=0. Their image-conditioned networks are bounded. E_H is a fixed image/physical-neighbour graph for a given section. S_H uses sparse block pairs S_ji=-S_ij^T and skew local blocks. Crucially S, E, v, a, B and b depend on H, not on the current z; unrestricted state-dependent gates would invalidate the stated guarantee. Spatial w can approach zero at tissue boundaries. Molecular coefficients can use gene-program annotations as priors without interpreting learned edges causally.

The convex nonlinear local term permits state-dependent responses; spatial coupling exchanges evidence across compatible regions; the skew term permits nonsymmetric responses without losing strong monotonicity. All three are learned from the observed task. Skew structure is established mathematics, not an invention here. With all nonlinear terms removed and H-independent linear couplings, z*=M^-1 b(H) can be absorbed into an ordinary readout. Preserve that exact linear reduction as a control.

**First concrete molecular parameterization.** Form K anchored program descriptors and gene loadings q_g from a lawful fixed public annotation or training-patient RNA only. A prior program relation k-to-l gives a sparse direction a^0_e=e_k-s_e e_l, where s_e is a recorded prior sign; the relation is a compatibility prior, not an inferred intervention effect. Parameterize a_ie(H)=d_ie(H) a^0_e plus a norm-bounded low-rank correction, with bounded d; v_ie and c_ie control the strength and preferred activation region. Decode with u(q_g,H_i)=q_g plus a norm-bounded shared adapter after matching dimensions. Learn forcing, compatibility and these limited adapters through the count objective instead of supervising z with frozen NNLS coordinates. Use the identical q/prior information in the direct and ordinary MIGNN controls. The sign of a compatibility row does not identify a causal edge, and unrestricted rotation/adapters would remove the anchored interpretation. The first study can limit its claim to predictive coordinates.

Decode each gene using
\[
\eta_{ig}=u_\theta(q_g,H_i)^T z_i^*+\beta_\theta(q_g,c_p,a),\qquad \widehat m_{ig}=\exp(\eta_{ig}).
\]

u and beta do not depend on which other genes are requested. The same converged state serves any subset of the fixed universe. Query-dependent early stopping approximates this common state; a cached result keeps its model, tolerance and residual identity. The exponential nonlinear decoder avoids a fixed nonnegative linear expression cone, but the low-dimensional log representation can still be restrictive. A matched direct gene-query head exposes that limitation.


### 4.1 Observation-tied count geometry: uncentered construction ancestry

The generic operator above leaves its local geometry arbitrary. Tie that geometry to the **same gene decoder that produces the outputs**, rather than attaching a count loss to an otherwise unrelated latent solver. Fix a small canonical anchor-gene set A from training/prior information, independently of query requests and scored counts. For every node define eta_ig=u_ig(H)^Tz_i+beta_ig(H) and
\[
\Phi_H^{count}(z)=\frac\mu2\|z\|^2+
\sum_i\sum_{g\in A}\alpha_g\exp(\eta_{ig})+
\frac12\sum_{(i,j)\in E_H}w_{ij}\|B_{ij}(z_i-z_j)\|^2,
\]
\[
F_{H,i}^{count}(z)=\mu z_i+
\sum_{g\in A}\alpha_g u_{ig}\widehat m_{ig}(z_i)
+(L_Bz)_i+(S_Hz)_i-b_i(H)=0.
\]

alpha_g>=0 is fixed independently of the scored support Y. b(H) is a learned image forcing in program-moment coordinates, not an observed target-RNA moment or pseudo-label teacher. The deployed operator has no measured RNA. The training objective in Section 5 differentiates through both appearances of u/beta (inside F and inside the decoder). A query reads the same frozen state, whether its gene belongs to A or not. Anchors determine model geometry; changing them changes the model, not merely solver accuracy. Fit and record them before evaluation.

For the first implementation set b_i=W_b h_i+V_b c_p+t, a compact shared drive on the fixed image embedding and image-only section context. Use gene/assay intercepts plus a bounded low-rank context term for beta; there is no independent full-expression bypass. Start u from anchored descriptors with the bounded shared correction above. Compare an explicit head using the same encoder/prior and a matched parameter budget. If b were unrestricted, the bijective count-moment map could encode any z(H) by b(H)=T_H(z(H)); this exact reparameterization explains why useful gain must come from sharing, finite capacity, learning or computation. It does not disqualify the method or require a new representable function class.

Now the local Jacobian contains
\[
I_i(z)=\sum_{g\in A}\alpha_g\widehat m_{ig}(z_i)u_{ig}u_{ig}^T,
\qquad J_F=\mu I+\operatorname{blockdiag}(I_i)+L_B+S_H.
\]

This is the count log-partition/Fisher curvature of the chosen mean parameterization, used as an inference mechanism. It is not a claim of a true Poisson sampling law. The learned operator reconciles image program forcing, count-compatible gene responses and spatial context. Continuous state adjustment avoids an obligatory frozen NNLS coordinate target or prototype reconstruction; it may still be biased if the prior/anchors are poor. Native count loss alone, or the word Fisher alone, is not the contribution.

**Algorithmic increment to implement:** maintain the same count moment operator for all queries; use the local SPD blocks P_i=mu I+I_i+diag_i(L_B) as a block preconditioner for matrix-free forward Newton-GMRES and its transposed adjoint. Update these blocks from the current decoded anchor means. A diagonal/low-rank spatial B keeps edge work sparse. Compare with generic MON/MIGNN, an untied softplus state operator, and a count-trained direct head under the same prior information. This separates an observation-tied solver from a generic equilibrium transfer or just a better loss.

For S=0 this is conditional convex-dual moment inversion: z*=grad(Phi_count^*)(b). Fenchel conjugacy, exponential-family moment maps and Fisher curvature are established foundations. With S!=0 it is a strongly monotone equation, generally not the minimizer of Phi_count-b^Tz. Any Fenchel-Young interpretation therefore applies to the S=0 branch, not automatically to the skew branch. We retain the proper observed-count mean loss for both branches; a moment-coordinate loss by itself need not preserve all gene means. The scientific claim is a useful task-specific model/inference construction, not a new general convex-duality theory.

**Computable local bounds for this exponential variant.** A global finite L over all R^(NK) is unavailable. At initialization z0, rho0=||F(z0)||/mu bounds the root distance. Choose a fixed ball B centered at z0 with radius R0>rho0. Over B, each anchor rate is bounded by exp(eta_ig(z0)+||u_ig||R0). These give finite conservative
\[
L_B^{op}\le\mu+\|L_B\|+\|S\|+
\sum_{i,g\in A}\alpha_g e^{\eta_{ig}(z0)+\|u_{ig}\|R0}\|u_{ig}\|^2,
\]
and M_B <= sum(alpha_g exp(eta_ig(z0)+||u_ig||R0)||u_ig||^3).
Use projected safe steps onto B with 0<tau<2mu/(L_B^op)^2 as the conservative reference; the root is inside B. Guard accelerated trial iterates with that same domain or recompute valid bounds. These constants can be extremely loose: their finiteness proves a reference path, not practical speed. For selected-query Taylor bounds one may use the tighter ball centered at z_hat with radius ||F(z_hat)||/mu, which contains z*. Replace the earlier softplus L/M constants by these exponential bounds. The universal residual/mu bound and the implicit gradient remain valid.

With |A|=M fixed, anchor inference costs depend on NMK and sparse state operations rather than iterating over all requested G genes. Building full local K-by-K curvature can cost O(NMK^2); record it or use low-rank products. Full output decoding/export still costs O(NGK). Choose M/K from a finite implementation budget, not from an invented speed result. Query refinement is optional; the central increment is observation-tied state inference.

Primary derivation ancestry: JMLR2020 Fenchel-Young losses, selected Def1/2 and Sec2.3/3.2; classical exponential-family/Bregman correspondence. Current source evidence and access limits are in literature/coverage_expansion_20261014/root_theory.md. GHIST+ coverage removes masks/state alone from the novelty rationale. The next method read must check whether any closest implementation already realizes this same tied moment operator.

### 4.2 Baseline-centered count response: implemented revision 0.3

Use the same decoder and canonical anchors, but learn a compact drive d(H) for departures from the image-only baseline lambda0=exp(beta):

\[
F(z)=\mu z+Q^T[\alpha\odot(\exp(\beta+Qz)-\exp(\beta))]+L_Hz+S_Hz-d(H)=0.
\]

The potential contains the centered exponential remainder sum(alpha*exp(beta)*(exp(Qz)-1-Qz)). Therefore zero drive gives exactly zero state and baseline outputs. The same count Fisher curvature and strong-monotonicity bound apply. Algebraically b_total=d+Q^T(alpha*exp(beta)) recovers Section4.1. Under a restricted affine drive this is an intentional structured refinement, not equality of the restricted model families. Both baseline and current decoder terms participate in the implicit gradient. Derivation and established ancestry: knowledge/count_solver_construction_20261014.md.

Executable slice: src/virtualst/{solver,observation,model,data}.py. The first parameterization uses shared anchored loadings with an element-bounded adapter; a bounded low-rank section-context intercept; a compact affine drive on local, section and one-hop image features; diagonal spatial edge blocks with symmetric nonnegative H-only conductance; and exact local skew blocks. The shared gene-loading choice is a first implementation, not the full image-conditioned loading family. Direct and nonlinear explicit controls receive the same image/context/graph inputs and count decoder. Parameter counts are reported rather than falsely asserted equal; capacity/tuning matching is a finite-run task.

The solver uses matrix-free restarted right-preconditioned GMRES, local SPD Cholesky blocks, damped Newton and an actual residual-merit Armijo derivative. A useful fallback is delta=-F: with J=mu*I+count_curvature+L+S, r^T J r>=mu*||r||^2, so -r is always a descent direction for ||F||^2/2 under this construction. This avoids computing an unusably large global exponential Lipschitz constant. Finite work exhaustion still raises an explicit failure. The transpose solve independently applies J^T P^-1; it is not the transpose of J P^-1. First-order implicit differentiation includes every coefficient appearance. No whole-tissue dense Jacobian or per-output adjoint is formed.

Stable centered differences use exp(max(beta+t,beta))*t*phi(abs(t)), phi(s)=-expm1(-s)/s and phi(0)=1, multiplying t*phi before the exponential. This retains the derivative at zero and avoids 0*infinity in extreme separated baseline/response examples. Nonfinite norms/tolerances, invalid skew and failed adjoints fail visibly. These numerical safeguards do not clip the count model. Prediction diagnostics retain the actual forward and backward residuals, numerical bounds and solver options.

infer(image_case) computes one canonical state; query(inferred, genes) reads arbitrary unique subsets/reorderings of the fixed universe without another solve. Cached states bind the model instance, ordinary parameter/buffer versions and solver options. Changed models invalidate the cache. Independent repeated numerical solves are compared within their residual tolerance, not bitwise. Saved state checks include observation/gene identities, prior/scaler ancestry and current solver configuration.

Local constructed verification: 26 checks pass (18 operator/model +8 adapter/persistence), including independent tiny Jacobians, nonlinear implicit finite differences, linear reduction, no-edge backward, stable centering, nonfinite failure, right-preconditioned transpose, -F fallback, common queries and missing-versus-zero supervision. experiments/COUNT_OPERATOR_20261014/behavior_checks_final.txt is executable evidence; manifests/count_operator_implementation_20261014.json binds sources. These establish numerical behavior, not a fitted gain. Float64 CPU is exercised; production GPU throughput, whole-section memory and full training behavior remain unmeasured.

Historical0.3checkpoint: the first recovered real adapter contract was knowledge/native_count_contract_20261014.md/.json: author-retained HER2ST count catalogue and already cached image embeddings. Exact raw/feature hashes, source groups and six missing count-row joins are recorded without decoding real numeric arrays. Preserve published zeros and mask unavailable rows/genes; no observed-library offset or new RNA QC. The release's filtering limits the target to retained catalogue/support. Those quantities were prospective at0.3; D165subsequently froze and executed them. This remains adaptive development, not independent confirmation.

### 4.3 Anchored nonlinear-base residual:0.5prototype and0.6comparison

The completed0.4comparison in experiments/COUNT_DEVELOPMENT_20261014/summary_v001.json reports primary deviance0.840179 for count-tied state versus0.737185 for nonlinear explicit neighborhoodMLP, at4.70xMLPfit time. Constant wins both squared-error secondary outcomes. This result motivates preserving the nonlinear image path while learning a smaller observation-tied correction; it does not prove the cause or exclude improved known routes. Exact executed0.4model is archived; current source is later0.5.

Let a(H)=f_MLP(H) be the image-only predictive base, eta0_ig=beta_ig+q_g^T a_i and lambda0=exp(eta0). Fix fitting-only alpha and canonical anchors. Solve

`F(delta)=mu*delta+Q_A^T[alpha*(exp(eta0_A+Q_A*delta)-exp(eta0_A))]+L_H*delta+S_H*delta-d_psi(H)=0`.

Read `eta_ig=beta_ig+q_g^T(a_i+delta_i)`. The compact residual drive is a zero-initialized linear map from [a_i, section_mean(a), neighbor_mean(a)] to K, followed by the fixed training-prior drive transform; K8requires200additional drive parameters. Spatial/skew terms act on delta. Base predictions can be nonconstant; zero-map residual drive gives delta0 exactly and preserves the initial base-gradient path. Merely d(H)=0 at one input is insufficient for the gradient identity. The first-order implicit adjoint remains necessary to train the zero residual drive. Learned corrections have no held-out no-harm guarantee.

The existing centered kernel receives eta0_A as its offset, with full gradient dependency on base/Q; neither baseline exponential is detached. Its Jacobian retains `mu I+Q_A^T diag(alpha*lambda_A)Q_A+L+S`. This is a parameterization/learning repair within the established monotone route, not a new monotonicity theorem or proof of predictive benefit. Algebraically it supplies the old uncentered map with forcing G_beta(a)+d and solves in residual coordinates. Details/gradient derivation/controls: knowledge/count_residual_repair_20261014.md.

Current source family='residual_state', with anchor_to_direct() for compatible nonlinear base/scaler/decoder inheritance. QueryState stores total a+delta; infer materializes only N-by-anchor base offsets and retains compact state plus an expanded intercept view. Gene requests decode only their requested outputs. No full N-by-G base prediction is needed before queries. Same fixed-assay/mask/prior/query information contract persists.

Three constructed tests verify exact nonconstant-base preservation, initial base-gradient identity/trainable residual head, and nonzero residual-drive finite differences/shared queries.52distinct suite checks passed before the final compact-query refinement; the3affected checks passed afterward. Nonzero base/Q chain correctness is also statically derived; the finite-difference test exercises residual bias, not every parameter. Source pins/logs: manifests/count_development_20261014.json. No0.5real fit.

Next construct cheaper `delta_exp=d/mu` and local Fisher-block `delta_tan=P_i(0)^(-1)d_i` controls using an identical nonlinear base and residual drive. The block tangent omits off-node/skew transport. A future new finite design must match residual training opportunity and include base cost. The current development runner only executes0.4arms; no0.5efficacy comparison exists. Frozen old adverse evidence remains in place.

### 4.4 Native-score residual coordinates: source-only0.7component

The completed0.6comparison gives primarybase0.737185/explicit0.734449/localFisherblock0.734314/implicit0.734671. Both squared-error aggregates worsen after every residual; implicit costs more without a uniqueincrement. The base remainedexact;20fields precededtruth. The0.6localcount nonlinearity was weak in its actual operatingregime. Preserve this evidence and stop expanding that benchmark; it does not prove a field-wide failure or the cause of source transfer. Exact result: knowledge/residual_development_result_20261014.md.

Change the learned object: use the native score and baseline curvature to learn image-predictable correction directions, rather than retaining log-count-variance coordinates. Freeze eta0(H), let mu0=exp(eta0) and t_ig=phi_i^T U v_g. Fit the local objective

`J(U,V)=sum w*m*[0.5*mu0*t²-(Y-mu0)*t]+ridge*(||U||²+||V||²)/2`.

Each source has equalmass, each section within source has equalmass, then observed nativecells withinsection haveequalweight. Missingcells remain excluded; storedzeros are active. For fixedV, precompute A_g=Phi.T diag(w*m*mu0_g)Phi and b_g=Phi.T(w*m*(Y_g-mu0_g)). Solve

`[sum_g kron(v_g v_g.T,A_g)+ridgeI]vec_col(U)=sum_g v_g tensor b_g`,

then update eachgene by `(U.T A_g U+ridgeI)v_g=U.T b_g`. Recover U with `solution.reshape(K,P).T`. Ustarts0, Vnonzero; usefixedsteps, explicitpositive ridge, finite/SPD failures. This avoids divisionbytinymeans and N*G*PK*PK tensors. P24/K8means a192normal system and8-by-8gene systems; these are dimensions, not measured realfitcost.

The implemented fit_score_residual_prior accepts only supplied fittingcases/phi/frozenbaseoutputs/initialV, returns U,V, logcorrectionpredict(phi), exactgene/assay/support/base/fittingancestry and blockobjectivehistory. It performs noI/O/featureselection/whitening/tuning/nonlinearroot.5constructed checks include independentdenseobserved-cellQR reference, exactcolumnorder, conditionalobjective descent, observedzero/missingNaN, source/section/cellweighting/replication and failures. Current source/tests are pinned in manifests/residual_development_20261014.json. No0.7realfit.

Keep the output `eta=eta0+phi U V_res.T`. OriginalQ_base/a/intercepts/scaler defineeta0 independently. Replacing the current sharedbase descriptors withV_res generallychangeseta0 and breaksbasepreservation. A future completeestimator must own separatequeryreadouts and purefittedstatepersistence. Initially retain the same lawfulimage-onlyresidualinputs to isolatecoordinatelearning; declarefitting-onlyfeature/ridge/init/rank/steps/damping/native-lossrefinement choices before any numericalprojectfit. Localquadraticblockdescent does not imply actualcountscore/heldoutimprovement; positiveconditionalridge does not make thebilinearfactorproblem globallyconvex.

This is a Newton/reduced-rank improvement of knownroutes, not a newgeneraltheorem. Strong reference is the samebase plus directnative-count lowrankresidual; implicitgeometry stays optional and mustearnitscost. Primaryancestry/selectedreading: knowledge/residual_theory_transfer_20261014.md. M2ORTsuggests a separateimage-informationcomplement; tangentmatchedcountgain changesresponsegeometry. Retainthosealternatives withoutsilentlycombiningthem in thiscompletedresult.

## 5. Native-count learning and differentiation

Fit by patient-balanced, observed-panel mean score
\[
\mathcal L(\theta)=\sum_p\omega_p\sum_{(i,g)\in\Omega_p}\rho_{ig}
\{\exp(\eta_{ig})-Y_{ig}\eta_{ig}\}+\lambda R(\theta).
\]

Gene inclusion/weights are fixed independently of the scored support counts, or fitted on separate training patients. Conditional on lawful H and the declared missingness contract, this score targets the conditional mean even under overdispersion/dependence; it does not establish a Poisson data-generating law. A panel selected using the scored outcome changes that target. Finite capacity/regularization can still bias predictions. First implementation does not add a second teacher loss or post-hoc calibration that changes the fitted target.

Retain zero-count native units passing H-only or independently defined QC. A source method that removes bins using their current total count targets the retained-bin distribution; that can be an appropriate declared task, but differs from the all-admissible-bin mean. For identical H and Y equally likely 0 or2, retaining only Y>0 shifts the squared/proper-mean optimum from1 to2. This exact selection example motivates a concrete improvement of existing pipelines: preserve the requested target through observation-aware fitting and the tied operator. It is not a measured failure of a paper. If a public release already removed bins, record that sampling limit; absent units cannot be recreated by changing the loss. The D160 source note checks Pixel2Gene's actual selection and Morpho-FM's fitting/inference exposure difference.

Learn end to end through the solved state. If J=partial_z F_H(z*), solve J^T v=partial_z L. Then
\[
\nabla_\theta L=(\partial_\theta L)_{z\ fixed}-v^T\partial_\theta F_H(z^*).
\]

Use matrix-free JVP/VJP and a nonsymmetric adjoint solver. Ordinary conjugate gradient is not justified for general J with S!=0. Encoder, prior fitting, hyperparameters and every learned transform stay inside patient/source training roles. External prior augmentation requires a same-prior direct control; it is not an unexplained advantage for the new estimator.

## 6. Solver with useful numerical precision

For fixed H, Hessian(Phi)>=mu I. Thus <F(z)-F(t),z-t> >= mu||z-t||^2. Continuity and finite-dimensional coercivity give a unique root. This is a standard monotone-operator consequence. For residual r=F(z_hat),
\[
\|z_{hat}-z^*\|\le\|r\|/\mu.
\]

For a fixed affine log-gene query eta=a^Tz+beta, the numerical log error is <=||a||||r||/mu. The relative count error between approximate and exact-model outputs is <=exp(bound)-1. It bounds solver approximation only, never biological prediction error.

For the original globally Lipschitz softplus family, a safe reference iteration is z_next=z-tau F(z), with 0<tau<2mu/L_H^2 and a certified finite Lipschitz bound L_H. One valid conservative bound is mu + one quarter of sum(v||a||^2) + ||L_B|| + ||S||, where L_B is the spatial quadratic Hessian. Large skew can make this iteration slow. Use it as a correctness/control solver, not as a speed claim.

The proposed practical path is matrix-free damped Newton-GMRES, initialized by an H-only warm start. For Jd approximately -r, require ||Jd+r||<=xi||r|| with xi<1 and backtrack on ||F||^2. The direction then has negative residual-squared directional derivative. Log actual forward/adjoint residuals and work; fall back to the safe step on failed descent. Warm starts may change cost, not the intended root. Stop on output tolerance or the finite work ceiling and explicitly mark the latter as unresolved approximation.

### Gene-query adjoint refinement

For a small set of selected affine log queries, approximately solve J_hat^T v=a and let d=a-J_hat^T v. If J is M_H-Lipschitz on the segment to z*, Taylor expansion plus the residual bound gives
\[
|a^T(z_{hat}-z^*)|\le |v^Tr|+
\|d\|\|r\|/\mu+
\frac{M_H\|v\|}{2\mu^2}\|r\|^2.
\]

For the original softplus family, a conservative global M_H is one quarter of sum(v_ik||a_ik||^3); the quadratic and skew terms contribute no second derivative to F. Coefficients must be bounded and fixed given H. This derivation is an application of dual-weighted residual ideas, not a new general error theorem. It creates a concrete task algorithm: stop when the requested gene-output numerical tolerance is met, rather than requiring every hidden coordinate to reach the same tolerance. If trustworthy M/L bounds are unavailable, report an estimator, not a certificate.

Adjoint queries cost work. Use the cheap primal bound for full fields and the dual refinement only for a small requested query set; never launch N*G adjoint solves or claim free full-transcriptome certification. If refinement costs more than the forward work it saves, omit it. Primary accuracy research can continue without this secondary cost feature.

## 7. Training and deployment pseudocode

```text
FIT(training_cases, fixed_assay_panel, model_spec):
    fit allowed preprocessing / optional priors on training patients
    for scheduled training update:
        H, Y, observed_mask = one declared training section
        build bounded image-conditioned coefficients and sparse graph
        z, diagnostics = SOLVE(F_H, H_only_warm_start, training_tolerance, work_cap)
        compute native captured-mean score on observed_mask
        solve J_F(z)^T v = dLoss/dz to recorded adjoint tolerance
        update parameters using direct_gradient - v^T dF/dparameters
    save complete fitted state, gene/assay identities and fitting ancestry

PREDICT(model, image_case, gene_queries, tolerance, work_cap):
    build F_H from image_case and frozen model only
    z = H_only_warm_start
    repeat within work_cap:
        r = F_H(z)
        bound = primal_log_query_bound(r)
        optionally refine a small query set using adjoint residuals
        if all requested numerical bounds <= tolerance: break
        take damped Newton-GMRES step; safe residual step on failed descent
    decode requested captured means in fixed support/gene order
    persist predictions + approximation status BEFORE outcome evaluation
```

This pseudocode is an interface sketch. Cohort loading and the finite0.4runner now exist and have executed once;0.5residual controls/new run contract remain pending. No general workflow engine is needed.

## 8. Resource shape and smallest useful comparison

State storage is O(NK), plus image features, graph and model coefficients. It is independent of stored solver depth when implicit differentiation is used; it is not independent of tissue size. Dense K-by-K edge blocks would cost O(|E|K^2); use diagonal/low-rank blocks in the first implementation and account for their actual cost. Gene decoding/export still requires work proportional to the requested N*G output. Full-slide tiling with frozen boundaries changes the root: treat it as an approximation, not exact whole-section inference.

Start on an audited small public native-count cohort with precomputed lawful image features if available. Reused HER2ST remains adaptive development; fine CRC public assets are a candidate with substantial acquisition needs, not a compulsory first download. Exact data/panel/resource freeze follows final direction choice. No fresh assay, perturbation experiment or new reference sequencing is needed.

Build the direct query estimator and candidate first; then use one matched ordinary MIGNN/MON transfer to distinguish task-specific construction. Equal encoder, priors, count target, panel, data and tuning opportunity. The first discriminator asks whether the coupled operator lowers patient-level native-mean error/spatial response error at measured total compute. A one-step equal-capacity version, zero-spatial/zero-skew reductions and fixed-basis readout distinguish depth, context and prior explanations only where needed. No inherited ROW threshold, marker fraction or eight-group success gate applies.

If a direct head or ordinary MIGNN matches the candidate at lower cost, the extra solver has not earned its place. If only query stopping helps, report an inference-algorithm contribution separately. If count accuracy improves but biological fine-scale truth is absent, retain the native-support accuracy claim. These are finite decisions after construction; they do not delay writing the estimator behind an expansive validation campaign.

## 9. Recommendation versus alternatives

Prioritize the native-score residual construction in Section4.4 after the0.6mixed comparison. Preserve the useful nonlinear imagebase and learn the correction directions; an implicit solver is optional. D157 response geometry is the simpler fallback/control. Adaptive expression-risk fields remain the alternative if whole-pipeline compute becomes the primary bottleneck. Pure gene-graph addition, fixed program compression and a physical acquisition policy are not the present recommended core.

The original integration and first fixed discriminator are complete with no useful0.4tied increment. Immediate work is separate-offset estimator/persistence/finitelearning integration for the0.7component in Section4.4. Broad benchmarks, multi-assay expansion, virtual knockout and cellular-resolution claims come after a useful model exists.

Heterogeneous-panel training is the first planned capability extension: the same canonical state is supervised through different observed masks, rather than refitting a separate model/state definition for every panel. Begin with one audited panel to construct the estimator; add a declared missing-panel condition in the first small discriminator if the public data support it. Missingness depending on unobserved counts needs an explicit selection model. A gene never measured in any training source has no automatically identified gene-specific scale.

## Sources and reading scope

Primary sources: [CellOracle](https://doi.org/10.1038/s41586-022-05688-9), [STAG](https://doi.org/10.1016/j.media.2026.104206), [HistoGPA](https://arxiv.org/abs/2607.24364), [HESpotEx](https://doi.org/10.1038/s43588-026-00992-0), [program-space diffusion](https://arxiv.org/html/2608.14330v1), [MON](https://proceedings.neurips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf), [MIGNN](https://proceedings.mlr.press/v202/baker23a.html), [DWR author report](https://acdl.mit.edu/ACDLTR-11-1.pdf), [Morpho-FM abstract](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1.full). Selected source sections/code, access failures and licenses are in literature/skill_model_reset_20261014/. This is targeted research, not a complete novelty search or independent reproduction.


## 4.5 D169: complete full-image count learning supersedes the0.7integration queue

Use protocols/SOURCE_REGRET_OPERATOR_20261014.md and count_operator.py as the current
construction. A standalone source-balanced gene-mean offset plus a complete H-only
linear/context/Fourier dictionary replaces the compressed residual input restriction.
Exact masked count risk on a nuclear ball learns supervised image/gene directions
adaptively with spectral conditional gradients and true-curvature correction.
Source-relative entropic risk has native Fisher plus source-gradient covariance.
This complete fit/infer/query/save/load candidate is not merely a0.7initializer;
the earlier component/derivations stay valid as references.14newconstructedchecks
pass, no realfit/scientificgain established. Mean-risk same-map control is implemented.
Mass-shape remains separate, not stacked. Finalmainline remains user-reserved.


## 4.6 D170: molecular teaching is the current complete construction

The nextobject is a conditionalnativecount hidden tree with exact molecular
messages and source-cross-fitted complementarygene soft supervision. Source:
src/virtualst/molecular_{circuit,field}.py; contractPARADIGM_LEARNING_20261016.md.
This changes both learnedobject and learningtargets; ordinary H-only predictions
use priormarginals, never targetRNAposterior.11tinychecks, no realgainyet.0.8
spectrallearner remainsa meancomparison andall earlierfailure/sourceversions kept.
