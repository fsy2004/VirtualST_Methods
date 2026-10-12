# D147 exact method/control source specification

2026-10-02. FROZEN SOURCE SPECIFICATION ONLY; one conditionally retained conventional scalar image-weighted graph-TV transfer. No implementation, numerical certificate test, scientific release, efficacy finding, established denoising defect, new primitive or final mainline. Sole repository C:/Users/fsy/Desktop/VirtualST_Methods; sole core/source/card/Git owner 01a0f8b4-ad43-7ec2-b3fc-a6fc11a64087. Owned file:work/research_20261002/tv_exact_spec/METHOD_AND_CONTROLS_SPEC_v001.md. D100:gpt-6.1-sol/ultra requested;independent runtime identity unavailable;no fallback.

## 1. Authority and preserved meanings

Entire mandate/current PLAN4.83 were recovered separately, then AGENTS/STATE/D034/D100/D146/D147/protocol. Entire frozen D146 SUPPORT/critic/adoption byte pins match. D146 retained source-spec eligibility only. Conventionality alone is not rejection; ordinary identical weighted TV is this estimator, an alias/correctness obligation, never a strict-beat rival.

D145 is ONE EXIT0/no retry/37 accepted fits/all8 fields: V6 MSE .35252191113655723 versus strongROW .230062252932589, E1/F1/G2 wins and A1/B1/D1 harms. Exact aligned estimator/menu and66 unused slots are closed; three fresh controls NOT_COMPUTED_UNKNOWN. No denoising or cycle-cause finding. Original comparator-fault EXIT1/zero fits/103 closed, relativeV2 failed conjunction, guarded uncertainty and all18 meanings remain separate; no old allowance transfers.

Native y=(CD3D+TRAC)/entire published section-specific catalog total; preserve reportunits=5000*pair/total then y=reportunits/5000. Valid finite markers/total and total>1; invalid NaN. No transform/filter/imputation/support deletion. All8 fields; V6=A1/B1/D1/E1/F1/G2. C1 low-library/H1 missing operator leave required reports unavailable while F-valid sites may supervise. Evaluator alone applies beta=5000*a'clip(field,0,1).

Stability on high-conductance edges, removable prediction variation and image/molecular edge alignment are unproved. sigma is response variation, not noise SD; learned errors may be biased/correlated/signal-dependent. Generic noisy-observation TV guarantees do not establish this transfer.

## 2. Exact F-only preprocessing, base and roles

e_pi contains ordered full768 embeddings plus four frozen H&E metadata columns. For exact F role with P patients/complete ALL supports:

    mu_k=mean_p mean_ALL e_pik;
    v_k=mean_p mean_ALL (e_pik-mu_k)^2.

Drop only exactly-zero-variance embedding columns; retain all4 metadata. Nonconstant x=(e-mu)/sqrt(v); constant metadata uses mean0/scale1 and retains raw constant. Thus4<=d<=772. No zero tolerance/feature menu/random projection. Nonfinite or uncertified/negative variance/source join means uncertainty, not scaler repair/deletion. m_p=mean_ALL x_pi includes unlabeled images.

F-valid labels V_p,n_p=|V_p| define

    mu_y=mean_p mean_V y;
    sigma_F=max(sqrt(mean_p mean_V (y-mu_y)^2),1e-6).

Every required F patient needs>=2 valid labels; missing/insufficient patient is not dropped/zero-loss. Fit

    xi_pi=[x_pi,m_p]; q_F(pi)=b0+xi_pi'b;
    J_base=mean_p mean_V (y/sigma_F-b0-xi'b)^2+.01||b||^2.

Intercept free/all2d slopes penalized. With w_pi=1/(P*n_p), weighted means xibar,ybar and centered Xc:

    A=Xc'diag(w)Xc+.01I; g=Xc'diag(w)(y/sigma_F-ybar);
    Ab=g; b0=ybar-xibar'b.

Positive ridge gives unique base, distinct from historical ROW. Future check finite/symmetry/SPD and freshly recomputed original equation. For rA=Ab-g, normalized residual ||rA||/(||A||||b||+||g||), absolute if denominator0, must be<=1e-10. Original objective suboptimality bound ||rA||^2/.01 must meet1e-10*max(1,J_base at zero slopes with optimal intercept). Solver status cannot replace these checks; none executed.

Held t uses tuner s=B1 for A1, otherwise A1. Inner F=all8 minus{t,s}; outer F=all8 minus{t}. Refit nuisances/base/control objects in exactF6/F7:7 distinct inner roles/8 outer; A1/B1 share fitting role but have different tuner images. Smoothed/native arms use ordered(.01,.1), exact clipped tuner-report MSE ties pick.01, no near-tie rule. Then predict t from F7/selected slot.

prepare receives exactly F images/truth, no extra cached truth keys. predict receives complete image/native IDs/order/coordinates/metadata/F objects only. No target RNA/validity/library/count_row_present/RNA compartment/report a. ALL images supply declared transductive graph/context equally to controls. Tuner labels/operators only select; held labels only evaluate. r=y/sigma_F-q_F is in-sample, no cross-fitting/debiasing.

## 3. Existing coordinate dependency and complete graph

The independent input author identifies existing geometry/encoder pixel_xy in the native H&E JPEG frame, distinct from nominal integer grid_xy. Prospectively use literal pixel_xy, squared Euclidean distance, without coordinate standardization/affine fitting/biological calibration. Root must intake INPUT_LINEAGE_SPEC_v001.md; this author did not inspect pixels or independently certify availability.

Frozen adapter validates pixel joins but exposes only grid_coordinates=grid_xy; frozen learner _image permits only that schema and N>=2. It does not accept the new pixel packet/singleton. Later explicit image-only image_pixel_coordinates(N,2) API/base composition/source acceptance is required; no old source patch/release here. Missing full-support pixels/ID/order/software compatibility closes uncertainty, with no lattice/embedding substitute, acquisition or validity mask.

Require complete finite two-dimensional pixels and unique nonempty IDs, retaining original output order. Compare IDs by Unicode codepoint order. For each i exclude self by ID/index, even at zero distance; choose k=min(4,N-1) others ordered by (squared distance,nativeID). E is their undirected union, once per edge, oriented smaller-to-larger ID. Duplicate coordinates retain all sites/labels and ID-tied zero-distance edges. N>=2 implies 0<M<=4N; N<=5 gives the complete graph. No distance cutoff/site/tissue deletion; gap bridging is possible and no biological adjacency established.

N=0 invalid. N=1 has empty E and an explicitly defined identity graph map q, outside frozen N>=2 API. Nonempty graphs may be disconnected. Unexpected E empty for N>=2 or incomplete neighbor query is uncertainty, never identity fallback.

    mux_F=mean_p mean_ALL x;
    h_F^2=2*mean_p mean_ALL ||x-mux_F||^2;
    c_e=1/(1+||x_j-x_i||^2/h_F^2) if h_F^2>0;
    c_e=1 if h_F^2=0; W=sum_E c_e.

Bandwidth is F-only, never target variance. Zero h uses c=1 even on a new target. Require finite positive c/W; underflow/overflow/uncertified W means uncertainty, never edge deletion. Common positive c rescaling cancels. Uniform TV uses c=1,W=M. All geometry controls share E.

## 4. TV primal/dual/original certificate and prospective solver

B has oriented incidence rows(-1,+1), alpha_e=lambda*c_e/W. For nonempty E:

    P(u)=||u-q||^2/(2N)+sum alpha_e |(Bu)_e|, u in R^N;
    D(p)=q'B'p-(N/2)||B'p||^2, |p_e|<=alpha_e.

alpha|z|=max_|p|<=alpha pz and quadratic minimization give u=q-NB'p. Finite convex strong duality/attainment hold; primal is unique, dual may be nonunique. Ordinary source equations;no new proof/numerical validation.

Primal feasible means finite complete real u, without field bounds/clip; dual means finite p in the exact box. Original gap:

    G=P(u)-D(p)=||u-q+NB'p||^2/(2N)
      +sum[alpha|Bu|-p Bu]>=0.

KKT: u-q+NB'p=0; p=alpha*sign(Bu) on nonzero edges, |p|<=alpha on fused edges. Zero gap iff optimal; gap bounds ||u-u*||<=sqrt(2NG). Exact raw component means equal q means, not molecular mass; final clipping/report conservation does not follow.

Freeze epsilon=1e-10*max(1,P(q)), P(q)=sum alpha|Bq|. Accept only finite full u/p, certified box, freshly recomputed original gap upper<=epsilon and normalized stationarity<=1e-10 with denominator1+||u-q||+N||B'p||. Record P,D/nonnegative expansion; arithmetic-bound disagreements reject. Negative computed gap is not zeroed. Certificate uses the exact represented q,c,lambda,W of the original objective, never a surrogate/rescale.

Concrete prospective iteration: p0=0, Delta=max degree,L=2NDelta,eta=1/L.

    u_k=q-NB'p_k;
    p_(k+1)=Proj_[-alpha,alpha](p_k+eta B u_k);
    u_(k+1)=q-NB'p_(k+1).

Check the original certificate at initialization/every full step; accept first certified pair. No acceleration/line search/restart/active-set or tolerance change. Sparse B/B' actions; no dense incidence/BB'. Dual projection is distinct from final field clip. This is projected-gradient minimization of H=-D with Lipschitz bound L.

For exact-arithmetic accuracy only, box diameter R=2||alpha|| gives

    gap at next p<=2LR||p_next-p||;
    sum_k ||p_next-p||^2<=||q||^2/(NL).

Among K steps some gap<=2R||q||sqrt(L/(NK)); K>4R^2||q||^2 L/(N epsilon^2) suffices. The conservative bound may be impractical. Componentwise constant q certifies at step0; singleton/empty graph uses its explicit identity. No practical convergence/resource/efficacy claim.

Future source must implement conservative outward-rounded/validated box/gap/stationarity arithmetic and register finite integer K_TV/whole-run caps before release. Missing bounds/nonfinite/overflow/cap exhaustion/failed certificate=>COMPUTATION_UNCERTAINTY, unused slots closed. Never return last iterate/q as successful fallback. Tolerance acceptance is approximate, not exact minimization. All iteration/certificate/arithmetic work is charged. K_TV/implementation/tests/engineering/science/measured resources=NULL.

Return sigma_F*u, clip once to[0,1]; no clip inside fidelity/iteration/graph; reports afterwards.

## 5. Five indispensable treatments and exact nonlinear contract

All five opponents are mandatory; identical TV is only a correctness alias.

**Historical strongROW.** Reuse frozen original selected SOFT fields:tau2/ridge.01 for A1/B1,.5/.01 for other availableV6, never fixed ROW(.5,.01) nuisance cache. Evaluator-only selected fields/clipping lineage must join producer/source/model/policy/role/output on identical pinned native inputs. Before new fitting require all8 hashes/bounds/full native lengths/producer+encoder+geometry order bridge and all6 prediction-observation-loss triples+mean at1e-14, retaining .230062252932589. Scalar/length/boolean alone insufficient. Independent payload-native-ID/raw-key/producer-runtime certificate UNKNOWN; reuse does not reconstruct original equations/runtime. Historical fields/truth/operators have no fit/prepare/tune/inference rights. No payload read here.

**Unsmoothed q.** sigma_F*q_F, same base/support/oneclip;no correction fit/slot/selection, legitimate base sharing. It has fewer tuning choices.

**Weighted quadratic half-penalty.** Freeze before outcomes:

    P_Q(u)=||u-q||^2/(2N)+(lambda/(2W))*sum c_e (Bu)_e^2;
    L_c=B' diag(c) B;
    (I+N*lambda*L_c/W)u=q.

This explicitly resolves the frozen factor-of-two ambiguity. Literal lambda/W squared penalty instead has 2Nlambda/W and is not this treatment. No hidden lambda rescale or equal-prior-strength claim. Same E,c,base,F scales,two slots,tuner,ties,whole support and one clip. Empty graph uses the explicit identity. A prospective direct SPD Cholesky solve is allowed only under later engineering/scientific allocation, with fresh original equation residual and objective-bound checks. For r_Q=(I+NlambdaL_c/W)u-q, original objective suboptimality <=||r_Q||^2/(2N); use the same epsilon and normalized equation tolerance1e-10. Failed SPD/finite/certificate gives uncertainty, not zero/jitter. Units and two-site denominator differ from TV's threshold.

**Uniform TV.** The exact same TV primal/dual/iteration/certificate/base/roles/menu/clip, with c_e=1,W=M on the same E. This tests relative image conductance. It is not permitted to refit geometry, delete high-contrast sites or tune bandwidth.

**Finite neighbor/global native Gaussian residual treatment.** This is one fully specified practical nonlinear control retaining q, not an incomplete old outline. Its four ordered image-only descriptor blocks are

    t1=x_i (d); t2=m_ALL (d);
    t3=mean_(j adjacent i) x_j (d);
    t4=degree_i/max(1,N-1) (1).

For an isolated singleton define t3=x_i and t4=0 explicitly. This control uses complete ALL support. It has no RNA validity input. It retains full x, global context and coordinate-neighbor information; it adds no eight-feature projection or closed28 correction family. The old six-block x/z/context/neighbor-z control is a distinct frozen aligned-family treatment, not invoked/reproduced. Here the retained D146 x/m/neighbor/degree outline is made exact; the unchanged q is an available zero-correction channel. This is a prospective control convention, with extra capacity/priors and no assertion of ordered dominance over all old/infinite controls.

For blocks 1,3,4 set h_b^2=2*mean_Fpatients mean_ALL ||t_b-mean_Fpatients mean_ALL t_b||^2. For context block2 use the mean squared Euclidean distance over unordered pairs of distinct exact F context vectors m; fewer than two distinct contexts gives h_2^2=0. Define

    K(t,t')=product_b exp(-||t_b-t'_b||^2/(2h_b^2)) for h_b^2>0,
             with each zero-bandwidth block contributing exactly1.

F-only bandwidths;no label/target/extra menu. Zero block contributes1 even on differing targets. Nonfinite/uncertified original kernel/Gram=>uncertainty;no jitter/eigcutoff/rank tolerance/adaptive deletion.

Pool ALL F,not valid-only. Quotient only exact identical kernel sections(active blocks equal;ignore zero blocks), keeping first(patient,ID),retaining ALL rows/labels. No active blocks=>constant kernel/one landmark. Patients/IDs codepoint order. Select at most128 representatives by sorted-patient round-robin; first available patient chooses its lowest ID. Subsequently, within that patient's remaining representatives choose maximum minimum squared Euclidean distance to all selected descriptors, summing the unscaled active blocks; exact ties use (patient,nativeID). Skip exhausted patients, stop only at128 or exhausted exact function pool. No outcome-driven capacity deletion.

Let landmarks ell_1..ell_L, K_LL their exact original Gram and k_i their kernel row. Finite space=span{K(.,ell_l)}. Orthogonal RKHS projection and minimum-norm representation use K_LL^+; after the exact duplicate quotient, positive-bandwidth Gaussian sections are mathematically independent (constant kernel has L=1). A future full-span Cholesky K_LL=C C' uses U=C^(-T), phi_i=k_i U; no additional singular direction is discarded. Check K symmetry/SPD, C'U=I and U'K U=I by fresh original residuals at1e-10. Inability to certify the entire structurally specified span closes uncertainty. Moore-Penrose notation does not authorize an unregistered numerical SVD/truncation.

Set E_F=mean_p mean_ALL ||phi||^2,Phi=phi/sqrt(E_F). Nonempty uncentered span implies E_F>0;uncertified/nonpositive=>uncertainty. No ALL/V centering/zero-energy fallback. ALL sites/labels survive duplicate basis quotient. Native fit allows level/contrast corrections.

For lambda(.01,.1), fit

    J_G(a)=mean_p mean_V (r_pi-Phi_pi'a)^2+lambda||a||^2;
    A_G=mean_p mean_V Phi Phi'+lambda I;
    g_G=mean_p mean_V Phi r; A_G a=g_G.

All Gaussian coefficients are penalized, with no new free intercept. The original unnormalized RKHS function h=Phi a has ||h||_K^2=||a||^2/E_F, so this penalty is lambda*E_F*||h||_K^2. Unit F feature-energy normalization is an explicit prior-unit convention, not capacity/strength matching to TV or base ridge. a=0 is always a legitimate feasible correction and retains exactly q; it is not a failed-solve fallback, extra lambda0 or optional sixth arm. If r=0 its exact ridge solution is zero. A failed numerical fit never silently returns it.

Future original SPD equation residual tolerance is1e-10; the original J_G suboptimality bound is ||A_G a-g_G||^2/lambda and must meet 1e-10*max(1,J_G(0)). Preserve full matrices, coefficients, landmarks, transforms and residual certificates. Predict target descriptors using only F scalers/bandwidths/landmarks/normalization; return sigma_F*(q_F+Phi_target*a), then clip once. Same tuner roles/ties/menu; no target-fit landmarks or report-conditioned correction.

L<=128 is a finite landmark approximation, not full dense Gaussian KRR, an official reproduction or matched capacity. Landmark approximation error/empirical strength are UNKNOWN. Four descriptors, uncentered patient-equal native loss and RKHS energy units differ from old centered pair/native conventions. The control cannot be dropped, silently replaced by a local linear fit or claimed defeated before it is computed/certified.

## 6. Adverse cases and prospective screen

For two sites/one edge, c/W=1 and d=q2-q1: TV contrast=sign(d)*max(|d|-4lambda,0); half-penalty quadratic contrast=d/(1+4lambda). Base-exact interior truth is harmed by every positive TV slot; q is exact. High conductance across morphologically similar molecular states may erase true boundaries, while low conductance at stain changes may preserve error. These are source adverse cases, not observed data/new proof. No no-harm/segmentation/noise-cause/resolution/missing-information guarantee.

No screen is released. Later separate source/engineering/resource/private/card/review/private/external release must precede ONE invocation/zero retry. Produce all8 candidate fields before historical strongROW gate. For EACH opponent o require

    M_o>0 AND M_TV<M_o AND (M_o-M_TV)/M_o>=.10
    AND >=4/6 strict patient report-error wins.

Only ROW pass proceeds to all4 fresh opponents in SAME invocation/every conjunction. Failure closes estimator/menu; uncomputed controls remain UNKNOWN. Missing joins/labels, incomplete controls, failed certificate or cap exhaustion closes uncertainty/unused slots. No retry/graph/bandwidth/lambda/seed/endpoint/support/gate rescue or favorable boundary subgroup.

Success supports adaptive finite utility only. Patient independence unconfirmed, encoder pretraining UNVERIFIABLE,ncal0/no untouched confirmation/physical cost; no denoising causality/transfer/risk/fullN3/journal grade/final mainline.

## 7. Prospective workload obligations, no transferred budgets

Input-author registered counts=(348,295,177,309,587,691,467,613),S=3487,Nmax=691 are source metadata, not this author's payload verification. Future intake must confirm full support.

15 preparations/15 labeled baselines. TV/Q/uniform are image-map solves, not coefficient fits. Candidate:16 inner tuner maps+8 selectedouter=24 (shared A1/B1 F6 predicts two images). If ROW pass:Gaussian14inner+8outer=22 coefficientfits/24forwards,Q24,uniform24,q8. Full labeledfits=15+22=37, distinct from closed D14537; candidate-only15. Generated raw/clipped pairs=104; historical8 reused, not new fits. Each tuned arm8outerselections=>32; q0selections.

15 roles have F-ALL rows6*(S-N_A1)+7S=43243;16 distinct role/target base rows7N_A1+N_B1+S=6218; reused transforms<=49461. Two-slot arm forward/map rows2*(7N_A1+N_B1)+S=8949;104 fields=>39283 raw/39283 clipped values. Count attempts/failures, not only accepted work.

Transparent exact neighbor scan:<=873680 unordered 2D coordinate distances,13948 directed choices/undirected-edge upper over8 graphs; retain each site's best4 with ID ties,O(N+M) storage. Geometry reused across roles; c/W is F-dependent.16 role/target weight constructions<=4*6218 conductances; each24-map arm edge traversal<=4*8949. TV each iteration requires B'/B/projection plus separate original certificate incidence/norm/complementarity/arithmetic work; new K_TV-based counters/caps mandatory.

Base dimension<=1544: moment O(N_F*(2d)^2),15 factorization O((2d)^3), original checks/scalers/all-image base values. Gaussian descriptorD<=2317,L<=128:landmarks/features O(N_F L D),moments O(N_valid L^2),15 Gram/whitening O(L^3),22ridge O(L^3), target features/checks;<=6331008 feature entries/245760 Gram entries before duplicated caches. Q24 direct SPD dimensions<=691; graph matrix/factor/solve/original checks count. Native/BLAS/LAPACK/interval/process-tree internals are not inferred zero or measured here.

Later counters must separately bound attempted/accepted/failed base/Gaussian fits/maps/forwards/selections; F/tuner/evaluation truth roles; reader opens/bytes/decode/cache; graph distances/ties/insertions; transforms/descriptors/landmarks/kernels/exponentials; Gram/whitening/factors/triangular solves/dense dimensions; TV iterations/incidence/projection/fresh certificates; Q checks/clips/reports/files/bytes. Cache reuse cannot erase first construction/IO. Historical8 fields/rescoring/preflight are separate.

Save F scalers/sigma/base original equations,IDs/source/software,q,E/c/W,landmarks/Gram/whitening/E_F/native equations,actually returned primal/dual/certificates,selections,raw/clipped fields,report unavailable states/failures/costs. Share baseline per role; budget duplication. Full baseline matrices alone have ceiling15*1544^2*8=286072320B before serialization/other objects: old256MiB output cap cannot transfer. Later packing/streaming/output bound must preserve declared saved coverage; absent objects remain absent. No saved audit allocation. All engineering/science wall/CPU/peak/output/iteration budgets/authorization=NULL.

## 8. Actual read/helper/publication accounting

Research7 unique sources/7 explicit reads/132397B, protocol conservatively counted as research. Hashes use the same read buffers, no hash rereads; all7 exposed untruncated. Filename inventory/scalar workload arithmetic only metadata; no scientific payload stat/open/hash/decode.

| Source | Bytes | SHA256 |
|---|---:|---|
| protocols/IMAGE_WEIGHTED_TV_SOURCE_SPEC_v001.json |4389|5536b70fee7e0011154a3ff437fcf4c86dbebb58711c216b36683f934722e898|
| post_aligned_futility_20261002/ROOT_CONSTRUCTION_ADOPTION_v001.json |6259|10fd06a24c5804c1235737fdec2fb07af94fa00a4f721dc9bf795192fa5708ca|
| post_aligned_futility_20261002/SUPPORT_AUTHOR_v001.md |23657|8e2cab5373080120368f9986d5d05092ea773f153ba3bde0412a4d9f34c5c2ad|
| post_aligned_futility_20261002/INDEPENDENT_CRITIC_v001.md |20381|e01d30f5985c05b6ef386418e6cb905d61b38443584dc212ac1eae40ee03273c|
| src/m1_aligned_relation_v2.py |36380|67a150f487ff5e55724cb6ce81216ff51b23e2cf7c18c99d03968750af96edc0|
| post_guarded_entry_20261002/LANE_A_REVISION_v001.md |18098|c19bd649b724fe63ccafd3e35a27596e6ccf8cd6e9b06343b845e9455a9ad432|
| post_guarded_entry_20261002/INDEPENDENT_CRITIC_EVALUATOR_v001.md |23233|bec04df4153719b9e817157954b029954f287d8ed4d7aa583467ac66a74624c6|

Abbreviated report paths are under workstreams/method_innovation/. Static reading grants no execution/source acceptance. Input-author/root pixel/API/count messages are dependent source information; input report frozen2846cd8fd55febfc557409ea6532cb59a30467aa9d4bf990b4216113ec3d2be7/12235B(not read here);root integration required.

Recovery separate: USER32877B once; PLAN5 whole physical reads(two aggregate truncations, then complete0/15000/30000-character segments); AGENTS11109/STATE7096/DECISIONS314564 each once. Only D034/D100/D146/D147 text exposed from DECISIONS. Initial PLAN sizes/hashes were uninstrumented; current metadata50259B gives conservative616941B recovery charge, not exact initial pin. Minor root heading cleanup observed; final full segments Version4.83. No recovery hash reread/memory fact.

Measured helper bodies (wall,CPU,OSpeakB) in research table order:
(.0314955,.015625,89735168);(.0258959,0,88612864);(.0325474,0,89300992);
(.025397,0,88465408);(.0294812,0,89935872);(.0243794,.015625,90275840);
(.0264815,0,90173440).
Recovery AGENTS(.0121804,0,87924736),STATE(.0195402,0,88252416),
DECISIONS(.1225992,.015625,102117376);length helper(.0338306,0,89161728).
Captured bodies satisfy600wall/120CPU/512MiB. Earlier wrappers lack CPU/peak; complete helper/LLM/tool/orchestration compliance UNATTESTED.

Scientific/project imports,implementation/patch/test/callback/oracle/fit/forward/solve/decomposition/RESOURCE/saved numerical audit,payload stat/open/hash/decode,web/install/download/server/acquisition/automation/card/core/Git mutations:ZERO. Equations/workload arithmetic=source reasoning.

ONE CREATE_NEW UTF8/noBOM MD/one exact own-source readback/hash;no companion/revision. External bytes/SHA/helper receipt avoids selfhash. No later author revision;pendingwrites0/queuedscience0. Remaining blockers:root/independent review,pixel/full-native/newAPI compatibility,later implementation/certificate/resource/science budgets. Efficacy/fullN3 unmet.
