# Lane A sole revision: align valid-pair training with the deployed image pool

Status: FROZEN TEXT SPECIFICATION; utility UNKNOWN; no working-method selection or implementation/numerical release. This is the round's one conceptual revision, allocated by the root release c74f6f2b736aa716e0cc87da502013bc1ab3d27cf86ab64ef56e79003b928296. It changes only the F-training forcing. The original A/B pairs and critic remain immutable. Requested gpt-6.1-sol / ultra; independent runtime identity is unavailable.

The original algorithm is defined. Its valid-pair training potential uses the valid-image mean, while its deployed potential uses all native images. This confounds attribution against the same deployed native-field rival. The revision removes that ambiguity; it establishes neither an observed scientific defect nor a benefit. Lane B's reasoned closure is accepted by root, not an empirical failure or a reason to select A.

## Authority, exact delta and canonical tuple

The full mandate and PLAN4.76 were separately reread untruncated at revision entry and after compaction. Operative STATE/D140 were reconciled. STATE's earlier “revision UNALLOCATED / critic pending” checkpoint is superseded for this bounded action by the later root release; it is preserved, not edited here. Root recovery v102 is byte-pinned as an input, not claimed as this author's independent full read of that receipt. Root alone owns core/source/cards/Git.

For a fitting patient p, let ALL denote every native image site, V the F-only valid native-label sites, n=|V|, m=n(n−1)/2, μ_ALL=mean_ALL(z), μ_V=mean_V(z), and δ=μ_ALL−μ_V. The sole delta is

    h_ij = z_i' A z_j
       -> htilde_ij = z_i' A z_j + δ' A (z_j−z_i),   i<j in V.

The same skew A, 28 coefficients, fixed eight features, baseline, response scale, lambda menu, roles, tuner, exact ties, native target, complete-image deployment and final clipping remain. No deployment-validity input is added. When ALL=V, δ=0 and the revised estimator equals the original exactly.

The complete canonical tuple is: object, the unchanged native fraction field with a shared point/context baseline and zero-all-image-mean contrast; conditioning, local image features and the complete-native nonlinear image mean plus declared image metadata/immutable IDs; objective, patient-equal valid-pair residual differences with the aligned forcing and coefficient ridge; estimator, one fixed eight-feature map and one unique 28-parameter skew ridge fit per lambda; coupling, complete valid training pairs, with all-image pooled bilinear deployment; inference, one complete raw field, one clip, then fixed reports. This remains a conventional restricted conditional estimator.

## Complete unchanged information and nuisance contract

The target is y=(CD3D+TRAC)/the entire published section-specific feature-catalog total, with report beta=5000*a'y after final clip. Native support/geometry, normalization order, all eight held fields and fixed V6 A1/B1/D1/E1/F1/G2 remain. C1/H1 required primary reports remain unavailable; valid native rows may supervise. No finer-support or biological-residual target is introduced.

F images supply the complete 768-dimensional embeddings and the already frozen image depth/anchor/tumor/stroma metadata. Feature order, native IDs and row order must be separately source-hashed. Learn patient-equal image-only embedding means and variances over ALL sites:

    μ_e = mean_p mean_ALL(e_pi);
    s_k² = mean_p mean_ALL((e_pik−μ_ek)²).

Drop only exactly zero-scale embedding columns. Append the original frozen image-only depth-with-anchored-mask convention, with undefined depth represented as zero, and the frozen tumor/stroma/anchor indicators; scale nonconstant metadata by the same F image-only moment rule. Exclude count_present, library size, validity, molecular weights and report-operator coefficients from predictor features. Constants and zero-column behavior follow the immutable original; if the resulting d=0, define z=0. No feature/support/seed menu opens.

Draw one R of shape 8 by d with entries N(0,1/d), seed42, PCG64 and row-major standard_normal; z_i=tanh(R x_i). Exact software/version and normal-generation algorithm must be locked by future reviewed source before label use. This text does not generate R. The original fixed projection scope and all F-only feature transformations are unchanged.

Using only F-valid labels, let μ_y=mean_p mean_V(y_pi) and

    σ_F = max(sqrt(mean_p mean_V((y_pi−μ_y)²)), 1e−6).

For each patient c_p=mean_ALL(x_pi), ξ_pi=[x_pi,c_p]. Fit the shared fresh-control baseline by minimizing

    mean_p mean_i∈V (y_i/σ_F−β0−ξ_i'β)² + .01||β||²,

with free β0 and every β coefficient penalized. Set b_i=σ_F(β0+ξ_i'β). Refit this baseline and the nuisances within each exact F role. F residual labels r_i=(y_i−b_i)/σ_F are in-sample baseline residuals; no cross-fitting or debiasing claim is added. This shared baseline is distinct from immutable audited tuned ROW(.5,.01).

Only pairs with both F-valid endpoints have labels d_ij=r_j−r_i. Orient unordered pairs by immutable native ID; reversing endpoints negates the label and forcing. A required patient with fewer than two valid endpoints makes its F role unavailable; do not drop it or assign zero loss. Repeated endpoint pairs are dependent labels, not additional patients, physical measurements or an independent-edge likelihood.

Deployment takes the complete target H&E image/declared image metadata and F-only learned objects. It accesses no target RNA, validity/library feature, RNA-derived compartment, report query a, or target-fitted label scale. Count-ID metadata may belong to the evaluator, but never changes the image pool or predictor.

## Revised objective, exact inference and optimization

Index the 28 pairs k=(a,b), 1≤a<b≤8, in lexicographic order. E_k has (a,b)=1, (b,a)=−1 and other entries zero; A=Σ_k α_k E_k. There are no coefficient bounds. For λ in the unchanged ordered menu (.01,.1),

    J_align(α)=mean_p [(1/m_p) Σ_i<j∈V_p (htilde_ij−d_ij)²]
               + λ||α||².

All correction coefficients are penalized. Positive λ gives a unique exact finite ridge minimizer. Alpha zero is a valid null-signal outcome, never a failed-solve fallback. There is no guard, new optimizer, solver repair, numerical execution or revised acceptance rule in this record.

For deployment define T_ALL(j)=μ_ALL' Ahat z_j. Set

    f_raw(j)=b_j+σ_F T_ALL(j);
    f(j)=clip(f_raw(j),0,1) once;
    beta=5000*a'f.

The deployed formula is unchanged. Mean_ALL(T_ALL)=μ_ALL'Aμ_ALL=0 in exact arithmetic; the baseline mean remains the absolute-level anchor. Clipping can destroy raw cancellation and alter reports. No query can change the field.

All seven unique inner F6 roles and eight outer F7 roles remain, with tuner B1 when holding A1 and otherwise A1. Tune on the fixed clipped tuner gradient MSE. Exact ties select the first lambda slot (.01); there is no near-tie threshold, extra seed, restart or outcome-dependent change. F6/F7 nuisances refit inside each role. The original prospective finite/symmetry/SPD checks and normalized original-equation residual ≤1e−10 remain a later reviewed-source dependency; no solve is performed. Failed future acceptance cannot silently return zero, add jitter, truncate rank, loosen tolerance or reopen an old allowance.

## Text algebra: projection and fast PSD sufficient statistics

Let w_i=z_i−μ_V and rbar=mean_V(r). Then

    htilde_ij=μ_ALL'A(w_j−w_i)+w_i'A w_j.

The second term c_ij=w_i'A w_j is the original valid-graph cycle component: its incidence divergence is zero because Σ_i∈V w_i=0. The added δ term is a node gradient, so cycles are unchanged. Uniform complete-graph least-squares projection yields the valid training potential C_V T_ALL, where C_V centers over V. Orthogonality gives the exact identity

    J_align = mean_p [(n/m)||C_V(T_ALL−r)||²
                      +(1/m)Σ_i<j c_ij²] + λ||α||².

This makes the essential same-28 native comparator differ only by the image-dependent cycle penalty. No cycle is assigned molecular/biological meaning.

For implementable pair-free algebra, define

    S_c = Σ_i∈V w_i w_i';
    v_r = Σ_i∈V (r_i−rbar) w_i;
    q_k = E_k' μ_ALL.

The unnormalized sufficient statistics are

    H_kl = n q_k' S_c q_l + .5 tr(E_k' S_c E_l S_c);
    g_k  = n q_k' v_r;
    c0   = n Σ_i∈V (r_i−rbar)².

Divide H, g and c0 by m within each patient, then take the patient mean. The first H term is the native-potential Gram; the second is the centered pair-cycle Gram. Both are PSD in exact arithmetic. The formal minimizer is

    αhat = (mean_p H_p/m_p + λ I)^−1 (mean_p g_p/m_p).

This inverse is notation for the unique minimizer, not a performed solve. No edge array is required. With P_ik=μ_V'E_k z_i, Q_ik=μ_ALL'E_k z_i and H_original the frozen unnormalized pair Gram, the equivalent identity is H_cycle=H_original−nP'C_VP, H_align=H_cycle+nQ'C_VQ and g_align=nQ'C_Vr. The centered PSD formula is the prospective construction; the subtractive identity is algebra, not a floating-point stability assertion or a numerical action.

## Identities, assumption ledger and analytical witnesses

Complete uniform Hodge integration and the pooled formula are exact inference aliases. An ordinary native implementation with the induced aligned objective is the same estimator. Native bilinear T_ALL features give the exact output class; the required native-loss opponent instead changes the objective by removing the cycle penalty. Conditional pooling/Deep Sets and marginal-transfer regression already cover the local-plus-image-distribution conditioning family; explicit representation inclusion and oracle conditional-mean sufficiency do not establish empirical absorption. The old local signed-neighbor residual MLP is not promoted. Old same-h component-gauge Hodge retains its alias-only meaning. All 18-family negative/identity/untested meanings persist.

The assumptions remain substantive and untested: permitted image features must carry transferable molecular contrasts; eight fixed tanh coordinates and skew coefficients must retain useful context; the cycle penalty must help finite estimation; F-valid endpoints must provide useful supervision for the all-image field; the baseline offset and final clip must preserve useful reports. The alignment removes a mathematical context mismatch, not validity-selection bias or confounding. Unknown source-patient independence and unverifiable encoder pretraining prohibit stronger transfer claims.

The former supportive two-cluster witness is now explicitly an exact tie with the essential native control. With equally weighted clusters of at least five sites, a separated four-neighbor graph, z_A=(t,0), z_B=(0,t), 0<t<1, and A_12=κ/t², cross-cluster h is κ, within-cluster h is zero and T_A=−κ/2, T_B=κ/2. All endpoints are valid. Local within-cluster labels cannot express that contrast. Centered features have rank one, so the cycle penalty is identically zero: the whole candidate fit, including matched normalization and positive ridge, exactly equals the same-28 native fit. This illustrates a possible nonlocal-versus-local limitation under stipulated image-identifiable labels; it supplies no candidate advantage over the required control or observed HER2ST defect.

The critic's three-code adverse case persists. Take all-valid z_1=(t,0), z_2=(0,t), z_3=(0,0), r=(−κ/3,κ/3,0), a=A_12, and an interior baseline so clipping is inactive. T=(−a t²/3,a t²/3,0). For m=n=3, H_pair=t^4/3, H_native=2t^4/9 and common g=2κt²/9. Thus

    a_align=(2κt²/9)/(t^4/3+λ);
    a_native=(2κt²/9)/(2t^4/9+λ).

As λ→0, the candidate gives two-thirds of the correct potential while the native comparator is exact; positive λ shrinks the candidate further than the matched native fit. This is hand algebra, not a numerical experiment or a claim of uniform native superiority.

Other null/adverse boundaries remain: α=0, constant z or μ_ALL=0 yields no correction; zero cycles gives exact native equality; all-valid roles give the original identity. A zero all-image mean can eliminate a contrast that a point-native predictor can learn. Unlabeled or stain-shifted ALL sites may alter or reverse μ_ALL and the field; the aligned objective now explicitly trusts that same context. Wrong baseline offsets and clipping can still harm reports. Identical permitted images with opposite RNA states remain nonidentifiable. No training-loss statement guarantees held-patient transfer.

## Frozen four-control contract and genuine future dependencies

Adopt exactly the critic's four prospective controls, without redesign, from its pinned MD section “Four selected strong controls for a prospective finite screen” and operative JSON strong_controls:

1. Immutable audited tuned ROW(.5,.01), requiring exact reuse provenance.
2. Same 28 T_ALL features with J_native=mean_p[(n/m)||C_V(T_ALL−r)||²]+λ||α||²; same R/x/z/σ/b, two lambdas, coefficient units, role/tie rules and clip. This is the decisive matched-objective comparison.
3. At most 128 frozen image-pair landmark antisymmetric Gaussian RKHS span, augmented with the exact 28 candidate edge features, using the aligned pair loss and complete-image pool decoder.
4. At most 128 image-node landmark neighbor/global native Gaussian RKHS span, augmented with the exact 28 T_ALL features, using valid-centered native fitting and ALL-image centering.

Their complete bandwidth, deterministic landmark/ID/tie/round-robin rules, structural null-span treatment, coefficient energy units and numerical acceptance contracts remain the critic's specification by reference. There is no fresh architecture/landmark/rank/seed menu. They are finite practical treatments, not infinite-kernel reproductions; approximation error, strongest empirical performance and measured feasibility remain UNKNOWN. Do not silently remove or weaken an indispensable opponent after outcomes. Source/resource acceptance precedes any use.

The input auditor establishes metadata/source availability, not fresh numerical validation. Accepted old H/h/T/r/moments/valid counts/reference atoms and baseline fields do not certify per-site native y and validity or new edge labels. A NEW separately carded F-role-aware reader is necessary. Existing local HER2ST RNA source identity is pinned in the input report; no new acquisition is assumed. Preserve read_truth whole-catalog denominator, finite marker/total rules and total>1 validity, invalid NaN, exact floating arithmetic order (measured fraction report units then /5000), and native ID/order joins. Count-ID presence is not validity; log1p CP10k is not this target. The old all-section load_truths function has no F-role argument and cannot be invoked under an old card. No RNA file, array, header or geometry payload was read here.

Future interfaces remain prepare(F images,F truth,source roles/IDs), fit(preparation,lambda) and predict(model,target image) producing complete raw/clipped fields. The label reader, full image/geometry metadata adapters, fresh shared baseline, candidate, three fresh controls, numerical acceptance and resource measurement are separate real dependencies. Candidate algebra has small fixed correction dimension; baseline/feature construction/finite kernel treatments can dominate cost. The critic's 15 shared baselines plus 15 roles×2 slots×4 fresh fits=135 is a derivation, not a released budget or measured efficiency.

## Smallest real falsifier, limits and freeze

After root's entire intake and whole-plan integration, a separately justified working selection may earn NEW minimal reviewed source/behavior/resource/caps/private/card work. None is released here. First produce all eight held candidate raw/clipped fields and evaluate the immutable ROW necessary gate. Only if it passes, run the three prospectively fixed fresh controls in the same invocation. Against ROW AND each selected strong rival require strict lower positive fixed-V6 patient-mean MSE AND at least 10% reduction AND at least 4/6 strict patient wins. No held-label optimization, seed/menu extension, support change, patient exclusion or gate change is allowed.

A failed conjunction closes this estimator/menu; uncomputed controls stay UNKNOWN. Missing native labels/IDs/roles, uncertified output, incomplete controls or cap exhaustion means uncertainty without silent retry. A pass supports only a limited adaptive one-source finite-estimator utility statement. It does not prove the cycle mechanism, biological interpretation, causal remedy for a numerical failure, external transfer, calibrated risk, untouched confirmation, physical assay savings, full N3 or journal suitability.

The guarded actual ONE EXIT1 first-fit gap failure remains 0 prediction/0 utility, with 115 unused slots closed; accepted saved audit436 is scalar/opaque, not numerical efficacy. No solver repair3/replay follows. V2's adaptive 40.96% mean gain with 2/6 wins and 4 harms remains a failed conjunction, three controls UNKNOWN; negative fitting excesses do not guarantee held transfer. All old repairs/RESOURCE/unused80/163 and other inherited allowances remain closed. One adaptive HER2ST source, unconfirmed patient independence, unverifiable pretraining, ncal=0, no confirmation/real physical cost/full N3, user final-mainline/material-scope boundaries and deleted automation persist.

The companion JSON pins original A/B, critic, root release, input receipt and recovery/read depths; it records the exact followup assignment and historical/common exposure. Original construction was frozen before new sibling exposure, not blind to history. Revision exposure is openly dependent on the frozen critic and input report. No new primary query or lineage was used; inherited original reading is bounded to its recorded selected passages. This pair contains only the one allocated text revision; scientific actions and pending writes are zero at final freeze.
