# Two finite M1 hypotheses; recommend a report-fitted relational common field

2026-09-30, Asia/Shanghai. Construction only: no data search, feature extraction, fitting, code, Git/core edit or run release. Requested/accepted model setting: gpt-6.1-sol/ultra, with a separate read-only mathematical critique under the same setting. The full mandate and PLAN4.38, STATE, D034/D099/D100 and the completed C17 diagnosis were recovered. Root/user retain mainline and material-scope decisions.

**Recommendation:** prepare one smallest test of **A, a common field whose correction is learned from boundary-paired image relations through the actual regional-report loss**. Retain **B, direct antisymmetric report estimation without a common field**, as the serious alternative/control. A changes representation and fitting rather than covariance regularization; B changes the learned action. Neither has demonstrated efficacy. Prior work supplies foundations and strong rivals, not a reason to reject the direction.

The testable hypothesis is that a small relational representation of both sides of an H&E boundary, trained on measured regional contrasts, transfers the selected molecular localization report better than an equally informed contextual program/report head or CGL field. Constant-offset cancellation is already present in every regional contrast and CGL's centered loss. Antisymmetry and field coherence are useful structural restrictions, **not evidence of an advantage**.

The identifiable improvement hypothesis is the **finite-sample contribution of nonseparable paired context plus report-supervised shared correction**. Compare it with (i) the same report loss on ordinary node features, (ii) the same relational field features fitted with native/centered loss, and (iii) same-information direct contextual actions. This can attribute a limited estimator improvement without calling the ridge solve new or claiming a discovered biological mechanism.

## Scientific object and inputs

For source patient p, sites i index the declared native assay support. Let Y_p be an n_p×G matrix of measured, prospectively transformed expression for a fixed, assay-covered gene panel; X_p contains H&E, support coordinates and H&E-only tumor/stroma masks. Fix the normalization/transform before aggregation. A program w has externally justified membership/weights, fitted scaling only within training roles, and no test-PCC gene deletion. Its score at a site is Y_i w; this is an observed expression/composition program, not an identified cell state.

For a morphology-defined boundary segment q, let gamma_pq assign nonnegative weights summing to one to admissible tumor–adjacent-stroma site pairs. The pairing uses image/support geometry only. With incidence matrix B_p having a +1 at i and −1 at j for each oriented edge,

    A_pq = gamma_pq' B_p,
    d_pq = A_pq Y_p w.

This compares the induced, explicitly weighted native-support regions. It is not automatically the whole-tumor minus whole-stroma mean. Marginals, unmatched sites, overlap and physical support are recorded rather than silently changed. Reports describe the direction/magnitude of this T-cell-program localization, not clinical immune exclusion. A margin delta must be justified/frozen before evaluated outcomes; no numeric margin is selected here.

**Training rights:** measured native RNA of fitting patients; all image/support/mask inputs; fixed permitted pretrained encoders; derived contrasts and query augmentation obtainable from that same RNA. Every opponent receives those rights. **Deployment rights:** H&E, lawful support/masks and fitted objects only. No target RNA, target count total, RNA-derived compartments or target-reference adaptation enters features. Any RNA normalization at evaluation defines truth only. H&E transduction within the new slide is declared and shared.

## A — learn a residual relational field through regional contrasts

### Image relations and one native field

Extract one frozen pathology embedding per site and the same local-neighborhood information for all arms. Standardization/PCA are learned within fitting roles. A small first implementation uses at most32site PCs and a train-image-only dictionary of at most8symmetric context basis functions, plus a constant. These are finite implementation choices to freeze in a card, not outcome-selected numbers.

For an edge e=(i,j), use

    v_ij = (phi_i − phi_j) tensor h(c_ij),
    c_ij = [mean(phi_i,phi_j), abs(phi_i−phi_j),
            mean(neighborhood_i,neighborhood_j), support distance],
    c_ji=c_ij,     v_ji=−v_ij.

The neighborhood is H&E-only and includes both sides where lawful. h can be fixed radial-basis functions with centers/bandwidth estimated from fitting images; it is not an RNA-derived dictionary. The resulting V_p has about32×9=288columns. A learned W maps these relation features to vector-gene corrections. A contextual neural head must also see the same two-sided information; the candidate cannot win by a privileged paired crop.

Build B_p once from the H&E/support graph **before queries**, containing admissible boundary pairs and fixed local within-compartment edges. The graph and context do not change with the requested report. Let Omega_p be fixed positive geometry weights, normalized so average weighted node degree is comparable across patients; graph size must not silently change effective regularization. Disconnected/isolated sites are retained with their baseline prediction.

Let F0_p be a prospectively specified, fitting-role-trained ridge/CGL native field using the same image encoder. With L_p=B_p' Omega_p B_p and rho>0,

    H_p = (L_p + rho I)^(-1) B_p' Omega_p V_p,
    F_p(W) = F0_p + H_p W.

Equivalently, the correction solves

    min_R ||B_p R − V_p W||^2_Omega + rho ||R||^2,
    F_p = F0_p + R.

This is a residual correction, not smoothing F0. The uncorrected baseline is recovered exactly at W=0. The total latent edge proposal is B_p F0_p+V_pW; its cycle component need not be conservative. Projection turns its retained component into one native gene field. These latent proposals are not independently identified biological transport or conditional pair means.

### What is fitted

Fit W **through the field map**, using the measured report contrasts rather than first optimizing edge MSE and then hoping projection preserves useful queries. One fixed panel-and-program loss is

    E_pq(W) = A_pq [F0_p + H_p W − Y_p],
    J_A(W) = (1/P) sum_p sum_q omega_pq
             [(E_pq w)^2 + ||E_pq||^2/G] + lambda ||W||_F^2,
    sum_q omega_pq=1 for each patient.

The first term targets the actual program contrast; the fixed second term retains panel contrast accuracy. The second coefficient is not another tuning campaign. Output/channel scaling is determined from fitting patients. Patients receive equal outer weight even if their slides/pairs differ greatly. A scalar program-only implementation is an equivalent restricted probe where indicated below; it cannot claim full-panel improvement.

For fixed F0, image dictionary, graph, rho and role weights, this is a small convex quadratic fit: the report design is A_pqH_p. It can be implemented with regularized linear algebra, sharing the graph factorization across genes. It is **ridge on deterministic image-derived graph features**, not a new theorem. An implementation with the identical H, targets and penalty is an identity check, not a distinct opponent required to be beaten.

F0 and every learned nuisance are refitted inside each inner fitting split. Training residuals are ordinary supervised residual learning, not independent labels or an orthogonal statistical estimator. Selection uses held-patient inner performance; a full-data F0 is never used while selecting on a patient whose RNA helped fit it. After tuning, refit the entire predictive pipeline on its declared fitting pool and freeze it before outer evaluation.

### Why it could change the useful report

Ordinary node regression allocates fit to each site's absolute expression; CGL reallocates it to all centered native errors. A learns a two-sided conditional relation representation and allocates fit to measured, biologically specified boundary reports. Sparse field integration makes those corrections available to every legal regional operator on the same field. The hypothesized advantage is finite-sample estimation of report-relevant context, with baseline level preserved, **not extra molecular input, offset cancellation alone or coherence alone**. Same-information contextual/direct report models may equal or outperform it; that is the decisive challenge.

Compared with COAST, the fitted correction is one field and its loss acts on the intended report; compared with SPARC/Concept, the training object is a paired regional contrast correction, rather than a node program/gene output followed by aggregation. These are implementation differences to test, not guaranteed innovation. There is no learned covariance, PSD moment object, trace penalty or automatic C17 successor.

## B — a direct antisymmetric report action

Use the same F0, V, gamma, panel, context and patient roles, but fit a separate W_B on

    d_hat_pq = A_pq F0_p w + gamma_pq' V_p W_B w,

with the same report/panel quadratic and regularization budget, replacing A_pqH_pW with gamma_pq'V_pW. Reversing a report reverses its predicted contrast. B is cheaper because it does not require graph integration and may preserve a useful pair-specific relation that A projects away.

B does not supply a common native field or guaranteed additive regional actions. Two couplings gamma and gamma' with the same region marginals have the same true contrast but can give different B predictions. For four sites this difference can be

    (D_13 + D_24 − D_14 − D_23)/2.

It is zero for every common field; it need not be zero for B. Freeze the geometry coupling and test this semantic sensitivity rather than treating a favorable coupling as a new molecular query. A direct contextual **region/report** head that uses the regions themselves is an essential rival.

B is a direct-action, restricted report estimator. It can be compared as an M1 control/probe under existing rights. Promoting it as a replacement for the original common-expression-field mainline requires root/user scope handling; this document does not do so. B's possible superiority would be evidence against A's integration restriction in this task, not proof that common fields are universally inferior.

## Equivalences, nulls and adverse cases

1. **Centering is inherited.** For uniform complete-graph pairs, with e_i=F_i−Y_i,

       sum_(i<j) ||e_i−e_j||^2 = n sum_i ||e_i−mean(e)||^2.

   Thus complete-graph difference fitting is CGL's centered-loss component up to scaling. When h is constant and V=B Phi, H on an unnormalized complete graph equals n/(n+rho) times centered Phi. A then reduces to a centered/residual image ridge class with rescaled regularization. Include this as a null/equivalence test, not a novelty claim.

2. **Multioutput is not a free program advantage.** With identical design, weights and lambda in ordinary ridge, fitting genes then multiplying W_hat by fixed w equals directly fitting the program target Yw. Program-direction weighting changes effective regularization but can be matched by a properly tuned scalar head. Do not attribute gains to multi-gene output without a genuinely distinct tested mechanism.

3. **Projection can harm the query while helping aggregate edges.** On a triangle ordered12,23,13, true differences0 and raw predictions(1,1,0) project without an anchor to(1/3,1/3,2/3). Total squared error falls2→2/3, while query13 worsens0→2/3. Fitting through report loss removes the training-objective mismatch on fitted queries, not this possibility on new patients/queries. A must beat B on the actual report; coherence is not a success endpoint.

4. **No information, no expected gain.** If measured T-cell contrasts are independent of all lawful H&E/context within patients, both hypotheses should lose to an appropriate constant/zero report. If a single contextual potential fully explains the contrast, a strong node head already supplies it. If nuisance is not a shared additive offset, differencing does not remove it; true whole-patient biology should not be relabeled technical nuisance.

5. **Baseline/graph limits.** W=0, V=0 or rho→infinity recover F0. An isolated site keeps F0. Cycle correction alone cannot improve a correctly predicted isolated report in general. A graph built separately for every q would violate A's common-field statement and is disallowed. Incorrect H&E compartments, sparse boundary support or unsupported marker panels can make the scientific report invalid even with numerically correct fitting.

These cases are analytical checks and planned falsification conditions; no experiment or numerical fit has been run here.

## Smallest matched comparison and stop rule

Use one frozen program, one fixed boundary-report construction and one encoder/context representation. The proposed first screen contains A, B and the following actual controls; algebraically identical duplicates are labeled/removed, not counted as independent wins:

| Control | Information and fitting needed |
|---|---|
| Morphology/composition localization | H&E-only region/cell-density proxies with the same lawful annotations, trained in fitting roles. No target-RNA deconvolution masquerading as image input. |
| Ridge and CGL field | Same encoder/native panel/roles; CGL centered native-error weighting tuned fairly. |
| Boundary-report-weighted field | Same node features and direct A_qF−A_qY loss added to a ridge/CGL field. This separates report weighting from relational representation. |
| Relational-feature/native-loss ablation | The same F0+HW field, fitted on native/centered RNA residual loss rather than report contrasts. This separates relational representation from task fitting; it is an ablation, not a third candidate. |
| Contextual direct program head | SPARC-like neighbor conditioning, same encoder and two-sided context; trained program scores then regional aggregation. |
| Contextual direct report head | Region/pair sets, mask/support descriptors and the same pair/neighborhood information; directly predicts the fixed molecular contrast, with reversal augmentation or antisymmetry allowed. |
| COAST-style relation fitting | Matched absolute/difference heads and context; retain a consistent-node-difference version where algebraically distinct. This challenges relation supervision rather than a weaker point-only baseline. |

These are transparent matched adaptations, not reproductions of published scores. Strong contextual heads receive reasonable capacity and tuning; they may use full legal native labels and the same within-span report augmentation. No weak no-context head or withheld pairing rights may serve as the decisive comparator. All arms share frozen image features and cached graph/query operators; charge feature extraction, mask creation, fitting and full inference rather than compare only the final linear solve.

Priority in the first card is A/B, the contextual direct report/program heads, CGL and the two loss/representation controls; composition is the biological explanation check. Ridge is the baseline/identity limit, and the matched COAST treatment tests the closest relation-supervision alternative. Keep one representation and one context rule across these arms, with no backbone or architecture search.

**Finite first test.** Freeze patient/source grouping, support/masks, program, transform, query bank, one graph/context rule, feature dimensions, tuning opportunities and total resource ceiling before outcomes. Bound each family to at most six fitting-role configurations and one deterministic linear fit per configuration; give nonlinear controls comparable reasonable opportunities. Actual time/memory bounds require the separate measured resource pilot/card, not an invented figure here. The first analysis estimates patient-equal squared program-contrast error and records per-patient meaningful-direction/magnitude decisions, wrong claims, abstention and unavailable truth. Use the same prospective decision rule and margin for every arm. This is an adaptive development headroom screen, not a calibrated release or real-S5 completion.

**Advance A only if** it improves the prespecified patient-level program contrast and useful-report endpoint over every genuine matched control, including B/direct contextual reports, beyond a prospectively justified useful effect without excess wrong reports. The effect threshold/uncertainty decision is set from scientific tolerance and fitting-role variation before evaluation; none is fabricated now. A loss-only gain without report gain is insufficient. If improvement is fully reproduced by report-weighted CGL or by the direct contextual head, record that explanation and reject the claimed relational-field contribution. If A loses specifically to B, stop A and bring the direct-action scope decision to root/user. If all image models fail the meaningful report, revise the information/task assumption instead of adding another covariance penalty or module. An uncertain tiny-patient result stops automatic scaling and requires a specific new dependency, not favorable seed or endpoint search.

After a credible initial effect, a frozen predictive pipeline can use the same independent-patient max-report-error calibration for all arms, with q=infinity if insufficient calibration support. That subsequent risk test is necessary for N3 release claims; a full confirmation/calibration campaign is not a prerequisite for this honestly limited initial screen. M1 releases make no purchased assay action or physical assay-savings claim.

## Data dependency and attribution

Latest root evidence has H&E-source labels A1/B1/C1/D1/E1/F1/G2/H1, **eight source groups, not independently validated patients**, and no verified micron scale. The prior reader is obtaining only the seven missing corresponding H&E/count pairs (about80.7MB) and header/ID QC; no endpoint or fit is authorized. This construction neither searches for more data nor treats that acquisition as scientific feasibility.

The minimum dependency is a frozen small local patient/source crosswalk, verified counts/marker panel and H&E/count registration, H&E-only tumor/stroma regions, sufficient native boundary pairs, and a common lawful image encoder/context. The existing B1 label receipt alone cannot establish multiple independent patients. Native-grid adjacency may be documented while physical scale is unresolved, but micron distances or physical report-support claims need the actual assay mapping. If patient independence cannot yet be verified, grouped descriptive development is labeled accordingly; it cannot be upgraded by spot count or repeats. Root can resolve these specific dependencies and select the prospective candidate/card; no new broad audit is needed by this reader.

Sources used for construction: [CGL and COAST full-read evidence](../../literature/refresh_20260929/FULL_READ_CS_2026_v001.md), [Concept VST full read](../../literature/refresh_20260929/CONCEPT_VST_FULL_READ_v001.md), [SPARC full-read evidence](../../literature/refresh_20260929/FULL_READ_PRIOR_2026_v001.md), and [C17 completed negative diagnosis](C17_POST_RESULT_METHOD_DIAGNOSIS_v001.md). CGL contributes centered-error fitting; COAST relation supervision; SPARC contextual direct programs and T-cell/TGF-beta localization; Concept provides signature-focused prediction/explanations and the importance of an unselected panel. The incidence-graph integration and antisymmetric parameterization are standard mathematical tools adapted here; no priority/theorem/efficacy claim is made. The independent mathematical critique corrected the baseline anchor, derived the ridge/centering/program equivalences and identified projection and coupling failure cases; agreement is not scientific validation.

**Deliverable boundary:** exactly two algorithm hypotheses, A recommended for the smallest current-scope falsification and B retained as a genuine direct-action alternative. No successor card/run, model efficacy, Nature Methods attainment, independent confirmation or M2 switch is established.
