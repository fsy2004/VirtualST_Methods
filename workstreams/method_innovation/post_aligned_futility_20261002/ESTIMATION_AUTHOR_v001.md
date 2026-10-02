# D146 patient/source estimation author: NONE

Status: FROZEN SOURCE REASONING; no successor method nominated, no scientific validation or execution release. Root alone owns core/source/cards/Git. This author owns only this ignored report. Requested gpt-6.1-sol / ultra is inherited from the assignment; independent runtime identity is unavailable. The other D146 author's report was neither read nor discussed.

## Disposition and consequential assumption

**Recommend NONE from this lane in D146.** I examined one consequential assumption: a shared patient-within H&E response is portable, while patient-level expression offsets correlated with the image distribution confound its pooled estimation. A within/between nuisance-profiled field is a mathematically admissible conventional estimator. On the aligned all-valid case its purported decomposition is exactly available to a same-information context-native regression with the induced penalty. On the actual valid-versus-ALL contract, a genuine extra difficulty is learning the all-image absolute level from selected valid labels without target RNA. No supplied evidence identifies patient-level confounding or label selection as the cause of the observed harms, and no justified correction beyond ordinary profiling/context regression survives here.

This conclusion combines mathematical absorption with an unsupported consequential assumption; it does not reject an estimator merely because it is conventional. An established transfer could still earn an important increment through a demonstrated task defect and meaningful advantage. Those ingredients are not established by this source round. NONE is this author's entry recommendation, not a universal impossibility, empirical failure of hierarchical methods, retreat from N3, or automatic endorsement of the other lane.

## Actual evidence and unchanged meanings

PLAN4.82 and D146 record a valid utility negative: D145 ONE EXIT0/no retry, 37 accepted fits (15 baseline, 22 ALIGNED28), 24 predictions and all eight held native fields. Fixed-V6 mean MSE is .35252191113655723 versus the original selected strong ROW .230062252932589; relative gain is -.5322892245163329. E1/F1/G2 improve, A1/B1/D1 harm: three wins fail >=4/6, and the mean fails >=10%. Exact estimator/menu and 66 unused slots are CLOSED_ADAPTIVE_FUTILITY/CLOSED_NO_RETRY.

NATIVE28, EDGE_GAUSSIAN_FINITE and NEIGHBOR_GLOBAL_NATIVE_FINITE remain NOT_COMPUTED_UNKNOWN. The actual result is pinned by the protocol as HISTORICAL_ASSESSMENT_REAL_RESULT_v001.json, SHA256 791a88bf7c9ff79511eaff7b0be66c3f8731c4cf44fee3e6163656f7dc96ae4d, 61,418B. I did not independently open that result or its fields. The full-read live PLAN/STATE/D146 and protocol are the evidence intake for the recorded outcomes; no independent numerical verification is claimed.

The older aligned REAL V1 is distinct ONE EXIT1/zero fit/103 unused closed at a comparator semantic entry fault. It is not the 37-fit assessment. Relative-risk V2 retains .13582492695503426 versus .23006225293258906 and 40.96% adaptive mean gain, but two wins/four harms fail its conjunction; three fresh controls remain UNKNOWN. Guarded first-fit gap rejection is computational uncertainty, zero utility, failed coefficients absent and no sole-cause diagnosis. All 18 ledger families retain their exact identity/finite-negative/deferred/untested meanings and closed budgets. In particular, patient-relative weighting, report-weighted affine fitting, raw-band guards and aligned cycles are not reopened by this report.

The sign heterogeneity is compatible with many explanations: source-specific biology, image informativeness, representation restriction, nuisance estimation, ordinary variance, clipping or model misspecification. It identifies none of them. No cycle-cause finding is possible without the three fresh controls. Fit/resource acceptance is not efficacy or full comparison cost; this author provides no matrix, field, RNA-statistic or equation audit.

## Estimand, fitting and deployment

The object remains one query-independent native fraction field. Preserve the existing arithmetic: report units are first computed as 5000*(CD3D+TRAC)/the entire published section-specific feature-catalog total; native y is those units/5000. Both marker values and total must be finite and total>1; invalid native labels remain NaN. There is no log transform, support deletion, favorable signal filter or denominator change. The final output is f=clip(f_raw,0,1) once, followed by beta=5000*a'f under the frozen H&E-defined report operator. Raw zero-mean algebra need not survive clipping.

All eight held fields and fixed V6 A1/B1/D1/E1/F1/G2 remain. C1's required low-library report and H1's missing primary operator remain unavailable; lawful valid native rows may supervise. Exact inner F6/outer F7 roles and tuner B1 for held A1, otherwise A1, remain. This is already adaptive development on one HER2ST source with unconfirmed independent-patient mapping and UNVERIFIABLE encoder pretraining.

For the decomposition examined below, x is only the existing full embedding plus the four frozen H&E metadata features; m_p is an ALL-image H&E mean. Every fitted image scale, response scale, mean model, coefficient, covariance or hyperparameter would be learned inside its exact F role. Training may use F-valid RNA to estimate an F-only nuisance, explicitly labeled as such. Deployment sees complete target H&E and F objects only: no target RNA, validity, library size, molecular compartment, target label mean, target-fitted nuisance or report query can change the field. More image sites, repeated seeds or pair labels do not create independent patients.

## One direct transfer examined: within/between nuisance profiling

This is an analytical examination of the single assumption above, not a second proposal or executable specification. Let p index F source individuals, V_p the valid training rows, n_p their count, X_p their image-feature matrix, xbar_Vp its row mean, and ybar_Vp the valid-label mean. Begin with the standard additive working model

    y_pi = alpha_p + x_pi' theta + epsilon_pi.

Its intended claim is limited: estimating a shared within-patient association theta can be less sensitive to arbitrary patient offsets than pooled regression. It has no causal meaning. If the offset is actually a molecular phenotype that changes the morphology-expression relationship, a shared theta is misspecified.

Profiling an unrestricted F-only alpha_p from patient-equal squared loss gives

    alpha_p(theta) = ybar_Vp - xbar_Vp' theta;
    J_within(theta) = mean_p [ ||C_Vp y_p - C_Vp X_p theta||^2/n_p ]
                     + lambda ||theta||^2.

Here C_Vp removes the valid-row mean. Positive ridge can define a unique finite fit, but neither profiling nor uniqueness establishes transfer. Crucially, alpha_p cannot be fitted from RNA in a held patient. A lawful deployable version needs an F-learned image-only level function g(m), for example a linear g, and predicts

    f_raw(pi) = g(m_p) + (x_pi-m_p)'theta,
    m_p = mean_ALLp x_pi.

The histology-specific modification is exactly this ALL-image centering plus an image-only absolute-level anchor. It preserves one coherent field and the RNA-blind contract. It does not supply new molecular information or identify a hidden patient nuisance.

### Exact all-valid absorption

When V_p=ALL_p, m_p=xbar_Vp, so the native patient-equal loss decomposes exactly as

    mean_Vp (y_pi - g(m_p) - (x_pi-m_p)'theta)^2
      = ||C_Vp y_p - C_Vp X_p theta||^2/n_p
        + (ybar_Vp-g(m_p))^2.

For g(m)=b0+m'gamma, the same field is

    f_raw = b0 + x'theta + m'(gamma-theta).

It is therefore in the ordinary full [x,m] affine native family. With the induced penalty lambda_w||theta||^2+lambda_b||gamma||^2, joint fitting separates into the same within fit and between fit. A direct [x,m] treatment using that transformed penalty reproduces the whole estimator. This is an exact identity, not a claim that the earlier .01-ridge baseline used that penalty, nor an empirical finding that its selected performance equals this unrun estimator. Giving the proposal a different penalty from the direct treatment creates an ordinary estimation choice, not an information or mechanism increment.

The algebra resembles correlated-random-effects/within-between regression. Historical priority, a primary theorem, implementation or license for that attribution was not verified here. The identity above is a hand derivation under its explicit model and matching conditions.

### Valid-versus-ALL difficulty is not solved by renaming the center

In the actual contract, define delta_p=xbar_Vp-m_p. For the same lawful deployed field, the exact valid-label fitting loss becomes

    ||C_Vp y_p-C_Vp X_p theta||^2/n_p
      + (ybar_Vp-g(m_p)-delta_p'theta)^2.

The second term couples theta and the level predictor. Training a separate level model on ybar_Vp while deploying an ALL-centered correction ignores delta_p'theta. Correcting its F-only target to ybar_Vp-delta_p'theta is a legitimate conventional profiling/context regression choice, but requires its own prospective fitting definition. It is not permission to use target validity to compute a held delta, and it is not proof that the corrected mean represents the all-image population.

If E(epsilon|x,p,valid)=0 fails, F-valid means need not identify an all-image absolute level even after this algebraic correction. Two underlying all-site label laws can agree on every observed valid row and permitted H&E while differing on unobserved native labels. No RNA-blind predictor can distinguish that construction. The current source record provides no test demonstrating that this nonrandom-selection problem exists, no independent label-measurement reference identifying it, and no target-RNA-free correction. Fitting-selection uncertainty stays explicit; no new assay or cohort is requested.

An arbitrary flexible g or patient-conditional theta(m) moves directly into the deferred CS_PATIENT_CONDITIONAL_FIELD/marginal-transfer KRR and conditional DeepSets family already preserved in the ledger. Adding covariance estimates or a random-effects likelihood without an independently justified noise model is conventional generalized least squares/hierarchical estimation; it does not turn these residuals into biological state or technical noise. This report nominates neither extension.

## Strongest opponents and an adverse case

Any eventual test of this assumption needs the immutable selected strong ROW, not the fixed nuisance cache. It also needs the exact direct within/between [x,m] treatment with the induced penalty and F-only level construction; an alias cannot count as a new winning arm. The simplest explanatory opponent is full patient-equal point/context native ridge with the same features and matched fitting information. If a genuinely nonlinear context correction is proposed, a same-information finite Gaussian conditional-native/KRR treatment is indispensable, rather than a weakened local-only model. Those conventional treatments are eligible even where the old exact finite menus are closed; eligibility is not a released fit budget or a result.

The ledger already gives full pooled/interaction ridge and Gaussian KRR on [x,m] as the absorption treatments for patient-conditional coefficients. The D140 critic's limited primary reading describes marginal transfer using an unlabeled task distribution. I used that critic's source account, not the primary paper or its theorem. No claim is made that its independent-task guarantees hold here. The D145 uncomputed native and nonlinear controls remain UNKNOWN, and none is silently dropped because the aligned candidate failed first.

A simple adverse construction defeats the portable-within assumption. Each patient has the identical permitted image bag x=(-1,+1), with m=0 and all rows valid. Let its interior labels be y=(.5-b_p,.5+b_p), where b_p is +a or -a, 0<a<.5, independent of that identical bag. Balanced F sources yield a common within slope zero; image-only g(0) cannot tell the held sign. A signed contrast a_report=(-1,+1)/2 has beta=5000*b_p, while the common estimate gives zero. This is a hand counterexample to recoverability of patient-specific slopes from the declared information. It is not an HER2ST observation, simulation, replacement report operator or claim that every pooled model fails equally.

The same issue can occur with a true biological patient offset rather than a nuisance; raw signed contrasts may cancel it, but final clipping can make level errors alter the report. Profiling an F intercept has no universal report-safety property. Conversely, if a shared within response really holds and offsets are predictably image-associated, the conventional direct estimator can benefit. Neither adverse nor supportive construction determines the actual cause of V2/D145 outcomes.

## Minimal decisive real falsifier and stopping boundary

No D146 scientific invocation is nominated. The current exact identity already supplies a cheap entry falsifier: require a proposed profiled field to differ from the matched direct [x,m] estimator under the same induced objective, penalty, F roles, ALL centering and clipping. If it is exactly equal, a claimed >=10% advantage over that indispensable direct treatment is impossible; do not open an efficacy run to rediscover the identity. Changing only penalty units, name or stage order without a consequential task assumption does not resolve this source-level closure.

If later evidence justifies one materially distinct lawful estimator, the smallest decisive real screen would be ONE new, separately prospective adaptive invocation, two fixed tuning slots, exact F6/F7/tuner roles, all eight native fields and unchanged V6, with ROW first and at most the necessary direct/simple/context controls fixed before outcomes. One fixed estimator and one finite control configuration per arm, no architecture/seed/feature/support/endpoint search or post hoc fallback. New source, numerical acceptance, resource/counter and fit ceilings must be derived before that invocation; no 66/103/115/80/163 or other closed headroom is transferred here.

Against positive ROW mean and each indispensable opponent, require strictly lower fixed-V6 mean MSE, >=10% reduction AND >=4/6 strict patient wins. Failure closes that exact estimator/menu; incomplete controls or uncertified/missing roles/data/cap exhaustion gives uncertainty and closure without retry. All C/H unavailability, raw/clipped fields, patient harms and physical costs remain visible. A pass establishes at most adaptive finite-estimator utility on the already-used source, not that offsets are nuisance, a cause of prior harms, external transfer, calibrated risk, assay savings, full N3 or journal suitability. This paragraph specifies a finite discriminating design boundary, not an allocated new campaign or a substitute for a separately exact estimand/algorithm card.

A mechanism claim would additionally require F-only source-held predictions demonstrating that offset profiling changes estimation in the prespecified direction beyond the matched conventional treatment. Repeated outer labels cannot become untouched confirmation. Independent-patient/source mapping and pretraining remain unresolved; ncal=0, no untouched confirmation and no realized physical measurement-cost evidence. Persistent N3 clear increment AND meaningful explainable advantage remains unmet.

## Precise literature gap for root, not a search expansion

No new query or primary page was used. NONE does not depend on a literature-completeness claim. Root need not spend its two D146 queries to establish the displayed identity.

If root challenges this closure, the precise gap is a primary result or method that learns a deployable all-image mean/shared within response from a handful of labeled source patients and a wholly unlabeled target image bag when valid RNA sampling is selective, while preserving target amplitude. It must go beyond ordinary [x,m] correlated-random-effects/context regression and the already-recorded marginal-transfer estimator; an invariance slogan or generic extra capacity is insufficient.

At most two targeted questions, not an authorized search by this author: (1) primary within/between or correlated-random-effects treatment with arbitrary group offsets and an unlabeled-group deployment rule; (2) the already pinned marginal-transfer primary lineage, specifically its identical-conditional/task-independence assumptions and whether it covers outcome-dependent label validity. The pinned source location in the old critic is https://jmlr.org/papers/volume22/17-679/17-679.pdf. Its exact sections and current version must be checked by root if used. New citations, theorem applicability, license and 2026 competition beyond the existing source record remain UNKNOWN. Old exhausted searches stay CLOSED; only root's independently registered D146 max2 targeted queries/2 primary pages could be used.

## Actual read, action and publication accounting

Mandatory recovery was completed before substantive reasoning, excluded from this author's research-subject envelope but charged as actual I/O: USER_RESEARCH_PROMPT.md 32,877B once (entire); PLAN4.82 43,626B twice (first tool output truncated, then entire untruncated); AGENTS.md 11,109B once (entire); STATE.md 10,979B once (entire); D146 protocol 4,492B once (entire); DECISIONS.md 310,840B once at the time of reading (full bytes read, only complete D034/D146 text extracted). Recovery totals: six unique documents, seven byte reads, 457,549B. Entire DECISIONS text was not exposed. Initial recovery-read hashes were not measured, so no later hash is falsely attached to those earlier bytes.

Root subsequently supplied documentary PLAN/search and DECISIONS newline-preservation clarifications. They changed no method/budget/roles. I did not reread those subjects for the clarification; the observed PLAN version/bytes above are preserved rather than silently replaced by a later source hash.

Research source intake: three unique documents, six byte reads, 109,678B, under 10 documents/2MiB. INTEGRATED_METHOD_FAMILY_LEDGER_v001.md was read entire once and reread once only for SHA (2*13,508B), SHA256 c618f32d941079aa14a5ae88cf5d1056afcbb0daa6fce05fb291eae80806f1a9. LANE_A_REVISION_v001.md was read entire once and reread once only for SHA (2*18,098B), SHA256 c19bd649b724fe63ccafd3e35a27596e6ccf8cd6e9b06343b845e9455a9ad432. INDEPENDENT_CRITIC_EVALUATOR_v001.md was read twice (2*23,233B; aggregate output truncation then entire untruncated/hash), SHA256 bec04df4153719b9e817157954b029954f287d8ed4d7aa583467ac66a74624c6. Hash reads and duplicate recovery reads are charged, not deduplicated away. Total prepublication source-byte reads: 13/567,227B. Counting the mandatory protocol as a research subject as well would still be four unique subjects and 114,170B.

No original/selected payload, RNA, numerical/statistical/model/field object or geometry was opened, stated, hashed or decoded. Project/scientific imports, code execution, tests, callbacks, oracles, RESOURCE, fit/forward/solve/decomposition/saved numerical audit, web/server/install/download/automation/Git/core/card/source writes: ZERO. Helpers performed only source reads, SHA/accounting and this publication. No memory file was used.

The measured source-hash helper body used .0545216 wall seconds, CPU delta reported 0.0 seconds at available clock resolution, process peak working set 90,329,088B; its command wall was .6709696 seconds. Earlier source-read helpers did not measure CPU/peak memory; no complete helper or orchestration compliance certificate is asserted. Complete LLM/tool/orchestration resource accounting is unavailable. Publication helper measurements and exact final SHA256/bytes are emitted separately after CREATE_NEW and byte-for-byte readback, avoiding a circular selfhash.

Publication: one UTF-8/no-BOM report, one final CREATE_NEW write, one exact readback/hash, no extra JSON/script/core file and no replacement. This final report is the only generated draft; its actual byte count must be <=24KiB. No second hypothesis, revision menu or sibling imitation was produced. Source reasoning is not scientific validation. At final freeze: pending writes ZERO; no future edit or execution is reserved by this author.