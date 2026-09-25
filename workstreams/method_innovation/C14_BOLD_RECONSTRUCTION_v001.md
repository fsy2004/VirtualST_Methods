# C14: learn which shared field errors matter to molecular reports

2026-09-26 Asia/Shanghai. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. Owner: `/root/c14_bold_reconstruction`, dispatched as Astra6 ultra; separate runtime model/effort telemetry is unavailable. Design only. Mandatory recovery finished at 2026-09-25 18:14:42 UTC. This document and its companion JSON are the only owned files. No source import, numerical run, new field, network operation, core/Git edit or data acquisition occurred.

## Decision

Implement **report-targeted native error-law tilting**, a small learner that changes the relative plausibility of complete native expression fields using the molecular errors they induce. Retain a native-data anchor and compare against flexible native and direct report estimators. Its central hypothesis is a finite-sample estimation effect: scarce independent patients should be used to distinguish shared errors that change regional conclusions, while retaining the native information needed by new combinations. This is a proposed adaptation of composite proper scoring, exponential tilting and selective reporting; it has no established novelty, superiority or biological-effect claim.

The next executable step is the exact C14-A1 implementation card below. A learned-effect experiment also has a fixed estimator, reporting rule, controls and gates, but its **source-bound common-predictor/particle/patient/query manifest is missing**. That is a genuine scientific release dependency. Do not substitute C12's supplied true law, reused R0 folds, a favorable new generator or the desk witness. The implementation can be completed while the hub resolves that manifest. No user stage approval is needed for this ordinary authorized continuation.

## 1. What is being reconstructed

Three distinct layers must remain separate.

1. **N3 M1:** useful regional molecular magnitude, gradients and measured heterogeneity on new patients, from one common native field, with explicit patient error risk and physical support cost. H&E-only deployment and lawful independent RNA supervision remain unchanged. M2 assay-assisted updating is separate.
2. **C13's mechanism:** complete a local failure-mask DP state using a compatible external incumbent. On the seen m16 instance it generated 30,312 completion proposals and accepted none; all five primary outputs had U=63.31, risk=.0375, cost120 and zero nonleaf utility. This is negative evidence about that actual operational mechanism.
3. **C13's allocation contract:** every arm waited for all four epsilon settings times three greedy penalties plus exchanges. At m32 the shared stage consumed1.0077895s, so no timed arm ran. Those twelve sweeps are not a scientific necessity. Removing them would change the benchmark, not turn C13 into a success.

The separate m32 reference has feasible native-replayed U=354.855, risk=.045 and cost512, with zero nonleaf utility. Its matching numerical upper bound is solver evidence, not an independently proved global optimum. The m16 reference is similarly all-leaf. Two entries do not prove universal leaf optimality; they do show that continuing this additive leaf-rich optimizer benchmark is presently a poor route to the broader molecular-use claim. Another exact local acceleration could merely move the same frontier-growth or objective-alignment bottleneck. No old result, threshold, cap or held seed is changed here.

Actual evidence read: both hub C13 native replay JSONs, the C13 independent review and implementation result, execution ledger, source freeze, C12 native compiler lines1-191 and complete scientific contract, C13 design's mechanism and next-card sections, B08 M1/M2, and C10's source/read-limit and identity discussion. This is not a new source audit or independent array replay.

## 2. Generate three different objects before choosing

| Object | Executable change and potential molecular action | Absorption / adverse case |
|---|---|---|
| A. Conditional native density with shared residual modes | Fit `p(Y|X)=sum_s w_s(X) k(Y,Y_s(X))` by native log score; answer every query on the same particles. A multimodal field may preserve a large contrast or heterogeneity report that a Gaussian summary rejects. | A sufficiently flexible native mixture already implements this. C6/C7 supply no stable target benefit from another density-first model; fitting extra modes without a decision mechanism is insufficient. |
| B. Decision-relevant common-field error law | Keep full particles, but learn their weights through the correctness of *joint molecular reports*, with a native anchor. This can change cross-patient confidence order and which report survives calibration, rather than only reorder local search. | Selected. Finite event labels identify only projections of the weights. A flexible native/event-augmented estimator may absorb the benefit. The anchor and explicit query-span audit below are mandatory. |
| C. Explicit global report or measurement decision | Optimize a global allowed-error envelope, or choose measurements separating conclusion-changing fields: `max_S E[u(S,Y)]` or `max_A E[resolved conclusions after A]`. | The known-law envelope route is already SET-DP; the latter changes to M2 and needs a separate information/assay protocol. Neither supplies the missing learned M1 effect here. |

Only B is advanced. A is its required rival, not a second development branch. C is retained as a boundary, not another solver repair.

## 3. Exact learner

### 3.1 Input and role contract

For patient p, the lawful input packet contains histology-derived point field `mu_p`, native support IDs/areas, the declared measured expression transform and fixed programs, and K complete native particles `Y_ps` with positive base weights `pi_ps` summing to one. All are created by one predictor frozen independently of weighting-fit, tuning, calibration and evaluation patients. K is fixed, at most64. This prospective implementation ceiling accommodates the39-point unchanged-C7 construction below; it is not a post-outcome scientific revision. Particle identity has a documented generating meaning; equal array indices alone are not anatomical alignment. No patient RNA enters its own particle construction, regions, features or report bank.

The particles are an explicit supplied-model dependency. This design does not quietly synthesize them by transporting R0 residuals across unmatched tissue grids. Native point values, capture-noisy measured expression and biological state remain different objects. A particle may be a model hypothesis and need not equal any patient's truth.

The first downstream comparison may consume a cached common predictor packet only if its construction cost, hardware and provenance are recorded separately and supplied identically to every arm. Its one-second endpoint is then explicitly downstream reporting latency, not end-to-end H&E latency. Charge packet reading, native predicate/descriptor construction and private reuse to each arm; charge any newly performed common field construction equally and to total resources. This cannot be compared as a faster C13 pipeline, whose original builder-inclusive timing remains unchanged.

The common bank has at most64 named report proposals and at most64 distinct atoms per patient. An atom is a declared signed linear magnitude/gradient statement, or area-weighted population variance statement, with exact support, program, threshold and equality convention. A gradient can have several atomic components; each component has a unique identity. Reports count distinct questions, replace interval refinements rather than count them twice, and have audited native support-union cost including reference supports. Every proposed atom holds on `mu_p`, a shared consistency witness. Query construction depends only on X/geometry and the independent predictor. Operator normalization order is frozen.

For a report j write `g_pj(Y)=1` when all its atoms are true, and `a_pjs=g_pj(Y_ps)`. Individual atomic truth is retained for expected correct-question utility. Bank selection, fields, weights, programs and native anchor scale cannot be chosen from final calibration or evaluation RNA.

### 3.2 Fixed descriptor sharing

Use a 3-vector `phi_p`: intercept1; median standardized signed nominal margin over the distinct atoms; and `log(1+total physical support area)`. An atom's standardizer is the larger of its weighting-fit MAD and1e-6 in the declared measurement units. The truth thresholds themselves never change. Nonintercept patient features are centered/scaled with weighting-fit patients only; a constant feature becomes zero.

For each particle use six descriptors `psi_ps`:

1. area/program-weighted mean standardized native displacement from `mu_p`;
2. area/program-weighted mean squared standardized native displacement;
3. fraction of distinct magnitude atoms false in that particle;
4. fraction of distinct gradient atoms false;
5. fraction of distinct heterogeneity atoms false;
6. fraction of the named complete reports false.

Absent atom types give zero and fail the later applicability screen. Native displacement scales are per-program MAD residual scales from weighting-fit patients, floored at1e-6. Descriptor centering/scaling uses weighting-fit patients and their base-weighted particles only. All raw inputs, descriptors and augmentation labels are supplied to every control. An 18-parameter matrix Theta gives

`w_ps(Theta) = pi_ps exp(phi_p^T Theta psi_ps) / sum_t pi_pt exp(phi_p^T Theta psi_pt)`.

Thus the model shares parameters by what an error field does, rather than learning a free coefficient for every region or report. It is still one coherent mixture of complete native fields. This coherence is algebraic, not a guarantee that the mixture is the true conditional field law.

### 3.3 Native-anchored report objective

Let `b_pj=g_pj(Y_p)` and `q_pj(Theta)=sum_s w_ps a_pjs`. Use the equal-patient, equal-report binary composite log score

`L_event = mean_p mean_j [-b_pj log q_pj -(1-b_pj) log(1-q_pj)]`.

For numerical stability use `q_delta=(q+delta)/(1+2delta)`, delta=1e-8, in fitting only; deployment scores use q itself. This smoothing and its gradients must be identical for all event controls.

Retain a full-native anchor

`L_native = mean_p [-log sum_s w_ps exp(ell_ps)] / d_p`,

where the division by native dimension is inside each patient's mean contribution, and `ell_ps` is the complete Gaussian-kernel log density of observed Y_p around Y_ps with the common per-program MAD scales above. Compute log-sum-exp, not exponentiated tiny densities. This is a **smoothed native scoring anchor** for a finite-particle estimator; the point-particle event probabilities are not exact event integrals of that Gaussian density. No generative-likelihood equivalence or coverage theorem is claimed for this hybrid score.

Fit

`Theta_hat = argmin [L_event + .01 L_native + lambda ||Theta||_F^2/2]`,

with lambda in `{1e-4,1e-2,1}`. Each fit uses bounds[-8,8], SciPy L-BFGS-B, exact analytic gradients, max300iterations, `ftol=1e-10`, `gtol=1e-7`, and three fixed starts: zero, `+.02*cos(1..18)`, and its negative, reshaped row-major. For another coefficient count use the same formula through that count. A start is eligible only if the optimizer returns success and parameters, objective and gradient are finite and bounds hold. Retain the lowest objective among eligible starts; ties within1e-10 choose smaller norm then lexicographic coefficients. Ignore a failed start's numerical incumbent but retain its receipt. No eligible start makes that fit invalid; if any required ridge/arm fit remains invalid, stop before calibration/evaluation. All starts and failures count. The optimizer supplies a stationary numerical solution, not a global minimum certificate. Select lambda by mean tuning-patient report log score, ties favor larger lambda. No final-calibration utility is used in fitting or selection.

The .01 anchor is a prospective design choice, not an empirically optimized number. The pure-native same-parameter ablation is required control2. Event-only fitting is used only in the literal identity/nullspace fixtures; it is not an additional scientific arm or discretionary ablation sweep. The scientific comparison has exactly six estimators: candidate plus controls1-5.

### 3.4 Identification and legitimate new queries

At fixed X, let A contain report-event vectors and append a row of ones. Event-only fitting cannot distinguish two simplex weights w and w' with `Aw=Aw'`. A new event vector h has the same probability for all such weights when `h` belongs to the row span of A; outside it, equality is generally not identified. Boundary-constrained feasible sets can add special cases, but are not presumed.

Full native particle values make a new union's truth *computable*. They do not identify its probability from old event labels. The native anchor uses additional information and picks an estimator; it is not a universal identification theorem. Record, by SVD tolerance `1e-10*largest singular value`, whether each withheld query-event vector lies in that span. Report maximum residual and test conclusions separately inside/outside the span. Out-of-span success is empirical generalization only. Failure on out-of-span events revises the learning assumption or narrows scope; do not silently suppress those queries after outcomes.

An exact important identity must be tested before science. With a fixed finite dictionary, unrestricted constant simplex weights, fully observed world labels and no regularization/anchor conflict, `w_s=n_s/n` fits every empirical event frequency and minimizes both native categorical NLL and event BCE. Renaming that fit is C11-style identity, not innovation. A source-bound experiment needs actual parameter sharing, finite-sample regularization or model mismatch; disclose which one is present. C12's supplied true probabilities offer no learned-weight advantage at all.

## 4. Exact report and calibration rule

Enumerate the fixed complete report library; do not solve C13's full antichain search. For each report compute `rho_j=1-q_j`, expected correct distinct-atom count `U_j`, and exact physical union cost. For each epsilon in `{.02,.05,.10,.20}`, choose the report with largest U among cost-feasible reports with rho<=epsilon; ties use smaller cost, smaller rho and canonical ID. Empty is always feasible. Deduplicate the four outputs. This finite-library interface makes report selection exact for **every** learner and removes search-allocation confounding. It does not claim to solve arbitrary reports or outperform C13 at its own optimization task.

All report enumeration, native predicates, descriptors and weight calculations are charged. No free learned cache, precomputed patient truth or uncharged seed is allowed. Common immutable tables may be shared only when their construction is charged equally. The old one-second benchmark remains frozen. For this proposed learned comparison also require every full report-layer call to finish within one second on one thread; if a deterministic procedure would exceed this, suppress its entire output and record the failure, never return a clock-dependent intermediate proposal. Calibration and evaluation use the identical complete deterministic algorithm and fresh per-patient cache semantics.

Proposal score is `s_j=1-rho_j`. On each independent calibration patient compute `T_p=max{s_j: an actually generated proposal j contains a false atom}`, with empty max=-infinity. At alpha=.05 use rank `ceil((n_cal+1)*.95)`, with q=+infinity if the rank exceeds n_cal. On a new patient choose highest-U generated proposal with `s_j>q`; use the same tie order; otherwise abstain. A wrong release implies `T_test>q`, giving the ordinary marginal rank bound under exchangeable calibration/new patients conditional on independently frozen fitting/tuning. This is not conditional-X or realized-calibration risk control, expected FDP, or an assay-saving guarantee.

For the fixed-library task the strongest report-selection control is the same exhaustive enumeration, so there is no cold-versus-warm solver handicap to exploit. If a later card restores optimization over arbitrary reports, it must include cold HiGHS, actually warm HiGHS and an adaptive portfolio with identical seed/cache rights and fully charged allocation; C14 grants no shortcut or new solver pass.

## 5. Conditional action witness and falsification

Let two binary latent variables be S, which changes a declared regional molecular signal, and N, which adds a native common offset. In two supports and two positive programs use

`Y_1=(10+10N+S, 10+10N-S)` and `Y_2=(10+10N+2S, 10+10N-2S)`.

Here rows1/2 are **programs**, and the two columns are native supports. The implementation must transpose this displayed program-by-support matrix if its API stores support-by-program values.

For the declared questions, program1 contrast>1 and program2 population variance>2 both hold exactly when S=1; the common offset cancels. This does not mean N cancels from arbitrary absolute-expression questions. A gradient fixture can use successive supports with a declared linear contrast and the same offset cancellation; the two-support witness itself makes no gradient-effect claim.

Consider the deliberately restricted family `P_theta(S,N)=theta^(S+N)(1-theta)^(2-S-N)`. Native NLL has optimum `(p_S+p_N)/2`. Event loss has optimum `p_S`. For image stratum A with `(p_S,p_N)=(.99,.01)`, and B with `(.95,.99)`, native scores are .5 and .97, reversing the molecular reliability order. With an unnormalized discrete native anchor of weight.01, the event-plus-anchor optimum is `[(1+.01)p_S+.01p_N]/1.02`, giving `.9803921569` and `.9503921569`. This is a desk illustration of the scoring principle, not the continuous-kernel implementation's predicted result.

For at least19 exchangeable calibration patients at alpha=.05, a possible realized configuration has exactly one bad B report and all remaining T=-infinity. Then q is .97 for the native tied learner and .9503921569 for the event-anchored one. The latter can release A under strict `score>q`, whereas the former cannot. This is a possible action after the same calibration wrapper, not an expected-utility calculation or a guarantee conditional on that calibration configuration. One calibration patient would yield q=+infinity and cannot establish the example.

A flexible native model with separate S and N probabilities exactly absorbs this witness. It is mandatory below. If the real/native packet has no nuisance-versus-report conflict, or flexible native estimation matches the target effect, the proposed benefit fails. If the particle dictionary lacks a relevant field direction, no weighting can create it. If unseen query events lie in an event-nullspace and the native anchor is uninformative, their scores are not identified. These are central failure cases, not optional caveats.

## 6. Actual controls and attribution

Every arm receives the identical particles, base weights, native truth, descriptor tensors, report labels, query augmentation and exact selector/calibration rule. Fit only within the same patient roles. Apply the same three ridge values, starts, optimizer bounds and tuning score when applicable.

1. **Frozen base native law:** w=pi. No fitting. This detects whether tilting improves an already strong supplied predictor.
2. **Native shared tilt:** exactly the candidate's 18-parameter family, fitted by L_native plus ridge. This isolates the scoring change.
3. **Flexible native tilt:** logits `log pi_ps + phi_p^T Theta psi_ps + beta_s^T phi_p`, with beta for K-1 nonreference particles, fitted by L_native plus ridge on all free coefficients. This is an actual estimator that can untie mode identities; it must not be replaced by a universality statement.
4. **Flexible event-augmented native tilt:** the same flexible parameterization, fitted by `L_event+.01 L_native+ridge`. This tests whether descriptor sharing adds useful estimation beyond a stronger same-information event/native learner. It contains the candidate as a function class but generally has a different finite-sample estimate. Equal classes or containment do not by themselves prove equality; an exact copy with beta fixed zero is an identity check, not an opponent to beat.
5. **Direct shared report estimator:** ridge logistic BCE for each complete report and each distinct atom, using features `[phi, base probability, mean native-particle margin, margin SD, physical cost/B, atom count, C/G/H fractions, nonleaf fraction]` and all pairwise products with the nonintercept phi terms. Its global coefficients and report-specific intercepts are fitted with the same three ridge values and all native-derived labels. Complete-report probabilities score joint risk; atomic probabilities calculate utility. The same nominal-field witness and report bank ensure coherent *reported content*, although the probabilities need not come from a common field. Calibration remains valid. This is a genuine flexible query competitor.

A same-family event-augmented control with the identical loss, tuning and parameters is the candidate itself and must be marked IDENTITY. Do not hide the endpoint by choosing an artificially weaker augmentation grid. A positive result against native-only control2 but not controls3-5 is insufficient. If control4 absorbs the effect, report that the available event/native method already achieves it. Conditional-law oracle probabilities, when actually available, are diagnostics only and never fitted competitors.

For control5, the exact base feature order is `[1,phi2,phi3,p_base,mean_margin,sd_margin,cost/B,atom_count,fraction_C,fraction_G,fraction_H,fraction_nonleaf]`. Append `phi2*f4..f12`, then `phi3*f4..f12`, giving30 features with no duplicate intercept. A report's particle margin is the minimum standardized signed margin among its atoms; mean and SD are base-weighted over particles. An atom is a one-atom report for this calculation. Continuous nonintercept columns are standardized from weighting-fit patients, with each patient's object rows summing to one, and constant columns zeroed; literal proportions and intercept stay unscaled.

Fit two independent30-coefficient logistic heads, one on atom labels and one on complete-report labels. Each head has one additional intercept for every stable atom/report template ID except the lexicographically first reference ID, whose extra intercept is zero. The base intercept is free. All free coefficients, including intercepts, receive ridge and bounds. Each head minimizes equal-patient mean BCE over its own objects; use the common ridge choice selected by the corrected complete-report tuning score. Every template ID is distinct from patient-specific support IDs; the manifest binds its lawful cross-patient meaning. Fit uses raw logistic probabilities. At prediction, replace a complete-report probability by the minimum of that raw probability and its atoms' predicted probabilities. Apply this deterministic correction to tuning, calibration and evaluation, and save both raw and corrected scores. Do not differentiate through this post-fit minimum.

### Implementation pseudocode

```text
verify source, patient roles, common predictor, particle IDs, operator identities
fit all native scales and feature standardizers on weighting-fit patients only
for each fit/tune patient:
    compute native kernel log scores, atomic truth and complete-report truth
    compute particle event matrix and lawful phi/psi without that patient's RNA
for each learner and each of three ridge values:
    optimize from all three fixed starts; retain the lowest converged objective
select ridge by the independent tuning-patient event log score
freeze learner, standardizers, report family, quotas and complete input hashes
for each calibration patient:
    infer all complete report scores and choose at most four epsilon proposals
    compute T from the native truth of those actual proposals
freeze q at the specified patient-level rank
for each evaluation patient:
    repeat the identical complete deterministic proposal procedure
    choose the highest-utility proposal strictly above q, or abstain
save canonical chosen IDs, native truths, scores, q, cost and resources
evaluate paired utility, risk, query-type/scale and all predefined failure gates
```

## 7. Finite next implementation card

### C14-A1: implement the learner and decisive mathematical checks

After hub assignment, own only new `src/c14_error_law_tilt.py`, `tests/test_c14_error_law_tilt.py`, `experiments/C14_ERROR_LAW_TILT/` and a new implementation receipt. Do not edit C12/C13 source. Implement native truth inputs, descriptor standardization, all six estimators including the base law, analytic objectives/gradients, finite report enumeration, physical-union cost and four-proposal rank rule. API arrays must carry patient IDs, role, support IDs, particle/predictor/source hashes and canonical query IDs; no anonymous spot-row fit.

Exactly six deterministic fixture groups, no random/generated scientific field:

1. The positive offset witness above, its exact tied-fit optima and the ncal19 strict-rank action; include ncal18 giving infinity and equality causing abstention.
2. The unrestricted constant-weight categorical/event identity, including aliases and empty families.
3. An event-nullspace example: four particles indexed by `(S,N)`, old event S, new event N; w and w' with equal S probability but different N probability. The span audit must flag N, while full particles still compute its truth.
4. Native truth, gradient/variance order, physical support union, no duplicate/refinement reward, and exact library enumeration against explicit literal report lists.
5. Analytic gradients against central differences on one fixed tiny literal tensor at strict-interior parameters `.1*cos(1..d)`, step `1e-6*(1+abs(parameter))`; relative tolerance1e-5, absolute1e-7. These checks never cross bounds. Separately check projected-gradient signs at the two bounds with a literal quadratic, without finite-differencing the clipping operation. Fit and control identity at beta=0 must agree to1e-8 objective/probability tolerance.
6. Role/input rejection, fit-only standardization, complete-procedure timeout suppression and no calibration-dependent proposal construction. All-invalid/null report banks abstain.

Budget proposed to the hub: <=30 whole-process CPU seconds, <=90 external wall seconds, peak512MiB, outputs8MiB, one numerical thread, every attempt counted. One demonstrated implementation bug repair is allowed within that allocation with preserved failed bytes; no method or fixture revision to erase a counterexample. Freeze source/config/test outputs before science. Successful fixtures mean IMPLEMENTED, never an initial N3-effect pass.

### C14-L1: smallest source-bound learned-effect entry

This is a fully specified **prospective card template, not a release**. Its remaining unfilled fields below block outcomes. A common predictor and particles must predate the following disjoint patient roles:16 weighting-fit,8 tuning,39 final calibration,64 development evaluation. All labels are native measured fields; source-patient deduplication precedes assignment. Assign eligible patients by a source-stratified stable hash of patient ID and the literal salt `C14-L1-v001`, with any necessary source restrictions recorded before truth access. Insufficient eligible independent patients returns INPUT-INFEASIBLE; do not fill the count with spots, slides, model draws or reused folds. These are a finite minimal advancement design, not a power calculation or adequate final study size.

K<=64, the <=64 report library, native transform/program/scale and physical-cost cap must be supplied in a byte-bound manifest. Fit the exact methods above once; no additional hyperparameter, seed or patient extension. Three ridge settings times the stated starts are the complete tuning opportunity. The native-only and direct controls get the same report-based tuning criterion. Calibration rank is38 for ncal39. No source/predictor/feature revision after evaluation opening. Register fresh confirmation separately only after this development entry; none of41001/72001 or old closed contexts is released.

Primary endpoint: correctly answered distinct molecular questions per evaluation patient after calibration, at alpha=.05 and the common physical cap. Candidate must exceed **each of all five genuine controls** by at least1 correct question/patient and at least5% in mean, with positive one-sided paired patient-bootstrap lower bound at `.05/5`; use5000 resamples with PCG64 seed84001, quantile order statistic at rank `ceil(5000*.01)=50`. This is an approximate conditional-development uncertainty calculation, not a new exact risk theorem. Report all64 paired differences and abstention/wrong-question/any-wrong/cost results. Calibration/new-patient exchangeability supports the marginal guarantee; observed evaluation error and its exact binomial interval are separate evidence. Also require the one-sided95% Clopper-Pearson upper bound for any-wrong probability to be<=.05. With64 evaluation patients this is a stringent screen, not guaranteed by conformal marginal validity.

At least10% each of correctly reported candidate utility must come from magnitude, gradient and heterogeneity questions, and at least10% from nonleaf regional questions. All arms' distributions are reported. A missing type or scale makes this test uninformative for the full proposed claim; no post-outcome bank change. Report oracle/upper-envelope utility if it can be computed from a legitimately supplied law; otherwise do not invent it. If the report library's absolute utility ceiling cannot accommodate the one-question/5% bar above a control, stop as INSENSITIVE rather than manufacture easier questions or a new field law.

Proposed separate allocation within the existing cumulative science remainder, **not a reset or cap increase**: <=120 whole-process CPU seconds, <=300 external wall seconds,512MiB/32MiB, one thread, all fits/imports/failed attempts and evaluation/bootstrap charged. Read the live cumulative ledger before root allocation. No GPU/server/install/download is implied. First checkpoint after all learner fits on fit/tune roles, before calibration/evaluation; inability to fit within the cap is computational uncertainty, not a scientific loss. One demonstrated code repair before outcomes is allowed; an outcome-dependent method change requires a new version and preserves the failed entry.

Gate order: invalid input/truth/role/cost/procedure -> STOP-INVALID; missing source manifest or independent roles -> INPUT-INFEASIBLE; unresolved computation or missing report-type/headroom -> UNCERTAIN; exact identity/strong control matching -> ABSORBED or FAIL-ADVANCEMENT; valid informative completed comparison missing raw benefit -> FAIL-ADVANCEMENT; adequate raw benefit but failed uncertainty or risk screen -> UNCERTAIN; all conditions -> PASS-LEARNED-DEVELOPMENT in this supplied-predictor regime. A single entry cannot establish general new-query/source transfer, independent confirmation, biological heterogeneity or actual assay savings. Original real S5 closes only if the input is genuinely audited real-patient material and the corresponding claim has been tested; an artificial packet is labeled separately and cannot close it.

### Exact source dependency still preventing C14-L1 release

The hub must bind one manifest containing: lawful source/accession and source-patient IDs; common predictor/encoder/pretraining-overlap status and its fit patients; common native transform/programs; per-patient physical supports and independent particle-generation lineage/base weights; exact fit/tune/cal/eval IDs; the molecular rationale and canonical operator/report bank fixed without evaluation outcomes; physical-cost definition and cap; and immutable file hashes. Every item changes the experiment and cannot be filled by an implementer guessing from array shapes. R0's23 groups with fold-specific reused predictors and no final common calibration cannot be relabeled as this packet. Locating a packet or recording its precise absence is bounded enabling work, not authorization for an open-ended data campaign.

### Feasible earlier discriminator using the unchanged C7 native law

At the hub's request, `src/c7b_native_query_comparison.py` was read at geometry/fixed_fields/reports/law/generated_role/fit_arms/truth/selection and its full frozen config and comparison report. The repaired source hash is `5e1ae7e87cea8e98f9ac91b40bdadc7be604d80c7f5998ba9c6939a968f1c4ac`; config hash is `35af166e90365f450005f157e34add027b9e49e29ae3d335ea853ad0bd060aad`. Unlike C12, this is an existing conditional continuous native law with unknown fitted appearance scales, four context types, three Gaussian components and six native coordinates. It is therefore a feasible *narrow learned-action falsifier*, without designing an easier field law.

The actual seven C7 events are **all linear residual-tolerance statements** `|a(Y-mu)|<=tau`, including Q6's two-dimensional rectangle. There is no nonlinear spatial-variance report in that implementation. Its mean-zero residual tolerance is not automatically an above-threshold biological magnitude assertion. Retain the original reports/thresholds/cost2 and old failures if using that narrow test; it cannot satisfy C14-L1's heterogeneity/full-molecular-use screen and must never be relabeled a full N3 pass.

An exact next input-construction route is available for a separate hub-frozen C14-C7 card: give all arms the original geometry, known means/mixture weights/noise and the unchanged SUPPORTIVE(.8,.8), NULL(0,0), HOSTILE-TYING(.15,1.2) laws. Fit a common UNTIED-NATIVE base on an independent native dictionary-fit role by the original21-point grid and original penalty/tuning rule. Construct39 positive cubature particles: for each of three six-dimensional Gaussian components with Cholesky L, use its mean with conditional weight1/7 and each `mean +/- sqrt(7)*L[:,r]`, r1..6, with weight1/14; multiply by its component probability. This exactly matches component mean/covariance, **not tail or nonlinear-event probabilities**. Particle IDs are `(component,center)` or `(component,axis,sign)`. None uses a deployment outcome.

All C14 finite-particle controls must use that same packet. Add the original **actual continuous UNTIED-NATIVE likelihood estimator with analytic/univariate and Q6 conditional-normal quadrature scores**, using all native training information legally available to the candidate. It is a sixth genuine learned rival in this narrower test. Otherwise cubature error could be mistaken for a learning effect. Retain the moment-Gaussian continuous control as well; it matched the former candidate's operational metrics in8/9 old blocks. Any event-augmented continuous control whose integration is required must be implemented and charged or explicitly remain a release blocker, not silently omitted.

Before generating a new role, freeze the independent dictionary-fit role, fresh seed/role IDs, fit/tune/cal/eval counts, common-particle error audit, exact old seven-event max-bad selector versus the proposed four-report selector, and the complete control/gate/resource card. Those choices are **not** assigned to the A1 implementer. They change the comparison and cannot be inferred from the old source. The original C7 budget/seeds remain closed. The hub may prospectively register a separate card using the unchanged law under existing local authorization; this paragraph grants no rerun. A useful first checkpoint is whether candidate and exact continuous control actually change released content on those old query semantics at valid risk, with the original negative evidence preserved. If source analysis or a frozen bound shows no report-utility headroom, stop before new draws. Adding a nonlinear heterogeneity query later requires an independently justified new molecular query card, not a change to the native generator or a favorable threshold search.

This construction resolves the *availability* of an honest artificial input mechanism while leaving finite-particle approximation and the exact narrow comparison protocol as explicit next design dependencies. It does not resolve real-patient independence or the full C14-L1 packet. A1 can proceed immediately; the hub can complete the small C14-C7 card in parallel rather than start a broad data campaign.

## 8. What this handoff establishes

The hub's targeted primary update identified Raeth and Ludwig, [Decision-Aware Training for Sample-Based Generative Models, arXiv2607.01171v1, 1 July2026](https://arxiv.org/html/2607.01171v1). The hub reports reading HTML lines57-181: an energy-score anchor combined with downstream decision loss, with synthetic mode-weight/action tracking followed by real cost-sensitive tasks. This child received that bounded source account and did not open or reproduce the paper. It supplies direct attribution and a relevant strong-method overlap, not a novelty verdict. C14 uses composite molecular-report BCE rather than actual post-calibration decision utility; its finite-particle/kernel-density hybrid does not inherit the paper's properness or superiority claims. A subsequent source-bound comparison should preserve that distinction rather than calling the present design a new decision-aware-training paradigm.

There is an implementable changed learning objective, exact shared-error representation, post-calibration action witness, real estimator controls, explicit identifiability boundary and finite implementation/learned-test cards. The mandatory independent challenge from the hub corrected the calibration witness's required sample size and required the event-nullspace audit/native anchor; those corrections are incorporated. No learned advantage, field reconstruction accuracy, source novelty, initial pass or real S5 completion has been established. C13 remains closed and unchanged. The first useful next action is C14-A1 implementation in new files, in parallel with resolving the exact input manifest; do not spend another old-grid optimizer run to create a nominal pass.
