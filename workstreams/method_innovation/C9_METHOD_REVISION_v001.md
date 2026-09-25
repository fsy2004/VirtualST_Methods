# C9A: learn a common regional order, then calibrate its selected molecular report

2026-09-25. Astra ultra method task 01a0d6d3-336f-73f0-a5ac-e74e7b11c480. Design only: no generated outcome, scientific implementation or experiment. This specifies one candidate and one prospective comparison for the hub to freeze in a separate execution card. It does not report an initial pass.

## 1. Revision and original N3 alignment

**Replace magnitude-distribution fitting for this initial subproblem with image-conditioned full-order likelihood on the native regional molecular field. Select one coherent directional gradient before calibration, and calibrate that frozen selection policy.** The proposed shared object is a conditional distribution over the order of four measured regional values of one fixed molecular program. Regions, assay transform and program definition are common to all arms. This is a limited M1 slice: which regional directions/gradients can be reported, rather than C7's absolute residual-tolerance events.

The working mechanism is finite-sample sharing through one image-to-regional-worth function, fitted to complete patient orders. Common patient offsets and positive common scale changes do not alter these targets. Full native orders constrain many overlapping gradients without fitting a separate head for each. This could improve report utility when magnitude variation carries little information about native directional conclusions. It is a hypothesis; rank-aware covariance, pairwise rank learning or a flexible native law may absorb the benefit.

The numerical expression predictor is not replaced by an identified expression mean. The ordinal head supplies only directional report probabilities. This is not a permanent retreat from native expression, effect sizes, multiple programs or heterogeneity: those require later estimands and evidence. Orders do not identify a new union's mean, arbitrary gene/program sums, nonzero effect margins or expression magnitudes. M2 actual assay selection/updating is not undertaken.

Ordinary Plackett-Luce/rank-ordered logit, likelihood optimization, normal-score/copula controls and rank calibration are borrowed tools. The primary source inspected here gives the sequential-choice likelihood and covariate random-utility formulation; neither is claimed new: [Turner et al., 2020, Introduction Eq. 1 and section 2.1.2](https://link.springer.com/article/10.1007/s00180-020-00959-3). The task-specific candidate is their explicit common-field, native-relationship deployment and comparison. A useful effect still has to survive actual strong controls; an exact PL copy is an identity reference, not an opponent that must be beaten.

## 2. Native support, truth, inputs and identifiable scope

For the initial fixture, four disjoint unit-area supports are `R_i=[i-1,i] x [0,1]`, i=1,...,4. One scalar `Y_i` is a native measured-program score on the same centered log-expression scale throughout a patient. Artificial region indices are support labels, not actual anatomical or cell-state annotations. One support is one declared verification FOV unit; the report cap is `B=3`. This is a hypothetical verification footprint, not an executed assay or measured financial saving.

A gradient action `a=(i,j,k)` asserts the two strict predicates

`Y_i > Y_j` and `Y_j > Y_k`.

Its operator has rows `e_i-e_j` and `e_j-e_k`, threshold tau=0, and its support union has area 3. It contributes two distinct atomic directional claims; the implied `Y_i>Y_k` is not additionally reported or counted. Only one gradient or the empty report is output per patient. Reversed predicates, renamed copies and a redundant transitive third edge cannot inflate utility. A false predicate includes equality. Primary utility is the number of its two true atomic predicates, in {0,1,2}; primary patient loss is the indicator that at least one reported predicate is false, with zero for abstention. Also report fully correct gradient count, wrong atomic claims and abstention.

Deployment inputs are image-derived regional descriptors `h_i(X)`, registered support IDs/areas and the prefrozen action bank. All fitting arms receive the entire native vector Y, all descriptors and all lawful derived order/query labels. No target-patient RNA, measured rank or target-derived feature enters deployment. The experiment uses artificial image-feature analogues and does not train an H&E encoder.

The candidate assumes a conditional ranking law representable by

`Z_i = h_i(X)^T beta + epsilon_i`, with independent standard Gumbel epsilon_i,

and `Y_i = a_p + b_p Z_i`, b_p>0, as one sufficient observation model. Only ordering is modeled. The same monotone map applied to all four native values also preserves their order, but arbitrary region-specific transformations or incomparable program/assay units do not. Common additive components of all utilities are unidentifiable; use centered descriptor columns, no common intercept, and a fixed Gumbel scale. Actual count ties require a separate measurement/tie treatment. The continuous initial fixture must stop on an unexplained exact tie rather than invent an order or exclude that patient.

## 3. Actual learner and coherent query compiler

Let pi_p list all four native regions in descending observed order. For `u_i=h_i^T beta`,

`P_beta(pi | X) = product_{t=1}^3 exp(u_{pi_t}) / sum_{s=t}^4 exp(u_{pi_s})`.

Fit beta by minimizing

`mean_p sum_{t=1}^3 [logsumexp_{s>=t}(h_{pi_s}^T beta) - h_{pi_t}^T beta] + lambda ||beta||^2/2`.

The loss is patient averaged, not treated as three independent patients. It is convex in beta; bounded fitting coordinates make the unpenalized separated case finite. Use beta in [-12,12]^3, starting at zero, L-BFGS-B with analytic gradient, maxiter=1000, ftol=1e-12 and gtol=1e-7. Lambdas are `{0,0.001,0.01,0.1,1}`. Select by the same tuning criterion described below, ties favoring the larger penalty. A second deterministic initialization is an implementation check only if needed to diagnose convergence; count its cost and retain the first result.

Enumerate the 24 permutations in lexicographic order. For every action a, precompute `M[a,pi]=1` exactly when pi satisfies both native directional predicates. Then

`p_good(a | X) = sum_pi M[a,pi] P_beta(pi | X)`.

Thus every action queries one common order law. It is not a product of pairwise probabilities. Full-order likelihood does not consume a held-out query-specific training loss, but its native supervision contains information about every within-span directional action; no missing-information advantage is claimed.

For any deployment bank, choose `a*(X)` by largest p_good; break an exact tie by larger sum of the two marginal correct-claim probabilities, then canonical action ID. This is a risk-ranked two-claim selector, not a claim of globally optimal information utility. Its choice is frozen before calibration and is identical for every later threshold. Set `c(X)=p_good(a*(X)|X)`. An invalid score/model result causes an explicit failed block, not a favorable replacement.

## 4. Selected-action calibration: exact contract and limitation

For independent calibration patient i compute the frozen a*(X_i), its c_i and its actual binary bad indicator L_i. Set

`T_i = c_i if L_i=1, otherwise -infinity`.

At alpha=.05, use the ceil((n_cal+1)(1-alpha))-th ascending order statistic, with +infinity when that rank exceeds n_cal. Release a*(X_test) only when `c_test > q`; otherwise abstain. For n_cal=999, the rank is 950. Preserve -infinity, +infinity and strict comparisons exactly; no jitter or outcome-chosen epsilon.

Conditional on independent fitting/tuning, T for calibration patients and the new patient is exchangeable. A bad released report implies `T_test>q`, whose probability is at most alpha by the upper rank argument. This controls the probability of any wrong selected atomic claim jointly over calibration and the new patient. It is neither conditional-X safety nor a guarantee that each realized calibration set or seed has risk <=alpha. Ties are conservative under strict release. The argument is ordinary rank calibration, not a new theorem.

This changes C7's all-family max-bad wrapper to calibration of one frozen action selector. It cannot support switching to a different gradient after seeing q or after a rejection, user-adaptive reports outside the bank, or selecting a learner with these calibration outcomes. Every strong control gets this exact wrapper. The hub's all-family-versus-budgeted-policy headroom is therefore a shared improvement, not the candidate's performance claim. A finite-policy binomial/LTT comparison remains possible later; it is unnecessary for validity of this one-action initial card.

## 5. Strong controls: same fields, rank information, actions and wrapper

Use all seven learned arms below. None is a published-model reproduction. `phi(x)` is `[1,x1,x2,x1^2,x1*x2,x2^2]` plus nine fixed RBFs centered on `{-1,0,1}^2`, each `exp(-||x-z||^2/2)`. Penalize **all** free softmax coefficients, including class intercepts, by `lambda ||W||_F^2/2`; this prevents absent fitting-order classes from driving unpenalized intercepts to infinity. A last-class-reference gauge removes redundant logits. For Gaussian ridge means only, leave the intercept unpenalized and minimize `mean_patient ||z-W phi(x)||^2/2 + lambda ||W_nonintercept||_F^2/2`. For all softmax fits use zero initialization, analytic gradient, maxiter=1000, ftol=1e-12 and gtol=1e-7. A documented numerical repair cannot change scientific choices.

| Arm | Exact fitted object and inference | Role |
|---|---|---|
| ORDER-PL | Section 3 full-order likelihood | Candidate |
| PAIR-PL | Same h/beta/box/lambda grid; average over six native pairs of Bernoulli logistic negative log likelihood, patient balanced. Infer the **same full PL law** from its fitted beta, then the same exact M | Strong same-family composite-estimator control; not an identity copy |
| GAUSS-PROBIT | Same h/beta/box/grid; six-pair composite likelihood with probability `Phi((u_i-u_j)/sqrt(2))`. Use the common independent unit-variance Gaussian field for joint gradient probabilities | Low-dimensional rank-aware Gaussian control |
| GAUSS-SHRINK | Within each fitting patient map ascending native rank r to `Phi^-1((r-.5)/4)`. Ridge-regress all four resulting values on phi(x); estimate one residual covariance from these fitting residuals. Use lambda in `{.001,.01,.1,1}`, shrinkage kappa in `{.25,.75,1}` toward its diagonal, plus `1e-6*max(trace(S)/4,1) I` | Flexible conditional mean and rank-normal covariance control; common offsets/scales cannot trivially defeat it |
| NATIVE-SOFTMAX | Conditional 24-order softmax with logits W phi(x), last-order logits fixed zero; complete-order NLL, lambda grid `{.001,.01,.1,1,10}`. M converts its probabilities to actions | Flexible coherent native field/order alternative |
| QUERY-SOFTMAX | Same W/phi/gauge/grid, trained by the average negative log probability of the **observed restricted order on each of all four native triples**: `-log(sum_{pi compatible} P_W(pi|x))` | Direct query-risk/order-policy surrogate control, with full augmentation and an exactly feasible common-order probability vector |
| KERNEL-NATIVE | Weight each fitting patient's complete order by `exp(-||x-x_p||^2/(2h^2))`, normalize, then mix with uniform probability over 24 orders at weight rho. h in `{.25,.5,1,2,infinity}`, rho in `{0,.01,.05,.2}` | Nonparametric full-order/query-risk control; unseen patterns are not hidden from it |

GAUSS arms evaluate the two correlated contrast inequalities from the same field. For D=(Y_i-Y_j,Y_j-Y_k), derive its mean and 2x2 covariance from the native Gaussian. Use deterministic one-dimensional conditional-normal quadrature, epsabs=epsrel=1e-9, limit=200, and require estimated error <=1e-8. Handle a deterministic contrast analytically; do not assume independent report atoms. Native order probabilities must sum to one within 1e-10; report scores lie in [0,1] to numerical tolerance. A named exact PL reparameterization and the true-law diagnostic are implementation/headroom checks, excluded from the superiority gate. The diagnostic uses beta_star and the generating Gumbel law for SUPPORTIVE, uniform orders for NULL, and the known generating Gaussian covariance for HOSTILE, with the same action/calibration wrapper; this privileged information is never passed to a learned arm. PAIR-PL is a genuinely different estimator and remains in that gate.

All controls can use raw Y, its complete order, h, x, support IDs and derived labels. Their chosen implementations use rank information because it is central to this hypothesis. No raw-only Gaussian straw comparator supplies the claimed gain. The more flexible controls deliberately receive at least as many tuning candidates. If PAIR-PL or another strong control matches the constrained utility, there is no demonstrated advantage for the full-order candidate; no exact-copy excuse applies to that result.

## 6. Small desk example: different action, not a passing effect

Consider four latent regional utilities with PL worths `(1,40,1600,33600)` and independent Gumbel errors. Compare gradients A=`(3,2,1)` and B=`(4,3,1)`, each using three supports and two atomic claims. Marginal consistency of the PL law gives

`P(A good)= (1600/1641)*(40/41)=64000/67281`,

`P(B good)= (33600/35201)*(1600/1601)`.

B has the larger joint-good probability (about .954 versus .951), so ORDER-PL selects B when both are in the bank. A moment-matched independent Gaussian latent field has variance pi^2/6 per region. Its contrast-standard-deviation is pi/sqrt(3): A has two standardized gaps about 2.034, whereas B has gaps about 1.679 and 4.068. The within-gradient correlation is -.5; the bivariate-normal calculation favors A (approximately .958 versus .953). These approximate desk values must be checked against the implementation's exact formulas before outcomes; they are not numerical experiment results.

This witnesses an action difference from a moment Gaussian, not superiority over the other rank controls. The correct-atomic-claim utility difference is only about .003, below the proposed .05 advancement bar. Calibration can erase or reverse a known-law action gain. Consequently this example cannot pass the gate; the substantive test is learned finite-sample reporting across prospectively fixed contexts and fresh patients.

## 7. One fully specified initial comparison

### Artificial fields and roles

Each patient independently draws x uniformly from the 81-point grid `{-1,-.75,-.5,-.25,0,.25,.5,.75,1}^2`. Native geometry remains Section 2. Let `t=(-1.5,-.5,.5,1.5)`, `g=(-1,1,-1,1)` and `h_i=(t_i,x1*t_i,x2*g_i)`. Use beta_star=(4.5,2,1), so u_i=h_i^T beta_star. These fixed inputs define the experiment; no context/gene/threshold is selected from C7 outcomes.

Independently draw `a=8*tan(pi*(U-.5))` with U uniform on `[1e-12,1-1e-12]`, and `b=exp(1.25*N(0,1))`; all four values use this same a,b. Y=a+bZ is a continuous artificial log-program score. This law is deliberately a mechanism fixture, not a realistic validated RNA assay simulator. All arms receive the resulting same native values and descriptors; nuisance realizations are not given as privileged features.

| Process | Z law | Purpose |
|---|---|---|
| SUPPORTIVE | `Z_i=u_i+G_i`, independent standard Gumbel G_i | Correct shared conditional order specification with irrelevant common magnitude nuisance |
| NULL | `Z_i=G_i`, independent standard Gumbel, beta=0 | Image contains no order information; each strict triple order has probability1/6, so useful safe gradient reporting should vanish |
| HOSTILE | `Z_i=u_i+E_i+3*g_i*V`, independent standard Normal E_i and one shared standard Normal V | Correlated regional errors violate PL independence; covariance/flexible joint controls may be better |

Roles per process/seed: fit128, tune512, calibration999, evaluation4096 independent artificial patients. `numpy.random.SeedSequence([seed,process_index,role_index])` assigns process indices0/1/2 and roles0/1/2/3. Shared generated arrays serve every arm. Development seeds31001 and31002 are opened first; the frozen check is seed41001 for all three processes. It is generated/opened only after development interpretation and a no-change candidate/config/source freeze. If a scientific choice changes after development, seed41001 is not reused under the old confirmation label; a new card must assign new unseen seeds and retain all earlier results. No data-driven extension or replacement seed is allowed.

### Query-pattern banks, tuning and calibration exposure

Canonical actions are ordered triples of distinct native IDs. Primitive optimization-bank predicates are the twelve directed native pairs. The tuning bank consists of all six strict orders on each of support triples `{1,2,3}` and `{1,2,4}` (twelve gradient actions). The evaluation/deployment bank comprises all six orders on `{1,3,4}` and `{2,3,4}` (twelve different gradient actions). Fingerprint these literal banks before outcomes. The descriptor identifies actual support IDs, h rows, operators, signs and tau=0; it is not a hidden categorical query ID.

For every arm, select its fitting hyperparameters by the patient-average negative log probability of the observed restricted order on the two **tuning** triples. Clip only for computing log loss at 1e-12; do not alter deployed probabilities. Ties choose stronger shrinkage/regularization; for remaining ties use lexicographic parameter order, and larger h then larger rho for kernel ties. Candidate/field learners optimize their declared native likelihoods; PAIR arms use all native pairs. QUERY-SOFTMAX explicitly gets all four fitting triples, including deployment supports: it is a deliberately augmented strong control and has no strictly unseen-query claim. These augmentation rights are available to every arm; no control loses computable labels. ORDER-PL's strict transfer claim concerns absence of query-specific fitting/tuning loss on the evaluation gradient compositions, not absence of their information from full native orders.

After fitting/tuning, freeze all parameters, scores, canonical action tie rules and the evaluation-bank a*(x) at all 81 contexts. Calibration sees that deployment bank on independent patients, as required. It cannot refit beta, choose an arm, change a*, tune a threshold, or modify the bank. Apply Section 4 separately to each frozen arm using the same calibration patients. Evaluation uses the frozen bank/selector/q and fresh patients. A fixed head's changing choice with X is allowed; RNA-dependent or post-q alternative choice is not.

### Pseudocode

```text
freeze support / feature / process / seed / role / operator-bank / learner manifest
for each permitted process and seed:
    generate independent role arrays once; hash and retain them
    for each learned arm:
        fit every prespecified setting on fit patients
        choose setting by tuning-bank restricted-order NLL only
        compile joint probabilities and a_star(x), c(x) on deployment bank
        freeze model and selector hashes
        T = c(x) for a_star bad on calibration truth, else -infinity
        q = upper rank 950 of 999 T values
        on evaluation: emit a_star iff c(x)>q; otherwise empty
        retain selected IDs, two truth bits, support mask, c, q and role IDs
    aggregate paired patient utility, event risk, actual footprint and resources
interpret both development seeds without changing the pass rule
if entering frozen check: freeze exact unchanged source/config, then open seed41001
```

### Prospective decision rule

This is a **limited conditional-order computational advancement gate**, not a biological minimum effect or a completed M1/real-patient result. Set delta_U=.05 correct atomic claims per patient: one additional correct relation per twenty patients on this two-claim maximum, a transparent engineering advancement bar fixed before outcomes. It is not estimated biological value.

For SUPPORTIVE, require candidate-minus-each of the six learned controls to have mean utility difference at least .05 in **each** development seed and the frozen-check seed. Also require a positive one-sided paired bootstrap lower limit with Bonferroni .05/6 across controls within each seed. Because differences lie in {-2,-1,0,1,2}, bootstrap their five counts with 10,000 multinomial draws (analysis seed `seed+700000+control_index`); use the lower `100*.05/6` percentile with linear quantile interpolation. This is an approximate conditional evaluation-patient interval, not a rigorous training/calibration-level confidence guarantee; separate seeds retain that variability visibly. Report all six comparisons and best-control utility, not only a favorable family average.

Risk/cost conditions are common alpha=.05 selected-action validity, independent roles, actual risk and its two-sided 95% exact-binomial interval, and every emitted action having cost3<=B. Risk samples can exceed .05 without disproving the marginal guarantee. Also show one-sided 99% binomial lower bounds: if one is above .05, pause a positive interpretation for validity/realization diagnosis; do not retune alpha or erase the block. The theoretical validity argument and the conditional nature of this diagnostic must both be reported.

NULL requires no utility advantage claim, and near-total abstention: nonempty fraction <=.01 in each seed. HOSTILE does not have to favor PL; its utility losses, probability misspecification and risk are a required boundary result. A gain only in SUPPORTIVE can pass **only the named correct-order-model gate** if the supportive criteria pass and null/validity checks are coherent. It cannot be described as cross-process robustness. If HOSTILE favors a strong control by >=.05, explicitly restrict the usable scope and prioritize that control for misspecified settings; do not hide it in an average.

FAIL: valid and informative implementation but any strong control absorbs the required supportive benefit, or it occurs only in a development seed and not the fresh check. Retain the better simpler ordinal control as a working baseline and revise the learning assumption; do not lower .05 or omit PAIR-PL. UNCERTAIN: no arm including the known-law diagnostic can select at least10% fully correct nonempty supportive gradient reports, numerical/role validity is unresolved, or paired intervals remain inconclusive despite a positive point difference. State the missing contrast and return to a new finite card; no automatic full learner or favorable-seed extension. An implementation bug is repaired with preserved lineage and affected checks, not classified as a scientific failure. The true-law diagnostic is excluded from the superiority test and cannot itself supply a pass.

## 8. Resources, required records and next implementation boundary

Proposed new execution ceiling, subject to the hub's separate frozen card: nine blocks maximum (six development, three frozen-check), one numerical thread; <=900 total scientific process-CPU seconds, <=1800 scientific wall seconds, <=512 MiB peak working set, <=64 MiB new outputs. The 81-context grid permits caching all post-fit probability calculations; no per-evaluation-patient quadrature is needed. The fit/search counts and these ceilings are design estimates, not measurements. A first-block timing checkpoint at90 CPU seconds must report whether the remaining registered work fits; stop at caps without silently extending them. Every failed attempt and startup/instrumentation charge belongs in the totals. No install, server, raw-data acquisition or new source search is needed.

Before generated outcomes, Sol should check: operator signs/strict truth; two-edge canonicalization; cost union; 24-order normalization; permutation-event versus direct restricted-PL probabilities; pairwise probabilities; Gaussian joint rather than product probabilities; selected-action rank safety logic including infinities/ties; disjoint role IDs; frozen action choice; true-law desk witness. These are implementation checks only. Reuse src/n3_reporting.py semantics where appropriate; its existing greedy generator is not the specified selector. No existing C7 or reporting module is to be overwritten under this design card.

Store a new exact config/source hash before outcomes. Preserve artificial X/Y/role IDs in compact NPZ plus file hashes so selected actions and truth can be replayed independently. Per arm save fitted parameters, all tuning losses, selected settings, convergence status, all81 context action scores and IDs, calibration T/q, and per-evaluation-patient selected action/truth/support/score arrays. Summary JSON records distinct-correct and wrong claims, fully correct gradients, any-wrong risk, exact-binomial intervals, abstention, footprint, paired comparisons, bootstrap method/seeds, and all resources/attempts. Keep development and frozen-check status separate.

Only the hub freezes/dispatches the new implementation card and integrates core/Git. This design contributes an executable revision; the user's requested initial pass still requires actual results and continued revision if it fails. All C0–C8 results, scopes and closed budgets remain untouched. Search use was one focused query and one primary HTML open, with no saved source cache. The companion receipt records recovery, exact clocks, frozen-file verification and final hashes.
