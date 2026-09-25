# C12: compile spatial molecular reports by their joint failure patterns

2026-09-26 Asia/Shanghai (work began 2026-09-25 UTC). Sole repository: C:/Users/fsy/Desktop/VirtualST_Methods. Owner: /root/c12_report_planning, assigned Astra6 ultra; this child has no independent model/effort telemetry. Design only. The companion JSON contains recovery hashes, operation counts and the freeze receipt. No experiment, source edit, installation, download, server operation or Git mutation is authorized by this document.

## 1. Decision and retained negative evidence

**Advance one finite computational falsification of a changed report-planning object.** Keep the native field model fixed and compile a spatial antichain of molecular statements using the *union of their scenario-specific failure patterns*. The hypothesis is that a sparse spatial dynamic program can preserve useful joint-risk choices under a decision-time limit where equally informed, cached generic MILP and a different native dynamic program leave appreciable utility unresolved. This is a computational hypothesis about molecular content, not an improved density estimator, new calibration theorem, or established speed advantage.

The first experiment below is a small known-law comparison, with exact expected molecular utility and risk. It is deliberately upstream of another fitted-head experiment. A positive result would justify testing the same planner with an independently fitted native field and patient calibration. It would **not** pass the project's learned or real-patient initial gate. A negative result closes this computational mechanism without changing the N3 question.

The following original records were read, rather than taking a chat summary as evidence:

- B08's `outputs/B08_INNOVATION_MAINLINE.md` and `protocols/innovation_program_v0.3.md`, Section 3: M1 concerns regional magnitude, relations and heterogeneity from one common field with risk and physical verification cost. M2 acquires new RNA and changes the information contract; it is not used here.
- `outputs/B09_N3_IMPLEMENTATION.md`, `outputs/B10_RESULTS.md`, `outputs/B11_RESULTS.md`, and `experiments/B12_geometry_gate/repair_result.json`: safe/exact restricted tools did not produce a surviving advantage over strengthened cached/direct controls. B12's correction matched direct utility. This proposal does not reopen their QP geometry or budgets.
- `workstreams/validation_design/C9_IMPLEMENTATION_RESULT_v001.md`: both supportive ORDER-PL results equal several strong controls; values 1.959716796875 and 1.958740234375 are already within .05 of the two-question ceiling. NULL nonempty fractions exceed the separate .01 screen. The original failure and unopened 41001 remain unchanged.
- C10 Sections 4-6 and the now-frozen C11B report: censoring along one path has less information than observing its full native labels; many paths can recover those labels, so no universal finite-sample utility ordering follows. The uncensored local revision is exactly native logistic with matching normalization and fitting rules. The missing advantage belongs to that learner, not to all possible N3 policies.

No patient-level defect or biological benefit of the proposed planner has been measured. Repeated localized error modes, interactive latency and useful spatial hierarchy are assumptions to test, not facts inferred from these failures.

## 2. Two different formulations and the chosen object

**A. A report as an adaptive spatial partition.** Select the spatial resolution separately in different tissue regions: emit a broad regional magnitude or heterogeneity statement where fine claims are unreliable, and refine elsewhere. With additive error allowances and a laminar region tree, this becomes ordinary tree knapsack. A native structure-aware DP immediately implements the same effect. A coarse-versus-fine illustration would establish wrapper headroom, not a distinctive algorithm. Do not run another learner simply to exploit that wrapper.

**B. A report as a compiled set of shared failure patterns.** Different regions/programs can fail in the same native-field scenario. Charging that scenario once changes feasible spatial partitions. Store a report's *set of failing worlds*, not the sum of its marginal error probabilities or the sequence of first failures. Merge spatial subreports using set union. This is the selected revision of the planning assumption: joint dependence is represented in the planning state itself.

The resulting procedure borrows tree knapsack, Pareto-state pruning and finite-scenario chance constraints. Dynamic programming with joint chance constraints, scenario grouping, and decision-diagram optimization already exist; no claim of first use is made. The proposed task-specific implementation joins native nonlinear molecular truth, antichain semantics, physical support cost, exact failure-set union and a small calibrated proposal family. It must beat genuinely different strong implementations on useful output at fixed total cost. Renaming this composition cannot establish that result.

## 3. Exact report, truth and information contract

### 3.1 Spatial grammar and molecular atoms

An independently fixed H&E/coordinate procedure supplies a binary region tree. Its leaves are nonoverlapping units at the actual assay support; an internal region is the union of its descendants. No target RNA creates the tree. The first test uses a fixed coordinate tree, so it establishes no learned histological partition advantage.

Each region v has two possible questions:

1. `C:v`: a fixed nonzero contrast between two declared native support sets in that region, `C_v(Y)>tau_C`.
2. `H:v`: the area-weighted population variance of a fixed measured program over that region, `H_v(Y)>tau_H`.

The exact first-test operators are in Section 7. Equality is false. A local option o is C, H, or both; the option's true event is the conjunction of its included questions. No empty option is stored as a molecular report. The report selects regions forming an **antichain**: no region and its descendant may both appear. Thus a parent average and its child averages cannot be rewarded together as additional information. Distinct program/statistic questions at one region may share the physical footprint without charging it twice.

Canonical question identity includes native support IDs and weights, measured scale, program, operator, direction and threshold. Algebraically identical aliases are merged before optimization. Equality of truth masks on a finite scenario set does not make physically different quantities semantic aliases; it makes their prediction errors perfectly dependent under that approximation. No transitive gradients or interval refinements are added in this card.

`u(S,Y)` is the number of distinct true questions in S, and `L(S,Y)=1` if any question is false. Both are evaluated even when some other questions in the same report are false. A separate completely-correct-report indicator is retained. Utility is question count, not certified area or a claim of biological effect size.

`c(S)` is the total native support cost of its union, including contrast reference supports. On the antichain this is the sum of selected region footprints. Arbitrary overlapping regions, a shared external reference, and arbitrary user-created unions are not silently handled by that sum: they require an expanded state or a separate compiler. This restricted spatial grammar is a transparent first M1 subproblem.

### 3.2 Native scenarios, objective and what is learned

A frozen native field model supplies weighted worlds `(Y^(s)(X), pi_s(X))`, with nonnegative weights summing to one. Every arm receives exactly these worlds, weights, native input, operator bank and cache rights. The first experiment provides the true finite law equally to every arm, to isolate planning. It has no learning or privileged candidate oracle.

For option a=(v,o), compute directly from its native fields:

`F_a = {s: at least one included question is false in Y^(s)}`,

`r_a = sum_(q in a) sum_s pi_s 1{q(Y^(s)) is true}`.

For a report, `F(S)=union_(a in S) F_a`, `rho(S)=sum_(s in F(S)) pi_s`, and `Uhat(S)=sum_(a in S) r_a`. The latter is expected correctly answered distinct questions; it is *not* `|S| times joint-good probability`. Given epsilon, solve

`maximize Uhat(S), subject to antichain(S), c(S)<=B, rho(S)<=epsilon`.

No independence approximation occurs in rho. All options are also required to be true on the shared fixed reference prediction, a common logical consistency witness. Removing this restriction is a later change, not a candidate privilege.

For a future fitted model, the field predictor, nuisance transformations, program definitions and any compression of scenarios are fitted independently of final calibration. Scenario probabilities then are scores/model approximations; their sum is not a guaranteed conditional error rate. Model truncation, Monte Carlo noise and missed rare modes remain visible. The first exact finite law avoids those confounders but does not solve them.

## 4. The algorithm: sparse failure-mask tree DP

At a tree node v store a frontier of records `(b,M,z,S)`: integer support cost b, scenario failure bitmask M, expected correct-question value z and canonical selected report S. Include `(0,empty,0,empty)`. Include each local option with its native cost, failure mask and value. An internal node also joins every retained pair of child records:

`(b_L+b_R, M_L OR M_R, z_L+z_R, S_L union S_R)`.

Discard cost>B and failure mass>max(epsilon grid). At a fixed `(b,M)`, retain greatest z, with lexical report-ID ties. A state A dominates B when `b_A<=b_B`, `M_A subset M_B`, and `z_A>=z_B`; retain one canonical copy at equality. This pruning is valid because any disjoint external subtree adds cost/value and unions the same external mask to either state. It would not be valid with arbitrary overlapping regions or outcome-dependent weights.

The root frontier yields the best available record for each epsilon, then smaller cost, smaller failure mass and lexical report ID break equal-value ties. Compute the frontier once for all four risk settings. Cache native predicates, identical masks, probability-mass lookup and repeated subtree signatures. The same primitive caches and identical-input reuse are available to the controls.

The exact algorithm is exponential in the number K of distinct scenario outcome patterns. A crude dense bound has `(B+1)2^K` states per node and quadratic child-frontier merging; sparse dominance can be much smaller but gives no polynomial guarantee. With continuously varied nonlocal errors, K can approach the number of draws and frontier compression can fail. Neither low rank of a covariance matrix nor a small number of genes bounds K. Future scenario merging is exact only when worlds have identical truth across **every** allowed atom, with their masses added; approximate merging needs its own error accounting.

The initial implementation uses no learned pruning, beam tuning or undocumented state deletion. It is an anytime solver only in this explicit sense: initialize each epsilon's valid whole-tree incumbent to the empty report, replace it by a completed common-greedy report when available, and update it whenever a complete root record improves it. On budget exhaustion return the last fully verified incumbent and an incomplete-search flag. A partially solved subtree is never treated as an optimum or a finished whole report. Stop rather than exceed the memory limit. Independent enumeration and MILP check the objective and report on small fixtures.

### What may actually change

The prediction is that repeated co-failure masks make the reachable Pareto frontier substantially smaller than the nominal spatial-report family. The DP may then finish good combinations/refinements that a generic integer model or an outer scenario-envelope search has not reached at the same cap. This can change selected regions and granularity, not merely the score attached to one fixed report. Unlimited exact solvers target exactly the same optimum and should agree. The empirical question is whether the *strongest* competing procedure already closes the useful gap within the allowed time.

## 5. Calibration of a finite planner family

For later patient calibration, fix `E={.02,.05,.10,.20}` before final calibration. Each planner creates at most four proposals `S_epsilon(X)` without seeing q or the patient's RNA. Deduplicate identical reports. Give each nonempty proposal score `s=1-rho(S)` and retain its complete canonical content. Empty proposals are ignored. All fitting, hyperparameters, tie rules, tree construction, work quotas and cache rules freeze before calibration.

On calibration patient i, compute

`T_i=max{s(S): S is a generated proposal and L(S,Y_i)=1}`,

with max(empty)=-infinity. For n independent calibration patients use ascending rank `ceil((n+1)(1-alpha))`, with q=+infinity if that rank exceeds n. On a new patient, select the proposal with largest Uhat among those with `s>q`; tie by cost, then ID; abstain if none. Do not construct a new report using q or reroute to an uncalibrated option.

If a chosen report is wrong, its score is a member of the maximum defining T_test, so a wrong release implies `T_test>q`. Exchangeability of calibration/new patients conditional on the independent fitted procedure gives marginal any-wrong risk at most alpha by the ordinary rank argument. This is not conditional-X safety, conditional safety for a realized calibration set, an FDP guarantee, or safety of a misspecified model's conditional probabilities. Every arm uses the same four settings and this same construction, although the reports actually generated can differ.

Calibrating all feasible antichains would often collapse to the maximum score of a bad singleton: joint-good is no larger than a marginal, and singletons belong to that larger family. The four-proposal restriction is intentional and shared. It does not charge calibration for reports the frozen procedure cannot produce. Increasing the settings or adding q-responsive search requires recalibrating the expanded procedure.

Calibration and deployment must use the same deterministic work quota and cache initialization policy. The first computational benchmark can measure wall-time incumbents because it uses the known true law, without a rank claim. Before a learned rank experiment, freeze deterministic transition/node quotas using a separate outcome-blind timing pilot; apply them identically during calibration and deployment. A hard deployment timeout may conservatively suppress the entire already-defined output. Returning a different time-dependent incumbent is not automatically covered. Cross-patient cache state may accelerate exact repeated subproblems but may not change the generated proposal for the same input; do not give late evaluation patients a different approximate policy from early calibration patients.

## 6. Strong actual controls and a transparent desk witness

### 6.1 Required controls

**Cached native MILP.** Binary x_(v,o) selects local options; binary z_s flags allowed failure worlds. Maximize `sum r_a x_a`. For each leaf, `sum_(options on its ancestor path) x_a<=1`; `sum c_a x_a<=B`; for every `s in F_a`, `z_s>=x_a`; and `sum pi_s z_s<=epsilon`. This model has no artificial big-M. The z variables may be conservatively overselected, but an optimum can use the exact failure union. Recompute the returned report's union and truth directly.

Reuse one sparse matrix/template, presolve, incumbent, coefficient tables and native predicate cache across the ascending epsilon grid. Supply the common greedy solution and previous feasible epsilon solution as actual MIP starts. Use a single numerical thread, deterministic seed, presolve on and target relative gap 1e-9. Count matrix/model construction and all four solves. A cold SciPy wrapper is not an adequate warm-start baseline merely because it is convenient.

Live read-only inspection found Python3.12, NumPy2.4.6, SciPy1.16.3 and no standalone highspy. The bundled `scipy.optimize._highspy._core._Highs` exposes `passModel`, `setSolution`, `setOptionValue`, `run` and model/solution accessors. No solver was run. A future deterministic adapter fixture must demonstrate an accepted feasible MIP start and matching tiny optimum before science; this is a version-pinned internal interface, not a promise of a stable public API. If it fails, report the precise missing runtime dependency; do not quietly replace the control or install anything under this card.

**Scenario-envelope tree DP (SET-DP), a different strong native solver.** Enumerate probability-feasible maximal masks M. For each, permit exactly those options with `F_a subset M`, and solve ordinary costed antichain tree knapsack. Every feasible report's failure mask extends to such a maximal mask, so completed search is exact. Enumerate masks by branch-and-bound, order by optimistic value, and bound a partial branch by tree knapsack allowing every still-possible mode. Cache/deduplicate identical eligible-option bitsets and repeated subtrees; share work across epsilon values and warm start with the common greedy solution. This is a genuine competing decomposition, not a copy of the candidate's bottom-up mask-union DP. Its exponential boundary must also be recorded.

**Joint-risk greedy plus exchanges.** Start empty, respecting antichain compatibility. Repeatedly add the feasible option with greatest incremental value divided by `delta_cost/B + lambda*delta_risk/epsilon`, for lambda in {0,1,4}; zero denominator with positive value ranks first. Break ties by value, cost and canonical ID. Retain the best of the three complete runs. Perform two fixed sweeps of the option list, accepting the greatest positive-value replacement of all selected ancestors/descendants conflicting with one new option, provided exact cost and joint risk remain feasible. Recompute union risk; no sum of marginal errors. This result initializes all other arms; its cost is charged equally as common preprocessing, and is also reported alone.

An independent explicit-state implementation of Section 4 is an identity/behavior check, not a superiority opponent. Giving a current native learner the whole new planner is a pipeline ablation, not evidence that a different current algorithm independently achieved the same speed. Conversely the MILP and SET-DP controls cannot be deprived of the physical tree, actual native worlds, operator augmentation, scenario signatures or caching.

### 6.2 Desk witness, with its exact limit

Take four disjoint native pairs A,B,C,D and allow two selected pairs, costing four native supports. Each pair offers a contrast and a heterogeneity question, each of value one. In a common native law, scenario0 has mass .94 and makes all questions true; scenario1 has mass .03 and makes both questions on A,B false; scenario2 has mass .03 and makes both on C,D false. Native amplitudes can be 1 versus 1/4 for contrast and 3/2 versus 1/4 for heterogeneity, as in Section 7.

Selecting A and B gives four questions, expected correct utility 3.88 and any-wrong probability .03. Selecting A and C has the same expected utility but any-wrong probability .06, exceeding .05. Shared failure union changes which molecular report is lawful without changing data, cost or marginal question confidence. Summing marginal failure probabilities wrongly charges the A,B report .12. The properly informed MILP, SET-DP and exact greedy can also exploit the shared event. **This witness proves decision relevance only; it is not candidate-specific comparative headroom or a timing result.**

A granularity boundary also follows directly from the native operators: for a four-pair parent with only one low-amplitude pair in each possible error world, its regional contrast and heterogeneity remain above the midpoint thresholds even if the conjunction of all four child claims fails often. Replacing fine assertions with a coarse assertion can preserve true content, at a loss of spatial specificity and with its full physical cost. All arms receive this choice. It must not be counted as four recovered local facts.

## 7. Exact next finite card: C12-P1, known-law planning falsification

This section is a concrete proposal for the hub to freeze into new owned implementation paths. **It activates no run here.** It tests only whether the changed representation earns a further fitted/calibrated comparison.

### 7.1 Inputs fixed before outcomes

Two supportive development seeds: 62001 and 62002; reserve 72001 unopened. Use NumPy PCG64 and `SeedSequence([seed, process_id, m, context_index])`. Each development block has eight independent synthetic contexts, indices0-7. Run SUPPORTIVE at m=16 and32, and ADVERSE at m=32; NULL is one exact, image-independent law with the same geometry at m=16. Thus there are 32 informative and16 adverse context instances plus the null diagnostic. These are computational contexts, not biological patients or a power calculation.

There are n=m^2 pair-columns at integer grid locations (i,j), 0<=i,j<m, with two unit-cost assay supports (+,-) per column. Build the complete binary coordinate tree by splitting x at its midpoint at even depth and y at its midpoint at odd depth, until single columns; lower-coordinate child first. Region IDs are their ordered integer bounds. Native footprint of v is `2*number_of_columns(v)`. Set `B=n/2` native supports, permitting at most n/4 pair-columns. The physical budget is identical across arms; its increase with grid size is a declared scaling regime, not a measured assay price.

SUPPORTIVE has K=16 error worlds plus nominal world0. `pi_0=7/10`; for s=1..K, `w_s=1+((s-1) mod4)` and `pi_s=3*w_s/(10*sum w)`. Thus the positive error masses are .0075,.015,.0225,.03. Uniform few-world weights that make every failure exceed .05 are explicitly avoided in this *declared* shared-mode hypothesis, rather than discovered by performance search.

For each s in order, draw center coordinates cx,cy independently uniformly from integers0..m-1, then draw radius r uniformly from `{m/8,m/4,3*m/8}`. The C-affected columns satisfy `(i-cx)^2+(j-cy)^2<=r^2`; the H-affected columns use center `(m-1-cx,cy)` with the same r. Draw these descriptors before constructing any outcomes; they are lawful image-feature analogues X supplied identically to every arm. There is no sampled target outcome in X.

For world s, let `a_js=1/4` on its C-affected columns and1 elsewhere; `b_js=1/4` on its H-affected columns and3/2 elsewhere. Nominal world has a=1,b=3/2 everywhere. Define a single native field

`Y_(j,+/-,1)=2 +/- a_js`, `Y_(j,+/-,2)=3 +/- b_js`.

Values are positive. For every tree region v, `C_v=mean_top(program1)-mean_bottom(program1)=2*mean(a_js)` and `H_v=variance(program2 over all top/bottom supports)=mean(b_js^2)`. Thresholds are `tau_C=5/4` and `tau_H=37/32`, strict. Independently recompute variance from the native fields, not from a hidden binary label shortcut. Fixed nominal prediction is the common consistency witness; every nominal atom passes. The law is an artificial finite mixture of coherent local amplitude errors, not a validated RNA/count-noise or histology model.

ADVERSE has K=32 and the same weight rule and nominal mass. For each error world, draw arrays of uniforms for program C then H in row-major order; affected columns are those with U<1/4. These masks are part of the publicly supplied common scenario predictor, not target RNA features. They disrupt spatial mask compression and may make coarse truths disproportionately easy; report that behavior, including any loss of fine information. This is a scaling adversary, not distribution shift or a trained-model test.

NULL has two worlds of mass1/2: all amplitudes nominal versus all low. X is irrelevant. Every nonempty allowed statement fails in the low world, so rho=.5 and all four epsilon policies should abstain. A separate tiny uniform-world fixture with minimum mass>.05 verifies the degeneracy: at .05 only atoms with empty failure mask can occur. It is a diagnostic, not the claimed supportive regime.

### 7.2 Procedure and fair resource accounting

Implement exactly four arms: failure-mask tree DP, cached/warm-start MILP, SET-DP, joint-risk greedy/exchanges. Compile all four epsilons under **one second of report-layer wall time per context per arm**, on one numerical thread, after imports. Common native-field/operator/cache construction and common greedy initialization count against that second for every arm; measure once and charge the same cost, with no double charging when greedy is the arm. This includes all four epsilons, three greedy lambda values and exchange sweeps, not one free greedy start. Solver-specific construction and reuse count. Startup/imports are excluded only from the within-context latency endpoint and remain charged to the total experiment budget. Record cold first-context and later reused-template totals separately. If common preprocessing itself exhausts the cap, label that context computationally infeasible; do not award a winner on the remaining solver-only time or raise the cap after observing utility. Initialize empty feasible outputs before preprocessing. Use deadline checks within compilation/greedy/DP loops and pass only the remaining time to HiGHS; retain outputs whose complete independent feasibility verification finished by the deadline. Guard/return overhead is measured separately; an overrun cannot donate extra incumbent search to an arm. An uninterruptible overrun yields the last predeadline verified report or empty, with the overrun reported and charged to the total budget.

Before science, rotate three timing repetitions only on the literal four-pair desk fixture; check instrumentation and accepted warm starts, not efficacy. Scientific arms are ordered by a fixed Latin rotation of `(seed_index+context_index+scale_index) mod4`. No efficacy-driven parameter tuning, thread changes or best-of-repeated-timings selection.

The primary report is the epsilon=.05 proposal. Its expected utility and exact conditional any-wrong risk are integrated over the supplied finite law, without drawing expression outcomes or using a rank threshold. The other proposals verify common-family compilation cost and are secondary; this first gate does not test the later calibrated family. Save the native arrays or an exact regenerating manifest with hashes, every mask, proposed report, cost, expected true/false counts, risk, timings, search completion and memory. A clock-limited incumbent is safe here only because its exact known-law risk is directly checked; Section 5 explains the different requirements for learned rank calibration.

Run a separate up-to-ten-second reference MILP at epsilon=.05 on the 32 supportive contexts, initialized with the best feasible output from **all** arms. Reuse its warm matrix but count reference costs separately and in the total budget. Demand gap<=1e-9 and exact rational primal risk/cost checks when calling its value numerically optimal. Otherwise retain incumbent and solver upper bound as an interval. A reference timeout is unknown, never an optimality certificate. On tiny n<=8 fixtures, exhaustive antichain enumeration independently verifies DP/MILP/SET-DP optima and dominance; it is not a timed efficacy rival.

Prospective caps: deterministic checks<=60 CPU seconds; all scientific attempts and references<=900 process-CPU seconds, <=1800 wall seconds, peak512 MiB, outputs64 MiB, one numerical thread. Checkpoint after the first context or90 CPU seconds, and after25 active work minutes. At most one implementation repair after a demonstrated bug, preserving both sources and attempts and charged within the same caps; changing the method/generator/gate requires a new card. No installations, downloads, GPU or server. No C9/C11 scientific seed or array is reused.

### 7.3 Endpoints and interpretation fixed prospectively

Primary effect: extra *expected correctly answered distinct molecular questions* at epsilon=.05 under the same B and one-second cap, versus each of the three genuine controls. Require in each supportive seed, at m=32, both (i) at least one extra correct question/context on average and (ii) at least5% greater mean utility than that control. These are prospective computational advancement bars, stricter in absolute question units than .05; they do not change C9/C10 or establish biological importance. Report m=16 separately as the scaling check, not a favorable cell selector.

For each control and seed let d_i be the eight paired primary utility differences and t_obs=mean(d). Enumerate all256 sign vectors a in {-1,+1}^8 and calculate t_a=mean(a_i*d_i). The exact one-sided zero-location sign-flip p-value is `count{a:t_a>=t_obs}/256`, including equality and the observed sign vector. Require p<=.05/3 separately for every control in each required seed, in addition to the raw one-question and5% mean-gap gates. This is a prespecified test at zero, **not a positive confidence-bound claim**. Its null validity requires independent context differences with sign symmetry about zero (or the corresponding conditional sign-exchangeability); that is an explicit inferential assumption, not guaranteed by pairing alone. Record the complete difference vectors, mean and range so the gate is inspectable without that assumption. Eight contexts can give poor precision; inferential failure with otherwise adequate raw gaps is UNCERTAIN. No context or timing repetition is relabeled as a biological patient, and this inference does not extend beyond the registered synthetic generator.

Required headroom: a completed numerical optimum or independent exact DP must show at least one mean correct-question gap above the best one-second control at m=32 in each supportive seed. If the best control already solves the task, the operational *need for this computational mechanism fails* even if arithmetic checks pass. If bounds cannot resolve that gap, mark UNCERTAIN rather than declaring a speed win. Do not make another generator solely to produce headroom.

All outputs must have exact risk<=.05 and correct union cost. Any invalid report or truth/identity mismatch blocks positive interpretation and triggers the sole repair rule. Require both C and H each to contribute at least10% of candidate primary expected utility, and at least10% to arise from nonleaf questions; otherwise this comparison has not tested magnitude-plus-heterogeneity report planning at mixed granularity and is UNCERTAIN. Report the same type/granularity distributions for every control. No hidden rerouting repairs these screens.

Apply gate precedence as follows. (1) Invalid truth/cost/risk or an adapter/identity failure blocks scientific interpretation; apply only the registered repair rule and retain technical failure if unresolved. (2) Missing comparisons, exhausted common preprocessing, unresolved reference headroom or missing required query/granularity informativeness yield UNCERTAIN. (3) At a primary cell (one supportive seed, m=32, all eight contexts), report ABSORBED if a genuine control completes the optimum on every context, or the candidate/control reports and objectives coincide across the complete cell. Report NO-COMPUTATIONAL-NEED if numerical reference upper bounds show the best control's *mean* remaining gap is below one question. A single equal context does not trigger either verdict. Failure in one mandatory primary seed is enough to block the two-seed advancement gate. (4) With valid informative completed comparisons and resolved headroom, missing either raw gap bar is FAIL-ADVANCEMENT for this finite gate, not proof of zero population effect; adequate raw gaps with a failed sign-flip criterion are UNCERTAIN. (5) PASS-COMPUTATIONAL requires all raw-gap, sign-flip, validity, headroom and informativeness conditions in both seeds within the caps. NULL is an exact abstention/degeneracy check. ADVERSE has no win requirement; state any exponential state growth, timeout, memory pressure, coarse-report concentration and strong-control superiority without averaging it away.

Do not open72001 on a development failure or uncertainty. If both informative development seeds pass, the hub may freeze unchanged sources/config and run the same eight supportive m=32 contexts at72001 under a separately allocated remaining finite card; no automatic budget extension is created here. Only then consider a fitted native-law comparison and the four-proposal rank wrapper. Original real S5 still requires audited independent patients, a common frozen predictor/panel/scale, genuine calibration roles, native measured truth and real support/assay cost. R0's reused fold-specific predictions cannot fill that dependency.

### Exact next dispatch text

> Recover the complete mandate/current PLAN and this frozen C12 card. In new hub-assigned files implement the native two-program truth compiler, antichain/support/alias rules, sparse failure-mask DP, warm-started bundled-HiGHS MILP, SET-DP and joint-risk greedy/exchanges. First verify the four-pair witness, small exhaustive optima, dominance, empty/uniform degeneracy, cost, native variance and an accepted solver start within60 CPU seconds. Freeze source/config/roles before opening only62001/62002 as specified. Execute the finite known-law planning comparison; save exact reports, masks, objective/risk/reference intervals and all resource/attempt records. Do not fit a hazard/native learner, run real RNA analysis, open72001 or change the law/thresholds to seek a win. The hub independently checks native truth and every reported primary feasible solution; another design reviewer checks the reference comparison and the future four-proposal calibration boundary. Report computational pass/fail/uncertain only; this card cannot establish learned or real-patient N3 superiority.

## 8. Sources, novelty boundary and present disposition

Three targeted search queries and five primary page reads were used, with no PDFs or code downloaded. Reading was bounded to official documentation and author/institution-hosted records/abstracts; full paper methods were not reviewed. These sources support attribution and control selection, not a literature-completeness or novelty verdict:

- [Ono, Kuwata and Balaram, Joint Chance-Constrained Dynamic Programming, 2012; NASA record](https://ntrs.nasa.gov/citations/20150008714): joint-chance DP precedes this work; only the institutional abstract was read. Its sequential-control guarantee is not imported into this static molecular planner.
- [Beck, Castro and Cire, Combinatorial Cut-and-Lift, 2020](https://optimization-online.org/2020/03/7679/): the author-hosted abstract describes decision-diagram approaches to binary/chance-constrained optimization. No published speedup is asserted for our problem.
- [Scenario grouping and decomposition algorithms for chance-constrained programs, 2017](https://optimization-online.org/2017/02/5853/): the primary record locates scenario-grouping/MILP competition; full implementation and numerical claims remain unread.
- [HiGHS official project](https://highs.dev/) and [SciPy milp documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html): establish available solver concepts, objective/constraint/status interfaces and the importance of returning incumbent/gap status. Current web SciPy documentation is newer than the locally inspected1.16.3 runtime; the exact local adapter still requires its deterministic check.

The concrete remaining hypothesis is computational, and it can fail quickly against MILP or SET-DP. The candidate is ready for that bounded falsification specification, not for a claim that bolder framing has delivered the user's requested benefit. No new science was executed in C12; generic C11A checks and agreement with other agents remain implementation/reasoning evidence only.
