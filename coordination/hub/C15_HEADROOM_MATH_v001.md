# C15-H1: independent population-headroom mathematical review

2026-09-26 Asia/Shanghai. Owner `/root/c15_headroom_review`; inherited model/effort, independent runtime model telemetry unavailable. Sole repository `C:/Users/fsy/Desktop/VirtualST_Methods`. Read-only source/metadata review and original derivation; no source import, solver, probability-table computation, patient draw, native outcome-array read, fitting, integration, Git mutation or network operation. C14 remains closed. This is a new prospective diagnostic review, not a revised C14 result.

## Decision

**Mathematically suitable for the cheapest next diagnostic, with explicitly numerical and marginal-risk scope.** The proposed 116-variable LP contains every lawful context-only policy with population any-wrong risk at most .05, including finite-calibration algorithms after averaging over their calibration randomness. It does not bound every realized calibration policy individually. The original law, six unique questions, 29 cost-feasible reports and all old effect bars remain fixed.

The static source reviewed initially was SHA256 `be8bb166132039999b73531b2ba5c991aec8b1d448a481b4d915e92cc168f1ad`; the companion wrapper was `0baf107c5f5c76e906f02761984445f293b8c25bcbf1dd07a7331a55b35f1558`. No blocking mathematical implementation error was found. Before release, clarify that the nominal number is a numerical LP result and the 1e-6 envelope is assumption-conditional; interpret `Uupper-1` as the maximum reference utility permitting a population +1 gain; save the promised structural slack `4-Uupper` or remove that promise. Subsequent source changes need root's final hash-bound acceptance; this review does not authorize a scientific rerun.

**Pre-run follow-up accepted:** the complete revised source SHA256 `e665b7309e51449a85565264e42e899ad6986068dbac69f12255bc8a703db218` and complete revised card SHA256 `1184885ec3a8187a9b9d1dbd204f976d8c36d62b921d17dd0079c1daa65c4c06` were reread. They resolve those wording/output clarifications without changing the LP or law. The independent mathematical review therefore accepts this final source for root's prospective numerical diagnostic release, under all scope limits below. No execution or numerical outcome has been inspected by this reviewer.

## Exact object and LP

Let C be uniform on the four frozen C7 contexts. Let A contain EMPTY and every subset of Q1,Q2,Q3,Q4,Q5,Q7 whose acquired-support union has cardinality at most two. There are 29 actions. Q6 expands to Q1 AND Q3 and earns no additional utility. Each interval counts once, not once per signed inequality. No support-three action belongs to A. The pointwise utility ceiling is four.

For the unchanged SUPPORTIVE law with gamma_minus=gamma_plus=.8, define

`p_ci = P(question i is true | C=c)`,

`q_ca = P(all questions in a are true | C=c)`,

`r_ca = 1-q_ca`, and `u_ca = sum_{i in a} p_ci`.

EMPTY has `(u,r)=(0,0)`. The utility formula follows linearity of expectation even when selected questions are dependent. The risk uses the full joint probability; products of atomic probabilities are invalid here.

The exact primal is

`Ustar = max_pi (1/4) sum_{c,a} pi_ca u_ca`,

subject to `pi_ca >= 0`, `sum_a pi_ca = 1` for each of four contexts, and

`(1/4) sum_{c,a} pi_ca r_ca <= alpha = .05`.

Per-patient physical cost is enforced by membership in A, not by an average-cost constraint. Allowing arbitrary randomization and exact population law only relaxes estimation and calibration restrictions. This grants no fitted comparator oracle information.

## Why marginal finite calibration is included

Fix the independent fit/tune object F when its risk theorem is conditional on F. Let D be an independent calibration set, Z private randomness, and A(C,D,Z,F) the released action. Require `Y independent of (D,Z,F) given C` under this fixed test law and no target-Y access in action selection. More generally, all lawful deployment information must be exhausted by C or be conditionally uninformative about Y given C. Informative extra histology features, target measurements or changed target laws require a different LP.

Set `pi_ca = P(A(c,D,Z,F)=a | F)`, averaging D and Z. Iterated expectation gives exactly the primal utility and risk. Thus an algorithm satisfying `P(any wrong | F) <= .05`, marginalized over independent calibration and the new patient, has `E(correct distinct utility | F) <= Ustar`. If validity is only unconditional over F too, average F as well. This requires an actual marginal-risk guarantee, not merely an observed risk-screen pass.

For a realized calibration set d, its conditional risk R(d,F) can exceed .05 even when the algorithm is marginally valid. Its conditional utility can consequently exceed Ustar without contradiction. Independent test patients are iid conditional on the shared fitted/calibrated object, but generally dependent after averaging over that shared object. Do not apply an iid Hoeffding bound around the unconditional Ustar while ignoring calibration randomness.

## Dual and independent audit

The dual is

`min_{lambda>=0, t_c real} alpha lambda + (1/4) sum_c t_c`,

subject to `t_c + lambda r_ca >= u_ca` for all 116 context/action pairs.

For any nonnegative lambda, choose `t_c = max_a(u_ca-lambda r_ca)`. This is an independently reconstructible upper certificate: multiply each inequality by pi_ca/4, sum, then use the risk constraint. EMPTY ensures each t_c is nonnegative, though the formal dual allows unrestricted t_c. A feasible bounded primal and EMPTY imply finite attainment and no duality gap; the certificate's upper-bound property itself needs only weak duality.

The minimization solver receives negative utility, so `lambda = -result.ineqlin.marginals[0]` has the correct sign. Clamping it to zero and recomputing all maxima remains a dual-feasible construction in exact arithmetic. Do not trust an optimizer success flag alone. Audit saved coefficients and pi independently: all 29 action identities/supports, four row sums, nonnegativity, weighted risk, weighted utility, lambda sign, all dual inequalities, dual objective and primal-dual gap. The proposed residual <=1e-8 and absolute gap <=1e-7 are numerical diagnostics, not an exact proof. A small primal risk violation cannot certify a feasible lower bound; a lawful repair is to mix the complete policy with EMPTY by factor `min(1, alpha/R)` and recompute both endpoints. Do not silently call the unrepaired point feasible.

If a solver supplies approximate t values, repair each to at least `max_a(u_ca-lambda r_ca)` before using it as an upper certificate. Floating-point evaluation still needs outward rounding or explicit arithmetic-error allowances for a rigorous numerical bound. Save the full primal and dual even when an optimal sparse solution uses only a few actions. The literal one-context witness EMPTY `(u,r)=(0,0)` versus `(2,.2)` at alpha .05 has exact optimum .5, with nonempty-action probability .25 and dual lambda10, t0.

## Probability errors and source mapping

The frozen integration diagnostics are not rigorous enclosures. For actual enclosures `q^- <= q <= q^+` and `p^- <= p <= p^+`, the optimistic LP uses `r^- = max(0,1-q^+)` and `u^+ = sum_i min(1,p_i^+)`. Every true feasible policy is feasible for this relaxed risk constraint, and its true utility is no larger than its relaxed objective. Therefore any rigorously evaluated dual certificate for this optimistic LP bounds the true Ustar. For a feasible lower reference use pessimistic risk `1-q^-` and utility `sum_i p_i^-` instead.

The proposed fixed delta=1e-6 sensitivity uses `r^- = max(0,rhat-delta)` and `u^+ = min(|a|,uhat+|a|delta)`. These directions and cardinality factors are correct **conditional on the event-error assumption**. The upper utility is a possibly loose enclosure and need not describe a mutually consistent joint law. EMPTY stays exact. If each saved component probability has absolute error <=delta and mixture weights are exact, convex mixing preserves delta; uncertain softmax weights and arithmetic need additional bounds. Two quadrature tolerances agreeing, or a QUADPACK reported error being small, does not establish these rigorous component or mixture enclosures.

Source inspection verified C7 `fixed_fields` context order `product((-1,1),repeat=2)`, beta rows `(-.5,.8,-.6),(0,0,0),(-.5,-.8,.6)`, and softmax mixing. The C14 source's gamma grid maps index8 to .8; source keys are `minus/08/c/j`, `center/00/c/j`, `plus/08/c/j`. The new lexical report enumeration matches C14's original canonical order and checks stored report IDs/context. Singleton reports supply the six atom probabilities. Full joint probability plus atom marginals suffice; no new integration or native outcome array is needed.

## What a lack of headroom would support

For any actual comparison reference with valid population utility lower bound Lref under the same averaging and information regime, `Uupper-Lref < 1` rules out the absolute +1 population benefit against that reference. The unchanged 5% requirement additionally needs `Uref <= Uupper/1.05`; for +1 it needs `Uref <= Uupper-1`. An old empirical mean is not Lref. An analytically feasible true-law policy can document attainable oracle utility, but its lower bound is not automatically a lower bound on any fitted control, and cannot prove fitted superiority or fitted impossibility.

A low Uupper can justify redirecting design effort away from repeating the same C7 residual-tolerance task under unchanged large gain bars. It is evidence about that task's limited population opportunity, conditional on the numerical qualifications above. It does not establish a theorem that the existing 64-patient gate is impossible: observed sample means fluctuate, a realized calibration policy can have risk above .05, and the risk screen is itself finite-sample evidence. Full N3 molecular magnitude, gradient and nonlinear heterogeneity remain the objective; this C7 task has no H. Preserve C14 law/results and design the next distinct mechanism/test prospectively. A superiority theorem is not an entry requirement for that next finite test.
