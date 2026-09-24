# B11: research realignment and the next comparative algorithm test

2026-09-24. Independent design review after rereading the complete archived original request, current PLAN/STATE, and B09/B10 evidence. This report introduces one algorithm hypothesis; it reports no new experiment, literature search, data acquisition, or scientific success. Historical inputs remain preserved in `archive/20260924_pre_english/`.

## Goal and drift correction

N3 must make H&E-derived spatial molecular predictions more useful for regional comparison, heterogeneity discovery, and subsequent measurement under an explicit patient-level error criterion and measurement budget. Nature Methods remains the intended methodological standard, not an achieved classification. A useful new technique or substantial improvement requires consequences for this scientific task, fair strong comparisons, independent patients, and reproducibility.

B09 established sound computational components but retained an anisotropic case where the direct QP certified a report and the candidate could not. B10 recovered exact values only for one shared scalar, disjoint local factors, and equal weights. Its 99-report experiment matched the direct method's 52 releases and was slower: approximately 0.355 versus 0.148 seconds. These are computational findings, not patient efficacy results.

Two corrections are necessary. Restricting N3 to a scalar optimization problem substitutes tractability for the intended scope. Making a complete real-data package a prerequisite for further algorithm revision also stalls work that can already be falsified locally. Proceed on two concurrent tracks: one bounded comparative algorithm experiment and public-source preparation. A negative comparison requires a documented method revision; documentation polish and missing data do not satisfy that requirement.

## Fixed estimand and one algorithm hypothesis

For frozen query geometry `B`, margins `m`, positive weights `w`, report family `F`, and error fraction `eta`, retain

`I(E)=inf{||xi||²: B_E xi >= m_E}`,

`J(S)=min{I(E): E subset S, w(E)>eta*w(S)}`,

`T_F=max{J(S): S in F is actually bad}`, with zero for no bad report.

Deployment requires a verified lower bound on J strictly above q. Calibration requires an upper bound on T. Observation labels identify bad calibration reports; they must not restrict J to the observed failed queries. Changing B, F, or the risk target is a separate methodological change.

**Hypothesis:** a node-conditioned residual-energy completion bound can remove many impossible attack completions while preserving general correlated geometry and unequal weights, improving verified J/T bounds per unit of computation over strong direct search. This addresses the remaining combinatorial search and anisotropy bottleneck. It does not extend the scalar special case or replace cross-region residuals by independent noise.

## Finite implementation and safety argument

Implement one attack-subset branch-and-bound modification. A node contains forced failures A, eligible additional failures R, and exclusions from the selected attack subset. Exclusion does not assert that a query is biologically correct. Preserve all unprocessed nodes on interruption.

For any verified nonnegative multiplier lambda on A, let

`v=B_A^T lambda; d=2*lambda^T m_A-||v||²`.

For every feasible completion,

`||xi||² >= d + ||xi-v||²`.

This follows directly from the existing weak-duality identity; it does not require an exact QP optimum. For each nonzero remaining row define

`r_i=m_i-b_i^T v; c_i=(r_i)_+²/||b_i||²`,

`H_R=sum_{i in R} b_i b_i^T/||b_i||²`.

Let rho be a verified upper bound on the largest eigenvalue of H_R, and C a lower bound on the minimum sum of c_i needed to complete the strictly bad weight threshold. Then

`node_LB=max(0, d+C/rho)`

is valid: every completion incurs at least C normalized positive-margin energy, which is at most `rho*||xi-v||²`. Equal weights permit selecting the required number of smallest c_i. Unequal rational weights can use a fractional covering relaxation at an exactly computed necessary weight threshold; its optimum is a lower bound, never an exact integer cost claim. Zero rows require exact always-failed/unreachable handling rather than division. No sufficient remaining weight makes the branch irrelevant. Farkas certificates remain available.

Use the strongest verified node bound already available. A feasible complete attack supplies an upper bound. Global lower bounds must cover every live branch; a promising explored branch is insufficient. The same J search supplies calibration upper bounds, with infinity retained for unresolved reports when necessary. Initial scope is finite explicit report banks and existing rational verification; implicit whole-slide report optimization is not claimed.

The diagonal sanity check is immediate. At the root, `B=diag(2,1,1,1,1,1)`, unit margins/weights, and `eta=1/3` give `v=0`, `rho=1`, and `C=1/4+1+1=9/4`. The new root bound reaches the exact J that B09 missed. This is an analytic prediction, not a new run.

## Decisive minimal comparison

Freeze one small panel before running: the retained diagonal and calibration-leaf cases, general correlated rational B outside B10's structure, mixed signs and margins, unequal weights, and nearly collinear rows. Include the correlated-local example with true J=5/4; replacing its geometry by independent rows would incorrectly give 2. Include antipodal rows, where this energy bound can remain weak and an exact infeasibility certificate is necessary. Correlation can inflate rho enough to erase the proposed gain; that is a prespecified falsifier, not a case to remove.

Compare against the strongest runnable direct QP search with identical B/F/w/eta/q, exact witnesses, Farkas handling, warm starts, factorization reuse, subset caching, branch ordering, incumbent access, and resource limits. Grant it standard normalized-energy inequalities as well. Compare a baseline using those bounds with the proposed node-conditioned completion bound; also retain the existing cached direct enumeration wherever feasible. Do not manufacture an advantage from the current baseline's arbitrary report-size cap. If an available generic solver already provides the same conditional relaxation, include that version: absorption by a mature solver is a valid negative result for a distinct-method claim.

First verify small-case J/T against an independent exact oracle, including strict thresholds and interrupted searches. Then record certified decisions, calibration-bound gaps, QP calls, visited/pruned nodes, peak memory, and total wall time, including proposal construction and rational verification. Use a fixed small set of paired timing repetitions, separate cold setup from repeated-report costs, and stop at the registered CPU budget rather than searching for favorable instances.

The minimum computational improvement requires fewer unresolved decisions or tighter J/T bounds at the same budget, or a reproducible reduction in total time to the same certified result. Pruning alone is insufficient if bound construction costs more. Require improvement in prespecified correlated, non-scalar settings, not only the diagonal sanity case. Any invalid bound fails the candidate immediately. If direct methods absorb the benefit or all gains disappear after full costs, preserve the result and revise the completion relaxation or search objective at the diagnosed bottleneck; do not relabel caching or relax the comparison. This local gate supports only computational progress. Standard duality and energy inequalities are not novel theory.

## Parallel public-source preparation and real-data bridge

Prepare public sources concurrently: accession-to-patient/block/section provenance, duplicate relationships, matched image/expression files, physical support and registration, licenses, exact versions and bytes, and an admissible strong predictor or feature source with preprocessing and pretraining lineage. Use existing source records before acquiring duplicate files. Assemble the smallest justified development package and retain all exclusions. This work must continue if the local algorithm fails; algorithm revision must continue if data preparation is incomplete.

Real patients are required to establish the actual failure prevalence after strong prediction and direct calibration, the useful geometry, exchangeability limits, and improvement in correctly retained regional molecular conclusions at the same error and measurement budget. They are not required to prove bound safety or run the local comparative gate. Preserve patient separation for mean fitting, geometry fitting, calibration, and evaluation; spot counts cannot supply missing independent patients. Standard 95% split calibration needs at least 19 independent calibration patients for a potentially finite quantile, not merely 19 sample labels.

After a computational gain, bridge the unchanged estimator to the prepared real queries and compare geometry, score, and solver effects separately. Freeze scientific endpoints and the full operation family before inspecting evaluation outcomes. If representation extraction later requires a server, prepare its exact task and budget and request startup then. No new approval stage is needed for already authorized local design, implementation, comparison, or source preparation.
