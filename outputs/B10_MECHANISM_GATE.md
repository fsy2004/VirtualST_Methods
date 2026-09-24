# B10 scalar joint-cost frontier: independent mechanism review

> Historical English reconstruction of the 2026-09-23 D032 review. It reused the original mandate read in context and recovered AGENTS/PLAN/STATE. The reviewer wrote this assessment only: no experiment, network, source edit, or server operation. Proofs apply to frozen finite rational input, not a verified real error geometry, exchangeable patients, or useful science.

Verdict: exact J/T computation works in a sharply restricted structure. The route was a task-specific use of known partition optimization ideas. It could repair two B09 computational tightness gaps but did not yet justify a substantive new-method claim. N3 and the original research goal stayed; the special case could not replace real defect or strong-competitor evidence.

## 1. Exact elimination and full coverage

Require orthogonal cost coordinates ξ=(h,v_1,…,v_M) with ||ξ||²=h²+Σv_i². Each original error constraint must be exactly g_i h+ell_i v_i≥m_i, with scalar h and nonzero rational ell_i. For a nonempty report S of n equal positive weights and 0≤η<1, let k=floor(ηn)+1.

At fixed h, the least local cost to make i wrong is c_i(h)=(m_i−g_i h)_+²/ell_i², achieved by v_i=(m_i−g_i h)_+/ell_i. ell_i's sign vanishes in cost but must be restored in the witness. Set unused local blocks to zero. Costs are nonnegative, so minimizing over at least k wrong constraints is equivalent to choosing exactly the k cheapest:
J_η(S)=min_h[h²+Σ_{j=1}^k c_(j)(h)].
Finite minimization over error subsets commutes with minimization over h. The resulting perturbation may make extra queries wrong; the estimand requires at least k, so this is permitted.

Let r_i=(m_i−g_i h)/|ell_i|. Partition the entire real line by every hinge root m_i−g_i h=0 and pair crossing r_i=±r_j, deduplicate roots, and retain both unbounded tails. A crossing of two positive costs only needs r_i=r_j; the negative crossing is a safe redundant partition. Two zero costs or identical curves use fixed index tie-breaking. Parallel nonintersecting equations have no root; identical equations do not create infinitely many boundaries. Every isolated boundary is rational.

Within an open interval, the k cheapest costs and their positive active set A are fixed. The objective is Q(h)=a h²−2b h+c, with a=1+Σ_A g_i²/ell_i²>0, b=Σ_A m_i g_i/ell_i², c=Σ_A m_i²/ell_i². Clamp rational vertex b/a to the interval closure and evaluate. Squared hinges vanish continuously at hinge roots, and tied sorted costs agree at crossings; adjacent interval closures cover every boundary optimum. The h² term ensures a global minimizer. Float roots, tolerances, and epsilons are unnecessary.

At the best h, reselect the k cheapest on original costs, reconstruct the signed witness, and check original B/m constraints and norm exactly. A feasible witness alone proves an upper bound. Complete partition coverage plus minimization in every interval gives the lower bound. Timeout or an omitted interval forbids using the current best attack as exact J to publish.

## 2. Edge cases and calibration target

Negative or zero margins, g_i=0, negative ell_i, identically zero costs, and an optimum exactly at a hinge or ordering crossing are allowed. If at least k margins are nonpositive, J may be 0. Release still requires J>q strictly; equality refuses. Handle empty report outside the bad-report max, and q=∞ forbids nonempty release. ell_i=0, unequal weights, and cross-local terms cannot enter this interface through epsilon or dropping terms. Every error subset is reachable because each query has its own nonzero ell_i, so B09's purely antipodal unattainable geometry is outside the special case.

The exact calibration object remains T_F=max{J_η(S):S∈F and measured error proportion>η}, taking 0 for no bad report. An observed error mask only selects reports to include in the max. Each J minimizes across all queries of its report, not merely those actually observed wrong. Family, η, geometry generator, and patient boundaries stay frozen. Exact T creates no independent patients and changes no split-calibration assumptions.

Preserve two B09 counterexamples: diag(2,1,1,1,1,1) at η=1/3 has J=9/4 while V1/V2 abstain; one I_6 report with all six measured wrong has T=3 while the old union-leaf upper bound is 6. The first probes directional unequal cost; the second probes whether calibration computes J rather than measured-wrong-union I.

## 3. Correlated-local-residual counterexample that must be rejected

Take B=[[0,1,0],[0,3/5,4/5]], m=(1,1), η=1/2. True simultaneous attack cost J=5/4: witness (h,v_1,v_2)=(0,1,1/2) satisfies constraints, while weak-dual λ=(5/8,5/8) reaches the same lower bound. Replacing the rows by independent unit local blocks solely because each row has local norm 1 would yield false J=2. At q=3/2 this would falsely publish.

The original matrix test is therefore a mathematical requirement. Disjoint tissue regions do not entail separable error cost. A different orthogonal coordinate system is allowed only if it verifies the same Gram geometry; fitting an approximate decomposition does not certify the original system. This was an analytic construction, not a run by this reviewer.

## 4. Complexity and novelty limits

One report has O(n²) boundaries. Naively sorting again in each interval takes O(n³ log n) rational arithmetic operations, plus denominator and bit-length growth. It is neither linear nor free. Boundaries from all M queries might be reused, but each report remains to solve and explicit F enumeration for T remains. Nothing here solves an implicit whole-slide operation family.

For shared dimension r>1, the partition uses hyperplanes and a constrained convex quadratic within cells; one cannot independently clamp each coordinate. Naive cells may scale O(M^(2r)) for fixed r, losing tractability as r grows. For unequal weights, selecting errors at fixed h becomes an integer cover/knapsack at a strict weight threshold; choosing k smallest or cost/weight order is insufficient. If queries share local blocks, per-query costs cannot simply be summed. None of these extensions was implemented.

Conditional elimination, k-smallest squared loss, and partition solving are standard. The lead compared Meng et al. [arXiv:2604.11584v1 §§1/2.2](https://arxiv.org/html/2604.11584v1) on LTS and low-dimensional hyperplane arrangements, reading partial v1 text and v2 abstract; full v2 differences were not audited. This reviewer used the local literature/n3_b10_transfer.md record and did not reopen the web. Withdrawn 2203.10387 was not an algorithm or theorem authority. Combining one-sided cost, ridge, and patient-risk use does not automatically establish originality.

## 5. Verdict and next single gate

The reviewer read experiments/B10_scalar_frontier/run01.json. Four fixed examples agreed with independent exact-oracle J values 9/4, 3, 3/4, and 2/3; a calibration leaf recovered T=3. Both methods released 52/99 reports, and candidate query time was about 0.355 s against 0.148 s; the candidate was slower on that fixture. One artificial timing says little generally. No matched mature-baseline comparison at 16 or 24 queries existed; interface caps were not advantage evidence.

A direct comparator under the same geometry must receive the same cache, factorization, warm start, exact certificates, and input structure. Separate geometry, score, and solver axes. This batch supported an exact computational repair under strict conditions, no patient reliability or biological benefit.

The next gate was a real development input package with lawful strong predictor, patient and physical-support identity, and frozen regional-program queries. Check whether a few shared couplings occur after compiling the complete error geometry and retaining cross-residuals; assess whether useful tightness remains. Record whether direct operation calibration suffices. Without that, do not increase shared dimension, add frontier versions, or rent GPU for a special case. A lawful existing representation could support local empirical diagnosis; a true whole-slide feature job would need concrete inputs, compute, and budget before a user server-start request. Only later real utility and fair comparison could decide whether the original method objective was met.