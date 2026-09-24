# B09 N3 independent mathematical and implementation review

> Historical English reconstruction of the 2026-09-19 review. It evaluated joint-field attack cost, reusable certificates, and report-risk computation under innovation_program_v0.3 §3 and the proposed B09 implementation. It did not adjudicate scientific utility or originality priority, and used no network, install, real data, or model training. Source-review findings are separately recorded in §8.

## 1. Safe, reusable base certificates

For measured y=yhat+Lξ and an error defined by d_i a_i^T y≤τ_i, set B_i=−d_i a_i^T L and m_i=d_i a_i^T yhat−τ_i. Then joint error constraints are B_E ξ≥m_E and I(E)=inf||ξ||² over them. A sign-convention change must change B and m consistently. A tie is an error and cannot be replaced with a positive epsilon.

Every λ≥0 supplies the global lower bound d_E(λ)=2λ^T m_E−||B_E^Tλ||²≤I(E). For any feasible ξ, ||ξ||²−d_E(λ)=||ξ−B_E^Tλ||²+2λ^T(B_Eξ−m_E)≥0. This weak duality does not require full rank, actual residuals in the image of L, Slater, or solver success; if E is infeasible, I(E)=∞ and the bound still holds. λ=0 gives 0. Numerical nonconvergence is not infeasibility. Floats may propose λ, but release requires exact or conservative verification of λ, B, m, and the comparison.

At frozen radius q, only d_E(λ)>q proves E cannot all be wrong in the ball, yielding Σ_{i∈E}z_i≤|E|−1. Equality is insufficient because an optimum may lie on the radius boundary. A singleton certificate rules out one error; pair certificates form a conflict graph, whose clique can contain at most one error inside the ball. Graphs and certificates may be reused across reports for the same patient and B,m,q, never across changed geometry, threshold, or direction. These are standard convex-QP dual and conflict constraints, not a new theorem.

## 2. Weighted cover and strict risk threshold

Given verified cuts Σ_{i∈C}z_i≤κ_C and nonnegative cover coefficients c_C such that Σ_{C∋i}c_C≥w_i for every possibly wrong query, Σ_iw_i z_i≤Σ_Cc_Cκ_C=U. Proven-impossible singleton errors may be removed from the cover, but the report-risk denominator remains the original W(S). A clique has κ=1; an ordinary hyperedge has κ=|C|−1. They are not interchangeable. A float LP only proposes coefficients; convert to exact nonnegative values and exactly fill any uncovered weight with singleton covers to recover safety, potentially less tightly.

If all frozen weights are rational, compute their common positive rational lattice step g from exact denominators and integer gcd. Error weight is a nonnegative integer multiple of g, so g floor(U/g) remains an upper bound. Approximate-looking integer floats cannot justify integer rounding. Any finite binary float can be interpreted as a rational, but its exact step may be too small to help.

Release when a safe upper bound on error weight is ≤η times the original report's total weight, because bad means strictly greater. An infinite q, NaN, inconsistent semantics, or unverifiable certificate blocks any nonempty report. At finite q, a report with no feasible bad attack has J=∞; handle an empty W=0 report separately.

## 3. Safe branch directions

An attack-subset branch has forced wrong F, optional wrong R, and excluded queries. Monotonicity gives F⊆E ⇒ I(F)≤I(E), so a valid lower bound for F applies to every E in the node. Three safe pruning rules are: a valid lower bound on F strictly exceeds q; weight(F∪R)≤η times original report weight so no strict bad subset exists; or a verified packing upper bound cannot exceed the strict bad threshold. A certificate J>q needs complete coverage of attack candidates with safely pruned nodes. One node or one search path's bound is not a global J lower bound. To report a numeric J lower bound, take the minimum valid lower bound over all remaining covering nodes while accounting for completed branches; taking the maximum is invalid. A feasible wrong-set perturbation with cost ≤q disproves certification at q. Failure to find one is merely undecided.

Under identical geometry and report family, exact enumeration or generic QP and the branch method compute the same J and T. Possible contribution is structured reuse, tighter finite-resource bounds, lower cost, and real recovered use, not a rewritten statistical guarantee.

## 4. Calibration upper bounds and potential vacuity

For a branch of reports B with query union U_B and actual wrong queries E_actual, every actually bad S in B admits E_actual∩S as a bad attack candidate and E_actual∩S⊆E_actual∩U_B. Therefore max_{bad S∈B}J(S)≤I(E_actual∩U_B). A perturbation verified feasible for all these wrong-query inequalities supplies I≤||ξ||². A branch with no bad report contributes 0. A low-rank pseudoinverse residual is a witness only after the constraints are checked; otherwise the upper bound remains ∞. If observed-error classification is numerically uncertain, conservatively enlarge the error set, never omit tie errors.

Counterexample: F={{1},{2}}, B=(1;−1), m=(1,1), with both claims observed wrong. Real residuals need not lie in L's image, so such labels can occur. Each singleton report has J=1 and true T=1. The root union requires ξ≥1 and ξ≤−1, so it has no witness and UB=∞; splitting into two leaves lowers UB to 1. Thus calibration-family branching controls whether finite q is even possible.

With fixed true T, geometry, and family, patient bounds U_i≥T_i imply split q_U≥q_T. Proving J>q_U at deployment uses the original ordering event. Tightening computation for the same frozen score is not selecting a new score. Changing F, geometry, η, or main family after looking at calibration labels is outside the argument. The guarantee assumes independent exchangeable calibration and test patients and is joint marginal over them, not conditional for each patient.

## 5. Tightness counterexamples to retain

These mathematical fixtures do not replace real data.

### 5.1 Pair cuts miss higher-order simultaneous failure

Let B=I_3, m=(1,1,1), q=2, w=(1,1,1), η=2/3. Every pair has I=2, so equality permits no strict pair conflict. All three cost I=3, hence J=3>q. Pair-only cover is 3, above allowed error weight 2, and abstains. A triple hyperedge gives a valid bound of 2. This refutes general sufficiency of pairs, not weak duality.

### 5.2 Even all pair conflicts may yield a loose fractional clique cover

For five cyclic queries take B_i=e_i−e_{i+1 mod 5}, m_i=1, q=1, equal weights, η=2/5. A singleton costs 1/2, adjacent pair costs 2, and nonadjacent pair costs 1. The conflict graph is a five-cycle. Every triple contains a conflict edge; at most two errors fit the ball, so J>1.

Each clique has at most two vertices. Any fractional clique cover has coefficient sum at least 5/2, and weighting each of the five cycle edges by 1/2 reaches that bound. Raw fractional cover cannot certify a threshold of 2. The exactly established integer lattice g=1 permits rounding 5/2 down to 2 in this special case. That cannot become a floor rule for arbitrary real weights.

### 5.3 All impossible-subset cuts still do not make the LP tight

For B=I_6, m=1, q=2, equal weights, η=1/3, at most two errors fit, so J=3>2. Even after adding every impossible E with |E|≥3 and cut Σ_E z≤|E|−1, fractional z_i=2/3 satisfies every cut, yielding LP upper bound at least 4. Give each of 20 triples coefficient 1/10: each query receives unit cover and capacity sum is 4, proving this hyperedge-cover optimum is 4. Integer-lattice rounding leaves it 4, unable to certify allowed weight 2.

More generally B=I_n,m=1,q=h,equal weights has true capacity h, while all such subset cuts have LP bound n*h/(h+1). A search limited to subsets of size at most h discovers no cut; exhaustive subsets cost exponentially and the relaxation can remain loose with n. More hyperedge search does not automatically repair integrality. Stronger capacity/energy bounds or integer optimization would be a future registered test, not a silently added third mechanism in this batch.

## 6. Independent audit of V2 energy capacity

After §5.3 the lead used its second and final allowed version, adding a report-level spectral energy capacity bound to V1 cut/cover. For m_i>0 and w_i≥0, a wrong query implies (w_i/m_i²)(b_i^Tξ)²≥w_i. Other squares are nonnegative. Define M_S=Σ_{i∈S:m_i>0}(w_i/m_i²)b_i b_i^T and c_0=Σ_{i∈S:m_i≤0}w_i. For ||ξ||²≤q, error weight ≤c_0+ξ^T M_S ξ≤c_0+qρ, with a verified ρ≥λ_max(M_S). Take the minimum with report total weight and V1 cover, then apply only valid exact-lattice rounding. Require q≥0; m_i≤0 cannot use the positive-margin square test.

This standard quadratic energy bound tightens the I_6 fixture to exactly 2, but proves neither general tightness nor a new spectral theorem. Trace and the largest Gershgorin row bound each dominate λ_max for the PSD M; their minimum is safe. A float proposed eigenvalue needs a verified PSD test of ρI−M before use. The zero-pivot case must be handled as semidefinite, not misread from a failed ordinary Cholesky. Gershgorin tightness can vary under orthogonal reparameterization of the latent space; true spectrum does not, so rotation is a necessary stress check.

Complementarity failures: with B=(1;−1), m=(1,1), q=1, equal weights and η=1/2, the two errors cannot coexist, pair cuts give capacity 1, but energy M=2 gives 2 and cannot certify. For B=diag(10,1,...), m=1,q=1, true maximum error count is 1; the energy maximum eigenvalue 100 clips to report total weight, while a complete pair-conflict clique gives 1. Energy does not replace conflict structure.

V1+V2 still fail when B=diag(2,1,1,1,1,1), m=1,q=2,equal weights,η=1/3. Every pair costs at most 2, giving no pair conflict. The cheapest triple costs 1/4+1+1=9/4>2, so true capacity is 2 and J=9/4. All ordinary hyperedge cuts still have fractional cover 4. Spectral maximum eigenvalue 4 gives 8, clipped to W=6. The combined bound is 4, still above the allowed 2 after lattice rounding, and abstains. Only one I_6 direction scale changed, exposing a realistic unequal-variance gap. No third mechanism was added; real-geometry bound tightness and a generic solver became the next gate.

## 7. Numerical and deployment priorities

- Specify whether certificates apply to exact mathematics of frozen finite-precision B,m or to an ideal A,L before floating multiplication. Converting B,m to Fraction after float multiplication does not bound upstream rounding; an ideal-operator claim needs exact construction or propagated numerical error.
- Reject or conservatively handle candidate λ/cover overflow, negative or NaN coefficients, dimension mismatches, and index mismatches. Solver success alone is not certificate verification.
- Separate calibration's RNA access from deployment; deployment needs only H&E-derived prediction, frozen query, and training-only geometry.
- Freeze program, reference, family, risk definition, weights, thresholds, geometry, and q for one input. Reusable caches bind their values/hash, never old cuts after a query changes.
- Head-to-head work must separate same-geometry exact oracle, generic QP/integer method, pair-only, hyperedge/cover, and an unrounded variant; report compute and conservatism together.


## 8. Read-only implementation review and actual checks

src/n3_joint_field.py was read-only reviewed at SHA-256 1056c1cc1a44852ab99bd1efcf56508607ed83e3d3751216aae0a534327a4175. The reviewer did not modify source or tests. No wrong release was found on the finite certificate paths inspected; this is not formal verification or proof of whole-slide validity.

- _repair_ray handled upper and lower limits along a positive proportional ray, then reperformed exact primal verification; failure to repair could not create a finite UB.
- _psd used positive-pivot Schur elimination and zero-pivot-row checks consistent with symmetric PSD testing. A spectral candidate replaced a conservative Gershgorin bound only after exact verification.
- Nonnegative dual and cover coefficients, singleton filling of uncovered weight, positive rational lattice rounding, inclusion of full weights for nonpositive margins, and strict-bound directions were checked.
- Every calibration-search leaf covered all truly bad reports; inherited parent witness UB combined with child witness by taking a minimum in the safe direction, and exhaustion of search budget did not drop unresolved branches.
- Nonfinite q did not release nonempty output. Negative q, invalid η, NaN, dimension or hash mismatch took rejection/error paths. Numerical solver status was never treated as a mathematical certificate.

Actual independent computations, all on artificial mathematical input:

| Check | Observed result | CPU measurement |
|---|---|---|
| stdlib Fraction calculations for I_3, five-cycle, I_6, heteroscedastic fixture | I_3 J=3; five-cycle adjacent pair=2 and nonadjacent=1; I_6 J=3 and full-hyperedge cover=4; unequal-variance J=9/4. | process_time displayed 0.0 s at available resolution, not a zero-cost claim. |
| seed=90231, 80 random 2D rational query systems, 780 integer-grid witnesses inside radius, plus dual/primal checks on first three attacks per system | No energy bound below a constructed feasible error weight, dual above a feasible attack cost, or primal cost inconsistent with reverified witness was found. | 0.046875 process CPU s. |
| seed=9017, 150 random symmetric 3×3 integer matrices compared with signs of all principal minors as independent PSD criterion | _psd agreed for all; zero-pivot valid/invalid and rank-one boundary also checked. | Combined with next line in one run, 0.171875 process CPU s. |
| Construct B=diag(2,1,1,1,1,1), all 42 valid cuts of size≥3, call cover/spectral/certify | cover=4, energy=6, final status undecided, error-weight UB=4; reproduced joint V1+V2 failure. | Included in 0.171875 s run. |

Three shell checks took about 3.69 s combined wall time. For cross-agent accounting, they were conservatively booked as four seconds, far below the allocated 30 s CPU ceiling. Exact mathematical values and seeds above remain; the finite-grid checks do not replace dual or energy derivations.

One unimplemented item was explicitly recorded: cover_capacity used each cut's |C|−1 capacity and did not construct capacity-one greedy cliques from a pair-conflict graph. Thus clique aggregation could not be claimed implemented. For B=I_4,q=1, the full pair graph has true capacity 1, while current pair-edge cover can give 2; V2 can cover that particular case without expanding V1's implementation. The lead was notified to register this accurately instead of adding another module in this batch.

Unfinished evidence included real-patient calibration, whole-slide complexity/memory/deadline, fair utility versus strong predictors and generic solvers, and externally true source/support/frozen-design hashes. Any later source change must be diffed against the certificate paths reviewed.
