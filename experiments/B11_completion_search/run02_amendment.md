# B11 run02: transport verified duals before proposing child QPs

Registered on 2026-09-24 after run01 and before run02. The eight cases, all reports, exact oracle, radii, three rotating timing repetitions, common certificate standard and total 120-second CPU ceiling remain unchanged. This is an adaptive development revision, not fresh confirmation. Run01 source snapshots and results remain intact.

Run01's node-conditioned bound cut QP calls in correlated6 from 35 to 22, but median total time rose from about 0.0338 to 0.0393 seconds; cached direct enumeration took 0.0169 seconds. The candidate did not establish a net gain over the strongest comparator. Computing a child's QP before deciding whether its branch can be pruned wastes the proposed certificate's main opportunity.

The revised mechanism transports an ancestor's verified dual into the child before a new QP proposal. For ancestor-forced A and dual-derived v,d, partition the child's further constraints into newly mandatory U and eligible R. Their residual costs c_i are defined using the same original B. Every completion obeys

`||xi||^2 >= d + [sum_{i in U} c_i + fractional_cover(R, required_mass)] / rho(U union R)`.

The proof is the same weak-duality identity and normalized-energy inequality. No row, correlation, sign, margin or weight is changed. The strongest common baseline also checks its unconditional normalized-energy bound and inherited forced-set bound before a new QP. Both arms use identical incumbents, branch order, warm starts and cache; only the transported conditional residual bound differs. The cached direct comparator retains all exact pair-Farkas refinements.

Accept only correct global intervals and the original net computational-gain gate, including correlated non-scalar cases. A faster diagonal example alone is insufficient. If the cost of bound construction still consumes the saving, preserve the negative result and use the diagnosed bottleneck for the next algorithm proposal rather than weakening this panel. Peak native memory remains unmeasured and supports no claim.
