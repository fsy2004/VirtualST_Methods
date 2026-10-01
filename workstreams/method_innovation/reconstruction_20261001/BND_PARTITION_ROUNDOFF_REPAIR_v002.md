# BND partition final roundoff repair v002

Decision: **FINAL_COMPUTATIONAL_REPAIR_2_OF_2_FROZEN_FOR_INDEPENDENT_REVIEW**. D125 / PLAN4.61 permits one numerical guard correction; efficacy remains unknown. Requested/inherited setting is gpt-6.1-sol / ultra; independent runtime identity is unavailable. Root remains sole runner/protocol/card/core/Git owner.

The V1 invocation is closed and retained: exit1 after17 fits,4 selections and20 predictions. Parent/D125 report failed feasibility1.355e-20, fresh relativeKKT1.113e-15 and solver status1. The failed coefficient was not saved; its lower-bound direction is inferred in the parent account. I inspected source, not real arrays or partial efficacy. The source independently enforces zero tolerance after its registered1e-10 feasibility check, which can reject roundoff despite successful fresh checks.

Only the new learner copy changes. It removes the two redundant strict predicates and preserves every other source byte, including returned solver coefficients. The objective remains min ||D theta-b||² subject to the mathematical box [0,1]^16. BVLS method/tol1e-12/max1000, freshly recomputed objective, feasibility1e-10, relativeKKT1e-8, deployment field allowance1e-10, all arms, preprocessing, menus, roles, support and endpoints remain unchanged. No projection, BOX clipping, alternative solver or additional tolerance is introduced.

The mathematical bound requires exact box coefficients and an exact stochastic partition. Numerical acceptance admits deviations up to the existing bound: coefficients may be slightly negative or above1; the existing deployment guard validates finite fields within [-1e-10,1+1e-10]. This is a numerical validation bound, not literal exact floating-point [0,1] membership, calibration or a risk theorem.

## Complete learner difference

```diff
--- src/m1_bounded_partition_learner.py
+++ src/m1_bounded_partition_learner_v2.py
@@ -245,7 +245,7 @@
     diagnostics = {"objective": objective, "relative_feasibility": feasibility,
                    "relative_kkt": float(np.max(np.abs(kkt))/scale),
                    "solver_status": int(result.status), "solver_iterations": int(result.nit)}
-    if not result.success or result.nit > 1000 or not np.isfinite(coefficient).all() or not np.isfinite(gradient).all() or not np.isfinite(objective) or feasibility > 1e-10 or diagnostics["relative_kkt"] > 1e-8 or np.any(coefficient < 0) or np.any(coefficient > 1):
+    if not result.success or result.nit > 1000 or not np.isfinite(coefficient).all() or not np.isfinite(gradient).all() or not np.isfinite(objective) or feasibility > 1e-10 or diagnostics["relative_kkt"] > 1e-8:
         raise NumericalFailure("BOX_FRESH_OPTIMALITY_FAILED", diagnostics)
     return _frozen(coefficient), diagnostics
 
```

## Affected verification and accounting

One targeted run passed **5 checks in0.017s**, exit0; process wall2.2496873s. Constructed D=[I16;0.2 I16] systems always mock BVLS. Four registered callbacks reproduce V1's rejection, accept v2 theta0=-1e-20 with identical coefficient bytes, reject theta0=-1e-4 despite zero KKT, and reject an interior coefficient with bad fresh KKT. A fifth source-only check proves exact copy-minus-predicates identity. Every callback verifies unchanged solver arguments and eager solver/iteration/fresh-validation counters.

This run consumes4/8 affected callbacks, all mocked:0 fit_arm invocations,0 numerical solver/model fits,0 real inputs,0 resource fixture replay,0 full-suite replay and0 test repeats. Previous author19 + new4 = **23/72**; prior shared43 + new4 = **47/128**, before later independent review. The separate root14-fit resource fixture and realV1's17 fits remain separate histories. Shared computational repair allowance is **2/2 exhausted**; unused callback capacity grants no further repair.

## Freeze and provenance

- Original learner SHA256: `6ba38813a413536c064056bbb33dc5a4bc08fb33834b812e984f73d6bcbd6dfa` (unchanged).
- New learner SHA256: `a8bcde2748a7ca7d53b65a0f738b7ea208d22ac78ad80e291ad93586d3d61983`.
- New regression SHA256: `830a6901c843943bcfbb600efdcd157fa55a67da0ffc3ff6c46b61a580f8657e`.

The JSON binds the exact repair instruction, full/selected reading depth, source hashes and accounting. Whole mandate and current PLAN4.61 were read in separate calls; D125 and state/handoff tops reconcile the closed V1. No external source search is required for this source-local contradiction. Live HEAD at entry was c71da962ad192e1af2905c71366766024c45fe21. Original source/tests/implementation pair hashes were rechecked unchanged. Only the four authorized new files were written.

This author scope is complete and writes stop. Independent review and root's new prospective repair-evaluation card remain dependencies. Any later evaluation is explicitly a repaired rerun with17 prior + at most252 future real fits on adaptive material; this record releases no real computation and derives no efficacy from partial results.
