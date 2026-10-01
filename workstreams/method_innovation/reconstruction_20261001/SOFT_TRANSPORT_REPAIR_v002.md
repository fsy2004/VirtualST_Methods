# Soft transport computational repair v002

D117 TR_SOFT_R1 is still the second correctness package only. This receipt records the independently identified hard-diagnostic label defect and root-authorized computational repair **2 of 2**. Original IMPLEMENTATION_v001 and NUMERICAL_SPEC_v001 pairs remain immutable. Source/test ownership stops after this delivery pending independent review; no repair allowance remains.

## Actual defect and repair

The hard branch computes a finite base objective at the freshly row-projected iterate even when its columns have not reached nu. The former unconditional role `BASE_VALUE_OF_NUMERICALLY_FEASIBLE_HARD_PLAN` could label an infeasible, budget-exhausted iterate feasible. Every materialized hard diagnostic now uses `BASE_VALUE_OF_HARD_ITERATE`. Its numerical value, scaling equations, objective formula, domain, tolerances, and hard-gap policy are unchanged. Nonmaterializable diagnostics retain `UNAVAILABLE_UNDERFLOW`.

A targeted maxiter1 regression uses the existing literal cost [[0,1],[2,.25]], mu [.4,.6], nu [.7,.3], tau .5 and hard columns. It checks nonconvergence, MAXITER_EXHAUSTED, field None, substantial wrong columns, the unconditional truthful role, finite base objective equality, and infinity for the infeasible constrained hard objective. The already converged hard test also checks the same role.

Underflow docstring/policy/failure text now explicitly refers to the **current returned iterate**. It does not establish that the optimum cannot be materialized. The reviewer's analytic hard example cost [[0,900],[0,0]], mu=nu=(.5,.5), tau1 has exact optimum [[.5-e,e],[e,.5-e]], e=1/(2(1+exp450)); all optimal entries are normal float64, although the initial returned iterate can have exp(-900)-scale mass. This example was not executed in this repair. The strict existing failure policy remains; no rescue, restart, annealing or added computation was introduced.

## Validation and budget

Exactly one post-fix invocation of `python.exe -B -m unittest discover -s tests -p test_m1_soft_transport.py -v` passed **14 tests in 0.414 s** (tool command wall 2.8185174 s including startup). The suite includes2 direct SLSQP arithmetic-oracle invocations; the package has8 such correctness invocations across all retained successful suites. These are not scientific model fits. No additional resource fixture was invoked: package total remains1.

The source AST is identical after ignoring string contents (comments excluded by parsing); exact diff below identifies only comments/docstring/diagnostic strings. Numeric operators/constants and readout are unchanged. The resource helper's normalized text is byte-identical, SHA256 9a3439186f833e4ddf6d828afc7cd8f6f1dbb19e3491112630120d341a3d7cfd. Resource operator inputs/values remain fixed; the prior resource receipt is not remeasured or reinterpreted.

The full actual unittest output and attempt addendum are in the companion JSON. There was no pre-fix numerical rerun, no new post-fix failure, and no additional repair.

## Exact-byte identities

| File | Before SHA256 | After SHA256 |
|---|---|---|
| src/m1_soft_transport.py | 1b1b255c49cb96a550512c6b16a1b4b763edb6d82369e6cfde454386abcbdc3d | 68e12aba49fb29e360d369c6f9ee7fdb254e3cb46f42b609e286ea6252ecfab9 |
| tests/test_m1_soft_transport.py | dcdc47141072b3fe13c9f02e47689a1b4949263c7db4e1ae2e75db9396e74a62 | 6d0fac38edbcdcf188af989bc83b21c5d36e3aec71c7188cf689202d57c8ded1 |

Frozen implementation MD/JSON and numerical spec MD/JSON hashes match their original bytes; exact hashes and sizes are in the companion JSON.

## Exact text diff

Diffs normalize line endings for display; the hashes above bind exact file bytes.

```diff
--- src/m1_soft_transport.py before repair2
+++ src/m1_soft_transport.py after repair2
@@ -126,15 +126,15 @@
     if np.isinf(kappa):
         separability = float(np.max(np.abs(g0-g0[:, :1]-g0[:1]+g0[0, 0])))
         stat_residual = separability
-        # This is the base value of the approximate hard plan. A finite primal
-        # gap is not certified by tolerance-level marginal feasibility.
+        # This is the base value of the hard iterate, which may be infeasible.
+        # A finite primal gap is not certified by tolerance-level feasibility.
         objective = transport_objective(pi, c, a, b, tau, 0.)
         potential_b = g0[0]-g0[0, 0]
         potential_a = g0[:, 0]+c.min(1)
         dual = float(potential_a@a+potential_b@b-tau*(pi.sum()-a.sum()*b.sum()))
         gap, raw_gap = None, None
         gap_status = "UNAVAILABLE_HARD_APPROXIMATE_FEASIBILITY"
-        objective_role = "BASE_VALUE_OF_NUMERICALLY_FEASIBLE_HARD_PLAN"
+        objective_role = "BASE_VALUE_OF_HARD_ITERATE"
     else:
         g = g0+kappa*(np.log(q)-np.log(b))[None]
         row_center = (pi*g).sum(1)/a
@@ -171,8 +171,9 @@
 
     One sweep updates u then v, and a fresh row projection precedes EVERY
     diagnostic. No epsilon floors/annealing/restarts/outer optimization.
-    Strict materialization policy: an active mass below the normal float64
-    range is reported as NUMERICAL_UNDERFLOW, never a converged zero column.
+    Strict materialization policy: a current iterate's active mass below the
+    normal float64 range is reported as NUMERICAL_UNDERFLOW. This does not
+    establish that the optimum is unmaterializable; no converged zero column.
     Infinity is a separately labelled balanced entropic control.
     """
     c, a, b, tau, kappa = _problem(cost, mu, nu, tau, kappa)
@@ -193,7 +194,7 @@
               "mode": "hard_column_control" if hard else "finite_soft_columns",
               "objective_evaluations": 0, "row_projections": 0,
               "line_search_evaluations": 0, "dtype": "float64",
-              "underflow_policy": "Reject unmaterializable or subnormal positive coupling; no epsilon/zeros",
+              "underflow_policy": "Reject current iterate's unmaterializable or subnormal positive coupling; no claim about optimum; no epsilon/zeros",
               "numerical_convergence_is_exact_theorem": False}
     if not np.isfinite(log_kernel).all():
         common.update({"status": "NUMERICAL_FAILURE", "failure_reason": "Cost/tau or row-offset arithmetic exceeded float64 log range"})
@@ -218,7 +219,7 @@
         common["iterations"] = iteration
         common["row_projections"] = 2*iteration  # update u and final output row projection
         if diagnostic["materialization_failure"]:
-            common.update({"status": "NUMERICAL_UNDERFLOW", "failure_reason": "Active positive mass is below reliable normal float64 range; no field released"})
+            common.update({"status": "NUMERICAL_UNDERFLOW", "failure_reason": "Current iterate's active positive mass is below reliable normal float64 range; no claim about optimum; no field released"})
             return common
         common["objective_evaluations"] += 1
         if not np.isfinite(diagnostic["objective"]) or not np.isfinite(diagnostic["stationarity_residual"]):
--- tests/test_m1_soft_transport.py before repair2
+++ tests/test_m1_soft_transport.py after repair2
@@ -112,6 +112,7 @@
         np.testing.assert_allclose(hard["coupling"].sum(1), self.mu, atol=1e-13)
         np.testing.assert_allclose(hard["coupling"].sum(0), self.nu, atol=1e-12)
         self.assertLess(hard["hard_separability_residual"], 1e-12)
+        self.assertEqual(hard["objective_role"], "BASE_VALUE_OF_HARD_ITERATE")
         self.assertEqual(hard["gap_status"], "UNAVAILABLE_HARD_APPROXIMATE_FEASIBILITY")
         self.assertIsNone(hard["duality_gap"])
         large = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1000., tol=1e-10)
@@ -164,6 +165,23 @@
         self.assertEqual(result["status"], "NUMERICAL_UNDERFLOW")
         self.assertIsNone(result["coupling"])
         self.assertTrue(np.isfinite(result["log_coupling"]).all())
+
+    def test_hard_budget_exhaustion_labels_infeasible_iterate_truthfully(self):
+        packet = predict_transport_field(self.cost, self.mu, self.nu, [.2,.8],
+                                         .5, np.inf, maxiter=1, tol=1e-12)
+        result = packet["solver"]
+        self.assertFalse(result["converged"])
+        self.assertEqual(result["status"], "MAXITER_EXHAUSTED")
+        self.assertEqual(result["iterations"], 1)
+        self.assertIsNone(packet["field"])
+        self.assertGreater(result["column_residual"], .1)
+        self.assertGreater(result["column_relative_residual"], .5)
+        self.assertEqual(result["objective_role"], "BASE_VALUE_OF_HARD_ITERATE")
+        self.assertTrue(np.isfinite(result["objective"]))
+        self.assertEqual(result["objective"], transport_objective(
+            result["coupling"], self.cost, self.mu, self.nu, .5, 0.))
+        self.assertEqual(transport_objective(
+            result["coupling"], self.cost, self.mu, self.nu, .5, np.inf), np.inf)
 
     def test_log_entropy_base_avoids_product_underflow(self):
         # mu*nu at(1,1) underflows, yet all optimal Pi entries remain normal.
```

## Scope and recovery

Entire USER_RESEARCH_PROMPT.md (160lines) and current PLAN4.53 (94lines) were reread before substantive work, with bounded follow-up after truncation. Latest STATE/D117 decisions, applicable rules, source/tests, and live Git state were reconciled. Receiving-code-review skill was applied. Current mandate SHA256 4ead2d888bbf4a3841ffa52d923fc80a74ccaf8c22d5dc940f5ca65b4e983a69; PLAN SHA256 9ff20051b00907f824c5f835ab9100f28312606526a883797f3d62cd19f3abb7.

No outer learner, reference fit, scientific generation/efficacy/report comparison, RNA, core/card edits, or Git mutation occurred. This fixes computational reporting truthfulness only; the finite estimator's usefulness remains untested. Known primary transfer status and all original scientific negatives remain unchanged.

Created UTC: 2026-10-01 03:53:29 UTC.

