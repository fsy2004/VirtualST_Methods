# Query-risk affine rho guard repair v002

**AUTHOR_REPAIR1_OF2_FROZEN_FOR_INDEPENDENT_REVIEW**, 2026-10-01 / D127. Root's directive SHA `b9bdac4c780c6d3377e8ce0f2f9668686e2817a7ebc42473ab2524fab0dfc2eb` releases this guard only. Requested/inherited setting remains gpt-6.1-sol / ultra; separate runtime identity is unavailable.

The initial source computed rho=alpha*trace/76 but did not explicitly reject nonpositive/nonfinite rho when trace>0. Positive subnormal trace can underflow to rho=0. No occurrence on actual data is asserted. Three added source lines reject that state with AFFINE_RHO_FAILED before Cholesky, preserving failed-call diagnostics and counters. The objective, all six arms/options, sigma, free intercept, exact-zero-trace mean state, solver, residual threshold, field clipping, role/support/operator rules and normal accepted-path coefficients are unchanged.

```diff
@@ -276,6 +276,9 @@
                 rhs += component_weight*stats["centered_rhs"]
                 constant += component_weight*stats["centered_constant"]
         model.rho = float(alpha*prep.trace/DIMENSION)
+        if prep.trace > 0. and (not np.isfinite(model.rho) or model.rho <= 0.):
+            raise NumericalFailure("AFFINE_RHO_FAILED", {"feature_trace": prep.trace,
+                                                        "rho": model.rho, "alpha": alpha})
         normal = gram+model.rho*np.eye(DIMENSION)
         if prep.trace == 0.:
             coefficient = np.zeros(DIMENSION)
```

The separate --guard-repair test entry ran once: **2 checks PASS in0.002s**, exit0, process wall2.2234979s. Fully constructed cached sufficient statistics test (1) positive trace=nextafter(0,1), rho=0, rejected with no Cholesky/linear solve and one failed-fit charge; (2) ordinary trace76/nativeGramI, rho.01, accepted theta=rhs/1.01 and intercept.3 with the original residual check and one true Cholesky solve. No independent second fit or solver was used to obtain the analytic reference.

Exactly2 new fit callbacks,1 accepted numeric solve and1 failed guard callback;0 predictions,0 PCA/image/reference work,0 resource fixture,0 real arrays. Author initial32 + repair2 = **34/40**;6 remain. The old12-check/32-callback suite was not rerun. This batch uses shared computational repair **1/2**; root owns aggregate root/reviewer costs and the parallel runner/counter changes. Guard-only verification is not efficacy or complete independent source acceptance.

Root archived all7 initial files under archive/20261001_method_reconstruction/D127_before_computational_guard_repair1. All7 archive locks were rehashed against the directive. Initial implementation MD/JSON remain byte-frozen at `2f7b0730d39da4d3653f80c87300489465ff5a2d54c78148bd894340b941ba19` / `1c89a654b19b54e6366e2ef506dee682de7d43cd83bd256b098034ba44fcd454`; initial source/test hashes remain available in that archive. Whole mandate/current PLAN4.63 were reread separately; live state/directive/source segment/Git were reconciled read-only.

Final source SHA `9452f3c774e7b1bceda0c802ab31258a525ce2eb10ae42def5dca0a1d9fe5320`; final test SHA `a429918c0dcc119bff706eb1a457ab061b7e3874be1dabcb9bcbf966b4db93bb`. JSON binds the exact release/directive, all archive pins, full source/test diffs and callback history. Author touched only the two authorized current files and this new pair. Author writes stop at freeze; independent review, root's one resource fixture/final caps and later prospective card remain conditional. No old BND budget, scientific outcome or confirmation status changes.
