# Source-only native-score residual subspace construction

2026-10-14, after residual0.6run01 completed74.205s, all3fixed80-update arms and20fields, no failed arm. Best local tangent primary0.734314 versus base0.737185, with both squared-error summaries worse; implicit0.734671 gives no unique increment at higher cost. Preserve the complete comparison. No expanded benchmark, changed alpha, extra seed or second real invocation in this slice.

The next construction changes the residual coordinates. For fixed lawful image features phi(H), frozen nonlinear offset eta0(H), native fitting counts Y and mask m, minimize a finite low-rank quadratic native-score surrogate:

`J(U,V)=sum_i,g w_ig*m_ig*[0.5*exp(eta0_ig)*(phi_i^T U v_g)^2-(Y_ig-exp(eta0_ig))*phi_i^T U v_g]+ridge*(||U||_F^2+||V||_F^2)/2`.

Use equal fitting-source weight, equal sections within source, normalized observed-cell weight within section. Stored zeros remain observed; unavailable NaNs are masked. Both nonzero initial V and exact-zero U are declared; first update U then per-gene V, with a fixed number of ridge solves. Preaccumulate per-gene P-by-P curvature and P-vector score statistics, then use column-major Kronecker normals for U; do not build an N*G*PK*PK tensor or divide the score by tiny means. Return fitted factors, exact fitting ancestry/base identity/gene order/objective history. Positive finite ridge makes each conditional normal solve unique; it does not make joint low-rank optimization globally convex.

Only a reusable numerical component plus <=120CPU-second/1GiB constructed math/mask/weight/ancestry checks. No real project matrices, new model fit, source acquisition, server or installer is authorized by this post-result scope. No Fisher whitening, curvature-gain menu, new endpoint or automatic real runner in the component. Existing0.6source is left unchanged. The0.7component is not yet a complete trained estimator.

Its future decoder must be `eta=eta0+phi^T U V_res^T`, or an explicitly separate residual state readout. Keep the original base loading Q_base/MLP/scaler/intercepts intact. Replacing the base's shared descriptors by V_res generally changes eta0 and violates exact base preservation. Initial V is a fitting-only prior/initialization, not target RNA at deployment. A new prospective integration must define phi, rank, ridge, finite steps, direct native-loss refinement/damping and persistence before another real comparison. Feature-complement and tangent-matched-gain proposals remain separate alternatives; do not silently combine them in the completed comparison.

Established Newton boosting/Poisson reduced-rank/Bregman ancestry and selected reading depth are in knowledge/residual_theory_transfer_20261014.md. This is a substantive candidate improvement within an existing route; no new theorem, useful scientific gain or complete-literature coverage is claimed.
