# Native-count residual learning: theory transfer

2026-10-14. Method-construction proposal for the planned revision0.6 frozen-base comparison; no array reading, fitting or implementation in this slice. Three primary lineages were selectively read using three search expressions (limit4). Reading/version/access details are in [sources.jsonl](../literature/residual_transfer_20261014/sources.jsonl). Existing0.4 negative results and the unfitted0.5 construction keep their meanings.

## Recommended change

**Learn a low-rank subspace of image-predictable native-count residuals in the base prediction's curvature metric, then compare explicit, local-linear and nonlinear count responses using that shared subspace.** This changes what the residual coordinates learn. Increasing the old potential's scalar strength alone would leave its RNA-variance-oriented coordinates and arbitrary absolute ridge scale in place.

The saved-only diagnostic already reports initial count curvature below0.073 against mu1, tied/direct field differences only1.8–2.4%, and weak final count correction. These motivate a hypothesis, not a causal diagnosis: a residual subspace selected from log-count variance plus an absolute Fisher ridge may allocate little effective strength to correctable errors of a useful image model. The frozen nonlinear image base should remain the common reference.

Three useful established foundations are sufficient here:

- [Sigrist, arXiv1808.03064v7](https://arxiv.org/pdf/1808.03064v7), Sections2.1.2/2.2/2.3: functional Newton updates fit Hessian-weighted pseudo-responses. The Poisson insurance example does not show universal Newton superiority. Transfer the update construction, not an efficacy guarantee.
- [Raskutti and Mukherjee, author PDF arXiv1310.7780v1](https://pages.cs.wisc.edu/~raskutti/publication/MirrorDescent.pdf), Sections2–3.1: Bregman/mirror and dual natural-gradient geometry. Its equivalence has specified coordinates and assumptions; it does not identify every finite Fisher step with an implicit residual root.
- [Fitzgerald, Jones and Engelhardt, PRRR, 2022](https://link.springer.com/article/10.1186/s12859-022-05054-6), Methods Eq6–9 and estimation: log-link low-rank count regression is an established strong reference. Its nonnegative branch uses observed transcript totals; that input is unavailable for H&E-only deployment.

The equations below are project derivations/proposals. The sampled literature is not a novelty-exhaustion claim.

## 1. Make the residual target native and task aligned

Freeze a nonlinear image predictor eta0(H), with mu0=exp(eta0). Let phi_i(H) contain its image code and the same image-only section/neighborhood context for every arm. Let m_ig indicate available training supervision and w_i balance fitting source patients. No target-patient RNA supplies phi, mu0, graph or normalization.

For a log-mean correction t_ig,

    loss_i,g(t) = mu0_i,g * exp(t_i,g) - Y_i,g * (eta0_i,g + t_i,g)
    loss'(0) = mu0_i,g - Y_i,g
    loss''(0) = mu0_i,g.

Thus the observed integer count, including zero, determines the fitting score s=Y-mu0. The positive working curvature is mu0. These derivatives are valid for the chosen mean score even when actual count variance differs from mu0; do not inherit Fisher-efficiency or exact Poisson-law claims.

Use t_ig=phi_i^T U v_g, where U is P-by-K and V is G-by-K. Fit one damped reduced-rank Newton surrogate:

    J(U,V) =
      sum_i,g w_i m_i,g [
        0.5 * mu0_i,g * (phi_i^T U v_g)^2
        - (Y_i,g-mu0_i,g) * phi_i^T U v_g
      ]
      + lambda/2 * (||U||_F^2 + ||V||_F^2).

This is the native-score version of weighted reduced-rank regression about a frozen offset, closely related to Newton boosting and offset PRRR. It selects variation explainable by H and useful for count loss, rather than all high-variance RNA directions. That useful increment remains a hypothesis.

Do not explicitly construct (Y-mu0)/mu0 for tiny mu0. Solve its equivalent normal equations. With V fixed and z_ig=v_g tensor phi_i,

    [sum_i,g w_i m_i,g mu0_i,g z_ig z_ig^T + lambda I] vec(U)
       = sum_i,g w_i m_i,g (Y_i,g-mu0_i,g) z_ig.

With U fixed and a_i=U^T phi_i, independently for each gene,

    [sum_i w_i m_i,g mu0_i,g a_i a_i^T + lambda I] v_g
       = sum_i w_i m_i,g (Y_i,g-mu0_i,g) a_i.

A finite predeclared number of alternating ridge solves gives an implementable first estimator. Update U first, then V. Initialize V with a nonzero common prior and U=0: base predictions are preserved while U has a count-score learning signal. Initializing both factors at zero would stall this bilinear learner. Missing supervision has zero weight; stored zero counts remain active. There is no library-total offset or positive-expression filtering.

For P=24 and K=8, the first normal system is192-by192 and each gene system is8-by8. These are proposed dimensions, not measured runtime. Use matrix-free accumulation or chunking if a future panel grows. This needs existing paired public H&E/counts only.

Because the surrogate is local, use its fitted directions as a common residual prior or initialization, then optimize the actual native-count score. A fixed shrinkage factor or a fitting-only native-loss line search can damp large corrections. No held-out outcome chooses that step. Same-data base/residual fitting is ordinary staged empirical fitting; it does not give an out-of-source residual guarantee. Source cross-fitting is an optional later algorithm change with extra base-fit cost, not a requirement added to the current0.6 slice.

## 2. Give the correction a meaningful scale

With a common fitted raw loading V, define a fitting-source-average curvature using the frozen image base:

    Cbar = sum_i w_i V^T diag(pi_g * mu0_i,g) V,
    scale = trace(Cbar)/K,
    Q = V * (Cbar + epsilon * scale * I)^(-1/2).

pi is a fixed canonical gene weighting shared by every response arm; uniform weighting aligns most directly with the unweighted native mean score. If retaining inverse-abundance anchors, explicitly retain their different working geometry. For a new full-panel version use all canonical genes, or the same fixed anchor approximation for all arms, without selecting anchors from evaluation counts.

A dimensionless relative ridge addresses the old absolute0.1 ridge dominating a small Cbar. The transformed eigenvalues are c_k/(c_k+epsilon*scale), so active directions can have material curvature while weak directions stay damped. Handle zero/near-zero scale explicitly; do not normalize pure noise into a strong direction. epsilon and any scale floor require a prospective choice, not selection from the consumed result.

This is a proposed regularization change, not merely a faster numerical preconditioner: rescaling Q while holding the state penalty fixed changes the residual geometry. Sharing Q, its fitting procedure and cost across the controls makes that change reviewable.

## 3. Explicit, Fisher and implicit responses are a useful mechanistic ladder

For frozen eta0(H), fixed Q and image-only drive d_theta(H), define

    Psi_H(delta) =
       sum_i,g pi_g mu0_i,g [exp(q_g^T delta_i)-1-q_g^T delta_i],
    M_H = tau I + L_H, tau>0,
    C0_i = Q^T diag(pi_g mu0_i,g) Q.

Psi is the log-partition Bregman divergence from eta0+Qdelta relative to eta0. In count-distribution notation it equals the sum of KL(Poisson(mu0) || Poisson(mu0*exp(Qdelta))) with the displayed weights. This identity describes the working potential; it does not establish a true Poisson sampling law.

The implicit response for zero skew is

    delta_imp = argmin_delta [
       Psi_H(delta) + 0.5 delta^T M_H delta - d_theta(H)^T delta
    ],

or M_H delta + Q^T[pi*mu0*expm1(Qdelta)] = d_theta(H). It is a known Bregman/proximal response construction with a task-specific image force. Adding a skew term preserves the operator formulation but removes this scalar minimization interpretation.

Its full first-order response at delta=0 is

    delta_full_linear = (M_H + blockdiag(C0_i))^(-1) d_theta(H).

A local block response P_i^(-1)d_i, with P_i=tau I+C0_i+local graph diagonal, is a **local approximation**, not the full tangent when graph off-diagonals/skew remain. The explicit response d/tau removes both molecular and transport response. Keep the three planned0.6 arms, but name what each removes accurately.

For fair comparison freeze the same nonlinear base/scaler/decoder, residual inputs, Q, anchors, initialization, loss, patient weights and fitting opportunity. A common raw drive makes first-order geometry an intended algorithm difference. If claiming specifically a higher-order count benefit, tangent-match the force or use the full linear response when needed; do not silently compare differently scaled steps. A full linear solve is an optional attribution tool, not a new mandatory experiment gate.

The final decoder remains exp(eta0+Qdelta). Nothing at deployment sees Y, observed library totals, RNA QC or outcome-dependent support. Base-only is a necessary reference because residual learning can worsen prediction.

## 4. Immediate implementation frontier and strong comparison

The useful next module after the current0.6 response controls is **one fitting-only count-score low-rank prior builder**, replacing the log-count SVD prior with the quadratic objective above. Serialize its fitting groups, base identity, masks, relative-ridge scale, factor initialization and finite solve budget. Share the resulting frozen Q across all residual response arms and charge its fitting cost to the common pipeline. Keep raw rows/zeros and the current assay/support contract.

The strongest cheap comparator is the same frozen eta0 plus a directly optimized low-rank log-mean correction fitted through native count loss (offset PRRR / Newton residual learner). If it wins, improving that established route is a valid methods direction. An implicit response must earn its extra computation through useful accuracy, transfer or data efficiency, not through the geometry's name.

First ask whether task-aligned residual coordinates and curvature scale yield a useful correction under a small fixed budget; then ask whether the nonlinear response improves on explicit/local-linear responses. These are separable modifications and should not be credited jointly after a single favorable number. No new scientific run, efficacy claim, theorem claim, large acquisition or baseline replacement is authorized by this reading note.
