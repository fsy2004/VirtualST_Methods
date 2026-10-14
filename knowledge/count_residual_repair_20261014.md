# Repair after the first fixed count-development result

2026-10-14. Decision object: the next implementable model repair, not another real run. This source/math-only note uses run01 aggregate metadata and current source. It does not load fitted arrays, inspect per-node truth, run a fit, download a source or authorize a second numerical development invocation. New primary queries: **0/3**. Root owns the prototype, constructed checks and subsequent scientific/resource decisions.

Version boundary: **0.4 has the actual negative run01 result; 0.5 is an unfitted repaired prototype.** Root preserved the executed 0.4 source at `archive/20261014_count_development_v04/model.py`, then implemented `family='residual_state'` and `anchor_to_direct()` in the live module. Selected new source/tests were read after that message. Root reports three constructed tests passing in 1.958 s: exact nonconstant-base preservation; zero-correction base-gradient preservation with a trainable residual head; and nonzero residual-drive finite differences/shared queries. This is computational evidence for those identities, not a second real fit or a repaired scientific advantage.

## 1. What the completed result actually changes

The fixed run finished in 104.9137 s. Its equally weighted development-source means were:

| Arm | Native Poisson deviance, primary | Count MSE | Native-graph difference MSE | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| Direct affine | 0.839535 | 1.270052 | 0.682388 | 10.449 |
| Direct MLP | **0.737185** | 0.907218 | 0.530154 | **6.871** |
| Untied monotone | 0.840941 | 1.273267 | 0.669354 | 27.186 |
| Tied count state | 0.840179 | 1.269699 | 0.669274 | 32.273 |
| Training constant | 0.787655 | **0.661097** | **0.480262** | no learned-arm fit |

Source: `work/count_development_20261014/run01/result.json`, SHA-256 `41d834d4ba0442f2d029c736f2a1054c458844e52bbe8de3cc8b200158eefb2f`. All four learned arms used the frozen 80-update schedule and approximately 25.8k parameters. Exact roles/panel/prior/optimizer/resource contract is `protocols/COUNT_DEVELOPMENT_20261014_v001.md`.

There is no positive tied increment here. It costs about 4.7 times the MLP's fitting time and has substantially worse primary deviance. The constant also beats the MLP on the two secondary metrics; the MLP is the stronger **primary-endpoint** image baseline, not a winner on every outcome. These are adaptive development-source summaries, not population inference.

The useful repair target is the treatment of image response. The implicit arms receive a compact affine image drive; the successful primary comparator learns a nonlinear image map. The result motivates retaining that nonlinear map and making the operator learn a smaller correction. It does not establish that affine forcing is the only cause, that longer optimization would rescue the old model, or that count geometry is already useful. Do not expand cohorts, retune run01 or overwrite this adverse comparison.

## 2. Choose an anchored correction around the nonlinear image base

Let the lawful image-only features/context be `H`. Define a base program prediction `a_phi(H)=f_MLP(H)` and

`eta0_ig(H) = beta_ig(H) + q_g^T a_i(H)`,

`lambda0_ig(H) = exp(eta0_ig(H))`.

Preserve run01's declared native target, fixed panel, canonical anchors, training-only prior, fixed alpha and exposure=1. No query RNA or its library total enters this base or the correction. Let the residual program field `delta` solve

`F_H(delta) = mu*delta + Q_A^T[alpha*(exp(eta0_A+Q_A*delta)-exp(eta0_A))] + L_H*delta + S_H*delta - d_psi(H) = 0`.

The final output is

`eta_ig = eta0_ig + q_g^T delta_i`,  `lambda_ig=exp(eta_ig)`.

**This is the selected repair and root has now prototyped it.** In the existing centered count kernel, pass `eta0_A` as its anchor offset and solve for `delta`. The old `beta_A` alone is the wrong offset for this repaired model. After the solve, decode the **sum** of base and residual state. Apply spatial/skew operators to `delta`, not to the base `a`: otherwise a zero residual drive would still smooth or rotate the useful base.

The same observed native mean score trains the output. This adds no teacher coordinate, target normalization, new reference or transformed-expression loss. The low-dimensional log readout remains a modeling restriction; a residual interpretation does not turn it into a causal molecular state.

For fixed H, all coefficient functions and `eta0` are fixed with respect to the solved `delta`. Its potential at zero skew is

`Psi(delta) = mu*||delta||^2/2 + sum_{i,g in A} alpha_g*lambda0_ig*(exp(q_g^T delta_i)-1-q_g^T delta_i) + delta^T L_H delta/2`.

Thus its Hessian is at least `mu*I` and the skew extension retains the existing strong-monotonicity argument. Zero drive gives the unique root `delta=0`, reproducing the supplied nonlinear base exactly. This is a standard consequence of the existing centered construction, not a new theorem.

## 3. Keep the residual drive genuinely small

Use base latent image features rather than adding another `3*768 -> K` image projection:

`phi_i(H) = concat(a_i, mean_section(a), neighbor_mean(a)_i)`,

`d_psi(H)_i = W_res*phi_i + b_res`.

The graph and its means are H-only. With `K=8`, this affine residual drive has `8*(3*8)+8 = 200` parameters. It can learn a count-conditioned response to the nonlinear base and spatially neighboring base programs. A large second head would obscure the intended correction and materially increase capacity. The prototype composes this head with the existing frozen training-prior `drive_transform`; that fixed transform is included in the definition of `d_psi` here and adds no learned parameters.

Initialize `W_res=0` and `b_res=0`. This is a **zero map**, not merely a zero output for one image. It gives a nonzero training gradient for the residual head when the base has residual count error, while preventing an initial correction to the base. Do not simultaneously zero a multiplicative gate and the head it gates: that double-zero parameterization can kill both first derivatives. A second gate is unnecessary for this prototype.

The existing H-only nonnegative conductance and skew parameterizations can be reused. Their parameter gradients through the residual vanish at `delta=0` and become active after the drive learns a nonzero correction. That is a normal consequence of preserving the base, not a reason to inject arbitrary initial residual noise.

## 4. Exact gradients and what base preservation means

At the solved residual,

`J = mu*I + Q_A^T diag(alpha*lambda_A) Q_A + L_H + S_H`.

For the native mean loss, solve `J^T v = partial_delta L`, then use the existing implicit VJP. Both `exp(eta0_A+Q_A*delta)` and `exp(eta0_A)` remain differentiable. For an anchor base-log-mean perturbation,

`partial_eta0_g F = alpha_g*q_g*(lambda_g-lambda0_g)`.

This derivative is zero at `delta=0`. With a zero-map residual drive, its derivative through the base features is also zero. Therefore, at initialization, the gradient into base parameters equals the ordinary nonlinear-base gradient: the implicit branch initially neither changes the prediction nor attenuates that base gradient. Merely observing `d(H)=0` at one input is insufficient for the gradient statement if the head's Jacobian with respect to its base features is nonzero.

For a loading perturbation `dq_g`, with `eta0` held independent for this partial derivative, the residual contribution is

`alpha_g * { dq_g*(lambda_g-lambda0_g) + q_g*lambda_g*(delta_i^T dq_g) }`.

If `eta0=beta+Q*a` shares Q with the residual decoder, the additional dependency of `eta0` on Q must also backpropagate. The existing source-only formula with beta in place of eta0 cannot be copied without that extra chain. A frozen-base stage makes this dependency constant, but a joint stage must differentiate it.

Do not return an ordinary detached zero tensor when the initialized drive is zero. Forward inference may terminate at the exact root immediately, but backward still needs `J^T v = partial_delta L` to teach the initially zero residual head. Zero correction does not make training's adjoint free. The existing custom implicit operator can preserve the correct derivative at this root.

This repair guarantees a representable base and exact initialization preservation. It gives **no held-out no-harm guarantee**. Finite AdamW steps may learn a harmful correction; graph regularization may erase real boundaries; training residuals may encode noise or source differences. Even empirical training loss need not decrease monotonically under the finite optimizer. Do not describe access to a zero-correction model as guaranteed generalization improvement.

## 5. What the simpler repairs and controls tell us

| Construction | What it changes | What a comparison would isolate |
| --- | --- | --- |
| Nonlinear forcing in the old root | Replace the affine drive by an MLP while retaining the old base offset beta | Tests whether the weak H-to-drive map accounts for the result; the entire signal still passes through the root and does not automatically preserve a supplied MLP prediction. |
| **Anchored nonlinear-base residual** | Preserve eta0 and solve only the correction delta | Recommended next prototype; preserves the strong image route while testing useful count-conditioned/spatial correction. |
| Explicit residual | `delta_exp=d_psi(H)/mu`, same base/head/decoder | Tests whether the additional small residual head itself explains a benefit. No equilibrium solve. |
| One local Fisher tangent step | `delta_tan,i=P_i(0)^(-1)d_i`, same base/head | Tests whether local count-conditioned scaling is enough without nonlinear root iteration. Small K-by-K Cholesky solves are still computation and must be counted. |

For the local tangent, use the existing SPD block

`P_i(0)=mu*I + Q_A^T diag(alpha*lambda0_i,A) Q_A + sum_j C_ij`.

It omits off-diagonal graph transport and skew; it is not the exact full-field tangent. The exact tangent would solve `(mu*I+C_H(0)+L_H+S_H)*delta=d`, still requiring a global linear solve. These distinctions should be named accurately. If the cheap explicit or one-block response matches the anchored nonlinear root, the more expensive solve has not earned its role.

The anchored model also has a useful exact relation to the old one. Write the old centered operator as `G_beta(z)=mu*z+Q_A^T[alpha*(exp(beta_A+Q_A*z)-exp(beta_A))]+L_H*z+S_H*z`. With `z=a+delta`, the repaired equation is exactly

`G_beta(z) - {G_beta(a)+d_psi(H)} = 0`.

Thus anchoring supplies a structured H-only forcing `G_beta(a)+d_psi(H)` and a numerically small residual coordinate. It is an intentional parameterization/learning repair within a known operator route. General function-family equivalence under unrestricted forcing does not remove its potential finite-data/optimization usefulness; it also does not establish such usefulness.

## 6. Capacity, training opportunity and current stopping point

For a future scientific discriminator, the cleanest first correction experiment supplies an identical **frozen** nonlinear base, including its scaler, Q, intercept/context map and fitting ancestry, to explicit, tangent and implicit residual arms. Only their same 200-parameter drive and explicitly reported graph/skew terms learn. Keep the current native score/endpoint, panel/prior/anchors and source roles unless a new prospective contract records a reason to change them. A shared base can be trained once on fitting roles; include that cost in total and distinguish it from residual-stage cost.

Reusing the run01 MLP checkpoint would be adaptive development: its arm was favored after observed development results. Such reuse is permissible for constructing a repair but creates no untouched evaluation. Comparing a base after 80 updates to a repaired model after base80+residual80 without matched explicit/tangent residual opportunities would confound the benefit with extra training. A jointly trained version is also legitimate, but then identical base initialization, updates and capacity must be matched and exact preservation refers only to the zero-correction configuration, not to a permanently fixed checkpoint. Do not mix those two training contracts.

Parameter equality alone does not match computation. Count nonlinear-base forward work, residual-head work, curvature/preconditioner assembly, forward/adjoint matvecs, prediction and actual wall time. A useful repair may improve accuracy at a documented extra cost, or retain accuracy at lower total cost; neither outcome is present yet. The old timing remains evidence against the old construction.

**This slice ends at the 0.5 source prototype and its three completed constructed checks.** The actual tests in `tests/test_virtualst_residual.py` cover exact zero-drive preservation of a nonconstant base, the zero-correction base-gradient path/nonzero residual learning gradient, and a nonzero residual-bias finite difference plus shared gene queries. Explicit/tangent controls remain mathematical comparators in this note; they have not been implemented or measured here. The negative result belongs to 0.4. No second real run, extended schedule, endpoint change, tuning grid or new cohort is requested here.

## Evidence and source depth

- Run01 aggregate JSON and frozen protocol above are actual computational evidence. This note read only their metadata/aggregates, not prediction arrays or fitted checkpoints.
- Current `src/virtualst/model.py` and `solver.py`: selected image terms, count prior, direct/MLP/implicit families and centered-kernel/autograd contracts. The 0.5 `residual_state` extension uses the full base offset and compact latent residual drive; `anchor_to_direct()` copies the compatible nonlinear base and resets the residual map. `tests/test_virtualst_residual.py` was read, not rerun by this agent. Root's reported 1.958 s test result is distinct from the inspected source assertions.
- `knowledge/count_solver_construction_20261014.md` and `count_development_design_20261014.md`: prior centering, fixed alpha, gradient identities and conditioning choices. Preserve their distinction between algorithm proposals and measured efficacy.
- Bai et al., [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377), cached `work/skill_model_reset_20261014/research/deq_v1.txt`, selected Section 3.1.3/Eq.11 re-read: an adjoint linear solve provides implicit gradients without a dense Jacobian. This is established ancestry, not support for a VirtualST accuracy claim or a new no-harm theorem.

New mathematical statements here are elementary deductions and a proposed task-specific repair. No new theorem, complete-paper read, independent reproduction or scientific improvement is claimed.
