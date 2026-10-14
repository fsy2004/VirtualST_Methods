# One frozen-base residual comparison and a constructive next correction

2026-10-14. PLAN 5.64. This note reads source and existing aggregate metadata only. It changes no source, checkpoint, old protocol or scientific result; no arrays, fit or download were opened. Root is implementing `residual_development.py` and owns the prospective configuration and single real invocation. The algorithm proposal in Section 4 is **subsequent construction**, not a silent change to this round.

## 1. What this round can answer

The meaningful question is whether a small residual learner improves the already fitted nonlinear image estimate, and whether full count/spatial equilibrium earns its extra computation relative to explicit and local tangent responses. The shared base is the run01 `direct_mlp` checkpoint: expected SHA-256 `894239d3f1c5a437c725d08ff7aa89c6a99d11ae29cb419a0262dfb2d4beca13`, from the original result/summary. This note has not independently rehashed or decoded that checkpoint. Root must verify its complete source/prior/scaler/gene/anchor ancestry before copying it into each family.

That base was favored after inspecting run01's development results. Reusing it on the same four evaluation groups is an **adaptive development comparison**. Persisting new fields before the new held-count intake protects this invocation's ordering; it does not make the old evaluation material untouched again.

Keep the proposed single configuration: fit A1/B1/C1/D1, evaluate E1/F1/G2/H1, fixed 128 genes/16 anchors/K8, existing alpha/prior/scaler and native unweighted score, seed 20261014, AdamW lr0.0005/wd0.001, 80 residual updates. No outcome-selected checkpoint, extra parameter grid or alpha/ridge adjustment belongs to this invocation. Freeze the entire supplied base, including Q, its adapter, beta/context terms and image network; copying values with `anchor_to_direct()` alone does not freeze parameters.

With a frozen base, `a(H)`, anchor `eta0`, and compact features `[a, section_mean(a), neighbor_mean(a)]` are identical lawful H-only inputs in all three arms. The residual drive has 200 parameters. Its same zero initialization gives all arms exactly the same starting prediction. Only parameters that participate in an arm's actual forward function should enter its trainable/optimizer count: explicit has no equilibrium edge/skew terms; the local tangent may use diagonal edge degree but does not use skew; full state uses both. Unused skew parameters cannot count as effective matched capacity. Report the small remaining parameter differences rather than asserting exact model-class equality.

The common frozen image quantities can be cached once for this finite task. Charge cache construction/reload explicitly. An old base fit cost of **6.8712213 s** remains part of the per-model learned-head cost: report `historical shared base fit + new residual fit` as well as this invocation's incremental wall time. A research invocation can share that base cost once across arms; a single-model cost should not divide it by three. The original encoder/pretraining/acquisition costs remain outside the measured timing scope.

The unchanged MLP and original training-only constant both belong in the output table. Run01's constant deviance was 0.787655, with count MSE 0.661097 and graph-difference MSE 0.480262; it beat the MLP on the two squared-error summaries. Reuse the original constant rule and fitting-only quantities, never recalibrate it from evaluation RNA. Base and constant fields can be reproduced through lawful fixed objects; save them alongside every new residual field before held-count scoring.

## 2. The three mechanisms and the actual interpretation

Write `lambda0=exp(eta0)`, `t=Q_A delta`, and

`C_i(0)=Q_A^T diag(alpha*lambda0_i,A) Q_A`.

| Family | Residual map | What a positive increment supports |
| --- | --- | --- |
| `residual_explicit` | `delta=d(H)/mu` | The shared nonlinear base benefits from a small learned image/neighbor residual. |
| `residual_tangent` | `delta_i=P_i(0)^(-1)d_i`, with `P_i=mu*I+C_i(0)+sum_j C_ij` | Local count/degree conditioning helps the same residual head at the measured cost. |
| `residual_state` | Root of `mu*delta+Q_A^T[alpha*lambda0_A*(exp(Q_A delta)-1)]+L delta+S delta-d=0` | The complete nonlinear/spatial/skew response package adds useful native-mean prediction beyond the cheaper alternatives. |

The local tangent is **not** the full-field linearization. It drops graph off-diagonal transport and skew. A state-versus-local-tangent win cannot by itself identify nonlinear count response as the cause; graph transport or skew could contribute. The exact full tangent would solve `A0 delta=d` for `A0=mu*I+C(0)+L+S`, requiring a global linear solve. Do not add that fourth real arm after viewing this round's results just to rescue an interpretation.

The primary outcome remains equally weighted source-group native Poisson deviance, with the original secondary summaries and per-group paired differences. A useful full-state result should improve on the supplied MLP and cheaper residual responses at a documented acceptable cost; an improvement over MLP alone is also available to an ordinary extra residual head. If explicit/tangent matches state more cheaply, retain the useful simpler correction. If none improves the frozen MLP, the residual repair has not earned further expansion in this setting. If all improve only a secondary metric while primary worsens, report that tradeoff under the frozen endpoint, not an overall success.

No arm has a held-out no-harm guarantee. The zero map is a representable base, not a guarantee that 80 AdamW updates find it or avoid fitting source-specific noise. Four repeatedly used evaluation groups and one seed provide a finite development result, not a fresh population or confirmation claim. A failed/nonfinite or capped arm is an unavailable result with its actual cost, not a successful baseline fallback unless such a fallback is explicitly defined as part of the estimator before execution.

## 3. Weak curvature makes the operating regime part of the result

The saved run01 diagnostic is consequential: initial anchor-curvature eigenvalues were `9.34406e-05–0.0725584` against `mu=1`; final count-moment/mu-state ratios were `0.01659–0.03209`, and nonlinear-remainder/mu-state ratios `0.003566–0.01002`. Source: `knowledge/count_development_diagnostic_20261014.md/.json`. These are previously computed aggregates, not new array analysis by this agent.

The new frozen MLP supplies different H-conditioned `lambda0`, so the old numbers do not determine the new residual operator's strength. Nor does baseline anchoring automatically strengthen it. Record its operating regime from H-only coefficients/corrections **before new truth scoring**, rather than assuming that the name of the family establishes meaningful nonlinearity.

Three compact summaries suffice for interpretation: the distribution of `trace(C_i(0))/(K*mu)`; final `max_abs(Q_A delta)`; and the nonlinear-remainder/`mu*delta` norm ratio. For zero correction define a zero/zero ratio as zero and record the zero state. The nonlinear remainder is

`N_i(delta)=Q_A^T[alpha*lambda0_i,A*(exp(Q_A delta_i)-1-Q_A delta_i)]`.

For `tau=max_g |q_g^T delta_i|`, its elementary bound is

`||N_i|| <= exp(tau)/2 * sum_g alpha_g*lambda0_ig*||q_g||*(q_g^T delta_i)^2`.

Thus a small program-log correction is second-order nonlinear even when curvature is nonzero. With the exact full tangent `delta_lin=A0^(-1)d`, the root satisfies `delta_star-delta_lin=-A0^(-1)N(delta_star)` and hence `||delta_star-delta_lin||<=||N(delta_star)||/mu`. This relation does **not** apply unchanged to the block-local tangent that omits transport/skew.

If this round again operates with tiny count curvature and remainder, near-equal arms are expected and informative: the extra equilibrium has supplied little useful increment at its natural strength. Such a result neither validates a molecular nonlinear mechanism nor refutes every stronger count-response construction. Do not increase alpha or train longer after seeing it and fold that retry into the same frozen comparison. The current honest discriminator can decide whether the inexpensive explicit/tangent route already suffices; that is a useful method-development outcome.

## 4. One concrete subsequent algorithm: a tangent-matched count-response gain

If the completed round again reveals weak nonlinear action, the constructive next model change is a **training-calibrated positive count gain with exact tangent-matched forcing**. This changes the estimator deliberately; it is not merely solver preconditioning, a new theorem, or an instruction to run another grid.

For a shared frozen nonlinear base and the same Q/alpha, calculate from fitting-role H-only base predictions

`s = patient/section-balanced mean_i trace(C_i(0))/K`.

Choose one prespecified finite rule, for example `rho=min(32,max(1,mu/s))` when `s>0`; a numerically zero `s` is an uninformative count-geometry status, not a reason to divide by zero. Freeze rho before evaluation outputs. The cap is a finite algorithm choice, not an estimated biological constant or a value chosen from held-out improvements.

Let `r_psi(H)` be the same 200-parameter residual program proposal, and define the H-only linear operator

`A_rho,0 = mu*I + rho*C(0) + L_H + S_H`.

Instead of merely amplifying the restoring moment and suppressing the residual, solve

`mu*delta + rho*Q_A^T[alpha*lambda0_A*(exp(Q_A delta)-1)] + L_H delta + S_H delta - A_rho,0*r_psi(H) = 0`.

Computing `A_rho,0*r` is one local-curvature/graph/skew product, not an inverse. The existing frozen `drive_transform` must be replaced by this declared operator rule, not silently stacked on top. At zero residual proposal, the Jacobian with respect to delta equals `A_rho,0`; the forcing derivative with respect to r is the same operator. Consequently

`partial_delta/partial_r at r=0 = I`

for the full graph, not just the zero-edge case. An explicit comparator `delta=r` has the same local learning gain. Increasing rho then changes finite-amplitude nonlinear response instead of automatically reducing all first-order residuals toward the good base. This addresses the main confound in simply multiplying alpha after a weak-curvature result: stronger shrinkage alone could otherwise look like useful molecular geometry.

The count term remains monotone for rho>0, so the same positive-mu root and transpose-adjoint construction applies; actual curvature/preconditioning must include rho. The native output and proper mean score are unchanged. Graph/skew enter both the tangent-matched forcing and residual equation, so their first-order effects cancel around the base; spatial influence remains in the finite-amplitude correction. That is an intentional mechanism change, not equivalence to ordinary graph smoothing. It can fail or over-regularize and has no accuracy guarantee.

This is a concrete next parameterization to prototype **after** the current frozen comparison, if its result warrants another method change. It adds no new measurement, reference, molecular label or learned scalar search. A single rho rule and matched direct proposal would make the next mechanism test less nearly an identity comparison while preserving a strong image baseline and fair initial gradients.

## Scope and evidence boundary

This round implements the original three frozen-base residual families and one prospective finite comparison. It may log the H-only operating-regime summaries without changing the score or selecting a model. Section 4 is an equation-level subsequent repair, not part of the currently proposed alpha/prior contract and not yet implemented or evaluated by this agent. Root owns the exact freeze and actual execution receipt. The only file written here is this note; old negative evidence remains unchanged.
