# Review of the fixed 0.6 residual comparison

2026-10-14. **The completed comparison supports no unique useful increment from the current implicit response. Do not expand its benchmark; construct the native-score residual builder next.** This judgment uses aggregate JSON, the frozen protocol/config and current runner source. No real NPZ, per-node truth, checkpoint array, new fit, experiment, download or test was opened/executed by this reviewer. Only this report was written. The proposed 0.7 builder remains a separate source-only component.

## What actually completed

`work/residual_development_20261014/run01/result.json` reports COMPLETE, all three arms at 80 updates, no unavailable arm, elapsed 74.205176 seconds, sampled peak RSS 628420608 bytes and 20112548 output bytes before the final record. These are below the frozen cooperative invocation caps. `prediction_barrier.json` records all 20 fields persisted with `held_truth_opened=false`; the result subsequently records evaluation intake. No retry or extended schedule is represented in this receipt.

| Arm | Mean native deviance, primary | Count MSE | Graph difference MSE | Residual fit seconds | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0.737185 | 0.907218 | 0.530154 | none this run | 0 |
| Explicit residual | 0.734449 | 0.951012 | 0.535429 | 11.063 | 200 |
| Local Fisher tangent | 0.734314 | 0.946632 | 0.534900 | 10.000 | 201 |
| Implicit residual | 0.734671 | 0.953649 | 0.535401 | 25.843 | 265 |
| Fitting constant | 0.787655 | 0.661097 | 0.480262 | none this run | 0 |

All three corrections modestly improve the unchanged primary aggregate over the base, while all three worsen its aggregate squared-error secondary scores. The implicit response is worse than both cheaper responses on the primary aggregate and worse than the local tangent in three of four evaluation groups. Each correction worsens E1's primary deviance and improves F1/G2/H1; the aggregate gain does not imply uniform source improvement. The constant still has the best squared-error aggregates; this does not change the declared primary endpoint.

The implicit fit takes 25.843 seconds versus 11.063/10.000 for explicit/tangent. Adding the recorded historical common-base fit gives 32.715/17.934/16.871 seconds, respectively. These are head-fit accounting figures, excluding encoder extraction/pretraining/acquisition; the historical base timing is from another sequential invocation. Prediction/export times are 0.970/0.742/0.811 seconds for implicit/explicit/tangent. Report this measured setting without treating one run as a universal speed benchmark.

## Freeze, capacity and fairness checks

The protocol/config keep the same adaptive source roles, 128 genes, 16 anchors, K=8, native masks/zeros, fitting prior, alpha, mu, shared drive transform and unweighted source-balanced native mean score. Three residual heads start from a zero map on the same 3K image-base features. The only trainable components are the compact head and the edge/skew parameters actually used by its response. The counts 200/201/265 disclose the extra implicit skew parameterization, including its redundancy; exact capacity identity is not claimed.

The runner verifies pinned source/config/base identities, calls `configure_residual_training()`, restricts the optimizer to the returned trainable scope, and checks every common base tensor/buffer after fitting and after no-pickle reload. All three completed arm records have `base_unchanged=true`. `base_intake.json` records maximum absolute disagreement with the old saved base fields as exactly zero for E1/F1/G2/H1. This is source-enforced and recorded consistency; the underlying arrays were not independently decoded here.

All available residual/base/constant fields cross the persisted-field barrier before `_counts` opens current evaluation truth. Global budget failures are rethrown rather than becoming ordinary unavailable arms. The full-grid native graph and fixed observed pair masks are reused. These controls make the finite same-base response comparison interpretable. They do not make the already consumed four development sources independent confirmation, remove adaptive base selection, or compare every possible implicit learning procedure.

## Interpretation and the next construction

The image/model-only diagnostics show an active but weakly nonlinear count response in this specific parameterization. For the implicit arm, mean anchor-curvature trace per coordinate relative to mu spans about 0.0093-0.0197 across the four fields; maximum anchor log correction is at most 0.160813; nonlinear-remainder norm divided by mu-correction norm is about 0.00043-0.00055. Mean-field changes from the base are nonzero. These support investigating response coordinates/scale; they do not prove that weak curvature caused the outcome or that nonlinear count response is universally useless. State-versus-local-tangent also changes off-node transport/skew, not just the nonlinear term.

The proposed next move addresses a real estimator component: log-count variance directions need not span image-predictable errors of the frozen base. Learning residual directions through the native score and its base curvature is therefore a concrete task-aligned repair. This is a justified construction hypothesis after the adverse comparison, not evidence that the new builder works. Keep the existing endpoint and result; no threshold, new control arm, outcome-guided scale or benchmark expansion is requested here.

**Integration boundary:** the learned residual directions must remain distinct from the frozen base readout. Preserve eta0=beta+Q_base*a and use eta=eta0+Phi*U*V_res^T (or eta0+Q_res*delta). Directly replacing the current shared base Q would change eta0 and invalidate base preservation. A general newly learned subspace has no guaranteed invertible coordinate transform that preserves the old base. The 0.7 source-only builder can be completed without modifying the existing fitted predictor or running it again.

## Native-score normal equations and the actual vec convention

For fixed base mu0=exp(eta0), observed mask m and fixed source/case normalization weights w, put W_ig=w_i*m_ig, s_ig=Y_ig-mu0_ig and t_ig=phi_i^T U v_g. The frozen-base Newton surrogate is

`J = sum_ig W_ig*[0.5*mu0_ig*t_ig^2 - s_ig*t_ig] + lambda/2*(||U||F^2+||V||F^2)`.

The builder's declared **column-major** vec(U) convention is correct with z_ig=v_g tensor phi_i. Define A_g=sum_i W_ig*mu0_ig*phi_i*phi_i^T and b_g=sum_i W_ig*s_ig*phi_i. Then

`[sum_g kron(v_g*v_g^T,A_g) + lambda*I] vec_col(U) = vec_col(sum_g b_g*v_g^T)`.

For U of shape P-by-K, a Torch flat solution is reconstructed as `solution.reshape(K,P).T`; ordinary `U.reshape(-1)` instead has row-major order and would require phi tensor v and the permuted Kronecker system. There is no mathematical error in either convention when design, Hessian, RHS and reshape agree. Root reports that the new component declares column-major order and includes an independent dense-design check; this review did not run it.

With a_i=U^T phi_i fixed, each gene satisfies

`[sum_i W_ig*mu0_ig*a_i*a_i^T+lambda*I] v_g = sum_i W_ig*s_ig*a_i`.

These equations avoid dividing by tiny mu0. Positive ridge makes each conditional normal system SPD, not the bilinear joint problem globally convex. Update U first from U=0 and a nonzero V prior; double-zero initialization would stall. Record the exact weight normalization because a global change rescales ridge relative to the score. The surrogate is local: alternating exact block solves need not improve the actual exponential count score or held-out risk. Any subsequent factor normalization/whitening must distinguish preservation of the fitted product from a deliberate change of residual geometry. No 0.7 integration, efficacy or additional real fit is established by these equations.

## Reviewed evidence identities

| Text/aggregate file | SHA-256 |
|---|---|
| `work/residual_development_20261014/run01/result.json` | `a5e8d241f4444569db2c2e15d3b053aad2d8b47dd943280086922b09aaeedff4` |
| `experiments/RESIDUAL_DEVELOPMENT_20261014/config_v001.json` | `ecccd8fc3441e01d7c0168fcd0f2604da9437b8711453d923a253633c3877154` |
| `protocols/RESIDUAL_DEVELOPMENT_20261014_v001.md` | frozen config pin `1748ed60db5ceb12aeabbd65738015f63e0a97a2c1b4cae812b78040982c484b` |
| `src/virtualst/residual_development.py` | `62a64c765044c026f633ecb2cc17d3375984bf2a0c016c12013d8a3954181da9` |

The current runner matches its executed source pin. The 0.6 model source is frozen by the config at `fec046c8ac952c9e241920e8fe0623b696269c8722369954beac4b78272edaba`. Subsequent 0.7 files are outside that executed model identity.

## Final 0.7 component static check

Read the completed `score_residual_prior.py` and its five test methods without running tests or opening arrays. **No substantive repair remains in the inspected component.** Its U update uses `kron(outer(v_g,v_g),A_g)` and `outer(v_g,b_g).reshape(-1)`, with `solution.reshape(rank,P).T`; this consistently implements the declared column-major convention. The gene update is exactly `(U.T*A_g*U+ridge*I)v_g=U.T*b_g`. The recorded block objective includes both factor ridges and matches these systems; fixed alternations return the last block solution rather than selecting a checkpoint.

Each section assigns total mass `1/(sources*sections_in_source)` and divides it by that section's observed **cells**, matching the existing normalized section mean score. Missing entries are selected out before score/curvature accumulation, so NaN placeholders cannot enter the normal equations; observed zeros remain active. Input tensors and the supplied frozen base means are not modified. The returned predictor computes only `Phi@U@V.T`; it neither adds to nor replaces the base decoder. Base ancestry/role verification remains explicitly the caller's responsibility, and this component performs no I/O or integration.

The five inspected checks cover independent observed-cell dense QR with column ordering, block-objective descent/direct-objective equality, NaN masking and observed-zero behavior, analytic source/section/cell weighting with row replication, and metadata/dimension/finite failures. This is appropriate constructed coverage for the component; the checks were not rerun by this reviewer. The finite quadratic surrogate remains distinct from an actual count-loss improvement or a new real fit.

Reviewed component hashes: `src/virtualst/score_residual_prior.py` = `4809a2a0b15ae9922d17f18ab13b899a985b6db49f2a9ddfac832549d57ba15b`; `tests/test_virtualst_score_residual_prior.py` = `c1d562748eb2752fff3dfdbf9ae7cbea6cdfe063f6ce13e0dc6c0e8f272051b2`.
