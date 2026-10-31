# D405 fixed-hidden conditional final-affine solver

Status: constructed numerical operation; both full science goals ACTIVE_UNPROVEN.
Read current learning-operation head-curvature and N0-collapse construction.
No model/weight/data loading, full-H integration, real fitting or held scores.

`solve_conditional_gate(hidden,q,rowweights,W,b,parameter_bound=...,ridge=...,
positive_N=None,spec=GateSolveSpec(...))` returns CPU64 W,b,C and a compact work,
objective, acceptance and residual receipt. Inputs are fixed penultimate hidden
N-by-D, normalized soft q N-by-K, original teacher row weights N, final affine
W K-by-D and b K. The actual final gate is LayerNorm/Linear/GELU/FINAL_AFFINE;
this solver operates on the last affine only, with no tanh on its logits.

The ideal convex objective is
`Q(C)=-sum_i a_i q_i' logsoftmax(C xaug_i) + ridge*||C||²`.
Both W and b receive the same explicit ridge. Integration must provide the
existing frontend ridge divided by its actual total non-tail parameter count;
dividing by head count would change the estimator. q and row weights stay fixed
through all trials. Optional positive_N sets N0 weights to zero without changing
complete-A source denominators or renormalizing positive rows. This implements
the specified collapsed augmentation, while original full-objective acceptance
remains the integration owner's responsibility.

`prepare_gate_problem`, `gate_value_gradient` and `gate_hvp` expose the exact
ideal objective, gradient and matrix-free Hessian action. With xaug including1,
`g=sum_i a_i(p_i-q_i)xaug_i' + 2ridge*C` and
`H[V]=sum_i a_i(diag(p_i)-p_i p_i')(V xaug_i)xaug_i' + 2ridge*V`.
Validated soft labels are retained unchanged; their tiny floating sum deviation
is carried explicitly as qmass in gradient/Hessian/Lipschitz arithmetic so the
calculus matches the actual supplied-Q objective rather than silently changing q.

Since categorical covariance norm is at most1/2, a safe trace bound is
`L=.5*sum_i a_i||xaug_i||²+2ridge` (including qmass for floating labels).
At each outer iteration, matrix-free projected iterations solve the box-feasible
quadratic `g:D + .5 D:(H+damping I)D`, starting at D0. Each retained inner
iteration must decrease its actual quadratic. There is no clipped unconstrained
Newton assumption or unconstrained CG masquerading as a box solution. Negative
quadratic value and negative directional derivative give a candidate descent
direction. Exact original ideal CE+ridge Armijo evaluates the actual feasible
displacement. If no descent quadratic is found, a separately declared projected
`1/L` step is the fallback. Finite rejection retains the old head. This is a
finite block solver, not a learning-rate grid or a convergence guarantee.

Common class-logit shifts leave softmax unchanged; at ridge0 the Hessian is
singular. Numerical damping makes the quadratic strongly convex without claiming
an invertible undamped Hessian or adding damping to the scientific objective.
No-information weights with ridge0 return the unchanged constant-objective head;
with ridge>0 the operation is explicitly labeled PRIOR_ONLY. Empty N works.

Receipt includes actual ideal CE+ridge cost, feasible box linear residual,
projected KKT mapping, relative projected displacement, box occupancy and work
counts. The normalization uses original active weight times max(1,log K) plus
ridge times the coefficient-box reference energy; no absolute post-weighting
`1+loss` denominator is introduced. No-information/ridge0 is explicitly constant.
The temporary memory is O(ND+NK+KD), with no dense (KD)-squared Hessian.

The returned continuous FP64 candidate **is not an accepted actual FP32 source
head**. The integration adapter must round/cast to actual FP32 masters and
re-evaluate the actual full teacher objective before committing a GEM step.
Ideal head residuals do not certify that rounded source operation, upstream H
learning, complete teacher optimization or scientific usefulness. Hidden caches
expire whenever any upstream state/input/context/scaler changes.

`python -m work.research_hub_20261016.d405_conditional_gate_solver_v040_check`
passes17 bounded CPU properties in0.34s: independent autograd gradient/Hessian,
curvature bound, gauge singularity, analytic two-class optimum, box boundary,
unequal weights, N0 omission, monotone ideal cost, no-info/prior-only/empty N,
large degenerate hidden and invalid inputs. The result preserves an initial
boundary-residual failure: scalar torch.where branches had default FP32 bounds;
the repaired residual uses explicit full_like FP64 bounds. All source/check
hashes are in the JSON receipt. No full-H/source acceptance was tested.
