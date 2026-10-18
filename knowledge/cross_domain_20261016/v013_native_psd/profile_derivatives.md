# Profiled PSD head: value derivatives and their limits

D239; LITV003; source-only mathematics; 2026-10-18. Owner: `/root/v013_profile`, under hub V012 `01a14ab8-1a8f-7990-ba75-9ca31abfd19f`. No fit, scientific outcome, author/model code execution, implementation acceptance or end-to-end optimality claim.

## One primary source and actual reading

Aravkin, Drusvyatskiy and van Leeuwen, **Variable projection without smoothness**, [arXiv:1601.05011v1](https://arxiv.org/abs/1601.05011v1), submitted 19 January 2016. Read the [versioned PDF](https://arxiv.org/pdf/1601.05011v1), including actual rendered pixels of printed pp1,4,5,6,7. Focal content: p4 Eq9 and constrained trimming example; p5 quadratic smoothing; p6 Theorem1; p7 its limitations. Numerical sections after the opening of p7 and author code were not read or executed. This is targeted original-theory reading, not a full-paper review.

Source extraction: Theorem1 uses continuity, locally uniform level-boundedness and continuous outer partial gradients; a singleton set of partial gradients across inner minimizers yields the value derivative. Eq9 uses full column rank or added quadratic regularization. The constrained examples show that naive elimination can be nonsmooth and use quadratic smoothing. The stated real-valued theorem cannot be applied literally to a discontinuous extended-real PSD indicator. The fixed-cone argument below is our deduction.

Provenance caveat: the landing page identifies v1 as 2016, while the PDF served on this access prints **21 April 2022**, also its PDF creation date. The checked object is these served bytes, not asserted original-2016 bytes. PDF: 543,007 B; SHA256 `752d004e8602ce8a946710b4036a0359bbe0303d08495472c57740cf436c5653`. The arXiv [nonexclusive distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html) is not a general redistribution license. PDF, metadata and pixels remain under ignored `work/cross_domain_literature_20261016/v013_native_psd/profile/`; source/pixel hashes are in `literature/cross_domain_20261016/v013_native_psd/profile_sources.jsonl`. No paper/code import or redistribution into tracked source.

## Exact conditional problem

This section derives a conditional mathematical result, not behavior of an inspected implementation. Let the fitting role supply fixed observed entries Omega, targets y_ig and nonnegative patient-balanced weights w_ig. Their exact normalization is part of the prospective objective; no actual data or weights were accessed here. For each permitted native support i, let S_i(theta) be a symmetric C1 feature matrix. Let Q=(Q_g)_g, with each Q_g in the **fixed**, closed PSD cone C_g. For nonnegative predicted means also require S_i(theta) PSD. With fixed lambda>=0 and eta>0, define

    mu_ig(theta,Q) = <S_i(theta),Q_g>
    F(theta,Q) = sum_Omega w_ig (mu_ig-y_ig)^2
                 + lambda sum_g tr(Q_g) + (eta/2) sum_g ||Q_g||_F^2 + R(theta)
    v(theta) = min_{Q in C=product_g C_g} F(theta,Q).

R is C1 and independent of Q. The squared error is on the declared raw observed-count scale. No likelihood-to-MSE equivalence is asserted. Everything below is conditional on this fixed panel, mask, weighting, support convention and fitting information. Positive eta and lambda are estimator choices; adding eta to an existing trace-only estimator changes that estimator.

For fixed theta, the head is eta-strongly convex on symmetric matrices. Its quadratic term is coercive, so continuity and the closed nonempty cone give one finite minimizer Q*(theta). The uniform lower bound (eta/2)||Q||_F^2 and the finite competitor Q=0 bound minimizers locally uniformly in theta. Standard subsequence comparison with Q*(theta_0) then proves Q*(theta)->Q*(theta_0). No injectivity or interior solution is needed for these steps.

The per-gene head gradient and necessary-and-sufficient convex KKT conditions are

    G_g = 2 sum_{i:(i,g) in Omega} w_ig (mu_ig-y_ig) S_i + lambda I + eta Q_g
    Q_g >=_PSD 0,  G_g >=_PSD 0,  <Q_g,G_g>=0.

Thus G_g generally does **not** vanish at a boundary optimum. Euclidean gradient norm is not a valid boundary stationarity certificate.

## Derivative of the same profiled VALUE

For a small increment h, write Q_0=Q*(theta), Q_h=Q*(theta+h). Because both remain feasible for the same C,

    F(theta+h,Q_h)-F(theta,Q_h)
      <= v(theta+h)-v(theta)
      <= F(theta+h,Q_0)-F(theta,Q_0).

Continuity of Q* and of the outer partial gradient makes both bounds equal to
`<partial_theta F(theta,Q_0),h>+o(||h||)`. Consequently

    grad v(theta) = grad R(theta)
        + 2 sum_Omega w_ig (mu_ig(theta,Q*)-y_ig)
                       partial_theta <S_i(theta),Q*_g>.

The last partial derivative holds Q* fixed. This fixed-cone envelope/Danskin argument remains valid on the PSD boundary. It proves a C1 value locally under the stated C1 assumptions; it does not prove a C1 minimizer map. No derivative of a PSD projection, eigenspace or solver trajectory is needed for this first derivative of the same minimized objective.

If the feasible set instead depends on theta, the cross-feasibility comparison above fails. Constraint derivatives and their multipliers can contribute to a value derivative and require their own regularity analysis. For example, `min_{q>=theta} q^2` at theta>0 has the unique strongly convex solution q*=theta and value derivative 2*theta, although the objective's partial theta derivative is zero. A learned lower bound, changing rank constraint or theta-dependent support constraint is therefore outside the fixed-cone result.

If S_i includes nonsmooth neural operations, the displayed classical derivative applies only where the stated C1/local differentiability conditions hold. Activation kinks require a separate directional/generalized analysis. If panel selection or retrieval changes discretely with theta, the conditional formula within one selection region is not a proof across selection changes.

This is also not the derivative of a different outer objective J(theta,Q*(theta)), such as validation risk. Wherever Q* is differentiable, that derivative contains `partial_Q J * D_theta Q*` in addition to `partial_theta J`. The value argument removes that term for the profiled F under its own conditions, not for arbitrary J.

## Why differentiating Q* is a stronger request

At a positive-definite interior optimum and with C2 data, stationarity is G=0. The per-gene symmetric-space Hessian acts as

    H_g[Delta] = 2 sum_i w_ig <S_i,Delta> S_i + eta Delta.

It is positive definite with lower bound eta. The ordinary implicit-function argument then gives `D_theta Q* = -H^{-1} F_Qtheta`; the corresponding smooth value Hessian is `F_thetatheta - F_thetaQ H^{-1} F_Qtheta`.

At a singular PSD optimum, the full conic KKT system must be differentiated. Its complementarity equations and tangent geometry enter. Any asserted implicit derivative requires an invertible appropriately reduced KKT system and the relevant nondegeneracy/stability assumptions. Strict complementarity, expressed here as `Q*+G*` positive definite, and second-order conditions must be checked in that actual formulation; they are not established by uniqueness alone. This note does not invoke strict complementarity as a universal sufficient condition. Even unchanged rank can involve rotating ranges. An unconstrained H inverse or a fixed-face calculation that silently ignores those rotations is not justified.

An algebraic scalar instance shows the boundary distinction without any numerical fit. With fixed y>0, lambda>0, eta>0 and scalar feature s near lambda/(2y),

    min_{q>=0} (s*q-y)^2 + lambda*q + (eta/2)*q^2
    q*(s) = max(0, (2*s*y-lambda)/(2*s^2+eta)).

q* has a kink when it enters the cone interior. The value derivative is nevertheless `2*(s*q*-y)*q*`, continuous through that crossing. Strong convexity therefore permits the value-gradient formula through this active-constraint change while Q* fails to be differentiable there. Classical value Hessians and smooth implicit hypergradients need not survive such crossings.

## Trace-only and finite-inner-solve limits

With eta=0 and lambda>0, trace coercivity on the PSD cone still gives bounded sublevels (`tr Q>=||Q||_F`), hence existence, but not uniqueness. For example, at S=I a one-target loss depends only on t=tr Q. If its optimal t>0, many PSD matrices have that trace. To see why the value derivative can also fail, set `S(theta)=I+theta*diag(1,-1)`, y>lambda/2, and theta=0. The optimal trace is t=y-lambda/2; partial theta gradients are `-lambda*<diag(1,-1),Q>`, varying across equal-trace minimizers. A selected optimizer cannot define a unique value gradient. Nonunique minimizers can still yield a differentiable value when all their outer partial gradients coincide; uniqueness is sufficient, not necessary. With eta=lambda=0, neither uniqueness nor local uniform level-boundedness follows without additional design conditions.

For feasible finite solver output Q_tilde, define the **conic** stationarity residual

    delta = dist(0, partial_Q F(theta,Q_tilde)+N_C(Q_tilde)),

where `N_C(Q)={V:<V,Z-Q><=0 for all Z in C}`. Eta-strong monotonicity gives `||Q_tilde-Q*||_F<=delta/eta`. If `partial_theta F` is L_Q-Lipschitz in Q on the relevant bounded set, the fixed-Q estimate g_tilde obeys

    ||g_tilde-grad v|| <= (L_Q/eta)*delta.

An independently certified objective gap epsilon instead gives the bound `L_Q*sqrt(2*epsilon/eta)`. Solver iteration count, a small change in objective or a raw unconstrained gradient norm is not such a certificate. A projected-gradient residual requires its own stated error-bound conversion; it must not be silently identified with delta. Infeasible outputs require separate feasibility control. No actual residual or tolerance was measured here.

Differentiating a finite unrolled solver gives a derivative of that finite algorithm when defined. Holding its output fixed gives an approximate value gradient. Neither operation automatically gives the exact profile derivative. Report approximate status and the applicable certificate. Accept/reject comparisons of approximate profile values compare upper bounds unless their inner errors are controlled; a decrease in those upper bounds alone does not prove a decrease of the exact v.

## Fitting boundary and permissible claim

RNA-derived coordinates from held/scoring patients remain excluded from fitting, including S_i, targets, weights, masks, panel selection, retrieval, regularization, stopping and outer updates. Strictly patient-excluded FITTING-reference coordinates may legally enter S_i(theta), with their declared bank, value, normalizer and residual-baseline ancestry fixed for that head. Shared theta may train on the declared inner labels; the derivation does not prove patient exclusion. Permitted H&E/native-support geometry and each learned preprocessing/panel/retrieval object's fitting role remain governed by the separate source contract. Conditioning the mathematics on a fixed object does not make its data-dependent construction differentiable; an actual joint program must be specified and analyzed first.

The usable claim is: for each fixed feature state, solve a convex PSD raw-MSE head; at an exact unique solution, calculate the first derivative of that same regularized training value by holding the solution fixed. Finite solves yield controlled approximate derivatives only with suitable certificates. Outer feature learning remains generally nonconvex. This establishes no global end-to-end optimum, generalization, biological resolution or empirical utility. Only the two owned record files and private reading artifacts were written; no canonical/index/Git/server state was changed.
