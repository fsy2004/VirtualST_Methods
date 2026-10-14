# A complete source-regret Poisson kernel operator

2026-10-14, source-only proposal. Requested gpt-6.1-sol/ultra is retained; runtime identity is not independently attested. No real arrays, fitted checkpoints, new training, installs or downloaded payload files were accessed. Four search expressions and five selected primary-source reads are recorded in [theory_sources.jsonl](../literature/substantive_model_20261014/theory_sources.jsonl). This proposes a changed estimator and training algorithm for the next construction; it is not an efficacy result or a frozen real-run configuration.

## Recommendation and the actual leap

**Learn a nonlinear H&E-to-count conditional operator under exact native-count loss, a convex low-rank constraint, and source-relative regret control.** Grow its molecular/image directions from the current supervised score and correct all selected directions in the changing native curvature. Deploy the resulting finite operator directly. Keep the frozen image base as an independent offset; no count root or target RNA is needed at deployment.

This is a stronger next construction than merely attaching the existing ALS initializer. Live `model.py` sends the 0.6 residual drive only `[a, section_mean(a), neighbor_mean(a)]`, with an eight-coordinate base state. Existing `score_residual_prior.py` learns factors through one fixed-base quadratic with a fixed rank and a bilinear, nonconvex factor objective. The former can lose image information before correction; the latter can only assess a local loss surrogate. The new model removes that compressed-input bottleneck, learns rank directions repeatedly, and fits the actual exponential mean score. It also changes how heterogeneous fitting sources influence the correction.

Integration clarification from the root after proposal selection: the fixed offset may instead be a source/section/cell-weighted **training count-mean intercept**, so the operator is a complete trainable predictor without inheriting the old MLP. The current root implementation prioritizes that offset and a shared linear-skip/RFF dictionary. All risk/oracle/curvature formulas below accept either lawful fixed offset. The nonlinear frozen-base and graph-RFF dictionary example remains a proposal alternative, not a required module or the exact new implementation contract. Statistical constants and real runs remain the root's prospective configuration responsibility.

The existing real evidence remains 0.4 negative and 0.6 mixed: best primary change about 0.390%, worse squared-error secondary means, no unique implicit increment. Those observations motivate reconstruction, not proof that any single bottleneck caused the results. Original evidence: `manifests/residual_development_20261014.json`, `knowledge/residual_vst_increment_20261014.md`, and `src/virtualst/model.py:infer`.

## One mathematical model

For source p and section c, let H_c contain cached H&E embeddings, native coordinates/IDs and the existing H-only graph. Y_cig and m_cig are fitting-only native integer counts and their availability mask. There are P fitting sources and C_p sections within source p. Define

```
nobs_c = number of observed native (support,gene) cells in section c
w_c = 1 / (number_sections_in_source_p * nobs_c)
t_c = Phi(H_c) B                         # N_c by G
eta_c = eta0(H_c) + t_c
mu_c = exp(eta_c)
```

`eta0` is the unchanged frozen nonlinear base; `B` is D-by-G and independent of every base decoder/loading. Every observation contributes `w_c*m_cig`. Missing entries are excluded by indexing, never by multiplying NaN by zero. Observed zeros remain observations. Source identities determine fitting weights only and are absent from the deployed prediction function. The target stays the author-retained HER2ST native UMI catalogue/support, with no observed-total offset, count normalization or new RNA QC. Only trained panel genes can be queried.

Use half Poisson deviance as a nonnegative working mean loss,

```
ell(y,mu) = mu-y+y*log(y/mu), with 0*log(0/mu)=0
L_p(B) = sum_{c in p,i,g} w_c*m_cig*ell(Y_cig,mu_cig)
Delta_p(B) = L_p(B)-L_p(0)
           = sum w_c*m*[mu0*expm1(t)-Y*t].
```

The last expression is the preferred stable implementation: it avoids cancellation of large outcome constants and is exactly zero at B=0. This mean score does not assert that the published filtered counts are independent Poisson draws.

Optimize the complete convex program

```
minimize J_rho(B) = rho*log[(1/P)*sum_p exp(Delta_p(B)/rho)]
subject to ||B||_* <= R,                  rho>0, R>0.
```

The source regrets are convex because each predictor is affine in B. Log-sum-exp is convex and coordinatewise nondecreasing. The nuclear-norm ball is convex and compact. Hence this is globally convex in B for a fixed feature map and frozen base; learning the feature map or using fixed-rank U,V factor fitting would remove this conclusion. Multiple minimizers are possible. An exact optimizer is not required to construct a finite estimator.

The elementary variational identity is

```
J_rho(B) = max_{q in probability_simplex}
             sum_p q_p*Delta_p(B) - rho*KL(q || uniform_sources)
q_p(B) = softmax_p(Delta(B)/rho).
```

This identity is a project derivation from entropy duality, not a novel theorem. At initialization Delta_p=0, so sources have exactly equal mass, with equal section and observed-cell mass inside each source. Later q emphasizes sources whose correction has larger excess risk. Subtracting each source's own frozen-base risk avoids mechanically targeting the source with the largest baseline count difficulty. It does not remove all source difficulty or measurement differences.

Because B=0 is feasible and J(0)=0, any monotonically improving fit satisfies

```
max_p Delta_p(B) <= J_rho(B)+rho*log(P) <= rho*log(P).
```

This is an exact **fitting-source** regret bound, not individual-source no-harm, unseen-patient protection or invariant biology. Finite rho permits some fitting-source harm. Small rho can force little correction when sources have incompatible preferred directions. The limit rho->infinity is the equal-source average of Delta_p; the limit rho->0 is their maximum. These provide clear comparisons rather than a new evaluation endpoint.

## Image information that the current eight-state branch cannot use

Fit an H-only, source/section-balanced scaler on fitting embeddings. Do not fit it on evaluation images. Apply a fixed random Fourier map to the full standardized embedding h; no projection through a or a base-only first-layer bottleneck is required. For scale s and frozen frequencies omega_js sampled from N(0,sigma_s^-2 I),

```
r_s(h) = 1/sqrt(M) * [cos(omega_1s^T h),...,cos(omega_Ms^T h),
                     sin(omega_1s^T h),...,sin(omega_Ms^T h)]
r(h)   = concat_s r_s(h) / sqrt(number_scales).
```

Each r has norm exactly one. Let T_c be the nonnegative row-stochastic neighbor-mean operator on the existing native graph, with an isolated node's row equal to its own identity row. Use

```
Phi_c = 0.5 * concat[r(h), T_c*r(h), T_c^2*r(h),
                    repeat(r(section_mean(h)), N_c)].
```

Every Phi row has norm at most one, since averaging unit-norm vectors cannot increase their norm. Consequently `abs(t_cig)<=R` throughout the nuclear ball. The fixed graph averages are H-only context at one/two hops; they are not new magnifications, new physical resolution or RNA propagation. Section context uses the presented deployment section's image features and remains image-only; prediction therefore depends on the declared section support. RFF expands functions of existing encoder information and cannot recreate information absent from its cached crops/pretraining.

A concrete initial implementation choice is three fitting-H bandwidths {0.5,1,2} times one fitting-only reference distance, M=32 frequencies per bandwidth, giving r-width192 and D=768. Use a fixed hash-selected set of at most1024 pairs, sampled with equal source/section probability, for the reference median distance; record literal pair IDs, nonzero-distance rule and seed. If all fitting distances are zero, fail the declared nonlinear construction explicitly. This rule and seed are frozen before a scientific run; there is no outcome bandwidth search. Dimensions are proposed, not measured performance settings. A direct same-map comparator must share these exact frequencies, scaler, bandwidth and graph conventions.

## Exact gradients and matrix-free curvature

For any D-by-G perturbation Z, compute per-source gradients and curvature products in section/gene chunks:

```
g_p = sum_{c in p} Phi_c^T [w_c*m_c*(mu_c-Y_c)]
H_p[Z] = sum_{c in p} Phi_c^T [w_c*m_c*mu_c*(Phi_c Z)]
g = sum_p q_p*g_p
H[Z] = sum_p q_p*H_p[Z]
       + (1/rho)*sum_p q_p*(g_p-g)*<g_p-g,Z>_F.
```

The first term is the exact Poisson working Fisher/Hessian in log-mean linear coefficients. The second is a positive-semidefinite source-gradient covariance from differentiating q. Freezing q throughout a Newton step but calling the result the exact robust Hessian would be incorrect. Masked values must be absent before these products. Both terms are PSD. No `(D*G)^2` allocation and no division by tiny mu are needed. Hold the same fitting rows and q/H evaluation point fixed during an inner quadratic solve.

For the illustrative D768/G128, an explicit full Hessian has 9,663,676,416 entries, about72GiB in float64; B itself has98,304 entries. Matrix-free products change what is practical. This is arithmetic from the proposed dimensions, not a runtime measurement. The old ALS statistics remain useful for tiny reference checks but are not sufficient statistics for the changing exponential curvature or source-regret objective.

## Rank-adaptive training with a complete finite algorithm

Use conditional gradient over the nuclear ball, with true-loss line searches and fully corrective coefficient steps. This avoids a fixed molecular V, a double-zero bilinear initialization and an extra nonconvex factor search.

1. Start B=0 with only the zero/slack atom. Compute eta0 once on fitting H and retain the separate base identity.
2. At B_k compute exact Delta_p, q_p and g. Obtain leading singular vectors u,v of g. The linear minimization atom is S=-R*u*v^T. For a small128-gene panel, an exact thin SVD of the D-by-G gradient is an acceptable initial implementation; count its cost. A matrix-free Lanczos implementation is a later scaling option, not free work already done.
3. Compute the conditional-gradient gap `gap=<g,B-S>=<g,B>+R*sigma_max(g)`. With an exact top singular value, convexity gives `J(B)-J_opt<=gap`. An arbitrary power-iteration estimate underestimates sigma_max and cannot certify this bound. Report an uncertified approximate gap unless an upper bound/oracle error is supplied.
4. Set F=S-B. Minimize the true convex one-dimensional function `J(B+gamma*F)` on gamma in[0,1]. Use derivative bracketing/safeguarded Newton, retain gamma=0 as a fallback and accept only a finite decrease. Its second derivative is `sum q_p*L_p'' + Var_q(L_p')/rho`; both source weights and means are recomputed along the line. This is fitting-loss optimization, not checkpoint selection from evaluation outcomes.
5. Retain selected atoms S_j and nonnegative coefficients alpha with sum(alpha)<=1, so B=sum_j alpha_j*S_j. The remaining mass is the zero atom. Reoptimize coefficients using the true J. This removes/shrinks earlier directions as the score changes; do not constrain molecular loadings to the old base Q.
6. A completely matrix-free implementation of step5 uses damped proximal Newton on this simplex, with an inner conditional-gradient quadratic solve. At current alpha let c_j=<g,S_j> and `K[d]_j=<S_j,H[sum_l d_l*S_l]>`. Solve approximately

```
min_{beta>=0,sum beta<=1}
   c^T*(beta-alpha) + 0.5*(beta-alpha)^T*K[beta-alpha]
                    + 0.5*nu*||beta-alpha||^2.
```

Initialize beta=alpha. Each inner iteration computes `a=c+K[beta-alpha]+nu*(beta-alpha)`, chooses vertex z=0 if min(a)>=0 or z=e_argmin(a) otherwise, then uses the exact clipped quadratic step toward z:

```
f=z-beta
gamma=clip(-a^T*f / (f^T*K[f]+nu*||f||^2),0,1).
```

Positive numerical nu makes the denominator positive for nonzero f; f=0 terminates that inner solve. Then use a true-J Armijo line search from alpha toward beta. Feasibility is preserved by convex combinations. Reject a non-descent/nonfinite update and retain the already accepted FW iterate. nu affects numerical direction/trust only; it is absent from J and is not statistical ridge or a hidden rescaling of the constraint. Matrix-free Newton-CG with a correctly constrained simplex solver is an alternative implementation, not necessary for the first source-only build.

A finite initial source implementation could declare32atom expansions, two coefficient-Newton corrections per expansion, eight inner quadratic-FW steps, and at most20scalar bracketing/backtracking steps; R=8 and rho=0.05*max(mean_p L_p(0),1e-8) are explicit candidate defaults in the displayed loss units. The bound then allows at most rho*log(P) excess half-deviance on each fitting source after monotone training. Use float64, stable log-sum-exp/expm1, finite-range failure and a fixed numerical damping rule. No clipping of eta changes the declared objective. These numerical/model constants need a new prospective config before any real fit; this note does not authorize a grid or claim that these defaults are empirically good.

Exact fully corrective solves meet the standard fully corrective Frank-Wolfe setting. The finite approximate corrections proposed here are required to preserve the already accepted FW decrease; do not silently inherit an exact-solve convergence rate. The ordinary FW fallback and its exact-oracle gap remain independently interpretable. At most one atom is added per expansion; factor storage is D-by-K plus G-by-K and coefficients, with effective rank no larger than K. At inference use `t=-R*((Phi U)*alpha) V^T` in query-gene chunks, then `exp(eta0+t)`. No outcome-dependent graph, source-specific intercept or target calibration is used.

## Primary foundations, direct transfers and inspiration

- [Jaggi, ICML2013](https://proceedings.mlr.press/v28/jaggi13.pdf), Sections1–3 and4.3: compact convex optimization, trace-ball rank-one oracle, gap certificate and fully corrective variant directly apply to the fixed-dictionary constrained program. Finite bounded features/base/R give finite curvature on its feasible set; this does not imply a small numerical constant or generalization rate. Read selected statements/algorithms, not all proofs/appendices.
- [Dudik, Harchaoui and Malick, AISTATS2012](https://proceedings.mlr.press/v22/dudik12/dudik12.pdf), Sections2.4–3.2/Algorithm1: lifted rank-one coordinate learning is a strong existing algorithmic reference, not a new mechanism claim here. Their stated global smoothness assumption fails for unrestricted exponential Poisson loss. The compact-ball construction above is the repair; its source-regret objective is our adaptation. Their reported classification comparisons are not VirtualST evidence.
- [Rahimi and Recht, NIPS2007](https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf), Section3/Eq2/Algorithm1: the paired cos/sin Gaussian feature map transfers directly before context aggregation. The finite384/768-dimensional construction has no demonstrated sufficient approximation accuracy for these pathology embeddings. Context stacking and source fitting boundaries are project choices.
- [Martens, ICML2010 author PDF](https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf), Sections3/4.1–4.4: matrix-vector curvature, damping and fixed curvature batches motivate practical second-order optimization. Here the displayed curvature is an exact convex coefficient Hessian, unlike a generic neural-network Hessian approximation. His autoencoder efficacy does not transfer as a result.
- [Sagawa et al., arXiv1911.08731v2 / ICLR2020](https://arxiv.org/html/1911.08731v2), Sections2/3.1–3.2/5: known training groups can define a robust risk without group labels at deployment; regularization/generalization remain separate. Our base-relative entropic objective differs from their hard worst-group loss. Neither objective establishes robustness to new patient distributions outside the fitting group mixture. Selected original reading only; no code reproduction.

## Why prioritize this over nearby candidates

| Candidate | Consequential change | Decision for this proposal |
|---|---|---|
| Integrate0.7 ALS unchanged | Task-aligned initial subspace, fixed local quadratic | Useful initializer/reference; insufficient main mathematical leap alone |
| Fisher training of the same eight-state residual | Better optimization of an unchanged compressed function class | Useful same-capacity optimization control; cannot restore missing input directions |
| Source-invariance penalty alone | Align/source-robust learning gradients | Patient count is small and source may encode true biology; no causal-invariance claim or automatic mean removal |
| Complementary H inputs alone | More information reaches correction | Promising information repair; retain it inside the same-map direct comparator so capacity is not misattributed |
| Proposed conditional operator | Exact count objective, learned task directions, source-relative risk, nonlinear full-H access | Preferred complete estimator; familiar convex/multitask foundations are strengths and strong comparisons |

Its plausible substantial gain comes from fitting correctable nonlinear image/count structure that the fixed state/Q residual cannot express, while sharing molecular directions and limiting heterogeneous-source damage. No source-only argument proves those signals exist. If the nonlinear base already captures all predictable count structure, or the extra embedding dimensions are mainly stain/crop nuisance, the model can still fail or prefer B near zero. Nuclear geometry depends on the fixed feature scaling; it is statistical structure, not an invariant preconditioner. Reusing the same adaptive eight sections will not create independent confirmation.

## Immediate implementation and one informative discriminator

The next meaningful source slice is a self-contained fitted feature map plus `SourceRegretPoissonOperator` implementing exact Delta/gradient/HVP, spectral atom selection, feasible line search, coefficient correction and query persistence. The existing ALS builder need not be integrated into this route. Its independent base/observation contracts can be reused. Persist scaler/frequencies/bandwidth/pairs/graph conventions, genes/assay/support, base identity, training source/section/observed-cell weights, R/rho/risk scale, atoms/coefficients, numerical budgets, objective/gap/fit-cost histories. No-pickle persistence and requested gene order follow current data/model contracts.

Necessary constructed checks should compare analytic gradient/HVP with an independently assembled tiny dense/autograd reference, verify source-covariance curvature and Delta zero identities, compare the trace oracle/gap with a tiny exact problem, preserve simplex feasibility/true-loss decrease, and distinguish observed zero from missing NaN/source-replication weights. They verify implementation, not scientific efficacy.

For a future prospective finite comparison, the most informative learned control is the **same Phi, nuclear ball, base and optimization budget with equal-source exact count risk** (`J_mean=mean Delta_p`). Alongside unchanged base and the already cheap residual, this identifies whether the new full-H/operator learner has useful accuracy and whether source-regret weighting adds anything. If only one new arm can be implemented immediately, build the complete operator with an objective switch, not a shell around the old ALS; choose its real arms in the root's new config. A same-map independently optimized full-rank ridge Poisson model is a strong later capacity/optimization reference, not a mandatory extra run now. Any observed gain is reported at its actual count target/source/cost and cannot be credited to implicit inference, biological state recovery or supported super-resolution.
