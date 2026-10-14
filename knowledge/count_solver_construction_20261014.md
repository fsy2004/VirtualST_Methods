# Count-moment solver construction and baseline centering

2026-10-14. Independent mathematical construction for `tissue_state_model_20261014.md` Sections 4.1/5/6; inspected HEAD `6ecb7545899dfcc041e7c67b139274c0574cc841`. Scope: equations, numerical repairs and minimum implementation checks. Root owns implementation and experimental records. Statements below are deductions/proposals unless attributed to primary sources; no data arrays, fitted models or scientific outcomes were produced here.

## 1. A useful structured refinement: centered count moments

For fixed image information H, let Q_i contain the canonical anchor loading rows u_ig^T, beta_i their intercepts, alpha>=0 their fixed weights, and d_i the compact shared image drive. Put lambda_i^0=exp(beta_i), t_i=Q_i z_i and lambda_i(z)=exp(beta_i+t_i). Use

\[
F(z)=\mu z+Q^T[\alpha\odot(\lambda(z)-\lambda^0)]+Lz+Sz-d,
\quad \mu>0,\ L=L^T\succeq0,\ S^T=-S.
\]

Here Q denotes the blockwise anchor maps, not a dense whole-tissue matrix. All coefficients and graph gates are fixed with respect to z. Deployment receives no measured target RNA. The same lambda function decodes anchor outputs and constructs the internal moment geometry; non-anchor genes read the common state through the same gene-conditioned decoder.

The nonlinear potential is the centered exponential Bregman remainder

\[
\Psi(z)=\tfrac\mu2\|z\|^2+
\sum_{i,g}\alpha_g\lambda^0_{ig}
\{\exp(t_{ig})-1-t_{ig}\}+\tfrac12z^TLz,
\qquad F=\nabla\Psi+Sz-d.
\]

Thus F(0)=-d and d=0 gives the exact common state z*=0 with output exp(beta). The drive learns morphology-associated departures from an explicit baseline instead of first canceling a large positive anchor moment. This preserves strong monotonicity and the count curvature, while reducing an avoidable initialization burden. Its usefulness remains a hypothesis.

**Restricted-family distinction.** Centering is algebraically the uncentered equation with b=d+Q^T(alpha*lambda^0). It preserves the function family when b is unrestricted or this feature is explicitly allowed. With the currently restricted affine drive, adding the structured baseline moment changes that restricted family; record it as an intentional refinement. It does not add an independent full-expression head: the added moment is determined by the existing Q/beta decoder. Keep the same baseline and lawful descriptors in the direct control.

At S=0, z*=grad(Psi*)(d), the usual convex-conjugate moment inversion. With skew present the equation generally is not the stationarity condition of a scalar objective. Bregman/Fenchel-Young ancestry is established [Blondel et al., JMLR 2020](https://jmlr.org/papers/v21/19-021.html); no new convex-duality theorem is asserted.

## 2. Products and preconditioning

Let D_i(z)=diag(alpha*lambda_i(z)). The exact matrix-free products are

\[
Jv=\mu v+Q^TD(Qv)+Lv+Sv,
\qquad J^Tv=\mu v+Q^TD(Qv)+Lv-Sv.
\]

For an undirected edge {i,j}, C_ij=w_ij B_ij^T B_ij contributes C_ij(v_i-v_j) at i and its negative at j. Store each edge once. A skew edge S_ij=R_ij requires S_ji=-R_ij^T, including the transpose for nonsymmetric blocks. Local skew blocks also transpose by a sign change. These structures are consistent with the monotone/skew parameterization in [MON, Proposition 1](https://proceedings.neurips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf), whose original operator/splitting implementation is an ancestry/control rather than this count-specific model.

Build local SPD blocks

\[
P_i=\mu I+Q_i^TD_iQ_i+\sum_{j:\{i,j\}\in E} C_{ij},
\qquad P_i=C_iC_i^T.
\]

Apply P^-1 with the small Cholesky factors; never form a whole-tissue inverse. Refresh at outer Newton iterations and keep fixed inside a GMRES call. A changing preconditioner inside Arnoldi would need flexible GMRES. A numerical ridge may repair P only, leaving F and J unchanged; record any such repair. Nonfinite blocks or failed factorization must fail visibly.

For forward Newton, solve J P^-1 y=-r and return delta=P^-1 y. For the adjoint, solve J^T P^-1 y=g and return v=P^-1 y. Both use the same SPD blocks, but the second operator is **not** the transpose of J P^-1, which is P^-1 J^T. Reusing an Arnoldi basis or replacing J^T by J is unjustified for a general nonnormal system. Ordinary CG does not apply when S is nonzero.

Optional later comparison: Cholesky congruence gives C^-1 J C^-T, with transposed operator C^-1 J^T C^-T. This balances coordinates symmetrically using the same local factors; it changes numerical conditioning, not the root. It need not be included in the first prototype.

With M anchors, product work is O(NMK+|E|K) for diagonal edge operators, curvature assembly O(NMK^2), local factors O(NK^3), and preconditioner application O(NK^2). GMRES(m) stores O(mNK) basis entries, in addition to coefficients and O(NK^2) factors. Output decoding remains O(NGK). No constant-in-tissue-size or free transcriptome-output claim follows.

## 3. Damped Newton and a practical safe fallback

At r=F(z), accept an inexact Newton direction only after explicitly checking

\[
\|J\delta+r\|_2\le\xi_k\|r\|_2,\quad 0\le\xi_k<1.
\]

For psi(z)=||F(z)||^2/2, its directional derivative is r^T J delta <= -(1-xi_k)||r||^2. Backtrack until the finite trial satisfies an Armijo decrease using this actual derivative. This checks the true unpreconditioned linear residual, not merely the Hessenberg estimate or a preconditioned norm. The approach follows [Eisenstat and Walker 1994, Algorithm GIN/Proposition 2.1](https://users.wpi.edu/~walker/Papers/global_inexact_newton,SIOPT_4,1994,393-422.pdf).

Avoid oversolving early Newton systems. A bounded residual-ratio forcing schedule, for example xi_k=clip(gamma*(||r_k||/||r_(k-1)||)^p, xi_min, xi_max) with p in (1,2], is a practical implementation choice inspired by [Eisenstat and Walker 1996, Choice 2 and safeguards](https://users.wpi.edu/~walker/Papers/forcing_terms,SISC_17,1996,16-32.pdf). A positive numerical floor sacrifices asymptotic superlinear convergence; report it as a finite-precision choice. Small fixed xi is sufficient for the first correctness slice.

Restarted GMRES uses Arnoldi plus the small least-squares problem, recomputing the true residual at restarts/termination. Detect happy breakdown, stagnation, nonfinite arithmetic and work exhaustion explicitly. [Saad and Schultz 1986, Sections 3.1-3.2/Algorithms 3-4](https://www.stat.uchicago.edu/~lekheng/courses/324/saad-schultz.pdf) provides the original construction. Double modified Gram-Schmidt is a reasonable small-prototype safeguard; no independent speed result is implied.

**Simpler safe fallback than a huge exponential Lipschitz bound.** Set delta=-r. Since skew cancels in a real quadratic form,

\[
\psi'(z)[-r]=-r^TJr
=-r^T(\mu I+Q^TDQ+L)r\le-\mu\|r\|^2<0.
\]

Therefore Armijo backtracking along -r is always a descent fallback under this fixed-z construction. It requires no global finite exponential Lipschitz constant. Residual sublevel sets are bounded by strong monotonicity; smoothness on the relevant compact set supports the ordinary exact-arithmetic globalization argument. Finite work limits still need explicit failure status. The apparently attractive direction -P^-1 r does not inherit this Euclidean-merit guarantee: P need not commute with J/S. A full J(0)^-1 d initialization equals the first Newton step, so do not pay for it twice; zero initialization or a cheap local P(0)^-1 d trial is sufficient.

## 4. Scaling, exponential arithmetic and stopping

Freeze anchor identities/weights and their fitting ancestry. Alpha=1/M controls anchor-count scale; training-only inverse baseline abundance is an eligible alternative to temper dominant genes. Record the exact rule: changing anchors or alpha changes the model. Duplicating an anchor while splitting its original weight should leave F unchanged. Bound descriptor/adaptor norms and maintain a positive mu floor; initialize drive near zero and baseline intercepts to lawful training-only count levels.

Use finite exponential means throughout; clipping eta inside F silently changes its equation and derivative. Reject overflowing trials, reduce the step, and fail if the initial coefficients or required outputs are nonfinite. The centered difference exp(beta+t)-exp(beta) loses relative precision near t=0. exp(beta)*expm1(t) repairs cancellation but can produce 0*infinity when beta is very negative and t very positive. A stable identity is

\[
\Delta\lambda=\exp(\max(\beta+t,\beta))\,t\,\varphi(|t|),
\quad \varphi(s)=(1-e^{-s})/s,\quad\varphi(0)=1.
\]

Use `-expm1(-s)` and a safe nonzero denominator before selecting phi(0); require the derivative at t=0 to equal exp(beta). The tempting `sign(t)*[-expm1(-abs(t))]` has an incorrect automatic derivative at zero. Inactive branches of `where` may still overflow; make both branches numerically finite. Ordinary float64 subtraction with explicit finite checks is an acceptable first implementation if the achieved residual supports its declared tolerance.

For a converged candidate, report the actual Euclidean/Frobenius residual and its stopping threshold, e.g. atol+rtol*||F(z0)||. If RMS residuals are displayed, multiply by sqrt(NK) before using the state bound ||z-z*||<=||r||/mu. A query log-mean bound is ||u_ig||*||r||/mu. Relative residual tolerance alone is not an output-error guarantee; numerical tolerance is not biological accuracy. State/work diagnostics must accompany any prediction produced at a cap.

## 5. Implicit backward and minimum behavior checks

At the accepted state, solve J^T v=g with g=partial_z loss. Then grad_theta loss=direct_gradient-(partial_theta F)^T v. Both current and baseline exp(beta) occurrences contribute. For a single anchor, partial_beta F=alpha*u*(lambda-lambda0); detaching lambda0 gives the wrong gradient even though the forward root looks correct. At d=0 and z=0, beta affects the output directly and its centered implicit-state derivative cancels. Autograd must also include Q in both the moment direction and its exponent.

Detach the numerical iterates/preconditioner work, re-evaluate F with the accepted z held fixed and original differentiable coefficients, and apply the negative adjoint VJP. Do not detach coefficient computation or add a spurious derivative through the solver/preconditioner. [DEQ 2019, Theorem 1 and Eq. 11](https://arxiv.org/abs/1909.01377) gives this established implicit differentiation route. A failed forward/adjoint solve cannot be silently reported as an exact implicit gradient. Since ||J^-1||,||J^-T||<=1/mu, adjoint residual e=J^T v-g implies adjoint error <=||e||/mu at the fixed state; forward-state error introduces additional gradient error.

Minimum checks for this small implementation slice:

1. **Analytic reductions:** zero drive gives exactly zero state and baseline output; zero anchors/edges/skew reduces to z=d/mu; zero skew matches a tiny independently solved convex system. A single scalar nonzero anchor also gives the exact equation mu*z+alpha*u*exp(beta)*(exp(u*z)-1)=d.
2. **Products/structure:** independently assemble a tiny J; compare JVP/J^T products; verify <a,Jb>=<J^T a,b>, S+S^T=0, and v^T Jv>=mu||v||^2. Include asymmetric skew blocks and nonuniform P so wrong transpose order fails.
3. **Solves:** compare matrix-free forward and adjoint solutions against dense tiny references; check true residuals, nonzero skew, restart, zero RHS, stagnation and a deliberately insufficient cap. Preconditioned/unpreconditioned versions must converge to the same root within their tolerances.
4. **Gradients:** float64 centered finite differences through independently re-solved roots for drive, Q, beta, positive edge weights, skew and mu; test both anchor and non-anchor output losses. Include zero-drive beta cancellation and nonzero-drive beta sensitivity. Use tolerances tighter than finite-difference truncation error and select probes away from positivity/saturation boundaries.
5. **Common state:** reordered/subset/duplicate gene queries decode identically from one cached state; anchors do not change with query list or observed training mask. Missing supervision remains a mask; true zero counts contribute to the native mean score.
6. **Numerical failure:** finite large offsets, cancellation at t=0, nonfinite initial coefficients and overflowing trials behave visibly. Failure/cap branches must not return a converged marker or an unchecked implicit gradient.

These are behavioral checks on constructed systems, not an effectiveness study. The later real-data discriminator compares the centered tied solver with the same-information direct count-query head and a generic monotone control, measuring patient/source-level native-mean accuracy and actual total forward/backward work.

## Source depth and acquisition record

Reused existing local primary caches: `work/skill_model_reset_20261014/research/mondeq.txt` Sections 3.3-3.5; `deq_v1.txt` Sections 3.1.2-3.1.3; official MON `mon.py` multiply/transposed multiply and `splitting.py` forward/backward; `work/coverage_expansion_20261014/root/fenchel_young.txt` Definition 1, Section 3.2/Proposition 3. These are selected mechanism reads, not complete scientific-core rereads or reproductions.

Fresh web work: 3 primary-location search queries; author-hosted Eisenstat-Walker 1994 Section 2 and 1996 Introduction/Choice 2/safeguards, and original Saad-Schultz 1986 Sections 3.1-3.2 selected text. A Rice report route returned 404; a Saad textbook route timed out; the author and university paper routes above succeeded. No new local PDF/source payload was saved. The web tool does not expose transferred byte counts, so exact network bytes are unavailable; no invented byte receipt or complete-body reading claim is made. Only this report was written; no code was copied from those sources.
