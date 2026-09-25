# C6 independent hub check: support, transport type, gauge and mean (v002)

2026-09-25. Scope: local analytical check supporting PLAN v4.2/C6. No external retrieval, outcomes, numerical program, simulation or experiment. These are researcher derivations, not literature-priority or biological claims. The method branch owns the actual candidate and nearest-source comparison.

Revision after Sol ultra review C6_SUPPORT_CHECK_v001.md: the original reviewed bytes are preserved as C6_SUPPORT_GAUGE_NOTE_v001.md. Sections 3-5 now explicitly separate smooth-lift derivatives from exact, possibly nondifferentiable area-overlap maps and require full nuisance parity in the Gaussian null control. The correction changes the modeling contract; no numerical result existed to rerun.

## 1. A scalar field and a density have different tangent errors

For a scalar concentration or intensity field f_g(s), a small pullback T_t(s)=s+t u(s)+O(t^2) gives d[f_g(T_t(s))]/dt at zero = grad(f_g) dot u. On a fixed region A,

`d/dt int_A f_g(T_t(s)) ds |0 = int_boundary(A) f_g u dot n - int_A f_g div(u)`.

Thus an arbitrary scalar-field deformation is not only antisymmetric boundary flux. Independent signed-edge exchange omits the interior divergence term unless an appropriate volume-preserving condition or another justified convention removes it. With the opposite pullback convention T_t inverse, both first-order signs reverse. Keeping orientation consistent matters more than choosing a preferred sign.

For a density pushed forward under the same physical motion, the Jacobian enters and the continuity derivative is `-div(f_g u)`. Its region integral is a boundary flux, with the expected opposite signs on a common boundary. Conserved mass therefore belongs to a stated density/transport model, not automatically to normalized or log-transformed ST expression. An image-space coordinate warp is not evidence of molecular transport.

A simple counterexample is the scalar step `f(s)=b+Delta*1{s>=0}` and rightward pullback `f(s-delta)` on the two fixed intervals [-L,0] and [0,L]. For `0<delta<L`, the left mean stays b and the right mean decreases by `Delta*delta/L`. Their integrated errors do not sum to zero. This ordinary shifting concentration boundary is not a pure conservative two-node edge innovation.

## 2. A finite-support model can be defined without inventing fine truth

If native atoms A_u carry predicted scalar values M_ug, a declared piecewise-constant lift and transform T induce

`W_vu(T)=|A_v intersect T^-1(A_u)|/|A_v|`, `F_vg(T)=sum_u W_vu(T) M_ug`.

Row sums are one only when the transformed support is covered by the registered domain/boundary rule. The model needs explicit padding, censoring or out-of-domain handling. Weighted column sums need not preserve total concentration mass under a general T. A density pushforward has a different Jacobian-weighted operator. An area-overlap model is a finite algorithmic assumption; observing native atoms does not identify the true sub-atom field. Alternatively a fixed smooth lift gives a differentiable model, but its interpolation and scale belong to every arm's information/cost contract.

The native support and assay transform remain part of the estimand. Applying W to log values defines weighted transformed values, generally different from taking the log after mixing raw counts. Neither rule can be silently substituted for the other. New report truth remains A_Q applied to the actual measured native values under the declared report transform.

## 3. Mean centering is not automatic

For a fixed sufficiently smooth lifted mean mu, a differentiable native observation map, and a deformation `u_xi=sum_k xi_k b_k`, the scalar-field expansion is

`F(xi)=F(0)+J xi+(1/2) H[xi,xi]+remainder`,

where native integration is included in J and H. Even when E(xi|X)=0, generally `E[F(xi)-F(0)|X]=(1/2) H:Cov(xi|X)+...`, not zero. Options include accepting an explicitly changed conditional mean, or centering by the full deformation expectation under the fitted law. Centering needs its integration cost and finite-numerical error counted. It must not quietly supply an unfair improved mean to one uncertainty arm. Additive zero-mean non-geometric noise does not remove the curvature shift by itself.

For a displacement linear in xi and a twice differentiable lifted field with Hessian operator norm at most K_g on the entire moved domain, the pointwise first-order remainder is bounded by `(K_g/2)||u_xi||^2`; an integrated absolute-weight support gives the corresponding weighted integral bound. Unbounded Gaussian coefficients do not guarantee that all moves stay inside that domain. A globally bounded Hessian, explicit boundary extension, valid bounded coefficients, or a probability tail term is needed. A flow parameterization introduces its own second-order motion term. Exact nonlinear inference avoids using a false tangent equality but does not resolve measurement identification.

These Taylor/Hessian statements do not automatically apply to the piecewise-constant overlap lift in Section 2. The Sol review gives three atoms [-1,0), [0,1), [1,2) with values 0,0,1 and destination [0,1). Translation T_delta(s)=s+delta yields F(delta)=max(delta,0) near zero. No two-sided derivative exists there; the classical almost-everywhere field gradient misses crossings. Symmetric displacement +/-h has a first-order mean shift h/2, not a Hessian contraction. An overlap implementation must use exact W(T), exact-law centering when needed, or justified directional/shape derivatives with interface contributions. Smooth interpolation is an alternative assumption whose scale and cost are shared with controls.

## 4. Only observable deformation directions are learnable

For the differentiable smooth-lift tangent map, `J_(v,g),k=int w_v(s) grad(mu_g(s)) dot b_k(s) ds`. Coefficients in null(J) produce no first-order native effect; nonlinear terms may still distinguish them. Flat fields, collinear gene gradients and redundant displacement bases can leave large first-order unobservable subspaces. Repeated query labels cannot add native observation information. A target query in the native row span cannot rescue exact native nonidentifiability; unmeasured fine truth would add an assumption. Do not assign the overlap construction's global rank/nullspace using its almost-everywhere field gradient.

An unrestricted independent non-geometric residual can absorb the deformation distribution entirely, so the latent mechanism is generally not identified just from the observable field law. Declaring a narrower residual class, orthogonalizing its tangent component, or imposing scale priors can make a working decomposition, but those are modeling choices and must be tested. Orthogonality is not a biological law: amplitude/state variation can overlap image-gradient directions. Report prediction need not recover a unique latent motion if the observable report law is identified.

## 5. Exact null control and the meaningful nonlinear question

If xi is conditionally Gaussian and `F(xi)-F(0)=J xi` exactly for a valid linear observation map, the deformation component is Gaussian with mean J E(xi) and covariance `J Cov(xi) J^T`. A tangent control matching J, mean and covariance has that same component. Complete-law identity also requires matching the non-geometric residual law and its dependence; a non-Gaussian residual remains non-Gaussian. Nonlinear F, a non-Gaussian shared latent law, or an actual fitting restriction is needed for a different predictive law under that matched control. Those differences may support an empirical representation question without a superiority theorem. Their originality must be checked against documented deformation/generative methods, and their benefit against parameter-, information- and resource-matched controls.

These checks narrow the proposed hypothesis; they do not establish that real histology errors are deformations, that a common displacement is novel, or that patient-level learning will improve.
