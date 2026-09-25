# C5 characteristic-function identity: algebra and domain check

Scope: independent, text-only check of the identity in `C5_ESTIMATOR_PROMPT.md` against the C1 observable boundary model. This does not design or assess the method branch's estimator. Checked 2026-09-25 UTC; no outcome arrays, network, experiment, scientific code, or Git operation were used.

## Conditional model and derivation

Fix the **full** allowed image/support context `x` and two observed native scalar components `R_i,R_j`. Write

`R_k = m_k(x) + W_k + sum_e l_{ke}(x) Xi_e + Eta_k`, for `k=i,j`,

where `W=(W_i,W_j)` is jointly Gaussian conditional on `x`, with arbitrary positive-semidefinite covariance `Sigma(x)` and mean absorbed into `m`; all `Xi_e` are mutually independent; and `Eta_i,Eta_j` are independent of each other. The Gaussian vector, edge innovations and node innovations are jointly independent conditional on `x`. The sufficient requirement is the corresponding characteristic-function factorization. Edge loadings include C1's signed incidence and program loading: `l_{ke}=C_{ke} g_{e,program}`. Centering is unnecessary because linear means disappear from the interaction difference.

Let `psi_e(u)=log E[exp(iu Xi_e)|x]`, with continuous logs normalized to zero at the origin. Conditional characteristic-function factorization gives

`log phi_x(s,t) = i(m_i s+m_j t) - (Sigma_ii s^2+2 Sigma_ij st+Sigma_jj t^2)/2 + sum_e psi_e(l_ie s+l_je t) + log phi_Eta_i(s)+log phi_Eta_j(t)`.

Therefore, with `D_x(s,t)=log phi_x(s,t)-log phi_x(s,0)-log phi_x(0,t)`, exactly

`D_x(s,t) = -Sigma_ij st + sum_e {psi_e(l_ie s+l_je t)-psi_e(l_ie s)-psi_e(l_je t)}`.

Independent node laws, their means, Gaussian marginal variances, and all edges loading only one of the two components cancel. Since the Gaussian cross term is homogeneous of degree two,

`K_x(s,t)=D_x(2s,2t)-4 D_x(s,t)`

removes **any conditional Gaussian cross covariance** `Sigma_ij(x)`. It does not remove a non-Gaussian shared factor or dependence between node/edge innovations. A marginally Gaussian `W` that is dependent on an edge or node term is insufficient for the displayed factorization.

For one edge with fixed signed loadings `l_i,l_j`, let `Xi=sum_{r=1}^N J_r`, `N~Poisson(lambda_x)`, and independent marks `J_r=+a` or `-a` with probability `1/2` each, where `a>0` is known and **lambda is the total event rate**. Then `psi(u)=lambda_x[cos(au)-1]`, so its contribution is precisely

`D_edge(s,t)=lambda_x h(s,t)`, where `h=cos(a(l_i s+l_j t))-cos(a l_i s)-cos(a l_j t)+1`,

`K_edge(s,t)=lambda_x [h(2s,2t)-4h(s,t)]`.

There is no missing minus sign. For C1's oriented same-program edge `l_i=-g,l_j=+g`, positive `s,t` give a **positive** leading quadratic term in `D_edge`, because the edge covariance is negative. At `s=t` and `g != 0`, the leading term in `K_edge` is **negative**: `-lambda_x (ag)^4 s^4`. Reversing the edge orientation changes both signed loadings, leaving this symmetric-mark formula unchanged. For general asymmetric marks orientation also requires a corresponding `Xi -> -Xi` relabeling.

Put `z=a l_i s`, `w=a l_j t`. Near zero,

`h(2s,2t)-4h(s,t) = zw{2z^2+3zw+2w^2+O((|z|+|w|)^4)}`.

The quadratic form in parentheses is positive for real `(z,w) != (0,0)`, so sufficiently small nonzero `z,w` give a nonzero population denominator with sign `zw`. The signal is fourth order and rapidly ill-conditioned as frequencies approach zero. `K` blends mixed cumulants of orders `(3,1)`, `(2,2)` and `(1,3)`; it is **not** simply C1's positive mixed `(2,2)` fourth cumulant.

## Operational domain and identification

- The log identity is local. Every joint and marginal characteristic function at `(s,t)`, `(2s,2t)` and their marginal arguments must be nonzero, with one continuous complex-log branch anchored by `log phi_x(0,0)=0` on a connected neighborhood containing those points. Such a neighborhood exists around zero for each valid conditional law because `phi_x(0,0)=1`. Arbitrary node distributions may have zeros farther away; crossing one or choosing unrelated principal-log branches invalidates the formula or inserts `2 pi i` artifacts.
- For a **single isolated edge**, known `a,l_i,l_j` and a frequency with `q=h(2s,2t)-4h(s,t) != 0`, the population equation identifies `lambda_x=K_x/q`. At `s=0`, `t=0`, a zero loading, or other zero of `q`, it does not. Near-origin nonzero `q` may still be too small for useful finite-patient estimation. Empirical characteristic functions are bounded before taking logs, but log/ratio estimates are noisy when characteristic magnitudes or `q` are small and have finite-sample bias. Choosing frequencies after seeing outcomes adds selection cost.
- With several independent edges loading both components, `K_x=sum_e lambda_e q_e` for known symmetric marks. A simple incidence graph has at most one edge directly connecting the two native nodes; parallel edges or overlapping observation/report loadings may give multiple terms. A single `(s,t)` then gives one equation, and identical edge response functions identify only summed intensities. Multiple frequencies identify separate parameters only when their response functions have sufficient rank. Correlated edges or other shared non-Gaussian terms invalidate the additive attribution.
- For symmetric **unknown** marks `J`, replace `cos(au)` by `E cos(Ju)` inside the compound-Poisson exponent. A single fourth-order contraction identifies only `lambda E[J^4]` times loadings, and a finite collection of `K` values does not generally separate intensity from mark law. A continuum of frequencies plus strong restrictions might identify the nonzero-jump Lévy measure; zero-size marks leave the nominal event rate unidentifiable. Do not infer known-size `lambda` from an unspecified mark distribution.
- The identity is conditional on the full `x`. Pooling heterogeneous contexts computes the characteristic function of a mixture, not the average conditional log identity. Explicit counterexample with **no edge**: let `V=V(X)>0` vary, and conditional on `X`, take independent `W_i,W_j~N(0,V)`. Each conditional `K_x=0`, but after pooling, `K(s,t)=3 Var(V)s^2t^2+O((|s|+|t|)^6)` near zero (when the needed moments exist). The pooled signal would falsely look like a non-Gaussian shared source. Conditional estimation therefore needs genuine patient-level replication/modeling at sufficiently informative `x`; spots or edge pairs within one patient are not independent patients. Conditioning only on a small edge descriptor is valid only if it preserves the required Gaussian/factorization assumptions.
- Even when known-mark `lambda_x` is identified, it determines only that edge innovation law. The **complete report law** also needs all relevant edge intensities/loadings, the Gaussian projected covariance, node-noise laws, conditional mean, their valid independence structure and the physical report operator. Unknown marks need their law as well. A target report law can be identifiable from native observations without uniquely identifying latent edge components; `lambda` alone does not supply it. Queries outside observed support remain assumption-driven.

## Exact C5 implication

The hub identity and sign are correct under the stated local factorization, log-domain, known-mark and fixed-context conditions. It is standard characteristic-function algebra and supplies a population nuisance cancellation, not an estimator innovation, finite-patient advantage, calibration guarantee or biological transport claim. The strongest fair comparator is an ordinary conditional empirical-characteristic-function/GMM or same-family likelihood estimator given **the same identity, native fields, context, frequencies, loadings, conditioning model and tuning rights**. C5 must show an actual fitting/inference difference or an empirical falsification under those controls; if both use the displayed `K` with the same objective and regularization, the distinction is absorbed.
