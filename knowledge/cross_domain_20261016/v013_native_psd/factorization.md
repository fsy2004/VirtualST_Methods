# PSD lifting versus factor optimization: bounded original-theory intake

D239; 2026-10-18; LITV003 disjoint factorization scope. Status: **COMPLETE_STOPPED** after the final hashes in `factorization_sources.jsonl`. This is a mathematical source translation, with no implementation, fit, data inspection or efficacy claim. Root owns the new construction, solver and integration.

## Original identity and exact reading boundary

M. Journée, F. Bach, P.-A. Absil and R. Sepulchre, **Low-Rank Optimization on the Cone of Positive Semidefinite Matrices**, *SIAM Journal on Optimization* 20(5), 2327–2351 (2010), [DOI 10.1137/080731359](https://doi.org/10.1137/080731359). The [author-hosted journal PDF](https://www.di.ens.fr/~fbach/journee2010_sdp.pdf), linked from [Bach's publication list](https://www.di.ens.fr/~fbach/), has the journal pagination and DOI. [SIAM metadata](https://epubs.siam.org/doi/10.1137/080731359) records online publication on 28 May 2010. [arXiv:0807.4423v1](https://arxiv.org/abs/0807.4423) is the 28 July 2008 preprint, titled **Low-rank optimization for semidefinite convex problems**; only its version metadata was checked here. It is one lineage, not a second focal paper or the journal text.

Read journal pp.2327–2335 (PDF pp.1–9), especially all §3. Visually checked PDF pp.1–2 and 4–9 against extracted text. Later geometry proofs, numerical applications and author code were not audited. Original source statements are confined to the following ledger; the task equations below are independent deductions.

| Original locator | Source object and qualification |
|---|---|
| p.2327 Eq.(1); p.2328 Eqs.(3–4), Assumptions 1–2 | Minimize smooth `f(X)` over `X⪰0`, with `tr(A_i X)=b_i`; substituting `X=YYᵀ`, `Y∈R^{n×p}`, gives a nonconvex problem. The algorithm exploits a low-rank solution and either one equality or pairwise `A_i A_j=0`. |
| p.2330 Eqs.(5–6); p.2331 Thm.4, Eqs.(7–8) | PSD KKT needs `S=∇f(X)−Σλ_i A_i⪰0`, `SX=0`, and primal feasibility. Factor first order gives only `SY=0`. A verified KKT tuple certifies global optimality when `f` is convex. Nonzero `b_i` supports the stated multiplier uniqueness/necessity conditions. |
| p.2332 Thm.7, Cor.8 | A rank-deficient **local minimizer**, using second-order conditions, yields PSD KKT. Square-factor local minima also do so. First-order criticality alone is insufficient. |
| pp.2332–2335 §3.3, Algorithm 1, §4 | Rank expansion, a dual minimum-eigenvalue check and a negative-curvature escape accompany local factor solving. Quadratic convergence is local, toward nondegenerate minima with the specified trust-region inner conditions. |

## Native positive-quadratic target: independent algebra

Let `z_j(θ)=[1;h_j(θ)]∈R^d` be H&E-derived atom features, `a_ij≥0` the fixed declared native-support weights, and `m_i=Σ_j a_ij>0`. For each gene define

\[
\lambda_{jg}=\epsilon_g+z_j^TQ_gz_j,\quad Q_g\succeq0,
\qquad
S_i(\theta)=\sum_j a_{ij}z_jz_j^T,
\]
\[
\mu_{ig}=\sum_j a_{ij}\lambda_{jg}
=\epsilon_gm_i+\langle S_i,Q_g\rangle.
\]

Here `ε_g≥0` is fixed. A positive floor and nonempty support give strictly positive means; `ε_g=0` gives nonnegative means. Row-normalized `a` defines an average; exposure/integration weights define the corresponding sum. These units cannot be interchanged silently. No physical fine-resolution interpretation follows from the algebra.

`S_i` is the **exact second-moment support statistic for fixed features**. With `s_i=Σ_j a_ij z_j` and `z̄_i=s_i/m_i`,

\[
S_i=m_i\bar z_i\bar z_i^T+
\sum_j a_{ij}(z_j-\bar z_i)(z_j-\bar z_i)^T.
\]

Thus applying a quadratic to a pooled feature discards the second term. Caching `S_i` changes no predictions in this fixed-feature head; changing `θ` invalidates that cache. Keeping all `S_i` also has `O(Nd²)` storage cost unless streamed or otherwise represented exactly.

For fixed features, target values and nonnegative mask/weights `ω_ig`, let `W_g=Σ_iω_ig>0`. The per-gene head

\[
\min_{Q_g\succeq0}F_g(Q_g)
=\frac1{2W_g}\sum_i\omega_{ig}
(\epsilon_gm_i+\langle S_i,Q_g\rangle-y_{ig})^2
+\tau_g\operatorname{tr}Q_g+\frac{\rho_g}{2}\|Q_g\|_F^2,
\quad\tau_g,\rho_g\ge0
\]

is convex; it is strongly convex in `Q_g` if `ρ_g>0`. Its gradient is

\[
G_g=\frac1{W_g}\sum_i\omega_{ig}(\mu_{ig}-y_{ig})S_i
+\tau_gI+\rho_gQ_g.
\]

This proves a conditional head property. It establishes neither generalization nor optimal image representation. Learned features, learned support, or jointly fitted multiplicative reference gates generally restore nonconvexity. A feature-gradient route still needs to differentiate `S_i(θ)`; the atom derivative is `∂(zᵀQ_gz)/∂z=2Q_gz`.

## What factorization preserves and changes: independent deductions

For unrestricted `V_g∈R^{d×r}`, `Q_g=V_gV_gᵀ` represents exactly the PSD matrices of rank at most `r`. At `r=d` the represented set is the entire PSD cone, including its boundary. **Requiring invertible square `V_g` instead excludes singular PSD matrices**; the full-rank quotient manifold used for smooth geometry must not be confused with the closed PSD feasible set. At `r<d`, the coefficient class is restricted and the attainable prediction class can shrink; a particular finite measurement map could hide some coefficient differences.

The penalties must also match:

\[
\operatorname{tr}(VV^T)=\|V\|_F^2,
\qquad
\|VV^T\|_F^2
=\operatorname{tr}[(V^TV)^2]=\sum_k\sigma_k(V)^4.
\]

Consequently `τ tr Q` maps to factor ridge `τ||V||²_F`; `(ρ/2)||Q||²_F` maps to a quartic factor penalty, **not** `(ρ/2)||V||²_F`. Generic factor weight decay does not implement both matrix penalties. A matched factor comparator must use `F(VVᵀ)` literally.

PSD does not mean elementwise nonnegative: `Q=[[1,−1],[−1,1]]⪰0` gives `(z_1−z_2)²≥0`. Signed off-diagonal coefficients and signed cross terms are allowed while the complete intensity remains nonnegative. Imposing `Q_ab≥0` or nonnegative factors would introduce an additional restriction.

Let `F` be the smooth convex pure-cone objective, `Q=VVᵀ` and `G=∇F(Q)`. The chain rule gives `∇_V F(VVᵀ)=2GV`. Factor stationarity only tests directions transmitted by `V`.

* **Zero trap:** `F(q)=(q−1)²/2`, `q≥0`, becomes `g(v)=(v²−1)²/2`. At `v=0`, `g′=0` although `F′(0)=−1`; `g″(0)=−2`. Deterministic first-order factor descent started exactly there stays there. The corresponding cone objective has a feasible descent direction.
* **Rank restriction:** `F(Q)=||Q−I_2||²_F/2`. With one factor column, any unit-length `V` is a restricted global minimizer, with objective `1/2`; unrestricted `Q=I_2` has objective zero. At `V=(1,0)ᵀ`, `G=diag(0,−1)` and `GV=0`, while the PSD dual test fails.
* **Correct rank-deficient statement:** at a second-order stationary factor with a nonzero `a` satisfying `Va=0`, choose `Δ=uaᵀ`. Then `VΔᵀ+ΔVᵀ=0` and
  \[
  D^2(F\circ VV^T)[\Delta,\Delta]
  =2\|a\|^2u^TGu\ge0\quad\forall u.
  \]
  Hence `G⪰0`; together with `GV=0`, this gives `GQ=0`, the pure-cone KKT certificate. This argument needs second-order stationarity, not merely rank deficiency. For square full-rank stationary `V`, `GV=0` forces `G=0`; square rank-deficient local minima use the preceding argument. None of this says every factor stationary point is global or that an arbitrary optimizer reaches a qualifying point.

## Finite receipt versus stationarity

For this fixed-feature pure-cone head, exact `Q⪰0`, `G⪰0`, and `⟨G,Q⟩=0` certify a global minimum by convexity. A small `||GV||` alone cannot supply this certificate: it is identically zero at the zero trap.

Approximate eigenvalue/feasibility/complementarity tolerances must be reported with the actual objective and normalization. A dual tolerance alone is not an objective-gap guarantee on an unbounded cone. Independently, if a feasible returned `Q` has `G⪰−δI` and a known minimizer bound `tr Q*≤R`, convexity yields

\[
F(Q)-F(Q^*)\le\langle G,Q\rangle+\delta R.
\]

For the nonnegative-loss/penalty objective above, positive `τ` supplies `R≤F(0)/τ`; positive `ρ` supplies `R≤√d √(2F(0)/ρ)`. Without such a bound or another valid residual-to-gap argument, call the finite receipt an approximate KKT diagnostic. Numerical eigenvalue error and imperfect primal feasibility need their own allowances; this note does not certify a solver run.

The paper's rank-expansion/descent mechanism, quotient trust-region convergence and local quadratic rate do not transfer automatically to a projected matrix solver, first-order factor training, approximate profiling, adaptive features or an end-to-end H&E learner. A frozen-head optimum can distinguish conditional optimization error from representation limits; it cannot establish absent H&E signal, patient transfer, raw-MSE efficacy or a new biological resolution. No FISTA construction or profiling theorem is claimed here.

## Acquisition, QA and stop boundary

Only one 633,486-byte paper PDF was acquired, into ignored `work/cross_domain_literature_20261016/v013_native_psd/factor/`, with its full layout-text extraction and eight QA PNGs. PDF SHA256: `650faf1782a53ec70d784e38851f91a16d9b54ac71aefd0305379e9a93cadf60`. `pdftotext` loses several mathematical glyphs; visual checking resolved PSD signs, transpose placement, the factor 1/2 in Lemma 6, and the rank-deficient qualification. Poppler reported Symbol/ArialUnicode font warnings; the inspected equations were legible. The PDF displays SIAM copyright; author-host availability is not a redistribution license. PDF/full text/renders stay ignored; no author code was downloaded or executed. No child agents, scientific processes, server work or installation were started. All assigned writers and helper processes are stopped after the final two-file pin receipt; hub integration remains separate.
