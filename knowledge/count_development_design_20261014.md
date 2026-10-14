# Training-only count prior and baseline-scaled response geometry

2026-10-14. Proposal for the first finite native-count development runner, not a final scientific mainline or a fitted result. Read current PLAN 5.62, native count contract, tissue-state revision 0.3, `model.py`, `solver.py` and `observation.py`. Source inspection included the ongoing addition of the independent softplus control. This agent wrote only this file; no real numeric arrays, fit, runtime installation, server job or new paper acquisition was performed. New primary search queries: **0/6**.

## Recommended first construction

Use one deterministic fitting-header panel, one patient/source-balanced log-count SVD prior, a native-count mean intercept, **fixed training-baseline inverse-abundance anchor weights**, and ridge Fisher whitening. Share the complete fitted prior and native mean score across direct, local-GNN, untied and tied controls. Root freezes the actual roles, panel size and finite training schedule before opening real numeric arrays.

Concrete small default, offered for that freeze: `G=256`, `K=8`, anchors = the entire fixed panel, exposure = 1, intercept floor `epsilon=1e-3` captured counts, anchor/loss abundance floor `c=1` captured count, Fisher ridge `delta=0.1`, and the existing `mu=1`. These constants are algorithm choices, not data-selected optima. There is no parameter grid in this proposal.

The central correction is not a new PCA or general equilibrium theorem. It removes an avoidable count-scale penalty from learning an existing observation-tied count operator. With current uniform anchors, an otherwise comparable high-count gene can make `J` large and the implicit drive gradient small before useful image response has been learned. At the inspected source, intercepts also start at zero. Training-only baseline initialization plus normalized curvature directly repairs those two features.

## 1. Panel and independent fitting roles

Let `P` be the fitting source groups and `S_p` their sections. Construct the candidate catalogue from the intersection of **fitting-role header identities only**, with literal source gene IDs. If a smaller panel is required, sort candidates by `(SHA256(UTF8(gene_id)), gene_id)` and retain the first `min(G, catalogue_size)`. This avoids selecting the panel by scored counts or alphabetic blocks. Serialize the resulting ordered identities before numeric reads. Held-out headers determine only availability masks, not panel membership or rank selection.

Every published stored zero remains an observed count. Missing row/gene joins remain unobserved. The first training-header intersection makes selected genes available on all retained training count rows; exclude entirely missing count rows from prior fitting while retaining their image nodes if the image graph needs them. Do not substitute zeros for those missing RNA rows. The target remains the published retained-catalogue, native-support captured mean in `native_count_contract_20261014.md`.

For section `s` of group `p`, with `n_ps` observed count rows, assign each such row weight

`a_psi = 1 / (|P| * |S_p| * n_ps)`.

These weights sum to one. They match equal group, equal section-within-group weighting. They prevent a dense section from determining the shared prior solely through its row count. They do not turn spots into independent patients. If the eventual training panel has cell-specific missingness rather than whole missing rows, the runner must implement a declared masked-prior fit; ordinary row-weighted SVD below cannot silently treat those cells as zero.

## 2. Native baseline and a modest learned gene prior

Compute the patient-balanced native mean and log-count center separately:

`r_g = sum_psi a_psi * Y_psig`,

`r0_g = max(r_g, epsilon)`,  `beta0_g = log(r0_g)`,

`ell_g = sum_psi a_psi * log(1 + Y_psig)`.

Initialize the trainable gene intercept to `beta0`. Initialize image-context intercept departures and image drive outputs to zero as in the current module. The count floor is initialization only: it is not added to observed counts, an observation offset, a permanent output floor or a pseudo-measurement. An all-training-zero gene stays in the panel; its finite intercept may subsequently decrease. Its gene-specific spatial response has no empirical prior support.

Create the weighted matrix

`X_psi,g = sqrt(a_psi) * (log(1 + Y_psig) - ell_g)`.

Use its first fixed `K` right singular vectors `V_K` to form raw descriptors `D = sqrt(G)*V_K`. Use a deterministic column-sign convention, e.g. the coefficient with greatest absolute value is positive, breaking ties by gene ID. Retain only singular directions above the fixed numerical-rank tolerance `machine_epsilon*max(n_rows,G)*sigma_max`, zero-padding unused coordinates up to `K`. A completely rank-zero prior should produce an explicit uninformative-prior status before fitting, not an arbitrary new panel search.

Cap each raw descriptor row norm at `B=2*sqrt(K)` by radial rescaling before the Fisher transform. This deterministic bound controls rare highly concentrated loading rows without making every weak row unit length. It is a regularization choice. The SVD is a compact **gene descriptor prior** shared by all families, not the supervised target, a fitted Poisson factor model, biological program truth or a test-patient RNA encoder. The final score continues to use `Y`, not `X` or log counts. This distinction avoids inheriting a transformed-mean estimand from the convenience prior.

The fixed basis can miss useful molecular variation and can encode source/capture variation present in fitting data. Shared ancestry permits a fair first discriminator; it does not establish a source-invariant biological factorization. The existing small learned gene adapter can revise these descriptors, identically across families.

## 3. Fixed inverse-baseline weights and ridge Fisher coordinates

For each gene set

`w_g = 1 / max(r_g, c)`,  `alpha_g = w_g / M`,  `M=|anchors|`.

Keep these constants frozen after fitting-role prior construction. For the first run `anchors=panel`, so `M=G`. The floor prevents extremely rare genes acquiring arbitrarily large inverse weights. Inverse abundance is a prior scaling choice, not a query count or target-patient library offset.

Using the bounded raw descriptor matrix `D`, form the small `K x K` initial anchor curvature

`C_raw = D_A^T diag(alpha_A * r0_A) D_A`.

Compute `W=(C_raw + delta*I)^(-1/2)` by a symmetric eigendecomposition, and freeze

`Q0 = D W`,

`C_star = Q0_A^T diag(alpha_A * r0_A) Q0_A`.

Because `W` is a function of `C_raw`, the eigenvalues of `C_star` are exactly `t/(t+delta)` for the nonnegative eigenvalues `t` of `C_raw`; consequently `0 <= C_star <= I`. The inverse transform is bounded by `1/sqrt(delta)`, including rank-deficient directions. With the raw row cap, every initial decoded loading norm is at most `B/sqrt(delta)`.

At zero drive, initial beta `log(r0)` and zero adapter, the tied Jacobian is

`J0 = mu*I + C_star + L_H + S_H`.

Its symmetric part lies between `mu*I` and `(mu+1+||L_H||)*I`. Count abundance no longer inserts an arbitrarily large initial curvature scale. Skew still affects singular values/nonnormality; the existing true-residual GMRES and adjoint checks remain necessary. As intercepts, loadings and image context learn, this **initial** spectral bound is not a global bound on all trained states. Continue rebuilding the actual local count-curvature preconditioner.

This transformation and `alpha` change the regularized state geometry and therefore can change the fitted predictor. They are not merely a faster solve of the old uniform-alpha equation. In contrast, the solver's Cholesky preconditioner changes only numerical coordinates for a fixed equation. Keep these two roles distinct.

## 4. A calibrated drive and matching controls

Let `d_theta(H)` denote the existing affine drive, with direct readout `z_direct=d_theta(H)/mu`. Freeze the small matrix

`T = I + C_star/mu`.

Recommended tied equation:

`F_H(z) = mu*z + Q_theta^T[alpha*(exp(beta_theta(H)+Q_theta*z)-exp(beta_theta(H)))] + L_H*z + S_H*z - T*d_theta(H) = 0`.

Decode every requested gene by the same `lambda_ig=exp(beta_ig(H)+q_g^T z_i)`. Gene queries do not change the anchor set or state definition. All coefficients are fixed with respect to the solved `z`.

With zero edges/skew at initialization, `J0=mu*I+C_star=mu*T`, and therefore

`partial z_tied / partial d = J0^(-1) T = I/mu = partial z_direct / partial d`.

This eliminates a purely local initial sensitivity mismatch. With spatial edges active, their attenuation is retained as an intended spatial effect; the identity does not apply unchanged. Since `T` is fixed and invertible, composing it with an unrestricted affine drive is a parameterization/optimization change of that drive family, not an expanded affine function class. Its benefit must come from the finite learning procedure. No extra large inverse or solve is needed.

The explicit local GNN uses the same `Q0`, beta initialization, graph, H-only context and proper count target; its state is produced explicitly. Direct/MLP controls use the same decoder/prior. The untied softplus control can start with directions `R0=2*Q0_A`, independent potential offsets zero, and potential weights `v_g=alpha_g*r0_g`. Its centered nonlinear term is

`R^T[v*(sigmoid(Rz+a)-sigmoid(a))]`.

At initialization its local curvature is `R0^T diag(v/4) R0 = C_star`. Give it the same `T*d` forcing and the same graph/skew setup as the tied family, then allow its directions/offsets to learn independently from the output decoder. This matches the starting curvature while preserving the substantive difference: the tied operator uses its actual decoded count means, while the generic potential does not. It requires no additional fitted data or search opportunity.

The inspected `model.py` currently initializes this control with `2*descriptors` and uniform potential weights; after introducing inverse-baseline scaling that alone would cease to match `C_star`. Explicitly changing its weights is preferable to claiming matched conditioning without checking it.

## 5. Outer score, mean target and exact backward implications

Recommended common training score uses the **same frozen positive** `w_g`:

`L = mean_groups mean_sections { sum_observed w_g*(lambda_ig-Y_ig*eta_ig) / sum_observed w_g }`.

The current `native_count_score(..., gene_weights=...)` already accepts this contract. No scored count is used in the per-observation weight. Conditional on the fitted constants and lawful H, the expected derivative with respect to a free gene log mean is proportional to `w_g*(lambda_g-E[Y_g|H])`. Thus each unrestricted coordinate still targets the native conditional mean. Overdispersion does not invalidate this mean-score identity. Missingness/retained-source selection still has the limits already recorded in the native observation contract.

The score is a weighted proper mean score, not evidence that the joint data are independent Poisson. Fixed gene weighting changes the finite-capacity/regularized projection and the balance of high- versus low-count errors. A gain under this score cannot be labeled a gain in every unweighted count metric. Apply it to all controls and declare the evaluation summary in the one run contract. If root has already frozen an unweighted endpoint, preserve that endpoint; this design does not authorize changing it after observing outcomes.

Let `lambda0=exp(beta)`, `t=Qz` and `J=partial_z F`. At the converged state, solve `J^T v = partial_z L`. With fixed `T`, the drive derivative is `T^T v`, and the parameter gradient is still

`grad_theta L = direct_grad_theta L - (partial_theta F)^T v`.

For a scalar anchor beta perturbation, the count-moment contribution is `alpha_g*q_g*(lambda_g-lambda0_g)`, not `alpha_g*q_g*lambda_g`. Both beta occurrences must remain differentiable. It vanishes at `z=0`, leaving the ordinary direct intercept gradient. For a loading perturbation `dq_g`, its fixed-state contribution is

`alpha_g * { dq_g*(lambda_g-lambda0_g) + q_g*lambda_g*(z^T dq_g) }`.

Thus the direction and exponent appearances both participate. Frozen `r`, `alpha`, `W`, `C_star` and `T` are fitted preprocessing constants; no differentiable SVD is required. Adapted `Q_theta` remains differentiable. Do not detach current decoder coefficients to emulate a prior constant.

In particular, **do not silently set `alpha_ig(H)=exp(-beta_ig(H))/M`** during training. With that rule the centered response simplifies exactly to `Q^T[exp(Qz)-1]/M`, cancelling beta from the state equation. If the inverse is differentiated correctly, the implicit beta derivative cancels too; if the inverse is recomputed but detached, the returned derivative does not match the forward function. The fixed training-baseline rule avoids both problems and retains observation-scale dependence as beta departs from initialization.

Internal inverse-baseline scaling and outer score weighting serve distinct purposes. The former removes high-abundance curvature suppression in the state/adjoint; the latter changes the empirical risk balance. Record both. Neither reveals the unknown target capture realization: H-only prediction estimates its conditional mean.

## 6. Finite implementation frontier

Root can make the single frozen run concrete with this sequence: roles/header panel -> training-only numeric prior -> save mean/weights/SVD transform/identities and fit groups -> initialize all controls from the same fitted prior -> finite common schedule -> persist predictions before scored summaries. Store fitted arrays in the established ignored run location, with a small provenance/hash record. This note authorizes no extra outcome-driven panel/rank/weight grid.

The changed mathematics adds only a few direct invariants to the existing behavior checks: initial `C_star <= I`; zero-drive native baseline; local no-edge initial direct/tied drive derivatives match; and the untied initial curvature matches `C_star`. Those are implementation checks, not scientific validation or a new study gate. The first real discriminator remains the one finite comparison root freezes, including actual total work. A tied gain must be compared to the shared-prior explicit and untied routes; an expensive solve must earn its cost.

## Sources and read depth

This construction reuses local primary caches and source-linked project derivations. No new full-core read or literature-completeness claim is made.

- Chiquet, Mariadassou and Robin, [Variational inference for probabilistic Poisson PCA](https://arxiv.org/abs/1703.06633), arXiv v5 / Annals of Applied Statistics 2018. Re-read cached `work/method_first_math_20261012/reference/plnpca_p05.txt`, `p06`, `p07` and `p13`: natural-parameter factorization, rotation ambiguity and Poisson-lognormal marginal moments. This supports keeping count means, latent log parameters and convenience priors distinct; the present SVD is not their variational estimator. Original acquisition identity is `MFREF_PLN` in `literature/method_first_math_20261012/reference_sources.jsonl`.
- Collins, Dasgupta and Schapire, [A Generalization of Principal Components Analysis to the Exponential Family](https://proceedings.neurips.cc/paper_files/paper/2001/file/f410588e48dc83f2822a880a68f78923-Paper.pdf), NIPS 2001. Cached `efpca_p02.txt`/`p03.txt`: selected conceptual natural-parameter/mean distinction; equations are font-garbled and were not treated as newly verified exact formulae. Original identity `MFREF_EFPCA` in the same registry.
- Blondel, Martins and Niculae, [Learning with Fenchel-Young Losses](https://jmlr.org/papers/v21/19-021.html), JMLR 2020. Cached `work/coverage_expansion_20261014/root/fenchel_young.txt`, selected regularized-prediction/convex-conjugate discussion. The zero-skew operator's convex ancestry is established; reciprocal-baseline weighting and ridge whitening above are project algorithm choices and elementary deductions.
- `knowledge/count_solver_construction_20261014.md` Sections 1/4/5: centered potential, lawful inverse-baseline option, fixed-equation preconditioning and correct beta/loading VJPs. Source pins and selected theory depth remain in `literature/count_construction_20261014/solver_sources.jsonl`.

Final inspected source snapshots during this note: `src/virtualst/model.py` SHA-256 `a92598d376494c8579556630d12c01d5695c6988c228f358d394225230cf5c0a`; `solver.py` `9d1ec8f46a09e6fa5257d4460291998a2586ee76802ea08d5ac45ab19f98cf63`. Root was concurrently implementing; these identify what was inspected, not an assertion that the files remain unchanged.
