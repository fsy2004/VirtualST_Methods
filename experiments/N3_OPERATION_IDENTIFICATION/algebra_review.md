# Independent operation algebra and direct-control review

2026-09-25. D048 entry; reviewer accepted as `gpt-6-astra`, effort `ultra`, according to the parent's spawn-tool receipt. Source hashes, exact factors, all subset witnesses and resource records are in `algebra_review.json`.

**Decision: stop this attempted covariance mechanism.** The registered operation identifies off-diagonal dependence mathematically: its joint score is `2` or `4/3` at identical margins, query marginal scales and physical cost. A capable direct QP/CRC already computes the entire effect. No unmet method component or empirical benefit is established. The singleton null has score `1` under both geometries.

## Fixed operation and information contract

Retain the single operation selected in `registration.json` before the illustrative calculation: a fixed report of three positive proliferation-program contrasts between three H&E-defined tumor sectors and one common adjacent non-tumor reference. Its intended use is descriptive regional molecular heterogeneity. The precise program, three-sector rule and reference design remain proposed; parent-owned primary-source work determines the biological support. This calculation cannot establish a cell state, tumor-intrinsic proliferation, a causal mechanism or clinical utility. Tumor-versus-reference positivity alone also does not establish between-sector heterogeneity.

Let `R0` be the reference and `R1,R2,R3` be disjoint, equal-cost physical supports. Define a regional program score as a fixed linear weighted average of fixed-preprocessed molecular measurements. Program weights, normalization, support aggregation, thresholds and the morphology-only region rule must be fixed without evaluation RNA. Any fitted step belongs inside its declared training role. At deployment the predictor and H&E-defined regions can supply predicted scores; target-patient RNA cannot define the program or regions. The molecular estimand must name its assay and preprocessing; measured ST remains a noisy reference.

Write regional scores as `theta=(theta0,theta1,theta2,theta3)` and queries as `Delta=A theta`, where row `j` of `A` is `e_j-e_0`. A positive claim requires predicted `Delta_j>tau_j`; in the construction all three positive margins are `m_j=predicted Delta_j-tau_j=1`. For regional error `r=true theta-predicted theta=L xi`, the failure event is `B_j xi>=1`, with `B=-A L`. Equality counts as failure. Thus sign conventions match the existing original-field compiler and exact oracle.

The report family is `{empty,{1,2,3}}`, weights are all `1`, and `eta=1/3` is exact. The strict error-weight condition is `number failed>1`, so two failures are necessary and sufficient for a bad nonempty report. The union support cost is four units, counting the reference once. The singleton marginal null restricts the same construction to `{empty,{1}}`; its actual union cost is two units. Costs match across the two geometries within each system. No gain is inferred by comparing the null with the joint report.

## Original-field realization, with no discarded covariance

Both variants have unit variance at every regional score and every query. Let

```
L0 = [[1/2,1/2,1/2,1/2],
      [1,0,0,0],
      [0,1,0,0],
      [0,0,1,0]].
```

Then `Sigma0=L0 L0^T` has diagonal `1`, reference-sector covariance `1/2` and distinct-sector covariance `0`. It is positive definite, with determinant `1/4`; `A Sigma0 A^T=I3`.

For the correlated variant, use four regional rows with two common latent columns of loading `1/2` and two private columns of loading `1/2` per region. This explicit rational `4x10` factor `L1`, saved in JSON, gives `Sigma1=(I4+11^T)/2`: diagonal `1`, off-diagonal `1/2`, determinant `5/16`, and full regional rank four. Its query Gram is `K1=(I3+11^T)/2`, with diagonal `1` and off-diagonal `1/2`. These are possible covariance geometries, not estimates from patients; the factor construction does not assert independent or Gaussian biological errors.

All factors and regional covariance directions remain in the primal problems. For any full-row-rank `B`, the exact identity

`min ||xi||^2 subject to B xi=x = x^T (B B^T)^(-1) x`

follows by decomposing `xi=B^T K^(-1)x+z`, with `Bz=0`; the energy is `x^T K^(-1)x+||z||^2`. Removing `z` from the *optimizer* is exact because it cannot change a query, and does not replace or diagonalize the original covariance. A complete expression-field implementation would have to propagate its actual covariance through the fixed program/region operator. The example provides no permission to erase residual correlations or declare a low-rank learned field sufficient.

## Exact score and witness check

For any attacked subset of size `s`, an equicorrelation Gram with off-diagonal `rho` has the nonnegative dual witness

`lambda = 1_s/[1+(s-1)rho]`, `xi=B_E^T lambda`.

It satisfies `B_E xi=1_s`. Its primal energy and dual lower bound agree exactly:

`I(E)=||xi||^2=2 1_s^T lambda-||B_E^T lambda||^2=s/[1+(s-1)rho]`.

The three minimal bad subsets are the pairs. Adding a constraint cannot reduce the energy, so `J=2/(1+rho)`: `2` at `rho=0` and `4/3` at `rho=1/2`. Every singleton instead has `J=1`. The JSON records the seven nonempty-subset witnesses in each geometry, including all triples; these are checks within the two registered systems, not added examples or a parameter search.

For attacked pair `{1,2}`, the original regional error witnesses are `(1,0,0,1)` under `Sigma0` and `(2/3,-1/3,-1/3,0)` under `Sigma1`. Both produce failures at equality for sectors 1 and 2. Their respective energies are `2` and `4/3`. A sufficiently large common score offset preserves these contrast witnesses if a nonnegative untransformed representation is needed; no observed molecular values were used.

## Calibration, release and direct absorption

With only the fixed triple report, `T_F=J` when at least two observed claims fail, and `T_F=0` otherwise. For the singleton null, `T_F=1` if its claim fails, and `0` otherwise. These expressions concern the complete predefined report family; attacks in `J` must not be restricted to the observed error subset. All eight symbolic error masks are retained in the receipt. No patient outcomes or calibration sample were generated or read.

Recompute patient-level `T_F` and the quantile `q` independently for each geometry. For exact scores and finite `q`, release a nonempty report only when `J>q`; equality abstains. Empty reports carry zero utility and are not nonempty releases. Infinite `q` prevents a nonempty release. Under the existing split-quantile convention, rank `ceil((n+1)(1-alpha))>n` gives infinity. Independent patient identities, exchangeability and a valid frozen information split remain required; no finite coverage or useful calibration threshold is established here.

The homogeneous construction supplies an additional caution without another system: if it applies to every calibration and deployment patient with the same observed masks, then `T1=(2/3)T0`, `J1=(2/3)J0`, and the same order-statistic calibration gives `q1=(2/3)q0` (with infinity retained). The calibrated release decisions therefore coincide even though the scores differ. This is a conditional algebraic fact, not patient validation.

Give direct QP/CRC the identical predictor, full geometry, program, query/report family, weights, patient roles, calibration rule, cost, utility, precision, certificate access, caching and tuning opportunity. It solves the identical constraints and therefore obtains identical `I`, `J`, `T`, `q`, releases and feasible utility optimum. Covariance propagation, exact QP/KKT computation, conformal ranking and generic optimization already realize this operation. No extra assumption or statistical/optimization limitation has been demonstrated. Stop under D048's direct-absorption rule; do not replace the operation, restart B12, expand the empirical family or invoke a server on this evidence.

## Execution limits

The audit used one operation and its two registered exact systems, standard-library rational arithmetic, no fitting, no new real outcomes, no browser calls and no server. The measured arithmetic `process_time_ns` delta was `0` on this platform; this is timer resolution, not a claim of zero work or a speed result. One initial stdin script failed at parsing before arithmetic or file creation; its exact failed line and correction are preserved in JSON. Relevant source hashes were saved, and only the two assigned review files were created. The review is mathematical and contract-level evidence only.
