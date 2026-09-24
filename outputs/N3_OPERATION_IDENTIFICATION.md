# N3 operation-identification result

The registered operation can distinguish dependence in a mathematical example while keeping point margins, all regional/query marginal variances and physical support unchanged. The same effect is computed exactly by the strong direct QP/CRC control. **The unmet-component gate fails; close this covariance mechanism entry.** This is an identification/absorption result, not an empirical advantage or a new method.

## Operation chosen before illustrative scores

The registration fixes one report: three signed contrasts of a prespecified proliferation-related molecular program in three H&E-defined tumor sectors versus one common adjacent non-tumor reference. Its proposed use is to describe regional molecular heterogeneity. No tissue was selected, new RNA inspected or predictions recomputed in this entry.

There is a general scientific basis for within-tumor molecular comparisons: the ST-Net authors report spatial gene-expression variation within morphologically annotated tumor regions and discuss spatial biomarker screening. That author claim is not an independent reproduction here. [ST-Net, author-hosted journal-layout PDF, pp. 1-2 and 6](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf).

The particular proliferation program, three-sector sampling design and benign-reference suitability remain proposed. OncoMaps and the Wu breast atlas surfaced in search, but their direct publisher/PubMed reads failed. Specific program weights, annotation protocol, physical scale and empirical utility therefore remain unvalidated. This contract is not ready to launch on patients. The source audit preserves two searches and all six primary-read attempts, including failures; recent STimage/Coladan/program-space-diffusion hits are discovery leads, not a verified novelty boundary.

Let `a` be a fixed gene-weight vector and let `z_r` be the mean of its training-defined standardized expression score over the measured support of region `r`. Learned transformations and program weights must be frozen outside evaluation patients. For sectors `j=1,2,3`, define `Delta_j=z_j-z_0`; the prediction uses the same linear aggregation of an H&E-only predictor. Regions and reference are determined from H&E/annotations without target RNA. This is a bulk regional molecular score, not inferred proliferation rate, a cell-state truth or a causal effect.

For fixed positive `tau`, issue direction `d_j=sign(Delta_hat_j)` only when `abs(Delta_hat_j)>tau`. The family is `{empty, S={1,2,3}}`: emit the complete three-contrast report only if all three claims are eligible and the joint release rule passes. Otherwise abstain. Claim failure includes ties: `d_j*Delta_j<=tau`. Unit weights and `eta=1/3` make the full report bad when at least two claims fail. A non-bad report allows at most one wrong claim; it does not identify which claims are correct or establish a whole-tumor state. Three positive tumor-versus-reference contrasts also do not establish differences among the three sectors.

The four disjoint physical supports each cost `c`; the full report's union cost is `4c`, counting the common reference once. The same supports and cap apply to both geometries. This is a defined support cost, not demonstrated assay savings. The singleton null below has union cost `2c`; it is only a mathematical restriction, not a competing biological operation or a cost-gain comparison.

## Exact identification and marginal null

Write `A` with rows `e_j-e_0`, so query error covariance is `K=A Sigma A^T`. Keep all four regional marginal variances equal to one. In `Sigma_0`, reference-to-sector covariance is `1/2` and distinct-sector covariance is zero. In `Sigma_1`, every off-diagonal covariance is `1/2`. Both are positive definite and retain all four regional error directions. They produce respectively `K_0=I_3` and `K_1=(I_3+11^T)/2`; all query marginal variances are also one.

Use the same directions `d=(1,1,1)` and positive margins `m=(1,1,1)`. With regional residual `r=observed-predicted`, the attack coordinate is `v=-diag(d) A r`; in general its Gram is `diag(d) K diag(d)`, equal to `K` here. For an attacked subset `E`, minimize `v^T K^{-1}v` subject to `v_i>=1` for `i in E`. The report score minimizes this cost over subsets with at least two claims.

| Registered check | Uncorrelated query errors | Off-diagonal query covariance 1/2 |
|---|---:|---:|
| Full three-claim report `J` | `2` | `4/3` |
| Singleton marginal null `J` | `1` | `1` |
| Full report support cost | `4c` | `4c` |

For a representative pair, the optimal query perturbations are `(1,1,0)` and `(1,1,2/3)`; dual multipliers on the attacked pair are `(1,1)` and `(2/3,2/3)`. They give equal primal/dual costs. The three-claim attack is more expensive in both systems. Exact rational verification also lifted each perturbation back to the original four-dimensional field, checked its cost and feasibility, and verified positive leading minors. No covariance direction was discarded. Complete witnesses are in `experiments/N3_OPERATION_IDENTIFICATION/root_exact.json`: its `regional_attack` stores `-r`, `support_cost=4` denotes the joint report, and the identifier `independent_queries` denotes the uncorrelated Gram without asserting stochastic independence. The independent review separately records signed original-field residual witnesses.

Thus the singleton null is marginal-only, whereas the full report depends on off-diagonal structure. This repairs mathematical identification in an illustration; it does not retroactively change R0's frozen equal-size inversion gate.

## Calibration and decisive direct control

For a fixed trained pipeline and report family, each patient's `T` remains the largest `J` among its genuinely bad reports, zero if none. Unknown truth is not correct. Independent patient calibration and a strict `J>q` release remain required, with infinite/unknown `q` prohibiting nonempty release. Existing R0 folds do not supply a new independent calibration cohort. No patient quantile or coverage experiment was run here.

Each geometry needs its own calibration scores and quantile. A common arbitrary `q` can produce different releases, but that is not a matched-risk comparison. Whenever every calibration and deployment score differs only by a common positive scale, the quantile scales identically and releases are unchanged. Score sensitivity alone therefore does not imply calibrated utility.

Under identical predictor, margins, full geometry, report family, calibration patients, union cost and utility, the direct QP computes the same attack costs, `J`, `T` and release. Generic optimization has the same two admissible actions in this fixed family. This equality holds beyond the illustrative values. No separate statistical, learning or computational component survives this comparison; no runtime superiority was tested.

Close the entry for direct-control absorption, additionally retaining the incomplete specific biological contract. Do not add another operation, scalar/penalty search, query-ridge model or R0 outcome replay to rescue it. N3 remains the selected broader research problem; the next substantive decision must return to a demonstrated defect or a justified unresolved assumption, instead of another repackaging of the same direct score.
