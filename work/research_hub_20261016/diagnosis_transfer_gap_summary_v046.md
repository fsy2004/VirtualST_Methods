# The learned task and the required transfer capability diverge

This bounded diagnostic used six fixed C/C0 operators, existing encoded H and previously scored saved truth. No fitting, parameter change, new candidate, prediction API, new scientific score or numerical array publication occurred. Execution took17.281s; external private peak96,489,472B. All original source objectives, unclipped/clipped source risks and held outputs were reconstructed within numerical precision; held output maximum difference0.

## Source fit versus held-patient response

For each gene, correlations and residuals are centered over observed positions within its patient. Source summaries use the original equal-patient weights. Each error ratio is normalized by that population's own observed centered variance; ratios are descriptive and do not introduce a deployable held-mean oracle.

| Held patient | C source within correlation | C held within correlation | C source centered error / variance | C held centered error / variance |
|---|---:|---:|---:|---:|
| A1 |0.950|0.001|0.142|1.498|
| B1 |0.960|-0.035|0.126|1.698|
| D1 |0.952|-0.083|0.159|1.124|

The coefficient solve fits the observed source patterns strongly. Those fitted associations do not reduce positional error on the held patients. This is a substantial observed fit-to-transfer gap, not failure to solve the stated ridge system. It does not distinguish memorized noise, genuine source-specific biology, acquisition effects or unsuitable representation.

## The missing cross-source mean constraint is observable before deployment

In the B1-held fold, the two source donors are A1 and D1. The average observed D1-minus-A1 gene-mean contrast is+0.368589; the fixed raw response to their feature-mean contrast is-0.281113. Across the256 genes, contrast correlation is-0.756. Its contrast squared error is2.006 times the descriptive zero-response contrast error. Thus the source-within slope is already an unsuitable explanation for this source pair's absolute expression difference. This observation concerns the un-clipped contrast; it is not a new competing prediction or a biological direction claim.

The source FE objective deliberately profiles separate gene intercepts a_pg=ybar_pg-zbar_pg B. It minimizes within-source residual plus ridge. The saved predictor instead has alpha_g=mean_p(a_pg). Its additional source error is:

anchor_error = sum_pg [n_pg/(2*Np)]*(alpha_g-a_pg)^2.

For these masks, n_pg/Np=1/256. With two supported donors this equals one quarter of the mean squared source-contrast error (Delta_y-Delta_z B)^2. The six operators satisfy this identity numerically.

For B1-held C, source within loss is0.175246 and ridge0.224613, exactly reproducing J=0.399859. The omitted shared-anchor error is1.099671, so the deployed-form un-clipped source risk is0.175246+1.099671=1.274917. This discrepancy exists on the source donors, before any unseen donor is encountered. It is allowed by the chosen estimator; it is not a serialization or optimizer implementation bug.

## Diagnosis and boundaries

For this FE/distribution-response route, the scientific gap is now concrete: source-within fitting was validated much more strongly than the cross-source absolute-response capability required by the native-count task. Improving the solve or fitting source patterns more closely does not establish that missing capability. The source-within association is implicitly reused for between-source level changes despite empirical source contrasts that can disagree.

This does not justify a one-line switch to pooled regression: its existing G control already lost. Nor does it show that the interaction is uniformly harmful. C0's source correlations are0.812–0.831 and its source error ratios0.344–0.395, weaker source fit than C, while C still slightly improves held centered error relative to C0. The previously measured total C/C0 loss is driven by gene-mean bias, not uniformly worse positional performance.

The next scientific responsibility is to make the within-patient and between-patient prediction assumptions explicit and testable before another mechanism is built. An assumption that donor-level variation is removable nuisance cannot simultaneously be treated as established predictable H-only variation without evidence. Which source differences are biological, technical or representation-dependent remains unknown; two source donors do not identify their population law. Physical registration and the programme model's separate finite-optimization limitation remain separate branches.

No frozen method or result was changed, no target offset was estimated, and no gene/patient/parameter was selected for rescue. The evidence applies to this executed route and is not a universal explanation for all historical failures or an information ceiling. Exact records and independent reviews accompany the script and summary JSON.
