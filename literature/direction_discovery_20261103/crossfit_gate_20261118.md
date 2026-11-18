# Patient-held-out learning of the H-only mixture

The two profiled predictors each have a separately accepted core, source scale
and physical calibration. A second-level gate chooses their mixture from
predictions made with entire patient groups held out. Each fold refits the
upstream initializer and both arms on its training groups. A final fit on all
admitted groups supplies the two predictors for new H images.

The statistical operation follows Breiman's construction of level-one data from
predictions on withheld cases. We read the author-hosted article's case-deletion
construction and J-fold section. Here the deletion unit is a patient with all
sections, and observed raw counts pool within that patient. Only the gate uses
the resulting out-of-fold labels. Its training risk cannot establish its
performance on independent groups. [Breiman, Stacked Regressions](https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf)

### Fitting and the new query

For a section compute the mean arm m, extended arm b, residual y-m and contrast
b-m. Keep the squared norm of each vector, their inner product and the number
of observed entries. Each contributing patient has equal total weight. An
unobserved gene entry can contain NaN and contributes nothing. Each gate has
weights in [0,1], so it preserves nonnegative native means.

The uniform gate has one coefficient. The image-dependent gate interpolates
between two endpoints using a single scalar h measured on the full H field.
Specifically, h is the source-density-weighted mean of normalized program
diversity (1-sum p_k^2)/(1-1/P) in the mean arm; h=0 for one program. The
coordinate is invariant to program relabeling. Gene or capture-window selection
leaves it unchanged. This is a feature of the learned image representation.
The fit may use separate endpoints only if the informative H contexts span two
directions. A ridge term on the endpoint difference can penalize heterogeneity,
scaled by the squared native contrast so the penalty is invariant to a common
change of count units. A face enumeration with least-squares interior solves
the two-dimensional box problem. With no informative contrast the rule selects
the mean arm.

The initializer factory receives the training rows of the specific fold. The
code rejects declared target-informed ancestors outside that training set,
checks the prospective ordered panel and preserves upstream source IDs and
group declarations at export. External source overlap still depends on the
accuracy of the supplied provenance. The final artifact contains both accepted
prediction states, the two endpoints and fit ancestry. Export rejects group or
panel metadata inconsistent with the live fit. A new sample needs registered H,
capture geometry, spacing and any territory partition declared by the model.

```python
predictor, report = fit_crossfit_gate(
    fitting_sections, fold_core_factory, gene_ids=ordered_panel,
    folds=patient_folds, kind="program_diversity", shrinkage=1.,
    profile_options=dict(rounds=6, core_rounds=2))
save_crossfit_predictor(predictor, path, metadata)
loaded, metadata = load_crossfit_predictor(path)
counts = loaded.predict(image, capture, spacing, tissue=tissue, territories=h_domains)
```

### Output-space influence and original formal sources

Deleting a group from the gate fit on fixed out-of-fold predictions changes
the two coefficients by da. The patient-weighted RMS movement of the prediction
function is exactly sqrt(da^T G da), where G averages (b-m)^2 times the outer
product of the two basis weights over observed entries. This depends on the
magnitude of the observable contrast. A large coefficient change can have
little effect on counts. The change in MSE on those fixed rows is bounded by
2*RMSE*d+d^2, with d the RMS movement. The expression also applies at zero
initial risk. This influence calculation uses fixed fold predictions and does
not repeat the upstream fit after the deletion.

Three pinned [original formal sources](https://github.com/openai/NavierStokesAndEuler/tree/f9e8bc5b38b6e212696e8a30e3e91517af887bbd/NavierStokes/R3)
were read in full. SharpEnergyBound regularizes the square root at zero and
integrates the forcing norm. ScalarEnergyBound establishes an integrating-factor
estimate. SpatialEnergyScaling carries the amplitude squared and the dimension-
dependent measure factor under spatial dilation. Our fitting transfer is to
measure the norm of the changed predictor in its actual observation measure and
then convert to risk. The bound above follows independently by Cauchy-Schwarz.
No fluid theorem is required for its validity. The three Git blobs were checked
against the original pinned commit tree. No Lean execution. The source ledger
now records 132 full files with 260 direct in-repository imports still unread.

### Constructed information and shift checks

One low-context patient has one entry with y=2; a high-context patient has 20
entries across two sections with y=8. The candidate predictions in this witness
are 0 and 10. Equal patient weighting gives the uniform coefficient 0.5 and
MSE 9. At contexts 0.2 and 0.8, the unpenalized contextual gate fits endpoints
0 and 1. Two fresh constructed groups following the same mapping have MSE 0.
Reversing the mapping yields MSE 36 for the contextual gate and 9 for the
uniform gate. With dimensionless shrinkage 1, the respective contextual MSEs
are 7.57512 and 10.54760. This explicitly isolates a source-shift failure.

A separate full H-to-count fixture used groups A,A,B,C and a fold-specific
count-informed initialization. Changing only A's labels left A's held-out
prediction sums and H context unchanged. The observed pooled group counts were
6,3,3. The two fitted arms coincided at the available precision; the learned
gate chose the mean arm. All three predictions had MSE 1.233432 on a fourth
invented group. A fresh process reproduced the H-only saved prediction exactly.
An independent interior-gate check exercised subset queries and persistence at
distinct model scales. There were no real fits.
[Constructed evidence](../../manifests/crossfit_gate_construction_20261118.json)

[Spatial gate construction](spatial_gate_20261118.md) learns weights inside a section before physical capture.
