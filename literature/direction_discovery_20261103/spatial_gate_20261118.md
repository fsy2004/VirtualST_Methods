# Mixing molecular fields before spot capture

Two separately fitted molecular predictors can disagree in different directions
within one section. The mean predictor supplies a registered tissue coordinate
h(x), the local program diversity (1-sum p_k(x)^2)/(1-1/P), zero for P=1. Both
predictors use this same coordinate, including when their fitted program
dictionaries differ. The previous whole-section coordinate is its source-density
weighted average hbar. The coordinate is inferred from H independently of the
requested capture windows and genes.

### Spatial prediction and learning

The burst weight at a pixel is (1-h)*a_low+h*a_high. For a capture operator A,
compute the two nonnegative pieces A(1-h) and Ah for each fitted arm, then mix
each pair of native count outputs and sum. This is linear projection of the
pointwise convex mixture. One H encoder pass derives the common coordinate and
each arm evaluates its expensive molecular dynamics once. Sparse capture
partitions each existing membership while retaining its spot and pixel IDs.
Counts on disjoint windows add, window overlap retains its specified weight,
and querying selected genes preserves full-panel competition. Each core continues
to operate on program/class fields in count-only mode.

Each held-out section supplies two signed columns, its burst-minus-mean changes
under A(1-h) and Ah. We store the small R factor of those columns augmented by
the observed residual. This preserves the squared error for any endpoint
weights. Patient pooling uses all observed entries in that patient's sections.
A two-dimensional box solve includes all feasible faces. A rank-one pair of
opposite columns can carry a spatial signal even when their sum vanishes.
The spatial shrinkage penalizes squared endpoint separation relative to the
sum of the two column energies. Whole-image comparators use their existing
penalty convention. The original OOF workflow and group exclusions apply.

The term A[(h-hbar)(B-M)] is the part of the gate design contributed by
within-image placement. Projecting this column outside the two whole-image gate
columns measures the additional observable direction on the same patient-weighted
rows. Its energy is independent of held target values conditional on the fitted
fold predictors and assessed mask. Changing the capture footprint can remove it.

### A separate gene-budget control

The unrestricted spatial mixture can raise the full-image total by choosing
both arms' local maxima. The mass-balanced family has four complete candidate
fields. Its two original arms retain their totals. For the high-burst hybrid use
raw L=(1-h)M+hB and reference F=(1-hbar)M+hbar B. The reverse hybrid exchanges
the two arms. Let R and T be the full registered-grid raw and reference totals
for each gene. Keep min(1,T/R) of L when R>0. Distribute any positive shortfall
(T-R) using the normalized spatial shape of F. The total then equals T exactly.
A zero-budget gene stays zero. When raw assignment vanishes but T>0, all of T
follows F. The retained and added terms are nonnegative.

An extra full-grid footprint accumulates the needed totals within the same two
model calls, including for sparse queries. The per-gene multipliers consequently
do not depend on which windows were requested. Mixing the four complete fields
on a simplex includes both single-arm predictors and any whole-image convex
combination. All genes share the same effective whole-section arm weight.
The fit uses patient-weighted section QR factors and checks every simplex face.
Optional shrinkage penalizes the two hybrid coefficients relative to their
observed contrast energy. The bounded and mass-balanced families have different
numbers of degrees of freedom. Their fitted risks on gate-training rows are
development quantities.

Tobler's regional density interpolation imposes nonnegativity and conservation
of known totals. The original computational method alternates local smoothing
with within-region redistribution. Here totals are model predictions on the
entire registered tissue field, with no access to measured query RNA. Section
7's finite lattice computation and the discussion of finer geographic data
informed the full-grid total and subwindow distinctions. No reproduction of
the original FORTRAN program was performed. [Tobler, original paper](https://people.geog.ucsb.edu/~kclarke/Geography232/Pycno.pdf)

Three additional pinned formal files were fully read, with Git blobs verified
and no Lean execution. LocalizedTransport shows how a transport contribution
under a smooth compact weight can be written using derivatives of the weight.
SpatialSupportScaling identifies how support transforms under dilation.
PaperLocalization joins the local and compact candidates through agreement on
a specified plateau. The related discrete identity for an accepted edge i->j is
`A_j h_j - A_i h_i = (h_j+h_i)(A_j-A_i)/2 + (A_j+A_i)(h_j-h_i)/2`.
Thus a changing gate can move a full-grid total even at constant detector
coverage. This identity follows by expansion. [Pinned formal sources](https://github.com/openai/NavierStokesAndEuler/tree/f9e8bc5b38b6e212696e8a30e3e91517af887bbd)

### Constructed outcomes and use

For mean [8,2,5,5], burst [2,8,1,9] and h=[0,0,1,1], the target [8,2,1,9]
has total 20. Both spatial fits attain zero up to rounding; the best uniform
mixture has MSE 5.53846. Free nonnegative whole-arm coefficients including total
intensity reach 5.24781. Reversing the assignment gives spatial MSE 26 and
uniform MSE 9.38462. These explicitly constructed fields share their full-grid
totals. In a different example, choosing both local peaks yields total 18 from
two arms of total 10; the balanced hybrid restores 10. In the full native
crossfit fixture, the available arms coincided at measured precision and the
balanced learner selected the mean arm. No real fitting was performed.

```python
model, report = fit_crossfit_gate(sections, core_factory, gene_ids=panel,
    kind="mass_balanced_spatial", shrinkage=0., profile_options=options)
# Use "spatial_program_diversity" to allow unanchored field totals.
counts = model.predict(image, capture, spacing, tissue=tissue, territories=h_domains)
```

The saved format records the selected kind in fit ancestry. Older uniform and
whole-image predictors keep their existing operation. Dense, sparse, fractional
and combined footprints agree with single-pixel projection; reload and gene
subsets preserve the result. [Parameter and result receipt](../../manifests/spatial_gate_construction_20261118.json)
