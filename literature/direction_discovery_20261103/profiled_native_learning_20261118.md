# Native count learning with a reoptimized mean-drive control

An observable difference between two count fields can disappear when the
reference model is fitted again. `fit_profiled_pair` fits both families on the
same acquired entries and scores every explored parameter state in both. Its
outputs are separate predictors for deployment on a new H image and a fitting
report. Real-data comparisons remain held.

## Which physical variations the reference can absorb

For P programs, P-1 coefficients vary their relative production, with the last
program fixing the unit. Capacity has a log intercept and P-1 coefficients for
contrasts of local H-program proportions with the last proportion. The shape
therefore has 2P-1 coordinates. Kinetics, receptor history and routing then
produce mean-drive and burst count columns m(theta), b(theta) on each specimen.
An overall positive scale multiplies all source amounts and destination
capacities together. Each migrated amount scales by the same factor because
C/(C+D) is then unchanged. The surviving, retained and captured fields have the
same homogeneity.

The mean reference predicts u*m with u>=0. The extended predictor gives
u*m+v*b with u,v>=0. Its global intensity is u+v and its burst weight is
v/(u+v) when positive. This is a predictive mixture of complete physical
operations. Its shared coefficients apply to new patients and areas. The V048
source-activity work showed why nuisance parameters must be reconsidered after
a changed response and why scoring a conditional surrogate can miss an
improvement. This implementation evaluates the actual reprofiled native risk
at each proposed state. It fits global population calibration with H-dependent
responses. No fitted per-patient activity enters these predictors.

Each observed entry of patient d receives square-root weight 1/sqrt(G*n_d)
for G contributing patients and n_d pooled entries across that patient's
sections. Masked values do not participate. At a fixed shape, compare the two
nonnegative rays with the feasible two-column least-squares interior. A
rank-deficient pair can be solved on its rays. The resulting conditional
minimum is exact to numerical precision. O'Leary and Rust's variable projection
method eliminates linear coefficients before searching the nonlinear variables.
The SVD rank treatment and full residual Jacobian in their implementation
motivated solving the constrained coefficient problem afresh on both sides of
each secant. We reviewed the decomposition and residual-Jacobian sections and
the corresponding MATLAB appendix. No author code replay was performed.
[O'Leary and Rust, variable projection](https://www.cs.umd.edu/~oleary/software/varpro.pdf)

Both arms receive joint bounded Gauss-Newton proposals, coordinate moves and
the other arm's proposals. The fitter retains the best actual value for each
over their common finite search set. The report counts unique shapes and
actual paired evaluations, including re-evaluations. At the best mean shape
it projects the scaled contrast onto the orthogonal complement of the mean
column and its physical-shape derivatives. The residual energy and locally
attainable risk reduction describe the finite-difference tangent. The report
flags a shape at a box boundary because that diagnostic uses the unrestricted
tangent. A finite search over nonlinear parameters generally supplies a feasible
fit and local evidence, not a global optimality certificate.

## Relearning the core

`core_rounds` optionally opens the trainable H, kinetic, capacity and promoter
parameters. Each arm replays fitting specimens one at a time to obtain the
gradient of its profiled loss holding the optimal linear weights fixed. Each
finite joint update and specialized update is scored after a new linear solve.
The mean arm also proposes source/capacity changes. The extended arm can adjust
promoter parameters using the inner product of the fitting residual and the
burst-minus-mean column. This proposal remains available at v=0, where the
ordinary gradient of promoter-only parameters vanishes. Both arms receive all
resulting core/shape states and the same finite trial distances. A proposal is
retained only for a lower reprofiled risk. On an active-face or rank transition,
the finite objective supplies the acceptance criterion. Existing frozen
parameter choices in the provided backbone are respected. The base passed to
the fitter remains intact and the two accepted predictions own separate snapshots.

### Use

```python
mean, burst, fit = fit_profiled_pair(core, fitting_specimens,
    log_bound=math.log(4), rounds=6, core_rounds=2, mode="joint")
save_profiled_predictor(burst, path, metadata)
loaded, meta = load_profiled_predictor(path)
new_counts = loaded.predict(image, capture, pixel_size_um, tissue=tissue,
                            territories=h_domains, gene_indices=selected_genes)
```

Fit/initialization ancestry, splits, work ceilings and the strongest external
reference still require prospective definition for a real comparison. The
default physical search box allows each free log coefficient a magnitude up to
log(4). These are coefficient bounds; combined H-conditioned capacities can vary
by larger factors. Profiling the overall amplitude allows arbitrary nonnegative
global scaling. The fitted shape, two weights, accepted predictor, mode and
metadata suffice for deployment. The fit target, masks and residuals stay out
of the saved predictor. The new-image example reloaded in a fresh process with
only a predictor file and a query image/mask file.

## Constructed discriminators

For two program-specific genes at one source and one destination, the
deterministic drive sends both genes with the same acceptance fraction. Its
2-by-2 count matrix has rank one at every source ratio and capacity. For
observed rows [10,12] and [6,4], the best rank-one squared error divided by four
is 0.8752162636. The physical mean model attained that bound inside its box.
The burst model attained zero for this constructed law. For rows [4,2] and
[4,2], the initial mean risk 1.9 fell below 1e-12 after reoptimization; both
arms attain the same prediction. The projected contrast can have large norm
while the residual has zero alignment with it.

A two-gene face witness started with zero burst weight and mean risk 16.
A finite promoter-alignment proposal reopened the mixture and fitted the
constructed target. A separate full image-to-count fixture used two artificial
groups, three sections, masks and rounded integer gene-scaled targets. The
fixed-core risks were both 386.6505. Core updates reduced them to 10.6650883
and 10.6650819. Most error reduction in this fixture came from the shared
model's relearning. These are training values. They supply no estimate of
improvement on an unseen patient. The complete construction suite passed 36
tests. [Numerical records](../../manifests/profiled_native_construction_20261118.json)

[Patient-held-out gate learning](crossfit_gate_20261118.md) combines the separately accepted predictors using cross-fitted predictions.
